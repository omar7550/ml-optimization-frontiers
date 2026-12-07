"""Exact zero-float stdlib verifier for Theorems 1-4:
Exact Convex, Polyak-Lojasiewicz, and Nonconvex Step-Size Stability Frontiers
for PAGE / Loopless SARAH (L2S) and Epoch-Based SARAH.

Pure Python 3 standard library only (fractions, math.comb, math.isqrt, sys).
Zero float or complex literals/calls, zero assert statements (passes under
`python3 -I -O verify.py`), strict zip everywhere.
"""

from fractions import Fraction
from math import comb, isqrt
import sys


# ============================================================================
# 1. Fail-closed verification harness (no assert statements)
# ============================================================================

class VerificationError(RuntimeError):
    """Raised immediately if any exact mathematical check fails."""


_CHECK_COUNT = 0


def check(condition: bool, label: str) -> None:
    global _CHECK_COUNT
    if not isinstance(condition, bool):
        raise VerificationError(f"Non-boolean condition in check({label!r})")
    if not condition:
        raise VerificationError(f"FAILED CHECK: {label}")
    _CHECK_COUNT += 1


def expect_error(
    fn,
    expected_substr: str,
    label: str,
    exc_type: type[Exception] = VerificationError,
) -> None:
    """Negative control: require fn() to raise exc_type containing expected_substr."""
    try:
        fn()
    except exc_type as exc:
        msg = str(exc)
        check(
            expected_substr in msg,
            f"{label}: expected substring {expected_substr!r} in error {msg!r}",
        )
        return
    raise VerificationError(f"NEGATIVE CONTROL DID NOT FAIL ({exc_type.__name__}): {label}")


# ============================================================================
# 2. Exact Multivariate Polynomial Ring over Q: Poly
# ============================================================================

def _validate_monomial(mon: object) -> tuple[tuple[str, int], ...]:
    """Validate that mon is a canonical sorted tuple of (var_name, pos_int_exp) pairs."""
    if not isinstance(mon, tuple):
        raise ValueError(f"Invalid monomial key (expected tuple): {mon!r}")
    prev_var: str | None = None
    for pair in mon:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"Invalid monomial factor (expected (str, int) pair): {pair!r}")
        var_name, exp = pair
        if not isinstance(var_name, str) or len(var_name) == 0:
            raise ValueError(f"Invalid monomial variable name: {var_name!r}")
        if not isinstance(exp, int) or isinstance(exp, bool) or exp <= 0:
            raise ValueError(f"Invalid monomial exponent (must be positive int): {exp!r}")
        if prev_var is not None and not (prev_var < var_name):
            raise ValueError(
                f"Noncanonical monomial key (unsorted or duplicate variable): {mon!r}"
            )
        prev_var = var_name
    return mon


class Poly:
    """Exact multivariate polynomial over Q with strictly canonical sorted (var, exp) keys."""

    __slots__ = ("terms",)

    def __init__(self, terms: dict[tuple[tuple[str, int], ...], Fraction]):
        if not isinstance(terms, dict):
            raise ValueError(f"Poly terms must be a dict, got {type(terms).__name__}")
        cleaned: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for mon, coeff in terms.items():
            canonical_mon = _validate_monomial(mon)
            if isinstance(coeff, bool) or not isinstance(coeff, (int, Fraction)):
                raise ValueError(f"Poly coefficient must be exact int or Fraction, got {coeff!r}")
            c = Fraction(coeff)
            if c != 0:
                cleaned[canonical_mon] = cleaned.get(canonical_mon, Fraction(0)) + c
                if cleaned[canonical_mon] == 0:
                    del cleaned[canonical_mon]
        self.terms = cleaned

    @staticmethod
    def const(val: int | Fraction) -> "Poly":
        if isinstance(val, bool) or not isinstance(val, (int, Fraction)):
            raise ValueError(f"Poly.const requires exact int or Fraction, got {val!r}")
        c = Fraction(val)
        return Poly({(): c} if c != 0 else {})

    @staticmethod
    def var(name: str) -> "Poly":
        return Poly({((name, 1),): Fraction(1)})

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            return self == Poly.const(other)
        if not isinstance(other, Poly):
            return False
        return self.terms == other.terms

    def __neg__(self) -> "Poly":
        return Poly({m: -c for m, c in self.terms.items()})

    def __add__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            other = Poly.const(other)
        out = dict(self.terms)
        for m, c in other.terms.items():
            nv = out.get(m, Fraction(0)) + c
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
        return Poly(out)

    def __radd__(self, other: int | Fraction) -> "Poly":
        return self + other

    def __sub__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            other = Poly.const(other)
        return self + (-other)

    def __rsub__(self, other: int | Fraction) -> "Poly":
        return Poly.const(other) - self

    @staticmethod
    def _mul_mon(
        m1: tuple[tuple[str, int], ...],
        m2: tuple[tuple[str, int], ...],
    ) -> tuple[tuple[str, int], ...]:
        d: dict[str, int] = {}
        for v, e in m1:
            d[v] = d.get(v, 0) + e
        for v, e in m2:
            d[v] = d.get(v, 0) + e
        return tuple(sorted((v, e) for v, e in d.items() if e != 0))

    def __mul__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            c = Fraction(other)
            if c == 0:
                return Poly({})
            return Poly({m: v * c for m, v in self.terms.items()})
        out: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                mm = Poly._mul_mon(m1, m2)
                nv = out.get(mm, Fraction(0)) + c1 * c2
                if nv == 0:
                    out.pop(mm, None)
                else:
                    out[mm] = nv
        return Poly(out)

    def __rmul__(self, other: int | Fraction) -> "Poly":
        return self * other

    def __pow__(self, exp: int) -> "Poly":
        if not isinstance(exp, int) or isinstance(exp, bool) or exp < 0:
            raise VerificationError(f"Invalid polynomial exponent: {exp!r}")
        res = Poly.const(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def eval_at(self, env: dict[str, Fraction]) -> Fraction:
        total = Fraction(0)
        for mon, coeff in self.terms.items():
            term = coeff
            for v, e in mon:
                term *= Fraction(env[v]) ** e
            total += term
        return total

    def subs(self, mapping: dict[str, "Poly"]) -> "Poly":
        res = Poly({})
        for mon, coeff in self.terms.items():
            term = Poly.const(coeff)
            for v, e in mon:
                if v in mapping:
                    term = term * (mapping[v] ** e)
                else:
                    term = term * Poly({((v, e),): Fraction(1)})
            res = res + term
        return res

    def coeff_of(self, vars_list: list[str], exps: tuple[int, ...]) -> "Poly":
        """Return polynomial coefficient of prod vars_list[i]^exps[i], keeping remaining vars."""
        if len(vars_list) != len(exps):
            raise VerificationError("Dimension mismatch in Poly.coeff_of")
        vset = set(vars_list)
        target = {v: e for v, e in zip(vars_list, exps, strict=True)}
        out: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for mon, coeff in self.terms.items():
            md = dict(mon)
            ok = True
            for v, e in target.items():
                if md.get(v, 0) != e:
                    ok = False
                    break
            if ok:
                rem = tuple((v, e) for v, e in mon if v not in vset)
                out[rem] = out.get(rem, Fraction(0)) + coeff
        return Poly(out)


def sub_rational(poly: Poly, var: str, num: Poly, den: Poly) -> tuple[Poly, int]:
    """Compute (den^deg * poly(var = num / den), deg) exactly in Poly."""
    if den.is_zero():
        raise ValueError("Zero denominator in sub_rational")
    deg = 0
    for mon in poly.terms:
        for v, e in mon:
            if v == var and e > deg:
                deg = e
    out = Poly.const(0)
    for mon, coeff in poly.terms.items():
        e_var = 0
        rem: list[tuple[str, int]] = []
        for v, e in mon:
            if v == var:
                e_var = e
            else:
                rem.append((v, e))
        term = Poly({tuple(rem): coeff}) * (num ** e_var) * (den ** (deg - e_var))
        out = out + term
    return out, deg


def extract_quad_matrix(expr: Poly, basis: list[str]) -> list[list[Poly]]:
    """Extract exact symmetric n x n polynomial Gram matrix for a quadratic form in basis."""
    n = len(basis)
    mat: list[list[Poly]] = [[Poly.const(0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        exps_ii = tuple(2 if k == i else 0 for k in range(n))
        mat[i][i] = expr.coeff_of(basis, exps_ii)
        for j in range(i + 1, n):
            exps_ij = tuple(1 if (k == i or k == j) else 0 for k in range(n))
            half_c = expr.coeff_of(basis, exps_ij) * Fraction(1, 2)
            mat[i][j] = half_c
            mat[j][i] = half_c
    # Verify exact reconstruction (no stray linear/cubic/constant/uneliminated terms)
    v_polys = [Poly.var(name) for name in basis]
    recon = Poly.const(0)
    for i in range(n):
        for j in range(n):
            recon = recon + mat[i][j] * v_polys[i] * v_polys[j]
    if recon != expr:
        raise VerificationError("Expression is not a pure quadratic form in given basis")
    return mat


def poly_det_2x2(m: list[list[Poly]]) -> Poly:
    if len(m) != 2 or any(len(row) != 2 for row in m):
        raise VerificationError("poly_det_2x2 requires a 2x2 matrix")
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def poly_det_3x3(m: list[list[Poly]]) -> Poly:
    if len(m) != 3 or any(len(row) != 3 for row in m):
        raise VerificationError("poly_det_3x3 requires a 3x3 matrix")
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


# ============================================================================
# 3. Exact Rational Linear Algebra Helpers (strict dimension checks, Fraction coercion)
# ============================================================================

def frac_mat(rows: list[list[int | Fraction]]) -> list[list[Fraction]]:
    if not rows:
        raise VerificationError("Empty matrix")
    ncols = len(rows[0])
    if ncols == 0 or any(len(r) != ncols for r in rows):
        raise VerificationError("Ragged or empty matrix rows")
    return [[Fraction(x) for x in r] for r in rows]


def mat_mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    a = frac_mat(a)
    b = frac_mat(b)
    if len(a[0]) != len(b):
        raise VerificationError(
            f"Matrix multiplication dimension mismatch: {len(a)}x{len(a[0])} vs {len(b)}x{len(b[0])}"
        )
    m, k, n = len(a), len(a[0]), len(b[0])
    out = [[Fraction(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = Fraction(0)
            for t in range(k):
                s += a[i][t] * b[t][j]
            out[i][j] = s
    return out


def mat_vec(a: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
    a = frac_mat(a)
    vf = [Fraction(x) for x in v]
    if len(a[0]) != len(vf):
        raise VerificationError("Matrix-vector dimension mismatch")
    return [sum(aij * vj for aij, vj in zip(row, vf, strict=True)) for row in a]


def mat_sub(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    a = frac_mat(a)
    b = frac_mat(b)
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise VerificationError("Matrix subtraction dimension mismatch")
    return [
        [x - y for x, y in zip(ra, rb, strict=True)]
        for ra, rb in zip(a, b, strict=True)
    ]


def mat_eye(n: int) -> list[list[Fraction]]:
    if n <= 0:
        raise VerificationError("Identity matrix size must be positive")
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_det_2x2(m: list[list[Fraction]]) -> Fraction:
    m = frac_mat(m)
    if len(m) != 2 or len(m[0]) != 2:
        raise VerificationError("mat_det_2x2 requires 2x2 matrix")
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def mat_det_3x3(m: list[list[Fraction]]) -> Fraction:
    m = frac_mat(m)
    if len(m) != 3 or len(m[0]) != 3:
        raise VerificationError("mat_det_3x3 requires 3x3 matrix")
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def sylvester_pd_3x3(
    m: list[list[Fraction]],
    order: tuple[int, int, int] = (0, 1, 2),
) -> tuple[Fraction, Fraction, Fraction]:
    """Return the three leading principal minors of symmetric 3x3 matrix m in given coordinate order.

    Raises ValueError if order is not a permutation of {0, 1, 2}.
    """
    if (
        not isinstance(order, (tuple, list))
        or len(order) != 3
        or any(not isinstance(idx, int) or isinstance(idx, bool) for idx in order)
        or set(order) != {0, 1, 2}
    ):
        raise ValueError(f"Invalid permutation order for sylvester_pd_3x3: {order!r}")
    m = frac_mat(m)
    if len(m) != 3 or len(m[0]) != 3:
        raise VerificationError("sylvester_pd_3x3 requires 3x3 matrix")
    for i in range(3):
        for j in range(3):
            if m[i][j] != m[j][i]:
                raise VerificationError("Matrix is not symmetric")
    p0, p1, p2 = order
    pm = [[m[i][j] for j in (p0, p1, p2)] for i in (p0, p1, p2)]
    m1 = pm[0][0]
    m2 = mat_det_2x2([[pm[0][0], pm[0][1]], [pm[1][0], pm[1][1]]])
    m3 = mat_det_3x3(pm)
    return (m1, m2, m3)


# ============================================================================
# 4. Exact Rational Interval Arithmetic via math.isqrt
# ============================================================================

class Interval:
    """Closed exact rational interval [lo, hi] with lo <= hi."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: Fraction | int, hi: Fraction | int | None = None):
        lf = Fraction(lo)
        hf = lf if hi is None else Fraction(hi)
        if lf > hf:
            raise VerificationError(f"Invalid interval: lo={lf} > hi={hf}")
        self.lo = lf
        self.hi = hf

    def __add__(self, other: "Interval | Fraction | int") -> "Interval":
        o = other if isinstance(other, Interval) else Interval(other)
        return Interval(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, other: "Interval | Fraction | int") -> "Interval":
        o = other if isinstance(other, Interval) else Interval(other)
        return Interval(self.lo - o.hi, self.hi - o.lo)

    def __mul__(self, other: "Interval | Fraction | int") -> "Interval":
        o = other if isinstance(other, Interval) else Interval(other)
        prods = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        return Interval(min(prods), max(prods))

    def __truediv__(self, other: "Interval | Fraction | int") -> "Interval":
        o = other if isinstance(other, Interval) else Interval(other)
        if o.lo <= 0 <= o.hi:
            raise VerificationError(f"Division by interval containing zero: [{o.lo}, {o.hi}]")
        inv = Interval(Fraction(1) / o.hi, Fraction(1) / o.lo)
        return self * inv


def isqrt_interval(x: Fraction, bits: int = 80) -> Interval:
    """Exact certified rational interval [lo, hi] bracketing sqrt(x) for x >= 0."""
    xf = Fraction(x)
    if xf < 0:
        raise VerificationError(f"sqrt of negative rational: {xf}")
    if xf == 0:
        return Interval(0, 0)
    scale = 1 << bits
    num = xf.numerator * scale * scale
    den = xf.denominator
    k = isqrt(num // den)
    lo = Fraction(k, scale)
    while lo * lo > xf:
        k -= 1
        lo = Fraction(k, scale)
    hi = Fraction(k + 1, scale)
    while hi * hi < xf:
        k += 1
        hi = Fraction(k + 1, scale)
    if not (lo * lo <= xf <= hi * hi):
        raise VerificationError("isqrt_interval enclosure invariant violated")
    return Interval(lo, hi)


def bisect_monotone_root(
    poly_asc: list[Fraction],
    lo: Fraction,
    hi: Fraction,
    steps: int = 80,
) -> Interval:
    """Exact rational bisection bracketing a root of a univariate polynomial on [lo, hi].

    Requires lo < hi, steps > 0, and strict opposite signs at the endpoints (P(lo) * P(hi) < 0).
    Uniqueness of the bracketed root is guaranteed when the caller certifies strict monotonicity
    of P on [lo, hi] (e.g., via exact Bernstein positivity of P' or -P').
    """
    a, b = Fraction(lo), Fraction(hi)
    if a >= b:
        raise VerificationError(f"Bisection interval requires lo < hi, got [{a}, {b}]")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise VerificationError(f"Bisection steps must be positive int, got {steps!r}")

    def eval_p(x: Fraction) -> Fraction:
        acc = Fraction(0)
        xp = Fraction(1)
        for c in poly_asc:
            acc += Fraction(c) * xp
            xp *= x
        return acc

    flo = eval_p(a)
    fhi = eval_p(b)
    if flo == 0 or fhi == 0 or (flo > 0 and fhi > 0) or (flo < 0 and fhi < 0):
        raise VerificationError("Endpoint values do not strictly bracket a root")
    fa = flo
    for _ in range(steps):
        mid = (a + b) / 2
        fm = eval_p(mid)
        if fm == 0:
            return Interval(mid, mid)
        if (fa > 0 and fm > 0) or (fa < 0 and fm < 0):
            a = mid
            fa = fm
        else:
            b = mid
    return Interval(a, b)


# ============================================================================
# 5. Exact Univariate Bernstein Positivity Certifier on [a_lo, b_hi]
# ============================================================================

def bernstein_coeffs(coeffs_asc: list[int | Fraction], a_lo: Fraction, b_hi: Fraction) -> list[Fraction]:
    """Compute exact Bernstein coefficients of P(x) = sum c_k x^k on [a_lo, b_hi]."""
    if a_lo >= b_hi:
        raise VerificationError("Bernstein interval requires a_lo < b_hi")
    d = len(coeffs_asc) - 1
    t = Poly.var("t")
    x_sub = Poly.const(a_lo) + Poly.const(b_hi - a_lo) * t
    q_poly = Poly.const(0)
    for k, c in enumerate(coeffs_asc):
        q_poly = q_poly + Poly.const(c) * (x_sub ** k)
    qc = [q_poly.coeff_of(["t"], (k,)).eval_at({}) for k in range(d + 1)]
    out: list[Fraction] = []
    for j in range(d + 1):
        bj = Fraction(0)
        for k in range(j + 1):
            bj += qc[k] * Fraction(comb(j, k), comb(d, k))
        out.append(bj)
    return out


def verify_bernstein_positive(
    coeffs_asc: list[int | Fraction],
    a_lo: Fraction,
    b_hi: Fraction,
    expected_min: Fraction,
    label: str,
) -> None:
    B = bernstein_coeffs(coeffs_asc, a_lo, b_hi)
    min_b = min(B)
    check(min_b == expected_min, f"{label}: exact min Bernstein coeff {min_b} == {expected_min}")
    check(min_b > 0, f"{label}: all Bernstein coeffs strictly positive on [{a_lo}, {b_hi}]")


# ============================================================================
# 6. Helper Builders for PAGE Matrices
# ============================================================================

def build_M_PAGE(a_bar: Fraction, a_sq: Fraction, p: Fraction, h: Fraction) -> list[list[Fraction]]:
    """Exact 3x3 second-moment transition matrix M(a_bar, a_sq, p, h) from Lemma 2.4 Eq. (2.5)."""
    a_bar = Fraction(a_bar)
    a_sq = Fraction(a_sq)
    p = Fraction(p)
    h = Fraction(h)
    qc = Fraction(1) - p
    return [
        [Fraction(1), Fraction(-2), Fraction(1)],
        [p * h * a_bar, -2 * p * h * a_bar + qc * (1 - h * a_bar), p * h * a_bar - qc * (1 - h * a_bar)],
        [
            p * h * h * a_bar * a_bar,
            -2 * p * h * h * a_bar * a_bar,
            p * h * h * a_bar * a_bar + qc * (1 - 2 * h * a_bar + h * h * a_sq),
        ],
    ]


def build_M1_convex(p: Fraction, h: Fraction, b: Fraction, s: Fraction, r: Fraction) -> list[list[Fraction]]:
    """Exact 3x3 matrix M_1(p, h; b, s, r) in [g_k, v_k, g_{k+1}] from Eq. (3.5)."""
    p, h, b, s, r = Fraction(p), Fraction(h), Fraction(b), Fraction(s), Fraction(r)
    qc = Fraction(1) - p
    m01 = (2 * (p - 1) * h * r + h + 4 * qc * r - 4 * s) / 4
    m12 = (2 * qc * h * r + h - 4 * qc * (r - s)) / 4
    return [
        [b, m01, -qc * s],
        [m01, p * r, m12],
        [-qc * s, m12, 2 * s - b - p * r],
    ]


def build_M_nc(p: Fraction, h: Fraction, c: Fraction, alpha: Fraction) -> list[list[Fraction]]:
    """Exact 3x3 matrix M_nc(p, h; c, alpha) in [g_k, v_k, g_{k+1}] from Eq. (5.5)."""
    p, h, c, alpha = Fraction(p), Fraction(h), Fraction(c), Fraction(alpha)
    qc = Fraction(1) - p
    m01 = qc * c * alpha * alpha - c * alpha + h / 4
    m12 = -qc * c * alpha * alpha + qc * c * alpha + h / 4
    return [
        [c, m01, -qc * c * alpha],
        [m01, c * alpha * alpha * (p - qc * h * h), m12],
        [-qc * c * alpha, m12, c * (2 * alpha - 1 - p * alpha * alpha)],
    ]


def build_M_pl_plus(
    p: Fraction, h: Fraction, q_mu: Fraction, rho: Fraction, b: Fraction, s: Fraction, r: Fraction
) -> list[list[Fraction]]:
    """Exact 3x3 matrix for PL applied at x_{k+1} (Theorem 2(b) rational showcase)."""
    p, h, q_mu, rho = Fraction(p), Fraction(h), Fraction(q_mu), Fraction(rho)
    b, s, r = Fraction(b), Fraction(s), Fraction(r)
    qc = Fraction(1) - p
    lam0 = qc * r - (Fraction(1) - rho) / 2
    lam1 = qc * r + (Fraction(1) - rho) / 2
    check(lam0 >= 0, f"M_pl_plus requires lam0 >= 0, got {lam0}")
    g, v, gn = Poly.var("g"), Poly.var("v"), Poly.var("gn")
    ev = gn + Poly.const(qc) * (v - g)
    qk = Poly.const(b) * (g ** 2) - Poly.const(2 * s) * g * v + Poly.const(r) * (v ** 2)
    eq_next = (
        Poly.const(b) * (gn ** 2)
        - Poly.const(2 * s) * gn * ev
        + Poly.const(r) * (Poly.const(p) * (gn ** 2) + Poly.const(qc) * (v ** 2 + 2 * v * (gn - g)))
    )
    D = (
        Poly.const(Fraction(1) - rho) * qk
        - eq_next
        - Poly.const(lam0 * h) * g * v
        + Poly.const(lam1 * h) * gn * v
        - Poly.const(rho / (2 * q_mu)) * (gn ** 2)
    )
    mat_p = extract_quad_matrix(D, ["g", "v", "gn"])
    return [[cell.eval_at({}) for cell in row] for row in mat_p]


# ============================================================================
# 7. Verification Suites for Lemmas and Theorems 1-4
# ============================================================================

def verify_lemmas() -> None:
    """Verify Lemma 2.2 (conditional moments & variance) and Lemma 2.4 (2-step strict cone positivity)."""
    p, g, v, gn, S, alpha = (
        Poly.var("p"), Poly.var("g"), Poly.var("v"), Poly.var("gn"), Poly.var("S"), Poly.var("alpha")
    )
    qc = Poly.const(1) - p

    # Lemma 2.2: Var(v_{k+1} | F_k) = E[||v_{k+1}||^2] - ||E[v_{k+1}]||^2
    ev = gn + qc * (v - g)
    ev2 = p * (gn ** 2) + qc * (v ** 2 + 2 * v * (gn - g) + S)
    var_lhs = ev2 - (ev ** 2)
    var_rhs = p * qc * ((v - g) ** 2) + qc * (S - ((gn - g) ** 2))
    check(var_lhs == var_rhs, "Lemma 2.2: exact conditional variance identity")

    # Lemma 2.2: E[||g_{k+1} - alpha * v_{k+1}||^2]
    lhs_a = (gn ** 2) - 2 * alpha * gn * ev + (alpha ** 2) * ev2
    rhs_a = (
        p * ((Poly.const(1) - alpha) ** 2) * (gn ** 2)
        + qc * (((Poly.const(1) - alpha) * gn - alpha * (v - g)) ** 2)
        + qc * (alpha ** 2) * (S - ((gn - g) ** 2))
    )
    check(lhs_a == rhs_a, "Lemma 2.2: exact bias-shifted conditional second-moment identity")

    # Lemma 2.4: exact symbolic det(I_3 - M(a_bar, a_sq, p, h))
    ab, a2, h = Poly.var("ab"), Poly.var("a2"), Poly.var("h")
    M_sym = [
        [Poly.const(1), Poly.const(-2), Poly.const(1)],
        [p * h * ab, -2 * p * h * ab + qc * (Poly.const(1) - h * ab), p * h * ab - qc * (Poly.const(1) - h * ab)],
        [
            p * (h ** 2) * (ab ** 2),
            -2 * p * (h ** 2) * (ab ** 2),
            p * (h ** 2) * (ab ** 2) + qc * (Poly.const(1) - 2 * h * ab + (h ** 2) * a2),
        ],
    ]
    I_minus_M = [
        [(Poly.const(1) if i == j else Poly.const(0)) - M_sym[i][j] for j in range(3)]
        for i in range(3)
    ]
    det_gen = poly_det_3x3(I_minus_M)

    # Specialization 1 (Theorem 1(c), convex a_sq = a_bar = a):
    a = Poly.var("a")
    det_cvx = det_gen.subs({"ab": a, "a2": a})
    det_cvx_target = a * h * p * (2 * p + (2 - 3 * p) * a * h - qc * (2 - a) * a * (h ** 2))
    check(det_cvx == det_cvx_target, "Theorem 1(c): exact symbolic det(I_3 - M_PAGE)")

    # Specialization 2 (Theorem 3(b), indefinite a_sq = 1, a_bar = a):
    det_nc = det_gen.subs({"ab": a, "a2": Poly.const(1)})
    det_nc_target = a * h * p * (2 * p - 2 * qc * (h ** 2) + (2 - 3 * p) * h * a + qc * (h ** 2) * (a ** 2))
    check(det_nc == det_nc_target, "Theorem 3(b): exact symbolic det(I_3 - M_nc)")

    # Lemma 2.4: Concrete 2-step strict PSD-cone positivity check across all 4 boundary rays
    for label, ab_v, a2_v, p_v, h_v in [
        ("convex_a=4/7", Fraction(4, 7), Fraction(4, 7), Fraction(1, 3), Fraction(7, 4)),
        ("convex_a=1/2", Fraction(1, 2), Fraction(1, 2), Fraction(1, 5), Fraction(8, 5)),
        ("nonconvex_a=1/5", Fraction(1, 5), Fraction(1, 1), Fraction(1, 2), Fraction(6, 5)),
    ]:
        M = build_M_PAGE(ab_v, a2_v, p_v, h_v)
        M2 = mat_mul(M, M)
        for ray_name, x0, u0 in [
            ("canonical", Fraction(1), h_v * ab_v),
            ("u0_zero", Fraction(1), Fraction(0)),
            ("x0_eq_u0", Fraction(1), Fraction(1)),
            ("x0_zero", Fraction(0), Fraction(1)),
        ]:
            w0 = [x0 * x0, x0 * u0, u0 * u0]
            w2 = mat_vec(M2, w0)
            check(
                w2[0] > 0 and w2[2] > 0 and (w2[0] * w2[2] - w2[1] * w2[1]) > 0,
                f"Lemma 2.4: M^2 strictly interior for {label} ray={ray_name}",
            )


def verify_theorem_1() -> None:
    """Verify Theorem 1(a)-(c): Convex PAGE frontier, shadow iterate, L-SVRG comparator, sharpness."""
    p, h, b, s, r, t, g, v, gn, d, S, a = (
        Poly.var("p"), Poly.var("h"), Poly.var("b"), Poly.var("s"), Poly.var("r"),
        Poly.var("t"), Poly.var("g"), Poly.var("v"), Poly.var("gn"), Poly.var("d"),
        Poly.var("S"), Poly.var("a"),
    )
    qc = Poly.const(1) - p

    # 1. Exact symbolic derivation of M_1(p, h; b, s, r) in Eq. (3.5), including explicit S cancellation
    ev = gn + qc * (v - g)
    qk = b * (g ** 2) - 2 * s * g * v + r * (v ** 2)
    eq_next = b * (gn ** 2) - 2 * s * gn * ev + r * (p * (gn ** 2) + qc * (v ** 2 + 2 * v * (gn - g) + S))
    lam0 = qc * r - Fraction(1, 2)
    lam1 = qc * r + Fraction(1, 2)
    # Subtract lam0 * I_1 + lam1 * I_2 (scaled by L~):
    # I_1 = (f_{k+1} - f_k) + h*g*v - (1/2)*S, I_2 = (f_k - f_{k+1}) - h*gn*v - (1/2)*S
    D1 = qk - eq_next - lam0 * (h * g * v - Fraction(1, 2) * S) - lam1 * (-h * gn * v - Fraction(1, 2) * S)
    M1_sym = extract_quad_matrix(D1, ["g", "v", "gn"])
    check(M1_sym[0][0] == b, "Thm 1: M1[0,0] == b")
    check(M1_sym[1][1] == p * r, "Thm 1: M1[1,1] == p*r")
    check(M1_sym[2][2] == 2 * s - b - p * r, "Thm 1: M1[2,2] == 2s - b - pr")
    check(M1_sym[0][2] == -qc * s, "Thm 1: M1[0,2] == -(1-p)*s")
    check(4 * M1_sym[0][1] == 2 * (p - 1) * h * r + h + 4 * qc * r - 4 * s, "Thm 1: M1[0,1]")
    check(4 * M1_sym[1][2] == 2 * qc * h * r + h - 4 * qc * (r - s), "Thm 1: M1[1,2]")

    # 2. Exact Case 1 block-diagonalization in (g, d = g - gn, v) for s = h/(2p), r = h/p - t, b = qc*h/(2p) + p*t
    B_p = qc * h + 2 * (p ** 2) * t
    S_p = h
    R_p = 2 * h - 2 * p * t
    D1_2p = (
        (B_p * (g ** 2) - 2 * S_p * g * v + R_p * (v ** 2))
        - (B_p * (gn ** 2) - 2 * S_p * gn * ev + R_p * (p * (gn ** 2) + qc * (v ** 2 + 2 * v * (gn - g))))
        - (qc * R_p - p) * h * g * v
        + (qc * R_p + p) * h * gn * v
    )
    D1_2p_d = D1_2p.subs({"gn": g - d})
    M_diag_2p = extract_quad_matrix(D1_2p_d, ["g", "d", "v"])
    check(M_diag_2p[0][1].is_zero(), "Thm 1(a): exact zero cross-term <g, d>")
    check(M_diag_2p[0][2].is_zero(), "Thm 1(a): exact zero cross-term <g, v>")
    check(M_diag_2p[0][0] == 2 * (p ** 2) * t, "Thm 1(a): exact 2p*M[g,g] == 2*p^2*t")
    check(M_diag_2p[1][1] == qc * h, "Thm 1(a): exact 2p*A_dd == (1-p)*h")
    check(M_diag_2p[2][2] == 2 * p * (h - p * t), "Thm 1(a): exact 2p*A_vv == 2*p*(h - p*t)")
    det_2p_dv = poly_det_2x2([[M_diag_2p[1][1], M_diag_2p[1][2]], [M_diag_2p[2][1], M_diag_2p[2][2]]])
    Delta_p = 8 * p * qc - ((2 * qc * h - (2 - 3 * p)) ** 2)
    C1_p = 4 * h * p * qc * ((6 - 7 * p) * h - 2 * qc * (h ** 2) - 4 + 8 * p)
    C2_p = 4 * (p ** 2) * (qc ** 2) * ((2 - h) ** 2)
    check(
        4 * det_2p_dv == (h ** 2) * Delta_p - C1_p * t - C2_p * (t ** 2),
        "Thm 1(a): exact 16*p^2*det_2(t) quadratic identity",
    )

    # 3. Exact Case 2 (2/3 < p < 1) Bernstein certificates for M_B at h0(p) = 2 - (1-p)(3p-2)/3
    B_B = p ** 2 - 2 * (qc ** 2)
    S_B = p
    R_B = Poly.const(2) - p
    D_B_scaled = (
        (B_B * (g ** 2) - 2 * S_B * g * v + R_B * (v ** 2))
        - (B_B * (gn ** 2) - 2 * S_B * gn * ev + R_B * (p * (gn ** 2) + qc * (v ** 2 + 2 * v * (gn - g))))
        - (qc * p) * h * g * v
        + (qc * p + 4 * (qc ** 2)) * h * gn * v
    )
    M_B_sc = extract_quad_matrix(D_B_scaled, ["gn", "v", "g"])
    check(M_B_sc[0][0] == 2 * (qc ** 2), "Thm 1(a) Case 2: M_B[gn, gn] == 1/2")
    m2_sc = poly_det_2x2([[M_B_sc[0][0], M_B_sc[0][1]], [M_B_sc[1][0], M_B_sc[1][1]]])
    m2_num = -(9 * (p ** 2) - 24 * p + 16) * (h ** 2) + (24 * (p ** 2) - 56 * p + 32) * h - (24 * (p ** 2) - 48 * p + 16)
    check(4 * m2_sc == (qc ** 2) * m2_num, "Thm 1(a) Case 2: exact m2 polynomial identity")
    m3_sc = poly_det_3x3(M_B_sc)
    m3_lin = (-16 + 48 * p - 44 * (p ** 2) + 13 * (p ** 3)) * h - 2 * (p ** 3)
    check(4 * m3_sc == (qc ** 2) * (2 - h) * (2 - p) * m3_lin, "Thm 1(a) Case 2: exact det(M_B) identity")

    h0_p = Poly.const(2) - qc * (3 * p - 2) * Fraction(1, 3)
    f2_poly = Poly.const(200) - 412 * p + 470 * (p ** 2) - 339 * (p ** 3) + 144 * (p ** 4) - 27 * (p ** 5)
    f3_poly = Poly.const(64) - 72 * p + 44 * (p ** 2) - 13 * (p ** 3)
    check(9 * m2_num.subs({"h": h0_p}) == (3 * p - 2) * f2_poly, "Thm 1(a) Case 2: m2_num at h0(p)")
    check(3 * m3_lin.subs({"h": h0_p}) == qc * (3 * p - 2) * f3_poly, "Thm 1(a) Case 2: m3_lin at h0(p)")
    verify_bernstein_positive(
        [200, -412, 470, -339, 144, -27],
        Fraction(2, 3), Fraction(1), Fraction(36),
        "Thm 1(a) Case 2 f2 on [2/3, 1]",
    )
    verify_bernstein_positive(
        [64, -72, 44, -13],
        Fraction(2, 3), Fraction(1), Fraction(23),
        "Thm 1(a) Case 2 f3 on [2/3, 1]",
    )

    # 4. Stress fixtures across Case 1 (strictly positive V_pos(t_star) > 0) and Case 2
    for pv, hv in [
        (Fraction(1, 10), Fraction(7, 5)),      # h_cvx*(1/10) ~ 1.4158
        (Fraction(1, 3), Fraction(17, 10)),     # h_cvx*(1/3) = 7/4 = 1.75
        (Fraction(1, 2), Fraction(19, 10)),     # h_cvx*(1/2) = 1/2 + sqrt(2) ~ 1.9142
        (Fraction(2, 3), Fraction(199, 100)),   # h_cvx*(2/3) = 2
    ]:
        qcv = Fraction(1) - pv
        Delta_v = 8 * pv * qcv - (2 * qcv * hv - (2 - 3 * pv)) ** 2
        check(Delta_v > 0, f"Thm 1(a) fixture p={pv}, h={hv}: Delta > 0")
        C1_v = 4 * hv * pv * qcv * ((6 - 7 * pv) * hv - 2 * qcv * hv * hv - 4 + 8 * pv)
        C2_v = 4 * pv * pv * qcv * qcv * (2 - hv) ** 2
        t1 = (2 * qcv * hv - pv) / (2 * pv * qcv)
        t2 = hv / (2 * pv)
        t3 = hv * (2 * pv + (1 - 2 * pv) * hv) / (4 * pv * (qcv * hv + pv))
        t4 = (hv * hv * Delta_v) / (2 * (abs(C1_v) + C2_v + 1))
        t_star = min(Fraction(1), t1, t2, t3, t4)
        check(t_star > 0, f"Thm 1(a) fixture p={pv}, h={hv}: t_star > 0")
        sv = hv / (2 * pv)
        rv = hv / pv - t_star
        bv = qcv * sv + pv * t_star
        vpos_v = (bv + Fraction(1, 2)) * rv - sv * sv
        check(qcv * rv - Fraction(1, 2) >= 0, f"Thm 1(a) fixture p={pv}, h={hv}: lam0 >= 0")
        check(vpos_v > 0, f"Thm 1(a) fixture p={pv}, h={hv}: V_pos > 0 strictly")
        theta_v = min(Fraction(1), 2 * vpos_v / rv)
        check(
            theta_v > 0 and (bv + (1 - theta_v) / 2) * rv - sv * sv >= 0,
            f"Thm 1(a) fixture p={pv}, h={hv}: gap control theta={theta_v} valid",
        )
        M1v = build_M1_convex(pv, hv, bv, sv, rv)
        m1, m2, m3 = sylvester_pd_3x3(M1v)
        check(m1 > 0 and m2 > 0 and m3 > 0, f"Thm 1(a) fixture p={pv}, h={hv}: M1 strictly PD")

    for pv, hv in [
        (Fraction(7, 10), Fraction(199, 100)),
        (Fraction(4, 5), Fraction(99, 50)),
        (Fraction(9, 10), Fraction(199, 100)),
    ]:
        qcv = Fraction(1) - pv
        sB = pv / (4 * qcv * qcv)
        bB = pv * sB - Fraction(1, 2)
        rB = (2 - pv) * sB / pv
        vpos_B = (bB + Fraction(1, 2)) * rB - sB * sB
        theta_B = min(Fraction(1), 2 * vpos_B / rB)
        check(vpos_B > 0 and theta_B > 0, f"Thm 1(a) Case 2 fixture p={pv}: V_pos > 0, theta > 0")
        M_Bv = build_M1_convex(pv, hv, bB, sB, rB)
        m1, m2, m3 = sylvester_pd_3x3(M_Bv, order=(2, 1, 0))
        check(m1 > 0 and m2 > 0 and m3 > 0, f"Thm 1(a) Case 2 fixture p={pv}, h={hv}: M_B strictly PD")

    # 5. Theorem 1(b): Exact Shadow-Iterate variance + completion-of-square identity (3.7)
    lhs_sh = (
        8 * p * (v - g) * g
        + 4 * (p ** 2) * (g ** 2)
        + 4 * p * qc * ((v - g) ** 2)
        + 4 * qc * (h * d * v - (d ** 2))
    )
    rhs_sh = (
        (qc * (h ** 2) + 4 * p * (1 - p + (p ** 2))) * (v ** 2)
        - 4 * p * ((g - p * v) ** 2)
        - 4 * qc * ((d - Fraction(1, 2) * h * v) ** 2)
    )
    check(lhs_sh == rhs_sh, "Thm 1(b): exact shadow-iterate SOS bound identity (3.7)")

    # Verify p = 1 arbitrary-v_0 k = 0 counterexample: L = h = 1, f(x) = x^2/2, x_0 = 0, v_0 = 1
    x0_c, v0_c, h_c = Fraction(0), Fraction(1), Fraction(1)
    g0_c = x0_c
    z0_c = x0_c - h_c * (v0_c - g0_c)
    x1_c = x0_c - h_c * v0_c
    g1_c = x1_c
    v1_c = g1_c  # p = 1 refresh
    z1_c = x1_c - h_c * (v1_c - g1_c)
    eps_c = (Fraction(2) - h_c) / (2 * h_c)
    W0_c = eps_c * (z0_c ** 2) + Fraction(1, 2) * (x0_c ** 2)
    W1_c = eps_c * (z1_c ** 2) + Fraction(1, 2) * (x1_c ** 2)
    check(W0_c == Fraction(1, 2) and W1_c == Fraction(1) and W1_c > W0_c, "Thm 1(b): p=1 arbitrary v_0 increases W_0 -> W_1")

    # 6. Theorem 1(b): Kovalev-Horvath-Richtarik (ALT 2020) lagged-snapshot L-SVRG 1D quadratic stability upper bound
    M_lsvrg = [
        [1 - 2 * a * h + a * (h ** 2), -2 * a * (1 - a) * (h ** 2), a * (1 - a) * (h ** 2)],
        [p * (1 - a * h), qc * (1 - a * h), Poly.const(0)],
        [p, Poly.const(0), qc],
    ]
    I_M_lsvrg = [
        [(Poly.const(1) if i == j else Poly.const(0)) - M_lsvrg[i][j] for j in range(3)]
        for i in range(3)
    ]
    det_lsvrg = poly_det_3x3(I_M_lsvrg)
    det_lsvrg_target = a * h * p * (2 * p + (2 - 3 * p) * a * h - (2 - (1 + p) * a) * a * (h ** 2))
    check(det_lsvrg == det_lsvrg_target, "Thm 1(b): exact Kovalev et al. lagged-snapshot L-SVRG det(I_3 - M_LSVRG)")

    for pv in [
        Fraction(1, 100), Fraction(1, 20), Fraction(1, 10), Fraction(1, 5),
        Fraction(1, 3), Fraction(1, 2), Fraction(3, 5), Fraction(2, 3), Fraction(4, 5), Fraction(1),
    ]:
        if pv < Fraction(2, 3):
            h_page = (Interval(2 - 3 * pv) + isqrt_interval(2 * pv * (1 - pv)) * 2) / Interval(2 * (1 - pv))
        else:
            h_page = Interval(2)
        h_lsvrg = Interval(1 - Fraction(3, 2) * pv) + isqrt_interval(2 * pv * (1 + pv))
        check(h_page.lo > h_lsvrg.hi, f"Thm 1(b) strict interval: h_cvx*({pv}) > h_LSVRG^quad({pv})")
        check(h_lsvrg.lo > Fraction(1), f"Thm 1(b) strict interval: h_LSVRG^quad({pv}) > 1")

    # 7. Theorem 1(c): Dense rational boundary family & heterogeneous 2/3 <= p < 1 witnesses
    P_page = qc * (h ** 2) * (a ** 2) - (2 * qc * (h ** 2) - (2 - 3 * p) * h) * a + 2 * p
    check(
        P_page.subs({"a": Poly.const(1)}) == (2 - h) * (qc * h + p),
        "Thm 1(c): exact P_PAGE(p, 1, h) == (2 - h)*((1-p)*h + p)",
    )
    # Heterogeneous rational active fractions a in (0, 1) for 2/3 <= p < 1 and h > 2 with 2-step strict cone positivity!
    for pv, hv, av in [
        (Fraction(2, 3), Fraction(201, 100), Fraction(999, 1000)),
        (Fraction(4, 5), Fraction(201, 100), Fraction(999, 1000)),
        (Fraction(9, 10), Fraction(201, 100), Fraction(999, 1000)),
    ]:
        M_het = build_M_PAGE(av, av, pv, hv)
        check(
            mat_det_3x3(mat_sub(mat_eye(3), M_het)) < 0,
            f"Thm 1(c) heterogeneous 2/3<=p<1 witness p={pv}, h={hv}, a={av}: det(I-M) < 0",
        )
        M_het2 = mat_mul(M_het, M_het)
        for ray_name, x0, u0 in [
            ("canonical", Fraction(1), hv * av),
            ("u0_zero", Fraction(1), Fraction(0)),
            ("x0_eq_u0", Fraction(1), Fraction(1)),
            ("x0_zero", Fraction(0), Fraction(1)),
        ]:
            w2 = mat_vec(M_het2, [x0 * x0, x0 * u0, u0 * u0])
            check(
                w2[0] > 0 and w2[2] > 0 and (w2[0] * w2[2] - w2[1] * w2[1]) > 0,
                f"Thm 1(c) heterogeneous 2/3<=p<1 M^2 interior p={pv}, ray={ray_name}",
            )

    for mv, exp_p, exp_h, exp_a, exp_C, exp_U in [
        (Fraction(1, 2), Fraction(1, 9), Fraction(23, 16), Fraction(8, 23), Fraction(1, 26), Fraction(1, 13)),
        (Fraction(1, 1), Fraction(1, 3), Fraction(7, 4), Fraction(4, 7), Fraction(1, 3), Fraction(2, 3)),
        (Fraction(2, 3), Fraction(2, 11), Fraction(14, 9), Fraction(3, 7), Fraction(2, 21), Fraction(4, 21)),
        (Fraction(3, 2), Fraction(9, 17), Fraction(31, 16), Fraction(24, 31), Fraction(27, 26), Fraction(27, 13)),
    ]:
        pv = (mv * mv) / (mv * mv + 2)
        hv = Fraction(1) + mv - (mv * mv) / 4
        av = (4 * mv) / (4 + 4 * mv - mv * mv)
        check(pv == exp_p and hv == exp_h and av == exp_a, f"Thm 1(c) rational family m={mv}")
        M = build_M_PAGE(av, av, pv, hv)
        I_minus_M = mat_sub(mat_eye(3), M)
        check(mat_det_3x3(I_minus_M) == 0, f"Thm 1(c) boundary det(I-M) == 0 at m={mv}")
        v_stat = [Fraction(1), exp_C, exp_U]
        res = mat_vec(I_minus_M, v_stat)
        check(res == [Fraction(0), Fraction(0), Fraction(0)], f"Thm 1(c) exact stationary vector at m={mv}")
        check(exp_U == 2 * exp_C and (exp_U - exp_C * exp_C) > 0, f"Thm 1(c) Sigma* > 0 at m={mv}")

        M_div = build_M_PAGE(av, av, pv, hv + Fraction(1, 1000))
        check(
            mat_det_3x3(mat_sub(mat_eye(3), M_div)) < 0,
            f"Thm 1(c) det(I-M) < 0 immediately above boundary at m={mv}",
        )


def verify_theorem_2() -> None:
    """Verify Theorem 2(a) (symbolic all-(p, q) PL rate at h=1/2 + Condat-Richtarik comparison) and 2(b) (super-1/L)."""
    p, qm, h, g, v, gn, S = (
        Poly.var("p"), Poly.var("qm"), Poly.var("h"),
        Poly.var("g"), Poly.var("v"), Poly.var("gn"), Poly.var("S"),
    )
    qc = Poly.const(1) - p
    ev = gn + qc * (v - g)

    # 1. Verify Q_k >= 0 unconditionally: (3 - p + p^2)*(4 - p) - 9 == (1 - p)^2 * (3 - p)
    check(
        (3 - p + (p ** 2)) * (4 - p) - 9 == (qc ** 2) * (3 - p),
        "Thm 2(a): exact PSD factorization of Q_k determinant",
    )
    pc_lo = Fraction(3, 8) ** 2 - 11 * Fraction(3, 8) + 4
    pc_hi = Fraction(2, 5) ** 2 - 11 * Fraction(2, 5) + 4
    check(pc_lo > 0 and pc_hi < 0, "Thm 2(a): exact bracketing p_c in (3/8, 2/5)")

    # 2. Construct exact scaled Case 1 & Case 2 matrices (with explicit S cancellation!)
    B_c = 3 - p + (p ** 2)
    S_c = Poly.const(3)
    R_c = 4 - p
    den_r = 3 * p + 4 * qm
    qk_12p = B_c * (g ** 2) - 2 * S_c * g * v + R_c * (v ** 2)
    eq_12p = (
        B_c * (gn ** 2)
        - 2 * S_c * gn * ev
        + R_c * (p * (gn ** 2) + qc * (v ** 2 + 2 * v * (gn - g) + S))
    )
    pl_term = 6 * (p ** 2) * (g ** 2)

    # Case 1: lam0 = qc*r - 1/2, lam1 = qc*r + 1/2, h = 1/2
    lam0_12p = qc * R_c - 6 * p
    lam1_12p = qc * R_c + 6 * p
    D1_sc = (
        (den_r - p * qm) * qk_12p
        - den_r * eq_12p
        - den_r * lam0_12p * (Fraction(1, 2) * g * v - Fraction(1, 2) * S)
        - den_r * lam1_12p * (-Fraction(1, 2) * gn * v - Fraction(1, 2) * S)
        - pl_term
    )
    M1_sc = extract_quad_matrix(D1_sc, ["gn", "v", "g"])
    check(M1_sc[0][0] == 3 * qc * den_r, "Thm 2(a) Case 1: exact m_{1,1}")
    m12_sc = poly_det_2x2([[M1_sc[0][0], M1_sc[0][1]], [M1_sc[1][0], M1_sc[1][1]]])
    c1_m2_q1 = 16 - 29 * p + 10 * (p ** 2) - (p ** 3)
    c1_m2_q0 = 64 - 107 * p + 34 * (p ** 2) - 3 * (p ** 3)
    check(
        16 * m12_sc == 9 * p * den_r * (4 * qm * c1_m2_q1 + p * c1_m2_q0),
        "Thm 2(a) Case 1: exact m_{1,2} factorization",
    )
    m13_sc = poly_det_3x3(M1_sc)
    c1_m3_q2 = 17 - 9 * p - 30 * (p ** 2) + 11 * (p ** 3) - (p ** 4)
    c1_m3_q1 = 320 - 23 * p - 777 * (p ** 2) + 382 * (p ** 3) - 61 * (p ** 4) + 3 * (p ** 5)
    check(
        16 * m13_sc == 9 * (p ** 2) * den_r * (
            4 * (qm ** 2) * (4 - p) * c1_m3_q2 + p * qm * c1_m3_q1 + 3 * (p ** 3) * c1_m2_q0
        ),
        "Thm 2(a) Case 1: exact m_{1,3} factorization",
    )

    # Case 2: lam0 = 0, lam1 = 1, lam2 = 1/2 - qc*r (on I_3 = S - ||gn - g||^2)
    lam2_12p = 6 * p - qc * R_c
    D2_sc = (
        (den_r - p * qm) * qk_12p
        - den_r * eq_12p
        - den_r * (12 * p) * (-Fraction(1, 2) * gn * v - Fraction(1, 2) * S)
        - den_r * lam2_12p * (S - ((gn - g) ** 2))
        - pl_term
    )
    M2_sc = extract_quad_matrix(D2_sc, ["gn", "v", "g"])
    c2_m1 = -1 + 8 * p - (p ** 2)
    check(M2_sc[0][0] == den_r * c2_m1, "Thm 2(a) Case 2: exact m_{2,1}")
    m22_sc = poly_det_2x2([[M2_sc[0][0], M2_sc[0][1]], [M2_sc[1][0], M2_sc[1][1]]])
    c2_m2_q1 = -4 + 28 * p - 9 * (p ** 2) + 4 * (p ** 3) - (p ** 4)
    c2_m2_q0 = -1 + 6 * p + 6 * (p ** 2) - 2 * (p ** 3)
    check(
        m22_sc == den_r * (qm * c2_m2_q1 + 3 * p * c2_m2_q0),
        "Thm 2(a) Case 2: exact m_{2,2} factorization",
    )
    m23_sc = poly_det_3x3(M2_sc)
    c2_m3_q2 = -20 + 129 * p + 27 * (p ** 2) - 44 * (p ** 3) + 24 * (p ** 4) - 9 * (p ** 5) + (p ** 6)
    c2_m3_q1 = -5 + 21 * p + 89 * (p ** 2) + 5 * (p ** 3) - 12 * (p ** 4) + (p ** 5)
    check(
        m23_sc == p * den_r * ((qm ** 2) * c2_m3_q2 + 3 * p * qm * c2_m3_q1 + 9 * (p ** 3) * c2_m2_q0),
        "Thm 2(a) Case 2: exact m_{2,3} factorization",
    )

    # 3. Verify all NINE exact Bernstein positivity certificates
    verify_bernstein_positive([16, -29, 10, -1], Fraction(0), Fraction(2, 5), Fraction(742, 125), "Thm 2(a) C1_m2_q1")
    verify_bernstein_positive([64, -107, 34, -3], Fraction(0), Fraction(2, 5), Fraction(3306, 125), "Thm 2(a) C1_m2_q0")
    verify_bernstein_positive([17, -9, -30, 11, -1], Fraction(0), Fraction(2, 5), Fraction(5799, 625), "Thm 2(a) C1_m3_q2")
    verify_bernstein_positive([320, -23, -777, 382, -61, 3], Fraction(0), Fraction(2, 5), Fraction(654366, 3125), "Thm 2(a) C1_m3_q1")

    verify_bernstein_positive([-1, 8, -1], Fraction(3, 8), Fraction(1), Fraction(119, 64), "Thm 2(a) C2_m1")
    verify_bernstein_positive([-4, 28, -9, 4, -1], Fraction(3, 8), Fraction(1), Fraction(22223, 4096), "Thm 2(a) C2_m2_q1")
    verify_bernstein_positive([-1, 6, 6, -2], Fraction(3, 8), Fraction(1), Fraction(509, 256), "Thm 2(a) C2_m2_q0")
    verify_bernstein_positive([-20, 129, 27, -44, 24, -9, 1], Fraction(3, 8), Fraction(1), Fraction(7933057, 262144), "Thm 2(a) C2_m3_q2")
    verify_bernstein_positive([-5, 21, 89, 5, -12, 1], Fraction(3, 8), Fraction(1), Fraction(505427, 32768), "Thm 2(a) C2_m3_q1")

    # 4. Exact comparison against Condat & Richtarik (arXiv:2509.00737, Theorem 2.1):
    # At h = 1/2: rho_CR = min(q/4, p/3), rho_star = p*q / (3p + 4q).
    # Exact numerator identity: 4*p*q - q*(3p + 4q) == q*(p - 4q), and 3*p*q - p*(3p + 4q) == -p*(3p + q)
    check(4 * p * qm - qm * (3 * p + 4 * qm) == qm * (p - 4 * qm), "Thm 2(a): exact rho_star - q/4 numerator identity")
    check(3 * p * qm - p * (3 * p + 4 * qm) == -p * (3 * p + qm), "Thm 2(a): exact rho_star - p/3 numerator identity")
    # Global upper bound on Condat-Richtarik Theorem 2.1 across all h in (0, 1): h*(1 - h) = 1/4 - (h - 1/2)^2 <= 1/4
    check(Fraction(1, 4) - h * (1 - h) == (h - Fraction(1, 2)) ** 2, "Thm 2(b): Condat-Richtarik h*(1-h) <= 1/4 identity")
    # Concrete comparisons at q < p/4 (strict gain), q == p/4 (equality), and q > p/4 (CR larger)
    for pv, qmv, relation in [
        (Fraction(1, 10), Fraction(1, 100), "gt"),   # q = 0.01 < p/4 = 0.025
        (Fraction(1, 2), Fraction(1, 20), "gt"),     # q = 0.05 < p/4 = 0.125
        (Fraction(1, 2), Fraction(1, 8), "eq"),      # q = p/4 = 1/8
        (Fraction(1, 10), Fraction(1, 40), "eq"),    # q = p/4 = 1/40
        (Fraction(1, 10), Fraction(1, 20), "lt"),    # q = 0.05 > p/4 = 0.025
    ]:
        rho_s = (pv * qmv) / (3 * pv + 4 * qmv)
        rho_cr = min(qmv / 4, pv / 3)
        if relation == "gt":
            check(rho_s > rho_cr, f"Thm 2(a) Condat-Richtarik comparison p={pv}, q={qmv}: rho_star > rho_CR")
        elif relation == "eq":
            check(rho_s == rho_cr, f"Thm 2(a) Condat-Richtarik comparison p={pv}, q={qmv}: rho_star == rho_CR")
        else:
            check(rho_s < rho_cr, f"Thm 2(a) Condat-Richtarik comparison p={pv}, q={qmv}: rho_star < rho_CR")

    # 4b. Symbolic verification of repaired Theorem 2(b) Young's inequality U_k - Q_k >= 0 (both signs of s)
    b_p, s_p = Poly.var("b_p"), Poly.var("s_p")
    # For s >= 0 (|s| = s): (|b| + s - b)*g^2 + 2*s*g*v + s*v^2 = (|b| - b)*g^2 + s*(g + v)^2
    # For s <= 0 (|s| = -s): (|b| - s - b)*g^2 + 2*s*g*v - s*v^2 = (|b| - b)*g^2 + (-s)*(g - v)^2
    check(
        s_p * (g ** 2) + 2 * s_p * g * v + s_p * (v ** 2) == s_p * ((g + v) ** 2),
        "Thm 2(b): exact Young's inequality SOS identity (s >= 0)",
    )
    check(
        (-s_p) * (g ** 2) + 2 * s_p * g * v + (-s_p) * (v ** 2) == (-s_p) * ((g - v) ** 2),
        "Thm 2(b): exact Young's inequality SOS identity (s <= 0)",
    )
    # And verify gap-control algebraic identity: (b + (1 - theta)/2)*r - s^2 == ((b + 1/2)*r - s^2) - (theta*r)/2
    r_p, th_p = Poly.var("r_p"), Poly.var("th_p")
    check(
        (b_p + (1 - th_p) * Fraction(1, 2)) * r_p - (s_p ** 2)
        == ((b_p + Fraction(1, 2)) * r_p - (s_p ** 2)) - th_p * r_p * Fraction(1, 2),
        "Thm 2(b): exact gap-control determinant identity for theta = min(1, 2*V_pos/r)",
    )

    # 5. Theorem 2(b): Verify all FIVE exact rational super-(1/L) / (1/L) PL certificates
    for label, pv, hv, qmv, rhv, bv, sv, rv in [
        ("p=1/2, h=1", Fraction(1, 2), Fraction(1), Fraction(1, 20), Fraction(2, 25), Fraction(6), Fraction(69, 13), Fraction(5)),
        ("p=1/2, h=3/2", Fraction(1, 2), Fraction(3, 2), Fraction(1, 20), Fraction(3, 50), Fraction(83, 19), Fraction(81, 17), Fraction(113, 18)),
        ("p=1/10, h=1", Fraction(1, 10), Fraction(1), Fraction(1, 100), Fraction(1, 125), Fraction(197, 15), Fraction(161, 13), Fraction(269, 16)),
        ("p=1/3, h=5/4", Fraction(1, 3), Fraction(5, 4), Fraction(1, 20), Fraction(1, 25), Fraction(65, 11), Fraction(57, 10), Fraction(123, 17)),
        ("p=3/4, h=3/2", Fraction(3, 4), Fraction(3, 2), Fraction(1, 20), Fraction(3, 40), Fraction(92, 7), Fraction(86, 7), Fraction(13)),
    ]:
        check(bv * rv - sv * sv > 0 and rv > 0, f"Thm 2(b) {label}: Q_k unconditionally PSD (V_k >= f - f_*)")
        Mpl = build_M_pl_plus(pv, hv, qmv, rhv, bv, sv, rv)
        m1, m2, m3 = sylvester_pd_3x3(Mpl)
        check(m1 > 0 and m2 > 0 and m3 > 0, f"Thm 2(b) {label}: M_pl_plus strictly PD")
        # Beat Li et al. (ICML 2021, Theorem 5 / Corollary 6)
        li_eta_iv = Interval(1) / (Interval(1) + isqrt_interval((1 - pv) / pv))
        li_rho_iv = Interval(qmv) * li_eta_iv
        p_cap = pv / 2
        li_hi = min(li_rho_iv.hi, p_cap)
        check(rhv > li_hi, f"Thm 2(b) {label}: rho={rhv} strictly beats Li 2021 upper bound {li_hi}")
        # Beat Condat & Richtarik (arXiv:2509.00737, Theorem 2.1) at ANY admissible gamma in (0, 1/L) (<= q/4)
        check(rhv > qmv / 4, f"Thm 2(b) {label}: rho={rhv} strictly beats sup_{{h<1}} rho_CR = q/4")


def verify_theorem_3() -> None:
    """Verify Theorem 3(a)-(c): Nonconvex PAGE cubic transitions, Regimes 1-3 via sub_rational,
    p=9/10 regression certificate, constrained a_bar in [0,1] witness frontier, Theta(1/sqrt(p)) separation.
    """
    p, h, c, alpha, g, v, gn, S, a, eps = (
        Poly.var("p"), Poly.var("h"), Poly.var("c"), Poly.var("alpha"),
        Poly.var("g"), Poly.var("v"), Poly.var("gn"), Poly.var("S"),
        Poly.var("a"), Poly.var("eps"),
    )
    qc = Poly.const(1) - p

    # 1. Exact symbolic derivation of M_nc(p, h; c, alpha) in Eq. (5.5), including explicit S cancellation!
    ev_nc = (
        p * ((1 - alpha) ** 2) * (gn ** 2)
        + qc * (((1 - alpha) * gn - alpha * (v - g)) ** 2)
        + qc * (alpha ** 2) * (S - ((gn - g) ** 2))
    )
    # Subtract (1 + l1)*N1 + l1*N2 with 1 + 2*l1 = 4*qc*c*alpha^2 (scaled by L~):
    # (1 + l1)*N1 + l1*N2 = (f_k - f_{k+1}) - (h/2)*(g + gn)*v + qc*c*alpha^2*(h^2*v^2 - S)
    D_nc = (
        c * ((g - alpha * v) ** 2)
        - c * ev_nc
        + Fraction(1, 2) * h * (g + gn) * v
        - qc * c * (alpha ** 2) * ((h ** 2) * (v ** 2) - S)
    )
    M_nc_sym = extract_quad_matrix(D_nc, ["g", "v", "gn"])
    check(M_nc_sym[0][0] == c, "Thm 3: M_nc[0,0] == c")
    check(M_nc_sym[1][1] == c * (alpha ** 2) * (p - qc * (h ** 2)), "Thm 3: M_nc[1,1]")
    check(M_nc_sym[2][2] == c * (2 * alpha - 1 - p * (alpha ** 2)), "Thm 3: M_nc[2,2]")
    check(M_nc_sym[0][2] == -qc * c * alpha, "Thm 3: M_nc[0,2]")
    check(4 * M_nc_sym[0][1] == 4 * qc * c * (alpha ** 2) - 4 * c * alpha + h, "Thm 3: M_nc[0,1]")
    check(4 * M_nc_sym[1][2] == -4 * qc * c * (alpha ** 2) + 4 * qc * c * alpha + h, "Thm 3: M_nc[1,2]")

    # 2. Regime 1 derived independently from D_nc via sub_rational (no hand-built scaled matrix!)
    # alpha_1 = (2 - p) / (2 * qc), c_1 = qc * h / (p * (2 - p))
    # Clearing factor S1 = (2 * qc)^2 * p * (2 - p) = 4 * p * (2 - p) * qc^2
    D_R1, d_al1 = sub_rational(D_nc, "alpha", 2 - p, 2 * qc)
    D_R1, d_c1 = sub_rational(D_R1, "c", qc * h, p * (2 - p))
    check(d_al1 == 2 and d_c1 == 1, "Thm 3 Regime 1: exact clearing degrees (2, 1)")
    M_R1_sc = extract_quad_matrix(D_R1, ["g", "v", "gn"])
    check(M_R1_sc[0][0] == 4 * (qc ** 3) * h, "Thm 3 Regime 1: independent m1 from D_nc")
    m2_R1_sc = poly_det_2x2([[M_R1_sc[0][0], M_R1_sc[0][1]], [M_R1_sc[1][0], M_R1_sc[1][1]]])
    check(
        m2_R1_sc == 4 * ((2 - p) ** 2) * (qc ** 4) * (h ** 2) * (p - qc * (h ** 2)),
        "Thm 3 Regime 1: independent m2 factorization from D_nc",
    )
    m3_R1_sc = poly_det_3x3(M_R1_sc)
    P1_poly = 4 - 9 * p + 5 * (p ** 2) - (p ** 3)
    check(
        m3_R1_sc == 4 * p * ((2 - p) ** 2) * (qc ** 5) * (h ** 3) * (p - qc * (h ** 2)) * P1_poly,
        "Thm 3 Regime 1: independent m3 factorization from D_nc",
    )

    # 3. Regime 2 derived independently from D_nc via sub_rational
    D_al = 2 * alpha - 1 - qc * (alpha ** 2)
    E_al = 2 * alpha - 1 - (1 - p + (p ** 2)) * (alpha ** 2)
    U_al = 1 + qc * alpha
    check(D_al - (p ** 2) * (alpha ** 2) == E_al, "Thm 3 Regime 2: exact identity D(alpha) - p^2*alpha^2 == E(alpha)")
    D_R2, d_c2 = sub_rational(D_nc, "c", h * U_al, 4 * qc * alpha * D_al)
    check(d_c2 == 1, "Thm 3 Regime 2: exact clearing degree (1)")
    M_R2_sc = extract_quad_matrix(D_R2, ["g", "v", "gn"])
    hcap_diff_num = (4 - p) * D_al - (U_al ** 2) * (h ** 2)
    check(M_R2_sc[0][0] == h * U_al, "Thm 3 Regime 2: independent m1 from D_nc")
    m2_R2_sc = poly_det_2x2([[M_R2_sc[0][0], M_R2_sc[0][1]], [M_R2_sc[1][0], M_R2_sc[1][1]]])
    check(m2_R2_sc == qc * (alpha ** 2) * (h ** 2) * hcap_diff_num, "Thm 3 Regime 2: independent m2 factorization")
    m3_R2_sc = poly_det_3x3(M_R2_sc)
    check(m3_R2_sc == qc * (alpha ** 2) * (h ** 3) * U_al * E_al * hcap_diff_num, "Thm 3 Regime 2: independent m3 factorization")

    # 4. Regime 3 derived independently from D_nc via sub_rational — full symbolic proof on (p_2, 1)!
    # alpha_2 = (2 - p) / (3p - 2), c_2 = (3p - 2)^2 / (4*qc*(p^2 + 4p - 4))
    # Clearing factor S3 = (3p - 2)^2 * 4 * qc * W3
    W3 = (p ** 2) + 4 * p - 4
    P2_poly = (p ** 3) - 4 * (p ** 2) + 20 * p - 16
    check(((2 - p) ** 2) - W3 == 8 * qc, "Thm 3 Regime 3: exact multiplier identity 4*qc*c2*alpha2^2 - 1 = 8*qc/W3")
    D_R3, d_al3 = sub_rational(D_nc, "alpha", 2 - p, 3 * p - 2)
    D_R3, d_c3 = sub_rational(D_R3, "c", (3 * p - 2) ** 2, 4 * qc * W3)
    check(d_al3 == 2 and d_c3 == 1, "Thm 3 Regime 3: exact clearing degrees (2, 1)")
    M_R3_sc = extract_quad_matrix(D_R3, ["g", "v", "gn"])
    check(M_R3_sc[0][0] == (3 * p - 2) ** 4, "Thm 3 Regime 3: independent m1 from D_nc")
    m2_R3_sc = poly_det_2x2([[M_R3_sc[0][0], M_R3_sc[0][1]], [M_R3_sc[1][0], M_R3_sc[1][1]]])
    m3_R3_sc = poly_det_3x3(M_R3_sc)
    check(
        m2_R3_sc.subs({"h": Poly.const(2)}) == qc * ((3 * p - 2) ** 6) * P2_poly,
        "Thm 3 Regime 3: exact symbolic m2|_{h=2}",
    )
    check(
        m3_R3_sc.subs({"h": Poly.const(2)}).is_zero(),
        "Thm 3 Regime 3: exact symbolic m3|_{h=2} == 0",
    )
    # Exact symbolic derivative dm3/dh at h = 2 via Taylor shift h = 2 + eps
    dm3_R3_at_2 = m3_R3_sc.subs({"h": Poly.const(2) + eps}).coeff_of(["eps"], (1,))
    check(
        dm3_R3_at_2 == -4 * (qc ** 2) * ((2 - p) ** 2) * ((3 * p - 2) ** 8) * P2_poly,
        "Thm 3 Regime 3: exact symbolic dm3/dh|_{h=2} for all p in (p_2, 1)",
    )

    # 5. Exact monotonicity (Bernstein) + cubic root bracketing for p_1 and p_2 + positivity of W3, 3p - 2 on [233/250, 1]
    # -P_1'(p) = 9 - 10p + 3p^2 > 0 on [0, 1], P_2'(p) = 20 - 8p + 3p^2 > 0 on [0, 1]
    verify_bernstein_positive([9, -10, 3], Fraction(0), Fraction(1), Fraction(2), "Thm 3: -P_1'(p) > 0 on [0, 1]")
    verify_bernstein_positive([20, -8, 3], Fraction(0), Fraction(1), Fraction(15), "Thm 3: P_2'(p) > 0 on [0, 1]")
    verify_bernstein_positive([-4, 4, 1], Fraction(233, 250), Fraction(1), Fraction(37289, 62500), "Thm 3 R3: W3 > 0 on [233/250, 1]")
    verify_bernstein_positive([-2, 3], Fraction(233, 250), Fraction(1), Fraction(199, 250), "Thm 3 R3: 3p-2 > 0 on [233/250, 1]")

    p1_iv = bisect_monotone_root([Fraction(4), Fraction(-9), Fraction(5), Fraction(-1)], Fraction(161, 250), Fraction(162, 250))
    p2_iv = bisect_monotone_root([Fraction(-16), Fraction(20), Fraction(-4), Fraction(1)], Fraction(233, 250), Fraction(234, 250))
    check(p1_iv.lo > Fraction(161, 250) and p1_iv.hi < Fraction(162, 250), "Thm 3: exact p_1 in (161/250, 162/250)")
    check(p2_iv.lo > Fraction(233, 250) and p2_iv.hi < Fraction(234, 250), "Thm 3: exact p_2 in (233/250, 234/250)")

    # 6. Regression certificate at p = 9/10, h = 19/10, alpha = 71/50 (refuting unconstrained witness bound sqrt(23/8))
    p_reg, h_reg, al_reg = Fraction(9, 10), Fraction(19, 10), Fraction(71, 50)
    qc_reg = Fraction(1) - p_reg
    D_reg = 2 * al_reg - 1 - qc_reg * al_reg * al_reg
    E_reg = 2 * al_reg - 1 - (1 - p_reg + p_reg * p_reg) * al_reg * al_reg
    c_reg = h_reg * (1 + qc_reg * al_reg) / (4 * qc_reg * al_reg * D_reg)
    mult_reg = 4 * qc_reg * c_reg * al_reg * al_reg
    m1_reg, m2_reg, m3_reg = sylvester_pd_3x3(build_M_nc(p_reg, h_reg, c_reg, al_reg))
    check(E_reg > 0 and D_reg > 0, "Thm 3 regression (9/10, 19/10, 71/50): alpha in (alpha_-, alpha_+)")
    check(c_reg == Fraction(6780625, 2908089), "Thm 3 regression (9/10, 19/10, 71/50): exact c")
    check(mult_reg == Fraction(770279, 409590) and mult_reg > 1, "Thm 3 regression (9/10, 19/10, 71/50): exact multiplier > 1")
    check(m1_reg == Fraction(6780625, 2908089) and m1_reg > 0, "Thm 3 regression (9/10, 19/10, 71/50): exact m1 > 0")
    check(m2_reg == Fraction(16736138695, 53684469792) and m2_reg > 0, "Thm 3 regression (9/10, 19/10, 71/50): exact m2 > 0")
    check(
        m3_reg == Fraction(1706761465799317, 462575455030955520) and m3_reg > 0,
        "Thm 3 regression (9/10, 19/10, 71/50): exact m3 > 0",
    )
    # Confirm why unconstrained discriminant fails: a_v = 35/19 > 1 lies outside [0, 1], and Q_nc(1) > 0!
    a_v_reg = (3 * p_reg - 2) / (2 * qc_reg * h_reg)
    q_at_1_reg = (2 - h_reg) * (qc_reg * h_reg + p_reg)
    check(a_v_reg == Fraction(35, 19) and a_v_reg > 1, "Thm 3 regression: unconstrained vertex 35/19 > 1 inadmissible")
    check(q_at_1_reg > 0, "Thm 3 regression: constrained minimum Q_nc(1; 9/10, 19/10) > 0")

    # 7. Exact symbolic verification of constrained a_bar in [0, 1] piecewise witness frontier h_wit(p)!
    Q_nc = qc * (h ** 2) * (a ** 2) + (2 - 3 * p) * h * a + 2 * p - 2 * qc * (h ** 2)
    check(Q_nc.subs({"a": Poly.const(0)}) == 2 * p - 2 * qc * (h ** 2), "Thm 3 h_wit: exact Q_nc(0)")
    check(Q_nc.subs({"a": Poly.const(1)}) == (2 - h) * (qc * h + p), "Thm 3 h_wit: exact Q_nc(1) factorization")
    # Multiply Q_nc by 4*qc and evaluate at 2*qc*h*a_v = 3p - 2:
    Q_nc_vert_4qc = ((3 * p - 2) ** 2) + 2 * (2 - 3 * p) * (3 * p - 2) + 4 * qc * (2 * p - 2 * qc * (h ** 2))
    check(
        Q_nc_vert_4qc == (20 * p - 17 * (p ** 2) - 4) - 8 * (qc ** 2) * (h ** 2),
        "Thm 3 h_wit: exact 4*(1-p)*Q_nc(a_v)",
    )
    # Exact ordering identities on (2/3, 6/7): h_vert(p) < h_disc(p) < 2
    check(
        (40 * p - 34 * (p ** 2) - 8) - 4 * ((3 * p - 2) ** 2) == 2 * (6 - 7 * p) * (5 * p - 2),
        "Thm 3 h_wit: exact 16*(1-p)^2*(h_disc^2 - h_vert^2) == 2*(6-7p)*(5p-2) > 0 on (2/3, 6/7)",
    )
    check(
        64 * (qc ** 2) - (40 * p - 34 * (p ** 2) - 8) == 2 * ((6 - 7 * p) ** 2),
        "Thm 3 h_wit: exact 16*(1-p)^2*(4 - h_disc^2) == 2*(6-7p)^2 > 0 on (2/3, 6/7)",
    )
    # Continuity at p = 2/3 and p = 6/7:
    def h_disc_sq(pv: Fraction) -> Fraction:
        return (40 * pv - 34 * pv * pv - 8) / (16 * (1 - pv) * (1 - pv))

    check(h_disc_sq(Fraction(2, 3)) == Fraction(2), "Thm 3 h_wit: continuous at p=2/3 (h_disc^2 == 2)")
    check(h_disc_sq(Fraction(6, 7)) == Fraction(4), "Thm 3 h_wit: continuous at p=6/7 (h_disc^2 == 4)")
    check((3 * Fraction(6, 7) - 2) / (2 * (1 - Fraction(6, 7))) == Fraction(2), "Thm 3 h_wit: h_vert(6/7) == 2")

    # 8. Concrete stress fixtures across Regimes 1, 2, 3
    for pv, hv in [
        (Fraction(1, 20), Fraction(1, 5)),
        (Fraction(1, 5), Fraction(49, 100)),
        (Fraction(1, 2), Fraction(99, 100)),
        (Fraction(3, 5), Fraction(6, 5)),
    ]:
        al1 = (2 - pv) / (2 * (1 - pv))
        c1 = (1 - pv) * hv / ((2 - pv) * pv)
        check(4 * (1 - pv) * c1 * al1 * al1 >= 1, f"Thm 3 R1 fixture p={pv}, h={hv}: 4qca^2 >= 1")
        m1, m2, m3 = sylvester_pd_3x3(build_M_nc(pv, hv, c1, al1))
        check(m1 > 0 and m2 > 0 and m3 > 0, f"Thm 3 R1 fixture p={pv}, h={hv}: M_nc strictly PD")

    for pv, hv, alv in [
        (Fraction(2, 3), Fraction(14, 10), Fraction(185, 100)),
        (Fraction(4, 5), Fraction(178, 100), Fraction(166, 100)),
        (Fraction(9, 10), Fraction(197, 100), Fraction(142, 100)),
    ]:
        qcv = Fraction(1) - pv
        Dv = 2 * alv - 1 - qcv * alv * alv
        Ev = 2 * alv - 1 - (1 - pv + pv * pv) * alv * alv
        check(Ev > 0 and Dv > 0, f"Thm 3 R2 fixture p={pv}: alpha in (alpha_-, alpha_+)")
        cv = hv * (1 + qcv * alv) / (4 * qcv * alv * Dv)
        check(4 * qcv * cv * alv * alv >= 1, f"Thm 3 R2 fixture p={pv}: 4qca^2 >= 1")
        m1, m2, m3 = sylvester_pd_3x3(build_M_nc(pv, hv, cv, alv))
        check(m1 > 0 and m2 > 0 and m3 > 0, f"Thm 3 R2 fixture p={pv}, h={hv}: M_nc strictly PD")

    for pv, hv in [
        (Fraction(19, 20), Fraction(1999, 1000)),
        (Fraction(49, 50), Fraction(1999, 1000)),
    ]:
        qcv = Fraction(1) - pv
        al2 = (2 - pv) / (3 * pv - 2)
        c2 = ((3 * pv - 2) ** 2) / (4 * qcv * (pv * pv + 4 * pv - 4))
        check(4 * qcv * c2 * al2 * al2 > 1, f"Thm 3 R3 fixture p={pv}: 4qca^2 > 1")
        m1, m2, m3 = sylvester_pd_3x3(build_M_nc(pv, hv, c2, al2))
        check(m1 > 0 and m2 > 0 and m3 > 0, f"Thm 3 R3 fixture p={pv}, h={hv}: M_nc strictly PD")

    # 9. Indefinite witnesses across all three constrained regimes: (0, 2/3], (2/3, 6/7), [6/7, 1)
    # Regime (0, 2/3]:
    for pv, hv, n_odd in [
        (Fraction(1, 20), Fraction(23, 100), 1001),
        (Fraction(1, 5), Fraction(51, 100), 51),
        (Fraction(1, 2), Fraction(101, 100), 101),
        (Fraction(3, 5), Fraction(123, 100), 101),
        (Fraction(2, 3), Fraction(142, 100), 101),  # sqrt(2) ~ 1.4142
    ]:
        a_bar = Fraction(1, n_odd)
        M_div = build_M_PAGE(a_bar, Fraction(1), pv, hv)
        check(
            mat_det_3x3(mat_sub(mat_eye(3), M_div)) < 0,
            f"Thm 3(b) witness on (0, 2/3] p={pv}, h={hv}, n={n_odd}: det(I - M_nc) < 0",
        )
    # Regime (2/3, 6/7): e.g. p = 3/4 (h_disc = sqrt(23/8) ~ 1.6956) and p = 4/5 (h_disc = sqrt(7/2) ~ 1.8708)
    for pv, hv, a_bar in [
        (Fraction(3, 4), Fraction(17, 10), Fraction(29, 100)),   # a_v = (1/4)/(1/2*1.7) = 5/17 ~ 0.2941 in (0,1)
        (Fraction(4, 5), Fraction(188, 100), Fraction(53, 100)), # a_v = (2/5)/(2/5*1.88) = 25/47 ~ 0.5319 in (0,1)
    ]:
        check(hv * hv > h_disc_sq(pv), f"Thm 3(b) witness on (2/3, 6/7) p={pv}: h > h_disc")
        check(Fraction(0) < a_bar < Fraction(1), f"Thm 3(b) witness on (2/3, 6/7) p={pv}: a_bar in (0, 1)")
        M_div = build_M_PAGE(a_bar, Fraction(1), pv, hv)
        check(
            mat_det_3x3(mat_sub(mat_eye(3), M_div)) < 0,
            f"Thm 3(b) witness on (2/3, 6/7) p={pv}, h={hv}, a_bar={a_bar}: det(I - M_nc) < 0",
        )
    # Also check below h_disc on (2/3, 6/7): at p = 4/5, h = 9/5 < sqrt(7/2), vertex in (0, 1) has Q_nc(a_v) > 0!
    pv_chk, hv_chk = Fraction(4, 5), Fraction(9, 5)
    av_chk = (3 * pv_chk - 2) / (2 * (1 - pv_chk) * hv_chk)
    q_chk = (1 - pv_chk) * hv_chk * hv_chk * av_chk * av_chk + (2 - 3 * pv_chk) * hv_chk * av_chk + 2 * pv_chk - 2 * (1 - pv_chk) * hv_chk * hv_chk
    check(Fraction(0) < av_chk < Fraction(1) and q_chk > 0, "Thm 3(b) below h_disc at p=4/5, h=9/5: Q_nc(a_v) > 0")

    # Regime [6/7, 1): h > 2 with heterogeneous rational a_bar in (0, 1) near 1
    for pv, hv, a_bar in [
        (Fraction(6, 7), Fraction(201, 100), Fraction(999, 1000)),
        (Fraction(9, 10), Fraction(201, 100), Fraction(999, 1000)),
    ]:
        M_div = build_M_PAGE(a_bar, Fraction(1), pv, hv)
        check(
            mat_det_3x3(mat_sub(mat_eye(3), M_div)) < 0,
            f"Thm 3(b) witness on [6/7, 1) p={pv}, h={hv}, a_bar={a_bar}: det(I - M_nc) < 0",
        )

    # 10. Strict interval dominance h_nc^lyap(p) > h_Li(p) and convex-vs-nonconvex separation
    for pv in [Fraction(1, 100), Fraction(1, 20), Fraction(1, 5), Fraction(1, 2), Fraction(3, 5)]:
        h_nc = isqrt_interval(pv / (1 - pv))
        h_li = Interval(1) / (Interval(1) + isqrt_interval((1 - pv) / pv))
        h_cvx = (Interval(2 - 3 * pv) + isqrt_interval(2 * pv * (1 - pv)) * 2) / Interval(2 * (1 - pv))
        check(h_nc.lo > h_li.hi, f"Thm 3(a) strict interval: h_nc*({pv}) > h_Li({pv})")
        check(h_cvx.lo > h_nc.hi, f"Thm 3(c) strict interval: h_cvx*({pv}) > h_nc*({pv})")
    p_sm = Fraction(1, 100)
    h_nc_sm = isqrt_interval(p_sm / (1 - p_sm))
    h_cvx_sm = (Interval(2 - 3 * p_sm) + isqrt_interval(2 * p_sm * (1 - p_sm)) * 2) / Interval(2 * (1 - p_sm))
    ratio_sm = h_cvx_sm / h_nc_sm
    check(ratio_sm.lo > Fraction(11), "Thm 3(c): separation ratio at p=1/100 exceeds 11")


def verify_theorem_4() -> None:
    """Verify Theorem 4(a)-(c): Epoch-Based SARAH exact finite-m (all h including h=1, h=2, h>2),
    infinite-m limit on (0, 2), m=2 sharp ceilings, and exact m=2, p=1/2 ordering.
    """
    a, h = Poly.var("a"), Poly.var("h")

    # 1. Verify exact finite-m closed form (all h > 0, including h=1, h=2, and h>2) against direct expansion
    def direct_Exm2(m_val: int, av: Fraction, hv: Fraction) -> Fraction:
        r1 = Fraction(1) - av * hv
        r2 = Fraction(1) - 2 * av * hv + av * hv * hv
        es = sum((r1 ** j for j in range(m_val)), Fraction(0))
        es2 = sum((r2 ** j for j in range(m_val)), Fraction(0))
        for j in range(m_val):
            for l in range(j + 1, m_val):
                es2 += 2 * (r2 ** j) * (r1 ** (l - j))
        return Fraction(1) - 2 * av * hv * es + (av * hv) ** 2 * es2

    def closed_Exm2(m_val: int, av: Fraction, hv: Fraction) -> Fraction:
        if hv == 1:
            return Fraction(1) - av + av * (1 - 2 * m_val) * ((Fraction(1) - av) ** m_val)
        if hv == 2:
            r = Fraction(1) - 2 * av
            return Fraction(1) - 2 * (1 + r) * (1 - (r ** m_val)) + m_val * (1 - r * r)
        r1 = Fraction(1) - av * hv
        r2 = Fraction(1) - av * hv * (2 - hv)
        return (
            (1 - av) * hv / (2 - hv)
            - 2 * (1 - av) * hv / (1 - hv) * (r1 ** m_val)
            + (2 - 3 * av * hv + av * hv * hv) / ((2 - hv) * (1 - hv)) * (r2 ** m_val)
        )

    def closed_rand_h2(m_val: int, av: Fraction) -> Fraction:
        r = Fraction(1) - 2 * av
        return (
            Fraction(1)
            - 2 * (1 + r)
            + 2 * (1 + r) * (1 - (r ** (m_val + 1))) / ((m_val + 1) * (1 - r))
            + Fraction(m_val, 2) * (1 - r * r)
        )

    for m_val in range(1, 9):
        for av in [Fraction(1, 10), Fraction(1, 3), Fraction(4, 7), Fraction(7, 8), Fraction(1)]:
            for hv in [Fraction(1, 2), Fraction(1), Fraction(5, 4), Fraction(7, 4), Fraction(19, 10), Fraction(2), Fraction(5, 2)]:
                d_val = direct_Exm2(m_val, av, hv)
                c_val = closed_Exm2(m_val, av, hv)
                check(d_val == c_val, f"Thm 4(a) exact match m={m_val}, a={av}, h={hv}")
                if hv <= 1:
                    check(d_val < 1, f"Thm 4(b) h<=1 universal contraction m={m_val}, a={av}, h={hv}")
            # Also verify exact Cesaro random-iterate closed form at h = 2
            d_rand_2 = (Fraction(1) + sum((direct_Exm2(t_i, av, Fraction(2)) for t_i in range(1, m_val + 1)), Fraction(0))) / (m_val + 1)
            check(d_rand_2 == closed_rand_h2(m_val, av), f"Thm 4(a) exact h=2 random-iterate match m={m_val}, a={av}")

    # 2. Verify exact algebraic rearrangement for h in (0, 1) universal contraction identity
    check(
        (2 - (2 - a) * h) * (1 - h) + 2 * (1 - a) * h * (2 - h) == 2 - 3 * a * h + a * (h ** 2),
        "Thm 4(b): exact positive decomposition identity for h in (0, 1)",
    )

    # 3. Verify explicit divergence witnesses across ALL THREE regimes above 1:
    # (i) 1 < h < 2 (inner-loop contracts, outer-epoch diverges for finite (m, n))
    for hv, n_val, m_val in [
        (Fraction(11, 10), 10, 250),
        (Fraction(21, 20), 20, 900),
        (Fraction(6, 5), 5, 100),
    ]:
        av = Fraction(1, n_val)
        r2 = Fraction(1) - av * hv * (2 - hv)
        check(Fraction(0) < r2 < Fraction(1), f"Thm 4(b) inner-loop estimator contracts at h={hv}, n={n_val}")
        last_ratio = closed_Exm2(m_val, av, hv)
        rand_ratio = (Fraction(1) + sum((closed_Exm2(t_i, av, hv) for t_i in range(1, m_val + 1)), Fraction(0))) / (m_val + 1)
        check(last_ratio > 1, f"Thm 4(b) Last-Iterate SARAH diverges at h={hv}, n={n_val}, m={m_val}")
        check(rand_ratio > 1, f"Thm 4(b) Random-Iterate SARAH diverges at h={hv}, n={n_val}, m={m_val}")

    # (ii) h = 2 exact finite-m witness: a = 7/8, m = 2 => last = 53/32 > 1, rand = 103/96 > 1!
    last_h2_wit = direct_Exm2(2, Fraction(7, 8), Fraction(2))
    rand_h2_wit = (Fraction(1) + direct_Exm2(1, Fraction(7, 8), Fraction(2)) + last_h2_wit) / 3
    check(last_h2_wit == Fraction(53, 32) and last_h2_wit > 1, "Thm 4(b) h=2 witness (a=7/8, m=2): last == 53/32 > 1")
    check(rand_h2_wit == Fraction(103, 96) and rand_h2_wit > 1, "Thm 4(b) h=2 witness (a=7/8, m=2): rand == 103/96 > 1")

    # (iii) h > 2 exact deterministic witness: a = 1 => (1 - h)^{2m} > 1 for all m >= 1
    for hv in [Fraction(21, 10), Fraction(5, 2), Fraction(3)]:
        for m_val in [1, 2, 3]:
            last_gt2 = closed_Exm2(m_val, Fraction(1), hv)
            rand_gt2 = (Fraction(1) + sum((closed_Exm2(t_i, Fraction(1), hv) for t_i in range(1, m_val + 1)), Fraction(0))) / (m_val + 1)
            check(last_gt2 == (Fraction(1) - hv) ** (2 * m_val) and last_gt2 > 1, f"Thm 4(b) h>2 (a=1) last diverges h={hv}, m={m_val}")
            check(rand_gt2 > 1, f"Thm 4(b) h>2 (a=1) rand diverges h={hv}, m={m_val}")

    # 4. Theorem 4(c): Exact m = 2 polynomials, sharp ceilings 7/4 and 47/24, and exact m=2, p=1/2 ordering!
    r1_p = 1 - a * h
    r2_p = 1 - 2 * a * h + a * (h ** 2)
    ex1_p = 1 - 2 * a * h + (a * h) ** 2
    es2_p = (1 + r2_p) + 2 * r1_p
    ex2_p = 1 - 2 * a * h * (1 + r1_p) + ((a * h) ** 2) * es2_p
    check(1 - ex1_p == a * h * (2 - a * h), "Thm 4(c): exact m=1 polynomial")
    check(1 - ex2_p == a * h * (4 - 6 * a * h + (4 - h) * ((a * h) ** 2)), "Thm 4(c): exact m=2 Last polynomial")
    check(2 - ex1_p - ex2_p == a * h * (6 - 7 * a * h + (4 - h) * ((a * h) ** 2)), "Thm 4(c): exact m=2 Rand polynomial")

    check(closed_Exm2(2, Fraction(16, 21), Fraction(7, 4)) == 1, "Thm 4(c): Last m=2 exact touchpoint (a=16/21, h=7/4)")
    check(closed_Exm2(2, Fraction(16, 21), Fraction(7, 4) + Fraction(1, 1000)) > 1, "Thm 4(c): Last m=2 diverges above 7/4")
    rand_m2_bdry = (Fraction(1) + closed_Exm2(1, Fraction(288, 329), Fraction(47, 24)) + closed_Exm2(2, Fraction(288, 329), Fraction(47, 24))) / 3
    check(rand_m2_bdry == 1, "Thm 4(c): Rand m=2 exact touchpoint (a=288/329, h=47/24)")
    rand_m2_above = (Fraction(1) + closed_Exm2(1, Fraction(288, 329), Fraction(47, 24) + Fraction(1, 1000)) + closed_Exm2(2, Fraction(288, 329), Fraction(47, 24) + Fraction(1, 1000))) / 3
    check(rand_m2_above > 1, "Thm 4(c): Rand m=2 diverges above 47/24")

    # Exact matched p = 1/m = 1/2 ordering: 7/4 < h_cvx*(1/2) = 1/2 + sqrt(2) < 47/24
    h_page_half = Interval(Fraction(1, 2)) + isqrt_interval(Fraction(2))
    check(Fraction(7, 4) < h_page_half.lo, "Thm 4(c): exact m=2, p=1/2 ordering 7/4 < h_cvx*(1/2)")
    check(h_page_half.hi < Fraction(47, 24), "Thm 4(c): exact m=2, p=1/2 ordering h_cvx*(1/2) < 47/24")


def verify_negative_controls() -> None:
    """Non-vacuous negative controls inside admissible domains matching exact error substrings."""
    # NC1: Convex PAGE strictly above frontier h_cvx*(1/3) = 7/4 fails M1 positivity
    def nc_convex_above_frontier() -> None:
        pv, hv = Fraction(1, 3), Fraction(18, 10)
        qcv = Fraction(1) - pv
        sv = hv / (2 * pv)
        rv = hv / pv
        bv = qcv * sv
        M1v = build_M1_convex(pv, hv, bv, sv, rv)
        m1, m2, m3 = sylvester_pd_3x3(M1v)
        check(m1 > 0 and m2 > 0 and m3 >= 0, "NC1: M1 PSD above convex frontier")

    expect_error(nc_convex_above_frontier, "NC1: M1 PSD above convex frontier", "Negative control 1 (Convex PAGE above 7/4)")

    # NC2: Nonconvex PAGE strictly above frontier h_nc*(1/2) = 1 fails M_nc positivity
    def nc_nonconvex_above_frontier() -> None:
        pv, hv = Fraction(1, 2), Fraction(105, 100)
        al1 = (2 - pv) / (2 * (1 - pv))
        c1 = (1 - pv) * hv / ((2 - pv) * pv)
        m1, m2, m3 = sylvester_pd_3x3(build_M_nc(pv, hv, c1, al1))
        check(m1 > 0 and m2 > 0 and m3 > 0, "NC2: M_nc PD above nonconvex frontier")

    expect_error(nc_nonconvex_above_frontier, "NC2: M_nc PD above nonconvex frontier", "Negative control 2 (Nonconvex PAGE above 1)")

    # NC3: PL showcase with inflated contraction rate rho = 1/10 > max feasible rate fails M_pl_plus PD
    def nc_pl_inflated_rate() -> None:
        Mpl = build_M_pl_plus(
            Fraction(1, 2), Fraction(1), Fraction(1, 20), Fraction(1, 10),
            Fraction(6), Fraction(69, 13), Fraction(5),
        )
        m1, m2, m3 = sylvester_pd_3x3(Mpl)
        check(m1 > 0 and m2 > 0 and m3 > 0, "NC3: M_pl_plus PD with inflated rho")

    expect_error(nc_pl_inflated_rate, "NC3: M_pl_plus PD with inflated rho", "Negative control 3 (Inflated PL rate)")

    # NC4: Matrix dimension mismatch guard triggers exact error
    def nc_dim_mismatch() -> None:
        mat_mul([[Fraction(1), Fraction(2)]], [[Fraction(1)]])

    expect_error(nc_dim_mismatch, "Matrix multiplication dimension mismatch", "Negative control 4 (Matrix dim guard)")

    # NC5: Interval division by zero guard triggers exact error
    def nc_div_zero() -> None:
        _ = Interval(1) / Interval(Fraction(-1, 2), Fraction(1, 2))

    expect_error(nc_div_zero, "Division by interval containing zero", "Negative control 5 (Interval div-by-zero guard)")

    # NC6: sylvester_pd_3x3 permutation guard rejects non-permutations with ValueError
    def nc_bad_perm_dup() -> None:
        sylvester_pd_3x3(mat_eye(3), order=(0, 0, 1))

    def nc_bad_perm_oob() -> None:
        sylvester_pd_3x3(mat_eye(3), order=(0, 1, 3))

    expect_error(nc_bad_perm_dup, "Invalid permutation order", "Negative control 6a (sylvester dup index)", exc_type=ValueError)
    expect_error(nc_bad_perm_oob, "Invalid permutation order", "Negative control 6b (sylvester OOB index)", exc_type=ValueError)

    # NC7: Poly constructor rejects noncanonical / invalid monomial keys with ValueError
    def nc_poly_unsorted() -> None:
        Poly({(("b", 1), ("a", 1)): Fraction(1)})

    def nc_poly_zero_exp() -> None:
        Poly({(("a", 0),): Fraction(1)})

    def nc_poly_dup_var() -> None:
        Poly({(("a", 1), ("a", 2)): Fraction(1)})

    expect_error(nc_poly_unsorted, "Noncanonical monomial key", "Negative control 7a (Poly unsorted monomial)", exc_type=ValueError)
    expect_error(nc_poly_zero_exp, "Invalid monomial exponent", "Negative control 7b (Poly zero exponent)", exc_type=ValueError)
    expect_error(nc_poly_dup_var, "Noncanonical monomial key", "Negative control 7c (Poly duplicate var)", exc_type=ValueError)

    # NC8: bisect_monotone_root rejects same-sign endpoints
    def nc_bisect_same_sign() -> None:
        bisect_monotone_root([Fraction(1), Fraction(0), Fraction(1)], Fraction(0), Fraction(1))

    expect_error(nc_bisect_same_sign, "Endpoint values do not strictly bracket a root", "Negative control 8 (Bisection same-sign endpoints)")

    # NC9: sub_rational rejects an identically zero denominator with ValueError
    def nc_sub_rational_zero_den() -> None:
        sub_rational(Poly.var("x"), "x", Poly.const(1), Poly.const(0))

    expect_error(nc_sub_rational_zero_den, "Zero denominator in sub_rational", "Negative control 9 (sub_rational zero denominator)", exc_type=ValueError)


def main() -> int:
    verify_lemmas()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_negative_controls()
    print(f"ALL {_CHECK_COUNT} EXACT CHECKS PASSED (ZERO FLOATS, ZERO ASSERTS).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
