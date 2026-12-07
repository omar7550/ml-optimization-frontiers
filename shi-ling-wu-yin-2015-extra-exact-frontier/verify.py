#!/usr/bin/env python3
"""Exact-oracle verification suite for Generalized EXTRA and Exact Diffusion.

Pure Python 3 standard library only (zero floats, zero complex numbers,
zero `assert` statements, `-O`-safe, fail-closed input validation).
"""

from fractions import Fraction
from math import comb, isqrt
import sys
import time


class VerificationError(RuntimeError):
    """Raised when an exact-oracle check fails."""


_PASS_COUNT = 0
_FAIL_COUNT = 0


def check(cond, label):
    """Record a genuine computed verification predicate (never pass a literal)."""
    global _PASS_COUNT, _FAIL_COUNT
    if not isinstance(cond, bool):
        raise TypeError(f"check() requires bool, got {type(cond).__name__} ({label})")
    if cond:
        _PASS_COUNT += 1
    else:
        _FAIL_COUNT += 1
        print(f"[FAIL] {label}", file=sys.stderr)


def to_frac(v):
    """Strictly coerce exact integers or Fractions to Fraction (reject bool/float)."""
    if isinstance(v, bool):
        raise TypeError("bool is not an exact rational")
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v, 1)
    raise TypeError(f"Expected int or Fraction, got {type(v).__name__}")


def is_exact_square_frac(q):
    """Return True iff q >= 0 is the square of a Fraction."""
    q = to_frac(q)
    if q < 0:
        return False
    rn = isqrt(q.numerator)
    rd = isqrt(q.denominator)
    return rn * rn == q.numerator and rd * rd == q.denominator


def frac_sqrt_if_exact(q):
    """Return exact Fraction sqrt(q) if q is a rational square, else None."""
    q = to_frac(q)
    if q < 0:
        return None
    rn = isqrt(q.numerator)
    rd = isqrt(q.denominator)
    if rn * rn == q.numerator and rd * rd == q.denominator:
        return Fraction(rn, rd)
    return None


class QExt:
    """Exact arithmetic in Q(sqrt(D)) with D > 0 a Fraction."""

    __slots__ = ("a", "b", "D")

    def __init__(self, a, b, D):
        self.a = to_frac(a)
        self.b = to_frac(b)
        self.D = to_frac(D)
        if self.D <= 0:
            raise ValueError(f"QExt requires D > 0, got {self.D}")

    @classmethod
    def from_val(cls, v, D):
        if isinstance(v, QExt):
            if v.D != to_frac(D):
                raise ValueError(f"Mismatched quadratic fields D={v.D} vs {D}")
            return v
        return cls(to_frac(v), Fraction(0), D)

    def _coerce(self, other):
        if isinstance(other, QExt):
            if other.D != self.D:
                raise ValueError(f"Mismatched quadratic fields D={self.D} vs {other.D}")
            return other
        return QExt(to_frac(other), Fraction(0), self.D)

    def __repr__(self):
        return f"QExt({self.a}, {self.b}, D={self.D})"

    def __neg__(self):
        return QExt(-self.a, -self.b, self.D)

    def __add__(self, other):
        o = self._coerce(other)
        return QExt(self.a + o.a, self.b + o.b, self.D)

    def __radd__(self, other):
        return self._coerce(other).__add__(self)

    def __sub__(self, other):
        o = self._coerce(other)
        return QExt(self.a - o.a, self.b - o.b, self.D)

    def __rsub__(self, other):
        return self._coerce(other).__sub__(self)

    def __mul__(self, other):
        o = self._coerce(other)
        return QExt(
            self.a * o.a + self.b * o.b * self.D,
            self.a * o.b + self.b * o.a,
            self.D,
        )

    def __rmul__(self, other):
        return self._coerce(other).__mul__(self)

    def inv(self):
        norm = self.a * self.a - self.b * self.b * self.D
        if norm == 0:
            if self.sign() == 0:
                raise ZeroDivisionError("Division by zero in QExt")
            # Can only happen if D is a rational square and a + b*sqrt(D) != 0 while a - b*sqrt(D) == 0.
            r = frac_sqrt_if_exact(self.D)
            if r is None:
                raise ZeroDivisionError("Zero norm in non-square QExt")
            val = self.a + self.b * r
            return QExt(Fraction(1) / val, Fraction(0), self.D)
        return QExt(self.a / norm, -self.b / norm, self.D)

    def __truediv__(self, other):
        o = self._coerce(other)
        return self * o.inv()

    def __rtruediv__(self, other):
        return self._coerce(other) * self.inv()

    def __pow__(self, n):
        if not isinstance(n, int) or isinstance(n, bool):
            raise TypeError("QExt exponent must be int")
        if n < 0:
            return self.inv() ** (-n)
        res = QExt(Fraction(1), Fraction(0), self.D)
        base = self
        exp = n
        while exp > 0:
            if exp & 1:
                res = res * base
            base = base * base
            exp >>= 1
        return res

    def sign(self):
        """Return -1, 0, or +1 for exact sign of a + b*sqrt(D) (with sqrt(D) > 0)."""
        r = frac_sqrt_if_exact(self.D)
        if r is not None:
            val = self.a + self.b * r
            return 1 if val > 0 else (-1 if val < 0 else 0)
        if self.a == 0 and self.b == 0:
            return 0
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        diff = self.a * self.a - self.b * self.b * self.D
        if self.a > 0:
            # a > 0, b < 0 => sign(a + b*sqrt(D)) = sign(a^2 - b^2 D)
            return 1 if diff > 0 else (-1 if diff < 0 else 0)
        # a < 0, b > 0 => sign(a + b*sqrt(D)) = sign(b^2 D - a^2)
        return -1 if diff > 0 else (1 if diff < 0 else 0)

    def __eq__(self, other):
        try:
            o = self._coerce(other)
        except (TypeError, ValueError):
            return False
        return (self - o).sign() == 0

    def __lt__(self, other):
        return (self - self._coerce(other)).sign() < 0

    def __le__(self, other):
        return (self - self._coerce(other)).sign() <= 0

    def __gt__(self, other):
        return (self - self._coerce(other)).sign() > 0

    def __ge__(self, other):
        return (self - self._coerce(other)).sign() >= 0


def scalar_zero(sample):
    if isinstance(sample, QExt):
        return QExt(Fraction(0), Fraction(0), sample.D)
    return Fraction(0)


def scalar_sign(v):
    if isinstance(v, QExt):
        return v.sign()
    v = to_frac(v)
    return 1 if v > 0 else (-1 if v < 0 else 0)


def validate_square_symmetric(M):
    """Fail-closed validation of a square symmetric exact matrix."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError("Matrix must be a non-empty list/tuple of rows")
    n = len(M)
    first = None
    out = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("Matrix is ragged or non-square")
        new_row = []
        for entry in row:
            if isinstance(entry, QExt):
                if first is None:
                    first = entry
                elif isinstance(first, QExt) and entry.D != first.D:
                    raise ValueError("Mismatched QExt fields in matrix")
                new_row.append(entry)
            else:
                f = to_frac(entry)
                new_row.append(f)
        out.append(new_row)
    if first is not None:
        D = first.D
        out = [[QExt.from_val(v, D) for v in row] for row in out]
    for i in range(n):
        for j in range(i + 1, n):
            if out[i][j] != out[j][i]:
                raise ValueError(f"Matrix is not symmetric at ({i}, {j})")
    return out


def ldl_classify(M):
    """Exact LDL^T classification for symmetric matrices over Fraction or QExt.

    Returns (status, pivots) where status in {'pd', 'psd', 'indefinite'}.
    Fail-closed: a zero pivot with any nonzero remaining off-diagonal entry
    immediately returns 'indefinite'.
    """
    A = validate_square_symmetric(M)
    n = len(A)
    zero = scalar_zero(A[0][0])
    work = [row[:] for row in A]
    pivots = []
    has_zero_pivot = False
    for k in range(n):
        piv = work[k][k]
        sgn = scalar_sign(piv)
        pivots.append(piv)
        if sgn < 0:
            return ("indefinite", pivots)
        if sgn == 0:
            for j in range(k + 1, n):
                if scalar_sign(work[j][k]) != 0:
                    return ("indefinite", pivots)
            has_zero_pivot = True
            continue
        for i in range(k + 1, n):
            lik = work[i][k] / piv
            for j in range(i, n):
                val = work[i][j] - lik * work[j][k]
                work[i][j] = val
                work[j][i] = val
            work[i][k] = zero
            work[k][i] = zero
    return ("psd" if has_zero_pivot else "pd", pivots)


def is_pd(M):
    status, _ = ldl_classify(M)
    return status == "pd"


def is_psd(M):
    status, _ = ldl_classify(M)
    return status in ("pd", "psd")


def _coerce_exact_scalar(v):
    """Accept int, Fraction, or QExt; reject bool, float, str, etc."""
    if isinstance(v, bool):
        raise TypeError("bool is not an exact scalar")
    if isinstance(v, (Fraction, QExt)):
        return v
    if isinstance(v, int):
        return Fraction(v, 1)
    raise TypeError(f"Expected int, Fraction, or QExt, got {type(v).__name__}")


def _validate_rect_matrix(M, name="matrix"):
    """Fail-closed validation of a non-empty rectangular exact matrix."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError(f"{name} must be a non-empty list/tuple of rows")
    first_row = M[0]
    if not isinstance(first_row, (list, tuple)) or len(first_row) == 0:
        raise ValueError(f"{name} rows must be non-empty lists/tuples")
    ncols = len(first_row)
    qext_sample = None
    out = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise ValueError(f"{name} is ragged (expected {ncols} columns per row)")
        new_row = []
        for entry in row:
            val = _coerce_exact_scalar(entry)
            if isinstance(val, QExt):
                if qext_sample is None:
                    qext_sample = val
                elif val.D != qext_sample.D:
                    raise ValueError(f"Mismatched QExt fields in {name}")
            new_row.append(val)
        out.append(new_row)
    if qext_sample is not None:
        D = qext_sample.D
        out = [[QExt.from_val(v, D) for v in row] for row in out]
    return out


def mat_mul(A, B):
    A_v = _validate_rect_matrix(A, "mat_mul(A)")
    B_v = _validate_rect_matrix(B, "mat_mul(B)")
    m = len(A_v)
    k = len(A_v[0])
    if len(B_v) != k:
        raise ValueError("Incompatible dimensions in mat_mul")
    p = len(B_v[0])
    sample = A_v[0][0]
    if isinstance(B_v[0][0], QExt):
        if isinstance(sample, QExt) and sample.D != B_v[0][0].D:
            raise ValueError("Mismatched QExt fields in mat_mul")
        sample = B_v[0][0]
    zero = scalar_zero(sample)
    res = []
    for i in range(m):
        row = []
        for j in range(p):
            acc = zero
            for t in range(k):
                acc = acc + A_v[i][t] * B_v[t][j]
            row.append(acc)
        res.append(row)
    return res


def mat_transpose(A):
    A_v = _validate_rect_matrix(A, "mat_transpose(A)")
    m = len(A_v)
    n = len(A_v[0])
    return [[A_v[i][j] for i in range(m)] for j in range(n)]


def mat_sub(A, B):
    A_v = _validate_rect_matrix(A, "mat_sub(A)")
    B_v = _validate_rect_matrix(B, "mat_sub(B)")
    if len(A_v) != len(B_v) or len(A_v[0]) != len(B_v[0]):
        raise ValueError("Dimension mismatch in mat_sub")
    return [
        [a - b for a, b in zip(ra, rb, strict=True)]
        for ra, rb in zip(A_v, B_v, strict=True)
    ]


def mat_vec(A, v):
    A_v = _validate_rect_matrix(A, "mat_vec(A)")
    if not isinstance(v, (list, tuple)) or len(v) != len(A_v[0]):
        raise ValueError("Incompatible vector length in mat_vec")
    v_c = [_coerce_exact_scalar(x) for x in v]
    sample = A_v[0][0]
    for x in v_c:
        if isinstance(x, QExt):
            if isinstance(sample, QExt) and sample.D != x.D:
                raise ValueError("Mismatched QExt fields in mat_vec")
            sample = x
    zero = scalar_zero(sample)
    out = []
    for row in A_v:
        acc = zero
        for a, x in zip(row, v_c, strict=True):
            acc = acc + a * x
        out.append(acc)
    return out


# ---------------------------------------------------------------------------
# Exact EXTRA / ED helper builders
# ---------------------------------------------------------------------------


def gamma_poly(lam, lt):
    """Exact phase-transition parabola Gamma(lam, lt)."""
    return (lt - lam) * (lt - lam) + 4 * lam - 12 * lt + 8


def build_extra_S(lam, lt, P, h0):
    """Build 3x3 EXTRA dissipation matrix S(P, h0) in (x, z, g)."""
    u2 = lt - lam
    AB = [
        [lt, -1, -1],
        [u2 * lt, 1 - u2, -u2],
    ]
    if isinstance(P[0][0], QExt):
        D = P[0][0].D
        AB = [[QExt.from_val(v, D) for v in row] for row in AB]
        two_over_h = QExt.from_val(2, D) / QExt.from_val(h0, D)
        M = [
            [P[0][0], P[0][1], QExt.from_val(-1, D)],
            [P[1][0], P[1][1], QExt.from_val(0, D)],
            [QExt.from_val(-1, D), QExt.from_val(0, D), two_over_h],
        ]
    else:
        AB = [[to_frac(v) for v in row] for row in AB]
        two_over_h = Fraction(2) / to_frac(h0)
        M = [
            [P[0][0], P[0][1], Fraction(-1)],
            [P[1][0], P[1][1], Fraction(0)],
            [Fraction(-1), Fraction(0), two_over_h],
        ]
    ABT_P_AB = mat_mul(mat_transpose(AB), mat_mul(P, AB))
    return mat_sub(M, ABT_P_AB)


def build_popov_S4(lam, lt, P, h, eta):
    """Build exact 4x4 Popov dissipation matrix in (x_k, x_{k-1}, g_{k-1}, g_k)."""
    lam = to_frac(lam)
    lt = to_frac(lt)
    h = to_frac(h)
    eta = to_frac(eta)
    P = validate_square_symmetric(P)
    AB = [
        [1 + lam, -lt, Fraction(1), Fraction(-1)],
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
    ]
    # Supply rate sigma = 2 g_k x_k - (2/h) g_k^2 + eta (g_k(x_k - x_{k-1}) - (1/(2h))(g_k - g_{k-1})^2)
    # In quadratic form (x_k, x_{k-1}, g_{k-1}, g_k)^T (-Sigma) (...) + P_pad - AB^T P AB:
    c_xk_gk = -(1 + eta / 2)
    c_xm_gk = eta / 2
    c_gm_gm = eta / (2 * h)
    c_gm_gk = -eta / (2 * h)
    c_gk_gk = (2 + eta / 2) / h
    M = [
        [P[0][0], P[0][1], P[0][2], c_xk_gk],
        [P[1][0], P[1][1], P[1][2], c_xm_gk],
        [P[2][0], P[2][1], P[2][2] + c_gm_gm, c_gm_gk],
        [c_xk_gk, c_xm_gk, c_gm_gk, c_gk_gk],
    ]
    ABT_P_AB = mat_mul(mat_transpose(AB), mat_mul(P, AB))
    return mat_sub(M, ABT_P_AB)


def build_sc_S3(lam, lt, q, h, rho, P):
    """Build exact 3x3 loop-shifted strongly convex contraction dissipation matrix."""
    lam = to_frac(lam)
    lt = to_frac(lt)
    q = to_frac(q)
    h = to_frac(h)
    rho = to_frac(rho)
    P = validate_square_symmetric(P)
    u2 = lt - lam
    AB = [
        [lt - q * h, Fraction(-1), Fraction(-1)],
        [u2 * (lt - q * h), 1 - u2, -u2],
    ]
    b_val = Fraction(2) / (h * (1 - q))
    r2 = rho * rho
    M = [
        [r2 * P[0][0], r2 * P[0][1], Fraction(-1)],
        [r2 * P[1][0], r2 * P[1][1], Fraction(0)],
        [Fraction(-1), Fraction(0), b_val],
    ]
    ABT_P_AB = mat_mul(mat_transpose(AB), mat_mul(P, AB))
    return mat_sub(M, ABT_P_AB)


def build_ed_S(lam, lt, P, h0):
    """Build exact 3x3 Exact Diffusion / NIDS dissipation matrix in (x, z, g)."""
    lam = to_frac(lam)
    lt = to_frac(lt)
    h0 = to_frac(h0)
    P = validate_square_symmetric(P)
    u2 = lt - lam
    AB = [
        [lt, Fraction(-1), -lt],
        [u2 * lt, 1 - u2, -u2 * lt],
    ]
    M = [
        [P[0][0], P[0][1], Fraction(-1)],
        [P[1][0], P[1][1], Fraction(0)],
        [Fraction(-1), Fraction(0), Fraction(2) / h0],
    ]
    ABT_P_AB = mat_mul(mat_transpose(AB), mat_mul(P, AB))
    return mat_sub(M, ABT_P_AB)


# ---------------------------------------------------------------------------
# Exact Bivariate Bernstein Positivity on [lam_lo, lam_hi] x [c_lo, c_hi]
# ---------------------------------------------------------------------------


def poly_P_rho_monomials(q, th, h, rho):
    """Return 2D monomial table C[i][j] for P_rho(c; lam) = sum C[i][j] lam^i c^j.

    Degree <= 2 in lam and <= 2 in c, exact over Fraction.
    """
    q = to_frac(q)
    th = to_frac(th)
    h = to_frac(h)
    rho = to_frac(rho)
    r2 = rho * rho
    # lt(lam) = th + (1 - th) * lam = l0 + l1 * lam
    l0 = th
    l1 = 1 - th

    # Helper to add linear/quadratic polynomials in lam: (c0, c1, c2)
    def add_p(p, s):
        return (p[0] + s[0], p[1] + s[1], p[2] + s[2])

    def mul_lin(a0, a1, b0, b1):
        return (a0 * b0, a0 * b1 + a1 * b0, a1 * b1)

    def scale_p(p, k):
        return (p[0] * k, p[1] * k, p[2] * k)

    # A_rho(lam) = 2 rho^2 (2 lt - (1+q) h)
    A_p = (2 * r2 * (2 * l0 - (1 + q) * h), 2 * r2 * (2 * l1), Fraction(0))

    # B_rho(lam) = -2 (1+lam) rho (rho^2 + lt) + (1+q) h rho (rho^2 + 1 + lam + lt) - 2 q h^2 rho
    term1 = scale_p(mul_lin(Fraction(1), Fraction(1), r2 + l0, l1), -2 * rho)
    term2 = (
        (1 + q) * h * rho * (r2 + 1 + l0),
        (1 + q) * h * rho * (1 + l1),
        Fraction(0),
    )
    term3 = (-2 * q * h * h * rho, Fraction(0), Fraction(0))
    B_p = add_p(add_p(term1, term2), term3)

    # C_rho(lam) = (rho^2 - lt)^2 + (1+lam)^2 rho^2 + (1+q) h (-lam rho^2 - lt) + q h^2 (rho^2 + 1)
    t1 = mul_lin(r2 - l0, -l1, r2 - l0, -l1)
    t2 = scale_p(mul_lin(Fraction(1), Fraction(1), Fraction(1), Fraction(1)), r2)
    t3 = (-(1 + q) * h * l0, -(1 + q) * h * (r2 + l1), Fraction(0))
    t4 = (q * h * h * (r2 + 1), Fraction(0), Fraction(0))
    C_p = add_p(add_p(add_p(t1, t2), t3), t4)

    # Table[i][j] = coeff of lam^i * c^j
    return [
        [C_p[0], B_p[0], A_p[0]],
        [C_p[1], B_p[1], A_p[1]],
        [C_p[2], B_p[2], A_p[2]],
    ]


def poly_P_rho_monomials_qext(q, th, h, rho, D):
    """Return 2D monomial table C[i][j] over Q(sqrt(D)) for P_rho(c; lam)."""
    D = to_frac(D)
    q = QExt.from_val(q, D)
    th = QExt.from_val(th, D)
    h = QExt.from_val(h, D)
    rho = QExt.from_val(rho, D)
    one = QExt.from_val(1, D)
    zero = QExt.from_val(0, D)
    r2 = rho * rho
    l0 = th
    l1 = one - th

    def add_p(p, s):
        return (p[0] + s[0], p[1] + s[1], p[2] + s[2])

    def mul_lin(a0, a1, b0, b1):
        return (a0 * b0, a0 * b1 + a1 * b0, a1 * b1)

    def scale_p(p, k):
        return (p[0] * k, p[1] * k, p[2] * k)

    A_p = (2 * r2 * (2 * l0 - (one + q) * h), 2 * r2 * (2 * l1), zero)
    term1 = scale_p(mul_lin(one, one, r2 + l0, l1), -2 * rho)
    term2 = (
        (one + q) * h * rho * (r2 + one + l0),
        (one + q) * h * rho * (one + l1),
        zero,
    )
    term3 = (-2 * q * h * h * rho, zero, zero)
    B_p = add_p(add_p(term1, term2), term3)

    t1 = mul_lin(r2 - l0, -l1, r2 - l0, -l1)
    t2 = scale_p(mul_lin(one, one, one, one), r2)
    t3 = (-(one + q) * h * l0, -(one + q) * h * (r2 + l1), zero)
    t4 = (q * h * h * (r2 + one), zero, zero)
    C_p = add_p(add_p(add_p(t1, t2), t3), t4)

    return [
        [C_p[0], B_p[0], A_p[0]],
        [C_p[1], B_p[1], A_p[1]],
        [C_p[2], B_p[2], A_p[2]],
    ]


def eval_bivariate(M, lam, c):
    """Evaluate sum M[i][j] lam^i c^j strictly over exact int/Fraction (rejects float/bool/ragged)."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError("eval_bivariate requires a non-empty rectangular matrix")
    if not isinstance(M[0], (list, tuple)) or len(M[0]) == 0:
        raise ValueError("eval_bivariate rows must be non-empty lists/tuples")
    ncols = len(M[0])
    lam = to_frac(lam)
    c = to_frac(c)
    acc = Fraction(0)
    lp = Fraction(1)
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise ValueError("eval_bivariate received ragged matrix")
        cp = Fraction(1)
        for entry in row:
            acc += to_frac(entry) * lp * cp
            cp *= c
        lp *= lam
    return acc


def affine_shift_2d(M, lam0, dlam, c0, dc):
    """Re-expand P(lam0 + dlam*u, c0 + dc*v) into monomials in (u, v) on [0, 1]^2."""
    M_v = _validate_rect_matrix(M, "affine_shift_2d(M)")
    du = len(M_v) - 1
    dv = len(M_v[0]) - 1
    sample = M_v[0][0]
    scalars = [_coerce_exact_scalar(v) for v in (lam0, dlam, c0, dc)]
    for sv in scalars:
        if isinstance(sv, QExt):
            if isinstance(sample, QExt) and sample.D != sv.D:
                raise ValueError("Mismatched QExt fields in affine_shift_2d")
            sample = sv
    if isinstance(sample, QExt):
        D = sample.D
        M_v = [[QExt.from_val(v, D) for v in row] for row in M_v]
        lam0, dlam, c0, dc = (QExt.from_val(v, D) for v in scalars)
        zero = QExt(Fraction(0), Fraction(0), D)
    else:
        lam0, dlam, c0, dc = scalars
        zero = Fraction(0)
    out = [[zero for _ in range(dv + 1)] for _ in range(du + 1)]
    for i in range(du + 1):
        for j in range(dv + 1):
            coeff = M_v[i][j]
            if scalar_sign(coeff) == 0:
                continue
            for p in range(i + 1):
                u_fac = comb(i, p) * (lam0 ** (i - p)) * (dlam ** p)
                for r in range(j + 1):
                    v_fac = comb(j, r) * (c0 ** (j - r)) * (dc ** r)
                    out[p][r] = out[p][r] + coeff * u_fac * v_fac
    return out


def monomial_to_bernstein_2d(U):
    """Convert degree-(du, dv) monomial table on [0, 1]^2 to exact Bernstein table."""
    U_v = _validate_rect_matrix(U, "monomial_to_bernstein_2d(U)")
    du = len(U_v) - 1
    dv = len(U_v[0]) - 1
    zero = scalar_zero(U_v[0][0])
    B = [[zero for _ in range(dv + 1)] for _ in range(du + 1)]
    for a in range(du + 1):
        for b in range(dv + 1):
            acc = zero
            for p in range(a + 1):
                c_ap = Fraction(comb(a, p), comb(du, p))
                for r in range(b + 1):
                    c_br = Fraction(comb(b, r), comb(dv, r))
                    acc = acc + U_v[p][r] * (c_ap * c_br)
            B[a][b] = acc
    return B


def subdivided_bernstein_signs(M, lam_lo, lam_hi, c_lo, c_hi, n_lam, n_c):
    """Return (neg_count, zero_count, pos_count, min_b) over [lam_lo, lam_hi] x [c_lo, c_hi]."""
    if not isinstance(n_lam, int) or isinstance(n_lam, bool) or n_lam < 1:
        raise ValueError(f"n_lam must be an integer >= 1, got {n_lam!r}")
    if not isinstance(n_c, int) or isinstance(n_c, bool) or n_c < 1:
        raise ValueError(f"n_c must be an integer >= 1, got {n_c!r}")
    M_v = _validate_rect_matrix(M, "subdivided_bernstein(M)")
    lam_lo = to_frac(lam_lo)
    lam_hi = to_frac(lam_hi)
    c_lo = to_frac(c_lo)
    c_hi = to_frac(c_hi)
    if lam_lo > lam_hi or c_lo > c_hi:
        raise ValueError("Invalid inverted interval in subdivided_bernstein")
    dlam = (lam_hi - lam_lo) / n_lam
    dc = (c_hi - c_lo) / n_c
    neg_cnt = 0
    zero_cnt = 0
    pos_cnt = 0
    min_b = None
    for ix in range(n_lam):
        l0 = lam_lo + ix * dlam
        for iy in range(n_c):
            c0 = c_lo + iy * dc
            U = affine_shift_2d(M_v, l0, dlam, c0, dc)
            B = monomial_to_bernstein_2d(U)
            for row in B:
                for val in row:
                    sg = scalar_sign(val)
                    if sg < 0:
                        neg_cnt += 1
                    elif sg == 0:
                        zero_cnt += 1
                    else:
                        pos_cnt += 1
                    if min_b is None or val < min_b:
                        min_b = val
    return (neg_cnt, zero_cnt, pos_cnt, min_b)


def subdivided_bernstein_min(M, lam_lo, lam_hi, c_lo, c_hi, n_lam, n_c):
    """Compute exact lower bound on P over [lam_lo, lam_hi] x [c_lo, c_hi] via subdivision."""
    _, _, _, min_b = subdivided_bernstein_signs(M, lam_lo, lam_hi, c_lo, c_hi, n_lam, n_c)
    return min_b


# ---------------------------------------------------------------------------
# Section 0: Self-Tests & Negative Controls
# ---------------------------------------------------------------------------


def run_section_0():
    print("--- Section 0: Self-Tests & Negative Controls ---")

    # 1. Reject bool and float inputs in to_frac
    rejected_bool = False
    try:
        to_frac(True)
    except TypeError:
        rejected_bool = True
    check(rejected_bool, "S0.1 to_frac rejects bool")

    rejected_str = False
    try:
        to_frac("0.5")
    except TypeError:
        rejected_str = True
    check(rejected_str, "S0.2 to_frac rejects non-exact string input")

    # 2. Reject ragged and asymmetric matrices
    rejected_ragged = False
    try:
        ldl_classify([[1, 0], [0]])
    except ValueError:
        rejected_ragged = True
    check(rejected_ragged, "S0.3 ldl_classify rejects ragged matrix")

    rejected_mm_ragged = False
    try:
        mat_mul([[1, 2], [3]], [[1], [2]])
    except ValueError:
        rejected_mm_ragged = True
    check(rejected_mm_ragged, "S0.3b mat_mul rejects ragged matrix")

    rejected_mt_ragged = False
    try:
        mat_transpose([[1, 2], [3]])
    except ValueError:
        rejected_mt_ragged = True
    check(rejected_mt_ragged, "S0.3c mat_transpose rejects ragged matrix")

    rejected_aff_ragged = False
    try:
        affine_shift_2d([[1, 2], [3]], Fraction(0), Fraction(1), Fraction(0), Fraction(1))
    except ValueError:
        rejected_aff_ragged = True
    check(rejected_aff_ragged, "S0.3d affine_shift_2d rejects ragged matrix")

    rejected_eval_float = False
    runtime_float = 1 / 2
    try:
        eval_bivariate([[runtime_float]], Fraction(0), Fraction(0))
    except TypeError:
        rejected_eval_float = True
    check(
        rejected_eval_float and type(runtime_float).__name__ == "float",
        "S0.3e eval_bivariate rejects float coefficient",
    )

    rejected_nsub_zero = False
    try:
        subdivided_bernstein_min([[Fraction(1)]], Fraction(0), Fraction(1), Fraction(0), Fraction(1), 0, 1)
    except ValueError:
        rejected_nsub_zero = True
    check(rejected_nsub_zero, "S0.3f subdivided_bernstein_min rejects n_sub = 0")

    rejected_nsub_neg = False
    try:
        subdivided_bernstein_min([[Fraction(1)]], Fraction(0), Fraction(1), Fraction(0), Fraction(1), 1, -1)
    except ValueError:
        rejected_nsub_neg = True
    check(rejected_nsub_neg, "S0.3g subdivided_bernstein_min rejects n_sub = -1")

    rejected_signs_bad = False
    try:
        subdivided_bernstein_signs([[Fraction(1)]], Fraction(0), Fraction(1), Fraction(0), Fraction(1), 0, -1)
    except ValueError:
        rejected_signs_bad = True
    check(rejected_signs_bad, "S0.3h subdivided_bernstein_signs rejects n_sub <= 0")

    rejected_asym = False
    try:
        ldl_classify([[2, 1], [0, 2]])
    except ValueError:
        rejected_asym = True
    check(rejected_asym, "S0.4 ldl_classify rejects asymmetric matrix")

    # 3. Reject indefinite matrices including zero-pivot with nonzero off-diagonal
    st_indef, _ = ldl_classify([[1, 2], [2, 1]])
    check(st_indef == "indefinite", "S0.5 ldl_classify rejects indefinite [[1,2],[2,1]]")

    st_zoff, _ = ldl_classify([[0, 1], [1, 5]])
    check(st_zoff == "indefinite", "S0.6 ldl_classify rejects zero-pivot nonzero-offdiag [[0,1],[1,5]]")

    st_psd, _ = ldl_classify([[1, 2], [2, 4]])
    check(st_psd == "psd", "S0.7 ldl_classify identifies rank-1 PSD [[1,2],[2,4]]")

    st_pd, _ = ldl_classify([[2, 1], [1, 2]])
    check(st_pd == "pd", "S0.8 ldl_classify identifies PD [[2,1],[1,2]]")

    # 4. Negative control: Regime I Lyapunov S_I is indefinite when Gamma < 0
    lam_neg = Fraction(-1, 2)
    lt_neg = Fraction(3, 4)
    gam_neg = gamma_poly(lam_neg, lt_neg)
    D_neg = 2 + lam_neg + lt_neg
    u2_neg = lt_neg - lam_neg
    qI = -2 * (1 - lt_neg) / D_neg
    rI = (1 - 2 * qI) / u2_neg
    pI = 1 - u2_neg * (1 + qI) / 2
    S_I_bad = build_extra_S(lam_neg, lt_neg, [[pI, qI], [qI, rI]], D_neg / 2)
    check(gam_neg < 0 and not is_psd(S_I_bad), "S0.9 Regime I S_I fails closed when Gamma < 0")

    # 5. Negative control: Uniform Popov discriminant q_theta(2) > 0 when theta > theta_unif(-1)
    th_too_big = Fraction(9, 10)  # > 0.888189
    x_max = Fraction(2)
    q_bad = (2 - th_too_big) ** 2 * x_max ** 2 - 8 * th_too_big * (2 - th_too_big) * (1 - th_too_big) * x_max - 32 * th_too_big * (1 - th_too_big)
    check(q_bad > 0, "S0.10 Uniform Popov bracket rejects theta=9/10 > theta_unif(-1)")

    # 6. Negative control: Canonical theta=1/2 cannot achieve overshot rate rho=9125/10000 on [-1/2, 1/2], q=1/10
    # At canonical theta=1/2, lam=-1/2 => lt=1/4. Check (1+q) rho^2 + q(1+lam) rho + q*lt - 1 < 0 at rho=9125/10000
    q_sc = Fraction(1, 10)
    rho_over = Fraction(9125, 10000)
    quad_canon = (1 + q_sc) * rho_over ** 2 + q_sc * (1 + Fraction(-1, 2)) * rho_over + q_sc * Fraction(1, 4) - 1
    check(quad_canon < 0, "S0.11 Canonical theta=1/2 strictly cannot attain overshot rho=0.9125")

    # 7. Negative control: Exact Diffusion diagonal P_ED fails at h=2 when lt > (2+lam)/3
    lam_ed = Fraction(0)
    lt_ed_bad = Fraction(7, 10)  # > 2/3
    u2_ed = lt_ed_bad - lam_ed
    P_ed_bad = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(2) / (u2_ed * (2 - u2_ed))]]
    S_ed_bad = build_ed_S(lam_ed, lt_ed_bad, P_ed_bad, Fraction(2))
    check(not is_psd(S_ed_bad), "S0.12 Exact Diffusion diagonal h=2 certificate fails closed when lt > (2+lam)/3")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Complete Exact C_{1/L} Frontier of Generalized EXTRA
# ---------------------------------------------------------------------------


def run_section_1():
    print("--- Section 1: Theorem 1 (Exact C_{1/L} Frontier of Generalized EXTRA) ---")

    # 1A. Regime I grid: indefinite (lt < 0), singular (lt = 0), under-relaxed, canonical, overshot Gamma >= 0, and exact Gamma = 0
    regime1_pts = [
        (Fraction(-9, 10), Fraction(-1, 2)),   # indefinite lt < 0
        (Fraction(-4, 5), Fraction(-1, 5)),    # indefinite lt < 0
        (Fraction(-1, 2), Fraction(-1, 10)),   # indefinite lt < 0
        (Fraction(-1, 1), Fraction(0, 1)),     # bipartite + singular lt = 0
        (Fraction(-1, 2), Fraction(0, 1)),     # singular lt = 0
        (Fraction(-1, 1), Fraction(1, 4)),     # canonical-ish bipartite
        (Fraction(-1, 2), Fraction(1, 4)),     # canonical theta=1/2
        (Fraction(0, 1), Fraction(1, 2)),      # canonical theta=1/2
        (Fraction(1, 2), Fraction(3, 4)),      # canonical theta=1/2
        (Fraction(-1, 1), Fraction(1, 3)),     # theta=2/3 (overshot!)
        (Fraction(0, 1), Fraction(2, 3)),      # theta=2/3 (overshot!)
        (Fraction(1, 2), Fraction(5, 6)),      # theta=2/3 (overshot!)
        (Fraction(1, 4), Fraction(3, 4)),      # overshot inside Regime I
        # Exact Gamma = 0 boundary point: 7 + 2*lam = 9 => lam = 1 (not in T);
        # 7 + 2*lam = 25/4 => lam = -3/8, lt = -3/8 + 6 - 5 = 5/8! Check Gamma(-3/8, 5/8) = 1 - 3/2 - 15/2 + 8 = 0!
        (Fraction(-3, 8), Fraction(5, 8)),     # exact boundary Gamma = 0!
    ]
    for lam, lt in regime1_pts:
        gam = gamma_poly(lam, lt)
        D = 2 + lam + lt
        u2 = lt - lam
        qI = -2 * (1 - lt) / D
        rI = (1 - 2 * qI) / u2
        pI = 1 - u2 * (1 + qI) / 2
        P_I = [[pI, qI], [qI, rI]]
        S_I = build_extra_S(lam, lt, P_I, D / 2)
        detP = pI * rI - qI * qI
        detP_formula = ((2 - u2) * (1 - 2 * qI) - u2 * qI) / (2 * u2)
        v0 = [Fraction(1), u2 / 2, D / 2]
        Sv0 = mat_vec(S_I, v0)
        minor12 = S_I[1][1] * S_I[2][2] - S_I[1][2] * S_I[1][2]
        check(
            gam >= 0
            and is_pd(P_I)
            and is_psd(S_I)
            and detP == detP_formula
            and all(x == 0 for x in Sv0)
            and minor12 == gam / (D * D)
            and S_I[2][2] == (gam + u2 * u2) / (4 * D),
            f"T1.RegimeI exact certificate at (lam={lam}, lt={lt})",
        )
        # 1D quadratic sharpness & prescribed initialization p(m) = lt - lam > 0
        p_m1_crit = 1 + (1 + lam - D / 2) + (lt - D / 2)
        h_over = D / 2 + Fraction(1, 20)
        p_m1_over = 1 + (1 + lam - h_over) + (lt - h_over)
        m_crit = lam - D / 2
        p_at_m_crit = m_crit * m_crit - (1 + lam - D / 2) * m_crit + (lt - D / 2)
        m_over = lam - h_over
        p_at_m_over = m_over * m_over - (1 + lam - h_over) * m_over + (lt - h_over)
        check(
            p_m1_crit == 0
            and p_m1_over < 0
            and p_at_m_crit == u2
            and p_at_m_over == u2
            and u2 > 0,
            f"T1.RegimeI 1D quadratic sharpness & p(m)=lt-lam>0 at ({lam}, {lt})",
        )

    # 1A-bis. Explicit prescribed EXTRA initialization replay at (lam=-1, lt=0), h=1/2, x^0=1
    # Must give x^1 = -3/2 and match x^k = (4/3)*(-1)^k - (1/3)*(1/2)^k exactly!
    x0_ex = Fraction(1)
    x1_ex = Fraction(-1) * x0_ex - Fraction(1, 2) * x0_ex  # = -3/2
    traj_ex = [x0_ex, x1_ex]
    for _ in range(9):
        traj_ex.append(Fraction(-1, 2) * traj_ex[-1] - Fraction(-1, 2) * traj_ex[-2])
    closed_ok = all(
        traj_ex[k] == Fraction(4, 3) * ((-1) ** k) - Fraction(1, 3) * (Fraction(1, 2) ** k)
        for k in range(len(traj_ex))
    )
    check(x1_ex == Fraction(-3, 2) and closed_ok, "T1.InitTrajectory exact replay at (-1,0), h=1/2: x^1=-3/2, c1=4/3, c2=-1/3")

    # 1B. Verify universal polynomial identities (31) at arbitrary off-root (lam, lt, u_inv)
    off_root_triples = [
        (Fraction(-1, 2), Fraction(3, 4), Fraction(2, 1)),
        (Fraction(0, 1), Fraction(4, 5), Fraction(3, 2)),
        (Fraction(1, 3), Fraction(5, 6), Fraction(7, 5)),
        (Fraction(-3, 5), Fraction(2, 5), Fraction(11, 7)),
    ]
    for lam, lt, u_inv in off_root_triples:
        u2 = lt - lam
        alpha_B = 1 + 2 * (1 - lt) * u_inv
        S22 = 2 * lt * u_inv - 1
        pII = 2 * lt - 1 + 2 * lt * (1 - lt) * u_inv
        qII = ((2 + lam - 3 * lt) + 2 * (1 - lt) * (1 + lam - 2 * lt) * u_inv) / (2 * u2)
        rII = alpha_B / u2
        Q2 = 4 * (1 - lt) ** 2 * ((1 + lam) ** 2 - 4 * lt)
        Q1 = 4 * (1 - lt) * (2 + lam - 5 * lt + lam * lam + lam * lt)
        Q0 = (2 - lam - lt) ** 2
        Delta = Q2 * u_inv * u_inv + Q1 * u_inv + Q0
        S11 = alpha_B + 2 * qII
        lhs_S = 4 * u2 * u2 * (S11 * S22 - qII * qII)
        lhs_P = 4 * u2 * (u2 * (pII * rII - qII * qII) - 1)
        check(lhs_S == -Delta and lhs_P == -Delta, f"T1.Eq31 exact off-root identity at ({lam}, {lt}, {u_inv})")

    # 1C. Regime II exact verification over Q(sqrt(D)) (both rational s and genuinely irrational s!)
    regime2_pts = [
        (Fraction(-1, 2), Fraction(3, 4)),    # D = 9/4 (rational s = 3/2, h0 = 1)
        (Fraction(-1, 1), Fraction(4, 5)),    # D = 9/5 (irrational s)
        (Fraction(-1, 5), Fraction(4, 5)),    # D = 13/5 (irrational s)
        (Fraction(0, 1), Fraction(17, 20)),   # D = 57/20 (irrational s)
        (Fraction(1, 2), Fraction(9, 10)),    # D = 17/5 (irrational s)
        (Fraction(-9, 10), Fraction(19, 20)), # extreme near-1 overshoot
    ]
    for lam, lt in regime2_pts:
        gam = gamma_poly(lam, lt)
        D = 2 + lam + lt
        u2 = lt - lam
        s = QExt(Fraction(0), Fraction(1), D)
        lam_q = QExt(lam, Fraction(0), D)
        lt_q = QExt(lt, Fraction(0), D)
        u2_q = lt_q - lam_q
        one_q = QExt(Fraction(1), Fraction(0), D)
        two_q = QExt(Fraction(2), Fraction(0), D)

        h0 = (two_q * (one_q - lt_q) * (two_q * s - QExt(3 + lam, 0, D))) / ((two_q - s) ** 2)
        gap_quad = QExt(D / 2, 0, D) - h0
        gap_formula = ((QExt(4 + lam - lt, 0, D) - two_q * s) ** 2) / (two_q * ((two_q - s) ** 2))
        check(gam < 0 and h0 > 0 and gap_quad > 0 and gap_quad == gap_formula, f"T1.RegimeII gap identity at ({lam}, {lt})")

        u_inv = one_q / h0
        Q2 = QExt(4 * (1 - lt) ** 2 * ((1 + lam) ** 2 - 4 * lt), 0, D)
        Q1 = QExt(4 * (1 - lt) * (2 + lam - 5 * lt + lam * lam + lam * lt), 0, D)
        Q0 = QExt((2 - lam - lt) ** 2, 0, D)
        Delta_val = Q2 * u_inv * u_inv + Q1 * u_inv + Q0
        disc_Q = Q1 * Q1 - 4 * Q2 * Q0
        disc_Q_formula = (QExt(8 * u2 * (1 - lt), 0, D) * s) ** 2
        check(Delta_val == 0 and disc_Q == disc_Q_formula, f"T1.RegimeII Delta(u_inv)=0 at ({lam}, {lt})")

        # Double root c_star strictly in (-1, 1) and endpoint derivative signs
        A_u = 4 * lt_q * u_inv - two_q
        B_u = QExt(D, 0, D) - QExt(2 * (1 + lam) * (1 + lt), 0, D) * u_inv
        c_star = -B_u / (two_q * A_u)
        Fp_m1 = QExt(6 + lam + lt, 0, D) - two_q * u_inv * QExt(1 + lam + 5 * lt + lam * lt, 0, D)
        Fp_p1 = QExt(-(2 - lam - lt), 0, D) + two_q * u_inv * QExt(3 * lt - 1 - lam - lam * lt, 0, D)
        check(A_u > 0 and c_star > -1 and c_star < 1 and Fp_m1 < 0 and Fp_p1 > 0, f"T1.RegimeII c_star in (-1,1) at ({lam}, {lt})")

        # Explicit closed-form P_II and rank-1 S_II
        alpha_B = one_q + two_q * (one_q - lt_q) * u_inv
        S22 = two_q * lt_q * u_inv - one_q
        pII = two_q * lt_q - one_q + two_q * lt_q * (one_q - lt_q) * u_inv
        qII = (QExt(2 + lam - 3 * lt, 0, D) + QExt(2 * (1 - lt) * (1 + lam - 2 * lt), 0, D) * u_inv) / (two_q * u2_q)
        rII = alpha_B / u2_q
        P_II = [[pII, qII], [qII, rII]]
        S_II = build_extra_S(lam_q, lt_q, P_II, h0)
        detP_II = pII * rII - qII * qII
        ell = [(one_q - lt_q) * S22, qII, S22]
        rank1_ok = True
        for i in range(3):
            for j in range(3):
                if S_II[i][j] * S22 != ell[i] * ell[j]:
                    rank1_ok = False
        check(
            is_pd(P_II) and detP_II == one_q / u2_q and is_psd(S_II) and rank1_ok,
            f"T1.RegimeII exact P_II > 0, det=1/u^2, rank-1 S_II at ({lam}, {lt})",
        )

        # Exact 2D linear 1/L-cocoercive rotated sharpness witness at z_star = c_star + i*y (y^2 = 1 - c_star^2)
        # Re(H(z_star)) = ((c_star - 1)*den_r + y^2 * den_i_y) / (den_r^2 + y^2 * den_i_y^2)
        y2 = one_q - c_star * c_star
        den_r = two_q * c_star * c_star - one_q - (one_q + lam_q) * c_star + lt_q
        den_i_y = two_q * c_star - (one_q + lam_q)
        den_norm2 = den_r * den_r + y2 * den_i_y * den_i_y
        re_H = ((c_star - one_q) * den_r + y2 * den_i_y) / den_norm2
        im_H_y = (den_r - (c_star - one_q) * den_i_y) / den_norm2
        # Check boundary cocoercivity: Re(1/b_star) = -h0 * Re(H(z_star)) == 1 (exact L=1) and Im(H) != 0!
        check(-h0 * re_H == one_q and y2 > 0 and im_H_y != 0, f"T1.RegimeII 2D witness exact boundary cocoercivity at ({lam}, {lt})")

        # Verify radial derivative z_star * H'(z_star) is purely real and strictly positive!
        # Let z = c + i y, H = (z - 1) / D(z), z H'(z) = z*(D(z) - (z-1)D'(z)) / D(z)^2
        # Numerator N2 = z * (z^2 - (1+lam)z + lt - (z-1)(2z - 1 - lam)) = z * (-z^2 + 2z + lt - 1 - lam)
        # Compute N2 * conj(D)^2 where D = den_r + i y den_i_y:
        # First compute (-z^2 + 2z + lt - 1 - lam) = r1 + i y i1:
        r1 = -(two_q * c_star * c_star - one_q) + two_q * c_star + lt_q - one_q - lam_q
        i1 = -two_q * c_star + two_q
        # Multiply by z = c_star + i y:
        nr = c_star * r1 - y2 * i1
        ni = c_star * i1 + r1
        # conj(D)^2 = (den_r^2 - y2*den_i_y^2) + i y (-2*den_r*den_i_y)
        dr2 = den_r * den_r - y2 * den_i_y * den_i_y
        di2 = -two_q * den_r * den_i_y
        zHp_re = (nr * dr2 - y2 * ni * di2) / (den_norm2 * den_norm2)
        zHp_im_y = (nr * di2 + ni * dr2) / (den_norm2 * den_norm2)
        check(zHp_im_y == 0 and zHp_re > 0, f"T1.RegimeII exact Hopf crossing z*H'(z) in (0,inf) at ({lam}, {lt})")

        # Unconditional strictly 1/L-cocoercive unstable witness at h = (11/10)*h0 using r = 1001/1000 > 1!
        r_mag = QExt(Fraction(1001, 1000), 0, D)
        h_test = QExt(Fraction(11, 10), 0, D) * h0
        # z_r = r * (c + i y): D(z_r) = r^2(2c^2 - 1) - (1+lam)r c + lt + i y (2 r^2 c - (1+lam) r)
        zr_den_r = r_mag * r_mag * (two_q * c_star * c_star - one_q) - (one_q + lam_q) * r_mag * c_star + lt_q
        zr_den_i_y = two_q * r_mag * r_mag * c_star - (one_q + lam_q) * r_mag
        zr_den_n2 = zr_den_r * zr_den_r + y2 * zr_den_i_y * zr_den_i_y
        # N(z_r) = (r c - 1) + i y r
        zr_re_H = ((r_mag * c_star - one_q) * zr_den_r + y2 * r_mag * zr_den_i_y) / zr_den_n2
        re_inv_b_eps = -h_test * zr_re_H
        check(re_inv_b_eps > one_q, f"T1.RegimeII strict 1/L-cocoercive r=1.001 unstable witness at h=1.1*h0 ({lam}, {lt})")

    # 1D. Exact bipartite optimal overshooting in Q(sqrt(3))
    D3 = Fraction(3)
    s_star = QExt(3, -1, D3)  # 3 - sqrt(3)
    h_bipartite = (4 * (2 - s_star * s_star) * (s_star - 1)) / ((2 - s_star) ** 2)
    h_bipartite_expected = QExt(-20, 12, D3)  # 12*sqrt(3) - 20
    lt_star = s_star * s_star - 1
    th_star = (lt_star + 1) / 2
    deriv_num = s_star * s_star - 6 * s_star + 6
    check(
        deriv_num == 0
        and lt_star == QExt(11, -6, D3)
        and th_star == QExt(6, -3, D3)
        and h_bipartite == h_bipartite_expected
        and h_bipartite > QExt(Fraction(7846, 10000), 0, D3)
        and h_bipartite < QExt(Fraction(7847, 10000), 0, D3),
        "T1.Part3 exact bipartite optimum in Q(sqrt(3)): h* = 12*sqrt(3) - 20",
    )


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Exact Popov Lyapunov & Gradient-vs-Cocoercive Separation
# ---------------------------------------------------------------------------


def run_section_2():
    print("--- Section 2: Theorem 2 (Popov Functional Lyapunov & Separation) ---")

    # 2A. Consensus-mode exact Popov identity (39)-(40)
    for h in [Fraction(1, 4), Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(19, 10)]:
        for eta in [Fraction(0), Fraction(1, 2), Fraction(1, 1), Fraction(3, 1), Fraction(10, 1)]:
            c0 = (Fraction(2) / h - 1) / 2
            M_cons = [
                [(Fraction(2) / h - 1 + eta / h) / 2, eta * (1 - Fraction(1) / h) / 2],
                [eta * (1 - Fraction(1) / h) / 2, (Fraction(2) / h - 1 + eta / h) / 2],
            ]
            # Verify quadratic identity on arbitrary basis vectors (x1, g1, g1_prev)
            ident_ok = True
            for x1, g1, gm in [(Fraction(3), Fraction(-2), Fraction(5)), (Fraction(-1), Fraction(4), Fraction(7))]:
                x1_next = x1 - g1
                lhs = (x1 * x1 + c0 * gm * gm) - (x1_next * x1_next + c0 * g1 * g1) - (
                    2 * g1 * x1 - (2 / h) * g1 * g1 + eta * (g1 * (-gm) - (g1 - gm) ** 2 / (2 * h))
                )
                rhs = M_cons[0][0] * g1 * g1 + 2 * M_cons[0][1] * g1 * gm + M_cons[1][1] * gm * gm
                if lhs != rhs:
                    ident_ok = False
            check(ident_ok and is_pd(M_cons), f"T2.Lemma4.1 consensus Popov M_cons > 0 at h={h}, eta={eta}")

    # 2B. Exact polynomial factorization (47)-(49)
    poly_ok = True
    for lam, lt in [(Fraction(-1), Fraction(4, 5)), (Fraction(-1, 2), Fraction(3, 4)), (Fraction(0), Fraction(17, 20)), (Fraction(1, 3), Fraction(5, 6))]:
        h_q = (2 + lam + lt) / 2
        u2 = lt - lam
        gam = gamma_poly(lam, lt)
        for eta in [Fraction(0), Fraction(1), Fraction(5, 2)]:
            for t in [Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), Fraction(1)]:
                c = 1 - 2 * t
                D_c = 4 * lt * c * c - 2 * (1 + lam) * (1 + lt) * c + (1 - lt) ** 2 + (1 + lam) ** 2
                P_pop = 2 * (1 - c) * ((2 * c - lam - lt) - eta * (2 * c * c - (1 + lam) * c + lt - 1)) + (2 + eta * (1 - c)) / h_q * D_c
                r0 = u2 * u2 * (1 - t) + gam * t
                r1 = 2 * t * (4 * (2 + lam - lt) * t - (1 + lam) * u2)
                if h_q * P_pop != (1 + c) * (r0 + eta * r1):
                    poly_ok = False
    check(poly_ok, "T2.Eq47-49 exact Popov polynomial factorization")

    # 2C. Part (a) 3-line SOS identities (52) (lam > -1) and (53) (lam = -1)
    sos_ok = True
    for lam, lt in [(Fraction(-1, 2), Fraction(3, 4)), (Fraction(0), Fraction(17, 20)), (Fraction(1, 2), Fraction(99, 100)), (Fraction(-9, 10), Fraction(99, 100))]:
        u2 = lt - lam
        gam = gamma_poly(lam, lt)
        eta_star = (u2 * u2 - gam) / (2 * (1 + lam) * u2)
        t0 = (1 + lam) * u2 / (4 * (2 + lam - lt))
        const_term = u2 * (1 - lt) * (2 + lam + lt) / (2 + lam - lt)
        lead_term = 8 * eta_star * (2 + lam - lt)
        if not (eta_star > 0 and const_term > 0 and lead_term > 0):
            sos_ok = False
        for t in [Fraction(-1), Fraction(0), t0, Fraction(1, 2), Fraction(1)]:
            r_val = (u2 * u2 * (1 - t) + gam * t) + eta_star * (2 * t * (4 * (2 + lam - lt) * t - (1 + lam) * u2))
            if r_val != const_term + lead_term * (t - t0) ** 2:
                sos_ok = False
    check(sos_ok, "T2.Part(a) exact SOS identity (52) for lam > -1")

    sos_m1_ok = True
    for lt in [Fraction(1, 2), Fraction(4, 5), Fraction(99, 100)]:
        lam = Fraction(-1)
        u2 = lt - lam
        gam = gamma_poly(lam, lt)
        eta_star = (3 * lt - 1) ** 2 / ((1 - lt) * (1 + lt) ** 2)
        t_center = (1 + lt) ** 2 / (4 * (3 * lt - 1))
        const_term = (1 + lt) ** 2 / 2
        lead_term = 8 * eta_star * (1 - lt)
        if not (eta_star > 0 and const_term > 0 and lead_term > 0):
            sos_m1_ok = False
        for t in [Fraction(0), t_center, Fraction(1, 2), Fraction(1)]:
            r_val = (u2 * u2 * (1 - t) + gam * t) + eta_star * (2 * t * (4 * (2 + lam - lt) * t - (1 + lam) * u2))
            if r_val != const_term + lead_term * (t - t_center) ** 2:
                sos_m1_ok = False
    check(sos_m1_ok, "T2.Part(a) exact SOS identity (53) for lam = -1")

    # 2D. Concrete strictly positive rational 3x3 time-domain Popov Lyapunov matrices strictly exceeding h_{C_{1/L}}!
    popov_certs = [
        (
            "lam=-1/2, lt=3/4, h=11/10 > h_C1L=1",
            Fraction(-1, 2), Fraction(3, 4), Fraction(11, 10), Fraction(1),
            [[179, -32, 19], [-32, 104, -141], [19, -141, 113]], 200,
        ),
        (
            "lam=0, lt=17/20, h=7/5 > h_C1L (~1.161)",
            Fraction(0), Fraction(17, 20), Fraction(7, 5), Fraction(1),
            [[230, -102, 96], [-102, 168, -202], [96, -202, 189]], 200,
        ),
        (
            "lam=-1/2, lt=17/20, h=23/20 > h_C1L (~0.778)",
            Fraction(-1, 2), Fraction(17, 20), Fraction(23, 20), Fraction(3, 2),
            [[230, -48, 32], [-48, 169, -202], [32, -202, 124]], 200,
        ),
    ]
    for desc, lam, lt, h, eta, P_int, denom in popov_certs:
        P_pop = [[Fraction(v, denom) for v in row] for row in P_int]
        P_eff = [row[:] for row in P_pop]
        P_eff[2][2] += eta / (2 * h)
        S4 = build_popov_S4(lam, lt, P_pop, h, eta)
        # Also prove h > h_{C_{1/L}}(lam, lt) strictly in Q(sqrt(2 + lam + lt))!
        D = 2 + lam + lt
        s = QExt(0, 1, D)
        h_c1l = (2 * (1 - lt) * (2 * s - (3 + lam))) / ((2 - s) ** 2)
        check(
            is_pd(P_eff) and is_pd(S4) and QExt(h, 0, D) > h_c1l,
            f"T2.ConcretePopov 3x3 rational P_eff > 0 & S4 > 0 with h > h_C1L ({desc})",
        )

    # 2E. Part (b) Network-uniform Popov discriminant identity (56) and exact rational root brackets
    disc_ok = True
    for th in [Fraction(1, 2), Fraction(2, 3), Fraction(4, 5), Fraction(7, 8), Fraction(19, 20)]:
        eta = (2 - th) / th
        for x in [Fraction(1, 10), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)]:
            lam = 1 - x
            lt = th + (1 - th) * lam
            u2 = lt - lam
            gam = gamma_poly(lam, lt)
            # r(t) = a2 t^2 + a1 t + a0 from (55)
            a2 = 8 * (2 - th) / th * (2 - th * x)
            a1 = x * (2 * (2 - th) * x - 8 * th)
            a0 = th * th * x * x
            # Verify (55) matches (49) at t = 0, 1/2, 1
            for t in [Fraction(0), Fraction(1, 2), Fraction(1)]:
                r49 = (u2 * u2 * (1 - t) + gam * t) + eta * (2 * t * (4 * (2 + lam - lt) * t - (1 + lam) * u2))
                r55 = a2 * t * t + a1 * t + a0
                if r49 != r55:
                    disc_ok = False
            Delta_pop = a1 * a1 - 4 * a2 * a0
            Delta_formula = 4 * x * x * ((2 - th) ** 2 * x * x - 8 * th * (2 - th) * (1 - th) * x - 32 * th * (1 - th))
            if Delta_pop != Delta_formula:
                disc_ok = False
    check(disc_ok, "T2.Part(b) exact uniform Popov discriminant identity (55)-(56)")

    # Exact cubic brackets for theta_unif(lam_min)
    def q_brack(x, th):
        return (2 - th) ** 2 * x * x - 8 * th * (2 - th) * (1 - th) * x - 32 * th * (1 - th)

    brackets = [
        ("lam_min=-1 (x=2)", Fraction(2), Fraction(88818, 100000), Fraction(88819, 100000)),
        ("lam_min=-1/2 (x=3/2)", Fraction(3, 2), Fraction(93983, 100000), Fraction(93984, 100000)),
        ("lam_min=0 (x=1)", Fraction(1), Fraction(97304, 100000), Fraction(97305, 100000)),
    ]
    for name, x_max, th_lo, th_hi in brackets:
        check(
            q_brack(x_max, Fraction(1, 2)) < 0
            and q_brack(x_max, Fraction(2, 3)) < 0
            and q_brack(x_max, th_lo) < 0
            and q_brack(x_max, th_hi) > 0,
            f"T2.Part(b) exact rational bracket for theta_unif {name}",
        )

    # Check exact convexity polynomial f_x(v) = q_{1-v}(x) at v = 1/3 and v = 1/2
    conv_ok = True
    for x in [Fraction(1, 5), Fraction(1), Fraction(3, 2), Fraction(2)]:
        for v in [Fraction(0), Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)]:
            fx = 8 * x * v ** 3 + (x * x + 32) * v * v + (2 * x * x - 8 * x - 32) * v + x * x
            if fx != q_brack(x, 1 - v):
                conv_ok = False
    check(conv_ok, "T2.Part(b) exact strict-convexity substitution f_x(v) = q_{1-v}(x)")

    # 2F. Part (c) Corrected slow-mode asymptotic limit & exact 3-term SOS witness at th=1/2, eta=4, h=1/40
    # Verify P_Pop(1-2t; 1-x, 1-x/2, 1/40, 4) == (20x^2 - 322xt + 1328t^2) + t(240x^2 - 1888xt + 4352t^2) + 640t^2(x^2 + (1-4x)t)
    # on a 3x4 grid (uniquely determines degree <= (2,3) bivariate polynomial identically!).
    th_w = Fraction(1, 2)
    eta_w = Fraction(4, 1)
    h_w = Fraction(1, 40)
    sos_witness_ok = True
    for x in [Fraction(0), Fraction(1, 8), Fraction(1, 4)]:
        lam = 1 - x
        lt = th_w + (1 - th_w) * lam
        for t in [Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(1)]:
            c = 1 - 2 * t
            D_c = 4 * lt * c * c - 2 * (1 + lam) * (1 + lt) * c + (1 - lt) ** 2 + (1 + lam) ** 2
            lhs_w = 2 * (1 - c) * ((2 * c - lam - lt) - eta_w * (2 * c * c - (1 + lam) * c + lt - 1)) + (2 + eta_w * (1 - c)) / h_w * D_c
            rhs_w = (20 * x * x - 322 * x * t + 1328 * t * t) + t * (240 * x * x - 1888 * x * t + 4352 * t * t) + 640 * t * t * (x * x + (1 - 4 * x) * t)
            if lhs_w != rhs_w:
                sos_witness_ok = False
    disc1_w = 322 * 322 - 4 * 20 * 1328
    disc2_w = 1888 * 1888 - 4 * 240 * 4352
    check(
        sos_witness_ok and disc1_w == -2556 and disc2_w == -613376 and eta_w > Fraction(2) / th_w - 1,
        "T2.Part(c) exact 3-term SOS witness: Phi > 0 at th=1/2, eta=4 > 2/th-1, h=1/40 on [3/4, 1)",
    )
    # Verify exact slow-mode dynamic-term asymptotic formula (1-s)/(th*s^2)*[2(1-th) + th*(1-eta)*s]
    # by checking leading O(eps^2) coefficients:
    # (1-c) ~ th(1-s)/2 * eps, (2c - lam - lt) ~ (2(1-th) + th*s) * eps, (2c^2 - (1+lam)c + lt - 1) ~ th*s * eps, D(c) ~ (th*s)^2 * eps^2
    slow_lim_ok = True
    for th_s in [Fraction(1, 2), Fraction(7, 10), Fraction(4, 5)]:
        for eta_s in [Fraction(0), Fraction(1), Fraction(2) / th_s - 1, Fraction(4)]:
            for s_v in [Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)]:
                omc = th_s * (1 - s_v) / 2
                num_re = 2 * omc * (2 * (1 - th_s) + th_s * s_v)
                num_pop = -2 * eta_s * omc * (th_s * s_v)
                den_lead = (th_s * s_v) ** 2
                ratio = (num_re + num_pop) / den_lead
                expected = (1 - s_v) / (th_s * s_v * s_v) * (2 * (1 - th_s) + th_s * (1 - eta_s) * s_v)
                if ratio != expected:
                    slow_lim_ok = False
    check(slow_lim_ok, "T2.Part(c) exact slow-mode dynamic-term leading limit (45a)")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Strongly Convex Overshooting Acceleration (Remark 2)
# ---------------------------------------------------------------------------


def run_section_3():
    print("--- Section 3: Theorem 3 (Strongly Convex Overshooting Acceleration) ---")

    def rho_star_qext(lam_min, th, q):
        lt_min = th + (1 - th) * lam_min
        disc = q * q * (1 + lam_min) ** 2 + 4 * (1 + q) * (1 - q * lt_min)
        rho = (QExt(-q * (1 + lam_min), 0, disc) + QExt(0, 1, disc)) / (2 * (1 + q))
        h_s = (QExt(1, 0, disc) - rho) / q
        return rho, h_s, disc

    # 3A. Exact lower bound (57)-(60) and strict decrease d rho_star / d theta < 0
    for lam_min, q in [(Fraction(-1, 2), Fraction(1, 10)), (Fraction(-4, 5), Fraction(1, 10)), (Fraction(0), Fraction(1, 20))]:
        for th in [Fraction(1, 2), Fraction(3, 5), Fraction(7, 10)]:
            rho_s, h_s, disc = rho_star_qext(lam_min, th, q)
            lt_min = th + (1 - th) * lam_min
            # Verify quadratic (57) == 0 and p_L(-rho_s) == 0 at h = h_s
            q_res = (1 + q) * rho_s * rho_s + q * (1 + lam_min) * rho_s + q * lt_min - 1
            pL_mrho = rho_s * rho_s + (1 + lam_min) * rho_s + lt_min - h_s * (1 + rho_s)
            drho_dth = -QExt(q * (1 - lam_min), 0, disc) / (2 * (1 + q) * rho_s + q * (1 + lam_min))
            check(
                q_res == 0 and pL_mrho == 0 and rho_s > 0 and rho_s < 1 and drho_dth < 0,
                f"T3.LowerBound exact quadratic & d(rho*)/d(theta)<0 at lam={lam_min}, q={q}, th={th}",
            )

    # 3A-bis. Canonical radical verification: rho_star(-1/2, 1/4, 1/10) == (-1 + sqrt(1717))/44
    rho_canon, _, disc_canon = rho_star_qext(Fraction(-1, 2), Fraction(1, 2), Fraction(1, 10))
    # disc_canon = 1717/400 => sqrt(disc_canon) = sqrt(1717)/20; compare directly in Q(sqrt(1717)):
    rho_1717 = QExt(Fraction(-1, 44), Fraction(1, 44), Fraction(1717))
    q_res_1717 = (
        Fraction(11, 10) * rho_1717 * rho_1717
        + Fraction(1, 20) * rho_1717
        + Fraction(1, 40)
        - 1
    )
    check(
        disc_canon == Fraction(1717, 400)
        and q_res_1717 == 0
        and rho_1717 > Fraction(919015, 1000000)
        and rho_1717 < Fraction(919016, 1000000),
        "T3.CanonicalRadical exact rho*(1/2) = (-1 + sqrt(1717))/44 on [-1/2, 1/2], q=1/10",
    )

    # 3A-ter. Zero-gap attainment at exact (h*, rho*) via nonstrict KYP + nonnegative 8x8 Bernstein (exact zero_count == 1) + strict endpoint Jury!
    zero_gap_cases = [
        ("canon [-1/2, 1/2], q=1/10, th=1/2", Fraction(-1, 2), Fraction(1, 2), Fraction(1, 10), Fraction(1, 2)),
        ("SLWY  [-1/2, 1/2], q=1/10, th=3/5", Fraction(-1, 2), Fraction(1, 2), Fraction(1, 10), Fraction(3, 5)),
        ("over  [-1/2, 1/2], q=1/10, th=7/10", Fraction(-1, 2), Fraction(1, 2), Fraction(1, 10), Fraction(7, 10)),
        ("wide  [-4/5, 1/2], q=1/10, th=7/10", Fraction(-4, 5), Fraction(1, 2), Fraction(1, 10), Fraction(7, 10)),
    ]
    for zname, lam_lo, lam_hi, q, th in zero_gap_cases:
        rho_s, h_s, disc_s = rho_star_qext(lam_lo, th, q)
        # Strict endpoint Jury stability at lam_lo and lam_hi over Q(sqrt(disc_s))
        jury_s_ok = True
        for lam_ep in [lam_lo, lam_hi]:
            lt_ep = th + (1 - th) * lam_ep
            a1_s = -(QExt(1 + lam_ep, 0, disc_s) - q * h_s) / rho_s
            a0_s = (QExt(lt_ep, 0, disc_s) - q * h_s) / (rho_s * rho_s)
            if not (1 + a1_s + a0_s > 0 and 1 - a1_s + a0_s > 0 and a0_s > -1 and a0_s < 1):
                jury_s_ok = False
        # Exact consensus feasibility at (h*, rho*): rho* == 1 - q*h* >= h* - 1
        cons_s_ok = (rho_s == QExt(1, 0, disc_s) - q * h_s) and (rho_s >= h_s - QExt(1, 0, disc_s))
        # Exact 8x8 bivariate Bernstein over Q(sqrt(disc_s))
        M_q = poly_P_rho_monomials_qext(q, th, h_s, rho_s, disc_s)
        neg_c, zero_c, pos_c, min_bq = subdivided_bernstein_signs(M_q, lam_lo, lam_hi, Fraction(-1), Fraction(1), 8, 8)
        check(
            jury_s_ok and cons_s_ok and neg_c == 0 and zero_c == 1 and pos_c == 575 and min_bq == 0,
            f"T3.ZeroGap (h*, rho*) nonstrict KYP: strict Jury + 8x8 Bernstein (0 neg, 1 zero, 575 pos) ({zname})",
        )

    # 3B. Exact consensus weight c1* identity (62)-(64) + bivariate Bernstein + Jury + rational 2x2 P_rho!
    benchmarks = [
        (
            "[-1/2, 1/2], q=1/10, th=3/5 (SLWY Remark 2: (1.5I+W)/2.5)",
            Fraction(-1, 2), Fraction(1, 2), Fraction(1, 10), Fraction(3, 5),
            Fraction(22, 25), Fraction(9125, 10000), Fraction(1, 2),
            [[102, 26], [26, 184]], 200,
            [[121, -19], [-19, 443]], 200,
        ),
        (
            "[-1/2, 1/2], q=1/10, th=7/10 (beats th=3/5 too!)",
            Fraction(-1, 2), Fraction(1, 2), Fraction(1, 10), Fraction(7, 10),
            Fraction(19, 20), Fraction(9055, 10000), Fraction(3, 5),
            [[106, -12], [-12, 226]], 200,
            [[143, -29], [-29, 473]], 200,
        ),
        (
            "[-4/5, 1/2], q=1/10, th=7/10 (beats canonical th=1/2 by +29.9% decay)",
            Fraction(-4, 5), Fraction(1, 2), Fraction(1, 10), Fraction(7, 10),
            Fraction(77, 100), Fraction(9235, 10000), Fraction(1, 2),
            [[100, -41], [-41, 258]], 200,
            [[200, -51], [-51, 693]], 200,
        ),
    ]
    for desc, lam_lo, lam_hi, q, th, h, rho, ref_th, P_lo_int, d_lo, P_hi_int, d_hi in benchmarks:
        # 1. Prove certified rho < rho_star(ref_th) strictly via exact quadratic sign!
        ref_lt = ref_th + (1 - ref_th) * lam_lo
        ref_quad_at_rho = (1 + q) * rho * rho + q * (1 + lam_lo) * rho + q * ref_lt - 1
        check(ref_quad_at_rho < 0, f"T3.StrictAccel rho={rho} < rho*({ref_th}) ({desc})")

        # 2. Consensus mode exact weight c1* PSD check (62)-(64)
        a = 1 - q * h
        b = Fraction(2) / (h * (1 - q))
        r0 = rho * rho - a * a
        c1_star = (b * r0 + 2 * a) / (2 * rho * rho)
        M_cons_sc = [[c1_star * r0, c1_star * a - 1], [c1_star * a - 1, b - c1_star]]
        fact_lhs = b * r0 + 2 * a - 2 * rho
        fact_rhs = 2 * (rho - (1 - q * h)) * (rho - (h - 1)) / (h * (1 - q))
        check(
            c1_star > 0 and fact_lhs == fact_rhs and fact_lhs >= 0 and is_psd(M_cons_sc),
            f"T3.Consensus c1* exact PSD ({desc})",
        )

        # 3. Linear Jury stability of p_{cl,rho}(w; lam) at endpoints lam_lo, lam_hi
        jury_ok = True
        for lam_ep in [lam_lo, lam_hi]:
            lt_ep = th + (1 - th) * lam_ep
            a1 = -(1 + lam_ep - q * h) / rho
            a0 = (lt_ep - q * h) / (rho * rho)
            if not (1 + a1 + a0 > 0 and 1 - a1 + a0 > 0 and a0 > -1 and a0 < 1):
                jury_ok = False
        check(jury_ok, f"T3.Jury affine endpoint stability on [{lam_lo}, {lam_hi}] ({desc})")

        # 4. Exact 8x8 subdivided bivariate Bernstein positivity of P_rho(c; lam) on [lam_lo, lam_hi] x [-1, 1]
        M_poly = poly_P_rho_monomials(q, th, h, rho)
        # Spot-check monomial table matches direct formula (61) at 3 points
        spot_ok = True
        for lam_s, c_s in [(lam_lo, Fraction(-1)), ((lam_lo + lam_hi) / 2, Fraction(1, 3)), (lam_hi, Fraction(1))]:
            lt_s = th + (1 - th) * lam_s
            r2 = rho * rho
            A_v = 2 * r2 * (2 * lt_s - (1 + q) * h)
            B_v = -2 * (1 + lam_s) * rho * (r2 + lt_s) + (1 + q) * h * rho * (r2 + 1 + lam_s + lt_s) - 2 * q * h * h * rho
            C_v = (r2 - lt_s) ** 2 + (1 + lam_s) ** 2 * r2 + (1 + q) * h * (-lam_s * r2 - lt_s) + q * h * h * (r2 + 1)
            if eval_bivariate(M_poly, lam_s, c_s) != A_v * c_s * c_s + B_v * c_s + C_v:
                spot_ok = False
        min_b = subdivided_bernstein_min(M_poly, lam_lo, lam_hi, Fraction(-1), Fraction(1), 8, 8)
        check(spot_ok and min_b > 0, f"T3.Bernstein8x8 P_rho(c;lam) > 0 globally (min_B={min_b}) ({desc})")

        # 5. Concrete strictly positive rational 2x2 loop-shifted Lyapunov matrices at both endpoints!
        P_lo = [[Fraction(v, d_lo) for v in row] for row in P_lo_int]
        P_hi = [[Fraction(v, d_hi) for v in row] for row in P_hi_int]
        S_lo = build_sc_S3(lam_lo, th + (1 - th) * lam_lo, q, h, rho, P_lo)
        S_hi = build_sc_S3(lam_hi, th + (1 - th) * lam_hi, q, h, rho, P_hi)
        check(
            is_pd(P_lo) and is_pd(S_lo) and is_pd(P_hi) and is_pd(S_hi),
            f"T3.Concrete2x2 rational P_rho > 0 & S3 > 0 at endpoints ({desc})",
        )

    # 3C. Slow-mode complex-oscillation reversal & certified optimized-rate reversal on [0, 4/5], q=1/20
    lam_lo_r, lam_hi_r, q_r, th_r = Fraction(0), Fraction(4, 5), Fraction(1, 20), Fraction(7, 10)
    rho_sr, h_sr, disc_r = rho_star_qext(lam_lo_r, th_r, q_r)
    lt2_r = th_r + (1 - th_r) * lam_hi_r
    slow_sq = QExt(lt2_r, 0, disc_r) - QExt(q_r, 0, disc_r) * h_sr
    check(slow_sq > rho_sr * rho_sr, "T3.Reversal slow-mode sqrt(lt2 - q*h*) > rho* at [0,4/5], q=1/20, th=7/10")

    # Certified achievable intermediate rate at th = 1/2, h = 23/20, rho = 943/1000 on [0, 4/5], q = 1/20
    th_mid, h_mid, rho_mid = Fraction(1, 2), Fraction(23, 20), Fraction(943, 1000)
    a_mid = 1 - q_r * h_mid
    b_mid = Fraction(2) / (h_mid * (1 - q_r))
    r0_mid = rho_mid * rho_mid - a_mid * a_mid
    c1_mid = (b_mid * r0_mid + 2 * a_mid) / (2 * rho_mid * rho_mid)
    M_cons_mid = [[c1_mid * r0_mid, c1_mid * a_mid - 1], [c1_mid * a_mid - 1, b_mid - c1_mid]]
    jury_mid_ok = True
    for lam_ep in [lam_lo_r, lam_hi_r]:
        lt_ep = th_mid + (1 - th_mid) * lam_ep
        a1_m = -(1 + lam_ep - q_r * h_mid) / rho_mid
        a0_m = (lt_ep - q_r * h_mid) / (rho_mid * rho_mid)
        if not (1 + a1_m + a0_m > 0 and 1 - a1_m + a0_m > 0 and a0_m > -1 and a0_m < 1):
            jury_mid_ok = False
    M_poly_mid = poly_P_rho_monomials(q_r, th_mid, h_mid, rho_mid)
    min_b_mid = subdivided_bernstein_min(M_poly_mid, lam_lo_r, lam_hi_r, Fraction(-1), Fraction(1), 8, 8)
    # Universal lower bound for ALL h > 0 at th = 9/10: if h < 1 + th/2 = 29/20, lt2 - q*h > 49/50 - 29/400 = 363/400
    th_hi_rev = Fraction(9, 10)
    h_ceil_rev = 1 + th_hi_rev / 2
    lt2_hi_rev = th_hi_rev + (1 - th_hi_rev) * lam_hi_r
    lb_sq_910 = lt2_hi_rev - q_r * h_ceil_rev
    lb_sq_lim = Fraction(1) - q_r * Fraction(3, 2)  # = 37/40 as th -> 1-
    check(
        c1_mid > 0
        and is_psd(M_cons_mid)
        and jury_mid_ok
        and min_b_mid > 0
        and lb_sq_910 == Fraction(363, 400)
        and lb_sq_lim == Fraction(37, 40)
        and rho_mid * rho_mid < lb_sq_910 < lb_sq_lim,
        "T3.OptimizedReversal certified th=1/2 rate 0.943 strictly beats universal th>=9/10 lower bound sqrt(363/400)",
    )


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — Generalized Exact Diffusion / NIDS Phase Diagram
# ---------------------------------------------------------------------------


def run_section_4():
    print("--- Section 4: Theorem 4 (Exact Diffusion / NIDS Phase Diagram) ---")

    # 4A. Universal full-2/L diagonal Lyapunov across indefinite, singular, canonical, and theta <= 2/3 overshot
    ed_full2_pts = [
        (Fraction(-1, 1), Fraction(-1, 2)),    # bipartite + indefinite
        (Fraction(-9, 10), Fraction(-3, 5)),   # indefinite
        (Fraction(-1, 2), Fraction(-1, 4)),    # indefinite
        (Fraction(-1, 1), Fraction(0, 1)),     # bipartite + singular lt = 0
        (Fraction(-1, 2), Fraction(0, 1)),     # singular lt = 0
        (Fraction(-1, 1), Fraction(1, 3)),     # exact breakpoint lt = (2+lam)/3 at lam=-1!
        (Fraction(-1, 2), Fraction(1, 2)),     # exact breakpoint lt = (2+lam)/3 at lam=-1/2!
        (Fraction(0, 1), Fraction(2, 3)),      # exact breakpoint lt = (2+lam)/3 at lam=0!
        (Fraction(1, 2), Fraction(5, 6)),      # exact breakpoint lt = (2+lam)/3 at lam=1/2!
        (Fraction(1, 4), Fraction(1, 2)),      # interior under-relaxed
    ]
    for lam, lt in ed_full2_pts:
        u2 = lt - lam
        r = Fraction(2) / (u2 * (2 - u2))
        P_ed = [[Fraction(1), Fraction(0)], [Fraction(0), r]]
        S_ed = build_ed_S(lam, lt, P_ed, Fraction(2))
        # Verify exact determinant formula (71)
        sr = r * u2
        aw = 1 - lt * lt * (1 + u2 * sr)
        bwz = lt * (1 - (1 - u2) * sr)
        cz = (2 - u2) * sr - 1
        det_ed = aw * cz - bwz * bwz
        det_formula = (2 + lam - 3 * lt) * (2 + lam + lt) / ((2 - u2) ** 2)
        check(
            is_pd(P_ed) and is_psd(S_ed) and cz == 1 and det_ed == det_formula,
            f"T4.DiagonalED full-2/L certificate at (lam={lam}, lt={lt})",
        )

    # 4B. Exact breakpoint Gamma(lam, (2+lam)/3) = 4(1-lam)^2/9 > 0
    bp_ok = True
    for lam in [Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(9, 10)]:
        if gamma_poly(lam, (2 + lam) / 3) != Fraction(4, 9) * (1 - lam) ** 2:
            bp_ok = False
    check(bp_ok, "T4.Breakpoint exact identity Gamma(lam, (2+lam)/3) = 4(1-lam)^2/9")

    # 4C. Exact global factorization (72), maximizing largest-negative-root u_+(s) (68), and SOS margin (69) for indefinite lt < 0
    for lam, lt in [(Fraction(-1), Fraction(-1, 2)), (Fraction(-4, 5), Fraction(-1, 5)), (Fraction(-1, 2), Fraction(-1, 10))]:
        D = 2 + lam + lt
        s = QExt(0, 1, D)
        one_q = QExt(1, 0, D)
        M_re = ((2 + s) ** 2) / (2 * (1 - lt) * (3 + lam + 2 * s))
        u_plus = -M_re
        u_minus = -((2 - s) ** 2) / (2 * (1 - lt) * (3 + lam - 2 * s))
        Q2 = QExt(4 * (1 - lt) ** 2 * ((1 + lam) ** 2 - 4 * lt), 0, D)
        Q1 = QExt(4 * (1 - lt) * (2 + lam - 5 * lt + lam * lam + lam * lt), 0, D)
        Q0 = QExt((2 - lam - lt) ** 2, 0, D)
        # Verify global factorization (72) at arbitrary test u = 7/5
        u_test = QExt(Fraction(7, 5), 0, D)
        delta_test = Q2 * u_test * u_test + Q1 * u_test + Q0
        fac_test = (2 * (1 - lt) * (3 + lam + 2 * s) * u_test + (2 + s) ** 2) * (
            2 * (1 - lt) * (3 + lam - 2 * s) * u_test + (2 - s) ** 2
        )
        Delta_p = Q2 * u_plus * u_plus + Q1 * u_plus + Q0
        Delta_m = Q2 * u_minus * u_minus + Q1 * u_minus + Q0
        # Verify u_minus < u_plus < 0, exact gap formula, and double roots c(u_plus) in (-1, 1) while c(u_minus) > 1!
        gap_formula = (2 * s * (lt - lam)) / ((1 - lt) * ((3 + lam) ** 2 - 4 * D))
        c_u_plus = -(QExt(D, 0, D) - 2 * (1 + lam) * (1 + lt) * u_plus) / (2 * (4 * lt * u_plus - 2))
        c_u_minus = -(QExt(D, 0, D) - 2 * (1 + lam) * (1 + lt) * u_minus) / (2 * (4 * lt * u_minus - 2))
        abs_lt = -lt
        margin = one_q / (abs_lt * M_re) - 2
        margin_sos = (2 * ((s + 1 + lt) ** 2)) / (abs_lt * ((2 + s) ** 2))
        check(
            delta_test == fac_test
            and Delta_p == 0
            and Delta_m == 0
            and u_minus < u_plus < 0
            and (u_plus - u_minus) == gap_formula
            and c_u_plus > -1
            and c_u_plus < 1
            and c_u_minus > 1
            and M_re > 0
            and margin == margin_sos
            and margin > 0,
            f"T4.IndefiniteSOS exact factorization (72), largest-neg-root u_+(s) & SOS margin (68)-(69) at ({lam}, {lt})",
        )

    # 4D. Sharp degradation strictly below 2 when lt > (2+lam)/3 (e.g. theta = 3/4)
    for lam, lt in [(Fraction(-1), Fraction(1, 2)), (Fraction(0), Fraction(3, 4))]:
        h_quad_ed = (2 + lam + lt) / (2 * lt)
        # 1D quadratic B=L*I at h=2: p_ED(z) = z^2 - (1 + lam - 2*lt)z + (lt - 2*lt) = z^2 - (1 + lam - 2*lt)z - lt
        p_m1_at_2 = 1 + (1 + lam - 2 * lt) - lt  # = 2 + lam - 3*lt < 0!
        check(h_quad_ed < 2 and p_m1_at_2 < 0, f"T4.Degradation ED diverges at h=2 when lt={lt} > (2+lam)/3")


# ---------------------------------------------------------------------------
# Section 5: Exact Multi-Step Rational Trajectory Replays
# ---------------------------------------------------------------------------


def run_section_5():
    print("--- Section 5: Exact Multi-Step Rational Trajectory Replays ---")

    # 5A. 2-node bipartite W = [[0,1],[1,0]] (lam = -1), indefinite lt = -1/5 (u^2 = 4/5):
    # Heterogeneous quadratics f_1(x) = (1/2)(x - 2)^2, f_2(x) = (1/2)(x + 4)^2 -> x* = -1, L = 1
    lam = Fraction(-1)
    lt = Fraction(-1, 5)
    u2 = lt - lam  # 4/5
    D = 2 + lam + lt  # 4/5 -> h_C1L = 2/5
    h = Fraction(3, 10)  # < 2/5!
    # Modal P_I for (lam=-1, lt=-1/5)
    qI = -2 * (1 - lt) / D
    rI = (1 - 2 * qI) / u2
    pI = 1 - u2 * (1 + qI) / 2
    x_star = Fraction(-1)
    # Initial state x0 = [3, -1] -> x_bar = 1 (x1_mode = sqrt(2)*(1 - (-1)) = 2*sqrt(2)), x_diff = (3 - (-1))/sqrt(2)
    # Work directly in exact 2-node coordinates (x_a, x_b) and dual (y_a, y_b) with U^2 = W_tilde - W:
    # For 2-node symmetric W_tilde = ((1+lt)/2, (1-lt)/2; ...), W = ((1+lam)/2, ...):
    # U^2 = (u2/2) * [[1, -1], [-1, 1]], so z = U(y - y*) has z_mode = (z_a - z_b)/sqrt(2), z_a + z_b = 0.
    # Equivalently run exact primal-dual update in (x, z_vec) where z_vec := U y:
    # x^{k+1} = W_tilde x^k - h g(x^k) - z^k,  z^{k+1} = z^k + (W_tilde - W) x^{k+1},  z^0 = (W_tilde - W) x^0
    Wt = [[(1 + lt) / 2, (1 - lt) / 2], [(1 - lt) / 2, (1 + lt) / 2]]
    U2 = [[u2 / 2, -u2 / 2], [-u2 / 2, u2 / 2]]
    x = [Fraction(3), Fraction(-1)]
    z = mat_vec(U2, x)
    # Exact fixed point z* = -h * grad(x*) = -h * [-3, 3] = [3h, -3h]
    z_star = [Fraction(3) * h, Fraction(-3) * h]

    def lyap_extra_2node(xv, zv):
        dx = [xv[0] - x_star, xv[1] - x_star]
        dz = [zv[0] - z_star[0], zv[1] - z_star[1]]
        # Orthonormal basis v1 = (1,1)/sqrt(2), v2 = (1,-1)/sqrt(2): norms squared scale by 1/2
        x1_sq = (dx[0] + dx[1]) ** 2 / 2
        x2_sq = (dx[0] - dx[1]) ** 2 / 2
        z2_sq = (dz[0] - dz[1]) ** 2 / 2
        x2z2 = (dx[0] - dx[1]) * (dz[0] - dz[1]) / 2
        return x1_sq + pI * x2_sq + 2 * qI * x2z2 + rI * z2_sq

    V_prev = lyap_extra_2node(x, z)
    monotone_indef = True
    for _ in range(30):
        g = [x[0] - 2, x[1] + 4]
        x_next = [
            Wt[0][0] * x[0] + Wt[0][1] * x[1] - h * g[0] - z[0],
            Wt[1][0] * x[0] + Wt[1][1] * x[1] - h * g[1] - z[1],
        ]
        u2x = mat_vec(U2, x_next)
        z_next = [z[0] + u2x[0], z[1] + u2x[1]]
        V_next = lyap_extra_2node(x_next, z_next)
        if not (V_next < V_prev):
            monotone_indef = False
        V_prev = V_next
        x, z = x_next, z_next
    check(monotone_indef and V_prev < Fraction(1, 100), "S5.1 Exact 2-node bipartite indefinite-W_tilde EXTRA replay decays monotonically")

    # 5B. Regime II Popov vs 2D Rotated Cocoercive separation replay at lam=-1/2, lt=3/4, h=11/10 (h_C1L = 1 < 11/10 < 9/8 = h_quad)!
    # 1) On smooth heterogeneous quadratics (same 2-node network with W = [[1/4, 3/4],[3/4, 1/4]] -> lam = -1/2, lt = 3/4):
    lam2 = Fraction(-1, 2)
    lt2 = Fraction(3, 4)
    h2 = Fraction(11, 10)
    eta2 = Fraction(1)
    c0_2 = (Fraction(2) / h2 - 1) / 2
    P_pop2 = [[Fraction(v, 200) for v in row] for row in [[179, -32, 19], [-32, 104, -141], [19, -141, 113]]]
    Wt2 = [[(1 + lt2) / 2, (1 - lt2) / 2], [(1 - lt2) / 2, (1 + lt2) / 2]]
    W2 = [[(1 + lam2) / 2, (1 - lam2) / 2], [(1 - lam2) / 2, (1 + lam2) / 2]]
    # f_1(x) = (1/2)(x - 2)^2, f_2(x) = (1/4)(x + 4)^2 -> grad sum = (x-2) + (1/2)(x+4) = (3/2)x = 0 => x* = 0! (L = 1)
    def grad_het(xv):
        return [xv[0] - 2, (xv[1] + 4) / 2]

    def bregman_het(xv):
        # D_F(x, 0) = (1/2) x_0^2 + (1/4) x_1^2
        return xv[0] * xv[0] / 2 + xv[1] * xv[1] / 4

    x_prev = [Fraction(4), Fraction(-2)]
    g_prev = grad_het(x_prev)
    x_curr = [
        W2[0][0] * x_prev[0] + W2[0][1] * x_prev[1] - h2 * g_prev[0],
        W2[1][0] * x_prev[0] + W2[1][1] * x_prev[1] - h2 * g_prev[1],
    ]
    g_star = grad_het([Fraction(0), Fraction(0)])

    def psi_popov(xc, xp, gp):
        # Consensus mode (factor 1/2 for v1 = (1,1)/sqrt(2)):
        x1_sq = (xc[0] + xc[1]) ** 2 / 2
        g1p_sq = (h2 * ((gp[0] - g_star[0]) + (gp[1] - g_star[1]))) ** 2 / 2
        # Non-consensus mode s = (x2_c, x2_p, g2_p) with factor 1/2:
        x2c = xc[0] - xc[1]
        x2p = xp[0] - xp[1]
        g2p = h2 * ((gp[0] - g_star[0]) - (gp[1] - g_star[1]))
        sv = [x2c, x2p, g2p]
        q_form = Fraction(0)
        for i in range(3):
            for j in range(3):
                q_form += sv[i] * P_pop2[i][j] * sv[j]
        return x1_sq + c0_2 * g1p_sq + q_form / 2 + eta2 * h2 * bregman_het(xp)

    psi_prev = psi_popov(x_curr, x_prev, g_prev)
    popov_monotone = True
    for _ in range(15):
        g_curr = grad_het(x_curr)
        x_next = [
            (1 + W2[0][0]) * x_curr[0] + W2[0][1] * x_curr[1]
            - (Wt2[0][0] * x_prev[0] + Wt2[0][1] * x_prev[1])
            - h2 * (g_curr[0] - g_prev[0]),
            W2[1][0] * x_curr[0] + (1 + W2[1][1]) * x_curr[1]
            - (Wt2[1][0] * x_prev[0] + Wt2[1][1] * x_prev[1])
            - h2 * (g_curr[1] - g_prev[1]),
        ]
        psi_next = psi_popov(x_next, x_curr, g_curr)
        if not (psi_next < psi_prev):
            popov_monotone = False
        psi_prev = psi_next
        x_prev, g_prev, x_curr = x_curr, g_curr, x_next
    check(popov_monotone and psi_prev < Fraction(1, 5), "S5.2 Exact Popov replay decays strictly at h=11/10 > h_C1L=1 on gradients")

    # 2) On the SAME (lam=-1/2, lt=3/4, h=11/10), replay an EXACT rational 2D 1/L-cocoercive rotated operator B = [[a, -b],[b, a]]!
    # Exact boundary witness at lam=-1/2, lt=3/4 has tau^2 = 5/3; take rational tau = 13/10 (tau^2 = 169/100 ~ 5/3):
    # b = 1/(1 + i*tau) = (100 - 130 i)/269 => a = 100/269, b_rot = -130/269. Check a = a^2 + b_rot^2 EXACTLY!
    a_rot = Fraction(100, 269)
    b_rot = Fraction(-130, 269)
    check(a_rot == a_rot * a_rot + b_rot * b_rot, "S5.3a Rational 2D rotated operator lies exactly on 1/L-cocoercivity boundary")
    # Replay scalar modal EXTRA on R^2: x^{k+2} = (1 + lam2) x^{k+1} - lt2 x^k - h2 B (x^{k+1} - x^k)
    def apply_B(v):
        return [a_rot * v[0] - b_rot * v[1], b_rot * v[0] + a_rot * v[1]]

    v_prev = [Fraction(1), Fraction(0)]
    Bv0 = apply_B(v_prev)
    v_curr = [lam2 * v_prev[0] - h2 * Bv0[0], lam2 * v_prev[1] - h2 * Bv0[1]]
    norm0_sq = v_prev[0] ** 2 + v_prev[1] ** 2
    for _ in range(65):
        Bc = apply_B(v_curr)
        Bp = apply_B(v_prev)
        v_next = [
            (1 + lam2) * v_curr[0] - lt2 * v_prev[0] - h2 * (Bc[0] - Bp[0]),
            (1 + lam2) * v_curr[1] - lt2 * v_prev[1] - h2 * (Bc[1] - Bp[1]),
        ]
        v_prev, v_curr = v_curr, v_next
    norm65_sq = v_curr[0] ** 2 + v_curr[1] ** 2
    check(norm65_sq > 100 * norm0_sq, "S5.3b Same h=11/10 diverges exponentially (>10x norm) on 2D rotated cocoercive operator")

    # 5C. 3-node path-like / cycle network Exact Diffusion replay with indefinite lt < 0 and h = 19/10!
    # 3-node symmetric circulant W = [[1/6, 5/12, 5/12], ...] has eigenvalues {1, -1/4, -1/4}.
    # Take W_tilde = [[1/3, 1/3, 1/3]]? No, take lt = -1/8 (indefinite!) so W_tilde = (1/4) I + (3/4) * ...:
    # For circulant with eig (1, mu, mu): diag = (1 + 2 mu)/3, off = (1 - mu)/3.
    lam_c = Fraction(-1, 2)   # diag = 0, off = 1/2 (complete K_3 zero-diag!)
    lt_c = Fraction(-1, 5)    # indefinite! diag = 1/5, off = 2/5, u^2 = 3/10
    u2_c = lt_c - lam_c
    h_ed = Fraction(19, 10)   # near full 2/L!
    r_ed = Fraction(2) / (u2_c * (2 - u2_c))

    def circ3(mu, v):
        d = (1 + 2 * mu) / 3
        o = (1 - mu) / 3
        s = v[0] + v[1] + v[2]
        return [(d - o) * vi + o * s for vi in v]

    # Heterogeneous quadratics: f_0 = (1/2)(x-3)^2, f_1 = (1/2)(x+1)^2, f_2 = (1/2)(x-1)^2 -> sum = 3x - 3 = 0 => x* = 1
    offsets = [Fraction(3), Fraction(-1), Fraction(1)]
    x_star_ed = Fraction(1)
    x_ed = [Fraction(5), Fraction(-3), Fraction(2)]
    z_ed = [a - b for a, b in zip(circ3(lt_c, x_ed), circ3(lam_c, x_ed), strict=True)]
    g_star_ed = [x_star_ed - off for off in offsets]
    wt_g_star = circ3(lt_c, g_star_ed)
    z_star_ed = [-h_ed * v for v in wt_g_star]

    def lyap_ed_3node(xv, zv):
        dx = [vi - x_star_ed for vi in xv]
        dz = [zi - zsi for zi, zsi in zip(zv, z_star_ed, strict=True)]
        # Since all non-consensus modes share identical u2_c, V = ||dx||^2 + r_ed * ||dz||^2!
        return sum(d * d for d in dx) + r_ed * sum(d * d for d in dz)

    Ved_prev = lyap_ed_3node(x_ed, z_ed)
    ed_monotone = True
    for _ in range(20):
        g_ed = [xi - off for xi, off in zip(x_ed, offsets, strict=True)]
        x_minus_g = [xi - h_ed * gi for xi, gi in zip(x_ed, g_ed, strict=True)]
        wt_xmg = circ3(lt_c, x_minus_g)
        x_ed_next = [a - b for a, b in zip(wt_xmg, z_ed, strict=True)]
        u2_x = [a - b for a, b in zip(circ3(lt_c, x_ed_next), circ3(lam_c, x_ed_next), strict=True)]
        z_ed_next = [zi + ui for zi, ui in zip(z_ed, u2_x, strict=True)]
        Ved_next = lyap_ed_3node(x_ed_next, z_ed_next)
        if not (Ved_next < Ved_prev):
            ed_monotone = False
        Ved_prev = Ved_next
        x_ed, z_ed = x_ed_next, z_ed_next
    check(ed_monotone and Ved_prev < Fraction(1, 20), "S5.4 Exact 3-node indefinite-W_tilde Exact Diffusion replay at h=19/10 decays monotonically")


def main():
    t0 = time.perf_counter_ns()
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    run_section_5()
    elapsed_ms = (time.perf_counter_ns() - t0) // 1_000_000
    print(f"=== SUMMARY: {_PASS_COUNT} passed, {_FAIL_COUNT} failed ({elapsed_ms} ms) ===")
    if _FAIL_COUNT != 0 or _PASS_COUNT == 0:
        raise VerificationError(f"Verification failed: {_FAIL_COUNT} failures")


if __name__ == "__main__":
    main()
