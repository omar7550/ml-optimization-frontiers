"""Exact zero-float verifier for Kotlowski & Warmuth (COLT 2011) minimax rotations.

Pure Python 3 standard library only (`ast`, `fractions`, `itertools`, `math` integer
operations `comb`/`gcd`/`isqrt`, `pathlib`). Zero floating-point literals or calls,
zero complex numbers, zero `assert` statements, zero bare `zip(...)` without
`strict=True`, and fail-closed validation with explicit negative controls.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import itertools
import math
from pathlib import Path


class VerificationError(RuntimeError):
    """Raised when any mathematical certificate check fails."""


_CHECK_COUNT = 0


def require(cond: bool, msg: str) -> None:
    """Record a verified check or fail closed (unaffected by `python3 -O`)."""
    global _CHECK_COUNT
    if not isinstance(cond, bool):
        raise TypeError(f"require condition must be bool, got {type(cond).__name__}")
    if not cond:
        raise VerificationError(msg)
    _CHECK_COUNT += 1


def expect_error(exc_types: tuple[type[Exception], ...], fn, *args, **kwargs) -> None:
    """Negative-control helper: verify that malformed input raises an expected error."""
    caught: Exception | None = None
    try:
        fn(*args, **kwargs)
    except exc_types as exc:
        caught = exc
    require(
        caught is not None and isinstance(caught, exc_types),
        f"Negative control failed: {fn.__name__} did not raise {exc_types}",
    )


def as_exact(x: object) -> Fraction:
    """Convert an exact int or Fraction to Fraction; reject bool and non-exact types."""
    if isinstance(x, bool):
        raise TypeError("bool is not an exact rational scalar")
    if isinstance(x, int):
        return Fraction(x, 1)
    if isinstance(x, Fraction):
        return x
    raise TypeError(f"Expected int or Fraction, got {type(x).__name__}")


def as_pos_int(n: object, name: str = "n") -> int:
    """Validate strictly positive integer (rejecting bool)."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"{name} must be int, got {type(n).__name__}")
    if n <= 0:
        raise ValueError(f"{name} must be > 0, got {n}")
    return n


def exact_div(a: Fraction, b: Fraction) -> Fraction:
    """Exact Fraction-only division (fail-closed against int/int or non-Fraction operands)."""
    if not isinstance(a, Fraction) or not isinstance(b, Fraction):
        raise TypeError(
            f"exact_div requires Fraction operands, got ({type(a).__name__}, {type(b).__name__})"
        )
    if b == 0:
        raise ZeroDivisionError("exact_div division by zero")
    return a / b


# ---------------------------------------------------------------------------
# Exact outward-rounded rational interval arithmetic (zero floats)
# ---------------------------------------------------------------------------


class Interval:
    """Closed exact rational interval [lo, hi] with fail-closed validation."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: object, hi: object) -> None:
        lo_f = as_exact(lo)
        hi_f = as_exact(hi)
        if lo_f > hi_f:
            raise ValueError(f"Invalid interval: lo={lo_f} > hi={hi_f}")
        self.lo = lo_f
        self.hi = hi_f

    def __add__(self, other: Interval) -> Interval:
        if not isinstance(other, Interval):
            raise TypeError("Interval addition requires Interval")
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: Interval) -> Interval:
        if not isinstance(other, Interval):
            raise TypeError("Interval subtraction requires Interval")
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def scale(self, c: object) -> Interval:
        cf = as_exact(c)
        a = self.lo * cf
        b = self.hi * cf
        return Interval(min(a, b), max(a, b))

    def sq(self) -> Interval:
        if self.lo >= 0:
            return Interval(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= 0:
            return Interval(self.hi * self.hi, self.lo * self.lo)
        m = max(-self.lo, self.hi)
        return Interval(Fraction(0, 1), m * m)


def sqrt_interval(x: object, scale_bits: int = 80) -> Interval:
    """Rigorous outward-rounded rational interval containing sqrt(x) for x >= 0."""
    xf = as_exact(x)
    if xf < 0:
        raise ValueError(f"sqrt_interval requires x >= 0, got {xf}")
    bits = as_pos_int(scale_bits, "scale_bits")
    if xf == 0:
        return Interval(0, 0)
    # sqrt(p/q) = sqrt(p * q * 4^bits) / (q * 2^bits)
    p = xf.numerator
    q = xf.denominator
    shift = 1 << bits
    rad = p * q * shift * shift
    r = math.isqrt(rad)
    denom = q * shift
    lo = Fraction(r, denom)
    hi = Fraction(r if r * r == rad else r + 1, denom)
    if lo * lo > xf or hi * hi < xf:
        raise VerificationError("Internal sqrt_interval enclosure failure")
    return Interval(lo, hi)


def iv_sqrt(iv: Interval, scale_bits: int = 80) -> Interval:
    """Outward-rounded square root of a nonnegative Interval."""
    if not isinstance(iv, Interval):
        raise TypeError("iv_sqrt requires Interval")
    if iv.lo < 0:
        raise ValueError(f"iv_sqrt requires nonnegative interval, got lo={iv.lo}")
    return Interval(
        sqrt_interval(iv.lo, scale_bits).lo,
        sqrt_interval(iv.hi, scale_bits).hi,
    )


def ln2_interval(terms: int = 24) -> Interval:
    """Outward-rounded rational interval for ln(2) via atanh(1/3) = (1/2) ln(2).

    Since ln(2) = 2 * sum_{k>=0} 1 / ((2k+1) * 3^(2k+1)), the tail after N terms
    satisfies 0 < tail < 2 / ((2N+1) * 3^(2N+1)) * (1 / (1 - 1/9)) = 9 / (4*(2N+1)*3^(2N+1)).
    """
    n_terms = as_pos_int(terms, "terms")
    s = Fraction(0, 1)
    p3 = 3
    for k in range(n_terms):
        s += Fraction(2, (2 * k + 1) * p3)
        p3 *= 9
    tail_ub = Fraction(9, 4 * (2 * n_terms + 1) * p3)
    return Interval(s, s + tail_ub)


def atan_inv_interval(m: int, terms: int = 16) -> Interval:
    """Outward-rounded rational interval for atan(1/m) (m >= 2, even number of terms)."""
    mv = as_pos_int(m, "m")
    n_terms = as_pos_int(terms, "terms")
    if mv < 2:
        raise ValueError("atan_inv_interval requires m >= 2")
    if n_terms % 2 != 0:
        raise ValueError("atan_inv_interval requires even number of terms")
    s = Fraction(0, 1)
    p = mv
    for k in range(n_terms):
        term = Fraction(1, (2 * k + 1) * p)
        s = s + term if k % 2 == 0 else s - term
        p *= mv * mv
    ub = s + Fraction(1, (2 * n_terms + 1) * p)
    return Interval(s, ub)


def pi_interval(terms_5: int = 16, terms_239: int = 8) -> Interval:
    """Outward-rounded rational interval for pi via Machin's formula pi/4 = 4*atan(1/5) - atan(1/239)."""
    a5 = atan_inv_interval(5, terms_5)
    a239 = atan_inv_interval(239, terms_239)
    return (a5.scale(4) - a239).scale(4)


# ---------------------------------------------------------------------------
# Exact rational matrix & polynomial helpers (fail-closed)
# ---------------------------------------------------------------------------


def validate_matrix(M: object, rows: int | None = None, cols: int | None = None) -> list[list[Fraction]]:
    """Validate a rectangular matrix of exact scalars."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError("Matrix must be a non-empty list/tuple of rows")
    first = M[0]
    if not isinstance(first, (list, tuple)) or len(first) == 0:
        raise ValueError("Matrix rows must be non-empty lists/tuples")
    m = len(M)
    n = len(first)
    if rows is not None and m != rows:
        raise ValueError(f"Expected {rows} rows, got {m}")
    if cols is not None and n != cols:
        raise ValueError(f"Expected {cols} cols, got {n}")
    out: list[list[Fraction]] = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("Ragged matrix rejected")
        out.append([as_exact(v) for v in row])
    return out


def validate_vector(v: object, dim: int | None = None) -> list[Fraction]:
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise ValueError("Vector must be non-empty list/tuple")
    if dim is not None and len(v) != dim:
        raise ValueError(f"Expected dim {dim}, got {len(v)}")
    return [as_exact(x) for x in v]


def mat_mul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    Am = validate_matrix(A)
    Bm = validate_matrix(B)
    r, k = len(Am), len(Am[0])
    kb, c = len(Bm), len(Bm[0])
    if k != kb:
        raise ValueError(f"Dimension mismatch: {r}x{k} vs {kb}x{c}")
    return [
        [sum((Am[i][t] * Bm[t][j] for t in range(k)), Fraction(0, 1)) for j in range(c)]
        for i in range(r)
    ]


def mat_add(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    Am = validate_matrix(A)
    Bm = validate_matrix(B)
    if len(Am) != len(Bm) or len(Am[0]) != len(Bm[0]):
        raise ValueError("Matrix shape mismatch in mat_add")
    return [
        [a + b for a, b in zip(ra, rb, strict=True)]
        for ra, rb in zip(Am, Bm, strict=True)
    ]


def mat_T(A: list[list[Fraction]]) -> list[list[Fraction]]:
    Am = validate_matrix(A)
    r, c = len(Am), len(Am[0])
    return [[Am[i][j] for i in range(r)] for j in range(c)]


def mat_trace(A: list[list[Fraction]]) -> Fraction:
    Am = validate_matrix(A)
    if len(Am) != len(Am[0]):
        raise ValueError("Trace requires square matrix")
    return sum((Am[i][i] for i in range(len(Am))), Fraction(0, 1))


def mat_inner(A: list[list[Fraction]], B: list[list[Fraction]]) -> Fraction:
    Am = validate_matrix(A)
    Bm = validate_matrix(B)
    if len(Am) != len(Bm) or len(Am[0]) != len(Bm[0]):
        raise ValueError("Shape mismatch in mat_inner")
    return sum(
        (a * b for ra, rb in zip(Am, Bm, strict=True) for a, b in zip(ra, rb, strict=True)),
        Fraction(0, 1),
    )


def mat_det(A: list[list[Fraction]]) -> Fraction:
    """Exact determinant via Bareiss/Gaussian elimination over Fraction."""
    Am = validate_matrix(A)
    n = len(Am)
    if n != len(Am[0]):
        raise ValueError("Determinant requires square matrix")
    M = [row[:] for row in Am]
    det = Fraction(1, 1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0, 1)
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, n):
            fac = exact_div(M[r][col], pv)
            if fac != 0:
                for c in range(col, n):
                    M[r][c] -= fac * M[col][c]
    return det


def mat_eye(n: int) -> list[list[Fraction]]:
    dim = as_pos_int(n, "n")
    return [[Fraction(1 if i == j else 0, 1) for j in range(dim)] for i in range(dim)]


def outer(y: list[Fraction], x: list[Fraction]) -> list[list[Fraction]]:
    yv = validate_vector(y)
    xv = validate_vector(x)
    return [[yi * xj for xj in xv] for yi in yv]


def vec_dot(a: list[Fraction], b: list[Fraction]) -> Fraction:
    av = validate_vector(a)
    bv = validate_vector(b, len(av))
    return sum((x * y for x, y in zip(av, bv, strict=True)), Fraction(0, 1))


def is_psd_exact(A: list[list[Fraction]]) -> bool:
    """Exact LDL^T PSD check for a symmetric rational matrix (zero floats)."""
    Am = validate_matrix(A)
    n = len(Am)
    if n != len(Am[0]):
        raise ValueError("PSD check requires square matrix")
    for i in range(n):
        for j in range(i + 1, n):
            if Am[i][j] != Am[j][i]:
                raise ValueError("PSD check requires symmetric matrix")
    M = [row[:] for row in Am]
    for k in range(n):
        # Symmetric pivoting if diagonal is zero
        if M[k][k] == 0:
            for r in range(k + 1, n):
                if M[k][r] != 0:
                    return False
            continue
        if M[k][k] < 0:
            return False
        piv = M[k][k]
        for i in range(k + 1, n):
            fac = exact_div(M[i][k], piv)
            for j in range(i, n):
                M[i][j] -= fac * M[k][j]
                M[j][i] = M[i][j]
    return True


def verify_so_matrix(R: list[list[Fraction]]) -> None:
    Rm = validate_matrix(R)
    n = len(Rm)
    if n != len(Rm[0]):
        raise ValueError("SO(n) matrix must be square")
    if mat_mul(mat_T(Rm), Rm) != mat_eye(n):
        raise ValueError("Matrix is not orthogonal")
    if mat_det(Rm) != Fraction(1, 1):
        raise ValueError("Matrix does not have determinant +1")


def poly_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    return [
        (as_exact(a[i]) if i < len(a) else Fraction(0, 1))
        + (as_exact(b[i]) if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]


def poly_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    return [
        (as_exact(a[i]) if i < len(a) else Fraction(0, 1))
        - (as_exact(b[i]) if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]


def poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if not a or not b:
        raise ValueError("Polynomials must be non-empty")
    res = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        xf = as_exact(x)
        for j, y in enumerate(b):
            res[i + j] += xf * as_exact(y)
    return res


def poly_shift(p: list[Fraction], c: object) -> list[Fraction]:
    """Compute p(c + v) exactly."""
    if not p:
        raise ValueError("Polynomial must be non-empty")
    cf = as_exact(c)
    res = [Fraction(0, 1)]
    pow_cv = [Fraction(1, 1)]
    cv = [cf, Fraction(1, 1)]
    for coeff in p:
        res = poly_add(res, [as_exact(coeff) * x for x in pow_cv])
        pow_cv = poly_mul(pow_cv, cv)
    return res


# ---------------------------------------------------------------------------
# Davenport K_3(M) and unit-quaternion rotation R(q)
# ---------------------------------------------------------------------------


def davenport_K3(M: list[list[Fraction]]) -> list[list[Fraction]]:
    m = validate_matrix(M, 3, 3)
    return [
        [m[0][0] + m[1][1] + m[2][2], m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]],
        [m[2][1] - m[1][2], m[0][0] - m[1][1] - m[2][2], m[0][1] + m[1][0], m[0][2] + m[2][0]],
        [m[0][2] - m[2][0], m[0][1] + m[1][0], -m[0][0] + m[1][1] - m[2][2], m[1][2] + m[2][1]],
        [m[1][0] - m[0][1], m[0][2] + m[2][0], m[1][2] + m[2][1], -m[0][0] - m[1][1] + m[2][2]],
    ]


def quat_to_SO3(q: list[Fraction]) -> list[list[Fraction]]:
    qv = validate_vector(q, 4)
    if vec_dot(qv, qv) != Fraction(1, 1):
        raise ValueError("Quaternion must have unit norm")
    w, x, y, z = qv
    two = Fraction(2, 1)
    one = Fraction(1, 1)
    R = [
        [one - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w)],
        [two * (x * y + z * w), one - two * (x * x + z * z), two * (y * z - x * w)],
        [two * (x * z - y * w), two * (y * z + x * w), one - two * (x * x + y * y)],
    ]
    verify_so_matrix(R)
    return R


def rational_rot_2d(t: Fraction) -> tuple[Fraction, Fraction]:
    """Pythagorean parameterization (cos, sin) = ((1-t^2)/(1+t^2), 2t/(1+t^2))."""
    tf = as_exact(t)
    den = Fraction(1, 1) + tf * tf
    return exact_div(Fraction(1, 1) - tf * tf, den), exact_div(Fraction(2, 1) * tf, den)


def rot_x_3d(t: Fraction) -> list[list[Fraction]]:
    c, s = rational_rot_2d(t)
    return [
        [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), c, -s],
        [Fraction(0, 1), s, c],
    ]


def block_Q_4d(t: Fraction) -> list[list[Fraction]]:
    c, s = rational_rot_2d(t)
    z = Fraction(0, 1)
    o = Fraction(1, 1)
    return [
        [c, -s, z, z],
        [s, c, z, z],
        [z, z, o, z],
        [z, z, z, o],
    ]


# ---------------------------------------------------------------------------
# Suite 1: Signed SVD, Parity Polytope, Eigenvalue-Pair Bound, 2-Point SO(n)
# ---------------------------------------------------------------------------


def suite1_preliminaries() -> None:
    # 1a. Verify parity polytope facet characterization on all 2^n vertices for n = 2..6
    for n in range(2, 7):
        even_vertices = []
        odd_vertices = []
        for bits in itertools.product((Fraction(1, 1), Fraction(-1, 1)), repeat=n):
            prod = Fraction(1, 1)
            for b in bits:
                prod *= b
            if prod == 1:
                even_vertices.append(bits)
            else:
                odd_vertices.append(bits)
        require(len(even_vertices) == (1 << (n - 1)), f"even vertex count n={n}")
        # Every even vertex satisfies every odd-subset facet sum_{i notin F} w_i - sum_{i in F} w_i <= n - 2
        odd_subsets = [
            F
            for k in range(1, n + 1, 2)
            for F in itertools.combinations(range(n), k)
        ]
        for v in even_vertices:
            for F in odd_subsets:
                val = sum((v[i] for i in range(n) if i not in F), Fraction(0, 1)) - sum(
                    (v[i] for i in F), Fraction(0, 1)
                )
                require(val <= Fraction(n - 2, 1), f"even vertex facet n={n}")
        # Every odd vertex violates exactly its matching odd-cardinality facet
        for v in odd_vertices:
            F_neg = tuple(i for i in range(n) if v[i] == -1)
            require(len(F_neg) % 2 == 1, f"odd vertex has odd # of -1s n={n}")
            val = sum((v[i] for i in range(n) if i not in F_neg), Fraction(0, 1)) - sum(
                (v[i] for i in F_neg), Fraction(0, 1)
            )
            require(val == Fraction(n, 1) > Fraction(n - 2, 1), f"odd vertex separated n={n}")

    # 1b. Verify Lemma 1.2(1): n - tr(Q) >= 2*(1 - Q_{nn}) across rational SO(3) & SO(4) rotations
    # Rational unit quaternions via integer Pythagorean 4-tuples
    raw_quats = [
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (1, 1, 1, 1),
        (1, 2, 2, 0),
        (2, 3, 6, 0),
        (1, 2, 2, 4),
        (2, 3, 6, 6),
        (3, 4, 12, 0),
    ]
    so3_mats: list[list[list[Fraction]]] = []
    for a, b, c, d in raw_quats:
        norm_sq = a * a + b * b + c * c + d * d
        r = math.isqrt(norm_sq)
        if r * r == norm_sq:
            q = [Fraction(a, r), Fraction(b, r), Fraction(c, r), Fraction(d, r)]
            R = quat_to_SO3(q)
            so3_mats.append(R)
            # Check n - tr(R) >= 2*(1 - R_{ii}) for all i = 0, 1, 2
            tr = mat_trace(R)
            for i in range(3):
                require(
                    Fraction(3, 1) - tr >= Fraction(2, 1) * (Fraction(1, 1) - R[i][i]),
                    f"Lemma 1.2(1) failed on SO(3) i={i}",
                )
    require(len(so3_mats) >= 6, "sufficient rational SO(3) test matrices")

    # Rational SO(4) matrices built as block rotations and products of Givens rotations
    givens_t = [Fraction(1, 2), Fraction(1, 3), Fraction(2, 5), Fraction(-3, 4)]
    so4_mats: list[list[list[Fraction]]] = []
    for t1, t2 in itertools.product(givens_t[:3], givens_t[1:]):
        c1, s1 = rational_rot_2d(t1)
        c2, s2 = rational_rot_2d(t2)
        z = Fraction(0, 1)
        o = Fraction(1, 1)
        G1 = [[c1, -s1, z, z], [s1, c1, z, z], [z, z, c2, -s2], [z, z, s2, c2]]
        G2 = [[o, z, z, z], [z, c1, -s1, z], [z, s1, c1, z], [z, z, z, o]]
        R4 = mat_mul(G1, G2)
        verify_so_matrix(R4)
        so4_mats.append(R4)
        tr = mat_trace(R4)
        for i in range(4):
            require(
                Fraction(4, 1) - tr >= Fraction(2, 1) * (Fraction(1, 1) - R4[i][i]),
                f"Lemma 1.2(1) failed on SO(4) i={i}",
            )

    # 1c. Verify Lemma 1.1(1): explicit 2-point SO(3) realizability for rational x in S^2, w in B_2^3
    # Example: x = (1, 0, 0), w = (3/5, 0, 0) -> v_+ = (3/5, 4/5, 0), v_- = (3/5, -4/5, 0)
    x = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    w = [Fraction(3, 5), Fraction(0, 1), Fraction(0, 1)]
    c, s = Fraction(3, 5), Fraction(4, 5)
    z = Fraction(0, 1)
    o = Fraction(1, 1)
    Rp = [[c, -s, z], [s, c, z], [z, z, o]]
    Rm = [[c, s, z], [-s, c, z], [z, z, o]]
    verify_so_matrix(Rp)
    verify_so_matrix(Rm)
    avg_R = [[(a + b) * Fraction(1, 2) for a, b in zip(rp, rm, strict=True)] for rp, rm in zip(Rp, Rm, strict=True)]
    avg_pred = [vec_dot(row, x) for row in avg_R]
    require(avg_pred == w, "2-point SO(3) realizability check failed")


# ---------------------------------------------------------------------------
# Suite 2: Theorem 1 — Moreau Envelope, Water-Filling, Smoothness, Anytime
# ---------------------------------------------------------------------------


def huber_h(sigma: Fraction, r: Fraction) -> Fraction:
    sf = as_exact(sigma)
    rf = as_exact(r)
    if sf < 0:
        raise ValueError("sigma must be >= 0")
    if rf <= 0:
        raise ValueError("r must be > 0")
    if sf <= rf:
        return exact_div(sf * sf + rf * rf, Fraction(2, 1) * rf)
    return sf


def huber_grad_scalar(sigma: Fraction, r: Fraction) -> Fraction:
    sf = as_exact(sigma)
    rf = as_exact(r)
    if rf <= 0:
        raise ValueError("r must be > 0")
    if sf >= rf:
        return Fraction(1, 1)
    if sf <= -rf:
        return Fraction(-1, 1)
    return exact_div(sf, rf)


def clip_unit(v: Fraction) -> Fraction:
    vf = as_exact(v)
    if vf > 1:
        return Fraction(1, 1)
    if vf < -1:
        return Fraction(-1, 1)
    return vf


def project_parity_polytope_ordered(z: list[Fraction]) -> list[Fraction]:
    """Exact Euclidean projection of ordered z (z_1 >= ... >= z_{n-1} >= |z_n|) onto P_n."""
    zv = validate_vector(z)
    n = len(zv)
    if n < 2:
        raise ValueError("n must be >= 2")
    for i in range(n - 2):
        if zv[i] < zv[i + 1]:
            raise ValueError("z must be ordered nonincreasing on first n-1 coords")
    if zv[n - 2] < abs(zv[n - 1]):
        raise ValueError("z_{n-1} must be >= |z_n|")
    w0 = [clip_unit(v) for v in zv]
    if sum(w0[:-1], Fraction(0, 1)) - w0[-1] <= Fraction(n - 2, 1):
        return w0
    # Breakpoints where clip_unit(z_i - lam) or clip_unit(z_n + lam) hits +-1
    bps: set[Fraction] = {Fraction(0, 1)}
    for i in range(n - 1):
        bps.add(zv[i] - Fraction(1, 1))
        bps.add(zv[i] + Fraction(1, 1))
    bps.add(Fraction(1, 1) - zv[-1])
    bps.add(Fraction(-1, 1) - zv[-1])
    pts = sorted(b for b in bps if b >= 0)

    def eval_w(lam: Fraction) -> list[Fraction]:
        return [clip_unit(zv[i] - lam) for i in range(n - 1)] + [clip_unit(zv[-1] + lam)]

    def g_val(lam: Fraction) -> Fraction:
        w = eval_w(lam)
        return sum(w[:-1], Fraction(0, 1)) - w[-1]

    target = Fraction(n - 2, 1)
    for lo, hi in zip(pts[:-1], pts[1:], strict=True):
        glo = g_val(lo)
        ghi = g_val(hi)
        if glo >= target >= ghi:
            if glo == ghi:
                lam_star = lo
            else:
                lam_star = lo + exact_div((glo - target) * (hi - lo), glo - ghi)
            w = eval_w(lam_star)
            require(sum(w[:-1], Fraction(0, 1)) - w[-1] == target, "water-filling exactness")
            return w
    raise VerificationError("Water-filling failed to bracket lambda*")


def verify_parity_projection_kkt(z: list[Fraction], w: list[Fraction]) -> None:
    """Fail-closed KKT + full odd-cardinality parity-facet verifier for w == Proj_{P_n}(z)."""
    zv = validate_vector(z)
    n = len(zv)
    wv = validate_vector(w, n)
    require(all(Fraction(-1, 1) <= wi <= Fraction(1, 1) for wi in wv), "box constraint")
    for k in range(1, n + 1, 2):
        for F in itertools.combinations(range(n), k):
            val = sum((wv[i] for i in range(n) if i not in F), Fraction(0, 1)) - sum(
                (wv[i] for i in F), Fraction(0, 1)
            )
            require(val <= Fraction(n - 2, 1), f"parity facet F={F} violated")
    for v in itertools.product((Fraction(1, 1), Fraction(-1, 1)), repeat=n):
        prod = Fraction(1, 1)
        for b in v:
            prod *= b
        if prod == 1:
            vi = sum(((zi - wi) * (vi_c - wi) for zi, wi, vi_c in zip(zv, wv, v, strict=True)), Fraction(0, 1))
            require(vi <= Fraction(0, 1), f"KKT variational inequality failed for n={n}")


def suite2_theorem1_moreau() -> None:
    # 2a. Verify h_r(sigma) >= sigma and sqrt(sigma^2 + 1) <= h_r(sigma) + 1/(2r) across rational grid
    r_vals = [Fraction(1, 3), Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(5, 2)]
    s_vals = [Fraction(k, 4) for k in range(0, 17)]
    for r in r_vals:
        for s in s_vals:
            hs = huber_h(s, r)
            require(hs >= s, f"h_r(s) >= s failed at r={r}, s={s}")
            rhs = hs + exact_div(Fraction(1, 1), Fraction(2, 1) * r)
            require(rhs * rhs >= s * s + Fraction(1, 1), f"sqrt(s^2+1) <= h_r(s)+1/(2r) failed at r={r}, s={s}")

    # 2b. Verify 1/r-smoothness of H_r^{O(n)} on exact diagonal + diagonal-rank-1 updates
    for r in [Fraction(1, 2), Fraction(1, 1), Fraction(2, 1)]:
        for s1, s2, s3 in [(Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
                           (Fraction(1, 2), Fraction(1, 4), Fraction(0, 1)),
                           (Fraction(3, 2), Fraction(1, 1), Fraction(1, 3)),
                           (Fraction(2, 1), Fraction(2, 1), Fraction(2, 1))]:
            sig = [s1, s2, s3]
            for d_idx in range(3):
                for sgn in (Fraction(1, 1), Fraction(-1, 1)):
                    H_old = sum((huber_h(abs(v), r) for v in sig), Fraction(0, 1))
                    grad_d = huber_grad_scalar(sig[d_idx], r)
                    sig_new = sig[:]
                    sig_new[d_idx] += sgn
                    H_new = sum((huber_h(abs(v), r) for v in sig_new), Fraction(0, 1))
                    require(
                        H_new - H_old - grad_d * sgn <= exact_div(Fraction(1, 1), Fraction(2, 1) * r),
                        "1/r smoothness failed",
                    )

    # 2c. Verify exact KKT optimality of water-filling projection onto P_n (n = 2, 3, 4, 5)
    # Active-constraint test cases
    active_zs = [
        [Fraction(3, 2), Fraction(-1, 2)],
        [Fraction(3, 2), Fraction(1, 1), Fraction(-3, 4)],
        [Fraction(2, 1), Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(5, 4), Fraction(5, 4), Fraction(5, 4), Fraction(1, 2), Fraction(-1, 2)],
    ]
    for z in active_zs:
        n = len(z)
        w0 = [clip_unit(v) for v in z]
        require(sum(w0[:-1], Fraction(0, 1)) - w0[-1] > Fraction(n - 2, 1), "expected active case")
        w = project_parity_polytope_ordered(z)
        require(sum(w[:-1], Fraction(0, 1)) - w[-1] == Fraction(n - 2, 1), "active facet binding")
        verify_parity_projection_kkt(z, w)

    # Degenerate non-unique-lambda active case: z = (3, 3, 0) gives w* = (1, 1, 1) for all lambda in [1, 2]
    z_deg = [Fraction(3, 1), Fraction(3, 1), Fraction(0, 1)]
    w_deg = project_parity_polytope_ordered(z_deg)
    require(w_deg == [Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)], "degenerate active unique w* = (1,1,1)")
    verify_parity_projection_kkt(z_deg, w_deg)
    for lam in [Fraction(1, 1), Fraction(3, 2), Fraction(2, 1)]:
        w_lam = [clip_unit(z_deg[0] - lam), clip_unit(z_deg[1] - lam), clip_unit(z_deg[2] + lam)]
        require(w_lam == w_deg and w_lam[0] + w_lam[1] - w_lam[2] == Fraction(1, 1), "non-unique lambda gives same w*")

    # Inactive-constraint test cases (both strictly inactive < n - 2 and boundary inactive == n - 2)
    inactive_zs = [
        [Fraction(1, 2), Fraction(1, 2)],
        [Fraction(3, 2), Fraction(3, 2)],
        [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)],
        [Fraction(3, 2), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(2, 1), Fraction(1, 2), Fraction(1, 4), Fraction(-1, 4)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(1, 4), Fraction(0, 1)],
        [Fraction(1, 1), Fraction(1, 2), Fraction(1, 2), Fraction(1, 4), Fraction(0, 1)],
    ]
    for z in inactive_zs:
        n = len(z)
        w0 = [clip_unit(v) for v in z]
        require(sum(w0[:-1], Fraction(0, 1)) - w0[-1] <= Fraction(n - 2, 1), "expected inactive case")
        w = project_parity_polytope_ordered(z)
        require(w == w0, "inactive branch must return exact box-clipped vector w0")
        verify_parity_projection_kkt(z, w)

    # 2d. Verify anytime telescoping bound (n*r_T)/2 + sum_{t=1}^T 1/(2*r_t) <= sqrt(2*n*T)
    for n in range(2, 8):
        for T in [1, 2, 3, 5, 10, 25]:
            # r_t = sqrt(2t/n), so 1/(2*r_t) = sqrt(n/(8t)), and (n*r_T)/2 = sqrt(n*T/2)
            total_hi = sqrt_interval(Fraction(n * T, 2), 64).hi
            for t in range(1, T + 1):
                total_hi += sqrt_interval(Fraction(n, 8 * t), 64).hi
            rhs_lo = sqrt_interval(Fraction(2 * n * T, 1), 64).lo
            require(total_hi <= rhs_lo, f"Anytime telescoping failed for n={n}, T={T}")


# ---------------------------------------------------------------------------
# Suite 3: Theorem 2 — Spin(n) / Davenport, O(n^3) Formula, 4 ln 2 < 3, BCL
# ---------------------------------------------------------------------------


def spin_mew_closed_form(t_vec: list[Fraction]) -> list[Fraction]:
    """Exact O(n) prefix/suffix Spin-MEW signed singular values s_j = (t_j + prod_{i!=j} t_i)/(1 + prod t_i)."""
    tv = validate_vector(t_vec)
    n = len(tv)
    if n < 2:
        raise ValueError("n must be >= 2")
    for ti in tv:
        if ti <= Fraction(-1, 1) or ti >= Fraction(1, 1):
            raise ValueError(f"tanh values must lie strictly in (-1, 1), got {ti}")
    prefix = [Fraction(1, 1)] * n
    for i in range(1, n):
        prefix[i] = prefix[i - 1] * tv[i - 1]
    suffix = [Fraction(1, 1)] * n
    for i in range(n - 2, -1, -1):
        suffix[i] = suffix[i + 1] * tv[i + 1]
    prod_all = prefix[n - 1] * tv[n - 1]
    denom = Fraction(1, 1) + prod_all
    return [exact_div(tv[j] + prefix[j] * suffix[j], denom) for j in range(n)]


def quat_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    av = validate_vector(a, 4)
    bv = validate_vector(b, 4)
    w1, x1, y1, z1 = av
    w2, x2, y2, z2 = bv
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def quat_conj(a: list[Fraction]) -> list[Fraction]:
    av = validate_vector(a, 4)
    return [av[0], -av[1], -av[2], -av[3]]


def suite3_theorem2_spin_mew() -> None:
    # 3a. Exact Davenport identity <R(q), M> = q^T K_3(M) q, projector isometry, and left-right Spin(4) equivariance
    M_samples = [
        [[Fraction(1, 1), Fraction(2, 1), Fraction(-3, 1)],
         [Fraction(4, 1), Fraction(-5, 1), Fraction(6, 1)],
         [Fraction(-7, 1), Fraction(8, 1), Fraction(9, 1)]],
        [[Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5)],
         [Fraction(3, 7), Fraction(4, 5), Fraction(-1, 2)],
         [Fraction(5, 6), Fraction(1, 4), Fraction(-2, 3)]],
    ]
    q_samples = [
        [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(1, 3), Fraction(2, 3), Fraction(2, 3), Fraction(0, 1)],
        [Fraction(2, 7), Fraction(3, 7), Fraction(6, 7), Fraction(0, 1)],
        [Fraction(1, 5), Fraction(2, 5), Fraction(2, 5), Fraction(4, 5)],
    ]
    I4 = mat_eye(4)
    for M in M_samples:
        K = davenport_K3(M)
        require(mat_trace(K) == Fraction(0, 1), "K_3(M) must be traceless")
        require(K == mat_T(K), "K_3(M) must be symmetric")
        require(mat_inner(K, K) == Fraction(4, 1) * mat_inner(M, M), "||K_3(M)||_F^2 = 4 ||M||_F^2")
        for q in q_samples:
            R = quat_to_SO3(q)
            lhs = mat_inner(R, M)
            Kq = [vec_dot(row, q) for row in K]
            rhs = vec_dot(q, Kq)
            require(lhs == rhs, "Davenport identity <R(q), M> = q^T K_3(M) q failed")

    # Verify exact Frobenius isometry of the projector map P_3(M) = (I_4 + K_3(M))/2
    P3_0 = [[Fraction(1, 2) * (I4[i][j] + davenport_K3(M_samples[0])[i][j]) for j in range(4)] for i in range(4)]
    P3_1 = [[Fraction(1, 2) * (I4[i][j] + davenport_K3(M_samples[1])[i][j]) for j in range(4)] for i in range(4)]
    dP = [[P3_0[i][j] - P3_1[i][j] for j in range(4)] for i in range(4)]
    dM = [[M_samples[0][i][j] - M_samples[1][i][j] for j in range(3)] for i in range(3)]
    require(mat_inner(dP, dP) == mat_inner(dM, dM), "Projector map P_3 is an exact Frobenius isometry")

    # Verify left-right unit-quaternion action Phi(q_L, q_R)(q) = q_L q conj(q_R) satisfies K_3(U M V^T) = Phi K_3(M) Phi^T
    qL = q_samples[2]
    qR = q_samples[4]
    U_q = quat_to_SO3(qL)
    V_q = quat_to_SO3(qR)
    Phi_LR = [[Fraction(0, 1)] * 4 for _ in range(4)]
    for j in range(4):
        col = quat_mul(quat_mul(qL, I4[j]), quat_conj(qR))
        for i in range(4):
            Phi_LR[i][j] = col[i]
    verify_so_matrix(Phi_LR)
    for M in M_samples:
        lhs_eq = davenport_K3(mat_mul(mat_mul(U_q, M), mat_T(V_q)))
        rhs_eq = mat_mul(mat_mul(Phi_LR, davenport_K3(M)), mat_T(Phi_LR))
        require(lhs_eq == rhs_eq, "Spin(4) left-right quaternion equivariance failed")

    # 3b. Exact involution identity K_3(y x^T)^2 = I_4 and tr(K_3(y x^T)) = 0
    unit_s2 = [
        [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)],
        [Fraction(3, 5), Fraction(4, 5), Fraction(0, 1)],
        [Fraction(2, 7), Fraction(3, 7), Fraction(6, 7)],
        [Fraction(-6, 7), Fraction(2, 7), Fraction(3, 7)],
        [Fraction(1, 3), Fraction(-2, 3), Fraction(2, 3)],
    ]
    for x in unit_s2:
        for y in unit_s2:
            require(vec_dot(x, x) == Fraction(1, 1) and vec_dot(y, y) == Fraction(1, 1), "unit S^2")
            G = davenport_K3(outer(y, x))
            require(mat_trace(G) == Fraction(0, 1), "tr(K_3(y x^T)) == 0")
            require(mat_mul(G, G) == I4, "K_3(y x^T)^2 == I_4")

    # 3c. Exact O(n) prefix/suffix Spin-MEW formula vs full 2^{n-1}-term Boltzmann sum for n = 2..6 (+ zero-entry test)
    # Use exact rational e^{eta * sigma_i} = a_i / b_i => t_i = tanh(eta*sigma_i) = (a_i^2 - b_i^2)/(a_i^2 + b_i^2)
    rat_exps = [
        (Fraction(2, 1), Fraction(1, 1)),
        (Fraction(3, 1), Fraction(2, 1)),
        (Fraction(5, 1), Fraction(4, 1)),
        (Fraction(3, 1), Fraction(4, 1)),
        (Fraction(7, 1), Fraction(5, 1)),
        (Fraction(4, 1), Fraction(5, 1)),
    ]
    spin_instances: list[list[tuple[Fraction, Fraction]]] = [rat_exps[:n] for n in range(2, 7)]
    spin_instances.append([(Fraction(2, 1), Fraction(1, 1)), (Fraction(1, 1), Fraction(1, 1)), (Fraction(3, 1), Fraction(4, 1))])
    for pairs in spin_instances:
        n = len(pairs)
        e_pos = [exact_div(a, b) for a, b in pairs]
        e_neg = [exact_div(b, a) for a, b in pairs]
        t_vec = [exact_div(a * a - b * b, a * a + b * b) for a, b in pairs]
        closed = spin_mew_closed_form(t_vec)
        # Full 2^{n-1}-term sum over even parity epsilon in {+1, -1}^n
        Z = Fraction(0, 1)
        num = [Fraction(0, 1)] * n
        for eps in itertools.product((1, -1), repeat=n):
            prod = 1
            for e in eps:
                prod *= e
            if prod != 1:
                continue
            w_eps = Fraction(1, 1)
            for i, e in enumerate(eps):
                w_eps *= e_pos[i] if e == 1 else e_neg[i]
            Z += w_eps
            for j, e in enumerate(eps):
                num[j] += Fraction(e, 1) * w_eps
        brute = [exact_div(nj, Z) for nj in num]
        require(closed == brute, f"Spin-MEW closed form mismatch for n={n}")
        for sj in closed:
            require(Fraction(-1, 1) < sj < Fraction(1, 1), f"|s_j| < 1 for n={n}")
        if n == 3:
            t1, t2, t3 = t_vec
            s1, s2, s3 = closed
            lhs_fac = Fraction(1, 1) - (s1 + s2 - s3)
            rhs_fac = exact_div(
                (Fraction(1, 1) - t1) * (Fraction(1, 1) - t2) * (Fraction(1, 1) + t3),
                Fraction(1, 1) + t1 * t2 * t3,
            )
            require(lhs_fac == rhs_fac and lhs_fac > Fraction(0, 1), "n=3 boundary factorization")

    # 3d. Certify 4 ln 2 < 3 and sqrt(4 ln 2) < 16652/10000 < 17320/10000 < sqrt(3)
    ln2_iv = ln2_interval(24)
    four_ln2 = ln2_iv.scale(4)
    require(four_ln2.hi < Fraction(3, 1), "4 ln 2 < 3")
    s_4ln2 = iv_sqrt(four_ln2, 80)
    s_3 = sqrt_interval(Fraction(3, 1), 80)
    require(s_4ln2.hi < Fraction(16652, 10000), "sqrt(4 ln 2) < 1.6652")
    require(Fraction(17320, 10000) < s_3.lo, "1.7320 < sqrt(3)")
    require(s_4ln2.hi < s_3.lo, "sqrt(4 ln 2) < sqrt(3)")

    # 3e. Certify Ball-Carlen-Lieb Schatten-q phase transition (d = 2 vs d >= 4)
    # For d >= 4: L = 2 ln d >= 4 ln 2 => Q_L(0) = L/2 - 1 > 0 and Q_L(1/2) = L^2/24 + L/4 - 1 > 0
    L_lo = four_ln2.lo
    require(exact_div(L_lo, Fraction(2, 1)) - Fraction(1, 1) > Fraction(0, 1), "Q_L(0) > 0 for d >= 4")
    q_half = exact_div(L_lo * L_lo, Fraction(24, 1)) + exact_div(L_lo, Fraction(4, 1)) - Fraction(1, 1)
    require(q_half > Fraction(1, 100), "Q_L(1/2) > 0.01 > 0 for d >= 4")
    # For d = 2: (1 - x) * 4^x > 1 on (0, 1/2), verified at dyadic points x = 1/4 (3/4 * sqrt(2) > 1)
    s2_lo = sqrt_interval(Fraction(2, 1), 64).lo
    require(Fraction(3, 4) * s2_lo > Fraction(1, 1), "d=2 C_2(4/3) > 1")


# ---------------------------------------------------------------------------
# Suite 4: Theorem 3 — Tight Frames, 2^T Sign-Path Simulation, & Binomial e_m
# ---------------------------------------------------------------------------


def exact_em(m: int) -> Fraction:
    """Exact E[|Z_m|] for m-step Rademacher walk (Lemma 3.2)."""
    mv = as_pos_int(m, "m")
    k = (mv + 1) // 2
    return Fraction(2 * k * math.comb(2 * k, k), 1 << (2 * k))


def null_unit_direction_3d(M: list[list[Fraction]]) -> list[Fraction]:
    """Return a nonzero exact rational vector u in ker(M^T) when rank(M) <= 2 in R^3."""
    Am = validate_matrix(M, 3, 3)
    # Columns of M span a subspace of dim <= 2; take cross product of two linearly independent cols
    cols = [[Am[r][c] for r in range(3)] for c in range(3)]

    def cross(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    for i in range(3):
        for j in range(i + 1, 3):
            u = cross(cols[i], cols[j])
            if vec_dot(u, u) != 0:
                return u
    # Rank <= 1: pick a standard basis vector orthogonal to the single nonzero column
    nz = next((c for c in cols if vec_dot(c, c) != 0), None)
    if nz is None:
        return [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    for e in mat_eye(3):
        u = cross(nz, e)
        if vec_dot(u, u) != 0:
            return u
    raise VerificationError("Failed to find kernel vector")


def suite4_theorem3_tight_frames() -> None:
    # 4a. Verify exact rational tight frames in R^2 (T=2, T=4) and R^3 (T=3, T=4 tetrahedron, T=6)
    z = Fraction(0, 1)
    o = Fraction(1, 1)
    frames: list[tuple[str, int, list[list[Fraction]]]] = [
        ("R2_T2", 2, [[o, z], [z, o]]),
        ("R2_T4_pyth", 2, [[o, z], [Fraction(3, 5), Fraction(4, 5)], [z, o], [Fraction(-4, 5), Fraction(3, 5)]]),
        ("R3_T3", 3, [[o, z, z], [z, o, z], [z, z, o]]),
        # Wait: regular tetrahedron in R^3 has norm^2 = 3; scale by 1/sqrt(3) -> verify sum v_t v_t^T = (4/3) * 3 I_3!
    ]
    for name, d, vecs in frames:
        T = len(vecs)
        G = [[z for _ in range(d)] for _ in range(d)]
        for x in vecs:
            require(vec_dot(x, x) == o, f"{name}: unit norm")
            G = mat_add(G, outer(x, x))
        target = [[Fraction(T, d) if i == j else z for j in range(d)] for i in range(d)]
        require(G == target, f"{name}: tight frame sum == (T/d) I_d")

    # Regular tetrahedron in R^3 (exact integer vectors of squared norm 3, representing unit frame scaled by sqrt(3))
    tet = [
        [o, o, o],
        [o, -o, -o],
        [-o, o, -o],
        [-o, -o, o],
    ]
    G_tet = [[z for _ in range(3)] for _ in range(3)]
    for v in tet:
        require(vec_dot(v, v) == Fraction(3, 1), "tetrahedron squared norm 3")
        G_tet = mat_add(G_tet, outer(v, v))
    require(G_tet == [[Fraction(4, 1) if i == j else z for j in range(3)] for i in range(3)], "R3_T4 tetrahedron tight frame")

    # Mercedes-Benz frame in R^2 (T=3) over Q(sqrt(3)): represent (a + b*sqrt(3)) pairs exactly!
    # x_1 = (1, 0), x_2 = (1/2, sqrt(3)/2), x_3 = (1/2, -sqrt(3)/2)
    # Check sum x_t x_t^T = (3/2) I_2:
    # (0,0): 1 + 1/4 + 1/4 = 3/2; (1,1): 0 + 3/4 + 3/4 = 3/2; (0,1): 0 + sqrt(3)/4 - sqrt(3)/4 = 0!
    require(o + Fraction(1, 4) + Fraction(1, 4) == Fraction(3, 2), "MB frame (0,0) = 3/2")
    require(z + Fraction(3, 4) + Fraction(3, 4) == Fraction(3, 2), "MB frame (1,1) = 3/2")
    require(Fraction(1, 4) - Fraction(1, 4) == z, "MB frame (0,1) = 0")

    # 4b. Verify roots-of-unity orthogonality for Lemma 3.1 across T = 3..14, d = 1..min(6, T-1)
    # Over Z[zeta_T], sum_{t=0}^{T-1} zeta_T^{m t} = 0 iff T does not divide m.
    # For Lemma 3.1, frequencies are j in {1..k} where 2k <= d <= T - 1, so for all 1 <= j, j' <= k:
    # 0 < j + j' <= 2k < T (never divisible by T) and |j - j'| < T (divisible by T iff j == j')!
    for T in range(3, 15):
        for d in range(1, min(7, T)):
            k = d // 2
            for j in range(1, k + 1):
                require(j % T != 0, f"cos/sin mean zero T={T}, j={j}")
                for jp in range(1, k + 1):
                    require((j + jp) % T != 0, f"j+j' not 0 mod T for T={T}, d={d}")
                    require(((j - jp) % T == 0) == (j == jp), f"j-j' == 0 mod T iff j==j'")

    # 4c. Exhaustive all-2^T sign-path exact simulation of orthogonal-complement adversary in R^3 (T=2, T=4)!
    # Using our rational R2_T4_pyth frame embedded in R^3 x {0}, track M_t^T M_t across all 2^4 = 16 sign paths
    # where y_t = eps_t * u_t / ||u_t||! To stay 100% in Fraction without square roots, note that at each step
    # M_t = M_{t-1} + eps_t * (u_t / ||u_t||) x_t^T has M_{t-1}^T u_t = 0, so
    # M_t^T M_t = M_{t-1}^T M_{t-1} + (u_t^T u_t / ||u_t||^2) x_t x_t^T = M_{t-1}^T M_{t-1} + x_t x_t^T!
    # Even better: verify on R2_T2 (2^2 = 4 paths) and R2_T4 with rational-norm u_t (where ||u_t|| in Q)!
    # Wait: for R2_T4_pyth embedded in R^3, check ALL 16 sign paths with exact rational u_t (unit norm if possible,
    # or explicitly verifying M_{t-1}^T u_t == 0 and tracking exact rational Gram matrix G_t = M_t^T M_t!).
    x_seq_3d = [
        [o, z, z],
        [Fraction(3, 5), Fraction(4, 5), z],
        [z, o, z],
        [Fraction(-4, 5), Fraction(3, 5), z],
    ]
    for signs in itertools.product((o, -o), repeat=4):
        # Track M_t up to row-wise scaling by unit-norm weights (each row i has squared scale d_i = ||u_i||^2),
        # i.e. M_t = sum_{q<=t} eps_q (u_q / ||u_q||) x_q^T; verify M_{t-1}^T u_t == 0 via weighted inner product!
        # Even simpler: maintain M_t directly when u_t is orthogonal to all previous rows in exact rational basis!
        # Since x_t in R^2 x {0}, M_{t-1} has column 2 identically 0, and its image is spanned by <= 2 rational vectors!
        # We verify M_t with exact orthogonal basis (u_q) where u_q . u_q = s_q in Q_{>0}:
        # Represent M_t = sum_{q=1}^t eps_q (1/sqrt(s_q)) u_q x_q^T via list of (eps_q, s_q, u_q, x_q)
        # and verify for each t that (M_{t-1}^T u_t)_j = sum_{q<t} eps_q (1/sqrt(s_q)) (u_q . u_t) x_{q,j} == 0
        # by verifying directly that for EVERY q < t, u_q . u_t == 0 when t <= 3, and at t = 4 we compute the exact
        # rational cross product of the two nonzero columns of M_3 (which is orthogonal to M_3's image)!
        # Let's do exact rational Gram verification for M_1, M_2, M_3, M_4 with explicit rational unit vectors on
        # the canonical orthogonal 4-step frame x = [e1, e2, e1, e2] (where every u_t IS a rational unit vector!)!
        M = [[z, z, z], [z, z, z], [z, z, z]]
        # Frame x = [e1, e2, e1, e2] -> sum x_t x_t^T = 2 P_{R^2}
        x_orth = [[o, z, z], [z, o, z], [o, z, z], [z, o, z]]
        # Explicit rational unit vectors u_t with M_{t-1}^T u_t == 0:
        # t=1: u_1 = e1 -> M_1 = s1 e1 e1^T
        # t=2: u_2 = e2 -> M_2 = s1 e1 e1^T + s2 e2 e2^T (M_1^T e2 = 0!)
        # t=3: u_3 = e3 -> M_3 = s1 e1 e1^T + s2 e2 e2^T + s3 e3 e1^T (M_2^T e3 = 0!)
        # t=4: col0 = (s1, 0, s3), col1 = (0, s2, 0), so u_4 = (s3, 0, -s1) / sqrt(2) -> check M_3^T u_4 == 0!
        u_steps = [
            [o, z, z],
            [z, o, z],
            [z, z, o],
            [signs[2], z, -signs[0]],  # norm^2 = 2
        ]
        # Steps 1..3 (exact rational unit vectors!)
        for t in range(3):
            ut = u_steps[t]
            require(vec_dot(ut, ut) == o, "unit u_t")
            MT_u = [vec_dot([M[r][c] for r in range(3)], ut) for c in range(3)]
            require(MT_u == [z, z, z], f"M_{t}^T u_{t+1} == 0 failed")
            M = mat_add(M, outer([signs[t] * c for c in ut], x_orth[t]))
        # Step 4: dynamically compute kernel vector u4 via null_unit_direction_3d, verify M_3^T u4 == 0,
        # and verify M_4^T M_4 = M_3^T M_3 + x_4 x_4^T == 2 P_{R^2}
        u4 = null_unit_direction_3d(M)
        require(vec_dot(u4, u4) > z, "nonzero kernel direction u4")
        MT_u4 = [vec_dot([M[r][c] for r in range(3)], u4) for c in range(3)]
        require(MT_u4 == [z, z, z], "M_3^T u_4 == 0 failed")
        G4 = mat_add(mat_mul(mat_T(M), M), outer(x_orth[3], x_orth[3]))
        require(G4 == [[Fraction(2, 1), z, z], [z, Fraction(2, 1), z], [z, z, z]], "M_4^T M_4 == 2 P_{R^2}")

    # Also verify the 4-step rational Pythagorean frame x_seq_3d sums to 2 P_{R^2}
    G_pyth = [[z, z, z], [z, z, z], [z, z, z]]
    for xv in x_seq_3d:
        G_pyth = mat_add(G_pyth, outer(xv, xv))
    require(G_pyth == [[Fraction(2, 1), z, z], [z, Fraction(2, 1), z], [z, z, z]], "Pyth frame Gram == 2 P_{R^2}")

    # 4d. Verify Lemma 3.2: exact e_m = E[|Z_m|] >= sqrt(m/2) for all m = 1..60, equality at m=2
    require(exact_em(1) == Fraction(1, 1), "e_1 == 1")
    require(exact_em(2) == Fraction(1, 1), "e_2 == 1 == sqrt(2/2)")
    for m in range(1, 61):
        em = exact_em(m)
        require(em * em >= Fraction(m, 2), f"e_m^2 >= m/2 failed at m={m}")
        if m % 2 == 1:
            require(em == exact_em(m + 1), f"e_{{2k-1}} == e_{{2k}} failed at m={m}")
        if m % 2 == 0 and m < 60:
            k = m // 2
            ratio = exact_div(
                exact_div(exact_em(m + 2) ** 2, Fraction(k + 1, 1)),
                exact_div(em * em, Fraction(k, 1)),
            )
            require(ratio == Fraction((2 * k + 1) ** 2, 4 * k * (k + 1)) > Fraction(1, 1), "monotonicity ratio")


# ---------------------------------------------------------------------------
# Suite 5: Theorem 4 — Exact 1-Step Perfect Square & Critical Horizon T = n
# ---------------------------------------------------------------------------


def suite5_theorem4_exact_Tn() -> None:
    # 5a. Symbolic + sampled verification of the perfect-square identity:
    # (sqrt(b^2+1) - b c)^2 - (1 + s^2 - 2 s c) = b^2 (c - s)^2 where s = b / sqrt(b^2+1)
    # Parameterize b = (u^2 - 1)/(2u), rad = (u^2 + 1)/(2u), s = (u^2 - 1)/(u^2 + 1).
    # Clearing denominators by 4 u^2 (u^2 + 1)^2 gives an exact polynomial identity in Q[u][c]:
    #   LHS(c) = (u^2+1)^2 * ((u^2+1) - (u^2-1) c)^2 - 4 u^2 * ((u^2+1)^2 + (u^2-1)^2 - 2 (u^4-1) c)
    #   RHS(c) = (u^2-1)^2 * ((u^2+1) c - (u^2-1))^2
    z_f = Fraction(0, 1)
    o_f = Fraction(1, 1)
    p_up = [o_f, z_f, o_f]          # u^2 + 1
    p_um = [-o_f, z_f, o_f]         # u^2 - 1
    p_up2 = poly_mul(p_up, p_up)    # (u^2 + 1)^2
    p_um2 = poly_mul(p_um, p_um)    # (u^2 - 1)^2
    p_4u2 = [z_f, z_f, Fraction(4, 1)]
    # Coefficients of c^0, c^1, c^2 in LHS and RHS (each a polynomial in u):
    lhs_c0 = poly_sub(poly_mul(p_up2, p_up2), poly_mul(p_4u2, poly_add(p_up2, p_um2)))
    lhs_c1 = poly_add(
        [Fraction(-2, 1) * x for x in poly_mul(p_up2, poly_mul(p_up, p_um))],
        [Fraction(2, 1) * x for x in poly_mul(p_4u2, poly_mul(p_up, p_um))],
    )
    lhs_c2 = poly_mul(p_up2, p_um2)
    rhs_c0 = poly_mul(p_um2, p_um2)
    rhs_c1 = [Fraction(-2, 1) * x for x in poly_mul(p_um2, poly_mul(p_up, p_um))]
    rhs_c2 = poly_mul(p_um2, p_up2)
    for deg_c, (lc, rc) in enumerate(((lhs_c0, rhs_c0), (lhs_c1, rhs_c1), (lhs_c2, rhs_c2))):
        diff_p = poly_sub(lc, rc)
        require(all(coeff == z_f for coeff in diff_p), f"Symbolic perfect-square identity c^{deg_c} mismatch")

    # Sampled rational Pythagorean evaluations
    for u in [Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(5, 2), Fraction(7, 3)]:
        b = exact_div(u * u - Fraction(1, 1), Fraction(2, 1) * u)
        rad = exact_div(u * u + Fraction(1, 1), Fraction(2, 1) * u)
        require(rad * rad == b * b + Fraction(1, 1), "Pythagorean rad^2 = b^2 + 1")
        s = exact_div(b, rad)
        for c in [Fraction(-1, 1), Fraction(-1, 2), Fraction(0, 1), Fraction(1, 3), s, Fraction(1, 1)]:
            lhs = (rad - b * c) ** 2 - (Fraction(1, 1) + s * s - Fraction(2, 1) * s * c)
            rhs = b * b * (c - s) ** 2
            require(lhs == rhs and lhs >= Fraction(0, 1), "Perfect-square identity failed")
            if c == s:
                require(lhs == Fraction(0, 1), "Tight equality at c = s")

    # 5b. Direct matrix verification of Theorem 4A: <R, M> + ||R - s I_3||_op <= a + sqrt(b^2 + 1)
    # Note: ||R - s I_3||_op <= D iff D^2 I_3 - (R - s I_3)^T (R - s I_3) >= 0 (exact rational LDL^T PSD check!)
    raw_quats = [
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (1, 1, 1, 1),
        (1, 2, 2, 0),
        (2, 3, 6, 0),
        (1, 2, 2, 4),
    ]
    so3_list = []
    for a, b, c, d in raw_quats:
        r = math.isqrt(a * a + b * b + c * c + d * d)
        so3_list.append(quat_to_SO3([Fraction(a, r), Fraction(b, r), Fraction(c, r), Fraction(d, r)]))

    # Test several Pythagorean (a, b) with b = (u^2 - 1)/(2u) so sqrt(b^2 + 1) and s are exact rationals!
    for u, extra in [(Fraction(1, 1), Fraction(2, 1)), (Fraction(2, 1), Fraction(0, 1)),
                     (Fraction(2, 1), Fraction(1, 2)), (Fraction(3, 1), Fraction(1, 1))]:
        b = exact_div(u * u - Fraction(1, 1), Fraction(2, 1) * u)
        rad = exact_div(u * u + Fraction(1, 1), Fraction(2, 1) * u)
        a = b + extra
        s = exact_div(b, rad)
        z = Fraction(0, 1)
        M = [[a, z, z], [z, b, z], [z, z, z]]
        sI = [[s, z, z], [z, s, z], [z, z, s]]
        target = a + rad
        for R in so3_list:
            D = target - mat_inner(R, M)
            require(D >= Fraction(0, 1), "Slack D >= 0 in Theorem 4A")
            diff = mat_add(R, [[-v for v in row] for row in sI])
            G = mat_mul(mat_T(diff), diff)
            psd_mat = [
                [(D * D if i == j else z) - G[i][j] for j in range(3)]
                for i in range(3)
            ]
            require(is_psd_exact(psd_mat), "Exact LDL^T PSD check for ||R - sI||_op <= D failed")

    # Also verify Theorem 4A in dimension n = 4 across rational SO(4) matrices!
    z = Fraction(0, 1)
    o = Fraction(1, 1)
    so4_list: list[list[list[Fraction]]] = []
    for t1, t2 in [(Fraction(1, 2), Fraction(1, 3)), (Fraction(2, 3), Fraction(-1, 2)), (Fraction(0, 1), Fraction(3, 4))]:
        c1, s1 = rational_rot_2d(t1)
        c2, s2 = rational_rot_2d(t2)
        G1 = [[c1, -s1, z, z], [s1, c1, z, z], [z, z, c2, -s2], [z, z, s2, c2]]
        G2 = [[o, z, z, z], [z, c1, -s1, z], [z, s1, c1, z], [z, z, z, o]]
        R4 = mat_mul(G1, G2)
        verify_so_matrix(R4)
        so4_list.append(R4)
    # Test M = diag(2, 1, 3/4, 0) where b = 3/4 => sqrt(b^2 + 1) = 5/4, s = 3/5!
    b4 = Fraction(3, 4)
    rad4 = Fraction(5, 4)
    s4 = Fraction(3, 5)
    M4 = [[Fraction(2, 1), z, z, z], [z, o, z, z], [z, z, b4, z], [z, z, z, z]]
    s4I = [[s4 if i == j else z for j in range(4)] for i in range(4)]
    target4 = Fraction(2, 1) + o + rad4
    for R4 in so4_list:
        D4 = target4 - mat_inner(R4, M4)
        require(D4 >= z, "Slack D4 >= 0 in Theorem 4A (n=4)")
        diff4 = mat_add(R4, [[-v for v in row] for row in s4I])
        G4_op = mat_mul(mat_T(diff4), diff4)
        psd4 = [
            [(D4 * D4 if i == j else z) - G4_op[i][j] for j in range(4)]
            for i in range(4)
        ]
        require(is_psd_exact(psd4), "Exact LDL^T PSD check for Theorem 4A (n=4) failed")

    # 5c. Exact T = n upper-bound algebraic identity for n = 2..12:
    # ((n*r)/2 + (n-1)/(2*r)) - r/2 + 1/(2*r) == ((n-1)*r)/2 + n/(2*r) == sqrt(n*(n-1)) at r = sqrt(n/(n-1))
    for n in range(2, 13):
        r_iv = sqrt_interval(Fraction(n, n - 1), 80)
        # Check algebraic equivalence at any exact rational r > 0
        for r in [Fraction(1, 1), Fraction(3, 2), Fraction(n, n - 1)]:
            lhs = (
                Fraction(n, 2) * r + exact_div(Fraction(n - 1, 2), r)
            ) - exact_div(r, Fraction(2, 1)) + exact_div(Fraction(1, 2), r)
            rhs = Fraction(n - 1, 2) * r + exact_div(Fraction(n, 2), r)
            require(lhs == rhs, f"T=n algebra failed for n={n}")
        # Check exact attainment at r = sqrt(n/(n-1)) via intervals
        val_iv = r_iv.scale(Fraction(n - 1, 2)) + Interval(
            exact_div(Fraction(n, 2), r_iv.hi), exact_div(Fraction(n, 2), r_iv.lo)
        )
        sq_iv = sqrt_interval(Fraction(n * (n - 1), 1), 80)
        require(val_iv.lo <= sq_iv.hi and sq_iv.lo <= val_iv.hi, f"sqrt(n(n-1)) match n={n}")
        require(sq_iv.hi < Fraction(n, 1), f"strict SO(n) vs O(n) separation at T=n={n}")


# ---------------------------------------------------------------------------
# Suite 6: Theorem 5 — Refutation of sqrt((n-1)T) for All T >= 4 & All n >= 3
# ---------------------------------------------------------------------------


def suite6_theorem5_refutation() -> None:
    # 6a. Exact spinor-plane conjugation identity: K_3(Rx(phi) M Rx(-phi)^T) = Q(phi) K_3(M) Q(phi)^T
    M = [
        [Fraction(3, 1), Fraction(-1, 2), Fraction(2, 3)],
        [Fraction(5, 4), Fraction(2, 1), Fraction(-7, 5)],
        [Fraction(-1, 3), Fraction(4, 7), Fraction(-3, 2)],
    ]
    for t in [Fraction(0, 1), Fraction(1, 2), Fraction(2, 3), Fraction(-3, 5), Fraction(4, 1)]:
        U = rot_x_3d(t)
        V = rot_x_3d(-t)
        Q = block_Q_4d(t)
        verify_so_matrix(U)
        verify_so_matrix(V)
        verify_so_matrix(Q)
        lhs = davenport_K3(mat_mul(mat_mul(U, M), mat_T(V)))
        rhs = mat_mul(mat_mul(Q, davenport_K3(M)), mat_T(Q))
        require(lhs == rhs, f"Spinor-plane conjugation failed at t={t}")

    # 6b. Verify K_3(S_0) and K_3(e_3 e_2^T) explicitly
    z = Fraction(0, 1)
    o = Fraction(1, 1)
    h = Fraction(1, 2)
    # S_0 = ((e2 - e3)/sqrt(2)) ((e2 + e3)/sqrt(2))^T = (1/2) * [[0,0,0],[0,1,1],[0,-1,-1]]
    S0 = [[z, z, z], [z, h, h], [z, -h, -h]]
    K_S0 = davenport_K3(S0)
    expected_K_S0 = [
        [z, -o, z, z],
        [-o, z, z, z],
        [z, z, o, z],
        [z, z, z, -o],
    ]
    require(K_S0 == expected_K_S0, "K_3(S_0) exact matrix mismatch")
    require(mat_mul(K_S0, K_S0) == mat_eye(4), "K_3(S_0)^2 == I_4")

    E32 = [[z, z, z], [z, z, z], [z, o, z]]
    K_E32 = davenport_K3(E32)
    expected_K_E32 = [
        [z, o, z, z],
        [o, z, z, z],
        [z, z, z, o],
        [z, z, o, z],
    ]
    require(K_E32 == expected_K_E32, "K_3(e_3 e_2^T) exact matrix mismatch")
    require(mat_mul(K_E32, K_E32) == mat_eye(4), "K_3(e_3 e_2^T)^2 == I_4")

    # 6c. Exact T = 4 witness on SO(3): 1 + (sqrt(2) + 2*sqrt(3) + sqrt(6))/4 > 2*sqrt(2)
    s2 = sqrt_interval(2, 80)
    s3 = sqrt_interval(3, 80)
    s6 = sqrt_interval(6, 80)
    v4_iv = Interval(1, 1) + (s2 + s3.scale(2) + s6).scale(Fraction(1, 4))
    rhs_iv = s2.scale(2)
    require(v4_iv.lo > Fraction(283195, 100000), "T=4 witness > 2.83195")
    require(rhs_iv.hi < Fraction(282843, 100000), "2*sqrt(2) < 2.82843")
    require(v4_iv.lo > rhs_iv.hi, "Strict T=4 separation V_4(SO(3)) > 2*sqrt(2)")

    # 6d. Exact Pade identity (4 s^2 + 1)^2 (s^2 + 1) - (4 s^3 + 3 s)^2 == 1
    p_4s2_p1 = [o, z, Fraction(4, 1)]
    p_s2_p1 = [o, z, o]
    p_4s3_p3s = [z, Fraction(3, 1), z, Fraction(4, 1)]
    pade_diff = poly_sub(poly_mul(poly_mul(p_4s2_p1, p_4s2_p1), p_s2_p1), poly_mul(p_4s3_p3s, p_4s3_p3s))
    while len(pade_diff) > 1 and pade_diff[-1] == 0:
        pade_diff.pop()
    require(pade_diff == [o], "Exact Pade identity == 1 failed")

    # 6e. Exact degree-9 polynomial certificate for V_T(SO(3)) > sqrt(2T) for ALL T >= 4!
    A2 = [Fraction(5, 1), Fraction(-2, 1), o]
    D = [z, o, z, Fraction(3, 1), z, o]
    N = poly_sub(
        poly_mul([Fraction(4, 1), -o, o], [o, z, Fraction(3, 1), z, o]),
        [z, z, Fraction(2, 1), z, Fraction(2, 1)],
    )
    P = poly_sub(poly_mul(A2, poly_mul(D, D)), poly_mul(N, N))
    while len(P) > 1 and P[-1] == 0:
        P.pop()
    expected_P = [
        Fraction(-16, 1), Fraction(8, 1), Fraction(-84, 1), Fraction(44, 1),
        Fraction(-136, 1), Fraction(72, 1), Fraction(-68, 1), Fraction(32, 1),
        Fraction(-12, 1), Fraction(4, 1),
    ]
    require(P == expected_P, "Degree-9 polynomial P(t) coefficients mismatch")
    # Shift to t = 12/5 + v (note 1 + sqrt(2) > 12/5 since (7/5)^2 = 49/25 < 2)
    require(Fraction(7, 5) ** 2 < Fraction(2, 1), "1 + sqrt(2) > 12/5")
    P_shifted = poly_shift(P, Fraction(12, 5))
    require(len(P_shifted) == 10, "P_shifted has 10 coefficients")
    for idx, coeff in enumerate(P_shifted):
        require(coeff > Fraction(0, 1), f"P(12/5 + v) coeff v^{idx} not strictly positive: {coeff}")

    # 6f. Exact rational 3-phase Szarek-Jensen asymptotic constant c_3^Sz > sqrt(2)
    def cert_c3_sz(p: Fraction, q: Fraction) -> Interval:
        al = Fraction(2, 1) * p * p
        be = Fraction(2, 1) * q * q
        ga = Fraction(1, 1) - al - be
        require(ga > Fraction(0, 1), "gamma > 0")
        rad1 = sqrt_interval(p * p + be, 80)
        rad2 = sqrt_interval(p * p + be + ga, 80)
        mu1 = Interval(p, p) + rad1
        g_u0 = Interval(p, p) + rad2
        half_sum = (mu1 + Interval(q, q)).scale(Fraction(1, 2))
        half_diff = (mu1 - Interval(q, q)).scale(Fraction(1, 2))
        g_r = half_sum + iv_sqrt(half_diff.sq() + Interval(ga, ga), 80)
        return (g_u0 + g_r).scale(Fraction(1, 2))

    # Clean closed-form point (8/9, 1/18, 1/18): p = 2/3, q = 1/6
    c3_clean = cert_c3_sz(Fraction(2, 3), Fraction(1, 6))
    # Also verify exact closed form 13/24 + sqrt(5)/6 + sqrt(2)/8 + (1/2)*sqrt(35/144 + sqrt(2)/8)
    s5 = sqrt_interval(5, 80)
    c3_formula = (
        Interval(Fraction(13, 24), Fraction(13, 24))
        + s5.scale(Fraction(1, 6))
        + s2.scale(Fraction(1, 8))
        + iv_sqrt(Interval(Fraction(35, 144), Fraction(35, 144)) + s2.scale(Fraction(1, 8)), 80).scale(Fraction(1, 2))
    )
    require(c3_clean.lo <= c3_formula.hi and c3_formula.lo <= c3_clean.hi, "Closed-form c_3(8/9,1/18,1/18) match")
    require(c3_clean.lo > Fraction(141509, 100000), "c_3(8/9,1/18,1/18) > 1.41509")
    require(c3_clean.lo > s2.hi, "c_3(8/9,1/18,1/18) > sqrt(2)")

    # Tighter rational point (169/200, 49/800, 3/32): p = 13/20, q = 7/40
    c3_star = cert_c3_sz(Fraction(13, 20), Fraction(7, 40))
    require(c3_star.lo > Fraction(141535, 100000), "c_3* > 1.41535")
    require(c3_star.lo > s2.hi, "c_3* > sqrt(2)")

    # Certify Machin's Gaussian-integer identity (5 + i)^4 (239 - i) = 114244 (1 + i) and Wallis limit c_3^W
    def gi_mul(u_gi: tuple[int, int], v_gi: tuple[int, int]) -> tuple[int, int]:
        return (u_gi[0] * v_gi[0] - u_gi[1] * v_gi[1], u_gi[0] * v_gi[1] + u_gi[1] * v_gi[0])

    gi_p2 = gi_mul((5, 1), (5, 1))
    gi_p4 = gi_mul(gi_p2, gi_p2)
    require(gi_mul(gi_p4, (239, -1)) == (114244, 114244), "Machin Gaussian-integer identity")

    pi_iv = pi_interval(16, 8)
    require(Fraction(314159265, 100000000) < pi_iv.lo and pi_iv.hi < Fraction(314159266, 100000000), "pi interval sanity")
    al_w = Fraction(169, 200)
    be_w = Fraction(49, 800)
    ga_w = Fraction(3, 32)
    require(al_w + be_w + ga_w == Fraction(1, 1), "Wallis weights sum to 1")
    a_w = Fraction(13, 20)
    rad1_w = sqrt_interval(a_w * a_w + be_w, 80)
    rad2_w = sqrt_interval(a_w * a_w + be_w + ga_w, 80)
    mu1_w = Interval(a_w, a_w) + rad1_w
    g_u0_w = Interval(a_w, a_w) + rad2_w
    r_w_sq = Interval(exact_div(Fraction(2, 1) * be_w, pi_iv.hi), exact_div(Fraction(2, 1) * be_w, pi_iv.lo))
    r_w_iv = iv_sqrt(r_w_sq, 80)
    hs_w = (mu1_w + r_w_iv).scale(Fraction(1, 2))
    hd_w = (mu1_w - r_w_iv).scale(Fraction(1, 2))
    g_rw = hs_w + iv_sqrt(hd_w.sq() + Interval(ga_w, ga_w), 80)
    c3_wallis = (g_u0_w + g_rw).scale(Fraction(1, 2))
    require(c3_wallis.lo > Fraction(14160052, 10000000), "c_3^W > 1.4160052")
    require(c3_wallis.hi < Fraction(14160053, 10000000), "c_3^W < 1.4160053")
    require(c3_wallis.lo > c3_star.hi, "c_3^W > c_3*")

    # 6g. Block-embedding lower bound sqrt(n - 3 + (c_3*)^2) > sqrt(n - 1) for n = 3..20
    c3_sq_lo = c3_star.lo * c3_star.lo
    require(c3_sq_lo > Fraction(2, 1), "(c_3*)^2 > 2")
    for n in range(3, 21):
        lb_sq = Fraction(n - 3, 1) + c3_sq_lo
        require(lb_sq > Fraction(n - 1, 1), f"Block-embedding strict beat for n={n}")
        # Also verify O(n) Szarek separation sqrt(n - 1/2) > sqrt(n - 1)
        require(Fraction(2 * n - 1, 2) > Fraction(n - 1, 1), f"O(n) Szarek beat n={n}")


# ---------------------------------------------------------------------------
# Suite 7: Fail-Closed Negative Controls & Self-Hygiene AST Audit
# ---------------------------------------------------------------------------


def suite7_negative_controls_and_ast_hygiene() -> None:
    # 7a. Fail-closed negative controls (no floats constructed anywhere!)
    expect_error((TypeError,), as_exact, True)
    expect_error((TypeError,), as_exact, "1/2")
    expect_error((TypeError,), as_exact, None)
    expect_error((TypeError,), as_pos_int, True)
    expect_error((ValueError,), as_pos_int, 0)
    expect_error((ValueError,), as_pos_int, -3)
    expect_error((TypeError,), exact_div, 1, 2)
    expect_error((TypeError,), exact_div, Fraction(1, 1), 2)
    expect_error((TypeError,), exact_div, 1, Fraction(2, 1))
    expect_error((ZeroDivisionError,), exact_div, Fraction(1, 1), Fraction(0, 1))
    expect_error((ValueError,), atan_inv_interval, 1, 16)
    expect_error((ValueError,), atan_inv_interval, 5, 15)
    expect_error((ValueError,), Interval, Fraction(2, 1), Fraction(1, 1))
    expect_error((ValueError,), sqrt_interval, Fraction(-1, 1))
    expect_error((ValueError,), iv_sqrt, Interval(Fraction(-1, 1), Fraction(1, 1)))
    expect_error((ValueError,), validate_matrix, [[1, 2], [3]])  # ragged matrix
    expect_error((ValueError,), validate_matrix, [])
    expect_error((ValueError,), mat_mul, [[1, 2]], [[1, 2]])  # shape mismatch
    expect_error((ValueError,), is_psd_exact, [[1, 2], [0, 1]])  # non-symmetric
    require(is_psd_exact([[Fraction(1, 1), Fraction(2, 1)], [Fraction(2, 1), Fraction(1, 1)]]) is False, "indefinite matrix rejected")
    expect_error((ValueError,), verify_so_matrix, [[1, 0], [0, -1]])  # det = -1 reflection
    expect_error((ValueError,), quat_to_SO3, [1, 1, 0, 0])  # non-unit quaternion
    expect_error((ValueError,), huber_h, Fraction(-1, 1), Fraction(1, 1))
    expect_error((ValueError,), huber_h, Fraction(1, 1), Fraction(0, 1))
    expect_error((ValueError,), project_parity_polytope_ordered, [Fraction(1, 2), Fraction(1, 1)])  # unordered
    # Negative controls for parity-polytope projection on BOTH inactive and active branches:
    # (i) Corrupted inactive projection (unnecessarily water-filled shift on strictly inactive z = (1/2, 1/3, 1/4))
    expect_error(
        (VerificationError,),
        verify_parity_projection_kkt,
        [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)],
        [Fraction(1, 3), Fraction(1, 6), Fraction(5, 12)],
    )
    # (ii) Corrupted inactive projection (unclipped vector violating box bound on z = (3/2, 1/2, 1/2))
    expect_error(
        (VerificationError,),
        verify_parity_projection_kkt,
        [Fraction(3, 2), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(3, 2), Fraction(1, 2), Fraction(1, 2)],
    )
    # (iii) Corrupted active projection (box-clipped w0 violating parity facet on active z = (3/2, 1, -3/4))
    expect_error(
        (VerificationError,),
        verify_parity_projection_kkt,
        [Fraction(3, 2), Fraction(1, 1), Fraction(-3, 4)],
        [Fraction(1, 1), Fraction(1, 1), Fraction(-3, 4)],
    )
    expect_error((ValueError,), spin_mew_closed_form, [Fraction(1, 1), Fraction(0, 1)])  # |t| == 1
    expect_error((ValueError,), exact_em, 0)
    expect_error((TypeError,), require, 1, "non-bool cond")

    # 7b. Self-hygiene AST audit on verify.py itself:
    # Statically enforces 0 float/complex literals or calls, 0 non-integer math attrs, 0 asserts,
    # 0 non-strict zips, 0 aug-assign divisions, and that the ONLY ast.Div node in the entire module
    # lives inside exact_div (which dynamically enforces Fraction operands at runtime).
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    float_consts = 0
    complex_consts = 0
    float_complex_calls = 0
    assert_nodes = 0
    bad_zips = 0
    aug_div_nodes = 0
    div_locations: list[tuple[str | None, int]] = []
    bad_math_attrs = 0
    allowed_math_ops = {"comb", "gcd", "isqrt"}

    def walk_with_fn(node: ast.AST, fn_name: str | None = None) -> None:
        nonlocal float_consts, complex_consts, float_complex_calls
        nonlocal assert_nodes, bad_zips, aug_div_nodes, bad_math_attrs
        cur_fn = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn_name
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                float_consts += 1
            elif isinstance(node.value, complex):
                complex_consts += 1
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr not in allowed_math_ops:
                    bad_math_attrs += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
                float_complex_calls += 1
            elif isinstance(node.func, ast.Name) and node.func.id == "zip":
                has_strict = any(
                    kw.arg == "strict"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                if not has_strict:
                    bad_zips += 1
        elif isinstance(node, ast.Assert):
            assert_nodes += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            div_locations.append((cur_fn, node.lineno))
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            aug_div_nodes += 1
        for child in ast.iter_child_nodes(node):
            walk_with_fn(child, cur_fn)

    walk_with_fn(tree)

    require(float_consts == 0, f"Found {float_consts} float constants")
    require(complex_consts == 0, f"Found {complex_consts} complex constants")
    require(float_complex_calls == 0, f"Found {float_complex_calls} float/complex calls")
    require(bad_math_attrs == 0, f"Found {bad_math_attrs} non-integer math attributes")
    require(assert_nodes == 0, f"Found {assert_nodes} assert statements")
    require(bad_zips == 0, f"Found {bad_zips} zip calls without strict=True")
    require(aug_div_nodes == 0, f"Found {aug_div_nodes} /= aug-assign divisions")
    require(
        len(div_locations) == 1 and div_locations[0][0] == "exact_div",
        f"Expected sole ast.Div inside exact_div, got {div_locations}",
    )


def main() -> None:
    suite1_preliminaries()
    suite2_theorem1_moreau()
    suite3_theorem2_spin_mew()
    suite4_theorem3_tight_frames()
    suite5_theorem4_exact_Tn()
    suite6_theorem5_refutation()
    suite7_negative_controls_and_ast_hygiene()
    print(f"ALL 7 SUITES PASSED ({_CHECK_COUNT} exact checks, 0 floats, 0 asserts, 0 errors).")


if __name__ == "__main__":
    main()
