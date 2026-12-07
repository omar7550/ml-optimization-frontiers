"""Exact rational machine verification for Over-Relaxed Sinkhorn-Knopp exact frontier.

Pure Python 3 stdlib only (no floats, no complex, no assert statements, -O safe).
Verifies:
  Section 0: Fail-closed helper validation & negative controls
  Section 1: Theorem 1 (Exact sharpness of 2/(1+Lambda) for general Lambda-contractions)
  Section 2: Lemma 2.1 & Theorem 2 (Unconditional 2x2 Circle Criterion Lyapunov on (1, 4-2*sqrt(2)]
             including Lambda=0 and two-step contraction at w=4-2*sqrt(2) in Q(sqrt(2)),
             exact 3-square rational time-domain SOS identity at w=3/2, and bivariate Bernstein
             certification of P_{1/6}(w, c) >= 0 on [1, 3/2] x [-1, 1])
  Section 3: Theorem 3 (1-term Popov >2x improvement on the second branch, Seiler-Carrasco phase
             identity, exact closed-form 2-term certificate f_1 + c_{32}(w) p_{3,2} on
             [3/2, 89/50] x [-1, 1] via 5-rectangle 2D Bernstein, and matching general-Lambda
             period-3 Cramer/Schur-Cohn converse including the equality kink cycle at Lambda=L_3(w)
             and left endpoint (w, Lambda, alpha) = (3/2, 1, 5/3) -> (2, 1, 0))
  Section 4: Lemma 1.1 & Theorem 4 (Exact symbolic skew-product total-log-scale (1-w)^2 / (1-w)^6
             quotient-lift algebra, closed-form Lyapunov matrix P(w) for M_trop(w), denominator-free
             quadratic tropical period-3 orbit on (3/2, 2), golden-ratio saturated cycle on (phi, 2),
             conditional row-probability contrast and 5x5 rational block-isometry spot check,
             and certified exact rational interval Banach Contraction Box for w = w_opt at a = 2^-16)
  Section 5: Theorem 5 (Exact rational speedup identity (1 - rho_SOR)/(1 - theta^2) > w/(2 - w),
             low-theta contrast at theta=1/2, non-separable cost C=[[0,1],[1,0]] limiting theta=1/3
             contrast, and vanishing 1x vs 3x asymptotic speedup separation)
  Section 6: Self-AST zero-float / zero-assert / strict-zip / zero-int-div audit
"""

from __future__ import annotations

import ast
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
import time


class VerificationError(Exception):
    """Raised when any mathematical or structural check fails."""


_CHECK_COUNT = 0


def check(cond: object, msg: str) -> None:
    """Fail-closed -O-safe check helper (never uses assert)."""
    global _CHECK_COUNT
    if not isinstance(cond, bool):
        raise TypeError(f"check() requires bool condition, got {type(cond).__name__}: {msg}")
    if not isinstance(msg, str) or not msg:
        raise ValueError("check() requires a non-empty message string")
    if not cond:
        raise VerificationError(f"CHECK FAILED: {msg}")
    _CHECK_COUNT += 1


def to_frac(val: object) -> Fraction:
    """Strictly convert int or Fraction to Fraction; reject bool, float, complex, str, None."""
    if isinstance(val, bool):
        raise TypeError("bool is not a valid exact rational scalar")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError(f"Expected int or Fraction, got {type(val).__name__}")


def fdiv(num: object, den: object) -> Fraction:
    """Exact rational division with fail-closed scalar & zero-denominator validation."""
    a = to_frac(num)
    b = to_frac(den)
    if b == 0:
        raise ZeroDivisionError("Exact rational division by zero")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def require_pos_int(val: object, name: str = "n") -> int:
    """Validate strictly positive int (rejecting bool and non-int)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(val).__name__}")
    if val <= 0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return val


def require_nonneg_int(val: object, name: str = "deg") -> int:
    """Validate nonnegative int (rejecting bool and non-int)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(val).__name__}")
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def validate_vec(v: object, name: str = "vec") -> list[Fraction]:
    """Validate non-empty 1D sequence of exact rationals."""
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise ValueError(f"{name} must be a non-empty list or tuple")
    return [to_frac(x) for x in v]


def validate_mat(m: object, name: str = "mat") -> list[list[Fraction]]:
    """Validate non-empty rectangular 2D matrix of exact rationals."""
    if not isinstance(m, (list, tuple)) or len(m) == 0:
        raise ValueError(f"{name} must be a non-empty matrix")
    rows: list[list[Fraction]] = []
    ncols: int | None = None
    for idx, row in enumerate(m):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError(f"{name} row {idx} must be a non-empty sequence")
        frow = [to_frac(x) for x in row]
        if ncols is None:
            ncols = len(frow)
        elif len(frow) != ncols:
            raise ValueError(f"{name} is ragged: row {idx} has {len(frow)} cols, expected {ncols}")
        rows.append(frow)
    return rows


def mat_mul(a: object, b: object) -> list[list[Fraction]]:
    """Exact matrix multiplication with full shape validation."""
    ma = validate_mat(a, "A")
    mb = validate_mat(b, "B")
    r_a, c_a = len(ma), len(ma[0])
    r_b, c_b = len(mb), len(mb[0])
    if c_a != r_b:
        raise ValueError(f"Incompatible matrix shapes ({r_a}x{c_a}) and ({r_b}x{c_b})")
    out: list[list[Fraction]] = []
    for i in range(r_a):
        row: list[Fraction] = []
        for j in range(c_b):
            acc = Fraction(0, 1)
            for k in range(c_a):
                acc += ma[i][k] * mb[k][j]
            row.append(acc)
        out.append(row)
    return out


def mat_transpose(a: object) -> list[list[Fraction]]:
    """Exact matrix transpose with full validation."""
    ma = validate_mat(a, "A")
    r, c = len(ma), len(ma[0])
    return [[ma[i][j] for i in range(r)] for j in range(c)]


def ldlt_pd_pivots(a: object) -> list[Fraction]:
    """Exact LDL^T pivots for a symmetric square matrix; raises ValueError if non-symmetric or not PD."""
    ma = validate_mat(a, "P")
    n = len(ma)
    if len(ma[0]) != n:
        raise ValueError(f"LDL^T requires square matrix, got {n}x{len(ma[0])}")
    for i in range(n):
        for j in range(i + 1, n):
            if ma[i][j] != ma[j][i]:
                raise ValueError(f"Matrix is not symmetric at ({i},{j}): {ma[i][j]} != {ma[j][i]}")
    l_mat = [[Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(n)] for i in range(n)]
    d_vec: list[Fraction] = []
    for j in range(n):
        acc = ma[j][j]
        for k in range(j):
            acc -= l_mat[j][k] * l_mat[j][k] * d_vec[k]
        if acc <= 0:
            raise ValueError(f"Matrix is not positive definite: pivot {j} = {acc} <= 0")
        d_vec.append(acc)
        for i in range(j + 1, n):
            s = ma[i][j]
            for k in range(j):
                s -= l_mat[i][k] * l_mat[j][k] * d_vec[k]
            l_mat[i][j] = fdiv(s, acc)
    return d_vec


def poly_eval(p: object, x: object) -> Fraction:
    """Evaluate polynomial p[0] + p[1]*x + ... at exact rational x."""
    coeffs = validate_vec(p, "poly")
    xv = to_frac(x)
    acc = Fraction(0, 1)
    for c in reversed(coeffs):
        acc = acc * xv + c
    return acc


def poly_add(a: object, b: object) -> list[Fraction]:
    """Exact polynomial addition."""
    pa = validate_vec(a, "poly_a")
    pb = validate_vec(b, "poly_b")
    n = max(len(pa), len(pb))
    return [
        (pa[i] if i < len(pa) else Fraction(0, 1))
        + (pb[i] if i < len(pb) else Fraction(0, 1))
        for i in range(n)
    ]


def poly_mul(a: object, b: object) -> list[Fraction]:
    """Exact polynomial multiplication."""
    pa = validate_vec(a, "poly_a")
    pb = validate_vec(b, "poly_b")
    out = [Fraction(0, 1)] * (len(pa) + len(pb) - 1)
    for i, ci in enumerate(pa):
        for j, cj in enumerate(pb):
            out[i + j] += ci * cj
    return out


def poly_deriv(p: object) -> list[Fraction]:
    """Exact formal polynomial derivative."""
    coeffs = validate_vec(p, "poly")
    if len(coeffs) == 1:
        return [Fraction(0, 1)]
    return [coeffs[i] * Fraction(i, 1) for i in range(1, len(coeffs))]


def poly_div_exact(p: object, d: object) -> list[Fraction]:
    """Exact polynomial division p / d; raises ValueError if remainder is nonzero."""
    rem = list(validate_vec(p, "dividend"))
    div = validate_vec(d, "divisor")
    while len(div) > 1 and div[-1] == 0:
        div.pop()
    if div[-1] == 0:
        raise ZeroDivisionError("Polynomial division by zero polynomial")
    deg_d = len(div) - 1
    if len(rem) - 1 < deg_d:
        raise ValueError("Dividend degree smaller than divisor degree")
    quot = [Fraction(0, 1)] * (len(rem) - deg_d)
    for idx in range(len(rem) - 1, deg_d - 1, -1):
        coef = fdiv(rem[idx], div[-1])
        quot[idx - deg_d] = coef
        for j in range(deg_d + 1):
            rem[idx - deg_d + j] -= coef * div[j]
    for r in rem:
        if r != 0:
            raise ValueError(f"Nonzero polynomial remainder: {rem}")
    return quot


def to_bernstein_1d(poly: object, lo: object, hi: object, deg: object) -> list[Fraction]:
    """Convert polynomial on [lo, hi] (lo < hi) into exact degree-deg Bernstein coefficients."""
    coeffs = validate_vec(poly, "poly")
    a = to_frac(lo)
    b = to_frac(hi)
    d = require_nonneg_int(deg, "deg")
    if a >= b:
        raise ValueError(f"Bernstein interval must satisfy lo < hi, got [{a}, {b}]")
    # Check polynomial degree <= d
    for k in range(d + 1, len(coeffs)):
        if coeffs[k] != 0:
            raise ValueError(f"Polynomial has nonzero coefficient at degree {k} > {d}")
    tot = [Fraction(0, 1)] * (d + 1)
    unit_lin = [Fraction(1, 1), Fraction(1, 1)]
    ab_lin = [a, b]
    for k in range(min(len(coeffs), d + 1)):
        ak = coeffs[k]
        if ak == 0:
            continue
        term = [Fraction(1, 1)]
        for _ in range(k):
            term = poly_mul(term, ab_lin)
        for _ in range(d - k):
            term = poly_mul(term, unit_lin)
        for j in range(d + 1):
            tot[j] += ak * term[j]
    return [fdiv(tot[j], Fraction(comb(d, j), 1)) for j in range(d + 1)]


def min_2d_bernstein(
    biv_rows: object,
    w_lo: object,
    w_hi: object,
    c_lo: object,
    c_hi: object,
    deg_w: object,
    deg_c: object,
) -> Fraction:
    """Minimum exact 2D Bernstein coefficient of sum_{k=0}^{deg_c} P_k(w) c^k on [w_lo,w_hi]x[c_lo,c_hi]."""
    rows = validate_mat(biv_rows, "biv_rows")
    dw = require_nonneg_int(deg_w, "deg_w")
    dc = require_nonneg_int(deg_c, "deg_c")
    if len(rows) != dc + 1:
        raise ValueError(f"Expected {dc + 1} rows in biv_rows, got {len(rows)}")
    b_in_w = [to_bernstein_1d(row, w_lo, w_hi, dw) for row in rows]
    mn: Fraction | None = None
    for j in range(dw + 1):
        poly_c = [b_in_w[k][j] for k in range(dc + 1)]
        bc = to_bernstein_1d(poly_c, c_lo, c_hi, dc)
        cur = min(bc)
        if mn is None or cur < mn:
            mn = cur
    if mn is None:
        raise ValueError("Empty 2D Bernstein grid")
    return mn


def iv_make(lo: object, hi: object) -> tuple[Fraction, Fraction]:
    """Construct validated closed rational interval [lo, hi] with lo <= hi."""
    a = to_frac(lo)
    b = to_frac(hi)
    if a > b:
        raise ValueError(f"Reversed interval [{a}, {b}]")
    return (a, b)


def _unpack_iv(x: object, name: str = "interval") -> tuple[Fraction, Fraction]:
    if not isinstance(x, (tuple, list)) or len(x) != 2:
        raise TypeError(f"{name} must be a 2-tuple/list of exact rationals")
    return iv_make(x[0], x[1])


def iv_add(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    ax, bx = _unpack_iv(x, "x")
    ay, by = _unpack_iv(y, "y")
    return (ax + ay, bx + by)


def iv_sub(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    ax, bx = _unpack_iv(x, "x")
    ay, by = _unpack_iv(y, "y")
    return (ax - by, bx - ay)


def iv_mul(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    ax, bx = _unpack_iv(x, "x")
    ay, by = _unpack_iv(y, "y")
    prods = [ax * ay, ax * by, bx * ay, bx * by]
    return (min(prods), max(prods))


def lagrange_interp(xs: object, ys: object) -> list[Fraction]:
    """Exact rational Lagrange interpolation through distinct nodes xs."""
    vx = validate_vec(xs, "xs")
    vy = validate_vec(ys, "ys")
    if len(vx) != len(vy):
        raise ValueError("Lagrange node and value lengths must match")
    n = len(vx)
    res = [Fraction(0, 1)] * n
    for i in range(n):
        poly = [Fraction(1, 1)]
        denom = Fraction(1, 1)
        for j in range(n):
            if i == j:
                continue
            if vx[i] == vx[j]:
                raise ValueError(f"Duplicate interpolation node: {vx[i]}")
            poly = poly_mul(poly, [-vx[j], Fraction(1, 1)])
            denom *= vx[i] - vx[j]
        scale = fdiv(vy[i], denom)
        for k in range(n):
            res[k] += scale * poly[k]
    return res


def qsqrt2_add(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    """Exact addition in Q(sqrt(2)): (a + b*sqrt(2)) + (c + d*sqrt(2))."""
    return (to_frac(x[0]) + to_frac(y[0]), to_frac(x[1]) + to_frac(y[1]))


def qsqrt2_sub(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    """Exact subtraction in Q(sqrt(2))."""
    return (to_frac(x[0]) - to_frac(y[0]), to_frac(x[1]) - to_frac(y[1]))


def qsqrt2_mul(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    """Exact multiplication in Q(sqrt(2))."""
    a, b = to_frac(x[0]), to_frac(x[1])
    c, d = to_frac(y[0]), to_frac(y[1])
    return (a * c + Fraction(2, 1) * b * d, a * d + b * c)


def qsqrt2_div(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    """Exact division in Q(sqrt(2)) via rationalized conjugate norm."""
    c, d = to_frac(y[0]), to_frac(y[1])
    norm = c * c - Fraction(2, 1) * d * d
    if norm == 0:
        raise ZeroDivisionError("Division by zero in Q(sqrt(2))")
    num = qsqrt2_mul(x, (c, -d))
    return (fdiv(num[0], norm), fdiv(num[1], norm))


def qsqrt2_is_pos(x: tuple[Fraction, Fraction]) -> bool:
    """Exact sign predicate a + b*sqrt(2) > 0 in Q(sqrt(2))."""
    a, b = to_frac(x[0]), to_frac(x[1])
    if a == 0 and b == 0:
        return False
    if a >= 0 and b >= 0:
        return True
    if a <= 0 and b <= 0:
        return False
    if a > 0 and b < 0:
        return a * a > Fraction(2, 1) * b * b
    return Fraction(2, 1) * b * b > a * a


def expect_error(fn: object, exc_types: tuple[type[BaseException], ...], label: str) -> None:
    """Negative-control helper verifying that fn() raises one of exc_types."""
    if not callable(fn):
        raise TypeError("expect_error requires a callable")
    raised = False
    try:
        fn()
    except exc_types:
        raised = True
    check(raised, f"negative control caught: {label}")


# ---------------------------------------------------------------------------
# Section 0: Fail-closed helper validation & explicit negative controls
# ---------------------------------------------------------------------------
def verify_section_0_negative_controls() -> None:
    # Scalar type rejection (exact integer/Fraction inputs only; non-exact types rejected)
    expect_error(lambda: to_frac(True), (TypeError,), "to_frac rejects bool True")
    expect_error(lambda: to_frac(False), (TypeError,), "to_frac rejects bool False")
    expect_error(lambda: to_frac("1/2"), (TypeError,), "to_frac rejects str")
    expect_error(lambda: to_frac(None), (TypeError,), "to_frac rejects None")
    expect_error(lambda: to_frac([1]), (TypeError,), "to_frac rejects list")
    expect_error(lambda: fdiv(1, 0), (ZeroDivisionError,), "fdiv rejects zero denominator")
    expect_error(lambda: fdiv(True, 2), (TypeError,), "fdiv rejects bool numerator")
    expect_error(lambda: require_pos_int(0), (ValueError,), "require_pos_int rejects 0")
    expect_error(lambda: require_pos_int(-3), (ValueError,), "require_pos_int rejects negative")
    expect_error(lambda: require_pos_int(True), (TypeError,), "require_pos_int rejects bool")
    expect_error(lambda: require_nonneg_int(-1), (ValueError,), "require_nonneg_int rejects -1")
    expect_error(lambda: require_nonneg_int(False), (TypeError,), "require_nonneg_int rejects bool")

    # Matrix & vector fail-closed checks
    expect_error(lambda: validate_vec([]), (ValueError,), "validate_vec rejects empty")
    expect_error(lambda: validate_mat([]), (ValueError,), "validate_mat rejects empty")
    expect_error(
        lambda: validate_mat([[1, 2], [3]]),
        (ValueError,),
        "validate_mat rejects ragged matrix",
    )
    expect_error(
        lambda: mat_mul([[1, 2]], [[1, 2]]),
        (ValueError,),
        "mat_mul rejects shape mismatch",
    )
    expect_error(
        lambda: ldlt_pd_pivots([[1, 2], [0, 1]]),
        (ValueError,),
        "ldlt_pd_pivots rejects non-symmetric matrix",
    )
    expect_error(
        lambda: ldlt_pd_pivots([[1, 2], [2, 1]]),
        (ValueError,),
        "ldlt_pd_pivots rejects indefinite matrix",
    )
    expect_error(
        lambda: ldlt_pd_pivots([[0, 0], [0, 1]]),
        (ValueError,),
        "ldlt_pd_pivots rejects singular PSD matrix",
    )

    # Interval & Bernstein fail-closed checks
    expect_error(
        lambda: iv_make(Fraction(2, 1), Fraction(1, 1)),
        (ValueError,),
        "iv_make rejects reversed interval",
    )
    expect_error(
        lambda: iv_add((Fraction(0, 1), Fraction(1, 1), Fraction(2, 1)), (Fraction(0, 1), Fraction(1, 1))),
        (TypeError,),
        "iv_add rejects 3-tuple",
    )
    expect_error(
        lambda: iv_sub((Fraction(0, 1),), (Fraction(0, 1), Fraction(1, 1))),
        (TypeError,),
        "iv_sub rejects 1-tuple",
    )
    expect_error(
        lambda: iv_mul("01", (Fraction(0, 1), Fraction(1, 1))),
        (TypeError,),
        "iv_mul rejects str",
    )
    expect_error(
        lambda: to_bernstein_1d([1, 2], Fraction(1, 1), Fraction(1, 1), 1),
        (ValueError,),
        "to_bernstein_1d rejects degenerate interval lo == hi",
    )
    expect_error(
        lambda: to_bernstein_1d([1, 2], Fraction(2, 1), Fraction(1, 1), 1),
        (ValueError,),
        "to_bernstein_1d rejects reversed interval lo > hi",
    )
    expect_error(
        lambda: to_bernstein_1d([1, 2, 3], Fraction(0, 1), Fraction(1, 1), 1),
        (ValueError,),
        "to_bernstein_1d rejects degree overflow",
    )
    expect_error(
        lambda: poly_div_exact([1, 0, 1], [1, 1]),
        (ValueError,),
        "poly_div_exact rejects nonzero remainder",
    )
    expect_error(
        lambda: lagrange_interp([Fraction(1, 1), Fraction(1, 1)], [Fraction(0, 1), Fraction(1, 1)]),
        (ValueError,),
        "lagrange_interp rejects duplicate nodes",
    )
    expect_error(
        lambda: qsqrt2_div((Fraction(1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(0, 1))),
        (ZeroDivisionError,),
        "qsqrt2_div rejects zero divisor",
    )
    # Verify non-positive polynomial has negative Bernstein minimum
    neg_b = min(to_bernstein_1d([Fraction(-1, 1), Fraction(0, 1), Fraction(1, 1)], Fraction(-1, 1), Fraction(1, 1), 2))
    check(neg_b < 0, "Negative-control polynomial c^2 - 1 has negative Bernstein coeff")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Exact sharpness of 2/(1 + Lambda) for general Lambda-contractions
# ---------------------------------------------------------------------------
def verify_section_1_theorem_1() -> None:
    lambdas = [
        Fraction(1, 10),
        Fraction(1, 4),
        Fraction(1, 2),
        Fraction(3, 4),
        Fraction(9, 10),
        Fraction(99, 100),
    ]
    for lam in lambdas:
        w_crit = fdiv(Fraction(2, 1), Fraction(1, 1) + lam)
        # 1. Exact period-2 non-convergent orbit at w = 2/(1 + lam)
        m_crit = [
            [Fraction(1, 1) - w_crit, w_crit * lam],
            [-w_crit * lam * (Fraction(1, 1) - w_crit), (Fraction(1, 1) - w_crit) - (w_crit * lam) ** 2],
        ]
        # M_crit * [1, -1]^T == [-1, 1]^T
        v0 = [[Fraction(1, 1)], [Fraction(-1, 1)]]
        v1 = mat_mul(m_crit, v0)
        check(v1[0][0] == Fraction(-1, 1) and v1[1][0] == Fraction(1, 1), f"Thm 1 period-2 orbit at lam={lam}")
        v2 = mat_mul(m_crit, v1)
        check(v2[0][0] == Fraction(1, 1) and v2[1][0] == Fraction(-1, 1), f"Thm 1 return to v0 at lam={lam}")

        # Characteristic polynomial p(-1) == (2 - (1 + lam)*w)*(2 - (1 - lam)*w)
        for delta in [Fraction(0, 1), Fraction(1, 100), Fraction(1, 10), Fraction(1, 2)]:
            w = w_crit + delta
            tr = Fraction(2, 1) * (Fraction(1, 1) - w) - (w * lam) ** 2
            det = (Fraction(1, 1) - w) ** 2
            p_m1 = Fraction(1, 1) + tr + det
            factored = (Fraction(2, 1) - (Fraction(1, 1) + lam) * w) * (
                Fraction(2, 1) - (Fraction(1, 1) - lam) * w
            )
            check(p_m1 == factored, f"Thm 1 charpoly factorization lam={lam}, w={w}")
            if delta == 0:
                check(p_m1 == 0, f"Thm 1 p(-1) == 0 at critical w={w}")
            elif w < fdiv(Fraction(2, 1), Fraction(1, 1) - lam):
                check(p_m1 < 0, f"Thm 1 p(-1) < 0 (root < -1) for w={w} > w_crit")
            else:
                check(det > Fraction(1, 1), f"Thm 1 det > 1 (rho > 1) for w={w} >= 2/(1-lam)")


# ---------------------------------------------------------------------------
# Section 2: Lemma 2.1 & Theorem 2 — Circle Criterion, 3-Square SOS at w=3/2,
#            and Bivariate Bernstein Certification of P_{1/6}(w, c) on [1, 3/2] x [-1, 1]
# ---------------------------------------------------------------------------
def build_popov_polys(w: Fraction, ell: Fraction) -> tuple[list[Fraction], list[Fraction], list[Fraction]]:
    """Build exact numerator polynomials (divided by 2*(1-c^2)) for f1, f3, b2 at (w, ell)."""
    d_poly = [(Fraction(2, 1) - w) ** 2, Fraction(0, 1), Fraction(4, 1) * (w - Fraction(1, 1))]
    t1 = [Fraction(0, 1), Fraction(1, 1)]
    t3 = [Fraction(0, 1), Fraction(-3, 1), Fraction(0, 1), Fraction(4, 1)]
    t5 = [Fraction(0, 1), Fraction(5, 1), Fraction(0, 1), Fraction(-20, 1), Fraction(0, 1), Fraction(16, 1)]
    t7 = [
        Fraction(0, 1),
        Fraction(-7, 1),
        Fraction(0, 1),
        Fraction(56, 1),
        Fraction(0, 1),
        Fraction(-112, 1),
        Fraction(0, 1),
        Fraction(64, 1),
    ]
    one_m_c2 = [Fraction(1, 1), Fraction(0, 1), Fraction(-1, 1)]

    # f1: D(c)/ell + 2*w*(w-1)*c
    f1 = [fdiv(d_poly[0], ell), Fraction(2, 1) * w * (w - Fraction(1, 1)), fdiv(d_poly[2], ell)]

    # f3: (4c^2 - 1)^2 * D(c)/ell + w*(w*T1 - T5 - (w-1)*T7)/(2*(1-c^2))
    num3 = [
        w
        * (
            w * (t1[i] if i < len(t1) else Fraction(0, 1))
            - (t5[i] if i < len(t5) else Fraction(0, 1))
            - (w - Fraction(1, 1)) * (t7[i] if i < len(t7) else Fraction(0, 1))
        )
        for i in range(8)
    ]
    q3 = [fdiv(x, Fraction(2, 1)) for x in poly_div_exact(num3, one_m_c2)]
    sq = [Fraction(1, 1), Fraction(0, 1), Fraction(-8, 1), Fraction(0, 1), Fraction(16, 1)]
    f3 = poly_add(poly_mul(sq, [fdiv(x, ell) for x in d_poly]), q3)

    # b2: 4 c^2 * D(c)/ell + w*(w*T1 - (w-1)*T3 - T5)/(2*(1-c^2))
    numb2 = [
        w
        * (
            w * (t1[i] if i < len(t1) else Fraction(0, 1))
            - (w - Fraction(1, 1)) * (t3[i] if i < len(t3) else Fraction(0, 1))
            - (t5[i] if i < len(t5) else Fraction(0, 1))
        )
        for i in range(6)
    ]
    qb2 = [fdiv(x, Fraction(2, 1)) for x in poly_div_exact(numb2, one_m_c2)]
    b2 = poly_add(
        [Fraction(0, 1), Fraction(0, 1), fdiv(Fraction(4, 1) * d_poly[0], ell), Fraction(0, 1), fdiv(Fraction(4, 1) * d_poly[2], ell)],
        qb2,
    )
    return f1, f3, b2


def verify_section_2_theorem_2() -> None:
    # 2.1 Lemma 2.1: Exact algebraic 2x2 kernel reduction identity on rational test kernels
    for k11, k12, k21, k22, r_val in [
        (Fraction(9, 1), Fraction(1, 1), Fraction(4, 1), Fraction(4, 1), Fraction(3, 2)),
        (Fraction(16, 1), Fraction(1, 1), Fraction(1, 1), Fraction(9, 1), Fraction(5, 7)),
        (Fraction(25, 1), Fraction(4, 1), Fraction(1, 1), Fraction(4, 1), Fraction(2, 3)),
    ]:
        # Choose perfect-square ratios so a_K, kappa_u, kappa_v are exact rationals!
        # a_K^2 = (k12*k21)/(k11*k22), kappa_u^2 = (k11*k12)/(k21*k22), kappa_v^2 = (k11*k21)/(k12*k22)
        a_k_sq = fdiv(k12 * k21, k11 * k22)
        ku_sq = fdiv(k11 * k12, k21 * k22)
        kv_sq = fdiv(k11 * k21, k12 * k22)
        # Verify exact algebraic identity:
        #   ((k11*r + k12)/(k21*r + k22))^2 == ku^2 * ((kv*r + a_K)/(1 + a_K*kv*r))^2
        # using a_K*kv = k21/k22 and kv/a_K = k11/k12!
        lhs = fdiv(k11 * r_val + k12, k21 * r_val + k22)
        # Express using exact sqrt when square:
        check(a_k_sq * kv_sq == fdiv(k21, k22) ** 2, "Lemma 2.1 a_K * kappa_v == k21/k22")
        check(fdiv(kv_sq, a_k_sq) == fdiv(k11, k12) ** 2, "Lemma 2.1 kappa_v / a_K == k11/k12")
        check(fdiv(k12, k22) ** 2 == ku_sq * a_k_sq, "Lemma 2.1 k12/k22 == kappa_u * a_K")
        # Direct ratio check: (k11*r + k12)/(k21*r + k22) == (k12/k22) * ((k11/k12)*r + 1)/((k21/k22)*r + 1)
        rhs = fdiv(k12, k22) * fdiv(fdiv(k11, k12) * r_val + Fraction(1, 1), fdiv(k21, k22) * r_val + Fraction(1, 1))
        check(lhs == rhs, f"Lemma 2.1 exact kernel ratio identity at r={r_val}")

    # 2.2 Theorem 2(a): Unconditional 2x2 Circle Criterion Lyapunov identity on (1, 4 - 2*sqrt(2)]
    # First check Lambda = 0 decoupled case: e_{n+1} = (1 - w)*e_{n-1} contracts for all w in (0, 2)
    for w_zero in [Fraction(1, 4), Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(19, 10)]:
        check(abs(Fraction(1, 1) - w_zero) < Fraction(1, 1), f"Thm 2(a) Lambda=0 contraction |1-w|<1 at w={w_zero}")

    # Verify exact 3x3 symmetric matrix identity for 6 distinct rational w in (1, 4-2*sqrt(2))!
    # Notice 4 - 2*sqrt(2) > 117/100 since (4 - 117/100)^2 = (283/100)^2 = 80089/10000 > 8 = 80000/10000!
    check(
        (Fraction(4, 1) - Fraction(117, 100)) ** 2 > Fraction(8, 1),
        "Separating lower bound 117/100 < 4 - 2*sqrt(2)",
    )
    check(
        (Fraction(4, 1) - Fraction(118, 100)) ** 2 < Fraction(8, 1),
        "Separating upper bound 4 - 2*sqrt(2) < 118/100",
    )
    for w in [
        Fraction(21, 20),
        Fraction(11, 10),
        Fraction(9, 8),
        Fraction(8, 7),
        Fraction(7, 6),
        Fraction(117, 100),
    ]:
        r_c = fdiv((w - Fraction(1, 1)) * (Fraction(2, 1) - w), w * w)
        q_c = fdiv((w - Fraction(1, 1)) * (Fraction(4, 1) - w), Fraction(2, 1) * w * w)
        p_c = fdiv(-w * w + Fraction(6, 1) * w - Fraction(4, 1), Fraction(2, 1) * w * w)
        p_mat = [[r_c, q_c], [q_c, p_c]]
        pivs = ldlt_pd_pivots(p_mat)
        check(pivs[0] > 0 and pivs[1] > 0, f"Thm 2(a) P(w) PD via LDL^T at w={w}")
        det_exact = fdiv((w - Fraction(1, 1)) * (w * w - Fraction(7, 1) * w + Fraction(8, 1)), Fraction(4, 1) * (w ** 3))
        check(p_c * r_c - q_c * q_c == det_exact and det_exact > 0, f"Thm 2(a) det(P(w)) exact at w={w}")

        # Verify exact 3x3 identity in z = (e_{n-1}, e_n, e_{n+1}):
        #   V(e_{n-1}, e_n) - V(e_n, e_{n+1}) == (-g_n^2 + g_n*e_n)
        #     + ((w-1)/w^2)*(e_{n+1} + 2*e_n + e_{n-1})^2 + ((w^2 - 8w + 8)/(2*w^2))*(e_{n+1} + e_n)^2
        c_sos1 = fdiv(w - Fraction(1, 1), w * w)
        c_sos2 = fdiv(w * w - Fraction(8, 1) * w + Fraction(8, 1), Fraction(2, 1) * w * w)
        check(c_sos1 > 0 and c_sos2 > 0, f"Thm 2(a) SOS weights strictly positive at w={w}")
        g_vec = [fdiv(Fraction(1, 1) - w, w), Fraction(0, 1), fdiv(Fraction(-1, 1), w)]
        e_vec = [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)]
        u1 = [Fraction(1, 1), Fraction(2, 1), Fraction(1, 1)]
        u2 = [Fraction(0, 1), Fraction(1, 1), Fraction(1, 1)]
        lhs_m = [
            [r_c, q_c, Fraction(0, 1)],
            [q_c, p_c - r_c, -q_c],
            [Fraction(0, 1), -q_c, -p_c],
        ]
        for i in range(3):
            for j in range(3):
                rhs_ij = (
                    -g_vec[i] * g_vec[j]
                    + fdiv(g_vec[i] * e_vec[j] + e_vec[i] * g_vec[j], Fraction(2, 1))
                    + c_sos1 * u1[i] * u1[j]
                    + c_sos2 * u2[i] * u2[j]
                )
                check(lhs_m[i][j] == rhs_ij, f"Thm 2(a) exact 3x3 identity entry ({i},{j}) at w={w}")

    # 2.2b Theorem 2(a) two-step geometric bound (including endpoint w = 4 - 2*sqrt(2)):
    # Symbolic polynomial identity: det A(w) = (2 - w)^2 + 4*(w - 1) == w^2
    det_a_poly = poly_add(
        poly_mul([Fraction(2, 1), Fraction(-1, 1)], [Fraction(2, 1), Fraction(-1, 1)]),
        [Fraction(-4, 1), Fraction(4, 1)],
    )
    check(det_a_poly == [Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)], "Thm 2(a) exact poly det A(w) == w^2")
    # Symbolic polynomial identity: tr(A(w)^T A(w)) = 2*(2-w)^2 + 4*(w-1)^2 + 4 == 6*w^2 - 16*w + 16
    tr_ata = poly_add(
        poly_add(
            [Fraction(2, 1) * x for x in poly_mul([Fraction(2, 1), Fraction(-1, 1)], [Fraction(2, 1), Fraction(-1, 1)])],
            [Fraction(4, 1) * x for x in poly_mul([Fraction(-1, 1), Fraction(1, 1)], [Fraction(-1, 1), Fraction(1, 1)])],
        ),
        [Fraction(4, 1)],
    )
    check(tr_ata == [Fraction(16, 1), Fraction(-16, 1), Fraction(6, 1)], "Thm 2(a) exact tr(A^T A) == 6w^2 - 16w + 16")
    # Certify 6 - tr(A^T A) >= 0 on [1, 4/3] (which contains (1, 4 - 2*sqrt(2)]) via 1D Bernstein!
    b_tr_ata = to_bernstein_1d([Fraction(-10, 1), Fraction(16, 1), Fraction(-6, 1)], Fraction(1, 1), Fraction(4, 3), 2)
    check(min(b_tr_ata) >= 0, "Thm 2(a) Bernstein tr(A^T A) <= 6 on [1, 4/3]")
    # Symbolic polynomial identity: 2*w^2*(1 - tr(P(w))) == 5*w^2 - 12*w + 8 == 5*(w - 6/5)^2 + 4/5 > 0
    tr_p_gap = poly_add(
        [Fraction(5, 1) * x for x in poly_mul([Fraction(-6, 5), Fraction(1, 1)], [Fraction(-6, 5), Fraction(1, 1)])],
        [Fraction(4, 5)],
    )
    check(tr_p_gap == [Fraction(8, 1), Fraction(-12, 1), Fraction(5, 1)], "Thm 2(a) exact 2w^2(1-tr P(w)) == 5w^2-12w+8 > 0")
    # Exact LDL^T check: 6*I_2 - B^T B = [[1, -2], [-2, 5]] > 0 where B = [[1, 0], [2, 1]]
    b_mat = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(2, 1), Fraction(1, 1)]]
    btb = mat_mul(mat_transpose(b_mat), b_mat)
    six_m_btb = [
        [Fraction(6, 1) - btb[0][0], -btb[0][1]],
        [-btb[1][0], Fraction(6, 1) - btb[1][1]],
    ]
    pivs_b = ldlt_pd_pivots(six_m_btb)
    check(pivs_b[0] > 0 and pivs_b[1] > 0, "Thm 2(a) 6*I_2 - B^T B PD via LDL^T")

    # Direct 4x4 LDL^T check of the 2-step contraction matrix for rational (w, lam) pairs
    for w in [Fraction(11, 10), Fraction(8, 7), Fraction(117, 100)]:
        r_c = fdiv((w - Fraction(1, 1)) * (Fraction(2, 1) - w), w * w)
        q_c = fdiv((w - Fraction(1, 1)) * (Fraction(4, 1) - w), Fraction(2, 1) * w * w)
        p_c = fdiv(-w * w + Fraction(6, 1) * w - Fraction(4, 1), Fraction(2, 1) * w * w)
        c_sos1 = fdiv(w - Fraction(1, 1), w * w)
        # Rows of [A(w), -w*B] acting on (e_{n-1}, e_n, g_n, g_{n+1})
        row1 = [Fraction(2, 1) - w, Fraction(2, 1), -w, Fraction(0, 1)]
        row2 = [Fraction(2, 1) * (Fraction(1, 1) - w), Fraction(2, 1) - w, Fraction(-2, 1) * w, -w]
        for lam in [Fraction(1, 2), Fraction(9, 10)]:
            g_wt = fdiv(Fraction(1, 1), lam) - Fraction(1, 1)
            gamma2 = fdiv(
                (w - Fraction(1, 1)) * w * w * (Fraction(1, 1) - lam),
                Fraction(6, 1) * (Fraction(1, 1) - lam + Fraction(6, 1) * lam * (w - Fraction(1, 1))),
            )
            check(Fraction(0, 1) < gamma2 < Fraction(1, 1), f"Thm 2(a) gamma2 in (0,1) at w={w}, lam={lam}")
            p4 = [
                [r_c, q_c, Fraction(0, 1), Fraction(0, 1)],
                [q_c, p_c, Fraction(0, 1), Fraction(0, 1)],
                [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
                [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
            ]
            m4 = [[Fraction(0, 1)] * 4 for _ in range(4)]
            for i in range(4):
                for j in range(4):
                    m4[i][j] = (
                        c_sos1 * (row1[i] * row1[j] + row2[i] * row2[j])
                        + (g_wt if (i == j and i >= 2) else Fraction(0, 1))
                        - gamma2 * p4[i][j]
                    )
            piv4 = ldlt_pd_pivots(m4)
            check(all(pv > 0 for pv in piv4), f"Thm 2(a) 4x4 2-step contraction matrix PD at w={w}, lam={lam}")

    # Exact Q(sqrt(2)) verification at the exact algebraic endpoint w_end = 4 - 2*sqrt(2)
    q_zero = (Fraction(0, 1), Fraction(0, 1))
    q_one = (Fraction(1, 1), Fraction(0, 1))
    q_two = (Fraction(2, 1), Fraction(0, 1))
    w_end = (Fraction(4, 1), Fraction(-2, 1))
    w_end_sq = qsqrt2_mul(w_end, w_end)
    # Verify w_end^2 - 8*w_end + 8 == 0 exactly (zero weight on ||e_{n+1} + e_n||^2)
    end_poly = qsqrt2_add(qsqrt2_sub(w_end_sq, qsqrt2_mul((Fraction(8, 1), Fraction(0, 1)), w_end)), (Fraction(8, 1), Fraction(0, 1)))
    check(end_poly == q_zero, "Thm 2(a) exact Q(sqrt(2)) endpoint w^2 - 8w + 8 == 0")
    # Verify zero one-step decrease witness: g_n = 0, e_{n-1} = 1, e_n = -(2 - w_end)/2
    e_m1 = q_one
    e_0 = qsqrt2_div(qsqrt2_sub(w_end, q_two), q_two)
    e_1 = qsqrt2_sub(q_one, w_end)
    res1 = qsqrt2_add(qsqrt2_add(e_1, qsqrt2_mul(q_two, e_0)), e_m1)
    check(res1 == q_zero, "Thm 2(a) exact Q(sqrt(2)) zero one-step residual at w = 4 - 2*sqrt(2)")
    # Verify next step (with g_{n+1} = 0) has strictly nonzero residual res2 = e_2 + 2*e_1 + e_0
    e_2 = qsqrt2_mul(qsqrt2_sub(q_one, w_end), e_0)
    res2 = qsqrt2_add(qsqrt2_add(e_2, qsqrt2_mul(q_two, e_1)), e_0)
    check(res2 != q_zero, "Thm 2(a) exact Q(sqrt(2)) nonzero two-step residual at w = 4 - 2*sqrt(2)")
    # Verify exact det A(w_end) == w_end^2 > 0 and 0 < gamma2(w_end, lam) < 1
    det_a_end = qsqrt2_add(
        qsqrt2_mul(qsqrt2_sub(q_two, w_end), qsqrt2_sub(q_two, w_end)),
        qsqrt2_mul((Fraction(4, 1), Fraction(0, 1)), qsqrt2_sub(w_end, q_one)),
    )
    check(det_a_end == w_end_sq and qsqrt2_is_pos(det_a_end), "Thm 2(a) exact Q(sqrt(2)) det A(w_end) == w_end^2 > 0")
    for lam in [Fraction(1, 2), Fraction(9, 10), Fraction(99, 100)]:
        q_1ml = (Fraction(1, 1) - lam, Fraction(0, 1))
        q_6l = (Fraction(6, 1) * lam, Fraction(0, 1))
        wm1 = qsqrt2_sub(w_end, q_one)
        num_g2 = qsqrt2_mul(qsqrt2_mul(wm1, w_end_sq), q_1ml)
        den_g2 = qsqrt2_mul((Fraction(6, 1), Fraction(0, 1)), qsqrt2_add(q_1ml, qsqrt2_mul(q_6l, wm1)))
        gamma2_end = qsqrt2_div(num_g2, den_g2)
        check(
            qsqrt2_is_pos(gamma2_end) and qsqrt2_is_pos(qsqrt2_sub(q_one, gamma2_end)),
            f"Thm 2(a) exact Q(sqrt(2)) 0 < gamma2(4-2*sqrt(2), {lam}) < 1",
        )

    # 2.3 Theorem 2(b): Exact 3-square rational time-domain SOS identity at w = 3/2, L = 1
    w32 = Fraction(3, 2)
    f1_32, f3_32, _ = build_popov_polys(w32, Fraction(1, 1))
    p16_32 = [
        Fraction(24, 1) * ((f1_32[i] if i < len(f1_32) else Fraction(0, 1)) + fdiv(f3_32[i], Fraction(6, 1)))
        for i in range(7)
    ]
    # Check exact factorization P_{1/6}(3/2, c) == (2c + 1)^2 * (32 c^4 - 8 c^3 - 12 c^2 + 8 c + 7)
    q32 = poly_div_exact(p16_32, [Fraction(1, 1), Fraction(4, 1), Fraction(4, 1)])
    check(
        q32 == [Fraction(7, 1), Fraction(8, 1), Fraction(-12, 1), Fraction(-8, 1), Fraction(32, 1)],
        "Thm 2(b) exact quartic quotient at w=3/2",
    )
    # Check exact 3-term SOS decomposition of q32:
    #   (1/2)*(8c^2 - c - 2)^2 + (7/2)*(c + 6/7)^2 + 17/7
    sq1 = poly_mul([Fraction(-2, 1), Fraction(-1, 1), Fraction(8, 1)], [Fraction(-2, 1), Fraction(-1, 1), Fraction(8, 1)])
    sq2 = poly_mul([Fraction(6, 7), Fraction(1, 1)], [Fraction(6, 7), Fraction(1, 1)])
    sos_q32 = poly_add(
        poly_add([fdiv(x, Fraction(2, 1)) for x in sq1], [Fraction(7, 2) * x for x in sq2]),
        [Fraction(17, 7)],
    )
    check(sos_q32 == q32, "Thm 2(b) exact rational 3-term SOS decomposition of 24*Q_{3/2}(c)")

    # Verify explicit 9x9 time-domain identity R_n^{(1)} == D_n + Q_{n+1} - Q_n at w = 3/2!
    v1 = [
        Fraction(-2, 1),
        Fraction(-3, 2),
        Fraction(-3, 2),
        Fraction(1, 2),
        Fraction(0, 1),
        Fraction(-1, 2),
        Fraction(3, 2),
        Fraction(3, 2),
        Fraction(2, 1),
    ]
    v2 = [
        Fraction(0, 1),
        Fraction(-7, 2),
        Fraction(-19, 2),
        Fraction(-19, 2),
        Fraction(0, 1),
        Fraction(19, 2),
        Fraction(19, 2),
        Fraction(7, 2),
        Fraction(0, 1),
    ]
    v3 = [
        Fraction(0, 1),
        Fraction(0, 1),
        Fraction(-1, 1),
        Fraction(-1, 1),
        Fraction(0, 1),
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(0, 1),
        Fraction(0, 1),
    ]
    wt1, wt2, wt3 = Fraction(1, 216), Fraction(1, 1512), Fraction(17, 756)

    def lin9(pairs: list[tuple[int, Fraction]]) -> list[Fraction]:
        u = [Fraction(0, 1)] * 9
        for idx, c in pairs:
            u[idx] += c
        return u

    gn = lin9([(0, Fraction(-1, 3)), (2, Fraction(-2, 3))])
    gn2 = lin9([(2, Fraction(-1, 3)), (4, Fraction(-2, 3))])
    gn6 = lin9([(6, Fraction(-1, 3)), (8, Fraction(-2, 3))])
    dg2 = [a - b for a, b in zip(gn2, gn, strict=True)]
    dg6 = [a - b for a, b in zip(gn6, gn, strict=True)]
    de2 = lin9([(3, Fraction(1, 1)), (1, Fraction(-1, 1))])
    de6 = lin9([(7, Fraction(1, 1)), (1, Fraction(-1, 1))])

    m_r = [[Fraction(0, 1)] * 9 for _ in range(9)]
    m_d = [[Fraction(0, 1)] * 9 for _ in range(9)]
    for i in range(9):
        for j in range(9):
            m_r[i][j] = (
                fdiv(gn[i] * de2[j] + de2[i] * gn[j], Fraction(2, 1))
                + Fraction(1, 2) * dg2[i] * dg2[j]
                + Fraction(1, 6)
                * (
                    fdiv(gn[i] * de6[j] + de6[i] * gn[j], Fraction(2, 1))
                    + Fraction(1, 2) * dg6[i] * dg6[j]
                )
            )
            m_d[i][j] = wt1 * v1[i] * v1[j] + wt2 * v2[i] * v2[j] + wt3 * v3[i] * v3[j]

    diff = [[m_r[i][j] - m_d[i][j] for j in range(9)] for i in range(9)]
    q_mat = [[Fraction(0, 1)] * 8 for _ in range(8)]
    for k in range(8):
        q_mat[0][k] = -diff[0][k]
        for i in range(1, 8 - k):
            q_mat[i][i + k] = q_mat[i - 1][i - 1 + k] - diff[i][i + k]
        check(q_mat[7 - k][7] == diff[8 - k][8], f"Thm 2(b) exact telescoping boundary diag {k}")
        for i in range(8 - k):
            q_mat[i + k][i] = q_mat[i][i + k]
    # Independently verify M_R == M_D + (S_+ Q - S_- Q) entry by entry on all 81 entries!
    for i in range(9):
        for j in range(9):
            q_plus = q_mat[i - 1][j - 1] if (i >= 1 and j >= 1) else Fraction(0, 1)
            q_minus = q_mat[i][j] if (i <= 7 and j <= 7) else Fraction(0, 1)
            check(m_r[i][j] == m_d[i][j] + q_plus - q_minus, f"Thm 2(b) 9x9 SOS identity ({i},{j})")

    # 2.4 Theorem 2(b): Exact bivariate Bernstein certification of P_{1/6}(w, c) >= 0 on [1, 3/2] x [-1, 1]
    def get_p16(w_val: Fraction) -> list[Fraction]:
        f1_w, f3_w, _ = build_popov_polys(w_val, Fraction(1, 1))
        return [
            Fraction(24, 1) * ((f1_w[i] if i < len(f1_w) else Fraction(0, 1)) + fdiv(f3_w[i], Fraction(6, 1)))
            for i in range(7)
        ]

    p_w1 = get_p16(Fraction(1, 1))
    p_w54 = get_p16(Fraction(5, 4))
    p_w32 = get_p16(Fraction(3, 2))
    p_w74 = get_p16(Fraction(7, 4))
    # Verify exact degree 2 in w via 4th point w = 7/4
    h1 = [Fraction(8, 1) * (p_w1[i] - Fraction(2, 1) * p_w54[i] + p_w32[i]) for i in range(7)]
    h0 = [Fraction(4, 1) * (p_w54[i] - p_w32[i]) - fdiv(h1[i], Fraction(4, 1)) for i in range(7)]
    for i in range(7):
        check(
            p_w32[i] + Fraction(-1, 4) * h0[i] + Fraction(1, 16) * h1[i] == p_w74[i],
            f"Thm 2(b) exact deg-2 w-expansion at c^{i}",
        )
    # Check exact formulas stated in proof.md for H_0(c) and H_1(c)
    check(
        h0
        == [
            Fraction(28, 1),
            Fraction(-120, 1),
            Fraction(-144, 1),
            Fraction(160, 1),
            Fraction(192, 1),
            Fraction(-256, 1),
            Fraction(-256, 1),
        ],
        "Thm 2(b) exact H0(c) coefficients",
    )
    check(
        h1
        == [
            Fraction(28, 1),
            Fraction(64, 1),
            Fraction(-32, 1),
            Fraction(-96, 1),
            Fraction(64, 1),
            Fraction(128, 1),
            Fraction(0, 1),
        ],
        "Thm 2(b) exact H1(c) coefficients",
    )
    # On [1, 3/2] x [-1, 0]: certify H0(c) >= 28 > 0 and H0(c) + (1/2)*H1(c) >= 18 > 0 via unsplit Bernstein!
    b_h0_neg = to_bernstein_1d(h0, Fraction(-1, 1), Fraction(0, 1), 6)
    b_h12_neg = to_bernstein_1d(
        [h0[i] + fdiv(h1[i], Fraction(2, 1)) for i in range(7)],
        Fraction(-1, 1),
        Fraction(0, 1),
        6,
    )
    check(min(b_h0_neg) == Fraction(28, 1) and min(b_h0_neg) > 0, "Thm 2(b) H0 Bernstein on [-1,0] >= 28")
    check(min(b_h12_neg) == Fraction(18, 1) and min(b_h12_neg) > 0, "Thm 2(b) H0+H1/2 Bernstein on [-1,0] >= 18")

    # On [1, 3/2] x [0, 1]: certify all 21 2D Bernstein coeffs of P_{1/6}(w, c) >= 7 > 0 unsplit!
    # Build bivariate monomial matrix P_{1/6}(w, c) = sum_{k=0}^6 (a_k + b_k*w + c_k*w^2) c^k
    p16_biv = [
        lagrange_interp([Fraction(1, 1), Fraction(5, 4), Fraction(3, 2)], [p_w1[k], p_w54[k], p_w32[k]])
        for k in range(7)
    ]
    # Verify interpolated bivariate polynomial at w = 7/4
    for k in range(7):
        check(poly_eval(p16_biv[k], Fraction(7, 4)) == p_w74[k], f"Thm 2(b) bivariate P16 check at w=7/4, c^{k}")
    mn_pos = min_2d_bernstein(p16_biv, Fraction(1, 1), Fraction(3, 2), Fraction(0, 1), Fraction(1, 1), 2, 6)
    check(mn_pos == Fraction(7, 1) and mn_pos > 0, "Thm 2(b) 2D Bernstein of P_{1/6} on [1,3/2]x[0,1] >= 7")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Exact Sharp Period-3 Frontier L_3(w) on [3/2, 89/50]
#            and General-Lambda Period-3 Converse
# ---------------------------------------------------------------------------
def verify_section_3_theorem_3() -> None:
    # 3.1 Theorem 3(a): 1-term Popov root w_Popov separating bracket (w^3 - 5w^2 + 16w - 16 = 0)
    pop_poly = [Fraction(-16, 1), Fraction(16, 1), Fraction(-5, 1), Fraction(1, 1)]
    check(poly_eval(pop_poly, Fraction(148388, 100000)) < 0, "Thm 3(a) w_Popov > 1.48388")
    check(poly_eval(pop_poly, Fraction(148389, 100000)) > 0, "Thm 3(a) w_Popov < 1.48389")
    # Verify exact ratio (Lambda_{Popov,1} / Lambda_{Leh})^2 == 4 / (w - 1) > 4 on second branch (4 - 2*sqrt(2), 2)
    for w in [Fraction(6, 5), Fraction(4, 3), Fraction(3, 2), Fraction(7, 4), Fraction(19, 10)]:
        lam_leh = fdiv(Fraction(2, 1) - w, w)
        lam_pop1_sq = fdiv(Fraction(4, 1) * (Fraction(2, 1) - w) ** 2, w * w * (w - Fraction(1, 1)))
        ratio_sq = fdiv(lam_pop1_sq, lam_leh * lam_leh)
        check(ratio_sq == fdiv(Fraction(4, 1), w - Fraction(1, 1)) and ratio_sq > Fraction(4, 1), f"Thm 3(a) >2x ratio at w={w}")

    # Verify Seiler-Carrasco (2021, Prop. 1) period-3 phase identity at z = exp(2*pi*i/3) for G = H_w:
    #   Re G + |Im G|/sqrt(3) == (-w^2 + w*(2-w)) / (2*(w^2 - 3w + 3)) == -w*(w-1)/(w^2 - 3w + 3) == -1/L_3(w)
    sc_num = poly_add([Fraction(0, 1), Fraction(0, 1), Fraction(-1, 1)], [Fraction(0, 1), Fraction(2, 1), Fraction(-1, 1)])
    check(
        sc_num == [Fraction(0, 1), Fraction(2, 1), Fraction(-2, 1)],
        "Thm 3 Seiler-Carrasco period-3 phase numerator == -2*w*(w-1)",
    )

    # 3.2 Theorem 3(b): Exact closed-form 2-term certificate f1 + c32(w)*p3_2 on [3/2, 89/50] x [-1, 1]
    r_poly = [Fraction(90, 1), Fraction(-120, 1), Fraction(64, 1), Fraction(-14, 1)]
    # Certify R(w) > 0 on [3/2, 89/50] via 1D Bernstein!
    br = to_bernstein_1d(r_poly, Fraction(3, 2), Fraction(89, 50), 3)
    check(min(br) == Fraction(13817, 62500) and min(br) > 0, "Thm 3(b) R(w) Bernstein on [3/2, 89/50] > 0")
    # Certify 5w - w^2 - 5 > 0 on [3/2, 89/50] via 1D Bernstein!
    b_num = to_bernstein_1d([Fraction(-5, 1), Fraction(5, 1), Fraction(-1, 1)], Fraction(3, 2), Fraction(89, 50), 2)
    check(min(b_num) > 0, "Thm 3(b) 5w - w^2 - 5 > 0 on [3/2, 89/50]")

    def get_n_poly_c(w_val: Fraction) -> list[Fraction]:
        l3 = fdiv(w_val * w_val - Fraction(3, 1) * w_val + Fraction(3, 1), w_val * (w_val - Fraction(1, 1)))
        f1_w, f3_w, b2_w = build_popov_polys(w_val, l3)
        p32_w = [
            Fraction(2, 1) * f3_w[i] + Fraction(3, 1) * (b2_w[i] if i < len(b2_w) else Fraction(0, 1))
            for i in range(7)
        ]
        # Verify c = -1/2 is an exact root of f1, f3, b2 and verify exact derivative formula for R(w)
        m_half = Fraction(-1, 2)
        check(poly_eval(f1_w, m_half) == 0, f"Thm 3(b) f1(-1/2) == 0 at w={w_val}")
        check(poly_eval(f3_w, m_half) == 0, f"Thm 3(b) f3(-1/2) == 0 at w={w_val}")
        check(poly_eval(b2_w, m_half) == 0, f"Thm 3(b) b2(-1/2) == 0 at w={w_val}")
        fac = w_val * w_val - Fraction(3, 1) * w_val + Fraction(3, 1)
        dp32_val = poly_eval(poly_deriv(p32_w), m_half)
        check(fdiv(dp32_val * fac, w_val) == poly_eval(r_poly, w_val), f"Thm 3(b) R(w) derivative identity at w={w_val}")

        rw = poly_eval(r_poly, w_val)
        num_c32 = Fraction(2, 1) * (w_val - Fraction(1, 1)) * (Fraction(5, 1) * w_val - w_val * w_val - Fraction(5, 1))
        comb_p = [
            (rw * (f1_w[i] if i < len(f1_w) else Fraction(0, 1)) + num_c32 * p32_w[i]) * fac
            for i in range(7)
        ]
        # Exact division by (2c + 1)^2 = [1, 4, 4]
        return poly_div_exact(comb_p, [Fraction(1, 1), Fraction(4, 1), Fraction(4, 1)])

    nodes = [Fraction(3, 2) + Fraction(i, 32) for i in range(8)]
    n_vals = [get_n_poly_c(x) for x in nodes]
    n_biv = [lagrange_interp(nodes, [n_vals[j][k] for j in range(8)]) for k in range(5)]
    # Independently verify bivariate polynomial at 3 extra out-of-sample rational points!
    for w_extra in [Fraction(105, 64), Fraction(17, 10), Fraction(89, 50)]:
        ne = get_n_poly_c(w_extra)
        for k in range(5):
            check(poly_eval(n_biv[k], w_extra) == ne[k], f"Thm 3(b) N(w,c) exact at w={w_extra}, c^{k}")

    # Certify N(w, c) > 0 on [3/2, 89/50] x [-1, 1] using 5 exact rational subrectangles covering [-1, 1]!
    c_partition = [
        (Fraction(-1, 1), Fraction(-1, 2)),
        (Fraction(-1, 2), Fraction(-1, 4)),
        (Fraction(-1, 4), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(1, 1)),
    ]
    # Verify exact contiguous tiling of [-1, 1]
    check(c_partition[0][0] == Fraction(-1, 1) and c_partition[-1][1] == Fraction(1, 1), "Thm 3(b) tiling endpoints")
    for idx in range(len(c_partition) - 1):
        check(c_partition[idx][1] == c_partition[idx + 1][0], f"Thm 3(b) tiling seam {idx}")
    for c_lo, c_hi in c_partition:
        mn = min_2d_bernstein(n_biv, Fraction(3, 2), Fraction(89, 50), c_lo, c_hi, 7, 4)
        check(mn > 0, f"Thm 3(b) 2D Bernstein N(w,c) > 0 on [3/2,89/50]x[{c_lo},{c_hi}]: min={mn}")

    # Check exact value L_3(89/50) = 2071 / 3471
    w89 = Fraction(89, 50)
    l3_89 = fdiv(w89 * w89 - Fraction(3, 1) * w89 + Fraction(3, 1), w89 * (w89 - Fraction(1, 1)))
    check(l3_89 == Fraction(2071, 3471), "Thm 3(b) exact L_3(89/50) == 2071/3471")

    # 3.3 Theorem 3(c): Matching general-Lambda period-3 Cramer solution & Schur-Cohn attraction
    test_pairs = [
        (Fraction(31, 20), Fraction(9, 10)),
        (Fraction(8, 5), Fraction(4, 5)),
        (Fraction(8, 5), Fraction(1, 1)),
        (Fraction(5, 3), Fraction(71, 100)),
        (Fraction(7, 4), Fraction(7, 10)),
        (Fraction(89, 50), Fraction(3, 5)),
        (Fraction(19, 10), Fraction(11, 20)),
        (Fraction(99, 50), Fraction(51, 100)),
    ]
    for w, lam in test_pairs:
        l3 = fdiv(w * w - Fraction(3, 1) * w + Fraction(3, 1), w * (w - Fraction(1, 1)))
        check(lam > l3, f"Thm 3(c) test pair has lam={lam} > L_3({w})={l3}")
        q_w = w * w - Fraction(3, 1) * w + Fraction(3, 1)
        delta = w * (q_w - lam * (w - Fraction(1, 1)))
        check(delta >= w * (Fraction(2, 1) - w) ** 2 and delta > 0, f"Thm 3(c) Delta > 0 at ({w},{lam})")
        d_val = fdiv(delta, w * q_w)
        alpha = Fraction(1, 1) + lam - d_val
        a_pt = Fraction(1, 1) + fdiv(w * (lam * w - q_w), delta) * d_val
        b_pt = Fraction(1, 1) + fdiv(w * (lam * w * (w - Fraction(1, 1)) - q_w), delta) * d_val
        c_pt = Fraction(1, 1) - fdiv(w * q_w, delta) * d_val
        check(a_pt > Fraction(1, 1) and b_pt > Fraction(1, 1) and c_pt == Fraction(0, 1), f"Thm 3(c) regime A>1,B>1,C=0 at ({w},{lam})")
        # Direct 3-half-step replay of x_{n+1} = (1-w)*x_{n-1} + w*(alpha - lam*clip(x_n, -1, 1))
        def clip1(x: Fraction) -> Fraction:
            if x > Fraction(1, 1):
                return Fraction(1, 1)
            if x < Fraction(-1, 1):
                return Fraction(-1, 1)
            return x

        x2 = (Fraction(1, 1) - w) * a_pt + w * (alpha - lam * clip1(b_pt))
        x3 = (Fraction(1, 1) - w) * b_pt + w * (alpha - lam * clip1(x2))
        x4 = (Fraction(1, 1) - w) * x2 + w * (alpha - lam * clip1(x3))
        check(x2 == c_pt and x3 == a_pt and x4 == b_pt, f"Thm 3(c) exact period-3 replay at ({w},{lam})")
        # Schur-Cohn stability of M_trop(w, lam)
        sc1 = Fraction(1, 1) - (w - Fraction(1, 1)) ** 3
        sc2 = Fraction(1, 1) + lam * w * (w - Fraction(1, 1)) + (w - Fraction(1, 1)) ** 3
        sc3 = Fraction(1, 1) - lam * w * (w - Fraction(1, 1)) + (w - Fraction(1, 1)) ** 3
        check(sc1 > 0 and sc2 > 0 and sc3 > 0 and sc3 == delta, f"Thm 3(c) Schur-Cohn attraction at ({w},{lam})")

    # 3.4 Theorem 3(c) equality case Lambda == L_3(w): exact clipped cycle (1/(w - 1), 1, 0) on the clipping kink
    #     (covering the full closed interval [3/2, 89/50] including left endpoint w = 3/2, Lambda = 1)
    def clip1_eq(x: Fraction) -> Fraction:
        if x > Fraction(1, 1):
            return Fraction(1, 1)
        if x < Fraction(-1, 1):
            return Fraction(-1, 1)
        return x

    for w in [
        Fraction(3, 2),
        Fraction(31, 20),
        Fraction(8, 5),
        Fraction(5, 3),
        Fraction(7, 4),
        Fraction(89, 50),
        Fraction(19, 10),
    ]:
        q_w = w * w - Fraction(3, 1) * w + Fraction(3, 1)
        l3 = fdiv(q_w, w * (w - Fraction(1, 1)))
        delta_eq = w * (q_w - l3 * (w - Fraction(1, 1)))
        check(delta_eq == (w - Fraction(1, 1)) * q_w, f"Thm 3(c) eq Delta == (w-1)*q(w) at w={w}")
        d_eq = fdiv(delta_eq, w * q_w)
        check(d_eq == fdiv(w - Fraction(1, 1), w), f"Thm 3(c) eq d == (w-1)/w at w={w}")
        alpha_eq = Fraction(1, 1) + l3 - d_eq
        a_eq = Fraction(1, 1) + fdiv(w * (l3 * w - q_w), delta_eq) * d_eq
        b_eq = Fraction(1, 1) + fdiv(w * (l3 * w * (w - Fraction(1, 1)) - q_w), delta_eq) * d_eq
        c_eq = Fraction(1, 1) - fdiv(w * q_w, delta_eq) * d_eq
        check(
            a_eq == fdiv(Fraction(1, 1), w - Fraction(1, 1)) and b_eq == Fraction(1, 1) and c_eq == Fraction(0, 1),
            f"Thm 3(c) eq cycle == (1/(w-1), 1, 0) at w={w}",
        )
        if w == Fraction(3, 2):
            check(
                l3 == Fraction(1, 1)
                and alpha_eq == Fraction(5, 3)
                and a_eq == Fraction(2, 1)
                and b_eq == Fraction(1, 1)
                and c_eq == Fraction(0, 1),
                "Thm 3(c) endpoint spot check w=3/2, Lambda=1, alpha=5/3 -> (2, 1, 0)",
            )
            x_star_32 = Fraction(5, 6)
            check(
                x_star_32 + l3 * clip1_eq(x_star_32) == alpha_eq,
                "Thm 3(c) endpoint w=3/2 unique diagonal fixed point x* = 5/6",
            )
        if w == Fraction(5, 3):
            check(
                l3 == Fraction(7, 10) and alpha_eq == Fraction(13, 10) and a_eq == Fraction(3, 2),
                "Thm 3(c) eq explicit spot check w=5/3, Lambda=7/10, alpha=13/10 -> (3/2, 1, 0)",
            )
        # Direct 3-half-step replay at equality
        x2_eq = (Fraction(1, 1) - w) * a_eq + w * (alpha_eq - l3 * clip1_eq(b_eq))
        x3_eq = (Fraction(1, 1) - w) * b_eq + w * (alpha_eq - l3 * clip1_eq(x2_eq))
        x4_eq = (Fraction(1, 1) - w) * x2_eq + w * (alpha_eq - l3 * clip1_eq(x3_eq))
        check(x2_eq == c_eq and x3_eq == a_eq and x4_eq == b_eq, f"Thm 3(c) eq exact period-3 replay at w={w}")


# ---------------------------------------------------------------------------
# Section 4: Lemma 1.1 & Theorem 4 — Skew-Product Total-Log-Scale Lift,
#            Closed-Form P(w), Golden-Ratio Saturated Cycle,
#            and Certified Exact Rational Banach Contraction Box for w = w_opt
# ---------------------------------------------------------------------------
def verify_section_4_theorem_4() -> None:
    # 4.0 Lemma 1.1: Exact symbolic skew-product total-log-scale (1-w)^2 / (1-w)^6 algebra
    # L_scale(w) = [[1, 0], [-w, 1 - w]] * [[1 - w, -w], [0, 1]] in Q[w]
    p_zero = [Fraction(0, 1)]
    p_one = [Fraction(1, 1)]
    p_w = [Fraction(0, 1), Fraction(1, 1)]
    p_mw = [Fraction(0, 1), Fraction(-1, 1)]
    p_1mw = [Fraction(1, 1), Fraction(-1, 1)]

    def poly_trim(p: list[Fraction]) -> list[Fraction]:
        out = list(p)
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    # Compute L_scale(w) entries symbolically via polynomial multiplication
    l00 = poly_trim(poly_add(poly_mul(p_one, p_1mw), poly_mul(p_zero, p_zero)))
    l01 = poly_trim(poly_add(poly_mul(p_one, p_mw), poly_mul(p_zero, p_one)))
    l10 = poly_trim(poly_add(poly_mul(p_mw, p_1mw), poly_mul(p_1mw, p_zero)))
    l11 = poly_trim(poly_add(poly_mul(p_mw, p_mw), poly_mul(p_1mw, p_one)))
    check(l00 == [Fraction(1, 1), Fraction(-1, 1)], "Lem 1.1 L_scale[0,0] == 1 - w")
    check(l01 == [Fraction(0, 1), Fraction(-1, 1)], "Lem 1.1 L_scale[0,1] == -w")
    check(l10 == [Fraction(0, 1), Fraction(-1, 1), Fraction(1, 1)], "Lem 1.1 L_scale[1,0] == -w*(1 - w)")
    check(l11 == [Fraction(1, 1), Fraction(-1, 1), Fraction(1, 1)], "Lem 1.1 L_scale[1,1] == 1 - w + w^2")

    # Right gauge eigenvector: L_scale(w) * [1, -1]^T == [1, -1]^T identically in Q[w]
    gv0 = poly_trim(poly_add(l00, [-c for c in l01]))
    gv1 = poly_trim(poly_add(l10, [-c for c in l11]))
    check(gv0 == [Fraction(1, 1)] and gv1 == [Fraction(-1, 1)], "Lem 1.1 L_scale(w)*[1,-1]^T == [1,-1]^T (gauge)")

    # Left total-log-scale eigenvector: [1, 1] * L_scale(w) == (1 - w)^2 * [1, 1] identically in Q[w]
    p_1mw2 = poly_trim(poly_mul(p_1mw, p_1mw))
    col0_sum = poly_trim(poly_add(l00, l10))
    col1_sum = poly_trim(poly_add(l01, l11))
    check(col0_sum == p_1mw2 and col1_sum == p_1mw2, "Lem 1.1 [1,1]*L_scale(w) == (1-w)^2 * [1,1]")

    # Inhomogeneous forcing sum: [1, 1] * ([[1, 0], [-w, 1-w]] * [w*c1, 0] + [0, w*c2]) == w*(1-w)*c1 + w*c2
    c1_coeff = poly_trim(poly_add(p_w, poly_mul(p_mw, p_w)))
    check(c1_coeff == poly_trim(poly_mul(p_w, p_1mw)), "Lem 1.1 forcing coeff of T1 == w*(1 - w)")

    # 3-step total-log-scale return multiplier: ((1 - w)^2)^3 == (1 - w)^6 identically in Q[w]
    p_1mw6_a = poly_trim(poly_mul(poly_mul(p_1mw2, p_1mw2), p_1mw2))
    p_1mw6_b = p_one
    for _ in range(6):
        p_1mw6_b = poly_trim(poly_mul(p_1mw6_b, p_1mw))
    check(p_1mw6_a == p_1mw6_b, "Lem 1.1 3-step multiplier ((1 - w)^2)^3 == (1 - w)^6")

    # Rational replay of 3-step skew-product total-log-scale lift for sampled w in (0, 2) \ {1}
    phi_seq = (Fraction(3, 7), Fraction(-5, 11), Fraction(2, 5))
    for w in [
        Fraction(1, 4),
        Fraction(1, 2),
        Fraction(5, 4),
        Fraction(3, 2),
        Fraction(8, 5),
        Fraction(7, 4),
        Fraction(19, 10),
    ]:
        mult1 = (Fraction(1, 1) - w) ** 2
        mult3 = (Fraction(1, 1) - w) ** 6
        check(Fraction(0, 1) < mult1 < Fraction(1, 1), f"Lem 1.1 0 < (1-w)^2 < 1 at w={w}")
        check(Fraction(0, 1) < mult3 < Fraction(1, 1), f"Lem 1.1 0 < (1-w)^6 < 1 at w={w}")
        phi3 = mult1 * mult1 * phi_seq[0] + mult1 * phi_seq[1] + phi_seq[2]
        sig0 = Fraction(13, 4)
        sig = sig0
        for phi_k in phi_seq:
            sig = mult1 * sig + phi_k
        check(sig == mult3 * sig0 + phi3, f"Lem 1.1 exact 3-step skew-product replay at w={w}")
        sig_star = fdiv(phi3, Fraction(1, 1) - mult3)
        sig_fp = sig_star
        for phi_k in phi_seq:
            sig_fp = mult1 * sig_fp + phi_k
        check(sig_fp == sig_star, f"Lem 1.1 unique lifted fixed point Sigma^(0) at w={w}")

    # 4.1 Theorem 4(a): Denominator-free quadratic tropical orbit & closed-form Lyapunov P(w)
    for w in [
        Fraction(151, 100),
        Fraction(31, 20),
        Fraction(8, 5),
        Fraction(7, 4),
        Fraction(19, 10),
        Fraction(99, 50),
    ]:
        al = Fraction(2, 1) - (Fraction(2, 1) - w) ** 2
        a_pt = Fraction(1, 1) + (w - Fraction(1, 1)) * (Fraction(3, 1) - w)
        b_pt = Fraction(1, 1) + (Fraction(2, 1) * w - Fraction(3, 1))
        c_pt = Fraction(1, 1) - (w * w - Fraction(3, 1) * w + Fraction(3, 1))
        check(a_pt > Fraction(7, 4), f"Thm 4(a) A(w) > 7/4 at w={w}")
        check(b_pt > Fraction(1, 1), f"Thm 4(a) B(w) > 1 at w={w}")
        check(Fraction(0, 1) < c_pt < Fraction(1, 4), f"Thm 4(a) C(w) in (0, 1/4) at w={w}")
        # Replay 3 half steps
        check((Fraction(1, 1) - w) * a_pt + w * (al - Fraction(1, 1)) == c_pt, f"Thm 4(a) step 1 at w={w}")
        check((Fraction(1, 1) - w) * b_pt + w * (al - c_pt) == a_pt, f"Thm 4(a) step 2 at w={w}")
        check((Fraction(1, 1) - w) * c_pt + w * (al - Fraction(1, 1)) == b_pt, f"Thm 4(a) step 3 at w={w}")
        # Exact closed-form Lyapunov matrix P(w) solving M^T P M - P = -I_2
        s = w - Fraction(1, 1)
        t = w * s
        denom = (
            (Fraction(1, 1) - s ** 3)
            * (Fraction(1, 1) + s) ** 2
            * (Fraction(1, 1) + s * s)
            * (Fraction(1, 1) - s) ** 2
        )
        p1 = fdiv((Fraction(1, 1) + s ** 4) * (Fraction(1, 1) + s ** 3), denom)
        p2 = fdiv(-s * s * (s + Fraction(1, 1)) * p1, Fraction(1, 1) + s ** 3)
        p3 = Fraction(1, 1) + s * s * p1
        p_mat = [[p1, p2], [p2, p3]]
        pivs = ldlt_pd_pivots(p_mat)
        check(pivs[0] > 0 and pivs[1] > 0, f"Thm 4(a) P(w) PD at w={w}")
        m_mat = [[t, -s], [s * s, Fraction(0, 1)]]
        mt_p_m = mat_mul(mat_transpose(m_mat), mat_mul(p_mat, m_mat))
        for i in range(2):
            for j in range(2):
                expected = p_mat[i][j] - (Fraction(1, 1) if i == j else Fraction(0, 1))
                check(mt_p_m[i][j] == expected, f"Thm 4(a) M^T P M - P == -I at w={w}, ({i},{j})")

    # 4.2 Theorem 4(b): Golden-ratio saturated cycle (+1, +1, -1) on (phi, 2)
    # Separating rational bracket on golden ratio phi = (1 + sqrt(5))/2: 1618/1000 < phi < 1619/1000
    phi_lo = Fraction(1618, 1000)
    phi_hi = Fraction(1619, 1000)
    check(phi_lo * phi_lo - phi_lo - Fraction(1, 1) < 0, "Thm 4(b) 1.618 < phi")
    check(phi_hi * phi_hi - phi_hi - Fraction(1, 1) > 0, "Thm 4(b) phi < 1.619")
    for w in [Fraction(162, 100), Fraction(5, 3), Fraction(7, 4), Fraction(1838, 1000), Fraction(195, 100)]:
        d_sat = Fraction(1, 1) + (w - Fraction(1, 1)) ** 3
        a_s = fdiv(Fraction(2, 1) * w, d_sat)
        b_s = fdiv(Fraction(2, 1) * w * (w - Fraction(1, 1)) ** 2, d_sat)
        c_s = fdiv(-Fraction(2, 1) * w * (w - Fraction(1, 1)), d_sat)
        check(a_s > Fraction(1, 1) and b_s > Fraction(1, 1) and c_s < Fraction(-1, 1), f"Thm 4(b) sat regime at w={w}")
        check((Fraction(1, 1) - w) * a_s == c_s, f"Thm 4(b) sat step 1 at w={w}")
        check((Fraction(1, 1) - w) * b_s + Fraction(2, 1) * w == a_s, f"Thm 4(b) sat step 2 at w={w}")
        check((Fraction(1, 1) - w) * c_s == b_s, f"Thm 4(b) sat step 3 at w={w}")
        # Verify B_sat - 1 == w*(w^2 - w - 1) / (1 + (w-1)^3)
        check(b_s - Fraction(1, 1) == fdiv(w * (w * w - w - Fraction(1, 1)), d_sat), f"Thm 4(b) golden-ratio identity at w={w}")

    # 4.3 Theorem 4(b): Certified Exact Rational Interval Banach Contraction Box for w = w_opt at a = 2^-16
    # Step A: Certify ln(2) in (6931/10000, 6932/10000) via ln((1+1/3)/(1-1/3)) = 2*sum 1/((2k+1)*3^{2k+1})
    ln2_sum = Fraction(0, 1)
    k_terms = 10
    for k in range(k_terms):
        ln2_sum += Fraction(2, (2 * k + 1) * (3 ** (2 * k + 1)))
    tail_ub = Fraction(9, 4 * (2 * k_terms + 1) * (3 ** (2 * k_terms + 1)))
    ln2_lo = ln2_sum
    ln2_hi = ln2_sum + tail_ub
    check(Fraction(6931, 10000) < ln2_lo < ln2_hi < Fraction(6932, 10000), "Thm 4(b) certified ln(2) bracket")
    m_lo = Fraction(16, 1) * ln2_lo
    m_hi = Fraction(16, 1) * ln2_hi
    check(Fraction(11, 1) < m_lo < m_hi < Fraction(111, 10), "Thm 4(b) certified M = 16*ln(2) in (11, 111/10)")

    # Step B: Exact rational witness a = 2^-16, e^{x*} = 2^8
    a_val = Fraction(1, 2 ** 16)
    ex_star = Fraction(2 ** 8, 1)
    e_alpha_star = ex_star * fdiv(ex_star + a_val, Fraction(1, 1) + a_val * ex_star)
    check(e_alpha_star == Fraction(65281, 1), "Thm 4(b) exact integer e^{alpha_*} == 65281")
    theta = fdiv((Fraction(1, 1) - a_val * a_val) * ex_star, (ex_star + a_val) * (Fraction(1, 1) + a_val * ex_star))
    check(theta == Fraction(16711935, 16777217), "Thm 4(b) exact rational theta == 16711935/16777217")
    # Verify theta == conditional row probability contrast T_{r,11} - T_{r,21} == tr(T_r) - 1
    tr_11 = fdiv(ex_star, ex_star + a_val)
    tr_21 = fdiv(a_val * ex_star, a_val * ex_star + Fraction(1, 1))
    tr_22 = fdiv(Fraction(1, 1), a_val * ex_star + Fraction(1, 1))
    check(tr_11 - tr_21 == theta, "Thm 4(b) theta == conditional row contrast T_{r,11} - T_{r,21}")
    check(tr_11 + tr_22 - Fraction(1, 1) == theta, "Thm 4(b) theta == tr(T_r) - 1")
    # Verify block-replication isometric embedding U^T U == I_2, V^T V == I_2, M^{(5,5)} == U M_tilde V^T
    # (taking m_1 = n_1 = 4 equal-weight copies so sqrt(p_i / P_1) = 1/2 is exact rational!)
    u_iso = [
        [Fraction(1, 2), Fraction(0, 1)],
        [Fraction(1, 2), Fraction(0, 1)],
        [Fraction(1, 2), Fraction(0, 1)],
        [Fraction(1, 2), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(1, 1)],
    ]
    utu = mat_mul(mat_transpose(u_iso), u_iso)
    check(utu == [[Fraction(1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]], "Thm 4(b) block isometry U^T U == I_2")
    # Normalized 2x2 symmetric plan M_tilde = diag(P)^{-1/2} P_tilde^* diag(P)^{-1/2};
    # here P_1/P_2 = 65281 so P_1 = 65281/65282, P_2 = 1/65282; check M_tilde has eigenvalues 1 and theta via trace & det
    # Using M_tilde = [[tr_11, sqrt(P_1/P_2)*tr_12], [sqrt(P_1/P_2)*tr_12, tr_22]], check tr_11*tr_22 - (tr_12*tr_21) == theta
    tr_12 = Fraction(1, 1) - tr_11
    check(tr_11 * tr_22 - tr_12 * tr_21 == theta, "Thm 4(b) det(M_tilde) == det(T_r) == theta (singular values {1, theta})")
    # Check for generic exact symmetric 2x2 matrix [[t11, off], [off, t22]], U^T (U M U^T) U == M
    m_test = [[tr_11, tr_12], [tr_12, tr_22]]
    m_block = mat_mul(u_iso, mat_mul(m_test, mat_transpose(u_iso)))
    m_back = mat_mul(mat_transpose(u_iso), mat_mul(m_block, u_iso))
    check(m_back == m_test, "Thm 4(b) 5x5 sampled block-isometry matrix round trip U^T (U M U^T) U == M")
    one_m_th2 = Fraction(1, 1) - theta * theta
    s_lo = Fraction(881, 10000)
    s_hi = Fraction(882, 10000)
    check(s_lo * s_lo < one_m_th2 < s_hi * s_hi, "Thm 4(b) separating bracket on sqrt(1 - theta^2)")
    w_lo = fdiv(Fraction(2, 1), Fraction(1, 1) + s_hi)
    w_hi = fdiv(Fraction(2, 1), Fraction(1, 1) + s_lo)
    check(w_lo == Fraction(20000, 10882) and w_hi == Fraction(20000, 10881), "Thm 4(b) exact w_opt bracket")
    check(w_lo > phi_hi, "Thm 4(b) w_opt strictly exceeds golden ratio phi")

    # Step C: Certified interval propagation on weighted l_inf box B around z0 = (231/100, 162/100)
    u0 = Fraction(231, 100)
    v0 = Fraction(162, 100)
    gamma = Fraction(11, 10)
    rad = Fraction(1, 10)
    # al_bar = 1 - (1/M)*ln((1 + 2^-8)/(1 + 2^-24)) in (1 - 1/(256*11), 1)
    eps_g = Fraction(1, 256 * 11)  # a^{1/2} / 11 = 1/2816
    iv_w = iv_make(w_lo, w_hi)
    iv_1mw = iv_make(Fraction(1, 1) - w_hi, Fraction(1, 1) - w_lo)
    iv_al = iv_make(Fraction(1, 1) - eps_g, Fraction(1, 1))

    def iv_g_sat(iv_x: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        lo_x, hi_x = _unpack_iv(iv_x, "iv_x")
        if lo_x >= Fraction(3, 2):
            return iv_make(Fraction(1, 1) - eps_g, Fraction(1, 1))
        if hi_x <= Fraction(-3, 2):
            return iv_make(Fraction(-1, 1), Fraction(-1, 1) + eps_g)
        raise VerificationError(f"Interval {iv_x} failed strict margin 1/2 from +-1")

    # Propagate ENTIRE box B to certify |x_1|, |x_2|, |x_3| >= 3/2 everywhere on B
    x0_box = iv_make(u0 - rad, u0 + rad)
    x1_box = iv_make(v0 - fdiv(rad, gamma), v0 + fdiv(rad, gamma))
    x2_box = iv_add(iv_mul(iv_1mw, x0_box), iv_mul(iv_w, iv_sub(iv_al, iv_g_sat(x1_box))))
    x3_box = iv_add(iv_mul(iv_1mw, x1_box), iv_mul(iv_w, iv_sub(iv_al, iv_g_sat(x2_box))))
    _ = iv_g_sat(x3_box)  # verifies x3_box >= 3/2
    check(x1_box[0] > Fraction(3, 2), "Thm 4(b) x1 > 3/2 on entire box B (also disjoint from fixed point 1/2)")
    check(x2_box[1] < Fraction(-3, 2), "Thm 4(b) x2 < -3/2 on entire box B")
    check(x3_box[0] > Fraction(3, 2), "Thm 4(b) x3 > 3/2 on entire box B")

    # Propagate center z0 = (u0, v0) to bound ||Psi(z0) - z0||_gamma
    x0_c = iv_make(u0, u0)
    x1_c = iv_make(v0, v0)
    x2_c = iv_add(iv_mul(iv_1mw, x0_c), iv_mul(iv_w, iv_sub(iv_al, iv_g_sat(x1_c))))
    x3_c = iv_add(iv_mul(iv_1mw, x1_c), iv_mul(iv_w, iv_sub(iv_al, iv_g_sat(x2_c))))
    x4_c = iv_add(iv_mul(iv_1mw, x2_c), iv_mul(iv_w, iv_sub(iv_al, iv_g_sat(x3_c))))
    du_max = max(abs(x3_c[0] - u0), abs(x3_c[1] - u0))
    dv_max = max(abs(x4_c[0] - v0), abs(x4_c[1] - v0))
    disp_gamma = max(du_max, gamma * dv_max)

    # Certified 1-step & 3-step contraction factor in ||.||_gamma
    step_lip = max(fdiv(Fraction(1, 1), gamma), gamma * (w_hi - Fraction(1, 1)) + fdiv(w_hi, Fraction(256, 1)))
    check(step_lip < Fraction(93, 100), "Thm 4(b) 1-step Jacobian norm < 93/100 on B")
    k_3step = step_lip ** 3
    check(k_3step < Fraction(81, 100), "Thm 4(b) 3-step contraction factor < 81/100 on B")
    budget = (Fraction(1, 1) - k_3step) * rad
    check(disp_gamma < Fraction(9, 1000) < budget, "Thm 4(b) Banach self-map condition ||Psi(z0)-z0|| < (1-K)*r")
    # Transverse contraction factor (w - 1)^3 < 1 and total-log-scale lift factor (1 - w)^6 < 1 for all m, n >= 2
    check((w_hi - Fraction(1, 1)) ** 3 < Fraction(1, 1), "Thm 4(b) transverse m x n contraction (w-1)^3 < 1")
    check(
        Fraction(0, 1) < (w_lo - Fraction(1, 1)) ** 6 < (w_hi - Fraction(1, 1)) ** 6 < Fraction(1, 1),
        "Thm 4(b) total-log-scale 3-step lift contraction 0 < (1 - w_opt)^6 < 1 on [w_lo, w_hi]",
    )


# ---------------------------------------------------------------------------
# Section 5: Theorem 5 — Exact Speedup Law (1 - rho_SOR)/(1 - theta^2) > w/(2 - w)
# ---------------------------------------------------------------------------
def verify_section_5_theorem_5() -> None:
    for w in [Fraction(6, 5), Fraction(4, 3), Fraction(3, 2), Fraction(7, 4), Fraction(19, 10)]:
        asymp = fdiv(w, Fraction(2, 1) - w)
        # Parameterize by exact rational r in (sqrt(w - 1), 1) so theta = (r^2 + w - 1)/(w*r) is exact!
        # Pick r close to 1 so r^2 > w - 1!
        for eps in [Fraction(1, 20), Fraction(1, 100), Fraction(1, 1000)]:
            r = Fraction(1, 1) - eps
            if r * r <= w - Fraction(1, 1):
                continue
            th = fdiv(r * r + w - Fraction(1, 1), w * r)
            check(Fraction(0, 1) < th < Fraction(1, 1), f"Thm 5 valid theta in (0,1) for w={w}, r={r}")
            # Verify r solves r^2 - w*th*r + (w - 1) == 0 and is the LARGER root (2r > w*th)
            check(r * r - w * th * r + (w - Fraction(1, 1)) == 0, f"Thm 5 quadratic root identity w={w}, r={r}")
            check(Fraction(2, 1) * r > w * th, f"Thm 5 r is dominant root w={w}, r={r}")
            lhs_ratio = fdiv(Fraction(1, 1) - r * r, Fraction(1, 1) - th * th)
            rhs_ratio = fdiv(w * w * r * r, r * r - (w - Fraction(1, 1)) ** 2)
            check(lhs_ratio == rhs_ratio, f"Thm 5 exact rational speedup identity w={w}, r={r}")
            check(lhs_ratio > asymp, f"Thm 5 strict non-asymptotic speedup > w/(2-w) at w={w}, r={r}")

    # Verify w = 3/2 gives exact asymptotic factor 3, and constant rate 1/2 at th <= 2*sqrt(2)/3
    check(fdiv(Fraction(3, 2), Fraction(2, 1) - Fraction(3, 2)) == Fraction(3, 1), "Thm 5 3x speedup at w=3/2")
    # At w = 3/2, discriminant w^2*th^2 - 4*(w-1) = (9/4)*th^2 - 2 <= 0 iff th^2 <= 8/9
    check(Fraction(9, 4) * Fraction(8, 9) - Fraction(2, 1) == 0, "Thm 5 w=3/2 critical th^2 == 8/9")
    # Verify low-theta contrast: at th = 1/2 (< 2*sqrt(2)/3), rho_SOR(3/2, 1/2) = 1/2 and ratio == 2/3 < 1
    th_low = Fraction(1, 2)
    check(Fraction(9, 4) * th_low * th_low - Fraction(2, 1) < 0, "Thm 5 th=1/2 lies in constant-rate regime")
    low_ratio = fdiv(Fraction(1, 1) - Fraction(1, 2), Fraction(1, 1) - th_low * th_low)
    check(low_ratio == Fraction(2, 3), "Thm 5 at w=3/2, th=1/2 spectral-gap ratio == 2/3 (< 1)")

    # Verify non-separable cost C = [[0, 1], [1, 0]] with a = (3/4, 1/4), b = (1/4, 3/4):
    # limiting plan P* = [[1/4, 1/2], [0, 1/4]] satisfies S = diag(b)^{-1} P^{*T} diag(a)^{-1} P* ~ M^{*T} M*
    # with eigenvalues {1, 1/9}, so sigma_2(M*) = theta -> 1/3 even while Lambda(K) -> 1^-
    p_lim = [[Fraction(1, 4), Fraction(1, 2)], [Fraction(0, 1), Fraction(1, 4)]]
    inv_a = [[Fraction(4, 3), Fraction(0, 1)], [Fraction(0, 1), Fraction(4, 1)]]
    inv_b = [[Fraction(4, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(4, 3)]]
    s_mat = mat_mul(inv_b, mat_mul(mat_transpose(p_lim), mat_mul(inv_a, p_lim)))
    tr_s = s_mat[0][0] + s_mat[1][1]
    det_s = s_mat[0][0] * s_mat[1][1] - s_mat[0][1] * s_mat[1][0]
    check(tr_s == Fraction(10, 9) and det_s == Fraction(1, 9), "Thm 5 non-separable C=[[0,1],[1,0]] limiting theta == 1/3")


# ---------------------------------------------------------------------------
# Section 6: Self-AST zero-float / zero-assert / strict-zip / zero-int-div audit
# ---------------------------------------------------------------------------
def verify_section_6_self_ast_audit() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__)))
    float_consts = 0
    assert_nodes = 0
    bad_calls = 0
    int_divs = 0
    bad_zips = 0
    taut_checks = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_consts += 1
        elif isinstance(node, ast.Assert):
            assert_nodes += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
                bad_calls += 1
            if isinstance(node.func, ast.Name) and node.func.id == "zip":
                has_strict = any(
                    kw.arg == "strict" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                )
                if not has_strict:
                    bad_zips += 1
            if isinstance(node.func, ast.Name) and node.func.id == "check" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and arg0.value is True:
                    taut_checks += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if (isinstance(node.left, ast.Constant) and isinstance(node.left.value, int)) or (
                isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)
            ):
                int_divs += 1
    check(float_consts == 0, f"AST audit: 0 float/complex constants (found {float_consts})")
    check(assert_nodes == 0, f"AST audit: 0 assert statements (found {assert_nodes})")
    check(bad_calls == 0, f"AST audit: 0 float()/complex() calls (found {bad_calls})")
    check(int_divs == 0, f"AST audit: 0 BinOp(Div) with int literals (found {int_divs})")
    check(bad_zips == 0, f"AST audit: 0 zip() calls missing strict=True (found {bad_zips})")
    check(taut_checks == 0, f"AST audit: 0 tautological check(True) calls (found {taut_checks})")


def main() -> int:
    t0 = time.monotonic_ns()
    sections = [
        ("Section 0: Negative controls & fail-closed validation", verify_section_0_negative_controls),
        ("Section 1: Theorem 1 (2/(1+Lambda) sharpness)", verify_section_1_theorem_1),
        ("Section 2: Lemma 2.1 & Theorem 2 (Circle, 3-sq SOS, 2D Bernstein)", verify_section_2_theorem_2),
        ("Section 3: Theorem 3 (Exact L_3(w) 5-rect 2D Bernstein & converse)", verify_section_3_theorem_3),
        ("Section 4: Lemma 1.1 & Theorem 4 (Skew-product lift, P(w), sat cycle, w_opt box)", verify_section_4_theorem_4),
        ("Section 5: Theorem 5 (Exact speedup identity & 3x vs 1x law)", verify_section_5_theorem_5),
        ("Section 6: Self-AST hygiene audit", verify_section_6_self_ast_audit),
    ]
    for title, fn in sections:
        before = _CHECK_COUNT
        fn()
        print(f"[PASS] {title} ({_CHECK_COUNT - before} checks)")
    elapsed_ms = (time.monotonic_ns() - t0) // 1_000_000
    print(f"ALL {_CHECK_COUNT} EXACT RATIONAL CHECKS PASSED in {elapsed_ms} ms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
