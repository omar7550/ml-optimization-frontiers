"""Pure-stdlib exact rational and interval verifier for:
Resolution of the Gan-Kim Weak Log-Majorization Conjecture and Sharp
Power-Scaling Laws for the Bures-Wasserstein Matrix Mean.

Covers:
  Section 0: Fail-closed helper and validator negative controls
  Section 1: Theorem 1 (Lemma 1.1 exact 2x2 identities, zero-sqrt W_1 witness,
             small-integer 3-4-5 witnesses, universal (t, p, q) & lifted (m, k) sweeps)
  Section 2: Theorem 2 (commuting collapse commutator identity, indefiniteness of
             G_2 - G^2, t=1/2 positive check, scalar counterexamples to Prop. 5.2
             Step 2 & Lemma 5.1(i))
  Section 3: Theorem 3 (exact O(p^2) multivariable Lie-Trotter formal power series
             on non-commuting 3x3 matrices and local-vs-global variance positivity)
  Section 4: Theorem 4 & Corollary 4.1 (finite 2x2 q=2 checks: step-by-step
             Holder/ALT/Jensen/variational checks, independent LHS-vs-RHS equality
             check, commuting-distinct strict check, 2x2 spectral bound)
  Section 5: Theorem 5 & Lemma 5.1 (non-nested 2x2 eigenvalues, exact asymptotic
             identities, separating-interval certification of trace r=1 and
             Frobenius r=2 failure witnesses and lifted m=3,4,5 witnesses)
  Section 6: Self-AST hygiene audit (zero float/complex, zero assert, zero '/'
             or truediv, strict zip)
"""

from __future__ import annotations

import ast
from decimal import Decimal
from fractions import Fraction
from math import gcd, isqrt
from pathlib import Path
import sys
from typing import Sequence

ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
FOUR = Fraction(4, 1)


def check(condition: bool, message: str) -> None:
    if not isinstance(condition, bool):
        raise TypeError(f"check() requires bool condition, got {type(condition).__name__}")
    if not condition:
        raise RuntimeError(f"Verification failed: {message}")


def expect_error(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except (TypeError, ValueError, ZeroDivisionError, RuntimeError):
        return
    raise RuntimeError(f"Expected error from {fn.__name__}({args!r}, {kwargs!r}), but it succeeded")


# ---------------------------------------------------------------------------
# Fail-closed scalar, integer, and interval primitives
# ---------------------------------------------------------------------------


def to_frac(x: object) -> Fraction:
    if isinstance(x, bool):
        raise TypeError("bool is not a valid rational number")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"expected int or Fraction, got {type(x).__name__}")


def to_pos_int(x: object) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"expected positive int, got {type(x).__name__}")
    if x <= 0:
        raise ValueError(f"expected positive int, got {x}")
    return x


def to_nonneg_int(x: object) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"expected non-negative int, got {type(x).__name__}")
    if x < 0:
        raise ValueError(f"expected non-negative int, got {x}")
    return x


def frac_div(a: object, b: object) -> Fraction:
    fa = to_frac(a)
    fb = to_frac(b)
    if fb == ZERO:
        raise ZeroDivisionError("rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def validate_weight_t(t: object) -> Fraction:
    ft = to_frac(t)
    if not (ZERO < ft < ONE):
        raise ValueError(f"weight t must lie strictly in (0, 1), got {ft}")
    return ft


def validate_weights(weights: Sequence[object]) -> tuple[Fraction, ...]:
    if not isinstance(weights, (list, tuple)) or len(weights) == 0:
        raise ValueError("weights must be a non-empty sequence")
    out: list[Fraction] = []
    total = ZERO
    for w in weights:
        fw = to_frac(w)
        if fw <= ZERO:
            raise ValueError(f"every weight must be strictly positive, got {fw}")
        out.append(fw)
        total += fw
    if total != ONE:
        raise ValueError(f"weights must sum to 1, got {total}")
    return tuple(out)


def int_nth_root_floor(val: object, n: object) -> int:
    v = to_nonneg_int(val)
    k = to_pos_int(n)
    if k == 1 or v <= 1:
        return v
    if k == 2:
        r = isqrt(v)
        check(r * r <= v < (r + 1) * (r + 1), "isqrt postcondition")
        return r
    lo = 1
    bit_bound = (v.bit_length() + k - 1) // k
    hi = 1 << bit_bound
    while (hi ** k) <= v:
        hi <<= 1
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if (mid ** k) <= v:
            lo = mid
        else:
            hi = mid
    check((lo ** k) <= v < ((lo + 1) ** k), "int_nth_root_floor postcondition")
    return lo


def int_nth_root_ceil(val: object, n: object) -> int:
    v = to_nonneg_int(val)
    k = to_pos_int(n)
    r = int_nth_root_floor(v, k)
    if (r ** k) == v:
        return r
    return r + 1


class Interval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo: object, hi: object) -> None:
        flo = to_frac(lo)
        fhi = to_frac(hi)
        if flo > fhi:
            raise ValueError(f"invalid interval: lo={flo} > hi={fhi}")
        self.lo = flo
        self.hi = fhi

    def __repr__(self) -> str:
        return f"Interval({self.lo}, {self.hi})"


def iv_const(x: object) -> Interval:
    fx = to_frac(x)
    return Interval(fx, fx)


def _check_iv(iv: object) -> Interval:
    if not isinstance(iv, Interval):
        raise TypeError(f"expected Interval, got {type(iv).__name__}")
    if iv.lo > iv.hi:
        raise ValueError(f"corrupt interval: {iv}")
    return iv


def iv_add(a: Interval, b: Interval) -> Interval:
    ia = _check_iv(a)
    ib = _check_iv(b)
    return Interval(ia.lo + ib.lo, ia.hi + ib.hi)


def iv_sub(a: Interval, b: Interval) -> Interval:
    ia = _check_iv(a)
    ib = _check_iv(b)
    return Interval(ia.lo - ib.hi, ia.hi - ib.lo)


def iv_mul(a: Interval, b: Interval) -> Interval:
    ia = _check_iv(a)
    ib = _check_iv(b)
    prods = (
        ia.lo * ib.lo,
        ia.lo * ib.hi,
        ia.hi * ib.lo,
        ia.hi * ib.hi,
    )
    return Interval(min(prods), max(prods))


def iv_div(a: Interval, b: Interval) -> Interval:
    ia = _check_iv(a)
    ib = _check_iv(b)
    if ib.lo <= ZERO <= ib.hi:
        raise ZeroDivisionError(f"interval divisor contains zero: {ib}")
    inv_b = Interval(frac_div(ONE, ib.hi), frac_div(ONE, ib.lo))
    return iv_mul(ia, inv_b)


def iv_pow_int(a: Interval, k: object) -> Interval:
    ia = _check_iv(a)
    n = to_pos_int(k)
    if ia.lo >= ZERO:
        return Interval(ia.lo ** n, ia.hi ** n)
    if ia.hi <= ZERO:
        if n % 2 == 0:
            return Interval(ia.hi ** n, ia.lo ** n)
        return Interval(ia.lo ** n, ia.hi ** n)
    if n % 2 == 0:
        return Interval(ZERO, max(ia.lo ** n, ia.hi ** n))
    return Interval(ia.lo ** n, ia.hi ** n)


def iv_nth_root(a: Interval, n: object, prec_bits: object = 80) -> Interval:
    ia = _check_iv(a)
    k = to_pos_int(n)
    bits = to_pos_int(prec_bits)
    if ia.lo <= ZERO:
        raise ValueError(f"iv_nth_root requires strictly positive interval, got {ia}")
    if k == 1:
        return Interval(ia.lo, ia.hi)
    scale = 1 << bits
    scale_k = scale ** k
    lo_scaled = (ia.lo.numerator * scale_k) // ia.lo.denominator
    m_lo = int_nth_root_floor(lo_scaled, k)
    hi_q, hi_r = divmod(ia.hi.numerator * scale_k, ia.hi.denominator)
    hi_scaled = hi_q + (1 if hi_r > 0 else 0)
    m_hi = int_nth_root_ceil(hi_scaled, k)
    lo_root = Fraction(m_lo, scale)
    hi_root = Fraction(m_hi, scale)
    check(lo_root ** k <= ia.lo and ia.hi <= hi_root ** k, "iv_nth_root enclosure")
    return Interval(lo_root, hi_root)


def iv_pow_rat(a: Interval, exp: object, prec_bits: object = 80) -> Interval:
    ia = _check_iv(a)
    fexp = to_frac(exp)
    bits = to_pos_int(prec_bits)
    if fexp <= ZERO:
        raise ValueError(f"iv_pow_rat requires positive rational exponent, got {fexp}")
    if ia.lo <= ZERO:
        raise ValueError(f"iv_pow_rat requires strictly positive interval, got {ia}")
    p_num = fexp.numerator
    p_den = fexp.denominator
    powered = iv_pow_int(ia, p_num)
    return iv_nth_root(powered, p_den, bits)


# ---------------------------------------------------------------------------
# Fail-closed exact rational matrix primitives
# ---------------------------------------------------------------------------

Matrix = tuple[tuple[Fraction, ...], ...]


def validate_matrix(mat: object) -> Matrix:
    if not isinstance(mat, (list, tuple)) or len(mat) == 0:
        raise ValueError("matrix must be a non-empty 2D sequence")
    rows: list[tuple[Fraction, ...]] = []
    ncols: int | None = None
    for row in mat:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError("matrix row must be a non-empty sequence")
        if ncols is None:
            ncols = len(row)
        elif len(row) != ncols:
            raise ValueError("ragged matrix")
        rows.append(tuple(to_frac(v) for v in row))
    return tuple(rows)


def validate_square(mat: object) -> Matrix:
    m = validate_matrix(mat)
    if len(m) != len(m[0]):
        raise ValueError(f"expected square matrix, got {len(m)}x{len(m[0])}")
    return m


def validate_symmetric(mat: object) -> Matrix:
    m = validate_square(mat)
    n = len(m)
    for i in range(n):
        for j in range(i + 1, n):
            if m[i][j] != m[j][i]:
                raise ValueError(f"matrix is not symmetric at ({i}, {j})")
    return m


def mat_eye(n: object) -> Matrix:
    dim = to_pos_int(n)
    return tuple(
        tuple(ONE if i == j else ZERO for j in range(dim))
        for i in range(dim)
    )


def mat_add(a: object, b: object) -> Matrix:
    ma = validate_matrix(a)
    mb = validate_matrix(b)
    if len(ma) != len(mb) or len(ma[0]) != len(mb[0]):
        raise ValueError("matrix dimension mismatch in mat_add")
    return tuple(
        tuple(x + y for x, y in zip(ra, rb, strict=True))
        for ra, rb in zip(ma, mb, strict=True)
    )


def mat_sub(a: object, b: object) -> Matrix:
    ma = validate_matrix(a)
    mb = validate_matrix(b)
    if len(ma) != len(mb) or len(ma[0]) != len(mb[0]):
        raise ValueError("matrix dimension mismatch in mat_sub")
    return tuple(
        tuple(x - y for x, y in zip(ra, rb, strict=True))
        for ra, rb in zip(ma, mb, strict=True)
    )


def mat_scale(c: object, a: object) -> Matrix:
    fc = to_frac(c)
    ma = validate_matrix(a)
    return tuple(tuple(fc * x for x in row) for row in ma)


def mat_mul(a: object, b: object) -> Matrix:
    ma = validate_matrix(a)
    mb = validate_matrix(b)
    if len(ma[0]) != len(mb):
        raise ValueError("matrix inner dimension mismatch in mat_mul")
    mb_cols = tuple(zip(*mb, strict=True))
    return tuple(
        tuple(sum((x * y for x, y in zip(ra, cb, strict=True)), ZERO) for cb in mb_cols)
        for ra in ma
    )


def mat_transpose(a: object) -> Matrix:
    ma = validate_matrix(a)
    return tuple(tuple(col) for col in zip(*ma, strict=True))


def mat_trace(a: object) -> Fraction:
    ma = validate_square(a)
    return sum((ma[i][i] for i in range(len(ma))), ZERO)


def mat_det_2x2(a: object) -> Fraction:
    ma = validate_square(a)
    if len(ma) != 2:
        raise ValueError("mat_det_2x2 requires a 2x2 matrix")
    return ma[0][0] * ma[1][1] - ma[0][1] * ma[1][0]


def mat_det_3x3(a: object) -> Fraction:
    ma = validate_square(a)
    if len(ma) != 3:
        raise ValueError("mat_det_3x3 requires a 3x3 matrix")
    return (
        ma[0][0] * (ma[1][1] * ma[2][2] - ma[1][2] * ma[2][1])
        - ma[0][1] * (ma[1][0] * ma[2][2] - ma[1][2] * ma[2][0])
        + ma[0][2] * (ma[1][0] * ma[2][1] - ma[1][1] * ma[2][0])
    )


def validate_spd_2x2(a: object) -> Matrix:
    ma = validate_symmetric(a)
    if len(ma) != 2:
        raise ValueError("validate_spd_2x2 requires a 2x2 matrix")
    if ma[0][0] <= ZERO or mat_det_2x2(ma) <= ZERO:
        raise ValueError("2x2 matrix is not strictly positive definite")
    return ma


def validate_spd_3x3(a: object) -> Matrix:
    ma = validate_symmetric(a)
    if len(ma) != 3:
        raise ValueError("validate_spd_3x3 requires a 3x3 matrix")
    d1 = ma[0][0]
    d2 = ma[0][0] * ma[1][1] - ma[0][1] * ma[1][0]
    d3 = mat_det_3x3(ma)
    if d1 <= ZERO or d2 <= ZERO or d3 <= ZERO:
        raise ValueError("3x3 matrix is not strictly positive definite")
    return ma


def mat_inv_2x2(a: object) -> Matrix:
    ma = validate_square(a)
    if len(ma) != 2:
        raise ValueError("mat_inv_2x2 requires a 2x2 matrix")
    det = mat_det_2x2(ma)
    if det == ZERO:
        raise ZeroDivisionError("singular 2x2 matrix")
    return (
        (frac_div(ma[1][1], det), frac_div(-ma[0][1], det)),
        (frac_div(-ma[1][0], det), frac_div(ma[0][0], det)),
    )


def mat_frob_sq(a: object) -> Fraction:
    ma = validate_matrix(a)
    return sum((x * x for row in ma for x in row), ZERO)


def mat_commutator(a: object, b: object) -> Matrix:
    ma = validate_square(a)
    mb = validate_square(b)
    if len(ma) != len(mb):
        raise ValueError("dimension mismatch in mat_commutator")
    return mat_sub(mat_mul(ma, mb), mat_mul(mb, ma))


# ---------------------------------------------------------------------------
# Problem-specific exact constructors and interval evaluators
# ---------------------------------------------------------------------------


def make_anti_aligned_2x2(r_pow: object, sin_th: object, cos_th: object) -> tuple[Matrix, Matrix]:
    r = to_frac(r_pow)
    s = to_frac(sin_th)
    c = to_frac(cos_th)
    if r <= ONE:
        raise ValueError(f"require r_pow > 1, got {r}")
    if not (ZERO < s < ONE and ZERO < c < ONE):
        raise ValueError("require sin_th, cos_th strictly in (0, 1)")
    if s * s + c * c != ONE:
        raise ValueError("sin_th^2 + cos_th^2 must equal 1")
    r_inv = frac_div(ONE, r)
    a_mat: Matrix = ((r, ZERO), (ZERO, r_inv))
    rot: Matrix = ((c, -s), (s, c))
    diag_b: Matrix = ((r_inv, ZERO), (ZERO, r))
    b_mat = mat_mul(mat_mul(rot, diag_b), mat_transpose(rot))
    validate_spd_2x2(a_mat)
    validate_spd_2x2(b_mat)
    return a_mat, b_mat


def anti_aligned_sqrt_det_iv(
    r_pow: object,
    sin_th: object,
    t: object,
    prec_bits: int = 80,
) -> Interval:
    """Exact interval for sqrt(det(A(r)^p diamond_t B(r, theta)^p)) given R = r^p."""
    r = to_frac(r_pow)
    s = to_frac(sin_th)
    ft = validate_weight_t(t)
    bits = to_pos_int(prec_bits)
    if r <= ONE:
        raise ValueError(f"require r_pow > 1, got {r}")
    if not (ZERO < s < ONE):
        raise ValueError(f"require sin_th in (0, 1), got {s}")
    r_inv = frac_div(ONE, r)
    s_sum = r + r_inv
    d_diff = r - r_inv
    f_sq = FOUR + (d_diff * d_diff) * (s * s)
    f_iv = iv_nth_root(iv_const(f_sq), 2, bits)
    ct = TWO * ft * (ONE - ft)
    return iv_add(iv_const(ONE - ct), iv_div(iv_const(ct * s_sum), f_iv))


def anti_aligned_half_eigs_iv(
    r_pow: object,
    sin_th: object,
    prec_bits: int = 100,
) -> tuple[Interval, Interval]:
    """Exact Lemma 5.1 non-nested intervals for eigenvalues (lambda_1, lambda_2)
    of A(r)^p diamond_{1/2} B(r, theta)^p given R = r^p."""
    r = to_frac(r_pow)
    s = to_frac(sin_th)
    bits = to_pos_int(prec_bits)
    if r <= ONE:
        raise ValueError(f"require r_pow > 1, got {r}")
    if not (ZERO < s < ONE):
        raise ValueError(f"require sin_th in (0, 1), got {s}")
    r_inv = frac_div(ONE, r)
    s_sum = r + r_inv
    d_diff = r - r_inv
    q_sq = FOUR + (d_diff * d_diff) * (s * s)
    q_iv = iv_nth_root(iv_const(q_sq), 2, bits)
    y_iv = iv_div(iv_const(d_diff * s), q_iv)
    pref = iv_div(iv_add(iv_const(s_sum), q_iv), iv_const(FOUR))
    lam1 = iv_mul(pref, iv_add(iv_const(ONE), y_iv))
    lam2 = iv_mul(pref, iv_sub(iv_const(ONE), y_iv))
    check(lam1.lo > lam2.hi and lam2.lo > ZERO, "eigenvalue separation lam1 > lam2 > 0")
    return lam1, lam2


def general_2x2_eigs_iv(tr_iv: Interval, det_iv: Interval, prec_bits: int = 80) -> tuple[Interval, Interval]:
    itr = _check_iv(tr_iv)
    idet = _check_iv(det_iv)
    bits = to_pos_int(prec_bits)
    if itr.lo <= ZERO or idet.lo <= ZERO:
        raise ValueError("require strictly positive trace and determinant intervals")
    disc = iv_sub(iv_pow_int(itr, 2), iv_mul(iv_const(FOUR), idet))
    if disc.lo <= ZERO:
        raise ValueError(f"non-positive discriminant interval: {disc}")
    sdisc = iv_nth_root(disc, 2, bits)
    lam1 = iv_div(iv_add(itr, sdisc), iv_const(TWO))
    lam2 = iv_div(iv_sub(itr, sdisc), iv_const(TWO))
    check(lam1.lo > lam2.hi and lam2.lo > ZERO, "2x2 eigenvalues strictly separated and positive")
    return lam1, lam2


# ---------------------------------------------------------------------------
# Section 0: Negative controls
# ---------------------------------------------------------------------------


def verify_section_0_negative_controls() -> None:
    # Scalar and integer validators (strict allowlist: only Fraction and non-bool int)
    for bad in (True, False, None, "1", "3/2", [], {}, (1, 2), object(), Decimal("3"), Decimal("1.5")):
        expect_error(to_frac, bad)

    expect_error(general_2x2_eigs_iv, iv_const(TWO), iv_const(TWO))  # negative discriminant
    expect_error(general_2x2_eigs_iv, iv_const(ZERO), iv_const(ONE))  # non-positive trace

    for bad_pos in (True, False, 0, -1, -7, Fraction(3, 2), "2"):
        expect_error(to_pos_int, bad_pos)
    for bad_nonneg in (True, False, -1, Fraction(1, 2), "0"):
        expect_error(to_nonneg_int, bad_nonneg)

    # Division and weight validators
    expect_error(frac_div, ONE, ZERO)
    expect_error(frac_div, True, ONE)
    expect_error(validate_weight_t, ZERO)
    expect_error(validate_weight_t, ONE)
    expect_error(validate_weight_t, Fraction(-1, 2))
    expect_error(validate_weight_t, Fraction(3, 2))
    expect_error(validate_weights, ())
    expect_error(validate_weights, (ZERO, ONE))
    expect_error(validate_weights, (Fraction(1, 3), Fraction(1, 3)))
    expect_error(validate_weights, (Fraction(-1, 2), Fraction(3, 2)))

    # Interval validators
    expect_error(Interval, TWO, ONE)
    expect_error(Interval, True, TWO)
    expect_error(iv_div, iv_const(ONE), Interval(Fraction(-1, 2), Fraction(1, 2)))
    expect_error(iv_div, iv_const(ONE), Interval(ZERO, ONE))
    expect_error(iv_nth_root, Interval(ZERO, ONE), 2)
    expect_error(iv_nth_root, Interval(Fraction(-1, 1), ONE), 2)
    expect_error(iv_nth_root, iv_const(FOUR), 0)
    expect_error(iv_pow_rat, iv_const(FOUR), ZERO)
    expect_error(iv_pow_rat, iv_const(FOUR), Fraction(-1, 2))

    # Matrix validators
    expect_error(validate_matrix, ())
    expect_error(validate_matrix, ((ONE, TWO), (ONE,)))
    expect_error(validate_square, ((ONE, TWO, ONE), (ONE, TWO, ONE)))
    expect_error(validate_symmetric, ((ONE, TWO), (ZERO, ONE)))
    expect_error(validate_spd_2x2, ((ONE, TWO), (TWO, ONE)))
    expect_error(validate_spd_2x2, ((ZERO, ZERO), (ZERO, ONE)))
    expect_error(validate_spd_3x3, ((ONE, ZERO, ZERO), (ZERO, ONE, TWO), (ZERO, TWO, ONE)))
    expect_error(mat_inv_2x2, ((ONE, TWO), (TWO, FOUR)))
    expect_error(make_anti_aligned_2x2, ONE, Fraction(3, 5), Fraction(4, 5))
    expect_error(make_anti_aligned_2x2, TWO, Fraction(3, 5), Fraction(3, 5))


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 & Lemma 1.1
# ---------------------------------------------------------------------------


def verify_lemma_1_1_exact_matrix(
    a_mat: Matrix,
    b_mat: Matrix,
    sqrt_det_a: Fraction,
    sqrt_det_b: Fraction,
    fidelity: Fraction,
    t_values: Sequence[Fraction],
) -> Matrix:
    """Certify G = A^{-1} # B and W = A diamond_t B directly from the Riccati
    equation G A G = B and compare against Lemma 1.1 eqs. (1.1)-(1.2)."""
    validate_spd_2x2(a_mat)
    validate_spd_2x2(b_mat)
    check(sqrt_det_a > ZERO and sqrt_det_a * sqrt_det_a == mat_det_2x2(a_mat), "sqrt_det_a exact")
    check(sqrt_det_b > ZERO and sqrt_det_b * sqrt_det_b == mat_det_2x2(b_mat), "sqrt_det_b exact")
    tr_ab = mat_trace(mat_mul(a_mat, b_mat))
    check(
        fidelity > ZERO and fidelity * fidelity == tr_ab + TWO * sqrt_det_a * sqrt_det_b,
        "exact 2x2 fidelity identity F^2 = Tr(AB) + 2 sqrt(det A det B)",
    )
    a_inv = mat_inv_2x2(a_mat)
    # From Cayley-Hamilton: B = F G - sqrt(det A det B) A^{-1} => G = (B + sqrt(det A det B) A^{-1}) / F
    g_mat = mat_scale(
        frac_div(ONE, fidelity),
        mat_add(b_mat, mat_scale(sqrt_det_a * sqrt_det_b, a_inv)),
    )
    validate_spd_2x2(g_mat)
    check(mat_mul(mat_mul(g_mat, a_mat), g_mat) == b_mat, "exact Riccati equation G A G = B")

    eye2 = mat_eye(2)
    last_w = eye2
    for t in t_values:
        ft = validate_weight_t(t)
        factor = mat_add(mat_scale(ONE - ft, eye2), mat_scale(ft, g_mat))
        w_mat = mat_mul(mat_mul(factor, a_mat), factor)
        validate_spd_2x2(w_mat)
        # Also verify expanded form (1-t)^2 A + t^2 B + t(1-t)(A G + G A)
        w_expanded = mat_add(
            mat_add(mat_scale((ONE - ft) * (ONE - ft), a_mat), mat_scale(ft * ft, b_mat)),
            mat_scale(ft * (ONE - ft), mat_add(mat_mul(a_mat, g_mat), mat_mul(g_mat, a_mat))),
        )
        check(w_mat == w_expanded, "factored and expanded forms of A diamond_t B match")

        tr_expected = (
            (ONE - ft) * (ONE - ft) * mat_trace(a_mat)
            + ft * ft * mat_trace(b_mat)
            + TWO * ft * (ONE - ft) * fidelity
        )
        check(mat_trace(w_mat) == tr_expected, "Lemma 1.1 eq. (1.1) exact trace")

        sdet_expected = (
            (ONE - ft) * (ONE - ft) * sqrt_det_a
            + ft * ft * sqrt_det_b
            + ft * (ONE - ft) * frac_div(
                sqrt_det_b * mat_trace(a_mat) + sqrt_det_a * mat_trace(b_mat),
                fidelity,
            )
        )
        check(mat_det_2x2(w_mat) == sdet_expected * sdet_expected, "Lemma 1.1 eq. (1.2) exact det")
        last_w = w_mat
    return last_w


def verify_section_1_theorem_1() -> dict[str, object]:
    t_grid = (Fraction(1, 10), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4))

    # 1A: Lemma 1.1 exact matrix checks on unit-det and non-unit-det rational SPD pairs
    # Pair 1: Zero-sqrt W_1 witness (r=13, sin=9/41, cos=40/41)
    a13, b13 = make_anti_aligned_2x2(Fraction(13, 1), Fraction(9, 41), Fraction(40, 41))
    f13 = Fraction(1850, 533)
    w13_half = verify_lemma_1_1_exact_matrix(a13, b13, ONE, ONE, f13, t_grid)

    # Pair 2: Non-unit-determinant asymmetric rational SPD pair
    # Choose A = diag(4, 9) (sqrt(det A) = 6), B = ((5, 2), (2, 1)) (det B = 1, sqrt(det B) = 1)
    # Tr(AB) = 20 + 9 = 29; Tr(AB) + 2*6*1 = 41 (not square); instead pick B = ((5, 4), (4, 5)): det B = 9 (sqrt=3)
    # Tr(AB) = 20 + 45 = 65; 65 + 2*6*3 = 101; instead pick A = diag(1, 4) (sqrt=2), B = ((5, 4), (4, 5)) (sqrt=3):
    # Tr(AB) = 5 + 20 = 25; 25 + 2*2*3 = 37; pick B = ((10, 6), (6, 4)): det B = 4 (sqrt=2), Tr(AB) = 10 + 16 = 26 -> 34;
    # pick B = ((9, 4), (4, 2)): det B = 2; pick A = diag(1, 9) (sqrt=3), B = ((5, 4), (4, 5)) (sqrt=3):
    # Tr(AB) = 5 + 45 = 50; 50 + 2*3*3 = 68; pick B = ((13, 12), (12, 13)) (det=25, sqrt=5):
    # Tr(AB) = 13 + 117 = 130; 130 + 2*3*5 = 160; pick A = diag(4, 9) (sqrt=6), B = ((13, 12), (12, 13)) (sqrt=5):
    # Tr(AB) = 52 + 117 = 169; 169 + 2*6*5 = 229;
    # Systematic: A = diag(1, 4) (sqrt=2), B = ((b11, b12), (b12, b22)) with det = 1: b11 + 4 b22 + 4 = square.
    # b11 = 5, b22 = 4 -> b12^2 = 19 no; b11 = 5, b22 = 2 -> b12 = 3 (det = 1), 5 + 8 + 4 = 17;
    # b11 = 10, b22 = 1 -> b12 = 3 (det = 1), 10 + 4 + 4 = 18;
    # b11 = 17, b22 = 1 -> b12 = 4 (det = 1), 17 + 4 + 4 = 25 = 5^2!!
    a_asym: Matrix = ((ONE, ZERO), (ZERO, FOUR))
    b_asym: Matrix = ((Fraction(17, 1), FOUR), (FOUR, ONE))
    verify_lemma_1_1_exact_matrix(a_asym, b_asym, TWO, ONE, Fraction(5, 1), t_grid)

    # 1B: Zero-sqrt W_1 witness (r=13, sin=9/41, cos=40/41, t=1/2): D_1 > 2 D_2 and D_1^2/D_2^2 > 4
    w13_half = verify_lemma_1_1_exact_matrix(a13, b13, ONE, ONE, f13, (Fraction(1, 2),))
    det_w1_13 = mat_det_2x2(w13_half)
    check(det_w1_13 == Fraction(441, 185) ** 2, "exact D_1 = det(W_1) = (441/185)^2")
    d2_13_iv = anti_aligned_sqrt_det_iv(Fraction(169, 1), Fraction(9, 41), Fraction(1, 2), 90)
    det_w2_13_iv = iv_pow_int(d2_13_iv, 2)
    check(det_w1_13 > TWO * d2_13_iv.hi, "zero-sqrt witness directly certifies D_1 > 2 * D_2")
    check(
        det_w1_13 * det_w1_13 > FOUR * det_w2_13_iv.hi,
        "zero-sqrt witness certifies D_1^2 / D_2^2 = det(W_1)^2 / det(W_2) > 4",
    )

    # 1C: Small-integer 3-4-5 witnesses (sin=3/5, cos=4/5, t=1/2): r=3 and r=4
    # At r = 3: directly certify D_1 - D_2 > 1/50 (confirming r=4 is not minimal in r)
    sdet_w1_3_iv = anti_aligned_sqrt_det_iv(Fraction(3, 1), Fraction(3, 5), Fraction(1, 2), 90)
    d1_3_iv = iv_pow_int(sdet_w1_3_iv, 2)
    d2_3_iv = anti_aligned_sqrt_det_iv(Fraction(9, 1), Fraction(3, 5), Fraction(1, 2), 90)
    check(d1_3_iv.lo - d2_3_iv.hi > Fraction(1, 50), "r=3 3-4-5 witness certifies D_1 - D_2 > 1/50")

    # At r = 4: directly certify D_1 > D_2, D_1 / D_2 in (1.099, 1.100), and D_1^2 / D_2^2 in (1.209, 1.210)
    sdet_w1_4_iv = anti_aligned_sqrt_det_iv(Fraction(4, 1), Fraction(3, 5), Fraction(1, 2), 90)
    d1_4_iv = iv_pow_int(sdet_w1_4_iv, 2)
    d2_4_iv = anti_aligned_sqrt_det_iv(Fraction(16, 1), Fraction(3, 5), Fraction(1, 2), 90)
    det_w1_4_sq_iv = iv_pow_int(d1_4_iv, 2)
    det_w2_4_iv = iv_pow_int(d2_4_iv, 2)
    ratio_4_iv = iv_div(d1_4_iv, d2_4_iv)
    sq_ratio_4_iv = iv_div(det_w1_4_sq_iv, det_w2_4_iv)
    check(d1_4_iv.lo > d2_4_iv.hi, "small-integer 3-4-5 witness directly certifies D_1 > D_2")
    check(
        det_w1_4_sq_iv.lo > det_w2_4_iv.hi,
        "small-integer 3-4-5 witness certifies D_1^2 > D_2^2 (det(W_1)^2 > det(W_2))",
    )
    check(
        Fraction(1099, 1000) < ratio_4_iv.lo and ratio_4_iv.hi < Fraction(1100, 1000),
        "r=4 direct ratio D_1 / D_2 in (1.099, 1.100)",
    )
    check(
        Fraction(1209, 1000) < sq_ratio_4_iv.lo and sq_ratio_4_iv.hi < Fraction(1210, 1000),
        "r=4 squared ratio D_1^2 / D_2^2 in (1.209, 1.210)",
    )

    # 1D: Sweep across 7 rational weights t at (p, q) = (1, 2) using Theorem 1(b) threshold
    s_345 = Fraction(3, 5)
    weights_sweep = (
        Fraction(1, 10),
        Fraction(1, 4),
        Fraction(1, 3),
        Fraction(1, 2),
        Fraction(2, 3),
        Fraction(3, 4),
        Fraction(9, 10),
    )
    for t in weights_sweep:
        ct = TWO * t * (ONE - t)
        lim_l = ONE + ct * (frac_div(ONE, s_345) - ONE)
        l_half_iv = iv_nth_root(iv_const(lim_l), 2, 60)
        # Upper bound on tau = (L^{1/2} - (1 - ct)) / ct
        tau_hi = frac_div(l_half_iv.hi - (ONE - ct), ct)
        check(ONE < tau_hi < frac_div(ONE, s_345), "tau strictly inside (1, 1/s)")
        # Explicit threshold eq. (1.6): D > 2 sqrt((tau^2 - 1)/(1 - tau^2 s^2))
        d_thresh_sq = frac_div(FOUR * (tau_hi * tau_hi - ONE), ONE - tau_hi * tau_hi * s_345 * s_345)
        r_pick = Fraction(int_nth_root_ceil(d_thresh_sq.numerator // d_thresh_sq.denominator + 1, 2) + 2, 1)
        sdet_p = anti_aligned_sqrt_det_iv(r_pick, s_345, t, 80)
        sdet_q = anti_aligned_sqrt_det_iv(r_pick * r_pick, s_345, t, 80)
        # D_1 > D_2 <=> (sqrt det W_1)^2 > sqrt det W_2
        check(iv_pow_int(sdet_p, 2).lo > sdet_q.hi, f"Theorem 1(b) failure at t={t}, r={r_pick}")

    # 1E: Sweep across 6 rational exponent pairs (p, q) at t = 1/2
    pq_pairs = (
        (Fraction(1, 1), Fraction(2, 1)),
        (Fraction(1, 1), Fraction(3, 1)),
        (Fraction(2, 1), Fraction(3, 1)),
        (Fraction(1, 2), Fraction(1, 1)),
        (Fraction(1, 3), Fraction(1, 2)),
        (Fraction(3, 2), Fraction(2, 1)),
    )
    t_half = Fraction(1, 2)
    for p, q in pq_pairs:
        check(ZERO < p < q, "exponent ordering 0 < p < q")
        # Pick R_base = r_mat = 2^(lcm_den) so r_mat^p and r_mat^q are exact integers!
        den_lcm = (p.denominator * q.denominator) // gcd(p.denominator, q.denominator)
        # Choose base integer b large enough that b^(p*den_lcm) exceeds threshold
        base_int = 2
        while True:
            rp = Fraction(base_int ** (p.numerator * (den_lcm // p.denominator)), 1)
            rq = Fraction(base_int ** (q.numerator * (den_lcm // q.denominator)), 1)
            g_p = anti_aligned_sqrt_det_iv(rp, s_345, t_half, 90)
            g_q = anti_aligned_sqrt_det_iv(rq, s_345, t_half, 90)
            # D_p > D_q <=> g_p^(2/p) > g_q^(2/q) <=> g_p^(q_num * p_den) > g_q^(p_num * q_den)
            exp_p = q.numerator * p.denominator
            exp_q = p.numerator * q.denominator
            lhs = iv_pow_int(g_p, exp_p)
            rhs = iv_pow_int(g_q, exp_q)
            if lhs.lo > rhs.hi:
                break
            base_int += 1
            check(base_int <= 64, f"threshold search bound for (p,q)=({p},{q})")

    # 1F: Lifted block-diagonal (m, k) verification for m in {2, 3, 4, 5}, k in {2, ..., m}
    # Use r = 4, s = 3/5, t = 1/2, p = 1, q = 2
    lam1_p, lam2_p = anti_aligned_half_eigs_iv(Fraction(4, 1), s_345, 90)
    lam1_q_w, lam2_q_w = anti_aligned_half_eigs_iv(Fraction(16, 1), s_345, 90)
    lam1_q = iv_nth_root(lam1_q_w, 2, 90)
    lam2_q = iv_nth_root(lam2_q_w, 2, 90)
    gamma_hi = Fraction(10, 1)
    gamma_lo = Fraction(1, 10)
    check(gamma_hi > lam1_p.hi and gamma_hi > lam1_q.hi, "gamma_hi strictly above 2x2 top eigenvalues")
    check(ZERO < gamma_lo < lam2_p.lo and gamma_lo < lam2_q.lo, "gamma_lo strictly below 2x2 bottom eigenvalues")
    prod_2_p = iv_mul(lam1_p, lam2_p)
    prod_2_q = iv_mul(lam1_q, lam2_q)
    check(prod_2_p.lo > prod_2_q.hi, "2x2 product D_1 > D_2 from non-nested eigenvalues")
    for m in (2, 3, 4, 5):
        for k in range(2, m + 1):
            hi_factor = iv_const(gamma_hi ** (k - 2)) if k > 2 else iv_const(ONE)
            top_k_p = iv_mul(hi_factor, prod_2_p)
            top_k_q = iv_mul(hi_factor, prod_2_q)
            check(top_k_p.lo > top_k_q.hi, f"lifted Theorem 1(b) reversal at m={m}, k={k}")

    return {"a13": a13, "b13": b13, "f13": f13, "w13_half": w13_half}


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 (Commuting collapse & Proposition 5.2 / Lemma 5.1(i))
# ---------------------------------------------------------------------------


def verify_section_2_theorem_2(ctx: dict[str, object]) -> None:
    # 2A: Exact Frobenius commutator identity Tr(U^2 V^2) - Tr(U V U V) = (1/2) ||[U, V]||_F^2 > 0
    u2: Matrix = ((Fraction(3, 1), ONE), (ONE, TWO))
    v2: Matrix = ((Fraction(5, 1), Fraction(-2, 1)), (Fraction(-2, 1), Fraction(3, 1)))
    validate_spd_2x2(u2)
    validate_spd_2x2(v2)
    comm2 = mat_commutator(u2, v2)
    frob2 = mat_frob_sq(comm2)
    check(frob2 > ZERO, "non-commuting 2x2 SPD pair has nonzero commutator")
    lhs2 = mat_trace(mat_mul(mat_mul(u2, u2), mat_mul(v2, v2))) - mat_trace(
        mat_mul(mat_mul(u2, v2), mat_mul(u2, v2))
    )
    check(lhs2 == frac_div(frob2, TWO), "exact 2x2 Frobenius commutator identity")

    u3: Matrix = (
        (Fraction(4, 1), ONE, ZERO),
        (ONE, Fraction(3, 1), ONE),
        (ZERO, ONE, Fraction(5, 1)),
    )
    v3: Matrix = (
        (Fraction(6, 1), Fraction(-1, 1), ONE),
        (Fraction(-1, 1), Fraction(4, 1), Fraction(-2, 1)),
        (ONE, Fraction(-2, 1), Fraction(7, 1)),
    )
    validate_spd_3x3(u3)
    validate_spd_3x3(v3)
    comm3 = mat_commutator(u3, v3)
    frob3 = mat_frob_sq(comm3)
    check(frob3 > ZERO, "non-commuting 3x3 SPD pair has nonzero commutator")
    lhs3 = mat_trace(mat_mul(mat_mul(u3, u3), mat_mul(v3, v3))) - mat_trace(
        mat_mul(mat_mul(u3, v3), mat_mul(u3, v3))
    )
    check(lhs3 == frac_div(frob3, TWO), "exact 3x3 Frobenius commutator identity")

    # 2B: Verify G_2 - G^2 is strictly indefinite (det < 0) on the zero-sqrt witness (r=13, s=9/41)
    a13 = ctx["a13"]
    b13 = ctx["b13"]
    f13 = ctx["f13"]
    assert_type_a = validate_spd_2x2(a13)
    assert_type_b = validate_spd_2x2(b13)
    f13_q = to_frac(f13)
    a13_inv = mat_inv_2x2(assert_type_a)
    g1 = mat_scale(frac_div(ONE, f13_q), mat_add(assert_type_b, a13_inv))
    g1_sq = mat_mul(g1, g1)
    check(mat_det_2x2(g1_sq) == ONE, "det(G^2) == 1")

    a13_sq, b13_sq = make_anti_aligned_2x2(Fraction(169, 1), Fraction(9, 41), Fraction(40, 41))
    a13_sq_inv = mat_inv_2x2(a13_sq)
    tr_a2b2 = mat_trace(mat_mul(a13_sq, b13_sq))
    f2_iv = iv_nth_root(iv_const(tr_a2b2 + TWO), 2, 90)
    # G_2 = (B^2 + A^{-2}) / F_2 entrywise interval
    num_g2 = mat_add(b13_sq, a13_sq_inv)
    d00 = iv_sub(iv_div(iv_const(num_g2[0][0]), f2_iv), iv_const(g1_sq[0][0]))
    d01 = iv_sub(iv_div(iv_const(num_g2[0][1]), f2_iv), iv_const(g1_sq[0][1]))
    d11 = iv_sub(iv_div(iv_const(num_g2[1][1]), f2_iv), iv_const(g1_sq[1][1]))
    det_diff_iv = iv_sub(iv_mul(d00, d11), iv_pow_int(d01, 2))
    check(det_diff_iv.hi < ZERO, "G_2 - G^2 has strictly negative determinant (indefinite)")

    # 2C: Exact scalar counterexamples to Gan & Kim Proposition 5.2 Step 2 & Lemma 5.1(i)
    a_sc = Fraction(1, 2)
    b_sc = Fraction(4, 1)
    t_sc = Fraction(1, 10)
    check(b_sc > ONE, "Prop 5.2 hypothesis B >= 1")
    check(ZERO < t_sc <= frac_div(ONE, ONE + b_sc), "Prop 5.2 hypothesis t <= 1/(1 + beta_B)")
    w_sc = ((ONE - t_sc) * a_sc + t_sc * b_sc) ** 2
    check(w_sc == Fraction(289, 400) and w_sc < ONE, "A^2 diamond_t B^2 = 289/400 < 1")
    check(a_sc * a_sc > frac_div(ONE, b_sc * b_sc), "Prop 5.2 Step 2 conclusion A^2 <= B^{-2} fails")

    # Lemma 5.1(i) scalar counterexample at t = 9/10
    a_l5 = Fraction(2, 1)
    b_l5 = Fraction(2, 3)
    # (A #_{9/10} B)^{10} = A^1 * B^9
    geom_pow10 = a_l5 * (b_l5 ** 9)
    check(geom_pow10 == Fraction(1024, 19683) and geom_pow10 < ONE, "(A #_{9/10} B)^10 < 1")
    check(a_l5 > frac_div(ONE, b_l5), "Lemma 5.1(i) conclusion A <= B^{-1} fails at t = 9/10")

    # Universal fixed-weight scalar counterexample for every t in (0, 1) \ {1/2}
    for t_bad in (Fraction(1, 10), Fraction(1, 3), Fraction(2, 3), Fraction(9, 10)):
        x_u = frac_div(ONE, TWO * (ONE - t_bad))
        y_u = frac_div(ONE, TWO * t_bad)
        a_u = x_u * x_u
        b_u = y_u * y_u
        w_u = ((ONE - t_bad) * x_u + t_bad * y_u) ** 2
        check(w_u == ONE and a_u * b_u > ONE, f"unscaled scalar counterexample at t={t_bad}")
        c_scale = frac_div(ONE + FOUR * t_bad * (ONE - t_bad), TWO)
        check(ZERO < c_scale < ONE, f"strict scaling factor c in (0, 1) at t={t_bad}")
        check(
            c_scale * w_u < ONE and (c_scale * a_u) * (c_scale * b_u) > ONE,
            f"strict scalar counterexample (cA) diamond_t (cB) < 1 with cA > (cB)^(-1) at t={t_bad}",
        )

    # Positive t = 1/2 check: (c A_13) diamond_{1/2} (c B_13) <= I implies c A_13 <= (c B_13)^{-1}
    w13 = validate_spd_2x2(ctx["w13_half"])
    c_half = Fraction(1, 9)
    eye2 = mat_eye(2)
    validate_spd_2x2(mat_sub(eye2, mat_scale(c_half, w13)))
    a13_s = mat_scale(c_half, assert_type_a)
    b13_s = mat_scale(c_half, assert_type_b)
    validate_spd_2x2(mat_sub(mat_inv_2x2(b13_s), a13_s))


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 (Multivariable O(p^2) Lie-Trotter formal series)
# ---------------------------------------------------------------------------


def poly2_mul(p: tuple[Matrix, Matrix, Matrix], q: tuple[Matrix, Matrix, Matrix]) -> tuple[Matrix, Matrix, Matrix]:
    p0, p1, p2 = p
    q0, q1, q2 = q
    c0 = mat_mul(p0, q0)
    c1 = mat_add(mat_mul(p0, q1), mat_mul(p1, q0))
    c2 = mat_add(mat_add(mat_mul(p0, q2), mat_mul(p1, q1)), mat_mul(p2, q0))
    return (c0, c1, c2)


def poly2_sqrt_at_eye(z: tuple[Matrix, Matrix, Matrix]) -> tuple[Matrix, Matrix, Matrix]:
    z0, z1, z2 = z
    dim = len(validate_square(z0))
    eye = mat_eye(dim)
    check(z0 == eye, "poly2_sqrt_at_eye requires leading term I")
    s1 = mat_scale(Fraction(1, 2), z1)
    s2 = mat_sub(mat_scale(Fraction(1, 2), z2), mat_scale(Fraction(1, 8), mat_mul(z1, z1)))
    s = (eye, s1, s2)
    check(poly2_mul(s, s) == z, "exact O(p^2) square-root verification S^2 == Z mod p^3")
    return s


def verify_section_3_theorem_3() -> None:
    # Three pairwise non-commuting 3x3 rational symmetric matrices with non-uniform weights
    h1: Matrix = (
        (Fraction(2, 1), ONE, ZERO),
        (ONE, Fraction(-1, 1), Fraction(2, 1)),
        (ZERO, Fraction(2, 1), Fraction(3, 1)),
    )
    h2: Matrix = (
        (Fraction(-1, 1), ZERO, Fraction(3, 1)),
        (ZERO, Fraction(4, 1), Fraction(-1, 1)),
        (Fraction(3, 1), Fraction(-1, 1), Fraction(-2, 1)),
    )
    h3: Matrix = (
        (ONE, Fraction(-2, 1), Fraction(-1, 1)),
        (Fraction(-2, 1), ZERO, ONE),
        (Fraction(-1, 1), ONE, Fraction(2, 1)),
    )
    hs = (h1, h2, h3)
    for h in hs:
        validate_symmetric(h)
    check(mat_frob_sq(mat_commutator(h1, h2)) > ZERO, "[H1, H2] != 0")
    check(mat_frob_sq(mat_commutator(h1, h3)) > ZERO, "[H1, H3] != 0")
    check(mat_frob_sq(mat_commutator(h2, h3)) > ZERO, "[H2, H3] != 0")

    weights = validate_weights((Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)))
    eye3 = mat_eye(3)
    zero3 = mat_scale(ZERO, eye3)

    h_bar = zero3
    for w, h in zip(weights, hs, strict=True):
        h_bar = mat_add(h_bar, mat_scale(w, h))

    var_h = zero3
    frob_var = ZERO
    for w, h in zip(weights, hs, strict=True):
        diff = mat_sub(h, h_bar)
        var_h = mat_add(var_h, mat_scale(w, mat_mul(diff, diff)))
        frob_var += w * mat_frob_sq(diff)

    # Verify non-commutative variance identity sum w_i (H_i - H_bar)^2 = sum w_i H_i^2 - H_bar^2
    sec_mom = zero3
    for w, h in zip(weights, hs, strict=True):
        sec_mom = mat_add(sec_mom, mat_scale(w, mat_mul(h, h)))
    check(var_h == mat_sub(sec_mom, mat_mul(h_bar, h_bar)), "non-commutative variance identity")
    validate_spd_3x3(var_h)

    # Candidate Taylor expansion W(p) = I + p W_1 + p^2 W_2
    w1 = h_bar
    w2 = mat_add(mat_scale(Fraction(1, 2), mat_mul(h_bar, h_bar)), mat_scale(Fraction(1, 4), var_h))
    w_poly = (eye3, w1, w2)
    w_sqrt = poly2_sqrt_at_eye(w_poly)

    # Compute RHS = sum_i omega_i (W^{1/2} exp(p H_i) W^{1/2})^{1/2} mod p^3
    rhs0, rhs1, rhs2 = zero3, zero3, zero3
    for w, h in zip(weights, hs, strict=True):
        exp_h = (eye3, h, mat_scale(Fraction(1, 2), mat_mul(h, h)))
        z_i = poly2_mul(poly2_mul(w_sqrt, exp_h), w_sqrt)
        y_i = poly2_sqrt_at_eye(z_i)
        rhs0 = mat_add(rhs0, mat_scale(w, y_i[0]))
        rhs1 = mat_add(rhs1, mat_scale(w, y_i[1]))
        rhs2 = mat_add(rhs2, mat_scale(w, y_i[2]))

    check((rhs0, rhs1, rhs2) == w_poly, "Theorem 3 exact O(p^2) fixed-point equation holds")

    # Verify log(W(p))/p = H_bar + (p/4) Var_omega(H) + O(p^2) and trace slope
    log_p2_coeff = mat_sub(w2, mat_scale(Fraction(1, 2), mat_mul(w1, w1)))
    check(log_p2_coeff == mat_scale(Fraction(1, 4), var_h), "Theorem 3 eq. (3.2) exact O(p) log term")
    check(mat_trace(log_p2_coeff) == frac_div(frob_var, FOUR) and frob_var > ZERO, "Theorem 3 eq. (3.3)")

    # Cross-check n=2 anti-aligned slope match with Theorem 1(a):
    # (t(1-t)/4) ||log A - log B||_F^2 = 2 t(1-t) (1 - s^2) * (ln r)^2
    s = Fraction(3, 5)
    c = Fraction(4, 5)
    t = Fraction(1, 3)
    log_a_unit: Matrix = ((ONE, ZERO), (ZERO, -ONE))
    rot: Matrix = ((c, -s), (s, c))
    log_b_unit = mat_mul(mat_mul(rot, ((-ONE, ZERO), (ZERO, ONE))), mat_transpose(rot))
    slope_thm3 = frac_div(t * (ONE - t) * mat_frob_sq(mat_sub(log_a_unit, log_b_unit)), FOUR)
    slope_thm1 = TWO * t * (ONE - t) * (ONE - s * s)
    check(slope_thm3 == slope_thm1, "Theorem 3 trace slope matches Theorem 1(a) right derivative at p=0+")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 & Corollary 4.1
# ---------------------------------------------------------------------------


def verify_section_4_theorem_4(ctx: dict[str, object]) -> None:
    # 4A: Step-by-step verification of Theorem 4 proof (eqs. 4.2-4.5) at q = 2
    # on the zero-sqrt W_1 witness (r=13, sin=9/41, cos=40/41, t=1/2)
    a = validate_spd_2x2(ctx["a13"])
    b = validate_spd_2x2(ctx["b13"])
    w = validate_spd_2x2(ctx["w13_half"])
    t = Fraction(1, 2)

    # Note Y_1 = (W^{1/2} A W^{1/2})^{1/2}, Y_2 = (W^{1/2} B W^{1/2})^{1/2}
    # Since W = A diamond_{1/2} B = ((I + G)/2) A ((I + G)/2), we have Tr(W Y_1) and Tr(W Y_2):
    # Wait: Tr(W Y_1) = Tr(W^{3/2} A ...); even cleaner, check Y_1 directly via W^{1/2} A W^{1/2}
    # For q = 2:
    # - Tr(W^2) is exact rational!
    tr_w2 = mat_trace(mat_mul(w, w))
    # - Tr(Y_1^2) = Tr(W A) and Tr(Y_2^2) = Tr(W B) EXACTLY in Fraction!
    tr_y1_sq = mat_trace(mat_mul(w, a))
    tr_y2_sq = mat_trace(mat_mul(w, b))
    # Check eq. (4.2) + division: (Tr W^2)^{1/2} <= (1/2)(Tr Y_1^2)^{1/2} + (1/2)(Tr Y_2^2)^{1/2}
    # And by Jensen (eq. 4.4) BEFORE ALT: Tr(W^2) <= (1/2) Tr(W A) + (1/2) Tr(W B)!
    # Wait: verify BOTH the tighter pre-ALT bound and the post-ALT bound!
    rhs_pre_alt = t * tr_y1_sq + (ONE - t) * tr_y2_sq
    check(tr_w2 < rhs_pre_alt, "Theorem 4 strict Holder+Jensen bound Tr(W^2) < (1/2)(Tr WA + Tr WB)")

    # Now verify ALT eq. (4.3) at q = 2: Tr(W A) <= Tr((W A^2 W)^{1/2}) = sqrt(Tr(W^2 A^2) + 2 det(W) det(A))
    a_sq = mat_mul(a, a)
    b_sq = mat_mul(b, b)
    w_sq = mat_mul(w, w)
    det_w = mat_det_2x2(w)
    det_a = mat_det_2x2(a)
    det_b = mat_det_2x2(b)
    alt1_sq = mat_trace(mat_mul(w_sq, a_sq)) + TWO * det_w * det_a
    alt2_sq = mat_trace(mat_mul(w_sq, b_sq)) + TWO * det_w * det_b
    check(tr_y1_sq * tr_y1_sq < alt1_sq, "strict Araki-Lieb-Thirring eq. (4.3) for A_1")
    check(tr_y2_sq * tr_y2_sq < alt2_sq, "strict Araki-Lieb-Thirring eq. (4.3) for A_2")

    alt1_iv = iv_nth_root(iv_const(alt1_sq), 2, 90)
    alt2_iv = iv_nth_root(iv_const(alt2_sq), 2, 90)
    avg_alt_iv = iv_mul(iv_const(t), iv_add(alt1_iv, alt2_iv))
    check(tr_w2 < avg_alt_iv.lo, "Theorem 4 eq. (4.4) strict inequality")

    # Variational step eq. (4.5): Tr(W_2) = (Tr(A^2) + Tr(B^2) + 2 F_2) / 4
    f2_sq = mat_trace(mat_mul(a_sq, b_sq)) + TWO * det_a * det_b
    f2_iv = iv_nth_root(iv_const(f2_sq), 2, 90)
    tr_w_q2_iv = iv_div(
        iv_add(iv_const(mat_trace(a_sq) + mat_trace(b_sq)), iv_mul(iv_const(TWO), f2_iv)),
        iv_const(FOUR),
    )
    # Check variational optimality F_2(W_2) < F_2(W^2) <=> Tr(W_2) > 2 avg_alt - Tr(W^2)
    variational_rhs_iv = iv_sub(iv_mul(iv_const(TWO), avg_alt_iv), iv_const(tr_w2))
    check(tr_w_q2_iv.lo > variational_rhs_iv.hi, "Theorem 4 eq. (4.5) strict variational optimality")
    check(tr_w_q2_iv.lo > tr_w2, "Theorem 4 final inequality Tr(W_1^2) < Tr(W_2)")

    # 4B: Independent LHS vs RHS check for Theorem 4 equality case (A_1 = A_2)
    # and strict inequality for a commuting distinct pair (A_1 != A_2, A_1 A_2 = A_2 A_1)
    c_eq: Matrix = ((Fraction(17, 1), FOUR), (FOUR, ONE))
    c_eq_sq = mat_mul(c_eq, c_eq)
    for t_eq in (Fraction(1, 3), Fraction(1, 2)):
        # LHS: solve Riccati for W_1 = C diamond_t C, then compute Tr(W_1^2)
        w1_eq = verify_lemma_1_1_exact_matrix(c_eq, c_eq, ONE, ONE, mat_trace(c_eq), (t_eq,))
        tr_eq_lhs = mat_trace(mat_mul(w1_eq, w1_eq))
        # RHS: solve Riccati independently for W_2 = C^2 diamond_t C^2, then compute Tr(W_2)
        w2_eq = verify_lemma_1_1_exact_matrix(c_eq_sq, c_eq_sq, ONE, ONE, mat_trace(c_eq_sq), (t_eq,))
        tr_eq_rhs = mat_trace(w2_eq)
        check(w1_eq == c_eq and w2_eq == c_eq_sq, f"idempotence C diamond_t C = C at t={t_eq}")
        check(tr_eq_lhs == tr_eq_rhs, f"Theorem 4 independent LHS == RHS equality when A_1 = A_2 at t={t_eq}")

    # Commuting distinct pair D_1 = diag(1, 4), D_2 = diag(9, 1): D_1 D_2 = D_2 D_1, D_1 != D_2
    d1_comm: Matrix = ((ONE, ZERO), (ZERO, FOUR))
    d2_comm: Matrix = ((Fraction(9, 1), ZERO), (ZERO, ONE))
    check(mat_mul(d1_comm, d2_comm) == mat_mul(d2_comm, d1_comm), "commuting distinct pair commutes")
    t_comm = Fraction(1, 3)
    w1_comm = verify_lemma_1_1_exact_matrix(d1_comm, d2_comm, TWO, Fraction(3, 1), Fraction(5, 1), (t_comm,))
    d1_comm_sq = mat_mul(d1_comm, d1_comm)
    d2_comm_sq = mat_mul(d2_comm, d2_comm)
    w2_comm = verify_lemma_1_1_exact_matrix(
        d1_comm_sq, d2_comm_sq, FOUR, Fraction(9, 1), Fraction(13, 1), (t_comm,)
    )
    check(
        mat_trace(mat_mul(w1_comm, w1_comm)) < mat_trace(w2_comm),
        "Theorem 4 strict inequality Tr((D_1 diamond_t D_2)^2) < Tr(D_1^2 diamond_t D_2^2) when commuting but distinct",
    )

    # 4C: Additional asymmetric non-unit-det pair at t = 1/3, q = 2
    a_asym: Matrix = ((ONE, ZERO), (ZERO, FOUR))
    b_asym: Matrix = ((Fraction(17, 1), FOUR), (FOUR, ONE))
    t_asym = Fraction(1, 3)
    w_asym = verify_lemma_1_1_exact_matrix(a_asym, b_asym, TWO, ONE, Fraction(5, 1), (t_asym,))
    tr_w_asym_sq = mat_trace(mat_mul(w_asym, w_asym))
    a_asym_sq = mat_mul(a_asym, a_asym)
    b_asym_sq = mat_mul(b_asym, b_asym)
    f2_asym_sq = mat_trace(mat_mul(a_asym_sq, b_asym_sq)) + TWO * mat_det_2x2(a_asym) * mat_det_2x2(b_asym)
    f2_asym_iv = iv_nth_root(iv_const(f2_asym_sq), 2, 90)
    tr_w2_asym_iv = iv_add(
        iv_const((ONE - t_asym) ** 2 * mat_trace(a_asym_sq) + t_asym ** 2 * mat_trace(b_asym_sq)),
        iv_mul(iv_const(TWO * t_asym * (ONE - t_asym)), f2_asym_iv),
    )
    check(tr_w_asym_sq < tr_w2_asym_iv.lo, "Theorem 4 strict inequality on asymmetric pair at t=1/3")

    # 4D: Corollary 4.1(ii) on both Theorem 1(c) witnesses where det(W_1)^2 > det(W_2)
    # Cross-check Lemma 5.1 non-nested eigenvalues against general_2x2_eigs_iv
    l1_gen, l2_gen = general_2x2_eigs_iv(iv_const(mat_trace(w)), iv_const(det_w), 90)
    l1_cf, l2_cf = anti_aligned_half_eigs_iv(Fraction(13, 1), Fraction(9, 41), 90)
    check(
        max(l1_gen.lo, l1_cf.lo) <= min(l1_gen.hi, l1_cf.hi)
        and max(l2_gen.lo, l2_cf.lo) <= min(l2_gen.hi, l2_cf.hi),
        "general_2x2_eigs_iv overlaps Lemma 5.1 non-nested intervals",
    )
    for r_val, s_val in ((Fraction(13, 1), Fraction(9, 41)), (Fraction(4, 1), Fraction(3, 5))):
        lam1_w1, lam2_w1 = anti_aligned_half_eigs_iv(r_val, s_val, 90)
        lam1_w2, lam2_w2 = anti_aligned_half_eigs_iv(r_val * r_val, s_val, 90)
        a1_sq = iv_pow_int(lam1_w1, 2)
        tr_w2_iv = iv_add(lam1_w2, lam2_w2)
        det_w2_iv = iv_mul(lam1_w2, lam2_w2)
        # Characteristic polynomial P_{W_2}(lambda_1(W_1)^2) < 0
        poly_val = iv_add(iv_sub(iv_pow_int(a1_sq, 2), iv_mul(tr_w2_iv, a1_sq)), det_w2_iv)
        check(poly_val.hi < ZERO, f"Corollary 4.1(ii) P_{{W_2}}(lam1(W_1)^2) < 0 for r={r_val}")
        check(a1_sq.hi < lam1_w2.lo, f"Corollary 4.1(ii) lam1(W_1)^2 < lam1(W_2) for r={r_val}")
        check(
            iv_add(a1_sq, iv_pow_int(lam2_w1, 2)).hi < tr_w2_iv.lo,
            f"Corollary 4.1(ii) W_1^2 <_w W_2 for r={r_val}",
        )


# ---------------------------------------------------------------------------
# Section 5: Theorem 5 & Lemma 5.1
# ---------------------------------------------------------------------------


def verify_section_5_theorem_5(ctx: dict[str, object]) -> None:
    # 5A: Exact Lemma 5.1 check on zero-sqrt W_1 witness (r=13, s=9/41, Q=1850/533)
    w13 = validate_spd_2x2(ctx["w13_half"])
    r = Fraction(13, 1)
    s = Fraction(9, 41)
    s_sum = r + frac_div(ONE, r)
    d_diff = r - frac_div(ONE, r)
    q_exact = Fraction(1850, 533)
    check(q_exact * q_exact == FOUR + d_diff * d_diff * s * s, "exact Q^2 = 4 + D^2 s^2")
    y_exact = frac_div(d_diff * s, q_exact)
    lam1_exact = frac_div(s_sum + q_exact, FOUR) * (ONE + y_exact)
    lam2_exact = frac_div(s_sum + q_exact, FOUR) * (ONE - y_exact)
    check(lam1_exact + lam2_exact == mat_trace(w13), "Lemma 5.1 exact trace sum")
    check(lam1_exact * lam2_exact == mat_det_2x2(w13), "Lemma 5.1 exact determinant product")
    check(
        frac_div(lam1_exact, lam2_exact) == frac_div(ONE + y_exact, ONE - y_exact),
        "Lemma 5.1 exact ratio (1+y)/(1-y)",
    )

    # Exact Theorem 5 u = 3/2 algebraic identities
    u = Fraction(3, 2)
    q_u = Fraction(5, 2)
    check(q_u * q_u == FOUR + u * u, "u=3/2 => Q=5/2")
    y_u = frac_div(u, q_u)
    check(y_u == Fraction(3, 5), "u=3/2 => y=3/5")
    rho_u = frac_div(ONE + y_u, ONE - y_u)
    check(rho_u == FOUR, "u=3/2 => rho=4")
    check(y_u - y_u * y_u == Fraction(6, 25), "y - y^2 = 6/25")
    check(y_u + y_u * y_u == Fraction(24, 25), "y + y^2 = 24/25")
    check(frac_div(y_u + y_u * y_u, y_u - y_u * y_u) == rho_u, "(y+y^2)/(y-y^2) == rho")

    # Verify exact algebraic error-term identity of Theorem 5 eq. (5.3) on rational (R, s)
    for r_test, s_test in ((Fraction(10, 1), Fraction(1, 100)), (Fraction(50, 1), Fraction(1, 1000))):
        r_inv = frac_div(ONE, r_test)
        s_t = r_test + r_inv
        d_t = r_test - r_inv
        u_t = d_t * s_test
        q_iv = iv_nth_root(iv_const(FOUR + u_t * u_t), 2, 90)
        # Exact identity: D(Q + S s^2)/(Q(S+Q)) - 1 == (-2 Q / R - 4 + 2 u s / R) / (Q(S+Q))
        lhs_iv = iv_sub(
            iv_div(
                iv_mul(iv_const(d_t), iv_add(q_iv, iv_const(s_t * s_test * s_test))),
                iv_mul(q_iv, iv_add(iv_const(s_t), q_iv)),
            ),
            iv_const(ONE),
        )
        # Quantitative bound: -(4 + Q)/(Q R) < lhs < 0
        lower_bound_iv = iv_mul(
            iv_const(-ONE),
            iv_div(iv_add(iv_const(FOUR), q_iv), iv_mul(q_iv, iv_const(r_test))),
        )
        check(lhs_iv.hi < ZERO and lhs_iv.lo > lower_bound_iv.hi, "Theorem 5 quantitative bound on eq. (5.3)")

    # 5B: Exact separating-interval certification of Trace (r=1) failure at p=2 vs q=4, t=1/2
    s_pyth = Fraction(200, 10001)
    c_pyth = Fraction(9999, 10001)
    check(s_pyth * s_pyth + c_pyth * c_pyth == ONE, "Pythagorean triple 200^2 + 9999^2 = 10001^2")

    trace_margins: dict[int, Fraction] = {}
    for r_int in (9, 8):
        r_frac = Fraction(r_int, 1)
        # Validate underlying matrices A, B are exact rational SPD
        make_anti_aligned_2x2(r_frac, s_pyth, c_pyth)
        lam1_p2, lam2_p2 = anti_aligned_half_eigs_iv(r_frac ** 2, s_pyth, 100)
        lam1_p4, lam2_p4 = anti_aligned_half_eigs_iv(r_frac ** 4, s_pyth, 100)
        tr_m2_iv = iv_add(iv_nth_root(lam1_p2, 2, 100), iv_nth_root(lam2_p2, 2, 100))
        tr_m4_iv = iv_add(iv_nth_root(lam1_p4, 4, 100), iv_nth_root(lam2_p4, 4, 100))
        margin = tr_m2_iv.lo - tr_m4_iv.hi
        check(margin > Fraction(3, 10), f"Trace failure r_mat={r_int}: Tr(M_2) > Tr(M_4) by > 0.3")
        trace_margins[r_int] = margin

        # 5D: Lifted dimensions m = 3, 4, 5 via M_p^(m) = M_p^(2) (+) I_{m-2}
        for m in (3, 4, 5):
            pad = iv_const(Fraction(m - 2, 1))
            check(
                iv_add(tr_m2_iv, pad).lo > iv_add(tr_m4_iv, pad).hi,
                f"Lifted trace failure m={m}, r_mat={r_int}",
            )

    # 5C: Exact separating-interval certification of Frobenius (r=2) failure at p=4 vs q=8, t=1/2
    r_frob = Fraction(3, 1)
    make_anti_aligned_2x2(r_frob, s_pyth, c_pyth)
    check(r_frob ** 4 == Fraction(9, 1) ** 2 and r_frob ** 8 == Fraction(9, 1) ** 4, "exact power rescaling")
    lam1_f4, lam2_f4 = anti_aligned_half_eigs_iv(r_frob ** 4, s_pyth, 100)
    lam1_f8, lam2_f8 = anti_aligned_half_eigs_iv(r_frob ** 8, s_pyth, 100)
    # ||M_p||_2^2 = lam1(W_p)^{2/p} + lam2(W_p)^{2/p}
    frob_sq_p4 = iv_add(iv_nth_root(lam1_f4, 2, 100), iv_nth_root(lam2_f4, 2, 100))
    frob_sq_p8 = iv_add(iv_nth_root(lam1_f8, 4, 100), iv_nth_root(lam2_f8, 4, 100))
    check(
        frob_sq_p4.lo > frob_sq_p8.hi,
        "Frobenius (r=2) failure witness: ||M_4||_2^2 > ||M_8||_2^2",
    )


# ---------------------------------------------------------------------------
# Section 6: Self-AST hygiene audit
# ---------------------------------------------------------------------------


def verify_section_6_self_ast_audit() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=__file__)

    forbidden_calls = {"float", "complex", "sqrt", "log", "exp", "pow", "eval", "exec"}
    forbidden_div_names = {"__truediv__", "__rtruediv__", "__itruediv__", "truediv"}
    for node in ast.walk(tree):
        # Zero float/complex literals
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise RuntimeError(f"Forbidden float/complex constant at line {node.lineno}")
        # Zero assert statements
        if isinstance(node, ast.Assert):
            raise RuntimeError(f"Forbidden assert statement at line {node.lineno}")
        # Zero BinOp(Div) anywhere in script (all division goes through frac_div / Fraction constructor)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise RuntimeError(f"Forbidden '/' BinOp(Div) at line {node.lineno}")
        # Zero direct __truediv__ / truediv attribute or identifier usage
        if isinstance(node, ast.Attribute) and node.attr in forbidden_div_names:
            raise RuntimeError(f"Forbidden true-division attribute {node.attr} at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id in forbidden_div_names:
            raise RuntimeError(f"Forbidden true-division name {node.id} at line {node.lineno}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in forbidden_calls:
                    raise RuntimeError(f"Forbidden call {fname}() at line {node.lineno}")
                if fname == "zip":
                    has_strict_true = any(
                        kw.arg == "strict"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_strict_true:
                        raise RuntimeError(f"zip() without strict=True at line {node.lineno}")
                if fname == "check" and node.args:
                    first_arg = node.args[0]
                    if isinstance(first_arg, ast.Constant) and first_arg.value is True:
                        raise RuntimeError(f"Tautological check(True, ...) at line {node.lineno}")


def main() -> int:
    verify_section_0_negative_controls()
    ctx = verify_section_1_theorem_1()
    verify_section_2_theorem_2(ctx)
    verify_section_3_theorem_3()
    verify_section_4_theorem_4(ctx)
    verify_section_5_theorem_5(ctx)
    verify_section_6_self_ast_audit()
    print("ALL 7 SECTIONS PASSED (exact stdlib rational & interval verification complete).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
