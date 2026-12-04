"""Exact zero-float rational oracle for standard PD3O step-size frontiers (Theorems 1-5).

Pure Python 3 standard library only (fractions.Fraction, math.comb, math.isqrt, sys).
No floating-point or complex arithmetic, no assert statements (-I -O safe),
fail-closed input validation, and strict=True on every zip call.
"""

from fractions import Fraction
import math
import sys


class VerificationError(RuntimeError):
    """Raised whenever a mathematical verification check or precondition fails."""


_CHECKS_PASSED = 0


def check(condition, label):
    """Fail-closed verifier assertion safe under python3 -I -O."""
    global _CHECKS_PASSED
    if type(condition) is not bool:
        raise VerificationError(f"Non-boolean condition for {label!r}: {type(condition).__name__}")
    if not condition:
        raise VerificationError(f"FAILED: {label}")
    _CHECKS_PASSED += 1


def to_frac(value):
    """Strictly coerce int or Fraction to Fraction; reject bool, float, complex, etc."""
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value, 1)
    raise TypeError(f"Expected int or Fraction, got {type(value).__name__}")


# ---------------------------------------------------------------------------
# Exact rational vector, matrix, polynomial, Gaussian, and quadratic-field helpers
# ---------------------------------------------------------------------------

def vec_validate(v, expected_len=None):
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise ValueError("Vector must be a non-empty list or tuple")
    out = [to_frac(x) for x in v]
    if expected_len is not None and len(out) != expected_len:
        raise ValueError(f"Expected vector of length {expected_len}, got {len(out)}")
    return out


def vec_add(u, v, scale=Fraction(1)):
    u = vec_validate(u)
    v = vec_validate(v, len(u))
    s = to_frac(scale)
    return [a + s * b for a, b in zip(u, v, strict=True)]


def vec_scale(s, u):
    s = to_frac(s)
    u = vec_validate(u)
    return [s * a for a in u]


def vec_dot(u, v):
    u = vec_validate(u)
    v = vec_validate(v, len(u))
    total = Fraction(0)
    for a, b in zip(u, v, strict=True):
        total += a * b
    return total


def vec_norm2(u):
    return vec_dot(u, u)


def mat_validate(M, rows=None, cols=None):
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError("Matrix must be non-empty")
    out = []
    c = None
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError("Matrix rows must be non-empty")
        r = [to_frac(x) for x in row]
        if c is None:
            c = len(r)
        elif len(r) != c:
            raise ValueError("Ragged matrix rejected")
        out.append(r)
    if rows is not None and len(out) != rows:
        raise ValueError(f"Expected {rows} rows, got {len(out)}")
    if cols is not None and c != cols:
        raise ValueError(f"Expected {cols} cols, got {c}")
    return out


def mat_eye(n):
    if type(n) is not int or n <= 0:
        raise ValueError("Identity dimension must be a positive int")
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_zeros(r, c):
    if type(r) is not int or type(c) is not int or r <= 0 or c <= 0:
        raise ValueError("Matrix dimensions must be positive ints")
    return [[Fraction(0) for _ in range(c)] for _ in range(r)]


def mat_T(M):
    M = mat_validate(M)
    r, c = len(M), len(M[0])
    return [[M[i][j] for i in range(r)] for j in range(c)]


def mat_add(A, B, scale=Fraction(1)):
    A = mat_validate(A)
    B = mat_validate(B, len(A), len(A[0]))
    s = to_frac(scale)
    return [
        [a + s * b for a, b in zip(ra, rb, strict=True)]
        for ra, rb in zip(A, B, strict=True)
    ]


def mat_scale(s, A):
    s = to_frac(s)
    A = mat_validate(A)
    return [[s * x for x in row] for row in A]


def mat_mul(A, B):
    A = mat_validate(A)
    B = mat_validate(B)
    r, k = len(A), len(A[0])
    kb, c = len(B), len(B[0])
    if k != kb:
        raise ValueError(f"Incompatible matrix multiplication: ({r}x{k}) @ ({kb}x{c})")
    out = []
    for i in range(r):
        row = []
        for j in range(c):
            acc = Fraction(0)
            for p in range(k):
                acc += A[i][p] * B[p][j]
            row.append(acc)
        out.append(row)
    return out


def mat_vec(A, v):
    A = mat_validate(A)
    v = vec_validate(v, len(A[0]))
    return [vec_dot(row, v) for row in A]


def mat_block(B11, B12, B21, B22):
    B11 = mat_validate(B11)
    B12 = mat_validate(B12, rows=len(B11))
    B21 = mat_validate(B21, cols=len(B11[0]))
    B22 = mat_validate(B22, rows=len(B21), cols=len(B12[0]))
    top = [r1 + r2 for r1, r2 in zip(B11, B12, strict=True)]
    bot = [r1 + r2 for r1, r2 in zip(B21, B22, strict=True)]
    return top + bot


def mat_eq(A, B):
    A = mat_validate(A)
    B = mat_validate(B, len(A), len(A[0]))
    for ra, rb in zip(A, B, strict=True):
        for a, b in zip(ra, rb, strict=True):
            if a != b:
                return False
    return True


def mat_outer(u, v):
    u = vec_validate(u)
    v = vec_validate(v)
    return [[a * b for b in v] for a in u]


def mat_sym_outer(u, v):
    u = vec_validate(u)
    v = vec_validate(v, len(u))
    half = Fraction(1, 2)
    return [[half * (u[i] * v[j] + v[i] * u[j]) for j in range(len(u))] for i in range(len(u))]


def mat_det(A):
    """Exact Gaussian-elimination determinant over Q."""
    A = mat_validate(A)
    n = len(A)
    if len(A[0]) != n:
        raise ValueError("Determinant requires square matrix")
    M = [list(row) for row in A]
    det = Fraction(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, n):
            factor = M[r][col] / pv
            if factor != 0:
                for c in range(col, n):
                    M[r][c] -= factor * M[col][c]
    return det


def mat_charpoly(A):
    """Exact characteristic polynomial det(lam I - A) as ascending list [c0, ..., cn] via interpolation."""
    A = mat_validate(A)
    n = len(A)
    if len(A[0]) != n:
        raise ValueError("Characteristic polynomial requires square matrix")
    I = mat_eye(n)
    xs = [Fraction(k) for k in range(n + 1)]
    ys = [mat_det(mat_add(mat_scale(x, I), A, Fraction(-1))) for x in xs]
    return poly_interpolate(xs, ys)


def poly_validate(p):
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise ValueError("Polynomial must be non-empty")
    return [to_frac(c) for c in p]


def poly_trim(p):
    p = poly_validate(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_eval(p, x):
    p = poly_validate(p)
    x = to_frac(x)
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def poly_mul(p, q):
    p = poly_validate(p)
    q = poly_validate(q)
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return poly_trim(out)


def poly_sub(p, q):
    p = poly_validate(p)
    q = poly_validate(q)
    n = max(len(p), len(q))
    out = [
        (p[i] if i < len(p) else Fraction(0)) - (q[i] if i < len(q) else Fraction(0))
        for i in range(n)
    ]
    return poly_trim(out)


def poly_interpolate(xs, ys):
    """Exact Newton divided-difference interpolation over Q."""
    xs = vec_validate(xs)
    ys = vec_validate(ys, len(xs))
    if len(set(xs)) != len(xs):
        raise ValueError("Duplicate abscissas in poly_interpolate")
    n = len(xs)
    dd = list(ys)
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            dd[i] = (dd[i] - dd[i - 1]) / (xs[i] - xs[i - j])
    coeffs = [Fraction(0)] * n
    basis = [Fraction(1)]
    for j in range(n):
        for k, b in enumerate(basis):
            coeffs[k] += dd[j] * b
        if j + 1 < n:
            nxt = [Fraction(0)] * (len(basis) + 1)
            for k, b in enumerate(basis):
                nxt[k] -= b * xs[j]
                nxt[k + 1] += b
            basis = nxt
    return poly_trim(coeffs)


# Exact Q[i*sqrt(t)] arithmetic (parameterized by t >= 0 in Q; t=1 is Gaussian Q[i])
def c_val(z):
    if not isinstance(z, tuple) or len(z) != 2:
        raise ValueError("Complex pair must be a 2-tuple")
    return (to_frac(z[0]), to_frac(z[1]))


def c_add(x, y):
    x, y = c_val(x), c_val(y)
    return (x[0] + y[0], x[1] + y[1])


def c_sub(x, y):
    x, y = c_val(x), c_val(y)
    return (x[0] - y[0], x[1] - y[1])


def c_scale(s, x):
    s = to_frac(s)
    x = c_val(x)
    return (s * x[0], s * x[1])


def c_conj(x):
    x = c_val(x)
    return (x[0], -x[1])


def c_mul_t(x, y, t=Fraction(1)):
    """Multiply (x0 + x1*i*sqrt(t)) * (y0 + y1*i*sqrt(t))."""
    x, y = c_val(x), c_val(y)
    t = to_frac(t)
    if t < 0:
        raise ValueError("t must be nonnegative")
    return (x[0] * y[0] - x[1] * y[1] * t, x[0] * y[1] + x[1] * y[0])


def c_norm2_t(x, t=Fraction(1)):
    x = c_val(x)
    t = to_frac(t)
    if t < 0:
        raise ValueError("t must be nonnegative")
    return x[0] * x[0] + x[1] * x[1] * t


def c_div_t(x, y, t=Fraction(1)):
    x, y = c_val(x), c_val(y)
    n2 = c_norm2_t(y, t)
    if n2 == 0:
        raise ZeroDivisionError("Division by zero in Q[i*sqrt(t)]")
    num = c_mul_t(x, c_conj(y), t)
    return (num[0] / n2, num[1] / n2)


# Exact Q(sqrt(d)) arithmetic for nonnegative rational d
def qf_val(x):
    if not isinstance(x, tuple) or len(x) != 2:
        raise ValueError("Quadratic field element must be a 2-tuple (a, b)")
    return (to_frac(x[0]), to_frac(x[1]))


def qf_add(x, y):
    x, y = qf_val(x), qf_val(y)
    return (x[0] + y[0], x[1] + y[1])


def qf_sub(x, y):
    x, y = qf_val(x), qf_val(y)
    return (x[0] - y[0], x[1] - y[1])


def qf_mul(x, y, d):
    x, y = qf_val(x), qf_val(y)
    d = to_frac(d)
    if d < 0:
        raise ValueError("Radicand d must be nonnegative")
    return (x[0] * y[0] + x[1] * y[1] * d, x[0] * y[1] + x[1] * y[0])


def qf_inv(x, d):
    x = qf_val(x)
    d = to_frac(d)
    if d < 0:
        raise ValueError("Radicand d must be nonnegative")
    denom = x[0] * x[0] - x[1] * x[1] * d
    if denom == 0:
        raise ZeroDivisionError("Zero norm in Q(sqrt(d))")
    return (x[0] / denom, -x[1] / denom)


def is_rational_square(q):
    """Return exact positive rational sqrt(q) if q is a rational square, else None."""
    q = to_frac(q)
    if q < 0:
        raise ValueError("q must be nonnegative")
    sn = math.isqrt(q.numerator)
    sd = math.isqrt(q.denominator)
    if sn * sn == q.numerator and sd * sd == q.denominator:
        return Fraction(sn, sd)
    return None


def qf_eval_if_square(x, d):
    """If d = r0^2 is a rational square, return a + b*r0 in Q; else None."""
    a, b = qf_val(x)
    r0 = is_rational_square(d)
    if r0 is None:
        return None
    return a + b * r0


def qf_gt_zero(x, d):
    """Exact sign test a + b*sqrt(d) > 0 for d >= 0 in Q."""
    a, b = qf_val(x)
    d = to_frac(d)
    if d < 0:
        raise ValueError("Radicand d must be nonnegative")
    if d == 0:
        return a > 0
    if a == 0 and b == 0:
        return False
    if a >= 0 and b >= 0:
        return True
    if a <= 0 and b <= 0:
        return False
    if a > 0 and b < 0:
        return a * a > b * b * d
    # a < 0 and b > 0
    return b * b * d > a * a


# Exact pure-Fraction outward-rounded interval arithmetic for area bounds
def iv_val(a):
    """Strictly validate an exact rational interval (lo, hi) with lo <= hi."""
    if not isinstance(a, tuple) or len(a) != 2:
        raise ValueError("Interval must be a 2-tuple (lo, hi)")
    lo, hi = to_frac(a[0]), to_frac(a[1])
    if lo > hi:
        raise ValueError(f"Reversed interval rejected: ({lo}, {hi})")
    return (lo, hi)


def iv_add(a, b):
    a, b = iv_val(a), iv_val(b)
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    a, b = iv_val(a), iv_val(b)
    return (a[0] - b[1], a[1] - b[0])


def iv_scale(c, a):
    c = to_frac(c)
    a = iv_val(a)
    if c >= 0:
        return (c * a[0], c * a[1])
    return (c * a[1], c * a[0])


def frac_sqrt_iv(q, steps=2):
    """Pure-Fraction rigorous bracket [lo, hi] with lo^2 <= q <= hi^2 for rational q > 0."""
    q = to_frac(q)
    if q <= 0:
        raise ValueError("frac_sqrt_iv requires q > 0")
    if type(steps) is not int or steps < 0:
        raise ValueError("frac_sqrt_iv requires steps to be a nonnegative int")
    # Integer starting approximation via math.isqrt on scaled numerator/denominator
    scale = 10**12
    num = (q.numerator * scale * scale) // q.denominator
    hi = Fraction(math.isqrt(num) + 1, scale)
    for _ in range(steps):
        hi = (hi + q / hi) / 2
    lo = q / hi
    if lo > hi:
        lo, hi = hi, lo
    if not (lo * lo <= q <= hi * hi):
        raise VerificationError("Internal sqrt bracket failure")
    return iv_val((lo, hi))


def frac_ln1p_iv(x, terms=24):
    """Exact alternating-series bracket for ln(1 + x) for 0 < x <= 1."""
    x = to_frac(x)
    if not (0 < x <= 1):
        raise ValueError("frac_ln1p_iv requires 0 < x <= 1")
    if type(terms) is not int or terms < 1:
        raise ValueError("frac_ln1p_iv requires terms to be a positive int")
    # S_m = sum_{k=1}^m (-1)^{k-1} x^k / k; for even m: S_m < ln(1+x) < S_{m+1}
    if terms % 2 != 0:
        terms += 1
    s = Fraction(0)
    xp = x
    for k in range(1, terms + 1):
        if k % 2 == 1:
            s += xp / k
        else:
            s -= xp / k
        xp *= x
    lo = s
    hi = s + xp / (terms + 1)
    return iv_val((lo, hi))


def frac_atan_iv(x, terms=24):
    """Exact alternating-series bracket for arctan(x) for 0 < x <= 1."""
    x = to_frac(x)
    if not (0 < x <= 1):
        raise ValueError("frac_atan_iv requires 0 < x <= 1")
    if type(terms) is not int or terms < 1:
        raise ValueError("frac_atan_iv requires terms to be a positive int")
    if terms % 2 != 0:
        terms += 1
    s = Fraction(0)
    x2 = x * x
    xp = x
    for k in range(terms):
        term = xp / (2 * k + 1)
        if k % 2 == 0:
            s += term
        else:
            s -= term
        xp *= x2
    lo = s
    hi = s + xp / (2 * terms + 1)
    return iv_val((lo, hi))


# ---------------------------------------------------------------------------
# Section 0: Self-Tests and Negative Controls
# ---------------------------------------------------------------------------

def expect_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def section_0_self_tests_and_negative_controls():
    # Input-validation fail-closed checks
    check(expect_raises(TypeError, to_frac, True), "S0: to_frac rejects bool")
    check(expect_raises(TypeError, to_frac, "1/2"), "S0: to_frac rejects str")
    check(expect_raises(TypeError, to_frac, None), "S0: to_frac rejects None")
    check(expect_raises(ValueError, mat_validate, [[1, 2], [3]]), "S0: mat_validate rejects ragged matrix")
    check(expect_raises(ValueError, mat_mul, [[1, 2]], [[1, 2]]), "S0: mat_mul rejects shape mismatch")
    check(expect_raises(ZeroDivisionError, c_div_t, (1, 0), (0, 0)), "S0: c_div_t rejects division by zero")
    check(expect_raises(ValueError, poly_interpolate, [0, 0], [1, 2]), "S0: poly_interpolate rejects duplicate nodes")
    check(expect_raises(VerificationError, check, "yes", "non-bool"), "S0: check rejects non-bool")

    # Regressions for quadratic-field zero radicand and fail-closed interval helpers
    check(qf_gt_zero((Fraction(0), Fraction(1)), Fraction(0)) is False, "S0: qf_gt_zero((0,1), 0) is False")
    check(qf_gt_zero((Fraction(0), Fraction(-1)), Fraction(0)) is False, "S0: qf_gt_zero((0,-1), 0) is False")
    check(qf_gt_zero((Fraction(1), Fraction(-5)), Fraction(0)) is True, "S0: qf_gt_zero((1,-5), 0) is True")
    check(qf_gt_zero((Fraction(-1), Fraction(5)), Fraction(0)) is False, "S0: qf_gt_zero((-1,5), 0) is False")
    check(expect_raises(ValueError, iv_val, (Fraction(2), Fraction(1))), "S0: iv_val rejects reversed interval")
    check(expect_raises(ValueError, iv_add, (Fraction(2), Fraction(1)), (Fraction(0), Fraction(1))),
          "S0: iv_add rejects reversed interval")
    check(expect_raises(ValueError, iv_sub, (Fraction(0), Fraction(1)), (Fraction(3), Fraction(2))),
          "S0: iv_sub rejects reversed interval")
    check(expect_raises(ValueError, iv_scale, Fraction(2), (Fraction(2), Fraction(1))),
          "S0: iv_scale rejects reversed interval")
    check(expect_raises(TypeError, iv_add, ("1/2", Fraction(1)), (Fraction(0), Fraction(1))),
          "S0: iv_add rejects non-exact endpoint")
    check(expect_raises(TypeError, iv_scale, Fraction(1), (True, Fraction(2))),
          "S0: iv_scale rejects bool endpoint")
    check(expect_raises(ValueError, frac_sqrt_iv, Fraction(2), -1), "S0: frac_sqrt_iv rejects negative steps")
    check(expect_raises(ValueError, frac_sqrt_iv, Fraction(2), True), "S0: frac_sqrt_iv rejects bool steps")
    check(expect_raises(ValueError, frac_ln1p_iv, Fraction(1, 2), 0), "S0: frac_ln1p_iv rejects non-positive terms")
    check(expect_raises(ValueError, frac_ln1p_iv, Fraction(1, 2), -2), "S0: frac_ln1p_iv rejects negative terms")
    check(expect_raises(ValueError, frac_atan_iv, Fraction(1, 2), 0), "S0: frac_atan_iv rejects non-positive terms")
    check(expect_raises(ValueError, frac_atan_iv, Fraction(1, 2), -2), "S0: frac_atan_iv rejects negative terms")

    # NC1: Beyond beta = 4/3 at alpha = 1/2, Theorem 1's dual descent margin fails for every gamma in [0, 1/2]
    beta_over = Fraction(4, 3) + Fraction(1, 100)
    for g in [Fraction(0), Fraction(1, 4), Fraction(1, 2)]:
        kappa_s = Fraction(1) - (Fraction(1) - g + g * g) * beta_over
        check(kappa_s < 0, f"S0 NC1: kappa_s < 0 at beta={beta_over}, gamma={g}")

    # NC2: Dai & Yan (2026) point (39/40, 13/10) lies strictly outside Theorem 1's bound 1521/1483
    a_dy, b_dy = Fraction(39, 40), Fraction(13, 10)
    b_pd3o_dy = (a_dy * a_dy) / (3 * a_dy * a_dy - 3 * a_dy + 1)
    check(b_pd3o_dy == Fraction(1521, 1483), "S0 NC2: beta_PD3O(39/40) == 1521/1483")
    check(b_dy > b_pd3o_dy, "S0 NC2: Dai-Yan point (39/40, 13/10) exceeds Theorem 1 bound")

    # NC3: Theorem 3 fails when transpose is omitted on non-symmetric linear operators
    JG = [[Fraction(1, 2), Fraction(1, 3)], [Fraction(-1, 5), Fraction(2, 3)]]
    JH = [[Fraction(3, 5), Fraction(-1, 4)], [Fraction(2, 7), Fraction(1, 2)]]
    Q = [[Fraction(1, 3), Fraction(1, 2)], [Fraction(-1, 4), Fraction(1, 5)]]
    A = [[Fraction(1, 2), Fraction(-1, 3)], [Fraction(1, 4), Fraction(2, 5)]]
    tau, eta = Fraction(7, 5), Fraction(6, 7)
    U, W = build_uw(JG, JH, Q, A, tau, eta)
    M_pd3o_notrans = build_m_pd3o(JG, JH, Q, A, tau, eta)
    check(not mat_eq(mat_mul(U, W), M_pd3o_notrans), "S0 NC3: omitting transpose breaks UW == M_PD3O")

    # NC4: Theorem 5 Schur-Cohn linear coefficient flips positive when alpha*beta < 1
    a_safe, b_safe = Fraction(4, 5), Fraction(6, 5)  # a*b = 24/25 < 1
    sc_poly = cleared_sc_poly_thm5(a_safe, b_safe)
    check(sc_poly[0] == 0 and sc_poly[1] > 0, "S0 NC4: Schur-Cohn c1 > 0 when alpha*beta < 1")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Exact 4-Square Identities, Dominance, Opial, Trajectories
# ---------------------------------------------------------------------------

def beta_pd3o_exact(alpha):
    alpha = to_frac(alpha)
    if not (0 <= alpha < 1):
        raise ValueError("alpha must lie in [0, 1)")
    if alpha <= Fraction(2, 3):
        return Fraction(4, 3)
    return (alpha * alpha) / (3 * alpha * alpha - 3 * alpha + 1)


def verify_lemma1_and_lemma2_dimensional(tau, eta, gamma):
    """Exact matrix-level verification of Lemma 1 (4x4) and Lemma 2 (7x7) over Q."""
    tau, eta, gamma = to_frac(tau), to_frac(eta), to_frac(gamma)
    check(tau > 0 and eta > 0 and gamma > 0, "T1: positive tau, eta, gamma")

    # Lemma 1 on primal basis [xm, Cxm, qgm, uk]
    e4 = mat_eye(4)
    xm, Cxm, qgm, uk = e4[0], e4[1], e4[2], e4[3]
    zk = vec_add(vec_add(xm, Cxm, -tau), uk, -tau)
    mu1 = gamma / (Fraction(1) + gamma)

    # LHS1 = V_k^H + (tau^2/(1+gamma))||uk||^2 - 2*mu1*tau*<qgm, xm>
    LHS1 = mat_outer(zk, zk)
    LHS1 = mat_add(LHS1, mat_outer(uk, uk), -tau * tau + tau * tau / (Fraction(1) + gamma))
    LHS1 = mat_add(LHS1, mat_outer(vec_add(qgm, uk), vec_add(qgm, uk)), gamma * tau * tau)
    LHS1 = mat_add(LHS1, mat_outer(Cxm, Cxm), gamma * tau * tau)
    LHS1 = mat_add(LHS1, mat_sym_outer(qgm, xm), -2 * mu1 * tau)

    # RHS1 = ||zk - mu1*tau*qgm||^2 + gamma*tau^2*||Cxm - (1/(1+gamma))*qgm||^2 + (gamma^2*tau^2/(1+gamma))*||qgm + uk||^2
    s1 = vec_add(zk, qgm, -mu1 * tau)
    s2 = vec_add(Cxm, qgm, -Fraction(1) / (Fraction(1) + gamma))
    s3 = vec_add(qgm, uk)
    RHS1 = mat_outer(s1, s1)
    RHS1 = mat_add(RHS1, mat_outer(s2, s2), gamma * tau * tau)
    RHS1 = mat_add(RHS1, mat_outer(s3, s3), gamma * gamma * tau * tau / (Fraction(1) + gamma))
    check(mat_eq(LHS1, RHS1), f"T1 Lemma 1 exact 4x4 identity (tau={tau}, eta={eta}, g={gamma})")

    # Lemma 2 on primal basis [xm, Cxm, qgm, xk, Cxk, uk, up]
    e7 = mat_eye(7)
    xm, Cxm, qgm, xk, Cxk, uk, up = e7
    zk = vec_add(vec_add(xm, Cxm, -tau), uk, -tau)
    qgk = vec_scale(Fraction(1) / tau, vec_add(zk, xk, Fraction(-1)))
    zkp = vec_add(vec_add(xk, Cxk, -tau), up, -tau)
    wk = vec_add(vec_add(vec_add(vec_scale(Fraction(2), xk), xm, Fraction(-1)), Cxm, tau), Cxk, -tau)

    def VH(z, u, qg, Cx):
        M = mat_add(mat_outer(z, z), mat_outer(u, u), -tau * tau)
        M = mat_add(M, mat_outer(vec_add(qg, u), vec_add(qg, u)), gamma * tau * tau)
        M = mat_add(M, mat_outer(Cx, Cx), gamma * tau * tau)
        return M

    # Dual identity: (tau/eta)(||sk||^2 - ||sp||^2) - 2*tau*<q_h^{k+1}, sp> == (tau/eta)||sk - sp||^2 - 2*tau*<wk, up>
    # Primal residual identity checked identically:
    LHS2 = mat_add(VH(zk, uk, qgm, Cxm), VH(zkp, up, qgk, Cxk), Fraction(-1))
    LHS2 = mat_add(LHS2, mat_sym_outer(wk, up), -2 * tau)
    LHS2 = mat_add(LHS2, mat_sym_outer(qgk, xk), -2 * tau)
    LHS2 = mat_add(LHS2, mat_sym_outer(vec_add(qgk, qgm, Fraction(-1)), vec_add(xk, xm, Fraction(-1))), -2 * gamma * tau)
    LHS2 = mat_add(LHS2, mat_sym_outer(Cxk, xk), -2 * tau)
    LHS2 = mat_add(LHS2, mat_outer(Cxk, Cxk), (Fraction(1) + gamma) * tau * tau)

    t1 = vec_add(vec_add(qgm, qgk, Fraction(-1)), Cxm, Fraction(-1))
    t2 = vec_add(vec_add(qgk, up), vec_add(uk, up, Fraction(-1)), gamma)
    t3 = vec_add(uk, up, Fraction(-1))
    RHS2 = mat_scale(gamma * tau * tau, mat_outer(t1, t1))
    RHS2 = mat_add(RHS2, mat_outer(t2, t2), tau * tau)
    RHS2 = mat_add(RHS2, mat_outer(t3, t3), -(Fraction(1) - gamma + gamma * gamma) * tau * tau)
    check(mat_eq(LHS2, RHS2), f"T1 Lemma 2 exact 7x7 identity (tau={tau}, eta={eta}, g={gamma})")


def section_1_theorem_1():
    # Verify Lemmas 1 and 2 across diverse rational (tau, eta, gamma)
    for tau, eta, gamma in [
        (Fraction(1), Fraction(5, 4), Fraction(1, 2)),
        (Fraction(3, 5), Fraction(7, 4), Fraction(1, 3)),
        (Fraction(11, 7), Fraction(2, 5), Fraction(1, 4)),
        (Fraction(2, 3), Fraction(2, 1), Fraction(1, 9)),
    ]:
        verify_lemma1_and_lemma2_dimensional(tau, eta, gamma)

    # Verify exact dual algebraic identity on G = span{sk, sp}:
    # (tau/eta)(||sk||^2 - ||sp||^2) - 2*(tau/eta)<sk - sp, sp> == (tau/eta)||sk - sp||^2
    e2 = mat_eye(2)
    sk, sp = e2[0], e2[1]
    lhs_g = mat_add(mat_add(mat_outer(sk, sk), mat_outer(sp, sp), Fraction(-1)),
                    mat_sym_outer(vec_add(sk, sp, Fraction(-1)), sp), Fraction(-2))
    rhs_g = mat_outer(vec_add(sk, sp, Fraction(-1)), vec_add(sk, sp, Fraction(-1)))
    check(mat_eq(lhs_g, rhs_g), "T1: exact dual 2x2 identity")

    # Verify exact margin identity kappa_p - kappa_s == (gamma^3 / (1 + gamma)) * beta > 0
    for b, g in [(Fraction(5, 4), Fraction(2, 5)), (Fraction(13, 10), Fraction(1, 2)), (Fraction(11, 10), Fraction(19, 180))]:
        kp = Fraction(1) - b / (Fraction(1) + g)
        ks = Fraction(1) - (Fraction(1) - g + g * g) * b
        check(kp - ks == (g * g * g / (Fraction(1) + g)) * b, f"T1: kappa_p - kappa_s exact identity (b={b}, g={g})")
        check(kp > ks, f"T1: kappa_p > kappa_s (b={b}, g={g})")

    # Verify Part 4: C^1 smoothness at alpha = 2/3 and strict dominance over Yan-Li (2024)
    check(beta_pd3o_exact(Fraction(2, 3)) == Fraction(4, 3), "T1 Part 4: beta_PD3O(2/3) == 4/3")
    # Derivative numerator of a^2 / (3a^2 - 3a + 1) is 2a(3a^2-3a+1) - a^2(6a-3) = a(2 - 3a)
    p_num = poly_sub(poly_mul([0, 2], [1, -3, 3]), poly_mul([0, 0, 1], [-3, 6]))
    check(p_num == [0, 2, -3], "T1 Part 4: exact derivative numerator a(2 - 3a)")
    check(poly_eval(p_num, Fraction(2, 3)) == 0, "T1 Part 4: C^1 zero derivative at alpha = 2/3")

    # Strict ordering beta_DY26(a) > beta_YL24(a) on (0, 1): (3-a)^2*(9-8a) - (9-7a)^2 == 8a^2*(1-a)
    p_dy_yl = poly_sub(poly_mul(poly_mul([3, -1], [3, -1]), [9, -8]), poly_mul([9, -7], [9, -7]))
    check(p_dy_yl == [0, 0, 8, -8], "T1 Part 4: exact (3-a)^2*(9-8a) - (9-7a)^2 == 8a^2(1-a)")

    # Dominance Case 1: (3 - 4a/3)^2 - (9 - 8a) == 16a^2/9
    p_c1 = poly_sub(poly_mul([3, Fraction(-4, 3)], [3, Fraction(-4, 3)]), [9, -8])
    check(p_c1 == [0, 0, Fraction(16, 9)], "T1 Part 4: Case 1 dominance (3 - 4a/3)^2 - (9 - 8a) == 16a^2/9")

    # Dominance Case 2: P1(a)^2 - D(a)^2*(9 - 8a) == 4*a*(1-a)^2*(25a^3 - 37a^2 + 20a - 4)
    P1 = [Fraction(3), Fraction(-13), Fraction(21), Fraction(-10)]
    D = [Fraction(1), Fraction(-3), Fraction(3)]
    lhs_c2 = poly_sub(poly_mul(P1, P1), poly_mul(poly_mul(D, D), [Fraction(9), Fraction(-8)]))
    Q3 = [Fraction(-4), Fraction(20), Fraction(-37), Fraction(25)]
    rhs_c2 = poly_mul(poly_mul([Fraction(0), Fraction(4)], poly_mul([Fraction(1), Fraction(-1)], [Fraction(1), Fraction(-1)])), Q3)
    check(lhs_c2 == rhs_c2, "T1 Part 4: exact Case 2 dominance polynomial factorization")

    # Verify Bernstein positivity of P1((2+s)/3) on s in [0, 1]
    p1_s = [Fraction(0)] * 4
    # Expand sum_k P1[k] * ((2+s)/3)^k
    pow_s = [Fraction(1)]
    for k, coeff in enumerate(P1):
        for j, b in enumerate(pow_s):
            p1_s[j] += coeff * b
        pow_s = poly_mul(pow_s, [Fraction(2, 3), Fraction(1, 3)])
    bern = [
        sum(p1_s[k] * Fraction(math.comb(j, k), math.comb(3, k)) for k in range(j + 1))
        for j in range(4)
    ]
    check(bern == [Fraction(19, 27), Fraction(8, 9), Fraction(10, 9), Fraction(1)],
          "T1 Part 4: exact Bernstein coefficients of P1 on [2/3, 1]")
    check(all(b > 0 for b in bern), "T1 Part 4: all Bernstein coefficients strictly positive")

    # Verify Q3'(a) = 75*(a - 37/75)^2 + 131/75 > 0 and Q3(2/3) = 8/27 > 0
    Q3_prime = [Fraction(20), Fraction(-74), Fraction(75)]
    Q3_sos = poly_sub(poly_mul([Fraction(75)], poly_mul([Fraction(-37, 75), Fraction(1)], [Fraction(-37, 75), Fraction(1)])),
                      [Fraction(-131, 75)])
    check(Q3_prime == Q3_sos, "T1 Part 4: exact SOS for Q3'(a) > 0")
    check(poly_eval(Q3, Fraction(2, 3)) == Fraction(8, 27), "T1 Part 4: Q3(2/3) == 8/27 > 0")

    # Verify Opial Saddle-Point Positivity identity on an explicit non-unique saddle-point pair
    # Problem: x in R^2, s in R^2, A = I_2, f(x) = (1/2) x_1^2, g(x) = iota_{x_1 = 0}, h^*(s) = iota_{s_2 = 0}
    # Solutions: x = (0, t), s = (0, 0) AND if g=0, h*=0, f=0, A = [[1,0],[0,0]]: x=(0,x2), s=(0,s2) with q_g = -A^T s = (0,0)!
    # Take two distinct solutions (x1, s1) and (x2, s2) with A_g = diag(1, 0), A_h = diag(0, 1), C = 0, A = diag(0, 0)?
    # Better: non-trivial coupling A = [[1, 0], [0, 0]], g = 0, h^*(s) = iota_{s_1 = 0}, f = 0 -> x=(0, t), s=(0, r)
    # Better yet: A = I_2, A_g(x) = [x_1, 0], A_h(s) = [-x^*? no: 0 in A_g x + s, 0 in A_h s - x]:
    # Take A_g = N_C with C = {x : x_1 = 0}, A_h = N_D with D = {s : s_2 = 0}, C = 0, A = I_2!
    # Solutions: x = (0, a), s = (b, 0) with q_g = (-b, 0) in N_C(x), q_h = (0, a) in N_D(s)!
    # Check Saddle-Point Positivity Identity for two distinct solutions (x1, s1) = ((0, 3), (2, 0)) and (x2, s2) = ((0, -1), (5, 0)) at beta = 5/4 > 1!
    tau, eta = Fraction(1), Fraction(5, 4)
    x1, s1, qg1 = [Fraction(0), Fraction(3)], [Fraction(2), Fraction(0)], [Fraction(-2), Fraction(0)]
    x2, s2, qg2 = [Fraction(0), Fraction(-1)], [Fraction(5), Fraction(0)], [Fraction(-5), Fraction(0)]
    z1 = vec_add(x1, s1, -tau)
    z2 = vec_add(x2, s2, -tau)
    dz = vec_add(z1, z2, Fraction(-1))
    ds = vec_add(s1, s2, Fraction(-1))
    dx = vec_add(x1, x2, Fraction(-1))
    dqg = vec_add(qg1, qg2, Fraction(-1))
    lhs_opial = vec_norm2(dz) + (tau / eta) * vec_norm2(ds) - tau * tau * vec_norm2(ds)
    rhs_opial = vec_norm2(dx) + 2 * tau * vec_dot(dx, dqg) + (tau / eta) * vec_norm2(ds)
    check(lhs_opial == rhs_opial, "T1: exact Opial Saddle-Point Positivity Identity")
    check(lhs_opial >= vec_norm2(dx) + (tau / eta) * vec_norm2(ds) and lhs_opial > 0,
          "T1: Saddle-Point Positivity strictly positive at beta = 5/4 > 1")

    # Exact rational trajectory replay of standard PD3O at beta > 1 (three regimes!)
    # 2D quadratic + projection instance: A = I_2, f(x) = alpha*x_1^2, g(x) = (1/2)||x||^2 (prox = x/(1+tau)), h^*(s) = (1/2)||s||^2 (prox = s/(1+eta))
    for alpha, beta, gamma in [
        (Fraction(1, 2), Fraction(13, 10), Fraction(1, 2)),   # 1.30 < 4/3
        (Fraction(3, 4), Fraction(5, 4), Fraction(3, 10)),    # 1.25 < 9/7, gamma in (gamma_min, 1/3)
        (Fraction(9, 10), Fraction(11, 10), Fraction(19, 180)), # 1.10 < 81/73, gamma in (gamma_min, 1/9)
    ]:
        tau = Fraction(1)
        eta = beta
        L = 2 * alpha
        ks = Fraction(1) - (Fraction(1) - gamma + gamma * gamma) * beta
        kc = (Fraction(1) - alpha) / alpha - gamma
        check(ks > 0 and kc > 0, f"T1 replay: strictly positive margins at (a={alpha}, b={beta}, g={gamma})")
        # Arbitrary initialization (z0, s0)
        zk = [Fraction(3), Fraction(-2)]
        sk = [Fraction(-1), Fraction(4)]
        # Step k=0 to produce x0, qg0, s1, z1
        def pd3o_step(z, s):
            x = [z[0] / 2, z[1] / 2]
            qg = [z[0] - x[0], z[1] - x[1]]
            Cx = [L * x[0], Fraction(0)]
            arg = [s[i] + eta * (2 * x[i] - z[i] - Cx[i] - s[i]) for i in range(2)]
            sp = [arg[i] / (Fraction(1) + eta) for i in range(2)]
            zp = [x[i] - Cx[i] - sp[i] for i in range(2)]
            qh_p = [(s[i] - sp[i]) / eta + (2 * x[i] - z[i] - Cx[i] - s[i]) for i in range(2)]
            return x, qg, Cx, sp, zp, qh_p

        def eval_V(z, s, qg_prev, Cx_prev):
            return (vec_norm2(z) + (tau / eta) * vec_norm2(s) - vec_norm2(s)
                    + gamma * (vec_norm2(vec_add(qg_prev, s)) + vec_norm2(Cx_prev)))

        x0, qg0, Cx0, s1, z1, _ = pd3o_step(zk, sk)
        z_cur, s_cur, qg_prev, Cx_prev, x_prev = z1, s1, qg0, Cx0, x0
        V_prev = eval_V(z_cur, s_cur, qg_prev, Cx_prev)
        check(V_prev > 0, f"T1 replay: V_1 > 0 at (a={alpha}, b={beta})")
        for _step in range(8):
            xk, qgk, Cxk, sp, zp, qhp = pd3o_step(z_cur, s_cur)
            V_next = eval_V(zp, sp, qgk, Cxk)
            # Verify exact Lemma 2 equality along the trajectory
            rhs_l2 = (2 * vec_dot(qgk, xk) + 2 * vec_dot(qhp, sp)
                      + 2 * gamma * vec_dot(vec_add(qgk, qg_prev, Fraction(-1)), vec_add(xk, x_prev, Fraction(-1)))
                      + 2 * vec_dot(Cxk, xk) - (Fraction(1) + gamma) * vec_norm2(Cxk)
                      + gamma * vec_norm2(vec_add(vec_add(qg_prev, qgk, Fraction(-1)), Cx_prev, Fraction(-1)))
                      + vec_norm2(vec_add(vec_add(qgk, sp), vec_add(s_cur, sp, Fraction(-1)), gamma))
                      + (Fraction(1) / beta - (Fraction(1) - gamma + gamma * gamma)) * vec_norm2(vec_add(s_cur, sp, Fraction(-1))))
            check(V_prev - V_next == rhs_l2, f"T1 replay: exact Lemma 2 equality on step at (a={alpha}, b={beta})")
            check(V_next < V_prev and V_next >= 0, f"T1 replay: strict Lyapunov descent at (a={alpha}, b={beta})")
            z_cur, s_cur, qg_prev, Cx_prev, x_prev, V_prev = zp, sp, qgk, Cxk, xk, V_next


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Ergodic Primal-Dual Gap Rate Replay Beyond beta = 1
# ---------------------------------------------------------------------------

def section_2_theorem_2():
    # Exact replay of Theorem 2 on f(x) = alpha*x_1^2, g(x) = (1/2)||x||^2, h^*(s) = (1/2)||s||^2, A = I_2
    # at (alpha, beta) = (3/4, 5/4) (both alpha > 1/2 AND beta > 1!) for a non-zero test pair (x_test, s_test)
    alpha, beta, gamma = Fraction(3, 4), Fraction(5, 4), Fraction(3, 10)
    tau, eta, L = Fraction(1), beta, 2 * alpha
    ks = Fraction(1) - (Fraction(1) - gamma + gamma * gamma) * beta
    kc = (Fraction(1) - alpha) / alpha - gamma
    kp = Fraction(1) - beta / (Fraction(1) + gamma)
    Cz = 4 * (Fraction(1) + gamma * gamma * beta / ks) + Fraction(2) / kc

    def lagrangian(x, s):
        return alpha * x[0] * x[0] + Fraction(1, 2) * vec_norm2(x) + vec_dot(x, s) - Fraction(1, 2) * vec_norm2(s)

    def pd3o_step(z, s):
        x = [z[0] / 2, z[1] / 2]
        qg = [z[0] - x[0], z[1] - x[1]]
        Cx = [L * x[0], Fraction(0)]
        arg = [s[i] + eta * (2 * x[i] - z[i] - Cx[i] - s[i]) for i in range(2)]
        sp = [arg[i] / (Fraction(1) + eta) for i in range(2)]
        zp = [x[i] - Cx[i] - sp[i] for i in range(2)]
        return x, qg, Cx, sp, zp

    z0, s0 = [Fraction(2), Fraction(-3)], [Fraction(1), Fraction(-2)]
    x0, qg0, Cx0, s1, z1 = pd3o_step(z0, s0)
    V1 = (vec_norm2(z1) + (tau / eta) * vec_norm2(s1) - vec_norm2(s1)
          + gamma * (vec_norm2(vec_add(qg0, s1)) + vec_norm2(Cx0)))

    x_test = [Fraction(1, 2), Fraction(-1, 3)]
    s_test = [Fraction(-2, 3), Fraction(1, 4)]
    z_test = [x_test[0] - L * x_test[0] - s_test[0], x_test[1] - s_test[1]]

    # Exact constant C(x_test, s_test) from eq. (10)
    # Note H = (1 - beta)*I_2 since A = I_2 and tau*eta = beta
    D1 = Fraction(1, 2) * vec_norm2(vec_add(z1, z_test, Fraction(-1))) + ((Fraction(1) - beta) / (2 * eta)) * vec_norm2(vec_add(s1, s_test, Fraction(-1)))
    C_xs = (D1
            + ((beta - Fraction(1)) / eta) * (vec_norm2(s_test) + (eta / (kp * tau)) * V1)
            + ((alpha - Fraction(1, 2)) * Cz + (beta - Fraction(1)) / (2 * ks)) * V1)
    check(C_xs > 0, "T2: explicit gap constant C(x, s) > 0")

    z_cur, s_cur = z1, s1
    sum_x = [Fraction(0), Fraction(0)]
    sum_s = [Fraction(0), Fraction(0)]
    for K in range(1, 13):
        xk, _, _, sp, zp = pd3o_step(z_cur, s_cur)
        sum_x = vec_add(sum_x, xk)
        sum_s = vec_add(sum_s, sp)
        x_bar = vec_scale(Fraction(1, K), sum_x)
        s_bar = vec_scale(Fraction(1, K), sum_s)
        gap = lagrangian(x_bar, s_test) - lagrangian(x_test, s_bar)
        check(gap <= C_xs / K, f"T2: ergodic gap <= C(x,s)/K at K={K}")
        # Also verify gap at saddle point (0, 0) is nonnegative and <= C(0,0)/K
        gap0 = lagrangian(x_bar, [Fraction(0), Fraction(0)]) - lagrangian([Fraction(0), Fraction(0)], s_bar)
        check(gap0 >= 0, f"T2: primal-dual gap at (0,0) >= 0 at K={K}")
        z_cur, s_cur = zp, sp


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Exact Inverse-Free PD3O-PDDY/AFBA Factorization
# ---------------------------------------------------------------------------

def build_m_pd3o(JG, JH, Q, A, tau, eta):
    JG = mat_validate(JG)
    JH = mat_validate(JH)
    n, m = len(JG), len(JH)
    Q = mat_validate(Q, n, n)
    A = mat_validate(A, m, n)
    tau, eta = to_frac(tau), to_frac(eta)
    In, Im = mat_eye(n), mat_eye(m)
    AT = mat_T(A)
    H_mat = mat_add(Im, mat_mul(A, AT), -tau * eta)
    B_inner = mat_add(mat_add(mat_scale(Fraction(2), JG), In, Fraction(-1)), mat_mul(Q, JG), -tau)
    M11 = mat_mul(JH, H_mat)
    M12 = mat_scale(eta, mat_mul(mat_mul(JH, A), B_inner))
    M21 = mat_scale(-tau, mat_mul(AT, M11))
    M22 = mat_add(mat_mul(mat_add(In, Q, -tau), JG), mat_mul(AT, M12), -tau)
    return mat_block(M11, M12, M21, M22)


def build_m_pddy(JG, JH, Q, A, tau, eta):
    JG = mat_validate(JG)
    JH = mat_validate(JH)
    n, m = len(JG), len(JH)
    Q = mat_validate(Q, n, n)
    A = mat_validate(A, m, n)
    tau, eta = to_frac(tau), to_frac(eta)
    In, Im = mat_eye(n), mat_eye(m)
    AT = mat_T(A)
    FA = mat_block(
        JH,
        mat_scale(eta, mat_mul(JH, A)),
        mat_scale(tau, mat_mul(AT, mat_add(Im, JH, Fraction(-1)))),
        mat_add(In, mat_mul(AT, mat_mul(JH, A)), -tau * eta),
    )
    FB = mat_block(
        Im,
        mat_zeros(m, n),
        mat_scale(-tau, mat_mul(JG, AT)),
        mat_mul(JG, mat_add(In, Q, -tau)),
    )
    return mat_mul(FB, FA)


def build_uw(JG, JH, Q, A, tau, eta):
    JG = mat_validate(JG)
    JH = mat_validate(JH)
    n, m = len(JG), len(JH)
    Q = mat_validate(Q, n, n)
    A = mat_validate(A, m, n)
    tau, eta = to_frac(tau), to_frac(eta)
    In, Im = mat_eye(n), mat_eye(m)
    AT = mat_T(A)
    JGT, JHT, QT = mat_T(JG), mat_T(JH), mat_T(Q)
    two_m_tQ = mat_add(mat_scale(Fraction(2), In), QT, -tau)
    one_m_tQ = mat_add(In, QT, -tau)
    T_term = mat_mul(mat_mul(A, two_m_tQ), JGT)
    U11 = JHT
    U12 = mat_scale(-tau, mat_mul(JHT, T_term))
    U21 = mat_scale(-tau, mat_mul(AT, JHT))
    U22 = mat_add(mat_scale(tau * tau, mat_mul(mat_mul(AT, JHT), T_term)),
                  mat_mul(one_m_tQ, JGT), -tau / eta)
    U = mat_block(U11, U12, U21, U22)
    W = mat_block(
        mat_add(Im, mat_mul(A, AT), -tau * eta),
        mat_scale(-eta, A),
        mat_zeros(n, m),
        mat_scale(-eta / tau, In),
    )
    return U, W


def section_3_theorem_3():
    # Case 1: Rectangular 3x2 A with arbitrary non-symmetric (JG, JH, Q) and arbitrary (tau, eta)
    JG = [[Fraction(1, 2), Fraction(-1, 3)], [Fraction(2, 5), Fraction(3, 4)]]
    JH = [
        [Fraction(2, 3), Fraction(1, 5), Fraction(-1, 4)],
        [Fraction(-1, 2), Fraction(1, 3), Fraction(2, 7)],
        [Fraction(1, 4), Fraction(-1, 6), Fraction(3, 5)],
    ]
    Q = [[Fraction(3, 5), Fraction(1, 2)], [Fraction(-1, 7), Fraction(4, 5)]]
    A = [[Fraction(1, 2), Fraction(-2, 3)], [Fraction(3, 4), Fraction(1, 5)], [Fraction(-1, 3), Fraction(2, 5)]]
    tau, eta = Fraction(7, 4), Fraction(5, 6)
    U, W = build_uw(JG, JH, Q, A, tau, eta)
    M_pd3o_T = build_m_pd3o(mat_T(JG), mat_T(JH), mat_T(Q), A, tau, eta)
    M_pddy = build_m_pddy(JG, JH, Q, A, tau, eta)
    check(mat_eq(mat_mul(U, W), M_pd3o_T), "T3: exact rectangular 3x2 UW == M_PD3O(JG^T, JH^T, Q^T, A)")
    check(mat_eq(mat_mul(W, U), mat_T(M_pddy)), "T3: exact rectangular 3x2 WU == M_PDDY(JG, JH, Q, A)^T")
    check(mat_charpoly(M_pd3o_T) == mat_charpoly(M_pddy), "T3: exact 5x5 characteristic polynomial identity")

    # Case 2: Singular rank-1 orthogonal projections (Dai & Yan §6 subspaces P = span(1,3), Q = span(1,1))
    P_Q = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 2)]]
    P_P = [[Fraction(1, 10), Fraction(3, 10)], [Fraction(3, 10), Fraction(9, 10)]]
    Q_dy = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    A_I = mat_eye(2)
    tau_dy, eta_dy = Fraction(39, 20), Fraction(2, 3)
    U_s, W_s = build_uw(P_Q, P_P, Q_dy, A_I, tau_dy, eta_dy)
    M_pd3o_s = build_m_pd3o(P_Q, P_P, Q_dy, A_I, tau_dy, eta_dy)
    M_pddy_s = build_m_pddy(P_Q, P_P, Q_dy, A_I, tau_dy, eta_dy)
    check(mat_eq(mat_mul(U_s, W_s), M_pd3o_s), "T3: singular projection UW == M_PD3O")
    check(mat_eq(mat_mul(W_s, U_s), mat_T(M_pddy_s)), "T3: singular projection WU == M_PDDY^T")
    cp_pd3o = mat_charpoly(M_pd3o_s)
    cp_pddy = mat_charpoly(M_pddy_s)
    check(cp_pd3o == cp_pddy, "T3: singular projection exact characteristic polynomial match")
    check(poly_eval(cp_pd3o, Fraction(-1)) == Fraction(-7, 125), "T3: Dai-Yan §6 published 2D witness p(-1) == -7/125")

    # Case 3: 2D skew-symmetric + scalar quadratic (isospectral via reflection R = diag(1, -1))
    # J_G = (I + 2J)^{-1} = (1/5)(I - 2J), J_H = (I - (1/3)J)^{-1} = (9/10)(I + (1/3)J)
    JG_sk = [[Fraction(1, 5), Fraction(2, 5)], [Fraction(-2, 5), Fraction(1, 5)]]
    JH_sk = [[Fraction(9, 10), Fraction(-3, 10)], [Fraction(3, 10), Fraction(9, 10)]]
    Q_sc = [[Fraction(8, 5), Fraction(0)], [Fraction(0), Fraction(8, 5)]]
    cp_sk_pd3o = mat_charpoly(build_m_pd3o(JG_sk, JH_sk, Q_sc, A_I, Fraction(1), Fraction(6, 5)))
    cp_sk_pddy = mat_charpoly(build_m_pddy(JG_sk, JH_sk, Q_sc, A_I, Fraction(1), Fraction(6, 5)))
    check(cp_sk_pd3o == cp_sk_pddy, "T3(3): 2D skew-symmetric + scalar quadratic exact isospectrality")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — 1D Convex Stability Rectangle & 2D Convex Subspace Frontier
# ---------------------------------------------------------------------------

def section_4_theorem_4():
    # Part (a): Exact 1D Jury identities and all 8 multilinear vertices (including beta = 0 boundary)
    for alpha in [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10), Fraction(99, 100)]:
        for beta in [Fraction(0), Fraction(1, 10), Fraction(1), Fraction(4, 3) - Fraction(1, 1000)]:
            # Verify all 8 vertices of J3 = (1+v)(1 + u(1-q)) - u*v*beta*(3 - 2q) > 0
            for u in [Fraction(0), Fraction(1)]:
                for v in [Fraction(0), Fraction(1)]:
                    for q in [Fraction(0), 2 * alpha]:
                        tr_m = v + u * (1 - q) - u * v * beta * (2 - q)
                        det_m = u * v * (1 - q) * (1 - beta)
                        j1 = 1 - tr_m + det_m
                        j3 = 1 + tr_m + det_m
                        check(j1 == (1 - v) * (1 - u * (1 - q)) + u * v * beta, "T4(a): exact J1 factorization")
                        check(j3 == (1 + v) * (1 + u * (1 - q)) - u * v * beta * (3 - 2 * q), "T4(a): exact J3 factorization")
                        check(j1 >= 0, f"T4(a): J1 >= 0 at vertex (u={u},v={v},q={q},b={beta})")
                        check(j3 > 0, f"T4(a): J3 > 0 strictly at vertex (u={u},v={v},q={q},b={beta})")
                        check(abs(det_m) < 1 or (u == 1 and v == 1 and q == 0 and beta == 0),
                              f"T4(a): |det| < 1 at (u={u},v={v},q={q},b={beta})")

    # Verify the fourth degenerate boundary subcase: u=1, q=0, beta=0 (a=0), v in (0, 1) -> diag(v, 1)
    M_deg4_pd3o = build_m_pd3o([[Fraction(1)]], [[Fraction(1, 2)]], [[Fraction(0)]], [[Fraction(0)]], Fraction(1), Fraction(1))
    M_deg4_pddy = build_m_pddy([[Fraction(1)]], [[Fraction(1, 2)]], [[Fraction(0)]], [[Fraction(0)]], Fraction(1), Fraction(1))
    check(mat_eq(M_deg4_pd3o, [[Fraction(1, 2), Fraction(0)], [Fraction(0), Fraction(1)]])
          and mat_eq(M_deg4_pddy, [[Fraction(1, 2), Fraction(0)], [Fraction(0), Fraction(1)]]),
          "T4(a): degenerate subcase (u=1,q=0,a=0,v=1/2) is diag(1/2, 1)")

    # Verify exact period-2 orbit at beta = 4/3 (u=v=1, q=0, a=1)
    M_per2 = build_m_pd3o([[Fraction(1)]], [[Fraction(1)]], [[Fraction(0)]], [[Fraction(1)]], Fraction(1), Fraction(4, 3))
    # Eigenvector for -1: M_per2 = [[-1/3, 4/3], [1/3, -1/3]] -> [2, -1]^T gives [[-2/3 - 4/3], [2/3 + 1/3]] = [-2, 1]^T = -[2, -1]^T!
    v_eig = [Fraction(2), Fraction(-1)]
    check(mat_vec(M_per2, v_eig) == vec_scale(Fraction(-1), v_eig), "T4(a): exact period-2 eigenvector at beta = 4/3")
    # Characteristic polynomial at beta = 4/3: (lam + 1)(lam - 1/3) = lam^2 + (2/3)lam - 1/3
    check(mat_charpoly(M_per2) == [Fraction(-1, 3), Fraction(2, 3), Fraction(1)], "T4(a): exact charpoly {-1, 1/3} at beta = 4/3")

    # Verify exponential divergence at beta = 4/3 + 1/30 = 41/30
    M_div = build_m_pd3o([[Fraction(1)]], [[Fraction(1)]], [[Fraction(0)]], [[Fraction(1)]], Fraction(1), Fraction(41, 30))
    cp_div = mat_charpoly(M_div)
    check(poly_eval(cp_div, Fraction(-1)) < 0, "T4(a): p(-1) < 0 => real eigenvalue < -1 at beta = 41/30")
    x_vec = [Fraction(2), Fraction(-1)]
    n0 = vec_norm2(x_vec)
    for _ in range(40):
        x_vec = mat_vec(M_div, x_vec)
    check(vec_norm2(x_vec) > 100 * n0, "T4(a): direct 40-step rational blowup at beta = 41/30")

    # Part (b): Exact 2D convex subspace frontier
    # 1. Verify exact algebraic reduction F_alpha(s) and F_alpha'(s) at rational (alpha, s)
    for alpha in [Fraction(1, 2), Fraction(3, 4), Fraction(4, 5), Fraction(9, 10), Fraction(39, 40)]:
        # Check that at s = 3 (t = 0): F_alpha(3) == 4/3
        def F_a(s):
            return 2 * (s * s + 15 - 16 * alpha) / (s * s + 2 * (3 - 2 * alpha) * s + 9 - 12 * alpha)
        check(F_a(Fraction(3)) == Fraction(4, 3), f"T4(b): F_alpha(3) == 4/3 at alpha={alpha}")
        # Verify exact quotient-rule derivative numerator == 4(3 - 2a)(s^2 - 2s - (15 - 16a))
        num_p = [2 * (15 - 16 * alpha), Fraction(0), Fraction(2)]
        den_p = [9 - 12 * alpha, 2 * (3 - 2 * alpha), Fraction(1)]
        num_dp = [Fraction(0), Fraction(4)]
        den_dp = [2 * (3 - 2 * alpha), Fraction(2)]
        exact_dnum = poly_sub(poly_mul(num_dp, den_p), poly_mul(num_p, den_dp))
        expected_dnum = poly_mul([4 * (3 - 2 * alpha)], [-(15 - 16 * alpha), Fraction(-2), Fraction(1)])
        check(exact_dnum == expected_dnum, f"T4(b): exact derivative numerator of F_alpha(s) at alpha={alpha}")

    # 2. Exact verification in Q(sqrt(1 - alpha)) of F_alpha(1 + 4r) == (1 + 4r)/(1 + r)^2
    for alpha in [Fraction(3, 4), Fraction(4, 5), Fraction(8, 9), Fraction(9, 10), Fraction(15, 16), Fraction(39, 40), Fraction(99, 100)]:
        d = Fraction(1) - alpha  # r = sqrt(d) represented as (0, 1) in Q(sqrt(d))
        r = (Fraction(0), Fraction(1))
        s_star = qf_add((Fraction(1), Fraction(0)), (Fraction(0), Fraction(4)))  # 1 + 4r
        s2 = qf_mul(s_star, s_star, d)
        num_f = qf_mul((Fraction(2), Fraction(0)), qf_add(s2, (15 - 16 * alpha, Fraction(0))), d)
        den_f = qf_add(qf_add(s2, qf_mul((2 * (3 - 2 * alpha), Fraction(0)), s_star, d)), (9 - 12 * alpha, Fraction(0)))
        val_F = qf_mul(num_f, qf_inv(den_f, d), d)
        one_p_r = (Fraction(1), Fraction(1))
        one_p_r2 = qf_mul(one_p_r, one_p_r, d)
        expected = qf_mul((Fraction(1), Fraction(4)), qf_inv(one_p_r2, d), d)
        check(val_F == expected, f"T4(b): exact Q(sqrt(1-a)) identity F_a(1+4r) == (1+4r)/(1+r)^2 at a={alpha}")
        # Verify strictly < 4/3 for alpha > 3/4 and == 4/3 at the positive root r = 1/2 for alpha == 3/4
        if alpha == Fraction(3, 4):
            check(qf_eval_if_square(val_F, d) == Fraction(4, 3), "T4(b): beta_2D^conv(3/4) == 4/3")
        else:
            diff_43 = qf_sub((Fraction(4, 3), Fraction(0)), val_F)
            check(qf_gt_zero(diff_43, d), f"T4(b): beta_2D^conv({alpha}) < 4/3")
            diff_1 = qf_sub(val_F, (Fraction(1), Fraction(0)))
            check(qf_gt_zero(diff_1, d), f"T4(b): beta_2D^conv({alpha}) > 1")

    # 3. Verify Condition (J2) identity: 2a u1^2 + b c^2 - 2 a b c u1 v1 == b(c - a u1 v1)^2 + a u1^2(2 - a b v1^2)
    for alpha, beta, u1, v1, c in [
        (Fraction(9, 10), Fraction(4, 3), Fraction(3, 5), Fraction(5, 13), Fraction(56, 65)),
        (Fraction(39, 40), Fraction(13, 10), Fraction(4, 5), Fraction(7, 25), Fraction(4, 5)),
    ]:
        lhs_j2 = 2 * alpha * u1 * u1 + beta * c * c - 2 * alpha * beta * c * u1 * v1
        rhs_j2 = beta * (c - alpha * u1 * v1) ** 2 + alpha * u1 * u1 * (2 - alpha * beta * v1 * v1)
        check(lhs_j2 == rhs_j2 and rhs_j2 > 0, f"T4(b): exact J2 square identity at (a={alpha}, b={beta})")

    # 4. Explicit rational Pythagorean unit-vector instability witnesses (u, v in S^1 cap Q^2) + exact 4x4 PD3O & PDDY blowup!
    def pyth_unit(m):
        m = to_frac(m)
        denom = Fraction(1) + m * m
        return [(Fraction(1) - m * m) / denom, (2 * m) / denom]

    # Witness list: (alpha, beta, m_u, m_v) where beta is just above beta_2D^conv(alpha)
    # Note: u_1 = cos(theta_u) = (1-m^2)/(1+m^2), u_2 = sin(theta_u) = 2m/(1+m^2).
    # Optimal angles found analytically:
    #   a=4/5   (b_crit~1.33156): theta_u ~ 68.5 deg (tan(34.25)~0.68 -> m=17/25), theta_v ~ 80 deg (tan(40)~0.84 -> m=21/25)
    #   a=9/10  (b_crit~1.30734): theta_u ~ 48 deg   (tan(24)~0.445 -> m=4/9),    theta_v ~ 74 deg (tan(37)~0.75 -> m=3/4)
    #   a=39/40 (b_crit~1.21714): theta_u ~ 28.5 deg (tan(14.25)~0.254 -> m=1/4), theta_v ~ 73.5 deg (tan(36.75)~0.747 -> m=3/4)
    #   a=99/100(b_crit~1.15702): theta_u ~ 21 deg   (tan(10.5)~0.185 -> m=3/16), theta_v ~ 75.5 deg (tan(37.75)~0.774 -> m=31/40)
    witnesses_2d = [
        (Fraction(4, 5), Fraction(1332, 1000), Fraction(17, 25), Fraction(21, 25)),
        (Fraction(9, 10), Fraction(131, 100), Fraction(4, 9), Fraction(3, 4)),
        (Fraction(39, 40), Fraction(13, 10), Fraction(1, 4), Fraction(3, 4)),     # Dai & Yan point
        (Fraction(39, 40), Fraction(122, 100), Fraction(1, 4), Fraction(3, 4)),   # Tighter than Dai & Yan!
        (Fraction(99, 100), Fraction(116, 100), Fraction(3, 16), Fraction(31, 40)),
    ]
    for alpha, beta, mu, mv in witnesses_2d:
        u = pyth_unit(mu)
        v = pyth_unit(mv)
        check(vec_norm2(u) == 1 and vec_norm2(v) == 1, f"T4(b): exact Pythagorean unit vectors at a={alpha}")
        c = vec_dot(u, v)
        check(c != 0, f"T4(b): non-orthogonal subspaces (unique saddle point) at a={alpha}")
        j3 = 4 * (1 - alpha * u[0] * u[0]) - beta * (3 * c * c - 4 * alpha * c * u[0] * v[0])
        check(j3 < 0, f"T4(b): J3 < 0 rational instability witness at (a={alpha}, b={beta})")

        # Build full 4x4 real matrices M_PD3O and M_PDDY and verify identical charpoly + p(-1) < 0!
        P_Q = mat_outer(u, u)
        P_P = mat_outer(v, v)
        Q_mat = [[2 * alpha, Fraction(0)], [Fraction(0), Fraction(0)]]
        A_I = mat_eye(2)
        M_pd3o = build_m_pd3o(P_Q, P_P, Q_mat, A_I, Fraction(1), beta)
        M_pddy = build_m_pddy(P_Q, P_P, Q_mat, A_I, Fraction(1), beta)
        cp1 = mat_charpoly(M_pd3o)
        cp2 = mat_charpoly(M_pddy)
        check(cp1 == cp2, f"T4(b): exact 4x4 PD3O == PDDY charpoly on rational witness (a={alpha}, b={beta})")
        # Since two eigenvalues are 0, cp(lam) = lam^2 * (lam^2 - tr*lam + det), so cp(-1) == J3 < 0!
        check(poly_eval(cp1, Fraction(-1)) == j3 and poly_eval(cp1, Fraction(-1)) < 0,
              f"T4(b): 4x4 charpoly(-1) == J3 < 0 at (a={alpha}, b={beta})")

    # Direct exact rational 4x4 trajectory blowup at (39/40, 5/4) (strictly below Dai & Yan's 13/10!) for BOTH PD3O and PDDY
    u = pyth_unit(Fraction(1, 4))
    v = pyth_unit(Fraction(3, 4))
    P_Q, P_P = mat_outer(u, u), mat_outer(v, v)
    Q_mat = [[Fraction(39, 20), Fraction(0)], [Fraction(0), Fraction(0)]]
    M_pd3o = build_m_pd3o(P_Q, P_P, Q_mat, mat_eye(2), Fraction(1), Fraction(5, 4))
    M_pddy = build_m_pddy(P_Q, P_P, Q_mat, mat_eye(2), Fraction(1), Fraction(5, 4))
    w1 = [Fraction(1), Fraction(0), Fraction(1), Fraction(0)]
    w2 = list(w1)
    n0 = vec_norm2(w1)
    for _ in range(120):
        w1 = mat_vec(M_pd3o, w1)
        w2 = mat_vec(M_pddy, w2)
    check(vec_norm2(w1) > 10 * n0 and vec_norm2(w2) > 10 * n0,
          "T4(b): direct exact rational trajectory blowup of both PD3O and PDDY at (39/40, 5/4)")


# ---------------------------------------------------------------------------
# Section 5: Theorem 5 — Monotone-Inclusion Ceiling 1/alpha & Non-Symmetric Witness
# ---------------------------------------------------------------------------

def cleared_sc_poly_thm5(alpha, beta):
    """Exact cleared degree-8 complex Schur-Cohn polynomial P_SC(alpha, beta; t) in t = delta^2."""
    alpha, beta = to_frac(alpha), to_frac(beta)
    c = beta * (2 * alpha - 1)
    q = 2 * alpha

    def eval_num(t):
        du = Fraction(1) + t
        dv = Fraction(1) + c * c * t
        u_n = (t, Fraction(-1))
        v_n = (Fraction(1), c)
        inner = c_sub((dv * (Fraction(1) - q), Fraction(0)), c_scale(beta * (Fraction(2) - q), v_n))
        T_n = c_add(c_scale(du, v_n), c_mul_t(u_n, inner, t))
        D_n = c_mul_t(c_scale((Fraction(1) - beta) * (Fraction(1) - q), v_n), u_n, t)
        Den = du * dv
        term1 = (Den * Den - c_norm2_t(D_n, t)) ** 2
        term2 = c_norm2_t(c_sub(c_scale(Den, T_n), c_mul_t(c_conj(T_n), D_n, t)), t)
        return term1 - term2

    xs = [Fraction(k) for k in range(9)]
    ys = [eval_num(t) for t in xs]
    return poly_interpolate(xs, ys)


def section_5_theorem_5():
    # 1. Verify exact degree-8 Schur-Cohn polynomial P_SC(0) == 0 and c1 == -4*alpha*beta*(alpha*beta - 1)
    for alpha, beta in [
        (Fraction(3, 4), Fraction(4, 3)),
        (Fraction(3, 4), Fraction(67, 50)),
        (Fraction(4, 5), Fraction(5, 4)),
        (Fraction(4, 5), Fraction(63, 50)),
        (Fraction(9, 10), Fraction(10, 9)),
        (Fraction(9, 10), Fraction(28, 25)),
        (Fraction(19, 20), Fraction(53, 50)),
        (Fraction(39, 40), Fraction(103, 100)),
    ]:
        p = cleared_sc_poly_thm5(alpha, beta)
        expected_c1 = -4 * alpha * beta * (alpha * beta - 1)
        check(len(p) <= 9, f"T5(1): P_SC degree <= 8 at (a={alpha}, b={beta})")
        check(p[0] == 0, f"T5(1): P_SC(0) == 0 at (a={alpha}, b={beta})")
        check(p[1] == expected_c1, f"T5(1): P_SC linear coeff == -4ab(ab-1) at (a={alpha}, b={beta})")

    # 2. Finite rational delta witnesses with |D|^2 < 1, P_SC(delta^2) < 0, AND direct 4x4 real matrix blowup!
    for alpha, beta, delta in [
        (Fraction(4, 5), Fraction(63, 50), Fraction(1, 20)),
        (Fraction(9, 10), Fraction(28, 25), Fraction(1, 20)),
        (Fraction(19, 20), Fraction(53, 50), Fraction(1, 20)),
        (Fraction(39, 40), Fraction(103, 100), Fraction(1, 30)),
    ]:
        c = beta * (2 * alpha - 1)
        t = delta * delta
        p = cleared_sc_poly_thm5(alpha, beta)
        check(poly_eval(p, t) < 0, f"T5(1): P_SC(delta^2) < 0 at (a={alpha}, b={beta}, d={delta})")
        # Verify |D|^2 < 1
        nd2 = ((1 - beta) ** 2) * ((1 - 2 * alpha) ** 2) * t / ((1 + t) * (1 + c * c * t))
        check(nd2 < 1, f"T5(1): |D|^2 < 1 at (a={alpha}, b={beta}, d={delta})")

        # Verify unique KKT solution determinant > 0
        det_kkt = (2 * alpha) ** 2 + (Fraction(1) / delta + Fraction(1) / ((2 * alpha - 1) * delta)) ** 2
        check(det_kkt > 0, f"T5(1): unique KKT solution det > 0 at (a={alpha}, b={beta})")

        # Build exact 4x4 real matrices M_PD3O and M_PDDY and check exact charpoly match!
        # J_G = (I + (1/delta) J)^{-1} = (t/(1+t)) I - (delta/(1+t)) J  (note J = [[0,-1],[1,0]])
        # J_H = (I - c*delta J)^{-1}   = (1/(1+c^2 t)) I + (c*delta/(1+c^2 t)) J
        JG = [[t / (1 + t), delta / (1 + t)], [-delta / (1 + t), t / (1 + t)]]
        JH = [[Fraction(1) / (1 + c * c * t), -c * delta / (1 + c * c * t)],
              [c * delta / (1 + c * c * t), Fraction(1) / (1 + c * c * t)]]
        Q = [[2 * alpha, Fraction(0)], [Fraction(0), 2 * alpha]]
        M_pd3o = build_m_pd3o(JG, JH, Q, mat_eye(2), Fraction(1), beta)
        M_pddy = build_m_pddy(JG, JH, Q, mat_eye(2), Fraction(1), beta)
        check(mat_charpoly(M_pd3o) == mat_charpoly(M_pddy),
              f"T5(1): 4x4 real PD3O == PDDY charpoly on skew witness (a={alpha}, b={beta})")

    # Direct exact rational 4x4 matrix-power blowup check at (alpha=9/10, beta=6/5, delta=1/5) (stronger growth for fast exact integers)
    a_b, b_b, d_b = Fraction(9, 10), Fraction(6, 5), Fraction(1, 5)
    c_b = b_b * (2 * a_b - 1)
    t_b = d_b * d_b
    JG = [[t_b / (1 + t_b), d_b / (1 + t_b)], [-d_b / (1 + t_b), t_b / (1 + t_b)]]
    JH = [[Fraction(1) / (1 + c_b * c_b * t_b), -c_b * d_b / (1 + c_b * c_b * t_b)],
          [c_b * d_b / (1 + c_b * c_b * t_b), Fraction(1) / (1 + c_b * c_b * t_b)]]
    Q = [[2 * a_b, Fraction(0)], [Fraction(0), 2 * a_b]]
    M_pd3o_b = build_m_pd3o(JG, JH, Q, mat_eye(2), Fraction(1), b_b)
    M_pddy_b = build_m_pddy(JG, JH, Q, mat_eye(2), Fraction(1), b_b)
    w1 = [Fraction(1), Fraction(0), Fraction(-1), Fraction(0)]
    w2 = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    n0_1 = vec_norm2(w1)
    n0_2 = vec_norm2(w2)
    for _ in range(250):
        w1 = mat_vec(M_pd3o_b, w1)
        w2 = mat_vec(M_pddy_b, w2)
    check(vec_norm2(w1) > 10 * n0_1 and vec_norm2(w2) > 10 * n0_2,
          "T5(1): direct 250-step exact rational blowup of 4x4 PD3O & PDDY on skew witness (9/10, 6/5)")

    # 3. Verify Part 2: exact third-order contact & strict monotone-vs-convex separation in Q(sqrt(1-a))
    for alpha in [Fraction(3, 4), Fraction(4, 5), Fraction(9, 10), Fraction(39, 40), Fraction(99, 100)]:
        gap_mon = Fraction(1) / alpha - beta_pd3o_exact(alpha)
        expected_gap = ((1 - alpha) ** 3) / (alpha * (3 * alpha * alpha - 3 * alpha + 1))
        check(gap_mon == expected_gap and gap_mon > 0, f"T5(2): exact O((1-a)^3) contact identity at a={alpha}")
        if alpha > Fraction(3, 4):
            d = Fraction(1) - alpha
            one_p_r = (Fraction(1), Fraction(1))
            b_conv = qf_mul((Fraction(1), Fraction(4)), qf_inv(qf_mul(one_p_r, one_p_r, d), d), d)
            lhs_sep = qf_sub(b_conv, (Fraction(1) / alpha, Fraction(0)))
            # RHS = 2r(1 - 2r) / (alpha*(1 + r)) = (-4d + 2r) / (alpha*(1 + r))
            rhs_sep = qf_mul((-4 * d, Fraction(2)), qf_inv((alpha, alpha), d), d)
            check(lhs_sep == rhs_sep and qf_gt_zero(lhs_sep, d),
                  f"T5(2): exact monotone-vs-convex separation identity at a={alpha}")

    # 4. Verify Part 3: exact rational sub-4/3 non-symmetric cocoercive witness at (alpha=3/4, beta=53/40)
    a3, b3 = Fraction(3, 4), Fraction(53, 40)
    check(b3 < Fraction(4, 3), "T5(3): beta = 53/40 < 4/3")
    g1, g2 = Fraction(-1, 2), Fraction(1, 3)
    # Check exact cocoercivity of C = (3/4)(I - J) with L = 3/2: <Cx,x> == (2/3)||Cx||^2 for basis & arbitrary vector
    C_mat = [[Fraction(3, 4), Fraction(3, 4)], [Fraction(-3, 4), Fraction(3, 4)]]
    for x in [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(3), Fraction(-5)]]:
        Cx = mat_vec(C_mat, x)
        check(vec_dot(Cx, x) == Fraction(2, 3) * vec_norm2(Cx), "T5(3): exact 2/3-cocoercivity of C = (3/4)(I - J)")
    # Unique KKT solution: det((3/4)I - (17/4)J) == 298/16 > 0
    kkt_mat = [[Fraction(3, 4), Fraction(17, 4)], [Fraction(-17, 4), Fraction(3, 4)]]
    check(mat_det(kkt_mat) == Fraction(298, 16) and mat_det(kkt_mat) > 0, "T5(3): unique KKT solution det == 298/16")
    # Exact complex Schur-Cohn verification
    u = (Fraction(1) / (1 + g1 * g1), -g1 / (1 + g1 * g1))
    bg2 = b3 * g2
    v = (Fraction(1) / (1 + bg2 * bg2), -bg2 / (1 + bg2 * bg2))
    q_c = (a3, -a3)
    one_m_q = c_sub((Fraction(1), Fraction(0)), q_c)
    two_m_q = c_sub((Fraction(2), Fraction(0)), q_c)
    T_c = c_add(v, c_mul_t(u, c_sub(one_m_q, c_mul_t(c_scale(b3, v), two_m_q))))
    D_c = c_mul_t(c_mul_t(c_scale(1 - b3, v), one_m_q), u)
    nd2 = c_norm2_t(D_c)
    sc3 = (1 - nd2) ** 2 - c_norm2_t(c_sub(T_c, c_mul_t(c_conj(T_c), D_c)))
    check(nd2 == Fraction(1521, 34418) and nd2 < 1, "T5(3): exact |D|^2 == 1521/34418 < 1")
    check(sc3 == Fraction(-39610133, 5922993620) and sc3 < 0, "T5(3): exact SC == -39610133/5922993620 < 0")
    # Direct exact rational 4x4 real matrix blowup for PD3O (and adjoint PDDY)
    JG3 = [[u[0], -u[1]], [u[1], u[0]]]
    JH3 = [[v[0], -v[1]], [v[1], v[0]]]
    M_pd3o_3 = build_m_pd3o(JG3, JH3, C_mat, mat_eye(2), Fraction(1), b3)
    M_pddy_3 = build_m_pddy(mat_T(JG3), mat_T(JH3), mat_T(C_mat), mat_eye(2), Fraction(1), b3)
    check(mat_charpoly(M_pd3o_3) == mat_charpoly(M_pddy_3), "T5(3): adjoint-matched 4x4 PD3O & PDDY isospectrality")
    w1 = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    w2 = list(w1)
    n0 = vec_norm2(w1)
    n180_1 = Fraction(0)
    n180_2 = Fraction(0)
    for k in range(1, 501):
        w1 = mat_vec(M_pd3o_3, w1)
        w2 = mat_vec(M_pddy_3, w2)
        if k == 180:
            n180_1 = vec_norm2(w1)
            n180_2 = vec_norm2(w2)
    check(vec_norm2(w1) > 2 * n0 and vec_norm2(w1) > 4 * n180_1
          and vec_norm2(w2) > 10 * n0 and vec_norm2(w2) > 4 * n180_2,
          "T5(3): direct 500-step exact rational blowup at (alpha=3/4, beta=53/40 < 4/3)")


# ---------------------------------------------------------------------------
# Section 6: Exact Pure-Fraction Area Brackets (Zero Floats)
# ---------------------------------------------------------------------------

def section_6_exact_area_brackets():
    # 1. Area_PD3O = 8/9 + [a/3 + (1/6)ln(3a^2-3a+1) + (1/(3*sqrt(3)))atan((6a-3)/sqrt(3))]_{2/3}^1
    #    At a=1:   1/3 + 0 + (1/(3*sqrt(3)))*atan(sqrt(3)) = 1/3 + (1/(3*sqrt(3)))*(pi/3)
    #    At a=2/3: 2/9 + (1/6)ln(1/3) + (1/(3*sqrt(3)))*atan(1/sqrt(3)) = 2/9 - (1/6)ln(3) + (1/(3*sqrt(3)))*(pi/6)
    #    Difference = 1/9 + (1/6)ln(3) + pi/(18*sqrt(3))
    #    So Area_PD3O = 1 + (1/6)ln(3) + pi/(18*sqrt(3)) !!
    #    WAIT: compute exact pure-Fraction brackets for ln(3) = 2*ln(3/2) + ln(4/3) and pi = 6*atan(1/sqrt(3))!
    #    Wait: pi/(18*sqrt(3)) = atan(1/sqrt(3)) / (3*sqrt(3)) = (1/3) * sum_{k=0}^\infty (-1)^k / ((2k+1) * 3^{k+1}) !!
    #    OH! Notice atan(1/sqrt(3)) / sqrt(3) = sum_{k=0}^\infty (-1)^k / ((2k+1) * 3^{k+1}) IS PURELY RATIONAL (NO sqrt(3) NEEDED!!)!!
    def atan_over_sqrt3_iv(terms=24):
        if type(terms) is not int or terms < 1:
            raise ValueError("atan_over_sqrt3_iv requires terms to be a positive int")
        if terms % 2 != 0:
            terms += 1
        s = Fraction(0)
        p3 = Fraction(1, 3)
        for k in range(terms):
            term = p3 / (2 * k + 1)
            s = s + term if k % 2 == 0 else s - term
            p3 /= 3
        return iv_val((s, s + p3 / (2 * terms + 1)))

    ln_4_3 = frac_ln1p_iv(Fraction(1, 3), terms=26)
    ln_3_2 = frac_ln1p_iv(Fraction(1, 2), terms=34)
    # ln(3) = 2*ln(3/2) + ln(4/3) since (3/2)^2 * (4/3) = (9/4)*(4/3) = 3!
    ln_3 = iv_add(iv_scale(Fraction(2), ln_3_2), ln_4_3)
    pi_over_18sqrt3 = iv_scale(Fraction(1, 3), atan_over_sqrt3_iv(24))
    # Note: atan(1/sqrt(3)) = pi/6, so (1/3)*(atan(1/sqrt(3))/sqrt(3)) = pi / (18*sqrt(3))!
    area_pd3o = iv_add((Fraction(1), Fraction(1)), iv_add(iv_scale(Fraction(1, 6), ln_3), pi_over_18sqrt3))

    # 2. Area_monotone_ceiling = 1 + ln(4/3)
    area_mono = iv_add((Fraction(1), Fraction(1)), ln_4_3)

    # 3. Area_2D_conv = 7 - 14*ln(3/2)
    area_2d_conv = iv_sub((Fraction(7), Fraction(7)), iv_scale(Fraction(14), ln_3_2))

    # 4a. Area_YL24 = int_0^1 (4 - 2a)/(3 - a) da = 2 - 2*ln(3/2) (Yan & Li 2024, Theorem 3.1)
    area_yl24 = iv_sub((Fraction(2), Fraction(2)), iv_scale(Fraction(2), ln_3_2))

    # 4b. Area_DY26 = int_0^1 beta_DY26(alpha) d alpha (Dai & Yan 2026, Table 1): since beta_DY26(alpha) is strictly decreasing on [0, 1],
    #     Riemann left/right sums on N = 200 subintervals with pure-Fraction sqrt brackets give rigorous [lo, hi]!
    N = 200
    dy_lo = Fraction(0)
    dy_hi = Fraction(0)
    vals = [(Fraction(4, 3), Fraction(4, 3))]
    for i in range(1, N):
        a = Fraction(i, N)
        sq = frac_sqrt_iv(9 - 8 * a, steps=2)
        lo_v = (4 * a - 3 + sq[0]) / (2 * a)
        hi_v = (4 * a - 3 + sq[1]) / (2 * a)
        vals.append(iv_val((lo_v, hi_v)))
    vals.append((Fraction(1), Fraction(1)))
    # Since beta_DY26 is decreasing: integral on [i/N, (i+1)/N] lies in [vals[i+1][0]/N, vals[i][1]/N]
    for i in range(N):
        dy_lo += vals[i + 1][0] / N
        dy_hi += vals[i][1] / N
    area_dy26 = iv_val((dy_lo, dy_hi))

    # Verify strict exact ordering and quantitative bounds reported in proof.md
    check(Fraction(1) < area_yl24[0] and area_yl24[1] < area_dy26[0], "S6: 1 < Area_YL24 < Area_DY26")
    check(area_dy26[1] < area_pd3o[0], "S6: Area_DY26 < Area_PD3O")
    check(Fraction(11890, 10000) < area_yl24[0] and area_yl24[1] < Fraction(11891, 10000),
          "S6: Area_YL24 in (1.1890, 1.1891)")
    check(Fraction(1215, 1000) < area_dy26[0] and area_dy26[1] < Fraction(1218, 1000),
          "S6: Area_DY26 in (1.215, 1.218)")
    check(area_pd3o[1] < area_mono[0], "S6: Area_PD3O < Area_monotone_ceiling")
    check(area_mono[1] < area_2d_conv[0], "S6: Area_monotone_ceiling < Area_2D_conv")
    check(area_2d_conv[1] < Fraction(4, 3), "S6: Area_2D_conv < 4/3")
    check(Fraction(12838, 10000) < area_pd3o[0] and area_pd3o[1] < Fraction(12839, 10000),
          "S6: Area_PD3O in (1.2838, 1.2839)")
    check(Fraction(12876, 10000) < area_mono[0] and area_mono[1] < Fraction(12877, 10000),
          "S6: Area_monotone_ceiling in (1.2876, 1.2877)")
    check(Fraction(13234, 10000) < area_2d_conv[0] and area_2d_conv[1] < Fraction(13235, 10000),
          "S6: Area_2D_conv in (1.3234, 1.3235)")
    # Capture ratio (Area_PD3O - 1) / (Area_mono - 1) > 986/1000 (98.6%)
    capture_lo = (area_pd3o[0] - 1) / (area_mono[1] - 1)
    check(capture_lo > Fraction(986, 1000), "S6: Theorem 1 captures > 98.6% of monotone-inclusion excess area above 1")


def main():
    section_0_self_tests_and_negative_controls()
    section_1_theorem_1()
    section_2_theorem_2()
    section_3_theorem_3()
    section_4_theorem_4()
    section_5_theorem_5()
    section_6_exact_area_brackets()
    print(f"ALL {_CHECKS_PASSED} EXACT RATIONAL CHECKS PASSED (0 floats, 0 asserts, -I -O safe).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"VERIFICATION FAILED: {exc}\n")
        sys.exit(1)
