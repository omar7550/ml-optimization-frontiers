#!/usr/bin/env python3
"""Exact stdlib-only verifier for Direct 3-Block ADMM exact frontiers.

Verifies every theorem, closed-form Q(tau) Lyapunov matrix, symbolic LDL^T
pivot, Bernstein positivity certificate, strict-coercivity perturbation,
3x3 Hurwitz divergence converse, monotone 3-term SOS identity, 2D skew-monotone
divergence converse, Schur-Cohn 2-block/3-block brackets, >2x convex breaking
certificates, and concrete multi-step trajectory Lyapunov monotonicity using
exact Python 3 stdlib arithmetic (fractions.Fraction and integer math only).
"""

from fractions import Fraction
from math import comb


class VerificationError(RuntimeError):
    """Raised when an exact mathematical verification check fails."""


def check(cond, msg):
    """Fail-closed assertion replacement (never stripped under python3 -O)."""
    if not isinstance(cond, bool):
        raise VerificationError(f"Non-boolean check condition ({type(cond).__name__}): {msg}")
    if not cond:
        raise VerificationError(f"CHECK FAILED: {msg}")


# ============================================================================
# Fail-closed exact scalar, matrix, polynomial, and rational-function helpers
# ============================================================================

def to_frac(val):
    """Convert int (non-bool) or Fraction to Fraction; reject floats/strings/bools."""
    if isinstance(val, bool):
        raise TypeError("bool is not a valid exact rational scalar")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError(f"Unsupported scalar type for exact arithmetic: {type(val).__name__}")


def frac_pair(pair):
    """Convert an exact (num, den) integer pair to Fraction; reject zero den or bool."""
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise TypeError("frac_pair requires a 2-tuple/list of integers")
    num, den = pair
    if isinstance(num, bool) or isinstance(den, bool):
        raise TypeError("bool not allowed in frac_pair")
    if not isinstance(num, int) or not isinstance(den, int):
        raise TypeError("frac_pair entries must be int")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in frac_pair")
    return Fraction(num, den)


def validate_sym_matrix(mat, expected_dim=None):
    """Validate non-empty square symmetric Fraction matrix before any operation."""
    if not isinstance(mat, (list, tuple)) or len(mat) == 0:
        raise ValueError("Matrix must be a non-empty list/tuple of rows")
    n = len(mat)
    if expected_dim is not None and n != expected_dim:
        raise ValueError(f"Expected {expected_dim}x{expected_dim} matrix, got {n}")
    out = []
    for row in mat:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("Matrix is ragged or non-square")
        out.append([to_frac(x) for x in row])
    for i in range(n):
        for j in range(i + 1, n):
            if out[i][j] != out[j][i]:
                raise ValueError(f"Matrix not symmetric at ({i}, {j}): {out[i][j]} != {out[j][i]}")
    return out


def ldlt_exact(mat, *, require_pd=False):
    """Exact rational LDL^T for symmetric matrices (supports zero rows/cols).

    Returns (pivots, rank). Raises ValueError on indefinite or non-PSD matrix
    (or zero pivot when require_pd=True, or nonzero off-diagonal on a zero pivot).
    """
    a = validate_sym_matrix(mat)
    n = len(a)
    pivots = [Fraction(0, 1)] * n
    rank = 0
    for k in range(n):
        piv = a[k][k]
        if piv < 0:
            raise ValueError(f"Negative LDL^T pivot at index {k}: {piv}")
        if piv == 0:
            if require_pd:
                raise ValueError(f"Zero LDL^T pivot at index {k} with require_pd=True")
            for j in range(k + 1, n):
                if a[k][j] != 0:
                    raise ValueError(
                        f"Zero pivot at {k} with nonzero off-diagonal a[{k}][{j}]={a[k][j]} (indefinite)"
                    )
            pivots[k] = Fraction(0, 1)
            continue
        pivots[k] = piv
        rank += 1
        for i in range(k + 1, n):
            lik = a[i][k] / piv
            if lik != 0:
                for j in range(i, n):
                    val = a[i][j] - lik * a[k][j]
                    a[i][j] = val
                    a[j][i] = val
            a[i][k] = Fraction(0, 1)
            a[k][i] = Fraction(0, 1)
    return pivots, rank


def mat_sub(a, b):
    """Exact subtraction of two square Fraction matrices."""
    aa = validate_sym_matrix(a)
    bb = validate_sym_matrix(b, expected_dim=len(aa))
    return [[x - y for x, y in zip(r1, r2, strict=True)] for r1, r2 in zip(aa, bb, strict=True)]


def mat_add(a, b):
    """Exact addition of two square Fraction matrices."""
    aa = validate_sym_matrix(a)
    bb = validate_sym_matrix(b, expected_dim=len(aa))
    return [[x + y for x, y in zip(r1, r2, strict=True)] for r1, r2 in zip(aa, bb, strict=True)]


def mat_scale(c, a):
    """Scale symmetric Fraction matrix by exact scalar c."""
    sc = to_frac(c)
    aa = validate_sym_matrix(a)
    return [[sc * x for x in r] for r in aa]


def quad_sym_outer(u, v):
    """Symmetric matrix M representing <u, v> = e^T M e for vectors u, v."""
    if len(u) != len(v) or len(u) == 0:
        raise ValueError("Vectors must be non-empty and of equal length")
    uu = [to_frac(x) for x in u]
    vv = [to_frac(x) for x in v]
    n = len(uu)
    half = Fraction(1, 2)
    return [[half * (uu[i] * vv[j] + uu[j] * vv[i]) for j in range(n)] for i in range(n)]


def quad_norm_sq(u):
    """Symmetric matrix representing ||u||^2 = e^T M e."""
    return quad_sym_outer(u, u)


def mat_congruence(s_mat, p_mat):
    """Compute S^T P S for exact matrix S (m x n) and symmetric P (m x m)."""
    p = validate_sym_matrix(p_mat)
    m = len(p)
    if not isinstance(s_mat, (list, tuple)) or len(s_mat) != m:
        raise ValueError(f"S must have {m} rows")
    n = len(s_mat[0])
    if n == 0:
        raise ValueError("S must have positive column count")
    s = []
    for row in s_mat:
        if len(row) != n:
            raise ValueError("S is ragged")
        s.append([to_frac(x) for x in row])
    # PS (m x n)
    ps = [[sum((p[i][k] * s[k][j] for k in range(m)), Fraction(0, 1)) for j in range(n)] for i in range(m)]
    # S^T (PS) (n x n)
    return [[sum((s[k][i] * ps[k][j] for k in range(m)), Fraction(0, 1)) for j in range(n)] for i in range(n)]


# ----------------------------------------------------------------------------
# Exact univariate polynomial arithmetic over Q[t] and rational functions Q(t)
# Polynomial represented as tuple of Fractions (a_0, a_1, ..., a_d), trimmed.
# Zero polynomial is ().
# ----------------------------------------------------------------------------

def poly_trim(coeffs):
    """Validate and trim a polynomial tuple over Fraction."""
    if not isinstance(coeffs, (list, tuple)):
        raise TypeError("Polynomial must be a list or tuple")
    c = [to_frac(x) for x in coeffs]
    while c and c[-1] == 0:
        c.pop()
    return tuple(c)


def poly_is_zero(p):
    return len(poly_trim(p)) == 0


def poly_add(p, q):
    pp = poly_trim(p)
    qq = poly_trim(q)
    n = max(len(pp), len(qq))
    out = [
        (pp[i] if i < len(pp) else Fraction(0, 1)) + (qq[i] if i < len(qq) else Fraction(0, 1))
        for i in range(n)
    ]
    return poly_trim(out)


def poly_sub(p, q):
    pp = poly_trim(p)
    qq = poly_trim(q)
    n = max(len(pp), len(qq))
    out = [
        (pp[i] if i < len(pp) else Fraction(0, 1)) - (qq[i] if i < len(qq) else Fraction(0, 1))
        for i in range(n)
    ]
    return poly_trim(out)


def poly_neg(p):
    return tuple(-x for x in poly_trim(p))


def poly_mul(p, q):
    pp = poly_trim(p)
    qq = poly_trim(q)
    if not pp or not qq:
        return ()
    out = [Fraction(0, 1)] * (len(pp) + len(qq) - 1)
    for i, a in enumerate(pp):
        if a != 0:
            for j, b in enumerate(qq):
                if b != 0:
                    out[i + j] += a * b
    return poly_trim(out)


def poly_divmod(p, q):
    """Exact polynomial division in Q[t]; fails closed on zero divisor."""
    pp = list(poly_trim(p))
    qq = poly_trim(q)
    if not qq:
        raise ZeroDivisionError("Division by zero polynomial")
    deg_q = len(qq) - 1
    lc_q = qq[-1]
    if len(pp) - 1 < deg_q:
        return (), tuple(pp)
    quot = [Fraction(0, 1)] * (len(pp) - deg_q)
    for k in range(len(pp) - 1, deg_q - 1, -1):
        coef = pp[k] / lc_q
        quot[k - deg_q] = coef
        if coef != 0:
            for j in range(deg_q + 1):
                pp[k - deg_q + j] -= coef * qq[j]
    return poly_trim(quot), poly_trim(pp)


def poly_gcd(p, q):
    """Monic polynomial GCD in Q[t]."""
    a = poly_trim(p)
    b = poly_trim(q)
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    if not a:
        return ()
    lc = a[-1]
    return tuple(x / lc for x in a)


def poly_eval(p, x):
    """Exact Horner evaluation of polynomial p at rational x."""
    xv = to_frac(x)
    pp = poly_trim(p)
    acc = Fraction(0, 1)
    for coef in reversed(pp):
        acc = acc * xv + coef
    return acc


def bernstein_coeffs_unit_interval(p, degree=None):
    """Exact Bernstein coefficients b_0..b_d of p(t) on [0, 1].

    p(t) = sum_{j=0}^d b_j * C(d, j) * t^j * (1 - t)^(d - j).
    """
    pp = poly_trim(p)
    if degree is not None:
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 0:
            raise ValueError("Bernstein degree must be a non-negative int")
    if not pp:
        d = 0 if degree is None else degree
        return [Fraction(0, 1)] * (d + 1)
    d_min = len(pp) - 1
    if degree is None:
        d = d_min
    else:
        if degree < d_min:
            raise ValueError("Bernstein degree must be int >= deg(p)")
        d = degree
    padded = list(pp) + [Fraction(0, 1)] * (d + 1 - len(pp))
    b = []
    for j in range(d + 1):
        val = Fraction(0, 1)
        for k in range(j + 1):
            val += padded[k] * Fraction(comb(j, k), comb(d, k))
        b.append(val)
    return b


def poly_positive_on_half_open_0_1(p):
    """Certify p(t) > 0 for ALL t in (0, 1] via exact Bernstein positivity.

    Sufficient condition: all Bernstein coefficients b_j >= 0 and b_d > 0.
    Then for every t in (0, 1], b_d * t^d > 0 and every other term is >= 0,
    so p(t) > 0 identically on (0, 1]!
    """
    pp = poly_trim(p)
    if not pp:
        return False
    b = bernstein_coeffs_unit_interval(pp)
    return all(x >= 0 for x in b) and b[-1] > 0


def rf_positive_on_half_open_0_1(r):
    """Certify rational function r(t) = num(t)/den(t) > 0 for ALL t in (0, 1].

    Because rf_norm makes den(t) monic, num and den may both be negative on (0, 1]
    when den has a negative leading coefficient in its natural positive form;
    checking (+num, +den) or (-num, -den) both strictly positive via Bernstein
    coefficients handles both orientations with zero loss of rigor.
    """
    num, den = rf_norm(r[0], r[1])
    if poly_positive_on_half_open_0_1(num) and poly_positive_on_half_open_0_1(den):
        return True
    if poly_positive_on_half_open_0_1(poly_neg(num)) and poly_positive_on_half_open_0_1(poly_neg(den)):
        return True
    return False


# Rational functions over Q(t): normalized pair (num_poly, den_poly) where
# den_poly is primitive integer-like monic (actually monic with positive lc=1)
# and gcd(num, den) = 1.

def rf_norm(num, den=(Fraction(1, 1),)):
    """Normalize rational function (num, den) in Q(t); fail closed on den == 0."""
    n = poly_trim(num)
    d = poly_trim(den)
    if not d:
        raise ZeroDivisionError("Zero denominator in rational function")
    if not n:
        return (), (Fraction(1, 1),)
    g = poly_gcd(n, d)
    if len(g) > 1:
        n, r1 = poly_divmod(n, g)
        d, r2 = poly_divmod(d, g)
        if r1 or r2:
            raise VerificationError("Exact GCD division remainder nonzero")
    lc_d = d[-1]
    n = tuple(x / lc_d for x in n)
    d = tuple(x / lc_d for x in d)
    return n, d


def rf_const(c):
    cv = to_frac(c)
    if cv == 0:
        return (), (Fraction(1, 1),)
    return (cv,), (Fraction(1, 1),)


def rf_var():
    return (Fraction(0, 1), Fraction(1, 1)), (Fraction(1, 1),)


def rf_is_zero(r):
    return len(r[0]) == 0


def rf_add(a, b):
    return rf_norm(poly_add(poly_mul(a[0], b[1]), poly_mul(b[0], a[1])), poly_mul(a[1], b[1]))


def rf_sub(a, b):
    return rf_norm(poly_sub(poly_mul(a[0], b[1]), poly_mul(b[0], a[1])), poly_mul(a[1], b[1]))


def rf_neg(a):
    return poly_neg(a[0]), a[1]


def rf_mul(a, b):
    return rf_norm(poly_mul(a[0], b[0]), poly_mul(a[1], b[1]))


def rf_div(a, b):
    if rf_is_zero(b):
        raise ZeroDivisionError("Division by zero rational function")
    return rf_norm(poly_mul(a[0], b[1]), poly_mul(a[1], b[0]))


def rf_eq(a, b):
    return rf_norm(a[0], a[1]) == rf_norm(b[0], b[1])


def rf_validate_sym_matrix(mat):
    if not isinstance(mat, (list, tuple)) or len(mat) == 0:
        raise ValueError("RF matrix must be non-empty")
    n = len(mat)
    out = []
    for row in mat:
        if len(row) != n:
            raise ValueError("RF matrix ragged")
        out.append([rf_norm(x[0], x[1]) for x in row])
    for i in range(n):
        for j in range(i + 1, n):
            if out[i][j] != out[j][i]:
                raise ValueError(f"RF matrix not symmetric at ({i}, {j})")
    return out


def rf_ldlt_exact(mat):
    """Exact symbolic LDL^T over Q(t) (pivoting sequentially, allowing zero rows)."""
    a = rf_validate_sym_matrix(mat)
    n = len(a)
    pivots = [rf_const(0)] * n
    rank = 0
    for k in range(n):
        piv = a[k][k]
        if rf_is_zero(piv):
            for j in range(k + 1, n):
                if not rf_is_zero(a[k][j]):
                    raise ValueError(f"Symbolic zero pivot at {k} with nonzero off-diagonal at {j}")
            pivots[k] = rf_const(0)
            continue
        pivots[k] = piv
        rank += 1
        for i in range(k + 1, n):
            lik = rf_div(a[i][k], piv)
            if not rf_is_zero(lik):
                for j in range(i, n):
                    val = rf_sub(a[i][j], rf_mul(lik, a[k][j]))
                    a[i][j] = val
                    a[j][i] = val
            a[i][k] = rf_const(0)
            a[k][i] = rf_const(0)
    return pivots, rank


def rf_quad_sym_outer(u, v):
    n = len(u)
    half = rf_const(Fraction(1, 2))
    return [
        [rf_mul(half, rf_add(rf_mul(u[i], v[j]), rf_mul(u[j], v[i]))) for j in range(n)]
        for i in range(n)
    ]


def rf_quad_norm_sq(u):
    return rf_quad_sym_outer(u, u)


def rf_mat_sub(a, b):
    n = len(a)
    return [[rf_sub(a[i][j], b[i][j]) for j in range(n)] for i in range(n)]


def rf_mat_add(a, b):
    n = len(a)
    return [[rf_add(a[i][j], b[i][j]) for j in range(n)] for i in range(n)]


def rf_mat_scale(c, a):
    return [[rf_mul(c, x) for x in r] for r in a]


def rf_mat_congruence(s_mat, p_mat):
    m = len(p_mat)
    n = len(s_mat[0])
    ps = [[rf_const(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            acc = rf_const(0)
            for k in range(m):
                acc = rf_add(acc, rf_mul(p_mat[i][k], s_mat[k][j]))
            ps[i][j] = acc
    out = [[rf_const(0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            acc = rf_const(0)
            for k in range(m):
                acc = rf_add(acc, rf_mul(s_mat[k][i], ps[k][j]))
            out[i][j] = acc
    return out


# ============================================================================
# Core 3-Block ADMM PEP / Lyapunov residual matrix builders (exact Fraction & Q(tau))
# State basis (len 6): s_k = [p, d2, d3, r, v2, v3]
# Step basis  (len 9): e_k = [p, d2, d3, r, v2, v3, r', v2', v3']
# ============================================================================

def build_admm3_step_vectors_frac(tau):
    """Exact linear forms for 3-block ADMM step variables in basis e_k (len 9)."""
    t = to_frac(tau)
    if t <= 0:
        raise ValueError("tau must be strictly positive")
    z = Fraction(0, 1)
    one = Fraction(1, 1)
    m1 = Fraction(-1, 1)
    # e = [p, d2, d3, r, v2, v3, r', v2', v3']
    d1 = [z, m1, m1, one, z, z, z, z, z]
    d2 = [z, one, z, z, z, z, z, z, z]
    d3 = [z, z, one, z, z, z, z, z, z]
    d1p = [z, m1, m1, z, z, z, one, m1, m1]
    d2p = [z, one, z, z, z, z, z, one, z]
    d3p = [z, z, one, z, z, z, z, z, one]
    v1p = [z, z, z, m1, z, z, one, m1, m1]
    v2p = [z, z, z, z, z, z, z, one, z]
    v3p = [z, z, z, z, z, z, z, z, one]
    g3p = [one, z, z, z, z, z, m1, z, z]
    g2p = [one, z, z, z, z, z, m1, z, one]
    g1p = [one, z, z, z, z, z, m1, one, one]
    g3 = [one, z, z, t - one, z, z, z, z, z]
    g2 = [one, z, z, t - one, z, one, z, z, z]
    g1 = [one, z, z, t - one, one, one, z, z, z]
    s_curr = [[one if i == j else z for j in range(9)] for i in range(6)]
    s_next = [
        [one, z, z, z, z, z, -t, z, z],    # p' = p - tau * r'
        [z, one, z, z, z, z, z, one, z],   # d2' = d2 + v2'
        [z, z, one, z, z, z, z, z, one],   # d3' = d3 + v3'
        [z, z, z, z, z, z, one, z, z],     # r'
        [z, z, z, z, z, z, z, one, z],     # v2'
        [z, z, z, z, z, z, z, z, one],     # v3'
    ]
    return {
        "d": (d1, d2, d3),
        "dp": (d1p, d2p, d3p),
        "vp": (v1p, v2p, v3p),
        "gp": (g1p, g2p, g3p),
        "g": (g1, g2, g3),
        "s_curr": s_curr,
        "s_next": s_next,
    }


def build_dissipation_matrix_frac(p_mat, tau, c_vec, delta, d_vec):
    """Compute exact 9x9 dissipation matrix D for convex/monotone 3-block ADMM.

    V_k - V_{k+1} = sum_i (C_{1,i} + (delta+d_i)*C_{2a,i} + d_i*C_{2b,i})
                    + sum_i h_tilde_i^{k+1} + e_k^T D e_k.
    When delta = 0, h_tilde cancels identically (monotone inclusion setting).
    """
    p = validate_sym_matrix(p_mat, expected_dim=6)
    t = to_frac(tau)
    del_v = to_frac(delta)
    if del_v < 0:
        raise ValueError("delta must be >= 0")
    if len(c_vec) != 3 or len(d_vec) != 3:
        raise ValueError("c_vec and d_vec must have length 3")
    cs = [to_frac(x) for x in c_vec]
    ds = [to_frac(x) for x in d_vec]
    if any(x < 0 for x in cs) or any(x < 0 for x in ds):
        raise ValueError("c_vec and d_vec must be componentwise >= 0")

    v = build_admm3_step_vectors_frac(t)
    d_mat = mat_sub(mat_congruence(v["s_curr"], p), mat_congruence(v["s_next"], p))
    half = Fraction(1, 2)

    for i in range(3):
        ci = cs[i]
        di = ds[i]
        bi = del_v + di
        # C_{1,i}: <dp_i, gp_i> - ci * ||dp_i||^2
        c1 = mat_sub(quad_sym_outer(v["dp"][i], v["gp"][i]), mat_scale(ci, quad_norm_sq(v["dp"][i])))
        # C_{2a,i}: <vp_i, gp_i> - (ci/2)*||vp_i||^2 - (ci/2)*(||dp_i||^2 - ||d_i||^2)
        c2a = mat_sub(
            quad_sym_outer(v["vp"][i], v["gp"][i]),
            mat_scale(
                half * ci,
                mat_sub(mat_add(quad_norm_sq(v["vp"][i]), quad_norm_sq(v["dp"][i])), quad_norm_sq(v["d"][i])),
            ),
        )
        # C_{2b,i}: <-vp_i, g_i> - (ci/2)*||vp_i||^2 + (ci/2)*(||dp_i||^2 - ||d_i||^2)
        neg_vp = [-x for x in v["vp"][i]]
        c2b = mat_sub(
            quad_sym_outer(neg_vp, v["g"][i]),
            mat_scale(
                half * ci,
                mat_sub(mat_add(quad_norm_sq(v["vp"][i]), quad_norm_sq(v["d"][i])), quad_norm_sq(v["dp"][i])),
            ),
        )
        d_mat = mat_sub(d_mat, c1)
        d_mat = mat_sub(d_mat, mat_scale(bi, c2a))
        d_mat = mat_sub(d_mat, mat_scale(di, c2b))
    return d_mat


def build_dissipation_matrix_rf(p_mat, c_vec, delta_rf, d_vec_rf):
    """Exact symbolic 9x9 dissipation matrix D(tau) over Q(tau)."""
    t = rf_var()
    z = rf_const(0)
    one = rf_const(1)
    m1 = rf_const(-1)
    half = rf_const(Fraction(1, 2))
    tm1 = rf_sub(t, one)

    d_vecs = (
        [z, m1, m1, one, z, z, z, z, z],
        [z, one, z, z, z, z, z, z, z],
        [z, z, one, z, z, z, z, z, z],
    )
    dp_vecs = (
        [z, m1, m1, z, z, z, one, m1, m1],
        [z, one, z, z, z, z, z, one, z],
        [z, z, one, z, z, z, z, z, one],
    )
    vp_vecs = (
        [z, z, z, m1, z, z, one, m1, m1],
        [z, z, z, z, z, z, z, one, z],
        [z, z, z, z, z, z, z, z, one],
    )
    gp_vecs = (
        [one, z, z, z, z, z, m1, one, one],
        [one, z, z, z, z, z, m1, z, one],
        [one, z, z, z, z, z, m1, z, z],
    )
    g_vecs = (
        [one, z, z, tm1, one, one, z, z, z],
        [one, z, z, tm1, z, one, z, z, z],
        [one, z, z, tm1, z, z, z, z, z],
    )
    s_curr = [[one if i == j else z for j in range(9)] for i in range(6)]
    s_next = [
        [one, z, z, z, z, z, rf_neg(t), z, z],
        [z, one, z, z, z, z, z, one, z],
        [z, z, one, z, z, z, z, z, one],
        [z, z, z, z, z, z, one, z, z],
        [z, z, z, z, z, z, z, one, z],
        [z, z, z, z, z, z, z, z, one],
    ]

    d_mat = rf_mat_sub(rf_mat_congruence(s_curr, p_mat), rf_mat_congruence(s_next, p_mat))
    for i in range(3):
        ci = c_vec[i]
        di = d_vec_rf[i]
        bi = rf_add(delta_rf, di)
        c1 = rf_mat_sub(
            rf_quad_sym_outer(dp_vecs[i], gp_vecs[i]),
            rf_mat_scale(ci, rf_quad_norm_sq(dp_vecs[i])),
        )
        c2a = rf_mat_sub(
            rf_quad_sym_outer(vp_vecs[i], gp_vecs[i]),
            rf_mat_scale(
                rf_mul(half, ci),
                rf_mat_sub(
                    rf_mat_add(rf_quad_norm_sq(vp_vecs[i]), rf_quad_norm_sq(dp_vecs[i])),
                    rf_quad_norm_sq(d_vecs[i]),
                ),
            ),
        )
        neg_vp = [rf_neg(x) for x in vp_vecs[i]]
        c2b = rf_mat_sub(
            rf_quad_sym_outer(neg_vp, g_vecs[i]),
            rf_mat_scale(
                rf_mul(half, ci),
                rf_mat_sub(
                    rf_mat_add(rf_quad_norm_sq(vp_vecs[i]), rf_quad_norm_sq(d_vecs[i])),
                    rf_quad_norm_sq(dp_vecs[i]),
                ),
            ),
        )
        d_mat = rf_mat_sub(d_mat, c1)
        d_mat = rf_mat_sub(d_mat, rf_mat_scale(bi, c2a))
        d_mat = rf_mat_sub(d_mat, rf_mat_scale(di, c2b))
    return d_mat


# ============================================================================
# Exact 2D Gaussian-rational arithmetic (a + b*i) for Schur-Cohn tests
# ============================================================================

def to_g(x):
    """Validate and coerce a 2-tuple/list to an exact Gaussian rational (Fraction, Fraction)."""
    if not isinstance(x, (tuple, list)) or len(x) != 2:
        raise TypeError("Gaussian rational must be a 2-tuple (re, im)")
    return (to_frac(x[0]), to_frac(x[1]))


def g_add(x, y):
    xx, yy = to_g(x), to_g(y)
    return (xx[0] + yy[0], xx[1] + yy[1])


def g_sub(x, y):
    xx, yy = to_g(x), to_g(y)
    return (xx[0] - yy[0], xx[1] - yy[1])


def g_mul(x, y):
    xx, yy = to_g(x), to_g(y)
    return (xx[0] * yy[0] - xx[1] * yy[1], xx[0] * yy[1] + xx[1] * yy[0])


def g_conj(x):
    xx = to_g(x)
    return (xx[0], -xx[1])


def g_abs_sq(x):
    xx = to_g(x)
    return xx[0] * xx[0] + xx[1] * xx[1]


def g_div(x, y):
    xx, yy = to_g(x), to_g(y)
    den = g_abs_sq(yy)
    if den == 0:
        raise ZeroDivisionError("Division by zero Gaussian rational")
    num = g_mul(xx, g_conj(yy))
    return (num[0] / den, num[1] / den)


def schur_margin_tau1(z1, z2, z3):
    """Exact Schur-Cohn stability margin at tau = 1 for T_j = z_j*I on R^2.

    Quadratic (dividing out r=0): A*r^2 - (A + 1 - e2)*r + 1 = 0,
    where A = (1+z1)(1+z2)(1+z3), e2 = z1*z2 + z1*z3 + z2*z3.
    Both roots satisfy |r| < 1 iff M = |A|^2 - 1 > 0 and S = 2*M*Re(D) - |D|^2 > 0,
    where D = conj(A)*e2 - conj(e2).
    Returns (M, S).
    """
    one = (Fraction(1, 1), Fraction(0, 1))
    zs = []
    for z in (z1, z2, z3):
        if not isinstance(z, (tuple, list)) or len(z) != 2:
            raise TypeError("Gaussian rational must be a 2-tuple (re, im)")
        re, im = to_frac(z[0]), to_frac(z[1])
        if re < 0:
            raise ValueError("Maximally monotone operator requires Re(z_j) >= 0")
        zs.append((re, im))
    a_val = g_mul(g_mul(g_add(one, zs[0]), g_add(one, zs[1])), g_add(one, zs[2]))
    e2 = g_add(g_add(g_mul(zs[0], zs[1]), g_mul(zs[0], zs[2])), g_mul(zs[1], zs[2]))
    m_val = g_abs_sq(a_val) - Fraction(1, 1)
    d_val = g_sub(g_mul(g_conj(a_val), e2), g_conj(e2))
    s_val = Fraction(2, 1) * m_val * d_val[0] - g_abs_sq(d_val)
    return m_val, s_val


# ============================================================================
# Exact 3x3 real quadratic converse polynomial & Hurwitz determinant (Theorem 1)
# ============================================================================

def poly_det_3x3(m):
    """Exact determinant of a 3x3 matrix of polynomials in Q[r]."""
    if len(m) != 3 or any(len(row) != 3 for row in m):
        raise ValueError("Expected 3x3 polynomial matrix")
    t0 = poly_mul(m[0][0], poly_sub(poly_mul(m[1][1], m[2][2]), poly_mul(m[1][2], m[2][1])))
    t1 = poly_mul(m[0][1], poly_sub(poly_mul(m[1][0], m[2][2]), poly_mul(m[1][2], m[2][0])))
    t2 = poly_mul(m[0][2], poly_sub(poly_mul(m[1][0], m[2][1]), poly_mul(m[1][1], m[2][0])))
    return poly_add(poly_sub(t0, t1), t2)


def admm3_quadratic_charpoly(tau, c_vec, eps):
    """Exact characteristic polynomial det(M_3(r)) for 3-block ADMM on R_eps.

    R_eps = A^T A = (1 - eps)*1*1^T + eps*I_3, f_i(x_i) = (c_i/2)*x_i^2.
    For r != 0, an eigenmode x_i^{k+1} = r*x_i^k satisfies:
      (c_i + 1) r x_i + sum_{j<i} q r x_j + sum_{j>i} q x_j = - (tau r)/(r - 1) sum_j R_{ij} x_j.
    Multiplying each row by (r - 1) and factoring out (r - 1) appropriately gives
    row i of M_3(r):
      diag(i,i): c_i*r*(r-1) + r*(r + tau - 1)
      lower (j < i): q * r * (r + tau - 1)
      upper (j > i): q * ((tau + 1)*r - 1)
    where q = 1 - eps.
    """
    t = to_frac(tau)
    e = to_frac(eps)
    if t <= 0 or e <= 0 or e >= 1:
        raise ValueError("Require tau > 0 and 0 < eps < 1")
    if len(c_vec) != 3:
        raise ValueError("c_vec must have length 3")
    cs = [to_frac(x) for x in c_vec]
    if any(x < 0 for x in cs):
        raise ValueError("c_i must be >= 0")

    q = Fraction(1, 1) - e
    poly_a = (Fraction(0, 1), t - Fraction(1, 1), Fraction(1, 1))          # r*(r + tau - 1)
    poly_b = (Fraction(-1, 1), t + Fraction(1, 1))                         # (tau + 1)*r - 1
    poly_g = (Fraction(0, 1), Fraction(-1, 1), Fraction(1, 1))             # r*(r - 1)

    m = [[() for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i == j:
                m[i][j] = poly_add(poly_a, poly_mul((cs[i],), poly_g))
            elif j < i:
                m[i][j] = poly_mul((q,), poly_a)
            else:
                m[i][j] = poly_mul((q,), poly_b)
    return poly_det_3x3(m), poly_a, poly_b, poly_g


def mobius_transform_poly(poly_q):
    """Given deg-4 Q(r) = sum_{k=0}^4 a_k r^k, compute H(s) = (1-s)^4 Q((1+s)/(1-s)).

    H(s) = sum_{k=0}^4 a_k (1+s)^k (1-s)^{4-k} = h_0 + h_1 s + h_2 s^2 + h_3 s^3 + h_4 s^4.
    A root r with |r| > 1 maps to s = (r-1)/(r+1) with Re(s) > 0.
    """
    qq = list(poly_trim(poly_q))
    if len(qq) > 5:
        raise ValueError("mobius_transform_poly expects degree <= 4")
    qq = qq + [Fraction(0, 1)] * (5 - len(qq))
    p_plus = (Fraction(1, 1), Fraction(1, 1))    # 1 + s
    p_minus = (Fraction(1, 1), Fraction(-1, 1))  # 1 - s
    h = ()
    for k in range(5):
        term = (qq[k],)
        for _ in range(k):
            term = poly_mul(term, p_plus)
        for _ in range(4 - k):
            term = poly_mul(term, p_minus)
        h = poly_add(h, term)
    h_list = list(h) + [Fraction(0, 1)] * (5 - len(h))
    return tuple(h_list[:5])


def hurwitz_delta3(h_coeffs):
    """Exact 3rd Hurwitz determinant Delta_3 = h1*(h3*h2 - h4*h1) - h3^2*h0."""
    if len(h_coeffs) != 5:
        raise ValueError("Expected 5 coefficients (h0..h4)")
    h0, h1, h2, h3, h4 = [to_frac(x) for x in h_coeffs]
    return h1 * (h3 * h2 - h4 * h1) - h3 * h3 * h0


# ============================================================================
# Embedded Exact Rational 2-Block & 3-Block Certificates (Theorem 3, tau = 1)
# ============================================================================

EMBEDDED_CERTS = {
    "mon_2blk_12": {
        "c": ((3, 20), (3, 20), (0, 1)),
        "delta": (0, 1),
        "d": ((34, 625), (163, 400), (5727, 5000)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
            ((0, 1), (6317, 10000), (3861, 10000), (-181, 2000), (51, 2000), (-39, 1000)),
            ((0, 1), (3861, 10000), (837, 1250), (-761, 10000), (17, 200), (13, 500)),
            ((0, 1), (-181, 2000), (-761, 10000), (441, 1250), (-1633, 10000), (199, 5000)),
            ((0, 1), (51, 2000), (17, 200), (-1633, 10000), (1063, 5000), (113, 2500)),
            ((0, 1), (-39, 1000), (13, 500), (199, 5000), (113, 2500), (2257, 10000)),
        ),
    },
    "mon_2blk_13": {
        "c": ((3, 20), (0, 1), (3, 20)),
        "delta": (0, 1),
        "d": ((19, 1250), (3167, 5000), (2881, 2000)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
            ((0, 1), (2387, 5000), (671, 2500), (-621, 10000), (333, 10000), (37, 2500)),
            ((0, 1), (671, 2500), (731, 1000), (-119, 2000), (63, 625), (1083, 10000)),
            ((0, 1), (-621, 10000), (-119, 2000), (3577, 10000), (-1081, 10000), (203, 2500)),
            ((0, 1), (333, 10000), (63, 625), (-1081, 10000), (571, 5000), (-241, 10000)),
            ((0, 1), (37, 2500), (1083, 10000), (203, 2500), (-241, 10000), (43, 125)),
        ),
    },
    "mon_2blk_23": {
        "c": ((0, 1), (3, 20), (3, 20)),
        "delta": (0, 1),
        "d": ((223, 10000), (803, 1250), (10963, 10000)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
            ((0, 1), (3269, 5000), (148, 625), (-107, 10000), (-13, 5000), (-287, 5000)),
            ((0, 1), (148, 625), (1391, 2500), (57, 10000), (871, 10000), (133, 1250)),
            ((0, 1), (-107, 10000), (57, 10000), (2553, 10000), (-209, 2500), (359, 10000)),
            ((0, 1), (-13, 5000), (871, 10000), (-209, 2500), (797, 5000), (-153, 10000)),
            ((0, 1), (-287, 5000), (133, 1250), (359, 10000), (-153, 10000), (607, 2000)),
        ),
    },
    "conv_2blk_12": {
        "c": ((7, 100), (7, 100), (0, 1)),
        "delta": (49, 100),
        "d": ((47, 2000), (1563, 2500), (103, 80)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (-49, 200), (0, 1), (0, 1)),
            ((0, 1), (6439, 10000), (1971, 5000), (-821, 10000), (493, 10000), (-1, 10)),
            ((0, 1), (1971, 5000), (6483, 10000), (-11, 1250), (861, 10000), (-8, 625)),
            ((-49, 200), (-821, 10000), (-11, 1250), (183, 625), (-911, 10000), (-21, 5000)),
            ((0, 1), (493, 10000), (861, 10000), (-911, 10000), (3031, 10000), (91, 5000)),
            ((0, 1), (-1, 10), (-8, 625), (-21, 5000), (91, 5000), (2163, 5000)),
        ),
    },
    "conv_2blk_13": {
        "c": ((7, 100), (0, 1), (7, 100)),
        "delta": (49, 100),
        "d": ((0, 1), (4479, 5000), (3923, 2500)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (-49, 200), (0, 1), (0, 1)),
            ((0, 1), (2509, 5000), (164, 625), (-481, 10000), (71, 1250), (-407, 10000)),
            ((0, 1), (164, 625), (1649, 2500), (67, 2500), (611, 5000), (103, 2000)),
            ((-49, 200), (-481, 10000), (67, 2500), (1579, 5000), (-73, 1250), (131, 5000)),
            ((0, 1), (71, 1250), (611, 5000), (-73, 1250), (2407, 10000), (-29, 625)),
            ((0, 1), (-407, 10000), (103, 2000), (131, 5000), (-29, 625), (5119, 10000)),
        ),
    },
    "conv_2blk_23": {
        "c": ((0, 1), (7, 100), (7, 100)),
        "delta": (49, 100),
        "d": ((97, 5000), (4607, 5000), (11587, 10000)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (-49, 200), (0, 1), (0, 1)),
            ((0, 1), (1613, 2500), (156, 625), (-229, 5000), (117, 10000), (-497, 5000)),
            ((0, 1), (156, 625), (1007, 2000), (709, 10000), (577, 10000), (143, 2000)),
            ((-49, 200), (-229, 5000), (709, 10000), (1351, 5000), (0, 1), (-21, 5000)),
            ((0, 1), (117, 10000), (577, 10000), (0, 1), (1893, 10000), (-87, 10000)),
            ((0, 1), (-497, 5000), (143, 2000), (-21, 5000), (-87, 10000), (261, 500)),
        ),
    },
    "mon_3blk_123": {
        "c": ((93, 1000), (93, 1000), (93, 1000)),
        "delta": (0, 1),
        "d": ((51, 2000), (5461, 10000), (1209, 1000)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
            ((0, 1), (5763, 10000), (73, 250), (-53, 1000), (61, 5000), (-159, 5000)),
            ((0, 1), (73, 250), (3229, 5000), (-201, 5000), (58, 625), (733, 10000)),
            ((0, 1), (-53, 1000), (-201, 5000), (201, 625), (-47, 400), (113, 2000)),
            ((0, 1), (61, 5000), (58, 625), (-47, 400), (1639, 10000), (37, 5000)),
            ((0, 1), (-159, 5000), (733, 10000), (113, 2000), (37, 5000), (2909, 10000)),
        ),
    },
    "conv_3blk_123": {
        "c": ((9, 200), (9, 200), (9, 200)),
        "delta": (49, 100),
        "d": ((963, 10000), (9003, 10000), (359, 250)),
        "P": (
            ((1, 2), (0, 1), (0, 1), (-49, 200), (0, 1), (0, 1)),
            ((0, 1), (5863, 10000), (2987, 10000), (-301, 5000), (91, 2000), (-337, 5000)),
            ((0, 1), (2987, 10000), (377, 625), (11, 400), (939, 10000), (199, 5000)),
            ((-49, 200), (-301, 5000), (11, 400), (3361, 10000), (-343, 5000), (47, 2500)),
            ((0, 1), (91, 2000), (939, 10000), (-343, 5000), (2941, 10000), (-1, 2500)),
            ((0, 1), (-337, 5000), (199, 5000), (47, 2500), (-1, 2500), (1267, 2500)),
        ),
    },
}


# ============================================================================
# Section 0: Negative Controls (Fail-Closed Validation & Indefiniteness Rejection)
# ============================================================================

def expect_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return True
    return False


def verify_section_0_negative_controls():
    check(expect_raises(TypeError, to_frac, True), "to_frac must reject bool")
    check(expect_raises(TypeError, to_frac, "1/2"), "to_frac must reject str")
    check(expect_raises(TypeError, to_frac, None), "to_frac must reject None")
    check(expect_raises(ZeroDivisionError, frac_pair, (1, 0)), "frac_pair must reject zero den")
    check(expect_raises(TypeError, frac_pair, (True, 2)), "frac_pair must reject bool")
    check(expect_raises(ValueError, validate_sym_matrix, []), "empty matrix rejected")
    check(expect_raises(ValueError, validate_sym_matrix, [[1, 2], [3, 4]]), "asymmetric matrix rejected")
    check(expect_raises(ValueError, validate_sym_matrix, [[1, 2], [2]]), "ragged matrix rejected")
    check(expect_raises(ValueError, ldlt_exact, [[1, 2], [2, 1]]), "indefinite 2x2 rejected")
    check(
        expect_raises(ValueError, ldlt_exact, [[0, 1], [1, 1]]),
        "zero pivot with nonzero off-diagonal rejected",
    )
    check(
        expect_raises(ValueError, ldlt_exact, [[1, 0], [0, 0]], require_pd=True),
        "singular PSD matrix rejected when require_pd=True",
    )
    check(expect_raises(ZeroDivisionError, poly_divmod, (1,), ()), "zero polynomial divisor rejected")
    check(expect_raises(ZeroDivisionError, rf_norm, (1,), ()), "zero rational denominator rejected")
    check(
        expect_raises(ValueError, schur_margin_tau1, (-1, 0), (0, 0), (0, 0)),
        "negative Re(z) rejected by schur_margin_tau1",
    )
    # Negative control: Block 3 convex Lyapunov at c_3 = 1/5 < 1/4 (tau = 1) MUST FAIL LDL^T!
    p3_t1 = [
        [Fraction(1, 2), Fraction(0, 1), Fraction(0, 1), Fraction(-1, 4), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(7, 16), Fraction(1, 8), Fraction(0, 1), Fraction(1, 4)],
        [Fraction(-1, 4), Fraction(0, 1), Fraction(1, 8), Fraction(1, 4), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(1, 4), Fraction(0, 1), Fraction(0, 1), Fraction(1, 2)],
    ]
    d3_bad = build_dissipation_matrix_frac(
        p3_t1,
        Fraction(1, 1),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1, 5)),
        Fraction(1, 2),
        (Fraction(0, 1), Fraction(1, 1), Fraction(5, 4)),
    )
    check(
        expect_raises(ValueError, ldlt_exact, d3_bad),
        "Block 3 Lyapunov at c3=1/5 < 1/4 must fail exact PSD check",
    )
    # Negative control: Monotone Block 3 at c3 = 2/5 < 1/2 MUST FAIL!
    p_mon3 = [
        [Fraction(1, 2), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1), Fraction(1, 2)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1), Fraction(1, 2)],
    ]
    d_mon3_bad = build_dissipation_matrix_frac(
        p_mon3,
        Fraction(1, 1),
        (Fraction(0, 1), Fraction(0, 1), Fraction(2, 5)),
        Fraction(0, 1),
        (Fraction(0, 1), Fraction(1, 1), Fraction(1, 1)),
    )
    check(
        expect_raises(ValueError, ldlt_exact, d_mon3_bad),
        "Monotone Block 3 Lyapunov at c3=2/5 < 1/2 must fail exact PSD check",
    )
    check(
        not rf_positive_on_half_open_0_1(rf_norm((Fraction(-1, 1),), (Fraction(1, 1),))),
        "rf_positive_on_half_open_0_1 must reject negative rational function",
    )
    check(
        not rf_positive_on_half_open_0_1(rf_norm((Fraction(1, 1), Fraction(-2, 1)), (Fraction(1, 1),))),
        "rf_positive_on_half_open_0_1 must reject 1 - 2t (changes sign on (0, 1])",
    )
    # Regression/negative controls: g_div exact Fraction return (no floats) & Bernstein degree validation
    gd_res = g_div((1, 0), (3, 0))
    check(
        isinstance(gd_res[0], Fraction)
        and isinstance(gd_res[1], Fraction)
        and gd_res == (Fraction(1, 3), Fraction(0, 1)),
        f"g_div((1, 0), (3, 0)) must return exact (Fraction(1, 3), Fraction(0, 1)), got {gd_res!r}",
    )
    check(expect_raises(ZeroDivisionError, g_div, (1, 0), (0, 0)), "g_div must reject zero divisor")
    check(
        expect_raises(ValueError, bernstein_coeffs_unit_interval, (), -1),
        "bernstein_coeffs_unit_interval must reject negative degree for zero polynomial",
    )
    check(
        expect_raises(ValueError, bernstein_coeffs_unit_interval, (), True),
        "bernstein_coeffs_unit_interval must reject bool degree for zero polynomial",
    )
    # Negative control: naive uncapped eps = 2 at Block 1, tau = 1 with +(eps/2)||v3||^2 MUST FAIL LDL^T!
    z0 = Fraction(0, 1)
    one0 = Fraction(1, 1)
    eps_raw = Fraction(2, 1)
    eta_raw = Fraction(1, 200)
    del_raw = Fraction(1, 2) - eta_raw
    p1_nat_bad = [
        [Fraction(1, 2), z0, z0, -Fraction(1, 2) * del_raw, z0, z0],
        [z0, Fraction(1, 2), z0, z0, z0, z0],
        [z0, z0, Fraction(1, 2) + Fraction(1, 2) * del_raw * eps_raw, Fraction(-3, 8), Fraction(-1, 8), z0],
        [-Fraction(1, 2) * del_raw, z0, Fraction(-3, 8), Fraction(1, 2) * del_raw + Fraction(3, 8), z0, z0],
        [z0, z0, Fraction(-1, 8), z0, Fraction(1, 4), z0],
        [z0, z0, z0, z0, z0, Fraction(3, 8) + Fraction(1, 2) * eps_raw],
    ]
    t_f0 = [
        [one0, z0, z0, z0, z0, z0],
        [z0, z0, one0, z0, z0, z0],
        [z0, -one0, -one0, one0, z0, z0],
        [z0, z0, z0, one0, z0, z0],
        [z0, z0, z0, z0, one0, z0],
        [z0, z0, z0, z0, z0, one0],
    ]
    d1_bad = build_dissipation_matrix_frac(
        mat_congruence(t_f0, p1_nat_bad),
        one0,
        (Fraction(1, 4) + eps_raw, z0, z0),
        del_raw,
        (z0, Fraction(3, 4), Fraction(7, 4)),
    )
    check(
        expect_raises(ValueError, ldlt_exact, d1_bad),
        "Naive uncapped eps=2 at Block 1 tau=1 must fail exact PSD check (requires small-eps' cap)",
    )
    print("[PASS] Section 0: All 23 fail-closed negative and regression controls verified.")


# ============================================================================
# Section 1: Theorem 1 Sufficiency — Symbolic Q(tau) LDL^T for ALL 3 Blocks
# ============================================================================

def build_convex_block_matrices_rf(block_idx):
    """Return (P_rf, d_rf, c_rf, delta_rf) in state basis [p, d2, d3, r, v2, v3] over Q(tau).

    For block_idx == 1, we also transform from the natural basis [p, d3, d1, r, v2, v3]
    via d1 = r - d2 - d3 into [p, d2, d3, r, v2, v3] (and verify both bases).
    """
    t = rf_var()
    z = rf_const(0)
    one = rf_const(1)
    inv_t = rf_div(one, t)
    delta = rf_sub(inv_t, rf_const(Fraction(1, 2)))
    c_val = rf_mul(rf_const(Fraction(1, 4)), t)

    if block_idx == 3:
        d_rf = (z, inv_t, rf_add(inv_t, rf_const(Fraction(1, 4))))
        c_rf = (z, z, c_val)
        p00 = rf_div(rf_const(Fraction(1, 2)), t)
        p03 = rf_mul(rf_const(Fraction(-1, 2)), delta)
        p11 = rf_const(Fraction(1, 2))
        p22 = rf_add(rf_const(Fraction(3, 8)), rf_mul(rf_const(Fraction(1, 16)), t))
        p23 = rf_mul(rf_const(Fraction(1, 8)), t)
        p25 = rf_const(Fraction(1, 4))
        p33 = rf_mul(rf_const(Fraction(1, 2)), delta)
        p55 = rf_div(rf_const(Fraction(1, 2)), t)
        p_rf = [
            [p00, z, z, p03, z, z],
            [z, p11, z, z, z, z],
            [z, z, p22, p23, z, p25],
            [p03, z, p23, p33, z, z],
            [z, z, z, z, z, z],
            [z, z, p25, z, z, p55],
        ]
        return p_rf, d_rf, c_rf, delta

    if block_idx == 2:
        d_rf = (z, rf_sub(inv_t, rf_const(Fraction(1, 4))), inv_t)
        c_rf = (z, c_val, z)
        p00 = rf_div(rf_const(Fraction(1, 2)), t)
        p03 = rf_mul(rf_const(Fraction(-1, 2)), delta)
        # (1/2)||d2 + d3||^2 + P_extra
        p11 = rf_add(rf_const(Fraction(7, 8)), rf_mul(rf_const(Fraction(3, 16)), t))
        p12 = rf_const(Fraction(1, 2))
        p13 = rf_mul(rf_const(Fraction(-1, 8)), t)
        p15 = rf_const(Fraction(-1, 4))
        p22 = rf_const(Fraction(1, 2))
        p33 = rf_mul(rf_const(Fraction(1, 2)), delta)
        p44 = rf_div(rf_const(Fraction(1, 4)), t)
        p55 = rf_div(rf_const(Fraction(1, 2)), t)
        p_rf = [
            [p00, z, z, p03, z, z],
            [z, p11, p12, p13, z, p15],
            [z, p12, p22, z, z, z],
            [p03, p13, z, p33, z, z],
            [z, z, z, z, p44, z],
            [z, p15, z, z, z, p55],
        ]
        return p_rf, d_rf, c_rf, delta

    if block_idx == 1:
        d_rf = (
            z,
            rf_sub(inv_t, rf_const(Fraction(1, 4))),
            rf_sub(rf_mul(rf_const(2), inv_t), rf_const(Fraction(1, 4))),
        )
        c_rf = (c_val, z, z)
        # In natural basis u = [p, d3, d1, r, v2, v3]:
        p00 = rf_div(rf_const(Fraction(1, 2)), t)
        p03 = rf_mul(rf_const(Fraction(-1, 2)), delta)
        p11 = rf_const(Fraction(1, 2))
        p22 = rf_add(rf_const(Fraction(3, 8)), rf_mul(rf_const(Fraction(1, 8)), t))
        p23 = rf_add(rf_const(Fraction(-1, 2)), rf_mul(rf_const(Fraction(1, 8)), t))
        p24 = rf_const(Fraction(-1, 8))
        p33 = rf_add(
            rf_mul(rf_const(Fraction(1, 2)), delta),
            rf_sub(rf_const(Fraction(1, 2)), rf_mul(rf_const(Fraction(1, 8)), t)),
        )
        p44 = rf_div(rf_const(Fraction(1, 4)), t)
        p55 = rf_sub(rf_div(rf_const(Fraction(1, 2)), t), rf_const(Fraction(1, 8)))
        p_nat = [
            [p00, z, z, p03, z, z],
            [z, p11, z, z, z, z],
            [z, z, p22, p23, p24, z],
            [p03, z, p23, p33, z, z],
            [z, z, p24, z, p44, z],
            [z, z, z, z, z, p55],
        ]
        # Transform u = T * s where s = [p, d2, d3, r, v2, v3], d1 = r - d2 - d3
        m1 = rf_const(-1)
        t_mat = [
            [one, z, z, z, z, z],
            [z, z, one, z, z, z],
            [z, m1, m1, one, z, z],
            [z, z, z, one, z, z],
            [z, z, z, z, one, z],
            [z, z, z, z, z, one],
        ]
        p_std = rf_mat_congruence(t_mat, p_nat)
        return p_std, d_rf, c_rf, delta, p_nat

    raise ValueError("block_idx must be 1, 2, or 3")


def verify_section_1_theorem1_sufficiency():
    # --- Block 3 symbolic Q(tau) check ---
    p3, d3_rf, c3_rf, del3 = build_convex_block_matrices_rf(3)
    piv_p3, rk_p3 = rf_ldlt_exact(p3)
    check(rk_p3 == 5, f"Block 3 P(tau) rank expected 5, got {rk_p3}")
    expected_piv_p3 = [
        rf_norm((Fraction(1, 1),), (Fraction(0, 1), Fraction(2, 1))),
        rf_const(Fraction(1, 2)),
        rf_norm((Fraction(6, 1), Fraction(1, 1)), (Fraction(16, 1),)),
        rf_norm((Fraction(12, 1), Fraction(-4, 1), Fraction(-3, 1)), (Fraction(48, 1), Fraction(8, 1))),
        rf_const(0),
        rf_norm(
            (Fraction(12, 1), Fraction(-8, 1), Fraction(-1, 1)),
            (Fraction(0, 1), Fraction(24, 1), Fraction(-8, 1), Fraction(-6, 1)),
        ),
    ]
    for idx, (got, exp) in enumerate(zip(piv_p3, expected_piv_p3, strict=True)):
        check(rf_eq(got, exp), f"Block 3 P(tau) pivot[{idx}] mismatch: {got} vs {exp}")
        if not rf_is_zero(got):
            check(rf_positive_on_half_open_0_1(got), f"Block 3 P pivot[{idx}] not >0 on (0,1]")

    d_mat3 = build_dissipation_matrix_rf(p3, c3_rf, del3, d3_rf)
    # Verify p^k row/col (index 0) is identically zero!
    for j in range(9):
        check(rf_is_zero(d_mat3[0][j]), f"Block 3 D[0][{j}] must cancel p^k identically")
    # Also verify inactive columns d2 (idx 1) and v2 (idx 4) are identically zero for Block 3
    for idx in (1, 4):
        for j in range(9):
            check(rf_is_zero(d_mat3[idx][j]), f"Block 3 D[{idx}][{j}] expected zero")
    # Extract active 6x6 submatrix [d3, r, v3, r', v2', v3'] = indices [2, 3, 5, 6, 7, 8]
    act3 = [2, 3, 5, 6, 7, 8]
    d3_sub = [[d_mat3[i][j] for j in act3] for i in act3]
    # Reorder so non-zero pivots appear cleanly without zero-row obstruction: [r', r, v3', v3, v2', d3]
    ord3 = [6, 3, 8, 5, 7, 2]
    d3_ord = [[d_mat3[i][j] for j in ord3] for i in ord3]
    piv_d3, rk_d3 = rf_ldlt_exact(d3_ord)
    check(rk_d3 == 4, f"Block 3 D(tau) rank expected 4, got {rk_d3}")
    nz_d3 = [p for p in piv_d3 if not rf_is_zero(p)]
    check(len(nz_d3) == 4, "Block 3 D(tau) must have 4 nonzero pivots")
    for idx, pv in enumerate(nz_d3):
        check(rf_positive_on_half_open_0_1(pv), f"Block 3 D_ord pivot[{idx}] not >0 on (0,1]")

    piv_d3_nat, rk_d3_nat = rf_ldlt_exact(d3_sub)
    check(rk_d3_nat == 4, "Block 3 D_sub rank expected 4")
    expected_d3_nat = [
        rf_norm((Fraction(0, 1), Fraction(1, 1)), (Fraction(4, 1),)),  # tau/4
        rf_norm((Fraction(8, 1), Fraction(-4, 1), Fraction(-1, 1)), (Fraction(0, 1), Fraction(16, 1))),
        rf_norm(
            (Fraction(4, 1), Fraction(-2, 1), Fraction(-1, 1)),
            (Fraction(0, 1), Fraction(16, 1), Fraction(-8, 1), Fraction(-2, 1)),
        ),
        rf_const(0),
        rf_const(0),
        rf_norm(
            (Fraction(16, 1), Fraction(-4, 1), Fraction(-7, 1), Fraction(-1, 1)),
            (Fraction(0, 1), Fraction(32, 1), Fraction(-16, 1), Fraction(-8, 1)),
        ),
    ]
    nz_d3_nat = [p for p in piv_d3_nat if not rf_is_zero(p)]
    expected_d3_nz = [p for p in expected_d3_nat if not rf_is_zero(p)]
    for idx, (got, exp) in enumerate(zip(nz_d3_nat, expected_d3_nz, strict=True)):
        check(rf_eq(got, exp), f"Block 3 D_sub nz-pivot[{idx}] mismatch: {got} vs {exp}")
        check(rf_positive_on_half_open_0_1(got), f"Block 3 D_sub nz-pivot[{idx}] not >0 on (0,1]")

    # Explicit 4-square SOS check for Block 3 at tau = 1:
    # e^T D^(3)(1) e = (1/4)||r - r' + (1/2)d3 + v2' + v3'||^2 + (1/2)||v3'||^2
    #                + (1/2)||v3 + (1/2)d3 + v2'||^2 + (1/16)||d3 + 2 v2'||^2
    z = Fraction(0, 1)
    one = Fraction(1, 1)
    half = Fraction(1, 2)
    p3_t1 = [
        [half, z, z, Fraction(-1, 4), z, z],
        [z, half, z, z, z, z],
        [z, z, Fraction(7, 16), Fraction(1, 8), z, Fraction(1, 4)],
        [Fraction(-1, 4), z, Fraction(1, 8), Fraction(1, 4), z, z],
        [z, z, z, z, z, z],
        [z, z, Fraction(1, 4), z, z, half],
    ]
    d3_t1 = build_dissipation_matrix_frac(
        p3_t1, one, (z, z, Fraction(1, 4)), half, (z, one, Fraction(5, 4))
    )
    sq1 = [z, z, half, one, z, z, Fraction(-1, 1), one, one]
    sq2 = [z, z, z, z, z, z, z, z, one]
    sq3 = [z, z, half, z, z, one, z, one, z]
    sq4 = [z, z, one, z, z, z, z, Fraction(2, 1), z]
    sos3 = mat_add(
        mat_add(mat_scale(Fraction(1, 4), quad_norm_sq(sq1)), mat_scale(half, quad_norm_sq(sq2))),
        mat_add(mat_scale(half, quad_norm_sq(sq3)), mat_scale(Fraction(1, 16), quad_norm_sq(sq4))),
    )
    check(d3_t1 == sos3, "Block 3 tau=1 exact 4-square SOS identity mismatch")

    # --- Block 2 symbolic Q(tau) check ---
    p2, d2_rf, c2_rf, del2 = build_convex_block_matrices_rf(2)
    piv_p2, rk_p2 = rf_ldlt_exact(p2)
    check(rk_p2 == 6, f"Block 2 P(tau) rank expected 6, got {rk_p2}")
    expected_piv_p2 = [
        rf_norm((Fraction(1, 1),), (Fraction(0, 1), Fraction(2, 1))),
        rf_norm((Fraction(14, 1), Fraction(3, 1)), (Fraction(16, 1),)),
        rf_norm((Fraction(6, 1), Fraction(3, 1)), (Fraction(28, 1), Fraction(6, 1))),
        rf_norm((Fraction(12, 1), Fraction(0, 1), Fraction(-5, 1)), (Fraction(48, 1), Fraction(24, 1))),
        rf_norm((Fraction(1, 1),), (Fraction(0, 1), Fraction(4, 1))),
        rf_norm(
            (Fraction(12, 1), Fraction(-4, 1), Fraction(-3, 1)),
            (Fraction(0, 1), Fraction(24, 1), Fraction(0, 1), Fraction(-10, 1)),
        ),
    ]
    for idx, (got, exp) in enumerate(zip(piv_p2, expected_piv_p2, strict=True)):
        check(rf_eq(got, exp), f"Block 2 P(tau) pivot[{idx}] mismatch: {got} vs {exp}")
        check(rf_positive_on_half_open_0_1(got), f"Block 2 P pivot[{idx}] not >0 on (0,1]")

    d_mat2 = build_dissipation_matrix_rf(p2, c2_rf, del2, d2_rf)
    for j in range(9):
        check(rf_is_zero(d_mat2[0][j]), f"Block 2 D[0][{j}] must cancel p^k")
        check(rf_is_zero(d_mat2[2][j]), f"Block 2 D[2][{j}] (d3) expected zero")
    act2 = [1, 3, 4, 5, 6, 7, 8]
    d2_sub = [[d_mat2[i][j] for j in act2] for i in act2]
    piv_d2, rk_d2 = rf_ldlt_exact(d2_sub)
    check(rk_d2 == 5, f"Block 2 D(tau) rank expected 5, got {rk_d2}")
    nz_d2 = [p for p in piv_d2 if not rf_is_zero(p)]
    expected_d2_nz = [
        rf_norm((Fraction(0, 1), Fraction(1, 1)), (Fraction(4, 1),)),
        rf_norm((Fraction(8, 1), Fraction(-4, 1), Fraction(-1, 1)), (Fraction(0, 1), Fraction(16, 1))),
        rf_norm((Fraction(1, 1),), (Fraction(0, 1), Fraction(4, 1))),
        rf_norm(
            (Fraction(4, 1), Fraction(-2, 1), Fraction(-1, 1)),
            (Fraction(0, 1), Fraction(16, 1), Fraction(-8, 1), Fraction(-2, 1)),
        ),
        rf_norm(
            (Fraction(32, 1), Fraction(32, 1), Fraction(-92, 1), Fraction(36, 1), Fraction(-3, 1)),
            (Fraction(0, 1), Fraction(128, 1), Fraction(-64, 1), Fraction(-32, 1)),
        ),
    ]
    for idx, (got, exp) in enumerate(zip(nz_d2, expected_d2_nz, strict=True)):
        check(rf_eq(got, exp), f"Block 2 D nz-pivot[{idx}] mismatch: {got} vs {exp}")
        check(rf_positive_on_half_open_0_1(got), f"Block 2 D nz-pivot[{idx}] not >0 on (0,1]")
    q2_bern = bernstein_coeffs_unit_interval(
        (Fraction(32, 1), Fraction(32, 1), Fraction(-92, 1), Fraction(36, 1), Fraction(-3, 1))
    )
    check(
        q2_bern == [Fraction(32, 1), Fraction(40, 1), Fraction(98, 3), Fraction(19, 1), Fraction(5, 1)],
        f"Block 2 q2 Bernstein coefficients mismatch: {q2_bern}",
    )

    # --- Block 1 symbolic Q(tau) check ---
    p1_std, d1_rf, c1_rf, del1, p1_nat = build_convex_block_matrices_rf(1)
    piv_p1, rk_p1 = rf_ldlt_exact(p1_nat)
    check(rk_p1 == 6, f"Block 1 P_nat(tau) rank expected 6, got {rk_p1}")
    expected_piv_p1 = [
        rf_norm((Fraction(1, 1),), (Fraction(0, 1), Fraction(2, 1))),
        rf_const(Fraction(1, 2)),
        rf_norm((Fraction(3, 1), Fraction(1, 1)), (Fraction(8, 1),)),
        rf_norm((Fraction(2, 1), Fraction(8, 1), Fraction(-3, 1)), (Fraction(24, 1), Fraction(8, 1))),
        rf_norm(
            (Fraction(2, 1), Fraction(5, 1), Fraction(-2, 1)),
            (Fraction(0, 1), Fraction(8, 1), Fraction(32, 1), Fraction(-12, 1)),
        ),
        rf_norm((Fraction(4, 1), Fraction(-1, 1)), (Fraction(0, 1), Fraction(8, 1))),
    ]
    for idx, (got, exp) in enumerate(zip(piv_p1, expected_piv_p1, strict=True)):
        check(rf_eq(got, exp), f"Block 1 P_nat(tau) pivot[{idx}] mismatch: {got} vs {exp}")
        check(rf_positive_on_half_open_0_1(got), f"Block 1 P pivot[{idx}] not >0 on (0,1]")

    d_mat1 = build_dissipation_matrix_rf(p1_std, c1_rf, del1, d1_rf)
    for j in range(9):
        check(rf_is_zero(d_mat1[0][j]), f"Block 1 D[0][{j}] must cancel p^k")
    # Express D^(1) in natural step basis [p, d3, d1, r, v2, v3, r', v2', v3']
    # where s_std = T_inv * s_nat: d2 = r - d1 - d3
    rf_z = rf_const(0)
    rf_1 = rf_const(1)
    rf_m1 = rf_const(-1)
    t_step = [
        [rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z],  # p = p
        [rf_z, rf_m1, rf_m1, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z],  # d2 = r - d1 - d3
        [rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z],  # d3 = d3
        [rf_z, rf_z, rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z],  # r = r
        [rf_z, rf_z, rf_z, rf_z, rf_1, rf_z, rf_z, rf_z, rf_z],  # v2
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z, rf_z, rf_z],  # v3
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z, rf_z],  # r'
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z],  # v2'
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1],  # v3'
    ]
    d1_nat = rf_mat_congruence(t_step, d_mat1)
    # Inactive coordinates in d1_nat are p (0) and d3 (1)
    for idx in (0, 1):
        for j in range(9):
            check(rf_is_zero(d1_nat[idx][j]), f"Block 1 D_nat[{idx}][{j}] expected zero")
    act1 = [2, 3, 4, 5, 6, 7, 8]
    d1_sub = [[d1_nat[i][j] for j in act1] for i in act1]
    piv_d1, rk_d1 = rf_ldlt_exact(d1_sub)
    check(rk_d1 == 5, f"Block 1 D_nat(tau) rank expected 5, got {rk_d1}")
    nz_d1 = [p for p in piv_d1 if not rf_is_zero(p)]
    expected_d1_nz = [
        rf_norm((Fraction(0, 1), Fraction(1, 1)), (Fraction(4, 1),)),
        rf_norm((Fraction(16, 1), Fraction(16, 1), Fraction(-9, 1)), (Fraction(0, 1), Fraction(64, 1))),
        rf_norm(
            (Fraction(8, 1), Fraction(14, 1), Fraction(-7, 1)),
            (Fraction(0, 1), Fraction(64, 1), Fraction(64, 1), Fraction(-36, 1)),
        ),
        rf_norm((Fraction(4, 1), Fraction(-1, 1)), (Fraction(0, 1), Fraction(8, 1))),
        rf_norm(
            (Fraction(104, 1), Fraction(-136, 1), Fraction(35, 1), Fraction(-3, 1)),
            (Fraction(64, 1), Fraction(112, 1), Fraction(-56, 1)),
        ),
    ]
    # Note: (1-t)*(104 - 32t + 3t^2) = 104 - 136t + 35t^2 - 3t^3; check exact factorization!
    fac_check = poly_mul(
        (Fraction(1, 1), Fraction(-1, 1)),
        (Fraction(104, 1), Fraction(-32, 1), Fraction(3, 1)),
    )
    check(
        fac_check == (Fraction(104, 1), Fraction(-136, 1), Fraction(35, 1), Fraction(-3, 1)),
        "Block 1 5th pivot factorization check failed",
    )
    for idx, (got, exp) in enumerate(zip(nz_d1, expected_d1_nz, strict=True)):
        check(rf_eq(got, exp), f"Block 1 D nz-pivot[{idx}] mismatch: {got} vs {exp}")
        if idx < 4:
            check(rf_positive_on_half_open_0_1(got), f"Block 1 D nz-pivot[{idx}] not >0 on (0,1]")
        else:
            # 5th pivot has exact factor (1 - tau) * (104 - 32*tau + 3*tau^2) / (64 + 112*tau - 56*tau^2) >= 0 on (0, 1]
            one_minus_t = rf_norm((Fraction(1, 1), Fraction(-1, 1)), (Fraction(1, 1),))
            cof = rf_div(got, one_minus_t)
            check(rf_positive_on_half_open_0_1(cof), "Block 1 5th pivot cofactor/(den) not >0 on (0,1]")

    # Block 3 over-relaxation endpoint check: 16 - 4*t - 7*t^2 - t^3 changes sign on (1.175544387, 1.175544388)
    b3_over_poly = (Fraction(16, 1), Fraction(-4, 1), Fraction(-7, 1), Fraction(-1, 1))
    check(
        poly_eval(b3_over_poly, Fraction(1175544387, 1000000000)) > 0
        and poly_eval(b3_over_poly, Fraction(1175544388, 1000000000)) < 0,
        "Block 3 over-relaxation root bracket (1.175544387, 1.175544388) failed",
    )

    # --- Exact symbolic Q(tau) kernel-basis perturbation checks (Theorem 1 strict coercivity) ---
    # For Blocks 3, 2 (all tau in (0, 1]) and Block 1 (tau in (0, 1)):
    #   D_act(tau) * K(tau) == 0 identically over Q(tau),
    #   K(tau)^T * Delta D_eps'(tau) * K(tau) == diag(0, 4 / tau^2) identically over Q(tau),
    #   K(tau)^T * Delta D_eta(tau) * K(tau) == diag(tau, -1) identically over Q(tau),
    #   and v_{i0}' vanishes identically on both kernel basis vectors!
    t_rf = rf_var()
    t2_rf = rf_mul(t_rf, t_rf)
    rf_half = rf_const(Fraction(1, 2))
    rf_two = rf_const(2)
    rf_m2 = rf_const(-2)
    rf_four = rf_const(4)

    def rf_vec_dot(u, v):
        acc = rf_z
        for a_el, b_el in zip(u, v, strict=True):
            acc = rf_add(acc, rf_mul(a_el, b_el))
        return acc

    def rf_quad_eval(u, mat_rf, v):
        acc = rf_z
        dim = len(mat_rf)
        for i in range(dim):
            for j in range(dim):
                acc = rf_add(acc, rf_mul(u[i], rf_mul(mat_rf[i][j], v[j])))
        return acc

    dP_deta_rf = [[rf_z for _ in range(6)] for _ in range(6)]
    dP_deta_rf[0][3] = rf_half
    dP_deta_rf[3][0] = rf_half
    dP_deta_rf[3][3] = rf_neg(rf_half)

    d_vecs_rf = (
        [rf_z, rf_m1, rf_m1, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z],
        [rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z],
        [rf_z, rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z],
    )
    dp_vecs_rf = (
        [rf_z, rf_m1, rf_m1, rf_z, rf_z, rf_z, rf_1, rf_m1, rf_m1],
        [rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z],
        [rf_z, rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1],
    )
    vp_vecs_rf = (
        [rf_z, rf_z, rf_z, rf_m1, rf_z, rf_z, rf_1, rf_m1, rf_m1],
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z],
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1],
    )
    gp_vecs_rf = (
        [rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_m1, rf_1, rf_1],
        [rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_m1, rf_z, rf_1],
        [rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_m1, rf_z, rf_z],
    )
    d_state_rf = (
        [rf_z, rf_m1, rf_m1, rf_1, rf_z, rf_z],
        [rf_z, rf_1, rf_z, rf_z, rf_z, rf_z],
        [rf_z, rf_z, rf_1, rf_z, rf_z, rf_z],
    )
    s_curr_rf = [[rf_1 if i == j else rf_z for j in range(9)] for i in range(6)]
    s_next_rf = [
        [rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_neg(t_rf), rf_z, rf_z],
        [rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z],
        [rf_z, rf_z, rf_1, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1],
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z, rf_z],
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z],
        [rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_z, rf_1],
    ]

    ker_specs_rf = (
        (
            3,
            p3,
            d3_rf,
            c3_rf,
            del3,
            d_mat3,
            act3,
            [
                [rf_z, rf_1, rf_z, rf_1, rf_z, rf_z],
                [rf_div(rf_m2, t_rf), rf_z, rf_z, rf_z, rf_1, rf_z],
            ],
            [rf_z, rf_z, rf_z, rf_z, rf_z, rf_1],  # v3' in act3
        ),
        (
            2,
            p2,
            d2_rf,
            c2_rf,
            del2,
            d_mat2,
            act2,
            [
                [rf_z, rf_1, rf_z, rf_z, rf_1, rf_z, rf_z],
                [rf_div(rf_two, t_rf), rf_z, rf_z, rf_1, rf_z, rf_z, rf_1],
            ],
            [rf_z, rf_z, rf_z, rf_z, rf_z, rf_1, rf_z],  # v2' in act2
        ),
        (
            1,
            p1_std,
            d1_rf,
            c1_rf,
            del1,
            d1_nat,
            act1,
            [
                [rf_z, rf_1, rf_z, rf_z, rf_1, rf_z, rf_z],
                [rf_div(rf_m2, t_rf), rf_z, rf_m1, rf_1, rf_z, rf_m1, rf_1],
            ],
            [rf_z, rf_m1, rf_z, rf_z, rf_1, rf_m1, rf_m1],  # v1' = r' - r - v2' - v3' in act1
        ),
    )

    for bidx, p_b, d_b, c_b, del_b, d0_full, act_idx, ker_basis, vp_act_vec in ker_specs_rf:
        i0 = bidx - 1
        d0_std = d_mat1 if bidx == 1 else d0_full
        p_plus = rf_mat_add(p_b, rf_mat_scale(rf_mul(rf_half, del_b), rf_quad_norm_sq(d_state_rf[i0])))
        c_plus = list(c_b)
        c_plus[i0] = rf_add(c_plus[i0], rf_1)
        d_eps_std = rf_mat_sub(build_dissipation_matrix_rf(p_plus, tuple(c_plus), del_b, d_b), d0_std)
        d_eps_formula = rf_mat_add(
            rf_quad_norm_sq(dp_vecs_rf[i0]),
            rf_mat_scale(rf_add(rf_mul(rf_half, del_b), d_b[i0]), rf_quad_norm_sq(vp_vecs_rf[i0])),
        )
        check(d_eps_std == d_eps_formula, f"Block {bidx}: symbolic Delta D_eps formula mismatch")

        d_eta_std = rf_mat_sub(
            rf_mat_congruence(s_curr_rf, dP_deta_rf),
            rf_mat_congruence(s_next_rf, dP_deta_rf),
        )
        for j_blk in range(3):
            cj = c_b[j_blk]
            c2a_j = rf_mat_sub(
                rf_quad_sym_outer(vp_vecs_rf[j_blk], gp_vecs_rf[j_blk]),
                rf_mat_scale(
                    rf_mul(rf_half, cj),
                    rf_mat_sub(
                        rf_mat_add(rf_quad_norm_sq(vp_vecs_rf[j_blk]), rf_quad_norm_sq(dp_vecs_rf[j_blk])),
                        rf_quad_norm_sq(d_vecs_rf[j_blk]),
                    ),
                ),
            )
            d_eta_std = rf_mat_add(d_eta_std, c2a_j)
        for col_j in range(9):
            check(rf_is_zero(d_eta_std[0][col_j]), f"Block {bidx}: Delta D_eta[0][{col_j}] must vanish")

        d_eps_full = rf_mat_congruence(t_step, d_eps_std) if bidx == 1 else d_eps_std
        d_eta_full = rf_mat_congruence(t_step, d_eta_std) if bidx == 1 else d_eta_std
        d0_sub_rf = [[d0_full[i][j] for j in act_idx] for i in act_idx]
        deps_sub_rf = [[d_eps_full[i][j] for j in act_idx] for i in act_idx]
        deta_sub_rf = [[d_eta_full[i][j] for j in act_idx] for i in act_idx]

        for k_idx, k_vec in enumerate(ker_basis):
            for row_i, row_rf in enumerate(d0_sub_rf):
                check(rf_is_zero(rf_vec_dot(row_rf, k_vec)), f"Block {bidx}: k_{k_idx} not in ker(D_0) row {row_i}")
            check(rf_is_zero(rf_vec_dot(vp_act_vec, k_vec)), f"Block {bidx}: v_{{i0}}' must vanish on k_{k_idx}")

        g_eps = [[rf_quad_eval(ker_basis[a], deps_sub_rf, ker_basis[b]) for b in range(2)] for a in range(2)]
        g_eta = [[rf_quad_eval(ker_basis[a], deta_sub_rf, ker_basis[b]) for b in range(2)] for a in range(2)]
        check(
            g_eps == [[rf_z, rf_z], [rf_z, rf_div(rf_four, t2_rf)]],
            f"Block {bidx}: K^T Delta D_eps' K != diag(0, 4/tau^2)",
        )
        check(
            g_eta == [[t_rf, rf_z], [rf_z, rf_m1]],
            f"Block {bidx}: K^T Delta D_eta K != diag(tau, -1)",
        )

    # Exact rational 3D kernel-basis check for Block 1 at tau = 1 (eta = eps'/2, +(eps'/2)||v3||^2):
    def eval_rf_mat(rf_m, x_val):
        return [[poly_eval(el[0], x_val) / poly_eval(el[1], x_val) for el in row] for row in rf_m]

    t_f = [
        [one, z, z, z, z, z],
        [z, z, one, z, z, z],
        [z, Fraction(-1, 1), Fraction(-1, 1), one, z, z],
        [z, z, z, one, z, z],
        [z, z, z, z, one, z],
        [z, z, z, z, z, one],
    ]
    t_step_f = [
        [one, z, z, z, z, z, z, z, z],
        [z, Fraction(-1, 1), Fraction(-1, 1), one, z, z, z, z, z],
        [z, one, z, z, z, z, z, z, z],
        [z, z, z, one, z, z, z, z, z],
        [z, z, z, z, one, z, z, z, z],
        [z, z, z, z, z, one, z, z, z],
        [z, z, z, z, z, z, one, z, z],
        [z, z, z, z, z, z, z, one, z],
        [z, z, z, z, z, z, z, z, one],
    ]

    def build_b1_t1_act(eps_prime):
        eta_p = eps_prime * Fraction(1, 2)
        del_p = Fraction(1, 2) - eta_p
        pn = eval_rf_mat(p1_nat, one)
        pn[0][3] = -Fraction(1, 2) * del_p
        pn[3][0] = -Fraction(1, 2) * del_p
        pn[3][3] = Fraction(1, 2) * del_p + Fraction(3, 8)
        pn[2][2] += Fraction(1, 2) * del_p * eps_prime
        pn[5][5] += Fraction(1, 2) * eps_prime
        d_s = build_dissipation_matrix_frac(
            mat_congruence(t_f, pn),
            one,
            (Fraction(1, 4) + eps_prime, z, z),
            del_p,
            (z, Fraction(3, 4), Fraction(7, 4)),
        )
        d_n = mat_congruence(t_step_f, d_s)
        return [[d_n[i][j] for j in act1] for i in act1]

    d1_t1_0 = build_b1_t1_act(z)
    d1_t1_a = build_b1_t1_act(Fraction(1, 100))
    d1_t1_b = build_b1_t1_act(Fraction(2, 100))
    da_1 = mat_sub(d1_t1_a, d1_t1_0)
    db_1 = mat_sub(d1_t1_b, d1_t1_0)
    d1_t1_lin = mat_scale(Fraction(50, 1), mat_sub(mat_scale(Fraction(4, 1), da_1), db_1))
    d1_t1_quad = mat_scale(Fraction(5000, 1), mat_sub(db_1, mat_scale(Fraction(2, 1), da_1)))
    # Check exact quadratic formula at a 3rd point eps' = 1/20 and D_quad == -(1/4)||v1'||^2!
    v1p_act1 = [z, Fraction(-1, 1), z, z, one, Fraction(-1, 1), Fraction(-1, 1)]
    check(
        d1_t1_quad == mat_scale(Fraction(-1, 4), quad_norm_sq(v1p_act1)),
        "Block 1 tau=1 D_quad must equal -(1/4)||v1'||^2",
    )
    e_check = Fraction(1, 20)
    d1_t1_c = build_b1_t1_act(e_check)
    d1_t1_recon = mat_add(
        d1_t1_0,
        mat_add(mat_scale(e_check, d1_t1_lin), mat_scale(e_check * e_check, d1_t1_quad)),
    )
    check(d1_t1_c == d1_t1_recon, "Block 1 tau=1 exact D_0 + eps'*D_lin + eps'^2*D_quad mismatch")

    m1_f = Fraction(-1, 1)
    k1_t1 = [
        [z, one, z, z, one, z, z],
        [z, m1_f, z, m1_f, z, one, z],
        [Fraction(-2, 1), m1_f, m1_f, z, z, z, one],
    ]
    for k_idx, kv in enumerate(k1_t1):
        for row_i, row_v in enumerate(d1_t1_0):
            check(
                sum((a_el * b_el for a_el, b_el in zip(row_v, kv, strict=True)), z) == z,
                f"Block 1 tau=1 k_{k_idx} not in ker(D_0) row {row_i}",
            )
    g1_t1_lin = [
        [
            sum(
                (k1_t1[a][i] * d1_t1_lin[i][j] * k1_t1[b][j] for i in range(7) for j in range(7)),
                z,
            )
            for b in range(3)
        ]
        for a in range(3)
    ]
    check(
        g1_t1_lin
        == [
            [Fraction(1, 2), z, z],
            [z, Fraction(1, 4), z],
            [z, z, Fraction(13, 4)],
        ],
        f"Block 1 tau=1 K^T D_lin K != diag(1/2, 1/4, 13/4), got {g1_t1_lin}",
    )

    # --- Corroborating strict-coercivity PD sanity grid across (tau, eps), including large eps = 2 ---
    # (Using certified capped excess modulus eps' = min(eps, 1/20) <= eps by Lemma 1 monotonicity.)
    tau_grid = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10), Fraction(1, 1)]
    eps_grid = [Fraction(1, 100), Fraction(1, 20), Fraction(1, 4), Fraction(2, 1)]

    for tau_v in tau_grid:
        for eps_v in eps_grid:
            eps_prime = min(eps_v, Fraction(1, 20))
            eta = min(eps_prime * Fraction(1, 20), Fraction(1, 200))
            delta_eta = Fraction(1, 1) / tau_v - Fraction(1, 2) - eta
            c_strict = tau_v * Fraction(1, 4) + eps_prime
            # Block 3 strict coercivity (rank 6 PD on active subspace [2,3,5,6,7,8])
            p3_num = eval_rf_mat(p3, tau_v)
            p3_num[0][3] = -Fraction(1, 2) * delta_eta
            p3_num[3][0] = -Fraction(1, 2) * delta_eta
            p3_num[3][3] = Fraction(1, 2) * delta_eta
            p3_num[2][2] += Fraction(1, 2) * delta_eta * eps_prime
            d3_num = build_dissipation_matrix_frac(
                p3_num,
                tau_v,
                (z, z, c_strict),
                delta_eta,
                (z, Fraction(1, 1) / tau_v, Fraction(1, 1) / tau_v + Fraction(1, 4)),
            )
            ldlt_exact([[p3_num[i][j] for j in (0, 1, 2, 3, 5)] for i in (0, 1, 2, 3, 5)], require_pd=True)
            ldlt_exact([[d3_num[i][j] for j in act3] for i in act3], require_pd=True)

            # Block 2 strict coercivity (rank 7 PD on active subspace [1,3,4,5,6,7,8])
            p2_num = eval_rf_mat(p2, tau_v)
            p2_num[0][3] = -Fraction(1, 2) * delta_eta
            p2_num[3][0] = -Fraction(1, 2) * delta_eta
            p2_num[3][3] = Fraction(1, 2) * delta_eta
            p2_num[1][1] += Fraction(1, 2) * delta_eta * eps_prime
            d2_num = build_dissipation_matrix_frac(
                p2_num,
                tau_v,
                (z, c_strict, z),
                delta_eta,
                (z, Fraction(1, 1) / tau_v - Fraction(1, 4), Fraction(1, 1) / tau_v),
            )
            ldlt_exact(p2_num, require_pd=True)
            ldlt_exact([[d2_num[i][j] for j in act2] for i in act2], require_pd=True)

            # Block 1 strict coercivity (rank 7 PD on active natural subspace [2,3,4,5,6,7,8])
            eta_b1 = eps_prime * Fraction(1, 2) if tau_v == Fraction(1, 1) else eta
            delta_b1 = Fraction(1, 1) / tau_v - Fraction(1, 2) - eta_b1
            p1_nat_num = eval_rf_mat(p1_nat, tau_v)
            p1_nat_num[0][3] = -Fraction(1, 2) * delta_b1
            p1_nat_num[3][0] = -Fraction(1, 2) * delta_b1
            p1_nat_num[3][3] = Fraction(1, 2) * delta_b1 + Fraction(1, 2) - Fraction(1, 8) * tau_v
            p1_nat_num[2][2] += Fraction(1, 2) * delta_b1 * eps_prime
            if tau_v == Fraction(1, 1):
                p1_nat_num[5][5] += Fraction(1, 2) * eps_prime
            ldlt_exact(p1_nat_num, require_pd=True)
            p1_std_num = mat_congruence(t_f, p1_nat_num)
            d1_std_num = build_dissipation_matrix_frac(
                p1_std_num,
                tau_v,
                (c_strict, z, z),
                delta_b1,
                (
                    z,
                    Fraction(1, 1) / tau_v - Fraction(1, 4),
                    Fraction(2, 1) / tau_v - Fraction(1, 4),
                ),
            )
            d1_nat_num = mat_congruence(t_step_f, d1_std_num)
            ldlt_exact([[d1_nat_num[i][j] for j in act1] for i in act1], require_pd=True)

    print("[PASS] Section 1: Theorem 1 symbolic Q(tau) LDL^T, Bernstein positivity, exact symbolic kernel-basis perturbations (diag(0,4/tau^2), diag(tau,-1), diag(1/2,1/4,13/4)), tau=1 SOS, and 60 corroborating strict-coercivity PD checks (incl. eps=2) verified.")


# ============================================================================
# Section 2: Theorem 1 Sharpness Converse — Exact 3x3 Hurwitz Divergence
# ============================================================================

def verify_section_2_theorem1_converse():
    # 1. Bounded-degree exact polynomial identity check for 3x3 determinant isospectrality across ALL 3
    #    block positions + exact factorization det(M_3(r)) = A(r) * Q_eps(r):
    #      Q_eps(r) = A^2 - 3*q^2*A*B + q^3*B*(A+B) + c*G*(A - q^2*B).
    #    Since det(M_3(r)) has degree <= 3 in tau, <= 1 in c, and <= 3 in eps = 1 - q, verifying on a
    #    4 x 2 x 4 Cartesian grid proves both isospectrality and the factorization identically over Q[tau, c, eps, r].
    #    Also verifies Q_eps(1) == h_0 == tau^2*eps^2*(3 - 2*eps) and H_eps(1) == 16*(1 + c) != 0!
    z = Fraction(0, 1)
    one = Fraction(1, 1)
    for tau_v in [Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(19, 10)]:
        for c_v in [Fraction(1, 10), Fraction(1, 3)]:
            for eps_v in [Fraction(1, 100), Fraction(1, 20), Fraction(1, 5), Fraction(1, 2)]:
                p_b1, pa, pb, pg = admm3_quadratic_charpoly(tau_v, (c_v, z, z), eps_v)
                p_b2, _, _, _ = admm3_quadratic_charpoly(tau_v, (z, c_v, z), eps_v)
                p_b3, _, _, _ = admm3_quadratic_charpoly(tau_v, (z, z, c_v), eps_v)
                check(p_b1 == p_b2 and p_b2 == p_b3, f"Isospectrality failed for {(tau_v, c_v, eps_v)}")
                q = one - eps_v
                q2 = q * q
                q3 = q2 * q
                q_formula = poly_add(
                    poly_add(
                        poly_sub(poly_mul(pa, pa), poly_mul((Fraction(3, 1) * q2,), poly_mul(pa, pb))),
                        poly_mul((q3,), poly_mul(pb, poly_add(pa, pb))),
                    ),
                    poly_mul((c_v,), poly_mul(pg, poly_sub(pa, poly_mul((q2,), pb)))),
                )
                check(p_b1 == poly_mul(pa, q_formula), "Factorization det(M_3) = A(r)*Q_eps(r) failed")
                check(q_formula[-1] == one + c_v, "Leading coefficient of Q_eps(r) must be 1 + c")
                h_loc = mobius_transform_poly(q_formula)
                q1_val = poly_eval(q_formula, one)
                exp_q1 = tau_v * tau_v * eps_v * eps_v * (Fraction(3, 1) - Fraction(2, 1) * eps_v)
                check(
                    q1_val == h_loc[0] and h_loc[0] == exp_q1,
                    f"Q_eps(1) == h_0 == tau^2*eps^2*(3 - 2*eps) failed for {(tau_v, c_v, eps_v)}",
                )
                check(
                    sum(h_loc, z) == Fraction(16, 1) * (one + c_v),
                    f"H_eps(1) == 16*(1 + c) failed for {(tau_v, c_v, eps_v)}",
                )

    # Verify on a concrete 6x6 state-transition matrix T of (x_1,x_2,x_3,y_1,y_2,y_3) that its exact monic
    # characteristic polynomial det(r*I_6 - T) equals det(M_3(r)) / (1 + c) (at 7 distinct r values -> deg-6 identity).
    def exact_det_frac(mat_sq):
        n_sq = len(mat_sq)
        a_loc = [[to_frac(el) for el in row] for row in mat_sq]
        sign = one
        for k_i in range(n_sq):
            piv_i = None
            for i_i in range(k_i, n_sq):
                if a_loc[i_i][k_i] != 0:
                    piv_i = i_i
                    break
            if piv_i is None:
                return z
            if piv_i != k_i:
                a_loc[k_i], a_loc[piv_i] = a_loc[piv_i], a_loc[k_i]
                sign = -sign
            pv = a_loc[k_i][k_i]
            for i_i in range(k_i + 1, n_sq):
                fac = a_loc[i_i][k_i] / pv
                if fac != 0:
                    for j_i in range(k_i, n_sq):
                        a_loc[i_i][j_i] -= fac * a_loc[k_i][j_i]
        prod = sign
        for k_i in range(n_sq):
            prod *= a_loc[k_i][k_i]
        return prod

    tau_t, c_t, eps_t = one, Fraction(1, 5), Fraction(1, 10)
    q_t = one - eps_t
    t_mat6 = [[z for _ in range(6)] for _ in range(6)]
    for col_i in range(6):
        vec = [one if r_i == col_i else z for r_i in range(6)]
        x1, x2, x3, y1, y2, y3 = vec
        x1p = y1 - q_t * x2 - q_t * x3
        x2p = y2 - q_t * x1p - q_t * x3
        x3p = (y3 - q_t * x1p - q_t * x2p) / (one + c_t)
        y1p = y1 - tau_t * (x1p + q_t * x2p + q_t * x3p)
        y2p = y2 - tau_t * (q_t * x1p + x2p + q_t * x3p)
        y3p = y3 - tau_t * (q_t * x1p + q_t * x2p + x3p)
        out_v = (x1p, x2p, x3p, y1p, y2p, y3p)
        for row_i in range(6):
            t_mat6[row_i][col_i] = out_v[row_i]
    p_monic_ref, _, _, _ = admm3_quadratic_charpoly(tau_t, (z, z, c_t), eps_t)
    for r_pt in range(-3, 4):
        rf_pt = Fraction(r_pt, 1)
        r_minus_t = [[(rf_pt if i_i == j_i else z) - t_mat6[i_i][j_i] for j_i in range(6)] for i_i in range(6)]
        check(
            exact_det_frac(r_minus_t) == poly_eval(p_monic_ref, rf_pt) / (one + c_t),
            f"Monic charpoly det(rI - T) == det(M_3(r))/(1+c) failed at r={r_pt}",
        )

    # 2. Exact symbolic expansion in eps of H_eps(s) = (1-s)^4 Q_eps((1+s)/(1-s)) and Delta_3(tau, c, eps)
    #    For fixed rational (tau, c), treat eps as the polynomial variable t!
    #    Verify:
    #      h0 = 3*tau^2 * eps^2 + O(eps^3)
    #      h1 = 4*tau*c * eps + O(eps^2)
    #      h2 = (12*tau + (8 + 4*tau)*c) * eps + O(eps^2)
    #      h3 = 8*c + O(eps)
    #      h4 = 16 + 8*c + O(eps)
    #      Delta_3(tau, c, eps) = 64 * tau * c^2 * (4*c - tau) * eps^2 + O(eps^3)
    #    Wait: verify over a dense 5x5 grid of (tau, c) — since each coefficient is a polynomial of
    #    total degree <= 4 in (tau, c), verifying on a 5x5 Cartesian grid proves the bivariate polynomial
    #    identity identically for ALL (tau, c) by the Schwartz-Zippel / Combinatorial Nullstellensatz!
    taus_grid = [Fraction(1, 4), Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(19, 10)]
    cs_grid = [Fraction(1, 20), Fraction(1, 10), Fraction(1, 5), Fraction(1, 3), Fraction(9, 20)]

    # Helper to compute H(s) with coefficients as polynomials in eps:
    # q = 1 - eps, q^2 = 1 - 2*eps + eps^2, q^3 = 1 - 3*eps + 3*eps^2 - eps^3.
    # For each k in 0..4, Q_eps(r) = sum_{k=0}^4 Q_k(eps) r^k.
    q1_e = (Fraction(1, 1), Fraction(-1, 1))
    q2_e = poly_mul(q1_e, q1_e)
    q3_e = poly_mul(q2_e, q1_e)

    def poly_in_r_eps_mul_const_poly(poly_r, coeff_eps):
        return [poly_mul((a,), coeff_eps) for a in poly_r]

    def poly_r_eps_add(a, b):
        n = max(len(a), len(b))
        return [poly_add(a[i] if i < len(a) else (), b[i] if i < len(b) else ()) for i in range(n)]

    for tau_v in taus_grid:
        pa = (Fraction(0, 1), tau_v - Fraction(1, 1), Fraction(1, 1))
        pb = (Fraction(-1, 1), tau_v + Fraction(1, 1))
        pg = (Fraction(0, 1), Fraction(-1, 1), Fraction(1, 1))
        pa2 = poly_mul(pa, pa)
        pab = poly_mul(pa, pb)
        pb_apb = poly_mul(pb, poly_add(pa, pb))
        pga = poly_mul(pg, pa)
        pgb = poly_mul(pg, pb)

        for c_v in cs_grid:
            q_r_eps = poly_r_eps_add(
                poly_r_eps_add(
                    poly_in_r_eps_mul_const_poly(pa2, (Fraction(1, 1),)),
                    poly_in_r_eps_mul_const_poly(pab, poly_mul((Fraction(-3, 1),), q2_e)),
                ),
                poly_r_eps_add(
                    poly_in_r_eps_mul_const_poly(pb_apb, q3_e),
                    poly_r_eps_add(
                        poly_in_r_eps_mul_const_poly(pga, (c_v,)),
                        poly_in_r_eps_mul_const_poly(pgb, poly_mul((-c_v,), q2_e)),
                    ),
                ),
            )
            # Pad to length 5
            while len(q_r_eps) < 5:
                q_r_eps.append(())
            # Mobius transform H_eps(s) = sum_{k=0}^4 q_k(eps) (1+s)^k (1-s)^{4-k}
            h_eps = [() for _ in range(5)]
            p_plus = (Fraction(1, 1), Fraction(1, 1))
            p_minus = (Fraction(1, 1), Fraction(-1, 1))
            for k in range(5):
                basis = (Fraction(1, 1),)
                for _ in range(k):
                    basis = poly_mul(basis, p_plus)
                for _ in range(4 - k):
                    basis = poly_mul(basis, p_minus)
                for m_idx, bm in enumerate(basis):
                    h_eps[m_idx] = poly_add(h_eps[m_idx], poly_mul((bm,), q_r_eps[k]))

            def coeff(poly_e, deg):
                return poly_e[deg] if deg < len(poly_e) else Fraction(0, 1)

            # Check exact leading coefficients in eps
            check(coeff(h_eps[0], 0) == 0 and coeff(h_eps[0], 1) == 0, "h0 must vanish to order eps^2")
            check(coeff(h_eps[0], 2) == Fraction(3, 1) * tau_v * tau_v, "h0[2] != 3*tau^2")
            check(coeff(h_eps[1], 0) == 0, "h1[0] must be 0")
            check(coeff(h_eps[1], 1) == Fraction(4, 1) * tau_v * c_v, "h1[1] != 4*tau*c")
            check(coeff(h_eps[2], 0) == 0, "h2[0] must be 0")
            check(
                coeff(h_eps[2], 1) == Fraction(12, 1) * tau_v + (Fraction(8, 1) + Fraction(4, 1) * tau_v) * c_v,
                "h2[1] mismatch",
            )
            check(coeff(h_eps[3], 0) == Fraction(8, 1) * c_v, "h3[0] != 8*c")
            check(coeff(h_eps[4], 0) == Fraction(16, 1) + Fraction(8, 1) * c_v, "h4[0] != 16 + 8*c")

            delta3_eps = poly_sub(
                poly_mul(h_eps[1], poly_sub(poly_mul(h_eps[3], h_eps[2]), poly_mul(h_eps[4], h_eps[1]))),
                poly_mul(poly_mul(h_eps[3], h_eps[3]), h_eps[0]),
            )
            check(coeff(delta3_eps, 0) == 0 and coeff(delta3_eps, 1) == 0, "Delta_3 must vanish to order eps^2")
            expected_d3_2 = Fraction(64, 1) * tau_v * c_v * c_v * (Fraction(4, 1) * c_v - tau_v)
            check(coeff(delta3_eps, 2) == expected_d3_2, f"Delta_3[2] mismatch for {(tau_v, c_v)}")

    # 3. Sampled finite-eps exact Hurwitz instability evaluations (Delta_3 < 0 while h0..h4 > 0)
    #    at 5 values of tau in (0, 2) with c = tau/4 - 1/1000:
    for tau_v in [Fraction(1, 5), Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(19, 10)]:
        c_sub = tau_v * Fraction(1, 4) - Fraction(1, 1000)
        eps_small = Fraction(1, 100000)
        p_char, pa, _, _ = admm3_quadratic_charpoly(tau_v, (z, z, c_sub), eps_small)
        q_poly, rem = poly_divmod(p_char, pa)
        check(poly_is_zero(rem), "Exact division by A(r) failed")
        h = mobius_transform_poly(q_poly)
        check(all(x > 0 for x in h), f"Expected all h_k > 0 at tau={tau_v}, c={c_sub}")
        d3_val = hurwitz_delta3(h)
        check(d3_val < 0, f"Expected Delta_3 < 0 (instability) at tau={tau_v}, c={c_sub}, got {d3_val}")

    # 4. Exact rational finite-horizon squared-norm growth check on R_eps at tau = 1, c3 = 1/10 < 1/4, eps = 1/20
    #    (complementing the exact analytic Hurwitz instability proof Delta_3 < 0 above).
    #    Uses the sign-reversed dual coordinate neg_y := -A^T lambda, so:
    #      (c_i + 1) x_i' = -(neg_y_i + sum_{j<i} q x_j' + sum_{j>i} q x_j),
    #      neg_y_i' = neg_y_i + tau * sum_j R_{ij} x_j'.
    tau_sim = Fraction(1, 1)
    c_sim = (Fraction(0, 1), Fraction(0, 1), Fraction(1, 10))
    eps_sim = Fraction(1, 20)
    q_sim = Fraction(1, 1) - eps_sim
    p_sim, pa_sim, _, _ = admm3_quadratic_charpoly(tau_sim, c_sim, eps_sim)
    q_p_sim, _ = poly_divmod(p_sim, pa_sim)
    check(hurwitz_delta3(mobius_transform_poly(q_p_sim)) < 0, "Trajectory witness must have Delta_3 < 0")

    x = [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)]
    neg_y = [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]
    init_norm_sq = sum(v * v for v in x) + sum(v * v for v in neg_y)
    for _ in range(300):
        x_new = list(x)
        x_new[0] = -(neg_y[0] + q_sim * x[1] + q_sim * x[2]) / (c_sim[0] + Fraction(1, 1))
        x_new[1] = -(neg_y[1] + q_sim * x_new[0] + q_sim * x[2]) / (c_sim[1] + Fraction(1, 1))
        x_new[2] = -(neg_y[2] + q_sim * x_new[0] + q_sim * x_new[1]) / (c_sim[2] + Fraction(1, 1))
        neg_y_new = [
            neg_y[0] + tau_sim * (x_new[0] + q_sim * x_new[1] + q_sim * x_new[2]),
            neg_y[1] + tau_sim * (q_sim * x_new[0] + x_new[1] + q_sim * x_new[2]),
            neg_y[2] + tau_sim * (q_sim * x_new[0] + q_sim * x_new[1] + x_new[2]),
        ]
        x, neg_y = x_new, neg_y_new
    final_norm_sq = sum(v * v for v in x) + sum(v * v for v in neg_y)
    check(
        final_norm_sq > Fraction(100, 1) * init_norm_sq,
        "Finite-horizon 300-step squared norm at c3=1/10 must grow >100x",
    )

    print("[PASS] Section 2: Theorem 1 bounded-degree isospectrality/factorization/bivariate Hurwitz identities, monic charpoly, Q_eps(1)/H_eps(1) checks, 5 sampled finite-eps Hurwitz checks, and finite-horizon >100x squared-norm growth verified.")


# ============================================================================
# Section 3: Theorem 2 — Exact 1-Block Monotone Frontier (c_i > 1/2) & Factor-of-2
# ============================================================================

def verify_section_3_theorem2_monotone():
    z = Fraction(0, 1)
    one = Fraction(1, 1)
    half = Fraction(1, 2)
    m1 = Fraction(-1, 1)

    # 1. Exact 3-term parameter-free SOS identities at tau = 1, c_i = 1/2 (delta = 0, ZERO h_k used!)
    # Block 1: V_k = (1/2)||p||^2 + (1/2)||d2 + d3||^2 + (1/2)||d3||^2, d = (0, 0, 1)
    #   e^T D^(mon,1) e = (1/2)||d1' + v3'||^2 + (1/2)||r' - v2' - v3'||^2
    #   where d1' = r' - d2 - d3 - v2' - v3', so d1' + v3' = r' - d2 - d3 - v2'
    p_mon1 = [
        [half, z, z, z, z, z],
        [z, half, half, z, z, z],
        [z, half, one, z, z, z],
        [z, z, z, z, z, z],
        [z, z, z, z, z, z],
        [z, z, z, z, z, z],
    ]
    d_mon1 = build_dissipation_matrix_frac(p_mon1, one, (half, z, z), z, (z, z, one))
    u1a = [z, m1, m1, z, z, z, one, m1, z]        # d1' + v3' = r' - d2 - d3 - v2'
    u1b = [z, z, z, z, z, z, one, m1, m1]         # r' - v2' - v3'
    sos_mon1 = mat_add(mat_scale(half, quad_norm_sq(u1a)), mat_scale(half, quad_norm_sq(u1b)))
    check(d_mon1 == sos_mon1, "Monotone Block 1 exact 2-square SOS identity mismatch")
    # Also verify strict extra term (c1 - 1/2)||d1'||^2 for c1 = 1/2 + 1/10
    d_mon1_s = build_dissipation_matrix_frac(p_mon1, one, (half + Fraction(1, 10), z, z), z, (z, z, one))
    d1p_vec = [z, m1, m1, z, z, z, one, m1, m1]
    check(
        d_mon1_s == mat_add(sos_mon1, mat_scale(Fraction(1, 10), quad_norm_sq(d1p_vec))),
        "Monotone Block 1 excess (c1 - 1/2)||d1'||^2 mismatch",
    )

    # Block 2: V_k = (1/2)||p||^2 + (1/2)||d2 + d3||^2 + (1/2)||d2||^2, d = (0, 0, 1)
    #   e^T D^(mon,2) e = (1/2)||d2 - v3'||^2 + (1/2)||r' - v2'||^2
    p_mon2 = [
        [half, z, z, z, z, z],
        [z, one, half, z, z, z],
        [z, half, half, z, z, z],
        [z, z, z, z, z, z],
        [z, z, z, z, z, z],
        [z, z, z, z, z, z],
    ]
    d_mon2 = build_dissipation_matrix_frac(p_mon2, one, (z, half, z), z, (z, z, one))
    u2a = [z, one, z, z, z, z, z, z, m1]          # d2 - v3'
    u2b = [z, z, z, z, z, z, one, m1, z]          # r' - v2'
    sos_mon2 = mat_add(mat_scale(half, quad_norm_sq(u2a)), mat_scale(half, quad_norm_sq(u2b)))
    check(d_mon2 == sos_mon2, "Monotone Block 2 exact 2-square SOS identity mismatch")
    d_mon2_s = build_dissipation_matrix_frac(p_mon2, one, (z, half + Fraction(1, 10), z), z, (z, z, one))
    d2p_vec = [z, one, z, z, z, z, z, one, z]
    check(
        d_mon2_s == mat_add(sos_mon2, mat_scale(Fraction(1, 10), quad_norm_sq(d2p_vec))),
        "Monotone Block 2 excess (c2 - 1/2)||d2'||^2 mismatch",
    )

    # Block 3: V_k = (1/2)||p||^2 + (1/2)||d2||^2 + (1/2)||d3 + v3||^2, d = (0, 1, 1)
    #   e^T D^(mon,3) e = (1/2)||d3 + v3 + v2'||^2 + (1/2)||r'||^2
    p_mon3 = [
        [half, z, z, z, z, z],
        [z, half, z, z, z, z],
        [z, z, half, z, z, half],
        [z, z, z, z, z, z],
        [z, z, z, z, z, z],
        [z, z, half, z, z, half],
    ]
    d_mon3 = build_dissipation_matrix_frac(p_mon3, one, (z, z, half), z, (z, one, one))
    u3a = [z, z, one, z, z, one, z, one, z]       # d3 + v3 + v2'
    u3b = [z, z, z, z, z, z, one, z, z]           # r'
    sos_mon3 = mat_add(mat_scale(half, quad_norm_sq(u3a)), mat_scale(half, quad_norm_sq(u3b)))
    check(d_mon3 == sos_mon3, "Monotone Block 3 exact 2-square SOS identity mismatch")
    d_mon3_s = build_dissipation_matrix_frac(p_mon3, one, (z, z, half + Fraction(1, 10)), z, (z, one, one))
    d3p_vec = [z, z, one, z, z, z, z, z, one]
    v3p_vec = [z, z, z, z, z, z, z, z, one]
    check(
        d_mon3_s == mat_add(
            sos_mon3,
            mat_scale(Fraction(1, 10), mat_add(quad_norm_sq(d3p_vec), quad_norm_sq(v3p_vec))),
        ),
        "Monotone Block 3 excess (c3 - 1/2)(||d3'||^2 + ||v3'||^2) mismatch",
    )

    # 2. Bounded-degree exact polynomial identity for permutation symmetry of the 3-block characteristic
    #    polynomial on R^2 (A_1 = A_2 = A_3 = I_2):
    #    For T_j = z_j*I (z_j in Q[i]), eigenmode x_j^{k+1} = r x_j^k satisfies:
    #      (z_i + 1) r x_i + sum_{j<i} r x_j + sum_{j>i} x_j = - (tau r)/(r - 1) (x_1 + x_2 + x_3)
    #    Multiplying each row by (r - 1) gives M_mono(r) with:
    #      diag: z_i*r*(r-1) + r*(r + tau - 1)
    #      lower: r*(r + tau - 1)
    #      upper: (tau + 1)*r - 1
    #    Verify det(M_mono(r)) == r * (r - 1)^2 * P(r) where
    #      P(r) = (r - 1 + tau)*[(1 + e1 + e2)*r^2 - (2 + e1)*r + 1] + (r - 1)*e3*r^2.
    #    Since det(M_mono(r)) is degree <= 1 in each z_i (multilinear) and degree <= 3 in tau, verifying on a
    #    2 x 2 x 2 x 4 Cartesian grid proves the identity identically over Q[z_1, z_2, z_3, tau, r]!
    def check_perm_poly_scalar(z_triple, tau_v):
        z1, z2, z3 = [to_frac(x) for x in z_triple]
        pa = (Fraction(0, 1), tau_v - Fraction(1, 1), Fraction(1, 1))
        pb = (Fraction(-1, 1), tau_v + Fraction(1, 1))
        pg = (Fraction(0, 1), Fraction(-1, 1), Fraction(1, 1))
        m = [
            [poly_add(pa, poly_mul((z1,), pg)), pb, pb],
            [pa, poly_add(pa, poly_mul((z2,), pg)), pb],
            [pa, pa, poly_add(pa, poly_mul((z3,), pg))],
        ]
        det_m = poly_det_3x3(m)
        e1 = z1 + z2 + z3
        e2 = z1 * z2 + z1 * z3 + z2 * z3
        e3 = z1 * z2 * z3
        p_sym = poly_add(
            poly_mul(
                (tau_v - Fraction(1, 1), Fraction(1, 1)),
                (Fraction(1, 1), -(Fraction(2, 1) + e1), Fraction(1, 1) + e1 + e2),
            ),
            poly_mul((Fraction(0, 1), Fraction(0, 1), -e3, e3), (Fraction(1, 1),)),
        )
        # Exact factorization det(M_mono(r)) = r * (r - 1)^2 * P(r).
        cof = (Fraction(0, 1), Fraction(1, 1), Fraction(-2, 1), Fraction(1, 1))
        expected = poly_mul(cof, p_sym)
        check(det_m == expected, f"Permutation-symmetric P(r) mismatch for {z_triple}, tau={tau_v}")

    for tau_v in [Fraction(1, 3), Fraction(1, 1), Fraction(7, 4), Fraction(5, 2)]:
        for z1_v in [Fraction(0, 1), Fraction(3, 1)]:
            for z2_v in [Fraction(0, 1), Fraction(5, 1)]:
                for z3_v in [Fraction(0, 1), Fraction(7, 1)]:
                    check_perm_poly_scalar((z1_v, z2_v, z3_v), tau_v)
        for perm in [
            (Fraction(2, 1), Fraction(3, 1), Fraction(5, 1)),
            (Fraction(2, 1), Fraction(5, 1), Fraction(3, 1)),
            (Fraction(3, 1), Fraction(2, 1), Fraction(5, 1)),
            (Fraction(3, 1), Fraction(5, 1), Fraction(2, 1)),
            (Fraction(5, 1), Fraction(2, 1), Fraction(3, 1)),
            (Fraction(5, 1), Fraction(3, 1), Fraction(2, 1)),
        ]:
            check_perm_poly_scalar(perm, tau_v)

    # 3. Sampled exact Schur-Cohn instability check at tau = 1, c = 499/1000 < 1/2 (all 3 block positions)
    c_near = Fraction(499, 1000)
    s_eps = Fraction(1, 100)
    for z_trip in [
        ((c_near, z), (z, s_eps), (z, s_eps)),
        ((z, s_eps), (c_near, z), (z, s_eps)),
        ((z, s_eps), (z, s_eps), (c_near, z)),
    ]:
        m_v, s_v = schur_margin_tau1(*z_trip)
        check(m_v > 0 and s_v < 0, f"Expected Schur instability at c=499/1000, got M={m_v}, S={s_v}")

    # 4. Bounded-degree exact bivariate identity for the universal asymptotic expansion (all tau > 0, all 0 < c < 1/2):
    #    P(r(eps)) = O(eps^3) with z1 = c, z2 = z3 = i*eps and r(eps) = 1 - 2*i*eps + (-4 + 1/c)*eps^2.
    #    Since c^2 * P(r(eps)) mod eps^3 has degree <= 1 in tau and <= 4 in c, verifying on a 5 x 5 Cartesian
    #    grid proves P(r(eps)) = O(eps^3) identically over Q(tau, c), yielding |r|^2 = 1 + 2*(1 - 2c)/c * eps^2 + O(eps^3).
    for tau_v in [Fraction(1, 4), Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(5, 2)]:
        for c_v in [Fraction(1, 10), Fraction(1, 5), Fraction(1, 4), Fraction(2, 5), Fraction(49, 100)]:
            # Compute coefficients of P(r(eps)) in eps^0, eps^1, eps^2 as Gaussian rationals!
            # r(eps) = (1,0) + (0,-2)*eps + (-4 + 1/c, 0)*eps^2
            r_re = (Fraction(1, 1), Fraction(0, 1), Fraction(-4, 1) + Fraction(1, 1) / c_v)
            r_im = (Fraction(0, 1), Fraction(-2, 1), Fraction(0, 1))

            def gpoly_add(a, b):
                return (poly_add(a[0], b[0]), poly_add(a[1], b[1]))

            def gpoly_sub(a, b):
                return (poly_sub(a[0], b[0]), poly_sub(a[1], b[1]))

            def gpoly_mul(a, b):
                return (
                    poly_sub(poly_mul(a[0], b[0]), poly_mul(a[1], b[1])),
                    poly_add(poly_mul(a[0], b[1]), poly_mul(a[1], b[0])),
                )

            def gpoly_trunc(a, max_deg):
                return (poly_trim(a[0][: max_deg + 1]), poly_trim(a[1][: max_deg + 1]))

            r_gp = (r_re, r_im)
            one_gp = ((Fraction(1, 1),), ())
            two_gp = ((Fraction(2, 1),), ())
            # e1 = c + 2*i*eps, e2 = 2*c*i*eps - eps^2, e3 = -c*eps^2
            e1_gp = ((c_v,), (Fraction(0, 1), Fraction(2, 1)))
            e2_gp = ((Fraction(0, 1), Fraction(0, 1), Fraction(-1, 1)), (Fraction(0, 1), Fraction(2, 1) * c_v))
            e3_gp = ((Fraction(0, 1), Fraction(0, 1), -c_v), ())
            r2_gp = gpoly_trunc(gpoly_mul(r_gp, r_gp), 2)
            # bracket = (1 + e1 + e2)*r^2 - (2 + e1)*r + 1
            brk = gpoly_add(
                gpoly_sub(
                    gpoly_mul(gpoly_add(gpoly_add(one_gp, e1_gp), e2_gp), r2_gp),
                    gpoly_mul(gpoly_add(two_gp, e1_gp), r_gp),
                ),
                one_gp,
            )
            fac1 = gpoly_add(r_gp, ((tau_v - Fraction(1, 1),), ()))
            fac2 = gpoly_sub(r_gp, one_gp)
            p_eval = gpoly_trunc(
                gpoly_add(gpoly_mul(fac1, brk), gpoly_mul(gpoly_mul(fac2, e3_gp), r2_gp)),
                2,
            )
            check(
                poly_is_zero(p_eval[0]) and poly_is_zero(p_eval[1]),
                f"Asymptotic root expansion failed for tau={tau_v}, c={c_v}",
            )
            # Check exact |r(eps)|^2 up to eps^2: 1 + (2*(1-2c)/c)*eps^2
            mod_sq = poly_add(poly_mul(r_re, r_re), poly_mul(r_im, r_im))
            check(mod_sq[0] == Fraction(1, 1) and mod_sq[1] == Fraction(0, 1), "|r|^2 low terms mismatch")
            expected_c2 = Fraction(2, 1) * (Fraction(1, 1) - Fraction(2, 1) * c_v) / c_v
            check(mod_sq[2] == expected_c2 and expected_c2 > 0, "|r|^2 eps^2 term must be 2(1-2c)/c > 0")

    # 5. Concrete 2D exact rational finite-horizon squared-norm growth check in the separation zone c in (1/4, 1/2)
    #    (complementing the exact analytic asymptotic and Schur-Cohn instability proofs above).
    #    Uses sign-reversed dual coordinate neg_lam := -lambda, so:
    #      (1 + z_i) x_i' = -(neg_lam + sum_{j<i} x_j' + sum_{j>i} x_j),
    #      neg_lam' = neg_lam + tau * (x_1' + x_2' + x_3').
    for tau_v, c_v, s_v, steps in [
        (Fraction(1, 1), Fraction(3, 10), Fraction(1, 10), 400),
        (Fraction(1, 2), Fraction(3, 10), Fraction(1, 10), 400),
        (Fraction(3, 2), Fraction(3, 10), Fraction(1, 10), 400),
    ]:
        z_ops = [(c_v, z), (z, s_v), (z, s_v)]
        one_g = (Fraction(1, 1), Fraction(0, 1))
        inv_1pz = [g_div(one_g, g_add(one_g, zj)) for zj in z_ops]
        x1 = (Fraction(0, 1), Fraction(0, 1))
        x2 = (Fraction(1, 1), Fraction(0, 1))
        x3 = (Fraction(0, 1), Fraction(0, 1))
        neg_lam = (Fraction(0, 1), Fraction(0, 1))
        init_norm_sq = g_abs_sq(x1) + g_abs_sq(x2) + g_abs_sq(x3) + g_abs_sq(neg_lam)
        for _ in range(steps):
            rhs1 = g_sub((z, z), g_add(neg_lam, g_add(x2, x3)))
            x1 = g_mul(inv_1pz[0], rhs1)
            rhs2 = g_sub((z, z), g_add(neg_lam, g_add(x1, x3)))
            x2 = g_mul(inv_1pz[1], rhs2)
            rhs3 = g_sub((z, z), g_add(neg_lam, g_add(x1, x2)))
            x3 = g_mul(inv_1pz[2], rhs3)
            r_sum = g_add(g_add(x1, x2), x3)
            neg_lam = g_add(neg_lam, (tau_v * r_sum[0], tau_v * r_sum[1]))
        final_norm_sq = g_abs_sq(x1) + g_abs_sq(x2) + g_abs_sq(x3) + g_abs_sq(neg_lam)
        check(
            final_norm_sq > Fraction(10, 1) * init_norm_sq,
            f"Finite-horizon 400-step 2D skew-monotone squared norm must grow >10x at tau={tau_v}, c={c_v}",
        )

    print("[PASS] Section 3: Theorem 2 monotone 3-term SOS identities, bounded-degree permutation symmetry & universal tau>0 asymptotic identities, sampled Schur check, and finite-horizon >10x squared-norm growth verified.")


# ============================================================================
# Section 4: Theorem 3 — Exact 2-Block & 3-Block Brackets & >2x Convex Breaking
# ============================================================================

def verify_section_4_theorem3_multiblock():
    z = Fraction(0, 1)
    one = Fraction(1, 1)

    # 1. Exact rational lower-bound Schur-Cohn divergence witnesses at tau = 1
    # 2-block equal modulus: c = 14978/100000, s = (-4096/10000, -4096/10000, -3382/10000) across ALL 3 pairs!
    c2_lb = Fraction(14978, 100000)
    s2_a = Fraction(-4096, 10000)
    s2_b = Fraction(-3382, 10000)
    for pair_name, z_trip in [
        ("(1,2)", ((c2_lb, s2_a), (c2_lb, s2_a), (z, s2_b))),
        ("(1,3)", ((c2_lb, s2_a), (z, s2_b), (c2_lb, s2_a))),
        ("(2,3)", ((z, s2_b), (c2_lb, s2_a), (c2_lb, s2_a))),
    ]:
        m_v, s_v = schur_margin_tau1(*z_trip)
        check(m_v > 0 and s_v < 0, f"2-block LB witness failed for pair {pair_name}: M={m_v}, S={s_v}")

    # 3-block equal modulus: c = 9287/100000, s = (-3954/10000, -3954/10000, -3954/10000)
    c3_lb = Fraction(9287, 100000)
    s3_v = Fraction(-3954, 10000)
    m3_v, s3_m = schur_margin_tau1((c3_lb, s3_v), (c3_lb, s3_v), (c3_lb, s3_v))
    check(m3_v > 0 and s3_m < 0, f"3-block LB witness failed: M={m3_v}, S={s3_m}")

    # 2. Verify ALL 8 required embedded exact rational strictly-PD Lyapunov certificates!
    #    - 3 monotone 2-block at c = 3/20 = 0.15 (delta = 0)
    #    - 3 convex 2-block at c = 7/100 = 0.07 (< (1/2) * 14978/100000 = 7489/100000, delta = 49/100)
    #    - 1 monotone 3-block at c = 93/1000 = 0.093 (delta = 0)
    #    - 1 convex 3-block at c = 9/200 = 0.045 (< (1/2) * 9287/100000 = 46435/1000000, delta = 49/100)
    check(Fraction(7, 100) * Fraction(2, 1) < c2_lb, "Convex 2-block c=7/100 must break monotone LB by >2x")
    check(Fraction(9, 200) * Fraction(2, 1) < c3_lb, "Convex 3-block c=9/200 must break monotone LB by >2x")

    required_cert_specs = {
        "mon_2blk_12": ((Fraction(3, 20), Fraction(3, 20), z), z),
        "mon_2blk_13": ((Fraction(3, 20), z, Fraction(3, 20)), z),
        "mon_2blk_23": ((z, Fraction(3, 20), Fraction(3, 20)), z),
        "mon_3blk_123": ((Fraction(93, 1000), Fraction(93, 1000), Fraction(93, 1000)), z),
        "conv_2blk_12": ((Fraction(7, 100), Fraction(7, 100), z), Fraction(49, 100)),
        "conv_2blk_13": ((Fraction(7, 100), z, Fraction(7, 100)), Fraction(49, 100)),
        "conv_2blk_23": ((z, Fraction(7, 100), Fraction(7, 100)), Fraction(49, 100)),
        "conv_3blk_123": ((Fraction(9, 200), Fraction(9, 200), Fraction(9, 200)), Fraction(49, 100)),
    }
    check(
        set(EMBEDDED_CERTS.keys()) == set(required_cert_specs.keys()),
        f"EMBEDDED_CERTS keys mismatch: got {sorted(EMBEDDED_CERTS.keys())}, expected {sorted(required_cert_specs.keys())}",
    )

    for name, (exp_c, exp_delta) in required_cert_specs.items():
        cert = EMBEDDED_CERTS[name]
        c_vec = tuple(frac_pair(x) for x in cert["c"])
        delta = frac_pair(cert["delta"])
        d_vec = tuple(frac_pair(x) for x in cert["d"])
        p_mat = [[frac_pair(el) for el in row] for row in cert["P"]]

        check(c_vec == exp_c, f"{name}: c_vec mismatch {c_vec} != {exp_c}")
        check(delta == exp_delta, f"{name}: delta mismatch {delta} != {exp_delta}")
        check(all(x >= 0 for x in d_vec), f"{name}: multipliers d_vec must be nonnegative")

        piv_p, rk_p = ldlt_exact(p_mat, require_pd=True)
        check(rk_p == 6 and all(x > 0 for x in piv_p), f"{name}: P must be strictly 6x6 PD")

        d_mat = build_dissipation_matrix_frac(p_mat, one, c_vec, delta, d_vec)
        # Verify p^k (row/col 0) cancels identically
        for j in range(9):
            check(d_mat[0][j] == 0, f"{name}: D[0][{j}] must be identically zero")
        # Extract 8x8 active submatrix [d2, d3, r, v2, v3, r', v2', v3'] = indices 1..8
        d_act = [[d_mat[i][j] for j in range(1, 9)] for i in range(1, 9)]
        piv_d, rk_d = ldlt_exact(d_act, require_pd=True)
        check(rk_d == 8 and all(x > 0 for x in piv_d), f"{name}: D_act must be strictly 8x8 PD")

    print("[PASS] Section 4: Theorem 3 Schur-Cohn brackets and all 8 required strictly-PD exact rational 2-block/3-block certificates (exact regime params, 6x6 P > 0, 8x8 D > 0) verified.")


# ============================================================================
# Section 5: Concrete Multi-Step Exact Trajectory Lyapunov Monotonicity Checks
# ============================================================================

def verify_section_5_trajectories():
    """Verify exact V_{k+1} <= V_k on concrete multi-step rational 3-block ADMM runs.

    Tests BOTH linear-quadratic AND nonsmooth piecewise-linear (L1 soft-thresholding)
    blocks using exact Fraction arithmetic!
    """
    z = Fraction(0, 1)
    one = Fraction(1, 1)

    def soft_thresh(v, lam):
        if v > lam:
            return v - lam
        if v < -lam:
            return v + lam
        return Fraction(0, 1)

    def quad_form(p_mat, s_vec):
        total = Fraction(0, 1)
        n = len(p_mat)
        for i in range(n):
            for j in range(n):
                total += p_mat[i][j] * sum(
                    (a * b for a, b in zip(s_vec[i], s_vec[j], strict=True)), Fraction(0, 1)
                )
        return total

    # Instance A: Nonsmooth 3-block convex problem in R^2 with A1=A2=A3=I_2, b=0, tau=1, beta=1:
    #   L_beta(x, lam) = sum_i f_i(x_i) - <lam, x1+x2+x3> + (1/2)||x1+x2+x3||^2
    #   dual update: lam^{k+1} = lam^k - tau * (x1^{k+1} + x2^{k+1} + x3^{k+1})
    #   f1(x1) = ||x1||_1 (nonsmooth, mu1 = 0)
    #   f2(x2) = (1/2)||x2||_1 (nonsmooth, mu2 = 0)
    #   f3(x3) = (3/16)||x3||_2^2 (strongly convex, c3 = 3/8 > 1/4, KKT solution x* = 0, lam* = 0)
    # Verify BOTH exact monotonicity V_{k+1} <= V_k AND exact bit-for-bit telescoping identity
    # V_k - V_{k+1} == sum_i (C_{1,i} + (delta+d_i)*C_{2a,i} + d_i*C_{2b,i}) + sum_i h_tilde_i' + e_k^T D e_k!
    c3 = Fraction(3, 8)
    delta = Fraction(1, 2)
    d_vec3 = (z, one, Fraction(5, 4))
    p3_t1 = [
        [Fraction(1, 2), z, z, Fraction(-1, 4), z, z],
        [z, Fraction(1, 2), z, z, z, z],
        [z, z, Fraction(7, 16) + Fraction(1, 2) * delta * (c3 - Fraction(1, 4)), Fraction(1, 8), z, Fraction(1, 4)],
        [Fraction(-1, 4), z, Fraction(1, 8), Fraction(1, 4), z, z],
        [z, z, z, z, z, z],
        [z, z, Fraction(1, 4), z, z, Fraction(1, 2)],
    ]
    d_mat3_a = build_dissipation_matrix_frac(p3_t1, one, (z, z, c3), delta, d_vec3)
    ldlt_exact(d_mat3_a)

    def dot2(u, v):
        return u[0] * v[0] + u[1] * v[1]

    def norm2_sq(u):
        return u[0] * u[0] + u[1] * u[1]

    x1 = [Fraction(7, 3), Fraction(-5, 2)]
    x2 = [Fraction(-4, 3), Fraction(11, 4)]
    x3 = [Fraction(2, 1), Fraction(-3, 2)]
    lam = [Fraction(1, 2), Fraction(-3, 4)]

    prev_state = None
    prev_v = None
    prev_h = None
    prev_g = None
    prev_x = None
    for step in range(25):
        x1_new = [soft_thresh(lam[j] - x2[j] - x3[j], one) for j in range(2)]
        x2_new = [soft_thresh(lam[j] - x1_new[j] - x3[j], Fraction(1, 2)) for j in range(2)]
        x3_new = [(lam[j] - x1_new[j] - x2_new[j]) / (one + c3) for j in range(2)]
        r_new = [x1_new[j] + x2_new[j] + x3_new[j] for j in range(2)]
        lam_new = [lam[j] - r_new[j] for j in range(2)]

        v1 = [x1_new[j] - x1[j] for j in range(2)]
        v2 = [x2_new[j] - x2[j] for j in range(2)]
        v3 = [x3_new[j] - x3[j] for j in range(2)]
        # Image-space subgradients g_i^{k+1} in partial f_i(x_i^{k+1}):
        g3_new = [lam[j] - r_new[j] for j in range(2)]
        g2_new = [lam[j] - r_new[j] + v3[j] for j in range(2)]
        g1_new = [lam[j] - r_new[j] + v2[j] + v3[j] for j in range(2)]

        h_new = (
            abs(x1_new[0]) + abs(x1_new[1]),
            Fraction(1, 2) * (abs(x2_new[0]) + abs(x2_new[1])),
            Fraction(0, 1),
        )
        s_state = [lam_new, x2_new, x3_new, r_new, v2, v3]
        v_cur = quad_form(p3_t1, s_state) + delta * sum(h_new, Fraction(0, 1))
        if step >= 1:
            check(v_cur <= prev_v, f"Nonsmooth Block 3 Lyapunov increased at step {step}: {v_cur} > {prev_v}")
            # Verify EXACT telescoping identity at step k -> k+1!
            e_vec = prev_state + [r_new, v2, v3]
            diss_val = quad_form(d_mat3_a, e_vec)
            check(diss_val >= 0, "Exact dissipation quadratic form must be >= 0")
            xs_cur = (x1_new, x2_new, x3_new)
            vs_cur = (v1, v2, v3)
            gs_cur = (g1_new, g2_new, g3_new)
            cs_cur = (z, z, c3)
            ineq_sum = Fraction(0, 1)
            for idx in range(3):
                c1_v = dot2(xs_cur[idx], gs_cur[idx]) - cs_cur[idx] * norm2_sq(xs_cur[idx]) - h_new[idx]
                c2a_v = (
                    dot2(vs_cur[idx], gs_cur[idx])
                    - Fraction(1, 2) * cs_cur[idx] * norm2_sq(vs_cur[idx])
                    - Fraction(1, 2) * cs_cur[idx] * (norm2_sq(xs_cur[idx]) - norm2_sq(prev_x[idx]))
                    - (h_new[idx] - prev_h[idx])
                )
                neg_v = [-vs_cur[idx][0], -vs_cur[idx][1]]
                c2b_v = (
                    dot2(neg_v, prev_g[idx])
                    - Fraction(1, 2) * cs_cur[idx] * norm2_sq(vs_cur[idx])
                    + Fraction(1, 2) * cs_cur[idx] * (norm2_sq(xs_cur[idx]) - norm2_sq(prev_x[idx]))
                    - (prev_h[idx] - h_new[idx])
                )
                check(c1_v >= 0 and c2a_v >= 0 and c2b_v >= 0, f"Convexity inequality violated at block {idx+1}")
                ineq_sum += c1_v + (delta + d_vec3[idx]) * c2a_v + d_vec3[idx] * c2b_v
            rhs = ineq_sum + sum(h_new, Fraction(0, 1)) + diss_val
            check(prev_v - v_cur == rhs, f"Exact telescoping identity failed at step {step}")

        prev_state = s_state
        prev_v = v_cur
        prev_h = h_new
        prev_g = (g1_new, g2_new, g3_new)
        prev_x = (x1_new, x2_new, x3_new)
        x1, x2, x3, lam = x1_new, x2_new, x3_new, lam_new
    check(prev_v < Fraction(1, 100), "Nonsmooth Block 3 trajectory should contract significantly")

    # Instance B: 2-block convex breaking trajectory at c1 = c2 = 7/100, f3(x3) = ||x3||_1 (nonsmooth, mu3=0)
    # Using embedded conv_2blk_12 certificate with exact standard dual update lam' = lam - r'!
    cert12 = EMBEDDED_CERTS["conv_2blk_12"]
    p12 = [[frac_pair(el) for el in row] for row in cert12["P"]]
    del12 = frac_pair(cert12["delta"])
    c12 = Fraction(7, 100)
    x1 = [Fraction(3, 1), Fraction(-2, 1)]
    x2 = [Fraction(-1, 2), Fraction(5, 2)]
    x3 = [Fraction(1, 1), Fraction(-1, 1)]
    lam = [Fraction(2, 3), Fraction(-1, 3)]
    prev_v = None
    for step in range(25):
        x1_new = [(lam[j] - x2[j] - x3[j]) / (one + c12) for j in range(2)]
        x2_new = [(lam[j] - x1_new[j] - x3[j]) / (one + c12) for j in range(2)]
        x3_new = [soft_thresh(lam[j] - x1_new[j] - x2_new[j], one) for j in range(2)]
        r_new = [x1_new[j] + x2_new[j] + x3_new[j] for j in range(2)]
        lam_new = [lam[j] - r_new[j] for j in range(2)]
        v2 = [x2_new[j] - x2[j] for j in range(2)]
        v3 = [x3_new[j] - x3[j] for j in range(2)]
        h_tilde_sum = abs(x3_new[0]) + abs(x3_new[1])
        s_state = [lam_new, x2_new, x3_new, r_new, v2, v3]
        v_cur = quad_form(p12, s_state) + del12 * h_tilde_sum
        if step >= 1:
            check(v_cur <= prev_v, f"Nonsmooth 2-block c=7/100 Lyapunov increased at step {step}")
        prev_v = v_cur
        x1, x2, x3, lam = x1_new, x2_new, x3_new, lam_new
    check(prev_v < Fraction(1, 2), "Nonsmooth 2-block c=7/100 trajectory should decay cleanly")

    print("[PASS] Section 5: Concrete nonsmooth L1 + quadratic exact rational trajectory Lyapunov monotonicity verified.")


def main():
    verify_section_0_negative_controls()
    verify_section_1_theorem1_sufficiency()
    verify_section_2_theorem1_converse()
    verify_section_3_theorem2_monotone()
    verify_section_4_theorem3_multiblock()
    verify_section_5_trajectories()
    print("ALL VERIFICATION SECTIONS PASSED (100% EXACT RATIONAL & SYMBOLIC Q(tau) ARITHMETIC).")


if __name__ == "__main__":
    main()
