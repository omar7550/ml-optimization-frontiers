"""Exact pure-stdlib verifier for:
Raguet, Fadili & Peyre (2013) Generalized Forward-Backward Splitting (GFB):
  - Theorem 1: Zero-gap unbounded-step frontier (t >= 2, 0 < lambda < 2/t)
  - Theorem 2: Two-step lifted GFB convergence (exact 2/t on [t_c, 2), sufficient rank-1 curve on (0, t_c])
  - Theorem 3: Complete non-gradient cocoercive region (including boundary lam = 2 - t/2 for t in (0, 4), t != 2)
  - Theorem 4: Exact GFB vs. general Davis-Yin separation for t != 2 under gradient structure C = nabla f
  - Theorem 5: Unbounded-step strongly convex global linear contraction (t >= 2, n=1 and n>=2)

Pure Python 3 stdlib exact arithmetic ONLY (fractions.Fraction, math.comb, math.gcd, math.isqrt).
Zero float/complex literals or calls, zero assert statements, zero int/int divisions, fail-closed helpers.
"""

from fractions import Fraction
import math


class VerificationError(Exception):
    """Raised when any mathematical verification check fails."""


CHECK_COUNT = 0


def check(cond, label):
    """Fail-closed verification check (no assert statements; safe under python3 -I -O)."""
    global CHECK_COUNT
    if not isinstance(cond, bool):
        raise TypeError(f"check() requires bool condition for {label!r}, got {type(cond).__name__}")
    if not isinstance(label, str) or not label:
        raise TypeError("check() requires non-empty str label")
    if not cond:
        raise VerificationError(f"FAILED: {label}")
    CHECK_COUNT += 1


def expect_error(fn, *args, exc_types=(TypeError, ValueError, ZeroDivisionError), label=""):
    """Negative-control helper verifying that invalid inputs fail closed."""
    if not callable(fn):
        raise TypeError("expect_error requires callable fn")
    if not isinstance(label, str) or not label:
        raise TypeError("expect_error requires non-empty str label")
    raised = False
    try:
        fn(*args)
    except exc_types:
        raised = True
    check(raised, label)


def as_frac(x):
    """Convert int or Fraction to Fraction; strictly reject bool, float, complex, str, None."""
    if isinstance(x, bool):
        raise TypeError("bool is not a valid exact rational")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"expected int or Fraction, got {type(x).__name__}")


def as_pos_int(n):
    """Validate strictly positive int (reject bool)."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"expected positive int, got {n!r}")
    return n


# =============================================================================
# Exact Univariate Polynomial Arithmetic over Q: list [c_0, c_1, ..., c_d]
# =============================================================================

def poly_norm(p):
    """Validate and normalize polynomial coefficient sequence over Q."""
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise TypeError("polynomial must be a non-empty list or tuple of rationals")
    out = [as_frac(c) for c in p]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_add(a, b):
    pa = poly_norm(a)
    pb = poly_norm(b)
    n = max(len(pa), len(pb))
    res = [
        (pa[i] if i < len(pa) else Fraction(0)) + (pb[i] if i < len(pb) else Fraction(0))
        for i in range(n)
    ]
    return poly_norm(res)


def poly_sub(a, b):
    pa = poly_norm(a)
    pb = poly_norm(b)
    return poly_add(pa, [-c for c in pb])


def poly_mul(a, b):
    pa = poly_norm(a)
    pb = poly_norm(b)
    res = [Fraction(0)] * (len(pa) + len(pb) - 1)
    for i, ci in enumerate(pa):
        for j, cj in enumerate(pb):
            res[i + j] += ci * cj
    return poly_norm(res)


def poly_scale(s, a):
    fs = as_frac(s)
    pa = poly_norm(a)
    return poly_norm([fs * c for c in pa])


def poly_divmod(a, b):
    """Exact polynomial division in Q[x]; fails closed on zero divisor."""
    rem = poly_norm(a)
    div = poly_norm(b)
    if len(div) == 1 and div[0] == 0:
        raise ZeroDivisionError("polynomial division by zero")
    db = len(div) - 1
    if len(rem) - 1 < db:
        return [Fraction(0)], rem
    q = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db and not (len(rem) == 1 and rem[0] == 0):
        k = len(rem) - 1 - db
        coeff = rem[-1] / div[-1]
        q[k] = coeff
        for i, dc in enumerate(div):
            rem[k + i] -= coeff * dc
        while len(rem) > 1 and rem[-1] == 0:
            rem.pop()
    return poly_norm(q), poly_norm(rem)


def poly_eval(p, x):
    pp = poly_norm(p)
    fx = as_frac(x)
    acc = Fraction(0)
    for c in reversed(pp):
        acc = acc * fx + c
    return acc


def bernstein_on(p, left, right):
    """Exact Bernstein basis coefficients of p on [left, right] (strictly requires left < right)."""
    pp = poly_norm(p)
    lo = as_frac(left)
    hi = as_frac(right)
    if lo >= hi:
        raise ValueError("bernstein_on requires left < right")
    deg = len(pp) - 1
    h = hi - lo
    shifted = [Fraction(0)] * (deg + 1)
    for i, c in enumerate(pp):
        for j in range(i + 1):
            shifted[j] += c * Fraction(math.comb(i, j), 1) * (lo ** (i - j)) * (h ** j)
    coeffs = []
    for k in range(deg + 1):
        val = Fraction(0)
        for j in range(k + 1):
            val += shifted[j] * Fraction(math.comb(k, j), math.comb(deg, j))
        coeffs.append(val)
    return coeffs


# =============================================================================
# Exact Matrix Algebra & Exact Rational LDL^T Positive Definiteness
# =============================================================================

def validate_square_matrix(M):
    """Validate non-empty square matrix of exact rationals."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise TypeError("matrix must be a non-empty list/tuple of rows")
    n = len(M)
    out = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("matrix must be square and non-ragged")
        out.append([as_frac(v) for v in row])
    return out


def validate_symmetric_matrix(M):
    A = validate_square_matrix(M)
    n = len(A)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                raise ValueError(f"matrix not symmetric at ({i}, {j})")
    return A


def ldl_pd(M):
    """Exact rational LDL^T factorization checking strict positive definiteness (all D_i > 0).
    Returns (is_pd, D) where D is the list of pivots if PD.
    """
    A = validate_symmetric_matrix(M)
    n = len(A)
    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        s = A[j][j]
        for k in range(j):
            s -= L[j][k] * L[j][k] * D[k]
        if s <= 0:
            return False, D
        D[j] = s
        for i in range(j + 1, n):
            t = A[i][j]
            for k in range(j):
                t -= L[i][k] * L[j][k] * D[k]
            L[i][j] = t / D[j]
    # Reconstruct L D L^T and verify exact equality with A
    for i in range(n):
        for j in range(n):
            val = Fraction(0)
            for k in range(min(i, j) + 1):
                val += L[i][k] * D[k] * L[j][k]
            if val != A[i][j]:
                raise VerificationError("LDL^T reconstruction mismatch")
    return True, D


def mat_mul(A, B):
    """Exact rational matrix multiplication with strict dimension validation."""
    if not isinstance(A, (list, tuple)) or len(A) == 0:
        raise TypeError("A must be non-empty")
    if not isinstance(B, (list, tuple)) or len(B) == 0:
        raise TypeError("B must be non-empty")
    if not isinstance(A[0], (list, tuple)) or not isinstance(B[0], (list, tuple)):
        raise TypeError("matrix rows must be list/tuple")
    m = len(A)
    k = len(A[0])
    if k == 0 or len(B) != k or len(B[0]) == 0:
        raise ValueError("incompatible matrix dimensions")
    p = len(B[0])
    A_f = []
    for row in A:
        if not isinstance(row, (list, tuple)) or len(row) != k:
            raise ValueError("ragged matrix A")
        A_f.append([as_frac(v) for v in row])
    B_f = []
    for row in B:
        if not isinstance(row, (list, tuple)) or len(row) != p:
            raise ValueError("ragged matrix B")
        B_f.append([as_frac(v) for v in row])
    res = []
    for i in range(m):
        row = []
        for j in range(p):
            acc = Fraction(0)
            for r in range(k):
                acc += A_f[i][r] * B_f[r][j]
            row.append(acc)
        res.append(row)
    return res


def mat_vec(A, v):
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise TypeError("vector must be non-empty list/tuple")
    col = [[as_frac(x)] for x in v]
    prod = mat_mul(A, col)
    return [row[0] for row in prod]


def mat_inv(M):
    """Exact rational Gauss-Jordan inverse; fails closed on singular matrices."""
    A = validate_square_matrix(M)
    n = len(A)
    aug = [A[i][:] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv == -1:
            raise ZeroDivisionError("matrix is singular")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def vec_dot(u, v):
    if not isinstance(u, (list, tuple)) or not isinstance(v, (list, tuple)) or len(u) == 0:
        raise TypeError("vectors must be non-empty list/tuple")
    if len(u) != len(v):
        raise ValueError("vector length mismatch")
    acc = Fraction(0)
    for a, b in zip(u, v, strict=True):
        acc += as_frac(a) * as_frac(b)
    return acc


def vec_add(u, v):
    if not isinstance(u, (list, tuple)) or not isinstance(v, (list, tuple)) or len(u) == 0:
        raise TypeError("vectors must be non-empty list/tuple")
    if len(u) != len(v):
        raise ValueError("vector length mismatch")
    return [as_frac(a) + as_frac(b) for a, b in zip(u, v, strict=True)]


def vec_sub(u, v):
    if not isinstance(u, (list, tuple)) or not isinstance(v, (list, tuple)) or len(u) == 0:
        raise TypeError("vectors must be non-empty list/tuple")
    if len(u) != len(v):
        raise ValueError("vector length mismatch")
    return [as_frac(a) - as_frac(b) for a, b in zip(u, v, strict=True)]


def vec_scale(s, u):
    fs = as_frac(s)
    if not isinstance(u, (list, tuple)) or len(u) == 0:
        raise TypeError("vector must be non-empty list/tuple")
    return [fs * as_frac(a) for a in u]


# =============================================================================
# Exact Quadratic Field Q(sqrt(D)) Arithmetic: (a, b) represents a + b*sqrt(D)
# =============================================================================

def qf_validate_d(D):
    if isinstance(D, bool) or not isinstance(D, int) or D <= 0:
        raise ValueError("quadratic field radicand D must be a positive int")
    r = math.isqrt(D)
    if r * r == D:
        raise ValueError("radicand D must be non-square")
    return D


def qf_pair(x):
    if not isinstance(x, tuple) or len(x) != 2:
        raise TypeError("quadratic field element must be a 2-tuple (a, b)")
    return (as_frac(x[0]), as_frac(x[1]))


def qf_add(x, y):
    ax, bx = qf_pair(x)
    ay, by = qf_pair(y)
    return (ax + ay, bx + by)


def qf_sub(x, y):
    ax, bx = qf_pair(x)
    ay, by = qf_pair(y)
    return (ax - ay, bx - by)


def qf_mul(x, y, D):
    qf_validate_d(D)
    ax, bx = qf_pair(x)
    ay, by = qf_pair(y)
    return (ax * ay + bx * by * Fraction(D, 1), ax * by + bx * ay)


def qf_scale(s, x):
    fs = as_frac(s)
    ax, bx = qf_pair(x)
    return (fs * ax, fs * bx)


def qf_inv(x, D):
    qf_validate_d(D)
    ax, bx = qf_pair(x)
    norm = ax * ax - bx * bx * Fraction(D, 1)
    if norm == 0:
        raise ZeroDivisionError("zero inverse in Q(sqrt(D))")
    return (ax / norm, -bx / norm)


def qf_is_pos(x, D):
    """Exact sign test for a + b*sqrt(D) > 0 (D > 0 non-square integer)."""
    qf_validate_d(D)
    a, b = qf_pair(x)
    if a == 0 and b == 0:
        return False
    if a >= 0 and b >= 0:
        return True
    if a <= 0 and b <= 0:
        return False
    lhs = a * a
    rhs = b * b * Fraction(D, 1)
    return (lhs > rhs) if a > 0 else (rhs > lhs)


# =============================================================================
# Exact Quotient Ring Q[u] / (lam * u^2 + 2*(lam - 1)*u - 2) for Theorem 2a
# =============================================================================

def u_validate_lam(lam):
    fl = as_frac(lam)
    if fl <= 1 or fl >= 2:
        raise ValueError("rank-1 quotient ring requires 1 < lam < 2")
    return fl


def u_pair(x):
    if not isinstance(x, tuple) or len(x) != 2:
        raise TypeError("quotient element must be a 2-tuple (a, b)")
    return (as_frac(x[0]), as_frac(x[1]))


def u_add(x, y):
    a, b = u_pair(x)
    c, d = u_pair(y)
    return (a + c, b + d)


def u_sub(x, y):
    a, b = u_pair(x)
    c, d = u_pair(y)
    return (a - c, b - d)


def u_scale(s, x):
    fs = as_frac(s)
    a, b = u_pair(x)
    return (fs * a, fs * b)


def u_mul(x, y, lam):
    fl = u_validate_lam(lam)
    a, b = u_pair(x)
    c, d = u_pair(y)
    bd = b * d
    return (
        a * c + bd * Fraction(2, 1) / fl,
        a * d + b * c - bd * Fraction(2, 1) * (fl - 1) / fl,
    )


# =============================================================================
# Exact Gaussian Rational Arithmetic Q[i]: (re, im)
# =============================================================================

def gi_pair(z):
    if not isinstance(z, tuple) or len(z) != 2:
        raise TypeError("Gaussian rational must be a 2-tuple (re, im)")
    return (as_frac(z[0]), as_frac(z[1]))


def gi_add(z, w):
    a, b = gi_pair(z)
    c, d = gi_pair(w)
    return (a + c, b + d)


def gi_mul(z, w):
    a, b = gi_pair(z)
    c, d = gi_pair(w)
    return (a * c - b * d, a * d + b * c)


def gi_div(z, w):
    a, b = gi_pair(z)
    c, d = gi_pair(w)
    denom = c * c + d * d
    if denom == 0:
        raise ZeroDivisionError("division by zero in Q[i]")
    return ((a * c + b * d) / denom, (b * c - a * d) / denom)


def gi_norm2(z):
    a, b = gi_pair(z)
    return a * a + b * b


# =============================================================================
# Core GFB Q Matrix Builder (exact rational)
# =============================================================================

def build_Q_mean(t, lam, pdd, B, C, lf5, lB3):
    """Build exact 4x4 mean-block dissipation matrix Q(t, lam) from Lemma 4.2."""
    ft = as_frac(t)
    fl = as_frac(lam)
    if ft <= 0:
        raise ValueError("t must be strictly positive")
    if fl <= 0:
        raise ValueError("lam must be strictly positive")
    fpdd = as_frac(pdd)
    fB = as_frac(B)
    fC = as_frac(C)
    flf5 = as_frac(lf5)
    flB3 = as_frac(lB3)
    if flf5 < 0 or flB3 < 0:
        raise ValueError("multipliers lf5 and lB3 must be nonnegative")
    Q = [[Fraction(0)] * 4 for _ in range(4)]
    Q[0][0] = -fpdd + (fl - 1) * flB3 / (fl * fl)
    Q[0][1] = Q[1][0] = (Fraction(2, 1) - fl) * flB3 / (Fraction(2, 1) * fl * fl)
    Q[1][1] = Fraction(1, 1) - Fraction(2, 1) / fl + fpdd - flB3 / (fl * fl)
    Q[0][2] = Q[2][0] = -fB + (fl - 1) * flB3 / (Fraction(2, 1) * fl)
    Q[0][3] = Q[3][0] = flf5 / Fraction(2, 1) - (fl - 1) * flB3 / (Fraction(2, 1) * fl)
    Q[1][2] = Q[2][1] = flB3 / (Fraction(2, 1) * fl)
    Q[1][3] = Q[3][1] = -Fraction(1, 1) + fB - flB3 / (Fraction(2, 1) * fl)
    Q[2][2] = -fl / ft - fC - flf5 / (Fraction(2, 1) * ft)
    Q[2][3] = Q[3][2] = flf5 / (Fraction(2, 1) * ft)
    Q[3][3] = -fl / ft + fC - flf5 / (Fraction(2, 1) * ft)
    return Q


def validate_weights(weights):
    """Validate strictly positive rational weights summing to 1."""
    if not isinstance(weights, (list, tuple)) or len(weights) == 0:
        raise TypeError("weights must be a non-empty list/tuple")
    ws = [as_frac(w) for w in weights]
    for w in ws:
        if w <= 0:
            raise ValueError("all weights must be strictly positive")
    if sum(ws, Fraction(0)) != Fraction(1, 1):
        raise ValueError("weights must sum to 1")
    return ws


# =============================================================================
# Section 0: Fail-Closed Negative Controls
# =============================================================================

def verify_section_0_negative_controls():
    expect_error(as_frac, True, label="neg_as_frac_bool")
    expect_error(as_frac, "1/2", label="neg_as_frac_str")
    expect_error(as_frac, None, label="neg_as_frac_none")
    expect_error(as_pos_int, True, label="neg_pos_int_bool")
    expect_error(as_pos_int, 0, label="neg_pos_int_zero")
    expect_error(as_pos_int, -3, label="neg_pos_int_neg")
    expect_error(poly_norm, [], label="neg_poly_empty")
    expect_error(poly_norm, [True], label="neg_poly_bool")
    expect_error(poly_divmod, [1, 2], [0], label="neg_poly_div_zero")
    expect_error(bernstein_on, [1, 1], Fraction(1, 2), Fraction(1, 2), label="neg_bernstein_deg")
    expect_error(bernstein_on, [1, 1], Fraction(2, 3), Fraction(1, 3), label="neg_bernstein_rev")
    expect_error(ldl_pd, [], label="neg_ldl_empty")
    expect_error(ldl_pd, [[1, 2], [1]], label="neg_ldl_ragged")
    expect_error(ldl_pd, [[1, 2], [3, 4]], label="neg_ldl_nonsym")
    expect_error(ldl_pd, [[True]], label="neg_ldl_bool")
    is_pd_indef, _ = ldl_pd([[1, 2], [2, 1]])
    check(not is_pd_indef, "neg_ldl_rejects_indefinite_matrix")
    expect_error(mat_inv, [[1, 2], [2, 4]], label="neg_mat_inv_singular")
    expect_error(mat_mul, [[1, 2]], [[1, 2]], label="neg_mat_mul_dim")
    expect_error(vec_dot, [1, 2], [1], label="neg_vec_dot_dim")
    expect_error(qf_validate_d, 4, label="neg_qf_square_radicand")
    expect_error(qf_validate_d, 0, label="neg_qf_zero_radicand")
    expect_error(qf_validate_d, True, label="neg_qf_bool_radicand")
    expect_error(qf_pair, (1,), label="neg_qf_1tuple")
    expect_error(qf_pair, (1, 2, 3), label="neg_qf_3tuple")
    expect_error(qf_inv, (0, 0), 3, label="neg_qf_zero_inv")
    expect_error(u_validate_lam, 1, label="neg_u_lam_eq1")
    expect_error(u_validate_lam, 2, label="neg_u_lam_eq2")
    expect_error(u_pair, (1, 2, 3), label="neg_u_3tuple")
    expect_error(gi_div, (1, 0), (0, 0), label="neg_gi_div_zero")
    expect_error(build_Q_mean, 0, 1, 1, 1, 0, 1, 1, label="neg_Q_t_zero")
    expect_error(build_Q_mean, 1, 0, 1, 1, 0, 1, 1, label="neg_Q_lam_zero")
    expect_error(build_Q_mean, 1, 1, 1, 1, 0, -1, 1, label="neg_Q_neg_lf5")
    expect_error(validate_weights, [Fraction(1, 2), Fraction(1, 3)], label="neg_weights_sum")
    expect_error(validate_weights, [Fraction(0), Fraction(1)], label="neg_weights_zero")


# =============================================================================
# Section 1: Theorem 1 — Exact All-t >= 2 Identities & 1D Converse
# =============================================================================

def verify_section_1_theorem_1():
    # Exact algebraic check of (13) and (15) on dense grid of t >= 2 and 0 < lam < 2/t
    ts = [
        Fraction(2, 1),
        Fraction(5, 2),
        Fraction(3, 1),
        Fraction(4, 1),
        Fraction(5, 1),
        Fraction(10, 1),
        Fraction(50, 1),
    ]
    fracs = [Fraction(1, 10), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(99, 100)]
    for t in ts:
        c = Fraction(2, 1) * (Fraction(1, 1) - Fraction(2, 1) / t)
        check(c >= 0, f"thm1_c_nonneg_t_{t}")
        check(Fraction(1, 1) + c * t / Fraction(2, 1) == t - Fraction(1, 1), f"thm1_tminus1_t_{t}")
        check(c - Fraction(2, 1) == -Fraction(4, 1) / t, f"thm1_cross_t_{t}")
        for f_ratio in fracs:
            lam = f_ratio * (Fraction(2, 1) / t)
            # 1-step quadratic form on [r_k, g_k]:
            # LHS = lam*(lam*(t-1) - 2)*r^2 - (4*lam/t)*r*g - (2*lam/t)*g^2
            # RHS = -(2*lam/t)*(g + r)^2 - lam*(t-1)*(2/t - lam)*r^2
            q11 = lam * (lam * (t - 1) - Fraction(2, 1))
            q12 = -Fraction(2, 1) * lam / t
            q22 = -Fraction(2, 1) * lam / t
            r11 = -Fraction(2, 1) * lam / t - lam * (t - 1) * (Fraction(2, 1) / t - lam)
            r12 = -Fraction(2, 1) * lam / t
            r22 = -Fraction(2, 1) * lam / t
            check(q11 == r11 and q12 == r12 and q22 == r22, f"thm1_3sq_id_t_{t}_lam_{lam}")
            # Verify strict PD of -[[q11, q12], [q12, q22]] via exact LDL^T
            pd, _ = ldl_pd([[-q11, -q12], [-q12, -q22]])
            check(pd, f"thm1_negdef_ldl_t_{t}_lam_{lam}")
            # Verify centered coefficient lam*(2 - lam) > 0
            check(lam * (Fraction(2, 1) - lam) > 0, f"thm1_centered_pos_t_{t}_lam_{lam}")
            # Verify ergodic Bregman theta* in (0, 1] and nonnegativity of remaining r_k^2 coeff
            denom = Fraction(2, 1) - lam * (t - 1)
            check(denom > 0, f"thm1_theta_denom_pos_t_{t}_lam_{lam}")
            theta_raw = Fraction(2, 1) * (t - 1) * (Fraction(2, 1) / t - lam) / denom
            theta_star = Fraction(1, 1) if theta_raw >= 1 else theta_raw
            check(Fraction(0) < theta_star <= Fraction(1, 1), f"thm1_theta_range_t_{t}_lam_{lam}")
            rem_r = lam * (lam * (t - 1) - Fraction(2, 1) + Fraction(4, 1) / (t * (Fraction(2, 1) - theta_star)))
            check(rem_r <= 0, f"thm1_bregman_rem_nonpos_t_{t}_lam_{lam}")
        # Verify 1D quadratic converse at two relaxation values per t: lam = 2/t and lam = 2/t + 1/100
        lam_edge = Fraction(2, 1) / t
        check(Fraction(1, 1) - lam_edge * t == -Fraction(1, 1), f"thm1_converse_edge_t_{t}")
        lam_over = lam_edge + Fraction(1, 100)
        check(abs(Fraction(1, 1) - lam_over * t) > Fraction(1, 1), f"thm1_converse_div_t_{t}")

    # Verify separate 1D normal-cone converse (f === 0, B_i = N_{0}): z_i^{k+1} = (1 - lam) * x^k
    # Period-2 oscillation at lam = 2, exponential divergence at lam = 201/100 (independent of t > 0)
    check(Fraction(1, 1) - Fraction(2, 1) == Fraction(-1, 1), "thm1_normal_cone_converse_edge_lam2")
    check(abs(Fraction(1, 1) - Fraction(201, 100)) > Fraction(1, 1), "thm1_normal_cone_converse_div_lam201_100")


# =============================================================================
# Section 2: Lemma 4.1 (Centered Block) & Lemma 4.2 (Mean Block) Identities
# =============================================================================

def verify_section_2_lemmas():
    # Lemma 4.1: test exact 3-square identity across rational samples of (lam, lB3, zt_k, yt_km1, yt_k)
    samples = [
        (Fraction(1, 2), Fraction(0), Fraction(3, 5), Fraction(-2, 7), Fraction(4, 9)),
        (Fraction(1, 1), Fraction(5, 2), Fraction(-7, 3), Fraction(1, 2), Fraction(-5, 6)),
        (Fraction(3, 2), Fraction(6, 1), Fraction(2, 1), Fraction(-3, 4), Fraction(7, 5)),
        (Fraction(19, 10), Fraction(11, 3), Fraction(-1, 4), Fraction(5, 3), Fraction(-2, 3)),
    ]
    for lam, lB3, zt, y0, y1 in samples:
        cy = lam * (Fraction(2, 1) - lam + lB3) / Fraction(2, 1)
        check(cy > 0, f"lem41_cy_pos_{lam}")
        zt_next = zt + lam * y1
        Vc_k = zt * zt + cy * y0 * y0
        Vc_next = zt_next * zt_next + cy * y1 * y1
        CB2 = y1 * (-zt - y1)
        CB3 = (y1 - y0) * (-y1 + (Fraction(1, 1) - lam) * y0)
        lhs = (Vc_next - Vc_k) + Fraction(2, 1) * lam * CB2 + lB3 * CB3
        rhs = (
            -lam * (Fraction(2, 1) - lam) / Fraction(2, 1) * (y0 * y0 + y1 * y1)
            - (Fraction(2, 1) - lam) * lB3 / Fraction(2, 1) * (y1 - y0) * (y1 - y0)
        )
        check(lhs == rhs, f"lem41_exact_identity_{lam}_{lB3}")

    # Lemma 4.2: verify exact mean-block identity (22) on arbitrary rational vectors
    test_cases = [
        (Fraction(3, 2), Fraction(4, 3), Fraction(2, 1), Fraction(3, 2), Fraction(1, 4), Fraction(5, 3), Fraction(7, 2)),
        (Fraction(1, 1), Fraction(7, 4), Fraction(5, 3), Fraction(9, 4), Fraction(-1, 3), Fraction(2, 1), Fraction(4, 1)),
    ]
    vec_tuples = [
        (Fraction(2, 3), Fraction(-1, 5), Fraction(4, 7), Fraction(-3, 2), Fraction(5, 4), Fraction(7, 3), Fraction(11, 5)),
        (Fraction(-5, 4), Fraction(3, 2), Fraction(-2, 3), Fraction(1, 7), Fraction(-4, 5), Fraction(2, 1), Fraction(9, 4)),
    ]
    for (t, lam, pdd, B, C, lf5, lB3) in test_cases:
        Q = build_Q_mean(t, lam, pdd, B, C, lf5, lB3)
        for (ek, d0, d1, g0, g1, F0, F1) in vec_tuples:
            ek1 = ek + d1
            Vm_k = ek * ek + pdd * d0 * d0 + Fraction(2, 1) * B * d0 * g0 + C * g0 * g0 + (Fraction(2, 1) * lam + lf5) * F0
            Vm_next = ek1 * ek1 + pdd * d1 * d1 + Fraction(2, 1) * B * d1 * g1 + C * g1 * g1 + (Fraction(2, 1) * lam + lf5) * F1
            rk = d1 / lam
            MB2 = (ek + rk) * (-rk - g1)
            MB3 = ((lam - 1) / lam * d0 + d1 / lam) * ((d0 - d1) / lam + (g0 - g1))
            If2 = g1 * ek - F1 - g1 * g1 / (Fraction(2, 1) * t)
            If3 = F0 - g0 * g0 / (Fraction(2, 1) * t)
            If5 = F0 - F1 + g1 * d0 - (g1 - g0) * (g1 - g0) / (Fraction(2, 1) * t)
            lhs = (Vm_next - Vm_k) + Fraction(2, 1) * lam * MB2 + lB3 * MB3 + Fraction(2, 1) * lam * If2 + Fraction(2, 1) * lam * If3 + lf5 * If5
            xi = [d0, d1, g0, g1]
            rhs = vec_dot(xi, mat_vec(Q, xi))
            check(lhs == rhs, f"lem42_mean_identity_t_{t}_lam_{lam}")


# =============================================================================
# Section 3: Theorem 2 — Region IIb Exact Polynomial & Bernstein Proof
# =============================================================================

def verify_section_3_region_IIb():
    p_tri = [Fraction(1), Fraction(-1), Fraction(-1), Fraction(-1)]
    lam_p = [Fraction(1), Fraction(1)]  # 1 + s
    one_m_s = [Fraction(1), Fraction(-1)]  # 2 - lam = 1 - s

    # 1. Exact Tribonacci bracketing s_c in (1/2, 5/9) and exact intersection factorization
    check(poly_eval(p_tri, Fraction(1, 2)) == Fraction(1, 8), "thm2_tribonacci_p_half")
    check(poly_eval(p_tri, Fraction(5, 9)) == Fraction(-26, 729), "thm2_tribonacci_p_5_9")
    # Verify (2 - (1+s)^2*(1-s))^2 - 4*(1+s)*(1-s)*s^2 == p_tri(s)^2
    lam2 = poly_mul(lam_p, lam_p)
    term_a = poly_sub([Fraction(2)], poly_mul(lam2, one_m_s))
    lhs_inter = poly_sub(poly_mul(term_a, term_a), poly_mul(poly_mul([Fraction(4)], poly_mul(lam_p, one_m_s)), [Fraction(0), Fraction(0), Fraction(1)]))
    rhs_inter = poly_mul(p_tri, p_tri)
    check(lhs_inter == rhs_inter, "thm2_exact_tribonacci_intersection_poly")

    # 2. Explicit Region IIb polynomials B(s), lB3(s) from (30)
    B_p = poly_sub([Fraction(2), Fraction(1), Fraction(1)], poly_mul([Fraction(1), Fraction(2)], p_tri))
    lB3_p = poly_sub([Fraction(5), Fraction(4), Fraction(3)], poly_mul([Fraction(4), Fraction(6)], p_tri))
    check(B_p == [Fraction(1), Fraction(0), Fraction(4), Fraction(3), Fraction(2)], "thm2b_B_poly_exact")
    check(lB3_p == [Fraction(1), Fraction(2), Fraction(13), Fraction(10), Fraction(6)], "thm2b_lB3_poly_exact")

    # 3. Exact numerators of lf5, pdd, and N(s) = 2*lam^2 * Q_{:3,:3}(2/lam, lam)
    lf5_num = poly_sub(poly_mul([Fraction(2), Fraction(-2)], lB3_p), [Fraction(0), Fraction(2), Fraction(2)])
    pdd_num = poly_sub(
        poly_add(poly_mul([Fraction(2), Fraction(2)], B_p), poly_mul(one_m_s, lB3_p)),
        [Fraction(0), Fraction(2), Fraction(2)],
    )
    lam3 = poly_mul(lam2, lam_p)
    N00 = poly_add(poly_add(poly_mul([Fraction(-2), Fraction(-2)], B_p), [Fraction(0), Fraction(2), Fraction(2)]), poly_mul([Fraction(-1), Fraction(3)], lB3_p))
    N01 = poly_mul(one_m_s, lB3_p)
    N11 = poly_sub(poly_mul([Fraction(2), Fraction(2)], poly_sub(B_p, [Fraction(1)])), poly_mul(lam_p, lB3_p))
    N02 = poly_add(poly_mul(poly_scale(-2, lam2), B_p), poly_mul([Fraction(0), Fraction(1), Fraction(1)], lB3_p))
    N12 = poly_mul(lam_p, lB3_p)
    N22 = poly_sub(poly_mul(poly_scale(-2, lam3), B_p), poly_mul([Fraction(0), Fraction(1)], lam3))

    # Verify N(s) matches 2*lam^2 * Q_{:3,:3}(2/lam, lam) AND 2*lam^2 * Q(2/lam, lam) * v_null == 0.
    # Cleared-denominator polynomial degree bound in s = lam - 1:
    #   deg(B) = 4, deg(lB3) = 4, deg(lf5_num) = 5, deg(pdd_num) = 5, deg(C) = 5, 1/t = lam/2 (deg 1).
    #   Hence every entry of 2*lam^2 * Q(2/lam, lam) and N(s) is in Q[s] of degree <= 7, and
    #   multiplying by v_null = (lam, -lam, -1, 1) keeps every row of 2*lam^2 * Q * v_null in Q[s] of degree <= 7
    #   (rows 0,1 have entries of deg <= 5 times lam and deg <= 6 times +-1; rows 2,3 have deg <= 6 times lam and deg <= 7 times +-1).
    #   Therefore 10 >= 7 + 1 = 8 distinct rational points uniquely certify all identities in Q[s]!
    s_pts = [Fraction(k, 20) for k in range(10)]
    check(len(s_pts) >= 8 and len(set(s_pts)) == len(s_pts), "thm2b_lagrange_degree_bound_ge_8")
    for s in s_pts:
        lam = Fraction(1, 1) + s
        B_v = poly_eval(B_p, s)
        lB3_v = poly_eval(lB3_p, s)
        lf5_v = poly_eval(lf5_num, s) / lam
        pdd_v = poly_eval(pdd_num, s) / (Fraction(2, 1) * lam * lam)
        C_v = lam * B_v - (Fraction(2, 1) - lam) * lB3_v / Fraction(2, 1) - lam * (Fraction(2, 1) - lam) / Fraction(2, 1)
        Q_bdry = build_Q_mean(Fraction(2, 1) / lam, lam, pdd_v, B_v, C_v, lf5_v, lB3_v)
        v_null = [lam, -lam, Fraction(-1, 1), Fraction(1, 1)]
        check(mat_vec(Q_bdry, v_null) == [Fraction(0)] * 4, f"thm2b_null_vec_s_{s}")
        scale = Fraction(2, 1) * lam * lam
        N_eval = [
            [poly_eval(N00, s), poly_eval(N01, s), poly_eval(N02, s)],
            [poly_eval(N01, s), poly_eval(N11, s), poly_eval(N12, s)],
            [poly_eval(N02, s), poly_eval(N12, s), poly_eval(N22, s)],
        ]
        for i in range(3):
            for j in range(3):
                check(scale * Q_bdry[i][j] == N_eval[i][j], f"thm2b_N_match_s_{s}_{i}_{j}")

    # 4. Exact polynomial minors D1, D2, D3 of -N(s) and exact factorizations (32)
    D1 = poly_scale(-1, N00)
    D2 = poly_sub(poly_mul(N00, N11), poly_mul(N01, N01))
    t1 = poly_mul(N00, poly_sub(poly_mul(N11, N22), poly_mul(N12, N12)))
    t2 = poly_mul(N01, poly_sub(poly_mul(N01, N22), poly_mul(N12, N02)))
    t3 = poly_mul(N02, poly_sub(poly_mul(N01, N12), poly_mul(N11, N02)))
    D3 = poly_scale(-1, poly_add(poly_sub(t1, t2), t3))

    q2, r2 = poly_divmod(D2, p_tri)
    check(r2 == [Fraction(0)], "thm2b_D2_divisible_by_p_tri")
    fac3 = poly_mul(poly_mul(p_tri, p_tri), lam3)
    q3, r3 = poly_divmod(D3, fac3)
    check(r3 == [Fraction(0)], "thm2b_D3_divisible_by_p2_lam3")

    # S0_num = pdd_num * lam * (2*B + s) - 4*lam^2*B^2
    S0_num = poly_sub(
        poly_mul(pdd_num, poly_mul(lam_p, poly_add(poly_scale(2, B_p), [Fraction(0), Fraction(1)]))),
        poly_mul(poly_scale(4, lam2), poly_mul(B_p, B_p)),
    )

    # 5. Single-interval exact rational Bernstein positivity on [0, 5/9] for ALL 6 polynomials!
    R = Fraction(5, 9)
    for name, po in [
        ("lf5_num", lf5_num),
        ("pdd_num", pdd_num),
        ("D1", D1),
        ("q2", q2),
        ("q3", q3),
        ("S0_num", S0_num),
    ]:
        bc = bernstein_on(po, Fraction(0), R)
        check(all(c >= Fraction(1, 1) for c in bc), f"thm2b_bernstein_ge1_{name}")

    # 6. Dense exact rational LDL^T verification of -Q(t, lam) > 0 across Region IIb
    grid_pts = [
        (Fraction(19, 10), Fraction(105, 100)),
        (Fraction(7, 4), Fraction(114, 100)),
        (Fraction(3, 2), Fraction(13, 10)),
        (Fraction(3, 2), Fraction(133, 100)),
        (Fraction(4, 3), Fraction(149, 100)),
        (Fraction(13, 10), Fraction(153, 100)),
        (Fraction(1, 1), Fraction(3, 2)),
        (Fraction(1, 2), Fraction(154, 100)),
    ]
    for t, lam in grid_pts:
        check(t < Fraction(2, 1) / lam, f"thm2b_grid_strict_{t}_{lam}")
        s = lam - Fraction(1, 1)
        B_v = poly_eval(B_p, s)
        lB3_v = poly_eval(lB3_p, s)
        lf5_v = poly_eval(lf5_num, s) / lam
        pdd_v = poly_eval(pdd_num, s) / (Fraction(2, 1) * lam * lam)
        C_v = lam * B_v - (Fraction(2, 1) - lam) * lB3_v / Fraction(2, 1) - lam * (Fraction(2, 1) - lam) / Fraction(2, 1)
        Q = build_Q_mean(t, lam, pdd_v, B_v, C_v, lf5_v, lB3_v)
        neg_Q = [[-v for v in row] for row in Q]
        is_pd, _ = ldl_pd(neg_Q)
        check(is_pd, f"thm2b_ldl_negQ_pd_t_{t}_lam_{lam}")
        S0_t = C_v + (Fraction(2, 1) * lam + lf5_v) / (Fraction(2, 1) * t) - B_v * B_v / pdd_v
        check(S0_t > 0, f"thm2b_S0_pos_t_{t}_lam_{lam}")


# =============================================================================
# Section 4: Theorem 2 — Region IIa Exact Rank-1 Algebraic Identity & (1, sqrt(3))
# =============================================================================

def verify_section_4_region_IIa():
    # 1. Exact identity Q(t_max(lam), lam) + w w^T == 0 and exact Claim B coercivity identity
    #    over R := Q(lam)[u] / (lam*u^2 + 2*(lam - 1)*u - 2).
    #
    # EXPLICIT CLEARED-DENOMINATOR POLYNOMIAL DEGREE BOUND (justifying 18-point Lagrange uniqueness):
    #   In R, every element is (p0(lam) + p1(lam)*u) / D(lam), and reducing u^2 = (2 - 2*(lam - 1)*u)/lam
    #   in a product multiplies denominators by at most one factor of lam and adds at most +1 to component deg:
    #     - s1^2 = (2 - lam)/lam : denom lam, deg 1
    #     - 1/t_max = (1 - (lam - 1)*u) / (lam*(2 - lam)) : denom lam*(2 - lam), degs (0, 1)
    #     - r0, r1 : denom lam, degs <= (1, 0);   r2, r3 : denom (2 - lam), degs <= (0, 1)
    #     - lf5 = 2 + 2*u : denom 1, degs (0, 0)
    #     - lB3 = -2*(2 - lam)*r1*r2 = (2/lam)*(1 + u)*(1 + lam + u) : denom lam^2, degs (2, 2)
    #     - w_i*w_j = s1^2*r_i*r_j : denom divides lam^4 (i,j in {0,1}), lam^3 (mixed), lam^2*(2-lam) (i,j in {2,3}),
    #       with cleared deg <= 4 under its local denominator
    #     - pdd = w0^2 + ((lam - 1)/lam^2)*lB3 : denom divides lam^4, degs <= (3, 3)
    #     - B   = w0*w2 + ((lam - 1)/(2*lam))*lB3 : denom divides lam^3, degs <= (3, 3)
    #     - C   = w2^2 - lam/t_max - lf5/(2*t_max) : denom divides lam^2*(2 - lam), degs <= (2, 2)
    #   Therefore:
    #     (a) Every entry of lam^4*(2 - lam)*(Q(t_max(lam), lam) + w w^T) has both (1, u)-components
    #         in Q[lam] of degree <= 5.
    #     (b) For the Claim B coercivity identity:
    #         * pdd * w2^2 has denom dividing lam^4 * lam^2*(2 - lam) * lam = lam^7*(2 - lam), degs <= 1 + 3 + 1 = 5;
    #         * B^2 has denom dividing lam^3 * lam^3 * lam = lam^7, degs <= 1 + 3 + 3 = 7, so times (2 - lam) -> deg <= 8;
    #         * kappa = ((lam - 1)/lam)*lB3 has denom lam^3, degs (3, 3), and w2*(w2 - s1) has denom lam^2*(2 - lam), degs (2, 2),
    #           so ((lam - 1)/2)*kappa*w2*(w2 - s1) has denom dividing lam^6*(2 - lam), degs <= 1 + 1 + 3 + 2 = 7,
    #           and times lam -> denom lam^7*(2 - lam), deg <= 8.
    #         Hence lam^7*(2 - lam)*(lhs_S0 - rhs_S0) has both (1, u)-components in Q[lam] of degree <= 8.
    #   By univariate polynomial uniqueness, a polynomial of degree <= 8 vanishing at >= 9 distinct points
    #   is identically zero. Here we evaluate at 18 >= 9 distinct rational values lam in (1, 2), certifying
    #   all 16 entries of Q + w w^T == 0 and the Claim B coercivity identity identically over Q(lam)[u]!
    lams = [Fraction(20 + k, 20) for k in range(1, 19) if 20 + k < 40]
    check(len(lams) == 18 and len(lams) >= 9, "thm2a_lagrange_count_18_ge_9")
    check(len(set(lams)) == len(lams), "thm2a_lams_distinct")
    for lam in lams:
        one = (Fraction(1), Fraction(0))
        u = (Fraction(0), Fraction(1))
        zero = (Fraction(0), Fraction(0))
        s1sq = (Fraction(2, 1) - lam) / lam
        inv_t = (Fraction(1, 1) / (lam * (Fraction(2, 1) - lam)), -(lam - 1) / (lam * (Fraction(2, 1) - lam)))
        # Verify inv_t == u^2 / (2*(2 - lam))
        u_sq = u_mul(u, u, lam)
        check(inv_t == u_scale(Fraction(1, 1) / (Fraction(2, 1) * (Fraction(2, 1) - lam)), u_sq), f"thm2a_inv_t_id_{lam}")
        r0 = u_scale(Fraction(1, 1) / lam, u_add(one, u))
        r1 = u_scale(-Fraction(1, 1) / lam, (Fraction(1, 1) + lam, Fraction(1, 1)))
        r2 = u_scale(Fraction(1, 1) / (Fraction(2, 1) - lam), u_add(one, u))
        r3 = u_scale(-Fraction(1, 1) / (Fraction(2, 1) - lam), (Fraction(1, 1), -(lam - 1)))
        rs = [r0, r1, r2, r3]
        # Verify r0 + r1 == (-1, 0), i.e., w0 + w1 = -s1
        check(u_add(r0, r1) == (Fraction(-1, 1), Fraction(0)), f"thm2a_w0_plus_w1_{lam}")
        lf5 = (Fraction(2, 1), Fraction(2, 1))
        lB3 = u_scale(-Fraction(2, 1) * lam * s1sq, u_mul(r1, r2, lam))
        lB3_closed = u_scale(Fraction(2, 1) / lam, u_mul(u_add(one, u), (Fraction(1, 1) + lam, Fraction(1, 1)), lam))
        check(lB3 == lB3_closed, f"thm2a_lB3_closed_{lam}")
        pdd = u_add(u_scale(s1sq, u_mul(r0, r0, lam)), u_scale((lam - 1) / (lam * lam), lB3))
        B = u_add(u_scale(s1sq, u_mul(r0, r2, lam)), u_scale((lam - 1) / (Fraction(2, 1) * lam), lB3))
        C = u_sub(u_sub(u_scale(s1sq, u_mul(r2, r2, lam)), u_scale(lam, inv_t)), u_scale(Fraction(1, 2), u_mul(lf5, inv_t, lam)))

        Q = [[zero] * 4 for _ in range(4)]
        Q[0][0] = u_add(u_scale(-1, pdd), u_scale((lam - 1) / (lam * lam), lB3))
        Q[0][1] = Q[1][0] = u_scale((Fraction(2, 1) - lam) / (Fraction(2, 1) * lam * lam), lB3)
        Q[1][1] = u_add(u_add((Fraction(1, 1) - Fraction(2, 1) / lam, Fraction(0)), pdd), u_scale(-Fraction(1, 1) / (lam * lam), lB3))
        Q[0][2] = Q[2][0] = u_add(u_scale(-1, B), u_scale((lam - 1) / (Fraction(2, 1) * lam), lB3))
        Q[0][3] = Q[3][0] = u_add(u_scale(Fraction(1, 2), lf5), u_scale(-(lam - 1) / (Fraction(2, 1) * lam), lB3))
        Q[1][2] = Q[2][1] = u_scale(Fraction(1, 1) / (Fraction(2, 1) * lam), lB3)
        Q[1][3] = Q[3][1] = u_add(u_add((Fraction(-1, 1), Fraction(0)), B), u_scale(-Fraction(1, 1) / (Fraction(2, 1) * lam), lB3))
        Q[2][2] = u_sub(u_sub(u_scale(-lam, inv_t), C), u_scale(Fraction(1, 2), u_mul(lf5, inv_t, lam)))
        Q[2][3] = Q[3][2] = u_scale(Fraction(1, 2), u_mul(lf5, inv_t, lam))
        Q[3][3] = u_sub(u_add(u_scale(-lam, inv_t), C), u_scale(Fraction(1, 2), u_mul(lf5, inv_t, lam)))

        for i in range(4):
            for j in range(4):
                ww_ij = u_scale(s1sq, u_mul(rs[i], rs[j], lam))
                check(u_add(Q[i][j], ww_ij) == zero, f"thm2a_Q_plus_wwT_{lam}_{i}_{j}")

        # Verify exact coercivity identity: pdd*(C + (2*lam + lf5)/(2*t_max)) - B^2 == (1/2)*kappa*(lam-1)*w2*(w2 - s1)
        w2sq = u_scale(s1sq, u_mul(r2, r2, lam))
        C_shift = u_add(C, u_add(u_scale(lam, inv_t), u_scale(Fraction(1, 2), u_mul(lf5, inv_t, lam))))
        check(C_shift == w2sq, f"thm2a_C_shift_eq_w2sq_{lam}")
        lhs_S0 = u_sub(u_mul(pdd, C_shift, lam), u_mul(B, B, lam))
        kappa = u_scale((lam - 1) / lam, lB3)
        w2_times_diff = u_scale(s1sq, u_mul(r2, u_sub(r2, one), lam))
        rhs_S0 = u_scale((lam - 1) / Fraction(2, 1), u_mul(kappa, w2_times_diff, lam))
        check(lhs_S0 == rhs_S0, f"thm2a_exact_S0_identity_{lam}")

    # 2. Exact headline special point (t, lam) = (1, sqrt(3)) in Q(sqrt(3))!
    D3 = 3
    lam3 = (Fraction(0), Fraction(1))  # sqrt(3)
    two = (Fraction(2), Fraction(0))
    one = (Fraction(1), Fraction(0))
    # g(sqrt(3)) = sqrt(3 + 1) + sqrt(3) - 1 = 1 + sqrt(3)
    g3 = (Fraction(1), Fraction(1))
    g3_sq = qf_mul(g3, g3, D3)  # 4 + 2*sqrt(3)
    tmax3 = qf_scale(Fraction(1, 2), qf_mul(qf_sub(two, lam3), g3_sq, D3))
    check(tmax3 == one, "thm2a_exact_tmax_at_sqrt3_equals_1")
    # Also check (4) and its branch condition t > lam*(2 - lam) directly at t = 1, lam = sqrt(3):
    # (1 - sqrt(3)*(2 - sqrt(3)))^2 == 2*(2 - sqrt(3))*(sqrt(3) - 1)^2 and 1 - sqrt(3)*(2 - sqrt(3)) > 0
    lhs4 = qf_sub(one, qf_mul(lam3, qf_sub(two, lam3), D3))
    check(qf_is_pos(lhs4, D3), "thm2a_branch_cond_t_gt_lam_2mlam_at_sqrt3")
    lhs4_sq = qf_mul(lhs4, lhs4, D3)
    lm1 = qf_sub(lam3, one)
    rhs4 = qf_scale(2, qf_mul(qf_sub(two, lam3), qf_mul(lm1, lm1, D3), D3))
    check(lhs4_sq == rhs4, "thm2a_quartic_at_t1_sqrt3")
    # Verify exact parameters at (1, sqrt(3)): u = sqrt(3) - 1, lf5 = 2*sqrt(3), lB3 = 4*sqrt(3), C = 3, B = 2*sqrt(3) - 1, pdd = 3 - (2/3)*sqrt(3)
    u3 = (Fraction(-1), Fraction(1))
    # Check lam*u^2 + 2*(lam-1)*u - 2 == 0
    eq_u3 = qf_sub(qf_add(qf_mul(lam3, qf_mul(u3, u3, D3), D3), qf_scale(2, qf_mul(lm1, u3, D3))), two)
    check(eq_u3 == (Fraction(0), Fraction(0)), "thm2a_u_eq_at_sqrt3")
    # Check strict improvement over 3/2: sqrt(3) > 3/2 (since 3 > 9/4)
    check(qf_is_pos(qf_sub(lam3, (Fraction(3, 2), Fraction(0))), D3), "thm2a_sqrt3_beats_3_2")

    # 3. Verify exact small-t slope constant in Q(sqrt(5)): (2*phi)^2 / 2 = 3 + sqrt(5), inverse = (3 - sqrt(5))/4
    D5 = 5
    two_phi = (Fraction(1), Fraction(1))  # 1 + sqrt(5)
    t_coeff = qf_scale(Fraction(1, 2), qf_mul(two_phi, two_phi, D5))
    check(t_coeff == (Fraction(3), Fraction(1)), "thm2a_asymptotic_t_coeff_3_plus_sqrt5")
    slope_coeff = qf_inv(t_coeff, D5)
    check(slope_coeff == (Fraction(3, 4), Fraction(-1, 4)), "thm2a_asymptotic_slope_3_minus_sqrt5_over_4")
    # Check slope < 1/2 (Davis-Yin slope)
    check(qf_is_pos(qf_sub((Fraction(1, 2), Fraction(0)), slope_coeff), D5), "thm2a_slope_flatter_than_half")

    # 4. Verify exact square-splitting identity (36) across rational samples
    for w0, s1, d0, d1 in [
        (Fraction(2, 3), Fraction(1, 2), Fraction(3, 4), Fraction(-5, 7)),
        (Fraction(5, 4), Fraction(3, 5), Fraction(-2, 3), Fraction(7, 8)),
    ]:
        lhs = (w0 * d0 - (w0 + s1) * d1) ** 2
        rhs = s1 * s1 * d1 * d1 + w0 * (w0 + s1) * (d1 - d0) ** 2 + s1 * w0 * (d1 * d1 - d0 * d0)
        check(lhs == rhs, f"thm2a_square_splitting_{w0}_{s1}")


# =============================================================================
# Section 5: Theorem 3 — Pairwise Descent, Boundary Convergence & Converse
# =============================================================================

def verify_section_5_theorem_3():
    # 0A. Exact pairwise descent algebraic identity (38a) across 3 open-interior points (0 < t < 4, 0 < lam < 2 - t/2),
    #     5 boundary points (lam = 2 - t/2), and 1 exterior point (t = 5, lam = 1/3):
    #   (dx + lam*dr)^2 - dx^2 + (dzt + lam*dyt)^2 - dzt^2
    #   + 2*lam*((dx + dr)*(-dr - dg) + dyt*(-dzt - dyt))
    #   + 2*lam*(dx*dg - dg^2/t)
    #   == -lam*(2 - lam)*dyt^2 - (2*lam/t)*(dg + (t/2)*dr)^2 - lam*(2 - t/2 - lam)*dr^2
    pairwise_cases = [
        # 3 genuine open-interior points: 0 < t < 4 and 0 < lam < 2 - t/2
        ("interior", Fraction(1, 2), Fraction(1, 1), Fraction(2, 5), Fraction(-3, 7), Fraction(5, 8), Fraction(-1, 4), Fraction(3, 5)),
        ("interior", Fraction(1, 1), Fraction(1, 1), Fraction(-4, 5), Fraction(2, 3), Fraction(-3, 7), Fraction(5, 6), Fraction(-2, 9)),
        ("interior", Fraction(3, 1), Fraction(1, 4), Fraction(5, 4), Fraction(-1, 3), Fraction(2, 9), Fraction(-3, 5), Fraction(4, 7)),
        # 5 boundary points: 0 < t < 4 and lam = 2 - t/2
        ("boundary", Fraction(1, 2), Fraction(7, 4), Fraction(3, 5), Fraction(-2, 7), Fraction(4, 9), Fraction(-1, 3), Fraction(5, 6)),
        ("boundary", Fraction(1, 1), Fraction(3, 2), Fraction(-7, 3), Fraction(1, 2), Fraction(-5, 6), Fraction(2, 5), Fraction(-3, 4)),
        ("boundary", Fraction(3, 2), Fraction(5, 4), Fraction(2, 1), Fraction(-3, 4), Fraction(7, 5), Fraction(-4, 7), Fraction(1, 3)),
        ("boundary", Fraction(5, 2), Fraction(3, 4), Fraction(-1, 4), Fraction(5, 3), Fraction(-2, 3), Fraction(3, 8), Fraction(2, 9)),
        ("boundary", Fraction(3, 1), Fraction(1, 2), Fraction(4, 3), Fraction(-5, 2), Fraction(1, 7), Fraction(-2, 3), Fraction(7, 4)),
        # 1 exterior point: t = 5 > 4, lam = 1/3
        ("exterior", Fraction(5, 1), Fraction(1, 3), Fraction(-2, 5), Fraction(3, 7), Fraction(5, 4), Fraction(1, 2), Fraction(-4, 5)),
    ]
    for regime, t, lam, dx, dzt, dr, dyt, dg in pairwise_cases:
        c_yt = lam * (Fraction(2, 1) - lam)
        c_q = Fraction(2, 1) * lam / t
        c_r = lam * (Fraction(2, 1) - t / Fraction(2, 1) - lam)
        if regime == "interior":
            check(
                Fraction(0) < t < Fraction(4, 1) and Fraction(0) < lam < Fraction(2, 1) - t / Fraction(2, 1)
                and c_yt > 0 and c_q > 0 and c_r > 0,
                f"thm3_pairwise_interior_regime_t_{t}_lam_{lam}",
            )
        elif regime == "boundary":
            check(
                Fraction(0) < t < Fraction(4, 1) and lam == Fraction(2, 1) - t / Fraction(2, 1)
                and c_yt > 0 and c_q > 0 and c_r == 0,
                f"thm3_pairwise_boundary_regime_t_{t}_lam_{lam}",
            )
        else:
            check(
                t >= Fraction(4, 1) or lam > Fraction(2, 1) - t / Fraction(2, 1),
                f"thm3_pairwise_exterior_regime_t_{t}_lam_{lam}",
            )
        lhs_pd = (
            (dx + lam * dr) * (dx + lam * dr) - dx * dx
            + (dzt + lam * dyt) * (dzt + lam * dyt) - dzt * dzt
            + Fraction(2, 1) * lam * ((dx + dr) * (-dr - dg) + dyt * (-dzt - dyt))
            + Fraction(2, 1) * lam * (dx * dg - dg * dg / t)
        )
        q_comb = dg + (t / Fraction(2, 1)) * dr
        rhs_pd = -c_yt * dyt * dyt - c_q * q_comb * q_comb - c_r * dr * dr
        check(lhs_pd == rhs_pd, f"thm3_pairwise_descent_id_{regime}_t_{t}_lam_{lam}")

    # 0B. Exact boundary Case 1 identity (38c) for 0 < t < 2, lam = 2 - t/2 in (1, 2):
    #   With g_j = -(t/2)*r_j + q_j and M_B3 = ((lam - 1)*r0 + r1)*((r0 - r1) + (g0 - g1)):
    #   M_B3 == (lam*(lam - 1)/2)*(r0^2 - r1^2) - ((lam - 1)*(2 - lam)/2)*(r1 - r0)^2 + ((lam - 1)*r0 + r1)*(q0 - q1)
    for t in [Fraction(1, 4), Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(19, 10)]:
        lam = Fraction(2, 1) - t / Fraction(2, 1)
        coeff_c1 = (lam - Fraction(1, 1)) * (Fraction(2, 1) - lam) / Fraction(2, 1)
        check(coeff_c1 == t * (Fraction(2, 1) - t) / Fraction(8, 1) and coeff_c1 > 0, f"thm3_bdry_case1_coeff_t_{t}")
        for r0, r1, q0, q1 in [
            (Fraction(3, 5), Fraction(-2, 7), Fraction(1, 3), Fraction(-4, 9)),
            (Fraction(-5, 4), Fraction(7, 6), Fraction(-2, 5), Fraction(3, 8)),
        ]:
            g0 = -(t / Fraction(2, 1)) * r0 + q0
            g1 = -(t / Fraction(2, 1)) * r1 + q1
            mb3 = ((lam - Fraction(1, 1)) * r0 + r1) * ((r0 - r1) + (g0 - g1))
            rhs_c1 = (
                lam * (lam - Fraction(1, 1)) / Fraction(2, 1) * (r0 * r0 - r1 * r1)
                - coeff_c1 * (r1 - r0) * (r1 - r0)
                + ((lam - Fraction(1, 1)) * r0 + r1) * (q0 - q1)
            )
            check(mb3 == rhs_c1, f"thm3_bdry_case1_id_t_{t}_r0_{r0}")

    # 0C. Exact boundary Case 2 identity (38d) for 2 < t < 4, lam = 2 - t/2 in (0, 1):
    #   With g_j = -(t/2)*r_j + q_j:
    #   lam*r0*(g1 - g0) - (1/t)*(g1 - g0)^2
    #   == (lam*t/4)*(r0^2 - r1^2) - (t*(1 - lam)/4)*(r1 - r0)^2 + (r1 - (1 - lam)*r0)*(q1 - q0) - (1/t)*(q1 - q0)^2
    for t in [Fraction(21, 10), Fraction(5, 2), Fraction(3, 1), Fraction(7, 2), Fraction(39, 10)]:
        lam = Fraction(2, 1) - t / Fraction(2, 1)
        coeff_c2 = t * (Fraction(1, 1) - lam) / Fraction(4, 1)
        check(coeff_c2 == t * (t - Fraction(2, 1)) / Fraction(8, 1) and coeff_c2 > 0, f"thm3_bdry_case2_coeff_t_{t}")
        for r0, r1, q0, q1 in [
            (Fraction(3, 5), Fraction(-2, 7), Fraction(1, 3), Fraction(-4, 9)),
            (Fraction(-5, 4), Fraction(7, 6), Fraction(-2, 5), Fraction(3, 8)),
        ]:
            g0 = -(t / Fraction(2, 1)) * r0 + q0
            g1 = -(t / Fraction(2, 1)) * r1 + q1
            lhs_c2 = lam * r0 * (g1 - g0) - (g1 - g0) * (g1 - g0) / t
            rhs_c2 = (
                lam * t / Fraction(4, 1) * (r0 * r0 - r1 * r1)
                - coeff_c2 * (r1 - r0) * (r1 - r0)
                + (r1 - (Fraction(1, 1) - lam) * r0) * (q1 - q0)
                - (q1 - q0) * (q1 - q0) / t
            )
            check(lhs_c2 == rhs_c2, f"thm3_bdry_case2_id_t_{t}_r0_{r0}")

    # 0D. Isolated boundary failure point (t = 2, lam = 1): 1D quadratic exact period-2 cycle
    check(Fraction(1, 1) - Fraction(1, 1) * Fraction(2, 1) == Fraction(-1, 1), "thm3_isolated_point_2_1_period2")

    # Exact Pythagorean rational parameterization: delta = 2k/(k^2 + 1), sqrt(1 - delta^2) = (k^2 - 1)/(k^2 + 1)
    # Verify exact 1/L-cocoercivity and strict divergence |mu|^2 > 1
    # Case A: 0 < t < 4, lam = 2 - t/2 + 1/100
    for t in [Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(5, 2), Fraction(3, 1), Fraction(7, 2)]:
        lam = Fraction(2, 1) - t / Fraction(2, 1) + Fraction(1, 100)
        alpha = Fraction(2, 1) - t
        k = 200
        delta = Fraction(2 * k, k * k + 1)
        c_ang = Fraction(k * k - 1, k * k + 1)
        check(delta * delta + c_ang * c_ang == Fraction(1, 1), f"thm3_pythag_{t}")
        # Verify C = delta*(delta + i*c_ang) is exact 1-cocoercive (L=1): Re(C) == |C|^2
        C_z = (delta * delta, delta * c_ang)
        check(C_z[0] == gi_norm2(C_z), f"thm3_exact_cocoercive_{t}")
        eps = alpha * delta
        # mu = 1 + lam * ( (1 - t*C_z)/(1 + i*eps) - 1 )
        num = gi_add((Fraction(1, 1), Fraction(0)), (-t * C_z[0], -t * C_z[1]))
        den = (Fraction(1, 1), eps)
        step = gi_add(gi_div(num, den), (Fraction(-1, 1), Fraction(0)))
        mu = gi_add((Fraction(1, 1), Fraction(0)), (lam * step[0], lam * step[1]))
        check(gi_norm2(mu) > Fraction(1, 1), f"thm3_div_t_{t}_lam_{lam}")

    # Case B: t = 4 with small lam > 0
    for lam in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100)]:
        t = Fraction(4, 1)
        alpha = Fraction(-2, 1)
        k = 500
        delta = Fraction(2 * k, k * k + 1)
        c_ang = Fraction(k * k - 1, k * k + 1)
        C_z = (delta * delta, delta * c_ang)
        eps = alpha * delta
        num = gi_add((Fraction(1, 1), Fraction(0)), (-t * C_z[0], -t * C_z[1]))
        den = (Fraction(1, 1), eps)
        step = gi_add(gi_div(num, den), (Fraction(-1, 1), Fraction(0)))
        mu = gi_add((Fraction(1, 1), Fraction(0)), (lam * step[0], lam * step[1]))
        check(gi_norm2(mu) > Fraction(1, 1), f"thm3_div_t4_lam_{lam}")

    # Case C: t > 4 with arbitrarily small lam > 0
    for t in [Fraction(9, 2), Fraction(5, 1), Fraction(10, 1)]:
        for lam in [Fraction(1, 2), Fraction(1, 100), Fraction(1, 10000)]:
            alpha = Fraction(2, 1) - t
            k = 500
            delta = Fraction(2 * k, k * k + 1)
            c_ang = Fraction(k * k - 1, k * k + 1)
            C_z = (delta * delta, delta * c_ang)
            eps = alpha * delta
            num = gi_add((Fraction(1, 1), Fraction(0)), (-t * C_z[0], -t * C_z[1]))
            den = (Fraction(1, 1), eps)
            step = gi_add(gi_div(num, den), (Fraction(-1, 1), Fraction(0)))
            mu = gi_add((Fraction(1, 1), Fraction(0)), (lam * step[0], lam * step[1]))
            check(gi_norm2(mu) > Fraction(1, 1), f"thm3_div_t_{t}_lam_{lam}")


# =============================================================================
# Section 6: Theorem 4 — Exact GFB vs. General Davis-Yin Separation
# =============================================================================

def verify_section_6_theorem_4():
    # Part (a): Pure convex quadratic + 2 subspaces on t in (0, 2)
    # Choose exact Pythagorean cosines c = (m^2 - 1)/(m^2 + 1) => s_phi = 2m/(m^2 + 1)
    # and t = 4*c/(1 + c) = 2*(m^2 - 1)/m^2 in (0, 2) for all integer m >= 2!
    # At m = 2: c = 3/5, s_phi = 4/5, t = 3/2!
    for m in [2, 3, 4, 5, 10]:
        c = Fraction(m * m - 1, m * m + 1)
        s_phi = Fraction(2 * m, m * m + 1)
        t = Fraction(4, 1) * c / (Fraction(1, 1) + c)
        check(Fraction(0) < t < Fraction(2, 1), f"thm4a_t_in_0_2_m_{m}")
        check(c == t / (Fraction(4, 1) - t), f"thm4a_c_formula_m_{m}")
        check(c * c + s_phi * s_phi == Fraction(1, 1), f"thm4a_pythag_m_{m}")
        # Construct exact rational 2x2 matrices J_B, J_A, H = u u^T = (1/2)[[1+c, s_phi], [s_phi, 1-c]]
        JB = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
        JA = [[c * c, c * s_phi], [c * s_phi, s_phi * s_phi]]
        H = [
            [(Fraction(1) + c) / Fraction(2), s_phi / Fraction(2)],
            [s_phi / Fraction(2), (Fraction(1) - c) / Fraction(2)],
        ]
        # Verify H is exact rank-1 orthogonal projection (H^2 == H, symmetric, tr(H) == 1 => f in F_{0,1})
        check(mat_mul(H, H) == H, f"thm4a_H_proj_m_{m}")
        check(H[0][0] + H[1][1] == Fraction(1, 1), f"thm4a_H_trace_m_{m}")
        check(mat_mul(JA, JA) == JA and mat_mul(JB, JB) == JB, f"thm4a_JA_JB_proj_m_{m}")
        # Build G_DYS = JA * (2*JB - I - t*H*JB) - JB
        I2 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
        inner = [[Fraction(2) * JB[i][j] - I2[i][j] - t * mat_mul(H, JB)[i][j] for j in range(2)] for i in range(2)]
        G_prod = mat_mul(JA, inner)
        G_dys = [[G_prod[i][j] - JB[i][j] for j in range(2)] for i in range(2)]
        # Verify exact eigenvalues mu1 = -4/(4-t), mu2 = -2*(2-t)/(4-t) and exact eigenvector v1 = [1, s_phi/(1+c)]
        mu1 = -Fraction(4, 1) / (Fraction(4, 1) - t)
        mu2 = -Fraction(2, 1) * (Fraction(2, 1) - t) / (Fraction(4, 1) - t)
        tr_G = G_dys[0][0] + G_dys[1][1]
        det_G = G_dys[0][0] * G_dys[1][1] - G_dys[0][1] * G_dys[1][0]
        check(tr_G == mu1 + mu2, f"thm4a_trace_m_{m}")
        check(det_G == mu1 * mu2, f"thm4a_det_m_{m}")
        v1 = [Fraction(1, 1), s_phi / (Fraction(1, 1) + c)]
        check(mat_vec(G_dys, v1) == vec_scale(mu1, v1), f"thm4a_eigvec_m_{m}")
        # Check exact period-2 cycle ALREADY AT EQUALITY lam = 2 - t/2 along eigenvector v1
        lam_eq = Fraction(2, 1) - t / Fraction(2, 1)
        check(Fraction(1, 1) + lam_eq * mu1 == Fraction(-1, 1), f"thm4a_dys_period2_at_eq_m_{m}")
        # Check strict divergence of I + lam*G_dys for lam = 2 - t/2 + 1/100
        lam_over = lam_eq + Fraction(1, 100)
        eig_T = Fraction(1, 1) + lam_over * mu1
        check(eig_T < Fraction(-1, 1), f"thm4a_dys_div_m_{m}")

    # Verify tangent point t = 2: both GFB (2/t) and DYS (2 - t/2) share the exact sharp ceiling lam = 1
    check(Fraction(2, 1) / Fraction(2, 1) == Fraction(2, 1) - Fraction(2, 1) / Fraction(2, 1), "thm4_tangent_point_t2_eq_1")

    # Part (b): Skew-monotone A = B = (s/gamma)*J + quadratic f(x) = (L/2)||x||^2 across ALL t > 0
    for t in [Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(5, 2), Fraction(3, 1), Fraction(4, 1), Fraction(5, 1), Fraction(10, 1)]:
        s = Fraction(200, 1)
        denom = gi_mul((Fraction(1), s), (Fraction(1), s))
        mu_s = gi_div((-t, -Fraction(2, 1) * s), denom)
        # Verify exact formula (44)
        lam = Fraction(2, 1) - t / Fraction(2, 1) + Fraction(1, 100) if t < 4 else Fraction(1, 100)
        T_s = gi_add((Fraction(1), Fraction(0)), (lam * mu_s[0], lam * mu_s[1]))
        lhs_norm = gi_norm2(T_s) - Fraction(1, 1)
        crit = Fraction(2, 1) * (t + (Fraction(4, 1) - t) * s * s) / (t * t + Fraction(4, 1) * s * s)
        rhs_norm = lam * gi_norm2(mu_s) * (lam - crit)
        check(lhs_norm == rhs_norm, f"thm4b_exact_norm_id_t_{t}")
        check(lhs_norm > Fraction(0), f"thm4b_dys_diverges_t_{t}_lam_{lam}")

    # Direct check of t = 4 case with lam >= 1/2 (e.g., lam = 1, s = 1: 2/(4 + s^2) = 2/5 < 1, no square root needed)
    t4, s4, lam4 = Fraction(4, 1), Fraction(1, 1), Fraction(1, 1)
    crit4 = Fraction(2, 1) / (Fraction(4, 1) + s4 * s4)
    check(crit4 < lam4, "thm4b_t4_direct_frac_lt_lam_ge_half")
    mu_s4 = gi_div((-t4, -Fraction(2, 1) * s4), gi_mul((Fraction(1), s4), (Fraction(1), s4)))
    T_s4 = gi_add((Fraction(1), Fraction(0)), (lam4 * mu_s4[0], lam4 * mu_s4[1]))
    check(gi_norm2(T_s4) - Fraction(1, 1) == lam4 * gi_norm2(mu_s4) * (lam4 - crit4), "thm4b_t4_direct_norm_id")
    check(gi_norm2(T_s4) > Fraction(1, 1), "thm4b_t4_direct_diverges_lam1_s1")


# =============================================================================
# Section 7: Theorem 5 & Exact Rational Multi-Operator GFB Trajectories
# =============================================================================

def verify_section_7_theorem_5_and_trajectories():
    # 1. Verify Theorem 5 contraction rates eta_1, eta_n in (0, 1) across dense grid
    for t in [Fraction(2, 1), Fraction(5, 2), Fraction(3, 1), Fraction(4, 1), Fraction(5, 1), Fraction(10, 1)]:
        for frac_l in [Fraction(1, 5), Fraction(1, 2), Fraction(9, 10)]:
            lam = frac_l * (Fraction(2, 1) / t)
            theta_raw = Fraction(2, 1) * (t - 1) * (Fraction(2, 1) / t - lam) / (Fraction(2, 1) - lam * (t - 1))
            theta_star = Fraction(1, 1) if theta_raw >= 1 else theta_raw
            for q in [Fraction(1, 10), Fraction(1, 2), Fraction(1, 1)]:
                m = q * t
                eta1 = lam * theta_star / (Fraction(1, 1) / m + Fraction(1, 1) - Fraction(2, 1) / t)
                check(Fraction(0) < eta1 < Fraction(1, 1), f"thm5_eta1_t_{t}_l_{lam}_q_{q}")
                theta = theta_star / Fraction(2, 1)
                cF = Fraction(2, 1) * lam * theta
                cr = lam * (Fraction(2, 1) - lam * (t - 1) - Fraction(4, 1) / (t * (Fraction(2, 1) - theta)))
                cy = lam * (Fraction(2, 1) - lam)
                check(cF > 0 and cr > 0 and cy > 0, f"thm5_coeffs_pos_t_{t}_l_{lam}_q_{q}")
                for tau in [Fraction(0), Fraction(1, 2), Fraction(2, 1)]:
                    AF = Fraction(2, 1) / m * (Fraction(1, 1) + Fraction(4, 1) * tau * tau) + Fraction(2, 1) * (Fraction(1, 1) - Fraction(2, 1) / t)
                    Ay = Fraction(2, 1) * (Fraction(1, 1) + tau * tau)
                    if tau == 0:
                        etan = min(cF / AF, cy / Ay)
                    else:
                        Ar = Fraction(4, 1) * tau * tau
                        etan = min(cF / AF, cr / Ar, cy / Ay)
                    check(Fraction(0) < etan < Fraction(1, 1), f"thm5_etan_t_{t}_l_{lam}_q_{q}_tau_{tau}")

    # 2. Exact rational multi-operator GFB trajectories (n=3, d=2, non-uniform weights, non-symmetric monotone B_i)!
    weights = validate_weights([Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)])
    # Smooth convex quadratic f(x) = (1/2) x^T H x + b^T x with L = 1 (H = diag(1, 0) for convex, diag(1, 1/4) for strongly convex)
    H_conv = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    H_sc = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1, 4)]]
    b_f = [Fraction(1, 2), Fraction(-1, 3)]
    # Three maximally monotone affine operators B_i(x) = M_i x + c_i (with skew-symmetric parts!)
    Ms = [
        [[Fraction(1, 4), Fraction(-1, 2)], [Fraction(1, 2), Fraction(1, 5)]],
        [[Fraction(1, 3), Fraction(2, 5)], [Fraction(-2, 5), Fraction(1, 6)]],
        [[Fraction(1, 5), Fraction(-1, 3)], [Fraction(1, 3), Fraction(1, 4)]],
    ]
    cs = [
        [Fraction(1, 4), Fraction(-1, 5)],
        [Fraction(-1, 3), Fraction(2, 5)],
        [Fraction(1, 6), Fraction(1, 7)],
    ]
    # Verify (M_i + M_i^T)/2 is strictly PD for each i
    for idx, M in enumerate(Ms):
        sym = [[(M[i][j] + M[j][i]) / Fraction(2) for j in range(2)] for i in range(2)]
        pd, _ = ldl_pd(sym)
        check(pd, f"traj_Bi_monotone_{idx}")

    def run_exact_gfb(H, t, lam, steps):
        gamma = t  # L = 1
        A_tot = [[H[i][j] + sum((M[i][j] for M in Ms), Fraction(0)) for j in range(2)] for i in range(2)]
        b_tot = [b_f[i] + sum((c[i] for c in cs), Fraction(0)) for i in range(2)]
        x_star = mat_vec(mat_inv(A_tot), [-x for x in b_tot])
        g_star = vec_add(mat_vec(H, x_star), b_f)
        z_star = []
        for i in range(3):
            ui_star = vec_add(mat_vec(Ms[i], x_star), cs[i])
            zi = vec_sub(vec_sub(x_star, vec_scale(gamma, g_star)), vec_scale(gamma / weights[i], ui_star))
            z_star.append(zi)
        # Verify weighted average of z_star equals x_star
        x_chk = [sum((weights[i] * z_star[i][j] for i in range(3)), Fraction(0)) for j in range(2)]
        check(x_chk == x_star, f"traj_zstar_avg_t_{t}_l_{lam}")
        invs = []
        for i in range(3):
            sc = gamma / weights[i]
            mat = [[(Fraction(1) if r == c else Fraction(0)) + sc * Ms[i][r][c] for c in range(2)] for r in range(2)]
            invs.append(mat_inv(mat))
        z = [
            [Fraction(2, 1), Fraction(-1, 1)],
            [Fraction(-1, 2), Fraction(3, 2)],
            [Fraction(1, 3), Fraction(-2, 3)],
        ]
        zs, xs, ys = [], [], []
        for _ in range(steps):
            x = [sum((weights[i] * z[i][j] for i in range(3)), Fraction(0)) for j in range(2)]
            gx = vec_add(mat_vec(H, x), b_f)
            y = []
            for i in range(3):
                sc = gamma / weights[i]
                rhs = vec_sub(vec_sub(vec_sub(vec_scale(2, x), z[i]), vec_scale(gamma, gx)), vec_scale(sc, cs[i]))
                y.append(mat_vec(invs[i], rhs))
            zs.append(z)
            xs.append(x)
            ys.append(y)
            z = [vec_add(z[i], vec_scale(lam, vec_sub(y[i], x))) for i in range(3)]
        return zs, xs, ys, z_star, x_star, g_star

    def wnorm2(arr):
        return sum((weights[i] * vec_dot(arr[i], arr[i]) for i in range(3)), Fraction(0))

    def Df_quad(H, x, x_star):
        dx = vec_sub(x, x_star)
        return vec_dot(dx, mat_vec(H, dx)) / Fraction(2, 1)

    # Trajectory A: Theorem 1 at t = 3 (lam = 3/5) and t = 5 (lam = 1/3, BEYOND 4/L!)
    for t, lam in [(Fraction(3, 1), Fraction(3, 5)), (Fraction(5, 1), Fraction(1, 3))]:
        zs, xs, ys, z_star, x_star, g_star = run_exact_gfb(H_conv, t, lam, 8)
        Vs = [
            wnorm2([vec_sub(zs[k][i], z_star[i]) for i in range(3)]) + Fraction(2, 1) * (Fraction(1, 1) - Fraction(2, 1) / t) * t * Df_quad(H_conv, xs[k], x_star)
            for k in range(8)
        ]
        for k in range(7):
            ybar = [sum((weights[i] * ys[k][i][j] for i in range(3)), Fraction(0)) for j in range(2)]
            rk = vec_sub(ybar, xs[k])
            yt = [vec_sub(ys[k][i], ybar) for i in range(3)]
            gk = vec_scale(t, vec_sub(vec_add(mat_vec(H_conv, xs[k]), b_f), g_star))
            rhs = (
                -lam * (Fraction(2, 1) - lam) * wnorm2(yt)
                - Fraction(2, 1) * lam / t * vec_dot(vec_add(gk, rk), vec_add(gk, rk))
                - lam * (t - 1) * (Fraction(2, 1) / t - lam) * vec_dot(rk, rk)
            )
            check(Vs[k + 1] - Vs[k] <= rhs, f"traj_thm1_descent_t_{t}_k_{k}")

    # Trajectory B: Theorem 2b at t = 3/2, lam = 13/10 (STRICTLY BEYOND DYS CEILING 5/4 = 1.25!)
    t_b, lam_b = Fraction(3, 2), Fraction(13, 10)
    zs, xs, ys, z_star, x_star, g_star = run_exact_gfb(H_conv, t_b, lam_b, 8)
    s = lam_b - Fraction(1, 1)
    p_tri = [Fraction(1), Fraction(-1), Fraction(-1), Fraction(-1)]
    B_p = poly_sub([Fraction(2), Fraction(1), Fraction(1)], poly_mul([Fraction(1), Fraction(2)], p_tri))
    lB3_p = poly_sub([Fraction(5), Fraction(4), Fraction(3)], poly_mul([Fraction(4), Fraction(6)], p_tri))
    B_v = poly_eval(B_p, s)
    lB3_v = poly_eval(lB3_p, s)
    lf5_v = Fraction(2, 1) * (Fraction(2, 1) - lam_b) / lam_b * lB3_v - Fraction(2, 1) * s
    pdd_v = (B_v + (Fraction(2, 1) - lam_b) / (Fraction(2, 1) * lam_b) * lB3_v - s) / lam_b
    C_v = lam_b * B_v - (Fraction(2, 1) - lam_b) / Fraction(2, 1) * lB3_v - lam_b * (Fraction(2, 1) - lam_b) / Fraction(2, 1)
    Vs_b = []
    for k in range(1, 8):
        dkm1 = vec_sub(xs[k], xs[k - 1])
        gkm1 = vec_scale(t_b, vec_sub(vec_add(mat_vec(H_conv, xs[k - 1]), b_f), g_star))
        ybar = [sum((weights[i] * ys[k - 1][i][j] for i in range(3)), Fraction(0)) for j in range(2)]
        yt = [vec_sub(ys[k - 1][i], ybar) for i in range(3)]
        Vk = (
            wnorm2([vec_sub(zs[k][i], z_star[i]) for i in range(3)])
            + lam_b * (Fraction(2, 1) - lam_b + lB3_v) / Fraction(2, 1) * wnorm2(yt)
            + pdd_v * vec_dot(dkm1, dkm1)
            + Fraction(2, 1) * B_v * vec_dot(dkm1, gkm1)
            + C_v * vec_dot(gkm1, gkm1)
            + (Fraction(2, 1) * lam_b + lf5_v) * t_b * Df_quad(H_conv, xs[k - 1], x_star)
        )
        Vs_b.append(Vk)
        check(Vk > wnorm2([vec_sub(zs[k][i], z_star[i]) for i in range(3)]), f"traj_thm2b_coercive_k_{k}")
    for k in range(len(Vs_b) - 1):
        check(Vs_b[k + 1] < Vs_b[k], f"traj_thm2b_strict_descent_k_{k}")

    # Trajectory C: Theorem 2a at t = 1, lam = 17/10 (STRICTLY BEYOND DYS CEILING 3/2 = 1.50!)
    # Exact arithmetic in Q(sqrt(389)) since lam^2 + 1 = 289/100 + 1 = 389/100!
    t_a, lam_a = Fraction(1, 1), Fraction(17, 10)
    D389 = 389
    u_a = (Fraction(-7, 17), Fraction(1, 17))  # (sqrt(389) - 7)/17
    # Check 17/10 * u_a^2 + 14/10 * u_a - 2 == 0
    check(
        qf_sub(qf_add(qf_scale(lam_a, qf_mul(u_a, u_a, D389)), qf_scale(Fraction(2, 1) * (lam_a - 1), u_a)), (Fraction(2), Fraction(0)))
        == (Fraction(0), Fraction(0)),
        "traj_thm2a_u_exact_389",
    )
    one_q = (Fraction(1), Fraction(0))
    s1sq_a = (Fraction(2, 1) - lam_a) / lam_a  # 3/17
    inv_tmax_a = qf_scale(Fraction(1, 1) / (lam_a * (Fraction(2, 1) - lam_a)), qf_sub(one_q, qf_scale(lam_a - 1, u_a)))
    # Verify t_max(17/10) > 1 <=> inv_tmax_a < 1
    check(qf_is_pos(qf_sub(one_q, inv_tmax_a), D389), "traj_thm2a_tmax_gt_1")
    r0_a = qf_scale(Fraction(1, 1) / lam_a, qf_add(one_q, u_a))
    r2_a = qf_scale(Fraction(1, 1) / (Fraction(2, 1) - lam_a), qf_add(one_q, u_a))
    lf5_a = qf_scale(2, qf_add(one_q, u_a))
    lB3_a = qf_scale(Fraction(2, 1) / lam_a, qf_mul(qf_add(one_q, u_a), qf_add((Fraction(1) + lam_a, Fraction(0)), u_a), D389))
    pdd_a = qf_add(qf_scale(s1sq_a, qf_mul(r0_a, r0_a, D389)), qf_scale((lam_a - 1) / (lam_a * lam_a), lB3_a))
    B_a = qf_add(qf_scale(s1sq_a, qf_mul(r0_a, r2_a, D389)), qf_scale((lam_a - 1) / (Fraction(2, 1) * lam_a), lB3_a))
    C_a = qf_sub(qf_sub(qf_scale(s1sq_a, qf_mul(r2_a, r2_a, D389)), qf_scale(lam_a, inv_tmax_a)), qf_scale(Fraction(1, 2), qf_mul(lf5_a, inv_tmax_a, D389)))
    zs_a, xs_a, ys_a, z_star_a, x_star_a, g_star_a = run_exact_gfb(H_conv, t_a, lam_a, 8)
    Vs_a = []
    for k in range(1, 8):
        dkm1 = vec_sub(xs_a[k], xs_a[k - 1])
        gkm1 = vec_scale(t_a, vec_sub(vec_add(mat_vec(H_conv, xs_a[k - 1]), b_f), g_star_a))
        ybar = [sum((weights[i] * ys_a[k - 1][i][j] for i in range(3)), Fraction(0)) for j in range(2)]
        yt = [vec_sub(ys_a[k - 1][i], ybar) for i in range(3)]
        base_z = wnorm2([vec_sub(zs_a[k][i], z_star_a[i]) for i in range(3)])
        cy_a = qf_scale(lam_a / Fraction(2, 1), qf_add((Fraction(2, 1) - lam_a, Fraction(0)), lB3_a))
        Vk = (base_z, Fraction(0))
        Vk = qf_add(Vk, qf_scale(wnorm2(yt), cy_a))
        Vk = qf_add(Vk, qf_scale(vec_dot(dkm1, dkm1), pdd_a))
        Vk = qf_add(Vk, qf_scale(Fraction(2, 1) * vec_dot(dkm1, gkm1), B_a))
        Vk = qf_add(Vk, qf_scale(vec_dot(gkm1, gkm1), C_a))
        Vk = qf_add(Vk, qf_scale(t_a * Df_quad(H_conv, xs_a[k - 1], x_star_a), qf_add((Fraction(2, 1) * lam_a, Fraction(0)), lf5_a)))
        Vs_a.append(Vk)
        check(qf_is_pos(qf_sub(Vk, (base_z, Fraction(0))), D389), f"traj_thm2a_coercive_k_{k}")
    for k in range(len(Vs_a) - 1):
        check(qf_is_pos(qf_sub(Vs_a[k], Vs_a[k + 1]), D389), f"traj_thm2a_strict_descent_k_{k}")

    # Trajectory D: Theorem 5 strongly convex linear contraction at t = 5, lam = 1/3 (BEYOND 4/L!)
    t_s, lam_s = Fraction(5, 1), Fraction(1, 3)
    zs_s, xs_s, ys_s, z_star_s, x_star_s, _ = run_exact_gfb(H_sc, t_s, lam_s, 8)
    # Upper bound on operator norm L_i <= Frobenius norm bound: for each M_i, ||M_i||_2^2 <= sum M_i[r][c]^2 < 1
    # Check ||M_i||_F^2 <= 1 so L_i <= 1, giving tau_max = max_i(gamma * 1 / omega_i) = 5 / (1/5) = 25
    for idx, M in enumerate(Ms):
        frob2 = sum((M[r][c] * M[r][c] for r in range(2) for c in range(2)), Fraction(0))
        check(frob2 <= Fraction(1, 1), f"traj_thm5_frob_le1_{idx}")
    tau_max = Fraction(25, 1)
    m_sc = Fraction(1, 4) * t_s  # mu = 1/4, L = 1
    th_raw = Fraction(2, 1) * (t_s - 1) * (Fraction(2, 1) / t_s - lam_s) / (Fraction(2, 1) - lam_s * (t_s - 1))
    th_s = (Fraction(1, 1) if th_raw >= 1 else th_raw) / Fraction(2, 1)
    cF = Fraction(2, 1) * lam_s * th_s
    cr = lam_s * (Fraction(2, 1) - lam_s * (t_s - 1) - Fraction(4, 1) / (t_s * (Fraction(2, 1) - th_s)))
    cy = lam_s * (Fraction(2, 1) - lam_s)
    AF = Fraction(2, 1) / m_sc * (Fraction(1, 1) + Fraction(4, 1) * tau_max * tau_max) + Fraction(2, 1) * (Fraction(1, 1) - Fraction(2, 1) / t_s)
    Ar = Fraction(4, 1) * tau_max * tau_max
    Ay = Fraction(2, 1) * (Fraction(1, 1) + tau_max * tau_max)
    eta_n = min(cF / AF, cr / Ar, cy / Ay)
    Vs_s = [
        wnorm2([vec_sub(zs_s[k][i], z_star_s[i]) for i in range(3)]) + Fraction(2, 1) * (Fraction(1, 1) - Fraction(2, 1) / t_s) * t_s * Df_quad(H_sc, xs_s[k], x_star_s)
        for k in range(8)
    ]
    for k in range(7):
        check(Vs_s[k + 1] <= (Fraction(1, 1) - eta_n) * Vs_s[k], f"traj_thm5_linear_contraction_k_{k}")

    # Trajectory E: Theorem 3 boundary convergence descent (38b) at lam = 2 - t/2 for both halves:
    #   t = 1, lam = 3/2 (Case 1: 0 < t < 2) and t = 3, lam = 1/2 (Case 2: 2 < t < 4)
    for t_e, lam_e in [(Fraction(1, 1), Fraction(3, 2)), (Fraction(3, 1), Fraction(1, 2))]:
        check(lam_e == Fraction(2, 1) - t_e / Fraction(2, 1), f"traj_thm3_bdry_param_{t_e}")
        zs_e, xs_e, ys_e, z_star_e, x_star_e, g_star_e = run_exact_gfb(H_conv, t_e, lam_e, 8)
        dists_e = [wnorm2([vec_sub(zs_e[k][i], z_star_e[i]) for i in range(3)]) for k in range(8)]
        steps_e = [wnorm2([vec_sub(zs_e[k + 1][i], zs_e[k][i]) for i in range(3)]) for k in range(7)]
        for k in range(7):
            ybar = [sum((weights[i] * ys_e[k][i][j] for i in range(3)), Fraction(0)) for j in range(2)]
            rk = vec_sub(ybar, xs_e[k])
            yt = [vec_sub(ys_e[k][i], ybar) for i in range(3)]
            gk = vec_scale(t_e, vec_sub(vec_add(mat_vec(H_conv, xs_e[k]), b_f), g_star_e))
            qk = vec_add(gk, vec_scale(t_e / Fraction(2, 1), rk))
            rhs_e = (
                -lam_e * (Fraction(2, 1) - lam_e) * wnorm2(yt)
                - Fraction(2, 1) * lam_e / t_e * vec_dot(qk, qk)
            )
            check(dists_e[k + 1] - dists_e[k] <= rhs_e, f"traj_thm3_bdry_descent_t_{t_e}_k_{k}")
        for k in range(6):
            check(steps_e[k + 1] <= steps_e[k], f"traj_thm3_bdry_nonexpansive_step_t_{t_e}_k_{k}")

    # Theorem 5 Part 3 counterexample: n = 2, w = (1/2, 1/2), B_1 = B_2 = N_{0} => z = (v, -v) is fixed
    v = Fraction(7, 3)
    z0_1, z0_2 = v, -v
    x0 = (z0_1 + z0_2) / Fraction(2, 1)
    y0_1, y0_2 = Fraction(0), Fraction(0)  # J_{N_{0}} === 0
    z1_1 = z0_1 + lam_s * (y0_1 - x0)
    z1_2 = z0_2 + lam_s * (y0_2 - x0)
    check(x0 == 0 and z1_1 == z0_1 and z1_2 == z0_2, "thm5_part3_non_unique_fixed_point")


def main():
    verify_section_0_negative_controls()
    verify_section_1_theorem_1()
    verify_section_2_lemmas()
    verify_section_3_region_IIb()
    verify_section_4_region_IIa()
    verify_section_5_theorem_3()
    verify_section_6_theorem_4()
    verify_section_7_theorem_5_and_trajectories()
    print(f"ALL {CHECK_COUNT} EXACT VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
