"""Exact pure-stdlib verification for the SAG (Schmidt, Le Roux, and Bach 2017)
step-size frontier, exact Bregman energy, strongly convex linear rates,
continuous super-1/L n=2 Bernstein certificate, tight quadratic stability frontier,
golden-ratio separation from SAGA, and L^2-vs-L^1 renewal phase transition.

Zero floats, zero asserts, zero third-party packages; safe under `python3 -I -O`.
"""

from fractions import Fraction
from itertools import permutations
from math import comb


# ---------------------------------------------------------------------------
# Verification harness (no assert statements; -O safe)
# ---------------------------------------------------------------------------

_PASS = 0
_FAIL = 0


def check(cond, label):
    global _PASS, _FAIL
    if type(cond) is not bool:
        _FAIL += 1
        raise TypeError(f"check() requires bool condition for {label!r}, got {type(cond).__name__}")
    if cond:
        _PASS += 1
    else:
        _FAIL += 1
        raise RuntimeError(f"CHECK FAILED: {label}")


def expect_error(fn, label):
    global _PASS, _FAIL
    try:
        fn()
    except (TypeError, ValueError, ZeroDivisionError):
        _PASS += 1
        return
    _FAIL += 1
    raise RuntimeError(f"NEGATIVE CONTROL FAILED (no error raised): {label}")


# ---------------------------------------------------------------------------
# Fail-closed exact-arithmetic helpers
# ---------------------------------------------------------------------------

def as_exact_fraction(x):
    if type(x) is Fraction:
        return x
    if type(x) is int:
        return Fraction(x, 1)
    raise TypeError(f"expected int or Fraction, got {type(x).__name__}")


def require_positive_int(n, name="n"):
    if type(n) is not int:
        raise TypeError(f"{name} must be an int, got {type(n).__name__}")
    if n <= 0:
        raise ValueError(f"{name} must be positive, got {n}")
    return n


def require_nonneg_int(k, name="k"):
    if type(k) is not int:
        raise TypeError(f"{name} must be an int, got {type(k).__name__}")
    if k < 0:
        raise ValueError(f"{name} must be nonnegative, got {k}")
    return k


def require_interval(interval):
    if not isinstance(interval, tuple) or len(interval) != 2:
        raise TypeError("interval must be a 2-tuple (lo, hi)")
    lo = as_exact_fraction(interval[0])
    hi = as_exact_fraction(interval[1])
    if hi < lo:
        raise ValueError(f"reversed interval: ({lo}, {hi})")
    return lo, hi


def require_vector(v):
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise TypeError("vector must be a non-empty list or tuple")
    return [as_exact_fraction(x) for x in v]


def require_matrix(M):
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise TypeError("matrix must be a non-empty list/tuple of rows")
    out = []
    cols = None
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise TypeError("matrix row must be a non-empty list/tuple")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise ValueError("ragged matrix")
        out.append([as_exact_fraction(x) for x in row])
    return out


def require_square_matrix(M):
    A = require_matrix(M)
    if len(A) != len(A[0]):
        raise ValueError(f"matrix must be square, got {len(A)}x{len(A[0])}")
    return A


def mat_transpose(M):
    A = require_matrix(M)
    r = len(A)
    c = len(A[0])
    return [[A[i][j] for i in range(r)] for j in range(c)]


def mat_mul(A, B):
    Am = require_matrix(A)
    Bm = require_matrix(B)
    rA, cA = len(Am), len(Am[0])
    rB, cB = len(Bm), len(Bm[0])
    if cA != rB:
        raise ValueError(f"incompatible matrix shapes: {rA}x{cA} and {rB}x{cB}")
    out = []
    for i in range(rA):
        row = []
        for j in range(cB):
            acc = Fraction(0)
            for k in range(cA):
                acc += Am[i][k] * Bm[k][j]
            row.append(acc)
        out.append(row)
    return out


def mat_vec(A, v):
    Am = require_matrix(A)
    vv = require_vector(v)
    if len(Am[0]) != len(vv):
        raise ValueError(f"incompatible mat_vec shapes: {len(Am)}x{len(Am[0])} and {len(vv)}")
    return [sum((a * x for a, x in zip(row, vv, strict=True)), Fraction(0)) for row in Am]


def vec_dot(u, v):
    uu = require_vector(u)
    vv = require_vector(v)
    if len(uu) != len(vv):
        raise ValueError(f"incompatible vector lengths: {len(uu)} and {len(vv)}")
    return sum((a * b for a, b in zip(uu, vv, strict=True)), Fraction(0))


def mat_sym_check(M):
    A = require_square_matrix(M)
    m = len(A)
    for i in range(m):
        for j in range(i + 1, m):
            if A[i][j] != A[j][i]:
                raise ValueError(f"matrix is not symmetric at ({i}, {j}): {A[i][j]} != {A[j][i]}")
    return A


def exact_ldlt(M):
    """Exact rational LDL^T factorization for symmetric matrices with nonzero pivots.
    Returns (L, D) where M = L diag(D) L^T. Rejects non-symmetric or zero-pivot matrices.
    """
    A = mat_sym_check(M)
    m = len(A)
    L = [[Fraction(1) if i == j else Fraction(0) for j in range(m)] for i in range(m)]
    D = [Fraction(0) for _ in range(m)]
    for j in range(m):
        acc = A[j][j]
        for k in range(j):
            acc -= L[j][k] * L[j][k] * D[k]
        if acc == 0:
            raise ValueError(f"zero pivot encountered in exact_ldlt at index {j}")
        D[j] = acc
        for i in range(j + 1, m):
            s = A[i][j]
            for k in range(j):
                s -= L[i][k] * L[j][k] * D[k]
            L[i][j] = s / D[j]
    # Reconstruct L diag(D) L^T and confirm exact identity
    LD = [[L[i][k] * D[k] for k in range(m)] for i in range(m)]
    recon = mat_mul(LD, mat_transpose(L))
    for i in range(m):
        for j in range(m):
            if recon[i][j] != A[i][j]:
                raise ValueError("LDL^T reconstruction mismatch")
    return L, D


def is_strictly_pd(M):
    _, D = exact_ldlt(M)
    return all(d > 0 for d in D)


def exact_det(M):
    A = require_square_matrix(M)
    m = len(A)
    W = [[x for x in row] for row in A]
    sign = Fraction(1)
    for i in range(m):
        piv = None
        for r in range(i, m):
            if W[r][i] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != i:
            W[i], W[piv] = W[piv], W[i]
            sign = -sign
        for r in range(i + 1, m):
            fac = W[r][i] / W[i][i]
            for c in range(i, m):
                W[r][c] -= fac * W[i][c]
    det = sign
    for i in range(m):
        det *= W[i][i]
    return det


# ---------------------------------------------------------------------------
# Exact Q[s] polynomial and Bernstein-basis helpers
# ---------------------------------------------------------------------------

def require_poly(p):
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise TypeError("polynomial must be a non-empty list/tuple of coefficients")
    return [as_exact_fraction(c) for c in p]


def poly_trim(p):
    q = require_poly(p)
    while len(q) > 1 and q[-1] == 0:
        q.pop()
    return q


def poly_add(p, q):
    pp = require_poly(p)
    qq = require_poly(q)
    m = max(len(pp), len(qq))
    out = []
    for i in range(m):
        a = pp[i] if i < len(pp) else Fraction(0)
        b = qq[i] if i < len(qq) else Fraction(0)
        out.append(a + b)
    return poly_trim(out)


def poly_sub(p, q):
    pp = require_poly(p)
    qq = require_poly(q)
    return poly_add(pp, [-c for c in qq])


def poly_scale(c, p):
    cf = as_exact_fraction(c)
    pp = require_poly(p)
    return poly_trim([cf * x for x in pp])


def poly_mul(p, q):
    pp = require_poly(p)
    qq = require_poly(q)
    out = [Fraction(0) for _ in range(len(pp) + len(qq) - 1)]
    for i, a in enumerate(pp):
        for j, b in enumerate(qq):
            out[i + j] += a * b
    return poly_trim(out)


def poly_eval(p, s):
    pp = require_poly(p)
    sf = as_exact_fraction(s)
    acc = Fraction(0)
    for c in reversed(pp):
        acc = acc * sf + c
    return acc


def power_to_bernstein(p, degree):
    """Exact conversion of p(s) = sum_{k=0}^d a_k s^k on s in [0, 1] to degree-d
    Bernstein coefficients b_j = sum_{k=0}^j a_k * C(j, k) / C(d, k).
    Fails closed if deg(p) > degree.
    """
    d = require_nonneg_int(degree, "degree")
    pp = poly_trim(p)
    if len(pp) - 1 > d:
        raise ValueError(f"polynomial degree {len(pp) - 1} exceeds target Bernstein degree {d}")
    coeffs = [pp[k] if k < len(pp) else Fraction(0) for k in range(d + 1)]
    b = []
    for j in range(d + 1):
        acc = Fraction(0)
        for k in range(j + 1):
            acc += coeffs[k] * Fraction(comb(j, k), comb(d, k))
        b.append(acc)
    return b


def require_poly_matrix(PM):
    if not isinstance(PM, (list, tuple)) or len(PM) == 0:
        raise TypeError("poly matrix must be a non-empty list/tuple of rows")
    out = []
    cols = None
    for row in PM:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise TypeError("poly matrix row must be non-empty")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise ValueError("ragged poly matrix")
        out.append([poly_trim(cell) for cell in row])
    return out


def poly_mat_transpose(PM):
    A = require_poly_matrix(PM)
    r, c = len(A), len(A[0])
    return [[A[i][j] for i in range(r)] for j in range(c)]


def poly_mat_mul(A, B):
    Am = require_poly_matrix(A)
    Bm = require_poly_matrix(B)
    rA, cA = len(Am), len(Am[0])
    rB, cB = len(Bm), len(Bm[0])
    if cA != rB:
        raise ValueError(f"incompatible poly_mat_mul shapes: {rA}x{cA} and {rB}x{cB}")
    out = []
    for i in range(rA):
        row = []
        for j in range(cB):
            acc = [Fraction(0)]
            for k in range(cA):
                acc = poly_add(acc, poly_mul(Am[i][k], Bm[k][j]))
            row.append(acc)
        out.append(row)
    return out


def poly_mat_add(A, B):
    Am = require_poly_matrix(A)
    Bm = require_poly_matrix(B)
    if len(Am) != len(Bm) or len(Am[0]) != len(Bm[0]):
        raise ValueError("incompatible shapes in poly_mat_add")
    return [
        [poly_add(a, b) for a, b in zip(rA, rB, strict=True)]
        for rA, rB in zip(Am, Bm, strict=True)
    ]


def poly_mat_bernstein(PM, degree):
    d = require_nonneg_int(degree, "degree")
    A = require_poly_matrix(PM)
    r, c = len(A), len(A[0])
    b_entries = [[power_to_bernstein(A[i][j], d) for j in range(c)] for i in range(r)]
    return [
        [[b_entries[i][j][k] for j in range(c)] for i in range(r)]
        for k in range(d + 1)
    ]


# ---------------------------------------------------------------------------
# Exact Q[p, t] bivariate polynomial and Leibniz determinant helpers
# ---------------------------------------------------------------------------

def require_bpoly(bp):
    if not isinstance(bp, dict):
        raise TypeError(f"bivariate polynomial must be a dict, got {type(bp).__name__}")
    out = {}
    for key, val in bp.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("bpoly monomial key must be a 2-tuple (deg_p, deg_t)")
        dp = require_nonneg_int(key[0], "deg_p")
        dt = require_nonneg_int(key[1], "deg_t")
        cf = as_exact_fraction(val)
        if cf != 0:
            out[(dp, dt)] = cf
    return out


def bpoly_const(c):
    cf = as_exact_fraction(c)
    return {} if cf == 0 else {(0, 0): cf}


def bpoly_add(a, b):
    aa = require_bpoly(a)
    bb = require_bpoly(b)
    out = dict(aa)
    for k, v in bb.items():
        nv = out.get(k, Fraction(0)) + v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def bpoly_sub(a, b):
    aa = require_bpoly(a)
    bb = require_bpoly(b)
    return bpoly_add(aa, {k: -v for k, v in bb.items()})


def bpoly_mul(a, b):
    aa = require_bpoly(a)
    bb = require_bpoly(b)
    out = {}
    for (pa, ta), va in aa.items():
        for (pb, tb), vb in bb.items():
            key = (pa + pb, ta + tb)
            nv = out.get(key, Fraction(0)) + va * vb
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
    return out


def bpoly_det(M):
    """Exact symbolic determinant in Q[p, t] via Leibniz expansion (no division)."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise TypeError("bpoly matrix must be non-empty")
    m = len(M)
    A = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != m:
            raise ValueError("bpoly matrix must be square")
        A.append([require_bpoly(cell) for cell in row])
    acc = {}
    for perm in permutations(range(m)):
        inv = 0
        for i in range(m):
            for j in range(i + 1, m):
                if perm[i] > perm[j]:
                    inv += 1
        term = bpoly_const(Fraction(-1) if (inv % 2 == 1) else Fraction(1))
        for i in range(m):
            term = bpoly_mul(term, A[i][perm[i]])
            if not term:
                break
        if term:
            acc = bpoly_add(acc, term)
    return acc


# ---------------------------------------------------------------------------
# Domain-specific exact constructors for Theorems 1–5
# ---------------------------------------------------------------------------

def sag_single_active_matrix(n, t):
    n = require_positive_int(n, "n")
    tf = as_exact_fraction(t)
    nf = Fraction(n, 1)
    p = Fraction(1, n)
    q = Fraction(1) - p
    a = Fraction(1) - tf / nf
    b = -tf / nf
    M1 = [
        [a * a, Fraction(0), Fraction(0)],
        [a, Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]
    M2 = [
        [Fraction(1), Fraction(2) * b, b * b],
        [Fraction(0), Fraction(1), b],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]
    return [
        [p * M1[i][j] + q * M2[i][j] for j in range(3)]
        for i in range(3)
    ]


def saga_single_active_matrix(n, t):
    n = require_positive_int(n, "n")
    tf = as_exact_fraction(t)
    nf = Fraction(n, 1)
    p = Fraction(1, n)
    q = Fraction(1) - p
    a1 = Fraction(1) - tf
    b1 = tf * (Fraction(1) - p)
    b2 = -tf / nf
    M1 = [
        [a1 * a1, Fraction(2) * a1 * b1, b1 * b1],
        [a1, b1, Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]
    M2 = [
        [Fraction(1), Fraction(2) * b2, b2 * b2],
        [Fraction(0), Fraction(1), b2],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]
    return [
        [p * M1[i][j] + q * M2[i][j] for j in range(3)]
        for i in range(3)
    ]


def sag_identical_matrix(n, t):
    n = require_positive_int(n, "n")
    tf = as_exact_fraction(t)
    nf = Fraction(n, 1)
    A = Fraction(1) - tf / nf
    B = -tf
    C = tf / nf
    D = Fraction(1, n)
    E = Fraction(1)
    F = -Fraction(1, n)
    return [
        [A * A, Fraction(2) * A * (B + C), B * B + Fraction(2) * B * C, C * C],
        [A * D, A * (E + F) + (B + C) * D, B * (E + F) + C * E, C * F],
        [D * D, Fraction(2) * D * (E + F), E * E + Fraction(2) * E * F, F * F],
        [Fraction(1, n), Fraction(0), Fraction(0), Fraction(1) - Fraction(1, n)],
    ]


def sag_renewal_moments(n, t):
    """Exact (E[R^2], E[|R|]) for R = 1 - T * t / n, T ~ Geom_1(1/n)."""
    n = require_positive_int(n, "n")
    tf = as_exact_fraction(t)
    if tf <= 0:
        raise ValueError(f"step size t must be positive, got {tf}")
    nf = Fraction(n, 1)
    er2 = Fraction(1) - Fraction(2) * tf + Fraction(2 * n - 1, n) * tf * tf
    # m = floor(n / t) computed via exact integer division
    ratio = nf / tf
    m = ratio.numerator // ratio.denominator
    q = Fraction(n - 1, n)
    el1 = Fraction(1) - tf + Fraction(2) * (q ** m) * (tf - Fraction(1) + Fraction(m, n) * tf)
    return er2, el1


def theorem2_drift_matrices(n, t, mu, rho):
    """Construct exact rational 3x3 drift matrix Mm and scalar margins for Theorem 2."""
    n = require_positive_int(n, "n")
    tf = as_exact_fraction(t)
    muf = as_exact_fraction(mu)
    rhof = as_exact_fraction(rho)
    if not (Fraction(0) < tf < Fraction(1)):
        raise ValueError(f"Theorem 2 requires 0 < t < 1, got {tf}")
    if not (Fraction(0) < muf <= Fraction(1)):
        raise ValueError(f"Theorem 2 requires 0 < mu <= 1, got {muf}")
    if not (Fraction(0) < rhof < Fraction(1, n)):
        raise ValueError(f"Theorem 2 requires 0 < rho < 1/n, got {rhof}")
    nf = Fraction(n, 1)
    r = nf * rhof
    if r >= Fraction(1, 2):
        raise ValueError(f"Theorem 2 requires r = n*rho < 1/2, got {r}")
    a = Fraction(n - 1, 1) / (Fraction(1) - r)
    gam = (Fraction(1) - rhof) / (Fraction(1) - r)
    theta = (Fraction(1) - rhof) / (Fraction(1) - r / Fraction(2))
    denom_beta = (Fraction(1) - r) - theta * tf
    if denom_beta <= 0:
        raise ValueError("Theorem 2 denominator (1 - r) - theta*t must be positive")
    beta = (gam * tf) * (gam * tf) / denom_beta
    lam1 = gam * gam * tf + beta * theta
    c_gz = lam1 / (Fraction(1) - rhof) - beta
    lam2 = gam * tf / nf
    lam7 = beta * (Fraction(1, n) - rhof)

    Pmat = [
        [Fraction(1, 2 * n), -a * tf / Fraction(2 * n)],
        [
            -a * tf / Fraction(2 * n),
            a * a * tf * tf / Fraction(2 * n) + beta * theta * nf * tf / Fraction(2),
        ],
    ]
    S0 = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0)],
    ]
    S1 = [
        [Fraction(1), -tf * Fraction(n - 1, n), -tf / nf],
        [Fraction(0), Fraction(n - 1, n), Fraction(1, n)],
    ]
    S1PS1 = mat_mul(mat_transpose(S1), mat_mul(Pmat, S1))
    S0PS0 = mat_mul(mat_transpose(S0), mat_mul(Pmat, S0))
    Mm = [
        [S1PS1[i][j] - (Fraction(1) - rhof) * S0PS0[i][j] for j in range(3)]
        for i in range(3)
    ]
    nv = [-tf / nf, Fraction(1, n)]
    s_var = vec_dot(nv, mat_vec(Pmat, nv)) - lam7 / Fraction(2)

    # Add beta * (1 - rho) * t * ||bar_y||^2
    Mm[1][1] += beta * (Fraction(1) - rhof) * tf
    # Add lam1 * (-t*<bar_g, bar_y> - (mu/2)*t^2*||bar_y||^2)
    Mm[1][2] -= tf * lam1 / Fraction(2)
    Mm[2][1] -= tf * lam1 / Fraction(2)
    Mm[1][1] -= muf * tf * tf * lam1 / Fraction(2)
    # Add lam2 * (<x, bar_g> - (mu/2)*||x||^2)
    Mm[0][2] += lam2 / Fraction(2)
    Mm[2][0] += lam2 / Fraction(2)
    Mm[0][0] -= muf * lam2 / Fraction(2)
    # Add lam7 * (-(1/2)*||bar_g - bar_y||^2)
    Mm[1][1] -= lam7 / Fraction(2)
    Mm[2][2] -= lam7 / Fraction(2)
    Mm[1][2] += lam7 / Fraction(2)
    Mm[2][1] += lam7 / Fraction(2)

    sc_gx = c_gz + beta * (Fraction(1) - rhof) - lam1 - lam2
    sc_gz = -c_gz * (Fraction(1) - rhof) - beta * (Fraction(1) - rhof) + lam1
    sc_B = -beta * (Fraction(1, n) - rhof) + lam7
    return Pmat, Mm, s_var, sc_gx, sc_gz, sc_B, c_gz, beta


# ---------------------------------------------------------------------------
# Section 0: Negative-control validation of every helper
# ---------------------------------------------------------------------------

def run_section_0_negative_controls():
    expect_error(lambda: as_exact_fraction(True), "as_exact_fraction rejects bool True")
    expect_error(lambda: as_exact_fraction(False), "as_exact_fraction rejects bool False")
    expect_error(lambda: as_exact_fraction("1/2"), "as_exact_fraction rejects str")
    expect_error(lambda: as_exact_fraction(None), "as_exact_fraction rejects None")
    expect_error(lambda: as_exact_fraction((1, 2)), "as_exact_fraction rejects tuple")
    expect_error(lambda: as_exact_fraction({"a": 1}), "as_exact_fraction rejects dict")

    expect_error(lambda: require_positive_int(0), "require_positive_int rejects 0")
    expect_error(lambda: require_positive_int(-3), "require_positive_int rejects negative")
    expect_error(lambda: require_positive_int(True), "require_positive_int rejects bool")
    expect_error(lambda: require_nonneg_int(-1), "require_nonneg_int rejects -1")
    expect_error(lambda: require_nonneg_int(False), "require_nonneg_int rejects bool")

    expect_error(lambda: require_interval((1,)), "require_interval rejects 1-tuple")
    expect_error(lambda: require_interval((1, 2, 3)), "require_interval rejects 3-tuple")
    expect_error(lambda: require_interval([1, 2]), "require_interval rejects list")
    expect_error(lambda: require_interval((2, 1)), "require_interval rejects reversed interval")
    expect_error(lambda: require_interval((True, 2)), "require_interval rejects bool endpoint")

    expect_error(lambda: require_matrix([]), "require_matrix rejects empty")
    expect_error(lambda: require_matrix([[1, 2], [3]]), "require_matrix rejects ragged")
    expect_error(lambda: require_square_matrix([[1, 2, 3], [4, 5, 6]]), "require_square_matrix rejects non-square")
    expect_error(lambda: mat_mul([[1, 2]], [[1, 2]]), "mat_mul rejects shape mismatch")
    expect_error(lambda: vec_dot([1, 2], [1, 2, 3]), "vec_dot rejects length mismatch")
    expect_error(lambda: exact_ldlt([[1, 2], [3, 4]]), "exact_ldlt rejects non-symmetric")
    expect_error(lambda: exact_ldlt([[0, 1], [1, 1]]), "exact_ldlt rejects zero pivot")

    expect_error(lambda: poly_eval([], 1), "poly_eval rejects empty poly")
    expect_error(lambda: power_to_bernstein([1, 2, 3], 1), "power_to_bernstein rejects deg > target")
    expect_error(lambda: require_bpoly([1, 2]), "require_bpoly rejects list")
    expect_error(lambda: require_bpoly({(-1, 0): 1}), "require_bpoly rejects negative exponent")
    expect_error(lambda: require_bpoly({(0, 0): True}), "require_bpoly rejects bool coeff")
    expect_error(lambda: bpoly_det([[{(0, 0): 1}, {(0, 0): 2}]]), "bpoly_det rejects non-square")
    expect_error(lambda: sag_single_active_matrix(0, 1), "sag_single_active_matrix rejects n=0")
    expect_error(lambda: sag_renewal_moments(2, 0), "sag_renewal_moments rejects t=0")
    expect_error(lambda: sag_renewal_moments(2, -1), "sag_renewal_moments rejects t<0")
    expect_error(lambda: theorem2_drift_matrices(2, 1, Fraction(1, 2), Fraction(1, 10)), "theorem2 rejects t=1")
    expect_error(lambda: theorem2_drift_matrices(2, Fraction(1, 2), Fraction(2), Fraction(1, 10)), "theorem2 rejects mu>1")
    expect_error(lambda: theorem2_drift_matrices(2, Fraction(1, 2), Fraction(1, 2), Fraction(1, 4)), "theorem2 rejects r>=1/2")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Exact Bregman Energy & O(1/K) Descent
# ---------------------------------------------------------------------------

def run_section_1_theorem_1():
    # Verify exact identities (4), (5), (7) and full-gradient/zero initialization bounds
    # on concrete exact-rational non-interpolation 3D quadratics f_i(x) = (1/2) x^T A_i x + b_i^T x
    # with sum(b_i) = 0 (so x* = 0 and grad f_i(x*) = b_i != 0!), 0 <= A_i <= L I,
    # including an instance with an affine component (A_i = 0, L_i = 0, b_i != 0)!
    instances = [
        # (n, L, A_list, b_list, x0, phi_list)
        (
            2,
            Fraction(1),
            [
                [[Fraction(1), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(1, 2), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)]],
                [[Fraction(1, 4), Fraction(1, 4), Fraction(0)],
                 [Fraction(1, 4), Fraction(1, 4), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(1)]],
            ],
            [
                [Fraction(3, 5), Fraction(-2, 7), Fraction(1, 3)],
                [Fraction(-3, 5), Fraction(2, 7), Fraction(-1, 3)],
            ],
            [Fraction(7, 4), Fraction(-5, 3), Fraction(11, 5)],
            [
                [Fraction(-3, 2), Fraction(4, 5), Fraction(-1, 2)],
                [Fraction(2, 3), Fraction(-7, 4), Fraction(5, 6)],
            ],
        ),
        (
            3,
            Fraction(2),
            [
                [[Fraction(2), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(1)]],
                [[Fraction(1), Fraction(1, 2), Fraction(0)],
                 [Fraction(1, 2), Fraction(1), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(1, 2)]],
                [[Fraction(1, 2), Fraction(0), Fraction(-1, 2)],
                 [Fraction(0), Fraction(2), Fraction(0)],
                 [Fraction(-1, 2), Fraction(0), Fraction(1, 2)]],
            ],
            [
                [Fraction(1), Fraction(-1, 2), Fraction(2, 3)],
                [Fraction(-1, 3), Fraction(1), Fraction(-1, 6)],
                [Fraction(-2, 3), Fraction(-1, 2), Fraction(-1, 2)],
            ],
            [Fraction(-4, 3), Fraction(9, 5), Fraction(-7, 2)],
            [
                [Fraction(1, 2), Fraction(-3, 4), Fraction(2, 5)],
                [Fraction(-5, 6), Fraction(1, 3), Fraction(-4, 7)],
                [Fraction(3, 2), Fraction(2, 3), Fraction(1, 4)],
            ],
        ),
        (
            4,
            Fraction(1),
            [
                [[Fraction(1), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)]],
                [[Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(1), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)]],
                [[Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(1)]],
                [[Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)],
                 [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)],
                 [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)]],
            ],
            [
                [Fraction(1, 2), Fraction(0), Fraction(-1, 4)],
                [Fraction(-1, 2), Fraction(3, 5), Fraction(0)],
                [Fraction(0), Fraction(-3, 5), Fraction(1, 2)],
                [Fraction(0), Fraction(0), Fraction(-1, 4)],
            ],
            [Fraction(5, 2), Fraction(-3, 2), Fraction(4, 3)],
            [
                [Fraction(-1), Fraction(2), Fraction(-3)],
                [Fraction(3, 2), Fraction(-1, 2), Fraction(1, 2)],
                [Fraction(0), Fraction(1), Fraction(-2)],
                [Fraction(-2, 3), Fraction(-4, 3), Fraction(5, 3)],
            ],
        ),
        # Instance 3: includes an explicit affine component (A_2 = 0, L_2 = 0, b_2 != 0)
        (
            3,
            Fraction(1),
            [
                [[Fraction(1), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(1), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(1, 2)]],
                [[Fraction(1, 2), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(1, 2), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(1)]],
                [[Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(0), Fraction(0), Fraction(0)]],
            ],
            [
                [Fraction(1, 2), Fraction(-1, 3), Fraction(1, 4)],
                [Fraction(-1, 6), Fraction(2, 3), Fraction(-3, 4)],
                [Fraction(-1, 3), Fraction(-1, 3), Fraction(1, 2)],
            ],
            [Fraction(3, 2), Fraction(-2, 5), Fraction(7, 4)],
            [
                [Fraction(-1, 2), Fraction(3, 4), Fraction(-1, 3)],
                [Fraction(5, 6), Fraction(-1, 2), Fraction(2, 3)],
                [Fraction(10, 1), Fraction(-7, 1), Fraction(4, 1)],
            ],
        ),
    ]

    for idx_inst, (n, L, As, bs, x0, phis0) in enumerate(instances):
        nf = Fraction(n, 1)
        # Verify each A_i is symmetric PSD and L*I - A_i is PSD (using exact_ldlt on shifted/eigen check via PD of (L+eps)I - A_i and exact determinant)
        for i, A in enumerate(As):
            mat_sym_check(A)
            # Check A + (1/1000)I is PD and (L + 1/1000)I - A is PD, and check exact eigenvalues via char poly at boundary
            # Actually for each A above, A_i is explicitly PSD <= L*I; verify A_i + eps I > 0 and (L+eps)I - A_i > 0
            # AND verify exact semidefiniteness via principal minors >= 0!
            for mat_name, M_chk in [
                ("A_i", A),
                ("L*I - A_i", [[(L if r == c else Fraction(0)) - A[r][c] for c in range(3)] for r in range(3)]),
            ]:
                # All 1x1, 2x2, 3x3 principal minors >= 0
                for a_idx in range(3):
                    check(M_chk[a_idx][a_idx] >= 0, f"inst {idx_inst} {mat_name} 1x1 minor {a_idx}")
                for a_idx, b_idx in [(0, 1), (0, 2), (1, 2)]:
                    sub2 = [
                        [M_chk[a_idx][a_idx], M_chk[a_idx][b_idx]],
                        [M_chk[b_idx][a_idx], M_chk[b_idx][b_idx]],
                    ]
                    check(exact_det(sub2) >= 0, f"inst {idx_inst} {mat_name} 2x2 minor ({a_idx},{b_idx})")
                check(exact_det(M_chk) >= 0, f"inst {idx_inst} {mat_name} 3x3 det")
        # Verify sum(b_i) == 0 (so x* = 0 is exact minimizer)
        for coord in range(3):
            check(sum((bs[i][coord] for i in range(n)), Fraction(0)) == 0, f"inst {idx_inst} opt coord {coord}")

        def f_i(i, u):
            return vec_dot(u, mat_vec(As[i], u)) / Fraction(2) + vec_dot(bs[i], u)

        def grad_i(i, u):
            Au = mat_vec(As[i], u)
            return [a + b for a, b in zip(Au, bs[i], strict=True)]

        def D_i(i, u, v):
            gv = grad_i(i, v)
            diff = [a - b for a, b in zip(u, v, strict=True)]
            return f_i(i, u) - f_i(i, v) - vec_dot(gv, diff)

        def g_val(u):
            return sum((f_i(i, u) for i in range(n)), Fraction(0)) / nf

        # Test Theorem 1(a) at t in {1/5, 1/2, 9/10, 1} (INCLUDING exact boundary t = 1!)
        # and Theorem 1(b) at t in {1/5, 1/2, 9/10, 99/100}
        for t in [Fraction(1, 5), Fraction(1, 2), Fraction(9, 10), Fraction(99, 100), Fraction(1)]:
            alpha = t / L
            ys0 = [grad_i(i, phis0[i]) for i in range(n)]
            bar_y0 = [sum((ys0[i][c] for i in range(n)), Fraction(0)) / nf for c in range(3)]
            x_prev = [x0[c] + alpha * bar_y0[c] for c in range(3)]

            def calc_E(xpv, phiv):
                yv = [grad_i(i, phiv[i]) for i in range(n)]
                by = [sum((yv[i][c] for i in range(n)), Fraction(0)) / nf for c in range(3)]
                Psi = sum((D_i(i, xpv, phiv[i]) for i in range(n)), Fraction(0)) / nf
                return Psi + (nf * alpha / Fraction(2)) * vec_dot(by, by)

            E0 = calc_E(x_prev, phis0)
            EE1 = Fraction(0)
            for ik in range(n):
                phis1 = [x0 if j == ik else phis0[j] for j in range(n)]
                EE1 += calc_E(x0, phis1) / nf

            gs0 = [grad_i(i, x0) for i in range(n)]
            bar_g0 = [sum((gs0[i][c] for i in range(n)), Fraction(0)) / nf for c in range(3)]
            Dg_prev = g_val(x_prev) - g_val(x0) - vec_dot(bar_g0, [x_prev[c] - x0[c] for c in range(3)])
            B0 = sum((D_i(i, x0, phis0[i]) for i in range(n)), Fraction(0)) / nf
            var_diff = sum((vec_dot([gs0[i][c] - ys0[i][c] for c in range(3)],
                                    [gs0[i][c] - ys0[i][c] for c in range(3)]) for i in range(n)), Fraction(0)) / nf
            # EXACT IDENTITY (4): E[E^{k+1}] - E^k == -D_g(x^{k-1}, x^k) - (1/n)*(B^k - (alpha/2)*var_diff)
            rhs_exact_E = -Dg_prev - (B0 - (alpha / Fraction(2)) * var_diff) / nf
            check(EE1 - E0 == rhs_exact_E, f"Thm1(a) exact identity (4) inst={idx_inst} t={t}")
            # Supermartingale bound (5)
            rhs_ineq_E = -Dg_prev - ((Fraction(1) - t) / (Fraction(2) * L * nf)) * var_diff
            check(EE1 - E0 <= rhs_ineq_E, f"Thm1(a) inequality (5) inst={idx_inst} t={t}")

            if t < Fraction(1):
                beta = (alpha * alpha * L) / (Fraction(1) - t)

                def calc_V(xv, xpv, phiv):
                    yv = [grad_i(i, phiv[i]) for i in range(n)]
                    by = [sum((yv[i][c] for i in range(n)), Fraction(0)) / nf for c in range(3)]
                    w = [xv[c] - Fraction(n - 1, 1) * alpha * by[c] for c in range(3)]
                    U = vec_dot(w, w) / Fraction(2 * n) + alpha * g_val(xpv)
                    return U + beta * calc_E(xpv, phiv)

                V0 = calc_V(x0, x_prev, phis0)
                EV1 = Fraction(0)
                for ik in range(n):
                    phis1 = [x0 if j == ik else phis0[j] for j in range(n)]
                    ys1 = [grad_i(j, phis1[j]) for j in range(n)]
                    by1 = [sum((ys1[j][c] for j in range(n)), Fraction(0)) / nf for c in range(3)]
                    x1 = [x0[c] - alpha * by1[c] for c in range(3)]
                    EV1 += calc_V(x1, x0, phis1) / nf

                # Check exact bound (7)
                grad_star_sq = sum((vec_dot([gs0[i][c] - bs[i][c] for c in range(3)],
                                            [gs0[i][c] - bs[i][c] for c in range(3)]) for i in range(n)), Fraction(0)) / nf
                drop_V = (
                    (alpha / nf) * g_val(x0)
                    + (alpha / (Fraction(2) * L * nf)) * grad_star_sq
                    + (alpha * alpha / Fraction(2 * n)) * vec_dot(bar_y0, bar_y0)
                    + (alpha / (Fraction(1) - t)) * Dg_prev
                )
                check(EV1 <= V0 - drop_V, f"Thm1(b) Lyapunov descent (7) inst={idx_inst} t={t}")

                # Check full-gradient initialization bound in Theorem 1(b)
                phis_fg = [x0 for _ in range(n)]
                ys_fg = [grad_i(i, x0) for i in range(n)]
                by_fg = [sum((ys_fg[i][c] for i in range(n)), Fraction(0)) / nf for c in range(3)]
                xp_fg = [x0[c] + alpha * by_fg[c] for c in range(3)]
                V0_fg = calc_V(x0, xp_fg, phis_fg)
                fg_coeff = alpha * (
                    Fraction(1)
                    + Fraction(2) * t * (
                        Fraction((n - 1) * (n - 1), n)
                        + Fraction(1)
                        + t / Fraction(2)
                        + t * (nf + t) / (Fraction(2) * (Fraction(1) - t))
                    )
                )
                V0_fg_ub = vec_dot(x0, x0) / nf + fg_coeff * g_val(x0)
                check(V0_fg <= V0_fg_ub, f"Thm1(b) full-grad V^0 upper bound inst={idx_inst} t={t}")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Closed-Form Strongly Convex Linear Rate
# ---------------------------------------------------------------------------

def run_section_2_theorem_2():
    # 2A. Exact polynomial identity (28):
    #     (1 - 2r)(1 - r)(2 - r) - (1 - 2r)(2 - 4r + r^2) == r(1 - 2r) in Q[r]
    p_1m2r = [Fraction(1), Fraction(-2)]
    p_1mr = [Fraction(1), Fraction(-1)]
    p_2mr = [Fraction(2), Fraction(-1)]
    p_den = [Fraction(2), Fraction(-4), Fraction(1)]
    p_num = poly_mul(p_1m2r, poly_mul(p_1mr, p_2mr))
    lhs_poly = poly_sub(p_num, poly_mul(p_1m2r, p_den))
    rhs_poly = poly_mul([Fraction(0), Fraction(1)], p_1m2r)
    check(lhs_poly == rhs_poly, "Thm2 exact polynomial identity (28) in Q[r]")

    # 2A'. Exact Bernstein proof that h(r) = N(r)/D(r) is strictly decreasing on [0, 1/2],
    #      exact identity (1 - r)*D(r) - N(r) == r*(1 - r)^2 in Q[r], and exact root bracket for r*(1/2)
    p_num_prime = [Fraction(k, 1) * p_num[k] for k in range(1, len(p_num))]
    p_den_prime = [Fraction(k, 1) * p_den[k] for k in range(1, len(p_den))]
    p_wronsk = poly_sub(poly_mul(p_num_prime, p_den), poly_mul(p_num, p_den_prime))
    check(p_wronsk == [Fraction(-6), Fraction(24), Fraction(-33), Fraction(16), Fraction(-2)],
          "Thm2 exact Wronskian N'D - ND' in Q[r]")
    p_wronsk_half = [p_wronsk[k] / Fraction(2 ** k, 1) for k in range(len(p_wronsk))]
    b_wronsk = power_to_bernstein(p_wronsk_half, 4)
    check(b_wronsk == [Fraction(-6), Fraction(-3), Fraction(-11, 8), Fraction(-5, 8), Fraction(-3, 8)],
          "Thm2 exact Bernstein coeffs of h'(s/2) numerator")
    check(all(val < 0 for val in b_wronsk), "Thm2 h(r) strictly decreasing on [0, 1/2]")

    lhs_1mr = poly_sub(poly_mul(p_1mr, p_den), p_num)
    rhs_1mr = poly_mul([Fraction(0), Fraction(1)], poly_mul(p_1mr, p_1mr))
    check(lhs_1mr == rhs_1mr, "Thm2 exact identity (1-r)D(r) - N(r) == r(1-r)^2 in Q[r]")

    # Exact root bracket r*(1/2) in (3200/10000, 3201/10000)
    r_lo = Fraction(3200, 10000)
    r_hi = Fraction(3201, 10000)
    h_lo = poly_eval(p_num, r_lo) / poly_eval(p_den, r_lo)
    h_hi = poly_eval(p_num, r_hi) / poly_eval(p_den, r_hi)
    check(h_lo > Fraction(1, 2) and h_hi < Fraction(1, 2), "Thm2 exact bracket r*(1/2) in (3200/10000, 3201/10000)")

    # 2A''. At n = 1 when t*mu <= (1-t)/2, first inequality of (16) holds with exact equality (Mm[0][0] == 0)
    #       while the second inequality holds strictly (sc_gx < 0)!
    _, Mm_n1, _, sc_gx_n1, _, _, _, _ = theorem2_drift_matrices(1, Fraction(1, 2), Fraction(1, 10), Fraction(1, 20))
    check(Mm_n1[0][0] == 0 and sc_gx_n1 < 0, "Thm2 n=1 first ineq equality (Mm[0,0]==0) & second ineq strict (sc_gx<0)")

    # 2B. Verify Corollary 2.1 rate rho = min(t*mu, (1-t)/(2n)) across dense (n, t, mu) grid
    #     AND check exact diagonal 3x3 drift matrix Mm (zero off-diagonals, zero Mm[2][2], zero s_var, zero sc_gz, zero sc_B)
    for n in [1, 2, 3, 5, 10, 50, 200]:
        for t in [Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10), Fraction(99, 100)]:
            for mu in [Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(1)]:
                rho = min(t * mu, (Fraction(1) - t) / Fraction(2 * n))
                Pmat, Mm, s_var, sc_gx, sc_gz, sc_B, c_gz, beta = theorem2_drift_matrices(n, t, mu, rho)
                check(c_gz > 0 and beta > 0, f"Thm2 positive weights n={n} t={t} mu={mu}")
                check(is_strictly_pd(Pmat), f"Thm2 Pmat strictly PD n={n} t={t} mu={mu}")
                # Exact diagonal structure of Mm!
                check(Mm[0][1] == 0 and Mm[1][0] == 0, f"Thm2 Mm[0,1]==0 n={n} t={t} mu={mu}")
                check(Mm[0][2] == 0 and Mm[2][0] == 0, f"Thm2 Mm[0,2]==0 n={n} t={t} mu={mu}")
                check(Mm[1][2] == 0 and Mm[2][1] == 0, f"Thm2 Mm[1,2]==0 n={n} t={t} mu={mu}")
                check(Mm[2][2] == 0, f"Thm2 Mm[2,2]==0 n={n} t={t} mu={mu}")
                check(Mm[0][0] <= 0 and Mm[1][1] < 0, f"Thm2 diagonal entries <=0 n={n} t={t} mu={mu}")
                check(s_var == 0, f"Thm2 s_var==0 n={n} t={t} mu={mu}")
                check(sc_gz == 0 and sc_B == 0, f"Thm2 sc_gz==sc_B==0 n={n} t={t} mu={mu}")
                check(sc_gx <= 0, f"Thm2 sc_gx<=0 n={n} t={t} mu={mu}")

    # 2C. Verify sharper cubic rate r = 3/10 at t = 1/2 for all n in [1, 2, 5, 10, 100]
    for n in [1, 2, 5, 10, 100]:
        t = Fraction(1, 2)
        mu = Fraction(1)
        rho = Fraction(3, 10 * n)
        Pmat, Mm, s_var, sc_gx, sc_gz, sc_B, _, _ = theorem2_drift_matrices(n, t, mu, rho)
        check(is_strictly_pd(Pmat), f"Thm2 sharp t=1/2 r=3/10 Pmat PD n={n}")
        check(Mm[0][0] <= 0 and Mm[1][1] < 0 and Mm[2][2] == 0, f"Thm2 sharp t=1/2 diag n={n}")
        check(Mm[0][1] == 0 and Mm[0][2] == 0 and Mm[1][2] == 0, f"Thm2 sharp t=1/2 off-diag n={n}")
        check(s_var == 0 and sc_gz == 0 and sc_B == 0 and sc_gx <= 0, f"Thm2 sharp t=1/2 scalars n={n}")

    # 2D. Verify optimal step size t* = 1 / (1 + 2*n*mu) -> rho* = mu / (1 + 2*n*mu) = 1 / (kappa + 2n)
    for n in [2, 5, 20, 100]:
        for kappa in [2, 10, 100, 1000]:
            mu = Fraction(1, kappa)
            t_opt = Fraction(1) / (Fraction(1) + Fraction(2 * n, 1) * mu)
            rho_opt = Fraction(1) / (Fraction(kappa, 1) + Fraction(2 * n, 1))
            check(rho_opt == t_opt * mu, f"Thm2 opt match 1 n={n} kappa={kappa}")
            check(rho_opt == (Fraction(1) - t_opt) / Fraction(2 * n), f"Thm2 opt match 2 n={n} kappa={kappa}")
            Pmat, Mm, s_var, sc_gx, sc_gz, sc_B, _, _ = theorem2_drift_matrices(n, t_opt, mu, rho_opt)
            check(is_strictly_pd(Pmat) and Mm[0][0] <= 0 and Mm[1][1] < 0 and sc_gx <= 0,
                  f"Thm2 opt certified n={n} kappa={kappa}")

    # 2E. Concrete exact-rational 3D strongly-convex finite-sum verification (where individual f_i are NOT strongly convex!)
    #     f_1(x) = (1/2) x_0^2 + x_0, f_2(x) = (1/2) x_1^2 - x_0 + x_1, f_3(x) = (1/2) x_2^2 - x_1
    #     Here L = 1, g(x) = (1/6)(x_0^2 + x_1^2 + x_2^2), so mu = 1/3 (while each f_i has rank 1, NOT strongly convex!).
    n = 3
    nf = Fraction(3)
    mu = Fraction(1, 3)
    As = [
        [[Fraction(1), Fraction(0), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(0)]],
        [[Fraction(0), Fraction(0), Fraction(0)],
         [Fraction(0), Fraction(1), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(0)]],
        [[Fraction(0), Fraction(0), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(1)]],
    ]
    bs = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(-1), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(-1), Fraction(0)],
    ]
    x0 = [Fraction(5, 2), Fraction(-7, 3), Fraction(4, 5)]
    phis0 = [
        [Fraction(-2), Fraction(1), Fraction(3)],
        [Fraction(1, 2), Fraction(-4), Fraction(-1)],
        [Fraction(3, 2), Fraction(2, 3), Fraction(-5, 2)],
    ]

    def f_i_sc(i, u):
        return vec_dot(u, mat_vec(As[i], u)) / Fraction(2) + vec_dot(bs[i], u)

    def grad_i_sc(i, u):
        Au = mat_vec(As[i], u)
        return [a + b for a, b in zip(Au, bs[i], strict=True)]

    def D_i_sc(i, u, v):
        gv = grad_i_sc(i, v)
        return f_i_sc(i, u) - f_i_sc(i, v) - vec_dot(gv, [u[c] - v[c] for c in range(3)])

    def g_sc(u):
        return sum((f_i_sc(i, u) for i in range(n)), Fraction(0)) / nf

    for t in [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)]:
        rho = min(t * mu, (Fraction(1) - t) / Fraction(2 * n))
        r = nf * rho
        a = Fraction(n - 1, 1) / (Fraction(1) - r)
        gam = (Fraction(1) - rho) / (Fraction(1) - r)
        theta = (Fraction(1) - rho) / (Fraction(1) - r / Fraction(2))
        beta = (gam * t) * (gam * t) / ((Fraction(1) - r) - theta * t)
        c_gz = (gam * gam * t + beta * theta) / (Fraction(1) - rho) - beta

        def calc_Vrho(xv, xpv, phiv):
            yv = [grad_i_sc(i, phiv[i]) for i in range(n)]
            by = [sum((yv[i][c] for i in range(n)), Fraction(0)) / nf for c in range(3)]
            w = [xv[c] - a * t * by[c] for c in range(3)]
            Psi = sum((D_i_sc(i, xpv, phiv[i]) for i in range(n)), Fraction(0)) / nf
            return (
                vec_dot(w, w) / Fraction(2 * n)
                + c_gz * g_sc(xpv)
                + beta * (Psi + theta * (nf * t / Fraction(2)) * vec_dot(by, by))
            )

        ys0 = [grad_i_sc(i, phis0[i]) for i in range(n)]
        by0 = [sum((ys0[i][c] for i in range(n)), Fraction(0)) / nf for c in range(3)]
        xp0 = [x0[c] + t * by0[c] for c in range(3)]
        V0 = calc_Vrho(x0, xp0, phis0)
        EV1 = Fraction(0)
        for ik in range(n):
            phis1 = [x0 if j == ik else phis0[j] for j in range(n)]
            ys1 = [grad_i_sc(j, phis1[j]) for j in range(n)]
            by1 = [sum((ys1[j][c] for j in range(n)), Fraction(0)) / nf for c in range(3)]
            x1 = [x0[c] - t * by1[c] for c in range(3)]
            EV1 += calc_Vrho(x1, x0, phis1) / nf
        check(EV1 <= (Fraction(1) - rho) * V0, f"Thm2 concrete 3D SC contraction t={t}")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Exact Continuous Degree-4 Bernstein Certificate for n=2 on [1, 9/8]
# ---------------------------------------------------------------------------

def run_section_3_theorem_3():
    # Linearly interpolate t(s) = t_lo + (t_hi - t_lo) s and u(s) = (1 - s) u0 + s u1 on s in [0, 1]
    t_lo, t_hi = require_interval((Fraction(1), Fraction(9, 8)))
    u0 = [
        Fraction(1), Fraction(-11, 16), Fraction(1, 10), Fraction(11, 12),
        Fraction(15, 16), Fraction(-1, 16), Fraction(1, 16),
        Fraction(3, 10), Fraction(1, 16), Fraction(4, 15), Fraction(6, 11), Fraction(9, 10),
    ]
    u1 = [
        Fraction(1), Fraction(-8, 11), Fraction(52, 237), Fraction(601, 494),
        Fraction(423, 460), Fraction(2, 399), Fraction(1, 512),
        Fraction(43, 212), Fraction(37, 361), Fraction(31, 259), Fraction(287, 468), Fraction(266, 267),
    ]
    t_poly = [t_lo, t_hi - t_lo]  # 1 + s/8
    u_polys = [[a, b - a] for a, b in zip(u0, u1, strict=True)]
    p00, p01, p02, p22, q00, q01, q11, c_gz, c_Phi, c_Psi, l1, l6 = u_polys

    # Dependent exact polynomials enforcing kernel and scalar cancellations (eq. 30)
    p11 = poly_sub(poly_scale(-1, p01), q00)
    p00_plus_p01 = poly_add(p00, p01)
    l2 = poly_scale(2, poly_mul(t_poly, p00_plus_p01))
    p12 = poly_sub(
        poly_sub(poly_sub(poly_scale(-1, p02), q01), poly_scale(Fraction(1, 2), c_Phi)),
        poly_mul(t_poly, p00_plus_p01),
    )
    c_F = poly_add(poly_add(c_Phi, c_Psi), poly_scale(2, l6))
    l7 = poly_add(c_gz, c_Psi)

    # Verify all scalar weights & multipliers have strictly positive Bernstein coefficients on [0, 1]
    for name, poly, deg in [
        ("c_gz", c_gz, 1), ("c_F", c_F, 1), ("c_Phi", c_Phi, 1), ("c_Psi", c_Psi, 1),
        ("l1", l1, 1), ("l2", l2, 2), ("l6", l6, 1), ("l7", l7, 1),
    ]:
        b = power_to_bernstein(poly, deg)
        check(all(val > 0 for val in b), f"Thm3 multiplier {name} strictly positive on [0,1]")

    Z = [Fraction(0)]
    ONE = [Fraction(1)]
    HALF = [Fraction(1, 2)]
    MHALF = [Fraction(-1, 2)]
    mt_half = poly_scale(Fraction(-1, 2), t_poly)
    t_half = poly_scale(Fraction(1, 2), t_poly)

    Qm = [
        [p00, p01, p02],
        [p01, p11, p12],
        [p02, p12, p22],
    ]
    Qv = [
        [q00, q01],
        [q01, q11],
    ]
    Qm_tot = [
        [p00, p01, p02],
        [p01, poly_add(p11, q00), poly_add(p12, q01)],
        [p02, poly_add(p12, q01), poly_add(p22, q11)],
    ]
    eff_cF = poly_sub(c_F, c_Phi)
    eff_Pv = [
        [q00, poly_add(q01, poly_scale(Fraction(1, 2), c_Phi))],
        [poly_add(q01, poly_scale(Fraction(1, 2), c_Phi)), q11],
    ]

    # Exact polynomial matrices S0, S1, N1 (n = 2)
    S0 = [
        [ONE, Z, Z, Z],
        [Z, ONE, Z, Z],
        [Z, Z, Z, ONE],
    ]
    S1 = [
        [ONE, Z, mt_half, mt_half],
        [HALF, HALF, Z, Z],
        [Z, Z, HALF, HALF],
    ]
    N1 = [
        [Z, mt_half, t_half],
        [MHALF, Z, Z],
        [Z, HALF, MHALF],
    ]

    # Build 4x4 Mm(s) and 3x3 Mv(s) over Q[s]
    S1Q = poly_mat_mul(poly_mat_transpose(S1), poly_mat_mul(Qm, S1))
    S0Q = poly_mat_mul(poly_mat_transpose(S0), poly_mat_mul(Qm, S0))
    Mm = [[poly_sub(S1Q[i][j], S0Q[i][j]) for j in range(4)] for i in range(4)]
    Mv = poly_mat_mul(poly_mat_transpose(N1), poly_mat_mul(Qm, N1))

    T_xg = [[ONE, Z, Z, Z], [Z, Z, ONE, Z]]
    T_py = [[Z, ONE, Z, Z], [Z, Z, Z, ONE]]
    Pv_xg = poly_mat_mul(poly_mat_transpose(T_xg), poly_mat_mul(eff_Pv, T_xg))
    Pv_py = poly_mat_mul(poly_mat_transpose(T_py), poly_mat_mul(eff_Pv, T_py))
    Mm = [[poly_add(Mm[i][j], poly_scale(Fraction(1, 2), poly_sub(Pv_xg[i][j], Pv_py[i][j]))) for j in range(4)] for i in range(4)]

    V_g = [[Z, Z, Z], [Z, ONE, Z]]
    V_py = [[ONE, Z, Z], [Z, Z, ONE]]
    Pv_vg = poly_mat_mul(poly_mat_transpose(V_g), poly_mat_mul(eff_Pv, V_g))
    Pv_vpy = poly_mat_mul(poly_mat_transpose(V_py), poly_mat_mul(eff_Pv, V_py))
    Mv = [[poly_add(Mv[i][j], poly_scale(Fraction(1, 2), poly_sub(Pv_vg[i][j], Pv_vpy[i][j]))) for j in range(3)] for i in range(3)]

    # c_Psi * (E[Psi'] - Psi) quadratic terms (n = 2):
    q_psi = poly_scale(Fraction(1, 4), c_Psi)
    Mm[0][3] = poly_add(Mm[0][3], q_psi)
    Mm[3][0] = poly_add(Mm[3][0], q_psi)
    Mm[3][3] = poly_add(Mm[3][3], poly_mul(c_Psi, t_poly))
    Mm[1][3] = poly_sub(Mm[1][3], q_psi)
    Mm[3][1] = poly_sub(Mm[3][1], q_psi)
    Mv[0][2] = poly_sub(Mv[0][2], q_psi)
    Mv[2][0] = poly_sub(Mv[2][0], q_psi)

    # Inequalities I1, I2, I6, I7
    half_l12 = poly_scale(Fraction(1, 2), poly_add(l1, l2))
    Mm[2][2] = poly_sub(Mm[2][2], half_l12)
    Mv[1][1] = poly_sub(Mv[1][1], half_l12)
    half_l2 = poly_scale(Fraction(1, 2), l2)
    Mm[0][2] = poly_add(Mm[0][2], half_l2)
    Mm[2][0] = poly_add(Mm[2][0], half_l2)

    half_l6 = poly_scale(Fraction(1, 2), l6)
    Mm[1][2] = poly_sub(Mm[1][2], half_l6)
    Mm[2][1] = poly_sub(Mm[2][1], half_l6)
    Mv[0][1] = poly_sub(Mv[0][1], half_l6)
    Mv[1][0] = poly_sub(Mv[1][0], half_l6)
    Mm[0][2] = poly_add(Mm[0][2], half_l6)
    Mm[2][0] = poly_add(Mm[2][0], half_l6)
    # -(l6/2)*(bar_g - bar_y)^2 and -(l6/2)*(g - y)^2
    Mm[2][2] = poly_sub(Mm[2][2], half_l6)
    Mm[3][3] = poly_sub(Mm[3][3], half_l6)
    Mm[2][3] = poly_add(Mm[2][3], half_l6)
    Mm[3][2] = poly_add(Mm[3][2], half_l6)
    Mv[1][1] = poly_sub(Mv[1][1], half_l6)
    Mv[2][2] = poly_sub(Mv[2][2], half_l6)
    Mv[1][2] = poly_add(Mv[1][2], half_l6)
    Mv[2][1] = poly_add(Mv[2][1], half_l6)

    # I7: -(t*l7/2)*2*<bar_g, bar_y>
    half_tl7 = poly_scale(Fraction(1, 2), poly_mul(t_poly, l7))
    Mm[2][3] = poly_sub(Mm[2][3], half_tl7)
    Mm[3][2] = poly_sub(Mm[3][2], half_tl7)

    # Verify exact scalar identities sc_Fm == 0 and sc_gz == 0 in Q[s]
    sc_Fm = poly_add(poly_sub(poly_scale(Fraction(1, 2), c_Psi), poly_scale(Fraction(1, 2), eff_cF)), l6)
    sc_gz = poly_add(poly_sub(poly_scale(-1, c_gz), c_Psi), l7)
    check(sc_Fm == [Fraction(0)], "Thm3 exact sc_Fm(s) == 0 in Q[s]")
    check(sc_gz == [Fraction(0)], "Thm3 exact sc_gz(s) == 0 in Q[s]")

    # Verify sc_gx(s) has degree 2 and all 3 Bernstein coefficients strictly negative
    sc_gx = poly_sub(
        poly_sub(
            poly_sub(
                poly_add(
                    poly_add(poly_add(c_gz, poly_scale(Fraction(1, 2), c_Psi)), poly_scale(Fraction(1, 2), eff_cF)),
                    l1,
                ),
                l2,
            ),
            l6,
        ),
        l7,
    )
    b_sc_gx = power_to_bernstein(sc_gx, 2)
    check(all(val < 0 for val in b_sc_gx), "Thm3 all 3 Bernstein coeffs of sc_gx(s) strictly negative")
    max_sc_gx = max(b_sc_gx)
    check(max_sc_gx == Fraction(-1, 2574), "Thm3 exact uniform bound sc_gx(s) <= -1/2574 on [0,1]")
    check(Fraction(1) / (-max_sc_gx) == Fraction(2574), "Thm3 exact uniform C(t) <= 2574 on [1, 9/8]")

    # Verify exact kernel identity Mm(s) @ [1, 1, 0, 0]^T == [0, 0, 0, 0]^T in Q[s]^4!
    for i in range(4):
        ker_entry = poly_add(Mm[i][0], Mm[i][1])
        check(ker_entry == [Fraction(0)], f"Thm3 exact kernel Mm[{i},0] + Mm[{i},1] == 0 in Q[s]")

    # Form reduced 3x3 drift matrix -B_perp^T Mm(s) B_perp and -Mv(s)
    B_perp = [
        [ONE, Z, Z],
        [[Fraction(-1)], Z, Z],
        [Z, ONE, Z],
        [Z, Z, ONE],
    ]
    Mm_red = poly_mat_mul(poly_mat_transpose(B_perp), poly_mat_mul(Mm, B_perp))
    neg_Mm_red = [[poly_scale(-1, Mm_red[i][j]) for j in range(3)] for i in range(3)]
    neg_Mv = [[poly_scale(-1, Mv[i][j]) for j in range(3)] for i in range(3)]

    # Exact Bernstein matrix extraction and exact rational LDL^T certification of ALL 15 Bernstein matrices!
    Qm_B = poly_mat_bernstein(Qm_tot, 2)
    Qv_B = poly_mat_bernstein(Qv, 1)
    Mm_B = poly_mat_bernstein(neg_Mm_red, 4)
    Mv_B = poly_mat_bernstein(neg_Mv, 4)

    for k, M in enumerate(Qm_B):
        check(is_strictly_pd(M), f"Thm3 Qm_tot Bernstein[{k}] strictly PD via exact LDL^T")
    for k, M in enumerate(Qv_B):
        check(is_strictly_pd(M), f"Thm3 Qv Bernstein[{k}] strictly PD via exact LDL^T")
    for k, M in enumerate(Mm_B):
        check(is_strictly_pd(M), f"Thm3 -Mm_red Bernstein[{k}] strictly PD via exact LDL^T")
    for k, M in enumerate(Mv_B):
        check(is_strictly_pd(M), f"Thm3 -Mv Bernstein[{k}] strictly PD via exact LDL^T")

    # Concrete dimensional-consistency check for L != 1 (L in {3, 5/2}) on non-interpolation 2D quadratics
    # with nonzero minimizer x* != 0 and nonzero individual gradients at x*:
    # Verify g(x^k) - g(x*) == L * g_tilde(x_tilde^k) and L * (E[W_t^{k+1}] - W_t^k) <= -|c_gx(s)| * (g(x^k) - g(x*)).
    x_star_3 = [Fraction(2, 3), Fraction(-1, 2)]
    A_base_3 = [
        [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1, 2)]],
        [[Fraction(1, 4), Fraction(1, 4)], [Fraction(1, 4), Fraction(3, 4)]],
    ]
    gstar_base_3 = [
        [Fraction(3, 5), Fraction(-2, 7)],
        [Fraction(-3, 5), Fraction(2, 7)],
    ]
    x0_3 = [Fraction(5, 2), Fraction(-7, 4)]
    phis0_3 = [
        [Fraction(-1, 2), Fraction(4, 3)],
        [Fraction(7, 3), Fraction(-3, 5)],
    ]
    for L_val in [Fraction(3, 1), Fraction(5, 2)]:
        As_L = [[[L_val * c for c in row] for row in A] for A in A_base_3]
        gstars_L = [[L_val * c for c in v] for v in gstar_base_3]

        def f_orig(i, u):
            du = [u[j] - x_star_3[j] for j in range(2)]
            return vec_dot(du, mat_vec(As_L[i], du)) / Fraction(2) + vec_dot(gstars_L[i], du)

        def grad_orig(i, u):
            du = [u[j] - x_star_3[j] for j in range(2)]
            Adu = mat_vec(As_L[i], du)
            return [Adu[j] + gstars_L[i][j] for j in range(2)]

        def g_orig(u):
            return (f_orig(0, u) + f_orig(1, u)) / Fraction(2)

        def f_tilde(i, u_tilde):
            u_orig = [x_star_3[j] + u_tilde[j] for j in range(2)]
            return (f_orig(i, u_orig) - f_orig(i, x_star_3) - vec_dot(gstars_L[i], u_tilde)) / L_val

        def grad_tilde(i, u_tilde):
            u_orig = [x_star_3[j] + u_tilde[j] for j in range(2)]
            gi = grad_orig(i, u_orig)
            return [(gi[j] - gstars_L[i][j]) / L_val for j in range(2)]

        def g_tilde(u_tilde):
            return (f_tilde(0, u_tilde) + f_tilde(1, u_tilde)) / Fraction(2)

        for s_val in [Fraction(0), Fraction(1, 2), Fraction(1)]:
            t_val = poly_eval(t_poly, s_val)
            alpha_val = t_val / L_val
            c_gz_v = poly_eval(c_gz, s_val)
            c_F_v = poly_eval(c_F, s_val)
            c_Phi_v = poly_eval(c_Phi, s_val)
            c_Psi_v = poly_eval(c_Psi, s_val)
            Qm_tot_v = [[poly_eval(Qm_tot[r][c], s_val) for c in range(3)] for r in range(3)]
            Qv_v = [[poly_eval(Qv[r][c], s_val) for c in range(2)] for r in range(2)]
            sc_gx_v = poly_eval(sc_gx, s_val)

            def calc_W(x_o, xp_o, phis_o):
                xt = [x_o[j] - x_star_3[j] for j in range(2)]
                xpt = [xp_o[j] - x_star_3[j] for j in range(2)]
                pts = [[phis_o[i][j] - x_star_3[j] for j in range(2)] for i in range(2)]
                yts = [grad_tilde(i, pts[i]) for i in range(2)]
                bp = [(pts[0][j] + pts[1][j]) / Fraction(2) for j in range(2)]
                by = [(yts[0][j] + yts[1][j]) / Fraction(2) for j in range(2)]
                Fm = (f_tilde(0, pts[0]) + f_tilde(1, pts[1])) / Fraction(2)
                Phi = sum((vec_dot(pts[i], yts[i]) - f_tilde(i, pts[i]) for i in range(2)), Fraction(0)) / Fraction(2)
                Psi = sum(
                    (f_tilde(i, xpt) - f_tilde(i, pts[i]) - vec_dot(yts[i], [xpt[j] - pts[i][j] for j in range(2)])
                     for i in range(2)),
                    Fraction(0),
                ) / Fraction(2)
                mean_vecs = [xt, bp, by]
                q_mean = Fraction(0)
                for r in range(3):
                    for c in range(3):
                        q_mean += Qm_tot_v[r][c] * vec_dot(mean_vecs[r], mean_vecs[c])
                q_var = Fraction(0)
                for i in range(2):
                    dp = [pts[i][j] - bp[j] for j in range(2)]
                    dy = [yts[i][j] - by[j] for j in range(2)]
                    vv = [dp, dy]
                    for r in range(2):
                        for c in range(2):
                            q_var += Qv_v[r][c] * vec_dot(vv[r], vv[c]) / Fraction(2)
                return c_gz_v * g_tilde(xpt) + c_F_v * Fm + c_Phi_v * Phi + c_Psi_v * Psi + q_mean + q_var

            ys0_o = [grad_orig(i, phis0_3[i]) for i in range(2)]
            by0_o = [(ys0_o[0][j] + ys0_o[1][j]) / Fraction(2) for j in range(2)]
            xp0_o = [x0_3[j] + alpha_val * by0_o[j] for j in range(2)]
            W0 = calc_W(x0_3, xp0_o, phis0_3)
            EW1 = Fraction(0)
            for ik in range(2):
                phis1_o = [x0_3 if j == ik else phis0_3[j] for j in range(2)]
                ys1_o = [grad_orig(j, phis1_o[j]) for j in range(2)]
                by1_o = [(ys1_o[0][j] + ys1_o[1][j]) / Fraction(2) for j in range(2)]
                x1_o = [x0_3[j] - alpha_val * by1_o[j] for j in range(2)]
                EW1 += calc_W(x1_o, x0_3, phis1_o) / Fraction(2)
            gap_orig = g_orig(x0_3) - g_orig(x_star_3)
            check(gap_orig == L_val * g_tilde([x0_3[j] - x_star_3[j] for j in range(2)]),
                  f"Thm3 original-scale gap == L * g_tilde L={L_val} s={s_val}")
            check(W0 > 0 and L_val * (EW1 - W0) <= sc_gx_v * gap_orig,
                  f"Thm3 dimensional descent L*(E[W']-W) <= -|c_gx|*(g(x)-g(x*)) L={L_val} s={s_val}")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — Tight Quadratic Stability Frontiers
# ---------------------------------------------------------------------------

def run_section_4_theorem_4():
    # 4.0 Exact symbolic bivariate polynomial identities in Q[p, t] (p = 1/n)
    #     certifying eq. (33) and eq. (35) for ALL n >= 1 and ALL t (not merely a finite grid!)
    P = {(1, 0): Fraction(1)}
    T = {(0, 1): Fraction(1)}
    ONE = bpoly_const(Fraction(1))
    ZERO = {}
    C = bpoly_mul(P, T)
    Q = bpoly_sub(ONE, P)

    # Symbolic M_SAG(1/p, t)
    a_bp = bpoly_sub(ONE, C)
    b_bp = bpoly_sub(ZERO, C)
    M_sag_bp = [
        [bpoly_add(bpoly_mul(P, bpoly_mul(a_bp, a_bp)), Q), bpoly_mul(Q, bpoly_mul(bpoly_const(2), b_bp)), bpoly_mul(Q, bpoly_mul(b_bp, b_bp))],
        [bpoly_mul(P, a_bp), Q, bpoly_mul(Q, b_bp)],
        [P, ZERO, Q],
    ]
    ImM_sag_bp = [[bpoly_sub(ONE if i == j else ZERO, M_sag_bp[i][j]) for j in range(3)] for i in range(3)]
    det_sag_bp = bpoly_det(ImM_sag_bp)
    exp_sag_bp = bpoly_mul(
        bpoly_mul(bpoly_mul(P, P), bpoly_mul(P, T)),
        bpoly_sub(bpoly_const(2), bpoly_mul(bpoly_sub(bpoly_const(2), P), T)),
    )
    check(det_sag_bp == exp_sag_bp, "Thm4(a) exact symbolic Q[p,t] identity det(I - M_SAG) == p^3*t*(2 - (2-p)*t)")

    # Symbolic M_ident(1/p, t)
    A_bp = bpoly_sub(ONE, C)
    B_bp = bpoly_sub(ZERO, T)
    C_bp = C
    D_bp = P
    E_bp = ONE
    F_bp = bpoly_sub(ZERO, P)
    BpC_bp = bpoly_add(B_bp, C_bp)
    EpF_bp = bpoly_add(E_bp, F_bp)
    M_ident_bp = [
        [bpoly_mul(A_bp, A_bp), bpoly_mul(bpoly_const(2), bpoly_mul(A_bp, BpC_bp)), bpoly_add(bpoly_mul(B_bp, B_bp), bpoly_mul(bpoly_const(2), bpoly_mul(B_bp, C_bp))), bpoly_mul(C_bp, C_bp)],
        [bpoly_mul(A_bp, D_bp), bpoly_add(bpoly_mul(A_bp, EpF_bp), bpoly_mul(BpC_bp, D_bp)), bpoly_add(bpoly_mul(B_bp, EpF_bp), bpoly_mul(C_bp, E_bp)), bpoly_mul(C_bp, F_bp)],
        [bpoly_mul(D_bp, D_bp), bpoly_mul(bpoly_const(2), bpoly_mul(D_bp, EpF_bp)), bpoly_add(bpoly_mul(E_bp, E_bp), bpoly_mul(bpoly_const(2), bpoly_mul(E_bp, F_bp))), bpoly_mul(F_bp, F_bp)],
        [P, ZERO, ZERO, Q],
    ]
    ImM_ident_bp = [[bpoly_sub(ONE if i == j else ZERO, M_ident_bp[i][j]) for j in range(4)] for i in range(4)]
    det_ident_bp = bpoly_det(ImM_ident_bp)
    exp_ident_bp = bpoly_mul(
        bpoly_const(2),
        bpoly_mul(bpoly_mul(bpoly_mul(P, P), bpoly_mul(P, T)), bpoly_sub(bpoly_const(2), T)),
    )
    check(det_ident_bp == exp_ident_bp, "Thm4(b) exact symbolic Q[p,t] identity det(I - M_ident) == 2*p^3*t*(2 - t)")

    # 4A. Exact determinant det(I - M_SAG(n, t)) == t*(2n - (2n-1)*t) / n^4
    #     and exact 1-line quadratic Lyapunov (M_SAG^T - I) p_q == [t*((2n-1)t - 2n)/n^2, 0, 0]
    for n in [1, 2, 3, 4, 5, 7, 10, 25, 100]:
        nf = Fraction(n, 1)
        t_crit = Fraction(2 * n, 2 * n - 1)
        for t in [Fraction(1, 3), Fraction(1), t_crit, Fraction(3, 2), Fraction(2), Fraction(5, 2)]:
            M = sag_single_active_matrix(n, t)
            ImM = [[(Fraction(1) if i == j else Fraction(0)) - M[i][j] for j in range(3)] for i in range(3)]
            d = exact_det(ImM)
            expected_det = t * (Fraction(2 * n, 1) - Fraction(2 * n - 1, 1) * t) / (nf ** 4)
            check(d == expected_det, f"Thm4(a) det(I - M_SAG) n={n} t={t}")

            # Exact Lyapunov identity (34)
            p_q = [
                Fraction(1),
                -Fraction(2 * (n - 1), n) * t,
                Fraction((n - 1) * (2 * n - 1), n * n) * t * t,
            ]
            MTp = mat_vec(mat_transpose(M), p_q)
            diff = [MTp[j] - p_q[j] for j in range(3)]
            exp_d0 = t * (Fraction(2 * n - 1, 1) * t - Fraction(2 * n, 1)) / (nf * nf)
            check(diff == [exp_d0, Fraction(0), Fraction(0)], f"Thm4(a) exact Lyapunov (34) n={n} t={t}")
            if n >= 2:
                V_mat = [[p_q[0], p_q[1] / Fraction(2)], [p_q[1] / Fraction(2), p_q[2]]]
                check(is_strictly_pd(V_mat), f"Thm4(a) V_q strictly PD n={n} t={t}")

        # Exact positive PSD invariant eigenvector at t = 2n/(2n-1)
        M_crit = sag_single_active_matrix(n, t_crit)
        v_star = [Fraction(1), Fraction(-1, 2 * n - 1), Fraction(1)]
        check(mat_vec(M_crit, v_star) == v_star, f"Thm4(a) invariant eigenvector n={n}")
        if n >= 2:
            X_star = [[v_star[0], v_star[1]], [v_star[1], v_star[2]]]
            check(is_strictly_pd(X_star), f"Thm4(a) invariant X* strictly PD n={n}")

            # Verify boundary 2-step strict PD covariance domination (X^2 > 0 and E[(x^1)^2] > 0)
            # across all three initial-state regimes: cold (1,0), zero-x (0,1), full-grad (1,1), generic (3,-2)
            for lbl, x0_b, z0_b in [
                ("cold", Fraction(1), Fraction(0)),
                ("zero_x", Fraction(0), Fraction(1)),
                ("full_grad", Fraction(1), Fraction(1)),
                ("generic", Fraction(3), Fraction(-2)),
            ]:
                m0_b = [x0_b * x0_b, x0_b * z0_b, z0_b * z0_b]
                m1_b = mat_vec(M_crit, m0_b)
                m2_b = mat_vec(M_crit, m1_b)
                X2_b = [[m2_b[0], m2_b[1]], [m2_b[1], m2_b[2]]]
                check(m1_b[0] > 0 and is_strictly_pd(X2_b),
                      f"Thm4(a) boundary X^2 strictly PD & E[(x^1)^2]>0 n={n} init={lbl}")

        # Verify 1-step strict PD from cold start (1, 0) and 2/3-step strict PD from full-grad start (1, 1)
        if n >= 2:
            for t_div in [t_crit + Fraction(1, 10), Fraction(n, 1), Fraction(2 * n, 1)]:
                M_div = sag_single_active_matrix(n, t_div)
                # Cold start m0 = [1, 0, 0] -> m1 has det > 0
                m1_cold = mat_vec(M_div, [Fraction(1), Fraction(0), Fraction(0)])
                det_cold = m1_cold[0] * m1_cold[2] - m1_cold[1] * m1_cold[1]
                check(det_cold == Fraction(n - 1, n * n) and det_cold > 0,
                      f"Thm4(a) cold start 1-step PD n={n} t={t_div}")
                # Full-grad start m0 = [1, 1, 1] -> m2 (t != n) or m3 (t == n) strictly PD
                m_fg = [Fraction(1), Fraction(1), Fraction(1)]
                m_fg = mat_vec(M_div, m_fg)
                m_fg = mat_vec(M_div, m_fg)
                if t_div == Fraction(n, 1):
                    m_fg = mat_vec(M_div, m_fg)
                det_fg = m_fg[0] * m_fg[2] - m_fg[1] * m_fg[1]
                check(m_fg[0] > 0 and det_fg > 0, f"Thm4(a) full-grad finite-step PD n={n} t={t_div}")

    # 4B. Exact identical-quadratic determinant det(I - M_ident(n, t)) == 2*t*(2 - t) / n^3
    for n in [1, 2, 3, 4, 5, 10, 25]:
        nf = Fraction(n, 1)
        for t in [Fraction(1, 2), Fraction(1), Fraction(2), Fraction(5, 2), Fraction(3)]:
            Mi = sag_identical_matrix(n, t)
            ImMi = [[(Fraction(1) if i == j else Fraction(0)) - Mi[i][j] for j in range(4)] for i in range(4)]
            d = exact_det(ImMi)
            expected = Fraction(2) * t * (Fraction(2) - t) / (nf ** 3)
            check(d == expected, f"Thm4(b) det(I - M_ident) n={n} t={t}")

    # 4C. Exact n = 1 spectral structure of M_ident(1, t):
    #     - extraneous eigenvalue -1 on unphysical mode u_2 - u_3 (left eig [0,0,1,-1], right eig [t^2, -t(2-t), 2-2t, -t^2])
    #     - exact invariance and reduction to deterministic GD on physical subspace {u_2 == u_3}
    for t in [Fraction(1, 3), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(5, 2)]:
        Mi1 = sag_identical_matrix(1, t)
        left_mode = [Fraction(0), Fraction(0), Fraction(1), Fraction(-1)]
        left_img = mat_vec(mat_transpose(Mi1), left_mode)
        check(left_img == [-c for c in left_mode], f"Thm4(b) n=1 unphysical left eigenvector lambda=-1 t={t}")
        right_eig = [t * t, -t * (Fraction(2) - t), Fraction(2) - Fraction(2) * t, -t * t]
        right_img = mat_vec(Mi1, right_eig)
        check(right_img == [-c for c in right_eig], f"Thm4(b) n=1 unphysical right eigenvector lambda=-1 t={t}")
        # Physical state (u0, u1, u2, u2) reduces verbatim to ((1-t)^2 u0, (1-t) u0, u0, u0)
        u_phys = [Fraction(7, 3), Fraction(-5, 4), Fraction(11, 6), Fraction(11, 6)]
        u_next = mat_vec(Mi1, u_phys)
        om_t = Fraction(1) - t
        check(u_next == [om_t * om_t * u_phys[0], om_t * u_phys[0], u_phys[0], u_phys[0]],
              f"Thm4(b) n=1 physical subspace {{u_2=u_3}} exact GD reduction t={t}")


# ---------------------------------------------------------------------------
# Section 5: Theorem 5 — Golden-Ratio Separation vs. SAGA & L^2-vs-L^1 Phase Transition
# ---------------------------------------------------------------------------

def run_section_5_theorem_5():
    # 5.0 Exact symbolic bivariate polynomial identities in Q[p, t] (p = 1/n)
    #     for det(I - M_SAGA) (eq. 36) and the SAGA 2-step full-gradient determinant c*(1 + t - 2c)!
    P = {(1, 0): Fraction(1)}
    T = {(0, 1): Fraction(1)}
    ONE = bpoly_const(Fraction(1))
    ZERO = {}
    C = bpoly_mul(P, T)
    Q = bpoly_sub(ONE, P)

    a1_bp = bpoly_sub(ONE, T)
    b1_bp = bpoly_mul(T, Q)
    b2_bp = bpoly_sub(ZERO, C)
    M_saga_bp = [
        [
            bpoly_add(bpoly_mul(P, bpoly_mul(a1_bp, a1_bp)), Q),
            bpoly_add(bpoly_mul(P, bpoly_mul(bpoly_const(2), bpoly_mul(a1_bp, b1_bp))), bpoly_mul(Q, bpoly_mul(bpoly_const(2), b2_bp))),
            bpoly_add(bpoly_mul(P, bpoly_mul(b1_bp, b1_bp)), bpoly_mul(Q, bpoly_mul(b2_bp, b2_bp))),
        ],
        [bpoly_mul(P, a1_bp), bpoly_add(bpoly_mul(P, b1_bp), Q), bpoly_mul(Q, b2_bp)],
        [P, ZERO, Q],
    ]
    ImM_saga_bp = [[bpoly_sub(ONE if i == j else ZERO, M_saga_bp[i][j]) for j in range(3)] for i in range(3)]
    det_saga_bp = bpoly_det(ImM_saga_bp)
    two_m_p = bpoly_sub(bpoly_const(2), P)
    Qn_bp = bpoly_sub(bpoly_sub(bpoly_const(2), bpoly_mul(two_m_p, T)), bpoly_mul(bpoly_mul(Q, two_m_p), bpoly_mul(T, T)))
    exp_saga_bp = bpoly_mul(bpoly_mul(bpoly_mul(P, P), bpoly_mul(P, T)), Qn_bp)
    check(det_saga_bp == exp_saga_bp, "Thm5(a) exact symbolic Q[p,t] identity det(I - M_SAGA) (36)")

    # Symbolic 2-step SAGA full-gradient support-vector determinant: det[v1, v2] == c*(1 + t - 2*c)
    v10_bp = bpoly_add(bpoly_sub(ONE, bpoly_mul(bpoly_const(2), C)), bpoly_mul(T, C))
    v11_bp = bpoly_sub(ONE, C)
    v20_bp = bpoly_sub(ONE, bpoly_mul(bpoly_const(2), C))
    v21_bp = ONE
    det_v1v2_bp = bpoly_sub(bpoly_mul(v10_bp, v21_bp), bpoly_mul(v20_bp, v11_bp))
    exp_v1v2_bp = bpoly_mul(C, bpoly_sub(bpoly_add(ONE, T), bpoly_mul(bpoly_const(2), C)))
    check(det_v1v2_bp == exp_v1v2_bp, "Thm5(a) exact symbolic Q[p,t] SAGA 2-step full-grad det == c*(1 + t - 2*c)")

    # Symbolic Q[p, t] Lyapunov drift for V(x, z) = x^2 + t*z^2 on SAGA:
    # (M_SAGA^T - I) [1, 0, t]^T == [-p*t*(1 - t), -2*p*q*t^2, -p*t*(1 - q*t)]^T
    p_V_bp = [ONE, ZERO, T]
    drift_V_bp = [
        bpoly_sub(
            bpoly_add(bpoly_add(bpoly_mul(M_saga_bp[0][j], p_V_bp[0]), bpoly_mul(M_saga_bp[1][j], p_V_bp[1])),
                      bpoly_mul(M_saga_bp[2][j], p_V_bp[2])),
            p_V_bp[j],
        )
        for j in range(3)
    ]
    exp_drift_V_bp = [
        bpoly_sub(ZERO, bpoly_mul(C, bpoly_sub(ONE, T))),
        bpoly_sub(ZERO, bpoly_mul(bpoly_const(2), bpoly_mul(C, bpoly_mul(Q, T)))),
        bpoly_sub(ZERO, bpoly_mul(C, bpoly_sub(ONE, bpoly_mul(Q, T)))),
    ]
    check(drift_V_bp == exp_drift_V_bp, "Thm5(a) exact symbolic Q[p,t] SAGA Lyapunov drift of V(x,z) = x^2 + t*z^2")

    # Symbolic Q[p, t] stationary-eigenvector identity:
    # (I - M_SAGA) [1 - q*t, 1 - (1+q)*t, 1 - q*t]^T == [p*t*Qn_bp, 0, 0]^T
    v_stat_bp = [
        bpoly_sub(ONE, bpoly_mul(Q, T)),
        bpoly_sub(ONE, bpoly_mul(two_m_p, T)),
        bpoly_sub(ONE, bpoly_mul(Q, T)),
    ]
    stat_res_bp = [
        bpoly_add(
            bpoly_add(bpoly_mul(ImM_saga_bp[i][0], v_stat_bp[0]), bpoly_mul(ImM_saga_bp[i][1], v_stat_bp[1])),
            bpoly_mul(ImM_saga_bp[i][2], v_stat_bp[2]),
        )
        for i in range(3)
    ]
    check(stat_res_bp == [bpoly_mul(C, Qn_bp), ZERO, ZERO],
          "Thm5(a) exact symbolic Q[p,t] SAGA stationary-eigenvector residual == [p*t*Q_n/n^2, 0, 0]")

    # Symbolic Q[p, t] boundary 2-step Case 3 (u = (-q*t, 1) -> u' = A_2 u = (-t, 1)) determinant:
    # det[A_1^{SAGA} u', A_2 u'] == -p*t*(1 + t), and 1-step x-coord matrix det == -t*(1 - p*t)
    qt_bp = bpoly_mul(Q, T)
    u3_a1_0 = bpoly_add(bpoly_mul(a1_bp, bpoly_sub(ZERO, T)), qt_bp)
    u3_a1_1 = bpoly_sub(ZERO, T)
    u3_a2_0 = bpoly_sub(bpoly_sub(ZERO, T), C)
    u3_a2_1 = ONE
    det_case3_bp = bpoly_sub(bpoly_mul(u3_a1_0, u3_a2_1), bpoly_mul(u3_a2_0, u3_a1_1))
    exp_case3_bp = bpoly_sub(ZERO, bpoly_mul(C, bpoly_add(ONE, T)))
    check(det_case3_bp == exp_case3_bp, "Thm5(a) exact symbolic Q[p,t] boundary Case 3 det == -p*t*(1 + t)")
    det_x1_bp = bpoly_sub(bpoly_mul(a1_bp, bpoly_sub(ZERO, C)), bpoly_mul(ONE, qt_bp))
    exp_x1_bp = bpoly_sub(ZERO, bpoly_mul(T, bpoly_sub(ONE, C)))
    check(det_x1_bp == exp_x1_bp, "Thm5(a) exact symbolic Q[p,t] 1-step x-coord det == -t*(1 - p*t)")

    # 5A. Exact SAGA determinant (36), subcritical Lyapunov contraction on (0, 1/2), exact sign of det(I - M_SAGA),
    #     strictly PD stationary covariance bound t*_SAGA(n) < 2n/(3n-2), and strict separation t*_SAGA(n) < 1 for all n >= 2
    for n in [2, 3, 4, 5, 7, 10, 25, 100]:
        nf = Fraction(n, 1)
        pf = Fraction(1, n)
        qf = Fraction(n - 1, n)

        # Verify small-step Lyapunov contraction for V(x, z) = x^2 + t*z^2 on 0 < t < 1/2
        for t_sub in [Fraction(1, 10), Fraction(1, 4), Fraction(1, 3), Fraction(49, 100)]:
            Ms_sub = saga_single_active_matrix(n, t_sub)
            p_V = [Fraction(1), Fraction(0), t_sub]
            MTpV = mat_vec(mat_transpose(Ms_sub), p_V)
            dV = [MTpV[j] - p_V[j] for j in range(3)]
            H_V = [
                [Fraction(1) - t_sub, qf * t_sub],
                [qf * t_sub, Fraction(1) - qf * t_sub],
            ]
            check(dV == [-pf * t_sub * H_V[0][0], -Fraction(2) * pf * t_sub * H_V[0][1], -pf * t_sub * H_V[1][1]],
                  f"Thm5(a) Lyapunov V(x,z)=x^2+t*z^2 exact drift n={n} t={t_sub}")
            check(is_strictly_pd(H_V), f"Thm5(a) Lyapunov drift matrix H_V strictly PD n={n} t={t_sub}")
            c_diag_x = Fraction(1) - (Fraction(2) - pf) * t_sub
            c_diag_z = Fraction(1) - Fraction(2) * qf * t_sub
            check(c_diag_x > 0 and c_diag_z > 0, f"Thm5(a) explicit diagonal contraction margins > 0 n={n} t={t_sub}")
            rem_H = [[H_V[0][0] - c_diag_x, H_V[0][1]], [H_V[1][0], H_V[1][1] - c_diag_z]]
            check(rem_H == [[qf * t_sub, qf * t_sub], [qf * t_sub, qf * t_sub]],
                  f"Thm5(a) H_V - diag(c_x, c_z) == q*t*[[1,1],[1,1]] >= 0 n={n} t={t_sub}")

        # Verify exact signs of Q_n(1/2) > 0, Q_n(2n/(3n-2)) < 0, and Q_n(1) < 0
        Q_half = Fraction(2 * n * n, 1) - Fraction(n * (2 * n - 1), 2) - Fraction((n - 1) * (2 * n - 1), 4)
        check(Q_half == Fraction(2 * n * n + 5 * n - 1, 4) and Q_half > 0,
              f"Thm5(a) Q_n(1/2) > 0 certifying t*_SAGA({n}) > 1/2")
        t_pd_ub = Fraction(2 * n, 3 * n - 2)
        Q_pd_ub = (
            Fraction(2 * n * n, 1)
            - Fraction(n * (2 * n - 1), 1) * t_pd_ub
            - Fraction((n - 1) * (2 * n - 1), 1) * t_pd_ub * t_pd_ub
        )
        check(Q_pd_ub == -Fraction(2 * n * n * n * (n - 1), (3 * n - 2) * (3 * n - 2)) and Q_pd_ub < 0,
              f"Thm5(a) Q_n(2n/(3n-2)) < 0 certifying |v_1*| < 1 and X*_SAGA({n}) > 0")

        for t in [Fraction(1, 10), Fraction(1, 2), Fraction(61, 100), Fraction(1), Fraction(3, 2), Fraction(n, 1)]:
            Ms = saga_single_active_matrix(n, t)
            ImMs = [[(Fraction(1) if i == j else Fraction(0)) - Ms[i][j] for j in range(3)] for i in range(3)]
            d = exact_det(ImMs)
            Q_n = Fraction(2 * n * n, 1) - Fraction(n * (2 * n - 1), 1) * t - Fraction((n - 1) * (2 * n - 1), 1) * t * t
            expected = t * Q_n / (nf ** 5)
            check(d == expected, f"Thm5(a) det(I - M_SAGA) n={n} t={t}")
            if t <= Fraction(61, 100):
                check(d > 0, f"Thm5(a) subcritical det(I - M_SAGA) > 0 n={n} t={t}")
            else:
                check(d < 0, f"Thm5(a) supercritical det(I - M_SAGA) < 0 n={n} t={t}")

            # Verify exact 2-step full-gradient vector determinant c*(1 + t - 2*c) > 0 for every n >= 2, t > 0
            c_val = t / nf
            v1 = [Fraction(1) - Fraction(2) * c_val + t * c_val, Fraction(1) - c_val]
            v2 = [Fraction(1) - Fraction(2) * c_val, Fraction(1)]
            det_v1v2 = v1[0] * v2[1] - v2[0] * v1[1]
            exp_v1v2 = c_val * (Fraction(1) + t - Fraction(2) * c_val)
            check(det_v1v2 == exp_v1v2 and det_v1v2 > 0, f"Thm5(a) SAGA 2-step det[v1,v2] == c(1+t-2c) > 0 n={n} t={t}")
            if t == nf:
                check(det_v1v2 == Fraction(n - 1, 1), f"Thm5(a) SAGA 2-step det at t=n equals n-1 (n={n})")

        # At t = 1: Q_n(1) == -(2n^2 - 4n + 1) < 0, certifying t*_SAGA(n) < 1 strictly!
        Q_at_1 = Fraction(2 * n * n - n * (2 * n - 1) - (n - 1) * (2 * n - 1), 1)
        check(Q_at_1 == -Fraction(2 * n * n - 4 * n + 1, 1) and Q_at_1 < 0,
              f"Thm5(a) Q_n(1) < 0 certifying t*_SAGA({n}) < 1")

        # Verify 1-step cold-start PD and 2-step full-grad PD for SAGA at t = 1 and t = n
        for t_div in [Fraction(1), Fraction(n, 1)]:
            Ms = saga_single_active_matrix(n, t_div)
            m1_cold = mat_vec(Ms, [Fraction(1), Fraction(0), Fraction(0)])
            det_cold = m1_cold[0] * m1_cold[2] - m1_cold[1] * m1_cold[1]
            check(det_cold == Fraction(n - 1, n * n) and det_cold > 0,
                  f"Thm5(a) SAGA cold 1-step PD n={n} t={t_div}")
            m2_fg = mat_vec(Ms, mat_vec(Ms, [Fraction(1), Fraction(1), Fraction(1)]))
            det_fg = m2_fg[0] * m2_fg[2] - m2_fg[1] * m2_fg[1]
            check(m2_fg[0] > 0 and det_fg > 0, f"Thm5(a) SAGA full-grad 2-step PD n={n} t={t_div}")

    # Verify golden-ratio bracketing of t*_SAGA(n) as n -> inf:
    # At n = 10000, check Q_10000(618/1000) > 0 and Q_10000(619/1000) < 0
    for t_lo, t_hi, n_big in [(Fraction(618, 1000), Fraction(619, 1000), 10000)]:
        for tv, want_pos in [(t_lo, True), (t_hi, False)]:
            Qn = Fraction(2 * n_big * n_big, 1) - Fraction(n_big * (2 * n_big - 1), 1) * tv - Fraction((n_big - 1) * (2 * n_big - 1), 1) * tv * tv
            check((Qn > 0) == want_pos, f"Thm5(a) golden ratio bracket n={n_big} t={tv}")

    # 5B. Exact L^2-vs-L^1 renewal phase transition!
    # First verify exact post-refresh renewal indexing starting at tau_1 = sigma_1 + 1
    # across cold start (1,0), full-grad start (1,1), and arbitrary start (3/2, -1/3)
    sample_draws = [2, 2, 1, 2, 2, 2, 1, 1, 2, 1, 2, 2, 2, 2, 1]
    for n in [2, 4, 7]:
        for t in [Fraction(7, 5), Fraction(2, 1)]:
            c_step = t / Fraction(n, 1)
            for init_lbl, x0_r, z0_r in [
                ("cold", Fraction(1), Fraction(0)),
                ("full_grad", Fraction(1), Fraction(1)),
                ("generic", Fraction(3, 2), Fraction(-1, 3)),
            ]:
                x_cur, z_cur = x0_r, z0_r
                taus = []
                states = [(x_cur, z_cur)]
                for k_idx, ik in enumerate(sample_draws):
                    if ik == 1:
                        z_cur = x_cur
                        x_cur = x_cur - c_step * z_cur
                        taus.append(k_idx + 1)
                    else:
                        x_cur = x_cur - c_step * z_cur
                    states.append((x_cur, z_cur))
                for r_idx in range(len(taus) - 1):
                    tau_r = taus[r_idx]
                    tau_next = taus[r_idx + 1]
                    T_r = tau_next - tau_r
                    x_r, z_r = states[tau_r]
                    check(x_r == (Fraction(1) - c_step) * z_r,
                          f"Thm5(b) post-refresh x^{{tau_r}} == (1-t/n)z^{{tau_r}} n={n} t={t} {init_lbl} r={r_idx}")
                    for j_idx in range(T_r):
                        xj, zj = states[tau_r + j_idx]
                        check(zj == z_r and xj == (Fraction(1) - Fraction(j_idx + 1, 1) * c_step) * z_r,
                              f"Thm5(b) intermediate iterate n={n} t={t} {init_lbl} r={r_idx} j={j_idx}")
                    x_next, z_next = states[tau_next]
                    check(z_next == (Fraction(1) - Fraction(T_r, 1) * c_step) * z_r,
                          f"Thm5(b) renewal multiplier z^{{tau_{{r+1}}}} == R_r z^{{tau_r}} n={n} t={t} {init_lbl} r={r_idx}")
                    check(x_next == (Fraction(1) - c_step) * z_next,
                          f"Thm5(b) next post-refresh relation n={n} t={t} {init_lbl} r={r_idx}")

    # Verify the exact finite geometric-series identities used to derive (39)
    for n in [2, 3, 5, 10]:
        q = Fraction(n - 1, n)
        for m in [0, 1, 2, 5, 12]:
            s0 = sum((Fraction(1, n) * (q ** (k - 1)) for k in range(1, m + 1)), Fraction(0))
            s1 = sum((Fraction(k, n * n) * (q ** (k - 1)) for k in range(1, m + 1)), Fraction(0))
            check(s0 == Fraction(1) - (q ** m), f"Thm5(b) geom sum0 n={n} m={m}")
            check(s1 == Fraction(1) - (q ** m) - Fraction(m, n) * (q ** m), f"Thm5(b) geom sum1 n={n} m={m}")

    # Verify witness points for n = 2 (t = 3/2), n = 3 (t = 13/10), and ALL 4 <= n <= 49 at t = 7/5!
    er2_2, el1_2 = sag_renewal_moments(2, Fraction(3, 2))
    check(er2_2 == Fraction(11, 8) and er2_2 > 1 and el1_2 == Fraction(3, 4) and el1_2 < 1,
          "Thm5(b) n=2 t=3/2 exact L^2>1 & L^1<1")
    er2_3, el1_3 = sag_renewal_moments(3, Fraction(13, 10))
    check(er2_3 > 1 and el1_3 < 1, "Thm5(b) n=3 t=13/10 exact L^2>1 & L^1<1")
    for n in range(4, 50):
        er2_n, el1_n = sag_renewal_moments(n, Fraction(7, 5))
        check(er2_n > 1 and el1_n < 1, f"Thm5(b) n={n} t=7/5 exact L^2>1 & L^1<1")

    # Verify zero-multiplier cases explicitly:
    # (i) n = 7, t = 7/5 has T = 5 => R = 1 - 5*(7/5)/7 == 0 (finite-time absorption a.s., while L^1 < 1 & L^2 > 1)
    r_zero_7 = Fraction(1) - Fraction(5, 1) * Fraction(7, 5) / Fraction(7, 1)
    p_zero_7 = Fraction(1, 7) * (Fraction(6, 7) ** 4)
    check(r_zero_7 == 0 and p_zero_7 > 0, "Thm5(b) zero-multiplier witness n=7 t=7/5 at T=5")
    # (ii) n = 4, t = 2 has E[|R|] == 5/4 > 1, yet T = 2 gives R == 0 with P(R=0) == 3/16 > 0 (finite-time absorption a.s.)!
    er2_4_2, el1_4_2 = sag_renewal_moments(4, Fraction(2, 1))
    r_zero_4 = Fraction(1) - Fraction(2, 1) * Fraction(2, 1) / Fraction(4, 1)
    p_zero_4 = Fraction(1, 4) * Fraction(3, 4)
    check(el1_4_2 == Fraction(5, 4) and el1_4_2 > 1 and er2_4_2 > 1 and r_zero_4 == 0 and p_zero_4 == Fraction(3, 16),
          "Thm5(b) n=4 t=2 E[|R|]=5/4>1 yet P(R=0)=3/16>0 finite-time absorption")

    # Verify exact rational Taylor tail certificate for ALL n >= 50 at t = 7/5:
    # For n >= 50, m/n > 5/7 - 1/50 = 243/350, and e^{243/350} > sum_{k=0}^4 x^k / k! > 2,
    # hence (1 - 1/n)^m < e^{-m/n} < e^{-243/350} < 1/2 => E[|R_1|] <= 1 - t*(1 - 2 q^m) < 1!
    x_tail = Fraction(5, 7) - Fraction(1, 50)
    check(x_tail == Fraction(243, 350), "Thm5(b) tail exponent 243/350")
    e_lb = (
        Fraction(1)
        + x_tail
        + (x_tail ** 2) / Fraction(2)
        + (x_tail ** 3) / Fraction(6)
        + (x_tail ** 4) / Fraction(24)
    )
    check(e_lb > Fraction(2), "Thm5(b) exact Taylor lower bound e^{243/350} > 2 for all n >= 50")


def main():
    run_section_0_negative_controls()
    run_section_1_theorem_1()
    run_section_2_theorem_2()
    run_section_3_theorem_3()
    run_section_4_theorem_4()
    run_section_5_theorem_5()
    print(f"ALL {_PASS}/{_PASS + _FAIL} EXACT CHECKS PASSED (0 failures).")


if __name__ == "__main__":
    main()
