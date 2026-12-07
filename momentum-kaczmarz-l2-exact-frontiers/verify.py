"""Pure-stdlib exact rational verifier for Loizou & Richtarik (2020) L2 exact frontiers.

Verifies Theorems 1-4 of proof.md using only exact rational arithmetic
(fractions.Fraction, math.comb, sys). Zero floats, zero complex numbers,
zero int/int true divisions, zero assert statements, -I -O safe.
"""

from fractions import Fraction
from math import comb
import sys


# ==============================================================================
# Check harness & fail-closed validation helpers
# ==============================================================================

_CHECKS_PASSED = 0
_CHECKS_FAILED = 0


def check(cond, label):
    """Record a single boolean verification check (never relies on assert)."""
    global _CHECKS_PASSED, _CHECKS_FAILED
    if not isinstance(cond, bool):
        raise TypeError(f"check condition must be bool, got {type(cond).__name__}: {label}")
    if cond:
        _CHECKS_PASSED += 1
    else:
        _CHECKS_FAILED += 1
        print(f"FAIL: {label}", file=sys.stderr)


def expect_error(fn, label):
    """Verify that fn() raises ValueError or TypeError (fail-closed negative control)."""
    raised = False
    try:
        fn()
    except (ValueError, TypeError):
        raised = True
    check(raised, f"NC[{label}]")


def _as_exact(x, name):
    """Validate that x is an exact int or Fraction (rejecting bool, float, str, etc.)."""
    if isinstance(x, bool) or not isinstance(x, (int, Fraction)):
        raise TypeError(f"{name} must be int or Fraction, got {type(x).__name__}")
    return Fraction(x)


def _validate_int_ge(n, lo, name):
    """Validate that n is an exact int (not bool) with n >= lo."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"{name} must be int, got {type(n).__name__}")
    if n < lo:
        raise ValueError(f"{name} must be >= {lo}, got {n}")
    return n


def _validate_interval(iv, name):
    """Validate an exact closed rational interval (lo, hi) with lo <= hi."""
    if not isinstance(iv, tuple) or len(iv) != 2:
        raise TypeError(f"{name} must be a 2-tuple of exact scalars")
    lo = _as_exact(iv[0], f"{name}[0]")
    hi = _as_exact(iv[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} is inverted: {lo} > {hi}")
    return (lo, hi)


def _validate_matrix(M, name, square=True, symmetric=False):
    """Validate a non-empty rectangular (optionally square/symmetric) exact matrix."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise TypeError(f"{name} must be a non-empty list/tuple of rows")
    nrows = len(M)
    first = M[0]
    if not isinstance(first, (list, tuple)) or len(first) == 0:
        raise TypeError(f"{name} rows must be non-empty lists/tuples")
    ncols = len(first)
    if square and nrows != ncols:
        raise ValueError(f"{name} must be square, got {nrows}x{ncols}")
    out = []
    for i, row in enumerate(M):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise ValueError(f"{name} row {i} is ragged")
        out.append([_as_exact(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)])
    if symmetric:
        for i in range(nrows):
            for j in range(i + 1, ncols):
                if out[i][j] != out[j][i]:
                    raise ValueError(f"{name} is not symmetric at ({i},{j})")
    return out


# ==============================================================================
# Exact rational linear algebra & LDL^T / determinant helpers
# ==============================================================================

def mat_mul(A, B):
    """Exact rational matrix multiplication with fail-closed validation."""
    A = _validate_matrix(A, "A", square=False)
    B = _validate_matrix(B, "B", square=False)
    m, k1 = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    if k1 != k2:
        raise ValueError(f"Dimension mismatch: {m}x{k1} vs {k2}x{n}")
    return [
        [sum(A[i][p] * B[p][j] for p in range(k1)) for j in range(n)]
        for i in range(m)
    ]


def mat_transpose(A):
    """Exact rational matrix transpose."""
    A = _validate_matrix(A, "A", square=False)
    m, n = len(A), len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_add(A, B):
    """Exact rational matrix addition."""
    A = _validate_matrix(A, "A", square=False)
    B = _validate_matrix(B, "B", square=False)
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError("Matrix shape mismatch in mat_add")
    return [
        [a + b for a, b in zip(ra, rb, strict=True)]
        for ra, rb in zip(A, B, strict=True)
    ]


def mat_scale(c, A):
    """Exact rational scalar-matrix multiplication."""
    c = _as_exact(c, "c")
    A = _validate_matrix(A, "A", square=False)
    return [[c * v for v in row] for row in A]


def mat_trace(A):
    """Exact rational matrix trace."""
    A = _validate_matrix(A, "A", square=True)
    return sum((A[i][i] for i in range(len(A))), Fraction(0))


def mat_det(A):
    """Exact rational determinant via Gaussian elimination."""
    M = _validate_matrix(A, "A", square=True)
    n = len(M)
    det = Fraction(1)
    for i in range(n):
        piv = None
        for r in range(i, n):
            if M[r][i] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != i:
            M[i], M[piv] = M[piv], M[i]
            det = -det
        pv = M[i][i]
        det *= pv
        for r in range(i + 1, n):
            if M[r][i] != 0:
                factor = M[r][i] / pv
                for c in range(i, n):
                    M[r][c] -= factor * M[i][c]
    return det


def ldlt_pd_pivots(A):
    """Exact rational LDL^T factorization for symmetric positive definite matrices.

    Raises ValueError if A is not symmetric or has any non-positive pivot.
    """
    M = _validate_matrix(A, "A", square=True, symmetric=True)
    n = len(M)
    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        s = M[j][j] - sum((L[j][k] * L[j][k] * D[k] for k in range(j)), Fraction(0))
        if s <= 0:
            raise ValueError(f"Non-positive LDL^T pivot at index {j}: {s}")
        D[j] = s
        for i in range(j + 1, n):
            num = M[i][j] - sum((L[i][k] * L[j][k] * D[k] for k in range(j)), Fraction(0))
            L[i][j] = num / s
    # Reconstruct L D L^T and verify entrywise equality
    for i in range(n):
        for j in range(n):
            rec = sum((L[i][k] * D[k] * L[j][k] for k in range(n)), Fraction(0))
            if rec != M[i][j]:
                raise ValueError(f"LDL^T reconstruction mismatch at ({i},{j})")
    return D


def ldlt_psd_pivots(A):
    """Exact rational pivoted LDL^T check for symmetric positive semidefinite matrices.

    Raises ValueError if any negative pivot or inconsistent zero-pivot off-diagonal occurs.
    """
    M = _validate_matrix(A, "A", square=True, symmetric=True)
    n = len(M)
    pivots = []
    W = [list(row) for row in M]
    for k in range(n):
        # Fail fast if any remaining diagonal entry is negative
        for i in range(k, n):
            if W[i][i] < 0:
                raise ValueError(f"Negative diagonal entry {W[i][i]} at step {k}, index {i}")
        # Find largest diagonal entry among k..n-1
        best = k
        for i in range(k + 1, n):
            if W[i][i] > W[best][best]:
                best = i
        if best != k:
            W[k], W[best] = W[best], W[k]
            for r in range(n):
                W[r][k], W[r][best] = W[r][best], W[r][k]
        pv = W[k][k]
        if pv == 0:
            for i in range(k, n):
                for j in range(k, n):
                    if W[i][j] != 0:
                        raise ValueError(f"Indefinite block with zero diagonal at ({i},{j})")
            pivots.extend([Fraction(0)] * (n - k))
            break
        pivots.append(pv)
        # Copy pivot column before updating Schur complement so pivot row/col remain intact
        col = [W[i][k] for i in range(k + 1, n)]
        for idx_i, i in enumerate(range(k + 1, n)):
            factor = col[idx_i] / pv
            for idx_j, j in enumerate(range(k + 1, n)):
                W[i][j] -= factor * col[idx_j]
        for i in range(k + 1, n):
            W[i][k] = Fraction(0)
            W[k][i] = Fraction(0)
    return pivots


# ==============================================================================
# Exact multivariate & bivariate polynomial engines over Q
# ==============================================================================

def mpoly_const(v, nvars):
    nvars = _validate_int_ge(nvars, 1, "nvars")
    v = _as_exact(v, "v")
    return {(0,) * nvars: v} if v != 0 else {}


def mpoly_var(idx, nvars):
    nvars = _validate_int_ge(nvars, 1, "nvars")
    idx = _validate_int_ge(idx, 0, "idx")
    if idx >= nvars:
        raise ValueError(f"idx {idx} >= nvars {nvars}")
    k = [0] * nvars
    k[idx] = 1
    return {tuple(k): Fraction(1)}


def _validate_mpoly(A, name):
    if not isinstance(A, dict):
        raise TypeError(f"{name} must be a dict")
    nvars = None
    out = {}
    for k, v in A.items():
        if not isinstance(k, tuple) or len(k) == 0:
            raise ValueError(f"{name} monomial key must be a non-empty tuple")
        if nvars is None:
            nvars = len(k)
        elif len(k) != nvars:
            raise ValueError(f"{name} has inconsistent variable count")
        exps = tuple(_validate_int_ge(e, 0, f"{name} exponent") for e in k)
        ve = _as_exact(v, f"{name} coeff")
        if ve != 0:
            out[exps] = ve
    return out, nvars


def mpoly_add(A, B):
    A_val, na = _validate_mpoly(A, "A")
    B_val, nb = _validate_mpoly(B, "B")
    if na is not None and nb is not None and na != nb:
        raise ValueError(f"mpoly variable count mismatch: {na} vs {nb}")
    R = dict(A_val)
    for k, v in B_val.items():
        nv = R.get(k, Fraction(0)) + v
        if nv == 0:
            R.pop(k, None)
        else:
            R[k] = nv
    return R


def mpoly_sub(A, B):
    A_val, na = _validate_mpoly(A, "A")
    B_val, nb = _validate_mpoly(B, "B")
    if na is not None and nb is not None and na != nb:
        raise ValueError(f"mpoly variable count mismatch: {na} vs {nb}")
    return mpoly_add(A_val, {k: -v for k, v in B_val.items()})


def mpoly_mul(A, B, trunc_idx=None, trunc_deg=None):
    A_val, na = _validate_mpoly(A, "A")
    B_val, nb = _validate_mpoly(B, "B")
    if na is not None and nb is not None and na != nb:
        raise ValueError(f"mpoly variable count mismatch: {na} vs {nb}")
    nvars = na if na is not None else nb
    if (trunc_idx is None) != (trunc_deg is None):
        raise ValueError("trunc_idx and trunc_deg must either both be None or both be set")
    if trunc_idx is not None:
        trunc_idx = _validate_int_ge(trunc_idx, 0, "trunc_idx")
        trunc_deg = _validate_int_ge(trunc_deg, 0, "trunc_deg")
        if nvars is not None and trunc_idx >= nvars:
            raise ValueError(f"trunc_idx {trunc_idx} >= nvars {nvars}")
    R = {}
    for k1, v1 in A_val.items():
        for k2, v2 in B_val.items():
            if trunc_idx is not None and k1[trunc_idx] + k2[trunc_idx] > trunc_deg:
                continue
            k = tuple(a + b for a, b in zip(k1, k2, strict=True))
            nv = R.get(k, Fraction(0)) + v1 * v2
            if nv == 0:
                R.pop(k, None)
            else:
                R[k] = nv
    return R


def bpoly_trim(A):
    if not isinstance(A, list):
        raise TypeError("bpoly must be a list of lists")
    R = [list(row) for row in A]
    while R and all(v == 0 for v in R[-1]):
        R.pop()
    if not R:
        return []
    maxc = 0
    for row in R:
        for j in range(len(row) - 1, -1, -1):
            if row[j] != 0:
                if j + 1 > maxc:
                    maxc = j + 1
                break
    return [row[:maxc] for row in R]


def bpoly_add(A, B):
    if not isinstance(A, list) or not isinstance(B, list):
        raise TypeError("bpoly inputs must be lists")
    nr = max(len(A), len(B))
    nc = max((len(r) for r in A), default=0)
    nc = max(nc, max((len(r) for r in B), default=0))
    R = [[Fraction(0)] * nc for _ in range(nr)]
    for i, row in enumerate(A):
        for j, v in enumerate(row):
            R[i][j] += v
    for i, row in enumerate(B):
        for j, v in enumerate(row):
            R[i][j] += v
    return bpoly_trim(R)


def bpoly_sub(A, B):
    if not isinstance(A, list) or not isinstance(B, list):
        raise TypeError("bpoly inputs must be lists")
    return bpoly_add(A, [[-v for v in row] for row in B])


def bpoly_mul(A, B):
    if not isinstance(A, list) or not isinstance(B, list):
        raise TypeError("bpoly inputs must be lists")
    if not A or not B:
        return []
    nr = len(A) + len(B) - 1
    nc = len(A[0]) + len(B[0]) - 1
    R = [[Fraction(0)] * nc for _ in range(nr)]
    for i1, r1 in enumerate(A):
        for j1, v1 in enumerate(r1):
            if v1 == 0:
                continue
            for i2, r2 in enumerate(B):
                for j2, v2 in enumerate(r2):
                    if v2 != 0:
                        R[i1 + i2][j1 + j2] += v1 * v2
    return bpoly_trim(R)


def bpoly_det(M):
    """Exact determinant of a small square matrix of bivariate polynomials."""
    if not isinstance(M, list) or len(M) == 0:
        raise TypeError("M must be a non-empty list of rows")
    n = len(M)
    for row in M:
        if not isinstance(row, list) or len(row) != n:
            raise ValueError("M must be square")
    if n == 1:
        return M[0][0]
    if n == 2:
        return bpoly_sub(bpoly_mul(M[0][0], M[1][1]), bpoly_mul(M[0][1], M[1][0]))
    if n == 3:
        t1 = bpoly_mul(M[0][0], bpoly_sub(bpoly_mul(M[1][1], M[2][2]), bpoly_mul(M[1][2], M[2][1])))
        t2 = bpoly_mul(M[0][1], bpoly_sub(bpoly_mul(M[1][0], M[2][2]), bpoly_mul(M[1][2], M[2][0])))
        t3 = bpoly_mul(M[0][2], bpoly_sub(bpoly_mul(M[1][0], M[2][1]), bpoly_mul(M[1][1], M[2][0])))
        return bpoly_add(bpoly_sub(t1, t2), t3)
    res = []
    for col in range(n):
        if not M[0][col]:
            continue
        sub = [[M[r][j] for j in range(n) if j != col] for r in range(1, n)]
        term = bpoly_mul(M[0][col], bpoly_det(sub))
        res = bpoly_add(res, term) if col % 2 == 0 else bpoly_sub(res, term)
    return res


def bpoly_strip_monomial(P):
    """Factor out exact leading powers t^mt * u^mu from a non-zero bpoly."""
    P = bpoly_trim(P)
    if not P:
        raise ValueError("Cannot strip monomial from zero polynomial")
    mt = 0
    while mt < len(P) and all(v == 0 for v in P[mt]):
        mt += 1
    P2 = P[mt:]
    mu = 0
    while all(row[mu] == 0 for row in P2):
        mu += 1
    return mt, mu, [row[mu:] for row in P2]


def bernstein_2d_min_on_box(P, Tmax, Umax):
    """Compute exact minimum 2D Bernstein coefficient of P(t, u) on [0, Tmax] x [0, Umax]."""
    Tmax = _as_exact(Tmax, "Tmax")
    Umax = _as_exact(Umax, "Umax")
    if Tmax <= 0 or Umax <= 0:
        raise ValueError("Box side lengths Tmax, Umax must be strictly positive")
    P = bpoly_trim(P)
    if not P:
        raise ValueError("Polynomial P must be non-zero")
    m = len(P) - 1
    n = len(P[0]) - 1
    for row in P:
        if len(row) != n + 1:
            raise ValueError("Ragged bivariate polynomial P")
    Tp = [Fraction(1)]
    for _ in range(m):
        Tp.append(Tp[-1] * Tmax)
    Up = [Fraction(1)]
    for _ in range(n):
        Up.append(Up[-1] * Umax)
    Q = [
        [P[p][q] * Tp[p] * Up[q] / Fraction(comb(m, p) * comb(n, q)) for q in range(n + 1)]
        for p in range(m + 1)
    ]
    R = [[Fraction(0)] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        for p in range(i + 1):
            cip = Fraction(comb(i, p))
            for q in range(n + 1):
                if Q[p][q] != 0:
                    R[i][q] += cip * Q[p][q]
    min_b = None
    nonpos = 0
    for i in range(m + 1):
        for j in range(n + 1):
            val = Fraction(0)
            for q in range(j + 1):
                if R[i][q] != 0:
                    val += Fraction(comb(j, q)) * R[i][q]
            if min_b is None or val < min_b:
                min_b = val
            if val <= 0:
                nonpos += 1
    return min_b, nonpos, (m + 1) * (n + 1)


# ==============================================================================
# Domain-specific exact public helpers (all fail-closed validated)
# ==============================================================================

def thm1_diamond_rate(omega, beta, lam):
    """Exact Theorem 1(a) contraction parameters (r_*, h_*, M(r_*, h_*)) on D_diamond."""
    omega = _as_exact(omega, "omega")
    beta = _as_exact(beta, "beta")
    lam = _as_exact(lam, "lam")
    if lam <= 0 or lam > 1:
        raise ValueError(f"lam must lie in (0, 1], got {lam}")
    ab = abs(beta)
    if ab >= 1:
        raise ValueError(f"|beta| must be < 1, got {beta}")
    if omega <= 0 or omega >= 2 * (1 - ab):
        raise ValueError(f"(omega, beta) = ({omega}, {beta}) outside D_diamond")
    s1 = omega * (2 * (1 - ab) - omega) / ((1 - ab) ** 2 + lam * omega * (2 - omega))
    s2 = omega * (2 * (1 + ab) - omega) / ((1 + ab) ** 2 + lam * omega * (2 - omega))
    s_star = s1 if s1 <= s2 else s2
    r_star = lam * s_star
    A = omega * (2 - omega) - s_star
    B = beta * beta * s_star
    C = beta * (omega - s_star)
    h_star = (A + B / (1 - r_star)) / Fraction(2)
    M_lmi = [
        [A - h_star, -C],
        [-C, (1 - r_star) * h_star - B],
    ]
    return r_star, h_star, M_lmi


def bernoulli_m3(omega, beta, lam):
    """Exact 3x3 second-moment matrix M_3(omega, beta, lam) for isotropic/Bernoulli systems."""
    omega = _as_exact(omega, "omega")
    beta = _as_exact(beta, "beta")
    lam = _as_exact(lam, "lam")
    if lam <= 0 or lam > 1:
        raise ValueError(f"lam must lie in (0, 1], got {lam}")
    Ea = 1 + beta - omega * lam
    Ea2 = (1 + beta) ** 2 - 2 * (1 + beta) * omega * lam + omega * omega * lam
    return [
        [Ea2, -2 * beta * Ea, beta * beta],
        [Ea, -beta, Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]


def bernoulli_charpoly(z, omega, beta, lam):
    """Exact evaluation of p_Bern(z; omega, beta, lam) = det(z I_3 - M_3)."""
    z = _as_exact(z, "z")
    omega = _as_exact(omega, "omega")
    beta = _as_exact(beta, "beta")
    lam = _as_exact(lam, "lam")
    if lam <= 0 or lam > 1:
        raise ValueError(f"lam must lie in (0, 1], got {lam}")
    Ea = 1 + beta - omega * lam
    Ea2 = (1 + beta) ** 2 - 2 * (1 + beta) * omega * lam + omega * omega * lam
    return z * (z + beta) * (z - Ea2) + 2 * beta * z * Ea * Ea - beta * beta * (z + beta)


def bisect_sign_change_root_cubic(omega, beta, lam, lo_iv, hi_iv, steps):
    """Exact bisection certifying existence of a real root of p_Bern in (lo_iv, hi_iv).

    Requires p_Bern(lo_iv) < 0 < p_Bern(hi_iv). Certifies existence of at least one real root
    in the returned sub-interval (returning `(mid, mid)` immediately if an exact midpoint root
    `p_Bern(mid) == 0` is hit); does NOT by itself promise uniqueness or maximality.
    """
    omega = _as_exact(omega, "omega")
    beta = _as_exact(beta, "beta")
    lam = _as_exact(lam, "lam")
    lo, hi = _validate_interval((lo_iv, hi_iv), "bracket")
    steps = _validate_int_ge(steps, 1, "steps")
    if lam <= 0 or lam >= 1:
        raise ValueError(f"lam must lie in (0, 1), got {lam}")
    if lo == hi:
        raise ValueError("Bracket must have strictly positive width")
    flo = bernoulli_charpoly(lo, omega, beta, lam)
    fhi = bernoulli_charpoly(hi, omega, beta, lam)
    if not (flo < 0 and fhi > 0):
        raise ValueError(f"Need p(lo) < 0 < p(hi), got p({lo})={flo}, p({hi})={fhi}")
    for _ in range(steps):
        mid = (lo + hi) / Fraction(2)
        fmid = bernoulli_charpoly(mid, omega, beta, lam)
        if fmid < 0:
            lo = mid
        elif fmid > 0:
            hi = mid
        else:
            return (mid, mid)
    return (lo, hi)


def equiangular_m6(d, c, omega, beta):
    """Exact 6x6 S_d-reduced second-moment matrix M_6(d, c, omega, beta)."""
    d = _validate_int_ge(d, 2, "d")
    c = _as_exact(c, "c")
    omega = _as_exact(omega, "omega")
    beta = _as_exact(beta, "beta")
    if c < 0 or c >= 1:
        raise ValueError(f"coherence c must lie in [0, 1), got {c}")
    df = Fraction(d)
    L = (1 + (df - 1) * c) / df
    m = (1 - c) / df
    a1 = 1 + beta - omega * L
    a2 = 1 + beta - omega * m
    m1 = (1 + beta) ** 2 - 2 * omega * (1 + beta) * L + omega * omega * L * L
    m2 = (1 + beta) ** 2 - 2 * omega * (1 + beta) * m + omega * omega * (1 - L) * m
    Z = Fraction(0)
    return [
        [m1, -2 * beta * a1, beta * beta, omega * omega * L * m, Z, Z],
        [a1, -beta, Z, Z, Z, Z],
        [Fraction(1), Z, Z, Z, Z, Z],
        [omega * omega * (1 - L) * L, Z, Z, m2, -2 * beta * a2, beta * beta],
        [Z, Z, Z, a2, -beta, Z],
        [Z, Z, Z, Fraction(1), Z, Z],
    ]


def equiangular_p6_factored(z, d, c, omega, beta):
    """Evaluate exact factored characteristic polynomial (15) of M_6 at z."""
    z = _as_exact(z, "z")
    d = _validate_int_ge(d, 2, "d")
    c = _as_exact(c, "c")
    omega = _as_exact(omega, "omega")
    beta = _as_exact(beta, "beta")
    if c < 0 or c >= 1:
        raise ValueError(f"coherence c must lie in [0, 1), got {c}")
    df = Fraction(d)
    L = (1 + (df - 1) * c) / df
    m = (1 - c) / df
    a1 = 1 + beta - omega * L
    a2 = 1 + beta - omega * m
    m1 = (1 + beta) ** 2 - 2 * omega * (1 + beta) * L + omega * omega * L * L
    m2 = (1 + beta) ** 2 - 2 * omega * (1 + beta) * m + omega * omega * (1 - L) * m
    p1 = z * (z + beta) * (z - m1) + 2 * beta * z * a1 * a1 - beta * beta * (z + beta)
    p2 = z * (z + beta) * (z - m2) + 2 * beta * z * a2 * a2 - beta * beta * (z + beta)
    coup = (omega ** 4) * L * L * m * (1 - L) * z * z * (z + beta) * (z + beta)
    return p1 * p2 - coup


def validate_projection_system(projections, probs):
    """Fail-closed validation of orthogonal projections P_i^2 = P_i = P_i^T and probabilities."""
    if not isinstance(projections, (list, tuple)) or len(projections) == 0:
        raise TypeError("projections must be a non-empty list/tuple")
    if not isinstance(probs, (list, tuple)) or len(probs) != len(projections):
        raise ValueError("probs must match length of projections")
    p_exact = []
    for i, p in enumerate(probs):
        pe = _as_exact(p, f"probs[{i}]")
        if pe <= 0:
            raise ValueError(f"probs[{i}] must be strictly positive, got {pe}")
        p_exact.append(pe)
    if sum(p_exact, Fraction(0)) != Fraction(1):
        raise ValueError("probs must sum to 1")
    P_list = []
    d = None
    for i, P in enumerate(projections):
        Pm = _validate_matrix(P, f"P[{i}]", square=True, symmetric=True)
        if d is None:
            d = len(Pm)
        elif len(Pm) != d:
            raise ValueError("All projections must share the same dimension")
        P2 = mat_mul(Pm, Pm)
        if P2 != Pm:
            raise ValueError(f"P[{i}] is not idempotent (P^2 != P)")
        P_list.append(Pm)
    return P_list, p_exact, d


def second_moment_step(projections, probs, omega, beta, X, Y, Z):
    """One exact rational step of the full second-moment operator T(omega, beta)."""
    P_list, p_exact, d = validate_projection_system(projections, probs)
    omega = _as_exact(omega, "omega")
    beta = _as_exact(beta, "beta")
    X = _validate_matrix(X, "X", square=True, symmetric=True)
    Y = _validate_matrix(Y, "Y", square=True, symmetric=False)
    Z = _validate_matrix(Z, "Z", square=True, symmetric=True)
    if len(X) != d or len(Y) != d or len(Z) != d:
        raise ValueError("State matrix dimensions must match projection dimension")
    I = [[Fraction(1 if i == j else 0) for j in range(d)] for i in range(d)]
    H = [[Fraction(0)] * d for _ in range(d)]
    for p, P in zip(p_exact, P_list, strict=True):
        H = mat_add(H, mat_scale(p, P))
    Abar = mat_add(mat_scale(1 + beta, I), mat_scale(-omega, H))
    Xn = [[Fraction(0)] * d for _ in range(d)]
    for p, P in zip(p_exact, P_list, strict=True):
        Ai = mat_add(mat_scale(1 + beta, I), mat_scale(-omega, P))
        term = mat_mul(mat_mul(Ai, X), mat_transpose(Ai))
        Xn = mat_add(Xn, mat_scale(p, term))
    AbY = mat_mul(Abar, Y)
    Xn = mat_add(Xn, mat_scale(-beta, mat_add(AbY, mat_transpose(AbY))))
    Xn = mat_add(Xn, mat_scale(beta * beta, Z))
    Yn = mat_add(mat_mul(Abar, X), mat_scale(-beta, mat_transpose(Y)))
    Zn = [list(row) for row in X]
    return Xn, Yn, Zn


def build_plain_rk_S0_matrix(projections, probs):
    """Build exact rational matrix of S_0(X) = E[(I - P_i) X (I - P_i)] on Sym(R^d).

    Uses the orthogonal (unnormalized off-diagonal) basis E_{ii} and E_{ij}+E_{ji} (i<j),
    and returns both the operator matrix M_S0 and the diagonal Gram weights G_diag
    (1 for diagonal, 2 for off-diagonal) so G_diag * M_S0 is symmetric!
    """
    P_list, p_exact, d = validate_projection_system(projections, probs)
    I = [[Fraction(1 if i == j else 0) for j in range(d)] for i in range(d)]
    Q_list = [mat_add(I, mat_scale(-1, P)) for P in P_list]
    pairs = [(i, j) for i in range(d) for j in range(i, d)]
    D = len(pairs)
    G_diag = [Fraction(1 if i == j else 2) for i, j in pairs]
    M_S0 = [[Fraction(0)] * D for _ in range(D)]
    for col, (ci, cj) in enumerate(pairs):
        E = [[Fraction(0)] * d for _ in range(d)]
        E[ci][cj] = Fraction(1)
        E[cj][ci] = Fraction(1)
        Y = [[Fraction(0)] * d for _ in range(d)]
        for p, Q in zip(p_exact, Q_list, strict=True):
            Y = mat_add(Y, mat_scale(p, mat_mul(mat_mul(Q, E), Q)))
        for row, (ri, rj) in enumerate(pairs):
            M_S0[row][col] = Y[ri][rj]
    return M_S0, G_diag, pairs


def kato_slope_from_eigenmatrix(projections, probs, X, rho0):
    """Exact rational evaluation of both sides of Theorem 4 Eq. (19) & Eq. (21)."""
    P_list, p_exact, d = validate_projection_system(projections, probs)
    X = _validate_matrix(X, "X", square=True, symmetric=True)
    rho0 = _as_exact(rho0, "rho0")
    if len(X) != d:
        raise ValueError("X dimension must match projections")
    if rho0 <= 0 or rho0 >= 1:
        raise ValueError(f"rho0 must lie in (0, 1), got {rho0}")
    norm_sq = mat_trace(mat_mul(X, X))
    if norm_sq <= 0:
        raise ValueError("X must be non-zero")
    I = [[Fraction(1 if i == j else 0) for j in range(d)] for i in range(d)]
    H = [[Fraction(0)] * d for _ in range(d)]
    for p, P in zip(p_exact, P_list, strict=True):
        H = mat_add(H, mat_scale(p, P))
    S = mat_add(I, mat_scale(-1, H))
    # Verify S_0(X) == rho0 * X
    S0X = [[Fraction(0)] * d for _ in range(d)]
    for p, P in zip(p_exact, P_list, strict=True):
        Q = mat_add(I, mat_scale(-1, P))
        S0X = mat_add(S0X, mat_scale(p, mat_mul(mat_mul(Q, X), Q)))
    if S0X != mat_scale(rho0, X):
        raise ValueError("X is not an eigenmatrix of S_0 with eigenvalue rho0")
    X2 = mat_mul(X, X)
    S2 = mat_mul(S, S)
    # Normalized by norm_sq = ||X||_F^2 (so X_hat = X / ||X||_F needs no sqrt!)
    # K(X_hat, X_hat) = (2 / (rho0 * norm_sq)) * tr(X * S * (rho0 I - S) * X)
    lhs = (Fraction(2) / (rho0 * norm_sq)) * mat_trace(
        mat_mul(X2, mat_mul(S, mat_add(mat_scale(rho0, I), mat_scale(-1, S))))
    )
    EpS = mat_trace(mat_mul(S, X2)) / norm_sq
    EpS2 = mat_trace(mat_mul(S2, X2)) / norm_sq
    varS = EpS2 - EpS * EpS
    comm_sq = Fraction(0)
    for p, P in zip(p_exact, P_list, strict=True):
        Q = mat_add(I, mat_scale(-1, P))
        M = mat_mul(mat_mul(Q, X), P)
        comm_sq += p * mat_trace(mat_mul(mat_transpose(M), M))
    comm_sq = comm_sq / norm_sq
    rhs = -(Fraction(2) / rho0) * (EpS * comm_sq + varS)
    return lhs, rhs, EpS, comm_sq, varS


def cayley_lienard_chipart_ok(char_coeffs, rho):
    """Exact rational Liénard-Chipart test for all roots of p(z) satisfying |z| < rho.

    char_coeffs = [c_n, c_{n-1}, ..., c_0] (leading coeff first, c_n > 0).
    """
    if not isinstance(char_coeffs, (list, tuple)) or len(char_coeffs) < 2:
        raise TypeError("char_coeffs must be a list/tuple of length >= 2")
    cs = [_as_exact(v, f"c[{i}]") for i, v in enumerate(char_coeffs)]
    if cs[0] <= 0:
        raise ValueError("Leading coefficient must be > 0")
    rho = _as_exact(rho, "rho")
    if rho <= 0:
        raise ValueError("rho must be > 0")
    n = len(cs) - 1

    def poly1d_mul(a, b):
        r = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                r[i + j] += x * y
        return r

    q = [Fraction(0)] * (n + 1)
    for idx, ck in enumerate(cs):
        k = n - idx
        bpoly = [Fraction(1)]
        for _ in range(k):
            bpoly = poly1d_mul(bpoly, [Fraction(1), Fraction(1)])
        for _ in range(n - k):
            bpoly = poly1d_mul(bpoly, [Fraction(1), Fraction(-1)])
        rk = rho ** k
        for j in range(n + 1):
            q[j] += ck * rk * bpoly[j]
    # Check all coefficients a_n .. a_0 > 0
    if any(v <= 0 for v in q):
        return False
    # Build full Hurwitz matrix of size n x n and check odd principal minors Delta_1, Delta_3, ...
    # q = [a_n, a_{n-1}, ..., a_0] -> index of a_r is n - r
    def a_of(r):
        if r < 0 or r > n:
            return Fraction(0)
        return q[n - r]

    # Check all odd principal Hurwitz minors Delta_1, Delta_3, ..., up to n inclusive
    # (for odd n, Delta_n = a_0 * Delta_{n-1} must be included!).
    for m in range(1, n + 1, 2):
        Hm = [[a_of(n - 1 - 2 * j + i) for j in range(m)] for i in range(m)]
        if mat_det(Hm) <= 0:
            return False
    return True


# ==============================================================================
# Section 0: Fail-closed negative controls
# ==============================================================================

def run_section0_negative_controls():
    # Scalar & interval validators
    expect_error(lambda: _as_exact(True, "x"), "bool_rejected")
    expect_error(lambda: _as_exact(False, "x"), "bool_false_rejected")
    expect_error(lambda: _as_exact("1/2", "x"), "str_rejected")
    expect_error(lambda: _as_exact(None, "x"), "none_rejected")
    expect_error(lambda: _validate_int_ge(True, 1, "n"), "int_bool_rejected")
    expect_error(lambda: _validate_int_ge(1, 2, "d"), "int_too_small")
    expect_error(lambda: _validate_interval((Fraction(2), Fraction(1)), "iv"), "inverted_interval")
    expect_error(lambda: _validate_interval((Fraction(1),), "iv"), "short_interval")
    expect_error(lambda: _validate_interval([Fraction(1), Fraction(2)], "iv"), "list_interval")
    expect_error(lambda: _validate_interval((True, Fraction(2)), "iv"), "bool_in_interval")

    # Matrix validators & LDL^T
    expect_error(lambda: _validate_matrix([], "M"), "empty_matrix")
    expect_error(lambda: _validate_matrix([[1, 2], [3]], "M"), "ragged_matrix")
    expect_error(lambda: _validate_matrix([[1, 2]], "M", square=True), "nonsquare_matrix")
    expect_error(lambda: _validate_matrix([[1, 2], [0, 1]], "M", symmetric=True), "nonsym_matrix")
    expect_error(lambda: mat_mul([[1, 2]], [[1, 2]]), "mat_mul_dim_mismatch")
    expect_error(lambda: ldlt_pd_pivots([[0, 0], [0, 1]]), "zero_pivot_pd")
    expect_error(lambda: ldlt_pd_pivots([[1, 2], [2, 1]]), "indefinite_pd")
    expect_error(lambda: ldlt_psd_pivots([[0, 1], [1, 1]]), "indefinite_zero_diag_psd")
    expect_error(lambda: ldlt_psd_pivots([[-1, 0], [0, 1]]), "negative_diag_psd")
    # Regression test for Schur-complement pivot-row corruption bug:
    # [[1, 0, -2], [0, 1, -1], [-2, -1, 4]] has det = -1 (indefinite), MUST be rejected!
    expect_error(
        lambda: ldlt_psd_pivots([[1, 0, -2], [0, 1, -1], [-2, -1, 4]]),
        "indefinite_3x3_schur_psd_rejected",
    )
    # Positive controls for ldlt_psd_pivots: 3x3 all-ones rank-1 PSD matrix & rank-2 PSD matrix
    pivs_ones3 = ldlt_psd_pivots([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    check(pivs_ones3 == [Fraction(1), Fraction(0), Fraction(0)], "pos_ctrl_ones_3x3_psd")
    pivs_rk2 = ldlt_psd_pivots([[2, 1, 1], [1, 2, -1], [1, -1, 2]])
    check(
        pivs_rk2 == [Fraction(2), Fraction(3, 2), Fraction(0)],
        "pos_ctrl_rank2_3x3_psd",
    )

    # Theorem 1 helper domain bounds
    expect_error(lambda: thm1_diamond_rate(Fraction(1), Fraction(1, 2), Fraction(1, 2)), "thm1_on_boundary")
    expect_error(lambda: thm1_diamond_rate(Fraction(3, 2), Fraction(1, 2), Fraction(1, 2)), "thm1_outside_pos_b")
    expect_error(lambda: thm1_diamond_rate(Fraction(1), Fraction(-1, 2), Fraction(1, 2)), "thm1_on_neg_boundary")
    expect_error(lambda: thm1_diamond_rate(Fraction(1), Fraction(1), Fraction(1, 2)), "thm1_beta_eq_1")
    expect_error(lambda: thm1_diamond_rate(Fraction(1), Fraction(0), Fraction(0)), "thm1_lam_zero")
    expect_error(lambda: thm1_diamond_rate(Fraction(1), Fraction(0), Fraction(2)), "thm1_lam_gt_1")
    expect_error(lambda: thm1_diamond_rate(True, Fraction(0), Fraction(1, 2)), "thm1_bool_omega")

    # Theorem 2 helpers
    expect_error(lambda: bernoulli_m3(Fraction(1), Fraction(0), Fraction(0)), "m3_lam_zero")
    expect_error(lambda: bernoulli_m3(Fraction(1), Fraction(0), Fraction(3, 2)), "m3_lam_gt_1")
    expect_error(lambda: bisect_sign_change_root_cubic(Fraction(1), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), 10), "cubic_no_sign_change")
    expect_error(lambda: bisect_sign_change_root_cubic(Fraction(1), Fraction(1, 4), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), 10), "cubic_zero_width")
    expect_error(lambda: bisect_sign_change_root_cubic(Fraction(1), Fraction(1, 4), Fraction(1, 2), Fraction(1, 2), Fraction(1), 0), "cubic_zero_steps")

    # Theorem 3 helpers
    expect_error(lambda: equiangular_m6(1, Fraction(1, 2), Fraction(1), Fraction(0)), "m6_d_lt_2")
    expect_error(lambda: equiangular_m6(2, Fraction(1), Fraction(1), Fraction(0)), "m6_c_eq_1")
    expect_error(lambda: equiangular_m6(2, Fraction(-1, 2), Fraction(1), Fraction(0)), "m6_c_neg")
    expect_error(lambda: bernstein_2d_min_on_box([[Fraction(1)]], Fraction(0), Fraction(1, 2)), "bernstein_zero_box")
    expect_error(lambda: bernstein_2d_min_on_box([], Fraction(1, 2), Fraction(1, 2)), "bernstein_zero_poly")

    # Theorem 4 & projection validators
    expect_error(lambda: validate_projection_system([[[Fraction(2)]]], [Fraction(1)]), "non_idempotent_proj")
    expect_error(lambda: validate_projection_system([[[Fraction(1)]]], [Fraction(1, 2)]), "probs_not_sum_1")
    expect_error(lambda: validate_projection_system([[[Fraction(1)]]], [Fraction(0)]), "prob_zero")
    expect_error(lambda: kato_slope_from_eigenmatrix([[[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]], [Fraction(1)], [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]], Fraction(1, 2)), "non_eigenmatrix_kato")
    expect_error(lambda: cayley_lienard_chipart_ok([Fraction(0), Fraction(1)], Fraction(1)), "lc_zero_leading")
    expect_error(lambda: mpoly_add({(0,): Fraction(1)}, {(0, 0): Fraction(1)}), "mpoly_nvars_mismatch")
    expect_error(lambda: mpoly_mul({(0,): Fraction(1)}, {(0,): Fraction(1)}, trunc_idx=0, trunc_deg=-1), "mpoly_neg_trunc_deg")
    expect_error(lambda: mpoly_mul({(0,): Fraction(1)}, {(0,): Fraction(1)}, trunc_idx=1, trunc_deg=1), "mpoly_oob_trunc_idx")
    expect_error(lambda: cayley_lienard_chipart_ok([Fraction(1), Fraction(1)], Fraction(0)), "lc_zero_rho")
    # Regression test for odd-degree final Hurwitz minor bug in cayley_lienard_chipart_ok:
    # p(z) = 5 z^3 - 3 z^2 + 7 z - 1 at rho = 1 has Cayley poly 8*(s^3 + s^2 + s + 2),
    # which has all positive coeffs and Delta_1 > 0, yet Delta_3 = -1024 < 0 (MUST return False!).
    check(
        cayley_lienard_chipart_ok([Fraction(5), Fraction(-3), Fraction(7), Fraction(-1)], Fraction(1)) is False,
        "NC[lc_odd_degree_cubic_rejected]",
    )
    # Positive control for odd-degree stable polynomial (z - 1/2)^3 at rho = 1
    check(
        cayley_lienard_chipart_ok([Fraction(1), Fraction(-3, 2), Fraction(3, 4), Fraction(-1, 8)], Fraction(1)) is True,
        "pos_ctrl_lc_odd_degree_cubic_stable",
    )


# ==============================================================================
# Section 1: Theorem 1 — Symmetric-Diamond Linear Convergence & Sharp Converses
# ==============================================================================

def run_section1_theorem1():
    # 1(a) Exact 2x2 LMI LDL^T certification across the ENTIRE diamond D_diamond
    lams = [Fraction(1, 10000), Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(9, 10), Fraction(1)]
    betas = [
        Fraction(-99, 100), Fraction(-3, 4), Fraction(-1, 2), Fraction(-1, 4),
        Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(99, 100),
    ]
    fracs = [Fraction(1, 100), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(99, 100)]
    for lam in lams:
        for beta in betas:
            ab = abs(beta)
            for frac in fracs:
                omega = frac * 2 * (1 - ab)
                r_star, h_star, M_lmi = thm1_diamond_rate(omega, beta, lam)
                pivs = ldlt_pd_pivots(M_lmi)
                check(r_star > 0 and r_star < 1 and h_star > 0 and len(pivs) == 2, f"thm1_lmi({omega},{beta},{lam})")
                # Verify Schur complement matrix for lower bound on V_k is PD
                Q_lb = [[Fraction(1), -beta], [-beta, beta * beta + h_star * lam]]
                pivs_lb = ldlt_pd_pivots(Q_lb)
                schur_exact = (h_star * lam) / (beta * beta + h_star * lam)
                check(
                    pivs_lb[0] == Fraction(1) and mat_det(Q_lb) / Q_lb[1][1] == schur_exact and schur_exact > 0,
                    f"thm1_schur({omega},{beta},{lam})",
                )

    # Verify exact enlargement over Loizou-Richtarik (2020) Theorem 1 (a1 + a2 < 1)
    # At lam = 1/10000, lam_max = 1/2, omega = 1/2, beta = 1/2:
    # Our diamond: omega = 1/2 < 2(1 - 1/2) = 1 -> CERTIFIED!
    # LR Thm 1: a1 + a2 = 1 + 4*b + 4*b^2 + w*b*(lmax - lmin) - w*(2-w)*lmin >> 1!
    lam_small = Fraction(1, 10000)
    lam_max_ex = Fraction(1, 2)
    w_ex, b_ex = Fraction(1, 2), Fraction(1, 2)
    r_ex, _, M_ex = thm1_diamond_rate(w_ex, b_ex, lam_small)
    lr_a1_a2 = 1 + 4 * b_ex + 4 * b_ex * b_ex + w_ex * b_ex * (lam_max_ex - lam_small) - w_ex * (2 - w_ex) * lam_small
    check(r_ex > 0 and len(ldlt_pd_pivots(M_ex)) == 2 and lr_a1_a2 > Fraction(4), "thm1_breaks_LR_O(lam)_barrier")

    # Verify exact midline limit formula at omega = 1 - |beta|
    for beta in [Fraction(-3, 4), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(9, 10)]:
        ab = abs(beta)
        omega = 1 - ab
        lim_ratio = (1 - ab) * (1 + 3 * ab) / ((1 + ab) ** 2)
        check(lim_ratio >= 1 - ab, f"thm1_midline_ge_1mabsb({beta})")
        # Check exact identity lim_ratio == (1 - ab) + ab*(1 - ab)^2 / (1 + ab)^2
        check(lim_ratio == (1 - ab) + ab * ((1 - ab) ** 2) / ((1 + ab) ** 2), f"thm1_midline_identity({beta})")

    # Verify Theorem 1(a) gives a sufficient contraction factor (not always exact spectral radius):
    # At (omega, beta, lam) = (1, 0, 1): 1 - r_* = 1/2, while true operator spectral radius rho = 0!
    r_suff_ex, _, _ = thm1_diamond_rate(Fraction(1), Fraction(0), Fraction(1))
    check(Fraction(1) - r_suff_ex == Fraction(1, 2), "thm1_sufficient_bound_not_exact_at_1_0_1")

    # Verify positive-momentum edge E_+ = {(2(1-beta), beta) : 0 < beta < 1}:
    # (i) With h = omega*beta, Eq. (5) decrement matrix is omega*beta * [[1, -1], [-1, 1]] >= 0
    #     and Q_V = [[1, -beta], [-beta, beta^2 + omega*beta*lam]] > 0 (proving rho(T) < 1 per exact instance).
    # (ii) On Bernoulli systems, p_Bern(1) = 8*beta*(1-beta)^2*lam^2 > 0 and all roots satisfy |z| < 1,
    #      yet 1 - rho_Bern = Theta(lam^2) -> 0 as lam -> 0+ (no Omega(lam) or uniform-in-lam contraction!).
    for beta in [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]:
        omega_edge = 2 * (1 - beta)
        h_edge = omega_edge * beta
        dec_mat = [
            [omega_edge * (2 - omega_edge) - h_edge, -omega_edge * beta],
            [-omega_edge * beta, h_edge],
        ]
        pivs_edge = ldlt_psd_pivots(dec_mat)
        check(
            dec_mat == [[h_edge, -h_edge], [-h_edge, h_edge]] and pivs_edge == [h_edge, Fraction(0)],
            f"thm1_pos_edge_lyapunov_psd(b={beta})",
        )
        for lam in [Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)]:
            qv_edge = [[Fraction(1), -beta], [-beta, beta * beta + h_edge * lam]]
            check(len(ldlt_pd_pivots(qv_edge)) == 2, f"thm1_pos_edge_QV_pd(b={beta},lam={lam})")
            p1_edge = bernoulli_charpoly(Fraction(1), omega_edge, beta, lam)
            check(p1_edge == 8 * beta * ((1 - beta) ** 2) * lam * lam and p1_edge > 0, f"thm1_pos_edge_p1(b={beta},lam={lam})")
            # Build exact cubic coefficients of p_Bern(z; omega_edge, beta, lam) and certify |z| < 1 via odd-degree LC!
            Ea_e = 1 + beta - omega_edge * lam
            Ea2_e = (1 + beta) ** 2 - 2 * (1 + beta) * omega_edge * lam + omega_edge * omega_edge * lam
            c_edge = [
                Fraction(1),
                beta - Ea2_e,
                -beta * Ea2_e + 2 * beta * Ea_e * Ea_e - beta * beta,
                -(beta ** 3),
            ]
            check(cayley_lienard_chipart_ok(c_edge, Fraction(1)), f"thm1_pos_edge_bernoulli_stable(b={beta},lam={lam})")
    # Check O(lam^2) rate degradation on E_+ at beta = 1/2, omega = 1, lam = 1/100:
    # Exact asymptotic leading coeff is 8*beta/(1+beta) = 8/3, so 1 - rho in (2*lam^2, 3*lam^2)
    lam_deg = Fraction(1, 100)
    check(
        bernoulli_charpoly(Fraction(1) - 3 * lam_deg * lam_deg, Fraction(1), Fraction(1, 2), lam_deg) < 0
        and bernoulli_charpoly(Fraction(1) - 2 * lam_deg * lam_deg, Fraction(1), Fraction(1, 2), lam_deg) > 0,
        "thm1_pos_edge_O_lam2_degradation",
    )
    # Symbolic verification of [lam^2] p_Bern(1 - r*lam^2; 2(1-b), b, lam) == (1-b)^2 * (8*b - r*(1+b))
    nve = 3  # (lam, b, r)
    Oe = mpoly_const(1, nve)
    TWOe = mpoly_const(2, nve)
    le, be, re = mpoly_var(0, nve), mpoly_var(1, nve), mpoly_var(2, nve)
    we = mpoly_mul(TWOe, mpoly_sub(Oe, be))
    ze = mpoly_sub(Oe, mpoly_mul(re, mpoly_mul(le, le, 0, 2), 0, 2))
    Eae = mpoly_sub(mpoly_add(Oe, be), mpoly_mul(we, le, 0, 2))
    Ea2e = mpoly_add(
        mpoly_sub(
            mpoly_mul(mpoly_add(Oe, be), mpoly_add(Oe, be)),
            mpoly_mul(TWOe, mpoly_mul(mpoly_add(Oe, be), mpoly_mul(we, le, 0, 2), 0, 2)),
        ),
        mpoly_mul(mpoly_mul(we, we), le, 0, 2),
    )
    pe_edge = mpoly_sub(
        mpoly_add(
            mpoly_mul(mpoly_mul(ze, mpoly_add(ze, be), 0, 2), mpoly_sub(ze, Ea2e), 0, 2),
            mpoly_mul(TWOe, mpoly_mul(be, mpoly_mul(ze, mpoly_mul(Eae, Eae, 0, 2), 0, 2), 0, 2)),
        ),
        mpoly_mul(mpoly_mul(be, be), mpoly_add(ze, be), 0, 2),
    )
    for deg in (0, 1):
        check(len({k: v for k, v in pe_edge.items() if k[0] == deg}) == 0, f"thm1_pos_edge_lam^{deg}_vanishes")
    actual_l2 = {tuple([0] + list(k[1:])): v for k, v in pe_edge.items() if k[0] == 2}
    omb = mpoly_sub(Oe, be)
    expected_l2 = mpoly_mul(
        mpoly_mul(omb, omb),
        mpoly_sub(mpoly_mul(mpoly_const(8, nve), be), mpoly_mul(re, mpoly_add(Oe, be))),
    )
    check(actual_l2 == expected_l2, "thm1_pos_edge_exact_O_lam2_asymptotic")

    # 1(b) Exact sharpness converses outside D_diamond U E_+
    # Direct beta = 0 formula: rho = 1 - omega*(2 - omega)*lam
    check(Fraction(1) - Fraction(2) * (Fraction(2) - Fraction(2)) * Fraction(1, 3) == Fraction(1), "thm1_beta0_w2_unit_norm")
    check(Fraction(1) - Fraction(21, 10) * (Fraction(2) - Fraction(21, 10)) * Fraction(1, 2) > Fraction(1), "thm1_beta0_w_gt_2_div")

    # Half 1: beta in [0, 1), omega > 2(1 - beta) => p_Bern(1) < 0 for small lam => rho > 1
    for beta, omega in [
        (Fraction(0), Fraction(21, 10)),
        (Fraction(1, 4), Fraction(16, 10)),
        (Fraction(1, 2), Fraction(11, 10)),
        (Fraction(3, 4), Fraction(6, 10)),
        (Fraction(9, 10), Fraction(25, 100)),
    ]:
        # Choose lam strictly below min(1/2, (1+beta)*(omega - 2(1-beta)) / (2*beta*omega))
        # so on a 2-coordinate orthogonal system with p_1 = lam, p_2 = 1 - lam we have lam_min^+ = lam!
        if beta == 0:
            lam = Fraction(1, 2)
        else:
            lam_crit = (1 + beta) * (omega - 2 * (1 - beta)) / (2 * beta * omega)
            lam = min(Fraction(1, 2), lam_crit) / Fraction(2)
        p1 = bernoulli_charpoly(Fraction(1), omega, beta, lam)
        p_big = bernoulli_charpoly(Fraction(100), omega, beta, lam)
        check(p1 < 0 and p_big > 0, f"thm1_converse_pos_b({omega},{beta},{lam})")
        lo_r, hi_r = bisect_sign_change_root_cubic(omega, beta, lam, Fraction(1), Fraction(100), 40)
        check(lo_r > 1, f"thm1_converse_rho_gt_1({omega},{beta})")

    # Half 2: beta in (-1, 0), omega >= 2(1 + beta) on deterministic lambda = 1
    for beta in [Fraction(-1, 10), Fraction(-1, 2), Fraction(-3, 4), Fraction(-9, 10)]:
        # At exact boundary omega = 2*(1 + beta): asymptotically period-2 orbit (alternating limit + decaying transient) from e1 = e0 = 1
        w_bd = 2 * (1 + beta)
        # q(z) = z^2 - (1 + beta - w)z + beta = z^2 + (1 + beta)z + beta = (z + 1)(z + beta)
        q_at_m1 = Fraction(1) + (1 + beta - w_bd) + beta
        check(q_at_m1 == 0, f"thm1_neg_bd_root_m1({beta})")
        # Iterate exact 1D deterministic recursion e_{k+1} = (1 + beta - w_bd)*e_k - beta*e_{k-1}
        e_prev, e_cur = Fraction(1), Fraction(1)
        c_minus = -(1 + beta) / (1 - beta)
        c_plus = Fraction(2) / (1 - beta)
        for k in range(2, 12):
            e_next = (1 + beta - w_bd) * e_cur - beta * e_prev
            exact_closed = c_plus * ((-beta) ** k) + c_minus * (Fraction(-1) ** k)
            check(e_next == exact_closed, f"thm1_neg_bd_orbit({beta},k={k})")
            e_prev, e_cur = e_cur, e_next
        check(abs(c_minus) > 0, f"thm1_neg_bd_nonconvergent({beta})")

        # Strictly past boundary omega = 2*(1 + beta) + 1/10: q(-1) < 0 => root z_- < -1
        w_over = w_bd + Fraction(1, 10)
        q_over_m1 = Fraction(1) + (1 + beta - w_over) + beta
        check(q_over_m1 < 0, f"thm1_neg_over_root_lt_m1({beta})")
        e_prev, e_cur = Fraction(1), Fraction(1)
        for _ in range(150):
            e_next = (1 + beta - w_over) * e_cur - beta * e_prev
            e_prev, e_cur = e_cur, e_next
        check(abs(e_cur) > Fraction(100), f"thm1_neg_over_blowup({beta})")


# ==============================================================================
# Section 2: Theorem 2 — Exact Algebraic Identities, Q_L > 0, & Isotropic Frames
# ==============================================================================

def run_section2_theorem2():
    # 2(a) Exact symbolic verification of Identities (8), (9), (10), (11) over Q[lam, beta, u] (u = omega - 1)
    nvars = 3  # (lam, beta, u) where omega = 1 + u
    ONE = mpoly_const(1, nvars)
    TWO = mpoly_const(2, nvars)
    LAM = mpoly_var(0, nvars)
    B = mpoly_var(1, nvars)
    U = mpoly_var(2, nvars)
    W = mpoly_add(ONE, U)
    Z = mpoly_sub(ONE, LAM)

    Ea = mpoly_sub(mpoly_add(ONE, B), mpoly_mul(W, LAM))
    Ea2 = mpoly_add(
        mpoly_sub(
            mpoly_mul(mpoly_add(ONE, B), mpoly_add(ONE, B)),
            mpoly_mul(TWO, mpoly_mul(mpoly_add(ONE, B), mpoly_mul(W, LAM))),
        ),
        mpoly_mul(mpoly_mul(W, W), LAM),
    )

    def sym_p_bern(Z_poly):
        t1 = mpoly_mul(mpoly_mul(Z_poly, mpoly_add(Z_poly, B)), mpoly_sub(Z_poly, Ea2))
        t2 = mpoly_mul(TWO, mpoly_mul(B, mpoly_mul(Z_poly, mpoly_mul(Ea, Ea))))
        t3 = mpoly_mul(mpoly_mul(B, B), mpoly_add(Z_poly, B))
        return mpoly_sub(mpoly_add(t1, t2), t3)

    # Check Eq. (9): p_Bern(1) == W*LAM*(2*(1-B^2) - W*(1 + B - 2*B*LAM))
    lhs_9 = sym_p_bern(ONE)
    rhs_9 = mpoly_mul(
        mpoly_mul(W, LAM),
        mpoly_sub(
            mpoly_mul(TWO, mpoly_sub(ONE, mpoly_mul(B, B))),
            mpoly_mul(W, mpoly_sub(mpoly_add(ONE, B), mpoly_mul(TWO, mpoly_mul(B, LAM)))),
        ),
    )
    check(lhs_9 == rhs_9, "thm2_symbolic_eq9_pBern_at_1")

    # Check Eq. (10): p_Bern(1 - lam) exact quadratic in u = omega - 1
    lhs_10 = sym_p_bern(Z)
    c2_coeff = mpoly_mul(Z, mpoly_add(Z, mpoly_mul(B, mpoly_sub(ONE, mpoly_mul(TWO, LAM)))))
    c1_coeff = mpoly_mul(TWO, mpoly_mul(B, mpoly_mul(Z, mpoly_add(Z, B))))
    c0_coeff = mpoly_mul(mpoly_mul(B, B), mpoly_add(Z, B))
    quad_u = mpoly_add(
        mpoly_add(mpoly_mul(c2_coeff, mpoly_mul(U, U)), mpoly_mul(c1_coeff, U)),
        c0_coeff,
    )
    rhs_10 = mpoly_mul(mpoly_const(-1, nvars), mpoly_mul(LAM, quad_u))
    check(lhs_10 == rhs_10, "thm2_symbolic_eq10_pBern_at_1mlam")

    # Check Eq. (11): discriminant (c1/2)^2 - c2*c0 == lam*beta^2*(1-lam)*(1-lam+beta)*(beta - (1-lam))
    half_c1 = mpoly_mul(B, mpoly_mul(Z, mpoly_add(Z, B)))
    lhs_11 = mpoly_sub(mpoly_mul(half_c1, half_c1), mpoly_mul(c2_coeff, c0_coeff))
    rhs_11 = mpoly_mul(
        LAM,
        mpoly_mul(
            mpoly_mul(B, B),
            mpoly_mul(Z, mpoly_mul(mpoly_add(Z, B), mpoly_sub(B, Z))),
        ),
    )
    check(lhs_11 == rhs_11, "thm2_symbolic_eq11_discriminant")

    # Check exact p_Bern(beta) == -2*beta^2*omega^2*lam*(1-lam) and p_Bern(-beta) == -2*beta^2*Ea^2
    lhs_pb = sym_p_bern(B)
    rhs_pb = mpoly_mul(mpoly_const(-2, nvars), mpoly_mul(mpoly_mul(B, B), mpoly_mul(mpoly_mul(W, W), mpoly_mul(LAM, Z))))
    check(lhs_pb == rhs_pb, "thm2_symbolic_pBern_at_beta")

    negB = mpoly_mul(mpoly_const(-1, nvars), B)
    lhs_pnb = sym_p_bern(negB)
    rhs_pnb = mpoly_mul(mpoly_const(-2, nvars), mpoly_mul(mpoly_mul(B, B), mpoly_mul(Ea, Ea)))
    check(lhs_pnb == rhs_pnb, "thm2_symbolic_pBern_at_neg_beta")

    # 2(b) & 2(c) Exact rational verification of rho > max{|beta|, 1-lam} and Q_L > 0 across grid
    test_cases = [
        (Fraction(1, 10), Fraction(1), Fraction(1, 5)),
        (Fraction(1, 10), Fraction(1), Fraction(1, 2)),
        (Fraction(1, 10), Fraction(1), Fraction(-1, 2)),
        (Fraction(1, 2), Fraction(1), Fraction(1, 4)),
        (Fraction(1, 2), Fraction(1), Fraction(-1, 2)),  # degenerate Ea == 0 case!
        (Fraction(1, 2), Fraction(3, 2), Fraction(1, 4)),
        (Fraction(3, 4), Fraction(1), Fraction(1, 2)),
        (Fraction(3, 4), Fraction(1), Fraction(-1, 4)),  # degenerate Ea == 0 case!
        (Fraction(3, 4), Fraction(1), Fraction(-1, 2)),
        (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)),
    ]
    for lam, omega, beta in test_cases:
        M3 = bernoulli_m3(omega, beta, lam)
        # Check det(z I - M3) matches bernoulli_charpoly at z = 2
        z_chk = Fraction(2)
        zIM = [[(z_chk if i == j else Fraction(0)) - M3[i][j] for j in range(3)] for i in range(3)]
        check(mat_det(zIM) == bernoulli_charpoly(z_chk, omega, beta, lam), f"thm2_det_match({lam},{omega},{beta})")
        thresh = max(abs(beta), 1 - lam)
        # Isolate root > thresh
        # Note: at Ea == 0 and beta = -(1-lam), p(thresh) == 0, so step slightly above thresh
        lo_start = thresh
        if bernoulli_charpoly(lo_start, omega, beta, lam) == 0:
            lo_start = thresh + Fraction(1, 1000)
        lo_r, hi_r = bisect_sign_change_root_cubic(omega, beta, lam, lo_start, Fraction(20), 60)
        check(lo_r > thresh, f"thm2_rho_gt_max({lam},{omega},{beta})")
        # Certify Q_L > 0 using exact interval lower bound on det(Q_L) = beta^2 * omega^2 * lam*(1-lam) / (rho^2 - beta^2)
        det_QL_lb = (beta * beta * omega * omega * lam * (1 - lam)) / (hi_r * hi_r - beta * beta)
        check(det_QL_lb > 0, f"thm2_detQL_pos({lam},{omega},{beta})")
        # Verify Q_L(1, 1) > 0 at midpoint rho_mid (exact LDL^T of Q_L at exact rho_mid where (rho+b)^2 > rho*Ea^2)
        Ea = 1 + beta - omega * lam
        # Since lo_r <= rho <= hi_r and p_Bern(rho) = 0, verify directly via interval arithmetic:
        # (lo_r + beta)^2 > hi_r * Ea^2 when bracket is tight enough
        check((lo_r + beta) ** 2 > hi_r * Ea * Ea, f"thm2_QL_pd_interval({lam},{omega},{beta})")

    # 2(a) Exact trace collapse on TWO rational non-orthogonal isotropic tight frames!
    # Frame 1: 4-row rational tight frame in R^2: (1,0), (0,1), (3/5, 4/5), (-4/5, 3/5), uniform probs 1/4 -> H = (1/2) I_2
    rows_2d = [
        [Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(1)],
        [Fraction(3, 5), Fraction(4, 5)],
        [Fraction(-4, 5), Fraction(3, 5)],
    ]
    P_2d = [[[r[i] * r[j] for j in range(2)] for i in range(2)] for r in rows_2d]
    probs_2d = [Fraction(1, 4)] * 4
    _, _, _ = validate_projection_system(P_2d, probs_2d)
    H_2d = [[sum(Fraction(1, 4) * P[i][j] for P in P_2d) for j in range(2)] for i in range(2)]
    check(H_2d == [[Fraction(1, 2), Fraction(0)], [Fraction(0), Fraction(1, 2)]], "thm2_frame2d_isotropic")
    # Confirm non-orthogonality
    check(sum(rows_2d[0][k] * rows_2d[2][k] for k in range(2)) == Fraction(3, 5), "thm2_frame2d_nonorthogonal")

    # Frame 2: 4-row rational tetrahedron tight frame in R^3: P_i = (1/3) v_i v_i^T, uniform 1/4 -> H = (1/3) I_3
    verts_3d = [
        [Fraction(1), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(-1), Fraction(-1)],
        [Fraction(-1), Fraction(1), Fraction(-1)],
        [Fraction(-1), Fraction(-1), Fraction(1)],
    ]
    P_3d = [[[v[i] * v[j] / Fraction(3) for j in range(3)] for i in range(3)] for v in verts_3d]
    probs_3d = [Fraction(1, 4)] * 4
    _, _, _ = validate_projection_system(P_3d, probs_3d)
    H_3d = [[sum(Fraction(1, 4) * P[i][j] for P in P_3d) for j in range(3)] for i in range(3)]
    check(
        H_3d == [[Fraction(1, 3) if i == j else Fraction(0) for j in range(3)] for i in range(3)],
        "thm2_frame3d_isotropic",
    )

    # Verify exact entrywise trace collapse t_{k+1} == M_3(omega, beta, lam) * t_k over 6 steps on BOTH frames
    for name, P_f, p_f, lam_f, d_f in [
        ("frame2d", P_2d, probs_2d, Fraction(1, 2), 2),
        ("frame3d", P_3d, probs_3d, Fraction(1, 3), 3),
    ]:
        for omega, beta in [(Fraction(1), Fraction(1, 3)), (Fraction(6, 5), Fraction(-1, 4))]:
            # Non-trivial asymmetric initialization X = u u^T, Y = u v^T, Z = v v^T
            u = [Fraction(i + 1) for i in range(d_f)]
            v = [Fraction(2 * i - 1) for i in range(d_f)]
            X = [[u[i] * u[j] for j in range(d_f)] for i in range(d_f)]
            Y = [[u[i] * v[j] for j in range(d_f)] for i in range(d_f)]
            Z = [[v[i] * v[j] for j in range(d_f)] for i in range(d_f)]
            t_vec = [mat_trace(X), mat_trace(Y), mat_trace(Z)]
            M3 = bernoulli_m3(omega, beta, lam_f)
            for step in range(6):
                X, Y, Z = second_moment_step(P_f, p_f, omega, beta, X, Y, Z)
                t_vec = [sum(M3[r][c] * t_vec[c] for c in range(3)) for r in range(3)]
                check(
                    [mat_trace(X), mat_trace(Y), mat_trace(Z)] == t_vec,
                    f"thm2_trace_collapse_{name}({omega},{beta},k={step})",
                )

    # Verify equal-start vs. spectral-radius separation at unrestricted (omega=0, beta=2):
    # rho(M_3) = 4 (eigenvalue 4), while equal start t_1 = (1, 1, 1)^T stays constant (M_3 * t_1 == t_1)!
    M3_unres = bernoulli_m3(Fraction(0), Fraction(2), Fraction(1, 2))
    check(bernoulli_charpoly(Fraction(4), Fraction(0), Fraction(2), Fraction(1, 2)) == 0, "thm2_unres_w0_b2_eig_4")
    t1_eq = [Fraction(1), Fraction(1), Fraction(1)]
    t2_eq = [sum(M3_unres[r][c] * t1_eq[c] for c in range(3)) for r in range(3)]
    check(t2_eq == t1_eq, "thm2_unres_w0_b2_equal_start_constant")

    # Verify explicit 2-coordinate independent Bernoulli coordinate-inclusion sketch-and-project
    # matching BOTH prescribed endpoints (lam_min^+, lam_max) on A = I_2 (including lam_min + lam_max > 1!)
    P_zero2 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
    P_e1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    P_e2 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(1)]]
    P_I2 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    for lmin_p, lmax_p in [(Fraction(1, 5), Fraction(7, 10)), (Fraction(3, 5), Fraction(4, 5))]:
        projs_bern = [P_zero2, P_e1, P_e2, P_I2]
        probs_bern = [
            (1 - lmin_p) * (1 - lmax_p),
            lmin_p * (1 - lmax_p),
            (1 - lmin_p) * lmax_p,
            lmin_p * lmax_p,
        ]
        _, _, _ = validate_projection_system(projs_bern, probs_bern)
        H_bern = [[sum(p * P[i][j] for p, P in zip(probs_bern, projs_bern, strict=True)) for j in range(2)] for i in range(2)]
        check(
            H_bern == [[lmin_p, Fraction(0)], [Fraction(0), lmax_p]],
            f"thm2_indep_bernoulli_endpoints({lmin_p},{lmax_p})",
        )
        # Verify coordinate-1 second-moment evolution matches M_3(omega, beta, lmin_p)
        X_b = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
        Y_b = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
        Z_b = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
        t_b = [Fraction(1), Fraction(1), Fraction(1)]
        M3_b = bernoulli_m3(Fraction(1), Fraction(1, 3), lmin_p)
        for step in range(4):
            X_b, Y_b, Z_b = second_moment_step(projs_bern, probs_bern, Fraction(1), Fraction(1, 3), X_b, Y_b, Z_b)
            t_b = [sum(M3_b[r][c] * t_b[c] for c in range(3)) for r in range(3)]
            check(
                [X_b[0][0], Y_b[0][0], Z_b[0][0]] == t_b,
                f"thm2_indep_bernoulli_coord1_M3({lmin_p},{lmax_p},k={step})",
            )


# ==============================================================================
# Section 3: Theorem 3 — S_d Reduction, 2D Bernstein Liénard-Chipart, & Asymptotics
# ==============================================================================

def run_section3_theorem3():
    # 3(a) Direct exact rational verification of S_d reduction on rational equiangular matrices (d=2 and d=3)
    # Case 1: d = 2, c = 527/625 > 3/4 with a1 = (24/25, 7/25), a2 = (24/25, -7/25)
    # Wait: in standard symmetric A_c = sqrt(1-c) P_perp + sqrt(1+c) P_par, rows are rotated by 45 deg,
    # and in (e1, e2) basis P_par = e1 e1^T, P_perp = e2 e2^T!
    a1_2 = [Fraction(24, 25), Fraction(7, 25)]
    a2_2 = [Fraction(24, 25), Fraction(-7, 25)]
    P_eq2 = [[[a[i] * a[j] for j in range(2)] for i in range(2)] for a in (a1_2, a2_2)]
    probs_eq2 = [Fraction(1, 2), Fraction(1, 2)]
    c_eq2 = Fraction(527, 625)
    check(sum(a1_2[i] * a2_2[i] for i in range(2)) == c_eq2, "thm3_d2_rational_coherence")
    # Test S_d-invariant state X = x1 P_par + x2 P_perp = diag(x1, x2), Y = diag(y1, y2), Z = diag(z1, z2)
    vec = [Fraction(3), Fraction(2), Fraction(5), Fraction(7), Fraction(-1), Fraction(4)]
    X = [[vec[0], Fraction(0)], [Fraction(0), vec[3]]]
    Y = [[vec[1], Fraction(0)], [Fraction(0), vec[4]]]
    Z = [[vec[2], Fraction(0)], [Fraction(0), vec[5]]]
    w_t, b_t = Fraction(1), Fraction(7, 10)
    M6_d2 = equiangular_m6(2, c_eq2, w_t, b_t)
    for step in range(4):
        X, Y, Z = second_moment_step(P_eq2, probs_eq2, w_t, b_t, X, Y, Z)
        vec = [sum(M6_d2[r][k] * vec[k] for k in range(6)) for r in range(6)]
        check(
            X == [[vec[0], Fraction(0)], [Fraction(0), vec[3]]]
            and Y == [[vec[1], Fraction(0)], [Fraction(0), vec[4]]]
            and Z == [[vec[2], Fraction(0)], [Fraction(0), vec[5]]],
            f"thm3_d2_S2_reduction(k={step})",
        )

    # Case 2: d = 3, c = 8/9 > 3/4! Exact rational A_{8/9} = (1/3) P_perp + (5/3) P_par!
    # P_par = (1/3) J_3, P_perp = I_3 - (1/3) J_3 => A_{8/9} = (1/3) I_3 + (4/9) J_3
    # Rows of A_{8/9}: (7/9, 4/9, 4/9), (4/9, 7/9, 4/9), (4/9, 4/9, 7/9)!
    # Check norm^2 = (49+16+16)/81 = 81/81 = 1, inner product = (28+28+16)/81 = 72/81 = 8/9!
    rows_eq3 = [
        [Fraction(7, 9), Fraction(4, 9), Fraction(4, 9)],
        [Fraction(4, 9), Fraction(7, 9), Fraction(4, 9)],
        [Fraction(4, 9), Fraction(4, 9), Fraction(7, 9)],
    ]
    P_eq3 = [[[r[i] * r[j] for j in range(3)] for i in range(3)] for r in rows_eq3]
    probs_eq3 = [Fraction(1, 3)] * 3
    c_eq3 = Fraction(8, 9)
    _, _, _ = validate_projection_system(P_eq3, probs_eq3)
    check(sum(rows_eq3[0][i] * rows_eq3[1][i] for i in range(3)) == c_eq3, "thm3_d3_rational_coherence")
    P_par3 = [[Fraction(1, 3)] * 3 for _ in range(3)]
    P_perp3 = [[Fraction(2, 3) if i == j else Fraction(-1, 3) for j in range(3)] for i in range(3)]

    def make_sym3(x1, x2):
        return mat_add(mat_scale(x1, P_par3), mat_scale(x2 / Fraction(2), P_perp3))

    vec3 = [Fraction(2), Fraction(1), Fraction(3), Fraction(5), Fraction(-2), Fraction(4)]
    X3, Y3, Z3 = make_sym3(vec3[0], vec3[3]), make_sym3(vec3[1], vec3[4]), make_sym3(vec3[2], vec3[5])
    # Notice at c = 8/9, t = sqrt(1 - c) = 1/3, Theorem 3(b) uses beta = 1 - (5/4)*(1/3) = 7/12!
    # Check omega + 2*beta = 1 + 7/6 = 13/6 > 2 (STRICTLY OUTSIDE UNIVERSAL DIAMOND!)
    b_t3 = Fraction(7, 12)
    check(Fraction(1) + 2 * b_t3 > 2, "thm3_d3_super_universal_outside_diamond")
    M6_d3 = equiangular_m6(3, c_eq3, Fraction(1), b_t3)
    for step in range(4):
        X3, Y3, Z3 = second_moment_step(P_eq3, probs_eq3, Fraction(1), b_t3, X3, Y3, Z3)
        vec3 = [sum(M6_d3[r][k] * vec3[k] for k in range(6)) for r in range(6)]
        check(
            X3 == make_sym3(vec3[0], vec3[3])
            and Y3 == make_sym3(vec3[1], vec3[4])
            and Z3 == make_sym3(vec3[2], vec3[5]),
            f"thm3_d3_S3_reduction(k={step})",
        )

    # Verify exact factored characteristic polynomial (15) == det(z I_6 - M_6) across (d, c, w, b, z)
    for d in [2, 3, 5, 11]:
        for c in [Fraction(0), Fraction(1, 2), Fraction(8, 9)]:
            for w, b, z in [
                (Fraction(1), Fraction(7, 12), Fraction(5, 6)),
                (Fraction(3, 2), Fraction(-1, 3), Fraction(7, 5)),
            ]:
                M6 = equiangular_m6(d, c, w, b)
                zIM = [[(z if i == j else Fraction(0)) - M6[i][j] for j in range(6)] for i in range(6)]
                check(
                    mat_det(zIM) == equiangular_p6_factored(z, d, c, w, b),
                    f"thm3_factored_p6(d={d},c={c},w={w},b={b},z={z})",
                )

    # 3(b) COMPLETE UNSPLIT 2D RATIONAL BERNSTEIN LIÉNARD-CHIPART CERTIFICATION
    # Certifies rho(M_6(d, 1 - t^2, 1, 1 - (5/4)*t)) < 1 - u*t for ALL (t, u) in (0, 1/2] x (0, 1/2]!
    T = [[Fraction(0)], [Fraction(1)]]
    U = [[Fraction(0), Fraction(1)]]
    ONE = [[Fraction(1)]]
    T2 = bpoly_mul(T, T)
    lmin = bpoly_mul(U, T2)
    one_m_L = bpoly_mul(bpoly_sub(ONE, U), T2)
    L = bpoly_sub(ONE, one_m_L)
    b = bpoly_sub(ONE, bpoly_mul([[Fraction(5, 4)]], T))
    rho = bpoly_sub(ONE, bpoly_mul(U, T))

    opb = bpoly_add(ONE, b)
    opb2 = bpoly_mul(opb, opb)
    a1 = bpoly_sub(opb, L)
    a2 = bpoly_sub(opb, lmin)
    m1 = bpoly_add(bpoly_sub(opb2, bpoly_mul([[Fraction(2)]], bpoly_mul(opb, L))), bpoly_mul(L, L))
    m2 = bpoly_add(bpoly_sub(opb2, bpoly_mul([[Fraction(2)]], bpoly_mul(opb, lmin))), bpoly_mul(one_m_L, lmin))
    b2 = bpoly_mul(b, b)
    b3 = bpoly_mul(b2, b)

    def poly_mul_z(P, Q):
        R = [[] for _ in range(len(P) + len(Q) - 1)]
        for i, pi in enumerate(P):
            for j, qj in enumerate(Q):
                R[i + j] = bpoly_add(R[i + j], bpoly_mul(pi, qj))
        return R

    p1 = [
        ONE,
        bpoly_sub(b, m1),
        bpoly_sub(
            bpoly_add(bpoly_mul([[Fraction(-1)]], bpoly_mul(b, m1)), bpoly_mul([[Fraction(2)]], bpoly_mul(b, bpoly_mul(a1, a1)))),
            b2,
        ),
        bpoly_mul([[Fraction(-1)]], b3),
    ]
    p2 = [
        ONE,
        bpoly_sub(b, m2),
        bpoly_sub(
            bpoly_add(bpoly_mul([[Fraction(-1)]], bpoly_mul(b, m2)), bpoly_mul([[Fraction(2)]], bpoly_mul(b, bpoly_mul(a2, a2)))),
            b2,
        ),
        bpoly_mul([[Fraction(-1)]], b3),
    ]
    p_z = poly_mul_z(p1, p2)
    coup = bpoly_mul(bpoly_mul(L, L), bpoly_mul(lmin, one_m_L))
    p_z[2] = bpoly_sub(p_z[2], coup)
    p_z[3] = bpoly_sub(p_z[3], bpoly_mul([[Fraction(2)]], bpoly_mul(b, coup)))
    p_z[4] = bpoly_sub(p_z[4], bpoly_mul(b2, coup))

    # Build q_6(s) = (s - 1)^6 p_6(rho * (s + 1)/(s - 1))
    def poly1d_int_mul(pa, pb):
        r = [0] * (len(pa) + len(pb) - 1)
        for i, x in enumerate(pa):
            for j, y in enumerate(pb):
                r[i + j] += x * y
        return r

    basis_s = []
    for k in range(7):
        v = [1]
        for _ in range(k):
            v = poly1d_int_mul(v, [1, 1])
        for _ in range(6 - k):
            v = poly1d_int_mul(v, [1, -1])
        basis_s.append(v)

    rho_pows = [ONE]
    for _ in range(6):
        rho_pows.append(bpoly_mul(rho_pows[-1], rho))

    q_s = [[] for _ in range(7)]
    for idx in range(7):
        k = 6 - idx
        ck_rk = bpoly_mul(p_z[idx], rho_pows[k])
        for j in range(7):
            if basis_s[k][j] != 0:
                q_s[j] = bpoly_add(q_s[j], bpoly_mul([[Fraction(basis_s[k][j])]], ck_rk))

    a6_p, a5_p, a4_p, a3_p, a2_p, a1_p, a0_p = q_s
    Z0 = []
    D3_p = bpoly_det([[a5_p, a3_p, a1_p], [a6_p, a4_p, a2_p], [Z0, a5_p, a3_p]])
    D5_p = bpoly_det([
        [a5_p, a3_p, a1_p, Z0, Z0],
        [a6_p, a4_p, a2_p, a0_p, Z0],
        [Z0, a5_p, a3_p, a1_p, Z0],
        [Z0, a6_p, a4_p, a2_p, a0_p],
        [Z0, Z0, a5_p, a3_p, a1_p],
    ])

    expected_factors = [
        ("a6", a6_p, 4, 1, 54),
        ("a5", a5_p, 3, 0, 70),
        ("a4", a4_p, 2, 0, 77),
        ("a3", a3_p, 1, 0, 84),
        ("a2", a2_p, 0, 0, 91),
        ("a1", a1_p, 1, 0, 84),
        ("a0", a0_p, 0, 0, 91),
        ("Delta3", D3_p, 6, 0, 532),
        ("Delta5", D5_p, 7, 0, 1302),
    ]
    total_bernstein = 0
    for name, P, exp_mt, exp_mu, exp_tot in expected_factors:
        mt, mu, P_red = bpoly_strip_monomial(P)
        min_b, nonpos, tot = bernstein_2d_min_on_box(P_red, Fraction(1, 2), Fraction(1, 2))
        total_bernstein += tot
        check(
            mt == exp_mt and mu == exp_mu and tot == exp_tot and nonpos == 0 and min_b > 0,
            f"thm3_bernstein_{name}(t^{mt}*u^{mu},tot={tot})",
        )
    check(total_bernstein == 2385, "thm3_total_bernstein_2385")

    # Independent pointwise sanity check of Liénard-Chipart on exact rational d=3, c=8/9 (t=1/3)
    # Plain RK M_2 at d=3, c=8/9: L=25/27, m=1/27, 1-L=2/27 -> (M2)_{2,2} = 1 - 2/27 + 2/729 = 677/729 > 1 - 2/27 = 25/27
    # Theorem 3(b) certifies rho_mRK < 1 - (1/3)/3 = 8/9 = 24/27 < 25/27 < rho_RK!
    # Also verify exact p_6 coefficients at (d=3, c=8/9, w=1, b=7/12) via cayley_lienard_chipart_ok
    # Compute exact scalar poly p_6(z) at d=3, c=8/9, w=1, b=7/12
    def exact_p6_coeffs(d, c, w, b):
        df = Fraction(d)
        Lv = (1 + (df - 1) * c) / df
        mv = (1 - c) / df
        a1v = 1 + b - w * Lv
        a2v = 1 + b - w * mv
        m1v = (1 + b) ** 2 - 2 * w * (1 + b) * Lv + w * w * Lv * Lv
        m2v = (1 + b) ** 2 - 2 * w * (1 + b) * mv + w * w * (1 - Lv) * mv

        def pm1d(pa, pb):
            r = [Fraction(0)] * (len(pa) + len(pb) - 1)
            for i, x in enumerate(pa):
                for j, y in enumerate(pb):
                    r[i + j] += x * y
            return r

        p1c = [Fraction(1), b - m1v, -b * m1v + 2 * b * a1v * a1v - b * b, -(b ** 3)]
        p2c = [Fraction(1), b - m2v, -b * m2v + 2 * b * a2v * a2v - b * b, -(b ** 3)]
        pr = pm1d(p1c, p2c)
        cp = (w ** 4) * Lv * Lv * mv * (1 - Lv)
        pr[2] -= cp
        pr[3] -= 2 * b * cp
        pr[4] -= b * b * cp
        return pr

    cs_d3 = exact_p6_coeffs(3, Fraction(8, 9), Fraction(1), Fraction(7, 12))
    check(cayley_lienard_chipart_ok(cs_d3, Fraction(8, 9)), "thm3_d3_c8_9_cert_rho_lt_8_9")
    # Also verify super-acceleration at d=10, c=99/100 (t=1/10): rho_RK > 1 - 2/1000 = 499/500, while mRK < 1 - 1/100 = 99/100 (5x speedup!)
    cs_d10 = exact_p6_coeffs(10, Fraction(99, 100), Fraction(1), Fraction(7, 8))
    check(cayley_lienard_chipart_ok(cs_d10, Fraction(99, 100)), "thm3_d10_c99_100_5x_speedup")

    # Check exact super-universal cutoff c > 21/25 for omega = 1, beta = 1 - (5/4)*sqrt(1 - c):
    # At c = 3/4 (t = 1/2): omega + 2*beta = 7/4 < 2 (inside diamond)
    # At c = 21/25 (t = 2/5): omega + 2*beta = 2 (on positive-momentum edge)
    # At c = 8/9 (t = 1/3): omega + 2*beta = 13/6 > 2 (strictly outside diamond)
    check(Fraction(1) + 2 * (Fraction(1) - Fraction(5, 4) * Fraction(1, 2)) == Fraction(7, 4), "thm3_cutoff_c_3_4_inside_diamond")
    check(Fraction(1) + 2 * (Fraction(1) - Fraction(5, 4) * Fraction(2, 5)) == Fraction(2), "thm3_cutoff_c_21_25_exact_boundary")
    check(Fraction(1) + 2 * (Fraction(1) - Fraction(5, 4) * Fraction(1, 3)) == Fraction(13, 6), "thm3_cutoff_c_8_9_outside_diamond")

    # Verify exact t = 0 root factorization of p_6(z)|_{t=0} over Q[z, w]:
    # At t = 0 (L = 1, m = 0, beta = 1): p_6(z) == (z - 1)^4 * (z^2 + (2 - (2 - w)^2)*z + 1),
    # and the quadratic discriminant is (2 - (2 - w)^2)^2 - 4 == -w * (2 - w)^2 * (4 - w) < 0 for w in (0, 2)!
    nv_t0 = 2  # (z, w)
    O2 = mpoly_const(1, nv_t0)
    TWO2 = mpoly_const(2, nv_t0)
    FOUR2 = mpoly_const(4, nv_t0)
    zt0, wt0 = mpoly_var(0, nv_t0), mpoly_var(1, nv_t0)
    a1_t0 = mpoly_sub(TWO2, wt0)
    m1_t0 = mpoly_mul(a1_t0, a1_t0)
    zp1_t0 = mpoly_add(zt0, O2)
    p1_t0 = mpoly_sub(
        mpoly_add(
            mpoly_mul(mpoly_mul(zt0, zp1_t0), mpoly_sub(zt0, m1_t0)),
            mpoly_mul(TWO2, mpoly_mul(zt0, m1_t0)),
        ),
        zp1_t0,
    )
    p2_t0 = mpoly_sub(
        mpoly_add(
            mpoly_mul(mpoly_mul(zt0, zp1_t0), mpoly_sub(zt0, FOUR2)),
            mpoly_mul(mpoly_const(8, nv_t0), zt0),
        ),
        zp1_t0,
    )
    p6_t0_actual = mpoly_mul(p1_t0, p2_t0)
    zm1 = mpoly_sub(zt0, O2)
    zm1_2 = mpoly_mul(zm1, zm1)
    zm1_4 = mpoly_mul(zm1_2, zm1_2)
    quad_coeff = mpoly_sub(TWO2, m1_t0)
    quad_t0 = mpoly_add(mpoly_add(mpoly_mul(zt0, zt0), mpoly_mul(quad_coeff, zt0)), O2)
    check(p6_t0_actual == mpoly_mul(zm1_4, quad_t0), "thm3_t0_exact_factorization_z_minus_1_4_times_quad")
    disc_t0 = mpoly_sub(mpoly_mul(quad_coeff, quad_coeff), FOUR2)
    expected_disc_t0 = mpoly_mul(
        mpoly_const(-1, nv_t0),
        mpoly_mul(wt0, mpoly_mul(m1_t0, mpoly_sub(FOUR2, wt0))),
    )
    check(disc_t0 == expected_disc_t0, "thm3_t0_quad_discriminant_strictly_negative_on_0_2")

    # 3(c) Exact symbolic singular perturbation verification over Q[t, g, r, u, w] truncated at t^4!
    # Vars: 0:t, 1:g, 2:r, 3:u, 4:w
    nv = 5
    O5 = mpoly_const(1, nv)
    TWO5 = mpoly_const(2, nv)
    FOUR5 = mpoly_const(4, nv)
    t5, g5, r5, u5, w5 = [mpoly_var(i, nv) for i in range(nv)]
    t2_5 = mpoly_mul(t5, t5, 0, 4)
    lmin5 = mpoly_mul(u5, t2_5, 0, 4)
    omL5 = mpoly_mul(mpoly_sub(O5, u5), t2_5, 0, 4)
    L5 = mpoly_sub(O5, omL5)
    b5 = mpoly_sub(O5, mpoly_mul(g5, t5, 0, 4))
    z5 = mpoly_sub(O5, mpoly_mul(r5, t5, 0, 4))

    def detB_sym(lam_p, m00_p):
        ap = mpoly_sub(mpoly_add(O5, b5), mpoly_mul(w5, lam_p, 0, 4))
        zp_b = mpoly_add(z5, b5)
        t1 = mpoly_mul(mpoly_mul(z5, zp_b, 0, 4), mpoly_sub(z5, m00_p), 0, 4)
        t2 = mpoly_mul(TWO5, mpoly_mul(mpoly_mul(b5, z5, 0, 4), mpoly_mul(ap, ap, 0, 4), 0, 4), 0, 4)
        t3 = mpoly_mul(mpoly_mul(b5, b5, 0, 4), zp_b, 0, 4)
        return mpoly_sub(mpoly_add(t1, t2), t3)

    opb5 = mpoly_add(O5, b5)
    opb5_2 = mpoly_mul(opb5, opb5, 0, 4)
    w2_5 = mpoly_mul(w5, w5, 0, 4)
    m1_5 = mpoly_add(mpoly_sub(opb5_2, mpoly_mul(TWO5, mpoly_mul(w5, mpoly_mul(opb5, L5, 0, 4), 0, 4), 0, 4)), mpoly_mul(w2_5, mpoly_mul(L5, L5, 0, 4), 0, 4))
    m2_5 = mpoly_add(mpoly_sub(opb5_2, mpoly_mul(TWO5, mpoly_mul(w5, mpoly_mul(opb5, lmin5, 0, 4), 0, 4), 0, 4)), mpoly_mul(w2_5, mpoly_mul(omL5, lmin5, 0, 4), 0, 4))
    B1_5 = detB_sym(L5, m1_5)
    B2_5 = detB_sym(lmin5, m2_5)
    w4_5 = mpoly_mul(w2_5, w2_5, 0, 4)
    coup5 = mpoly_mul(
        mpoly_mul(w4_5, mpoly_mul(mpoly_mul(L5, L5, 0, 4), mpoly_mul(lmin5, omL5, 0, 4), 0, 4), 0, 4),
        mpoly_mul(mpoly_mul(z5, z5, 0, 4), mpoly_mul(mpoly_add(z5, b5), mpoly_add(z5, b5), 0, 4), 0, 4),
        0,
        4,
    )
    p6_t4 = mpoly_sub(mpoly_mul(B1_5, B2_5, 0, 4), coup5)

    # Check t^0, t^1, t^2, t^3 coefficients all vanish identically!
    for deg in range(4):
        deg_terms = {k: v for k, v in p6_t4.items() if k[0] == deg}
        check(len(deg_terms) == 0, f"thm3_sing_pert_t^{deg}_vanishes")

    # Check [t^4] == w*(4-w)*(r-g)^2*((r-g)^2 - g^2 + 4*w*u) - 4*w^4*u*(1-u)
    tau5 = mpoly_sub(r5, g5)
    tau2_5 = mpoly_mul(tau5, tau5)
    expected_t4 = mpoly_sub(
        mpoly_mul(
            mpoly_mul(w5, mpoly_sub(FOUR5, w5)),
            mpoly_mul(tau2_5, mpoly_add(mpoly_sub(tau2_5, mpoly_mul(g5, g5)), mpoly_mul(FOUR5, mpoly_mul(w5, u5)))),
        ),
        mpoly_mul(FOUR5, mpoly_mul(w4_5, mpoly_mul(u5, mpoly_sub(O5, u5)))),
    )
    actual_t4 = {tuple([0] + list(k[1:])): v for k, v in p6_t4.items() if k[0] == 4}
    check(actual_t4 == expected_t4, "thm3_sing_pert_exact_biquadratic_eq17")

    # Verify r = 0 specialization: [t^4] det(I - M_6) == 4*w^2*u*((4-w)*g^2 - w^2*(1-u))
    actual_r0 = {k: v for k, v in actual_t4.items() if k[2] == 0}
    expected_r0 = mpoly_mul(
        FOUR5,
        mpoly_mul(
            mpoly_mul(w2_5, u5),
            mpoly_sub(mpoly_mul(mpoly_sub(FOUR5, w5), mpoly_mul(g5, g5)), mpoly_mul(w2_5, mpoly_sub(O5, u5))),
        ),
    )
    check(actual_r0 == expected_r0, "thm3_super_universal_boundary_t4")

    # Verify exact cubic optimality algebra (18):
    # Given g = (T^2 + B) / T^(3/2), r = B / T^(3/2), check T^2 + (A - g^2)*T - B == 0 iff A*T^3 - 3*B*T^2 - B^2 == 0!
    # Multiply by T^2: T^4 + A*T^3 - (T^2 + B)^2 - B*T^2 = A*T^3 - 3*B*T^2 - B^2!
    nv2 = 3  # (T, A, B)
    Tv, Av, Bv = [mpoly_var(i, nv2) for i in range(nv2)]
    T2v = mpoly_mul(Tv, Tv)
    T3v = mpoly_mul(T2v, Tv)
    T4v = mpoly_mul(T2v, T2v)
    lhs_cub = mpoly_sub(mpoly_sub(mpoly_add(T4v, mpoly_mul(Av, T3v)), mpoly_mul(mpoly_add(T2v, Bv), mpoly_add(T2v, Bv))), mpoly_mul(Bv, T2v))
    rhs_cub = mpoly_sub(mpoly_sub(mpoly_mul(Av, T3v), mpoly_mul(mpoly_const(3, nv2), mpoly_mul(Bv, T2v))), mpoly_mul(Bv, Bv))
    check(lhs_cub == rhs_cub, "thm3_exact_cubic_optimum_eq18")

    # Check large-d limit at w = 1: T* = 3*B/A = 1, g* = 1, d*r* = 4/3!
    # At A_lim = 4*w, B_lim = 4*w^3/(4-w): T_lim = 3*w^2/(4-w), (d*r*)^2 = B_lim^2 / T_lim^3 = 16*(4-w)/27 = (4/3)^2*(4-w)/3!
    for w in [Fraction(1, 2), Fraction(1), Fraction(3, 2)]:
        Al = 4 * w
        Bl = 4 * (w ** 3) / (4 - w)
        Tl = 3 * Bl / Al
        C0_sq = (Bl * Bl) / (Tl ** 3)
        check(C0_sq == Fraction(16, 27) * (4 - w), f"thm3_large_d_C0_sq(w={w})")
        if w == 1:
            check(Tl == Fraction(1) and C0_sq == Fraction(16, 9), "thm3_large_d_w1_exact_4_3")


# ==============================================================================
# Section 4: Theorem 4 — Universal First-Order Acceleration & Anisotropy Law
# ==============================================================================

def run_section4_theorem4():
    # 4(a) Exact d = 2 equiangular formula (20): slope == -2*c^2*(1-c^2)/(1+c^2)^2
    pyth_pairs = [
        (Fraction(4, 5), Fraction(3, 5)),    # c = 7/25
        (Fraction(12, 13), Fraction(5, 13)),  # c = 119/169
        (Fraction(24, 25), Fraction(7, 25)),  # c = 527/625
    ]
    # Orthogonal d = 2 (c = 0): dominant eigenspace E_{1/2} is 2-dimensional (span{e1 e1^T, e2 e2^T})
    # in the orthogonal row basis, and the ENTIRE 2x2 Kato perturbation matrix K is identically 0!
    P_orth2 = [
        [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]],
        [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(1)]],
    ]
    M_S0_orth2, _, _ = build_plain_rk_S0_matrix(P_orth2, [Fraction(1, 2), Fraction(1, 2)])
    check(
        M_S0_orth2 == [
            [Fraction(1, 2), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1, 2)],
        ],
        "thm4_d2_orth_2d_dominant_eigenspace",
    )
    E1_orth = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    E2_orth = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(1)]]
    lhs0_1, rhs0_1, _, comm0_1, var0_1 = kato_slope_from_eigenmatrix(
        P_orth2, [Fraction(1, 2), Fraction(1, 2)], E1_orth, Fraction(1, 2)
    )
    lhs0_2, rhs0_2, _, comm0_2, var0_2 = kato_slope_from_eigenmatrix(
        P_orth2, [Fraction(1, 2), Fraction(1, 2)], E2_orth, Fraction(1, 2)
    )
    # Off-diagonal Kato entry K(E1, E2) = (2/rho0) * tr(E1 * S * (rho0*I - S) * E2) == 0
    S_orth = [[Fraction(1, 2), Fraction(0)], [Fraction(0), Fraction(1, 2)]]
    rho0_orth = Fraction(1, 2)
    S_diff_orth = [[(rho0_orth if i == j else Fraction(0)) - S_orth[i][j] for j in range(2)] for i in range(2)]
    k12_orth = (Fraction(2) / rho0_orth) * mat_trace(mat_mul(E1_orth, mat_mul(S_orth, mat_mul(S_diff_orth, E2_orth))))
    check(
        lhs0_1 == 0 and rhs0_1 == 0 and comm0_1 == 0 and var0_1 == 0
        and lhs0_2 == 0 and rhs0_2 == 0 and comm0_2 == 0 and var0_2 == 0
        and k12_orth == 0,
        "thm4_d2_orth_full_2x2_kato_matrix_zero",
    )

    for a, b in pyth_pairs:
        a1 = [a, b]
        a2 = [a, -b]
        P_list = [[[v[i] * v[j] for j in range(2)] for i in range(2)] for v in (a1, a2)]
        probs = [Fraction(1, 2), Fraction(1, 2)]
        c = a * a - b * b
        L = (1 + c) / Fraction(2)
        m = (1 - c) / Fraction(2)
        rho0 = (1 + c * c) / Fraction(2)
        Xstar = [[m, Fraction(0)], [Fraction(0), L]]
        # Verify S_0 is PSD via exact LDL^T of G_diag * M_S0
        M_S0, G_diag, _ = build_plain_rk_S0_matrix(P_list, probs)
        GM = [[G_diag[i] * M_S0[i][j] for j in range(len(G_diag))] for i in range(len(G_diag))]
        _ = ldlt_psd_pivots(GM)
        lhs, rhs, EpS, comm_sq, varS = kato_slope_from_eigenmatrix(P_list, probs, Xstar, rho0)
        closed = -2 * c * c * (1 - c * c) / ((1 + c * c) ** 2)
        check(
            lhs == rhs and lhs == closed and lhs < 0 and comm_sq > 0 and varS > 0,
            f"thm4_d2_equiangular_exact_slope(c={c})",
        )

    # 4(b) Exact d = 3 equiangular c = 8/9: exact rational dominant eigenmatrix X*!
    # At d = 3, c = 8/9: L = 25/27, m = 1/27, 1-L = 2/27.
    # M_2 = [[4/729, 25/729], [50/729, 677/729]]!
    # Wait: check discriminant of M_2: tr = 681/729 = 227/243, det = (4*677 - 25*50)/729^2 = 1458/729^2 = 2/729.
    # Let's pick a d = 3 equiangular c where sqrt(tr^2 - 4*det) is EXACT RATIONAL? Or even better:
    # For d = 2 NON-EQUIANGULAR, NON-UNIFORM rational matrix with exact rational rho_0!
    # Also for d = 3, check that G_diag * M_S0 is PSD and check a rational 3D non-equiangular matrix with exact rational rho_0!
    # Construct a 2D non-uniform 2-row anisotropic matrix where S_0 has exact rational dominant eigenvalue:
    # Actually let's check our d=3 equiangular c = 8/9 M_S0 PSDness + exact rational non-uniform 2D/3D examples!
    rows_eq3 = [
        [Fraction(7, 9), Fraction(4, 9), Fraction(4, 9)],
        [Fraction(4, 9), Fraction(7, 9), Fraction(4, 9)],
        [Fraction(4, 9), Fraction(4, 9), Fraction(7, 9)],
    ]
    P_eq3 = [[[r[i] * r[j] for j in range(3)] for i in range(3)] for r in rows_eq3]
    M_S0_3, G_3, _ = build_plain_rk_S0_matrix(P_eq3, [Fraction(1, 3)] * 3)
    GM_3 = [[G_3[i] * M_S0_3[i][j] for j in range(6)] for i in range(6)]
    pivs_s0_3 = ldlt_psd_pivots(GM_3)
    check(all(p >= 0 for p in pivs_s0_3), "thm4_d3_S0_psd")

    # Exact rational 3D irreducible anisotropic matrix with EXACT RATIONAL rho_0!
    # Take 3D system: rows a1=(1,0,0), a2=(4/5,3/5,0), a3=(4/5,-3/5,0) -> wait, rank 2.
    # To get rank 3 irreducible with EXACT RATIONAL rho_0:
    # Take 2D a1=(4/5, 3/5), a2=(4/5, -3/5) (rho_0 = 337/625) embedded? No, that's reducible!
    # Take 3D 4-row anisotropic system where P_1..P_4 are rational and check exact rational rho_0 OR
    # construct a 2D 3-row NON-EQUIANGULAR irreducible anisotropic system with exact rational rho_0!
    # Consider 2D 3-row system: a1=(1,0) prob p1, a2=(3/5, 4/5) prob p2, a3=(3/5, -4/5) prob p2 (p1 + 2*p2 = 1)!
    # By reflection symmetry (x,y)->(x,-y), S_0 decouples diag(x1, x2) from off-diag!
    # On diag(x1, x2):
    #   Q1 = diag(0, 1) -> Q1 X Q1 = diag(0, x2)
    #   Q2, Q3 have rows (4/5, -3/5), (4/5, 3/5) -> Q2 X Q2 + Q3 X Q3 has diag entries:
    #     row 1: 2 * ((16/25)^2 x1 + (12/25)^2 x2) = 2/625 * (256 x1 + 144 x2)
    #     row 2: 2 * ((12/25)^2 x1 + (9/25)^2 x2)  = 2/625 * (144 x1 + 81 x2)
    #   So M_diag = [[2*p2*256/625, 2*p2*144/625], [2*p2*144/625, p1 + 2*p2*81/625]]!
    # Choose p1 = 1/5, p2 = 2/5 (so 2*p2 = 4/5):
    # Wait: pick p1, p2 so (a - d)^2 + 4*b^2 is a perfect square!
    # Let r = 2*p2 in (0, 1), p1 = 1 - r:
    #   a = 256/625 * r, b = 144/625 * r, d = 1 - r + 81/625 * r = 1 - 544/625 * r.
    #   Notice a - d = 800/625 * r - 1 = (32/25)*r - 1, 2b = 288/625 * r!
    #   Set 25*(a - d) = 32r - 25, 25*(2b) = 288r/25 -> multiply by 625:
    #   X_diff = 800*r - 625, Y_diff = 288*r!
    #   We want (800*r - 625)^2 + (288*r)^2 = square!
    #   Try r = 25/48: 800*25/48 - 625 = 1250/3 - 625 = -625/3; 288*25/48 = 150 = 450/3! Not pyth.
    #   Parametrize (800r - 625) / (288r) = (u^2 - v^2) / (2uv) => 800 - 625/r = 144*(u^2-v^2)/(uv)!
    #   Try u=4, v=3: (u^2-v^2)/(2uv) = 7/24 => 800 - 625/r = 288*(7/24) = 84 => 625/r = 716 => r = 625/716 in (0,1)!!
    #   CHECK THAT! At r = 625/716 (p2 = 625/1432, p1 = 91/716):
    #     800r - 625 = 625*(800 - 716)/716 = 625*84/716
    #     288r = 625*288/716
    #     Ratio 84 : 288 = 7 : 24 => 7^2 + 24^2 = 25^2!!
    #     HYPOTENUSE = 625*300/716!! EXACT RATIONAL RHO_0!!
    r_3 = Fraction(625, 716)
    p1_3 = 1 - r_3  # 91/716
    p2_3 = r_3 / Fraction(2)  # 625/1432
    rows_2d3 = [
        [Fraction(1), Fraction(0)],
        [Fraction(3, 5), Fraction(4, 5)],
        [Fraction(3, 5), Fraction(-4, 5)],
    ]
    P_2d3 = [[[v[i] * v[j] for j in range(2)] for i in range(2)] for v in rows_2d3]
    probs_2d3 = [p1_3, p2_3, p2_3]
    M_S0_2d3, G_2d3, _ = build_plain_rk_S0_matrix(P_2d3, probs_2d3)
    GM_2d3 = [[G_2d3[i] * M_S0_2d3[i][j] for j in range(3)] for i in range(3)]
    _ = ldlt_psd_pivots(GM_2d3)
    # Exact diagonal 2x2 block of S_0:
    a_d = Fraction(256, 716)
    b_d = Fraction(144, 716)
    d_d = p1_3 + Fraction(81, 716)  # 172/716
    # trace = (256+172)/716 = 428/716; diff = 84/716; 2b = 288/716; hypot = 300/716!
    # rho0 = (428 + 300) / (2*716) = 364/716 = 91/179!
    rho0_2d3 = Fraction(91, 179)
    # Eigenvector (x1, x2) satisfies (a_d - rho0)*x1 + b_d*x2 = 0:
    # a_d - rho0 = (256 - 364)/716 = -108/716; b_d = 144/716 => -108 x1 + 144 x2 = 0 => (x1, x2) = (4, 3)!
    Xstar_2d3 = [[Fraction(4), Fraction(0)], [Fraction(0), Fraction(3)]]
    # Also verify off-diagonal eigenvalue of M_S0_2d3 is strictly < rho0_2d3!
    # M_S0_2d3[1][1] is the off-diagonal eigenvalue (since reflection decouples it)
    check(M_S0_2d3[1][1] < rho0_2d3 and M_S0_2d3[1][0] == 0 and M_S0_2d3[1][2] == 0, "thm4_2d3_offdiag_subdominant")
    lhs_2d3, rhs_2d3, _, comm_2d3, var_2d3 = kato_slope_from_eigenmatrix(P_2d3, probs_2d3, Xstar_2d3, rho0_2d3)
    check(
        lhs_2d3 == rhs_2d3 and lhs_2d3 < 0 and comm_2d3 > 0 and var_2d3 > 0,
        "thm4_2d3_nonuniform_strict_neg_slope",
    )

    # Verify BOTH isotropic non-orthogonal tight frames have EXACT ZERO Kato slope K(I, I) == 0!
    rows_2d = [
        [Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(1)],
        [Fraction(3, 5), Fraction(4, 5)],
        [Fraction(-4, 5), Fraction(3, 5)],
    ]
    P_2d = [[[r[i] * r[j] for j in range(2)] for i in range(2)] for r in rows_2d]
    I2 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    l2, r2, _, c2, v2 = kato_slope_from_eigenmatrix(P_2d, [Fraction(1, 4)] * 4, I2, Fraction(1, 2))
    check(l2 == 0 and r2 == 0 and c2 == 0 and v2 == 0, "thm4_frame2d_isotropic_zero_slope")

    verts_3d = [
        [Fraction(1), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(-1), Fraction(-1)],
        [Fraction(-1), Fraction(1), Fraction(-1)],
        [Fraction(-1), Fraction(-1), Fraction(1)],
    ]
    P_3d = [[[v[i] * v[j] / Fraction(3) for j in range(3)] for i in range(3)] for v in verts_3d]
    I3 = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    l3, r3, _, c3, v3 = kato_slope_from_eigenmatrix(P_3d, [Fraction(1, 4)] * 4, I3, Fraction(2, 3))
    check(l3 == 0 and r3 == 0 and c3 == 0 and v3 == 0, "thm4_frame3d_isotropic_zero_slope")

    # Verify ACTUAL strict L2 beat rho_L2(1, beta) < rho_0 on d = 2, c = 7/25 (even low coherence!)
    # At d = 2, c = 7/25: rho_0 = (1 + 49/625)/2 = 337/625 = 0.5392!
    # Slope = -2*(49/625)*(576/625) / (674/625)^2 = -56448 / 454276 < 0.
    # Certify at beta = 1/20 that ALL roots of p_6 have |z| < 337/625 = rho_0!
    df = Fraction(2)
    c_low = Fraction(7, 25)
    b_small = Fraction(1, 20)
    Lv = (1 + c_low) / df
    mv = (1 - c_low) / df
    a1v = 1 + b_small - Lv
    a2v = 1 + b_small - mv
    m1v = (1 + b_small) ** 2 - 2 * (1 + b_small) * Lv + Lv * Lv
    m2v = (1 + b_small) ** 2 - 2 * (1 + b_small) * mv + (1 - Lv) * mv

    def pm1d(pa, pb):
        r = [Fraction(0)] * (len(pa) + len(pb) - 1)
        for i, x in enumerate(pa):
            for j, y in enumerate(pb):
                r[i + j] += x * y
        return r

    p1c = [Fraction(1), b_small - m1v, -b_small * m1v + 2 * b_small * a1v * a1v - b_small * b_small, -(b_small ** 3)]
    p2c = [Fraction(1), b_small - m2v, -b_small * m2v + 2 * b_small * a2v * a2v - b_small * b_small, -(b_small ** 3)]
    pr = pm1d(p1c, p2c)
    cp = Lv * Lv * mv * (1 - Lv)
    pr[2] -= cp
    pr[3] -= 2 * b_small * cp
    pr[4] -= b_small * b_small * cp
    check(cayley_lienard_chipart_ok(pr, Fraction(337, 625)), "thm4_d2_low_coherence_strict_L2_beat")


def main():
    run_section0_negative_controls()
    run_section1_theorem1()
    run_section2_theorem2()
    run_section3_theorem3()
    run_section4_theorem4()
    print(f"VERIFICATION SUMMARY: {_CHECKS_PASSED} passed, {_CHECKS_FAILED} failed")
    if _CHECKS_FAILED != 0 or _CHECKS_PASSED == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
