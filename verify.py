"""Exact rational machine verification for Chambolle-Pock small-theta frontiers.

Pure Python 3 standard library only (`fractions.Fraction` and `math.comb`).
Zero floating-point or complex arithmetic, zero `assert` statements; runs cleanly
under `python3 -I -O verify.py`.
"""

from fractions import Fraction
from math import comb


# ---------------------------------------------------------------------------
# Fail-closed scalar, polynomial, matrix, and Bernstein primitives
# ---------------------------------------------------------------------------

_CHECKS_PASSED = 0


def check(condition, label):
    """Fail-closed verifier assertion that remains active under -O."""
    global _CHECKS_PASSED
    if not isinstance(condition, bool):
        raise TypeError(f"check condition must be bool for {label!r}, got {type(condition).__name__}")
    if not condition:
        raise RuntimeError(f"VERIFICATION FAILED: {label}")
    _CHECKS_PASSED += 1


def expect_raises(exc_types, fn, label):
    """Negative-control helper verifying that invalid input raises."""
    raised = False
    try:
        fn()
    except exc_types:
        raised = True
    check(raised, f"neg:{label}")


def to_frac(x):
    """Strictly convert int or Fraction to Fraction; reject bool, str, None, etc."""
    if isinstance(x, bool):
        raise TypeError("bool is not a valid rational scalar")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"unsupported scalar type: {type(x).__name__}")


def check_poly(p):
    """Validate and normalize a univariate polynomial over Q."""
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise ValueError("polynomial must be a non-empty sequence")
    out = [to_frac(c) for c in p]
    while len(out) > 1 and out[-1] == Fraction(0, 1):
        out.pop()
    return out


def p_add(a, b):
    pa = check_poly(a)
    pb = check_poly(b)
    n = max(len(pa), len(pb))
    res = [Fraction(0, 1)] * n
    for i, x in enumerate(pa):
        res[i] += x
    for i, x in enumerate(pb):
        res[i] += x
    return check_poly(res)


def p_sub(a, b):
    pa = check_poly(a)
    pb = check_poly(b)
    n = max(len(pa), len(pb))
    res = [Fraction(0, 1)] * n
    for i, x in enumerate(pa):
        res[i] += x
    for i, x in enumerate(pb):
        res[i] -= x
    return check_poly(res)


def p_mul(a, b):
    pa = check_poly(a)
    pb = check_poly(b)
    res = [Fraction(0, 1)] * (len(pa) + len(pb) - 1)
    for i, ai in enumerate(pa):
        if ai == Fraction(0, 1):
            continue
        for j, bj in enumerate(pb):
            if bj == Fraction(0, 1):
                continue
            res[i + j] += ai * bj
    return check_poly(res)


def p_scale(a, c):
    pa = check_poly(a)
    sc = to_frac(c)
    return check_poly([x * sc for x in pa])


def p_eval(a, x):
    pa = check_poly(a)
    xv = to_frac(x)
    val = Fraction(0, 1)
    for c in reversed(pa):
        val = val * xv + c
    return val


def p_divmod(a, b):
    pa = check_poly(a)
    pb = check_poly(b)
    if pb == [Fraction(0, 1)]:
        raise ZeroDivisionError("polynomial division by zero")
    da = len(pa) - 1
    db = len(pb) - 1
    if da < db:
        return [Fraction(0, 1)], pa
    rem = list(pa)
    q = [Fraction(0, 1)] * (da - db + 1)
    lb = pb[-1]
    for i in range(da - db, -1, -1):
        coeff = rem[i + db] / lb
        q[i] = coeff
        if coeff != Fraction(0, 1):
            for j in range(db + 1):
                rem[i + j] -= coeff * pb[j]
    return check_poly(q), check_poly(rem)


def p_exact_div(a, b):
    q, rem = p_divmod(a, b)
    if rem != [Fraction(0, 1)]:
        raise ValueError(f"exact polynomial division failed with remainder {rem}")
    return q


def check_square_poly_mat(M):
    """Validate square matrix of polynomials before any fast path."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError("matrix must be non-empty")
    n = len(M)
    out = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("matrix must be square and non-ragged")
        out.append([check_poly(entry) for entry in row])
    return out


def p_det(M):
    """Exact polynomial determinant via division-free Bareiss elimination."""
    A = check_square_poly_mat(M)
    n = len(A)
    if n == 1:
        return A[0][0]
    prev_piv = [Fraction(1, 1)]
    sign = Fraction(1, 1)
    for k in range(n - 1):
        piv_row = None
        for r in range(k, n):
            if A[r][k] != [Fraction(0, 1)]:
                piv_row = r
                break
        if piv_row is None:
            return [Fraction(0, 1)]
        if piv_row != k:
            A[k], A[piv_row] = A[piv_row], A[k]
            sign = -sign
        piv = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = p_sub(p_mul(piv, A[i][j]), p_mul(A[i][k], A[k][j]))
                A[i][j] = p_exact_div(num, prev_piv)
        prev_piv = piv
    return p_scale(A[n - 1][n - 1], sign)


def check_square_frac_mat(M):
    """Validate square matrix of rational scalars before any fast path."""
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError("scalar matrix must be non-empty")
    n = len(M)
    out = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("scalar matrix must be square and non-ragged")
        out.append([to_frac(entry) for entry in row])
    return out


def det_frac(M):
    """Exact determinant of a rational matrix via Bareiss elimination."""
    A = check_square_frac_mat(M)
    n = len(A)
    if n == 1:
        return A[0][0]
    prev = Fraction(1, 1)
    sign = Fraction(1, 1)
    for k in range(n - 1):
        piv = None
        for r in range(k, n):
            if A[r][k] != Fraction(0, 1):
                piv = r
                break
        if piv is None:
            return Fraction(0, 1)
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[k][k] * A[i][j] - A[i][k] * A[k][j]) / prev
        prev = A[k][k]
    return sign * A[n - 1][n - 1]


def to_bernstein(p, a, b):
    """Convert p(t) on [a, b] (a < b) to exact Bernstein coefficients on u in [0, 1]."""
    pa = check_poly(p)
    fa = to_frac(a)
    fb = to_frac(b)
    if fa >= fb:
        raise ValueError("Bernstein interval requires a < b")
    d = len(pa) - 1
    u_poly = [fa, fb - fa]
    q = [Fraction(0, 1)]
    u_pow = [Fraction(1, 1)]
    for c in pa:
        q = p_add(q, p_scale(u_pow, c))
        u_pow = p_mul(u_pow, u_poly)
    while len(q) < d + 1:
        q.append(Fraction(0, 1))
    coeffs = []
    for k in range(d + 1):
        s = Fraction(0, 1)
        for j in range(k + 1):
            s += q[j] * Fraction(comb(k, j), comb(d, j))
        coeffs.append(s)
    return coeffs


def bernstein_split(B):
    """Exact de Casteljau midpoint subdivision of a Bernstein coefficient list."""
    if not isinstance(B, (list, tuple)) or len(B) == 0:
        raise ValueError("Bernstein coefficient list must be non-empty")
    cur = [to_frac(c) for c in B]
    d = len(cur) - 1
    half = Fraction(1, 2)
    tri = [cur]
    for r in range(1, d + 1):
        prev = tri[-1]
        tri.append([(prev[i] + prev[i + 1]) * half for i in range(d + 1 - r)])
    left = [tri[r][0] for r in range(d + 1)]
    right = [tri[d - r][r] for r in range(d + 1)]
    return left, right


def certify_positive_on(p, a, b, strict=True, max_splits=256):
    """Certify p(t) > 0 (or >= 0) for all t in [a, b] via exact Bernstein subdivision."""
    if not isinstance(strict, bool):
        raise TypeError("strict must be bool")
    if isinstance(max_splits, bool) or not isinstance(max_splits, int) or max_splits < 0:
        raise ValueError("max_splits must be a non-negative integer")
    B0 = to_bernstein(p, a, b)
    stack = [B0]
    splits = 0
    while stack:
        B = stack.pop()
        mn = min(B)
        if (strict and mn > Fraction(0, 1)) or (not strict and mn >= Fraction(0, 1)):
            continue
        if (strict and (B[0] <= Fraction(0, 1) or B[-1] <= Fraction(0, 1))) or (
            not strict and (B[0] < Fraction(0, 1) or B[-1] < Fraction(0, 1))
        ):
            return False, splits + 1
        if splits >= max_splits:
            return False, splits + 1
        left, right = bernstein_split(B)
        stack.append(right)
        stack.append(left)
        splits += 1
    return True, splits + 1


def lin_interp(va, vb, a, b):
    """Exact linear polynomial interpolating (a, va) and (b, vb)."""
    fa = to_frac(a)
    fb = to_frac(b)
    if fa >= fb:
        raise ValueError("interpolation requires a < b")
    fva = to_frac(va)
    fvb = to_frac(vb)
    slope = (fvb - fva) / (fb - fa)
    return check_poly([fva - slope * fa, slope])


# ---------------------------------------------------------------------------
# Polynomial matrix & vector builders
# ---------------------------------------------------------------------------

ZERO = [Fraction(0, 1)]
ONE = [Fraction(1, 1)]
NEG_ONE = [Fraction(-1, 1)]
T_POLY = [Fraction(0, 1), Fraction(1, 1)]


def vec_n(n, entries):
    v = [ZERO] * n
    for k, val in entries.items():
        v[k] = check_poly(val)
    return v


def v_add(u, v):
    return [p_add(a, b) for a, b in zip(u, v, strict=True)]


def v_sub(u, v):
    return [p_sub(a, b) for a, b in zip(u, v, strict=True)]


def sym_inner_mat(u, v):
    """Symmetric matrix M representing 2*<u, v> = z^T M z."""
    n = len(u)
    if len(v) != n:
        raise ValueError("vector length mismatch in sym_inner_mat")
    return [[p_add(p_mul(u[i], v[j]), p_mul(v[i], u[j])) for j in range(n)] for i in range(n)]


def mat_zero(n):
    return [[ZERO for _ in range(n)] for _ in range(n)]


def mat_add(A, B, scale=None):
    Am = check_square_poly_mat(A)
    Bm = check_square_poly_mat(B)
    n = len(Am)
    if len(Bm) != n:
        raise ValueError("matrix dimension mismatch")
    sc = None if scale is None else check_poly(scale)
    res = mat_zero(n)
    for i in range(n):
        for j in range(n):
            bij = Bm[i][j] if sc is None else p_mul(sc, Bm[i][j])
            res[i][j] = p_add(Am[i][j], bij)
    return res


def mat_congruence(W, cols_list):
    """Exact Q^T W Q where cols_list gives columns of integer matrix Q."""
    Wm = check_square_poly_mat(W)
    n = len(Wm)
    m = len(cols_list)
    res = mat_zero(m)
    for a in range(m):
        if len(cols_list[a]) != n:
            raise ValueError("congruence basis column length mismatch")
        for b in range(m):
            s = ZERO
            for i in range(n):
                ci = to_frac(cols_list[a][i])
                if ci == Fraction(0, 1):
                    continue
                for j in range(n):
                    cj = to_frac(cols_list[b][j])
                    if cj == Fraction(0, 1):
                        continue
                    s = p_add(s, p_scale(Wm[i][j], ci * cj))
            res[a][b] = s
    return res


def leading_minors_positive(M, a, b, label):
    """Certify every leading principal minor of polynomial matrix M is > 0 on [a, b]."""
    Mm = check_square_poly_mat(M)
    n = len(Mm)
    max_sub = 0
    for k in range(1, n + 1):
        sub = [[Mm[i][j] for j in range(k)] for i in range(k)]
        dp = p_det(sub)
        ok, subints = certify_positive_on(dp, a, b, strict=True)
        check(ok, f"{label} minor {k}x{k} > 0 on [{a}, {b}]")
        if subints > max_sub:
            max_sub = subints
    return max_sub


# ---------------------------------------------------------------------------
# Exact Q(sqrt(3)) field and C over Q(sqrt(3)) arithmetic for Theorem 3
# ---------------------------------------------------------------------------

def q3_make(a, b=0):
    return (to_frac(a), to_frac(b))


def q3_add(x, y):
    return (to_frac(x[0]) + to_frac(y[0]), to_frac(x[1]) + to_frac(y[1]))


def q3_sub(x, y):
    return (to_frac(x[0]) - to_frac(y[0]), to_frac(x[1]) - to_frac(y[1]))


def q3_mul(x, y):
    x0, x1 = to_frac(x[0]), to_frac(x[1])
    y0, y1 = to_frac(y[0]), to_frac(y[1])
    return (x0 * y0 + Fraction(3, 1) * x1 * y1, x0 * y1 + x1 * y0)


def q3_gt0(x):
    a, b = to_frac(x[0]), to_frac(x[1])
    zero_f = Fraction(0, 1)
    if a >= zero_f and b >= zero_f:
        return a > zero_f or b > zero_f
    if a <= zero_f and b <= zero_f:
        return False
    if a > zero_f:
        return a * a > Fraction(3, 1) * b * b
    return Fraction(3, 1) * b * b > a * a


def q3_le0(x):
    return not q3_gt0(x)


def q3_max(x, y):
    return x if q3_gt0(q3_sub(x, y)) else y


def c_add(z, w):
    return (q3_add(z[0], w[0]), q3_add(z[1], w[1]))


def c_sub(z, w):
    return (q3_sub(z[0], w[0]), q3_sub(z[1], w[1]))


def c_mul(z, w):
    return (
        q3_sub(q3_mul(z[0], w[0]), q3_mul(z[1], w[1])),
        q3_add(q3_mul(z[0], w[1]), q3_mul(z[1], w[0])),
    )


def c_dot(z, w):
    return q3_add(q3_mul(z[0], w[0]), q3_mul(z[1], w[1]))


def c_scale(c, z):
    return (q3_mul(c, z[0]), q3_mul(c, z[1]))


# ---------------------------------------------------------------------------
# Section 0: Fail-closed validation & negative controls
# ---------------------------------------------------------------------------

def run_section_0():
    # Reject invalid scalar types (bool, str, None, non-int/non-Fraction)
    expect_raises(TypeError, lambda: to_frac(True), "reject bool")
    expect_raises(TypeError, lambda: to_frac("1/2"), "reject str")
    expect_raises(TypeError, lambda: to_frac(None), "reject None")
    expect_raises(TypeError, lambda: to_frac(object()), "reject arbitrary object")
    expect_raises(TypeError, lambda: to_frac((1, 2)), "reject tuple")
    expect_raises(ValueError, lambda: check_poly([]), "reject empty poly")
    expect_raises(ZeroDivisionError, lambda: p_divmod(ONE, ZERO), "reject poly div by zero")
    expect_raises(ValueError, lambda: p_exact_div([Fraction(1, 1), Fraction(1, 1)], [Fraction(2, 1), Fraction(1, 1)]), "reject inexact poly div")
    expect_raises(ValueError, lambda: p_det([[ONE], [ONE, ZERO]]), "reject ragged poly mat")
    expect_raises(ValueError, lambda: det_frac([[Fraction(1, 1)], [Fraction(1, 1), Fraction(0, 1)]]), "reject ragged frac mat")
    expect_raises(ValueError, lambda: to_bernstein(ONE, Fraction(1, 2), Fraction(1, 2)), "reject degenerate interval")
    expect_raises(ValueError, lambda: to_bernstein(ONE, Fraction(1, 2), Fraction(1, 3)), "reject reversed interval")
    expect_raises(ValueError, lambda: certify_positive_on(ONE, Fraction(0, 1), Fraction(1, 1), max_splits=-1), "reject negative max_splits")
    expect_raises(TypeError, lambda: certify_positive_on(ONE, Fraction(0, 1), Fraction(1, 1), strict=1), "reject non-bool strict")

    # Negative controls on Bernstein certification:
    # (1) Polynomial with interior zero (t - 1/2)^2 on [0, 1] must fail strict positivity, pass non-strict
    p_touch = [Fraction(1, 4), Fraction(-1, 1), Fraction(1, 1)]
    ok_strict, _ = certify_positive_on(p_touch, Fraction(0, 1), Fraction(1, 1), strict=True, max_splits=16)
    ok_nonstrict, _ = certify_positive_on(p_touch, Fraction(0, 1), Fraction(1, 1), strict=False, max_splits=16)
    check(not ok_strict, "neg: (t-1/2)^2 fails strict positivity on [0,1]")
    check(ok_nonstrict, "neg: (t-1/2)^2 passes non-strict positivity on [0,1]")
    # (2) Polynomial dipping below zero at t = 1/2: (t - 1/2)^2 - 1/100 must fail BOTH
    p_neg = [Fraction(24, 100), Fraction(-1, 1), Fraction(1, 1)]
    ok_neg_strict, _ = certify_positive_on(p_neg, Fraction(0, 1), Fraction(1, 1), strict=True, max_splits=64)
    ok_neg_nonstrict, _ = certify_positive_on(p_neg, Fraction(0, 1), Fraction(1, 1), strict=False, max_splits=64)
    check(not ok_neg_strict, "neg: (t-1/2)^2 - 1/100 fails strict positivity on [0,1]")
    check(not ok_neg_nonstrict, "neg: (t-1/2)^2 - 1/100 fails non-negativity on [0,1]")
    print("[Section 0] Fail-closed input validation and negative controls PASSED.")


# ---------------------------------------------------------------------------
# Section 1: Lemma 2.1 (h=0) & Theorem 1 (h=0 on [3/7, 1/2])
# ---------------------------------------------------------------------------

def build_h0_system(S_sub, R_D, mult_D):
    """Raw 6D [x0, dx1, dx2, y0, dy1, dy2] anchor elimination for h=0."""
    Sd = mat_add(mat_zero(6), S_sub, mult_D)
    S1d = [
        [p_scale(Sd[0][1], Fraction(-1, 1)), p_scale(Sd[0][4], Fraction(-1, 1))],
        [p_scale(Sd[3][1], Fraction(-1, 1)), p_scale(Sd[3][4], Fraction(-1, 1))],
    ]
    S2d = [
        [p_scale(Sd[0][2], Fraction(-1, 1)), p_scale(Sd[0][5], Fraction(-1, 1))],
        [p_scale(Sd[3][2], Fraction(-1, 1)), p_scale(Sd[3][5], Fraction(-1, 1))],
    ]
    N1d = S2d
    Md = [[p_add(S1d[i][j], S2d[i][j]) for j in range(2)] for i in range(2)]
    V0 = mat_zero(6)
    V1 = mat_zero(6)
    z0 = [0, 3]
    d1 = [1, 4]
    d2 = [2, 5]
    z1 = [[0, 1], [3, 4]]
    for i in range(2):
        for j in range(2):
            V0[z0[i]][z0[j]] = p_add(V0[z0[i]][z0[j]], Md[i][j])
            V0[z0[i]][d1[j]] = p_add(V0[z0[i]][d1[j]], N1d[i][j])
            V0[d1[j]][z0[i]] = p_add(V0[d1[j]][z0[i]], N1d[i][j])
            V0[d1[i]][d1[j]] = p_add(V0[d1[i]][d1[j]], R_D[i][j])
            V1[d2[i]][d2[j]] = p_add(V1[d2[i]][d2[j]], R_D[i][j])
            for a in z1[i]:
                for b in z1[j]:
                    V1[a][b] = p_add(V1[a][b], Md[i][j])
                V1[a][d2[j]] = p_add(V1[a][d2[j]], N1d[i][j])
                V1[d2[j]][a] = p_add(V1[d2[j]][a], N1d[i][j])
    Diff = mat_add(mat_add(V0, V1, NEG_ONE), Sd, NEG_ONE)
    idx4 = [1, 2, 4, 5]
    W1 = [[Diff[i][j] for j in idx4] for i in idx4]
    return Md, N1d, V0, Diff, W1


def run_section_1():
    p12t = [Fraction(1, 1), Fraction(2, 1)]
    inv_beta = [Fraction(1, 4), Fraction(1, 2)]

    X6 = [vec_n(6, {0: ONE}), vec_n(6, {0: ONE, 1: ONE}), vec_n(6, {0: ONE, 1: ONE, 2: ONE})]
    Y6 = [vec_n(6, {3: ONE}), vec_n(6, {3: ONE, 4: ONE}), vec_n(6, {3: ONE, 4: ONE, 5: ONE})]
    U6 = [None, v_sub(vec_n(6, {1: NEG_ONE}), Y6[0]), v_sub(vec_n(6, {2: NEG_ONE}), Y6[1])]
    V6 = [
        None,
        v_add(v_add(vec_n(6, {4: NEG_ONE}), X6[1]), vec_n(6, {1: T_POLY})),
        v_add(v_add(vec_n(6, {5: NEG_ONE}), X6[2]), vec_n(6, {2: T_POLY})),
    ]

    a1, a2 = [Fraction(1, 2)], [Fraction(1, 2)]
    b1, b2 = [Fraction(5, 6)], [Fraction(1, 6)]
    c12 = [Fraction(1, 2), Fraction(1, 6)]
    m_p = [Fraction(-1, 3), Fraction(7, 6)]
    d12 = [Fraction(1, 6)]

    # Lemma 2.1 conservation check: c12 - m_p + d12 == 1 - t
    check(p_add(p_sub(c12, m_p), d12) == [Fraction(1, 1), Fraction(-1, 1)], "Thm1 conservation law")

    S_h0 = mat_zero(6)
    S_h0 = mat_add(S_h0, sym_inner_mat(U6[1], X6[1]), a1)
    S_h0 = mat_add(S_h0, sym_inner_mat(U6[2], X6[2]), a2)
    S_h0 = mat_add(S_h0, sym_inner_mat(V6[1], Y6[1]), b1)
    S_h0 = mat_add(S_h0, sym_inner_mat(V6[2], Y6[2]), b2)
    S_h0 = mat_add(S_h0, sym_inner_mat(U6[1], v_sub(X6[1], X6[2])), c12)
    S_h0 = mat_add(S_h0, sym_inner_mat(U6[2], v_sub(X6[2], X6[1])), m_p)
    S_h0 = mat_add(S_h0, sym_inner_mat(V6[1], v_sub(Y6[1], Y6[2])), d12)

    rxx_D = p_mul([Fraction(-3, 10), Fraction(11, 6)], p12t)
    rxy_D = p_mul([Fraction(-1, 10)], p12t)
    ryy_D = p_add(p_mul([Fraction(1, 6)], p12t), [Fraction(1, 5)])
    R_D = [[rxx_D, rxy_D], [rxy_D, ryy_D]]

    Md, _, V0, Diff, W1_D = build_h0_system(S_h0, R_D, p12t)
    check(Md[0][0] == p12t and Md[1][1] == p12t, "Thm1 M diag == (1+2t)")
    check(Md[0][1] == Md[1][0] and Md[0][1] == p_scale(p12t, Fraction(-1, 2)), "Thm1 M off-diag == -1/2*(1+2t)")
    check(
        all(Diff[r][c] == ZERO and Diff[c][r] == ZERO for r in (0, 3) for c in range(6)),
        "Thm1 anchor rows vanish identically",
    )

    Ws_D = [[W1_D[i][j] for j in range(4)] for i in range(4)]
    for i in range(2, 4):
        for j in range(2, 4):
            Ws_D[i][j] = p_mul(inv_beta, Ws_D[i][j])
    Ws_clean = [[p_exact_div(Ws_D[i][j], p12t) for j in range(4)] for i in range(4)]

    vs4 = [Fraction(1, 1), Fraction(-1, 1), Fraction(2, 1), Fraction(-2, 1)]
    for i in range(4):
        s = ZERO
        for j in range(4):
            s = p_add(s, p_scale(Ws_clean[i][j], vs4[j]))
        check(s == ZERO, f"Thm1 null vector row {i}")

    Q3_cols = [[1, 1, 0, 0], [0, 0, 1, 1], [-2, 0, 1, 0]]
    for col in Q3_cols:
        check(sum(to_frac(a) * b for a, b in zip(col, vs4, strict=True)) == Fraction(0, 1), "Thm1 Q3 orthogonal to vs4")
    M3 = mat_congruence(Ws_clean, Q3_cols)

    ta, tb = Fraction(3, 7), Fraction(1, 2)
    for name, p in [("c12", c12), ("m", m_p), ("d12", d12), ("cf1", [Fraction(4, 3), Fraction(-1, 1)]), ("cf2", [Fraction(-1, 3), Fraction(1, 1)])]:
        ok, sp = certify_positive_on(p, ta, tb, strict=True)
        check(ok and sp == 1, f"Thm1 {name} > 0 in 1 subinterval")

    sp_m3 = leading_minors_positive(M3, ta, tb, "Thm1 M3")
    check(sp_m3 == 1, "Thm1 M3 certified in 1 subinterval")
    # Remark 3.1 exact crossing of det(M3) = (27 - 184t + 240t^2 + 100t^3)/216 near 0.42731134575 < 3/7
    det_M3 = p_det(M3)
    check(
        det_M3 == [Fraction(27, 216), Fraction(-184, 216), Fraction(240, 216), Fraction(100, 216)],
        "Remark 3.1 det(M3) == (27 - 184t + 240t^2 + 100t^3)/216",
    )
    check(p_eval(det_M3, Fraction(427311, 1000000)) < Fraction(0, 1), "Remark 3.1 det(M3)(427311/1000000) < 0")
    check(p_eval(det_M3, Fraction(427312, 1000000)) > Fraction(0, 1), "Remark 3.1 det(M3)(427312/1000000) > 0")
    check(Fraction(427312, 1000000) < ta, "Remark 3.1 crossing < 3/7")
    By_D = [[W1_D[i][j] for j in range(2, 4)] for i in range(2, 4)]
    sp_by = leading_minors_positive(By_D, ta, tb, "Thm1 By")
    check(sp_by == 1, "Thm1 By certified in 1 subinterval")

    det_Ms = p_sub(inv_beta, [Fraction(1, 4)])  # (1+2t)/4 - 1/4 = t/2
    check(det_Ms == [Fraction(0, 1), Fraction(1, 2)], "Thm1 det(Ms) == t/2")
    ok_ms, sp_ms = certify_positive_on(det_Ms, ta, tb, strict=True)
    check(ok_ms and sp_ms == 1, "Thm1 det(Ms) > 0")

    # Coercivity V0 - 3/4 * (Sf1* + Sg1*)
    S_pos_h0 = mat_add(
        mat_add(mat_zero(6), sym_inner_mat(U6[1], X6[1]), [Fraction(3, 4)]),
        sym_inner_mat(V6[1], Y6[1]),
        [Fraction(3, 4)],
    )
    Vp_h0 = mat_add(V0, S_pos_h0, p_scale(p12t, Fraction(-1, 1)))
    check(all(Vp_h0[r][c] == ZERO and Vp_h0[c][r] == ZERO for r in (2, 5) for c in range(6)), "Thm1 Vp independent of dx2,dy2")
    idx4v = [0, 1, 3, 4]
    Vp4 = [[Vp_h0[i][j] for j in idx4v] for i in idx4v]
    Vp4_s = [[Vp4[i][j] for j in range(4)] for i in range(4)]
    for i in range(2, 4):
        for j in range(2, 4):
            Vp4_s[i][j] = p_mul(inv_beta, Vp4_s[i][j])
    sp_vp = leading_minors_positive(Vp4_s, ta, tb, "Thm1 Vp4_s")
    check(sp_vp == 1, "Thm1 Vp4_s certified in 1 subinterval")
    Vy4 = [[Vp4[i][j] for j in range(2, 4)] for i in range(2, 4)]
    sp_vy = leading_minors_positive(Vy4, ta, tb, "Thm1 Vy4")
    check(sp_vy == 1, "Thm1 Vy4 certified in 1 subinterval")

    # Verify Remark 3.1 comparison: Upadhyaya (arXiv:2604.06423v2, Def. 3.1) includes a nonzero
    # duality-gap term for theta < 1 and is therefore not an exact specialization of our purely
    # quadratic family. Within our purely quadratic h=0 zero-monotonicity family, setting
    # c12 = d12 = (1-t)/2, m = 0, a_star = (1/2, 1/2), b_star = ((1+t)/2, (1-t)/2), and
    # R_u = [[1/2, -1/4 + t/4 + t^2/2], [-1/4 + t/4 + t^2/2, 1/2 - t]] yields a descent matrix
    # whose scaled determinant vanishes identically on beta = beta_U26(t) = 4t(2-t)/(1 - 2t + 9t^2 - 4t^3).
    d_u = [Fraction(1, 2), Fraction(-1, 2)]
    S_u = mat_zero(6)
    S_u = mat_add(S_u, sym_inner_mat(U6[1], X6[1]), [Fraction(1, 2)])
    S_u = mat_add(S_u, sym_inner_mat(U6[2], X6[2]), [Fraction(1, 2)])
    S_u = mat_add(S_u, sym_inner_mat(V6[1], Y6[1]), [Fraction(1, 2), Fraction(1, 2)])
    S_u = mat_add(S_u, sym_inner_mat(V6[2], Y6[2]), [Fraction(1, 2), Fraction(-1, 2)])
    S_u = mat_add(S_u, sym_inner_mat(U6[1], v_sub(X6[1], X6[2])), d_u)
    S_u = mat_add(S_u, sym_inner_mat(V6[1], v_sub(Y6[1], Y6[2])), d_u)
    R_u = [
        [[Fraction(1, 2)], [Fraction(-1, 4), Fraction(1, 4), Fraction(1, 2)]],
        [[Fraction(-1, 4), Fraction(1, 4), Fraction(1, 2)], [Fraction(1, 2), Fraction(-1, 1)]],
    ]
    Mu, _, _, Diff_u, W1_u = build_h0_system(S_u, R_u, ONE)
    check(Mu[0][1] == Mu[1][0], "Remark 3.1 Upadhyaya symmetry")
    check(all(Diff_u[r][c] == ZERO and Diff_u[c][r] == ZERO for r in (0, 3) for c in range(6)), "Remark 3.1 anchor vanish")
    # Evaluate det(W_s) at beta = beta_U26(t): num_u26 * A, den_u26 * B => det == 0 identically!
    num_u26 = [Fraction(0, 1), Fraction(8, 1), Fraction(-4, 1)]  # 4t(2-t)
    den_u26 = [Fraction(1, 1), Fraction(-2, 1), Fraction(9, 1), Fraction(-4, 1)]
    Ws_u_cleared = [[p_mul(W1_u[i][j], den_u26 if (i >= 2 and j >= 2) else num_u26) for j in range(4)] for i in range(4)]
    check(p_det(Ws_u_cleared) == ZERO, "Remark 3.1 det(W_s) vanishes identically at beta = beta_U26(t)")
    print("[Section 1] Lemma 2.1, Theorem 1 (h=0 on [3/7, 1/2], 1 subinterval), and Remark 3.1 PASSED.")


# ---------------------------------------------------------------------------
# Shared h=1 builder for Sections 2 and 3
# ---------------------------------------------------------------------------

def make_h1_primitives():
    X8 = [
        vec_n(8, {0: ONE}),
        vec_n(8, {0: ONE, 1: ONE}),
        vec_n(8, {0: ONE, 1: ONE, 2: ONE}),
        vec_n(8, {0: ONE, 1: ONE, 2: ONE, 3: ONE}),
    ]
    Y8 = [
        vec_n(8, {4: ONE}),
        vec_n(8, {4: ONE, 5: ONE}),
        vec_n(8, {4: ONE, 5: ONE, 6: ONE}),
        vec_n(8, {4: ONE, 5: ONE, 6: ONE, 7: ONE}),
    ]
    U8 = [None] + [v_sub(vec_n(8, {k: NEG_ONE}), Y8[k - 1]) for k in range(1, 4)]
    V8 = [None] + [v_add(v_add(vec_n(8, {4 + k: NEG_ONE}), X8[k]), vec_n(8, {k: T_POLY})) for k in range(1, 4)]
    Sf_star = [None] + [sym_inner_mat(U8[i], X8[i]) for i in range(1, 4)]
    Sg_star = [None] + [sym_inner_mat(V8[i], Y8[i]) for i in range(1, 4)]
    f_pairs = [(1, 2), (2, 3), (3, 1), (2, 1), (3, 2)]
    g_pairs = [(1, 2), (2, 3), (3, 1)]
    ut = [(i, j) for i in range(4) for j in range(i, 4)]
    a_star = [Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)]
    b_star = [Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)]
    pos_mats = [
        Sf_star[1],
        Sf_star[2],
        sym_inner_mat(U8[1], v_sub(X8[1], X8[2])),
        sym_inner_mat(U8[2], v_sub(X8[2], X8[1])),
        Sg_star[1],
        Sg_star[2],
        sym_inner_mat(V8[1], v_sub(Y8[1], Y8[2])),
        sym_inner_mat(V8[2], v_sub(Y8[2], Y8[1])),
    ]
    return X8, Y8, U8, V8, Sf_star, Sg_star, f_pairs, g_pairs, ut, a_star, b_star, pos_mats


def build_h1_system(S_sub, R, sym_m=False):
    """Raw 8D [x0, dx1, dx2, dx3, y0, dy1, dy2, dy3] anchor elimination for h=1.

    R acts on [dx1, dy1, dx2, dy2] (indices [1, 5, 2, 6]).
    """
    S = [None]
    for r in range(1, 4):
        S.append([
            [p_scale(S_sub[0][r], Fraction(-1, 1)), p_scale(S_sub[0][4 + r], Fraction(-1, 1))],
            [p_scale(S_sub[4][r], Fraction(-1, 1)), p_scale(S_sub[4][4 + r], Fraction(-1, 1))],
        ])
    N2 = S[3]
    N1 = [[p_add(S[2][i][j], S[3][i][j]) for j in range(2)] for i in range(2)]
    M = [[p_add(S[1][i][j], N1[i][j]) for j in range(2)] for i in range(2)]
    if sym_m:
        m01 = p_scale(p_add(M[0][1], M[1][0]), Fraction(1, 2))
        Muse = [[M[0][0], m01], [m01, M[1][1]]]
    else:
        Muse = M
    V0 = mat_zero(8)
    V1 = mat_zero(8)
    z0 = [0, 4]
    d1 = [1, 5]
    d2 = [2, 6]
    d3 = [3, 7]
    for i in range(2):
        for j in range(2):
            V0[z0[i]][z0[j]] = p_add(V0[z0[i]][z0[j]], Muse[i][j])
            V0[z0[i]][d1[j]] = p_add(V0[z0[i]][d1[j]], N1[i][j])
            V0[d1[j]][z0[i]] = p_add(V0[d1[j]][z0[i]], N1[i][j])
            V0[z0[i]][d2[j]] = p_add(V0[z0[i]][d2[j]], N2[i][j])
            V0[d2[j]][z0[i]] = p_add(V0[d2[j]][z0[i]], N2[i][j])
    r0 = [1, 5, 2, 6]
    r1 = [2, 6, 3, 7]
    for i in range(4):
        for j in range(4):
            V0[r0[i]][r0[j]] = p_add(V0[r0[i]][r0[j]], R[i][j])
            V1[r1[i]][r1[j]] = p_add(V1[r1[i]][r1[j]], R[i][j])
    z1 = [[0, 1], [4, 5]]
    for i in range(2):
        for j in range(2):
            for a in z1[i]:
                for b in z1[j]:
                    V1[a][b] = p_add(V1[a][b], Muse[i][j])
            for a in z1[i]:
                V1[a][d2[j]] = p_add(V1[a][d2[j]], N1[i][j])
                V1[d2[j]][a] = p_add(V1[d2[j]][a], N1[i][j])
                V1[a][d3[j]] = p_add(V1[a][d3[j]], N2[i][j])
                V1[d3[j]][a] = p_add(V1[d3[j]][a], N2[i][j])
    Diff = mat_add(mat_add(V0, V1, NEG_ONE), S_sub, NEG_ONE)
    idx6 = [1, 2, 3, 5, 6, 7]
    W1 = [[Diff[i][j] for j in idx6] for i in idx6]
    return M, V0, Diff, W1


def scale_y_block(W, factor):
    n = len(W)
    half = n // 2
    out = [[W[i][j] for j in range(n)] for i in range(n)]
    for i in range(half, n):
        for j in range(half, n):
            out[i][j] = p_mul(factor, out[i][j])
    return out


# ---------------------------------------------------------------------------
# Section 2: Theorem 2(a) — h=1 sharp frontier on [8/25, 1/2]
# ---------------------------------------------------------------------------

def run_section_2():
    X8, Y8, U8, V8, Sf_star, Sg_star, f_pairs, g_pairs, ut, a_star, b_star, pos_mats = make_h1_primitives()
    p1t = [Fraction(1, 1), Fraction(1, 1)]
    p12t = [Fraction(1, 1), Fraction(2, 1)]
    D_all = p_mul(p1t, p12t)
    inv_beta = [Fraction(1, 4), Fraction(1, 2)]

    S_star = mat_zero(8)
    for i in range(1, 4):
        S_star = mat_add(S_star, Sf_star[i], [a_star[i - 1]])
        S_star = mat_add(S_star, Sg_star[i], [b_star[i - 1]])
    R_zero = mat_zero(4)
    _, _, _, W1_star = build_h1_system(S_star, R_zero, sym_m=True)
    Ws_star = scale_y_block(W1_star, inv_beta)

    Ws_basis = []
    sym_coeffs = []
    for i, j in f_pairs:
        _, _, _, W1_b = build_h1_system(sym_inner_mat(U8[i], v_sub(X8[i], X8[j])), R_zero, sym_m=True)
        Ws_basis.append(scale_y_block(W1_b, inv_beta))
        sym_coeffs.append(Fraction(j - i, 1))
    for i, j in g_pairs:
        _, _, _, W1_b = build_h1_system(sym_inner_mat(V8[i], v_sub(Y8[i], Y8[j])), R_zero, sym_m=True)
        Ws_basis.append(scale_y_block(W1_b, inv_beta))
        sym_coeffs.append(Fraction(j - i, 1))
    for a, b in ut:
        R_b = mat_zero(4)
        R_b[a][b] = ONE
        R_b[b][a] = ONE
        _, _, _, W1_b = build_h1_system(mat_zero(8), R_b, sym_m=True)
        Ws_basis.append(scale_y_block(W1_b, inv_beta))
        sym_coeffs.append(Fraction(0, 1))

    vs6 = [Fraction(1, 1), Fraction(-1, 1), Fraction(1, 1), Fraction(2, 1), Fraction(-2, 1), Fraction(2, 1)]

    def mat_vec_vs(W):
        out = []
        for i in range(6):
            s = ZERO
            for j in range(6):
                s = p_add(s, p_scale(W[i][j], vs6[j]))
            out.append(s)
        return out

    pivs = [1, 6, 8, 12, 15, 17]
    free_idx = [k for k in range(18) if k not in pivs]
    rhs0 = [p_sub(ONE, T_POLY)] + [p_scale(p, Fraction(-1, 1)) for p in mat_vec_vs(Ws_star)]
    cols = [[[sym_coeffs[k]]] + mat_vec_vs(Ws_basis[k]) for k in range(18)]

    ta, tb = Fraction(8, 25), Fraction(1, 2)
    za = [Fraction(v, 200) for v in [43, 38, 17, 49, 60, 43, -20, 35, 2, 6, 45, -81]]
    zb = [Fraction(v, 200) for v in [33, 12, 50, 54, 36, 17, -2, 28, 5, 17, 34, -47]]

    w_num = [None] * 18
    rhs = list(rhs0)
    for idx, va, vb in zip(free_idx, za, zb, strict=True):
        wk = lin_interp(va, vb, ta, tb)
        w_num[idx] = p_mul(wk, D_all)
        for r in range(7):
            rhs[r] = p_sub(rhs[r], p_mul(wk, cols[idx][r]))

    # Exact triangular closed-form solve (4.1)
    Rdx1_poly = p_sub(rhs[1], rhs[0])
    g23_p1t = p_scale(p_sub(p_sub(rhs[2], rhs[3]), Rdx1_poly), Fraction(1, 2))
    f23_p1t = p_sub(p_mul(rhs[0], p1t), g23_p1t)
    Rdx2_p1t = p_sub(f23_p1t, p_mul(rhs[3], p1t))
    Rdy1_p12t = p_add(p_scale(rhs[4], Fraction(2, 1)), rhs[0])
    Rdy2_D = p_sub(p_scale(g23_p1t, Fraction(-1, 1)), p_mul(p_scale(rhs[6], Fraction(2, 1)), p1t))

    # Redundant row-4 equation (eq 5) vanishes identically
    lhs5 = p_sub(p_add(p_mul([Fraction(-3, 1), Fraction(-2, 1)], g23_p1t), p_mul(p1t, Rdy1_p12t)), Rdy2_D)
    rhs5 = p_mul(p_scale(rhs[5], Fraction(2, 1)), p1t)
    check(p_sub(lhs5, rhs5) == ZERO, "Thm2(a) redundant eq 5 residual == 0")

    w_num[1] = p_mul(f23_p1t, p12t)
    w_num[6] = p_mul(g23_p1t, p12t)
    w_num[8] = p_mul(Rdx1_poly, D_all)
    w_num[12] = p_mul(Rdy1_p12t, p1t)
    w_num[15] = p_mul(Rdx2_p1t, p12t)
    w_num[17] = Rdy2_D

    # Assemble raw 8x8 system multiplied by D_all (NO symmetrization shortcut!)
    S_tot_D = mat_add(mat_zero(8), S_star, D_all)
    for k, (i, j) in enumerate(f_pairs):
        S_tot_D = mat_add(S_tot_D, sym_inner_mat(U8[i], v_sub(X8[i], X8[j])), w_num[k])
    for k, (i, j) in enumerate(g_pairs):
        S_tot_D = mat_add(S_tot_D, sym_inner_mat(V8[i], v_sub(Y8[i], Y8[j])), w_num[5 + k])

    R_tot_D = mat_zero(4)
    for k, (a, b) in enumerate(ut):
        R_tot_D[a][b] = w_num[8 + k]
        R_tot_D[b][a] = w_num[8 + k]

    M_D, V0_D, Diff_D, W1_D = build_h1_system(S_tot_D, R_tot_D, sym_m=False)
    check(M_D[0][0] == D_all and M_D[1][1] == D_all, "Thm2(a) M_D diag == D_all")
    check(M_D[0][1] == M_D[1][0], "Thm2(a) M_D exact symmetry")
    check(all(Diff_D[r][c] == ZERO and Diff_D[c][r] == ZERO for r in (0, 4) for c in range(8)), "Thm2(a) anchor vanish")

    Ws_D = scale_y_block(W1_D, inv_beta)
    Ws_p1t = [[p_exact_div(Ws_D[i][j], p12t) for j in range(6)] for i in range(6)]
    check(mat_vec_vs(Ws_p1t) == [ZERO] * 6, "Thm2(a) exact null vector vs6")

    Q5_cols = [
        [1, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1],
        [-2, 0, 0, 1, 0, 0],
    ]
    for col in Q5_cols:
        check(sum(to_frac(a) * b for a, b in zip(col, vs6, strict=True)) == Fraction(0, 1), "Thm2(a) Q5 orthogonal to vs6")
    M5 = mat_congruence(Ws_p1t, Q5_cols)

    # All 8 multipliers > 0 in 1 subinterval
    for k in range(8):
        ok, sp = certify_positive_on(w_num[k], ta, tb, strict=True)
        check(ok and sp == 1, f"Thm2(a) multiplier w[{k}] > 0 in 1 subinterval")

    # All 6 function-value coefficients > 0 in 1 subinterval & sum to D_all
    cf = [p_scale(D_all, a_star[i]) for i in range(3)]
    for k, (i, j) in enumerate(f_pairs):
        cf[i - 1] = p_add(cf[i - 1], w_num[k])
        cf[j - 1] = p_sub(cf[j - 1], w_num[k])
    cg = [p_scale(D_all, b_star[i]) for i in range(3)]
    for k, (i, j) in enumerate(g_pairs):
        cg[i - 1] = p_add(cg[i - 1], w_num[5 + k])
        cg[j - 1] = p_sub(cg[j - 1], w_num[5 + k])
    check(p_add(p_add(cf[0], cf[1]), cf[2]) == D_all, "Thm2(a) sum cf == D_all")
    check(p_add(p_add(cg[0], cg[1]), cg[2]) == D_all, "Thm2(a) sum cg == D_all")
    for idx, p in enumerate(cf, 1):
        ok, sp = certify_positive_on(p, ta, tb, strict=True)
        check(ok and sp == 1, f"Thm2(a) c^f_{idx} > 0 in 1 subinterval")
    for idx, p in enumerate(cg, 1):
        ok, sp = certify_positive_on(p, ta, tb, strict=True)
        check(ok and sp == 1, f"Thm2(a) c^g_{idx} > 0 in 1 subinterval")

    check(leading_minors_positive(M5, ta, tb, "Thm2(a) M5") == 1, "Thm2(a) M5 all 5 minors in 1 subinterval")
    By_D = [[W1_D[i][j] for j in range(3, 6)] for i in range(3, 6)]
    check(leading_minors_positive(By_D, ta, tb, "Thm2(a) By") == 1, "Thm2(a) By all 3 minors in 1 subinterval")

    det_Ms = p_sub(p_mul(inv_beta, p_mul(M_D[0][0], M_D[1][1])), p_mul(M_D[0][1], M_D[0][1]))
    ok_ms, sp_ms = certify_positive_on(det_Ms, ta, tb, strict=True)
    check(ok_ms and sp_ms == 1, "Thm2(a) det(Ms) > 0 in 1 subinterval")

    # Coercivity V0_D - S_pos_D
    vr = [Fraction(v, 10) for v in [2, 4, 1, 2, 4, 0, 2, 3]]
    check(all(v >= Fraction(0, 1) for v in vr), "Thm2(a) vr >= 0")
    check(vr[0] + vr[2] - vr[3] == Fraction(1, 10), "Thm2(a) S_pos f1 == 1/10")
    check(vr[1] + vr[3] - vr[2] == Fraction(1, 2), "Thm2(a) S_pos f2 == 1/2")
    check(vr[4] + vr[6] - vr[7] == Fraction(3, 10), "Thm2(a) S_pos g1 == 3/10")
    check(vr[5] + vr[7] - vr[6] == Fraction(1, 10), "Thm2(a) S_pos g2 == 1/10")

    S_pos_8 = mat_zero(8)
    for mult, Pm in zip(vr, pos_mats, strict=True):
        S_pos_8 = mat_add(S_pos_8, Pm, [mult])
    Vp_8_D = mat_add(V0_D, S_pos_8, p_scale(D_all, Fraction(-1, 1)))
    check(all(Vp_8_D[r][c] == ZERO and Vp_8_D[c][r] == ZERO for r in (3, 7) for c in range(8)), "Thm2(a) Vp independent of dx3,dy3")
    idx6v = [0, 1, 2, 4, 5, 6]
    Vp_D = [[Vp_8_D[i][j] for j in idx6v] for i in idx6v]
    Vp_s_D = scale_y_block(Vp_D, inv_beta)
    check(leading_minors_positive(Vp_s_D, ta, tb, "Thm2(a) Vp_s") == 1, "Thm2(a) Vp_s all 6 minors in 1 subinterval")
    Vy_D = [[Vp_D[i][j] for j in range(3, 6)] for i in range(3, 6)]
    check(leading_minors_positive(Vy_D, ta, tb, "Thm2(a) Vy") == 1, "Thm2(a) Vy all 3 minors in 1 subinterval")
    print("[Section 2] Theorem 2(a) (h=1 on [8/25, 1/2], all 32 polynomials in 1 subinterval) PASSED.")


# ---------------------------------------------------------------------------
# Section 3: Theorem 2(b) — h=1 strictly improved frontier on [1/4, 8/25]
# ---------------------------------------------------------------------------

def run_section_3():
    X8, Y8, U8, V8, Sf_star, Sg_star, f_pairs, g_pairs, ut, a_star, b_star, pos_mats = make_h1_primitives()
    ta, tb = Fraction(1, 4), Fraction(8, 25)
    inv_beta = [Fraction(7, 20), Fraction(1, 5)]  # (7 + 4t)/20  ==>  beta = 20/(7 + 4t)

    wa_q = [Fraction(v, 200) for v in [323, 321, 283, 2, 2, 318, 286, 264, 279, -75, 197, -2, 304, -112, 143, 576, -298, 517]]
    wb_q = [Fraction(v, 200) for v in [616, 537, 389, 188, 110, 511, 488, 470, 561, -256, 178, 39, 528, -230, 179, 910, -554, 896]]
    vra_q = [Fraction(v, 20) for v in [5, 31, 35, 27, 11, 30, 29, 21]]
    vrb_q = [Fraction(v, 20) for v in [7, 39, 55, 44, 12, 37, 43, 33]]

    w_poly = [lin_interp(a, b, ta, tb) for a, b in zip(wa_q, wb_q, strict=True)]
    vr_poly = [lin_interp(a, b, ta, tb) for a, b in zip(vra_q, vrb_q, strict=True)]

    S_tot = mat_zero(8)
    for i in range(1, 4):
        S_tot = mat_add(S_tot, Sf_star[i], [a_star[i - 1]])
        S_tot = mat_add(S_tot, Sg_star[i], [b_star[i - 1]])
    for k, (i, j) in enumerate(f_pairs):
        S_tot = mat_add(S_tot, sym_inner_mat(U8[i], v_sub(X8[i], X8[j])), w_poly[k])
    for k, (i, j) in enumerate(g_pairs):
        S_tot = mat_add(S_tot, sym_inner_mat(V8[i], v_sub(Y8[i], Y8[j])), w_poly[5 + k])

    R_tot = mat_zero(4)
    for k, (a, b) in enumerate(ut):
        R_tot[a][b] = w_poly[8 + k]
        R_tot[b][a] = w_poly[8 + k]

    M_p, V0_p, Diff_p, W1_p = build_h1_system(S_tot, R_tot, sym_m=False)
    check(M_p[0][0] == ONE and M_p[1][1] == ONE, "Thm2(b) M diag == 1")
    check(M_p[0][1] == M_p[1][0], "Thm2(b) M exact symmetry")
    check(all(Diff_p[r][c] == ZERO and Diff_p[c][r] == ZERO for r in (0, 4) for c in range(8)), "Thm2(b) anchor vanish")

    for k in range(8):
        ok, _ = certify_positive_on(w_poly[k], ta, tb, strict=True)
        check(ok, f"Thm2(b) multiplier w[{k}] > 0")
    for k in range(8):
        ok, _ = certify_positive_on(vr_poly[k], ta, tb, strict=True)
        check(ok, f"Thm2(b) coercivity multiplier vr[{k}] > 0")

    cf = [[a_star[i]] for i in range(3)]
    for k, (i, j) in enumerate(f_pairs):
        cf[i - 1] = p_add(cf[i - 1], w_poly[k])
        cf[j - 1] = p_sub(cf[j - 1], w_poly[k])
    cg = [[b_star[i]] for i in range(3)]
    for k, (i, j) in enumerate(g_pairs):
        cg[i - 1] = p_add(cg[i - 1], w_poly[5 + k])
        cg[j - 1] = p_sub(cg[j - 1], w_poly[5 + k])
    check(p_add(p_add(cf[0], cf[1]), cf[2]) == ONE, "Thm2(b) sum cf == 1")
    check(p_add(p_add(cg[0], cg[1]), cg[2]) == ONE, "Thm2(b) sum cg == 1")
    for idx, p in enumerate(cf, 1):
        ok, _ = certify_positive_on(p, ta, tb, strict=True)
        check(ok, f"Thm2(b) c^f_{idx} > 0")
    for idx, p in enumerate(cg, 1):
        ok, _ = certify_positive_on(p, ta, tb, strict=True)
        check(ok, f"Thm2(b) c^g_{idx} > 0")

    vrfg = [
        p_sub(p_add(vr_poly[0], vr_poly[2]), vr_poly[3]),
        p_sub(p_add(vr_poly[1], vr_poly[3]), vr_poly[2]),
        p_sub(p_add(vr_poly[4], vr_poly[6]), vr_poly[7]),
        p_sub(p_add(vr_poly[5], vr_poly[7]), vr_poly[6]),
    ]
    for idx, p in enumerate(vrfg):
        ok, _ = certify_positive_on(p, ta, tb, strict=True)
        check(ok, f"Thm2(b) S_pos func coeff[{idx}] > 0")

    Ws_p = scale_y_block(W1_p, inv_beta)
    sp_ws = leading_minors_positive(Ws_p, ta, tb, "Thm2(b) Ws")
    check(sp_ws <= 2, "Thm2(b) Ws all 6 minors certified in <= 2 subintervals")
    By_p = [[W1_p[i][j] for j in range(3, 6)] for i in range(3, 6)]
    check(leading_minors_positive(By_p, ta, tb, "Thm2(b) By") == 1, "Thm2(b) By all 3 minors in 1 subinterval")

    det_Ms = p_sub(p_mul(inv_beta, p_mul(M_p[0][0], M_p[1][1])), p_mul(M_p[0][1], M_p[0][1]))
    ok_ms, sp_ms = certify_positive_on(det_Ms, ta, tb, strict=True)
    check(ok_ms and sp_ms == 1, "Thm2(b) det(Ms) > 0 in 1 subinterval")

    S_pos_8 = mat_zero(8)
    for mult, Pm in zip(vr_poly, pos_mats, strict=True):
        S_pos_8 = mat_add(S_pos_8, Pm, mult)
    Vp_8 = mat_add(V0_p, S_pos_8, NEG_ONE)
    check(all(Vp_8[r][c] == ZERO and Vp_8[c][r] == ZERO for r in (3, 7) for c in range(8)), "Thm2(b) Vp independent of dx3,dy3")
    idx6v = [0, 1, 2, 4, 5, 6]
    Vp = [[Vp_8[i][j] for j in idx6v] for i in idx6v]
    Vp_s = scale_y_block(Vp, inv_beta)
    check(leading_minors_positive(Vp_s, ta, tb, "Thm2(b) Vp_s") == 1, "Thm2(b) Vp_s all 6 minors in 1 subinterval")
    Vy = [[Vp[i][j] for j in range(3, 6)] for i in range(3, 6)]
    check(leading_minors_positive(Vy, ta, tb, "Thm2(b) Vy") == 1, "Thm2(b) Vy all 3 minors in 1 subinterval")

    # Verify strict dominance 20/(7+4t) > beta_U26(t) on [1/4, 8/25]:
    # Numerator: 20*(1 - 2t + 9t^2 - 4t^3) - 4t(2-t)(7+4t) == 20 - 96t + 176t^2 - 64t^3
    den_u26 = [Fraction(1, 1), Fraction(-2, 1), Fraction(9, 1), Fraction(-4, 1)]
    num_u26 = [Fraction(0, 1), Fraction(8, 1), Fraction(-4, 1)]
    diff_num = p_sub(p_scale(den_u26, Fraction(20, 1)), p_mul(num_u26, [Fraction(7, 1), Fraction(4, 1)]))
    check(diff_num == [Fraction(20, 1), Fraction(-96, 1), Fraction(176, 1), Fraction(-64, 1)], "Thm2(b) dominance numerator")
    ok_dom, sp_dom = certify_positive_on(diff_num, ta, tb, strict=True)
    check(ok_dom and sp_dom == 1, "Thm2(b) strictly dominates beta_U26 on [1/4, 8/25]")
    ok_den, _ = certify_positive_on(den_u26, ta, tb, strict=True)
    check(ok_den, "Thm2(b) beta_U26 denominator > 0 on [1/4, 8/25]")
    # Verify +42.9% gain at theta = 1/4: 5/2 vs 7/4 -> ratio 10/7 > 142/100
    b_25 = Fraction(20, 1) / (Fraction(7, 1) + Fraction(4, 1) * ta)
    u26_25 = p_eval(num_u26, ta) / p_eval(den_u26, ta)
    check(b_25 == Fraction(5, 2) and u26_25 == Fraction(7, 4) and b_25 / u26_25 == Fraction(10, 7), "Thm2(b) exact 10/7 ratio at theta=1/4")
    print("[Section 3] Theorem 2(b) (h=1 on [1/4, 8/25], beta <= 20/(7+4t), <= 2 subintervals) PASSED.")


# ---------------------------------------------------------------------------
# Section 4: Theorem 3 — Period-3 obstruction, exponential spiral, LQ stability
# ---------------------------------------------------------------------------

def run_section_4():
    # (1) Exact polynomial identities (5.1)-(5.2):
    R2 = [Fraction(1, 1), Fraction(3, 1), Fraction(3, 1)]  # 1 + 3t + 3t^2
    p13 = [Fraction(1, 1), Fraction(3, 1)]
    p11 = [Fraction(1, 1), Fraction(1, 1)]
    p12 = [Fraction(1, 1), Fraction(2, 1)]
    # 4*(1+3t+3t^2) - (1+3t)^2 == 3*(1+t)^2
    check(p_sub(p_scale(R2, Fraction(4, 1)), p_mul(p13, p13)) == p_scale(p_mul(p11, p11), Fraction(3, 1)), "Thm3 rationalization identity")
    # Crossing polynomial: 4*(1+2t)^2*(1+3t+3t^2) - (3+3t-2t^2)^2 == (t+1)^2*(44t^2 + 20t - 5)
    rhs_sq = [Fraction(3, 1), Fraction(3, 1), Fraction(-2, 1)]
    lhs_cross = p_sub(p_scale(p_mul(p_mul(p12, p12), R2), Fraction(4, 1)), p_mul(rhs_sq, rhs_sq))
    expected_cross = p_mul(p_mul(p11, p11), [Fraction(-5, 1), Fraction(20, 1), Fraction(44, 1)])
    check(lhs_cross == expected_cross, "Thm3 exact crossing factorization (t+1)^2*(44t^2+20t-5)")

    # (2) Theorem 3(a): Exact Q(sqrt(3)) period-3 polyhedral cycle at th = 11/74, beta = 74/25 < 37/12
    # Verified in rescaled dual coordinates (s*y_k, s*v_k) with s^2 = beta, avoiding adjoining sqrt(beta).
    th_w = Fraction(11, 74)
    beta_w = Fraction(74, 25)
    bound_w = Fraction(4, 1) / (Fraction(1, 1) + Fraction(2, 1) * th_w)
    check(bound_w == Fraction(37, 12) and beta_w < bound_w, "Thm3(a) 74/25 < 37/12 = 4/(1+2*(11/74))")
    check(p_eval(R2, th_w) == Fraction(91, 74) * Fraction(91, 74), "Thm3(a) R(11/74) == 91/74")
    beta_t3_w = (Fraction(2, 1) * Fraction(91, 74) + Fraction(1, 1) + Fraction(3, 1) * th_w) / (
        (Fraction(1, 1) + th_w) * (Fraction(1, 1) + th_w)
    )
    check(beta_t3_w == beta_w, "Thm3(a) exact beta_T3(11/74) == 74/25")

    w3 = (q3_make(Fraction(-1, 2), 0), q3_make(0, Fraction(1, 2)))
    w3_sq = c_mul(w3, w3)
    w3_cu = c_mul(w3_sq, w3)
    one_c = (q3_make(1, 0), q3_make(0, 0))
    check(w3_cu == one_c, "Thm3(a) omega^3 == 1 in Q(sqrt(3))")
    pts = [one_c, w3, w3_sq]

    # Exact s*c = z / q where z = 8/5 + i*(3/5)*sqrt(3), q = -w^2 = 1/2 + i*sqrt(3)/2
    z_val = (q3_make(Fraction(8, 5), 0), q3_make(0, Fraction(3, 5)))
    q_c = (q3_make(Fraction(1, 2), 0), q3_make(0, Fraction(1, 2)))
    q_inv = (q3_make(Fraction(1, 2), 0), q3_make(0, Fraction(-1, 2)))
    check(c_mul(q_c, q_inv) == one_c, "Thm3(a) q * q_inv == 1")
    # Verify z^2 == beta_w * q * r exactly!
    r_c = c_sub(c_scale(q3_make(Fraction(1, 1) + th_w, 0), one_c), c_scale(q3_make(th_w, 0), w3_sq))
    check(c_mul(z_val, z_val) == c_scale(q3_make(beta_w, 0), c_mul(q_c, r_c)), "Thm3(a) z^2 == beta*q*r")

    sc = c_mul(z_val, q_inv)
    ty_pts = [c_mul(sc, x) for x in pts]
    u_pts = []
    tv_pts = []
    for k in range(3):
        km = (k - 1) % 3
        uk = c_sub(c_sub(pts[km], pts[k]), ty_pts[km])
        tvk = c_add(
            c_sub(ty_pts[km], ty_pts[k]),
            c_scale(
                q3_make(beta_w, 0),
                c_sub(
                    c_scale(q3_make(Fraction(1, 1) + th_w, 0), pts[k]),
                    c_scale(q3_make(th_w, 0), pts[km]),
                ),
            ),
        )
        u_pts.append(uk)
        tv_pts.append(tvk)
    check(u_pts[0] == (q3_make(Fraction(1, 10), 0), q3_make(0, Fraction(1, 10))), "Thm3(a) exact u_0 == 1/10*(1 + i*sqrt(3))")
    check(tv_pts[0] == c_mul(sc, u_pts[0]), "Thm3(a) exact s*v_0 == (s*c)*u_0")
    for k in range(3):
        check(q3_gt0(c_dot(u_pts[k], pts[k])), f"Thm3(a) <u_{k}, x_{k}> > 0")
        check(q3_gt0(c_dot(tv_pts[k], ty_pts[k])), f"Thm3(a) <v_{k}, y_{k}> > 0")
        for j in range(3):
            check(q3_le0(c_dot(u_pts[k], c_sub(pts[j], pts[k]))), f"Thm3(a) f cyclic mon ({k},{j})")
            check(q3_le0(c_dot(tv_pts[k], c_sub(ty_pts[j], ty_pts[k]))), f"Thm3(a) g* cyclic mon ({k},{j})")

    # (3) Theorem 3(b): Exact Q(sqrt(3)) 2-homogeneous exponential spiral witness with rho = 101/100 > 1
    # Verified in rescaled dual coordinates (s*y_k, s*v_k) with s^2 = beta_s, avoiding adjoining sqrt(beta_s).
    rho = Fraction(101, 100)
    a_s, b_s = Fraction(163, 100), Fraction(60, 100)
    X_s = a_s * a_s - Fraction(3, 1) * b_s * b_s
    Y_s = Fraction(2, 1) * a_s * b_s
    beta_s = rho * ((rho + Fraction(1, 1)) * X_s - (rho - Fraction(1, 1)) * Y_s)
    th_s = rho * (Y_s - X_s) / ((rho + Fraction(1, 1)) * X_s - (rho - Fraction(1, 1)) * Y_s)
    bound_s = Fraction(4, 1) / (Fraction(1, 1) + Fraction(2, 1) * th_s)
    check(th_s > Fraction(0, 1) and beta_s > Fraction(0, 1) and beta_s < bound_s, "Thm3(b) spiral witness has 0 < beta < 4/(1+2*th)")

    # Verify exact spiral complex equations w = rho*omega, w^{-1} = rho^{-1}*omega^2
    inv_rho = Fraction(1, 1) / rho
    w_inv = c_scale(q3_make(inv_rho, 0), w3_sq)
    p_sp = c_sub(w_inv, one_c)
    q_sp = c_sub((q3_make(0, 0), q3_make(0, 0)), w_inv)
    q_sp_inv = c_scale(q3_make(rho, 0), q_inv)
    check(c_mul(q_sp, q_sp_inv) == one_c, "Thm3(b) q_sp * q_sp_inv == 1")
    r_sp = c_sub(c_scale(q3_make(Fraction(1, 1) + th_s, 0), one_c), c_scale(q3_make(th_s, 0), w_inv))
    z_sp = (q3_make(a_s, 0), q3_make(0, b_s))
    check(c_mul(z_sp, z_sp) == c_scale(q3_make(beta_s, 0), c_mul(q_sp, r_sp)), "Thm3(b) exact z^2 == beta*q*r")
    sc_sp = c_mul(z_sp, q_sp_inv)
    u0_sp = c_add(p_sp, z_sp)
    tv0_sp = c_mul(sc_sp, u0_sp)
    re_u0 = u0_sp[0][0]
    im_u0_s3 = u0_sp[1][1]
    check(u0_sp[0][1] == Fraction(0, 1) and u0_sp[1][0] == Fraction(0, 1), "Thm3(b) u0 in Q + i*Q*sqrt(3)")
    check(re_u0 > Fraction(0, 1), "Thm3(b) A = Re(u0) > 0")
    # Strict 2-homogeneous open-cone condition: |Im(u0)| < sqrt(3) * A <=> |im_u0_s3| < re_u0
    check(abs(im_u0_s3) < re_u0, "Thm3(b) strict cone |Im(u0)| < sqrt(3)*Re(u0)")

    # Exact 2-homogeneous primal f(x) = (max_{j in {0,1,2}} <omega^j u0, x>_+)^2 / (2*A)
    # and rescaled dual g_tilde(y_tilde) = beta_s * g*(y_tilde / s) = (max_j <omega^j tv0, y_tilde>_+)^2 / (2*A*|sc|^2)
    sc_norm2_q3 = c_dot(sc_sp, sc_sp)
    check(sc_norm2_q3[1] == Fraction(0, 1) and sc_norm2_q3[0] > Fraction(0, 1), "Thm3(b) |s*c|^2 in Q_{>0}")
    sc_norm2 = sc_norm2_q3[0]
    zero_q3 = q3_make(0, 0)
    zero_c = (zero_q3, zero_q3)
    slopes_f = [c_mul(pts[j], u0_sp) for j in range(3)]
    slopes_g = [c_mul(pts[j], tv0_sp) for j in range(3)]

    def eval_2hom(x, slopes, denom_q):
        dots = [c_dot(sl, x) for sl in slopes]
        check(q3_add(q3_add(dots[0], dots[1]), dots[2]) == zero_q3, "Thm3(b) 3-branch linear functionals sum to 0")
        phi = q3_max(zero_q3, q3_max(dots[0], q3_max(dots[1], dots[2])))
        return q3_mul(q3_make(Fraction(1, 2) / denom_q, 0), q3_mul(phi, phi))

    check(eval_2hom(zero_c, slopes_f, re_u0) == zero_q3, "Thm3(b) f(0) == 0")
    check(eval_2hom(zero_c, slopes_g, re_u0 * sc_norm2) == zero_q3, "Thm3(b) g_tilde(0) == 0")

    sample_dirs = [
        pts[0],
        pts[1],
        pts[2],
        (q3_make(1, 0), q3_make(1, 0)),
        (q3_make(-1, 0), q3_make(2, 0)),
        (q3_make(2, 0), q3_make(-3, 0)),
    ]
    for d_idx, x_dir in enumerate(sample_dirs):
        fx = eval_2hom(x_dir, slopes_f, re_u0)
        gy = eval_2hom(x_dir, slopes_g, re_u0 * sc_norm2)
        check(q3_gt0(fx), f"Thm3(b) f(dir_{d_idx}) > 0")
        check(q3_gt0(gy), f"Thm3(b) g_tilde(dir_{d_idx}) > 0")
        for t_sc in (Fraction(1, 3), Fraction(2, 5), Fraction(7, 4), Fraction(3, 1)):
            tx = c_scale(q3_make(t_sc, 0), x_dir)
            t2 = q3_make(t_sc * t_sc, 0)
            check(eval_2hom(tx, slopes_f, re_u0) == q3_mul(t2, fx), f"Thm3(b) f 2-homogeneous dir_{d_idx} t={t_sc}")
            check(eval_2hom(tx, slopes_g, re_u0 * sc_norm2) == q3_mul(t2, gy), f"Thm3(b) g* 2-homogeneous dir_{d_idx} t={t_sc}")

    # Verify strict branch dominance, exact gradients grad f(x_k) = u_k & grad g_tilde(ty_k) = tv_k,
    # and exact normalized (CP) primal-dual equations along spiral x_k = rho^k omega^k, ty_k = (s*c)*x_k
    x_sp = []
    ty_sp = []
    u_sp = []
    tv_sp = []
    rho_k = Fraction(1, 1)
    for k in range(6):
        r_idx = k % 3
        xk = c_scale(q3_make(rho_k, 0), pts[r_idx])
        tyk = c_mul(sc_sp, xk)
        uk = c_scale(q3_make(rho_k, 0), slopes_f[r_idx])
        tvk = c_scale(q3_make(rho_k, 0), slopes_g[r_idx])
        x_sp.append(xk)
        ty_sp.append(tyk)
        u_sp.append(uk)
        tv_sp.append(tvk)

        dots_f = [c_dot(slopes_f[j], xk) for j in range(3)]
        check(dots_f[r_idx] == q3_make(rho_k * re_u0, 0) and q3_gt0(dots_f[r_idx]), f"Thm3(b) f active branch at k={k}")
        for j in range(3):
            if j != r_idx:
                check(q3_gt0(q3_sub(dots_f[r_idx], dots_f[j])), f"Thm3(b) f strict dominance k={k}, j={j}")
        grad_f_k = c_scale(q3_mul(dots_f[r_idx], q3_make(Fraction(1, 1) / re_u0, 0)), slopes_f[r_idx])
        check(grad_f_k == uk, f"Thm3(b) exact grad f(x_{k}) == u_{k}")

        dots_g = [c_dot(slopes_g[j], tyk) for j in range(3)]
        check(dots_g[r_idx] == q3_make(rho_k * re_u0 * sc_norm2, 0) and q3_gt0(dots_g[r_idx]), f"Thm3(b) g* active branch at k={k}")
        for j in range(3):
            if j != r_idx:
                check(q3_gt0(q3_sub(dots_g[r_idx], dots_g[j])), f"Thm3(b) g* strict dominance k={k}, j={j}")
        grad_g_k = c_scale(q3_mul(dots_g[r_idx], q3_make(Fraction(1, 1) / (re_u0 * sc_norm2), 0)), slopes_g[r_idx])
        check(grad_g_k == tvk, f"Thm3(b) exact grad g_tilde(ty_{k}) == tv_{k}")

        if k >= 1:
            uk_cp = c_sub(c_sub(x_sp[k - 1], x_sp[k]), ty_sp[k - 1])
            tvk_cp = c_add(
                c_sub(ty_sp[k - 1], ty_sp[k]),
                c_scale(
                    q3_make(beta_s, 0),
                    c_sub(
                        c_scale(q3_make(Fraction(1, 1) + th_s, 0), x_sp[k]),
                        c_scale(q3_make(th_s, 0), x_sp[k - 1]),
                    ),
                ),
            )
            check(uk_cp == uk, f"Thm3(b) exact (CP) primal equation at k={k}")
            check(tvk_cp == tvk, f"Thm3(b) exact (CP) dual equation at k={k}")
        rho_k = rho_k * rho

    # (4) Theorem 3(c): Exact Jury invariant verification across rational (a, b, th, gamma)
    for a in (Fraction(0, 1), Fraction(1, 3), Fraction(5, 2)):
        for b in (Fraction(0, 1), Fraction(1, 2), Fraction(3, 1)):
            for th in (Fraction(1, 100), Fraction(1, 4), Fraction(1, 2), Fraction(2, 1)):
                beta_cap = Fraction(4, 1) / (Fraction(1, 1) + Fraction(2, 1) * th)
                for frac_g in (Fraction(0, 1), Fraction(1, 2), Fraction(99, 100)):
                    gam = frac_g * beta_cap
                    c2 = (Fraction(1, 1) + a) * (Fraction(1, 1) + b)
                    c1 = -((Fraction(1, 1) + a) + (Fraction(1, 1) + b) - (Fraction(1, 1) + th) * gam)
                    c0 = Fraction(1, 1) - th * gam
                    P1 = c2 + c1 + c0
                    Pm1 = c2 - c1 + c0
                    c2mc0 = c2 - c0
                    check(P1 == a * b + gam and P1 >= Fraction(0, 1), "Thm3(c) P(1) == ab + gamma >= 0")
                    check(
                        Pm1 == (Fraction(2, 1) + a) * (Fraction(2, 1) + b) - (Fraction(1, 1) + Fraction(2, 1) * th) * gam
                        and Pm1 > Fraction(0, 1),
                        "Thm3(c) P(-1) > 0",
                    )
                    check(c2mc0 == a + b + a * b + th * gam and c2mc0 >= Fraction(0, 1), "Thm3(c) c2 - c0 >= 0")
                    if P1 > Fraction(0, 1):
                        check(c2mc0 > Fraction(0, 1), "Thm3(c) P(1) > 0 => c2 - c0 > 0")
    print("[Section 4] Theorem 3 (crossing, Q(sqrt(3)) period-3 cycle, exact spiral, LQ Jury) PASSED.")


# ---------------------------------------------------------------------------
# Section 5: Theorem 4 — Exact maximally monotone phase transition at theta = 1
# ---------------------------------------------------------------------------

def run_section_5():
    # (1) Part (a): Exact rational purely-monotone Lyapunov at theta = 1, beta = 4/3
    def v6(entries):
        v = [Fraction(0, 1)] * 6
        for k, val in entries.items():
            v[k] = to_frac(val)
        return v

    def vs6_sub(u, v):
        return [a - b for a, b in zip(u, v, strict=True)]

    def vs6_add(u, v):
        return [a + b for a, b in zip(u, v, strict=True)]

    def sym6(u, v):
        return [[u[i] * v[j] + v[i] * u[j] for j in range(6)] for i in range(6)]

    def m6_add(A, B, c=Fraction(1, 1)):
        return [[A[i][j] + c * B[i][j] for j in range(6)] for i in range(6)]

    X = [v6({0: 1}), v6({0: 1, 1: 1}), v6({0: 1, 1: 1, 2: 1})]
    Y = [v6({3: 1}), v6({3: 1, 4: 1}), v6({3: 1, 4: 1, 5: 1})]
    U = [None, vs6_sub(v6({1: -1}), Y[0]), vs6_sub(v6({2: -1}), Y[1])]
    V = [None, vs6_add(vs6_add(v6({4: -1}), X[1]), v6({1: 1})), vs6_add(vs6_add(v6({5: -1}), X[2]), v6({2: 1}))]

    S_tot = [[Fraction(0, 1)] * 6 for _ in range(6)]
    S_tot = m6_add(S_tot, sym6(U[2], X[2]), Fraction(1, 1))
    S_tot = m6_add(S_tot, sym6(V[1], Y[1]), Fraction(1, 1))
    S_tot = m6_add(S_tot, sym6(vs6_sub(U[1], U[2]), vs6_sub(X[1], X[2])), Fraction(1, 2))

    M = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]
    N1 = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(1, 1), Fraction(0, 1)]]
    R = [[Fraction(2, 1), Fraction(1, 4)], [Fraction(1, 4), Fraction(-1, 6)]]

    V0 = [[Fraction(0, 1)] * 6 for _ in range(6)]
    V1 = [[Fraction(0, 1)] * 6 for _ in range(6)]
    z0, d1, d2, z1 = [0, 3], [1, 4], [2, 5], [[0, 1], [3, 4]]
    for i in range(2):
        for j in range(2):
            V0[z0[i]][z0[j]] += M[i][j]
            V0[z0[i]][d1[j]] += N1[i][j]
            V0[d1[j]][z0[i]] += N1[i][j]
            V0[d1[i]][d1[j]] += R[i][j]
            V1[d2[i]][d2[j]] += R[i][j]
            for a in z1[i]:
                for b in z1[j]:
                    V1[a][b] += M[i][j]
                V1[a][d2[j]] += N1[i][j]
                V1[d2[j]][a] += N1[i][j]

    Diff = m6_add(m6_add(V0, V1, Fraction(-1, 1)), S_tot, Fraction(-1, 1))
    check(all(Diff[r][c] == Fraction(0, 1) and Diff[c][r] == Fraction(0, 1) for r in (0, 3) for c in range(6)), "Thm4(a) anchor vanish")

    idx4 = [1, 2, 4, 5]
    W1 = [[Diff[i][j] for j in idx4] for i in idx4]
    inv_b = Fraction(3, 4)
    Ws = [[W1[i][j] * (inv_b if (i >= 2 and j >= 2) else Fraction(1, 1)) for j in range(4)] for i in range(4)]
    vs4 = [Fraction(1, 1), Fraction(-1, 1), Fraction(2, 1), Fraction(-2, 1)]
    check([sum(Ws[i][j] * vs4[j] for j in range(4)) for i in range(4)] == [Fraction(0, 1)] * 4, "Thm4(a) null vector vs4")

    Q3 = [[1, 1, 0, 0], [0, 0, 1, 1], [-2, 0, 1, 0]]
    M3 = [[sum(to_frac(Q3[a][i]) * Ws[i][j] * to_frac(Q3[b][j]) for i in range(4) for j in range(4)) for b in range(3)] for a in range(3)]
    m3_minors = [det_frac([[M3[i][j] for j in range(k)] for i in range(k)]) for k in range(1, 4)]
    check(m3_minors == [Fraction(1, 1), Fraction(1, 2), Fraction(25, 32)], "Thm4(a) M3 minors == [1, 1/2, 25/32]")
    By = [[W1[i][j] for j in range(2, 4)] for i in range(2, 4)]
    by_minors = [det_frac([[By[i][j] for j in range(k)] for i in range(k)]) for k in range(1, 3)]
    check(by_minors == [Fraction(5, 6), Fraction(5, 36)], "Thm4(a) By minors == [5/6, 5/36]")

    S_pos = m6_add(m6_add([[Fraction(0, 1)] * 6 for _ in range(6)], sym6(U[1], X[1]), Fraction(1, 4)), sym6(V[1], Y[1]), Fraction(3, 4))
    Vp6 = m6_add(V0, S_pos, Fraction(-1, 1))
    check(all(Vp6[r][c] == Fraction(0, 1) and Vp6[c][r] == Fraction(0, 1) for r in (2, 5) for c in range(6)), "Thm4(a) Vp independent of dx2,dy2")
    idx4v = [0, 1, 3, 4]
    Vp4 = [[Vp6[i][j] for j in idx4v] for i in idx4v]
    Vp4_s = [[Vp4[i][j] * (inv_b if (i >= 2 and j >= 2) else Fraction(1, 1)) for j in range(4)] for i in range(4)]
    vp_minors = [det_frac([[Vp4_s[i][j] for j in range(k)] for i in range(k)]) for k in range(1, 5)]
    check(vp_minors == [Fraction(1, 1), Fraction(15, 16), Fraction(21, 64), Fraction(73, 4096)], "Thm4(a) Vp4_s minors")
    Vy4 = [[Vp4[i][j] for j in range(2, 4)] for i in range(2, 4)]
    vy_minors = [det_frac([[Vy4[i][j] for j in range(k)] for i in range(k)]) for k in range(1, 3)]
    check(vy_minors == [Fraction(1, 1), Fraction(37, 48)], "Thm4(a) Vy4 minors")

    # (2) Part (b.1): Exact bivariate polynomial identity in Q[th, beta] for Schur-Cohn determinant
    # Represent bivariate polynomial in (th, beta) as dict {(i, j): Fraction}
    def b_add(f, g):
        out = dict(f)
        for k, v in g.items():
            out[k] = out.get(k, Fraction(0, 1)) + v
        return {k: v for k, v in out.items() if v != Fraction(0, 1)}

    def b_sub(f, g):
        out = dict(f)
        for k, v in g.items():
            out[k] = out.get(k, Fraction(0, 1)) - v
        return {k: v for k, v in out.items() if v != Fraction(0, 1)}

    def b_mul(f, g):
        out = {}
        for (i1, j1), v1 in f.items():
            for (i2, j2), v2 in g.items():
                key = (i1 + i2, j1 + j2)
                out[key] = out.get(key, Fraction(0, 1)) + v1 * v2
        return {k: v for k, v in out.items() if v != Fraction(0, 1)}

    # Elements of Q[th, beta][i*alpha] where (i*alpha)^2 = -th*beta: pairs (re, im_alpha)
    a2 = {(1, 1): Fraction(1, 1)}  # th * beta
    b_one = {(0, 0): Fraction(1, 1)}
    b_zero = {}

    def bc_sub(u, v):
        return (b_sub(u[0], v[0]), b_sub(u[1], v[1]))

    def bc_mul(u, v):
        return (b_sub(b_mul(u[0], v[0]), b_mul(a2, b_mul(u[1], v[1]))), b_add(b_mul(u[0], v[1]), b_mul(u[1], v[0])))

    def bc_conj(u):
        return (u[0], b_sub(b_zero, u[1]))

    def bc_norm2(u):
        return b_add(b_mul(u[0], u[0]), b_mul(a2, b_mul(u[1], u[1])))

    D = bc_mul((b_one, b_one), (b_one, b_one))
    P = (
        b_add({(0, 0): Fraction(-2, 1), (0, 1): Fraction(1, 1), (1, 1): Fraction(1, 1)}, b_zero),
        {(0, 0): Fraction(-2, 1)},
    )
    Q = (b_sub(b_one, a2), b_zero)

    diff_DQ = b_sub(bc_norm2(D), bc_norm2(Q))
    check(diff_DQ == {(1, 1): Fraction(4, 1)}, "Thm4(b.1) |D|^2 - |Q|^2 == 4*th*beta")

    cross = bc_sub(bc_mul(bc_conj(D), P), bc_mul(bc_conj(P), Q))
    expected_cross = (
        {(1, 1): Fraction(-4, 1)},
        {(1, 1): Fraction(2, 1), (0, 1): Fraction(-2, 1)},
    )
    check(cross == expected_cross, "Thm4(b.1) Dbar*P - Pbar*Q == -4*th*beta + 2*i*alpha*beta*(th-1)")

    J_poly = b_sub(b_mul(diff_DQ, diff_DQ), bc_norm2(cross))
    # Expected: -4 * beta^3 * th * (1 - th)^2 = -4*th*beta^3 + 8*th^2*beta^3 - 4*th^3*beta^3
    expected_J = {
        (1, 3): Fraction(-4, 1),
        (2, 3): Fraction(8, 1),
        (3, 3): Fraction(-4, 1),
    }
    check(J_poly == expected_J, "Thm4(b.1) exact Schur-Cohn determinant == -4*beta^3*th*(1-th)^2")

    # Also verify KKT uniqueness determinant beta*(1-th) != 0 and J < 0 at rational test points on both sides of th = 1
    for th in (Fraction(1, 100), Fraction(1, 2), Fraction(99, 100), Fraction(101, 100), Fraction(2, 1)):
        for beta in (Fraction(1, 1000), Fraction(1, 2), Fraction(2, 1)):
            kkt_det = beta * (Fraction(1, 1) - th)
            j_val = Fraction(-4, 1) * (beta ** 3) * th * ((Fraction(1, 1) - th) ** 2)
            check(kkt_det != Fraction(0, 1) and j_val < Fraction(0, 1), f"Thm4(b.1) th={th}, beta={beta}")

    # (3) Part (a.i): beta = 0 (L = 0) decoupled firmly nonexpansive resolvents for arbitrary theta in R
    # At L = 0, u_1 = -dx_1 and v_1 = -dy_1 independently of theta, so
    # ||x_0||^2 - ||x_1||^2 - 2<u_1, x_1> == ||dx_1||^2 and ||y_0||^2 - ||y_1||^2 - 2<v_1, y_1> == ||dy_1||^2.
    U1_dec = v6({1: -1})
    V1_dec = v6({4: -1})
    # Note sym6(a, a) represents 2*||a||^2, so sym6(X0,X0) - sym6(X1,X1) - 2*sym6(U1,X1) == sym6(dx1,dx1)
    dx1_v = v6({1: 1})
    dy1_v = v6({4: 1})
    dec_x_lhs = m6_add(
        m6_add(sym6(X[0], X[0]), sym6(X[1], X[1]), Fraction(-1, 1)),
        sym6(U1_dec, X[1]),
        Fraction(-2, 1),
    )
    dec_y_lhs = m6_add(
        m6_add(sym6(Y[0], Y[0]), sym6(Y[1], Y[1]), Fraction(-1, 1)),
        sym6(V1_dec, Y[1]),
        Fraction(-2, 1),
    )
    check(dec_x_lhs == sym6(dx1_v, dx1_v), "Thm4(a.i) beta=0 primal resolvent firm nonexpansiveness")
    check(dec_y_lhs == sym6(dy1_v, dy1_v), "Thm4(a.i) beta=0 dual resolvent firm nonexpansiveness")

    # (4) Parts (b.2) & (b.3): Exact rational analysis of scalar bilinear matrix
    # T_tilde(th, beta) = [[1, -1], [beta, 1 - (1+th)*beta]] (similar to T_MM via diag(1, sqrt(beta)))
    def mat2_mul(A, B):
        return [
            [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
            [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
        ]

    def mat2_vec(A, v):
        return [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]]

    def t_tilde(th_val, b_val):
        return [
            [Fraction(1, 1), Fraction(-1, 1)],
            [b_val, Fraction(1, 1) - (Fraction(1, 1) + th_val) * b_val],
        ]

    def char_poly_2(M):
        tr = M[0][0] + M[1][1]
        dt = M[0][0] * M[1][1] - M[0][1] * M[1][0]
        return [dt, -tr, Fraction(1, 1)]

    # Part (b.3): theta = 1 converse for beta >= 4/3: p(-1) == 4 - 3*beta
    # Verify exact polynomial p(-1) in beta: 1 + (2 - 2*beta) + (1 - beta) == 4 - 3*beta
    p_m1_th1 = p_add(p_add(ONE, [Fraction(2, 1), Fraction(-2, 1)]), [Fraction(1, 1), Fraction(-1, 1)])
    check(p_m1_th1 == [Fraction(4, 1), Fraction(-3, 1)], "Thm4(b.3) theta=1 p(-1) == 4 - 3*beta")
    T_1_43 = t_tilde(Fraction(1, 1), Fraction(4, 3))
    cp_1_43 = char_poly_2(T_1_43)
    check(p_eval(cp_1_43, Fraction(-1, 1)) == Fraction(0, 1), "Thm4(b.3) (1, 4/3) p(-1) == 0")
    check(mat2_vec(T_1_43, [Fraction(1, 1), Fraction(2, 1)]) == [Fraction(-1, 1), Fraction(-2, 1)], "Thm4(b.3) (1, 4/3) exact period-2 eigenvector")
    for b_hi in (Fraction(401, 300), Fraction(3, 2), Fraction(2, 1)):
        cp_hi = char_poly_2(t_tilde(Fraction(1, 1), b_hi))
        check(p_eval(cp_hi, Fraction(-1, 1)) == Fraction(4, 1) - Fraction(3, 1) * b_hi and p_eval(cp_hi, Fraction(-1, 1)) < Fraction(0, 1), f"Thm4(b.3) theta=1 beta={b_hi} p(-1) < 0")

    # Part (b.2): For th <= 0, beta > 0, det(T_MM) == 1 - th*beta >= 1
    for th in (Fraction(-2, 1), Fraction(-1, 10), Fraction(0, 1)):
        for beta in (Fraction(1, 100), Fraction(1, 1)):
            Tm = t_tilde(th, beta)
            det_T = Tm[0][0] * Tm[1][1] - Tm[0][1] * Tm[1][0]
            check(det_T == Fraction(1, 1) - th * beta and det_T >= Fraction(1, 1), f"Thm4(b.2) det(T) >= 1 at th={th}")

    # (0, 1): unit-circle rotation with eigenvalues e^{\pm i*pi/3} (p(lam) = lam^2 - lam + 1, T^3 = -I, T^6 = I)
    I2 = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]
    neg_I2 = [[Fraction(-1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(-1, 1)]]
    T_0_1 = t_tilde(Fraction(0, 1), Fraction(1, 1))
    check(char_poly_2(T_0_1) == [Fraction(1, 1), Fraction(-1, 1), Fraction(1, 1)], "Thm4(b.2) (0, 1) char poly == lam^2 - lam + 1")
    T_0_1_2 = mat2_mul(T_0_1, T_0_1)
    T_0_1_3 = mat2_mul(T_0_1_2, T_0_1)
    T_0_1_6 = mat2_mul(T_0_1_3, T_0_1_3)
    check(T_0_1_3 == neg_I2 and T_0_1_6 == I2, "Thm4(b.2) (0, 1) exact period-6 unit-circle rotation")

    # (0, 4): Jordan block at -1 (period-2 orbit and linear growth)
    T_0_4 = t_tilde(Fraction(0, 1), Fraction(4, 1))
    check(char_poly_2(T_0_4) == [Fraction(1, 1), Fraction(2, 1), Fraction(1, 1)], "Thm4(b.2) (0, 4) char poly == (lam+1)^2")
    check(mat2_vec(T_0_4, [Fraction(1, 1), Fraction(2, 1)]) == [Fraction(-1, 1), Fraction(-2, 1)], "Thm4(b.2) (0, 4) period-2 eigenvector")
    T_0_4_pI = [[T_0_4[i][j] + I2[i][j] for j in range(2)] for i in range(2)]
    check(T_0_4_pI != [[Fraction(0, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(0, 1)]], "Thm4(b.2) (0, 4) T+I != 0")
    check(mat2_mul(T_0_4_pI, T_0_4_pI) == [[Fraction(0, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(0, 1)]], "Thm4(b.2) (0, 4) (T+I)^2 == 0")

    # (0, 9/2): eigenvalues -1/2 (stable eigenspace!) and -2 (unstable)
    T_0_92 = t_tilde(Fraction(0, 1), Fraction(9, 2))
    check(
        char_poly_2(T_0_92) == p_mul([Fraction(1, 2), Fraction(1, 1)], [Fraction(2, 1), Fraction(1, 1)]),
        "Thm4(b.2) (0, 9/2) char poly == (lam + 1/2)(lam + 2)",
    )
    check(
        mat2_vec(T_0_92, [Fraction(2, 1), Fraction(3, 1)]) == [Fraction(-1, 1), Fraction(-3, 2)],
        "Thm4(b.2) (0, 9/2) stable -1/2 eigenspace",
    )
    check(
        mat2_vec(T_0_92, [Fraction(1, 1), Fraction(3, 1)]) == [Fraction(-2, 1), Fraction(-6, 1)],
        "Thm4(b.2) (0, 9/2) unstable -2 eigenspace",
    )

    # (-1/6, 9): eigenvalues -1/2 (stable eigenspace!) and -5 (unstable)
    T_m16_9 = t_tilde(Fraction(-1, 6), Fraction(9, 1))
    check(
        char_poly_2(T_m16_9) == p_mul([Fraction(1, 2), Fraction(1, 1)], [Fraction(5, 1), Fraction(1, 1)]),
        "Thm4(b.2) (-1/6, 9) char poly == (lam + 1/2)(lam + 5)",
    )
    check(
        mat2_vec(T_m16_9, [Fraction(2, 1), Fraction(3, 1)]) == [Fraction(-1, 1), Fraction(-3, 2)],
        "Thm4(b.2) (-1/6, 9) stable -1/2 eigenspace",
    )
    check(
        mat2_vec(T_m16_9, [Fraction(1, 1), Fraction(6, 1)]) == [Fraction(-5, 1), Fraction(-30, 1)],
        "Thm4(b.2) (-1/6, 9) unstable -5 eigenspace",
    )
    print("[Section 5] Theorem 4 (maximally monotone phase transition at theta = 1) PASSED.")


def main():
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    run_section_5()
    print(f"ALL VERIFICATIONS PASSED ({_CHECKS_PASSED} exact rational checks).")


if __name__ == "__main__":
    main()
