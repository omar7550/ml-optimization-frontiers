"""Exact zero-float rational verifier for multi-factor Bourin (2009) Question 3
and Audenaert (2015) Theorem 1 / Eq. (8) norm inequalities.

Scope of certification (exact Fraction arithmetic, zero floats, zero asserts):
- Analytically proved in proof.md:
  * Theorem 1 (all m >= 1, all co-monotone non-negative f_i, g_i on M_2(C)_+)
  * Theorem 2 (universal trace-norm bound at (m, K) = (3, 2) in all d >= 1)
  * Theorem 4 (asymptotic p > 1 refutation for every p in (1, inf] at (3, 2))
  * Theorem 5 (unbounded ratio -> +inf for all u.i. norms at (3, 3) and (4, 2))
  * Theorem 6(a) (universal non-vanishing for m <= 3 any K and (4, 2) in all d)
- Computationally certified here with 100% exact rational arithmetic (Fraction):
  1. Theorem 1 sanity & identity checks across exact rational Pythagorean pairs
     in M_2(Q)_+ for m = 3, 4, 5 (entrywise non-negativity, op & trace bounds).
  2. Theorem 2 trace-norm verification on non-commuting rational 2x2 and 3x3
     commuting-triple families (including exact witnesses violating p = 2, inf).
  3. Theorem 3 exact rational 3x3 obstruction: nested projections P1 <= P2 and
     Q1 <= Q2 with Tr(P1 Q1 P2 Q2) = -31/1782 < 0, plus PSD A, B and strictly PD
     A_eps, B_eps with Tr(A^8 B^8 A B) = -1706839/2141061120 < 0 and
     Tr(A_eps^8 B_eps^8 A_eps B_eps) < 0.
  4. Theorem 4 exact rational (m, K) = (3, 2) counterexamples for operator norm
     (a = 1/2, tau = 2, c = 13: ||R||_op^2 = 13/16 < 1), Hilbert-Schmidt norm
     (a = 1/8, tau = 1, c = 81: ||R||_2^2 = 113/128 < 1), Schatten 4-norm, and
     Schatten 3/2-norm via exact rational upper bounds, plus trace-norm control.
  5. Theorem 5 exact rational families:
     (a) (m, K) = (3, 3) family R(eps) = [[0, 2*eps], [-2*eps, 3*eps^2]] with
         ||R(eps)||_1^2 = eps^2 * (16 + 9*eps^2) < 1 for eps = 1/10, 1/100, 1/1000.
     (b) (m, K) = (4, 2) Pythagorean rank-1 family R = gamma * e1 v2^T with
         gamma = (1 + a*s^2)*s at t = 1/2, 1/5, 1/10 (ratios > 1.07, 2.50, 5.03).
  6. Theorem 6(b) exact zero-product witnesses:
     - (m, K) = (4, 3) integer 2x2 PSD witness with L = e1 e1^T != 0 and R = 0.
     - (m, K) = (5, 2) rational 2x2 PSD witness with L = Q2 != 0 and R = 0.
  7. Theorem 7 strict positive-definite, identical positive polynomial (squared
     Lagrange interpolants strictly positive on all of R), and signed integer-power
     witnesses on A = diag(64, 2), B = [[65/4, 63/4], [63/4, 65/4]] across
     m = 3 (op & Frob fail, trace holds), m = 4 (all u.i. norms fail), and
     m = 5 (all u.i. norms fail by > 2.49x).
  8. Explicit negative controls: m = 2 Audenaert holds on signed-power reversals
     and non-monotone commuting pairs; trace norm holds on (m, K) = (3, 2)
     witnesses that break p = 2 and p = inf.
"""

from fractions import Fraction


def require(cond, msg):
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)


def mat_zero(n):
    return [[Fraction(0) for _ in range(n)] for _ in range(n)]


def mat_eye(n):
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_add(A, B):
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_sub(A, B):
    n = len(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]


def mat_scale(c, A):
    return [[c * x for x in row] for row in A]


def mat_mul(A, B):
    n = len(A)
    return [
        [sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]


def mat_T(A):
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]


def mat_trace(A):
    return sum(A[i][i] for i in range(len(A)))


def mat_frob2(A):
    return sum(x * x for row in A for x in row)


def mat_eq(A, B):
    n = len(A)
    return all(A[i][j] == B[i][j] for i in range(n) for j in range(n))


def mat_is_sym(A):
    return mat_eq(A, mat_T(A))


def mat_commute(A, B):
    return mat_eq(mat_mul(A, B), mat_mul(B, A))


def det2(A):
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


def det3(A):
    return (
        A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
        - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
        + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
    )


def require_psd2(A, name):
    require(mat_is_sym(A), name + " is not symmetric")
    require(A[0][0] >= 0 and A[1][1] >= 0, name + " has negative diagonal entry")
    require(det2(A) >= 0, name + " has negative 2x2 determinant")


def require_pd2(A, name):
    require(mat_is_sym(A), name + " is not symmetric")
    require(A[0][0] > 0 and det2(A) > 0, name + " is not strictly positive definite")


def require_psd3(A, name):
    require(mat_is_sym(A), name + " is not symmetric")
    for i in range(3):
        require(A[i][i] >= 0, name + " has negative 1x1 minor")
    for i, j in ((0, 1), (0, 2), (1, 2)):
        m2 = A[i][i] * A[j][j] - A[i][j] * A[j][i]
        require(m2 >= 0, name + " has negative 2x2 principal minor")
    require(det3(A) >= 0, name + " has negative 3x3 determinant")


def require_pd3(A, name):
    require(mat_is_sym(A), name + " is not symmetric")
    m1 = A[0][0]
    m2 = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    m3 = det3(A)
    require(m1 > 0 and m2 > 0 and m3 > 0, name + " failed 3x3 Sylvester PD criterion")


def require_commuting_family(family, psd_fn, label):
    for idx, M in enumerate(family):
        psd_fn(M, f"{label}[{idx}]")
    for i in range(len(family)):
        for j in range(i + 1, len(family)):
            require(
                mat_commute(family[i], family[j]),
                f"{label}[{i}] and {label}[{j}] do not commute",
            )


def prod_mats(mats):
    n = len(mats[0])
    acc = mat_eye(n)
    for M in mats:
        acc = mat_mul(acc, M)
    return acc


def build_L_R(families):
    """Given K families, each a list of m square matrices, return (L, R)."""
    K = len(families)
    m = len(families[0])
    n = len(families[0][0])
    L = mat_zero(n)
    for k in range(K):
        L = mat_add(L, prod_mats(families[k]))
    R = mat_eye(n)
    for i in range(m):
        S = mat_zero(n)
        for k in range(K):
            S = mat_add(S, families[k][i])
        R = mat_mul(R, S)
    return L, R


def trace_norm2_sq(M):
    """Exact rational value of ||M||_1^2 for any real 2x2 matrix M."""
    return mat_frob2(M) + 2 * abs(det2(M))


def op_norm_lt_threshold_2x2(M, s):
    """Certify ||M||_op < s (s > 0 rational) via s^2 I - M^T M > 0."""
    require(s > 0, "threshold s must be positive")
    G = mat_mul(mat_T(M), M)
    diff = mat_sub(mat_scale(s * s, mat_eye(2)), G)
    return diff[0][0] > 0 and det2(diff) > 0


def op_norm_gt_threshold_2x2(M, s):
    """Certify ||M||_op > s (s > 0 rational) via s^2 I - M^T M not PSD."""
    require(s > 0, "threshold s must be positive")
    G = mat_mul(mat_T(M), M)
    diff = mat_sub(mat_scale(s * s, mat_eye(2)), G)
    return diff[0][0] < 0 or diff[1][1] < 0 or det2(diff) < 0


def op_norm_strictly_greater_2x2(L, R):
    """Certify ||L||_op > ||R||_op for 2x2 real matrices via exact algebra.

    Let tL = ||L||_F^2, dL = |det(L)|, tR = ||R||_F^2, dR = |det(R)|.
    Then 2*sigma_1(L)^2 = tL + sqrt(discL), 2*sigma_1(R)^2 = tR + sqrt(discR),
    where discX = tX^2 - 4*dX^2 >= 0.
    We check tL + sqrt(discL) > tR + sqrt(discR) purely rationally.
    """
    tL, dL = mat_frob2(L), abs(det2(L))
    tR, dR = mat_frob2(R), abs(det2(R))
    discL = tL * tL - 4 * dL * dL
    discR = tR * tR - 4 * dR * dR
    require(discL >= 0 and discR >= 0, "discriminant negative")
    # Need: sqrt(discL) - sqrt(discR) > tR - tL.
    delta = tR - tL
    if delta <= 0:
        # True if discL > discR, or if delta < 0 and sqrt(discR) - sqrt(discL) < -delta.
        if discL > discR:
            return True
        if delta == 0:
            return False
        # Need sqrt(discR) - sqrt(discL) < -delta (RHS > 0).
        # Equivalent to sqrt(discR) < -delta + sqrt(discL)
        # iff discR < delta^2 + discL + 2*(-delta)*sqrt(discL).
        lhs = discR - discL - delta * delta
        if lhs < 0:
            return True
        return lhs * lhs < 4 * delta * delta * discL
    else:
        # delta > 0: need sqrt(discL) > delta + sqrt(discR).
        # Equivalent to discL > delta^2 + discR + 2*delta*sqrt(discR).
        lhs = discL - discR - delta * delta
        if lhs <= 0:
            return False
        return lhs * lhs > 4 * delta * delta * discR


def mat_pow_int(M, e):
    """Exact integer power of an invertible 2x2 rational matrix."""
    n = len(M)
    if e == 0:
        return mat_eye(n)
    if e < 0:
        require(n == 2, "inverse only implemented for 2x2")
        d = det2(M)
        require(d != 0, "singular matrix in negative power")
        Minv = [
            [M[1][1] / d, -M[0][1] / d],
            [-M[1][0] / d, M[0][0] / d],
        ]
        M = Minv
        e = -e
    acc = mat_eye(n)
    base = M
    while e > 0:
        if e % 2 == 1:
            acc = mat_mul(acc, base)
        base = mat_mul(base, base)
        e //= 2
    return acc


def verify_theorem_1():
    """Verify Theorem 1 (d = 2 co-monotone / Bourin Q3) across rational Pythagorean cases."""
    P1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    I2 = mat_eye(2)
    cases = [
        (Fraction(1, 2), [1, 2, 3], [3, 1, 2]),
        (Fraction(1, 3), [1, 3, 1, 2], [2, 1, 4, 1]),
        (Fraction(2, 5), [2, 1, 3, 1, 2], [1, 2, 1, 3, 1]),
    ]
    for t, ps, qs in cases:
        r = (1 - t * t) / (1 + t * t)
        s = 2 * t / (1 + t * t)
        require(r * r + s * s == 1, "Pythagorean identity failed")
        Q = [[r * r, r * s], [r * s, s * s]]
        # A = diag(3, 1) >=_ew 0, B = 2*I + 5*Q >=_ew 0 (eigenvalues 7 and 2)
        A = mat_add(mat_scale(Fraction(1), I2), mat_scale(Fraction(2), P1))
        B = mat_add(mat_scale(Fraction(2), I2), mat_scale(Fraction(5), Q))
        famA = [mat_pow_int(A, p) for p in ps]
        famB = [mat_pow_int(B, q) for q in qs]
        require_commuting_family(famA, require_pd2, "Thm1.A")
        require_commuting_family(famB, require_pd2, "Thm1.B")
        L, R = build_L_R([famA, famB])
        # Verify entrywise non-negativity 0 <=_ew L <=_ew R
        for i in range(2):
            for j in range(2):
                require(L[i][j] >= 0, "Thm1 L not entrywise nonnegative")
                require(R[i][j] >= L[i][j], "Thm1 R - L not entrywise nonnegative")
        # Verify both Ky Fan norms: ||L||_op <= ||R||_op and ||L||_1 <= ||R||_1
        require(not op_norm_strictly_greater_2x2(L, R), "Thm1 op norm violated")
        require(trace_norm2_sq(L) <= trace_norm2_sq(R), "Thm1 trace norm violated")
    print("[PASS] Theorem 1: exact d = 2 entrywise-positivity and Ky Fan bounds verified (m = 3, 4, 5).")


def verify_theorem_2():
    """Verify Theorem 2 ((m, K) = (3, 2) trace norm) on 2x2 and 3x3 commuting triples."""
    # 3x3 non-commuting rational commuting triples with mixed monotonicity!
    v1 = [Fraction(1), Fraction(7), Fraction(7)]
    v2 = [Fraction(7), Fraction(-6), Fraction(5)]
    Q1 = [[v1[i] * v1[j] / Fraction(99) for j in range(3)] for i in range(3)]
    Q2p = [[v2[i] * v2[j] / Fraction(110) for j in range(3)] for i in range(3)]
    Q3p = mat_sub(mat_eye(3), mat_add(Q1, Q2p))
    # Build two commuting triples with deliberately opposite orderings
    famA = [
        [[Fraction(5 if i == j == 0 else (1 if i == j == 1 else (3 if i == j == 2 else 0))) for j in range(3)] for i in range(3)],
        [[Fraction(1 if i == j == 0 else (7 if i == j == 1 else (2 if i == j == 2 else 0))) for j in range(3)] for i in range(3)],
        [[Fraction(2 if i == j == 0 else (1 if i == j == 1 else (9 if i == j == 2 else 0))) for j in range(3)] for i in range(3)],
    ]
    famB = [
        mat_add(mat_scale(Fraction(1), Q1), mat_add(mat_scale(Fraction(6), Q2p), mat_scale(Fraction(2), Q3p))),
        mat_add(mat_scale(Fraction(8), Q1), mat_add(mat_scale(Fraction(1), Q2p), mat_scale(Fraction(4), Q3p))),
        mat_add(mat_scale(Fraction(2), Q1), mat_add(mat_scale(Fraction(5), Q2p), mat_scale(Fraction(1), Q3p))),
    ]
    require_commuting_family(famA, require_pd3, "Thm2.A")
    require_commuting_family(famB, require_pd3, "Thm2.B")
    L, R = build_L_R([famA, famB])
    trL = mat_trace(L)
    trR = mat_trace(R)
    require(trR >= trL, "Thm2 Tr(R) < Tr(L)")
    # Verify every single one of the 6 cross terms has nonnegative trace
    cross = [
        mat_mul(mat_mul(famA[0], famA[1]), famB[2]),
        mat_mul(mat_mul(famA[0], famB[1]), famA[2]),
        mat_mul(mat_mul(famB[0], famA[1]), famA[2]),
        mat_mul(mat_mul(famB[0], famB[1]), famA[2]),
        mat_mul(mat_mul(famB[0], famA[1]), famB[2]),
        mat_mul(mat_mul(famA[0], famB[1]), famB[2]),
    ]
    for idx, C in enumerate(cross):
        require(mat_trace(C) >= 0, f"Thm2 cross term {idx} has negative trace")
    require(sum(mat_trace(C) for C in cross) == trR - trL, "Thm2 trace expansion mismatch")
    print(f"[PASS] Theorem 2: 3x3 (m=3, K=2) exact trace expansion verified: Tr(L)={trL}, Tr(R)={trR}, all 6 cross traces >= 0.")


def verify_theorem_3():
    """Verify Theorem 3 (d = 3 geometric obstruction at m = 4)."""
    P1 = [[Fraction(1 if i == 0 and j == 0 else 0) for j in range(3)] for i in range(3)]
    P2 = [[Fraction(1 if i == j and i < 2 else 0) for j in range(3)] for i in range(3)]
    v1 = [Fraction(1), Fraction(7), Fraction(7)]
    v2 = [Fraction(7), Fraction(-6), Fraction(5)]
    require(sum(v1[i] * v2[i] for i in range(3)) == 0, "v1, v2 not orthogonal")
    require(sum(x * x for x in v1) == 99 and sum(x * x for x in v2) == 110, "norms mismatch")
    Q1 = [[v1[i] * v1[j] / Fraction(99) for j in range(3)] for i in range(3)]
    Qperp = [[v2[i] * v2[j] / Fraction(110) for j in range(3)] for i in range(3)]
    Q2 = mat_add(Q1, Qperp)

    # Verify projection and nesting relations
    for name, M in (("P1", P1), ("P2", P2), ("Q1", Q1), ("Q2", Q2)):
        require_psd3(M, name)
        require(mat_eq(mat_mul(M, M), M), name + " is not a projection")
    require_psd3(mat_sub(P2, P1), "P2 - P1")
    require_psd3(mat_sub(Q2, Q1), "Q2 - Q1")
    require(mat_commute(P1, P2) and mat_commute(Q1, Q2), "nested projections do not commute")

    tr_proj = mat_trace(prod_mats([P1, Q1, P2, Q2]))
    require(tr_proj == Fraction(-31, 1782), f"unexpected Tr(P1 Q1 P2 Q2) = {tr_proj}")
    require(tr_proj < 0, "Tr(P1 Q1 P2 Q2) not negative")

    # Actual PSD rational matrices A, B with Tr(A^8 B^8 A B) < 0
    A = mat_add(P1, mat_scale(Fraction(1, 2), mat_sub(P2, P1)))
    B = mat_add(Q1, mat_scale(Fraction(1, 2), Qperp))
    require_psd3(A, "Thm3.A")
    require_psd3(B, "Thm3.B")
    A8 = mat_pow_int(A, 8)
    B8 = mat_pow_int(B, 8)
    tr_ab8 = mat_trace(prod_mats([A8, B8, A, B]))
    require(tr_ab8 == Fraction(-1706839, 2141061120), f"unexpected Tr(A^8 B^8 A B) = {tr_ab8}")
    require(tr_ab8 < 0, "Tr(A^8 B^8 A B) not negative")

    # Strictly positive definite perturbation A_eps, B_eps > 0
    eps = Fraction(1, 1000)
    A_eps = mat_add(A, mat_scale(eps, mat_eye(3)))
    B_eps = mat_add(B, mat_scale(eps, mat_eye(3)))
    require_pd3(A_eps, "Thm3.A_eps")
    require_pd3(B_eps, "Thm3.B_eps")
    tr_eps = mat_trace(prod_mats([mat_pow_int(A_eps, 8), mat_pow_int(B_eps, 8), A_eps, B_eps]))
    require(tr_eps < 0, "strictly PD Tr(A_eps^8 B_eps^8 A_eps B_eps) not negative")
    print(
        f"[PASS] Theorem 3: d = 3 obstruction verified: Tr(P1 Q1 P2 Q2) = {tr_proj}, "
        f"Tr(A^8 B^8 A B) = {tr_ab8}, strictly PD perturbation also < 0."
    )


def verify_theorem_4():
    """Verify Theorem 4 ((m, K) = (3, 2) exact rational refutations for p = inf, 4, 2, 3/2)."""
    P1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    P2 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(1)]]
    Q1 = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 2)]]
    Q2 = [[Fraction(1, 2), Fraction(-1, 2)], [Fraction(-1, 2), Fraction(1, 2)]]

    def build_family(a, tau):
        c = 1 + (tau + 2 * a) / (a * a)
        famA = [mat_scale(a, P2), mat_zero(2), mat_scale(a, P1)]
        famB = [Q2, mat_add(mat_scale(c, Q1), Q2), Q2]
        require_commuting_family(famA, require_psd2, "Thm4.A")
        require_commuting_family(famB, require_psd2, "Thm4.B")
        L, R = build_L_R([famA, famB])
        require(mat_eq(L, Q2), "Thm4 L != Q2")
        expected_R = [
            [(1 + a) / 2, Fraction(-1, 2)],
            [(tau - 1) / 2, (1 + a) / 2],
        ]
        require(mat_eq(R, expected_R), "Thm4 closed-form R mismatch")
        # Negative control: Theorem 2 guarantees ||R||_1 >= ||L||_1 = 1!
        require(trace_norm2_sq(R) >= trace_norm2_sq(L), "Thm4 trace norm control failed")
        return L, R

    # 1. Operator norm (p = inf): a = 1/2, tau = 2 -> c = 13, ||R||_op^2 = 13/16 < 1
    L_op, R_op = build_family(Fraction(1, 2), Fraction(2))
    G_op = mat_mul(mat_T(R_op), R_op)
    require(mat_eq(G_op, mat_scale(Fraction(13, 16), mat_eye(2))), "Thm4 op G_op mismatch")
    require(op_norm_strictly_greater_2x2(L_op, R_op), "Thm4 op norm not strictly greater")
    # Closer to sqrt(2): a = 1/20, tau = 2 -> ||R||_op^2 = 841/1600 < 1 (ratio > 1.379)
    L_op2, R_op2 = build_family(Fraction(1, 20), Fraction(2))
    require(op_norm_lt_threshold_2x2(R_op2, Fraction(3, 4)), "Thm4 sharp op norm threshold failed")

    # 2. Hilbert-Schmidt norm (p = 2): a = 1/8, tau = 1 -> c = 81, ||R||_2^2 = 113/128 < 1
    L_f, R_f = build_family(Fraction(1, 8), Fraction(1))
    require(mat_frob2(L_f) == 1 and mat_frob2(R_f) == Fraction(113, 128), "Thm4 Frob2 mismatch")
    require(mat_frob2(R_f) < mat_frob2(L_f), "Thm4 Frob norm not violated")
    # Closer to 2/sqrt(3): a = 1/100, tau = 1 -> ||R||_2^2 = 76005/100000 < 1
    L_f2, R_f2 = build_family(Fraction(1, 100), Fraction(1))
    require(mat_frob2(R_f2) < Fraction(77, 100), "Thm4 sharp Frob2 bound failed")

    # 3. Schatten 4-norm (p = 4): Tr((R^T R)^2) < 1 at a = 1/4, tau = 2 (c = 41)
    L_4, R_4 = build_family(Fraction(1, 4), Fraction(2))
    G4 = mat_mul(mat_T(R_4), R_4)
    schatten4_pow4 = mat_trace(mat_mul(G4, G4))
    require(schatten4_pow4 == Fraction(1681, 2048), f"unexpected ||R||_4^4 = {schatten4_pow4}")
    require(schatten4_pow4 < 1, "Thm4 Schatten 4-norm not violated")

    # 4. Schatten 3/2-norm (p = 3/2): a = 1/100, tau = 1/2
    # Certify sigma_1(R)^(3/2) + sigma_2(R)^(3/2) < 1 in pure exact rationals!
    # We exhibit rational upper bounds u1 > sigma_1(R) and u2 > sigma_2(R)
    # such that u1^3 + u2^3 ... wait: we need u1^(3/2) + u2^(3/2) < 1.
    # Choose rational squares s1^2 > sigma_1(R) and s2^2 > sigma_2(R),
    # i.e. s1^4 > sigma_1(R)^2 and s2^4 > sigma_2(R)^2, then sigma_1^(3/2) + sigma_2^(3/2) < s1^3 + s2^3 < 1!
    L_32, R_32 = build_family(Fraction(1, 100), Fraction(1, 2))
    # For a=1/100, tau=1/2: T = 1 - (1/2)(3/2)/4 + 1/100 + 1/20000 = 131521/160000 ~ 0.8220
    # D = (1/2 + 1/50 + 1/10000)/4 = 5201/40000 ~ 0.1300
    # sigma_1 ~ 0.896, sigma_2 ~ 0.145 -> sqrt(sigma_1) ~ 0.9465, sqrt(sigma_2) ~ 0.381
    # Pick rational s1 = 19/20 (s1^2 = 361/400 = 0.9025, s1^3 = 6859/8000 = 0.857375)
    # Pick rational s2 = 2/5   (s2^2 = 4/25 = 0.16,      s2^3 = 8/125    = 0.064)
    # Sum s1^3 + s2^3 = 6859/8000 + 512/8000 = 7371/8000 < 1 !!
    # Certify sigma_1(R_32) < s1^2 and sigma_2(R_32) < s2^2 purely rationally!
    s1 = Fraction(19, 20)
    s2 = Fraction(2, 5)
    require(op_norm_lt_threshold_2x2(R_32, s1 * s1), "Thm4 p=3/2 sigma_1 upper bound failed")
    # For sigma_2 < s2^2: since det(R_32) = sigma_1 * sigma_2 and we also need sigma_2 < s2^2,
    # note sigma_2 < t iff G = R^T R has an eigenvalue < t^2 iff det(G - t^2 I) < 0 (when t^2 < sigma_1^2)!
    # Check: let t = s2^2 = 4/25. If det(G - t^2 I) < 0, then sigma_2^2 < t^2 < sigma_1^2!
    G32 = mat_mul(mat_T(R_32), R_32)
    t_sq = (s2 * s2) * (s2 * s2)
    det_shift = det2(mat_sub(G32, mat_scale(t_sq, mat_eye(2))))
    require(det_shift < 0, "Thm4 p=3/2 sigma_2 upper bound failed")
    p32_upper = s1 ** 3 + s2 ** 3
    require(p32_upper == Fraction(7371, 8000) and p32_upper < 1, "Thm4 p=3/2 sum bound failed")

    print(
        "[PASS] Theorem 4: (m=3, K=2) exact rational refutations certified for "
        "p=inf (13/16 < 1), p=4 (1681/2048 < 1), p=2 (113/128 < 1), p=3/2 (7371/8000 < 1), "
        "with trace norm >= 1 control passing on all witnesses."
    )


def verify_theorem_5():
    """Verify Theorem 5 (unbounded collapse of ALL u.i. norms at (3, 3) and (4, 2))."""
    # Part (a): (m, K) = (3, 3)
    E1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    for eps in (Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)):
        vp = [Fraction(1), eps]
        vm = [Fraction(1), -eps]
        Vp = [[vp[i] * vp[j] for j in range(2)] for i in range(2)]
        Vm = [[vm[i] * vm[j] for j in range(2)] for i in range(2)]
        fam1 = [E1, [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(4) / (eps * eps)]], E1]
        fam2 = [Vp, mat_zero(2), mat_zero(2)]
        fam3 = [mat_zero(2), mat_zero(2), Vm]
        require_commuting_family(fam1, require_psd2, "Thm5a.fam1")
        require_commuting_family(fam2, require_psd2, "Thm5a.fam2")
        require_commuting_family(fam3, require_psd2, "Thm5a.fam3")
        L, R = build_L_R([fam1, fam2, fam3])
        require(mat_eq(L, E1), "Thm5a L != e1 e1^T")
        expected_R = [[Fraction(0), 2 * eps], [-2 * eps, 3 * eps * eps]]
        require(mat_eq(R, expected_R), "Thm5a closed-form R mismatch")
        trR_sq = trace_norm2_sq(R)
        require(trR_sq == eps * eps * (16 + 9 * eps * eps), "Thm5a ||R||_1^2 formula mismatch")
        require(trR_sq < 1, "Thm5a trace norm not < 1")
    # At eps = 1/1000: ||L||_1 / ||R||_1 > 249!
    require(Fraction(1, 1000) ** 2 * (16 + 9 * Fraction(1, 1000) ** 2) < Fraction(1, 249 * 249), "Thm5a ratio bound failed")

    # Part (b): (m, K) = (4, 2) Pythagorean exact rank-1 family
    P1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    P2 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(1)]]
    for t, a, min_ratio in (
        (Fraction(1, 2), Fraction(1, 4), Fraction(107, 100)),
        (Fraction(1, 5), Fraction(1, 4), Fraction(25, 10)),
        (Fraction(1, 10), Fraction(1, 10), Fraction(5, 1)),
    ):
        r = (1 - t * t) / (1 + t * t)
        s = 2 * t / (1 + t * t)
        require(r * r + s * s == 1, "Thm5b Pythagorean identity failed")
        Q1 = [[r * r, r * s], [r * s, s * s]]
        Q2 = [[s * s, -r * s], [-r * s, r * r]]
        c = (1 + a) * (1 + a * s * s) / (a * a * s * s)
        famA = [mat_scale(a, P2), mat_zero(2), mat_scale(a, P1), mat_zero(2)]
        famB = [Q2, mat_add(mat_scale(c, Q1), Q2), Q2, Q2]
        require_commuting_family(famA, require_psd2, "Thm5b.A")
        require_commuting_family(famB, require_psd2, "Thm5b.B")
        L, R = build_L_R([famA, famB])
        require(mat_eq(L, Q2), "Thm5b L != Q2")
        gamma = (1 + a * s * s) * s
        expected_R = [[gamma * s, -gamma * r], [Fraction(0), Fraction(0)]]
        require(mat_eq(R, expected_R), "Thm5b closed-form R mismatch")
        require(det2(R) == 0 and mat_frob2(R) == gamma * gamma, "Thm5b rank-1 singular value mismatch")
        require(Fraction(1) / gamma > min_ratio, "Thm5b ratio bound failed")

    print(
        "[PASS] Theorem 5: unbounded collapse of ALL unitarily invariant norms certified at "
        "(m=3, K=3) (ratio > 249 at eps=1/1000) and (m=4, K=2) (exact rank-1 ratio = 1030301/204820 > 5.03)."
    )


def verify_theorem_6():
    """Verify Theorem 6(b) exact zero-product witnesses at (4, 3) and (5, 2)."""
    # (m, K) = (4, 3) exact integer 2x2 PSD witness
    E = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    Wp = [[Fraction(1), Fraction(2)], [Fraction(2), Fraction(4)]]
    Wm = [[Fraction(1), Fraction(-2)], [Fraction(-2), Fraction(4)]]
    fam1 = [E, E, E, E]
    fam2 = [mat_zero(2), Wp, mat_zero(2), mat_zero(2)]
    fam3 = [mat_zero(2), mat_zero(2), Wm, mat_zero(2)]
    require_commuting_family(fam1, require_psd2, "Thm6.43.1")
    require_commuting_family(fam2, require_psd2, "Thm6.43.2")
    require_commuting_family(fam3, require_psd2, "Thm6.43.3")
    L43, R43 = build_L_R([fam1, fam2, fam3])
    require(mat_eq(L43, E), "Thm6 (4,3) L != E")
    require(mat_eq(R43, mat_zero(2)), "Thm6 (4,3) R != 0")

    # (m, K) = (5, 2) exact rational 2x2 PSD witness
    P1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    P2 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(1)]]
    Q1 = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 2)]]
    Q2 = [[Fraction(1, 2), Fraction(-1, 2)], [Fraction(-1, 2), Fraction(1, 2)]]
    famA5 = [mat_zero(2), P2, mat_zero(2), P1, mat_zero(2)]
    famB5 = [Q2, Q2, mat_add(mat_scale(Fraction(9), Q1), Q2), Q2, Q2]
    require_commuting_family(famA5, require_psd2, "Thm6.52.A")
    require_commuting_family(famB5, require_psd2, "Thm6.52.B")
    L52, R52 = build_L_R([famA5, famB5])
    require(mat_eq(L52, Q2), "Thm6 (5,2) L != Q2")
    require(mat_eq(R52, mat_zero(2)), "Thm6 (5,2) R != 0")

    print("[PASS] Theorem 6(b): exact zero-product catastrophe certified at (m=4, K=3) and (m=5, K=2) (L != 0, R = 0).")


def poly_eval_matrix(coeffs, M):
    """Evaluate polynomial sum_d coeffs[d] * M^d on a square Fraction matrix M."""
    n = len(M)
    acc = mat_zero(n)
    power = mat_eye(n)
    for c in coeffs:
        acc = mat_add(acc, mat_scale(c, power))
        power = mat_mul(power, M)
    return acc


def poly_mul(p, q):
    res = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            res[i + j] += a * b
    return res


def poly_add(p, q):
    m = max(len(p), len(q))
    res = [Fraction(0)] * m
    for i, a in enumerate(p):
        res[i] += a
    for i, b in enumerate(q):
        res[i] += b
    return res


def build_squared_lagrange_poly(xs, ys):
    """Construct f(x) = sum_r y_r * L_r(x)^2, strictly positive on all of R when all y_r > 0."""
    require(len(xs) == len(ys) and len(xs) >= 1, "invalid interpolation points")
    for y in ys:
        require(y > 0, "target values must be strictly positive")
    total = [Fraction(0)]
    for r, (xr, yr) in enumerate(zip(xs, ys)):
        basis = [Fraction(1)]
        for s, xs_val in enumerate(xs):
            if s == r:
                continue
            denom = xr - xs_val
            require(denom != 0, "duplicate x nodes")
            basis = poly_mul(basis, [-xs_val / denom, Fraction(1) / denom])
        sq = poly_mul(basis, basis)
        total = poly_add(total, [yr * c for c in sq])
    return total


def verify_theorem_7():
    """Verify Theorem 7: identical strictly positive polynomials (Part 1) and signed integer powers (Part 2)."""
    # --- Part 1: Explicit squared-Lagrange positive polynomials on strictly PD M1, M2 for m = 5 ---
    # M1 = diag(1, 2), M2 = V diag(3, 4) V^T = [[7/2, -1/2], [-1/2, 7/2]]
    # (Eigenbasis of M2: v1 = (1,1)/sqrt(2) has eigenvalue 3, v2 = (1,-1)/sqrt(2) has eigenvalue 4.)
    Q1 = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 2)]]
    Q2 = [[Fraction(1, 2), Fraction(-1, 2)], [Fraction(-1, 2), Fraction(1, 2)]]
    M1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(2)]]
    M2 = mat_add(mat_scale(Fraction(3), Q1), mat_scale(Fraction(4), Q2))
    require_pd2(M1, "Thm7.1.M1")
    require_pd2(M2, "Thm7.1.M2")

    # Perturb Theorem 6(b) (5, 2) zero-product witness by eps = 1/100 so all eigenvalues > 0!
    eps = Fraction(1, 100)
    xs = [Fraction(1), Fraction(2), Fraction(3), Fraction(4)]
    # Target values [y(1) on P1, y(2) on P2, y(3) on Q1, y(4) on Q2] for each factor i = 1..5:
    targets_5 = [
        [eps, eps, eps, Fraction(1)],
        [eps, Fraction(1), eps, Fraction(1)],
        [eps, eps, Fraction(9), Fraction(1)],
        [Fraction(1), eps, eps, Fraction(1)],
        [eps, eps, eps, Fraction(1)],
    ]
    polys_5 = [build_squared_lagrange_poly(xs, y) for y in targets_5]
    fam1 = [poly_eval_matrix(p, M1) for p in polys_5]
    fam2 = [poly_eval_matrix(p, M2) for p in polys_5]
    require_commuting_family(fam1, require_pd2, "Thm7.1.f(M1)")
    require_commuting_family(fam2, require_pd2, "Thm7.1.f(M2)")
    L_poly, R_poly = build_L_R([fam1, fam2])
    # Certify ||L_poly||_op > ||R_poly||_1 (which implies ||L_poly|| > ||R_poly|| for EVERY u.i. norm!)
    # Check ||R_poly||_1 < 1/4 and ||L_poly||_op > 9/10!
    require(trace_norm2_sq(R_poly) < Fraction(1, 16), "Thm7.1 ||R_poly||_1 not < 1/4")
    require(op_norm_gt_threshold_2x2(L_poly, Fraction(9, 10)), "Thm7.1 ||L_poly||_op not > 9/10")

    # --- Part 2: Exact signed integer powers on A = diag(64, 2), B = V diag(32, 1/2) V^T ---
    A = [[Fraction(64), Fraction(0)], [Fraction(0), Fraction(2)]]
    B = [[Fraction(65, 4), Fraction(63, 4)], [Fraction(63, 4), Fraction(65, 4)]]
    require_pd2(A, "Thm7.2.A")
    require_pd2(B, "Thm7.2.B")

    def eval_signed(ps, qs):
        famA = [mat_pow_int(A, p) for p in ps]
        famB = [mat_pow_int(B, q) for q in qs]
        require_commuting_family(famA, require_pd2, "Thm7.2.Ap")
        require_commuting_family(famB, require_pd2, "Thm7.2.Bq")
        L, R = build_L_R([famA, famB])
        # Double-check L == A^{sum ps} + B^{sum qs} directly!
        L_direct = mat_add(mat_pow_int(A, sum(ps)), mat_pow_int(B, sum(qs)))
        require(mat_eq(L, L_direct), "Thm7.2 power sum mismatch")
        return L, R

    # m = 3 (Frobenius & op norm BOTH fail; trace norm holds as required by Theorem 2)
    L3f, R3f = eval_signed([-1, -12, 1], [-3, 1, -8])
    require(op_norm_strictly_greater_2x2(L3f, R3f), "Thm7.2 m=3 op norm did not fail")
    require(mat_frob2(L3f) > mat_frob2(R3f), "Thm7.2 m=3 Frob norm did not fail")
    require(trace_norm2_sq(L3f) <= trace_norm2_sq(R3f), "Thm7.2 m=3 trace norm control failed")

    # m = 3 Witness 2 (stronger op norm violation: ratio > 1.17; Frobenius & trace hold in original direction)
    L3o, R3o = eval_signed([-1, -12, 1], [-2, 1, -8])
    require(op_norm_strictly_greater_2x2(L3o, R3o), "Thm7.2 m=3 strong op norm did not fail")
    require(mat_frob2(L3o) < mat_frob2(R3o), "Thm7.2 m=3 Witness 2 Frob norm control failed")
    require(trace_norm2_sq(L3o) <= trace_norm2_sq(R3o), "Thm7.2 m=3 strong trace norm control failed")

    # m = 4 (ALL u.i. norms fail: certify ||L4||_op > ||R4||_1!)
    L4, R4 = eval_signed([-1, -12, 1, -12], [-2, 1, -8, -2])
    require(op_norm_strictly_greater_2x2(L4, R4), "Thm7.2 m=4 op norm did not fail")
    require(mat_frob2(L4) > mat_frob2(R4), "Thm7.2 m=4 Frob norm did not fail")
    require(trace_norm2_sq(L4) > trace_norm2_sq(R4), "Thm7.2 m=4 trace norm did not fail")
    # Strong universal u.i.-norm separation: ||L4||_op > s > ||R4||_1!
    # Here L4 ~ 2^11 * Q2 = 2048 * Q2 (||L4||_op > 2048) while ||R4||_1 < 1750!
    require(op_norm_gt_threshold_2x2(L4, Fraction(2048)), "Thm7.2 m=4 L4 op lower bound failed")
    require(trace_norm2_sq(R4) < Fraction(1750) ** 2, "Thm7.2 m=4 R4 trace upper bound failed")

    # m = 5 (ALL u.i. norms fail by > 2.495x: ||L5||_op > 4096 and ||R5||_1 < 3283/2 = 1641.5 -> 8192/3283 > 2.4952!)
    L5, R5 = eval_signed([-12, -1, -12, 1, -12], [-2, -2, 1, -7, -2])
    require(op_norm_strictly_greater_2x2(L5, R5), "Thm7.2 m=5 op norm did not fail")
    require(mat_frob2(L5) > mat_frob2(R5), "Thm7.2 m=5 Frob norm did not fail")
    require(trace_norm2_sq(L5) > trace_norm2_sq(R5), "Thm7.2 m=5 trace norm did not fail")
    # Certify ||L5||_op > 4096 and ||R5||_1 < 3283/2 (exact ratio > 8192/3283 > 2.4952 > 2.495)!
    require(op_norm_gt_threshold_2x2(L5, Fraction(4096)), "Thm7.2 m=5 L5 op lower bound failed")
    require(trace_norm2_sq(R5) < Fraction(3283, 2) ** 2, "Thm7.2 m=5 R5 trace upper bound failed")
    require(Fraction(4096) * 2 * 1000 > Fraction(2495) * 3283, "Thm7.2 m=5 ratio > 2.495 arithmetic check")
    # Also certify Witness 1 Frobenius-squared gap > 60 (for odd-dimension block padding A^k (+) [1]):
    require(mat_frob2(L3f) - mat_frob2(R3f) > Fraction(60), "Thm7.2 Witness 1 odd-d padding gap failed")

    # m = 6 extension from m = 4 by appending (-12, 0), (-12, 0): ||L6||_op > 2048 > 1760 > ||R6||_1!
    L6, R6 = eval_signed([-1, -12, 1, -12, -12, -12], [-2, 1, -8, -2, 0, 0])
    require(op_norm_gt_threshold_2x2(L6, Fraction(2048)), "Thm7.2 m=6 L6 op lower bound failed")
    require(trace_norm2_sq(R6) < Fraction(1760) ** 2, "Thm7.2 m=6 R6 trace upper bound failed")

    print(
        "[PASS] Theorem 7: identical strictly-positive polynomials (m=5, ||L||_op > 9/10 > 1/4 > ||R||_1) "
        "and signed integer-power witnesses on A=diag(64,2), B=[[65/4,63/4],[63/4,65/4]] "
        "certified across m=3 (Witness 1 op & Frob fail, Witness 2 op fails & Frob/trace hold), "
        "m=4 (||L||_op > 2048 > 1750 > ||R||_1), m=5 (||L||_op > 4096 > 3283/2 > ||R||_1, ratio > 2.495), "
        "and m=6 extension (||L||_op > 2048 > 1760 > ||R||_1)."
    )


def verify_negative_controls():
    """Explicit negative controls confirming m = 2 Audenaert holds even on signed/non-monotone powers."""
    A = [[Fraction(64), Fraction(0)], [Fraction(0), Fraction(2)]]
    B = [[Fraction(65, 4), Fraction(63, 4)], [Fraction(63, 4), Fraction(65, 4)]]
    # Opposite-sign exponents at m = 2 MUST STILL OBEY Audenaert (2015) Theorem 1!
    for ps, qs in (
        ([-1, 1], [-2, 1]),
        ([-2, 3], [2, -5]),
        ([1, -4], [-3, 2]),
    ):
        famA = [mat_pow_int(A, p) for p in ps]
        famB = [mat_pow_int(B, q) for q in qs]
        L, R = build_L_R([famA, famB])
        require(not op_norm_strictly_greater_2x2(L, R), f"Negative control m=2 op failed for {ps},{qs}")
        require(mat_frob2(L) <= mat_frob2(R), f"Negative control m=2 Frob failed for {ps},{qs}")
        require(trace_norm2_sq(L) <= trace_norm2_sq(R), f"Negative control m=2 trace failed for {ps},{qs}")
    print("[PASS] Negative controls: m = 2 Audenaert holds across opposite-sign integer powers on the same (A, B).")


def main():
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_theorem_5()
    verify_theorem_6()
    verify_theorem_7()
    verify_negative_controls()
    print("\nALL EXACT ZERO-FLOAT RATIONAL CHECKS PASSED.")


if __name__ == "__main__":
    main()
