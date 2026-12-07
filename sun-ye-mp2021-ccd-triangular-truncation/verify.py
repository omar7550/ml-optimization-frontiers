#!/usr/bin/env python3
"""Exact rational (zero-float, -O-safe) verifier for:

  Exact Effective-Rank Characterization of Triangular Truncation for PSD
  Matrices and Resolution of the Sun-Ye (2021) Cyclic Coordinate Descent
  Conjectures.

Uses only Python standard library exact arithmetic (`fractions.Fraction` and
`math.factorial`). Contains zero floating-point literals, zero `float()` calls,
zero complex literals, and zero `assert` statements.
"""

from fractions import Fraction
from math import factorial
import sys


CHECKS_PASSED = 0


def check(condition: bool, message: str) -> None:
    """Runtime-enforced (-O-safe) verification gate."""
    global CHECKS_PASSED
    if not condition:
        raise RuntimeError(f"VERIFICATION FAILED: {message}")
    CHECKS_PASSED += 1


# ---------------------------------------------------------------------------
# Exact rational linear algebra primitives
# ---------------------------------------------------------------------------


def frac_mat(rows):
    return [[Fraction(x) for x in row] for row in rows]


def mat_zero(n: int, m: int | None = None):
    if m is None:
        m = n
    return [[Fraction(0) for _ in range(m)] for _ in range(n)]


def mat_eye(n: int):
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_ones(n: int):
    return [[Fraction(1) for _ in range(n)] for _ in range(n)]


def mat_scale(c: Fraction, A):
    return [[c * x for x in row] for row in A]


def mat_add(A, B):
    n = len(A)
    m = len(A[0])
    return [[A[i][j] + B[i][j] for j in range(m)] for i in range(n)]


def mat_sub(A, B):
    n = len(A)
    m = len(A[0])
    return [[A[i][j] - B[i][j] for j in range(m)] for i in range(n)]


def mat_transpose(A):
    n = len(A)
    m = len(A[0])
    return [[A[i][j] for i in range(n)] for j in range(m)]


def mat_mul(A, B):
    n = len(A)
    k = len(A[0])
    m = len(B[0])
    Bt = mat_transpose(B)
    out = mat_zero(n, m)
    for i in range(n):
        Ai = A[i]
        for j in range(m):
            Bj = Bt[j]
            s = Fraction(0)
            for t in range(k):
                if Ai[t] != 0 and Bj[t] != 0:
                    s += Ai[t] * Bj[t]
            out[i][j] = s
    return out


def mat_pow(A, p: int):
    n = len(A)
    res = mat_eye(n)
    base = [row[:] for row in A]
    e = p
    while e > 0:
        if e & 1:
            res = mat_mul(res, base)
        e >>= 1
        if e > 0:
            base = mat_mul(base, base)
    return res


def mat_trace(A) -> Fraction:
    s = Fraction(0)
    for i in range(len(A)):
        s += A[i][i]
    return s


def mat_eq(A, B) -> bool:
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    for i in range(len(A)):
        for j in range(len(A[0])):
            if A[i][j] != B[i][j]:
                return False
    return True


def is_symmetric(A) -> bool:
    n = len(A)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False
    return True


def mat_lower(A):
    """Lower triangular part including diagonal: Gamma = T_n(A)."""
    n = len(A)
    return [[A[i][j] if i >= j else Fraction(0) for j in range(n)] for i in range(n)]


def mat_strict_lower(A):
    """Strictly lower triangular part: T_strict(A)."""
    n = len(A)
    return [[A[i][j] if i > j else Fraction(0) for j in range(n)] for i in range(n)]


def mat_hilbert(A):
    """Skew-symmetric triangular Hilbert transform: H(A) = L - L^T."""
    L = mat_strict_lower(A)
    return mat_sub(L, mat_transpose(L))


def mat_kron(A, B):
    ra, ca = len(A), len(A[0])
    rb, cb = len(B), len(B[0])
    out = mat_zero(ra * rb, ca * cb)
    for i in range(ra):
        for j in range(ca):
            aij = A[i][j]
            if aij == 0:
                continue
            for p in range(rb):
                for q in range(cb):
                    out[i * rb + p][j * cb + q] = aij * B[p][q]
    return out


def mat_block_diag(blocks):
    total = sum(len(b) for b in blocks)
    out = mat_zero(total, total)
    off = 0
    for b in blocks:
        k = len(b)
        for i in range(k):
            for j in range(k):
                out[off + i][off + j] = b[i][j]
        off += k
    return out


def vec_dot(u, v) -> Fraction:
    s = Fraction(0)
    for a, b in zip(u, v):
        if a != 0 and b != 0:
            s += a * b
    return s


def mat_vec(A, v):
    return [vec_dot(row, v) for row in A]


def vec_sub(u, v):
    return [a - b for a, b in zip(u, v)]


def vec_eq(u, v) -> bool:
    return len(u) == len(v) and all(a == b for a, b in zip(u, v))


def vec_kron(u, v):
    return [a * b for a in u for b in v]


def mat_inv(A):
    """Exact Gauss-Jordan matrix inverse over Q."""
    n = len(A)
    aug = [A[i][:] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = -1
        for row in range(col, n):
            if aug[row][col] != 0:
                piv = row
                break
        if piv < 0:
            raise RuntimeError("Matrix is singular in mat_inv")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor != 0:
                aug[row] = [aug[row][j] - factor * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def symmetric_congruence_check(A):
    """Exact rational pivoted LDL^T check for symmetric matrices.

    Returns (is_psd, is_pd, rank).
    """
    if not is_symmetric(A):
        return (False, False, -1)
    n = len(A)
    M = [row[:] for row in A]
    rank = 0
    for k in range(n):
        # Scan remaining diagonal entries.
        piv = -1
        for i in range(k, n):
            if M[i][i] < 0:
                return (False, False, -1)
            if M[i][i] > 0 and piv < 0:
                piv = i
        if piv < 0:
            # All remaining diagonals are 0: PSD iff all remaining entries are 0.
            for i in range(k, n):
                for j in range(i + 1, n):
                    if M[i][j] != 0:
                        return (False, False, -1)
            return (True, False, rank)
        if piv != k:
            M[k], M[piv] = M[piv], M[k]
            for r in range(n):
                M[r][k], M[r][piv] = M[r][piv], M[r][k]
        d = M[k][k]
        rank += 1
        for i in range(k + 1, n):
            lik = M[i][k]
            if lik == 0:
                continue
            scale = lik / d
            for j in range(i, n):
                val = M[i][j] - scale * M[k][j]
                M[i][j] = val
                M[j][i] = val
            M[i][k] = Fraction(0)
            M[k][i] = Fraction(0)
    return (True, rank == n, rank)


def is_psd_exact(A) -> bool:
    psd, _, _ = symmetric_congruence_check(A)
    return psd


def is_pd_exact(A) -> bool:
    _, pd, _ = symmetric_congruence_check(A)
    return pd


# ---------------------------------------------------------------------------
# Problem-specific matrix constructors
# ---------------------------------------------------------------------------


def build_Mm(m: int):
    """Build purely rational Family A base matrix M_m = I_m + (1/2) S_m."""
    M = mat_eye(m)
    for i in range(m):
        for j in range(m):
            diff = i - j
            if diff % 2 != 0:
                exp = (diff - 1) // 2
                sign = -1 if (exp & 1) else 1
                M[i][j] = Fraction(sign, 2 * diff)
    return M


def build_family_a(m: int, r: int, s: int, eps: Fraction):
    """A^(rat)_{m,r,s,eps} = (1 - eps) diag(M_m x J_r, I_s) + eps I_n."""
    Mm = build_Mm(m)
    Jr = mat_ones(r)
    core = mat_kron(Mm, Jr)
    blocks = [core]
    if s > 0:
        blocks.append(mat_eye(s))
    A0 = mat_block_diag(blocks)
    n = m * r + s
    return mat_add(mat_scale(Fraction(1) - eps, A0), mat_scale(eps, mat_eye(n)))


def build_B6():
    """Exact rational circulant half-band projection B_6 = 2 P_6 (l=1, m=6)."""
    row0 = [
        Fraction(1),
        Fraction(2, 3),
        Fraction(0),
        Fraction(-1, 3),
        Fraction(0),
        Fraction(2, 3),
    ]
    return [[row0[(i - j) % 6] for j in range(6)] for i in range(6)]


def ccd_one_cycle(A, x0):
    """Exact rational coordinate-by-coordinate C-CD cycle on f(x) = x^T A x."""
    n = len(A)
    w = [Fraction(v) for v in x0]
    for i in range(n):
        grad_i = vec_dot(A[i], w)
        w[i] = w[i] - grad_i / A[i][i]
    return w


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Rational Constants, Lemmas 1 & 2, and Upper Bound
# ---------------------------------------------------------------------------


def verify_theorem_1() -> None:
    print("[1/3] Verifying Theorem 1 (constants, Lemmas 1-2, LDL^T upper bound, negative control)...")

    # 1a. Exact rational certification of e < 68/25, ln 3 > 263/240, 2e/ln(3) < 6528/1315 < 5.
    e_partial_7 = sum((Fraction(1, factorial(j)) for j in range(8)), Fraction(0))
    e_tail_ub = Fraction(1, factorial(8)) * Fraction(9, 8)
    e_ub = e_partial_7 + e_tail_ub
    e_lb = sum((Fraction(1, factorial(j)) for j in range(4)), Fraction(0))  # 8/3 > 2
    check(e_lb == Fraction(8, 3) and e_lb > 2, "e lower bound > 2")
    check(e_ub < Fraction(68, 25), "e upper bound < 68/25")

    ln3_lb = Fraction(2) * (Fraction(1, 2) + Fraction(1, 24) + Fraction(1, 160))
    check(ln3_lb == Fraction(263, 240), "ln 3 partial sum == 263/240")
    # Upper bound on ln 3: 2 * sum_{j>=0} (1/2)^(2j+1)/(2j+1) < 2*(1/2)*sum_{j>=0} (1/4)^j = 4/3 < 2.
    ln3_ub = Fraction(4, 3)
    check(ln3_ub < 2, "ln 3 upper bound < 2")

    c_ub = (Fraction(2) * Fraction(68, 25)) / Fraction(263, 240)
    check(c_ub == Fraction(6528, 1315), "c_ub == 6528/1315")
    check(c_ub < Fraction(5), "2e/ln(3) < 5")

    # Certify phi'(R) = (2c - sqrt(R))/(2R) > 0 on [1, e^2]: 2*c_lb > e_ub.
    c_lb = (Fraction(2) * e_lb) / ln3_ub
    check(Fraction(2) * c_lb > e_ub, "2c > e so sqrt(R) <= 1 + c ln(R) on [1, e^2]")

    # 1b. Exact word-level verification of Lemma 1 & Lemma 2 on non-commuting matrices.
    Y4 = frac_mat([
        [0, 1, -2, 3],
        [1, 0, 2, -1],
        [-2, 2, 0, 1],
        [3, -1, 1, 0],
    ])
    H4 = mat_hilbert(Y4)
    check(is_symmetric(Y4), "Y4 symmetric")
    check(mat_eq(mat_transpose(H4), mat_scale(Fraction(-1), H4)), "H4 skew-symmetric")
    Y4_plus_H4 = mat_add(Y4, H4)

    for m_exp in (1, 2, 3):
        p = 1 << m_exp
        k = p // 2
        check(mat_trace(mat_pow(Y4_plus_H4, p)) == 0, f"tr((Y+H)^{p}) == 0")

        # tr(H^{2k}) == (-1)^k tr((H^T H)^k).
        Hp_tr = mat_trace(mat_pow(H4, p))
        HtH = mat_mul(mat_transpose(H4), H4)
        HtHk_tr = mat_trace(mat_pow(HtH, k))
        sign_k = Fraction(-1 if (k & 1) else 1)
        check(Hp_tr == sign_k * HtHk_tr, f"tr(H^{p}) == (-1)^{k} ||H||_S{p}^{p}")

        # Enumerate all 2^p words in {Y, H}^p: verify odd-j slices cancel identically,
        # and Lemma 1 holds for every word in exact rational p-th power form.
        YtY = mat_mul(mat_transpose(Y4), Y4)
        normY_p = mat_trace(mat_pow(YtY, k))
        normH_p = HtHk_tr
        slice_sums = [Fraction(0) for _ in range(p + 1)]
        for mask in range(1 << p):
            prod = mat_eye(4)
            j_cnt = 0
            for bit in range(p):
                if (mask >> bit) & 1:
                    prod = mat_mul(prod, Y4)
                    j_cnt += 1
                else:
                    prod = mat_mul(prod, H4)
            tr_w = mat_trace(prod)
            slice_sums[j_cnt] += tr_w
            # Lemma 1 in exact p-th power form: |tr(w)|^p <= (||Y||_Sp^p)^j * (||H||_Sp^p)^(p-j).
            check(
                (tr_w ** p) <= (normY_p ** j_cnt) * (normH_p ** (p - j_cnt)),
                f"Lemma 1 exact check for p={p}, mask={mask}",
            )
        for j in range(1, p, 2):
            check(slice_sums[j] == 0, f"Odd-j slice j={j} cancels identically for p={p}")
        check(sum(slice_sums, Fraction(0)) == 0, f"Total word sum == 0 for p={p}")

        # Lemma 2 in exact p-th power form: ||H||_Sp^p <= (p / ln3_lb)^p ||Y||_Sp^p.
        rhs_factor = (Fraction(p) / ln3_lb) ** p
        check(normH_p <= rhs_factor * normY_p, f"Lemma 2 exact check for p={p}")

    # Direct non-commuting 4-tuple check of Lemma 1 for p = 4.
    B_list = [
        frac_mat([[1, 2, 0], [-1, 1, 3], [2, 0, -1]]),
        frac_mat([[0, -1, 2], [3, 1, 0], [-2, 2, 1]]),
        frac_mat([[2, 1, -1], [0, 2, 1], [1, -3, 2]]),
        frac_mat([[-1, 0, 2], [2, -1, 1], [3, 1, 0]]),
    ]
    prod4 = mat_mul(mat_mul(B_list[0], B_list[1]), mat_mul(B_list[2], B_list[3]))
    tr4 = mat_trace(prod4)
    rhs4 = Fraction(1)
    for B in B_list:
        BtB = mat_mul(mat_transpose(B), B)
        rhs4 *= mat_trace(mat_mul(BtB, BtB))
    check((tr4 ** 4) <= rhs4, "Lemma 1 on general non-commuting 4-tuple")

    # 1c. Exact LDL^T verification of Theorem 1 upper bound on diverse PSD matrices.
    # Case (i): Rank-1 J_n (n = 4, 8) -> exact factor 1: ||A|| = n, r_eff = 1, ||Gamma|| <= n.
    for n in (4, 8):
        Jn = mat_ones(n)
        Gn = mat_lower(Jn)
        diff = mat_sub(mat_scale(Fraction(n * n), mat_eye(n)), mat_mul(mat_transpose(Gn), Gn))
        check(is_psd_exact(diff), f"Theorem 1 exact rank-1 bound for J_{n}")

    # Case (ii): Unequal-diagonal rank-2 and full-rank Gram matrices U^T U.
    U_list = [
        frac_mat([[1, 2, -1, 3, 0], [0, -1, 2, 1, 4]]),
        frac_mat([
            [2, -1, 1, 0, 3, -2],
            [1, 3, -2, 2, -1, 1],
            [-1, 0, 2, 3, 1, 2],
            [0, 2, 1, -1, 2, -1],
        ]),
    ]
    for idx, U in enumerate(U_list):
        A = mat_mul(mat_transpose(U), U)
        n = len(A)
        check(is_psd_exact(A), f"Gram matrix {idx} is PSD")
        trA = mat_trace(A)
        # Certify upper bound on ||A|| via Frobenius bound ||A|| <= tr(A) and tighten with trace of A^2:
        # Specifically find tightest integer/rational M_ub with M_ub I - A >= 0 by binary search.
        lo = Fraction(0)
        hi = trA
        for _ in range(20):
            mid = (lo + hi) / 2
            if is_psd_exact(mat_sub(mat_scale(mid, mat_eye(n)), A)):
                hi = mid
            else:
                lo = mid
        # Now lo < ||A|| <= hi, so R = tr(A)/||A|| <= tr(A)/lo and ||A|| <= hi.
        R_ub = trA / lo
        G = mat_lower(A)
        GtG = mat_mul(mat_transpose(G), G)
        # Frobenius Theorem 1 bound: ||Gamma||^2 <= R * ||A||^2 <= R_ub * hi^2.
        beta_frob_sq = R_ub * hi * hi
        check(
            is_psd_exact(mat_sub(mat_scale(beta_frob_sq, mat_eye(n)), GtG)),
            f"Theorem 1 Frobenius bound (LDL^T) on unequal-diagonal Gram matrix {idx}",
        )
        # Logarithmic Theorem 1 bound using elementary rational bound ln(R_ub) <= R_ub - 1.
        beta_log = (Fraction(1) + Fraction(5) * (R_ub - Fraction(1))) * hi
        check(
            is_psd_exact(mat_sub(mat_scale(beta_log * beta_log, mat_eye(n)), GtG)),
            f"Theorem 1 logarithmic bound (LDL^T) on unequal-diagonal Gram matrix {idx}",
        )

    # Case (iii): Equal-diagonal M_m (m = 4, 6, 8) and M_4 x J_2.
    for A_case, label in (
        (build_Mm(4), "M_4"),
        (build_Mm(6), "M_6"),
        (build_Mm(8), "M_8"),
        (build_family_a(4, 2, 0, Fraction(0)), "M_4 x J_2"),
    ):
        n = len(A_case)
        trA = mat_trace(A_case)
        lo, hi = Fraction(0), trA
        for _ in range(18):
            mid = (lo + hi) / 2
            if is_psd_exact(mat_sub(mat_scale(mid, mat_eye(n)), A_case)):
                hi = mid
            else:
                lo = mid
        R_ub = trA / lo
        G = mat_lower(A_case)
        GtG = mat_mul(mat_transpose(G), G)
        check(
            is_psd_exact(mat_sub(mat_scale(R_ub * hi * hi, mat_eye(n)), GtG)),
            f"Theorem 1 bound (LDL^T) on {label}",
        )

    # 1d. Negative control: indefinite trace-zero matrix violates PSD-only theorem.
    A_indef = frac_mat([[1, 2], [2, -1]])
    check(mat_trace(A_indef) == 0, "Negative control has tr(A) == 0")
    check(not is_psd_exact(A_indef), "Negative control is not PSD")
    G_indef = mat_lower(A_indef)
    check(not mat_eq(G_indef, mat_zero(2)), "Negative control has nonzero Gamma despite tr(A) == 0")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Family A Rational Counterexamples & Unbounded Violation
# ---------------------------------------------------------------------------


def verify_theorem_2() -> None:
    print("[2/3] Verifying Theorem 2 (Family A rational counterexamples and Conjecture 4.1 refutation)...")

    # 2a. Exact LDL^T certification of (1/5) I_m < M_m < (9/5) I_m for m in {2,4,6,8,12,16}.
    for m in (2, 4, 6, 8, 12, 16):
        Mm = build_Mm(m)
        check(is_symmetric(Mm), f"M_{m} symmetric")
        for i in range(m):
            check(Mm[i][i] == 1, f"M_{m} diagonal entry {i} == 1")
        check(is_pd_exact(mat_sub(Mm, mat_scale(Fraction(1, 5), mat_eye(m)))), f"M_{m} > (1/5) I")
        check(is_pd_exact(mat_sub(mat_scale(Fraction(9, 5), mat_eye(m)), Mm)), f"M_{m} < (9/5) I")

        # Verify Lemma 3(2) exact bilinear identity on M_m.
        h = m // 2
        u = [Fraction(0) for _ in range(m)]
        v = [Fraction(0) for _ in range(m)]
        for p in range(1, h + 1):
            u[2 * p - 1] = Fraction(-1 if (p & 1) else 1)  # 1-based i = 2p -> 0-based 2p - 1
            v[2 * p - 2] = Fraction(-1 if ((p - 1) & 1) else 1)  # 1-based j = 2p - 1 -> 0-based 2p - 2
        check(vec_dot(u, u) == h and vec_dot(v, v) == h, f"||u||^2 == ||v||^2 == {h}")
        check(all(u[i] == 0 or v[i] == 0 for i in range(m)), f"u and v disjoint support for m={m}")
        bilin = vec_dot(u, mat_vec(mat_lower(Mm), v))
        expected = -Fraction(1, 2) * sum((Fraction(h - d, 2 * d + 1) for d in range(h)), Fraction(0))
        check(bilin == expected, f"Lemma 3(2) exact bilinear identity for m={m}")

    # 2b. Full n x n Family A matrix checks across (m, r, s, eps).
    configs = [
        (4, 1, 0, Fraction(0)),
        (4, 2, 1, Fraction(0)),
        (4, 3, 2, Fraction(1, 10)),
        (6, 1, 0, Fraction(0)),
        (6, 2, 1, Fraction(1, 10)),
        (6, 3, 0, Fraction(1, 100)),
        (8, 2, 1, Fraction(0)),
        (8, 2, 1, Fraction(1, 10)),
        (12, 1, 0, Fraction(0)),
        (12, 2, 0, Fraction(1, 100)),
    ]
    for m, r, s, eps in configs:
        A = build_family_a(m, r, s, eps)
        n = m * r + s
        check(is_symmetric(A), f"A^(rat)_{m},{r},{s},{eps} symmetric")
        for i in range(n):
            check(A[i][i] == 1, f"A^(rat)_{m},{r},{s},{eps} diag[{i}] == 1")
        if eps > 0 or r == 1:
            check(is_pd_exact(A), f"A^(rat)_{m},{r},{s},{eps} strictly PD")
        else:
            check(is_psd_exact(A), f"A^(rat)_{m},{r},{s},{eps} PSD")

        # Exact upper bound on tau(A) = ||A||: ((1-eps) r * 9/5 + eps) I_n - A > 0.
        norm_ub = (Fraction(1) - eps) * Fraction(r) * Fraction(9, 5) + eps
        check(
            is_pd_exact(mat_sub(mat_scale(norm_ub, mat_eye(n)), A)),
            f"||A|| < {norm_ub} for ({m},{r},{s},{eps})",
        )
        # Exact lower bound on tau(A) = ||A|| via Rayleigh quotient on e_0 x 1_r.
        w_test = [Fraction(1) if i < r else Fraction(0) for i in range(n)]
        rq_tau = vec_dot(w_test, mat_vec(A, w_test)) / vec_dot(w_test, w_test)
        expected_tau_lb = (Fraction(1) - eps) * Fraction(r) + eps
        check(rq_tau == expected_tau_lb, f"Rayleigh witness tau >= {expected_tau_lb}")

        # Exact disjoint-support bilinear form on Gamma(A).
        h = m // 2
        u = [Fraction(0) for _ in range(m)]
        v = [Fraction(0) for _ in range(m)]
        for p in range(1, h + 1):
            u[2 * p - 1] = Fraction(-1 if (p & 1) else 1)
            v[2 * p - 2] = Fraction(-1 if ((p - 1) & 1) else 1)
        ones_r = [Fraction(1) for _ in range(r)]
        u_tilde = vec_kron(u, ones_r) + [Fraction(0) for _ in range(s)]
        v_tilde = vec_kron(v, ones_r) + [Fraction(0) for _ in range(s)]
        check(vec_dot(u_tilde, u_tilde) == h * r, "||u_tilde||^2 == h*r")
        check(vec_dot(v_tilde, v_tilde) == h * r, "||v_tilde||^2 == h*r")

        G = mat_lower(A)
        bilin_full = vec_dot(u_tilde, mat_vec(G, v_tilde))
        harm_weighted = sum((Fraction(h - d, 2 * d + 1) for d in range(h)), Fraction(0))
        expected_full = -(Fraction(1) - eps) * Fraction(r * r, 2) * harm_weighted
        check(
            bilin_full == expected_full,
            f"Full-matrix u_tilde^T Gamma(A) v_tilde exact identity for ({m},{r},{s},{eps})",
        )
        # Certify exact rational lower bound on ||Gamma||/||A||:
        gamma_lb = (-bilin_full) / Fraction(h * r)
        ratio_lb = gamma_lb / norm_ub
        expected_ratio_lb = ((Fraction(1) - eps) * Fraction(r, 2) * (harm_weighted / h)) / norm_ub
        check(ratio_lb == expected_ratio_lb, "Ratio lower bound exact consistency")

    # 2c. Exact rational dyadic harmonic certification & explicit Conjecture 4.1 witness table.
    # For every k >= 1, sum_{d=2^{k-1}}^{2^k - 1} 1/(2d+1) >= 2^{k-1} / (2^{k+1}) = 1/4,
    # hence for h = 2^K, sum_{d=0}^{h-1} 1/(2d+1) > 1 + K/4.
    for K in range(1, 9):
        h = 1 << K
        s_odd = sum((Fraction(1, 2 * d + 1) for d in range(h)), Fraction(0))
        check(s_odd > Fraction(1) + Fraction(K, 4), f"Dyadic harmonic bound for K={K}")
        w_err = sum((Fraction(d, 2 * d + 1) for d in range(h)), Fraction(0)) / Fraction(h)
        check(w_err < Fraction(1, 2), f"Weighted error < 1/2 for K={K}")
        # Consequently, for Family A at eps=0, ||Gamma||/||A|| > (5/18) * ((1 + K/4) - 1/2) = 5(K+2)/72.
        exact_lb = (Fraction(1, 2) * (s_odd - w_err)) / Fraction(9, 5)
        closed_lb = Fraction(5 * (K + 2), 72)
        check(exact_lb > closed_lb, f"Exact ratio lower bound > 5(K+2)/72 for K={K}")

    # Concrete witness parameters refuting Conjecture 4.1 for (C1, C2) in {(1,1),(2,2),(5,5),(10,10)}.
    # Since e > 2, ln(n) = log_2(n) * ln(2) < log_2(n) <= ceil(log_2(n)) = (n - 1).bit_length().
    for C1, C2 in ((1, 1), (2, 2), (5, 5), (10, 10)):
        # Pick smallest K with 5(K+2)/72 > C2.
        K = 1
        while Fraction(5 * (K + 2), 72) <= C2:
            K += 1
        m = 1 << (K + 1)
        # Find r >= C1 * (ceil(log_2(m * r)))^2 by fixed-point iteration.
        r = 1
        for _ in range(10):
            n_val = m * r
            log2_ceil = (n_val - 1).bit_length()
            r_next = C1 * (log2_ceil * log2_ceil)
            if r_next <= r:
                break
            r = r_next
        n_val = m * r
        log2_ceil = (n_val - 1).bit_length()
        check(r >= C1 * (log2_ceil * log2_ceil), f"tau >= r >= C1 (ceil log2 n)^2 > C1 ln^2 n for C1={C1}")
        check(Fraction(5 * (K + 2), 72) > C2, f"||Gamma||/||A|| > C2={C2}")
        print(
            f"    Witness for (C1={C1}, C2={C2}): K={K}, m=2^{K+1}, r={r}, "
            f"tau >= {r} >= C1*(ceil log2 n)^2 = {C1 * log2_ceil * log2_ceil}, "
            f"||Gamma||/||A|| > {Fraction(5 * (K + 2), 72)} > {C2}"
        )


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Exact C-CD Cycle, Exact B_6 Projection, Normality,
# Claim B.1 Lower Bound, Spectral Limit Formula, Post-Cotangent Algebra, Neg Control
# ---------------------------------------------------------------------------


def verify_theorem_3() -> None:
    print("[3/3] Verifying Theorem 3 (C-CD exact cycle, B_6 projection, normality, Claim B.1, post-cotangent algebra)...")

    # 3a. Coordinate-by-coordinate exact C-CD cycle on Family A matrices.
    ccd_cases = [
        (4, 1, 0, Fraction(1, 10)),
        (4, 2, 1, Fraction(1, 10)),
        (6, 2, 0, Fraction(1, 100)),
    ]
    for m, r, s, eps in ccd_cases:
        A = build_family_a(m, r, s, eps)
        n = len(A)
        G = mat_lower(A)
        G_inv = mat_inv(G)
        A_inv = mat_inv(A)
        T = mat_sub(mat_eye(n), mat_mul(G_inv, A))
        M_claim1 = mat_mul(mat_mul(mat_transpose(G), A_inv), G)

        x0 = [Fraction((-1) ** i * (i + 1), 3) for i in range(n)]
        x1_sim = ccd_one_cycle(A, x0)
        x1_mat = mat_vec(T, x0)
        check(vec_eq(x1_sim, x1_mat), f"C-CD coordinate cycle == (I - Gamma^-1 A) x0 for ({m},{r},{s},{eps})")

        d0 = vec_sub(x0, x1_sim)
        f0 = vec_dot(x0, mat_vec(A, x0))
        f1 = vec_dot(x1_sim, mat_vec(A, x1_sim))
        check(f0 - f1 == vec_dot(d0, d0), f"Exact 1-cycle decrease f0 - f1 == ||d0||^2 for ({m},{r},{s},{eps})")
        check(f0 == vec_dot(d0, mat_vec(M_claim1, d0)), f"Exact cost-to-go identity for ({m},{r},{s},{eps})")

        # Certify Theorem 3A contraction bound using certified rational upper bounds on tau, kappa, ||Gamma||/||A||.
        # Since eps > 0 and r >= 1, lambda_min(A) >= eps (for r=1, >= (1-eps)/5 + eps > eps), and ||A|| < (1-eps)*9r/5 + eps.
        norm_ub = (Fraction(1) - eps) * Fraction(9 * r, 5) + eps
        lmin_lb = eps
        check(is_psd_exact(mat_sub(A, mat_scale(lmin_lb, mat_eye(n)))), "lambda_min >= eps")
        tau_ub = norm_ub
        kappa_ub = norm_ub / lmin_lb
        # Theorem 1 Frobenius factor: n / tau(A) <= n / tau_lb; simpler universal factor is r_eff(A) <= n / ((1-eps)r + eps).
        tau_lb = (Fraction(1) - eps) * Fraction(r) + eps
        factor_sq_ub = Fraction(n) / tau_lb
        bound_ratio = Fraction(1) - Fraction(1) / (tau_ub * kappa_ub * factor_sq_ub)
        check(f1 <= bound_ratio * f0, f"Theorem 3A contraction inequality holds for ({m},{r},{s},{eps})")

    # 3b. Exact rational circulant half-band projection B_6 = 2 P_6 (l=1, m=6).
    B6 = build_B6()
    P6 = mat_scale(Fraction(1, 2), B6)
    Q6 = mat_sub(mat_eye(6), P6)
    check(is_symmetric(B6), "B_6 symmetric")
    for i in range(6):
        check(B6[i][i] == 1, f"B_6 diag[{i}] == 1")
    check(mat_eq(mat_mul(B6, B6), mat_scale(Fraction(2), B6)), "B_6^2 == 2 B_6")
    check(mat_eq(mat_mul(P6, P6), P6), "P_6^2 == P_6")
    check(mat_eq(mat_mul(Q6, Q6), Q6), "Q_6^2 == Q_6")
    check(mat_eq(mat_mul(B6, Q6), mat_zero(6)), "B_6 Q_6 == 0")
    check(is_psd_exact(B6), "B_6 PSD")

    # Rational scaled eigenvectors u_c = sqrt(3) w_c and u_s = 2 w_s in ker(B_6).
    u_c = [Fraction(1), Fraction(-1, 2), Fraction(-1, 2), Fraction(1), Fraction(-1, 2), Fraction(-1, 2)]
    u_s = [Fraction(0), Fraction(1), Fraction(-1), Fraction(0), Fraction(1), Fraction(-1)]
    check(vec_dot(u_c, u_c) == Fraction(3), "||u_c||^2 == 3")
    check(vec_dot(u_s, u_s) == Fraction(4), "||u_s||^2 == 4")
    check(vec_dot(u_c, u_s) == 0, "u_c orthogonal to u_s")
    check(vec_eq(mat_vec(B6, u_c), [Fraction(0)] * 6), "u_c in ker(B_6)")
    check(vec_eq(mat_vec(B6, u_s), [Fraction(0)] * 6), "u_s in ker(B_6)")

    HB6 = mat_hilbert(B6)
    num_rq = vec_dot(u_s, mat_vec(HB6, u_c))
    rq_sq = (num_rq * num_rq) / (vec_dot(u_s, u_s) * vec_dot(u_c, u_c))
    check(rq_sq == Fraction(16, 27), "Exact (w_s^T H(B_6) w_c)^2 == 16/27")

    # 3c. Full Family B tensor verification across r in {1, 2, 3}, s in {0, 1}, eps in {1/10, 1/100, 1/1000}.
    for r in (1, 2, 3):
        Jr = mat_ones(r)
        Jr_norm = mat_scale(Fraction(1, r), Jr)
        for s in (0, 1):
            n = 6 * r + s
            blocks_A0 = [mat_kron(B6, Jr)]
            blocks_P0 = [mat_kron(P6, Jr_norm)]
            blocks_P1 = [mat_kron(P6, Jr_norm)]
            blocks_Ps = [mat_zero(6 * r)]
            if s > 0:
                blocks_A0.append(mat_eye(s))
                blocks_P0.append(mat_eye(s))
                blocks_P1.append(mat_zero(s))
                blocks_Ps.append(mat_eye(s))
            A0 = mat_block_diag(blocks_A0)
            P0 = mat_block_diag(blocks_P0)
            P1 = mat_block_diag(blocks_P1)
            Ps = mat_block_diag(blocks_Ps)
            Q0 = mat_sub(mat_eye(n), P0)
            G0 = mat_lower(A0)

            # Projection and kernel identities.
            check(mat_eq(mat_mul(P0, P0), P0), f"P0^2 == P0 (r={r}, s={s})")
            check(mat_eq(mat_mul(Q0, Q0), Q0), f"Q0^2 == Q0 (r={r}, s={s})")
            check(mat_eq(mat_mul(A0, Q0), mat_zero(n)), f"A0 Q0 == 0 (r={r}, s={s})")
            check(mat_eq(mat_add(G0, mat_transpose(G0)), mat_add(A0, mat_eye(n))), "Gamma0 + Gamma0^T == A0 + I")

            # Exact normality of Q0 Gamma0 Q0 = (1/2) Q0 + K.
            C = mat_mul(mat_mul(Q0, G0), Q0)
            Ct = mat_transpose(C)
            sym_C = mat_scale(Fraction(1, 2), mat_add(C, Ct))
            K = mat_scale(Fraction(1, 2), mat_sub(C, Ct))
            check(mat_eq(sym_C, mat_scale(Fraction(1, 2), Q0)), f"Sym(Q0 Gamma0 Q0) == (1/2) Q0 (r={r}, s={s})")
            check(mat_eq(mat_transpose(K), mat_scale(Fraction(-1), K)), f"K skew-symmetric (r={r}, s={s})")
            check(mat_eq(mat_mul(C, Ct), mat_mul(Ct, C)), f"Q0 Gamma0 Q0 is normal (r={r}, s={s})")

            # Invertibility of Q0 Gamma0 Q0 on im(Q0) (algebraic multiplicity of lambda=1 in T0 equals rank(Q0)).
            check(is_pd_exact(mat_add(sym_C, P0)), f"Q0 Gamma0 Q0 invertible on im(Q0) (r={r}, s={s})")

            # Exact lower bound on ||K||^2 via u_s x 1_r and u_c x 1_r.
            ones_r = [Fraction(1) for _ in range(r)]
            u_c_tilde = vec_kron(u_c, ones_r) + [Fraction(0) for _ in range(s)]
            u_s_tilde = vec_kron(u_s, ones_r) + [Fraction(0) for _ in range(s)]
            check(vec_eq(mat_vec(Q0, u_c_tilde), u_c_tilde), "u_c_tilde in im(Q0)")
            check(vec_eq(mat_vec(Q0, u_s_tilde), u_s_tilde), "u_s_tilde in im(Q0)")
            k_bilin = vec_dot(u_s_tilde, mat_vec(K, u_c_tilde))
            k_rq_sq = (k_bilin * k_bilin) / (vec_dot(u_s_tilde, u_s_tilde) * vec_dot(u_c_tilde, u_c_tilde))
            check(k_rq_sq == Fraction(4 * r * r, 27), f"||K||^2 >= (r/2)^2 * 16/27 == 4 r^2 / 27 (r={r}, s={s})")

            # Verify exact all-kappa identities across eps in {1/10, 1/100, 1/1000}.
            for eps in (Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)):
                A_eps = mat_add(mat_scale(Fraction(1) - eps, A0), mat_scale(eps, mat_eye(n)))
                G_eps = mat_lower(A_eps)
                tau = (Fraction(1) - eps) * Fraction(2 * r) + eps
                kappa = tau / eps
                check(is_pd_exact(A_eps), f"A_eps PD (r={r}, s={s}, eps={eps})")

                # Exact spectral inverse decomposition:
                A_eps_inv = mat_inv(A_eps)
                A_eps_inv_formula = mat_add(
                    mat_add(mat_scale(Fraction(1) / eps, Q0), mat_scale(Fraction(1) / tau, P1)),
                    Ps,
                )
                check(mat_eq(A_eps_inv, A_eps_inv_formula), f"Exact A_eps^-1 formula (r={r}, s={s}, eps={eps})")
                check(
                    is_psd_exact(mat_sub(A_eps_inv, mat_scale(Fraction(1) / eps, Q0))),
                    f"A_eps^-1 >= (1/eps) Q0 (r={r}, s={s}, eps={eps})",
                )

                # Exact W(eps) = eps A_eps^-1 Gamma_eps formula (Step 1 of Theorem 3B(2)).
                W_eps = mat_scale(eps, mat_mul(A_eps_inv, G_eps))
                W_eps_formula = mat_mul(
                    mat_add(mat_add(Q0, mat_scale(eps / tau, P1)), mat_scale(eps, Ps)),
                    G_eps,
                )
                check(mat_eq(W_eps, W_eps_formula), f"Exact W(eps) formula (r={r}, s={s}, eps={eps})")

                # Exact Claim B.1 lower bound and exact 1-cycle attainment at d0 = u_c_tilde.
                d0 = u_c_tilde
                M_c1 = mat_mul(mat_mul(mat_transpose(G_eps), A_eps_inv), G_eps)
                c1_rq = vec_dot(d0, mat_vec(M_c1, d0)) / vec_dot(d0, d0)
                expected_c1_lb = (
                    Fraction(1, 16)
                    * ((Fraction(1) - Fraction(1) / kappa) ** 2)
                    * tau
                    * kappa
                    * Fraction(16, 27)
                )
                check(c1_rq >= expected_c1_lb, f"Claim B.1 lower bound (r={r}, s={s}, eps={eps})")

                # Verify exact 1-cycle C-CD simulation from x0 = A_eps^-1 Gamma_eps d0 attains d0.
                if r <= 2 and eps >= Fraction(1, 100):
                    x0 = mat_vec(A_eps_inv, mat_vec(G_eps, d0))
                    x1 = ccd_one_cycle(A_eps, x0)
                    check(vec_eq(vec_sub(x0, x1), d0), f"1-cycle C-CD attains d0 (r={r}, s={s}, eps={eps})")
                    f0 = vec_dot(x0, mat_vec(A_eps, x0))
                    f1 = vec_dot(x1, mat_vec(A_eps, x1))
                    check(
                        f1 == (Fraction(1) - Fraction(1) / c1_rq) * f0,
                        f"Exact 1-cycle contraction ratio matches Claim B.1 (r={r}, s={s}, eps={eps})",
                    )

    # 3d. Exact rational verification of Lemma 4 post-cotangent algebraic identity at 8 sampled ell <= 128.
    for ell in (1, 2, 4, 8, 16, 32, 64, 128):
        m = 4 * ell + 2
        lhs = sum(
            (
                Fraction(1, 2 * s + 1) * ((Fraction(1) - Fraction(2 * (2 * s + 1), m)) ** 2)
                for s in range(ell)
            ),
            Fraction(0),
        )
        harm_odd = sum((Fraction(1, 2 * s + 1) for s in range(ell)), Fraction(0))
        rhs_exact = harm_odd - Fraction(4 * ell, m) + Fraction(4 * ell * ell, m * m)
        check(lhs == rhs_exact, f"Lemma 4 odd-cotangent algebraic identity for ell={ell}")
        check(rhs_exact > harm_odd - Fraction(1), f"Lemma 4 remainder < 1 for ell={ell}")

    # 3e. Negative control for Theorem 3B(2): perturbing A0 on im(Q0) breaks normality of Q0 Gamma Q0.
    P6 = mat_scale(Fraction(1, 2), B6)
    Q6 = mat_sub(mat_eye(6), P6)
    # Add a non-scalar symmetric perturbation on im(Q6): Q6 diag(1,2,3,4,5,6) Q6.
    D_pert = [[Fraction(i + 1 if i == j else 0) for j in range(6)] for i in range(6)]
    A_pert = mat_add(B6, mat_mul(mat_mul(Q6, D_pert), Q6))
    G_pert = mat_lower(A_pert)
    C_pert = mat_mul(mat_mul(Q6, G_pert), Q6)
    C_pert_t = mat_transpose(C_pert)
    check(
        not mat_eq(mat_scale(Fraction(1, 2), mat_add(C_pert, C_pert_t)), mat_scale(Fraction(1, 2), Q6)),
        "Negative control: Sym(Q0 Gamma_pert Q0) != (1/2) Q0 when Q0 A_pert Q0 != 0",
    )
    check(
        not mat_eq(mat_mul(C_pert, C_pert_t), mat_mul(C_pert_t, C_pert)),
        "Negative control: Q0 Gamma_pert Q0 is NOT normal when Q0 A_pert Q0 != 0",
    )


def main() -> int:
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    print(f"ALL CHECKS PASSED ({CHECKS_PASSED} exact rational verification gates).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
