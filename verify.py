#!/usr/bin/env python3
"""Exact rational, zero-float, -O-safe verifier for Sra (2016) Open Problem 1 witnesses and identities.

Certifies all six explicit finite integer / Gaussian-integer CND counterexamples
(exact Sylvester / LDL* positive-definiteness and exact rational product > 1)
and checks the algebraic identities of Theorems 1-5 on exact rational and
Gaussian-rational examples (general analytic and Fourier arguments are proved in
proof.md). Uses only the Python standard library (fractions.Fraction, sys, time)
with:
  - ZERO float or complex literals, types, or calls;
  - ZERO assert statements (every check uses explicit RuntimeError checks so
    python3 -I -O verify.py executes 100% of verifications);
  - Explicit negative controls confirming invalid witnesses and broken identities
    are rejected.
"""

from fractions import Fraction
import sys
import time


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"VERIFICATION FAILED: {message}")


class QComplex:
    """Exact Gaussian-rational number a + b*i with a, b in Q."""

    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re = re if isinstance(re, Fraction) else Fraction(re)
        self.im = im if isinstance(im, Fraction) else Fraction(im)

    def __add__(self, other):
        o = other if isinstance(other, QComplex) else QComplex(other)
        return QComplex(self.re + o.re, self.im + o.im)

    def __radd__(self, other):
        return QComplex(other) + self

    def __sub__(self, other):
        o = other if isinstance(other, QComplex) else QComplex(other)
        return QComplex(self.re - o.re, self.im - o.im)

    def __rsub__(self, other):
        return QComplex(other) - self

    def __neg__(self):
        return QComplex(-self.re, -self.im)

    def __mul__(self, other):
        o = other if isinstance(other, QComplex) else QComplex(other)
        return QComplex(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )

    def __rmul__(self, other):
        return QComplex(other) * self

    def __truediv__(self, other):
        o = other if isinstance(other, QComplex) else QComplex(other)
        denom = o.norm_sq()
        if denom == 0:
            raise ZeroDivisionError("Division by zero in QComplex")
        return QComplex(
            (self.re * o.re + self.im * o.im) / denom,
            (self.im * o.re - self.re * o.im) / denom,
        )

    def conj(self):
        return QComplex(self.re, -self.im)

    def norm_sq(self) -> Fraction:
        return self.re * self.re + self.im * self.im

    def __eq__(self, other) -> bool:
        o = other if isinstance(other, QComplex) else QComplex(other)
        return self.re == o.re and self.im == o.im

    def is_zero(self) -> bool:
        return self.re == 0 and self.im == 0

    def is_real(self) -> bool:
        return self.im == 0

    def __repr__(self) -> str:
        return f"QComplex({self.re}, {self.im})"


ZERO = QComplex(0, 0)
ONE = QComplex(1, 0)
IMAG = QComplex(0, 1)


def to_qmat(rows):
    return [[x if isinstance(x, QComplex) else QComplex(x) for x in r] for r in rows]


def mat_add(A, B):
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_sub(A, B):
    n = len(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]


def mat_scale(s, A):
    c = s if isinstance(s, QComplex) else QComplex(s)
    return [[c * x for x in row] for row in A]


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    k_len = len(B)
    out = [[ZERO for _ in range(m)] for _ in range(n)]
    for i in range(n):
        for j in range(m):
            acc = ZERO
            for k in range(k_len):
                acc = acc + A[i][k] * B[k][j]
            out[i][j] = acc
    return out


def mat_adj(A):
    n = len(A)
    m = len(A[0])
    return [[A[j][i].conj() for j in range(n)] for i in range(m)]


def mat_eq(A, B) -> bool:
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    for i in range(len(A)):
        for j in range(len(A[0])):
            if A[i][j] != B[i][j]:
                return False
    return True


def mat_eye(n: int):
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def mat_trace(A) -> QComplex:
    acc = ZERO
    for i in range(len(A)):
        acc = acc + A[i][i]
    return acc


def mat_frob_sq(A) -> Fraction:
    acc = Fraction(0)
    for row in A:
        for x in row:
            acc += x.norm_sq()
    return acc


def mat_comm(A, B):
    return mat_sub(mat_mul(A, B), mat_mul(B, A))


def mat_is_hermitian(A) -> bool:
    n = len(A)
    for i in range(n):
        if len(A[i]) != n:
            return False
        if not A[i][i].is_real():
            return False
        for j in range(i + 1, n):
            if A[i][j] != A[j][i].conj():
                return False
    return True


def mat_det(A) -> QComplex:
    """Exact determinant over Q[i] by Gaussian elimination with pivoting."""
    n = len(A)
    M = [[A[i][j] for j in range(n)] for i in range(n)]
    det = ONE
    for col in range(n):
        pivot = -1
        for row in range(col, n):
            if not M[row][col].is_zero():
                pivot = row
                break
        if pivot == -1:
            return ZERO
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            det = -det
        piv_val = M[col][col]
        det = det * piv_val
        for row in range(col + 1, n):
            if not M[row][col].is_zero():
                factor = M[row][col] / piv_val
                for j in range(col, n):
                    M[row][j] = M[row][j] - factor * M[col][j]
    return det


def mat_inv(A):
    """Exact matrix inverse over Q[i] by Gauss-Jordan elimination."""
    n = len(A)
    aug = [
        [A[i][j] for j in range(n)] + [ONE if i == j else ZERO for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = -1
        for row in range(col, n):
            if not aug[row][col].is_zero():
                pivot = row
                break
        require(pivot != -1, "Matrix is singular in mat_inv")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for j in range(2 * n):
            aug[col][j] = aug[col][j] / piv_val
        for row in range(n):
            if row != col and not aug[row][col].is_zero():
                factor = aug[row][col]
                for j in range(2 * n):
                    aug[row][j] = aug[row][j] - factor * aug[col][j]
    return [row[n:] for row in aug]


def hermitian_ldlt_is_pd(A) -> bool:
    """Exact Hermitian LDL* check for strict positive definiteness (all pivots > 0)."""
    if not mat_is_hermitian(A):
        return False
    n = len(A)
    L = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    D = [Fraction(0) for _ in range(n)]
    for j in range(n):
        acc = A[j][j]
        for k in range(j):
            acc = acc - QComplex(D[k]) * QComplex(L[j][k].norm_sq())
        if not acc.is_real() or acc.re <= 0:
            return False
        D[j] = acc.re
        for i in range(j + 1, n):
            s = A[i][j]
            for k in range(j):
                s = s - QComplex(D[k]) * L[i][k] * L[j][k].conj()
            L[i][j] = s / QComplex(D[j])
    return True


def hermitian_ldlt_is_psd(A) -> bool:
    """Exact Hermitian PSD check via pivoted symmetric Schur-complement elimination."""
    if not mat_is_hermitian(A):
        return False
    n = len(A)
    M = [[A[i][j] for j in range(n)] for i in range(n)]
    for k in range(n):
        # Diagonal entries must be real and >= 0
        for i in range(k, n):
            if not M[i][i].is_real() or M[i][i].re < 0:
                return False
        # Pick largest diagonal pivot >= 0
        pivot = k
        for i in range(k + 1, n):
            if M[i][i].re > M[pivot][pivot].re:
                pivot = i
        if M[pivot][pivot].re == 0:
            # Remaining block must be identically zero
            for i in range(k, n):
                for j in range(k, n):
                    if not M[i][j].is_zero():
                        return False
            return True
        if pivot != k:
            M[k], M[pivot] = M[pivot], M[k]
            for r in range(n):
                M[r][k], M[r][pivot] = M[r][pivot], M[r][k]
        piv = M[k][k].re
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = M[i][j] - (M[i][k] * M[k][j]) / QComplex(piv)
    return True


def exact_cnd_product(matrices, weights) -> Fraction:
    """Compute exact rational product prod_{i,j} det(X_i + X_j)^{c_i * c_j}.

    Requires:
      - all matrices are Hermitian and strictly positive definite (LDL*);
      - weights are integers with sum(weights) == 0.
    Returns a positive Fraction; strictly > 1 certifies sum c_i c_j delta_S^2(X_i, X_j) > 0.
    """
    m = len(matrices)
    require(m == len(weights) and m >= 2, "Mismatched or trivial witness length")
    for w in weights:
        require(isinstance(w, int), "Weights must be exact integers")
    require(sum(weights) == 0, "CND weights must sum to zero")
    for idx, X in enumerate(matrices):
        require(hermitian_ldlt_is_pd(X), f"Matrix {idx} failed exact Hermitian LDL* PD check")

    num = 1
    den = 1
    # Use symmetry: det(X_i + X_j) == det(X_j + X_i)
    for i in range(m):
        for j in range(i, m):
            exp = weights[i] * weights[j] * (1 if i == j else 2)
            if exp == 0:
                continue
            d_ij = mat_det(mat_add(matrices[i], matrices[j]))
            require(d_ij.is_real() and d_ij.re > 0, f"det(X_{i}+X_{j}) not positive real")
            val = d_ij.re
            if exp > 0:
                num *= val.numerator ** exp
                den *= val.denominator ** exp
            else:
                k = -exp
                num *= val.denominator ** k
                den *= val.numerator ** k
    return Fraction(num, den)


# ---------------------------------------------------------------------------
# Formal power series / polynomial arithmetic in Q[t]/(t^5)
# ---------------------------------------------------------------------------

def poly_add(p, q):
    return [p[k] + q[k] for k in range(5)]


def poly_sub(p, q):
    return [p[k] - q[k] for k in range(5)]


def poly_mul(p, q):
    out = [ZERO for _ in range(5)]
    for i in range(5):
        for j in range(5 - i):
            out[i + j] = out[i + j] + p[i] * q[j]
    return out


def poly_mat_det_mod_t5(A_poly):
    """Exact determinant of an n x n matrix over Q[i][t]/(t^5) (small n <= 4 via Leibniz)."""
    n = len(A_poly)
    zero_p = [ZERO for _ in range(5)]
    one_p = [ONE, ZERO, ZERO, ZERO, ZERO]
    if n == 1:
        return A_poly[0][0]
    if n == 2:
        return poly_sub(
            poly_mul(A_poly[0][0], A_poly[1][1]),
            poly_mul(A_poly[0][1], A_poly[1][0]),
        )
    if n == 3:
        perms = [
            ((0, 1, 2), 1),
            ((1, 2, 0), 1),
            ((2, 0, 1), 1),
            ((0, 2, 1), -1),
            ((1, 0, 2), -1),
            ((2, 1, 0), -1),
        ]
        acc = zero_p
        for perm, sgn in perms:
            term = poly_mul(
                poly_mul(A_poly[0][perm[0]], A_poly[1][perm[1]]),
                A_poly[2][perm[2]],
            )
            acc = poly_add(acc, term) if sgn == 1 else poly_sub(acc, term)
        return acc
    raise RuntimeError("poly_mat_det_mod_t5 supports n <= 3")


def poly_log_1_plus_mod_t5(p):
    """Exact formal series log(p(t)) mod t^5 when p(0) == 1."""
    require(p[0] == ONE, "poly_log_1_plus_mod_t5 requires constant term 1")
    u = [ZERO, p[1], p[2], p[3], p[4]]
    u2 = poly_mul(u, u)
    u3 = poly_mul(u2, u)
    u4 = poly_mul(u3, u)
    out = [ZERO for _ in range(5)]
    for k in range(5):
        out[k] = (
            u[k]
            - QComplex(Fraction(1, 2)) * u2[k]
            + QComplex(Fraction(1, 3)) * u3[k]
            - QComplex(Fraction(1, 4)) * u4[k]
        )
    return out


# ---------------------------------------------------------------------------
# Individual Theorem Checks
# ---------------------------------------------------------------------------

def check_theorem_1() -> None:
    """Theorem 1: Congruence, inversion, direct-sum invariance & congruence-commuting."""
    A = to_qmat([[1, 1], [0, 1]])
    A_inv = mat_inv(A)
    A_inv_adj = mat_adj(A_inv)
    D0 = to_qmat([[1, 0], [0, 1]])
    D1 = to_qmat([[1, 0], [0, 2]])
    D2 = to_qmat([[3, 0], [0, 1]])
    X0 = mat_mul(mat_mul(A_inv_adj, D0), A_inv)
    X1 = mat_mul(mat_mul(A_inv_adj, D1), A_inv)
    X2 = mat_mul(mat_mul(A_inv_adj, D2), A_inv)
    for X in (X0, X1, X2):
        require(hermitian_ldlt_is_pd(X), "Theorem 1 test matrix not PD")
    # Confirm ordinary non-commutativity yet exact congruence-commuting
    require(not mat_eq(mat_mul(X1, X2), mat_mul(X2, X1)), "X1 and X2 should not commute")
    X0_inv = mat_inv(X0)
    lhs = mat_mul(mat_mul(X1, X0_inv), X2)
    rhs = mat_mul(mat_mul(X2, X0_inv), X1)
    require(mat_eq(lhs, rhs), "Congruence-commuting identity X1 X0^{-1} X2 = X2 X0^{-1} X1 failed")

    # Congruence and inversion invariance of det((X+Y)/2)^2 / det(XY)
    def ratio_sq(X, Y):
        mid = mat_scale(Fraction(1, 2), mat_add(X, Y))
        dm = mat_det(mid)
        dxy = mat_det(mat_mul(X, Y))
        return (dm * dm) / dxy

    B = to_qmat([[2, QComplex(1, 1)], [QComplex(0, -1), 3]])
    r_orig = ratio_sq(X1, X2)
    r_cong = ratio_sq(mat_mul(mat_mul(mat_adj(B), X1), B), mat_mul(mat_mul(mat_adj(B), X2), B))
    r_inv = ratio_sq(mat_inv(X1), mat_inv(X2))
    require(r_orig == r_cong, "Congruence invariance of S-divergence ratio failed")
    require(r_orig == r_inv, "Inversion invariance of S-divergence ratio failed")
    print("[PASS] Check 1: Theorem 1 (congruence/inversion invariance & congruence-commuting)")


def check_theorem_2_identities() -> None:
    """Theorem 2(a) & 2(b): Exact identities for positive affine slices and Phi isometry."""
    # 1. Constant-trace identity over Q[i]: tr(X) = tr(Y) = c = 10
    c = Fraction(10)
    tr_mats = [
        to_qmat([[6, QComplex(1, 2)], [QComplex(1, -2), 4]]),
        to_qmat([[3, QComplex(-2, 1)], [QComplex(-2, -1), 7]]),
        to_qmat([[8, QComplex(0, -3)], [QComplex(0, 3), 2]]),
        to_qmat([[5, QComplex(3, 1)], [QComplex(3, -1), 5]]),
    ]
    for X in tr_mats:
        require(hermitian_ldlt_is_pd(X), "Constant-trace test matrix not PD")
        require(mat_trace(X) == QComplex(c), "Trace mismatch")
    half_c_I = mat_scale(c / 2, mat_eye(2))
    for X in tr_mats:
        Hx = mat_sub(X, half_c_I)
        for Y in tr_mats:
            Hy = mat_sub(Y, half_c_I)
            lhs = mat_det(mat_scale(Fraction(1, 2), mat_add(X, Y))).re
            rhs = (mat_det(X).re + mat_det(Y).re) / 2 + mat_frob_sq(mat_sub(Hx, Hy)) / 8
            require(lhs == rhs, "Constant-trace Laplace-Gaussian identity mismatch")

    # 2. Fixed-entry (det W = 0) identity over Q[i]: X_11 = Y_11 = 5
    fe_mats = [
        to_qmat([[5, QComplex(1, 2)], [QComplex(1, -2), 4]]),
        to_qmat([[5, QComplex(-3, 1)], [QComplex(-3, -1), 7]]),
        to_qmat([[5, QComplex(2, -3)], [QComplex(2, 3), 6]]),
    ]
    for X in fe_mats:
        require(hermitian_ldlt_is_pd(X), "Fixed-entry test matrix not PD")
        require(X[0][0] == QComplex(5), "Fixed-entry X_11 != 5")
    for X in fe_mats:
        for Y in fe_mats:
            lhs = mat_det(mat_scale(Fraction(1, 2), mat_add(X, Y))).re
            rhs = (mat_det(X).re + mat_det(Y).re) / 2 + (X[0][1] - Y[0][1]).norm_sq() / 4
            require(lhs == rhs, "Fixed-entry Laplace-Gaussian identity mismatch")

    # 3. Indefinite real hyperplane X_11 - X_22 = 1 null-coordinate identity & PSD series check
    indef_params = [
        (Fraction(1), Fraction(0)),
        (Fraction(2), Fraction(1)),
        (Fraction(2), Fraction(-2)),
        (Fraction(5, 2), Fraction(5, 2)),
        (Fraction(4), Fraction(-3)),
        (Fraction(1, 2), Fraction(1, 2)),
    ]
    indef_mats = [to_qmat([[a + 1, b], [b, a]]) for a, b in indef_params]
    null_coords = [(a + Fraction(1, 2) + b, a + Fraction(1, 2) - b) for a, b in indef_params]
    for idx, (X, (u, v)) in enumerate(zip(indef_mats, null_coords)):
        require(hermitian_ldlt_is_pd(X), f"Indefinite real test matrix {idx} not PD")
        require(u > 0 and v > 0 and u * v > Fraction(1, 4), "Null-coordinate positivity failed")
    for i, X in enumerate(indef_mats):
        ui, vi = null_coords[i]
        for j, Y in enumerate(indef_mats):
            uj, vj = null_coords[j]
            prod_uv = (ui + uj) * (vi + vj)
            require(prod_uv > 1, "(u+u')(v+v') > 1 failed")
            lhs = mat_det(mat_scale(Fraction(1, 2), mat_add(X, Y))).re
            rhs = ((ui + uj) / 2) * ((vi + vj) / 2) * (1 - Fraction(1, 1) / prod_uv)
            require(lhs == rhs, "Null-coordinate determinant identity mismatch")
    # Verify (u_i + u_j)^{-k} (v_i + v_j)^{-k} is exact PSD for k = 1, 2, 3
    for k in (1, 2, 3):
        G = [
            [
                QComplex(Fraction(1, 1) / (((null_coords[i][0] + null_coords[j][0]) * (null_coords[i][1] + null_coords[j][1])) ** k))
                for j in range(len(null_coords))
            ]
            for i in range(len(null_coords))
        ]
        require(hermitian_ldlt_is_psd(G), f"Schur kernel (u+u')^-{k}(v+v')^-{k} failed exact PSD check")

    # 4. Exact linear delta_S-isometry Phi: P_2(R) -> H_{diag(1,-1), 0}(C)
    def phi_iso(M):
        a = (M[0][0].re + M[1][1].re) / 2
        x = (M[0][0].re - M[1][1].re) / 2
        y = M[0][1].re
        return to_qmat([[a, QComplex(x, y)], [QComplex(x, -y), a]])

    real_pts = [
        to_qmat([[1, 0], [0, 1]]),
        to_qmat([[10, 0], [0, 10]]),
        to_qmat([[11, 0], [0, 1]]),
        to_qmat([[1, 0], [0, 11]]),
        to_qmat([[6, 5], [5, 6]]),
    ]
    img_pts = [phi_iso(M) for M in real_pts]
    for M, P in zip(real_pts, img_pts):
        require(P[0][0] == P[1][1], "Phi image does not satisfy X_11 = X_22")
        require(hermitian_ldlt_is_pd(P), "Phi image not PD")
        require(mat_det(M) == mat_det(P), "Phi did not preserve det")
    for i in range(len(real_pts)):
        for j in range(len(real_pts)):
            require(
                mat_det(mat_add(real_pts[i], real_pts[j])) == mat_det(mat_add(img_pts[i], img_pts[j])),
                "Phi did not preserve det(X+Y)",
            )
    print("[PASS] Check 2: Theorem 2(a)&(b) (exact positive affine-slice identities & Phi isometry)")


def build_p2_real_witness():
    mats = [
        to_qmat([[1, 0], [0, 1]]),
        to_qmat([[10, 0], [0, 10]]),
        to_qmat([[11, 0], [0, 1]]),
        to_qmat([[1, 0], [0, 11]]),
        to_qmat([[6, 5], [5, 6]]),
    ]
    weights = [3, 3, -2, -2, -2]
    return mats, weights


def check_theorem_2c_p2_witness() -> None:
    """Theorem 2(c): Exact 5-point integer CND witness in P_2(R)."""
    mats, weights = build_p2_real_witness()
    prod = exact_cnd_product(mats, weights)
    expected = Fraction(2**18 * 5**18 * 11**12 * 47**16, 3**56 * 7**36)
    require(prod == expected, "P_2(R) exact factored product mismatch")
    require(prod > Fraction(128, 100), "P_2(R) CND product not > 1.28")
    print(f"[PASS] Check 3: Theorem 2(c) (P_2(R) 5-pt witness exact product > 1; > 128/100)")


def check_theorem_2b_indef_complex_witness() -> None:
    """Theorem 2(b): Exact 5-point Gaussian-integer witness in H_{diag(1,-1), 1}(C)."""
    mats = [
        to_qmat([[11, 0], [0, 10]]),
        to_qmat([[101, 0], [0, 100]]),
        to_qmat([[61, 50], [50, 60]]),
        to_qmat([[61, -50], [-50, 60]]),
        to_qmat([[61, QComplex(0, 50)], [QComplex(0, -50), 60]]),
    ]
    weights = [3, 3, -2, -2, -2]
    for idx, Y in enumerate(mats):
        require(Y[0][0] - Y[1][1] == ONE, f"Y_{idx} violates Y_11 - Y_22 = 1")
    prod = exact_cnd_product(mats, weights)
    require(prod > Fraction(116, 100), "H_{diag(1,-1), 1}(C) CND product not > 1.16")
    print("[PASS] Check 4: Theorem 2(b) (H_{diag(1,-1), 1}(C) 5-pt Gaussian-integer witness > 116/100)")


def check_theorem_3a_const_trace_p3() -> None:
    """Theorem 3(a): Exact 5-point integer witness in T_30 P_3(R)."""
    p2_mats, weights = build_p2_real_witness()
    p3_mats = []
    for X in p2_mats:
        tr2 = X[0][0].re + X[1][1].re
        d3 = Fraction(30) - tr2
        require(d3 > 0, "Third diagonal not positive")
        M = to_qmat([
            [X[0][0], X[0][1], 0],
            [X[1][0], X[1][1], 0],
            [0, 0, d3],
        ])
        require(mat_trace(M) == QComplex(30), "Trace != 30")
        p3_mats.append(M)
    prod = exact_cnd_product(p3_mats, weights)
    expected_p3 = Fraction(2**18 * 5**18 * 11**12 * 47**16, 3**56 * 7**36) * Fraction(
        2**27 * 3**72 * 5**9 * 19**18, 7**27 * 23**36
    )
    require(prod == expected_p3, "T_30 P_3(R) exact factored product mismatch")
    require(prod > Fraction(114, 100), "T_30 P_3(R) CND product not > 1.14")
    print("[PASS] Check 5: Theorem 3(a) (T_30 P_3(R) 5-pt integer witness > 114/100)")


def check_theorem_3b_s1_p2_real_embedding() -> None:
    """Theorem 3(b): Exact Cayley-Poincare rational identity & PSD checks on S_1 P_2(R)."""
    # Rational points (a, b, d) with a, d > 0 and a*d - b^2 = 1
    pts = [
        (Fraction(1), Fraction(0), Fraction(1)),
        (Fraction(2), Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(-2), Fraction(5)),
        (Fraction(5, 2), Fraction(3, 2), Fraction(13, 10)),
        (Fraction(4, 3), Fraction(-1, 3), Fraction(5, 6)),
        (Fraction(7, 2), Fraction(5, 2), Fraction(29, 14)),
    ]
    mats = []
    zs = []
    for a, b, d in pts:
        X = to_qmat([[a, b], [b, d]])
        require(hermitian_ldlt_is_pd(X), "S_1 P_2(R) sample point not PD")
        require(mat_det(X) == ONE, "S_1 P_2(R) sample point det != 1")
        denom = a + d + 2
        z = QComplex((a - d) / denom, (2 * b) / denom)
        require(Fraction(1) - z.norm_sq() == Fraction(4) / denom, "1 - |z|^2 identity failed")
        require(z.norm_sq() < 1, "|z| < 1 failed")
        mats.append(X)
        zs.append(z)

    m = len(mats)
    for i in range(m):
        for j in range(m):
            lhs = mat_det(mat_scale(Fraction(1, 2), mat_add(mats[i], mats[j]))).re
            one_minus_zw = ONE - zs[i] * zs[j].conj()
            rhs = one_minus_zw.norm_sq() / ((Fraction(1) - zs[i].norm_sq()) * (Fraction(1) - zs[j].norm_sq()))
            require(lhs == rhs, f"Cayley-Poincare identity failed at pair ({i}, {j})")

    # Exact PSD check of truncated Dirichlet Gram matrix sum_{k=1}^{10} (1/k) z_i^k conj(z_j)^k
    G_dir = [[ZERO for _ in range(m)] for _ in range(m)]
    for i in range(m):
        for j in range(m):
            p = ONE
            zw = zs[i] * zs[j].conj()
            acc = ZERO
            for k in range(1, 11):
                p = p * zw
                acc = acc + p / QComplex(k)
            G_dir[i][j] = acc
    require(hermitian_ldlt_is_psd(G_dir), "Truncated Dirichlet Gram matrix failed exact PSD check")

    # Exact PSD check of beta=1 kernel exp(-delta_S^2(X_i, X_j)) = 1 / det((X_i+X_j)/2)
    K1 = [
        [QComplex(Fraction(1) / mat_det(mat_scale(Fraction(1, 2), mat_add(mats[i], mats[j]))).re) for j in range(m)]
        for i in range(m)
    ]
    require(hermitian_ldlt_is_psd(K1), "beta=1 S-divergence kernel on S_1 P_2(R) failed exact PSD check")
    print("[PASS] Check 6: Theorem 3(b) (S_1 P_2(R) Cayley-Poincare identity & exact Gram PSD checks)")


def check_theorem_3b_s_p3_real_12pt_witness() -> None:
    """Theorem 3(b) & 4: Exact 12-point +/-1 witness on O_{(144,36,9)} in S_46656 P_3(R) cap T_189 P_3(R)."""
    def householder_x3(v):
        return to_qmat([
            [(3 if i == j else 0) - 2 * v[i] * v[j] for j in range(3)]
            for i in range(3)
        ])

    I3 = mat_eye(3)
    P12 = to_qmat([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    P23 = to_qmat([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    D = to_qmat([[16, 0, 0], [0, 4, 0], [0, 0, 1]])
    nine_I = mat_scale(9, I3)

    signs = [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]
    perms = [I3, P12, P23]
    mats = []
    idx = 0
    for P in perms:
        for v in signs:
            R = mat_mul(P, householder_x3(v))
            require(mat_eq(mat_mul(mat_adj(R), R), nine_I), f"R_{idx}^T R_{idx} != 9 I_3")
            M = mat_mul(mat_mul(R, D), mat_adj(R))
            require(mat_det(M) == QComplex(46656), f"M_{idx} det != 46656")
            require(mat_trace(M) == QComplex(189), f"M_{idx} tr != 189")
            mats.append(M)
            idx += 1

    weights = [-1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, -1]
    prod = exact_cnd_product(mats, weights)
    expected = Fraction(2 * 17 * 29 * 29 * 457, 3 * 3 * 5 * 5 * 233 * 233) ** 8
    require(prod == expected, "12-pt O_{(144,36,9)} exact 8th-power product mismatch")
    require(prod > Fraction(171, 100), "12-pt O_{(144,36,9)} CND product not > 1.71")
    print("[PASS] Check 7: Theorem 3(b) (12-pt +/-1 witness on S_46656 P_3(R) cap T_189 P_3(R) = (13067458/12215025)^8 > 1)")


def check_theorem_3bc_s1_p2_complex_and_wallach() -> None:
    """Theorem 3(b) & 3(c): 5-pt regular-tetrahedron witness on S_1 P_2(C) & H^3 identities."""
    mats = [
        to_qmat([[1, 0], [0, 1]]),
        to_qmat([[3, QComplex(1, -1)], [QComplex(1, 1), 1]]),
        to_qmat([[1, QComplex(1, 1)], [QComplex(1, -1), 3]]),
        to_qmat([[1, QComplex(-1, -1)], [QComplex(-1, 1), 3]]),
        to_qmat([[3, QComplex(-1, 1)], [QComplex(-1, -1), 1]]),
    ]
    weights = [-4, 1, 1, 1, 1]
    for idx, X in enumerate(mats):
        require(hermitian_ldlt_is_pd(X), f"Tetrahedron X_{idx} not PD")
        require(mat_det(X) == ONE, f"Tetrahedron X_{idx} det != 1")
    for k in range(1, 5):
        require(
            mat_det(mat_scale(Fraction(1, 2), mat_add(mats[0], mats[k]))) == QComplex(Fraction(3, 2)),
            f"det((X_0 + X_{k})/2) != 3/2",
        )
    for j in range(1, 5):
        for k in range(j + 1, 5):
            require(
                mat_det(mat_scale(Fraction(1, 2), mat_add(mats[j], mats[k]))) == QComplex(3),
                f"det((X_{j} + X_{k})/2) != 3",
            )
    prod = exact_cnd_product(mats, weights)
    expected = Fraction(256, 243) ** 4
    require(prod == expected and prod > 1, "Regular-tetrahedron product != (256/243)^4")

    # Upper half-space parameterization identity for S_1 P_2(C) cong H^3 (checked on exact examples;
    # general Fourier / Lorentz-cone threshold proof is established analytically in proof.md)
    uhs_pts = [
        (Fraction(0), Fraction(0), Fraction(1)),
        (Fraction(2), Fraction(-3), Fraction(1, 2)),
        (Fraction(-1, 3), Fraction(4, 5), Fraction(7, 3)),
        (Fraction(5, 2), Fraction(1, 4), Fraction(3, 5)),
    ]
    def uhs_mat(x1, x2, y):
        return to_qmat([
            [Fraction(1) / y, QComplex(x1 / y, x2 / y)],
            [QComplex(x1 / y, -x2 / y), (y * y + x1 * x1 + x2 * x2) / y],
        ])
    uhs_mats = [uhs_mat(*pt) for pt in uhs_pts]
    for M in uhs_mats:
        require(hermitian_ldlt_is_pd(M) and mat_det(M) == ONE, "UHS matrix failed PD/det=1")
    for i, (x1, x2, y) in enumerate(uhs_pts):
        for j, (x1p, x2p, yp) in enumerate(uhs_pts):
            lhs = 4 * mat_det(mat_scale(Fraction(1, 2), mat_add(uhs_mats[i], uhs_mats[j]))).re
            rhs = ((y + yp) ** 2 + (x1 - x1p) ** 2 + (x2 - x2p) ** 2) / (y * yp)
            require(lhs == rhs, "Upper half-space determinant identity failed")

    # Exact algebraic check of convexity flip in 2^{2-2b} - 2*3^{2-2b} + 4^{2-2b}:
    # At b = 1/2 (p = 1): 2 - 6 + 4 = 0.
    require(2 - 2 * 3 + 4 == 0, "Wallach boundary b=1/2 convexity flip check failed")
    # At b = 1/4 (p = 3/2): prove 2*sqrt(2) + 8 > 6*sqrt(3) in exact integers:
    # (2*sqrt(2) + 8)^2 = 72 + 32*sqrt(2); (6*sqrt(3))^2 = 108;
    # Need 32*sqrt(2) > 36 <=> (32)^2 * 2 = 2048 > 1296 = 36^2.
    require(32 * 32 * 2 > 36 * 36, "Wallach sub-threshold b=1/4 strict convexity check failed")
    print("[PASS] Check 8: Theorem 3(b)&(c) (S_1 P_2(C) exact (256/243)^4 witness & UHS identity examples)")


def check_theorem_4_rank1_orbits() -> None:
    """Theorem 4: Exact rank-1 projective orbit determinant identity in n = 2, 3, 4 over Q[i]."""
    # Exact unit vectors over Q[i] (norm_sq == 1)
    unit_sets = {
        2: [
            [QComplex(Fraction(3, 5), 0), QComplex(0, Fraction(4, 5))],
            [QComplex(Fraction(5, 13), Fraction(12, 13)), ZERO],
            [QComplex(Fraction(1, 3), Fraction(2, 3)), QComplex(Fraction(2, 3), 0)],
        ],
        3: [
            [QComplex(Fraction(2, 3), 0), QComplex(0, Fraction(2, 3)), QComplex(Fraction(-1, 3), 0)],
            [QComplex(Fraction(1, 3), Fraction(2, 3)), QComplex(Fraction(2, 7), 0), QComplex(0, 0)],  # replaced below
        ],
        4: [
            [QComplex(Fraction(1, 2), 0), QComplex(0, Fraction(1, 2)), QComplex(Fraction(1, 2), 0), QComplex(0, Fraction(-1, 2))],
            [QComplex(Fraction(1, 3), Fraction(1, 3)), QComplex(Fraction(2, 3), 0), QComplex(0, Fraction(1, 3)), QComplex(Fraction(2, 3), 0)],  # replaced below
        ],
    }
    # Clean exact unit vectors for n = 3 (norms: 4+4+1=9, 1+4+4=9, 36+4+9=49) and n = 4 (norms: 1+1+1+1=4, 1+4+4+16=25)
    unit_sets[3] = [
        [QComplex(Fraction(2, 3), 0), QComplex(0, Fraction(2, 3)), QComplex(Fraction(-1, 3), 0)],
        [QComplex(Fraction(1, 3), Fraction(2, 3)), QComplex(0, 0), QComplex(0, Fraction(2, 3))],
        [QComplex(Fraction(6, 7), 0), QComplex(Fraction(2, 7), 0), QComplex(0, Fraction(-3, 7))],
    ]
    unit_sets[4] = [
        [QComplex(Fraction(1, 2), 0), QComplex(0, Fraction(1, 2)), QComplex(Fraction(1, 2), 0), QComplex(0, Fraction(-1, 2))],
        [QComplex(Fraction(1, 5), Fraction(2, 5)), QComplex(0, Fraction(2, 5)), QComplex(Fraction(-4, 5), 0), ZERO],
        [QComplex(Fraction(2, 5), 0), QComplex(Fraction(1, 5), Fraction(4, 5)), QComplex(0, Fraction(2, 5)), ZERO],
    ]

    def proj_mat(u):
        n = len(u)
        return [[u[i] * u[j].conj() for j in range(n)] for i in range(n)]

    for n, vecs in unit_sets.items():
        for u in vecs:
            nsq = sum((z.norm_sq() for z in u), Fraction(0))
            require(nsq == 1, f"Test vector in C^{n} is not unit norm: {nsq}")
        I_n = mat_eye(n)
        for alpha in (Fraction(7, 3), Fraction(-3, 5)):
            xs = [mat_add(I_n, mat_scale(alpha, proj_mat(u))) for u in vecs]
            ps = [proj_mat(u) for u in vecs]
            for X in xs:
                require(hermitian_ldlt_is_pd(X), f"Orbit matrix in P_{n}(C) not PD")
                require(mat_det(X) == QComplex(1 + alpha), "Orbit det != 1 + alpha")
            for i in range(len(vecs)):
                for j in range(len(vecs)):
                    lhs = mat_det(mat_scale(Fraction(1, 2), mat_add(xs[i], xs[j]))).re
                    rhs = (1 + alpha) + (alpha * alpha) * mat_frob_sq(mat_sub(ps[i], ps[j])) / 8
                    require(lhs == rhs, f"Rank-1 orbit identity mismatch for n={n}, alpha={alpha}")
    print("[PASS] Check 9: Theorem 4 (rank-1 projective orbit exact identity for n=2,3,4 & alpha > -1)")


def compute_Q4(Hs, weights) -> Fraction:
    m = len(Hs)
    n = len(Hs[0])
    M = [[ZERO for _ in range(n)] for _ in range(n)]
    for i in range(m):
        M = mat_add(M, mat_scale(weights[i], mat_mul(Hs[i], Hs[i])))
    comm_sum = Fraction(0)
    for i in range(m):
        for j in range(m):
            comm_sum += Fraction(weights[i] * weights[j]) * mat_frob_sq(mat_comm(Hs[i], Hs[j]))
    return -6 * mat_frob_sq(M) + comm_sum


def taylor_cnd_mod_t5(Hs, weights):
    """Exact polynomial sum_{i,j} c_i c_j log det(I + t (H_i + H_j)/2) in Q[t]/(t^5)."""
    m = len(Hs)
    n = len(Hs[0])
    acc = [ZERO for _ in range(5)]
    for i in range(m):
        for j in range(m):
            w = weights[i] * weights[j]
            if w == 0:
                continue
            mid = mat_scale(Fraction(1, 2), mat_add(Hs[i], Hs[j]))
            # Build I + t * mid as matrix of degree-4 polynomials
            A_poly = [
                [
                    [ONE if r == col else ZERO, mid[r][col], ZERO, ZERO, ZERO]
                    for col in range(n)
                ]
                for r in range(n)
            ]
            det_p = poly_mat_det_mod_t5(A_poly)
            log_p = poly_log_1_plus_mod_t5(det_p)
            for k in range(5):
                acc[k] = acc[k] + QComplex(w) * log_p[k]
    return acc


def check_theorem_5_Q4_and_local_witness() -> None:
    """Theorem 5: Exact Q_4 Taylor identity, translation invariance, SOS identity, m=4<=0, 5-pt Q_4=+614400."""
    I2 = mat_eye(2)
    sz = to_qmat([[1, 0], [0, -1]])
    sx = to_qmat([[0, 1], [1, 0]])
    sy = to_qmat([[0, -IMAG], [IMAG, 0]])

    # 1. Exact 5-point integer stencil in span(I2, sz, sx)
    H5 = [
        mat_scale(5, I2),
        mat_scale(-5, I2),
        mat_scale(5, sz),
        mat_add(mat_scale(-3, sz), mat_scale(4, sx)),
        mat_add(mat_scale(-3, sz), mat_scale(-4, sx)),
    ]
    c5 = [8, 8, -6, -5, -5]
    require(sum(c5) == 0, "5-pt stencil weights do not sum to 0")
    lin_sum = [[ZERO, ZERO], [ZERO, ZERO]]
    sq_sum = [[ZERO, ZERO], [ZERO, ZERO]]
    for H, w in zip(H5, c5):
        H2 = mat_mul(H, H)
        require(mat_eq(H2, mat_scale(25, I2)), "5-pt stencil H_i^2 != 25*I2 (||H_i||_op != 5)")
        lin_sum = mat_add(lin_sum, mat_scale(w, H))
        sq_sum = mat_add(sq_sum, mat_scale(w, H2))
    require(mat_eq(lin_sum, [[ZERO, ZERO], [ZERO, ZERO]]), "5-pt stencil sum c_i H_i != 0")
    require(mat_eq(sq_sum, [[ZERO, ZERO], [ZERO, ZERO]]), "5-pt stencil sum c_i H_i^2 != 0")

    q4_val = compute_Q4(H5, c5)
    require(q4_val == Fraction(614400), f"Expected Q_4 = 614400, got {q4_val}")

    # Verify exact polynomial expansion in Q[t]/(t^5)
    poly5 = taylor_cnd_mod_t5(H5, c5)
    for k in range(4):
        require(poly5[k] == ZERO, f"Order t^{k} term did not vanish in 5-pt stencil")
    require(poly5[4] == QComplex(q4_val / 64), "Order t^4 term != Q_4 / 64 in 5-pt stencil")

    # Verify exact translation invariance with a non-commuting Hermitian shift A
    A_shift = to_qmat([[3, QComplex(2, -5)], [QComplex(2, 5), -1]])
    H5_shifted = [mat_sub(H, A_shift) for H in H5]
    require(compute_Q4(H5_shifted, c5) == q4_val, "Q_4 failed exact translation invariance")

    # Verify exact finite-epsilon = 1/100 witness X_i = 100*I2 + H_i (scaled integer matrices; ||eps*H_i||_op = 5/100 = 1/20)
    X5_eps = [mat_add(mat_scale(100, I2), H) for H in H5]
    prod_eps = exact_cnd_product(X5_eps, c5)
    require(prod_eps > 1, "Finite-epsilon=1/100 local witness failed exact product > 1")

    # 2. Verify Q_4 <= 0 and exact t^4 Taylor match on non-commuting 4-point balanced 3x3 stencil
    U3 = to_qmat([
        [2, QComplex(1, -1), 0],
        [QComplex(1, 1), -1, QComplex(0, 2)],
        [0, QComplex(0, -2), 1],
    ])
    V3 = to_qmat([
        [-1, QComplex(0, 3), QComplex(2, 0)],
        [QComplex(0, -3), 2, QComplex(1, 1)],
        [QComplex(2, 0), QComplex(1, -1), 0],
    ])
    # 4 points in affine 2-plane with sum c_i = 0 and sum c_i H_i = 0
    c4 = [1, 1, -1, -1]
    H4 = [
        mat_add(U3, V3),
        mat_sub(mat_scale(-1, U3), V3),
        mat_sub(U3, V3),
        mat_sub(V3, U3),
    ]
    q4_4pt = compute_Q4(H4, c4)
    poly4 = taylor_cnd_mod_t5(H4, c4)
    for k in range(4):
        require(poly4[k] == ZERO, f"4-pt order t^{k} did not vanish")
    require(poly4[4] == QComplex(q4_4pt / 64), "4-pt order t^4 != Q_4 / 64")
    require(q4_4pt <= 0, "4-pt balanced stencil had Q_4 > 0")

    # 3. Verify exact sum-of-squares identity ||A^2+B^2||_F^2 - ||[A,B]||_F^2 == ||A^2-B^2||_F^2 + ||AB+BA||_F^2
    A2 = mat_mul(U3, U3)
    B2 = mat_mul(V3, V3)
    lhs_sos = mat_frob_sq(mat_add(A2, B2)) - mat_frob_sq(mat_comm(U3, V3))
    rhs_sos = mat_frob_sq(mat_sub(A2, B2)) + mat_frob_sq(mat_add(mat_mul(U3, V3), mat_mul(V3, U3)))
    require(lhs_sos == rhs_sos and lhs_sos >= 0, "Exact Hermitian SOS matrix identity failed")
    print("[PASS] Check 10: Theorem 5 (exact Q[t]/(t^5) Taylor = Q_4/64, translation inv, SOS, Q_4=+614400 & eps=1/100 at radius 1/20)")


def check_negative_controls() -> None:
    """Four negative controls verifying invalid witnesses and broken identities are caught."""
    # NC1: Commuting / diagonal mutation of the 5-pt witness must satisfy CND (product < 1)
    diag_mats = [
        to_qmat([[1, 0], [0, 1]]),
        to_qmat([[10, 0], [0, 10]]),
        to_qmat([[11, 0], [0, 1]]),
        to_qmat([[1, 0], [0, 11]]),
        to_qmat([[11, 0], [0, 1]]),
    ]
    c5 = [3, 3, -2, -2, -2]
    prod_comm = exact_cnd_product(diag_mats, c5)
    require(prod_comm < 1, "NC1 failed: commuting witness unexpectedly violated CND")

    # NC2: Non-PD matrix must be rejected by exact LDL*
    bad_mats, weights = build_p2_real_witness()
    bad_mats[4] = to_qmat([[5, 6], [6, 5]])  # det = -11 < 0
    require(not hermitian_ldlt_is_pd(bad_mats[4]), "NC2 failed: non-PD matrix passed LDL*")
    caught_pd = False
    try:
        exact_cnd_product(bad_mats, weights)
    except RuntimeError:
        caught_pd = True
    require(caught_pd, "NC2 failed: exact_cnd_product did not reject non-PD matrix")

    # NC3: Unbalanced weights (sum c_i != 0) must be rejected
    good_mats, _ = build_p2_real_witness()
    caught_w = False
    try:
        exact_cnd_product(good_mats, [3, 3, -2, -2, -1])
    except RuntimeError:
        caught_w = True
    require(caught_w, "NC3 failed: exact_cnd_product did not reject unbalanced weights")

    # NC4: Perturbed Cayley-Poincare sign must fail identity check
    X = to_qmat([[2, 1], [1, 1]])
    Y = to_qmat([[1, -2], [-2, 5]])
    zX = QComplex(Fraction(1, 5), Fraction(2, 5))
    zY = QComplex(Fraction(-4, 8), Fraction(-4, 8))
    actual_det = mat_det(mat_scale(Fraction(1, 2), mat_add(X, Y))).re
    wrong_rhs = (ONE + zX * zY.conj()).norm_sq() / ((Fraction(1) - zX.norm_sq()) * (Fraction(1) - zY.norm_sq()))
    require(actual_det != wrong_rhs, "NC4 failed: broken sign identity unexpectedly matched")
    print("[PASS] Negative Controls: NC1 (commuting < 1), NC2 (non-PD rejected), NC3 (unbalanced weights rejected), NC4 (broken identity rejected)")


def main() -> int:
    t0_ns = time.perf_counter_ns()
    check_theorem_1()
    check_theorem_2_identities()
    check_theorem_2c_p2_witness()
    check_theorem_2b_indef_complex_witness()
    check_theorem_3a_const_trace_p3()
    check_theorem_3b_s1_p2_real_embedding()
    check_theorem_3b_s_p3_real_12pt_witness()
    check_theorem_3bc_s1_p2_complex_and_wallach()
    check_theorem_4_rank1_orbits()
    check_theorem_5_Q4_and_local_witness()
    check_negative_controls()
    elapsed_ns = time.perf_counter_ns() - t0_ns
    ms_int = elapsed_ns // 1_000_000
    ms_frac = elapsed_ns % 1_000_000
    print(f"ALL 10 EXACT CHECKS + 4 NEGATIVE CONTROLS PASSED in {ms_int}.{ms_frac:06d} ms (zero float, zero assert, -O-safe).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
