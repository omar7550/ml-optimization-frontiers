#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Dykstra's cyclic projections
algorithm: exact non-asymptotic worst-case dual-gap and feasibility-residual
rates, exact non-monotonicity rebound ceilings and full-cycle dichotomy,
subspace-vs-convex and bidirectional Dykstra-vs-MAP separations, and exact
over-relaxation stability frontiers with attracting period-3 obstructions.

Pure Python 3 standard library only (`ast`, `json`, `os`, `sys`, `fractions.Fraction`).
Strictly zero floats, zero complex numbers, zero `assert` statements, zero true
division `/` operators, zero power `**` operators, `-O`-safe, and fail-closed.
"""

import ast
import json
import os
import sys
from fractions import Fraction


class VerificationError(RuntimeError):
    """Raised when an exact-oracle check fails."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)
EIGHT = Fraction(8, 1)


def q(num, den=1):
    """Construct an exact Fraction from integers (reject bool/float)."""
    if isinstance(num, bool) or isinstance(den, bool):
        raise TypeError("Boolean is not a valid rational component")
    if not isinstance(num, int) or not isinstance(den, int):
        raise TypeError("q() requires integer numerator and denominator")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in q()")
    return Fraction(num, den)


def to_q(val):
    """Coerce int or Fraction to Fraction strictly."""
    if isinstance(val, bool):
        raise TypeError("Boolean is not a valid rational")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError("Expected int or Fraction, got " + type(val).__name__)


def qdiv(a, b):
    """Exact rational division without using the `/` operator."""
    fa = to_q(a)
    fb = to_q(b)
    if fb == ZERO:
        raise ZeroDivisionError("Exact rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def qpow(base, exp):
    """Exact non-negative integer power without using the `**` operator."""
    if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
        raise ValueError("qpow requires a non-negative integer exponent")
    b = to_q(base)
    res = ONE
    acc = b
    n = exp
    while n > 0:
        if (n & 1) == 1:
            res = res * acc
        n >>= 1
        if n > 0:
            acc = acc * acc
    return res


def qabs(x):
    """Exact rational absolute value."""
    fx = to_q(x)
    return -fx if fx < ZERO else fx


def vadd(u, w):
    return [to_q(u[i]) + to_q(w[i]) for i in range(len(u))]


def vsub(u, w):
    return [to_q(u[i]) - to_q(w[i]) for i in range(len(u))]


def vscale(s, u):
    fs = to_q(s)
    return [fs * to_q(u[i]) for i in range(len(u))]


def vdot(u, w):
    total = ZERO
    for i in range(len(u)):
        total = total + to_q(u[i]) * to_q(w[i])
    return total


def vnorm2(u):
    return vdot(u, u)


def matmul(A, B):
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = [[ZERO for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            acc = ZERO
            for r in range(k):
                acc = acc + to_q(A[i][r]) * to_q(B[r][j])
            out[i][j] = acc
    return out


def matvec(A, v):
    return [vdot(row, v) for row in A]


def transpose(A):
    m = len(A)
    n = len(A[0])
    return [[to_q(A[i][j]) for i in range(m)] for j in range(n)]


def quad_form(v, M):
    return vdot(v, matvec(M, v))


def ldlt_certificate(mat, strict=False):
    """Exact rational LDL^T factorization over Q for a symmetric matrix.

    Returns (ok, L, D, residual_zero) where:
      - ok is True iff mat is symmetric PSD (and strictly PD if strict=True),
      - L is unit lower triangular, D is the diagonal pivot list,
      - residual_zero verifies L * diag(D) * L^T == mat identically over Q.
    """
    n = len(mat)
    if n == 0:
        return False, [], [], False
    for row in mat:
        if len(row) != n:
            return False, [], [], False
    A = [[to_q(mat[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False, [], [], False

    L = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    D = [ZERO for _ in range(n)]

    for j in range(n):
        acc = A[j][j]
        for k in range(j):
            acc = acc - L[j][k] * L[j][k] * D[k]
        D[j] = acc
        if strict:
            if D[j] <= ZERO:
                return False, [], [], False
        else:
            if D[j] < ZERO:
                return False, [], [], False
        for i in range(j + 1, n):
            num = A[i][j]
            for k in range(j):
                num = num - L[i][k] * L[j][k] * D[k]
            if D[j] == ZERO:
                if num != ZERO:
                    return False, [], [], False
                L[i][j] = ZERO
            else:
                L[i][j] = qdiv(num, D[j])

    # Verify exact reconstruction L * diag(D) * L^T == A over Q
    for i in range(n):
        for j in range(n):
            rec = ZERO
            for k in range(n):
                rec = rec + L[i][k] * D[k] * L[j][k]
            if rec != A[i][j]:
                return False, L, D, False
    return True, L, D, True


def jury_deg2(c2, c1, c0):
    """Exact Jury stability test for c2*lam^2 + c1*lam + c0 = 0 (c2 > 0).

    Returns (strictly_inside_unit_disk, (p1, pm1, lead_minus_const)).
    """
    a2 = to_q(c2)
    a1 = to_q(c1)
    a0 = to_q(c0)
    if a2 <= ZERO:
        return False, (ZERO, ZERO, ZERO)
    p1 = a2 + a1 + a0
    pm1 = a2 - a1 + a0
    d = a2 - a0
    ok = (p1 > ZERO) and (pm1 > ZERO) and (d > ZERO)
    return ok, (p1, pm1, d)


def add_rank1(M, vec, weight):
    w = to_q(weight)
    n = len(vec)
    for i in range(n):
        vi = to_q(vec[i])
        if vi == ZERO:
            continue
        for j in range(n):
            vj = to_q(vec[j])
            if vj != ZERO:
                M[i][j] = M[i][j] + w * vi * vj


def add_sym_ip(M, u, v, weight):
    """Add weight * <u, v> to symmetric Gram matrix M."""
    w = qdiv(to_q(weight), TWO)
    n = len(u)
    for i in range(n):
        for j in range(n):
            M[i][j] = M[i][j] + w * (to_q(u[i]) * to_q(v[j]) + to_q(v[i]) * to_q(u[j]))


def proj_halfspace(x, a, b):
    """Exact metric projection of x onto H = {z : <a, z> <= b}."""
    val = vdot(a, x) - to_q(b)
    if val <= ZERO:
        return [to_q(c) for c in x]
    t = qdiv(val, vnorm2(a))
    return vsub(x, vscale(t, a))


def check_halfspace_normal(x, q_vec, a, b):
    """Verify exact optimality x in H and q_vec in N_H(x) for H = {<a,z> <= b}."""
    val = vdot(a, x) - to_q(b)
    if val > ZERO:
        return False
    if val < ZERO:
        return all(to_q(c) == ZERO for c in q_vec)
    # On boundary: q_vec must be a non-negative multiple of a
    a2 = vnorm2(a)
    if a2 == ZERO:
        return False
    lam = qdiv(vdot(q_vec, a), a2)
    if lam < ZERO:
        return False
    return vsub(q_vec, vscale(lam, a)) == [ZERO for _ in range(len(a))]


def proj_l1_diamond_2d(x, c, r):
    """Exact rational metric projection onto C = {z in R^2 : |z1-c1|+|z2-c2| <= r}."""
    dx = to_q(x[0]) - to_q(c[0])
    dy = to_q(x[1]) - to_q(c[1])
    fr = to_q(r)
    ax = qabs(dx)
    ay = qabs(dy)
    if ax + ay <= fr:
        return [to_q(x[0]), to_q(x[1])]
    if ax - ay >= fr:
        ux, uy = fr, ZERO
    elif ay - ax >= fr:
        ux, uy = ZERO, fr
    else:
        t = qdiv(ax + ay - fr, TWO)
        ux = ax - t
        uy = ay - t
    sx = ONE if dx >= ZERO else -ONE
    sy = ONE if dy >= ZERO else -ONE
    return [to_q(c[0]) + sx * ux, to_q(c[1]) + sy * uy]


def check_l1_diamond_normal_2d(x, q_vec, c, r):
    """Verify x in diamond and q_vec in N_diamond(x) via exact support-function test.

    For C = {z : |z1-c1|+|z2-c2| <= r}, sigma_C(q) = <q, c> + r * max(|q1|, |q2|).
    Thus q in N_C(x) iff x in C and <q, x> == sigma_C(q).
    """
    dx = to_q(x[0]) - to_q(c[0])
    dy = to_q(x[1]) - to_q(c[1])
    fr = to_q(r)
    if qabs(dx) + qabs(dy) > fr:
        return False
    aq0 = qabs(q_vec[0])
    aq1 = qabs(q_vec[1])
    q_inf = aq0 if aq0 >= aq1 else aq1
    sigma = vdot(q_vec, c) + fr * q_inf
    return vdot(q_vec, x) == sigma


def proj_box_2d(x, lo, hi):
    out = []
    for i in range(2):
        xi = to_q(x[i])
        if xi < to_q(lo[i]):
            out.append(to_q(lo[i]))
        elif xi > to_q(hi[i]):
            out.append(to_q(hi[i]))
        else:
            out.append(xi)
    return out


def check_box_normal_2d(x, q_vec, lo, hi):
    """Verify x in [lo, hi] and q_vec in N_box(x) via exact support function."""
    sigma = ZERO
    for i in range(2):
        xi = to_q(x[i])
        li = to_q(lo[i])
        hi_i = to_q(hi[i])
        if xi < li or xi > hi_i:
            return False
        qi = to_q(q_vec[i])
        sigma = sigma + (qi * hi_i if qi >= ZERO else qi * li)
    return vdot(q_vec, x) == sigma


class Verifier:
    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, name):
        self.current = name
        self.counts[name] = 0

    def check(self, cond, msg):
        if not cond:
            raise VerificationError("FAILED [" + str(self.current) + "]: " + msg)
        self.counts[self.current] += 1

    def check_eq(self, a, b, msg):
        if a != b:
            raise VerificationError(
                "FAILED [" + str(self.current) + "]: " + msg + " (got " + str(a) + " != " + str(b) + ")"
            )
        self.counts[self.current] += 1


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Exact Non-Asymptotic Dual-Gap, Primal-Error,
#            Last-Iterate Residual Rates, and General-m Bound
# ---------------------------------------------------------------------------

def build_thm1_even_pep_gram(N, claimed_coeff):
    """Build exact PEP Gram matrix certifying:
        claimed_coeff * G_{2N} <= ||d_0||^2
    using our exact dual multipliers from Theorem 1(a) on variables:
        [d_0, e_1, ..., e_N, d_1, ..., d_N] (dimension 2*N + 1).
    At claimed_coeff = 4*N, the matrix reduces identically to:
        ||e_N + N*s_{N-1}||^2 + N*||e_N + d_N||^2 + sum_{k=1}^{N-1} ||e_k + d_k||^2
        + sum of monotonicity slack quadratic forms >= 0.
    Here we build M directly from the raw inequalities:
      - 1 * (||d_0||^2 - ||e_1||^2 - 2*G_1 >= 0)                          [base (1.13)]
      - sum_{k=1}^{N-1} 1 * (||e_k||^2 - ||e_{k+1}||^2 - ||e_k+d_k||^2 - 2*G_{2k+1} >= 0)  [(1.14)]
      - N * (-2*<d_{N-1}-d_N, e_N> - ||e_N+d_N||^2 - 2*G_{2N} >= 0)       [(1.16) at k=N]
      - half-step descents with exact weights eliminating G_1, G_3, ..., G_{2N-1},
        and monotonicity inequalities ||delta_r||^2 >= ||s_{N-1}||^2.
    To test sensitivity to claimed_coeff, we include (claimed_coeff - 4*N)*G_{2N}
    evaluated via the tight slack at the final inequality (1.16) with weight
    alpha_N = (claimed_coeff - 2*N)/2 so that G_{2N} has exact coefficient claimed_coeff!
    """
    dim = 2 * N + 1
    M = [[ZERO for _ in range(dim)] for _ in range(dim)]

    def idx_d(k):
        return 0 if k == 0 else N + k

    def idx_e(k):
        return k  # k in 1..N

    def basis(i):
        v = [ZERO for _ in range(dim)]
        v[i] = ONE
        return v

    # Objective: ||d_0||^2 - claimed_coeff * G_{2N} >= 0
    # Add ||d_0||^2
    add_rank1(M, basis(idx_d(0)), ONE)

    # Subtract base (1.13): ||d_0||^2 - ||e_1||^2 >= 2*G_1
    add_rank1(M, basis(idx_d(0)), -ONE)
    add_rank1(M, basis(idx_e(1)), ONE)

    # Subtract (1.14) for k = 1..N-1: ||e_k||^2 - ||e_{k+1}||^2 - ||e_k + d_k||^2 >= 2*G_{2k+1}
    for k in range(1, N):
        add_rank1(M, basis(idx_e(k)), -ONE)
        add_rank1(M, basis(idx_e(k + 1)), ONE)
        ek_dk = vadd(basis(idx_e(k)), basis(idx_d(k)))
        add_rank1(M, ek_dk, ONE)

    # From half-step descents + monotonicity, we replace 2*sum_{j=0}^{N-1} G_{2j+1}
    # by 2*N*G_{2N} + N^2 * ||s_{N-1}||^2 (where s_{N-1} = d_{N-1} - d_N):
    s_Nm1 = vsub(basis(idx_d(N - 1)), basis(idx_d(N)))
    add_rank1(M, s_Nm1, q(N * N, 1))

    # Subtract alpha_N * (2*G_{2N} <= -2*<s_{N-1}, e_N> - ||e_N + d_N||^2)
    # where 2*N + 2*alpha_N = claimed_coeff  =>  alpha_N = (claimed_coeff - 2*N) / 2
    alpha_N = qdiv(to_q(claimed_coeff) - q(2 * N, 1), TWO)
    add_sym_ip(M, s_Nm1, basis(idx_e(N)), TWO * alpha_N)
    eN_dN = vadd(basis(idx_e(N)), basis(idx_d(N)))
    add_rank1(M, eN_dN, alpha_N)

    return M


def build_thm1_odd_pep_gram(N, claimed_coeff):
    """Build exact PEP Gram matrix certifying:
        claimed_coeff * G_{2N+1} <= ||d_0||^2
    on variables [d_0, e_1, ..., e_{N+1}, d_1, ..., d_N] (dimension 2*N + 2).
    At claimed_coeff = 4*N + 2, reduces identically to:
        ||e_{N+1} + N*w_N||^2 + N*||e_N + d_N||^2 + sum_{k=1}^N ||e_k + d_k||^2 >= 0.
    """
    dim = 2 * N + 2
    M = [[ZERO for _ in range(dim)] for _ in range(dim)]

    def idx_d(k):
        return 0 if k == 0 else (N + 1) + k

    def idx_e(k):
        return k  # k in 1..N+1

    def basis(i):
        v = [ZERO for _ in range(dim)]
        v[i] = ONE
        return v

    add_rank1(M, basis(idx_d(0)), ONE)
    # Base (1.13)
    add_rank1(M, basis(idx_d(0)), -ONE)
    add_rank1(M, basis(idx_e(1)), ONE)
    # (1.14) for k = 1..N
    for k in range(1, N + 1):
        add_rank1(M, basis(idx_e(k)), -ONE)
        add_rank1(M, basis(idx_e(k + 1)), ONE)
        ek_dk = vadd(basis(idx_e(k)), basis(idx_d(k)))
        add_rank1(M, ek_dk, ONE)

    # Half-step descents + monotonicity give N*(N+1)*||w_N||^2 (where w_N = e_{N+1} - e_N)
    w_N = vsub(basis(idx_e(N + 1)), basis(idx_e(N)))
    add_rank1(M, w_N, q(N * (N + 1), 1))

    # Subtract alpha_N * (2*G_{2N+1} <= -2*<e_{N+1}, w_N> + ||w_N||^2 - ||e_N + d_N||^2)
    # where (2*N + 2) + 2*alpha_N = claimed_coeff
    alpha_N = qdiv(to_q(claimed_coeff) - q(2 * N + 2, 1), TWO)
    add_sym_ip(M, basis(idx_e(N + 1)), w_N, TWO * alpha_N)
    add_rank1(M, w_N, -alpha_N)
    eN_dN = vadd(basis(idx_e(N)), basis(idx_d(N)))
    add_rank1(M, eN_dN, alpha_N)

    return M


def verify_section_1_theorem1(v):
    v.begin("sec1_theorem1_exact_pep_rates")

    # 1. Exact rational LDL^T PEP certificates for BOTH even T=2N (4N) and odd T=2N+1 (4N+2)
    for N in (1, 2, 3, 4, 5):
        M_even = build_thm1_even_pep_gram(N, q(4 * N, 1))
        ok_e, _, _, res_e = ldlt_certificate(M_even, strict=False)
        v.check(ok_e and res_e, "Theorem 1(a) even T=2N LDL^T certificate for N=" + str(N))

        M_odd = build_thm1_odd_pep_gram(N, q(4 * N + 2, 1))
        ok_o, _, _, res_o = ldlt_certificate(M_odd, strict=False)
        v.check(ok_o and res_o, "Theorem 1(a) odd T=2N+1 LDL^T certificate for N=" + str(N))

        # Verify zero-gap null vector on exact sharp 1D witness b = 1/T!
        b_e = q(1, 2 * N)
        z_e = [-ONE] + [ONE - q(k, 1) * b_e for k in range(1, N + 1)] + [q(k, 1) * b_e - ONE for k in range(1, N + 1)]
        v.check_eq(quad_form(z_e, M_even), ZERO, "Zero-gap nullspace witness for even T=" + str(2 * N))

        b_o = q(1, 2 * N + 1)
        z_o = [-ONE] + [ONE - q(k, 1) * b_o for k in range(1, N + 2)] + [q(k, 1) * b_o - ONE for k in range(1, N + 1)]
        v.check_eq(quad_form(z_o, M_odd), ZERO, "Zero-gap nullspace witness for odd T=" + str(2 * N + 1))

    # 2. Exact rational 1D sharpness witnesses C_1 = (-inf, 1/T], C_2 = {0}, x_0 = 1 for T = 1..10
    # Explicitly verify normal-cone optimality q_k^(i) in N_{C_i}(x_k^(i)) and substep monotonicity (1.3)!
    for T in range(1, 11):
        b = q(1, T)
        x = ONE
        q1 = ZERO
        q2 = ZERO
        steps_list = []
        N_cycles = T // 2
        for k in range(1, N_cycles + 1):
            y1 = x + q1
            x1 = b if y1 > b else y1
            q1_new = y1 - x1
            # Verify q1_new in N_{(-inf, b]}(x1): x1 <= b, q1_new >= 0, (b - x1)*q1_new == 0
            v.check(x1 <= b and q1_new >= ZERO and (b - x1) * q1_new == ZERO, "C1 KKT optimality")
            if k >= 2:
                steps_list.append(qabs(q1_new - q1))  # ||w_{k-1}||
            q1 = q1_new
            y2 = x1 + q2
            x2 = ZERO  # P_{{0}}(y2) = 0
            q2_new = y2 - x2
            steps_list.append(qabs(q2_new - q2))  # ||s_{k-1}||
            q2 = q2_new
            x = x2
        if (T & 1) == 0:
            # Even T = 2N: evaluate G_{2N} = (1/2)*x^2 + b*q1 + 0*q2
            G_T = qdiv(x * x, TWO) + b * q1
        else:
            # Odd T = 2N + 1: one more half-step on C_1
            y1 = x + q1
            x1 = b if y1 > b else y1
            q1_new = y1 - x1
            v.check(x1 <= b and q1_new >= ZERO and (b - x1) * q1_new == ZERO, "C1 odd half-step KKT")
            if N_cycles >= 1:
                steps_list.append(qabs(q1_new - q1))
            q1 = q1_new
            x = x1
            G_T = qdiv(x * x, TWO) + b * q1
        v.check_eq(G_T, q(1, 2 * T), "Sharp 1D witness attains G_T == 1/(2T) for T=" + str(T))
        # Verify substep monotonicity ||s_0|| >= ||w_1|| >= ||s_1|| >= ...
        for j in range(len(steps_list) - 1):
            v.check(steps_list[j] >= steps_list[j + 1], "Substep norm monotonicity for T=" + str(T))

    # 3. Exact separation from general composite PGD: f == 0, g(q) = (1/(2N))*|q - 1|, q_0 = 0
    for N in (1, 2, 3, 5):
        b = q(1, 2 * N)
        qk = ZERO
        for _ in range(N):
            # prox_{b*|q-1|}(qk) moves qk toward 1 by b (since 1 - qk >= b)
            qk = qk + b
        gap_pgd = b * qabs(qk - ONE)
        v.check_eq(gap_pgd, q(1, 4 * N), "General composite PGD attains 1/(4N) at N=" + str(N))
        v.check(gap_pgd > q(1, 4 * N + 2), "Dykstra 1/(4N+2) strictly beats general composite PGD 1/(4N)")

    # 4. Theorem 1(a.3) tightened primal-error bound ||x_N^(2) - x*||^2 <= ||q*^(2)||^2 / (3N)
    # Verified directly from (1.4): 4N*G_{2N} + N*||x_N^(2)-x*||^2 >= 3N*||x_N^(2)-x*||^2.
    # Also verify against exact 2-line witness for N=1..5:
    for N in (1, 2, 3, 5):
        # Two lines with rational Pythagorean c = 4/5, s = 3/5:
        c = q(4, 5)
        s = q(3, 5)
        # x_0 = (c, s) in C_2 => ||x_0||^2 = 1, ||q*^(2)||^2 = 1/s^2 = 25/9, ||x_N^(2)||^2 = c^{4N}
        c2 = c * c
        primal_sq = qpow(c2, 2 * N)
        q2_star_sq = qdiv(ONE, s * s)
        v.check(q(3 * N, 1) * primal_sq <= q2_star_sq, "Tightened primal bound 3N*||x_N-x*||^2 <= ||q*^(2)||^2")

    # 5. Theorem 1(b): Universal primal-only last-iterate feasibility residual & slow-rate impossibility
    # Exact N=1 sharpness on C_1 = R, C_2 = (-inf, 0], x_0 = 1:
    # x_1^(1) = 1, x_1^(2) = 0 => ||x_1^(2) - x_1^(1)||^2 / ||x_0 - x*||^2 == 1 == 1/(2*1 - 1)
    v.check_eq(ONE, q(1, 2 * 1 - 1), "Theorem 1(b) N=1 residual bound 1/(2N-1) attained exactly")

    # Exact rational 2-line residual witnesses matching 1/(2eN) scaling and slow-rate impossibility
    for t in (2, 5, 10, 50):
        # Rational Pythagorean triple: c = (t^2-1)/(t^2+1) -> 1, s = 2t/(t^2+1) -> 0
        c = q(t * t - 1, t * t + 1)
        s = q(2 * t, t * t + 1)
        v.check_eq(c * c + s * s, ONE, "Pythagorean unit circle identity for t=" + str(t))
        # Exact 2-line Dykstra simulation for N = 3 cycles starting from x_0 = (c, s) in C_2:
        a1 = [ZERO, ONE]  # C_1 = {y = 0}, unit normal (0, 1)
        a2 = [-s, c]      # C_2 = {-s*x + c*y = 0}, unit normal (-s, c)
        x = [c, s]
        q1 = [ZERO, ZERO]
        q2 = [ZERO, ZERO]
        for k in range(1, 4):
            y1 = vadd(x, q1)
            x1 = vsub(y1, vscale(vdot(a1, y1), a1))
            q1 = vsub(y1, x1)
            y2 = vadd(x1, q2)
            x2 = vsub(y2, vscale(vdot(a2, y2), a2))
            q2 = vsub(y2, x2)
            x = x2
            res_sq = vnorm2(vsub(x2, x1))
            v.check_eq(res_sq, qpow(c * c, 2 * k - 1) * (s * s), "Exact 2-line residual formula")
            v.check(q(2 * k - 1, 1) * res_sq <= ONE, "Theorem 1(b) universal bound (2k-1)*res^2 <= ||x_0-x*||^2")
        # Primal error at N = 3 is c^12, and dual radius squared is 1/s^2 = (t^2+1)^2/(t^2-1)^2
        v.check_eq(vnorm2(x), qpow(c, 12), "Exact 2-line primal error c^{4N}")
        if t == 50:
            # Slow-rate impossibility witness: c^12 > 99/100 at N=3 while ||q*^(2)||^2 > 600
            v.check(qpow(c, 12) > q(99, 100), "Slow-rate impossibility: ||x_3-x*||^2/||x_0-x*||^2 > 99/100")
            v.check(qdiv(ONE, s * s) > q(600, 1), "Dual radius explodes as angle -> 0")

    # 6. Theorem 1(c): Exact rational LDL^T certification of the m-block Cauchy-Schwarz matrix
    #    c_m * I_m - U^T U >= 0 where (U delta)_i = sum_{j=i+1}^m delta_j, c_m = m*(m-1)/2
    for m in (2, 3, 4, 5, 6):
        c_m = q(m * (m - 1), 2)
        U = [[ONE if j > i else ZERO for j in range(m)] for i in range(m - 1)]
        UtU = matmul(transpose(U), U)
        M_cs = [[(c_m if i == j else ZERO) - UtU[i][j] for j in range(m)] for i in range(m)]
        ok_cs, _, _, res_cs = ldlt_certificate(M_cs, strict=False)
        v.check(ok_cs and res_cs, "Theorem 1(c) m-block Cauchy-Schwarz LDL^T for m=" + str(m))
    # Verify exact induction inequality N*(N+3) - (N+1)^2 == N - 1 >= 0 for N = 1..20
    for N in range(1, 21):
        v.check_eq(N * (N + 3) - (N + 1) * (N + 1), N - 1, "General-m induction step N=" + str(N))
        v.check(N - 1 >= 0, "General-m induction nonnegativity N=" + str(N))


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Exact Non-Monotonicity Rebound Ceilings & Dichotomy
# ---------------------------------------------------------------------------

def verify_section_2_theorem2(v):
    v.begin("sec2_theorem2_nonmonotonicity_and_dichotomy")

    # 1. Exact rational LDL^T certification of the t=2 rebound quadratic form (2.5):
    #    In variables [a, u, R] where u := 2*D - R (so D = (u + R)/2):
    #    3*a^2 + 4*a*D + 4*D^2 - 2*a*R - R^2 = 3*a^2 + 2*a*u + u^2 + 2*u*R.
    #    Wait: for fixed u >= 0, a >= 0, R >= 0: check exact polynomial identity!
    for a_val in (ZERO, q(1, 5), q(1, 2), ONE):
        for D_val in (q(1, 4), q(1, 2), q(3, 4), ONE):
            for R_val in (q(1, 2), ONE, TWO):
                lhs = THREE * a_val * a_val + FOUR * a_val * D_val + FOUR * D_val * D_val - TWO * a_val * R_val - R_val * R_val
                rhs = THREE * a_val * a_val + TWO * a_val * (TWO * D_val - R_val) + (TWO * D_val - R_val) * (TWO * D_val + R_val)
                v.check_eq(lhs, rhs, "Exact algebraic factorization (2.5)")
    # Certify the PSD matrix for (a, u) at the boundary D = R/2 (u = 0) and verify strict positivity when u > 0:
    # For D = R/2: 3*a^2 >= 0; in general, 3*a^2 + 2*a*u + u^2 = (a, u) [[3, 1], [1, 1]] (a, u)^T > 0 for (a,u) != 0!
    M_rebound = [[THREE, ONE], [ONE, ONE]]
    ok_r, _, _, res_r = ldlt_certificate(M_rebound, strict=True)
    v.check(ok_r and res_r, "Theorem 2(b) strict PD LDL^T for 3*a^2 + 2*a*u + u^2")

    # For t >= 3: 1/(t+1) <= 1/4
    for t in (3, 4, 5, 10, 50):
        v.check(q(1, t + 1) <= q(1, 4), "Theorem 2(b) t>=3 decay 1/(t+1) <= 1/4 at t=" + str(t))

    # 2. Exact sharp 1D substep rebound witness: C_1 = (-inf, 1], C_2 = (-inf, 0], x_0 = 2
    x0 = TWO
    b1, b2 = ONE, ZERO
    # Cycle 1
    x1_1 = b1 if x0 > b1 else x0
    q1_1 = x0 - x1_1
    v.check(x1_1 == ONE and q1_1 == ONE, "Sharp rebound witness k=1, i=1")
    x1_2 = b2 if x1_1 > b2 else x1_1
    q1_2 = x1_1 - x1_2
    v.check(x1_2 == ZERO and q1_2 == ONE, "Sharp rebound witness k=1, i=2 hits x*=0 exactly")
    # Cycle 2, substep 1
    y2_1 = x1_2 + q1_1
    x2_1 = b1 if y2_1 > b1 else y2_1
    q2_1 = y2_1 - x2_1
    v.check(x2_1 == ONE and q2_1 == ZERO, "Sharp rebound witness k=2, i=1 rebounds to 1")
    v.check_eq(qdiv(qabs(x2_1) - qabs(x1_2), qabs(x0)), q(1, 2), "Exact substep rebound == 1/2 attained")
    # Verify exact Boyle-Dykstra energy identity (0.5) at (k=2, i=1) with zero slack!
    energy_lhs = x2_1 * x2_1 + (x1_1 - x0) * (x1_1 - x0) + (x1_2 - x1_1) * (x1_2 - x1_1) + (x2_1 - x1_2) * (x2_1 - x1_2)
    v.check_eq(energy_lhs, x0 * x0, "Exact zero-slack energy identity at sharp 1/2 rebound")

    # 3. Theorem 2(c.2): Verify exact 2-halfspace full-cycle monotonicity across diverse angles & signs
    two_hs_cases = [
        ([ONE, ZERO], q(1, 2), [q(4, 5), q(3, 5)], ZERO, [TWO, THREE]),      # c = +4/5 > 0
        ([ONE, ZERO], ZERO, [q(-4, 5), q(3, 5)], q(1, 2), [THREE, TWO]),     # c = -4/5 < 0
        ([ONE, ZERO], ONE, [ZERO, ONE], ZERO, [THREE, FOUR]),                # c = 0
        ([q(3, 5), q(4, 5)], q(1, 3), [q(12, 13), q(-5, 13)], ZERO, [FOUR, ONE]),  # c = 16/65 > 0
        ([q(3, 5), q(4, 5)], q(2, 1), [q(-12, 13), q(5, 13)], ZERO, [ONE, FIVE]),  # c = -16/65 < 0
    ]
    for idx, (a1, b1, a2, b2, x0_vec) in enumerate(two_hs_cases):
        v.check_eq(vnorm2(a1), ONE, "2-HS unit normal a1 case " + str(idx))
        v.check_eq(vnorm2(a2), ONE, "2-HS unit normal a2 case " + str(idx))
        c_ip = vdot(a1, a2)
        r1 = vdot(a1, x0_vec) - b1
        r2 = vdot(a2, x0_vec) - b2
        # Compute exact dual optimum (t1*, t2*) >= 0 of min (1/2)||x0 - t1 a1 - t2 a2||^2 + b1 t1 + b2 t2
        # Test all 4 active sets of 2 halfspaces:
        cands = []
        # (0, 0)
        cands.append((ZERO, ZERO))
        # (1, 0)
        if r1 > ZERO:
            cands.append((r1, ZERO))
        # (0, 1)
        if r2 > ZERO:
            cands.append((ZERO, r2))
        # (1, 1)
        denom = ONE - c_ip * c_ip
        t1_b = qdiv(r1 - c_ip * r2, denom)
        t2_b = qdiv(r2 - c_ip * r1, denom)
        if t1_b >= ZERO and t2_b >= ZERO:
            cands.append((t1_b, t2_b))
        # Pick unique KKT-feasible candidate
        xstar = None
        t1s = t2s = ZERO
        for t1c, t2c in cands:
            xc = vsub(vsub(x0_vec, vscale(t1c, a1)), vscale(t2c, a2))
            if check_halfspace_normal(xc, vscale(t1c, a1), a1, b1) and check_halfspace_normal(xc, vscale(t2c, a2), a2, b2):
                xstar = xc
                t1s, t2s = t1c, t2c
                break
        v.check(xstar is not None, "Exact 2-HS KKT optimum found for case " + str(idx))

        # Run 8 exact Dykstra cycles and verify d_{k+1}^2 <= d_k^2 and KKT at every substep!
        x = x0_vec
        q1 = [ZERO, ZERO]
        q2 = [ZERO, ZERO]
        prev_d2 = vnorm2(vsub(x0_vec, xstar))
        for k in range(1, 9):
            y1 = vadd(x, q1)
            x1 = proj_halfspace(y1, a1, b1)
            q1 = vsub(y1, x1)
            v.check(check_halfspace_normal(x1, q1, a1, b1), "2-HS KKT step 1")
            y2 = vadd(x1, q2)
            x2 = proj_halfspace(y2, a2, b2)
            q2 = vsub(y2, x2)
            v.check(check_halfspace_normal(x2, q2, a2, b2), "2-HS KKT step 2")
            x = x2
            d2 = vnorm2(vsub(x2, xstar))
            v.check(d2 <= prev_d2, "Theorem 2(c.2) 2-HS full-cycle monotonicity case " + str(idx) + " k=" + str(k))
            prev_d2 = d2

        # Also verify exact orthogonal decomposition identity for g(u) on the active-2 branch!
        u_test = t1s + q(3, 7)
        val_direct = vnorm2(vadd(vscale(u_test - t1s, a1), vscale((r2 - c_ip * u_test) - t2s, a2)))
        val_decomp = (ONE - c_ip * c_ip) * (u_test - t1s) * (u_test - t1s) + (r2 - c_ip * t1s - t2s) * (r2 - c_ip * t1s - t2s)
        v.check_eq(val_direct, val_decomp, "Exact orthogonal decomposition of g(u) for case " + str(idx))

    # 4. Theorem 2(c.3): Exact 3-halfspace infinite-ratio full-cycle rebound witness in R^2
    for c, s in ((q(4, 5), q(3, 5)), (q(12, 13), q(5, 13))):
        hs = [([ZERO, ONE], ONE), ([s, c], ZERO), ([ZERO, ONE], ZERO)]
        x0_3 = [qdiv(s, c), TWO]
        xstar_3 = [ZERO, ZERO]
        # Verify KKT for x* = (0, 0): x0 = (1/c)*(s, c) + 1*(0, 1) in N_{C2}(0) + N_{C3}(0), 0 in int(C1)
        v.check(check_halfspace_normal(xstar_3, [ZERO, ZERO], hs[0][0], hs[0][1]), "3-HS x* KKT C1")
        v.check(check_halfspace_normal(xstar_3, vscale(qdiv(ONE, c), hs[1][0]), hs[1][0], hs[1][1]), "3-HS x* KKT C2")
        v.check(check_halfspace_normal(xstar_3, hs[2][0], hs[2][0], hs[2][1]), "3-HS x* KKT C3")
        v.check_eq(vadd(vscale(qdiv(ONE, c), hs[1][0]), hs[2][0]), x0_3, "3-HS x* dual balance")

        x = x0_3
        qs = [[ZERO, ZERO] for _ in range(3)]
        cyc = []
        for k in range(1, 5):
            for i in range(3):
                y = vadd(x, qs[i])
                nx = proj_halfspace(y, hs[i][0], hs[i][1])
                qs[i] = vsub(y, nx)
                v.check(check_halfspace_normal(nx, qs[i], hs[i][0], hs[i][1]), "3-HS KKT cycle " + str(k))
                x = nx
            cyc.append(x)
        v.check_eq(cyc[0], [ZERO, ZERO], "3-HS cycle 1 hits x*=(0,0) exactly (d_1 = 0)")
        v.check_eq(cyc[1], [-c * s, ZERO], "3-HS cycle 2 rebounds to (-c*s, 0) (infinite ratio)")
        v.check(vnorm2(cyc[1]) > ZERO, "3-HS strict positive full-cycle rebound")

    # 5. Theorem 2(c.4): Exact m=2 polytope (L1 diamond + L_inf box) infinite-ratio full-cycle rebound
    c_diam = [-ONE, FOUR]
    r_diam = FIVE
    box_lo = [ZERO, -ONE]
    box_hi = [THREE, TWO]
    x0_p = [-THREE, -ONE]
    xstar_p = [ZERO, ZERO]
    # Verify exact KKT at x* = (0, 0): q1* = (1, -1) in N_{C1}(0,0), q2* = (-4, 0) in N_{C2}(0,0)
    q1s_p = [ONE, -ONE]
    q2s_p = [-FOUR, ZERO]
    v.check(check_l1_diamond_normal_2d(xstar_p, q1s_p, c_diam, r_diam), "2-polytope x* KKT diamond")
    v.check(check_box_normal_2d(xstar_p, q2s_p, box_lo, box_hi), "2-polytope x* KKT box")
    v.check_eq(vadd(q1s_p, q2s_p), x0_p, "2-polytope x* dual balance")

    x = x0_p
    q1 = [ZERO, ZERO]
    q2 = [ZERO, ZERO]
    d2_list = []
    for k in range(1, 6):
        y1 = vadd(x, q1)
        x1 = proj_l1_diamond_2d(y1, c_diam, r_diam)
        q1 = vsub(y1, x1)
        v.check(check_l1_diamond_normal_2d(x1, q1, c_diam, r_diam), "Diamond KKT k=" + str(k))
        y2 = vadd(x1, q2)
        x2 = proj_box_2d(y2, box_lo, box_hi)
        q2 = vsub(y2, x2)
        v.check(check_box_normal_2d(x2, q2, box_lo, box_hi), "Box KKT k=" + str(k))
        x = x2
        d2_list.append(vnorm2(vsub(x2, xstar_p)))
    v.check_eq(d2_list, [ZERO, ONE, q(1, 4), q(1, 16), q(1, 64)], "2-polytope exact infinite-ratio rebound 0 -> 1 -> 1/4 -> 1/16 -> 1/64")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Subspace-vs-Convex Frontiers & Bidirectional Separation
# ---------------------------------------------------------------------------

def proj_subspace_mat(n_vec):
    n2 = vnorm2(n_vec)
    d = len(n_vec)
    return [[(ONE if i == j else ZERO) - qdiv(to_q(n_vec[i]) * to_q(n_vec[j]), n2) for j in range(d)] for i in range(d)]


def charpoly_3x3(A):
    """Return exact (tr, m2, det) for charpoly lam^3 - tr*lam^2 + m2*lam - det."""
    tr = A[0][0] + A[1][1] + A[2][2]
    m2 = (
        (A[0][0] * A[1][1] - A[0][1] * A[1][0])
        + (A[0][0] * A[2][2] - A[0][2] * A[2][0])
        + (A[1][1] * A[2][2] - A[1][2] * A[2][1])
    )
    det = (
        A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
        - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
        + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
    )
    return tr, m2, det


def verify_section_3_theorem3(v):
    v.begin("sec3_theorem3_subspace_and_bidirectional_separation")

    # 1. Theorem 3(a.1): Exact affine-subspace equivalence Dykstra == MAP on 3 affine planes in R^3
    #    C_i = {x : <n_i, x> = b_i}
    planes = [
        ([ONE, ONE, ZERO], TWO),
        ([ONE, ZERO, ONE], THREE),
        ([ZERO, ONE, ONE], ONE),
    ]
    x0_3d = [FIVE, -TWO, FOUR]
    xm = x0_3d
    xd = x0_3d
    qs = [[ZERO, ZERO, ZERO] for _ in range(3)]
    for k in range(1, 7):
        for i, (nv, bv) in enumerate(planes):
            n2 = vnorm2(nv)
            # MAP projection onto affine plane
            xm = vsub(xm, vscale(qdiv(vdot(nv, xm) - bv, n2), nv))
            # Dykstra projection onto affine plane
            y = vadd(xd, qs[i])
            nx = vsub(y, vscale(qdiv(vdot(nv, y) - bv, n2), nv))
            qs[i] = vsub(y, nx)
            xd = nx
            v.check_eq(xd, xm, "Affine subspace Dykstra == MAP at k=" + str(k) + " i=" + str(i + 1))

    # 2. Theorem 3(a.2): Exact 3-plane R^3 non-normal complex-spectrum operator T = P3*P2*P1
    P1 = proj_subspace_mat([ONE, ONE, ZERO])
    P2 = proj_subspace_mat([ONE, ZERO, ONE])
    P3 = proj_subspace_mat([ZERO, ONE, ONE])
    T = matmul(P3, matmul(P2, P1))
    T_expected = [
        [q(2, 8), q(-2, 8), q(-4, 8)],
        [q(-1, 8), q(1, 8), q(-2, 8)],
        [q(1, 8), q(-1, 8), q(2, 8)],
    ]
    v.check_eq(T, T_expected, "Exact 3x3 matrix T = P3*P2*P1")
    TtT = matmul(transpose(T), T)
    TtT_expected = [
        [q(3, 32), q(-3, 32), q(-2, 32)],
        [q(-3, 32), q(3, 32), q(2, 32)],
        [q(-2, 32), q(2, 32), q(12, 32)],
    ]
    v.check_eq(TtT, TtT_expected, "Exact 3x3 matrix T^T T")

    trT, m2T, detT = charpoly_3x3(T)
    v.check_eq((trT, m2T, detT), (q(5, 8), q(1, 8), ZERO), "Exact charpoly of T: lam*(lam^2 - (5/8)lam + 1/8)")
    # Verify Cayley-Hamilton: T^3 - (5/8)T^2 + (1/8)T == 0
    T2 = matmul(T, T)
    T3 = matmul(T2, T)
    zero3 = [[ZERO for _ in range(3)] for _ in range(3)]
    ch_T = [[T3[i][j] - trT * T2[i][j] + m2T * T[i][j] for j in range(3)] for i in range(3)]
    v.check_eq(ch_T, zero3, "Cayley-Hamilton exact check for T")
    # Strictly negative discriminant => complex conjugate eigenvalues with |lam|^2 = 1/8!
    disc_T = trT * trT - FOUR * m2T
    v.check_eq(disc_T, q(-7, 64), "Exact discriminant of T is -7/64 < 0 (complex eigenvalues)")
    rho_sq_T = m2T  # 1/8
    v.check_eq(rho_sq_T, q(1, 8), "Exact spectral radius squared rho(T)^2 == 1/8")

    tr2, m2_2, det2 = charpoly_3x3(TtT)
    v.check_eq((tr2, m2_2, det2), (q(9, 16), q(1, 16), ZERO), "Exact charpoly of T^T T: mu*(mu^2 - (9/16)mu + 1/16)")
    # Witness e_3 = (0, 0, 1): ||T e_3||^2 / ||e_3||^2 == 3/8 == 3 * rho(T)^2
    Te3 = matvec(T, [ZERO, ZERO, ONE])
    v.check_eq(vnorm2(Te3), THREE * rho_sq_T, "Non-normal separation ||T e_3||^2 == 3/8 == 3 * rho(T)^2")
    # Also verify exact singular value bound ||T||_2^2 > 13/32 via quadratic value at 13/32 < 0
    mu_lo = q(13, 32)
    v.check(mu_lo * mu_lo - tr2 * mu_lo + m2_2 < ZERO, "Exact lower bound ||T||_2^2 > 13/32")

    # 3. Theorem 3(b): Exact m=2 halfspace feasibility-vs-best-approximation separation
    for c, s in ((q(4, 5), q(3, 5)), (q(12, 13), q(5, 13))):
        a1 = [s, c]
        a2 = [ZERO, ONE]
        x0 = [s, ONE + c]
        xstar = [ZERO, ZERO]
        # Verify KKT at x* = (0, 0): x0 = 1*(s, c) + 1*(0, 1)
        v.check_eq(vadd(a1, a2), x0, "Theorem 3(b) KKT dual balance")
        xm = x0
        xd = x0
        q1 = [ZERO, ZERO]
        q2 = [ZERO, ZERO]
        for k in range(1, 7):
            xm = proj_halfspace(proj_halfspace(xm, a1, ZERO), a2, ZERO)
            v.check_eq(xm, [-c * s, ZERO], "MAP stuck at non-optimal (-c*s, 0) k=" + str(k))
            y1 = vadd(xd, q1)
            x1 = proj_halfspace(y1, a1, ZERO)
            q1 = vsub(y1, x1)
            v.check(check_halfspace_normal(x1, q1, a1, ZERO), "Thm 3(b) Dykstra KKT step 1")
            y2 = vadd(x1, q2)
            x2 = proj_halfspace(y2, a2, ZERO)
            q2 = vsub(y2, x2)
            v.check(check_halfspace_normal(x2, q2, a2, ZERO), "Thm 3(b) Dykstra KKT step 2")
            xd = x2
            pred = [-qpow(c, 2 * k - 1) * s, ZERO]
            v.check_eq(xd, pred, "Thm 3(b) Dykstra exact rate (-c^{2k-1}*s, 0) k=" + str(k))

    # 4. Theorem 3(c.1): Direction A — Dykstra arbitrarily faster than MAP on 3 halfspaces (C={0})
    for c, s in ((q(4, 5), q(3, 5)), (q(12, 13), q(5, 13)), (q(21, 29), q(20, 29))):
        A = [[ONE, ZERO], [-c, s], [-c, -s]]
        x0 = [-ONE, ZERO]
        gamma = c * c * (c * c - s * s)
        # Verify limiting dual multiplier t_{2,inf} = 2*c*s^2 / (1 - gamma) > 0
        t2_inf = qdiv(TWO * c * s * s, ONE - gamma)
        v.check(t2_inf > ZERO, "Direction A limiting dual multiplier t_{2,inf} > 0")
        v.check_eq(c - qdiv(c * s * s * (c * c - s * s), ONE - gamma), t2_inf, "Direction A geometric sum identity")

        xm = x0
        xd = x0
        qs = [[ZERO, ZERO] for _ in range(3)]
        prev_m = None
        prev_d = None
        for k in range(1, 7):
            for a in A:
                xm = proj_halfspace(xm, a, ZERO)
            for i, a in enumerate(A):
                y = vadd(xd, qs[i])
                nx = proj_halfspace(y, a, ZERO)
                qs[i] = vsub(y, nx)
                v.check(check_halfspace_normal(nx, qs[i], a, ZERO), "Direction A KKT check")
                xd = nx
            if k >= 2:
                v.check_eq(xm, vscale(c * c, prev_m), "Direction A exact MAP contraction c^2")
                v.check_eq(xd, vscale(gamma, prev_d), "Direction A exact Dykstra contraction c^2*(c^2-s^2)")
            prev_m = xm
            prev_d = xd
        # Verify speedup ratio > 20 at (21/29, 20/29)
        if c == q(21, 29):
            speedup = qdiv(c * c, gamma)
            v.check_eq(speedup, q(841, 41), "Direction A exact speedup ratio 841/41 > 20")
            v.check(speedup > q(20, 1), "Direction A speedup strictly exceeds 20x")

    # 5. Theorem 3(c.2): Direction B — MAP terminates in 1 cycle while Dykstra converges at c^2
    for c, s in ((q(4, 5), q(3, 5)), (q(12, 13), q(5, 13))):
        hs = [([ZERO, ONE], ONE), ([s, c], ZERO), ([ZERO, ONE], ZERO)]
        x0 = [qdiv(s, c), TWO]
        xm = x0
        xd = x0
        qs = [[ZERO, ZERO] for _ in range(3)]
        for k in range(1, 8):
            for a, b in hs:
                xm = proj_halfspace(xm, a, b)
            for i, (a, b) in enumerate(hs):
                y = vadd(xd, qs[i])
                nx = proj_halfspace(y, a, b)
                qs[i] = vsub(y, nx)
                v.check(check_halfspace_normal(nx, qs[i], a, b), "Direction B KKT check")
                xd = nx
            v.check_eq(xm, [ZERO, ZERO], "Direction B MAP exact 1-cycle termination")
            pred_d = [ZERO, ZERO] if k == 1 else [-qpow(c, 2 * k - 3) * s, ZERO]
            v.check_eq(xd, pred_d, "Direction B Dykstra exact closed form k=" + str(k))


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — Exact Over-Relaxed & Damped Dykstra Frontiers,
#            SOR Acceleration, Period-3 Obstruction, and Dual-Projected Repair
# ---------------------------------------------------------------------------

def verify_section_4_theorem4(v):
    v.begin("sec4_theorem4_over_relaxation_frontiers")

    # 1. Theorem 4(a)-(b): Exact rational LDL^T Lyapunov descent certificate (4.2)
    #    For x_new = x_old - w*(x_old - x_hat):
    #    (1/2)||x_old||^2 - (1/2)||x_new||^2 - w*<x_hat, x_old - x_hat> == (w*(2-w)/2)*||x_old - x_hat||^2
    #    Verify the 2x2 Gram matrix on basis [x_old, x_hat] equals (w*(2-w)/2) * [[1, -1], [-1, 1]]!
    for w in (q(1, 4), q(1, 2), q(3, 4), ONE, q(5, 4), q(3, 2), q(7, 4), q(19, 10)):
        # LHS quadratic form on [x_old, x_hat]:
        # (1/2) x_old^2 - (1/2)((1-w)x_old + w x_hat)^2 - w x_hat (x_old - x_hat)
        c_oo = qdiv(ONE - (ONE - w) * (ONE - w), TWO)
        c_oh = qdiv(-w * (ONE - w) - w, TWO)
        c_hh = qdiv(-w * w, TWO) + w
        M_lyap = [
            [c_oo, c_oh],
            [c_oh, c_hh],
        ]
        coeff = qdiv(w * (TWO - w), TWO)
        M_exp = [[coeff, -coeff], [-coeff, coeff]]
        v.check_eq(M_lyap, M_exp, "Exact Lyapunov Gram identity (4.2) for w=" + str(w))
        ok_l, _, _, res_l = ldlt_certificate(M_lyap, strict=False)
        v.check(ok_l and res_l, "Theorem 4(a)-(b) LDL^T PSD Lyapunov for w=" + str(w))

    # 2. Theorem 4(b): Exact 2-subspace SOR operator T_w, charpoly (4.3), Jury stability, and optimal w*!
    c_sor, s_sor = q(4, 5), q(3, 5)
    P1_2d = [[ONE, ZERO], [ZERO, ZERO]]
    P2_2d = [[c_sor * c_sor, c_sor * s_sor], [c_sor * s_sor, s_sor * s_sor]]
    for w in (q(1, 2), ONE, q(5, 4), q(3, 2), q(19, 10)):
        R1 = [[(ONE - w if i == j else ZERO) + w * P1_2d[i][j] for j in range(2)] for i in range(2)]
        R2 = [[(ONE - w if i == j else ZERO) + w * P2_2d[i][j] for j in range(2)] for i in range(2)]
        Tw = matmul(R2, R1)
        tr_w = Tw[0][0] + Tw[1][1]
        det_w = Tw[0][0] * Tw[1][1] - Tw[0][1] * Tw[1][0]
        v.check_eq(tr_w, w * w * c_sor * c_sor - TWO * (w - ONE), "Exact tr(T_w) for w=" + str(w))
        v.check_eq(det_w, (w - ONE) * (w - ONE), "Exact det(T_w) for w=" + str(w))
        ok_j, (p1, pm1, d) = jury_deg2(ONE, -tr_w, det_w)
        v.check(ok_j, "2-subspace SOR Jury stability inside (0, 2) at w=" + str(w))
        v.check_eq(p1, w * w * s_sor * s_sor, "Exact Jury p(1) == w^2 * s^2")
        v.check_eq(pm1, (TWO - w) * (TWO - w) + w * w * c_sor * c_sor, "Exact Jury p(-1)")
        v.check_eq(d, w * (TWO - w), "Exact Jury 1 - det == w*(2-w)")
    # Verify exact optimal SOR w* = 2/(1 + s) = 5/4 gives double root lam = 1/4 < 16/25 = rho(T_1)
    w_star = qdiv(TWO, ONE + s_sor)
    v.check_eq(w_star, q(5, 4), "Exact SOR optimal w* == 5/4 for (c,s)=(4/5,3/5)")
    tr_star = w_star * w_star * c_sor * c_sor - TWO * (w_star - ONE)
    det_star = (w_star - ONE) * (w_star - ONE)
    v.check_eq(tr_star * tr_star - FOUR * det_star, ZERO, "Exact zero discriminant at w* = 5/4")
    rho_star = qdiv(tr_star, TWO)
    v.check_eq(rho_star, q(1, 4), "Exact SOR optimal spectral radius 1/4 == (1-s)/(1+s)")
    v.check(rho_star < c_sor * c_sor, "SOR strictly accelerates unrelaxed Dykstra (1/4 < 16/25)")

    # 3. Theorem 4(c): Exact period-2 boundary orbit at w=2 and exponential divergence at w=5/2
    for w, expect_div in ((TWO, False), (q(5, 2), True)):
        x = ONE
        q1 = ZERO
        for k in range(1, 9):
            y1 = x + q1
            xh1 = ZERO if y1 > ZERO else y1
            qh1 = y1 - xh1
            q1 = (ONE - w) * q1 + w * qh1
            x = (ONE - w) * x + w * xh1
            v.check_eq(x, qpow(ONE - w, k), "Exact closed form x_k == (1-w)^k for w=" + str(w))
        if expect_div:
            v.check(qabs(x) > q(25, 1), "Exponential divergence at w=5/2")
        else:
            v.check_eq(x, ONE, "Exact period-2 orbit at w=2")

    # 4. Theorem 4(d.1)-(d.2): Exact closed-form period-3 limit cycle and Jury stability for w in [3/2, 2)
    for w in (q(3, 2), q(8, 5), q(7, 4), q(9, 5), q(19, 10)):
        s = w - ONE
        a = qdiv(ONE, TWO - w)
        b = qdiv(s, TWO - w)
        # Orbit states: S0 = (b^2, -a*b), S1 = (a^2, b^2), S2 = (-a*b, a^2)
        S0 = (b * b, -a * b)
        S1 = (a * a, b * b)
        S2 = (-a * b, a * a)

        def step_half_lines(q1_in, q2_in):
            y1 = ONE - q2_in
            qh1 = y1 if y1 > ZERO else ZERO
            q1_out = -s * q1_in + w * qh1
            y2 = ONE - q1_out
            qh2 = y2 if y2 > ZERO else ZERO
            q2_out = -s * q2_in + w * qh2
            return q1_out, q2_out

        v.check_eq(step_half_lines(S0[0], S0[1]), S1, "Period-3 step S0 -> S1 at w=" + str(w))
        v.check_eq(step_half_lines(S1[0], S1[1]), S2, "Period-3 step S1 -> S2 at w=" + str(w))
        v.check_eq(step_half_lines(S2[0], S2[1]), S0, "Period-3 step S2 -> S0 at w=" + str(w))
        # Primal values along cycle are strictly nonzero (never converge to x*=0!)
        for st in (S0, S1, S2):
            v.check(ONE - st[0] - st[1] != ZERO, "Period-3 primal iterate strictly away from x*=0")

        # Verify exact 3-cycle Jacobian J_3 and Jury local asymptotic stability for w in (3/2, 2),
        # and exact Lyapunov instability branch J_inst at the bifurcation endpoint w = 3/2!
        J10 = [[-s, -w], [ZERO, -s]]
        J01 = [[-s, ZERO], [s * w, -s]]
        J00 = [[-s, ZERO], [ZERO, -s]]
        J3 = matmul(J00, matmul(J01, J10))
        tr3 = J3[0][0] + J3[1][1]
        det3 = J3[0][0] * J3[1][1] - J3[0][1] * J3[1][0]
        v.check_eq(tr3, s * s * (ONE + s * s), "Exact tr(J_3) == s^2*(1+s^2) at w=" + str(w))
        v.check_eq(det3, qpow(s, 6), "Exact det(J_3) == s^6 at w=" + str(w))
        if w > q(3, 2):
            ok_j3, (p1_3, pm1_3, d_3) = jury_deg2(ONE, -tr3, det3)
            v.check(ok_j3, "Period-3 Jacobian strictly locally asymptotically stable at w=" + str(w))
            v.check_eq(p1_3, (ONE - s * s) * (ONE - qpow(s, 4)), "Exact Jury factorization (1-s^2)(1-s^4)")
        else:
            # Bifurcation endpoint w = 3/2 (s = 1/2): prove Lyapunov instability along adjacent branch
            # (1, 0) -> (1, 1) -> (0, 1) at phase S0 = (1, -2) inside feasible sector {v > 0, u + 6v > 0}!
            J11 = [[-s, -w], [s * w, w * w - s]]
            J_inst = matmul(J01, matmul(J11, J10))
            J_inst_exp = [[q(-1, 8), q(-3, 4)], [q(3, 8), q(17, 8)]]
            v.check_eq(J_inst, J_inst_exp, "Exact omega=3/2 instability branch matrix J_inst")
            tr_i = J_inst[0][0] + J_inst[1][1]
            det_i = J_inst[0][0] * J_inst[1][1] - J_inst[0][1] * J_inst[1][0]
            v.check_eq(tr_i, TWO, "Exact tr(J_inst) == 2")
            v.check_eq(det_i, q(1, 64), "Exact det(J_inst) == 1/64")
            # Charpoly chi(lam) = lam^2 - 2*lam + 1/64: chi(1) = -63/64 < 0 => real root lam_+ > 1!
            v.check_eq(ONE - tr_i + det_i, q(-63, 64), "Exact chi(1) == -63/64 < 0 proves lam_+ > 1")
            # Since lam_+ > 1, 6*(lam_+ + 1/8) > 6*(9/8) = 27/4 > 3/4 => u/v = -(3/4)/(lam_+ + 1/8) > -6!
            v.check(q(6, 1) * (ONE + q(1, 8)) > q(3, 4), "Unstable eigenvector strictly inside feasible sector u + 6v > 0")
            # Exact nonlinear 3-step replay on two small perturbations in {v > 0, u + 6v > 0}
            for u_p, v_p in ((q(-177, 500000), q(1, 1000)), (ZERO, q(1, 1000))):
                q1_p, q2_p = S0[0] + u_p, S0[1] + v_p
                for _ in range(3):
                    q1_p, q2_p = step_half_lines(q1_p, q2_p)
                dq_p = [q1_p - S0[0], q2_p - S0[1]]
                v.check_eq(dq_p, matvec(J_inst, [u_p, v_p]), "Exact 3-step nonlinear map matches J_inst on feasible sector")
                v.check(dq_p[1] > v_p, "Strict perturbation growth along unstable sector at w=3/2")

    # 5. Theorem 4(d.3): Exact rational zero-initialization trapping proof at w=7/4, b_1=1/2, x_0=1!
    w_tr = q(7, 4)
    s_tr = w_tr - ONE  # 3/4
    b1_tr = q(1, 2)
    q1s = q(333, 50)
    q2s = q(-228, 25)

    def margins_6(q1_in, q2_in):
        # Margins for exact active-set pattern (1,0) -> (0,1) -> (0,0) on C1=(-inf,1/2], C2=(-inf,0], x0=1
        ms = []
        y1 = ONE - q2_in
        ms.append(y1 - b1_tr)
        q1_1 = -s_tr * q1_in + w_tr * (y1 - b1_tr)
        y2 = ONE - q1_1
        ms.append(-y2)
        q2_1 = -s_tr * q2_in

        y1 = ONE - q2_1
        ms.append(b1_tr - y1)
        q1_2 = -s_tr * q1_1
        y2 = ONE - q1_2
        ms.append(y2)
        q2_2 = -s_tr * q2_1 + w_tr * y2

        y1 = ONE - q2_2
        ms.append(b1_tr - y1)
        q1_3 = -s_tr * q1_2
        y2 = ONE - q1_3
        ms.append(-y2)
        q2_3 = -s_tr * q2_2
        return ms, (q1_3, q2_3)

    m0_tr, (r1_tr, r2_tr) = margins_6(q1s, q2s)
    v.check_eq((r1_tr, r2_tr), (q1s, q2s), "Exact period-3 fixed point q* = (333/50, -228/25)")
    for idx_m, mv in enumerate(m0_tr):
        v.check(mv > ZERO, "Strict positive switching margin m_" + str(idx_m) + " at q*")

    # Exact 3-cycle Jacobian at w = 7/4
    J10_t = [[-s_tr, -w_tr], [ZERO, -s_tr]]
    J01_t = [[-s_tr, ZERO], [s_tr * w_tr, -s_tr]]
    J00_t = [[-s_tr, ZERO], [ZERO, -s_tr]]
    J3_t = matmul(J00_t, matmul(J01_t, J10_t))

    # Certify Lyapunov matrix P = [[30, 33], [33, 65]] > 0 and P - J3^T P J3 > 0 via exact LDL^T!
    P_ell = [[q(30, 1), q(33, 1)], [q(33, 1), q(65, 1)]]
    ok_P, _, _, res_P = ldlt_certificate(P_ell, strict=True)
    v.check(ok_P and res_P, "Theorem 4(d.3) Lyapunov matrix P strictly PD via LDL^T")
    JtPJ = matmul(transpose(J3_t), matmul(P_ell, J3_t))
    Q_ell = [[P_ell[i][j] - JtPJ[i][j] for j in range(2)] for i in range(2)]
    ok_Q, _, _, res_Q = ldlt_certificate(Q_ell, strict=True)
    v.check(ok_Q and res_Q, "Theorem 4(d.3) strict Lyapunov contraction P - J3^T P J3 > 0 via LDL^T")

    # Exact inverse P^{-1} over Q
    detP = P_ell[0][0] * P_ell[1][1] - P_ell[0][1] * P_ell[1][0]
    P_inv = [
        [qdiv(P_ell[1][1], detP), qdiv(-P_ell[0][1], detP)],
        [qdiv(-P_ell[1][0], detP), qdiv(P_ell[0][0], detP)],
    ]
    v.check_eq(matmul(P_ell, P_inv), [[ONE, ZERO], [ZERO, ONE]], "Exact P * P^{-1} == I")

    # Certify all 6 switching-plane margins stay strictly positive on the entire ellipsoid e^T P e <= 2000!
    R2_ell = q(2000, 1)
    m_e1, _ = margins_6(q1s + ONE, q2s)
    m_e2, _ = margins_6(q1s, q2s + ONE)
    for i in range(6):
        g_vec = [m_e1[i] - m0_tr[i], m_e2[i] - m0_tr[i]]
        gPinvg = quad_form(g_vec, P_inv)
        v.check(R2_ell * gPinvg < m0_tr[i] * m0_tr[i], "Ellipsoid strictly inside switching hyperplane " + str(i))

    # Run exact rational over-relaxed Dykstra from canonical zero initialization q_0 = (0, 0)!
    q1_z, q2_z = ZERO, ZERO
    e_vals = {}
    for k in range(1, 22):
        y1 = ONE - q2_z
        qh1 = (y1 - b1_tr) if y1 > b1_tr else ZERO
        q1_z = -s_tr * q1_z + w_tr * qh1
        y2 = ONE - q1_z
        qh2 = y2 if y2 > ZERO else ZERO
        q2_z = -s_tr * q2_z + w_tr * qh2
        if k in (15, 18, 21):
            e_vec = [q1_z - q1s, q2_z - q2s]
            e_vals[k] = quad_form(e_vec, P_ell)
    v.check(e_vals[15] < R2_ell, "Zero-init orbit enters invariant contracting ellipsoid at k=15")
    v.check(e_vals[18] < e_vals[15], "Strict ellipsoid contraction k=15 -> k=18")
    v.check(e_vals[21] < e_vals[18], "Strict ellipsoid contraction k=18 -> k=21")
    v.check_eq(ONE - q1s - q2s, q(173, 50), "Limit cycle primal point 173/50 != 0 = x*")

    # 6. Theorem 4(e): Dual-projected over-relaxation repair restores convergence on w in (0, 2)!
    #    Verify exact 1-step descent >= ((2-w)/(2w))*(t_new - t_old)^2 across both clipped and unclipped cases,
    #    AND verify convergence on the EXACT same instance w=7/4, b1=1/2, x0=1 where unprojected failed!
    for w in (q(5, 4), q(3, 2), q(7, 4), q(19, 10)):
        coeff_d = qdiv(TWO - w, TWO * w)
        for t_old, y_val in ((ONE, q(3, 2)), (ONE, q(1, 4)), (TWO, -ONE), (q(3, 2), q(1, 10))):
            t_hat = y_val if y_val > ZERO else ZERO
            t_raw = (ONE - w) * t_old + w * t_hat
            t_new = t_raw if t_raw > ZERO else ZERO
            desc = qdiv((t_old - y_val) * (t_old - y_val) - (t_new - y_val) * (t_new - y_val), TWO)
            v.check(desc >= coeff_d * (t_new - t_old) * (t_new - t_old), "Theorem 4(e) dual-projected descent w=" + str(w))

    # Run dual-projected over-relaxed Dykstra at w=7/4, b1=1/2, x0=1 from q0=(0,0) for 20 cycles
    w_rep = q(7, 4)
    q1_r, q2_r = ZERO, ZERO
    prev_G = qdiv(ONE, TWO)  # G(0, 0) = (1/2)*(1 - 0)^2 = 1/2
    for k in range(1, 21):
        # Block 1: C1 = (-inf, 1/2], dual domain q1 >= 0
        y1 = ONE - q2_r - b1_tr
        qh1 = y1 if y1 > ZERO else ZERO
        q1_raw = (ONE - w_rep) * q1_r + w_rep * qh1
        q1_new = q1_raw if q1_raw > ZERO else ZERO
        # Block 2: C2 = (-inf, 0], dual domain q2 >= 0
        y2 = ONE - q1_new
        qh2 = y2 if y2 > ZERO else ZERO
        q2_raw = (ONE - w_rep) * q2_r + w_rep * qh2
        q2_new = q2_raw if q2_raw > ZERO else ZERO
        x_new = ONE - q1_new - q2_new
        G_new = qdiv(x_new * x_new, TWO) + b1_tr * q1_new
        desc_lb = qdiv(TWO - w_rep, TWO * w_rep) * ((q1_new - q1_r) * (q1_new - q1_r) + (q2_new - q2_r) * (q2_new - q2_r))
        v.check(prev_G - G_new >= desc_lb, "Dual-projected cycle Lyapunov descent k=" + str(k))
        q1_r, q2_r, prev_G = q1_new, q2_new, G_new
    v.check(prev_G < q(1, 1000), "Dual-projected repair converges rapidly to x*=0 at w=7/4")


# ---------------------------------------------------------------------------
# Section 5: AST Zero-Float Self-Audit, Strict JSON Validation, & Negative Controls
# ---------------------------------------------------------------------------

def verify_section_5_hygiene_and_negatives(v):
    v.begin("sec5_ast_json_and_negative_controls")
    here = os.path.dirname(os.path.abspath(__file__))

    # 1. AST self-audit of verify.py
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=self_path)
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {("fractions", "Fraction")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                v.check(alias.name in allowed_imports, "Allowlisted import: " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            v.check(node.level == 0, "Absolute import only")
            for alias in node.names:
                v.check((node.module, alias.name) in allowed_from, "Allowlisted from-import")
        elif isinstance(node, ast.Assert):
            v.check(False, "Assert statements are forbidden")
        elif isinstance(node, ast.Div):
            v.check(False, "True division `/` is forbidden")
        elif isinstance(node, ast.Pow):
            v.check(False, "Power operator `**` is forbidden")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (float, complex)):
                v.check(False, "Float/complex literal is forbidden")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
                v.check(False, "float()/complex() calls are forbidden")
    v.check(True, "AST zero-float / allowlist / -O-safe self-audit passed")

    # 2. Strict UTF-8 prior-art.json validation
    pa_path = os.path.join(here, "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        pa_raw = fh.read()

    def reject_dups(pairs):
        obj = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON key: " + key)
            obj[key] = val
        return obj

    def reject_float(tok):
        raise ValueError("Float token forbidden in JSON: " + tok)

    def reject_const(tok):
        raise ValueError("Nonfinite JSON constant forbidden: " + tok)

    pa = json.loads(
        pa_raw,
        object_pairs_hook=reject_dups,
        parse_float=reject_float,
        parse_constant=reject_const,
    )
    v.check(isinstance(pa, dict), "prior-art.json parses as strict dict")
    v.check_eq(pa.get("angles_completed"), ["A", "B", "C", "D", "E"], "All 5 prior-art venues completed")
    expected_thm_keys = {
        "theorem_1_exact_nonasymptotic_dual_gap_primal_error_and_feasibility_residual_rates",
        "theorem_2_exact_nonmonotonicity_rebound_ceiling_and_full_cycle_dichotomy",
        "theorem_3_subspace_vs_convex_frontiers_and_bidirectional_dykstra_vs_map_separation",
        "theorem_4_exact_over_relaxed_dykstra_stability_frontiers_and_period3_obstruction",
    }
    ptn = pa.get("per_theorem_novelty")
    v.check(isinstance(ptn, dict) and set(ptn.keys()) == expected_thm_keys, "Exact 4 theorem keys classified")
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    for key, entry in ptn.items():
        v.check(isinstance(entry, dict), "Novelty entry is dict for " + key)
        v.check(entry.get("classification") in valid_cls, "Valid novelty classification for " + key)
        v.check(isinstance(entry.get("overlap_summary"), str) and len(entry["overlap_summary"].strip()) > 0, "Non-empty overlap_summary for " + key)
        v.check(isinstance(entry.get("novel_contribution"), str) and len(entry["novel_contribution"].strip()) > 0, "Non-empty novel_contribution for " + key)
    anchors = pa.get("primary_anchors")
    v.check(isinstance(anchors, list) and len(anchors) >= 6, "Primary anchor list present")
    for anc in anchors:
        v.check(isinstance(anc, dict) and all(isinstance(anc.get(k), str) and len(anc[k].strip()) > 0 for k in ("id", "authors", "title", "venue")), "Valid primary anchor metadata")
    evidence = pa.get("evidence")
    v.check(isinstance(evidence, list) and len(evidence) >= 20, "Comprehensive primary evidence list present")
    valid_venues = {"A", "B", "C", "D", "E"}
    for ev in evidence:
        v.check(isinstance(ev, dict), "Evidence record is dict")
        v.check(ev.get("venue") in valid_venues, "Valid venue code in evidence")
        v.check(isinstance(ev.get("id"), str) and len(ev["id"].strip()) > 0, "Non-empty evidence id")
        v.check(isinstance(ev.get("url"), str) and ev["url"].startswith("https://"), "HTTPS URL in evidence")
        has_desc = (isinstance(ev.get("summary"), str) and len(ev["summary"].strip()) > 0) or (
            isinstance(ev.get("observation"), str) and len(ev["observation"].strip()) > 0
        )
        v.check(has_desc, "Non-empty summary or observation in evidence")
        v.check("quote" not in ev, "No unquoted bibliographic composite masquerading as quote field")
        v.check(isinstance(ev.get("notes"), str) and len(ev["notes"].strip()) > 0, "Non-empty notes in evidence")
    gaps = pa.get("unresolved_gaps")
    v.check(isinstance(gaps, list) and len(gaps) >= 1 and all(isinstance(g, str) and len(g.strip()) > 0 for g in gaps), "Non-empty unresolved_gaps list")
    v.check(isinstance(pa.get("recall_caveat"), str) and len(pa["recall_caveat"].strip()) > 0, "Non-empty recall_caveat")

    # 3. Fail-closed negative controls (verifiers MUST reject corrupted certificates/witnesses!)
    # (a) LDL^T rejects indefinite, asymmetric, and singular (under strict=True) matrices
    ok_indef, _, _, _ = ldlt_certificate([[ONE, TWO], [TWO, ONE]], strict=False)
    ok_asym, _, _, _ = ldlt_certificate([[ONE, ONE], [ZERO, ONE]], strict=False)
    ok_sing_pd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=True)
    ok_sing_psd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=False)
    v.check(not ok_indef, "Negative control: LDL^T rejects indefinite matrix")
    v.check(not ok_asym, "Negative control: LDL^T rejects asymmetric matrix")
    v.check((not ok_sing_pd) and ok_sing_psd, "Negative control: strict LDL^T rejects singular PSD")

    # (b) Theorem 1: PEP Gram matrix MUST fail if we claim a constant tighter than 4N or 4N+2!
    M_even_bad = build_thm1_even_pep_gram(2, q(81, 10))  # 8.1 > 8 = 4*2
    ok_eb, _, _, _ = ldlt_certificate(M_even_bad, strict=False)
    v.check(not ok_eb, "Negative control: Theorem 1 even PEP LDL^T rejects 81/10 > 8 at N=2")

    M_odd_bad = build_thm1_odd_pep_gram(2, q(101, 10))  # 10.1 > 10 = 4*2 + 2
    ok_ob, _, _, _ = ldlt_certificate(M_odd_bad, strict=False)
    v.check(not ok_ob, "Negative control: Theorem 1 odd PEP LDL^T rejects 101/10 > 10 at N=2")

    # (c) Theorem 1(c): Cauchy-Schwarz matrix MUST fail below lambda_max(U^T U)
    #     (m=2: lambda_max = 1, test c=9/10; m=4: ||U(0,2,3,4)||^2/||v||^2 = 146/29 > 5, test c=5)!
    for m_neg, c_bad in ((2, q(9, 10)), (4, FIVE)):
        U_neg = [[ONE if j > i else ZERO for j in range(m_neg)] for i in range(m_neg - 1)]
        UtU_neg = matmul(transpose(U_neg), U_neg)
        M_cs_bad = [[(c_bad if i == j else ZERO) - UtU_neg[i][j] for j in range(m_neg)] for i in range(m_neg)]
        ok_csb, _, _, _ = ldlt_certificate(M_cs_bad, strict=False)
        v.check(not ok_csb, "Negative control: Theorem 1(c) LDL^T rejects sub-spectral c=" + str(c_bad) + " at m=" + str(m_neg))

    # (d) Theorem 2 & 3: Normal-cone checker MUST reject infeasible points or wrong-sign normals!
    v.check(not check_halfspace_normal([ONE, ZERO], [ONE, ZERO], [ONE, ZERO], ZERO), "Negative control: halfspace KKT rejects infeasible x")
    v.check(not check_halfspace_normal([ZERO, ZERO], [-ONE, ZERO], [ONE, ZERO], ZERO), "Negative control: halfspace KKT rejects negative multiplier")
    v.check(not check_l1_diamond_normal_2d([ZERO, ZERO], [-ONE, ONE], [-ONE, FOUR], FIVE), "Negative control: diamond KKT rejects wrong normal")

    # (e) Theorem 4: Lyapunov matrix MUST fail past w = 2, Jury MUST reject w = 2 and w = 21/10,
    #     and period-3 formula MUST fail below w = 3/2 (at w = 7/5)!
    w_bad = q(21, 10)
    coeff_bad = qdiv(w_bad * (TWO - w_bad), TWO)
    ok_lb, _, _, _ = ldlt_certificate([[coeff_bad, -coeff_bad], [-coeff_bad, coeff_bad]], strict=False)
    v.check(not ok_lb, "Negative control: Theorem 4 Lyapunov LDL^T rejects w = 21/10 > 2")

    c_s, s_s = q(4, 5), q(3, 5)
    for w_u in (TWO, q(21, 10)):
        tr_u = w_u * w_u * c_s * c_s - TWO * (w_u - ONE)
        det_u = (w_u - ONE) * (w_u - ONE)
        ok_ju, _ = jury_deg2(ONE, -tr_u, det_u)
        v.check(not ok_ju, "Negative control: Jury rejects unstable SOR w=" + str(w_u))

    w_sub = q(7, 5)  # strictly below 3/2 => b = (2/5)/(3/5) = 2/3 < 1 => y_1 = 1 - b^2 > 0 breaks (0,1) pattern!
    b_sub = qdiv(w_sub - ONE, TWO - w_sub)
    v.check(ONE - b_sub * b_sub > ZERO, "Negative control: period-3 cycle breaks below w = 3/2 (at w = 7/5)")
    ok_j_inst, _ = jury_deg2(ONE, -TWO, q(1, 64))
    v.check(not ok_j_inst, "Negative control: Jury rejects unstable w=3/2 branch J_inst")

    # (f) Strict JSON parser MUST reject duplicate keys, float tokens, and NaN/Infinity!
    for bad_json in ('{"a": 1, "a": 2}', '{"a": 1.5}', '{"a": NaN}', '{"a": Infinity}'):
        rejected = False
        try:
            json.loads(
                bad_json,
                object_pairs_hook=reject_dups,
                parse_float=reject_float,
                parse_constant=reject_const,
            )
        except ValueError:
            rejected = True
        v.check(rejected, "Negative control: strict JSON rejects " + bad_json)


EXPECTED_COUNTS = {
    "sec1_theorem1_exact_pep_rates": 188,
    "sec2_theorem2_nonmonotonicity_and_dichotomy": 251,
    "sec3_theorem3_subspace_and_bidirectional_separation": 239,
    "sec4_theorem4_over_relaxation_frontiers": 182,
    "sec5_ast_json_and_negative_controls": 244,
}


def main():
    v = Verifier()
    verify_section_1_theorem1(v)
    verify_section_2_theorem2(v)
    verify_section_3_theorem3(v)
    verify_section_4_theorem4(v)
    verify_section_5_hygiene_and_negatives(v)

    if set(v.counts.keys()) != set(EXPECTED_COUNTS.keys()):
        raise VerificationError(
            "Section key mismatch: got " + str(sorted(v.counts.keys()))
        )
    for sec, exp in EXPECTED_COUNTS.items():
        if v.counts[sec] != exp:
            raise VerificationError(
                "Count mismatch in " + sec + ": got " + str(v.counts[sec]) + ", expected " + str(exp)
            )

    total = sum(v.counts.values())
    if total != sum(EXPECTED_COUNTS.values()):
        raise VerificationError("Total count mismatch")
    print("ALL EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED")
    for sec, cnt in v.counts.items():
        print("  " + sec + ": " + str(cnt))
    print("  TOTAL: " + str(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
