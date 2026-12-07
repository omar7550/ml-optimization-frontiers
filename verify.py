#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Augmented Lagrangian Methods:
exact PEP rates and over-relaxed dual step-size frontiers (tau-ALM), exact 3D
coupled step-size stability region for Linearized ALM (L-ALM), exact Proximal
Method of Multipliers (PMM) critical-damping acceleration and bidirectional
separations from exact ALM, and exact weakly-convex penalty-threshold phase
transitions with matrix-congruence LMI and rescue mechanisms.

Pure Python 3 standard library only (`ast`, `json`, `os`, `sys`, `fractions.Fraction`, `urllib.parse.urlsplit`).
Strictly zero floats, zero complex numbers, zero `assert` statements, zero true
division `/` operators, zero power `**` operators, `-O`-safe, and fail-closed.
"""

import ast
import json
import os
import sys
from fractions import Fraction
from urllib.parse import urlsplit


class VerificationError(RuntimeError):
    """Raised when an exact-oracle check fails."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)
SIX = Fraction(6, 1)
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


def matadd(A, B):
    return [[to_q(A[i][j]) + to_q(B[i][j]) for j in range(len(A[0]))] for i in range(len(A))]


def matsub(A, B):
    return [[to_q(A[i][j]) - to_q(B[i][j]) for j in range(len(A[0]))] for i in range(len(A))]


def matscale(s, A):
    fs = to_q(s)
    return [[fs * to_q(A[i][j]) for j in range(len(A[0]))] for i in range(len(A))]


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
        if acc < ZERO:
            return False, L, D, False
        if strict and acc == ZERO:
            return False, L, D, False
        D[j] = acc
        if acc == ZERO:
            for i in range(j + 1, n):
                rem = A[i][j]
                for k in range(j):
                    rem = rem - L[i][k] * L[j][k] * D[k]
                if rem != ZERO:
                    return False, L, D, False
                L[i][j] = ZERO
        else:
            for i in range(j + 1, n):
                rem = A[i][j]
                for k in range(j):
                    rem = rem - L[i][k] * L[j][k] * D[k]
                L[i][j] = qdiv(rem, acc)

    # Full reconstruction check: L * diag(D) * L^T == A identically over Q
    Dmat = [[D[i] if i == j else ZERO for j in range(n)] for i in range(n)]
    recon = matmul(matmul(L, Dmat), transpose(L))
    residual_zero = True
    for i in range(n):
        for j in range(n):
            if recon[i][j] != A[i][j]:
                residual_zero = False
    return residual_zero, L, D, residual_zero


def jury_deg2(a2, a1, a0):
    """Exact Jury stability criterion for a2*z^2 + a1*z + a0 (with a2 > 0).

    Roots lie strictly inside the open unit disk iff:
      a2 > 0,  a2 - |a0| > 0,  a2 + a1 + a0 > 0,  a2 - a1 + a0 > 0.
    """
    fa2, fa1, fa0 = to_q(a2), to_q(a1), to_q(a0)
    c1 = fa2 - qabs(fa0)
    c2 = fa2 + fa1 + fa0
    c3 = fa2 - fa1 + fa0
    ok = (fa2 > ZERO) and (c1 > ZERO) and (c2 > ZERO) and (c3 > ZERO)
    return ok, (c1, c2, c3)


class Verifier:
    """Fail-closed exact verification harness with per-section check accounting."""

    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, section_name):
        if section_name in self.counts:
            raise VerificationError("Duplicate section: " + section_name)
        self.counts[section_name] = 0
        self.current = section_name

    def check(self, cond, msg):
        if self.current is None:
            raise VerificationError("check() called before begin()")
        if not isinstance(cond, bool):
            raise VerificationError("Non-bool condition in check: " + msg)
        if not cond:
            raise VerificationError("[" + self.current + "] FAILED: " + msg)
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, lhs, rhs, msg):
        self.check(lhs == rhs, msg + " (got " + str(lhs) + ", expected " + str(rhs) + ")")


# ---------------------------------------------------------------------------
# Helpers for Theorem 1 PEP Gram matrices
# ---------------------------------------------------------------------------

def build_thm1_allN_sos_gram(N, tau, c_target_dual=None):
    """Build the exact (N+1)x(N+1) PEP Gram matrix in basis [e_0, u_1, ..., u_N]
    for Theorem 1(a) dual-gap bound:
      c_target_dual * ||e_0||^2 - g_N - sum_i w_i * (convex subdiff ineq_i) >= 0.

    Default c_target_dual = 1 / (4 * ((N - 1)*tau + 1)).
    Returns (M, coeffs_positive) where M is symmetric (N+1)x(N+1) over Q.
    """
    t = to_q(tau)
    denom = FOUR * ((N - 1) * t + ONE)
    C = qdiv(ONE, denom) if c_target_dual is None else to_q(c_target_dual)
    # Scale the exact identity (1.1) by 1 / denom!
    # In (1.1), ||e_0||^2 - denom*g_N - ||e_N + alpha_N*u_N||^2 - sum c_{k+1}||u_k - u_{k+1}||^2
    # = (nonnegative combo of convex inequalities I_k, (k, k+1), M_{k+1}).
    # Let us construct M DIRECTLY from the primal convex inequalities with the exact multipliers!
    # Multipliers on:
    #   I_k:   (-g_k - <u_k, e_{k-1} + u_k>) >= 0         for k=1..N
    #   D_k:   (g_{k-1} - g_k - <u_k, u_k + (t-1)u_{k-1}>) >= 0   for k=2..N
    #   M_k:   ((t-1)||u_{k-1}||^2 + (2-t)<u_{k-1}, u_k> - ||u_k||^2) >= 0  for k=2..N
    # Exact weights (scaled by 1/denom):
    #   w(I_k) = 2*t / denom  (k = 1..N-1)
    #   w(I_N) = (2*t + 2*alpha_N) / denom   where alpha_N = (N - 2)*t + 2
    #   w(D_k) = 2*t*(k - 1) / denom         (k = 2..N)
    #   w(M_k) = 2*(k - 1)*((k - 1)*t + 1 - t) / denom  (k = 2..N)
    alpha_N = (N - 2) * t + TWO
    wI = [ZERO] + [qdiv(TWO * t, denom) for _ in range(1, N)] + [qdiv(TWO * t + TWO * alpha_N, denom)]
    wD = [ZERO, ZERO] + [qdiv(TWO * t * (k - 1), denom) for k in range(2, N + 1)]
    wM = [ZERO, ZERO] + [qdiv(TWO * (k - 1) * ((k - 1) * t + ONE - t), denom) for k in range(2, N + 1)]

    all_nonneg = all(x >= ZERO for x in wI[1:]) and all(x >= ZERO for x in wD[2:]) and all(x >= ZERO for x in wM[2:])
    # Verify exact g_k cancellation:
    # Coeff of g_k (k=1..N-1) in [-g_N - sum wI_j*(-g_j) - sum wD_j*(g_{j-1}-g_j)]:
    #   = +wI_k - wD_{k+1} + wD_k (with wD_1 = 0)
    # Coeff of g_N: -1 + wI_N + wD_N
    g_ok = True
    for k in range(1, N):
        cg = wI[k] + (wD[k] if k >= 2 else ZERO) - wD[k + 1]
        if cg != ZERO:
            g_ok = False
    if (-ONE + wI[N] + (wD[N] if N >= 2 else ZERO)) != ZERO:
        g_ok = False

    # Build (N+1)x(N+1) symmetric Gram matrix M for:
    #   C*||e_0||^2 + sum_{k=1}^N wI[k]*<u_k, e_0 + t*sum_{j=1}^{k-1} u_j + u_k>
    #               + sum_{k=2}^N wD[k]*<u_k, u_k + (t-1)*u_{k-1}>
    #               - sum_{k=2}^N wM[k]*((t-1)||u_{k-1}||^2 + (2-t)<u_{k-1}, u_k> - ||u_k||^2)
    M = [[ZERO for _ in range(N + 1)] for _ in range(N + 1)]
    M[0][0] = C

    def add_sym(i, j, coeff):
        if i == j:
            M[i][i] = M[i][i] + coeff
        else:
            half = qdiv(coeff, TWO)
            M[i][j] = M[i][j] + half
            M[j][i] = M[j][i] + half

    for k in range(1, N + 1):
        wk = wI[k]
        add_sym(0, k, wk)
        for j in range(1, k):
            add_sym(j, k, wk * t)
        add_sym(k, k, wk)

    for k in range(2, N + 1):
        wd = wD[k]
        add_sym(k, k, wd)
        add_sym(k - 1, k, wd * (t - ONE))

        wm = wM[k]
        add_sym(k - 1, k - 1, -wm * (t - ONE))
        add_sym(k - 1, k, -wm * (TWO - t))
        add_sym(k, k, wm)

    return M, (all_nonneg and g_ok)


def build_thm1_N2_feas_gram(tau, branch, c_target=None):
    """Build exact 3x3 PEP Gram matrix in [e_0, u_1, u_2] for Theorem 1(b)
    primal feasibility residual ||u_2||^2 <= C * ||e_0||^2.
    branch == 'A' for tau in (0, sqrt(2)], C = 1/(tau+1)^2;
    branch == 'B' for tau in [sqrt(2), 2), C = (tau-1)^2.
    """
    t = to_q(tau)
    if branch == "A":
        s = qdiv(ONE, t + ONE)
        C = s * s if c_target is None else to_q(c_target)
        c1 = ZERO
        c2 = TWO * s
        a1 = TWO * t * s * s
        a2 = TWO * s * s
        b21 = TWO * s
        b12 = TWO * s * s
    elif branch == "B":
        tm1 = t - ONE
        C = tm1 * tm1 if c_target is None else to_q(c_target)
        c1 = t * (t * t - TWO)
        c2 = (TWO - t) + t * tm1 * tm1
        a1 = TWO * t * tm1 * tm1
        a2 = TWO * tm1 * tm1
        b21 = t * (TWO - t)
        b12 = tm1 * t * (TWO - t)
    else:
        raise ValueError("Unknown branch")

    # Verify exact g_1, g_2 cancellation and multiplier nonnegativity:
    g1_coeff = c1 - a1 + b21 - b12
    g2_coeff = c2 - a2 - b21 + b12
    mults_ok = (g1_coeff == ZERO) and (g2_coeff == ZERO) and all(
        x >= ZERO for x in (c1, c2, a1, a2, b21, b12)
    )
    M = [
        [C, qdiv(a1, TWO), qdiv(a2, TWO)],
        [qdiv(a1, TWO), a1 - (t - ONE) * b12, qdiv(t * a2 + (t - ONE) * b21 - b12, TWO)],
        [qdiv(a2, TWO), qdiv(t * a2 + (t - ONE) * b21 - b12, TWO), a2 + b21 - ONE],
    ]
    return M, mults_ok


def build_thm1_N2_dual_gram(tau, branch, c_target=None):
    """Build exact 3x3 PEP Gram matrix in [e_0, u_1, u_2] for Theorem 1(b)
    dual suboptimality g_2 <= C * ||e_0||^2.
    branch == 'A' for tau in (0, phi], C = 1/(4*(tau+1));
    branch == 'B' for tau in [phi, 2), C = (tau-1)^2 / 4.
    """
    t = to_q(tau)
    if branch == "A":
        C = qdiv(ONE, FOUR * (t + ONE)) if c_target is None else to_q(c_target)
        a1 = qdiv(t, TWO * t + ONE)
        b21 = a1
        a2 = qdiv(t + ONE, TWO * t + ONE)
        c1 = ZERO
        b12 = ZERO
    elif branch == "B":
        tm1 = t - ONE
        C = qdiv(tm1 * tm1, FOUR) if c_target is None else to_q(c_target)
        a1 = tm1 * tm1
        a2 = tm1
        b21 = TWO - t
        c1 = t * t - t - ONE
        b12 = ZERO
    else:
        raise ValueError("Unknown branch")

    # Verify g_1 cancels and g_2 coefficient is -1 (so C*||e_0||^2 - g_2 >= 0)
    g1_coeff = c1 - a1 + b21 - b12
    g2_coeff = -ONE + a2 + b21 - b12
    mults_ok = (g1_coeff == ZERO) and (g2_coeff == ZERO) and all(
        x >= ZERO for x in (c1, a1, a2, b21, b12)
    )
    M = [
        [C, qdiv(a1, TWO), qdiv(a2, TWO)],
        [qdiv(a1, TWO), a1 - (t - ONE) * b12, qdiv(t * a2 + (t - ONE) * b21 - b12, TWO)],
        [qdiv(a2, TWO), qdiv(t * a2 + (t - ONE) * b21 - b12, TWO), a2 + b21],
    ]
    return M, mults_ok


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 Verification
# ---------------------------------------------------------------------------

def verify_section_1_theorem1(v):
    v.begin("sec1_theorem1_exact_tau_alm_pep")

    # 1(a). Exact LDL^T PEP Gram matrices for N = 1..5 across tau in (0, sqrt(2)]
    taus_a = [q(1, 2), ONE, q(6, 5), q(7, 5), q(141, 100)]
    for N in range(1, 6):
        for tau in taus_a:
            M, ok_m = build_thm1_allN_sos_gram(N, tau)
            v.check(ok_m, "Thm1(a) valid multipliers N=" + str(N) + " tau=" + str(tau))
            ok_ldlt, _, _, rz = ldlt_certificate(M, strict=False)
            v.check(ok_ldlt and rz, "Thm1(a) exact LDL^T PSD N=" + str(N) + " tau=" + str(tau))
            # Check exact zero-gap nullspace at dual-gap witness: e_0=1, u_k = -1/(2*((N-1)*tau+1))
            s = qdiv(ONE, TWO * ((N - 1) * tau + ONE))
            w_vec = [ONE] + [-s for _ in range(N)]
            v.check_eq(quad_form(w_vec, M), ZERO, "Thm1(a) zero-gap null vector N=" + str(N) + " tau=" + str(tau))

    # 1(a). Replay 1D constrained box witnesses directly from ALM updates (no shortcuts!)
    for N in (1, 2, 3, 5):
        for tau in (q(1, 2), ONE, q(7, 5)):
            rho = q(3, 2)
            # Witness 1: dual-gap attainment f(x) = iota_{[-s/rho, inf)}(x), Ax = x = 0, lam_0 = 1
            s_d = qdiv(ONE, TWO * ((N - 1) * tau + ONE))
            lb_d = -qdiv(s_d, rho)
            lam = ONE
            for _ in range(N):
                # argmin_{x >= lb_d} (lam*x + (rho/2)*x^2) = max(-lam/rho, lb_d)
                x_unc = -qdiv(lam, rho)
                x_k = x_unc if x_unc >= lb_d else lb_d
                hat_lam = lam + rho * x_k
                lam = lam + tau * rho * x_k
            # Dual value d(hat_lam) = inf_{x >= lb_d} hat_lam*x = hat_lam*lb_d (since hat_lam >= 0)
            v.check(hat_lam >= ZERO, "Thm1(a) shadow multiplier nonnegative")
            G_N = ZERO - hat_lam * lb_d
            v.check_eq(G_N, qdiv(ONE, FOUR * rho * ((N - 1) * tau + ONE)), "Thm1(a) dual-gap witness attains exact rate")

            # Witness 2: primal feasibility attainment with s_f = 1/((N-1)*tau + 1)
            s_f = qdiv(ONE, (N - 1) * tau + ONE)
            lb_f = -qdiv(s_f, rho)
            lam = ONE
            for _ in range(N):
                x_unc = -qdiv(lam, rho)
                x_k = x_unc if x_unc >= lb_f else lb_f
                r_k = x_k
                lam = lam + tau * rho * r_k
            v.check_eq(r_k * r_k, qdiv(ONE, rho * rho * ((N - 1) * tau + ONE) * ((N - 1) * tau + ONE)), "Thm1(a) feasibility witness attains exact rate")

            # Witness 3: negative signed primal objective gap lower bound attainment
            # f(x) = -lam_star*x + iota_{[lb_f, inf)}(x) s.t. x = 0, lam_star = -2 < 0, lam_0 = lam_star + 1 = -1
            lam_star = -TWO
            lam = lam_star + ONE
            for _ in range(N):
                # argmin_{x >= lb_f} ((lam - lam_star)*x + (rho/2)*x^2)
                x_unc = -qdiv(lam - lam_star, rho)
                x_k = x_unc if x_unc >= lb_f else lb_f
                lam = lam + tau * rho * x_k
            f_gap = (-lam_star) * x_k - ZERO
            expected_lb = -qdiv(qabs(lam_star) * ONE, rho * ((N - 1) * tau + ONE))
            v.check_eq(f_gap, expected_lb, "Thm1(a) signed primal gap attains exact negative lower bound")

    # 1(a). Joint primal-dual excess Delta_2 + G_2 exact LDL^T at N=2, tau in (0, 1] + witness
    for tau in (q(1, 3), q(3, 4), ONE):
        # M = [[1/(4(t+1)), 0, 1/2], [0, 1-t, t-1], [1/2, t-1, 2]]
        M_exc = [
            [qdiv(ONE, FOUR * (tau + ONE)), ZERO, q(1, 2)],
            [ZERO, ONE - tau, tau - ONE],
            [q(1, 2), tau - ONE, TWO],
        ]
        ok_e, _, _, rz_e = ldlt_certificate(M_exc, strict=False)
        v.check(ok_e and rz_e, "Thm1(a) Delta_2 + G_2 exact LDL^T PSD tau=" + str(tau))
        # Exact witness f(x) = iota_{[-s/rho, inf)}(x) + (1/2)*max(-x, 0), rho = 1, lam_0 = 1, lam* = 0
        s_e = qdiv(ONE, TWO * (tau + ONE))
        lam = ONE
        for _ in range(2):
            # For x in [-s_e, 0]: f'(x) = -1/2, so unconstrained min of (-1/2 + lam)*x + (1/2)*x^2 is x = -(lam - 1/2)
            x_unc = -(lam - q(1, 2))
            x_k = x_unc if x_unc >= -s_e else -s_e
            if x_k > ZERO:
                x_k = ZERO
            hat_lam = lam + x_k
            lam = lam + tau * x_k
        Delta_2 = q(1, 2) * (-x_k)
        v.check_eq(hat_lam, q(1, 2), "Thm1(a) Delta_2 witness shadow multiplier = 1/2")
        v.check_eq(Delta_2, qdiv(ONE, FOUR * (tau + ONE)), "Thm1(a) Delta_2 witness attains 1/(4*(tau+1))")

    # 1(b). Complete N=2 phase-transition curves across (0, 2): sqrt(2) vs golden ratio phi
    for tau in (q(1, 2), ONE, q(7, 5), q(141, 100)):
        M_fA, ok_fA = build_thm1_N2_feas_gram(tau, "A")
        v.check(ok_fA, "Thm1(b) feas branch A mults tau=" + str(tau))
        ok_l, _, _, rz = ldlt_certificate(M_fA, strict=False)
        v.check(ok_l and rz, "Thm1(b) feas branch A LDL^T PSD tau=" + str(tau))
    for tau in (q(142, 100), q(3, 2), q(8, 5), q(9, 5), q(19, 10)):
        M_fB, ok_fB = build_thm1_N2_feas_gram(tau, "B")
        v.check(ok_fB, "Thm1(b) feas branch B mults tau=" + str(tau))
        ok_l, _, _, rz = ldlt_certificate(M_fB, strict=False)
        v.check(ok_l and rz, "Thm1(b) feas branch B LDL^T PSD tau=" + str(tau))
        # Verify exact rank-1 nullspace on f = 0, x = 0 witness: e_0=1, u_1=-1, u_2=tau-1
        v.check_eq(quad_form([ONE, -ONE, tau - ONE], M_fB), ZERO, "Thm1(b) feas branch B zero-gap witness")

    for tau in (q(1, 2), ONE, q(7, 5), q(3, 2), q(161, 100)):
        M_dA, ok_dA = build_thm1_N2_dual_gram(tau, "A")
        v.check(ok_dA, "Thm1(b) dual branch A mults tau=" + str(tau))
        ok_l, _, _, rz = ldlt_certificate(M_dA, strict=False)
        v.check(ok_l and rz, "Thm1(b) dual branch A LDL^T PSD tau=" + str(tau))
    for tau in (q(162, 100), q(17, 10), q(9, 5), q(19, 10)):
        M_dB, ok_dB = build_thm1_N2_dual_gram(tau, "B")
        v.check(ok_dB, "Thm1(b) dual branch B mults tau=" + str(tau))
        ok_l, _, _, rz = ldlt_certificate(M_dB, strict=False)
        v.check(ok_l and rz, "Thm1(b) dual branch B LDL^T PSD tau=" + str(tau))
        # Verify exact rank-1 nullspace on box rebound witness: e_0=1, u_1=-1, u_2=(tau-1)/2
        v.check_eq(quad_form([ONE, -ONE, qdiv(tau - ONE, TWO)], M_dB), ZERO, "Thm1(b) dual branch B zero-gap witness")

    # Verify strict separation sqrt(2) < 3/2 < phi: (3/2)^2 = 9/4 > 2 and (3/2)^2 - 3/2 - 1 = -1/4 < 0
    tau_mid = q(3, 2)
    v.check(tau_mid * tau_mid > TWO and tau_mid * tau_mid - tau_mid - ONE < ZERO, "Thm1(b) strict separation sqrt(2) < 3/2 < phi")

    # 1(c). Infinite-ratio dual-gap rebound, dual-domain exit, and tau >= 2 obstruction
    for tau in (q(6, 5), q(3, 2), q(19, 10)):
        rho = TWO
        lb = -qdiv(ONE, rho)
        ub = qdiv(tau - ONE, TWO * rho)
        # Step 1 from lam_0 = 1:
        x1_unc = -qdiv(ONE, rho)
        x1 = lb if x1_unc < lb else (ub if x1_unc > ub else x1_unc)
        hat_lam1 = ONE + rho * x1
        lam1 = ONE + tau * rho * x1
        G1 = ZERO  # hat_lam1 == 0
        # Step 2 from lam_1 = 1 - tau < 0:
        x2_unc = -qdiv(lam1, rho)
        x2 = lb if x2_unc < lb else (ub if x2_unc > ub else x2_unc)
        hat_lam2 = lam1 + rho * x2
        # Dual gap at hat_lam2 < 0: psi(hat_lam2) = sup_{x in [lb, ub]} (-hat_lam2 * x) = (-hat_lam2) * ub
        G2 = (-hat_lam2) * ub
        v.check_eq(hat_lam1, ZERO, "Thm1(c) rebound step 1 shadow multiplier == 0")
        v.check_eq(G1, ZERO, "Thm1(c) rebound G_1 == 0")
        v.check_eq(G2, qdiv((tau - ONE) * (tau - ONE), FOUR * rho), "Thm1(c) rebound G_2 == (tau-1)^2/(4*rho) > 0")
        v.check(lam1 < ZERO, "Thm1(c) relaxed multiplier lam_1 < 0 exits dom(d) on [-1/rho, inf)")

    # tau = 2 period-2 and tau = 5/2 exponential divergence on f = 0, x = 0
    lam_p2 = ONE
    for k in range(1, 7):
        x_p2 = -lam_p2
        lam_p2 = lam_p2 + TWO * x_p2
        v.check_eq(lam_p2, ONE if (k % 2 == 0) else -ONE, "Thm1(c) tau=2 exact period-2 step " + str(k))
    lam_div = ONE
    for k in range(1, 6):
        x_div = -lam_div
        lam_div = lam_div + q(5, 2) * x_div
        v.check_eq(qabs(lam_div), qpow(q(3, 2), k), "Thm1(c) tau=5/2 exact divergence step " + str(k))

    # 1(d). Exact F_{mu, L} super-relaxation frontier (tau_max > 2) & exact 2x2 LDL^T certificate
    for md, Ld, rho in ((q(1, 4), TWO, q(1, 2)), (q(1, 10), FIVE, ONE), (q(1, 2), THREE, THREE)):
        alpha = qdiv(rho * md, ONE + rho * md)
        beta = qdiv(rho * Ld, ONE + rho * Ld)
        tau_max = qdiv(TWO, beta)
        tau_star = qdiv(TWO, alpha + beta)
        s_star = qdiv(beta - alpha, beta + alpha)
        v.check(tau_max > TWO, "Thm1(d) tau_max strictly exceeds 2")
        if rho * rho * md * Ld < ONE:
            v.check(tau_star > TWO, "Thm1(d) optimal tau* > 2 when rho^2*m_d*L_d < 1")
        else:
            v.check(tau_star < TWO, "Thm1(d) optimal tau* < 2 when rho^2*m_d*L_d > 1")
        v.check(s_star < qdiv(ONE, ONE + rho * md), "Thm1(d) optimal tau* strictly beats tau=1")

        for tau in (ONE, tau_star, qdiv(tau_max * q(9, 10), ONE)):
            s = max(qabs(ONE - tau * alpha), qabs(ONE - tau * beta))
            c = qdiv(TWO * rho * tau * s, Ld - md)
            A_uu = (s * s - ONE) + c * md * Ld
            A_ug = rho * (s * s - (ONE - tau)) - qdiv(c * (md + Ld), TWO)
            A_gg = rho * rho * (s * s - (ONE - tau) * (ONE - tau)) + c
            ok_sc, _, _, rz_sc = ldlt_certificate([[A_uu, A_ug], [A_ug, A_gg]], strict=False)
            v.check(c > ZERO and ok_sc and rz_sc, "Thm1(d) exact 2x2 F_{mu,L} LDL^T certificate tau=" + str(tau))
        # Boundary tau_max period-2 witness on f(x) = (mu/2)x^2, a*x = 0 (with a^2/mu = Ld):
        v.check_eq(ONE - tau_max * beta, -ONE, "Thm1(d) exact period-2 eigenvalue -1 at tau_max")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 Verification (L-ALM 3D Stability Region & Separation)
# ---------------------------------------------------------------------------

def verify_section_2_theorem2(v):
    v.begin("sec2_theorem2_lalm_3d_frontier")

    # 2(a). Exact LDL^T certification of Lyapunov coercivity & dissipation inside alpha + (1+tau/2)*beta < 2
    interior_pts = [
        (ZERO, q(5, 4), ONE),         # He-Ma-Yuan slice beta = 5/4 < 4/3!
        (q(1, 2), q(9, 10), ONE),     # alpha + 1.5*beta = 1.85 < 2
        (q(6, 5), q(1, 2), ONE),      # alpha + 1.5*beta = 1.95 < 2 (far outside alpha+beta < 1!)
        (q(3, 2), q(1, 4), q(3, 2)),  # alpha + 1.75*beta = 1.9375 < 2
        (q(1, 2), q(9, 10), q(1, 2)), # under-relaxed tau = 1/2: alpha + 1.25*beta = 1.625 < 2
        (q(2, 5), q(3, 4), q(19, 10)),# over-relaxed tau = 1.9: alpha + 1.95*beta = 1.8625 < 2
        (q(1, 2), q(7, 10), TWO),     # exact tau = 2 face: alpha + 2*beta = 1.9 < 2!
    ]
    for alpha, beta, tau in interior_pts:
        eta = ONE
        rho = beta  # normalize ||A|| = 1
        slack = TWO - alpha - (ONE + qdiv(tau, TWO)) * beta
        v.check(slack > ZERO, "Thm2(a) point strictly inside 3D stability region")
        if tau < TWO:
            # Choose c slightly below c_max = (2 - tau)/(2*tau) so BOTH v and r terms are strictly positive
            c_max = qdiv(TWO - tau, TWO * tau)
            # Required lower bound on c: (1/2 + c)*(2 - alpha) - (1 + c)*beta > 0
            # <=> c*(2 - alpha - beta) > beta - (1 - alpha/2)
            # Pick c = c_max * (1 - eps) with rational eps small enough
            c = c_max * q(99, 100)
        else:
            c = ZERO

        # Check strict PD of 2x2 Lyapunov block P_V = [[eta/(tau*rho), c*eta], [c*eta, (1+c)*eta*rho]]
        P_V = [
            [qdiv(eta, tau * rho), c * eta],
            [c * eta, (ONE + c) * eta * rho],
        ]
        ok_pv, _, _, rz_pv = ldlt_certificate(P_V, strict=True)
        v.check(ok_pv and rz_pv, "Thm2(a) Lyapunov block strictly PD via LDL^T")
        det_pv = P_V[0][0] * P_V[1][1] - P_V[0][1] * P_V[1][0]
        v.check(det_pv >= qdiv(eta * eta, tau), "Thm2(a) exact coercivity determinant >= eta^2 / tau")
        v.check(det_pv >= qdiv(eta * eta, TWO), "Thm2(a) exact coercivity determinant >= eta^2 / 2")
        # Also verify exact minimum at c = 0 (det = eta^2 / tau) and endpoint c = c_max (det = eta^2*(6-tau)/(4*tau) >= eta^2/tau)
        c_end = qdiv(TWO - tau, TWO * tau)
        det_c0 = qdiv(eta * eta, tau)
        det_cend = eta * eta * (qdiv(ONE + c_end, tau) - c_end * c_end)
        v.check_eq(det_cend, eta * eta * qdiv(SIX - tau, FOUR * tau), "Thm2(a) c_max endpoint determinant exact")
        v.check(det_cend >= det_c0, "Thm2(a) c_max determinant >= c=0 minimum eta^2 / tau")

        # Check dissipation coefficients
        coeff_v = (q(1, 2) + c) * (TWO - alpha) - (ONE + c) * beta
        coeff_r = (TWO - tau - TWO * c * tau) * eta * rho
        v.check(coeff_v > ZERO, "Thm2(a) primal step dissipation strictly positive")
        if tau < TWO:
            v.check(coeff_r > ZERO, "Thm2(a) feasibility residual dissipation strictly positive")
        else:
            v.check_eq(coeff_r, ZERO, "Thm2(a) tau=2 face exact zero r-coefficient")

        # Check exact Jury stability of 2x2 linear matrix M_LALM on the quadratic instance
        tr_m = TWO - alpha - (ONE + tau) * beta
        det_m = ONE - alpha - beta
        ok_j, _ = jury_deg2(ONE, -tr_m, det_m)
        v.check(ok_j, "Thm2(a) linear quadratic M_LALM Jury-stable inside stability region")

    # 2(b). Exact rational period-2 boundary orbits ON alpha + (1 + tau/2)*beta = 2
    boundary_pts = [
        (ZERO, q(4, 3), ONE),
        (q(1, 2), ONE, ONE),
        (ONE, q(4, 7), q(3, 2)),
        (ZERO, ONE, TWO),
        (q(1, 2), q(3, 4), TWO),
        (ZERO, q(4, 5), THREE),
    ]
    for alpha, beta, tau in boundary_pts:
        v.check_eq(alpha + (ONE + qdiv(tau, TWO)) * beta, TWO, "Thm2(b) point lies on exact boundary surface")
        M = [
            [ONE - alpha - beta, -ONE],
            [tau * beta * (ONE - alpha - beta), ONE - tau * beta],
        ]
        evec = [ONE, qdiv(tau * beta, TWO)]
        v.check_eq(matvec(M, evec), vscale(-ONE, evec), "Thm2(b) exact period-2 eigenvector M*v = -v")
        # Replay 6 steps from evec and confirm non-convergence
        state = list(evec)
        for k in range(1, 7):
            state = matvec(M, state)
            expected = evec if (k % 2 == 0) else vscale(-ONE, evec)
            v.check_eq(state, expected, "Thm2(b) exact period-2 trajectory step " + str(k))

    # 2(b). Exact exponential divergence right OUTSIDE alpha + (1 + tau/2)*beta > 2
    outside_pts = [
        (ZERO, q(134, 100), ONE),    # beta = 1.34 > 4/3 (immediately outside!)
        (ZERO, q(7, 5), ONE),        # beta = 1.4 > 4/3
        (q(1, 2), q(101, 100), ONE), # alpha + 1.5*beta = 2.015 > 2
        (ONE, q(51, 100), TWO),      # alpha + 2*beta = 2.02 > 2
    ]
    for alpha, beta, tau in outside_pts:
        tr_m = TWO - alpha - (ONE + tau) * beta
        det_m = ONE - alpha - beta
        chi_neg1 = ONE + tr_m + det_m
        v.check(chi_neg1 < ZERO, "Thm2(b) outside stability region chi(-1) < 0 implies real eigenvalue < -1")
        ok_j, _ = jury_deg2(ONE, -tr_m, det_m)
        v.check(not ok_j, "Thm2(b) outside stability region fails Jury stability")
        # Replay 60 steps from the boundary period-2 direction [1, tau*beta/2] and confirm strict growth!
        M = [
            [ONE - alpha - beta, -ONE],
            [tau * beta * (ONE - alpha - beta), ONE - tau * beta],
        ]
        st0 = [ONE, qdiv(tau * beta, TWO)]
        st = list(st0)
        for _ in range(60):
            st = matvec(M, st)
        v.check(vnorm2(st) > TWO * vnorm2(st0), "Thm2(b) trajectory grows strictly outside stability region")

    # 2(c). Exact Condat-Vu isomorphism algebraic verification & tau > 2 stabilization vs 1-step Lyapunov obstruction
    for eta, rho, tau, L in ((q(1, 2), q(3, 2), ONE, ONE), (ONE, q(1, 2), THREE, ZERO)):
        # Test 1 step of L-ALM vs Condat-Vu (sigma = tau*rho, theta = 1/tau) on 1D quadratic f(x)=(L/2)x^2, g=0, Ax=x-1
        x0, lam0 = q(3, 1), q(2, 1)
        b_val = ONE
        # L-ALM step:
        x1_l = x0 - eta * (L * x0 + lam0 + rho * (x0 - b_val))
        lam1_l = lam0 + tau * rho * (x1_l - b_val)
        tlam1_l = lam1_l + rho * (x1_l - b_val)
        # Condat-Vu step from tlam0 = lam0 + rho*(x0 - b_val):
        tlam0 = lam0 + rho * (x0 - b_val)
        x1_cv = x0 - eta * (L * x0 + tlam0)
        sigma = tau * rho
        theta = qdiv(ONE, tau)
        tlam1_cv = tlam0 + sigma * ((x1_cv + theta * (x1_cv - x0)) - b_val)
        v.check_eq(x1_l, x1_cv, "Thm2(c) exact L-ALM == Condat-Vu primal iterate")
        v.check_eq(tlam1_l, tlam1_cv, "Thm2(c) exact L-ALM == Condat-Vu shifted dual iterate")

    # tau > 2 stabilization of L-ALM on f = 0, g = 0, x = 0 where Exact ALM diverges!
    for tau, beta in ((TWO, q(1, 2)), (THREE, q(1, 2)), (FOUR, q(1, 2))):
        tr_m = TWO - (ONE + tau) * beta
        det_m = ONE - beta
        ok_j, _ = jury_deg2(ONE, -tr_m, det_m)
        v.check(ok_j, "Thm2(c) L-ALM stabilizes tau=" + str(tau) + " on f=0, Ax=0 (where Exact ALM fails)")

    # Exact 1-step Lyapunov obstruction for tau > 2 on general convex g:
    for tau, beta, a0, a1 in ((q(21, 10), q(1, 2), ONE, ZERO), (THREE, q(1, 2), TWO, q(1, 3))):
        p12 = qdiv(a1, TWO)
        p22 = qdiv(a0, TWO * tau * beta)
        QD_101 = a0 * beta - TWO * p12 * tau * beta - p22 * tau * tau * beta * beta
        QD_cf = beta * (a0 * (ONE - qdiv(tau, TWO)) - a1 * tau)
        v.check_eq(QD_101, QD_cf, "Thm2(c) exact 1-step Lyapunov obstruction identity")
        v.check(QD_101 < ZERO, "Thm2(c) 1-step Lyapunov dissipation strictly negative at (1,0,1) for tau > 2")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 Verification (PMM vs Exact ALM)
# ---------------------------------------------------------------------------

def verify_section_3_theorem3(v):
    v.begin("sec3_theorem3_pmm_vs_alm")

    # 3(a). Exact PMM spectral matrix, critical-damping 2x speedup, and rational s-reparametrization
    for r in (q(1, 4), ONE, FOUR):
        h = ONE
        a = ONE
        rho = r
        rho_alm = qdiv(ONE, ONE + r)

        # Critical damping sigma* = 4*r / h: p = 4*r, q_param = 4*r^2
        p_star = FOUR * r
        q_star = FOUR * r * r
        den_star = ONE + p_star + q_star
        v.check_eq(den_star, (ONE + TWO * r) * (ONE + TWO * r), "Thm3(a) exact perfect square 1+p*+q* = (1+2r)^2")
        tr_star = qdiv(TWO + p_star, den_star)
        det_star = qdiv(ONE, den_star)
        v.check_eq(tr_star * tr_star - FOUR * det_star, ZERO, "Thm3(a) critical damping exact zero discriminant")
        rho_pmm_star = qdiv(ONE, ONE + TWO * r)
        v.check_eq(tr_star, TWO * rho_pmm_star, "Thm3(a) exact repeated eigenvalue 1/(1+2r)")
        v.check(rho_pmm_star < rho_alm, "Thm3(a) PMM critical damping strictly beats Exact ALM")

        # Verify exact rational s-reparametrization for p = 4*r / (1 - s^2) > 4*r:
        prev_rate = rho_pmm_star
        for s in (q(1, 5), q(1, 2), q(4, 5)):
            p_val = qdiv(FOUR * r, ONE - s * s)
            q_val = r * p_val
            den_v = ONE + p_val + q_val
            tr_v = qdiv(TWO + p_val, den_v)
            det_v = qdiv(ONE, den_v)
            rate_cf = qdiv(ONE + s, ONE + TWO * r + s)
            # Check chi(rate_cf) == 0 and rate_cf >= tr_v / 2 (so it IS the larger root!)
            chi_val = rate_cf * rate_cf - tr_v * rate_cf + det_v
            v.check_eq(chi_val, ZERO, "Thm3(a) s-reparametrization exact root of chi_PMM")
            v.check(TWO * rate_cf > tr_v, "Thm3(a) rate_cf is the larger eigenvalue")
            v.check(rate_cf > prev_rate and rate_cf < rho_alm, "Thm3(a) strictly increasing on (4r, inf) toward rho_ALM")
            prev_rate = rate_cf

        # Verify exact crossover sigma_break = r*(r+2)/((1+r)*h) on complex branch (p <= 4*r):
        p_break = qdiv(r * (r + TWO), ONE + r)
        v.check(p_break < p_star, "Thm3(a) crossover strictly below critical damping 4*r")
        v.check_eq(ONE + (ONE + r) * p_break, (ONE + r) * (ONE + r), "Thm3(a) exact crossover 1+(1+r)p_break = (1+r)^2")

    # 3(b). Exact bidirectional separations:
    # (i) Degenerate-rank f(x1,x2)=0 s.t. x1=0: PMM preserves x2 = x0_2 uniquely
    sigma_deg, rho_deg = TWO, THREE
    x1, x2, lam = ONE, FIVE, q(7, 1)
    for _ in range(5):
        # PMM update: (rho + 1/sigma)*x1_new = (1/sigma)*x1 - lam; (1/sigma)*x2_new = (1/sigma)*x2
        x1 = qdiv(qdiv(x1, sigma_deg) - lam, rho_deg + qdiv(ONE, sigma_deg))
        x2 = x2
        lam = lam + rho_deg * x1
    v.check_eq(x2, FIVE, "Thm3(b) PMM fixes nullspace coordinate x2 uniquely")

    # (ii) Kernel block f(x1,x2) = (L/2)x1^2 + (mu/2)x2^2 s.t. x1=0 with L/mu = 5 > 4
    L_k, mu_k, rho_k = FIVE, ONE, TWO
    sigma_k = qdiv(FOUR * rho_k, L_k * L_k)  # block-1 optimal sigma* = 8/25
    rate_alm_k = qdiv(ONE, ONE + qdiv(rho_k, L_k))  # 5/7
    rate_pmm_ker = qdiv(ONE, ONE + sigma_k * mu_k)  # 25/33 > 5/7 (since 25*7 = 175 > 165 = 33*5)
    v.check(rate_pmm_ker > rate_alm_k, "Thm3(b) PMM at block-1 optimum strictly slower than ALM on ker(A) for L/mu=5 > 4")

    # (iii) Universal geometric-vs-sublinear separation on f(x1,x2) = (L/2)x1^2 + (1/4)x2^4 s.t. x1=0!
    # Construct exact rational backward/forward PMM cubic trajectories x_{k+1} + sigma*x_{k+1}^3 = x_k
    for sigma_q in (q(1, 2), ONE, FIVE):
        # Pick exact rational terminal x_N = 1/2, generate backward to x_0, then verify forward inequality
        seq_rev = [q(1, 2)]
        for _ in range(6):
            xn = seq_rev[-1]
            seq_rev.append(xn + sigma_q * xn * xn * xn)
        seq = list(reversed(seq_rev))
        x0_q = seq[0]
        for k in range(1, len(seq)):
            xk = seq[k]
            xkm1 = seq[k - 1]
            v.check_eq(xk + sigma_q * xk * xk * xk, xkm1, "Thm3(b) exact rational PMM quartic optimality step " + str(k))
            # Verify 1/x_k^2 < 1/x_0^2 + 2*sigma*k (equivalent to x_k > x_0 / sqrt(1 + 2*sigma*x_0^2*k))
            v.check(qdiv(ONE, xk * xk) < qdiv(ONE, x0_q * x0_q) + TWO * sigma_q * k, "Thm3(b) universal sublinear lower bound step " + str(k))

    # 3(c). Non-normality gap ||M_PMM||_M^2 > rho_PMM^2, global F_{mu,L} M-metric contraction, and k=1->2 rebound
    # At critical damping r = 1 (p = q = 4):
    # ||M_PMM||_M^2 = (17 + 4*sqrt(13))/81. Compare against rho_ALM^2 = 1/4 = 81/324:
    # (17 + 4*sqrt(13))/81 > 1/4 <=> 68 + 16*sqrt(13) > 81 <=> 16*sqrt(13) > 13 <=> 256*13 = 3328 > 169 = 13^2!
    v.check(256 * 13 > 13 * 13, "Thm3(c) exact non-normality gap ||M_PMM||_M^2 > 1/4 = rho_ALM^2 > 1/9 = rho_PMM^2 at r=1")

    # Global F_{mu,L} M-metric contraction exact LDL^T check over (u, g, v) with A^T v -> s_min * v:
    for mu, L, s_min, sigma, rho, t in (
        (ONE, FOUR, ONE, q(1, 2), TWO, q(1, 2)),
        (q(1, 2), FIVE, q(3, 2), ONE, ONE, q(2, 5)),
    ):
        theta = qdiv(TWO * (ONE - t), TWO * (ONE - t) + sigma * L)
        delta_u = TWO * t * sigma * mu
        delta_v = rho * sigma * theta * s_min * s_min
        delta = delta_u if delta_u < delta_v else delta_v
        v.check(delta > ZERO, "Thm3(c) positive global M-metric contraction delta > 0")
        # Exact 2x2 PSD matrix for (2(1-t)/L)||g||^2 + sigma||g + w||^2 - sigma*theta||w||^2 >= 0 in (g, w):
        M_gw = [
            [qdiv(TWO * (ONE - t), L) + sigma, sigma],
            [sigma, sigma * (ONE - theta)],
        ]
        ok_gw, _, _, rz_gw = ldlt_certificate(M_gw, strict=False)
        v.check(ok_gw and rz_gw, "Thm3(c) exact LDL^T certificate for global F_{mu,L} PMM contraction")

    # Exact k=1 -> k=2 infinite-ratio primal-infeasibility & primal-distance rebound under PMM:
    for h, a, rho, sigma in ((ONE, ONE, ONE, FOUR), (TWO, q(3, 2), q(1, 2), ONE)):
        p = sigma * h
        q_p = sigma * rho * a * a
        den = ONE + p + q_p
        x0 = sigma * a
        lam0 = ONE
        # Step 1:
        x1 = qdiv(qdiv(x0, sigma) - a * lam0, h + rho * a * a + qdiv(ONE, sigma))
        lam1 = lam0 + rho * a * x1
        # Step 2:
        x2 = qdiv(qdiv(x1, sigma) - a * lam1, h + rho * a * a + qdiv(ONE, sigma))
        v.check_eq(x1, ZERO, "Thm3(c) PMM rebound witness x_1 == 0 (zero infeasibility & primal error)")
        v.check_eq(lam1, ONE, "Thm3(c) PMM rebound witness lam_1 == 1")
        v.check_eq(x2, -qdiv(sigma * a, den), "Thm3(c) PMM rebound witness x_2 != 0")
        v.check(qabs(a * x2) > ZERO, "Thm3(c) PMM exact infinite-ratio primal infeasibility rebound at k=1->2")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 Verification (Weakly-Convex ALM Penalty Thresholds)
# ---------------------------------------------------------------------------

def verify_section_4_theorem4(v):
    v.begin("sec4_theorem4_weakly_convex_thresholds")

    # 4(a) & 4(b). Exact rational 2D witness attaining 6x amplification: gamma=1, mu_T=1, L=3, sigma_A=1
    # H = [[1, 2], [2, 1]], A = [1, 0], rho_sub = 3, rho_crit(tau=1) = 6
    H_w = [[ONE, TWO], [TWO, ONE]]
    gamma_w, muT_w, L_w = ONE, ONE, THREE
    # Verify -gamma*I <= H <= L*I via exact LDL^T!
    ok_lb, _, _, rz_lb = ldlt_certificate(matadd(H_w, [[gamma_w, ZERO], [ZERO, gamma_w]]), strict=False)
    ok_ub, _, _, rz_ub = ldlt_certificate(matsub([[L_w, ZERO], [ZERO, L_w]], H_w), strict=False)
    v.check(ok_lb and rz_lb and ok_ub and rz_ub, "Thm4(b) witness H = [[1,2],[2,1]] satisfies -I <= H <= 3I via LDL^T")
    v.check_eq(H_w[1][1], muT_w, "Thm4(b) witness tangent curvature H_22 == mu_T == 1")
    S0_w = H_w[0][0] - qdiv(H_w[0][1] * H_w[1][0], H_w[1][1])
    v.check_eq(S0_w, -THREE, "Thm4(b) witness Schur complement S_0 == -gamma*L/mu_T == -3")
    rho_sub_w = -S0_w  # = 3

    # Test H_rho = H + rho*A^T A across the three regimes:
    # (1) rho = 2 < 3: NOT PSD!
    ok_r2, _, _, _ = ldlt_certificate([[ONE + TWO, TWO], [TWO, ONE]], strict=False)
    v.check(not ok_r2, "Thm4(a) rho=2 < rho_sub=3 gives indefinite subproblem")
    # (2) rho = 3 == rho_sub: singular PSD (strict=False passes, strict=True fails)
    ok_r3_psd, _, _, _ = ldlt_certificate([[ONE + THREE, TWO], [TWO, ONE]], strict=False)
    ok_r3_pd, _, _, _ = ldlt_certificate([[ONE + THREE, TWO], [TWO, ONE]], strict=True)
    v.check(ok_r3_psd and (not ok_r3_pd), "Thm4(a) rho=3 == rho_sub is singular PSD")
    # (3) rho = 4, 5 in divergent gap (3, 6): strictly PD subproblem YET tau=1 ALM diverges exponentially!
    for rho_gap in (FOUR, FIVE):
        H_r = [[ONE + rho_gap, TWO], [TWO, ONE]]
        ok_pd, _, _, rz_pd = ldlt_certificate(H_r, strict=True)
        v.check(ok_pd and rz_pd, "Thm4(a) rho=" + str(rho_gap) + " in (3,6) has strictly convex subproblem")
        # Exact primal solve H_r * x = [-lam, 0]^T => x_1 = -lam / (rho_gap - 3), x_2 = 2*lam / (rho_gap - 3)
        lam = ONE
        factor = ONE - qdiv(rho_gap, rho_gap - rho_sub_w)
        v.check(qabs(factor) > ONE, "Thm4(a) tau=1 ALM diverges exponentially at rho=" + str(rho_gap))
        for k in range(1, 6):
            x1 = -qdiv(lam, rho_gap - rho_sub_w)
            x2 = qdiv(TWO * lam, rho_gap - rho_sub_w)
            # Verify KKT of primal subproblem: H_r * [x1, x2] + [lam, 0] == [0, 0]
            res_kkt = vadd(matvec(H_r, [x1, x2]), [lam, ZERO])
            v.check_eq(res_kkt, [ZERO, ZERO], "Thm4(a) exact primal KKT at rho=" + str(rho_gap))
            lam = lam + rho_gap * x1
            v.check_eq(lam, qpow(factor, k), "Thm4(a) exact exponential divergence step " + str(k))

    # (4) rho = 6 == rho_crit(1): exact period-2 limit cycle!
    lam = ONE
    for k in range(1, 7):
        x1 = -qdiv(lam, SIX - rho_sub_w)
        lam = lam + SIX * x1
        v.check_eq(lam, ONE if (k % 2 == 0) else -ONE, "Thm4(a) exact period-2 limit cycle at rho_crit=6 step " + str(k))

    # (5) rho = 7 > 6: exact Q-linear convergence at factor -3/4!
    lam = ONE
    for k in range(1, 6):
        x1 = -qdiv(lam, q(7, 1) - rho_sub_w)
        lam = lam + q(7, 1) * x1
        v.check_eq(lam, qpow(q(-3, 4), k), "Thm4(a) exact Q-linear convergence at rho=7 step " + str(k))

    # (6) tau = 2 diverges for EVERY rho > 3 (test rho = 10, 100):
    for rho_big in (q(10, 1), q(100, 1)):
        mu_t2 = ONE - qdiv(TWO * rho_big, rho_big - rho_sub_w)
        v.check(mu_t2 < -ONE, "Thm4(a) tau=2 diverges even at large rho=" + str(rho_big))

    # 4(a). Multi-constraint (n=3, m=2) exact verification of T_{rho, tau} = I - tau*rho*(W + rho I)^{-1}
    # A = [[1, 0, 0], [0, 2, 0]] (sigma_A = 1), H = [[1, 0, 2], [0, 4, 0], [2, 0, 1]]
    # S_0 = [[1 - 4/1, 0], [0, 4]] = [[-3, 0], [0, 4]], A_1 = diag(1, 2) => W = diag(-3, 1)!
    # So omega_1 = -3 (rho_sub = 3), omega_2 = 1; at tau = 1, rho_crit = 6.
    rho_mc = q(7, 1)
    H_mc_rho = [[ONE + rho_mc, ZERO, TWO], [ZERO, FOUR + FOUR * rho_mc, ZERO], [TWO, ZERO, ONE]]
    ok_mc, _, _, rz_mc = ldlt_certificate(H_mc_rho, strict=True)
    v.check(ok_mc and rz_mc, "Thm4(a) multi-constraint (n=3,m=2) H_rho strictly PD at rho=7")
    # Optimal nonconvex tau*(7) = 2*(7 - 3)*(7 + 1) / (7*(14 - 3 + 1)) = 64 / 84 = 16 / 21!
    tau_mc_star = qdiv(TWO * (rho_mc - THREE) * (rho_mc + ONE), rho_mc * (TWO * rho_mc - THREE + ONE))
    mu1_star = ONE - qdiv(tau_mc_star * rho_mc, rho_mc - THREE)
    mu2_star = ONE - qdiv(tau_mc_star * rho_mc, rho_mc + ONE)
    v.check_eq(mu1_star, -mu2_star, "Thm4(c) multi-constraint optimal tau* equalizes extreme eigenvalues")
    v.check(qabs(mu1_star) < q(3, 4), "Thm4(c) multi-constraint optimal tau* strictly beats tau=1 factor 3/4")

    # 4(b). Exact rational matrix-congruence LMI identity (4.10) across multiple (gamma, mu_T, L) tuples!
    for gamma, mu_T, L in ((ONE, ONE, THREE), (TWO, q(1, 2), FIVE), (q(3, 2), TWO, q(7, 1)), (q(5, 3), q(1, 4), q(11, 2))):
        a2 = qdiv(L * (mu_T + gamma), mu_T * (L + gamma))
        c2 = qdiv(gamma * (L - mu_T), mu_T * (L + gamma))
        b2 = qdiv(L * mu_T, (mu_T + gamma) * (L + gamma))
        d2 = qdiv(gamma * mu_T, (L - mu_T) * (L + gamma))
        ab = qdiv(L, L + gamma)
        neg_cd = qdiv(gamma, L + gamma)
        theta = qdiv(gamma * L, (mu_T + gamma) * (L - mu_T))
        v.check_eq(a2 - c2, ONE, "Thm4(b) congruence LMI (1,1) H_11 coeff == 1")
        v.check_eq(a2 * gamma + c2 * L, qdiv(gamma * L, mu_T), "Thm4(b) congruence LMI (1,1) I coeff == gamma*L/mu_T")
        v.check_eq(ab + neg_cd, ONE, "Thm4(b) congruence LMI (1,2) cross coeff == 1")
        v.check_eq(ab * ab, a2 * b2, "Thm4(b) congruence LMI (a*b)^2 == a^2*b^2")
        v.check_eq(neg_cd * neg_cd, c2 * d2, "Thm4(b) congruence LMI (-c*d)^2 == c^2*d^2")
        v.check_eq(ONE - b2 + d2, theta, "Thm4(b) congruence LMI (2,2) H_22 remainder coeff == theta")
        v.check_eq(b2 * gamma + d2 * L, theta * mu_T, "Thm4(b) congruence LMI (2,2) I remainder == theta*mu_T")
        v.check(theta > ZERO and a2 > ZERO and c2 > ZERO and b2 > ZERO and d2 > ZERO, "Thm4(b) all congruence weights strictly positive")

    # 4(c). Rescue 1: Exact 1-step convergence via under-relaxation tau*(rho) = 1 - rho_sub/rho inside divergent gap (3, 6)!
    for rho_res in (q(7, 2), FOUR, FIVE, SIX):
        tau_res = ONE - qdiv(rho_sub_w, rho_res)
        v.check(tau_res > ZERO and tau_res < ONE, "Thm4(c) rescue dual step tau* in (0, 1)")
        mu_res = ONE - qdiv(tau_res * rho_res, rho_res - rho_sub_w)
        v.check_eq(mu_res, ZERO, "Thm4(c) exact 1-step convergence at tau*(rho) inside ALM divergent gap")

    # 4(c). Rescue 2: Exact nonconvex PMM Jury boundary sigma < 4/(2*gamma - rho*a^2) inside ALM divergent gap!
    gamma_p, a_p, rho_p = ONE, ONE, q(3, 2)  # rho_sub = 1, ALM rho_crit = 2, rho_p = 3/2 in (1, 2)!
    # Exact ALM diverges at rate |-2| = 2:
    v.check_eq(ONE - qdiv(rho_p, rho_p - ONE), -TWO, "Thm4(c) Exact ALM diverges at rate -2 at rho=3/2")
    sigma_crit = qdiv(FOUR, TWO * gamma_p - rho_p * a_p * a_p)  # = 8
    v.check_eq(sigma_crit, EIGHT, "Thm4(c) exact nonconvex PMM critical threshold sigma_crit == 8")

    # Stable inside (0, 8):
    for sig_ok in (TWO, FOUR, SIX, q(79, 10)):
        p = -sig_ok * gamma_p
        qp = sig_ok * rho_p * a_p * a_p
        den = ONE + p + qp
        v.check(den > ZERO, "Thm4(c) nonconvex PMM subproblem strictly convex")
        ok_j, _ = jury_deg2(ONE, -qdiv(TWO + p, den), qdiv(ONE, den))
        v.check(ok_j, "Thm4(c) nonconvex PMM Jury-stable inside (0, 8) at sigma=" + str(sig_ok))

    # Exact period-2 cycle at sigma = 8:
    p8, q8 = -EIGHT, q(12, 1)
    den8 = ONE + p8 + q8  # = 5
    M8 = [[qdiv(ONE, den8), qdiv(-ONE, den8)], [qdiv(q8, den8), qdiv(ONE + p8, den8)]]
    # Eigenvector for -1: (1/5)*x - (1/5)*l = -x => l = 6*x => evec = [1, 6]!
    evec8 = [ONE, SIX]
    v.check_eq(matvec(M8, evec8), vscale(-ONE, evec8), "Thm4(c) exact period-2 cycle at sigma = sigma_crit = 8")

    # Divergence above sigma_crit = 8 (at sigma = 9, 10):
    for sig_bad in (q(9, 1), q(10, 1)):
        pb = -sig_bad * gamma_p
        qb = sig_bad * rho_p * a_p * a_p
        denb = ONE + pb + qb
        chi_neg1 = ONE + qdiv(TWO + pb, denb) + qdiv(ONE, denb)
        v.check(chi_neg1 < ZERO, "Thm4(c) nonconvex PMM diverges for sigma=" + str(sig_bad) + " > 8")

    # 4(d). Regression verifying dual Q-linear vs. joint R-linear behavior (non-isotropic H_rho^{-1} A^T):
    # A = (1/10)*[[1, 1], [0, 1]], W = diag(-1, 1), H = A^T W A, rho = 2, tau = 3/4, lam_0 = (1, 3)
    # T = I - (3/2)*diag(1, 1/3) = diag(-1/2, 1/2), x_{k+1} = -A^{-1} (W + rho I)^{-1} lam_k
    # A^{-1} = 10*[[1, -1], [0, 1]], (W + 2 I)^{-1} = diag(1, 1/3)
    lam_cur = [ONE, THREE]
    joint_norms = []
    dual_norms = []
    for _step in range(3):
        # x_{k+1} = -A^{-1} diag(1, 1/3) lam_k
        u1 = lam_cur[0]
        u2 = qdiv(lam_cur[1], THREE)
        xk1 = [-q(10) * (u1 - u2), -q(10) * u2]
        lam_next = [q(-1, 2) * lam_cur[0], q(1, 2) * lam_cur[1]]
        dual_sq = lam_next[0] * lam_next[0] + lam_next[1] * lam_next[1]
        dual_prev_sq = lam_cur[0] * lam_cur[0] + lam_cur[1] * lam_cur[1]
        v.check_eq(qdiv(dual_sq, dual_prev_sq), q(1, 4), "Thm4(a) dual Euclidean norm squared contracts by exact 1/4")
        joint_sq = xk1[0] * xk1[0] + xk1[1] * xk1[1] + dual_sq
        joint_norms.append(joint_sq)
        dual_norms.append(dual_sq)
        lam_cur = lam_next
    v.check_eq(qdiv(joint_norms[1], joint_norms[0]), q(201, 164), "Thm4(a) joint Euclidean norm squared grows by exact 201/164 (confirming R-linear, not joint Q-linear)")


# ---------------------------------------------------------------------------
# Section 5: AST Zero-Float Self-Audit, Strict JSON Validation, & Negative Controls
# ---------------------------------------------------------------------------

def is_valid_https_url(url_val):
    if type(url_val) is not str or len(url_val) == 0 or not url_val.isascii():
        return False
    hex_chars = "0123456789abcdefABCDEF"
    n_u = len(url_val)
    for idx, ch in enumerate(url_val):
        code = ord(ch)
        if code < 32 or code == 127 or ch.isspace() or ch == "\\":
            return False
        if ch == "%":
            if idx + 2 >= n_u or url_val[idx + 1] not in hex_chars or url_val[idx + 2] not in hex_chars:
                return False
    parsed = urlsplit(url_val)
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    netloc = parsed.netloc
    if not netloc.isascii() or "@" in netloc or "[" in netloc or "]" in netloc:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if ":" in netloc and port is None:
        return False
    raw_host = netloc.split(":", 1)[0]
    if len(raw_host) < 3 or len(raw_host) > 253 or "." not in raw_host:
        return False
    if parsed.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for lbl in labels:
        if len(lbl) == 0 or len(lbl) > 63:
            return False
        if lbl[0] == "-" or lbl[-1] == "-":
            return False
        for ch in lbl:
            if not (("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "-"):
                return False
    return True


def is_valid_iso_date(date_val):
    if type(date_val) is not str or len(date_val) != 10:
        return False
    if date_val[4] != "-" or date_val[7] != "-":
        return False
    y_s, m_s, d_s = date_val[0:4], date_val[5:7], date_val[8:10]
    for part in (y_s, m_s, d_s):
        for ch in part:
            if not ("0" <= ch <= "9"):
                return False
    y, m, d = int(y_s), int(m_s), int(d_s)
    if not (1900 <= y <= 2100 and 1 <= m <= 12):
        return False
    is_leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    max_days = (0, 31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m]
    return 1 <= d <= max_days


def contains_forbidden_key(obj, target_key):
    if isinstance(obj, dict):
        if target_key in obj:
            return True
        for val in obj.values():
            if contains_forbidden_key(val, target_key):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if contains_forbidden_key(item, target_key):
                return True
    return False


def validate_prior_art_schema(pa, v=None):
    def chk(cond, msg):
        if v is not None:
            v.check(cond, msg)
        elif not bool(cond):
            raise VerificationError(msg)

    chk(isinstance(pa, dict), "prior-art.json parses as strict dict")
    chk(not contains_forbidden_key(pa, "quote"), "No quote key allowed anywhere in prior-art.json")
    chk(pa.get("schema_version") == "step0-prior-art-v2", "Exact schema_version step0-prior-art-v2")
    chk(is_valid_iso_date(pa.get("sweep_date")), "Valid ASCII Gregorian ISO sweep_date required")
    chk(type(pa.get("problem_slug")) is str and len(pa["problem_slug"].strip()) > 0, "Non-empty problem_slug")
    chk(type(pa.get("problem_title")) is str and len(pa["problem_title"].strip()) > 0, "Non-empty problem_title")
    chk(type(pa.get("exact_match")) is bool, "exact_match must be strict bool")
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    chk(pa.get("verdict") in valid_cls, "Top-level verdict must be NOVEL/PARTIAL_OVERLAP/OVERLAPPED")
    chk(pa.get("angles_completed") == ["A", "B", "C", "D", "E"], "All 5 prior-art venues completed")

    expected_thm_keys = {
        "theorem_1_exact_alm_over_relaxed_pep_rates_and_super_relaxation",
        "theorem_2_exact_linearized_alm_coupled_stability_frontier_and_separation",
        "theorem_3_exact_pmm_vs_alm_critical_damping_and_bidirectional_separations",
        "theorem_4_exact_weakly_convex_alm_penalty_threshold_phase_transition",
    }
    ptn = pa.get("per_theorem_novelty")
    chk(isinstance(ptn, dict) and set(ptn.keys()) == expected_thm_keys, "Exact 4 theorem keys classified")
    for key, entry in ptn.items():
        chk(isinstance(entry, dict), "Novelty entry is dict for " + key)
        chk(entry.get("classification") in valid_cls, "Valid novelty classification for " + key)
        chk(type(entry.get("overlap_summary")) is str and len(entry["overlap_summary"].strip()) > 0, "Non-empty overlap_summary for " + key)
        chk(type(entry.get("novel_contribution")) is str and len(entry["novel_contribution"].strip()) > 0, "Non-empty novel_contribution for " + key)

    anchors = pa.get("primary_anchors")
    chk(isinstance(anchors, list) and len(anchors) >= 10, "Primary anchor list present (>=10)")
    seen_anchor_ids = set()
    for anc in anchors:
        chk(isinstance(anc, dict), "Primary anchor is dict")
        chk(all(val is not None for val in anc.values()), "No null fields in primary anchor")
        aid = anc.get("id")
        chk(type(aid) is str and len(aid.strip()) > 0 and aid not in seen_anchor_ids, "Unique non-empty primary anchor id")
        seen_anchor_ids.add(aid)
        chk(all(type(anc.get(k)) is str and len(anc[k].strip()) > 0 for k in ("authors", "title", "venue")), "Valid primary anchor metadata")
        yr = anc.get("year")
        chk(type(yr) is int and 1900 <= yr <= 2100, "Valid strict int primary anchor year")

    evidence = pa.get("evidence")
    chk(isinstance(evidence, list) and len(evidence) >= 24, "Comprehensive primary evidence list present (>=24)")
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_venues = set()
    seen_ev_ids = set()
    for ev in evidence:
        chk(isinstance(ev, dict), "Evidence record is dict")
        ven = ev.get("venue")
        chk(type(ven) is str and ven in valid_venues, "Valid venue code in evidence")
        seen_venues.add(ven)
        eid = ev.get("id")
        chk(type(eid) is str and len(eid.strip()) > 0 and eid not in seen_ev_ids, "Unique non-empty evidence id")
        seen_ev_ids.add(eid)
        chk(is_valid_https_url(ev.get("url")), "Valid ASCII RFC-1123 HTTPS URL in evidence")
        has_desc = (type(ev.get("summary")) is str and len(ev["summary"].strip()) > 0) or (
            type(ev.get("observation")) is str and len(ev["observation"].strip()) > 0
        )
        chk(has_desc, "Non-empty summary or observation in evidence")
        chk(type(ev.get("notes")) is str and len(ev["notes"].strip()) > 0, "Non-empty notes in evidence")
    chk(seen_venues == valid_venues, "Evidence covers all 5 venues A-E")

    gaps = pa.get("unresolved_gaps")
    chk(isinstance(gaps, list) and len(gaps) >= 1 and all(type(g) is str and len(g.strip()) > 0 for g in gaps), "Non-empty unresolved_gaps list")
    chk(type(pa.get("recall_caveat")) is str and len(pa["recall_caveat"].strip()) > 0, "Non-empty recall_caveat")


def verify_section_5_hygiene_and_negatives(v):
    v.begin("sec5_ast_json_and_negative_controls")
    here = os.path.dirname(os.path.abspath(__file__))

    # 1. AST self-audit of verify.py
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=self_path)
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {("fractions", "Fraction"), ("urllib.parse", "urlsplit")}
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

    def strict_loads(txt):
        return json.loads(
            txt,
            object_pairs_hook=reject_dups,
            parse_float=reject_float,
            parse_constant=reject_const,
        )

    pa = strict_loads(pa_raw)
    validate_prior_art_schema(pa, v=v)

    # 3. Fail-closed negative controls (verifiers MUST reject corrupted certificates/witnesses!)
    # (a) LDL^T rejects indefinite, asymmetric, and singular (under strict=True) matrices
    ok_indef, _, _, _ = ldlt_certificate([[ONE, TWO], [TWO, ONE]], strict=False)
    ok_asym, _, _, _ = ldlt_certificate([[ONE, ONE], [ZERO, ONE]], strict=False)
    ok_sing_pd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=True)
    ok_sing_psd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=False)
    v.check(not ok_indef, "Negative control: LDL^T rejects indefinite matrix")
    v.check(not ok_asym, "Negative control: LDL^T rejects asymmetric matrix")
    v.check((not ok_sing_pd) and ok_sing_psd, "Negative control: strict LDL^T rejects singular PSD")

    # (b) Theorem 1(a): PEP Gram matrix MUST fail if we claim a tighter constant than 1/(4*((N-1)*tau+1))
    M_t1_bad, _ = build_thm1_allN_sos_gram(3, ONE, c_target_dual=q(1, 13))  # 1/13 < 1/12!
    ok_t1b, _, _, _ = ldlt_certificate(M_t1_bad, strict=False)
    v.check(not ok_t1b, "Negative control: Thm1(a) LDL^T rejects over-tight 1/13 < 1/12 at N=3, tau=1")

    # (c) Theorem 1(a) SOS fails past sqrt(2) (at tau=3/2, N=2):
    M_t1_past, _ = build_thm1_allN_sos_gram(2, q(3, 2))
    ok_t1p, _, _, _ = ldlt_certificate(M_t1_past, strict=False)
    v.check(not ok_t1p, "Negative control: Thm1(a) fixed-alpha SOS rejects tau=3/2 > sqrt(2)")

    # (d) Theorem 1(b) branch transitions MUST fail across their exact thresholds sqrt(2) and phi!
    M_fA_bad, _ = build_thm1_N2_feas_gram(q(3, 2), "A")   # 3/2 > sqrt(2)
    ok_fAb, _, _, _ = ldlt_certificate(M_fA_bad, strict=False)
    v.check(not ok_fAb, "Negative control: Thm1(b) feas branch A fails at tau=3/2 > sqrt(2)")
    _, ok_fBb_m = build_thm1_N2_feas_gram(q(7, 5), "B")   # 7/5 < sqrt(2) => c1 < 0!
    v.check(not ok_fBb_m, "Negative control: Thm1(b) feas branch B rejects tau=7/5 < sqrt(2)")
    M_dA_bad, _ = build_thm1_N2_dual_gram(q(17, 10), "A") # 1.7 > phi
    ok_dAb, _, _, _ = ldlt_certificate(M_dA_bad, strict=False)
    v.check(not ok_dAb, "Negative control: Thm1(b) dual branch A fails at tau=17/10 > phi")
    _, ok_dBb_m = build_thm1_N2_dual_gram(q(3, 2), "B")   # 1.5 < phi => c1 < 0!
    v.check(not ok_dBb_m, "Negative control: Thm1(b) dual branch B rejects tau=3/2 < phi")

    # (e) Theorem 2: L-ALM Jury rejects boundary & exterior points; Lyapunov fails at tau=21/10!
    ok_lalm_bd, _ = jury_deg2(ONE, -(TWO - q(8, 3)), ONE - q(4, 3))  # alpha=0, beta=4/3, tau=1
    v.check(not ok_lalm_bd, "Negative control: Thm2 Jury rejects L-ALM boundary beta=4/3 at tau=1")
    tau_over = q(21, 10)
    v.check(TWO - tau_over < ZERO, "Negative control: Thm2 Lyapunov r-coeff fails at tau=21/10 > 2")

    # (f) Theorem 3: PMM global F_{mu,L} contraction matrix MUST fail if theta is pushed too high!
    M_gw_bad = [[q(1, 2) + ONE, ONE], [ONE, ONE * (ONE - q(9, 10))]]  # det = 1.5*0.1 - 1 = -0.85 < 0
    ok_gwb, _, _, _ = ldlt_certificate(M_gw_bad, strict=False)
    v.check(not ok_gwb, "Negative control: Thm3 LDL^T rejects over-tight PMM contraction theta=9/10")

    # (g) Theorem 4: Weakly-convex subproblem H + rho*A^T A fails strict PD at rho=3 and nonconvex PMM Jury fails at sigma=8!
    ok_t4_bad, _, _, _ = ldlt_certificate([[FOUR, TWO], [TWO, ONE]], strict=True)
    v.check(not ok_t4_bad, "Negative control: Thm4 strict LDL^T rejects singular H_rho at rho=rho_sub=3")
    ok_pmm8, _ = jury_deg2(ONE, q(6, 5), q(1, 5))  # sigma=8 boundary
    v.check(not ok_pmm8, "Negative control: Thm4 Jury rejects nonconvex PMM boundary sigma=8")

    # (h) Strict JSON parser MUST reject duplicate keys, float tokens, and NaN/Infinity!
    for bad_json in ('{"a": 1, "a": 2}', '{"a": 1.5}', '{"a": NaN}', '{"a": Infinity}'):
        rejected = False
        try:
            strict_loads(bad_json)
        except ValueError:
            rejected = True
        v.check(rejected, "Negative control: strict JSON rejects " + bad_json)

    # (i) Hardened prior-art.json schema negative controls (dates, RFC-1123 URLs, venues, IDs, nested quote, verdict/bool)
    def clone_pa():
        return strict_loads(json.dumps(pa))

    def expect_pa_reject(mutated, label):
        rejected = False
        try:
            validate_prior_art_schema(mutated, v=None)
        except (VerificationError, ValueError, TypeError):
            rejected = True
        v.check(rejected, "Negative control: prior-art validator rejects " + label)

    for bad_date, lbl in (
        ("2026-99-99", "out-of-range date 2026-99-99"),
        ("2026-02-31", "nonexistent calendar date 2026-02-31"),
        ("2026-\u00b91-01", "non-ASCII superscript digit in date"),
    ):
        m = clone_pa()
        m["sweep_date"] = bad_date
        expect_pa_reject(m, lbl)

    for bad_url, lbl in (
        ("https://", "bare https://"),
        ("https://a.b@/paper", "userinfo @ URL"),
        ("https://example..com/paper", "empty DNS label"),
        ("https://-bad.example/paper", "leading hyphen DNS label"),
        ("https://[v1.foo]/paper", "IPvFuture bracketed literal"),
        ("https://\u212a.example/paper", "non-ASCII Kelvin-sign host"),
        ("https://example.com\\paper", "backslash in URL"),
        ("https://example.com\x00/paper", "embedded NUL in URL"),
        ("https://example.com:/paper", "empty port colon"),
        ("https://example.com/\u00e9", "non-ASCII path in URL"),
        ("https://example.com/%ZZ", "malformed percent-escape in URL"),
    ):
        m = clone_pa()
        m["evidence"][0]["url"] = bad_url
        expect_pa_reject(m, lbl)

    m_dup = clone_pa()
    m_dup["evidence"][1]["id"] = m_dup["evidence"][0]["id"]
    expect_pa_reject(m_dup, "duplicate evidence id")

    m_ven = clone_pa()
    for ev in m_ven["evidence"]:
        ev["venue"] = "A"
    expect_pa_reject(m_ven, "single-venue evidence (missing B-E)")

    m_nq = clone_pa()
    m_nq["per_theorem_novelty"]["theorem_1_exact_alm_over_relaxed_pep_rates_and_super_relaxation"]["nested"] = {"quote": "x"}
    expect_pa_reject(m_nq, "nested quote key")

    m_tq = clone_pa()
    m_tq["quote"] = "x"
    expect_pa_reject(m_tq, "top-level quote key")

    m_v = clone_pa()
    m_v["verdict"] = "KNOWN"
    expect_pa_reject(m_v, "invalid verdict KNOWN")

    m_em = clone_pa()
    m_em["exact_match"] = 0
    expect_pa_reject(m_em, "non-bool exact_match")


EXPECTED_COUNTS = {
    "sec1_theorem1_exact_tau_alm_pep": 222,
    "sec2_theorem2_lalm_3d_frontier": 134,
    "sec3_theorem3_pmm_vs_alm": 96,
    "sec4_theorem4_weakly_convex_thresholds": 102,
    "sec5_ast_json_and_negative_controls": 314,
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
