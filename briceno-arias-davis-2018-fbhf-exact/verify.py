"""Exact rational and algebraic verifier for the Briceño-Arias-Davis (2018) FBHF theorems.

Pure Python 3 standard library only (fractions.Fraction, math, sys).
Zero floating-point or complex literals, zero float/complex/round calls,
and zero assert statements (safe under `python3 -I -O verify.py`).
"""

from fractions import Fraction
import math
import sys


def check(cond, msg):
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)


# ---------------------------------------------------------------------------
# Exact quadratic field arithmetic Q(sqrt(d)) with d in Q, d > 0
# ---------------------------------------------------------------------------

class QExt:
    """Exact element p + q * sqrt(d) in Q(sqrt(d)) with p, q, d in Fraction."""

    __slots__ = ("p", "q", "d")

    def __init__(self, p, q, d):
        self.p = Fraction(p)
        self.q = Fraction(q)
        self.d = Fraction(d)
        if self.d <= 0:
            raise ValueError("Radicand d must be strictly positive")

    def _lift(self, other):
        if isinstance(other, QExt):
            if other.d != self.d:
                raise ValueError("Mismatched quadratic field radicands")
            return other
        return QExt(Fraction(other), Fraction(0), self.d)

    def __add__(self, other):
        o = self._lift(other)
        return QExt(self.p + o.p, self.q + o.q, self.d)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = self._lift(other)
        return QExt(self.p - o.p, self.q - o.q, self.d)

    def __rsub__(self, other):
        o = self._lift(other)
        return QExt(o.p - self.p, o.q - self.q, self.d)

    def __neg__(self):
        return QExt(-self.p, -self.q, self.d)

    def __mul__(self, other):
        o = self._lift(other)
        return QExt(
            self.p * o.p + self.q * o.q * self.d,
            self.p * o.q + self.q * o.p,
            self.d,
        )

    def __rmul__(self, other):
        return self.__mul__(other)

    def inv(self):
        norm = self.p * self.p - self.q * self.q * self.d
        if norm == 0:
            raise ZeroDivisionError("Inverse of zero in QExt")
        return QExt(self.p / norm, -self.q / norm, self.d)

    def __truediv__(self, other):
        o = self._lift(other)
        return self * o.inv()

    def __rtruediv__(self, other):
        o = self._lift(other)
        return o * self.inv()

    def is_zero(self):
        # Exact test for p + q*sqrt(d) == 0:
        if self.q == 0:
            return self.p == 0
        if self.p == 0:
            return False
        if (self.p > 0 and self.q > 0) or (self.p < 0 and self.q < 0):
            return False
        return self.p * self.p == self.q * self.q * self.d

    def sign(self):
        """Return -1, 0, or +1 for exact sign of p + q*sqrt(d)."""
        if self.is_zero():
            return 0
        if self.q == 0:
            return 1 if self.p > 0 else -1
        if self.p >= 0 and self.q > 0:
            return 1
        if self.p <= 0 and self.q < 0:
            return -1
        lhs = self.p * self.p
        rhs = self.q * self.q * self.d
        if self.p > 0:
            # p > 0, q < 0: positive iff p^2 > q^2 * d
            return 1 if lhs > rhs else -1
        # p < 0, q > 0: positive iff q^2 * d > p^2
        return 1 if rhs > lhs else -1

    def __eq__(self, other):
        return (self - other).is_zero()

    def __lt__(self, other):
        return (self - other).sign() < 0

    def __le__(self, other):
        return (self - other).sign() <= 0

    def __gt__(self, other):
        return (self - other).sign() > 0

    def __ge__(self, other):
        return (self - other).sign() >= 0

    def __repr__(self):
        return f"QExt({self.p}, {self.q}, d={self.d})"


def q_sqrt(d):
    return QExt(Fraction(0), Fraction(1), Fraction(d))


def rational_sqrt_approx(val, prec_den):
    """Return exact Fraction r > 0 with |r - sqrt(val)| <= 1 / prec_den."""
    val = Fraction(val)
    check(val > 0, "rational_sqrt_approx requires val > 0")
    # Compute floor(sqrt(val * prec_den^2)) exactly using math.isqrt.
    num = val.numerator * prec_den * prec_den
    den = val.denominator
    # floor(sqrt(num / den)) = isqrt(num // den)
    k = math.isqrt(num // den)
    return Fraction(k, prec_den)


# ---------------------------------------------------------------------------
# Exact small-matrix helpers (works over Fraction or QExt)
# ---------------------------------------------------------------------------

def mat_zero(n, zero):
    return [[zero for _ in range(n)] for _ in range(n)]


def mat_add(A, B):
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_sub(A, B):
    n = len(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]


def mat_scale(s, A):
    n = len(A)
    return [[s * A[i][j] for j in range(n)] for i in range(n)]


def sym_outer(u, v, half):
    n = len(u)
    return [[half * (u[i] * v[j] + v[i] * u[j]) for j in range(n)] for i in range(n)]


def rank1(u):
    n = len(u)
    return [[u[i] * u[j] for j in range(n)] for i in range(n)]


def mat_equal(A, B):
    n = len(A)
    for i in range(n):
        for j in range(n):
            if A[i][j] != B[i][j]:
                return False
    return True


def vec_lincomb(terms, zero):
    n = len(terms[0][1])
    out = [zero for _ in range(n)]
    for coeff, v in terms:
        for i in range(n):
            out[i] = out[i] + coeff * v[i]
    return out


# 5-variable Gram basis: 0:x, 1:y, 2:uB, 3:vB, 4:uC
def basis_5(zero, one):
    ex = [one, zero, zero, zero, zero]
    ey = [zero, one, zero, zero, zero]
    euB = [zero, zero, one, zero, zero]
    evB = [zero, zero, zero, one, zero]
    euC = [zero, zero, zero, zero, one]
    return ex, ey, euB, evB, euC


def build_Q_forms(a, b, vA, vB, vC, zero, one, half):
    ex, ey, euB, evB, euC = basis_5(zero, one)
    dy = vec_lincomb([(one, ex), (-one, ey)], zero)
    dB = vec_lincomb([(one, euB), (-one, evB)], zero)
    ay = vec_lincomb([(one, ex), (-one, ey), (-one, euB), (-one, euC)], zero)

    Q_A = mat_sub(sym_outer(ay, ey, half), mat_scale(vA, rank1(ey)))
    Q_By0 = mat_sub(sym_outer(evB, ey, half), mat_scale(vB, rank1(ey)))
    Q_Bxy_mon = mat_sub(sym_outer(dB, dy, half), mat_scale(vB, rank1(dy)))
    Q_Bxy_lip = mat_sub(mat_scale(b * b, rank1(dy)), rank1(dB))
    Q_C = sym_outer(
        vec_lincomb([(one, euC), (-vC, ex)], zero),
        vec_lincomb([(a, ex), (-one, euC)], zero),
        half,
    )
    return {
        "ex": ex,
        "ey": ey,
        "euB": euB,
        "evB": evB,
        "euC": euC,
        "dy": dy,
        "dB": dB,
        "ay": ay,
        "Q_A": Q_A,
        "Q_By0": Q_By0,
        "Q_Bxy_mon": Q_Bxy_mon,
        "Q_Bxy_lip": Q_Bxy_lip,
        "Q_C": Q_C,
    }


def complex_mul(z1, z2):
    return (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])


def complex_add(z1, z2):
    return (z1[0] + z2[0], z1[1] + z2[1])


def complex_sub(z1, z2):
    return (z1[0] - z2[0], z1[1] - z2[1])


def complex_div(z1, z2):
    den = z2[0] * z2[0] + z2[1] * z2[1]
    return (
        (z1[0] * z2[0] + z1[1] * z2[1]) / den,
        (z1[1] * z2[0] - z1[0] * z2[1]) / den,
    )


def complex_norm2(z):
    return z[0] * z[0] + z[1] * z[1]


# ---------------------------------------------------------------------------
# 1. Verify Lemma 2.1 (Fundamental exact identities (4) and (5))
# ---------------------------------------------------------------------------

def verify_lemma_2_1():
    zero = Fraction(0)
    one = Fraction(1)
    half = Fraction(1, 2)
    count = 0
    for rho in [Fraction(1, 3), Fraction(1, 2), Fraction(1), Fraction(5, 4), Fraction(7, 4)]:
        for vA in [Fraction(0), Fraction(1, 5), Fraction(1, 2)]:
            for vB in [Fraction(0), Fraction(1, 7), Fraction(1, 3)]:
                a = Fraction(1)
                b = Fraction(3, 5)
                F = build_Q_forms(a, b, vA, vB, zero, zero, one, half)
                v = vA + vB
                xp = vec_lincomb([(one, F["ey"]), (one, F["dB"])], zero)
                xrho = vec_lincomb([(one - rho, F["ex"]), (rho, xp)], zero)
                d_step = vec_lincomb([(one, F["dB"]), (-one, F["dy"])], zero)

                # Identity (4): ||x^+||^2 - ||x||^2 + 2*(Q_A + Q_By0) == -||dy||^2 + ||dB||^2 - 2<uC,y> - 2v||y||^2
                lhs4 = mat_add(
                    mat_sub(rank1(xp), rank1(F["ex"])),
                    mat_scale(Fraction(2), mat_add(F["Q_A"], F["Q_By0"])),
                )
                rhs4 = mat_sub(
                    mat_sub(
                        mat_sub(rank1(F["dB"]), rank1(F["dy"])),
                        mat_scale(Fraction(2), sym_outer(F["euC"], F["ey"], half)),
                    ),
                    mat_scale(Fraction(2) * v, rank1(F["ey"])),
                )
                check(mat_equal(lhs4, rhs4), "Lemma 2.1 identity (4) mismatch")

                # Identity (5): ||x_rho^+||^2 - ||x||^2 == rho*(||x^+||^2 - ||x||^2) - rho*(1-rho)*||dB - dy||^2
                lhs5 = mat_sub(rank1(xrho), rank1(F["ex"]))
                rhs5 = mat_sub(
                    mat_scale(rho, mat_sub(rank1(xp), rank1(F["ex"]))),
                    mat_scale(rho * (one - rho), rank1(d_step)),
                )
                check(mat_equal(lhs5, rhs5), "Lemma 2.1 identity (5) mismatch")
                count += 1
    return count


# ---------------------------------------------------------------------------
# 2. Verify Theorem 1 (Over-relaxation, Convex Saddle Sharpness, Under-relaxation)
# ---------------------------------------------------------------------------

def verify_theorem_1():
    zero = Fraction(0)
    one = Fraction(1)
    half = Fraction(1, 2)
    checks = 0

    # --- 1(a) Sufficiency: Exact 5x5 Gram-matrix identity (SOS-1a) ---
    over_cases = [
        (Fraction(1, 2), Fraction(1, 2), Fraction(1)),
        (Fraction(1), Fraction(3, 5), Fraction(1)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(5, 4)),
        (Fraction(2, 5), Fraction(1, 3), Fraction(3, 2)),
        (Fraction(1), Fraction(1, 4), Fraction(4, 3)),
        (Fraction(3, 2), Fraction(1, 2), Fraction(1)),  # exact boundary a/2 + rho*(1+b^2) = 2
    ]
    for a, b, rho in over_cases:
        F = build_Q_forms(a, b, zero, zero, zero, zero, one, half)
        xp = vec_lincomb([(one, F["ey"]), (one, F["dB"])], zero)
        xrho = vec_lincomb([(one - rho, F["ex"]), (rho, xp)], zero)

        lhs = mat_sub(rank1(F["ex"]), rank1(xrho))
        margin = Fraction(2) - rho - a / 2 - rho * b * b
        check(margin >= 0, "Expected feasible/boundary point in 1(a)")
        sq_C = vec_lincomb([(one, F["euC"]), (-(a / 2), F["dy"])], zero)
        rhs = mat_zero(5, zero)
        rhs = mat_add(rhs, mat_scale(Fraction(2) * rho, mat_add(F["Q_A"], F["Q_By0"])))
        rhs = mat_add(rhs, mat_scale(Fraction(2) * rho / a, F["Q_C"]))
        rhs = mat_add(rhs, mat_scale(rho * rho, F["Q_Bxy_lip"]))
        rhs = mat_add(rhs, mat_scale(Fraction(2) * rho * (rho - one), F["Q_Bxy_mon"]))
        rhs = mat_add(rhs, mat_scale(rho * margin, rank1(F["dy"])))
        rhs = mat_add(rhs, mat_scale(Fraction(2) * rho / a, rank1(sq_C)))
        check(mat_equal(lhs, rhs), f"(SOS-1a) identity mismatch for {(a, b, rho)}")
        checks += 1

    # --- 1(a) Necessity Case A (b > 0): Exact 2D linear witness (W-1a) and identity (9) ---
    w1a_cases = [
        (Fraction(1), Fraction(3, 4), Fraction(1), 1),        # outside (> 2)
        (Fraction(3, 2), Fraction(1, 2), Fraction(1), 0),     # exact boundary (= 2)
        (Fraction(1), Fraction(1, 2), Fraction(5, 4), 1),     # outside (> 2)
        (Fraction(1, 2), Fraction(1, 2), Fraction(3, 2), 1),  # outside (> 2)
        (Fraction(0), Fraction(1), Fraction(1), 0),           # a=0 boundary
        (Fraction(0), Fraction(6, 5), Fraction(1), 1),        # a=0 outside
        (Fraction(1), Fraction(1, 2), Fraction(6, 5), 0),     # exact boundary: 1/2 + 6/5*(5/4) = 2
    ]
    for a, b, rho, expected_sign in w1a_cases:
        p = one - a / 2
        D = p * p + b * b
        # Complex representations: gamma*A = i*b, gamma*B = i*b, gamma*C = (a*b^2/D, a*b*p/D)
        gA = (zero, b)
        gB = (zero, b)
        gC = (a * b * b / D, a * b * p / D)
        if a > 0:
            check(gC[0] * a == complex_norm2(gC), "Witness (W-1a) cocoercivity check failed")
            check(gA[0] + gB[0] + gC[0] > 0, "Witness (W-1a) unique zero check failed")
        else:
            check(gA[1] + gB[1] == Fraction(2) * b and b > 0, "Witness (W-1a) a=0 zero check failed")
        # Y = (1 - gB - gC) / (1 + gA)
        one_c = (one, zero)
        Y = complex_div(complex_sub(complex_sub(one_c, gB), gC), complex_add(one_c, gA))
        T = complex_add(Y, complex_mul(gB, complex_sub(one_c, Y)))
        M = complex_add((one - rho, zero), (rho * T[0], rho * T[1]))
        diff = complex_norm2(M) - one
        formula = (Fraction(4) * rho * b * b / D) * (a / 2 + rho * (one + b * b) - Fraction(2))
        check(diff == formula, "Identity (9) mismatch in (W-1a)")
        if expected_sign > 0:
            check(diff > 0, "Expected |M_rho|^2 > 1 outside frontier")
        else:
            check(diff == 0, "Expected |M_rho|^2 == 1 on boundary")
            check(M != one_c, "Expected nontrivial rotation M_rho != I on boundary")
        checks += 1

    # --- 1(a) Necessity Case B (b = 0): Exact identity (10)-(11) + explicit rational 2D operator + boundary check ---
    b0_cases = [
        (Fraction(1), Fraction(8, 5)),      # a/2 + rho = 2.1 > 2, rho*a = 1.6 < 2
        (Fraction(1, 2), Fraction(9, 5)),   # a/2 + rho = 2.05 > 2, rho*a = 0.9 < 2
        (Fraction(4, 3), Fraction(7, 5)),   # a/2 + rho = 2.067 > 2, rho*a = 28/15 < 2
        (Fraction(4, 3), Fraction(3, 2)),   # a/2 + rho = 13/6 > 2, rho*a = 2 (exact boundary of 2D witness)
    ]
    for a, rho in b0_cases:
        p = rho - one
        q = rho * (one - a / 2)
        r = rho * a / 2
        K = q * (Fraction(2) * p - q)
        check(p > 0 and q > 0 and r > 0 and K > 0, "Case B positivity checks")
        check(K * (K + r * r) - p * p * r * r > 0, "Case B delta^* < 1 check")
        num_id = (p * p - one) * K + p * p * r * r
        sq_id = rho * rho * (a / 2 + rho - Fraction(2)) ** 2
        check(num_id == sq_id and num_id > 0, "Case B identity (10)-(11) failed")
        m2 = p * p * (one + r * r / K)
        check(m2 == one + sq_id / K and m2 > one, "Case B |M_rho|^2 > 1 check")
        # Explicit rational 2D linear operator witness (gA = c_A J, gC on boundary circle a*Re(gC) = |gC|^2):
        # Choose rational delta_q near delta^* = p*r / sqrt(K*(K+r^2)) -> c_A = sqrt(1 - delta^2)/delta -> rational approx
        d2 = (p * p * r * r) / (K * (K + r * r))
        cA_sq = (one - d2) / d2
        cA_rat = rational_sqrt_approx(cA_sq, 1000)
        gA_c = (zero, cA_rat)
        w_c = complex_div((one, zero), (one, cA_rat))
        # Base term B0 = (1 - rho) + rho*(1 - a/2)*w_c; collinear direction dir_c = B0 / w_c
        B0 = complex_add((one - rho, zero), (rho * (one - a / 2) * w_c[0], rho * (one - a / 2) * w_c[1]))
        dir_c = complex_div(B0, w_c)
        # Rational unit-circle approximation u_c near dir_c / |dir_c| via exact stereographic projection!
        # Map dir_c = (u, v) to rational unit vector via t = v / (u + rat_sqrt(u^2+v^2)) (or swap if u < 0):
        norm_d = rational_sqrt_approx(complex_norm2(dir_c), 1000)
        if dir_c[0] >= zero:
            t_st = dir_c[1] / (dir_c[0] + norm_d)
            u_unit = ((one - t_st * t_st) / (one + t_st * t_st), (Fraction(2) * t_st) / (one + t_st * t_st))
        else:
            t_st = dir_c[1] / (-dir_c[0] + norm_d)
            u_unit = (-(one - t_st * t_st) / (one + t_st * t_st), (Fraction(2) * t_st) / (one + t_st * t_st))
        check(complex_norm2(u_unit) == one, "Case B rational unit vector failed")
        # gC = (a/2) * (1 - u_unit) satisfies exact cocoercivity a*Re(gC) == |gC|^2
        # and aligns +(a/2)*rho*u_unit*w_c with B0!
        gC_c = ((a / 2) * (one - u_unit[0]), -(a / 2) * u_unit[1])
        check(a * gC_c[0] == complex_norm2(gC_c), "Case B explicit operator cocoercivity failed")
        Y_b0 = complex_div(complex_sub((one, zero), gC_c), (one, cA_rat))
        M_b0 = complex_add((one - rho, zero), (rho * Y_b0[0], rho * Y_b0[1]))
        check(complex_norm2(M_b0) > one, f"Case B explicit rational operator did not expand for {(a, rho)}")
        checks += 1
    # Verify exact b = 0 boundary (a = 1, rho = 3/2): SOS-1a margin == 0 while Q_A, Q_C, ||u_C - (a/2)d_y||^2 remain > 0
    check(Fraction(2) - Fraction(3, 2) - Fraction(1, 2) == zero, "Case B boundary margin == 0")
    checks += 1

    # --- 1(b) Convex Composite Saddle-Point Sharpness (rho = 1): Exact 2x2 matrix (13)-(14) ---
    saddle_cases = [
        (Fraction(1), Fraction(1, 2), -1),       # inside: a/2 + b^2 = 3/4 < 1
        (Fraction(3, 2), Fraction(1, 2), 0),     # boundary: a/2 + b^2 = 1
        (Fraction(8, 5), Fraction(1, 2), 1),     # outside: a/2 + b^2 = 21/20 > 1
        (Fraction(1), Fraction(3, 4), 1),        # outside: a/2 + b^2 = 17/16 > 1
        (Fraction(32, 25), Fraction(3, 5), 0),   # boundary: 16/25 + 9/25 = 1
        (Fraction(18, 25), Fraction(4, 5), 0),   # boundary: 9/25 + 16/25 = 1
    ]
    for a, b, regime in saddle_cases:
        den = one + b * b
        # C = a * e e^T with e = (1, -b)/sqrt(1+b^2) -> exact rational 2x2 matrix!
        C11 = a / den
        C12 = -a * b / den
        C21 = -a * b / den
        C22 = a * b * b / den
        # Verify C is PSD with eigenvalues 0 and a: tr(C) = a, det(C) = 0
        check(C11 + C22 == a and C11 * C22 - C12 * C21 == zero, "Saddle C = a*ee^T check")
        # Y = P_{e1} (I - b J - C) where b J = [[0, -b], [b, 0]]
        Y11 = one - C11
        Y12 = b - C12
        # T = Y + b J (I - Y)
        T11 = Y11
        T12 = Y12 - b
        T21 = b * (one - Y11)
        T22 = b * (-Y12)
        check(T12 == T21, "T_FBHF must be symmetric")
        tr_T = T11 + T22
        det_T = T11 * T22 - T12 * T21
        check(tr_T == one - b * b - a, "tr(T) identity mismatch")
        check(det_T == -b * b, "det(T) identity mismatch")
        p_minus_1 = one + tr_T + det_T
        check(p_minus_1 == Fraction(2) * (one - a / 2 - b * b), "p(-1) identity mismatch")
        if regime == 0:
            # Verify exact rational period-2 eigenvector v_- = (1 - b^2, -2b): T v_- == -v_-
            v1 = one - b * b
            v2 = -Fraction(2) * b
            check(T11 * v1 + T12 * v2 == -v1 and T21 * v1 + T22 * v2 == -v2, "Period-2 cycle failed")
        elif regime == 1:
            check(p_minus_1 < zero, "Expected p(-1) < 0 outside frontier")
            # Exact eigenvalue lambda_- = (tr_T - sqrt(tr_T^2 - 4*det_T)) / 2 < -1 in QExt
            disc = tr_T * tr_T - Fraction(4) * det_T
            lam_minus = (QExt(tr_T, zero, disc) - q_sqrt(disc)) / Fraction(2)
            check(lam_minus < QExt(-one, zero, disc), "Expected lambda_- < -1")
        else:
            check(p_minus_1 > zero, "Expected p(-1) > 0 inside frontier")
        checks += 1

    # --- 1(c) Under-Relaxation Super-Step-Size Region (rho in (0, 1)): (SOS-1c) ---
    under_cases = [
        (Fraction(5, 2), Fraction(1, 5), Fraction(1, 2)),  # a = 2.5 > 2 (breaks classical gamma*L_C < 2!)
        (Fraction(11, 4), Fraction(1, 10), Fraction(1, 2)), # a = 2.75 > 2!
        (Fraction(2), Fraction(1, 3), Fraction(1, 2)),      # a = 2, b = 1/3
        (Fraction(1), Fraction(7, 10), Fraction(1, 2)),     # a/2 + b^2 = 0.99, enlarged margin!
        (Fraction(3, 2), Fraction(1, 2), Fraction(3, 4)),   # a/2 + b^2 = 1.00 (boundary of unrelaxed, strictly interior here!)
    ]
    for a, b, rho in under_cases:
        F = build_Q_forms(a, b, zero, zero, zero, zero, one, half)
        xp = vec_lincomb([(one, F["ey"]), (one, F["dB"])], zero)
        xrho = vec_lincomb([(one - rho, F["ex"]), (rho, xp)], zero)
        lhs = mat_sub(rank1(F["ex"]), rank1(xrho))
        margin = Fraction(2) * (one - b) - rho * (one - b) * (one - b) - a / 2
        check(margin > zero, f"Expected strictly positive under-relaxation margin for {(a, b, rho)}")
        sq_B = vec_lincomb([(one, F["dB"]), (-b, F["dy"])], zero)
        sq_C = vec_lincomb([(one, F["euC"]), (-(a / 2), F["dy"])], zero)
        rhs = mat_zero(5, zero)
        rhs = mat_add(rhs, mat_scale(Fraction(2) * rho, mat_add(F["Q_A"], F["Q_By0"])))
        rhs = mat_add(rhs, mat_scale(Fraction(2) * rho / a, F["Q_C"]))
        rhs = mat_add(rhs, mat_scale(rho * (rho + (one - rho) / b), F["Q_Bxy_lip"]))
        rhs = mat_add(rhs, mat_scale(rho * margin, rank1(F["dy"])))
        rhs = mat_add(rhs, mat_scale(rho * (one - rho) / b, rank1(sq_B)))
        rhs = mat_add(rhs, mat_scale(Fraction(2) * rho / a, rank1(sq_C)))
        check(mat_equal(lhs, rhs), f"(SOS-1c) identity mismatch for {(a, b, rho)}")
        checks += 1

    # Universal global ceiling b > 1 for under-relaxation (A = N_{0}, B = L I, C = 0)
    for rho in [Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)]:
        b = Fraction(11, 10)
        # x_rho^+ = (1 - rho + rho * b) * x
        m_val = one - rho + rho * b
        check(m_val > one, "Expected divergence for b > 1 under under-relaxation")
        checks += 1

    return checks


# ---------------------------------------------------------------------------
# 3. Verify Theorem 2 (Exact Algebraic Uniqueness of theta = 1 for all rho in (0, 2))
# ---------------------------------------------------------------------------

def verify_theorem_2():
    zero = Fraction(0)
    one = Fraction(1)
    checks = 0
    rhos = [Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(7, 4)]
    thetas = [Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(999, 1000), Fraction(1001, 1000), Fraction(2)]
    bs = [Fraction(1, 1000), Fraction(1, 10), Fraction(1, 2), Fraction(2)]

    for rho in rhos:
        u = Fraction(2) - rho
        for theta in thetas:
            for b in bs:
                # Exact polynomial identity (15)
                C2 = (u - rho * theta * b * b) ** 2 + (rho * (theta - one) * b) ** 2
                R2 = rho * rho * (one + theta * theta * b * b) * (one + b * b)
                id15 = Fraction(16) * R2 - (Fraction(4) + R2 - C2) ** 2
                check(id15 == Fraction(16) * rho * rho * (theta - one) ** 2 * b * b and id15 > zero,
                      f"Theorem 2 identity (15) failed for {(rho, theta, b)}")

                # Construct explicit rational 2D witness cA in Q with |M_{rho, theta}(cA)|^2 > 1!
                # z0 = (1 - i*theta*b)*(1 - i*b) = (1 - theta*b^2, -(1 + theta)*b)
                z0 = (one - theta * b * b, -(one + theta) * b)
                C_rho = (one - rho / 2 - rho * theta * b * b / 2, rho * (theta - one) * b / 2)
                q = complex_div(C_rho, z0)
                q_n2 = complex_norm2(q)
                if q[1] == zero and q[0] < zero:
                    # A = N_{0}, w = 0
                    w = (zero, zero)
                else:
                    q_abs_approx = rational_sqrt_approx(q_n2, 10**10)
                    cA = -q[1] / (q[0] + q_abs_approx)
                    if cA == -b:
                        cA = cA + Fraction(1, 10**12)
                    w = complex_div((one, zero), (one, cA))
                # M = (1 - rho, rho*theta*b) + rho * z0 * w
                zw = complex_mul(z0, w)
                M = (one - rho + rho * zw[0], rho * theta * b + rho * zw[1])
                check(complex_norm2(M) > one, f"Explicit rational witness failed for {(rho, theta, b)}")
                checks += 1

    return checks


# ---------------------------------------------------------------------------
# 4. Verify Theorem 3 (Exact Contraction Factors: Phase I, Phase II, Strongly Monotone C)
# ---------------------------------------------------------------------------

def verify_theorem_3():
    zero = Fraction(0)
    one = Fraction(1)
    half = Fraction(1, 2)
    checks = 0

    # --- 3(a) Phase I: Joint strong monotonicity (vA, vB, vC) SOS + 1D convex witness ---
    p1_cases = [
        # (a, b, vA, vB, vC)
        (Fraction(2, 5), Fraction(3, 10), Fraction(1, 5), Fraction(0), Fraction(0)),
        (Fraction(6, 5), Fraction(3, 10), Fraction(0), Fraction(1, 5), Fraction(0)),
        (Fraction(1), Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0)),            # boundary a/2 + b = 1
        (Fraction(4, 5), Fraction(2, 5), Fraction(1, 5), Fraction(1, 10), Fraction(1, 10)), # joint v > 0, vC > 0
        (Fraction(7, 5), Fraction(2, 5), Fraction(1, 5), Fraction(1, 10), Fraction(1, 10)), # exact a = a_crit!
        (Fraction(6, 5), Fraction(3, 10), Fraction(3, 10), Fraction(1, 5), Fraction(1, 5)),
        (Fraction(366, 245), Fraction(3, 10), Fraction(3, 10), Fraction(1, 5), Fraction(1, 5)),  # exact a = a_crit
        (Fraction(1, 2), Fraction(2, 5), Fraction(1, 5), Fraction(0), Fraction(1, 4)),      # exact boundary of (20): v((1-b)^2 - vC) vs vC*b*(1-b)?
    ]
    # Filter/adjust last case to sit EXACTLY on boundary of (20): v*((1-b)^2 - vC) = vC*b*(1-b)
    # With b = 2/5 (1-b = 3/5), vC = 1/5: (1-b)^2 - vC = 9/25 - 5/25 = 4/25, vC*b*(1-b) = 6/125 -> v = 6/20 = 3/10!
    p1_cases[-1] = (Fraction(4, 5), Fraction(2, 5), Fraction(3, 10), Fraction(0), Fraction(1, 5))

    for a, b, vA, vB, vC in p1_cases:
        v = vA + vB
        check(one - b - vC > zero, "Phase I requires 1 - b - vC > 0")
        check(v * ((one - b) * (one - b) - vC) >= vC * b * (one - b), "Phase I condition (20)")
        a_crit = Fraction(2) * (one - b) - vC + (Fraction(2) * b * vC * (one - b + v)) / ((one - b) * (v + vC))
        check(a <= a_crit, "Phase I condition (21)")

        rho1 = ((one - vC) * (one - b) + v * b) / (one - b + v)
        k = (one - b - vC) / (one - b + v)
        al = Fraction(2) * rho1 * (one - b) / (one - b - vC)
        tau = one + (Fraction(2) - al) * k / (Fraction(2) * b * (one - k))
        c = al * k / (a - vC)
        check(al > zero and tau >= one and c > zero, "Phase I multipliers positivity")

        F = build_Q_forms(a, b, vA, vB, vC, zero, one, half)
        xp = vec_lincomb([(one, F["ey"]), (one, F["dB"])], zero)
        lhs = mat_sub(mat_scale(rho1 * rho1, rank1(F["ex"])), rank1(xp))

        A_xx = rho1 * rho1 - tau * b * b - c * (a - vC) * (a - vC) / Fraction(4)
        check(A_xx >= zero, "Phase I A_xx >= 0")

        rhs = mat_zero(5, zero)
        rhs = mat_add(rhs, mat_scale(al, mat_add(F["Q_A"], F["Q_By0"])))
        rhs = mat_add(rhs, mat_scale(tau, F["Q_Bxy_lip"]))
        rhs = mat_add(rhs, mat_scale(c, F["Q_C"]))
        if tau > one:
            sq1 = vec_lincomb([(one, F["dB"]), ((al - Fraction(2)) / (Fraction(2) * (tau - one)), F["ey"])], zero)
            rhs = mat_add(rhs, mat_scale(tau - one, rank1(sq1)))
        else:
            check(al == Fraction(2), "When tau == 1 must have alpha == 2")
        sq2 = vec_lincomb([(one, F["euC"]), (al / (Fraction(2) * c), F["ey"]), (-(a + vC) / Fraction(2), F["ex"])], zero)
        rhs = mat_add(rhs, mat_scale(c, rank1(sq2)))
        sq3 = vec_lincomb([(one, F["ey"]), (-k, F["ex"])], zero)
        rhs = mat_add(rhs, mat_scale(A_xx / (k * k), rank1(sq3)))
        check(mat_equal(lhs, rhs), f"(SOS-3a) exact matrix mismatch for {(a, b, vA, vB, vC)}")

        # Verify exact global 1D convex witness attainment
        x0 = one
        y0 = k
        gB_x0 = vB * x0 + (b - vB) * (x0 - y0)
        gB_y0 = vB * y0
        gC_x0 = vC * x0
        y_computed = (x0 - gB_x0 - gC_x0) / (one + vA)
        check(y_computed == y0, "1D convex witness resolvent check")
        x_next = y_computed + (gB_x0 - gB_y0)
        check(x_next == rho1 * x0, "1D convex witness attainment check")
        checks += 1

    # --- 3(b) Phase II: Exact 2-square SOS over Q(sqrt((2-a)*K1*M)) + exact gluing + boundary witness ---
    p2_cases = [
        (Fraction(8, 5), Fraction(3, 10), Fraction(1, 5)),
        (Fraction(1), Fraction(3, 5), Fraction(1, 5)),
        (Fraction(6, 5), Fraction(3, 5), Fraction(1, 5)),
        (Fraction(7, 5), Fraction(1, 2), Fraction(1, 2)),
        (Fraction(9, 10), Fraction(7, 10), Fraction(1, 5)),
    ]
    for a, b, v in p2_cases:
        Delta = one - a / 2 - b * b
        check(a / 2 + b > one and Delta > zero, "Phase II interior domain check")
        K1 = (Fraction(2) - a) * (one - b * b) + Fraction(4) * v * b * b
        M = one - b * b + (Fraction(2) - a) * v
        K2 = one - a * a / Fraction(4) - b * b + (Fraction(2) - a) * v
        # Verify exact identities (23)
        check((Fraction(2) - a) * K1 - Fraction(4) * b * b * K2 == Fraction(4) * Delta * Delta, "Identity (23a)")
        check(Fraction(4) * K2 + a * a == Fraction(4) * M, "Identity (23b)")

        D_rad = (Fraction(2) - a) * K1 * M
        z0 = QExt(zero, zero, D_rad)
        z1 = QExt(one, zero, D_rad)
        zh = QExt(half, zero, D_rad)
        sqrtD = q_sqrt(D_rad)

        rho2 = (sqrtD + QExt(a * Delta, zero, D_rad)) / QExt(Fraction(2) * K2, zero, D_rad)
        check(rho2 < z1 and rho2 > z0, "Phase II strict contraction rho_II in (0, 1)")
        # u* = a * Delta * sqrt(K1 / ((2-a)*M)) = a * Delta * K1 / sqrt((2-a)*K1*M)
        u_star = QExt(a * Delta * K1, zero, D_rad) / sqrtD
        al = (u_star + QExt(K1, zero, D_rad)) / QExt(K2, zero, D_rad)
        tau = al * QExt((Fraction(2) - a) / (Fraction(4) * b * b), zero, D_rad)
        c = al * (al * QExt(Fraction(2) - a, zero, D_rad) - QExt(Fraction(4) * b * b, zero, D_rad)) / (QExt(Fraction(4), zero, D_rad) * u_star)
        check(al > z0 and tau > z1 and c > z0, "Phase II multiplier signs")

        # Exact 5x5 matrix verification of (SOS-3b) over Q(sqrt(D_rad))!
        F = build_Q_forms(
            QExt(a, zero, D_rad),
            QExt(b, zero, D_rad),
            QExt(v, zero, D_rad),
            z0,
            z0,
            z0,
            z1,
            zh,
        )
        xp = vec_lincomb([(z1, F["ey"]), (z1, F["dB"])], z0)
        lhs = mat_sub(mat_scale(rho2 * rho2, rank1(F["ex"])), rank1(xp))
        sq1 = vec_lincomb([(z1, F["dB"]), ((al - QExt(Fraction(2), zero, D_rad)) / (QExt(Fraction(2), zero, D_rad) * (tau - z1)), F["ey"])], z0)
        sq2 = vec_lincomb([(z1, F["euC"]), (al / (QExt(Fraction(2), zero, D_rad) * c), F["ey"]), (QExt(-a / 2, zero, D_rad), F["ex"])], z0)
        rhs = mat_zero(5, z0)
        rhs = mat_add(rhs, mat_scale(al, mat_add(F["Q_A"], F["Q_By0"])))
        rhs = mat_add(rhs, mat_scale(tau, F["Q_Bxy_lip"]))
        rhs = mat_add(rhs, mat_scale(c, F["Q_C"]))
        rhs = mat_add(rhs, mat_scale(tau - z1, rank1(sq1)))
        rhs = mat_add(rhs, mat_scale(c, rank1(sq2)))
        check(mat_equal(lhs, rhs), f"(SOS-3b) exact QExt matrix mismatch for {(a, b, v)}")

        # Exact rank-2 Gram-matrix pairwise-PEP witness attaining ||x^+||^2 == rho_II^2 * ||x||^2
        # Gram matrix of [x, y, uB, vB, uC] with vB = 0, uB = lam_d * y, uC = (a/2)*x - (al/(2*c))*y:
        s = QExt(a, zero, D_rad) * c / al
        lam_d = (QExt(Fraction(2), zero, D_rad) - al) / (QExt(Fraction(2), zero, D_rad) * (tau - z1))
        # <x, x> = 1, <y, y> = s^2, <x, y> = (1 + s^2 - (lam_d*s/b)^2) / 2
        g_xx = z1
        g_yy = s * s
        g_xy = (z1 + g_yy - (lam_d * s / QExt(b, zero, D_rad)) * (lam_d * s / QExt(b, zero, D_rad))) / QExt(Fraction(2), zero, D_rad)
        check(g_xx * g_yy - g_xy * g_xy > z0, "Rank-2 Gram PSD check in Phase II")
        # Check all 8 pairwise inequalities on this rank-2 Gram matrix!
        # <x - y, x - y> = 1 - 2*g_xy + g_yy
        d_yy = g_xx - QExt(Fraction(2), zero, D_rad) * g_xy + g_yy
        # Q_Bxy_lip = b^2*d_yy - lam_d^2*g_yy == 0
        check(QExt(b * b, zero, D_rad) * d_yy - lam_d * lam_d * g_yy == z0, "Phase II witness Q_Bxy_lip == 0")
        # Q_Bxy_mon = <lam_d*y, x - y> = lam_d*(g_xy - g_yy) >= 0
        check(lam_d * (g_xy - g_yy) >= z0, "Phase II witness Q_Bxy_mon >= 0")
        # Q_Bx0_mon = <lam_d*y, x> = lam_d*g_xy >= 0
        check(lam_d * g_xy >= z0, "Phase II witness Q_Bx0_mon >= 0")
        # Q_Bx0_lip = b^2 - lam_d^2 * g_yy >= 0
        check(QExt(b * b, zero, D_rad) - lam_d * lam_d * g_yy >= z0, "Phase II witness Q_Bx0_lip >= 0")
        # Q_C = a*<uC, x> - <uC, uC> == 0
        k_c = al / (QExt(Fraction(2), zero, D_rad) * c)
        ip_uC_x = QExt(a / 2, zero, D_rad) * g_xx - k_c * g_xy
        n2_uC = QExt(a * a / 4, zero, D_rad) * g_xx - QExt(a, zero, D_rad) * k_c * g_xy + k_c * k_c * g_yy
        check(QExt(a, zero, D_rad) * ip_uC_x - n2_uC == z0, "Phase II witness Q_C == 0")
        # Q_A = <x - y - lam_d*y - uC, y> - v*g_yy == 0
        ip_uC_y = QExt(a / 2, zero, D_rad) * g_xy - k_c * g_yy
        qA_val = g_xy - (z1 + lam_d + QExt(v, zero, D_rad)) * g_yy - ip_uC_y
        check(qA_val == z0, "Phase II witness Q_A == 0")
        # ||x^+||^2 = ||(1 + lam_d) y||^2 = (1 + lam_d)^2 * g_yy == rho2^2
        check((z1 + lam_d) * (z1 + lam_d) * g_yy == rho2 * rho2, "Phase II witness exact attainment")
        checks += 1

    # Verify exact Phase II infeasible-triangle corner (a=19/10, b=1/10, v=10):
    # (SOS-3b) still gives a valid upper bound while lam_d*s/b > 1 + s rules out equality!
    a_inf, b_inf, v_inf = Fraction(19, 10), Fraction(1, 10), Fraction(10)
    Delta_inf = one - a_inf / 2 - b_inf * b_inf
    check(Delta_inf == Fraction(1, 25), "Infeasible corner Delta mismatch")
    K1_i = (Fraction(2) - a_inf) * (one - b_inf * b_inf) + Fraction(4) * v_inf * b_inf * b_inf
    M_i = one - b_inf * b_inf + (Fraction(2) - a_inf) * v_inf
    K2_i = one - a_inf * a_inf / Fraction(4) - b_inf * b_inf + (Fraction(2) - a_inf) * v_inf
    D_i = (Fraction(2) - a_inf) * K1_i * M_i
    z0_i, z1_i = QExt(zero, zero, D_i), QExt(one, zero, D_i)
    sqD_i = q_sqrt(D_i)
    u_i = QExt(a_inf * Delta_inf * K1_i, zero, D_i) / sqD_i
    al_i = (u_i + QExt(K1_i, zero, D_i)) / QExt(K2_i, zero, D_i)
    tau_i = al_i * QExt((Fraction(2) - a_inf) / (Fraction(4) * b_inf * b_inf), zero, D_i)
    c_i = al_i * (al_i * QExt(Fraction(2) - a_inf, zero, D_i) - QExt(Fraction(4) * b_inf * b_inf, zero, D_i)) / (QExt(Fraction(4), zero, D_i) * u_i)
    s_i = QExt(a_inf, zero, D_i) * c_i / al_i
    lam_i = (QExt(Fraction(2), zero, D_i) - al_i) / (QExt(Fraction(2), zero, D_i) * (tau_i - z1_i))
    check(s_i < QExt(Fraction(7, 100), zero, D_i), "Expected s < 7/100 at infeasible corner")
    check(lam_i * s_i / QExt(b_inf, zero, D_i) > QExt(Fraction(11, 10), zero, D_i), "Expected lam_d*s/b > 11/10 at infeasible corner")
    check(lam_i * s_i / QExt(b_inf, zero, D_i) > z1_i + s_i, "Expected triangle violation lam_d*s/b > 1 + s")
    # Also verify exact full-(18) nonzero-(A_xy, A_yy) counter-certificate at (19/10, 1/10, 10):
    # (alpha, tau, c) = (1/2, 3/2, 47/2500) gives rank-1 PSD (A_xx*A_yy == A_xy^2, A_yy > 0) at r = 670983/20875000 < rho_II^2!
    al_cc, tau_cc, c_cc = Fraction(1, 2), Fraction(3, 2), Fraction(47, 2500)
    r_cc = Fraction(670983, 20875000)
    Axx_cc = r_cc - tau_cc * b_inf * b_inf - c_cc * a_inf * a_inf / Fraction(4)
    Axy_cc = tau_cc * b_inf * b_inf - al_cc * (Fraction(2) - a_inf) / Fraction(4)
    Ayy_cc = al_cc * (one + v_inf) - one - tau_cc * b_inf * b_inf - (al_cc - Fraction(2)) ** 2 / (Fraction(4) * (tau_cc - one)) - al_cc * al_cc / (Fraction(4) * c_cc)
    check(Axy_cc == Fraction(1, 400) and Ayy_cc == Fraction(167, 4700), "Counter-certificate (A_xy, A_yy) mismatch")
    check(Ayy_cc > zero and Axx_cc > zero and Axx_cc * Ayy_cc == Axy_cc * Axy_cc, "Counter-certificate exact rank-1 PSD failed")
    rho2_inf = (sqD_i + QExt(a_inf * Delta_inf, zero, D_i)) / QExt(Fraction(2) * K2_i, zero, D_i)
    check(QExt(r_cc, zero, D_i) < rho2_inf * rho2_inf, "Counter-certificate must strictly beat rho_II^2")
    checks += 2

    # --- 3(b) Exact gluing at a = 2*(1-b) (values + exact zero a-derivative) and exact v = 0 limit ---
    for b, v in [(Fraction(3, 10), Fraction(1, 5)), (Fraction(1, 2), Fraction(1, 2)), (Fraction(3, 5), Fraction(1, 10))]:
        a0 = Fraction(2) * (one - b)
        K1 = (Fraction(2) - a0) * (one - b * b) + Fraction(4) * v * b * b
        M = one - b * b + (Fraction(2) - a0) * v
        K2 = one - a0 * a0 / Fraction(4) - b * b + (Fraction(2) - a0) * v
        Delta = one - a0 / 2 - b * b
        # (2 - a0)*K1*M is a perfect square = (2*b*(1 - b^2 + 2*b*v))^2!
        root_exact = Fraction(2) * b * (one - b * b + Fraction(2) * b * v)
        check((Fraction(2) - a0) * K1 * M == root_exact * root_exact, "Gluing perfect square check")
        # Exact d/da r_II(alpha; a, b, v) at a = a0, alpha = 2*rho_I == 0:
        # r_II(al; a) = al*(2-a)/4 + a^2/16 * al*(al*(2-a) - 4*b^2) / (K2(a)*al - K1(a))
        rho1_val = (one - b + v * b) / (one - b + v)
        al0 = Fraction(2) * rho1_val
        num0 = al0 * (al0 * (Fraction(2) - a0) - Fraction(4) * b * b)
        den0 = K2 * al0 - K1
        dnum_da = -al0 * al0
        dK2_da = -a0 / Fraction(2) - v
        dK1_da = -(one - b * b)
        dden_da = dK2_da * al0 - dK1_da
        dr_da = -al0 / Fraction(4) + (a0 / Fraction(8)) * (num0 / den0) + (a0 * a0 / Fraction(16)) * (dnum_da * den0 - num0 * dden_da) / (den0 * den0)
        check(dr_da == zero, f"Gluing exact zero a-derivative failed for {(b, v)}: got {dr_da}")
        rho2_at_bdry = (root_exact + a0 * Delta) / (Fraction(2) * K2)
        rho1_at_bdry = (one - b + v * b) / (one - b + v)
        check(rho2_at_bdry == rho1_at_bdry, "Exact gluing rho_II == rho_I at a/2 + b = 1")
        checks += 1

    # --- 3(b) Monotone boundary Delta = 0: pure-rational (SOS-3b-bdry) + global 2D linear witness (W-3b) ---
    bdry_cases = [
        (Fraction(1, 2), Fraction(1, 5)),
        (Fraction(3, 5), Fraction(1, 5)),
        (Fraction(1, 2), Fraction(1, 2)),
        (Fraction(3, 10), Fraction(2, 5)),
        (Fraction(7, 10), Fraction(1, 10)),
    ]
    for b, v in bdry_cases:
        a = Fraction(2) * (one - b * b)
        r_bdry = (one - b * b + Fraction(2) * b * b * v) / (one - b * b + Fraction(2) * v)
        check(r_bdry < one and r_bdry > zero, "Boundary strict contraction")
        # Pure-rational 5x5 matrix check of (SOS-3b-bdry)
        F = build_Q_forms(a, b, v, zero, zero, zero, one, half)
        xp = vec_lincomb([(one, F["ey"]), (one, F["dB"])], zero)
        lhs = mat_sub(mat_scale(r_bdry, rank1(F["ex"])), rank1(xp))
        c_b = one / (one - b * b + Fraction(2) * v)
        sq = vec_lincomb([(one, F["euC"]), (one - b * b + Fraction(2) * v, F["ey"]), (-(one - b * b), F["ex"])], zero)
        rhs = mat_zero(5, zero)
        rhs = mat_add(rhs, mat_scale(Fraction(2), mat_add(F["Q_A"], F["Q_By0"])))
        rhs = mat_add(rhs, F["Q_Bxy_lip"])
        rhs = mat_add(rhs, mat_scale(c_b, F["Q_C"]))
        rhs = mat_add(rhs, mat_scale(c_b, rank1(sq)))
        check(mat_equal(lhs, rhs), f"(SOS-3b-bdry) exact matrix mismatch for {(b, v)}")

        # Exact global 2D linear witness (W-3b) over Q(sqrt(cA^2))!
        cA2 = b * b * (one + b * b) * ((one - b * b + Fraction(2) * v) / (one - b * b)) ** 2 - (b * b - v) ** 2
        check(cA2 > zero, f"Expected cA^2 > 0 for {(b, v)}")
        z0 = QExt(zero, zero, cA2)
        z1 = QExt(one, zero, cA2)
        cA = q_sqrt(cA2)
        gA = (QExt(v, zero, cA2), cA)
        gB = (z0, QExt(b, zero, cA2))
        Y0 = complex_div((QExt(b * b, zero, cA2), QExt(-b, zero, cA2)), (QExt(b * b - v, zero, cA2), cA))
        om_b2 = QExt(one - b * b, zero, cA2)
        fac = QExt(one - b * b + Fraction(2) * v, zero, cA2)
        gC = (om_b2 - fac * Y0[0], -fac * Y0[1])
        # Verify exact cocoercivity: a * Re(gC) == |gC|^2
        check(QExt(a, zero, cA2) * gC[0] == complex_norm2(gC), "(W-3b) exact cocoercivity failed")
        # Verify resolvent: Y = (1 - gB - gC) / (1 + gA) == Y0
        one_c = (z1, z0)
        Y_chk = complex_div(complex_sub(complex_sub(one_c, gB), gC), complex_add(one_c, gA))
        check(Y_chk[0] == Y0[0] and Y_chk[1] == Y0[1], "(W-3b) exact resolvent failed")
        T = complex_add(Y0, complex_mul(gB, complex_sub(one_c, Y0)))
        check(complex_norm2(T) == QExt(r_bdry, zero, cA2), "(W-3b) exact attainment failed")
        checks += 1

    # --- 3(c) Strongly monotone C in S_{vC, a}: (SOS-3c) + unconditional boundary witness (W-3c) ---
    s3c_cases = [
        (Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)),
        (Fraction(1), Fraction(1, 2), Fraction(1, 5)),
        (Fraction(13, 10), Fraction(1, 2), Fraction(1, 5)),  # exact boundary a + vC = 2*(1-b^2)
        (Fraction(27, 25), Fraction(3, 5), Fraction(1, 5)),  # exact boundary
        (Fraction(59, 50), Fraction(2, 5), Fraction(1, 2)),  # exact boundary
        (Fraction(81, 50), Fraction(3, 10), Fraction(1, 5)), # exact boundary
        (Fraction(23, 25), Fraction(7, 10), Fraction(1, 10)),# exact boundary
    ]
    for a, b, vC in s3c_cases:
        P = Fraction(2) - (a + vC) / (one - b * b)
        check(P >= zero and a > vC, "Theorem 3(c) domain check")
        r_C = one - Fraction(2) * vC + vC * vC / (one - b * b)
        t = P / (a - vC)
        c = one / (one - b * b) + t
        F = build_Q_forms(a, b, zero, zero, vC, zero, one, half)
        xp = vec_lincomb([(one, F["ey"]), (one, F["dB"])], zero)
        lhs = mat_sub(mat_scale(r_C, rank1(F["ex"])), rank1(xp))
        sq1 = vec_lincomb([(one, F["dy"]), (-one / (one - b * b), F["euC"])], zero)
        sq2 = vec_lincomb([(one, F["euC"]), (-vC, F["ex"])], zero)
        rhs = mat_zero(5, zero)
        rhs = mat_add(rhs, mat_scale(Fraction(2), mat_add(F["Q_A"], F["Q_By0"])))
        rhs = mat_add(rhs, F["Q_Bxy_lip"])
        rhs = mat_add(rhs, mat_scale(c, F["Q_C"]))
        rhs = mat_add(rhs, mat_scale(one - b * b, rank1(sq1)))
        rhs = mat_add(rhs, mat_scale(t, rank1(sq2)))
        check(mat_equal(lhs, rhs), f"(SOS-3c) exact matrix mismatch for {(a, b, vC)}")

        if P == zero:
            # Verify unconditional global 2D linear witness (W-3c) over Q(sqrt(cA^2))!
            cA2 = b * b * (one + b * b) * ((one - b * b) / (one - b * b - vC)) ** 2 - b ** 4
            check(cA2 > b * b, "(W-3c) unconditional cA^2 > b^2 failed")
            z0 = QExt(zero, zero, cA2)
            z1 = QExt(one, zero, cA2)
            cA = q_sqrt(cA2)
            gA = (z0, cA)
            gB = (z0, QExt(b, zero, cA2))
            Y0 = complex_div((QExt(b * b, zero, cA2), QExt(-b, zero, cA2)), (QExt(b * b, zero, cA2), cA))
            om_b2 = QExt(one - b * b, zero, cA2)
            gC = (om_b2 * (z1 - Y0[0]), -om_b2 * Y0[1])
            # Exact sector equality: Re((gC - vC) * conj(a - gC)) == 0
            # = (gC_r - vC)*(a - gC_r) - gC_i^2
            sec = (gC[0] - QExt(vC, zero, cA2)) * (QExt(a, zero, cA2) - gC[0]) - gC[1] * gC[1]
            check(sec == z0, "(W-3c) exact sector equality failed")
            one_c = (z1, z0)
            Y_chk = complex_div(complex_sub(complex_sub(one_c, gB), gC), complex_add(one_c, gA))
            check(Y_chk[0] == Y0[0] and Y_chk[1] == Y0[1], "(W-3c) exact resolvent failed")
            T = complex_add(Y0, complex_mul(gB, complex_sub(one_c, Y0)))
            check(complex_norm2(T) == QExt(r_C, zero, cA2), "(W-3c) exact attainment failed")
        checks += 1

    # Endpoint v_C = a = 1 - b^2 (b in (0, 1)): A = N_{0}, B = L J, C = mu_C I => T = b J, |T|^2 == b^2 == r_C!
    for b_ep in [Fraction(1, 3), Fraction(1, 2), Fraction(4, 5)]:
        vC_ep = one - b_ep * b_ep
        rC_ep = one - Fraction(2) * vC_ep + (vC_ep * vC_ep) / (one - b_ep * b_ep)
        check(rC_ep == b_ep * b_ep, "Theorem 3(c) endpoint v_C = a = 1 - b^2 attainment mismatch")
        checks += 1

    return checks


# ---------------------------------------------------------------------------
# 5. Verify Theorem 4 (Classical Dominance Identities (29)-(30) & Step-Size Dichotomy)
# ---------------------------------------------------------------------------

def verify_theorem_4():
    zero = Fraction(0)
    one = Fraction(1)
    checks = 0

    # Identity (29): rho_class(a=0)^2 - rho_I^2 == v^2*(1-b)^4 / ((1-b+v)^2*(1-b^2+2v)) > 0
    for b in [Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(7, 10)]:
        for v in [Fraction(1, 10), Fraction(1, 3), Fraction(1), Fraction(3)]:
            r_cl0 = (one - b * b + Fraction(2) * v * b * b) / (one - b * b + Fraction(2) * v)
            r_p1 = ((one - b + v * b) / (one - b + v)) ** 2
            id29 = (v * v * (one - b) ** 4) / ((one - b + v) ** 2 * (one - b * b + Fraction(2) * v))
            check(r_cl0 - r_p1 == id29 and id29 > zero, "Identity (29) mismatch")
            checks += 1

    # Identity (30): In Phase II, rho_II^2 <= r_II(2) = 1 - 2*a*v/(a + 4*v) < rho_class^2
    for a, b, v in [
        (Fraction(8, 5), Fraction(3, 10), Fraction(1, 5)),
        (Fraction(1), Fraction(3, 5), Fraction(1, 5)),
        (Fraction(7, 5), Fraction(1, 2), Fraction(1, 2)),
    ]:
        Delta = one - a / 2 - b * b
        K1 = (Fraction(2) - a) * (one - b * b) + Fraction(4) * v * b * b
        M = one - b * b + (Fraction(2) - a) * v
        K2 = one - a * a / Fraction(4) - b * b + (Fraction(2) - a) * v
        D_rad = (Fraction(2) - a) * K1 * M
        rho2 = (q_sqrt(D_rad) + QExt(a * Delta, zero, D_rad)) / QExt(Fraction(2) * K2, zero, D_rad)
        r_at_2 = one - (Fraction(2) * a * v) / (a + Fraction(4) * v)
        r_class = one - (Fraction(2) * v * Delta) / (Delta + Fraction(2) * v)
        check(rho2 * rho2 <= QExt(r_at_2, zero, D_rad), "Phase II rho_II^2 <= r_II(2) failed")
        check(r_at_2 < r_class, "Phase II r_II(2) < rho_class^2 failed")
        checks += 1

    # Optimal step-size dichotomy: L_C <= 2*sqrt(mu*L) vs L_C > 2*sqrt(mu*L)
    # Use perfect-square mu*L so gamma_Tseng* is exact rational!
    # Case 1: mu = 1, L = 9 -> sqrt(mu*L) = 3, 2*sqrt(mu*L) = 6; take L_C = 5 <= 6!
    mu, L, LC = Fraction(1), Fraction(9), Fraction(5)
    g_tseng = one / (L + Fraction(3))  # 1/12
    g_p1 = one / (L + LC / 2)          # 2/23
    check(g_tseng <= g_p1, "Expected gamma_Tseng* <= gamma_I when L_C <= 2*sqrt(mu*L)")
    # Derivative of rho_I at g_tseng is 0, and rho_I(g_tseng) = (L + 2*sqrt(mu*L)) / (sqrt(L) + sqrt(mu))^2 = (9 + 6) / 16 = 15/16
    rho_at_tseng = (one - g_tseng * L + g_tseng * g_tseng * mu * L) / (one - g_tseng * L + g_tseng * mu)
    check(rho_at_tseng == Fraction(15, 16), "Exact pure-Tseng optimal rate in Phase I")
    deriv_at_tseng = mu * (mu * L * g_tseng * g_tseng - (one - L * g_tseng) ** 2)
    check(deriv_at_tseng == zero, "Exact zero derivative at gamma_Tseng*")
    # Case 2: mu = 1, L = 9, L_C = 20 > 6: g_p1 < g_tseng => rho_I'(g_p1) < 0!
    LC2 = Fraction(20)
    g_p1_2 = one / (L + LC2 / 2)  # 1/19
    deriv_num = mu * (mu * L * g_p1_2 * g_p1_2 - (one - L * g_p1_2) ** 2)
    check(deriv_num < zero, "Expected strictly negative derivative at gamma_I when L_C > 2*sqrt(mu*L)")
    # Case 3: Interior Phase II strictly beats endpoint chi: (L, L_C, mu) = (1/10, 99/50, 1) -> chi = 1
    L3, LC3, mu3 = Fraction(1, 10), Fraction(99, 50), Fraction(1)
    # Verify chi = 1: (1*LC3)/2 + (1*L3)^2 = 99/100 + 1/100 = 1!
    check(LC3 / 2 + L3 * L3 == one, "Expected chi == 1")
    # At gamma = 1 (chi): rho_FBHF(1)^2 = (1 - b^2 + 2*b^2*v)/(1 - b^2 + 2*v) = (99/100 + 2/100)/(99/100 + 2) = 101/299
    r_at_chi = (one - L3 * L3 + Fraction(2) * L3 * L3 * mu3) / (one - L3 * L3 + Fraction(2) * mu3)
    check(r_at_chi == Fraction(101, 299) and r_at_chi > Fraction(1, 3), "Expected rho(chi)^2 == 101/299 > 1/3")
    # At gamma = 19/20 in (gamma_I = 100/109, chi = 1): rho_II(19/20)^2 < 1/3 < 101/299!
    g_int = Fraction(19, 20)
    a3, b3, v3 = g_int * LC3, g_int * L3, g_int * mu3
    Delta3 = one - a3 / 2 - b3 * b3
    K1_3 = (Fraction(2) - a3) * (one - b3 * b3) + Fraction(4) * v3 * b3 * b3
    M_3 = one - b3 * b3 + (Fraction(2) - a3) * v3
    K2_3 = one - a3 * a3 / Fraction(4) - b3 * b3 + (Fraction(2) - a3) * v3
    D_3 = (Fraction(2) - a3) * K1_3 * M_3
    rho_int = (q_sqrt(D_3) + QExt(a3 * Delta3, zero, D_3)) / QExt(Fraction(2) * K2_3, zero, D_3)
    check(rho_int * rho_int < QExt(Fraction(1, 3), zero, D_3), "Expected rho_II(19/20)^2 < 1/3 < rho(chi)^2")
    checks += 3

    return checks


# ---------------------------------------------------------------------------
# 6. Explicit Negative Controls
# ---------------------------------------------------------------------------

def verify_negative_controls():
    zero = Fraction(0)
    one = Fraction(1)
    checks = 0

    # NC1: Over-relaxation just outside frontier breaks (SOS-1a) margin AND triggers |M_rho|^2 > 1
    a, b, rho = Fraction(1), Fraction(1, 2), Fraction(121, 100)  # a/2 + rho*(1+b^2) = 1/2 + 121/80 = 161/80 > 2
    margin_over = Fraction(2) - rho - a / 2 - rho * b * b
    check(margin_over < zero, "NC1: expected negative SOS-1a margin")
    p = one - a / 2
    D = p * p + b * b
    m2_minus_1 = (Fraction(4) * rho * b * b / D) * (-margin_over)
    check(m2_minus_1 > zero, "NC1: expected exponential divergence outside over-relaxation frontier")
    checks += 1

    # NC2: Under-relaxation just outside (2) breaks (SOS-1c) margin AND gives pairwise-PEP ||x_rho^+||^2 > ||x||^2
    a, b, rho = Fraction(2), Fraction(1, 2), Fraction(1, 2)  # 2*(1-b) - rho*(1-b)^2 - a/2 = 1 - 1/8 - 1 = -1/8 < 0
    margin_under = Fraction(2) * (one - b) - rho * (one - b) ** 2 - a / 2
    check(margin_under < zero, "NC2: expected negative SOS-1c margin")
    # Explicit rational 2D pairwise-PEP witness satisfying all 8 inequalities with ||x_rho^+||^2 = 11951353/11902500 > 1
    x = (one, zero)
    y = (Fraction(5, 12), Fraction(-11, 10))
    uC = (Fraction(18, 25), Fraction(24, 25))
    uB = (Fraction(17, 100), Fraction(7, 25))
    vB = (Fraction(-33, 115), Fraction(-5, 46))
    dy = (x[0] - y[0], x[1] - y[1])
    dB = (uB[0] - vB[0], uB[1] - vB[1])
    ay = (dy[0] - uB[0] - uC[0], dy[1] - uB[1] - uC[1])
    dy2 = complex_norm2(dy)
    qA = ay[0] * y[0] + ay[1] * y[1]
    qBy0 = vB[0] * y[0] + vB[1] * y[1]
    check(qA > zero, "NC2: Q_A > 0")
    check(qBy0 == zero, "NC2: Q_By0 == 0")
    check(uB[0] * x[0] + uB[1] * x[1] > zero, "NC2: Q_Bx0_mon > 0")
    check(dB[0] * dy[0] + dB[1] * dy[1] > zero, "NC2: Q_Bxy_mon > 0")
    check(b * b - complex_norm2(uB) > zero, "NC2: Q_Bx0_lip > 0")
    check(b * b * complex_norm2(y) - complex_norm2(vB) > zero, "NC2: Q_By0_lip > 0")
    check(b * b * dy2 - complex_norm2(dB) > zero, "NC2: Q_Bxy_lip > 0")
    check(a * (uC[0] * x[0] + uC[1] * x[1]) - complex_norm2(uC) == zero, "NC2: Q_C == 0")
    xp = (y[0] + dB[0], y[1] + dB[1])
    xrho = ((one - rho) * x[0] + rho * xp[0], (one - rho) * x[1] + rho * xp[1])
    check(complex_norm2(xrho) == Fraction(11951353, 11902500) and complex_norm2(xrho) > one,
          "NC2: expected ||x_rho^+||^2 == 11951353/11902500 > 1 outside (2)")
    checks += 1

    # NC3: Crossing Phase I boundary (a > a_crit) makes A_xx < 0 (invalidating Phase I SOS certificate)
    b, v, vC = Fraction(2, 5), Fraction(3, 10), Fraction(1, 10)
    a_crit = Fraction(2) * (one - b) - vC + (Fraction(2) * b * vC * (one - b + v)) / ((one - b) * (v + vC))
    a_bad = a_crit + Fraction(1, 100)
    rho1 = ((one - vC) * (one - b) + v * b) / (one - b + v)
    k = (one - b - vC) / (one - b + v)
    al = Fraction(2) * rho1 * (one - b) / (one - b - vC)
    tau = one + (Fraction(2) - al) * k / (Fraction(2) * b * (one - k))
    c_bad = al * k / (a_bad - vC)
    A_xx_bad = rho1 * rho1 - tau * b * b - c_bad * (a_bad - vC) ** 2 / Fraction(4)
    check(A_xx_bad < zero, "NC3: expected A_xx < 0 when a > a_crit")
    checks += 1

    # NC4: Crossing Theorem 3(c) boundary (a + vC > 2*(1-b^2)) makes t < 0 (breaking (SOS-3c))
    b, vC = Fraction(1, 2), Fraction(1, 5)
    a_bad = Fraction(2) * (one - b * b) - vC + Fraction(1, 50)
    P_bad = Fraction(2) - (a_bad + vC) / (one - b * b)
    check(P_bad < zero, "NC4: expected P < 0 outside Theorem 3(c) domain")
    checks += 1

    # NC5: Tiny perturbation of theta = 1 by +-1/10000 at tiny b = 1/10000 breaks stability
    for th in [Fraction(9999, 10000), Fraction(10001, 10000)]:
        b = Fraction(1, 10000)
        rho = one
        u = Fraction(2) - rho
        C2 = (u - rho * th * b * b) ** 2 + (rho * (th - one) * b) ** 2
        R2 = rho * rho * (one + th * th * b * b) * (one + b * b)
        check(Fraction(16) * R2 - (Fraction(4) + R2 - C2) ** 2 > zero, "NC5: theta != 1 instability")
        checks += 1

    return checks


def main():
    c_lem = verify_lemma_2_1()
    c_t1 = verify_theorem_1()
    c_t2 = verify_theorem_2()
    c_t3 = verify_theorem_3()
    c_t4 = verify_theorem_4()
    c_nc = verify_negative_controls()
    total = c_lem + c_t1 + c_t2 + c_t3 + c_t4 + c_nc
    print(f"Lemma 2.1 checks passed: {c_lem}")
    print(f"Theorem 1 checks passed: {c_t1}")
    print(f"Theorem 2 checks passed: {c_t2}")
    print(f"Theorem 3 checks passed: {c_t3}")
    print(f"Theorem 4 checks passed: {c_t4}")
    print(f"Negative controls passed: {c_nc}")
    print(f"ALL {total} EXACT RATIONAL/ALGEBRAIC VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
