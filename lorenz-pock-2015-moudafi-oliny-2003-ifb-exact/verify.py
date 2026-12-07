"""Standalone pure-stdlib zero-float exact rational verifier for:

Exact Stability Frontiers, Negative-Inertia Super-2/L Barrier Breaking,
Strongly Monotone Contraction, and Dominance Reversal for
Inertial Forward-Backward Splitting (Moudafi-Oliny 2003 & Lorenz-Pock 2015).

Constraints enforced:
- Pure Python 3 standard library only (fractions, math.isqrt).
- ZERO float or complex literals or calls.
- ZERO assert statements (fail-closed RuntimeError checks so python3 -I -O runs all checks).
- Zero tolerance slack: exact rational identities and fail-closed rational interval arithmetic.
"""

from fractions import Fraction
from math import isqrt

CHECKS_PASSED = 0


def check(cond, msg):
    global CHECKS_PASSED
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)
    CHECKS_PASSED += 1


def F(num, den=1):
    return Fraction(num, den)


def is_sym_2x2_pd(a, b, d):
    return a > 0 and d > 0 and (a * d - b * b) > 0


def is_sym_2x2_psd(a, b, d):
    return a >= 0 and d >= 0 and (a * d - b * b) >= 0


def det_3x3(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def is_sym_3x3_pd(M):
    if M[0][1] != M[1][0] or M[0][2] != M[2][0] or M[1][2] != M[2][1]:
        return False
    m00 = M[0][0]
    m2 = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    m3 = det_3x3(M)
    return m00 > 0 and m2 > 0 and m3 > 0


def mat_eq(A, B):
    if len(A) != len(B):
        return False
    for i in range(len(A)):
        if len(A[i]) != len(B[i]):
            return False
        for j in range(len(A[i])):
            if A[i][j] != B[i][j]:
                return False
    return True


def vec_dot(u, v):
    s = F(0)
    for a, b in zip(u, v, strict=True):
        s += a * b
    return s


def vec_norm2(u):
    return vec_dot(u, u)


def vec_add(u, v):
    return [a + b for a, b in zip(u, v, strict=True)]


def vec_sub(u, v):
    return [a - b for a, b in zip(u, v, strict=True)]


def vec_scale(k, u):
    return [k * a for a in u]


class QInterval:
    """Exact closed rational interval [lo, hi] with zero-tolerance fail-closed operations."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo_f = lo if isinstance(lo, Fraction) else Fraction(lo)
        hi_f = lo_f if hi is None else (hi if isinstance(hi, Fraction) else Fraction(hi))
        if lo_f > hi_f:
            raise RuntimeError("Invalid QInterval: lo > hi")
        self.lo = lo_f
        self.hi = hi_f

    def __add__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(other)
        return QInterval(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(other)
        return QInterval(self.lo - o.hi, self.hi - o.lo)

    def __mul__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(other)
        prods = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return QInterval(min(prods), max(prods))

    def __truediv__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(other)
        if o.lo <= 0 and o.hi >= 0:
            raise RuntimeError("Division by interval containing zero")
        inv = QInterval(F(1) / o.hi, F(1) / o.lo)
        return self * inv


def isqrt_interval(x, bits=80):
    """Return exact rational QInterval [lo, hi] containing sqrt(x) for x >= 0."""
    xf = x if isinstance(x, Fraction) else Fraction(x)
    if xf < 0:
        raise RuntimeError("isqrt_interval called on negative rational")
    if xf == 0:
        return QInterval(F(0), F(0))
    scale = 1 << (2 * bits)
    num = xf.numerator * scale
    den = xf.denominator
    # We want floor(sqrt(num / den)) and ceil(sqrt(num / den)):
    # floor(sqrt(num // den)) = isqrt(num // den)
    q = num // den
    r_lo = isqrt(q)
    # Check exactness
    if r_lo * r_lo * den == num:
        val = Fraction(r_lo, 1 << bits)
        return QInterval(val, val)
    r_hi = r_lo + 1
    lo = Fraction(r_lo, 1 << bits)
    hi = Fraction(r_hi, 1 << bits)
    if lo * lo > xf or hi * hi < xf:
        raise RuntimeError("isqrt_interval enclosure sanity failed")
    return QInterval(lo, hi)


def c_mul(z1, z2):
    """Exact multiplication of pairs (re, im) of Fractions representing complex numbers."""
    return (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])


def c_add(z1, z2):
    return (z1[0] + z2[0], z1[1] + z2[1])


def c_sub(z1, z2):
    return (z1[0] - z2[0], z1[1] - z2[1])


def c_conj(z):
    return (z[0], -z[1])


def c_abs2(z):
    return z[0] * z[0] + z[1] * z[1]


def c_div(z1, z2):
    d = c_abs2(z2)
    if d == 0:
        raise RuntimeError("Complex division by zero")
    num = c_mul(z1, c_conj(z2))
    return (num[0] / d, num[1] / d)


def jury_complex_quad(a2, a1, a0):
    """Return exact (D, J) where D = |a2|^2 - |a0|^2 and J = D^2 - |a1 conj(a2) - conj(a1) a0|^2."""
    D = c_abs2(a2) - c_abs2(a0)
    Z = c_sub(c_mul(a1, c_conj(a2)), c_mul(c_conj(a1), a0))
    J = D * D - c_abs2(Z)
    return D, J


def c_lyap_difb(alpha, beta):
    """Exact two-branch Lyapunov ceiling c_Lyap(alpha, beta) for alpha in (-1, 1/3)."""
    b1 = None if beta == 1 else (F(2) * (1 - 3 * alpha)) / ((1 - beta) * (1 - beta))
    b2 = None if beta == -1 else (F(2) * (1 + alpha)) / ((1 + beta) * (1 + beta))
    if b1 is None:
        return b2
    if b2 is None:
        return b1
    return b1 if b1 <= b2 else b2


def verify_theorem_1():
    """Verify Theorem 1: master identity (4), coercivity, 4th-power ridge identity, super-2/L peaks."""
    # 1A. Exact algebraic verification of one-step identity (4) on rational vectors in Q^3
    test_params = [
        (F(-2, 3), F(-1, 2), F(8, 3)),
        (F(-1, 3), F(-1, 3), F(9, 4)),
        (F(-1, 2), F(0), F(1)),
        (F(1, 4), F(0), F(1, 2)),
        (F(1, 4), F(1, 4), F(8, 9)),
        (F(0), F(1), F(1, 2)),
        (F(1, 5), F(1, 2), F(1, 2)),
    ]
    vec_tuples = [
        ([F(3), F(-2), F(5)], [F(1), F(4), F(-1)], [F(-2), F(3), F(2)], [F(7, 3), F(-1, 2), F(4, 5)]),
        ([F(-1, 2), F(2, 3), F(1)], [F(5, 4), F(-3, 5), F(2)], [F(1, 3), F(1, 7), F(-4)], [F(2), F(1), F(-3)]),
    ]
    for alpha, beta, c in test_params:
        delta = (1 + alpha - (c / 2) * (1 - beta * beta)) / 2
        m00 = 1 - c / 2 - delta
        m01 = -alpha + (c / 2) * beta
        m11 = delta - alpha - (c / 2) * beta * beta
        check(m00 == m11, "Midpoint delta must equate diagonal entries of M")
        for x_p, x_k, x_m, b_k in vec_tuples:
            d_k = vec_sub(x_p, x_k)
            d_m = vec_sub(x_k, x_m)
            z_k = vec_add(x_k, vec_scale(beta, d_m))
            V_k = vec_norm2(x_k) - alpha * vec_norm2(x_m) + delta * vec_norm2(d_m)
            V_p = vec_norm2(x_p) - alpha * vec_norm2(x_k) + delta * vec_norm2(d_k)
            # M_A = 2 <x_k - x_p + alpha d_m - b_k, x_p> >= 0
            lhs_MA = 2 * vec_dot(vec_sub(vec_add(vec_sub(x_k, x_p), vec_scale(alpha, d_m)), b_k), x_p)
            # C_B = 2 <b_k, z_k> - (2/c) ||b_k||^2 >= 0
            lhs_CB = 2 * vec_dot(b_k, z_k) - (F(2) / c) * vec_norm2(b_k)
            # Exact RHS of (4):
            sq_vec = vec_add(b_k, vec_scale(c / 2, vec_sub(d_k, vec_scale(beta, d_m))))
            rhs_sq = -(F(2) / c) * vec_norm2(sq_vec)
            rhs_M = -(m00 * vec_norm2(d_k) + 2 * m01 * vec_dot(d_k, d_m) + m11 * vec_norm2(d_m))
            # Exact identity: (V_p - V_k) + lhs_MA + lhs_CB == rhs_sq + rhs_M
            check(
                (V_p - V_k) + lhs_MA + lhs_CB == rhs_sq + rhs_M,
                f"Master Lyapunov identity (4) failed at alpha={alpha}, beta={beta}, c={c}",
            )

    # 1B. Exact fourth-power ridge identity on infinite rational stereographic family 3*u^2 + v^2 = 4!
    # Parameterize u = 1 - m*t, v = 1 + t with t = 2*(3*m - 1)/(3*m^2 + 1).
    # Include both m < 1/3 (positive alpha, u > v) and m > 1/3 (negative alpha, u < v), plus outer crossing beta** = 1/beta*!
    for m in [F(1, 6), F(1, 4), F(3, 10), F(2, 5), F(1, 2), F(2, 3), F(3, 4), F(4, 5), F(6, 5), F(3, 2), F(2), F(3), F(5), F(10)]:
        t = F(2) * (3 * m - 1) / (3 * m * m + 1)
        u = 1 - m * t
        v = 1 + t
        if u <= 0 or v <= 0:
            continue
        check(3 * u * u + v * v == F(4), "Rational ridge parameterization 3u^2+v^2=4 failed")
        alpha = (u * u - v * v) / 4
        check(F(-1) < alpha < F(1, 3), "Ridge alpha out of (-1, 1/3)")
        check(1 + alpha == u * u and 1 - 3 * alpha == v * v, "u^2=1+alpha, v^2=1-3alpha failed")
        beta_star = (u - v) / (u + v)
        c_max = (u + v) * (u + v) / 2
        b1 = F(2) * (1 - 3 * alpha) / ((1 - beta_star) * (1 - beta_star))
        b2 = F(2) * (1 + alpha) / ((1 + beta_star) * (1 + beta_star))
        check(b1 == c_max and b2 == c_max, "Ridge branches failed to match c_max")
        delta = (1 + alpha - (c_max / 2) * (1 - beta_star * beta_star)) / 2
        check(delta == u * (u - v) / 2, "Ridge delta formula mismatch")
        trG = 1 - alpha + 2 * delta
        detG = (1 - alpha) * delta - alpha
        check(trG == u * u + (u - v) * (u - v) / 2, "Ridge tr(G) identity failed")
        check(detG == (u - v) ** 4 / 16, "Exact fourth-power det(G) identity failed")
        if alpha != 0:
            check(detG > 0 and trG > 0, "Strict coercivity on ridge failed for alpha != 0")
            check(is_sym_2x2_pd(1 + delta, -delta, delta - alpha), "G not PD on ridge")
            # Outer crossing beta** = 1 / beta* = (u + v) / (u - v): verify B1 == B2 == (u-v)^2/2, M == 0, G > 0!
            beta_out = (u + v) / (u - v)
            c_out = (u - v) * (u - v) / 2
            b1_out = F(2) * (1 - 3 * alpha) / ((1 - beta_out) * (1 - beta_out))
            b2_out = F(2) * (1 + alpha) / ((1 + beta_out) * (1 + beta_out))
            check(b1_out == c_out and b2_out == c_out, "Outer crossing beta** branches failed to match (u-v)^2/2")
            d_out = (1 + alpha - (c_out / 2) * (1 - beta_out * beta_out)) / 2
            check(d_out >= (1 + alpha) / 2, "Outer crossing |beta**|>1 must satisfy delta >= (1+alpha)/2")
            check(is_sym_2x2_pd(1 + d_out, -d_out, d_out - alpha), "G not PD at outer crossing beta**")
            check(
                1 - c_out / 2 - d_out == 0 and -alpha + (c_out / 2) * beta_out == 0 and d_out - alpha - (c_out / 2) * beta_out * beta_out == 0,
                "M must vanish identically at outer crossing beta**",
            )
        # Check M == 0 on ridge and M > 0 strictly inside
        m00 = 1 - c_max / 2 - delta
        m01 = -alpha + (c_max / 2) * beta_star
        m11 = delta - alpha - (c_max / 2) * beta_star * beta_star
        check(m00 == 0 and m01 == 0 and m11 == 0, "M must vanish identically on the ridge")
        # Strict interior c = c_max - 1/100
        c_in = c_max - F(1, 100)
        d_in = (1 + alpha - (c_in / 2) * (1 - beta_star * beta_star)) / 2
        check(
            is_sym_2x2_pd(1 - c_in / 2 - d_in, -alpha + (c_in / 2) * beta_star, d_in - alpha - (c_in / 2) * beta_star * beta_star),
            "M not strictly PD inside ridge",
        )

    # 1B-bis. Explicit outer-beta branch-partition regression checks (|beta| > 1):
    # (-2/3, -2): outer crossing B1 = B2 = 2/3, M == 0, G > 0
    check(c_lyap_difb(F(-2, 3), F(-2)) == F(2, 3), "Outer crossing (-2/3, -2) must give c=2/3")
    # (-2/3, -3): below outer crossing, Branch 2 (1/6) < Branch 1 (3/8)
    check(F(2) * (1 + F(-2, 3)) / ((1 + F(-3)) ** 2) == F(1, 6), "(-2/3, -3) Branch 2 must be 1/6")
    check(F(2) * (1 - 3 * F(-2, 3)) / ((1 - F(-3)) ** 2) == F(3, 8), "(-2/3, -3) Branch 1 must be 3/8")
    check(c_lyap_difb(F(-2, 3), F(-3)) == F(1, 6), "(-2/3, -3) active branch must be Branch 2 = 1/6")
    # (1/4, 3): above outer crossing (3+sqrt(5))/2, Branch 1 (1/8) < Branch 2 (5/32)
    check(F(2) * (1 - 3 * F(1, 4)) / ((1 - F(3)) ** 2) == F(1, 8), "(1/4, 3) Branch 1 must be 1/8")
    check(F(2) * (1 + F(1, 4)) / ((1 + F(3)) ** 2) == F(5, 32), "(1/4, 3) Branch 2 must be 5/32")
    check(c_lyap_difb(F(1, 4), F(3)) == F(1, 8), "(1/4, 3) active branch must be Branch 1 = 1/8")
    # Also check strict coercivity G > 0 on outer beta in {-3, -2, 2, 3}
    for a_o in (F(-2, 3), F(-1, 3), F(0), F(1, 4)):
        for b_o in (F(-3), F(-2), F(2), F(3)):
            c_o = c_lyap_difb(a_o, b_o)
            d_o = (1 + a_o - (c_o / 2) * (1 - b_o * b_o)) / 2
            check(d_o >= (1 + a_o) / 2 and is_sym_2x2_pd(1 + d_o, -d_o, d_o - a_o), f"Outer-beta coercivity failed at ({a_o},{b_o})")

    # Helper contract unit tests: symmetry check in is_sym_3x3_pd & strict zip rejection
    check(not is_sym_3x3_pd([[F(1), F(4), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(1)]]), "is_sym_3x3_pd must reject non-symmetric matrix")
    caught_len = False
    try:
        vec_dot([F(1), F(99)], [F(2)])
    except ValueError:
        caught_len = True
    check(caught_len, "vec_dot must reject mismatched vector lengths")

    # 1C. Exact Super-2/L Peaks: Lorenz-Pock 9/4 at (-1/3, -1/3) and DiFB 8/3 at (-2/3, -1/2)
    check(c_lyap_difb(F(-1, 3), F(-1, 3)) == F(9, 4), "LP-iFB peak must be 9/4")
    check(c_lyap_difb(F(-2, 3), F(-1, 2)) == F(8, 3), "DiFB global peak must be 8/3")
    check(F(8, 3) > F(9, 4) > F(2), "Peak hierarchy 8/3 > 9/4 > 2")
    # Check global peak dominates dense grid of (alpha, beta)
    for num_a in range(-9, 3):
        a = F(num_a, 10)
        for num_b in range(-9, 10):
            b = F(num_b, 10)
            c_val = c_lyap_difb(a, b)
            check(c_val <= F(8, 3), f"c_Lyap({a}, {b})={c_val} exceeded 8/3")
            # Also check strict coercivity G > 0 at boundary (except (0, 0))
            d_val = (1 + a - (c_val / 2) * (1 - b * b)) / 2
            if not (a == 0 and b == 0):
                check(is_sym_2x2_pd(1 + d_val, -d_val, d_val - a), f"G not PD at ({a}, {b})")
            # Check strict PD of M at c = c_val - 1/1000
            c_in = c_val - F(1, 1000)
            d_in = (1 + a - (c_in / 2) * (1 - b * b)) / 2
            check(
                is_sym_2x2_pd(1 - c_in / 2 - d_in, -a + (c_in / 2) * b, d_in - a - (c_in / 2) * b * b),
                f"M not PD strictly inside at ({a}, {b})",
            )
            # Negative control: c = c_val + 1/1000 breaks M >= 0
            c_out = c_val + F(1, 1000)
            d_out = (1 + a - (c_out / 2) * (1 - b * b)) / 2
            check(
                not is_sym_2x2_psd(1 - c_out / 2 - d_out, -a + (c_out / 2) * b, d_out - a - (c_out / 2) * b * b),
                f"Negative control failed: M remained PSD outside c_Lyap at ({a}, {b})",
            )

    # 1D. Lorenz-Pock slice dominance over 2 for all negative alpha in (-1, 0)
    for num_a in range(-9, 0):
        a = F(num_a, 10)
        c_lp = c_lyap_difb(a, a)
        check(c_lp == F(2) * (1 - 3 * a) / ((1 - a) * (1 - a)), "LP slice formula mismatch")
        check(c_lp > F(2) and c_lp <= F(9, 4), "LP negative-inertia super-2/L bound failed")

    # 1E. Cocoercive RFB slice (alpha=0, beta=1): c_Lyap = 1/2 > sqrt(2) - 1
    check(c_lyap_difb(F(0), F(1)) == F(1, 2), "Cocoercive RFB c_Lyap must be 1/2")
    # Verify (1/2) > sqrt(2) - 1 <=> (3/2)^2 = 9/4 > 2
    check(F(9, 4) > F(2), "1/2 > sqrt(2) - 1 check")


def difb_2d_step(alpha, beta, c, w, s, x_k, x_m):
    """Exact rational 2D DiFB step for A = w J, B = c * (i s)/(1 + i s) in C = Q^2."""
    # q = c * (s^2 + i s)/(1 + s^2)
    denom_s = 1 + s * s
    q = (c * s * s / denom_s, c * s / denom_s)
    # z_k = (1 + beta) x_k - beta x_m
    z_k = (
        (1 + beta) * x_k[0] - beta * x_m[0],
        (1 + beta) * x_k[1] - beta * x_m[1],
    )
    # rhs = (1 + alpha) x_k - alpha x_m - q * z_k
    qz = c_mul(q, z_k)
    rhs = (
        (1 + alpha) * x_k[0] - alpha * x_m[0] - qz[0],
        (1 + alpha) * x_k[1] - alpha * x_m[1] - qz[1],
    )
    # x_{k+1} = rhs / (1 + i w)
    return c_div(rhs, (F(1), w))


def verify_theorem_2():
    """Verify Theorem 2: exact Branch-1 Jury polynomial, 2D/1D divergence witnesses, boundary dichotomy."""
    # 2A. Exact polynomial identity for t^2 coefficient of J(alpha, beta, c; t*u, t*v)
    test_cases = [
        (F(-2, 3), F(-1, 2)),   # DiFB global peak 8/3
        (F(-1, 3), F(-1, 3)),   # LP-iFB peak 9/4
        (F(-1, 2), F(-1, 2)),   # LP-iFB negative inertia
        (F(0), F(-1, 2)),       # DiFB alpha=0, beta<0
        (F(1, 10), F(0)),       # MO-iFB positive inertia
        (F(1, 4), F(0)),        # MO-iFB positive inertia
        (F(1, 5), F(1, 5)),     # LP-iFB positive inertia
        (F(1, 4), F(1, 4)),     # LP-iFB positive inertia
        (F(3, 10), F(3, 10)),   # LP-iFB near 1/3
    ]
    for alpha, beta in test_cases:
        c_crit = F(2) * (1 - 3 * alpha) / ((1 - beta) * (1 - beta))
        for dc in (F(-1, 50), F(0), F(1, 50)):
            c = c_crit + dc
            u = -c * ((1 - alpha) * beta - 2 * alpha)
            v = 1 - 3 * alpha
            # Compute J(t) = K2 * t^2 + K4 * t^4 + K6 * t^6 + K8 * t^8 via exact evaluation at t = 1, 2, 3, 4
            # Wait: let's extract K2 directly by checking exact Taylor limit via exact rational polynomial algebra!
            # Actually compute exact coefficients of D(t) and Z(t) as polynomials in t!
            # D(t) = d0 + d2 t^2 + d4 t^4
            d0 = 1 - alpha * alpha
            d2 = u * u + v * v * (1 - (alpha - c * beta) ** 2)
            # Re(Z)(t) = r0 + r2 t^2
            r0 = -(1 - alpha * alpha)
            r2 = c * (1 + beta) * u * v + v * v * (c * (1 + beta) - (1 + alpha)) * (1 - alpha + c * beta)
            # Im(Z)(t) = i1 t + i3 t^3
            i1 = (1 + alpha) * (u + c * v)
            # Exact t^0 and t^2 coefficients of J = D^2 - Re(Z)^2 - Im(Z)^2:
            K0 = d0 * d0 - r0 * r0
            K2 = 2 * d0 * d2 - 2 * r0 * r2 - i1 * i1
            expected_K2 = (1 + alpha) * ((1 - alpha) ** 2) * (1 - 3 * alpha) * c * (2 * (1 - 3 * alpha) - c * ((1 - beta) ** 2))
            check(K0 == 0, "J(0) must vanish identically")
            check(K2 == expected_K2, f"Exact K2 Jury identity failed at alpha={alpha}, beta={beta}, c={c}")

        # Explicit rational 2D divergence witness strictly above Branch 1: c = c_crit + 1/50
        c_out = c_crit + F(1, 50)
        u = -c_out * ((1 - alpha) * beta - 2 * alpha)
        v = 1 - 3 * alpha
        # Find explicit small rational t = 1 / 2^k with D > 0 and J < 0
        found_t = None
        for k in range(1, 25):
            t = F(1, 1 << k)
            w = t * u
            s = t * v
            # Check exact cocoercivity of B_s: Re(q/c) == |q/c|^2
            q_over_c = (s * s / (1 + s * s), s / (1 + s * s))
            check(q_over_c[0] == c_abs2(q_over_c), "B_s cocoercivity identity failed")
            a2 = c_mul((F(1), w), (F(1), s))
            a1 = (-(1 + alpha), s * (c_out * (1 + beta) - (1 + alpha)))
            a0 = (alpha, s * (alpha - c_out * beta))
            D, J = jury_complex_quad(a2, a1, a0)
            P1 = c_add(c_add(a2, a1), a0)
            if D > 0 and J < 0 and c_abs2(P1) > 0:
                found_t = (t, w, s)
                break
        check(found_t is not None, f"Failed to find explicit rational 2D divergence witness at ({alpha}, {beta})")

        # Negative control: strictly inside Branch 1 (c_in = c_crit - 1/50), the same (t, u, v) family has K2 > 0 and J > 0!
        c_in = c_crit - F(1, 50)
        u_in = -c_in * ((1 - alpha) * beta - 2 * alpha)
        t_chk = F(1, 1 << 12)
        w_in, s_in = t_chk * u_in, t_chk * v
        a2_in = c_mul((F(1), w_in), (F(1), s_in))
        a1_in = (-(1 + alpha), s_in * (c_in * (1 + beta) - (1 + alpha)))
        a0_in = (alpha, s_in * (alpha - c_in * beta))
        D_in, J_in = jury_complex_quad(a2_in, a1_in, a0_in)
        check(D_in > 0 and J_in > 0, f"Negative control failed: J <= 0 strictly inside Branch 1 at ({alpha}, {beta})")

    # 2B. Direct exact rational 2D trajectory blowup from x_0 = x_{-1} = (1, 0) at 3 headline witnesses!
    # (LP-iFB above 9/4, DiFB above 8/3, MO-iFB above 2(1-3a) at a=1/4)
    for label, alpha, beta, c_out, w, s, steps in [
        ("LP-iFB above 9/4", F(-1, 3), F(-1, 3), F(9, 4) + F(1, 2), F(-1, 8), F(1, 2), 160),
        ("DiFB above 8/3", F(-2, 3), F(-1, 2), F(8, 3) + F(1, 2), F(-1, 4), F(1, 2), 160),
        ("MO-iFB above 1/2 at a=1/4", F(1, 4), F(0), F(1, 2) + F(1, 2), F(1, 4), F(1, 8), 320),
    ]:
        a2 = c_mul((F(1), w), (F(1), s))
        a1 = (-(1 + alpha), s * (c_out * (1 + beta) - (1 + alpha)))
        a0 = (alpha, s * (alpha - c_out * beta))
        D, J = jury_complex_quad(a2, a1, a0)
        check(D > 0 and J < 0, f"Trajectory witness {label} must have D > 0, J < 0")
        x_m = (F(1), F(0))
        x_k = (F(1), F(0))
        max_n2 = F(1)
        for _ in range(steps):
            x_p = difb_2d_step(alpha, beta, c_out, w, s, x_k, x_m)
            x_m, x_k = x_k, x_p
            n2 = c_abs2(x_k)
            if n2 > max_n2:
                max_n2 = n2
        check(max_n2 > F(100), f"Direct trajectory {label} did not exhibit certified blowup (max_n2={max_n2})")

    # 2C. Exact exterior witnesses: alpha > 1/3, alpha = 1/3 (beta != 1), alpha < -1, MO negative edge & divergence
    for alpha in (F(2, 5), F(1, 2), F(1)):
        # B = 0, A = t J: D = 1 + t^2 - a^2, J = (1+a)(1-3a) t^2 + O(t^4) < 0
        t = F(1, 64)
        a2 = (F(1), t)
        a1 = (-(1 + alpha), F(0))
        a0 = (alpha, F(0))
        D, J = jury_complex_quad(a2, a1, a0)
        check(D < 0 or J < 0, f"alpha={alpha} > 1/3 witness must be unstable")

    # alpha = 1/3, beta != 1: A_uu = 0, A_uv = (4/3)*c*(beta - 1) != 0
    for beta in (F(-1), F(0), F(1, 3), F(2)):
        alpha = F(1, 3)
        c = F(1, 10)
        A_uv = 2 * c * ((1 - alpha) * beta - 2 * alpha)
        A_vv = 2 * ((1 - alpha) ** 2) * c - (1 + alpha - 2 * (1 - alpha) * beta) * c * c
        sgn = F(1) if A_uv > 0 else F(-1)
        u = -sgn * (abs(A_vv) / abs(A_uv) + 1)
        v = F(1)
        check(A_uv * u * v + A_vv * v * v < 0, "C_2(u, 1) must be strictly negative at alpha=1/3")
        t = F(1, 1 << 14)
        w, s = t * u, t * v
        a2 = c_mul((F(1), w), (F(1), s))
        a1 = (-(1 + alpha), s * (c * (1 + beta) - (1 + alpha)))
        a0 = (alpha, s * (alpha - c * beta))
        D, J = jury_complex_quad(a2, a1, a0)
        check(D > 0 and J < 0, f"alpha=1/3, beta={beta} witness failed")

    # alpha < -1: 1D A = eps*I, B = 0
    for alpha in (F(-11, 10), F(-2), F(-5)):
        eps = -(1 + alpha)  # strictly between 0 and -2*(1+alpha)
        P_neg1 = (1 + eps) + (1 + alpha) + alpha
        P_pos1 = eps
        check(P_pos1 > 0 and P_neg1 < 0, "alpha < -1 1D real root z < -1 witness failed")

    # MO-iFB negative-inertia edge c = 2(1 + alpha) (exact period-2) and above (exact divergence)
    for alpha in (F(-4, 5), F(-1, 2), F(-1, 3), F(0)):
        c_edge = 2 * (1 + alpha)
        # Period-2 orbit from x_0 = 1, x_{-1} = -1
        x_m, x_k = F(-1), F(1)
        for step in range(1, 9):
            x_p = (1 + alpha - c_edge) * x_k - alpha * x_m
            expected = F(1) if (step % 2 == 0) else F(-1)
            check(x_p == expected, f"MO negative edge period-2 failed at alpha={alpha}")
            x_m, x_k = x_k, x_p
        # Above negative edge: c_out = c_edge + 1/10 -> P(-1) < 0 -> z_1 < -1
        c_out = c_edge + F(1, 10)
        check(1 + (1 + alpha - c_out) + alpha < 0, "MO above negative edge must have P(-1) < 0")
    # MO-iFB at alpha = -1: every c > 0 has P(-1) = -c < 0
    for c in (F(1, 100), F(1), F(3)):
        check(1 + (0 - c) + (-1) == -c and -c < 0, "MO at alpha=-1 must diverge for all c > 0")

    # 2D. Exact boundary rank-1 factorization on Branch 1 (beta < beta*(alpha)) and Branch 2 (beta > beta*(alpha))
    # Branch 1 LP-iFB: alpha in (-1, 1/3) \ {0}, eta = alpha^2*(1+alpha)/(1-alpha)^2 > 0
    for alpha in (F(-3, 4), F(-1, 2), F(-1, 3), F(-1, 5), F(1, 10), F(1, 5), F(1, 4), F(3, 10)):
        beta = alpha
        c = F(2) * (1 - 3 * alpha) / ((1 - alpha) * (1 - alpha))
        delta = (1 + alpha - (c / 2) * (1 - beta * beta)) / 2
        eta = alpha - (c / 2) * beta
        check(eta == (alpha * alpha * (1 + alpha)) / ((1 - alpha) * (1 - alpha)) and eta > 0, "LP boundary eta identity failed")
        m00 = 1 - c / 2 - delta
        m01 = -alpha + (c / 2) * beta
        m11 = delta - alpha - (c / 2) * beta * beta
        check(m00 == eta and m01 == -eta and m11 == eta, "LP boundary rank-1 M = eta [1,-1]^T[1,-1] failed")
    # Branch 1 MO-iFB positive edge: beta = 0, alpha in (0, 1/3), eta = alpha > 0
    for alpha in (F(1, 10), F(1, 5), F(1, 4), F(3, 10)):
        c = 2 * (1 - 3 * alpha)
        delta = (1 + alpha - c / 2) / 2
        check(delta == 2 * alpha, "MO positive-edge delta must equal 2*alpha")
        m00 = 1 - c / 2 - delta
        m01 = -alpha
        m11 = delta - alpha
        check(m00 == alpha and m01 == -alpha and m11 == alpha, "MO positive-edge rank-1 M = alpha [1,-1]^T[1,-1] failed")
    # Branch 2 (beta > beta*(alpha)): e.g. Cocoercive RFB (0, 1, c=1/2) -> M = (1/4) [1, 1]^T [1, 1]
    for alpha, beta in [(F(0), F(1)), (F(1, 4), F(1)), (F(-1, 3), F(0))]:
        c = F(2) * (1 + alpha) / ((1 + beta) * (1 + beta))
        delta = (1 + alpha - (c / 2) * (1 - beta * beta)) / 2
        eta2 = (c / 2) * beta - alpha
        check(eta2 > 0, "Branch-2 eta2 must be positive")
        m00 = 1 - c / 2 - delta
        m01 = -alpha + (c / 2) * beta
        m11 = delta - alpha - (c / 2) * beta * beta
        check(m00 == eta2 and m01 == eta2 and m11 == eta2, "Branch-2 rank-1 M = eta2 [1,1]^T[1,1] failed")


def build_Q_mo(alpha, tau, c, p11, p12, p22, lam_B, r):
    return [
        [2 * (1 + tau) - p11 - c / (2 * lam_B), -(1 + alpha) - p12 + c / 2, alpha],
        [-(1 + alpha) - p12 + c / 2, r * r * p11 - p22 - c * lam_B / 2, r * r * p12],
        [alpha, r * r * p12, r * r * p22],
    ]


def verify_theorem_3():
    """Verify Theorem 3: strongly monotone MO-iFB real & skew branches, rank-1 SOS, 2D witness, optimal acceleration."""
    # 3A. Exact real-branch Lyapunov P, exact rank-2 SOS factorization (18), and strict PD for c < c_0
    for tau in (F(1, 10), F(1, 2), F(1), F(2), F(5)):
        for alpha in (-1 - tau / 2 + F(1, 20), F(-1, 2), F(0), tau / 16, tau / 8):
            c0 = 2 + tau + 2 * alpha
            p11 = 1 + 5 * tau / 4
            p12 = tau / 4
            p22 = tau / 4 - alpha
            detP = p11 * p22 - p12 * p12
            check(is_sym_2x2_pd(p11, p12, p22), f"MO real-branch P not PD at tau={tau}, alpha={alpha}")
            check(detP >= tau * (4 + 3 * tau) / 32, "det(P) lower bound failed")
            Q0 = build_Q_mo(alpha, tau, c0, p11, p12, p22, F(1), F(1))
            # Check exact rank-2 SOS identity (18):
            w1 = [F(1), F(2), F(1)]
            w2 = [F(1), F(0), F(-1)]
            Q_sos = [
                [(tau / 8) * w1[i] * w1[j] + (tau / 8 - alpha) * w2[i] * w2[j] for j in range(3)]
                for i in range(3)
            ]
            check(mat_eq(Q0, Q_sos), f"MO real-branch exact rank-2 SOS (18) failed at tau={tau}, alpha={alpha}")
            # Check exact nullvector (1, -1, 1)
            for i in range(3):
                check(Q0[i][0] - Q0[i][1] + Q0[i][2] == 0, "Nullvector (1,-1,1) failed")
            # For alpha < tau/8 and c < c0, Q(c) must be strictly PD in R^3!
            if alpha < tau / 8:
                for c_in in (F(0), c0 / 2, c0 - F(1, 100)):
                    Q_in = build_Q_mo(alpha, tau, c_in, p11, p12, p22, F(1), F(1))
                    check(is_sym_3x3_pd(Q_in), f"MO real-branch Q(c) not strictly PD at tau={tau}, alpha={alpha}, c={c_in}")
            # Negative control: c > c0 breaks 1D stability (P(-1) < 0)
            c_out = c0 + F(1, 100)
            check((1 + tau) + (1 + alpha - c_out) + alpha < 0, "MO real-branch negative control failed")

    # 3B. Exact C^1 junction at alpha = tau/8 and exact global peak at alpha = 2*tau/9 -> c = 2 + (4/3)*tau
    for tau in (F(1, 10), F(1, 2), F(1), F(3), F(9)):
        # Junction alpha = tau/8: 2*tau*(tau/8) = (tau/2)^2 is an EXACT square!
        a_j = tau / 8
        c_left = 2 + tau + 2 * a_j
        c_right = 2 * (1 - 3 * a_j) + 4 * (tau / 2)
        check(c_left == c_right and c_left == 2 + 5 * tau / 4, "C^1 junction value mismatch")
        # Peak alpha = 2*tau/9: 2*tau*(2*tau/9) = (2*tau/3)^2 is an EXACT square!
        a_p = 2 * tau / 9
        c_peak = 2 * (1 - 3 * a_p) + 4 * (2 * tau / 3)
        check(c_peak == 2 + 4 * tau / 3, "MO peak c = 2 + 4*tau/3 identity failed")
        # Check strict concavity / peak optimality against nearby exact-square points alpha = 2*tau*k^2 (so sqrt(2*tau*alpha) = 2*tau*k)
        for k in (F(1, 4), F(3, 10), F(1, 3), F(2, 5), F(1, 2)):
            a_k = 2 * tau * k * k
            if a_k >= tau / 8:
                c_k = 2 * (1 - 3 * a_k) + 4 * (2 * tau * k)
                if k == F(1, 3):
                    check(c_k == c_peak, "k=1/3 must hit peak")
                else:
                    check(c_k < c_peak, "Nearby point must lie strictly below peak 2 + 4*tau/3")

    # 3C. Exact rational zero-slack rank-1 SOS (16) AND exact 2D linear witness (Re(zeta_*) == 1 + tau)
    # Choose exact rational (alpha, c, r) AND rational Pythagorean angle (cos_phi, sin_phi) from (m, n):
    # cos_phi = r*(1 + alpha - c/2)/(4*alpha) -> pick alpha, r, and rational cos_phi = (m^2 - n^2)/(m^2 + n^2),
    # then solve c = 2*(1 + alpha - 4*alpha*cos_phi/r) and tau from (14)!
    pythagorean_angles = [
        (F(3, 5), F(4, 5)),
        (F(5, 13), F(12, 13)),
        (F(-3, 5), F(4, 5)),
        (F(8, 17), F(15, 17)),
        (F(0), F(1)),
    ]
    for alpha in (F(1, 4), F(1, 2), F(3, 4)):
        for r in (F(1, 2), F(3, 4), F(9, 10), F(1)):
            for cos_p, sin_p in pythagorean_angles:
                check(cos_p * cos_p + sin_p * sin_p == 1, "Pythagorean identity")
                c = 2 * (1 + alpha - 4 * alpha * cos_p / r)
                if c < 0:
                    continue
                # Define tau exactly from (14):
                tau = (2 * alpha / (r * r) + c / r + ((1 + alpha - c / 2) ** 2) / (4 * alpha)) / 2 - 1
                if tau <= 0:
                    continue
                # Verify (15)-(16) exact rank-1 matrix equality!
                p22 = alpha
                p12 = (c / 2 - (1 + alpha)) / 2
                p11 = alpha / (r * r) + c / (2 * r) + (p12 * p12) / alpha
                check(is_sym_2x2_pd(p11, p12, p22), "Rank-1 skew P not PD")
                check(p11 * p22 - p12 * p12 == (alpha * alpha) / (r * r) + (alpha * c) / (2 * r), "det(P) formula failed")
                Q = build_Q_mo(alpha, tau, c, p11, p12, p22, r, r)
                v_r1 = [alpha, r * r * p12, r * r * alpha]
                Q_r1 = [[v_r1[i] * v_r1[j] / (r * r * alpha) for j in range(3)] for i in range(3)]
                check(mat_eq(Q, Q_r1), f"Exact rank-1 Q identity (16) failed at a={alpha}, r={r}, c={c}")

                # Verify exact zero-slack 2D linear witness: z_* = r*(cos_p, sin_p), q_* = (c/2)*(1 - z_*/r)
                z_star = (r * cos_p, r * sin_p)
                q_star = ((c / 2) * (1 - cos_p), -(c / 2) * sin_p)
                # Exact cocoercivity check for B_* (when c > 0):
                if c > 0:
                    check(c_abs2(q_star) == c * q_star[0], "B_* exact cocoercivity failed")
                # Exact eigenvalue check: zeta_* = ((1 + alpha - q_*)*z_* - alpha) / z_*^2
                num = c_sub(c_mul((1 + alpha - q_star[0], -q_star[1]), z_star), (alpha, F(0)))
                zeta_star = c_div(num, c_mul(z_star, z_star))
                check(zeta_star[0] == 1 + tau, f"2D witness Re(zeta_*)={zeta_star[0]} != 1+tau={1+tau}")
                # Check z_* is an exact root of (1 + tau + i*w)*z^2 - (1 + alpha - q_*)*z + alpha == 0
                res = c_add(
                    c_sub(c_mul(zeta_star, c_mul(z_star, z_star)), c_mul((1 + alpha - q_star[0], -q_star[1]), z_star)),
                    (alpha, F(0)),
                )
                check(res == (F(0), F(0)), "2D witness characteristic polynomial residual nonzero")

                # Within-ansatz negative control: tightening r by 1/100 breaks PSD of the rank-1 ansatz
                # (global lower bound is independently established by the exact eigenvalue z_* above).
                if r > F(1, 50):
                    r_bad = r - F(1, 100)
                    p11_bad = alpha / (r_bad * r_bad) + c / (2 * r_bad) + (p12 * p12) / alpha
                    Q_bad = build_Q_mo(alpha, tau, c, p11_bad, p12, p22, r_bad, r_bad)
                    # Check Q_bad fails PSD (either Q_00 < 0 or leading minor < 0)
                    # Specifically Q_bad[0][0] < alpha / r_bad^2 so Q_bad - Q_r1_bad has negative (0,0) entry,
                    # and v_null = [r_bad^2, 0, -1] has v^T Q_bad v = r_bad^4 * (Q_bad[0][0] - alpha/r_bad^2) < 0!
                    v_test = [r_bad * r_bad, F(0), F(-1)]
                    quad_val = F(0)
                    for i in range(3):
                        for j in range(3):
                            quad_val += v_test[i] * Q_bad[i][j] * v_test[j]
                    check(quad_val < 0, "Negative control failed: r < r_MO^skew remained PSD")

    # 3D. Exact rational interval verification of optimal MO-iFB acceleration r*_MO(tau, c) < 1/(1+tau)
    for tau in (F(1, 20), F(1, 5), F(1, 2), F(1), F(2), F(5)):
        for c in (F(0), F(1, 2), F(1), F(3, 2), F(19, 10)):
            w = 1 - c / 2
            # Verify Phi(1 + tau) < 2*(1 + tau) via exact rational interval arithmetic!
            s0 = 1 + tau
            sq0 = isqrt_interval(8 * s0 * s0 + 1)
            phi0 = QInterval(w / 2) * (QInterval(1) + sq0) + QInterval(c * s0)
            check(phi0.hi < 2 * (1 + tau), f"Phi(1+tau) >= 2(1+tau) at tau={tau}, c={c}")
            # Bisect exact rational interval [s_lo, s_hi] enclosing unique root s* > 1 + tau of Phi(s) = 2(1+tau)
            s_lo = s0
            s_hi = 4 * s0 + 4
            for _ in range(90):
                s_mid = (s_lo + s_hi) / 2
                sq_m = isqrt_interval(8 * s_mid * s_mid + 1)
                phi_m = QInterval(w / 2) * (QInterval(1) + sq_m) + QInterval(c * s_mid)
                if phi_m.hi < 2 * (1 + tau):
                    s_lo = s_mid
                elif phi_m.lo > 2 * (1 + tau):
                    s_hi = s_mid
                else:
                    break
            s_int = QInterval(s_lo, s_hi)
            check(s_int.lo > s0, "Optimal s* must strictly exceed 1 + tau")
            r_int = QInterval(1) / s_int
            check(r_int.hi < F(1) / (1 + tau), "Optimal r*_MO must strictly beat r_FB = 1/(1+tau)")
            # Check cos_phi_* = (sqrt(8 s*^2 + 1) + 1) / (4 s*) strictly in (0, 1)
            sq_hi = isqrt_interval(8 * s_int.hi * s_int.hi + 1)
            sq_lo = isqrt_interval(8 * s_int.lo * s_int.lo + 1)
            sq_star = QInterval(sq_lo.lo, sq_hi.hi)
            cos_int = (sq_star + QInterval(1)) / (QInterval(4) * s_int)
            check(cos_int.lo > 0 and cos_int.hi < 1, f"Optimal cos_phi_* not strictly in (0, 1) at tau={tau}, c={c}")
            # Global optimality lower bound across alpha <= alpha_0 = w/(4s* - 1): verify h_alpha(1) = s* - alpha*s*(s*-1) > 1 + tau!
            alpha_0_hi = QInterval(w) / (QInterval(4) * s_int - QInterval(1))
            for alpha_test in (F(-1), F(-1, 2), F(0), alpha_0_hi.hi):
                h1_int = s_int - QInterval(alpha_test) * s_int * (s_int - QInterval(1))
                check(h1_int.lo > 1 + tau, f"Global lower bound h_alpha(1) <= 1+tau at tau={tau}, c={c}, alpha={alpha_test}")

    # 3E. Regression checks for LP alpha=-1 parity split and c=0 iPPA boundary at alpha=1/3:
    # LP at alpha=-1, c=1, A=B=0: equal init x_0=x_{-1}=5 stays 5; unequal init x_0=1, x_{-1}=2 oscillates 1,2,1,2...
    xm_eq, xk_eq = F(5), F(5)
    xm_neq, xk_neq = F(2), F(1)
    for step in range(6):
        yk_eq = (1 + F(-1)) * xk_eq - F(-1) * xm_eq
        xm_eq, xk_eq = xk_eq, yk_eq
        yk_neq = (1 + F(-1)) * xk_neq - F(-1) * xm_neq
        xm_neq, xk_neq = xk_neq, yk_neq
        check(xk_eq == F(5), "LP alpha=-1 equal init on A=B=0 must stay constant")
        check(xk_neq == (F(2) if step % 2 == 0 else F(1)), "LP alpha=-1 unequal init on A=B=0 must split parities")
    # c=0 iPPA slice at alpha=1/3: G(1/3, 2/3) > 0 and M = (1/3)*[[1,-1],[-1,1]]
    a_ippa = F(1, 3)
    d_ippa = (1 + a_ippa) / 2
    check(is_sym_2x2_pd(1 + d_ippa, -d_ippa, d_ippa - a_ippa), "c=0 iPPA G(1/3, 2/3) must be PD")
    check(1 - d_ippa == F(1, 3) and -a_ippa == F(-1, 3) and d_ippa - a_ippa == F(1, 3), "c=0 iPPA M at alpha=1/3 must be (1/3)[[1,-1],[-1,1]]")


def build_Q_lp(alpha, tau, c, p11, p12, p22, lam_B):
    return [
        [2 * (1 + tau) - p11 - c / (2 * lam_B), -(1 + alpha) * (1 - c / 2) - p12, alpha * (1 - c / 2)],
        [-(1 + alpha) * (1 - c / 2) - p12, p11 - p22 - (c * lam_B / 2) * ((1 + alpha) ** 2), p12 + (c * lam_B / 2) * alpha * (1 + alpha)],
        [alpha * (1 - c / 2), p12 + (c * lam_B / 2) * alpha * (1 + alpha), p22 - (c * lam_B / 2) * alpha * alpha],
    ]


def verify_theorem_4():
    """Verify Theorem 4: LP-iFB real-branch SOS, positive-inertia MO-vs-LP reversal, negative-inertia LP dominance."""
    # 4A. Monotone tau = 0 dominance: LP strictly beats MO for all alpha in (-1, 1/3) \ {0}
    for num_a in range(-9, 3):
        a = F(num_a, 10)
        if a == 0:
            continue
        c_lp = c_lyap_difb(a, a)
        c_mo = c_lyap_difb(a, F(0))
        check(c_lp > c_mo, f"tau=0 LP dominance over MO failed at alpha={a}")

    # 4B. Exact LP-iFB real-branch identities (19)-(20), det(P_LP) > 0, and strict 3x3 PD for c < c_1
    for alpha in (F(0), F(1, 10), F(1, 4), F(2, 5), F(1, 2), F(3, 4), F(1)):
        tau_crit = 2 * alpha * alpha * (5 + 9 * alpha) / (1 + 8 * alpha + 11 * alpha * alpha)
        for tau in (tau_crit + F(1, 20), tau_crit + F(1, 2), tau_crit + F(2)):
            c1 = (2 + tau + 2 * alpha) / (1 + 2 * alpha)
            lam_B = F(1) / (1 + 2 * alpha)
            C0 = 2 * (1 + tau) - (1 + alpha) * (c1 - 1) - (c1 / 2) * (1 + 2 * alpha)
            C2 = -(c1 * lam_B / 2) * alpha * alpha
            p22 = (C0 - C2) / 2
            p11 = p22 + (1 + alpha) * (c1 - 1)
            p12 = p22 - alpha * (c1 - 1)
            Q_lp = build_Q_lp(alpha, tau, c1, p11, p12, p22, lam_B)
            Q00 = Q_lp[0][0]
            Q02 = Q_lp[0][2]
            scale = 4 * ((1 + 2 * alpha) ** 2)
            # Check exact polynomial identities (20)
            check(
                scale * (Q00 - Q02) == (1 + 8 * alpha + 11 * alpha * alpha) * tau - 2 * alpha * alpha * (5 + 9 * alpha),
                "Identity (20a) failed",
            )
            check(
                scale * (Q00 + Q02) == (1 + alpha) * ((1 + 3 * alpha) * tau - 2 * alpha * alpha),
                "Identity (20b) failed",
            )
            # Check exact rank-2 SOS factorization (19)
            w1 = [F(1), F(2), F(1)]
            w2 = [F(1), F(0), F(-1)]
            Q_sos = [
                [((Q00 + Q02) / 2) * w1[i] * w1[j] + ((Q00 - Q02) / 2) * w2[i] * w2[j] for j in range(3)]
                for i in range(3)
            ]
            check(mat_eq(Q_lp, Q_sos), "LP real-branch SOS identity (19) failed")
            check(Q00 - Q02 > 0 and Q00 + Q02 > 0, "LP real-branch weights must be strictly positive")
            # Check exact det(P_LP) polynomial identity and strict PD of P_LP
            detP = p11 * p22 - p12 * p12
            expected_scaled = (
                (1 + 9 * alpha + 23 * alpha ** 2 + 19 * alpha ** 3) * tau
                - 2 * alpha * alpha * (3 + 10 * alpha + 9 * alpha ** 2)
            )
            check(scale * detP == (c1 - 1) * expected_scaled, "Exact det(P_LP) polynomial identity failed")
            if alpha > 0:
                check(expected_scaled >= 4 * alpha * alpha * (1 + 2 * alpha), "det(P_LP) lower bound failed")
            check(is_sym_2x2_pd(p11, p12, p22), "P_LP must be strictly PD")
            # For c < c1, Q_lp(c) must be strictly PD in R^3!
            for c_in in (F(0), c1 / 2, c1 - F(1, 50)):
                Q_in = build_Q_lp(alpha, tau, c_in, p11, p12, p22, lam_B)
                check(is_sym_3x3_pd(Q_in), f"LP real-branch Q(c) not strictly PD at alpha={alpha}, tau={tau}, c={c_in}")

        # Boundary equality check at tau == tau_crit (for alpha > 0): Q00 == Q02 > 0, P_LP > 0, Q_lp(c) PSD, and exact Bezout identity!
        if alpha > 0:
            c1_eq = (2 + tau_crit + 2 * alpha) / (1 + 2 * alpha)
            lam_B = F(1) / (1 + 2 * alpha)
            C0_eq = 2 * (1 + tau_crit) - (1 + alpha) * (c1_eq - 1) - (c1_eq / 2) * (1 + 2 * alpha)
            C2_eq = -(c1_eq * lam_B / 2) * alpha * alpha
            p22_eq = (C0_eq - C2_eq) / 2
            p11_eq = p22_eq + (1 + alpha) * (c1_eq - 1)
            p12_eq = p22_eq - alpha * (c1_eq - 1)
            Q_eq = build_Q_lp(alpha, tau_crit, c1_eq, p11_eq, p12_eq, p22_eq, lam_B)
            check(Q_eq[0][0] == Q_eq[0][2] and Q_eq[0][0] > 0, "LP equality threshold must have Q00 == Q02 > 0")
            check(is_sym_2x2_pd(p11_eq, p12_eq, p22_eq), "LP equality threshold P_LP must be strictly PD")
            # Exact Bezout polynomial identity: 4(1+2a)^2 == (3+5a)^2 * p2(z) - ((3+5a)z + (5+9a))*((1+2a)*p2(z) - p1(z))
            for z_val in (F(-2), F(-1), F(0), F(1), F(3)):
                p1_z = (1 + 2 * alpha) * z_val * z_val - (1 + alpha) * z_val + alpha
                p2_z = z_val * z_val + 2 * z_val + 1
                r1_z = (1 + 2 * alpha) * p2_z - p1_z
                bez = ((3 + 5 * alpha) ** 2) * p2_z - ((3 + 5 * alpha) * z_val + (5 + 9 * alpha)) * r1_z
                check(bez == 4 * ((1 + 2 * alpha) ** 2), f"LP equality threshold Bezout identity failed at alpha={alpha}, z={z_val}")

        # Negative control: tau < tau_crit (for alpha > 0) gives Q00 - Q02 < 0!
        if alpha > 0:
            tau_bad = tau_crit - F(1, 100)
            if tau_bad > 0:
                c1_b = (2 + tau_bad + 2 * alpha) / (1 + 2 * alpha)
                lam_B = F(1) / (1 + 2 * alpha)
                C0_b = 2 * (1 + tau_bad) - (1 + alpha) * (c1_b - 1) - (c1_b / 2) * (1 + 2 * alpha)
                C2_b = -(c1_b * lam_B / 2) * alpha * alpha
                p22_b = (C0_b - C2_b) / 2
                Q_b = build_Q_lp(alpha, tau_bad, c1_b, p22_b + (1 + alpha) * (c1_b - 1), p22_b - alpha * (c1_b - 1), p22_b, lam_B)
                check(Q_b[0][0] - Q_b[0][2] < 0, "LP real-branch negative control failed")

    # 4C. Positive-inertia dominance reversal for EVERY tau > 0 at alpha = 2*tau/9
    for tau in (F(1, 100), F(1, 10), F(1, 2), F(1), F(2), F(10)):
        a_p = 2 * tau / 9
        c_mo = 2 + 4 * tau / 3
        c_lp_upper = (2 + tau + 2 * a_p) / (1 + 2 * a_p)
        gap = c_mo - c_lp_upper
        expected_gap = tau * (21 + 16 * tau) / (3 * (9 + 4 * tau))
        check(gap == expected_gap and gap > 0, f"Positive-inertia reversal gap identity failed at tau={tau}")

    # Showcase +50% reversal point: tau = 1, alpha = 1/2 -> c_MO = 3, c_LP = 2 exact!
    # Verify LP diverges exponentially on 1D A = I, B = c I at c = 2 + 1/10 from x_0 = x_{-1} = 1!
    tau_s, alpha_s, c_s = F(1), F(1, 2), F(21, 10)
    check((1 + tau_s) + (1 - c_s) * (1 + 2 * alpha_s) < 0, "LP at tau=1, alpha=1/2, c=2.1 must have P(-1) < 0")
    xm, xk = F(1), F(1)
    for _ in range(120):
        yk = (1 + alpha_s) * xk - alpha_s * xm
        xp = (yk - c_s * yk) / (1 + tau_s)
        xm, xk = xk, xp
    check(xk * xk > F(10000), "LP 1D trajectory at tau=1, alpha=1/2, c=2.1 did not blow up")
    # While MO at tau = 1, alpha = 1/2, c = 2.1 (and even c = 2.9 < 3!) has strict contraction r_MO^skew < 1!
    for c_mo_test in (F(21, 10), F(29, 10)):
        # Check (c - 2(1-3*a))^2 < 32*tau*a: at a=1/2, tau=1 -> (c + 1)^2 < 16 <=> c < 3!
        check((c_mo_test - 2 * (1 - 3 * alpha_s)) ** 2 < 32 * tau_s * alpha_s, "MO must strictly contract at tau=1, a=1/2")

    # 4D. Persistent negative-inertia LP dominance at alpha = -1/3 for all tau >= 0: c_LP >= 9/4 + 3*tau/2 > 4/3 + tau = c_MO
    a_neg = F(-1, 3)
    for tau in (F(0), F(1, 10), F(1, 2), F(1), F(2), F(5), F(20)):
        c0 = F(9, 4) + F(3, 2) * tau
        c_mo = F(4, 3) + tau
        check(c0 - c_mo == F(11, 12) + tau / 2 and c0 > c_mo, "Negative-inertia LP dominance gap identity failed")
        p11 = F(5, 6) + tau
        p12 = F(1, 6) + tau / 3
        p22 = F(1, 6) + tau / 3
        check(is_sym_2x2_pd(p11, p12, p22), "Negative-inertia LP P(tau) not PD")
        check(p11 * p22 - p12 * p12 == (1 + tau) * (1 + 2 * tau) / 9, "det(P(tau)) identity failed")
        Q_neg = build_Q_lp(a_neg, tau, c0, p11, p12, p22, F(1))
        # Exact 3-term SOS identity (21)
        u0 = [F(1), F(-2), F(1)]
        u1 = [F(1), F(2, 3), F(1)]
        u2 = [F(0), F(1), F(0)]
        Q_sos = [
            [
                F(1, 24) * u0[i] * u0[j]
                + (tau / 4) * u1[i] * u1[j]
                + (2 * tau / 9) * u2[i] * u2[j]
                for j in range(3)
            ]
            for i in range(3)
        ]
        check(mat_eq(Q_neg, Q_sos), f"Negative-inertia LP SOS identity (21) failed at tau={tau}")
        if tau > 0:
            # Strict 3x3 PD for every 0 < c < c0
            for c_in in (c_mo, c_mo + F(1, 2), c0 - F(1, 50)):
                Q_in = build_Q_lp(a_neg, tau, c_in, p11, p12, p22, F(1))
                check(is_sym_3x3_pd(Q_in), f"Negative-inertia LP Q(c) not strictly PD at tau={tau}, c={c_in}")
            # Negative control: MO diverges at c = c_mo + 1/10!
            c_mo_bad = c_mo + F(1, 10)
            check((1 + tau) + (1 + a_neg - c_mo_bad) + a_neg < 0, "MO must diverge above 4/3 + tau at alpha=-1/3")


def main():
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    print(f"ALL EXACT CHECKS PASSED: {CHECKS_PASSED} checks verified with zero float, zero assert, zero slack.")


if __name__ == "__main__":
    main()
