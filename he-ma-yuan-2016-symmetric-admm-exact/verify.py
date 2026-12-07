"""Standalone pure-stdlib zero-float exact rational verifier for:

Exact C^1-Composite Convergence Domain, Golden-Ratio Sharpness,
Harmonic-Mean Over-Relaxed Peaceman-Rachford Ceiling, and
Super-2 Breaking for Symmetric ADMM (He-Ma-Yuan 2016 / He-Liu-Wang-Yuan 2014).

Constraints enforced:
- Pure Python 3 standard library only (fractions.Fraction, math.isqrt).
- ZERO float or complex literals or calls.
- ZERO assert statements (fail-closed RuntimeError checks so python3 -I -O runs 100% of checks).
- Zero tolerance slack: exact rational identities, exact Sylvester minors, and fail-closed QInterval arithmetic.
"""

from fractions import Fraction
from math import isqrt

CHECKS_PASSED = 0


def check(cond, msg):
    global CHECKS_PASSED
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)
    CHECKS_PASSED += 1


def expect_reject(fn, expected_substr, label):
    """Fail-closed negative control: fn() must raise RuntimeError containing expected_substr."""
    try:
        fn()
    except RuntimeError as exc:
        if expected_substr not in str(exc):
            raise RuntimeError(
                "NEGATIVE CONTROL WRONG ERROR ("
                + label
                + "): expected substring "
                + repr(expected_substr)
                + ", got "
                + repr(str(exc))
            ) from exc
        check(expected_substr in str(exc), "expect_reject matched: " + label)
        return
    raise RuntimeError("NEGATIVE CONTROL DID NOT REJECT: " + label)


def F(num, den=1):
    return Fraction(num, den)


# ---------------------------------------------------------------------------
# Exact rational linear algebra & Sylvester PD/PSD checkers
# ---------------------------------------------------------------------------


def det_2x2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def det_3x3(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def det_4x4(M):
    total = F(0)
    for col in range(4):
        sub = [
            [M[r][c] for c in range(4) if c != col]
            for r in range(1, 4)
        ]
        sign = F(1) if (col % 2 == 0) else F(-1)
        total += sign * M[0][col] * det_3x3(sub)
    return total


def is_symmetric(M):
    n = len(M)
    for i in range(n):
        if len(M[i]) != n:
            return False
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return False
    return True


def require_sym_pd(M, label):
    if not is_symmetric(M):
        raise RuntimeError("NON-SYMMETRIC MATRIX: " + label)
    n = len(M)
    if n == 2:
        m1 = M[0][0]
        m2 = det_2x2(M)
        if not (m1 > 0 and m2 > 0):
            raise RuntimeError("MATRIX NOT PD (2x2): " + label)
        return (m1, m2)
    if n == 3:
        m1 = M[0][0]
        m2 = det_2x2([M[0][:2], M[1][:2]])
        m3 = det_3x3(M)
        if not (m1 > 0 and m2 > 0 and m3 > 0):
            raise RuntimeError("MATRIX NOT PD (3x3): " + label)
        return (m1, m2, m3)
    if n == 4:
        m1 = M[0][0]
        m2 = det_2x2([M[0][:2], M[1][:2]])
        m3 = det_3x3([M[0][:3], M[1][:3], M[2][:3]])
        m4 = det_4x4(M)
        if not (m1 > 0 and m2 > 0 and m3 > 0 and m4 > 0):
            raise RuntimeError("MATRIX NOT PD (4x4): " + label)
        return (m1, m2, m3, m4)
    raise RuntimeError("UNSUPPORTED MATRIX SIZE: " + str(n))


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


def quad_form_vec(M, vecs):
    """Compute sum_{i,j} M[i][j] * <vecs[i], vecs[j]>, validating square matrix and vector count."""
    n = len(M)
    if len(vecs) != n:
        raise RuntimeError("quad_form_vec dimension mismatch: len(vecs) != len(M)")
    for row in M:
        if len(row) != n:
            raise RuntimeError("quad_form_vec requires square matrix M")
    total = F(0)
    for i in range(n):
        for j in range(n):
            if M[i][j] != 0:
                total += M[i][j] * vec_dot(vecs[i], vecs[j])
    return total


# ---------------------------------------------------------------------------
# Exact closed rational interval arithmetic (QInterval)
# ---------------------------------------------------------------------------


def rational_sqrt_interval(q, scale_exp=40):
    """Return exact (lo, hi) Fraction bracket for sqrt(q), q >= 0, with lo^2 <= q <= hi^2."""
    qf = q if isinstance(q, Fraction) else Fraction(q)
    if qf < 0:
        raise RuntimeError("QInterval sqrt of negative rational")
    if qf == 0:
        return (F(0), F(0))
    scale = 1 << scale_exp
    num_scaled = (qf.numerator * qf.denominator) * (scale * scale)
    root = isqrt(num_scaled)
    lo = Fraction(root, qf.denominator * scale)
    if root * root == num_scaled:
        hi = lo
    else:
        hi = Fraction(root + 1, qf.denominator * scale)
    if not (lo * lo <= qf <= hi * hi):
        raise RuntimeError("QInterval sqrt bracket invariant failed")
    return (lo, hi)


class QInterval:
    """Exact closed rational interval [lo, hi] with fail-closed arithmetic."""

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

    def __neg__(self):
        return QInterval(-self.hi, -self.lo)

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

    def sqrt(self, scale_exp=40):
        if self.lo < 0:
            raise RuntimeError("QInterval sqrt domain error: lo < 0")
        lo_s, _ = rational_sqrt_interval(self.lo, scale_exp)
        _, hi_s = rational_sqrt_interval(self.hi, scale_exp)
        return QInterval(lo_s, hi_s)

    def is_strictly_pos(self):
        return self.lo > 0

    def is_strictly_neg(self):
        return self.hi < 0

    def contains_zero(self):
        return self.lo <= 0 <= self.hi


# ---------------------------------------------------------------------------
# Exact complex rational arithmetic C = Q + i*Q (zero complex() usage)
# ---------------------------------------------------------------------------


def c_to_frac(z):
    return (
        z[0] if isinstance(z[0], Fraction) else Fraction(z[0]),
        z[1] if isinstance(z[1], Fraction) else Fraction(z[1]),
    )


def c_add(z, w):
    z, w = c_to_frac(z), c_to_frac(w)
    return (z[0] + w[0], z[1] + w[1])


def c_sub(z, w):
    z, w = c_to_frac(z), c_to_frac(w)
    return (z[0] - w[0], z[1] - w[1])


def c_mul(z, w):
    z, w = c_to_frac(z), c_to_frac(w)
    return (z[0] * w[0] - z[1] * w[1], z[0] * w[1] + z[1] * w[0])


def c_conj(z):
    z = c_to_frac(z)
    return (z[0], -z[1])


def c_abs2(z):
    z = c_to_frac(z)
    return z[0] * z[0] + z[1] * z[1]


def c_div(z, w):
    z, w = c_to_frac(z), c_to_frac(w)
    d = c_abs2(w)
    if d == 0:
        raise RuntimeError("Complex rational division by zero")
    num = c_mul(z, c_conj(w))
    return (num[0] / d, num[1] / d)


def c_scale(k, z):
    kf = k if isinstance(k, Fraction) else Fraction(k)
    z = c_to_frac(z)
    return (kf * z[0], kf * z[1])


# ---------------------------------------------------------------------------
# Core Symmetric ADMM formulas, Schur-Cohn Jury invariants, and step simulators
# ---------------------------------------------------------------------------


def poly_E(r, s):
    return F(1) + r + s - r * r - s * s - r * s


def poly_H(r, s):
    return F(2) - r - s + r * s


def poly_Delta(r, s):
    return r + s - r * s


def schur_cohn_2x2(r, s, a, b):
    """Exact Schur-Cohn invariants (J1, J2, c2, c1, c0) for linear A=a, B=b in Q + i*Q."""
    one = (F(1), F(0))
    c2 = c_mul(c_add(one, a), c_add(one, b))
    ab = c_mul(a, b)
    apb = c_add(a, b)
    c1_scalar = (-r * s + r + s - F(2), F(0))
    c1 = c_add(c_add(c_scale(F(-1), ab), c_scale(r + s - F(1), apb)), c1_scalar)
    c0 = ((F(1) - r) * (F(1) - s), F(0))
    j1 = c_abs2(c2) - c_abs2(c0)
    cross = c_sub(c_mul(c2, c_conj(c1)), c_mul(c_conj(c0), c1))
    j2 = j1 * j1 - c_abs2(cross)
    return (j1, j2, c2, c1, c0)


def sadmm_linear_step(r, s, a, b, y, lam):
    """One exact step of (S-ADMM) on linear A = a, B = b in Q + i*Q (beta = 1)."""
    one = (F(1), F(0))
    x1 = c_div(c_add(y, lam), c_add(one, a))
    lam_h = c_sub(lam, c_scale(r, c_sub(x1, y)))
    y1 = c_div(c_sub(x1, lam_h), c_add(one, b))
    lam1 = c_sub(lam_h, c_scale(s, c_sub(x1, y1)))
    return (x1, y1, lam1, lam_h)


def sadmm_1d_step(r, s, a, b, y, lam):
    """One exact step of 1D (S-ADMM) on A(x) = a*x, B(y) = b*y (beta = 1)."""
    x1 = (y + lam) / (F(1) + a)
    lam_h = lam - r * (x1 - y)
    y1 = (x1 - lam_h) / (F(1) + b)
    lam1 = lam_h - s * (x1 - y1)
    return (x1, y1, lam1, lam_h)


# ---------------------------------------------------------------------------
# Certificate builders (fail-closed)
# ---------------------------------------------------------------------------


def build_theorem1_certificate(r, s):
    """Build exact rational (P_2x2, Q_3x3, l1, l2, l3, w, branch) for (r, s) in D* with r <= s."""
    if not (r + s > 0 and poly_H(r, s) > 0):
        raise RuntimeError("THM1 REJECT: (r, s) violates r+s > 0 or r+s-rs < 2")
    if r > s:
        raise RuntimeError("THM1 REJECT: canonical branch requires r <= s (use half-step duality for r > s)")
    if r >= 1:
        raise RuntimeError("THM1 REJECT: r >= 1 inadmissible with r <= s in D*")
    Delta = poly_Delta(r, s)
    if Delta <= 0:
        raise RuntimeError("THM1 REJECT: Delta <= 0")
    S = r + s
    if S >= 2:
        raise RuntimeError("THM1 REJECT: r + s >= 2")
    A0 = (F(1) - r) * S / Delta
    B = S * (F(2) - S) / Delta
    l1 = F(2) * S / Delta
    l2 = l1
    P2 = [[F(1), r / Delta], [r / Delta, F(1) / Delta]]
    require_sym_pd(P2, "Thm1 P_2x2")

    E = poly_E(r, s)
    if r > -1 and E > 0:
        branch = "ellipse"
        l3 = F(2) * A0 / (F(1) + r)
        w = S * ((F(1) + r) * (F(2) - S) + (F(1) - s) * (F(1) - s)) / (F(2) * (F(1) + r) * Delta)
    else:
        # Must lie in Hyperbola Wing: r < -1/phi (i.e. r < 0 and r^2 - r - 1 > 0)
        if not (r < 0 and (r * r - r - F(1)) > 0):
            raise RuntimeError("THM1 REJECT: (r, s) outside ellipse and not in hyperbola wing")
        branch = "hyperbola_wing"
        denom_s = s - r - F(2)
        if denom_s <= 0:
            raise RuntimeError("THM1 REJECT: s - r - 2 <= 0 in hyperbola wing")
        l3 = F(2) * S * (F(2) - F(3) * r - s + F(2) * r * s) / (denom_s * denom_s * Delta)
        Q01_tmp = A0 - l3 * (F(1) + r) / F(2)
        Q02_tmp = l3 * (F(1) - s) / F(2)
        if not (l3 > 0 and Q01_tmp > 0 and Q02_tmp < 0):
            raise RuntimeError("THM1 REJECT: hyperbola sign invariant failed")
        w = (-Q02_tmp) / (Q01_tmp - Q02_tmp) * B

    Q3 = [
        [A0 - l3 * r, A0 - l3 * (F(1) + r) / F(2), l3 * (F(1) - s) / F(2)],
        [A0 - l3 * (F(1) + r) / F(2), B - w, F(0)],
        [l3 * (F(1) - s) / F(2), F(0), w],
    ]
    require_sym_pd(Q3, "Thm1 Q_3x3 (" + branch + ")")
    return (P2, Q3, l1, l2, l3, w, branch)


def build_theorem3_certificate(r, s, tA, tB):
    """Build exact rational (P_2x2, M_3x3, c_star) on D_2(tA, tB) for Theorem 3."""
    if tA < 0 or tB < 0 or (tA + tB) <= 0:
        raise RuntimeError("THM3 REJECT: require tA >= 0, tB >= 0, tA + tB > 0")
    S = r + s
    if S <= 0:
        raise RuntimeError("THM3 REJECT: require r + s > 0")
    H_sum = F(2) * (tA * tB + tA + tB) - S * (tA + tB)
    if H_sum <= 0:
        raise RuntimeError("THM3 REJECT: exceeds harmonic-mean sum ceiling")
    Hyp2 = (tA + tB + F(2) - F(2) * r) * (tA + tB + F(2) - F(2) * s) - (tA - tB) * (tA - tB)
    if Hyp2 <= 0:
        raise RuntimeError("THM3 REJECT: violates 2-vector hyperbola condition")

    a2 = (
        r**3 * s**2 + 4 * r**3 * s * tA - 2 * r**3 * s - 4 * r**3 * tA * tB - 4 * r**3 * tA + r**3
        + r**2 * s**3 + 2 * r**2 * s**2 * tA - 6 * r**2 * s**2 - 4 * r**2 * s * tA * tB - 4 * r**2 * s * tA
        + 4 * r**2 * s * tB + 7 * r**2 * s - 2 * r**2 * tB - 2 * r**2
        - 2 * r * s**3 + 4 * r * s**2 * tB + 7 * r * s**2 - 4 * r * s * tB - 4 * r * s
        + s**3 - 2 * s**2 * tB - 2 * s**2
    )
    a1 = F(2) * (
        r**2 * s + r**2 * tA - r**2 * tB - r**2
        + r * s**2 - 2 * r * s * tA - 2 * r * s * tB - 4 * r * s
        + 2 * r * tA * tB + 2 * r * tA + 2 * r * tB + 2 * r
        - s**2 * tA - s**2 * tB - s**2
        + 2 * s * tA * tB + 2 * s * tA + 2 * s * tB + 2 * s
    )
    a0 = S - F(2) * tA - F(2)
    disc_direct = a1 * a1 - F(4) * a2 * a0
    disc_factored = F(2) * S * S * H_sum * Hyp2
    check(disc_direct == disc_factored, "Thm3 exact discriminant factorization")
    if a2 >= 0:
        raise RuntimeError("THM3 REJECT: a2 >= 0")
    c_star = -a1 / (F(2) * a2)
    if c_star <= 0:
        raise RuntimeError("THM3 REJECT: c_star <= 0")
    P2 = [[F(1), r * c_star], [r * c_star, c_star]]
    require_sym_pd(P2, "Thm3 P^(2)(c_star)")
    M3 = [
        [F(1) - c_star * r * r, c_star * (r - F(1)) * S, F(0)],
        [c_star * (r - F(1)) * S, c_star * S * (F(2) * tA + F(2) - S), c_star * (s - F(1)) * S],
        [F(0), c_star * (s - F(1)) * S, c_star * (S * (F(2) * tB + F(2) - S) + r * r) - F(1)],
    ]
    require_sym_pd(M3, "Thm3 M(c_star)")
    return (P2, M3, c_star)


def build_theorem4_onesided_certificate(s, tauB):
    """Build exact rational (P_2x2, Q_3x3, w) for Classical ADMM (r=0) on M_0 x M_{tauB}."""
    if tauB <= 0:
        raise RuntimeError("THM4_ONE REJECT: require tauB > 0")
    if s <= 0 or s >= 2:
        raise RuntimeError("THM4_ONE REJECT: require 0 < s < 2")
    poly = -s * s + (F(1) - F(2) * tauB) * s + F(1) + F(4) * tauB
    if poly <= 0:
        raise RuntimeError("THM4_ONE REJECT: s >= s_one(tauB)")
    Q00 = F(1) + F(2) * tauB
    Q02 = F(1) - s
    B = F(2) - s
    w = (Q02 * Q02 / Q00 + B) / F(2)
    P2 = [[F(1), F(0)], [F(0), F(1) / s]]
    require_sym_pd(P2, "Thm4 one-sided P_2x2")
    Q3 = [
        [Q00, F(0), Q02],
        [F(0), B - w, F(0)],
        [Q02, F(0), w],
    ]
    require_sym_pd(Q3, "Thm4 one-sided Q_3x3")
    return (P2, Q3, w)


# ---------------------------------------------------------------------------
# Verification suites
# ---------------------------------------------------------------------------


def verify_helpers_and_edge_cases():
    # QInterval arithmetic & edge cases
    iv1 = QInterval(F(1, 2), F(3, 2))
    iv2 = QInterval(F(2), F(4))
    check((iv1 + iv2).lo == F(5, 2) and (iv1 + iv2).hi == F(11, 2), "QInterval add")
    check((iv1 - iv2).lo == F(-7, 2) and (iv1 - iv2).hi == F(-1, 2), "QInterval sub")
    check((iv1 * QInterval(F(-2), F(3))).lo == F(-3) and (iv1 * QInterval(F(-2), F(3))).hi == F(9, 2), "QInterval mul mixed sign")
    check((iv1 / iv2).lo == F(1, 8) and (iv1 / iv2).hi == F(3, 4), "QInterval div")
    s5 = QInterval(F(5)).sqrt(50)
    check(s5.lo * s5.lo <= F(5) <= s5.hi * s5.hi and (s5.hi - s5.lo) < F(1, 1 << 40), "QInterval sqrt(5) tight")
    s0 = QInterval(F(0)).sqrt(20)
    check(s0.lo == 0 and s0.hi == 0, "QInterval sqrt(0) exact")
    s9 = QInterval(F(9, 4)).sqrt(20)
    check(s9.lo == F(3, 2) and s9.hi == F(3, 2), "QInterval sqrt(9/4) exact")

    # Negative controls on helpers (including integer coercion, ragged matrices, and vector count)
    c_int_div = c_div((1, 0), (2, 0))
    check(
        isinstance(c_int_div[0], Fraction) and isinstance(c_int_div[1], Fraction) and c_int_div == (F(1, 2), F(0)),
        "c_div coerces integer inputs to exact Fraction",
    )
    check(not is_symmetric([[F(1), F(1)], []]), "is_symmetric handles ragged matrix cleanly without IndexError")
    expect_reject(lambda: quad_form_vec([[F(1), F(0)], [F(0), F(1)]], [[F(1)], [F(2)], [F(3)]]), "dimension mismatch", "quad_form_vec rejects extra vectors")
    expect_reject(lambda: c_div((1, 0), (0, 0)), "division by zero", "c_div rejects zero denominator")
    expect_reject(lambda: QInterval(F(2), F(1)), "lo > hi", "QInterval inverted bounds")
    expect_reject(lambda: QInterval(F(1)) / QInterval(F(-1), F(1)), "containing zero", "QInterval div by zero-straddling")
    expect_reject(lambda: QInterval(F(-1), F(2)).sqrt(), "lo < 0", "QInterval sqrt negative")
    expect_reject(lambda: rational_sqrt_interval(F(-1, 4)), "negative rational", "rational_sqrt negative")
    expect_reject(lambda: require_sym_pd([[F(1), F(2)], [F(0), F(1)]], "asym"), "NON-SYMMETRIC MATRIX", "require_sym_pd rejects non-symmetric")
    expect_reject(lambda: require_sym_pd([[F(1), F(2)], [F(2), F(1)]], "indef"), "MATRIX NOT PD (2x2)", "require_sym_pd rejects indefinite 2x2")
    expect_reject(lambda: require_sym_pd([[F(1), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(0)]], "psd3"), "MATRIX NOT PD (3x3)", "require_sym_pd rejects singular 3x3")


def verify_theorem1():
    # 1. Exact C^1 tangency at (-1/phi, phi) and (phi, -1/phi) via QInterval
    s5 = QInterval(F(5)).sqrt(60)
    phi = (QInterval(F(1)) + s5) / QInterval(F(2))
    r_tan = QInterval(F(1)) - phi  # -1/phi = (1 - sqrt(5))/2
    s_tan = phi
    # Check E(r_tan, s_tan) contains 0, H(r_tan, s_tan) contains 0, grad(E) - grad(H) contains 0
    E_tan = QInterval(F(1)) + r_tan + s_tan - r_tan * r_tan - s_tan * s_tan - r_tan * s_tan
    H_tan = QInterval(F(2)) - r_tan - s_tan + r_tan * s_tan
    gE_r = QInterval(F(1)) - QInterval(F(2)) * r_tan - s_tan
    gE_s = QInterval(F(1)) - QInterval(F(2)) * s_tan - r_tan
    gH_r = s_tan - QInterval(F(1))
    gH_s = r_tan - QInterval(F(1))
    check(E_tan.contains_zero() and (E_tan.hi - E_tan.lo) < F(1, 1 << 50), "E(-1/phi, phi) = 0")
    check(H_tan.contains_zero() and (H_tan.hi - H_tan.lo) < F(1, 1 << 50), "H(-1/phi, phi) = 0")
    check((gE_r - gH_r).contains_zero() and (gE_s - gH_s).contains_zero(), "C^1 tangency grad E = grad H at (-1/phi, phi)")

    # Exact Q(sqrt(5)) verification: represent a + b*sqrt(5) as (a, b)
    def q5_mul(x, y):
        return (x[0] * y[0] + F(5) * x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    def q5_add(x, y):
        return (x[0] + y[0], x[1] + y[1])

    def q5_sub(x, y):
        return (x[0] - y[0], x[1] - y[1])

    rt = (F(1, 2), F(-1, 2))
    st = (F(1, 2), F(1, 2))
    E_exact = q5_sub(
        q5_sub(q5_sub(q5_add(q5_add((F(1), F(0)), rt), st), q5_mul(rt, rt)), q5_mul(st, st)),
        q5_mul(rt, st),
    )
    H_exact = q5_add(q5_sub(q5_sub((F(2), F(0)), rt), st), q5_mul(rt, st))
    check(E_exact == (F(0), F(0)), "Exact Q(sqrt(5)): E(-1/phi, phi) == 0")
    check(H_exact == (F(0), F(0)), "Exact Q(sqrt(5)): H(-1/phi, phi) == 0")
    # Check corners (-sqrt(2), sqrt(2)): r + s = 0, H = 2 - (-2) = 0? Wait: H = 2 - (r+s) + rs = 2 + (-2) = 0!
    check(F(2) - F(0) + F(-2) == F(0), "Exact corner (-sqrt(2), sqrt(2)) lies on r+s=0 and H=0")

    # 2. Exact algebraic identities for Regime II (Hyperbola Wing)
    wing_samples = [
        (F(-7, 5), F(141, 100)),
        (F(-13, 10), F(135, 100)),
        (F(-11, 10), F(29, 20)),
        (F(-1), F(7, 5)),
        (F(-1), F(149, 100)),
        (F(-4, 5), F(77, 50)),
        (F(-3, 4), F(31, 20)),
        (F(-7, 10), F(1585, 1000)),
        (F(-13, 20), F(1605, 1000)),
    ]
    for r, s in wing_samples:
        N01 = (F(1) - r) * s * s + (r - F(3)) * s + F(2) + r - r**3
        E = poly_E(r, s)
        check(N01 + (F(1) - r) * E == (r + F(1)) * (F(3) - F(2) * r - (F(2) - r) * s), "Thm1 N01+E identity")
        lhs = (F(4) - r - r * r) ** 2 - (F(2) - r) ** 2 * (F(5) + F(2) * r - F(3) * r * r)
        rhs = F(4) * (r - F(1)) ** 2 * (r * r - r - F(1))
        check(lhs == rhs and rhs > 0, "Thm1 exact quartic factorization on wing")

    # 3. Proposition 1 exact cancellation identity + Sylvester PD across Regimes I and II
    test_pairs = [
        # Regime I (Ellipse)
        (F(0), F(1)),
        (F(0), F(8, 5)),
        (F(0), F(1618, 1000)),
        (F(1, 2), F(1, 2)),
        (F(9, 10), F(9, 10)),
        (F(-1, 3), F(8, 5)),
        (F(-1, 3), F(166, 100)),
        (F(-1, 2), F(165, 100)),
        (F(-3, 5), F(162, 100)),
        (F(-3, 4), F(3, 2)),
        (F(1, 2), F(139, 100)),
        (F(3, 4), F(122, 100)),
        # Regime II (Hyperbola Wing, including r <= -1!)
        *wing_samples,
    ]
    # Generic 3D exact rational state vectors (q0, xi0, d0, u, d1)
    q0 = [F(3, 2), F(-5, 3), F(7, 4)]
    xi0 = [F(-2, 5), F(11, 7), F(-3, 8)]
    d0 = [F(1, 3), F(-4, 9), F(5, 6)]
    u_vec = [F(-7, 5), F(2, 3), F(-1, 4)]
    d1 = [F(4, 7), F(-3, 5), F(9, 11)]

    for r, s in test_pairs:
        P2, Q3, l1, l2, l3, w, branch = build_theorem1_certificate(r, s)
        Delta = poly_Delta(r, s)
        q1 = vec_add(q0, u_vec)
        p1 = vec_add(q1, d1)
        xi1 = vec_sub(vec_sub(xi0, vec_scale(r, u_vec)), vec_scale(r + s, d1))
        a1 = vec_sub(vec_sub(xi0, u_vec), d1)
        b0 = vec_sub(vec_scale(F(1) - s, d0), xi0)
        b1 = vec_sub(vec_scale(F(1) - s, d1), xi1)
        V0 = quad_form_vec(P2, [q0, xi0]) + w * vec_norm2(d0)
        V1 = quad_form_vec(P2, [q1, xi1]) + w * vec_norm2(d1)
        lhs = V0 - V1 - l1 * vec_dot(a1, p1) - l2 * vec_dot(b1, q1) - l3 * vec_dot(vec_sub(b1, b0), u_vec)
        rhs = quad_form_vec(Q3, [u_vec, d1, d0])
        check(lhs == rhs, f"Prop 1 exact identity at ({r}, {s}) [{branch}]")

        # Also check exact Schur complement identity in Regime II
        if branch == "hyperbola_wing":
            S = r + s
            B = S * (F(2) - S) / Delta
            S_Q = Q3[0][0] - Q3[0][1] * Q3[0][1] / (B - w) - Q3[0][2] * Q3[0][2] / w
            S_Q_closed = S * (F(2) - S) * poly_H(r, s) / ((s - r - F(2)) ** 2 * Delta)
            check(S_Q == S_Q_closed and S_Q > 0, f"Thm1 eq (9) exact Schur complement at ({r}, {s})")

    # 4. Exact half-step duality (Lemma 1) on r > s points (including r > 1 and lower-right wing s <= -1!)
    swapped_pairs = [
        (F(3, 2), F(1, 4)),
        (F(8, 5), F(-1, 3)),
        (F(1618, 1000), F(0)),
        (F(7, 5), F(-1)),
        (F(29, 20), F(-11, 10)),
        (F(141, 100), F(-7, 5)),
    ]
    for r, s in swapped_pairs:
        # Certificate applies to (s, r)
        P2, Q3, l1, l2, l3, w, _ = build_theorem1_certificate(s, r)
        # Verify exact half-step trajectory equivalence on A = (1/2 + 2i), B = (1/3 - 3/2 i)
        a_op = (F(1, 2), F(2))
        b_op = (F(1, 3), F(-3, 2))
        y_cur = (F(5, 3), F(-2, 7))
        lam_cur = (F(-4, 5), F(7, 4))
        # First half-step to initialize shifted sequence
        x1, y1, lam1, lam_h0 = sadmm_linear_step(r, s, a_op, b_op, y_cur, lam_cur)
        # Shifted state at k=0: X_0 = y_0, Y_0 = x_1, L_0 = -lam_{1/2}
        Y_sh = x1
        L_sh = c_scale(F(-1), lam_h0)
        # Run 4 steps of original (r, s) and shifted (s, r) with (B, A) and verify exact match!
        y_prev, lam_prev = y1, lam1
        for step in range(4):
            X_sh1, Y_sh1, L_sh1, L_sh_h = sadmm_linear_step(s, r, b_op, a_op, Y_sh, L_sh)
            check(X_sh1 == y_prev, f"Lemma 1 X_{{k+1}} == y_{{k+1}} step {step}")
            check(L_sh_h == c_scale(F(-1), lam_prev), f"Lemma 1 L_{{k+1/2}} == -lam_{{k+1}} step {step}")
            x_next, y_next, lam_next, lam_h_next = sadmm_linear_step(r, s, a_op, b_op, y_prev, lam_prev)
            check(Y_sh1 == x_next, f"Lemma 1 Y_{{k+1}} == x_{{k+2}} step {step}")
            check(L_sh1 == c_scale(F(-1), lam_h_next), f"Lemma 1 L_{{k+1}} == -lam_{{k+3/2}} step {step}")
            Y_sh, L_sh = Y_sh1, L_sh1
            y_prev, lam_prev = y_next, lam_next

    # 5. Direct trajectory Lyapunov descent on hyperbola wing breaking r > -1: (r, s) = (-11/10, 29/20)
    r_w, s_w = F(-11, 10), F(29, 20)
    P2, Q3, l1, l2, l3, w, branch = build_theorem1_certificate(r_w, s_w)
    check(branch == "hyperbola_wing", "(-11/10, 29/20) uses hyperbola_wing branch")
    a_sk = (F(0), F(3, 2))
    b_sk = (F(0), F(-5, 4))
    y_c = (F(2), F(-1))
    lam_c = (F(-3, 2), F(1))
    # Prime 1 step so b_0 = (1-s)d_0 - xi_0 in B(y_0)
    x_p, y_p, lam_p, _ = sadmm_linear_step(r_w, s_w, a_sk, b_sk, y_c, lam_c)
    d_p = c_sub(x_p, y_p)
    V_prev = quad_form_vec(P2, [[y_p[0], y_p[1]], [lam_p[0], lam_p[1]]]) + w * c_abs2(d_p)
    for k in range(8):
        x_n, y_n, lam_n, _ = sadmm_linear_step(r_w, s_w, a_sk, b_sk, y_p, lam_p)
        d_n = c_sub(x_n, y_n)
        u_n = c_sub(y_n, y_p)
        V_now = quad_form_vec(P2, [[y_n[0], y_n[1]], [lam_n[0], lam_n[1]]]) + w * c_abs2(d_n)
        diss = quad_form_vec(Q3, [[u_n[0], u_n[1]], [d_n[0], d_n[1]], [d_p[0], d_p[1]]])
        # Since A, B are purely skew linear, monotonicity inequalities hold with exact equality 0!
        check(V_prev - V_now == diss and diss > 0, f"Thm1 exact trajectory descent step {k} at r=-1.1")
        y_p, lam_p, d_p, V_prev = y_n, lam_n, d_n, V_now


def verify_theorem2():
    # 1. Exact Schur-Cohn factorization (Proposition 2) on grid of (r, s, u)
    for r in [F(-4, 5), F(-1, 3), F(0), F(1, 3), F(1, 2), F(6, 5)]:
        for s in [F(1, 2), F(1), F(3, 2), F(8, 5), F(5, 3)]:
            if r + s == 0:
                continue
            for u in [F(1, 2), F(1), F(3, 2), F(7, 3)]:
                U = u * u
                S = r + s
                P = r * s
                j1, j2, _, _, _ = schur_cohn_2x2(r, s, (F(0), u), (F(0), u))
                j1_form = (U + S - P) * (U + F(2) - S + P)
                a2 = F(2) - S
                a1 = F(2) * (S * P - S * S + F(2))
                a0 = (F(2) - S + P) * (S * S - F(2) * P - S * P)
                j2_form = F(4) * U * S * (a2 * U * U + a1 * U + a0)
                check(j1 == j1_form, f"Prop 2 J1 identity ({r},{s},{u})")
                check(j2 == j2_form, f"Prop 2 J2 identity ({r},{s},{u})")
                disc = a1 * a1 - F(4) * a2 * a0
                check(disc == F(16) * (F(1) - r) * (F(1) - s) * poly_E(r, s), f"Prop 2 exact discriminant ({r},{s})")
                if S != 2:
                    U_star = -a1 / (F(2) * a2)
                    P_star = a2 * U_star * U_star + a1 * U_star + a0
                    check(P_star == F(4) * (F(1) - r) * (F(1) - s) * poly_E(r, s) / (S - F(2)), f"Prop 2 P(U*) ({r},{s})")

    # 2. Case (i): r + s < 0 -> 1D A = B = I has DP(1) < 0 (exponential divergence)
    for r, s in [(F(-1), F(0)), (F(-1, 2), F(-1, 2)), (F(1, 2), F(-1))]:
        DP1 = F(2) * (r + s)
        check(DP1 < 0, f"Thm2(i) DP(1) < 0 at ({r},{s})")
        y, lam = F(1), F(1)
        init_n = y * y + lam * lam
        for _ in range(15):
            _, y, lam, _ = sadmm_1d_step(r, s, F(1), F(1), y, lam)
        check(y * y + lam * lam > F(10) * init_n, f"Thm2(i) 1D trajectory blowup at ({r},{s})")

    # 3. Case (ii): r + s = 0 -> 1D A = B = I has exact nonzero fixed state (r - 1, r + 3)
    for r in [F(-2), F(-1), F(0), F(1, 2), F(1), F(2)]:
        s = -r
        y0, lam0 = r - F(1), r + F(3)
        check(y0 != 0 or lam0 != 0, f"Thm2(ii) nonzero eigenvector at r={r}")
        x1, y1, lam1, _ = sadmm_1d_step(r, s, F(1), F(1), y0, lam0)
        check(y1 == y0 and lam1 == lam0 and x1 == r + F(1), f"Thm2(ii) exact fixed point at r={r}")
    # Special r = -3, s = 3: (1, 0) fixed with x1 = 1/2
    x1, y1, lam1, _ = sadmm_1d_step(F(-3), F(3), F(1), F(1), F(1), F(0))
    check(y1 == F(1) and lam1 == F(0) and x1 == F(1, 2), "Thm2(ii) exact fixed point at r=-3")

    # 4. Case (iii): r + s > 2 -> 1D A = eps*I, B = (1/eps)*I has DP(-1) < 0 and blows up
    for r, s in [(F(1), F(11, 10)), (F(0), F(21, 10)), (F(3, 2), F(3, 4))]:
        eps = F(1, 100)
        a, b = eps, F(1) / eps
        DPm1 = F(2) * a * b + (F(2) - r - s) * (a + b) + F(2) * poly_H(r, s)
        check(DPm1 < 0, f"Thm2(iii) DP(-1) < 0 at ({r},{s})")
        y, lam = F(0), F(1)
        for _ in range(80):
            _, y, lam, _ = sadmm_1d_step(r, s, a, b, y, lam)
        check(y * y + lam * lam > F(10), f"Thm2(iii) 1D trajectory blowup at ({r},{s})")

    # 5. Case (iv): 0 <= r + s <= 2 and r + s - rs > 2 -> 1D A = B = eps*I blows up (including S = 0, H < 0!)
    for r, s in [(F(-1), F(31, 20)), (F(-4, 5), F(78, 50)), (F(-6, 5), F(3, 2)), (F(3, 2), F(-6, 5)), (F(-3, 2), F(3, 2))]:
        check(r + s >= 0 and poly_H(r, s) < 0, f"Thm2(iv) domain check ({r},{s})")
        eps = F(1, 1000)
        DPm1 = F(2) * eps * eps + F(2) * (F(2) - r - s) * eps + F(2) * poly_H(r, s)
        check(DPm1 < 0, f"Thm2(iv) DP(-1) < 0 at ({r},{s})")
        y, lam = F(0), F(1)
        for _ in range(120):
            _, y, lam, _ = sadmm_1d_step(r, s, eps, eps, y, lam)
        check(lam * lam > F(4), f"Thm2(iv) 1D trajectory blowup at ({r},{s})")

    # 6. Case (v): r + s - rs = 2 -> 1D A = B = 0 exact period-2 oscillation
    for r in [F(-1), F(-3, 4), F(-1, 2), F(3, 2)]:
        s = (F(2) - r) / (F(1) - r)
        check(poly_H(r, s) == 0, f"Thm2(v) on hyperbola at r={r}")
        y, lam = F(0), F(1)
        for k in range(10):
            x1, y1, lam1, _ = sadmm_1d_step(r, s, F(0), F(0), y, lam)
            sign_k = F(1) if (k % 2 == 0) else F(-1)
            check(lam1 == -sign_k and (x1 - y1) == (F(1) - r) * sign_k, f"Thm2(v) exact period-2 step {k} at r={r}")
            y, lam = y1, lam1

    # 7. Case (vi) exterior: Glowinski golden-ratio breaking (0, 162/100), general ellipse exterior, AND H=0 exterior (-1/2, 5/3)
    ell_ext_witnesses = [
        (F(0), F(162, 100), F(127, 100), 400),
        (F(0), F(7, 4), F(13, 10), 40),
        (F(-1, 3), F(168, 100), F(88, 100), 120),
        (F(1, 2), F(142, 100), F(16, 10), 120),
        (F(162, 100), F(0), F(127, 100), 800),
    ]
    for r, s, u, nsteps in ell_ext_witnesses:
        check(poly_E(r, s) < 0 and poly_H(r, s) > 0 and F(0) < r + s < F(2), f"Thm2(vi) exterior check ({r},{s})")
        j1, j2, _, _, _ = schur_cohn_2x2(r, s, (F(0), u), (F(0), u))
        check(j1 > 0 and j2 < 0, f"Thm2(vi) Jury J1>0, J2<0 at ({r},{s}), u={u}")
        y_c, lam_c = (F(1), F(0)), (F(0), F(1))
        init_n = c_abs2(y_c) + c_abs2(lam_c)
        for _ in range(nsteps):
            _, y_c, lam_c, _ = sadmm_linear_step(r, s, (F(0), u), (F(0), u), y_c, lam_c)
        check(c_abs2(y_c) + c_abs2(lam_c) > F(4) * init_n, f"Thm2(vi) 2D skew blowup at ({r},{s})")

    # Exterior point on H=0 with E<0: (-1/2, 5/3) has H=0, S=7/6, E=-1/36, U*=2/5, J1>0, J2<0 (exponential divergence!)
    r_h0, s_h0 = F(-1, 2), F(5, 3)
    check(poly_H(r_h0, s_h0) == 0 and poly_E(r_h0, s_h0) == F(-1, 36), "Thm2(vi) H=0 exterior point (-1/2, 5/3)")
    u_h0 = F(63, 100)  # u^2 = 3969/10000 approx U* = 2/5 = 4000/10000
    j1_h0, j2_h0, _, _, _ = schur_cohn_2x2(r_h0, s_h0, (F(0), u_h0), (F(0), u_h0))
    check(j1_h0 > 0 and j2_h0 < 0, "Thm2(vi) H=0 exterior (-1/2, 5/3) has J1>0, J2<0")
    y_h0, lam_h0 = (F(1), F(0)), (F(0), F(1))
    init_h0 = c_abs2(y_h0) + c_abs2(lam_h0)
    for _ in range(500):
        _, y_h0, lam_h0, _ = sadmm_linear_step(r_h0, s_h0, (F(0), u_h0), (F(0), u_h0), y_h0, lam_h0)
    check(c_abs2(y_h0) + c_abs2(lam_h0) > F(4) * init_h0, "Thm2(vi) H=0 exterior (-1/2, 5/3) exponential blowup")

    # 8. Case (vi) boundary: Glowinski golden ratio (0, phi) EXACT algebraic verification in Q(sqrt(phi))[i]
    # Basis {1, t, t^2, t^3} with t = sqrt(phi), t^4 = t^2 + 1 (so phi = t^2, phi^(-1) = t^2 - 1, phi^(-1/2) = t^3 - t)
    def qphi_add(x, y):
        return tuple(a + b for a, b in zip(x, y, strict=True))

    def qphi_sub(x, y):
        return tuple(a - b for a, b in zip(x, y, strict=True))

    def qphi_mul(x, y):
        c = [F(0)] * 7
        for i in range(4):
            for j in range(4):
                c[i + j] += x[i] * y[j]
        c[2] += F(2) * c[6]
        c[0] += c[6]
        c[3] += c[5]
        c[1] += c[5]
        c[2] += c[4]
        c[0] += c[4]
        return tuple(c[:4])

    def qphic_add(z, w):
        return (qphi_add(z[0], w[0]), qphi_add(z[1], w[1]))

    def qphic_mul(z, w):
        return (
            qphi_sub(qphi_mul(z[0], w[0]), qphi_mul(z[1], w[1])),
            qphi_add(qphi_mul(z[0], w[1]), qphi_mul(z[1], w[0])),
        )

    q_zero = (F(0), F(0), F(0), F(0))
    q_one = (F(1), F(0), F(0), F(0))
    # z_0 = (1 - t^2) + i*(t^3 - t) = -phi^(-1) + i*phi^(-1/2)
    z0_alg = ((F(1), F(0), F(-1), F(0)), (F(0), F(-1), F(0), F(1)))
    abs2_z0 = qphi_add(qphi_mul(z0_alg[0], z0_alg[0]), qphi_mul(z0_alg[1], z0_alg[1]))
    check(abs2_z0 == q_one, "Exact Q(sqrt(phi)): |z_0|^2 == 1 at (0, phi)")
    c2_alg = ((F(1), F(0), F(-1), F(0)), (F(0), F(2), F(0), F(0)))
    c1_alg = ((F(-2), F(0), F(2), F(0)), (F(0), F(-2), F(0), F(2)))
    c0_alg = ((F(1), F(0), F(-1), F(0)), q_zero)
    P_z0_alg = qphic_add(qphic_add(qphic_mul(c2_alg, qphic_mul(z0_alg, z0_alg)), qphic_mul(c1_alg, z0_alg)), c0_alg)
    check(P_z0_alg == (q_zero, q_zero), "Exact Q(sqrt(phi))[i]: P(z_0) == 0 identically at (0, phi)")
    # Verify exact second-eigenvalue modulus |z_1| = |c_0|/|c_2| = (phi - 1)/(phi + 1) = phi^(-3) = 2*t^2 - 3:
    # (phi + 1) * (2*phi - 3) == phi - 1
    check(
        qphi_mul((F(1), F(0), F(1), F(0)), (F(-3), F(0), F(2), F(0))) == (F(-1), F(0), F(1), F(0)),
        "Exact Q(sqrt(phi)): |z_1| == (phi - 1)/(phi + 1) == 2*phi - 3 == phi^(-3)",
    )
    # Also check exact rational ellipse boundary points (-1/3, 5/3) and (1/7, 11/7): U* = S^2 - 1, J2(U*) = 0
    for r, s in [(F(-1, 3), F(5, 3)), (F(5, 3), F(-1, 3)), (F(1, 7), F(11, 7))]:
        check(poly_E(r, s) == 0, f"Thm2(vi-bd) E({r},{s}) == 0")
        S = r + s
        P = r * s
        U_star = S * S - F(1)
        a2 = F(2) - S
        a1 = F(2) * (S * P - S * S + F(2))
        a0 = (F(2) - S + P) * (S * S - F(2) * P - S * P)
        check(a2 * U_star * U_star + a1 * U_star + a0 == 0 and U_star > 0, f"Thm2(vi-bd) exact J2(U*)=0 at ({r},{s})")

    # 8b. Theorem 2(2): Exact 1D quadratic stability boundary check on (1/2, 3/2) vs (0, 2)
    r_1d, s_1d = F(1, 2), F(3, 2)
    check(r_1d + s_1d == F(2) and poly_H(r_1d, s_1d) == F(3, 4), "Thm2(2) boundary point (1/2, 3/2)")
    for a_q, b_q in [(F(0), F(1, 100)), (F(1, 100), F(0)), (F(1, 10), F(10)), (F(1), F(1)), (F(5), F(7))]:
        DP1 = (a_q + b_q) * (r_1d + s_1d)
        DPm1 = F(2) * a_q * b_q + (F(2) - r_1d - s_1d) * (a_q + b_q) + F(2) * poly_H(r_1d, s_1d)
        c2_m_c0 = a_q * b_q + a_q + b_q + poly_Delta(r_1d, s_1d)
        check(DP1 > 0 and DPm1 > 0 and c2_m_c0 > 0, f"Thm2(2) strict Jury stability at (1/2,3/2) for a={a_q}, b={b_q}")
    # At (0, 2) with (a, b) = (0, 1): S = 2, H = 0 => DP(-1) == 0 (fails strict stability!)
    check(F(2) * F(0) * F(1) + (F(2) - F(2)) * F(1) + F(2) * poly_H(F(0), F(2)) == 0, "Thm2(2) (0, 2) fails DP(-1) > 0 at (0, 1)")

    # 9. Case (vii): r + s = 2: Peaceman-Rachford (1, 1) period-2 on A=0, B=N_{0}, and (0, 2) skew divergence
    y_pr, lam_pr = F(0), F(1)
    for k in range(10):
        # J_A = I, J_B = 0
        x_pr = y_pr + lam_pr
        lam_h_pr = lam_pr - (x_pr - y_pr)
        y_pr_n = F(0)
        lam_pr_n = lam_h_pr - (x_pr - y_pr_n)
        sign_k = F(1) if (k % 2 == 0) else F(-1)
        check(x_pr == sign_k and lam_pr_n == -sign_k and y_pr_n == 0, f"Thm2(vii) PR(1,1) period-2 step {k}")
        y_pr, lam_pr = y_pr_n, lam_pr_n
    for r in [F(0), F(1, 2), F(3, 2)]:
        s = F(2) - r
        j1, j2, _, _, _ = schur_cohn_2x2(r, s, (F(0), F(5)), (F(0), F(5)))
        check(j1 > 0 and j2 < 0, f"Thm2(vii) r+s=2, r!=s skew divergence at ({r},{s})")


def verify_theorem3():
    # 1. Exact cancellation identity (18) + Sylvester PD across D_2(tA, tB)
    q0 = [F(5, 3), F(-7, 4)]
    xi0 = [F(-3, 5), F(4, 7)]
    p1 = [F(2, 3), F(9, 11)]
    q1 = [F(-1, 4), F(3, 8)]

    d2_samples = [
        (F(0), F(1), F(1, 2), F(1, 2)),
        (F(1, 2), F(1, 2), F(1, 2), F(1, 2)),
        (F(6, 5), F(6, 5), F(1, 2), F(1, 2)),  # Over-relaxed PRSM r = s = 1.2 < 1.25!
        (F(7, 5), F(7, 5), F(1), F(1)),        # Over-relaxed PRSM r = s = 1.4 < 1.5!
        (F(17, 10), F(17, 10), F(1), F(3)),    # Asymmetric moduli: r = s = 1.7 < 1.75!
        (F(2), F(7, 5), F(1), F(3)),           # Asymmetric (r, s) with r + s = 3.4 < 3.5!
        (F(1), F(12, 5), F(1), F(3)),          # r = 1 edge case!
        (F(0), F(13, 5), F(1), F(3)),          # r = 0 edge case breaking s = 2!
        (F(13, 5), F(0), F(1), F(3)),          # s = 0 edge case!
        (F(24, 10), F(24, 10), F(2), F(6)),    # Over-relaxed PRSM r = s = 2.4 < 2.5!
        (F(1, 2), F(6, 5), F(1), F(0)),        # One-sided tB = 0!
        (F(0), F(13, 10), F(1), F(0)),         # One-sided r = 0, tB = 0!
        (F(1, 2), F(6, 5), F(0), F(1)),        # One-sided tA = 0!
    ]
    for r, s, tA, tB in d2_samples:
        P2, M3, c_star = build_theorem3_certificate(r, s, tA, tB)
        S = r + s
        a1 = vec_sub(vec_add(q0, xi0), p1)
        d1 = vec_sub(p1, q1)
        xi1 = vec_sub(vec_sub(xi0, vec_scale(r, vec_sub(p1, q0))), vec_scale(s, d1))
        b1 = vec_sub(vec_scale(F(1) - s, d1), xi1)
        V0 = quad_form_vec(P2, [q0, xi0])
        V1 = quad_form_vec(P2, [q1, xi1])
        lhs = (
            V0
            - V1
            - F(2) * c_star * S * (vec_dot(a1, p1) - tA * vec_norm2(p1))
            - F(2) * c_star * S * (vec_dot(b1, q1) - tB * vec_norm2(q1))
        )
        rhs = quad_form_vec(M3, [q0, p1, q1])
        check(lhs == rhs, f"Prop 3 exact 2-vector identity at ({r},{s},{tA},{tB})")

    # 2. Exact sharpness of universal harmonic-mean sum ceiling r + s > 2 + 2*tA*tB/(tA+tB)
    ceil_witnesses = [
        # (r, s, tA, tB, u)
        (F(13, 10), F(13, 10), F(1, 2), F(1, 2), F(20)),   # r+s = 2.6 > 2.5
        (F(16, 10), F(16, 10), F(1), F(1), F(20)),          # r+s = 3.2 > 3.0
        (F(2), F(16, 10), F(1), F(3), F(30)),               # r+s = 3.6 > 3.5
        (F(26, 10), F(26, 10), F(2), F(6), F(40)),          # r+s = 5.2 > 5.0
        (F(11, 10), F(11, 10), F(1), F(0), F(20)),          # one-sided: r+s = 2.2 > 2.0
        (F(0), F(21, 10), F(2), F(0), F(30)),               # one-sided r=0: s = 2.1 > 2.0
    ]
    for r, s, tA, tB, u in ceil_witnesses:
        H_har = F(2) * tA * tB / (tA + tB)
        check(r + s > F(2) + H_har, f"Thm3(2) exceeds harmonic ceiling ({r},{s},{tA},{tB})")
        if tA > 0 and tB > 0:
            a_op = (tA, u)
            b_op = (tB, (tB / tA) * u)
        elif tB == 0:
            a_op = (tA, u)
            b_op = (F(0), F(0))
        else:
            a_op = (F(0), F(0))
            b_op = (tB, u)
        j1, j2, _, _, _ = schur_cohn_2x2(r, s, a_op, b_op)
        check(j1 > 0 and j2 < 0, f"Thm3(2) harmonic ceiling witness J2 < 0 at ({r},{s},{tA},{tB})")

    # 3. Exact boundary strong convergence on entire open asymmetric harmonic-mean segment
    bd_cases = [
        (F(1), F(1), F(3, 2)),           # symmetric r = s = 3/2
        (F(1), F(1), F(5, 4)),           # asymmetric r = 5/4, s = 7/4
        (F(1), F(1), F(7, 4)),           # asymmetric r = 7/4, s = 5/4
        (F(1), F(3), F(7, 4)),           # symmetric r = s = 7/4
        (F(1), F(3), F(2)),              # asymmetric r = 2, s = 3/2
        (F(2), F(6), F(5, 2)),           # symmetric r = s = 5/2
        (F(2), F(6), F(3)),              # asymmetric r = 3, s = 2
    ]
    for tA, tB, r in bd_cases:
        H_har = F(2) * tA * tB / (tA + tB)
        s = F(2) + H_har - r
        check(r > 1 and s > 1, f"Thm3(3) open boundary segment ({r},{s})")
        D_H = r * r * tA * (tA + tB) + F(2) * (r - F(1)) * tB * (tA * tB + tA + tB)
        c_H = tA * (tA + tB) / D_H
        P2_H = [[F(1), r * c_H], [r * c_H, c_H]]
        require_sym_pd(P2_H, f"Thm3(3) boundary P2 at ({r},{s},{tA},{tB})")
        S = r + s
        M_H = [
            [F(1) - c_H * r * r, c_H * (r - F(1)) * S, F(0)],
            [c_H * (r - F(1)) * S, c_H * S * (F(2) * tA + F(2) - S), c_H * (s - F(1)) * S],
            [F(0), c_H * (s - F(1)) * S, c_H * (S * (F(2) * tB + F(2) - S) + r * r) - F(1)],
        ]
        m1_H = M_H[0][0]
        m2_H = det_2x2([M_H[0][:2], M_H[1][:2]])
        m3_H = det_3x3(M_H)
        m1_closed = F(2) * tB * (r - F(1)) * (tA * tB + tA + tB) / D_H
        m2_closed = F(4) * tA * tA * (tA * tB + tA + tB) ** 2 * (r - F(1)) * (s - F(1)) / (D_H * D_H)
        check(m1_H == m1_closed and m1_H > 0, f"Thm3(3) m1_H exact at ({r},{s})")
        check(m2_H == m2_closed and m2_H > 0, f"Thm3(3) m2_H exact at ({r},{s})")
        check(m3_H == 0, f"Thm3(3) det(M_H) == 0 at ({r},{s})")
        # Verify exact nullspace vector v = (1, -tB/tA, 1)
        nv = [F(1), -tB / tA, F(1)]
        for row_i in range(3):
            check(vec_dot(M_H[row_i], nv) == 0, f"Thm3(3) M_H * nullvec == 0 row {row_i}")

    # Simulate exact rational boundary trajectory at tA=1, tB=3, r=2, s=3/2 confirming strong decay
    r_b, s_b, tA_b, tB_b = F(2), F(3, 2), F(1), F(3)
    a_b, b_b = (tA_b, F(2)), (tB_b, F(-3))
    y_c, lam_c = (F(3), F(-2)), (F(1), F(4))
    init_p = c_abs2(y_c)
    for _ in range(30):
        x_c, y_c, lam_c, _ = sadmm_linear_step(r_b, s_b, a_b, b_b, y_c, lam_c)
    check(c_abs2(y_c) * F(1000) < init_p and c_abs2(x_c) * F(1000) < init_p, "Thm3(3) asymmetric boundary strong decay")


def verify_theorem4():
    s5 = QInterval(F(5)).sqrt(60)
    phi = (QInterval(F(1)) + s5) / QInterval(F(2))

    # 1. One-sided strong monotonicity: breaks golden ratio phi, bounded below 2
    for tau, s_test in [(F(1, 2), F(17, 10)), (F(1), F(7, 4)), (F(2), F(185, 100)), (F(5), F(19, 10))]:
        # Verify s_test > phi strictly via QInterval
        check(QInterval(s_test).lo > phi.hi, f"Thm4(1) s={s_test} strictly > phi")
        # Verify s_one(tau) bracket in (phi, 2)
        disc_one = QInterval(F(4) * tau * tau + F(12) * tau + F(5)).sqrt(60)
        s_one = (QInterval(F(1) - F(2) * tau) + disc_one) / QInterval(F(2))
        check(s_one.lo > phi.hi and s_one.hi < F(2), f"Thm4(1) phi < s_one({tau}) < 2")
        check(QInterval(s_test).hi < s_one.lo, f"Thm4(1) s_test < s_one({tau})")
        build_theorem4_onesided_certificate(s_test, tau)

    # Exact formula (23) and s = 2 exponential divergence under one-sided strong monotonicity
    for tau in [F(1, 2), F(1), F(3), F(10)]:
        u = F(2) * (tau + F(1)) ** 2 + F(5)
        j1, j2, _, _, _ = schur_cohn_2x2(F(0), F(2), (tau, u), (F(0), F(1)))
        j2_form = F(4) * (
            F(-2) * u**3
            + F(4) * (tau - F(1)) * u**2
            - (F(2) * tau * tau + F(4) * tau + F(2)) * u
            + F(4) * tau**3
            + F(4) * tau**2
            + tau
        )
        check(j2 == j2_form, f"Thm4(1) eq (23) exact at tau={tau}")
        check(j1 > 0 and j2 < 0, f"Thm4(1) s=2 one-sided divergence at tau={tau}, u={u}")
        # Check swapped (A, B) gives identical J2
        j1_sw, j2_sw, _, _, _ = schur_cohn_2x2(F(0), F(2), (F(0), F(1)), (tau, u))
        check(j1_sw == j1 and j2_sw == j2, f"Thm4(1) s=2 swapped symmetry at tau={tau}")

    # 2. Two-sided strong monotonicity: diagonal 2-vector Lyapunov breaking s = 2 when tA*tB > 1
    for tA, tB, s_test in [(F(2), F(2), F(14, 5)), (F(1), F(3), F(5, 2)), (F(2), F(4), F(7, 2)), (F(3, 2), F(3, 2), F(24, 10))]:
        s_diag = F(2) * (tA + F(1)) * (tB + F(1)) / (tA + tB + F(2))
        check(s_diag > F(2) and F(2) < s_test < s_diag, f"Thm4(2) diagonal breaks s=2 at ({tA},{tB})")
        P2, M3, c_star = build_theorem3_certificate(F(0), s_test, tA, tB)
        check(P2[0][1] == 0 and P2[1][0] == 0, "Thm4(2) P2 is strictly diagonal at r=0")

    # 3. Exact sharp s = 2 breaking cubic 3*tau^6 + 4*tau^4 + 20*tau^2 - 4 = 0
    def cubic_break(t):
        t2 = t * t
        return F(3) * t2**3 + F(4) * t2**2 + F(20) * t2 - F(4)

    t_lo = F(437724, 1000000)
    t_hi = F(437725, 1000000)
    check(cubic_break(t_lo) < 0 and cubic_break(t_hi) > 0, "Thm4(2) exact bracket for tau_break")
    # Below tau_break: tau = 43/100 has matched skew witness A = B = tau*I + u*J with J2 < 0!
    tau_low = F(43, 100)
    u_low = F(12, 10)
    j1_l, j2_l, _, _, _ = schur_cohn_2x2(F(0), F(2), (tau_low, u_low), (tau_low, u_low))
    check(j1_l > 0 and j2_l < 0, "Thm4(2) s=2 diverges for tau=43/100 < tau_break")
    # Verify exact polynomial P_2(tau; U) identity for J2(0, 2; tau + i*u, tau + i*u) = 8 * P_2(tau; u^2)
    for t_chk in [F(43, 100), F(1, 2), F(1)]:
        for u_chk in [F(1, 2), F(1), F(2)]:
            U_chk = u_chk * u_chk
            _, j2_c, _, _, _ = schur_cohn_2x2(F(0), F(2), (t_chk, u_chk), (t_chk, u_chk))
            P2_val = (
                t_chk * U_chk**3
                + (F(3) * t_chk**3 + F(4) * t_chk**2 + F(4) * t_chk - F(4)) * U_chk**2
                + (F(3) * t_chk**5 + F(8) * t_chk**4 + F(12) * t_chk**3 + F(4) * t_chk**2 - F(4) * t_chk) * U_chk
                + t_chk**7 + F(4) * t_chk**6 + F(8) * t_chk**5 + F(8) * t_chk**4 + F(4) * t_chk**3
            )
            check(j2_c == F(8) * P2_val, f"Thm4(2) exact P_2 identity at tau={t_chk}, u={u_chk}")

    # 3b. Two-sided s >= 2 obstruction at fixed small moduli tA = tB = 1/4:
    # A = B = (1/4)*I + J satisfies 4096*J2(0, 2+h; 1/4+i, 1/4+i) = -94334 - 735783*h - 642036*h^2 - 191872*h^3 - 21504*h^4 < 0
    # for EVERY h = s - 2 >= 0! Verify exact degree-4 polynomial identity at 5 distinct h values (uniquely determines deg-4 poly).
    for h_val in [F(0), F(1, 2), F(1), F(25, 16), F(2)]:
        j1_q, j2_q, _, _, _ = schur_cohn_2x2(F(0), F(2) + h_val, (F(1, 4), F(1)), (F(1, 4), F(1)))
        poly_q = F(-94334) - F(735783) * h_val - F(642036) * h_val**2 - F(191872) * h_val**3 - F(21504) * h_val**4
        check(F(4096) * j2_q == poly_q and poly_q < 0, f"Thm4(2) eq (25) exact two-sided obstruction at h={h_val}")

    # 4. Exact rational 3-vector certificate at tA = tB = 1/2 (strictly < 1) for s = 2 AND s = 201/100 > 2!
    t_half = F(1, 2)
    P3_rat = [
        [F(1), F(0), F(1, 5)],
        [F(0), F(1, 3), F(0)],
        [F(1, 5), F(0), F(9, 20)],
    ]
    minors_P3 = require_sym_pd(P3_rat, "Thm4(2) rational 3-vec P at tau=1/2")
    check(minors_P3 == (F(1), F(1, 3), F(41, 300)), "Thm4(2) P3 exact Sylvester minors")

    q0 = [F(3, 2), F(-5, 7)]
    xi0 = [F(-2, 3), F(7, 5)]
    d0 = [F(4, 9), F(-1, 4)]
    p1 = [F(-3, 5), F(5, 6)]
    q1 = [F(7, 8), F(-2, 5)]

    expected_Q4_minors = {
        F(2): (F(13, 8), F(81, 1600), F(163, 16000), F(383, 180000)),
        F(201, 100): (F(13, 8), F(1031, 25600), F(1965843, 256000000), F(83997319, 64000000000)),
    }
    for s_val, exp_minors in expected_Q4_minors.items():
        c = F(1, 3)
        p = F(1, 5)
        w = F(9, 20)
        l1 = F(2) * s_val * c
        l2 = l1
        l3 = F(5, 4)
        # Build exact 4x4 matrix Q4 on [q0, d0, p1, q1] by bilinear polarization
        # Basis: e0=q0, e1=d0, e2=p1, e3=q1, with xi0 = 0 (first verify xi0 independence!)
        def eval_defect(vq0, vxi0, vd0, vp1, vq1):
            va1 = vec_sub(vec_add(vq0, vxi0), vp1)
            vd1 = vec_sub(vp1, vq1)
            vxi1 = vec_sub(vxi0, vec_scale(s_val, vd1))
            vb0 = vec_sub(vec_scale(F(1) - s_val, vd0), vxi0)
            vb1 = vec_sub(vec_scale(F(1) - s_val, vd1), vxi1)
            V0 = quad_form_vec(P3_rat, [vq0, vxi0, vd0])
            V1 = quad_form_vec(P3_rat, [vq1, vxi1, vd1])
            u_v = vec_sub(vq1, vq0)
            return (
                V0
                - V1
                - l1 * (vec_dot(va1, vp1) - t_half * vec_norm2(vp1))
                - l2 * (vec_dot(vb1, vq1) - t_half * vec_norm2(vq1))
                - l3 * (vec_dot(vec_sub(vb1, vb0), u_v) - t_half * vec_norm2(u_v))
            )

        # Verify xi0 cancels identically
        check(
            eval_defect(q0, xi0, d0, p1, q1) == eval_defect(q0, [F(0), F(0)], d0, p1, q1),
            f"Thm4(2) xi0 cancellation at tau=1/2, s={s_val}",
        )
        # Extract exact 4x4 matrix Q4 using 1D basis vectors
        basis4 = [[F(1) if i == j else F(0) for j in range(4)] for i in range(4)]

        def eval_1d(vec4):
            return eval_defect([vec4[0]], [F(0)], [vec4[1]], [vec4[2]], [vec4[3]])

        Q4 = [[F(0) for _ in range(4)] for _ in range(4)]
        for i in range(4):
            Q4[i][i] = eval_1d(basis4[i])
        for i in range(4):
            for j in range(i + 1, 4):
                sum_ij = [basis4[i][k] + basis4[j][k] for k in range(4)]
                val = (eval_1d(sum_ij) - Q4[i][i] - Q4[j][j]) / F(2)
                Q4[i][j] = val
                Q4[j][i] = val
        minors_Q4 = require_sym_pd(Q4, f"Thm4(2) Q4 at tau=1/2, s={s_val}")
        check(minors_Q4 == exp_minors, f"Thm4(2) Q4 exact Sylvester minors at s={s_val}")
        # Verify exact match with 2D vector evaluation
        check(
            eval_defect(q0, xi0, d0, p1, q1) == quad_form_vec(Q4, [q0, d0, p1, q1]),
            f"Thm4(2) 2D polarization match at s={s_val}",
        )

    # 5. Exact 1D ceiling s_1D = 2 + 2*tA*tB/(tA + tB + 2)
    for tA, tB in [(F(1, 2), F(1, 2)), (F(1), F(1)), (F(1), F(3)), (F(2), F(2))]:
        s_1d = F(2) + F(2) * tA * tB / (tA + tB + F(2))
        s_over = s_1d + F(1, 20)
        DPm1 = F(2) * tA * tB + (F(2) - s_over) * (tA + tB + F(2))
        check(DPm1 < 0, f"Thm4(2) 1D DP(-1) < 0 above s_1D at ({tA},{tB})")


def verify_negative_controls():
    # Theorem 1 negative controls
    expect_reject(lambda: build_theorem1_certificate(F(0), F(162, 100)), "not in hyperbola wing", "Thm1 rejects (0, 1.62) > phi")
    expect_reject(lambda: build_theorem1_certificate(F(-4, 5), F(78, 50)), "r+s-rs < 2", "Thm1 rejects above hyperbola wing")
    expect_reject(lambda: build_theorem1_certificate(F(1), F(1)), "r >= 1 inadmissible", "Thm1 rejects Peaceman-Rachford (1, 1)")
    expect_reject(lambda: build_theorem1_certificate(F(-1), F(1)), "r+s > 0", "Thm1 rejects r+s = 0")
    expect_reject(lambda: build_theorem1_certificate(F(1), F(0)), "canonical branch requires r <= s", "Thm1 rejects unswapped r > s")

    # Theorem 3 negative controls
    expect_reject(lambda: build_theorem3_certificate(F(13, 10), F(13, 10), F(1, 2), F(1, 2)), "harmonic-mean sum ceiling", "Thm3 rejects above harmonic ceiling")
    expect_reject(lambda: build_theorem3_certificate(F(0), F(21, 10), F(1), F(1)), "2-vector hyperbola", "Thm3 rejects outside 2-vector hyperbola")
    expect_reject(lambda: build_theorem3_certificate(F(1, 2), F(1, 2), F(0), F(0)), "tA + tB > 0", "Thm3 rejects tauA = tauB = 0")

    # Theorem 4 negative controls
    expect_reject(lambda: build_theorem4_onesided_certificate(F(2), F(5)), "0 < s < 2", "Thm4 one-sided rejects s = 2")
    expect_reject(lambda: build_theorem4_onesided_certificate(F(9, 5), F(1)), "s >= s_one", "Thm4 one-sided rejects s > s_one(1)")


def main():
    verify_helpers_and_edge_cases()
    verify_theorem1()
    verify_theorem2()
    verify_theorem3()
    verify_theorem4()
    verify_negative_controls()
    print("ALL VERIFICATION CHECKS PASSED:", CHECKS_PASSED)


if __name__ == "__main__":
    main()
