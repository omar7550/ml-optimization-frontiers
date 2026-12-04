"""Exact rational, quadratic-field, and symbolic Sturm verifier for:
Ryu (2020) and Malitsky-Tam (2023) Minimal-Lifting Resolvent Splittings.

Pure Python 3 standard library only (fractions.Fraction only).
Zero floating-point or complex literals, zero float/complex/round calls,
and zero assert statements (safe under `python3 -I -O verify.py`).
"""

from fractions import Fraction

CHECK_COUNT = 0
EXACT_DIV_COUNT = 0


def check(cond, msg):
    global CHECK_COUNT
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)
    CHECK_COUNT += 1


# ---------------------------------------------------------------------------
# Exact quadratic field Q(sqrt(d)) with d in Q, d > 0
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

    def __truediv__(self, other):
        o = self._lift(other)
        norm = o.p * o.p - o.q * o.q * self.d
        if norm == 0:
            if o.sign() == 0:
                raise ZeroDivisionError("Division by zero in QExt")
            # Square radicand case where o.p and o.q * sqrt(d) have the same sign: o == 2 * o.p in Q
            denom = Fraction(2) * o.p
            return QExt(self.p / denom, self.q / denom, self.d)
        return QExt(
            (self.p * o.p - self.q * o.q * self.d) / norm,
            (self.q * o.p - self.p * o.q) / norm,
            self.d,
        )

    def __rtruediv__(self, other):
        return self._lift(other).__truediv__(self)

    def __eq__(self, other):
        if not isinstance(other, (int, Fraction, QExt)):
            return NotImplemented
        o = self._lift(other)
        return (self - o).sign() == 0

    def sign(self):
        if self.p == 0 and self.q == 0:
            return 0
        if self.p >= 0 and self.q >= 0:
            return 1
        if self.p <= 0 and self.q <= 0:
            return -1
        lhs = self.p * self.p
        rhs = self.q * self.q * self.d
        if self.p > 0:
            return 1 if lhs > rhs else (-1 if lhs < rhs else 0)
        return 1 if rhs > lhs else (-1 if rhs < lhs else 0)

    def __gt__(self, other):
        return (self - other).sign() > 0

    def __ge__(self, other):
        return (self - other).sign() >= 0

    def __lt__(self, other):
        return (self - other).sign() < 0

    def __le__(self, other):
        return (self - other).sign() <= 0


# ---------------------------------------------------------------------------
# Exact polynomial arithmetic in Q[x] and exact Sturm real-root counting
# ---------------------------------------------------------------------------

def p_trim(a):
    r = list(a)
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return r


def p_add(a, b):
    n = max(len(a), len(b))
    r = [Fraction(0)] * n
    for i, c in enumerate(a):
        r[i] += c
    for i, c in enumerate(b):
        r[i] += c
    return p_trim(r)


def p_sub(a, b):
    return p_add(a, [-c for c in b])


def p_mul(a, b):
    r = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            r[i + j] += ca * cb
    return p_trim(r)


def p_scale(a, s):
    return p_trim([c * s for c in a])


def p_eval(a, x):
    v = Fraction(0)
    for c in reversed(a):
        v = v * x + c
    return v


def p_shift(a, c0):
    res = [Fraction(0)]
    tp = [Fraction(1)]
    lin = [Fraction(c0), Fraction(1)]
    for coeff in a:
        res = p_add(res, p_scale(tp, coeff))
        tp = p_mul(tp, lin)
    return res


def p_deriv(a):
    if len(a) <= 1:
        return [Fraction(0)]
    return p_trim([a[i] * i for i in range(1, len(a))])


def p_rem(a, b):
    r = list(a)
    while len(r) >= len(b) and not (len(r) == 1 and r[0] == 0):
        c = r[-1] / b[-1]
        deg = len(r) - len(b)
        for i in range(len(b)):
            r[deg + i] -= c * b[i]
        r = p_trim(r)
    return r


def p_gcd(a, b):
    a, b = p_trim(a), p_trim(b)
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, p_rem(a, b)
    if a[-1] != 0:
        inv = Fraction(1) / a[-1]
        a = [c * inv for c in a]
    return a


def p_div(a, b):
    global EXACT_DIV_COUNT
    r = list(a)
    res = [Fraction(0)] * max(1, len(r) - len(b) + 1)
    while len(r) >= len(b) and not (len(r) == 1 and r[0] == 0):
        c = r[-1] / b[-1]
        deg = len(r) - len(b)
        res[deg] = c
        for i in range(len(b)):
            r[deg + i] -= c * b[i]
        r = p_trim(r)
    if not (len(r) == 1 and r[0] == 0):
        raise RuntimeError("VERIFICATION FAILED: Expected exact polynomial division")
    EXACT_DIV_COUNT += 1
    return p_trim(res)


def p_all_nonneg_nonzero(a):
    return all(c >= 0 for c in a) and any(c > 0 for c in a)


def sturm_seq(poly):
    p = p_trim(poly)
    if len(p) == 1 and p[0] == 0:
        raise ValueError("Zero polynomial does not have a finite Sturm root count")
    if len(p) <= 1:
        return [p]
    g = p_gcd(p, p_deriv(p))
    sf = p_div(p, g)
    seq = [sf, p_deriv(sf)]
    while len(seq[-1]) > 1:
        r = p_rem(seq[-2], seq[-1])
        if len(r) == 1 and r[0] == 0:
            break
        seq.append(p_scale(r, Fraction(-1)))
    return seq


def sign_changes(vals):
    nz = [1 if v > 0 else -1 for v in vals if v != 0]
    return sum(1 for i in range(len(nz) - 1) if nz[i] != nz[i + 1])


def sturm_roots_in_interval(poly, a, b):
    """Exact number of distinct real roots of poly in (a, b] (b=None -> +inf)."""
    seq = sturm_seq(poly)
    va = sign_changes([p_eval(q, a) for q in seq])
    if b is None:
        vb = sign_changes([q[-1] for q in seq])
    else:
        vb = sign_changes([p_eval(q, b) for q in seq])
    return va - vb


# ---------------------------------------------------------------------------
# Exact linear algebra over Fraction or QExt: LDL^T, Faddeev-LeVerrier, Routh
# ---------------------------------------------------------------------------

def ldlt_pivots_exact(mat, zero_val):
    """Exact symmetric LDL^T without pivoting; returns (pivots, ok_nonzero_steps)."""
    n = len(mat)
    A = [[mat[i][j] for j in range(n)] for i in range(n)]
    pivs = []
    for k in range(n):
        d = A[k][k]
        pivs.append(d)
        if d == zero_val:
            for i in range(k + 1, n):
                if A[i][k] != zero_val:
                    return pivs, False
            continue
        for i in range(k + 1, n):
            f = A[i][k] / d
            for j in range(k, n):
                A[i][j] = A[i][j] - f * A[k][j]
    return pivs, True


def is_spd_fraction(mat):
    pivs, ok = ldlt_pivots_exact(mat, Fraction(0))
    return ok and all(p > 0 for p in pivs), pivs


def is_psd_fraction(mat):
    pivs, ok = ldlt_pivots_exact(mat, Fraction(0))
    return ok and all(p >= 0 for p in pivs), pivs


def mat_mul(A, B):
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = [[Fraction(0)] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = Fraction(0)
            for t in range(k):
                s += A[i][t] * B[t][j]
            out[i][j] = s
    return out


def mat_trace(A):
    return sum((A[i][i] for i in range(len(A))), Fraction(0))


def charpoly_faddeev(A):
    """Exact characteristic polynomial det(x*I - A) in Q[x] via Faddeev-LeVerrier."""
    n = len(A)
    cs = [Fraction(0)] * (n + 1)
    cs[n] = Fraction(1)
    M = [[Fraction(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        AM = mat_mul(A, M)
        # B_k = A * M_{k-1} + c_{n-k+1} * I? Standard: M_1 = I, c_{n-1} = -tr(A)
        if k == 1:
            M = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
            B = A
        else:
            for i in range(n):
                M[i][i] += cs[n - k + 1]
            B = mat_mul(A, M)
        ck = -mat_trace(B) / Fraction(k)
        cs[n - k] = ck
        M = [[B[i][j] for j in range(n)] for i in range(n)]
    return cs


def poly_mobius_outside_unit_disk(p):
    """Given p(lam) of degree d, return Q(s) = (s - 1)^d * p((s + 1)/(s - 1)).
    When p(1) != 0, roots |lam| > 1 map bijectively to Re(s) > 0.
    """
    d = len(p) - 1
    sp1 = [Fraction(1), Fraction(1)]   # s + 1
    sm1 = [Fraction(-1), Fraction(1)]  # s - 1
    pow_sp1 = [[Fraction(1)]]
    pow_sm1 = [[Fraction(1)]]
    for _ in range(d):
        pow_sp1.append(p_mul(pow_sp1[-1], sp1))
        pow_sm1.append(p_mul(pow_sm1[-1], sm1))
    Q = [Fraction(0)]
    for j in range(d + 1):
        term = p_scale(p_mul(pow_sp1[j], pow_sm1[d - j]), p[j])
        Q = p_add(Q, term)
    return p_trim(Q)


def has_eigenvalue_outside_unit_disk(A):
    """Exact proof that real matrix A has at least one eigenvalue with |lam| > 1.
    Uses exact characteristic polynomial + Mobius map to Re(s) > 0 + Routh-Hurwitz:
    if Q(s) has leading coefficient > 0 and either some coefficient < 0 or a
    strictly negative entry in the Routh first column (with all prior pivots > 0),
    then Q(s) MUST have a root in Re(s) > 0, hence A has |lam| > 1.
    """
    p = charpoly_faddeev(A)
    check(p_eval(p, Fraction(1)) != 0, "Expected p(1) != 0 for spectral instability witness")
    Q = poly_mobius_outside_unit_disk(p)
    if Q[-1] < 0:
        Q = p_scale(Q, Fraction(-1))
    # Necessary condition for all Re(s) <= 0: all coefficients of Q must be >= 0!
    if any(c < 0 for c in Q):
        return True
    # Full Routh array on descending coefficients a_0 s^d + a_1 s^{d-1} + ... + a_d
    desc = list(reversed(Q))
    r0 = desc[0::2]
    r1 = desc[1::2]
    while len(r1) < len(r0):
        r1.append(Fraction(0))
    rows = [r0, r1]
    for _ in range(len(desc) - 2):
        prev2 = rows[-2]
        prev1 = rows[-1]
        if prev1[0] <= 0:
            return prev1[0] < 0
        nxt = []
        for j in range(len(prev1) - 1):
            val = (prev1[0] * prev2[j + 1] - prev2[0] * prev1[j + 1]) / prev1[0]
            nxt.append(val)
        nxt.append(Fraction(0))
        if nxt[0] < 0:
            return True
        if all(x == 0 for x in nxt):
            return False
        rows.append(nxt)
    return False


# ---------------------------------------------------------------------------
# Exact real 2x2-block (R^2) operator builders for MT-n and Ryu
# ---------------------------------------------------------------------------

def block2_resolv(mu, omega):
    """2x2 real matrix of (I + mu*I + omega*J_2)^{-1} where J_2 = [[0, -1], [1, 0]]."""
    a = Fraction(1) + Fraction(mu)
    b = Fraction(omega)
    den = a * a + b * b
    return [[a / den, b / den], [-b / den, a / den]]


def build_mt_2d_matrix(mus, omegas, gammas):
    """Exact 2(n-1) x 2(n-1) real matrix of block-relaxed MT-n on A_k = mu_k I + omega_k J_2."""
    n = len(mus)
    d = 2 * (n - 1)
    # Represent each x_i as a 2 x d matrix over Fraction
    X = []
    # x_1 = J_1(z_1)
    J1 = block2_resolv(mus[0], omegas[0])
    X1 = [[Fraction(0)] * d for _ in range(2)]
    for r in range(2):
        for c in range(2):
            X1[r][c] = J1[r][c]
    X.append(X1)
    for i in range(1, n - 1):
        # input = z_{i+1} + x_i - z_i (0-indexed: block i + X[i-1] - block i-1)
        inp = [[X[i - 1][r][c] for c in range(d)] for r in range(2)]
        for r in range(2):
            inp[r][2 * i + r] += Fraction(1)
            inp[r][2 * (i - 1) + r] -= Fraction(1)
        Ji = block2_resolv(mus[i], omegas[i])
        X.append(mat_mul(Ji, inp))
    # x_n = J_n(x_1 + x_{n-1} - z_{n-1})
    inp = [[X[0][r][c] + X[n - 2][r][c] for c in range(d)] for r in range(2)]
    for r in range(2):
        inp[r][2 * (n - 2) + r] -= Fraction(1)
    Jn = block2_resolv(mus[n - 1], omegas[n - 1])
    X.append(mat_mul(Jn, inp))

    T = [[Fraction(1) if i == j else Fraction(0) for j in range(d)] for i in range(d)]
    for i in range(n - 1):
        gi = Fraction(gammas[i])
        for r in range(2):
            for c in range(d):
                T[2 * i + r][c] += gi * (X[i + 1][r][c] - X[i][r][c])
    return T


def build_ryu_2d_matrix(mus, omegas, theta1, theta2):
    """Exact 4 x 4 real matrix of block-relaxed Ryu on A_k = mu_k I + omega_k J_2."""
    d = 4
    J1 = block2_resolv(mus[0], omegas[0])
    J2 = block2_resolv(mus[1], omegas[1])
    J3 = block2_resolv(mus[2], omegas[2])
    X1 = [[Fraction(0)] * d for _ in range(2)]
    for r in range(2):
        for c in range(2):
            X1[r][c] = J1[r][c]
    inp2 = [[X1[r][c] for c in range(d)] for r in range(2)]
    for r in range(2):
        inp2[r][2 + r] += Fraction(1)
    X2 = mat_mul(J2, inp2)
    inp3 = [[X1[r][c] + X2[r][c] for c in range(d)] for r in range(2)]
    for r in range(2):
        inp3[r][r] -= Fraction(1)
        inp3[r][2 + r] -= Fraction(1)
    X3 = mat_mul(J3, inp3)

    T = [[Fraction(1) if i == j else Fraction(0) for j in range(d)] for i in range(d)]
    for r in range(2):
        for c in range(d):
            T[r][c] += Fraction(theta1) * (X3[r][c] - X1[r][c])
            T[2 + r][c] += Fraction(theta2) * (X3[r][c] - X2[r][c])
    return T


def build_Q_mt(n, gammas, mus):
    Q = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n - 1):
        w = Fraction(1) - Fraction(gammas[i])
        Q[i][i] += w
        Q[i + 1][i + 1] += w
        Q[i][i + 1] -= w
        Q[i + 1][i] -= w
    Q[0][0] += Fraction(1)
    Q[n - 1][n - 1] += Fraction(1)
    Q[0][n - 1] -= Fraction(1)
    Q[n - 1][0] -= Fraction(1)
    for i in range(n):
        Q[i][i] += Fraction(2) * Fraction(mus[i])
    return Q


def build_Q_ryu(t1, t2, mus):
    w1 = Fraction(1) - Fraction(t1)
    w2 = Fraction(1) - Fraction(t2)
    Q = [
        [w1 + Fraction(1) + Fraction(2) * Fraction(mus[0]), Fraction(-1), -w1],
        [Fraction(-1), w2 + Fraction(1) + Fraction(2) * Fraction(mus[1]), -w2],
        [-w1, -w2, w1 + w2 + Fraction(2) * Fraction(mus[2])],
    ]
    return Q


# ---------------------------------------------------------------------------
# SECTION 1: Lemma 2.1 — Exact Weighted Energy Identities
# ---------------------------------------------------------------------------

def verify_section1_energy_identities():
    # Verify exact quadratic-form identities (5) and (6) on the (2n-1)-vector basis [z_1..z_{n-1}, x_1..x_n]
    for n, gammas, mus in [
        (2, [Fraction(3, 2)], [Fraction(1, 3), Fraction(1, 2)]),
        (3, [Fraction(4, 3), Fraction(1, 3)], [Fraction(1, 2), Fraction(1, 4), Fraction(2, 3)]),
        (4, [Fraction(5, 4), Fraction(1, 5), Fraction(2, 5)], [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4), Fraction(1, 5)]),
        (5, [Fraction(6, 5), Fraction(1, 10), Fraction(1, 5), Fraction(3, 10)], [Fraction(1, 4)] * 5),
    ]:
        dim = 2 * n - 1
        # Basis indices: z_0..z_{n-2} at 0..n-2; x_0..x_{n-1} at n-1..2n-2
        def sym_outer(a, b):
            return [[(a[i] * b[j] + b[i] * a[j]) / Fraction(2) for j in range(dim)] for i in range(dim)]

        def e_vec(idx):
            v = [Fraction(0)] * dim
            v[idx] = Fraction(1)
            return v

        def vadd(u, v, s=Fraction(1)):
            return [u[i] + s * v[i] for i in range(dim)]

        zs = [e_vec(i) for i in range(n - 1)]
        xs = [e_vec(n - 1 + i) for i in range(n)]
        us = []
        us.append(vadd(zs[0], xs[0], Fraction(-1)))
        for i in range(1, n - 1):
            u = vadd(zs[i], zs[i - 1], Fraction(-1))
            u = vadd(u, xs[i - 1], Fraction(1))
            u = vadd(u, xs[i], Fraction(-1))
            us.append(u)
        un = vadd(xs[0], xs[n - 2], Fraction(1))
        un = vadd(un, xs[n - 1], Fraction(-1))
        un = vadd(un, zs[n - 2], Fraction(-1))
        us.append(un)

        zps = [vadd(zs[i], vadd(xs[i + 1], xs[i], Fraction(-1)), gammas[i]) for i in range(n - 1)]

        # LHS = ||z+||_{Gamma^-1}^2 - ||z||_{Gamma^-1}^2 + 2 sum <x_i, u_i> - 2 sum mu_i ||x_i||^2
        # RHS = -Q_MT[x]
        LHS = [[Fraction(0)] * dim for _ in range(dim)]
        for i in range(n - 1):
            inv_g = Fraction(1) / gammas[i]
            Mzp = sym_outer(zps[i], zps[i])
            Mz = sym_outer(zs[i], zs[i])
            for r in range(dim):
                for c in range(dim):
                    LHS[r][c] += inv_g * (Mzp[r][c] - Mz[r][c])
        for i in range(n):
            Mxu = sym_outer(xs[i], us[i])
            Mxx = sym_outer(xs[i], xs[i])
            for r in range(dim):
                for c in range(dim):
                    LHS[r][c] += Fraction(2) * (Mxu[r][c] - mus[i] * Mxx[r][c])
        Q = build_Q_mt(n, gammas, mus)
        RHS = [[Fraction(0)] * dim for _ in range(dim)]
        for i in range(n):
            for j in range(n):
                RHS[n - 1 + i][n - 1 + j] = -Q[i][j]
        check(LHS == RHS, f"Lemma 2.1 MT-{n} exact weighted energy identity failed")

    # Ryu (n = 3) identity (6)
    t1, t2 = Fraction(4, 3), Fraction(1, 3)
    mus = [Fraction(1, 2), Fraction(2, 5), Fraction(3, 7)]
    dim = 5
    def sym5(a, b):
        return [[(a[i] * b[j] + b[i] * a[j]) / Fraction(2) for j in range(5)] for i in range(5)]
    ez = [[Fraction(1) if i == k else Fraction(0) for i in range(5)] for k in range(5)]
    z1, z2, x1, x2, x3 = ez
    u1 = [z1[i] - x1[i] for i in range(5)]
    u2 = [x1[i] + z2[i] - x2[i] for i in range(5)]
    u3 = [x1[i] - z1[i] + x2[i] - z2[i] - x3[i] for i in range(5)]
    zp1 = [z1[i] + t1 * (x3[i] - x1[i]) for i in range(5)]
    zp2 = [z2[i] + t2 * (x3[i] - x2[i]) for i in range(5)]
    LHS = [[Fraction(0)] * 5 for _ in range(5)]
    for zp, z, th in [(zp1, z1, t1), (zp2, z2, t2)]:
        Mzp, Mz = sym5(zp, zp), sym5(z, z)
        for r in range(5):
            for c in range(5):
                LHS[r][c] += (Mzp[r][c] - Mz[r][c]) / th
    for x, u, mu in [(x1, u1, mus[0]), (x2, u2, mus[1]), (x3, u3, mus[2])]:
        Mxu, Mxx = sym5(x, u), sym5(x, x)
        for r in range(5):
            for c in range(5):
                LHS[r][c] += Fraction(2) * (Mxu[r][c] - mu * Mxx[r][c])
    Qr = build_Q_ryu(t1, t2, mus)
    RHS = [[Fraction(0)] * 5 for _ in range(5)]
    for i in range(3):
        for j in range(3):
            RHS[2 + i][2 + j] = -Qr[i][j]
    check(LHS == RHS, "Lemma 2.1 Ryu exact weighted energy identity failed")


# ---------------------------------------------------------------------------
# SECTION 2: Theorem 1(a)-(b) — Hyperbolic Block-Relaxation & Instability
# ---------------------------------------------------------------------------

def verify_section2_block_relaxation():
    # (a) Interior super-relaxed points breaking gamma < 1 / theta < 1 on M_0^n:
    # Restrict Q to {x_n = 0} (an (n-1)x(n-1) principal submatrix); Q >= 0 with ker = span(1) iff submatrix is SPD!
    interior_mt = [
        (3, [Fraction(4, 3), Fraction(1, 3)]),          # (2-4/3)(2-1/3) = 10/9 > 1
        (3, [Fraction(7, 5), Fraction(1, 4)]),          # (3/5)(7/4) = 21/20 > 1
        (3, [Fraction(1), Fraction(1, 2)]),             # single gamma_k = 1 inside R_3!
        (4, [Fraction(5, 4), Fraction(1, 5), Fraction(1, 5)]),  # 1/4 < 1/(1 + 5/4 + 5/4) = 2/7
        (5, [Fraction(6, 5), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)]),
    ]
    for n, gs in interior_mt:
        Q = build_Q_mt(n, gs, [Fraction(0)] * n)
        sub = [[Q[i][j] for j in range(n - 1)] for i in range(n - 1)]
        ok, _ = is_spd_fraction(sub)
        check(ok, f"Expected interior block-relaxed MT-{n} point {gs} to have SPD reduced Laplacian")
        # Also verify kernel contains all-ones
        for i in range(n):
            check(sum(Q[i]) == 0, "Row sum of Q_MT(0) must vanish")

    for t1, t2 in [(Fraction(4, 3), Fraction(1, 3)), (Fraction(1, 4), Fraction(7, 5)), (Fraction(1), Fraction(1, 2))]:
        Qr = build_Q_ryu(t1, t2, [Fraction(0)] * 3)
        sub = [[Qr[i][j] for j in range(2)] for i in range(2)]
        ok, _ = is_spd_fraction(sub)
        check(ok, f"Expected interior block-relaxed Ryu point {(t1, t2)} to have SPD reduced Laplacian")

    # (b) Exterior spectral instability witnesses on R^2 via exact Faddeev-LeVerrier + Routh-Hurwitz!
    # Ryu outside (2-t1)(2-t2) = 1: (t1, t2) = (7/5, 1/2), (2-7/5)(2-1/2) = (3/5)(3/2) = 9/10 < 1
    t1, t2 = Fraction(7, 5), Fraction(1, 2)
    Qr = build_Q_ryu(t1, t2, [Fraction(0)] * 3)
    # Pick rational v = [4, 1, -5] and check v^T Qr v < 0
    v = [Fraction(4), Fraction(1), Fraction(-5)]
    vq = sum(v[i] * Qr[i][j] * v[j] for i in range(3) for j in range(3))
    check(vq < 0, "Expected v^T Q_Ryu v < 0 outside R_3")
    # L_Theta v = [t1*(v1 - v3), t2*(v2 - v3), t1*(v3 - v1) + t2*(v3 - v2)]
    Ltv = [t1 * (v[0] - v[2]), t2 * (v[1] - v[2]), t1 * (v[2] - v[0]) + t2 * (v[2] - v[1])]
    Omega = Fraction(200)
    ws = [Omega * Ltv[k] / v[k] for k in range(3)]
    T_ryu_ext = build_ryu_2d_matrix([Fraction(0)] * 3, ws, t1, t2)
    check(has_eigenvalue_outside_unit_disk(T_ryu_ext), "Expected Ryu exterior witness to have |lam| > 1")

    # MT-3 outside R_3: (g1, g2) = (7/5, 1/2), v = [4, -5, 1]
    gs3 = [Fraction(7, 5), Fraction(1, 2)]
    Qm3 = build_Q_mt(3, gs3, [Fraction(0)] * 3)
    v3 = [Fraction(4), Fraction(-5), Fraction(1)]
    vq3 = sum(v3[i] * Qm3[i][j] * v3[j] for i in range(3) for j in range(3))
    check(vq3 < 0, "Expected v^T Q_MT3 v < 0 outside R_3")
    # L_Gamma v for MT-n: (L_G v)_0 = g0(v0-v1), (L_G v)_i = g_{i-1}(v_i-v_{i-1}) + g_i(v_i-v_{i+1}), (L_G v)_{n-1} = g_{n-2}(v_{n-1}-v_{n-2})
    def L_gamma_v(gs, vv):
        nn = len(vv)
        res = [Fraction(0)] * nn
        for i in range(nn - 1):
            d = gs[i] * (vv[i] - vv[i + 1])
            res[i] += d
            res[i + 1] -= d
        return res

    Lg3 = L_gamma_v(gs3, v3)
    ws3 = [Fraction(200) * Lg3[k] / v3[k] for k in range(3)]
    T_mt3_ext = build_mt_2d_matrix([Fraction(0)] * 3, ws3, gs3)
    check(has_eigenvalue_outside_unit_disk(T_mt3_ext), "Expected MT-3 exterior witness to have |lam| > 1")

    # MT-4 outside R_4: (g1, g2, g3) = (7/5, 1/5, 1/5) (since 2/5 > 2/7)
    gs4 = [Fraction(7, 5), Fraction(1, 5), Fraction(1, 5)]
    Qm4 = build_Q_mt(4, gs4, [Fraction(0)] * 4)
    # Cut vector across edge 1 vs path: v = [10, -10, -5, 1]
    v4 = [Fraction(10), Fraction(-10), Fraction(-5), Fraction(1)]
    vq4 = sum(v4[i] * Qm4[i][j] * v4[j] for i in range(4) for j in range(4))
    check(vq4 < 0, "Expected v4^T Q_MT4 v4 < 0 outside R_4")
    Lg4 = L_gamma_v(gs4, v4)
    check(all(x != 0 for x in Lg4), "Expected nonzero L_G v4 entries")
    ws4 = [Fraction(200) * Lg4[k] / v4[k] for k in range(4)]
    T_mt4_ext = build_mt_2d_matrix([Fraction(0)] * 4, ws4, gs4)
    check(has_eigenvalue_outside_unit_disk(T_mt4_ext), "Expected MT-4 exterior witness to have |lam| > 1")


# ---------------------------------------------------------------------------
# SECTION 3: Theorem 1(c) — Chiral Boundary Dichotomy on Ryu's Hyperbola
# ---------------------------------------------------------------------------

def verify_section3_chiral_boundary():
    # 1. Purely rational period-2 cycle at (t1, t2) = (4/3, 1/2) (t = 2/3) with omega = (-1, -3/2, -1/2)
    T_rat = build_ryu_2d_matrix(
        [Fraction(0)] * 3,
        [Fraction(-1), Fraction(-3, 2), Fraction(-1, 2)],
        Fraction(4, 3),
        Fraction(1, 2),
    )
    # Check z = (1, -1, 1/4, -1/4) satisfies T_rat * z = -z!
    z_per2 = [Fraction(1), Fraction(-1), Fraction(1, 4), Fraction(-1, 4)]
    Tz = [sum(T_rat[i][j] * z_per2[j] for j in range(4)) for i in range(4)]
    check(Tz == [-c for c in z_per2], "Ryu upper-branch rational period-2 witness failed")

    # 2. General upper-branch t in (1/2, 1) exact period-2 cycle in Q(sqrt(2t(1-t)))!
    for t in [Fraction(3, 5), Fraction(3, 4), Fraction(4, 5)]:
        t1 = Fraction(2) - t
        t2 = Fraction(2) - Fraction(1) / t
        check((Fraction(2) - t1) * (Fraction(2) - t2) == Fraction(1), "Point not on hyperbola")
        rad = Fraction(2) * t * (Fraction(1) - t)
        sq = QExt(0, 1, rad)  # sqrt(2t(1-t))
        # Exact (x1, x2, x3) in QExt + i*QExt (stored as pairs (re, im))
        a = t / (Fraction(2) - t)
        b = sq / (Fraction(2) - t)
        x1 = (QExt(1, 0, rad), QExt(0, 0, rad))
        x2 = (QExt(a, 0, rad), b)
        inv_1mt = Fraction(1) / (Fraction(1) - t)
        x3 = ((x2[0] - t) * inv_1mt, x2[1] * inv_1mt)
        # z1 = -t1/2 * (x3 - x1), z2 = -t2/2 * (x3 - x2)
        z1 = ((x3[0] - x1[0]) * (-t1 / 2), (x3[1] - x1[1]) * (-t1 / 2))
        z2 = ((x3[0] - x2[0]) * (-t2 / 2), (x3[1] - x2[1]) * (-t2 / 2))
        # Check u1 = z1 - x1 == i * w1 * x1, u2 = x1 + z2 - x2 == i * w2 * x2, u3 == i * w3 * x3
        w1 = -t / sq
        w2 = QExt(-1, 0, rad) / sq
        w3 = -(Fraction(1) - t) / sq
        u1 = (z1[0] - x1[0], z1[1] - x1[1])
        u2 = (x1[0] + z2[0] - x2[0], x1[1] + z2[1] - x2[1])
        u3 = (x1[0] - z1[0] + x2[0] - z2[0] - x3[0], x1[1] - z1[1] + x2[1] - z2[1] - x3[1])
        # i * w * (re, im) = (-w * im, w * re)
        for u, x, w, lbl in [(u1, x1, w1, "u1"), (u2, x2, w2, "u2"), (u3, x3, w3, "u3")]:
            check(u[0] == -w * x[1] and u[1] == w * x[0], f"Upper-branch {lbl} skew relation failed at t={t}")
        # Verify z1+ = -z1, z2+ = -z2 and z1 != 0
        check(z1[0] + t1 * (x3[0] - x1[0]) == -z1[0] and z1[1] + t1 * (x3[1] - x1[1]) == -z1[1], "z1+ != -z1")
        check(z2[0] + t2 * (x3[0] - x2[0]) == -z2[0] and z2[1] + t2 * (x3[1] - x2[1]) == -z2[1], "z2+ != -z2")
        check(not (z1[0] == 0 and z1[1] == 0), "Trivial z1=0 in period-2 witness")

    # 3. Symmetric corner (1, 1): exact 1D Ryu period-2, MT-n (n>=3) (n-1)-cycle & normal-cone period-2, and MT-2 at gamma=2
    # Ryu at theta=(1,1), A1=A2=N_{0} (J1=J2=0), A3=0 (J3=I):
    # x1 = 0, x2 = 0, x3 = -z1 - z2 => z1+ = -z2, z2+ = -z1
    def ryu_1d_step(z1, z2, j1, j2, j3, th1, th2):
        x1 = j1 * z1
        x2 = j2 * (x1 + z2)
        x3 = j3 * (x1 - z1 + x2 - z2)
        return (z1 + th1 * (x3 - x1), z2 + th2 * (x3 - x2))

    T_ryu_11 = [
        list(ryu_1d_step(Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(1), Fraction(1))),
        list(ryu_1d_step(Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(1), Fraction(1), Fraction(1))),
    ]
    # Transpose columns into matrix form
    T_ryu_11_mat = [[T_ryu_11[0][0], T_ryu_11[1][0]], [T_ryu_11[0][1], T_ryu_11[1][1]]]
    check(T_ryu_11_mat == [[Fraction(0), Fraction(-1)], [Fraction(-1), Fraction(0)]], "Ryu (1,1) 1D matrix mismatch")
    r_step1 = ryu_1d_step(Fraction(1), Fraction(1), Fraction(0), Fraction(0), Fraction(1), Fraction(1), Fraction(1))
    check(r_step1 == (Fraction(-1), Fraction(-1)), "Ryu (1,1) eigenvector (1,1) -> (-1,-1) failed")
    r_step2 = ryu_1d_step(r_step1[0], r_step1[1], Fraction(0), Fraction(0), Fraction(1), Fraction(1), Fraction(1))
    check(r_step2 == (Fraction(1), Fraction(1)), "Ryu (1,1) exact period-2 cycle failed")

    # MT-2 at gamma=2, A1=0 (J1=I), A2=N_{0} (J2=0): x1 = z1, x2 = 0 => z1+ = -z1 (T = -I)
    def mt_1d_step(z, js, gammas):
        n_op = len(js)
        xs = [Fraction(0)] * n_op
        xs[0] = js[0] * z[0]
        for i in range(1, n_op - 1):
            xs[i] = js[i] * (z[i] + xs[i - 1] - z[i - 1])
        xs[n_op - 1] = js[n_op - 1] * (xs[0] + xs[n_op - 2] - z[n_op - 2])
        return [z[i] + gammas[i] * (xs[i + 1] - xs[i]) for i in range(n_op - 1)]

    check(mt_1d_step([Fraction(1)], [Fraction(1), Fraction(0)], [Fraction(2)]) == [Fraction(-1)], "MT-2 at gamma=2 must give T=-I")

    for n in [3, 4, 5, 6]:
        # MT-n at gamma=1, A_i = 0 (J_i = I): verify exact cyclic shift T(z_1,...,z_{n-1}) = (z_2,...,z_{n-1},z_1)
        z_probe = [Fraction(idx + 1) for idx in range(n - 1)]
        check(
            mt_1d_step(z_probe, [Fraction(1)] * n, [Fraction(1)] * (n - 1)) == z_probe[1:] + [z_probe[0]],
            f"MT-{n} at A=0, gamma=1 must be exact cyclic shift",
        )
        T_zero = build_mt_2d_matrix([Fraction(0)] * n, [Fraction(0)] * n, [Fraction(1)] * (n - 1))
        # Verify T_zero^{n-1} = I and T_zero != I
        P = [[Fraction(1) if i == j else Fraction(0) for j in range(2 * (n - 1))] for i in range(2 * (n - 1))]
        check(T_zero != P, f"MT-{n} at A=0 should not be identity")
        for _ in range(n - 1):
            P = mat_mul(P, T_zero)
        I_mat = [[Fraction(1) if i == j else Fraction(0) for j in range(2 * (n - 1))] for i in range(2 * (n - 1))]
        check(P == I_mat, f"MT-{n} at A=0, gamma=1 must be exact ({n-1})-cycle")
        # MT-n at gamma=1, A_2 = 0 (J_2 = I), A_j = N_{0} (J_j = 0 for j != 2): exact period-2 eigenvector (1, -1, 0, ..., 0)
        js_nc = [Fraction(1) if idx == 1 else Fraction(0) for idx in range(n)]
        v_p2 = [Fraction(1), Fraction(-1)] + [Fraction(0)] * (n - 3)
        neg_v_p2 = [-c for c in v_p2]
        v_next = mt_1d_step(v_p2, js_nc, [Fraction(1)] * (n - 1))
        check(v_next == neg_v_p2, f"MT-{n} normal-cone period-2 eigenvector failed")
        check(mt_1d_step(v_next, js_nc, [Fraction(1)] * (n - 1)) == v_p2, f"MT-{n} normal-cone T^2 v == v failed")

    # 4. Lower branch t = 1 + tau (tau in (0, 1)): exact symbolic verification of quadratic discriminant < 0
    for tau in [Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)]:
        for s in [Fraction(-3), Fraction(0), Fraction(1), Fraction(7)]:
            # Direct expansion of 2*tau*Re(<x2, u2>) at delta=0, a = (1+tau)/(1-tau) + s*b
            # Quadratic in b: A_b b^2 + B_b b + C_b
            A_b = Fraction(1) + s * s
            B_b = (Fraction(2) * tau * (Fraction(1) + tau) / (Fraction(1) - tau)) * s
            C_b = Fraction(2) * tau * (Fraction(1) + tau) / ((Fraction(1) - tau) ** 2)
            # Verify formula matches direct algebraic evaluation at b = 3/7
            b_test = Fraction(3, 7)
            a_test = (Fraction(1) + tau) / (Fraction(1) - tau) + s * b_test
            direct = b_test * b_test + a_test * (a_test - Fraction(1)) - s * (Fraction(1) + Fraction(2) * tau) * b_test
            poly_val = A_b * b_test * b_test + B_b * b_test + C_b
            check(direct == poly_val, "Lower-branch quadratic identity mismatch")
            disc = B_b * B_b - Fraction(4) * A_b * C_b
            closed = -(Fraction(4) * tau * (Fraction(1) + tau) / ((Fraction(1) - tau) ** 2)) * (
                (Fraction(1) - tau) * (Fraction(2) + tau) * s * s + Fraction(2)
            )
            check(disc == closed and disc < 0, "Lower-branch discriminant must be strictly negative")


# ---------------------------------------------------------------------------
# SECTION 4: Theorem 2 — Strongly Monotone Super-Over-Relaxation Frontier
# ---------------------------------------------------------------------------

def verify_section4_super_over_relaxation():
    # 1. Exact support criterion & heterogeneous Ryu formula (9)
    # Case: mu1 = 1/2, mu2 = 0, mu3 = 1/2 -> Ryu has theta* > 1!
    # a = 1, b = 0, c = 1 => K_Ryu = [[2, 2], [2, 3]], tr=5, det=2, lmax = (5+sqrt(17))/2
    # theta* = 1 + 2/(5 + sqrt(17)) = 1 + (5 - sqrt(17))/4 = (9 - sqrt(17))/4 (~ 1.21922359)
    th_star_het = QExt(Fraction(9, 4), Fraction(-1, 4), 17)
    # Check Q_Ryu at th_star_het has determinant 0 identically, and at 6/5 < th_star_het is SPD!
    check(Fraction(6, 5) < th_star_het and th_star_het < Fraction(5, 4), "Heterogeneous Ryu threshold bracket")
    ok_in, _ = is_spd_fraction(build_Q_ryu(Fraction(6, 5), Fraction(6, 5), [Fraction(1, 2), Fraction(0), Fraction(1, 2)]))
    check(ok_in, "Ryu (1/2, 0, 1/2) must be SPD at theta=6/5 > 1")
    # Outside at theta = 5/4 > th_star_het: verify exact spectral instability on R^2!
    Qr_out = build_Q_ryu(Fraction(5, 4), Fraction(5, 4), [Fraction(1, 2), Fraction(0), Fraction(1, 2)])
    ok_out, _ = is_psd_fraction(Qr_out)
    check(not ok_out, "Ryu (1/2, 0, 1/2) must NOT be PSD at theta=5/4")
    # Pick v = [1, 2, -2] and check v^T Qr_out v = -1/4 < 0
    vh = [Fraction(1), Fraction(2), Fraction(-2)]
    vhq = sum(vh[i] * Qr_out[i][j] * vh[j] for i in range(3) for j in range(3))
    check(vhq < 0, "Expected v^T Q_Ryu v < 0 for heterogeneous instability witness")
    Ltv = [Fraction(5, 4) * (vh[0] - vh[2]), Fraction(5, 4) * (vh[1] - vh[2]), Fraction(5, 4) * (2 * vh[2] - vh[0] - vh[1])]
    ws_h = [Fraction(200) * Ltv[k] / vh[k] for k in range(3)]
    T_het = build_ryu_2d_matrix([Fraction(1, 2), Fraction(0), Fraction(1, 2)], ws_h, Fraction(5, 4), Fraction(5, 4))
    check(has_eigenvalue_outside_unit_disk(T_het), "Expected heterogeneous Ryu instability above theta*")

    # Support failure: mu3 = 0 in Ryu forces theta* = 1 even with mu1 = mu2 = 100!
    ok_supp, _ = is_psd_fraction(build_Q_ryu(Fraction(101, 100), Fraction(101, 100), [Fraction(100), Fraction(100), Fraction(0)]))
    check(not ok_supp, "Ryu with mu3 = 0 must fail PSD for any theta > 1")
    # Support failure: mu2 = 0 in MT-3 forces gamma* = 1 even with mu1 = mu3 = 100!
    ok_supp_mt, _ = is_psd_fraction(build_Q_mt(3, [Fraction(101, 100)] * 2, [Fraction(100), Fraction(0), Fraction(100)]))
    check(not ok_supp_mt, "MT-3 with mu2 = 0 must fail PSD for any gamma > 1")

    # 2. Uniform mu = 1/2 across n = 2, 3, 4, 5, 6!
    mu = Fraction(1, 2)
    # n = 2: gamma* = 2 + mu = 5/2
    check(is_spd_fraction(build_Q_mt(2, [Fraction(249, 100)], [mu] * 2))[0], "n=2 below 5/2 SPD")
    check(not is_psd_fraction(build_Q_mt(2, [Fraction(251, 100)], [mu] * 2))[0], "n=2 above 5/2 indefinite")

    # n = 3: gamma* = 1 + 2/3*mu = 4/3 (both MT-3 and Ryu!)
    check(is_spd_fraction(build_Q_mt(3, [Fraction(133, 100)] * 2, [mu] * 3))[0], "n=3 MT below 4/3 SPD")
    check(not is_psd_fraction(build_Q_mt(3, [Fraction(134, 100)] * 2, [mu] * 3))[0], "n=3 MT above 4/3 indefinite")
    check(is_spd_fraction(build_Q_ryu(Fraction(133, 100), Fraction(133, 100), [mu] * 3))[0], "n=3 Ryu below 4/3 SPD")
    # Exact R^2 exponential divergence at gamma = 4/3 + 1/100 = 403/300 for MT-3 and Ryu
    g_3out = Fraction(403, 300)
    # Symmetric null mode of Q_MT3 is v = (1, -2, 1), L_P v = 3*v => c_k = 3 (all equal!)
    T_mt3_mu = build_mt_2d_matrix([mu] * 3, [Fraction(300)] * 3, [g_3out] * 2)
    check(has_eigenvalue_outside_unit_disk(T_mt3_mu), "MT-3 at mu=1/2, gamma=403/300 must diverge")
    T_ryu_mu = build_ryu_2d_matrix([mu] * 3, [Fraction(300)] * 3, g_3out, g_3out)
    check(has_eigenvalue_outside_unit_disk(T_ryu_mu), "Ryu at mu=1/2, theta=403/300 must diverge")

    # n = 4: exact formula (5 + 4*mu - sqrt(9 + 16*mu + 8*mu^2)) / 2 = (7 - sqrt(19)) / 2 (~ 1.3205505)
    g4_exact = QExt(Fraction(7, 2), Fraction(-1, 2), 19)
    d4_exact = g4_exact - Fraction(1)
    # Check det Q_anti = 2*d^2 - (6+8*mu)*d + 4*mu*(1+mu) == 0 identically!
    det4 = Fraction(2) * d4_exact * d4_exact - (Fraction(6) + Fraction(8) * mu) * d4_exact + Fraction(4) * mu * (Fraction(1) + mu)
    check(det4 == 0, "n=4 exact quadratic equation failed")
    check(Fraction(132, 100) < g4_exact and g4_exact < Fraction(133, 100), "n=4 threshold bracket")
    check(is_spd_fraction(build_Q_mt(4, [Fraction(132, 100)] * 3, [mu] * 4))[0], "n=4 below g4* SPD")
    check(not is_psd_fraction(build_Q_mt(4, [Fraction(133, 100)] * 3, [mu] * 4))[0], "n=4 above g4* indefinite")
    # Verify exact R^2 divergence at gamma = 133/100 for n=4!
    Qm4_mu = build_Q_mt(4, [Fraction(133, 100)] * 3, [mu] * 4)
    # Antisymmetric vector v = (1, -8, 8, -1): check v^T Q v < 0
    v4a = [Fraction(1), Fraction(-8), Fraction(8), Fraction(-1)]
    check(sum(v4a[i] * Qm4_mu[i][j] * v4a[j] for i in range(4) for j in range(4)) < 0, "n=4 antisymmetric mode negative")
    # L_P v4a = [9, -25, 25, -9] => ratios [9, 25/8, 25/8, 9]
    ws4_mu = [Fraction(900), Fraction(2500, 8), Fraction(2500, 8), Fraction(900)]
    T_mt4_mu = build_mt_2d_matrix([mu] * 4, ws4_mu, [Fraction(133, 100)] * 3)
    check(has_eigenvalue_outside_unit_disk(T_mt4_mu), "MT-4 at mu=1/2, gamma=133/100 must diverge")

    # n = 5: exact formula 1 + (5 - sqrt(5))/5 * mu = 1 + (5 - sqrt(5))/10 = (15 - sqrt(5))/10 (~ 1.2763932)
    g5_exact = QExt(Fraction(15, 10), Fraction(-1, 10), 5)
    check(Fraction(1276, 1000) < g5_exact and g5_exact < Fraction(1277, 1000), "n=5 threshold bracket")
    check(is_spd_fraction(build_Q_mt(5, [Fraction(1276, 1000)] * 4, [mu] * 5))[0], "n=5 below g5* SPD")
    check(not is_psd_fraction(build_Q_mt(5, [Fraction(1277, 1000)] * 4, [mu] * 5))[0], "n=5 above g5* indefinite")
    # Also verify exact eigenvector (1, -phi, 2*phi-1? Wait: cos(4pi(2k-1)/10) = (1, -1-sqrt(5), ...))
    # Verify exact null vector of Q_MT5(g5_exact; mu) in Q(sqrt(5)):
    # v_k = [1, -(1+sqrt(5))/2 - 1 ...]: actually eigenvalues of L_{P5} on V_+:
    # Fold V_+ (v1=v5, v2=v4, v3): L_sym = [[1,-1,0],[-1,2,-1],[0,-2,2]] has max eig (5+sqrt(5))/2 with v = [1, -(3+sqrt(5))/2, 1+sqrt(5)]!
    s5 = QExt(0, 1, 5)
    v5_sym = [QExt(1, 0, 5), (QExt(-3, 0, 5) - s5) / 2, QExt(1, 0, 5) + s5, (QExt(-3, 0, 5) - s5) / 2, QExt(1, 0, 5)]
    Q5_ex = [[QExt(0, 0, 5)] * 5 for _ in range(5)]
    w5 = QExt(1, 0, 5) - g5_exact
    for i in range(4):
        Q5_ex[i][i] = Q5_ex[i][i] + w5
        Q5_ex[i + 1][i + 1] = Q5_ex[i + 1][i + 1] + w5
        Q5_ex[i][i + 1] = Q5_ex[i][i + 1] - w5
        Q5_ex[i + 1][i] = Q5_ex[i + 1][i] - w5
    Q5_ex[0][0] = Q5_ex[0][0] + 1
    Q5_ex[4][4] = Q5_ex[4][4] + 1
    Q5_ex[0][4] = Q5_ex[0][4] - 1
    Q5_ex[4][0] = Q5_ex[4][0] - 1
    for i in range(5):
        Q5_ex[i][i] = Q5_ex[i][i] + Fraction(2) * mu
    for i in range(5):
        val = sum((Q5_ex[i][j] * v5_sym[j] for j in range(5)), QExt(0, 0, 5))
        check(val == 0, f"n=5 exact null vector failed at row {i}")

    # n = 6: verify exact antisymmetric secular cubic det(Q_anti(delta, 1/2)) = 0 and strict interlacing!
    # Q_anti(d, 1/2) = [[3 - d, d, 0], [d, 1 - 2d, d], [0, d, 1 - 3d]]
    # det = (3 - d)*((1 - 2d)*(1 - 3d) - d^2) - d^2*(1 - 3d)
    #     = (3 - d)*(1 - 5d + 5d^2) - d^2 + 3d^3 = 3 - 16d + 19d^2 - 2d^3
    p6_anti = [Fraction(3), Fraction(-16), Fraction(19), Fraction(-2)]
    # Lower bound mu / (2 cos^2(pi/12)) = (1/2) / (1 + sqrt(3)/2) = 1 / (2 + sqrt(3)) = 2 - sqrt(3) (~ 0.267949)
    # Upper bound mu / (2 cos^2(pi/10)) = (5 - sqrt(5))/10 (~ 0.276393)
    # Check unique root of p6_anti in (27/100, 275/1000) (which lies strictly inside (0.26795, 0.27639)!)
    check(sturm_roots_in_interval(p6_anti, Fraction(27, 100), Fraction(275, 1000)) == 1, "n=6 secular root count")
    check(p_eval(p6_anti, Fraction(274, 1000)) > 0 and p_eval(p6_anti, Fraction(275, 1000)) < 0, "n=6 secular sign flip")
    check(is_spd_fraction(build_Q_mt(6, [Fraction(1274, 1000)] * 5, [mu] * 6))[0], "n=6 below g6* SPD")
    check(not is_psd_fraction(build_Q_mt(6, [Fraction(1275, 1000)] * 5, [mu] * 6))[0], "n=6 above g6* indefinite")
    # Universal limit check: gamma = 1 + mu/2 = 5/4 is strictly SPD for ALL n = 2..10!
    for n in range(2, 11):
        check(is_spd_fraction(build_Q_mt(n, [Fraction(5, 4)] * (n - 1), [mu] * n))[0], f"Universal 1+mu/2 failed at n={n}")

    # Exact trailing principal submatrix L_anti^(2..r) spectrum & Chebyshev eigenvector replay for n = 4, 6, 8, 10:
    # For even n = 2r (m = r - 1), L_anti^(2..r) has diag [2,...,2,3] and off-diag -1.
    # Substituting c(x) = 1 - x/2 into Chebyshev polynomials of the second kind U_k(c):
    #   (L_anti^(2..r) - x I) [U_0(c), ..., U_{m-1}(c)]^T = [0, ..., 0, U_m(c) + U_{m-1}(c)]^T,
    # and det(x I - L_anti^(2..r)) = (-1)^m (U_m(1 - x/2) + U_{m-1}(1 - x/2)),
    # whose exact roots are 4 sin^2(k pi / (n - 1)) for k = 1, ..., r - 1 (max 4 cos^2(pi / (2(n - 1)))).
    c_poly = [Fraction(1), Fraction(-1, 2)]  # 1 - x/2
    two_c = [Fraction(2), Fraction(-1)]     # 2 - x
    U_polys = [[Fraction(1)], two_c]
    for _ in range(2, 6):
        U_polys.append(p_sub(p_mul(two_c, U_polys[-1]), U_polys[-2]))
    for r in [2, 3, 4, 5]:
        n_even = 2 * r
        m = r - 1
        L_tr = [[Fraction(0)] * m for _ in range(m)]
        for i in range(m):
            L_tr[i][i] = Fraction(3) if i == m - 1 else Fraction(2)
            if i + 1 < m:
                L_tr[i][i + 1] = Fraction(-1)
                L_tr[i + 1][i] = Fraction(-1)
        # 1. Exact polynomial eigenvector residual check: (L_tr - x I) U_vec == [0,...,0, U_m + U_{m-1}]
        target_last = p_add(U_polys[m], U_polys[m - 1])
        for i in range(m):
            # Row i of (L_tr - x I) applied to [U_0, ..., U_{m-1}]
            row_val = p_mul([L_tr[i][i], Fraction(-1)], U_polys[i])
            if i - 1 >= 0:
                row_val = p_sub(row_val, U_polys[i - 1])
            if i + 1 < m:
                row_val = p_sub(row_val, U_polys[i + 1])
            expected = target_last if i == m - 1 else [Fraction(0)]
            check(row_val == expected, f"Trailing L_anti Chebyshev eigenvector identity failed at n={n_even}, row={i}")
        # 2. Exact characteristic polynomial matches (-1)^m (U_m + U_{m-1})
        cp_tr = charpoly_faddeev(L_tr)
        sign_m = Fraction(-1) if (m % 2 == 1) else Fraction(1)
        check(cp_tr == p_scale(target_last, sign_m), f"Trailing L_anti charpoly mismatch at n={n_even}")
        # 3. Sturm confirms all m eigenvalues are distinct in (0, 4)
        check(sturm_roots_in_interval(cp_tr, Fraction(0), Fraction(4)) == m, f"Trailing L_anti Sturm count failed at n={n_even}")
        # 4. Exact closed-form largest eigenvalue check for n=4 (3) and n=6 ((5+sqrt(5))/2)
        if n_even == 4:
            check(p_eval(cp_tr, Fraction(3)) == 0, "n=4 trailing eigenvalue must equal 3")
        elif n_even == 6:
            lam6_max = QExt(Fraction(5, 2), Fraction(1, 2), 5)
            val6 = cp_tr[0] + cp_tr[1] * lam6_max + cp_tr[2] * lam6_max * lam6_max
            check(val6 == 0, "n=6 trailing max eigenvalue must equal (5+sqrt(5))/2")


# ---------------------------------------------------------------------------
# SECTION 5 & 6: Theorem 3 — All-L > 1 Symbolic OSPEP Proofs (Ryu & MT3)
# ---------------------------------------------------------------------------

def make_qf_ops(D_poly):
    """Exact field Q(L)[sqrt(D_poly(L))] with elements (p, q, den) in Q[L]^3."""
    def qf_simp(p, q, den):
        p, q, den = p_trim(p), p_trim(q), p_trim(den)
        g = p_gcd(p_gcd(p, q), den)
        p, q, den = p_div(p, g), p_div(q, g), p_div(den, g)
        if p_eval(den, Fraction(2)) < 0:
            p, q, den = p_scale(p, Fraction(-1)), p_scale(q, Fraction(-1)), p_scale(den, Fraction(-1))
        return (p, q, den)

    def qf_add(a, b):
        return qf_simp(
            p_add(p_mul(a[0], b[2]), p_mul(b[0], a[2])),
            p_add(p_mul(a[1], b[2]), p_mul(b[1], a[2])),
            p_mul(a[2], b[2]),
        )

    def qf_sub(a, b):
        return qf_simp(
            p_sub(p_mul(a[0], b[2]), p_mul(b[0], a[2])),
            p_sub(p_mul(a[1], b[2]), p_mul(b[1], a[2])),
            p_mul(a[2], b[2]),
        )

    def qf_mul(a, b):
        pp = p_add(p_mul(a[0], b[0]), p_mul(p_mul(a[1], b[1]), D_poly))
        qq = p_add(p_mul(a[0], b[1]), p_mul(a[1], b[0]))
        return qf_simp(pp, qq, p_mul(a[2], b[2]))

    def qf_div(a, b):
        norm = p_sub(p_mul(b[0], b[0]), p_mul(p_mul(b[1], b[1]), D_poly))
        inv = (p_mul(b[2], b[0]), p_scale(p_mul(b[2], b[1]), Fraction(-1)), norm)
        return qf_mul(a, inv)

    def qf_is_zero(a):
        return len(a[0]) == 1 and a[0][0] == 0 and len(a[1]) == 1 and a[1][0] == 0

    return qf_simp, qf_add, qf_sub, qf_mul, qf_div, qf_is_zero


def det_qf(M, qf_add, qf_sub, qf_mul, ZERO):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return qf_sub(qf_mul(M[0][0], M[1][1]), qf_mul(M[0][1], M[1][0]))
    res = ZERO
    for j in range(n):
        sub = [[M[r][c] for c in range(n) if c != j] for r in range(1, n)]
        term = qf_mul(M[0][j], det_qf(sub, qf_add, qf_sub, qf_mul, ZERO))
        res = qf_add(res, term) if j % 2 == 0 else qf_sub(res, term)
    return res


def verify_section5_ryu_all_L():
    L = [Fraction(0), Fraction(1)]
    one = [Fraction(1)]
    Lp1 = [Fraction(1), Fraction(1)]
    Lp2 = [Fraction(2), Fraction(1)]
    Lm1 = [Fraction(-1), Fraction(1)]
    L2 = p_mul(L, L)
    Lp1_2 = p_mul(Lp1, Lp1)

    N00 = p_add(p_mul(L2, Lp1), one)
    N01 = p_scale(p_mul(L, Lp1), Fraction(-1))
    N10 = p_scale(p_mul(L, Lp2), Fraction(-1))
    N11 = p_mul(L2, Lp1)
    G00 = p_add(p_mul(N00, N00), p_mul(N10, N10))
    G01 = p_add(p_mul(N00, N01), p_mul(N10, N11))
    G11 = p_add(p_mul(N01, N01), p_mul(N11, N11))
    # Verify exact polynomial coefficients stated in Theorem 3(1) eq. (15)
    check(G00 == [Fraction(1), Fraction(0), Fraction(6), Fraction(6), Fraction(2), Fraction(2), Fraction(1)], "Ryu G00 mismatch")
    check(G01 == [Fraction(0), Fraction(-1), Fraction(-1), Fraction(-3), Fraction(-5), Fraction(-2)], "Ryu G01 mismatch")
    check(G11 == [Fraction(0), Fraction(0), Fraction(1), Fraction(2), Fraction(2), Fraction(2), Fraction(1)], "Ryu G11 mismatch")
    Gm = p_sub(G00, G11)
    Gp = p_add(G00, G11)
    D = p_add(p_mul(Gm, Gm), p_scale(p_mul(G01, G01), Fraction(4)))

    qf_simp, qf_add, qf_sub, qf_mul, qf_div, qf_is_zero = make_qf_ops(D)
    ZERO = ([Fraction(0)], [Fraction(0)], one)
    ONE = (one, [Fraction(0)], one)
    NEG = ([Fraction(-1)], [Fraction(0)], one)
    HALF = ([Fraction(1, 2)], [Fraction(0)], one)

    z1 = (p_scale(G01, Fraction(-2)), [Fraction(0)], one)
    z2 = (Gm, [Fraction(-1)], one)
    zp1_s = qf_add(qf_mul((N00, [Fraction(0)], one), z1), qf_mul((N01, [Fraction(0)], one), z2))
    zp2_s = qf_add(qf_mul((N10, [Fraction(0)], one), z1), qf_mul((N11, [Fraction(0)], one), z2))
    x1_s = qf_mul((Lp1_2, [Fraction(0)], one), z1)
    x2_s = qf_mul((Lp1, [Fraction(0)], one), qf_add(z1, qf_mul((Lp1, [Fraction(0)], one), z2)))
    a3_s = qf_mul(qf_sub(ZERO, qf_add(zp1_s, zp2_s)), (L, [Fraction(0)], Lp1))
    a2_s = qf_mul(qf_add(zp2_s, qf_mul(a3_s, (one, [Fraction(0)], L))), (L, [Fraction(0)], Lp1))
    a1_s = qf_mul(qf_add(zp1_s, qf_mul(qf_add(a2_s, a3_s), (one, [Fraction(0)], L))), (L, [Fraction(0)], Lp1))
    c1 = qf_div(qf_mul(([Fraction(2)], [Fraction(0)], one), a1_s), qf_mul((L, [Fraction(0)], one), x1_s))
    c2 = qf_div(qf_mul(([Fraction(2)], [Fraction(0)], one), a2_s), qf_mul((L, [Fraction(0)], one), x2_s))

    # Certify c1(1+t) > 0 and c2(1+t) > 0 for ALL t > 0 via all-nonnegative coefficients
    for cname, cx in [("Ryu c1", c1), ("Ryu c2", c2)]:
        check(p_all_nonneg_nonzero(p_shift(cx[2], 1)), f"{cname} den not all>=0")
        check(p_all_nonneg_nonzero(p_shift(cx[0], 1)), f"{cname} p not all>=0")
        check(p_all_nonneg_nonzero(p_shift(cx[1], 1)), f"{cname} q not all>=0")

    L2m1 = p_mul(Lm1, Lp1)
    lam1 = qf_mul(c1, (L2, [Fraction(0)], L2m1))
    lam2 = qf_mul(c2, (L2, [Fraction(0)], L2m1))
    rho2 = qf_simp(Gp, one, p_scale(p_mul(Lp1_2, p_mul(Lp1_2, Lp1_2)), Fraction(2)))

    # Build 4x4 reduced matrix M4(L) after exact reflected-resolvent elimination of x3
    def vouter4(u, v):
        return [[qf_mul(HALF, qf_add(qf_mul(u[i], v[j]), qf_mul(v[i], u[j]))) for j in range(4)] for i in range(4)]

    def vlin4(cs, vs):
        res = [ZERO] * 4
        for c, v in zip(cs, vs, strict=True):
            for i in range(4):
                res[i] = qf_add(res[i], qf_mul(c, v[i]))
        return res

    vz1 = [ONE, ZERO, ZERO, ZERO]
    vz2 = [ZERO, ONE, ZERO, ZERO]
    vx1 = [ZERO, ZERO, ONE, ZERO]
    vx2 = [ZERO, ZERO, ZERO, ONE]
    ninvL = ([Fraction(-1)], [Fraction(0)], L)
    vu1 = vlin4([ONE, NEG], [vz1, vx1])
    vu2 = vlin4([ONE, ONE, NEG], [vx1, vz2, vx2])
    vv2 = vlin4([ONE, NEG], [vz2, vx2])
    vw = vlin4([ONE, NEG, ONE, NEG], [vx1, vz1, vx2, vz2])
    S1 = vouter4(vlin4([ONE, ninvL], [vu1, vx1]), vlin4([ONE, ninvL], [vx1, vu1]))
    S2 = vouter4(vlin4([ONE, ninvL], [vu2, vx2]), vlin4([ONE, ninvL], [vx2, vu2]))
    coeff_w = (p_scale(L, Fraction(2)), [Fraction(0)], Lp1_2)
    V1 = vouter4(vu1, vu1)
    V2 = vouter4(vv2, vv2)
    W2 = vouter4(vw, vw)
    Z4 = [[rho2 if i == j and i < 2 else ZERO for j in range(4)] for i in range(4)]

    M4 = [[ZERO] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            t = qf_sub(qf_sub(Z4[i][j], V1[i][j]), V2[i][j])
            t = qf_add(t, qf_mul(coeff_w, W2[i][j]))
            t = qf_sub(t, qf_mul(lam1, S1[i][j]))
            t = qf_sub(t, qf_mul(lam2, S2[i][j]))
            M4[i][j] = t

    # Verify M4(L) * v4(L) == 0 symbolically over Q(L)[sqrt(D)]
    invLp1 = (one, [Fraction(0)], Lp1)
    v4 = [z1, z2, qf_mul(z1, invLp1), qf_mul(qf_add(qf_mul(z1, invLp1), z2), invLp1)]
    for i in range(4):
        s = ZERO
        for j in range(4):
            s = qf_add(s, qf_mul(M4[i][j], v4[j]))
        check(qf_is_zero(s), f"Ryu M4*v4 != 0 at row {i}")

    # Certify all 3 leading principal minors in order [x2, x1, z1, z2] = [3, 2, 0, 1] strictly positive for ALL L = 1 + t > 1
    ord4 = [3, 2, 0, 1]
    A4 = [[M4[i][j] for j in ord4] for i in ord4]
    d1 = A4[0][0]
    d2 = det_qf([[A4[i][j] for j in range(2)] for i in range(2)], qf_add, qf_sub, qf_mul, ZERO)
    d3 = det_qf([[A4[i][j] for j in range(3)] for i in range(3)], qf_add, qf_sub, qf_mul, ZERO)
    Dt = p_shift(D, 1)

    for dname, dx in [("Ryu Delta_1", d1), ("Ryu Delta_2", d2)]:
        check(p_all_nonneg_nonzero(p_shift(dx[2], 1)), f"{dname} den not all>=0")
        check(p_all_nonneg_nonzero(p_shift(dx[0], 1)), f"{dname} p not all>=0")
        check(p_all_nonneg_nonzero(p_shift(dx[1], 1)), f"{dname} q not all>=0")

    # Delta_3: den > 0, q > 0, and q^2 * D - p^2 > 0 (all nonnegative nonzero coefficients in t = L - 1!)
    p3 = p_shift(d3[0], 1)
    q3 = p_shift(d3[1], 1)
    den3 = p_shift(d3[2], 1)
    check(p_all_nonneg_nonzero(den3), "Ryu Delta_3 den not all>=0")
    check(p_all_nonneg_nonzero(q3), "Ryu Delta_3 q not all>=0")
    margin3 = p_sub(p_mul(p_mul(q3, q3), Dt), p_mul(p3, p3))
    check(p_all_nonneg_nonzero(margin3), "Ryu Delta_3 q^2*D - p^2 not all>=0")


def verify_section6_mt3_all_L_and_offcenter():
    L = [Fraction(0), Fraction(1)]
    one = [Fraction(1)]
    Lp1 = [Fraction(1), Fraction(1)]
    Lm1 = [Fraction(-1), Fraction(1)]
    L2 = p_mul(L, L)
    L3 = p_mul(L2, L)
    Lp1_2 = p_mul(Lp1, Lp1)

    N00 = p_mul(L, Lp1)
    N01 = p_mul(L, Lp1_2)
    N10 = p_add(L3, Lp1)
    N11 = p_mul(L, Lp1)
    G00 = p_add(p_mul(N00, N00), p_mul(N10, N10))
    G01 = p_add(p_mul(N00, N01), p_mul(N10, N11))
    G11 = p_add(p_mul(N01, N01), p_mul(N11, N11))
    check(G00 == [Fraction(1), Fraction(2), Fraction(2), Fraction(4), Fraction(3), Fraction(0), Fraction(1)], "MT3 G00 mismatch")
    check(G01 == [Fraction(0), Fraction(1), Fraction(3), Fraction(4), Fraction(4), Fraction(2)], "MT3 G01 mismatch")
    check(G11 == [Fraction(0), Fraction(0), Fraction(2), Fraction(6), Fraction(7), Fraction(4), Fraction(1)], "MT3 G11 mismatch")
    Gm = p_sub(G00, G11)
    Gp = p_add(G00, G11)
    D = p_add(p_mul(Gm, Gm), p_scale(p_mul(G01, G01), Fraction(4)))
    Dt = p_shift(D, 1)

    qf_simp, qf_add, qf_sub, qf_mul, qf_div, qf_is_zero = make_qf_ops(D)
    ZERO = ([Fraction(0)], [Fraction(0)], one)
    ONE = (one, [Fraction(0)], one)
    NEG = ([Fraction(-1)], [Fraction(0)], one)
    HALF = ([Fraction(1, 2)], [Fraction(0)], one)

    z1 = (p_scale(G01, Fraction(2)), [Fraction(0)], one)
    z2 = (p_scale(Gm, Fraction(-1)), one, one)
    zp1_s = qf_add(qf_mul((N00, [Fraction(0)], one), z1), qf_mul((N01, [Fraction(0)], one), z2))
    zp2_s = qf_add(qf_mul((N10, [Fraction(0)], one), z1), qf_mul((N11, [Fraction(0)], one), z2))
    x1_s = qf_mul((Lp1_2, [Fraction(0)], one), z1)
    x2_s = qf_mul((L, [Fraction(0)], one), qf_sub(qf_mul((Lp1_2, [Fraction(0)], one), z2), qf_mul((p_mul(L, Lp1), [Fraction(0)], one), z1)))
    x3_s = qf_sub(qf_mul((Lp1, [Fraction(0)], one), qf_sub(z1, z2)), qf_mul((L2, [Fraction(0)], one), z1))
    a3_s = qf_mul(qf_sub(ZERO, zp2_s), (L, [Fraction(0)], Lp1))
    a2_s = qf_mul(qf_sub(qf_sub(zp1_s, zp2_s), qf_mul(a3_s, (one, [Fraction(0)], L))), (L, [Fraction(0)], Lp1))
    a1_s = qf_mul(qf_add(qf_sub(zp1_s, a2_s), qf_mul(a3_s, (one, [Fraction(0)], L))), (L, [Fraction(0)], Lp1))
    neg_x3_s = qf_sub(ZERO, x3_s)
    neg_a3_s = qf_sub(ZERO, a3_s)

    def check_sturm_positive_gt1(name, elem):
        dp = p_shift(elem[2], 1)
        pp = p_shift(elem[0], 1)
        qp = p_shift(elem[1], 1)
        check(sturm_roots_in_interval(dp, Fraction(0), None) == 0 and p_eval(dp, Fraction(1)) > 0, f"{name} den not >0")
        if qp == [Fraction(0)]:
            check(sturm_roots_in_interval(pp, Fraction(0), None) == 0 and p_eval(pp, Fraction(1)) > 0, f"{name} rational p not >0")
            return
        if pp == [Fraction(0)]:
            check(sturm_roots_in_interval(qp, Fraction(0), None) == 0 and p_eval(qp, Fraction(1)) > 0, f"{name} radical q not >0")
            return
        r_p = sturm_roots_in_interval(pp, Fraction(0), None)
        r_q = sturm_roots_in_interval(qp, Fraction(0), None)
        if r_p == 0 and r_q == 0 and p_eval(pp, Fraction(1)) > 0 and p_eval(qp, Fraction(1)) > 0:
            check(p_eval(pp, Fraction(1)) > 0 and p_eval(qp, Fraction(1)) > 0, f"{name} both p, q > 0 on t > 0")
            return
        norm_t = p_sub(p_mul(pp, pp), p_mul(p_mul(qp, qp), Dt))
        check(sturm_roots_in_interval(norm_t, Fraction(0), None) == 0, f"{name} norm has positive root")
        # Evaluate sign at t = 1 (L = 2)
        p1, q1, D1 = p_eval(pp, Fraction(1)), p_eval(qp, Fraction(1)), p_eval(Dt, Fraction(1))
        check(QExt(p1, q1, D1) > 0, f"{name} not >0 at L=2")

    check_sturm_positive_gt1("MT3 x1_s", x1_s)
    check_sturm_positive_gt1("MT3 x2_s", x2_s)
    check_sturm_positive_gt1("MT3 a1_s", a1_s)
    check_sturm_positive_gt1("MT3 a2_s", a2_s)
    check_sturm_positive_gt1("MT3 -a3_s", neg_a3_s)

    # Certify -x3_s > 0 on ALL t > 0 via split at t = 1/2
    pp_nx3 = p_shift(neg_x3_s[0], 1)
    qp_nx3 = p_shift(neg_x3_s[1], 1)
    dp_nx3 = p_shift(neg_x3_s[2], 1)
    check(len(dp_nx3) == 1 and dp_nx3[0] == 1, "-x3_s den must be 1")
    check(p_all_nonneg_nonzero(qp_nx3), "-x3_s q not > 0 on t > 0")
    check(sturm_roots_in_interval(pp_nx3, Fraction(1, 2), None) == 0 and p_eval(pp_nx3, Fraction(1, 2)) > 0, "-x3_s p not >0 on [1/2, inf)")
    norm_nx3 = p_sub(p_mul(pp_nx3, pp_nx3), p_mul(p_mul(qp_nx3, qp_nx3), Dt))
    check(sturm_roots_in_interval(norm_nx3, Fraction(0), Fraction(1, 2)) == 0, "-x3_s norm has root in (0, 1/2]")
    check(p_eval(norm_nx3, Fraction(0)) < 0 and p_eval(norm_nx3, Fraction(1, 2)) < 0, "-x3_s norm not <0 on [0, 1/2]")

    # Build scaled 5x5 matrix (-x3_s) * M5(L)
    L2m1 = p_mul(Lm1, Lp1)
    lam1_s = qf_mul(qf_div(qf_mul(([Fraction(2)], [Fraction(0)], one), qf_mul(a1_s, (L, [Fraction(0)], L2m1))), x1_s), neg_x3_s)
    lam2_s = qf_mul(qf_div(qf_mul(([Fraction(2)], [Fraction(0)], one), qf_mul(a2_s, (L2, [Fraction(0)], L2m1))), x2_s), neg_x3_s)
    lam3_s = qf_mul(([Fraction(2)], [Fraction(0)], one), qf_mul(neg_a3_s, (L, [Fraction(0)], L2m1)))
    rho2_s = qf_mul(qf_simp(Gp, one, p_scale(p_mul(Lp1_2, p_mul(Lp1_2, Lp1_2)), Fraction(2))), neg_x3_s)

    def vouter5(u, v):
        return [[qf_mul(HALF, qf_add(qf_mul(u[i], v[j]), qf_mul(v[i], u[j]))) for j in range(5)] for i in range(5)]

    def vlin5(cs, vs):
        res = [ZERO] * 5
        for c, v in zip(cs, vs, strict=True):
            for i in range(5):
                res[i] = qf_add(res[i], qf_mul(c, v[i]))
        return res

    ez = [[ONE if i == k else ZERO for i in range(5)] for k in range(5)]
    ez1, ez2, ex1, ex2, ex3 = ez
    ninvL = ([Fraction(-1)], [Fraction(0)], L)
    u1 = vlin5([ONE, NEG], [ez1, ex1])
    u2 = vlin5([ONE, NEG, ONE, NEG], [ez2, ez1, ex1, ex2])
    u3 = vlin5([ONE, ONE, NEG, NEG], [ex1, ex2, ex3, ez2])
    zp1 = vlin5([ONE, ONE, NEG], [ez1, ex2, ex1])
    zp2 = vlin5([ONE, ONE, NEG], [ez2, ex3, ex2])
    S1 = vouter5(vlin5([ONE, ninvL], [u1, ex1]), vlin5([ONE, ninvL], [ex1, u1]))
    S2 = vouter5(vlin5([ONE, ninvL], [u2, ex2]), vlin5([ONE, ninvL], [ex2, u2]))
    S3 = vouter5(vlin5([ONE, ninvL], [u3, ex3]), vlin5([ONE, ninvL], [ex3, u3]))
    Zp1, Zp2 = vouter5(zp1, zp1), vouter5(zp2, zp2)
    Z5 = [[rho2_s if i == j and i < 2 else ZERO for j in range(5)] for i in range(5)]
    M5s = [[ZERO] * 5 for _ in range(5)]
    for i in range(5):
        for j in range(5):
            t = qf_sub(Z5[i][j], qf_mul(neg_x3_s, qf_add(Zp1[i][j], Zp2[i][j])))
            t = qf_sub(t, qf_mul(lam1_s, S1[i][j]))
            t = qf_sub(t, qf_mul(lam2_s, S2[i][j]))
            t = qf_sub(t, qf_mul(lam3_s, S3[i][j]))
            M5s[i][j] = t

    # Verify M5s * v5 == 0 symbolically over Q(L)[sqrt(D)]
    Lp1_3 = p_mul(Lp1_2, Lp1)
    invLp1_3 = (one, [Fraction(0)], Lp1_3)
    v5 = [z1, z2, qf_mul(x1_s, invLp1_3), qf_mul(x2_s, invLp1_3), qf_mul(x3_s, invLp1_3)]
    for i in range(5):
        s = ZERO
        for j in range(5):
            s = qf_add(s, qf_mul(M5s[i][j], v5[j]))
        check(qf_is_zero(s), f"MT3 M5s*v5 != 0 at row {i}")

    # Certify all 4 leading principal minors in order [x3, x2, x1, z1, z2] = [4, 3, 2, 0, 1] > 0 for ALL L > 1
    ord5 = [4, 3, 2, 0, 1]
    A5 = [[M5s[i][j] for j in ord5] for i in ord5]
    for k in [1, 2, 3, 4]:
        dk = det_qf([[A5[i][j] for j in range(k)] for i in range(k)], qf_add, qf_sub, qf_mul, ZERO)
        check_sturm_positive_gt1(f"MT3 Delta_{k}", dk)

    # Exact off-centered point LDL^T certificates over QExt for MT3 (0 < mu < L, mu*L != 1)
    for mu, Lv in [(Fraction(1), Fraction(2)), (Fraction(2), Fraction(4)), (Fraction(1, 10), Fraction(1, 2)), (Fraction(1), Fraction(5))]:
        a = Fraction(1) / (Fraction(1) + Lv)
        b = Fraction(1) / (Fraction(1) + mu)
        M00 = (Fraction(1) - a) * (Fraction(1) - b)
        M01 = b
        M10 = a * a + b * (Fraction(1) - a) ** 2
        M11 = (Fraction(1) - a) * (Fraction(1) - b)
        g00 = M00 * M00 + M10 * M10
        g01 = M00 * M01 + M10 * M11
        g11 = M01 * M01 + M11 * M11
        disc = (g00 - g11) ** 2 + Fraction(4) * g01 * g01
        rho2_q = QExt((g00 + g11) / 2, Fraction(1, 2), disc)
        z1_q = QExt(Fraction(2) * g01, Fraction(0), disc)
        z2_q = QExt(g11 - g00, Fraction(1), disc)
        x1_q = a * z1_q
        x2_q = b * (z2_q + (a - Fraction(1)) * z1_q)
        x3_q = a * (x1_q + x2_q - z2_q)
        zp1_q = z1_q + x2_q - x1_q
        zp2_q = z2_q + x3_q - x2_q
        a3_q = -zp2_q / (Fraction(1) + Fraction(1) / Lv)
        a2_q = (zp1_q - zp2_q - a3_q / Lv) / (Fraction(1) + mu)
        a1_q = (zp1_q - a2_q + a3_q / Lv) / (Fraction(1) + Fraction(1) / Lv)
        l1_q = Fraction(2) * a1_q / ((Lv - mu) * x1_q)
        l2_q = Fraction(2) * a2_q / ((Fraction(1) - mu / Lv) * x2_q)
        l3_q = Fraction(2) * a3_q / ((Lv - mu) * x3_q)
        check(l1_q > 0 and l2_q > 0 and l3_q > 0, f"Off-centered MT3 multipliers not >0 at {(mu, Lv)}")
        # Build exact 5x5 matrix over QExt and verify rank-4 LDL^T in order [x3, x2, x1, z1, z2]
        Z0 = QExt(0, 0, disc)
        O1 = QExt(1, 0, disc)
        def vo_q(u, v):
            return [[(u[i] * v[j] + v[i] * u[j]) / 2 for j in range(5)] for i in range(5)]
        def vl_q(cs, vs):
            r = [Z0] * 5
            for c, v in zip(cs, vs, strict=True):
                for i in range(5):
                    r[i] = r[i] + c * v[i]
            return r
        eq = [[O1 if i == k else Z0 for i in range(5)] for k in range(5)]
        qz1, qz2, qx1, qx2, qx3 = eq
        qu1 = vl_q([O1, -O1], [qz1, qx1])
        qu2 = vl_q([O1, -O1, O1, -O1], [qz2, qz1, qx1, qx2])
        qu3 = vl_q([O1, O1, -O1, -O1], [qx1, qx2, qx3, qz2])
        qzp1 = vl_q([O1, O1, -O1], [qz1, qx2, qx1])
        qzp2 = vl_q([O1, O1, -O1], [qz2, qx3, qx2])
        qS1 = vo_q(vl_q([O1, -mu * O1], [qu1, qx1]), vl_q([O1, -(Fraction(1) / Lv) * O1], [qx1, qu1]))
        qS2 = vo_q(vl_q([O1, -mu * O1], [qu2, qx2]), vl_q([O1, -(Fraction(1) / Lv) * O1], [qx2, qu2]))
        qS3 = vo_q(vl_q([O1, -mu * O1], [qu3, qx3]), vl_q([O1, -(Fraction(1) / Lv) * O1], [qx3, qu3]))
        qZp1, qZp2 = vo_q(qzp1, qzp1), vo_q(qzp2, qzp2)
        M_q = [[(rho2_q if i == j and i < 2 else Z0) - qZp1[i][j] - qZp2[i][j] - l1_q * qS1[i][j] - l2_q * qS2[i][j] - l3_q * qS3[i][j] for j in range(5)] for i in range(5)]
        ord_q = [4, 3, 2, 0, 1]
        Aq = [[M_q[i][j] for j in ord_q] for i in ord_q]
        pivs_q, ok_q = ldlt_pivots_exact(Aq, Z0)
        check(ok_q and all(pivs_q[k] > 0 for k in range(4)) and pivs_q[4] == 0, f"Off-centered MT3 LDLT failed at {(mu, Lv)}")


# ---------------------------------------------------------------------------
# SECTION 7: Theorem 4 — Dominance, Spectral Separation, Fiedler Law, Accel
# ---------------------------------------------------------------------------

def verify_section7_dominance_fiedler_accel():
    # 1. Theorem 4(1): Exact positive-coefficient dominance rho_Ryu(L) < rho_MT3(L) for ALL L >= 1
    L = [Fraction(0), Fraction(1)]
    one = [Fraction(1)]
    Lp1 = [Fraction(1), Fraction(1)]
    Lp2 = [Fraction(2), Fraction(1)]
    L2 = p_mul(L, L)
    L3 = p_mul(L2, L)
    Lp1_2 = p_mul(Lp1, Lp1)

    RG00 = [Fraction(1), Fraction(0), Fraction(6), Fraction(6), Fraction(2), Fraction(2), Fraction(1)]
    RG01 = [Fraction(0), Fraction(-1), Fraction(-1), Fraction(-3), Fraction(-5), Fraction(-2)]
    RG11 = [Fraction(0), Fraction(0), Fraction(1), Fraction(2), Fraction(2), Fraction(2), Fraction(1)]
    RD = p_add(p_mul(p_sub(RG00, RG11), p_sub(RG00, RG11)), p_scale(p_mul(RG01, RG01), Fraction(4)))

    MG00 = [Fraction(1), Fraction(2), Fraction(2), Fraction(4), Fraction(3), Fraction(0), Fraction(1)]
    MG01 = [Fraction(0), Fraction(1), Fraction(3), Fraction(4), Fraction(4), Fraction(2)]
    MG11 = [Fraction(0), Fraction(0), Fraction(2), Fraction(6), Fraction(7), Fraction(4), Fraction(1)]
    MD = p_add(p_mul(p_sub(MG00, MG11), p_sub(MG00, MG11)), p_scale(p_mul(MG01, MG01), Fraction(4)))

    tr_diff_t = p_shift(p_sub(p_add(MG00, MG11), p_add(RG00, RG11)), 1)
    D_diff_t = p_shift(p_sub(MD, RD), 1)
    check(tr_diff_t == [Fraction(7), Fraction(26), Fraction(39), Fraction(26), Fraction(6)], "Trace diff poly mismatch")
    check(D_diff_t == [Fraction(157), Fraction(1128), Fraction(3648), Fraction(7016), Fraction(9015), Fraction(8232), Fraction(5488), Fraction(2648), Fraction(876), Fraction(176), Fraction(16)], "Disc diff poly mismatch")
    check(all(c > 0 for c in tr_diff_t) and all(c > 0 for c in D_diff_t), "Dominance polynomials must have all >0 coeffs")
    # At L = 1: rho_Ryu^2(1) = 13/32 < (33 + sqrt(833))/128 = rho_MT3^2(1)
    check(p_eval(p_add(RG00, RG11), Fraction(1)) == 26 and p_eval(RD, Fraction(1)) == 676, "Ryu L=1 check")
    check(p_eval(p_add(MG00, MG11), Fraction(1)) == 33 and p_eval(MD, Fraction(1)) == 833, "MT3 L=1 check")
    check(QExt(Fraction(13, 32), Fraction(0), 833) < QExt(Fraction(33, 128), Fraction(1, 128), 833), "L=1 strict dominance")

    # 2. Theorem 4(2): Exact kappa = 1 metric-independent spectral separation
    # At A_1 = A_2 = A_3 = I (j = 1/2):
    # Ryu: M(th) = I + th*[[-5/8, -1/4], [-3/8, -3/4]], eigs 1 - 3/8*th and 1 - th
    for th, e1, e2 in [(Fraction(1), Fraction(5, 8), Fraction(0)), (Fraction(16, 11), Fraction(5, 11), Fraction(-5, 11))]:
        M_r = [[Fraction(1) - Fraction(5, 8) * th, -Fraction(1, 4) * th], [-Fraction(3, 8) * th, Fraction(1) - Fraction(3, 4) * th]]
        check(M_r[0][0] + M_r[1][1] == e1 + e2, "Ryu kappa=1 trace")
        check(M_r[0][0] * M_r[1][1] - M_r[0][1] * M_r[1][0] == e1 * e2, "Ryu kappa=1 det")
    # MT3: M(g) = I + g*[[-3/4, 1/2], [3/8, -3/4]], eigs 1 - (3 +- sqrt(3))/4 * g
    for g, e1, e2 in [
        (Fraction(1), QExt(Fraction(1, 4), Fraction(1, 4), 3), QExt(Fraction(1, 4), Fraction(-1, 4), 3)),
        (Fraction(4, 3), QExt(0, Fraction(1, 3), 3), QExt(0, Fraction(-1, 3), 3)),
    ]:
        M_m = [[Fraction(1) - Fraction(3, 4) * g, Fraction(1, 2) * g], [Fraction(3, 8) * g, Fraction(1) - Fraction(3, 4) * g]]
        check(QExt(M_m[0][0] + M_m[1][1], 0, 3) == e1 + e2, "MT3 kappa=1 trace")
        check(QExt(M_m[0][0] * M_m[1][1] - M_m[0][1] * M_m[1][0], 0, 3) == e1 * e2, "MT3 kappa=1 det")
    check(QExt(Fraction(5, 8), 0, 3) < QExt(Fraction(1, 4), Fraction(1, 4), 3), "5/8 < (1+sqrt(3))/4")
    check(QExt(Fraction(5, 11), 0, 3) < QExt(0, Fraction(1, 3), 3), "5/11 < 1/sqrt(3)")

    # 3. Theorem 4(3): Exact first-order Fiedler expansion T_{MT,n}(LI) = I - gamma*r*(B B^T) + O(r^2) for n = 2..6
    for n in [2, 3, 4, 5, 6]:
        # Build exact polynomial entries in r for T_{MT,n} at j_1 = ... = j_n = r, gamma = 1
        # Represent X[i][c] as polynomial in r (deg <= n)
        r_p = [Fraction(0), Fraction(1)]
        X = [[[Fraction(0)] for _ in range(n - 1)] for _ in range(n)]
        X[0][0] = r_p
        for i in range(1, n - 1):
            for c in range(n - 1):
                inp = X[i - 1][c]
                if c == i:
                    inp = p_add(inp, [Fraction(1)])
                if c == i - 1:
                    inp = p_sub(inp, [Fraction(1)])
                X[i][c] = p_mul(r_p, inp)
        for c in range(n - 1):
            inp = p_add(X[0][c], X[n - 2][c])
            if c == n - 2:
                inp = p_sub(inp, [Fraction(1)])
            X[n - 1][c] = p_mul(r_p, inp)
        # Extract O(r^0) and O(r^1) coefficients of T = I + (X[i+1] - X[i])!
        # B * B^T is (n-1)x(n-1) tridiagonal with 2 on diag, -1 on super/sub-diag
        for i in range(n - 1):
            for c in range(n - 1):
                entry = p_sub(X[i + 1][c], X[i][c])
                if i == c:
                    entry = p_add(entry, [Fraction(1)])
                c0 = entry[0] if len(entry) > 0 else Fraction(0)
                c1 = entry[1] if len(entry) > 1 else Fraction(0)
                exp0 = Fraction(1) if i == c else Fraction(0)
                exp1 = Fraction(-2) if i == c else (Fraction(1) if abs(i - c) == 1 else Fraction(0))
                check(c0 == exp0 and c1 == exp1, f"Fiedler expansion mismatch at n={n}, ({i},{c})")

    # 4. Theorem 4(4): Certified purely rational super-over-relaxation acceleration beyond (0, 1]!
    # (a) Ryu on S_{1/2, 2}^3: theta = 6/5, rho^2 = 23/50, lam = (21/20, 39/10, 3)
    def build_5x5_rational(algo, theta, mu, Lv, rho2, lams):
        ez = [[Fraction(1) if i == k else Fraction(0) for i in range(5)] for k in range(5)]
        z1, z2, x1, x2, x3 = ez
        if algo == "Ryu":
            u1 = [z1[i] - x1[i] for i in range(5)]
            u2 = [x1[i] + z2[i] - x2[i] for i in range(5)]
            u3 = [x1[i] - z1[i] + x2[i] - z2[i] - x3[i] for i in range(5)]
            zp1 = [z1[i] + theta * (x3[i] - x1[i]) for i in range(5)]
            zp2 = [z2[i] + theta * (x3[i] - x2[i]) for i in range(5)]
        else:
            u1 = [z1[i] - x1[i] for i in range(5)]
            u2 = [z2[i] - z1[i] + x1[i] - x2[i] for i in range(5)]
            u3 = [x1[i] + x2[i] - x3[i] - z2[i] for i in range(5)]
            zp1 = [z1[i] + theta * (x2[i] - x1[i]) for i in range(5)]
            zp2 = [z2[i] + theta * (x3[i] - x2[i]) for i in range(5)]
        def so(a, b):
            return [[(a[i] * b[j] + b[i] * a[j]) / Fraction(2) for j in range(5)] for i in range(5)]
        Z = [[rho2 if i == j and i < 2 else Fraction(0) for j in range(5)] for i in range(5)]
        Zp1, Zp2 = so(zp1, zp1), so(zp2, zp2)
        Ss = []
        for x, u in [(x1, u1), (x2, u2), (x3, u3)]:
            a = [u[i] - mu * x[i] for i in range(5)]
            b = [x[i] - u[i] / Lv for i in range(5)]
            Ss.append(so(a, b))
        return [[Z[i][j] - Zp1[i][j] - Zp2[i][j] - lams[0] * Ss[0][i][j] - lams[1] * Ss[1][i][j] - lams[2] * Ss[2][i][j] for j in range(5)] for i in range(5)]

    M_ryu_acc = build_5x5_rational("Ryu", Fraction(6, 5), Fraction(1, 2), Fraction(2), Fraction(23, 50), [Fraction(21, 20), Fraction(39, 10), Fraction(3)])
    ok_ra, _ = is_spd_fraction(M_ryu_acc)
    check(ok_ra, "Ryu super-over-relaxation rational certificate at theta=6/5 must be SPD")
    # Prove lower bound on ALL theta in (0, 1]: at (2I, 2I, 2I), M(1) = 1/27*[[13, -6], [-8, 12]]
    # Pick rational test vector u = (4, -3) (close to top singular vector): check -u^T D u > ||D u||^2 AND ||M(1) u||^2 / ||u||^2 > 23/50!
    M1_ryu = [[Fraction(13, 27), Fraction(-6, 27)], [Fraction(-8, 27), Fraction(12, 27)]]
    D_ryu = [[M1_ryu[i][j] - (Fraction(1) if i == j else Fraction(0)) for j in range(2)] for i in range(2)]
    u_r = [Fraction(4), Fraction(-3)]
    Du_r = [sum(D_ryu[i][j] * u_r[j] for j in range(2)) for i in range(2)]
    M1u_r = [sum(M1_ryu[i][j] * u_r[j] for j in range(2)) for i in range(2)]
    uDu_r = sum(u_r[i] * Du_r[i] for i in range(2))
    Du2_r = sum(Du_r[i] * Du_r[i] for i in range(2))
    check(-uDu_r > Du2_r, "Ryu q(theta) along u_r must be strictly decreasing on [0, 1]")
    check(sum(x * x for x in M1u_r) / sum(x * x for x in u_r) > Fraction(23, 50), "Ryu theta in (0,1] lower bound must strictly exceed 23/50")
    check(Fraction(23, 50) < QExt(Fraction(413, 1458), Fraction(1, 1458), 123913), "Exact 23/50 < rho_Ryu^2(2)")
    # Exact QExt top-singular-vector derivative-ratio verification for Ryu at (2I, 2I, 2I):
    # M1_ryu^T M1_ryu = 1/729 * [[233, -174], [-174, 180]], top eig (413 + sqrt(123913))/1458
    # Unnormalized top eigenvector u_top = (348, 53 - sqrt(123913)) in Q(sqrt(123913))
    u_rt = [QExt(348, 0, 123913), QExt(53, -1, 123913)]
    Du_rt = [D_ryu[0][0] * u_rt[0] + D_ryu[0][1] * u_rt[1], D_ryu[1][0] * u_rt[0] + D_ryu[1][1] * u_rt[1]]
    M1u_rt = [M1_ryu[0][0] * u_rt[0] + M1_ryu[0][1] * u_rt[1], M1_ryu[1][0] * u_rt[0] + M1_ryu[1][1] * u_rt[1]]
    uDu_rt = u_rt[0] * Du_rt[0] + u_rt[1] * Du_rt[1]
    Du2_rt = Du_rt[0] * Du_rt[0] + Du_rt[1] * Du_rt[1]
    u2_rt = u_rt[0] * u_rt[0] + u_rt[1] * u_rt[1]
    M1u2_rt = M1u_rt[0] * M1u_rt[0] + M1u_rt[1] * M1u_rt[1]
    check(-uDu_rt > Fraction(344, 100) * Du2_rt, "Ryu exact top singular vector -<u,Du>/||Du||^2 > 3.44 failed")
    check(M1u2_rt == QExt(Fraction(413, 1458), Fraction(1, 1458), 123913) * u2_rt, "Ryu top singular vector Rayleigh check failed")

    # (b) MT3 on S_{1, 2}^3: gamma = 7/5, rho^2 = 13/25, lam = (15/2, 4, 21/10)
    M_mt3_acc = build_5x5_rational("MT3", Fraction(7, 5), Fraction(1), Fraction(2), Fraction(13, 25), [Fraction(15, 2), Fraction(4), Fraction(21, 10)])
    ok_ma, _ = is_spd_fraction(M_mt3_acc)
    check(ok_ma, "MT3 super-over-relaxation rational certificate at gamma=7/5 must be SPD")
    # Lower bound on ALL gamma in (0, 1]: at (2I, I, 2I), M(1) = [[1/3, 1/2], [1/3, 1/3]]
    M1_mt3 = [[Fraction(1, 3), Fraction(1, 2)], [Fraction(1, 3), Fraction(1, 3)]]
    D_mt3 = [[M1_mt3[i][j] - (Fraction(1) if i == j else Fraction(0)) for j in range(2)] for i in range(2)]
    u_m = [Fraction(4), Fraction(5)]
    Du_m = [sum(D_mt3[i][j] * u_m[j] for j in range(2)) for i in range(2)]
    M1u_m = [sum(M1_mt3[i][j] * u_m[j] for j in range(2)) for i in range(2)]
    uDu_m = sum(u_m[i] * Du_m[i] for i in range(2))
    Du2_m = sum(Du_m[i] * Du_m[i] for i in range(2))
    check(-uDu_m > Du2_m, "MT3 q(gamma) along u_m must be strictly decreasing on [0, 1]")
    check(sum(x * x for x in M1u_m) / sum(x * x for x in u_m) > Fraction(13, 25), "MT3 gamma in (0,1] lower bound must strictly exceed 13/25")
    check(Fraction(13, 25) < QExt(Fraction(21, 72), Fraction(5, 72), 17), "Exact 13/25 < (21+5*sqrt(17))/72")
    # Exact QExt top-singular-vector derivative-ratio verification for MT3 at (2I, I, 2I):
    # M1_mt3^T M1_mt3 = 1/36 * [[8, 10], [10, 13]], top eig (21 + 5*sqrt(17))/72
    # Unnormalized top eigenvector u_top = (20, 5 + 5*sqrt(17)) = 5*(4, 1 + sqrt(17)) in Q(sqrt(17))
    u_mt = [QExt(4, 0, 17), QExt(1, 1, 17)]
    Du_mt = [D_mt3[0][0] * u_mt[0] + D_mt3[0][1] * u_mt[1], D_mt3[1][0] * u_mt[0] + D_mt3[1][1] * u_mt[1]]
    M1u_mt = [M1_mt3[0][0] * u_mt[0] + M1_mt3[0][1] * u_mt[1], M1_mt3[1][0] * u_mt[0] + M1_mt3[1][1] * u_mt[1]]
    uDu_mt = u_mt[0] * Du_mt[0] + u_mt[1] * Du_mt[1]
    Du2_mt = Du_mt[0] * Du_mt[0] + Du_mt[1] * Du_mt[1]
    u2_mt = u_mt[0] * u_mt[0] + u_mt[1] * u_mt[1]
    M1u2_mt = M1u_mt[0] * M1u_mt[0] + M1u_mt[1] * M1u_mt[1]
    check(-uDu_mt > Fraction(255, 100) * Du2_mt, "MT3 exact top singular vector -<u,Du>/||Du||^2 > 2.55 failed")
    check(M1u2_mt == QExt(Fraction(21, 72), Fraction(5, 72), 17) * u2_mt, "MT3 top singular vector Rayleigh check failed")


# ---------------------------------------------------------------------------
# SECTION 8: Strict Negative Controls
# ---------------------------------------------------------------------------

def verify_section8_negative_controls():
    # 1. Perturb Ryu super-over-relaxation rho^2 below achievable value (23/50 -> 44/100): must fail PSD!
    ez = [[Fraction(1) if i == k else Fraction(0) for i in range(5)] for k in range(5)]
    z1, z2, x1, x2, x3 = ez
    def so(a, b):
        return [[(a[i] * b[j] + b[i] * a[j]) / Fraction(2) for j in range(5)] for i in range(5)]
    u1 = [z1[i] - x1[i] for i in range(5)]
    u2 = [x1[i] + z2[i] - x2[i] for i in range(5)]
    u3 = [x1[i] - z1[i] + x2[i] - z2[i] - x3[i] for i in range(5)]
    th = Fraction(6, 5)
    zp1 = [z1[i] + th * (x3[i] - x1[i]) for i in range(5)]
    zp2 = [z2[i] + th * (x3[i] - x2[i]) for i in range(5)]
    Zp1, Zp2 = so(zp1, zp1), so(zp2, zp2)
    Ss = [so([u[i] - Fraction(1, 2) * x[i] for i in range(5)], [x[i] - u[i] / Fraction(2) for i in range(5)]) for x, u in [(x1, u1), (x2, u2), (x3, u3)]]
    lams = [Fraction(21, 20), Fraction(39, 10), Fraction(3)]
    M_bad_rho = [[(Fraction(44, 100) if i == j and i < 2 else Fraction(0)) - Zp1[i][j] - Zp2[i][j] - lams[0] * Ss[0][i][j] - lams[1] * Ss[1][i][j] - lams[2] * Ss[2][i][j] for j in range(5)] for i in range(5)]
    check(not is_psd_fraction(M_bad_rho)[0], "Negative control: rho^2=0.44 must NOT be PSD")

    # 2. Sign-flip negative control on S_3 in Ryu certificate: must fail PSD!
    M_flip = [[(Fraction(23, 50) if i == j and i < 2 else Fraction(0)) - Zp1[i][j] - Zp2[i][j] - lams[0] * Ss[0][i][j] - lams[1] * Ss[1][i][j] + lams[2] * Ss[2][i][j] for j in range(5)] for i in range(5)]
    check(not is_psd_fraction(M_flip)[0], "Negative control: sign-flipped S_3 must NOT be PSD")

    # 3. Dropping strong monotonicity (mu = 0) at super-over-relaxed theta = 6/5: must fail PSD!
    Ss_mu0 = [so(u, [x[i] - u[i] / Fraction(2) for i in range(5)]) for x, u in [(x1, u1), (x2, u2), (x3, u3)]]
    M_mu0 = [[(Fraction(23, 50) if i == j and i < 2 else Fraction(0)) - Zp1[i][j] - Zp2[i][j] - lams[0] * Ss_mu0[0][i][j] - lams[1] * Ss_mu0[1][i][j] - lams[2] * Ss_mu0[2][i][j] for j in range(5)] for i in range(5)]
    check(not is_psd_fraction(M_mu0)[0], "Negative control: mu=0 at theta=6/5 must NOT be PSD")

    # 4. Boundary-crossing negative control on Ryu hyperbola: (4/3, 1/2) is boundary, (4/3 + 1/1000, 1/2) breaks PSD!
    Q_bnd = build_Q_ryu(Fraction(4, 3), Fraction(1, 2), [Fraction(0)] * 3)
    Q_over = build_Q_ryu(Fraction(4, 3) + Fraction(1, 1000), Fraction(1, 2), [Fraction(0)] * 3)
    check(is_psd_fraction(Q_bnd)[0], "Hyperbola boundary must be PSD")
    check(not is_psd_fraction(Q_over)[0], "Negative control: 1/1000 past hyperbola boundary must NOT be PSD")

    # 5. Inside-frontier stability negative control: direct exact rational LDL^T Lyapunov certificate
    #    Theta^{-1} - T_in^T Theta^{-1} T_in > 0 (proving rho_spec(T_in) < 1 directly, not from Routh False!)
    T_in = build_ryu_2d_matrix([Fraction(0)] * 3, [Fraction(50), Fraction(30), Fraction(-40)], Fraction(4, 3), Fraction(1, 3))
    w_inv = [Fraction(3, 4), Fraction(3, 4), Fraction(3), Fraction(3)]
    lyap_diff = [
        [
            (w_inv[i] if i == j else Fraction(0))
            - sum(T_in[k][i] * w_inv[k] * T_in[k][j] for k in range(4))
            for j in range(4)
        ]
        for i in range(4)
    ]
    ok_lyap, lyap_pivs = is_spd_fraction(lyap_diff)
    check(ok_lyap and len(lyap_pivs) == 4 and all(p > 0 for p in lyap_pivs), "Direct Theta^{-1} - T^T Theta^{-1} T SPD check failed")
    check(not has_eigenvalue_outside_unit_disk(T_in), "Instability detector must not falsely trigger on strictly stable T_in")

    # 6. Helper contract unit tests: Sturm at root 0 and QExt with square radicand
    check(sturm_roots_in_interval([Fraction(0), Fraction(1)], Fraction(-1), Fraction(1)) == 1, "Sturm p(x)=x on (-1,1] must find 1 root")
    check(sturm_roots_in_interval([Fraction(0), Fraction(1)], Fraction(-1), Fraction(0)) == 1, "Sturm p(x)=x on (-1,0] must find 1 root")
    check(sturm_roots_in_interval([Fraction(0), Fraction(1)], Fraction(0), Fraction(1)) == 0, "Sturm p(x)=x on (0,1] must find 0 roots")
    check(sturm_roots_in_interval([Fraction(0), Fraction(-1), Fraction(1)], Fraction(-1), Fraction(1)) == 2, "Sturm x^2-x on (-1,1] must find 2 roots")
    check(QExt(2, -1, 4) == 0 and QExt(2, -1, 4) == QExt(0, 0, 4), "QExt(2,-1,4) must equal 0")
    check(QExt(3, -1, 4) == 1 and QExt(2, -1, 4) != 1, "QExt square-radicand equality check failed")
    check(Fraction(1) / QExt(2, 1, 4) == Fraction(1, 4), "1 / QExt(2,1,4) must equal 1/4")


def main():
    verify_section1_energy_identities()
    verify_section2_block_relaxation()
    verify_section3_chiral_boundary()
    verify_section4_super_over_relaxation()
    verify_section5_ryu_all_L()
    verify_section6_mt3_all_L_and_offcenter()
    verify_section7_dominance_fiedler_accel()
    verify_section8_negative_controls()
    print(
        f"ALL {CHECK_COUNT} THEOREM/WITNESS CHECKS + {EXACT_DIV_COUNT} EXACT POLYNOMIAL DIVISIONS PASSED "
        "(ZERO FLOATS, ZERO ASSERTS, ZERO TOLERANCE SLACK)."
    )


if __name__ == "__main__":
    main()
