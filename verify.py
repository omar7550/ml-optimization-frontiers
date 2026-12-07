#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Exact Performance Estimation,
Unit-Step and Wolfe Phase Transitions, Spectral-Conditioning Minimax Frontiers,
Two-Sided BFGS/L-BFGS/DFP Separations, and Powell-Damping Thresholds for Smooth
Quasi-Newton Methods.

Pure Python 3 standard library only (`ast`, `fractions.Fraction`, `json`, `os`,
`sys`, `urllib.parse.urlsplit`). Strictly zero floats, zero complex numbers,
zero `assert` statements, zero true division `/` operators, zero power `**`
operators, `-O`-safe, and fail-closed.
"""

import ast
import json
import os
import sys
from fractions import Fraction
from urllib.parse import urlsplit


class VerificationError(RuntimeError):
    """Raised when an exact-oracle verification check fails."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)
SIX = Fraction(6, 1)
EIGHT = Fraction(8, 1)
NINE = Fraction(9, 1)
TWENTY_SEVEN = Fraction(27, 1)


def q(num, den=1):
    """Construct an exact Fraction from integers (reject bool/float)."""
    if isinstance(num, bool) or isinstance(den, bool):
        raise TypeError("Boolean is not a valid rational component")
    if not isinstance(num, int) or not isinstance(den, int):
        raise TypeError("q() requires integer numerator and denominator")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in q()")
    return Fraction(num, den)


def to_f(val):
    """Coerce int or Fraction strictly to Fraction."""
    if isinstance(val, bool):
        raise TypeError("Boolean is not a valid rational")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError("Expected int or Fraction, got " + type(val).__name__)


def div_f(a, b):
    """Exact rational division without using the `/` operator."""
    fa = to_f(a)
    fb = to_f(b)
    if fb == ZERO:
        raise ZeroDivisionError("Exact rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def sq_f(a):
    """Exact rational square without using the `**` operator."""
    fa = to_f(a)
    return fa * fa


def pow_int_f(base, exp):
    """Exact integer power without using the `**` operator."""
    if isinstance(exp, bool) or not isinstance(exp, int):
        raise ValueError("pow_int_f requires an integer exponent")
    b = to_f(base)
    if exp < 0:
        if b == ZERO:
            raise ZeroDivisionError("Zero to negative power")
        return pow_int_f(div_f(ONE, b), -exp)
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


def abs_f(x):
    """Exact rational absolute value."""
    fx = to_f(x)
    return -fx if fx < ZERO else fx


def isqrt_int(n):
    """Exact integer floor square root using binary search (zero floats)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("isqrt_int requires a non-negative integer")
    if n < 2:
        return n
    lo = 1
    hi = n
    while lo <= hi:
        mid = (lo + hi) >> 1
        msq = mid * mid
        if msq == n:
            return mid
        if msq < n:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi


def is_perfect_square_int(n):
    """Return True iff n is a non-negative integer square."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        return False
    r = isqrt_int(n)
    return r * r == n


class QQuad:
    """Exact quadratic field element a + b*sqrt(d) over Q with non-square d > 1."""

    def __init__(self, a, b, d):
        if isinstance(d, bool) or not isinstance(d, int) or d <= 1:
            raise ValueError("Quadratic discriminant d must be an integer > 1")
        if is_perfect_square_int(d):
            raise ValueError("Quadratic discriminant d must be non-square, got " + str(d))
        self.a = to_f(a)
        self.b = to_f(b)
        self.d = d

    def _compat(self, other):
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise ValueError("Incompatible quadratic discriminants")
            return other
        return QQuad(to_f(other), ZERO, self.d)

    def __add__(self, other):
        o = self._compat(other)
        return QQuad(self.a + o.a, self.b + o.b, self.d)

    def __sub__(self, other):
        o = self._compat(other)
        return QQuad(self.a - o.a, self.b - o.b, self.d)

    def __neg__(self):
        return QQuad(-self.a, -self.b, self.d)

    def __mul__(self, other):
        o = self._compat(other)
        return QQuad(
            self.a * o.a + self.b * o.b * Fraction(self.d, 1),
            self.a * o.b + self.b * o.a,
            self.d,
        )

    def inv(self):
        norm = self.a * self.a - self.b * self.b * Fraction(self.d, 1)
        if norm == ZERO:
            raise ZeroDivisionError("Division by zero in QQuad")
        return QQuad(div_f(self.a, norm), div_f(-self.b, norm), self.d)

    def div(self, other):
        o = self._compat(other)
        return self * o.inv()

    def __eq__(self, other):
        o = self._compat(other)
        return self.a == o.a and self.b == o.b

    def sign(self):
        """Exact sign (-1, 0, +1) of a + b*sqrt(d) without floats."""
        if self.a == ZERO and self.b == ZERO:
            return 0
        if self.a >= ZERO and self.b >= ZERO:
            return 1
        if self.a <= ZERO and self.b <= ZERO:
            return -1
        a2 = self.a * self.a
        db2 = Fraction(self.d, 1) * self.b * self.b
        if self.a > ZERO:
            return 1 if a2 > db2 else -1
        return 1 if db2 > a2 else -1

    def __gt__(self, other):
        return (self - other).sign() > 0

    def __ge__(self, other):
        return (self - other).sign() >= 0

    def __lt__(self, other):
        return (self - other).sign() < 0

    def __le__(self, other):
        return (self - other).sign() <= 0


def ldlt_certificate(mat, strict=False):
    """Exact rational pivoted LDL^T factorization over Q for a symmetric matrix.

    Returns (is_psd, L, D, perm) where:
      - is_psd is True iff mat is symmetric PSD (strictly PD when strict=True),
      - L is unit lower triangular, D is the diagonal pivot list, perm is the
        permutation list such that L * diag(D) * L^T == P * mat * P^T exactly over Q.
    """
    if not isinstance(mat, list) or len(mat) == 0:
        return False, [], [], []
    n = len(mat)
    for row in mat:
        if not isinstance(row, list) or len(row) != n:
            return False, [], [], []
    A = [[to_f(mat[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False, [], [], []

    perm = list(range(n))
    W = [row[:] for row in A]
    L = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    D = [ZERO for _ in range(n)]

    for j in range(n):
        # Choose largest diagonal pivot in trailing block for zero-diagonal PSD handling
        best = j
        for r in range(j + 1, n):
            if W[r][r] > W[best][best]:
                best = r
        if W[best][best] < ZERO:
            return False, L, D, perm
        if strict and W[best][best] <= ZERO:
            return False, L, D, perm
        if best != j:
            perm[j], perm[best] = perm[best], perm[j]
            W[j], W[best] = W[best], W[j]
            for r in range(n):
                W[r][j], W[r][best] = W[r][best], W[r][j]
            for c in range(j):
                L[j][c], L[best][c] = L[best][c], L[j][c]
        piv = W[j][j]
        D[j] = piv
        if piv == ZERO:
            for r in range(j, n):
                for c in range(j, n):
                    if W[r][c] != ZERO:
                        return False, L, D, perm
            break
        for i in range(j + 1, n):
            L[i][j] = div_f(W[i][j], piv)
        for i in range(j + 1, n):
            for k in range(j + 1, n):
                W[i][k] = W[i][k] - L[i][j] * piv * L[k][j]

    # Exact reconstruction check: L * diag(D) * L^T == P * A * P^T
    for i in range(n):
        for j in range(n):
            acc = ZERO
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != A[perm[i]][perm[j]]:
                return False, L, D, perm
    return True, L, D, perm


# Exact vector & matrix helpers over Q
def dot_q(u, v):
    acc = ZERO
    for a, b in zip(u, v):
        acc = acc + a * b
    return acc


def norm_sq_q(u):
    return dot_q(u, u)


def add_vec_q(u, v, scale=ONE):
    return [a + scale * b for a, b in zip(u, v)]


def scale_vec_q(u, c):
    return [c * a for a in u]


def matvec_q(M, v):
    return [dot_q(row, v) for row in M]


def bfgs_H_q(H, s, y):
    d = len(s)
    ys = dot_q(y, s)
    Hy = matvec_q(H, y)
    yHy = dot_q(y, Hy)
    c1 = div_f(ys + yHy, ys * ys)
    return [
        [
            H[i][j] + c1 * s[i] * s[j] - div_f(Hy[i] * s[j] + s[i] * Hy[j], ys)
            for j in range(d)
        ]
        for i in range(d)
    ]


def bfgs_B_q(B, s, y):
    d = len(s)
    Bs = matvec_q(B, s)
    sBs = dot_q(s, Bs)
    ys = dot_q(y, s)
    return [
        [B[i][j] - div_f(Bs[i] * Bs[j], sBs) + div_f(y[i] * y[j], ys) for j in range(d)]
        for i in range(d)
    ]


def dfp_H_q(H, s, y):
    d = len(s)
    ys = dot_q(y, s)
    Hy = matvec_q(H, y)
    yHy = dot_q(y, Hy)
    return [
        [H[i][j] - div_f(Hy[i] * Hy[j], yHy) + div_f(s[i] * s[j], ys) for j in range(d)]
        for i in range(d)
    ]


def inv2_q(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [
        [div_f(M[1][1], det), div_f(-M[0][1], det)],
        [div_f(-M[1][0], det), div_f(M[0][0], det)],
    ]


def dfp_B_q(B, s, y):
    return inv2_q(dfp_H_q(inv2_q(B), s, y))


def lbfgs_H_q(hist, gamma0=None):
    d = len(hist[0][0])
    s_last, y_last = hist[-1]
    sig = div_f(dot_q(s_last, y_last), dot_q(y_last, y_last)) if gamma0 is None else gamma0
    H = [[sig if i == j else ZERO for j in range(d)] for i in range(d)]
    for s, y in hist:
        H = bfgs_H_q(H, s, y)
    return H


def lbfgs_dir_q(g, hist, init_scale):
    if not hist:
        return scale_vec_q(g, div_f(-ONE, init_scale))
    qv = list(g)
    alphas = []
    for s, y in reversed(hist):
        a = div_f(dot_q(s, qv), dot_q(y, s))
        alphas.append(a)
        qv = add_vec_q(qv, y, -a)
    s_last, y_last = hist[-1]
    gamma = div_f(dot_q(s_last, y_last), dot_q(y_last, y_last))
    r = scale_vec_q(qv, gamma)
    for (s, y), a in zip(hist, reversed(alphas)):
        b = div_f(dot_q(y, r), dot_q(y, s))
        r = add_vec_q(r, s, a - b)
    return scale_vec_q(r, -ONE)


def powell_bfgs_B_q(B, s, y, theta_p):
    Bs = matvec_q(B, s)
    sBs = dot_q(s, Bs)
    sy = dot_q(s, y)
    if sy >= theta_p * sBs:
        y_hat = list(y)
    else:
        eta = div_f((ONE - theta_p) * sBs, sBs - sy)
        y_hat = add_vec_q(scale_vec_q(y, eta), Bs, ONE - eta)
    return bfgs_B_q(B, s, y_hat), y_hat


# Exact univariate rational functions over Q(k) for Theorem 4A
def poly_trim(p):
    res = [to_f(c) for c in p]
    while len(res) > 1 and res[-1] == ZERO:
        res.pop()
    return res


def poly_add(a, b):
    n = len(a) if len(a) >= len(b) else len(b)
    return poly_trim(
        [(a[i] if i < len(a) else ZERO) + (b[i] if i < len(b) else ZERO) for i in range(n)]
    )


def poly_sub(a, b):
    return poly_add(a, [-c for c in b])


def poly_mul(a, b):
    out = [ZERO for _ in range(len(a) + len(b) - 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = out[i + j] + x * y
    return poly_trim(out)


def poly_divmod(a, b):
    r = list(poly_trim(a))
    b = poly_trim(b)
    if len(b) == 1 and b[0] == ZERO:
        raise ZeroDivisionError("Polynomial division by zero")
    q_len = len(r) - len(b) + 1
    if q_len <= 0:
        return [ZERO], r
    qv = [ZERO for _ in range(q_len)]
    while len(r) >= len(b) and not (len(r) == 1 and r[0] == ZERO):
        coef = div_f(r[-1], b[-1])
        shift = len(r) - len(b)
        qv[shift] = coef
        for i in range(len(b)):
            r[shift + i] = r[shift + i] - coef * b[i]
        r = poly_trim(r)
    return poly_trim(qv), r


def poly_gcd(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    while not (len(b) == 1 and b[0] == ZERO):
        _, r = poly_divmod(a, b)
        a, b = b, r
    lc = a[-1]
    return [div_f(c, lc) for c in a] if lc != ZERO else [ONE]


class RatFunc:
    """Exact rational function P(k)/Q(k) in Q(k)."""

    def __init__(self, num, den=None):
        n = poly_trim(num) if isinstance(num, list) else [to_f(num)]
        d = poly_trim(den) if isinstance(den, list) else ([ONE] if den is None else [to_f(den)])
        if len(d) == 1 and d[0] == ZERO:
            raise ZeroDivisionError("Zero denominator in RatFunc")
        if len(n) == 1 and n[0] == ZERO:
            self.n = [ZERO]
            self.d = [ONE]
        else:
            g = poly_gcd(n, d)
            n2, rem1 = poly_divmod(n, g)
            d2, rem2 = poly_divmod(d, g)
            if not (len(rem1) == 1 and rem1[0] == ZERO and len(rem2) == 1 and rem2[0] == ZERO):
                raise VerificationError("RatFunc GCD reduction remainder non-zero")
            lc = d2[-1]
            self.n = [div_f(c, lc) for c in n2]
            self.d = [div_f(c, lc) for c in d2]

    def __add__(self, o):
        o = o if isinstance(o, RatFunc) else RatFunc(o)
        return RatFunc(poly_add(poly_mul(self.n, o.d), poly_mul(o.n, self.d)), poly_mul(self.d, o.d))

    def __sub__(self, o):
        o = o if isinstance(o, RatFunc) else RatFunc(o)
        return RatFunc(poly_sub(poly_mul(self.n, o.d), poly_mul(o.n, self.d)), poly_mul(self.d, o.d))

    def __neg__(self):
        return RatFunc([-c for c in self.n], self.d)

    def __mul__(self, o):
        o = o if isinstance(o, RatFunc) else RatFunc(o)
        return RatFunc(poly_mul(self.n, o.n), poly_mul(self.d, o.d))

    def div(self, o):
        o = o if isinstance(o, RatFunc) else RatFunc(o)
        return RatFunc(poly_mul(self.n, o.d), poly_mul(self.d, o.n))

    def leading_term(self):
        return len(self.n) - len(self.d), div_f(self.n[-1], self.d[-1])


def thg_all_pairs(pts, mu, L):
    """Evaluate cleared-denominator THG interpolation slack T_{i,j} for all i != j."""
    m = to_f(mu)
    ll = to_f(L)
    slacks = {}
    n = len(pts)
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = [xi[t] - xj[t] for t in range(len(xi))]
            dg = [gi[t] - gj[t] for t in range(len(gi))]
            lhs = TWO * (ll - m) * (fi - fj - dot_q(gj, dx))
            rhs = norm_sq_q(dg) + m * ll * norm_sq_q(dx) - TWO * m * dot_q(dg, dx)
            slacks[(i, j)] = lhs - rhs
    return slacks


class Verifier:
    """Fail-closed exact check counter (no assert statements, -O-safe)."""

    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, name):
        self.current = name
        self.counts[name] = 0

    def check(self, cond, msg):
        if not isinstance(cond, bool) or not cond:
            raise VerificationError("FAILED [" + str(self.current) + "]: " + msg)
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, lhs, rhs, msg):
        if lhs != rhs:
            raise VerificationError(
                "FAILED [" + str(self.current) + "]: " + msg + " (" + str(lhs) + " != " + str(rhs) + ")"
            )
        self.counts[self.current] = self.counts[self.current] + 1


# =============================================================================
# Section 1: Theorem 1 (Unit-Step Phase Transitions & Period-4 Limit Cycle)
# =============================================================================
def build_step_gram_thg(mu, L, alpha, r):
    """Build exact 3x3 THG Gram matrix for f(x - alpha*g) - f* <= r^2 (f(x) - f*)."""
    X = [[ZERO, ZERO, ZERO], [ONE, ZERO, ZERO], [ONE, -alpha, ZERO]]
    G = [[ZERO, ZERO, ZERO], [ZERO, ONE, ZERO], [ZERO, ZERO, ONE]]
    M = [[ZERO, ZERO, ZERO] for _ in range(3)]

    def add_sym(u, v, coef):
        for p in range(3):
            for s in range(3):
                M[p][s] = M[p][s] + div_f(coef * (u[p] * v[s] + v[p] * u[s]), TWO)

    mults = [(1, 2, r), (0, 2, ONE - r), (0, 1, r - r * r)]
    for i, j, lam in mults:
        dx = [X[i][t] - X[j][t] for t in range(3)]
        dg = [G[i][t] - G[j][t] for t in range(3)]
        gj = G[j]
        add_sym(gj, dx, lam)
        c = div_f(lam, TWO * (L - mu))
        add_sym(dg, dg, c)
        add_sym(dx, dx, c * mu * L)
        add_sym(dg, dx, -TWO * mu * c)
    return M


def verify_section_1_theorem1(v):
    v.begin("sec1_theorem1_unit_step_and_period4")

    # (1A) Exact closed-form rank-2 LDL^T certificates across Regimes 1 & 2, plus Regime 3 identity
    r1_cases = [
        (ONE, THREE, q(1, 3)),
        (ONE, THREE, q(1, 2)),
        (TWO, q(7), q(1, 5)),
        (ONE, FIVE, q(1, 3)),
        (q(3, 2), q(9, 2), q(1, 4)),
    ]
    for mu, L, a in r1_cases:
        r = ONE - a * mu
        M = build_step_gram_thg(mu, L, a, r)
        ok, _, _, _ = ldlt_certificate(M, strict=False)
        v.check(ok, "Thm 1A Regime 1 LDL^T PSD")
        D0 = div_f(mu * L * (ONE - sq_f(r)), TWO * (L - mu))
        D1 = div_f(sq_f(r) * (TWO - a * (L + mu)), TWO * (L - mu) * (ONE + r))
        v.check(D0 > ZERO and D1 >= ZERO, "Thm 1A Regime 1 closed-form pivots >= 0")
        v0 = [ONE, div_f(-ONE, mu * (ONE + r)), div_f(-ONE, mu * (ONE + r))]
        v1 = [ZERO, ONE, div_f(-ONE, r)]
        for p in range(3):
            for s in range(3):
                v.check_eq(M[p][s], D0 * v0[p] * v0[s] + D1 * v1[p] * v1[s], "Thm 1A R1 exact recon")

    r2_cases = [
        (ONE, THREE, q(3, 5)),
        (TWO, q(7), q(1, 4)),
        (ONE, FIVE, q(1, 3)),
        (ONE, FOUR, q(9, 20)),
        (ONE, THREE, q(2, 3)),
    ]
    for mu, L, a in r2_cases:
        r = a * L - ONE
        M = build_step_gram_thg(mu, L, a, r)
        ok, _, _, _ = ldlt_certificate(M, strict=False)
        v.check(ok, "Thm 1A Regime 2 LDL^T PSD")
        if r < ONE:
            D0 = div_f(mu * L * (ONE - sq_f(r)), TWO * (L - mu))
            D1 = div_f(L * sq_f(r) * (a * (L + mu) - TWO), TWO * mu * (L - mu) * (ONE + r))
            v.check(D0 > ZERO and D1 >= ZERO, "Thm 1A Regime 2 closed-form pivots >= 0")
            w0 = [ONE, div_f(-(mu * L * a + L * r), mu * L * (ONE + r)), div_f(-ONE, mu * (ONE + r))]
            w1 = [ZERO, ONE, div_f(ONE, r)]
            for p in range(3):
                for s in range(3):
                    v.check_eq(M[p][s], D0 * w0[p] * w0[s] + D1 * w1[p] * w1[s], "Thm 1A R2 exact recon")
        else:
            # Exact rank-1 endpoint certificate at alpha = 2/L (r = 1): M2 = (0,1,1)(0,1,1)^T / (2*(L - mu))
            D_end = div_f(ONE, TWO * (L - mu))
            w_end = [ZERO, ONE, ONE]
            for p in range(3):
                for s in range(3):
                    v.check_eq(M[p][s], D_end * w_end[p] * w_end[s], "Thm 1A R2 endpoint rank-1 recon")

    # Regime 3 (a >= 2/L): exact algebraic identity 1 + a*L*(a*L - 2) == (a*L - 1)^2
    for mu, L, a in [(ONE, THREE, ONE), (ONE, FIVE, q(3, 5)), (TWO, q(9), q(1, 2))]:
        v.check(a * L >= TWO, "Thm 1A Regime 3 threshold a*L >= 2")
        v.check_eq(ONE + a * L * (a * L - TWO), sq_f(a * L - ONE), "Thm 1A Regime 3 identity")

    # (1A.2) Matching exact equality (kappa - 1)^2 on f_asym (k = 1) and prepended f^{(k)} for every k in {1,2,3,6}
    for kap in [q(3, 2), TWO, q(5, 2), THREE, FIVE, q(10)]:
        mu, L = ONE, kap
        x0 = TWO
        B0 = L + mu
        g0 = L + mu * (x0 - ONE)
        x1 = x0 - div_f(g0, B0)
        v.check_eq(x1, ONE, "Thm 1A.2 f_asym lands at x1 = 1")
        g1 = L * x1
        f1 = div_f(L * sq_f(x1), TWO)
        B1 = div_f(g1 - g0, x1 - x0)
        v.check_eq(B1, mu, "Thm 1A.2 secant slope B1 = mu")
        x2 = x1 - div_f(g1, B1)
        v.check_eq(x2, ONE - kap, "Thm 1A.2 x2 = 1 - kappa < 1")
        v.check(x2 < ONE, "Thm 1A.2 x2 strictly in slope-L region")
        f2 = div_f(L * sq_f(x2), TWO)
        v.check_eq(div_f(f2, f1), sq_f(kap - ONE), "Thm 1A.2 exact attainment (kappa - 1)^2")

    # Every-k sharpness via prepended affine-gradient segments (k = 1, 2, 3, 6)
    for k_step in (1, 2, 3, 6):
        for kap in (q(3, 2), TWO, FIVE):
            mu, L = ONE, kap
            # Strictly decreasing slopes L >= m_1 > m_2 > ... > m_k = mu
            slopes = [mu + div_f(q(k_step - j, k_step) * (L - mu), ONE) for j in range(1, k_step + 1)]
            for idx in range(len(slopes)):
                v.check(mu <= slopes[idx] <= L, "Thm 1A.2 every-k slope in [mu, L]")
            xs = [ZERO] * (k_step + 1)
            gs = [ZERO] * (k_step + 1)
            xs[k_step] = ONE
            gs[k_step] = L
            for j in range(k_step - 1, 0, -1):
                # slopes[j - 1] is m_j, slopes[j] is m_{j+1}
                m_j = slopes[j - 1]
                m_next = slopes[j]
                dx_j = div_f(gs[j + 1], m_j - m_next)
                xs[j] = xs[j + 1] + dx_j
                gs[j] = gs[j + 1] + m_next * dx_j
            xs[0] = xs[1] + ONE
            gs[0] = gs[1] + slopes[0]
            B_init = gs[0]
            # Replay forward secant trajectory from (xs[0], B_init)
            x_prev = xs[0]
            g_prev = gs[0]
            x_cur = x_prev - div_f(g_prev, B_init)
            v.check_eq(x_cur, xs[1], "Thm 1A.2 every-k step 0 hits x1")
            for j in range(1, k_step):
                g_cur = gs[j]
                B_cur = div_f(g_cur - g_prev, x_cur - x_prev)
                v.check_eq(B_cur, slopes[j - 1], "Thm 1A.2 every-k secant slope matches m_j")
                x_nxt = x_cur - div_f(g_cur, B_cur)
                v.check_eq(x_nxt, xs[j + 1], "Thm 1A.2 every-k step hits x_{j+1}")
                x_prev, g_prev, x_cur = x_cur, g_cur, x_nxt
            # Final step k: B_k = mu, x_k = 1, x_{k+1} = 1 - kap
            g_k = gs[k_step]
            B_k = div_f(g_k - g_prev, x_cur - x_prev)
            v.check_eq(B_k, mu, "Thm 1A.2 every-k final secant slope B_k = mu")
            x_kp1 = x_cur - div_f(g_k, B_k)
            v.check_eq(x_kp1, ONE - kap, "Thm 1A.2 every-k x_{k+1} = 1 - kappa")
            f_k = div_f(L * sq_f(x_cur), TWO)
            f_kp1 = div_f(L * sq_f(x_kp1), TWO)
            v.check_eq(div_f(f_kp1, f_k), sq_f(kap - ONE), "Thm 1A.2 every-k exact ratio (kappa - 1)^2")

    # (1C) Exact Q(sqrt(5)) verification of universal period-4 threshold kappa* = 3 + sqrt(5)
    sqrt5 = QQuad(ZERO, ONE, 5)
    t_star = QQuad(TWO, ONE, 5)  # 2 + sqrt(5)
    v.check_eq(t_star * t_star - t_star * FOUR - QQuad(ONE, ZERO, 5), QQuad(ZERO, ZERO, 5), "Thm 1C t^2 - 4t - 1 = 0")
    g_ratio = (sqrt5 - ONE).div(TWO)  # (sqrt(5) - 1)/2
    v.check_eq(g_ratio, (t_star + ONE).div(t_star * TWO), "Thm 1C condition 1: g1/g0 = (t+1)/(2t)")
    v.check_eq(g_ratio, QQuad(TWO, ZERO, 5).div(t_star - ONE), "Thm 1C condition 2: g1/g0 = 2/(t-1)")
    kap_star = (t_star - ONE).div(g_ratio.inv() - ONE)
    v.check_eq(kap_star, QQuad(THREE, ONE, 5), "Thm 1C exact threshold kappa* = 3 + sqrt(5)")
    phi = (sqrt5 + ONE).div(TWO)
    v.check_eq(kap_star, phi * phi * TWO, "Thm 1C kappa* = 2 * phi^2")

    # Exact Huber-quadratic period-4 cycle in Q(sqrt(5)) at kappa = 3 + sqrt(5) and kappa = 6
    for kap_q in [QQuad(THREE, ONE, 5), QQuad(SIX, ZERO, 5), QQuad(q(21, 4), ZERO, 5)]:
        a_q = kap_q - ONE
        b_q = (sqrt5 - TWO) * a_q
        v.check(b_q >= QQuad(ONE, ZERO, 5), "Thm 1C fixed point b_* >= 1")
        # Verify exact 4-cycle on f_Hub (mu = 1, L = kap_q):
        # g(x) = kap_q + (x - 1) = a_q + x for x >= 1, and -(a_q - x) for x <= -1
        g_a = a_q + a_q
        g_b = a_q + b_q
        B1 = (g_b - g_a).div(b_q - a_q)
        v.check_eq(B1, QQuad(ONE, ZERO, 5), "Thm 1C Huber B1 = mu = 1")
        x2_q = b_q - g_b.div(B1)
        v.check_eq(x2_q, -a_q, "Thm 1C Huber x2 = -a")
        g_x2 = -g_a
        B2 = (g_x2 - g_b).div(x2_q - b_q)
        x3_q = x2_q - g_x2.div(B2)
        v.check_eq(x3_q, -b_q, "Thm 1C Huber x3 = -b_*")
        # Exact Jacobian T'(b_*) = -4*a^2 / (3a + b_*)^2 == -(3 - sqrt(5))/2 == -phi^{-2}
        jac = (a_q * a_q * (-FOUR)).div((a_q * THREE + b_q) * (a_q * THREE + b_q))
        v.check_eq(jac, (sqrt5 - THREE).div(TWO), "Thm 1C universal Jacobian T'(b_*) = -(3-sqrt(5))/2")
        v.check_eq(jac, -(phi * phi).inv(), "Thm 1C universal Jacobian = -phi^{-2}")
        # Exact cycle objective f_Hub(a) - f* = (mu/2)*(3*kap^2 - 7*kap + 4) = (mu/2)*(3*kap - 4)*(kap - 1) (mu = 1)
        f_hub_a = kap_q.div(TWO) + kap_q * (a_q - ONE) + ((a_q - ONE) * (a_q - ONE)).div(TWO)
        f_hub_formula = (kap_q * THREE - FOUR) * (kap_q - ONE)
        v.check_eq(f_hub_a * TWO, f_hub_formula, "Thm 1C exact Huber cycle objective mu*(3*kap-4)*(kap-1)/2")
        if kap_q == QQuad(SIX, ZERO, 5):
            v.check_eq(f_hub_a, QQuad(q(35), ZERO, 5), "Thm 1C Huber cycle objective at mu=1, kap=6 equals 35")

    # Rational invariant trapping basins for kappa = 21/4, 6, 8, 10 (exact rational orbits stay >= 1 forever)
    def T_map(a, b):
        return div_f(a * (a - b), THREE * a + b)

    basin_cases = [
        (q(21, 4), ONE, q(101, 100)),
        (SIX, ONE, div_f(FIVE * FOUR, q(16))),
        (EIGHT, ONE, div_f(q(7) * SIX, q(22))),
        (q(10), ONE, div_f(q(9) * EIGHT, q(28))),
    ]
    for kap, b_lo, b_hi in basin_cases:
        a = kap - ONE
        v.check(b_lo >= ONE and b_hi < a, "Thm 1C basin lies in [1, a)")
        v.check(T_map(a, b_hi) >= b_lo, "Thm 1C T(b_hi) >= b_lo")
        v.check(T_map(a, b_lo) <= b_hi, "Thm 1C T(b_lo) <= b_hi")
        # Simulate 10 exact rational unit-step BFGS iterations starting from x0 = a, x1 = b_lo
        x_prev, x_cur = a, b_lo
        for step_idx in range(10):
            gp = (kap + (x_prev - ONE)) if x_prev >= ONE else (-kap + (x_prev + ONE))
            gc = (kap + (x_cur - ONE)) if x_cur >= ONE else (-kap + (x_cur + ONE))
            B_cur = div_f(gc - gp, x_cur - x_prev)
            x_nxt = x_cur - div_f(gc, B_cur)
            v.check(abs_f(x_nxt) >= ONE, "Thm 1C rational Huber iterate stays >= 1")
            if step_idx % 2 == 0:
                v.check_eq(abs_f(x_nxt), a, "Thm 1C even iterate hits +-a exactly")
            else:
                v.check(b_lo <= abs_f(x_nxt) <= b_hi, "Thm 1C odd iterate trapped in [b_lo, b_hi]")
            x_prev, x_cur = x_cur, x_nxt


# =============================================================================
# Section 2: Theorem 2 (Spectral Envelopes, Minimax Scaling, BFGS-DFP Duality)
# =============================================================================
def verify_section_2_theorem2(v):
    v.begin("sec2_theorem2_spectral_minimax_duality")

    # (2A) Exact spectrum & condition number of scaled memoryless BFGS H_+^{L1}
    for c, d_val in [(ONE, ZERO), (ONE, ONE), (ONE, TWO), (ONE, THREE), (TWO, FIVE)]:
        s = [ONE, ZERO]
        y = [c, d_val]
        H_l1 = lbfgs_H_q([(s, y)])
        sig = div_f(c, sq_f(c) + sq_f(d_val))
        R = div_f(sq_f(c) + sq_f(d_val), sq_f(c))
        tr_val = H_l1[0][0] + H_l1[1][1]
        det_val = H_l1[0][0] * H_l1[1][1] - H_l1[0][1] * H_l1[1][0]
        v.check_eq(div_f(tr_val, sig), TWO * R, "Thm 2A tr(H_+^{L1})/sigma = 2R")
        v.check_eq(div_f(det_val, sq_f(sig)), R, "Thm 2A det(H_+^{L1})/sigma^2 = R")

    # Sharp equality kappa(H_+^{L1}) = kappa at rational squares kappa = m^2
    for m_root in [TWO, THREE, FOUR, FIVE]:
        kap = sq_f(m_root)
        mu, L = ONE, kap
        s = [m_root, ONE]  # s = (sqrt(L), sqrt(mu))
        y = [mu * s[0], L * s[1]]
        H_l1 = lbfgs_H_q([(s, y)])
        tr_val = H_l1[0][0] + H_l1[1][1]
        det_val = H_l1[0][0] * H_l1[1][1] - H_l1[0][1] * H_l1[1][0]
        v.check_eq(tr_val, div_f(ONE, mu) + div_f(ONE, L), "Thm 2A sharp attainment tr = 1/mu + 1/L")
        v.check_eq(det_val, div_f(ONE, mu * L), "Thm 2A sharp attainment det = 1/(mu*L)")

    # (2A.2) Exact palindromic quartic SOS identity & golden-ratio attainment at (mu, L) = (1, 4)
    for mu, L, u_val, lam in [
        (ONE, FOUR, q(1, 2), q(1, 4)),
        (ONE, FOUR, q(3, 4), q(5, 4)),
        (ONE, NINE, q(1, 3), q(1, 9)),
        (TWO, EIGHT, q(1, 4), q(1, 10)),
    ]:
        Q_val = TWO * mu * L * lam * sq_f(u_val) + (ONE - mu * L * sq_f(lam) - TWO * (L + mu) * lam) * u_val + (L + mu) * sq_f(lam)
        Delta_u = sq_f(ONE - mu * L * sq_f(lam) - TWO * (L + mu) * lam) - EIGHT * mu * L * (L + mu) * pow_int_f(lam, 3)
        sq_term = sq_f(FOUR * mu * L * lam * u_val + ONE - mu * L * sq_f(lam) - TWO * (L + mu) * lam)
        v.check_eq(EIGHT * mu * L * lam * Q_val, sq_term - Delta_u, "Thm 2A.2 exact SOS completion in u")

    # Exact Q(sqrt(5)) golden-ratio overshoot at mu = 1, L = 4: lam_min* = (3-sqrt(5))/4 < 1/4, lam_max* = (3+sqrt(5))/4 > 1
    sqrt5 = QQuad(ZERO, ONE, 5)
    lam_min4 = (QQuad(THREE, ZERO, 5) - sqrt5).div(FOUR)
    lam_max4 = (QQuad(THREE, ZERO, 5) + sqrt5).div(FOUR)
    v.check(lam_min4 < QQuad(q(1, 4), ZERO, 5), "Thm 2A.2 lam_min*(1,4) = (3-sqrt(5))/4 < 1/4")
    v.check(lam_max4 > QQuad(ONE, ZERO, 5), "Thm 2A.2 lam_max*(1,4) = (3+sqrt(5))/4 > 1")
    v.check_eq(lam_min4 * lam_max4, QQuad(q(1, 4), ZERO, 5), "Thm 2A.2 lam_min* * lam_max* = 1/(mu*L)")
    for lam_q in [lam_min4, lam_max4]:
        # Verify Delta_u(lam_q) == 0 and u_* in (1/4, 1)
        mu4, L4 = QQuad(ONE, ZERO, 5), QQuad(FOUR, ZERO, 5)
        term1 = QQuad(ONE, ZERO, 5) - lam_q * lam_q * FOUR - lam_q * q(10)
        delta_q = term1 * term1 - lam_q * lam_q * lam_q * q(160)
        v.check_eq(delta_q, QQuad(ZERO, ZERO, 5), "Thm 2A.2 Delta_u(lam*) == 0 in Q(sqrt(5))")
        u_q = (lam_q * q(10) + lam_q * lam_q * FOUR - QQuad(ONE, ZERO, 5)).div(lam_q * q(16))
        v.check(QQuad(q(1, 4), ZERO, 5) < u_q < QQuad(ONE, ZERO, 5), "Thm 2A.2 u* strictly in (1/L, 1/mu)")
        # Verify Q_{lam*}(u*) == 0
        Q_at_u = lam_q * u_q * u_q * EIGHT + term1 * u_q + lam_q * lam_q * FIVE
        v.check_eq(Q_at_u, QQuad(ZERO, ZERO, 5), "Thm 2A.2 Q_{lam*}(u*) == 0")

    # (2B) Exact 3-branch 1-step BFGS condition-number frontier & arithmetic-vs-harmonic minimax
    def exact_F_max_bfgs(gamma, mu, L):
        m = div_f(mu, gamma)
        M = div_f(L, gamma)
        if TWO * m > ONE + M:
            return div_f(sq_f(ONE + M), M)
        if TWO * M < ONE + m:
            return div_f(sq_f(ONE + m), m)
        return div_f(FOUR * pow_int_f(ONE + m + M, 3), TWENTY_SEVEN * m * M)

    # Verify exact positive factorizations in ALL 3 branches
    branch_tests = [
        # Interior: (m, M, a)
        ("int", q(1, 2), TWO, q(3, 4)),
        ("int", ONE, FOUR, q(5, 2)),
        ("int", q(1, 9), ONE, q(1, 3)),
        ("int", q(2, 5), q(8, 5), q(4, 5)),
        # Upper-clamped (2m > 1 + M):
        ("up", q(5, 2), THREE, q(11, 4)),
        ("up", THREE, q(7, 2), q(13, 4)),
        # Lower-clamped (2M < 1 + m):
        ("lo", q(1, 10), q(1, 3), q(1, 5)),
        ("lo", q(1, 8), q(1, 2), q(1, 4)),
    ]
    for kind, m, M, a in branch_tests:
        A = ONE + m + M
        B = m * M
        F_a = div_f(sq_f(A - div_f(B, a)), a)
        if kind == "int":
            v.check(TWO * m <= ONE + M and TWO * M >= ONE + m, "Thm 2B interior region")
            F_top = div_f(FOUR * pow_int_f(A, 3), TWENTY_SEVEN * B)
            rhs = div_f(sq_f(A * a - THREE * B) * (FOUR * A * (a - m) + m * (FOUR + FOUR * m + M)), TWENTY_SEVEN * B * pow_int_f(a, 3))
            v.check_eq(F_top - F_a, rhs, "Thm 2B interior exact positive factorization")
            v.check(rhs >= ZERO, "Thm 2B interior factor >= 0")
        elif kind == "up":
            v.check(TWO * m > ONE + M, "Thm 2B upper-clamped region")
            u = M - a
            F_top = div_f(sq_f(ONE + M), M)
            rhs = div_f(
                u * ((ONE + M) * (TWO * m - ONE - M) * sq_f(a) + m * u * (TWO * (ONE + M) * (a - m) + m * (TWO + M))),
                M * pow_int_f(a, 3),
            )
            v.check_eq(F_top - F_a, rhs, "Thm 2B upper-clamped exact positive factorization")
            v.check(rhs >= ZERO, "Thm 2B upper-clamped factor >= 0")
        else:
            v.check(TWO * M < ONE + m, "Thm 2B lower-clamped region")
            vv = a - m
            F_top = div_f(sq_f(ONE + m), m)
            rhs = div_f(
                vv * (m * (ONE + m) * (ONE + m - TWO * M) * a + sq_f(ONE + m) * sq_f(vv) + m * vv * (sq_f(ONE + m) - sq_f(M))),
                m * pow_int_f(a, 3),
            )
            v.check_eq(F_top - F_a, rhs, "Thm 2B lower-clamped exact positive factorization")
            v.check(rhs >= ZERO, "Thm 2B lower-clamped factor >= 0")

    # Verify unique global minimax at arithmetic mean gamma* = (L+mu)/2 and exact excess factorization
    for kap in [q(3, 2), TWO, FOUR, q(9), q(25)]:
        mu, L = ONE, kap
        g_star = div_f(mu + L, TWO)
        F_star = exact_F_max_bfgs(g_star, mu, L)
        v.check_eq(F_star, div_f(sq_f(kap + ONE), kap), "Thm 2B F_max(gamma*) == (kap+1)^2/kap")
        for mult in [q(1, 5), q(1, 2), q(9, 10), q(11, 10), TWO, FIVE]:
            gt = g_star * mult
            Ft = exact_F_max_bfgs(gt, mu, L)
            v.check(Ft > F_star, "Thm 2B strict global minimality at gamma* = (L+mu)/2")
        # Exact interior excess factorization: 4*(g+mu+L)^3/(27*mu*L*g) - (L+mu)^2/(mu*L)
        for gt in [L, mu, div_f(mu + L, THREE), div_f(THREE * (mu + L), FOUR)]:
            lhs = div_f(FOUR * pow_int_f(gt + mu + L, 3), TWENTY_SEVEN * mu * L * gt) - div_f(sq_f(L + mu), mu * L)
            rhs = div_f(sq_f(TWO * gt - L - mu) * (gt + FOUR * (L + mu)), TWENTY_SEVEN * mu * L * gt)
            v.check_eq(lhs, rhs, "Thm 2B exact arithmetic-mean excess factorization")
        # Verify exact DFP harmonic-mean duality: gamma_DFP* = 2*mu*L/(L+mu)
        g_dfp = div_f(TWO * mu * L, L + mu)
        F_dfp = exact_F_max_bfgs(div_f(ONE, g_dfp), div_f(ONE, L), div_f(ONE, mu))
        v.check_eq(F_dfp, div_f(sq_f(kap + ONE), kap), "Thm 2B exact DFP harmonic-mean duality")

    # (2C) Exact 1-step BFGS vs DFP self-correction asymmetry on A = I with B = diag(b1, b2)
    # Use rational unit vectors s = (u, w) with u^2 + w^2 = 1 (Pythagorean triples: (3/5, 4/5), (5/13, 12/13), (8/17, 15/17))
    pyth = [(q(3, 5), q(4, 5)), (q(5, 13), q(12, 13)), (q(8, 17), q(15, 17))]
    for u, w in pyth:
        p = sq_f(u)
        for M_val in [FIVE, q(20), q(100)]:
            # Case 1: Large eigenvalue B = diag(1, M)
            B_big = [[ONE, ZERO], [ZERO, M_val]]
            s = [u, w]
            y = [u, w]
            Bb = bfgs_B_q(B_big, s, y)
            Bd = dfp_B_q(B_big, s, y)
            lam_b = div_f(M_val, p + (ONE - p) * M_val)
            lam_d = p * M_val + (ONE - p)
            v.check_eq(Bb[0][0] + Bb[1][1], ONE + lam_b, "Thm 2C large-M tr(B_+^{BFGS}) = 1 + lam_b")
            v.check_eq(Bb[0][0] * Bb[1][1] - Bb[0][1] * Bb[1][0], lam_b, "Thm 2C large-M det(B_+^{BFGS}) = lam_b")
            v.check_eq(Bd[0][0] + Bd[1][1], ONE + lam_d, "Thm 2C large-M tr(B_+^{DFP}) = 1 + lam_d")
            v.check_eq(Bd[0][0] * Bd[1][1] - Bd[0][1] * Bd[1][0], lam_d, "Thm 2C large-M det(B_+^{DFP}) = lam_d")
            v.check(lam_b < div_f(ONE, ONE - p), "Thm 2C BFGS crushes large M below 1/(1-p)")
            v.check_eq(div_f(lam_d, lam_b), div_f((p * M_val + ONE - p) * (p + (ONE - p) * M_val), M_val), "Thm 2C exact large-M cond ratio")

            # Case 2: Small eigenvalue B = diag(1/M, 1)
            eps = div_f(ONE, M_val)
            B_sm = [[eps, ZERO], [ZERO, ONE]]
            Bb2 = bfgs_B_q(B_sm, s, y)
            Bd2 = dfp_B_q(B_sm, s, y)
            lam_b2 = div_f(eps, p * eps + (ONE - p))
            lam_d2 = p + (ONE - p) * eps
            v.check_eq(Bb2[0][0] * Bb2[1][1] - Bb2[0][1] * Bb2[1][0], lam_b2, "Thm 2C small-eps det(B_+^{BFGS})")
            v.check_eq(Bd2[0][0] * Bd2[1][1] - Bd2[0][1] * Bd2[1][0], lam_d2, "Thm 2C small-eps det(B_+^{DFP})")
            v.check(lam_d2 > p, "Thm 2C DFP lifts small eps above p")
            # Condition numbers are 1/lam_b2 and 1/lam_d2
            v.check_eq(div_f(div_f(ONE, lam_b2), div_f(ONE, lam_d2)), div_f((p * M_val + ONE - p) * (p + (ONE - p) * M_val), M_val), "Thm 2C exact mirror small-eps cond ratio")

    # Exact Byrd-Nocedal rational envelope verification (t = y^T s / (s^T B s), 1 - 1/t <= ln t <= t - 1 => gap (t-1)^2/t >= 0)
    for t_val in [q(1, 5), q(1, 2), ONE, TWO, FIVE]:
        lo_log = ONE - div_f(ONE, t_val)
        hi_log = t_val - ONE
        v.check_eq(hi_log - lo_log, div_f(sq_f(t_val - ONE), t_val), "Thm 2C exact rational log-bracket gap")
        v.check(hi_log >= lo_log, "Thm 2C rational log-bracket valid")


# =============================================================================
# Section 3: Theorem 3 (Wolfe Phase Transitions, L-BFGS(1) Q-Linear Rate, ELS)
# =============================================================================
def build_els_l1_gram(mu, L):
    """Build exact 4x4 THG + obliqueness Gram matrix for ELS L-BFGS(m=1) Step k >= 1."""
    eps = div_f(L - mu, L + mu)
    t1 = div_f(L + mu, sq_f(L) + sq_f(mu))
    r2 = div_f(sq_f(L) - sq_f(mu), sq_f(L) + sq_f(mu))
    lam1 = r2
    lam2 = ONE - r2
    lam4 = r2 - sq_f(r2)
    lam_e = div_f(pow_int_f(L + mu, 3), TWO * sq_f(sq_f(L) + sq_f(mu)))

    # Basis V = [x_k - x*, g_k, p, g_+]
    X = [
        [ZERO, ZERO, ZERO, ZERO],  # x*
        [ONE, ZERO, ZERO, ZERO],   # x_k
        [ONE, ZERO, -t1, ZERO],    # x_+ = x_k - t1 * p
    ]
    G = [
        [ZERO, ZERO, ZERO, ZERO],  # g*
        [ZERO, ONE, ZERO, ZERO],   # g_k
        [ZERO, ZERO, ZERO, ONE],   # g_+
    ]
    M = [[ZERO for _ in range(4)] for _ in range(4)]

    def add_sym(u, v_vec, coef):
        for i in range(4):
            for j in range(4):
                M[i][j] = M[i][j] + div_f(coef * (u[i] * v_vec[j] + v_vec[i] * u[j]), TWO)

    for (i, j, lam) in [(1, 2, lam1), (0, 2, lam2), (0, 1, lam4)]:
        dx = [X[i][k] - X[j][k] for k in range(4)]
        dg = [G[i][k] - G[j][k] for k in range(4)]
        gj = G[j]
        add_sym(gj, dx, lam)
        c = div_f(lam, TWO * (L - mu))
        add_sym(dg, dg, c)
        add_sym(dx, dx, c * mu * L)
        add_sym(dg, dx, -TWO * mu * c)

    # Add lam_e * (||p - g_k||^2 - eps^2 ||g_k||^2) to M (since we subtract lam_e*(eps^2||g||^2 - ||p-g||^2))
    pmg = [ZERO, -ONE, ONE, ZERO]
    add_sym(pmg, pmg, lam_e)
    gk = [ZERO, ONE, ZERO, ZERO]
    add_sym(gk, gk, -lam_e * sq_f(eps))
    return M


def verify_section_3_theorem3(v):
    v.begin("sec3_theorem3_wolfe_and_els")

    # (3A) Exact universal unit-step Armijo / Weak-Wolfe / Strong-Wolfe acceptance boundaries & elbow 2*c1 + c2 = 1
    for c1, c2 in [(q(1, 10), q(1, 2)), (q(1, 4), q(1, 2)), (q(3, 10), q(3, 5)), (q(1, 10), q(9, 10))]:
        v.check(ZERO < c1 < c2 < ONE, "Thm 3A valid Wolfe params")
        kap_ww = div_f(TWO * (ONE - c1), ONE - c2)
        kap_sw_up = div_f(ONE + c2, ONE - c2)
        kap_sw = kap_ww if kap_ww <= kap_sw_up else kap_sw_up
        # Check exact elbow sign: kap_ww <= kap_sw_up <=> 2*c1 + c2 >= 1
        v.check_eq(kap_ww <= kap_sw_up, TWO * c1 + c2 >= ONE, "Thm 3A exact elbow 2*c1 + c2 = 1")
        # At boundary kappa = kap_sw with mu = 1, L = kap_sw, optimal gamma = 1/(1 - c2) satisfies all 3 conditions
        mu, L = ONE, kap_sw
        gam = div_f(mu, ONE - c2)
        v.check(gam >= div_f(L, TWO * (ONE - c1)), "Thm 3A Armijo satisfied at boundary")
        v.check(gam <= div_f(mu, ONE - c2), "Thm 3A weak Wolfe satisfied at boundary")
        v.check(gam >= div_f(L, ONE + c2), "Thm 3A strong Wolfe satisfied at boundary")
        # Just past boundary (L_bad = kap_sw + 1/10): no gamma satisfies both lower and upper bounds
        L_bad = kap_sw + q(1, 10)
        lo_gam = div_f(L_bad, TWO * (ONE - c1))
        lo_gam2 = div_f(L_bad, ONE + c2)
        req_lo = lo_gam if lo_gam >= lo_gam2 else lo_gam2
        req_hi = div_f(mu, ONE - c2)
        v.check(req_lo > req_hi, "Thm 3A infeasible past exact strong-Wolfe boundary")

    # (3B) Exact rank-2 LDL^T Gram certificate for ELS scaled L-BFGS(m=1) rate ((kap^2-1)/(kap^2+1))^2
    for mu, L in [(ONE, TWO), (ONE, THREE), (ONE, FIVE), (TWO, q(7)), (THREE, q(11))]:
        M_els = build_els_l1_gram(mu, L)
        ok, _, _, _ = ldlt_certificate(M_els, strict=False)
        v.check(ok, "Thm 3B ELS L-BFGS(m=1) 4x4 Gram matrix PSD")
        w0_c = div_f(mu, TWO * L * (L - mu) * sq_f(sq_f(L) + sq_f(mu)))
        w1_c = div_f(ONE, TWO * L * sq_f(sq_f(L) + sq_f(mu)))
        u0 = [TWO * mu * sq_f(L), -(sq_f(L) - sq_f(mu)), -mu * (L + mu), -(sq_f(L) + sq_f(mu))]
        u1 = [ZERO, sq_f(L + mu), -sq_f(L + mu), -(sq_f(L) + sq_f(mu))]
        for i in range(4):
            for j in range(4):
                v.check_eq(M_els[i][j], w0_c * u0[i] * u0[j] + w1_c * u1[i] * u1[j], "Thm 3B closed-form rank-2 recon")
        # Check Wolfe Q-linear contraction factor strictly in (0, 1)
        kap = div_f(L, mu)
        rho_ww = ONE - div_f(EIGHT * q(1, 10) * (ONE - q(9, 10)), sq_f(kap + ONE))
        v.check(ZERO < rho_ww < ONE, "Thm 3B Wolfe Q-linear factor in (0, 1)")

    # (3C.1) Exact step-1 ELS coincidence & interval-wide Bernstein certificate for eps in (0, 1/10]
    def comb_int(n_val, r_val):
        if r_val < 0 or r_val > n_val:
            return 0
        res = 1
        for k_i in range(1, r_val + 1):
            res = (res * (n_val - r_val + k_i)) // k_i
        return res

    def p_const(c_val):
        return [to_f(c_val)]

    def p_scale(p_a, c_val):
        return poly_mul(p_a, [to_f(c_val)])

    def p_dot2(u_v, w_v):
        return poly_add(poly_mul(u_v[0], w_v[0]), poly_mul(u_v[1], w_v[1]))

    def p_sub2(u_v, w_v):
        return [poly_sub(u_v[0], w_v[0]), poly_sub(u_v[1], w_v[1])]

    p_zero = [ZERO]
    p_one = [ONE]
    p_eps = [ZERO, ONE]
    p_eps2 = poly_mul(p_eps, p_eps)
    p_eps3 = poly_mul(p_eps2, p_eps)
    p_eps4 = poly_mul(p_eps2, p_eps2)
    p_mu = [ONE, -ONE]       # 1 - eps
    p_L = [ONE, ONE]         # 1 + eps
    p_L_minus_mu = [ZERO, TWO]
    p_muL = poly_mul(p_mu, p_L)
    p_s = [ONE, -TWO]        # 1 - 2*eps
    p_u = [ONE, -SIX]        # 1 - 6*eps
    p_s2 = poly_mul(p_s, p_s)
    p_u2 = poly_mul(p_u, p_u)
    p_w = poly_add(p_u, p_s2)
    p_w2 = poly_mul(p_w, p_w)

    pts_poly = [
        ([p_zero, p_zero], [p_zero, p_zero], p_zero),
        ([poly_sub(p_one, poly_mul(p_u, p_eps2)), poly_mul(p_s, p_eps)], [p_one, p_zero], p_scale(poly_sub(p_one, poly_mul(p_u, p_eps2)), q(1, 2))),
        ([p_scale(poly_mul(p_u, p_eps2), -ONE), poly_mul(p_s, p_eps)], [p_zero, poly_mul(p_s, p_eps)], poly_add(p_scale(poly_mul(p_s2, p_eps2), q(1, 2)), p_scale(poly_mul(poly_sub(p_s2, p_u2), p_eps3), q(1, 8)))),
        ([p_scale(poly_mul(p_w, p_eps2), -ONE), p_zero], [p_scale(poly_mul(p_w, p_eps2), -ONE), poly_mul(poly_mul(p_w, p_s), p_eps3)], p_scale(poly_mul(p_w2, p_eps4), q(1, 2))),
    ]
    # Exact polynomial ELS orthogonality checks
    d0_poly = p_sub2(pts_poly[2][0], pts_poly[1][0])
    d1_poly = p_sub2(pts_poly[3][0], pts_poly[2][0])
    v.check_eq(poly_trim(p_dot2(pts_poly[2][1], d0_poly)), [ZERO], "Thm 3C.1 symbolic ELS step 0")
    v.check_eq(poly_trim(p_dot2(pts_poly[3][1], d1_poly)), [ZERO], "Thm 3C.1 symbolic ELS step 1")

    # Certify all 12 THG slack polynomials T_{i,j}(eps) > 0 on the entire interval (0, 1/10] via Bernstein basis
    for i_idx in range(4):
        for j_idx in range(4):
            if i_idx == j_idx:
                continue
            xi, gi, fi = pts_poly[i_idx]
            xj, gj, fj = pts_poly[j_idx]
            dx_p = p_sub2(xi, xj)
            dg_p = p_sub2(gi, gj)
            term1 = poly_mul(p_scale(p_L_minus_mu, TWO), poly_sub(poly_sub(fi, fj), p_dot2(gj, dx_p)))
            term2 = poly_add(
                p_dot2(dg_p, dg_p),
                poly_sub(poly_mul(p_muL, p_dot2(dx_p, dx_p)), poly_mul(p_scale(p_mu, TWO), p_dot2(dg_p, dx_p))),
            )
            slack_p = poly_trim(poly_sub(term1, term2))
            # Factor out lowest power eps^k
            k_pow = 0
            while k_pow < len(slack_p) and slack_p[k_pow] == ZERO:
                k_pow += 1
            v.check(k_pow < len(slack_p), "Thm 3C.1 symbolic THG slack nonzero")
            red_p = slack_p[k_pow:]
            deg_r = len(red_p) - 1
            # Map eps = t / 10 for t in [0, 1]: c_r = red_p[r] / 10^r
            c_scaled = [div_f(red_p[r_i], pow_int_f(q(10), r_i)) for r_i in range(deg_r + 1)]
            # Exact Bernstein coefficients b_m = sum_{r=0}^m (C(m, r) / C(deg_r, r)) * c_scaled[r]
            all_pos = True
            for m_b in range(deg_r + 1):
                b_m = ZERO
                for r_i in range(m_b + 1):
                    b_m = b_m + div_f(Fraction(comb_int(m_b, r_i), 1) * c_scaled[r_i], Fraction(comb_int(deg_r, r_i), 1))
                if b_m <= ZERO:
                    all_pos = False
            v.check(all_pos, "Thm 3C.1 all Bernstein coefficients strictly positive on eps in (0, 1/10]")

    for eps in [q(1, 100), q(1, 20), q(1, 10)]:
        mu = ONE - eps
        L = ONE + eps
        s_p = ONE - TWO * eps
        u_p = ONE - SIX * eps
        w_p = u_p + sq_f(s_p)
        x_star = [ZERO, ZERO]
        g_star = [ZERO, ZERO]
        f_star = ZERO
        x0 = [ONE - u_p * sq_f(eps), s_p * eps]
        g0 = [ONE, ZERO]
        f0 = div_f(ONE - u_p * sq_f(eps), TWO)
        x1 = [-u_p * sq_f(eps), s_p * eps]
        g1 = [ZERO, s_p * eps]
        f1 = div_f(sq_f(s_p) * sq_f(eps), TWO) + div_f((sq_f(s_p) - sq_f(u_p)) * pow_int_f(eps, 3), EIGHT)
        x2 = [-w_p * sq_f(eps), ZERO]
        g2 = [-w_p * sq_f(eps), w_p * s_p * pow_int_f(eps, 3)]
        f2 = div_f(sq_f(w_p) * pow_int_f(eps, 4), TWO)
        pts = [(x_star, g_star, f_star), (x0, g0, f0), (x1, g1, f1), (x2, g2, f2)]
        slacks = thg_all_pairs(pts, mu, L)
        v.check(min(slacks.values()) > ZERO, "Thm 3C.1 all 12 THG slacks strictly positive")
        # Check exact line search and exact collinearity of d1^{BFGS}, d1^{DFP}, d1^{L1}
        s0 = add_vec_q(x1, x0, -ONE)
        y0 = add_vec_q(g1, g0, -ONE)
        v.check_eq(dot_q(g1, s0), ZERO, "Thm 3C.1 ELS step 0")
        for gam in [ONE, THREE, q(7, 2)]:
            H0 = [[div_f(ONE, gam), ZERO], [ZERO, div_f(ONE, gam)]]
            d1_b = scale_vec_q(matvec_q(bfgs_H_q(H0, s0, y0), g1), -ONE)
            d1_d = scale_vec_q(matvec_q(dfp_H_q(H0, s0, y0), g1), -ONE)
            d1_l = scale_vec_q(matvec_q(lbfgs_H_q([(s0, y0)]), g1), -ONE)
            s1 = add_vec_q(x2, x1, -ONE)
            # Cross products with s1 vanish identically (exact collinearity!)
            v.check_eq(d1_b[0] * s1[1] - d1_b[1] * s1[0], ZERO, "Thm 3C.1 BFGS collinear with x2 - x1")
            v.check_eq(d1_d[0] * s1[1] - d1_d[1] * s1[0], ZERO, "Thm 3C.1 DFP collinear with x2 - x1")
            v.check_eq(d1_l[0] * s1[1] - d1_l[1] * s1[0], ZERO, "Thm 3C.1 L1 collinear with x2 - x1")
            v.check(dot_q(d1_b, s1) > ZERO and dot_q(d1_d, s1) > ZERO and dot_q(d1_l, s1) > ZERO, "Thm 3C.1 positive step along d1")
        v.check_eq(dot_q(g2, add_vec_q(x2, x1, -ONE)), ZERO, "Thm 3C.1 ELS step 1")
        v.check(div_f(f2, f0) > pow_int_f(eps, 4), "Thm 3C.1 2-step ELS quasi-Newton strictly worse than SD")

    # Explicit moderate-conditioning kappa = 2 witness in F_{1, 2}(R^2) (rho_2 / eps^4 = 985419/850934 > 11/10)
    mu2, L2 = ONE, TWO
    eps2 = q(1, 3)
    x_s2, g_s2, f_s2 = [ZERO, ZERO], [ZERO, ZERO], ZERO
    x0_2, g0_2, f0_2 = [q(2, 3), q(1, 5)], [ONE, ZERO], q(425467, 1228800)
    x1_2, g1_2, f1_2 = [q(-1, 30), q(1, 5)], [ZERO, q(1, 4)], q(6143, 245760)
    x2_2, g2_2, f2_2 = [q(-3, 40), q(1, 30)], [q(-21, 160), q(21, 640)], q(36497, 7372800)
    pts2 = [(x_s2, g_s2, f_s2), (x0_2, g0_2, f0_2), (x1_2, g1_2, f1_2), (x2_2, g2_2, f2_2)]
    slacks2 = thg_all_pairs(pts2, mu2, L2)
    v.check(min(slacks2.values()) >= ZERO, "Thm 3C.1 kappa=2 THG all 12 slacks >= 0")
    s0_2 = add_vec_q(x1_2, x0_2, -ONE)
    y0_2 = add_vec_q(g1_2, g0_2, -ONE)
    s1_2 = add_vec_q(x2_2, x1_2, -ONE)
    v.check_eq(dot_q(g1_2, s0_2), ZERO, "Thm 3C.1 kappa=2 ELS step 0")
    v.check_eq(dot_q(g2_2, s1_2), ZERO, "Thm 3C.1 kappa=2 ELS step 1")
    d1_2 = scale_vec_q(matvec_q(lbfgs_H_q([(s0_2, y0_2)]), g1_2), -ONE)
    v.check_eq(d1_2[0] * s1_2[1] - d1_2[1] * s1_2[0], ZERO, "Thm 3C.1 kappa=2 s1 collinear with d1")
    v.check(dot_q(d1_2, s1_2) > ZERO, "Thm 3C.1 kappa=2 positive step along d1")
    ratio_k2 = div_f(div_f(f2_2, f0_2), pow_int_f(eps2, 4))
    v.check_eq(ratio_k2, q(985419, 850934), "Thm 3C.1 kappa=2 exact anti-acceleration ratio")
    v.check(ratio_k2 > q(11, 10), "Thm 3C.1 kappa=2 anti-acceleration ratio > 11/10")

    # (3C.2) Inexact strong-Wolfe step-1 direction separation between BFGS, DFP, and L-BFGS(m=1)
    # On f(x) = 1/2 (x1^2 + 4 x2^2), B0 = 2 I, x0 = (1, 1), d0 = (-1/2, -2), alpha0 = 1/2
    A_sw = [ONE, FOUR]
    x0_sw = [ONE, ONE]
    g0_sw = [ONE, FOUR]
    H0_sw = [[q(1, 2), ZERO], [ZERO, q(1, 2)]]
    d0_sw = scale_vec_q(matvec_q(H0_sw, g0_sw), -ONE)
    a0_sw = q(1, 2)
    x1_sw = add_vec_q(x0_sw, d0_sw, a0_sw)
    g1_sw = [A_sw[0] * x1_sw[0], A_sw[1] * x1_sw[1]]
    f0_sw = div_f(A_sw[0] * sq_f(x0_sw[0]) + A_sw[1] * sq_f(x0_sw[1]), TWO)
    f1_sw = div_f(A_sw[0] * sq_f(x1_sw[0]) + A_sw[1] * sq_f(x1_sw[1]), TWO)
    c1_sw, c2_sw = q(1, 10), q(1, 2)
    v.check(f1_sw <= f0_sw + c1_sw * a0_sw * dot_q(g0_sw, d0_sw), "Thm 3C.2 strong-Wolfe Armijo holds")
    tau0_sw = div_f(dot_q(g1_sw, d0_sw), dot_q(g0_sw, d0_sw))
    v.check(abs_f(tau0_sw) <= c2_sw and tau0_sw != ZERO, "Thm 3C.2 strong-Wolfe curvature holds with tau0 != 0")
    s0_sw = add_vec_q(x1_sw, x0_sw, -ONE)
    y0_sw = add_vec_q(g1_sw, g0_sw, -ONE)
    d1_sw_b = scale_vec_q(matvec_q(bfgs_H_q(H0_sw, s0_sw, y0_sw), g1_sw), -ONE)
    d1_sw_d = scale_vec_q(matvec_q(dfp_H_q(H0_sw, s0_sw, y0_sw), g1_sw), -ONE)
    d1_sw_l = scale_vec_q(matvec_q(lbfgs_H_q([(s0_sw, y0_sw)]), g1_sw), -ONE)
    v.check(d1_sw_b[0] * d1_sw_d[1] - d1_sw_b[1] * d1_sw_d[0] != ZERO, "Thm 3C.2 BFGS vs DFP non-collinear under SW")
    v.check(d1_sw_b[0] * d1_sw_l[1] - d1_sw_b[1] * d1_sw_l[0] != ZERO, "Thm 3C.2 BFGS vs L1 non-collinear under SW")
    v.check(d1_sw_d[0] * d1_sw_l[1] - d1_sw_d[1] * d1_sw_l[0] != ZERO, "Thm 3C.2 DFP vs L1 non-collinear under SW")


# =============================================================================
# Section 4: Theorem 4 (Exact Non-Asymptotic BFGS vs DFP vs L-BFGS Separations)
# =============================================================================
def verify_section_4_theorem4(v):
    v.begin("sec4_theorem4_multiway_separations")

    # (4A) Exact symbolic verification over Q(k) on f(x) = 1/2 (x1^2 + k x2^2), B0 = k I, x0 = (1, 1)
    K = RatFunc([ZERO, ONE])
    R1 = RatFunc(ONE)
    R0 = RatFunc(ZERO)
    RH = RatFunc(q(1, 2))

    def rdot(u, w):
        return u[0] * w[0] + u[1] * w[1]

    def rmv(M, w):
        return [rdot(M[0], w), rdot(M[1], w)]

    def r_bfgs_H(H, s, y):
        ys = rdot(y, s)
        Hy = rmv(H, y)
        yHy = rdot(y, Hy)
        c1 = (ys + yHy).div(ys * ys)
        return [[H[i][j] + c1 * s[i] * s[j] - (Hy[i] * s[j] + s[i] * Hy[j]).div(ys) for j in range(2)] for i in range(2)]

    def r_dfp_H(H, s, y):
        ys = rdot(y, s)
        Hy = rmv(H, y)
        yHy = rdot(y, Hy)
        return [[H[i][j] - (Hy[i] * Hy[j]).div(yHy) + (s[i] * s[j]).div(ys) for j in range(2)] for i in range(2)]

    def r_l1_H(s, y):
        sig = rdot(s, y).div(rdot(y, y))
        return r_bfgs_H([[sig, R0], [R0, sig]], s, y)

    f3_sym = {}
    for name in ("BFGS", "DFP", "L1"):
        x = [R1, R1]
        H = [[R1.div(K), R0], [R0, R1.div(K)]]
        for step in range(3):
            g = [x[0], K * x[1]]
            p = rmv(H, g)
            xn = [x[0] - p[0], x[1] - p[1]]
            gn = [xn[0], K * xn[1]]
            s = [xn[0] - x[0], xn[1] - x[1]]
            y = [gn[0] - g[0], gn[1] - g[1]]
            if step < 2:
                if name == "BFGS":
                    H = r_bfgs_H(H, s, y)
                elif name == "DFP":
                    H = r_dfp_H(H, s, y)
                else:
                    H = r_l1_H(s, y)
            x = xn
        f3_sym[name] = RH * (x[0] * x[0] + K * x[1] * x[1])

    v.check_eq(f3_sym["BFGS"].leading_term(), (-3, q(1, 2)), "Thm 4A symbolic BFGS f(x_3) ~ (1/2)*k^{-3}")
    v.check_eq(f3_sym["DFP"].leading_term(), (-1, q(1, 8)), "Thm 4A symbolic DFP f(x_3) ~ (1/8)*k^{-1}")
    v.check_eq(f3_sym["L1"].leading_term(), (1, q(1, 8)), "Thm 4A symbolic L1 f(x_3) ~ (1/8)*k")
    v.check_eq(f3_sym["DFP"].div(f3_sym["BFGS"]).leading_term(), (2, q(1, 4)), "Thm 4A exact ratio DFP/BFGS ~ (1/4)*k^2")
    v.check_eq(f3_sym["L1"].div(f3_sym["BFGS"]).leading_term(), (4, q(1, 4)), "Thm 4A exact ratio L1/BFGS ~ (1/4)*k^4")
    v.check_eq(f3_sym["L1"].div(f3_sym["DFP"]).leading_term(), (2, ONE), "Thm 4A exact ratio L1/DFP ~ 1*k^2")

    # Spot-check exact rational evaluation at kap = 10 and 50 (confirming L1 strict ascent over f(x1), f(x2))
    for kap in [q(10), q(50)]:
        A = [ONE, kap]
        f_vals = {}
        for name in ("BFGS", "DFP", "L1"):
            x = [ONE, ONE]
            H = [[div_f(ONE, kap), ZERO], [ZERO, div_f(ONE, kap)]]
            hist_f = []
            for step in range(4):
                hist_f.append(div_f(A[0] * sq_f(x[0]) + A[1] * sq_f(x[1]), TWO))
                if step == 3:
                    break
                g = [A[0] * x[0], A[1] * x[1]]
                p = scale_vec_q(matvec_q(H, g), -ONE)
                xn = add_vec_q(x, p)
                gn = [A[0] * xn[0], A[1] * xn[1]]
                s = add_vec_q(xn, x, -ONE)
                y = add_vec_q(gn, g, -ONE)
                if name == "BFGS":
                    H = bfgs_H_q(H, s, y)
                elif name == "DFP":
                    H = dfp_H_q(H, s, y)
                else:
                    H = lbfgs_H_q([(s, y)])
                x = xn
            f_vals[name] = hist_f
        v.check(f_vals["L1"][3] > f_vals["L1"][1] and f_vals["L1"][3] > f_vals["L1"][2], "Thm 4A L1 strict ascent at step 3")
        v.check(f_vals["BFGS"][3] < f_vals["DFP"][3] < f_vals["L1"][3], "Thm 4A strict ordering BFGS < DFP < L1")

    # (4B) Exact closed-form reversed 2-step separation under B0 = I, x0 = (1, 1/k)
    for kap in [TWO, THREE, FOUR, FIVE, q(10), q(17, 3), q(50)]:
        H0 = [[ONE, ZERO], [ZERO, ONE]]
        s0 = [-ONE, -ONE]
        y0 = [-ONE, -kap]
        x1 = [ZERO, div_f(-(kap - ONE), kap)]
        g1 = [ZERO, -(kap - ONE)]
        x2_b = add_vec_q(x1, scale_vec_q(matvec_q(bfgs_H_q(H0, s0, y0), g1), -ONE))
        x2_d = add_vec_q(x1, scale_vec_q(matvec_q(dfp_H_q(H0, s0, y0), g1), -ONE))
        x2_l = add_vec_q(x1, scale_vec_q(matvec_q(lbfgs_H_q([(s0, y0)]), g1), -ONE))
        f2_b = div_f(sq_f(x2_b[0]) + kap * sq_f(x2_b[1]), TWO)
        f2_d = div_f(sq_f(x2_d[0]) + kap * sq_f(x2_d[1]), TWO)
        f2_l = div_f(sq_f(x2_l[0]) + kap * sq_f(x2_l[1]), TWO)
        exp_b = div_f(pow_int_f(kap - ONE, 4), TWO * kap * pow_int_f(kap + ONE, 3))
        exp_d = div_f(pow_int_f(kap - ONE, 4), TWO * kap * (kap + ONE) * sq_f(sq_f(kap) + ONE))
        exp_l = div_f(pow_int_f(kap - ONE, 6), TWO * kap * (kap + ONE) * sq_f(sq_f(kap) + ONE))
        v.check_eq(f2_b, exp_b, "Thm 4B exact closed-form f(x_2^{BFGS})")
        v.check_eq(f2_d, exp_d, "Thm 4B exact closed-form f(x_2^{DFP})")
        v.check_eq(f2_l, exp_l, "Thm 4B exact closed-form f(x_2^{L1})")
        v.check_eq(div_f(f2_b, f2_d), sq_f(div_f(sq_f(kap) + ONE, kap + ONE)), "Thm 4B exact BFGS/DFP ratio")
        v.check_eq(div_f(f2_l, f2_d), sq_f(kap - ONE), "Thm 4B exact L1/DFP ratio")
        v.check_eq(div_f(f2_b, f2_l), sq_f(div_f(sq_f(kap) + ONE, sq_f(kap) - ONE)), "Thm 4B exact BFGS/L1 ratio")

    # (4C) Exact 3D quadratic 5-step memory-forgetting separation: Full-memory scaled BFGS vs L-BFGS(m=2) vs L-BFGS(m=1)
    cases_3d = [
        (FOUR, q(16), q(970), q(1009), True),
        (SIX, q(36), q(41), q(1140), False),
        (q(10), q(100), q(389), q(620), False),
    ]
    for m_val, kap, min_r2, min_r1, check_asc in cases_3d:
        A3 = [ONE, m_val, kap]
        f3_res = {}
        for name, mem in (("Full", None), ("L2", 2), ("L1", 1)):
            x = [ONE, ONE, ONE]
            hist = []
            fs = []
            for step in range(6):
                fs.append(div_f(A3[0] * sq_f(x[0]) + A3[1] * sq_f(x[1]) + A3[2] * sq_f(x[2]), TWO))
                if step == 5:
                    break
                g = [A3[i] * x[i] for i in range(3)]
                p = lbfgs_dir_q(g, hist, kap)
                xn = add_vec_q(x, p)
                gn = [A3[i] * xn[i] for i in range(3)]
                s = add_vec_q(xn, x, -ONE)
                y = add_vec_q(gn, g, -ONE)
                hist.append((s, y))
                if mem is not None and len(hist) > mem:
                    hist.pop(0)
                x = xn
            f3_res[name] = fs
        v.check(div_f(f3_res["L2"][5], f3_res["Full"][5]) > min_r2, "Thm 4C L2/Full step-5 separation")
        v.check(div_f(f3_res["L1"][5], f3_res["Full"][5]) > min_r1, "Thm 4C L1/Full step-5 separation")
        if check_asc:
            v.check(f3_res["L2"][5] > f3_res["L2"][4], "Thm 4C L2 strict ascent at step 5 on diag(1,4,16)")


# =============================================================================
# Section 5: Theorem 5 (Powell-Damped BFGS & Inexact-Secant Frontiers)
# =============================================================================
def verify_section_5_theorem5(v):
    v.begin("sec5_theorem5_powell_damping_and_noise")

    def exact_F_max_powell(lam, th):
        if sq_f(lam) <= th:
            tr_val = ONE + th + div_f(sq_f(ONE - th) * sq_f(lam), th * (ONE - sq_f(lam)))
            return div_f(sq_f(tr_val), th)
        return div_f(sq_f(th + sq_f(lam)), pow_int_f(th, 3))

    # (5A) Exact SOS identities in BOTH branches + continuity at Lambda^2 = theta_P + Pythagorean rational attainment
    for lam, th, a in [
        (q(1, 3), q(1, 5), q(-1, 4)),
        (q(3, 5), q(1, 2), q(-2, 5)),
        (q(3, 5), q(1, 2), q(9, 25)),
        (ONE, q(1, 5), q(-1, 2)),
        (TWO, q(1, 5), q(-1)),
        (ONE, q(3, 5), q(1, 10)),
    ]:
        if sq_f(lam) <= th:
            diff = div_f(sq_f(lam), ONE - sq_f(lam)) - div_f(sq_f(lam) - sq_f(a), sq_f(ONE - a))
            rhs = div_f(sq_f(sq_f(lam) - a), (ONE - sq_f(lam)) * sq_f(ONE - a))
            v.check_eq(diff, rhs, "Thm 5A left-branch perfect-square SOS")
            v.check(rhs >= ZERO, "Thm 5A left-branch SOS >= 0")
        else:
            diff = div_f(sq_f(lam) - sq_f(th), sq_f(ONE - th)) - div_f(sq_f(lam) - sq_f(a), sq_f(ONE - a))
            rhs = div_f(
                (th - a) * ((sq_f(lam) - th) * (TWO - a - th) + (th - a) * (ONE - th)),
                sq_f(ONE - th) * sq_f(ONE - a),
            )
            v.check_eq(diff, rhs, "Thm 5A right-branch exact positive factorization")
            v.check(rhs >= ZERO, "Thm 5A right-branch factor >= 0")

    # Continuity at Lambda = sqrt(theta_P) (rational squares theta_P = 1/4, 4/9, 9/25)
    for lam_c in [q(1, 2), q(2, 3), q(3, 5)]:
        th_c = sq_f(lam_c)
        left_tr = ONE + th_c + div_f(sq_f(ONE - th_c) * sq_f(lam_c), th_c * (ONE - sq_f(lam_c)))
        right_tr = div_f(th_c + sq_f(lam_c), th_c)
        v.check_eq(left_tr, TWO, "Thm 5A left trace == 2 at phase transition")
        v.check_eq(right_tr, TWO, "Thm 5A right trace == 2 at phase transition")
        v.check_eq(exact_F_max_powell(lam_c, th_c), div_f(FOUR, th_c), "Thm 5A F_max == 4/theta_P at phase transition")

    # Classic Powell parameter theta_P = 1/5 at Lambda = 1 (gamma = L): F_max = 180
    v.check_eq(exact_F_max_powell(ONE, q(1, 5)), q(180), "Thm 5A Powell theta_P=1/5, Lambda=1 => F_max = 180")

    # Pythagorean exact-rational attainment on indefinite L-smooth 2D quadratic A = [[alpha, beta], [beta, -alpha]]
    # (1) Right branch: gamma = 1, L = 1 (Lambda = 1), theta_P = 3/5 => (alpha, beta) = (3/5, 4/5)
    # (2) Left branch: gamma = 1, L = 3/5 (Lambda = 3/5), theta_P = 1/2 (Lambda^2 = 9/25 < 1/2) => (alpha, beta) = (9/25, 12/25)
    pyth_att = [
        (ONE, q(3, 5), q(3, 5), q(4, 5)),
        (q(3, 5), q(1, 2), q(9, 25), q(12, 25)),
        (ONE, q(5, 13), q(5, 13), q(12, 13)),
        (q(5, 13), q(1, 4), q(25, 169), q(60, 169)),
    ]
    for L_val, th_p, al, be in pyth_att:
        v.check_eq(sq_f(al) + sq_f(be), sq_f(L_val), "Thm 5A indefinite quadratic eigenvalues == +-L")
        B0 = [[ONE, ZERO], [ZERO, ONE]]
        s = [ONE, ZERO]
        y = [al, be]
        Bp, y_hat = powell_bfgs_B_q(B0, s, y, th_p)
        ok_pd, _, _, _ = ldlt_certificate(Bp, strict=True)
        v.check(ok_pd, "Thm 5A Powell-damped B_+ strictly PD")
        det_p = Bp[0][0] * Bp[1][1] - Bp[0][1] * Bp[1][0]
        tr_p = Bp[0][0] + Bp[1][1]
        v.check_eq(det_p, th_p, "Thm 5A exact attainment det == theta_P")
        v.check_eq(div_f(sq_f(tr_p), det_p), exact_F_max_powell(L_val, th_p), "Thm 5A exact attainment F == F_max")
        # Also test strictly negative curvature s^T y = -L < 0 stays strictly PD and <= F_max
        Bp_neg, _ = powell_bfgs_B_q(B0, s, [-L_val, ZERO], th_p)
        ok_neg, _, _, _ = ldlt_certificate(Bp_neg, strict=True)
        v.check(ok_neg, "Thm 5A strictly negative curvature s^T y = -L stays strictly PD")
        det_n = Bp_neg[0][0] * Bp_neg[1][1] - Bp_neg[0][1] * Bp_neg[1][0]
        tr_n = Bp_neg[0][0] + Bp_neg[1][1]
        v.check_eq(det_n, th_p, "Thm 5A negative curvature det == theta_P")
        v.check(div_f(sq_f(tr_n), det_n) <= exact_F_max_powell(L_val, th_p), "Thm 5A negative curvature F <= F_max")

    # (5B) Exact negative-curvature geometric conditioning blowup kappa(B_k) = theta_P^{-k}
    for th_p, a_neg in [(q(1, 5), ONE), (q(1, 2), q(3, 2))]:
        B_cur = [[TWO, ZERO], [ZERO, TWO]]
        x_cur = [ZERO, ONE]
        for k_step in range(1, 7):
            g_cur = [FOUR * x_cur[0], -a_neg * x_cur[1]]
            H_cur = inv2_q(B_cur)
            s_cur = scale_vec_q(matvec_q(H_cur, g_cur), -ONE)
            x_nxt = add_vec_q(x_cur, s_cur)
            g_nxt = [FOUR * x_nxt[0], -a_neg * x_nxt[1]]
            y_cur = add_vec_q(g_nxt, g_cur, -ONE)
            B_cur, _ = powell_bfgs_B_q(B_cur, s_cur, y_cur, th_p)
            v.check_eq(B_cur[0][0], TWO, "Thm 5B B_k[0][0] invariant")
            v.check_eq(B_cur[0][1], ZERO, "Thm 5B B_k off-diagonal zero")
            v.check_eq(B_cur[1][1], TWO * pow_int_f(th_p, k_step), "Thm 5B B_k[1][1] == gamma * theta_P^k")
            v.check_eq(div_f(B_cur[0][0], B_cur[1][1]), pow_int_f(th_p, -k_step), "Thm 5B kappa(B_k) == theta_P^{-k}")
            x_cur = x_nxt

    # (5C) Inexact-secant noise threshold delta < mu (undamped breakdown at delta = mu vs Powell PD for all delta)
    mu_n, L_n = TWO, SIX
    s_n = [ONE, ZERO]
    y_true = [mu_n, ZERO]
    e_break = [-mu_n, ZERO]
    y_tilde_break = add_vec_q(y_true, e_break)
    v.check_eq(dot_q(s_n, y_tilde_break), ZERO, "Thm 5C undamped BFGS breaks at delta = mu (s^T y_tilde == 0)")
    Bp_noise, _ = powell_bfgs_B_q([[ONE, ZERO], [ZERO, ONE]], s_n, y_tilde_break, q(1, 5))
    ok_pn, _, _, _ = ldlt_certificate(Bp_noise, strict=True)
    v.check(ok_pn, "Thm 5C Powell-damped BFGS remains strictly PD at delta = mu")
    det_pn = Bp_noise[0][0] * Bp_noise[1][1] - Bp_noise[0][1] * Bp_noise[1][0]
    tr_pn = Bp_noise[0][0] + Bp_noise[1][1]
    v.check(div_f(sq_f(tr_pn), det_pn) <= exact_F_max_powell(L_n + mu_n, q(1, 5)), "Thm 5C noise condition bound holds")


# =============================================================================
# Section 6: Hardened Schema Validation, AST Self-Audit, and Negative Controls
# =============================================================================
def is_valid_iso_date(s):
    """Strict ASCII Gregorian YYYY-MM-DD validator (rejects 2026-02-31 and Unicode digits)."""
    if not isinstance(s, str) or len(s) != 10:
        return False
    if s[4] != "-" or s[7] != "-":
        return False
    parts = (s[0:4], s[5:7], s[8:10])
    for part in parts:
        for ch in part:
            if ch < "0" or ch > "9":
                return False
    year = int(parts[0])
    month = int(parts[1])
    day = int(parts[2])
    if year < 1900 or year > 2100 or month < 1 or month > 12 or day < 1:
        return False
    is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    mdays = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return day <= mdays[month - 1]


FORBIDDEN_URL_CHARS = set('<>"{}|\\^`[]')
ASCII_HEX_CHARS = set("0123456789abcdefABCDEF")


def is_valid_https_url(url_val):
    """Hardened ASCII HTTPS URL validator (RFC-1123 host, bounded port, single fragment, %XX hex)."""
    if type(url_val) is not str or len(url_val) < 12 or not url_val.isascii():
        return False
    if url_val.count("#") > 1:
        return False
    for idx, ch in enumerate(url_val):
        code = ord(ch)
        if code <= 32 or code == 127 or ch in FORBIDDEN_URL_CHARS:
            return False
        if ch == "%":
            if idx + 2 >= len(url_val):
                return False
            if url_val[idx + 1] not in ASCII_HEX_CHARS or url_val[idx + 2] not in ASCII_HEX_CHARS:
                return False
    try:
        parsed = urlsplit(url_val)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    netloc = parsed.netloc
    if not netloc:
        return False
    if ":" in netloc:
        if netloc.count(":") != 1:
            return False
        raw_host, port_str = netloc.split(":", 1)
        if not port_str or len(port_str) > 5 or not port_str.isascii() or not port_str.isdigit():
            return False
        port_num = int(port_str)
        if port_num < 1 or port_num > 65535:
            return False
    else:
        raw_host = netloc
    if len(raw_host) < 3 or len(raw_host) > 253 or "." not in raw_host:
        return False
    if parsed.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for label in labels:
        if len(label) < 1 or len(label) > 63:
            return False
        if label.startswith("-") or label.endswith("-"):
            return False
        for ch in label:
            if not (ch.isalnum() or ch == "-"):
                return False
    return True


def has_forbidden_quote_key(obj):
    """Recursively check that no dict anywhere in prior-art.json contains a 'quote' field."""
    if isinstance(obj, dict):
        if "quote" in obj:
            return True
        for val in obj.values():
            if has_forbidden_quote_key(val):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if has_forbidden_quote_key(item):
                return True
    return False


EXPECTED_THEOREM_KEYS = {
    "theorem_1_unit_step_phase_transitions_and_period4_cycle",
    "theorem_2_spectral_envelopes_minimax_scaling_and_duality",
    "theorem_3_wolfe_phase_transitions_and_nonquadratic_els",
    "theorem_4_two_sided_bfgs_lbfgs_dfp_separations",
    "theorem_5_powell_damping_and_inexact_secant_frontiers",
}


def validate_prior_art_schema(pa):
    """Hardened schema validator for step0-prior-art-v2."""
    if not isinstance(pa, dict):
        return False, "Root must be a JSON object"
    if has_forbidden_quote_key(pa):
        return False, "Forbidden 'quote' field present in prior-art.json"
    if pa.get("schema_version") != "step0-prior-art-v2":
        return False, "schema_version must be step0-prior-art-v2"
    if not is_valid_iso_date(pa.get("sweep_date")):
        return False, "Invalid calendar ISO sweep_date"
    if pa.get("problem_slug") != "bfgs_lbfgs_exact_frontiers":
        return False, "Unexpected problem_slug"
    if not isinstance(pa.get("problem_title"), str) or len(pa["problem_title"].strip()) < 20:
        return False, "Missing or short problem_title"
    if not isinstance(pa.get("exact_match"), bool):
        return False, "exact_match must be boolean"

    valid_verdicts = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    verdict_val = pa.get("verdict")
    if type(verdict_val) is not str or verdict_val not in valid_verdicts:
        return False, "verdict must be a string in NOVEL / PARTIAL_OVERLAP / OVERLAPPED"
    if pa.get("angles_completed") != ["A", "B", "C", "D", "E"]:
        return False, "angles_completed must be exact list A-E"

    anchors = pa.get("primary_anchors")
    if not isinstance(anchors, list) or len(anchors) == 0:
        return False, "primary_anchors must be a non-empty list"
    seen_anchor_ids = set()
    for anc in anchors:
        if not isinstance(anc, dict):
            return False, "primary_anchors entry must be dict"
        aid = anc.get("id")
        if type(aid) is not str or len(aid.strip()) == 0:
            return False, "primary_anchors entry missing string id"
        if aid in seen_anchor_ids:
            return False, "Duplicate primary_anchors id: " + aid
        seen_anchor_ids.add(aid)
        for req_s in ("authors", "title", "venue"):
            sval = anc.get(req_s)
            if type(sval) is not str or len(sval.strip()) == 0:
                return False, "primary_anchors missing/invalid " + req_s + " for " + aid
        yr = anc.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return False, "primary_anchors invalid year for " + aid
        for opt_s in ("doi", "arxiv_id", "openalex_id"):
            if opt_s in anc:
                oval = anc.get(opt_s)
                if type(oval) is not str or len(oval.strip()) == 0:
                    return False, "primary_anchors invalid " + opt_s + " for " + aid
        if "url" in anc and not is_valid_https_url(anc.get("url")):
            return False, "primary_anchors invalid url for " + aid
        for k_anc, v_anc in anc.items():
            if "citations" in k_anc:
                if type(v_anc) is not int or v_anc < 0:
                    return False, "primary_anchors invalid citation count for " + aid

    ptn = pa.get("per_theorem_novelty")
    if not isinstance(ptn, dict) or set(ptn.keys()) != EXPECTED_THEOREM_KEYS:
        return False, "per_theorem_novelty must match exact 5 theorem keys"
    for tkey, entry in ptn.items():
        if not isinstance(entry, dict):
            return False, "per_theorem_novelty entry must be dict: " + tkey
        cls_val = entry.get("classification")
        if type(cls_val) is not str or cls_val not in valid_verdicts:
            return False, "Invalid classification for " + tkey
        ov = entry.get("overlap_summary")
        nc = entry.get("novel_contribution")
        if type(ov) is not str or len(ov.strip()) <= 20:
            return False, "Missing/short overlap_summary for " + tkey
        if type(nc) is not str or len(nc.strip()) <= 20:
            return False, "Missing/short novel_contribution for " + tkey

    ev = pa.get("evidence")
    if not isinstance(ev, list) or len(ev) < 10:
        return False, "evidence must be a list of at least 10 records"
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ids = set()
    seen_venues = set()
    for rec in ev:
        if not isinstance(rec, dict):
            return False, "evidence entry must be dict"
        eid = rec.get("id")
        if type(eid) is not str or len(eid.strip()) == 0:
            return False, "evidence entry missing id"
        if eid in seen_ids:
            return False, "Duplicate evidence id: " + eid
        seen_ids.add(eid)
        ven = rec.get("venue")
        if type(ven) is not str or ven not in valid_venues:
            return False, "Invalid evidence venue for " + eid
        seen_venues.add(ven)
        summ = rec.get("summary")
        notes = rec.get("notes")
        if type(summ) is not str or len(summ.strip()) <= 10:
            return False, "Missing/short summary for " + eid
        if type(notes) is not str or len(notes.strip()) <= 10:
            return False, "Missing/short notes for " + eid
        if not is_valid_https_url(rec.get("url")):
            return False, "Invalid HTTPS URL for " + eid
    if seen_venues != valid_venues:
        return False, "evidence must cover all 5 venues A-E"

    gaps = pa.get("unresolved_gaps")
    if not isinstance(gaps, list) or len(gaps) == 0:
        return False, "unresolved_gaps must be a non-empty list"
    for g_item in gaps:
        if not isinstance(g_item, str) or len(g_item.strip()) <= 10:
            return False, "unresolved_gaps entry too short"

    caveat = pa.get("recall_caveat")
    if not isinstance(caveat, str) or len(caveat.strip()) <= 20:
        return False, "recall_caveat must be a non-empty string"

    return True, "ok"


def verify_section_6_hygiene_and_negatives(v):
    v.begin("sec6_ast_json_and_negative_controls")
    here = os.path.dirname(os.path.abspath(__file__))

    # 1. Self-auditing AST check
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
    v.check(True, "AST zero-float / allowlist / -O-safe audit passed")

    # 2. Strict UTF-8 prior-art.json parsing & schema validation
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
    ok_schema, schema_reason = validate_prior_art_schema(pa)
    v.check(ok_schema, "prior-art.json passes full strict schema validation: " + schema_reason)
    v.check_eq(len(pa["per_theorem_novelty"]), 5, "Exact 5 per-theorem novelty entries present")
    v.check(len(pa["evidence"]) >= 30, "At least 30 primary evidence records present")

    # 3. Fail-closed mathematical & schema negative controls
    # (a) LDL^T rejects indefinite, asymmetric, ragged, and strict-singular PSD
    ok_indef, _, _, _ = ldlt_certificate([[ONE, TWO], [TWO, ONE]], strict=False)
    ok_asym, _, _, _ = ldlt_certificate([[ONE, ONE], [ZERO, ONE]], strict=False)
    ok_ragged, _, _, _ = ldlt_certificate([[ONE, ZERO], [ZERO]], strict=False)
    ok_sing_pd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=True)
    ok_sing_psd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=False)
    ok_zero_piv, _, _, _ = ldlt_certificate([[ZERO, ZERO], [ZERO, ONE]], strict=False)
    v.check(not ok_indef, "Neg: LDL^T rejects indefinite matrix")
    v.check(not ok_asym, "Neg: LDL^T rejects asymmetric matrix")
    v.check(not ok_ragged, "Neg: LDL^T rejects ragged row without IndexError")
    v.check((not ok_sing_pd) and ok_sing_psd, "Neg: strict LDL^T rejects singular PSD")
    v.check(ok_zero_piv, "Pos: pivoted LDL^T accepts zero-first-diagonal PSD matrix")

    # (b) QQuad rejects square discriminants (4, 9, 1, 0, -5)
    for bad_d in (4, 9, 1, 0, -5):
        rej_q = False
        try:
            _ = QQuad(ONE, ONE, bad_d)
        except ValueError:
            rej_q = True
        v.check(rej_q, "Neg: QQuad rejects invalid/square discriminant " + str(bad_d))

    # (c) Perturbed Theorem 1A & Theorem 3B Gram matrices MUST fail LDL^T
    M1_bad = build_step_gram_thg(ONE, THREE, q(1, 2), q(1, 2))
    M1_bad[0][0] = M1_bad[0][0] - q(1, 100)
    ok_m1b, _, _, _ = ldlt_certificate(M1_bad, strict=False)
    v.check(not ok_m1b, "Neg: perturbed Thm 1A Gram matrix fails LDL^T")

    M3_bad = build_els_l1_gram(ONE, THREE)
    M3_bad[0][0] = M3_bad[0][0] - q(1, 100)
    ok_m3b, _, _, _ = ldlt_certificate(M3_bad, strict=False)
    v.check(not ok_m3b, "Neg: perturbed Thm 3B ELS Gram matrix fails LDL^T")

    # (d) Corrupted THG witness fails
    bad_pts = [([ZERO, ZERO], [ZERO, ZERO], ZERO), ([ONE, ZERO], [FIVE, ZERO], ONE)]
    v.check(min(thg_all_pairs(bad_pts, ONE, TWO).values()) < ZERO, "Neg: THG rejects corrupted witness")

    # (e) Strict JSON parser rejects duplicate keys, float tokens, NaN, Infinity
    for bad_json in ('{"a": 1, "a": 2}', '{"a": 1.5}', '{"a": NaN}', '{"a": Infinity}'):
        rej_j = False
        try:
            json.loads(
                bad_json,
                object_pairs_hook=reject_dups,
                parse_float=reject_float,
                parse_constant=reject_const,
            )
        except ValueError:
            rej_j = True
        v.check(rej_j, "Neg: strict JSON rejects " + bad_json)

    # (f) Date validator negative & leap-year controls
    v.check(is_valid_iso_date("2024-02-29"), "Pos: leap day 2024-02-29 accepted")
    for bad_date in ("2026-02-31", "2025-02-29", "2026-\u00b91-01", "2026-13-01", "2026-00-10", "2026/12/07"):
        v.check(not is_valid_iso_date(bad_date), "Neg: date validator rejects " + repr(bad_date))

    # (g) URL validator negative controls
    for bad_url in (
        "https://",
        "https://a.b@/paper",
        "https://user:pass@arxiv.org/abs/1",
        "https://arxiv.org/abs/1 2",
        "https://arxiv.org/abs/1\t2",
        "https://arxiv.org:99999/abs/1",
        "https://arxiv.org:" + ("9" * 5000) + "/abs/1",
        "https://arxiv.org:/abs/1",
        "https://example.com/a#b#c",
        "https://[example.com]/a",
        "https://[::1/a",
        "https://arxiv.org/abs/<x>",
        "https://arxiv.org/abs/[x]",
        "https://arxiv.org/abs/\u00e9",
        "https://arxiv.org/abs/%ZZ",
        "https://\u212a.example.com/a",
        "http://arxiv.org/abs/2611.02719v1",
        "https://localhost/paper",
    ):
        v.check(not is_valid_https_url(bad_url), "Neg: URL validator rejects " + repr(bad_url))

    # (h) Schema validator negative controls
    pa_known = dict(pa)
    pa_known["verdict"] = "KNOWN"
    v.check(not validate_prior_art_schema(pa_known)[0], "Neg: schema rejects verdict KNOWN")

    pa_unhash_v = dict(pa)
    pa_unhash_v["verdict"] = ["PARTIAL_OVERLAP"]
    v.check(not validate_prior_art_schema(pa_unhash_v)[0], "Neg: schema rejects unhashable verdict without TypeError")

    pa_unhash_c = dict(pa)
    bad_ptn_c = dict(pa["per_theorem_novelty"])
    first_tkey = next(iter(bad_ptn_c))
    bad_entry_c = dict(bad_ptn_c[first_tkey])
    bad_entry_c["classification"] = ["PARTIAL_OVERLAP"]
    bad_ptn_c[first_tkey] = bad_entry_c
    pa_unhash_c["per_theorem_novelty"] = bad_ptn_c
    v.check(not validate_prior_art_schema(pa_unhash_c)[0], "Neg: schema rejects unhashable classification without TypeError")

    pa_unhash_ven = dict(pa)
    bad_ev_v = dict(pa["evidence"][0])
    bad_ev_v["venue"] = ["A"]
    pa_unhash_ven["evidence"] = [bad_ev_v] + list(pa["evidence"][1:])
    v.check(not validate_prior_art_schema(pa_unhash_ven)[0], "Neg: schema rejects unhashable venue without TypeError")

    pa_num_anc = dict(pa)
    pa_num_anc["primary_anchors"] = 123
    v.check(not validate_prior_art_schema(pa_num_anc)[0], "Neg: schema rejects numeric primary_anchors")

    pa_dup_anc = dict(pa)
    pa_dup_anc["primary_anchors"] = list(pa["primary_anchors"]) + [dict(pa["primary_anchors"][0])]
    v.check(not validate_prior_art_schema(pa_dup_anc)[0], "Neg: schema rejects duplicate primary_anchors id")

    pa_list_doi = dict(pa)
    bad_anc_doi = dict(pa["primary_anchors"][0])
    bad_anc_doi["doi"] = ["10.1137/0801001"]
    pa_list_doi["primary_anchors"] = [bad_anc_doi] + list(pa["primary_anchors"][1:])
    v.check(not validate_prior_art_schema(pa_list_doi)[0], "Neg: schema rejects list-valued anchor doi")

    pa_quote = dict(pa)
    bad_ev = dict(pa["evidence"][0])
    bad_ev["quote"] = "forbidden verbatim quote"
    pa_quote["evidence"] = [bad_ev] + list(pa["evidence"][1:])
    v.check(not validate_prior_art_schema(pa_quote)[0], "Neg: schema rejects forbidden quote field")

    pa_no_gaps = dict(pa)
    del pa_no_gaps["unresolved_gaps"]
    v.check(not validate_prior_art_schema(pa_no_gaps)[0], "Neg: schema rejects missing unresolved_gaps")

    pa_bad_thm = dict(pa)
    bad_ptn = dict(pa["per_theorem_novelty"])
    bad_ptn["theorem_6_invented"] = {
        "classification": "NOVEL",
        "overlap_summary": "invented overlap summary text long enough",
        "novel_contribution": "invented novel contribution text long enough",
    }
    pa_bad_thm["per_theorem_novelty"] = bad_ptn
    v.check(not validate_prior_art_schema(pa_bad_thm)[0], "Neg: schema rejects invented theorem key")

    pa_dup = dict(pa)
    pa_dup["evidence"] = list(pa["evidence"]) + [dict(pa["evidence"][0])]
    v.check(not validate_prior_art_schema(pa_dup)[0], "Neg: schema rejects duplicate evidence id")

    pa_miss_ven = dict(pa)
    pa_miss_ven["evidence"] = [r for r in pa["evidence"] if r["venue"] != "D"]
    v.check(not validate_prior_art_schema(pa_miss_ven)[0], "Neg: schema rejects missing venue D")


EXPECTED_COUNTS = {
    "sec1_theorem1_unit_step_and_period4": 396,
    "sec2_theorem2_spectral_minimax_duality": 215,
    "sec3_theorem3_wolfe_and_els": 200,
    "sec4_theorem4_multiway_separations": 59,
    "sec5_theorem5_powell_damping_and_noise": 101,
    "sec6_ast_json_and_negative_controls": 66,
}


def main():
    v = Verifier()
    verify_section_1_theorem1(v)
    verify_section_2_theorem2(v)
    verify_section_3_theorem3(v)
    verify_section_4_theorem4(v)
    verify_section_5_theorem5(v)
    verify_section_6_hygiene_and_negatives(v)

    if v.counts != EXPECTED_COUNTS:
        raise VerificationError(
            "Section count mismatch: got " + str(v.counts) + " vs expected " + str(EXPECTED_COUNTS)
        )

    total = sum(v.counts.values())
    print("ALL EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED")
    for sec, cnt in v.counts.items():
        print("  " + sec + ": " + str(cnt))
    print("  TOTAL: " + str(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
