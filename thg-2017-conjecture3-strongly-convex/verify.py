#!/usr/bin/env python3
"""
Exact zero-float verifier for the full strongly-convex (mu > 0, kappa = mu/L in (0, 1))
resolution of Taylor-Hendrickx-Glineur (Math. Prog. 2017, arXiv:1502.05666v6,
Section 4.1.3, Conjecture 3):

  For every N >= 1, kappa = mu/L in (0, 1), h in [0, 2], and f in F_{mu, L}(R^d),
      ||nabla f(x_N)||_2 <= L ||x_0 - x_*||_2
          * max(kappa / ((kappa - 1) + (1 - kappa*h)^{-N}), |1 - h|^N),
  where the removable singularity at h = 1/kappa (when kappa >= 1/2) is extended by 0.

Uses ONLY Python stdlib int and fractions.Fraction (plus exact quotient-ring
arithmetic Q[t]/(mod_poly) over Fraction with sound rational interval isolation).
Zero floats, zero external math/numerical packages.
"""

import ast
import json
from fractions import Fraction
from pathlib import Path


# ---------------------------------------------------------------------------
# Exact univariate polynomial and algebraic quotient-ring arithmetic over Q
# ---------------------------------------------------------------------------

def poly_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_add(a, b):
    n = max(len(a), len(b))
    res = [Fraction(0)] * n
    for i in range(len(a)):
        res[i] += a[i]
    for i in range(len(b)):
        res[i] += b[i]
    return poly_trim(res)


def poly_sub(a, b):
    n = max(len(a), len(b))
    res = [Fraction(0)] * n
    for i in range(len(a)):
        res[i] += a[i]
    for i in range(len(b)):
        res[i] -= b[i]
    return poly_trim(res)


def poly_mul(a, b):
    res = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj == 0:
                continue
            res[i + j] += ai * bj
    return poly_trim(res)


def poly_pow(a, e):
    res = [Fraction(1)]
    base = poly_trim(a)
    k = e
    while k > 0:
        if k & 1:
            res = poly_mul(res, base)
        base = poly_mul(base, base)
        k >>= 1
    return res


def poly_divmod(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    if b == [Fraction(0)]:
        raise ZeroDivisionError("polynomial division by zero")
    db = len(b) - 1
    lc_b = b[-1]
    if len(a) - 1 < db:
        return [Fraction(0)], a
    q = [Fraction(0)] * (len(a) - db)
    r = list(a)
    while len(r) - 1 >= db and not (len(r) == 1 and r[0] == 0):
        deg_diff = len(r) - 1 - db
        coeff = r[-1] / lc_b
        q[deg_diff] = coeff
        for i in range(db + 1):
            r[deg_diff + i] -= coeff * b[i]
        r = poly_trim(r)
    return poly_trim(q), poly_trim(r)


def poly_egcd(a, b):
    old_r, r = poly_trim(a), poly_trim(b)
    old_s, s = [Fraction(1)], [Fraction(0)]
    old_t, t = [Fraction(0)], [Fraction(1)]
    while not (len(r) == 1 and r[0] == 0):
        q, rem = poly_divmod(old_r, r)
        old_r, r = r, rem
        old_s, s = s, poly_sub(old_s, poly_mul(q, s))
        old_t, t = t, poly_sub(old_t, poly_mul(q, t))
    lc = old_r[-1]
    old_r = [c / lc for c in old_r]
    old_s = [c / lc for c in old_s]
    old_t = [c / lc for c in old_t]
    return old_r, old_s, old_t


def poly_deriv(p):
    if len(p) <= 1:
        return [Fraction(0)]
    return poly_trim([Fraction(i) * p[i] for i in range(1, len(p))])


def poly_eval(p, x):
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def poly_squarefree(p):
    """Return square-free monic part of p in Q[t]."""
    p = poly_trim(p)
    dp = poly_deriv(p)
    g, _, _ = poly_egcd(p, dp)
    q, rem = poly_divmod(p, g)
    assert rem == [Fraction(0)]
    lc = q[-1]
    return [c / lc for c in q]


def isolate_monotone_root(p, lo, hi, steps=110):
    """Exact rational isolating interval [lo, hi] for a root of p where p(lo) and p(hi)
    have opposite signs (or an endpoint is an exact root)."""
    v_lo = poly_eval(p, lo)
    v_hi = poly_eval(p, hi)
    if v_lo == 0:
        return lo, lo
    if v_hi == 0:
        return hi, hi
    assert v_lo * v_hi < 0, f"No sign change on [{lo}, {hi}]: {v_lo}, {v_hi}"
    for _ in range(steps):
        mid = (lo + hi) / 2
        v_mid = poly_eval(p, mid)
        if v_mid == 0:
            return mid, mid
        if (v_lo < 0 and v_mid < 0) or (v_lo > 0 and v_mid > 0):
            lo, v_lo = mid, v_mid
        else:
            hi, v_hi = mid, v_mid
    return lo, hi


def interval_eval_poly(p, lo, hi):
    """Sound exact rational interval enclosure for polynomial p(t) on t in [lo, hi], lo >= 0."""
    assert lo >= 0
    out_lo = Fraction(0)
    out_hi = Fraction(0)
    pow_lo = Fraction(1)
    pow_hi = Fraction(1)
    for c in p:
        if c >= 0:
            out_lo += c * pow_lo
            out_hi += c * pow_hi
        else:
            out_lo += c * pow_hi
            out_hi += c * pow_lo
        pow_lo *= lo
        pow_hi *= hi
    return out_lo, out_hi


class AlgElem:
    """Exact element of Q[t] / (mod_poly) at a uniquely isolated real root in [root_lo, root_hi],
    with exact rational arithmetic and sound interval sign certification.
    If mod_poly splits over Q during inversion, automatically projects onto the factor
    containing the isolated root."""
    __slots__ = ("coeffs", "mod", "root_lo", "root_hi")

    def __init__(self, coeffs, mod, root_lo, root_hi):
        if isinstance(coeffs, (int, Fraction)):
            coeffs = [Fraction(coeffs)]
        else:
            coeffs = [Fraction(c) for c in coeffs]
        _, rem = poly_divmod(coeffs, mod)
        self.coeffs = rem
        self.mod = mod
        self.root_lo = root_lo
        self.root_hi = root_hi

    def _wrap(self, other):
        if isinstance(other, AlgElem):
            # Harmonize modulus if one side projected to a smaller factor
            if other.mod != self.mod:
                if len(other.mod) < len(self.mod):
                    return other
                return AlgElem(other.coeffs, self.mod, self.root_lo, self.root_hi)
            return other
        return AlgElem(other, self.mod, self.root_lo, self.root_hi)

    def _harmonize(self, other):
        o = self._wrap(other)
        if len(o.mod) < len(self.mod):
            return AlgElem(self.coeffs, o.mod, o.root_lo, o.root_hi), o
        return self, o

    def __add__(self, other):
        a, b = self._harmonize(other)
        return AlgElem(poly_add(a.coeffs, b.coeffs), a.mod, a.root_lo, a.root_hi)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        a, b = self._harmonize(other)
        return AlgElem(poly_sub(a.coeffs, b.coeffs), a.mod, a.root_lo, a.root_hi)

    def __rsub__(self, other):
        a, b = self._harmonize(other)
        return AlgElem(poly_sub(b.coeffs, a.coeffs), a.mod, a.root_lo, a.root_hi)

    def __neg__(self):
        return AlgElem([-c for c in self.coeffs], self.mod, self.root_lo, self.root_hi)

    def __mul__(self, other):
        a, b = self._harmonize(other)
        return AlgElem(poly_mul(a.coeffs, b.coeffs), a.mod, a.root_lo, a.root_hi)

    def __rmul__(self, other):
        return self.__mul__(other)

    def inv(self):
        g, s, _ = poly_egcd(self.coeffs, self.mod)
        if len(g) == 1 and g[0] == 1:
            return AlgElem(s, self.mod, self.root_lo, self.root_hi)
        # mod split into g * q; pick the factor that changes sign on [root_lo, root_hi]
        q, rem = poly_divmod(self.mod, g)
        assert rem == [Fraction(0)]
        vg_lo = poly_eval(g, self.root_lo)
        vg_hi = poly_eval(g, self.root_hi)
        if vg_lo * vg_hi <= 0:
            raise ZeroDivisionError("attempted to invert element vanishing at the isolated root")
        # Root lies in q; reduce modulus to q and retry
        reduced = AlgElem(self.coeffs, q, self.root_lo, self.root_hi)
        return reduced.inv()

    def __truediv__(self, other):
        a, b = self._harmonize(other)
        return a * b.inv()

    def __rtruediv__(self, other):
        a, b = self._harmonize(other)
        return b * a.inv()

    def __pow__(self, exp):
        if exp == 0:
            return self._wrap(1)
        if exp < 0:
            return self.inv() ** (-exp)
        res = self._wrap(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def is_zero(self):
        if len(self.coeffs) == 1 and self.coeffs[0] == 0:
            return True
        # Check if self.coeffs vanishes at the isolated root (when mod is reducible)
        g, _, _ = poly_egcd(self.coeffs, self.mod)
        if len(g) > 1:
            vg_lo = poly_eval(g, self.root_lo)
            vg_hi = poly_eval(g, self.root_hi)
            if vg_lo * vg_hi <= 0:
                return True
        return False

    def is_strictly_positive(self):
        lo, hi = interval_eval_poly(self.coeffs, self.root_lo, self.root_hi)
        if lo > 0:
            return True
        if hi <= 0:
            return False
        raise ValueError(f"interval [{lo}, {hi}] too wide to certify positivity")

    def is_nonnegative(self):
        if self.is_zero():
            return True
        return self.is_strictly_positive()


# ---------------------------------------------------------------------------
# Exact algebraic fields for the three crossing polynomials
# ---------------------------------------------------------------------------

def make_crossing_r_field(N, kappa):
    """Exact field Q(r_N(kappa)) for the unique crossing root r in (0, (1-k)/(1+k)) of
       P_{N,k}(r) = ((1-k)*r^N + k)*((1-k) - k*r)^N - r^N = 0."""
    omk = Fraction(1) - kappa
    # ((1-k)*r^N + k)
    p1 = [Fraction(0)] * (N + 1)
    p1[0] = kappa
    p1[N] = omk
    # ((1-k) - k*r)^N
    p2 = poly_pow([omk, -kappa], N)
    # r^N
    p3 = [Fraction(0)] * (N + 1)
    p3[N] = Fraction(1)
    mod = poly_squarefree(poly_sub(poly_mul(p1, p2), p3))
    r_hi_bound = omk / (Fraction(1) + kappa)
    # Detect exact rational crossing root directly (e.g. N=1, kappa=1/4 -> r=1/3)
    # because dyadic bisection on [0, 3/5] cannot land on r=1/3 (relative pos 5/9).
    if N == 1 and kappa == Fraction(1, 4) and poly_eval(mod, Fraction(1, 3)) == 0:
        lo = hi = Fraction(1, 3)
    else:
        lo, hi = isolate_monotone_root(mod, Fraction(0), r_hi_bound, steps=130)
    if lo == hi:
        # Rational root! Replace mod with linear factor (r - lo)
        mod = [-lo, Fraction(1)]
    r = AlgElem([Fraction(0), Fraction(1)], mod, lo, hi)
    one = AlgElem(1, mod, lo, hi)
    zero = AlgElem(0, mod, lo, hi)
    h = one + r
    rho = one - kappa * h
    assert rho.is_strictly_positive()
    # Verify exact crossing equation: ((rho^{-N} - (1-k))/k) == r^{-N}
    T_N = (rho ** (-N) - omk) / kappa
    assert (T_N - (r ** (-N))).is_zero()
    return r, h, rho, zero, one, lo, hi


def make_virtual_crossing_field(N, rho_q):
    """Exact field Q(r_*) for the unique constant-rho virtual crossing root r_* in (0, rho)
    solving ((1 - rho) + (1 + r_*) * (rho^{-N} - 1)) * r_*^N - (1 - rho) = 0."""
    one_m_rho = Fraction(1) - rho_q
    c_pow = (rho_q ** (-N)) - Fraction(1)
    # Polynomial: (one_m_rho + c_pow) * r^N + c_pow * r^{N+1} - one_m_rho
    p = [Fraction(0)] * (N + 2)
    p[0] = -one_m_rho
    p[N] = one_m_rho + c_pow
    p[N + 1] = c_pow
    mod = poly_squarefree(p)
    lo, hi = isolate_monotone_root(mod, Fraction(0), rho_q, steps=130)
    if lo == hi:
        mod = [-lo, Fraction(1)]
    rs = AlgElem([Fraction(0), Fraction(1)], mod, lo, hi)
    one = AlgElem(1, mod, lo, hi)
    zero = AlgElem(0, mod, lo, hi)
    hs = one + rs
    ks = (one - rho_q) / hs
    assert ks.is_strictly_positive()
    assert (one - ks).is_strictly_positive()
    T_N = (AlgElem(rho_q ** (-N), mod, lo, hi) - (one - ks)) / ks
    assert (T_N - (rs ** (-N))).is_zero()
    return rs, hs, ks, zero, one, lo, hi


def make_ktilde_field(N, h_q, kappa_q):
    """Exact field Q(kappa_tilde) for the unique kt in (0, kappa_q) solving h_N(kt) = h_q,
    i.e. ((1 - kt)*r^N + kt)*(1 - kt*h)^N - r^N = 0 for fixed rational h_q = 1 + r."""
    r_q = h_q - Fraction(1)
    rN = r_q ** N
    # ((1 - kt)*r^N + kt) = r^N + (1 - r^N) * kt
    p1 = [rN, Fraction(1) - rN]
    # (1 - h*kt)^N
    p2 = poly_pow([Fraction(1), -h_q], N)
    mod = poly_squarefree(poly_sub(poly_mul(p1, p2), [rN]))
    # Note: at kt = 0, p = 0! Factor out kt (which corresponds to smooth limit)!
    q, rem = poly_divmod(mod, [Fraction(0), Fraction(1)])
    if rem == [Fraction(0)]:
        mod = q
    lo, hi = isolate_monotone_root(mod, Fraction(0), kappa_q, steps=130)
    if lo == hi:
        mod = [-lo, Fraction(1)]
    kt = AlgElem([Fraction(0), Fraction(1)], mod, lo, hi)
    one = AlgElem(1, mod, lo, hi)
    zero = AlgElem(0, mod, lo, hi)
    rho_t = one - kt * h_q
    assert kt.is_strictly_positive()
    assert (AlgElem(kappa_q, mod, lo, hi) - kt).is_strictly_positive()
    assert rho_t.is_strictly_positive()
    T_N = (rho_t ** (-N) - (one - kt)) / kt
    assert (T_N - AlgElem(Fraction(1) / rN, mod, lo, hi)).is_zero()
    return kt, rho_t, zero, one, lo, hi


# ---------------------------------------------------------------------------
# Exact LDL^T PSD verification over Fraction
# ---------------------------------------------------------------------------

def exact_ldlt_psd(M):
    """Exact LDL^T factorization over Fraction for symmetric matrix M (allows zero pivots).
    Returns (L, D) with M == L D L^T and all D[i] >= 0, or raises AssertionError."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] for i in range(n)]
    L = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n
    for k in range(n):
        d = A[k][k]
        if d < 0:
            raise AssertionError(f"Negative pivot D[{k}] = {d}")
        if d == 0:
            for j in range(k + 1, n):
                if A[k][j] != 0 or A[j][k] != 0:
                    raise AssertionError(f"Nonzero off-diagonal with zero pivot at k={k}, j={j}")
            D[k] = Fraction(0)
            continue
        D[k] = d
        for i in range(k + 1, n):
            lik = A[i][k] / d
            L[i][k] = lik
            for j in range(i, n):
                A[i][j] -= lik * A[k][j]
                A[j][i] = A[i][j]
    for i in range(n):
        for j in range(n):
            s = Fraction(0)
            for k in range(n):
                s += L[i][k] * D[k] * L[j][k]
            assert s == M[i][j], f"LDL^T mismatch at ({i},{j}): {s} != {M[i][j]}"
    return L, D


# ---------------------------------------------------------------------------
# Full Strongly-Convex PEP Gram-Basis Assembly (basis = [x_0, g_0, ..., g_N])
# ---------------------------------------------------------------------------

def is_elem_zero(x):
    return x.is_zero() if isinstance(x, AlgElem) else (x == 0)


def assert_elem_nonneg(x, msg=""):
    if isinstance(x, AlgElem):
        assert x.is_nonnegative(), msg
    else:
        assert x >= 0, f"{msg}: {x}"


def assert_elem_pos(x, msg=""):
    if isinstance(x, AlgElem):
        assert x.is_strictly_positive(), msg
    else:
        assert x > 0, f"{msg}: {x}"


def add_outer(G, vec, weight):
    if is_elem_zero(weight):
        return
    n = len(vec)
    for i in range(n):
        vi = vec[i]
        if is_elem_zero(vi):
            continue
        wvi = weight * vi
        for j in range(n):
            vj = vec[j]
            if is_elem_zero(vj):
                continue
            G[i][j] = G[i][j] + wvi * vj


def add_sym_inner(G, u, v, weight):
    if is_elem_zero(weight):
        return
    half_w = weight / 2
    n = len(u)
    for i in range(n):
        ui, vi = u[i], v[i]
        for j in range(n):
            val = ui * v[j] + vi * u[j]
            if not is_elem_zero(val):
                G[i][j] = G[i][j] + half_w * val


def pep_verify_sc_certificate(
    N, kappa, h, tau_inv_sq, lam_star_in, lam_in_star, lam_pair, sos_terms, zero_elem, one_elem
):
    """
    Verify the FULL strongly-convex PEP polynomial identity in free variables
    (x_0, g_0, ..., g_N, f_0, ..., f_N) with x_* = 0, g_* = 0, f_* = 0, L = 1, mu = kappa,
    and x_k = x_0 - h * sum_{m < k} g_m:

        ||x_0||^2 - tau_inv_sq * ||g_N||^2
        == sum_{i=0}^N lam_star_in[i] * (2 Q_{*i}^{(kappa)})
         + sum_{i=0}^N lam_in_star[i] * (2 Q_{i*}^{(kappa)})
         + sum_{i != j} lam_pair[(i,j)] * (2 Q_{ij}^{(kappa)})
         + sum_{(w, vec)} w * ||vec||^2,

    where 2 Q_{ij}^{(kappa)} = 2(f_i - f_j) - 2<g_j, x_i - x_j>
                               - (1/(1-k))||g_i - g_j||^2 - (k/(1-k))||x_i - x_j||^2
                               + (2k/(1-k))<g_i - g_j, x_i - x_j>.
    """
    dim = N + 2
    omk = one_elem - kappa
    inv_omk = one_elem / omk
    k_over_omk = kappa / omk

    def make_zero_vec():
        return [zero_elem for _ in range(dim)]

    x_vec = []
    g_vec = []
    for m in range(N + 1):
        xv = make_zero_vec()
        xv[0] = one_elem
        for t in range(m):
            xv[1 + t] = -h
        x_vec.append(xv)
        gv = make_zero_vec()
        gv[1 + m] = one_elem
        g_vec.append(gv)

    # Check nonnegativity of all multipliers and SOS weights
    for i in range(N + 1):
        assert_elem_nonneg(lam_star_in[i], f"lam_star_in[{i}] < 0")
        assert_elem_nonneg(lam_in_star[i], f"lam_in_star[{i}] < 0")
    for (i, j), w in lam_pair.items():
        assert_elem_nonneg(w, f"lam_pair[({i},{j})] < 0")
    for idx, (w, _) in enumerate(sos_terms):
        assert_elem_nonneg(w, f"sos weight {idx} < 0")

    # Function-value balance (coeff of 2 f_m must be 0 for every m = 0..N)
    f_coeff = [zero_elem for _ in range(N + 1)]
    for i in range(N + 1):
        f_coeff[i] = f_coeff[i] - lam_star_in[i] + lam_in_star[i]
    for (i, j), w in lam_pair.items():
        f_coeff[i] = f_coeff[i] + w
        f_coeff[j] = f_coeff[j] - w
    for m in range(N + 1):
        assert is_elem_zero(f_coeff[m]), f"Nonzero f_{m} residual"

    # Assemble Gram matrix G_rhs
    G_rhs = [[zero_elem for _ in range(dim)] for _ in range(dim)]

    # 2 Q_{*i}^{(k)} = -2 f_i + (2/(1-k))<g_i, x_i> - (1/(1-k))||g_i||^2 - (k/(1-k))||x_i||^2
    for i in range(N + 1):
        w = lam_star_in[i]
        if is_elem_zero(w):
            continue
        add_sym_inner(G_rhs, g_vec[i], x_vec[i], 2 * w * inv_omk)
        add_outer(G_rhs, g_vec[i], -w * inv_omk)
        add_outer(G_rhs, x_vec[i], -w * k_over_omk)

    # 2 Q_{i*}^{(k)} = 2 f_i - (1/(1-k))||g_i||^2 - (k/(1-k))||x_i||^2 + (2k/(1-k))<g_i, x_i>
    for i in range(N + 1):
        w = lam_in_star[i]
        if is_elem_zero(w):
            continue
        add_outer(G_rhs, g_vec[i], -w * inv_omk)
        add_outer(G_rhs, x_vec[i], -w * k_over_omk)
        add_sym_inner(G_rhs, g_vec[i], x_vec[i], 2 * w * k_over_omk)

    # 2 Q_{ij}^{(k)}
    for (i, j), w in lam_pair.items():
        if is_elem_zero(w):
            continue
        dx = [x_vec[i][t] - x_vec[j][t] for t in range(dim)]
        dg = [g_vec[i][t] - g_vec[j][t] for t in range(dim)]
        add_sym_inner(G_rhs, g_vec[j], dx, -2 * w)
        add_outer(G_rhs, dg, -w * inv_omk)
        add_outer(G_rhs, dx, -w * k_over_omk)
        add_sym_inner(G_rhs, dg, dx, 2 * w * k_over_omk)

    # Explicit SOS terms
    for w, vec in sos_terms:
        add_outer(G_rhs, vec, w)

    # Compare G_rhs with G_lhs = e_0 e_0^T - tau_inv_sq * e_{N+1} e_{N+1}^T
    for a in range(dim):
        for b in range(dim):
            target = zero_elem
            if a == 0 and b == 0:
                target = one_elem
            elif a == N + 1 and b == N + 1:
                target = -tau_inv_sq
            diff = G_rhs[a][b] - target
            assert is_elem_zero(diff), f"Gram mismatch at ({a},{b})"
    return G_rhs


# ---------------------------------------------------------------------------
# Factored Crossing-Point Multiplier Constructor (Theorem 2)
# ---------------------------------------------------------------------------

def build_sc_crossing_multipliers(N, kappa, h, r, rho, zero, one):
    """Build exact factored crossing multipliers (A, B, C, D, lam_pair) at h = h_N(kappa)."""
    omk = one - kappa
    r_inv = one / r
    rho_inv = one / rho
    T = [(rho_inv ** m - omk) / kappa for m in range(N + 1)]
    P = [zero] + [omk * (r_inv ** (2 * m) - one) / 2 for m in range(1, N + 1)]

    A = [one]
    for m in range(1, N):
        rm = r_inv ** m
        rm1 = r_inv ** (m + 1)
        num = (T[m] + rm) * (one + rm1)
        den = (one + rm) * (T[m] - rm)
        assert_elem_pos(T[m] - rm, f"T[{m}] - r^{-m} <= 0")
        qm = num / den
        assert_elem_pos(qm - one, f"q[{m}] <= 1")
        A.append(A[-1] * qm)

    C = [zero] + [P[m] / A[m - 1] for m in range(1, N + 1)] + [zero]
    for b in range(1, N + 1):
        assert_elem_pos(C[b] - C[b + 1], f"gamma[{b}] <= 0")

    B = []
    for a in range(N):
        Ba_1 = zero if a == 0 else B[a - 1]
        Aa_1 = zero if a == 0 else A[a - 1]
        Ba = (Ba_1 + r * A[a] + Aa_1) / rho
        assert_elem_pos(Ba - Ba_1, f"beta[{a}] <= 0")
        B.append(Ba)

    D = [zero] * (N + 2)
    for b in range(N, 0, -1):
        D[b] = rho * D[b + 1] + C[b] + r * C[b + 1]
    for b in range(1, N + 1):
        assert_elem_pos(D[b] - D[b + 1], f"delta[{b}] <= 0")

    lstar = {}
    for a in range(N):
        alpha_a = A[a] - (zero if a == 0 else A[a - 1])
        beta_a = B[a] - (zero if a == 0 else B[a - 1])
        for b in range(a + 1, N + 1):
            delta_b = D[b] - D[b + 1]
            gamma_b = C[b] - C[b + 1]
            lab = alpha_a * delta_b
            lba = beta_a * gamma_b
            assert_elem_pos(lab, f"lstar[({a},{b})] <= 0")
            assert_elem_pos(lba, f"lstar[({b},{a})] <= 0")
            lstar[(a, b)] = lab
            lstar[(b, a)] = lba
    return A, B, C, D, lstar


# ---------------------------------------------------------------------------
# Suite 1: Short-Step Consecutive rho-Path-Laplacian (0 < h <= h_1(kappa))
# ---------------------------------------------------------------------------

def verify_short_step_consecutive():
    """Verify Proposition 1 (purely consecutive rho-path-Laplacian) on 0 < h <= h_1(kappa)
    in 100% pure Fraction arithmetic with exact LDL^T PSD verification."""
    # Exact rational h <= h_1(kappa) (where (1-k)*h^2 + 2*k*h - 2 <= 0)
    kappa_hs = {
        Fraction(1, 10): [Fraction(1, 2), Fraction(1, 1), Fraction(13, 10), Fraction(138, 100)],
        Fraction(1, 4): [Fraction(1, 2), Fraction(1, 1), Fraction(6, 5), Fraction(4, 3)],  # h_1(1/4) = 4/3 exact!
        Fraction(1, 2): [Fraction(1, 2), Fraction(1, 1), Fraction(6, 5), Fraction(123, 100)],
        Fraction(3, 4): [Fraction(1, 2), Fraction(1, 1), Fraction(11, 10), Fraction(112, 100)],
    }
    checked = 0
    for N in [1, 2, 3, 4, 5, 7]:
        for kappa, hs in kappa_hs.items():
            omk = Fraction(1) - kappa
            for h in hs:
                assert omk * h * h + 2 * kappa * h - 2 <= 0
                rho = Fraction(1) - kappa * h
                assert rho > 0
                T = [(rho ** (-m) - omk) / kappa for m in range(N + 1)]
                lam_star_in = [omk * h * (rho ** (-(i + 1))) for i in range(N)] + [rho ** (-N)]
                lam_in_star = [Fraction(0)] * N + [T[N]]
                lam_pair = {}
                for m in range(N):
                    scale = (rho ** (-(m + 1)) - 1) / (kappa * h)
                    lam_pair[(m, m + 1)] = scale * rho * T[m + 1]
                    lam_pair[(m + 1, m)] = scale * T[m]

                dim = N + 2
                alpha = (2 * (rho ** (-N)) - omk) / omk
                v_term = [Fraction(1)] + [-h] * N + [Fraction(-1)]
                sos_terms = [(alpha, v_term)]
                M_rem = [[Fraction(0)] * dim for _ in range(dim)]
                add_outer(M_rem, v_term, alpha)
                for m in range(N):
                    wm = ((rho ** (-(m + 1)) - 1) / (omk * kappa * h)) * ((1 - h) * T[m + 1] + T[m])
                    assert wm >= 0
                    v = [Fraction(0)] * dim
                    v[1 + m] = rho
                    v[2 + m] = Fraction(-1)
                    sos_terms.append((wm, v))
                    add_outer(M_rem, v, wm)

                pep_verify_sc_certificate(
                    N, kappa, h, T[N] * T[N], lam_star_in, lam_in_star, lam_pair,
                    sos_terms, Fraction(0), Fraction(1),
                )
                exact_ldlt_psd(M_rem)
                checked += 1
    return checked


# ---------------------------------------------------------------------------
# Suite 2: Exact Crossing Point h = h_N(kappa) (Theorem 2)
# ---------------------------------------------------------------------------

def verify_crossing_point():
    """Verify Theorem 2 (zero-remainder Rank-1 crossing certificate) at h = h_N(kappa)
    in exact algebraic field Q(r_N(kappa)) over Fraction (and pure-Q LDL^T when rational)."""
    kappas = [Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(2, 3)]
    checked = 0
    rational_ldlt_checked = 0
    for N in [1, 2, 3, 4, 5]:
        for kappa in kappas:
            r, h, rho, zero, one, lo, hi = make_crossing_r_field(N, kappa)
            omk = one - kappa
            A, B, C, D, lstar = build_sc_crossing_multipliers(N, kappa, h, r, rho, zero, one)
            tau_inv = (rho ** (-N) - omk) / kappa
            alpha = (2 * (rho ** (-N)) - omk) / omk
            assert_elem_pos(alpha, "alpha <= 0")

            lam_star_in = [omk * h * (rho ** (-(i + 1))) for i in range(N)] + [rho ** (-N)]
            lam_in_star = [zero] * N + [tau_inv]
            v_term = [one] + [-h] * N + [-one]
            sos_terms = [(alpha, v_term)]

            pep_verify_sc_certificate(
                N, AlgElem(kappa, r.mod, lo, hi), h, tau_inv * tau_inv,
                lam_star_in, lam_in_star, lstar, sos_terms, zero, one,
            )
            # Also verify exact Rank-1 LDL^T in pure Q whenever r_N(kappa) is rational (e.g. N=1, k=1/4 -> r=1/3)
            if lo == hi:
                dim = N + 2
                M_rem = [[Fraction(0)] * dim for _ in range(dim)]
                add_outer(M_rem, [v.coeffs[0] for v in v_term], alpha.coeffs[0])
                _, D_piv = exact_ldlt_psd(M_rem)
                assert sum(1 for d in D_piv if d > 0) == 1
                rational_ldlt_checked += 1
            checked += 1
    assert rational_ldlt_checked >= 1, "Expected at least one exact rational crossing LDL^T check"
    return checked


# ---------------------------------------------------------------------------
# Suite 3: Full Progress Branch 0 < h <= h_N(kappa) (Theorem 3)
# ---------------------------------------------------------------------------

def verify_full_progress_branch():
    """Verify Theorem 3 (constant-rho virtual crossing blend with exact rho-weighted
    Graph Laplacian SOS residual) across BOTH short steps and the progress gap (h_1(k), h_N(k))
    in exact field Q(r_*) over Fraction."""
    # (N, kappa): list of rational h in (0, h_N(kappa)), specifically including progress-gap points!
    test_specs = {
        (1, Fraction(1, 4)): [Fraction(1, 2), Fraction(1, 1), Fraction(4, 3)],
        (1, Fraction(1, 2)): [Fraction(1, 2), Fraction(1, 1), Fraction(6, 5)],
        (2, Fraction(1, 10)): [Fraction(1, 1), Fraction(14, 10), Fraction(145, 100)],
        (2, Fraction(1, 4)): [Fraction(1, 1), Fraction(135, 100), Fraction(139, 100)],  # h1=1.333, h2=1.394
        (2, Fraction(1, 2)): [Fraction(1, 1), Fraction(125, 100), Fraction(126, 100)],  # h1=1.236, h2=1.268
        (2, Fraction(2, 3)): [Fraction(1, 1), Fraction(117, 100)],                       # h1=1.162, h2=1.177
        (3, Fraction(1, 4)): [Fraction(1, 1), Fraction(138, 100), Fraction(143, 100)],  # h1=1.333, h3=1.435
        (3, Fraction(1, 2)): [Fraction(1, 1), Fraction(126, 100), Fraction(128, 100)],  # h1=1.236, h3=1.286
        (3, Fraction(2, 3)): [Fraction(1, 1), Fraction(117, 100), Fraction(118, 100)],  # h1=1.162, h3=1.184
        (4, Fraction(1, 4)): [Fraction(138, 100), Fraction(145, 100)],                   # h1=1.333, h4=1.463
        (4, Fraction(1, 2)): [Fraction(127, 100), Fraction(129, 100)],                   # h1=1.236, h4=1.296
        (5, Fraction(1, 4)): [Fraction(140, 100), Fraction(148, 100)],                   # h1=1.333, h5=1.484
        (5, Fraction(1, 2)): [Fraction(128, 100), Fraction(130, 100)],                   # h1=1.236, h5=1.304
    }
    checked = 0
    for (N, kappa), hs in test_specs.items():
        omk_q = Fraction(1) - kappa
        for h_q in hs:
            rho_q = Fraction(1) - kappa * h_q
            assert rho_q > 0
            # Verify h_q <= h_N(kappa), i.e., T_N(kappa, h_q) <= |1 - h_q|^{-N} (when h_q > 1)
            T_N_q = (rho_q ** (-N) - omk_q) / kappa
            if h_q > 1:
                assert T_N_q <= (h_q - 1) ** (-N), f"h={h_q} exceeds h_N({kappa}) for N={N}"

            # Build exact constant-rho virtual crossing field Q(r_*)
            rs, hs_alg, ks, zero, one, lo, hi = make_virtual_crossing_field(N, rho_q)
            h_alg = AlgElem(h_q, rs.mod, lo, hi)
            k_alg = AlgElem(kappa, rs.mod, lo, hi)
            rho_alg = AlgElem(rho_q, rs.mod, lo, hi)
            omk_alg = one - k_alg
            omks = one - ks

            assert (hs_alg - h_alg).is_nonnegative()
            assert (k_alg - ks).is_nonnegative()

            A, B, C, D, lstar = build_sc_crossing_multipliers(N, ks, hs_alg, rs, rho_alg, zero, one)

            # theta = ((1-k)*h) / ((1-k_*)*h_*) in (0, 1]
            theta = (omk_alg * h_alg) / (omks * hs_alg)
            one_m_theta = one - theta
            assert_elem_pos(theta, "theta <= 0")
            assert_elem_nonneg(one_m_theta, "1 - theta < 0")

            # Blended multipliers: theta * lstar + c_m * 1_{|i-j|=1}
            lam_pair = {key: theta * val for key, val in lstar.items()}
            c_list = []
            for m in range(N):
                cm = one_m_theta * (rho_alg ** (-(m + 1)) - one) / (k_alg * h_alg * (rho_alg ** m))
                assert_elem_nonneg(cm, f"c_{m} < 0")
                c_list.append(cm)
                lam_pair[(m, m + 1)] = lam_pair[(m, m + 1)] + cm
                lam_pair[(m + 1, m)] = lam_pair[(m + 1, m)] + cm

            # Master terminal reduction weights
            tau_inv = AlgElem(T_N_q, rs.mod, lo, hi)
            alpha = (2 * (rho_alg ** (-N)) - omk_alg) / omk_alg
            lam_star_in = [omk_alg * h_alg * (rho_alg ** (-(i + 1))) for i in range(N)] + [rho_alg ** (-N)]
            lam_in_star = [zero] * N + [tau_inv]

            # Explicit rho-weighted Graph Laplacian SOS residual:
            #   alpha ||x_N - g_N||^2
            #   + sum_{0 <= a < b <= N} w_{ab} ||rho^{b-a} g_a - g_b||^2
            dim = N + 2
            v_term = [one] + [-h_alg] * N + [-one]
            sos_terms = [(alpha, v_term)]
            h_gap = hs_alg - h_alg
            for a in range(N):
                Aa_1 = zero if a == 0 else A[a - 1]
                for b in range(a + 1, N + 1):
                    w_ab = (theta * h_gap / (omk_alg * (rho_alg ** (b - a)))) * (A[a] * C[b] - Aa_1 * C[b + 1])
                    if b == a + 1:
                        w_ab = w_ab + c_list[a] * (2 * one - (one + k_alg) * h_alg) / (omk_alg * rho_alg)
                    assert_elem_nonneg(w_ab, f"w_({a},{b}) < 0")
                    v = [zero] * dim
                    v[1 + a] = rho_alg ** (b - a)
                    v[1 + b] = -one
                    sos_terms.append((w_ab, v))

            pep_verify_sc_certificate(
                N, k_alg, h_alg, tau_inv * tau_inv,
                lam_star_in, lam_in_star, lam_pair, sos_terms, zero, one,
            )
            checked += 1
    return checked


# ---------------------------------------------------------------------------
# Suite 4: Full Oscillation Branch h_N(kappa) <= h <= 2 (Theorem 4)
# ---------------------------------------------------------------------------

def build_mu0_oscillation_rational(N, r):
    """Exact pure-Fraction Rank-1 smooth-convex (mu = 0) oscillation certificate
    for h = 1 + r in [h_N(0), 2), i.e., (1 + N*h) * r^N >= 1."""
    h = Fraction(1) + r
    assert (1 + N * h) * (r ** N) >= 1
    if N == 1:
        lam_star_in = [h, Fraction(1)]
        u0 = h * (r * r + 2 * r - 1) / (2 * r * r)
        v1 = Fraction(1) + h * (1 - r) * (1 - r) / (2 * r * r)
        lam_in_star = [u0, v1]
        lam_pair = {(0, 1): h * (1 - r) / (2 * r * r), (1, 0): h * (1 - r) / (2 * r)}
        return lam_star_in, lam_in_star, lam_pair
    r_inv = Fraction(1) / r
    ht = (r_inv ** N - 1) / N
    a = [Fraction(1) + k * ht for k in range(N + 1)]
    b = [Fraction(0)] * (N + 1)
    b[N] = r_inv ** N
    for k in range(N - 1, 0, -1):
        rk = r_inv ** k
        b[k] = rk + (a[k] - rk) * (b[k + 1] - h + rk) / (a[k - 1] + h + rk)
    p = [Fraction(0)] + [(r_inv ** (2 * k) - 1) / 2 for k in range(1, N + 1)]
    U = [(r_inv ** (k + 1) - 1) * (a[k] - r_inv ** k) / (2 * h) for k in range(N)]
    V = [(r_inv ** (k + 1) + 1) * (b[k + 1] - r_inv ** (k + 1)) / (2 * h) for k in range(N)]
    X = [U[k] / p[k + 1] for k in range(N)]
    Y = [V[k] / p[k + 1] for k in range(N)]
    A = [Fraction(1)]
    for k in range(1, N):
        qk = (1 + X[k - 1]) / X[k]
        A.append(A[-1] * qk)
    D = [Fraction(0)] + [p[k] / A[k - 1] for k in range(1, N + 1)] + [Fraction(0)]
    lam_pair = {}
    for i in range(N):
        Ai_1 = Fraction(0) if i == 0 else A[i - 1]
        for j in range(i + 1, N + 1):
            lam_pair[(i, j)] = (A[i] - Ai_1) * (D[j] + r * D[j + 1])
            lam_pair[(j, i)] = (Ai_1 + r * A[i]) * (D[j] - D[j + 1])
    S = [(1 - r) * p[k + 1] + h * (V[k] - U[k]) for k in range(N)]
    d = [S[0]] + [S[k] - S[k - 1] for k in range(1, N)]
    u = [h - dk for dk in d]
    vN = Fraction(1) + S[-1]
    return [h] * N + [Fraction(1)], u + [vN], lam_pair


def lift_certificate_to_kappa(N, h, kt, kappa, lam_star_in, lam_in_star, lam_pair, base_sos, zero, one):
    """Lift a valid F_{kt, 1} certificate explicitly to F_{kappa, 1} (kappa >= kt) using
    2 Q_{ij}^{(kt)} = 2 Q_{ij}^{(kappa)} + ((k - kt)/((1-k)*(1-kt))) ||g_i - g_j - (x_i - x_j)||^2."""
    lift_coeff = (kappa - kt) / ((one - kappa) * (one - kt))
    assert_elem_nonneg(lift_coeff, "lift_coeff < 0")
    dim = N + 2
    x_vec = []
    g_vec = []
    for m in range(N + 1):
        xv = [zero] * dim
        xv[0] = one
        for t in range(m):
            xv[1 + t] = -h
        x_vec.append(xv)
        gv = [zero] * dim
        gv[1 + m] = one
        g_vec.append(gv)

    sos = list(base_sos)
    # Minimizer pairs (*, i) and (i, *): g_i - x_i
    for i in range(N + 1):
        w = lam_star_in[i] + lam_in_star[i]
        if not is_elem_zero(w):
            v = [g_vec[i][t] - x_vec[i][t] for t in range(dim)]
            sos.append((w * lift_coeff, v))
    # Iterate pairs (i, j): (g_i - g_j) - (x_i - x_j)
    for (i, j), w in lam_pair.items():
        if not is_elem_zero(w):
            v = [(g_vec[i][t] - g_vec[j][t]) - (x_vec[i][t] - x_vec[j][t]) for t in range(dim)]
            sos.append((w * lift_coeff, v))
    return sos


def verify_oscillation_branch():
    """Verify Theorem 4 across ALL three oscillation sub-regimes (and h = 0 boundary):
      4a: h in (h_N(kappa), min(h_N(0), 2/(1+kappa))) via exact Q(kappa_tilde) class inclusion
      4b: h in [h_N(0), 2/(1+kappa)) via pure-Fraction mu=0 backward recurrence + class inclusion + LDL^T
      4c: h in [2/(1+kappa), 2] (including h = 1/kappa and kappa*h > 1!) via pure-Fraction 1-step contraction + LDL^T
      plus standalone pure-Fraction Rank-1 N=1 oscillation certificate + h = 0 boundary!"""
    c_4a = 0
    c_4b = 0
    c_4c = 0
    c_n1_r1 = 0

    # --- 4a: Oscillation gap (h_N(kappa), min(h_N(0), 2/(1+kappa))) in exact Q(kappa_tilde) ---
    specs_4a = [
        (1, Fraction(1, 4), Fraction(7, 5)),     # h1(1/4)=4/3=1.333, h1(0)=1.414, 2/(1+k)=1.6
        (1, Fraction(1, 2), Fraction(13, 10)),   # h1(1/2)=1.236, 2/(1+k)=1.333
        (2, Fraction(1, 4), Fraction(145, 100)), # h2(1/4)=1.394, h2(0)=1.5, 2/(1+k)=1.6
        (2, Fraction(1, 2), Fraction(13, 10)),   # h2(1/2)=1.268, 2/(1+k)=1.333
        (2, Fraction(2, 3), Fraction(119, 100)), # h2(2/3)=1.184, 2/(1+k)=1.2
        (3, Fraction(1, 4), Fraction(15, 10)),   # h3(1/4)=1.435, h3(0)=1.560, 2/(1+k)=1.6
        (3, Fraction(1, 2), Fraction(131, 100)), # h3(1/2)=1.286, 2/(1+k)=1.333
        (4, Fraction(1, 4), Fraction(152, 100)), # h4(1/4)=1.463, h4(0)=1.606, 2/(1+k)=1.6
        (4, Fraction(1, 2), Fraction(131, 100)), # h4(1/2)=1.296, 2/(1+k)=1.333
        (5, Fraction(1, 4), Fraction(154, 100)), # h5(1/4)=1.484, h5(0)=1.642, 2/(1+k)=1.6
    ]
    for N, kappa_q, h_q in specs_4a:
        kt, rho_t, zero, one, lo, hi = make_ktilde_field(N, h_q, kappa_q)
        h_alg = AlgElem(h_q, kt.mod, lo, hi)
        r_alg = h_alg - one
        k_alg = AlgElem(kappa_q, kt.mod, lo, hi)
        omkt = one - kt
        A, B, C, D, lstar = build_sc_crossing_multipliers(N, kt, h_alg, r_alg, rho_t, zero, one)
        tau_inv = r_alg ** (-N)
        alpha = (2 * (rho_t ** (-N)) - omkt) / omkt
        lam_star_in = [omkt * h_alg * (rho_t ** (-(i + 1))) for i in range(N)] + [rho_t ** (-N)]
        lam_in_star = [zero] * N + [tau_inv]
        v_term = [one] + [-h_alg] * N + [-one]
        sos_lifted = lift_certificate_to_kappa(
            N, h_alg, kt, k_alg, lam_star_in, lam_in_star, lstar, [(alpha, v_term)], zero, one,
        )
        pep_verify_sc_certificate(
            N, k_alg, h_alg, tau_inv * tau_inv,
            lam_star_in, lam_in_star, lstar, sos_lifted, zero, one,
        )
        c_4a += 1

    # --- 4b: Sub-regime [h_N(0), 2/(1+kappa)) (pure Fraction + exact LDL^T!) ---
    specs_4b = [
        (1, Fraction(1, 10), Fraction(3, 2)),     # h1(0)=1.414 < 1.5 < 2/(1.1)=1.818
        (1, Fraction(1, 4), Fraction(3, 2)),      # h1(0)=1.414 < 1.5 < 1.6
        (2, Fraction(1, 10), Fraction(3, 2)),     # h2(0)=1.5 <= 1.5 < 1.818
        (2, Fraction(1, 10), Fraction(7, 4)),     # 1.5 < 1.75 < 1.818
        (2, Fraction(1, 4), Fraction(31, 20)),    # 1.5 < 1.55 < 1.6
        (3, Fraction(1, 10), Fraction(8, 5)),     # h3(0)=1.560 < 1.6 < 1.818
        (3, Fraction(1, 10), Fraction(7, 4)),     # 1.560 < 1.75 < 1.818
        (4, Fraction(1, 10), Fraction(7, 4)),     # h4(0)=1.606 < 1.75 < 1.818
        (5, Fraction(1, 10), Fraction(7, 4)),     # h5(0)=1.642 < 1.75 < 1.818
    ]
    for N, kappa_q, h_q in specs_4b:
        r_q = h_q - Fraction(1)
        lam_star_in, lam_in_star, lam_pair = build_mu0_oscillation_rational(N, r_q)
        v_term = [Fraction(1)] + [-h_q] * N + [Fraction(-1)]
        sos_lifted = lift_certificate_to_kappa(
            N, h_q, Fraction(0), kappa_q, lam_star_in, lam_in_star, lam_pair,
            [(Fraction(1), v_term)], Fraction(0), Fraction(1),
        )
        tau_inv_sq = Fraction(1) / (r_q ** (2 * N))
        pep_verify_sc_certificate(
            N, kappa_q, h_q, tau_inv_sq, lam_star_in, lam_in_star, lam_pair,
            sos_lifted, Fraction(0), Fraction(1),
        )
        dim = N + 2
        M_rem = [[Fraction(0)] * dim for _ in range(dim)]
        for w, vec in sos_lifted:
            add_outer(M_rem, vec, w)
        exact_ldlt_psd(M_rem)
        c_4b += 1

    # --- 4c: High-step contraction tail [2/(1+kappa), 2] (incl. h = 1/kappa & kappa*h > 1) + h = 0 ---
    tail_specs = {
        Fraction(1, 4): [Fraction(8, 5), Fraction(7, 4), Fraction(2, 1)],
        Fraction(1, 2): [Fraction(4, 3), Fraction(3, 2), Fraction(2, 1)],                 # h=2 has k*h = 1!
        Fraction(2, 3): [Fraction(6, 5), Fraction(3, 2), Fraction(7, 4), Fraction(2, 1)], # h=3/2 is pole 1/k; h=7/4,2 have k*h > 1!
        Fraction(3, 4): [Fraction(8, 7), Fraction(4, 3), Fraction(3, 2), Fraction(2, 1)], # h=4/3 is pole 1/k; h=3/2,2 have k*h > 1!
    }
    for N in [1, 2, 3, 4, 5, 8]:
        for kappa, hs in tail_specs.items():
            omk = Fraction(1) - kappa
            for h in hs:
                assert (1 + kappa) * h >= 2
                r = h - Fraction(1)
                dim = N + 2
                # Coordinate vectors for x_k - g_k
                lam_star_in = [h * (r ** (-(2 * k + 1))) for k in range(N)] + [r ** (-2 * N)]
                lam_in_star = list(lam_star_in)
                lam_pair = {}
                sos_terms = []
                M_rem = [[Fraction(0)] * dim for _ in range(dim)]
                for k in range(N):
                    wk = h * ((1 + kappa) * h - 2) / (omk * (r ** (2 * (k + 1))))
                    assert wk >= 0
                    v = [Fraction(1)] + [-h] * k + [Fraction(-1)] + [Fraction(0)] * (N - k)
                    sos_terms.append((wk, v))
                    add_outer(M_rem, v, wk)
                wN = (1 + kappa) / (omk * (r ** (2 * N)))
                vN = [Fraction(1)] + [-h] * N + [Fraction(-1)]
                sos_terms.append((wN, vN))
                add_outer(M_rem, vN, wN)
                pep_verify_sc_certificate(
                    N, kappa, h, r ** (-2 * N), lam_star_in, lam_in_star, lam_pair,
                    sos_terms, Fraction(0), Fraction(1),
                )
                exact_ldlt_psd(M_rem)
                c_4c += 1

    # Boundary h = 0 (for N = 1..5, kappa = 1/4, 1/2, 3/4)
    for N in [1, 2, 3, 5]:
        for kappa in [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]:
            omk = Fraction(1) - kappa
            dim = N + 2
            lam_star_in = [Fraction(0)] * N + [Fraction(1)]
            lam_in_star = [Fraction(0)] * N + [Fraction(1)]
            vN = [Fraction(1)] + [Fraction(0)] * N + [Fraction(-1)]
            wN = (1 + kappa) / omk
            sos_terms = [(wN, vN)]
            pep_verify_sc_certificate(
                N, kappa, Fraction(0), Fraction(1), lam_star_in, lam_in_star, {},
                sos_terms, Fraction(0), Fraction(1),
            )
            M_rem = [[Fraction(0)] * dim for _ in range(dim)]
            add_outer(M_rem, vN, wN)
            exact_ldlt_psd(M_rem)
            c_4c += 1

    # Standalone pure-Fraction Rank-1 N = 1 oscillation certificate on [h_1(kappa), 2/(1+kappa)]
    for kappa, hs in [
        (Fraction(1, 4), [Fraction(4, 3), Fraction(7, 5), Fraction(3, 2), Fraction(8, 5)]),
        (Fraction(1, 2), [Fraction(5, 4), Fraction(13, 10), Fraction(4, 3)]),
        (Fraction(3, 4), [Fraction(113, 100), Fraction(8, 7)]),
    ]:
        omk = Fraction(1) - kappa
        for h in hs:
            r = h - Fraction(1)
            rho = Fraction(1) - kappa * h
            u0 = h * (omk * h * h + 2 * kappa * h - 2) / (2 * r * r * rho)
            l01 = h * (2 - (1 + kappa) * h) / (2 * r * r * rho)
            l10 = h * (2 - (1 + kappa) * h) / (2 * r * rho * rho)
            w0 = (omk * h + kappa * r * u0) / rho
            w1 = (1 + kappa * u0) / rho
            v1 = (w1 - omk) / kappa - 2 * u0
            alpha = (w1 + kappa * v1) / omk
            assert u0 >= 0 and l01 >= 0 and l10 >= 0 and w0 > 0 and w1 > 0 and v1 > 0 and alpha > 0
            v_term = [Fraction(1), -h, Fraction(-1)]
            pep_verify_sc_certificate(
                1, kappa, h, r ** (-2), [w0, w1], [u0, v1], {(0, 1): l01, (1, 0): l10},
                [(alpha, v_term)], Fraction(0), Fraction(1),
            )
            M_rem = [[Fraction(0)] * 3 for _ in range(3)]
            add_outer(M_rem, v_term, alpha)
            _, D_piv = exact_ldlt_psd(M_rem)
            assert sum(1 for d in D_piv if d > 0) == 1
            c_n1_r1 += 1

    return c_4a, c_4b, c_4c, c_n1_r1


# ---------------------------------------------------------------------------
# Suite 5: Exact Multivariate Polynomial Checks over Q (Zero Floats)
# ---------------------------------------------------------------------------

def verify_symbolic_identities():
    """Exact sparse multivariate polynomial verification over Q of key identities."""
    def mp_add(a, b, scale=Fraction(1)):
        out = dict(a)
        for k, val in b.items():
            nv = out.get(k, Fraction(0)) + scale * val
            if nv == 0:
                out.pop(k, None)
            else:
                out[k] = nv
        return out

    def mp_mul(a, b):
        out = {}
        for k1, v1 in a.items():
            for k2, v2 in b.items():
                k = tuple(x + y for x, y in zip(k1, k2))
                nv = out.get(k, Fraction(0)) + v1 * v2
                if nv == 0:
                    out.pop(k, None)
                else:
                    out[k] = nv
        return out

    def c(val, nvars):
        return {(0,) * nvars: Fraction(val)} if val != 0 else {}

    def var(idx, nvars):
        t = [0] * nvars
        t[idx] = 1
        return {tuple(t): Fraction(1)}

    checks = 0

    # 1. Class-inclusion identity in Q[k, kt, dx, dg] (cleared by (1-k)*(1-kt)):
    #    (1-k)*(1-kt) * [2Q^{(kt)} - 2Q^{(k)}] == (k - kt) * (dg - dx)^2
    K, KT, DX, DG = (var(i, 4) for i in range(4))
    OMK = mp_add(c(1, 4), K, Fraction(-1))
    OMKT = mp_add(c(1, 4), KT, Fraction(-1))
    # Clear denominators: (1-k)*(1-kt)*(2Q^{(kt)} - 2Q^{(k)})
    # = (1-k)*(-dg^2 - kt*dx^2 + 2*kt*dg*dx) - (1-kt)*(-dg^2 - k*dx^2 + 2*k*dg*dx)
    DG2 = mp_mul(DG, DG)
    DX2 = mp_mul(DX, DX)
    DGDX = mp_mul(DG, DX)
    q_kt = mp_add(mp_add(mp_mul(c(-1, 4), DG2), mp_mul(mp_mul(c(-1, 4), KT), DX2)), mp_mul(mp_mul(c(2, 4), KT), DGDX))
    q_k = mp_add(mp_add(mp_mul(c(-1, 4), DG2), mp_mul(mp_mul(c(-1, 4), K), DX2)), mp_mul(mp_mul(c(2, 4), K), DGDX))
    lhs1 = mp_add(mp_mul(OMK, q_kt), mp_mul(OMKT, q_k), Fraction(-1))
    diff_dg_dx = mp_add(DG, DX, Fraction(-1))
    rhs1 = mp_mul(mp_add(K, KT, Fraction(-1)), mp_mul(diff_dg_dx, diff_dg_dx))
    assert mp_add(lhs1, rhs1, Fraction(-1)) == {}
    checks += 1

    # 2. 1-step contraction identity in Q[k, h, x, g] (cleared by (1-k)):
    #    (1-k)*[(h-1)^2 x^2 - (x - h g)^2] == h*(h-1)*2*(g - k x)*(x - g) + h*((1+k)h - 2)*(x - g)^2
    K, H, X, G = (var(i, 4) for i in range(4))
    OMK = mp_add(c(1, 4), K, Fraction(-1))
    HM1 = mp_add(H, c(-1, 4))
    XMHG = mp_add(X, mp_mul(H, G), Fraction(-1))
    lhs2 = mp_mul(OMK, mp_add(mp_mul(mp_mul(HM1, HM1), mp_mul(X, X)), mp_mul(XMHG, XMHG), Fraction(-1)))
    XMG = mp_add(X, G, Fraction(-1))
    GMKX = mp_add(G, mp_mul(K, X), Fraction(-1))
    term2a = mp_mul(mp_mul(c(2, 4), mp_mul(H, HM1)), mp_mul(GMKX, XMG))
    term2b = mp_mul(mp_mul(H, mp_add(mp_mul(mp_add(c(1, 4), K), H), c(-2, 4))), mp_mul(XMG, XMG))
    assert mp_add(lhs2, mp_add(term2a, term2b), Fraction(-1)) == {}
    checks += 1

    # 3. Strongly convex Terminal Potential identity (Corollary 1) in Q[k, rN, x, g, f] (cleared by k^2*(1-k)):
    #    rN*(2 Q_{*N}) + tau_inv*(2 Q_{N*}) + alpha*(x-g)^2 + tau_inv^2*g^2
    #    == rN*x^2 + 2*((1-k)*(rN-1)/k)*f + ((rN-1)*(rN-(1-k))/k^2)*g^2
    K, RN, X, G, F = (var(i, 5) for i in range(5))
    OMK = mp_add(c(1, 5), K, Fraction(-1))
    K2 = mp_mul(K, K)
    # Multiply entire equation by k^2*(1-k):
    # tau_inv = (rN - omk)/k  => k*tau_inv = rN - omk
    # alpha = (2*rN - omk)/omk => omk*alpha = 2*rN - omk
    KTAU = mp_add(RN, OMK, Fraction(-1))
    # (1-k)*(2 Q_{*N}) = -2*(1-k)*f + 2*g*x - g^2 - k*x^2
    Q_si = mp_add(
        mp_add(mp_mul(mp_mul(c(-2, 5), OMK), F), mp_mul(c(2, 5), mp_mul(G, X))),
        mp_add(mp_mul(c(-1, 5), mp_mul(G, G)), mp_mul(mp_mul(c(-1, 5), K), mp_mul(X, X))),
    )
    # (1-k)*(2 Q_{N*}) = 2*(1-k)*f - g^2 - k*x^2 + 2*k*g*x
    Q_is = mp_add(
        mp_add(mp_mul(mp_mul(c(2, 5), OMK), F), mp_mul(c(-1, 5), mp_mul(G, G))),
        mp_add(mp_mul(mp_mul(c(-1, 5), K), mp_mul(X, X)), mp_mul(mp_mul(c(2, 5), K), mp_mul(G, X))),
    )
    XMG = mp_add(X, G, Fraction(-1))
    lhs3 = mp_add(
        mp_add(mp_mul(K2, mp_mul(RN, Q_si)), mp_mul(K, mp_mul(KTAU, Q_is))),
        mp_add(
            mp_mul(K2, mp_mul(mp_add(mp_mul(c(2, 5), RN), OMK, Fraction(-1)), mp_mul(XMG, XMG))),
            mp_mul(OMK, mp_mul(mp_mul(KTAU, KTAU), mp_mul(G, G))),
        ),
    )
    RNM1 = mp_add(RN, c(-1, 5))
    rhs3 = mp_add(
        mp_add(
            mp_mul(K2, mp_mul(OMK, mp_mul(RN, mp_mul(X, X)))),
            mp_mul(c(2, 5), mp_mul(K, mp_mul(mp_mul(OMK, OMK), mp_mul(RNM1, F)))),
        ),
        mp_mul(OMK, mp_mul(RNM1, mp_mul(KTAU, mp_mul(G, G)))),
    )
    assert mp_add(lhs3, rhs3, Fraction(-1)) == {}
    checks += 1

    # 4. Lemma C2 s_b < 1 algebraic equivalence in Q[k, h, u, v] (cleared by k*r where r = h - 1):
    #    k*r*[(u-1)*(T_b + u) - (T_b - u)*(u/r - 1)] == u * [(1 - rho)*(u - 1) - (1 - r)*(v - 1)]
    K, H, U, V = (var(i, 4) for i in range(4))
    R = mp_add(H, c(-1, 4))
    RHO = mp_add(c(1, 4), mp_mul(K, H), Fraction(-1))
    OMK = mp_add(c(1, 4), K, Fraction(-1))
    # k*T_b = v - (1 - k)
    KTb = mp_add(V, OMK, Fraction(-1))
    KU = mp_mul(K, U)
    lhs4 = mp_add(
        mp_mul(R, mp_mul(mp_add(U, c(-1, 4)), mp_add(KTb, KU))),
        mp_mul(mp_add(KTb, KU, Fraction(-1)), mp_add(U, R, Fraction(-1))),
        Fraction(-1),
    )
    rhs4 = mp_mul(
        U,
        mp_add(
            mp_mul(mp_add(c(1, 4), RHO, Fraction(-1)), mp_add(U, c(-1, 4))),
            mp_mul(mp_add(c(1, 4), R, Fraction(-1)), mp_add(V, c(-1, 4))),
            Fraction(-1),
        ),
    )
    assert mp_add(lhs4, rhs4, Fraction(-1)) == {}
    checks += 1

    # 5. Lemma C2 f-balance identity (Y_m - 1) - (1 + X_m) + 2 == 2*(T - 1)/(u^2 - 1) in Q[T, u]
    T_v, U_v = (var(i, 2) for i in range(2))
    UM1 = mp_add(U_v, c(-1, 2))
    UP1 = mp_add(U_v, c(1, 2))
    U2M1 = mp_mul(UM1, UP1)
    lhs5 = mp_add(
        mp_add(mp_mul(mp_add(T_v, U_v, Fraction(-1)), UP1), mp_mul(mp_add(T_v, U_v), UM1), Fraction(-1)),
        mp_mul(c(2, 2), U2M1),
    )
    rhs5 = mp_mul(c(2, 2), mp_add(T_v, c(-1, 2)))
    assert mp_add(lhs5, rhs5, Fraction(-1)) == {}
    checks += 1

    # 6. Moreau envelope identity M_{lam F_1}(x) == f_{1,tau}(x) for x >= tau in Q[muF, lam, tau, x]
    #    Cleared by 2*lam*(1 + lam*muF):
    #    F_1(y) = (muF/2)*y^2 + (tau/lam)*y, y = (x - tau)/(1 + lam*muF)
    MUF, LAM, TAU, X = (var(i, 4) for i in range(4))
    D = mp_add(c(1, 4), mp_mul(LAM, MUF))  # 1 + lam*muF
    XMT = mp_add(X, TAU, Fraction(-1))     # x - tau
    # 2*lam*D^2 * M_{lam F_1}(x) = lam*muF*D*XMT^2 + 2*D*tau*XMT + D^2*(x - y)^2 ...
    # Actually 2*lam*D * M = lam*muF*XMT^2/D + 2*tau*XMT + (D*x - XMT)^2 / D
    # Multiply by D: 2*lam*D^2 * M = lam*muF*XMT^2 + 2*D*tau*XMT + (lam*muF*x + tau)^2
    L_MUF = mp_mul(LAM, MUF)
    Z = mp_add(mp_mul(L_MUF, X), TAU)  # D*x - (x - tau) = lam*muF*x + tau
    lhs6 = mp_add(
        mp_add(mp_mul(L_MUF, mp_mul(XMT, XMT)), mp_mul(c(2, 4), mp_mul(D, mp_mul(TAU, XMT)))),
        mp_mul(Z, Z),
    )
    # f_{1,tau}(x) = (mu/(2))*x^2 + (L - mu)*tau*x - ((L - mu)/2)*tau^2
    # where L = 1/lam, mu = muF/D, L - mu = 1/(lam*D)
    # So 2*lam*D * f_{1,tau}(x) = lam*muF*x^2 + 2*tau*x - tau^2
    rhs6 = mp_mul(
        D,
        mp_add(
            mp_add(mp_mul(L_MUF, mp_mul(X, X)), mp_mul(c(2, 4), mp_mul(TAU, X))),
            mp_mul(c(-1, 4), mp_mul(TAU, TAU)),
        ),
    )
    assert mp_add(lhs6, rhs6, Fraction(-1)) == {}
    checks += 1

    return checks


# ---------------------------------------------------------------------------
# Suite 6: Primal 1D Extremizers (All (N+2)(N+1) Strongly-Convex Slacks + Branch Dominance)
# ---------------------------------------------------------------------------

def conj3_progress_value(N, kappa, h):
    """Exact progress-branch value phi_N(kappa, h) in Fraction (0 at removable pole h = 1/kappa)."""
    rho = Fraction(1) - kappa * h
    if rho == 0:
        return Fraction(0)
    return kappa / ((kappa - 1) + (rho ** (-N)))


def verify_1d_sc_interpolation_and_attainment(xs, gs, fs, kappa, h, expected_ratio_sq):
    """Verify exact (kappa, 1)-smooth strongly convex interpolation across ALL ordered pairs
    in {0..N, *} (including minimizer x_* = 0, g_* = 0, f_* = 0), exact GD dynamics,
    and exact attainment |g_N|^2 / |x_0|^2 == expected_ratio_sq."""
    N = len(xs) - 1
    omk = Fraction(1) - kappa
    assert xs[0] != 0
    for k in range(N):
        assert xs[k + 1] == xs[k] - h * gs[k]
    pts = [(xs[k], gs[k], fs[k]) for k in range(N + 1)] + [(Fraction(0), Fraction(0), Fraction(0))]
    for i in range(len(pts)):
        xi, gi, fi = pts[i]
        for j in range(len(pts)):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = xi - xj
            dg = gi - gj
            two_q = 2 * (fi - fj) - 2 * gj * dx - (dg * dg) / omk - (kappa * dx * dx) / omk + (2 * kappa * dg * dx) / omk
            assert two_q >= 0, f"SC interpolation violation 2 Q_{i},{j} = {two_q}"
    ratio_sq = (gs[N] * gs[N]) / (xs[0] * xs[0])
    assert ratio_sq == expected_ratio_sq, f"Attainment mismatch: {ratio_sq} != {expected_ratio_sq}"


def verify_primal_witnesses():
    """Verify exact 1D strongly-convex Huber f_{1,tau} (progress branch) and Quadratic f_2
    (oscillation branch, including h = 1/kappa and kappa*h > 1), explicitly asserting branch
    dominance and all (N+2)(N+1) interpolation slacks including minimizer slacks."""
    checked = 0
    kappas = [Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(2, 3), Fraction(3, 4)]
    for N in [1, 2, 3, 4, 5, 8]:
        for kappa in kappas:
            omk = Fraction(1) - kappa
            # Progress-branch rational test stepsizes strictly satisfying h <= h_N(kappa)
            for h in [Fraction(0), Fraction(1, 2), Fraction(1, 1)]:
                tau = conj3_progress_value(N, kappa, h)
                osc = abs(Fraction(1) - h) ** N
                assert tau >= osc, f"Progress dominance failed at N={N}, k={kappa}, h={h}"
                # Run GD from x_0 = 1 on f_{1,tau}: for x >= tau, g = k*x + (1-k)*tau
                xs = [Fraction(1)]
                gs = []
                fs = []
                for step in range(N + 1):
                    xk = xs[-1]
                    assert xk >= tau, f"Iterate left outer zone: x_{step}={xk} < tau={tau}"
                    gk = kappa * xk + omk * tau
                    fk = kappa * xk * xk / 2 + omk * tau * xk - omk * tau * tau / 2
                    gs.append(gk)
                    fs.append(fk)
                    if step < N:
                        xs.append(xk - h * gk)
                assert xs[N] == tau and gs[N] == tau
                verify_1d_sc_interpolation_and_attainment(xs, gs, fs, kappa, h, tau * tau)
                checked += 1

            # Oscillation-branch rational test stepsizes strictly satisfying h >= h_N(kappa),
            # including 2/(1+k), pole 1/k (when k >= 1/2), k*h > 1, and h = 2!
            osc_hs = [Fraction(2) / (1 + kappa), Fraction(2, 1)]
            if kappa >= Fraction(1, 2) and Fraction(1) / kappa < 2:
                osc_hs.append(Fraction(1) / kappa)
            if kappa > Fraction(1, 2):
                osc_hs.append((Fraction(1) / kappa + Fraction(2)) / 2)
            for h in osc_hs:
                prog = conj3_progress_value(N, kappa, h)
                osc = abs(Fraction(1) - h) ** N
                assert osc >= prog, f"Oscillation dominance failed at N={N}, k={kappa}, h={h}"
                xs = [(Fraction(1) - h) ** step for step in range(N + 1)]
                gs = list(xs)
                fs = [x * x / 2 for x in xs]
                verify_1d_sc_interpolation_and_attainment(xs, gs, fs, kappa, h, osc * osc)
                checked += 1
    return checked


# ---------------------------------------------------------------------------
# Suite 7: Mandatory AST Zero-Float Self-Audit & Host-Path / JSON Hygiene Audit
# ---------------------------------------------------------------------------

def ast_zero_float_self_audit(script_path):
    """Fail if verify.py contains any float literal, float() call, or banned import."""
    src = script_path.read_text(encoding="latin-1" if str(script_path).endswith(".pdf") else "utf-8")
    tree = ast.parse(src)
    banned_imports = {"math", "cmath", "numpy", "scipy", "cvxpy", "sympy", "mpmath", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Forbidden float literal at line {node.lineno}: {node.value}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError(f"Forbidden float() call at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_imports:
                    raise AssertionError(f"Forbidden import '{alias.name}' at line {node.lineno}")
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in banned_imports:
                raise AssertionError(f"Forbidden from-import '{node.module}' at line {node.lineno}")


def host_path_and_json_audit(directory):
    """Ensure zero literal host-path strings in all deliverables and valid prior-art.json."""
    forbidden = ["/" + "Users/", "/" + "home/"]
    for fname in ["verify.py", "proof.pdf", "prior-art.json"]:
        fpath = directory / fname
        if not fpath.exists():
            continue
        txt = fpath.read_text(encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8")
        for pat in forbidden:
            assert pat not in txt, f"Forbidden host-path substring found in {fname}"
    pa = directory / "prior-art.json"
    if pa.exists():
        data = json.loads(pa.read_text(encoding="latin-1" if str(pa).endswith(".pdf") else "utf-8"))
        assert data.get("no_exact_duplicate_found_in_searched_sources") is True


def main():
    here = Path(__file__).resolve().parent
    ast_zero_float_self_audit(Path(__file__).resolve())
    c1 = verify_short_step_consecutive()
    c2 = verify_crossing_point()
    c3 = verify_full_progress_branch()
    c4a, c4b, c4c, c_n1 = verify_oscillation_branch()
    c5 = verify_symbolic_identities()
    c6 = verify_primal_witnesses()
    host_path_and_json_audit(here)
    print("PASS: AST zero-float self-audit clean")
    print(f"PASS: Short-step consecutive rho-path-Laplacian (0 < h <= h_1(k)): {c1} pure-Fraction LDL^T cases verified")
    print(f"PASS: Exact crossing point h = h_N(k) in Q(r_N(k)): {c2} Rank-1 zero-remainder cases verified")
    print(f"PASS: Full progress branch (0 < h <= h_N(k)) via constant-rho virtual blend in Q(r_*): {c3} Graph-Laplacian cases verified")
    print(f"PASS: Full oscillation branch (h_N(k) <= h <= 2): {c4a} exact Q(k_tilde) gap cases + {c4b} pure-Fraction mu=0-lifted LDL^T cases + {c4c} pure-Fraction 1-step tail/boundary LDL^T cases (incl. h=1/k & k*h>1) + {c_n1} standalone N=1 pure-Fraction Rank-1 LDL^T cases verified")
    print(f"PASS: Exact multivariate Q[...] symbolic identities (class inclusion, 1-step contraction, Terminal Potential, Lemma C2, Moreau envelope): {c5} identities verified")
    print(f"PASS: Primal 1D strongly-convex Huber & Quadratic witnesses (branch dominance & all (N+2)(N+1) slacks incl. minimizer): {c6} cases verified")
    print("PASS: Host-path & JSON hygiene audit clean")


if __name__ == "__main__":
    main()
