#!/usr/bin/env python3
"""
Exact-rational standalone verifier for the complete resolution of
Benjamin Grimmer (SIOPT 2024; arXiv:2307.06324v5), Section 3.3 Conjecture
on length-2 and length-3 straightforward stepsize patterns.

Pure Python standard library (fractions.Fraction and exact integers only).
Zero floating-point or complex arithmetic. Zero assert statements (-O safe).
"""

from fractions import Fraction
import itertools


def require(cond, msg="Verification check failed"):
    """-O-safe runtime check (never stripped by python3 -O)."""
    if not cond:
        raise RuntimeError(msg)


# =============================================================================
# 1. Exact Multivariate Polynomial Ring Q[x_0, ..., x_{k-1}] over Fraction
# =============================================================================

class Poly:
    """Exact multivariate polynomial over Q with fixed variable tuple `vars`."""

    __slots__ = ("vars", "terms")

    def __init__(self, vars_tuple, terms=None):
        self.vars = tuple(vars_tuple)
        clean = {}
        if terms:
            for exp, coeff in terms.items():
                c = coeff if isinstance(coeff, Fraction) else Fraction(coeff)
                if c != 0:
                    clean[tuple(exp)] = c
        self.terms = clean

    @classmethod
    def const(cls, vars_tuple, value):
        z = (0,) * len(vars_tuple)
        return cls(vars_tuple, {z: Fraction(value)})

    @classmethod
    def var(cls, vars_tuple, name):
        idx = vars_tuple.index(name)
        exp = tuple(1 if i == idx else 0 for i in range(len(vars_tuple)))
        return cls(vars_tuple, {exp: Fraction(1)})

    def is_zero(self):
        return len(self.terms) == 0

    def _coerce(self, other):
        if isinstance(other, Poly):
            if other.vars != self.vars:
                raise ValueError("Variable mismatch")
            return other
        return Poly.const(self.vars, other)

    def __neg__(self):
        return Poly(self.vars, {e: -c for e, c in self.terms.items()})

    def __add__(self, other):
        o = self._coerce(other)
        res = dict(self.terms)
        for e, c in o.terms.items():
            res[e] = res.get(e, Fraction(0)) + c
        return Poly(self.vars, res)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = self._coerce(other)
        res = dict(self.terms)
        for e, c in o.terms.items():
            res[e] = res.get(e, Fraction(0)) - c
        return Poly(self.vars, res)

    def __rsub__(self, other):
        return self._coerce(other).__sub__(self)

    def __mul__(self, other):
        o = self._coerce(other)
        res = {}
        for e1, c1 in self.terms.items():
            for e2, c2 in o.terms.items():
                e = tuple(a + b for a, b in zip(e1, e2))
                res[e] = res.get(e, Fraction(0)) + c1 * c2
        return Poly(self.vars, res)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __pow__(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("Exponent must be a nonnegative integer")
        result = Poly.const(self.vars, 1)
        base = self
        exp = n
        while exp > 0:
            if exp & 1:
                result = result * base
            base = base * base
            exp >>= 1
        return result

    def __eq__(self, other):
        o = self._coerce(other)
        return self.terms == o.terms

    def eval_at(self, mapping):
        total = Fraction(0)
        vals = [Fraction(mapping[v]) for v in self.vars]
        for exp, coeff in self.terms.items():
            term = coeff
            for val, p in zip(vals, exp):
                if p:
                    term *= val ** p
            total += term
        return total

    def subs(self, mapping):
        """Substitute variables with Poly/Fraction values in the same ring."""
        res = Poly.const(self.vars, 0)
        sub_polys = [
            self._coerce(mapping[v]) if v in mapping else Poly.var(self.vars, v)
            for v in self.vars
        ]
        for exp, coeff in self.terms.items():
            term = Poly.const(self.vars, coeff)
            for sp_val, p in zip(sub_polys, exp):
                if p:
                    term = term * (sp_val ** p)
            res = res + term
        return res

    def degree(self, var_idx=0):
        if not self.terms:
            return -1
        return max(e[var_idx] for e in self.terms)

    def uni_coeffs(self):
        """For 1-variable Poly, return [c_0, c_1, ..., c_d] of Fraction."""
        if len(self.vars) != 1:
            raise ValueError("uni_coeffs requires a 1-variable Poly")
        if not self.terms:
            return [Fraction(0)]
        d = self.degree(0)
        return [self.terms.get((k,), Fraction(0)) for k in range(d + 1)]


# =============================================================================
# 2. Exact Linear Algebra over Fraction and Poly
# =============================================================================

def mat_zero(n, m, zero):
    return [[zero for _ in range(m)] for _ in range(n)]


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(scalar, A):
    return [[scalar * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_mul(A, B, zero):
    r, k, c = len(A), len(B), len(B[0])
    out = mat_zero(r, c, zero)
    for i in range(r):
        for j in range(c):
            s = zero
            for t in range(k):
                s = s + A[i][t] * B[t][j]
            out[i][j] = s
    return out


def mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_vec(A, v, zero):
    out = []
    for row in A:
        s = zero
        for a, x in zip(row, v):
            s = s + a * x
        out.append(s)
    return out


def vec_dot(u, v, zero):
    s = zero
    for a, b in zip(u, v):
        s = s + a * b
    return s


def det_exact(M, zero, one):
    """Exact determinant via cofactor expansion (small matrices n <= 5)."""
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if n == 3:
        return (
            M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
        )
    total = zero
    for col in range(n):
        entry = M[0][col]
        if isinstance(entry, Poly):
            if entry.is_zero():
                continue
        elif entry == 0:
            continue
        sub = [
            [M[r][c] for c in range(n) if c != col]
            for r in range(1, n)
        ]
        cof = det_exact(sub, zero, one)
        if col % 2 == 0:
            total = total + entry * cof
        else:
            total = total - entry * cof
    return total


def ldlt_fraction(A):
    """
    Exact rational LDL^T decomposition of symmetric matrix A over Fraction.
    Supports exact zero pivots (when the remaining column below the zero pivot
    is identically zero, certifying PSD with rank drop).
    Returns (L, d) where L is unit lower triangular and L * diag(d) * L^T == A.
    """
    n = len(A)
    for i in range(n):
        for j in range(n):
            require(A[i][j] == A[j][i], f"Matrix not symmetric at ({i},{j})")
    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    d = [Fraction(0) for _ in range(n)]
    W = [[Fraction(A[i][j]) for j in range(n)] for i in range(n)]
    for k in range(n):
        piv = W[k][k]
        d[k] = piv
        if piv == 0:
            for i in range(k + 1, n):
                if W[i][k] != 0:
                    raise RuntimeError(f"Zero pivot with nonzero off-diagonal at k={k}, i={i}: {W[i][k]}")
            continue
        for i in range(k + 1, n):
            L[i][k] = W[i][k] / piv
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                W[i][j] = W[i][j] - L[i][k] * L[j][k] * piv
    for i in range(n):
        for j in range(n):
            s = Fraction(0)
            for k in range(n):
                s += L[i][k] * d[k] * L[j][k]
            require(s == A[i][j], f"LDL^T reconstruction mismatch at ({i},{j})")
    return L, d


def inv_fraction(A):
    """Exact Gauss-Jordan matrix inverse over Fraction."""
    n = len(A)
    aug = [
        [Fraction(A[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv_row = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv_row = r
                break
        require(piv_row is not None, "Matrix is singular")
        aug[col], aug[piv_row] = aug[piv_row], aug[col]
        piv = aug[col][col]
        aug[col] = [x / piv for x in aug[col]]
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac != 0:
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


# =============================================================================
# 3. Raw PEP Matrix Builder Q_{i,j}(h) (Basis: [x_0 - x_*, g_0, ..., g_t])
# =============================================================================

def build_Q_pair(h, i, j, zero, one, half):
    """
    Build the exact (t+2) x (t+2) symmetric PEP matrix Q_{i,j}(h) encoding:
        <g_j, x_i - x_j> + (1/2) ||g_i - g_j||^2
    Index -1 denotes the optimum *, and 0..t denote iterates x_0..x_t.
    """
    t = len(h)
    dim = t + 2

    def pos(idx):
        v = [zero] * dim
        if idx >= 0:
            v[0] = one
            for r in range(idx):
                v[r + 1] = -h[r]
        return v

    def grad(idx):
        v = [zero] * dim
        if idx >= 0:
            v[idx + 1] = one
        return v

    xi, xj = pos(i), pos(j)
    gi, gj = grad(i), grad(j)
    dx = [a - b for a, b in zip(xi, xj)]
    dg = [a - b for a, b in zip(gi, gj)]
    Q = mat_zero(dim, dim, zero)
    for r in range(dim):
        for c in range(dim):
            Q[r][c] = half * (gj[r] * dx[c] + dx[r] * gj[c]) + half * (dg[r] * dg[c])
    return Q


def build_Q_table(h, table, zero, one, half):
    dim = len(h) + 2
    Q = mat_zero(dim, dim, zero)
    for (i, j), w in table.items():
        if isinstance(w, Poly):
            if w.is_zero():
                continue
        elif w == 0:
            continue
        Qij = build_Q_pair(h, i, j, zero, one, half)
        for r in range(dim):
            for c in range(dim):
                Q[r][c] = Q[r][c] + w * Qij[r][c]
    return Q


def verify_flow(t, table, target_vec, zero):
    """
    Check sum_{(i,j)} w_{i,j} (e_j - e_i) == target_vec
    indexed by [-1, 0, 1, ..., t] mapped to positions 0, 1, ..., t+1.
    """
    acc = [zero] * (t + 2)
    for (i, j), w in table.items():
        acc[j + 1] = acc[j + 1] + w
        acc[i + 1] = acc[i + 1] - w
    for k in range(t + 2):
        require(acc[k] == target_vec[k], f"Flow mismatch at index {k - 1}: got {acc[k]}, expected {target_vec[k]}")


def lift_master_reduction_rational(h, lam):
    """
    Apply Theorem 2.2 to rational h in Q^t (with S > 0) and nonnegative flow lam on {0..t}^2,
    returning (gam, Delta, Z0, Z_Delta) and verifying all Master Reduction conditions + LDL^T.
    """
    t = len(h)
    dim = t + 2
    S = sum(h, Fraction(0))
    require(S > 0, f"Master Reduction requires S > 0, got {S}")
    for (i, j), w in lam.items():
        require(0 <= i <= t and 0 <= j <= t and i != j, f"Invalid lam index {(i, j)}")
        require(w >= 0, f"Negative lam entry {w} at {(i, j)}")
    target_lam = [Fraction(0)] * dim
    target_lam[1] = Fraction(-1)
    target_lam[t + 1] = Fraction(1)
    verify_flow(t, lam, target_lam, Fraction(0))

    Q_lam = build_Q_table(h, lam, Fraction(0), Fraction(1), Fraction(1, 2))
    for k in range(1, dim):
        require(Q_lam[0][k] == 0 and Q_lam[k][0] == 0, "m_h(lam) != 0")
    M_lam = [row[1:] for row in Q_lam[1:]]
    _, d_M = ldlt_fraction(M_lam)
    require(all(x > 0 for x in d_M), f"M_h(lam) not PD: {d_M}")

    ones = [Fraction(1)] * (t + 1)
    M1 = mat_vec(M_lam, ones, Fraction(0))
    require(vec_dot(ones, M1, Fraction(0)) == S, "1^T M_h(lam) 1 != S")
    c = [Fraction(2) * x for x in M1]
    require(all(x >= 0 for x in c), f"Negative row sum c = {c}")

    gam = {(-1, 0): c[0]}
    for k in range(1, t + 1):
        gam[(-1, k)] = c[k]
        gam[(k, 0)] = c[k]
    target_gam = [Fraction(0)] * dim
    target_gam[0] = -Fraction(2) * S
    target_gam[1] = Fraction(2) * S
    verify_flow(t, gam, target_gam, Fraction(0))

    Q_gam = build_Q_table(h, gam, Fraction(0), Fraction(1), Fraction(1, 2))
    m_gam = [Q_gam[k][0] for k in range(1, dim)]
    for k in range(t + 1):
        require(m_gam[k] == -M1[k], "m_h(gam) != -M_h(lam) 1")
    M_gam = [row[1:] for row in Q_gam[1:]]
    Mg1 = mat_vec(M_gam, ones, Fraction(0))
    require(vec_dot(ones, Mg1, Fraction(0)) == S, "1^T M_h(gam) 1 != S")

    Minv = inv_fraction(M_lam)
    tr_Minv = sum((Minv[i][i] for i in range(t + 1)), Fraction(0))
    B = [[M_gam[i][j] - (Mg1[i] * Mg1[j]) / S for j in range(t + 1)] for i in range(t + 1)]
    tr_B2 = sum((B[i][j] * B[i][j] for i in range(t + 1) for j in range(t + 1)), Fraction(0))
    Delta = min(
        Fraction(1, 2),
        Fraction(1) / (Fraction(2) * S),
        Fraction(1) / (tr_Minv * (Fraction(1) + tr_B2)),
    )
    require(Fraction(0) < Delta <= Fraction(1, 2) and Fraction(2) * S * Delta <= Fraction(1), "Invalid Delta")

    Z0 = [[Fraction(0)] * dim for _ in range(dim)]
    Z_D = [[Fraction(0)] * dim for _ in range(dim)]
    Z0[0][0] = S
    Z_D[0][0] = S
    for i in range(t + 1):
        Z0[0][i + 1] = m_gam[i]
        Z0[i + 1][0] = m_gam[i]
        Z_D[0][i + 1] = m_gam[i]
        Z_D[i + 1][0] = m_gam[i]
        for j in range(t + 1):
            Z0[i + 1][j + 1] = M_lam[i][j]
            Z_D[i + 1][j + 1] = M_lam[i][j] + Delta * M_gam[i][j]

    _, d0 = ldlt_fraction(Z0)
    _, dD = ldlt_fraction(Z_D)
    require(
        sum(1 for x in d0 if x > 0) == t + 1 and sum(1 for x in d0 if x == 0) == 1,
        f"Unexpected Z0 signature: {d0}",
    )
    require(all(x > 0 for x in dD), f"Z(Delta) not PD: {dD}")
    return gam, Delta, Z0, Z_D


# =============================================================================
# 4. Verification of Master Reduction Theorem (Symbolic t=2 + Concrete t=3 & Signed t=2)
# =============================================================================

def verify_master_reduction():
    # 4a. Symbolic verification on the parameterized t = 2 family over Q[h0, h1, th, s, del]
    vnames = ("h0", "h1", "th", "s", "del")
    Z = Poly.const(vnames, 0)
    O = Poly.const(vnames, 1)
    H = Poly.const(vnames, Fraction(1, 2))
    h0 = Poly.var(vnames, "h0")
    h1 = Poly.var(vnames, "h1")
    th = Poly.var(vnames, "th")
    s = Poly.var(vnames, "s")
    dl = Poly.var(vnames, "del")
    S = h0 + h1

    lam = {(0, 1): th + s, (1, 0): s, (1, 2): th, (0, 2): O - th}
    verify_flow(2, lam, [Z, -O, Z, O], Z)
    Q_lam = build_Q_table([h0, h1], lam, Z, O, H)
    for k in range(1, 4):
        require(Q_lam[0][k] == Z and Q_lam[k][0] == Z, "Symbolic m_h(lam) != 0")
    M_lam = [row[1:] for row in Q_lam[1:]]
    ones = [O, O, O]
    M1 = mat_vec(M_lam, ones, Z)
    require(vec_dot(ones, M1, Z) == S, "Symbolic 1^T M_h(lam) 1 != S")

    c = [Fraction(2) * x for x in M1]
    gam = {(-1, 0): c[0], (-1, 1): c[1], (1, 0): c[1], (-1, 2): c[2], (2, 0): c[2]}
    verify_flow(2, gam, [-Fraction(2) * S, Fraction(2) * S, Z, Z], Z)
    Q_gam = build_Q_table([h0, h1], gam, Z, O, H)
    m_gam = [Q_gam[k][0] for k in range(1, 4)]
    for k in range(3):
        require(m_gam[k] == -M1[k], "Symbolic m_h(gam) != -M_h(lam) 1")
    M_gam = [row[1:] for row in Q_gam[1:]]
    Mg1 = mat_vec(M_gam, ones, Z)
    require(vec_dot(ones, Mg1, Z) == S, "Symbolic 1^T M_h(gam) 1 != S")

    Z_del = mat_zero(4, 4, Z)
    Z_del[0][0] = S
    for k in range(3):
        Z_del[0][k + 1] = m_gam[k]
        Z_del[k + 1][0] = m_gam[k]
        for j in range(3):
            Z_del[k + 1][j + 1] = M_lam[k][j] + dl * M_gam[k][j]
    T = [
        [O, Z, Z, Z],
        [O, O, Z, Z],
        [O, Z, O, Z],
        [O, Z, Z, O],
    ]
    lhs = mat_mul(mat_mul(mat_T(T), Z_del, Z), T, Z)
    require(lhs[0][0] == dl * S, "Congruence top-left mismatch")
    for k in range(3):
        require(lhs[0][k + 1] == dl * Mg1[k] and lhs[k + 1][0] == dl * Mg1[k], "Congruence off-diag mismatch")
        for j in range(3):
            require(lhs[k + 1][j + 1] == M_lam[k][j] + dl * M_gam[k][j], "Congruence bottom-right mismatch")

    print("[PASS - EXACT SYMBOLIC] Master Reduction Theorem (Theorem 2.2, parameterized t = 2 family): "
          "flow conservation, m_h(lam)=0, 1^T M_h(lam) 1 = S, m_h(gam)=-M_h(lam)1, "
          "1^T M_h(gam) 1 = S, and block congruence T^T Z(delta) T verified over Q[h0,h1,th,s,del].")

    # 4b. Concrete t = 3 Master Reduction checks + signed t = 2 example h = (-1/4, 1)
    t3_cases = [
        ([Fraction(1), Fraction(1), Fraction(1)], {(0, 1): Fraction(1), (1, 2): Fraction(1), (2, 3): Fraction(1)}),
        ([Fraction(3, 2), Fraction(2), Fraction(3, 2)], {(0, 1): Fraction(1), (1, 2): Fraction(1), (2, 3): Fraction(1)}),
    ]
    for h_vec, lam_vec in t3_cases:
        lift_master_reduction_rational(h_vec, lam_vec)

    # Signed straightforward example h = (-1/4, 1) in S_2 \ S_2^+
    h_signed = [Fraction(-1, 4), Fraction(1)]
    lam_signed = {(0, 1): Fraction(2), (1, 0): Fraction(1), (1, 2): Fraction(1)}
    gam_s, _, _, _ = lift_master_reduction_rational(h_signed, lam_signed)
    # Check exact c = (0, 1/2, 1) and 2M minors = (7/2, 7/4, 7/4)
    require(
        gam_s[(-1, 0)] == Fraction(0) and gam_s[(-1, 1)] == Fraction(1, 2) and gam_s[(-1, 2)] == Fraction(1),
        "Unexpected c for h=(-1/4, 1)",
    )
    Q_s = build_Q_table(h_signed, lam_signed, Fraction(0), Fraction(1), Fraction(1, 2))
    M2_s = mat_scale(Fraction(2), [r[1:] for r in Q_s[1:]])
    require(M2_s[0][0] == Fraction(7, 2), "d1 mismatch for (-1/4, 1)")
    require(det_exact([r[:2] for r in M2_s[:2]], Fraction(0), Fraction(1)) == Fraction(7, 4), "d2 mismatch for (-1/4, 1)")
    require(det_exact(M2_s, Fraction(0), Fraction(1)) == Fraction(7, 4), "d3 mismatch for (-1/4, 1)")

    print("[PASS - FINITE RATIONAL SUITE] Master Reduction Theorem (Theorem 2.2): "
          "concrete t = 3 PD certificates verified at h=(1, 1, 1) and h=(3/2, 2, 3/2), "
          "and signed straightforward pair h=(-1/4, 1) in S_2 \\ S_2^+ certified with 2M minors (7/2, 7/4, 7/4) and c=(0, 1/2, 1).")


# =============================================================================
# 5. Theorem 1: Exact Symbolic Proofs (d1,d2,d3 & c >= 0) & Finite Rational Suite
# =============================================================================

def verify_theorem1_symbolic():
    vnames = ("u", "v")
    Z = Poly.const(vnames, 0)
    O = Poly.const(vnames, 1)
    H = Poly.const(vnames, Fraction(1, 2))
    u = Poly.var(vnames, "u")
    v = Poly.var(vnames, "v")
    h0 = O + u
    h1 = O + v
    ones3 = [O, O, O]

    def scaled_M2_and_c(th_num, th_den, s_num, s_den):
        """
        Return (M2_scaled, c_scaled) where M2_scaled = (th_den*s_den)*(2*M_h(lam))
        and c_scaled = (th_den*s_den)*(2*M_h(lam)*1).
        """
        lam = {
            (0, 1): th_num * s_den + s_num * th_den,
            (1, 0): s_num * th_den,
            (1, 2): th_num * s_den,
            (0, 2): (th_den - th_num) * s_den,
        }
        Q = build_Q_table([h0, h1], lam, Z, O, H)
        M = [row[1:] for row in Q[1:]]
        M2 = mat_scale(Fraction(2), M)
        c_s = mat_vec(M2, ones3, Z)
        return M2, c_s

    # Case 1: th = 1, s = 1
    M2_1, c_1 = scaled_M2_and_c(O, O, O, O)
    require(c_1 == [Z, Fraction(2) * h0 + h1, h1], "Case 1 row sums mismatch")
    require(M2_1[0][0] == O - Fraction(2) * u, "Case 1 d1 mismatch")
    require(det_exact([r[:2] for r in M2_1[:2]], Z, O) == (O - Fraction(2) * u) * (Fraction(2) * u + Fraction(3)), "Case 1 d2 mismatch")
    require(det_exact(M2_1, Z, O) == (O - Fraction(2) * u) * (Fraction(2) * u + Fraction(3) - v ** 2), "Case 1 d3 mismatch")

    # Case 2a: th = 1, s = 0
    M2_2a, c_2a = scaled_M2_and_c(O, O, Z, O)
    require(c_2a == [h0, h0 + h1, h1], "Case 2a row sums mismatch")
    require(M2_2a[0][0] == O, "Case 2a d1 mismatch")
    require(det_exact([r[:2] for r in M2_2a[:2]], Z, O) == Fraction(2) - u ** 2, "Case 2a d2 mismatch")
    require(det_exact(M2_2a, Z, O) == Fraction(2) - u ** 2 - v ** 2, "Case 2a d3 mismatch")
    require(
        u * (Fraction(2) - u ** 2 - v ** 2) == -(u * v ** 2 - u ** 2 - u + O) + (O - u) * ((O + u) ** 2),
        "Case 2a d3 positivity identity mismatch",
    )

    # Case 2b: th = 1, s = (u*v^2 - u^2 - u + 1) / (1 + u)^2
    s_num = u * v ** 2 - u ** 2 - u + O
    s_den = (O + u) ** 2
    require(s_den - s_num == u * (Fraction(2) * u + Fraction(3) - v ** 2), "Case 2b 1-s identity mismatch")
    M2_2b, c_2b = scaled_M2_and_c(O, O, s_num, s_den)
    require(c_2b[0] == h0 * (s_den - s_num), "Case 2b c_0 mismatch")
    require(c_2b[1] == h0 * (s_den + s_num) + h1 * s_den, "Case 2b c_1 mismatch")
    require(c_2b[2] == h1 * s_den, "Case 2b c_2 mismatch")
    d1_num = (O - u ** 2 * v ** 2) + u ** 2 * (Fraction(2) * u + Fraction(3) - v ** 2)
    require(M2_2b[0][0] == d1_num, "Case 2b d1 mismatch")
    require(det_exact([r[:2] for r in M2_2b[:2]], Z, O) == s_den * (Fraction(2) * u + Fraction(3) - u ** 2 * v ** 4), "Case 2b d2 mismatch")
    require(det_exact(M2_2b, Z, O) == (s_den ** 2) * (O - u ** 2 * v ** 2) * (Fraction(2) * u + Fraction(3) - v ** 2), "Case 2b d3 mismatch")

    # Case 3: s = 0, th = (h1*(u^2+1) - u^2 + 1) / (2*h1*u^2 - u^2 + 1)
    D = Fraction(2) * h1 * u ** 2 - u ** 2 + O
    th_num = h1 * (u ** 2 + O) - u ** 2 + O
    require(D == (Fraction(2) * h1 + O - u ** 2) + Fraction(2) * h1 * (u ** 2 - O), "Case 3 D identity mismatch")
    require(th_num == (Fraction(2) * h1 + O - u ** 2) + h1 * (u ** 2 - O), "Case 3 th_num identity mismatch")
    require(D - th_num == h1 * (u ** 2 - O), "Case 3 D-th_num identity mismatch")
    M2_3, c_3 = scaled_M2_and_c(th_num, D, Z, O)
    require(c_3[0] == h0 * D, "Case 3 c_0 mismatch")
    require(c_3[1] == h0 * th_num + h1 * D, "Case 3 c_1 mismatch")
    require(c_3[2] == h0 * (D - th_num) + h1 * D, "Case 3 c_2 mismatch")
    require(M2_3[0][0] == D, "Case 3 d1 mismatch")
    Q3 = Fraction(2) + Fraction(3) * u ** 2 * v - u ** 4 * v
    require(det_exact([r[:2] for r in M2_3[:2]], Z, O) == th_num * Q3, "Case 3 d2 mismatch")
    require(det_exact(M2_3, Z, O) == (D ** 2) * (Fraction(2) * h1 + O - u ** 2) * (O - u ** 2 * v ** 2), "Case 3 d3 mismatch")
    require(Q3 == Fraction(2) * (O - u ** 2 * v ** 2) + u ** 2 * v * (Fraction(2) * v + Fraction(3) - u ** 2), "Case 3 Q3 (v>=0) mismatch")
    require(Fraction(2) - u * (Fraction(3) - u ** 2) == ((u - O) ** 2) * (u + Fraction(2)), "Case 3 Q3 (v<0) mismatch")

    # Global optimality identities for Theorem 1 (Section 3.3, positive + signed):
    require(
        (Fraction(5, 2) - v) ** 2 - (Fraction(2) * v + Fraction(3))
        == Fraction(1, 4) * (O - Fraction(2) * v) * (Fraction(13) - Fraction(2) * v),
        "Theorem 1 optimality Case B2 identity mismatch",
    )
    require(
        Fraction(2) * v * (Fraction(5, 2) - v) - Fraction(2) == (Fraction(2) * v - O) * (Fraction(2) - v),
        "Theorem 1 optimality Case B3 identity mismatch",
    )
    # Signed length-2 bound: for a <= 0, b > 2, write a = -p (p >= 0), b = 2 + q (q > 0):
    # (1 - a)*(b - 1) - 1 = (1 + p)*(1 + q) - 1 = p + q + p*q > 0!
    require((O + u) * (O + v) - O == u + v + u * v, "Signed length-2 quadratic product identity mismatch")

    # 1D counterexample identities (Forward Huber & Backward Huber):
    den_f = Fraction(2) * h1 + O
    f_x2_scaled = u * (u * (h1 + O)) - Fraction(1, 2) * u ** 2
    require(f_x2_scaled - Fraction(1, 2) * (den_f ** 2) == Fraction(1, 2) * den_f * (u ** 2 - den_f), "T1 Forward Huber mismatch")
    den_b = Fraction(2) * h0 + O
    diff_b_scaled = (v ** 2) * den_b - Fraction(1, 2) * (den_b ** 2) - (v ** 2) * (h0 + Fraction(1, 2))
    require(diff_b_scaled == Fraction(1, 2) * den_b * (v ** 2 - den_b), "T1 Backward Huber mismatch")

    print("[PASS - EXACT SYMBOLIC] Theorem 1 (t = 2): all 4 piecewise certificate regimes "
          "(both d1, d2, d3 AND row sums c0, c1, c2 >= 0), full real-domain global optimality identities "
          "(positive + signed), and 1D Huber witness identities verified over Q[u, v].")


def cert_theorem1_point(h0, h1):
    """Build and verify exact rational Master Reduction certificate for any (h0, h1) in R_2."""
    u = h0 - Fraction(1)
    v = h1 - Fraction(1)
    require(h0 > 0 and h1 > 0, "Point not in positive orthant")
    require(u * u < Fraction(2) * h1 + Fraction(1), "Violates forward Huber bound")
    require(v * v < Fraction(2) * h0 + Fraction(1), "Violates backward Huber bound")
    require(abs(u * v) < Fraction(1), "Violates quadratic bound")

    if h0 <= Fraction(1):
        th, s = Fraction(1), Fraction(1)
    elif h0 <= Fraction(2):
        expr = u * v * v - u * u - u + Fraction(1)
        if expr <= 0:
            th, s = Fraction(1), Fraction(0)
        else:
            th = Fraction(1)
            s = expr / ((Fraction(1) + u) ** 2)
    else:
        s = Fraction(0)
        D = Fraction(2) * h1 * u * u - u * u + Fraction(1)
        th = (h1 * (u * u + Fraction(1)) - u * u + Fraction(1)) / D

    require(Fraction(0) <= th <= Fraction(1) and Fraction(0) <= s <= Fraction(1), "Invalid (th, s)")
    lam = {(0, 1): th + s, (1, 0): s, (1, 2): th, (0, 2): Fraction(1) - th}
    return lift_master_reduction_rational([h0, h1], lam)


def verify_theorem1_rational_suite():
    test_points = [
        # Case 1 (h0 <= 1)
        (Fraction(1, 4), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(2)),
        (Fraction(1), Fraction(27, 10)),
        (Fraction(9, 10), Fraction(26, 10)),
        # Case 2a (1 < h0 <= 2, s = 0)
        (Fraction(3, 2), Fraction(1)),
        (Fraction(3, 2), Fraction(1, 4)),
        (Fraction(19, 10), Fraction(1, 2)),
        (Fraction(2), Fraction(1, 5)),
        # Case 2b (1 < h0 <= 2, s in (0, 1))
        (Fraction(3, 2), Fraction(29, 10)),
        (Fraction(3, 2), Fraction(299, 100)),
        (Fraction(3, 2), Fraction(2999, 1000)),
        (Fraction(6, 5), Fraction(28, 10)),
        (Fraction(7, 4), Fraction(23, 10)),
        (Fraction(2), Fraction(19, 10)),
        # Case 3 (h0 > 2) including optimal ray (3 - eta, 3/2)
        (Fraction(21, 10), Fraction(1)),
        (Fraction(5, 2), Fraction(3, 2)),
        (Fraction(29, 10), Fraction(3, 2)),
        (Fraction(299, 100), Fraction(3, 2)),
        (Fraction(2999, 1000), Fraction(3, 2)),
        (Fraction(21, 10), Fraction(1, 4)),
        (Fraction(25, 10), Fraction(13, 10)),
        # Additional points along reversed optimal ray (3/2, 3 - eta)
        (Fraction(3, 2), Fraction(2)),
        (Fraction(3, 2), Fraction(1, 10)),
        (Fraction(1, 10), Fraction(3, 2)),
    ]
    for h0, h1 in test_points:
        cert_theorem1_point(h0, h1)

    print(f"[PASS - FINITE RATIONAL SUITE] Theorem 1 (t = 2): exact rational LDL^T verified "
          f"for Z0 (rank 3, PSD) and Z(Delta) (rank 4, PD) across {len(test_points)} rational points "
          f"spanning all 4 cases of R_2 and both optimal rays (3-eta, 3/2) & (3/2, 3-eta).")


# =============================================================================
# 6. Theorem 2: Exact Symbolic Certificate for (3/2, 5 - eta, 3/2), ALL eta in (0, 5)
# =============================================================================

def verify_theorem2_symbolic_and_suite():
    vnames = ("eta",)
    Z = Poly.const(vnames, 0)
    O = Poly.const(vnames, 1)
    H = Poly.const(vnames, Fraction(1, 2))
    eta = Poly.var(vnames, "eta")

    h = [Poly.const(vnames, Fraction(3, 2)), Fraction(5) - eta, Poly.const(vnames, Fraction(3, 2))]
    S = Fraction(8) - eta

    s = O - Fraction(1, 8) * eta
    lam = {
        (0, 1): O + s,
        (1, 0): s,
        (1, 2): H,
        (1, 3): H,
        (2, 3): H,
    }
    verify_flow(3, lam, [Z, -O, Z, Z, O], Z)
    Q_lam = build_Q_table(h, lam, Z, O, H)
    for k in range(1, 5):
        require(Q_lam[0][k] == Z and Q_lam[k][0] == Z, "Theorem 2 m_h(lam) != 0")
    M_lam = [row[1:] for row in Q_lam[1:]]
    ones = [O, O, O, O]
    M1 = mat_vec(M_lam, ones, Z)
    require(vec_dot(ones, M1, Z) == S, "Theorem 2 1^T M_h(lam) 1 != S")

    c = [Fraction(2) * x for x in M1]
    require(c[0] == Fraction(3, 16) * eta, "Theorem 2 c[0] mismatch")
    require(c[1] == Fraction(8) - Fraction(19, 16) * eta, "Theorem 2 c[1] mismatch")
    require(c[2] == Fraction(4) - Fraction(1, 2) * eta, "Theorem 2 c[2] mismatch")
    require(c[3] == Fraction(4) - Fraction(1, 2) * eta, "Theorem 2 c[3] mismatch")

    gam = {
        (-1, 0): c[0],
        (-1, 1): c[1], (1, 0): c[1],
        (-1, 2): c[2], (2, 0): c[2],
        (-1, 3): c[3], (3, 0): c[3],
    }
    verify_flow(3, gam, [-Fraction(2) * S, Fraction(2) * S, Z, Z, Z], Z)
    Q_gam = build_Q_table(h, gam, Z, O, H)
    m_gam = [Q_gam[k][0] for k in range(1, 5)]
    for k in range(4):
        require(m_gam[k] == -M1[k], "Theorem 2 m_h(gam) != -M_h(lam) 1")
    M_gam = [row[1:] for row in Q_gam[1:]]
    require(vec_dot(ones, mat_vec(M_gam, ones, Z), Z) == S, "Theorem 2 1^T M_h(gam) 1 != S")

    Z0 = mat_zero(5, 5, Z)
    E_gam = mat_zero(5, 5, Z)
    Z0[0][0] = S
    for i in range(4):
        Z0[0][i + 1] = m_gam[i]
        Z0[i + 1][0] = m_gam[i]
        for j in range(4):
            Z0[i + 1][j + 1] = M_lam[i][j]
            E_gam[i + 1][j + 1] = M_gam[i][j]

    # Leading principal minors of Z0(eta)
    require(Z0[0][0] == Fraction(8) - eta, "Z0 minor 1 mismatch")
    require(det_exact([r[:2] for r in Z0[:2]], Z, O) == Fraction(1, 1024) * eta * (Fraction(512) - Fraction(73) * eta), "Z0 minor 2 mismatch")
    require(det_exact([r[:3] for r in Z0[:3]], Z, O) == Fraction(1, 512) * (eta ** 2) * (Fraction(55) - Fraction(8) * eta), "Z0 minor 3 mismatch")

    # Nullspace V and V^T E_gam V
    V = [
        [H, H],
        [H, H],
        [H, H],
        [O, Z],
        [Z, O],
    ]
    ZV = mat_mul(Z0, V, Z)
    for r in range(5):
        for col in range(2):
            require(ZV[r][col] == Z, "Z0 * V != 0")
    VEV = mat_mul(mat_mul(mat_T(V), E_gam, Z), V, Z)
    require(VEV[0][0] == Fraction(1, 8) * (Fraction(8) - eta), "VEV[0,0] mismatch")
    require(VEV[0][1] == Fraction(3, 16) * (Fraction(8) - eta), "VEV[0,1] mismatch")
    require(VEV[1][0] == Fraction(3, 16) * (Fraction(8) - eta), "VEV[1,0] mismatch")
    require(VEV[1][1] == Fraction(1, 2) * (Fraction(8) - eta), "VEV[1,1] mismatch")

    # Explicit rank-3 L(eta) D(eta) L(eta)^T == Z0(eta) over Q[eta] (cleared denominators)
    p0 = Fraction(32) * (Fraction(8) - eta)
    p1 = Fraction(512) - Fraction(73) * eta
    l0 = [p0, -Fraction(3) * eta, -(Fraction(128) - Fraction(19) * eta), -Fraction(8) * (Fraction(8) - eta), -Fraction(8) * (Fraction(8) - eta)]
    l1 = [Z, p1, -(Fraction(128) - Fraction(25) * eta), -Fraction(24) * (Fraction(8) - eta), -Fraction(24) * (Fraction(8) - eta)]
    l2 = [Z, Z, O, -H, -H]
    scale_all = Fraction(1024) * (Fraction(8) - eta) * p1
    w0 = p1
    w1 = eta
    w2 = Fraction(2048) * eta * (Fraction(8) - eta) * (Fraction(55) - Fraction(8) * eta)
    for i in range(5):
        for j in range(5):
            rhs = w0 * l0[i] * l0[j] + w1 * l1[i] * l1[j] + w2 * l2[i] * l2[j]
            require(scale_all * Z0[i][j] == rhs, f"Exact symbolic LDL^T mismatch at ({i},{j})")

    # Exact Mobius-Bernstein positivity of all 5 leading principal minors of Z0 + (eta/2^18)*E_gam
    Delta_poly = Fraction(1, 2 ** 18) * eta
    Z_D = mat_add(Z0, mat_scale(Delta_poly, E_gam))

    t_ring = ("t",)
    t_var = Poly.var(t_ring, "t")
    t_one = Poly.const(t_ring, 1)
    min_mb_coeffs = []
    for k in range(1, 6):
        minor_k = det_exact([r[:k] for r in Z_D[:k]], Z, O)
        coeffs_eta = minor_k.uni_coeffs()
        for r in range(k - 1):
            require(coeffs_eta[r] == 0, f"Expected eta^{k-1} factor in Delta_{k}")
        q_coeffs = coeffs_eta[k - 1:]
        d_k = len(q_coeffs) - 1
        P_t = Poly.const(t_ring, 0)
        for j, qj in enumerate(q_coeffs):
            if qj != 0:
                P_t = P_t + qj * ((Fraction(5) * t_var) ** j) * ((t_one + t_var) ** (d_k - j))
        p_coeffs = P_t.uni_coeffs()
        lcm_den = 1
        for c_frac in p_coeffs:
            a_den, b_den = lcm_den, c_frac.denominator
            x, y = a_den, b_den
            while y:
                x, y = y, x % y
            lcm_den = (a_den // x) * b_den
        int_coeffs = [int(c_frac * lcm_den) for c_frac in p_coeffs]
        require(len(int_coeffs) == d_k + 1, f"Unexpected degree in P_{k}")
        require(all(ic > 0 for ic in int_coeffs), f"Non-positive Mobius-Bernstein coeff in Delta_{k}: {int_coeffs}")
        min_mb_coeffs.append((k, d_k, min(int_coeffs)))

    print("[PASS - EXACT SYMBOLIC] Theorem 2 (t = 3, h = (3/2, 5-eta, 3/2) for ALL eta in (0, 5)): "
          "exact symbolic rank-3 LDL^T of Z0(eta), nullspace V^T E_gam V > 0, and exact "
          "Mobius-Bernstein strict positivity of all 5 leading principal minors of Z0 + (eta/2^18)*E_gam "
          f"verified over Q[eta] (degrees & min int coeffs: {min_mb_coeffs}).")

    eta_vals = [
        Fraction(1, 1000), Fraction(1, 100), Fraction(1, 10), Fraction(1, 4),
        Fraction(1, 2), Fraction(1), Fraction(2), Fraction(3), Fraction(4), Fraction(49, 10),
    ]
    for ev in eta_vals:
        Z0_num = [[Z0[i][j].eval_at({"eta": ev}) for j in range(5)] for i in range(5)]
        ZD_num = [[Z_D[i][j].eval_at({"eta": ev}) for j in range(5)] for i in range(5)]
        _, d0 = ldlt_fraction(Z0_num)
        _, dD = ldlt_fraction(ZD_num)
        require(sum(1 for x in d0 if x > 0) == 3 and sum(1 for x in d0 if x == 0) == 2, f"Z0 rank mismatch at eta={ev}")
        require(all(x > 0 for x in dD), f"Z(Delta) not PD at eta={ev}")

    print(f"[PASS - FINITE RATIONAL SUITE] Theorem 2 (t = 3): exact rational 5x5 LDL^T verified "
          f"for Z0 (rank 3, PSD) and Z(eta/2^18) (rank 5, PD) across {len(eta_vals)} rational values "
          f"of eta in [1/1000, 49/10].")


# =============================================================================
# 7. Theorem 3: Signed Lemma 5.0 + P1-P9 Symbolic + Reconstructed 2D Witnesses
# =============================================================================

def verify_signed_length3_lemma50():
    """Verify Lemma 5.0 (signed & zero-coordinate exclusion for S(h) >= 8) symbolically and on all 6 permutations."""
    # Symbolic identities:
    # With U >= 7 - q_plus, b = U / (2*q_plus + 1):
    #   (1) U - (2*q_plus + 1) >= (7 - q_plus) - (2*q_plus + 1) = 3*(2 - q_plus)
    #   (2) (2*q_plus + 1)^2 * (b*U - b^2*(q_plus + 1/2) - (2*q_plus + 1)/2)
    #       = (2*q_plus + 1) * (U^2 - (2*q_plus + 1)^2) / 2
    r2 = ("U", "qp")
    U_p = Poly.var(r2, "U")
    qp_p = Poly.var(r2, "qp")
    O2 = Poly.const(r2, 1)
    den = Fraction(2) * qp_p + O2
    require((Fraction(7) - qp_p) - den == Fraction(3) * (Fraction(2) - qp_p), "Lemma 5.0 margin identity mismatch")
    # Suffix bound: -U*(2*qp + 1) + U*qp = -U*(qp + 1) <= -U (i.e. -b*(2*qp+1))
    require(-U_p * den + U_p * qp_p == -U_p * (qp_p + O2), "Lemma 5.0 suffix bound identity mismatch")
    # f(x_3) lower bound minus f(x_0) upper bound (scaled by 2 * den^2):
    lhs_scaled = Fraction(2) * (U_p ** 2) * den - (U_p ** 2) * den - (den ** 3)
    require(lhs_scaled == den * (U_p ** 2 - den ** 2), "Lemma 5.0 f(x_3)-f(x_0) identity mismatch")

    # Exhaustive rational trajectory check over all 6 permutations of (H, q, r) for signed & zero cases
    q_grid = [Fraction(-2), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(1), Fraction(7, 5)]
    r_grid = [Fraction(-3), Fraction(-1), Fraction(-1, 4), Fraction(0)]
    count_trajs = 0
    for q in q_grid:
        for r in r_grid:
            if r > q:
                continue
            H = Fraction(8) - q - r
            q_plus = q if q > 0 else Fraction(0)
            for perm in set(itertools.permutations([H, q, r])):
                h = list(perm)
                istar = h.index(H)
                pref = [Fraction(0)]
                for k in range(istar):
                    pref.append(pref[-1] + h[k])
                A = pref[-1]
                P = max(pref)
                B = sum(h[istar + 1:], Fraction(0))
                require(Fraction(0) <= P <= q_plus, "Lemma 5.0 P bound failed")
                require(P + B <= q_plus, "Lemma 5.0 P+B bound failed")
                U = H - Fraction(1) - P + A
                require(U >= Fraction(7) - q_plus, "Lemma 5.0 U bound failed")
                b = U / (Fraction(2) * q_plus + Fraction(1))
                require(b > 0, "Lemma 5.0 b <= 0")

                def grad_phi(x):
                    if x >= Fraction(1):
                        return Fraction(1)
                    if x <= -b:
                        return -b
                    return x

                def val_phi(x):
                    if x >= Fraction(1):
                        return x - Fraction(1, 2)
                    if x <= -b:
                        return -b * x - (b * b) / Fraction(2)
                    return (x * x) / Fraction(2)

                x = Fraction(1) + P
                f0 = val_phi(x)
                require(x >= Fraction(1), "x_0 < 1")
                for k in range(3):
                    g = grad_phi(x)
                    if k <= istar:
                        require(x >= Fraction(1) and g == Fraction(1), f"Prefix left right tail at k={k}")
                    else:
                        require(x <= -b and g == -b, f"Suffix left left tail at k={k}")
                    x = x - h[k] * g
                require(x <= -b, "x_3 left left tail")
                f3 = val_phi(x)
                require(f3 > f0 > Fraction(0), f"Strict f(x_3) > f(x_0) > 0 failed for h={h}")
                count_trajs += 1

    print(f"[PASS - EXACT SYMBOLIC + FINITE SUITE] Lemma 5.0 (signed & zero-coordinate exclusion for S(h) >= 8): "
          f"symbolic phi_{{1,b}} identities verified over Q[U, q_+] and {count_trajs} exact rational 3-step "
          f"trajectories across all 6 permutations of (H, q, r) verified with strict f(x_3) > f(x_0) > 0.")


def verify_concrete_2d_witness_over_radical(h_rat, a2_val, g_spec, f_vals, xstar_spec, fstar_val, label):
    """
    Reconstruct an explicit 5-point 2D witness in Q[a]/(a^2 - a2_val) where a = sqrt(a2_val),
    verifying:
      1. a2_val > 0,
      2. exact GD step equations x_{k+1} = x_k - h_k * g_k for k = 0, 1, 2,
      3. g_* = (0, 0), f_3 == f_0 > f_*,
      4. ALL 20 pairwise Taylor-Hendrickx-Glineur cocoercivity slacks lie in Q and are >= 0.
    """
    require(a2_val > 0, f"{label}: a^2 must be positive, got {a2_val}")
    ra = ("a",)
    Za, Oa = Poly.const(ra, 0), Poly.const(ra, 1)
    a_var = Poly.var(ra, "a")

    def to_qa(c0, c1=Fraction(0)):
        return Poly.const(ra, c0) + Poly.const(ra, c1) * a_var

    def red_qa(p):
        """Reduce polynomial in Q[a] modulo a^2 = a2_val."""
        c0 = Fraction(0)
        c1 = Fraction(0)
        for (ea,), coeff in p.terms.items():
            q_pow, rem = divmod(ea, 2)
            val = coeff * (a2_val ** q_pow)
            if rem == 0:
                c0 += val
            else:
                c1 += val
        return c0, c1

    g = [(to_qa(*pair[0]), to_qa(*pair[1])) for pair in g_spec]
    x = [(Za, Za)]
    for k in range(3):
        x_next = (x[-1][0] - h_rat[k] * g[k][0], x[-1][1] - h_rat[k] * g[k][1])
        x.append(x_next)
    # Verify GD step equations explicitly
    for k in range(3):
        require(x[k + 1][0] == x[k][0] - h_rat[k] * g[k][0], f"{label}: GD x0 step mismatch at k={k}")
        require(x[k + 1][1] == x[k][1] - h_rat[k] * g[k][1], f"{label}: GD x1 step mismatch at k={k}")

    xstar = (to_qa(*xstar_spec[0]), to_qa(*xstar_spec[1]))
    gstar = (Za, Za)
    require(f_vals[3] == f_vals[0] and f_vals[0] > fstar_val, f"{label}: require f_3 == f_0 > f_*")

    pts = [(xstar, gstar, Poly.const(ra, fstar_val))] + [
        (x[k], g[k], Poly.const(ra, f_vals[k])) for k in range(4)
    ]
    min_slack = None
    zero_count = 0
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            xi, gi, fi = pts[i]
            xj, gj, fj = pts[j]
            dx0, dx1 = xi[0] - xj[0], xi[1] - xj[1]
            dg0, dg1 = gi[0] - gj[0], gi[1] - gj[1]
            sl = fi - fj - (gj[0] * dx0 + gj[1] * dx1) - Fraction(1, 2) * (dg0 * dg0 + dg1 * dg1)
            c0, c1 = red_qa(sl)
            require(c1 == 0, f"{label}: unexpected radical term in slack ({i},{j}): {c1}*a")
            require(c0 >= 0, f"{label}: negative THG slack ({i},{j}) = {c0}")
            if c0 == 0:
                zero_count += 1
            if min_slack is None or c0 < min_slack:
                min_slack = c0
    return min_slack, zero_count


def verify_theorem3_symbolic_and_witnesses():
    verify_signed_length3_lemma50()

    vnames = ("u", "v", "w")
    Z = Poly.const(vnames, 0)
    O = Poly.const(vnames, 1)
    u = Poly.var(vnames, "u")
    v = Poly.var(vnames, "v")
    w = Poly.var(vnames, "w")
    h0, h1, h2 = O + u, O + v, O + w

    # -------------------------------------------------------------------------
    # 7a. Genuine symbolic trajectory replays for all seven 1D witnesses (P1-P7)
    # -------------------------------------------------------------------------
    # P1: Middle Huber a = v/(2h0+1), b = 1, x0 = a*(1+h0), x1 = a, x2 = -a*v, x3 = -a*v + h2
    den1 = Fraction(2) * h0 + O
    # Scale coordinates by den1 = 2h0+1:
    x0_p1 = v * (O + h0)
    x1_p1 = x0_p1 - h0 * v
    require(x1_p1 == v, "P1 x1 != a")
    x2_p1 = x1_p1 - h1 * v
    require(x2_p1 == -v * v, "P1 x2 != -a*v")
    x3_p1 = x2_p1 + h2 * den1  # since g2 = -1 (scaled by den1)
    require(-den1 - x3_p1 == v ** 2 - den1 * (h2 + O), "P1 breakpoint check mismatch")
    f0_p1_s = v * x0_p1 - Fraction(1, 2) * (v ** 2)
    f3_p1_s = -den1 * x3_p1 - Fraction(1, 2) * (den1 ** 2)
    require(f3_p1_s - f0_p1_s == Fraction(1, 2) * den1 * (v ** 2 - den1 * (Fraction(2) * h2 + O)), "P1 f3-f0 mismatch")

    # P2: Forward Huber a = 1, b = u/(2(h1+h2)+1), x0 = 1, x1 = -u, x2 = -u + h1*b, x3 = -u + (h1+h2)*b
    den2 = Fraction(2) * (h1 + h2) + O
    x1_p2 = (O - h0) * den2
    require(x1_p2 == -u * den2, "P2 x1 mismatch")
    x2_p2 = x1_p2 + h1 * u
    x3_p2 = x2_p2 + h2 * u
    require(-u - x3_p2 == u * (h1 + h2), "P2 breakpoint -b - x3 mismatch")
    f3_p2_s = -u * x3_p2 - Fraction(1, 2) * (u ** 2)
    require(f3_p2_s - Fraction(1, 2) * (den2 ** 2) == Fraction(1, 2) * den2 * (u ** 2 - den2), "P2 f3-f0 mismatch")

    # P3: Backward Huber b = 1, a = w/(2(h0+h1)+1), x0 = a*(1+h0+h1), x1 = a*(1+h1), x2 = a, x3 = -a*w
    den3 = Fraction(2) * (h0 + h1) + O
    x0_p3 = w * (O + h0 + h1)
    x1_p3 = x0_p3 - h0 * w
    x2_p3 = x1_p3 - h1 * w
    require(x2_p3 == w, "P3 x2 != a")
    x3_p3 = x2_p3 - h2 * w
    require(x3_p3 == -w * w, "P3 x3 != -a*w")
    require(-den3 - x3_p3 == w ** 2 - den3, "P3 breakpoint mismatch")
    f0_p3_s = w * x0_p3 - Fraction(1, 2) * (w ** 2)
    f3_p3_s = -den3 * x3_p3 - Fraction(1, 2) * (den3 ** 2)
    require(f3_p3_s - f0_p3_s == Fraction(1, 2) * den3 * (w ** 2 - den3), "P3 f3-f0 mismatch")

    # P4: One-sided Huber psi_+, x0 = 1, x1 = -u, x2 = u*v, x3 = u*v - h2
    x0_p4 = O
    x1_p4 = x0_p4 - h0 * O
    x2_p4 = x1_p4 - h1 * x1_p4
    x3_p4 = x2_p4 - h2 * O
    require(x1_p4 == -u and x2_p4 == u * v and x3_p4 - O == u * v - (w + Fraction(2)), "P4 trajectory mismatch")
    require((x3_p4 - Fraction(1, 2)) - Fraction(1, 2) == u * v - (w + Fraction(2)), "P4 f3-f0 mismatch")

    # P5: Shifted one-sided Huber psi_+, x0 = 1 + h0, x1 = 1, x2 = -v, x3 = v*w
    x0_p5 = O + h0
    x1_p5 = x0_p5 - h0 * O
    x2_p5 = x1_p5 - h1 * O
    x3_p5 = x2_p5 - h2 * x2_p5
    require(x1_p5 == O and x2_p5 == -v and x3_p5 == v * w, "P5 trajectory mismatch")
    require((x3_p5 - Fraction(1, 2)) - (x0_p5 - Fraction(1, 2)) == v * w - (u + Fraction(2)), "P5 f3-f0 mismatch")

    # P6: Reflected half-Huber psi_{-, b}, b = u/(h1+1) = u/(v+2), genuine trajectory scaled by den6 = h1 + 1 = v + 2
    den6 = h1 + O
    require(den6 == v + Fraction(2), "P6 den6 mismatch")
    b_p6_s = u  # den6 * b
    x0_p6_s = den6  # den6 * 1
    x1_p6_s = x0_p6_s - h0 * den6  # den6 * (1 - h0) = -u * den6
    require(x1_p6_s == -u * den6 and -b_p6_s - x1_p6_s == u * h1, "P6 x1 breakpoint mismatch")
    # Since x1 < -b, g1 = -b (scaled: -b_p6_s = -u)
    x2_p6_s = x1_p6_s - h1 * (-b_p6_s)
    require(x2_p6_s == -b_p6_s, "P6 x2 != -b")
    # Since x2 = -b, g2 = -b (scaled: -u)
    x3_p6_s = x2_p6_s - h2 * (-b_p6_s)
    require(x3_p6_s == u * w, "P6 x3 != u*w/(v+2)")
    # Since x3 >= 1 > -b when u*w >= v+2, f(x3) = x3^2 / 2; scale f(x3) - f(x0) by den6^2:
    require(
        Fraction(1, 2) * (x3_p6_s ** 2) - Fraction(1, 2) * (den6 ** 2)
        == Fraction(1, 2) * ((u * w) ** 2 - (v + Fraction(2)) ** 2),
        "P6 f3-f0 mismatch",
    )

    # P7: 1D quadratic f(x) = x^2 / 2, genuine trajectory replay x0 = 1
    x0_p7 = O
    x1_p7 = x0_p7 - h0 * x0_p7
    x2_p7 = x1_p7 - h1 * x1_p7
    x3_p7 = x2_p7 - h2 * x2_p7
    require(x1_p7 == -u and x2_p7 == u * v and x3_p7 == -u * v * w, "P7 trajectory mismatch")
    require(Fraction(1, 2) * (x3_p7 ** 2) - Fraction(1, 2) * (x0_p7 ** 2) == Fraction(1, 2) * ((u * v * w) ** 2 - O), "P7 f3-f0 mismatch")

    # -------------------------------------------------------------------------
    # 7b. Verify ALL 20 pairwise cocoercivity slacks of 2D Witness P8 (Lemma 5.1)
    # -------------------------------------------------------------------------
    r4 = ("u", "v", "w", "a")
    Z4, O4 = Poly.const(r4, 0), Poly.const(r4, 1)
    u4, v4, w4, a4 = [Poly.var(r4, n) for n in r4]
    h4 = [O4 + u4, O4 + v4, O4 + w4]
    a2_P8 = Fraction(2) * (u4 + v4 - w4 - Fraction(3))

    def reduce_a2(poly, a2_expr):
        res = Poly.const(r4, 0)
        for exp, coeff in poly.terms.items():
            eu, ev, ew, ea = exp
            q_pow, rem = divmod(ea, 2)
            base_term = Poly(r4, {(eu, ev, ew, rem): coeff})
            if q_pow:
                base_term = base_term * (a2_expr ** q_pow)
            res = res + base_term
        return res

    g8 = [(a4, O4), (Z4, -O4), (Z4, O4), (Z4, O4)]
    x8 = [(Z4, Z4)]
    for k in range(3):
        x8.append((x8[-1][0] - h4[k] * g8[k][0], x8[-1][1] - h4[k] * g8[k][1]))
    f8 = [Z4, -(v4 - w4 - Fraction(2)), w4 + O4, Z4]
    pts8 = [((-(O4 + u4) * a4, -u4), (Z4, Z4), w4 - v4 + Fraction(3, 2))] + [
        (x8[k], g8[k], f8[k]) for k in range(4)
    ]
    q8 = u4 ** 2 + u4 * v4 - u4 * w4 - Fraction(2) * u4 - O4
    require(u4 * a2_P8 == Fraction(2) * (q8 + (O4 - u4)), "P8 a^2 >= 0 identity mismatch")

    expected_P8 = {
        (0, 1): Fraction(2) * q8,
        (0, 2): Z4,
        (0, 3): Z4,
        (0, 4): Z4,
        (1, 0): O4 - u4,
        (1, 2): Z4,
        (1, 3): Fraction(2) * (O4 - u4),
        (1, 4): Fraction(2) * (O4 - u4),
        (2, 0): Z4,
        (2, 1): Fraction(2) * q8,
        (2, 3): Z4,
        (2, 4): Z4,
        (3, 0): v4 - O4,
        (3, 1): Fraction(2) * q8,
        (3, 2): Fraction(2) * (v4 - O4),
        (3, 4): Z4,
        (4, 0): v4 - w4 - Fraction(2),
        (4, 1): Fraction(2) * q8,
        (4, 2): Fraction(2) * (v4 - w4 - Fraction(2)),
        (4, 3): Z4,
    }
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            xi, gi, fi = pts8[i]
            xj, gj, fj = pts8[j]
            dx0, dx1 = xi[0] - xj[0], xi[1] - xj[1]
            dg0, dg1 = gi[0] - gj[0], gi[1] - gj[1]
            slack = fi - fj - (gj[0] * dx0 + gj[1] * dx1) - Fraction(1, 2) * (dg0 * dg0 + dg1 * dg1)
            require(reduce_a2(slack, a2_P8) == expected_P8[(i, j)], f"P8 slack mismatch at ({i},{j})")

    # -------------------------------------------------------------------------
    # 7c. Verify ALL 20 pairwise cocoercivity slacks of 2D Witness P9 (Lemma 5.2)
    # -------------------------------------------------------------------------
    den9 = Fraction(2) * w4 + O4
    c1 = u4 + v4 - Fraction(3) * w4 - O4
    c2 = Fraction(6) * v4 * w4 + v4 - Fraction(2) * u4 - Fraction(12) * w4 - Fraction(7)
    c3 = Fraction(4) * v4 * w4 + v4 - u4 - Fraction(9) * w4 - Fraction(5)
    c4 = Fraction(2) * u4 * w4 - v4 + Fraction(5) * w4 + Fraction(2)
    A9 = Fraction(2) * v4 * w4 - u4 - Fraction(3) * w4 - Fraction(2)
    B9 = u4 * w4 - v4 * w4 - v4 + Fraction(3) * (w4 ** 2) + Fraction(6) * w4 + Fraction(2)

    g9 = [(Z4, O4), (Z4, O4), (-a4, -Fraction(3) * O4), (a4, O4)]
    x9 = [(Z4, Z4)]
    for k in range(3):
        x9.append((x9[-1][0] - h4[k] * g9[k][0], x9[-1][1] - h4[k] * g9[k][1]))
    f9_scaled = [
        Z4,
        -den9 * (O4 + u4),
        Fraction(6) * v4 * w4 + Fraction(2) * v4 - Fraction(2) * u4 * w4 - Fraction(2) * u4 - Fraction(9) * w4 - Fraction(5),
        Z4,
    ]
    pts9_s = [((Z4, -u4 - Fraction(2)), (Z4, Z4), -den9 * (u4 + Fraction(3, 2)))] + [
        (x9[k], g9[k], f9_scaled[k]) for k in range(4)
    ]

    expected_P9_scaled = {
        (0, 1): Z4,
        (0, 2): Z4,
        (0, 3): Z4,
        (0, 4): Z4,
        (1, 0): den9 * (u4 + O4),
        (1, 2): Z4,
        (1, 3): Fraction(4) * den9 * (u4 + O4),
        (1, 4): Z4,
        (2, 0): Z4,
        (2, 1): Z4,
        (2, 3): Z4,
        (2, 4): Z4,
        (3, 0): c2,
        (3, 1): Fraction(2) * c3,
        (3, 2): Fraction(2) * c3,
        (3, 4): Fraction(4) * A9,
        (4, 0): c4,
        (4, 1): Fraction(2) * w4 * c1,
        (4, 2): Fraction(2) * w4 * c1,
        (4, 3): Fraction(4) * B9,
    }
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            xi, gi, fi_s = pts9_s[i]
            xj, gj, fj_s = pts9_s[j]
            dx0, dx1 = xi[0] - xj[0], xi[1] - xj[1]
            dg0, dg1 = gi[0] - gj[0], gi[1] - gj[1]
            quad = (gj[0] * dx0 + gj[1] * dx1) + Fraction(1, 2) * (dg0 * dg0 + dg1 * dg1)
            q_const = Poly.const(r4, 0)
            q_a2 = Poly.const(r4, 0)
            for exp, coeff in quad.terms.items():
                eu, ev, ew, ea = exp
                require(ea in (0, 2), f"Unexpected power of a ({ea}) in P9")
                if ea == 0:
                    q_const = q_const + Poly(r4, {(eu, ev, ew, 0): coeff})
                else:
                    q_a2 = q_a2 + Poly(r4, {(eu, ev, ew, 0): coeff})
            slack_scaled = fi_s - fj_s - den9 * q_const - (Fraction(2) * c1) * q_a2
            require(slack_scaled == expected_P9_scaled[(i, j)], f"P9 slack mismatch at ({i},{j})")

    # -------------------------------------------------------------------------
    # 7d. Verify ALL algebraic elimination identities in Section 5.3
    # -------------------------------------------------------------------------
    require(Fraction(19, 5) > Fraction(19, 10) ** 2, "19/5 bound failed")
    require(Fraction(19, 5) + (Fraction(1) + Fraction(5, 19)) / Fraction(19, 10) + Fraction(10, 19) == Fraction(9009, 1805), "phi(19/5) bound mismatch")
    require(Fraction(9009, 1805) < Fraction(5), "9009/1805 >= 5")
    require(Fraction(41, 10) > Fraction(2) ** 2, "41/10 bound failed")
    require(Fraction(41, 10) ** 2 - Fraction(9) - Fraction(160, 41) - Fraction(3) * (Fraction(1) + Fraction(10, 41)) == Fraction(721, 4100), "psi(41/10) bound mismatch")
    require(Fraction(721, 4100) > 0, "721/4100 <= 0")
    require((Fraction(2) + Fraction(10, 19)) / Fraction(19, 5) == Fraction(240, 361) < Fraction(2, 3), "M upper bound mismatch")
    require((Fraction(5) * Fraction(41, 10) - Fraction(41, 10) ** 2 - Fraction(2)) / (Fraction(41, 10) + Fraction(1)) == Fraction(169, 510) > Fraction(3, 10), "m lower bound mismatch")

    Q78 = O + v + Fraction(2) * u * v - (u ** 2) * v - u * (v ** 2)
    P7_5 = v * (u ** 2) - v * (Fraction(5) - v) * u + O
    require(Q78 + P7_5 == v + Fraction(2) - Fraction(3) * u * v, "Q78 + P7_5 identity mismatch")
    require(P7_5.subs({"u": Fraction(1, 2)}) == Fraction(1, 4) * (v - Fraction(4)) * (Fraction(2) * v - O), "P7_5(1/2, v) mismatch")
    P7_5_at_upper_scaled = v * ((v + Fraction(2)) ** 2) - v * (Fraction(5) - v) * (v + Fraction(2)) * (Fraction(3) * v) + (Fraction(3) * v) ** 2
    require(P7_5_at_upper_scaled == v * (v - Fraction(4)) * (Fraction(3) * (v ** 2) + Fraction(4) * v - O), "P7_5((v+2)/(3v), v) mismatch")

    A9_3 = Fraction(2) * v * w - u - Fraction(3) * w - Fraction(2)
    B9_3 = u * w - v * w - v + Fraction(3) * (w ** 2) + Fraction(6) * w + Fraction(2)
    A9_sub = A9_3.subs({"w": Fraction(5) - v - u})
    B9_sub = B9_3.subs({"w": Fraction(5) - v - u})
    require(A9_sub == -(Fraction(2) * v - Fraction(2)) * u - Fraction(2) * (v ** 2) + Fraction(13) * v - Fraction(17), "Branch A A9 mismatch")
    require(A9_sub.subs({"u": Fraction(1, 2)}) == Fraction(2) * (Fraction(4) - v) * (v - Fraction(2)), "Branch A A9(1/2) mismatch")
    require(B9_sub == Fraction(2) * (u ** 2) + Fraction(6) * u * v - Fraction(31) * u + Fraction(4) * (v ** 2) - Fraction(42) * v + Fraction(107), "Branch A B9 mismatch")
    require(B9_sub.subs({"u": Fraction(1, 2)}) == (Fraction(4) - v) * (Fraction(23) - Fraction(4) * v), "Branch A B9(1/2) mismatch")

    require(
        Fraction(1, 8) * (Fraction(2) * v - Fraction(3)) * (v ** 2 - Fraction(12)) - Fraction(1, 2) - Fraction(2)
        == Fraction(1, 8) * (v - Fraction(4)) * (Fraction(2) * (v ** 2) + Fraction(5) * v - Fraction(4)),
        "Branch B A9(1/2) mismatch",
    )

    ts_vars = ("t", "s")
    t_p = Poly.var(ts_vars, "t")
    s_p = Poly.var(ts_vars, "s")
    u_ts = Fraction(1, 2) - t_p
    v_ts = Fraction(4) + s_p
    d_ts = Fraction(2) * u_ts + Fraction(3)
    num_w = v_ts ** 2 - Fraction(3) * d_ts
    lhs_B9_ts = (
        Fraction(2) * d_ts * (u_ts - v_ts + Fraction(6)) * num_w
        + Fraction(3) * (num_w ** 2)
        + Fraction(4) * (d_ts ** 2) * (Fraction(2) - v_ts)
    )
    rhs_B9_ts = (
        Fraction(8) * t_p * (Fraction(3) * (t_p ** 2) - Fraction(2) * t_p + Fraction(40))
        + s_p * (Fraction(256) + Fraction(176) * t_p + Fraction(40) * (t_p ** 2))
        + (s_p ** 2) * (Fraction(172) + Fraction(50) * t_p + Fraction(4) * (t_p ** 2))
        + (s_p ** 3) * (Fraction(40) + Fraction(4) * t_p)
        + Fraction(3) * (s_p ** 4)
    )
    require(lhs_B9_ts == rhs_B9_ts, "Branch B B9 (t,s)-expansion mismatch")
    require(Fraction(3) * (t_p ** 2) - Fraction(2) * t_p + Fraction(40) == Fraction(3) * ((t_p - Fraction(1, 3)) ** 2) + Fraction(119, 3), "Branch B quadratic SOS mismatch")

    print("[PASS - EXACT SYMBOLIC] Theorem 3 (t = 3): genuine symbolic trajectory replays for P1-P7, "
          "all 20 pairwise cocoercivity slacks of 2D witness P8, all 20 pairwise cocoercivity slacks "
          "of 2D witness P9, and all Section 5.3 algebraic elimination & positive (t, s)-expansion "
          "identities verified over Q.")

    # -------------------------------------------------------------------------
    # 7e. Full 5-point 2D Witness Reconstruction at Concrete Separation Points
    # -------------------------------------------------------------------------
    # Point 1: h = (8/5, 5, 141/100), sum = 801/100 > 8. Satisfies all 7 displayed 1D bounds P1-P7 strictly; P8 refutes it!
    u1, v1, w1 = Fraction(3, 5), Fraction(4), Fraction(41, 100)
    h1_vec = [Fraction(1) + u1, Fraction(1) + v1, Fraction(1) + w1]
    require((Fraction(2) * u1 + Fraction(3)) * (Fraction(2) * w1 + Fraction(3)) > v1 ** 2, "P1 failed at sep1")
    require(u1 ** 2 < Fraction(2) * (v1 + w1) + Fraction(5), "P2 failed at sep1")
    require(w1 ** 2 < Fraction(2) * (u1 + v1) + Fraction(5), "P3 failed at sep1")
    require(u1 * v1 < w1 + Fraction(2), "P4 failed at sep1")
    require(v1 * w1 < u1 + Fraction(2), "P5 failed at sep1")
    require(u1 * w1 < v1 + Fraction(2), "P6 failed at sep1")
    require(u1 * v1 * w1 < Fraction(1), "P7 failed at sep1")
    require(sum(h1_vec, Fraction(0)) == Fraction(801, 100), "Sum check failed at sep1")

    a2_1 = Fraction(2) * (u1 + v1 - w1 - Fraction(3))
    g_spec_1 = [
        ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(0))),   # (a, 1)
        ((Fraction(0), Fraction(0)), (Fraction(-1), Fraction(0))),  # (0, -1)
        ((Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))),   # (0, 1)
        ((Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))),   # (0, 1)
    ]
    f_vals_1 = [Fraction(0), -(v1 - w1 - Fraction(2)), w1 + Fraction(1), Fraction(0)]
    xstar_1 = ((Fraction(0), -(Fraction(1) + u1)), (-u1, Fraction(0)))
    fstar_1 = w1 - v1 + Fraction(3, 2)
    min_sl_1, zcnt_1 = verify_concrete_2d_witness_over_radical(
        h1_vec, a2_1, g_spec_1, f_vals_1, xstar_1, fstar_1, "P8@(8/5,5,141/100)"
    )
    require(min_sl_1 == 0 and zcnt_1 == 9, f"Unexpected P8 slack profile: min={min_sl_1}, zeros={zcnt_1}")

    # Point 2: h = (141/100, 5, 8/5), sum = 801/100 > 8. Satisfies all 7 displayed 1D bounds P1-P7 strictly; P9 refutes it!
    u2, v2, w2 = Fraction(41, 100), Fraction(4), Fraction(3, 5)
    h2_vec = [Fraction(1) + u2, Fraction(1) + v2, Fraction(1) + w2]
    require((Fraction(2) * u2 + Fraction(3)) * (Fraction(2) * w2 + Fraction(3)) > v2 ** 2, "P1 failed at sep2")
    require(u2 ** 2 < Fraction(2) * (v2 + w2) + Fraction(5), "P2 failed at sep2")
    require(w2 ** 2 < Fraction(2) * (u2 + v2) + Fraction(5), "P3 failed at sep2")
    require(u2 * v2 < w2 + Fraction(2), "P4 failed at sep2")
    require(v2 * w2 < u2 + Fraction(2), "P5 failed at sep2")
    require(u2 * w2 < v2 + Fraction(2), "P6 failed at sep2")
    require(u2 * v2 * w2 < Fraction(1), "P7 failed at sep2")

    den9_2 = Fraction(2) * w2 + Fraction(1)
    a2_2 = Fraction(2) * (u2 + v2 - Fraction(3) * w2 - Fraction(1)) / den9_2
    g_spec_2 = [
        ((Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))),    # (0, 1)
        ((Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))),    # (0, 1)
        ((Fraction(0), Fraction(-1)), (Fraction(-3), Fraction(0))),  # (-a, -3)
        ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(0))),    # (a, 1)
    ]
    f2_num = Fraction(6) * v2 * w2 + Fraction(2) * v2 - Fraction(2) * u2 * w2 - Fraction(2) * u2 - Fraction(9) * w2 - Fraction(5)
    f_vals_2 = [Fraction(0), -(u2 + Fraction(1)), f2_num / den9_2, Fraction(0)]
    xstar_2 = ((Fraction(0), Fraction(0)), (-u2 - Fraction(2), Fraction(0)))
    fstar_2 = -u2 - Fraction(3, 2)
    min_sl_2, zcnt_2 = verify_concrete_2d_witness_over_radical(
        h2_vec, a2_2, g_spec_2, f_vals_2, xstar_2, fstar_2, "P9@(141/100,5,8/5)"
    )
    require(min_sl_2 == 0 and zcnt_2 == 10, f"Unexpected P9 slack profile: min={min_sl_2}, zeros={zcnt_2}")

    print("[PASS - FINITE RATIONAL SUITE] Theorem 3 (t = 3): full 5-point 2D witnesses reconstructed over Q[sqrt(a^2)] "
          "(exact GD steps + all 20 THG cocoercivity slacks >= 0 + f_3 = f_0 > f_*) at h=(8/5, 5, 141/100) "
          "[P8: 9 tight slacks, 11 strictly positive] and h=(141/100, 5, 8/5) [P9: 10 tight slacks, 10 strictly positive], "
          "both satisfying all seven displayed 1D bounds P1-P7 strictly with sum 801/100 > 8.")


def main():
    verify_master_reduction()
    verify_theorem1_symbolic()
    verify_theorem1_rational_suite()
    verify_theorem2_symbolic_and_suite()
    verify_theorem3_symbolic_and_witnesses()
    print("\nALL EXACT-RATIONAL SYMBOLIC AND FINITE-SUITE CHECKS PASSED (ZERO FLOATS, -O SAFE).")


if __name__ == "__main__":
    main()
