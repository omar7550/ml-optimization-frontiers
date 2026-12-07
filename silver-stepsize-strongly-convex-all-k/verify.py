#!/usr/bin/env python3
"""
Exact zero-float verifier for:
  "Exact All-Iterate Distance Contraction, Intermediate Objective-Gap Constants,
   Sharp All-Horizon Envelope, and Spike Phase Transition for the Strongly Convex
   Silver Stepsize Schedule"

Verifies in 100% pure Python stdlib (int + fractions.Fraction + exact recursive
quadratic extension tower Q(sqrt(d_1), ..., sqrt(d_m)) with sound rational
interval enclosures):
  1. AST zero-float self-audit (zero float literals, float() calls, or float libs).
  2. Exact multivariate polynomial identities over Q (Distance Block Lemma,
     F_{q,1} comparison-point identities, Transfer Lemma + Schur discriminant,
     all-tau positivity factorizations, and silver-sequence algebraic identities).
  3. Exact full (n+2)x(n+2) PEP Gram-matrix & exact LDL^T PSD verification for:
     - Theorem 1: All-n squared-distance rate delta(n; q) = prod_{i=1}^n (1-q h_i)^2.
     - Theorem 3 Row 1: Exact n = 2^k objective gap (Rank-1 exact LDL^T).
     - Theorem 3 Row 2: Exact n = 2^k + 2^j - 1 objective gap (Rank-1 exact LDL^T).
     - Theorem 3 Row 3: Exact n = 2^k + 2^j objective gap (Case 3A Rank-2 exact
       LDL^T at full PEP level, and Case 3B M > 0 Schur-complement exact LDL^T).
  4. Exact 1D primal witnesses checking GD dynamics, exact attainment, and ALL
     (n+2)(n+1) F_{q,1} interpolation slacks (including all minimizer slacks),
     plus Theorem 4 sharp envelope and kappa_* = rho^2 spike phase transition.
  5. Host-path and prior-art.json hygiene audit.
"""

import ast
import json
from fractions import Fraction
from pathlib import Path


# ---------------------------------------------------------------------------
# Pure int exact floor square root & exact quadratic extension tower over Q
# ---------------------------------------------------------------------------

def isqrt_int(n):
    """Exact integer floor square root using pure int Newton iteration."""
    if n < 0:
        raise ValueError("negative integer square root")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def rat_sqrt_bounds(r, prec_bits=140):
    """Sound exact Fraction interval [lo, hi] containing sqrt(r) for r >= 0."""
    r = Fraction(r)
    if r == 0:
        return Fraction(0), Fraction(0)
    if r < 0:
        raise ValueError("negative radicand")
    scale = 1 << prec_bits
    num = r.numerator * scale * scale
    den = r.denominator
    q_lo = num // den
    q_hi = (num + den - 1) // den
    s_lo = isqrt_int(q_lo)
    s_hi = isqrt_int(q_hi)
    if s_hi * s_hi < q_hi:
        s_hi += 1
    lo = Fraction(s_lo, scale)
    hi = Fraction(s_hi, scale)
    assert lo * lo <= r <= hi * hi
    return lo, hi


def interval_of(x):
    if isinstance(x, (int, Fraction)):
        f = Fraction(x)
        return f, f
    return x.interval()


def is_zero_elem(x):
    if isinstance(x, (int, Fraction)):
        return x == 0
    return x.is_zero()


def is_pos_elem(x):
    lo, hi = interval_of(x)
    if lo > 0:
        return True
    if hi <= 0:
        return False
    raise ValueError(f"Interval too wide to certify sign: [{lo}, {hi}]")


def is_nonneg_elem(x):
    if is_zero_elem(x):
        return True
    return is_pos_elem(x)


class QuadField:
    """Exact quadratic extension base(sqrt(d)) with sound Fraction enclosure."""

    def __init__(self, base_field, d, prec_bits=160):
        self.base = base_field
        self.d = d
        self.depth = 1 if base_field is None else base_field.depth + 1
        d_lo, d_hi = interval_of(d)
        assert d_lo > 0, "QuadField radicand must be strictly positive"
        s_lo, _ = rat_sqrt_bounds(d_lo, prec_bits)
        _, s_hi = rat_sqrt_bounds(d_hi, prec_bits)
        self.sqrt_lo = s_lo
        self.sqrt_hi = s_hi

    def zero(self):
        z = Fraction(0) if self.base is None else self.base.zero()
        return QuadElem(z, z, self)

    def one(self):
        o = Fraction(1) if self.base is None else self.base.one()
        z = Fraction(0) if self.base is None else self.base.zero()
        return QuadElem(o, z, self)

    def lift(self, x):
        if isinstance(x, QuadElem) and x.field is self:
            return x
        z = Fraction(0) if self.base is None else self.base.zero()
        if self.base is None:
            return QuadElem(Fraction(x), z, self)
        return QuadElem(self.base.lift(x), z, self)

    def gen(self):
        z = Fraction(0) if self.base is None else self.base.zero()
        o = Fraction(1) if self.base is None else self.base.one()
        return QuadElem(z, o, self)


class QuadElem:
    """Exact element a + b*sqrt(d) in a QuadField tower over Fraction."""
    __slots__ = ("a", "b", "field")

    def __init__(self, a, b, field):
        self.a = a
        self.b = b
        self.field = field

    def _lift_other(self, other):
        if isinstance(other, QuadElem) and other.field is self.field:
            return other
        return self.field.lift(other)

    def __add__(self, other):
        o = self._lift_other(other)
        return QuadElem(self.a + o.a, self.b + o.b, self.field)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = self._lift_other(other)
        return QuadElem(self.a - o.a, self.b - o.b, self.field)

    def __rsub__(self, other):
        o = self._lift_other(other)
        return QuadElem(o.a - self.a, o.b - self.b, self.field)

    def __neg__(self):
        return QuadElem(-self.a, -self.b, self.field)

    def __mul__(self, other):
        o = self._lift_other(other)
        sb0 = is_zero_elem(self.b)
        ob0 = is_zero_elem(o.b)
        if sb0 and ob0:
            return QuadElem(self.a * o.a, self.b, self.field)
        if sb0:
            return QuadElem(self.a * o.a, self.a * o.b, self.field)
        if ob0:
            return QuadElem(self.a * o.a, self.b * o.a, self.field)
        return QuadElem(
            self.a * o.a + self.b * o.b * self.field.d,
            self.a * o.b + self.b * o.a,
            self.field,
        )

    def __rmul__(self, other):
        return self.__mul__(other)

    def inv(self):
        norm = self.a * self.a - self.b * self.b * self.field.d
        if is_zero_elem(norm):
            raise ZeroDivisionError("Non-invertible element in QuadField")
        norm_inv = Fraction(1) / norm if isinstance(norm, Fraction) else norm.inv()
        return QuadElem(self.a * norm_inv, (-self.b) * norm_inv, self.field)

    def __truediv__(self, other):
        o = self._lift_other(other)
        return self * o.inv()

    def __rtruediv__(self, other):
        o = self._lift_other(other)
        return o * self.inv()

    def __pow__(self, exp):
        if exp == 0:
            return self.field.one()
        if exp < 0:
            return self.inv() ** (-exp)
        res = self.field.one()
        base = self
        while exp > 0:
            if exp & 1:
                res = res * base
            base = base * base
            exp >>= 1
        return res

    def is_zero(self):
        return is_zero_elem(self.a) and is_zero_elem(self.b)

    def interval(self):
        alo, ahi = interval_of(self.a)
        blo, bhi = interval_of(self.b)
        slo, shi = self.field.sqrt_lo, self.field.sqrt_hi
        p1, p2, p3, p4 = blo * slo, blo * shi, bhi * slo, bhi * shi
        return alo + min(p1, p2, p3, p4), ahi + max(p1, p2, p3, p4)


# ---------------------------------------------------------------------------
# Exact LDL^T PSD verification over Fraction or QuadField (zero floats!)
# ---------------------------------------------------------------------------

def exact_ldlt_psd(M, zero, one):
    """Exact LDL^T factorization over Fraction or QuadField (handles zero pivots).
    Asserts symmetry, M == L D L^T exactly, and D[k] >= 0 for all k.
    Returns exact rank (number of strictly positive pivots)."""
    n = len(M)
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            assert is_zero_elem(A[i][j] - A[j][i]), f"Non-symmetric matrix at ({i},{j})"
    L = [[one if i == j else zero for j in range(n)] for i in range(n)]
    D = [zero for _ in range(n)]
    for k in range(n):
        d = A[k][k]
        if is_zero_elem(d):
            for j in range(k + 1, n):
                assert is_zero_elem(A[k][j]), f"Nonzero off-diagonal with zero pivot at ({k},{j})"
            D[k] = zero
            continue
        assert is_pos_elem(d), f"Negative pivot at k={k}"
        D[k] = d
        for i in range(k + 1, n):
            lik = A[i][k] / d
            L[i][k] = lik
            for j in range(i, n):
                A[i][j] = A[i][j] - lik * A[k][j]
                A[j][i] = A[i][j]
    # Exact algebraic reconstruction check L D L^T == M
    for i in range(n):
        for j in range(n):
            s = zero
            for k in range(n):
                s = s + L[i][k] * D[k] * L[j][k]
            assert is_zero_elem(s - M[i][j]), f"LDL^T mismatch at ({i},{j})"
    rank = sum(1 for d in D if not is_zero_elem(d))
    return rank


# ---------------------------------------------------------------------------
# Sparse multivariate polynomial ring Q[x_0, ..., x_{m-1}] over Fraction
# ---------------------------------------------------------------------------

def mp_zero():
    return {}


def mp_const(val, nvars):
    v = Fraction(val)
    return {} if v == 0 else {(0,) * nvars: v}


def mp_var(idx, nvars):
    e = [0] * nvars
    e[idx] = 1
    return {tuple(e): Fraction(1)}


def mp_add(a, b, scale=Fraction(1)):
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) + scale * v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def mp_sub(a, b):
    return mp_add(a, b, Fraction(-1))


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


def mp_pow(a, exp, nvars):
    res = mp_const(1, nvars)
    base = a
    while exp > 0:
        if exp & 1:
            res = mp_mul(res, base)
        base = mp_mul(base, base)
        exp >>= 1
    return res


def verify_symbolic_identities():
    """Verify all core algebraic identities symbolically in Q[vars] (zero floats)."""
    checked = 0

    # --- 1. RHS_prim & Distance Block Lemma in Q[q, s, a, x, g, f] (cleared of denominators) ---
    # Variables: 0:q, 1:s, 2:a, 3:x, 4:g, 5:f
    nv = 6
    Q_, S_, A_, X_, G_, F_ = [mp_var(i, nv) for i in range(nv)]
    C = lambda v: mp_const(v, nv)
    one_m_q = mp_sub(C(1), Q_)
    one_m_qa = mp_sub(C(1), mp_mul(Q_, A_))
    one_p_qs = mp_add(C(1), mp_mul(Q_, S_))
    p_ = mp_sub(X_, G_)
    p2 = mp_mul(p_, p_)

    # Cleared 2(1-q) Q_{m,*} and 2(1-q) Q_{*,m}:
    Qms_21mq = mp_sub(
        mp_sub(mp_mul(mp_mul(C(2), one_m_q), F_), mp_mul(one_m_q, mp_mul(G_, G_))),
        mp_mul(Q_, p2),
    )
    Qsm_21mq = mp_sub(
        mp_sub(
            mp_add(mp_mul(mp_mul(C(-2), one_m_q), F_), mp_mul(mp_mul(C(2), one_m_q), mp_mul(X_, G_))),
            mp_mul(one_m_q, mp_mul(G_, G_)),
        ),
        mp_mul(Q_, p2),
    )

    # Identity A: 2(1-q) * [q s Q_{*,m} + s f + x^2/2 + s(s+1) g^2/2 + q s/(2(1-q)) p^2]
    #          == 2(1-q) * [s(1-q) f + (1+qs)/2 x^2 + s(s+1)/2 g^2]
    lhs_A = mp_add(
        mp_mul(mp_mul(Q_, S_), Qsm_21mq),
        mp_add(
            mp_mul(mp_mul(C(2), one_m_q), mp_mul(S_, F_)),
            mp_add(
                mp_mul(one_m_q, mp_mul(X_, X_)),
                mp_add(
                    mp_mul(one_m_q, mp_mul(mp_mul(S_, mp_add(S_, C(1))), mp_mul(G_, G_))),
                    mp_mul(mp_mul(Q_, S_), p2),
                ),
            ),
        ),
    )
    rhs_A = mp_add(
        mp_mul(mp_mul(C(2), mp_mul(one_m_q, one_m_q)), mp_mul(S_, F_)),
        mp_add(
            mp_mul(one_m_q, mp_mul(one_p_qs, mp_mul(X_, X_))),
            mp_mul(one_m_q, mp_mul(mp_mul(S_, mp_add(S_, C(1))), mp_mul(G_, G_))),
        ),
    )
    assert mp_sub(lhs_A, rhs_A) == {}, "Identity A (RHS_prim simplification) failed"
    checked += 1

    # Identity B: Distance Block Lemma (cleared by 2(1-q)(1-qa)^2):
    # 2(1-q)(1-qa)^2 RHS_prim == (1-q)(1+qs)^2 (x - a g)^2
    #   + (1-qa) c1_num * (2(1-q) Q_{m,*}) + (1-qa) c2_num * (2(1-q) Q_{*,m})
    #   + (a + s) * ((qs + s + 2) - (2qs + q + 1) a) * (g - q x)^2
    c1_num = mp_mul(mp_add(A_, S_), one_p_qs)
    c2_num = mp_add(
        A_,
        mp_add(
            mp_mul(mp_mul(Q_, S_), mp_mul(mp_sub(C(2), Q_), A_)),
            mp_mul(mp_mul(Q_, S_), mp_add(S_, C(1))),
        ),
    )
    x_next = mp_sub(X_, mp_mul(A_, G_))
    g_m_qx = mp_sub(G_, mp_mul(Q_, X_))
    gap_beta = mp_sub(
        mp_add(mp_add(mp_mul(Q_, S_), S_), C(2)),
        mp_mul(mp_add(mp_add(mp_mul(C(2), mp_mul(Q_, S_)), Q_), C(1)), A_),
    )
    lhs_B = mp_mul(mp_pow(one_m_qa, 2, nv), rhs_A)
    rhs_B = mp_add(
        mp_mul(one_m_q, mp_mul(mp_pow(one_p_qs, 2, nv), mp_mul(x_next, x_next))),
        mp_add(
            mp_mul(one_m_qa, mp_mul(c1_num, Qms_21mq)),
            mp_add(
                mp_mul(one_m_qa, mp_mul(c2_num, Qsm_21mq)),
                mp_mul(mp_mul(mp_add(A_, S_), gap_beta), mp_mul(g_m_qx, g_m_qx)),
            ),
        ),
    )
    assert mp_sub(lhs_B, rhs_B) == {}, "Identity B (Distance Block Lemma) failed"
    checked += 1

    # --- 2. Identity C: Comparison-point identities Q_{v,j} and Q_{i,v} in Q[q, b, xm, gm, fm, xj, gj, fj] ---
    nv2 = 8
    q2, b2, xm, gm, fm, xj, gj, fj = [mp_var(i, nv2) for i in range(nv2)]
    C2 = lambda v: mp_const(v, nv2)
    omq2 = mp_sub(C2(1), q2)
    omb2 = mp_sub(C2(1), b2)
    pm = mp_sub(xm, gm)
    pj = mp_sub(xj, gj)

    def Q_21mq(x1, g1, f1, x2, g2, f2):
        dx = mp_sub(x1, x2)
        dg = mp_sub(g1, g2)
        t1 = mp_mul(mp_mul(C2(2), omq2), mp_sub(mp_sub(f1, f2), mp_mul(g2, dx)))
        t2 = mp_mul(dg, dg)
        t3 = mp_mul(q2, mp_mul(dx, dx))
        t4 = mp_mul(mp_mul(C2(2), q2), mp_mul(dg, dx))
        return mp_add(mp_sub(mp_sub(t1, t2), t3), t4)

    z_p = mp_zero()
    Qmj = Q_21mq(xm, gm, fm, xj, gj, fj)
    Qsj = Q_21mq(z_p, z_p, z_p, xj, gj, fj)
    Qms2 = Q_21mq(xm, gm, fm, z_p, z_p, z_p)
    v_pt = mp_mul(omb2, pm)
    # 2(1-q) f_v = (1-b) * (2(1-q) Q_{m,*}) + q(1-b)^2 p^2
    fv_21mq = mp_add(mp_mul(omb2, Qms2), mp_mul(q2, mp_mul(mp_mul(omb2, omb2), mp_mul(pm, pm))))
    # 2(1-q) Q_{v,j} = 2(1-q) f_v - 2(1-q) f_j - 2(1-q) g_j (v - x_j) - g_j^2 - q (v-x_j)^2 + 2 q (-g_j)(v-x_j)
    dx_vj = mp_sub(v_pt, xj)
    Qvj = mp_add(
        mp_sub(
            mp_sub(
                mp_sub(mp_sub(fv_21mq, mp_mul(mp_mul(C2(2), omq2), fj)), mp_mul(mp_mul(C2(2), omq2), mp_mul(gj, dx_vj))),
                mp_mul(gj, gj),
            ),
            mp_mul(q2, mp_mul(dx_vj, dx_vj)),
        ),
        mp_mul(mp_mul(C2(-2), q2), mp_mul(gj, dx_vj)),
    )
    combo_vj = mp_add(mp_mul(omb2, Qmj), mp_mul(b2, Qsj))
    assert mp_sub(Qvj, combo_vj) == {}, "Identity C1 (Q_{v,j} == (1-b)Q_{m,j} + b Q_{*,j}) failed"
    checked += 1

    # Identity C2: 2(1-q) Q_{j, v} == 2(1-q) Q_{j, *} - (1-b) * (2(1-q) Q_{m,*})
    #                                 + 2 q (1-b) p * p_j - 2 q (1-b)^2 p^2
    dx_jv = mp_sub(xj, v_pt)
    Qjv = mp_add(
        mp_sub(
            mp_sub(
                mp_sub(mp_mul(mp_mul(C2(2), omq2), fj), fv_21mq),
                mp_mul(gj, gj),
            ),
            mp_mul(q2, mp_mul(dx_jv, dx_jv)),
        ),
        mp_mul(mp_mul(C2(2), q2), mp_mul(gj, dx_jv)),
    )
    Qjs = Q_21mq(xj, gj, fj, z_p, z_p, z_p)
    rhs_C2 = mp_sub(
        mp_add(
            mp_sub(Qjs, mp_mul(omb2, Qms2)),
            mp_mul(mp_mul(C2(2), mp_mul(q2, omb2)), mp_mul(pm, pj)),
        ),
        mp_mul(mp_mul(C2(2), mp_mul(q2, mp_mul(omb2, omb2))), mp_mul(pm, pm)),
    )
    assert mp_sub(Qjv, rhs_C2) == {}, "Identity C2 (Q_{i',v} Schur cross-term) failed"
    checked += 1

    # --- 3. Identity D: Transfer Lemma residual & Schur discriminant in Q[q, w, tau, P] ---
    # Check 2*(1-q)*Ap(b) = A2*b^2 + A1*b + A0 directly in Q[q, s, a, tau, b, p, g, f] (cleared by (s+1)^2)!
    nv3 = 7  # 0:q, 1:s, 2:a, 3:tau, 4:b, 5:p, 6:g (since f cancels identically!)
    q3, s3, a3, t3, b3, p3, g3 = [mp_var(i, nv3) for i in range(nv3)]
    C3 = lambda v: mp_const(v, nv3)
    omq3 = mp_sub(C3(1), q3)
    omb3 = mp_sub(C3(1), b3)
    sp1 = mp_add(s3, C3(1))
    sp1_2 = mp_mul(sp1, sp1)
    am1 = mp_sub(a3, C3(1))
    am1_2 = mp_mul(am1, am1)
    x3 = mp_add(p3, g3)
    # K_num = (a-1)^2 * tau = K * (s+1)^2
    K_num = mp_mul(am1_2, t3)
    # 2(1-q)(s+1)^2 * [2K RHS_prim_quad - (tau ||b p - (a-1)g||^2 + f_v_quad) - c1 Q_{m,*}_quad - c2 Q_{*,m}_quad]
    # Note f cancels identically since 2K s(1-q) - (1-b) - (c1 - c2) == 0.
    # Use c2_num = 2*(K_num*(1+qs) + tau*b*(a-1)*(s+1)^2), c1_num = 2*K_num*(s+1) + 2*tau*b*(a-1)*(s+1)^2 - (1-b)*(s+1)^2
    c2_n = mp_mul(C3(2), mp_add(mp_mul(K_num, mp_add(C3(1), mp_mul(q3, s3))), mp_mul(mp_mul(t3, mp_mul(b3, am1)), sp1_2)))
    c1_n = mp_sub(
        mp_add(mp_mul(C3(2), mp_mul(K_num, sp1)), mp_mul(C3(2), mp_mul(mp_mul(t3, mp_mul(b3, am1)), sp1_2))),
        mp_mul(omb3, sp1_2),
    )
    # Verify f-cancellation: 2*K_num*s*(1-q) - (1-b)*(s+1)^2 - (c1_n - c2_n) == 0
    f_res = mp_sub(mp_sub(mp_mul(C3(2), mp_mul(K_num, mp_mul(s3, omq3))), mp_mul(omb3, sp1_2)), mp_sub(c1_n, c2_n))
    assert f_res == {}, "Identity D0 (Transfer Lemma f-cancellation) failed"

    # Quadratic parts (2(1-q) scaled):
    rhs_prim_q = mp_add(
        mp_mul(omq3, mp_mul(mp_add(C3(1), mp_mul(q3, s3)), mp_mul(x3, x3))),
        mp_mul(omq3, mp_mul(mp_mul(s3, sp1), mp_mul(g3, g3))),
    )
    Qms_q = mp_sub(mp_mul(mp_mul(C3(-1), omq3), mp_mul(g3, g3)), mp_mul(q3, mp_mul(p3, p3)))
    Qsm_q = mp_sub(
        mp_sub(mp_mul(mp_mul(C3(2), omq3), mp_mul(x3, g3)), mp_mul(omq3, mp_mul(g3, g3))),
        mp_mul(q3, mp_mul(p3, p3)),
    )
    ymv = mp_sub(mp_mul(b3, p3), mp_mul(am1, g3))
    fv_q = mp_add(mp_mul(omb3, Qms_q), mp_mul(q3, mp_mul(mp_mul(omb3, omb3), mp_mul(p3, p3))))
    lhs_D = mp_sub(
        mp_sub(
            mp_sub(
                mp_mul(C3(2), mp_mul(K_num, rhs_prim_q)),
                mp_mul(sp1_2, mp_add(mp_mul(mp_mul(C3(2), omq3), mp_mul(t3, mp_mul(ymv, ymv))), fv_q)),
            ),
            mp_mul(c1_n, Qms_q),
        ),
        mp_mul(c2_n, Qsm_q),
    )
    # Expected: [A2_n b^2 + A1_n b + A0_n] * p^2 where:
    #   A2_n = -(2 tau (1-q) + q) * (s+1)^2
    #   A1_n = 2 q (1 + 2 tau (a-1)) * (s+1)^2
    #   A0_n = 2 K_num (1 + 2 q s + q) - q * (s+1)^2
    A2_n = mp_mul(mp_sub(mp_mul(C3(-2), mp_mul(t3, omq3)), q3), sp1_2)
    A1_n = mp_mul(mp_mul(C3(2), mp_mul(q3, mp_add(C3(1), mp_mul(C3(2), mp_mul(t3, am1))))), sp1_2)
    A0_n = mp_sub(
        mp_mul(C3(2), mp_mul(K_num, mp_add(mp_add(C3(1), mp_mul(C3(2), mp_mul(q3, s3))), q3))),
        mp_mul(q3, sp1_2),
    )
    rhs_D = mp_mul(
        mp_add(mp_add(mp_mul(A2_n, mp_mul(b3, b3)), mp_mul(A1_n, b3)), A0_n),
        mp_mul(p3, p3),
    )
    assert mp_sub(lhs_D, rhs_D) == {}, "Identity D1 (Transfer Lemma exact A_p(b) ||p||^2) failed"
    checked += 1

    # --- 4. Identity E: Schur discriminant & all-tau positivity in Q[q, w, tau, P] ---
    nv4 = 4  # 0:q, 1:w, 2:tau, 3:P
    q4, w4, t4, P4 = [mp_var(i, nv4) for i in range(nv4)]
    C4 = lambda v: mp_const(v, nv4)
    omq4 = mp_sub(C4(1), q4)
    wp1 = mp_add(w4, C4(1))
    wm1 = mp_sub(w4, C4(1))
    w2m1 = mp_sub(mp_mul(w4, w4), C4(1))
    # In (q, w): s+1 = (1-q)*(1+2w-w^2)/(q*(w^2-1)), t = a-1 = (1-q)*(1+2w-w^2)/(q*(w+1)^2)
    # 1 + 2qs + q = (1-q)*(1+z)/xi = (1-q)*(w+1)^2/(w^2-1) ... wait: check (1+z) = (1+4w-w^2)/(2w)?
    # Directly: q*s = (z-q)/xi = (1+2w-w^2 - 2qw)/(w^2-1), so 1+2qs+q = ((1+q)(w^2-1) + 2(1+2w-w^2-2qw))/(w^2-1)
    #   = (1-q)*(1 + 4w - w^2) / (w^2 - 1) !!
    # K = ((w-1)/(w+1))^2 * tau.
    # Multiply A2_eff, A1_eff, A0_eff by (w+1)^2:
    #   A2_s = (-(2*tau*(1-q) + q) - P) * (w+1)^2
    #   A1_s = 2*q*(w+1)^2 + 4*tau*(1-q)*(1+2w-w^2) + 2*P*(w+1)^2
    #   A0_s = 2*tau*(1-q)*(w-1)^2*(1+4w-w^2)/(w^2-1) - (q+P)*(w+1)^2
    # Clear (w+1) from (w^2-1) = (w-1)(w+1): multiply ALL THREE by (w+1) so everything is a polynomial!
    # Wait: (w-1)^2 / (w^2-1) = (w-1)/(w+1), so multiplying by (w+1)^3 gives pure polynomials!
    wp1_2 = mp_pow(wp1, 2, nv4)
    wp1_3 = mp_pow(wp1, 3, nv4)
    z2w = mp_sub(mp_add(C4(1), mp_mul(C4(2), w4)), mp_mul(w4, w4))  # 2 w z
    A2_p = mp_mul(mp_sub(mp_sub(mp_mul(C4(-2), mp_mul(t4, omq4)), q4), P4), wp1_3)
    A1_p = mp_add(
        mp_mul(mp_mul(C4(2), mp_add(q4, P4)), wp1_3),
        mp_mul(mp_mul(C4(4), mp_mul(t4, omq4)), mp_mul(z2w, wp1)),
    )
    one_p_4w_mw2 = mp_sub(mp_add(C4(1), mp_mul(C4(4), w4)), mp_mul(w4, w4))
    A0_p = mp_sub(
        mp_mul(mp_mul(C4(2), mp_mul(t4, omq4)), mp_mul(wm1, one_p_4w_mw2)),
        mp_mul(mp_add(q4, P4), wp1_3),
    )
    disc_p = mp_sub(mp_mul(A1_p, A1_p), mp_mul(C4(4), mp_mul(A2_p, A0_p)))
    # Expected: 32 * tau * w^2 * (1-q) * (w+1)^2 * (2*(1-q)*tau - (q+P)*(w^2-1))
    disc_exp = mp_mul(
        mp_mul(mp_mul(C4(32), mp_mul(t4, mp_mul(w4, w4))), mp_mul(omq4, wp1_2)),
        mp_sub(mp_mul(C4(2), mp_mul(omq4, t4)), mp_mul(mp_add(q4, P4), w2m1)),
    )
    assert mp_sub(disc_p, disc_exp) == {}, "Identity E1 (exact Schur discriminant) failed"
    # Check Ap_eff(1) * (w+1)^3 == -8 * tau * w^2 * (1-q) * (w-1)
    ap1_p = mp_add(mp_add(A2_p, A1_p), A0_p)
    ap1_exp = mp_mul(mp_mul(C4(-8), mp_mul(t4, mp_mul(w4, w4))), mp_mul(omq4, wm1))
    assert mp_sub(ap1_p, ap1_exp) == {}, "Identity E2 (Ap_eff(1) < 0) failed"
    checked += 1

    # --- 5. Identity F: 1 + u^4 - 2 u (1 - u^2) == (u^2 + u - 1)^2 + u^2 (proves q w_k^2 < 1!) ---
    u1 = mp_var(0, 1)
    C1 = lambda v: mp_const(v, 1)
    lhs_F = mp_sub(mp_add(C1(1), mp_pow(u1, 4, 1)), mp_mul(mp_mul(C1(2), u1), mp_sub(C1(1), mp_mul(u1, u1))))
    u2_p_u_m1 = mp_sub(mp_add(mp_mul(u1, u1), u1), C1(1))
    rhs_F = mp_add(mp_mul(u2_p_u_m1, u2_p_u_m1), mp_mul(u1, u1))
    assert mp_sub(lhs_F, rhs_F) == {}, "Identity F (q w_k^2 < 1 SOS) failed"
    checked += 1

    # --- 6. Identity G: Case 3B c1_out(b_lb) numerator identity in Q[q, w, tau, H] ---
    # (q H + 2(1-q) tau) * q * (w+1)^4 * c1_out(b_lb) ==
    #   4 tau w (1-q) * [ 2 tau (1-q) (1 + 2w - w^2) - q H (w^2 - 1)(2w + 1) ]
    # Using H_ = P4 slot!
    H4 = P4
    # q*s+q = ... s+1 = (1-q)*z2w / (q*(w^2-1))
    # Multiply c1_out by (q*H + 2*(1-q)*tau) * q * (w+1)^4 * (w^2-1):
    # b_lb = (q*H + 2*q*tau*t) / (q*H + 2*(1-q)*tau)
    # 1 - b_lb = 2*tau*(1-q)*(1 - y/(1+y) ...) = 2*tau*(1-q) * 2*w^2/(w+1)^2 / denom
    # Let's verify using exact rational polynomials cleared by (w+1)^4 * (w^2-1)!
    denom_blb = mp_add(mp_mul(q4, H4), mp_mul(C4(2), mp_mul(omq4, t4)))
    # 2*q*tau*t * (w+1)^2 = 2*tau*(1-q)*z2w
    b_lb_num = mp_add(mp_mul(mp_mul(q4, H4), wp1_2), mp_mul(mp_mul(C4(2), mp_mul(omq4, t4)), z2w))
    # (1 - b_lb) * denom_blb * (w+1)^2 = 4*tau*(1-q)*w^2
    omb_lb_num = mp_mul(mp_mul(C4(4), mp_mul(omq4, t4)), mp_mul(w4, w4))
    assert mp_sub(mp_add(b_lb_num, omb_lb_num), mp_mul(denom_blb, wp1_2)) == {}
    # Now compute q * (w+1)^4 * denom_blb * c1_out(b_lb):
    # Term 1: 2*K*(s+1) * q*(w+1)^4 * denom_blb
    #   = 2*tau*(w-1)^2/(w+1)^2 * (1-q)*z2w/(q*(w-1)(w+1)) * q*(w+1)^4 * denom_blb
    #   = 2*tau*(1-q)*(w-1)*(w+1)*z2w * denom_blb
    term1 = mp_mul(mp_mul(C4(2), mp_mul(t4, omq4)), mp_mul(w2m1, mp_mul(z2w, denom_blb)))
    # Term 2: 2*tau*t * b_lb * q*(w+1)^4 * denom_blb = 2*tau*(1-q)*z2w * b_lb_num
    term2 = mp_mul(mp_mul(C4(2), mp_mul(t4, omq4)), mp_mul(z2w, b_lb_num))
    # Term 3: -H * (1 - b_lb) * q*(w+1)^4 * denom_blb = -q*H*(w+1)^2 * omb_lb_num
    term3 = mp_mul(mp_mul(C4(-1), mp_mul(q4, mp_mul(H4, wp1_2))), omb_lb_num)
    lhs_G = mp_add(mp_add(term1, term2), term3)
    rhs_G = mp_mul(
        mp_mul(C4(4), mp_mul(t4, mp_mul(w4, omq4))),
        mp_sub(
            mp_mul(mp_mul(C4(2), mp_mul(t4, omq4)), mp_mul(C4(1), z2w)),
            mp_mul(mp_mul(q4, H4), mp_mul(w2m1, mp_add(mp_mul(C4(2), w4), C4(1)))),
        ),
    )
    # Wait: check coeff of 2*tau*(1-q)*z2w! Earlier coeff(H^0) was 8*tau^2*w*(1-q)^2 * (1+2w-w^2) = 4*tau*w*(1-q) * [2*tau*(1-q)*z2w]!
    # Wait: check sign of w in term1+term2+term3:
    assert mp_sub(lhs_G, rhs_G) == {}, "Identity G (Case 3B c1_out(b_lb)) failed"
    checked += 1

    # --- 7. Identity H: Lemma 5 exact norm difference Q_1^2 R^2 - P_1^2 in Q[q, w, tau] ---
    # Using nv4 with P4 = 0 (3 variables q4, w4, t4):
    # From c1(b_+) = (P1 + Q1*R) / den1, removing the common factor 2*w*(w-1)*(w+1)^3:
    #   P1_red = 2*tau*(1-q) * [ 2*tau*(1-q)*(w^2 - 2w - 1) - q*(2*w^3 + w^2 - 2w - 1) ]
    #   Q1_red = 4*tau*(1-q)*w*z + q*(w+1)^2 = 2*tau*(1-q)*(1 + 2w - w^2) + q*(w+1)^2
    #   R^2    = 2*tau*(1-q) * (2*tau*(1-q) - q*(w^2 - 1))
    # Verify: Q1_red^2 * R^2 - P1_red^2 ==
    #   2*q*tau*(1-q)*(w+1)^2*(2*tau*(1-q) + q) * [2*tau*(1-q)*(1+2w-w^2)*(w^2+1) - q*(w^2-1)*(w+1)^2]
    t2omq = mp_mul(C4(2), mp_mul(t4, omq4))
    w2p1 = mp_add(mp_mul(w4, w4), C4(1))
    two_w3_etc = mp_sub(mp_sub(mp_add(mp_mul(C4(2), mp_pow(w4, 3, nv4)), mp_mul(w4, w4)), mp_mul(C4(2), w4)), C4(1))
    P1_red = mp_mul(
        t2omq,
        mp_sub(mp_mul(t2omq, z2w), mp_mul(q4, two_w3_etc)),
    )
    Q1_red = mp_add(mp_mul(t2omq, z2w), mp_mul(q4, wp1_2))
    R2_poly = mp_mul(t2omq, mp_sub(t2omq, mp_mul(q4, w2m1)))
    lhs_H = mp_sub(mp_mul(mp_mul(Q1_red, Q1_red), R2_poly), mp_mul(P1_red, P1_red))
    rhs_H = mp_mul(
        mp_mul(mp_mul(C4(2), mp_mul(q4, mp_mul(t4, omq4))), mp_mul(wp1_2, mp_add(t2omq, q4))),
        mp_sub(mp_mul(t2omq, mp_mul(z2w, w2p1)), mp_mul(q4, mp_mul(w2m1, wp1_2))),
    )
    assert mp_sub(lhs_H, rhs_H) == {}, "Identity H (Lemma 5 Q1^2 R^2 - P1^2) failed"
    checked += 1

    return checked


# ---------------------------------------------------------------------------
# Build exact strongly convex silver parameters & recursive primitive C^p
# ---------------------------------------------------------------------------

def v2(i):
    c = 0
    while i % 2 == 0:
        i //= 2
        c += 1
    return c


def build_silver_exact(w0_rat, max_k):
    """Build exact tower and silver sequences starting from rational w0 in (1, 1+sqrt(2)).
    Generates w_0, ..., w_{max_k} (so steps up to a_{2^{max_k + 1}} are exact!)."""
    w0 = Fraction(w0_rat)
    xi0 = (w0 * w0 - 1) / (2 * w0)
    q0 = Fraction(1) - xi0
    assert Fraction(0) < q0 < Fraction(1)
    field = None
    w_seq = [w0]
    xi_seq = [xi0]
    for _ in range(1, max_k + 1):
        wp = w_seq[-1]
        xik = (wp - 1) * (wp - 1) / 2
        d_k = 1 + xik * xik
        field = QuadField(field, d_k, prec_bits=180)
        xik_l = field.lift(xik)
        wk = xik_l + field.gen()
        xi_seq.append(xik_l)
        w_seq.append(wk)

    lift = (lambda x: x) if field is None else field.lift
    zero = Fraction(0) if field is None else field.zero()
    one = Fraction(1) if field is None else field.one()
    q = lift(q0)
    w = [lift(x) for x in w_seq]
    xi = [lift(x) for x in xi_seq]
    z = [one - x for x in xi]
    y = [q] + [z[k - 1] / w[k - 1] for k in range(1, max_k + 1)]
    # Also y_{2^{max_k + 1}} = z_{2^{max_k}} / w_{max_k} (already in current field!)
    y.append(z[max_k] / w[max_k])
    for k in range(1, max_k + 1):
        assert is_zero_elem(y[k] * z[k] - z[k - 1] * z[k - 1])
        assert is_zero_elem(z[k] - y[k] - 2 * (z[k - 1] - z[k - 1] * z[k - 1]))
    s = [(z[k] - q) / (q * xi[k]) for k in range(max_k + 1)]
    a = [None] + [(q + y[k]) / (q * (one + y[k])) for k in range(1, max_k + 2)]
    b = [(q + z[k]) / (q * (one + z[k])) for k in range(max_k + 1)]
    # Verify exact telescoping product identities!
    for k in range(max_k + 1):
        m = (1 << k) - 1
        prod_q = one
        prod_1 = one
        for i in range(1, m + 1):
            hi = a[v2(i) + 1]
            prod_q = prod_q * (one - q * hi)
            prod_1 = prod_1 * (one - hi)
        assert is_zero_elem(prod_q - one / (one + q * s[k]))
        assert is_zero_elem(prod_q - xi[k] / (one - q))
        if k >= 1:
            assert is_zero_elem(prod_1 + one / (s[k] + one))
            # After large step a_{2^{k+1}}:
            p_q_full = prod_q * (one - q * a[k + 1])
            p_1_full = prod_1 * (one - a[k + 1])
            assert is_zero_elem(p_q_full - w[k] * (w[k] - one) / (w[k] + one))
            assert is_zero_elem(p_1_full - (w[k] - one) / (w[k] + one))
    return field, zero, one, q, xi, z, y, w, s, a, b


def build_primitive_multipliers(q, s_seq, a_seq, k, offset, one):
    """Exact nonnegative multipliers on Q_{i,j}^(q) for C^p_{offset, offset+2^k-1}."""
    if k == 0:
        return {}
    half = 1 << (k - 1)
    u = offset + half - 1
    v = offset + (1 << k) - 1
    s = s_seq[k - 1]
    alpha = a_seq[k]
    D_alpha = q * s + s + 2 * one - (2 * q * s + q + one) * alpha
    assert is_pos_elem(D_alpha) and is_pos_elem(one - q * alpha) and is_pos_elem(alpha - one)
    gamma_sd = (one - q) * (s + alpha) / ((one - q * alpha) * D_alpha)
    mu_right = (one + q * s) / (one - q * alpha) + gamma_sd * (2 * one - q * alpha + q * s)
    assert is_pos_elem(gamma_sd) and is_pos_elem(mu_right)

    left = build_primitive_multipliers(q, s_seq, a_seq, k - 1, offset, one)
    right = build_primitive_multipliers(q, s_seq, a_seq, k - 1, u + 1, one)
    lam = {}

    def add(key, val):
        lam[key] = lam[key] + val if key in lam else val

    for key, val in left.items():
        add(key, val)
    for key, val in right.items():
        add(key, mu_right * val)

    prod_inv = one
    for rel in range(half - 1):
        hi = a_seq[v2(rel + 1) + 1]
        prod_inv = prod_inv / (one - q * hi)
        wi = hi * prod_inv
        i_abs = u + 1 + rel
        add((u, i_abs), gamma_sd * (one - q * alpha) * (one - q) * wi)
        add((v, i_abs), gamma_sd * (one + q * s) * (one - q) * wi)

    add((v, u), gamma_sd * (one + q * s) * (alpha - one))
    add((u, v), gamma_sd * (one + q * s) * (one - q * alpha))
    return lam


def build_primitive_star_in(q, a_seq, k, offset, one):
    """Exact incoming * multipliers (1-q)*omega_i^{offset, offset+2^k-1} for i = offset..offset+2^k-2."""
    m = (1 << k) - 1
    out = {}
    prod_inv = one
    for rel in range(m):
        hi = a_seq[v2(rel + 1) + 1]
        prod_inv = prod_inv / (one - q * hi)
        out[offset + rel] = (one - q) * hi * prod_inv
    return out


# ---------------------------------------------------------------------------
# Full (n+2)x(n+2) F_{q,1} PEP Gram-matrix + exact LDL^T verifier
# ---------------------------------------------------------------------------

def add_outer(G, vec, weight):
    if is_zero_elem(weight):
        return
    n = len(vec)
    for i in range(n):
        vi = vec[i]
        if is_zero_elem(vi):
            continue
        wvi = weight * vi
        for j in range(n):
            vj = vec[j]
            if is_zero_elem(vj):
                continue
            G[i][j] = G[i][j] + wvi * vj


def add_sym_inner(G, u, v, weight):
    if is_zero_elem(weight):
        return
    hw = weight / 2
    n = len(u)
    for i in range(n):
        ui, vi = u[i], v[i]
        for j in range(n):
            val = ui * v[j] + vi * u[j]
            if not is_zero_elem(val):
                G[i][j] = G[i][j] + hw * val


def verify_full_pep_certificate(h_list, q, target_type, target_rate,
                                lam_star_in, lam_in_star, lam_pair,
                                sos_terms, zero, one, expected_rank=None):
    """
    Verify FULL (n+2)x(n+2) F_{q,1} PEP polynomial identity in free variables
    (x_0, g_0, ..., g_n, f_0, ..., f_n) with x_*=0, g_*=0, f_*=0:

      target_type == 'dist':
          target_rate * ||x_0||^2 - ||x_n||^2
      target_type == 'f':
          target_rate * ||x_0||^2 - f_n

      == sum_i lam_star_in[i] Q_{*,i}^(q)
       + sum_i lam_in_star[i] Q_{i,*}^(q)
       + sum_{i!=j} lam_pair[(i,j)] Q_{i,j}^(q)
       + sum_{(w, vec)} w * ||vec||^2

    Checks EVERY multiplier >= 0, EVERY f_i coefficient exact zero, EVERY Gram
    matrix entry exact zero, and exact LDL^T PSD factorization of the SOS matrix!
    """
    n = len(h_list)
    dim = n + 2

    # 1. Positivity of all multipliers & SOS weights
    for i, w in lam_star_in.items():
        assert is_nonneg_elem(w), f"Negative lam[*->{i}]"
    for i, w in lam_in_star.items():
        assert is_nonneg_elem(w), f"Negative lam[{i}->*]"
    for (i, j), w in lam_pair.items():
        assert i != j and is_nonneg_elem(w), f"Invalid/negative lam[{i}->{j}]"
    for idx, (w, _) in enumerate(sos_terms):
        assert is_nonneg_elem(w), f"Negative SOS weight at {idx}"

    # 2. Exact f_k balance for all k = 0..n
    f_rhs = [zero for _ in range(n + 1)]
    for i, w in lam_star_in.items():
        f_rhs[i] = f_rhs[i] - w
    for i, w in lam_in_star.items():
        f_rhs[i] = f_rhs[i] + w
    for (i, j), w in lam_pair.items():
        f_rhs[i] = f_rhs[i] + w
        f_rhs[j] = f_rhs[j] - w
    for k in range(n + 1):
        target_f = -one if (target_type == "f" and k == n) else zero
        assert is_zero_elem(f_rhs[k] - target_f), f"f_{k} residual mismatch"

    # 3. Coordinate vectors x_k, g_k
    xs, gs = [], []
    for k in range(n + 1):
        xv = [zero for _ in range(dim)]
        xv[0] = one
        for m in range(k):
            xv[1 + m] = -h_list[m]
        xs.append(xv)
        gv = [zero for _ in range(dim)]
        gv[1 + k] = one
        gs.append(gv)

    # 4. Assemble RHS Gram matrix and SOS residual matrix
    G_rhs = [[zero for _ in range(dim)] for _ in range(dim)]
    M_sos = [[zero for _ in range(dim)] for _ in range(dim)]
    inv2_1mq = one / (2 * (one - q))
    q_inv_1mq = q / (one - q)
    q_inv2_1mq = q / (2 * (one - q))

    def add_Q(xi_v, gi_v, xj_v, gj_v, weight):
        if is_zero_elem(weight):
            return
        dx = [xi_v[t] - xj_v[t] for t in range(dim)]
        dg = [gi_v[t] - gj_v[t] for t in range(dim)]
        add_sym_inner(G_rhs, gj_v, dx, -weight)
        add_outer(G_rhs, dg, -weight * inv2_1mq)
        add_outer(G_rhs, dx, -weight * q_inv2_1mq)
        add_sym_inner(G_rhs, dg, dx, weight * q_inv_1mq)

    zv = [zero for _ in range(dim)]
    for i, w in lam_star_in.items():
        add_Q(zv, zv, xs[i], gs[i], w)
    for i, w in lam_in_star.items():
        add_Q(xs[i], gs[i], zv, zv, w)
    for (i, j), w in lam_pair.items():
        add_Q(xs[i], gs[i], xs[j], gs[j], w)
    for w, vec in sos_terms:
        add_outer(G_rhs, vec, w)
        add_outer(M_sos, vec, w)

    # 5. Assemble LHS Gram matrix
    G_lhs = [[zero for _ in range(dim)] for _ in range(dim)]
    add_outer(G_lhs, xs[0], target_rate)
    if target_type == "dist":
        add_outer(G_lhs, xs[n], -one)

    for a in range(dim):
        for b in range(dim):
            assert is_zero_elem(G_rhs[a][b] - G_lhs[a][b]), f"Gram mismatch at ({a},{b})"

    # 6. Exact LDL^T PSD check on SOS matrix!
    rank = exact_ldlt_psd(M_sos, zero, one)
    if expected_rank is not None:
        assert rank == expected_rank, f"Rank mismatch: got {rank}, expected {expected_rank}"
    return rank


# ---------------------------------------------------------------------------
# Certificate builders for Theorems 1 and 3
# ---------------------------------------------------------------------------

def merge_dict(dst, src, scale):
    for k, v in src.items():
        sv = scale * v
        dst[k] = dst[k] + sv if k in dst else sv


def verify_theorem1_distance():
    """Verify Theorem 1 (Exact All-n Squared-Distance Certificate & Exact LDL^T)
    for n = 1..12 at w0=2 (q=1/4), and n = 1..7 at w0 in {3/2, 11/5, 7/3}."""
    checked = 0
    specs = [
        (Fraction(2), 3, list(range(1, 13))),
        (Fraction(3, 2), 2, list(range(1, 8))),
        (Fraction(11, 5), 2, list(range(1, 8))),
        (Fraction(7, 3), 2, list(range(1, 8))),
    ]
    for w0_rat, max_k, n_list in specs:
        field, zero, one, q, xi, z, y, w, s_seq, a_seq, _ = build_silver_exact(w0_rat, max_k=max_k)
        for n in n_list:
            h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]
            # Descending binary decomposition of n = sum 2^{k_r}
            blocks = []
            rem = n
            bit = 0
            while rem > 0:
                if rem & 1:
                    blocks.append(bit)
                rem >>= 1
                bit += 1
            blocks.reverse()  # k_1 > k_2 > ... > k_w >= 0

            # Build concatenated block certificate:
            # Each block r of length 2^{k_r} contracts ||x||^2 by delta_r = (w_{k_r}(w_{k_r}-1)/(w_{k_r}+1))^2.
            # Multiply block r's identity (delta_r ||x_{start}||^2 - ||x_{end}||^2 == ...) by prod_{t > r} delta_t!
            deltas = [(w[kr] * (w[kr] - one) / (w[kr] + one)) ** 2 for kr in blocks]
            total_delta = one
            for d in deltas:
                total_delta = total_delta * d
            # Also verify total_delta == prod_{i=1}^n (1 - q h_i)^2
            prod_q2 = one
            for hi in h_list:
                prod_q2 = prod_q2 * (one - q * hi) * (one - q * hi)
            assert is_zero_elem(total_delta - prod_q2)

            dim = n + 2
            lam_star_in = {}
            lam_in_star = {}
            lam_pair = {}
            sos_terms = []

            offset = 0
            for idx, kr in enumerate(blocks):
                # Suffix product scale: prod_{t > idx} deltas[t]
                suf_scale = one
                for t in range(idx + 1, len(deltas)):
                    suf_scale = suf_scale * deltas[t]
                # Block identity:
                # 2 * delta_r * (1/2 ||x_offset||^2) - ||x_{offset+2^kr}||^2
                #   == 2 * delta_r * [ C^p_{offset, m} + star_in + c1 Q_{m,*} + c2 Q_{*,m} + d_sos ||g_m - q x_m||^2 ]
                scale = 2 * suf_scale * deltas[idx]
                m = offset + (1 << kr) - 1
                sk = s_seq[kr]
                ak = a_seq[kr + 1]

                prim_pair = build_primitive_multipliers(q, s_seq, a_seq, kr, offset, one)
                prim_star = build_primitive_star_in(q, a_seq, kr, offset, one)
                merge_dict(lam_pair, prim_pair, scale)
                merge_dict(lam_star_in, prim_star, scale)

                c1 = (ak + sk) * (one + q * sk) / (one - q * ak)
                c2 = (ak + q * sk * (2 * one - q) * ak + q * sk * (sk + one)) / (one - q * ak)
                d_sos = (ak + sk) * ((q * sk + sk + 2 * one) - (2 * q * sk + q + one) * ak) / (
                    2 * (one - q) * (one - q * ak) * (one - q * ak)
                )
                assert is_pos_elem(c1) and is_pos_elem(c2) and is_pos_elem(d_sos)
                merge_dict(lam_in_star, {m: c1}, scale)
                merge_dict(lam_star_in, {m: c2}, scale)

                # Vector g_m - q x_m
                vec = [zero for _ in range(dim)]
                vec[0] = -q
                for r in range(m):
                    vec[1 + r] = q * h_list[r]
                vec[1 + m] = one
                sos_terms.append((scale * d_sos, vec))

                offset += (1 << kr)

            verify_full_pep_certificate(
                h_list, q, "dist", total_delta,
                lam_star_in, lam_in_star, lam_pair, sos_terms,
                zero, one, expected_rank=len(blocks),
            )
            checked += 1
    return checked


def apply_transfer_M0(q, sk, ak, wk, k, h_list, suf_tau, suf_star_in, suf_pair, suf_sos_vecs,
                      field_top, zero, one, use_rank1_bplus=True):
    """Apply Theorem 2 (M = 0 Transfer Lemma) prepending a 2^k block onto a length-r suffix.
    suf_sos_vecs is list of (weight, coeff_z0, g_coeffs_dict) where vector is
    coeff_z0 * z_0 + sum_{idx: c} c * g_{2^k + idx}."""
    m = (1 << k) - 1
    tk = ak - one
    K = ((wk - one) / (wk + one)) ** 2 * suf_tau

    # 2(1-q) Ap(b) = A2 b^2 + A1 b + A0
    A2 = -(2 * suf_tau * (one - q) + q)
    A1 = 2 * q * (one + 2 * suf_tau * tk)
    A0 = 2 * K * (one + 2 * q * sk + q) - q
    disc = A1 * A1 - 4 * A2 * A0
    assert is_pos_elem(disc)

    if use_rank1_bplus:
        # Adjoin sqrt(disc) to obtain exact b_+ where Ap(b_+) == 0!
        ext_field = QuadField(field_top, disc, prec_bits=180)
        lift = ext_field.lift
        zero_e, one_e = ext_field.zero(), ext_field.one()
        q_e, sk_e, ak_e, tk_e, K_e, tau_e = [lift(v) for v in (q, sk, ak, tk, K, suf_tau)]
        A1_e, A2_e = lift(A1), lift(A2)
        b_e = (-A1_e - ext_field.gen()) / (2 * A2_e)
        Ap_e = zero_e
    else:
        ext_field = field_top
        lift = lambda v: v
        zero_e, one_e = zero, one
        q_e, sk_e, ak_e, tk_e, K_e, tau_e = q, sk, ak, tk, K, suf_tau
        b_e = -A1 / (2 * A2)
        Ap_e = (A2 * b_e * b_e + A1 * b_e + A0) / (2 * (one - q))

    assert is_pos_elem(b_e) and is_pos_elem(one_e - b_e)
    c1_e = 2 * K_e * (sk_e + one_e) + 2 * tau_e * b_e * tk_e - (one_e - b_e)
    c2_e = 2 * (K_e * (one_e + q_e * sk_e) + tau_e * b_e * tk_e)
    assert is_pos_elem(c1_e) and is_pos_elem(c2_e)

    return ext_field, lift, zero_e, one_e, K_e, b_e, c1_e, c2_e, Ap_e


def verify_theorem3_row1():
    """Verify Theorem 3 Row 1 (n = 2^k, exact Rank-1 certificate) for k = 1, 2, 3
    across w0 in {2 (q=1/4), 3/2 (q=7/12), 11/5 (q=7/55), 7/3 (q=1/21)}."""
    checked = 0
    for w0_rat, max_k in [(Fraction(2), 3), (Fraction(3, 2), 2), (Fraction(11, 5), 2), (Fraction(7, 3), 2)]:
        field, zero, one, q, xi, z, y, w, s_seq, a_seq, _ = build_silver_exact(w0_rat, max_k=max_k)
        for k in range(1, max_k + 1):
            n = 1 << k
            m = n - 1
            h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]
            tau0 = one / 2
            ext_f, lift, ze, oe, K_e, b_e, c1_e, c2_e, Ap_e = apply_transfer_M0(
                q, s_seq[k], a_seq[k + 1], w[k], k, h_list,
                tau0, {0: one}, {}, [], field, zero, one, use_rank1_bplus=True,
            )
            q_e = lift(q)
            h_e = [lift(hi) for hi in h_list]
            prim_pair = build_primitive_multipliers(q, s_seq, a_seq, k, 0, one)
            prim_star = build_primitive_star_in(q, a_seq, k, 0, one)

            lam_pair = {}
            lam_star_in = {}
            lam_in_star = {}
            for key, val in prim_pair.items():
                lam_pair[key] = 2 * K_e * lift(val)
            for idx, val in prim_star.items():
                lam_star_in[idx] = 2 * K_e * lift(val)

            # Empty suffix edge * -> 0 splits into (1-b) on m -> m+1 and b on * -> m+1
            lam_pair[(m, n)] = oe - b_e
            lam_star_in[n] = b_e
            lam_in_star[m] = c1_e
            lam_star_in[m] = lam_star_in.get(m, ze) + c2_e

            # Rank-1 SOS: 1/(2(1-q)) || b*(x_m - g_m) - (a_{2^{k+1}}-1)*g_m - g_n ||^2
            dim = n + 2
            vec = [ze for _ in range(dim)]
            vec[0] = b_e
            for r in range(m):
                vec[1 + r] = -b_e * h_e[r]
            vec[1 + m] = -b_e - (h_e[m] - oe)
            vec[1 + n] = -oe
            sos_terms = [(oe / (2 * (oe - q_e)), vec)]

            verify_full_pep_certificate(
                h_e, q_e, "f", K_e,
                lam_star_in, lam_in_star, lam_pair, sos_terms,
                ze, oe, expected_rank=1,
            )
            checked += 1
    return checked


def verify_theorem3_row2():
    """Verify Theorem 3 Row 2 (n = 2^k + 2^j - 1, k >= j + 2, exact Rank-1 certificate)
    for (k, j) = (3, 1) [n = 9] across w0 in {2, 3/2, 11/5, 7/3}."""
    checked = 0
    for w0_rat in [Fraction(2), Fraction(3, 2), Fraction(11, 5), Fraction(7, 3)]:
        k, j = 3, 1
        n = (1 << k) + (1 << j) - 1  # n = 9
        m = (1 << k) - 1             # m = 7
        r_len = (1 << j) - 1         # r = 1
        field, zero, one, q, xi, z, y, w, s_seq, a_seq, _ = build_silver_exact(w0_rat, max_k=k)
        h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]

        # Suffix r = 2^j - 1 is primitive with s_j = s_seq[j], eta_j = 1 + 2 s_j + q s_j^2,
        # tau_j = 1 / (2 eta_j), M = 0 (ZERO outgoing * edges!), Rank-1 residual:
        #   tau_j ||z_0||^2 - f_r == (1/eta_j) [ C^p_{0,r} + (1-q) sum_{i=0}^{r-1} w_i Q_{*,i}
        #     + (1+s_j)(1+q s_j) Q_{*,r} + (1/(2(1-q))) || (1+q s_j) z_r - (1+s_j) g_r ||^2 ]
        sj = s_seq[j]
        eta_j = one + 2 * sj + q * sj * sj
        tau_j = one / (2 * eta_j)
        # Verify exact formula 2(1-q) tau_j == q xi_j^2 / (1 - q - xi_j^2)
        assert is_zero_elem(2 * (one - q) * tau_j - q * xi[j] * xi[j] / (one - q - xi[j] * xi[j]))

        ext_f, lift, ze, oe, K_e, b_e, c1_e, c2_e, Ap_e = apply_transfer_M0(
            q, s_seq[k], a_seq[k + 1], w[k], k, h_list,
            tau_j, {}, {}, [], field, zero, one, use_rank1_bplus=True,
        )
        q_e = lift(q)
        h_e = [lift(hi) for hi in h_list]
        sj_e, eta_j_e = lift(sj), lift(eta_j)

        lam_pair = {}
        lam_star_in = {}
        lam_in_star = {}

        # Prefix 2^k - 1 primitive block scaled by 2 K_e
        prim_pre_p = build_primitive_multipliers(q, s_seq, a_seq, k, 0, one)
        prim_pre_s = build_primitive_star_in(q, a_seq, k, 0, one)
        for key, val in prim_pre_p.items():
            lam_pair[key] = 2 * K_e * lift(val)
        for idx, val in prim_pre_s.items():
            lam_star_in[idx] = 2 * K_e * lift(val)

        # Suffix 2^j - 1 primitive block shifted by +2^k, scaled by 1/eta_j_e
        shift = 1 << k
        prim_suf_p = build_primitive_multipliers(q, s_seq, a_seq, j, shift, one)
        prim_suf_s = build_primitive_star_in(q, a_seq, j, shift, one)
        for key, val in prim_suf_p.items():
            lam_pair[key] = lam_pair.get(key, ze) + lift(val) / eta_j_e
        # Suffix incoming * edges: {shift+i: (1-q)w_i / eta_j} and {shift+r_len: (1+sj)(1+q*sj) / eta_j}
        suf_star_edges = {idx: lift(val) / eta_j_e for idx, val in prim_suf_s.items()}
        suf_star_edges[shift + r_len] = suf_star_edges.get(shift + r_len, ze) + (oe + sj_e) * (oe + q_e * sj_e) / eta_j_e
        for j_abs, wt in suf_star_edges.items():
            lam_pair[(m, j_abs)] = lam_pair.get((m, j_abs), ze) + (oe - b_e) * wt
            lam_star_in[j_abs] = lam_star_in.get(j_abs, ze) + b_e * wt

        # Bridge edges m -> * and * -> m
        lam_in_star[m] = c1_e
        lam_star_in[m] = lam_star_in.get(m, ze) + c2_e

        # Rank-1 SOS from shifted suffix:
        #   (1 / (2 (1-q) eta_j)) * || (1 + q s_j) (z_r - v) - (1 + s_j) g_n ||^2
        # where z_r - v = (y - v) - sum_{t=0}^{r-1} h_{shift+t} g_{shift+t}
        # and y - v = b (x_m - g_m) - (a_{2^{k+1}} - 1) g_m!
        dim = n + 2
        vec = [ze for _ in range(dim)]
        c_zr = oe + q_e * sj_e
        vec[0] = c_zr * b_e
        for idx in range(m):
            vec[1 + idx] = -c_zr * b_e * h_e[idx]
        vec[1 + m] = -c_zr * (b_e + h_e[m] - oe)
        for t in range(r_len):
            vec[1 + shift + t] = -c_zr * h_e[shift + t]
        vec[1 + n] = vec[1 + n] - (oe + sj_e)
        sos_terms = [(oe / (2 * (oe - q_e) * eta_j_e), vec)]

        verify_full_pep_certificate(
            h_e, q_e, "f", K_e,
            lam_star_in, lam_in_star, lam_pair, sos_terms,
            ze, oe, expected_rank=1,
        )
        checked += 1
    return checked


def verify_theorem3_row3():
    """Verify Theorem 3 Row 3 (n = 2^k + 2^j, k >= j + 2):
    - Case 3A (M = 0, exact Rank-2 full PEP Gram-matrix + LDL^T) at n = 10 (k=3, j=1)
      across w0 in {2 (q=1/4), 3/2 (q=7/12), 11/5 (q=7/55)}.
    - Case 3B (M > 0, Schur complement with b_in=0 and pure-rational b_out=b_vert(P0),
      exact 2x2 LDL^T PSD check on (p, p_{i'}) + multiplier positivity) at
      w0 = 7/3 (q = 1/21 < 0.0532), (k, j) = (5, 3) [n = 40]."""
    checked_3a = 0
    for w0_rat in [Fraction(2), Fraction(3, 2), Fraction(11, 5)]:
        k, j = 3, 1
        n = (1 << k) + (1 << j)  # n = 10
        m = (1 << k) - 1         # m = 7
        shift = 1 << k           # 8
        m_in = shift + (1 << j) - 1  # 9
        field, zero, one, q, xi, z, y, w, s_seq, a_seq, _ = build_silver_exact(w0_rat, max_k=k)
        h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]

        # Inner 2^j block: choose b_in = b_zero making c1_in == 0 (M = 0)!
        sj = s_seq[j]
        aj = a_seq[j + 1]
        tj = aj - one
        Kj = ((w[j] - one) / (w[j] + one)) ** 2 / 2
        b_in = (one - 2 * Kj * (sj + one)) / (one + tj)
        assert is_pos_elem(b_in) and is_pos_elem(one - b_in)
        # Verify c1_in(b_in) == 0 and d_in = Ap_in(b_in) > 0!
        c1_in = 2 * Kj * (sj + one) + tj * b_in - (one - b_in)
        assert is_zero_elem(c1_in)
        c2_in = 2 * (Kj * (one + q * sj) + b_in * tj / 2)
        assert is_pos_elem(c2_in)
        d_in = (
            -(b_in * b_in)
            + 2 * q * (one + tj) * b_in
            + 2 * Kj * (one + 2 * q * sj + q) - q
        ) / (2 * (one - q))
        assert is_pos_elem(d_in)

        # Outer 2^k block transfer with M = 0 and Rank-1 b_+ -> total Rank 2!
        ext_f, lift, ze, oe, K_e, b_e, c1_e, c2_e, Ap_e = apply_transfer_M0(
            q, s_seq[k], a_seq[k + 1], w[k], k, h_list,
            Kj, {}, {}, [], field, zero, one, use_rank1_bplus=True,
        )
        q_e = lift(q)
        h_e = [lift(hi) for hi in h_list]
        Kj_e, b_in_e, c2_in_e, d_in_e = lift(Kj), lift(b_in), lift(c2_in), lift(d_in)

        lam_pair = {}
        lam_star_in = {}
        lam_in_star = {}

        # Outer primitive prefix 0..m scaled by 2 K_e
        for key, val in build_primitive_multipliers(q, s_seq, a_seq, k, 0, one).items():
            lam_pair[key] = 2 * K_e * lift(val)
        for idx, val in build_primitive_star_in(q, a_seq, k, 0, one).items():
            lam_star_in[idx] = 2 * K_e * lift(val)

        # Inner 2^j block shifted by +shift (ordinary edges copied; * -> j' split (1-b_e), b_e)
        for key, val in build_primitive_multipliers(q, s_seq, a_seq, j, shift, one).items():
            lam_pair[key] = lam_pair.get(key, ze) + 2 * Kj_e * lift(val)
        lam_pair[(m_in, n)] = oe - b_in_e

        in_star_edges = {idx: 2 * Kj_e * lift(val) for idx, val in build_primitive_star_in(q, a_seq, j, shift, one).items()}
        in_star_edges[m_in] = in_star_edges.get(m_in, ze) + c2_in_e
        in_star_edges[n] = in_star_edges.get(n, ze) + b_in_e
        for j_abs, wt in in_star_edges.items():
            lam_pair[(m, j_abs)] = lam_pair.get((m, j_abs), ze) + (oe - b_e) * wt
            lam_star_in[j_abs] = lam_star_in.get(j_abs, ze) + b_e * wt

        # Outer bridge edges
        lam_in_star[m] = c1_e
        lam_star_in[m] = lam_star_in.get(m, ze) + c2_e

        # Two SOS squares (exact Rank 2!):
        # 1) d_in_e * || (x_{m_in} - v) - g_{m_in} ||^2
        # 2) 1/(2(1-q)) * || b_in * ((x_{m_in} - v) - g_{m_in}) - (a_{2^{j+1}}-1) g_{m_in} - g_n ||^2
        # where x_{m_in} - v = (y - v) - sum_{t=0}^{2^j-2} h_{shift+t} g_{shift+t}
        # and y - v = b_e (x_m - g_m) - (a_{2^{k+1}}-1) g_m!
        dim = n + 2
        p_in_vec = [ze for _ in range(dim)]
        p_in_vec[0] = b_e
        for idx in range(m):
            p_in_vec[1 + idx] = -b_e * h_e[idx]
        p_in_vec[1 + m] = -(b_e + h_e[m] - oe)
        for t in range((1 << j) - 1):
            p_in_vec[1 + shift + t] = -h_e[shift + t]
        p_in_vec[1 + m_in] = p_in_vec[1 + m_in] - oe

        sq2_vec = [b_in_e * p_in_vec[t] for t in range(dim)]
        sq2_vec[1 + m_in] = sq2_vec[1 + m_in] - (h_e[m_in] - oe)
        sq2_vec[1 + n] = sq2_vec[1 + n] - oe

        sos_terms = [
            (d_in_e, p_in_vec),
            (oe / (2 * (oe - q_e)), sq2_vec),
        ]
        verify_full_pep_certificate(
            h_e, q_e, "f", K_e,
            lam_star_in, lam_in_star, lam_pair, sos_terms,
            ze, oe, expected_rank=2,
        )
        checked_3a += 1

    # Case 3B exact full (n+2)x(n+2) assembled PEP + 2x2 translated Schur-complement LDL^T check
    # at w0 = 7/3 (q = 1/21), (k, j) = (5, 3) [n = 40]!
    # Uses exact QuadField depth 5 (pure Fraction tower, zero floats).
    field, zero, one, q, xi, z, y, w, s_seq, a_seq, _ = build_silver_exact(Fraction(7, 3), max_k=5)
    j, k = 3, 5
    m = (1 << k) - 1
    shift = 1 << k
    m_in = shift + (1 << j) - 1
    n = (1 << k) + (1 << j)
    h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]
    sj, aj = s_seq[j], a_seq[j + 1]
    sk, ak = s_seq[k], a_seq[k + 1]
    tk = ak - one
    Kj = ((w[j] - one) / (w[j] + one)) ** 2 / 2
    K = ((w[k] - one) / (w[k] + one)) ** 2 * Kj
    M0 = 2 * Kj * (sj + one) - one
    assert is_pos_elem(M0), "Expected Case 3B (M0 > 0) at q=1/21, j=3"
    H = one + M0
    c2_in = 2 * Kj * (one + q * sj)
    assert is_pos_elem(c2_in)
    d_in = (2 * Kj * (one + 2 * q * sj + q) - q) / (2 * (one - q))
    assert is_pos_elem(d_in)

    # Exact translated penalty vs conservative upper bound penalty:
    pen_exact = (M0 * q / (one - q)) ** 2 / (4 * d_in)
    P_exact = 2 * (one - q) * pen_exact
    pen0 = M0 * q / (one - q) + pen_exact
    P0 = 2 * (one - q) * pen0

    A2_c = -(2 * Kj * (one - q) + q) - P0
    A1_c = 2 * q * (one + 2 * Kj * tk) + 2 * P0
    A0_c = 2 * K * (one + 2 * q * sk + q) - q - P0
    disc_cons = A1_c * A1_c - 4 * A2_c * A0_c
    assert is_pos_elem(disc_cons)

    A2_e = -(2 * Kj * (one - q) + q) - P_exact
    A1_e = 2 * q * (one + 2 * Kj * tk) + 2 * P_exact
    A0_e = 2 * K * (one + 2 * q * sk + q) - q - P_exact
    disc_exact = A1_e * A1_e - 4 * A2_e * A0_e
    assert is_pos_elem(disc_exact) and is_pos_elem(disc_exact - disc_cons)

    # Pure-rational vertex b_vert(P0) in (0, 1) (lies strictly left of both b_+^cons and b_+^exact):
    b_v = -A1_c / (2 * A2_c)
    assert is_pos_elem(b_v) and is_pos_elem(one - b_v)
    c1_out = 2 * K * (sk + one) + 2 * Kj * b_v * tk - H * (one - b_v)
    c2_out = 2 * (K * (one + q * sk) + Kj * b_v * tk)
    assert is_pos_elem(c1_out) and is_pos_elem(c2_out)

    # Verify exact 2x2 LDL^T PSD of the TRUE translated (p, u) quadratic form at b_v!
    # Under u = p_{m_in} - v (v = (1 - b_v) p), the -M0*q/(1-q)||v||^2 term cancels identically,
    # leaving Ap(b_v)||p||^2 + (M0*q*(1-b_v)/(1-q))<p, u> + d_in||u||^2!
    Ap_base_bv = (
        -(2 * Kj * (one - q) + q) * b_v * b_v
        + 2 * q * (one + 2 * Kj * tk) * b_v
        + 2 * K * (one + 2 * q * sk + q) - q
    ) / (2 * (one - q))
    Ap_true_bv = Ap_base_bv - pen_exact * (one - b_v) * (one - b_v)
    assert is_pos_elem(Ap_true_bv)
    m11 = Ap_base_bv
    m12 = M0 * q * (one - b_v) / (2 * (one - q))
    m22 = d_in
    rank_schur = exact_ldlt_psd([[m11, m12], [m12, m22]], zero, one)
    assert rank_schur == 2

    # Assemble and verify the FULL 42x42 PEP certificate at n = 40, b_out = b_v (exact Rank 3)!
    lam_pair = {}
    lam_star_in = {}
    lam_in_star = {}
    for key, val in build_primitive_multipliers(q, s_seq, a_seq, k, 0, one).items():
        lam_pair[key] = 2 * K * val
    for idx, val in build_primitive_star_in(q, a_seq, k, 0, one).items():
        lam_star_in[idx] = 2 * K * val
    for key, val in build_primitive_multipliers(q, s_seq, a_seq, j, shift, one).items():
        lam_pair[key] = lam_pair.get(key, zero) + 2 * Kj * val
    # Inner 2^j block has b_in = 0: edge (m_in, n) has weight 1, * -> m_in has c2_in, m_in -> * has M0!
    lam_pair[(m_in, n)] = lam_pair.get((m_in, n), zero) + one
    in_star_edges = {idx: 2 * Kj * val for idx, val in build_primitive_star_in(q, a_seq, j, shift, one).items()}
    in_star_edges[m_in] = in_star_edges.get(m_in, zero) + c2_in
    for j_abs, wt in in_star_edges.items():
        lam_pair[(m, j_abs)] = lam_pair.get((m, j_abs), zero) + (one - b_v) * wt
        lam_star_in[j_abs] = lam_star_in.get(j_abs, zero) + b_v * wt
    # Outgoing *-edge from inner node m_in and outer bridge edges:
    lam_in_star[m_in] = M0
    lam_in_star[m] = c1_out
    lam_star_in[m] = lam_star_in.get(m, zero) + c2_out

    dim = n + 2
    # p = x_m - g_m
    p_vec = [zero for _ in range(dim)]
    p_vec[0] = one
    for idx in range(m):
        p_vec[1 + idx] = -h_list[idx]
    p_vec[1 + m] = -one

    # Translated inner vector u = (x_{m_in} - v) - g_{m_in}
    u_vec = [zero for _ in range(dim)]
    u_vec[0] = b_v
    for idx in range(m):
        u_vec[1 + idx] = -b_v * h_list[idx]
    u_vec[1 + m] = -(b_v + h_list[m] - one)
    for t in range((1 << j) - 1):
        u_vec[1 + shift + t] = -h_list[shift + t]
    u_vec[1 + m_in] = u_vec[1 + m_in] - one

    # Completed square u + (M0*q*(1-b_v)/(2*d_in*(1-q))) * p
    shift_coeff = M0 * q * (one - b_v) / (2 * d_in * (one - q))
    u_comp_vec = [u_vec[t] + shift_coeff * p_vec[t] for t in range(dim)]

    # Inner terminal square (b_in = 0): -(a_{2^{j+1}} - 1) g_{m_in} - g_n
    sq_term_vec = [zero for _ in range(dim)]
    sq_term_vec[1 + m_in] = -(h_list[m_in] - one)
    sq_term_vec[1 + n] = -one

    sos_terms_3b = [
        (Ap_true_bv, p_vec),
        (d_in, u_comp_vec),
        (one / (2 * (one - q)), sq_term_vec),
    ]
    verify_full_pep_certificate(
        h_list, q, "f", K,
        lam_star_in, lam_in_star, lam_pair, sos_terms_3b,
        zero, one, expected_rank=3,
    )
    checked_3b = 1
    return checked_3a, checked_3b


# ---------------------------------------------------------------------------
# Primal 1D Witnesses (ALL (n+2)(n+1) F_{q,1} slacks including minimizer *)
# ---------------------------------------------------------------------------

def verify_1d_fq1_witness(xs, gs, fs, h_list, q, obj_type, expected_val):
    """Verify exact GD dynamics, exact attainment, and ALL (n+2)(n+1) F_{q,1}
    interpolation inequalities Q_{ij}^(q) >= 0 including all minimizer pairs."""
    n = len(h_list)
    assert len(xs) == n + 1 and len(gs) == n + 1 and len(fs) == n + 1
    assert not is_zero_elem(xs[0])
    for i in range(n):
        assert is_zero_elem(xs[i + 1] - (xs[i] - h_list[i] * gs[i])), f"GD step mismatch at {i}"
    zero = q - q
    one = q / q
    pts = [(xs[i], gs[i], fs[i]) for i in range(n + 1)] + [(zero, zero, zero)]
    inv2_1mq = one / (2 * (one - q))
    q_inv_1mq = q / (one - q)
    q_inv2_1mq = q / (2 * (one - q))
    for i in range(n + 2):
        xi_v, gi_v, fi_v = pts[i]
        for j in range(n + 2):
            if i == j:
                continue
            xj_v, gj_v, fj_v = pts[j]
            dx = xi_v - xj_v
            dg = gi_v - gj_v
            q_ij = (
                fi_v - fj_v - gj_v * dx
                - inv2_1mq * dg * dg - q_inv2_1mq * dx * dx + q_inv_1mq * dg * dx
            )
            assert is_nonneg_elem(q_ij), f"F_{{q,1}} interpolation violation Q_{{{i},{j}}} < 0"
    if obj_type == "dist":
        got = (xs[n] * xs[n]) / (xs[0] * xs[0])
    else:
        got = fs[n] / (xs[0] * xs[0])
    assert is_zero_elem(got - expected_val), "Witness attainment mismatch"


def verify_primal_witnesses_and_theorem4():
    """Verify exact 1D witnesses for Theorems 1, 3, and Theorem 4 spike dichotomy."""
    checked = 0
    for w0_rat in [Fraction(2), Fraction(3, 2), Fraction(11, 5), Fraction(7, 3)]:
        field, zero, one, q, xi, z, y, w, s_seq, a_seq, _ = build_silver_exact(w0_rat, max_k=3)

        # 1. Theorem 1: f(x) = q/2 x^2 attains delta(n; q) for all n = 1..12
        for n in range(1, 13):
            h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]
            xs = [one]
            for hi in h_list:
                xs.append(xs[-1] * (one - q * hi))
            gs = [q * xv for xv in xs]
            fs = [q * xv * xv / 2 for xv in xs]
            expected = xs[n] * xs[n]
            verify_1d_fq1_witness(xs, gs, fs, h_list, q, "dist", expected)
            checked += 1

        # 2. Theorem 3 Rows 1 & 3: f(x) = 1/2 x^2 attains tau(n; q) at n = 2, 4, 8, 10
        for n in [2, 4, 8, 10]:
            h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]
            xs = [one]
            for hi in h_list:
                xs.append(xs[-1] * (one - hi))
            gs = list(xs)
            fs = [xv * xv / 2 for xv in xs]
            if n in (2, 4, 8):
                k = {2: 1, 4: 2, 8: 3}[n]
                expected = ((w[k] - one) / (w[k] + one)) ** 2 / 2
            else:
                expected = ((w[3] - one) / (w[3] + one)) ** 2 * ((w[1] - one) / (w[1] + one)) ** 2 / 2
            verify_1d_fq1_witness(xs, gs, fs, h_list, q, "f", expected)
            checked += 1

        # 3. Theorem 3 Row 2: 1D asymmetric F_{q,1} Huber witness at n = 9 (k=3, j=1)
        k, j = 3, 1
        n = (1 << k) + (1 << j) - 1
        h_list = [a_seq[v2(i) + 1] for i in range(1, n + 1)]
        sk, sj = s_seq[k], s_seq[j]
        ak = a_seq[k + 1]
        Sj = one + 2 * sj + q * sj * sj
        r_plus = one / (one + sk)
        r_minus = (ak - one) * r_plus / Sj

        def huber_gf(xv):
            if is_nonneg_elem(xv - r_plus):
                gv = q * xv + (one - q) * r_plus
                fv = q * xv * xv / 2 + (one - q) * r_plus * xv - (one - q) * r_plus * r_plus / 2
            elif is_nonneg_elem(-r_minus - xv):
                gv = q * xv - (one - q) * r_minus
                fv = q * xv * xv / 2 - (one - q) * r_minus * xv - (one - q) * r_minus * r_minus / 2
            else:
                gv = xv
                fv = xv * xv / 2
            return gv, fv

        xs = [one]
        gs, fs = [], []
        for i in range(n):
            gv, fv = huber_gf(xs[-1])
            gs.append(gv)
            fs.append(fv)
            xs.append(xs[-1] - h_list[i] * gv)
        gv, fv = huber_gf(xs[-1])
        gs.append(gv)
        fs.append(fv)
        expected_row2 = ((w[k] - one) / (w[k] + one)) ** 2 / (2 * Sj)
        verify_1d_fq1_witness(xs, gs, fs, h_list, q, "f", expected_row2)
        checked += 1

        # 4. Theorem 4: Exact spike dichotomy check!
        # tau(2^k; q) / tau(2^k - 1; q) = ((1-q)/q) * (4 w_k^2 / (w_k+1)^4) * (1 - q - xi_k^2)
        # Strictly increasing in k with limit (1-q)^2 / (4q).
        ratios = []
        for kk in [1, 2, 3]:
            tau_pow2 = ((w[kk] - one) / (w[kk] + one)) ** 2 / 2
            tau_m1 = one / (2 * (one + 2 * s_seq[kk] + q * s_seq[kk] * s_seq[kk]))
            rat_direct = tau_pow2 / tau_m1
            rat_formula = ((one - q) / q) * (4 * w[kk] * w[kk] / ((w[kk] + one) ** 4)) * (one - q - xi[kk] * xi[kk])
            assert is_zero_elem(rat_direct - rat_formula)
            ratios.append(rat_direct)
        assert is_pos_elem(ratios[1] - ratios[0]) and is_pos_elem(ratios[2] - ratios[1])
        lim_rat = (one - q) * (one - q) / (4 * q)
        assert is_pos_elem(lim_rat - ratios[2])
        # For q = 7/55 < 3 - 2*sqrt(2) (kappa = 55/7 > rho^2): spike at k=3 (tau(8) > tau(7))!
        if w0_rat == Fraction(11, 5):
            assert is_pos_elem(ratios[2] - one), "Expected upward spike tau(8) > tau(7) at q=7/55"
            # While squared distance strictly decreases: delta(8) < delta(7)!
            h8 = [a_seq[v2(i) + 1] for i in range(1, 9)]
            assert is_pos_elem(one - (one - q * h8[7]) ** 2)
        # For q = 1/4 > 3 - 2*sqrt(2) (kappa = 4 < rho^2): no spikes (tau(2^k) < tau(2^k - 1))!
        if w0_rat == Fraction(2):
            for r in ratios:
                assert is_pos_elem(one - r), "Expected no power-of-two spikes at q=1/4"
        checked += 1

    return checked


# ---------------------------------------------------------------------------
# Mandatory AST Zero-Float Audit & Host-Path Hygiene Audit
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
    c_sym = verify_symbolic_identities()
    c_t1 = verify_theorem1_distance()
    c_r1 = verify_theorem3_row1()
    c_r2 = verify_theorem3_row2()
    c_r3a, c_r3b = verify_theorem3_row3()
    c_w = verify_primal_witnesses_and_theorem4()
    host_path_and_json_audit(here)
    print("PASS: AST zero-float self-audit clean (pure stdlib int + Fraction + QuadField)")
    print(f"PASS: Symbolic multivariate polynomial identities over Q: {c_sym} exact identities verified")
    print(f"PASS: Theorem 1 (all-n squared-distance exact PEP Gram + LDL^T): {c_t1} cases verified (n=1..12)")
    print(f"PASS: Theorem 3 Row 1 (n=2^k exact Rank-1 PEP Gram + LDL^T): {c_r1} cases verified")
    print(f"PASS: Theorem 3 Row 2 (n=2^k+2^j-1 exact Rank-1 PEP Gram + LDL^T): {c_r2} cases verified")
    print(f"PASS: Theorem 3 Row 3 (n=2^k+2^j): {c_r3a} Case 3A full PEP Rank-2 LDL^T + {c_r3b} Case 3B Schur LDL^T (n=40, q=1/21) verified")
    print(f"PASS: Primal 1D witnesses (all (n+2)(n+1) F_{{q,1}} slacks incl. minimizer *) & Theorem 4 spike dichotomy: {c_w} checks verified")
    print("PASS: Host-path & prior-art.json hygiene audit clean")


if __name__ == "__main__":
    main()
