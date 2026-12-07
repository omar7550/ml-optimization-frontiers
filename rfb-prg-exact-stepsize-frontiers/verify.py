#!/usr/bin/env python3
"""Exact rational and symbolic polynomial verifier for Malitsky (2015) PRG and
Cevher-Vu (2021) RFB / Semi-RFB exact step-size frontiers (Theorems 1-4).

Pure Python 3 standard library only; exact Fraction, Q(sqrt(2)), univariate Q[x],
and multivariate Q[x_0, ..., x_{m-1}] arithmetic with zero float/complex values
and zero assert statements.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb
import sys


# ============================================================================
# Core Fail-Closed Exact Arithmetic & Polynomial Primitives
# ============================================================================

def require(cond: bool, msg: str) -> None:
    if type(cond) is not bool:
        raise TypeError(f"require() expects strict bool, got {type(cond).__name__}: {msg}")
    if not cond:
        raise ValueError(f"VERIFICATION FAILED: {msg}")


def to_frac(x: object) -> Fraction:
    if isinstance(x, bool):
        raise TypeError(f"bool is not a valid rational number: {x!r}")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"Unsupported exact numeric type {type(x).__name__}: {x!r}")


def F(num: int, den: int = 1) -> Fraction:
    if isinstance(num, bool) or not isinstance(num, int):
        raise TypeError(f"F numerator must be strict int, got {type(num).__name__}")
    if isinstance(den, bool) or not isinstance(den, int):
        raise TypeError(f"F denominator must be strict int, got {type(den).__name__}")
    if den == 0:
        raise ValueError("F denominator cannot be zero")
    return Fraction(num, den)


def div_f(a: object, b: object) -> Fraction:
    fa = to_frac(a)
    fb = to_frac(b)
    if fb == 0:
        raise ValueError("Division by zero in div_f")
    return fa / fb


def mat_validate_square(M: object, name: str = "matrix") -> list[list[Fraction]]:
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError(f"{name} must be a non-empty list/tuple of rows")
    n = len(M)
    out: list[list[Fraction]] = []
    for i, row in enumerate(M):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"{name} row {i} must have length {n}")
        out.append([to_frac(v) for v in row])
    return out


def mat_validate_sym(M: object, name: str = "matrix") -> list[list[Fraction]]:
    A = mat_validate_square(M, name=name)
    n = len(A)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                raise ValueError(
                    f"{name} is not symmetric at ({i},{j}): {A[i][j]} != {A[j][i]}"
                )
    return A


def mat_zero(n: int) -> list[list[Fraction]]:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("Matrix dimension must be a positive int")
    z = F(0)
    return [[z for _ in range(n)] for _ in range(n)]


def mat_add_rank1(M: list[list[Fraction]], coeff: Fraction, vec: list[Fraction]) -> None:
    c = to_frac(coeff)
    n = len(M)
    if len(vec) != n:
        raise ValueError("Vector length mismatch in mat_add_rank1")
    v = [to_frac(x) for x in vec]
    for i in range(n):
        ci = c * v[i]
        if ci == 0:
            continue
        for j in range(n):
            M[i][j] += ci * v[j]


def mat_add_sym_outer(
    M: list[list[Fraction]], coeff: Fraction, u: list[Fraction], v: list[Fraction]
) -> None:
    """Add coeff * (u v^T + v u^T) / 2 to symmetric matrix M, i.e., coeff * <u, v>."""
    c = to_frac(coeff)
    n = len(M)
    if len(u) != n or len(v) != n:
        raise ValueError("Vector length mismatch in mat_add_sym_outer")
    uu = [to_frac(x) for x in u]
    vv = [to_frac(x) for x in v]
    half_c = div_f(c, 2)
    for i in range(n):
        for j in range(n):
            val = uu[i] * vv[j] + vv[i] * uu[j]
            if val != 0:
                M[i][j] += half_c * val


def mat_vec(M: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
    A = mat_validate_square(M, name="mat_vec")
    n = len(A)
    if len(v) != n:
        raise ValueError("Vector length mismatch in mat_vec")
    vv = [to_frac(x) for x in v]
    return [sum((a * b for a, b in zip(row, vv, strict=True)), F(0)) for row in A]


def mat_eq(A: list[list[Fraction]], B: list[list[Fraction]]) -> bool:
    MA = mat_validate_square(A, name="mat_eq_A")
    MB = mat_validate_square(B, name="mat_eq_B")
    if len(MA) != len(MB):
        return False
    for rA, rB in zip(MA, MB, strict=True):
        for x, y in zip(rA, rB, strict=True):
            if x != y:
                return False
    return True


def mat_is_zero(A: list[list[Fraction]]) -> bool:
    MA = mat_validate_square(A, name="mat_is_zero")
    return all(x == 0 for row in MA for x in row)


def ldlt_exact(
    M: object, *, require_pd: bool = True
) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Exact rational L D L^T factorization with strict fail-closed validation."""
    if type(require_pd) is not bool:
        raise TypeError("require_pd must be strict bool")
    A = mat_validate_sym(M, name="ldlt_exact")
    n = len(A)
    L = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    D = [F(0) for _ in range(n)]
    for j in range(n):
        s = sum((L[j][k] * L[j][k] * D[k] for k in range(j)), F(0))
        d = A[j][j] - s
        if require_pd:
            if d <= 0:
                raise ValueError(f"Matrix is not strictly PD: pivot D[{j}] = {d}")
        else:
            if d < 0:
                raise ValueError(f"Matrix is not PSD: pivot D[{j}] = {d}")
        D[j] = d
        for i in range(j + 1, n):
            num = A[i][j] - sum((L[i][k] * L[j][k] * D[k] for k in range(j)), F(0))
            if d == 0:
                if num != 0:
                    raise ValueError(
                        f"Matrix is not PSD: zero pivot D[{j}] with nonzero off-diagonal {num}"
                    )
                L[i][j] = F(0)
            else:
                L[i][j] = num / d

    # Independent reconstruction check L @ diag(D) @ L^T == A
    for i in range(n):
        for j in range(n):
            rec = sum((L[i][k] * D[k] * L[j][k] for k in range(min(i, j) + 1)), F(0))
            if rec != A[i][j]:
                raise ValueError(f"LDL^T reconstruction mismatch at ({i},{j})")
    return L, D


# ============================================================================
# Univariate Exact Polynomials over Q (ascending powers: p[k] is coeff of x^k)
# ============================================================================

Poly = tuple[Fraction, ...]


def p_validate(p: object, name: str = "poly") -> Poly:
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise ValueError(f"{name} must be a non-empty list/tuple of rationals")
    coeffs = [to_frac(c) for c in p]
    while len(coeffs) > 1 and coeffs[-1] == 0:
        coeffs.pop()
    return tuple(coeffs)


def p_const(c: object) -> Poly:
    return (to_frac(c),)


def p_var() -> Poly:
    return (F(0), F(1))


def p_is_zero(p: Poly) -> bool:
    pv = p_validate(p, name="p_is_zero")
    return len(pv) == 1 and pv[0] == 0


def p_deg(p: Poly) -> int:
    pv = p_validate(p, name="p_deg")
    return len(pv) - 1


def p_coeff(p: Poly, k: int) -> Fraction:
    pv = p_validate(p, name="p_coeff")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"p_coeff index must be non-negative int, got {k!r}")
    return pv[k] if k < len(pv) else F(0)


def p_add(a: Poly, b: Poly) -> Poly:
    pa = p_validate(a, name="p_add_a")
    pb = p_validate(b, name="p_add_b")
    m = max(len(pa), len(pb))
    out = [
        (pa[i] if i < len(pa) else F(0)) + (pb[i] if i < len(pb) else F(0))
        for i in range(m)
    ]
    return p_validate(out, name="p_add_out")


def p_sub(a: Poly, b: Poly) -> Poly:
    pa = p_validate(a, name="p_sub_a")
    pb = p_validate(b, name="p_sub_b")
    m = max(len(pa), len(pb))
    out = [
        (pa[i] if i < len(pa) else F(0)) - (pb[i] if i < len(pb) else F(0))
        for i in range(m)
    ]
    return p_validate(out, name="p_sub_out")


def p_scale(p: Poly, s: object) -> Poly:
    pv = p_validate(p, name="p_scale")
    fs = to_frac(s)
    return p_validate([c * fs for c in pv], name="p_scale_out")


def p_mul(a: Poly, b: Poly) -> Poly:
    pa = p_validate(a, name="p_mul_a")
    pb = p_validate(b, name="p_mul_b")
    out = [F(0) for _ in range(len(pa) + len(pb) - 1)]
    for i, ca in enumerate(pa):
        if ca == 0:
            continue
        for j, cb in enumerate(pb):
            if cb != 0:
                out[i + j] += ca * cb
    return p_validate(out, name="p_mul_out")


def p_pow(p: Poly, exp: int) -> Poly:
    pv = p_validate(p, name="p_pow")
    if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
        raise ValueError(f"p_pow exponent must be non-negative int, got {exp!r}")
    res = p_const(1)
    base = pv
    e = exp
    while e > 0:
        if e & 1:
            res = p_mul(res, base)
        e >>= 1
        if e > 0:
            base = p_mul(base, base)
    return res


def p_eval(p: Poly, x: object) -> Fraction:
    pv = p_validate(p, name="p_eval")
    fx = to_frac(x)
    acc = F(0)
    for c in reversed(pv):
        acc = acc * fx + c
    return acc


def p_compose(p: Poly, q: Poly) -> Poly:
    """Return p(q(x))."""
    pv = p_validate(p, name="p_compose_p")
    qv = p_validate(q, name="p_compose_q")
    acc = p_const(0)
    for c in reversed(pv):
        acc = p_add(p_mul(acc, qv), p_const(c))
    return acc


def p_div_exact(num: Poly, den: Poly) -> Poly:
    pn = list(p_validate(num, name="p_div_num"))
    pd = p_validate(den, name="p_div_den")
    if p_is_zero(pd):
        raise ValueError("Division by zero polynomial in p_div_exact")
    deg_d = len(pd) - 1
    lead_d = pd[-1]
    if len(pn) - 1 < deg_d:
        if p_is_zero(tuple(pn)):
            return p_const(0)
        raise ValueError("Non-zero remainder in p_div_exact (deg num < deg den)")
    quot = [F(0) for _ in range(len(pn) - deg_d)]
    for k in range(len(pn) - 1, deg_d - 1, -1):
        coeff = pn[k] / lead_d
        quot[k - deg_d] = coeff
        if coeff != 0:
            for j in range(deg_d + 1):
                pn[k - deg_d + j] -= coeff * pd[j]
    rem = p_validate(pn, name="p_div_rem")
    if not p_is_zero(rem):
        raise ValueError(f"Non-zero remainder in p_div_exact: {rem}")
    return p_validate(quot, name="p_div_quot")


def p_mat_validate_square(M: object, name: str = "poly_matrix") -> list[list[Poly]]:
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise ValueError(f"{name} must be non-empty")
    n = len(M)
    out: list[list[Poly]] = []
    for i, row in enumerate(M):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"{name} row {i} must have length {n}")
        out.append([p_validate(entry, name=f"{name}[{i},{j}]") for j, entry in enumerate(row)])
    return out


def p_mat_validate_sym(M: object, name: str = "poly_matrix") -> list[list[Poly]]:
    A = p_mat_validate_square(M, name=name)
    n = len(A)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                raise ValueError(f"{name} not symmetric at ({i},{j})")
    return A


def p_mat_zero(n: int) -> list[list[Poly]]:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("Poly matrix dimension must be positive int")
    z = p_const(0)
    return [[z for _ in range(n)] for _ in range(n)]


def p_mat_add_rank1(M: list[list[Poly]], coeff: Poly, vec: list[Poly]) -> None:
    cp = p_validate(coeff, name="p_mat_add_rank1_coeff")
    n = len(M)
    if len(vec) != n:
        raise ValueError("Vector length mismatch in p_mat_add_rank1")
    vp = [p_validate(x, name="p_mat_add_rank1_vec") for x in vec]
    for i in range(n):
        ci = p_mul(cp, vp[i])
        if p_is_zero(ci):
            continue
        for j in range(n):
            if not p_is_zero(vp[j]):
                M[i][j] = p_add(M[i][j], p_mul(ci, vp[j]))


def p_mat_add_sym_outer(
    M: list[list[Poly]], coeff: Poly, u: list[Poly], v: list[Poly]
) -> None:
    cp = p_validate(coeff, name="p_mat_add_sym_outer_coeff")
    n = len(M)
    if len(u) != n or len(v) != n:
        raise ValueError("Vector length mismatch in p_mat_add_sym_outer")
    up = [p_validate(x, name="p_mat_add_sym_outer_u") for x in u]
    vp = [p_validate(x, name="p_mat_add_sym_outer_v") for x in v]
    half_c = p_scale(cp, F(1, 2))
    for i in range(n):
        for j in range(n):
            term = p_add(p_mul(up[i], vp[j]), p_mul(vp[i], up[j]))
            if not p_is_zero(term):
                M[i][j] = p_add(M[i][j], p_mul(half_c, term))


def p_det(M: object) -> Poly:
    """Exact division-free determinant of a polynomial matrix via memoized Laplace expansion."""
    A = p_mat_validate_square(M, name="p_det")
    n = len(A)
    memo: dict[tuple[int, int], Poly] = {}

    def rec(row: int, col_mask: int) -> Poly:
        if row == n:
            return p_const(1)
        key = (row, col_mask)
        if key in memo:
            return memo[key]
        acc = p_const(0)
        parity = 0
        for col in range(n):
            bit = 1 << col
            if col_mask & bit:
                continue
            entry = A[row][col]
            if not p_is_zero(entry):
                sub = rec(row + 1, col_mask | bit)
                prod = p_mul(entry, sub)
                if parity & 1:
                    acc = p_sub(acc, prod)
                else:
                    acc = p_add(acc, prod)
            parity += 1
        memo[key] = acc
        return acc

    return rec(0, 0)


def p_submatrix(M: list[list[Poly]], indices: list[int]) -> list[list[Poly]]:
    A = p_mat_validate_square(M, name="p_submatrix")
    n = len(A)
    if len(indices) == 0:
        raise ValueError("p_submatrix requires non-empty indices")
    for idx in indices:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= n:
            raise ValueError(f"Invalid submatrix index: {idx!r}")
    return [[A[i][j] for j in indices] for i in indices]


def bernstein_on(p: Poly, lo: object, hi: object) -> list[Fraction]:
    """Compute exact Bernstein coefficients of p(x) on the closed interval [lo, hi].

    Validates polynomial and strict interval ordering lo < hi BEFORE any fast path.
    """
    pv = p_validate(p, name="bernstein_on_p")
    flo = to_frac(lo)
    fhi = to_frac(hi)
    if flo >= fhi:
        raise ValueError(f"bernstein_on requires lo < hi, got [{flo}, {fhi}]")

    # Reparameterize x = lo + (hi - lo) * s for s in [0, 1]
    q = p_compose(pv, (flo, fhi - flo))
    d = p_deg(q)
    # Pad q to length d + 1
    q_pad = list(q) + [F(0)] * (d + 1 - len(q))
    b: list[Fraction] = []
    for k in range(d + 1):
        val = F(0)
        for j in range(k + 1):
            val += Fraction(comb(k, j), comb(d, j)) * q_pad[j]
        b.append(val)

    # Independent reconstruction check: sum_k b_k C(d,k) s^k (1-s)^(d-k) == q(s)
    s_poly = p_var()
    one_minus_s = (F(1), F(-1))
    rec = p_const(0)
    for k in range(d + 1):
        if b[k] == 0:
            continue
        basis_k = p_mul(p_pow(s_poly, k), p_pow(one_minus_s, d - k))
        rec = p_add(rec, p_scale(basis_k, b[k] * comb(d, k)))
    require(rec == q, "Bernstein basis reconstruction failed")
    return b


def certify_bernstein_pos(p: Poly, lo: object, hi: object, label: str) -> Fraction:
    b = bernstein_on(p, lo, hi)
    m = min(b)
    require(m > 0, f"{label}: minimum Bernstein coeff on [{lo}, {hi}] is {m} <= 0")
    return m


# ============================================================================
# Exact Q(sqrt(2)) Field Arithmetic: (a, b) represents a + b * sqrt(2)
# ============================================================================

Q2 = tuple[Fraction, Fraction]


def q2_validate(x: object, name: str = "q2") -> Q2:
    if not isinstance(x, tuple) or len(x) != 2:
        raise TypeError(f"{name} must be a 2-tuple (a, b), got {type(x).__name__}")
    return (to_frac(x[0]), to_frac(x[1]))


def q2_add(x: Q2, y: Q2) -> Q2:
    ax, bx = q2_validate(x, "q2_add_x")
    ay, by = q2_validate(y, "q2_add_y")
    return (ax + ay, bx + by)


def q2_sub(x: Q2, y: Q2) -> Q2:
    ax, bx = q2_validate(x, "q2_sub_x")
    ay, by = q2_validate(y, "q2_sub_y")
    return (ax - ay, bx - by)


def q2_mul(x: Q2, y: Q2) -> Q2:
    ax, bx = q2_validate(x, "q2_mul_x")
    ay, by = q2_validate(y, "q2_mul_y")
    return (ax * ay + F(2) * bx * by, ax * by + bx * ay)


def q2_inv(x: Q2) -> Q2:
    ax, bx = q2_validate(x, "q2_inv")
    norm = ax * ax - F(2) * bx * bx
    if norm == 0:
        raise ValueError("Division by zero in Q(sqrt(2))")
    return (ax / norm, (-bx) / norm)


def q2_div(x: Q2, y: Q2) -> Q2:
    return q2_mul(x, q2_inv(y))


# ============================================================================
# Exact Sparse Multivariate Polynomials over Q[x_0, ..., x_{m-1}]
# ============================================================================

MPoly = tuple[int, dict[tuple[int, ...], Fraction]]


def mp_validate(p: object, name: str = "mpoly") -> MPoly:
    if not isinstance(p, tuple) or len(p) != 2:
        raise TypeError(f"{name} must be (nvars, terms_dict)")
    nvars, terms = p
    if isinstance(nvars, bool) or not isinstance(nvars, int) or nvars <= 0:
        raise ValueError(f"{name} nvars must be positive int, got {nvars!r}")
    if not isinstance(terms, dict):
        raise TypeError(f"{name} terms must be dict, got {type(terms).__name__}")
    clean: dict[tuple[int, ...], Fraction] = {}
    for exp, coeff in terms.items():
        if not isinstance(exp, tuple) or len(exp) != nvars:
            raise ValueError(f"{name} exponent tuple {exp!r} must have length {nvars}")
        for e in exp:
            if isinstance(e, bool) or not isinstance(e, int) or e < 0:
                raise ValueError(f"{name} exponent must be non-negative int, got {e!r}")
        fc = to_frac(coeff)
        if fc != 0:
            clean[exp] = fc
    return (nvars, clean)


def mp_const(nvars: int, c: object) -> MPoly:
    if isinstance(nvars, bool) or not isinstance(nvars, int) or nvars <= 0:
        raise ValueError("mp_const nvars must be positive int")
    fc = to_frac(c)
    if fc == 0:
        return (nvars, {})
    return (nvars, {tuple(0 for _ in range(nvars)): fc})


def mp_var(nvars: int, idx: int) -> MPoly:
    if isinstance(nvars, bool) or not isinstance(nvars, int) or nvars <= 0:
        raise ValueError("mp_var nvars must be positive int")
    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= nvars:
        raise ValueError(f"mp_var idx {idx!r} out of range for nvars={nvars}")
    exp = tuple(1 if i == idx else 0 for i in range(nvars))
    return (nvars, {exp: F(1)})


def mp_is_zero(p: MPoly) -> bool:
    _, terms = mp_validate(p, "mp_is_zero")
    return len(terms) == 0


def mp_add(a: MPoly, b: MPoly) -> MPoly:
    na, ta = mp_validate(a, "mp_add_a")
    nb, tb = mp_validate(b, "mp_add_b")
    if na != nb:
        raise ValueError(f"mp_add nvars mismatch: {na} != {nb}")
    out = dict(ta)
    for exp, coeff in tb.items():
        val = out.get(exp, F(0)) + coeff
        if val == 0:
            out.pop(exp, None)
        else:
            out[exp] = val
    return (na, out)


def mp_sub(a: MPoly, b: MPoly) -> MPoly:
    na, ta = mp_validate(a, "mp_sub_a")
    nb, tb = mp_validate(b, "mp_sub_b")
    if na != nb:
        raise ValueError(f"mp_sub nvars mismatch: {na} != {nb}")
    out = dict(ta)
    for exp, coeff in tb.items():
        val = out.get(exp, F(0)) - coeff
        if val == 0:
            out.pop(exp, None)
        else:
            out[exp] = val
    return (na, out)


def mp_scale(p: MPoly, s: object) -> MPoly:
    n, tp = mp_validate(p, "mp_scale")
    fs = to_frac(s)
    if fs == 0:
        return (n, {})
    return (n, {exp: coeff * fs for exp, coeff in tp.items()})


def mp_mul(a: MPoly, b: MPoly) -> MPoly:
    na, ta = mp_validate(a, "mp_mul_a")
    nb, tb = mp_validate(b, "mp_mul_b")
    if na != nb:
        raise ValueError(f"mp_mul nvars mismatch: {na} != {nb}")
    out: dict[tuple[int, ...], Fraction] = {}
    for ea, ca in ta.items():
        for eb, cb in tb.items():
            ec = tuple(x + y for x, y in zip(ea, eb, strict=True))
            val = out.get(ec, F(0)) + ca * cb
            if val == 0:
                out.pop(ec, None)
            else:
                out[ec] = val
    return (na, out)


def mp_pow(p: MPoly, exp: int) -> MPoly:
    n, _ = mp_validate(p, "mp_pow")
    if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
        raise ValueError(f"mp_pow exponent must be non-negative int, got {exp!r}")
    res = mp_const(n, 1)
    base = p
    e = exp
    while e > 0:
        if e & 1:
            res = mp_mul(res, base)
        e >>= 1
        if e > 0:
            base = mp_mul(base, base)
    return res


def mp_coeff_var(p: MPoly, var_idx: int, deg: int) -> MPoly:
    """Return coefficient of x_{var_idx}^deg as an MPoly with exponent 0 at var_idx."""
    n, tp = mp_validate(p, "mp_coeff_var")
    if isinstance(var_idx, bool) or not isinstance(var_idx, int) or var_idx < 0 or var_idx >= n:
        raise ValueError(f"mp_coeff_var var_idx {var_idx!r} out of range")
    if isinstance(deg, bool) or not isinstance(deg, int) or deg < 0:
        raise ValueError(f"mp_coeff_var deg must be non-negative int, got {deg!r}")
    out: dict[tuple[int, ...], Fraction] = {}
    for exp, coeff in tp.items():
        if exp[var_idx] == deg:
            new_exp = tuple(0 if i == var_idx else exp[i] for i in range(n))
            out[new_exp] = coeff
    return (n, out)


def mp_unit_vec(nvars: int, n: int, idx: int) -> list[MPoly]:
    return [mp_const(nvars, 1) if i == idx else mp_const(nvars, 0) for i in range(n)]


def mp_lin_comb(terms: list[tuple[MPoly, list[MPoly]]]) -> list[MPoly]:
    require(len(terms) > 0, "mp_lin_comb requires non-empty terms")
    nvars = mp_validate(terms[0][0])[0]
    n = len(terms[0][1])
    out = [mp_const(nvars, 0) for _ in range(n)]
    for coeff, vec in terms:
        cp = mp_validate(coeff)
        for i, val in enumerate(vec):
            out[i] = mp_add(out[i], mp_mul(cp, val))
    return out


def mp_mat_zero(nvars: int, n: int) -> list[list[MPoly]]:
    z = mp_const(nvars, 0)
    return [[z for _ in range(n)] for _ in range(n)]


def mp_mat_add_rank1(M: list[list[MPoly]], coeff: MPoly, vec: list[MPoly]) -> None:
    cp = mp_validate(coeff, "mp_mat_add_rank1_coeff")
    n = len(M)
    if len(vec) != n:
        raise ValueError("Vector length mismatch in mp_mat_add_rank1")
    vp = [mp_validate(x, "mp_mat_add_rank1_vec") for x in vec]
    for i in range(n):
        ci = mp_mul(cp, vp[i])
        if mp_is_zero(ci):
            continue
        for j in range(n):
            if not mp_is_zero(vp[j]):
                M[i][j] = mp_add(M[i][j], mp_mul(ci, vp[j]))


def mp_mat_add_sym_outer(
    M: list[list[MPoly]], coeff: MPoly, u: list[MPoly], v: list[MPoly]
) -> None:
    cp = mp_validate(coeff, "mp_mat_add_sym_outer_coeff")
    n = len(M)
    if len(u) != n or len(v) != n:
        raise ValueError("Vector length mismatch in mp_mat_add_sym_outer")
    up = [mp_validate(x, "mp_mat_add_sym_outer_u") for x in u]
    vp = [mp_validate(x, "mp_mat_add_sym_outer_v") for x in v]
    half_c = mp_scale(cp, F(1, 2))
    for i in range(n):
        for j in range(n):
            term = mp_add(mp_mul(up[i], vp[j]), mp_mul(vp[i], up[j]))
            if not mp_is_zero(term):
                M[i][j] = mp_add(M[i][j], mp_mul(half_c, term))


def mp_mat_is_zero(M: list[list[MPoly]]) -> bool:
    return all(mp_is_zero(entry) for row in M for entry in row)


def mpc_add(a: tuple[MPoly, MPoly], b: tuple[MPoly, MPoly]) -> tuple[MPoly, MPoly]:
    return (mp_add(a[0], b[0]), mp_add(a[1], b[1]))


def mpc_sub(a: tuple[MPoly, MPoly], b: tuple[MPoly, MPoly]) -> tuple[MPoly, MPoly]:
    return (mp_sub(a[0], b[0]), mp_sub(a[1], b[1]))


def mpc_mul(a: tuple[MPoly, MPoly], b: tuple[MPoly, MPoly]) -> tuple[MPoly, MPoly]:
    return (
        mp_sub(mp_mul(a[0], b[0]), mp_mul(a[1], b[1])),
        mp_add(mp_mul(a[0], b[1]), mp_mul(a[1], b[0])),
    )


def mpc_conj(a: tuple[MPoly, MPoly]) -> tuple[MPoly, MPoly]:
    return (a[0], mp_scale(a[1], F(-1)))


def mpc_norm2(a: tuple[MPoly, MPoly]) -> MPoly:
    return mp_add(mp_mul(a[0], a[0]), mp_mul(a[1], a[1]))


def cohn_jury_cleared_mpoly(
    Ac: tuple[MPoly, MPoly], W: tuple[MPoly, MPoly], Bc: tuple[MPoly, MPoly]
) -> tuple[MPoly, MPoly]:
    """Symbolic cleared Cohn-Jury invariants (D1, D2) over Q[x_0, ..., x_{m-1}]."""
    D1 = mp_sub(mpc_norm2(Ac), mpc_norm2(Bc))
    term = mpc_sub(mpc_mul(mpc_conj(Ac), W), mpc_mul(Bc, mpc_conj(W)))
    D2 = mp_sub(mp_mul(D1, D1), mpc_norm2(term))
    return D1, D2


# ============================================================================
# Section 0: Fail-Closed Negative Controls
# ============================================================================

def require_raises(
    exc_types: tuple[type[BaseException], ...], label: str, fn, *args, **kwargs
) -> None:
    raised = False
    try:
        fn(*args, **kwargs)
    except exc_types:
        raised = True
    require(raised, f"Negative control did not raise {exc_types}: {label}")


def run_section_0_negative_controls() -> None:
    print("[Section 0] Running fail-closed negative controls...")
    n_controls = 0

    def check_raises(
        exc_types: tuple[type[BaseException], ...], label: str, fn, *args, **kwargs
    ) -> None:
        nonlocal n_controls
        require_raises(exc_types, label, fn, *args, **kwargs)
        n_controls += 1

    # Reject bool, str, None, list, object in to_frac and F
    for bad in (True, False, "1/2", None, [1], object()):
        check_raises((TypeError,), f"to_frac({bad!r})", to_frac, bad)
    check_raises((TypeError,), "F(True, 1)", F, True, 1)
    check_raises((TypeError,), "F(1, False)", F, 1, False)
    check_raises((ValueError,), "F(1, 0)", F, 1, 0)
    check_raises((ValueError,), "div_f(1, 0)", div_f, 1, 0)

    # require() rejects non-bool and False
    check_raises((TypeError,), "require(1, ...)", require, 1, "non-bool")
    check_raises((ValueError,), "require(1 == 2, ...)", require, 1 == 2, "expected")

    # Matrix validation before fast paths
    check_raises((ValueError,), "empty matrix", mat_validate_sym, [])
    check_raises((ValueError,), "ragged matrix", mat_validate_sym, [[1], [1, 2]])
    check_raises((ValueError,), "asymmetric matrix", mat_validate_sym, [[1, 2], [3, 1]])
    check_raises((TypeError,), "1x1 bool matrix", mat_validate_sym, [[True]])
    check_raises((TypeError,), "1x1 str matrix", mat_validate_sym, [["1"]])

    # ldlt_exact rejects non-PD / non-PSD matrices
    check_raises((ValueError,), "indefinite 2x2", ldlt_exact, [[1, 2], [2, 1]])
    check_raises((ValueError,), "negative 1x1", ldlt_exact, [[-1]])
    check_raises(
        (ValueError,),
        "zero pivot with nonzero offdiag",
        ldlt_exact,
        [[0, 1], [1, 1]],
        require_pd=False,
    )
    check_raises((ValueError,), "singular matrix with require_pd=True", ldlt_exact, [[1, 1], [1, 1]])

    # Polynomial & Bernstein guards before fast paths
    check_raises((ValueError,), "empty poly", p_validate, ())
    check_raises((TypeError,), "bool in poly", p_validate, (True,))
    check_raises((ValueError,), "p_div_exact zero divisor", p_div_exact, (F(1),), (F(0),))
    check_raises(
        (ValueError,),
        "p_div_exact nonzero remainder",
        p_div_exact,
        (F(1), F(0), F(1)),
        (F(1), F(1)),
    )
    # Reversed / degenerate intervals must fail even for constant polynomials!
    check_raises((ValueError,), "bernstein_on reversed constant", bernstein_on, (F(5),), F(2), F(1))
    check_raises((ValueError,), "bernstein_on equal endpoints", bernstein_on, (F(5),), F(1), F(1))
    check_raises((TypeError,), "bernstein_on bool endpoint", bernstein_on, (F(5),), False, F(1))
    # Polynomial dipping negative on [0, 1] must fail certify_bernstein_pos
    neg_poly = p_sub(p_pow((F(-1, 2), F(1)), 2), p_const(F(1, 100)))
    check_raises(
        (ValueError,),
        "certify_bernstein_pos dips negative",
        certify_bernstein_pos,
        neg_poly,
        F(0),
        F(1),
        "neg_poly",
    )
    # Q(sqrt(2)) and multivariate polynomial guards
    check_raises((ValueError,), "q2_inv zero", q2_inv, (F(0), F(0)))
    check_raises((ValueError,), "mp_add nvars mismatch", mp_add, mp_const(1, 1), mp_const(2, 1))
    check_raises((ValueError,), "mp_validate negative exp", mp_validate, (1, {(-1,): F(1)}))
    check_raises((TypeError,), "mp_validate bool coeff", mp_validate, (1, {(0,): True}))
    print(f"  PASS: all {n_controls} fail-closed negative controls raised expected exceptions.")


# ============================================================================
# Shared Hilbert-Space Basis Helpers for 2-Operator and 3-Operator RFB
# ============================================================================

def unit_vec(n: int, idx: int) -> list[Fraction]:
    v = [F(0) for _ in range(n)]
    v[idx] = F(1)
    return v


def lin_comb(terms: list[tuple[Fraction, list[Fraction]]]) -> list[Fraction]:
    require(len(terms) > 0, "lin_comb requires non-empty terms")
    n = len(terms[0][1])
    out = [F(0) for _ in range(n)]
    for coeff, vec in terms:
        c = to_frac(coeff)
        for i, val in enumerate(vec):
            out[i] += c * to_frac(val)
    return out


def p_unit_vec(n: int, idx: int) -> list[Poly]:
    return [p_const(1) if i == idx else p_const(0) for i in range(n)]


def p_lin_comb(terms: list[tuple[Poly, list[Poly]]]) -> list[Poly]:
    require(len(terms) > 0, "p_lin_comb requires non-empty terms")
    n = len(terms[0][1])
    out = [p_const(0) for _ in range(n)]
    for coeff, vec in terms:
        cp = p_validate(coeff)
        for i, val in enumerate(vec):
            out[i] = p_add(out[i], p_mul(cp, val))
    return out


# ============================================================================
# Complex (Gaussian Rational Q[i]) Helpers for 2D Skew-Linear Witnesses
# ============================================================================

def c_add(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] + b[0], a[1] + b[1])


def c_sub(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] - b[0], a[1] - b[1])


def c_mul(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def c_div(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    den = b[0] * b[0] + b[1] * b[1]
    require(den != 0, "Complex division by zero")
    return ((a[0] * b[0] + a[1] * b[1]) / den, (a[1] * b[0] - a[0] * b[1]) / den)


def c_norm2(a: tuple[Fraction, Fraction]) -> Fraction:
    return a[0] * a[0] + a[1] * a[1]


def pc_mul(a: tuple[Poly, Poly], b: tuple[Poly, Poly]) -> tuple[Poly, Poly]:
    return (
        p_sub(p_mul(a[0], b[0]), p_mul(a[1], b[1])),
        p_add(p_mul(a[0], b[1]), p_mul(a[1], b[0])),
    )


def pc_add(a: tuple[Poly, Poly], b: tuple[Poly, Poly]) -> tuple[Poly, Poly]:
    return (p_add(a[0], b[0]), p_add(a[1], b[1]))


def pc_sub(a: tuple[Poly, Poly], b: tuple[Poly, Poly]) -> tuple[Poly, Poly]:
    return (p_sub(a[0], b[0]), p_sub(a[1], b[1]))


def pc_conj(a: tuple[Poly, Poly]) -> tuple[Poly, Poly]:
    return (a[0], p_scale(a[1], F(-1)))


def pc_norm2(a: tuple[Poly, Poly]) -> Poly:
    return p_add(p_mul(a[0], a[0]), p_mul(a[1], a[1]))


def cohn_jury_cleared_poly(
    Ac: tuple[Poly, Poly], W: tuple[Poly, Poly], Bc: tuple[Poly, Poly]
) -> tuple[Poly, Poly]:
    """Return (D1, D2) for cleared characteristic quadratic Ac r^2 + W r + Bc = 0:
    D1 = |Ac|^2 - |Bc|^2, D2 = D1^2 - |conj(Ac)*W - Bc*conj(W)|^2.
    """
    D1 = p_sub(pc_norm2(Ac), pc_norm2(Bc))
    term = pc_sub(pc_mul(pc_conj(Ac), W), pc_mul(Bc, pc_conj(W)))
    D2 = p_sub(p_mul(D1, D1), pc_norm2(term))
    return D1, D2


# ============================================================================
# Section 1: Theorem 1 (PRG/RFB Frontier u < 1/2 & Coupled R-GRFB on [1/2, 2))
# ============================================================================

def verify_theorem_1() -> None:
    print("[Section 1] Verifying Theorem 1 (PRG/RFB u < 1/2 & R-GRFB on rho in [1/2, 2))...")

    # ------------------------------------------------------------------
    # 1.1 Exact symbolic polynomial verification of Eq. (1.6) over Q[rho, u]
    #     and Eq. (1.1) over Q[u]
    # ------------------------------------------------------------------
    # Basis: 0:e_k, 1:d_k, 2:d_{k-1}, 3:d_{k+1}, 4:g_k, 5:g_{k-1}
    # Clear Eq. (1.6) by 2 * rho^3 * (2 - rho) so every entry is a polynomial in Q[rho, u].
    # Variables for MPoly: 0:rho, 1:u
    m_rho = mp_var(2, 0)
    m_u = mp_var(2, 1)
    m_u2 = mp_pow(m_u, 2)
    m_2mr = mp_sub(mp_const(2, 2), m_rho)
    m_1pr = mp_add(mp_const(2, 1), m_rho)
    m_1mr = mp_sub(mp_const(2, 1), m_rho)
    m_rho2 = mp_pow(m_rho, 2)
    m_rho3 = mp_pow(m_rho, 3)
    m_clear = mp_mul(mp_scale(m_rho3, F(2)), m_2mr)  # 2 rho^3 (2 - rho)

    # Cleared Lyapunov coefficients:
    # c1 = (2 + rho + 4 rho^2 - rho^3) / (2 rho^3)
    # c12 = -(2 - rho)(1 + rho) / (2 rho^3)
    # c2 = (2 - rho) / (2 rho^3)
    m_c1_num = mp_add(
        mp_add(mp_const(2, 2), m_rho),
        mp_sub(mp_scale(m_rho2, F(4)), m_rho3),
    )
    m_c1_clr = mp_mul(m_c1_num, m_2mr)
    m_c12_clr = mp_scale(mp_mul(mp_pow(m_2mr, 2), m_1pr), F(-1))
    m_c2_clr = mp_pow(m_2mr, 2)

    me_k = mp_unit_vec(2, 6, 0)
    md_k = mp_unit_vec(2, 6, 1)
    md_km1 = mp_unit_vec(2, 6, 2)
    md_kp1 = mp_unit_vec(2, 6, 3)
    mg_k = mp_unit_vec(2, 6, 4)
    mg_km1 = mp_unit_vec(2, 6, 5)
    me_kp1 = mp_lin_comb([(mp_const(2, 1), me_k), (mp_const(2, 1), md_kp1)])
    mdg_k = mp_lin_comb([(mp_const(2, 1), mg_k), (mp_const(2, -1), mg_km1)])

    M_lhs = mp_mat_zero(2, 6)
    # V_k - V_{k+1} multiplied by m_clear = 2 rho^3 (2 - rho)
    mp_mat_add_rank1(M_lhs, m_clear, me_k)
    mp_mat_add_rank1(M_lhs, mp_scale(m_clear, F(-1)), me_kp1)
    mp_mat_add_sym_outer(M_lhs, mp_scale(m_clear, F(2)), mg_km1, md_k)
    mp_mat_add_sym_outer(M_lhs, mp_scale(m_clear, F(-2)), mg_k, md_kp1)
    mp_mat_add_rank1(M_lhs, m_c1_clr, md_k)
    mp_mat_add_rank1(M_lhs, mp_scale(m_c1_clr, F(-1)), md_kp1)
    mp_mat_add_sym_outer(M_lhs, mp_scale(m_c12_clr, F(2)), md_k, md_km1)
    mp_mat_add_sym_outer(M_lhs, mp_scale(m_c12_clr, F(-2)), md_kp1, md_k)
    mp_mat_add_rank1(M_lhs, m_c2_clr, md_km1)
    mp_mat_add_rank1(M_lhs, mp_scale(m_c2_clr, F(-1)), md_k)

    # Subtract cleared RHS of (1.6) for symbolic (rho, u):
    # 2*rho * A(k+1, *)
    m_rho_a_kp1 = mp_lin_comb([(mp_const(2, -1), md_kp1), (mp_scale(m_rho, F(-1)), mg_k)])
    m_rho_z_kp1 = mp_lin_comb([(m_rho, me_k), (mp_const(2, 1), md_kp1)])
    mp_mat_add_sym_outer(
        M_lhs, mp_scale(mp_mul(m_rho2, m_2mr), F(-4)), m_rho_a_kp1, m_rho_z_kp1
    )

    # (2(rho+1)/rho) * A(k+1, k)
    m_rho_da = mp_lin_comb(
        [(mp_const(2, 1), md_k), (mp_const(2, -1), md_kp1), (mp_scale(m_rho, F(-1)), mdg_k)]
    )
    m_rho_dz = mp_lin_comb([(mp_const(2, 1), md_kp1), (mp_scale(m_1mr, F(-1)), md_k)])
    mp_mat_add_sym_outer(
        M_lhs, mp_scale(mp_mul(m_1pr, m_2mr), F(-4)), m_rho_da, m_rho_dz
    )

    # 2*rho * B(k, *)
    m_rho_y_k = mp_lin_comb([(m_rho, me_k), (mp_const(2, 1), md_k)])
    mp_mat_add_sym_outer(
        M_lhs, mp_scale(mp_mul(m_rho3, m_2mr), F(-4)), mg_k, m_rho_y_k
    )

    # (2/(rho(2-rho))) * B_Lip(k, k-1; u) multiplied by 2 rho^3 (2-rho):
    # = 4 rho^2 * (u^2 ||dy_k||^2 - ||dg_k||^2) = 4 u^2 ||rho dy_k||^2 - 4 rho^2 ||dg_k||^2
    m_rho_dy_k = mp_lin_comb([(m_1pr, md_k), (mp_const(2, -1), md_km1)])
    mp_mat_add_rank1(M_lhs, mp_scale(m_u2, F(-4)), m_rho_dy_k)
    mp_mat_add_rank1(M_lhs, mp_scale(m_rho2, F(4)), mdg_k)

    # Single square: ||2 rho dg_k + (2-rho)(rho+1) d_{k+1} - (2-rho) d_k||^2
    m_sq_vec = mp_lin_comb([
        (mp_scale(m_rho, F(2)), mdg_k),
        (mp_mul(m_2mr, m_1pr), md_kp1),
        (mp_scale(m_2mr, F(-1)), md_k),
    ])
    mp_mat_add_rank1(M_lhs, mp_const(2, -1), m_sq_vec)

    # Slack: (2/(rho(2-rho))) * (u_star(rho)^2 - u^2) ||dy_k||^2 multiplied by 2 rho^3 (2-rho)
    # = ((2-rho)^2 - 4 u^2) ||rho dy_k||^2
    m_slack_coeff = mp_sub(mp_pow(m_2mr, 2), mp_scale(m_u2, F(4)))
    mp_mat_add_rank1(M_lhs, mp_scale(m_slack_coeff, F(-1)), m_rho_dy_k)

    require(mp_mat_is_zero(M_lhs), "Eq (1.6) symbolic Q[rho, u] residual nonzero")

    # Keep univariate rho helpers for Section 1.3
    rho = p_var()
    two_minus_rho = (F(2), F(-1))
    one_plus_rho = (F(1), F(1))
    one_minus_rho = (F(1), F(-1))
    rho2 = p_pow(rho, 2)
    rho3 = p_pow(rho, 3)
    c1_clr = p_mul((F(2), F(1), F(4), F(-1)), two_minus_rho)
    c12_clr = p_scale(p_mul(p_pow(two_minus_rho, 2), one_plus_rho), F(-1))
    c2_clr = p_pow(two_minus_rho, 2)

    # Verify Eq. (1.1) directly at rho = 1 symbolically over Q[u]
    u_var = p_var()
    u2_var = p_pow(u_var, 2)
    M1_u = p_mat_zero(6)
    pe1, pd1, pdm1_1, pdp1_1, pg1, pgm1_1 = [p_unit_vec(6, idx) for idx in range(6)]
    pekp1_1 = p_lin_comb([(p_const(1), pe1), (p_const(1), pdp1_1)])
    pdgk_1 = p_lin_comb([(p_const(1), pg1), (p_const(-1), pgm1_1)])
    pdyk_1 = p_lin_comb([(p_const(2), pd1), (p_const(-1), pdm1_1)])
    p_mat_add_rank1(M1_u, p_const(1), pe1)
    p_mat_add_rank1(M1_u, p_const(-1), pekp1_1)
    p_mat_add_sym_outer(M1_u, p_const(2), pgm1_1, pd1)
    p_mat_add_sym_outer(M1_u, p_const(-2), pg1, pdp1_1)
    p_mat_add_rank1(M1_u, p_const(3), pd1)
    p_mat_add_rank1(M1_u, p_const(-3), pdp1_1)
    p_mat_add_sym_outer(M1_u, p_const(-2), pd1, pdm1_1)
    p_mat_add_sym_outer(M1_u, p_const(2), pdp1_1, pd1)
    p_mat_add_rank1(M1_u, p_const(F(1, 2)), pdm1_1)
    p_mat_add_rank1(M1_u, p_const(F(-1, 2)), pd1)
    p_mat_add_sym_outer(
        M1_u, p_const(-2), p_lin_comb([(p_const(-1), pdp1_1), (p_const(-1), pg1)]), pekp1_1
    )
    p_mat_add_sym_outer(
        M1_u,
        p_const(-4),
        p_lin_comb([(p_const(1), pd1), (p_const(-1), pdp1_1), (p_const(-1), pdgk_1)]),
        pdp1_1,
    )
    p_mat_add_sym_outer(M1_u, p_const(-2), pg1, p_lin_comb([(p_const(1), pe1), (p_const(1), pd1)]))
    p_mat_add_rank1(M1_u, p_scale(u2_var, F(-2)), pdyk_1)
    p_mat_add_rank1(M1_u, p_const(2), pdgk_1)
    p_mat_add_rank1(
        M1_u,
        p_const(-2),
        p_lin_comb([(p_const(1), pdgk_1), (p_const(1), pdp1_1), (p_const(F(-1, 2)), pd1)]),
    )
    p_mat_add_rank1(M1_u, p_scale(p_sub(p_const(1), p_scale(u2_var, F(4))), F(-1, 2)), pdyk_1)
    for i in range(6):
        for j in range(6):
            require(p_is_zero(M1_u[i][j]), f"Eq (1.1) Q[u] residual nonzero at ({i},{j})")
    print("  PASS: Eq (1.6) verified symbolically over Q[rho, u] and Eq (1.1) over Q[u] (zero residual).")

    # ------------------------------------------------------------------
    # 1.2 Exact Q(1) = L D L^T check for Eq. (1.2)
    # ------------------------------------------------------------------
    # State basis: 0:e_k, 1:d_k, 2:d_{k-1}, 3:g_{k-1}
    Q1 = mat_zero(4)
    se, sd, sdm1, sg = [unit_vec(4, i) for i in range(4)]
    # P(1)
    mat_add_rank1(Q1, F(1), se)
    mat_add_sym_outer(Q1, F(2), sg, sd)
    mat_add_rank1(Q1, F(3), sd)
    mat_add_sym_outer(Q1, F(-2), sd, sdm1)
    mat_add_rank1(Q1, F(1, 2), sdm1)
    # Subtract (1/2) A(k,*) + (1/2) B(k-1,*) + 1 * B_Lip(k-1,*; 1/2)
    # A(k,*): (-d_k - g_{k-1}) . e_k
    mat_add_sym_outer(Q1, F(-1, 2), lin_comb([(F(-1), sd), (F(-1), sg)]), se)
    # B(k-1,*): g_{k-1} . (e_k - d_k + d_{k-1})
    y_km1 = lin_comb([(F(1), se), (F(-1), sd), (F(1), sdm1)])
    mat_add_sym_outer(Q1, F(-1, 2), sg, y_km1)
    # B_Lip(k-1,*; 1/2): (1/4)||y_{k-1}||^2 - ||g_{k-1}||^2
    mat_add_rank1(Q1, F(-1, 4), y_km1)
    mat_add_rank1(Q1, F(1), sg)

    Q1_expected = [
        [F(3, 4), F(1, 2), F(-1, 4), F(0)],
        [F(1, 2), F(11, 4), F(-3, 4), F(5, 4)],
        [F(-1, 4), F(-3, 4), F(1, 4), F(-1, 4)],
        [F(0), F(5, 4), F(-1, 4), F(1)],
    ]
    require(mat_eq(Q1, Q1_expected), "Q(1) does not match printed matrix in proof.md")
    L1, D1 = ldlt_exact(Q1, require_pd=True)
    D1_expected = [F(3, 4), F(29, 12), F(3, 116), F(1, 4)]
    L1_expected = [
        [F(1), F(0), F(0), F(0)],
        [F(2, 3), F(1), F(0), F(0)],
        [F(-1, 3), F(-7, 29), F(1), F(0)],
        [F(0), F(15, 29), F(2), F(1)],
    ]
    require(D1 == D1_expected, f"Q(1) pivots mismatch: {D1} != {D1_expected}")
    require(mat_eq(L1, L1_expected), "Q(1) unit lower-triangular factor L mismatch")
    print(f"  PASS: Eq (1.2) exact LDL^T pivots {D1} and factor L verified.")

    # ------------------------------------------------------------------
    # 1.3 Unsplit-interval Bernstein coercivity of Q(rho) on rho in [1/2, 2]
    # ------------------------------------------------------------------
    # Clear Q(rho) by 4 * rho^3 * (2 - rho)
    # m_A = (2-rho)^2/2, m_B = (2-rho)^2/2, m_L = 1/(2-rho), u_star = (2-rho)/2
    clr4 = p_mul(p_scale(rho3, F(4)), two_minus_rho)
    Qrho = p_mat_zero(4)
    pe, pd, pdm1, pg = [p_unit_vec(4, i) for i in range(4)]
    # 4 rho^3 (2-rho) P(rho)
    p_mat_add_rank1(Qrho, clr4, pe)
    p_mat_add_sym_outer(Qrho, p_scale(clr4, F(2)), pg, pd)
    p_mat_add_rank1(Qrho, p_scale(c1_clr, F(2)), pd)
    p_mat_add_sym_outer(Qrho, p_scale(c12_clr, F(4)), pd, pdm1)
    p_mat_add_rank1(Qrho, p_scale(c2_clr, F(2)), pdm1)

    # -4 rho^3 (2-rho) * ((2-rho)^2/2) * A(k,*)
    # rho a_k = -d_k - rho g_{k-1}, rho (z_k - x*) = rho e_k + (1 - rho) d_k
    # factor: -2 rho (2-rho)^3
    rho_ak = p_lin_comb([(p_const(-1), pd), (p_scale(rho, F(-1)), pg)])
    rho_zk = p_lin_comb([(rho, pe), (one_minus_rho, pd)])
    p_mat_add_sym_outer(
        Qrho, p_scale(p_mul(rho, p_pow(two_minus_rho, 3)), F(-2)), rho_ak, rho_zk
    )

    # -4 rho^3 (2-rho) * ((2-rho)^2/2) * B(k-1,*)
    # rho (y_{k-1} - x*) = rho e_k - rho d_k + d_{k-1}
    # factor: -2 rho^2 (2-rho)^3
    rho_ykm1 = p_lin_comb([(rho, pe), (p_scale(rho, F(-1)), pd), (p_const(1), pdm1)])
    p_mat_add_sym_outer(
        Qrho, p_scale(p_mul(rho2, p_pow(two_minus_rho, 3)), F(-2)), pg, rho_ykm1
    )

    # -4 rho^3 (2-rho) * (1/(2-rho)) * ( ((2-rho)^2/4) ||y_{k-1}-x*||^2 - ||g_{k-1}||^2 )
    # = -rho (2-rho)^2 ||rho (y_{k-1}-x*)||^2 + 4 rho^3 ||g_{k-1}||^2
    p_mat_add_rank1(Qrho, p_scale(p_mul(rho, p_pow(two_minus_rho, 2)), F(-1)), rho_ykm1)
    p_mat_add_rank1(Qrho, p_scale(rho3, F(4)), pg)

    p_mat_validate_sym(Qrho, name="Qrho_cleared")
    expected_specs = [
        (3, 1, 1, F(5, 2)),
        (3, 2, 5, F(471, 32)),
        (7, 5, 1, F(2)),
        (10, 5, 5, F(19, 8)),
    ]
    for k_idx, (ak, bk, exp_deg, exp_min) in enumerate(expected_specs, start=1):
        det_k = p_det(p_submatrix(Qrho, list(range(k_idx))))
        fac = p_mul(p_pow(rho, ak), p_pow(two_minus_rho, bk))
        Pk = p_div_exact(det_k, fac)
        require(p_deg(Pk) == exp_deg, f"Q(rho) minor {k_idx} degree {p_deg(Pk)} != {exp_deg}")
        bmin = certify_bernstein_pos(Pk, F(1, 2), F(2), f"Q(rho) P_{k_idx}")
        require(bmin == exp_min, f"Q(rho) P_{k_idx} min Bernstein {bmin} != {exp_min}")
    # Also verify exact sign-change determinant c1*c2 - c12^2 = (2-rho)(2*rho-1)/(2 rho^5)
    # Cleared by 4 rho^6: (2 + rho + 4 rho^2 - rho^3)(2 - rho) - (2 - rho)^2 (1 + rho)^2
    det_c = p_sub(
        p_mul((F(2), F(1), F(4), F(-1)), two_minus_rho),
        p_mul(p_pow(two_minus_rho, 2), p_pow(one_plus_rho, 2)),
    )
    det_c_exp = p_mul(p_scale(rho, F(2)), p_mul(two_minus_rho, (F(-1), F(2))))
    require(det_c == det_c_exp, "c1*c2 - c12^2 sign-change formula mismatch")
    print("  PASS: Eq (1.7) unsplit Bernstein minima [5/2, 471/32, 2, 19/8] certified on [1/2, 2].")

    # ------------------------------------------------------------------
    # 1.4 Lemma 2.1 convexity & Eq (1.4) ergodic-gap algebra
    # ------------------------------------------------------------------
    # Check 3||d_{K+1}||^2 - 2<d_{K+1}, d_K> + (1/2)||d_K||^2 == ||d_{K+1}||^2 + (1/2)||2 d_{K+1} - d_K||^2
    E_lhs = [[F(3), F(-1)], [F(-1), F(1, 2)]]
    E_rhs = mat_zero(2)
    mat_add_rank1(E_rhs, F(1), [F(1), F(0)])
    mat_add_rank1(E_rhs, F(1, 2), [F(2), F(-1)])
    require(mat_eq(E_lhs, E_rhs), "Ergodic gap V_{K+1}(x) square identity failed")

    # Check Lemma 2.1 identity: for d_k = (1/(1+rho)) d_{k-1} + (rho/(1+rho)) dy_k,
    # (1+rho)^2 ( (1/(1+rho))||d_{k-1}||^2 + (rho/(1+rho))||dy_k||^2 - ||d_k||^2 ) = rho ||d_{k-1} - dy_k||^2 >= 0
    L21 = p_mat_zero(2)
    v_dm1, v_dy = p_unit_vec(2, 0), p_unit_vec(2, 1)
    p_mat_add_rank1(L21, one_plus_rho, v_dm1)
    p_mat_add_rank1(L21, p_mul(rho, one_plus_rho), v_dy)
    dk_scaled = p_lin_comb([(p_const(1), v_dm1), (rho, v_dy)])
    p_mat_add_rank1(L21, p_const(-1), dk_scaled)
    L21_exp = p_mat_zero(2)
    p_mat_add_rank1(L21_exp, rho, p_lin_comb([(p_const(1), v_dm1), (p_const(-1), v_dy)]))
    for i in range(2):
        for j in range(2):
            require(L21[i][j] == L21_exp[i][j], "Lemma 2.1 convexity identity failed")
    print("  PASS: Lemma 2.1 and Eq (1.4) ergodic-gap algebra verified identically.")

    # ------------------------------------------------------------------
    # 1.5 Coupling necessity C2(g) over Q[rho, theta, g, u] &
    #     zero-gap tightness D2(rho, u) over Q[rho, u]
    # ------------------------------------------------------------------
    # Symbolic 4-variable check over Q[rho, theta, g, u] (indices 0:rho, 1:theta, 2:g, 3:u)
    s_rho = mp_var(4, 0)
    s_theta = mp_var(4, 1)
    s_g = mp_var(4, 2)
    s_u = mp_var(4, 3)
    s_delta = mp_sub(mp_mul(s_rho, s_theta), mp_const(4, 1))
    s_2mr = mp_sub(mp_const(4, 2), s_rho)
    s_1mr = mp_sub(mp_const(4, 1), s_rho)
    s_1pt = mp_add(mp_const(4, 1), s_theta)

    Ac_sym = (mp_const(4, 1), mp_mul(s_g, s_u))
    Bc_sym = (mp_const(4, 0), mp_scale(mp_mul(mp_mul(s_rho, s_theta), s_u), F(-1)))
    W_imag = mp_mul(mp_sub(mp_mul(s_rho, s_1pt), mp_mul(s_1mr, s_g)), s_u)
    W_sym = (mp_const(4, -1), W_imag)
    _, D2_sym = cohn_jury_cleared_mpoly(Ac_sym, W_sym, Bc_sym)

    require(mp_is_zero(mp_coeff_var(D2_sym, 3, 0)), "Symbolic Cohn-Jury u^0 term nonzero")
    require(mp_is_zero(mp_coeff_var(D2_sym, 3, 1)), "Symbolic Cohn-Jury u^1 term nonzero")
    C2_actual = mp_coeff_var(D2_sym, 3, 2)
    s_gp1 = mp_add(s_g, mp_const(4, 1))
    C2_expected = mp_mul(
        mp_mul(s_rho, s_gp1),
        mp_add(mp_mul(s_2mr, s_gp1), mp_scale(s_delta, F(2))),
    )
    require(C2_actual == C2_expected, "Symbolic C2(g) mismatch in Q[rho, theta, g]")

    # Midpoint substitution g_mid = -1 - delta/(2-rho), cleared by (2-rho)^2 in Q[rho, theta]:
    # (2-rho)*(g_mid + 1) = -delta => (2-rho)^2 * C2(g_mid) = rho * (-delta) * (-delta + 2*delta) * (2-rho)
    # Wait: (2-rho)^2 * rho * (g+1) * ((2-rho)(g+1) + 2*delta) with (2-rho)(g+1) = -delta gives
    # rho * (-delta) * (-delta + 2*delta) * (2-rho) = -rho * (2-rho) * delta^2!
    r2_rho = mp_var(2, 0)
    r2_theta = mp_var(2, 1)
    r2_2mr = mp_sub(mp_const(2, 2), r2_rho)
    r2_delta = mp_sub(mp_mul(r2_rho, r2_theta), mp_const(2, 1))
    # Compute (2-rho)^2 * C2(-1 - delta/(2-rho)) directly from (2-rho)*(g+1) = -delta:
    r2_gp1_clr = mp_scale(r2_delta, F(-1))
    r2_c2_mid_clr = mp_mul(
        mp_mul(r2_rho, r2_gp1_clr),
        mp_mul(r2_2mr, mp_add(r2_gp1_clr, mp_scale(r2_delta, F(2)))),
    )
    r2_c2_mid_exp = mp_scale(mp_mul(mp_mul(r2_rho, r2_2mr), mp_pow(r2_delta, 2)), F(-1))
    require(r2_c2_mid_clr == r2_c2_mid_exp, "Symbolic C2(g_mid) formula mismatch in Q[rho, theta]")

    # Concrete small-u divergence witness checks at sample off-hyperbola (rho, theta) pairs
    u_poly = p_var()
    for rho_v in (F(1, 3), F(1, 2), F(1), F(3, 2), F(7, 4)):
        for theta_v in (F(0), F(1, 2), F(1), F(3, 2), F(5, 2)):
            delta_v = rho_v * theta_v - F(1)
            if delta_v == 0:
                continue
            g_mid = F(-1) - delta_v / (F(2) - rho_v)
            Ac = (p_const(1), p_scale(u_poly, g_mid))
            Bc = (p_const(0), p_scale(u_poly, -rho_v * theta_v))
            W = (
                p_const(-1),
                p_scale(u_poly, rho_v * (F(1) + theta_v) - (F(1) - rho_v) * g_mid),
            )
            _, D2_u = cohn_jury_cleared_poly(Ac, W, Bc)
            u_small = F(1, 1000)
            while p_eval(D2_u, u_small) >= 0:
                u_small = u_small * F(1, 10)
                require(u_small > F(1, 10**18), "Failed to find small-u divergence")
            require(p_eval(D2_u, u_small) < 0, "Expected D2(u_small) < 0")

    # Symbolic 2-variable tightness along theta = 1/rho, g = rho/(2-rho) over Q[rho, u]:
    # Clear Ac, W, Bc by (2 - rho) so D2 scales by (2 - rho)^4:
    # Ac_clr = (2 - rho) + i * rho * u
    # Bc_clr = -i * (2 - rho) * u
    # W_clr = -(2 - rho) + i * ((1 + rho)(2 - rho) - (1 - rho) rho) * u
    Ac_t = (m_2mr, mp_mul(m_rho, m_u))
    Bc_t = (mp_const(2, 0), mp_scale(mp_mul(m_2mr, m_u), F(-1)))
    W_t_im = mp_mul(mp_sub(mp_mul(m_1pr, m_2mr), mp_mul(m_1mr, m_rho)), m_u)
    W_t = (mp_scale(m_2mr, F(-1)), W_t_im)
    _, D2_t_clr = cohn_jury_cleared_mpoly(Ac_t, W_t, Bc_t)
    # Expected: (2 - rho)^4 * (4 rho u^2 / (2 - rho)^3) * ((2 - rho) - 2u)((2 - rho) + 2u)
    #         = 4 * rho * (2 - rho) * u^2 * ((2 - rho)^2 - 4 u^2)
    D2_t_exp = mp_mul(
        mp_scale(mp_mul(mp_mul(m_rho, m_2mr), m_u2), F(4)),
        mp_sub(mp_pow(m_2mr, 2), mp_scale(m_u2, F(4))),
    )
    require(D2_t_clr == D2_t_exp, "Symbolic tightness D2(rho, u) mismatch in Q[rho, u]")

    # Symbolic period-4 root r = -i at u = (2 - rho)/2 in Q[rho]:
    # Cleared by 2: (2 + i rho)*(-1) + (-2 + i*(rho*(1-rho) - (1+rho)*(2-rho)))*(-i) + (-i*(2-rho))
    Ac_p4 = (p_const(2), rho)
    W_p4 = (
        p_const(-2),
        p_sub(p_mul(one_plus_rho, two_minus_rho), p_mul(rho, one_minus_rho)),
    )
    Bc_p4 = (p_const(0), p_scale(two_minus_rho, F(-1)))
    r_mi_p = (p_const(0), p_const(-1))
    val_p4 = pc_add(pc_add(pc_mul(Ac_p4, pc_mul(r_mi_p, r_mi_p)), pc_mul(W_p4, r_mi_p)), Bc_p4)
    require(p_is_zero(val_p4[0]) and p_is_zero(val_p4[1]), "Symbolic period-4 root r=-i failed in Q[rho]")
    print("  PASS: Coupling necessity C2(g) over Q[rho,theta,g,u] and tightness D2(rho,u) over Q[rho,u] verified.")

    # ------------------------------------------------------------------
    # 1.6 Exact rational trajectory replays (linear skew + nonlinear orthant PRG)
    # ------------------------------------------------------------------
    for rho_v in (F(1, 2), F(1), F(3, 2)):
        theta_v = F(1) / rho_v
        u_star = (F(2) - rho_v) / F(2)
        g_v = rho_v / (F(2) - rho_v)
        c1_v = (F(2) + rho_v + F(4) * rho_v**2 - rho_v**3) / (F(2) * rho_v**3)
        c12_v = -(F(2) - rho_v) * (F(1) + rho_v) / (F(2) * rho_v**3)
        c2_v = (F(2) - rho_v) / (F(2) * rho_v**3)

        def run_linear_skew(u_v: Fraction, steps: int) -> list[tuple[Fraction, Fraction]]:
            xs: list[tuple[Fraction, Fraction]] = [(F(0), F(1)), (F(1), F(0))]  # x_{-1}, x_0
            den_A = (F(1), g_v * u_v)
            for _ in range(steps):
                xk = xs[-1]
                xkm1 = xs[-2]
                yk = (
                    (F(1) + theta_v) * xk[0] - theta_v * xkm1[0],
                    (F(1) + theta_v) * xk[1] - theta_v * xkm1[1],
                )
                # B y_k = i y_k = (-y_k[1], y_k[0])
                rhs = (xk[0] + u_v * yk[1], xk[1] - u_v * yk[0])
                zkp1 = c_div(rhs, den_A)
                xkp1 = (
                    (F(1) - rho_v) * xk[0] + rho_v * zkp1[0],
                    (F(1) - rho_v) * xk[1] + rho_v * zkp1[1],
                )
                xs.append(xkp1)
            return xs

        # Below boundary: monotone V_k decay and norm shrink
        u_sub = u_star * F(9, 10)
        xs_sub = run_linear_skew(u_sub, 25)
        Vs = []
        for k in range(1, 25):
            # xs[k+1] is x_k because xs[0] = x_{-1}
            xk = xs_sub[k + 1]
            xkm1 = xs_sub[k]
            xkm2 = xs_sub[k - 1]
            dk = c_sub(xk, xkm1)
            dkm1 = c_sub(xkm1, xkm2)
            ykm1 = (
                (F(1) + theta_v) * xkm1[0] - theta_v * xkm2[0],
                (F(1) + theta_v) * xkm1[1] - theta_v * xkm2[1],
            )
            gkm1 = (-u_sub * ykm1[1], u_sub * ykm1[0])
            Vk = (
                c_norm2(xk)
                + F(2) * (gkm1[0] * dk[0] + gkm1[1] * dk[1])
                + c1_v * c_norm2(dk)
                + F(2) * c12_v * (dk[0] * dkm1[0] + dk[1] * dkm1[1])
                + c2_v * c_norm2(dkm1)
            )
            require(Vk > 0, f"V_k not positive at rho={rho_v}, k={k}")
            Vs.append(Vk)
        for k in range(len(Vs) - 1):
            require(Vs[k + 1] < Vs[k], f"V_k did not strictly decrease at rho={rho_v}, k={k}")
        require(c_norm2(xs_sub[-1]) < c_norm2(xs_sub[1]), "Sub-boundary iterate did not shrink")

        # At boundary: exact period-4 orbit from x_{-1} = i, x_0 = 1
        xs_bd = run_linear_skew(u_star, 12)
        for k in range(1, 9):
            require(xs_bd[k + 4] == xs_bd[k], f"Exact period-4 orbit failed at rho={rho_v}")

        # Above boundary: strict exponential growth
        u_sup = u_star * F(11, 10)
        xs_sup = run_linear_skew(u_sup, 40)
        require(
            c_norm2(xs_sup[-1]) > F(10) * c_norm2(xs_sup[1]),
            f"Super-boundary trajectory failed to diverge at rho={rho_v}",
        )

    # Nonlinear PRG replay on C = R_+^2 strictly inside (sqrt(2)-1, 1/2): u = 9/20 and u = 49/100
    # Take B(x) = J x + (1, -1) -> B is 1-Lipschitz, monotone; x* = (1, 0) in C satisfies
    # B(x*) = (0, 1) + (1, -1) = (1, 0) in -N_C(x*)? Wait: we need -B(x*) in N_C(x*) = {v: v1=0, v2<=0}.
    # Set B(x) = J x + (0, 1): at x* = (1, 0) in C, B(x*) = (0, 2)? Wait: J(1,0) = (0,1), so
    # B(1,0) = (0, 2) -> -B(1,0) = (0, -2) in N_{R_+^2}(1, 0)! Check: <(0,-2), (u1-1, u2)> = -2 u2 <= 0 for all u in R_+^2!
    for u_nl in (F(9, 20), F(49, 100)):
        x_star = (F(1), F(0))
        B_star = (F(0), F(2))
        xs_nl: list[tuple[Fraction, Fraction]] = [(F(2), F(3)), (F(0), F(1))]  # x_{-1}, x_0
        for _ in range(45):
            xk = xs_nl[-1]
            xkm1 = xs_nl[-2]
            yk = (F(2) * xk[0] - xkm1[0], F(2) * xk[1] - xkm1[1])
            Byk = (-yk[1], yk[0] + F(1))
            cand = (xk[0] - u_nl * Byk[0], xk[1] - u_nl * Byk[1])
            xkp1 = (cand[0] if cand[0] > 0 else F(0), cand[1] if cand[1] > 0 else F(0))
            xs_nl.append(xkp1)
        prev_V = None
        for k in range(1, 44):
            xk = xs_nl[k + 1]
            xkm1 = xs_nl[k]
            xkm2 = xs_nl[k - 1]
            ek = c_sub(xk, x_star)
            dk = c_sub(xk, xkm1)
            dkm1 = c_sub(xkm1, xkm2)
            ykm1 = (F(2) * xkm1[0] - xkm2[0], F(2) * xkm1[1] - xkm2[1])
            Bykm1 = (-ykm1[1], ykm1[0] + F(1))
            gkm1 = (u_nl * (Bykm1[0] - B_star[0]), u_nl * (Bykm1[1] - B_star[1]))
            Vk = (
                c_norm2(ek)
                + F(2) * (gkm1[0] * dk[0] + gkm1[1] * dk[1])
                + F(3) * c_norm2(dk)
                - F(2) * (dk[0] * dkm1[0] + dk[1] * dkm1[1])
                + F(1, 2) * c_norm2(dkm1)
            )
            require(Vk >= 0, f"Nonlinear PRG V_k < 0 at u={u_nl}, k={k}")
            if prev_V is not None:
                require(Vk <= prev_V, f"Nonlinear PRG V_k increased at u={u_nl}, k={k}")
            prev_V = Vk
        require(
            c_norm2(c_sub(xs_nl[-1], x_star)) < c_norm2(c_sub(xs_nl[1], x_star)),
            f"Nonlinear PRG did not approach x* at u={u_nl}",
        )
    print("  PASS: Linear skew and nonlinear orthant PRG trajectory replays verified.")


# ============================================================================
# Section 2: Theorem 2 (Cocoercive RFB Exact Frontier u < 2/3)
# ============================================================================

def verify_theorem_2() -> None:
    print("[Section 2] Verifying Theorem 2 (Cocoercive RFB exact frontier u < 2/3)...")

    # 2.1 Coercivity of V_k^coc on (d_k, d_{k-1})
    P_d = [[F(4, 3), F(-1, 6)], [F(-1, 6), F(1, 2)]]
    L_d, D_d = ldlt_exact(P_d, require_pd=True)
    require(D_d == [F(4, 3), F(23, 48)], f"V_coc (d_k, d_{{k-1}}) pivots mismatch: {D_d}")
    require(L_d[1][0] == F(-1, 8), f"V_coc L[1][0] mismatch: {L_d[1][0]}")

    # 2.2 Exact 6x6 identity at u = 2/3 -> zero e_k row/col + exact 5x5 M_coc + 4-square LDL^T
    # Basis: 0:e_k, 1:d_k, 2:d_{k-1}, 3:d_{k+1}, 4:g_k, 5:g_{k-1}
    ev = [unit_vec(6, i) for i in range(6)]
    ek, dk, dkm1, dkp1, gk, gkm1 = ev
    ekp1 = lin_comb([(F(1), ek), (F(1), dkp1)])
    dgk = lin_comb([(F(1), gk), (F(-1), gkm1)])
    dyk = lin_comb([(F(2), dk), (F(-1), dkm1)])

    M6 = mat_zero(6)
    # V_k^coc - V_{k+1}^coc
    mat_add_rank1(M6, F(1), ek)
    mat_add_rank1(M6, F(-1), ekp1)
    mat_add_rank1(M6, F(4, 3), dk)
    mat_add_rank1(M6, F(-4, 3), dkp1)
    mat_add_sym_outer(M6, F(-1, 3), dk, dkm1)
    mat_add_sym_outer(M6, F(1, 3), dkp1, dk)
    mat_add_rank1(M6, F(1, 2), dkm1)
    mat_add_rank1(M6, F(-1, 2), dk)
    mat_add_rank1(M6, F(1, 2), gkm1)
    mat_add_rank1(M6, F(-1, 2), gk)

    # Subtract 2 A(k+1,*) + 3 A(k+1,k) + 2 B_coc(k,*; 2/3) + (2/3) B_coc(k,k-1; 2/3)
    mat_add_sym_outer(M6, F(-2), lin_comb([(F(-1), dkp1), (F(-1), gk)]), ekp1)
    mat_add_sym_outer(M6, F(-3), lin_comb([(F(1), dk), (F(-1), dkp1), (F(-1), dgk)]), dkp1)
    mat_add_sym_outer(M6, F(-2), gk, lin_comb([(F(1), ek), (F(1), dk)]))
    mat_add_rank1(M6, F(3), gk)  # -2 * (-3/2) ||g_k||^2
    mat_add_sym_outer(M6, F(-2, 3), dgk, dyk)
    mat_add_rank1(M6, F(1), dgk)  # -(2/3) * (-3/2) ||dg_k||^2

    # Check row/col 0 (e_k) is identically zero
    for j in range(6):
        require(M6[0][j] == 0 and M6[j][0] == 0, f"M6 e_k entry nonzero at {j}")

    M_coc = [[M6[i][j] for j in range(1, 6)] for i in range(1, 6)]
    M_coc_expected = [
        [F(5, 6), F(-1, 6), F(-4, 3), F(-5, 3), F(2, 3)],
        [F(-1, 6), F(1, 2), F(0), F(1, 3), F(-1, 3)],
        [F(-4, 3), F(0), F(8, 3), F(5, 2), F(-3, 2)],
        [F(-5, 3), F(1, 3), F(5, 2), F(7, 2), F(-1)],
        [F(2, 3), F(-1, 3), F(-3, 2), F(-1), F(3, 2)],
    ]
    require(mat_eq(M_coc, M_coc_expected), "M_coc does not match printed matrix in proof.md")

    L_coc, D_coc = ldlt_exact(M_coc, require_pd=False)
    D_coc_expected = [F(5, 6), F(7, 15), F(8, 21), F(3, 32), F(0)]
    require(D_coc == D_coc_expected, f"M_coc pivots mismatch: {D_coc}")

    # Direct verification of Eq (2.3) 4-square formula
    S_coc = mat_zero(5)
    mat_add_rank1(S_coc, F(5, 6), [F(1), F(-1, 5), F(-8, 5), F(-2), F(4, 5)])
    mat_add_rank1(S_coc, F(7, 15), [F(0), F(1), F(-4, 7), F(0), F(-3, 7)])
    mat_add_rank1(S_coc, F(8, 21), [F(0), F(0), F(1), F(-7, 16), F(-23, 16)])
    mat_add_rank1(S_coc, F(3, 32), [F(0), F(0), F(0), F(1), F(1)])
    require(mat_eq(S_coc, M_coc), "Eq (2.3) 4-square expansion does not equal M_coc")

    # 2.3 Nullspace & symbolic strict PD of u * D_5^coc(u) for all u in (0, 2/3)
    v0 = [F(1), F(-1), F(-1), F(1), F(-1)]
    require(all(x == 0 for x in mat_vec(M_coc, v0)), "v0 not in ker(M_coc)")

    # Symbolic Sylvester check on u * D_5^coc(u) over Q[u] via unsplit Bernstein on [0, 2/3]
    u_c = p_var()
    two_minus_3u = (F(2), F(-3))
    D5_poly = [[p_scale(u_c, M_coc[i][j]) for j in range(5)] for i in range(5)]
    p_mat_add_rank1(D5_poly, two_minus_3u, p_unit_vec(5, 3))
    p_mat_add_rank1(
        D5_poly,
        p_scale(two_minus_3u, F(1, 3)),
        p_lin_comb([(p_const(1), p_unit_vec(5, 3)), (p_const(-1), p_unit_vec(5, 4))]),
    )
    for k_idx in range(1, 6):
        det_k = p_det(p_submatrix(D5_poly, list(range(k_idx))))
        Pk = det_k
        while p_eval(Pk, F(0)) == 0:
            Pk = p_div_exact(Pk, u_c)
        if k_idx == 5:
            Pk = p_div_exact(Pk, two_minus_3u)
        certify_bernstein_pos(Pk, F(0), F(2, 3), f"u*D5^coc minor {k_idx}")

    for u_val in (F(1, 10), F(1, 2), F(3, 5), F(13, 20), F(66, 100), F(199, 300)):
        D5 = [row[:] for row in M_coc]
        mat_add_rank1(D5, div_f(F(2), u_val) - F(3), unit_vec(5, 3))
        mat_add_rank1(
            D5,
            F(2, 3) * (div_f(F(1), u_val) - F(3, 2)),
            [F(0), F(0), F(0), F(1), F(-1)],
        )
        _, pivs = ldlt_exact(D5, require_pd=True)
        require(all(p > 0 for p in pivs), f"D5^coc not PD at u={u_val}")

    # 2.4 Exact 1D sharpness on A = 0, B = L I + nonlinear 2D cocoercive PRG replay at u = 3/5
    # Period-2 at u = 2/3
    x_m1, x_0 = F(-1), F(1)
    for k in range(1, 12):
        x_next = (F(1) - F(4, 3)) * x_0 + F(2, 3) * x_m1
        expected = F(-1) if (k & 1) else F(1)
        require(x_next == expected, f"1D period-2 failed at k={k}")
        x_m1, x_0 = x_0, x_next
    # Divergence past u = 2/3 from x_{-1} = x_0 = 1 (check p(-1) = 2 - 3u < 0 and growth)
    for u_div, n_steps in ((F(67, 100), 700), (F(7, 10), 120)):
        require(F(2) - F(3) * u_div < 0, f"p(-1) not negative at u={u_div}")
        x_m1, x_0 = F(1), F(1)
        for _ in range(n_steps):
            x_next = (F(1) - F(2) * u_div) * x_0 + u_div * x_m1
            x_m1, x_0 = x_0, x_next
        require(x_0 * x_0 > F(100), f"1D cocoercive witness did not diverge at u={u_div}")

    # Nonlinear 2D projection replay on C = R_+^2 with 1-cocoercive B(x) = (1/2)(I + J) x + (0, 1)
    # At x* = (0, 0), B(0) = (0, 1), -B(0) = (0, -1) in N_{R_+^2}(0, 0)!
    u_coc = F(3, 5)
    x_star = (F(0), F(0))
    B_star = (F(0), F(1))
    xs_c: list[tuple[Fraction, Fraction]] = [(F(2), F(1)), (F(1), F(3))]
    for _ in range(40):
        xk, xkm1 = xs_c[-1], xs_c[-2]
        yk = (F(2) * xk[0] - xkm1[0], F(2) * xk[1] - xkm1[1])
        Byk = (F(1, 2) * (yk[0] - yk[1]), F(1, 2) * (yk[0] + yk[1]) + F(1))
        cand = (xk[0] - u_coc * Byk[0], xk[1] - u_coc * Byk[1])
        xkp1 = (cand[0] if cand[0] > 0 else F(0), cand[1] if cand[1] > 0 else F(0))
        xs_c.append(xkp1)
    prev_V = None
    for k in range(1, 39):
        xk, xkm1, xkm2 = xs_c[k + 1], xs_c[k], xs_c[k - 1]
        ek = c_sub(xk, x_star)
        dk = c_sub(xk, xkm1)
        dkm1 = c_sub(xkm1, xkm2)
        ykm1 = (F(2) * xkm1[0] - xkm2[0], F(2) * xkm1[1] - xkm2[1])
        Bykm1 = (F(1, 2) * (ykm1[0] - ykm1[1]), F(1, 2) * (ykm1[0] + ykm1[1]) + F(1))
        gkm1 = (u_coc * (Bykm1[0] - B_star[0]), u_coc * (Bykm1[1] - B_star[1]))
        Vk = (
            c_norm2(ek)
            + F(4, 3) * c_norm2(dk)
            - F(1, 3) * (dk[0] * dkm1[0] + dk[1] * dkm1[1])
            + F(1, 2) * c_norm2(dkm1)
            + F(1, 2) * c_norm2(gkm1)
        )
        require(Vk >= 0, f"Cocoercive replay V_k < 0 at k={k}")
        if prev_V is not None:
            require(Vk <= prev_V, f"Cocoercive replay V_k increased at k={k}")
        prev_V = Vk
    require(c_norm2(xs_c[-1]) < c_norm2(xs_c[1]), "Cocoercive replay did not contract")
    print("  PASS: Theorem 2 (Eqs 2.2-2.3, nullspace, symbolic Bernstein PD on (0, 2/3), 1D sharpness & replay) verified.")


# ============================================================================
# Section 3: Theorem 3 (Three-Operator Semi-RFB Simplex 2 u1 + (1/2) u2 < 1)
# ============================================================================

def verify_theorem_3() -> None:
    print("[Section 3] Verifying Theorem 3 (Semi-RFB simplex 2 u1 + (1/2) u2 < 1)...")

    # 3.1 Exact symbolic zero-residual 3-square descent identity (3.2) over Q[alpha, u1, u2]
    # Basis: 0:e_k, 1:d_k, 2:d_{k-1}, 3:d_{k+1}, 4:g_k, 5:g_{k-1}, 6:c_k, 7:c_{k-1}
    # Variables for MPoly: 0:alpha, 1:u1, 2:u2; clear denominators by alpha * w * u2 = 2*alpha*(1 - 2*alpha)*u2
    ma = mp_var(3, 0)
    mu1 = mp_var(3, 1)
    mu2 = mp_var(3, 2)
    ma2 = mp_pow(ma, 2)
    mu1_2 = mp_pow(mu1, 2)
    mw = mp_scale(mp_sub(mp_const(3, 1), mp_scale(ma, F(2))), F(2))  # w = 2(1 - 2*alpha)
    m_awu2 = mp_mul(mp_mul(ma, mw), mu2)
    m_wu2 = mp_mul(mw, mu2)
    m_au2 = mp_mul(ma, mu2)
    m_aw = mp_mul(ma, mw)

    me = mp_unit_vec(3, 8, 0)
    md = mp_unit_vec(3, 8, 1)
    mdm1 = mp_unit_vec(3, 8, 2)
    mdp1 = mp_unit_vec(3, 8, 3)
    mg = mp_unit_vec(3, 8, 4)
    mgm1 = mp_unit_vec(3, 8, 5)
    mc = mp_unit_vec(3, 8, 6)
    mcm1 = mp_unit_vec(3, 8, 7)
    mekp1 = mp_lin_comb([(mp_const(3, 1), me), (mp_const(3, 1), mdp1)])
    mdgk = mp_lin_comb([(mp_const(3, 1), mg), (mp_const(3, -1), mgm1)])
    mdck = mp_lin_comb([(mp_const(3, 1), mc), (mp_const(3, -1), mcm1)])
    mdyk = mp_lin_comb([(mp_const(3, 2), md), (mp_const(3, -1), mdm1)])

    M8 = mp_mat_zero(3, 8)
    # (alpha * w * u2) * (V_k^3op(alpha) - V_{k+1}^3op(alpha))
    mp_mat_add_rank1(M8, m_awu2, me)
    mp_mat_add_rank1(M8, mp_scale(m_awu2, F(-1)), mekp1)
    mp_mat_add_sym_outer(M8, mp_scale(m_awu2, F(2)), mgm1, md)
    mp_mat_add_sym_outer(M8, mp_scale(m_awu2, F(-2)), mg, mdp1)
    c_2p2a = mp_add(mp_const(3, 2), mp_scale(ma, F(2)))
    mp_mat_add_rank1(M8, mp_mul(m_awu2, c_2p2a), md)
    mp_mat_add_rank1(M8, mp_scale(mp_mul(m_awu2, c_2p2a), F(-1)), mdp1)
    mp_mat_add_sym_outer(M8, mp_scale(mp_mul(m_awu2, ma), F(-4)), md, mdm1)
    mp_mat_add_sym_outer(M8, mp_scale(mp_mul(m_awu2, ma), F(4)), mdp1, md)
    mp_mat_add_rank1(M8, mp_mul(m_awu2, ma), mdm1)
    mp_mat_add_rank1(M8, mp_scale(mp_mul(m_awu2, ma), F(-1)), md)

    # Subtract cleared RHS of (3.2):
    # 2 A(k+1,*)
    mp_mat_add_sym_outer(
        M8,
        mp_scale(m_awu2, F(-2)),
        mp_lin_comb([(mp_const(3, -1), mdp1), (mp_const(3, -1), mg), (mp_const(3, -1), mc)]),
        mekp1,
    )
    # 4 A(k+1,k)
    mp_mat_add_sym_outer(
        M8,
        mp_scale(m_awu2, F(-4)),
        mp_lin_comb(
            [(mp_const(3, 1), md), (mp_const(3, -1), mdp1), (mp_const(3, -1), mdgk), (mp_const(3, -1), mdck)]
        ),
        mdp1,
    )
    # 2 B(k,*)
    mp_mat_add_sym_outer(
        M8, mp_scale(m_awu2, F(-2)), mg, mp_lin_comb([(mp_const(3, 1), me), (mp_const(3, 1), md)])
    )
    # (1/alpha) B_Lip(k,k-1; u1) * (alpha w u2) = w u2 (u1^2 ||dy||^2 - ||dg||^2)
    mp_mat_add_rank1(M8, mp_scale(mp_mul(m_wu2, mu1_2), F(-1)), mdyk)
    mp_mat_add_rank1(M8, m_wu2, mdgk)
    # 2 C_coc(k,*) * (alpha w u2) = 2 alpha w u2 <c_k, e_k> - 2 alpha w ||c_k||^2
    mp_mat_add_sym_outer(M8, mp_scale(m_awu2, F(-2)), mc, me)
    mp_mat_add_rank1(M8, mp_scale(m_aw, F(2)), mc)
    # 4 C_coc(k,k-1) * (alpha w u2) = 4 alpha w u2 <dc_k, d_k> - 4 alpha w ||dc_k||^2
    mp_mat_add_sym_outer(M8, mp_scale(m_awu2, F(-4)), mdck, md)
    mp_mat_add_rank1(M8, mp_scale(m_aw, F(4)), mdck)
    # Slacks multiplied by (alpha w u2):
    # ((alpha^2 - u1^2)/alpha) * (alpha w u2) = w u2 (alpha^2 - u1^2)
    mp_mat_add_rank1(M8, mp_scale(mp_mul(m_wu2, mp_sub(ma2, mu1_2)), F(-1)), mdyk)
    # (1/u2 - 1/w) * (alpha w u2) = alpha (w - u2)
    m_a_wmu2 = mp_mul(ma, mp_sub(mw, mu2))
    mp_mat_add_rank1(M8, mp_scale(m_a_wmu2, F(-2)), mc)
    mp_mat_add_rank1(M8, mp_scale(m_a_wmu2, F(-4)), mdck)
    # Three squares multiplied by (alpha w u2):
    # (1/alpha) * (alpha w u2) = w u2
    mp_mat_add_rank1(
        M8,
        mp_scale(m_wu2, F(-1)),
        mp_lin_comb([(mp_const(3, 1), mdgk), (mp_scale(ma, F(2)), mdp1), (mp_scale(ma, F(-1)), md)]),
    )
    # (4/w) * (alpha w u2) = 4 alpha u2
    mp_mat_add_rank1(
        M8,
        mp_scale(m_au2, F(-4)),
        mp_lin_comb(
            [(mp_const(3, 1), mdck), (mp_scale(mw, F(-1, 2)), md), (mp_scale(mw, F(1, 2)), mdp1)]
        ),
    )
    # (2/w) * (alpha w u2) = 2 alpha u2
    mp_mat_add_rank1(
        M8,
        mp_scale(m_au2, F(-2)),
        mp_lin_comb([(mp_const(3, 1), mc), (mp_scale(mw, F(1, 2)), mdp1)]),
    )
    require(mp_mat_is_zero(M8), "Eq (3.2) symbolic Q[alpha, u1, u2] residual nonzero")

    # 3.2 Exact polynomial verification of 2*alpha*Q^3op(alpha) and minors (3.3)
    a = p_var()
    a2 = p_pow(a, 2)
    Q3 = p_mat_zero(4)
    pe, pd, pdm1, pg = [p_unit_vec(4, i) for i in range(4)]
    # 2 alpha * P^3op(alpha)
    p_mat_add_rank1(Q3, p_scale(a, F(2)), pe)
    p_mat_add_sym_outer(Q3, p_scale(a, F(4)), pg, pd)
    p_mat_add_rank1(Q3, p_mul(p_scale(a, F(2)), (F(2), F(2))), pd)
    p_mat_add_sym_outer(Q3, p_scale(a2, F(-8)), pd, pdm1)
    p_mat_add_rank1(Q3, p_scale(a2, F(2)), pdm1)
    # Subtract 2 alpha * (alpha B(k-1,*) + (1/(2 alpha)) B_Lip(k-1,*; alpha))
    ykm1 = p_lin_comb([(p_const(1), pe), (p_const(-1), pd), (p_const(1), pdm1)])
    p_mat_add_sym_outer(Q3, p_scale(a2, F(-2)), pg, ykm1)
    p_mat_add_rank1(Q3, p_scale(a2, F(-1)), ykm1)
    p_mat_add_rank1(Q3, p_const(1), pg)

    Q3_expected = [
        [(F(0), F(2), F(-1)), (F(0), F(0), F(1)), (F(0), F(0), F(-1)), (F(0), F(0), F(-1))],
        [(F(0), F(0), F(1)), (F(0), F(4), F(3)), (F(0), F(0), F(-3)), (F(0), F(2), F(1))],
        [(F(0), F(0), F(-1)), (F(0), F(0), F(-3)), (F(0), F(0), F(1)), (F(0), F(0), F(-1))],
        [(F(0), F(0), F(-1)), (F(0), F(2), F(1)), (F(0), F(0), F(-1)), (F(1),)],
    ]
    for i in range(4):
        for j in range(4):
            require(Q3[i][j] == p_validate(Q3_expected[i][j]), f"2a Q3op mismatch at ({i},{j})")

    minors_exp = [
        (p_mul(a, (F(2), F(-1))), a, (F(2), F(-1))),
        (p_mul(p_scale(a2, F(2)), (F(4), F(1), F(-2))), p_scale(a2, F(2)), (F(4), F(1), F(-2))),
        (
            p_mul(p_scale(p_pow(a, 4), F(4)), p_mul((F(1), F(-2)), (F(2), F(-1)))),
            p_mul(p_scale(p_pow(a, 4), F(4)), (F(1), F(-2))),
            (F(2), F(-1)),
        ),
        (
            p_mul(p_scale(p_pow(a, 4), F(4)), p_mul((F(1), F(-2)), (F(2), F(-3), F(0), F(-1)))),
            p_mul(p_scale(p_pow(a, 4), F(4)), (F(1), F(-2))),
            (F(2), F(-3), F(0), F(-1)),
        ),
    ]
    for k_idx, (det_exp, prefac, core_poly) in enumerate(minors_exp, start=1):
        det_k = p_det(p_submatrix(Q3, list(range(k_idx))))
        require(det_k == det_exp, f"Q3op minor {k_idx} mismatch")
        quot = p_div_exact(det_k, prefac)
        require(quot == core_poly, f"Q3op minor {k_idx} core factor mismatch")
        certify_bernstein_pos(core_poly, F(0), F(1, 2), f"Q3op core_{k_idx}")

    # 3.3 Exact AM-GM elimination for Cevher-Vu Theorem 3.3 & derived area ratio (5/2)*(sqrt(2)+1)
    # 2*xi*(2/xi + (1+xi)/2 - 5/2) = 4 + xi + xi^2 - 5 xi = (xi - 2)^2
    xi = p_var()
    amgm_num = p_sub(p_add(p_const(4), p_add(xi, p_pow(xi, 2))), p_scale(xi, F(5)))
    require(amgm_num == p_pow((F(-2), F(1)), 2), "AM-GM numerator != (xi - 2)^2")

    # Derive sharp simplex area directly from intercepts of 2*u1 + (1/2)*u2 < 1:
    u1_sharp_max = div_f(F(1), F(2))
    u2_sharp_max = div_f(F(1), F(1, 2))
    area_sharp = F(1, 2) * u1_sharp_max * u2_sharp_max
    require(area_sharp == F(1, 2), f"Sharp simplex area {area_sharp} != 1/2")

    # Derive Cevher-Vu triangle area directly from intercepts of (sqrt(2)+1)*u1 + (5/2)*u2 < 1 in Q(sqrt(2)):
    u1_cv_max = q2_inv((F(1), F(1)))  # 1 / (1 + sqrt(2)) = -1 + sqrt(2)
    u2_cv_max = (div_f(F(1), F(5, 2)), F(0))  # 2/5
    area_cv = q2_mul((F(1, 2), F(0)), q2_mul(u1_cv_max, u2_cv_max))
    require(area_cv == (F(-1, 5), F(1, 5)), f"Cevher-Vu triangle area {area_cv} != (sqrt(2)-1)/5")

    # Derive exact enlargement ratio r = area_sharp / area_cv in Q(sqrt(2)):
    ratio_q2 = q2_div((area_sharp, F(0)), area_cv)
    require(ratio_q2 == (F(5, 2), F(5, 2)), f"Area enlargement ratio {ratio_q2} != (5/2)*(1+sqrt(2))")
    # Verify exact algebraic relation (2*r - 5)^2 = 50 in Q(sqrt(2)):
    two_r_minus_5 = q2_sub(q2_mul((F(2), F(0)), ratio_q2), (F(5), F(0)))
    require(q2_mul(two_r_minus_5, two_r_minus_5) == (F(50), F(0)), "(2r - 5)^2 != 50")
    # Derive exact rational bracket 60355/10000 < r < 60356/10000 directly from ratio_q2 = (r_a, r_b):
    r_a, r_b = ratio_q2
    r_lo = F(60355, 10000)
    r_hi = F(60356, 10000)
    require(r_b > 0 and r_lo > r_a and r_hi > r_a, "Bracket ordering failed")
    require(
        (r_lo - r_a) * (r_lo - r_a) < F(2) * r_b * r_b < (r_hi - r_a) * (r_hi - r_a),
        "Exact rational bracket for (5/2)*(sqrt(2)+1) failed",
    )

    # 3.4 Exact 2D sharpness witness A = -L1 J, B = -L1 J, C = (L2/2)(I - J)
    # Symbolic verification over Q[u1, u2] (variables 0:u1, 1:u2):
    # D2(u1, u2) = 1 - s^2 - (s - 1)^2 (2 u1 + 1)^2, s = 2 u1 + u2/2
    s3_u1 = mp_var(2, 0)
    s3_u2 = mp_var(2, 1)
    s3_s = mp_add(mp_scale(s3_u1, F(2)), mp_scale(s3_u2, F(1, 2)))
    Ac3 = (mp_const(2, 1), mp_scale(s3_u1, F(-1)))
    W3 = (
        mp_scale(mp_sub(mp_const(2, 1), mp_scale(s3_u2, F(1, 2))), F(-1)),
        mp_scale(s3_s, F(-1)),
    )
    Bc3 = (mp_const(2, 0), s3_u1)
    _, D2_3_sym = cohn_jury_cleared_mpoly(Ac3, W3, Bc3)
    s3_sm1 = mp_sub(s3_s, mp_const(2, 1))
    s3_2u1p1 = mp_add(mp_scale(s3_u1, F(2)), mp_const(2, 1))
    D2_3_exp = mp_sub(
        mp_sub(mp_const(2, 1), mp_pow(s3_s, 2)),
        mp_mul(mp_pow(s3_sm1, 2), mp_pow(s3_2u1p1, 2)),
    )
    require(D2_3_sym == D2_3_exp, "Symbolic 3-RFB Cohn-Jury formula mismatch in Q[u1, u2]")

    # Symbolic period-4 root r = i on boundary u2 = 2*(1 - 2*u1) over Q[u1]:
    u1_p = p_var()
    u2_bd_p = p_scale(p_sub(p_const(1), p_scale(u1_p, F(2))), F(2))
    Ac3_b = (p_const(1), p_scale(u1_p, F(-1)))
    W3_b = (
        p_scale(p_sub(p_const(1), p_scale(u2_bd_p, F(1, 2))), F(-1)),
        p_const(-1),
    )
    Bc3_b = (p_const(0), u1_p)
    r_i_p = (p_const(0), p_const(1))
    val_3_i = pc_add(pc_add(pc_mul(Ac3_b, pc_mul(r_i_p, r_i_p)), pc_mul(W3_b, r_i_p)), Bc3_b)
    require(p_is_zero(val_3_i[0]) and p_is_zero(val_3_i[1]), "Symbolic 3-RFB root r=i failed in Q[u1]")

    # Trajectory replays strictly inside newly opened region (outside Cevher-Vu Theorem 3.3!)
    def run_3rfb_linear(u1: Fraction, u2: Fraction, steps: int) -> list[tuple[Fraction, Fraction]]:
        xs: list[tuple[Fraction, Fraction]] = [(F(0), F(-1)), (F(1), F(0))]
        den_A = (F(1), -u1)
        for _ in range(steps):
            xk, xkm1 = xs[-1], xs[-2]
            yk = (F(2) * xk[0] - xkm1[0], F(2) * xk[1] - xkm1[1])
            # B yk = -i yk = (yk[1], -yk[0]); C xk = (1/2)(1 - i) xk
            Byk = (yk[1], -yk[0])
            Cxk = (F(1, 2) * (xk[0] + xk[1]), F(1, 2) * (-xk[0] + xk[1]))
            rhs = (
                xk[0] - u1 * Byk[0] - u2 * Cxk[0],
                xk[1] - u1 * Byk[1] - u2 * Cxk[1],
            )
            xs.append(c_div(rhs, den_A))
        return xs

    for u1, u2 in ((F(1, 4), F(4, 5)), (F(1, 10), F(7, 5)), (F(2, 5), F(3, 10))):
        # Verify strictly outside Cevher-Vu (sqrt(2)+1) u1 + (5/2) u2 >= 1 via exact square:
        # 1 - (5/2) u2 - u1 < sqrt(2) u1  <=>  either LHS <= 0 or LHS^2 < 2 u1^2
        lhs_cv = F(1) - F(5, 2) * u2 - u1
        require(lhs_cv <= 0 or lhs_cv * lhs_cv < F(2) * u1 * u1, "Point not outside Cevher-Vu")
        xs_in = run_3rfb_linear(u1, u2, 30)
        require(c_norm2(xs_in[-1]) < c_norm2(xs_in[1]), f"3-RFB failed to shrink at {(u1, u2)}")
        # Boundary exact period-4
        u2_bd = F(2) * (F(1) - F(2) * u1)
        xs_bd = run_3rfb_linear(u1, u2_bd, 12)
        for k in range(1, 9):
            require(xs_bd[k + 4] == xs_bd[k], f"3-RFB period-4 failed at u1={u1}")
        # Outside boundary diverges
        xs_out = run_3rfb_linear(u1, u2_bd + F(1, 5), 40)
        require(c_norm2(xs_out[-1]) > F(10) * c_norm2(xs_out[1]), f"3-RFB failed to diverge")
    print("  PASS: Theorem 3 (Eqs 3.2-3.3 over Q[alpha,u1,u2], derived 6.0355x area, Cohn-Jury over Q[u1,u2] & replays) verified.")


# ============================================================================
# Section 4: Theorem 4 (Strongly Monotone PRG/RFB: q_A* = 3 & Super-1/(2L))
# ============================================================================

def verify_theorem_4() -> None:
    print("[Section 4] Verifying Theorem 4 (Strongly Monotone PRG/RFB)...")

    # ------------------------------------------------------------------
    # 4.1 Part (a): Exact q_A* = 3 phase transition (CLOSED AT q_A = 3!) & Case B ceiling
    # ------------------------------------------------------------------
    # Symbolic verification of unconditional R-linear convergence AT q_A = 3 (and all q_A >= 3):
    # 1) Exact splitting identity: alpha*(2 e_k - e_{k-1}) + (1 - 2 alpha) e_k + alpha e_{k-1} == e_k
    al_p = p_var()
    coeff_ek = p_add(p_scale(al_p, F(2)), p_sub(p_const(1), p_scale(al_p, F(2))))
    coeff_ekm1 = p_add(p_scale(al_p, F(-1)), al_p)
    require(coeff_ek == p_const(1) and p_is_zero(coeff_ekm1), "q_A=3 splitting identity failed")

    # 2) Exact bivariate identity in Q[u, alpha]:
    #    (3u + alpha)^2 - 9(u^2 + alpha^2) == 2*alpha*(3u - 4*alpha)
    qa_u = mp_var(2, 0)
    qa_al = mp_var(2, 1)
    lhs_q3 = mp_sub(
        mp_pow(mp_add(mp_scale(qa_u, F(3)), qa_al), 2),
        mp_scale(mp_add(mp_pow(qa_u, 2), mp_pow(qa_al, 2)), F(9)),
    )
    rhs_q3 = mp_mul(mp_scale(qa_al, F(2)), mp_sub(mp_scale(qa_u, F(3)), mp_scale(qa_al, F(4))))
    require(lhs_q3 == rhs_q3, "q_A=3 contraction algebraic identity failed in Q[u, alpha]")

    # 3) Exact univariate verification on both branches of alpha = min(u/4, 1/2):
    #    Branch 1 (0 < u <= 2, alpha = u/4): (3u + u/4)^2 - 9(u^2 + u^2/16) == u^2 > 0
    u_q3 = p_var()
    al_br1 = p_scale(u_q3, F(1, 4))
    diff_br1 = p_sub(
        p_pow(p_add(p_scale(u_q3, F(3)), al_br1), 2),
        p_scale(p_add(p_pow(u_q3, 2), p_pow(al_br1, 2)), F(9)),
    )
    require(diff_br1 == p_pow(u_q3, 2), "q_A=3 Branch 1 (0 < u <= 2) difference != u^2")
    #    Branch 2 (u >= 2, alpha = 1/2): (3u + 1/2)^2 - 9(u^2 + 1/4) == 3u - 2;
    #    substitute u = 2 + v (v >= 0) => 4 + 3v > 0 identically
    al_br2 = p_const(F(1, 2))
    diff_br2 = p_sub(
        p_pow(p_add(p_scale(u_q3, F(3)), al_br2), 2),
        p_scale(p_add(p_pow(u_q3, 2), p_pow(al_br2, 2)), F(9)),
    )
    require(diff_br2 == (F(-2), F(3)), "q_A=3 Branch 2 (u >= 2) difference != 3u - 2")
    diff_br2_shifted = p_compose(diff_br2, (F(2), F(1)))
    require(diff_br2_shifted == (F(4), F(3)), "q_A=3 Branch 2 shifted u=2+v != 4 + 3v")

    # 4) Exact rational trajectory replays AT q_A = 3 for arbitrary u > 0 (1D and 2D skew):
    for u_v in (F(1, 2), F(1), F(2), F(10), F(100)):
        # Check exact rational upper bound on gamma(u)^2 < 1:
        al_v = u_v / F(4) if u_v <= F(2) else F(1, 2)
        require(F(0) < al_v <= F(1, 2), "alpha out of (0, 1/2]")
        require(
            F(9) * (u_v * u_v + al_v * al_v) < (F(3) * u_v + al_v) * (F(3) * u_v + al_v),
            f"q_A=3 strict contraction inequality failed at u={u_v}",
        )
        # 2D skew witness A = 3 I + J, B = J at q_A = 3 (strong monotonicity mu_A = 3, L = 1)
        xs_q3: list[tuple[Fraction, Fraction]] = [(F(3), F(-2)), (F(1), F(4))]
        den_q3 = (F(1) + F(3) * u_v, u_v)
        for _ in range(30):
            xk, xkm1 = xs_q3[-1], xs_q3[-2]
            yk = (F(2) * xk[0] - xkm1[0], F(2) * xk[1] - xkm1[1])
            rhs = (xk[0] + u_v * yk[1], xk[1] - u_v * yk[0])
            xs_q3.append(c_div(rhs, den_q3))
        m_prev = max(c_norm2(xs_q3[0]), c_norm2(xs_q3[1]))
        for step_idx in range(2, len(xs_q3) - 1, 2):
            m_cur = max(c_norm2(xs_q3[step_idx]), c_norm2(xs_q3[step_idx + 1]))
            require(m_cur < m_prev, f"q_A=3 2D two-step contraction failed at u={u_v}")
            m_prev = m_cur
        # 1D witness A = 3 I, B = I at q_A = 3
        x_m1, x_0 = F(-1), F(1)
        m1_prev = max(x_m1 * x_m1, x_0 * x_0)
        for _ in range(15):
            x_1 = ((F(1) - F(2) * u_v) * x_0 + u_v * x_m1) / (F(1) + F(3) * u_v)
            x_2 = ((F(1) - F(2) * u_v) * x_1 + u_v * x_0) / (F(1) + F(3) * u_v)
            m1_cur = max(x_1 * x_1, x_2 * x_2)
            require(m1_cur < m1_prev, f"q_A=3 1D two-step contraction failed at u={u_v}")
            x_m1, x_0, m1_prev = x_1, x_2, m1_cur

    # For q_A > 3 and any u > 0: p_tri(1) = (q_A - 3) u > 0 => unique positive root r_tri < 1.
    for qA in (F(31, 10), F(4), F(10)):
        for u_v in (F(1, 10), F(1), F(10), F(100)):
            p_at_1 = (F(1) + qA * u_v) - (F(1) + F(2) * u_v) - u_v
            require(p_at_1 == (qA - F(3)) * u_v and p_at_1 > 0, "p_tri(1) check failed")
    # For 0 <= q_A < 3: 1D linear A = q_A I, B = I diverges for u > 2/(3 - q_A)
    for qA in (F(0), F(1, 2), F(1), F(2), F(29, 10)):
        u_crit = F(2) / (F(3) - qA)
        # Period-2 at u_crit
        x_m1, x_0 = F(-1), F(1)
        for k in range(1, 10):
            x_next = ((F(1) - F(2) * u_crit) * x_0 + u_crit * x_m1) / (F(1) + qA * u_crit)
            require(x_next == (F(-1) if (k & 1) else F(1)), f"Case A period-2 failed at qA={qA}")
            x_m1, x_0 = x_0, x_next
        # Exponential divergence past u_crit: verify p(-1) < 0 at 1.1*u_crit and trajectory blow-up
        u_near = u_crit * F(11, 10)
        require(F(2) + (qA - F(3)) * u_near < 0, f"Case A p(-1) >= 0 at 1.1*u_crit for qA={qA}")
        u_sup = u_crit * F(2)
        x_m1, x_0 = F(-1), F(1)
        for _ in range(300):
            x_next = ((F(1) - F(2) * u_sup) * x_0 + u_sup * x_m1) / (F(1) + qA * u_sup)
            x_m1, x_0 = x_0, x_next
        require(x_0 * x_0 > F(100), f"Case A failed to diverge past 2/(3-qA) at qA={qA}")
    print("  PASS: Theorem 4(a) exact q_A* = 3 phase transition (closed AT q_A = 3 over Q[u,alpha] + replays) verified.")

    # ------------------------------------------------------------------
    # 4.2 Part (b)(1): Case A at u = 1/2, s^2 = 1 + t/6 (t = qA/(1+qA) in [0,1])
    # ------------------------------------------------------------------
    t = p_var()
    one_minus_t = (F(1), F(-1))
    # Clear 6x6 dissipation matrix by 12*(1 - t):
    # qA = t/(1-t), u = 1/2, s^2 = (6+t)/6, c1 = 3 + t/(2(1-t)), c12 = -1, c2 = 1/2
    # lambda_0 = 2, lambda_1 = 4, lambda_2 = 2, lambda_3 = 2, eta = t/3
    # Note: 12(1-t) * s^2 = 2(1-t)(6+t), 12(1-t) * c1 = 36(1-t) + 6 t = 36 - 30 t
    # 12(1-t) * qA * u = 6 t
    DA1 = p_mat_zero(6)
    pe, pd, pdm1, pdp1, pg, pgm1 = [p_unit_vec(6, i) for i in range(6)]
    pekp1 = p_lin_comb([(p_const(1), pe), (p_const(1), pdp1)])
    pdg = p_lin_comb([(p_const(1), pg), (p_const(-1), pgm1)])
    pdy = p_lin_comb([(p_const(2), pd), (p_const(-1), pdm1)])
    pyk = p_lin_comb([(p_const(1), pe), (p_const(1), pd)])

    clr = p_scale(one_minus_t, F(12))
    clr_s2 = p_scale(p_mul(one_minus_t, (F(6), F(1))), F(2))
    c1_t = (F(36), F(-30))  # 12(1-t) * c1
    c1_s2 = p_mul((F(6), F(-5)), (F(6), F(1)))  # 12(1-t)*s^2*c1 = (36-30t)(6+t)/6 = (6-5t)(6+t)

    # V_k - s^2 V_{k+1} cleared by 12(1-t)
    p_mat_add_rank1(DA1, clr, pe)
    p_mat_add_rank1(DA1, p_scale(clr_s2, F(-1)), pekp1)
    p_mat_add_sym_outer(DA1, p_scale(clr, F(2)), pgm1, pd)
    p_mat_add_sym_outer(DA1, p_scale(clr_s2, F(-2)), pg, pdp1)
    p_mat_add_rank1(DA1, c1_t, pd)
    p_mat_add_rank1(DA1, p_scale(c1_s2, F(-1)), pdp1)
    p_mat_add_sym_outer(DA1, p_scale(clr, F(-2)), pd, pdm1)
    p_mat_add_sym_outer(DA1, p_scale(clr_s2, F(2)), pdp1, pd)
    p_mat_add_rank1(DA1, p_scale(clr, F(1, 2)), pdm1)
    p_mat_add_rank1(DA1, p_scale(clr_s2, F(-1, 2)), pd)

    # -2 A(k+1,*) (with qA*u ||e_{k+1}||^2 -> 12(1-t)*2*qA*u = 12 t)
    p_mat_add_sym_outer(
        DA1, p_scale(clr, F(-2)), p_lin_comb([(p_const(-1), pdp1), (p_const(-1), pg)]), pekp1
    )
    p_mat_add_rank1(DA1, p_scale(t, F(12)), pekp1)
    # -4 A(k+1,k) (with qA*u ||d_{k+1}||^2 -> 12(1-t)*4*qA*u = 24 t)
    p_mat_add_sym_outer(
        DA1,
        p_scale(clr, F(-4)),
        p_lin_comb([(p_const(1), pd), (p_const(-1), pdp1), (p_const(-1), pdg)]),
        pdp1,
    )
    p_mat_add_rank1(DA1, p_scale(t, F(24)), pdp1)
    # -2 B(k,*)
    p_mat_add_sym_outer(DA1, p_scale(clr, F(-2)), pg, pyk)
    # -2 B_Lip(k,k-1; 1/2): -(1/2)||dy||^2 + 2||dg||^2
    p_mat_add_rank1(DA1, p_scale(clr, F(-1, 2)), pdy)
    p_mat_add_rank1(DA1, p_scale(clr, F(2)), pdg)
    # -eta B_Lip(k,*; 1/2), eta = t/3 => 12(1-t)*eta = 4 t (1-t)
    eta_clr = p_scale(p_mul(t, one_minus_t), F(4))
    p_mat_add_rank1(DA1, p_scale(eta_clr, F(-1, 4)), pyk)
    p_mat_add_rank1(DA1, eta_clr, pg)

    # Verify row/col 2 (d_{k-1}) vanishes identically
    for j in range(6):
        require(p_is_zero(DA1[2][j]) and p_is_zero(DA1[j][2]), "DA1 d_{k-1} row/col nonzero")

    DA1_5 = p_submatrix(DA1, [0, 1, 3, 4, 5])
    da1_specs = [
        (1, 0, 1, F(9)),
        (1, 0, 3, F(161, 3)),
        (2, 0, 4, F(1224)),
        (3, 1, 4, F(19944)),
        (4, 2, 3, F(24864)),
    ]
    for k_idx, (ak, bk, exp_deg, exp_min) in enumerate(da1_specs, start=1):
        det_k = p_det(p_submatrix(DA1_5, list(range(k_idx))))
        Pk = p_div_exact(det_k, p_mul(p_pow(t, ak), p_pow(one_minus_t, bk)))
        require(p_deg(Pk) == exp_deg, f"DA1 minor {k_idx} degree mismatch")
        bmin = certify_bernstein_pos(Pk, F(0), F(1), f"DA1 P_{k_idx}")
        require(bmin == exp_min, f"DA1 minor {k_idx} min Bernstein {bmin} != {exp_min}")
    print("  PASS: Theorem 4(b)(1) Case A u=1/2 unsplit Bernstein minima [9, 161/3, 1224, 19944, 24864] verified.")

    # ------------------------------------------------------------------
    # 4.3 Part (b)(2): Case A super-1/2: u = 1/2 + t/8, s^2 = 1 + t/16
    # ------------------------------------------------------------------
    # u(t) = (4 + t) / 8, s^2 = (16 + t) / 16
    # lambda_0 = 2, lambda_1 = 16 u^2 = (4+t)^2/4, lambda_2 = 2, lambda_3 = 2
    # eta = (s^2 - 1)/u = (t/16) / ((4+t)/8) = t / (2(4+t))
    # c2 = 2 u^2, c12 = -4 u^2, c1 = 3/4 + 13 u^2 + 8 qA u^3 - 16 u^4
    four_plus_t = (F(4), F(1))
    u_t = p_scale(four_plus_t, F(1, 8))
    u2_t = p_pow(u_t, 2)
    u3_t = p_pow(u_t, 3)
    u4_t = p_pow(u_t, 4)
    s2_t = p_scale((F(16), F(1)), F(1, 16))
    lam1_t = p_scale(u2_t, F(16))
    c2_t = p_scale(u2_t, F(2))
    c12_t = p_scale(u2_t, F(-4))

    # Clear by W_A(t) = (1 - t)(4 + t)
    WA = p_mul(one_minus_t, four_plus_t)
    WA_s2 = p_mul(WA, s2_t)
    # WA * c1 = (1-t)(4+t)(3/4 + 13 u^2 - 16 u^4) + t (4+t) * 8 u^3
    c1_noq = p_sub(p_add(p_const(F(3, 4)), p_scale(u2_t, F(13))), p_scale(u4_t, F(16)))
    WA_c1 = p_add(p_mul(WA, c1_noq), p_mul(p_mul(t, four_plus_t), p_scale(u3_t, F(8))))
    WA_c1_s2 = p_mul(WA_c1, s2_t)
    # WA * qA * u = t * (4 + t) * u
    WA_qAu = p_mul(p_mul(t, four_plus_t), u_t)
    # WA * eta = (1 - t) * t / 2
    WA_eta = p_scale(p_mul(t, one_minus_t), F(1, 2))

    DA2 = p_mat_zero(6)
    p_mat_add_rank1(DA2, WA, pe)
    p_mat_add_rank1(DA2, p_scale(WA_s2, F(-1)), pekp1)
    p_mat_add_sym_outer(DA2, p_scale(WA, F(2)), pgm1, pd)
    p_mat_add_sym_outer(DA2, p_scale(WA_s2, F(-2)), pg, pdp1)
    p_mat_add_rank1(DA2, WA_c1, pd)
    p_mat_add_rank1(DA2, p_scale(WA_c1_s2, F(-1)), pdp1)
    p_mat_add_sym_outer(DA2, p_scale(p_mul(WA, c12_t), F(2)), pd, pdm1)
    p_mat_add_sym_outer(DA2, p_scale(p_mul(WA_s2, c12_t), F(-2)), pdp1, pd)
    p_mat_add_rank1(DA2, p_mul(WA, c2_t), pdm1)
    p_mat_add_rank1(DA2, p_scale(p_mul(WA_s2, c2_t), F(-1)), pd)

    # -2 A(k+1,*)
    p_mat_add_sym_outer(
        DA2, p_scale(WA, F(-2)), p_lin_comb([(p_const(-1), pdp1), (p_const(-1), pg)]), pekp1
    )
    p_mat_add_rank1(DA2, p_scale(WA_qAu, F(2)), pekp1)
    # -lam1 A(k+1,k)
    p_mat_add_sym_outer(
        DA2,
        p_scale(p_mul(WA, lam1_t), F(-1)),
        p_lin_comb([(p_const(1), pd), (p_const(-1), pdp1), (p_const(-1), pdg)]),
        pdp1,
    )
    p_mat_add_rank1(DA2, p_mul(WA_qAu, lam1_t), pdp1)
    # -2 B(k,*)
    p_mat_add_sym_outer(DA2, p_scale(WA, F(-2)), pg, pyk)
    # -2 B_Lip(k,k-1)
    p_mat_add_rank1(DA2, p_scale(p_mul(WA, u2_t), F(-2)), pdy)
    p_mat_add_rank1(DA2, p_scale(WA, F(2)), pdg)
    # -eta B_Lip(k,*)
    p_mat_add_rank1(DA2, p_scale(p_mul(WA_eta, u2_t), F(-1)), pyk)
    p_mat_add_rank1(DA2, WA_eta, pg)

    for j in range(6):
        require(p_is_zero(DA2[2][j]) and p_is_zero(DA2[j][2]), "DA2 d_{k-1} row/col nonzero")

    DA2_5 = p_submatrix(DA2, [0, 1, 3, 4, 5])
    da2_expected_mins = [F(29, 8), F(29, 4), F(413, 8), F(4123, 64), F(879, 128)]
    for k_idx, exp_min in enumerate(da2_expected_mins, start=1):
        det_k = p_det(p_submatrix(DA2_5, list(range(k_idx))))
        # Factor out exact powers of t and (1-t)
        Pk = det_k
        while p_eval(Pk, F(0)) == 0:
            Pk = p_div_exact(Pk, t)
        while p_eval(Pk, F(1)) == 0:
            Pk = p_div_exact(Pk, one_minus_t)
        bmin = certify_bernstein_pos(Pk, F(0), F(1), f"DA2 P_{k_idx}")
        require(bmin == exp_min, f"DA2 minor {k_idx} min Bernstein {bmin} != {exp_min}")

    # Coercivity of V_k^(A): subtract (1/2) A(k,*) + (1/2) B(k-1,*) + (1/(4 u^2)) B_Lip(k-1,*)
    # Clear by W_Q = (1-t)(4+t)^2
    WQ = p_mul(one_minus_t, p_pow(four_plus_t, 2))
    QA = p_mat_zero(4)
    qe, qd, qdm1, qg = [p_unit_vec(4, i) for i in range(4)]
    qykm1 = p_lin_comb([(p_const(1), qe), (p_const(-1), qd), (p_const(1), qdm1)])
    # WQ * P^(A)
    p_mat_add_rank1(QA, WQ, qe)
    p_mat_add_sym_outer(QA, p_scale(WQ, F(2)), qg, qd)
    p_mat_add_rank1(QA, p_mul(WA_c1, four_plus_t), qd)
    p_mat_add_sym_outer(QA, p_scale(p_mul(WQ, c12_t), F(2)), qd, qdm1)
    p_mat_add_rank1(QA, p_mul(WQ, c2_t), qdm1)
    # -(1/2) A(k,*): (-d_k - g_{k-1}).e_k - qA*u ||e_k||^2
    p_mat_add_sym_outer(
        QA, p_scale(WQ, F(-1, 2)), p_lin_comb([(p_const(-1), qd), (p_const(-1), qg)]), qe
    )
    p_mat_add_rank1(QA, p_scale(p_mul(WA_qAu, four_plus_t), F(1, 2)), qe)
    # -(1/2) B(k-1,*)
    p_mat_add_sym_outer(QA, p_scale(WQ, F(-1, 2)), qg, qykm1)
    # -(1/(4 u^2)) B_Lip(k-1,*): -(1/4)||y_{k-1}||^2 + (1/(4 u^2))||g_{k-1}||^2
    # Note 1/(4 u^2) = 16/(4+t)^2, so WQ * (1/(4 u^2)) = 16*(1-t)!
    p_mat_add_rank1(QA, p_scale(WQ, F(-1, 4)), qykm1)
    p_mat_add_rank1(QA, p_scale(one_minus_t, F(16)), qg)

    qa_expected_mins = [F(125, 16), F(390625, 1024), F(192), F(768)]
    for k_idx, exp_min in enumerate(qa_expected_mins, start=1):
        det_k = p_det(p_submatrix(QA, list(range(k_idx))))
        Rk = det_k
        while p_eval(Rk, F(1)) == 0:
            Rk = p_div_exact(Rk, one_minus_t)
        bmin = certify_bernstein_pos(Rk, F(0), F(1), f"QA R_{k_idx}")
        require(bmin == exp_min, f"QA coercivity minor {k_idx} min Bernstein {bmin} != {exp_min}")
    print("  PASS: Theorem 4(b)(2) Case A super-1/2 dissipation (5 minors) & coercivity (4 minors) verified.")

    # ------------------------------------------------------------------
    # 4.4 Part (c)(1): Exact symbolic verification of Eq. (4.4) & coercivity over Q[qB, u]
    # ------------------------------------------------------------------
    # Variables: 0:qB, 1:u; clear Eq. (4.4) by 2*u so every entry is in Q[qB, u]
    mqB = mp_var(2, 0)
    muB = mp_var(2, 1)
    muB2 = mp_pow(muB, 2)
    m2u = mp_scale(muB, F(2))
    # 2*u * cg = 2*qB; 2*u * eta = 4*qB; 2*u * lam3 = 4*u - qB
    m2u_cg = mp_scale(mqB, F(2))
    m2u_eta = mp_scale(mqB, F(4))
    m2u_lam3 = mp_sub(mp_scale(muB, F(4)), mqB)

    mb_e, mb_d, mb_dm1, mb_dp1, mb_g, mb_gm1 = [mp_unit_vec(2, 6, i) for i in range(6)]
    mb_ekp1 = mp_lin_comb([(mp_const(2, 1), mb_e), (mp_const(2, 1), mb_dp1)])
    mb_dg = mp_lin_comb([(mp_const(2, 1), mb_g), (mp_const(2, -1), mb_gm1)])
    mb_dy = mp_lin_comb([(mp_const(2, 2), mb_d), (mp_const(2, -1), mb_dm1)])
    mb_yk = mp_lin_comb([(mp_const(2, 1), mb_e), (mp_const(2, 1), mb_d)])

    MB_sym = mp_mat_zero(2, 6)
    # 2*u * (V_k^(B) - V_{k+1}^(B))
    mp_mat_add_rank1(MB_sym, m2u, mb_e)
    mp_mat_add_rank1(MB_sym, mp_scale(m2u, F(-1)), mb_ekp1)
    mp_mat_add_sym_outer(MB_sym, mp_scale(m2u, F(2)), mb_gm1, mb_d)
    mp_mat_add_sym_outer(MB_sym, mp_scale(m2u, F(-2)), mb_g, mb_dp1)
    mp_mat_add_rank1(MB_sym, mp_scale(m2u, F(3)), mb_d)
    mp_mat_add_rank1(MB_sym, mp_scale(m2u, F(-3)), mb_dp1)
    mp_mat_add_sym_outer(MB_sym, mp_scale(m2u, F(-2)), mb_d, mb_dm1)
    mp_mat_add_sym_outer(MB_sym, mp_scale(m2u, F(2)), mb_dp1, mb_d)
    mp_mat_add_rank1(MB_sym, mp_scale(m2u, F(1, 2)), mb_dm1)
    mp_mat_add_rank1(MB_sym, mp_scale(m2u, F(-1, 2)), mb_d)
    mp_mat_add_rank1(MB_sym, m2u_cg, mb_gm1)
    mp_mat_add_rank1(MB_sym, mp_scale(m2u_cg, F(-1)), mb_g)

    # Subtract 2*u * RHS of (4.4):
    mp_mat_add_sym_outer(
        MB_sym,
        mp_scale(m2u, F(-2)),
        mp_lin_comb([(mp_const(2, -1), mb_dp1), (mp_const(2, -1), mb_g)]),
        mb_ekp1,
    )
    mp_mat_add_sym_outer(
        MB_sym,
        mp_scale(m2u, F(-4)),
        mp_lin_comb([(mp_const(2, 1), mb_d), (mp_const(2, -1), mb_dp1), (mp_const(2, -1), mb_dg)]),
        mb_dp1,
    )
    # -2 * 2*u * (<g_k, y_k> - qB*u ||y_k||^2)
    mp_mat_add_sym_outer(MB_sym, mp_scale(m2u, F(-2)), mb_g, mb_yk)
    mp_mat_add_rank1(MB_sym, mp_scale(mp_mul(mqB, muB2), F(4)), mb_yk)
    # -lam3 * 2*u * (u^2 ||dy||^2 - ||dg||^2)
    mp_mat_add_rank1(MB_sym, mp_scale(mp_mul(m2u_lam3, muB2), F(-1)), mb_dy)
    mp_mat_add_rank1(MB_sym, m2u_lam3, mb_dg)
    # -eta * 2*u * (u^2 ||yk||^2 - ||gk||^2)
    mp_mat_add_rank1(MB_sym, mp_scale(mp_mul(m2u_eta, muB2), F(-1)), mb_yk)
    mp_mat_add_rank1(MB_sym, m2u_eta, mb_g)
    # -2*u * (qB/(2u)) ||g_k + g_{k-1}||^2 = -qB ||g_k + g_{k-1}||^2
    mp_mat_add_rank1(MB_sym, mp_scale(mqB, F(-1)), mp_lin_comb([(mp_const(2, 1), mb_g), (mp_const(2, 1), mb_gm1)]))
    # -2*u * 2 ||dg_k + d_{k+1} - (1/2) d_k||^2
    mp_mat_add_rank1(
        MB_sym,
        mp_scale(m2u, F(-2)),
        mp_lin_comb([(mp_const(2, 1), mb_dg), (mp_const(2, 1), mb_dp1), (mp_const(2, F(-1, 2)), mb_d)]),
    )
    # -2*u * ((1 + qB*u - 4 u^2)/2) ||dy||^2 = -u*(1 + qB*u - 4 u^2) ||dy||^2
    m_slack_b = mp_mul(
        muB,
        mp_sub(mp_add(mp_const(2, 1), mp_mul(mqB, muB)), mp_scale(muB2, F(4))),
    )
    mp_mat_add_rank1(MB_sym, mp_scale(m_slack_b, F(-1)), mb_dy)
    require(mp_mat_is_zero(MB_sym), "Eq (4.4) symbolic Q[qB, u] residual nonzero")

    # Symbolic coercivity identity over Q[qB, u], cleared by 4*u^2:
    # 4*u^2 * (Q4^(B) - Q(1) - (qB*u/2) y_{k-1} y_{k-1}^T - (qB/u + 1/(4u^2) - 1) g_{k-1} g_{k-1}^T) == 0
    m4u2 = mp_scale(muB2, F(4))
    mq_e, mq_d, mq_dm1, mq_g = [mp_unit_vec(2, 4, i) for i in range(4)]
    mq_ykm1 = mp_lin_comb([(mp_const(2, 1), mq_e), (mp_const(2, -1), mq_d), (mp_const(2, 1), mq_dm1)])
    Q4B_diff = mp_mat_zero(2, 4)
    # 4u^2 * P^(B)
    mp_mat_add_rank1(Q4B_diff, m4u2, mq_e)
    mp_mat_add_sym_outer(Q4B_diff, mp_scale(m4u2, F(2)), mq_g, mq_d)
    mp_mat_add_rank1(Q4B_diff, mp_scale(m4u2, F(3)), mq_d)
    mp_mat_add_sym_outer(Q4B_diff, mp_scale(m4u2, F(-2)), mq_d, mq_dm1)
    mp_mat_add_rank1(Q4B_diff, mp_scale(m4u2, F(1, 2)), mq_dm1)
    mp_mat_add_rank1(Q4B_diff, mp_scale(mp_mul(mqB, muB), F(4)), mq_g)  # 4u^2 * (qB/u)
    # -4u^2 * ((1/2) A(k,*) + (1/2) B(k-1,*) + (1/(4u^2)) B_Lip(k-1,*))
    mp_mat_add_sym_outer(
        Q4B_diff, mp_scale(m4u2, F(-1, 2)), mp_lin_comb([(mp_const(2, -1), mq_d), (mp_const(2, -1), mq_g)]), mq_e
    )
    mp_mat_add_sym_outer(Q4B_diff, mp_scale(m4u2, F(-1, 2)), mq_g, mq_ykm1)
    mp_mat_add_rank1(Q4B_diff, mp_scale(mp_mul(mqB, mp_pow(muB, 3)), F(2)), mq_ykm1)  # +4u^2*(1/2)*qB*u
    mp_mat_add_rank1(Q4B_diff, mp_scale(m4u2, F(-1, 4)), mq_ykm1)
    mp_mat_add_rank1(Q4B_diff, mp_const(2, 1), mq_g)  # 4u^2 * (1/(4u^2))
    # Subtract 4u^2 * (Q(1) + (qB*u/2) y_{k-1} y_{k-1}^T + (qB/u + 1/(4u^2) - 1) g_{k-1} g_{k-1}^T)
    Q1_mat = [
        [F(3, 4), F(1, 2), F(-1, 4), F(0)],
        [F(1, 2), F(11, 4), F(-3, 4), F(5, 4)],
        [F(-1, 4), F(-3, 4), F(1, 4), F(-1, 4)],
        [F(0), F(5, 4), F(-1, 4), F(1)],
    ]
    for i in range(4):
        for j in range(4):
            Q4B_diff[i][j] = mp_sub(Q4B_diff[i][j], mp_scale(m4u2, Q1_mat[i][j]))
    mp_mat_add_rank1(Q4B_diff, mp_scale(mp_mul(mqB, mp_pow(muB, 3)), F(-2)), mq_ykm1)
    mp_mat_add_rank1(
        Q4B_diff,
        mp_scale(mp_sub(mp_add(mp_scale(mp_mul(mqB, muB), F(4)), mp_const(2, 1)), m4u2), F(-1)),
        mq_g,
    )
    require(mp_mat_is_zero(Q4B_diff), "Eq (4.4) coercivity identity failed in Q[qB, u]")

    # Concrete LDL^T spot checks on sample (qB, u) pairs
    for qB, u_v in ((F(1), F(5, 8)), (F(1), F(1, 2)), (F(1, 2), F(9, 16)), (F(1, 4), F(13, 25))):
        require(u_v > qB / F(4) and F(4) * u_v * u_v - qB * u_v <= F(1), "Invalid Case B (4.4) pair")
        cg = qB / u_v
        Q4B = mat_zero(4)
        se4, sd4, sdm14, sg4 = [unit_vec(4, i) for i in range(4)]
        ykm14 = lin_comb([(F(1), se4), (F(-1), sd4), (F(1), sdm14)])
        mat_add_rank1(Q4B, F(1), se4)
        mat_add_sym_outer(Q4B, F(2), sg4, sd4)
        mat_add_rank1(Q4B, F(3), sd4)
        mat_add_sym_outer(Q4B, F(-2), sd4, sdm14)
        mat_add_rank1(Q4B, F(1, 2), sdm14)
        mat_add_rank1(Q4B, cg, sg4)
        mat_add_sym_outer(Q4B, F(-1, 2), lin_comb([(F(-1), sd4), (F(-1), sg4)]), se4)
        mat_add_sym_outer(Q4B, F(-1, 2), sg4, ykm14)
        mat_add_rank1(Q4B, F(1, 2) * qB * u_v, ykm14)
        mat_add_rank1(Q4B, F(-1, 4), ykm14)
        mat_add_rank1(Q4B, F(1) / (F(4) * u_v * u_v), sg4)
        ldlt_exact(Q4B, require_pd=True)
    print("  PASS: Theorem 4(c)(1) exact Eq. (4.4) & coercivity verified symbolically over Q[qB, u].")

    # ------------------------------------------------------------------
    # 4.5 Part (c)(2): Case B at u = 1/2, s^2 = 1 + qB/64 (all 6 minors!)
    # ------------------------------------------------------------------
    q = p_var()
    # Clear by 64: s^2 = (64+q)/64, eta = 2q, cg = q, lam3 = 2 - q/4, c1 = 3 + q/8
    DB1 = p_mat_zero(6)
    c64 = p_const(64)
    c64_s2 = (F(64), F(1))
    c1_b1 = (F(3), F(1, 8))
    lam3_b1 = (F(2), F(-1, 4))

    p_mat_add_rank1(DB1, c64, pe)
    p_mat_add_rank1(DB1, p_scale(c64_s2, F(-1)), pekp1)
    p_mat_add_sym_outer(DB1, p_scale(c64, F(2)), pgm1, pd)
    p_mat_add_sym_outer(DB1, p_scale(c64_s2, F(-2)), pg, pdp1)
    p_mat_add_rank1(DB1, p_mul(c64, c1_b1), pd)
    p_mat_add_rank1(DB1, p_scale(p_mul(c64_s2, c1_b1), F(-1)), pdp1)
    p_mat_add_sym_outer(DB1, p_scale(c64, F(-2)), pd, pdm1)
    p_mat_add_sym_outer(DB1, p_scale(c64_s2, F(2)), pdp1, pd)
    p_mat_add_rank1(DB1, p_scale(c64, F(1, 2)), pdm1)
    p_mat_add_rank1(DB1, p_scale(c64_s2, F(-1, 2)), pd)
    p_mat_add_rank1(DB1, p_mul(c64, q), pgm1)
    p_mat_add_rank1(DB1, p_scale(p_mul(c64_s2, q), F(-1)), pg)

    # -2 A(k+1,*) - 4 A(k+1,k) - 2 B(k,*) - lam3 B_Lip(k,k-1) - eta B_Lip(k,*)
    p_mat_add_sym_outer(
        DB1, p_scale(c64, F(-2)), p_lin_comb([(p_const(-1), pdp1), (p_const(-1), pg)]), pekp1
    )
    p_mat_add_sym_outer(
        DB1,
        p_scale(c64, F(-4)),
        p_lin_comb([(p_const(1), pd), (p_const(-1), pdp1), (p_const(-1), pdg)]),
        pdp1,
    )
    p_mat_add_sym_outer(DB1, p_scale(c64, F(-2)), pg, pyk)
    p_mat_add_rank1(DB1, p_scale(q, F(64)), pyk)  # +2 * q * (1/2) * 64 = 64 q
    p_mat_add_rank1(DB1, p_scale(p_mul(c64, lam3_b1), F(-1, 4)), pdy)
    p_mat_add_rank1(DB1, p_mul(c64, lam3_b1), pdg)
    # eta = 2 q -> 64 * eta = 128 q
    p_mat_add_rank1(DB1, p_scale(q, F(-32)), pyk)
    p_mat_add_rank1(DB1, p_scale(q, F(128)), pg)

    db1_specs = [
        (1, 0, F(31)),
        (1, 1, F(992)),
        (2, 1, F(3968)),
        (3, 2, F(305639, 4)),
        (4, 3, F(10041953, 4)),
        (5, 3, F(869100)),
    ]
    for k_idx, (ak, exp_deg, exp_min) in enumerate(db1_specs, start=1):
        det_k = p_det(p_submatrix(DB1, list(range(k_idx))))
        Pk = p_div_exact(det_k, p_pow(q, ak))
        require(p_deg(Pk) == exp_deg, f"DB1 minor {k_idx} degree mismatch")
        bmin = certify_bernstein_pos(Pk, F(0), F(1), f"DB1 P_{k_idx}")
        require(bmin == exp_min, f"DB1 minor {k_idx} min Bernstein {bmin} != {exp_min}")
    print("  PASS: Theorem 4(c)(2) Case B u=1/2 unsplit Bernstein minima (all 6 minors) verified.")

    # ------------------------------------------------------------------
    # 4.6 Part (c)(3): Case B super-1/2: u = 1/2 + q/20, s^2 = 1 + q/96 (all 6 minors!)
    # ------------------------------------------------------------------
    # u = (10 + q) / 20, s^2 = (96 + q) / 96
    # cg = 3q/(4u) = 15 q / (10 + q), eta = 2 cg = 30 q / (10 + q)
    # lam3 = 2 - (2/5) cg = (20 - 4 q) / (10 + q)
    # c1 = 3 + (1/20) cg = (30 + (15/4) q) / (10 + q)
    # Clear by WB = 384 * (10 + q)
    ten_plus_q = (F(10), F(1))
    WB = p_scale(ten_plus_q, F(384))
    u_b = p_scale(ten_plus_q, F(1, 20))
    u2_b = p_pow(u_b, 2)
    s2_b = p_scale((F(96), F(1)), F(1, 96))
    WB_s2 = p_scale(p_mul(ten_plus_q, (F(96), F(1))), F(4))
    WB_cg = p_scale(q, F(384 * 15))
    WB_cg_s2 = p_scale(p_mul(q, (F(96), F(1))), F(4 * 15))
    WB_eta = p_scale(WB_cg, F(2))
    WB_lam3 = p_scale((F(20), F(-4)), F(384))
    WB_c1 = p_add(p_scale(WB, F(3)), p_scale(WB_cg, F(1, 20)))
    WB_c1_s2 = p_add(p_scale(WB_s2, F(3)), p_scale(WB_cg_s2, F(1, 20)))

    DB2 = p_mat_zero(6)
    p_mat_add_rank1(DB2, WB, pe)
    p_mat_add_rank1(DB2, p_scale(WB_s2, F(-1)), pekp1)
    p_mat_add_sym_outer(DB2, p_scale(WB, F(2)), pgm1, pd)
    p_mat_add_sym_outer(DB2, p_scale(WB_s2, F(-2)), pg, pdp1)
    p_mat_add_rank1(DB2, WB_c1, pd)
    p_mat_add_rank1(DB2, p_scale(WB_c1_s2, F(-1)), pdp1)
    p_mat_add_sym_outer(DB2, p_scale(WB, F(-2)), pd, pdm1)
    p_mat_add_sym_outer(DB2, p_scale(WB_s2, F(2)), pdp1, pd)
    p_mat_add_rank1(DB2, p_scale(WB, F(1, 2)), pdm1)
    p_mat_add_rank1(DB2, p_scale(WB_s2, F(-1, 2)), pd)
    p_mat_add_rank1(DB2, WB_cg, pgm1)
    p_mat_add_rank1(DB2, p_scale(WB_cg_s2, F(-1)), pg)

    # -2 A(k+1,*) - 4 A(k+1,k) - 2 B(k,*) - lam3 B_Lip(k,k-1) - eta B_Lip(k,*)
    p_mat_add_sym_outer(
        DB2, p_scale(WB, F(-2)), p_lin_comb([(p_const(-1), pdp1), (p_const(-1), pg)]), pekp1
    )
    p_mat_add_sym_outer(
        DB2,
        p_scale(WB, F(-4)),
        p_lin_comb([(p_const(1), pd), (p_const(-1), pdp1), (p_const(-1), pdg)]),
        pdp1,
    )
    p_mat_add_sym_outer(DB2, p_scale(WB, F(-2)), pg, pyk)
    p_mat_add_rank1(DB2, p_scale(p_mul(WB, p_mul(q, u_b)), F(2)), pyk)
    p_mat_add_rank1(DB2, p_scale(p_mul(WB_lam3, u2_b), F(-1)), pdy)
    p_mat_add_rank1(DB2, WB_lam3, pdg)
    p_mat_add_rank1(DB2, p_scale(p_mul(WB_eta, u2_b), F(-1)), pyk)
    p_mat_add_rank1(DB2, WB_eta, pg)

    db2_expected_mins = [
        F(920),
        F(1766400),
        F(339148800),
        F(265302835200),
        F(798226277990400),
        F(682381766337232896, 25),
    ]
    for k_idx, exp_min in enumerate(db2_expected_mins, start=1):
        det_k = p_det(p_submatrix(DB2, list(range(k_idx))))
        Pk = det_k
        while p_eval(Pk, F(0)) == 0:
            Pk = p_div_exact(Pk, q)
        bmin = certify_bernstein_pos(Pk, F(0), F(1), f"DB2 P_{k_idx}")
        require(bmin == exp_min, f"DB2 minor {k_idx} min Bernstein {bmin} != {exp_min}")

    # Coercivity polynomial check: 4 u^2 - 3 q u - 1 == -(13/10) q - (7/50) q^2
    coerc_poly = p_sub(p_sub(p_scale(u2_b, F(4)), p_scale(p_mul(q, u_b), F(3))), p_const(1))
    require(coerc_poly == (F(0), F(-13, 10), F(-7, 50)), "DB2 coercivity poly mismatch")
    print("  PASS: Theorem 4(c)(3) Case B super-1/2 unsplit Bernstein minima (all 6 minors) verified.")

    # ------------------------------------------------------------------
    # 4.7 Exact rational R-linear trajectory replays (Case A & Case B Pythagorean triples)
    # ------------------------------------------------------------------
    # Case A replay: A = qA I + J, B = J at u = 1/2 and u = 1/2 + t/8
    for qA in (F(1, 2), F(1), F(2)):
        t_v = qA / (F(1) + qA)
        for mode in ("half", "super"):
            if mode == "half":
                u_v = F(1, 2)
                s2_v = F(1) + t_v / F(6)
                c1_v, c12_v, c2_v = F(3) + qA / F(2), F(-1), F(1, 2)
            else:
                u_v = F(1, 2) + t_v / F(8)
                s2_v = F(1) + t_v / F(16)
                c2_v = F(2) * u_v * u_v
                c12_v = F(-4) * u_v * u_v
                c1_v = F(3, 4) + F(13) * u_v**2 + F(8) * qA * u_v**3 - F(16) * u_v**4
            xs_a: list[tuple[Fraction, Fraction]] = [(F(2), F(-1)), (F(1), F(1))]
            den_A = (F(1) + qA * u_v, u_v)
            for _ in range(25):
                xk, xkm1 = xs_a[-1], xs_a[-2]
                yk = (F(2) * xk[0] - xkm1[0], F(2) * xk[1] - xkm1[1])
                rhs = (xk[0] + u_v * yk[1], xk[1] - u_v * yk[0])
                xs_a.append(c_div(rhs, den_A))
            Vs_a = []
            for k in range(1, 24):
                xk, xkm1, xkm2 = xs_a[k + 1], xs_a[k], xs_a[k - 1]
                dk, dkm1 = c_sub(xk, xkm1), c_sub(xkm1, xkm2)
                ykm1 = (F(2) * xkm1[0] - xkm2[0], F(2) * xkm1[1] - xkm2[1])
                gkm1 = (-u_v * ykm1[1], u_v * ykm1[0])
                Vk = (
                    c_norm2(xk)
                    + F(2) * (gkm1[0] * dk[0] + gkm1[1] * dk[1])
                    + c1_v * c_norm2(dk)
                    + F(2) * c12_v * (dk[0] * dkm1[0] + dk[1] * dkm1[1])
                    + c2_v * c_norm2(dkm1)
                )
                require(Vk > 0, f"Case A replay Vk <= 0 at qA={qA}, mode={mode}")
                Vs_a.append(Vk)
            for k in range(len(Vs_a) - 1):
                require(
                    s2_v * Vs_a[k + 1] <= Vs_a[k],
                    f"Case A R-linear bound violated at qA={qA}, mode={mode}, k={k}",
                )

    # Case B replay: A = J, B = qB I + sqrt(1-qB^2) J via exact Pythagorean triples (3/5, 4/5) & (5/13, 12/13)
    for qB, b_skew in ((F(3, 5), F(4, 5)), (F(5, 13), F(12, 13))):
        require(qB * qB + b_skew * b_skew == F(1), "Pythagorean triple check failed")
        for mode in ("half", "super"):
            if mode == "half":
                u_v = F(1, 2)
                s2_v = F(1) + qB / F(64)
                cg_v = qB
                c1_v = F(3) + qB / F(8)
            else:
                u_v = F(1, 2) + qB / F(20)
                s2_v = F(1) + qB / F(96)
                cg_v = F(3) * qB / (F(4) * u_v)
                c1_v = F(3) + cg_v / F(20)
            xs_b: list[tuple[Fraction, Fraction]] = [(F(-1), F(2)), (F(1), F(0))]
            den_A = (F(1), u_v)
            for _ in range(25):
                xk, xkm1 = xs_b[-1], xs_b[-2]
                yk = (F(2) * xk[0] - xkm1[0], F(2) * xk[1] - xkm1[1])
                Byk = (qB * yk[0] - b_skew * yk[1], b_skew * yk[0] + qB * yk[1])
                rhs = (xk[0] - u_v * Byk[0], xk[1] - u_v * Byk[1])
                xs_b.append(c_div(rhs, den_A))
            Vs_b = []
            for k in range(1, 24):
                xk, xkm1, xkm2 = xs_b[k + 1], xs_b[k], xs_b[k - 1]
                dk, dkm1 = c_sub(xk, xkm1), c_sub(xkm1, xkm2)
                ykm1 = (F(2) * xkm1[0] - xkm2[0], F(2) * xkm1[1] - xkm2[1])
                Bykm1 = (qB * ykm1[0] - b_skew * ykm1[1], b_skew * ykm1[0] + qB * ykm1[1])
                gkm1 = (u_v * Bykm1[0], u_v * Bykm1[1])
                Vk = (
                    c_norm2(xk)
                    + F(2) * (gkm1[0] * dk[0] + gkm1[1] * dk[1])
                    + c1_v * c_norm2(dk)
                    - F(2) * (dk[0] * dkm1[0] + dk[1] * dkm1[1])
                    + F(1, 2) * c_norm2(dkm1)
                    + cg_v * c_norm2(gkm1)
                )
                require(Vk > 0, f"Case B replay Vk <= 0 at qB={qB}, mode={mode}")
                Vs_b.append(Vk)
            for k in range(len(Vs_b) - 1):
                require(
                    s2_v * Vs_b[k + 1] <= Vs_b[k],
                    f"Case B R-linear bound violated at qB={qB}, mode={mode}, k={k}",
                )
    print("  PASS: Theorem 4 exact Case A & Case B R-linear trajectory replays verified.")


def main() -> int:
    run_section_0_negative_controls()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    print("ALL VERIFICATION CHECKS PASSED (Sections 0-4, exact rational/polynomial arithmetic).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
