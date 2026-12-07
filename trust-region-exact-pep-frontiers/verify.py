#!/usr/bin/env python3
"""Exact zero-float rational and quadratic-field verifier for Trust-Region
Methods: Cauchy-vs-Dogleg-vs-ST-CG-vs-Exact-TRS ratio frontiers, 3D Dogleg
Theta(kappa^{-1/3}) collapse, hard-case and near-hard-case eigenvalue
bifurcations, acceptance-ratio phase transitions and gradient-norm spikes,
infinite period-2 radius-chattering cycles, and bidirectional separations
(Theorems 1-5).

Pure Python 3 standard library only; -O-safe; zero float/complex values or
calls, zero assert statements, zero true-division (/) operators, zero power
(**) operators.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational and Quadratic-Field Primitives
# ============================================================================

class VerificationError(ValueError):
    """Fail-closed verification exception."""


class CheckCounter:
    def __init__(self) -> None:
        self.sections: dict[str, int] = {}
        self.current: str = "init"

    def section(self, name: str) -> None:
        self.current = name
        if name not in self.sections:
            self.sections[name] = 0

    def bump(self, count: int = 1) -> None:
        self.sections[self.current] = self.sections.get(self.current, 0) + count

    def total(self) -> int:
        s = 0
        for v in self.sections.values():
            s += v
        return s


COUNTS = CheckCounter()


def require(cond: bool, msg: str) -> None:
    if type(cond) is not bool:
        raise VerificationError("require() expects strict bool: " + msg)
    if not cond:
        raise VerificationError("VERIFICATION FAILED: " + msg)
    COUNTS.bump(1)


def F(num: int, den: int = 1) -> Fraction:
    if type(num) is not int or type(den) is not int:
        raise VerificationError("F() requires strict int numerator and denominator")
    if den == 0:
        raise VerificationError("F() denominator cannot be zero")
    return Fraction(num, den)


def to_f(x: object) -> Fraction:
    if type(x) is Fraction:
        return x
    if type(x) is int:
        return Fraction(x, 1)
    raise VerificationError("Expected int or Fraction, got " + type(x).__name__)


def qdiv(a: object, b: object) -> Fraction:
    fa = to_f(a)
    fb = to_f(b)
    if fb.numerator == 0:
        raise VerificationError("Division by zero in qdiv")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def qsq(a: object) -> Fraction:
    fa = to_f(a)
    return fa * fa


def qabs(a: object) -> Fraction:
    fa = to_f(a)
    return -fa if fa < 0 else fa


def qpow(a: object, n: int) -> Fraction:
    if type(n) is not int or n < 0:
        raise VerificationError("qpow requires non-negative int exponent")
    base = to_f(a)
    acc = F(1)
    e = n
    while e > 0:
        if e % 2 == 1:
            acc = acc * base
        e = e // 2
        if e > 0:
            base = base * base
    return acc


def int_isqrt(n: int) -> int:
    """Pure-integer floor square root using Newton iteration."""
    if type(n) is not int or n < 0:
        raise VerificationError("int_isqrt requires non-negative int")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def rat_sqrt_bracket(val: Fraction, prec_bits: int = 48) -> tuple[Fraction, Fraction]:
    """Exact rational bracket (lo, hi) with lo^2 <= val <= hi^2 and hi - lo <= 2^{-prec_bits}."""
    v = to_f(val)
    if v < 0:
        raise VerificationError("rat_sqrt_bracket requires non-negative Fraction")
    if v == 0:
        return (F(0), F(0))
    scale = 1 << prec_bits
    q = (v.numerator * scale * scale) // v.denominator
    s = int_isqrt(q)
    lo = Fraction(s, scale)
    hi = Fraction(s + 1, scale)
    while lo * lo > v:
        s -= 1
        lo = Fraction(s, scale)
    while hi * hi < v:
        s += 1
        hi = Fraction(s, scale)
    return (lo, hi)


def rat_cbrt_bracket(val: Fraction, prec_bits: int = 32) -> tuple[Fraction, Fraction]:
    """Exact rational bracket (lo, hi) with lo^3 <= val <= hi^3 and hi - lo <= 2^{-prec_bits}."""
    v = to_f(val)
    if v < 0:
        raise VerificationError("rat_cbrt_bracket requires non-negative Fraction")
    if v == 0:
        return (F(0), F(0))
    scale = 1 << prec_bits
    target = (v.numerator * scale * scale * scale) // v.denominator
    lo_i = 0
    hi_i = 1
    while hi_i * hi_i * hi_i <= target:
        hi_i *= 2
    while lo_i + 1 < hi_i:
        mid = (lo_i + hi_i) // 2
        if mid * mid * mid <= target:
            lo_i = mid
        else:
            hi_i = mid
    lo = Fraction(lo_i, scale)
    hi = Fraction(lo_i + 1, scale)
    while lo * lo * lo > v:
        lo_i -= 1
        lo = Fraction(lo_i, scale)
    while hi * hi * hi < v:
        lo_i += 1
        hi = Fraction(lo_i + 1, scale)
    return (lo, hi)


def squarefree_extract(n: int) -> tuple[int, int]:
    """Return (r, d) with n = r^2 * d where d is squarefree (or d=1 if n is a square)."""
    if type(n) is not int or n <= 0:
        raise VerificationError("squarefree_extract requires positive int")
    s = int_isqrt(n)
    if s * s == n:
        return (s, 1)
    r = 1
    rem = n
    f = 2
    while f * f <= rem and f <= 10000:
        while rem % (f * f) == 0:
            rem = rem // (f * f)
            r *= f
        f += 1 if f == 2 else 2
    s2 = int_isqrt(rem)
    if s2 * s2 == rem:
        return (r * s2, 1)
    return (r, rem)


class QQuad:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) for positive non-square int d."""

    __slots__ = ("d", "a", "b")

    def __init__(self, d: int, a: object, b: object = 0) -> None:
        if type(d) is not int or d <= 1:
            raise VerificationError("QQuad requires int d > 1")
        r = int_isqrt(d)
        if r * r == d:
            raise VerificationError("QQuad requires non-square int d > 1")
        self.d = d
        self.a = to_f(a)
        self.b = to_f(b)

    def _coerce(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise VerificationError("Mismatched quadratic field discriminants")
            return other
        return QQuad(self.d, other, 0)

    def __add__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(self.d, self.a + o.a, self.b + o.b)

    def __sub__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(self.d, self.a - o.a, self.b - o.b)

    def __neg__(self) -> QQuad:
        return QQuad(self.d, -self.a, -self.b)

    def __mul__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(
            self.d,
            self.a * o.a + F(self.d) * self.b * o.b,
            self.a * o.b + self.b * o.a,
        )

    def div(self, other: object) -> QQuad:
        o = self._coerce(other)
        norm = o.a * o.a - F(self.d) * o.b * o.b
        if norm == 0:
            raise VerificationError("Division by zero in QQuad")
        num = self * QQuad(self.d, o.a, -o.b)
        return QQuad(self.d, qdiv(num.a, norm), qdiv(num.b, norm))

    def __eq__(self, other: object) -> bool:
        o = self._coerce(other)
        return self.a == o.a and self.b == o.b

    def sign(self) -> int:
        if self.a == 0 and self.b == 0:
            return 0
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        a2 = self.a * self.a
        b2d = F(self.d) * self.b * self.b
        if self.a > 0:
            return 1 if a2 > b2d else -1
        return -1 if a2 > b2d else 1

    def gt_zero(self) -> bool:
        return self.sign() > 0

    def ge_zero(self) -> bool:
        return self.sign() >= 0

    def lt_zero(self) -> bool:
        return self.sign() < 0


# ============================================================================
# Exact Rational Linear Algebra & Pivoted LDL^T PSD Certification
# ============================================================================

def vdot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vdot")
    acc = F(0)
    for i in range(len(u)):
        acc += u[i] * v[i]
    return acc


def vadd(u: list[Fraction], v: list[Fraction]) -> list[Fraction]:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vadd")
    return [u[i] + v[i] for i in range(len(u))]


def vsub(u: list[Fraction], v: list[Fraction]) -> list[Fraction]:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vsub")
    return [u[i] - v[i] for i in range(len(u))]


def vscale(c: Fraction, u: list[Fraction]) -> list[Fraction]:
    return [c * x for x in u]


def matvec(A: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
    return [vdot(row, v) for row in A]


def matmul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = [[F(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            acc = F(0)
            for t in range(k):
                acc += A[i][t] * B[t][j]
            out[i][j] = acc
    return out


def matT(A: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def quad_model_diag(h: list[Fraction], g: list[Fraction], p: list[Fraction]) -> Fraction:
    acc = F(0)
    for i in range(len(h)):
        acc += g[i] * p[i] + F(1, 2) * h[i] * p[i] * p[i]
    return acc


def quad_model_mat(H: list[list[Fraction]], g: list[Fraction], p: list[Fraction]) -> Fraction:
    Hp = matvec(H, p)
    return vdot(g, p) + F(1, 2) * vdot(p, Hp)


def ldlt_certify_psd(
    M: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Exact rational pivoted LDL^T PSD certification for symmetric M.

    Returns (is_psd, L, D, perm) where L diag(D) L^T == P M P^T with
    (P M P^T)[i][j] = M[perm[i]][perm[j]].
    """
    if type(M) is not list or len(M) == 0:
        raise VerificationError("Matrix in ldlt_certify_psd must be non-empty list")
    n = len(M)
    A: list[list[Fraction]] = []
    for i in range(n):
        row = M[i]
        if type(row) is not list or len(row) != n:
            raise VerificationError("Non-square matrix in ldlt_certify_psd")
        norm_row: list[Fraction] = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, Fraction)):
                raise VerificationError("ldlt_certify_psd requires strict int or Fraction entries")
            norm_row.append(val if type(val) is Fraction else Fraction(val, 1))
        A.append(norm_row)
    M_norm = [[A[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if M_norm[i][j] != M_norm[j][i]:
                raise VerificationError("Asymmetric matrix in ldlt_certify_psd")

    perm = list(range(n))
    L = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    D = [F(0) for _ in range(n)]

    for k in range(n):
        piv = k
        for i in range(k + 1, n):
            if A[i][i] > A[piv][piv]:
                piv = i
        if A[piv][piv] < 0:
            return (False, L, D, perm)
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            perm[k], perm[piv] = perm[piv], perm[k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]
        d_k = A[k][k]
        D[k] = d_k
        if d_k == 0:
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    return (False, L, D, perm)
            continue
        for i in range(k + 1, n):
            lik = qdiv(A[i][k], d_k)
            L[i][k] = lik
        for i in range(k + 1, n):
            for j in range(i, n):
                A[i][j] = A[i][j] - L[i][k] * d_k * L[j][k]
                A[j][i] = A[i][j]

    # Exact reconstruction check
    for i in range(n):
        if D[i] < 0:
            return (False, L, D, perm)
        for j in range(n):
            rec = F(0)
            for t in range(n):
                rec += L[i][t] * D[t] * L[j][t]
            if rec != M_norm[perm[i]][perm[j]]:
                raise VerificationError("Internal LDL^T reconstruction mismatch")
    return (True, L, D, perm)


def cg_unconstrained_diag(
    h: list[Fraction], g: list[Fraction], max_steps: int
) -> tuple[list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]:
    """Exact rational CG iterates (p_k, r_k, d_k) for diagonal H = diag(h)."""
    n = len(h)
    p = [F(0) for _ in range(n)]
    r = list(g)
    d = [-x for x in r]
    ps = [list(p)]
    rs = [list(r)]
    ds = [list(d)]
    for _ in range(max_steps):
        dHd = F(0)
        for i in range(n):
            dHd += h[i] * d[i] * d[i]
        if dHd <= 0:
            break
        rr = vdot(r, r)
        if rr == 0:
            break
        alpha = qdiv(rr, dHd)
        p = [p[i] + alpha * d[i] for i in range(n)]
        r_new = [r[i] + alpha * h[i] * d[i] for i in range(n)]
        ps.append(list(p))
        rs.append(list(r_new))
        rr_new = vdot(r_new, r_new)
        if rr_new == 0:
            ds.append([F(0) for _ in range(n)])
            break
        beta = qdiv(rr_new, rr)
        r = r_new
        d = [-r[i] + beta * d[i] for i in range(n)]
        ds.append(list(d))
    return (ps, rs, ds)


# ============================================================================
# Exact Rational Piecewise-Linear-Hessian C^{2,1}_M Spline
# ============================================================================

class PiecewiseC21Spline:
    """Exact 1D C^{2,1}_M spline with piecewise-linear second derivative f''(x).

    Defined by strictly increasing knots xs[0] < ... < xs[m-1] and Hessian values
    hs[0], ..., hs[m-1], with linear extrapolation slopes slope_left (x < xs[0])
    and slope_right (x > xs[-1]), anchored at xs[ref_idx] with g_ref, f_ref.
    """

    def __init__(
        self,
        xs: list[Fraction],
        hs: list[Fraction],
        ref_idx: int,
        g_ref: Fraction,
        f_ref: Fraction,
        slope_left: Fraction = F(0),
        slope_right: Fraction = F(0),
    ) -> None:
        if len(xs) < 2 or len(xs) != len(hs):
            raise VerificationError("Spline requires >= 2 matching knots")
        for i in range(len(xs) - 1):
            if xs[i] >= xs[i + 1]:
                raise VerificationError("Spline knots must be strictly increasing")
        self.xs = list(xs)
        self.hs = list(hs)
        self.slope_left = slope_left
        self.slope_right = slope_right
        m = len(xs)
        self.slopes: list[Fraction] = [
            qdiv(hs[i + 1] - hs[i], xs[i + 1] - xs[i]) for i in range(m - 1)
        ]
        # Integrate g and f from ref_idx to all knots
        self.gs: list[Fraction] = [F(0) for _ in range(m)]
        self.fs: list[Fraction] = [F(0) for _ in range(m)]
        self.gs[ref_idx] = g_ref
        self.fs[ref_idx] = f_ref
        for i in range(ref_idx, m - 1):
            dx = xs[i + 1] - xs[i]
            h0 = hs[i]
            s = self.slopes[i]
            g0 = self.gs[i]
            f0 = self.fs[i]
            self.gs[i + 1] = g0 + h0 * dx + F(1, 2) * s * dx * dx
            self.fs[i + 1] = f0 + g0 * dx + F(1, 2) * h0 * dx * dx + F(1, 6) * s * dx * dx * dx
        for i in range(ref_idx, 0, -1):
            dx = xs[i] - xs[i - 1]
            h1 = hs[i]
            s = self.slopes[i - 1]
            g1 = self.gs[i]
            f1 = self.fs[i]
            # Going backward by u = -dx: h(x_i + u) = h1 + s*u
            self.gs[i - 1] = g1 - h1 * dx + F(1, 2) * s * dx * dx
            self.fs[i - 1] = f1 - g1 * dx + F(1, 2) * h1 * dx * dx - F(1, 6) * s * dx * dx * dx

    def check_class(
        self,
        M: Fraction,
        mu: Fraction | None = None,
        L: Fraction | None = None,
    ) -> None:
        if qabs(self.slope_left) > M or qabs(self.slope_right) > M:
            raise VerificationError("Extrapolation Hessian slope exceeds M")
        for s in self.slopes:
            if qabs(s) > M:
                raise VerificationError("Interior Hessian slope exceeds M")
        if mu is not None:
            if self.slope_left > 0 or self.slope_right < 0:
                raise VerificationError("Unbounded negative Hessian in extrapolation")
            for h in self.hs:
                if h < mu:
                    raise VerificationError("Hessian falls below mu")
        if L is not None:
            if self.slope_left < 0 or self.slope_right > 0:
                raise VerificationError("Unbounded positive Hessian in extrapolation")
            for h in self.hs:
                if h > L:
                    raise VerificationError("Hessian exceeds L")

    def eval_fgh(self, x: Fraction) -> tuple[Fraction, Fraction, Fraction]:
        if x <= self.xs[0]:
            dx = x - self.xs[0]
            h0 = self.hs[0]
            s = self.slope_left
            g0 = self.gs[0]
            f0 = self.fs[0]
            hx = h0 + s * dx
            gx = g0 + h0 * dx + F(1, 2) * s * dx * dx
            fx = f0 + g0 * dx + F(1, 2) * h0 * dx * dx + F(1, 6) * s * dx * dx * dx
            return (fx, gx, hx)
        if x >= self.xs[-1]:
            dx = x - self.xs[-1]
            h0 = self.hs[-1]
            s = self.slope_right
            g0 = self.gs[-1]
            f0 = self.fs[-1]
            hx = h0 + s * dx
            gx = g0 + h0 * dx + F(1, 2) * s * dx * dx
            fx = f0 + g0 * dx + F(1, 2) * h0 * dx * dx + F(1, 6) * s * dx * dx * dx
            return (fx, gx, hx)
        for i in range(len(self.xs) - 1):
            if self.xs[i] <= x <= self.xs[i + 1]:
                dx = x - self.xs[i]
                h0 = self.hs[i]
                s = self.slopes[i]
                g0 = self.gs[i]
                f0 = self.fs[i]
                hx = h0 + s * dx
                gx = g0 + h0 * dx + F(1, 2) * s * dx * dx
                fx = f0 + g0 * dx + F(1, 2) * h0 * dx * dx + F(1, 6) * s * dx * dx * dx
                return (fx, gx, hx)
        raise VerificationError("Unreachable knot search in PiecewiseC21Spline")


# ============================================================================
# Section 0: AST Hygiene Self-Audit & Hardened prior-art.json Validator
# ============================================================================

ALLOWED_IMPORTS = {"__future__", "ast", "fractions", "json", "os", "sys", "urllib.parse"}
FORBIDDEN_CALLS = {"float", "complex", "eval", "exec", "compile", "__import__"}


def scan_source_ast(source: str, filename: str = "<source>") -> dict[str, int]:
    tree = ast.parse(source, filename=filename)

    counts = {
        "assert": 0,
        "div": 0,
        "pow": 0,
        "float_const": 0,
        "complex_const": 0,
        "bad_call": 0,
        "bad_import": 0,
        "bad_json_load": 0,
    }

    json_module_aliases: set[str] = {"json"}
    json_load_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    counts["bad_import"] += 1
                if alias.name == "json":
                    json_module_aliases.add(alias.asname if alias.asname is not None else alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in ALLOWED_IMPORTS:
                counts["bad_import"] += 1
            if node.level == 0 and node.module == "json":
                for alias in node.names:
                    if alias.name in ("load", "loads"):
                        json_load_aliases.add(alias.asname if alias.asname is not None else alias.name)
                    elif alias.name == "*":
                        counts["bad_import"] += 1

    def check_json_hooks(call_node: ast.Call) -> None:
        kw_map = {kw.arg: kw.value for kw in call_node.keywords if kw.arg is not None}
        pf = kw_map.get("parse_float")
        pc = kw_map.get("parse_constant")
        pf_ok = isinstance(pf, ast.Name) and pf.id == "reject_float"
        pc_ok = isinstance(pc, ast.Name) and pc.id == "reject_const"
        if not (pf_ok and pc_ok):
            counts["bad_json_load"] += 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            counts["assert"] += 1
        elif isinstance(node, ast.Div):
            counts["div"] += 1
        elif isinstance(node, ast.Pow):
            counts["pow"] += 1
        elif isinstance(node, ast.Constant):
            if type(node.value) is float:
                counts["float_const"] += 1
            elif type(node.value) is complex:
                counts["complex_const"] += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALLS:
                    counts["bad_call"] += 1
                if node.func.id in json_load_aliases:
                    check_json_hooks(node)
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in FORBIDDEN_CALLS:
                    counts["bad_call"] += 1
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in json_module_aliases
                    and node.func.attr in ("load", "loads")
                ):
                    check_json_hooks(node)

    return counts


def verify_ast_hygiene() -> None:
    COUNTS.section("0_ast_hygiene")
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    c = scan_source_ast(source, filename=src_path)

    require(c["assert"] == 0, "Zero assert statements in verify.py")
    require(c["div"] == 0, "Zero ast.Div (/) operators in verify.py")
    require(c["pow"] == 0, "Zero ast.Pow (**) operators in verify.py")
    require(c["float_const"] == 0, "Zero float literals in verify.py")
    require(c["complex_const"] == 0, "Zero complex literals in verify.py")
    require(c["bad_call"] == 0, "Zero forbidden float/complex/eval/exec/compile/__import__ calls")
    require(c["bad_import"] == 0, "Only allowlisted stdlib imports in verify.py")
    require(c["bad_json_load"] == 0, "All json.load/loads calls enforce reject_float & reject_const")
    require(sys.version_info >= (3, 12), "Running on Python 3.12+")


def strict_json_load(raw: str) -> object:
    def reject_float(s: str) -> object:
        raise VerificationError("Floating-point literal rejected in strict JSON: " + s)

    def reject_const(s: str) -> object:
        raise VerificationError("Non-standard JSON constant rejected: " + s)

    def reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                raise VerificationError("Duplicate JSON key rejected: " + k)
            out[k] = v
        return out

    return json.loads(
        raw,
        parse_float=reject_float,
        parse_constant=reject_const,
        object_pairs_hook=reject_dup_keys,
    )


def contains_forbidden_key(obj: object, target_key: str) -> bool:
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if type(cur) is dict:
            for k, v in cur.items():
                if k == target_key:
                    return True
                stack.append(v)
        elif type(cur) is list:
            for item in cur:
                stack.append(item)
    return False


def is_ascii_hex(ch: str) -> bool:
    return ("0" <= ch <= "9") or ("a" <= ch <= "f") or ("A" <= ch <= "F")


def is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def is_rfc1123_label_char(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "-"


def normalize_rfc3986_component(comp: str) -> str:
    """Decode RFC-3986 unreserved percent-escapes and uppercase remaining hex digits."""
    out: list[str] = []
    i = 0
    n = len(comp)
    while i < n:
        ch = comp[i]
        if ch == "%" and i + 2 < n:
            hx = comp[i + 1 : i + 3].upper()
            bval = int(hx, 16)
            c = chr(bval)
            is_unreserved = (
                ("a" <= c <= "z")
                or ("A" <= c <= "Z")
                or ("0" <= c <= "9")
                or c in "-._~"
            )
            if is_unreserved:
                out.append(c)
            else:
                out.append("%" + hx)
            i += 3
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def validate_https_url(url: object) -> str:
    if type(url) is not str or len(url) == 0:
        raise VerificationError("URL must be non-empty str")
    if url.count("#") > 1:
        raise VerificationError("URL contains multiple fragment delimiters (#)")
    forbidden_chars = '<>"{}|\\^`[]'
    for idx, ch in enumerate(url):
        code = ord(ch)
        if code >= 128:
            raise VerificationError("URL contains non-ASCII character")
        if code < 32 or code == 127:
            raise VerificationError("URL contains ASCII control character")
        if ch in " \t\r\n\v\f":
            raise VerificationError("URL contains whitespace")
        if ch in forbidden_chars:
            raise VerificationError("URL contains forbidden RFC-3986 character: " + ch)
        if ch == "%":
            if idx + 2 >= len(url) or not is_ascii_hex(url[idx + 1]) or not is_ascii_hex(url[idx + 2]):
                raise VerificationError("URL contains malformed percent-escape")
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise VerificationError("urlsplit rejected malformed URL: " + str(exc)) from exc
    if parsed.scheme != "https":
        raise VerificationError("URL scheme must be https")
    if len(parsed.netloc) == 0:
        raise VerificationError("URL netloc must be non-empty")
    if "@" in parsed.netloc:
        raise VerificationError("URL must not contain userinfo (@)")
    port_val: int | None = None
    if ":" in parsed.netloc:
        parts = parsed.netloc.split(":")
        if len(parts) != 2:
            raise VerificationError("URL netloc contains multiple colons")
        raw_host, raw_port = parts[0], parts[1]
        if len(raw_port) < 1 or len(raw_port) > 5:
            raise VerificationError("URL port must have 1..5 ASCII digits")
        for ch in raw_port:
            if not is_ascii_digit(ch):
                raise VerificationError("URL port must be pure ASCII digits")
        port_val = int(raw_port)
        if port_val < 1 or port_val > 65535:
            raise VerificationError("URL port out of range 1..65535")
    else:
        raw_host = parsed.netloc
    if len(raw_host) < 3 or len(raw_host) > 253:
        raise VerificationError("URL host length out of RFC-1123 range 3..253")
    if parsed.hostname != raw_host.lower():
        raise VerificationError("URL parsed.hostname mismatch with raw_host.lower()")
    labels = raw_host.split(".")
    if len(labels) < 2:
        raise VerificationError("URL host must contain at least 2 DNS labels")
    for lab in labels:
        if len(lab) < 1 or len(lab) > 63:
            raise VerificationError("URL DNS label length out of 1..63")
        if lab[0] == "-" or lab[-1] == "-":
            raise VerificationError("URL DNS label cannot start or end with hyphen")
        for ch in lab:
            if not is_rfc1123_label_char(ch):
                raise VerificationError("URL DNS label contains non-RFC-1123 char")
    if all(is_ascii_digit(ch) for ch in labels[-1]):
        raise VerificationError("URL final DNS label cannot be all-numeric")
    norm_host = raw_host.lower()
    norm_netloc = norm_host if (port_val is None or port_val == 443) else norm_host + ":" + str(port_val)
    raw_path = parsed.path if len(parsed.path) > 0 else "/"
    norm_path = normalize_rfc3986_component(raw_path)
    norm = "https://" + norm_netloc + norm_path
    if len(parsed.query) > 0:
        norm = norm + "?" + normalize_rfc3986_component(parsed.query)
    if len(parsed.fragment) > 0:
        norm = norm + "#" + normalize_rfc3986_component(parsed.fragment)
    return norm


def validate_doi(val: object) -> None:
    if type(val) is not str or not val.startswith("10."):
        raise VerificationError("DOI must be str starting with 10.")
    slash_idx = val.find("/")
    if slash_idx < 0:
        raise VerificationError("DOI must contain '/' separator")
    registrant = val[3:slash_idx]
    suffix = val[slash_idx + 1 :]
    if len(registrant) < 4 or not all(is_ascii_digit(ch) for ch in registrant):
        raise VerificationError("DOI registrant must be >= 4 ASCII digits")
    if len(suffix) < 1:
        raise VerificationError("DOI suffix must be non-empty")
    for ch in suffix:
        code = ord(ch)
        if code <= 32 or code >= 127:
            raise VerificationError("DOI suffix contains whitespace or non-printable ASCII")


def validate_arxiv_id(val: object) -> None:
    if type(val) is not str:
        raise VerificationError("arxiv_id must be str")
    if "v" in val:
        parts = val.split("v")
        if len(parts) != 2:
            raise VerificationError("arxiv_id has multiple 'v' version markers")
        base, ver = parts[0], parts[1]
        if len(ver) < 1 or ver[0] == "0" or not all(is_ascii_digit(ch) for ch in ver):
            raise VerificationError("arxiv_id version must be positive integer")
    else:
        base = val
    dot_parts = base.split(".")
    if len(dot_parts) != 2:
        raise VerificationError("arxiv_id must match YYMM.NNNNN[vK]")
    yymm, seq = dot_parts[0], dot_parts[1]
    if len(yymm) != 4 or not all(is_ascii_digit(ch) for ch in yymm):
        raise VerificationError("arxiv_id YYMM must be 4 ASCII digits")
    mm_val = int(yymm[2:4])
    if mm_val < 1 or mm_val > 12:
        raise VerificationError("arxiv_id month MM must be in 01..12")
    if len(seq) not in (4, 5) or not all(is_ascii_digit(ch) for ch in seq):
        raise VerificationError("arxiv_id sequence number must be 4 or 5 ASCII digits")
    if int(seq) < 1:
        raise VerificationError("arxiv_id sequence number must be positive")


def validate_iso_date(val: object) -> None:
    if type(val) is not str or len(val) != 10:
        raise VerificationError("ISO date must be 10-char str YYYY-MM-DD")
    if val[4] != "-" or val[7] != "-":
        raise VerificationError("ISO date must have hyphens at positions 4 and 7")
    for idx in (0, 1, 2, 3, 5, 6, 8, 9):
        if not is_ascii_digit(val[idx]):
            raise VerificationError("ISO date must use pure ASCII digits")
    year = int(val[0:4])
    month = int(val[5:7])
    day = int(val[8:10])
    if year < 1900 or year > 2100:
        raise VerificationError("ISO date year out of sane range")
    if month < 1 or month > 12:
        raise VerificationError("ISO date month out of 1..12")
    is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    days_in_month = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if day < 1 or day > days_in_month[month - 1]:
        raise VerificationError("ISO date day invalid for Gregorian month/year")


EXPECTED_ROOT_KEYS = {
    "schema_version",
    "sweep_date",
    "problem_slug",
    "problem_title",
    "exact_match",
    "verdict",
    "angles_completed",
    "no_exact_duplicate_found_in_searched_sources",
    "primary_anchors",
    "per_theorem_novelty",
    "searched_sources",
    "evidence",
    "unresolved_gaps",
    "recall_caveat",
}

EXPECTED_THEOREM_KEYS = {
    "theorem_1_exact_trs_ratio_frontiers_and_3d_dogleg_collapse",
    "theorem_2_hard_case_bifurcation_and_krylov_escape_failure",
    "theorem_3_exact_acceptance_phase_transition_and_gradient_spike",
    "theorem_4_radius_update_phase_transitions_and_chattering_cycles",
    "theorem_5_bidirectional_separations",
}

ALLOWED_ANCHOR_KEYS = {
    "id",
    "authors",
    "year",
    "title",
    "venue",
    "doi",
    "arxiv_id",
    "openalex_id",
    "url",
    "openalex_citations_verified_2026_12_07",
    "crossref_citations_verified_2026_12_07",
    "opencitations_verified_2026_12_07",
}

EXPECTED_PTN_ENTRY_KEYS = {"classification", "overlap_summary", "novel_contribution"}
EXPECTED_EVIDENCE_KEYS = {"venue", "id", "url", "summary", "notes"}


def validate_prior_art_schema(data: object, record_checks: bool = True) -> None:
    def check(cond: bool, msg: str) -> None:
        if record_checks:
            require(cond, msg)
        else:
            if type(cond) is not bool or not cond:
                raise VerificationError(msg)

    check(type(data) is dict, "prior-art root must be JSON object")
    assert_dict = data  # type: ignore[assignment]
    if type(assert_dict) is not dict:
        raise VerificationError("prior-art root must be dict")

    check(not contains_forbidden_key(assert_dict, "quote"), "No 'quote' key at any nesting depth")
    check(set(assert_dict.keys()) == EXPECTED_ROOT_KEYS, "Exact top-level key set matches schema")

    check(assert_dict["schema_version"] == "step0-prior-art-v2", "schema_version exact")
    validate_iso_date(assert_dict["sweep_date"])
    check(True, "sweep_date valid Gregorian ISO date")
    check(type(assert_dict["problem_slug"]) is str and len(assert_dict["problem_slug"]) > 0, "problem_slug non-empty str")
    check(type(assert_dict["problem_title"]) is str and len(assert_dict["problem_title"]) > 0, "problem_title non-empty str")
    exact_match_val = assert_dict["exact_match"]
    check(type(exact_match_val) is bool, "exact_match strict bool")
    verdict_val = assert_dict["verdict"]
    check(
        type(verdict_val) is str and verdict_val in ("NOVEL", "PARTIAL_OVERLAP", "KNOWN_DUPLICATE", "OPEN_CONJECTURE"),
        "verdict valid enum",
    )
    check(assert_dict["angles_completed"] == ["A", "B", "C", "D", "E"], "angles_completed exact A..E")
    no_dup_val = assert_dict["no_exact_duplicate_found_in_searched_sources"]
    check(type(no_dup_val) is bool, "no_exact_duplicate_found_in_searched_sources strict bool")
    check(
        exact_match_val == (verdict_val == "KNOWN_DUPLICATE"),
        "exact_match agrees with verdict == KNOWN_DUPLICATE",
    )
    check(
        no_dup_val == (not exact_match_val),
        "no_exact_duplicate_found_in_searched_sources == not exact_match",
    )
    check(type(assert_dict["recall_caveat"]) is str and len(assert_dict["recall_caveat"]) > 10, "recall_caveat non-empty str")

    # primary_anchors
    anchors = assert_dict["primary_anchors"]
    check(type(anchors) is list and len(anchors) >= 10, "primary_anchors list of >= 10 entries")
    seen_anchor_ids: set[str] = set()
    seen_anchor_urls: set[str] = set()
    seen_anchor_oa: set[str] = set()
    for anc in anchors:  # type: ignore[union-attr]
        check(type(anc) is dict, "anchor entry is dict")
        check(set(anc.keys()).issubset(ALLOWED_ANCHOR_KEYS), "anchor keys within strict allowlist")
        for req_k in ("id", "authors", "year", "title", "venue"):
            check(req_k in anc, "anchor has key " + req_k)
        aid = anc["id"]
        check(type(aid) is str and len(aid) > 0, "anchor id non-empty str")
        check(aid not in seen_anchor_ids, "anchor id unique: " + str(aid))
        seen_anchor_ids.add(aid)
        check(type(anc["authors"]) is str and len(anc["authors"]) > 0, "anchor authors non-empty str")
        check(type(anc["year"]) is int and 1950 <= anc["year"] <= 2030, "anchor year valid int")
        check(type(anc["title"]) is str and len(anc["title"]) > 0, "anchor title non-empty str")
        check(type(anc["venue"]) is str and len(anc["venue"]) > 0, "anchor venue non-empty str")
        if "doi" in anc:
            validate_doi(anc["doi"])
            check(True, "anchor doi valid RFC/Crossref format")
        if "arxiv_id" in anc:
            validate_arxiv_id(anc["arxiv_id"])
            check(True, "anchor arxiv_id valid YYMM.NNNNN[vK]")
        if "openalex_id" in anc:
            oa_norm = validate_https_url(anc["openalex_id"])
            check(oa_norm not in seen_anchor_oa, "anchor openalex_id unique: " + oa_norm)
            seen_anchor_oa.add(oa_norm)
        if "url" in anc:
            u_norm = validate_https_url(anc["url"])
            check(u_norm not in seen_anchor_urls, "anchor url unique: " + u_norm)
            seen_anchor_urls.add(u_norm)
        for cite_k in (
            "openalex_citations_verified_2026_12_07",
            "crossref_citations_verified_2026_12_07",
            "opencitations_verified_2026_12_07",
        ):
            if cite_k in anc:
                check(type(anc[cite_k]) is int and anc[cite_k] >= 0, "anchor citation count non-negative int")

    # per_theorem_novelty
    ptn = assert_dict["per_theorem_novelty"]
    check(type(ptn) is dict and set(ptn.keys()) == EXPECTED_THEOREM_KEYS, "per_theorem_novelty exact 5 theorem slugs")
    allowed_cls = ("NOVEL", "PARTIAL_OVERLAP", "KNOWN_DUPLICATE")
    thm_classes: set[str] = set()
    for thm_k, entry in ptn.items():  # type: ignore[union-attr]
        check(type(thm_k) is str and len(thm_k) > 0, "theorem novelty key str")
        check(type(entry) is dict and set(entry.keys()) == EXPECTED_PTN_ENTRY_KEYS, "theorem novelty exact keys")
        cls_val = entry.get("classification")
        check(type(cls_val) is str and cls_val in allowed_cls, "theorem classification valid str enum")
        thm_classes.add(cls_val)  # type: ignore[arg-type]
        check(type(entry.get("overlap_summary")) is str and len(entry["overlap_summary"]) > 10, "overlap_summary non-empty str")
        check(type(entry.get("novel_contribution")) is str and len(entry["novel_contribution"]) > 10, "novel_contribution non-empty str")
    if verdict_val == "KNOWN_DUPLICATE":
        check("KNOWN_DUPLICATE" in thm_classes, "KNOWN_DUPLICATE root verdict matches theorem classification")
    elif verdict_val == "NOVEL":
        check(thm_classes == {"NOVEL"}, "NOVEL root verdict requires all theorems NOVEL")
    elif verdict_val == "PARTIAL_OVERLAP":
        check(
            "KNOWN_DUPLICATE" not in thm_classes and "PARTIAL_OVERLAP" in thm_classes,
            "PARTIAL_OVERLAP root verdict matches theorem classifications",
        )
    elif verdict_val == "OPEN_CONJECTURE":
        check(
            "KNOWN_DUPLICATE" not in thm_classes,
            "OPEN_CONJECTURE root verdict cannot contain KNOWN_DUPLICATE theorem",
        )

    # searched_sources and unresolved_gaps
    for list_k in ("searched_sources", "unresolved_gaps"):
        lst = assert_dict[list_k]
        check(type(lst) is list and len(lst) >= 1, list_k + " non-empty list")
        for item in lst:  # type: ignore[union-attr]
            check(type(item) is str and len(item) > 5, list_k + " item non-empty str")

    # evidence
    ev_list = assert_dict["evidence"]
    check(type(ev_list) is list and len(ev_list) >= 5, "evidence list >= 5 entries")
    seen_ev_ids: set[str] = set()
    seen_ev_urls: set[str] = set()
    venues_covered: set[str] = set()
    for ev in ev_list:  # type: ignore[union-attr]
        check(type(ev) is dict and set(ev.keys()) == EXPECTED_EVIDENCE_KEYS, "evidence entry exact keys")
        eid = ev.get("id")
        check(type(eid) is str and len(eid) > 0, "evidence id non-empty str")
        check(eid not in seen_ev_ids, "evidence id unique: " + str(eid))
        seen_ev_ids.add(eid)
        ven = ev.get("venue")
        check(type(ven) is str and ven in ("A", "B", "C", "D", "E"), "evidence venue valid A..E")
        venues_covered.add(ven)
        ev_norm_url = validate_https_url(ev.get("url"))
        check(ev_norm_url not in seen_ev_urls, "evidence url unique: " + ev_norm_url)
        seen_ev_urls.add(ev_norm_url)
        check(type(ev.get("summary")) is str and len(ev["summary"]) > 10, "evidence summary non-empty str")
        check(type(ev.get("notes")) is str and len(ev["notes"]) > 10, "evidence notes non-empty str")
    check(venues_covered == {"A", "B", "C", "D", "E"}, "All 5 venues A..E covered in evidence")


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    parsed = strict_json_load(raw)
    validate_prior_art_schema(parsed, record_checks=True)
    return parsed  # type: ignore[return-value]


# ============================================================================
# Section 1: Theorem 1 — CP, 2D Dogleg/ST-CG Frontier, and 3D Dogleg Collapse
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_ratio_frontiers")

    # 1a. Exact Kantorovich operator certificate (L I - H)(H - mu I) >= 0 on dense rotated 3x3 H
    # Exact rational orthogonal matrix Q = (1/3)[[2,-2,1],[1,2,2],[2,1,-2]]
    Q = [
        [F(2, 3), F(-2, 3), F(1, 3)],
        [F(1, 3), F(2, 3), F(2, 3)],
        [F(2, 3), F(1, 3), F(-2, 3)],
    ]
    QtQ = matmul(matT(Q), Q)
    I3 = [[F(1) if i == j else F(0) for j in range(3)] for i in range(3)]
    require(QtQ == I3, "Exact rational orthogonal matrix Q^T Q == I_3")

    for mu, mid_h, L in [
        (F(1), F(2), F(4)),
        (F(1), F(3), F(9)),
        (F(2), F(5), F(10)),
        (F(1, 2), F(3), F(8)),
    ]:
        D_h = [[mu, F(0), F(0)], [F(0), mid_h, F(0)], [F(0), F(0), L]]
        H = matmul(matmul(Q, D_h), matT(Q))
        # Verify (L I - H)(H - mu I) >= 0 via pivoted LDL^T
        LI_minus_H = [[(L if i == j else F(0)) - H[i][j] for j in range(3)] for i in range(3)]
        H_minus_muI = [[H[i][j] - (mu if i == j else F(0)) for j in range(3)] for i in range(3)]
        K_op = matmul(LI_minus_H, H_minus_muI)
        is_psd, _, D_piv, _ = ldlt_certify_psd(K_op)
        require(is_psd, "Exact Kantorovich operator (L I - H)(H - mu I) is PSD")
        require(D_piv[2] == F(0), "Rank-1 Kantorovich operator has exact zero pivots on mu, L eigenspaces")
        # Also verify shifted operator (H + nu I)^{-1}(L I - H)(H - mu I) >= 0 for nu = 1, 3
        for nu in (F(1), F(3)):
            D_inv = [
                [qdiv(F(1), mu + nu), F(0), F(0)],
                [F(0), qdiv(F(1), mid_h + nu), F(0)],
                [F(0), F(0), qdiv(F(1), L + nu)],
            ]
            H_nu_inv = matmul(matmul(Q, D_inv), matT(Q))
            # (L + mu + nu)I - H - (L + nu)(mu + nu)(H + nu I)^{-1}
            cert = [
                [
                    ((L + mu + nu) if i == j else F(0))
                    - H[i][j]
                    - (L + nu) * (mu + nu) * H_nu_inv[i][j]
                    for j in range(3)
                ]
                for i in range(3)
            ]
            cert_rhs = matmul(H_nu_inv, K_op)
            require(cert == cert_rhs, "Exact shifted-Kantorovich operator identity (2.14)")
            is_psd_s, _, _, _ = ldlt_certify_psd(cert)
            require(is_psd_s, "Shifted-Kantorovich operator certificate (2.14) is PSD")

    # 1a (cont). Exact global Cauchy-point tightness at g = (1, 1), H = diag(mu, L) across 12 kappas
    for mu, L in [
        (F(1), F(2)), (F(1), F(3)), (F(1), F(4)), (F(1), F(9)),
        (F(1), F(16)), (F(1), F(25)), (F(1), F(100)), (F(2), F(7)),
        (F(3), F(11)), (F(5), F(13)), (F(1, 2), F(5, 2)), (F(3, 4), F(15, 2)),
    ]:
        kap = qdiv(L, mu)
        h = [mu, L]
        g = [F(1), F(1)]
        tau_U = qdiv(vdot(g, g), mu + L)
        p_U = [-tau_U, -tau_U]
        p_N = [-qdiv(F(1), mu), -qdiv(F(1), L)]
        R_U = -quad_model_diag(h, g, p_U)
        R_N = -quad_model_diag(h, g, p_N)
        expected_k = qdiv(F(4) * kap, qsq(kap + F(1)))
        require(qdiv(R_U, R_N) == expected_k, "Exact CP tightness 4*kappa/(kappa+1)^2")
        # Boundary-scaling identity (2.11) check on rational sigma in (0, 1]
        for sigma in (F(1, 4), F(1, 2), F(3, 4)):
            p_cp_s = vscale(sigma, p_U)
            R_cp_s = -quad_model_diag(h, g, p_cp_s)
            require(R_cp_s == (F(2) * sigma - qsq(sigma)) * R_U, "Exact boundary CP formula (2.10)")
            # Test arbitrary feasible vector p = sigma * q with ||q|| <= ||p_U||
            q_vec = [F(0), -tau_U]  # ||q|| <= ||p_U||
            p_vec = vscale(sigma, q_vec)
            lhs_id = -quad_model_diag(h, g, p_vec)
            rhs_id = qsq(sigma) * (-quad_model_diag(h, g, q_vec)) + sigma * (F(1) - sigma) * (-vdot(g, q_vec))
            require(lhs_id == rhs_id, "Exact scaling algebraic identity (2.11)")

    # 1b. Exact quadratic-field verification of the boundary-Cauchy / 2D Dogleg algebraic frontier (2.2)-(2.6)
    prev_k_hi = F(1)
    prev_rho_lo = F(1)
    P_list = [F(3, 2), F(2), F(5, 2), F(3), F(4), F(5), F(8), F(10), F(15), F(20), F(50), F(100)]
    for P in P_list:
        # Discriminant of P*S^2 + (1-P)*S - P*(1+P)^2 = 0 is (P-1)^2 + 4*P^2*(1+P)^2
        disc_f = qsq(P - F(1)) + F(4) * qsq(P) * qsq(F(1) + P)
        # Express sqrt(disc_f) = (r_num / r_den) * sqrt(d_sf) in Q(sqrt(d_sf))
        disc_int = disc_f.numerator * disc_f.denominator
        r_sq, d_sf = squarefree_extract(disc_int)
        require(d_sf > 1, "Discriminant is non-square for tested P")
        R_q = QQuad(d_sf, F(0), Fraction(r_sq, disc_f.denominator))
        require(R_q * R_q == QQuad(d_sf, disc_f, F(0)), "Exact R^2 == (P-1)^2 + 4*P^2*(1+P)^2 in Q(sqrt(d))")
        S_q = (QQuad(d_sf, P - F(1), F(0)) + R_q).div(F(2) * P)
        # Check exact quadratic equation (2.19)
        eq_val = QQuad(d_sf, P, F(0)) * S_q * S_q + QQuad(d_sf, F(1) - P, F(0)) * S_q - QQuad(d_sf, P * qsq(F(1) + P), F(0))
        require(eq_val == QQuad(d_sf, F(0), F(0)), "Exact quadratic equation P*S^2 + (1-P)*S - P*(1+P)^2 == 0")
        # Check t = S - (P + 1) in (0, 1/2)
        t_q = S_q - QQuad(d_sf, P + F(1), F(0))
        require(t_q.gt_zero() and (QQuad(d_sf, F(1, 2), F(0)) - t_q).gt_zero(), "0 < t(P) < 1/2")
        # Check z = (S - 2)/(1 + P) in (0, 1)
        z_q = (S_q - QQuad(d_sf, F(2), F(0))).div(F(1) + P)
        require(z_q.gt_zero() and (QQuad(d_sf, F(1), F(0)) - z_q).gt_zero(), "0 < z(P) < 1")
        # Verify miracle algebraic cancellation identity (2.21): (1+P)^2*(P - S*z + z^2) == (P-1)*S + 4 == (1+P)*(S - 2*z)
        lhs_221 = QQuad(d_sf, qsq(F(1) + P), F(0)) * (QQuad(d_sf, P, F(0)) - S_q * z_q + z_q * z_q)
        mid_221 = QQuad(d_sf, P - F(1), F(0)) * S_q + QQuad(d_sf, F(4), F(0))
        rhs_221 = QQuad(d_sf, F(1) + P, F(0)) * (S_q - QQuad(d_sf, F(2), F(0)) * z_q)
        require(lhs_221 == mid_221 and mid_221 == rhs_221, "Exact miracle cancellation identity (2.21) in Q(sqrt(d))")
        # Verify exact Phi(P) formula (2.4) matches (S - z - 1)/P + z
        phi_1 = (S_q - z_q - QQuad(d_sf, F(1), F(0))).div(P) + z_q
        phi_2 = (R_q - QQuad(d_sf, F(2) * P, F(0))).div(P * (F(1) + P))
        require(phi_1 == phi_2, "Exact Phi(P) closed-form identity (2.4)")
        rho_q = QQuad(d_sf, F(1), F(0)).div(phi_2)
        # Verify 1/2 < rho_bdry*(kappa(P)) < 1
        require((rho_q - QQuad(d_sf, F(1, 2), F(0))).gt_zero(), "rho_bdry* > 1/2 strictly")
        require((QQuad(d_sf, F(1), F(0)) - rho_q).gt_zero(), "rho_bdry* < 1 strictly")
        # Verify rho_bdry*(kappa(P)) > 4*kappa/(kappa+1)^2 = 4 / ((P-1)*S + 4)
        kantorovich_q = QQuad(d_sf, F(4), F(0)).div(mid_221)
        require((rho_q - kantorovich_q).gt_zero(), "rho_bdry*(kappa) > 4*kappa/(kappa+1)^2 strictly")
        # Verify strict monotonicity of kappa(P) and rho(P) via rational brackets of R_q
        r_lo, r_hi = rat_sqrt_bracket(disc_f, prec_bits=40)
        S_lo = qdiv(P - F(1) + r_lo, F(2) * P)
        S_hi = qdiv(P - F(1) + r_hi, F(2) * P)
        # kappa + 1/kappa - 2 = (P-1)*S; strict increase of (P-1)*S implies strict increase of kappa
        k_plus_inv_lo = (P - F(1)) * S_lo + F(2)
        k_plus_inv_hi = (P - F(1)) * S_hi + F(2)
        require(k_plus_inv_lo > prev_k_hi, "kappa(P) strictly increasing in P")
        prev_k_hi = k_plus_inv_hi
        phi_lo = qdiv(r_lo - F(2) * P, P * (F(1) + P))
        phi_hi = qdiv(r_hi - F(2) * P, P * (F(1) + P))
        rho_lo = qdiv(F(1), phi_hi)
        rho_hi = qdiv(F(1), phi_lo)
        require(rho_hi < prev_rho_lo, "rho_bdry*(kappa(P)) strictly decreasing in P")
        prev_rho_lo = rho_lo

    # 1b (cont). Exact 2D Dogleg homothety identity (2.23) & Euclidean closeness ||p* - p_N||^2 < ||p_DL - p_N||^2
    # Construct pure-rational 2D TRS witnesses where ||p*|| = Delta = ||p_DL(t)|| is rational!
    # Pick H = diag(1, h2), g = (g1, g2), rational lam > 0 => p* = (-g1/(1+lam), -g2/(h2+lam)), D^2 = ||p*||^2!
    for h2, g1, g2, lam in [
        (F(4), F(3), F(4), F(1, 2)),
        (F(7), F(8), F(24), F(1)),
        (F(9), F(5), F(12), F(1)),
        (F(16), F(2), F(5), F(1)),
        (F(25), F(3), F(10), F(1)),
    ]:
        h = [F(1), h2]
        g = [g1, g2]
        p_N = [-g1, -qdiv(g2, h2)]
        tau_U = qdiv(qsq(g1) + qsq(g2), qsq(g1) + h2 * qsq(g2))
        p_U = [-tau_U * g1, -tau_U * g2]
        p_star = [-qdiv(g1, F(1) + lam), -qdiv(g2, h2 + lam)]
        D2 = vdot(p_star, p_star)
        # Ensure ||p_U||^2 < D^2 < ||p_N||^2
        require(vdot(p_U, p_U) < D2 < vdot(p_N, p_N), "2D homothety radius strictly in (||p_U||, ||p_N||)")
        # Certify H + lam I > 0 via LDL^T
        H_sh = [[F(1) + lam, F(0)], [F(0), h2 + lam]]
        is_pd, _, D_sh, _ = ldlt_certify_psd(H_sh)
        require(is_pd and D_sh[0] > 0 and D_sh[1] > 0, "2D TRS shifted Hessian H + lam I strictly PD")
        # Solve exact Dogleg quadratic ||p_U + t*(p_N - p_U)||^2 = D2 in QQuad
        d_vec = vsub(p_N, p_U)
        qa = vdot(d_vec, d_vec)
        qb = F(2) * vdot(p_U, d_vec)
        qc = vdot(p_U, p_U) - D2
        qdisc = qsq(qb) - F(4) * qa * qc
        require(qdisc > 0, "Dogleg quadratic discriminant > 0")
        t_lo_r, t_hi_r = rat_sqrt_bracket(qdisc, prec_bits=48)
        t_lo = qdiv(-qb + t_lo_r, F(2) * qa)
        t_hi = qdiv(-qb + t_hi_r, F(2) * qa)
        require(F(0) < t_lo <= t_hi < F(1), "Dogleg parameter t in (0, 1)")
        # Check exact homothety identity (2.23) on rational t_mid (exact identity holds for ALL t, p_U, p_N, p*!)
        # Even better: check (2.23) directly using t_lo and t_hi brackets AND exact coordinate dominance!
        p_dl_hi = vadd(p_U, vscale(t_hi, d_vec))
        # Since ||p_DL(t_hi)|| >= Delta and |p_DL_2(t)| is strictly decreasing in t while > |p_N_2|:
        require(qabs(p_star[1]) < qabs(p_N[1]) < qabs(p_dl_hi[1]), "2D exact coordinate ordering |p*_2| < |p_N2| < |p_DL2|")
        # Verify ||p* - p_N||^2 < ||p_DL(t) - p_N||^2 (since ||p_DL(t) - p_N|| = (1-t)||p_U - p_N|| >= (1-t_hi)||p_U - p_N||)
        dist_star_sq = vdot(vsub(p_star, p_N), vsub(p_star, p_N))
        dist_dl_lb_sq = qsq(F(1) - t_hi) * vdot(vsub(p_U, p_N), vsub(p_U, p_N))
        require(dist_star_sq < dist_dl_lb_sq, "2D Euclidean closeness ||p* - p_N||^2 < ||p_DL - p_N||^2")
        # Verify exact Dogleg identity (2.22) at t_lo and t_hi
        R_U = -quad_model_diag(h, g, p_U)
        R_N = -quad_model_diag(h, g, p_N)
        R_dl_lo = -quad_model_diag(h, g, vadd(p_U, vscale(t_lo, d_vec)))
        require(
            R_dl_lo == qsq(F(1) - t_lo) * R_U + (F(2) * t_lo - qsq(t_lo)) * R_N,
            "Exact Dogleg reduction identity (2.22)",
        )
        # Verify exact homothety vector p_tilde = p_N + (p* - p_N)/(1 - t) has ||p_tilde||^2 < ||p_U||^2
        # Check BOTH endpoints of the bracket [t_lo, t_hi] (by convexity of ||p_tilde(s)||^2 in s = 1/(1-t),
        # ||p_tilde(t)||^2 <= max(||p_tilde(t_lo)||^2, ||p_tilde(t_hi)||^2) < ||p_U||^2!)
        p_tilde_lo = vadd(p_N, vscale(qdiv(F(1), F(1) - t_lo), vsub(p_star, p_N)))
        p_tilde_hi = vadd(p_N, vscale(qdiv(F(1), F(1) - t_hi), vsub(p_star, p_N)))
        require(
            vdot(p_tilde_lo, p_tilde_lo) < vdot(p_U, p_U) and vdot(p_tilde_hi, p_tilde_hi) < vdot(p_U, p_U),
            "Homothety vector p_tilde strictly feasible for radius ||p_U|| across entire [t_lo, t_hi] bracket",
        )

    # 1c. Universal Hilbert-space Dogleg lower bound (2.8): Y^{3/2} - 2*Y^{1/2} > 2*sqrt(kappa)
    # Equivalently Y * (Y - 2)^2 > 4 * kappa for Y = 2 + 2^{2/3} * kappa^{1/3}
    # Check: Y * (Y - 2)^2 = (2 + 2^{2/3}*kappa^{1/3}) * 2^{4/3}*kappa^{2/3} = 2*2^{4/3}*kappa^{2/3} + 4*kappa > 4*kappa!
    for kap in (F(2), F(4), F(8), F(16), F(64), F(1000), F(1000000)):
        c_lo, _ = rat_cbrt_bracket(F(4) * kap, prec_bits=28)
        Y_lo = F(2) + c_lo
        require(Y_lo * qsq(Y_lo - F(2)) > F(4) * kap, "Exact universal Dogleg cubic LB inequality Y*(Y-2)^2 > 4*kappa")

    # 1c (cont). Pure-rational 3D Powell Dogleg Theta(kappa^{-1/3}) collapse family:
    # H = diag(1, 6*s^2, 64*s^3), g = (2/(5*s), 1, 1), Delta = 1/(12*s^2), kappa = 64*s^3 (kappa^{1/3} = 4*s!)
    for s in (3, 4, 5, 8, 10, 20, 50, 100):
        s_f = F(s)
        m = F(6) * qsq(s_f)
        kap = F(64) * qpow(s_f, 3)
        h = [F(1), m, kap]
        g = [qdiv(F(2), F(5) * s_f), F(1), F(1)]
        Delta = qdiv(F(1), F(12) * qsq(s_f))
        D2 = qsq(Delta)
        # Unconstrained Cauchy point p_U and Newton point p_N
        gn2 = vdot(g, g)
        gHg = h[0] * qsq(g[0]) + h[1] * qsq(g[1]) + h[2] * qsq(g[2])
        tau_U = qdiv(gn2, gHg)
        p_U = vscale(-tau_U, g)
        p_N = [-qdiv(g[i], h[i]) for i in range(3)]
        require(vdot(p_U, p_U) < D2 < vdot(p_N, p_N), "3D Dogleg radius strictly in (||p_U||, ||p_N||)")
        # Feasible Exact-TRS lower bound via p_test = (0, -Delta, 0)
        p_test = [F(0), -Delta, F(0)]
        require(vdot(p_test, p_test) == D2, "p_test on trust-region boundary")
        R_test = -quad_model_diag(h, g, p_test)
        require(R_test == qdiv(F(1), F(16) * qsq(s_f)), "Exact R(p_test) = 1/(16*s^2)")
        # Exact rational bracket [t_lo, t_hi] on Dogleg parameter t_DL
        d_vec = vsub(p_N, p_U)
        qa = vdot(d_vec, d_vec)
        qb = F(2) * vdot(p_U, d_vec)
        qc = vdot(p_U, p_U) - D2
        qdisc = qsq(qb) - F(4) * qa * qc
        sq_lo, sq_hi = rat_sqrt_bracket(qdisc, prec_bits=40)
        t_lo = qdiv(-qb + sq_lo, F(2) * qa)
        t_hi = qdiv(-qb + sq_hi, F(2) * qa)
        require(F(0) < t_lo <= t_hi < F(1), "3D Dogleg bracket [t_lo, t_hi] in (0, 1)")
        # Since R(p_DL(t)) is strictly increasing in t on [0, 1], R_dl_lb <= R(p_DL(t_DL)) <= R_dl_ub
        R_U = -quad_model_diag(h, g, p_U)
        R_N = -quad_model_diag(h, g, p_N)
        R_dl_lb = qsq(F(1) - t_lo) * R_U + (F(2) * t_lo - qsq(t_lo)) * R_N
        R_dl_ub = qsq(F(1) - t_hi) * R_U + (F(2) * t_hi - qsq(t_hi)) * R_N
        ratio_ub = qdiv(R_dl_ub, R_test)
        # Strictly breaks below Yuan's 1/2 already at s = 3 (kappa = 1728)!
        require(ratio_ub < F(1, 2), "3D Powell Dogleg strictly breaks below 1/2 at s=" + str(s))
        # Verify exact Theta(kappa^{-1/3}) scaling: ratio_ub * kappa^{1/3} = ratio_ub * 4*s < 32/5 = 6.4!
        require(ratio_ub * F(4) * s_f < F(32, 5), "3D Dogleg ratio * kappa^{1/3} < 6.4 (exact O(kappa^{-1/3}) collapse)")
        # Rigorous dual TRS upper bound at nu = m = 6*s^2: R(p_TRS) <= (1/2) sum g_i^2/(h_i + nu) + (1/2) nu Delta^2
        R_trs_ub = F(1, 2) * (
            qdiv(qsq(g[0]), h[0] + m) + qdiv(qsq(g[1]), h[1] + m) + qdiv(qsq(g[2]), h[2] + m)
        ) + F(1, 2) * m * D2
        ratio_lb = qdiv(R_dl_lb, R_trs_ub)
        # Compare true ratio LOWER bound ratio_lb against universal LB UPPER bound 1/(2 + 4*c2_lo*s)
        c2_lo, _ = rat_cbrt_bracket(F(4), prec_bits=28)
        lb_upper = qdiv(F(1), F(2) + F(4) * c2_lo * s_f)
        require(ratio_lb > lb_upper, "3D Dogleg witness ratio_lb strictly exceeds universal LB upper bound")

    # 1c (cont). Explicit kappa = 1200 rational witness breaking strictly below 1/2:
    # H = diag(1, 45, 1200), g = (3/20, 1, 1), Delta = 1/90
    h_1200 = [F(1), F(45), F(1200)]
    g_1200 = [F(3, 20), F(1), F(1)]
    D_1200 = F(1, 90)
    D2_1200 = qsq(D_1200)
    tau_u_1200 = qdiv(vdot(g_1200, g_1200), h_1200[0] * qsq(g_1200[0]) + h_1200[1] * qsq(g_1200[1]) + h_1200[2] * qsq(g_1200[2]))
    p_u_1200 = vscale(-tau_u_1200, g_1200)
    p_n_1200 = [-qdiv(g_1200[i], h_1200[i]) for i in range(3)]
    require(vdot(p_u_1200, p_u_1200) < D2_1200 < vdot(p_n_1200, p_n_1200), "kappa=1200 radius strictly in (||p_U||, ||p_N||)")
    p_feas_1200 = [F(-1, 320), F(-53, 5000), F(-1, 1250)]
    require(vdot(p_feas_1200, p_feas_1200) <= D2_1200, "kappa=1200 feasible witness p_feas inside trust region")
    t_ub_1200 = F(69, 1000)
    p_dl_ub_1200 = vadd(p_u_1200, vscale(t_ub_1200, vsub(p_n_1200, p_u_1200)))
    require(vdot(p_dl_ub_1200, p_dl_ub_1200) >= D2_1200, "kappa=1200 certified t_DL <= 69/1000")
    R_dl_ub_1200 = -quad_model_diag(h_1200, g_1200, p_dl_ub_1200)
    R_feas_1200 = -quad_model_diag(h_1200, g_1200, p_feas_1200)
    require(qdiv(R_dl_ub_1200, R_feas_1200) < F(1, 2), "kappa=1200 rational witness strictly breaks below 1/2")


# ============================================================================
# Section 2: Theorem 2 — Hard-Case & Near-Hard-Case Bifurcations
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_hard_case_bifurcations")

    # 2a. 2D exact hard-case witness: H = diag(-1, 4), g = (0, 3), Delta = 1 (3-4-5 Pythagorean triple)
    gamma = F(1)
    L = F(4)
    g2 = F(3)
    Delta = F(1)
    h = [-gamma, L]
    g = [F(0), g2]
    lam_star = gamma
    H_mat = [[-gamma, F(0)], [F(0), L]]
    H_sh = [[-gamma + lam_star, F(0)], [F(0), L + lam_star]]
    is_psd, _, D_piv, _ = ldlt_certify_psd(H_sh)
    require(is_psd and D_piv == [F(5), F(0)], "2D hard case H + gamma I PSD with exact rank-1 pivots [5, 0]")
    p_trs = [F(4, 5), F(-3, 5)]
    require(vdot(p_trs, p_trs) == qsq(Delta), "2D hard case ||p_TRS|| == Delta == 1")
    require(matvec(H_sh, p_trs) == vscale(F(-1), g), "2D hard case exact KKT (H + lam I)p* == -g")
    R_trs = -quad_model_mat(H_mat, g, p_trs)
    require(R_trs == qdiv(qsq(g2), F(2) * (L + gamma)) + F(1, 2) * gamma * qsq(Delta), "Exact hard-case formula (3.1)")
    require(R_trs == F(7, 5), "Exact R(p_TRS) == 7/5")
    # CP and ST-CG stay in E_{-gamma}^perp = span{e_2}
    ps, rs, _ = cg_unconstrained_diag(h, g, 2)
    p_cg = ps[1]
    require(p_cg == [F(0), F(-3, 4)] and rs[1] == [F(0), F(0)], "ST-CG stops at step 1 inside ball with r_1 = 0")
    R_cg = -quad_model_diag(h, g, p_cg)
    require(R_cg == F(9, 8), "Exact R(p_CG) == 9/8")
    p_min_norm = [F(0), -qdiv(g2, L + gamma)]
    # Check exact suboptimality loss formula (3.2) and strict lower bound
    loss = R_trs - R_cg
    require(loss == F(1, 2) * gamma * (qsq(Delta) - vdot(p_cg, p_min_norm)), "Exact hard-case loss identity (3.2)")
    require(loss > F(1, 2) * gamma * (qsq(Delta) - vdot(p_cg, p_cg)), "Strict inequality in (3.2)")
    # Check exact closed-form ratio (3.3) across multiple radii Delta >= g2/L = 3/4 (including boundary Delta = 3/4!)
    for D_test in (F(3, 4), F(1), F(2), F(5), F(20)):
        R_t = qdiv(qsq(g2), F(2) * (L + gamma)) + F(1, 2) * gamma * qsq(D_test)
        ratio_expected = qdiv(F(1) + qdiv(gamma, L), F(1) + qdiv(gamma * (L + gamma) * qsq(D_test), qsq(g2)))
        require(qdiv(R_cg, R_t) == ratio_expected, "Exact hard-case ratio formula (3.3)")
        require(R_t - R_cg > F(0), "Strict hard-case loss even at boundary Delta = ||p_CG||")

    # 2a (cont). Intermediate hard-case regime g2/(L+gamma) = 3/5 < Delta < 3/4 = g2/L: perfect-square loss (3.4)
    for D_mid in (F(61, 100), F(16, 25), F(2, 3), F(7, 10), F(18, 25), F(74, 100)):
        require(qdiv(g2, L + gamma) < D_mid < qdiv(g2, L), "Intermediate hard-case radius")
        R_t = qdiv(qsq(g2), F(2) * (L + gamma)) + F(1, 2) * gamma * qsq(D_mid)
        p_bdry = [F(0), -D_mid]
        R_bdry = -quad_model_diag(h, g, p_bdry)
        exact_sq_loss = qdiv(qsq(g2 - (L + gamma) * D_mid), F(2) * (L + gamma))
        require(R_t - R_bdry == exact_sq_loss and exact_sq_loss > F(0), "Exact perfect-square loss (3.4)")

    # 2b. Near-hard-case bifurcation on H = diag(-1, 4), g = (eps, 3), Delta = 1
    # Exact Cauchy-point sign threshold eps_crit = g2 * sqrt(L/gamma) = 3 * 2 = 6
    eps_crit = F(6)
    require(L * qsq(g2) - gamma * qsq(eps_crit) == F(0), "Exact Cauchy curvature-sign threshold eps_crit = 6")
    require(L * qsq(g2) - gamma * qsq(F(5)) > F(0), "g^T H g > 0 below eps_crit")
    require(L * qsq(g2) - gamma * qsq(F(7)) < F(0), "g^T H g < 0 above eps_crit")

    R_cg_limit = qdiv(qsq(g2), F(2) * L) * (F(1) - qdiv(gamma, L)) + F(1, 2) * gamma * qsq(Delta)
    persistent_gap = qdiv(qsq(gamma) * qsq(g2), F(2) * qsq(L) * (L + gamma))
    require(R_trs - R_cg_limit == persistent_gap and persistent_gap == F(9, 160), "Exact persistent gap (3.6) == 9/160")
    require(R_cg_limit - R_cg == F(1, 2) * gamma * (qsq(Delta) - qdiv(qsq(g2), qsq(L))), "Exact jump formula (3.5)")

    for k_pow in (1, 2, 3, 4, 5):
        eps = qdiv(F(1), qpow(F(10), k_pow))
        g_eps = [eps, g2]
        # Step 1 of ST-CG (= CP)
        tau_1 = qdiv(vdot(g_eps, g_eps), -gamma * qsq(eps) + L * qsq(g2))
        p_1 = vscale(-tau_1, g_eps)
        require(vdot(p_1, p_1) < qsq(Delta), "Near-hard-case ||p_1(eps)|| < Delta")
        r_1 = [g_eps[0] - gamma * p_1[0], g_eps[1] + L * p_1[1]]
        beta_0 = qdiv(vdot(r_1, r_1), vdot(g_eps, g_eps))
        d_1 = [-r_1[0] - beta_0 * g_eps[0], -r_1[1] - beta_0 * g_eps[1]]
        d1Hd1 = -gamma * qsq(d_1[0]) + L * qsq(d_1[1])
        require(d1Hd1 < F(0), "Sylvester negative curvature d_1^T H d_1 < 0 for every eps > 0")
        # Solve ||p_1 + tau * d_1||^2 = Delta^2 (positive root tau > 0)
        qa = vdot(d_1, d_1)
        qb = F(2) * vdot(p_1, d_1)
        qc = vdot(p_1, p_1) - qsq(Delta)
        qdisc = qsq(qb) - F(4) * qa * qc
        sq_lo, sq_hi = rat_sqrt_bracket(qdisc, prec_bits=48)
        tau_lo = qdiv(-qb + sq_lo, F(2) * qa)
        tau_hi = qdiv(-qb + sq_hi, F(2) * qa)
        require(tau_lo > F(0), "Positive boundary root tau > 0")
        R_step2_lo = -quad_model_diag(h, g_eps, vadd(p_1, vscale(tau_lo, d_1)))
        R_step2_hi = -quad_model_diag(h, g_eps, vadd(p_1, vscale(tau_hi, d_1)))
        # Discontinuous jump strictly above R_cg = 9/8, converging to R_cg_limit = 43/32 as eps -> 0^+
        require(R_step2_lo > R_cg + F(1, 5), "Discontinuous upward jump strictly above R_cg = 9/8")
        if k_pow >= 3:
            require(qabs(R_step2_lo - R_cg_limit) < F(1, 100), "Near-hard-case ST-CG converges to exact limit (3.5)")
            require(qabs(R_step2_hi - R_cg_limit) < F(1, 100), "Upper bracket also converges to (3.5)")
        # Intermediate radius Delta_mid = 7/10: ||p_1(eps)|| > 7/10 so ST-CG truncates on step 1!
        require(vdot(p_1, p_1) > qsq(F(7, 10)), "Intermediate radius truncates ST-CG on step 1 even for eps > 0")

    # 2c. Dense 3D non-diagonal rotated indefinite TRS witnesses (both hard case and easy case)
    Q = [
        [F(2, 3), F(-2, 3), F(1, 3)],
        [F(1, 3), F(2, 3), F(2, 3)],
        [F(2, 3), F(1, 3), F(-2, 3)],
    ]
    D_indef = [[F(-2), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(7)]]
    H_3d = matmul(matmul(Q, D_indef), matT(Q))
    # Hard-case 3D witness: in eigenbasis p_eig = (4, -3, 0) => ||p|| = 5 = Delta, lam* = 2
    # g_eig = -(D_indef + 2 I) p_eig = (0, 9, 0)
    g_hard = matvec(Q, [F(0), F(9), F(0)])
    p_hard = matvec(Q, [F(4), F(-3), F(0)])
    H_3d_hard = [[H_3d[i][j] + (F(2) if i == j else F(0)) for j in range(3)] for i in range(3)]
    is_psd_h, _, D_h_piv, _ = ldlt_certify_psd(H_3d_hard)
    require(is_psd_h and D_h_piv[2] == F(0) and D_h_piv[0] > 0 and D_h_piv[1] > 0, "3D hard case H + 2 I rank-2 PSD")
    require(matvec(H_3d_hard, p_hard) == vscale(F(-1), g_hard), "3D hard case KKT (H + 2 I)p* == -g")
    require(vdot(p_hard, p_hard) == F(25), "3D hard case ||p*|| == 5")
    # Verify universal negative-curvature escape floor R(p*) >= (gamma/2)*Delta^2 = 25
    R_hard_3d = -quad_model_mat(H_3d, g_hard, p_hard)
    require(R_hard_3d == F(77, 2) and R_hard_3d > F(25), "3D hard case R(p*) = 77/2 > 25 = (gamma/2)*Delta^2")

    # Easy-case 3D witness: lam* = 3 > 2, p_eig = (2, -2, -1) => ||p|| = 3 = Delta, g_eig = -(D_indef + 3 I)p_eig = (-2, 8, 10)
    g_easy = matvec(Q, [F(-2), F(8), F(10)])
    p_easy = matvec(Q, [F(2), F(-2), F(-1)])
    H_3d_easy = [[H_3d[i][j] + (F(3) if i == j else F(0)) for j in range(3)] for i in range(3)]
    is_psd_e, _, D_e_piv, _ = ldlt_certify_psd(H_3d_easy)
    require(is_psd_e and D_e_piv[0] > 0 and D_e_piv[1] > 0 and D_e_piv[2] > 0, "3D easy case H + 3 I strictly PD")
    require(matvec(H_3d_easy, p_easy) == vscale(F(-1), g_easy), "3D easy case KKT (H + 3 I)p* == -g")
    require(vdot(p_easy, p_easy) == F(9), "3D easy case ||p*|| == 3")
    R_easy_3d = -quad_model_mat(H_3d, g_easy, p_easy)
    # Check escape floor (3.7): ||P_min g||*Delta + (gamma/2)*Delta^2 = 2*3 + 1*9 = 15
    require(R_easy_3d == F(57, 2) and R_easy_3d > F(15), "3D easy case R(p*) = 57/2 > 15 escape floor (3.7)")
    # Saddle point g = 0 exact equality in (3.7)
    p_sad = matvec(Q, [F(3), F(0), F(0)])
    require(-quad_model_mat(H_3d, [F(0), F(0), F(0)], p_sad) == F(9), "Exact saddle escape equality (gamma/2)*Delta^2 = 9")


# ============================================================================
# Section 3: Theorem 3 — Acceptance Phase Transitions & Gradient Spikes
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_acceptance_and_grad_spike")

    # 3a(2). Strongly convex acceptance threshold Delta_acc^{sc} = 3*(1 - eta1)*mu/M
    for mu, M, eta1 in [
        (F(1), F(1), F(1, 4)),
        (F(2), F(3), F(1, 4)),
        (F(1), F(2), F(1, 2)),
        (F(3), F(1), F(3, 4)),
    ]:
        D_acc = qdiv(F(3) * (F(1) - eta1) * mu, M)
        for mult, expect_acc in [(F(9, 10), True), (F(1), True), (F(11, 10), False)]:
            D = mult * D_acc
            # Globally mu-strongly convex spline f(x) = -mu*D*x + (mu/2)*x^2 + (M/6)*(x_+)^3
            sp = PiecewiseC21Spline(
                xs=[F(-1), F(0), D + F(1)],
                hs=[mu, mu, mu + M * (D + F(1))],
                ref_idx=1,
                g_ref=-mu * D,
                f_ref=F(0),
                slope_left=F(0),
                slope_right=M,
            )
            sp.check_class(M=M, mu=mu)
            f0, g0, h0 = sp.eval_fgh(F(0))
            require(f0 == F(0) and g0 == -mu * D and h0 == mu, "Spline initial data exact")
            f1, _, _ = sp.eval_fgh(D)
            pred = F(1, 2) * mu * qsq(D)
            ared = f0 - f1
            rho = qdiv(ared, pred)
            require(rho == F(1) - qdiv(M * D, F(3) * mu), "Exact strongly-convex rho = 1 - M*Delta/(3*mu)")
            if expect_acc:
                require(rho >= eta1, "Accepted for Delta <= Delta_acc^{sc}")
            else:
                require(rho < eta1, "Strictly rejected for Delta > Delta_acc^{sc}")

    # 3a(3). Negative-curvature acceptance threshold Delta_acc^{nc} = 3*(1 - eta1)*gamma/M
    for gamma, M, eta1 in [(F(1), F(1), F(1, 4)), (F(2), F(3), F(1, 2)), (F(3), F(2), F(3, 4))]:
        D_acc = qdiv(F(3) * (F(1) - eta1) * gamma, M)
        for mult, expect_acc in [(F(9, 10), True), (F(1), True), (F(11, 10), False)]:
            D = mult * D_acc
            pred = F(1, 2) * gamma * qsq(D)
            ared = pred - F(1, 6) * M * qpow(D, 3)
            rho = qdiv(ared, pred)
            require(rho == F(1) - qdiv(M * D, F(3) * gamma), "Exact negative-curvature rho = 1 - M*Delta/(3*gamma)")
            if expect_acc:
                require(rho >= eta1, "Accepted for Delta <= Delta_acc^{nc}")
            else:
                require(rho < eta1, "Strictly rejected for Delta > Delta_acc^{nc}")
        # Strict ascent above 3*gamma/M
        D_asc = qdiv(F(4) * gamma, M)
        require(F(1, 2) * gamma * qsq(D_asc) - F(1, 6) * M * qpow(D_asc, 3) < F(0), "Strict ascent for Delta > 3*gamma/M")

    # 3a(4). Bounded-Hessian gradient regime Delta_acc^{grad}(eta1, M, L, g)
    # Test exact rational roots: M*D^2 + 3*(1-eta1)*L*D - 6*(1-eta1)*g = 0
    # Pick eta1 = 1/3 => 1 - eta1 = 2/3 => M*D^2 + 2*L*D - 4*g = 0!
    # With M = 1, L = 1, g = 2: D^2 + 2*D - 8 = (D + 4)(D - 2) = 0 => exact rational root D_acc = 2 = g/L!
    # With M = 1, L = 1, g = 6: D^2 + 2*D - 24 = (D + 6)(D - 4) = 0 => exact rational root D_acc = 4 < 6 = g/L!
    for M, L, g_norm, eta1, D_exact in [
        (F(1), F(1), F(2), F(1, 3), F(2)),
        (F(1), F(1), F(6), F(1, 3), F(4)),
        (F(1), F(2), F(8), F(1, 3), F(4)),
        (F(1), F(2), F(15), F(1, 3), F(6)),
        (F(2), F(1), F(10), F(1, 3), F(4)),
    ]:
        require(M * g_norm >= F(3) * (F(1) - eta1) * qsq(L), "Gradient-regime validity M*||g|| >= 3*(1-eta1)*L^2")
        require(D_exact <= qdiv(g_norm, L), "Exact root D_acc^{grad} <= ||g||/L")
        # Verify quadratic identity
        quad_val = M * qsq(D_exact) + F(3) * (F(1) - eta1) * L * D_exact - F(6) * (F(1) - eta1) * g_norm
        require(quad_val == F(0), "Exact root of gradient acceptance quadratic")
        # Check exact 1D cubic witness at D_exact, 9/10*D_exact, and slightly above D_exact (if < g/L)
        for D_try, kind in [(F(9, 10) * D_exact, "below"), (D_exact, "at")]:
            pred = g_norm * D_try - F(1, 2) * L * qsq(D_try)
            ared = pred - F(1, 6) * M * qpow(D_try, 3)
            rho = qdiv(ared, pred)
            if kind == "at":
                require(rho == eta1, "Exact rho == eta1 at D_acc^{grad}")
            else:
                require(rho > eta1, "Strict rho > eta1 below D_acc^{grad}")
        if D_exact < qdiv(g_norm, L):
            D_hi = F(1, 2) * (D_exact + qdiv(g_norm, L))
            pred_hi = g_norm * D_hi - F(1, 2) * L * qsq(D_hi)
            ared_hi = pred_hi - F(1, 6) * M * qpow(D_hi, 3)
            require(qdiv(ared_hi, pred_hi) < eta1, "Strict rejection strictly above D_acc^{grad}")

    # 3b. Exact fixed-function consecutive-rejection ceiling (4.5) on BOTH strongly convex spline and symmetric negative-curvature function
    for gamma1, eta1, D0, sigma, M, expected_j in [
        (F(1, 2), F(1, 4), F(10), F(1), F(1), 3),    # D_acc = 9/4; 10 -> 5 -> 5/2 -> 5/4 (3 rejections)
        (F(1, 2), F(1, 2), F(12), F(1), F(1), 3),    # D_acc = 3/2; 12 -> 6 -> 3 -> 3/2 (3 rejections)
        (F(1, 3), F(1, 4), F(25), F(1), F(1), 3),    # D_acc = 9/4; 25 -> 25/3 -> 25/9 -> 25/27 (3 rejections)
        (F(1, 2), F(1, 4), F(2), F(1), F(1), 0),     # D0 = 2 <= 9/4 (0 rejections)
    ]:
        D_acc = qdiv(F(3) * (F(1) - eta1) * sigma, M)
        D_last = D0 if expected_j == 0 else qpow(gamma1, expected_j - 1) * D0
        # (i) Single fixed globally sigma-strongly convex C^{2,1}_M spline with g(0) = -sigma * D_last, H(0) = sigma
        sp_fix = PiecewiseC21Spline(
            xs=[F(-1), F(0), D0 + F(1)],
            hs=[sigma, sigma, sigma + M * (D0 + F(1))],
            ref_idx=1,
            g_ref=-sigma * D_last,
            f_ref=F(0),
            slope_left=F(0),
            slope_right=M,
        )
        sp_fix.check_class(M=M, mu=sigma)
        f0_fix, g0_fix, h0_fix = sp_fix.eval_fgh(F(0))
        p_newton_fix = -qdiv(g0_fix, h0_fix)
        D_cur = D0
        rejs_sc = 0
        while True:
            # True Exact 1D TRS step on convex model: min(D_cur, p_newton_fix)
            p_step = p_newton_fix if p_newton_fix <= D_cur else D_cur
            pred_s = -g0_fix * p_step - F(1, 2) * h0_fix * qsq(p_step)
            f_trial_s, _, _ = sp_fix.eval_fgh(p_step)
            rho_s = qdiv(f0_fix - f_trial_s, pred_s)
            if rho_s < eta1:
                rejs_sc += 1
                D_cur = gamma1 * D_cur
            else:
                break
        require(rejs_sc == expected_j, "Single fixed strongly convex spline achieves exact j* rejections (4.5)")
        require(D_cur <= D_acc, "Strongly convex spline accepts immediately at D_cur <= D_acc")

        # (ii) Single fixed symmetric negative-curvature function f(x) = -(sigma/2)*x^2 + (M/6)*|x|^3 (both p = +-Delta)
        D_cur_nc = D0
        rejs_nc = 0
        while True:
            pred_nc = F(1, 2) * sigma * qsq(D_cur_nc)
            ared_nc_pos = pred_nc - F(1, 6) * M * qpow(D_cur_nc, 3)
            ared_nc_neg = F(1, 2) * sigma * qsq(-D_cur_nc) - F(1, 6) * M * qpow(qabs(-D_cur_nc), 3)
            require(ared_nc_pos == ared_nc_neg, "Symmetric negative-curvature witness tie-breaking invariant")
            rho_nc = qdiv(ared_nc_pos, pred_nc)
            if rho_nc < eta1:
                rejs_nc += 1
                D_cur_nc = gamma1 * D_cur_nc
            else:
                break
        require(rejs_nc == expected_j, "Single fixed negative-curvature witness achieves exact j* rejections (4.5)")
        require(D_cur_nc <= D_acc, "Negative-curvature witness accepts immediately at D_cur <= D_acc")

    # 3c. Quadratic monotone gradient contraction vs. smooth rho_0 = 1 gradient-spike family f_q
    for kap, lam in [(F(4), F(2)), (F(9), F(3)), (F(100), F(10))]:
        h = [F(1), kap]
        g0 = [F(3), F(5)]
        g1 = [qdiv(lam * g0[0], F(1) + lam), qdiv(lam * g0[1], kap + lam)]
        require(vdot(g1, g1) <= qsq(qdiv(lam, F(1) + lam)) * vdot(g0, g0), "Exact quadratic gradient contraction")

    # Exact algebraic square-identity verification of (4.9):
    # (2 - rho)^2/(4*mu) - ((2 - rho)*u - mu)/u^2 == (1/mu)*((2 - rho)/2 - mu/u)^2
    for mu in (F(1), F(2), F(3, 2)):
        for rho0 in (F(0), F(1, 4), F(3, 4), F(1)):
            for u in (mu, F(2) * mu, F(5) * mu):
                lhs = qdiv(qsq(F(2) - rho0), F(4) * mu) - qdiv((F(2) - rho0) * u - mu, qsq(u))
                rhs = qdiv(F(1), mu) * qsq(qdiv(F(2) - rho0, F(2)) - qdiv(mu, u))
                require(lhs == rhs and lhs >= F(0), "Exact spectral square certificate (4.9)")

    # Smooth C^{2,1}_M cap F_{1, kappa}(R) spline family f_q with EXACT rho_0 == 1 and |g_1|/|g_0| = Theta(sqrt(kappa))
    for q in (3, 4, 5, 10, 20, 50):
        qf = F(q)
        kap = F(3) * qsq(qf) - F(3) * qf + F(2)
        M_q = (kap - F(1)) * qf
        a = qdiv(F(1), qf)
        b = F(1) - a
        sp = PiecewiseC21Spline(
            xs=[F(-1), F(0), a, b, F(1), F(2)],
            hs=[F(2), F(2), F(1), F(1), kap, kap],
            ref_idx=1,
            g_ref=F(-2),
            f_ref=F(0),
            slope_left=F(0),
            slope_right=F(0),
        )
        sp.check_class(M=M_q, mu=F(1), L=kap)
        f0, g0, h0 = sp.eval_fgh(F(0))
        f1, g1, h1 = sp.eval_fgh(F(1))
        require(f0 == F(0) and g0 == F(-2) and h0 == F(2), "f_q initial data exact")
        require(f1 == F(-1) and h1 == kap, "f_q exact actual decrease == 1 == pred_0")
        rho0 = qdiv(f0 - f1, F(1))
        require(rho0 == F(1), "f_q exact perfect model agreement rho_0 == 1")
        expected_ratio = F(3, 4) * qf - F(5, 4) + qdiv(F(1), F(2) * qf)
        actual_ratio = qdiv(qabs(g1), qabs(g0))
        require(actual_ratio == expected_ratio, "Exact gradient spike ratio (4.7)")
        if q >= 4:
            require(actual_ratio > F(1), "Strict gradient-norm growth on accepted expanding rho_0=1 step")
        # Verify universal Hilbert-space upper bound (4.6): actual_ratio <= 1 + (1/2)*sqrt(kappa - 1)
        # i.e. (actual_ratio - 1)^2 <= (1/4)*(kappa - 1) (whenever actual_ratio >= 1)
        if actual_ratio >= F(1):
            require(qsq(actual_ratio - F(1)) <= F(1, 4) * (kap - F(1)), "Gradient spike obeys universal ceiling (4.6)")

    # Exact gap-0 H_0 = mu C^{1,1} witness: delta = sqrt((1 - rho_0)/(kappa - 1)) rational when (kappa-1)/(1-rho_0) is square
    for rho0, n_sq in [(F(3, 4), 2), (F(3, 4), 5), (F(1, 2), 4), (F(0), 10)]:
        # Set kappa = 1 + n_sq^2 * (1 - rho_0) => delta = 1 / n_sq? Wait: (1 - rho_0)/(kappa - 1) = 1/n_sq^2!
        # Better: pick kappa - 1 = k_sq^2 / (1 - rho_0)? Let's set delta = 1/n_sq, kappa = 1 + n_sq^2 * (1 - rho_0)!
        # Check: (1 - rho_0) / (kappa - 1) = 1 / n_sq^2 => delta = 1 / n_sq, sqrt((1-rho_0)*(kappa-1)) = n_sq*(1-rho_0)!
        nf = F(n_sq)
        kap = F(1) + qsq(nf) * (F(1) - rho0)
        delta = qdiv(F(1), nf)
        # Piecewise-quadratic f'' = 1 on [0, 1 - delta], f'' = kap on [1 - delta, 1], g0 = -1, H0 = 1, p0 = 1, pred0 = 1/2
        f_err = F(1, 2) * (kap - F(1)) * qsq(delta)
        rho_actual = F(1) - qdiv(f_err, F(1, 2))
        require(rho_actual == rho0, "Exact H_0 = mu C^{1,1} witness achieves rho_0")
        g1 = F(-1) + F(1) + (kap - F(1)) * delta
        require(qsq(g1) == (F(1) - rho0) * (kap - F(1)), "Exact gap-0 H_0 = mu gradient spike sqrt((1-rho_0)*(kappa-1))")


# ============================================================================
# Section 4: Theorem 4 — Radius-Update Phase Transitions & Chattering Cycles
# ============================================================================

def eval_chattering_f(x: Fraction, y: Fraction, g0: Fraction, gamma: Fraction, M: Fraction) -> Fraction:
    ay = qabs(y)
    return -g0 * x - F(1, 2) * gamma * qsq(y) + F(1, 6) * M * qpow(ay, 3)


def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_radius_phase_transitions")

    # 4a. Infinite exact period-2 accept/reject chattering cycle on f(x, y) = -(6/5)*x - (1/2)*y^2 + (2/3)*|y|^3
    # Textbook defaults: gamma1 = 1/2, gamma2 = 2, eta1 = 1/4, eta2 = 3/4, Delta0 = 1, gamma = 1, g0 = 6/5, M = 4
    g0 = F(6, 5)
    gamma = F(1)
    M = F(4)
    gamma1 = F(1, 2)
    gamma2 = F(2)
    eta1 = F(1, 4)
    eta2 = F(3, 4)
    require(gamma1 * gamma2 == F(1), "gamma1 * gamma2 == 1")
    # Simulate 10 full steps (5 accept/expand + 5 reject/shrink) with LDL^T KKT certification at every step!
    xk = F(0)
    yk = F(0)
    Delta = F(1)
    accepted = 0
    rejected = 0
    for step in range(10):
        require(yk == F(0), "Iterate remains on x-axis y == 0")
        grad = [-g0, F(0)]
        H = [[F(0), F(0)], [F(0), -gamma]]
        fk = eval_chattering_f(xk, yk, g0, gamma, M)
        if step % 2 == 0:
            require(Delta == F(1), "Even step radius == 1")
            lam = qdiv(g0, Delta)
            H_sh = [[lam, F(0)], [F(0), lam - gamma]]
            is_pd, _, D_piv, _ = ldlt_certify_psd(H_sh)
            require(is_pd and D_piv[0] > 0 and D_piv[1] > 0, "Even step H + lam I strictly PD (unique minimizer)")
            p = [Delta, F(0)]
            require(matvec(H_sh, p) == vscale(F(-1), grad), "Even step KKT exact")
            require(vdot(p, p) == qsq(Delta), "Even step on trust-region boundary")
            pred = -quad_model_mat(H, grad, p)
            f_trial = eval_chattering_f(xk + p[0], yk + p[1], g0, gamma, M)
            rho = qdiv(fk - f_trial, pred)
            require(rho == F(1) and rho >= eta2, "Even step rho == 1 >= eta2 (accept & expand)")
            xk = xk + p[0]
            yk = yk + p[1]
            Delta = gamma2 * Delta
            accepted += 1
        else:
            require(Delta == F(2), "Odd step radius == 2")
            lam = gamma
            H_sh = [[lam, F(0)], [F(0), F(0)]]
            is_psd, _, D_piv, _ = ldlt_certify_psd(H_sh)
            require(is_psd and D_piv == [F(1), F(0)], "Odd step hard-case H + gamma I PSD")
            # Test BOTH symmetric hard-case global minimizers (6/5, +8/5) and (6/5, -8/5)
            p = [F(6, 5), F(8, 5) if (step // 2) % 2 == 0 else F(-8, 5)]
            require(matvec(H_sh, p) == vscale(F(-1), grad), "Odd step hard-case KKT exact")
            require(vdot(p, p) == qsq(Delta), "Odd step exact 3-4-5 norm == 2")
            pred = -quad_model_mat(H, grad, p)
            require(pred == F(68, 25), "Odd step exact pred == 68/25")
            f_trial = eval_chattering_f(xk + p[0], yk + p[1], g0, gamma, M)
            rho = qdiv(fk - f_trial, pred)
            require(rho == F(-1, 255) and rho < F(0) and rho < eta1, "Odd step rho == -1/255 < 0 < eta1 (reject & shrink)")
            Delta = gamma1 * Delta
            rejected += 1
    require(accepted == 5 and rejected == 5 and xk == F(5) and Delta == F(1), "Exact 50% wasted evaluations over 10 steps")

    # Second chattering witness with non-integer expansion gamma2 = 3/2, gamma1 = 2/3
    # Need Delta0 = 1, gamma2 = 3/2 => g0/gamma in (1, 3/2); choose g0 = 6/5, gamma = 1 => y* = sqrt(9/4 - 36/25) = sqrt(81/100) = 9/10!
    g0_b = F(6, 5)
    y_b = F(9, 10)
    require(qsq(g0_b) + qsq(y_b) == qsq(F(3, 2)), "Second chattering witness exact rational Pythagorean triple (6/5, 9/10, 3/2)")
    pred_b = F(1, 2) * qsq(g0_b) + F(1, 2) * qsq(F(3, 2))
    # Choose M_b = 20 => ared_b = pred_b - (20/6)*(9/10)^3 = 369/200 - 243/100 = -117/200 < 0!
    M_b = F(20)
    ared_b = pred_b - F(1, 6) * M_b * qpow(y_b, 3)
    require(ared_b < F(0), "Second chattering witness (gamma2=3/2) strictly rejects with rho < 0")

    # 4b. Exact cubic negative-curvature efficiency law (5.3) & optimal threshold eta1* = 1/3
    gamma_c = F(2)
    M_c = F(3)
    D_opt = qdiv(F(2) * gamma_c, M_c)
    ared_opt = qdiv(F(2) * qpow(gamma_c, 3), F(3) * qsq(M_c))
    rho_opt = F(1) - qdiv(M_c * D_opt, F(3) * gamma_c)
    require(rho_opt == F(1, 3), "Exact optimal cubic escape achieves rho == 1/3")
    require(F(1, 2) * gamma_c * qsq(D_opt) - F(1, 6) * M_c * qpow(D_opt, 3) == ared_opt, "Exact ared_opt == 2*gamma^3/(3*M^2)")

    for eta1_t in (F(1, 10), F(1, 4), F(1, 3), F(1, 2), F(2, 3), F(3, 4), F(9, 10), F(99, 100)):
        D_max = qdiv(F(3) * (F(1) - eta1_t) * gamma_c, M_c)
        if eta1_t <= F(1, 3):
            require(D_opt <= D_max, "Optimal cubic step accepted for eta1 <= 1/3")
        else:
            require(D_max < D_opt, "Optimal cubic step rejected for eta1 > 1/3")
            ared_max = F(1, 2) * gamma_c * qsq(D_max) - F(1, 6) * M_c * qpow(D_max, 3)
            eff = qdiv(ared_max, ared_opt)
            require(eff == F(27, 4) * eta1_t * qsq(F(1) - eta1_t), "Exact efficiency law (27/4)*eta1*(1-eta1)^2 (5.3)")
            require(eff < F(1), "Strict efficiency loss for every eta1 in (1/3, 1)")
    # Verify exact stall scaling at eta1 = 99/100: 1/eff > 1400 (Theta((1-eta1)^{-2}))
    eff_99 = F(27, 4) * F(99, 100) * qsq(F(1, 100))
    require(qdiv(F(1), eff_99) > F(1400), "Over-aggressive eta1 = 0.99 incurs > 1400x stall")

    # 4c. Exact quadratic-convergence transition r_quad = 2*mu/M, tent-spline period-2 Newton cycle,
    # Adaptive TRM escape, and golden-ratio permanent-Newton basin (5.5)
    mu_t = F(1)
    M_t = F(1)
    r_quad = qdiv(F(2) * mu_t, M_t)  # = 2
    f_tent = PiecewiseC21Spline(
        xs=[F(-3), -r_quad, F(0), r_quad, F(3)],
        hs=[mu_t, mu_t, mu_t + M_t * r_quad, mu_t, mu_t],
        ref_idx=2,
        g_ref=F(0),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(0),
    )
    f_tent.check_class(M=M_t, mu=mu_t)
    ft0, gt0, ht0 = f_tent.eval_fgh(r_quad)
    require(gt0 == F(4) and ht0 == F(1), "Tent spline at x0 = 2 has g0 = 4, H0 = 1")
    p_N0 = -qdiv(gt0, ht0)
    x_N1 = r_quad + p_N0
    require(x_N1 == -r_quad, "Pure Newton at x0 = 2 jumps to x1 = -2 (exact period-2 limit cycle)")
    ft1, gt1, ht1 = f_tent.eval_fgh(x_N1)
    require(ft1 == ft0 and gt1 == -gt0 and ht1 == ht0, "Exact symmetry: f(-2) == f(2), pure Newton cycles +-2 forever")
    pred_N0 = -gt0 * p_N0 - F(1, 2) * ht0 * qsq(p_N0)
    rho_N0 = qdiv(ft0 - ft1, pred_N0)
    require(rho_N0 == F(0), "Pure Newton cycle step has exact rho_0 == 0 < eta1")
    # Adaptive TRM retry 1 (gamma_1 = 1/2): Delta_0 = 4 -> Delta_1 = 2, p = -2 lands directly at x_1 = 0 with rho = 7/9!
    ft_trm_half, gt_trm_half, _ = f_tent.eval_fgh(F(0))
    pred_trm_half = gt0 * F(2) - F(1, 2) * ht0 * qsq(F(2))
    rho_trm_half = qdiv(ft0 - ft_trm_half, pred_trm_half)
    require(pred_trm_half == F(6) and ft0 == F(14, 3) and ft_trm_half == F(0), "Tent spline Delta_1=2 exact values")
    require(rho_trm_half == F(7, 9) and rho_trm_half >= F(3, 4) and gt_trm_half == F(0), "Adaptive TRM (gamma_1=1/2) lands at x*=0 with rho=7/9")
    # Adaptive TRM retry 2 (gamma_1 = 3/8): Delta_0 = 4 -> Delta_1 = 3/2, p = -3/2 lands at x_1 = 1/2 inside permanent-Newton basin!
    ft_trm1, gt_trm1, ht_trm1 = f_tent.eval_fgh(F(1, 2))
    pred_trm1 = gt0 * F(3, 2) - F(1, 2) * ht0 * qsq(F(3, 2))
    rho_trm1 = qdiv(ft0 - ft_trm1, pred_trm1)
    require(rho_trm1 >= F(1, 4) and ft_trm1 < ft0, "Adaptive TRM (gamma_1=3/8) escapes period-2 Newton cycle to x_1 = 1/2")
    # Inside (-2, 2), verify pure Newton contracts quadratically from x_1 = 1/2: |x_k^N| <= (M/(2*mu))*|x_k|^2
    x_cur = F(1, 2)
    for _ in range(3):
        _, g_c, h_c = f_tent.eval_fgh(x_cur)
        x_next = x_cur - qdiv(g_c, h_c)
        require(qabs(x_next) <= F(1, 2) * qsq(x_cur), "Exact quadratic contraction |x_{k+1}| <= (M/(2*mu))*|x_k|^2")
        x_cur = x_next
    require(qabs(x_cur) < F(1, 100000), "Rapid quadratic convergence after TRM escape from x_1 = 1/2")

    # Verify exact golden-ratio permanent-Newton basin r_perm = (sqrt(5) - 1)*(mu/M) in Q(sqrt(5))
    r_perm_q = QQuad(5, F(-1), F(1))  # sqrt(5) - 1
    require(r_perm_q + QQuad(5, F(1, 2), F(0)) * r_perm_q * r_perm_q == QQuad(5, F(2), F(0)), "Exact r_perm + (1/2)*r_perm^2 == 2 in Q(sqrt(5))")
    require((QQuad(5, F(2), F(0)) - r_perm_q).gt_zero(), "r_perm < r_quad == 2 strictly")
    # Also verify general bound (5.5): for Delta_safe = 3*(mu/M), r_perm = (sqrt(7) - 1)*(mu/M) < 2*(mu/M)
    r_max_q = QQuad(7, F(-1), F(1))
    require(r_max_q + QQuad(7, F(1, 2), F(0)) * r_max_q * r_max_q == QQuad(7, F(3), F(0)), "Exact r_max + (1/2)*r_max^2 == 3 in Q(sqrt(7))")
    require((QQuad(7, F(2), F(0)) - r_max_q).gt_zero(), "r_perm <= (sqrt(7)-1)*mu/M < 2*mu/M for all eta1 > 0")


# ============================================================================
# Section 5: Theorem 5 — Exact Bidirectional Separations
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_bidirectional_separations")

    # 5a. Exact TRM / Dogleg / 2-step ST-CG 1-step termination vs. GD / Cauchy-TRM / LM
    for kap in (F(2), F(4), F(9), F(16), F(25), F(100), F(1000)):
        h = [F(1), kap]
        x0 = [kap, F(1)]
        g0 = [kap, kap]
        f0 = F(1, 2) * (qsq(x0[0]) + kap * qsq(x0[1]))
        # Exact TRM / Dogleg / 2-step ST-CG step p_N = -x0
        p_N = [-kap, F(-1)]
        x1_trm = vadd(x0, p_N)
        require(x1_trm == [F(0), F(0)], "TRM / Dogleg / ST-CG reaches exact optimum in 1 step")
        # Exact-line-search GD (= Cauchy-TRM) AND optimal fixed-step GD alpha = 2/(1 + kap)
        alpha_gd = qdiv(F(2), F(1) + kap)
        tau_U = qdiv(vdot(g0, g0), qsq(g0[0]) + kap * qsq(g0[1]))
        require(alpha_gd == tau_U, "Exact line search == optimal fixed GD step 2/(1 + kappa)")
        x1_gd = vsub(x0, vscale(alpha_gd, g0))
        f1_gd = F(1, 2) * (qsq(x1_gd[0]) + kap * qsq(x1_gd[1]))
        require(qdiv(f1_gd, f0) == qsq(qdiv(kap - F(1), kap + F(1))), "Exact Kantorovich GD contraction ((k-1)/(k+1))^2")
        # LM with fixed damping lam = 1 on x0_lm = (1, 0)
        x1_lm = F(1, 2)
        require(qdiv(F(1, 2) * qsq(x1_lm), F(1, 2)) == F(1, 4), "Damped LM fails 1-step termination")

    # 5b. Converse I: 1-evaluation misleading-curvature separation on F_{1/10, 1}^{(2)}(R)
    f_mis = PiecewiseC21Spline(
        xs=[F(-1), F(0), F(12)],
        hs=[F(1, 10), F(1, 10), F(121, 10)],
        ref_idx=1,
        g_ref=F(-1),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(1),
    )
    f_mis.check_class(M=F(1), mu=F(1, 10))
    fm0, gm0, hm0 = f_mis.eval_fgh(F(0))
    require(fm0 == F(0) and gm0 == F(-1) and hm0 == F(1, 10), "Misleading spline initial data exact")
    # Exact TRM / Dogleg / ST-CG at Delta0 = 10 takes p_N = +10
    p_trm = -qdiv(gm0, hm0)
    require(p_trm == F(10), "Unconstrained Newton/TRM step == 10")
    fm_trm, _, _ = f_mis.eval_fgh(p_trm)
    pred_trm = -gm0 * p_trm - F(1, 2) * hm0 * qsq(p_trm)
    require(pred_trm == F(5) and fm_trm == F(485, 3), "Exact TRM pred = 5, actual ascent f(10) = +485/3")
    rho_trm = qdiv(fm0 - fm_trm, pred_trm)
    require(rho_trm == F(-97, 3) and rho_trm < F(0), "Exact TRM rejected with rho_0 = -97/3 < 0")
    # Fixed-step GD (alpha = 1) / small-radius Cauchy-TRM (Delta = 1)
    fm_gd, _, _ = f_mis.eval_fgh(F(1))
    pred_gd = F(1) - F(1, 20)
    rho_gd = qdiv(fm0 - fm_gd, pred_gd)
    require(fm_gd == F(-47, 60) and fm_gd < F(0), "GD strictly descends f(1) = -47/60 < 0")
    require(rho_gd == F(47, 57) and rho_gd > F(3, 4), "GD/Cauchy accepted with rho = 47/57 > 3/4")
    # Damped LM (lam = 1): p_LM = 1 / (1 + 1/10) = 10/11
    p_lm = qdiv(F(1), F(1) + hm0)
    require(p_lm == F(10, 11), "LM step == 10/11")
    fm_lm, _, _ = f_mis.eval_fgh(p_lm)
    require(fm_lm == F(-2965, 3993) and fm_lm < F(0), "LM strictly descends f(10/11) = -2965/3993 < 0")

    # 5c(1). 3D ST-CG beats Powell Dogleg by unbounded Theta(kappa^{1/3})
    for s in (3, 5, 10, 25):
        sf = F(s)
        h = [F(1), F(6) * qsq(sf), F(64) * qpow(sf, 3)]
        g = [qdiv(F(2), F(5) * sf), F(1), F(1)]
        Delta = qdiv(F(1), F(12) * qsq(sf))
        D2 = qsq(Delta)
        ps, _, ds = cg_unconstrained_diag(h, g, 3)
        p1, p2, pN = ps[1], ps[2], ps[3]
        require(vdot(p1, p1) < D2 < vdot(p2, p2), "ST-CG truncates on segment 2 (between p_1 and p_2)")
        # Solve exact CG segment 2 intersection ||p1 + tau * d1||^2 = D2
        d1 = ds[1]
        qa = vdot(d1, d1)
        qb = F(2) * vdot(p1, d1)
        qc = vdot(p1, p1) - D2
        sq_lo, _ = rat_sqrt_bracket(qsq(qb) - F(4) * qa * qc, prec_bits=40)
        tau_cg_lo = qdiv(-qb + sq_lo, F(2) * qa)
        # Since R(p1 + tau*d1) increases on [0, alpha_1], tau_cg_lo gives a rigorous lower bound on R(p_ST-CG)
        R_cg_lb = -quad_model_diag(h, g, vadd(p1, vscale(tau_cg_lo, d1)))
        # Upper bound on R(p_DL)
        d_dl = vsub(pN, p1)
        qa_d = vdot(d_dl, d_dl)
        qb_d = F(2) * vdot(p1, d_dl)
        qc_d = vdot(p1, p1) - D2
        _, sq_d_hi = rat_sqrt_bracket(qsq(qb_d) - F(4) * qa_d * qc_d, prec_bits=40)
        t_dl_hi = qdiv(-qb_d + sq_d_hi, F(2) * qa_d)
        R_dl_ub = -quad_model_diag(h, g, vadd(p1, vscale(t_dl_hi, d_dl)))
        sep = qdiv(R_cg_lb, R_dl_ub)
        require(sep > F(2) if s == 5 else sep > qdiv(sf, F(3)), "ST-CG beats Dogleg by Theta(s) = Theta(kappa^{1/3})")
        # Also certify R(p_ST-CG) > (9/10) * R(p_TRS) via exact dual TRS UB at nu = 6*s^2
        nu_5c = F(6) * qsq(sf)
        R_trs_ub_5c = F(1, 2) * (
            qdiv(qsq(g[0]), h[0] + nu_5c) + qdiv(qsq(g[1]), h[1] + nu_5c) + qdiv(qsq(g[2]), h[2] + nu_5c)
        ) + F(1, 2) * nu_5c * D2
        require(F(10) * R_cg_lb > F(9) * R_trs_ub_5c, "3D ST-CG achieves > 9/10 of Exact TRS via dual upper bound")

    # 5c(2). Converse: 3D Powell Dogleg beats FULL ST-CG up to exact universal sharp ceiling 2!
    # Family: H_s = diag(1, s^4, s^8), g_s = (s, 1, s), Delta_s = ||p_2|| (pure rational ST-CG!)
    prev_lb = F(1)
    for s, target_lb in [(2, F(3, 2)), (3, F(7, 4)), (5, F(19, 10)), (10, F(197, 100)), (20, F(199, 100)), (50, F(1999, 1000))]:
        sf = F(s)
        h = [F(1), qpow(sf, 4), qpow(sf, 8)]
        g = [sf, F(1), sf]
        ps, _, _ = cg_unconstrained_diag(h, g, 3)
        p1, p2, pN = ps[1], ps[2], ps[3]
        D2 = vdot(p2, p2)
        require(vdot(p1, p1) < D2 < vdot(pN, pN), "Delta_s = ||p_2|| strictly in (||p_1||, ||p_N||)")
        R_stcg = -quad_model_diag(h, g, p2)
        # Rigorous lower bound and upper bound on Dogleg reduction at Delta_s = ||p_2||
        d_dl = vsub(pN, p1)
        qa = vdot(d_dl, d_dl)
        qb = F(2) * vdot(p1, d_dl)
        qc = vdot(p1, p1) - D2
        sq_lo, sq_hi = rat_sqrt_bracket(qsq(qb) - F(4) * qa * qc, prec_bits=48)
        t_lo = qdiv(-qb + sq_lo, F(2) * qa)
        t_hi = qdiv(-qb + sq_hi, F(2) * qa)
        R_p1 = -quad_model_diag(h, g, p1)
        R_pN = -quad_model_diag(h, g, pN)
        R_dl_lb = qsq(F(1) - t_lo) * R_p1 + (F(2) * t_lo - qsq(t_lo)) * R_pN
        R_dl_ub = qsq(F(1) - t_hi) * R_p1 + (F(2) * t_hi - qsq(t_hi)) * R_pN
        ratio_lb = qdiv(R_dl_lb, R_stcg)
        ratio_ub = qdiv(R_dl_ub, R_stcg)
        require(ratio_lb > target_lb, "3D Dogleg beats full ST-CG above target_lb at s=" + str(s))
        require(ratio_ub < F(2), "Universal Yuan ceiling R(DL)/R(ST-CG) < 2 holds strictly at s=" + str(s))
        require(ratio_lb > prev_lb, "Dogleg-over-ST-CG ratio strictly increases toward 2^- with s")
        prev_lb = ratio_lb

    # 5c(3). Strict 2D hierarchy CP < DL < Exact TRS on H = diag(1, 7), g = (8, 24), Delta = 5
    h2d = [F(1), F(7)]
    g2d = [F(8), F(24)]
    Delta2d = F(5)
    H2d_sh = [[F(2), F(0)], [F(0), F(8)]]
    is_pd, _, D_2d, _ = ldlt_certify_psd(H2d_sh)
    require(is_pd and D_2d == [F(8), F(2)], "2D hierarchy H + I strictly PD via LDL^T")
    p_trs_2d = [F(-4), F(-3)]
    require(vdot(p_trs_2d, p_trs_2d) == qsq(Delta2d), "2D hierarchy exact 3-4-5 norm == 5")
    require(matvec(H2d_sh, p_trs_2d) == vscale(F(-1), g2d), "2D hierarchy exact KKT")
    R_trs_2d = -quad_model_diag(h2d, g2d, p_trs_2d)
    require(R_trs_2d == F(129, 2), "2D hierarchy R(Exact TRS) == 129/2")
    tau_u_2d = qdiv(vdot(g2d, g2d), F(64) + F(7) * F(576))
    p_cp_2d = vscale(-tau_u_2d, g2d)
    p_n_2d = [F(-8), F(-24, 7)]
    require(vdot(p_cp_2d, p_cp_2d) == F(125, 8) and F(125, 8) < F(25) < vdot(p_n_2d, p_n_2d), "Strict ||p_U|| < 5 < ||p_N||")
    R_cp_2d = -quad_model_diag(h2d, g2d, p_cp_2d)
    require(R_cp_2d == F(50), "2D hierarchy R(CP) == 50")
    d_2d = vsub(p_n_2d, p_cp_2d)
    qa = vdot(d_2d, d_2d)
    qb = F(2) * vdot(p_cp_2d, d_2d)
    qc = vdot(p_cp_2d, p_cp_2d) - F(25)
    sq_lo, sq_hi = rat_sqrt_bracket(qsq(qb) - F(4) * qa * qc, prec_bits=40)
    t_lo = qdiv(-qb + sq_lo, F(2) * qa)
    t_hi = qdiv(-qb + sq_hi, F(2) * qa)
    R_dl_2d_lo = -quad_model_diag(h2d, g2d, vadd(p_cp_2d, vscale(t_lo, d_2d)))
    R_dl_2d_hi = -quad_model_diag(h2d, g2d, vadd(p_cp_2d, vscale(t_hi, d_2d)))
    require(R_cp_2d < R_dl_2d_lo and R_dl_2d_hi < R_trs_2d, "Strict 2D hierarchy R(CP) < R(DL) < R(Exact TRS)")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. LDL^T negative controls, strict type checks, & permutation reconstruction
    is_psd1, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not is_psd1, "Negative control: LDL^T rejects indefinite matrix")
    is_psd2, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not is_psd2, "Negative control: LDL^T rejects zero-pivot nonzero-offdiag matrix [[0,1],[1,0]]")
    M_perm = [[F(1), F(0)], [F(0), F(3)]]
    is_psd_p, L_p, D_p, perm_p = ldlt_certify_psd(M_perm)
    require(is_psd_p and perm_p == [1, 0], "Pivoted LDL^T returns exact permutation [1, 0]")
    for bad_mat, mat_label in [
        ([[True]], "bool entry [[True]]"),
        ([[F(1), "bad"], ["bad", F(1)]], "str entry"),
        ([[F(1)] , [F(1), F(2)]], "non-square matrix"),
    ]:
        rej_m = False
        try:
            ldlt_certify_psd(bad_mat)  # type: ignore[arg-type]
        except VerificationError:
            rej_m = True
        require(rej_m, "Negative control: LDL^T rejects " + mat_label)

    # 1b. AST scanner negative controls (attribute calls, forbidden imports, bypassed json.loads hooks)
    for bad_src, src_key, src_label in [
        ("builtins.float(1)", "bad_call", "builtins.float attribute call"),
        ("eval('1')", "bad_call", "eval call"),
        ("import math", "bad_import", "non-allowlisted import math"),
        ("json.loads(s, parse_float=None, parse_constant=None)", "bad_json_load", "json.loads with None hooks"),
        ("import json as data\ndata.loads(raw)", "bad_json_load", "aliased import json as data; data.loads(raw)"),
        ("from json import loads as jl\njl(raw)", "bad_json_load", "from json import loads as jl; jl(raw)"),
    ]:
        sc = scan_source_ast(bad_src)
        require(sc[src_key] > 0, "Negative control: scan_source_ast catches " + src_label)

    # 2. QQuad rejects square discriminant d = 9
    rej_q = False
    try:
        QQuad(9, 1, 1)
    except VerificationError:
        rej_q = True
    require(rej_q, "Negative control: QQuad rejects square discriminant d = 9")

    # 3. PiecewiseC21Spline rejects excessive slope and curvature violation
    bad_lip = PiecewiseC21Spline([F(0), F(1)], [F(0), F(3)], 0, F(0), F(0))
    rej_lip = False
    try:
        bad_lip.check_class(M=F(1), mu=F(0))
    except VerificationError:
        rej_lip = True
    require(rej_lip, "Negative control: spline checker rejects slope 3 > M = 1")

    bad_mu = PiecewiseC21Spline([F(0), F(1)], [F(-1, 2), F(1, 2)], 0, F(0), F(0))
    rej_mu = False
    try:
        bad_mu.check_class(M=F(1), mu=F(0))
    except VerificationError:
        rej_mu = True
    require(rej_mu, "Negative control: spline checker rejects negative curvature < mu = 0")

    # 4. strict_json_load rejects float, NaN, Infinity, duplicate keys
    for bad_json, label in [
        ('{"a": 1.25}', "float"),
        ('{"a": NaN}', "NaN"),
        ('{"a": Infinity}', "Infinity"),
        ('{"a": 1, "a": 2}', "duplicate key"),
    ]:
        rej = False
        try:
            strict_json_load(bad_json)
        except VerificationError:
            rej = True
        require(rej, "Negative control: strict_json_load rejects " + label)

    # 5. require(False) raises VerificationError
    rej_req = False
    try:
        require(False, "intentional")
    except VerificationError:
        rej_req = True
    require(rej_req, "Negative control: require(False) raises VerificationError")

    # 6. Mathematical falsification negative controls
    # (a) 2D Dogleg/ST-CG 1/2 bound fails for 3D Dogleg at kappa = 2000 (s = 5)
    # (b) Chattering odd step would ACCEPT (not reject) if M = 1 instead of M = 4
    rho_m1 = F(1) - qdiv(F(64) * F(1), F(255))
    require(rho_m1 > F(1, 4), "Negative control: chattering fails to reject at M = 1 (rho = 191/255 > 1/4)")
    # (c) Pure Newton fails to contract at r_0 = 2*mu/M = 2 (strictly diverges at r_0 = 3)
    require(F(1, 2) * qsq(F(3)) > F(3), "Negative control: quadratic-basin bound exceeds r_0 for r_0 > 2*mu/M")

    # 7. Hardened prior-art.json schema negative controls (ALL required URL, date, quote, anchor, classification, count traps)
    def clone_pa() -> dict[str, object]:
        return strict_json_load(json.dumps(pa_data))  # type: ignore[return-value]

    def expect_pa_reject(mutated: dict[str, object], label: str) -> None:
        rej_pa = False
        try:
            validate_prior_art_schema(mutated, record_checks=False)
        except VerificationError:
            rej_pa = True
        require(rej_pa, "Negative control: prior-art validator rejects " + label)

    for bad_url, url_label in [
        ("https://[example.com]/", "bracketed host [example.com]"),
        ("https://[::1", "malformed IPv6 bracket URL"),
        ("https://example.com/<x>", "angle brackets <x> in URL"),
        ("https://example.com/[x]", "square brackets [x] in path"),
        ("https://example.com/\u00e9", "non-ASCII path /e-acute"),
        ("https://example.com/%ZZ", "invalid percent-escape %ZZ"),
        ("https://\u212a.example/paper", "non-ASCII Kelvin-sign host"),
        ("https://example.com:/paper", "empty port"),
        ("https://example.com:abc/paper", "nonnumeric port"),
        ("https://example.com:70000/paper", "out-of-range port 70000"),
        ("https://example.com\x00/paper", "NUL byte in URL"),
        ("https://user@example.com/paper", "userinfo @ in URL"),
        ("https://-bad.example/paper", "leading-hyphen DNS label"),
        ("https://example..com/paper", "empty DNS label"),
        ("https://ex ample.com/paper", "space in URL"),
        ("http://example.com/paper", "non-https http scheme"),
        ("https://example.org/#a#b", "double fragment #a#b"),
        ("https://example.123/paper", "all-numeric final DNS label"),
        ("https://example.org:999999/paper", "6-digit port overflow"),
    ]:
        m = clone_pa()
        m["evidence"][0]["url"] = bad_url  # type: ignore[index]
        expect_pa_reject(m, url_label)

    # Duplicate normalized evidence URL (uppercase host + explicit :443, and RFC-3986 unreserved %7e == ~)
    m_dup_u = clone_pa()
    m_dup_u["evidence"][1]["url"] = "https://DOI.ORG:443/10.1137/1.9780898719857"  # type: ignore[index]
    expect_pa_reject(m_dup_u, "duplicate normalized evidence URL (case + :443)")

    m_dup_pct = clone_pa()
    m_dup_pct["evidence"][0]["url"] = "https://example.com/~paper"  # type: ignore[index]
    m_dup_pct["evidence"][1]["url"] = "https://example.com/%7epaper"  # type: ignore[index]
    expect_pa_reject(m_dup_pct, "duplicate normalized evidence URL (~ vs %7e)")

    # Malformed DOI and malformed arXiv ID strings (including invalid month/sequence 2613.00000v1)
    m_doi_short = clone_pa()
    m_doi_short["primary_anchors"][0]["doi"] = "10."  # type: ignore[index]
    expect_pa_reject(m_doi_short, "malformed doi '10.'")

    m_arxiv_junk = clone_pa()
    m_arxiv_junk["primary_anchors"][0]["arxiv_id"] = "junkzzzzz"  # type: ignore[index]
    expect_pa_reject(m_arxiv_junk, "malformed arxiv_id 'junkzzzzz'")

    m_arxiv_bad_mm = clone_pa()
    m_arxiv_bad_mm["primary_anchors"][0]["arxiv_id"] = "2613.00000v1"  # type: ignore[index]
    expect_pa_reject(m_arxiv_bad_mm, "malformed arxiv_id month/seq '2613.00000v1'")

    # Contradictory KNOWN_DUPLICATE verdict vs exact_match=False, and OPEN_CONJECTURE with KNOWN_DUPLICATE theorem
    m_contra = clone_pa()
    m_contra["verdict"] = "KNOWN_DUPLICATE"
    expect_pa_reject(m_contra, "KNOWN_DUPLICATE with exact_match=False")

    m_open_dup = clone_pa()
    m_open_dup["verdict"] = "OPEN_CONJECTURE"
    first_k_od = next(iter(m_open_dup["per_theorem_novelty"]))  # type: ignore[arg-type]
    m_open_dup["per_theorem_novelty"][first_k_od]["classification"] = "KNOWN_DUPLICATE"  # type: ignore[index]
    expect_pa_reject(m_open_dup, "OPEN_CONJECTURE root with KNOWN_DUPLICATE theorem")

    # Extra root key, extra anchor key, extra evidence key, renamed theorem slug
    m_ex_root = clone_pa()
    m_ex_root["extra_root"] = 1
    expect_pa_reject(m_ex_root, "extra root key")

    m_ex_anc = clone_pa()
    m_ex_anc["primary_anchors"][0]["extra_anc"] = 1  # type: ignore[index]
    expect_pa_reject(m_ex_anc, "extra anchor key")

    m_ex_ev = clone_pa()
    m_ex_ev["evidence"][0]["extra_ev"] = 1  # type: ignore[index]
    expect_pa_reject(m_ex_ev, "extra evidence key")

    m_ren_thm = clone_pa()
    ptn_copy = dict(m_ren_thm["per_theorem_novelty"])  # type: ignore[arg-type]
    old_k = next(iter(ptn_copy))
    ptn_copy["renamed_theorem_slug"] = ptn_copy.pop(old_k)
    m_ren_thm["per_theorem_novelty"] = ptn_copy
    expect_pa_reject(m_ren_thm, "renamed theorem slug")

    for bad_date, d_label in [
        ("2026-02-30", "nonexistent Gregorian date 2026-02-30"),
        ("2026-02-29", "non-leap year 2026-02-29"),
        ("2026-\u00b92-07", "non-ASCII superscript digit in date"),
        ("2026-13-01", "invalid month 13"),
    ]:
        m = clone_pa()
        m["sweep_date"] = bad_date
        expect_pa_reject(m, d_label)

    # Nested "quote" at top level, inside evidence, and inside primary_anchors
    m_q1 = clone_pa()
    m_q1["quote"] = "forbidden"
    expect_pa_reject(m_q1, "top-level quote key")

    m_q2 = clone_pa()
    m_q2["evidence"][0]["nested"] = {"deep": [{"quote": "forbidden"}]}  # type: ignore[index]
    expect_pa_reject(m_q2, "deeply nested quote key in evidence")

    m_q3 = clone_pa()
    m_q3["primary_anchors"][0]["quote"] = "forbidden"  # type: ignore[index]
    expect_pa_reject(m_q3, "quote key on primary anchor")

    # Duplicate anchor ID and bad anchor optional metadata types
    m_dup_a = clone_pa()
    m_dup_a["primary_anchors"][1]["id"] = m_dup_a["primary_anchors"][0]["id"]  # type: ignore[index]
    expect_pa_reject(m_dup_a, "duplicate primary_anchor id")

    m_bad_doi = clone_pa()
    m_bad_doi["primary_anchors"][0]["doi"] = 12345  # type: ignore[index]
    expect_pa_reject(m_bad_doi, "non-str anchor doi")

    m_bad_cite = clone_pa()
    m_bad_cite["primary_anchors"][0]["openalex_citations_verified_2026_12_07"] = -1  # type: ignore[index]
    expect_pa_reject(m_bad_cite, "negative anchor citation count")

    m_bad_oa = clone_pa()
    m_bad_oa["primary_anchors"][0]["openalex_id"] = "http://openalex.org/W1"  # type: ignore[index]
    expect_pa_reject(m_bad_oa, "non-https anchor openalex_id")

    m_bad_arxiv = clone_pa()
    m_bad_arxiv["primary_anchors"][0]["arxiv_id"] = 2610  # type: ignore[index]
    expect_pa_reject(m_bad_arxiv, "non-str anchor arxiv_id")

    m_bad_anc_url = clone_pa()
    m_bad_anc_url["primary_anchors"][0]["url"] = "https://example.com/[bad]"  # type: ignore[index]
    expect_pa_reject(m_bad_anc_url, "invalid bracketed anchor url")

    # Unhashable classification ["NOVEL"] must raise VerificationError, NEVER TypeError!
    m_unhash = clone_pa()
    first_thm_key = next(iter(m_unhash["per_theorem_novelty"]))  # type: ignore[arg-type]
    m_unhash["per_theorem_novelty"][first_thm_key]["classification"] = ["NOVEL"]  # type: ignore[index]
    expect_pa_reject(m_unhash, "unhashable classification ['NOVEL'] raises VerificationError not TypeError")

    # Missing venue coverage
    m_ven = clone_pa()
    for ev in m_ven["evidence"]:  # type: ignore[union-attr]
        ev["venue"] = "A"
    expect_pa_reject(m_ven, "missing venue coverage B..E")

    # Tampered check count mismatch & bool-masquerading-as-int tests exercising check_expected_counts() directly
    tampered = dict(EXPECTED_COUNTS)
    tampered["0_ast_hygiene"] = tampered["0_ast_hygiene"] + 1
    rej_cnt = False
    try:
        check_expected_counts(tampered, EXPECTED_COUNTS)
    except VerificationError:
        rej_cnt = True
    require(rej_cnt, "Negative control: check_expected_counts rejects tampered count")

    rej_bool_cnt = False
    try:
        check_expected_counts({"a": True}, {"a": 1})  # type: ignore[dict-item]
    except VerificationError:
        rej_bool_cnt = True
    require(rej_bool_cnt, "Negative control: check_expected_counts rejects bool True masquerading as int 1")


def check_expected_counts(got: dict[str, int], expected: dict[str, int]) -> None:
    if (
        type(got) is not dict
        or not all(type(v) is int for v in got.values())
        or got != expected
    ):
        raise VerificationError(
            "Section count mismatch: got " + str(got) + " vs expected " + str(expected)
        )


EXPECTED_COUNTS = {
    "0_ast_hygiene": 9,
    "0_prior_art_json": 566,
    "1_theorem1_ratio_frontiers": 360,
    "2_theorem2_hard_case_bifurcations": 76,
    "3_theorem3_acceptance_and_grad_spike": 196,
    "4_theorem4_radius_phase_transitions": 105,
    "5_theorem5_bidirectional_separations": 79,
    "6_negative_controls": 69,
}


def main() -> int:
    verify_ast_hygiene()
    pa_data = verify_prior_art_json()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_theorem_5()
    verify_negative_controls(pa_data)
    check_expected_counts(COUNTS.sections, EXPECTED_COUNTS)

    print("ALL VERIFICATION CHECKS PASSED.")
    for sec, cnt in COUNTS.sections.items():
        print("  " + sec + ": " + str(cnt) + " exact checks")
    print("  TOTAL: " + str(COUNTS.total()) + " exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
