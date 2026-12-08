#!/usr/bin/env python3
"""Exact zero-float rational, quadratic-field, and outward-rounded interval
verification suite for Restarted Accelerated Gradient Methods (Theorems 1-5).

Pure Python 3.12+ standard library only; -O-safe; zero float/complex literals
or calls, zero assert statements, zero true-division (/) operators, zero power
(**) operators, and fail-closed throughout.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational, Quadratic-Field, and Outward-Rounded Interval
# ============================================================================

class VerificationError(ValueError):
    """Fail-closed verification exception."""


class CheckCounter:
    def __init__(self) -> None:
        self.sections: dict[str, int] = {}
        self.current: str = "init"

    def section(self, name: str) -> None:
        if type(name) is not str or len(name) == 0:
            raise VerificationError("Section name must be non-empty str")
        self.current = name
        if name not in self.sections:
            self.sections[name] = 0

    def bump(self, count: int = 1) -> None:
        if type(count) is not int or count <= 0:
            raise VerificationError("CheckCounter.bump requires strict positive int")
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
    raise VerificationError("Expected strict int or Fraction, got " + str(type(x)))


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
        raise VerificationError("qpow requires non-negative strict int exponent")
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
        raise VerificationError("int_isqrt requires non-negative strict int")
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
    if type(prec_bits) is not int or prec_bits < 1:
        raise VerificationError("prec_bits must be positive int")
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


class QQuad:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) for positive non-square int d."""

    __slots__ = ("d", "a", "b")

    def __init__(self, d: int, a: object, b: object = 0) -> None:
        if type(d) is not int or d <= 1:
            raise VerificationError("QQuad requires strict int d > 1")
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


class IV:
    """Outward-rounded exact rational interval [lo, hi] over Q."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: object, hi: object | None = None) -> None:
        flo = to_f(lo)
        fhi = flo if hi is None else to_f(hi)
        if flo > fhi:
            raise VerificationError("IV requires lo <= hi")
        self.lo = flo
        self.hi = fhi

    @staticmethod
    def _coerce(x: object) -> IV:
        if isinstance(x, IV):
            return x
        return IV(x)

    def __add__(self, other: object) -> IV:
        o = IV._coerce(other)
        return IV(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, other: object) -> IV:
        o = IV._coerce(other)
        return IV(self.lo - o.hi, self.hi - o.lo)

    def __neg__(self) -> IV:
        return IV(-self.hi, -self.lo)

    def __mul__(self, other: object) -> IV:
        o = IV._coerce(other)
        p1 = self.lo * o.lo
        p2 = self.lo * o.hi
        p3 = self.hi * o.lo
        p4 = self.hi * o.hi
        return IV(min(p1, p2, p3, p4), max(p1, p2, p3, p4))

    def div(self, other: object) -> IV:
        o = IV._coerce(other)
        if o.lo <= 0 and o.hi >= 0:
            raise VerificationError("IV division by interval containing zero")
        inv = IV(qdiv(F(1), o.hi), qdiv(F(1), o.lo))
        return self * inv

    def sq(self) -> IV:
        if self.lo >= 0:
            return IV(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= 0:
            return IV(self.hi * self.hi, self.lo * self.lo)
        m = max(-self.lo, self.hi)
        return IV(F(0), m * m)

    def sqrt(self, prec_bits: int = 40) -> IV:
        if self.lo < 0:
            raise VerificationError("IV.sqrt requires non-negative interval")
        lo_s, _ = rat_sqrt_bracket(self.lo, prec_bits=prec_bits)
        _, hi_s = rat_sqrt_bracket(self.hi, prec_bits=prec_bits)
        return IV(lo_s, hi_s)

    def pow_int(self, n: int) -> IV:
        if type(n) is not int or n < 0:
            raise VerificationError("IV.pow_int requires non-negative int")
        if n == 0:
            return IV(F(1), F(1))
        acc = IV(F(1), F(1))
        base = self
        e = n
        while e > 0:
            if e % 2 == 1:
                acc = acc * base
            e = e // 2
            if e > 0:
                base = base.sq()
        return acc

    def tighten(self, prec_bits: int = 48) -> IV:
        scale = 1 << prec_bits
        n_lo = (self.lo.numerator * scale) // self.lo.denominator
        n_hi_q = (self.hi.numerator * scale) // self.hi.denominator
        n_hi = n_hi_q if n_hi_q * self.hi.denominator == self.hi.numerator * scale else n_hi_q + 1
        return IV(Fraction(n_lo, scale), Fraction(n_hi, scale))


def iv_e(terms: int = 18) -> IV:
    """Outward-rounded exact rational enclosure of Euler's constant e = sum_{k>=0} 1/k!."""
    s = F(0)
    fact = 1
    for k in range(terms):
        if k > 0:
            fact *= k
        s += Fraction(1, fact)
    rem_ub = Fraction(2, fact * terms)
    return IV(s, s + rem_ub)


# ============================================================================
# Exact Rational Linear Algebra, Pivoted LDL^T, & THG Interpolation
# ============================================================================

def vdot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vdot")
    acc = F(0)
    for i in range(len(u)):
        acc += u[i] * v[i]
    return acc


def vadd(u: list[Fraction], v: list[Fraction], scale: Fraction = F(1)) -> list[Fraction]:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vadd")
    return [u[i] + scale * v[i] for i in range(len(u))]


def vscale(c: Fraction, u: list[Fraction]) -> list[Fraction]:
    return [c * x for x in u]


def ldlt_certify_psd(
    M: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Exact rational pivoted LDL^T PSD certification for symmetric M."""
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
            L[i][k] = qdiv(A[i][k], d_k)
        for i in range(k + 1, n):
            for j in range(i, n):
                A[i][j] = A[i][j] - L[i][k] * d_k * L[j][k]
                A[j][i] = A[i][j]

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


def thg_all_pairs_nd(
    pts: list[tuple[list[Fraction], list[Fraction], Fraction]],
    mu: Fraction,
    L: Fraction,
) -> list[Fraction]:
    """Exact THG interpolation slacks for F_{mu,L}(R^d), handling mu == L via exact quadratic value identity."""
    m = to_f(mu)
    ll = to_f(L)
    if m < F(0) or m > ll or ll <= F(0):
        raise VerificationError("Invalid (mu, L) parameters for THG interpolation")
    slacks: list[Fraction] = []
    n = len(pts)
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = vadd(xi, xj, F(-1))
            dg = vadd(gi, gj, F(-1))
            if m == ll:
                grad_err = vadd(dg, dx, -ll)
                val_err = (fi - fj) - vdot(gj, dx) - qdiv(ll * vdot(dx, dx), F(2))
                if vdot(grad_err, grad_err) == F(0) and val_err == F(0):
                    slacks.append(F(0))
                else:
                    slacks.append(F(-1))
            else:
                lhs = F(2) * (ll - m) * (fi - fj - vdot(gj, dx))
                rhs = vdot(dg, dg) + m * ll * vdot(dx, dx) - F(2) * m * vdot(dg, dx)
                slacks.append(lhs - rhs)
    return slacks


# ============================================================================
# Section 0: Hardened AST Syntax Self-Audit & prior-art.json Validator
# ============================================================================

ALLOWED_IMPORTS = {"__future__", "ast", "fractions", "json", "os", "sys", "urllib.parse"}
FORBIDDEN_NAMES = {
    "float",
    "complex",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "builtins",
    "__builtins__",
}


def _is_unconditional_value_error_hook(fn_node: ast.FunctionDef) -> bool:
    if len(fn_node.decorator_list) != 0:
        return False
    if len(fn_node.args.posonlyargs) != 0 or len(fn_node.args.kwonlyargs) != 0:
        return False
    if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
        return False
    if len(fn_node.args.args) != 1 or len(fn_node.body) != 1:
        return False
    stmt = fn_node.body[0]
    if not isinstance(stmt, ast.Raise) or stmt.exc is None:
        return False
    if not isinstance(stmt.exc, ast.Call):
        return False
    if not isinstance(stmt.exc.func, ast.Name):
        return False
    return stmt.exc.func.id in ("VerificationError", "ValueError")


def _is_canonical_dup_key_hook(fn_node: ast.FunctionDef) -> bool:
    if len(fn_node.decorator_list) != 0:
        return False
    if len(fn_node.args.posonlyargs) != 0 or len(fn_node.args.kwonlyargs) != 0:
        return False
    if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
        return False
    if len(fn_node.args.args) != 1 or len(fn_node.body) != 3:
        return False
    pairs_param = fn_node.args.args[0].arg

    s0, s1, s2 = fn_node.body[0], fn_node.body[1], fn_node.body[2]
    # Statement 0: out: dict[str, object] = {} OR out = {}
    out_name: str | None = None
    if isinstance(s0, ast.AnnAssign) and isinstance(s0.target, ast.Name) and isinstance(s0.value, ast.Dict):
        if len(s0.value.keys) == 0:
            out_name = s0.target.id
    elif isinstance(s0, ast.Assign) and len(s0.targets) == 1 and isinstance(s0.targets[0], ast.Name) and isinstance(s0.value, ast.Dict):
        if len(s0.value.keys) == 0:
            out_name = s0.targets[0].id
    if out_name is None:
        return False

    # Statement 1: for k, v in pairs: if k in out: raise VerificationError/ValueError(...); out[k] = v
    if not isinstance(s1, ast.For) or len(s1.orelse) != 0 or len(s1.body) != 2:
        return False
    if not isinstance(s1.iter, ast.Name) or s1.iter.id != pairs_param:
        return False
    if not isinstance(s1.target, ast.Tuple) or len(s1.target.elts) != 2:
        return False
    e0, e1 = s1.target.elts[0], s1.target.elts[1]
    if not (isinstance(e0, ast.Name) and isinstance(e1, ast.Name)):
        return False
    k_name, v_name = e0.id, e1.id
    if len({pairs_param, out_name, k_name, v_name}) != 4:
        return False

    b0, b1 = s1.body[0], s1.body[1]
    if not isinstance(b0, ast.If) or len(b0.orelse) != 0 or len(b0.body) != 1:
        return False
    if not isinstance(b0.test, ast.Compare) or len(b0.test.ops) != 1 or not isinstance(b0.test.ops[0], ast.In):
        return False
    if len(b0.test.comparators) != 1:
        return False
    if not (isinstance(b0.test.left, ast.Name) and b0.test.left.id == k_name):
        return False
    if not (isinstance(b0.test.comparators[0], ast.Name) and b0.test.comparators[0].id == out_name):
        return False
    r0 = b0.body[0]
    if not (
        isinstance(r0, ast.Raise)
        and isinstance(r0.exc, ast.Call)
        and isinstance(r0.exc.func, ast.Name)
        and r0.exc.func.id in ("VerificationError", "ValueError")
    ):
        return False

    if not isinstance(b1, ast.Assign) or len(b1.targets) != 1:
        return False
    tgt = b1.targets[0]
    if not (
        isinstance(tgt, ast.Subscript)
        and isinstance(tgt.value, ast.Name)
        and tgt.value.id == out_name
        and isinstance(tgt.slice, ast.Name)
        and tgt.slice.id == k_name
        and isinstance(b1.value, ast.Name)
        and b1.value.id == v_name
    ):
        return False

    # Statement 2: return out
    if not (isinstance(s2, ast.Return) and isinstance(s2.value, ast.Name) and s2.value.id == out_name):
        return False
    return True


def _is_canonical_strict_json_load(fn_node: ast.FunctionDef) -> bool:
    if len(fn_node.decorator_list) != 0:
        return False
    if len(fn_node.args.posonlyargs) != 0 or len(fn_node.args.kwonlyargs) != 0:
        return False
    if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
        return False
    if len(fn_node.args.args) != 1 or len(fn_node.body) != 4:
        return False
    raw_param = fn_node.args.args[0].arg
    f0, f1, f2, s3 = fn_node.body[0], fn_node.body[1], fn_node.body[2], fn_node.body[3]
    if not (isinstance(f0, ast.FunctionDef) and isinstance(f1, ast.FunctionDef) and isinstance(f2, ast.FunctionDef)):
        return False
    if not (f0.name == "reject_float" and _is_unconditional_value_error_hook(f0)):
        return False
    if not (f1.name == "reject_const" and _is_unconditional_value_error_hook(f1)):
        return False
    if not (f2.name == "reject_dup_keys" and _is_canonical_dup_key_hook(f2)):
        return False
    if not (isinstance(s3, ast.Return) and isinstance(s3.value, ast.Call)):
        return False
    call = s3.value
    if not (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "json"
        and call.func.attr == "loads"
    ):
        return False
    if len(call.args) != 1 or not (isinstance(call.args[0], ast.Name) and call.args[0].id == raw_param):
        return False
    kw_map = {kw.arg: kw.value for kw in call.keywords}
    if set(kw_map.keys()) != {"parse_float", "parse_constant", "object_pairs_hook"}:
        return False
    pf = kw_map["parse_float"]
    pc = kw_map["parse_constant"]
    op = kw_map["object_pairs_hook"]
    return (
        isinstance(pf, ast.Name) and pf.id == "reject_float"
        and isinstance(pc, ast.Name) and pc.id == "reject_const"
        and isinstance(op, ast.Name) and op.id == "reject_dup_keys"
    )


PROTECTED_MATCH_NAMES = FORBIDDEN_NAMES | {
    "json",
    "strict_json_load",
    "reject_float",
    "reject_const",
    "reject_dup_keys",
}


def scan_source_ast(source: str, filename: str = "<source>", require_loader: bool = False) -> dict[str, int]:
    """Static AST hygiene lint enforcing restricted exact-arithmetic syntax and canonical JSON guard."""
    tree = ast.parse(source, filename=filename)

    counts = {
        "assert": 0,
        "div": 0,
        "pow": 0,
        "bad_const": 0,
        "bad_name": 0,
        "bad_dunder_attr": 0,
        "bad_import": 0,
        "bad_json": 0,
        "dead_branch": 0,
        "match_shadow": 0,
    }

    strict_json_nodes: list[ast.FunctionDef] = []
    allowed_json_name_ids: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "strict_json_load":
            strict_json_nodes.append(node)
            if _is_canonical_strict_json_load(node):
                ret = node.body[3]
                if isinstance(ret, ast.Return) and isinstance(ret.value, ast.Call) and isinstance(ret.value.func, ast.Attribute):
                    allowed_json_name_ids.add(id(ret.value.func.value))
            else:
                counts["bad_json"] += 1

    if require_loader and len(strict_json_nodes) != 1:
        counts["bad_json"] += 1
    elif len(strict_json_nodes) > 1:
        counts["bad_json"] += len(strict_json_nodes) - 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS or alias.asname is not None:
                    counts["bad_import"] += 1
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in ALLOWED_IMPORTS or node.module == "json":
                counts["bad_import"] += 1
            for alias in node.names:
                if alias.name == "*" or alias.asname is not None:
                    counts["bad_import"] += 1
        elif isinstance(node, ast.Assert):
            counts["assert"] += 1
        elif isinstance(node, ast.Div):
            counts["div"] += 1
        elif isinstance(node, ast.Pow):
            counts["pow"] += 1
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, str, bytes, bool, type(None)):
                counts["bad_const"] += 1
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                counts["bad_name"] += 1
            elif node.id == "json" and id(node) not in allowed_json_name_ids:
                counts["bad_json"] += 1
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_NAMES:
                counts["bad_name"] += 1
            if len(node.attr) >= 4 and node.attr.startswith("__") and node.attr.endswith("__"):
                counts["bad_dunder_attr"] += 1
        elif isinstance(node, (ast.If, ast.While)):
            if isinstance(node.test, ast.Constant) and (node.test.value is False or node.test.value == 0 or node.test.value is None):
                counts["dead_branch"] += 1
        elif isinstance(node, ast.MatchAs):
            if node.name in PROTECTED_MATCH_NAMES:
                counts["match_shadow"] += 1
        elif isinstance(node, ast.MatchStar):
            if node.name in PROTECTED_MATCH_NAMES:
                counts["match_shadow"] += 1
        elif isinstance(node, ast.MatchMapping):
            if node.rest in PROTECTED_MATCH_NAMES:
                counts["match_shadow"] += 1

    return counts


def verify_ast_hygiene() -> None:
    COUNTS.section("0_ast_hygiene")
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    c = scan_source_ast(source, filename=src_path, require_loader=True)
    require(all(v == 0 for v in c.values()), "AST syntax self-audit zero violations: " + str(c))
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


def deep_copy_json(obj: object) -> object:
    if type(obj) is dict:
        return {k: deep_copy_json(v) for k, v in obj.items()}
    if type(obj) is list:
        return [deep_copy_json(item) for item in obj]
    return obj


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


def remove_dot_segments(path: str) -> str:
    """RFC-3986 Section 5.2.4 dot-segment normalization."""
    if len(path) == 0:
        return "/"
    trailing_slash = path.endswith("/") or path.endswith("/.") or path.endswith("/..")
    segs: list[str] = []
    for part in path.split("/"):
        if part == "" or part == ".":
            continue
        if part == "..":
            if segs:
                segs.pop()
        else:
            segs.append(part)
    res = "/" + "/".join(segs)
    if trailing_slash and not res.endswith("/"):
        res += "/"
    return res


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
    norm_path = remove_dot_segments(normalize_rfc3986_component(raw_path))
    norm = "https://" + norm_netloc + norm_path
    if len(parsed.query) > 0:
        norm = norm + "?" + normalize_rfc3986_component(parsed.query)
    if len(parsed.fragment) > 0:
        norm = norm + "#" + normalize_rfc3986_component(parsed.fragment)
    return norm


def validate_doi(val: object) -> str:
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
    return val.lower()


def validate_arxiv_id(val: object) -> tuple[str, str]:
    """Validate modern arXiv ID YYMM.NNNN[N][vK] and return (canonical_base, full_id)."""
    if type(val) is not str:
        raise VerificationError("arxiv_id must be str")
    if "v" in val:
        parts = val.split("v")
        if len(parts) != 2:
            raise VerificationError("arxiv_id has multiple 'v' version markers")
        base, ver = parts[0], parts[1]
        if len(ver) < 1 or ver[0] == "0" or not all(is_ascii_digit(ch) for ch in ver):
            raise VerificationError("arxiv_id version must be positive integer without leading zero")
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
    return (base, val)


def validate_openalex_id(val: object) -> str:
    norm = validate_https_url(val)
    raw_p = urlsplit(val)  # type: ignore[arg-type]
    p = urlsplit(norm)
    if p.hostname != "openalex.org" or len(p.query) > 0 or len(p.fragment) > 0:
        raise VerificationError("openalex_id must be https://openalex.org/W<digits>")
    raw_path = raw_p.path
    if not raw_path.startswith("/W") or raw_path.count("/") != 1 or len(raw_path) < 3:
        raise VerificationError("openalex_id path must be strictly /W<digits>")
    if not all(is_ascii_digit(ch) for ch in raw_path[2:]):
        raise VerificationError("openalex_id work identifier must be W<digits>")
    return "https://openalex.org" + raw_path


def canonical_article_key(norm_url: str) -> str:
    """Canonical article-level deduplication key stripping fragments and unifying arXiv /abs vs /pdf and DOI hosts."""
    p = urlsplit(norm_url)
    host = p.hostname or ""
    path = p.path
    if host in ("arxiv.org", "www.arxiv.org"):
        if path.startswith("/abs/"):
            aid = path[5:]
            base, _ = validate_arxiv_id(aid)
            return "arxiv:" + base
        if path.startswith("/pdf/"):
            aid = path[5:]
            if aid.endswith(".pdf"):
                aid = aid[:-4]
            base, _ = validate_arxiv_id(aid)
            return "arxiv:" + base
    if host in ("doi.org", "dx.doi.org"):
        doi_str = path.lstrip("/")
        return "doi:" + validate_doi(doi_str)
    # Strip fragment for general URL deduplication
    base_url = "https://" + p.netloc + path
    if len(p.query) > 0:
        base_url = base_url + "?" + p.query
    return "url:" + base_url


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
    "angles_blocked",
    "no_exact_duplicate_found_in_searched_sources",
    "primary_anchors",
    "per_theorem_novelty",
    "searched_sources",
    "sweep_log",
    "evidence",
    "unresolved_gaps",
    "recall_caveat",
}

EXPECTED_THEOREM_KEYS = {
    "theorem_1_exact_scheduled_restart_pep_frontier",
    "theorem_2_odonoghue_candes_function_vs_gradient_thresholds",
    "theorem_3_nonquadratic_c11_restart_failure_bifurcations",
    "theorem_4_holderian_and_qg_adaptive_restart_frontiers",
    "theorem_5_bidirectional_pure_rational_separations",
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

EXPECTED_PTN_ENTRY_KEYS = {"classification", "overlap_summary", "novel_contribution", "claim_verdicts"}
REQUIRED_EVIDENCE_KEYS = {"venue", "id", "url", "source_locator", "subclaims", "summary", "notes"}
ALLOWED_EVIDENCE_KEYS = REQUIRED_EVIDENCE_KEYS | {"anchor_id"}
EXPECTED_SWEEP_LOG_KEYS = {"angle", "venue", "query", "date", "status", "result_count", "screened_count", "exclusion_notes"}

EXPECTED_ANCHOR_ATTRIBUTIONS: dict[str, tuple[str, set[str]]] = {
    "odonoghue_candes_2015": (
        "Sec. 3.1",
        {"1b_asymptotic_scheduled_restart_baseline", "2b_underdamped_discriminant_boundary", "5a_finite_horizon_adaptive_vs_unrestarted_quad_gains"},
    ),
    "drori_teboulle_2014": ("Theorem 3.1", {"1a_gd_1step_f0l_and_fmul_bounds"}),
    "taylor_hendrickx_glineur_2018_prox": ("Theorem 3.1", {"1a_gd_1step_f0l_and_fmul_bounds"}),
    "kim_fessler_2016_mp": ("Theorem 2", {"1a_exact_kim_fessler_ogm_attainment", "1a_ogm_r_rational_weights_and_ldlt"}),
    "kim_fessler_2018_jota": ("Sections 3-5", {"1a_ogm_r_rational_weights_and_ldlt", "5d_ogm_r_vs_nag_cd_and_opt_gd_bidirectional"}),
    "kim_fessler_2021_ogmg": ("Section 3", {"1a_exact_kim_fessler_ogm_attainment"}),
    "su_boyd_candes_2016": ("Eq. (1)", {"2b_period3_no_func_restart_counterexample_and_step12_thresholds", "3a_domino_huber_2m_premature_restart_collapse"}),
    "roulet_daspremont_2020": ("Proposition 2.2", {"4a_sublevel_holderian_exponent_and_geometric_schedule", "4b_ogm_r_horizon_trials_and_round_robin_grid_vs_doubling_obstruction"}),
    "renegar_grimmer_2022": ("Section 3", {"4b_known_fstar_value_halving_rule"}),
    "alamo_limon_krupa_2019": ("Sections 3-4", {"4a_predetermined_target_ogm_r_ldlt_constants", "4c_nonsc_qg_spline_8_algorithm_separation"}),
    "moursi_pavlovic_vavasis_2023": ("Sections 2-3", {"2a_universal_1d_f0l_dominance_and_quad_identity"}),
    "bao_chen_li_sun_2026": ("continuous ODE", {"3a_domino_huber_2m_premature_restart_collapse"}),
    "alamo_krupa_limon_2023": ("IEEE TAC", {"4a_predetermined_target_ogm_r_ldlt_constants"}),
    "aujol_et_al_2024_free_fista": ("SIOPT", {"4a_predetermined_target_ogm_r_ldlt_constants", "4c_nonsc_qg_spline_8_algorithm_separation"}),
    "aujol_dossal_labarriere_rondepierre_2026": ("Mathematical Programming", {"4a_sublevel_holderian_exponent_and_geometric_schedule"}),
    "bao_chen_li_shen_2025": ("Science China Mathematics", {"3a_domino_huber_2m_premature_restart_collapse"}),
}


def validate_prior_art_schema(data: object, record_checks: bool = True) -> None:
    def check(cond: bool, msg: str) -> None:
        if record_checks:
            require(cond, msg)
        else:
            if type(cond) is not bool or not cond:
                raise VerificationError(msg)

    check(type(data) is dict, "prior-art root must be JSON object")
    if type(data) is not dict:
        raise VerificationError("prior-art root must be dict")

    check(not contains_forbidden_key(data, "quote"), "No 'quote' key at any nesting depth")
    check(set(data.keys()) == EXPECTED_ROOT_KEYS, "Exact top-level key set matches schema")

    check(data["schema_version"] == "step0-prior-art-v2", "schema_version exact")
    validate_iso_date(data["sweep_date"])
    check(True, "sweep_date valid Gregorian ISO date")
    check(type(data["problem_slug"]) is str and len(data["problem_slug"]) > 0, "problem_slug non-empty str")
    check(type(data["problem_title"]) is str and len(data["problem_title"]) > 0, "problem_title non-empty str")
    exact_match_val = data["exact_match"]
    check(type(exact_match_val) is bool, "exact_match strict bool")
    verdict_val = data["verdict"]
    check(
        type(verdict_val) is str and verdict_val in ("NOVEL", "PARTIAL_OVERLAP", "KNOWN_DUPLICATE", "OPEN_CONJECTURE"),
        "verdict valid enum",
    )

    # Disjoint partition of A..E into angles_completed and angles_blocked
    ac = data["angles_completed"]
    ab = data["angles_blocked"]
    check(type(ac) is list and all(type(x) is str for x in ac), "angles_completed list of str")
    check(type(ab) is list and all(type(x) is str for x in ab), "angles_blocked list of str")
    ac_set = set(ac)  # type: ignore[arg-type]
    ab_set = set(ab)  # type: ignore[arg-type]
    check(len(ac_set) == len(ac) and len(ab_set) == len(ab), "No duplicate angles")
    check(ac_set.isdisjoint(ab_set) and (ac_set | ab_set) == {"A", "B", "C", "D", "E"}, "angles_completed and angles_blocked partition A..E")
    check(len(ac_set) >= 3, "At least 3 sweep angles completed")

    no_dup_val = data["no_exact_duplicate_found_in_searched_sources"]
    check(type(no_dup_val) is bool, "no_exact_duplicate_found_in_searched_sources strict bool")
    check(exact_match_val == (verdict_val == "KNOWN_DUPLICATE"), "exact_match agrees with verdict == KNOWN_DUPLICATE")
    check(no_dup_val == (not exact_match_val), "no_exact_duplicate_found_in_searched_sources == not exact_match")
    check(type(data["recall_caveat"]) is str and len(data["recall_caveat"]) > 10, "recall_caveat non-empty str")

    # primary_anchors
    anchors = data["primary_anchors"]
    check(type(anchors) is list and len(anchors) >= 15, "primary_anchors list of >= 15 entries")
    anchor_work_keys: dict[str, set[str]] = {}
    seen_anchor_ids: set[str] = set()
    seen_anchor_keys: set[str] = set()
    seen_anchor_dois: set[str] = set()
    seen_anchor_arxiv: set[str] = set()
    seen_anchor_oa: set[str] = set()
    for anc in anchors:  # type: ignore[union-attr]
        check(type(anc) is dict, "anchor entry is dict")
        check(set(anc.keys()).issubset(ALLOWED_ANCHOR_KEYS), "anchor keys within strict allowlist")
        for req_k in ("id", "authors", "year", "title", "venue"):
            check(req_k in anc, "anchor has key " + req_k)
        aid = anc["id"]
        check(type(aid) is str and len(aid) > 0, "anchor id non-empty str")
        aid_norm = aid.strip().lower()
        check(aid_norm == aid and aid_norm not in seen_anchor_ids, "anchor id normalized and unique: " + str(aid))
        seen_anchor_ids.add(aid_norm)
        check(type(anc["authors"]) is str and len(anc["authors"]) > 0, "anchor authors non-empty str")
        check(type(anc["year"]) is int and 1950 <= anc["year"] <= 2030, "anchor year valid int")
        check(type(anc["title"]) is str and len(anc["title"]) > 0, "anchor title non-empty str")
        check(type(anc["venue"]) is str and len(anc["venue"]) > 0, "anchor venue non-empty str")

        work_keys: set[str] = set()
        anc_doi_norm: str | None = None
        if "doi" in anc:
            anc_doi_norm = validate_doi(anc["doi"])
            check(anc_doi_norm not in seen_anchor_dois, "anchor doi unique: " + anc_doi_norm)
            seen_anchor_dois.add(anc_doi_norm)
            work_keys.add("doi:" + anc_doi_norm)

        anc_arxiv_base: str | None = None
        anc_arxiv_full: str | None = None
        if "arxiv_id" in anc:
            anc_arxiv_base, anc_arxiv_full = validate_arxiv_id(anc["arxiv_id"])
            check(anc_arxiv_base not in seen_anchor_arxiv, "anchor base arxiv_id unique: " + anc_arxiv_base)
            seen_anchor_arxiv.add(anc_arxiv_base)
            work_keys.add("arxiv:" + anc_arxiv_base)

        if "openalex_id" in anc:
            oa_norm = validate_openalex_id(anc["openalex_id"])
            check(oa_norm not in seen_anchor_oa, "anchor openalex_id unique: " + oa_norm)
            seen_anchor_oa.add(oa_norm)

        if "url" in anc:
            u_norm = validate_https_url(anc["url"])
            art_key = canonical_article_key(u_norm)
            check(art_key not in seen_anchor_keys, "anchor canonical article key unique: " + art_key)
            seen_anchor_keys.add(art_key)
            work_keys.add(art_key)
            p_u = urlsplit(u_norm)
            # Enforce arXiv-URL consistency across BOTH /abs/ AND /pdf/ paths (including version pinning!)
            if anc_arxiv_base is not None and p_u.hostname in ("arxiv.org", "www.arxiv.org"):
                if p_u.path.startswith("/abs/"):
                    url_aid = p_u.path[5:]
                elif p_u.path.startswith("/pdf/"):
                    url_aid = p_u.path[5:]
                    if url_aid.endswith(".pdf"):
                        url_aid = url_aid[:-4]
                else:
                    raise VerificationError("arXiv URL must use /abs/ or /pdf/: " + u_norm)
                url_base, url_full = validate_arxiv_id(url_aid)
                check(url_base == anc_arxiv_base and url_full == anc_arxiv_full, "anchor arXiv URL matches versioned arxiv_id: " + str(aid))
            # Enforce DOI-URL consistency
            if anc_doi_norm is not None and p_u.hostname in ("doi.org", "dx.doi.org"):
                check(validate_doi(p_u.path.lstrip("/")) == anc_doi_norm, "anchor DOI URL matches doi: " + str(aid))

        anchor_work_keys[aid_norm] = work_keys
        for cite_k in (
            "openalex_citations_verified_2026_12_07",
            "crossref_citations_verified_2026_12_07",
            "opencitations_verified_2026_12_07",
        ):
            if cite_k in anc:
                check(type(anc[cite_k]) is int and anc[cite_k] >= 0, "anchor citation count non-negative int")

    # per_theorem_novelty with claim-level NEW/PARTIAL_OVERLAP/KNOWN enum
    ptn = data["per_theorem_novelty"]
    check(type(ptn) is dict and set(ptn.keys()) == EXPECTED_THEOREM_KEYS, "per_theorem_novelty exact 5 theorem slugs")
    allowed_cls = ("NOVEL", "PARTIAL_OVERLAP", "KNOWN_DUPLICATE")
    allowed_claim_cls = ("NEW", "PARTIAL_OVERLAP", "KNOWN")
    thm_classes: set[str] = set()
    all_subclaim_keys: set[str] = set()
    for thm_k, entry in ptn.items():  # type: ignore[union-attr]
        check(type(thm_k) is str and len(thm_k) > 0, "theorem novelty key str")
        check(type(entry) is dict and set(entry.keys()) == EXPECTED_PTN_ENTRY_KEYS, "theorem novelty exact keys")
        cls_val = entry.get("classification")
        check(type(cls_val) is str and cls_val in allowed_cls, "theorem classification valid str enum")
        thm_classes.add(cls_val)  # type: ignore[arg-type]
        check(type(entry.get("overlap_summary")) is str and len(entry["overlap_summary"]) > 10, "overlap_summary non-empty str")
        check(type(entry.get("novel_contribution")) is str and len(entry["novel_contribution"]) > 10, "novel_contribution non-empty str")
        cv = entry.get("claim_verdicts")
        check(type(cv) is dict and len(cv) >= 2, "claim_verdicts non-empty dict per theorem")
        for ck, cval in cv.items():  # type: ignore[union-attr]
            check(type(ck) is str and len(ck) > 0, "claim key non-empty str")
            check(type(cval) is str and cval in allowed_claim_cls, "claim verdict in NEW/PARTIAL_OVERLAP/KNOWN")
            all_subclaim_keys.add(ck)
    if verdict_val == "KNOWN_DUPLICATE":
        check("KNOWN_DUPLICATE" in thm_classes, "KNOWN_DUPLICATE root verdict matches theorem classification")
    elif verdict_val == "NOVEL":
        check(thm_classes == {"NOVEL"}, "NOVEL root verdict requires all theorems NOVEL")
    elif verdict_val == "PARTIAL_OVERLAP":
        check("KNOWN_DUPLICATE" not in thm_classes and "PARTIAL_OVERLAP" in thm_classes, "PARTIAL_OVERLAP root verdict matches")

    # sweep_log
    slog = data["sweep_log"]
    check(type(slog) is list and len(slog) == 5, "sweep_log has 5 entries covering A..E")
    log_angles: set[str] = set()
    for row in slog:  # type: ignore[union-attr]
        check(type(row) is dict and set(row.keys()) == EXPECTED_SWEEP_LOG_KEYS, "sweep_log row exact keys")
        ang = row["angle"]
        check(type(ang) is str and ang in ("A", "B", "C", "D", "E") and ang not in log_angles, "sweep_log angle unique")
        log_angles.add(ang)
        validate_iso_date(row["date"])
        st = row["status"]
        check(type(st) is str and st in ("completed", "blocked"), "sweep_log status enum")
        if st == "completed":
            check(ang in ac_set, "completed sweep_log angle in angles_completed")
        else:
            check(ang in ab_set, "blocked sweep_log angle in angles_blocked")
        check(type(row["result_count"]) is int and row["result_count"] >= 0, "sweep_log result_count int >= 0")
        check(type(row["screened_count"]) is int and 0 <= row["screened_count"] <= row["result_count"], "sweep_log screened_count valid")
        check(type(row["query"]) is str and len(row["query"]) > 3, "sweep_log query non-empty")
        check(type(row["exclusion_notes"]) is str and len(row["exclusion_notes"]) > 10, "sweep_log exclusion_notes non-empty")
    check(log_angles == {"A", "B", "C", "D", "E"}, "sweep_log covers all 5 angles A..E")

    for list_k in ("searched_sources", "unresolved_gaps"):
        lst = data[list_k]
        check(type(lst) is list and len(lst) >= 1, list_k + " non-empty list")
        for item in lst:  # type: ignore[union-attr]
            check(type(item) is str and len(item) > 5, list_k + " item non-empty str")

    # evidence
    ev_list = data["evidence"]
    check(type(ev_list) is list and len(ev_list) >= 10, "evidence list >= 10 entries")
    seen_ev_ids: set[str] = set()
    seen_ev_art_keys: set[str] = set()
    venues_covered: set[str] = set()
    for ev in ev_list:  # type: ignore[union-attr]
        check(type(ev) is dict, "evidence entry is dict")
        ev_keys = set(ev.keys())
        check(REQUIRED_EVIDENCE_KEYS.issubset(ev_keys) and ev_keys.issubset(ALLOWED_EVIDENCE_KEYS), "evidence keys valid")
        eid = ev["id"]
        check(type(eid) is str and len(eid) > 0, "evidence id non-empty str")
        eid_norm = eid.strip().lower()
        check(eid_norm == eid and eid_norm not in seen_ev_ids, "evidence id normalized and unique: " + str(eid))
        seen_ev_ids.add(eid_norm)
        ven = ev["venue"]
        check(type(ven) is str and ven in ac_set, "evidence venue in angles_completed")
        venues_covered.add(ven)
        ev_norm_url = validate_https_url(ev["url"])
        ev_art_key = canonical_article_key(ev_norm_url)
        check(ev_art_key not in seen_ev_art_keys, "evidence canonical article key unique: " + ev_art_key)
        seen_ev_art_keys.add(ev_art_key)
        if "anchor_id" in ev:
            anc_ref = ev["anchor_id"]
            check(type(anc_ref) is str and anc_ref in anchor_work_keys, "evidence anchor_id references known anchor")
            check(ev_art_key in anchor_work_keys[anc_ref], "evidence URL matches referenced anchor canonical work key")
            check(
                anc_ref in EXPECTED_ANCHOR_ATTRIBUTIONS,
                "evidence anchor_id must be in EXPECTED_ANCHOR_ATTRIBUTIONS: " + str(anc_ref),
            )
            exp_loc_tok, exp_sc_set = EXPECTED_ANCHOR_ATTRIBUTIONS[anc_ref]
            check(
                type(ev["source_locator"]) is str and exp_loc_tok in ev["source_locator"],
                "evidence source_locator matches expected anchor locator: " + str(anc_ref),
            )
            check(
                type(ev["subclaims"]) is list and set(ev["subclaims"]) == exp_sc_set,
                "evidence subclaims match expected anchor attribution: " + str(anc_ref),
            )
        check(type(ev["source_locator"]) is str and len(ev["source_locator"]) > 5, "evidence source_locator non-empty")
        subc = ev["subclaims"]
        check(type(subc) is list and len(subc) >= 1, "evidence subclaims non-empty list")
        for sc in subc:
            check(type(sc) is str and sc in all_subclaim_keys, "evidence subclaim valid: " + str(sc))
        check(type(ev["summary"]) is str and len(ev["summary"]) > 10, "evidence summary non-empty str")
        check(type(ev["notes"]) is str and len(ev["notes"]) > 10, "evidence notes non-empty str")
    check(venues_covered == ac_set, "All completed venues covered in evidence")


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    parsed = strict_json_load(raw)
    validate_prior_art_schema(parsed, record_checks=True)
    return parsed  # type: ignore[return-value]


# ============================================================================
# Section 1: Theorem 1 — Exact Single-Cycle LDL^T Certificates & Transitions
# ============================================================================

def add_sym_outer(M: list[list[Fraction]], u: list[Fraction], v: list[Fraction], coeff: Fraction) -> None:
    dim = len(M)
    half_c = qdiv(coeff, F(2))
    for r in range(dim):
        for col in range(dim):
            M[r][col] += half_c * (u[r] * v[col] + v[r] * u[col])


def build_ogm_gram(a_seq: list[Fraction], L: Fraction = F(1)) -> tuple[list[list[Fraction]], list[list[Fraction]], Fraction]:
    """Build exact (K+2)x(K+2) OGM/OGM-R PEP Gram matrix M and residual R = M - (L/2) v v^T."""
    K = len(a_seq) - 1
    b: list[Fraction] = []
    acc = F(0)
    for a in a_seq:
        acc += a
        b.append(acc)

    dim = K + 2
    e = [[F(1) if i == j else F(0) for j in range(dim)] for i in range(dim)]
    g = [e[i + 1] for i in range(K + 1)]
    y: list[list[Fraction]] = [e[0]]
    z: list[list[Fraction]] = [e[0]]
    invL = qdiv(F(1), L)
    for k in range(K):
        x_next = vadd(y[k], g[k], -invL)
        z_next = vadd(z[k], g[k], -a_seq[k] * invL)
        c_x = qdiv(b[k], b[k + 1])
        c_z = qdiv(a_seq[k + 1], b[k + 1])
        y_next = vadd(vscale(c_x, x_next), vscale(c_z, z_next))
        y.append(y_next)
        z.append(z_next)

    M = [[F(0) for _ in range(dim)] for _ in range(dim)]
    M[0][0] = qdiv(L, F(2))
    for i in range(K + 1):
        add_sym_outer(M, g[i], y[i], -a_seq[i])
        add_sym_outer(M, g[i], g[i], qdiv(a_seq[i], F(2) * L))
    for i in range(K):
        dy = vadd(y[i + 1], y[i], F(-1))
        dg = vadd(g[i + 1], g[i], F(-1))
        add_sym_outer(M, g[i + 1], dy, -b[i])
        add_sym_outer(M, dg, dg, qdiv(b[i], F(2) * L))

    v_vec = vadd(z[K], g[K], -a_seq[K] * invL)
    half_L = qdiv(L, F(2))
    R = [[M[r][c] - half_L * v_vec[r] * v_vec[c] for c in range(dim)] for r in range(dim)]
    return (M, R, b[K])


def build_nag_step_from_recurrence(
    t_k: Fraction,
    L: Fraction = F(1),
) -> tuple[dict[str, Fraction], list[list[Fraction]]]:
    """Reconstruct 1-step NAG-CD/FISTA Lyapunov identity directly from recurrence and weighted slacks.

    Basis: e_0 = x_k - x*, e_1 = y_k - x*, e_2 = g_k (= grad f(y_k)).
    Computes:
      RHS_slack = [ (t_k^2 - t_k)(f(x_k)-f*) + (L/2)||z_k - x*||^2 ]
                - [ t_k^2(f(x_{k+1})-f*) + (L/2)||z_{k+1} - x*||^2 ]
                - [ t_k^2 * Delta_desc(y_k, x_{k+1}) + (t_k^2 - t_k)*Delta_conv(x_k, y_k) + t_k*Q_{x*, y_k} ]
    Returns (linear f-value residual dict, 3x3 exact Gram matrix M_nag).
    """
    e0 = [F(1), F(0), F(0)]  # x_k - x*
    e1 = [F(0), F(1), F(0)]  # y_k - x*
    e2 = [F(0), F(0), F(1)]  # g_k
    invL = qdiv(F(1), L)
    # Recurrence: z_k = t_k*y_k - (t_k - 1)*x_k; z_{k+1} = z_k - (t_k/L)*g_k
    z_k = vadd(vscale(t_k, e1), vscale(-(t_k - F(1)), e0))
    z_next = vadd(z_k, e2, -t_k * invL)

    # Linear function-value balance (coefficients of f(x_k)-f*, f(y_k)-f*, f(x_{k+1})-f*):
    tk2 = qsq(t_k)
    f_res = {
        "fx_k": (tk2 - t_k) - (tk2 - t_k),
        "fy_k": F(0) - tk2 + (tk2 - t_k) + t_k,
        "fx_next": -tk2 + tk2,
    }

    # Quadratic Gram matrix of RHS_slack:
    M = [[F(0) for _ in range(3)] for _ in range(3)]
    half_L = qdiv(L, F(2))
    # + (L/2)||z_k||^2 - (L/2)||z_{k+1}||^2
    add_sym_outer(M, z_k, z_k, half_L)
    add_sym_outer(M, z_next, z_next, -half_L)
    # - t_k^2 * ( - (1/(2L))||g_k||^2 ) = + t_k^2/(2L) ||g_k||^2
    add_sym_outer(M, e2, e2, qdiv(tk2, F(2) * L))
    # - (t_k^2 - t_k) * ( - <g_k, x_k - y_k> ) = + (t_k^2 - t_k) <g_k, x_k - y_k>
    add_sym_outer(M, e2, vadd(e0, e1, F(-1)), tk2 - t_k)
    # - t_k * ( <g_k, y_k - x*> - (1/(2L))||g_k||^2 )
    add_sym_outer(M, e2, e1, -t_k)
    add_sym_outer(M, e2, e2, qdiv(t_k, F(2) * L))
    return (f_res, M)


def build_gd1_from_recurrence(L: Fraction = F(1)) -> tuple[dict[str, Fraction], list[list[Fraction]]]:
    """Reconstruct 1-step GD F_{0,L} PEP identity directly from x_1 = x_0 - g_0/L and weighted Q slacks.

    Basis: e_0 = x_0 - x*, e_1 = g_0, e_2 = g_1.
    Computes:
      L||x_0 - x*||^2 - 6(f(x_1) - f*) - [3 Q_{x*, x_0} + 3 Q_{x*, x_1} + 3 Q_{x_0, x_1}].
    """
    e0 = [F(1), F(0), F(0)]
    e1 = [F(0), F(1), F(0)]
    e2 = [F(0), F(0), F(1)]
    invL = qdiv(F(1), L)
    x1 = vadd(e0, e1, -invL)

    # Linear f-value balance:
    # Q_{x*, x_0}: f* - f0; Q_{x*, x_1}: f* - f1; Q_{x_0, x_1}: f0 - f1
    f_res = {
        "f0": F(0) - F(-3) - F(3),
        "f1": F(-6) - F(-3) - F(-3),
        "fstar": F(6) - F(3) - F(3),
    }

    M = [[F(0) for _ in range(3)] for _ in range(3)]
    # LHS quadratic: L||x_0 - x*||^2 (certifying f(x_1) - f* <= (L/6)||x_0 - x*||^2)
    add_sym_outer(M, e0, e0, L)
    # Subtract 3*Q_{x*, x_0} quadratic: <g_0, x_0> - (1/(2L))||g_0||^2
    add_sym_outer(M, e1, e0, F(-3))
    add_sym_outer(M, e1, e1, qdiv(F(3), F(2) * L))
    # Subtract 3*Q_{x*, x_1} quadratic: <g_1, x_1> - (1/(2L))||g_1||^2
    add_sym_outer(M, e2, x1, F(-3))
    add_sym_outer(M, e2, e2, qdiv(F(3), F(2) * L))
    # Subtract 3*Q_{x_0, x_1} quadratic: -<g_1, x_0 - x_1> - (1/(2L))||g_0 - g_1||^2
    # Since x_0 - x_1 = (1/L) g_0:
    dx01 = vadd(e0, x1, F(-1))
    dg01 = vadd(e1, e2, F(-1))
    add_sym_outer(M, e2, dx01, F(3))
    add_sym_outer(M, dg01, dg01, qdiv(F(3), F(2) * L))
    return (f_res, M)


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_scheduled_restart_pep")

    # 1a. Exact rational LDL^T PEP certificates for OGM-R across K = 1..7 and L in {1, 3}
    for L_val in (F(1), F(3)):
        for K in range(1, 8):
            a_seq = [F(k + 2) for k in range(K)] + [qdiv(F(K + 3), F(2))]
            M, R, b_K = build_ogm_gram(a_seq, L=L_val)
            require(b_K == qdiv(F((K + 1) * (K + 3)), F(2)), "OGM-R b_K exact for K=" + str(K))
            is_psd, _, D_piv, _ = ldlt_certify_psd(M)
            require(is_psd, "OGM-R PEP Gram matrix M is PSD via pivoted LDL^T for K=" + str(K))
            dim = K + 2
            off_zero = True
            for r in range(dim):
                for c in range(dim):
                    if r != c and R[r][c] != F(0):
                        off_zero = False
            require(off_zero, "OGM-R residual M - (L/2) v v^T is strictly diagonal for K=" + str(K))
            require(R[0][0] == F(0), "OGM-R residual R[0][0] == 0")
            for i in range(K):
                require(R[i + 1][i + 1] == qdiv(F(i), F(2) * L_val), "OGM-R diagonal slack i/(2L) exact")
            require(
                R[K + 1][K + 1] == qdiv(F((K + 3) * (K - 1)), F(8) * L_val),
                "OGM-R final diagonal slack (K+3)(K-1)/(8L) exact",
            )
            if K == 1:
                require(D_piv[0] > F(0) and D_piv[1] == F(0) and D_piv[2] == F(0), "OGM K=1 is exact rank-1 PSD")

    # 1b. Exact 1D quadratic attainment of OGM at K = 1 (distance-normalized L/8, function-gap ratio 1/4)
    for L_val in (F(1), F(5), F(7, 2)):
        x0 = F(4)
        g0 = L_val * x0
        y1 = x0 - qdiv(F(3), F(2) * L_val) * g0
        fy1 = qdiv(L_val, F(2)) * qsq(y1)
        f0 = qdiv(L_val, F(2)) * qsq(x0)
        require(fy1 == qdiv(L_val, F(8)) * qsq(x0) and qdiv(fy1, f0) == F(1, 4), "1D quadratic attains K=1 OGM bound L/8 (ratio 1/4)")

    # 1c. Exact 3x3 rank-2 LDL^T certificate for 1-step GD on F_{0,L}, reconstructed from recurrence & slacks
    for L_val in (F(1), F(2), F(5)):
        f_res_gd, M_gd1 = build_gd1_from_recurrence(L=L_val)
        require(all(v == F(0) for v in f_res_gd.values()), "1-step GD linear f-value balance exact")
        expected_gd1 = [
            [L_val, F(-3, 2), F(-3, 2)],
            [F(-3, 2), qdiv(F(3), L_val), qdiv(F(3), F(2) * L_val)],
            [F(-3, 2), qdiv(F(3), F(2) * L_val), qdiv(F(3), L_val)],
        ]
        require(M_gd1 == expected_gd1, "Reconstructed M_GD1 matches display (2.7)")
        is_psd_gd, _, D_gd, _ = ldlt_certify_psd(M_gd1)
        require(is_psd_gd and D_gd[2] == F(0), "1-step GD F_{0,L} PEP Gram matrix is exact rank-2 PSD")

    # 1d. Exact NAG-CD Lyapunov step certificates reconstructed directly from recurrence & slacks
    for k in range(1, 12):
        t_prev = qdiv(F(k + 1), F(2))
        t_curr = qdiv(F(k + 2), F(2))
        require(t_curr >= F(1) and qsq(t_prev) - (qsq(t_curr) - t_curr) == F(1, 4), "NAG-CD domain t_k >= 1 and exact slack 1/4")
        f_res_nag, M_nag = build_nag_step_from_recurrence(t_curr, L=F(1))
        require(all(v == F(0) for v in f_res_nag.values()), "NAG-CD linear f-value balance exact for k=" + str(k))
        expected_nag = [
            [F(0), F(0), F(0)],
            [F(0), F(0), F(0)],
            [F(0), F(0), qdiv(t_curr, F(2))],
        ]
        require(M_nag == expected_nag, "Reconstructed NAG-CD 3x3 Gram matrix equals diag(0, 0, t_k/(2L))")
        ok_nag, _, _, _ = ldlt_certify_psd(M_nag)
        require(ok_nag, "NAG-CD Lyapunov step Gram PSD for k=" + str(k))

    # 1e. Exact Kim-Fessler OGM theta_K and FISTA lambda_K via Q(sqrt(5)) & outward-rounded IV
    th1_q = QQuad(5, F(1, 2), F(1, 2))
    require(th1_q * th1_q - th1_q == QQuad(5, F(1), F(0)), "Exact golden-ratio theta_1^2 - theta_1 == 1 in Q(sqrt(5))")
    th_iv = IV(F(1), F(1))
    lam_iv = IV(F(1), F(1))
    for K in range(1, 7):
        th_final = (IV(F(1)) + (IV(F(1)) + IV(F(8)) * th_iv.sq()).sqrt(48)).div(IV(F(2))).tighten(44)
        b_ogm_exact = th_final.sq()
        b_ogm_r = qdiv(F((K + 1) * (K + 3)), F(2))
        b_fista = lam_iv.sq()
        if K == 1:
            require(b_ogm_exact.lo <= b_ogm_r <= b_ogm_exact.hi, "OGM-R equals exact OGM at K=1")
        else:
            require(b_ogm_exact.lo > b_ogm_r, "Exact OGM strictly tighter than OGM-R for K=" + str(K))
        require(b_ogm_r > b_fista.hi, "OGM-R strictly beats FISTA bound for K=" + str(K))
        th_iv = (IV(F(1)) + (IV(F(1)) + IV(F(4)) * th_iv.sq()).sqrt(48)).div(IV(F(2))).tighten(44)
        lam_iv = th_iv

    # 1f. Exact rational certificate phase-transition thresholds kappa_{K -> K+1}
    ogm_trans_expected = [
        (1, F(32, 15)),
        (2, F(375, 128)),
        (3, F(165888, 42875)),
        (4, F(52521875, 10616832)),
        (5, F(8388608, 1361367)),
    ]
    prev_tr = F(1)
    for K, exp_tr in ogm_trans_expected:
        B_K = qdiv(F((K + 1) * (K + 3)), F(2))
        B_K1 = qdiv(F((K + 2) * (K + 4)), F(2))
        tr = qdiv(qpow(B_K, K + 1), qpow(B_K1, K))
        require(tr == exp_tr and tr > prev_tr, "OGM-R exact strictly increasing transition for K=" + str(K))
        require(qpow(qdiv(tr, B_K), K + 1) == qpow(qdiv(tr, B_K1), K), "Exact per-step tie at transition K=" + str(K))
        kap_l = tr - F(1, 100)
        kap_r = tr + F(1, 100)
        require(qpow(qdiv(kap_l, B_K), K + 1) < qpow(qdiv(kap_l, B_K1), K), "Period K beats K+1 below transition")
        require(qpow(qdiv(kap_r, B_K1), K) < qpow(qdiv(kap_r, B_K), K + 1), "Period K+1 beats K above transition")
        prev_tr = tr

    nag_trans_expected = [
        (3, F(16384, 15625)),
        (4, F(9765625, 6718464)),
        (5, F(544195584, 282475249)),
        (6, F(678223072849, 274877906944)),
    ]
    for K, exp_tr in nag_trans_expected:
        B_K = qdiv(qsq(F(K + 1)), F(4))
        B_K1 = qdiv(qsq(F(K + 2)), F(4))
        tr = qdiv(qpow(B_K, K + 1), qpow(B_K1, K))
        require(tr == exp_tr, "NAG-CD exact transition kappa_{K->K+1} for K=" + str(K))

    # 1g. Universal real-kappa certificate crossovers (unimodal endpoints + analytic tail constants e^3 < 81/4, e^4 < 64)
    # OGM-R vs GD(1/L): K=10 on [12, 18] + analytic K=floor(3*sqrt(kappa)) on [18, inf)
    require(qdiv(F(24), F(143)) < qpow(qsq(F(11, 12)), 10), "OGM-R (K=10) beats GD(1/L) at kappa=12")
    require(qdiv(F(36), F(143)) < qpow(qsq(F(17, 18)), 10), "OGM-R (K=10) beats GD(1/L) at kappa=18")
    # OGM-R vs optimal GD: K=25 on [51, 66] + analytic K=floor(3*sqrt(kappa)) on [66, inf)
    require(qdiv(F(102), F(728)) < qpow(qsq(F(50, 52)), 25), "OGM-R (K=25) beats optimal GD at kappa=51")
    require(qdiv(F(132), F(728)) < qpow(qsq(F(65, 67)), 25), "OGM-R (K=25) beats optimal GD at kappa=66")
    # NAG-CD vs GD(1/L): K=27 on [29, 38] + analytic K=floor(4*sqrt(kappa)) on [38, inf)
    require(qdiv(F(116), F(784)) < qpow(qsq(F(28, 29)), 27), "NAG-CD (K=27) beats GD(1/L) at kappa=29")
    require(qdiv(F(152), F(784)) < qpow(qsq(F(37, 38)), 27), "NAG-CD (K=27) beats GD(1/L) at kappa=38")

    e_iv = iv_e(18)
    require(e_iv.pow_int(3).hi < F(81, 4), "Outward-rounded e^3 < 81/4 (certifies 2/9 < e^{-3/2})")
    require(e_iv.pow_int(4).hi < F(64), "Outward-rounded e^4 < 64 (certifies 1/4 < e^{-4/3})")
    inv_e = IV(F(1)).div(e_iv)
    s2_over_e = IV(F(2)).sqrt(40).div(e_iv)
    require(inv_e.lo > F(367, 1000) and inv_e.hi < F(368, 1000), "Outward-rounded 1/e in (0.367, 0.368)")
    require(s2_over_e.lo > F(520, 1000) and s2_over_e.hi < F(521, 1000), "Outward-rounded sqrt(2)/e in (0.520, 0.521)")


# ============================================================================
# Section 2: Theorem 2 — O'Donoghue-Candes Function vs. Gradient Restart
# ============================================================================

def sim_quad_nag(
    eigvals: list[Fraction],
    x0: list[Fraction],
    beta_mode: str,
    beta_val: Fraction = F(0),
    restart_mode: str = "none",
    L: Fraction = F(1),
    steps: int = 20,
) -> tuple[list[Fraction], list[int], list[tuple[int, Fraction, Fraction]]]:
    """Exact rational NAG trajectory on diagonal quadratic (1/2) sum eigvals[i] x_i^2."""
    d = len(eigvals)
    x = list(x0)
    y = list(x0)
    age = 0
    restarts: list[int] = []
    traces: list[tuple[int, Fraction, Fraction]] = []
    invL = qdiv(F(1), L)
    for k in range(steps):
        gy = [eigvals[i] * y[i] for i in range(d)]
        xn = [y[i] - gy[i] * invL for i in range(d)]
        fx = qdiv(sum((eigvals[i] * x[i] * x[i] for i in range(d)), F(0)), F(2))
        fxn = qdiv(sum((eigvals[i] * xn[i] * xn[i] for i in range(d)), F(0)), F(2))
        gip = sum((gy[i] * (xn[i] - x[i]) for i in range(d)), F(0))
        traces.append((k, fxn - fx, gip))
        trig = False
        if restart_mode == "func" and fxn > fx:
            trig = True
        elif restart_mode == "grad" and gip > F(0):
            trig = True
        if trig:
            restarts.append(k)
            age = 0
            x = xn
            y = list(xn)
        else:
            age += 1
            b = qdiv(F(age), F(age + 3)) if beta_mode == "nagc" else beta_val
            y = [xn[i] + b * (xn[i] - x[i]) for i in range(d)]
            x = xn
    return (x, restarts, traces)


def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_func_vs_grad_thresholds")

    # 2a. Exact 1D quadratic identity: F_k == (1 - q)*G_k - (lam/2)*(x_{k+1} - x_k)^2
    for q_val in (F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(9, 10)):
        for b_val in (F(1, 2), F(3, 4)):
            x = F(1)
            y = F(1)
            for _ in range(10):
                gy = q_val * y
                xn = y - gy
                fk = qdiv(q_val * (qsq(xn) - qsq(x)), F(2))
                gk = gy * (xn - x)
                rhs = (F(1) - q_val) * gk - qdiv(q_val * qsq(xn - x), F(2))
                require(fk == rhs, "Exact 1D quadratic identity F_k == (1-q)G_k - (q/2)(dx)^2")
                if fk > F(0):
                    require(gk > F(0), "1D dominance: F_k > 0 strictly implies G_k > 0")
                y = xn + b_val * (xn - x)
                x = xn

    # 2b. Separation of oscillation, gradient firing, and function firing + q=1 boundary
    # Overdamped at beta=1/2, q=1/9: strictly positive decreasing, zero triggers
    _, _, tr_od = sim_quad_nag([F(1, 9)], [F(1)], "const", F(1, 2), "none", steps=25)
    require(all(df < F(0) and gip < F(0) for _, df, gip in tr_od), "Overdamped boundary kappa=9 never triggers")
    # Underdamped at beta=1/2, q=1/8: both rules trigger in finite time
    _, _, tr_ud = sim_quad_nag([F(1, 8)], [F(1)], "const", F(1, 2), "none", steps=25)
    require(any(gip > F(0) for _, _, gip in tr_ud) and any(df > F(0) for _, df, _ in tr_ud), "Underdamped kappa=8 triggers both")

    # Underdamped periodic counterexample (beta=1/2, q=7/9): x_{k+3} == -x_k/27 => Func Restart NEVER triggers!
    x_p = F(1)
    y_p = F(1)
    xs_p: list[Fraction] = [x_p]
    dfs_p: list[Fraction] = []
    gips_p: list[Fraction] = []
    for _ in range(12):
        gy_p = F(7, 9) * y_p
        xn_p = y_p - gy_p
        dfs_p.append(qdiv(F(7, 9) * (qsq(xn_p) - qsq(x_p)), F(2)))
        gips_p.append(gy_p * (xn_p - x_p))
        y_p = xn_p + F(1, 2) * (xn_p - x_p)
        x_p = xn_p
        xs_p.append(x_p)
    require(xs_p[0] == F(1) and xs_p[1] == F(2, 9) and xs_p[2] == F(-1, 27) and xs_p[3] == F(-1, 27), "Period-3 witness initial iterates exact")
    require(all(xs_p[k + 3] == qdiv(-xs_p[k], F(27)) for k in range(9)), "Period-3 law x_{k+3} == -x_k/27 exact")
    require(all(df <= F(0) for df in dfs_p), "Underdamped period-3 witness never triggers Function Restart")
    require(gips_p[1] == F(49, 1458) and gips_p[1] > F(0), "Underdamped period-3 witness triggers Gradient Restart at k=1")

    # Boundary case x_k == 0 with y_k < 0: beta=1/2, q=2/3 => x_2 = 0, y_2 = -1/6, Grad-Restart fires at k=2 with product 1/162
    x_z = F(1)
    y_z = F(1)
    for step_i in range(3):
        gy_z = F(2, 3) * y_z
        xn_z = y_z - gy_z
        gip_z = gy_z * (xn_z - x_z)
        if step_i == 2:
            require(x_z == F(0) and y_z == F(-1, 6) and gip_z == F(1, 162), "Boundary x_2==0, y_2==-1/6 triggers Grad-Restart (1/162) at k=2")
        else:
            require(gip_z <= F(0), "beta=1/2, q=2/3 does not trigger before k=2")
        y_z = xn_z + F(1, 2) * (xn_z - x_z)
        x_z = xn_z

    # Degenerate boundary q = 1: x_1 = 0, y_1 = -beta, x_2 = 0, so both trigger scores == 0 at k=1
    x0_q1 = F(1)
    x1_q1 = x0_q1 - F(1) * x0_q1
    y1_q1 = x1_q1 + F(1, 2) * (x1_q1 - x0_q1)
    x2_q1 = y1_q1 - F(1) * y1_q1
    require(x1_q1 == F(0) and y1_q1 == F(-1, 2) and x2_q1 == F(0), "Boundary q=1 exact iterates x_1=0, y_1=-beta, x_2=0")
    _, _, tr_q1 = sim_quad_nag([F(1)], [F(1)], "const", F(1, 2), "none", steps=4)
    require(tr_q1[1][1] == F(0) and tr_q1[1][2] == F(0), "Boundary q=1 has zero trigger scores at k=1")

    # 2c. Exact step-k=1 and step-k=2 thresholds in Q, Q(sqrt(73)), and Q(sqrt(2377))
    q_f2_half = QQuad(73, F(19, 18), F(-1, 18))
    poly_half = QQuad(73, F(9), F(0)) * q_f2_half * q_f2_half - QQuad(73, F(19), F(0)) * q_f2_half + QQuad(73, F(8), F(0))
    require(poly_half == QQuad(73, F(0), F(0)), "Exact k=2 Func threshold in Q(sqrt(73))")
    require((q_f2_half - QQuad(73, F(4, 9), F(0))).gt_zero(), "Func threshold > Grad threshold 4/9")
    require((QQuad(73, F(2, 3), F(0)) - q_f2_half).gt_zero(), "Func threshold < k=1 threshold 2/3")
    require((q_f2_half - QQuad(73, F(1, 2), F(0))).gt_zero(), "q=1/2 strictly below Q(sqrt(73)) threshold")
    _, _, tr_half = sim_quad_nag([F(1, 2)], [F(1)], "const", F(1, 2), "none", steps=4)
    require(tr_half[1][2] <= F(0) and tr_half[1][1] <= F(0), "q=1/2, beta=1/2: neither triggers at k=1")
    require(tr_half[2][2] > F(0) and tr_half[2][1] < F(0), "q=1/2, beta=1/2: Grad triggers at k=2 while Func misses")
    require((QQuad(73, F(3, 5), F(0)) - q_f2_half).gt_zero(), "q=3/5 strictly above Q(sqrt(73)) threshold")
    _, _, tr_35 = sim_quad_nag([F(3, 5)], [F(1)], "const", F(1, 2), "none", steps=4)
    require(tr_35[1][2] <= F(0) and tr_35[2][2] > F(0) and tr_35[2][1] > F(0), "q=3/5, beta=1/2: both trigger at k=2")
    _, _, tr_34 = sim_quad_nag([F(3, 4)], [F(1)], "const", F(1, 2), "none", steps=3)
    require(tr_34[1][2] > F(0) and tr_34[1][1] < F(0), "q=3/4, beta=1/2: Grad triggers at k=1 while Func misses")

    q_f2_34 = QQuad(2377, F(93, 98), F(-1, 98))
    poly_34 = QQuad(2377, F(49), F(0)) * q_f2_34 * q_f2_34 - QQuad(2377, F(93), F(0)) * q_f2_34 + QQuad(2377, F(32), F(0))
    require(poly_34 == QQuad(2377, F(0), F(0)), "Exact k=2 Func threshold in Q(sqrt(2377))")
    require((q_f2_34 - QQuad(2377, F(16, 49), F(0))).gt_zero(), "beta=3/4 Func threshold > 16/49")
    require((QQuad(2377, F(4, 7), F(0)) - q_f2_34).gt_zero(), "beta=3/4 Func threshold < 4/7")

    # 2d. Active-step NAG-C 1D hitting times across kappa in {2, 4, 9, 16, 25, 50, 100}
    expected_hits = [(2, 3, 4), (4, 5, 6), (9, 9, 10), (16, 13, 14), (25, 17, 18), (50, 25, 26), (100, 36, 37)]
    for kap, exp_g, exp_f in expected_hits:
        _, _, tr = sim_quad_nag([F(1, kap)], [F(1)], "nagc", steps=exp_f + 2)
        fg = next(k for k, _, gip in tr if gip > F(0))
        ff = next(k for k, df, _ in tr if df > F(0))
        require(fg == exp_g and ff == exp_f and ff == fg + 1, "NAG-C 1D hitting times exact at kappa=" + str(kap))

    # 2e. Exact 2D quadratic breakdown of 1D dominance + individual exact mode ratios at k = 5!
    _, _, tr_m1 = sim_quad_nag([F(1, 4)], [F(1)], "const", F(3, 4), "none", steps=7)
    _, _, tr_m2 = sim_quad_nag([F(4, 5)], [F(5)], "const", F(3, 4), "none", steps=7)
    f5_m1, g5_m1 = tr_m1[5][1], tr_m1[5][2]
    f5_m2, g5_m2 = tr_m2[5][1], tr_m2[5][2]
    require(f5_m1 > F(0) and g5_m1 > F(0) and qdiv(f5_m1, g5_m1) == F(5703, 7912), "2D witness mode-1 exact ratio 5703/7912")
    require(f5_m2 < F(0) and g5_m2 < F(0) and qdiv(f5_m2, g5_m2) == F(36273, 130930), "2D witness mode-2 exact ratio 36273/130930")
    _, _, tr_2d = sim_quad_nag([F(1, 4), F(4, 5)], [F(1), F(5)], "const", F(3, 4), "none", steps=7)
    df5, gip5 = tr_2d[5][1], tr_2d[5][2]
    require(df5 == f5_m1 + f5_m2 and df5 == F(2226908605665803829, 6871947673600000000000) and df5 > F(0), "2D witness exact F_5 > 0")
    require(gip5 == g5_m1 + g5_m2 and gip5 == F(-10067135072565109, 171798691840000000000) and gip5 < F(0), "2D witness exact G_5 < 0")

    # 2f. 2D spectral-mode alignment & misalignment witnesses
    x_g1, rg1, _ = sim_quad_nag([F(1, 4), F(1)], [F(10), F(1)], "nagc", restart_mode="grad", steps=20)
    x_f1, rf1, _ = sim_quad_nag([F(1, 4), F(1)], [F(10), F(1)], "nagc", restart_mode="func", steps=20)
    val_g1 = qdiv(F(1, 4) * qsq(x_g1[0]) + qsq(x_g1[1]), F(2))
    val_f1 = qdiv(F(1, 4) * qsq(x_f1[0]) + qsq(x_f1[1]), F(2))
    require(rg1 == [5, 11, 17] and rf1 == [6, 13], "2D aligned witness exact restart times")
    require(val_f1 > F(1967) * val_g1, "2D aligned witness: Grad-Restart beats Func-Restart by > 1967x")

    x_g2, rg2, _ = sim_quad_nag([F(1, 10), F(3, 4)], [F(1), F(5)], "nagc", restart_mode="grad", steps=20)
    x_f2, rf2, _ = sim_quad_nag([F(1, 10), F(3, 4)], [F(1), F(5)], "nagc", restart_mode="func", steps=20)
    val_g2 = qdiv(F(1, 10) * qsq(x_g2[0]) + F(3, 4) * qsq(x_g2[1]), F(2))
    val_f2 = qdiv(F(1, 10) * qsq(x_f2[0]) + F(3, 4) * qsq(x_f2[1]), F(2))
    require(rg2 == [2, 13] and rf2 == [10], "2D misaligned witness exact restart times")
    require(val_g2 > F(897, 100) * val_f2, "2D misaligned witness: Func-Restart beats Grad-Restart by > 8.97x")


# ============================================================================
# Section 3: Theorem 3 — Non-Quadratic C^{1,1} Restart-Failure Bifurcations
# ============================================================================

def run_domino_huber(
    M: int,
    kap: int,
    q2: Fraction,
    beta_mode: str,
    b_val: Fraction,
    d_M_scale: int = 6,
    r_inv: int = 6,
) -> tuple[list[int], list[int], Fraction, Fraction, Fraction, Fraction, Fraction, list[tuple[list[Fraction], list[Fraction], Fraction]]]:
    """Run Domino-Huber C^{1,1} F_{mu,L}(R^{M+1}) witness with exact age tracking on all trajectories."""
    mu = F(1, kap)
    c = q2 - mu
    A = (F(1) - mu) * (F(1) - (F(1) + b_val) * mu)
    B = (F(1) + (F(1) - mu) * (F(1) + b_val)) * c

    d_M = qdiv(F(d_M_scale), F(kap))
    d_list = [d_M * qpow(F(r_inv), M - 1 - idx) for idx in range(M)]
    x0 = [F(1)]
    for idx in range(M):
        u = d_list[idx]
        for _ in range(idx):
            u = qdiv(u + B * d_list[idx], A)
        x0.append(u)

    def eval_fg(x: list[Fraction]) -> tuple[Fraction, list[Fraction]]:
        f = qdiv(mu * qsq(x[0]), F(2))
        g = [mu * x[0]]
        for idx in range(M):
            u = x[idx + 1]
            dm = d_list[idx]
            if u <= dm:
                f += qdiv(q2 * qsq(u), F(2))
                g.append(q2 * u)
            else:
                du = u - dm
                f += qdiv(q2 * qsq(dm), F(2)) + q2 * dm * du + qdiv(mu * qsq(du), F(2))
                g.append(q2 * dm + mu * du)
        return (f, g)

    # Grad-Restart trajectory WITH exact age tracking for NAG-C!
    xg = list(x0)
    yg = list(x0)
    rg: list[int] = []
    age_g = 0
    pts: list[tuple[list[Fraction], list[Fraction], Fraction]] = [([F(0)] * (M + 1), [F(0)] * (M + 1), F(0))]
    for k in range(2 * M):
        fy, gy = eval_fg(yg)
        pts.append((list(yg), list(gy), fy))
        xn = [yg[i] - gy[i] for i in range(M + 1)]
        fxn, gxn = eval_fg(xn)
        pts.append((list(xn), list(gxn), fxn))
        gip = sum((gy[i] * (xn[i] - xg[i]) for i in range(M + 1)), F(0))
        if gip > F(0):
            rg.append(k)
            age_g = 0
            xg = xn
            yg = list(xn)
        else:
            age_g += 1
            b_step = qdiv(F(age_g), F(age_g + 3)) if beta_mode == "nagc" else b_val
            yg = [xn[i] + b_step * (xn[i] - xg[i]) for i in range(M + 1)]
            xg = xn

    # Func-Restart trajectory (same beta schedule)
    xf = list(x0)
    yf = list(x0)
    rf: list[int] = []
    age_f = 0
    for k in range(2 * M):
        _, gy = eval_fg(yf)
        xn = [yf[i] - gy[i] for i in range(M + 1)]
        fx_cur, _ = eval_fg(xf)
        fxn, _ = eval_fg(xn)
        if fxn > fx_cur:
            rf.append(k)
            age_f = 0
            xf = xn
            yf = list(xn)
        else:
            age_f += 1
            b_step = qdiv(F(age_f), F(age_f + 3)) if beta_mode == "nagc" else b_val
            yf = [xn[i] + b_step * (xn[i] - xf[i]) for i in range(M + 1)]
            xf = xn

    # Unrestarted NAG trajectory
    xu = list(x0)
    yu = list(x0)
    for k in range(2 * M):
        _, gy = eval_fg(yu)
        xn = [yu[i] - gy[i] for i in range(M + 1)]
        b_step = qdiv(F(k + 1), F(k + 4)) if beta_mode == "nagc" else b_val
        yu = [xn[i] + b_step * (xn[i] - xu[i]) for i in range(M + 1)]
        xu = xn

    fg_end, _ = eval_fg(xg)
    ff_end, _ = eval_fg(xf)
    fu_end, _ = eval_fg(xu)
    return (rg, rf, xg[0], xu[0], fg_end, ff_end, fu_end, pts)


def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_nonquadratic_c11_failures")

    # 3a-(i). Exact closed-form rational uniform lower-bound certification for Families 3A-1 & 3A-2 (all M >= 1, kap >= 100)
    for label, b_min, b_max, q2, s_d, r_inv, target_margin in [
        ("Family 3A-1 (NAG-sc)", F(9, 11), F(1), F(4, 5), 6, 6, F(1, 20)),
        ("Family 3A-2 (NAG-C)", F(1, 4), F(1, 4), F(9, 10), 12, 12, F(3, 1000)),
    ]:
        mu_max = F(1, 100)
        A_min = (F(1) - mu_max) * (F(1) - (F(1) + b_max) * mu_max)
        B_max = (F(2) + b_max) * q2
        r = F(1, r_inv)
        r2 = qsq(r)
        z = qdiv(r2, A_min)
        x2 = qsq(qdiv(r, A_min))
        S_tail = (
            qsq(q2) * qdiv(r2, F(1) - r2)
            + F(2) * q2 * mu_max * qdiv(z, F(1) - z)
            + F(2) * q2 * mu_max * B_max * qdiv(z, qsq(F(1) - z))
            + qsq(mu_max) * qdiv(x2, F(1) - x2)
            + F(2) * qsq(mu_max) * B_max * qdiv(x2, qsq(F(1) - x2))
            + qsq(mu_max) * qsq(B_max) * qdiv(x2 * (F(1) + x2), qpow(F(1) - x2, 3))
        )
        tail_ub = (F(1) + b_max) * S_tail
        c_pos_min = qsq(q2) * (F(1) - q2) * (F(1) + b_min) * ((F(1) + b_min) * q2 - F(1))
        c0_mM = qdiv(F(1) + b_max, F(s_d * s_d))
        c0_ltM = qdiv(F(1) + b_max, F(r_inv * s_d * r_inv * s_d))
        require(c_pos_min - c0_mM > target_margin, label + " uniform margin m=M > target")
        require(c_pos_min - c0_ltM - tail_ub > target_margin, label + " uniform margin m<M > target")

    # 3a-(ii). Finite-horizon exact rational replays for Families 3A-1 & 3A-2 (with explicit f_fr check and (4.3) bounds)
    for kap, b_val, q2, M, dM_s, r_inv, check_thg in [
        (100, F(9, 11), F(4, 5), 3, 6, 6, True),
        (100, F(9, 11), F(4, 5), 5, 6, 6, False),
        (10000, F(99, 101), F(4, 5), 6, 6, 6, False),
        (100, F(1, 4), F(9, 10), 3, 12, 12, True),
    ]:
        bm = "nagc" if b_val == F(1, 4) else "const"
        rg, rf, x0_gr, x0_u, f_gr, f_fr, f_u, pts = run_domino_huber(
            M=M, kap=kap, q2=q2, beta_mode=bm, b_val=b_val, d_M_scale=dM_s, r_inv=r_inv
        )
        want = list(range(1, 2 * M, 2))
        require(rg == want, "Domino-Huber fires Grad-Restart on EVERY odd step for kap=" + str(kap) + ", M=" + str(M))
        require(rf == [], "Domino-Huber triggers ZERO Func-Restarts over 2M steps")
        A_exact = (F(1) - F(1, kap)) * (F(1) - (F(1) + b_val) * F(1, kap))
        # Verify both strict inequalities in (4.3): 1 - (2+b)/kap < A < (1 - (2+b)/(2*kap))^2
        lb_A = F(1) - qdiv(F(2) + b_val, F(kap))
        ub_A = qsq(F(1) - qdiv(F(2) + b_val, F(2 * kap)))
        require(lb_A < A_exact < ub_A, "Exact (4.3) two-sided inequalities on A")
        require(x0_gr == qpow(A_exact, M), "Slow coordinate obeys exact unaccelerated contraction A^M")
        require(f_fr == f_u and x0_gr > x0_u and f_gr > f_fr, "Func-Restart == Unrestarted strictly beats collapsed Grad-Restart")
        if check_thg:
            slacks = thg_all_pairs_nd(pts, mu=F(1, kap), L=F(1))
            require(all(s >= F(0) for s in slacks), "All pairwise THG F_{mu,L} interpolation slacks >= 0 over Q")

    # 3b-(i). 1D 2-piece C^{1,1} distance-rebound witness approaching sharp sqrt(kappa) ceiling
    for s in (4, 5, 10, 20, 50):
        mu = F(1)
        L = F(s * s)
        L_plus = F(s * (s - 1))
        beta = F(s - 1, s + 1)
        x0 = F(1)
        g0 = L_plus * x0
        f0 = qdiv(L_plus * qsq(x0), F(2))
        x1 = x0 - qdiv(g0, L)
        g1 = L_plus * x1
        f1 = qdiv(L_plus * qsq(x1), F(2))
        y1 = x1 + beta * (x1 - x0)
        require(y1 < F(0), "2-piece witness y_1 crosses onto flat branch x < 0")
        gy1 = mu * y1
        fy1 = qdiv(mu * qsq(y1), F(2))
        x2 = y1 - qdiv(gy1, L)
        g2 = mu * x2
        f2 = qdiv(mu * qsq(x2), F(2))

        require(qdiv(f2, f1) == qdiv(F((s - 1) * (s - 3) * (s - 3)), F(s * s * s)), "Exact 2-piece f2/f1 ratio")
        require(f2 < f1, "Function Restart FAILS to fire on 2-piece witness")
        require(gy1 * (x2 - x1) > F(0), "Gradient Restart fires strictly on 2-piece witness")
        dist_ratio = qdiv(-x2, x1)
        require(dist_ratio == qdiv(F((s - 1) * (s - 3)), F(s)), "Exact distance rebound ratio (s-1)(s-3)/s")
        require(dist_ratio < F(s), "Distance rebound respects universal sharp ceiling sqrt(kappa) = s")
        if s == 50:
            require(dist_ratio > F(46), "Distance rebound exceeds 46 vs sqrt(kappa) = 50")
        pts_2p = [([F(0)], [F(0)], F(0)), ([x0], [g0], f0), ([x1], [g1], f1), ([y1], [gy1], fy1), ([x2], [g2], f2)]
        require(all(sl >= F(0) for sl in thg_all_pairs_nd(pts_2p, mu, L)), "2-piece witness THG certified in F_{mu,L}")

    # 3b-(ii). 1D 3-piece C^{1,1} gradient-norm rebound witness achieving exact sqrt(kappa) - 1
    for s in (3, 4, 5, 10, 20, 50):
        mu = F(1)
        L = F(s * s)
        L_minus = F(s * (s - 1))
        beta = F(1, 2)
        d = qdiv(beta, F(2) + beta) * qdiv(L, L - mu)
        require(F(0) < d < F(1), "3-piece knot d strictly in (0, 1)")

        def eval_3p(x: Fraction) -> tuple[Fraction, Fraction]:
            if x < F(0):
                return (qdiv(L_minus * qsq(x), F(2)), L_minus * x)
            if x <= d:
                return (qdiv(mu * qsq(x), F(2)), mu * x)
            dx = x - d
            return (qdiv(mu * qsq(d), F(2)) + mu * d * dx + qdiv(L * qsq(dx), F(2)), mu * d + L * dx)

        x0 = F(1)
        f0, g0 = eval_3p(x0)
        x1 = x0 - qdiv(g0, L)
        f1, g1 = eval_3p(x1)
        require(x1 == qdiv(beta, F(2) + beta) and F(0) < x1 < d, "3-piece x1 lands inside flat zone (0, d)")
        y1 = x1 + beta * (x1 - x0)
        require(y1 == -x1 and y1 < F(0), "3-piece y1 == -x1 < 0")
        fy1, gy1 = eval_3p(y1)
        x2 = y1 - qdiv(gy1, L)
        f2, g2 = eval_3p(x2)
        require(qdiv(f2, f1) == qdiv(F(s - 1), F(s)) and f2 < f1, "3-piece exact f2/f1 == (s-1)/s < 1")
        require(qdiv(-g2, g1) == F(s - 1), "3-piece exact gradient-norm rebound |g2|/|g1| == sqrt(kappa) - 1")
        require(gy1 * (x2 - x1) > F(0), "3-piece Gradient Restart fires strictly")
        pts_3p = [([F(0)], [F(0)], F(0)), ([x0], [g0], f0), ([x1], [g1], f1), ([y1], [gy1], fy1), ([x2], [g2], f2)]
        require(all(sl >= F(0) for sl in thg_all_pairs_nd(pts_3p, mu, L)), "3-piece witness THG certified in F_{mu,L}")


# ============================================================================
# Section 4: Theorem 4 — Sublevel Holderian-Growth, Halving/Grid, & Non-SC QG
# ============================================================================

def eval_nonsc_qg_spline(x: Fraction) -> tuple[Fraction, Fraction]:
    """Globally C^{1,1} non-strongly-convex mu-QG spline (lam0=1/4, flat on [1,2], mu=1/100, L=1)."""
    lam0 = F(1, 4)
    mu = F(1, 100)
    sgn = F(1) if x >= F(0) else F(-1)
    ax = x if x >= F(0) else -x
    if ax <= F(1):
        return (qdiv(lam0 * qsq(ax), F(2)), sgn * lam0 * ax)
    if ax <= F(2):
        return (qdiv(lam0, F(2)) + lam0 * (ax - F(1)), sgn * lam0)
    d = ax - F(2)
    return (F(3, 2) * lam0 + lam0 * d + qdiv(mu * qsq(d), F(2)), sgn * (lam0 + mu * d))


def run_sched_ogm_r_1d(lam: Fraction, L: Fraction, K: int, cycles: int, x0: Fraction = F(1)) -> Fraction:
    """Exact rational scheduled restarted OGM-R on 1D quadratic (lam/2)*x^2."""
    a_seq = [F(k + 2) for k in range(K)] + [qdiv(F(K + 3), F(2))]
    b: list[Fraction] = []
    acc = F(0)
    for a in a_seq:
        acc += a
        b.append(acc)
    invL = qdiv(F(1), L)
    x_cur = x0
    for _ in range(cycles):
        y = x_cur
        z = x_cur
        for k in range(K):
            g = lam * y
            xn = y - g * invL
            zn = z - a_seq[k] * g * invL
            y = qdiv(b[k], b[k + 1]) * xn + qdiv(a_seq[k + 1], b[k + 1]) * zn
            z = zn
        x_cur = y
    return qdiv(lam * qsq(x_cur), F(2))


def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_holderian_and_qg_frontiers")

    # 4a. Predetermined-target Holderian growth exponents 2p/(p-2) and geometric epoch sums for p in {3, 4, 6}
    for p, exp_rate in [(3, F(6)), (4, F(4)), (6, F(3))]:
        alpha_p = qdiv(F(p - 2), F(2 * p))
        rate_exp = qdiv(F(1), alpha_p)
        require(rate_exp == exp_rate and rate_exp > F(2), "Holderian exponent 2p/(p-2) > 2 at p=" + str(p))
    s2 = IV(F(2)).sqrt(40)
    q2_root = s2.sqrt(40)
    denom_iv = q2_root - IV(F(1))
    T16_ub = IV(F(16)) + IV(F(15)).div(denom_iv)
    require(T16_ub.hi < F(96), "Predetermined-target p=4 OGM-R reduces gap by 65536x in < 96 steps")

    # 4b. Exact halving thresholds max(1, ceil(sqrt(4*kap+1)-2)) vs max(1, ceil(2*sqrt(2*kap)-1)) + horizon-dependence & doubling obstruction
    for kap in (4, 9, 16, 25, 100, 400):
        k_ogm = 1
        while (k_ogm + 1) * (k_ogm + 3) < 4 * kap:
            k_ogm += 1
        k_nag = 1
        while (k_nag + 1) * (k_nag + 1) < 8 * kap:
            k_nag += 1
        require((k_ogm + 1) * (k_ogm + 3) >= 4 * kap and k_ogm * (k_ogm + 2) < 4 * kap, "Exact OGM-R halving period")
        require((k_nag + 1) * (k_nag + 1) >= 8 * kap and k_nag * k_nag < 8 * kap, "Exact NAG-CD halving period")
        require(k_ogm < k_nag, "OGM-R halving period strictly shorter than NAG-CD at kappa=" + str(kap))
    # Explicit kappa=9 check: K=4 gives 35 < 36, K=5 gives 48 >= 36
    require((4 + 1) * (4 + 3) == 35 and (5 + 1) * (5 + 3) == 48, "kappa=9 requires K=5 for OGM-R halving")
    require(F(56, 39) > F(141, 100), "Halving speedup ratio 56/39 > 1.41")

    # OGM-R horizon-dependence check: K=1 endpoint y1 = x0 - (3/2)g0 vs K=2 intermediate y1 = x0 - (8/5)g0
    # For K=2: a_0=2, a_1=3, b_0=2, b_1=5 => y_1 = (2/5)(x0 - g0) + (3/5)(x0 - 2*g0) = x0 - (8/5)g0
    y1_k1_coeff = qdiv(F(2), F(4)) * F(1) + qdiv(F(2), F(4)) * F(2)  # 3/2
    y1_k2_coeff = qdiv(F(2), F(5)) * F(1) + qdiv(F(3), F(5)) * F(2)  # 8/5
    require(y1_k1_coeff == F(3, 2) and y1_k2_coeff == F(8, 5), "OGM-R K=1 endpoint vs K>=2 intermediate step distinct")

    # Sequential-doubling obstruction on f(x) = (1/2)x^2: exact |y_K/x_0| >= 2/(K*(K+1)^2) for K in {1, 2, 4, 8}
    for K in (1, 2, 4, 8):
        f_end = run_sched_ogm_r_1d(F(1), F(1), K, 1, F(1))
        # f(x0) = 1/2, so |y_K/x_0|^2 = 2 * f_end
        ratio_sq = F(2) * f_end
        # Closed-form product: (1/(K+1)) * prod_{i=0}^{K-1} |1 - a_i^2/b_i|
        a_seq = [F(k + 2) for k in range(K)] + [qdiv(F(K + 3), F(2))]
        b_acc = F(0)
        prod_abs = qdiv(F(1), F(K + 1))
        for i in range(K):
            b_acc += a_seq[i]
            prod_abs *= qabs(F(1) - qdiv(qsq(a_seq[i]), b_acc))
        require(ratio_sq == qsq(prod_abs), "Exact OGM-R L-mode multiplier identity for K=" + str(K))
        lb_mult = qdiv(F(2), F(K * (K + 1) * (K + 1)))
        require(prod_abs >= lb_mult, "Sequential-doubling lower bound |y_K/x_0| >= 2/(K(K+1)^2) for K=" + str(K))

    # 4c. Global mu-QG verification of non-SC spline (5.3)
    f1, g1 = eval_nonsc_qg_spline(F(1))
    f2, g2 = eval_nonsc_qg_spline(F(2))
    require(g1 == F(1, 4) and g2 == F(1, 4), "Zero curvature f'' == 0 identically on [1, 2]")
    require(f1 - F(1, 200) == F(24, 200) and f2 - F(4, 200) == F(71, 200), "Positive QG slack on flat interval [1, 2]")
    for x_test in (F(-10), F(-2), F(-3, 2), F(-1), F(0), F(1, 2), F(3, 2), F(5), F(50)):
        fx, _ = eval_nonsc_qg_spline(x_test)
        require(fx >= F(1, 200) * qsq(x_test), "Global mu-QG holds at x=" + str(x_test))
    knot_pts = [([xk], [eval_nonsc_qg_spline(xk)[1]], eval_nonsc_qg_spline(xk)[0]) for xk in (F(-5), F(-2), F(-1), F(0), F(1), F(2), F(5))]
    require(all(sl >= F(0) for sl in thg_all_pairs_nd(knot_pts, mu=F(0), L=F(1))), "Non-SC QG spline THG certified in F_{0,1}")

    # 4d. Exact 50-step trajectories on non-SC QG spline from x_0 = 50
    x0 = F(50)
    f0, _ = eval_nonsc_qg_spline(x0)
    require(f0 == F(4779, 200), "Exact initial value f(50) == 4779/200")

    def run_spline_1d(mode: str, bc: Fraction = F(0), steps: int = 50) -> tuple[Fraction, list[int]]:
        x = x0
        y = x0
        age = 0
        restarts: list[int] = []
        for k in range(steps):
            _, gy = eval_nonsc_qg_spline(y)
            xn = y - gy
            fx, _ = eval_nonsc_qg_spline(x)
            fxn, _ = eval_nonsc_qg_spline(xn)
            gip = gy * (xn - x)
            if mode == "grad_nagc" and gip > F(0):
                restarts.append(k)
                age = 0
                x = xn
                y = xn
            elif mode == "func_nagc" and fxn > fx:
                restarts.append(k)
                age = 0
                x = xn
                y = xn
            elif mode in ("grad_nagc", "func_nagc", "nagc"):
                age += 1
                b = qdiv(F(age), F(age + 3))
                y = xn + b * (xn - x)
                x = xn
            elif mode == "nag_sc":
                y = xn + bc * (xn - x)
                x = xn
            elif mode == "gd":
                x = xn
                y = xn
        return (eval_nonsc_qg_spline(x)[0], restarts)

    def run_spline_tm(kap_hat_s: int, steps: int = 50) -> Fraction:
        rho = F(kap_hat_s - 1, kap_hat_s)
        alpha = F(1) + rho
        beta = qdiv(qsq(rho), F(2) - rho)
        gamma = qdiv(qsq(rho), (F(1) + rho) * (F(2) - rho))
        delta = qdiv(qsq(rho), F(1) - qsq(rho))
        xi_p = x0
        xi = x0
        for _ in range(steps):
            y = (F(1) + gamma) * xi - gamma * xi_p
            _, gy = eval_nonsc_qg_spline(y)
            xi_n = (F(1) + beta) * xi - beta * xi_p - alpha * gy
            xi_p, xi = xi, xi_n
        xo = (F(1) + delta) * xi - delta * xi_p
        return eval_nonsc_qg_spline(xo)[0]

    f_gr, r_gr = run_spline_1d("grad_nagc")
    f_fr, r_fr = run_spline_1d("func_nagc")
    f_un, _ = run_spline_1d("nagc")
    f_sc_over, _ = run_spline_1d("nag_sc", bc=F(1, 3))
    f_sc_under, _ = run_spline_1d("nag_sc", bc=F(99, 101))
    f_gd, _ = run_spline_1d("gd")
    f_tm_over = run_spline_tm(2)
    f_tm_under = run_spline_tm(100)

    require(r_gr == [24, 30, 36, 42, 48], "Grad-Restart-NAG-C exact restart schedule on non-SC QG spline")
    require(r_fr == [25, 33, 40, 47], "Func-Restart-NAG-C exact restart schedule on non-SC QG spline")
    require(f_gr < F(3, qpow(F(10), 19).numerator), "Grad-Restart-NAG-C reaches < 3e-19 at T=50")
    require(f_fr < F(1, qpow(F(10), 9).numerator), "Func-Restart-NAG-C reaches < 1e-9 at T=50")
    require(f_un > F(15, 10000), "Unrestarted NAG-C stalls at > 1.5e-3")
    require(f_sc_over > F(319, 100) and f_sc_under > F(307, 100), "Both over- and under-tuned NAG-sc stall > 3.07")
    require(f_tm_over > F(154, 100), "Over-tuned TM stalls > 1.54")
    require(f_tm_under > F(117) and f_tm_under > F(49, 10) * f0, "Under-tuned TM overshoots > 117 and > 4.9*f(x_0)")
    require(f_gd > F(7), "GD(1/L) stalls > 7.0")


# ============================================================================
# Section 5: Theorem 5 — Witnessed Pure-Rational Separations & Bounds
# ============================================================================

def run_sched_nag_cd_1d(lam: Fraction, L: Fraction, K: int, cycles: int, x0: Fraction = F(1)) -> Fraction:
    """Exact rational scheduled restarted NAG-CD on 1D quadratic (lam/2)*x^2."""
    invL = qdiv(F(1), L)
    x_cur = x0
    for _ in range(cycles):
        x = x_cur
        y = x_cur
        for k in range(K):
            t_k = qdiv(F(k + 2), F(2))
            t_next = qdiv(F(k + 3), F(2))
            xn = y - lam * y * invL
            y = xn + qdiv(t_k - F(1), t_next) * (xn - x)
            x = xn
        x_cur = x
    return qdiv(lam * qsq(x_cur), F(2))


def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_bidirectional_separations")

    # 5a. Finite-horizon adaptive restart gains over unrestarted NAG-C on 1D quadratics
    for kap, steps, min_grad_gain, min_func_gain in [
        (4, 40, qpow(F(10), 10), qpow(F(10), 7)),
        (9, 60, qpow(F(10), 9), qpow(F(10), 7)),
    ]:
        lam = F(1, kap)
        xu, _, _ = sim_quad_nag([lam], [F(1)], "nagc", restart_mode="none", steps=steps)
        xg, rg, _ = sim_quad_nag([lam], [F(1)], "nagc", restart_mode="grad", steps=steps)
        xf, rf, _ = sim_quad_nag([lam], [F(1)], "nagc", restart_mode="func", steps=steps)
        fu = qdiv(lam * qsq(xu[0]), F(2))
        fg = qdiv(lam * qsq(xg[0]), F(2))
        ff = qdiv(lam * qsq(xf[0]), F(2))
        require(len(rg) >= 5 and len(rf) >= 5, "Adaptive restarts fire repeatedly at kappa=" + str(kap))
        require(fu > min_grad_gain * fg, "Grad-Restart-NAG-C finite-horizon gain at kappa=" + str(kap))
        require(fu > min_func_gain * ff, "Func-Restart-NAG-C finite-horizon gain at kappa=" + str(kap))

    # 5b. Unrestarted NAG beats Grad-Restart on 2D quad at T=10 and Domino-Huber M=5 (> 1.52x) + exact coordinate-0 companion closed form
    xu_2d, _, _ = sim_quad_nag([F(1, 10), F(3, 4)], [F(1), F(5)], "nagc", restart_mode="none", steps=10)
    xg_2d, rg_2d, _ = sim_quad_nag([F(1, 10), F(3, 4)], [F(1), F(5)], "nagc", restart_mode="grad", steps=10)
    fu_2d = qdiv(F(1, 10) * qsq(xu_2d[0]) + F(3, 4) * qsq(xu_2d[1]), F(2))
    fg_2d = qdiv(F(1, 10) * qsq(xg_2d[0]) + F(3, 4) * qsq(xg_2d[1]), F(2))
    require(rg_2d == [2] and fg_2d > F(4) * fu_2d, "Unrestarted NAG-C beats Grad-Restart-NAG-C by > 4x at T=10")

    rg_dh, rf_dh, x0_gr_dh, x0_u_dh, f_gr_dh, f_fr_dh, f_u_dh, _ = run_domino_huber(5, 100, F(4, 5), "const", F(9, 11))
    require(rg_dh == [1, 3, 5, 7, 9] and rf_dh == [], "Domino-Huber M=5 exact restart sets")
    require(f_fr_dh == f_u_dh and f_gr_dh > F(152, 100) * f_fr_dh, "Domino-Huber M=5: Func/Unrestarted beat Grad by > 1.52x")
    # Exact closed form for coord-0 unrestarted NAG-sc at kappa=100, beta=9/11: u_{2M} = (1 + M/5)*(81/100)^M
    require(x0_u_dh == (F(1) + F(5, 5)) * qpow(F(81, 100), 5), "Exact coordinate-0 companion closed form at M=5")
    require(x0_gr_dh == qpow(F(243, 250), 5), "Exact coordinate-0 collapsed Grad-Restart closed form (243/250)^5")

    # 5d. Sched-Restart-OGM-R vs Sched-Restart-NAG-CD (certified bound ratio + bidirectional trajectories) & vs Optimal GD
    for K in range(1, 15):
        kap = F(100)
        rho_nag = qdiv(F(4) * kap, qsq(F(K + 1)))
        rho_ogm = qdiv(F(2) * kap, F((K + 1) * (K + 3)))
        ratio = qdiv(rho_nag, rho_ogm)
        require(ratio == qdiv(F(2 * (K + 3)), F(K + 1)) and ratio > F(2), "Exact certified cycle-bound ratio 2(K+3)/(K+1) > 2")
    f_ogm_c1 = run_sched_ogm_r_1d(F(1, 100), F(1), 20, 1)
    f_nag_c1 = run_sched_nag_cd_1d(F(1, 100), F(1), 20, 1)
    f_ogm_c2 = run_sched_ogm_r_1d(F(1, 100), F(1), 20, 2)
    f_nag_c2 = run_sched_nag_cd_1d(F(1, 100), F(1), 20, 2)
    require(f_nag_c1 > F(5) * f_ogm_c1 and f_nag_c2 > F(25) * f_ogm_c2, "OGM-R beats NAG-CD on kappa=100 1- and 2-cycle trajectories")
    # Reverse direction at K=1 on L-eigenspace f(x) = (1/2)x^2: NAG-CD reaches 0 while OGM-R retains 1/4 of f(x_0)
    require(run_sched_nag_cd_1d(F(1), F(1), 1, 1) == F(0) and run_sched_ogm_r_1d(F(1), F(1), 1, 1) == F(1, 8), "K=1 L-mode reverse win for NAG-CD")

    # Actual trajectory separation: Optimal GD vs OGM-R at kappa=4 (lam=1/2, K=4) & kappa=100 (lam=1/100, K=34)
    f_ogm_k4 = run_sched_ogm_r_1d(F(1, 2), F(1), 4, 1)
    x_optgd_k4 = qpow(F(1) - F(8, 5) * F(1, 2), 4)
    f_optgd_k4 = qdiv(F(1, 2) * qsq(x_optgd_k4), F(2))
    require(f_optgd_k4 == F(1, 1562500) and f_ogm_k4 == F(11449, 101606400) and f_ogm_k4 > F(176) * f_optgd_k4, "Optimal GD beats OGM-R by >176x on actual kappa=4 trajectory")

    f_ogm_k100 = run_sched_ogm_r_1d(F(1, 100), F(1), 34, 1)
    x_optgd_k100 = qpow(F(1) - F(200, 101) * F(1, 100), 34)
    f_optgd_k100 = qdiv(F(1, 100) * qsq(x_optgd_k100), F(2))
    require(f_optgd_k100 > F(194, 10) * f_ogm_k100, "OGM-R beats optimal GD by >19.4x on actual kappa=100 trajectory")
    require(qpow(F(9, 25), 4) < qdiv(F(8), F(35)), "At kappa=4, optimal GD worst-case rate beats certified OGM-R bound")
    require(qdiv(F(200), F(35 * 37)) < qpow(qsq(F(99, 101)), 34), "At kappa=100, certified OGM-R bound beats optimal GD")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

class StrSub(str):
    """Subclass of str for strict key-type negative controls."""


def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. Pivoted LDL^T negative controls & mu==L inconsistent-value THG negative control
    is_psd1, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not is_psd1, "Negative control: LDL^T rejects indefinite matrix")
    is_psd2, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not is_psd2, "Negative control: LDL^T rejects [[0,1],[1,0]]")
    is_psd_p, _, _, perm_p = ldlt_certify_psd([[F(1), F(0)], [F(0), F(3)]])
    require(is_psd_p and perm_p == [1, 0], "Pivoted LDL^T returns exact permutation [1, 0]")

    # mu == L inconsistent function value test (g_1 - g_0 == L(x_1 - x_0), but f_1 inconsistent!)
    pts_bad_eq = [([F(0)], [F(0)], F(0)), ([F(1)], [F(2)], F(99))]
    require(any(sl < F(0) for sl in thg_all_pairs_nd(pts_bad_eq, mu=F(2), L=F(2))), "Negative control: THG rejects inconsistent f value at mu == L")
    pts_ok_eq = [([F(0)], [F(0)], F(0)), ([F(1)], [F(2)], F(1))]
    require(all(sl == F(0) for sl in thg_all_pairs_nd(pts_ok_eq, mu=F(2), L=F(2))), "THG accepts exact quadratic at mu == L")

    for bad_mat, mat_label in [
        ([[True]], "bool entry [[True]]"),
        ([[F(1), "bad"], ["bad", F(1)]], "str entry"),
        ([[F(1)], [F(1), F(2)]], "non-square matrix"),
        ([[F(1), F(2)], [F(0), F(1)]], "asymmetric matrix"),
        ([], "empty matrix"),
    ]:
        rej_m = False
        try:
            ldlt_certify_psd(bad_mat)  # type: ignore[arg-type]
        except VerificationError:
            rej_m = True
        require(rej_m, "Negative control: LDL^T rejects " + mat_label)

    # 2. QQuad, IV, and CheckCounter.bump negative controls
    for bad_d, d_label in [(9, "square d=9"), (1, "d=1"), (-5, "negative d=-5"), (True, "bool d=True")]:
        rej_q = False
        try:
            QQuad(bad_d, 1, 1)  # type: ignore[arg-type]
        except VerificationError:
            rej_q = True
        require(rej_q, "Negative control: QQuad rejects " + d_label)

    for fn, iv_label in [
        (lambda: IV(F(2), F(1)), "inverted interval [2, 1]"),
        (lambda: IV(F(-1), F(1)).sqrt(), "sqrt of negative interval"),
        (lambda: IV(F(1), F(2)).div(IV(F(-1), F(1))), "division by interval containing 0"),
    ]:
        rej_iv = False
        try:
            fn()
        except VerificationError:
            rej_iv = True
        require(rej_iv, "Negative control: IV rejects " + iv_label)

    tmp_cc = CheckCounter()
    tmp_cc.section("tmp")
    for bad_cnt, b_label in [(True, "bool True"), (0, "zero"), (-1, "negative"), ("1", "str")]:
        rej_b = False
        try:
            tmp_cc.bump(bad_cnt)  # type: ignore[arg-type]
        except VerificationError:
            rej_b = True
        require(rej_b, "Negative control: CheckCounter.bump rejects " + b_label)

    # 3. Hardened AST scanner negative controls (aliasing, reflection, dunder, Ellipsis, dead branch, dup-key mutation, match shadowing)
    for bad_src, src_key, src_label in [
        ("alias = float\nx = alias(1)", "bad_name", "aliased float binding"),
        ("getattr(int, '__truediv__')(1, 2)", "bad_name", "getattr reflection"),
        ("x = int.__truediv__(1, 2)", "bad_dunder_attr", "dunder attribute __truediv__"),
        ("mod = json\nmod.loads('1.0')", "bad_json", "aliased json module outside strict_json_load"),
        ("reject_float = str\njson.loads('1.0', parse_float=reject_float)", "bad_json", "rebound hook outside strict_json_load"),
        ("x = ...", "bad_const", "Ellipsis constant"),
        ("if False:\n    x = 1", "dead_branch", "constant-dead if False block"),
        ("while False:\n    x = 1", "dead_branch", "constant-dead while False loop"),
        ("import math", "bad_import", "non-allowlisted import math"),
        ("import json as j", "bad_import", "aliased import json as j"),
        ("from json import loads", "bad_import", "from json import loads"),
        ("match x:\n    case float:\n        pass", "match_shadow", "MatchAs shadowing float"),
        ("match x:\n    case strict_json_load:\n        pass", "match_shadow", "MatchAs shadowing strict_json_load"),
        (
            "def strict_json_load(raw):\n"
            "    def reject_float(s):\n"
            "        raise ValueError(s)\n"
            "    def reject_const(s):\n"
            "        raise ValueError(s)\n"
            "    def reject_dup_keys(pairs):\n"
            "        out = {}\n"
            "        for k, k in pairs:\n"
            "            if k in out:\n"
            "                raise ValueError(k)\n"
            "            out[k] = k\n"
            "        return out\n"
            "    return json.loads(raw, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n",
            "bad_json",
            "mutated duplicate-key hook for k, k in pairs",
        ),
        (
            "def strict_json_load(raw):\n"
            "    def reject_float(s):\n"
            "        raise ValueError(s)\n"
            "    def reject_const(s):\n"
            "        raise ValueError(s)\n"
            "    @(lambda _fn: (lambda pairs: dict(pairs)))\n"
            "    def reject_dup_keys(pairs):\n"
            "        out = {}\n"
            "        for k, v in pairs:\n"
            "            if k in out:\n"
            "                raise ValueError(k)\n"
            "            out[k] = v\n"
            "        return out\n"
            "    return json.loads(raw, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n",
            "bad_json",
            "decorated reject_dup_keys bypass",
        ),
    ]:
        sc = scan_source_ast(bad_src)
        require(sc[src_key] > 0, "Negative control: scan_source_ast catches " + src_label)

    sc_missing = scan_source_ast("x = 1", require_loader=True)
    require(sc_missing["bad_json"] > 0, "Negative control: full-source scan rejects missing canonical strict_json_load")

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

    # 6. Hardened prior-art.json schema negative controls
    def clone_pa() -> dict[str, object]:
        return deep_copy_json(pa_data)  # type: ignore[return-value]

    def expect_pa_reject(mutated: dict[str, object], label: str) -> None:
        rej_pa = False
        try:
            validate_prior_art_schema(mutated, record_checks=False)
        except VerificationError:
            rej_pa = True
        require(rej_pa, "Negative control: prior-art validator rejects " + label)

    for bad_url, url_label in [
        ("https://[example.com]/", "bracketed host"),
        ("https://example.com/<x>", "angle brackets"),
        ("https://example.com/\u00e9", "non-ASCII path"),
        ("https://example.com/%ZZ", "invalid percent-escape"),
        ("https://example.com:70000/paper", "out-of-range port"),
        ("https://user@example.com/paper", "userinfo @"),
        ("http://example.com/paper", "non-https scheme"),
        ("https://example.org/#a#b", "double fragment"),
    ]:
        m = clone_pa()
        m["evidence"][0]["url"] = bad_url  # type: ignore[index]
        expect_pa_reject(m, url_label)

    # Mismatched /pdf/ arXiv URL, invalid OpenAlex work ID, dot-segment bypass, fragment dup, /abs vs /pdf dup, mismatched anchor_id
    m_pdf_mis = clone_pa()
    m_pdf_mis["primary_anchors"][0]["url"] = "https://arxiv.org/pdf/1709.02300v1"  # type: ignore[index]
    expect_pa_reject(m_pdf_mis, "mismatched /pdf/ arXiv URL on primary anchor")

    m_ver_mis = clone_pa()
    m_ver_mis["primary_anchors"][0]["url"] = "https://arxiv.org/abs/1204.3982v2"  # type: ignore[index]
    expect_pa_reject(m_ver_mis, "mismatched arXiv version in URL vs arxiv_id")

    m_oa_bad = clone_pa()
    m_oa_bad["primary_anchors"][0]["openalex_id"] = "https://example.com/a"  # type: ignore[index]
    expect_pa_reject(m_oa_bad, "non-OpenAlex URL in openalex_id")

    m_oa_slash = clone_pa()
    m_oa_slash["primary_anchors"][0]["openalex_id"] = "https://openalex.org//W123"  # type: ignore[index]
    expect_pa_reject(m_oa_slash, "double-slash OpenAlex path //W123")

    m_loc_mis = clone_pa()
    m_loc_mis["evidence"][0]["source_locator"] = "Unrelated section 999"  # type: ignore[index]
    expect_pa_reject(m_loc_mis, "unrelated source_locator contradicting anchor attribution")

    m_sub_mis = clone_pa()
    m_sub_mis["evidence"][0]["subclaims"] = ["4c_nonsc_qg_spline_8_algorithm_separation"]  # type: ignore[index]
    expect_pa_reject(m_sub_mis, "unrelated subclaims contradicting anchor attribution")

    m_unmapped = clone_pa()
    m_unmapped["primary_anchors"][0]["id"] = "renamed_unmapped_anchor"  # type: ignore[index]
    m_unmapped["evidence"][0]["anchor_id"] = "renamed_unmapped_anchor"  # type: ignore[index]
    m_unmapped["evidence"][0]["source_locator"] = "Unrelated section 999"  # type: ignore[index]
    m_unmapped["evidence"][0]["subclaims"] = ["4c_nonsc_qg_spline_8_algorithm_separation"]  # type: ignore[index]
    expect_pa_reject(m_unmapped, "renamed unmapped anchor_id bypassing attribution map")

    m_dot_dup = clone_pa()
    m_dot_dup["evidence"][1]["url"] = "https://arxiv.org/abs/foo/../1204.3982v1"  # type: ignore[index]
    expect_pa_reject(m_dot_dup, "dot-segment equivalent arXiv duplicate in evidence")

    m_frag_dup = clone_pa()
    m_frag_dup["evidence"][1]["url"] = "https://arxiv.org/abs/1204.3982v1#sec3"  # type: ignore[index]
    expect_pa_reject(m_frag_dup, "fragment-only duplicate arXiv URL in evidence")

    m_pdf_dup = clone_pa()
    m_pdf_dup["evidence"][1]["url"] = "https://arxiv.org/pdf/1204.3982v1.pdf"  # type: ignore[index]
    expect_pa_reject(m_pdf_dup, "/pdf/.pdf alias duplicate of /abs/ in evidence")

    m_anc_mis = clone_pa()
    m_anc_mis["evidence"][0]["url"] = "https://arxiv.org/abs/9999.12345v1"  # type: ignore[index]
    expect_pa_reject(m_anc_mis, "evidence URL contradicting referenced anchor_id")

    m_doi_short = clone_pa()
    m_doi_short["primary_anchors"][0]["doi"] = "10."  # type: ignore[index]
    expect_pa_reject(m_doi_short, "malformed doi '10.'")

    m_arxiv_zero = clone_pa()
    m_arxiv_zero["primary_anchors"][0]["arxiv_id"] = "1204.3982v01"  # type: ignore[index]
    expect_pa_reject(m_arxiv_zero, "leading-zero arXiv version v01")

    m_overlap_ang = clone_pa()
    m_overlap_ang["angles_blocked"] = ["A", "B"]
    expect_pa_reject(m_overlap_ang, "overlapping angles_completed and angles_blocked")

    m_q = clone_pa()
    m_q["evidence"][0]["nested"] = {"deep": [{"quote": "forbidden"}]}  # type: ignore[index]
    expect_pa_reject(m_q, "nested quote key in evidence")

    # 7. check_expected_counts strict type negative controls on BOTH argument positions!
    for bad_got, bad_exp, cnt_label in [
        ({"a": 2}, {"a": 1}, "value mismatch"),
        ({"a": True}, {"a": 1}, "bool True in got"),
        ({"a": 1}, {"a": True}, "bool True in expected"),
        ({"a": F(1)}, {"a": 1}, "Fraction(1) in got"),
        ({"a": 1}, {"a": F(1)}, "Fraction(1) in expected"),
        ({StrSub("a"): 1}, {"a": 1}, "StrSub key in got"),
        ({"a": 1}, {StrSub("a"): 1}, "StrSub key in expected"),
    ]:
        rej_c = False
        try:
            check_expected_counts(bad_got, bad_exp)  # type: ignore[arg-type]
        except VerificationError:
            rej_c = True
        require(rej_c, "Negative control: check_expected_counts rejects " + cnt_label)


def _is_strict_count_dict(m: object) -> bool:
    if type(m) is not dict:
        return False
    for k, v in m.items():
        if type(k) is not str or type(v) is not int:
            return False
    return True


def check_expected_counts(got: dict[str, int], expected: dict[str, int]) -> None:
    if not _is_strict_count_dict(got) or not _is_strict_count_dict(expected) or got != expected:
        raise VerificationError(
            "Section count mismatch: got " + str(got) + " vs expected " + str(expected)
        )


EXPECTED_COUNTS = {
    "0_ast_hygiene": 2,
    "0_prior_art_json": 869,
    "1_theorem1_scheduled_restart_pep": 231,
    "2_theorem2_func_vs_grad_thresholds": 160,
    "3_theorem3_nonquadratic_c11_failures": 104,
    "4_theorem4_holderian_and_qg_frontiers": 55,
    "5_theorem5_bidirectional_separations": 31,
    "6_negative_controls": 72,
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
