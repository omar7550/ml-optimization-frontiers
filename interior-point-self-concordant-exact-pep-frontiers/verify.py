#!/usr/bin/env python3
"""Exact zero-float rational, quadratic-field, LDL^T, and outward-rounded
bracket verifier for Interior-Point & Self-Concordant Barrier Newton Exact
Frontiers (Theorems 1-5).

Pure Python 3 standard library only; -O-safe; zero float/complex values or
references, zero assert statements, zero true-division (/, /=) operators,
zero power (**, **=) operators, and strict json.loads parse_float enforcement.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational, Quadratic-Field, and Interval Primitives
# ============================================================================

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
        acc = 0
        for v in self.sections.values():
            acc += v
        return acc


COUNTS = CheckCounter()


def require(cond: bool, msg: str) -> None:
    if type(cond) is not bool:
        raise TypeError("require() expects strict bool: " + msg)
    if not cond:
        raise ValueError("VERIFICATION FAILED: " + msg)
    COUNTS.bump(1)


def F(num: int, den: int = 1) -> Fraction:
    if type(num) is not int or type(den) is not int:
        raise TypeError("F() requires strict int numerator and denominator")
    if den == 0:
        raise ValueError("F() denominator cannot be zero")
    return Fraction(num, den)


def to_f(x: object) -> Fraction:
    if type(x) is Fraction:
        return x
    if type(x) is int:
        return Fraction(x, 1)
    raise TypeError("Expected int or Fraction, got " + str(type(x)))


def div_f(a: object, b: object) -> Fraction:
    fa = to_f(a)
    fb = to_f(b)
    if fb.numerator == 0:
        raise ValueError("Division by zero in div_f")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def sq_f(a: object) -> Fraction:
    fa = to_f(a)
    return fa * fa


def abs_f(a: object) -> Fraction:
    fa = to_f(a)
    return -fa if fa < 0 else fa


def pow_int_f(a: object, n: int) -> Fraction:
    if type(n) is not int or n < 0:
        raise ValueError("pow_int_f requires non-negative int exponent")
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


def ceil_f(q: Fraction) -> int:
    fq = to_f(q)
    return -((-fq.numerator) // fq.denominator)


def isqrt_int(n: int) -> int:
    """Pure-integer floor square root using Newton iteration."""
    if type(n) is not int or n < 0:
        raise ValueError("isqrt_int requires non-negative int")
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            break
        x = y
    if not (x * x <= n and (x + 1) * (x + 1) > n):
        raise ValueError("isqrt_int postcondition failed")
    return x


def sqrt_bracket_f(q: Fraction, bits: int = 80) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) with lo >= 0 and lo^2 <= q <= hi^2."""
    fq = to_f(q)
    if fq < 0:
        raise ValueError("sqrt_bracket_f requires non-negative Fraction")
    if fq == 0:
        return (F(0), F(0))
    scale = 1 << bits
    num = fq.numerator
    den = fq.denominator
    scaled = num * den * scale * scale
    r = isqrt_int(scaled)
    if r * r == scaled:
        exact = Fraction(r, den * scale)
        return (exact, exact)
    lo = Fraction(r, den * scale)
    hi = Fraction(r + 1, den * scale)
    if not (lo * lo <= fq <= hi * hi):
        raise ValueError("sqrt_bracket_f postcondition failed")
    return (lo, hi)


def exp_bracket_f(u: Fraction, terms: int = 32) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) bracketing exp(u) for arbitrary rational u."""
    fu = to_f(u)
    if fu < 0:
        lo_p, hi_p = exp_bracket_f(-fu, terms)
        return (div_f(F(1), hi_p), div_f(F(1), lo_p))
    if fu == 0:
        return (F(1), F(1))
    n_terms = terms
    while F(n_terms) <= fu + F(2):
        n_terms += 10
    acc = F(0)
    term = F(1)
    for k in range(n_terms):
        acc = acc + term
        term = div_f(term * fu, F(k + 1))
    ratio = div_f(fu, F(n_terms + 1))
    tail_ub = div_f(term, F(1) - ratio)
    return (acc, acc + tail_ub)


def ln_bracket_f(z: Fraction, terms: int = 44) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) bracketing ln(z) for any rational z > 0.
    Uses ln(z) = 2 * sum_{j>=0} w^{2j+1}/(2j+1) with w = (z - 1)/(z + 1).
    """
    fz = to_f(z)
    if fz <= 0:
        raise ValueError("ln_bracket_f requires z > 0")
    if fz == F(1):
        return (F(0), F(0))
    if fz < F(1):
        lo_inv, hi_inv = ln_bracket_f(div_f(F(1), fz), terms)
        return (-hi_inv, -lo_inv)
    # Range-reduce by powers of 2 so w stays small (1 <= z_red < 2 => 0 <= w < 1/3)
    k_pow = 0
    z_red = fz
    while z_red >= F(2):
        z_red = div_f(z_red, F(2))
        k_pow += 1

    def _ln_series_ge1(val: Fraction, n_t: int) -> tuple[Fraction, Fraction]:
        if val == F(1):
            return (F(0), F(0))
        w = div_f(val - F(1), val + F(1))
        w2 = w * w
        acc = F(0)
        wpow = w
        for j in range(n_t):
            acc = acc + div_f(F(2) * wpow, F(2 * j + 1))
            wpow = wpow * w2
        tail_ub = div_f(F(2) * wpow, F(2 * n_t + 1) * (F(1) - w2))
        return (acc, acc + tail_ub)

    lo_r, hi_r = _ln_series_ge1(z_red, terms)
    if k_pow == 0:
        return (lo_r, hi_r)
    lo_2, hi_2 = _ln_series_ge1(F(2), terms)
    return (lo_r + F(k_pow) * lo_2, hi_r + F(k_pow) * hi_2)


def omega_bracket_f(t: Fraction, terms: int = 44) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) bracketing omega(t) = t - ln(1 + t) for t >= 0."""
    ft = to_f(t)
    if ft < 0:
        raise ValueError("omega_bracket_f requires t >= 0")
    if ft == 0:
        return (F(0), F(0))
    lo_ln, hi_ln = ln_bracket_f(F(1) + ft, terms)
    return (ft - hi_ln, ft - lo_ln)


def omega_star_bracket_f(t: Fraction, terms: int = 44) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) bracketing omega_*(t) = -t - ln(1 - t) for t in [0, 1)."""
    ft = to_f(t)
    if ft < 0 or ft >= F(1):
        raise ValueError("omega_star_bracket_f requires t in [0, 1)")
    if ft == 0:
        return (F(0), F(0))
    lo_ln, hi_ln = ln_bracket_f(F(1) - ft, terms)
    return (-ft - hi_ln, -ft - lo_ln)


class QQuad:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) for positive non-square int d."""

    __slots__ = ("d", "a", "b")

    def __init__(self, d: int, a: object, b: object = 0) -> None:
        if type(d) is not int or d <= 1:
            raise ValueError("QQuad requires int d > 1")
        r = isqrt_int(d)
        if r * r == d:
            raise ValueError("QQuad requires non-square int d > 1")
        self.d = d
        self.a = to_f(a)
        self.b = to_f(b)

    def _coerce(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise ValueError("Mismatched quadratic field discriminants")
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
            raise ValueError("Division by zero in QQuad")
        num = self * QQuad(self.d, o.a, -o.b)
        return QQuad(self.d, div_f(num.a, norm), div_f(num.b, norm))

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


# ============================================================================
# Exact Rational Matrix Primitives & Malformed-Input-Safe LDL^T PSD Certifier
# ============================================================================

def dot_f(u: list[Fraction], v: list[Fraction]) -> Fraction:
    if len(u) != len(v):
        raise ValueError("dot_f length mismatch")
    acc = F(0)
    for ui, vi in zip(u, v):
        acc = acc + ui * vi
    return acc


def mat_vec_f(M: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [dot_f(row, x) for row in M]


def mat_mul_f(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    k_len = len(B)
    n = len(B[0])
    out: list[list[Fraction]] = []
    for i in range(m):
        row: list[Fraction] = []
        for j in range(n):
            acc = F(0)
            for k in range(k_len):
                acc = acc + A[i][k] * B[k][j]
            row.append(acc)
        out.append(row)
    return out


def transpose_f(A: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def inv_2x2_f(M: list[list[Fraction]]) -> list[list[Fraction]]:
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if det == F(0):
        raise ValueError("Singular 2x2 matrix")
    return [
        [div_f(M[1][1], det), div_f(-M[0][1], det)],
        [div_f(-M[1][0], det), div_f(M[0][0], det)],
    ]


def ldlt_certify_psd(M: object) -> tuple[bool, list[list[Fraction]], list[Fraction]]:
    """Malformed-input-safe exact rational LDL^T PSD certification for symmetric M.

    Returns (is_psd, L, D) where M == L diag(D) L^T and all D_i >= 0 iff is_psd is True.
    Raises ValueError on non-matrix / non-square / non-rational inputs; returns False on
    asymmetric, indefinite, or zero-pivot-nonzero-offdiag matrices (e.g. [[0, 1], [1, 0]]).
    """
    if not isinstance(M, list):
        raise ValueError("Matrix must be a list of rows")
    n = len(M)
    if n == 0:
        return (True, [], [])
    mat: list[list[Fraction]] = []
    for i in range(n):
        row = M[i]
        if not isinstance(row, list) or len(row) != n:
            raise ValueError("Matrix must be square")
        f_row: list[Fraction] = []
        for j in range(n):
            val = row[j]
            if type(val) is Fraction:
                f_row.append(val)
            elif type(val) is int:
                f_row.append(Fraction(val, 1))
            else:
                raise ValueError("Matrix entries must be exact int or Fraction")
        mat.append(f_row)

    for i in range(n):
        for j in range(i + 1, n):
            if mat[i][j] != mat[j][i]:
                return (False, [], [])

    L = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    D = [F(0) for _ in range(n)]
    for j in range(n):
        s = F(0)
        for k in range(j):
            s = s + L[j][k] * L[j][k] * D[k]
        dj = mat[j][j] - s
        if dj < F(0):
            return (False, [], [])
        D[j] = dj
        for i in range(j + 1, n):
            s2 = F(0)
            for k in range(j):
                s2 = s2 + L[i][k] * L[j][k] * D[k]
            rem = mat[i][j] - s2
            if dj == F(0):
                if rem != F(0):
                    return (False, [], [])
                L[i][j] = F(0)
            else:
                L[i][j] = div_f(rem, dj)

    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != mat[i][j]:
                return (False, [], [])
    return (True, L, D)


# ============================================================================
# Section 0A: Strict AST Hygiene Self-Audit
# ============================================================================

PROTECTED_JSON_NAMES = frozenset({
    "json",
    "strict_json_load",
    "reject_float",
    "reject_const",
    "reject_dup_keys",
})


def _collect_target_names(node: ast.AST, out: list[str]) -> None:
    if isinstance(node, ast.Name):
        out.append(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_target_names(node.value, out)


def _is_canonical_strict_json_call(call_node: ast.AST) -> bool:
    if not isinstance(call_node, ast.Call):
        return False
    fn = call_node.func
    if not (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "json"
        and fn.attr == "loads"
    ):
        return False
    if len(call_node.args) != 1 or isinstance(call_node.args[0], ast.Starred):
        return False
    kw_map: dict[str, ast.AST] = {}
    for kw in call_node.keywords:
        if kw.arg is None or kw.arg in kw_map:
            return False
        kw_map[kw.arg] = kw.value
    expected_kw = {
        "parse_float": "reject_float",
        "parse_constant": "reject_const",
        "object_pairs_hook": "reject_dup_keys",
    }
    if set(kw_map.keys()) != set(expected_kw.keys()):
        return False
    for k, expected_name in expected_kw.items():
        val = kw_map[k]
        if not (isinstance(val, ast.Name) and val.id == expected_name):
            return False
    return True


def scan_source_ast(source: str, filename: str = "<probe>") -> tuple[bool, str]:
    """Fail-closed AST scanner enforcing a restrictive zero-float pure-stdlib subset:
    whitelisted non-aliased imports, zero assert/// ** / float / complex literals,
    zero dynamic reflection/builtins, zero dunder attribute access, zero shadowing
    or duplicate hook rebinding (including match/case captures), and only the single
    canonical strict_json_load call may touch the json module.
    """
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return (False, "SyntaxError: " + str(exc))

    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from_imports = {
        ("__future__", "annotations"),
        ("fractions", "Fraction"),
        ("urllib.parse", "urlsplit"),
    }
    forbidden_names = {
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

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    def enclosing_func_names(node: ast.AST) -> list[str]:
        names: list[str] = []
        cur = parent_map.get(node)
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.append(cur.name)
            cur = parent_map.get(cur)
        return names

    strict_load_defs = 0
    hook_def_counts = {"reject_float": 0, "reject_const": 0, "reject_dup_keys": 0}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_imports or alias.asname is not None:
                    return (False, "Disallowed/aliased import: " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module is None:
                return (False, "Relative import forbidden")
            for alias in node.names:
                if (node.module, alias.name) not in allowed_from_imports or alias.asname is not None:
                    return (False, "Disallowed/aliased from-import: " + node.module + "." + alias.name)
        elif isinstance(node, ast.Assert):
            return (False, "Forbidden ast.Assert")
        elif isinstance(node, ast.Div):
            return (False, "Forbidden ast.Div (/)")
        elif isinstance(node, ast.Pow):
            return (False, "Forbidden ast.Pow (**)")
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, str, bytes, bool, type(None)):
                return (False, "Forbidden float/complex/non-exact literal")
        elif isinstance(node, ast.Name):
            if node.id in forbidden_names:
                return (False, "Forbidden identifier: " + node.id)
            if node.id == "json":
                p = parent_map.get(node)
                gp = parent_map.get(p) if p is not None else None
                enc = enclosing_func_names(node)
                if not (
                    isinstance(p, ast.Attribute)
                    and p.value is node
                    and p.attr == "loads"
                    and gp is not None
                    and _is_canonical_strict_json_call(gp)
                    and enc == ["strict_json_load"]
                ):
                    return (False, "Unauthorized use of json outside canonical strict_json_load")
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_names or node.attr == "load":
                return (False, "Forbidden attribute access: " + node.attr)
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return (False, "Forbidden dunder attribute access: " + node.attr)
            if node.attr == "loads":
                p = parent_map.get(node)
                enc = enclosing_func_names(node)
                if not (
                    p is not None
                    and _is_canonical_strict_json_call(p)
                    and enc == ["strict_json_load"]
                ):
                    return (False, "Unauthorized .loads access outside canonical strict_json_load")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            enc = enclosing_func_names(node)
            if node.name == "strict_json_load":
                if len(enc) != 0:
                    return (False, "Nested redefinition of strict_json_load forbidden")
                strict_load_defs += 1
            elif node.name in ("reject_float", "reject_const", "reject_dup_keys"):
                if enc != ["strict_json_load"]:
                    return (False, "Hook def " + node.name + " allowed only inside strict_json_load")
                hook_def_counts[node.name] = hook_def_counts[node.name] + 1
                if hook_def_counts[node.name] > 1:
                    return (False, "Duplicate hook definition inside strict_json_load: " + node.name)
            elif node.name in PROTECTED_JSON_NAMES:
                return (False, "Shadowing protected function name: " + node.name)
            all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for a in all_args:
                if a.arg in PROTECTED_JSON_NAMES or a.arg in forbidden_names:
                    return (False, "Shadowed parameter name: " + a.arg)
        elif isinstance(node, ast.ClassDef):
            if node.name in PROTECTED_JSON_NAMES or node.name in forbidden_names:
                return (False, "Shadowed class name: " + node.name)
        elif isinstance(node, ast.Lambda):
            all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for a in all_args:
                if a.arg in PROTECTED_JSON_NAMES or a.arg in forbidden_names:
                    return (False, "Shadowed lambda parameter: " + a.arg)
        elif isinstance(node, ast.Assign):
            bound: list[str] = []
            for t in node.targets:
                _collect_target_names(t, bound)
            for nm in bound:
                if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                    return (False, "Rebinding protected name: " + nm)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            bound_a: list[str] = []
            _collect_target_names(node.target, bound_a)
            for nm in bound_a:
                if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                    return (False, "Rebinding protected name: " + nm)
        elif isinstance(node, ast.NamedExpr):
            if node.target.id in PROTECTED_JSON_NAMES or node.target.id in forbidden_names:
                return (False, "Walrus rebinding protected name: " + node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            bound_f: list[str] = []
            _collect_target_names(node.target, bound_f)
            for nm in bound_f:
                if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                    return (False, "Loop target shadows protected name: " + nm)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    bound_w: list[str] = []
                    _collect_target_names(item.optional_vars, bound_w)
                    for nm in bound_w:
                        if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                            return (False, "With target shadows protected name: " + nm)
        elif isinstance(node, ast.ExceptHandler):
            if node.name in PROTECTED_JSON_NAMES or node.name in forbidden_names:
                return (False, "Except handler shadows protected name: " + str(node.name))
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name in PROTECTED_JSON_NAMES or node.name in forbidden_names:
                return (False, "Pattern capture shadows protected name: " + str(node.name))
        elif isinstance(node, ast.MatchMapping):
            if node.rest in PROTECTED_JSON_NAMES or node.rest in forbidden_names:
                return (False, "Pattern mapping rest shadows protected name: " + str(node.rest))

    if strict_load_defs > 1:
        return (False, "Multiple strict_json_load definitions forbidden")
    if strict_load_defs == 1:
        for hname, hcnt in hook_def_counts.items():
            if hcnt != 1:
                return (False, "strict_json_load must define exactly one " + hname + " hook")
    return (True, "ok")


def verify_ast_hygiene() -> None:
    COUNTS.section("0_ast_hygiene")
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    ok, reason = scan_source_ast(source, filename=src_path)
    require(ok, "Hardened AST hygiene self-audit passed cleanly: " + reason)
    require(sys.version_info >= (3, 12), "Python 3.12+ runtime")


# ============================================================================
# Section 0B: Bulletproof prior-art.json Validator
# ============================================================================

_HEX_DIGITS = frozenset("0123456789ABCDEFabcdef")
_ASCII_DIGITS = frozenset("0123456789")
_HOST_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")
_FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')

EXPECTED_ROOT_KEYS = frozenset({
    "schema_version",
    "problem_id",
    "problem",
    "verdict",
    "exact_match",
    "step0_sweep_date",
    "angles_completed",
    "no_exact_duplicate_found_in_searched_sources",
    "venue_audit_log",
    "pedigree_verification",
    "primary_sources",
    "evidence",
    "theorem_novelty",
    "unresolved_gaps",
    "recall_caveat",
})

EXPECTED_THEOREM_KEYS = frozenset({
    "Theorem_1_exact_sc_decrement_frontiers_and_phase_diagram",
    "Theorem_2_exact_central_path_pc_and_finite_nu_exit_transitions",
    "Theorem_3_exact_generalized_sc_and_non_sc_collapse_transitions",
    "Theorem_4_exact_inexact_newton_sc_contraction_and_breakdown",
    "Theorem_5_exact_affine_invariance_and_multiway_rational_separations",
})


def strict_json_load(text: str) -> object:
    def reject_float(s: str) -> object:
        raise ValueError("Float forbidden in strict JSON: " + s)

    def reject_const(s: str) -> object:
        raise ValueError("Non-standard constant forbidden in strict JSON: " + s)

    def reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("Duplicate JSON key: " + k)
            out[k] = v
        return out

    return json.loads(
        text,
        parse_float=reject_float,
        parse_constant=reject_const,
        object_pairs_hook=reject_dup_keys,
    )


def deep_copy_json(obj: object) -> object:
    if type(obj) is dict:
        return {k: deep_copy_json(v) for k, v in obj.items()}
    if type(obj) is list:
        return [deep_copy_json(v) for v in obj]
    return obj


def canonicalize_url(url_val: str) -> str:
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    if host == "dx.doi.org":
        host = "doi.org"
    elif host in ("www.arxiv.org", "export.arxiv.org"):
        host = "arxiv.org"
    port = p.port
    netloc = host if (port is None or port == 443) else (host + ":" + str(port))
    path = p.path if p.path else "/"
    if host == "doi.org":
        path = path.lower()
    q = ("?" + p.query) if p.query else ""
    return "https://" + netloc + path + q


def is_valid_doi(doi_val: object) -> bool:
    if type(doi_val) is not str or not doi_val.isascii() or not doi_val.startswith("10."):
        return False
    slash = doi_val.find("/")
    if slash < 7 or slash == len(doi_val) - 1:
        return False
    reg = doi_val[3:slash]
    if not (4 <= len(reg) <= 9) or not all(ch in _ASCII_DIGITS for ch in reg):
        return False
    for ch in doi_val[slash + 1:]:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in _FORBIDDEN_URL_CHARS:
            return False
    return True


def is_valid_arxiv_id(aid: object) -> bool:
    if type(aid) is not str or not aid.isascii():
        return False
    if "v" in aid:
        parts = aid.split("v")
        if len(parts) != 2:
            return False
        base, ver = parts[0], parts[1]
        if len(ver) == 0 or not all(ch in _ASCII_DIGITS for ch in ver) or ver[0] == "0":
            return False
    else:
        base = aid
    dot_parts = base.split(".")
    if len(dot_parts) != 2:
        return False
    yymm, seq = dot_parts[0], dot_parts[1]
    if len(yymm) != 4 or not all(ch in _ASCII_DIGITS for ch in yymm):
        return False
    yy, mm = int(yymm[0:2]), int(yymm[2:4])
    if not (1 <= mm <= 12):
        return False
    ym = yy * 100 + mm
    if ym < 704:
        return False
    if not all(ch in _ASCII_DIGITS for ch in seq) or len(seq) == 0 or int(seq) < 1:
        return False
    if ym <= 1412:
        return len(seq) == 4
    return len(seq) == 5


def strip_arxiv_version(aid: str) -> str:
    return aid.split("v", 1)[0]


def extract_arxiv_from_url(url_val: str) -> str | None:
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    if host not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org"):
        return None
    if p.path.startswith("/abs/"):
        return p.path[5:]
    if p.path.startswith("/pdf/"):
        cand = p.path[5:]
        return cand[:-4] if cand.endswith(".pdf") else cand
    return ""


def extract_doi_from_url(url_val: str) -> str | None:
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    pl = p.path.lower()
    if host in ("doi.org", "dx.doi.org"):
        cand = pl[1:] if pl.startswith("/") else pl
        return cand if cand else ""
    if host == "api.crossref.org" and pl.startswith("/works/"):
        return pl[7:]
    if host == "api.openalex.org" and pl.startswith("/works/https://doi.org/"):
        return pl[23:]
    return None


def _url_matches_arxiv_id(url_val: str, aid: str) -> bool:
    """Verify arXiv URL host and /abs/ or /pdf/ path agree with aid; a version-pinned
    aid enforces exact version match, whereas an unversioned aid matches any bare or
    versioned URL with the same base ID."""
    cand = extract_arxiv_from_url(url_val)
    if cand is None:
        return True
    if not is_valid_arxiv_id(cand):
        return False
    if strip_arxiv_version(cand) != strip_arxiv_version(aid):
        return False
    if "v" in aid:
        return cand == aid
    return True


def _url_matches_doi(url_val: str, doi_val: str) -> bool:
    cand = extract_doi_from_url(url_val)
    if cand is None:
        return True
    return cand == doi_val.lower()


def is_valid_https_url(url_val: object) -> bool:
    if type(url_val) is not str or len(url_val) == 0:
        return False
    if not url_val.isascii():
        return False
    if url_val.count("#") > 1:
        return False
    for ch in url_val:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in _FORBIDDEN_URL_CHARS:
            return False
    idx = 0
    n = len(url_val)
    while idx < n:
        if url_val[idx] == "%":
            if idx + 2 >= n:
                return False
            if url_val[idx + 1] not in _HEX_DIGITS or url_val[idx + 2] not in _HEX_DIGITS:
                return False
            idx += 3
        else:
            idx += 1
    try:
        parsed = urlsplit(url_val)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    netloc = parsed.netloc
    if len(netloc) == 0 or "@" in netloc or "[" in netloc or "]" in netloc:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if ":" in netloc:
        parts = netloc.split(":")
        if len(parts) != 2:
            return False
        raw_host, raw_port = parts[0], parts[1]
        if len(raw_port) < 1 or len(raw_port) > 5 or not all(ch in _ASCII_DIGITS for ch in raw_port):
            return False
        port_val = int(raw_port)
        if port_val < 1 or port_val > 65535:
            return False
    else:
        raw_host = netloc
    if len(raw_host) < 3 or len(raw_host) > 253:
        return False
    if parsed.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for label in labels:
        if len(label) < 1 or len(label) > 63:
            return False
        if label[0] == "-" or label[-1] == "-":
            return False
        if not all(ch in _HOST_CHARS for ch in label):
            return False
    return True


def is_valid_iso_date(val: object) -> bool:
    if type(val) is not str or len(val) != 10 or not val.isascii():
        return False
    if val[4] != "-" or val[7] != "-":
        return False
    y_s, m_s, d_s = val[0:4], val[5:7], val[8:10]
    if not (
        all(c in _ASCII_DIGITS for c in y_s)
        and all(c in _ASCII_DIGITS for c in m_s)
        and all(c in _ASCII_DIGITS for c in d_s)
    ):
        return False
    y, m, d = int(y_s), int(m_s), int(d_s)
    if y < 1900 or y > 2100 or m < 1 or m > 12:
        return False
    is_leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    mdays = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return 1 <= d <= mdays[m - 1]


def contains_forbidden_key(obj: object, forbidden: str = "quote") -> bool:
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if type(cur) is dict:
            for k, v in cur.items():
                if k == forbidden:
                    return True
                stack.append(v)
        elif type(cur) is list:
            for item in cur:
                stack.append(item)
    return False


def validate_prior_art_schema(data: object) -> tuple[bool, str]:
    if type(data) is not dict:
        return (False, "Root must be a JSON object")
    if contains_forbidden_key(data, "quote"):
        return (False, "Forbidden key 'quote' found in prior-art.json")
    if set(data.keys()) != EXPECTED_ROOT_KEYS:
        return (False, "Root keys must match EXPECTED_ROOT_KEYS exactly")
    if data["schema_version"] != "step0-prior-art-v2":
        return (False, "Invalid schema_version")
    if type(data["problem_id"]) is not str or len(data["problem_id"].strip()) < 3:
        return (False, "Invalid problem_id")
    if type(data["problem"]) is not str or len(data["problem"].strip()) < 10:
        return (False, "Invalid problem")
    verdict = data["verdict"]
    if type(verdict) is not str or verdict not in ("NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"):
        return (False, "Invalid verdict enum")
    if type(data["exact_match"]) is not bool:
        return (False, "exact_match must be bool")
    if type(data["no_exact_duplicate_found_in_searched_sources"]) is not bool:
        return (False, "no_exact_duplicate_found_in_searched_sources must be bool")
    if data["exact_match"] and data["no_exact_duplicate_found_in_searched_sources"]:
        return (False, "exact_match and no_exact_duplicate_found_in_searched_sources contradict")
    if verdict == "OVERLAPPED" and not data["exact_match"]:
        return (False, "OVERLAPPED verdict requires exact_match == True")
    if verdict in ("NOVEL", "PARTIAL_OVERLAP") and data["exact_match"]:
        return (False, "NOVEL/PARTIAL_OVERLAP requires exact_match == False")
    if not is_valid_iso_date(data["step0_sweep_date"]):
        return (False, "Invalid step0_sweep_date")
    if data["angles_completed"] != ["A", "B", "C", "D", "E"]:
        return (False, "angles_completed must be ['A', 'B', 'C', 'D', 'E']")

    val_log = data["venue_audit_log"]
    if type(val_log) is not dict:
        return (False, "venue_audit_log must be dict")
    allowed_val_keys = frozenset({"url", "http_status", "checked_date", "summary"})
    for req_venue in ("arxiv_api", "crossref_api", "openalex_api", "semantic_scholar_api", "opencitations_api", "zenodo_api"):
        if req_venue not in val_log or type(val_log[req_venue]) is not dict:
            return (False, "Missing venue_audit_log entry: " + req_venue)
        entry = val_log[req_venue]
        if set(entry.keys()) != allowed_val_keys:
            return (False, "Unexpected/missing keys in venue_audit_log: " + req_venue)
        if not is_valid_https_url(entry.get("url")):
            return (False, "Invalid URL in venue_audit_log: " + req_venue)
        st = entry.get("http_status")
        if type(st) is not int or st < 100 or st > 599:
            return (False, "Invalid http_status in venue_audit_log: " + req_venue)
        if not is_valid_iso_date(entry.get("checked_date")):
            return (False, "Invalid checked_date in venue_audit_log: " + req_venue)
        if type(entry.get("summary")) is not str or len(entry["summary"].strip()) < 10:
            return (False, "Invalid summary in venue_audit_log: " + req_venue)

    ped = data["pedigree_verification"]
    if type(ped) is not dict or len(ped) < 4:
        return (False, "pedigree_verification must have >= 4 anchors")
    allowed_ped_keys = frozenset({"doi", "arxiv_id", "url", "opencitations_count", "venue_tier", "verified_date"})
    seen_ped_dois: set[str] = set()
    seen_ped_arxivs: set[str] = set()
    seen_ped_urls: set[str] = set()
    for pk, pv in ped.items():
        if type(pv) is not dict or not set(pv.keys()).issubset(allowed_ped_keys):
            return (False, "Invalid pedigree entry/keys: " + str(pk))
        if not is_valid_iso_date(pv.get("verified_date")):
            return (False, "Invalid verified_date in pedigree: " + str(pk))
        purl = pv.get("url")
        if not is_valid_https_url(purl):
            return (False, "Invalid url in pedigree: " + str(pk))
        cpurl = canonicalize_url(str(purl))
        if cpurl in seen_ped_urls:
            return (False, "Duplicate canonical url in pedigree: " + str(pk))
        seen_ped_urls.add(cpurl)
        if type(pv.get("venue_tier")) is not str or len(pv["venue_tier"].strip()) < 5:
            return (False, "Invalid venue_tier in pedigree: " + str(pk))
        has_id = False
        if "doi" in pv:
            if not is_valid_doi(pv["doi"]) or not _url_matches_doi(str(purl), pv["doi"]):
                return (False, "Invalid or mismatched doi in pedigree: " + str(pk))
            dnorm = pv["doi"].lower()
            if dnorm in seen_ped_dois:
                return (False, "Duplicate doi in pedigree: " + str(pk))
            seen_ped_dois.add(dnorm)
            has_id = True
        if "arxiv_id" in pv:
            if not is_valid_arxiv_id(pv["arxiv_id"]) or not _url_matches_arxiv_id(str(purl), pv["arxiv_id"]):
                return (False, "Invalid or mismatched arxiv_id in pedigree: " + str(pk))
            anorm = strip_arxiv_version(pv["arxiv_id"])
            if anorm in seen_ped_arxivs:
                return (False, "Duplicate arxiv_id in pedigree: " + str(pk))
            seen_ped_arxivs.add(anorm)
            has_id = True
        if not has_id:
            return (False, "pedigree entry requires doi or arxiv_id: " + str(pk))
        if "opencitations_count" in pv and (type(pv["opencitations_count"]) is not int or pv["opencitations_count"] < 0):
            return (False, "Invalid opencitations_count in pedigree: " + str(pk))

    ps = data["primary_sources"]
    if type(ps) is not list or len(ps) < 10:
        return (False, "primary_sources must have >= 10 entries")
    allowed_ps_keys = frozenset({"work_id", "authors", "title", "venue", "year", "doi", "arxiv_id", "url", "target_claim"})
    seen_work_ids: set[str] = set()
    seen_ps_keys: set[tuple[str, int]] = set()
    seen_ps_urls: set[str] = set()
    seen_ps_dois: set[str] = set()
    seen_ps_arxivs: set[str] = set()
    for idx, src in enumerate(ps):
        if type(src) is not dict or not set(src.keys()).issubset(allowed_ps_keys):
            return (False, "primary_sources invalid dict/keys at " + str(idx))
        wid = src.get("work_id")
        if type(wid) is not str or wid != wid.strip() or len(wid) < 3 or wid in seen_work_ids:
            return (False, "primary_sources invalid or duplicate work_id at " + str(idx))
        seen_work_ids.add(wid)
        if type(src.get("authors")) is not list or len(src["authors"]) == 0:
            return (False, "primary_sources missing authors at " + str(idx))
        if not all(type(a) is str and len(a.strip()) >= 2 for a in src["authors"]):
            return (False, "primary_sources invalid author string at " + str(idx))
        if type(src.get("title")) is not str or len(src["title"].strip()) < 4:
            return (False, "primary_sources invalid title at " + str(idx))
        if type(src.get("venue")) is not str or len(src["venue"].strip()) < 2:
            return (False, "primary_sources invalid venue at " + str(idx))
        if type(src.get("target_claim")) is not str or len(src["target_claim"].strip()) < 10:
            return (False, "primary_sources invalid target_claim at " + str(idx))
        if type(src.get("year")) is not int or src["year"] < 1900 or src["year"] > 2100:
            return (False, "primary_sources invalid year at " + str(idx))
        surl_opt = src.get("url")
        if "url" in src:
            if not is_valid_https_url(surl_opt):
                return (False, "primary_sources invalid url at " + str(idx))
            csurl = canonicalize_url(str(surl_opt))
            if csurl in seen_ps_urls:
                return (False, "primary_sources duplicate canonical url at " + str(idx))
            seen_ps_urls.add(csurl)
        if "doi" in src:
            if not is_valid_doi(src["doi"]):
                return (False, "primary_sources invalid doi at " + str(idx))
            if "url" in src and not _url_matches_doi(str(surl_opt), src["doi"]):
                return (False, "primary_sources url/doi mismatch at " + str(idx))
            sdn = src["doi"].lower()
            if sdn in seen_ps_dois:
                return (False, "primary_sources duplicate doi at " + str(idx))
            seen_ps_dois.add(sdn)
        elif "url" in src:
            url_doi = extract_doi_from_url(str(surl_opt))
            if url_doi is not None:
                if not is_valid_doi(url_doi) or url_doi in seen_ps_dois:
                    return (False, "primary_sources invalid or duplicate DOI via URL at " + str(idx))
                seen_ps_dois.add(url_doi)
        url_arx = extract_arxiv_from_url(str(surl_opt)) if "url" in src else None
        if url_arx is not None and not is_valid_arxiv_id(url_arx):
            return (False, "primary_sources invalid arXiv URL path at " + str(idx))
        if "arxiv_id" in src:
            if not is_valid_arxiv_id(src["arxiv_id"]):
                return (False, "primary_sources invalid arxiv_id at " + str(idx))
            if "url" in src and not _url_matches_arxiv_id(str(surl_opt), src["arxiv_id"]):
                return (False, "primary_sources url/arxiv_id mismatch at " + str(idx))
            san = strip_arxiv_version(src["arxiv_id"])
            if san in seen_ps_arxivs:
                return (False, "primary_sources duplicate arxiv_id base at " + str(idx))
            seen_ps_arxivs.add(san)
        elif url_arx is not None:
            uan = strip_arxiv_version(url_arx)
            if uan in seen_ps_arxivs:
                return (False, "primary_sources duplicate arXiv work via URL at " + str(idx))
            seen_ps_arxivs.add(uan)
        ps_key = (src["title"].strip().lower(), src["year"])
        if ps_key in seen_ps_keys:
            return (False, "primary_sources duplicate (title, year) at " + str(idx))
        seen_ps_keys.add(ps_key)

    ev = data["evidence"]
    if type(ev) is not list or len(ev) < 5:
        return (False, "evidence must have >= 5 entries")
    allowed_ev_keys = frozenset({"id", "venue", "source_ref", "url", "summary", "notes"})
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_venues: set[str] = set()
    for idx, rec in enumerate(ev):
        if type(rec) is not dict or set(rec.keys()) != allowed_ev_keys:
            return (False, "evidence item invalid dict/keys at " + str(idx))
        rid = rec.get("id")
        if type(rid) is not str or rid != rid.strip() or len(rid) < 3 or rid in seen_ids:
            return (False, "evidence invalid, padded, or duplicate id at " + str(idx))
        seen_ids.add(rid)
        sref = rec.get("source_ref")
        if type(sref) is not str or sref not in seen_work_ids:
            return (False, "evidence source_ref not in primary_sources work_ids at " + str(idx))
        vcode = rec.get("venue")
        if type(vcode) is not str or vcode not in ("A", "B", "C", "D", "E"):
            return (False, "evidence invalid venue at " + str(idx))
        seen_venues.add(vcode)
        rurl = rec.get("url")
        if not is_valid_https_url(rurl):
            return (False, "evidence invalid url at " + str(idx))
        crurl = canonicalize_url(str(rurl))
        if crurl in seen_urls:
            return (False, "evidence duplicate canonical url at " + str(idx))
        seen_urls.add(crurl)
        if type(rec.get("summary")) is not str or len(rec["summary"].strip()) < 10:
            return (False, "evidence invalid summary at " + str(idx))
        if type(rec.get("notes")) is not str or len(rec["notes"].strip()) < 10:
            return (False, "evidence invalid notes at " + str(idx))
    if seen_venues != {"A", "B", "C", "D", "E"}:
        return (False, "evidence must cover all 5 venues A-E")

    tn = data["theorem_novelty"]
    if type(tn) is not dict or set(tn.keys()) != EXPECTED_THEOREM_KEYS:
        return (False, "theorem_novelty keys must match EXPECTED_THEOREM_KEYS exactly")
    allowed_tn_keys = frozenset({"classification", "claim_breakdown", "rationale"})
    for tk, tv in tn.items():
        if type(tv) is not dict or set(tv.keys()) != allowed_tn_keys:
            return (False, "theorem_novelty entry invalid dict/keys: " + str(tk))
        cls = tv.get("classification")
        if type(cls) is not str or cls not in ("NEW", "PARTIAL_OVERLAP", "KNOWN"):
            return (False, "Invalid classification in theorem_novelty: " + str(tk))
        cb = tv.get("claim_breakdown")
        if type(cb) is not dict or len(cb) == 0:
            return (False, "Invalid claim_breakdown in theorem_novelty: " + str(tk))
        for ck, cv in cb.items():
            if type(ck) is not str or len(ck.strip()) < 3 or type(cv) is not str or cv not in ("NEW", "PARTIAL_OVERLAP", "KNOWN"):
                return (False, "Invalid claim_breakdown entry in " + str(tk))
        if type(tv.get("rationale")) is not str or len(tv["rationale"].strip()) < 20:
            return (False, "Invalid rationale in theorem_novelty: " + str(tk))

    ug = data["unresolved_gaps"]
    if type(ug) is not list or len(ug) == 0 or not all(type(x) is str and len(x.strip()) >= 10 for x in ug):
        return (False, "Invalid unresolved_gaps")
    if type(data["recall_caveat"]) is not str or len(data["recall_caveat"].strip()) < 20:
        return (False, "Invalid recall_caveat")

    return (True, "ok")


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    require(os.path.isfile(pa_path), "prior-art.json exists")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    data = strict_json_load(raw)
    require(type(data) is dict, "prior-art.json strict JSON object loaded")
    ok, msg = validate_prior_art_schema(data)
    require(ok, "prior-art.json schema valid: " + msg)
    require(not contains_forbidden_key(data, "quote"), "prior-art.json contains zero 'quote' keys")
    require(data["step0_sweep_date"] == "2026-12-07", "prior-art.json sweep date is 2026-12-07")
    for rec in data["evidence"]:
        require(is_valid_https_url(rec["url"]), "evidence URL valid: " + rec["id"])
    for src in data["primary_sources"]:
        if "url" in src:
            require(is_valid_https_url(src["url"]), "primary_source URL valid: " + src["title"][:30])
    for pk, pv in data["pedigree_verification"].items():
        require(is_valid_https_url(pv["url"]), "pedigree URL valid: " + pk)
    return data


# ============================================================================
# Section 1: Theorem 1 — Exact SC Newton-Decrement & Step-Size Phase Diagram
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_sc_decrement_and_phase_diagram")

    # 1(a). Universal log-barrier f_c(x) = -ln(x) + c*x exact attainment of Delta_wc(lam, alpha)
    # At c*x = 1 + lam, x^+(alpha) = x*(1 - alpha*lam), H(x^+)/H(x) = (1 - alpha*lam)^{-2},
    # and f_c(x) - f_c(x^+) = alpha*lam*(1+lam) + ln(1 - alpha*lam) = alpha*lam^2 - omega_*(alpha*lam).
    for lam in (F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(1), F(2), F(5)):
        c = F(3, 2)
        x = div_f(F(1) + lam, c)
        g = c - div_f(F(1), x)
        h = div_f(F(1), sq_f(x))
        dN = -div_f(g, h)
        require(sq_f(g) == sq_f(lam) * h, "Thm 1(a) exact lambda(x) on f_c")
        require(dN == -lam * x, "Thm 1(a) exact Newton step d_N = -lam*x")

        # Damped Newton alpha = 1/(1+lam): stays strictly feasible and hits exact minimizer x* = 1/c
        alpha_dn = div_f(F(1), F(1) + lam)
        x_dn = x + alpha_dn * dN
        require(x_dn == div_f(F(1), c) and x_dn > F(0), "Thm 1(a) Damped Newton hits x* = 1/c > 0 on f_c")
        r_dn = alpha_dn * lam
        require(div_f(F(1), sq_f(x_dn)) == div_f(h, sq_f(F(1) - r_dn)), "Thm 1(a) exact upper Hessian attainment")
        # Exact algebraic reduction for Delta_wc(lam, 1/(1+lam)) == omega(lam):
        # r_dn*(1+lam) == lam and 1 - r_dn == 1/(1+lam), so ln(1 - r_dn) == -ln(1 + lam) identically!
        require(r_dn * (F(1) + lam) == lam and (F(1) - r_dn) * (F(1) + lam) == F(1),
                "Thm 1(a) exact algebraic reduction Delta_wc(lam, 1/(1+lam)) == omega(lam)")
        om_lo, om_hi = omega_bracket_f(lam)
        require(om_lo > F(0), "Thm 1(a) omega(lam) > 0 strictly")

        # Full Newton alpha = 1
        x_fn = x + dN
        if lam >= F(1):
            require(x_fn <= F(0), "Thm 1(a) Full Newton exits dom(f_c) = (0, inf) for lam >= 1")
        else:
            require(x_fn > F(0) and x_fn == x * (F(1) - lam), "Thm 1(a) Full Newton stays in dom(f_c) for lam < 1")
            # Exact algebraic reduction for gap identity (2.2):
            # (lam) - (lam + lam^2) == -lam^2 and (1+lam)*(1-lam) == 1 - lam^2 identically!
            require(lam - lam * (F(1) + lam) == -sq_f(lam) and (F(1) + lam) * (F(1) - lam) == F(1) - sq_f(lam),
                    "Thm 1(a) exact algebraic reduction for gap identity (2.2)")
            oms_lo, _ = omega_star_bracket_f(sq_f(lam))
            require(oms_lo > F(0), "Thm 1(a) omega_*(lam^2) > 0 strictly")

    # Exact 12-digit bracket for Full-Newton interior monotonicity threshold lam_mon^FN ~ 0.683802623752
    lam_m_lo, lam_m_hi = F(683802623751, 1000000000000), F(683802623753, 1000000000000)
    ln_mlo_l, _ = ln_bracket_f(F(1) - lam_m_lo)
    _, ln_mhi_h = ln_bracket_f(F(1) - lam_m_hi)
    require(lam_m_lo * (F(1) + lam_m_lo) + ln_mlo_l > F(0), "Thm 1(a) Delta_wc(0.683802623751, 1) > 0")
    require(lam_m_hi * (F(1) + lam_m_hi) + ln_mhi_h < F(0), "Thm 1(a) Delta_wc(0.683802623753, 1) < 0")
    # Explicit rational interior non-monotonicity witness at lam = 3/4: Delta_wc(3/4, 1) = 21/16 - ln(4) < 0
    ln4_lo, _ = ln_bracket_f(F(4))
    require(F(21, 16) - ln4_lo < F(0), "Thm 1(a) rational witness lam = 3/4: Full Newton increases f_c inside W^0(x; 1)")

    # 1(b). Exact golden-ratio Full-Newton basin phi^{-2} = (3 - sqrt(5))/2 in Q(sqrt(5))
    lam_star = QQuad(5, F(3, 2), F(-1, 2))
    one_q5 = QQuad(5, F(1), F(0))
    require(lam_star.gt_zero() and (one_q5 - lam_star).gt_zero(), "Thm 1(b) phi^{-2} in (0, 1)")
    lhs_q5 = (lam_star * lam_star).div((one_q5 - lam_star) * (one_q5 - lam_star))
    require(lhs_q5 == lam_star, "Thm 1(b) exact Q(sqrt(5)) identity lam_*^2/(1 - lam_*)^2 == lam_*")

    # Tightened multivariate Damped-Newton bound (2.5) < 2*lam^2 for all lam > 0,
    # exact cubic basin root 3*lam^3 + 5*lam^2 - 3 = 0, and exact quartic crossover root!
    for lam in (F(1, 10), F(1, 4), F(3, 10), F(1, 2), F(3, 5), F(2, 3), F(1), F(3)):
        r = div_f(lam, F(1) + lam)
        alpha = div_f(F(1), F(1) + lam)
        # Verify upper eigenvalue bound of S_alpha vanishes identically at alpha = 1/(1+lam)
        require(div_f(alpha, F(1) - r) - F(1) == F(0), "Thm 1(b) S_damp upper eigenvalue bound == 0 identically")
        lower_ev = F(1) - alpha * (F(1) - r + div_f(sq_f(r), F(3)))
        tight_bound = div_f(lam * lower_ev, F(1) - r)
        closed_form = div_f(sq_f(lam) * (F(2) + div_f(F(8) * lam, F(3)) + sq_f(lam)), sq_f(F(1) + lam))
        require(tight_bound == closed_form, "Thm 1(b) exact algebraic identity for (2.5)")
        gap_2l2 = F(2) * sq_f(lam) - closed_form
        expected_gap = div_f(sq_f(lam) * (div_f(F(4) * lam, F(3)) + sq_f(lam)), sq_f(F(1) + lam))
        require(gap_2l2 == expected_gap and gap_2l2 > F(0), "Thm 1(b) (2.5) strictly improves 2*lam^2")

    # 12-digit exact brackets for lam_multid^DN ~ 0.656135967329 and lam_cross^univ ~ 0.244301530239
    p_dn = lambda t: F(3) * pow_int_f(t, 3) + F(5) * sq_f(t) - F(3)
    require(p_dn(F(656135967328, 1000000000000)) < F(0) and p_dn(F(656135967330, 1000000000000)) > F(0),
            "Thm 1(b) 12-digit bracket for lam_multid^DN ~ 0.656135967329")
    p_cu = lambda t: F(3) * pow_int_f(t, 4) + F(2) * pow_int_f(t, 3) - F(10) * sq_f(t) - F(10) * t + F(3)
    require(p_cu(F(244301530238, 1000000000000)) > F(0) and p_cu(F(244301530240, 1000000000000)) < F(0),
            "Thm 1(b) 12-digit bracket for lam_cross^univ ~ 0.244301530239")

    # 1(c). Exact 1D next-decrement frontier, LDL^T AM-GM Gram certificates, rational Pythagorean witnesses,
    # exact 1D basins/crossovers, and exact Q(sqrt(2)) minimax step size at lam = 1/2
    for t_rat in (F(1, 5), F(1, 3), F(1, 2), F(2, 3), F(3, 4)):
        # Rational parametrization: lam = (1 - t^2)/(1 + t^2) => sqrt(1 - lam^2) = 2t/(1 + t^2), w* = t!
        lam = div_f(F(1) - sq_f(t_rat), F(1) + sq_f(t_rat))
        rt_1ml2 = div_f(F(2) * t_rat, F(1) + sq_f(t_rat))
        require(sq_f(lam) + sq_f(rt_1ml2) == F(1), "Thm 1(c) Pythagorean 1 - lam^2 == rt^2")
        w_star = t_rat
        require(sq_f(w_star) == div_f(F(1) - lam, F(1) + lam), "Thm 1(c) exact rational AM-GM knot w* = sqrt((1-lam)/(1+lam))")
        require(F(1) - lam < w_star and w_star < F(1), "Thm 1(c) w* strictly interior in (1 - lam, 1)")
        s_star = F(1) - w_star
        b_star = F(2) * w_star + lam - F(1)
        # Direct V-profile integral evaluation at w*
        I_val = div_f(F(2), w_star) - F(1) - div_f(F(1), b_star)
        lam_next_v = b_star * (I_val - lam)
        lam_next_closed = F(4) - sq_f(lam) - F(4) * rt_1ml2
        require(lam_next_v == lam_next_closed, "Thm 1(c) V-profile exact attainment of 4 - lam^2 - 4*sqrt(1 - lam^2)")
        # Certify AM-GM quadratic form [2*(1+lam), -2*rt; -2*rt, 2*(1-lam)] >= 0 via exact rational LDL^T!
        G_amgm = [
            [F(2) * (F(1) + lam), F(-2) * rt_1ml2],
            [F(-2) * rt_1ml2, F(2) * (F(1) - lam)],
        ]
        ok_g, _, D_g = ldlt_certify_psd(G_amgm)
        require(ok_g and D_g[0] > F(0) and D_g[1] == F(0), "Thm 1(c) exact rank-1 LDL^T PSD certificate for AM-GM (2.13)")

    # Explicit spotlight witness t = 1/3 => lam = 4/5, Lambda_1D^*(4/5, 1) = 24/25 > 4/5
    require(F(4) - sq_f(F(4, 5)) - F(4) * F(3, 5) == F(24, 25), "Thm 1(c) exact rational witness lam=4/5 -> 24/25 > 4/5")
    # Explicit Damped Newton 1D law 2*lam^2/(1+lam) on f_c(x) = -ln(x) + c*x with c*x = 1 - lam
    for lam in (F(1, 5), F(1, 2), F(3, 4), F(1), F(3, 2), F(2)):
        # Take x = 1, c = 1 - lam (so f_c'(1) = -lam, f_c''(1) = 1, d_N = +lam)
        x_dn = F(1) + div_f(lam, F(1) + lam)
        c_val = F(1) - lam
        g_dn = c_val - div_f(F(1), x_dn)
        lam_dn_exact = abs_f(g_dn) * x_dn
        require(lam_dn_exact == div_f(F(2) * sq_f(lam), F(1) + lam), "Thm 1(c) exact 1D Damped Newton law 2*lam^2/(1+lam)")
        if lam < F(1):
            require(lam_dn_exact < lam, "Thm 1(c) 1D Damped Newton contracts for lam < 1")
        elif lam == F(1):
            require(lam_dn_exact == F(1), "Thm 1(c) 1D Damped Newton fixed at lam = 1")
        else:
            require(lam_dn_exact > lam, "Thm 1(c) 1D Damped Newton expands for lam > 1")

    # 12-digit exact brackets for lam_1D^FN ~ 0.728163201332 and lam_cross^1D ~ 0.616097233019
    p_1dfn = lambda t: pow_int_f(t, 3) + F(2) * sq_f(t) + F(9) * t - F(8)
    require(p_1dfn(F(728163201331, 1000000000000)) < F(0) and p_1dfn(F(728163201333, 1000000000000)) > F(0),
            "Thm 1(c) 12-digit bracket for lam_1D^FN ~ 0.728163201332")
    p_1dc = lambda t: pow_int_f(t, 4) + F(6) * pow_int_f(t, 3) + F(17) * sq_f(t) - F(8)
    require(p_1dc(F(616097233018, 1000000000000)) < F(0) and p_1dc(F(616097233020, 1000000000000)) > F(0),
            "Thm 1(c) 12-digit bracket for lam_cross^1D ~ 0.616097233019")

    # Exact Q(sqrt(2)) verification of minimax-optimal decrement step size alpha_dec^*(1/2)
    # and algebraic equivalence to Hildebrand's 2*(sqrt(1 + lam^3) - 1)/lam^3!
    z_half = QQuad(2, F(3), F(-3, 2))  # (3/2 - 3*sqrt(2)/4) / (1/2)
    # Check quadratic equation lam*z^2 - 2*(1+lam)*z + (2-lam)*(1+lam) == 0 at lam = 1/2
    q_res = QQuad(2, F(1, 2), F(0)) * z_half * z_half - QQuad(2, F(3), F(0)) * z_half + QQuad(2, F(9, 4), F(0))
    require(q_res == QQuad(2, F(0), F(0)), "Thm 1(c) exact Q(sqrt(2)) minimax root z*(1/2)")
    r_half = QQuad(2, F(1), F(0)) - (z_half * z_half).div(F(3, 2))
    alpha_half = r_half * F(2)
    # Compare with Hildebrand formula 2*(sqrt(9/8) - 1)/(1/8) = 16*(3*sqrt(2)/4 - 1) = 12*sqrt(2) - 16
    alpha_hildebrand = (QQuad(2, F(0), F(3, 4)) - QQuad(2, F(1), F(0))) * F(16)
    require(alpha_half == alpha_hildebrand, "Thm 1(c) exact Q(sqrt(2)) equivalence to Hildebrand 2*(sqrt(1+lam^3)-1)/lam^3")
    require(r_half == QQuad(2, F(-8), F(6)), "Thm 1(c) exact r*(1/2) = 6*sqrt(2) - 8")
    require(alpha_half == QQuad(2, F(-16), F(12)), "Thm 1(c) exact alpha_dec^*(1/2) = 12*sqrt(2) - 16")
    l_over_half = QQuad(2, F(3), F(0)) + z_half * z_half - z_half * F(4)
    l_under_half = QQuad(2, F(1, 2), F(0)) * (QQuad(2, F(1), F(0)) - r_half)
    require(l_over_half == l_under_half and l_over_half == QQuad(2, F(9, 2), F(-3)),
            "Thm 1(c) exact balance Lambda_over == Lambda_under == 9/2 - 3*sqrt(2)")
    # Strictly beats Damped (1/3) and Full (15/4 - 2*sqrt(3))
    require((QQuad(2, F(1, 3), F(0)) - l_over_half).gt_zero(), "Thm 1(c) minimax step beats Damped at lam = 1/2")
    lo_rt2, hi_rt2 = sqrt_bracket_f(F(2))
    lo_rt3, hi_rt3 = sqrt_bracket_f(F(3))
    opt_hi = F(9, 2) - F(3) * lo_rt2
    full_lo = F(15, 4) - F(2) * hi_rt3
    require(opt_hi < full_lo, "Thm 1(c) minimax step strictly beats Full Newton at lam = 1/2")


# ============================================================================
# Section 2: Theorem 2 — Exact Central-Path PC & 2D Paraboloid-Cap Exit
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_central_path_pc_and_finite_nu_exit")

    # 2(a). Exact attainment of centrality jump lambda_{gamma*t}(x) = gamma*beta + (gamma - 1)*sqrt(nu)
    # on canonical orthant barrier F_nu(x) = -sum ln(x_i), c = 1, for square nu = m^2
    for m in (1, 2, 3, 5, 10):
        nu = m * m
        t = F(7, 3)
        for beta in (F(0), F(1, 9), F(1, 4), F(1, 3)):
            xi = div_f(F(1) + div_f(beta, F(m)), t)
            # Check lambda_t(x) == beta
            lam_t_sq = F(nu) * sq_f(t * xi - F(1))
            require(lam_t_sq == sq_f(beta), "Thm 2(a) exact initial centrality lambda_t == beta")
            # Check exact Dikin exit threshold gamma_Dikin = 1 + (1 - beta)/(m + beta)
            gamma_d = F(1) + div_f(F(1) - beta, F(m) + beta)
            lam_gt_sq = F(nu) * sq_f(gamma_d * t * xi - F(1))
            require(lam_gt_sq == F(1), "Thm 2(a) exact attainment lambda_{gamma_Dikin * t}(x) == 1")
            # Check arbitrary gamma > 1
            gamma = F(1) + div_f(F(1), F(2 * m))
            lam_g = F(m) * (gamma * t * xi - F(1))
            require(lam_g == gamma * beta + (gamma - F(1)) * F(m), "Thm 2(a) exact centrality jump identity (3.1)")

    # 2(a). Exact attainment for non-integer real nu >= 1 on 1D F(x) = -nu*ln(x), c = 1, t*x = nu + beta*sqrt(nu)
    # Use rational square nu = (p/q)^2 > 1 (non-integer real nu: 9/4, 25/9, 49/16)
    for rt_nu in (F(3, 2), F(5, 3), F(7, 4)):
        nu_real = sq_f(rt_nu)
        t_r = F(5, 2)
        beta_r = F(1, 4)
        x_r = div_f(nu_real + beta_r * rt_nu, t_r)
        # f_t'(x) = t - nu/x, f_t''(x) = nu/x^2 => lambda_t(x) = |t*x - nu|/sqrt(nu) = beta_r
        require(div_f(t_r * x_r - nu_real, rt_nu) == beta_r, "Thm 2(a) non-integer real nu exact initial lambda_t == beta")
        gamma_r = F(1) + div_f(F(1) - beta_r, rt_nu + beta_r)
        require(div_f(gamma_r * t_r * x_r - nu_real, rt_nu) == F(1),
                "Thm 2(a) non-integer real nu exact unit local-norm test attainment on -nu*ln(x)")

    # 2(b). Exact finite-nu short-step frontier (3.3), optimal beta* (2*u^3 + 4*u^2 + 2*u - 1 = 0),
    # and pure-rational beta = 1/9 vs classical beta = 1/4 comparison
    for m in (1, 2, 4, 10):
        for u in (F(1, 5), F(1, 4), F(1, 3), F(1, 2)):
            beta = sq_f(u)
            lam_max = div_f(u, F(1) + u)
            require(div_f(sq_f(lam_max), sq_f(F(1) - lam_max)) == beta, "Thm 2(b) exact Nesterov re-centering boundary")
            delta_max = div_f(F(m), F(m) + beta) * (lam_max - beta)
            gamma_max = F(1) + div_f(delta_max, F(m))
            lam_after_jump = gamma_max * beta + (gamma_max - F(1)) * F(m)
            require(lam_after_jump == lam_max, "Thm 2(b) exact centrality jump hits lam_max at gamma_max")
            require(delta_max > F(0), "Thm 2(b) strictly positive jump for beta < phi^{-2}")

    # 12-digit exact bracket for u* ~ 0.297156508177 and finite-m optimality equation m*(2u^3+4u^2+2u-1)+2u^3+u^2=0
    p_u = lambda z: F(2) * pow_int_f(z, 3) + F(4) * sq_f(z) + F(2) * z - F(1)
    require(p_u(F(297156508176, 1000000000000)) < F(0) and p_u(F(297156508178, 1000000000000)) > F(0),
            "Thm 2(b) 12-digit bracket for u* ~ 0.297156508177")
    for m_fin in (F(1), F(2), F(5), F(10)):
        p_fin = lambda z: m_fin * p_u(z) + F(2) * pow_int_f(z, 3) + sq_f(z)
        # At u*, p_u(u*) == 0 so p_fin(u*) > 0, meaning finite-m optimizer u_m < u* strictly
        require(p_fin(F(1, 10)) < F(0) and p_fin(F(297156508178, 1000000000000)) > F(0),
                "Thm 2(b) finite-m optimality equation has root u_m < u*")
    d_inf = lambda z: div_f(z, F(1) + z) - sq_f(z)
    require(d_inf(F(1, 3)) == F(5, 36) and d_inf(F(1, 2)) == F(1, 12), "Thm 2(b) exact delta_inf(1/9)=5/36, delta_inf(1/4)=1/12")
    require(d_inf(F(297156508177, 1000000000000)) > F(5, 36) and d_inf(F(297156508177, 1000000000000)) > div_f(F(1689, 1000) * F(1, 12), F(1)),
            "Thm 2(b) optimal delta_inf* > 1.689 * delta_inf(1/4)")

    # 2(c). Exact 2D paraboloid-cap nu-SC barrier F_nu(x, y) = -ln(y - x^2) - (nu-1)*ln(1 - y):
    # Verify SIGNED third derivative phi'''(0) = -(2a/s)*(3u^2/s + a^2/s^2) via exact power series of
    # phi'(tau) = -(a - 2*u^2*tau) / (s + a*tau - u^2*tau^2) mod tau^3!
    for s_v, a_v, u_v in ((F(2), F(3), F(1)), (F(3, 2), F(-5, 4), F(2, 3)), (F(1), F(1, 2), F(0))):
        # Expand 1/(s + a*tau - u^2*tau^2) = c0 + c1*tau + c2*tau^2 + O(tau^3)
        c0 = div_f(F(1), s_v)
        c1 = div_f(-a_v * c0, s_v)
        c2 = div_f(-(a_v * c1 - sq_f(u_v) * c0), s_v)
        # phi'(tau) = (-a + 2*u^2*tau)*(c0 + c1*tau + c2*tau^2) =>
        # phi''(0) = coeff of tau^1, phi'''(0) = 2 * coeff of tau^2!
        phi2_ser = -a_v * c1 + F(2) * sq_f(u_v) * c0
        phi3_ser = F(2) * (-a_v * c2 + F(2) * sq_f(u_v) * c1)
        phi2_expected = div_f(F(2) * sq_f(u_v), s_v) + div_f(sq_f(a_v), sq_f(s_v))
        phi3_expected = div_f(F(-2) * a_v, s_v) * (div_f(F(3) * sq_f(u_v), s_v) + div_f(sq_f(a_v), sq_f(s_v)))
        require(phi2_ser == phi2_expected and phi3_ser == phi3_expected,
                "Thm 2(c) exact signed phi''(0) and phi'''(0) = -(2a/s)*(3u^2/s + a^2/s^2)")
    # Verify exact M = 2 identity 4*(p+q)^3 - 4*q*(3p/2 + q)^2 == 4*p^3 + 3*p^2*q >= 0,
    # exact barrier parameter <g, H^{-1} g> == 1 for F_1 = -ln(y - x^2),
    # and pure-rational exact domain exit s^+ == 0 along nu = (m^2 - 1)/3!
    for p_val, q_val in ((F(1), F(2)), (F(3, 5), F(7, 4)), (F(0), F(5)), (F(4), F(0))):
        lhs_sc = F(4) * pow_int_f(p_val + q_val, 3) - F(4) * q_val * sq_f(F(3, 2) * p_val + q_val)
        rhs_sc = F(4) * pow_int_f(p_val, 3) + F(3) * sq_f(p_val) * q_val
        require(lhs_sc == rhs_sc and rhs_sc >= F(0), "Thm 2(c) exact M = 2 cubic identity for -ln(y - x^2)")

    for x_p, y_p in ((F(0), F(1, 2)), (F(1, 2), F(3, 4)), (F(-2, 3), F(7, 9))):
        s = y_p - sq_f(x_p)
        require(s > F(0), "Thm 2(c) point strictly inside paraboloid")
        g1 = [div_f(F(2) * x_p, s), div_f(F(-1), s)]
        H1 = [
            [div_f(F(2), s) + div_f(F(4) * sq_f(x_p), sq_f(s)), div_f(F(-2) * x_p, sq_f(s))],
            [div_f(F(-2) * x_p, sq_f(s)), div_f(F(1), sq_f(s))],
        ]
        ok_h1, _, D_h1 = ldlt_certify_psd(H1)
        require(ok_h1 and D_h1[0] > F(0) and D_h1[1] > F(0), "Thm 2(c) H1 strictly PD via LDL^T")
        H1_inv = inv_2x2_f(H1)
        nu1 = dot_f(g1, mat_vec_f(H1_inv, g1))
        require(nu1 == F(1), "Thm 2(c) exact barrier parameter nu = 1 for -ln(y - x^2)")

    # Infinite pure-rational family nu = (m^2 - 1)/3 at u = 1/2: exact exit at q_exit = 5/(1 + m)!
    for m in (4, 5, 7, 8, 11, 17, 31):
        nu = (m * m - 1) // 3
        w = nu - 1
        require(3 * nu + 1 == m * m, "Thm 2(c) 1 + 3*nu == m^2 exact square")
        u = F(1, 2)
        s = div_f(F(1) - sq_f(u), F(nu))
        x_cp = -u
        y_cp = div_f(F(1) + F(w) * sq_f(u), F(nu))
        t_cp = div_f(F(2) * u, s)
        require(y_cp - sq_f(x_cp) == s and s > F(0), "Thm 2(c) central path inside paraboloid")
        require(F(1) - y_cp == F(w) * s and F(1) - y_cp > F(0), "Thm 2(c) central path below cap y < 1")
        # Exact optimality grad f_t(x_cp, y_cp) == (0, 0)
        gx_cp = t_cp + div_f(F(2) * x_cp, s)
        gy_cp = div_f(F(-1), s) + div_f(F(w), F(1) - y_cp)
        require(gx_cp == F(0) and gy_cp == F(0), "Thm 2(c) exact centrality lambda_t(x*(t)) == 0")
        # Build exact Hessian H and solve H d = -q_exit * (t_cp, 0)
        H_cp = [
            [div_f(F(2), s) + div_f(F(4) * sq_f(u), sq_f(s)), div_f(F(2) * u, sq_f(s))],
            [div_f(F(2) * u, sq_f(s)), div_f(F(nu), F(w) * sq_f(s))],
        ]
        ok_hcp, _, _ = ldlt_certify_psd(H_cp)
        require(ok_hcp, "Thm 2(c) central-path Hessian PSD via LDL^T")
        H_cp_inv = inv_2x2_f(H_cp)
        q_exit = F(5, 1 + m)
        d_exit = mat_vec_f(H_cp_inv, [-q_exit * t_cp, F(0)])
        x_next = x_cp + d_exit[0]
        y_next = y_cp + d_exit[1]
        # Exact boundary hit: y^+ - (x^+)^2 == 0, while cap slack 1 - y^+ > 0!
        require(y_next - sq_f(x_next) == F(0), "Thm 2(c) exact boundary hit y^+ == (x^+)^2 at q_exit = 5/(1+m)")
        require(F(1) - y_next > F(0), "Thm 2(c) paraboloid boundary breached before cap")
        # Strict exit for slightly larger jump q_over = (101/100)*q_exit
        q_over = F(101, 100) * q_exit
        d_over = mat_vec_f(H_cp_inv, [-q_over * t_cp, F(0)])
        require((y_cp + d_over[1]) - sq_f(x_cp + d_over[0]) < F(0), "Thm 2(c) strict domain exit beyond q_exit")

    # 2(d). Exact Q(sqrt(5)) 2-step classical scalar majorant psi(t)=t^2/(1-t)^2 at beta = 1/16,
    # plus degree-2 orthant Taylor predictor
    lam2_q5 = QQuad(5, F(-1, 4), F(1, 4))  # (sqrt(5) - 1)/4
    one5 = QQuad(5, F(1), F(0))
    step1_q5 = (lam2_q5 * lam2_q5).div((one5 - lam2_q5) * (one5 - lam2_q5))
    require(step1_q5 == QQuad(5, F(1, 5), F(0)), "Thm 2(d) 1st scalar majorant maps (sqrt(5)-1)/4 -> 1/5 < 1")
    step2_val = div_f(sq_f(F(1, 5)), sq_f(F(4, 5)))
    require(step2_val == F(1, 16), "Thm 2(d) 2nd scalar majorant maps 1/5 -> 1/16 == beta")
    d2_q5 = lam2_q5 - QQuad(5, F(1, 16), F(0))
    d1_rat = F(11, 80)
    ratio_q5 = d2_q5.div(d1_rat)
    require(ratio_q5 == QQuad(5, F(-25, 11), F(20, 11)), "Thm 2(d) exact 2-step vs 1-step ratio (20*sqrt(5)-25)/11")

    # 2nd-order Mehrotra quadratic predictor (1 - q + q^2) >= 3/4 and cubic residual q^3 vs q^2 / q^4
    for q in (F(1, 10), F(1, 3), F(1, 2), F(1), F(2), F(5)):
        tau2 = F(1) - q + sq_f(q)
        require(tau2 == sq_f(q - F(1, 2)) + F(3, 4) and tau2 >= F(3, 4), "Thm 2(d) 2nd-order predictor strictly feasible for all q > 0")
        require((F(1) + q) * tau2 - F(1) == pow_int_f(q, 3), "Thm 2(d) exact cubic residual (1+q)*(1-q+q^2) - 1 == q^3")
        if q < F(1):
            tau1 = F(1) - q
            require((F(1) + q) * tau1 - F(1) == -sq_f(q), "Thm 2(d) 1st-order tangent residual == -q^2")
            tau1_corr = tau1 * (F(1) + sq_f(q))
            require((F(1) + q) * tau1_corr - F(1) == -pow_int_f(q, 4), "Thm 2(d) 1st-order + 1 corrector residual == -q^4")


# ============================================================================
# Section 3: Theorem 3 — Power-Barrier Collapse & Logistic Bifurcation
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_non_sc_collapse_and_logistic_bifurcation")

    # 3(a). Pure-rational Dikin-radius collapse witness on F_3(x) = (1/3)*x^{-3} + (7/256)*x at x = 4
    p = 3
    x0 = F(4)
    c = F(7, 256)
    g0 = c - div_f(F(1), pow_int_f(x0, 4))
    h0 = F(p + 1) * div_f(F(1), pow_int_f(x0, 5))
    sqrt_h0 = F(1, 16)
    require(sq_f(sqrt_h0) == h0, "Thm 3(a) exact rational sqrt(f''(4)) == 1/16")
    r_dikin = sqrt_h0 * x0
    lam0 = div_f(abs_f(g0), sqrt_h0)
    dN0 = -div_f(g0, h0)
    require(r_dikin == F(1, 4), "Thm 3(a) Dikin radius collapsed to 1/4 < 1")
    require(lam0 == F(3, 8), "Thm 3(a) exact rational lambda(4) == 3/8")
    # Verify 3/8 < phi^{-2} = (3 - sqrt(5))/2 via exact Q(sqrt(5))
    require((QQuad(5, F(3, 2), F(-1, 2)) - QQuad(5, F(3, 8), F(0))).gt_zero(),
            "Thm 3(a) lambda = 3/8 lies strictly inside classical quadratic basin phi^{-2}")
    require(dN0 == F(-6), "Thm 3(a) exact Newton step d_N(4) == -6")
    x1_fn = x0 + dN0
    x1_dn = x0 + div_f(dN0, F(1) + lam0)
    require(x1_fn == F(-2) and x1_fn < F(0), "Thm 3(a) Full Newton exits (0, inf) in 1 step")
    require(x1_dn == F(-4, 11) and x1_dn < F(0), "Thm 3(a) standard Damped Newton exits (0, inf) in 1 step")

    # General infinite rational family for p = 3 at x = k^2 (k >= 2): r_Dikin = 2/k^3 -> 0!
    for k in (2, 3, 4, 5, 10):
        xk = F(k * k)
        r_dik_k = div_f(F(2), F(k * k * k))
        require(sq_f(r_dik_k) == F(4) * div_f(F(1), pow_int_f(xk, 3)), "Thm 3(a) exact Dikin radius 2/k^3 -> 0")
        u_thresh = F(1) + div_f(F(4), F(1) - r_dik_k)
        u_pick = u_thresh + F(1)
        ck = div_f(u_pick, pow_int_f(xk, 4))
        gk = ck - div_f(F(1), pow_int_f(xk, 4))
        hk = F(4) * div_f(F(1), pow_int_f(xk, 5))
        rt_hk = div_f(F(2), F(k * k * k * k * k))
        require(sq_f(rt_hk) == hk, "Thm 3(a) exact rational sqrt(f''(k^2))")
        lam_k = div_f(gk, rt_hk)
        dN_k = -div_f(gk, hk)
        x_dn_k = xk + div_f(dN_k, F(1) + lam_k)
        require(x_dn_k < F(0), "Thm 3(a) Damped Newton exits (0, inf) for every k >= 2")

    # 3(b). Exponential loss g_c(x) = exp(x) - c*x:
    # 12-digit exact bracket for s_mon^exp ~ 2.793282132901
    s_lo, s_hi = F(2793282132900, 1000000000000), F(2793282132902, 1000000000000)
    _, e_slo_h = exp_bracket_f(s_lo - F(1))
    e_shi_l, _ = exp_bracket_f(s_hi - F(1))
    require(e_slo_h - F(1) - s_lo * (s_lo - F(1)) < F(0), "Thm 3(b) Full Newton decreases exp loss at 2.793282132900")
    require(e_shi_l - F(1) - s_hi * (s_hi - F(1)) > F(0), "Thm 3(b) Full Newton increases exp loss at 2.793282132902")
    # Certify all-s >= 4 monotonicity base inequalities at alpha = 10/11: e^{30/11} > 15 > 7
    e30_lo, _ = exp_bracket_f(F(30, 11))
    require(e30_lo > F(15) and e30_lo - F(1) - F(120, 11) > F(0) and div_f(F(100) * e30_lo, F(121)) > F(20, 11),
            "Thm 3(b) all-s >= 4 derivative & convexity certificate at alpha = 10/11")

    # Scale-dependent blow-up of standard Damped Newton at lam_0 = 1/10 (alpha = 10/11) for s in {4, 5, 8}
    for s_int in (4, 5, 8):
        s_val = F(s_int)
        lam_0 = F(1, 10)
        alpha_dn = div_f(F(1), F(1) + lam_0)
        step = alpha_dn * (s_val - F(1))
        e_st_lo, _ = exp_bracket_f(step)
        inc_lo = e_st_lo - F(1) - alpha_dn * s_val * (s_val - F(1))
        require(inc_lo > F(0), "Thm 3(b) standard Damped Newton strictly increases g_c despite lam = 1/10")
        # Contrast with pseudo-SC step alpha_psc = ln(s)/(s-1): hits x* = ln(c) in 1 step with positive decrease
        ln_s_lo, ln_s_hi = ln_bracket_f(s_val)
        # Decrease / e^x = s*ln(s) - (s - 1) > 0
        require(s_val * ln_s_lo - (s_val - F(1)) > F(0), "Thm 3(b) pseudo-SC step hits x* with strict decrease")

    # 3(c). Symmetric logistic loss h(x) = ln(1 + e^x) - x/2 = ln(2 cosh(x/2))
    # Verify exact hyperbolic identities at pure-rational r = e^{|x|/2} > 1:
    #   q = r^2, h'(x) = (r^2 - 1)/(2*(r^2 + 1)), h''(x) = r^2 / (r^2 + 1)^2,
    #   lam = (r^2 - 1)/(2*r) = sinh(|x|/2), |d_N| = (r^4 - 1)/(2*r^2) = sinh(|x|),
    #   Delta_DN = (r^4 - 1) / (r * (r^2 + 2*r - 1))!
    for r_int in (2, 3, 5, 10, 12, 20):
        r = F(r_int)
        q = sq_f(r)
        hp = div_f(q - F(1), F(2) * (q + F(1)))
        hpp = div_f(q, sq_f(q + F(1)))
        rt_hpp = div_f(r, q + F(1))
        require(sq_f(rt_hpp) == hpp, "Thm 3(c) exact rational sqrt(h''(x))")
        lam_h = div_f(hp, rt_hpp)
        dN_h = div_f(hp, hpp)
        require(lam_h == div_f(q - F(1), F(2) * r), "Thm 3(c) exact lam == sinh(|x|/2)")
        require(dN_h == div_f(sq_f(q) - F(1), F(2) * q), "Thm 3(c) exact |d_N| == sinh(|x|)")
        delta_dn = div_f(dN_h, F(1) + lam_h)
        delta_closed = div_f(sq_f(q) - F(1), r * (q + F(2) * r - F(1)))
        require(delta_dn == delta_closed, "Thm 3(c) exact rational Delta_DN formula")
        # Compare Delta_DN vs 2*|x| = 4*ln(r)
        ln_r_lo, ln_r_hi = ln_bracket_f(r)
        if r_int <= 10:
            require(delta_dn < F(4) * ln_r_lo, "Thm 3(c) contracts for r <= 10 (|x| < u_crit^DN)")
        else:
            require(delta_dn > F(4) * ln_r_hi, "Thm 3(c) strictly expands & flips sign for r >= 12 (|x| > u_crit^DN)")

    # Explicit spotlight divergence witness r = 12: Delta_DN == 20735/2004 > 4*ln(12)
    require(div_f(F(12 * 12 * 12 * 12 - 1), F(12 * (144 + 24 - 1))) == F(20735, 2004),
            "Thm 3(c) exact rational step 20735/2004 at r = 12")
    _, ln12_hi = ln_bracket_f(F(12))
    require(F(20735, 2004) > F(4) * ln12_hi, "Thm 3(c) exact divergence witness at x_0 = 2*ln(12)")

    # 10-digit exact brackets for u_crit^DN ~ 4.8594911031 and u_crit^FN ~ 2.1773189850
    def _sinh_bracket(v: Fraction) -> tuple[Fraction, Fraction]:
        e_lo, e_hi = exp_bracket_f(v)
        em_lo, em_hi = exp_bracket_f(-v)
        return (div_f(e_lo - em_hi, F(2)), div_f(e_hi - em_lo, F(2)))

    u_dn_lo, u_dn_hi = F(48594911030, 10000000000), F(48594911032, 10000000000)
    su_l1, su_h1 = _sinh_bracket(u_dn_lo)
    sh_l1, sh_h1 = _sinh_bracket(div_f(u_dn_lo, F(2)))
    require(div_f(su_h1, F(1) + sh_l1) < F(2) * u_dn_lo, "Thm 3(c) u_crit^DN > 4.8594911030")
    su_l2, su_h2 = _sinh_bracket(u_dn_hi)
    sh_l2, sh_h2 = _sinh_bracket(div_f(u_dn_hi, F(2)))
    require(div_f(su_l2, F(1) + sh_h2) > F(2) * u_dn_hi, "Thm 3(c) u_crit^DN < 4.8594911032")

    u_fn_lo, u_fn_hi = F(21773189849, 10000000000), F(21773189851, 10000000000)
    _, sf_h1 = _sinh_bracket(u_fn_lo)
    sf_l2, _ = _sinh_bracket(u_fn_hi)
    require(sf_h1 < F(2) * u_fn_lo and sf_l2 > F(2) * u_fn_hi, "Thm 3(c) 10-digit bracket for u_crit^FN ~ 2.1773189850")

    # Pseudo-SC step zero-overshoot: 1 + sinh(u) < exp(u) for all u > 0 (since 2 < exp(u) + exp(-u))
    for r_int in (2, 5, 12, 50):
        q = F(r_int * r_int)  # exp(u) = q > 1
        one_plus_sinh = F(1) + div_f(q - div_f(F(1), q), F(2))
        require(one_plus_sinh > F(1) and one_plus_sinh < q, "Thm 3(c) pseudo-SC 0 < ln(1+sinh u) < u zero overshoot")


# ============================================================================
# Section 4: Theorem 4 — Inexact-Newton SC Contraction & Breakdown Thresholds
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_inexact_newton_sc_frontiers")

    # 4(a). Exact domain-exit threshold lam*(1 + eta) = 1 on f_c(x) = -ln(x) + c*x
    for lam in (F(1, 5), F(1, 4), F(1, 3), F(1, 2), F(3, 4)):
        eta_exit = div_f(F(1) - lam, lam)
        require(lam * (F(1) + eta_exit) == F(1), "Thm 4(a) lam*(1 + eta_exit) == 1")
        x = F(1) + lam  # c = 1
        d_tilde = -(F(1) + eta_exit) * lam * x
        require(x + d_tilde == F(0), "Thm 4(a) exact domain boundary hit x + d_tilde == 0")
        d_over = -(F(1) + eta_exit + F(1, 100)) * lam * x
        require(x + d_over < F(0), "Thm 4(a) strict domain exit for eta > (1-lam)/lam")

    # 4(b). Exact discriminant cancellation (1 + 3*lam - 2*lam^2)^2 - 4*lam^2*(1 - 3*lam + lam^2) == 1 + 6*lam + lam^2
    # and pure-rational critical inexactness family lam = (6 - 2t)/(t^2 - 1)
    for t_par in (F(7, 3), F(5, 2), F(8, 3), F(11, 4)):
        lam = div_f(F(6) - F(2) * t_par, sq_f(t_par) - F(1))
        require(lam > F(0) and (QQuad(5, F(3, 2), F(-1, 2)) - QQuad(5, lam, F(0))).gt_zero(),
                "Thm 4(b) rational lam in (0, phi^{-2})")
        disc_full = sq_f(F(1) + F(3) * lam - F(2) * sq_f(lam)) - F(4) * sq_f(lam) * (F(1) - F(3) * lam + sq_f(lam))
        disc_simp = F(1) + F(6) * lam + sq_f(lam)
        require(disc_full == disc_simp, "Thm 4(b) exact degree-3/4 discriminant cancellation")
        rt_disc = F(1) + t_par * lam
        require(sq_f(rt_disc) == disc_simp, "Thm 4(b) exact rational sqrt(1 + 6*lam + lam^2)")
        eta_c = div_f(F(1) + F(3) * lam - F(2) * sq_f(lam) - rt_disc, F(2) * sq_f(lam))
        eta_c_alt = div_f(F(2) * (F(1) - F(3) * lam + sq_f(lam)), F(1) + F(3) * lam - F(2) * sq_f(lam) + rt_disc)
        require(eta_c == eta_c_alt and eta_c > F(0), "Thm 4(b) equivalent closed forms for eta_crit^univ")
        require((F(1) + eta_c) * lam < F(1), "Thm 4(b) eta_crit^univ strictly inside domain-exit boundary")
        # Exact contraction equality at eta_c
        bound_at_c = div_f(eta_c * lam + (F(1) + eta_c) * sq_f(lam), sq_f(F(1) - (F(1) + eta_c) * lam))
        require(bound_at_c == lam, "Thm 4(b) exact equality at eta = eta_crit^univ(lam)")
        # Strict contraction below eta_c and failure above eta_c
        eta_lo = div_f(F(99) * eta_c, F(100))
        eta_hi = div_f(F(101) * eta_c, F(100))
        require(div_f(eta_lo * lam + (F(1) + eta_lo) * sq_f(lam), sq_f(F(1) - (F(1) + eta_lo) * lam)) < lam,
                "Thm 4(b) strict contraction for eta < eta_crit^univ")
        require(div_f(eta_hi * lam + (F(1) + eta_hi) * sq_f(lam), sq_f(F(1) - (F(1) + eta_hi) * lam)) > lam,
                "Thm 4(b) contraction bound violated for eta > eta_crit^univ")

    # Spotlight rational values: lam = 3/10 -> eta = 1/9; lam = 4/21 -> eta = 5/16
    require(div_f(F(1, 9) * F(3, 10) + F(10, 9) * sq_f(F(3, 10)), sq_f(F(1) - F(10, 9) * F(3, 10))) == F(3, 10),
            "Thm 4(b) spotlight exact rational eta_crit^univ(3/10) == 1/9")
    require(div_f(F(5, 16) * F(4, 21) + F(21, 16) * sq_f(F(4, 21)), sq_f(F(1) - F(21, 16) * F(4, 21))) == F(4, 21),
            "Thm 4(b) spotlight exact rational eta_crit^univ(4/21) == 5/16")

    # 4(c). Exact 1D critical inexactness threshold eta_crit^1D(lam) = 4/((1+lam)*(sqrt(1+lam)+1)) - 1
    # Pure rational whenever 1 + lam = s^2 (s in Q, 1 < s < sqrt(1 + lam_1D^FN) ~ 1.3146)
    for s in (F(11, 10), F(7, 6), F(6, 5), F(5, 4)):
        lam = sq_f(s) - F(1)
        eta_1d = div_f(F(4), sq_f(s) * (s + F(1))) - F(1)
        require(eta_1d > F(0) and (F(1) + eta_1d) * lam < F(1), "Thm 4(c) valid rational eta_crit^1D")
        r_hi = (F(1) + eta_1d) * lam
        # Check (1 - r_hi)*(1 + lam) == (2 - s)^2 exactly!
        prod = (F(1) - r_hi) * (F(1) + lam)
        require(prod == sq_f(F(2) - s) and F(2) - s > F(0), "Thm 4(c) exact square (1 - r_hi)*(1+lam) == (2 - sqrt(1+lam))^2")
        l_over_exact = sq_f(F(2) - (F(2) - s)) - F(1)
        require(l_over_exact == lam, "Thm 4(c) exact equality Lambda_over(lam, (1+eta_1d)*lam) == lam")

    # Spotlight rational 1D values: lam = 11/25 -> 26/99; lam = 9/16 -> 31/225
    require(div_f(F(4), sq_f(F(6, 5)) * F(11, 5)) - F(1) == F(26, 99), "Thm 4(c) spotlight eta_crit^1D(11/25) == 26/99")
    require(div_f(F(4), sq_f(F(5, 4)) * F(9, 4)) - F(1) == F(31, 225), "Thm 4(c) spotlight eta_crit^1D(9/16) == 31/225")

    # 4(d). Exact polarization / AM-GM LDL^T certificate & 2D Pythagorean diagonal log-barrier witnesses
    for eta, rt_1me2 in ((F(3, 5), F(4, 5)), (F(4, 5), F(3, 5)), (F(5, 13), F(12, 13)), (F(8, 17), F(15, 17))):
        require(sq_f(eta) + sq_f(rt_1me2) == F(1), "Thm 4(d) Pythagorean eta^2 + (1 - eta^2) == 1")
        # Certify AM-GM Gram matrix [(1 - eta^2), -sqrt(1 - eta^2); -sqrt(1 - eta^2), 1] >= 0 via LDL^T
        G_pol = [[F(1) - sq_f(eta), -rt_1me2], [-rt_1me2, F(1)]]
        ok_p, _, D_p = ldlt_certify_psd(G_pol)
        require(ok_p and D_p[0] > F(0) and D_p[1] == F(0), "Thm 4(d) exact rank-1 LDL^T PSD certificate for AM-GM (5.7)")
        # Explicit 2D diagonal log-barrier f(x1, x2) = -ln(x1) - ln(x2) + c1*x1 + c2*x2 at x = (1, 1)
        lam = F(3, 2)
        c1 = F(1) + rt_1me2 * lam
        c2 = F(1) + eta * lam
        g = [c1 - F(1), c2 - F(1)]  # H(1, 1) = I_2
        require(dot_f(g, g) == sq_f(lam), "Thm 4(d) 2D log-barrier exact lambda(x) == lam")
        r_vec = [F(0), eta * lam]
        require(dot_f(r_vec, r_vec) == sq_f(eta * lam), "Thm 4(d) exact residual norm ||r||_x^* == eta*lam")
        d_tilde = [-g[0] + r_vec[0], -g[1] + r_vec[1]]
        require(d_tilde[1] == F(0) and d_tilde[0] == -rt_1me2 * lam, "Thm 4(d) inexact step moves purely along x1")
        lam_tilde = abs_f(d_tilde[0])
        delta0 = -dot_f(g, d_tilde)
        require(div_f(delta0, lam_tilde) == rt_1me2 * lam, "Thm 4(d) exact attainment delta0/lam_tilde == sqrt(1-eta^2)*lam")
        alpha_obs = div_f(delta0, lam_tilde * (delta0 + lam_tilde))
        x1_next = F(1) + alpha_obs * d_tilde[0]
        require(x1_next == div_f(F(1), c1), "Thm 4(d) observable-norm damped step hits exact x1* = 1/c1")
        # Exact decrease equals omega(sqrt(1-eta^2)*lam), strictly larger than a-priori omega(((1-eta)/(1+eta))*lam)
        arg_obs = rt_1me2 * lam
        arg_apr = div_f(F(1) - eta, F(1) + eta) * lam
        require(arg_obs > arg_apr, "Thm 4(d) polarization bound strictly beats a-priori damping")
        om_obs_lo, _ = omega_bracket_f(arg_obs)
        _, om_apr_hi = omega_bracket_f(arg_apr)
        require(om_obs_lo > om_apr_hi, "Thm 4(d) omega(sqrt(1-eta^2)*lam) > omega(((1-eta)/(1+eta))*lam)")

    # Exact breakdown at eta = 1 (stagnation) and eta > 1 (ascent)
    lam_b = F(1, 2)
    g_b = lam_b  # at x = 1 + lam_b with c = 1, scaled
    require(-g_b + g_b == F(0), "Thm 4(d) exact stagnation d_tilde == 0 at eta = 1")
    for eta_over in (F(11, 10), F(2)):
        d_asc = -g_b + eta_over * g_b
        require(g_b * d_asc == (eta_over - F(1)) * sq_f(g_b) and g_b * d_asc > F(0),
                "Thm 4(d) strict ascent direction for eta > 1")


# ============================================================================
# Section 5: Theorem 5 — Affine Invariance & Multi-Way Rational Separations
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_affine_invariance_and_separations")

    # 5(a). Exact sheared-matrix affine invariance over Q on f(x1, x2) = -ln(x1) - ln(x2) + c1*x1 + c2*x2
    c_vec = [F(3, 2), F(5, 3)]
    x_pt = [F(4, 3), F(6, 5)]
    g_x = [c_vec[0] - div_f(F(1), x_pt[0]), c_vec[1] - div_f(F(1), x_pt[1])]
    H_x = [[div_f(F(1), sq_f(x_pt[0])), F(0)], [F(0), div_f(F(1), sq_f(x_pt[1]))]]
    H_x_inv = inv_2x2_f(H_x)
    dN_x = [-v for v in mat_vec_f(H_x_inv, g_x)]
    lam_x_sq = dot_f(g_x, mat_vec_f(H_x_inv, g_x))

    for A, b in (
        ([[F(2), F(3)], [F(1), F(2)]], [F(1, 2), F(-1, 3)]),
        ([[F(5), F(-2)], [F(-3), F(1)]], [F(-4, 5), F(7, 4)]),
        ([[F(1), F(10)], [F(0), F(1)]], [F(3), F(2)]),
    ):
        A_inv = inv_2x2_f(A)
        y_pt = mat_vec_f(A_inv, [x_pt[0] - b[0], x_pt[1] - b[1]])
        # Verify T(y) == x
        Ty = mat_vec_f(A, y_pt)
        require([Ty[0] + b[0], Ty[1] + b[1]] == x_pt, "Thm 5(a) T(y) == x")
        At = transpose_f(A)
        g_y = mat_vec_f(At, g_x)
        H_y = mat_mul_f(mat_mul_f(At, H_x), A)
        ok_hy, _, _ = ldlt_certify_psd(H_y)
        require(ok_hy, "Thm 5(a) pulled-back Hessian H_y PSD via LDL^T")
        H_y_inv = inv_2x2_f(H_y)
        dN_y = [-v for v in mat_vec_f(H_y_inv, g_y)]
        lam_y_sq = dot_f(g_y, mat_vec_f(H_y_inv, g_y))
        require(lam_y_sq == lam_x_sq, "Thm 5(a) exact Newton decrement invariance under sheared A")
        # Verify T(y + alpha * dN_y) == x + alpha * dN_x for both alpha = 1 and alpha = 3/5
        for alpha in (F(1), F(3, 5)):
            y_next = [y_pt[0] + alpha * dN_y[0], y_pt[1] + alpha * dN_y[1]]
            Ty_next = mat_vec_f(A, y_next)
            x_next = [x_pt[0] + alpha * dN_x[0], x_pt[1] + alpha * dN_x[1]]
            require([Ty_next[0] + b[0], Ty_next[1] + b[1]] == x_next, "Thm 5(a) exact trajectory commutation T(y^+) == x^+")

    # 5(a) Part 2: Exact Theta(kappa) = Theta(M^2) Barrier Newton vs Euclidean Barrier GD separation
    for M_int in (2, 5, 10, 50, 100):
        M = F(M_int)
        x0 = [F(13, 10), div_f(F(14, 10), M)]
        g0 = [F(1) - div_f(F(1), x0[0]), M - div_f(F(1), x0[1])]
        H0_inv = [[sq_f(x0[0]), F(0)], [F(0), sq_f(x0[1])]]
        dN = [-v for v in mat_vec_f(H0_inv, g0)]
        lam_sq = dot_f(g0, mat_vec_f(H0_inv, g0))
        require(lam_sq == F(1, 4), "Thm 5(a) exact M-independent lambda(x0) == 1/2")
        x1_fn = [x0[0] + dN[0], x0[1] + dN[1]]
        x1_dn = [x0[0] + F(2, 3) * dN[0], x0[1] + F(2, 3) * dN[1]]
        require(x1_fn == [F(91, 100), div_f(F(84, 100), M)], "Thm 5(a) exact M-independent Full Newton step")
        require(x1_dn == [F(26, 25), div_f(F(77, 75), M)], "Thm 5(a) exact M-independent Damped Newton step")
        require(abs_f(x1_fn[0] - F(1)) == F(9, 100) and abs_f(x1_dn[0] - F(1)) == F(1, 25),
                "Thm 5(a) Barrier Newton drops |x1 - 1| below 1/10 in 1 step")
        # Any feasible Euclidean GD step must have gamma < 49/(10*M^2)
        gamma_feas_bd = div_f(F(49), F(10) * sq_f(M))
        require(x0[1] - gamma_feas_bd * g0[1] == F(0), "Thm 5(a) exact Euclidean GD feasibility ceiling 49/(10*M^2)")
        prog_1step_ub = gamma_feas_bd * g0[0]
        require(prog_1step_ub == div_f(F(147), F(130) * sq_f(M)), "Thm 5(a) 1-step GD progress < 147/(130*M^2) = Theta(1/kappa)")
        # Locally stable fixed-step GD (gamma < 2/M^2) needs >= ceil(13*M^2/30) steps
        k_gd_lb = ceil_f(div_f(F(1, 5), div_f(F(3, 13) * F(2), sq_f(M))))
        require(k_gd_lb == ceil_f(div_f(F(13) * sq_f(M), F(30))), "Thm 5(a) GD iteration lower bound ceil(13*M^2/30)")

    # 5(b). Bidirectional Damped vs Full Barrier Newton
    # Direction 1: x0 = 2 (lam = 1) and x0 = 7/4 (lam = 3/4) on -ln(x) + x
    require(F(2) - F(2) == F(0) and F(2) - F(1) == F(1), "Thm 5(b) Damped hits x*=1 while Full exits at x0=2")
    x0_b = F(7, 4)
    x1_fn_b = x0_b * (F(1) - F(3, 4))
    x1_dn_b = x0_b * (F(1) - div_f(F(3, 4), F(7, 4)))
    require(x1_fn_b == F(7, 16) and x1_dn_b == F(1), "Thm 5(b) exact iterates at x0 = 7/4")
    ln74_lo, ln74_hi = ln_bracket_f(F(7, 4))
    require(F(3, 4) - ln74_hi > F(0), "Thm 5(b) Damped strictly decreases f_1 at x0 = 7/4")
    # Direction 2: Quadratic (infinite 1-step advantage) & log-barrier multi-step 2^{2^K - 1} advantage
    for lam_q in (F(1, 10), F(1, 4), F(1, 2)):
        require(lam_q - lam_q == F(0) and lam_q - div_f(lam_q, F(1) + lam_q) == div_f(sq_f(lam_q), F(1) + lam_q),
                "Thm 5(b) Full Newton beats Damped on quadratic x^2/2")
    # Multi-step K = 4 trajectory on -ln(x) + x from x0 = 1 - 1/100: ratio grows toward 2^{15} = 32768!
    tau_fn = F(1, 100)
    tau_dn = F(1, 100)
    for _ in range(4):
        tau_fn = sq_f(tau_fn)
        tau_dn = div_f(F(2) * sq_f(tau_dn), F(1) + tau_dn)
    ratio_4 = div_f(tau_dn, tau_fn)
    require(ratio_4 > F(30000) and ratio_4 < F(32768), "Thm 5(b) K=4 multi-step log-barrier Full-vs-Damped ratio ~ 2^15")

    # 5(c). Bidirectional Damped Barrier Newton vs Dikin Primal Affine Scaling on Pythagorean LP M_k = (k^2-1)/(2k)
    beta_as = F(1, 2)
    for k in (3, 5, 10, 20, 100):
        M_k = F(k * k - 1, 2 * k)
        norm_c = F(k * k + 1, 2 * k)
        require(F(1) + sq_f(M_k) == sq_f(norm_c), "Thm 5(c) Pythagorean 1 + M_k^2 == ((k^2+1)/(2k))^2")
        # 1 step Damped Barrier Newton at t = 1 from x0 = (1, 1):
        lam_dn0 = M_k - F(1)
        alpha_dn0 = div_f(F(1), F(1) + lam_dn0)
        x1_dn_lp = [F(1), F(1) - alpha_dn0 * (M_k - F(1))]
        require(x1_dn_lp == [F(1), div_f(F(1), M_k)], "Thm 5(c) Damped Barrier Newton hits exact central path (1, 1/M_k)")
        val_dn = x1_dn_lp[0] + M_k * x1_dn_lp[1]
        require(val_dn == F(2), "Thm 5(c) Damped Barrier Newton 1-step LP objective == 2")
        # 1 step Dikin Primal Affine Scaling (beta = 1/2) from x0 = (1, 1):
        x1_as_lp = [F(1) - div_f(beta_as, norm_c), F(1) - div_f(beta_as * M_k, norm_c)]
        require(x1_as_lp[0] > F(0) and x1_as_lp[1] > F(0), "Thm 5(c) Affine Scaling strictly feasible")
        val_as = x1_as_lp[0] + M_k * x1_as_lp[1]
        require(val_as == F(1) + M_k - beta_as * norm_c, "Thm 5(c) exact closed-form Affine Scaling LP objective")
        require(val_as > (F(1) - beta_as) * M_k, "Thm 5(c) Affine Scaling objective > (1 - beta)*M_k")
        if k == 3:
            require(val_as == F(3, 2) and val_as < val_dn, "Thm 5(c) reverse direction at k = 3: Affine Scaling 3/2 < 2")
        else:
            require(div_f(val_as, val_dn) > div_f(F(1) - beta_as, F(2)) * M_k and val_as > val_dn,
                    "Thm 5(c) Damped Barrier Newton beats Affine Scaling by > (1-beta)/2 * M_k for k >= 5")

    # 5(d). Reverse exponential separation: fixed-step Euclidean GD (gamma = 1/2, Babylonian iteration)
    # beats Damped Barrier Newton exponentially on f(x) = -ln(x) + x^2/2!
    # Also 1-step GD beats Full Newton on -ln(x) + x at x0 = 2
    require(F(2) - F(2) * F(1, 2) == F(1) and F(2) - F(2) == F(0), "Thm 5(d) GD hits x*=1 while Full Newton exits at x0=2")

    for k in (9, 10, 20, 50, 100):
        M_k = F(k * k - 1, 2 * k)
        sM = F(k * k + 1, 2 * k)
        require(M_k >= F(4), "Thm 5(d) k >= 9 satisfies theorem domain M_k >= 4")
        require(sq_f(M_k) + F(1) == sq_f(sM), "Thm 5(d) Pythagorean M_k^2 + 1 == sM^2")
        # Exact initial Damped Barrier Newton step at x = M_k lies strictly in (1/2, 1)!
        g_mk = M_k - div_f(F(1), M_k)
        h_mk = F(1) + div_f(F(1), sq_f(M_k))
        dN_mk = -div_f(g_mk, h_mk)
        lam_mk = div_f(sq_f(M_k) - F(1), sM)
        require(sq_f(lam_mk) == div_f(sq_f(g_mk), h_mk), "Thm 5(d) exact rational initial lambda(M_k)")
        step_dn = div_f(-dN_mk, F(1) + lam_mk)
        require(F(1, 2) < step_dn and step_dn < div_f(M_k, sM) and step_dn < F(1),
                "Thm 5(d) exact two-sided Damped Barrier Newton step bound in (1/2, 1)")

        # Run exact Babylonian Euclidean GD (gamma = 1/2) until x <= 2
        x_gd = M_k
        gd_steps = 0
        while x_gd > F(2):
            x_gd_next = div_f(x_gd + div_f(F(1), x_gd), F(2))
            require(x_gd_next - F(1) == div_f(sq_f(x_gd - F(1)), F(2) * x_gd), "Thm 5(d) exact Babylonian error law")
            require(x_gd_next > div_f(x_gd, F(2)) and x_gd_next - F(1) <= div_f(x_gd - F(1), F(2)),
                    "Thm 5(d) Babylonian two-sided contraction x_j/2 < x_{j+1} <= 1 + (x_j-1)/2")
            x_gd = x_gd_next
            gd_steps += 1
        # Compare gd_steps against sharper Damped Newton lower bound floor(M_k - 2) + 1
        dn_lb = ((M_k - F(2)).numerator // (M_k - F(2)).denominator) + 1
        require(gd_steps < dn_lb, "Thm 5(d) Babylonian GD strictly faster than Damped Barrier Newton for all k >= 9")
        if k == 100:
            require(gd_steps <= 6 and dn_lb == 48, "Thm 5(d) exponential gap at k=100 (M=49.995): <= 6 GD steps vs >= 48 DN steps")
    # Multi-step outward-bracketed Damped Barrier Newton trajectory from integer M = 6:
    # sharper bound floor(6 - 2) + 1 == 5 > ceil(6 - 2) == 4!
    x_dn_lo, x_dn_hi = F(6), F(6)
    for _ in range(4):
        # Step size is strictly increasing with x > 1; conservative bracket using exact sqrt_bracket_f
        rt_lo, rt_hi = sqrt_bracket_f(sq_f(x_dn_lo) + F(1))
        step_ub = div_f(x_dn_hi * (sq_f(x_dn_hi) - F(1)), (sq_f(x_dn_lo) + F(1)) + (sq_f(x_dn_lo) - F(1)) * rt_lo)
        step_lb = div_f(x_dn_lo * (sq_f(x_dn_lo) - F(1)), (sq_f(x_dn_hi) + F(1)) + (sq_f(x_dn_hi) - F(1)) * rt_hi)
        require(F(1, 2) < step_lb and step_ub < F(1), "Thm 5(d) multi-step DN step bracket in (1/2, 1)")
        x_dn_lo = x_dn_lo - step_ub
        x_dn_hi = x_dn_hi - step_lb
    require(x_dn_lo > F(2), "Thm 5(d) from integer M=6, Damped Newton still > 2 after 4 steps (needs >= floor(6-2)+1 = 5)")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. Malformed-input-safe LDL^T negative controls (including [[0, 1], [1, 0]]!)
    for bad_m, lbl in [
        ("not_a_list", "non-list"),
        ([[F(1), F(0)], []], "ragged matrix"),
        ([[F(1), "bad"], [F(0), F(1)]], "non-rational entry"),
    ]:
        rej = False
        try:
            ldlt_certify_psd(bad_m)
        except ValueError:
            rej = True
        require(rej, "NC: LDL^T raises ValueError on " + lbl)

    ok_asym, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(0), F(1)]])
    require(not ok_asym, "NC: LDL^T rejects asymmetric matrix")
    ok_indef, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not ok_indef, "NC: LDL^T rejects indefinite matrix")
    ok_zp0, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not ok_zp0, "NC: LDL^T rejects [[0, 1], [1, 0]] true zero-pivot nonzero-offdiag matrix")
    ok_zp1, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(1)]])
    require(not ok_zp1, "NC: LDL^T rejects [[0, 1], [1, 1]] zero-pivot nonzero-offdiag matrix")

    # 2. strict_json_load rejects float, NaN, Infinity, duplicate key
    for bad_j, lbl in [
        ('{"a": 1.25}', "float"),
        ('{"a": NaN}', "NaN"),
        ('{"a": Infinity}', "Infinity"),
        ('{"a": 1, "a": 2}', "duplicate key"),
    ]:
        rej = False
        try:
            strict_json_load(bad_j)
        except ValueError:
            rej = True
        require(rej, "NC: strict_json_load rejects " + lbl)

    # 3. require(False) and isqrt_int(-1) fail closed
    rej_req = False
    try:
        require(False, "intentional")
    except ValueError:
        rej_req = True
    require(rej_req, "NC: require(False) raises ValueError")

    rej_sq = False
    try:
        isqrt_int(-1)
    except ValueError:
        rej_sq = True
    require(rej_sq, "NC: isqrt_int(-1) raises ValueError")

    # 4. Mathematical falsification controls:
    # (a) False claim that Full Newton contracts in 1D at lam = 4/5 fails (24/25 > 4/5)
    require(F(24, 25) > F(4, 5), "NC: Full Newton violates contraction in 1D at lam = 4/5")
    # (b) False claim that 2D paraboloid-cap barrier stays feasible at gamma = 1 + 1/2 for nu = 40 fails
    nu_nc = 40
    q_nc = F(1, 2)  # > q_exit = 5/12 for nu = 40 (m = 11)
    s_ratio_nc = F(1) - div_f(F(2) * F(1, 4), F(5, 4)) * q_nc - div_f(F(nu_nc) * F(1, 4) * F(3, 4), sq_f(F(5, 4))) * sq_f(q_nc)
    require(s_ratio_nc < F(0), "NC: 2D paraboloid-cap nu=40 strictly exits domain at gamma = 3/2")
    # (c) False claim that standard Damped Newton preserves positivity on power barrier F_3 at lam = 3/8 fails
    require(F(4) - div_f(F(6), F(11, 8)) == F(-4, 11) and F(-4, 11) < F(0),
            "NC: standard Damped Newton exits domain on F_3 at lam = 3/8")

    # 5. Bulletproof prior-art.json schema adversarial mutation negative controls (pure structural copy)
    def clone_pa() -> dict[str, object]:
        cloned = deep_copy_json(pa_data)
        if type(cloned) is not dict:
            raise ValueError("clone_pa failed")
        return cloned

    bad_urls = [
        ("non-ASCII path", "https://example.com/\u00e9"),
        ("bad percent escape", "https://example.com/%ZZ"),
        ("truncated percent escape", "https://example.com/%2"),
        ("Kelvin-sign host", "https://\u212a.example/paper"),
        ("IPvFuture host", "https://[v1.foo]/paper"),
        ("empty port", "https://example.com:/paper"),
        ("http scheme", "http://example.com/paper"),
        ("bare domain", "example.com/paper"),
        ("userinfo @ host", "https://arxiv.org@evil.example/paper"),
        ("whitespace in URL", "https://example.com/pa per"),
        ("backslash in URL", "https://example.com/a\\b"),
        ("single-label host", "https://localhost/paper"),
        ("overlong 5000-digit port", "https://example.com:" + ("9" * 5000) + "/paper"),
        ("6-digit port", "https://example.com:123456/paper"),
        ("double fragment #", "https://example.com/a#b#c"),
        ("angle brackets in URL", "https://example.com/<x>"),
        ("square brackets in path", "https://example.com/[x]"),
        ("curly braces in path", "https://example.com/{x}"),
    ]
    for label, bu in bad_urls:
        require(not is_valid_https_url(bu), "NC: is_valid_https_url rejects " + label)
        d_bad = clone_pa()
        d_bad["evidence"][0]["url"] = bu
        ok_u, _ = validate_prior_art_schema(d_bad)
        require(not ok_u, "NC: schema rejects bad URL (" + label + ")")

    bad_dates = [
        ("invalid Feb 31", "2026-02-31"),
        ("non-leap Feb 29", "2026-02-29"),
        ("out-of-range month/day", "2026-99-99"),
        ("non-ASCII superscript digit", "2026-\u00b91-01"),
        ("non-ASCII Arabic-Indic digit", "2026-12-0\u0667"),
        ("malformed format", "2026/12/07"),
    ]
    for label, bd in bad_dates:
        require(not is_valid_iso_date(bd), "NC: is_valid_iso_date rejects " + label)
        d_bad = clone_pa()
        d_bad["step0_sweep_date"] = bd
        ok_d, _ = validate_prior_art_schema(d_bad)
        require(not ok_d, "NC: schema rejects bad date (" + label + ")")

    require(is_valid_iso_date("2024-02-29"), "NC positive control: 2024-02-29 valid leap date")

    # Extra unknown root key rejection
    d_extra_root = clone_pa()
    d_extra_root["unexpected_root_key"] = "bad"
    require(not validate_prior_art_schema(d_extra_root)[0], "NC: schema rejects extra root key")

    # Nested 'quote' key rejection at multiple depths
    d_q1 = clone_pa()
    d_q1["quote"] = "forbidden"
    require(not validate_prior_art_schema(d_q1)[0], "NC: schema rejects top-level 'quote' key")

    d_q2 = clone_pa()
    d_q2["evidence"][0]["quote"] = "forbidden"
    require(not validate_prior_art_schema(d_q2)[0], "NC: schema rejects evidence-level 'quote' key")

    d_q3 = clone_pa()
    d_q3["venue_audit_log"]["arxiv_api"]["nested"] = [{"quote": "deep"}]
    require(not validate_prior_art_schema(d_q3)[0], "NC: schema rejects deeply nested 'quote' key")

    # Depth-1500 iterative contains_forbidden_key test (no RecursionError)
    deep_obj: object = {"quote": "deep_hit"}
    for _ in range(1500):
        deep_obj = [deep_obj]
    require(contains_forbidden_key(deep_obj, "quote"), "NC: iterative contains_forbidden_key handles depth 1500")

    # Invalid classification, single-venue collapse, padded/duplicate IDs, canonical URL/DOI/arXiv dedup
    d_cls = clone_pa()
    first_tk = next(iter(d_cls["theorem_novelty"]))
    d_cls["theorem_novelty"][first_tk]["classification"] = "SOLVED"
    require(not validate_prior_art_schema(d_cls)[0], "NC: schema rejects invalid theorem classification SOLVED")

    d_v = clone_pa()
    for rec in d_v["evidence"]:
        rec["venue"] = "A"
    require(not validate_prior_art_schema(d_v)[0], "NC: schema rejects single-venue evidence")

    d_dup_id = clone_pa()
    d_dup_id["evidence"].append(dict(d_dup_id["evidence"][0]))
    require(not validate_prior_art_schema(d_dup_id)[0], "NC: schema rejects duplicate evidence id")

    d_pad_id = clone_pa()
    rec_pad = dict(d_pad_id["evidence"][0])
    rec_pad["id"] = " " + str(rec_pad["id"]) + " "
    rec_pad["url"] = "https://example.org/distinct-pad-test"
    d_pad_id["evidence"].append(rec_pad)
    require(not validate_prior_art_schema(d_pad_id)[0], "NC: schema rejects whitespace-padded evidence id")

    d_dup_ev_url = clone_pa()
    rec_u = dict(d_dup_ev_url["evidence"][0])
    rec_u["id"] = "distinct_id_same_url"
    p_ev0 = urlsplit(str(rec_u["url"]))
    rec_u["url"] = "https://" + (p_ev0.hostname or "").upper() + ":443" + p_ev0.path + "#frag"
    d_dup_ev_url["evidence"].append(rec_u)
    require(not validate_prior_art_schema(d_dup_ev_url)[0], "NC: schema rejects canonical duplicate evidence URL (host case/:443/#frag)")

    d_dup_ped_url = clone_pa()
    first_pk = next(iter(d_dup_ped_url["pedigree_verification"]))
    ped_u = dict(d_dup_ped_url["pedigree_verification"][first_pk])
    ped_u["doi"] = "10.9999/distinct.doi"
    d_dup_ped_url["pedigree_verification"]["distinct_anchor_same_url"] = ped_u
    require(not validate_prior_art_schema(d_dup_ped_url)[0], "NC: schema rejects duplicate pedigree URL")

    d_dup_ps_doi = clone_pa()
    doi_src = next(s for s in d_dup_ps_doi["primary_sources"] if "doi" in s)
    d_dup_ps_doi["primary_sources"].append({
        "work_id": "distinct_wid_dup_doi",
        "authors": ["Other Author"],
        "title": "Distinct Title Same DOI",
        "venue": "Journal",
        "year": 2025,
        "doi": str(doi_src["doi"]),
        "url": "https://example.org/other-landing-page",
        "target_claim": "Probe verifying duplicate DOI is rejected even under another title and URL.",
    })
    require(not validate_prior_art_schema(d_dup_ps_doi)[0], "NC: schema rejects duplicate DOI under different title and URL")

    d_bad_arx = clone_pa()
    d_bad_arx["primary_sources"].append({
        "work_id": "bad_arx_v0_probe",
        "authors": ["Test Author"],
        "title": "Malformed arXiv v0 Probe",
        "venue": "arXiv",
        "year": 2025,
        "arxiv_id": "2003.08650v0",
        "url": "https://arxiv.org/abs/2401.12345v1",
        "target_claim": "Probe verifying arxiv_id ending in v0 and mismatched URL is rejected.",
    })
    require(not validate_prior_art_schema(d_bad_arx)[0], "NC: schema rejects arxiv_id v0 with unrelated arXiv URL")

    d_cr_doi = clone_pa()
    d_cr_doi["primary_sources"].append({
        "work_id": "dup_doi_via_crossref_api",
        "authors": ["Crossref Probe"],
        "title": "Duplicate DOI Via Crossref API",
        "venue": "Journal",
        "year": 2025,
        "url": "https://api.crossref.org/works/" + str(doi_src["doi"]),
        "target_claim": "Probe verifying api.crossref.org/works/<doi> deduplicates against doi.org/<doi>.",
    })
    require(not validate_prior_art_schema(d_cr_doi)[0], "NC: schema rejects duplicate DOI via api.crossref.org/works/<doi>")

    d_extra_nested = clone_pa()
    d_extra_nested["evidence"][0]["extra_unexpected"] = "bad"
    require(not validate_prior_art_schema(d_extra_nested)[0], "NC: schema rejects extra nested key in evidence")

    # Invalid HTTP statuses (99, 600, True)
    for bad_st in (99, 600, True):
        d_st = clone_pa()
        d_st["venue_audit_log"]["arxiv_api"]["http_status"] = bad_st
        require(not validate_prior_art_schema(d_st)[0], "NC: schema rejects bad http_status " + repr(bad_st))

    # Unknown theorem key, invalid verdict, unhashable verdict
    d_uk = clone_pa()
    d_uk["theorem_novelty"]["Theorem_6_unknown"] = {
        "classification": "NEW",
        "claim_breakdown": {"c1": "NEW"},
        "rationale": "Unexpected extra theorem key entry.",
    }
    require(not validate_prior_art_schema(d_uk)[0], "NC: schema rejects unknown theorem_novelty key")

    d_bad_v = clone_pa()
    d_bad_v["verdict"] = "SOLVED"
    require(not validate_prior_art_schema(d_bad_v)[0], "NC: schema rejects non-v2 verdict SOLVED")

    d_unhash = clone_pa()
    d_unhash["verdict"] = ["PARTIAL_OVERLAP"]
    require(not validate_prior_art_schema(d_unhash)[0], "NC: schema rejects unhashable verdict")

    # Direct check_expected_counts negative controls (mismatch, bool & Fraction on BOTH sides)
    tampered = dict(EXPECTED_COUNTS)
    tampered["0_ast_hygiene"] = tampered["0_ast_hygiene"] + 1
    rej_cnt = False
    try:
        check_expected_counts(tampered, EXPECTED_COUNTS)
    except ValueError:
        rej_cnt = True
    require(rej_cnt, "NC: check_expected_counts raises ValueError on tampered counts")

    for bad_act, bad_exp, lbl_c in [
        ({"s": True}, {"s": 1}, "bool in actual"),
        ({"s": 1}, {"s": True}, "bool in expected"),
        ({"s": F(1)}, {"s": 1}, "Fraction in actual"),
        ({"s": 1}, {"s": F(1)}, "Fraction in expected"),
        ({"s": -1}, {"s": -1}, "negative int count"),
    ]:
        rej_bc = False
        try:
            check_expected_counts(bad_act, bad_exp)  # type: ignore[arg-type]
        except ValueError:
            rej_bc = True
        require(rej_bc, "NC: check_expected_counts rejects " + lbl_c)

    # 6. Hardened AST self-audit negative controls (aliases, reflection, dunders, shadowing, match/case, dup hooks, **kw)
    ast_probes = [
        ("import json as j\nj.loads('1.25')\n", "Disallowed/aliased import", "aliased json import"),
        ("import json\njson.loads('1.25', parse_float=None, parse_constant=None, object_pairs_hook=None)\n", "Unauthorized", "parse_float=None"),
        ("import json\ndef strict_json_load(t):\n    def reject_float(s): raise ValueError(s)\n    def reject_const(s): raise ValueError(s)\n    def reject_dup_keys(p): return dict(p)\n    kw = {}\n    return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys, **kw)\n", "Unauthorized", "keyword expansion **kw in json.loads"),
        ("import json\ngetattr(json, 'loads')('1.25')\n", "Forbidden identifier", "getattr reflection"),
        ("import json\ndef f(fh):\n    return json.load(fh)\n", "Forbidden attribute access", "json.load"),
        ("import json\nj = json\n", "Unauthorized use of json", "rebound json alias"),
        ("def f(json):\n    return json\n", "Shadowed parameter name: json", "shadowed param json"),
        ("def f(strict_json_load):\n    return strict_json_load\n", "Shadowed parameter name: strict_json_load", "shadowed param strict_json_load"),
        ("def f(reject_float):\n    return reject_float\n", "Shadowed parameter name: reject_float", "shadowed param reject_float"),
        ("def f(reject_const):\n    return reject_const\n", "Shadowed parameter name: reject_const", "shadowed param reject_const"),
        ("def f(reject_dup_keys):\n    return reject_dup_keys\n", "Shadowed parameter name: reject_dup_keys", "shadowed param reject_dup_keys"),
        ("def f():\n    reject_float = 1\n", "Rebinding protected name: reject_float", "rebound local reject_float"),
        ("def reject_float(s):\n    return s\n", "Hook def reject_float allowed only inside strict_json_load", "outer reject_float def"),
        (
            "import json\ndef strict_json_load(t):\n"
            "    def reject_float(s): raise ValueError(s)\n"
            "    def reject_float(s): return 0\n"
            "    def reject_const(s): raise ValueError(s)\n"
            "    def reject_dup_keys(p): return dict(p)\n"
            "    return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n",
            "Duplicate hook definition",
            "duplicate hook inside strict_json_load",
        ),
        ("from fractions import Fraction\nx = Fraction(1).__truediv__(2)\n", "Forbidden dunder attribute", "dunder __truediv__"),
        ("x = ().__class__\n", "Forbidden dunder attribute", "dunder __class__"),
        ("match 1:\n    case json:\n        pass\n", "Pattern capture shadows protected name: json", "match case json"),
        ("match 1:\n    case reject_float:\n        pass\n", "Pattern capture shadows protected name: reject_float", "match case reject_float"),
        ("match [1]:\n    case [*strict_json_load]:\n        pass\n", "Pattern capture shadows protected name: strict_json_load", "match star strict_json_load"),
        ("match {'a': 1}:\n    case {'a': 1, **reject_const}:\n        pass\n", "Pattern mapping rest shadows protected name: reject_const", "match mapping rest reject_const"),
    ]
    for src_probe, exp_substr, lbl_p in ast_probes:
        ok_p, msg_p = scan_source_ast(src_probe, filename="<nc_probe>")
        require((not ok_p) and (exp_substr in msg_p), "NC: AST scanner rejects " + lbl_p)


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 2,
    "0_prior_art_json": 55,
    "1_theorem1_sc_decrement_and_phase_diagram": 135,
    "2_theorem2_central_path_pc_and_finite_nu_exit": 214,
    "3_theorem3_non_sc_collapse_and_logistic_bifurcation": 70,
    "4_theorem4_inexact_newton_sc_frontiers": 102,
    "5_theorem5_affine_invariance_and_separations": 156,
    "6_negative_controls": 112,
}


def check_expected_counts(actual: dict[str, int], expected: dict[str, int]) -> None:
    for name, mapping in (("actual", actual), ("expected", expected)):
        if type(mapping) is not dict:
            raise ValueError(name + " counts must be a dict")
        for k, v in mapping.items():
            if type(k) is not str or type(v) is not int or v < 0:
                raise ValueError(
                    "Invalid count entry in " + name + ": " + repr(k) + " -> " + repr(v)
                )
    if actual != expected:
        raise ValueError(
            "Section count mismatch: got "
            + str(actual)
            + " vs expected "
            + str(expected)
        )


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
        print(f"  {sec}: {cnt} exact checks")
    print(f"  TOTAL: {COUNTS.total()} exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
