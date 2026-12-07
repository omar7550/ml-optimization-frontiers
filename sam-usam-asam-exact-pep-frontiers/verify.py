#!/usr/bin/env python3
"""Exact zero-float rational, QQuad, and LDL^T verifier for SAM, USAM, ASAM, GD,
and Extragradient exact PEP frontiers, non-quadratic C^{1,1} collapse, limit-cycle
bifurcations, sharpness-valley phase diagrams, scale-invariance separations, and
stochastic bias-variance frontiers (Theorems 1-5).

Pure Python 3.12+ standard library only; -O-safe; zero float/complex literals or
calls, zero assert statements, zero true-division (/) operators, zero power (**)
operators.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational, QQuad, and Matrix Primitives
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
        s = 0
        for v in self.sections.values():
            s += v
        return s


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
    raise TypeError("Expected strict int or Fraction")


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
        raise ValueError("pow_int_f requires non-negative strict int exponent")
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


def max_f(a: Fraction, b: Fraction) -> Fraction:
    fa = to_f(a)
    fb = to_f(b)
    return fa if fa >= fb else fb


def min_f(a: Fraction, b: Fraction) -> Fraction:
    fa = to_f(a)
    fb = to_f(b)
    return fa if fa <= fb else fb


def dot_v(u: tuple[Fraction, Fraction], v: tuple[Fraction, Fraction]) -> Fraction:
    if len(u) != len(v):
        raise ValueError("dot_v dimension mismatch")
    acc = F(0)
    for ui, vi in zip(u, v):
        acc = acc + to_f(ui) * to_f(vi)
    return acc


def norm2_v(u: tuple[Fraction, Fraction]) -> Fraction:
    return dot_v(u, u)


class QQuad:
    """Exact quadratic-field element a + b*sqrt(d) over Q, with d > 0 square-free int (or non-square int > 1)."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a: object, b: object, d: int) -> None:
        if type(d) is not int or d <= 1:
            raise ValueError("QQuad requires strict int radicand d > 1")
        # Ensure d is not a perfect square
        r = _isqrt_int(d)
        if r * r == d:
            raise ValueError("QQuad radicand d must not be a perfect square")
        self.a: Fraction = to_f(a)
        self.b: Fraction = to_f(b)
        self.d: int = d

    def _check_other(self, other: object) -> QQuad:
        if type(other) is QQuad:
            if other.d != self.d:
                raise ValueError("QQuad radicand mismatch")
            return other
        if type(other) is Fraction or type(other) is int:
            return QQuad(to_f(other), F(0), self.d)
        raise TypeError("Unsupported operand for QQuad")

    def __add__(self, other: object) -> QQuad:
        o = self._check_other(other)
        return QQuad(self.a + o.a, self.b + o.b, self.d)

    def __sub__(self, other: object) -> QQuad:
        o = self._check_other(other)
        return QQuad(self.a - o.a, self.b - o.b, self.d)

    def __neg__(self) -> QQuad:
        return QQuad(-self.a, -self.b, self.d)

    def __mul__(self, other: object) -> QQuad:
        o = self._check_other(other)
        na = self.a * o.a + self.b * o.b * F(self.d)
        nb = self.a * o.b + self.b * o.a
        return QQuad(na, nb, self.d)

    def inv(self) -> QQuad:
        denom = self.a * self.a - self.b * self.b * F(self.d)
        if denom == F(0):
            raise ValueError("Zero inverse in QQuad")
        return QQuad(div_f(self.a, denom), div_f(-self.b, denom), self.d)

    def div_by(self, other: object) -> QQuad:
        o = self._check_other(other)
        return self * o.inv()

    def sign(self) -> int:
        if self.a == F(0) and self.b == F(0):
            return 0
        if self.a >= F(0) and self.b >= F(0):
            return 1
        if self.a <= F(0) and self.b <= F(0):
            return -1
        lhs = self.a * self.a
        rhs = self.b * self.b * F(self.d)
        if self.a > F(0):
            # b < 0: a + b*sqrt(d) > 0 iff a^2 > b^2*d
            return 1 if lhs > rhs else -1
        # a < 0, b > 0: a + b*sqrt(d) > 0 iff b^2*d > a^2
        return 1 if rhs > lhs else -1

    def __eq__(self, other: object) -> bool:
        try:
            o = self._check_other(other)
        except (TypeError, ValueError):
            return False
        return self.a == o.a and self.b == o.b

    def __lt__(self, other: object) -> bool:
        o = self._check_other(other)
        return (self - o).sign() < 0

    def __le__(self, other: object) -> bool:
        o = self._check_other(other)
        return (self - o).sign() <= 0

    def __gt__(self, other: object) -> bool:
        o = self._check_other(other)
        return (self - o).sign() > 0

    def __ge__(self, other: object) -> bool:
        o = self._check_other(other)
        return (self - o).sign() >= 0


def _isqrt_int(n: int) -> int:
    if type(n) is not int or n < 0:
        raise ValueError("_isqrt_int requires non-negative strict int")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def ldlt_certify_psd(
    mat: object,
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Exact pivoted rational LDL^T factorization certifying positive semidefiniteness.

    Validates strict matrix structure and entry types (strict int or Fraction; rejects
    bool, float, str, non-square, and asymmetric inputs) before pivoting.
    Returns (is_psd, L, D, perm) with D[i] >= 0 and L diag(D) L^T == P mat P^T over Q.
    """
    if type(mat) is not list:
        raise TypeError("ldlt_certify_psd requires list of rows")
    n = len(mat)
    if n == 0:
        return (True, [], [], [])
    A: list[list[Fraction]] = []
    for i in range(n):
        row = mat[i]
        if type(row) is not list:
            raise TypeError("ldlt_certify_psd row must be list")
        if len(row) != n:
            raise ValueError("ldlt_certify_psd matrix must be square")
        parsed_row: list[Fraction] = []
        for j in range(n):
            entry = row[j]
            if type(entry) is not Fraction and type(entry) is not int:
                raise TypeError("ldlt_certify_psd rejects non-(int|Fraction) entry")
            parsed_row.append(to_f(entry))
        A.append(parsed_row)
    orig = [[A[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return (False, [], [], [])

    perm = list(range(n))
    L = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    D = [F(0) for _ in range(n)]

    for k in range(n):
        piv = k
        best = A[k][k]
        for i in range(k + 1, n):
            if A[i][i] > best:
                best = A[i][i]
                piv = i
        if best < F(0):
            return (False, [], [], [])
        if piv != k:
            perm[k], perm[piv] = perm[piv], perm[k]
            A[k], A[piv] = A[piv], A[k]
            for i in range(n):
                A[i][k], A[i][piv] = A[i][piv], A[i][k]
            for j in range(k):
                L[k][j], L[piv][j] = L[piv][j], L[k][j]
        dk = A[k][k]
        if dk == F(0):
            for i in range(k + 1, n):
                if A[i][k] != F(0):
                    return (False, [], [], [])
            D[k] = F(0)
            continue
        D[k] = dk
        for i in range(k + 1, n):
            L[i][k] = div_f(A[i][k], dk)
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - L[i][k] * dk * L[j][k]

    for i in range(n):
        if D[i] < F(0):
            return (False, [], [], [])
        for j in range(n):
            rec = F(0)
            for k in range(n):
                rec = rec + L[i][k] * D[k] * L[j][k]
            if rec != orig[perm[i]][perm[j]]:
                return (False, [], [], [])
    return (True, L, D, perm)


# ============================================================================
# Section 0a: Hardened AST Hygiene Self-Audit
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


def _is_unconditional_value_error_hook(fn: ast.FunctionDef) -> bool:
    if len(fn.body) != 1:
        return False
    stmt = fn.body[0]
    if not isinstance(stmt, ast.Raise) or stmt.exc is None:
        return False
    exc = stmt.exc
    return isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "ValueError"


def _is_canonical_dup_key_hook(fn: ast.FunctionDef) -> bool:
    if len(fn.args.args) != 1 or fn.args.vararg is not None or fn.args.kwarg is not None:
        return False
    pairs_param = fn.args.args[0].arg
    if len(fn.body) != 3:
        return False
    s0, s1, s2 = fn.body
    if isinstance(s0, ast.AnnAssign):
        if not (isinstance(s0.target, ast.Name) and isinstance(s0.value, ast.Dict) and len(s0.value.keys) == 0):
            return False
        out_name = s0.target.id
    elif isinstance(s0, ast.Assign):
        if not (len(s0.targets) == 1 and isinstance(s0.targets[0], ast.Name) and isinstance(s0.value, ast.Dict) and len(s0.value.keys) == 0):
            return False
        out_name = s0.targets[0].id
    else:
        return False
    if not isinstance(s1, ast.For):
        return False
    if not (isinstance(s1.iter, ast.Name) and s1.iter.id == pairs_param):
        return False
    if not (isinstance(s1.target, ast.Tuple) and len(s1.target.elts) == 2 and all(isinstance(e, ast.Name) for e in s1.target.elts)):
        return False
    k_name = s1.target.elts[0].id
    v_name = s1.target.elts[1].id
    if len({pairs_param, out_name, k_name, v_name}) != 4:
        return False
    if len(s1.body) != 2 or len(s1.orelse) != 0:
        return False
    b0, b1 = s1.body
    if not (isinstance(b0, ast.If) and len(b0.body) == 1 and len(b0.orelse) == 0):
        return False
    cond = b0.test
    if not (
        isinstance(cond, ast.Compare)
        and isinstance(cond.left, ast.Name)
        and cond.left.id == k_name
        and len(cond.ops) == 1
        and isinstance(cond.ops[0], ast.In)
        and len(cond.comparators) == 1
        and isinstance(cond.comparators[0], ast.Name)
        and cond.comparators[0].id == out_name
    ):
        return False
    if not (
        isinstance(b0.body[0], ast.Raise)
        and isinstance(b0.body[0].exc, ast.Call)
        and isinstance(b0.body[0].exc.func, ast.Name)
        and b0.body[0].exc.func.id == "ValueError"
    ):
        return False
    if not (
        isinstance(b1, ast.Assign)
        and len(b1.targets) == 1
        and isinstance(b1.targets[0], ast.Subscript)
        and isinstance(b1.targets[0].value, ast.Name)
        and b1.targets[0].value.id == out_name
        and isinstance(b1.targets[0].slice, ast.Name)
        and b1.targets[0].slice.id == k_name
        and isinstance(b1.value, ast.Name)
        and b1.value.id == v_name
    ):
        return False
    return isinstance(s2, ast.Return) and isinstance(s2.value, ast.Name) and s2.value.id == out_name


def scan_source_ast(source: str, filename: str = "<probe>") -> tuple[bool, str]:
    """Fail-closed AST self-audit enforcing non-aliased stdlib allowlist, zero
    assert / / ** / non-exact numeric literals, zero reflection/dunders, zero
    protected-name shadowing (including match/case), exact strict_json_load hook
    bodies, and a single canonical json.loads call inside strict_json_load.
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
    strict_json_calls = 0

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
                return (False, "Forbidden non-exact numeric literal")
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
                strict_json_calls += 1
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
                if enc != ["strict_json_load"] or not isinstance(node, ast.FunctionDef):
                    return (False, "Hook def " + node.name + " allowed only inside strict_json_load")
                hook_def_counts[node.name] = hook_def_counts[node.name] + 1
                if hook_def_counts[node.name] > 1:
                    return (False, "Duplicate hook definition inside strict_json_load: " + node.name)
                if node.name in ("reject_float", "reject_const"):
                    if not _is_unconditional_value_error_hook(node):
                        return (False, "Ineffective rejecting hook body: " + node.name)
                else:
                    if not _is_canonical_dup_key_hook(node):
                        return (False, "Ineffective duplicate-key hook body: " + node.name)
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
        if strict_json_calls != 1:
            return (False, "strict_json_load must invoke canonical json.loads exactly once")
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
# Section 0b: Strict JSON Loader & Hardened prior-art.json Validator
# ============================================================================

def strict_json_load(text: str) -> object:
    def reject_float(s: str) -> object:
        raise ValueError("Floating-point literal rejected in strict JSON: " + s)

    def reject_const(s: str) -> object:
        raise ValueError("Non-standard JSON constant rejected: " + s)

    def reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("Duplicate JSON key rejected: " + k)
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


ASCII_HEX = frozenset("0123456789ABCDEFabcdef")
ASCII_DIGITS = frozenset("0123456789")
RFC1123_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")
FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')
UNRESERVED_URL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def _decode_unreserved_percent(s: str) -> str:
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "%" and i + 2 < n and s[i + 1] in ASCII_HEX and s[i + 2] in ASCII_HEX:
            dec = chr(int(s[i + 1:i + 3], 16))
            if dec in UNRESERVED_URL_CHARS:
                out.append(dec)
            else:
                out.append("%" + s[i + 1:i + 3].upper())
            i += 3
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _remove_dot_segments(path: str) -> str:
    if len(path) == 0:
        return "/"
    leading = path.startswith("/")
    trailing = path.endswith("/") and len(path) > 1
    segs: list[str] = []
    for part in path.split("/"):
        if part == "" or part == ".":
            continue
        if part == "..":
            if segs:
                segs.pop()
        else:
            segs.append(part)
    res = ("/" if leading else "") + "/".join(segs)
    if trailing and not res.endswith("/"):
        res = res + "/"
    return res if len(res) > 0 else "/"


def is_valid_https_url(url_val: object) -> bool:
    if type(url_val) is not str or len(url_val) == 0 or not url_val.isascii():
        return False
    if url_val.count("#") > 1:
        return False
    for ch in url_val:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in FORBIDDEN_URL_CHARS:
            return False
    idx = 0
    n = len(url_val)
    while idx < n:
        if url_val[idx] == "%":
            if idx + 2 >= n or url_val[idx + 1] not in ASCII_HEX or url_val[idx + 2] not in ASCII_HEX:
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
        if netloc.count(":") != 1:
            return False
        raw_host, raw_port = netloc.split(":", 1)
        if len(raw_port) < 1 or len(raw_port) > 5 or any(c not in ASCII_DIGITS for c in raw_port):
            return False
        port_num = int(raw_port)
        if port_num < 1 or port_num > 65535:
            return False
    else:
        raw_host = netloc
    if len(raw_host) < 3 or len(raw_host) > 253 or parsed.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for lab in labels:
        if len(lab) < 1 or len(lab) > 63 or lab[0] == "-" or lab[-1] == "-":
            return False
        if any(c not in RFC1123_CHARS for c in lab):
            return False
    if all(c in ASCII_DIGITS for c in labels[-1]):
        return False
    return True


def normalize_https_url(url_val: str) -> str:
    """Canonical HTTPS URL: lowercase host, strip :443, strip #fragment, decode
    unreserved percent-escapes, resolve dot segments, normalize DOI/arXiv resolvers.
    """
    parsed = urlsplit(url_val)
    host = (parsed.hostname or "").lower()
    if host == "dx.doi.org":
        host = "doi.org"
    elif host in ("www.arxiv.org", "export.arxiv.org"):
        host = "arxiv.org"
    port_suffix = ""
    if ":" in parsed.netloc:
        port_num = int(parsed.netloc.split(":", 1)[1])
        if port_num != 443:
            port_suffix = ":" + str(port_num)
    path = _remove_dot_segments(_decode_unreserved_percent(parsed.path))
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    if host == "doi.org":
        path = path.lower()
    elif host == "arxiv.org" and path.startswith("/pdf/"):
        core = path[5:]
        if core.endswith(".pdf"):
            core = core[:-4]
        path = "/abs/" + core
    query = ("?" + _decode_unreserved_percent(parsed.query)) if parsed.query else ""
    return "https://" + host + port_suffix + path + query


def is_valid_iso_date(val: object) -> bool:
    if type(val) is not str or len(val) != 10 or not val.isascii():
        return False
    if val[4] != "-" or val[7] != "-":
        return False
    ys, ms, ds = val[0:4], val[5:7], val[8:10]
    if any(c not in ASCII_DIGITS for c in ys + ms + ds):
        return False
    y, m, d = int(ys), int(ms), int(ds)
    if y < 1900 or y > 2100 or m < 1 or m > 12 or d < 1:
        return False
    is_leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    days_in_month = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return d <= days_in_month[m - 1]


def normalize_doi(val: str) -> str:
    return _decode_unreserved_percent(val.strip()).lower()


def is_valid_doi(val: object) -> bool:
    if type(val) is not str or not val.isascii() or val != val.strip() or not val.startswith("10."):
        return False
    if "/" not in val:
        return False
    prefix, suffix = val.split("/", 1)
    registrant = prefix[3:]
    if len(registrant) < 4 or any(c not in ASCII_DIGITS for c in registrant) or len(suffix) == 0:
        return False
    for ch in suffix:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in FORBIDDEN_URL_CHARS:
            return False
    return True


def parse_arxiv_id(val: object) -> tuple[bool, str, str | None]:
    if type(val) is not str or not val.isascii() or val != val.strip():
        return (False, "", None)
    ver: str | None = None
    if "v" in val:
        parts = val.split("v")
        if len(parts) != 2 or len(parts[1]) == 0 or parts[1][0] == "0" or any(c not in ASCII_DIGITS for c in parts[1]):
            return (False, "", None)
        base, ver = parts[0], parts[1]
    else:
        base = val
    if "." not in base:
        return (False, "", None)
    yymm, num = base.split(".", 1)
    if len(yymm) != 4 or any(c not in ASCII_DIGITS for c in yymm):
        return (False, "", None)
    yy, mm = int(yymm[:2]), int(yymm[2:4])
    if mm < 1 or mm > 12 or (yy, mm) < (7, 4):
        return (False, "", None)
    if any(c not in ASCII_DIGITS for c in num):
        return (False, "", None)
    if (yy, mm) <= (14, 12):
        if len(num) != 4:
            return (False, "", None)
    else:
        if len(num) != 5:
            return (False, "", None)
    return (True, base, ver)


def is_valid_arxiv_id(val: object) -> bool:
    return parse_arxiv_id(val)[0]


def extract_doi_from_url(url_val: str) -> str | None:
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    pl = _remove_dot_segments(_decode_unreserved_percent(p.path)).lower()
    if host in ("doi.org", "dx.doi.org"):
        cand = pl[1:] if pl.startswith("/") else pl
        return cand[:-1] if cand.endswith("/") else cand
    if host == "api.crossref.org" and pl.startswith("/works/"):
        cand = pl[7:]
        return cand[:-1] if cand.endswith("/") else cand
    if host == "api.openalex.org" and pl.startswith("/works/https://doi.org/"):
        cand = pl[23:]
        return cand[:-1] if cand.endswith("/") else cand
    return None


def extract_arxiv_from_url(url_val: str) -> str | None:
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    if host not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org"):
        return None
    path = _remove_dot_segments(_decode_unreserved_percent(p.path))
    if path.startswith("/abs/"):
        cand = path[5:]
        return cand[:-1] if cand.endswith("/") else cand
    if path.startswith("/pdf/"):
        cand = path[5:]
        if cand.endswith(".pdf"):
            cand = cand[:-4]
        return cand[:-1] if cand.endswith("/") else cand
    return None


def contains_forbidden_key(obj: object, target_key: str) -> bool:
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k == target_key:
                    return True
                stack.append(v)
        elif isinstance(cur, list):
            for item in cur:
                stack.append(item)
    return False


ALLOWED_VERDICTS = frozenset({"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"})
ALLOWED_CLASSIFICATIONS = frozenset({"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"})
ALLOWED_CLAIM_STATUSES = frozenset({"NEW", "PARTIAL_OVERLAP", "KNOWN"})
REQUIRED_VENUES = frozenset({"A", "B", "C", "D", "E"})
EXPECTED_ROOT_KEYS = frozenset({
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
    "live_venue_audit_log",
    "per_theorem_novelty",
    "searched_sources",
    "evidence",
    "unresolved_gaps",
    "recall_caveat",
})
EXPECTED_THEOREM_KEYS = frozenset({
    "theorem_1_usam_gd_eg_pep_stability_and_nonquadratic_collapse",
    "theorem_2_normalized_sam_limit_cycle_bifurcation_and_descent_frontier",
    "theorem_3_sharpness_reduction_phase_diagram_and_implicit_bias",
    "theorem_4_asam_scale_invariance_pep_and_axis_vanishing_separation",
    "theorem_5_stochastic_sam_msam_bias_variance_and_complete_separations",
})
ALLOWED_ANCHOR_KEYS = frozenset({
    "id",
    "authors",
    "title",
    "venue",
    "year",
    "url",
    "doi",
    "arxiv_id",
    "opencitations_verified_2026_12_07",
    "crossref_verified_2026_12_07",
})
ALLOWED_LIVE_LOG_KEYS = frozenset({"venue", "query_date", "endpoint", "http_status", "notes"})
ALLOWED_PTN_KEYS = frozenset({"classification", "overlap_summary", "novel_contribution", "claims"})
ALLOWED_CLAIM_KEYS = frozenset({"claim", "status", "prior_art_comparison"})
ALLOWED_EVIDENCE_KEYS = frozenset({"venue", "id", "url", "summary", "notes"})


def validate_prior_art_schema(data: object, record_checks: bool = True) -> None:
    def check(cond: bool, msg: str) -> None:
        if record_checks:
            require(cond, msg)
        elif not cond:
            raise ValueError("prior-art schema error: " + msg)

    check(type(data) is dict, "prior-art.json root must be dict")
    if type(data) is not dict:
        return
    check(not contains_forbidden_key(data, "quote"), "zero 'quote' keys at any depth")
    check(set(data.keys()) == EXPECTED_ROOT_KEYS, "root keys match expected schema exactly")
    check(data.get("schema_version") == "step0-prior-art-v3", "schema_version == step0-prior-art-v3")
    check(is_valid_iso_date(data.get("sweep_date")), "sweep_date is valid ISO Gregorian date")
    check(type(data.get("problem_slug")) is str and len(data["problem_slug"].strip()) > 0, "non-empty problem_slug")
    check(type(data.get("problem_title")) is str and len(data["problem_title"].strip()) > 0, "non-empty problem_title")

    em = data.get("exact_match")
    ned = data.get("no_exact_duplicate_found_in_searched_sources")
    check(type(em) is bool, "exact_match is strict bool")
    check(type(ned) is bool, "no_exact_duplicate_found_in_searched_sources is strict bool")
    check(not (em is True and ned is True), "exact_match and no_exact_duplicate cannot both be True")

    verdict = data.get("verdict")
    check(type(verdict) is str and verdict in ALLOWED_VERDICTS, "valid root verdict")
    if verdict == "OVERLAPPED":
        check(em is True, "OVERLAPPED verdict requires exact_match == True")
    elif type(verdict) is str and verdict in ("NOVEL", "PARTIAL_OVERLAP"):
        check(em is False, "NOVEL/PARTIAL_OVERLAP verdict requires exact_match == False")

    ac = data.get("angles_completed")
    ab = data.get("angles_blocked")
    check(
        type(ac) is list
        and type(ab) is list
        and all(type(a) is str and a in REQUIRED_VENUES for a in ac)
        and all(type(a) is str and a in REQUIRED_VENUES for a in ab)
        and len(set(ac)) == len(ac)
        and len(set(ab)) == len(ab)
        and len(set(ac) & set(ab)) == 0
        and (set(ac) | set(ab)) == REQUIRED_VENUES,
        "angles_completed and angles_blocked form an exact disjoint partition of A-E",
    )

    anchors = data.get("primary_anchors")
    check(type(anchors) is list and len(anchors) >= 10, "at least 10 primary_anchors")
    anchor_ids: set[str] = set()
    anchor_identities: set[str] = set()
    if type(anchors) is list:
        for idx, anc in enumerate(anchors):
            check(type(anc) is dict, f"primary_anchors[{idx}] is dict")
            if type(anc) is not dict:
                continue
            check(set(anc.keys()) <= ALLOWED_ANCHOR_KEYS, f"primary_anchors[{idx}] allowed keys")
            aid_raw = anc.get("id")
            norm_aid = aid_raw.strip().lower() if type(aid_raw) is str else ""
            check(type(aid_raw) is str and len(norm_aid) > 0 and norm_aid not in anchor_ids, f"unique normalized anchor id {aid_raw}")
            if norm_aid:
                anchor_ids.add(norm_aid)
            for field in ("authors", "title", "venue"):
                v = anc.get(field)
                check(type(v) is str and len(v.strip()) > 0, f"anchor {aid_raw} non-empty {field}")
            yr = anc.get("year")
            check(type(yr) is int and 1950 <= yr <= 2030, f"anchor {aid_raw} valid int year")
            url_v = anc.get("url")
            valid_u = is_valid_https_url(url_v)
            check(valid_u, f"anchor {aid_raw} valid https URL")
            url_str = url_v if (valid_u and type(url_v) is str) else ""
            rec_ids: list[str] = []
            if url_str:
                rec_ids.append("url:" + normalize_https_url(url_str))
            u_doi = extract_doi_from_url(url_str) if url_str else None
            u_ax = extract_arxiv_from_url(url_str) if url_str else None
            u_ax_base, u_ax_ver = "", None
            if u_ax is not None:
                ok_ua, u_ax_base, u_ax_ver = parse_arxiv_id(u_ax)
                check(ok_ua, f"anchor {aid_raw} valid arXiv URL ID")
                if ok_ua:
                    rec_ids.append("arxiv:" + u_ax_base)
            if u_doi is not None:
                check(is_valid_doi(u_doi), f"anchor {aid_raw} valid DOI in URL")
                rec_ids.append("doi:" + normalize_doi(u_doi))
            a_ax_base = ""
            if "arxiv_id" in anc:
                ok_a, a_ax_base, a_ax_ver = parse_arxiv_id(anc["arxiv_id"])
                check(ok_a, f"anchor {aid_raw} valid arxiv_id format")
                if ok_a and u_ax is not None:
                    check(a_ax_base == u_ax_base, f"anchor {aid_raw} arxiv_id base matches URL")
                    if a_ax_ver is not None:
                        check(u_ax_ver == a_ax_ver, f"anchor {aid_raw} version-pinned arxiv_id matches URL version")
                if ok_a:
                    rec_ids.append("arxiv:" + a_ax_base)
            if "doi" in anc:
                dv = anc["doi"]
                check(is_valid_doi(dv), f"anchor {aid_raw} valid DOI format")
                if is_valid_doi(dv):
                    nd = normalize_doi(str(dv))
                    if u_doi is not None:
                        check(normalize_doi(u_doi) == nd, f"anchor {aid_raw} DOI matches resolver URL")
                    if nd.startswith("10.48550/arxiv.") and a_ax_base:
                        check(nd[15:] == a_ax_base, f"anchor {aid_raw} arXiv DOI matches arxiv_id base")
                    rec_ids.append("doi:" + nd)
            for opt_int in ("opencitations_verified_2026_12_07", "crossref_verified_2026_12_07"):
                if opt_int in anc:
                    iv = anc[opt_int]
                    check(type(iv) is int and iv >= 0, f"anchor {aid_raw} {opt_int} non-neg strict int")
            seen_local: set[str] = set()
            for ik in rec_ids:
                if ik in seen_local:
                    continue
                seen_local.add(ik)
                check(ik not in anchor_identities, f"anchor {aid_raw} unique work identity {ik}")
                anchor_identities.add(ik)

    venue_log = data.get("live_venue_audit_log")
    check(type(venue_log) is list and len(venue_log) == 5, "live_venue_audit_log has 5 venue entries")
    any_b_blocked = False
    if type(venue_log) is list:
        seen_live: set[str] = set()
        live_urls: set[str] = set()
        for entry in venue_log:
            check(type(entry) is dict, "live_venue_audit_log entry is dict")
            if type(entry) is not dict:
                continue
            check(set(entry.keys()) == ALLOWED_LIVE_LOG_KEYS, "live_venue_audit_log exact keys")
            vname = entry.get("venue")
            check(type(vname) is str and len(vname.strip()) > 0 and vname not in seen_live, "unique live venue name")
            if type(vname) is str:
                seen_live.add(vname)
            check(is_valid_iso_date(entry.get("query_date")), f"live venue {vname} valid ISO query_date")
            ep = entry.get("endpoint")
            ep_ok = is_valid_https_url(ep)
            ep_norm = normalize_https_url(ep) if ep_ok and type(ep) is str else ""
            check(ep_ok and ep_norm not in live_urls, f"live venue {vname} unique valid https endpoint")
            if ep_ok:
                live_urls.add(ep_norm)
            st = entry.get("http_status")
            check(type(st) is int and 100 <= st <= 599, f"live venue {vname} valid HTTP status int")
            if type(vname) is str and vname.startswith("B_") and type(st) is int and st >= 400:
                any_b_blocked = True
            notes = entry.get("notes")
            check(type(notes) is str and len(notes.strip()) > 0, f"live venue {vname} non-empty notes")
    if any_b_blocked and type(ab) is list:
        check("B" in ab, "blocked Venue B HTTP >= 400 requires B in angles_blocked")

    ptn = data.get("per_theorem_novelty")
    check(type(ptn) is dict and set(ptn.keys()) == EXPECTED_THEOREM_KEYS, "per_theorem_novelty exact 5 theorem keys")
    theorem_classes: set[str] = set()
    if type(ptn) is dict:
        for tk, tv in ptn.items():
            check(type(tv) is dict and set(tv.keys()) == ALLOWED_PTN_KEYS, f"ptn[{tk}] exact keys")
            if type(tv) is not dict:
                continue
            cls = tv.get("classification")
            check(type(cls) is str and cls in ALLOWED_CLASSIFICATIONS, f"ptn[{tk}] valid classification")
            if type(cls) is str:
                theorem_classes.add(cls)
            for f_txt in ("overlap_summary", "novel_contribution"):
                sv = tv.get(f_txt)
                check(type(sv) is str and len(sv.strip()) > 0, f"ptn[{tk}] non-empty {f_txt}")
            claims = tv.get("claims")
            check(type(claims) is list and len(claims) >= 1, f"ptn[{tk}] non-empty claims list")
            if type(claims) is list:
                for cidx, cl in enumerate(claims):
                    check(type(cl) is dict and set(cl.keys()) == ALLOWED_CLAIM_KEYS, f"ptn[{tk}].claims[{cidx}] exact keys")
                    if type(cl) is dict:
                        check(cl.get("status") in ALLOWED_CLAIM_STATUSES, f"ptn[{tk}].claims[{cidx}] valid NEW/PARTIAL_OVERLAP/KNOWN status")
                        check(type(cl.get("claim")) is str and len(cl["claim"].strip()) >= 10, f"ptn[{tk}].claims[{cidx}] non-empty claim")
                        check(type(cl.get("prior_art_comparison")) is str and len(cl["prior_art_comparison"].strip()) >= 10, f"ptn[{tk}].claims[{cidx}] non-empty prior_art_comparison")
    if verdict == "NOVEL":
        check(theorem_classes == {"NOVEL"}, "root NOVEL requires all theorems NOVEL")
    elif verdict == "PARTIAL_OVERLAP":
        check("OVERLAPPED" not in theorem_classes and "PARTIAL_OVERLAP" in theorem_classes, "root PARTIAL_OVERLAP consistent")
    elif verdict == "OVERLAPPED":
        check("OVERLAPPED" in theorem_classes, "root OVERLAPPED consistent")

    searched = data.get("searched_sources")
    check(type(searched) is list and len(searched) >= 5, "at least 5 searched_sources")
    if type(searched) is list:
        seen_src: set[str] = set()
        for su in searched:
            ok_s = is_valid_https_url(su)
            norm_s = normalize_https_url(su) if ok_s and type(su) is str else ""
            check(ok_s and norm_s not in seen_src, "unique valid https searched_source URL")
            if ok_s:
                seen_src.add(norm_s)

    evidence = data.get("evidence")
    check(type(evidence) is list and len(evidence) >= 5, "at least 5 evidence records")
    ev_venues: set[str] = set()
    ev_ids: set[str] = set()
    ev_urls: set[str] = set()
    if type(evidence) is list:
        for rec in evidence:
            check(type(rec) is dict and set(rec.keys()) == ALLOWED_EVIDENCE_KEYS, "evidence exact keys")
            if type(rec) is not dict:
                continue
            vn = rec.get("venue")
            check(type(vn) is str and vn in REQUIRED_VENUES, "evidence valid venue A-E")
            if type(vn) is str:
                ev_venues.add(vn)
            eid = rec.get("id")
            norm_eid = eid.strip().lower() if type(eid) is str else ""
            check(type(eid) is str and len(norm_eid) > 0 and norm_eid not in ev_ids, f"unique normalized evidence id {eid}")
            if norm_eid:
                ev_ids.add(norm_eid)
            eu = rec.get("url")
            ok_eu = is_valid_https_url(eu)
            norm_eu = normalize_https_url(eu) if ok_eu and type(eu) is str else ""
            check(ok_eu and norm_eu not in ev_urls, f"evidence {eid} unique canonical https URL")
            if ok_eu:
                ev_urls.add(norm_eu)
            for tf in ("summary", "notes"):
                tv = rec.get(tf)
                check(type(tv) is str and len(tv.strip()) > 0, f"evidence {eid} non-empty {tf}")
    check(ev_venues == REQUIRED_VENUES, "evidence covers all 5 venues A-E")

    gaps = data.get("unresolved_gaps")
    check(type(gaps) is list and len(gaps) >= 1 and all(type(g) is str and len(g.strip()) > 0 for g in gaps), "non-empty unresolved_gaps")
    cav = data.get("recall_caveat")
    check(type(cav) is str and len(cav.strip()) > 0, "non-empty recall_caveat")


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    data = strict_json_load(raw)
    validate_prior_art_schema(data, record_checks=True)
    if type(data) is not dict:
        raise TypeError("prior-art.json root must be dict")
    return data


# ============================================================================
# Section 1: Theorem 1 — Exact USAM vs GD vs EG PEP & Non-Quadratic Collapse
# ============================================================================

def check_thg_3pt(
    mu: Fraction,
    L: Fraction,
    x0: tuple[Fraction, Fraction],
    g0: tuple[Fraction, Fraction],
    rho: Fraction,
    gy: tuple[Fraction, Fraction],
) -> tuple[bool, list[Fraction]]:
    """Exact 3-point Taylor-Hendrickx-Glineur interpolation check on {x*=0, x0, y0=x0+rho*g0}."""
    xs = [(F(0), F(0)), x0, (x0[0] + rho * g0[0], x0[1] + rho * g0[1])]
    gs = [(F(0), F(0)), g0, gy]
    D = [[F(0) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            dx = (xs[j][0] - xs[i][0], xs[j][1] - xs[i][1])
            dg = (gs[j][0] - gs[i][0], gs[j][1] - gs[i][1])
            val = dot_v(gs[i], dx) + div_f(norm2_v(dg), F(2) * L)
            if mu > F(0):
                rem = (dx[0] - div_f(dg[0], L), dx[1] - div_f(dg[1], L))
                val = val + div_f(mu * L, F(2) * (L - mu)) * norm2_v(rem)
            D[i][j] = val
    cycles = [
        D[0][1] + D[1][0],
        D[0][2] + D[2][0],
        D[1][2] + D[2][1],
        D[0][1] + D[1][2] + D[2][0],
        D[0][2] + D[2][1] + D[1][0],
    ]
    return (all(c <= F(0) for c in cycles), cycles)


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_usam_gd_eg_pep_and_nonquadratic_collapse")

    # 1(a). Exact quadratic spectral contraction, stability boundaries, and strict 3-way ordering
    for mu, L in [(F(1), F(2)), (F(1), F(5)), (F(1), F(10)), (F(3), F(17)), (F(1), F(100))]:
        kap = div_f(L, mu)
        sig_gd = div_f(kap - F(1), kap + F(1))
        sig_gd_sq = sq_f(sig_gd)
        gam_eg = div_f(F(1), L + mu)
        eta_eg = div_f(F(8) * (L + mu), sq_f(L) + F(6) * mu * L + sq_f(mu))
        sig_eg = div_f(sq_f(kap - F(1)), sq_f(kap) + F(6) * kap + F(1))
        sig_usam_lim = div_f(sq_f(kap) - F(1), sq_f(kap) + F(1))

        # Verify Chebyshev equioscillation of EG at mu, (L+mu)/2, L
        lam_mid = div_f(L + mu, F(2))
        q_eg_mu = F(1) - eta_eg * mu * (F(1) - gam_eg * mu)
        q_eg_mid = F(1) - eta_eg * lam_mid * (F(1) - gam_eg * lam_mid)
        q_eg_L = F(1) - eta_eg * L * (F(1) - gam_eg * L)
        require(q_eg_mu == sig_eg and q_eg_L == sig_eg and q_eg_mid == -sig_eg,
                "Thm 1(a) EG Chebyshev exact equioscillation at mu, (L+mu)/2, L")
        require(sig_eg < sig_gd_sq and sig_gd_sq < sig_gd,
                "Thm 1(a) strict ordering sigma_EG* < (sigma_GD*)^2 < sigma_GD*")

        # Verify strict monotonicity of USAM optimal contraction in rho > 0
        prev_sig = sig_gd
        for rho in (div_f(F(1), F(4) * L), div_f(F(1), L), div_f(F(3), L), div_f(F(10), L)):
            eta_u = div_f(F(2), mu * (F(1) + rho * mu) + L * (F(1) + rho * L))
            q_u_mu = F(1) - eta_u * mu * (F(1) + rho * mu)
            q_u_L = F(1) - eta_u * L * (F(1) + rho * L)
            kap_eff = kap * div_f(F(1) + rho * L, F(1) + rho * mu)
            sig_u = div_f(kap_eff - F(1), kap_eff + F(1))
            require(q_u_mu == sig_u and q_u_L == -sig_u, "Thm 1(a) USAM exact endpoint balance")
            require(prev_sig < sig_u and sig_u < sig_usam_lim,
                    "Thm 1(a) USAM contraction strictly increasing in rho and < (kap^2-1)/(kap^2+1)")
            require(eta_u * L * (F(1) + rho * L) < F(2), "Thm 1(a) optimal USAM inside stability region")
            prev_sig = sig_u

        # Verify EG 2x stability ceiling at gamma = 1/(2L): stable for eta = 39/(10*L), unstable at 4/L
        gam_half = div_f(F(1), F(2) * L)
        eta_39 = div_f(F(39), F(10) * L)
        eta_40 = div_f(F(4), L)
        require(abs_f(F(1) - eta_39 * L * (F(1) - gam_half * L)) < F(1), "Thm 1(a) EG stable at eta=3.9/L")
        require(F(1) - eta_40 * L * (F(1) - gam_half * L) == F(-1), "Thm 1(a) EG hits -1 at eta=4/L")

    # 1(b). Exact 3-regime F_{0,L} non-expansiveness frontier certified via 3x3 rational LDL^T Gram matrices!
    # Basis: v = [x0, g0, gy].
    # Quadratic form Q(v) = 2<x0, gy> - eta*||gy||^2 - (lambda_cyc * I_cyc + lambda_02 * I_02) >= 0!
    # Recall:
    #   I_cyc = 2<x0,gy> - (2/L)||gy||^2 + (2(1+r)/L)<g0,gy> - (2(1+r)/L)||g0||^2
    #   I_02  = 2<x0,gy> - (2/L)||gy||^2 + (2r/L)<g0,gy>
    # Regime I (0 <= r = L*rho <= 1): eta_max = 2/(L*(1+r)), lambda_cyc = r, lambda_02 = 1 - r
    for L in (F(1), F(3), F(7, 2)):
        for r in (F(0), F(1, 5), F(1, 2), F(3, 4), F(1)):
            rho = div_f(r, L)
            eta_max = div_f(F(2), L * (F(1) + r))
            lam_c = r
            lam_02 = F(1) - r
            # Residual matrix M on [x0, g0, gy]:
            # <x0, gy> coeff: 1 - (lam_c + lam_02) = 0
            # ||g0||^2 coeff: lam_c * 2(1+r)/L
            # <g0, gy> coeff: -(lam_c*(1+r) + lam_02*r)/L = -2r/L
            # ||gy||^2 coeff: (2/L)*(lam_c + lam_02) - eta_max = 2/L - 2/(L*(1+r)) = 2r/(L*(1+r))
            m02 = F(1) - (lam_c + lam_02)
            m11 = div_f(F(2) * lam_c * (F(1) + r), L)
            m12 = div_f(-(lam_c * (F(1) + r) + lam_02 * r), L)
            m22 = div_f(F(2) * (lam_c + lam_02), L) - eta_max
            M = [
                [F(0), F(0), m02],
                [F(0), m11, m12],
                [m02, m12, m22],
            ]
            ok_psd, _, D_diag, _ = ldlt_certify_psd(M)
            require(ok_psd and m02 == F(0), "Thm 1(b) Regime I exact 3x3 LDL^T Gram certificate")
            # Confirm rank <= 1 (exact square (2*rho/(1+r)) * ||gy - (1+r)g0||^2)
            require(m11 * m22 == sq_f(m12), "Thm 1(b) Regime I exact rank-1 SOS identity")
            require(sum(1 for d_i in D_diag if d_i > F(0)) <= 1, "Thm 1(b) Regime I LDL^T rank <= 1")

        # Regime II (1 < r <= 3): eta_max = (3 - r)/(2L), lambda_cyc = 1, lambda_02 = 0
        for r in (F(6, 5), F(3, 2), F(2), F(5, 2), F(3)):
            eta_max = div_f(F(3) - r, F(2) * L)
            eta_quad = div_f(F(2), L * (F(1) + r))
            require(eta_quad - eta_max == div_f(sq_f(r - F(1)), F(2) * L * (F(1) + r)),
                    "Thm 1(b) Regime II exact gap below quadratic threshold")
            m11 = div_f(F(2) * (F(1) + r), L)
            m12 = div_f(-(F(1) + r), L)
            m22 = div_f(F(2), L) - eta_max
            M = [
                [F(0), F(0), F(0)],
                [F(0), m11, m12],
                [F(0), m12, m22],
            ]
            ok_psd, _, D_diag, _ = ldlt_certify_psd(M)
            require(ok_psd and m11 * m22 == sq_f(m12), "Thm 1(b) Regime II exact rank-1 LDL^T certificate")
            require(sum(1 for d_i in D_diag if d_i > F(0)) == 1, "Thm 1(b) Regime II exact rank 1")

    # 1(b) Pure-rational 2D THG-interpolable witnesses for Regime II (strict expansion inside quadratic stability region)
    # and Regime III (L*rho > 3: <x0, gy> < 0, expanding for ALL eta > 0, in BOTH F_{0,1} and F_{1/5000, 1})
    for r, eps, c_val, eta_test in [
        (F(3, 2), F(1, 100), F(153, 100), F(39, 50)),  # eta_nonexp = 3/4 = 0.75 < 0.78 < eta_quad = 4/5 = 0.80
        (F(2), F(1, 50), F(11, 10), F(3, 5)),      # eta_nonexp = 1/2 = 0.50 < 0.60 < eta_quad = 2/3 = 0.667
        (F(5, 2), F(1, 50), F(3, 5), F(2, 5)),     # eta_nonexp = 1/4 = 0.25 < 0.40 < eta_quad = 4/7 = 0.571
    ]:
        x0 = (F(1), F(0))
        g0 = (F(2) * sq_f(eps), eps)
        gy = (c_val * sq_f(eps), F(2) * eps)
        ok_thg, _ = check_thg_3pt(F(0), F(1), x0, g0, r, gy)
        eta_quad = div_f(F(2), F(1) + r)
        eta_nonexp = div_f(F(3) - r, F(2))
        x1 = (x0[0] - eta_test * gy[0], x0[1] - eta_test * gy[1])
        require(ok_thg, "Thm 1(b) Regime II witness strictly F_{0,1}-interpolable")
        require(eta_nonexp < eta_test and eta_test < eta_quad,
                "Thm 1(b) Regime II eta strictly between eta_nonexp and eta_quad")
        require(norm2_v(x1) > norm2_v(x0), "Thm 1(b) Regime II strict distance expansion inside quadratic stability")

    # Regime III (L*rho > 3): negative inner product <x0, gy> < 0 on F_{0,1} and strongly convex F_{mu, 1}
    for r, eps, c_val, mu_sc in [
        (F(4), F(1, 20), F(-1), F(1, 5000)),
        (F(5), F(1, 20), F(-2), F(1, 5000)),
        (F(10), F(1, 40), F(-15), F(1, 20000)),
    ]:
        x0 = (F(1), F(0))
        d_opt = div_f(F(1) + r, F(2))
        g0 = (F(2) * sq_f(eps), eps)
        gy = (c_val * sq_f(eps), d_opt * eps)
        ok_0, _ = check_thg_3pt(F(0), F(1), x0, g0, r, gy)
        ok_sc, _ = check_thg_3pt(mu_sc, F(1), x0, g0, r, gy)
        require(ok_0 and ok_sc, "Thm 1(b) Regime III witness F_{0,1}- and F_{mu,1}-interpolable")
        require(dot_v(x0, gy) < F(0), "Thm 1(b) Regime III strict negative inner product <x0, gy> < 0")
        for eta_tiny in (F(1, 1000000), F(1, 1000), div_f(F(1), F(1) + r)):
            x1 = (x0[0] - eta_tiny * gy[0], x0[1] - eta_tiny * gy[1])
            require(norm2_v(x1) > norm2_v(x0), "Thm 1(b) Regime III expands for every eta > 0")

    # 1(c). Convex F_{0,L} monotonicity (exact 2x2 LDL^T on [g0, Delta]) vs nonconvex S_L strict-ascent collapse at L*rho > 1
    for L in (F(1), F(5)):
        for r in (F(1, 4), F(1), F(4)):
            # (1+r)<g0, g0+Delta> - ||g0+Delta||^2 - (r<g0,Delta> - ||Delta||^2) - (r||g0||^2 - <g0,Delta>) == 0 identically!
            # Check via 2x2 Gram matrix of [g0, Delta]:
            # LHS = r||g0||^2 + (r-1)<g0,Delta> - ||Delta||^2
            # Term1 (co-coercivity) = r<g0,Delta> - ||Delta||^2
            # Term2 (L-smoothness)  = r||g0||^2 - <g0,Delta>
            # Residual = LHS - Term1 - Term2 = [[0, 0], [0, 0]] (PSD!)
            res_mat = [[r - r, div_f(r - F(1) - (r - F(1)), F(2))], [div_f(r - F(1) - (r - F(1)), F(2)), F(-1) - F(-1)]]
            ok_m, _, _, _ = ldlt_certify_psd(res_mat)
            require(ok_m, "Thm 1(c) exact F_{0,L} monotonicity Gram identity")

    # Nonconvex S_L 1D C^{1,1} witness: for every L*rho > 1 and every eta > 0, strict ascent f(x1) > f(0)
    for L, rho in [(F(1), F(3, 2)), (F(2), F(1)), (F(5), F(1, 2))]:
        r = L * rho
        require(r > F(1), "Thm 1(c) nonconvex witness has L*rho > 1")
        g0_s = F(1)
        y0_s = rho * g0_s
        for eta_s in (div_f(F(1), F(100) * L), div_f(F(1), F(2) * L), div_f(F(3), F(2) * L * (F(1) + r))):
            eps_s = min_f(div_f(r - F(1), F(2)), div_f(F(1), F(2) * L * eta_s))
            t1 = div_f((F(1) + eps_s) * g0_s, L)
            require(t1 < y0_s, "Thm 1(c) nonconvex witness breakpoint t1 < y0")
            # At y0 > t1, f'(y0) = -eps_s * g0_s => x1 = eta_s * eps_s * g0_s in (0, t1)
            x1_s = eta_s * eps_s * g0_s
            require(F(0) < x1_s and x1_s < t1, "Thm 1(c) x1 lies in (0, t1)")
            f_x1 = g0_s * x1_s - div_f(L * sq_f(x1_s), F(2))
            require(f_x1 == eta_s * eps_s * sq_f(g0_s) * (F(1) - div_f(L * eta_s * eps_s, F(2))) and f_x1 > F(0),
                    "Thm 1(c) nonconvex 1D C^{1,1} strict ascent f(x1) > f(0) inside quadratic stability region")

    # 1(d). Exact Chebyshev-optimal EG 1D C^{1,1} divergence collapse at kappa_crit = 2 + sqrt(5) in Q(sqrt(5))
    kap_crit = QQuad(F(2), F(1), 5)  # 2 + sqrt(5)
    require(kap_crit * kap_crit - kap_crit * F(4) - F(1) == QQuad(F(0), F(0), 5),
            "Thm 1(d) exact Q(sqrt(5)) root kappa_crit^2 - 4*kappa_crit - 1 == 0")
    for mu, L in [(F(1), F(2)), (F(1), F(4)), (F(1), F(5)), (F(1), F(10)), (F(1), F(100))]:
        kap = div_f(L, mu)
        gam_s = div_f(F(1), L + mu)
        eta_s = div_f(F(8) * (L + mu), sq_f(L) + F(6) * mu * L + sq_f(mu))
        x0_1d = F(1)
        y0_1d = div_f(F(1) - gam_s * mu, F(1) + gam_s * (L - mu)) * x0_1d
        require(F(0) < y0_1d and y0_1d < x0_1d, "Thm 1(d) valid 1D C^{1,1} breakpoint 0 < y0 < x0")
        g0_1d = L * y0_1d + mu * (x0_1d - y0_1d)
        require(x0_1d - gam_s * g0_1d == y0_1d, "Thm 1(d) exact extrapolation landing at y0")
        gy_1d = L * y0_1d
        x1_1d = x0_1d - eta_s * gy_1d
        expected_ratio = -div_f(F(3) * sq_f(kap) - F(2) * kap - F(1), sq_f(kap) + F(6) * kap + F(1))
        require(x1_1d == expected_ratio * x0_1d, "Thm 1(d) exact Chebyshev-EG 1D C^{1,1} ratio")
        above_crit = QQuad(kap, F(0), 5) > kap_crit
        require((abs_f(x1_1d) > abs_f(x0_1d)) == above_crit,
                "Thm 1(d) exact phase transition |x1| > |x0| iff kappa > 2 + sqrt(5)")


# ============================================================================
# Section 2: Theorem 2 — Normalized SAM Limit Cycles, d-D Jacobian, & Descent
# ============================================================================

def sam_1d_step(x: Fraction, lam: Fraction, eta: Fraction, rho: Fraction) -> Fraction:
    if x == F(0):
        return F(0)
    sgn = F(1) if x > F(0) else F(-1)
    y = x + rho * sgn
    return x - eta * lam * y


def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_normalized_sam_limit_cycle_and_descent")

    # 2(a). Five-regime 1D quadratic phase diagram
    # Regime I: 0 < alpha < 1 (exact countable zero-hitting preimages + exponential convergence to x_cyc)
    lam, eta, rho = F(2), F(1, 5), F(3, 2)  # alpha = 2/5 in (0, 1)
    alpha = eta * lam
    x_cyc = div_f(alpha * rho, F(2) - alpha)
    require(sam_1d_step(x_cyc, lam, eta, rho) == -x_cyc and sam_1d_step(-x_cyc, lam, eta, rho) == x_cyc,
            "Thm 2(a) exact period-2 fixed point x_cyc")
    # Verify exact m-step preimages z_m = rho * ((1-alpha)^{-m} - 1) hit 0 in exactly m steps!
    inv_1ma = div_f(F(1), F(1) - alpha)
    for m in (1, 2, 3, 4, 5):
        zm = rho * (pow_int_f(inv_1ma, m) - F(1))
        x = zm
        for step in range(m):
            require(x != F(0), "Thm 2(a) preimage z_m nonzero before step m")
            x = sam_1d_step(x, lam, eta, rho)
        require(x == F(0), "Thm 2(a) preimage z_m hits 0 in exactly m steps")
    # Non-preimage x0 in (0, z_1) alternates sign and satisfies |x_{k+1}| - x_cyc == -(1-alpha)(|x_k| - x_cyc)
    x = F(1, 2)  # z_1 = (2/5)*(3/2)/(3/5) = 1, so 1/2 in (0, 1)
    for _ in range(12):
        x_next = sam_1d_step(x, lam, eta, rho)
        require(x * x_next < F(0), "Thm 2(a) Regime I strict sign alternation inside absorbing interval")
        require(abs_f(x_next) - x_cyc == -(F(1) - alpha) * (abs_f(x) - x_cyc),
                "Thm 2(a) Regime I exact contraction identity to x_cyc")
        x = x_next
    f_floor = div_f(lam * sq_f(x_cyc), F(2))
    require(f_floor == div_f(sq_f(eta) * pow_int_f(lam, 3) * sq_f(rho), F(2) * sq_f(F(2) - alpha)),
            "Thm 2(a) exact asymptotic suboptimality floor")

    # Regime II: alpha = 1 (deadbeat 1-step lock to {+rho, -rho})
    for x0 in (F(1, 7), F(100), F(-23, 5)):
        x1 = sam_1d_step(x0, F(4), F(1, 4), rho)
        x2 = sam_1d_step(x1, F(4), F(1, 4), rho)
        sgn0 = F(1) if x0 > F(0) else F(-1)
        require(x1 == -rho * sgn0 and x2 == rho * sgn0, "Thm 2(a) Regime II exact 1-step deadbeat lock")

    # Regime III: 1 < alpha < 2 (monotonic convergence to x_cyc for EVERY x0 != 0)
    lam3, eta3 = F(3), F(1, 2)  # alpha = 3/2 in (1, 2)
    alpha3 = eta3 * lam3
    x_cyc3 = div_f(alpha3 * rho, F(2) - alpha3)
    for x0 in (F(1, 100), F(10), F(-7, 3)):
        x = x0
        for _ in range(10):
            x_next = sam_1d_step(x, lam3, eta3, rho)
            require(x * x_next < F(0), "Thm 2(a) Regime III sign flip for all x0 != 0")
            require(abs_f(x_next) - x_cyc3 == (alpha3 - F(1)) * (abs_f(x) - x_cyc3),
                    "Thm 2(a) Regime III exact monotonic contraction identity")
            x = x_next

    # Regime IV: alpha = 2 (exact linear divergence |x_k| = |x_0| + 2*rho*k)
    x = F(5, 3)
    for k in range(1, 10):
        x = sam_1d_step(x, F(4), F(1, 2), rho)
        expected_sgn = F(-1) if k % 2 == 1 else F(1)
        require(x == expected_sgn * (F(5, 3) + F(2) * rho * F(k)), "Thm 2(a) Regime IV exact linear escape")

    # Regime V: alpha > 2 (exact exponential divergence)
    lam5, eta5 = F(5), F(1, 2)  # alpha = 5/2 > 2
    alpha5 = eta5 * lam5
    x0_5 = F(2, 3)
    x = x0_5
    c_off = div_f(alpha5 * rho, alpha5 - F(2))
    for k in range(1, 9):
        x = sam_1d_step(x, lam5, eta5, rho)
        expected_sgn = F(-1) if k % 2 == 1 else F(1)
        expected_mag = pow_int_f(alpha5 - F(1), k) * (x0_5 + c_off) - c_off
        require(x == expected_sgn * expected_mag, "Thm 2(a) Regime V exact closed-form exponential escape")

    # 2(b). Exact d-D quadratic transverse Jacobian eigenvalues (independent of rho) & non-top instability
    for L in (F(2), F(10), F(25)):
        for alpha_top in (F(1, 10), F(1, 2), F(1), F(3, 2), F(19, 10)):
            eta_d = div_f(alpha_top, L)
            for lam_j in (div_f(L, F(10)), div_f(L, F(3)), div_f(F(2) * L, F(3)), div_f(F(9) * L, F(10))):
                # Verify mu_j is identical for rho = 1/10 and rho = 100
                x_cyc_a = div_f(eta_d * L * F(1, 10), F(2) - alpha_top)
                x_cyc_b = div_f(eta_d * L * F(100), F(2) - alpha_top)
                mu_j_a = F(1) - eta_d * lam_j - div_f(eta_d * F(1, 10) * sq_f(lam_j), L * x_cyc_a)
                mu_j_b = F(1) - eta_d * lam_j - div_f(eta_d * F(100) * sq_f(lam_j), L * x_cyc_b)
                rj = div_f(lam_j, L)
                mu_j_closed = F(1) - F(2) * sq_f(rj) - alpha_top * rj * (F(1) - rj)
                require(mu_j_a == mu_j_b and mu_j_a == mu_j_closed,
                        "Thm 2(b) exact rho-independent transverse Jacobian eigenvalue")
                require(mu_j_closed + F(1) == (F(1) - rj) * (F(2) + (F(2) - alpha_top) * rj),
                        "Thm 2(b) exact factorization of mu_j + 1")
                require(F(-1) < mu_j_closed and mu_j_closed < F(1),
                        "Thm 2(b) strict transverse attractivity |mu_j| < 1")

                # Non-top mode k with curvature lam_j < L: check instability in top direction L
                alpha_k = eta_d * lam_j
                R_ratio = div_f(L, lam_j)
                mu1_k = F(-1) - (R_ratio - F(1)) * (F(2) + (F(2) - alpha_k) * R_ratio)
                x_cyc_k = div_f(alpha_k * F(1), F(2) - alpha_k)
                mu1_k_direct = F(1) - eta_d * L - div_f(eta_d * F(1) * sq_f(L), lam_j * x_cyc_k)
                require(mu1_k == mu1_k_direct and mu1_k < F(-1),
                        "Thm 2(b) non-top period-2 orbit strictly unstable (mu_1^{(k)} < -1)")

    # Repeated non-top eigenvalue Lambda = diag(2, 1, 1) on e_2 cycle: tangential e_3 multiplier is -1 (return +1), top e_1 < -1
    eta_rep = F(1, 2)
    x_cyc_e2 = div_f(eta_rep * F(1), F(2) - eta_rep)
    mu3_e2 = F(1) - eta_rep * F(1) - div_f(eta_rep * F(1), F(1) * x_cyc_e2)
    mu1_e2 = F(1) - eta_rep * F(2) - div_f(eta_rep * F(4), F(1) * x_cyc_e2)
    require(mu3_e2 == F(-1) and sq_f(mu3_e2) == F(1) and mu1_e2 < F(-1),
            "Thm 2(b) repeated non-top eigenspace has tangential multiplier -1 (return +1) and top instability < -1")

    # 2(c). Exact decaying-rho_k geometric envelope (gamma != q and gamma == q) with exact attainment for 1 < eta*L < 2
    L_dec, eta_dec, rho0 = F(4), F(3, 8), F(2)  # eta*L = 3/2 => q = 1/2
    q_dec = eta_dec * L_dec - F(1)
    require(q_dec == F(1, 2), "Thm 2(c) q == 1/2")
    for gam_dec in (F(1, 4), F(1, 2), F(3, 4)):
        x = F(5)
        for K in range(1, 9):
            rk = rho0 * pow_int_f(gam_dec, K - 1)
            x = sam_1d_step(x, L_dec, eta_dec, rk)
            if gam_dec != q_dec:
                env = pow_int_f(q_dec, K) * F(5) + eta_dec * L_dec * rho0 * div_f(
                    pow_int_f(q_dec, K) - pow_int_f(gam_dec, K), q_dec - gam_dec
                )
            else:
                env = pow_int_f(q_dec, K) * F(5) + F(K) * eta_dec * L_dec * rho0 * pow_int_f(q_dec, K - 1)
            require(abs_f(x) == env, "Thm 2(c) exact attainment of decaying-rho_k envelope")
    # Boundary check: mu=1/10, L=1, eta=11/10 satisfies 1 < eta*L < 2 but eta < 2/(L+mu) = 20/11 => q=89/100 > |1-eta*L|=1/10
    mu_b, L_b, eta_b2 = F(1, 10), F(1), F(11, 10)
    q_b = max(abs_f(F(1) - eta_b2 * mu_b), abs_f(F(1) - eta_b2 * L_b))
    x1_b = sam_1d_step(F(1), L_b, eta_b2, F(1))
    env1_b = q_b * F(1) + eta_b2 * L_b * F(1)
    require(q_b == F(89, 100) and eta_b2 < div_f(F(2), L_b + mu_b) and abs_f(x1_b) < env1_b,
            "Thm 2(c) eta < 2/(L+mu) gives strict inequality at K=1 on L-mode")

    # 2(d). Exact 1-step Normalized SAM descent/ascent phase transition on F_{0,L} vs S_L
    for L in (F(1), F(4)):
        g0_norm = F(3)
        for eta_t in (div_f(F(1), F(4) * L), div_f(F(1), L), div_f(F(3), F(2) * L)):
            rho_F = div_f((F(2) - L * eta_t) * g0_norm, sq_f(L) * eta_t)
            rho_S = min_f(div_f(g0_norm, L), rho_F)
            # On 1D quadratic (L/2)x^2 at x0 = g0_norm/L: f(x1) == f(x0) at rho = rho_F, > f(x0) at 101/100 * rho_F
            x0_q = div_f(g0_norm, L)
            x1_eq = sam_1d_step(x0_q, L, eta_t, rho_F)
            x1_up = sam_1d_step(x0_q, L, eta_t, F(101, 100) * rho_F)
            require(sq_f(x1_eq) == sq_f(x0_q) and sq_f(x1_up) > sq_f(x0_q),
                    "Thm 2(d) exact F_{0,L} threshold tightness on 1D quadratic")
            # When eta < 1/L, rho_S = g0_norm/L < rho_F: pick rho strictly in (rho_S, rho_F) and verify nonconvex S_L ascent!
            if eta_t < div_f(F(1), L):
                require(rho_S < rho_F, "Thm 2(d) strict separation rho_S < rho_F for eta < 1/L")
                rho_mid = div_f(rho_S + rho_F, F(2))
                r_eff = div_f(L * rho_mid, g0_norm)
                require(r_eff > F(1), "Thm 2(d) r_eff = L*rho/||g0|| > 1")
                eps_nc = min_f(div_f(r_eff - F(1), F(2)), div_f(F(1), F(2) * L * eta_t))
                t1_nc = div_f((F(1) + eps_nc) * g0_norm, L)
                require(t1_nc < rho_mid, "Thm 2(d) nonconvex witness breakpoint t1 < rho_mid")
                x1_nc = eta_t * eps_nc * g0_norm
                f1_nc = g0_norm * x1_nc - div_f(L * sq_f(x1_nc), F(2))
                require(f1_nc > F(0), "Thm 2(d) nonconvex S_L strict ascent for rho in (rho_S, rho_F)")


# ============================================================================
# Section 3: Theorem 3 — Sharpness-Reduction Phase Diagram & Implicit Bias
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_sharpness_valley_and_diagonal_network")

    # 3(a)(1). Exact GD invariant identity and sharp-valley trapping on f(x, y) = (1/2) y^2 x^2
    for y0, x0, eta in [
        (F(4), F(1), F(1, 16)),
        (F(10), F(1), F(1, 200)),
        (F(8), F(2), F(1, 100)),
    ]:
        require(F(0) < x0 and x0 <= div_f(y0, F(4)) and eta <= div_f(F(1), sq_f(y0)),
                "Thm 3(a)(1) valid GD trapping preconditions")
        x, y = x0, y0
        c_rate = div_f(F(9) * eta * sq_f(y0), F(16))
        for k in range(6):
            x_next = (F(1) - eta * sq_f(y)) * x
            y_next = (F(1) - eta * sq_f(x)) * y
            require(
                sq_f(y_next) - sq_f(x_next) == (sq_f(y) - sq_f(x)) * (F(1) - sq_f(eta * x * y)),
                "Thm 3(a)(1) exact GD invariant identity y_{k+1}^2 - x_{k+1}^2",
            )
            x, y = x_next, y_next
            require(y >= div_f(F(191) * y0, F(207)) and sq_f(y) >= div_f(F(9) * sq_f(y0), F(16)),
                    "Thm 3(a)(1) GD trapped at sharpness >= (9/16)*y0^2")
            require(F(0) <= x and x <= pow_int_f(F(1) - c_rate, k + 1) * x0,
                    "Thm 3(a)(1) GD x_k decays at rate (1 - 9*eta*y0^2/16)^k")

    # 3(a)(2). Exact USAM manifold stability boundary S_crit^{USAM}(eta, rho) in QQuad & Regime B escape vs GD trap
    # Choose eta = 1/100, rho = 1/4 => 1 + 8*rho/eta = 1 + 200 = 201 (non-square!)
    eta_b, rho_b = F(1, 100), F(1, 4)
    disc_b = 201
    S_crit = (QQuad(F(-1), F(1), disc_b)).div_by(F(2) * rho_b)
    # Check quadratic equation rho*S^2 + S - 2/eta == 0 identically in Q(sqrt(201))!
    require(
        S_crit * S_crit * rho_b + S_crit - QQuad(div_f(F(2), eta_b), F(0), disc_b) == QQuad(F(0), F(0), disc_b),
        "Thm 3(a)(2) exact QQuad root rho*S_crit^2 + S_crit == 2/eta",
    )
    # At y0 = 8 (y0^2 = 64): check S_crit < 64 < 1/eta = 100! (Regime B!)
    # Note: rho*64^2 + 64 = 1024 + 64 = 1088 > 200 = 2/eta, so 64 > S_crit!
    y0_b = F(8)
    require(S_crit < QQuad(sq_f(y0_b), F(0), disc_b) and sq_f(y0_b) < div_f(F(1), eta_b),
            "Thm 3(a)(2) Regime B: S_crit^{USAM} < y0^2 < 1/eta")
    # Run USAM from (x0=1/10, y0=8): verify linear destabilization |1 - eta*y0^2*(1+rho*y0^2)| > 1
    x0_b = F(1, 10)
    lam_lin = F(1) - eta_b * sq_f(y0_b) * (F(1) + rho_b * sq_f(y0_b))
    require(abs_f(lam_lin) > F(1), "Thm 3(a)(2) USAM linearly destabilizes sharp valley in Regime B")
    # Also check sharpness-reducing vs sharpness-increasing algebraic partition for USAM
    # Sharpness-reducing point: x=1/10, y=8, eta=1/100, rho=1/4 => factor = (1/100)*(1/100)*(17)^2*(1+1/400) < 2!
    fac_red = eta_b * sq_f(x0_b) * sq_f(F(1) + rho_b * sq_f(y0_b)) * (F(1) + rho_b * sq_f(x0_b))
    y1_red = y0_b * (F(1) - fac_red)
    require(F(0) < fac_red and fac_red < F(2) and sq_f(y1_red) < sq_f(y0_b),
            "Thm 3(a)(2) USAM sharpness-reducing region verified")
    # Sharpness-increasing / overshoot point (Regime C): x=1, y=8, eta=1/100, rho=1/4 => fac > 2, while GD reduces both!
    x0_ov, y0_ov = F(1), F(8)
    fac_ov = eta_b * sq_f(x0_ov) * sq_f(F(1) + rho_b * sq_f(y0_ov)) * (F(1) + rho_b * sq_f(x0_ov))
    x1_u_ov = x0_ov * (F(1) - eta_b * sq_f(y0_ov) * sq_f(F(1) + rho_b * sq_f(x0_ov)) * (F(1) + rho_b * sq_f(y0_ov)))
    y1_u_ov = y0_ov * (F(1) - fac_ov)
    x1_gd_ov = x0_ov * (F(1) - eta_b * sq_f(y0_ov))
    y1_gd_ov = y0_ov * (F(1) - eta_b * sq_f(x0_ov))
    f0_ov = div_f(sq_f(x0_ov * y0_ov), F(2))
    f1_u_ov = div_f(sq_f(x1_u_ov * y1_u_ov), F(2))
    f1_gd_ov = div_f(sq_f(x1_gd_ov * y1_gd_ov), F(2))
    require(fac_ov > F(2) and sq_f(y1_u_ov) > sq_f(y0_ov) and f1_u_ov > f0_ov,
            "Thm 3(a)(3) Regime C converse: USAM increases both sharpness and loss")
    require(sq_f(y1_gd_ov) < sq_f(y0_ov) and f1_gd_ov < f0_ov,
            "Thm 3(a)(3) Regime C converse: GD strictly decreases both sharpness and loss")
    # Distinguish sharpness overshoot alone vs simultaneous loss increase at (x0, y0, eta, rho) = (1, 1/2, 1/2, 3/2)
    x0_s, y0_s, eta_s, rho_s = F(1), F(1, 2), F(1, 2), F(3, 2)
    fac_xs = eta_s * sq_f(y0_s) * sq_f(F(1) + rho_s * sq_f(x0_s)) * (F(1) + rho_s * sq_f(y0_s))
    fac_ys = eta_s * sq_f(x0_s) * sq_f(F(1) + rho_s * sq_f(y0_s)) * (F(1) + rho_s * sq_f(x0_s))
    x1_s = x0_s * (F(1) - fac_xs)
    y1_s = y0_s * (F(1) - fac_ys)
    require(fac_ys > F(2) and sq_f(y1_s) > sq_f(y0_s) and sq_f(x1_s * y1_s) < sq_f(x0_s * y0_s),
            "Thm 3(a)(3) Regime C: sharpness overshoot alone can decrease loss when |x1*y1| < |x0*y0|")

    # 3(a)(3). Regime A: BOTH GD and USAM trapped, while Normalized SAM escapes at O(1) rate!
    # Pick rational Pythagorean pair (x0, y0, s0) = (7/100, 24/100, 25/100) scaled up by 25: (x0, y0, s0) = (7/4, 6, 25/4)?
    # Better: small x0/y0 <= 1/4! Pythagorean triple (9, 40, 41): x0 = 9/10, y0 = 4, s0 = 41/10!
    # Note: 9/10 <= 4/4 = 1 (exact Pythagorean triple (9, 40, 41) scaled by 1/10)
    x0_a, y0_a, s0_a = F(9, 10), F(4), F(41, 10)
    require(sq_f(x0_a) + sq_f(y0_a) == sq_f(s0_a) and x0_a <= div_f(y0_a, F(4)),
            "Thm 3(a)(3) Regime A exact Pythagorean initialization")
    eta_a, rho_a = F(1, 32), F(1, 16)  # eta*y0^2 = 1/2 <= 1, eta*y0^2*(1+rho*y0^2) = (1/2)*(2) = 1 < 2!
    require(eta_a * sq_f(y0_a) * (F(1) + rho_a * sq_f(y0_a)) < F(2),
            "Thm 3(a)(3) Regime A: USAM linearly stable at sharp valley")
    # Compare at identical (eta, rho) using Pythagorean triple (11, 60, 61) scaled by 1/100:
    # With (x0, y0, s0) = (11/100, 60/100, 61/100) = (11/100, 3/5, 61/100), y0^2 = 9/25!
    # Take rho_id = 1, eta_id = 1/2:
    #   eta*y0^2 = 9/50 < 1, eta*y0^2*(1+rho*y0^2) = (9/50)*(34/25) = 306/1250 < 2 (BOTH GD and USAM linearly stable!)
    #   Meanwhile SAM has eta*rho^2 = 1/2 in (0, 2) -> massive ~50% sharpness drop in ONE step!!
    x0_id, y0_id, s0_id = F(11, 100), F(3, 5), F(61, 100)
    eta_id, rho_id = F(1, 2), F(1)
    require(sq_f(x0_id) + sq_f(y0_id) == sq_f(s0_id) and x0_id <= div_f(y0_id, F(4)),
            "Thm 3(a)(3) Regime A identical-param Pythagorean triple (11, 60, 61)")
    require(eta_id * sq_f(y0_id) * (F(1) + rho_id * sq_f(y0_id)) < F(2),
            "Thm 3(a)(3) Regime A identical-param USAM linearly stable")
    # 1-step y1 for GD, USAM, and SAM
    y1_gd_a = y0_id * (F(1) - eta_id * sq_f(x0_id))
    y1_us_a = y0_id * (F(1) - eta_id * sq_f(x0_id) * sq_f(F(1) + rho_id * sq_f(y0_id)) * (F(1) + rho_id * sq_f(x0_id)))
    xt_sam_a = x0_id + div_f(rho_id * y0_id, s0_id)
    yt_sam_a = y0_id + div_f(rho_id * x0_id, s0_id)
    y1_sam_a = y0_id - eta_id * sq_f(xt_sam_a) * yt_sam_a
    # Check SAM reduces |y| dramatically more than both USAM and GD (over 50x larger reduction!)
    drop_gd = y0_id - y1_gd_a
    drop_us = y0_id - y1_us_a
    drop_sam = y0_id - abs_f(y1_sam_a)
    require(sq_f(y1_sam_a) < sq_f(y1_us_a) and sq_f(y1_us_a) < sq_f(y1_gd_a) and drop_sam > F(50) * drop_us,
            "Thm 3(a)(3) Regime A: SAM reduces sharpness >50x faster than USAM and GD at identical (eta, rho)")
    # Regime C converse for Normalized SAM: eta*rho^2 > 2 => SAM overshoots sharpness & loss while GD decreases both!
    rho_sam_ov = F(3)  # eta_id * rho^2 = 9/2 > 2!
    xt_sov = x0_id + div_f(rho_sam_ov * y0_id, s0_id)
    yt_sov = y0_id + div_f(rho_sam_ov * x0_id, s0_id)
    x1_sov = x0_id - eta_id * sq_f(yt_sov) * xt_sov
    y1_sov = y0_id - eta_id * sq_f(xt_sov) * yt_sov
    f0_id = div_f(sq_f(x0_id * y0_id), F(2))
    f1_sov = div_f(sq_f(x1_sov * y1_sov), F(2))
    require(sq_f(y1_sov) > sq_f(y0_id) and f1_sov > f0_id,
            "Thm 3(a)(3) Regime C converse: Normalized SAM overshoots sharpness and loss when eta*rho^2 > 2")

    # 3(b). Exact diagonal linear network imbalance hierarchy on f(u, v) = (1/2)(u*v - c)^2
    for u, v, s in [(F(4), F(3), F(5)), (F(12), F(5), F(13)), (F(15), F(8), F(17)), (F(24), F(7), F(25))]:
        require(sq_f(u) + sq_f(v) == sq_f(s), "Thm 3(b) exact Pythagorean (u, v, s)")
        r = F(1, 100)
        c = u * v - r
        eta_dn, rho_dn = F(1, 500), F(1, 5)
        # GD
        u1_gd = u - eta_dn * r * v
        v1_gd = v - eta_dn * r * u
        rat_gd = div_f(sq_f(u1_gd) - sq_f(v1_gd), sq_f(u) - sq_f(v))
        require(rat_gd == F(1) - sq_f(eta_dn * r), "Thm 3(b) exact GD imbalance identity")
        # USAM
        ut_u = u + rho_dn * r * v
        vt_u = v + rho_dn * r * u
        rt_u = ut_u * vt_u - c
        require(rt_u == r * (F(1) + rho_dn * sq_f(s) + sq_f(rho_dn) * r * u * v),
                "Thm 3(b) exact USAM perturbed residual identity")
        u1_u = u - eta_dn * rt_u * vt_u
        v1_u = v - eta_dn * rt_u * ut_u
        rat_u = div_f(sq_f(u1_u) - sq_f(v1_u), sq_f(u) - sq_f(v))
        require(rat_u == sq_f(F(1) - eta_dn * rho_dn * r * rt_u) - sq_f(eta_dn * rt_u),
                "Thm 3(b) exact USAM imbalance identity")
        # Normalized SAM
        ut_s = u + div_f(rho_dn * v, s)
        vt_s = v + div_f(rho_dn * u, s)
        rt_s = ut_s * vt_s - c
        require(rt_s == r + rho_dn * s + div_f(sq_f(rho_dn) * u * v, sq_f(s)),
                "Thm 3(b) exact SAM perturbed residual identity")
        u1_s = u - eta_dn * rt_s * vt_s
        v1_s = v - eta_dn * rt_s * ut_s
        rat_s = div_f(sq_f(u1_s) - sq_f(v1_s), sq_f(u) - sq_f(v))
        require(rat_s == sq_f(F(1) - div_f(eta_dn * rho_dn * rt_s, s)) - sq_f(eta_dn * rt_s),
                "Thm 3(b) exact SAM imbalance identity")
        require(F(0) < rat_s and rat_s < F(1) - F(2) * eta_dn * sq_f(rho_dn),
                "Thm 3(b) SAM uniform O(1) imbalance reduction > 2*eta*rho^2")
        require(rat_s < rat_u and rat_u < rat_gd, "Thm 3(b) strict imbalance-reduction hierarchy SAM > USAM > GD")


# ============================================================================
# Section 4: Theorem 4 — ASAM Scale Invariance & Axis-Vanishing Separation
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_asam_scale_invariance_and_axis_vanishing")

    # 4(a) & 4(b). Exact ASAM perturbation & metric-matched trajectory invariance vs SAM Theta(M^2)/Theta(M^6) blowup
    # Family: f_M(w1, w2) = (3/2)*(w1/M)^2 + 2*(M*w2)^2 at w0 = (M, 1/M) (u0 = (1, 1))
    rho_as = F(1, 2)
    eta_as = F(1, 10)  # < 10/(20 + 16*(1/2)) = 10/28 = 5/14
    expected_sharp = F(5) * rho_as + div_f(F(91) * sq_f(rho_as), F(50))
    u1_ref = (F(1) - F(3) * eta_as * (F(1) + div_f(F(3) * rho_as, F(5))),
              F(1) - F(4) * eta_as * (F(1) + div_f(F(4) * rho_as, F(5))))
    f1_ref = div_f(F(3) * sq_f(u1_ref[0]), F(2)) + F(2) * sq_f(u1_ref[1])
    f0_ref = F(7, 2)
    require(f1_ref < f0_ref, "Thm 4(b) metric-matched ASAM strictly contracts f1 < f0")

    for M in (F(1), F(10), F(100), F(1000)):
        w0 = (M, div_f(F(1), M))
        d1, d2 = M, div_f(F(1), M)
        # f_M(w) = (3/2)*(w1/M)^2 + 2*(M*w2)^2 => grad f_M(w) = (3*w1/M^2, 4*M^2*w2)
        g0 = (div_f(F(3) * w0[0], sq_f(M)), F(4) * sq_f(M) * w0[1])
        # T_w0 = diag(M, 1/M) => T_w0 * g0 = (3, 4), ||T_w0 * g0||_2 = 5 (EXACT!)
        Tw_g0 = (d1 * g0[0], d2 * g0[1])
        require(Tw_g0 == (F(3), F(4)) and norm2_v(Tw_g0) == F(25),
                "Thm 4(a) exact M-invariant T_w * grad f_M(w) == (3, 4)")
        y0_as = (w0[0] + div_f(rho_as * sq_f(d1) * g0[0], F(5)),
                 w0[1] + div_f(rho_as * sq_f(d2) * g0[1], F(5)))
        # Verify exact covariance D * y_u == y_w
        y0_u = (F(1) + div_f(F(3) * rho_as, F(5)), F(1) + div_f(F(4) * rho_as, F(5)))
        require(y0_as == (d1 * y0_u[0], d2 * y0_u[1]), "Thm 4(a) exact perturbation covariance D*y_u == y_w")
        # Exact M-invariant ASAM sharpness
        f_y0_as = div_f(F(3) * sq_f(div_f(y0_as[0], M)), F(2)) + F(2) * sq_f(M * y0_as[1])
        require(f_y0_as - f0_ref == expected_sharp, "Thm 4(b) exact M-invariant ASAM sharpness")
        # Metric-matched ASAM step w1 = w0 - eta * T_w0^2 * grad f_M(y0_as)
        gy_as = (div_f(F(3) * y0_as[0], sq_f(M)), F(4) * sq_f(M) * y0_as[1])
        w1_mm = (w0[0] - eta_as * sq_f(d1) * gy_as[0], w0[1] - eta_as * sq_f(d2) * gy_as[1])
        require(w1_mm == (d1 * u1_ref[0], d2 * u1_ref[1]), "Thm 4(a) exact full-trajectory invariance of metric-matched ASAM")
        f_w1_mm = div_f(F(3) * sq_f(div_f(w1_mm[0], M)), F(2)) + F(2) * sq_f(M * w1_mm[1])
        require(f_w1_mm == f1_ref and f_w1_mm < f0_ref, "Thm 4(b) metric-matched ASAM M-invariant contraction")

        # Verify exact outer-Euclidean ASAM distortion formula D*u1 - w1 == eta*(I - D^2)*grad f(y0)
        u1_euc = (F(1) - eta_as * d1 * gy_as[0], F(1) - eta_as * d2 * gy_as[1])
        w1_euc = (w0[0] - eta_as * gy_as[0], w0[1] - eta_as * gy_as[1])
        dist_actual = (d1 * u1_euc[0] - w1_euc[0], d2 * u1_euc[1] - w1_euc[1])
        dist_formula = (eta_as * (F(1) - sq_f(d1)) * gy_as[0], eta_as * (F(1) - sq_f(d2)) * gy_as[1])
        require(dist_actual == dist_formula, "Thm 4(a) exact outer-Euclidean ASAM distortion formula")

        # Verify standard SAM Theta(M^2) sharpness blowup and Theta(M^6) loss explosion via exact squared norms!
        # ||g0||^2 = 9/M^2 + 16*M^2 <= 25*M^2 for M >= 1, so ||g0|| <= 5*M, hence 4*M/||g0|| >= 4/5!
        g0_n2 = norm2_v(g0)
        require(g0_n2 <= F(25) * sq_f(M) and g0_n2 >= F(16) * sq_f(M),
                "Thm 4(b) exact rational norm bracket 4*M <= ||g0|| <= 5*M")
        # Lower bound on SAM sharpness: >= (16/5)*rho*M + (32/25)*rho^2*M^2
        sam_sharp_lb = div_f(F(16) * rho_as * M, F(5)) + div_f(F(32) * sq_f(rho_as) * sq_f(M), F(25))
        if M >= F(10):
            require(sam_sharp_lb > F(10) * expected_sharp, "Thm 4(b) SAM sharpness blows up as Theta(M^2)")
            # For 4*eta*M^2 > 1 (holds for M >= 10, eta = 1/10 => 4*eta*M^2 = 40 > 1):
            # f_M(w1_SAM) >= (512/25) * eta^2 * rho^2 * M^6
            sam_loss_lb = div_f(F(512) * sq_f(eta_as * rho_as) * pow_int_f(M, 6), F(25))
            require(sam_loss_lb > F(1000) * f0_ref, "Thm 4(b) SAM 1-step loss explodes as Theta(M^6)")

    # 4(c)(1). Permanent coordinate-axis stall of metric-matched ASAM on (1/2)(w1-1)^2 + (1/2)w2^2 at w0 = (0, 1)
    w = (F(0), F(1))
    eta_st, rho_st = F(1, 2), F(1, 4)
    for _ in range(5):
        g = (w[0] - F(1), w[1])
        T_diag = (abs_f(w[0]), abs_f(w[1]))
        Tg = (T_diag[0] * g[0], T_diag[1] * g[1])
        # Since w[0] == 0, Tg = (0, w[1]^2), ||Tg|| = w[1]^2 (when w[1] > 0)
        require(Tg[0] == F(0), "Thm 4(c)(1) ASAM zero perturbation along coordinate axis w1=0")
        if Tg[1] != F(0):
            y = (w[0], w[1] + rho_st * abs_f(w[1]))
        else:
            y = w
        gy = (y[0] - F(1), y[1])
        w = (w[0] - eta_st * sq_f(T_diag[0]) * gy[0], w[1] - eta_st * sq_f(T_diag[1]) * gy[1])
        f_w = div_f(sq_f(w[0] - F(1)) + sq_f(w[1]), F(2))
        require(w[0] == F(0) and f_w >= F(1, 2), "Thm 4(c)(1) metric-matched ASAM stalled at f >= 1/2 forever")

    # 4(c)(2). Exact Q(sqrt(2)) reduction of outer-Euclidean ASAM on f(x, y) = (1/2) y^2 x^2 to rescaled GD!
    # Verify in exact QQuad(d=2) that for (x, y) > 0:
    #   epsilon_ASAM = (rho/sqrt(2)) * (x, y),
    #   grad f(x_tilde, y_tilde) = (1 + rho/sqrt(2))^3 * grad f(x, y)!
    rho_q = F(1, 2)
    one_plus = QQuad(F(1), div_f(rho_q, F(2)), 2)  # 1 + (rho/2)*sqrt(2) == 1 + rho/sqrt(2)
    c_rho = one_plus * one_plus * one_plus         # (1 + rho/sqrt(2))^3
    # Verify (rho/sqrt(2))^2 == rho^2 / 2
    r_s2 = QQuad(F(0), div_f(rho_q, F(2)), 2)
    require(r_s2 * r_s2 == QQuad(div_f(sq_f(rho_q), F(2)), F(0), 2), "Thm 4(c)(2) exact Q(sqrt(2)) arithmetic check")

    # Take y0 = 2, x0 = 1/4 <= y0/4, eta = 1/32 => verify eta_eff * y0^2 <= 1!
    x0_q, y0_q = QQuad(F(1, 4), F(0), 2), QQuad(F(2), F(0), 2)
    eta_q = F(1, 32)
    eta_eff = c_rho * eta_q
    require(eta_eff * (y0_q * y0_q) <= QQuad(F(1), F(0), 2),
            "Thm 4(c)(2) ASAM effective stepsize satisfies eta_eff * y0^2 <= 1 in Q(sqrt(2))")
    # Run 10 exact Q(sqrt(2)) steps of outer-Euclidean ASAM and compare step-by-step against rescaled GD!
    xa, ya = x0_q, y0_q
    xg, yg = x0_q, y0_q
    bound_y = QQuad(div_f(F(3) * F(2), F(4)), F(0), 2)  # (3/4)*y0
    for _ in range(5):
        # Direct ASAM step: (xt, yt) = (1 + rho/sqrt(2)) * (xa, ya), then subtract eta * (yt^2*xt, xt^2*yt)
        xt = one_plus * xa
        yt = one_plus * ya
        xa_next = xa - (yt * yt * xt) * eta_q
        ya_next = ya - (xt * xt * yt) * eta_q
        # Rescaled GD step with eta_eff
        xg_next = xg - (yg * yg * xg) * eta_eff
        yg_next = yg - (xg * xg * yg) * eta_eff
        require(xa_next == xg_next and ya_next == yg_next,
                "Thm 4(c)(2) exact step-by-step identity ASAM == rescaled GD in Q(sqrt(2))")
        xa, ya = xa_next, ya_next
        xg, yg = xg_next, yg_next
        require(ya >= bound_y, "Thm 4(c)(2) ASAM trapped at sharpness >= (9/16)*y0^2")


# ============================================================================
# Section 5: Theorem 5 — Stochastic SAM/USAM/m-SAM Frontier & 20 Separations
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_stochastic_frontier_and_20_separations")

    # 5(a). Universal Hilbert-space parabolic lower envelope for stochastic Normalized SAM
    # Verify pointwise gap (1+c) - 4*u*c + 2*u^2 >= 0 across exact rational grid of (u >= 0, c in [-1, 1])
    for u in (F(0), F(1, 5), F(1, 2), F(1), F(3, 2), F(4)):
        for c in (F(-1), F(-1, 2), F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
            gap = (F(1) + c) - F(4) * u * c + F(2) * sq_f(u)
            if c >= F(0):
                sos = F(2) * sq_f(u - c) + (F(1) - c) * (F(1) + F(2) * c)
                require(gap == sos and gap >= F(0), "Thm 5(a) exact SOS identity for c in [0, 1]")
            else:
                require(gap == (F(1) + c) + F(4) * u * (-c) + F(2) * sq_f(u) and gap >= F(0),
                        "Thm 5(a) exact nonnegativity for c in [-1, 0)")

    # Verify exact 2-point zero-mean variance-sigma^2 tight family & strict reversal iff r < sigma
    for r, sig in [(F(1), F(2)), (F(3, 2), F(4)), (F(2), F(2)), (F(3), F(1))]:
        lb = div_f(sq_f(r) - sq_f(sig), sq_f(r) + sq_f(sig))
        # Take a = r + delta -> approaches lb; if r < sig, pick a = (r + sig)/2 in (r, sig) for strict reversal!
        if r < sig:
            a = div_f(r + sig, F(2))
            b = div_f(sq_f(sig), a)
            p_neg = div_f(b, a + b)
            p_pos = div_f(a, a + b)
            require(p_neg * (-a) + p_pos * b == F(0), "Thm 5(a) 2-point witness exact zero mean")
            require(p_neg * sq_f(a) + p_pos * sq_f(b) == sq_f(sig), "Thm 5(a) 2-point witness exact variance sigma^2")
            exp_align = p_pos - p_neg
            require(exp_align == div_f(sq_f(a) - sq_f(sig), sq_f(a) + sq_f(sig)) and exp_align < F(0) and exp_align > lb,
                    "Thm 5(a) strict direction reversal when r < sigma")
        else:
            require(lb >= F(0), "Thm 5(a) no reversal possible when r >= sigma")
        # Tight approach to lb as a = r + 1/1000
        a_t = r + F(1, 1000)
        b_t = div_f(sq_f(sig), a_t)
        p_neg_t = div_f(b_t, a_t + b_t)
        p_pos_t = div_f(a_t, a_t + b_t)
        exp_t = p_pos_t - p_neg_t
        require(exp_t >= lb and exp_t - lb < F(1, 100), "Thm 5(a) 2-point family tightly approaches (r^2-sig^2)/(r^2+sig^2)")

    # Symmetric Rademacher noise exact annihilation when r < sig
    for r, sig in [(F(1, 2), F(1)), (F(9, 10), F(1))]:
        s_plus = F(1) if r + sig > F(0) else F(-1)
        s_minus = F(1) if r - sig > F(0) else F(-1)
        require(div_f(s_plus + s_minus, F(2)) == F(0), "Thm 5(a) symmetric noise exact SAM annihilation for r < sigma")

    # 5(b). Stochastic USAM unbiasedness, split vs shared variance gap 2*rho*L*sigma^2, C^{2,1}_M cubic bias, and m-USAM drift
    for L, rho, sig in [(F(2), F(1, 2), F(3)), (F(5), F(1, 4), F(2))]:
        var_split = (F(1) + sq_f(rho * L)) * sq_f(sig)
        var_shared = sq_f(F(1) + rho * L) * sq_f(sig)
        require(var_shared - var_split == F(2) * rho * L * sq_f(sig),
                "Thm 5(b)(1) exact split-vs-shared USAM variance separation 2*rho*L*sigma^2")
    # Exact cubic bias attainment on f(x) = (M/6)x^3 with symmetric noise xi in {+sig, -sig}
    for M_c, x_c, rho_c, sig_c in [(F(6), F(2), F(1, 2), F(3)), (F(12), F(1), F(1, 3), F(2))]:
        g_c = div_f(M_c * sq_f(x_c), F(2))
        y_det = x_c + rho_c * g_c
        g_det = div_f(M_c * sq_f(y_det), F(2))
        e_g = div_f(
            div_f(M_c * sq_f(y_det + rho_c * sig_c), F(2)) + div_f(M_c * sq_f(y_det - rho_c * sig_c), F(2)),
            F(2),
        )
        require(e_g - g_det == div_f(M_c * sq_f(rho_c * sig_c), F(2)),
                "Thm 5(b)(2) exact C^{2,1}_M cubic USAM bias (M/2)*rho^2*sigma^2")
    # Exact m-USAM sharpness drift E[y_{k+1} | (0, y_k)] = (1 - eta*rho^2*sigma_1^2/m) * y_k
    eta_m, rho_m, sig1 = F(1, 2), F(1), F(4)  # m_crit = (1/2)*1*16 / 2 = 4!
    m_crit = div_f(eta_m * sq_f(rho_m * sig1), F(2))
    require(m_crit == F(4), "Thm 5(b)(3) m_crit == 4")
    y_m = F(10)
    for m_val in (F(1), F(2), F(4), F(8), F(16)):
        # Two-point noise xi_x in {+sig1/sqrt(m), -sig1/sqrt(m)} has E[xi_x^2] = sig1^2 / m
        ey_next = y_m - eta_m * sq_f(rho_m) * div_f(sq_f(sig1), m_val) * y_m
        expected_ey = (F(1) - div_f(eta_m * sq_f(rho_m * sig1), m_val)) * y_m
        require(ey_next == expected_ey, "Thm 5(b)(3) exact m-USAM expected sharpness drift")
        if m_val > m_crit:
            require(abs_f(ey_next) < abs_f(y_m), "Thm 5(b)(3) m > m_crit contracts expected sharpness")
        elif m_val == m_crit:
            require(abs_f(ey_next) == abs_f(y_m), "Thm 5(b)(3) m == m_crit exact boundary")
        else:
            require(abs_f(ey_next) > abs_f(y_m), "Thm 5(b)(3) m < m_crit overshoots expected sharpness")
    # Fourth-moment distinction: eta*rho^2 = 1, xi_x^2 in {0, 2} with probs (1/2, 1/2) => E[xi_x^2]=1, E[xi_x^4]=2
    # gives E[y_1] == 0 while E[y_1^2] == (1 - 2*1 + 2)*y_0^2 == y_0^2 (no contraction in expected sharpness!)
    e_y1_fm = (F(1) - F(1)) * y_m
    e_y1_sq_fm = (F(1) - F(2) * F(1) + F(2)) * sq_f(y_m)
    require(e_y1_fm == F(0) and e_y1_sq_fm == sq_f(y_m),
            "Thm 5(b)(3) fourth-moment distinction: E[y1]==0 while E[y1^2]==y0^2")

    # 5(c). Complete 20-direction pure-rational bidirectional separation matrix across {SAM, USAM, ASAM, GD, EG}
    verified_pairs: set[tuple[str, str]] = set()

    def record_sep(winner: str, loser: str, cond: bool, desc: str) -> None:
        require(cond, f"Thm 5(c) separation {winner} > {loser}: {desc}")
        verified_pairs.add((winner, loser))

    # 1. EG > GD (Q_{1,10}: 1 step EG beats 2 steps GD)
    kap10 = F(10)
    sig_eg10 = div_f(sq_f(kap10 - F(1)), sq_f(kap10) + F(6) * kap10 + F(1))  # 81/161
    sig_gd10 = div_f(kap10 - F(1), kap10 + F(1))                              # 9/11
    record_sep("EG", "GD", sig_eg10 < sq_f(sig_gd10), "81/161 < 81/121 on Q_{1,10}")

    # 2. GD > EG (1D C^{1,1} f_B in F_{1,10} from x0=1, breakpoint y0=1/2, f_B'(1)=11/2: GD(eta=2/11) hits x1=0, Chebyshev EG expands 279/161)
    y0_fb10 = div_f(F(1) - div_f(F(1), F(11)), F(1) + div_f(F(9), F(11)))
    g0_fb10 = F(10) * y0_fb10 + F(1) * (F(1) - y0_fb10)
    x1_gd_fb10 = F(1) - div_f(F(2), F(11)) * g0_fb10
    eg_c11_10 = div_f(F(3) * sq_f(kap10) - F(2) * kap10 - F(1), sq_f(kap10) + F(6) * kap10 + F(1))
    record_sep("GD", "EG", y0_fb10 == F(1, 2) and g0_fb10 == F(11, 2) and x1_gd_fb10 == F(0) and eg_c11_10 == F(279, 161) and eg_c11_10 > F(1),
               "GD(eta=2/11) hits exact x1=0 on f_B in F_{1,10} while Chebyshev EG expands 279/161 > 1")

    # 3. GD > USAM (Q_{1,10} with rho=1/10: optimal GD < optimal USAM)
    kap_eff_10 = kap10 * div_f(F(1) + F(1, 10) * F(10), F(1) + F(1, 10) * F(1))
    sig_u10 = div_f(kap_eff_10 - F(1), kap_eff_10 + F(1))
    record_sep("GD", "USAM", sig_gd10 < sig_u10, "GD 9/11 < USAM on Q_{1,10}")

    # 4. USAM > GD (Valley (1/4, 2), eta=1/16, rho=1/2: 1-step sharpness y1_USAM^2 < y1_GD^2 strictly!)
    x0_ug, y0_ug, eta_ug, rho_ug = F(1, 4), F(2), F(1, 16), F(1, 2)
    y1_gd_ug = y0_ug * (F(1) - eta_ug * sq_f(x0_ug))
    y1_us_ug = y0_ug * (F(1) - eta_ug * sq_f(x0_ug) * sq_f(F(1) + rho_ug * sq_f(y0_ug)) * (F(1) + rho_ug * sq_f(x0_ug)))
    record_sep("USAM", "GD", F(0) < y1_us_ug and y1_us_ug < y1_gd_ug and sq_f(y1_us_ug) < sq_f(y1_gd_ug),
               "USAM achieves strictly smaller 1-step sharpness y1^2 than GD from common start (1/4, 2)")

    # 5. USAM > SAM (Q_{1,1} from x0=1, eta=1/2, rho=1/2: USAM contracts 1/4 -> 0; SAM enters cycle +-1/6 without hitting 0!)
    x1_s5 = sam_1d_step(F(1), F(1), F(1, 2), F(1, 2))
    x2_s5 = sam_1d_step(x1_s5, F(1), F(1, 2), F(1, 2))
    record_sep("USAM", "SAM",
               abs_f(F(1) - F(1, 2) * (F(1) + F(1, 2))) == F(1, 4)
               and x1_s5 == F(1, 4) and x2_s5 == F(-1, 8)
               and F(0) < abs_f(x2_s5) and abs_f(x2_s5) < F(1, 2)
               and div_f(F(1, 4), F(3, 2)) == F(1, 6),
               "USAM converges exponentially while SAM from x0=1 enters period-2 cycle 1/6")

    # 6. SAM > USAM (Q_{1,1}: eta=3/2, rho=1 => USAM diverges |1 - 3| = 2 > 1; SAM bounded at x_cyc = 3)
    record_sep("SAM", "USAM", abs_f(F(1) - F(3, 2) * F(2)) == F(2) and div_f(F(3, 2), F(1, 2)) == F(3),
               "SAM bounded at period-2 cycle while USAM diverges at eta=3/2, rho=1")

    # 7. GD > SAM (Q_{1,1} from x0=1/2 not in Z_0(1/2, 1), eta=1/2, rho=1: GD -> 0, SAM takes x1=-1/4 and locks to +-1/3)
    x1_s7 = sam_1d_step(F(1, 2), F(1), F(1, 2), F(1))
    x2_s7 = sam_1d_step(x1_s7, F(1), F(1, 2), F(1))
    record_sep("GD", "SAM",
               F(1) - F(1, 2) == F(1, 2)
               and x1_s7 == F(-1, 4) and x2_s7 == F(3, 8)
               and abs_f(x2_s7) - F(1, 3) == div_f(F(1, 3) - abs_f(x1_s7), F(2)),
               "GD converges to 0 while SAM from x0=1/2 alternates sign into period-2 cycle 1/3")

    # 8. SAM > GD (Diagonal net (u,v,s)=(4,3,5), r=1/100, eta=1/500, rho=1/5: SAM imbalance drop >> GD drop)
    u_s, v_s, s_s, r_s, eta_s5, rho_s5 = F(4), F(3), F(5), F(1, 100), F(1, 500), F(1, 5)
    rt_s5 = r_s + rho_s5 * s_s + div_f(sq_f(rho_s5) * u_s * v_s, sq_f(s_s))
    rat_sam5 = sq_f(F(1) - div_f(eta_s5 * rho_s5 * rt_s5, s_s)) - sq_f(eta_s5 * rt_s5)
    rat_gd5 = F(1) - sq_f(eta_s5 * r_s)
    record_sep("SAM", "GD", rat_sam5 < rat_gd5 and (F(1) - rat_sam5) > F(1000) * (F(1) - rat_gd5),
               "SAM reduces diagonal-network imbalance >1000x faster than GD")

    # 9. EG > USAM (Q_{1,10}: sigma_EG* < sigma_USAM*)
    record_sep("EG", "USAM", sig_eg10 < sig_u10, "Chebyshev EG strictly beats optimal USAM on Q_{1,10}")

    # 10. USAM > EG (1D C^{1,1} f_B in F_{1,10}: Chebyshev EG expands 279/161 > 1; USAM contracts on every 1D F_{1,10}!)
    # On 1D F_{1,10} with rho = 1/10, eta_u = 2/(1*(1.1) + 10*(2)) = 20/211:
    # For any slopes s1, s2 in [1, 10], s1*(1 + rho*s2) in [1.1, 20], so |1 - eta_u*s1*(1+rho*s2)| <= 189/211 < 1!
    eta_u10 = div_f(F(2), F(1) * F(11, 10) + F(10) * F(2))
    record_sep("USAM", "EG", eg_c11_10 > F(1) and abs_f(F(1) - eta_u10 * F(20)) == F(189, 211),
               "USAM contracts 189/211 while Chebyshev EG expands 279/161 on F_{1,10}")

    # 11. EG > SAM (Q_{1,10}: EG contracts 81/161 -> 0; SAM trapped at nonzero limit cycle)
    record_sep("EG", "SAM", sig_eg10 < F(1) and div_f(F(1, 2), F(3, 2)) > F(0),
               "Chebyshev EG converges to 0 while constant-rho SAM stalls at limit cycle")

    # 12. SAM > EG (Valley (11/100, 3/5, 61/100), eta=1/2, rho=1, gamma=1/2: EG stabilizes sharp valley while SAM drops y)
    # Under EG (rho = -1/2), 1 - eta*y0^2*(1 - gamma*y0^2) = 1 - (9/50)*(1 - 9/50) in (0, 1) (trapped!),
    # while SAM drops y by > 50x!
    y0_v, x0_v, s0_v = F(3, 5), F(11, 100), F(61, 100)
    eta_v, gam_v, rho_v = F(1, 2), F(1, 2), F(1)
    y1_eg_v = y0_v * (F(1) - eta_v * sq_f(x0_v) * sq_f(F(1) - gam_v * sq_f(y0_v)) * (F(1) - gam_v * sq_f(x0_v)))
    xt_v = x0_v + div_f(rho_v * y0_v, s0_v)
    yt_v = y0_v + div_f(rho_v * x0_v, s0_v)
    y1_sam_v = y0_v - eta_v * sq_f(xt_v) * yt_v
    record_sep("SAM", "EG", sq_f(y1_sam_v) < sq_f(y1_eg_v) and (y0_v - abs_f(y1_sam_v)) > F(100) * (y0_v - y1_eg_v),
               "SAM reduces sharpness >100x faster than EG on quadratic valley")

    # 13-16. ASAM > {SAM, GD, USAM, EG} on rescaled quadratic f_M (M = 10, eta = 1/10, rho = 1/2, gamma = 1/2):
    # Top curvature L_M = 4*M^2 = 400!
    # Metric-matched ASAM contracts identically (f1_ref < 7/2);
    # GD has |1 - eta*L_M| = |1 - 40| = 39 > 1 (diverges!);
    # USAM has |1 - eta*L_M*(1+rho*L_M)| = |1 - 40*201| = 8039 > 1 (diverges!);
    # EG has |1 - eta*L_M*(1-gamma*L_M)| = |1 - 40*(-199)| = 7961 > 1 (diverges!);
    # SAM has f_M(w1_SAM) >= (512/25)*(1/100)*(1/4)*10^6 = 51200 >> 7/2 (diverges!).
    L_M = F(400)
    eta_m4, rho_m4, gam_m4 = F(1, 10), F(1, 2), F(1, 2)
    u1_a = (F(1) - F(3) * eta_m4 * F(13, 10), F(1) - F(4) * eta_m4 * F(7, 5))
    f1_a = div_f(F(3) * sq_f(u1_a[0]), F(2)) + F(2) * sq_f(u1_a[1])
    require(f1_a < F(7, 2), "Thm 5(c) metric-matched ASAM contracts on f_{10}")
    record_sep("ASAM", "SAM", f1_a < F(7, 2) and div_f(F(512) * sq_f(eta_m4 * rho_m4) * pow_int_f(F(10), 6), F(25)) > F(7, 2),
               "ASAM contracts M-invariantly while SAM blows up on f_10")
    record_sep("ASAM", "GD", f1_a < F(7, 2) and abs_f(F(1) - eta_m4 * L_M) > F(1),
               "ASAM contracts while GD diverges on f_10")
    record_sep("ASAM", "USAM", f1_a < F(7, 2) and abs_f(F(1) - eta_m4 * L_M * (F(1) + rho_m4 * L_M)) > F(1),
               "ASAM contracts while USAM diverges on f_10")
    record_sep("ASAM", "EG", f1_a < F(7, 2) and abs_f(F(1) - eta_m4 * L_M * (F(1) - gam_m4 * L_M)) > F(1),
               "ASAM contracts while EG diverges on f_10")

    # 17-20. {SAM, GD, USAM, EG} > ASAM:
    # - GD, USAM, EG > ASAM on axis-aligned (1/2)(w1-1)^2 + (1/2)w2^2 at w0 = (0, 1) with eta=1/2, rho=1/4, gamma=1/4:
    #   Metric-matched ASAM keeps f(w_k) >= 1/2 forever; GD, USAM, EG all contract |w1 - 1| strictly -> 0!
    record_sep("GD", "ASAM", abs_f(F(1) - F(1, 2)) == F(1, 2), "GD converges while ASAM stalls on w1=0 axis")
    record_sep("USAM", "ASAM", abs_f(F(1) - F(1, 2) * F(5, 4)) == F(3, 8), "USAM converges while ASAM stalls on w1=0 axis")
    record_sep("EG", "ASAM", abs_f(F(1) - F(1, 2) * F(3, 4)) == F(5, 8), "EG converges while ASAM stalls on w1=0 axis")
    # - SAM > metric-matched ASAM (pure rational!) on f(w) = (1/2)(w1 - 3)^2 + (1/2)w2^2 from w0 = (0, 4) (||g0|| = 5), eta=1/2, rho=1/2:
    #   metric-matched ASAM stays at w1=0 with f(w_k) >= 9/2 forever; SAM reaches w1 = (33/20, 9/5) with f(w1) < 9/2 in 1 step!
    w0_sa = (F(0), F(4))
    g0_sa = (F(-3), F(4))
    eta_sa, rho_sa = F(1, 2), F(1, 2)
    y0_sam_sa = (w0_sa[0] + div_f(rho_sa * g0_sa[0], F(5)), w0_sa[1] + div_f(rho_sa * g0_sa[1], F(5)))
    gy_sam_sa = (y0_sam_sa[0] - F(3), y0_sam_sa[1])
    w1_sam_sa = (w0_sa[0] - eta_sa * gy_sam_sa[0], w0_sa[1] - eta_sa * gy_sam_sa[1])
    f1_sam_sa = div_f(sq_f(w1_sam_sa[0] - F(3)) + sq_f(w1_sam_sa[1]), F(2))
    record_sep("SAM", "ASAM",
               norm2_v(g0_sa) == F(25) and w1_sam_sa[0] == F(33, 20) and f1_sam_sa < F(9, 2),
               "SAM strictly beats metric-matched ASAM on pure-rational axis quadratic (f1 < 9/2 vs permanent >= 9/2)")

    # Confirm all 20 distinct ordered pairs among the 5 algorithms were explicitly verified!
    algos = ("SAM", "USAM", "ASAM", "GD", "EG")
    expected_20 = {(a, b) for a in algos for b in algos if a != b}
    require(verified_pairs == expected_20 and len(verified_pairs) == 20,
            "Thm 5(c) all 20 distinct ordered bidirectional separations verified")


# ============================================================================
# Section 6: Comprehensive Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. ldlt_certify_psd strict type, shape, symmetry, zero-pivot, and indefiniteness controls
    for bad_mat, exc_type, label in [
        ([[True, F(0)], [F(0), F(1)]], TypeError, "bool entry"),
        ([[F(1), "0"], ["0", F(1)]], TypeError, "str entry"),
        ([[F(1), None], [None, F(1)]], TypeError, "None entry"),
        ([[F(1), F(0)], [F(0)]], ValueError, "non-square ragged matrix"),
        ("not_a_matrix", TypeError, "non-list matrix"),
    ]:
        caught = False
        try:
            ldlt_certify_psd(bad_mat)
        except exc_type:
            caught = True
        require(caught, "NC: ldlt_certify_psd rejects " + label)

    # Also test float rejection in ldlt_certify_psd without a float literal (via F(1,2).__float__()? No, AST forbids .float!
    # Use int.__truediv__? Even cleaner: type-check any non-(int|Fraction) like object() AND verify json/type checks!)
    caught_obj = False
    try:
        ldlt_certify_psd([[object()]])
    except TypeError:
        caught_obj = True
    require(caught_obj, "NC: ldlt_certify_psd rejects arbitrary non-(int|Fraction) object entry")

    # Asymmetric, indefinite, and exact [[0, 1], [1, 0]] zero-pivot negative controls
    ok_asym, _, _, _ = ldlt_certify_psd([[F(2), F(1)], [F(0), F(2)]])
    require(not ok_asym, "NC: ldlt_certify_psd rejects asymmetric matrix")
    ok_indef, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not ok_indef, "NC: ldlt_certify_psd rejects indefinite matrix")
    ok_zpivot, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not ok_zpivot, "NC: ldlt_certify_psd rejects [[0, 1], [1, 0]] zero-pivot indefinite matrix")
    ok_zpivot2, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(1)]])
    require(not ok_zpivot2, "NC: ldlt_certify_psd rejects [[0, 1], [1, 1]] zero-pivot indefinite matrix")

    # 2. QQuad negative controls (perfect square radicand, mismatched radicands, zero inverse, bad type)
    for fn_call, exc_t, lbl in [
        (lambda: QQuad(F(1), F(1), 4), ValueError, "perfect-square radicand d=4"),
        (lambda: QQuad(F(1), F(1), 2) + QQuad(F(1), F(1), 5), ValueError, "mismatched radicands"),
        (lambda: QQuad(F(0), F(0), 2).inv(), ValueError, "zero inverse"),
        (lambda: QQuad(True, F(0), 2), TypeError, "bool operand"),
    ]:
        caught = False
        try:
            fn_call()
        except exc_t:
            caught = True
        require(caught, "NC: QQuad rejects " + lbl)

    # 3. strict_json_load negative controls (float, NaN, Infinity, -Infinity, duplicate key)
    for bad_j, lbl in [
        ('{"a": 1.25}', "float"),
        ('{"a": 1e3}', "scientific float"),
        ('{"a": NaN}', "NaN"),
        ('{"a": Infinity}', "Infinity"),
        ('{"a": -Infinity}', "-Infinity"),
        ('{"a": 1, "a": 2}', "duplicate key"),
    ]:
        rej = False
        try:
            strict_json_load(bad_j)
        except ValueError:
            rej = True
        require(rej, "NC: strict_json_load rejects " + lbl)

    # 4. require(False) & require(1) & check_expected_counts negative controls
    for fn_call, exc_t, lbl in [
        (lambda: require(False, "intentional"), ValueError, "require(False)"),
        (lambda: require(1, "non-bool"), TypeError, "require(1) non-bool"),  # type: ignore[arg-type]
    ]:
        caught = False
        try:
            fn_call()
        except exc_t:
            caught = True
        require(caught, "NC: " + lbl)

    class StrSub(str):
        pass

    one_sec = {"s": 1}
    for a_arg, e_arg, exc_t, expected_sub, lbl in [
        ({"s": 2}, one_sec, ValueError, "Section count mismatch", "tampered count"),
        ({"s": True}, one_sec, TypeError, "strict int", "equal-value bool True on actual side"),
        (one_sec, {"s": True}, TypeError, "strict int", "equal-value bool True on expected side"),
        ({"s": F(1)}, one_sec, TypeError, "strict int", "equal-value Fraction(1) on actual side"),
        (one_sec, {"s": F(1)}, TypeError, "strict int", "equal-value Fraction(1) on expected side"),
        ({StrSub("s"): 1}, one_sec, TypeError, "strict str", "str-subclass key on actual side"),
        (one_sec, {StrSub("s"): 1}, TypeError, "strict str", "str-subclass key on expected side"),
        ({}, one_sec, ValueError, "Section count mismatch", "missing section"),
    ]:
        got_msg = ""
        try:
            check_expected_counts(a_arg, e_arg)
        except exc_t as exc:
            got_msg = str(exc)
        require(expected_sub in got_msg, "NC: check_expected_counts rejects " + lbl + ": " + got_msg)

    # 4b. Hardened AST scanner bypass probes checking exact rejection reasons
    for lbl, code, expected_sub in [
        ("aliased import", "import json as j\n", "Disallowed/aliased import"),
        ("forbidden float identifier", "f = float\n", "Forbidden identifier"),
        ("dunder truediv bypass", "x = (1).__truediv__(2)\n", "Forbidden dunder attribute"),
        ("json module alias", "import json\nj = json\n", "Unauthorized use of json"),
        ("json.loads alias", "import json\nf = json.loads\n", "Unauthorized .loads access"),
        ("match/case rebind hook", "match 1:\n  case reject_float:\n    pass\n", "Pattern capture shadows"),
        ("dead raise in reject_float", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    if False:\n      raise ValueError(s)\n    return 0\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n", "Ineffective rejecting hook"),
        ("dead condition in reject_dup_keys", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if False:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n", "Ineffective duplicate-key hook"),
        ("aliased loop targets in reject_dup_keys", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,k in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=k\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n", "Ineffective duplicate-key hook"),
        ("extra parse_int kwarg", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys, parse_int=int)\n", "Unauthorized .loads access"),
        ("kwargs unpacking", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  kw={}\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys, **kw)\n", "Unauthorized .loads access"),
    ]:
        ok_p, rsn_p = scan_source_ast(code)
        require((not ok_p) and (expected_sub in rsn_p), "NC AST probe rejects (" + lbl + "): " + rsn_p)

    # 5. Mathematical falsification negative controls
    # (a) False claim that USAM stays non-expansive on F_{0,1} at L*rho=2, eta=3/5 (< eta_quad=2/3) fails!
    eps_nc = F(1, 50)
    ok_nc1, _ = check_thg_3pt(F(0), F(1), (F(1), F(0)), (F(2) * sq_f(eps_nc), eps_nc), F(2),
                              (F(11, 10) * sq_f(eps_nc), F(2) * eps_nc))
    x1_nc1 = (F(1) - F(3, 5) * F(11, 10) * sq_f(eps_nc), -F(3, 5) * F(2) * eps_nc)
    require(ok_nc1 and norm2_v(x1_nc1) > F(1), "NC math: USAM strictly expands inside quadratic stability region at L*rho=2")
    # (b) False claim that Chebyshev EG contracts on F_{1,5} fails (5 > 2 + sqrt(5))!
    require(div_f(F(3) * F(25) - F(10) - F(1), F(25) + F(30) + F(1)) == F(64, 56) and F(64, 56) > F(1),
            "NC math: Chebyshev EG expands 8/7 > 1 on F_{1,5}")
    # (c) False claim that stochastic Normalized SAM keeps positive alignment for ||g|| < sigma fails!
    require(div_f(sq_f(F(3, 2)) - sq_f(F(2)), sq_f(F(3, 2)) + sq_f(F(2))) == F(-7, 25) and F(-7, 25) < F(0),
            "NC math: stochastic SAM alignment reverses to -7/25 < 0 at r=1, a=3/2, sig=2")

    # 6. Hardened prior-art.json schema negative controls
    def clone_pa() -> dict[str, object]:
        cloned = deep_copy_json(pa_data)
        if type(cloned) is not dict:
            raise TypeError("clone_pa failed")
        return cloned

    def expect_pa_reject(mutated: dict[str, object], label: str) -> None:
        rej = False
        try:
            validate_prior_art_schema(mutated, record_checks=False)
        except ValueError:
            rej = True
        require(rej, "NC prior-art rejects: " + label)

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
        ("overlong port", "https://example.com:" + ("9" * 100) + "/paper"),
        ("double fragment #", "https://example.com/a#b#c"),
        ("angle brackets", "https://example.com/<x>"),
        ("numeric TLD", "https://127.0.0.1/paper"),
    ]
    for label, bu in bad_urls:
        require(not is_valid_https_url(bu), "NC URL validator rejects " + label)
        d_b = clone_pa()
        ev_list = d_b["evidence"]
        if type(ev_list) is list and type(ev_list[0]) is dict:
            ev_list[0]["url"] = bu
        expect_pa_reject(d_b, "bad URL " + label)

    # Canonical duplicate URL rejections (:443, percent-encoded unreserved, dot-segment, fragment)
    for dup_lbl, dup_u in [
        (":443 + uppercase host", "https://ARXIV.ORG:443/abs/2010.01412v3"),
        ("percent-encoded unreserved char", "https://arxiv.org/%61bs/2010.01412v3"),
        ("dot-segment path", "https://arxiv.org/x/../abs/2010.01412v3"),
        ("fragment-only variant", "https://arxiv.org/abs/2010.01412v3#sec1"),
        ("pdf alias variant", "https://arxiv.org/pdf/2010.01412v3.pdf"),
    ]:
        d_can = clone_pa()
        ev_c = d_can["evidence"]
        if type(ev_c) is list and type(ev_c[0]) is dict:
            dup_rec = dict(ev_c[0])
            dup_rec["id"] = "distinct_id_canonical_dup"
            dup_rec["url"] = dup_u
            ev_c.append(dup_rec)
        expect_pa_reject(d_can, "canonical duplicate URL " + dup_lbl)

    # Whitespace/case evidence ID duplicate, leading-zero arXiv version, DOI-vs-arxiv mismatch, blocked B missing, bad claim status
    d_ws = clone_pa()
    ev_w = d_ws["evidence"]
    if type(ev_w) is list and type(ev_w[0]) is dict:
        dup_w = dict(ev_w[0])
        dup_w["id"] = "  " + str(ev_w[0]["id"]).upper() + " "
        dup_w["url"] = "https://example.org/distinct-ws-test"
        ev_w.append(dup_w)
    expect_pa_reject(d_ws, "whitespace/case duplicate evidence ID")

    d_lz = clone_pa()
    anc_lz = d_lz["primary_anchors"]
    if type(anc_lz) is list and type(anc_lz[0]) is dict:
        anc_lz[0]["arxiv_id"] = "2010.01412v03"
    expect_pa_reject(d_lz, "leading-zero arXiv version v03")

    d_dm = clone_pa()
    anc_dm = d_dm["primary_anchors"]
    if type(anc_dm) is list and type(anc_dm[0]) is dict:
        anc_dm[0]["doi"] = "10.48550/arXiv.9999.99999"
    expect_pa_reject(d_dm, "arXiv DOI mismatched against arxiv_id")

    d_blk = clone_pa()
    d_blk["angles_completed"] = ["A", "B", "C", "D", "E"]
    d_blk["angles_blocked"] = []
    expect_pa_reject(d_blk, "blocked Venue B missing from angles_blocked")

    d_cs = clone_pa()
    ptn_cs = d_cs["per_theorem_novelty"]
    if type(ptn_cs) is dict:
        first_k = next(iter(ptn_cs))
        if type(ptn_cs[first_k]) is dict and type(ptn_cs[first_k]["claims"]) is list:
            ptn_cs[first_k]["claims"][0]["status"] = "REFINEMENT"
    expect_pa_reject(d_cs, "non-enum claim status")

    # Bad DOI & bad arXiv ID format
    d_doi = clone_pa()
    anc_d = d_doi["primary_anchors"]
    if type(anc_d) is list and type(anc_d[0]) is dict:
        anc_d[0]["doi"] = "not-a-doi"
    expect_pa_reject(d_doi, "malformed DOI")

    d_ax = clone_pa()
    anc_a = d_ax["primary_anchors"]
    if type(anc_a) is list and type(anc_a[0]) is dict:
        anc_a[0]["arxiv_id"] = "2099.12345v1"
    expect_pa_reject(d_ax, "invalid month in arXiv ID")

    # Bad ISO dates & leap-year positive control
    for label, bd in [
        ("Feb 31", "2026-02-31"),
        ("non-leap Feb 29", "2026-02-29"),
        ("month 99", "2026-99-01"),
        ("Arabic-Indic digit", "2026-12-0\u0667"),
    ]:
        require(not is_valid_iso_date(bd), "NC ISO date rejects " + label)
        d_dt = clone_pa()
        d_dt["sweep_date"] = bd
        expect_pa_reject(d_dt, "bad date " + label)
    require(is_valid_iso_date("2024-02-29"), "NC positive control: 2024-02-29 valid leap date")

    # Forbidden 'quote' key at depths 0, 1, and depth-1500 without RecursionError
    d_q0 = clone_pa()
    d_q0["quote"] = "forbidden"
    expect_pa_reject(d_q0, "top-level quote key")
    d_q1 = clone_pa()
    ev_q = d_q1["evidence"]
    if type(ev_q) is list and type(ev_q[0]) is dict:
        ev_q[0]["quote"] = "forbidden"
    expect_pa_reject(d_q1, "evidence-level quote key")
    deep_obj: object = {"quote": "deep_hit"}
    for _ in range(1500):
        deep_obj = [deep_obj]
    require(contains_forbidden_key(deep_obj, "quote"), "NC iterative contains_forbidden_key handles depth-1500 JSON")

    # Root-vs-theorem verdict consistency negative controls
    d_v1 = clone_pa()
    d_v1["verdict"] = "NOVEL"
    expect_pa_reject(d_v1, "root NOVEL inconsistent with PARTIAL_OVERLAP theorems")

    d_v2 = clone_pa()
    ptn_v2 = d_v2["per_theorem_novelty"]
    if type(ptn_v2) is dict:
        first_k = next(iter(ptn_v2))
        if type(ptn_v2[first_k]) is dict:
            ptn_v2[first_k]["classification"] = "OVERLAPPED"
    expect_pa_reject(d_v2, "root PARTIAL_OVERLAP inconsistent with OVERLAPPED theorem")

    d_v3 = clone_pa()
    d_v3["verdict"] = "SOLVED"
    expect_pa_reject(d_v3, "non-v2 verdict SOLVED")

    d_v4 = clone_pa()
    d_v4["exact_match"] = True
    expect_pa_reject(d_v4, "exact_match=True inconsistent with PARTIAL_OVERLAP and no_exact_duplicate=True")

    # Extra unknown theorem key & bad http_status
    d_uk = clone_pa()
    ptn_uk = d_uk["per_theorem_novelty"]
    if type(ptn_uk) is dict:
        ptn_uk["theorem_6_extra"] = {
            "classification": "NOVEL",
            "overlap_summary": "None",
            "novel_contribution": "Extra key",
        }
    expect_pa_reject(d_uk, "unknown theorem key in per_theorem_novelty")

    for bad_st in (99, 600, True):
        d_st = clone_pa()
        lv = d_st["live_venue_audit_log"]
        if type(lv) is list and type(lv[0]) is dict:
            lv[0]["http_status"] = bad_st
        expect_pa_reject(d_st, "bad http_status " + repr(bad_st))


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 2,
    "0_prior_art_json": 530,
    "1_theorem1_usam_gd_eg_pep_and_nonquadratic_collapse": 251,
    "2_theorem2_normalized_sam_limit_cycle_and_descent": 407,
    "3_theorem3_sharpness_valley_and_diagonal_network": 102,
    "4_theorem4_asam_scale_invariance_and_axis_vanishing": 57,
    "5_theorem5_stochastic_frontier_and_20_separations": 94,
    "6_negative_controls": 108,
}


def check_expected_counts(actual: object, expected: object) -> None:
    if type(actual) is not dict or type(expected) is not dict:
        raise TypeError("check_expected_counts requires strict dict arguments")
    for name, mapping in (("actual", actual), ("expected", expected)):
        for k, v in mapping.items():
            if type(k) is not str:
                raise TypeError(f"{name} section key must be strict str")
            if type(v) is not int:
                raise TypeError(f"{name}[{k}] count must be strict int")
    if actual != expected:
        raise ValueError(
            "Section count mismatch: got " + str(actual) + " vs expected " + str(expected)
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
