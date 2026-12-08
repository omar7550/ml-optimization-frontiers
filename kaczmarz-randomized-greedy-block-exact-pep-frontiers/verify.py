#!/usr/bin/env python3
"""Exact zero-float rational and quadratic-field verifier for Kaczmarz,
Randomized Kaczmarz (RK), Over-Relaxed Kaczmarz (OR-RK / OR-CK),
Randomized Extended Kaczmarz (REK), Greedy / Motzkin / GRK, and
Randomized Block Kaczmarz (RBK) Exact Frontiers (Theorems 1-5).

Pure Python 3 standard library only; -B -I -O -W error safe; zero float/complex
values or calls, zero assert statements, zero true-division (/) operators,
zero power (**) operators.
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


# (Strict two-sided per-section check_expected_counts defined below.)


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

    def pow_int(self, n: int) -> QQuad:
        if type(n) is not int or n < 0:
            raise VerificationError("QQuad.pow_int requires non-negative strict int")
        acc = QQuad(self.d, 1, 0)
        base = self
        e = n
        while e > 0:
            if e % 2 == 1:
                acc = acc * base
            e = e // 2
            if e > 0:
                base = base * base
        return acc

    def sign(self) -> int:
        if self.a == 0 and self.b == 0:
            return 0
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        lhs = self.a * self.a
        rhs = F(self.d) * self.b * self.b
        if self.a > 0:
            return 1 if lhs > rhs else -1
        return -1 if lhs > rhs else 1

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QQuad):
            return self.d == other.d and self.a == other.a and self.b == other.b
        if type(other) in (int, Fraction):
            return self.b == 0 and self.a == to_f(other)
        return False

    def __lt__(self, other: object) -> bool:
        o = self._coerce(other)
        return (self - o).sign() < 0

    def __le__(self, other: object) -> bool:
        o = self._coerce(other)
        return (self - o).sign() <= 0

    def __gt__(self, other: object) -> bool:
        o = self._coerce(other)
        return (self - o).sign() > 0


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


def vnorm2(u: list[Fraction]) -> Fraction:
    return vdot(u, u)


def vadd(u: list[Fraction], v: list[Fraction]) -> list[Fraction]:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vadd")
    return [u[i] + v[i] for i in range(len(u))]


def vsub(u: list[Fraction], v: list[Fraction]) -> list[Fraction]:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vsub")
    return [u[i] - v[i] for i in range(len(u))]


def vscale(c: Fraction, u: list[Fraction]) -> list[Fraction]:
    return [c * u[i] for i in range(len(u))]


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


def mat_add(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(m)]


def mat_sub(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(m)]


def mat_scale(c: Fraction, A: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[c * A[i][j] for j in range(n)] for i in range(m)]


def mat_eye(n: int) -> list[list[Fraction]]:
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def mat_diag(vals: list[Fraction]) -> list[list[Fraction]]:
    n = len(vals)
    return [[vals[i] if i == j else F(0) for j in range(n)] for i in range(n)]


def mat_outer(u: list[Fraction], v: list[Fraction]) -> list[list[Fraction]]:
    return [[u[i] * v[j] for j in range(len(v))] for i in range(len(u))]


def mat_trace(A: list[list[Fraction]]) -> Fraction:
    acc = F(0)
    for i in range(len(A)):
        acc += A[i][i]
    return acc


def mat_frob2(A: list[list[Fraction]]) -> Fraction:
    acc = F(0)
    for row in A:
        for val in row:
            acc += val * val
    return acc


def mat_det2(M: list[list[Fraction]]) -> Fraction:
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def mat_solve(A: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Exact rational Gaussian elimination with partial pivoting for square A x = b."""
    n = len(A)
    aug = [[to_f(A[i][j]) for j in range(n)] + [to_f(b[i])] for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv < 0:
            raise VerificationError("Singular matrix in mat_solve")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] = qdiv(aug[col][j], pv)
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac != 0:
                for j in range(col, n + 1):
                    aug[r][j] = aug[r][j] - fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def mat_inv(A: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(A)
    cols: list[list[Fraction]] = []
    for j in range(n):
        ej = [F(1) if i == j else F(0) for i in range(n)]
        cols.append(mat_solve(A, ej))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def ldlt_certify_psd(
    M: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Exact rational pivoted LDL^T PSD certification for symmetric M.

    Checks all row lengths and strict int/Fraction entry types BEFORE symmetry.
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
            raise VerificationError("Non-square or ragged matrix in ldlt_certify_psd")
        norm_row: list[Fraction] = []
        for val in row:
            if type(val) not in (int, Fraction):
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



# ============================================================================
# Section 0: R4-Hardened Static AST Syntax Lint & prior-art.json Validator
# ============================================================================

ALLOWED_IMPORTS = {"__future__", "ast", "fractions", "json", "os", "sys", "urllib.parse"}
FORBIDDEN_NAMES = {
    "float",
    "Float",
    "complex",
    "pow",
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
    out_name: str | None = None
    if isinstance(s0, ast.AnnAssign) and isinstance(s0.target, ast.Name) and isinstance(s0.value, ast.Dict):
        if len(s0.value.keys) == 0:
            out_name = s0.target.id
    elif isinstance(s0, ast.Assign) and len(s0.targets) == 1 and isinstance(s0.targets[0], ast.Name) and isinstance(s0.value, ast.Dict):
        if len(s0.value.keys) == 0:
            out_name = s0.targets[0].id
    if out_name is None:
        return False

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
    allowed_protected_def_ids: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "strict_json_load":
            strict_json_nodes.append(node)
            if _is_canonical_strict_json_load(node):
                allowed_protected_def_ids.add(id(node))
                for sub_idx in (0, 1, 2):
                    allowed_protected_def_ids.add(id(node.body[sub_idx]))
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
        elif isinstance(node, ast.arg):
            if node.arg in PROTECTED_MATCH_NAMES:
                counts["match_shadow"] += 1
        elif isinstance(node, ast.ExceptHandler):
            if node.name in PROTECTED_MATCH_NAMES:
                counts["match_shadow"] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in PROTECTED_MATCH_NAMES and id(node) not in allowed_protected_def_ids:
                counts["match_shadow"] += 1
        elif isinstance(node, ast.ClassDef):
            if node.name in PROTECTED_MATCH_NAMES:
                counts["match_shadow"] += 1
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
    """Exact RFC 3986 Section 5.2.4 remove_dot_segments algorithm.

    Preserves empty segments ('/a//b' -> '/a//b'), reduces '/a//../b' -> '/a/b',
    and returns '' unchanged on '', '.', and '../' per RFC 3986 Section 5.2.4.
    """
    inp = path
    out: list[str] = []
    while len(inp) > 0:
        if inp.startswith("../"):
            inp = inp[3:]
        elif inp.startswith("./"):
            inp = inp[2:]
        elif inp.startswith("/./"):
            inp = "/" + inp[3:]
        elif inp == "/.":
            inp = "/"
        elif inp.startswith("/../"):
            inp = "/" + inp[4:]
            if out:
                out.pop()
        elif inp == "/..":
            inp = "/"
            if out:
                out.pop()
        elif inp == "." or inp == "..":
            inp = ""
        else:
            if inp.startswith("/"):
                nxt = inp.find("/", 1)
                if nxt == -1:
                    out.append(inp)
                    inp = ""
                else:
                    out.append(inp[:nxt])
                    inp = inp[nxt:]
            else:
                nxt = inp.find("/")
                if nxt == -1:
                    out.append(inp)
                    inp = ""
                else:
                    out.append(inp[:nxt])
                    inp = inp[nxt:]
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
    norm_path = remove_dot_segments(normalize_rfc3986_component(raw_path))
    if len(norm_path) == 0:
        norm_path = "/"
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
    if len(registrant) < 4 or len(registrant) > 9 or not all(is_ascii_digit(ch) for ch in registrant):
        raise VerificationError("DOI registrant must be 4..9 ASCII digits")
    if len(suffix) < 1:
        raise VerificationError("DOI suffix must be non-empty")
    for ch in suffix:
        code = ord(ch)
        if code <= 32 or code >= 127:
            raise VerificationError("DOI suffix contains whitespace or non-printable ASCII")
    return val.lower()


def validate_arxiv_id(val: object, require_version: bool = True) -> tuple[str, str]:
    """Validate modern (YYMM.NNNNN[vK]) and legacy (archive/YYMMNNN[vK]) arXiv identifiers."""
    if type(val) is not str or len(val) == 0:
        raise VerificationError("arxiv_id must be non-empty str")
    if "v" in val:
        v_idx = val.rfind("v")
        base, ver = val[:v_idx], val[v_idx + 1 :]
        if len(ver) < 1 or ver[0] == "0" or not all(is_ascii_digit(ch) for ch in ver):
            raise VerificationError("arxiv_id version must be positive integer without leading zero")
    else:
        if require_version:
            raise VerificationError("arxiv_id must include explicit version vK: " + val)
        base = val

    if "/" in base:
        slash_parts = base.split("/")
        if len(slash_parts) != 2:
            raise VerificationError("Legacy arxiv_id must have single '/'")
        arch, num = slash_parts[0], slash_parts[1]
        if len(arch) < 2 or not all(("a" <= ch <= "z") or ch in "-." for ch in arch):
            raise VerificationError("Legacy arxiv_id archive invalid: " + arch)
        if len(num) != 7 or not all(is_ascii_digit(ch) for ch in num):
            raise VerificationError("Legacy arxiv_id numeric part must be 7 ASCII digits")
        mm_val = int(num[2:4])
        if mm_val < 1 or mm_val > 12:
            raise VerificationError("Legacy arxiv_id month MM must be in 01..12")
        return (base, val)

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
    if p.hostname != "openalex.org" or p.port is not None or len(p.query) > 0 or len(p.fragment) > 0:
        raise VerificationError("openalex_id must be https://openalex.org/W<digits> (no custom port/query/fragment)")
    raw_path = raw_p.path
    if not raw_path.startswith("/W") or raw_path.count("/") != 1 or len(raw_path) < 3:
        raise VerificationError("openalex_id path must be strictly /W<digits>")
    if not all(is_ascii_digit(ch) for ch in raw_path[2:]):
        raise VerificationError("openalex_id work identifier must be W<digits>")
    return "https://openalex.org" + raw_path


def canonical_article_key(norm_url: str) -> str:
    p = urlsplit(norm_url)
    host = p.hostname or ""
    path = p.path
    if host in ("arxiv.org", "www.arxiv.org"):
        if p.port is not None:
            raise VerificationError("arXiv URL must not specify a non-default port: " + norm_url)
        if path.startswith("/abs/"):
            aid = path[5:]
            base, _ = validate_arxiv_id(aid, require_version=True)
            return "arxiv:" + base
        if path.startswith("/pdf/"):
            aid = path[5:]
            if aid.endswith(".pdf"):
                aid = aid[:-4]
            base, _ = validate_arxiv_id(aid, require_version=True)
            return "arxiv:" + base
        raise VerificationError("arXiv URL must use /abs/ or /pdf/")
    if host in ("doi.org", "dx.doi.org"):
        if p.port is not None:
            raise VerificationError("DOI URL must not specify a non-default port: " + norm_url)
        return "doi:" + validate_doi(path.lstrip("/"))
    if host == "openalex.org":
        validate_openalex_id(norm_url)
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
    "theorem_1_exact_finite_mn_contraction_and_overrelaxation_phase_diagram",
    "theorem_2_inconsistent_horizon_uniform_bias_and_rek_zero_horizon",
    "theorem_3_greedy_motzkin_grk_row_norm_reversal_and_trapping",
    "theorem_4_block_kaczmarz_paving_coherence_phase_transition",
    "theorem_5_complete_20_pair_bidirectional_separations",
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

# Trusted canonical URL + exact arXiv version + venue + locator token + subclaim set for EVERY mandatory anchor!
EXPECTED_ANCHOR_ATTRIBUTIONS: dict[str, tuple[str, str | None, str, str, set[str]]] = {
    "entezari2025": ("https://arxiv.org/abs/2503.09469v5", "2503.09469v5", "A", "Sections 2-4", {"1a_one_step_orrk_contraction_and_omega1_optimality", "1b_equiangular_all_k_cone_and_perron_overrelaxation_derivative"}),
    "agaskar2014": ("https://doi.org/10.1109/GlobalSIP.2014.7032145", None, "E", "Sections II-III", {"1b_equiangular_all_k_cone_and_perron_overrelaxation_derivative"}),
    "wang2015": ("https://arxiv.org/abs/1502.00190v1", "1502.00190v1", "A", "Sections II-IV", {"2a_inconsistent_stationary_mean_bias_lift", "2b_stationary_cov_support_criterion_and_counterexample"}),
    "moorman2020": ("https://arxiv.org/abs/2002.04126v1", "2002.04126v1", "A", "Corollary 1", {"2b_relaxed_needell_horizon_moorman_cor1"}),
    "falt2017": ("https://arxiv.org/abs/1703.10547v1", "1703.10547v1", "A", "Theorem 1", {"1c_two_row_cyclic_omega_star_falt_giselsson_thm1"}),
    "steinerberger2020": ("https://arxiv.org/abs/2006.16978v2", "2006.16978v2", "A", "Sections 1-2", {"1b_equiangular_all_k_cone_and_perron_overrelaxation_derivative"}),
    "du2019": ("https://doi.org/10.1002/nla.2233", None, "E", "Theorem 1", {"2c_du_updated_z_rek_jordan_upper_bound"}),
    "zhang2021": ("https://arxiv.org/abs/2105.04924v1", "2105.04924v1", "A", "Equation (2)", {"2c_du_updated_z_rek_jordan_upper_bound"}),
    "zouzias2013": ("https://arxiv.org/abs/1205.5770v3", "1205.5770v3", "A", "Algorithm 3", {"2c_du_updated_z_rek_jordan_upper_bound", "5_complete_20_pair_direct_rational_separation_suite"}),
    "nutini2016": ("https://arxiv.org/abs/1612.07838v1", "1612.07838v1", "A", "Sections 2-4", {"3a_grk_midpoint_dominance_bai_wu_nutini"}),
    "bai2018": ("https://doi.org/10.1137/17M1137747", None, "E", "Section 2", {"3a_grk_midpoint_dominance_bai_wu_nutini", "3b_diagonal_geometric_mean_reversal_and_grk_counterexample"}),
    "haddock2018": ("https://arxiv.org/abs/1802.03126v2", "1802.03126v2", "A", "Sections 2-3", {"5_complete_20_pair_direct_rational_separation_suite"}),
    "needell2014": ("https://arxiv.org/abs/1208.3805v3", "1208.3805v3", "A", "Sections 2-3", {"4abc_block_projector_framework_needell_tropp_gower", "4a_orthogonal_coherent_block_speedup_formula"}),
    "gower2015": ("https://arxiv.org/abs/1506.03296v5", "1506.03296v5", "A", "Sections 2-4", {"4abc_block_projector_framework_needell_tropp_gower"}),
    "yu2026": ("https://arxiv.org/abs/2609.32034v1", "2609.32034v1", "A", "Sections 1-3", {"1c_three_row_cyclic_underrelaxation_witnesses", "5_six_row_tight_frame_rk_over_ck_witness"}),
}

REQUIRED_ANCHOR_IDENTITIES: dict[str, tuple[str, str, str]] = {
    "strohmer2009": ("Strohmer", "Randomized Kaczmarz", "Journal of Fourier Analysis and Applications 15(2):262-278"),
    "needell2010": ("Needell", "noisy linear systems", "BIT Numerical Mathematics 50(2):395-403"),
    "zouzias2013": ("Zouzias", "Randomized Extended Kaczmarz", "SIAM Journal on Matrix Analysis and Applications 34(2):773-793"),
    "needell2014": ("Needell", "block Kaczmarz", "Linear Algebra and its Applications 441:199-221"),
    "agaskar2014": ("Agaskar", "Exact MSE analysis", "2014 IEEE Global Conference on Signal and Information Processing (GlobalSIP)"),
    "wang2015": ("Wang", "Inconsistent Linear Systems", "arXiv preprint arXiv:1502.00190v1"),
    "gower2015": ("Gower", "Randomized Iterative Methods", "SIAM Journal on Matrix Analysis and Applications 36(4):1660-1690"),
    "nutini2016": ("Nutini", "Greedy Kaczmarz", "arXiv preprint arXiv:1612.07838v1"),
    "falt2017": ("Falt", "Generalized Alternating Projections", "arXiv preprint arXiv:1703.10547v1"),
    "haddock2018": ("Haddock", "Motzkin", "arXiv preprint arXiv:1802.03126v2"),
    "bai2018": ("Bai", "Greedy Randomized Kaczmarz", "SIAM Journal on Scientific Computing 40(1):A592-A606"),
    "du2019": ("Du", "Tight upper bounds", "Numerical Linear Algebra with Applications 26(3):e2233"),
    "moorman2020": ("Moorman", "Averaging", "BIT Numerical Mathematics / arXiv:2002.04126v1"),
    "steinerberger2020": ("Steinerberger", "small singular vectors", "SIAM Journal on Matrix Analysis and Applications / arXiv:2006.16978v2"),
    "zhang2021": ("Zhang", "Preconvergence", "arXiv preprint arXiv:2105.04924v1"),
    "entezari2025": ("Entezari", "Lyapunov Exponent", "arXiv preprint arXiv:2503.09469v5"),
    "yu2026": ("Yu", "Classical Kaczmarz", "arXiv preprint arXiv:2609.32034v1"),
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
    check(data["problem_slug"] == "kaczmarz_randomized_greedy_block_exact_frontiers", "problem_slug matches directory")
    check(type(data["problem_title"]) is str and len(data["problem_title"]) > 10, "problem_title non-empty str")
    exact_match_val = data["exact_match"]
    check(type(exact_match_val) is bool, "exact_match strict bool")
    verdict_val = data["verdict"]
    check(type(verdict_val) is str and verdict_val in ("NOVEL", "PARTIAL_OVERLAP", "KNOWN_DUPLICATE", "OPEN_CONJECTURE"), "verdict valid enum")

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

    anchors = data["primary_anchors"]
    check(type(anchors) is list and len(anchors) >= 20, "primary_anchors list of >= 20 entries")
    anchor_work_keys: dict[str, set[str]] = {}
    anchor_arxiv_full_map: dict[str, str] = {}
    anchor_url_map: dict[str, str] = {}
    anchor_meta: dict[str, tuple[str, str, str]] = {}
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
        check(type(anc["year"]) is int and 1930 <= anc["year"] <= 2030, "anchor year valid int")
        check(type(anc["title"]) is str and len(anc["title"]) > 0, "anchor title non-empty str")
        check(type(anc["venue"]) is str and len(anc["venue"]) > 0, "anchor venue non-empty str")
        anchor_meta[aid_norm] = (anc["authors"], anc["title"], anc["venue"])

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
            anc_arxiv_base, anc_arxiv_full = validate_arxiv_id(anc["arxiv_id"], require_version=True)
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
            if anc_arxiv_base is not None and p_u.hostname in ("arxiv.org", "www.arxiv.org"):
                if p_u.path.startswith("/abs/"):
                    url_aid = p_u.path[5:]
                elif p_u.path.startswith("/pdf/"):
                    url_aid = p_u.path[5:]
                    if url_aid.endswith(".pdf"):
                        url_aid = url_aid[:-4]
                else:
                    raise VerificationError("arXiv URL must use /abs/ or /pdf/: " + u_norm)
                url_base, url_full = validate_arxiv_id(url_aid, require_version=True)
                check(url_base == anc_arxiv_base and url_full == anc_arxiv_full, "anchor arXiv URL matches versioned arxiv_id: " + str(aid))
            if anc_doi_norm is not None and p_u.hostname in ("doi.org", "dx.doi.org"):
                check(validate_doi(p_u.path.lstrip("/")) == anc_doi_norm, "anchor DOI URL matches doi: " + str(aid))
            anchor_url_map[aid_norm] = u_norm

        anchor_work_keys[aid_norm] = work_keys
        if anc_arxiv_full is not None:
            anchor_arxiv_full_map[aid_norm] = anc_arxiv_full
        for cite_k in (
            "openalex_citations_verified_2026_12_07",
            "crossref_citations_verified_2026_12_07",
            "opencitations_verified_2026_12_07",
        ):
            if cite_k in anc:
                check(type(anc[cite_k]) is int and anc[cite_k] >= 0, "anchor citation count non-negative int")

    # Verify required anchor IDs + author/title/bibliographic-venue identity binding + trusted URL/version pinning
    for req_id, (auth_tok, title_tok, exp_venue) in REQUIRED_ANCHOR_IDENTITIES.items():
        check(req_id in anchor_meta, "Required anchor present: " + req_id)
        a_str, t_str, v_str = anchor_meta[req_id]
        check(auth_tok in a_str and title_tok in t_str and v_str == exp_venue, "Required anchor author/title/venue identity matches: " + req_id)
    for exp_anc_id, (exp_url, exp_arxiv_full, _, _, _) in EXPECTED_ANCHOR_ATTRIBUTIONS.items():
        check(exp_anc_id in anchor_url_map and anchor_url_map[exp_anc_id] == exp_url, "Mandatory anchor URL matches trusted canonical source: " + exp_anc_id)
        if exp_arxiv_full is not None:
            check(anchor_arxiv_full_map.get(exp_anc_id) == exp_arxiv_full, "Mandatory anchor arxiv_id matches trusted pinned version: " + exp_anc_id)

    ptn = data["per_theorem_novelty"]
    check(type(ptn) is dict and set(ptn.keys()) == EXPECTED_THEOREM_KEYS, "per_theorem_novelty exact 5 theorem slugs")
    allowed_cls = ("NOVEL", "PARTIAL_OVERLAP", "KNOWN_DUPLICATE", "OPEN_CONJECTURE")
    allowed_claim_cls = ("NEW", "PARTIAL_OVERLAP", "KNOWN")
    all_subclaim_keys: set[str] = set()
    for thm_k, entry in ptn.items():  # type: ignore[union-attr]
        check(type(thm_k) is str and len(thm_k) > 0, "theorem novelty key str")
        check(type(entry) is dict and set(entry.keys()) == EXPECTED_PTN_ENTRY_KEYS, "theorem novelty exact keys")
        cls_val = entry.get("classification")
        check(type(cls_val) is str and cls_val in allowed_cls, "theorem classification valid str enum")
        check(type(entry.get("overlap_summary")) is str and len(entry["overlap_summary"]) > 10, "overlap_summary non-empty str")
        check(type(entry.get("novel_contribution")) is str and len(entry["novel_contribution"]) > 10, "novel_contribution non-empty str")
        cv = entry.get("claim_verdicts")
        check(type(cv) is dict and len(cv) >= 2, "claim_verdicts non-empty dict per theorem")
        for ck, cval in cv.items():  # type: ignore[union-attr]
            check(type(ck) is str and len(ck) > 0, "claim key non-empty str")
            check(type(cval) is str and cval in allowed_claim_cls, "claim verdict valid enum")
            all_subclaim_keys.add(ck)

    slog = data["sweep_log"]
    check(type(slog) is list and len(slog) == 5, "sweep_log covers all 5 angles")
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
    check(log_angles == {"A", "B", "C", "D", "E"}, "sweep_log covers A..E")

    for list_k in ("searched_sources", "unresolved_gaps"):
        lst = data[list_k]
        check(type(lst) is list and len(lst) >= 1, list_k + " non-empty list")
        for item in lst:  # type: ignore[union-attr]
            check(type(item) is str and len(item) > 5, list_k + " item non-empty str")

    ev_list = data["evidence"]
    check(type(ev_list) is list and len(ev_list) >= 16, "evidence list >= 16 entries")
    seen_ev_ids: set[str] = set()
    seen_ev_art_keys: set[str] = set()
    seen_linked_anchors: set[str] = set()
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
        p_ev = urlsplit(ev_norm_url)
        # Venue-to-host binding!
        if ven == "A":
            check(p_ev.hostname in ("arxiv.org", "www.arxiv.org"), "Venue A evidence must be hosted on arxiv.org")
        elif ven == "C":
            check(p_ev.hostname == "github.com", "Venue C evidence must be hosted on github.com")
        elif ven == "E":
            check(p_ev.hostname in ("doi.org", "dx.doi.org"), "Venue E evidence must be hosted on doi.org")
        if "anchor_id" in ev:
            anc_ref = ev["anchor_id"]
            check(type(anc_ref) is str and anc_ref in anchor_work_keys, "evidence anchor_id references known anchor")
            check(ev_art_key in anchor_work_keys[anc_ref], "evidence URL matches referenced anchor canonical work key")
            check(anc_ref in EXPECTED_ANCHOR_ATTRIBUTIONS, "evidence anchor_id must be in EXPECTED_ANCHOR_ATTRIBUTIONS")
            seen_linked_anchors.add(anc_ref)
            exp_url, exp_arxiv_full, exp_ven, exp_loc_tok, exp_sc_set = EXPECTED_ANCHOR_ATTRIBUTIONS[anc_ref]
            check(ev_norm_url == exp_url, "evidence URL matches trusted canonical source: " + str(anc_ref))
            check(ven == exp_ven, "evidence venue matches expected venue for anchor: " + str(anc_ref))
            if exp_arxiv_full is not None and p_ev.hostname in ("arxiv.org", "www.arxiv.org"):
                ev_aid = p_ev.path[5:]
                if ev_aid.endswith(".pdf"):
                    ev_aid = ev_aid[:-4]
                _, ev_full = validate_arxiv_id(ev_aid, require_version=True)
                check(ev_full == exp_arxiv_full, "evidence arXiv URL matches trusted pinned version: " + str(anc_ref))
            check(type(ev["source_locator"]) is str and exp_loc_tok in ev["source_locator"], "evidence source_locator matches expected anchor locator")
            check(type(ev["subclaims"]) is list and set(ev["subclaims"]) == exp_sc_set, "evidence subclaims match expected anchor attribution")
        check(type(ev["source_locator"]) is str and len(ev["source_locator"]) > 5, "evidence source_locator non-empty")
        subc = ev["subclaims"]
        check(type(subc) is list and len(subc) >= 1, "evidence subclaims non-empty list")
        for sc in subc:
            check(type(sc) is str and sc in all_subclaim_keys, "evidence subclaim valid: " + str(sc))
        check(type(ev["summary"]) is str and len(ev["summary"]) > 10, "evidence summary non-empty str")
        check(type(ev["notes"]) is str and len(ev["notes"]) > 10, "evidence notes non-empty str")
    check(venues_covered == ac_set, "All completed venues covered in evidence")
    check(seen_linked_anchors == set(EXPECTED_ANCHOR_ATTRIBUTIONS.keys()), "Every mandatory anchor in EXPECTED_ANCHOR_ATTRIBUTIONS has a linked evidence entry")


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    parsed = strict_json_load(raw)
    validate_prior_art_schema(parsed, record_checks=True)
    return parsed  # type: ignore[return-value]


# ============================================================================
# Kaczmarz-Family Exact Rational Primitives (Direct Matrix & Branch Replay)
# ============================================================================

def row_proj_matrix(a: list[Fraction], omega: Fraction = F(1)) -> list[list[Fraction]]:
    """M_i(omega) = I_n - omega * (a a^T) / ||a||_2^2."""
    n = len(a)
    na2 = vnorm2(a)
    if na2 == 0:
        raise VerificationError("Zero row in row_proj_matrix")
    c = qdiv(omega, na2)
    return [[(F(1) if i == j else F(0)) - c * a[i] * a[j] for j in range(n)] for i in range(n)]


def row_proj_vec(x: list[Fraction], a: list[Fraction], rhs: Fraction = F(0), omega: Fraction = F(1)) -> list[Fraction]:
    """Single Kaczmarz projection step x' = x - omega * ((a^T x - rhs)/||a||^2) * a."""
    na2 = vnorm2(a)
    if na2 == 0:
        raise VerificationError("Zero row in row_proj_vec")
    coeff = qdiv(omega * (vdot(a, x) - rhs), na2)
    return [x[j] - coeff * a[j] for j in range(len(x))]


def phi_rk_step(
    A: list[list[Fraction]],
    X: list[list[Fraction]],
    omega: Fraction = F(1),
    probs: list[Fraction] | None = None,
) -> list[list[Fraction]]:
    """Exact super-operator Phi_omega(X) = sum_i p_i M_i(omega)^T X M_i(omega)."""
    m = len(A)
    n = len(A[0])
    if probs is None:
        f2 = mat_frob2(A)
        probs = [qdiv(vnorm2(row), f2) for row in A]
    out = [[F(0) for _ in range(n)] for _ in range(n)]
    for idx in range(m):
        M = row_proj_matrix(A[idx], omega)
        term = matmul(matmul(M, X), M)
        p = probs[idx]
        for i in range(n):
            for j in range(n):
                out[i][j] += p * term[i][j]
    return out


def block_projector(B: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact rational orthogonal projector P_B = B^+ B onto range(B^T), handling full-rank AND rank-deficient blocks!"""
    m = len(B)
    n = len(B[0])
    # Extract maximal linearly independent subset of rows via exact Gaussian elimination over Q
    basis_rows: list[list[Fraction]] = []
    echelon: list[tuple[int, list[Fraction]]] = []
    for row in B:
        cur = [to_f(v) for v in row]
        for piv_col, erow in echelon:
            if cur[piv_col] != 0:
                fac = cur[piv_col]
                cur = [cur[j] - fac * erow[j] for j in range(n)]
        piv = -1
        for j in range(n):
            if cur[j] != 0:
                piv = j
                break
        if piv != -1:
            inv_p = qdiv(F(1), cur[piv])
            erow = [cur[j] * inv_p for j in range(n)]
            echelon.append((piv, erow))
            basis_rows.append(row)
    if len(basis_rows) == 0:
        return [[F(0) for _ in range(n)] for _ in range(n)]
    BT = matT(basis_rows)
    G = matmul(basis_rows, BT)
    Ginv = mat_inv(G)
    return matmul(matmul(BT, Ginv), basis_rows)


def block_proj_vec(x: list[Fraction], B: list[list[Fraction]], b_blk: list[Fraction]) -> list[Fraction]:
    """Direct orthogonal block projection x^+ = x - B^+ (B x - b_blk) for full-row-rank block B."""
    BT = matT(B)
    Ginv = mat_inv(matmul(B, BT))
    res = vsub(matvec(B, x), b_blk)
    return vsub(x, matvec(BT, matvec(Ginv, res)))


def rek_joint_expectation(
    A: list[list[Fraction]],
    x0: list[Fraction],
    x_ls: list[Fraction],
    r_noise: list[Fraction],
    steps: int,
) -> tuple[Fraction, Fraction]:
    """Exact joint second-moment replay of Du (2019) updated-z REK over all (col j, row i) branches."""
    m = len(A)
    n = len(A[0])
    f2 = mat_frob2(A)
    cols = matT(A)
    b = matvec(A, x_ls)
    b_tilde = vadd(b, r_noise)
    # Verify r_noise in ker(A^T) so u_0 = z_0 - r = b_tilde - r = b
    require(matvec(cols, r_noise) == [F(0) for _ in range(n)], "REK noise r in ker(A^T)")
    e0 = vsub(x0, x_ls)
    u0 = vsub(b_tilde, r_noise)
    dim = n + m
    branch_ops: list[tuple[Fraction, list[list[Fraction]]]] = []
    for j in range(n):
        pj = qdiv(vnorm2(cols[j]), f2)
        Qj = row_proj_matrix(cols[j], F(1))
        for i in range(m):
            pi = qdiv(vnorm2(A[i]), f2)
            Pi = row_proj_matrix(A[i], F(1))
            na2 = vnorm2(A[i])
            L = [[F(0) for _ in range(dim)] for _ in range(dim)]
            for r_idx in range(n):
                for c_idx in range(n):
                    L[r_idx][c_idx] = Pi[r_idx][c_idx]
                for c_idx in range(m):
                    L[r_idx][n + c_idx] = -qdiv(A[i][r_idx] * Qj[i][c_idx], na2)
            for r_idx in range(m):
                for c_idx in range(m):
                    L[n + r_idx][n + c_idx] = Qj[r_idx][c_idx]
            branch_ops.append((pj * pi, L))

    w0 = e0 + u0
    S = mat_outer(w0, w0)
    for _ in range(steps):
        S_next = [[F(0) for _ in range(dim)] for _ in range(dim)]
        for prob, L in branch_ops:
            term = matmul(matmul(L, S), matT(L))
            for r_idx in range(dim):
                for c_idx in range(dim):
                    S_next[r_idx][c_idx] += prob * term[r_idx][c_idx]
        S = S_next
    Vk = sum((S[idx][idx] for idx in range(n)), F(0))
    Uk = sum((S[n + idx][n + idx] for idx in range(m)), F(0))
    return (Vk, Uk)


def md_motzkin_step_strict(
    A: list[list[Fraction]],
    x: list[Fraction],
    rhs: list[Fraction] | None = None,
) -> tuple[int, list[Fraction], Fraction]:
    """Single Max-Distance Motzkin step requiring a STRICT unique argmax (no ties)."""
    m = len(A)
    scores: list[tuple[Fraction, int]] = []
    for i in range(m):
        bi = F(0) if rhs is None else rhs[i]
        res = vdot(A[i], x) - bi
        scores.append((qdiv(res * res, vnorm2(A[i])), i))
    scores.sort(key=lambda pair: pair[0], reverse=True)
    if len(scores) >= 2 and scores[0][0] == scores[1][0]:
        raise VerificationError("Tie detected in strict MD-Motzkin step")
    best_i = scores[0][1]
    margin = scores[0][0] - (scores[1][0] if len(scores) >= 2 else F(0))
    bi = F(0) if rhs is None else rhs[best_i]
    x_next = row_proj_vec(x, A[best_i], bi, F(1))
    return (best_i, x_next, margin)


# ============================================================================
# Section 1: Theorem 1 — Exact Finite-(m,n) Contraction Frontiers,
# Multi-Step OR-RK Super-Operator Acceleration, & OR-CK Phase Diagrams
# ============================================================================

def build_equiangular_rational(n: int, t: Fraction) -> tuple[list[list[Fraction]], Fraction]:
    """A = I_n + t 1 1^T has equal row norms and pairwise normalized inner product rho."""
    A = [[(F(1) + t) if i == j else t for j in range(n)] for i in range(n)]
    r2 = F(1) + F(2) * t + F(n) * t * t
    dot_off = F(2) * t + F(n) * t * t
    rho = qdiv(dot_off, r2)
    return (A, rho)


def T_equiangular(n: int, omega: Fraction, rho: Fraction) -> list[list[Fraction]]:
    """Exact 2x2 super-operator T_n(omega, rho) on span{P_+, P_-}."""
    ap = qdiv(F(1) + F(n - 1) * rho, F(n))
    am = qdiv(F(1) - rho, F(n))
    sn = F(n - 1) * am
    w2 = omega * omega
    return [
        [qsq(F(1) - omega * ap), w2 * sn * ap],
        [w2 * ap * am, F(1) - F(2) * omega * am + w2 * sn * am],
    ]


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_contraction_and_relaxation")

    # 1a. Exact 1-step OR-RK identity & LDL^T PSD certification (Strohmer-Vershynin; Entezari-Banerjee)
    test_mats = [
        ([[F(2), F(1)], [F(1), F(2)]], F(1)),
        ([[F(3), F(1)], [F(1), F(3)]], F(4)),
        ([[F(4), F(1), F(1)], [F(1), F(4), F(1)], [F(1), F(1), F(4)]], F(9)),
        ([[F(1), F(0)], [F(0), F(2)], [F(1), F(0)], [F(0), F(2)]], F(2)),
    ]
    omegas = [F(1, 4), F(1, 2), F(3, 4), F(1), F(5, 4), F(3, 2), F(7, 4)]

    for A, smin2 in test_mats:
        n = len(A[0])
        ATA = matmul(matT(A), A)
        f2 = mat_frob2(A)
        ok_s, _, D_s, _ = ldlt_certify_psd(mat_sub(ATA, mat_scale(smin2, mat_eye(n))))
        require(ok_s and (F(0) in D_s), "Exact sigma_min^2 certified by singular PSD ATA - smin2*I")
        for w in omegas:
            Phi_I = phi_rk_step(A, mat_eye(n), w)
            c_w = qdiv(w * (F(2) - w), f2)
            expected_Phi = mat_sub(mat_eye(n), mat_scale(c_w, ATA))
            require(Phi_I == expected_Phi, "Exact 1-step Phi_omega(I) == I - w(2-w)/||A||_F^2 A^T A")
            rho1 = F(1) - c_w * smin2
            slack = mat_sub(mat_scale(rho1, mat_eye(n)), Phi_I)
            ok_psd, _, D_sl, _ = ldlt_certify_psd(slack)
            require(ok_psd and (F(0) in D_sl), "Exact LDL^T PSD & zero-gap attainment for 1-step OR-RK")
            rho1_unit = F(1) - qdiv(smin2, f2)
            require(
                rho1 - rho1_unit == qdiv(qsq(w - F(1)) * smin2, f2),
                "Exact excess over omega=1 equals (w-1)^2 sigma_min^2 / ||A||_F^2",
            )
            if w != F(1):
                require(rho1 > rho1_unit, "1-step OR-RK uniquely minimized at omega=1")

    # 1b(0). Verify ROTATED non-symmetric realization A_rot = [[1,0], [3/5, 4/5]] uses P_+ = (A^T 1)(A^T 1)^T / ||A^T 1||^2 (F1)!
    A_rot = [[F(1), F(0)], [F(3, 5), F(4, 5)]]
    rho_rot = F(3, 5)
    u_plus = matvec(matT(A_rot), [F(1), F(1)])
    P_plus_rot = mat_scale(qdiv(F(1), vnorm2(u_plus)), mat_outer(u_plus, u_plus))
    P_minus_rot = mat_sub(mat_eye(2), P_plus_rot)
    # Confirm old fixed (1/2) 1 1^T fails invariance on A_rot while P_+ = span(A^T 1) succeeds!
    Phi_rot_I = phi_rk_step(A_rot, mat_eye(2), F(1))
    require(Phi_rot_I[0][0] == F(8, 25) and Phi_rot_I[1][1] == F(17, 25), "Rotated frame Phi_1(I) has unequal diagonals (8/25, 17/25)")
    for w_rot in [F(3, 4), F(1), F(6, 5)]:
        T_rot = T_equiangular(2, w_rot, rho_rot)
        Qp_r = phi_rk_step(A_rot, P_plus_rot, w_rot)
        Qm_r = phi_rk_step(A_rot, P_minus_rot, w_rot)
        require(Qp_r == mat_add(mat_scale(T_rot[0][0], P_plus_rot), mat_scale(T_rot[1][0], P_minus_rot)), "Rotated P_+ invariant with exact T_2")
        require(Qm_r == mat_add(mat_scale(T_rot[0][1], P_plus_rot), mat_scale(T_rot[1][1], P_minus_rot)), "Rotated P_- invariant with exact T_2")

    # 1b. Exact n-dim equi-angular super-operator T_n(omega, rho), exact cone/derivative/Perron identities, & multi-step k>=2 acceleration (F2)!
    for n, t_vals in [
        (2, [F(1, 3), F(1, 2), F(1), F(2)]),
        (3, [F(1, 3), F(1, 2), F(1)]),
        (4, [F(1, 4), F(1, 2)]),
    ]:
        P_plus = [[qdiv(F(1), F(n)) for _ in range(n)] for _ in range(n)]
        P_minus = mat_sub(mat_eye(n), P_plus)
        for t in t_vals:
            A, rho = build_equiangular_rational(n, t)
            a_val = qdiv(F(1) + F(n - 1) * rho, F(n))
            b_val = qdiv(F(1) - rho, F(n))
            s_val = F(n - 1) * b_val
            for w in [F(3, 4), F(1), F(6, 5), F(5, 4)]:
                Tn = T_equiangular(n, w, rho)
                Qp = phi_rk_step(A, P_plus, w)
                Qm = phi_rk_step(A, P_minus, w)
                require(Qp == mat_add(mat_scale(Tn[0][0], P_plus), mat_scale(Tn[1][0], P_minus)), "Exact Phi_w(P_+) matches T_n(w, rho) col 0")
                require(Qm == mat_add(mat_scale(Tn[0][1], P_plus), mat_scale(Tn[1][1], P_minus)), "Exact Phi_w(P_-) matches T_n(w, rho) col 1")

            # Verify exact algebraic cone-invariance, derivative T'(1), and W-self-adjoint Perron identities!
            T1 = T_equiangular(n, F(1), rho)
            Tp1 = [
                [F(-2) * a_val * s_val, F(2) * a_val * s_val],
                [F(2) * a_val * b_val, F(-2) * a_val * b_val],
            ]
            c_n_rho = qdiv(F(n - 2) * (F(1) - rho) + rho + F(n - 1) * rho * rho, F(n))
            require(c_n_rho > F(0), "Cone margin c_n(rho) > 0")
            require(T1[0][0] + F(n - 1) * T1[1][0] == F(1) - a_val, "Cone identity T11 + (n-1)T21 == 1 - a")
            require(T1[0][1] + F(n - 1) * T1[1][1] == F(n - 1) * (F(1) - b_val), "Cone identity T12 + (n-1)T22 == (n-1)(1 - b)")
            require(T1[1][1] - F(n - 1) * T1[1][0] == c_n_rho, "Cone identity T22 - (n-1)T21 == c_n(rho)")
            require(T1[0][1] == F(n - 1) * T1[1][0], "W-symmetry T12 == (n-1) T21")
            require(F(n - 1) * Tp1[1][0] == F(2) * a_val * s_val and F(n - 1) * Tp1[1][1] == F(-2) * a_val * s_val, "W * T'(1) == 2*a*s * [[-1,1],[1,-1]]")

            # Exact product-rule derivative d/dw T_n(w, rho)^k (1,1)^T |_{w=1} for k = 2, 3, 4, 5!
            x_hist = [[F(1), F(1)]]
            for _ in range(5):
                x_hist.append(matvec(T1, x_hist[-1]))
                require(x_hist[-1][1] > x_hist[-1][0] and x_hist[-1][0] > F(0), "Strict iterate ordering x_-^(j) > x_+^(j) > 0")
            deriv_cur = [F(0), F(0)]
            for k_hor in range(1, 6):
                # D_k = T1 * D_{k-1} + Tp1 * x^{(k-1)}
                deriv_cur = vadd(matvec(T1, deriv_cur), matvec(Tp1, x_hist[k_hor - 1]))
                if k_hor == 1:
                    require(deriv_cur == [F(0), F(0)], "k=1 exact derivative vanishes identically at w=1")
                else:
                    require(deriv_cur[1] < F(0) and deriv_cur[0] + F(n - 1) * deriv_cur[1] <= F(0), "k>=2 exact derivative lies in cone C with y_- < 0")
                if k_hor == 2:
                    deriv_exact = qdiv(-F(2) * rho * (F(1) - rho) * (F(1) + F(n - 1) * rho), F(n * n))
                    require(deriv_cur[1] == deriv_exact, "k=2 exact product-rule derivative matches closed form")

            # Direct multi-step k = 2, 3, 4 over-relaxation beats w = 1 at w = 105/100!
            w_over = F(21, 20)
            To = T_equiangular(n, w_over, rho)
            vo = [F(1), F(1)]
            for k_hor in range(1, 5):
                vo = matvec(To, vo)
                if k_hor >= 2:
                    rho_o = vo[1] if vo[1] >= vo[0] else vo[0]
                    require(rho_o < x_hist[k_hor][1], "Direct k-step OR-RK at w=21/20 beats w=1 for k=" + str(k_hor))

            # Full-matrix 2-step LDL^T check at w = 11/10
            w_o2 = F(11, 10)
            Phi2_w1 = phi_rk_step(A, phi_rk_step(A, mat_eye(n), F(1)), F(1))
            Phi2_wo = phi_rk_step(A, phi_rk_step(A, mat_eye(n), w_o2), w_o2)
            vo2 = matvec(T_equiangular(n, w_o2, rho), matvec(T_equiangular(n, w_o2, rho), [F(1), F(1)]))
            rho2_wo = vo2[1] if vo2[1] >= vo2[0] else vo2[0]
            require(rho2_wo < x_hist[2][1], "Direct 2-step OR-RK at w=11/10 strictly beats w=1")
            ok_o, _, _, _ = ldlt_certify_psd(mat_sub(mat_scale(rho2_wo, mat_eye(n)), Phi2_wo))
            require(ok_o, "LDL^T certifies Phi2(w=11/10) <= rho2_wo I_n")
            ok_gap, _, _, _ = ldlt_certify_psd(mat_sub(mat_scale(x_hist[2][1], mat_eye(n)), Phi2_w1))
            require(ok_gap, "LDL^T certifies Phi2(w=1) <= rho2_w1 I_n")

            if n == 2:
                Phi_k = mat_eye(2)
                sv1 = qdiv(F(1) + rho, F(2))
                step_ratio = qdiv(F(1) + rho * rho, F(2))
                for k in range(1, 6):
                    Phi_k = phi_rk_step(A, Phi_k, F(1))
                    exact_k = sv1 * qpow(step_ratio, k - 1)
                    em = [F(1), F(-1)]
                    require(qdiv(vdot(em, matvec(Phi_k, em)), vnorm2(em)) == exact_k, "Exact n=2 k-step RK contraction")
                    ok_k, _, D_k, _ = ldlt_certify_psd(mat_sub(mat_scale(exact_k, mat_eye(2)), Phi_k))
                    require(ok_k and (F(0) in D_k), "LDL^T certifies exact k-step RK")
                    if k >= 2:
                        require(exact_k < qpow(sv1, k), "Iterated 1-step SV bound strictly loose for k >= 2")

    # Headline witness: n=2, rho=1/2 -> k=1 w=6/5 loses (19/25 > 3/4), k=2 w=6/5 wins (56/125 < 15/32)
    T_half_1 = T_equiangular(2, F(1), F(1, 2))
    T_half_65 = T_equiangular(2, F(6, 5), F(1, 2))
    require(matvec(T_half_1, [F(1), F(1)])[1] == F(3, 4), "n=2, rho=1/2, k=1, w=1 exact 3/4")
    require(matvec(T_half_65, [F(1), F(1)])[1] == F(19, 25), "n=2, rho=1/2, k=1, w=6/5 exact 19/25 > 3/4")
    require(matvec(T_half_1, matvec(T_half_1, [F(1), F(1)]))[1] == F(15, 32), "n=2, rho=1/2, k=2, w=1 exact 15/32")
    require(matvec(T_half_65, matvec(T_half_65, [F(1), F(1)]))[1] == F(56, 125), "n=2, rho=1/2, k=2, w=6/5 exact 56/125")
    require(F(56, 125) < F(15, 32), "Exact 2-step OR-RK witness: 56/125 < 15/32")

    # 1c. Cyclic OR-Kaczmarz phase diagram (2-row Falt-Giselsson + 3-row under-relaxation witnesses)
    pyth_2row = [
        ([[F(2), F(1)], [F(1), F(2)]], F(4, 5), F(3, 5)),
        ([[F(3), F(1)], [F(1), F(3)]], F(3, 5), F(4, 5)),
        ([[F(5), F(1)], [F(1), F(5)]], F(5, 13), F(12, 13)),
        ([[F(3), F(2)], [F(2), F(3)]], F(12, 13), F(5, 13)),
    ]
    for A2, rho, s_perp in pyth_2row:
        require(rho * rho + s_perp * s_perp == F(1), "Pythagorean identity rho^2 + s_perp^2 == 1")
        w_star = qdiv(F(2), F(1) + s_perp)
        sr_star = w_star - F(1)
        require(w_star > F(1) and w_star < F(2), "Critical over-relaxation omega_star in (1, 2)")
        for w in [F(4, 5), F(1), w_star, qdiv(w_star + F(2), F(2))]:
            MC = matmul(row_proj_matrix(A2[1], w), row_proj_matrix(A2[0], w))
            tr = mat_trace(MC)
            det = mat_det2(MC)
            require(det == qsq(F(1) - w), "Exact det(M_C(w)) == (1 - w)^2")
            require(tr == F(2) - F(2) * w + w * w * rho * rho, "Exact tr(M_C(w))")
            disc = tr * tr - F(4) * det
            require(disc == w * w * rho * rho * (F(4) * (F(1) - w) + w * w * rho * rho), "Exact factored discriminant")
            if w == w_star:
                require(disc == F(0) and qdiv(tr, F(2)) == sr_star and sr_star < rho * rho, "Repeated root at omega_star beats rho^2")
            elif w > w_star:
                require(disc < F(0) and det == qsq(w - F(1)) and det > qsq(sr_star), "Complex conjugate regime worsens for w > omega_star")
            elif w < F(1):
                require(qsq(rho * rho) - tr * rho * rho + det < F(0), "Under-relaxation w < 1 hurts 2-row cyclic")

    w_star_q3 = QQuad(3, 8, -4)
    sr_star_q3 = w_star_q3 - QQuad(3, 1, 0)
    disc_q3 = (QQuad(3, 4, 0) * (QQuad(3, 1, 0) - w_star_q3)) + w_star_q3 * w_star_q3 * QQuad(3, F(1, 4), 0)
    require(disc_q3 == QQuad(3, 0, 0) and sr_star_q3 < QQuad(3, F(1, 4), 0), "Exact Q(sqrt(3)) critical over-relaxation at rho=1/2")

    mb_w0 = QQuad(6, -4, 2)
    require(mb_w0 > QQuad(6, 0, 0) and mb_w0 < QQuad(6, 1, 0), "Mercedes-Benz zero-trace w0 in (0, 1)")
    mb_tr_w0 = QQuad(6, 2, 0) - QQuad(6, 3, 0) * mb_w0 + QQuad(6, F(3, 4), 0) * mb_w0.pow_int(2) + QQuad(6, F(1, 8), 0) * mb_w0.pow_int(3)
    require(mb_tr_w0 == QQuad(6, 0, 0) and (QQuad(6, 1, 0) - mb_w0).pow_int(3) < QQuad(6, F(1, 64), 0), "Exact Q(sqrt(6)) Mercedes-Benz under-relaxation")
    for w_mb in [F(4, 5), F(8, 9), F(9, 10), F(11, 12)]:
        tr_mb = F(2) - F(3) * w_mb + F(3, 4) * qsq(w_mb) + F(1, 8) * qpow(w_mb, 3)
        det_mb = qpow(F(1) - w_mb, 3)
        require(qsq(tr_mb) - F(4) * det_mb < F(0) and det_mb < F(1, 64), "Mercedes-Benz under-relaxed sr^2 < 1/64")
    require(qdiv(F(1, 64), qpow(F(1, 12), 3)) == F(27), "Exact 27x sr^2 speedup on Mercedes-Benz at w=11/12")

    A3_rat = [[F(1), F(0)], [F(3, 5), F(4, 5)], [F(-3, 5), F(4, 5)]]
    for r in A3_rat:
        require(vnorm2(r) == F(1), "Rational 3-row frame unit rows")
    MC3_w1 = matmul(row_proj_matrix(A3_rat[2], F(1)), matmul(row_proj_matrix(A3_rat[1], F(1)), row_proj_matrix(A3_rat[0], F(1))))
    require(mat_det2(MC3_w1) == F(0) and qsq(mat_trace(MC3_w1)) == F(3969, 390625), "Exact rational 3-row sr^2(w=1)")
    G3_w1 = matmul(matT(MC3_w1), MC3_w1)
    n2sq_w1 = mat_trace(G3_w1)
    require(mat_det2(G3_w1) == F(0), "G3(1) rank 1")
    for w_u in [F(4, 5), F(5, 6), F(8, 9), F(11, 12)]:
        MC3_wu = matmul(row_proj_matrix(A3_rat[2], w_u), matmul(row_proj_matrix(A3_rat[1], w_u), row_proj_matrix(A3_rat[0], w_u)))
        tr_u = mat_trace(MC3_wu)
        det_u = mat_det2(MC3_wu)
        require(det_u == qpow(F(1) - w_u, 3) and qsq(tr_u) - F(4) * det_u < F(0) and det_u < F(3969, 390625), "Under-relaxation beats w=1 on rational 3-row frame")
    MC3_56 = matmul(row_proj_matrix(A3_rat[2], F(5, 6)), matmul(row_proj_matrix(A3_rat[1], F(5, 6)), row_proj_matrix(A3_rat[0], F(5, 6))))
    ok_norm_u, _, D_nu, _ = ldlt_certify_psd(mat_sub(mat_scale(n2sq_w1, mat_eye(2)), matmul(matT(MC3_56), MC3_56)))
    require(ok_norm_u and D_nu[0] > F(0) and D_nu[1] > F(0), "Under-relaxation w=5/6 strictly beats w=1 in 1-epoch norm")
    MC3_over = matmul(row_proj_matrix(A3_rat[2], F(11, 10)), matmul(row_proj_matrix(A3_rat[1], F(11, 10)), row_proj_matrix(A3_rat[0], F(11, 10))))
    require(qsq(F(-63, 625)) - mat_trace(MC3_over) * F(-63, 625) + mat_det2(MC3_over) < F(0), "Over-relaxation w=11/10 hurts on rational 3-row frame")


# ============================================================================
# Section 2: Theorem 2 — Inconsistent Horizon, Stationary Mean Bias &
# Covariance, and REK Exact 2x2 Rational LDL^T Zero-Horizon Certificate
# ============================================================================

def solve_stationary_cov_2x2(
    A: list[list[Fraction]],
    r: list[Fraction],
    omega: Fraction,
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Solve Sigma - Phi_omega(Sigma) = Sigma_noise exactly over Q for n=2 symmetric Sigma; return (Sigma, Sigma_noise)."""
    f2 = mat_frob2(A)
    basis = [
        [[F(1), F(0)], [F(0), F(0)]],
        [[F(0), F(1)], [F(1), F(0)]],
        [[F(0), F(0)], [F(0), F(1)]],
    ]
    L_cols: list[list[Fraction]] = []
    for E in basis:
        D = mat_sub(E, phi_rk_step(A, E, omega))
        L_cols.append([D[0][0], D[0][1], D[1][1]])
    L_mat = [[L_cols[j][i] for j in range(3)] for i in range(3)]
    S_noise = [[F(0), F(0)], [F(0), F(0)]]
    for i in range(len(A)):
        ai = A[i]
        coeff = qdiv(omega * omega * r[i] * r[i], f2 * vnorm2(ai))
        S_noise = mat_add(S_noise, mat_scale(coeff, mat_outer(ai, ai)))
    rhs = [S_noise[0][0], S_noise[0][1], S_noise[1][1]]
    sol = mat_solve(L_mat, rhs)
    Sigma = [[sol[0], sol[1]], [sol[1], sol[2]]]
    require(mat_sub(Sigma, phi_rk_step(A, Sigma, omega)) == S_noise, "Exact stationary covariance linear equation verified")
    return (Sigma, S_noise)


def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_inconsistent_bias_and_rek")

    # 2a. Row-Norm RK unbiased vs Uniform RK generically biased (+ accidental unequal-norm zero-bias cancellation witness!)
    for alpha in [F(2), F(3), F(5), F(7, 2), F(10)]:
        A1 = [[F(1)], [alpha]]
        r1 = [alpha, F(-1)]
        require(matvec(matT(A1), r1) == [F(0)], "r1 orthogonal to range(A1)")
        f2 = mat_frob2(A1)
        for w in [F(1, 5), F(1, 2), F(1), F(3, 2)]:
            W_rn = mat_diag([qdiv(F(1), f2), qdiv(F(1), f2)])
            mu_rn = qdiv(matvec(matT(A1), matvec(W_rn, r1))[0], matmul(matmul(matT(A1), W_rn), A1)[0][0])
            require(mu_rn == F(0), "Row-Norm OR-RK has identically zero stationary mean bias")
            W_unif = mat_diag([F(1, 2), qdiv(F(1, 2), alpha * alpha)])
            A_W_u_A = matmul(matmul(matT(A1), W_unif), A1)[0][0]
            A_W_u_r = matvec(matT(A1), matvec(W_unif, r1))[0]
            mu_unif = qdiv(A_W_u_r, A_W_u_A)
            require(mu_unif == qdiv(alpha * alpha - F(1), F(2) * alpha) and mu_unif > F(0), "Uniform RK exact nonzero stationary bias")
            require((F(1) - w * A_W_u_A) * mu_unif + w * A_W_u_r == mu_unif, "Stationary bias is exact fixed point for all omega in (0,2)")

    # Accidental zero uniform-RK bias on unequal-row-norm system A=(1,2,3)^T, r=(5,-16,9)^T (F4)!
    A_canc = [[F(1)], [F(2)], [F(3)]]
    r_canc = [F(5), F(-16), F(9)]
    require(matvec(matT(A_canc), r_canc) == [F(0)], "Accidental cancellation r_canc in ker(A^T)")
    W_canc = mat_diag([qdiv(F(1, 3), vnorm2(row)) for row in A_canc])
    require(matvec(matT(A_canc), matvec(W_canc, r_canc)) == [F(0)], "Unequal row norms can accidentally give zero uniform-RK bias")

    # 2D unequal-row-norm witness
    A_2d_u = [[F(1), F(0)], [F(0), F(1)], [F(2), F(4)]]
    r_2d_u = [F(-2), F(-4), F(1)]
    require(matvec(matT(A_2d_u), r_2d_u) == [F(0), F(0)], "2D noise orthogonal to range(A)")
    W_2d_u = mat_diag([qdiv(F(1, 3), vnorm2(row)) for row in A_2d_u])
    bias_2d = mat_solve(matmul(matmul(matT(A_2d_u), W_2d_u), A_2d_u), matvec(matT(A_2d_u), matvec(W_2d_u, r_2d_u)))
    require(bias_2d != [F(0), F(0)], "2D Uniform RK has strictly nonzero stationary bias vector")

    # 2b. Relaxation-scaled Needell horizon, universal trace invariant, tight-frame zero-gap, & minimum-mode noise counterexample (F3)!
    A_tf = [[F(1), F(0)], [F(0), F(1)], [F(1), F(0)], [F(0), F(1)]]
    ATA_tf = matmul(matT(A_tf), A_tf)
    require(ATA_tf == mat_scale(F(2), mat_eye(2)), "Tight frame A_tf^T A_tf == 2 I_2")
    for r_tf in [[F(1), F(1), F(-1), F(-1)], [F(2), F(1), F(-2), F(-1)], [F(3), F(-2), F(-3), F(2)]]:
        require(matvec(matT(A_tf), r_tf) == [F(0), F(0)], "Noise r_tf orthogonal to A_tf")
        rn2 = vnorm2(r_tf)
        for w in [F(1, 5), F(1, 2), F(1), F(4, 3), F(3, 2)]:
            Sigma, _ = solve_stationary_cov_2x2(A_tf, r_tf, w)
            ok_s, _, _, _ = ldlt_certify_psd(Sigma)
            require(ok_s, "Stationary covariance Sigma_inf is PSD")
            needell_scale = qdiv(w, F(2) - w)
            require(mat_trace(matmul(ATA_tf, Sigma)) == needell_scale * rn2, "Universal trace invariant tr(A^T A Sigma_inf) == (w/(2-w)) ||r||^2")
            require(mat_trace(Sigma) == needell_scale * qdiv(rn2, F(2)), "ZERO-GAP attainment of Needell horizon on tight frame")
            e0 = [F(3), F(-2)]
            f2_tf = mat_frob2(A_tf)
            exp_e1_sq = sum(
                (qdiv(vnorm2(A_tf[idx]), f2_tf) * vnorm2(row_proj_vec(e0, A_tf[idx], r_tf[idx], w)) for idx in range(len(A_tf))),
                F(0),
            )
            formula_e1 = vdot(e0, matvec(mat_sub(mat_eye(2), mat_scale(qdiv(w * (F(2) - w), f2_tf), ATA_tf)), e0)) + qdiv(w * w * rn2, f2_tf)
            require(exp_e1_sq == formula_e1, "Exact 1-step noisy OR-RK squared error recursion holds identically")

    # Non-tight anisotropic decoupled frame (rows axis-aligned so Phi_w preserves eigenspaces)
    A_aniso = [[F(1), F(0)], [F(0), F(2)], [F(1), F(0)], [F(0), F(2)]]
    ATA_aniso = matmul(matT(A_aniso), A_aniso)
    require(ATA_aniso == mat_diag([F(2), F(8)]), "Anisotropic frame A^T A == diag(2, 8)")
    r_min = [F(1), F(0), F(-1), F(0)]
    r_max = [F(0), F(1), F(0), F(-1)]
    for w in [F(1, 2), F(1), F(3, 2)]:
        sc = qdiv(w, F(2) - w)
        S_min, _ = solve_stationary_cov_2x2(A_aniso, r_min, w)
        S_max, _ = solve_stationary_cov_2x2(A_aniso, r_max, w)
        require(mat_trace(matmul(ATA_aniso, S_min)) == sc * vnorm2(r_min) and mat_trace(S_min) == sc * qdiv(vnorm2(r_min), F(2)), "Decoupled min-mode attains Needell horizon")
        require(mat_trace(matmul(ATA_aniso, S_max)) == sc * vnorm2(r_max) and mat_trace(S_max) == sc * qdiv(vnorm2(r_max), F(8)), "Max-mode is 4x below Needell horizon")

    # F3 Counterexample: Sigma_noise lies ONLY in sigma_min-eigenspace, yet row coupling drops horizon 7/16 < 1/2!
    A_coup = [[F(1), F(0)], [F(1), F(0)], [F(1), F(2)], [F(1), F(-2)]]
    r_coup = [F(1), F(-1), F(0), F(0)]
    require(matmul(matT(A_coup), A_coup) == mat_diag([F(4), F(8)]), "Coupled frame A^T A == diag(4, 8)")
    require(matvec(matT(A_coup), r_coup) == [F(0), F(0)], "r_coup in ker(A^T)")
    S_coup, S_noise_coup = solve_stationary_cov_2x2(A_coup, r_coup, F(1))
    require(S_noise_coup == mat_diag([F(1, 6), F(0)]), "Noise injection Sigma_noise = diag(1/6, 0) lies purely in sigma_min eigenspace")
    require(S_coup == mat_diag([F(3, 8), F(1, 16)]), "Row coupling yields Sigma_inf = diag(3/8, 1/16)")
    require(mat_trace(S_coup) == F(7, 16) and F(7, 16) < F(1, 2), "Strict gap 7/16 < 1/2 = H_Needell despite min-mode noise injection")
    require(mat_trace(matmul(mat_diag([F(4), F(8)]), S_coup)) == vnorm2(r_coup), "Universal trace identity still holds on coupled counterexample")

    # 2c. Du (2019) updated-z REK: LDL^T certificates, n=1 boundary (gamma=0), & exact joint branch replay!
    for A_cur, smin2 in [(A_tf, F(2)), (A_aniso, F(2))]:
        n_c = len(A_cur[0])
        f2_c = mat_frob2(A_cur)
        gamma = F(1) - qdiv(smin2, f2_c)
        ATA_c = matmul(matT(A_cur), A_cur)
        row_op = mat_sub(mat_eye(n_c), mat_scale(qdiv(F(1), f2_c), ATA_c))
        ok_r, _, D_r, _ = ldlt_certify_psd(mat_sub(mat_scale(gamma, mat_eye(n_c)), row_op))
        require(ok_r and (F(0) in D_r), "LDL^T certifies REK row contraction <= gamma I_n")
        col_range_cert = mat_sub(mat_scale(qdiv(F(1), f2_c), matmul(ATA_c, ATA_c)), mat_scale(qdiv(smin2, f2_c), ATA_c))
        ok_col, _, D_col, _ = ldlt_certify_psd(col_range_cert)
        require(ok_col and (F(0) in D_col), "LDL^T certifies REK column contraction on range(A) <= gamma")
        rho_lyap = qdiv(gamma + F(1), F(2))
        c_lyap = qdiv(gamma, (rho_lyap - gamma) * f2_c)
        require(qdiv(gamma, f2_c) + c_lyap * gamma == c_lyap * rho_lyap and gamma < rho_lyap < F(1), "Exact REK Lyapunov weight identity")

    # n = 1 boundary check (gamma = 0 => 1-step exact convergence V_1 = U_1 = 0!) (F4)
    A_n1 = [[F(1)], [F(2)]]
    V1_n1, U1_n1 = rek_joint_expectation(A_n1, [F(7)], [F(3)], [F(2), F(-1)], 1)
    require(V1_n1 == F(0) and U1_n1 == F(0), "n=1 REK boundary (gamma=0) converges in 1 step identically")

    # Exact 6x6 joint branch replay on A_tf up to k = 6 verifying zero-gap Jordan-block law
    x_ls = [F(2), F(1)]
    b_tf = matvec(A_tf, x_ls)
    r_tf = [F(3), F(-1), F(-3), F(1)]
    x0_tf = [F(5), F(-2)]
    e0_sq = vnorm2(vsub(x0_tf, x_ls))
    u0_sq = vnorm2(b_tf)
    for k in range(0, 7):
        Vk, Uk = rek_joint_expectation(A_tf, x0_tf, x_ls, r_tf, k)
        gamma_k = qpow(F(1, 2), k)
        require(Uk == gamma_k * u0_sq, "Exact joint REK U_k == (1/2)^k ||b||^2")
        require(Vk == gamma_k * (e0_sq + qdiv(F(k) * u0_sq, F(4))), "ZERO-GAP exact joint REK Jordan-block attainment")


# ============================================================================
# Section 3: Theorem 3 — Exact Greedy / Motzkin / GRK vs RK Phase Diagram,
# Geometric-Mean Row-Norm Reversal Boundary, & Multi-Step Greedy Trapping
# ============================================================================

def grk_expected_decrease(A: list[list[Fraction]], e: list[Fraction]) -> Fraction:
    """Exact 1-step expected squared error decrease of Bai-Wu (2018) GRK."""
    m = len(A)
    f2 = mat_frob2(A)
    r = [vdot(A[i], e) for i in range(m)]
    r2_sum = F(0)
    norm_r2 = []
    for i in range(m):
        ri2 = r[i] * r[i]
        r2_sum += ri2
        norm_r2.append(qdiv(ri2, vnorm2(A[i])))
    max_nr2 = max(norm_r2)
    thresh = qdiv(max_nr2 + qdiv(r2_sum, f2), F(2))
    active = [i for i in range(m) if norm_r2[i] >= thresh]
    require(len(active) >= 1, "GRK active set U_k is always non-empty")
    denom = F(0)
    num = F(0)
    for i in active:
        ri2 = r[i] * r[i]
        denom += ri2
        num += ri2 * norm_r2[i]
    return qdiv(num, denom)


def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_greedy_motzkin_grk_trapping")

    # 3a. Universal 1-step dominance chain: MD >= GRK >= (MD + RN-RK)/2 >= RN-RK
    test_systems = [
        ([[F(1), F(0)], [F(0), F(3)]], [[F(1), F(1)], [F(3), F(1)], [F(1), F(5)], [F(4), F(-2)]]),
        ([[F(2), F(1)], [F(1), F(5)], [F(3), F(-2)]], [[F(1), F(0)], [F(0), F(1)], [F(2), F(-3)], [F(5), F(7)]]),
        ([[F(1), F(0), F(0)], [F(0), F(2), F(0)], [F(0), F(0), F(6)]], [[F(1), F(1), F(1)], [F(6), F(3), F(1)], [F(2), F(-5), F(3)]]),
    ]
    for A, vecs in test_systems:
        f2 = mat_frob2(A)
        for e in vecs:
            r = [vdot(row, e) for row in A]
            d_md = max(qdiv(r[i] * r[i], vnorm2(A[i])) for i in range(len(A)))
            d_rk = qdiv(vnorm2(r), f2)
            d_grk = grk_expected_decrease(A, e)
            require(d_md >= d_grk and d_grk >= qdiv(d_md + d_rk, F(2)) and d_grk >= d_rk, "Universal 1-step MD >= GRK >= midpoint >= RN-RK")

    # 3b. Exact diagonal contraction frontier, 2x2 GRK == 1/2, 4x4 GRK counterexample 7400/9553 > 3/4 (F5), & geometric-mean reversal
    for d1, d2 in [(F(1), F(2)), (F(1), F(5)), (F(2), F(7)), (F(3), F(10))]:
        g_rn = qdiv(qsq(d1), qsq(d1) + qsq(d2))
        g_mr = qdiv(qdiv(F(1), qsq(d2)), qdiv(F(1), qsq(d1)) + qdiv(F(1), qsq(d2)))
        require(g_rn == g_mr, "n=2 exact tie between MR-Motzkin and RN-RK")
        A2d = mat_diag([d1, d2])
        for e_test in [[F(1), F(1)], [F(3), F(2)], [F(1), F(4)], [F(5), F(-2)]]:
            dec2 = grk_expected_decrease(A2d, e_test)
            max_e2 = max(qsq(e_test[0]), qsq(e_test[1]))
            require(dec2 == max_e2 and F(1) - qdiv(dec2, vnorm2(e_test)) <= F(1, 2), "2x2 diagonal GRK selects max-distance row => worst-case == 1/2")

    # F5 Counterexample: D = diag(1, 1, 10, 100), e = (1, 1, 3/4, 0) => GRK contraction == 7400/9553 > 3/4!
    D4 = mat_diag([F(1), F(1), F(10), F(100)])
    e_grk_ce = [F(1), F(1), F(3, 4), F(0)]
    dec_ce = grk_expected_decrease(D4, e_grk_ce)
    rho_ce = F(1) - qdiv(dec_ce, vnorm2(e_grk_ce))
    require(rho_ce == F(7400, 9553) and rho_ce > F(3, 4), "4x4 diagonal GRK counterexample: 7400/9553 > 3/4 (balanced vector misses worst case)")

    for d2, relation in [(F(2), "RK_WINS"), (F(3), "EXACT_TIE"), (F(4), "MR_WINS"), (F(6), "MR_WINS")]:
        ds = [F(1), d2, F(9)]
        A_d = mat_diag(ds)
        sum_d2 = sum((qsq(d) for d in ds), F(0))
        sum_inv = sum((qdiv(F(1), qsq(d)) for d in ds), F(0))
        rho_md = F(2, 3)
        rho_rn = F(1) - qdiv(qsq(ds[0]), sum_d2)
        rho_mr = F(1) - qdiv(qdiv(F(1), qsq(ds[2])), sum_inv)
        Phi_d = phi_rk_step(A_d, mat_eye(3), F(1))
        ok_rn, _, D_rn, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_rn, mat_eye(3)), Phi_d))
        require(ok_rn and (F(0) in D_rn), "LDL^T certifies RN-RK 1-step worst-case contraction")
        e_mr = [qdiv(F(1), d) for d in ds]
        require(qdiv(vnorm2(row_proj_vec(e_mr, A_d[2], F(0), F(1))), vnorm2(e_mr)) == rho_mr, "MR-Motzkin worst-case under worst-case tie-breaking")
        eps = F(1, 10000)
        e_pert = [qdiv(F(1), ds[0]), qdiv(F(1), ds[1]), qdiv(F(1) + eps, ds[2])]
        res_pert = [qabs(vdot(A_d[i], e_pert)) for i in range(3)]
        require(res_pert[2] > res_pert[0] and res_pert[2] > res_pert[1], "Tie-free perturbation selects heaviest row")
        boundary_val = qsq(d2) - qdiv(qsq(ds[0]) * qsq(ds[2]), qsq(d2))
        if relation == "RK_WINS":
            require(boundary_val < F(0) and rho_rn < rho_mr, "d2 < sqrt(d1 d3): RN-RK beats MR-Motzkin")
        elif relation == "EXACT_TIE":
            require(boundary_val == F(0) and rho_rn == rho_mr, "d2 == sqrt(d1 d3): exact tie")
        else:
            require(boundary_val > F(0) and rho_mr < rho_rn, "d2 > sqrt(d1 d3): MR-Motzkin beats RN-RK")
        require(rho_md < rho_rn and rho_md < rho_mr, "MD-Motzkin beats RN-RK and MR-Motzkin")
        require(F(1) - qdiv(grk_expected_decrease(A_d, [F(1), F(1), F(1)]), F(3)) == F(2, 3), "GRK on balanced vector == 1 - 1/n")

    for n_sc in [3, 5, 8, 12]:
        for R in [F(10), F(50)]:
            g_rn_h = qdiv(F(1), F(n_sc - 1) + qsq(R))
            g_mr_h = qdiv(F(1), F(n_sc - 1) * qsq(R) + F(1))
            ratio_h = qdiv(g_rn_h, g_mr_h)
            require(ratio_h == qdiv(F(n_sc - 1) * qsq(R) + F(1), F(n_sc - 1) + qsq(R)), "Exact heavy-outlier ratio")
            require(F(n_sc - 1) - ratio_h == qdiv(F(n_sc * (n_sc - 2)), qsq(R) + F(n_sc - 1)), "Exact gap to n-1")
            g_rn_l = qdiv(F(1), F(1) + F(n_sc - 1) * qsq(R))
            g_mr_l = qdiv(F(1), qsq(R) + F(n_sc - 1))
            require(qdiv(g_mr_l, g_rn_l) == ratio_h and ratio_h > qdiv(F(n_sc - 1), F(2)), "Dual symmetry & Theta(n) speedup")

    # 3c. Exact 4x3 unit-norm Pythagorean 15-step greedy trapping: CK < RK < MD-Motzkin
    A_trap = [
        [F(3, 5), F(0), F(-4, 5)],
        [F(4, 5), F(0), F(-3, 5)],
        [F(3, 5), F(-4, 5), F(0)],
        [F(0), F(3, 5), F(-4, 5)],
    ]
    for row in A_trap:
        require(vnorm2(row) == F(1), "A_trap row unit norm")
    ok_t, _, D_t, _ = ldlt_certify_psd(matmul(matT(A_trap), A_trap))
    require(ok_t and all(d > F(0) for d in D_t), "A_trap full column rank 3")
    x0_trap = [F(-3), F(2), F(-1)]
    x_md, x_ck, S_rk = list(x0_trap), list(x0_trap), mat_outer(x0_trap, x0_trap)
    md_seq: list[int] = []
    md_errs, ck_errs, rk_errs = [vnorm2(x_md)], [vnorm2(x_ck)], [mat_trace(S_rk)]
    for k in range(15):
        best_i, x_md, margin = md_motzkin_step_strict(A_trap, x_md)
        require(margin > F(0), "Strict unique argmax margin > 0")
        md_seq.append(best_i)
        md_errs.append(vnorm2(x_md))
        x_ck = row_proj_vec(x_ck, A_trap[k % 4])
        ck_errs.append(vnorm2(x_ck))
        S_rk = phi_rk_step(A_trap, S_rk, F(1))
        rk_errs.append(mat_trace(S_rk))
    require(md_seq == [2, 3, 1] * 5, "MD-Motzkin follows period-3 pattern (2,3,1) across all 15 steps")
    for k in range(6, 15):
        require(rk_errs[k] < md_errs[k], "RK beats MD-Motzkin at step k=" + str(k))
    for k in range(5, 16):
        require(ck_errs[k] < md_errs[k], "CK beats MD-Motzkin at step k=" + str(k))
    require(ck_errs[8] < rk_errs[8] and rk_errs[8] < md_errs[8], "Exact k=8 ordering CK < RK < MD-Motzkin")


# ============================================================================
# Section 4: Theorem 4 — Exact Block Kaczmarz (RBK) & Principal-Angle
# Phase Transitions (+ Full-Matrix Rank-Deficient Block Replay!)
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_block_kaczmarz_paving")

    # 4a. Block-Win Regime: p orthogonal blocks of size tau=2 with intra-block coherence rho in [0, 1)
    for p in [2, 3]:
        for t in [F(0), F(1, 3), F(1, 2), F(1), F(2)]:
            A_b, rho = build_equiangular_rational(2, t)
            n = 2 * p
            blocks: list[list[list[Fraction]]] = []
            all_rows: list[list[Fraction]] = []
            for bj in range(p):
                blk: list[list[Fraction]] = []
                for r_local in A_b:
                    row_full = [F(0) for _ in range(n)]
                    row_full[2 * bj] = r_local[0]
                    row_full[2 * bj + 1] = r_local[1]
                    blk.append(row_full)
                    all_rows.append(row_full)
                blocks.append(blk)
            sum_P = [[F(0) for _ in range(n)] for _ in range(n)]
            for blk in blocks:
                sum_P = mat_add(sum_P, block_projector(blk))
            Phi_rbk = mat_sub(mat_eye(n), mat_scale(qdiv(F(1), F(p)), sum_P))
            rho_rbk = F(1) - qdiv(F(1), F(p))
            require(Phi_rbk == mat_scale(rho_rbk, mat_eye(n)), "Exact 1-step RBK == (1 - 1/p) I_{2p}")
            Phi_rk2 = phi_rk_step(all_rows, phi_rk_step(all_rows, mat_eye(n), F(1)), F(1))
            rho_rk2_formula = F(1) - qdiv(F(1) - rho, F(p)) * (F(1) + qdiv(rho * rho + F(2) * rho - F(1), F(4 * p)))
            ok_rk2, _, D_rk2, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_rk2_formula, mat_eye(n)), Phi_rk2))
            require(ok_rk2 and (F(0) in D_rk2) and rho_rbk < rho_rk2_formula, "LDL^T certifies exact 2-step RK & RBK strictly wins")
            if t == F(2):
                require(qdiv(F(1) - rho_rbk, F(1) - rho_rk2_formula) > F(10), ">10x RBK speedup at t=2")

    # 4b. Block-Loss Regime: 4x3 full-row-rank blocks sharing (1,0,0), nontrivial principal angle cos(theta)=eta!
    pyth_eta = [
        (F(0), F(1), "RBK_WINS"),
        (F(7, 25), F(24, 25), "RBK_WINS"),
        (F(5, 13), F(12, 13), "RBK_WINS"),
        (F(3, 5), F(4, 5), "RK_WINS"),
        (F(4, 5), F(3, 5), "RK_WINS"),
        (F(12, 13), F(5, 13), "RK_WINS"),
        (F(24, 25), F(7, 25), "RK_WINS"),
    ]
    for eta, s_val, regime in pyth_eta:
        require(eta * eta + s_val * s_val == F(1), "Pythagorean identity")
        B1 = [[F(1), F(0), F(0)], [F(0), F(1), F(0)]]
        B2 = [[F(1), F(0), F(0)], [F(0), eta, s_val]]
        A_cross = B1 + B2
        for row in A_cross:
            require(vnorm2(row) == F(1), "Unit rows")
        require(vdot(B1[0], B1[1]) == F(0) and vdot(B2[0], B2[1]) == F(0), "Intra-block orthogonal")
        Phi_rbk = mat_sub(mat_eye(3), mat_scale(F(1, 2), mat_add(block_projector(B1), block_projector(B2))))
        rho_rbk_eta = qdiv(F(1) + eta, F(2))
        ok_cb1, _, D_cb1, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_rbk_eta, mat_eye(3)), Phi_rbk))
        require(ok_cb1 and (F(0) in D_cb1), "LDL^T certifies 1-step RBK == (1 + eta)/2")
        Phi_rk2 = phi_rk_step(A_cross, phi_rk_step(A_cross, mat_eye(3), F(1)), F(1))
        rho_rk2_eta = qdiv(F(9) + F(5) * eta + eta * eta + qpow(eta, 3), F(16))
        ok_cb2, _, D_cb2, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_rk2_eta, mat_eye(3)), Phi_rk2))
        require(ok_cb2 and (F(0) in D_cb2), "LDL^T certifies 2-step RK == (9+5*eta+eta^2+eta^3)/16")
        diff_eta = rho_rbk_eta - rho_rk2_eta
        require(diff_eta == qdiv((F(1) - eta) * (eta * eta + F(2) * eta - F(1)), F(16)), "Exact factored difference")
        if regime == "RBK_WINS":
            require(diff_eta < F(0), "Below eta*: RBK wins")
        else:
            require(diff_eta > F(0), "Above eta*: 2-step RK beats 1-step RBK")

    # Exact Q(sqrt(2)) scalar polynomial tie at eta* = sqrt(2) - 1
    eta_star = QQuad(2, -1, 1)
    require(eta_star > QQuad(2, 0, 0) and eta_star < QQuad(2, 1, 0), "eta* in (0, 1)")
    require(eta_star.pow_int(2) + QQuad(2, 2, 0) * eta_star - QQuad(2, 1, 0) == QQuad(2, 0, 0), "eta* exact root")
    rho_rbk_star = (QQuad(2, 1, 0) + eta_star).div(QQuad(2, 2, 0))
    rho_rk2_star = (QQuad(2, 9, 0) + QQuad(2, 5, 0) * eta_star + eta_star.pow_int(2) + eta_star.pow_int(3)).div(QQuad(2, 16, 0))
    require(rho_rbk_star == QQuad(2, 0, F(1, 2)) and rho_rk2_star == rho_rbk_star, "Exact Q(sqrt(2)) tie at eta* = sqrt(2) - 1")

    # 4c. Full-matrix pseudoinverse replay of redundant rank-1 blocks for p >= 2 (F6, F8)!
    for p_r in [2, 3]:
        for tau_r in [2, 3]:
            blocks_red: list[list[list[Fraction]]] = []
            rows_red: list[list[Fraction]] = []
            for j in range(p_r):
                ej = [F(1) if c == j else F(0) for c in range(p_r)]
                blk_j = [list(ej) for _ in range(tau_r)]
                blocks_red.append(blk_j)
                rows_red.extend(blk_j)
            sum_Pred = [[F(0) for _ in range(p_r)] for _ in range(p_r)]
            for blk_j in blocks_red:
                sum_Pred = mat_add(sum_Pred, block_projector(blk_j))
            Phi_rbk_red = mat_sub(mat_eye(p_r), mat_scale(qdiv(F(1), F(p_r)), sum_Pred))
            Phi_rk_red = mat_eye(p_r)
            for _ in range(tau_r):
                Phi_rk_red = phi_rk_step(rows_red, Phi_rk_red, F(1))
            rbk_val = F(1) - qdiv(F(1), F(p_r))
            rk_val = qpow(rbk_val, tau_r)
            require(Phi_rbk_red == mat_scale(rbk_val, mat_eye(p_r)), "Full-matrix rank-1 RBK == (1 - 1/p) I_p")
            require(Phi_rk_red == mat_scale(rk_val, mat_eye(p_r)) and rk_val < rbk_val, "Full-matrix tau-step RK == (1 - 1/p)^tau I_p < RBK")


# ============================================================================
# Section 5: Theorem 5 — All 20 Ordered Pairwise Strict Separations Across
# {RK, CK, MD-Motzkin, RBK, REK} (Direct Matrix, Vector, & Branch Replay!)
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_complete_20_separations")
    verified_pairs: set[tuple[str, str]] = set()

    def record_sep(winner: str, loser: str, err_w: Fraction, err_l: Fraction, desc: str) -> None:
        require(err_w < err_l, "Separation " + winner + " > " + loser + " (" + desc + ")")
        verified_pairs.add((winner, loser))

    # Pair 1: RK > CK (6-row kappa=1 Pythagorean tight frame)
    A_circ = [[F(1), F(0)], [F(4, 5), F(3, 5)], [F(3, 5), F(4, 5)], [F(0), F(1)], [F(-3, 5), F(4, 5)], [F(-4, 5), F(3, 5)]]
    require(matmul(matT(A_circ), A_circ) == mat_scale(F(3), mat_eye(2)), "A_circ tight frame 3 I_2")
    Phi6_circ = mat_eye(2)
    for _ in range(6):
        Phi6_circ = phi_rk_step(A_circ, Phi6_circ, F(1))
    MC_circ = mat_eye(2)
    for r in A_circ:
        MC_circ = matmul(row_proj_matrix(r, F(1)), MC_circ)
    tr_circ = mat_trace(MC_circ)
    x0_circ = [F(3), F(4)]
    x1_ck_circ = matvec(MC_circ, x0_circ)
    require(mat_det2(MC_circ) == F(0) and tr_circ == F(-147456, 390625) and x1_ck_circ == vscale(tr_circ, x0_circ), "A_circ exact CK eigenvector")
    err_rk_1 = vdot(x0_circ, matvec(Phi6_circ, x0_circ))
    err_ck_1 = vnorm2(x1_ck_circ)
    require(err_rk_1 == F(25, 64) and err_ck_1 == F(543581798400, 152587890625) and qdiv(err_ck_1, err_rk_1) > F(9), "Pair 1 exact squared errors & >9.11x ratio")
    record_sep("RK", "CK", err_rk_1, err_ck_1, "6-row tight frame")

    # Pair 2: CK > RK
    I2 = mat_eye(2)
    x0_2 = [F(1), F(1)]
    x_ck_2 = row_proj_vec(row_proj_vec(x0_2, I2[0]), I2[1])
    Phi2_I2 = phi_rk_step(I2, phi_rk_step(I2, I2))
    record_sep("CK", "RK", vnorm2(x_ck_2), vdot(x0_2, matvec(Phi2_I2, x0_2)), "I_2 deadbeat k=2")

    # Pair 3: MD > RK
    x0_3 = [F(2), F(1)]
    i_md3, x_md3, m3 = md_motzkin_step_strict(I2, x0_3)
    require(i_md3 == 0 and m3 > F(0), "MD picks row 0 strictly")
    record_sep("MD", "RK", vnorm2(x_md3), vdot(x0_3, matvec(phi_rk_step(I2, I2), x0_3)), "I_2 x0=(2,1) k=1")

    # Pair 4: RK > MD (4x3 Pythagorean greedy trap k=8)
    A_trap = [[F(3, 5), F(0), F(-4, 5)], [F(4, 5), F(0), F(-3, 5)], [F(3, 5), F(-4, 5), F(0)], [F(0), F(3, 5), F(-4, 5)]]
    x0_t = [F(-3), F(2), F(-1)]
    x_md_t, S_rk_t = list(x0_t), mat_outer(x0_t, x0_t)
    for _ in range(8):
        _, x_md_t, _ = md_motzkin_step_strict(A_trap, x_md_t)
        S_rk_t = phi_rk_step(A_trap, S_rk_t)
    record_sep("RK", "MD", mat_trace(S_rk_t), vnorm2(x_md_t), "4x3 greedy trap k=8")

    # Pair 5: MD > CK
    A_5 = [[F(1), F(0)], [F(4, 5), F(3, 5)], [F(0), F(1)]]
    x0_5 = [F(0), F(1)]
    i_md5, x_md5, m5 = md_motzkin_step_strict(A_5, x0_5)
    x_ck5_2 = row_proj_vec(row_proj_vec(x0_5, A_5[0]), A_5[1])
    require(i_md5 == 2 and m5 > F(0) and vnorm2(x_md5) == F(0) and vnorm2(x_ck5_2) == F(16, 25), "MD deadbeat vs CK 16/25")
    record_sep("MD", "CK", vnorm2(x_md5), vnorm2(x_ck5_2), "3x2 frame MD deadbeat vs CK")

    # Pair 6: CK > MD
    A_6 = [[F(1), F(0)], [F(0), F(1)], [F(4, 5), F(3, 5)]]
    x0_6 = [F(1), F(1)]
    x_ck6 = row_proj_vec(row_proj_vec(x0_6, A_6[0]), A_6[1])
    i6_1, x_md6_1, _ = md_motzkin_step_strict(A_6, x0_6)
    i6_2, x_md6_2, _ = md_motzkin_step_strict(A_6, x_md6_1)
    require(i6_1 == 2 and i6_2 == 1 and vnorm2(x_ck6) == F(0) and vnorm2(x_md6_2) == F(9, 625), "CK deadbeat vs MD 9/625")
    record_sep("CK", "MD", vnorm2(x_ck6), vnorm2(x_md6_2), "3x2 frame CK deadbeat")

    # Pair 7: RBK > RK
    B7_1 = [[F(2), F(1), F(0), F(0)], [F(1), F(2), F(0), F(0)]]
    B7_2 = [[F(0), F(0), F(2), F(1)], [F(0), F(0), F(1), F(2)]]
    A7 = B7_1 + B7_2
    x0_7 = [F(1), F(-1), F(1), F(-1)]
    Phi_rbk7 = mat_sub(mat_eye(4), mat_scale(F(1, 2), mat_add(block_projector(B7_1), block_projector(B7_2))))
    Phi_rk7_2 = phi_rk_step(A7, phi_rk_step(A7, mat_eye(4)))
    err_rbk7 = vdot(x0_7, matvec(Phi_rbk7, x0_7))
    err_rk7 = vdot(x0_7, matvec(Phi_rk7_2, x0_7))
    require(err_rbk7 == F(2) and err_rk7 == F(1769, 500), "Pair 7 exact squared errors 2 vs 1769/500")
    record_sep("RBK", "RK", err_rbk7, err_rk7, "p=2 tau=2 orthogonal blocks rho=4/5")

    # Pair 8: RK > RBK
    B8_1 = [[F(1), F(0), F(0)], [F(0), F(1), F(0)]]
    B8_2 = [[F(1), F(0), F(0)], [F(0), F(3, 5), F(4, 5)]]
    A8 = B8_1 + B8_2
    x0_8 = [F(0), F(1), F(-2)]
    Phi_rbk8 = mat_sub(mat_eye(3), mat_scale(F(1, 2), mat_add(block_projector(B8_1), block_projector(B8_2))))
    Phi_rk8_2 = phi_rk_step(A8, phi_rk_step(A8, mat_eye(3)))
    err_rbk8 = vdot(x0_8, matvec(Phi_rbk8, x0_8))
    err_rk8 = vdot(x0_8, matvec(Phi_rk8_2, x0_8))
    require(err_rbk8 == F(4) and err_rk8 == F(393, 100), "Pair 8 exact squared errors 393/100 vs 4")
    record_sep("RK", "RBK", err_rk8, err_rbk8, "4x3 cross-coherent blocks eta=3/5")

    # Pair 9: RBK > CK
    x0_9 = [F(-1), F(2), F(-1), F(2)]
    x_ck9 = list(x0_9)
    for idx in range(4):
        x_ck9 = row_proj_vec(x_ck9, A7[idx])
    err_rbk9 = vdot(x0_9, matvec(matmul(Phi_rbk7, Phi_rbk7), x0_9))
    require(err_rbk9 == F(5, 2) and vnorm2(x_ck9) == F(32, 5), "Pair 9 exact 5/2 vs 32/5")
    record_sep("RBK", "CK", err_rbk9, vnorm2(x_ck9), "p=2 tau=2 orthogonal blocks 4 rows")

    # Pair 10: CK > RBK (direct block projector operator on I_4!)
    I4 = mat_eye(4)
    B10_1, B10_2 = [I4[0], I4[1]], [I4[2], I4[3]]
    Phi_rbk10 = mat_sub(I4, mat_scale(F(1, 2), mat_add(block_projector(B10_1), block_projector(B10_2))))
    x0_10 = [F(1), F(1), F(1), F(1)]
    x_ck10 = list(x0_10)
    for idx in range(4):
        x_ck10 = row_proj_vec(x_ck10, I4[idx])
    err_rbk10 = vdot(x0_10, matvec(matmul(Phi_rbk10, Phi_rbk10), x0_10))
    require(vnorm2(x_ck10) == F(0) and err_rbk10 == F(1), "Pair 10 exact CK=0 vs RBK=1")
    record_sep("CK", "RBK", vnorm2(x_ck10), err_rbk10, "I_4 deadbeat 4 rows")

    # Pair 11: RBK > MD (exact rational MD value 16592506/78125 AND direct Phi_rbk7^2!) (F7, F8)
    x0_11 = [F(11), F(-10), F(9), F(-9)]
    x_md11 = list(x0_11)
    for _ in range(4):
        _, x_md11, m11 = md_motzkin_step_strict(A7, x_md11)
        require(m11 > F(0), "Tie-free MD step on Pair 11")
    err_rbk11 = vdot(x0_11, matvec(matmul(Phi_rbk7, Phi_rbk7), x0_11))
    err_md11 = vnorm2(x_md11)
    require(err_rbk11 == F(383, 4) and err_md11 == F(16592506, 78125), "Pair 11 exact RBK=383/4 vs MD=16592506/78125")
    record_sep("RBK", "MD", err_rbk11, err_md11, "p=2 tau=2 orthogonal blocks 4 rows")

    # Pair 12: MD > RBK (direct Phi_rbk10 on I_4!)
    x0_12 = [F(4), F(3), F(2), F(1)]
    _, x_md12_1, _ = md_motzkin_step_strict(I4, x0_12)
    _, x_md12_2, _ = md_motzkin_step_strict(I4, x_md12_1)
    err_rbk12 = vdot(x0_12, matvec(Phi_rbk10, x0_12))
    require(vnorm2(x_md12_2) == F(5) and err_rbk12 == F(15), "Pair 12 exact MD=5 vs RBK=15")
    record_sep("MD", "RBK", vnorm2(x_md12_2), err_rbk12, "I_4 2 rows")

    # Pairs 13-16: REK > {RK, CK, MD, RBK} on inconsistent 4x2 tight frame — ALL via direct REK/RK/CK/MD/RBK replay!
    A_tf = [[F(1), F(0)], [F(0), F(1)], [F(1), F(0)], [F(0), F(1)]]
    r_inc = [F(2), F(1), F(-2), F(-1)]
    x_zero = [F(0), F(0)]
    err_rek_13_k2, _ = rek_joint_expectation(A_tf, x_zero, x_zero, r_inc, 2)
    err_rek_13_k1, _ = rek_joint_expectation(A_tf, x_zero, x_zero, r_inc, 1)
    require(err_rek_13_k2 == F(0) and err_rek_13_k1 == F(0), "Direct joint REK replay gives 0 on inconsistent zero-LS system")

    # Pair 13: REK > RK (direct 2-step noisy RK branching over 4^2 = 16 trajectories!)
    rk_states = [(F(1), x_zero)]
    for _ in range(2):
        nxt: list[tuple[Fraction, list[Fraction]]] = []
        for prob, xv in rk_states:
            for idx in range(4):
                nxt.append((prob * F(1, 4), row_proj_vec(xv, A_tf[idx], r_inc[idx])))
        rk_states = nxt
    err_rk_13 = sum((prob * vnorm2(xv) for prob, xv in rk_states), F(0))
    require(err_rk_13 == F(15, 4), "Direct 16-branch noisy RK error == 15/4")
    record_sep("REK", "RK", err_rek_13_k2, err_rk_13, "Inconsistent 4x2 tight frame k=2")

    # Pair 14: REK > CK (direct 4-step CK)
    x_ck14 = list(x_zero)
    for idx in range(4):
        x_ck14 = row_proj_vec(x_ck14, A_tf[idx], r_inc[idx])
    require(x_ck14 == [F(-2), F(-1)] and vnorm2(x_ck14) == F(5), "Direct CK inconsistent limit cycle == 5")
    record_sep("REK", "CK", err_rek_13_k2, vnorm2(x_ck14), "Inconsistent 4x2 tight frame k=4")

    # Pair 15: REK > MD (direct joint REK replay at k=2 AND k=1 for alternative column-charged budget!)
    x0_15 = [F(1, 4), F(0)]
    i15_1, x_md15_1, m15_1 = md_motzkin_step_strict(A_tf, x0_15, r_inc)
    i15_2, x_md15_2, m15_2 = md_motzkin_step_strict(A_tf, x_md15_1, r_inc)
    require(i15_1 == 2 and i15_2 == 0 and m15_1 > F(0) and m15_2 > F(0) and vnorm2(x_md15_2) == F(4), "Tie-free MD bounce == 4")
    err_rek_15_k2, _ = rek_joint_expectation(A_tf, x0_15, x_zero, r_inc, 2)
    err_rek_15_k1, _ = rek_joint_expectation(A_tf, x0_15, x_zero, r_inc, 1)
    require(err_rek_15_k2 == F(1, 64) and err_rek_15_k1 == F(1, 32) and err_rek_15_k1 < F(4), "Direct joint REK k=2 (1/64) and k=1 col-charged (1/32) < 4")
    record_sep("REK", "MD", err_rek_15_k2, vnorm2(x_md15_2), "Inconsistent 4x2 tight frame k=2")

    # Pair 16: REK > RBK (direct block_proj_vec on both inconsistent blocks!)
    xb1 = block_proj_vec(x_zero, A_tf[0:2], r_inc[0:2])
    xb2 = block_proj_vec(x_zero, A_tf[2:4], r_inc[2:4])
    err_rbk_16 = qdiv(vnorm2(xb1) + vnorm2(xb2), F(2))
    require(err_rbk_16 == F(5), "Direct inconsistent RBK error == 5")
    record_sep("REK", "RBK", err_rek_13_k2, err_rbk_16, "Inconsistent 4x2 tight frame 1 block = 2 rows")

    # Pairs 17-20: {RK, CK, MD, RBK} > REK on consistent systems — ALL via direct joint REK & operator replay!
    x_star_c = [F(2), F(1)]
    b_c = matvec(A_tf, x_star_c)
    r_zero_4 = [F(0), F(0), F(0), F(0)]
    err_rek_c1, _ = rek_joint_expectation(A_tf, x_zero, x_star_c, r_zero_4, 1)
    err_rek_c2, _ = rek_joint_expectation(A_tf, x_zero, x_star_c, r_zero_4, 2)
    require(err_rek_c1 == F(15, 4) and err_rek_c2 == F(5, 2), "Direct joint consistent REK k=1 (15/4) and k=2 (5/2)")

    # Pair 17: RK > REK
    Phi2_tf = phi_rk_step(A_tf, phi_rk_step(A_tf, mat_eye(2)))
    err_rk_c2 = vdot(x_star_c, matvec(Phi2_tf, x_star_c))
    require(err_rk_c2 == F(5, 4) and err_rk_c2 < err_rek_c1, "Consistent RK=5/4 < REK k=2 (5/2) and k=1 col-charged (15/4)")
    record_sep("RK", "REK", err_rk_c2, err_rek_c2, "Consistent 4x2 tight frame k=2")

    # Pair 18: CK > REK
    x_ck_c = row_proj_vec(row_proj_vec(x_zero, A_tf[0], b_c[0]), A_tf[1], b_c[1])
    require(x_ck_c == x_star_c, "CK deadbeat in 2 steps")
    record_sep("CK", "REK", vnorm2(vsub(x_ck_c, x_star_c)), err_rek_c2, "Consistent 4x2 tight frame k=2")

    # Pair 19: MD > REK (direct joint REK replay on I_2 at k=2 and k=1!)
    i19_1, x_md19_1, m19_1 = md_motzkin_step_strict(I2, x_zero, x_star_c)
    i19_2, x_md19_2, m19_2 = md_motzkin_step_strict(I2, x_md19_1, x_star_c)
    require(i19_1 == 0 and i19_2 == 1 and m19_1 > F(0) and m19_2 > F(0) and x_md19_2 == x_star_c, "Tie-free MD deadbeat on I_2")
    err_rek_I2_k2, _ = rek_joint_expectation(I2, x_zero, x_star_c, [F(0), F(0)], 2)
    err_rek_I2_k1, _ = rek_joint_expectation(I2, x_zero, x_star_c, [F(0), F(0)], 1)
    require(err_rek_I2_k2 == F(5, 2) and err_rek_I2_k1 == F(15, 4), "Direct joint REK on I_2: k=2 (5/2), k=1 col-charged (15/4)")
    record_sep("MD", "REK", vnorm2(vsub(x_md19_2, x_star_c)), err_rek_I2_k2, "Consistent I_2 k=2")

    # Pair 20: RBK > REK (direct block_proj_vec on both consistent blocks!)
    xbc1 = block_proj_vec(x_zero, A_tf[0:2], b_c[0:2])
    xbc2 = block_proj_vec(x_zero, A_tf[2:4], b_c[2:4])
    err_rbk_20 = qdiv(vnorm2(vsub(xbc1, x_star_c)) + vnorm2(vsub(xbc2, x_star_c)), F(2))
    require(err_rbk_20 == F(0) and err_rbk_20 < err_rek_c1, "Direct consistent RBK=0 < REK k=2 (5/2) and k=1 (15/4)")
    record_sep("RBK", "REK", err_rbk_20, err_rek_c2, "Consistent 4x2 tight frame 1 block = 2 rows")

    algos = ("RK", "CK", "MD", "RBK", "REK")
    expected_pairs = {(a, b) for a in algos for b in algos if a != b}
    require(len(expected_pairs) == 20 and verified_pairs == expected_pairs, "All 20 ordered strict pairwise separations certified")


# ============================================================================
# Section 6: Hardened Negative Controls (Fail-Closed Self-Tests)
# ============================================================================

class StrSub(str):
    pass


def expect_raises(fn: object, msg: str) -> None:
    raised = False
    try:
        fn()  # type: ignore[operator]
    except (VerificationError, ValueError, SyntaxError):
        raised = True
    require(raised, "Negative control rejected: " + msg)


def verify_negative_controls(valid_prior_art: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. QQuad & LDL^T negative controls
    expect_raises(lambda: QQuad(4, 1, 1), "QQuad square radicand d=4")
    expect_raises(lambda: QQuad(2, 1, 0) + QQuad(3, 1, 0), "QQuad mismatched field addition")
    for bad_mat, label in [
        ([[F(0), F(1)], [F(1), F(0)]], "indefinite [[0,1],[1,0]]"),
        ([[F(1), F(2)], [F(2), F(1)]], "indefinite [[1,2],[2,1]]"),
    ]:
        ok_m, _, _, _ = ldlt_certify_psd(bad_mat)
        require(not ok_m, "LDL^T rejects " + label)
    for bad_mat, label in [
        ([[F(1), F(2)], [F(3), F(1)]], "asymmetric matrix"),
        ([[F(1)], [F(1), F(2)]], "ragged matrix"),
        ([[True]], "bool entry [[True]]"),
        ([], "empty matrix"),
    ]:
        expect_raises(lambda m=bad_mat: ldlt_certify_psd(m), "LDL^T " + label)  # type: ignore[arg-type]

    # 2. strict_json_load negative controls
    for bad_json_str, label in [
        ('{"x": 1.5}', "float literal"),
        ('{"x": 1e3}', "exponent float literal"),
        ('{"x": NaN}', "NaN constant"),
        ('{"a": 1, "a": 2}', "duplicate key"),
        ('{"a": 1, "\\u0061": 2}', "escaped duplicate key"),
    ]:
        expect_raises(lambda s=bad_json_str: strict_json_load(s), "strict_json_load " + label)

    # 3. R4-hardened AST scanner negative controls (covering EVERY F9 probe!)
    ast_probes = [
        ("assert True", "assert", "assert statement"),
        ("x = 1 / 2", "div", "true division"),
        ("x = 2 ** 3", "pow", "power operator"),
        ("x = pow(2, 3)", "bad_name", "builtin pow call"),
        ("x = (1).__truediv__(2)", "bad_dunder_attr", "dunder __truediv__"),
        ("x = 1.5", "bad_const", "float literal"),
        ("import math", "bad_import", "banned math import"),
        ("import json as j\nj.loads('{}')", "bad_import", "aliased json import"),
        ("j = json\nj.loads('{}')", "bad_json", "assignment alias of json"),
        ("def f(x):\n    match x:\n        case json:\n            return json", "match_shadow", "match pattern shadowing json"),
        ("def f(json):\n    return 1", "match_shadow", "function parameter shadowing json"),
        ("f = lambda json: 1", "match_shadow", "lambda parameter shadowing json"),
        ("try:\n    x = 1\nexcept Exception as json:\n    x = 2", "match_shadow", "except handler shadowing json"),
        ("def reject_float(x):\n    return x", "match_shadow", "top-level def shadowing reject_float"),
        ("class json:\n    pass", "match_shadow", "class def shadowing json"),
        ("def strict_json_load(raw):\n    def reject_float(s): raise ValueError(s)\n    def reject_const(s): raise ValueError(s)\n    def reject_dup_keys(p):\n        o = {}\n        for k, v in p:\n            if k in o:\n                raise ValueError(k)\n            o[k] = v\n        return o\n    return json.loads(raw, cls=None, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)", "bad_json", "custom cls kwarg in strict_json_load"),
        ("if False:\n    x = 1", "dead_branch", "dead constant if False"),
    ]
    for src, key, label in ast_probes:
        c_res = scan_source_ast(src, require_loader=False)
        require(c_res[key] > 0, "AST scanner flags " + label)

    # RFC 3986 Section 5.2.4 path preservation & dot-segment checks (F10!)
    require(
        remove_dot_segments("") == "" and remove_dot_segments(".") == "" and remove_dot_segments("../") == "",
        "RFC 3986 remove_dot_segments returns '' unchanged on '', '.', and '../'",
    )
    require(
        validate_https_url("https://example.com/a//b") == "https://example.com/a//b",
        "RFC 3986 preserves empty path segment /a//b without conflating with /a/b",
    )
    require(
        validate_https_url("https://example.com/a//../b") == "https://example.com/a/b",
        "RFC 3986 reduces /a//../b to /a/b (not /b)",
    )

    # 4. Prior-art schema & trusted-pinning negative controls (covering EVERY F10 probe!)
    def clone_pa() -> dict[str, object]:
        return deep_copy_json(valid_prior_art)  # type: ignore[return-value]

    def expect_pa_reject(mut: dict[str, object], label: str) -> None:
        expect_raises(lambda: validate_prior_art_schema(mut, record_checks=False), "prior-art schema " + label)

    m_port = clone_pa()
    m_port["evidence"][0]["url"] = "https://arxiv.org:444/abs/2503.09469v4"  # type: ignore[index]
    expect_pa_reject(m_port, "mismatched arXiv version on port 444")

    m_nover = clone_pa()
    m_nover["primary_anchors"][22]["arxiv_id"] = "2503.09469"  # type: ignore[index]
    m_nover["primary_anchors"][22]["url"] = "https://arxiv.org/abs/2503.09469"  # type: ignore[index]
    m_nover["evidence"][0]["url"] = "https://arxiv.org/abs/2503.09469"  # type: ignore[index]
    expect_pa_reject(m_nover, "omitted arXiv versions on anchor and evidence")

    m_oa = clone_pa()
    m_oa["primary_anchors"][3]["openalex_id"] = "https://openalex.org/badpath"  # type: ignore[index]
    expect_pa_reject(m_oa, "invalid OpenAlex work path")

    m_exorg = clone_pa()
    m_exorg["evidence"][0]["url"] = "https://example.org/paper"  # type: ignore[index]
    expect_pa_reject(m_exorg, "example.org URL substitution in evidence")

    m_strip = clone_pa()
    del m_strip["evidence"][0]["anchor_id"]  # type: ignore[index]
    expect_pa_reject(m_strip, "stripping anchor_id from mandatory evidence")

    m_joint = clone_pa()
    m_joint["primary_anchors"][22]["arxiv_id"] = "2503.09469v4"  # type: ignore[index]
    m_joint["primary_anchors"][22]["url"] = "https://arxiv.org/abs/2503.09469v4"  # type: ignore[index]
    m_joint["evidence"][0]["url"] = "https://arxiv.org/abs/2503.09469v4"  # type: ignore[index]
    expect_pa_reject(m_joint, "jointly moving Entezari-Banerjee anchor and evidence to v4")

    m_dot = clone_pa()
    m_dot["evidence"][1]["url"] = "https://arxiv.org/abs/foo/../2503.09469v5"  # type: ignore[index]
    expect_pa_reject(m_dot, "dot-segment duplicate arXiv URL")

    m_ven = clone_pa()
    m_ven["primary_anchors"][10]["venue"] = "Fake Journal 1(1):1-2"  # type: ignore[index]
    expect_pa_reject(m_ven, "mutated mandatory anchor bibliographic venue")

    m_q = clone_pa()
    deep_obj: object = {"quote": "forbidden"}
    for _ in range(1500):
        deep_obj = [deep_obj]
    m_q["evidence"][0]["nested"] = deep_obj  # type: ignore[index]
    expect_pa_reject(m_q, "depth-1500 nested 'quote' key")

    # 5. Strict two-sided per-section check_expected_counts negative controls (F11!)
    for bad_got, bad_exp, label in [
        ({"a": 2}, {"a": 1}, "count mismatch"),
        ({"a": 1}, {"a": 1, "b": 10}, "missing/no-op section"),
        ({}, {}, "empty dict"),
        ({"a": -1}, {"a": -1}, "negative count"),
        ({"a": True}, {"a": 1}, "bool True in got"),
        ({"a": 1}, {"a": True}, "bool True in expected"),
        ({"a": F(1)}, {"a": 1}, "Fraction in got"),
        ({StrSub("a"): 1}, {"a": 1}, "StrSub key in got"),
    ]:
        expect_raises(lambda g=bad_got, e=bad_exp: check_expected_counts(g, e), "check_expected_counts " + label)


def _is_strict_count_dict(m: object) -> bool:
    if type(m) is not dict or len(m) == 0:
        return False
    for k, v in m.items():
        if type(k) is not str or type(v) is not int or v < 0:
            return False
    return True


def check_expected_counts(got: dict[str, int], expected: dict[str, int]) -> None:
    if not _is_strict_count_dict(got) or not _is_strict_count_dict(expected) or got != expected:
        raise VerificationError(
            "Section count mismatch: got " + str(got) + " vs expected " + str(expected)
        )


EXPECTED_COUNTS = {
    "0_ast_hygiene": 2,
    "0_prior_art_json": 950,
    "1_theorem1_contraction_and_relaxation": 546,
    "2_theorem2_inconsistent_bias_and_rek": 197,
    "3_theorem3_greedy_motzkin_grk_trapping": 154,
    "4_theorem4_block_kaczmarz_paving": 103,
    "5_theorem5_complete_20_separations": 57,
    "6_negative_controls": 50,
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

    print("PASS: All exact zero-float Kaczmarz frontier verifications succeeded.")
    for sec, cnt in COUNTS.sections.items():
        print("  " + sec + ": " + str(cnt))
    print("  TOTAL: " + str(COUNTS.total()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
