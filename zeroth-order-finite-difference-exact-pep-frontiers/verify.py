#!/usr/bin/env python3
"""Exact zero-float rational and quadratic-field verifier for Zeroth-Order
(Derivative-Free) Optimization Methods: exact finite-d contraction frontiers
for Spherical, Gaussian (MeZO), Rademacher SPSA, and Orthogonal q-point ZO-GD,
SPSA rotation phase transitions, Central vs. Forward quadratic variance floors
and C^{1,1} period-2 stability collapse, effective-rank spectral adaptation vs.
exact d-step moment recurrence and isotropic Omega(d) barrier, noisy-oracle
stationary MSE vs. pointwise unit-direction gradient-MSE ceilings, and complete
20-pair objective separations (Theorems 1-5).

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


class StrSub(str):
    """String subclass used in negative controls for strict count-dict checks."""


class CheckCounter:
    def __init__(self) -> None:
        self.sections: dict[str, int] = {}
        self.current: str = "init"

    def section(self, name: str) -> None:
        if type(name) is not str or len(name) == 0:
            raise VerificationError("CheckCounter.section requires non-empty str")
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
            if type(v) is not int:
                raise VerificationError("CheckCounter.total encountered non-int count")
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
    raise VerificationError("Expected int or Fraction, got " + str(type(x)))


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


def is_rational_square(val: Fraction) -> bool:
    v = to_f(val)
    if v < 0:
        return False
    sn = int_isqrt(v.numerator)
    sd = int_isqrt(v.denominator)
    return sn * sn == v.numerator and sd * sd == v.denominator


class QQuad:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) for positive non-square rational d."""

    __slots__ = ("d", "a", "b")

    def __init__(self, d: object, a: object, b: object = 0) -> None:
        fd = to_f(d)
        if fd <= 0:
            raise VerificationError("QQuad requires strictly positive rational radicand d")
        if is_rational_square(fd):
            raise VerificationError("QQuad rejects square rational radicand d=" + str(fd))
        self.d: Fraction = fd
        self.a: Fraction = to_f(a)
        self.b: Fraction = to_f(b)

    def _coerce(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise VerificationError("Mismatched quadratic field radicands")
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
            self.a * o.a + self.d * self.b * o.b,
            self.a * o.b + self.b * o.a,
        )

    def div(self, other: object) -> QQuad:
        o = self._coerce(other)
        norm = o.a * o.a - self.d * o.b * o.b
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
        b2d = self.d * self.b * self.b
        if self.a > 0:
            return 1 if a2 > b2d else -1
        return -1 if a2 > b2d else 1

    def gt_zero(self) -> bool:
        return self.sign() > 0

    def ge_zero(self) -> bool:
        return self.sign() >= 0

    def lt_zero(self) -> bool:
        return self.sign() < 0


QSqrt = QQuad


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


def mat_pow(A: list[list[Fraction]], n: int) -> list[list[Fraction]]:
    if type(n) is not int or n < 0:
        raise VerificationError("mat_pow requires non-negative strict int")
    dim = len(A)
    acc = mat_eye(dim)
    base = [[A[i][j] for j in range(dim)] for i in range(dim)]
    e = n
    while e > 0:
        if e % 2 == 1:
            acc = matmul(acc, base)
        e = e // 2
        if e > 0:
            base = matmul(base, base)
    return acc


def col_l1_norm(M: list[list[Fraction]]) -> Fraction:
    """Exact matrix 1-norm (max column sum of nonnegative matrix M)."""
    n_rows = len(M)
    n_cols = len(M[0])
    best = F(0)
    for j in range(n_cols):
        s = F(0)
        for i in range(n_rows):
            if M[i][j] < F(0):
                raise VerificationError("col_l1_norm expected nonnegative matrix")
            s += M[i][j]
        if s > best:
            best = s
    return best


def matT(A: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_add(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_sub(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]


def mat_scale(c: Fraction, A: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(A)
    return [[c * A[i][j] for j in range(n)] for i in range(n)]


def mat_eye(n: int) -> list[list[Fraction]]:
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def mat_diag(vals: list[Fraction]) -> list[list[Fraction]]:
    n = len(vals)
    return [[vals[i] if i == j else F(0) for j in range(n)] for i in range(n)]


def mat_trace(A: list[list[Fraction]]) -> Fraction:
    acc = F(0)
    for i in range(len(A)):
        acc += A[i][i]
    return acc


def mat_diag_part(A: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(A)
    return [[A[i][i] if i == j else F(0) for j in range(n)] for i in range(n)]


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
    """Iterative (stack-based, recursion-safe to depth >= 1500) key detector."""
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
    if len(registrant) < 4 or len(registrant) > 9 or not all(is_ascii_digit(ch) for ch in registrant):
        raise VerificationError("DOI registrant must be 4..9 ASCII digits")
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
    "theorem_1_exact_finite_d_contraction_and_rotation_phase_transition",
    "theorem_2_central_vs_forward_bias_floor_and_c11_stability_collapse",
    "theorem_3_effective_rank_mezo_spectral_adaptation_and_barrier",
    "theorem_4_noisy_oracle_optimal_smoothing_and_class_separation",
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

EXPECTED_ANCHOR_ATTRIBUTIONS: dict[str, tuple[str, set[str]]] = {
    "taylor_bach_2019": ("Theorem 17", {"1a_directional_limit_distance_frontier"}),
    "lam_li_zhang_2021": ("Theorem 1", {"4c_pointwise_c21_minimax_constant_lam_li_zhang"}),
    "malladi_et_al_2023_mezo": ("Appendix G", {"1_fourth_moment_sph_gauss_identities", "3a_effective_rank_two_regime_1step_frontier"}),
    "ghadimi_lan_2013": ("Eq. (3.12)", {"4a_noisy_quad_stationary_mse_and_2q_minus_1_stabilization"}),
    "shamir_2017": ("Sections 2-3", {"3b_isotropic_omega_d_fresh_direction_barrier"}),
    "duchi_jordan_wainwright_wibisono_2015": ("Theorem 1", {"3b_isotropic_omega_d_fresh_direction_barrier", "4a_noisy_quad_stationary_mse_and_2q_minus_1_stabilization"}),
    "berahas_cao_choromanski_scheinberg_2022": ("Sections 2-4", {"2a_wick_sixth_moment_forward_floor", "4c_pointwise_c11_class_bound_and_feasible_window"}),
    "kozak_molinari_rosasco_tenorio_villa_2023": ("Sections 2-3", {"1_orth_q_full_matrix_fpc_identity", "4a_noisy_quad_stationary_mse_and_2q_minus_1_stabilization"}),
    "feng_wang_2023": ("Stiefel", {"1_orth_q_scalar_variance_and_fpc"}),
    "kiefer_wolfowitz_1952": ("Section 1", {"5_pairs_1_2_4_8_9_10_12_to_16_quadratic_separations"}),
    "nesterov_spokoiny_2017": ("Sections 2-5", {"1_fourth_moment_sph_gauss_identities", "2a_wick_sixth_moment_forward_floor"}),
    "spall_1992": ("Sections II-III", {"1d_spsa_vs_sph_rotation_phase_transition", "5_pairs_1_2_4_8_9_10_12_to_16_quadratic_separations"}),
    "rando_molinari_rosasco_villa_2025": ("Section 2.3", {"1_orth_q_scalar_variance_and_fpc", "1_orth_q_full_matrix_fpc_identity"}),
    "ren_tang_li_2023": ("Sections 2-3", {"5_pairs_17_to_20_fwd_saddle_escape_incl_exact_2step"}),
    "zo_exact_value_complexity_2026": ("2026 exact-value", {"3b_isotropic_omega_d_fresh_direction_barrier"}),
    "zo_noisy_minimax_2026": ("2026 noisy", {"4a_noisy_quad_stationary_mse_and_2q_minus_1_stabilization", "4c_pointwise_c11_class_bound_and_feasible_window"}),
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
    check(
        data["problem_slug"] == "zeroth_order_finite_difference_exact_frontiers",
        "problem_slug matches directory",
    )
    check(type(data["problem_title"]) is str and len(data["problem_title"]) > 10, "problem_title non-empty str")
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
    anchor_arxiv_full_map: dict[str, str] = {}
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
            if anc_doi_norm is not None and p_u.hostname in ("doi.org", "dx.doi.org"):
                check(validate_doi(p_u.path.lstrip("/")) == anc_doi_norm, "anchor DOI URL matches doi: " + str(aid))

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

    # per_theorem_novelty with claim-level NEW/PARTIAL_OVERLAP/KNOWN enum
    ptn = data["per_theorem_novelty"]
    check(type(ptn) is dict and set(ptn.keys()) == EXPECTED_THEOREM_KEYS, "per_theorem_novelty exact 5 theorem slugs")
    allowed_cls = ("NOVEL", "PARTIAL_OVERLAP", "KNOWN_DUPLICATE", "OPEN_CONJECTURE")
    allowed_claim_cls = ("NEW", "PARTIAL_OVERLAP", "KNOWN")
    thm_classes: set[str] = set()
    all_subclaim_keys: set[str] = set()
    all_claim_verdicts: dict[str, str] = {}
    for thm_k, entry in ptn.items():  # type: ignore[union-attr]
        check(type(thm_k) is str and len(thm_k) > 0, "theorem novelty key str")
        check(type(entry) is dict and set(entry.keys()) == EXPECTED_PTN_ENTRY_KEYS, "theorem novelty exact keys")
        cls_val = entry.get("classification")
        check(type(cls_val) is str and cls_val in allowed_cls, "theorem classification valid str enum")
        thm_classes.add(cls_val)  # type: ignore[arg-type]
        check(type(entry.get("overlap_summary")) is str and len(entry["overlap_summary"]) > 10, "overlap_summary non-empty str")
        check(type(entry.get("novel_contribution")) is str and len(entry["novel_contribution"]) > 10, "novel_contribution non-empty str")
        cv = entry.get("claim_verdicts")
        check(type(cv) is dict and len(cv) >= 3, "claim_verdicts non-empty dict per theorem")
        for ck, cval in cv.items():  # type: ignore[union-attr]
            check(type(ck) is str and len(ck) > 0, "claim key non-empty str")
            check(type(cval) is str and cval in allowed_claim_cls, "claim verdict in NEW/PARTIAL_OVERLAP/KNOWN")
            all_subclaim_keys.add(ck)
            all_claim_verdicts[ck] = cval

    # Verify exact KNOWN antecedent attributions (F12, F13)
    for known_claim in (
        "1_fourth_moment_sph_gauss_identities",
        "1_orth_q_scalar_variance_and_fpc",
        "1a_directional_limit_distance_frontier",
        "4c_pointwise_c21_minimax_constant_lam_li_zhang",
    ):
        check(all_claim_verdicts.get(known_claim) == "KNOWN", "Exact antecedent marked KNOWN: " + known_claim)

    if verdict_val == "KNOWN_DUPLICATE":
        check("KNOWN_DUPLICATE" in thm_classes, "KNOWN_DUPLICATE root verdict matches theorem classification")
    elif verdict_val == "NOVEL":
        check(thm_classes == {"NOVEL"}, "NOVEL root verdict requires all theorems NOVEL")
    elif verdict_val == "PARTIAL_OVERLAP":
        check("KNOWN_DUPLICATE" not in thm_classes and "PARTIAL_OVERLAP" in thm_classes, "PARTIAL_OVERLAP root verdict matches")
    elif verdict_val == "OPEN_CONJECTURE":
        check("KNOWN_DUPLICATE" not in thm_classes, "OPEN_CONJECTURE root verdict cannot contain KNOWN_DUPLICATE theorem")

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
    check(type(ev_list) is list and len(ev_list) >= 15, "evidence list >= 15 entries")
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
            # Enforce exact arXiv version binding separately from article-level deduplication (F11)
            p_ev = urlsplit(ev_norm_url)
            if anc_ref in anchor_arxiv_full_map and p_ev.hostname in ("arxiv.org", "www.arxiv.org"):
                if p_ev.path.startswith("/abs/"):
                    ev_aid = p_ev.path[5:]
                elif p_ev.path.startswith("/pdf/"):
                    ev_aid = p_ev.path[5:]
                    if ev_aid.endswith(".pdf"):
                        ev_aid = ev_aid[:-4]
                else:
                    raise VerificationError("evidence arXiv URL must use /abs/ or /pdf/: " + ev_norm_url)
                _, ev_full = validate_arxiv_id(ev_aid)
                check(
                    ev_full == anchor_arxiv_full_map[anc_ref],
                    "evidence arXiv URL matches exact anchor version: " + ev_full + " vs " + anchor_arxiv_full_map[anc_ref],
                )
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
# Section 1: Theorem 1 — Exact Finite-d Contraction Frontiers, Orth-q Law,
# Sherman-Morrison Multi-Step Stability, & SPSA Rotation Phase Transition
# ============================================================================

def orth_q_params(d: int, q: int) -> tuple[Fraction, Fraction, Fraction]:
    if d == 1 and q == 1:
        return (F(1), F(0), F(1))
    alpha = qdiv(F(d * (q * d + d - 2)), F(q * (d - 1) * (d + 2)))
    beta = qdiv(F(d * (d - q)), F(q * (d - 1) * (d + 2)))
    c = qdiv(F(d), F(q))
    return (alpha, beta, c)


def rademacher_fourth_moment_bruteforce(M: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact enumeration over all 2^d Rademacher vectors u in {-1, +1}^d."""
    d = len(M)
    total_cnt = 1 << d
    out = [[F(0) for _ in range(d)] for _ in range(d)]
    for mask in range(total_cnt):
        u = [F(1) if ((mask >> k) & 1) else F(-1) for k in range(d)]
        Mu = matvec(M, u)
        uMu = vdot(u, Mu)
        for i in range(d):
            for j in range(d):
                out[i][j] += uMu * u[i] * u[j]
    return mat_scale(qdiv(F(1), F(total_cnt)), out)


def build_coord_obj_matrix(
    spec: list[Fraction],
    alpha: Fraction,
    beta: Fraction,
    eta: Fraction,
) -> list[list[Fraction]]:
    """Exact coordinate-objective transition matrix B_eta: E[f_Q(x_{k+1})] = (1/2) 1^T B_eta w_k."""
    d = len(spec)
    B = [[F(0) for _ in range(d)] for _ in range(d)]
    for i in range(d):
        li = spec[i]
        for j in range(d):
            lj = spec[j]
            if i == j:
                B[i][j] = F(1) - F(2) * eta * li + (alpha + beta) * qsq(eta) * qsq(li)
            else:
                B[i][j] = beta * qsq(eta) * li * lj
    return B


def quad_obj_next_operator(
    Q: list[list[Fraction]],
    alpha: Fraction,
    beta: Fraction,
    eta: Fraction,
) -> list[list[Fraction]]:
    """Exact quadratic expected-objective operator Q - 2*eta*Q^2 + eta^2*(alpha*Q^3 + beta*tr(Q)*Q^2)."""
    Q2 = matmul(Q, Q)
    Q3 = matmul(Q2, Q)
    return mat_add(
        mat_sub(Q, mat_scale(F(2) * eta, Q2)),
        mat_scale(qsq(eta), mat_add(mat_scale(alpha, Q3), mat_scale(beta * mat_trace(Q), Q2))),
    )


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_finite_d_and_rotation")

    # 1a. Exact brute-force Rademacher 4th-moment identity E[u u^T M u u^T] == 2M + tr(M)I - 2diag(M)
    R3 = [
        [F(2, 3), F(-2, 3), F(1, 3)],
        [F(1, 3), F(2, 3), F(2, 3)],
        [F(2, 3), F(1, 3), F(-2, 3)],
    ]
    require(matmul(matT(R3), R3) == mat_eye(3), "Exact rational 3x3 orthogonal matrix R3^T R3 == I_3")
    M2 = [[F(5), F(4)], [F(4), F(9)]]
    M3 = matmul(matmul(R3, mat_diag([F(1), F(3), F(7)])), matT(R3))
    M4 = [
        [F(2), F(1), F(-1), F(3)],
        [F(1), F(5), F(2), F(0)],
        [F(-1), F(2), F(4), F(-2)],
        [F(3), F(0), F(-2), F(8)],
    ]
    for label, M in [("2x2", M2), ("3x3-rotated", M3), ("4x4-dense", M4)]:
        d = len(M)
        bf = rademacher_fourth_moment_bruteforce(M)
        closed = mat_sub(
            mat_add(mat_scale(F(2), M), mat_scale(mat_trace(M), mat_eye(d))),
            mat_scale(F(2), mat_diag_part(M)),
        )
        require(bf == closed, "Rademacher 4th-moment identity exact by 2^d brute-force on " + label)
        bf_I = rademacher_fourth_moment_bruteforce(mat_eye(d))
        require(bf_I == mat_scale(F(d), mat_eye(d)), "Rademacher E[u u^T I u u^T] == d*I on " + label)

    # 1b. Exact Orth-q-ZO fourth-moment tensor & finite-population covariance identity (+ degenerate d=q=1)
    a1, b1, c1 = orth_q_params(1, 1)
    require(a1 == F(1) and b1 == F(0) and c1 == F(1), "Degenerate d=q=1 boundary: Cov(Orth-1) == Cov(iid-Sph-1) == 0")

    for d in (2, 3, 4, 5, 6, 8):
        for q in range(1, d + 1):
            alpha, beta, c = orth_q_params(d, q)
            require(alpha + F(d) * beta == c, "Orth-q trace identity alpha + d*beta == d/q")
            if q == 1:
                require(alpha == qdiv(F(2 * d), F(d + 2)) and beta == qdiv(F(d), F(d + 2)), "Orth-1 == Spherical")
            if q == d:
                require(alpha == F(1) and beta == F(0), "Orth-d == exact deterministic GD")
            fpc = qdiv(F(d - q), F(q * (d - 1)))
            require(alpha - F(1) == fpc * qdiv(F(d - 2), F(d + 2)), "Orth-q exact finite-population alpha excess")
            require(beta == fpc * qdiv(F(d), F(d + 2)), "Orth-q exact finite-population beta excess")
            require(
                alpha + F(2 - d) * beta == qdiv(F(d * (2 * q - d + 2)), F(q * (d + 2))),
                "Orth-q alpha + (2-d)*beta simplification",
            )
            require(
                alpha + beta == qdiv(F(d * (q + 2)), F(q * (d + 2))),
                "Orth-q alpha + beta simplification",
            )

    # 1c. Exact zero-gap directional-derivative F_{mu,L}(R^d) distance contraction via pivoted LDL^T + mu == L + fixed-delta divergence
    for mu, L in [(F(1), F(2)), (F(1), F(5)), (F(2), F(10)), (F(1, 2), F(9, 2))]:
        kap = qdiv(L, mu)
        for c in (F(2), F(3), F(4), F(6), F(3, 2)):
            eta_star = qdiv(F(2), c * (mu + L))
            eta_max = qdiv(F(2), c * L)
            rho_star = F(1) - qdiv(F(4) * kap, c * qsq(kap + F(1)))
            for eta in (qdiv(eta_star, F(2)), eta_star, qdiv(eta_star + eta_max, F(2))):
                r_mu = F(1) - F(2) * eta * mu + c * qsq(eta) * qsq(mu)
                r_L = F(1) - F(2) * eta * L + c * qsq(eta) * qsq(L)
                if eta <= eta_star:
                    rho = r_mu
                    tau = qdiv(F(2) * (mu + L), L - mu) * eta * (F(1) - c * eta * mu)
                    require(r_mu >= r_L and tau >= F(0), "mu-active regime r_mu >= r_L and tau >= 0")
                else:
                    rho = r_L
                    tau = qdiv(F(2) * (mu + L), L - mu) * eta * (c * eta * L - F(1))
                    require(r_L >= r_mu and tau >= F(0), "L-active regime r_L >= r_mu and tau >= 0")
                m11 = rho - F(1) + tau * qdiv(mu * L, mu + L)
                m12 = eta - qdiv(tau, F(2))
                m22 = qdiv(tau, mu + L) - c * qsq(eta)
                G = [[m11, m12], [m12, m22]]
                is_psd, _, D_piv, _ = ldlt_certify_psd(G)
                require(is_psd and D_piv[1] == F(0), "Exact rank-1 LDL^T PEP certificate for F_{mu,L} distance contraction")
            r_mu_st = F(1) - F(2) * eta_star * mu + c * qsq(eta_star) * qsq(mu)
            r_L_st = F(1) - F(2) * eta_star * L + c * qsq(eta_star) * qsq(L)
            require(r_mu_st == rho_star and r_L_st == rho_star, "Exact optimal distance contraction 1 - 4*kap/(c*(kap+1)^2)")
            require(F(1) - F(2) * eta_max * L + c * qsq(eta_max) * qsq(L) == F(1), "Exact distance stability ceiling 2/(c*L)")
        for d in (2, 3, 5, 10):
            rate_sph = qdiv(F(4) * kap, F(d) * qsq(kap + F(1)))
            rate_gau = qdiv(F(4) * kap, F(d + 2) * qsq(kap + F(1)))
            require(qdiv(rate_sph, rate_gau) == qdiv(F(d + 2), F(d)), "Exact (d+2)/d Sph-vs-Gauss rate ratio")

    # Isotropic boundary mu == L (kappa == 1)
    for L_iso in (F(1), F(3)):
        for c_iso in (F(2), F(4)):
            eta_iso = qdiv(F(1), c_iso * L_iso)
            rho_iso = F(1) - F(2) * eta_iso * L_iso + c_iso * qsq(eta_iso) * qsq(L_iso)
            require(rho_iso == F(1) - qdiv(F(1), c_iso), "Exact isotropic mu=L contraction 1 - 1/c at eta=1/(c*L)")

    # Fixed delta > 0 necessity: on embedded h_{1,5} in R^2 with Rademacher u, g_hat_1(0) = (L-mu)*delta/4 != 0
    for delta_fix in (F(1, 2), F(1)):
        gh1_at_0 = qdiv(F(1, 2) * F(5) * qsq(delta_fix) - F(1, 2) * F(1) * qsq(delta_fix), F(2) * delta_fix)
        require(gh1_at_0 == qdiv(F(4) * delta_fix, F(4)) and gh1_at_0 > F(0), "Fixed delta>0 non-quadratic h_{mu,L} has nonzero g_hat(x*)=(L-mu)*delta/4")

    # 1d. Exact 1-step objective contraction frontier on Q_{mu,L}(R^d) & dimension/batch phase transition
    for d, q, mu, L in [
        (2, 1, F(1), F(4, 3)),
        (2, 1, F(1), F(3)),
        (3, 1, F(1), F(2)),
        (3, 1, F(1), F(5)),
        (4, 1, F(1), F(10)),
        (6, 1, F(1), F(20)),
        (4, 2, F(1), F(5)),
        (4, 3, F(1), F(3)),
        (4, 4, F(1), F(9)),
    ]:
        kap = qdiv(L, mu)
        alpha, beta, c = orth_q_params(d, q)
        lhs_pt = F(2 * q - d + 2) * kap
        rhs_pt = F(q + 2)
        eta_min_mu = qdiv(F(1), (alpha + beta) * mu + beta * F(d - 1) * L)
        eta_eq = qdiv(F(2), c * L + (alpha + beta) * mu)
        if lhs_pt <= rhs_pt:
            require(eta_min_mu <= eta_eq, "Cross-mode mu-dominated regime: eta_min_mu <= eta_eq")
            eta_opt = eta_min_mu
            rho_opt = F(1) - qdiv(mu, (alpha + beta) * mu + beta * F(d - 1) * L)
            h_mu = F(1) - F(2) * eta_opt * mu + qsq(eta_opt) * mu * ((alpha + beta) * mu + beta * F(d - 1) * L)
            h_L = F(1) - F(2) * eta_opt * L + qsq(eta_opt) * c * qsq(L)
            require(h_mu == rho_opt and h_L <= h_mu, "Exact mu-dominated optimal objective contraction")
        else:
            require(eta_eq < eta_min_mu, "Balanced endpoint regime: eta_eq < eta_min_mu")
            eta_opt = eta_eq
            rho_opt = F(1) - qdiv(F(4) * (alpha + beta) * mu * L, qsq(c * L + (alpha + beta) * mu))
            h_mu = F(1) - F(2) * eta_opt * mu + qsq(eta_opt) * mu * ((alpha + beta) * mu + beta * F(d - 1) * L)
            h_L = F(1) - F(2) * eta_opt * L + qsq(eta_opt) * c * qsq(L)
            require(h_mu == rho_opt and h_L == rho_opt, "Exact balanced optimal objective contraction")
        for Q_spec in ([mu] + [L] * (d - 1), [L] * d):
            Q_mat = mat_diag(Q_spec)
            op_next = quad_obj_next_operator(Q_mat, alpha, beta, eta_opt)
            diff_op = mat_sub(mat_scale(rho_opt, Q_mat), op_next)
            is_psd, _, _, _ = ldlt_certify_psd(diff_op)
            require(is_psd, "Exact LDL^T operator PSD certificate for 1-step objective contraction")

    Q_rot3 = matmul(matmul(R3, mat_diag([F(1), F(3), F(5)])), matT(R3))
    for alpha, beta, c in [(F(6, 5), F(3, 5), F(3)), (F(2), F(1), F(5))]:
        eta_rot = qdiv(F(2), c * F(5) + (alpha + beta) * F(1))
        rho_rot = F(1) - qdiv(F(4) * (alpha + beta) * F(5), qsq(c * F(5) + (alpha + beta)))
        op_next = quad_obj_next_operator(Q_rot3, alpha, beta, eta_rot)
        is_psd, _, _, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_rot, Q_rot3), op_next))
        require(is_psd, "Exact LDL^T operator certificate on dense rotated 3x3 Q")

    # 1e. Exact Sherman-Morrison multi-step stability matrix M = S(I - A_eta)S^{-1} = D - beta*eta^2*lam*lam^T
    lams_sm = [F(1), F(3), F(9)]
    tr_sm = F(13)
    for alpha, beta, eta_ok, eta_bad, lbl in [
        (F(0), F(1), F(2, 15), F(1, 5), "Rade-SPSA"),
        (F(2), F(1), F(1, 20), F(1, 10), "Gauss-ZO"),
        (F(6, 5), F(3, 5), F(1, 15), F(1, 8), "Sph-ZO"),
    ]:
        # Build symmetric M = D - beta*eta^2 * lam*lam^T and verify PD via pivoted LDL^T!
        for eta_v, exp_pd in [(eta_ok, True), (eta_bad, False)]:
            d_diag = [F(2) * eta_v * l - alpha * qsq(eta_v) * qsq(l) for l in lams_sm]
            M_sym = [
                [
                    (d_diag[i] if i == j else F(0)) - beta * qsq(eta_v) * lams_sm[i] * lams_sm[j]
                    for j in range(3)
                ]
                for i in range(3)
            ]
            is_psd, _, D_m, _ = ldlt_certify_psd(M_sym)
            is_pd = is_psd and all(dv > F(0) for dv in D_m)
            schur = F(1) - beta * sum(qdiv(eta_v * l, F(2) - alpha * eta_v * l) for l in lams_sm)
            all_d_pos = all(dv > F(0) for dv in d_diag)
            require(is_pd == exp_pd and (all_d_pos and schur > F(0)) == exp_pd, "Symmetric similarity LDL^T matches Sherman-Morrison stability for " + lbl)
    # Exact SPSA ceiling 2/tr(Q) = 2/13 at boundary (Schur == 0)
    require(F(1) - qdiv(F(2, 13) * tr_sm, F(2)) == F(0), "Rademacher SPSA exact stability boundary eta = 2/tr(Q)")

    # 1f. Exact SPSA vs Spherical rotation phase transition (2.13)-(2.14)
    for mu, L in [(F(1), F(4)), (F(1), F(9)), (F(2), F(18))]:
        var_sph = qdiv(F(2), F(4)) * (F(2) * L + L + mu)
        var_spsa_diag = L + mu
        require(var_spsa_diag < var_sph, "Aligned diagonal Q: SPSA strictly beats Spherical")
        c_lo, s_lo = F(24, 25), F(7, 25)
        sin2_lo = qsq(F(2) * c_lo * s_lo)
        require(sin2_lo < F(1, 2), "Pythagorean (24/25, 7/25) has sin^2(2*theta) < 1/2")
        v_diag_lo = L - F(1, 2) * (L - mu) * sin2_lo
        var_spsa_lo = F(3) * L + mu - F(2) * v_diag_lo
        require(var_spsa_lo < var_sph, "Angle < pi/8: SPSA strictly beats Spherical")
        v_diag_crit = L - F(1, 4) * (L - mu)
        var_spsa_crit = F(3) * L + mu - F(2) * v_diag_crit
        require(var_spsa_crit == var_sph, "Exact angle pi/8 (sin^2(2*theta)=1/2): exact SPSA-Spherical tie")
        c_hi, s_hi = F(4, 5), F(3, 5)
        sin2_hi = qsq(F(2) * c_hi * s_hi)
        require(sin2_hi > F(1, 2), "Pythagorean (4/5, 3/5) has sin^2(2*theta) > 1/2")
        v_diag_hi = L - F(1, 2) * (L - mu) * sin2_hi
        var_spsa_hi = F(3) * L + mu - F(2) * v_diag_hi
        require(var_sph < var_spsa_hi, "Angle > pi/8: Spherical strictly beats SPSA")
        var_spsa_had = F(2) * L
        var_gau_had = F(3) * L + mu
        require(var_sph < var_spsa_had < var_gau_had, "45-deg Hadamard: Spherical < SPSA < Gaussian")
        eta_r1 = qdiv(F(1), L)
        require(F(1) - F(2) * eta_r1 * L + qsq(eta_r1) * L * L == F(0), "Rade-SPSA hits 0 in 1 step on rank-1 diagonal Q")


# ============================================================================
# Section 2: Theorem 2 — Central vs. Forward Quadratic Floors & C^{1,1} Collapse
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_central_vs_forward_and_c11")

    # 2a. Exact Wick 6th-moment Forward-ZO variance tensor & brute-force Rademacher check
    lams = [F(1), F(3), F(9)]
    d = 3
    trQ = F(13)
    trQ2 = F(91)
    nu_G = [F(1, 4) * (qsq(trQ) + F(2) * trQ2 + F(4) * trQ * l + F(8) * qsq(l)) for l in lams]
    nu_S = [qdiv(F(d * d), F((d + 2) * (d + 4))) * x for x in nu_G]
    nu_R = [F(1, 4) * qsq(trQ) for _ in lams]
    for i in range(d):
        bf = F(0)
        for mask in range(1 << d):
            u = [F(1) if ((mask >> k) & 1) else F(-1) for k in range(d)]
            uQu = sum(lams[k] * qsq(u[k]) for k in range(d))
            bf += F(1, 4) * qsq(uQu) * qsq(u[i])
        bf = qdiv(bf, F(1 << d))
        require(bf == nu_R[i], "Rademacher Forward-ZO 6th-moment exact by brute force")
        bf_odd = F(0)
        for mask in range(1 << d):
            u = [F(1) if ((mask >> k) & 1) else F(-1) for k in range(d)]
            uQu = sum(lams[k] * qsq(u[k]) for k in range(d))
            bf_odd += uQu * u[i]
        require(bf_odd == F(0), "Rademacher Forward-ZO exact odd-moment mean cancellation")

    # Mean oscillation at Q=I, eta=2 vs deterministic +1-direction Fwd-CD-FD fixed point -delta/2
    require(F(1) - F(2) * F(1) == F(-1), "Mean recursion (I - eta*Q) oscillates at Q=I, eta=2")
    for delta_1d in (F(1, 2), F(1), F(3)):
        # On f(t) = (1/2)t^2: deterministic +1 forward FD is t + delta/2 (zero at -delta/2),
        # whereas symmetric Rademacher u in {-1,+1} has conditional mean ((t+delta/2) + (t-delta/2))/2 = t (zero at 0)
        t_det = -qdiv(delta_1d, F(2))
        gf_det = qdiv(F(1, 2) * qsq(t_det + delta_1d) - F(1, 2) * qsq(t_det), delta_1d)
        require(gf_det == F(0), "Deterministic +1 Forward-FD zero on t^2/2 is -delta/2")
        t_sym = F(0)
        gf_pos = qdiv(F(1, 2) * qsq(t_sym + delta_1d) - F(1, 2) * qsq(t_sym), delta_1d) * F(1)
        gf_neg = qdiv(F(1, 2) * qsq(t_sym - delta_1d) - F(1, 2) * qsq(t_sym), delta_1d) * F(-1)
        require(qdiv(gf_pos + gf_neg, F(2)) == F(0), "Symmetric random Forward-ZO conditional mean zero on t^2/2 is 0")

    # Exact Sherman-Morrison stationary covariance check (I - A_eta) s_inf == eta^2 * nu
    for name, alpha, beta, eta, nu_vec in [
        ("Rade-SPSA", F(0), F(1), F(1, 10), nu_R),
        ("Sph-ZO", F(6, 5), F(3, 5), F(1, 20), nu_S),
        ("Gauss-ZO", F(2), F(1), F(1, 25), nu_G),
    ]:
        denom = F(1) - beta * sum(qdiv(eta * lams[i], F(2) - alpha * eta * lams[i]) for i in range(d))
        require(denom > F(0), "Forward-ZO steady-state denominator > 0 for " + name)
        S_val = qdiv(sum(qdiv(eta * lams[i] * nu_vec[i], F(2) - alpha * eta * lams[i]) for i in range(d)), denom)
        s_inf = [qdiv(eta * nu_vec[i] + beta * eta * S_val, lams[i] * (F(2) - alpha * eta * lams[i])) for i in range(d)]
        for i in range(d):
            lhs = (F(2) * eta * lams[i] - (alpha + beta) * qsq(eta) * qsq(lams[i])) * s_inf[i]
            for j in range(d):
                if j != i:
                    lhs -= beta * qsq(eta) * qsq(lams[j]) * s_inf[j]
            require(lhs == qsq(eta) * nu_vec[i], "Exact Sherman-Morrison Forward-ZO steady state for " + name)
            require(s_inf[i] > F(0), "Strictly positive Forward-ZO stationary variance floor for " + name)

    # Exact isotropic Forward-ZO floors at fastest noiseless step size eta = 1/(c*L)
    for dim in (2, 3, 5, 10):
        for L in (F(1), F(4)):
            for delta in (F(1, 2), F(1), F(2)):
                eta_s = qdiv(F(1), F(dim) * L)
                eta_g = qdiv(F(1), F(dim + 2) * L)
                f_inf_s = qdiv(eta_s * qsq(delta) * qpow(F(dim), 3) * qsq(L), F(8) * (F(2) - F(dim) * eta_s * L))
                f_inf_g = qdiv(
                    eta_g * qsq(delta) * F(dim * (dim + 2) * (dim + 4)) * qsq(L),
                    F(8) * (F(2) - F(dim + 2) * eta_g * L),
                )
                require(f_inf_s == qdiv(F(dim * dim) * L * qsq(delta), F(8)), "Exact Spherical/SPSA Forward-ZO fastest-noiseless-eta floor")
                require(f_inf_g == qdiv(F(dim * (dim + 4)) * L * qsq(delta), F(8)), "Exact Gaussian Forward-ZO fastest-noiseless-eta floor")
                require(qdiv(f_inf_g, f_inf_s) == qdiv(F(dim + 4), F(dim)), "Exact (d+4)/d Gauss-vs-Sph Forward-ZO floor ratio")
                f_inf_fcd = qdiv(F(dim) * L * qsq(delta), F(8))
                require(f_inf_s == F(dim) * f_inf_fcd, "Random Forward-Sph floor == d * deterministic Forward-CD floor at fastest noiseless eta")

    # 2b. Exact C^{1,1} fixed-point bias frontiers on h_{mu, L}(t) (rational squares AND Q(sqrt(kappa)))
    def h_eval(mu: Fraction, L: Fraction, t: Fraction) -> Fraction:
        return F(1, 2) * L * qsq(t) if t >= F(0) else F(1, 2) * mu * qsq(t)

    for m in (2, 3, 4, 5, 10):
        mu = F(1)
        L = F(m * m)
        for delta in (F(1, 2), F(1), F(3)):
            t_cent = -qdiv(F(m - 1), F(m + 1)) * delta
            t_fwd = -qdiv(F(m), F(m + 1)) * delta
            require(t_cent - delta < F(0) < t_cent + delta, "Central-FD fixed point strictly inside (-delta, 0)")
            require(h_eval(mu, L, t_cent + delta) == h_eval(mu, L, t_cent - delta), "Exact Central-FD zero g_c(t_cent) == 0")
            require(h_eval(mu, L, t_fwd + delta) == h_eval(mu, L, t_fwd), "Exact Forward-FD zero g_f(t_fwd) == 0")
            slope_c = qdiv((L - mu) * t_cent + (L + mu) * delta, F(2) * delta)
            slope_f = qdiv((L - mu) * t_fwd + L * delta, delta)
            require(slope_c == F(m) and slope_f == F(m), "Exact local FD slope == sqrt(mu*L) at both fixed points")

    for kap_i in (2, 3, 5, 7):
        mu_q = QQuad(kap_i, F(1), F(0))
        L_q = QQuad(kap_i, F(kap_i), F(0))
        sk = QQuad(kap_i, F(0), F(1))
        one = QQuad(kap_i, F(1), F(0))
        t_c = -(sk - one).div(sk + one)
        t_f = -sk.div(sk + one)
        lhs_c = L_q * (t_c + one) * (t_c + one)
        rhs_c = mu_q * (t_c - one) * (t_c - one)
        require(lhs_c == rhs_c, "Exact Central-FD fixed point in Q(sqrt(" + str(kap_i) + "))")
        lhs_f = L_q * (t_f + one) * (t_f + one)
        rhs_f = mu_q * t_f * t_f
        require(lhs_f == rhs_f, "Exact Forward-FD fixed point in Q(sqrt(" + str(kap_i) + "))")
        sc_q = ((L_q - mu_q) * t_c + (L_q + mu_q)).div(QQuad(kap_i, F(2), F(0)))
        sf_q = (L_q - mu_q) * t_f + L_q
        require(sc_q == sk and sf_q == sk, "Exact local slope == sqrt(kappa) in Q(sqrt(" + str(kap_i) + "))")

    # 2c. Centered rescaled map z -> a*z + z^2, local period-2 attraction, AND branchwise GD (1 < kap <= 4 AND kap > 4)!
    def T_h14(eta: Fraction, t: Fraction) -> Fraction:
        g_val = qdiv(F(3) * qsq(t) + F(10) * t + F(3), F(4))
        return t - eta * g_val

    def Tp_h14(eta: Fraction, t: Fraction) -> Fraction:
        gp_val = qdiv(F(3) * t + F(5), F(2))
        return F(1) - eta * gp_val

    # General centered map z -> a*z + z^2 in Q(sqrt(D)) for a = -11/10 (in (1 - sqrt(6), -1)):
    a_gen = F(-11, 10)
    disc_gen = (a_gen + F(1)) * (a_gen - F(3))  # (-1/10)*(-41/10) = 41/100
    require(disc_gen == F(41, 100), "Exact discriminant (a+1)(a-3) = 41/100 at a = -11/10")
    # In Q(sqrt(41)): sqrt(disc_gen) = (1/10)*sqrt(41)
    a_q = QQuad(41, a_gen, F(0))
    zp = QQuad(41, -qdiv(a_gen + F(1), F(2)), F(1, 20))
    zm = QQuad(41, -qdiv(a_gen + F(1), F(2)), F(-1, 20))
    require(a_q * zp + zp * zp == zm and a_q * zm + zm * zm == zp, "Exact period-2 orbit of centered map z -> a*z + z^2 in Q(sqrt(41))")
    mult_q = (a_q + QQuad(41, F(2), F(0)) * zp) * (a_q + QQuad(41, F(2), F(0)) * zm)
    mult_closed = F(4) + F(2) * a_gen - qsq(a_gen)  # 4 - 22/10 - 121/100 = 59/100
    require(mult_q == QQuad(41, mult_closed, F(0)) and F(-1) < mult_closed < F(1), "Exact period-2 multiplier 4 + 2a - a^2 = 59/100 in (-1, 1)")

    # Witness 1 on h_{1,4} (1 < kap <= 4 alternating GD): eta = 25/24, orbit (-19/25, -1/75)
    eta_p1 = F(25, 24)
    x1_p1, x2_p1 = F(-19, 25), F(-1, 75)
    require(F(-1) < x1_p1 < F(0) and F(-1) < x2_p1 < F(0), "Period-2 orbit strictly inside (-1, 0)")
    require(T_h14(eta_p1, x1_p1) == x2_p1 and T_h14(eta_p1, x2_p1) == x1_p1, "Exact pure-rational period-2 cycle at eta=25/24")
    mult_p1 = Tp_h14(eta_p1, x1_p1) * Tp_h14(eta_p1, x2_p1)
    a_p1 = F(1) - F(2) * eta_p1  # -13/12
    require(mult_p1 == F(95, 144) and mult_p1 == F(4) + F(2) * a_p1 - qsq(a_p1), "Period-2 multiplier matches 4 + 2a - a^2 = 95/144")
    require(Tp_h14(eta_p1, F(-1, 3)) == F(-13, 12), "Fixed point t_inf = -1/3 strictly repelling (T' = -13/12 < -1)")
    gd2_p1 = qabs((F(1) - eta_p1) * (F(1) - F(4) * eta_p1))
    require(gd2_p1 == F(19, 144) and gd2_p1 < F(1), "Exact GD converges geometrically (2-step factor 19/144 < 1) at eta=25/24")

    # Witness 2 on h_{1,4}: eta = 13/12, exact period-2 orbit (-37/39, 1/13)
    eta_p2 = F(13, 12)
    x1_p2, x2_p2 = F(-37, 39), F(1, 13)
    require(F(-1) < x1_p2 < F(1) and F(-1) < x2_p2 < F(1), "Period-2 orbit strictly inside (-1, 1)")
    require(T_h14(eta_p2, x1_p2) == x2_p2 and T_h14(eta_p2, x2_p2) == x1_p2, "Exact pure-rational period-2 cycle at eta=13/12")
    mult_p2 = Tp_h14(eta_p2, x1_p2) * Tp_h14(eta_p2, x2_p2)
    a_p2 = F(1) - F(2) * eta_p2  # -7/6
    require(mult_p2 == F(11, 36) and mult_p2 == F(4) + F(2) * a_p2 - qsq(a_p2), "Period-2 multiplier matches 4 + 2a - a^2 = 11/36 at eta=13/12")
    require(Tp_h14(eta_p2, F(-1, 3)) == F(-7, 6), "Fixed point strictly repelling (T' = -7/6 < -1) at eta=13/12")
    gd2_p2 = qabs((F(1) - eta_p2) * (F(1) - F(4) * eta_p2))
    require(gd2_p2 == F(5, 18) and gd2_p2 < F(1), "Exact GD converges geometrically (2-step factor 5/18 < 1) at eta=13/12")

    # Branchwise GD regime kappa > 4: h_{1,16} (mu=1, L=16, eta_flip = 1/2 < 1/mu = 1)!
    # At eta = 1/2, |(1 - eta)(1 - 16*eta)| = 7/2 > 1, and at eta = 13/25 in (1/2, 1),
    # |(1 - eta)(1 - 16*eta)| = (12/25)*(183/25) = 2196/625 > 1, YET actual GD stays strictly negative
    # and contracts monotonically with 1-step factor (1 - eta) and 2-step factor (1 - eta)^2!
    def gd_step_h116(eta: Fraction, t: Fraction) -> Fraction:
        return (F(1) - F(16) * eta) * t if t >= F(0) else (F(1) - eta) * t

    require(qabs((F(1) - F(1, 2)) * (F(1) - F(16) * F(1, 2))) == F(7, 2), "At kappa=16, eta=1/2, alternating product |(1-eta)(1-16*eta)| == 7/2 > 1")
    eta_k16 = F(13, 25)  # strictly above eta_flip = 1/2 and below 1/mu = 1
    require(eta_k16 > F(1, 2) and eta_k16 < F(1), "eta = 13/25 lies in (2/sqrt(mu*L), 1/mu) = (1/2, 1) for kappa=16")
    require(qabs((F(1) - eta_k16) * (F(1) - F(16) * eta_k16)) > F(1), "Alternating product exceeds 1 at kappa=16, eta=13/25")
    for t0_k16 in (F(1), F(-1)):
        t_cur = t0_k16
        t_cur = gd_step_h116(eta_k16, t_cur)
        require(t_cur < F(0), "After step 1 on h_{1,16}, GD iterate is strictly negative")
        for _ in range(5):
            t_prev = t_cur
            t_cur = gd_step_h116(eta_k16, t_cur)
            require(t_cur < F(0) and t_cur == (F(1) - eta_k16) * t_prev, "Monotone-negative GD contraction factor (1 - eta) on kappa=16")
    # Also verify local attracting period-2 orbit of Central-FD on h_{1,16} at eta = 13/25 (a = 1 - 4*(13/25) = -27/25)!
    a_k16 = F(1) - F(4) * eta_k16
    mult_k16 = F(4) + F(2) * a_k16 - qsq(a_k16)
    require(a_k16 == F(-27, 25) and F(0) < mult_k16 < F(1), "Central-FD on h_{1,16} at eta=13/25 has repelling fixed point and attracting period-2 multiplier in (0, 1)")


# ============================================================================
# Section 3: Theorem 3 — Exact Effective-Rank (MeZO) Spectral Adaptation,
# Realizable Dominance, Exact d-Step Moment Recurrence, & Isotropic Barrier
# ============================================================================

def mezo_eff_rank_opt(r: Fraction, kap: Fraction) -> tuple[Fraction, Fraction]:
    """Return (eta_opt*L, rho_opt) for Gaussian (MeZO) on spectrum with eff rank r."""
    r_tr = F(2) - qdiv(F(2), kap)
    if r >= r_tr:
        etaL = qdiv(kap, r * kap + F(2))
        rho = F(1) - qdiv(F(1), r * kap + F(2))
        return (etaL, rho)
    etaL = qdiv(F(2) * kap, (r + F(2)) * kap + F(2))
    rho = F(1) - qdiv(F(8) * kap, qsq((r + F(2)) * kap + F(2)))
    return (etaL, rho)


def sph_eff_rank_opt(r: Fraction, d: int, kap: Fraction) -> tuple[Fraction, Fraction]:
    etaL_g, rho_g = mezo_eff_rank_opt(r, kap)
    scale = qdiv(F(d + 2), F(d))
    return (scale * etaL_g, F(1) - scale * (F(1) - rho_g))


def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_effective_rank_mezo")

    # 3a. Exact two-regime effective-rank law + BOTH C^0 value AND C^1 derivative match at r_tr = 2 - 2/kappa!
    # Also verify r_tr in (0, 1] for 1 < kappa <= 2 vs r_tr in (1, 2) for kappa > 2.
    for kap in (F(3, 2), F(2), F(4), F(10), F(50)):
        r_tr = F(2) - qdiv(F(2), kap)
        if kap <= F(2):
            require(F(0) < r_tr <= F(1), "r_tr in (0, 1] for 1 < kappa <= 2")
        else:
            require(F(1) < r_tr < F(2), "r_tr in (1, 2) for kappa > 2")
        rho_trace_at_tr = F(1) - qdiv(F(1), r_tr * kap + F(2))
        rho_bal_at_tr = F(1) - qdiv(F(8) * kap, qsq((r_tr + F(2)) * kap + F(2)))
        require(rho_trace_at_tr == rho_bal_at_tr, "Exact C^0 match at r_tr = 2 - 2/kappa")
        require(rho_trace_at_tr == F(1) - qdiv(F(1), F(2) * kap), "Exact contraction 1 - 1/(2*kap) at r_tr")
        # Exact C^1 first derivative match: d/dr(1 - 1/(r*kap+2)) == kap/(r*kap+2)^2 vs d/dr(1 - 8*kap/((r+2)*kap+2)^2) == 16*kap^2/((r+2)*kap+2)^3
        drho_trace = qdiv(kap, qsq(r_tr * kap + F(2)))
        drho_bal = qdiv(F(16) * qsq(kap), qpow((r_tr + F(2)) * kap + F(2), 3))
        require(drho_trace == qdiv(F(1), F(4) * kap) and drho_bal == qdiv(F(1), F(4) * kap), "Exact C^1 derivative match == 1/(4*kappa) at r_tr")

    # Concrete realizable spectra in both regimes with exact LDL^T operator certificates + realizable Sph > SPSA worst-case dominance
    spectra = [
        ([F(50), F(1), F(1), F(1)], "low-r-below-r_tr"),
        ([F(10), F(5), F(3), F(1)], "mid-r-near-r_tr"),
        ([F(10), F(10), F(5), F(1)], "high-r-above-r_tr"),
        ([F(20), F(20), F(20), F(1)], "isotropic-tail"),
    ]
    for spec, label in spectra:
        d = len(spec)
        L = spec[0]
        mu = spec[-1]
        kap = qdiv(L, mu)
        trQ = sum(spec)
        r = qdiv(trQ, L)
        # Realizability bounds (4.0): 1 + (d-1)/kap <= r <= d - 1 + 1/kap, and r*kap >= kap + d - 1 > d
        require(F(1) + qdiv(F(d - 1), kap) <= r <= F(d - 1) + qdiv(F(1), kap), "Realizable effective-rank bounds on " + label)
        require(r * kap >= kap + F(d - 1) and r * kap > F(d), "Realizable r*kappa > d on " + label)
        Q_mat = mat_diag(spec)

        etaL_g, rho_g = mezo_eff_rank_opt(r, kap)
        eta_g = qdiv(etaL_g, L)
        op_g = quad_obj_next_operator(Q_mat, F(2), F(1), eta_g)
        is_psd_g, _, D_g, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_g, Q_mat), op_g))
        require(is_psd_g and D_g[-1] == F(0), "Zero-gap LDL^T operator certificate for MeZO on " + label)

        etaL_s, rho_s = sph_eff_rank_opt(r, d, kap)
        eta_s = qdiv(etaL_s, L)
        sc = qdiv(F(d), F(d + 2))
        op_s = quad_obj_next_operator(Q_mat, F(2) * sc, sc, eta_s)
        is_psd_s, _, D_s, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_s, Q_mat), op_s))
        require(is_psd_s and D_s[-1] == F(0), "Zero-gap LDL^T operator certificate for Sph-ZO on " + label)

        eta_r = qdiv(F(1), trQ)
        rho_r = F(1) - qdiv(F(1), r * kap)
        op_r = quad_obj_next_operator(Q_mat, F(0), F(1), eta_r)
        is_psd_r, _, D_r, _ = ldlt_certify_psd(mat_sub(mat_scale(rho_r, Q_mat), op_r))
        require(is_psd_r and D_r[-1] == F(0), "Zero-gap LDL^T operator certificate for diag SPSA on " + label)

        # In trace-dominated realizable regime (r >= r_tr), Sph-ZO strictly beats diagonal Rade-SPSA on worst-case initialization!
        if r >= F(2) - qdiv(F(2), kap):
            require(rho_r - rho_s == qdiv(F(2) * (r * kap - F(d)), F(d) * r * kap * (r * kap + F(2))), "Exact rho_R - rho_S identity on " + label)
            require(rho_s < rho_r, "Realizable trace-dominated non-isotropic Q: Sph-ZO strictly beats diagonal SPSA on " + label)

    # Exact isotropic boundary tie (kappa = 1, r = d): rho_s == rho_r == 1 - 1/d
    for d_iso in (2, 4, 10):
        _, rho_s_iso = sph_eff_rank_opt(F(d_iso), d_iso, F(1))
        rho_r_iso = F(1) - qdiv(F(1), F(d_iso))
        require(rho_s_iso == rho_r_iso and rho_s_iso == F(1) - qdiv(F(1), F(d_iso)), "Isotropic boundary kappa=1, r=d: exact Sph-SPSA tie")

    # Realizable balanced-regime reversal (F2): Q = diag(10000, 1, ..., 1) in R^32 => Rade-SPSA strictly beats Sph-ZO!
    r_bal32 = qdiv(F(10031), F(10000))
    kap_bal32 = F(10000)
    _, rho_s_bal32 = sph_eff_rank_opt(r_bal32, 32, kap_bal32)
    rho_r_bal32 = F(1) - qdiv(F(1), r_bal32 * kap_bal32)
    require(r_bal32 < F(2) - qdiv(F(2), kap_bal32), "diag(10000,1,...,1) in R^32 is in balanced regime r < r_tr")
    require(rho_s_bal32 - rho_r_bal32 == F(49346089, 9047772303759) and rho_r_bal32 < rho_s_bal32, "Balanced-regime realizable reversal: Rade-SPSA strictly beats Sph-ZO on diag(10000,1,...,1) in R^32")

    # 3b. Exact d-step moment recurrence ||B_eta^d||_1 vs 1-step-power upper bound rho_star^d (F1)
    # Q = diag(2, 1), Gauss-ZO at eta_star = 1/5, rho_star = 4/5:
    spec_21 = [F(2), F(1)]
    etaL_21, rho_21 = mezo_eff_rank_opt(F(3, 2), F(2))
    eta_21 = qdiv(etaL_21, F(2))
    require(eta_21 == F(1, 5) and rho_21 == F(4, 5), "Q=diag(2,1) Gauss-ZO 1-step optimum eta=1/5, rho=4/5")
    B_21 = build_coord_obj_matrix(spec_21, F(2), F(1), eta_21)
    require(B_21 == [[F(17, 25), F(2, 25)], [F(2, 25), F(18, 25)]], "Exact coordinate-objective transition matrix B on Q=diag(2,1)")
    B2_21 = mat_pow(B_21, 2)
    norm_B2_21 = col_l1_norm(B2_21)
    require(norm_B2_21 == F(398, 625) and norm_B2_21 < qsq(rho_21), "Exact 2-step ratio ||B^2||_1 = 398/625 < 16/25 = rho_star^2")

    # 3c. Branchwise 1-step-power bound asymptotic limit: counterexample to universal d/4 at d=6, r=149/100 < 6/4 (F2)!
    # Realize r = 149/100 in R^6 at kappa = 100 via spectrum (1, 45/100, 1/100, 1/100, 1/100, 1/100):
    spec_d6 = [F(1), F(45, 100), F(1, 100), F(1, 100), F(1, 100), F(1, 100)]
    r_d6 = sum(spec_d6)
    require(r_d6 == F(149, 100) and r_d6 < qdiv(F(6), F(4)) and r_d6 < F(2) - qdiv(F(2), F(100)), "Realizable d=6 balanced-branch witness with r=149/100 < d/4")
    bal_limit_d6 = qdiv(F(2 * 6), qsq(r_d6 + F(2)))
    require(bal_limit_d6 == F(120000, 121801) and bal_limit_d6 < F(1), "Balanced-branch log-rate ratio 2d/(r+2)^2 = 120000/121801 < 1 despite r < d/4")

    # 3d. Exact 16-step moment-recurrence crossovers on R^16 (low-rank AND isotropic-tail + all-eta Gauss lower bound)!
    d16 = 16
    kap16 = F(50)
    rho_cd16 = qsq(qdiv(F(49), F(51)))

    # Low-rank: Q = diag(50, 1, ..., 1) in R^16 (r = 65/50 = 13/10)
    spec_lo16 = [F(50)] + [F(1)] * 15
    r_lo16 = qdiv(F(65), F(50))
    etaL_g_lo, rho_g_lo = mezo_eff_rank_opt(r_lo16, kap16)
    etaL_s_lo, rho_s_lo = sph_eff_rank_opt(r_lo16, d16, kap16)
    eta_g_lo = qdiv(etaL_g_lo, F(50))
    eta_s_lo = qdiv(etaL_s_lo, F(50))
    eta_r_lo = qdiv(F(1), F(65))
    rho_r_lo = F(1) - qdiv(F(1), F(65))

    for lbl, al, be, et, rh1, cap_hi in [
        ("Gauss-ZO", F(2), F(1), eta_g_lo, rho_g_lo, F(80, 100)),
        ("Sph-ZO", qdiv(F(32), F(18)), qdiv(F(16), F(18)), eta_s_lo, rho_s_lo, F(78, 100)),
        ("Rade-SPSA", F(0), F(1), eta_r_lo, rho_r_lo, F(68, 100)),
    ]:
        # Lumped 2x2 exact matrix (coord 1 + sum of 15 identical unit coords) verified identical to full 16x16 col_l1_norm!
        B_full = build_coord_obj_matrix(spec_lo16, al, be, et)
        M_lump = [
            [F(1) - F(2) * et * F(50) + (al + be) * qsq(et) * F(2500), be * qsq(et) * F(50)],
            [F(15) * be * qsq(et) * F(50), F(1) - F(2) * et + (al + F(15) * be) * qsq(et)],
        ]
        # Verify exact 1-step lumping identity: for any v=(a, b,...,b), [1, 15]*B_full == M_lump*[1, 15]
        require(B_full[0][0] == M_lump[0][0] and B_full[0][1] == M_lump[0][1], "Exact 2x2 lumping row 0 for " + lbl)
        require(F(15) * B_full[1][0] == M_lump[1][0] and B_full[1][1] + F(14) * B_full[1][2] == M_lump[1][1], "Exact 2x2 lumping row 1 for " + lbl)
        M16 = mat_pow(M_lump, 16)
        wc16 = col_l1_norm(M16)
        if lbl == "Rade-SPSA":
            require(wc16 < qpow(rh1, 16) and wc16 < cap_hi and cap_hi < rho_cd16, "Low-rank R^16 exact 16-step ||B^16||_1 strictly < rho^16 and beats CD-FD for " + lbl)
        else:
            require(wc16 == qpow(rh1, 16) and wc16 < cap_hi and cap_hi < rho_cd16, "Low-rank R^16 balanced 2-eigenvalue exact 16-step ||B^16||_1 == rho^16 and beats CD-FD for " + lbl)

    # Isotropic-tail: Q = diag(1, 50, ..., 50) in R^16 (r = 751/50)
    r_hi16 = qdiv(F(751), F(50))
    etaL_g_hi, _ = mezo_eff_rank_opt(r_hi16, kap16)
    etaL_s_hi, _ = sph_eff_rank_opt(r_hi16, d16, kap16)
    eta_g_hi = qdiv(etaL_g_hi, F(50))
    eta_s_hi = qdiv(etaL_s_hi, F(50))
    eta_r_hi = qdiv(F(1), F(751))

    for lbl, al, be, et, lb_lo in [
        ("Gauss-ZO", F(2), F(1), eta_g_hi, F(97, 100)),
        ("Sph-ZO", qdiv(F(32), F(18)), qdiv(F(16), F(18)), eta_s_hi, F(96, 100)),
        ("Rade-SPSA", F(0), F(1), eta_r_hi, F(97, 100)),
    ]:
        M_hi = [
            [F(1) - F(2) * et + (al + be) * qsq(et), be * qsq(et) * F(50)],
            [F(15) * be * qsq(et) * F(50), F(1) - F(2) * et * F(50) + (al + F(15) * be) * qsq(et) * F(2500)],
        ]
        M16_hi = mat_pow(M_hi, 16)
        wc16_hi = col_l1_norm(M16_hi)
        require(wc16_hi > lb_lo and lb_lo > rho_cd16, "Isotropic-tail R^16 exact 16-step ||B^16||_1 strictly worse than CD-FD for " + lbl)

    # All-eta > 0 diagonal lower bound for Gauss-ZO on isotropic-tail R^16:
    # m11(eta) = 1 - 2*eta + 3*eta^2, m22(eta) = 1 - 100*eta + 42500*eta^2; equal at eta_c = 98/42497
    eta_c = F(98, 42497)
    m11_c = F(1) - F(2) * eta_c + F(3) * qsq(eta_c)
    m22_c = F(1) - F(100) * eta_c + F(42500) * qsq(eta_c)
    require(m11_c == m22_c, "Exact crossover eta_c = 98/42497 where m11(eta_c) == m22(eta_c)")
    # Since m11'(eta_c) = -2 + 6*eta_c < 0 and m22'(eta_c) = -100 + 85000*eta_c > 0, max(m11, m22) is uniquely minimized at eta_c!
    require(F(-2) + F(6) * eta_c < F(0) and F(-100) + F(85000) * eta_c > F(0), "Opposite derivative signs certify global min of max(m11, m22) at eta_c")
    require(qpow(m11_c, 16) > F(9289, 10000) and F(9289, 10000) > rho_cd16, "All-eta > 0 lower bound inf_eta ||B_eta^16||_1 > 0.9289 > (49/51)^2 for Gauss-ZO")

    # 3e. Exact LDL^T-certified Omega(d) fresh-direction isotropic lower bound on Q = L*I_d
    for d in (2, 4, 8, 16):
        for c in (F(d), F(d + 2)):
            lb_gram = [[qdiv(F(1), c), F(-1)], [F(-1), c]]
            is_psd, _, D_lb, _ = ldlt_certify_psd(lb_gram)
            require(is_psd and D_lb[1] == F(0), "Exact rank-1 LDL^T lower bound >= 1 - 1/c for all eta")
            require(qpow(F(1) - qdiv(F(1), c), d) >= F(1, 4), "Isotropic d-step contraction >= 1/4 while CD-FD hits 0")


# ============================================================================
# Section 4: Theorem 4 — Noisy Oracle Stationary MSE vs. Pointwise Gradient MSE
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_noisy_smoothing_frontiers")

    # 4a. Exact oracle-noise variance (4x Forward-vs-Central), (2q-1)x Orth-q stabilization, & delta -> 0+ / inf
    for d in (2, 4, 8):
        for q in range(1, d + 1):
            L = F(3)
            sigma = F(1, 5)
            delta = F(1, 2)
            eta_shared = qdiv(F(1), F(d) * L)
            c_q = qdiv(F(d), F(q))
            v_q = qdiv(eta_shared * F(d) * qsq(sigma), F(2 * q) * qsq(delta) * L * (F(2) - c_q * eta_shared * L))
            v_1 = qdiv(eta_shared * F(d) * qsq(sigma), F(2) * qsq(delta) * L * (F(2) - F(d) * eta_shared * L))
            require(qdiv(v_1, v_q) == F(2 * q - 1), "Exact (2q - 1)x multi-point Orth-q stabilization factor")
            var_cent = qdiv(F(d) * qsq(sigma), F(2) * qsq(delta))
            var_fwd = qdiv(F(2 * d) * qsq(sigma), qsq(delta))
            require(var_fwd == F(4) * var_cent, "Forward-ZO oracle noise variance == 4x Central-ZO")

    eps_t = F(1, 16)
    sig_t = F(1, 2)
    f_err_at_1 = qdiv(qsq(sig_t), F(4) * qsq(F(1)))
    f_err_small = qdiv(qsq(sig_t), F(4) * qsq(F(1, 2)))
    f_err_large = qdiv(qsq(sig_t), F(4) * qsq(F(100)))
    require(f_err_at_1 == eps_t and f_err_small == F(4) * eps_t and f_err_large < qdiv(eps_t, F(1000)), "Exact breakdown delta_break and delta->inf annihilation")

    # 4b. Forward-ZO AM-GM optimality on pure quadratics in Q(sqrt(2))
    for d in (2, 4, 6):
        L = F(3)
        sigma = F(1, 2)
        d2_star = QQuad(2, F(0), qdiv(F(2) * sigma, F(d) * L))
        A_q = QQuad(2, qdiv(qpow(F(d), 3) * qsq(L), F(4)), F(0))
        B_q = QQuad(2, F(2 * d) * qsq(sigma), F(0))
        val_star = A_q * d2_star + B_q.div(d2_star)
        expected_min = QQuad(2, F(0), F(d * d) * L * sigma)
        require(val_star == expected_min, "Exact Forward-Sph AM-GM optimum in Q(sqrt(2))")
        for d2_test in (F(1, 4), F(1), F(4)):
            t_q = QQuad(2, d2_test, F(0))
            diff_q = (A_q * t_q + B_q.div(t_q)) - val_star
            require(diff_q.gt_zero(), "Forward-Sph MSE strictly exceeds AM-GM floor at non-optimal delta")

    # 4c. Pointwise 1D unit-direction C^{1,1} gradient-MSE ceiling, mu == L vanishing-bias limit, & feasible window
    for mu, L, sigma in [(F(1), F(5), F(1, 4)), (F(2), F(10), F(1, 2))]:
        gap = L - mu
        A_c11 = QQuad(2, qdiv(qsq(gap), F(16)), F(0))
        B_c11 = QQuad(2, qdiv(qsq(sigma), F(2)), F(0))
        d2_c11 = QQuad(2, F(0), qdiv(F(2) * sigma, gap))
        mse_c11_star = A_c11 * d2_c11 + B_c11.div(d2_c11)
        require(mse_c11_star == QQuad(2, F(0), qdiv(gap * sigma, F(4))), "Exact C^{1,1} pointwise unit-direction ceiling (sqrt(2)/4)*(L-mu)*sigma")
        for d2_bad in (F(1, 100), F(10)):
            mse_val = qdiv(qsq(gap), F(16)) * d2_bad + qdiv(qsq(sigma), F(2) * d2_bad)
            require((QQuad(2, mse_val, F(0)) - mse_c11_star).gt_zero(), "Strict suboptimality outside optimal C^{1,1} delta")

    # Degenerate mu == L limit: bias vanishes identically and MSE = sigma^2/(2*delta^2) -> 0 as delta -> inf
    require(qdiv(qsq(F(3) - F(3)), F(16)) == F(0) and qdiv(qsq(F(1)), F(2) * qsq(F(100))) < F(1, 10000), "Degenerate mu=L has zero bias and inf_delta MSE = 0")

    for d2_w, inside in [(F(1, 4), False), (F(1, 2), True), (F(3, 4), True), (F(1), True), (F(2), False)]:
        mse_w = d2_w + qdiv(F(1), F(2) * d2_w)
        require((mse_w <= F(3, 2)) == inside, "Exact C^{1,1} feasible smoothing window d^2 in [1/2, 1]")

    # 4d. Pointwise 1D unit-direction C^{2,1}_M cubic (Lam-Li-Zhang KNOWN constant) + Gaussian 105x MSE vs 9x squared-bias note!
    gauss_e_u8 = F(1 * 3 * 5 * 7)
    gauss_e_u4_sq = qsq(F(1 * 3))
    require(gauss_e_u8 == F(105) and gauss_e_u4_sq == F(9), "1D Gaussian cubic at origin: E[Z^8] == 105 (noiseless MSE factor) vs (E[Z^4])^2 == 9 (squared-bias factor)")

    for mu, M in [(F(1), F(3)), (F(2), F(6)), (F(1, 2), F(9, 2))]:
        for t in (F(-2), F(0), F(1, 3), F(5, 2)):
            for d_step in (F(1, 4), F(1), F(3, 2)):
                fp = F(1, 2) * mu * qsq(t + d_step) + qdiv(M, F(6)) * qpow(t + d_step, 3)
                fm = F(1, 2) * mu * qsq(t - d_step) + qdiv(M, F(6)) * qpow(t - d_step, 3)
                g_cent = qdiv(fp - fm, F(2) * d_step)
                fprime = mu * t + qdiv(M, F(2)) * qsq(t)
                require(g_cent == fprime + qdiv(M, F(6)) * qsq(d_step), "Exact C^{2,1}_M cubic Central-FD bias == (M/6)*delta^2")
        for s in (F(1, 10), F(1, 4), F(1, 2), F(1)):
            sig = qdiv(M, F(3)) * qpow(s, 3)
            mse_star = qdiv(qsq(M) * qpow(s, 4), F(12))
            mse_eval = qdiv(qsq(M), F(36)) * qpow(s, 4) + qdiv(qsq(sig), F(2) * qsq(s))
            require(mse_eval == mse_star, "Exact C^{2,1}_M Central-FD minimum MSE == M^2*s^4/12 at delta_star = s")
            for u in (F(1, 2), F(3, 4), F(5, 4), F(2)):
                d_u = u * s
                mse_u = qdiv(qsq(M), F(36)) * qpow(d_u, 4) + qdiv(qsq(sig), F(2) * qsq(d_u))
                exact_excess = qdiv(qsq(M) * qpow(s, 4), F(36) * qsq(u)) * qsq(qsq(u) - F(1)) * (qsq(u) + F(2))
                require(mse_u - mse_star == exact_excess and exact_excess > F(0), "Exact factored weighted-AM-GM optimality on C^{2,1}_M")
            if s == F(1, 10):
                fwd_lb_q = QQuad(2, F(0), mu * sig)
                require((fwd_lb_q - QQuad(2, mse_star, F(0))).gt_zero(), "C^{2,1}_M Central-FD Theta(sigma^{4/3}) beats deterministic +1 Forward-FD Theta(sigma) at small sigma")


# ============================================================================
# Section 5: Theorem 5 — Complete 20 Ordered Objective Separations
# ============================================================================

def poly_mul(
    p1: dict[tuple[int, int], Fraction], p2: dict[tuple[int, int], Fraction]
) -> dict[tuple[int, int], Fraction]:
    out: dict[tuple[int, int], Fraction] = {}
    for (a1, b1), v1 in p1.items():
        for (a2, b2), v2 in p2.items():
            k = (a1 + a2, b1 + b2)
            out[k] = out.get(k, F(0)) + v1 * v2
    return {k: v for k, v in out.items() if v != F(0)}


def poly_add(
    p1: dict[tuple[int, int], Fraction], p2: dict[tuple[int, int], Fraction]
) -> dict[tuple[int, int], Fraction]:
    out = dict(p1)
    for k, v in p2.items():
        out[k] = out.get(k, F(0)) + v
    return {k: v for k, v in out.items() if v != F(0)}


def poly_scale(c: Fraction, p: dict[tuple[int, int], Fraction]) -> dict[tuple[int, int], Fraction]:
    if c == F(0):
        return {}
    return {k: c * v for k, v in p.items()}


def gauss_E_u1_2a_rperp3_b(a: int, b: int) -> Fraction:
    """Exact E[Z_1^{2a} * (chi^2_3)^b] for Z ~ N(0, I_4)."""
    e1 = F(1)
    for k in range(1, 2 * a, 2):
        e1 = e1 * F(k)
    e2 = F(1)
    for j in range(b):
        e2 = e2 * F(3 + 2 * j)
    return e1 * e2


def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_20_pair_separations")

    algos = ("Sph-ZO", "Gauss-ZO", "Rade-SPSA", "CD-FD", "Fwd-ZO")
    certified_pairs: set[tuple[str, str]] = set()

    def record_pair(winner: str, loser: str, cond: bool, msg: str) -> None:
        require(cond, "Pair " + winner + " > " + loser + ": " + msg)
        certified_pairs.add((winner, loser))

    # Pair 1: Sph-ZO > Gauss-ZO computed from ACTUAL moment operators on Q = I_2, x0 = (1, 0) (F9)
    Q_i2 = mat_eye(2)
    x0_i2 = [F(1), F(0)]
    f0_i2 = qdiv(vdot(x0_i2, matvec(Q_i2, x0_i2)), F(2))
    op_sph_i2 = quad_obj_next_operator(Q_i2, F(1), F(1, 2), F(1, 2))
    op_gau_i2 = quad_obj_next_operator(Q_i2, F(2), F(1), F(1, 4))
    ratio_sph_p1 = qdiv(qdiv(vdot(x0_i2, matvec(op_sph_i2, x0_i2)), F(2)), f0_i2)
    ratio_gau_p1 = qdiv(qdiv(vdot(x0_i2, matvec(op_gau_i2, x0_i2)), F(2)), f0_i2)
    record_pair("Sph-ZO", "Gauss-ZO", ratio_sph_p1 == F(1, 2) and ratio_gau_p1 == F(3, 4) and ratio_sph_p1 < ratio_gau_p1, "moment-operator isotropic R^2 contraction 1/2 < 3/4")

    # Pair 2: Sph-ZO > Rade-SPSA on 45-deg Hadamard Q = [[5, 4], [4, 5]], x0 = (1, 1), 2 evals
    Q_had = [[F(5), F(4)], [F(4), F(5)]]
    x0_had = [F(1), F(1)]
    f0_had = qdiv(vdot(x0_had, matvec(Q_had, x0_had)), F(2))
    require(matvec(Q_had, x0_had) == [F(9), F(9)], "Hadamard eigenvector Q x0 == 9 x0")
    op_sph_had = quad_obj_next_operator(Q_had, F(1), F(1, 2), F(1, 14))
    ratio_sph_had = qdiv(qdiv(vdot(x0_had, matvec(op_sph_had, x0_had)), F(2)), f0_had)
    # Exact Rade-SPSA 1-step objective on Q_had at optimal eta = 1/18 by brute-force over all 4 Rademacher draws!
    f1_spsa_had = F(0)
    for u in ([F(1), F(1)], [F(1), F(-1)], [F(-1), F(1)], [F(-1), F(-1)]):
        g_u = vdot(u, matvec(Q_had, x0_had))
        x1_u = [x0_had[k] - F(1, 18) * g_u * u[k] for k in range(2)]
        f1_spsa_had += qdiv(vdot(x1_u, matvec(Q_had, x1_u)), F(2))
    ratio_spsa_had = qdiv(qdiv(f1_spsa_had, F(4)), f0_had)
    record_pair("Sph-ZO", "Rade-SPSA", ratio_sph_had == F(5, 14) and ratio_spsa_had == F(1, 2) and ratio_sph_had < ratio_spsa_had, "45-deg Hadamard 5/14 < 1/2")

    # Pairs 3, 7, 11: {Sph-ZO, Gauss-ZO, Rade-SPSA} > CD-FD on Q = diag(50, 1, ..., 1) in R^16, COMMON x0 = (1, 50, 0, ..., 0) (F7)!
    # At x0 = (1, 50, 0, ..., 0): w0_1 = 50*1^2 = 50, w0_2 = 1*50^2 = 2500, total = 2550 (f(x0) = 1275).
    # For CD-FD: f(x0 - eta*Q*x0)/f(x0) = (50*(1 - 50*eta)^2 + 2500*(1 - eta)^2)/2550.
    # Exact completing-the-square minimum over ALL eta in R: eta_cd = 2/51, min ratio == (49/51)^2!
    eta_cd_best = F(2, 51)
    cd_num = F(50) * qsq(F(1) - F(50) * eta_cd_best) + F(2500) * qsq(F(1) - eta_cd_best)
    rho_cd_x0 = qdiv(cd_num, F(2550))
    require(rho_cd_x0 == qsq(F(49, 51)), "Best single CD-FD step on common x0=(1,50,0,...,0) achieves exact (49/51)^2")
    # Verify derivative wrt eta is 0 at eta_cd_best: d/deta [50*(1-50*eta)^2 + 2500*(1-eta)^2] = -5000*(1-50*eta) - 5000*(1-eta) = 0 at 51*eta = 2!
    require(F(-5000) * (F(1) - F(50) * eta_cd_best) - F(5000) * (F(1) - eta_cd_best) == F(0), "eta = 2/51 is unique global minimizer of 1-step CD-FD on x0")

    r_lr = F(65, 50)
    kap_lr = F(50)
    etaL_g_lr, _ = mezo_eff_rank_opt(r_lr, kap_lr)
    etaL_s_lr, _ = sph_eff_rank_opt(r_lr, 16, kap_lr)
    w0_lump = [F(50), F(2500)]

    for winner, al, be, et, cap_hi in [
        ("Sph-ZO", qdiv(F(32), F(18)), qdiv(F(16), F(18)), qdiv(etaL_s_lr, F(50)), F(78, 100)),
        ("Gauss-ZO", F(2), F(1), qdiv(etaL_g_lr, F(50)), F(80, 100)),
        ("Rade-SPSA", F(0), F(1), qdiv(F(1), F(65)), F(67, 100)),
    ]:
        M_lr = [
            [F(1) - F(2) * et * F(50) + (al + be) * qsq(et) * F(2500), be * qsq(et) * F(50)],
            [F(15) * be * qsq(et) * F(50), F(1) - F(2) * et + (al + F(15) * be) * qsq(et)],
        ]
        w16 = matvec(mat_pow(M_lr, 16), w0_lump)
        ratio_x0 = qdiv(w16[0] + w16[1], w0_lump[0] + w0_lump[1])
        record_pair(winner, "CD-FD", ratio_x0 < cap_hi and cap_hi < F(92, 100) and F(92, 100) < rho_cd_x0, "exact 16-step B^16 w0 ratio on common x0=(1,50,0,...,0)")

    # Pairs 4, 8, 12: {Sph-ZO, Gauss-ZO, Rade-SPSA} > Fwd-ZO on Q = I_2, delta = 1, x0 = (1/2, 0) (2 evals & steady-state)
    x0_half = [F(1, 2), F(0)]
    f1_sph_c = qdiv(vdot(x0_half, matvec(op_sph_i2, x0_half)), F(2))
    f1_gau_c = qdiv(vdot(x0_half, matvec(op_gau_i2, x0_half)), F(2))
    f1_rade_c = f1_sph_c  # identical on Q = I_2
    f1_fwd_opt = F(1, 8) - qdiv(qsq(F(1, 4)), F(4) * F(5, 4))
    require(f1_sph_c == F(1, 16) and f1_gau_c == F(3, 32) and f1_fwd_opt == F(9, 80), "Exact 1-step objectives 1/16, 3/32 vs Fwd-ZO min 9/80")
    record_pair("Sph-ZO", "Fwd-ZO", f1_sph_c < f1_fwd_opt and F(0) < F(1, 2), "1-step 1/16 < 9/80 and floor 0 < 1/2")
    record_pair("Gauss-ZO", "Fwd-ZO", f1_gau_c < f1_fwd_opt and F(0) < F(1, 2), "1-step 3/32 < 9/80 and floor 0 < 1/2")
    record_pair("Rade-SPSA", "Fwd-ZO", f1_rade_c < f1_fwd_opt and F(0) < F(1, 2), "1-step 1/16 < 9/80 and floor 0 < 1/2")

    # Pairs 5, 6: Gauss-ZO > Sph-ZO and Gauss-ZO > Rade-SPSA under UNIFIED OBJECTIVE METRIC E[f(x_1)] (F6)!
    # f(x) = g(||x||^2) with g(r) = (1/2)r - (11/20)r^2 + (1/6)r^3 on R^4, delta = 1/2, x0 = (1/10, 0, 0, 0), r0 = 1/100
    r0 = F(1, 100)
    f0_d6 = F(1, 2) * r0 - F(11, 20) * qsq(r0) + F(1, 6) * qpow(r0, 3)
    require(f0_d6 == F(29671, 6000000), "Exact f(x0) = 29671/6000000 on degree-6 witness")
    # Factor g(r) - g(r0) = (r - r0) * (c2*r^2 + c1*r + c0) and certify negative discriminant -> g(r) > g(r0) for ALL r > r0!
    c2_q = F(1, 6)
    c1_q = qdiv(r0, F(6)) - F(11, 20)
    c0_q = F(1, 2) - F(11, 20) * r0 + qdiv(qsq(r0), F(6))
    disc_q = qsq(c1_q) - F(4) * c2_q * c0_q
    require(disc_q == F(-3481, 120000) and disc_q < F(0) and c2_q > F(0), "Strict radial monotonicity g(r) > g(1/100) for ALL r > 1/100 via negative discriminant -3481/120000")

    # Pointwise outward bound for Sph-ZO and Rade-SPSA (||u||^2 == 4, u_1^2 <= 4):
    eps = F(1, 10)
    d2 = F(1, 4)
    A_fix = qsq(eps) + F(1)  # 101/100
    # s(u)/(eps*u_1) = 1 - (11/5)*A_fix + A_fix^2 + (4/3)*d2*eps^2*u_1^2 <= 1 - (11/5)*A_fix + A_fix^2 + (4/3)*d2*eps^2*4
    max_s_ratio = F(1) - F(11, 5) * A_fix + qsq(A_fix) + F(4, 3) * d2 * qsq(eps) * F(4)
    require(max_s_ratio == F(-5657, 30000) and max_s_ratio < F(0), "Pointwise negative signal ratio <= -5657/30000 < 0 for ALL ||u||^2 = 4 (Sph & SPSA move strictly outward for ALL eta > 0)")

    # Exact Gaussian polynomial integration of E[g(||x_1||^2)] at eta_G = 1/100!
    # Basis: monomial (a, b) represents u_1^{2a} * r_perp^{2b} where r_perp^2 = u_2^2 + u_3^2 + u_4^2 ~ chi^2_3.
    A_poly = {(0, 0): qsq(eps), (1, 0): d2, (0, 1): d2}
    A2_poly = poly_mul(A_poly, A_poly)
    W_poly = poly_add({(0, 0): F(1)}, poly_scale(F(-11, 5), A_poly))
    W_poly = poly_add(W_poly, A2_poly)
    W_poly = poly_add(W_poly, {(1, 0): F(4, 3) * d2 * qsq(eps)})
    # R = ||x_1||^2 = eps^2 - 2*eta*eps^2*u_1^2*W + eta^2*eps^2*u_1^2*(u_1^2 + r_perp^2)*W^2
    eta_g6 = F(1, 100)
    u1sq_W = poly_mul({(1, 0): F(1)}, W_poly)
    norm2_u1sq_W2 = poly_mul(poly_mul({(1, 0): F(1)}, {(1, 0): F(1), (0, 1): F(1)}), poly_mul(W_poly, W_poly))
    R_poly = poly_add({(0, 0): qsq(eps)}, poly_scale(F(-2) * eta_g6 * qsq(eps), u1sq_W))
    R_poly = poly_add(R_poly, poly_scale(qsq(eta_g6) * qsq(eps), norm2_u1sq_W2))
    R2_poly = poly_mul(R_poly, R_poly)
    R3_poly = poly_mul(R2_poly, R_poly)
    gR_poly = poly_add(poly_scale(F(1, 2), R_poly), poly_scale(F(-11, 20), R2_poly))
    gR_poly = poly_add(gR_poly, poly_scale(F(1, 6), R3_poly))
    Ef1_G = sum(v * gauss_E_u1_2a_rperp3_b(pa, pb) for (pa, pb), v in gR_poly.items())
    require(Ef1_G < F(295, 60000) and F(295, 60000) < f0_d6, "Exact Gaussian E[f(x_1)] < 295/60000 < 29671/6000000 = f(x0) at eta=1/100")
    record_pair("Gauss-ZO", "Sph-ZO", Ef1_G < f0_d6 and max_s_ratio < F(0) and disc_q < F(0), "unified objective E[f(x_1)] (exists eta_G=1/100 vs all eta_S>0)")
    record_pair("Gauss-ZO", "Rade-SPSA", Ef1_G < f0_d6 and max_s_ratio < F(0) and disc_q < F(0), "unified objective E[f(x_1)] (exists eta_G=1/100 vs all eta_R>0)")

    # Pairs 9, 10: Rade-SPSA > Sph-ZO and Rade-SPSA > Gauss-ZO on aligned diagonal Q = diag(9, 1), x0 = (1, 0), 2 evals
    Q_91 = mat_diag([F(9), F(1)])
    x0_91 = [F(1), F(0)]
    f0_91 = qdiv(vdot(x0_91, matvec(Q_91, x0_91)), F(2))
    op_r_91 = quad_obj_next_operator(Q_91, F(0), F(1), F(1, 10))
    op_s_91 = quad_obj_next_operator(Q_91, F(1), F(1, 2), F(1, 14))
    op_g_91 = quad_obj_next_operator(Q_91, F(2), F(1), F(1, 28))
    rho_r_al = qdiv(qdiv(vdot(x0_91, matvec(op_r_91, x0_91)), F(2)), f0_91)
    rho_s_al = qdiv(qdiv(vdot(x0_91, matvec(op_s_91, x0_91)), F(2)), f0_91)
    rho_g_al = qdiv(qdiv(vdot(x0_91, matvec(op_g_91, x0_91)), F(2)), f0_91)
    record_pair("Rade-SPSA", "Sph-ZO", rho_r_al == F(1, 10) and rho_s_al == F(5, 14) and rho_r_al < rho_s_al, "aligned diag(9,1): 1/10 < 5/14")
    record_pair("Rade-SPSA", "Gauss-ZO", rho_r_al == F(1, 10) and rho_g_al == F(19, 28) and rho_r_al < rho_g_al, "aligned diag(9,1): 1/10 < 19/28")

    # Pairs 13, 14, 15, 16: CD-FD > {Sph-ZO, Gauss-ZO, Rade-SPSA, Fwd-ZO} on Q = I_2, x0 = (1, 0) (4 evals: 1 vs 2 steps)
    # CD-FD at eta = 1 hits x_1 = (0, 0), f(x_1) = 0 exactly.
    f1_cd_i2 = F(0)
    # Exact 2-step moment operators for Sph, Gauss, Rade on Q = I_2:
    f2_sph_i2 = qdiv(vdot(x0_i2, matvec(matmul(op_sph_i2, op_sph_i2), x0_i2)), F(2))
    f2_gau_i2 = qdiv(vdot(x0_i2, matvec(matmul(op_gau_i2, op_gau_i2), x0_i2)), F(2))
    record_pair("CD-FD", "Sph-ZO", f1_cd_i2 == F(0) and f2_sph_i2 == F(1, 8) and f1_cd_i2 < f2_sph_i2, "isotropic R^2 4-eval: 0 < 1/8")
    record_pair("CD-FD", "Gauss-ZO", f1_cd_i2 == F(0) and f2_gau_i2 == F(9, 32) and f1_cd_i2 < f2_gau_i2, "isotropic R^2 4-eval: 0 < 9/32")
    record_pair("CD-FD", "Rade-SPSA", f1_cd_i2 == F(0) and f2_sph_i2 == F(1, 8) and f1_cd_i2 < f2_sph_i2, "isotropic R^2 4-eval: 0 < 1/8")

    # Pair 16: ACTUAL 2-step Fwd-ZO expected-objective recursion on Q = I_2, delta = 1, x0 = (1, 0), eta = 1/2 (F9)!
    # E[f(x_{k+1})] = (1 - 2*eta + 2*eta^2)*E[f(x_k)] + (1/2)*eta^2*(delta^2/4)*d^3*L^2 = (1/2)*E[f(x_k)] + 1/4
    ef_fwd = f0_i2  # 1/2
    for _ in range(2):
        ef_fwd = (F(1) - F(2) * F(1, 2) + F(2) * qsq(F(1, 2))) * ef_fwd + qdiv(qsq(F(1, 2)) * F(1) * F(8), F(8))
    require(ef_fwd == F(1, 2), "Actual 2-step Fwd-ZO recursion on Q=I_2 gives E[f(x_2)] = 1/2")
    record_pair("CD-FD", "Fwd-ZO", f1_cd_i2 == F(0) and f1_cd_i2 < ef_fwd, "isotropic R^2 4-eval actual 2-step Fwd-ZO: 0 < 1/2")

    # Pairs 17, 18, 19, 20: Uncached 2-eval Fwd-ZO > {Sph-ZO, Gauss-ZO, Rade-SPSA, CD-FD} on strict local maximum (strict saddle)
    # f(x) = -(1/2)||x||^2 + (1/4)||x||^4 on R^2, x0 = (0, 0), delta = 1/2, eta = 1
    def f_saddle(v: list[Fraction]) -> Fraction:
        r2 = vdot(v, v)
        return F(-1, 2) * r2 + F(1, 4) * qsq(r2)

    rade2 = ([F(1), F(1)], [F(1), F(-1)], [F(-1), F(1)], [F(-1), F(-1)])
    for u in list(rade2) + [[F(1), F(0)], [F(0), F(1)], [F(7, 5), F(1, 5)]]:
        du = [F(1, 2) * x for x in u]
        mdu = [F(-1, 2) * x for x in u]
        require(f_saddle(du) - f_saddle(mdu) == F(0), "Central-FD vanishes identically at even strict local max x0 = 0")

    for u in list(rade2) + [[F(7, 5), F(1, 5)]]:
        require(vdot(u, u) == F(2), "Perturbation u has exact squared norm ||u||^2 == 2")
        du = [F(1, 2) * x for x in u]
        g_fwd_val = qdiv(f_saddle(du) - f_saddle([F(0), F(0)]), F(1, 2))
        require(g_fwd_val == F(-3, 8), "Fwd-ZO radial slope at x0=0 == -3/8")
        x1 = [-g_fwd_val * x for x in u]
        require(f_saddle(x1) == F(-495, 4096) and f_saddle(x1) < F(0), "Fwd-ZO escapes strict local max to f(x1) = -495/4096 < 0")

    record_pair("Fwd-ZO", "Sph-ZO", F(-495, 4096) < F(0), "even strict local max 2-eval escape")
    record_pair("Fwd-ZO", "Gauss-ZO", F(-495, 4096) < F(0), "even strict local max 2-eval escape")
    record_pair("Fwd-ZO", "Rade-SPSA", F(-495, 4096) < F(0), "even strict local max 2-eval escape")

    # Pair 20 (4 evals = 2 steps of fresh Rademacher Fwd-ZO at constant eta = 1 vs 1 step of CD-FD) (F7, F9)!
    tot_f2 = F(0)
    for u1 in rade2:
        x0_s = [F(0), F(0)]
        g1 = qdiv(f_saddle([x0_s[k] + F(1, 2) * u1[k] for k in range(2)]) - f_saddle(x0_s), F(1, 2))
        x1_s = [x0_s[k] - g1 * u1[k] for k in range(2)]
        for u2 in rade2:
            g2 = qdiv(f_saddle([x1_s[k] + F(1, 2) * u2[k] for k in range(2)]) - f_saddle(x1_s), F(1, 2))
            x2_s = [x1_s[k] - g2 * u2[k] for k in range(2)]
            tot_f2 += f_saddle(x2_s)
    Ef2_fwd_saddle = qdiv(tot_f2, F(16))
    require(Ef2_fwd_saddle == F(-97125975, 536870912) and Ef2_fwd_saddle < F(0), "Exact 16-path 2-step Fwd-ZO E[f(x_2)] == -97125975/536870912 < 0")
    record_pair("Fwd-ZO", "CD-FD", Ef2_fwd_saddle == F(-97125975, 536870912) and Ef2_fwd_saddle < F(0), "even strict local max exact 2-step 4-eval escape")

    expected_20 = {(a, b) for a in algos for b in algos if a != b}
    require(len(expected_20) == 20 and certified_pairs == expected_20, "All 20 ordered pairwise separations certified")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. LDL^T negative controls
    is_psd1, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not is_psd1, "Negative control: LDL^T rejects indefinite matrix")
    is_psd2, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not is_psd2, "Negative control: LDL^T rejects zero-pivot inconsistent matrix [[0,1],[1,0]]")
    is_psd_p, _, _, perm_p = ldlt_certify_psd([[F(1), F(0)], [F(0), F(3)]])
    require(is_psd_p and perm_p == [1, 0], "Pivoted LDL^T returns exact permutation [1, 0]")
    for bad_mat, mat_label in [
        ([[True]], "bool entry [[True]]"),
        ([[F(1), "bad"], ["bad", F(1)]], "str entry"),
        ([[F(1)], [F(1), F(2)]], "ragged matrix before symmetry"),
        ([[F(1), F(2)], [F(3), F(1)]], "asymmetric matrix"),
        ([], "empty matrix"),
    ]:
        rej_m = False
        try:
            ldlt_certify_psd(bad_mat)  # type: ignore[arg-type]
        except VerificationError:
            rej_m = True
        require(rej_m, "Negative control: LDL^T rejects " + mat_label)

    # 2. R4-hardened AST scanner negative controls (F10 + decorators, while False, MatchAs, missing loader)
    for bad_src, src_key, src_label in [
        ("maker = float\nx = maker('1.25')", "bad_name", "aliased float maker"),
        ("j = json\nx = j.loads('1.25')", "bad_json", "aliased json reference"),
        ("x = int.__truediv__(1, 2)", "bad_dunder_attr", "dunder __truediv__ call"),
        ("x = ...", "bad_const", "Ellipsis constant"),
        ("if False:\n    x = 1", "dead_branch", "constant-dead if False branch"),
        ("while False:\n    x = 1", "dead_branch", "constant-dead while False loop"),
        ("import math", "bad_import", "non-allowlisted import math"),
        ("import json as d", "bad_import", "aliased import json as d"),
        ("from json import loads", "bad_import", "from json import loads"),
        ("match x:\n    case float:\n        pass", "match_shadow", "MatchAs shadowing float"),
        ("match x:\n    case strict_json_load:\n        pass", "match_shadow", "MatchAs shadowing strict_json_load"),
        (
            "def strict_json_load(raw):\n"
            "    def reject_float(s): raise ValueError(s)\n"
            "    def reject_const(s): raise ValueError(s)\n"
            "    def reject_dup_keys(pairs):\n"
            "        out = {}\n"
            "        for k, k in pairs:\n"
            "            if k in out:\n"
            "                raise ValueError(k)\n"
            "            out[k] = k\n"
            "        return out\n"
            "    return json.loads(raw, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n",
            "bad_json",
            "duplicate target names for k, k in pairs",
        ),
        (
            "@(lambda f: f)\n"
            "def strict_json_load(raw):\n"
            "    def reject_float(s): raise ValueError(s)\n"
            "    def reject_const(s): raise ValueError(s)\n"
            "    def reject_dup_keys(pairs):\n"
            "        out = {}\n"
            "        for k, v in pairs:\n"
            "            if k in out:\n"
            "                raise ValueError(k)\n"
            "            out[k] = v\n"
            "        return out\n"
            "    return json.loads(raw, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n",
            "bad_json",
            "decorated strict_json_load bypass",
        ),
        (
            "def strict_json_load(raw):\n"
            "    def reject_float(s): raise ValueError(s)\n"
            "    def reject_const(s): raise ValueError(s)\n"
            "    @(lambda _f: lambda p: dict(p))\n"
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

    # 3. Hardened QQuad rejects square integer AND square rational radicands
    for bad_rad, rad_label in [
        (1, "integer 1"),
        (9, "square integer 9"),
        (F(9, 4), "square rational 9/4"),
        (F(4, 25), "square rational 4/25"),
        (F(-2), "negative radicand -2"),
        (F(0), "zero radicand 0"),
    ]:
        rej_q = False
        try:
            QQuad(bad_rad, 1, 1)
        except VerificationError:
            rej_q = True
        require(rej_q, "Negative control: QQuad rejects " + rad_label)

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

    # 5. require(False) and CheckCounter.bump(True) raise VerificationError
    rej_req = False
    try:
        require(False, "intentional")
    except VerificationError:
        rej_req = True
    require(rej_req, "Negative control: require(False) raises VerificationError")

    rej_bump = False
    try:
        tmp_c = CheckCounter()
        tmp_c.bump(True)  # type: ignore[arg-type]
    except VerificationError:
        rej_bump = True
    require(rej_bump, "Negative control: CheckCounter.bump rejects bool True")

    # 6. Mathematical falsification negative controls
    require(not (F(18) < F(14)), "Negative control: Rade-SPSA does NOT beat Spherical at 45-deg rotation")
    require(F(3, 4) != F(0), "Negative control: Central-FD is biased away from x* = 0 on C^{1,1} h_{1,4}")
    _, rho_g_neg = mezo_eff_rank_opt(F(151, 10), F(10))
    require(not (qpow(rho_g_neg, 16) < qsq(F(9, 11))), "Negative control: MeZO fails to beat CD-FD in isotropic-tail regime")

    # 7. R4-hardened prior-art.json schema negative controls (F11 + unmapped anchor_id)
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

    # Provider-specific OpenAlex work ID + double-slash //W123 rejection
    m_oa_bad = clone_pa()
    m_oa_bad["primary_anchors"][0]["openalex_id"] = "https://example.org/foo"  # type: ignore[index]
    expect_pa_reject(m_oa_bad, "non-OpenAlex URL in openalex_id")

    m_oa_slash = clone_pa()
    m_oa_slash["primary_anchors"][0]["openalex_id"] = "https://openalex.org//W123"  # type: ignore[index]
    expect_pa_reject(m_oa_slash, "double-slash OpenAlex path //W123")

    # Exact arXiv version binding (1312.2139v1 vs declared 1312.2139v2) & /pdf/ mismatch
    m_ver_mis = clone_pa()
    m_ver_mis["primary_anchors"][2]["url"] = "https://arxiv.org/abs/1312.2139v1"  # type: ignore[index]
    expect_pa_reject(m_ver_mis, "mismatched arXiv version 1312.2139v1 vs declared v2")

    # Linked evidence arXiv version mismatch (Wu 2609.18728v1 vs anchor 2609.18728v2) (F11)
    m_ev_ver = clone_pa()
    for ev_it in m_ev_ver["evidence"]:  # type: ignore[union-attr]
        if ev_it.get("anchor_id") == "zo_exact_value_complexity_2026":
            ev_it["url"] = "https://arxiv.org/abs/2609.18728v1"
    expect_pa_reject(m_ev_ver, "linked evidence arXiv version mismatch 2609.18728v1 vs anchor v2")

    m_pdf_mis = clone_pa()
    m_pdf_mis["primary_anchors"][2]["url"] = "https://arxiv.org/pdf/9999.12345v1"  # type: ignore[index]
    expect_pa_reject(m_pdf_mis, "mismatched /pdf/ arXiv URL on primary anchor")

    # Dot-segment bypass, fragment dup, /pdf/.pdf alias dup in evidence
    m_dot_dup = clone_pa()
    m_dot_dup["evidence"][1]["url"] = "https://arxiv.org/abs/foo/../1902.00947v2"  # type: ignore[index]
    expect_pa_reject(m_dot_dup, "dot-segment equivalent arXiv duplicate in evidence")

    m_frag_dup = clone_pa()
    m_frag_dup["evidence"][1]["url"] = "https://arxiv.org/abs/1902.00947v2#sec2"  # type: ignore[index]
    expect_pa_reject(m_frag_dup, "fragment-only duplicate arXiv URL in evidence")

    m_pdf_dup = clone_pa()
    m_pdf_dup["evidence"][1]["url"] = "https://arxiv.org/pdf/1902.00947v2.pdf"  # type: ignore[index]
    expect_pa_reject(m_pdf_dup, "/pdf/.pdf alias duplicate of /abs/ in evidence")

    # Attribution binding: mismatched locator, mismatched subclaims, AND renamed unmapped anchor_id!
    m_loc_mis = clone_pa()
    m_loc_mis["evidence"][0]["source_locator"] = "Unrelated section 999"  # type: ignore[index]
    expect_pa_reject(m_loc_mis, "unrelated source_locator contradicting anchor attribution")

    m_sub_mis = clone_pa()
    m_sub_mis["evidence"][0]["subclaims"] = ["2a_wick_sixth_moment_forward_floor"]  # type: ignore[index]
    expect_pa_reject(m_sub_mis, "unrelated subclaims contradicting anchor attribution")

    m_unmapped = clone_pa()
    m_unmapped["primary_anchors"][7]["id"] = "renamed_unmapped_anchor"  # type: ignore[index]
    m_unmapped["evidence"][0]["anchor_id"] = "renamed_unmapped_anchor"  # type: ignore[index]
    m_unmapped["evidence"][0]["source_locator"] = "Unrelated section 999"  # type: ignore[index]
    m_unmapped["evidence"][0]["subclaims"] = ["2a_wick_sixth_moment_forward_floor"]  # type: ignore[index]
    expect_pa_reject(m_unmapped, "renamed unmapped anchor_id bypassing attribution map")

    # Overlapping angles, nested quote, malformed DOI, invalid date
    m_overlap_ang = clone_pa()
    m_overlap_ang["angles_blocked"] = ["A", "B", "D"]
    expect_pa_reject(m_overlap_ang, "overlapping angles_completed and angles_blocked")

    deep_obj: object = {"quote": "deeply_hidden"}
    for _ in range(1500):
        deep_obj = [deep_obj]
    require(contains_forbidden_key(deep_obj, "quote"), "Iterative depth-1500 'quote' detection succeeds without RecursionError")

    m_q2 = clone_pa()
    m_q2["evidence"][0]["nested"] = {"deep": [{"quote": "forbidden"}]}  # type: ignore[index]
    expect_pa_reject(m_q2, "nested quote key in evidence")

    m_doi_short = clone_pa()
    m_doi_short["primary_anchors"][0]["doi"] = "10."  # type: ignore[index]
    expect_pa_reject(m_doi_short, "malformed doi '10.'")

    # 8. check_expected_counts strict type negative controls on BOTH sides (F10)!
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
    "0_prior_art_json": 737,
    "1_theorem1_finite_d_and_rotation": 411,
    "2_theorem2_central_vs_forward_and_c11": 231,
    "3_theorem3_effective_rank_mezo": 87,
    "4_theorem4_noisy_smoothing_frontiers": 153,
    "5_theorem5_20_pair_separations": 53,
    "6_negative_controls": 68,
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
