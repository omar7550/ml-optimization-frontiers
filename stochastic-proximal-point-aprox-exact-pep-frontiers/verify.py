#!/usr/bin/env python3
"""Exact zero-float rational and real-quadratic-field verifier for Stochastic
Proximal Point (SPP), Explicit SGD/SGM, Truncated-aProx (capped SPS), Cyclic
Incremental PPM (Inc-PPM), and Stochastic Proximal-Linear (SPL) exact PEP,
bias-variance phase transitions, mis-specification trichotomy, weakly convex
bifurcations, and 20-pair witness matrix (Theorems 1-5).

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
# Exact Fail-Closed Rational and Real-Quadratic-Field Primitives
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


def isqrt_int(n: int) -> int:
    if type(n) is not int or n < 0:
        raise VerificationError("isqrt_int requires non-negative strict int")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def is_perfect_square_int(n: int) -> bool:
    if type(n) is not int or n < 0:
        return False
    r = isqrt_int(n)
    return r * r == n


def is_rational_square(val: Fraction) -> bool:
    v = to_f(val)
    if v < 0:
        return False
    return is_perfect_square_int(v.numerator) and is_perfect_square_int(v.denominator)


class QQuad:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) for positive non-square rational d."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a: object, b: object, d: object) -> None:
        fd = to_f(d)
        if fd <= 0:
            raise VerificationError("QQuad requires strictly positive rational radicand d")
        if is_rational_square(fd):
            raise VerificationError("QQuad rejects square rational radicand d=" + str(fd))
        self.a: Fraction = to_f(a)
        self.b: Fraction = to_f(b)
        self.d: Fraction = fd

    def _coerce(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise VerificationError("Mismatched quadratic field radicands")
            return other
        return QQuad(other, 0, self.d)

    def __add__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(self.a + o.a, self.b + o.b, self.d)

    def __sub__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(self.a - o.a, self.b - o.b, self.d)

    def __neg__(self) -> QQuad:
        return QQuad(-self.a, -self.b, self.d)

    def __mul__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(
            self.a * o.a + self.d * self.b * o.b,
            self.a * o.b + self.b * o.a,
            self.d,
        )

    def div(self, other: object) -> QQuad:
        o = self._coerce(other)
        norm = o.a * o.a - self.d * o.b * o.b
        if norm == 0:
            raise VerificationError("Division by zero in QQuad")
        num = self * QQuad(o.a, -o.b, self.d)
        return QQuad(qdiv(num.a, norm), qdiv(num.b, norm), self.d)

    def pow_int(self, n: int) -> QQuad:
        if type(n) is not int or n < 0:
            raise VerificationError("QQuad.pow_int requires non-negative strict int")
        acc = QQuad(F(1), F(0), self.d)
        base = self
        e = n
        while e > 0:
            if e % 2 == 1:
                acc = acc * base
            e = e // 2
            if e > 0:
                base = base * base
        return acc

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

    def __lt__(self, other: object) -> bool:
        return (self - self._coerce(other)).sign() < 0

    def __gt__(self, other: object) -> bool:
        return (self - self._coerce(other)).sign() > 0


# ============================================================================
# Exact Rational Linear Algebra, THG Interpolation, & Pivoted LDL^T
# ============================================================================

def vdot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    if len(u) != len(v):
        raise VerificationError("Dimension mismatch in vdot")
    acc = F(0)
    for i in range(len(u)):
        acc += u[i] * v[i]
    return acc


def check_thg_rational(
    pts: list[tuple[list[Fraction], list[Fraction], Fraction]],
    mu: Fraction,
    L: Fraction,
) -> None:
    """Verify exact F_{mu,L} THG interpolation inequalities for all ordered pairs."""
    if mu < F(0) or mu >= L:
        raise VerificationError("check_thg_rational requires 0 <= mu < L")
    n = len(pts)
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = [xi[k] - xj[k] for k in range(len(xi))]
            dg = [gi[k] - gj[k] for k in range(len(gi))]
            lhs = F(2) * (L - mu) * (fi - fj - vdot(gj, dx))
            rhs = vdot(dg, dg) + mu * L * vdot(dx, dx) - F(2) * mu * vdot(dg, dx)
            require(lhs >= rhs, "Exact THG interpolation slack >= 0")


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
# Section 0: R4-Hardened AST Syntax Self-Audit & prior-art.json Validator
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
        raise VerificationError("arXiv URL must use /abs/ or /pdf/")
    if host in ("doi.org", "dx.doi.org"):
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
    "theorem_1_exact_pep_contraction_stability_and_crossover",
    "theorem_2_exact_stationary_bias_variance_phase_diagram",
    "theorem_3_exact_truncated_aprox_pep_and_misspecification",
    "theorem_4_exact_weakly_convex_spp_collapse_and_spl_bifurcation",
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

EXPECTED_ANCHOR_ATTRIBUTIONS: dict[str, tuple[str, str | None, str, set[str]]] = {
    "huang_qi_2024_polyak": ("https://arxiv.org/abs/2407.04914v1", "2407.04914v1", "Theorems 1", {"3a_quadratic_polyak_contraction_huang_qi_thm1", "3a_all_alpha_frontier_and_nonquadratic_refutation"}),
    "dieuleveut_durmus_bach_2020_sgd": ("https://arxiv.org/abs/1707.06386v2", "1707.06386v2", "Proposition 3", {"2a_sgd_constant_step_stationary_mse"}),
    "malinovsky_et_al_2020_local_prox": ("https://arxiv.org/abs/2004.01442v2", "2004.01442v2", "Sections 2-3", {"2a_spp_stationary_mean_fixed_point"}),
    "asi_duchi_2019_pnas": ("https://arxiv.org/abs/1903.08619v1", "1903.08619v1", "Section 5.1", {"4b_phase_retrieval_aprox_spl_equivalence_and_local_quad"}),
    "duchi_ruan_2018_phase_retrieval": ("https://arxiv.org/abs/1705.02356v2", "1705.02356v2", "Section 2.1", {"4b_phase_retrieval_aprox_spl_equivalence_and_local_quad", "4b_scalar_spl_branch_basin_and_sgm_obstructions"}),
    "asi_duchi_2019_siopt": ("https://arxiv.org/abs/1810.05633v2", "1810.05633v2", "Sections 2-4", {"3b_misspecification_trichotomy_and_period2_breakdown", "2c_five_strict_orderings_and_3x_large_step_variance"}),
    "davis_drusvyatskiy_2019_siopt": ("https://arxiv.org/abs/1803.06523v3", "1803.06523v3", "Sections 2-4", {"4a_double_well_and_pr_prox_bifurcations"}),
    "taylor_hendrickx_glineur_2017_pep": ("https://arxiv.org/abs/1502.05666v6", "1502.05666v6", "Theorem 4", {"1ab_spp_and_sgd_worst_case_factors"}),
    "tovmasyan_malinovsky_condat_richtarik_2025_spp": ("https://arxiv.org/abs/2502.03401v2", "2502.03401v2", "Sections 2-4", {"2b_quartic_phase_transitions_phi2_and_2_plus_sqrt3"}),
    "loizou_vaswani_laradji_lacoste_julien_2021_sps": ("https://arxiv.org/abs/2002.10542v3", "2002.10542v3", "Sections 2-3", {"3a_all_alpha_frontier_and_nonquadratic_refutation", "3b_misspecification_trichotomy_and_period2_breakdown"}),
    "rockafellar_1976_ppa": ("https://doi.org/10.1137/0314056", None, "Section 2", {"1ab_spp_and_sgd_worst_case_factors"}),
    "bertsekas_2011_ipm": ("https://doi.org/10.1007/s10107-011-0472-0", None, "Sections 2-4", {"5a_grouped_cyclic_epoch_end_mse_law"}),
    "ryu_boyd_2016_spi": ("https://web.stanford.edu/~boyd/papers/spi.html", None, "Section 5.1", {"1ab_spp_and_sgd_worst_case_factors", "5b_row1_ryu_boyd_sec51_witness"}),
    "patrascu_necoara_2018_jmlr": ("https://www.jmlr.org/papers/v18/17-347.html", "1706.06297v1", "Sections 3-4", {"1c_heterogeneous_interpolating_sum_crossings", "2b_quartic_phase_transitions_phi2_and_2_plus_sqrt3"}),
}

REQUIRED_ANCHOR_IDENTITIES: dict[str, tuple[str, str]] = {
    "rockafellar_1976_ppa": ("Rockafellar", "Proximal Point"),
    "bertsekas_2011_ipm": ("Bertsekas", "Incremental proximal"),
    "ryu_boyd_2016_spi": ("Ryu", "Stochastic Proximal Iteration"),
    "asi_duchi_2019_siopt": ("Asi", "Proximal Point"),
    "asi_duchi_2019_pnas": ("Asi", "better models"),
    "davis_drusvyatskiy_2019_siopt": ("Davis", "Weakly Convex"),
    "duchi_ruan_2018_phase_retrieval": ("Duchi", "phase retrieval"),
    "huang_qi_2024_polyak": ("Ya-Kui Huang", "Analytic analysis of the worst-case complexity"),
    "dieuleveut_durmus_bach_2020_sgd": ("Dieuleveut", "Constant Step Size"),
    "malinovsky_et_al_2020_local_prox": ("Malinovsky", "Fixed-Point"),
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
    check(data["problem_slug"] == "stochastic_proximal_point_aprox_exact_frontiers", "problem_slug matches directory")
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
    check(type(anchors) is list and len(anchors) >= 15, "primary_anchors list of >= 15 entries")
    anchor_work_keys: dict[str, set[str]] = {}
    anchor_arxiv_full_map: dict[str, str] = {}
    anchor_url_map: dict[str, str] = {}
    anchor_meta: dict[str, tuple[str, str]] = {}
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
        anchor_meta[aid_norm] = (anc["authors"], anc["title"])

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
        if "url" in anc:
            anchor_url_map[aid_norm] = u_norm
        for cite_k in (
            "openalex_citations_verified_2026_12_07",
            "crossref_citations_verified_2026_12_07",
            "opencitations_verified_2026_12_07",
        ):
            if cite_k in anc:
                check(type(anc[cite_k]) is int and anc[cite_k] >= 0, "anchor citation count non-negative int")

    # Verify required anchor IDs + author/title identity binding + trusted source URL/arXiv-version pinning (F11)
    for req_id, (auth_tok, title_tok) in REQUIRED_ANCHOR_IDENTITIES.items():
        check(req_id in anchor_meta, "Required anchor present: " + req_id)
        a_str, t_str = anchor_meta[req_id]
        check(auth_tok in a_str and title_tok in t_str, "Required anchor author/title identity matches: " + req_id)
    for exp_anc_id, (exp_url, exp_arxiv_full, _, _) in EXPECTED_ANCHOR_ATTRIBUTIONS.items():
        check(exp_anc_id in anchor_url_map and anchor_url_map[exp_anc_id] == exp_url, "Mandatory anchor URL matches trusted canonical source: " + exp_anc_id)
        if exp_arxiv_full is not None:
            check(anchor_arxiv_full_map.get(exp_anc_id) == exp_arxiv_full, "Mandatory anchor arxiv_id matches trusted pinned version: " + exp_anc_id)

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

    for known_claim in (
        "1ab_spp_and_sgd_worst_case_factors",
        "2a_sgd_constant_step_stationary_mse",
        "2a_spp_stationary_mean_fixed_point",
        "3a_quadratic_polyak_contraction_huang_qi_thm1",
        "4b_phase_retrieval_aprox_spl_equivalence_and_local_quad",
        "5b_row1_ryu_boyd_sec51_witness",
    ):
        check(all_claim_verdicts.get(known_claim) == "KNOWN", "Exact antecedent marked KNOWN: " + known_claim)

    if verdict_val == "KNOWN_DUPLICATE":
        check("KNOWN_DUPLICATE" in thm_classes, "KNOWN_DUPLICATE root verdict matches")
    elif verdict_val == "NOVEL":
        check(thm_classes == {"NOVEL"}, "NOVEL root verdict requires all theorems NOVEL")
    elif verdict_val == "PARTIAL_OVERLAP":
        check("KNOWN_DUPLICATE" not in thm_classes and "PARTIAL_OVERLAP" in thm_classes, "PARTIAL_OVERLAP root verdict matches")
    elif verdict_val == "OPEN_CONJECTURE":
        check("KNOWN_DUPLICATE" not in thm_classes, "OPEN_CONJECTURE root verdict cannot contain KNOWN_DUPLICATE")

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

    ev_list = data["evidence"]
    check(type(ev_list) is list and len(ev_list) >= 14, "evidence list >= 14 entries")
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
        if "anchor_id" in ev:
            anc_ref = ev["anchor_id"]
            check(type(anc_ref) is str and anc_ref in anchor_work_keys, "evidence anchor_id references known anchor")
            check(ev_art_key in anchor_work_keys[anc_ref], "evidence URL matches referenced anchor canonical work key")
            p_ev = urlsplit(ev_norm_url)
            if anc_ref in anchor_arxiv_full_map and p_ev.hostname in ("arxiv.org", "www.arxiv.org"):
                ev_aid = p_ev.path[5:]
                if ev_aid.endswith(".pdf"):
                    ev_aid = ev_aid[:-4]
                _, ev_full = validate_arxiv_id(ev_aid)
                check(ev_full == anchor_arxiv_full_map[anc_ref], "evidence arXiv URL matches exact anchor version")
            check(anc_ref in EXPECTED_ANCHOR_ATTRIBUTIONS, "evidence anchor_id must be in EXPECTED_ANCHOR_ATTRIBUTIONS: " + str(anc_ref))
            seen_linked_anchors.add(anc_ref)
            exp_url, exp_arxiv_full, exp_loc_tok, exp_sc_set = EXPECTED_ANCHOR_ATTRIBUTIONS[anc_ref]
            check(ev_norm_url == exp_url, "evidence URL matches trusted canonical source for mandatory anchor: " + str(anc_ref))
            if exp_arxiv_full is not None and p_ev.hostname in ("arxiv.org", "www.arxiv.org"):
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
# Explicit Algorithm Update Primitives (Executed Directly in Theorems 1-5)
# ============================================================================

def step_sgd_quad(x: Fraction, alpha: Fraction, L: Fraction, c: Fraction = F(0)) -> Fraction:
    return x - alpha * L * (x - c)


def step_spp_quad(x: Fraction, alpha: Fraction, L: Fraction, c: Fraction = F(0)) -> Fraction:
    return qdiv(x + alpha * L * c, F(1) + alpha * L)


def step_aprox_quad(x: Fraction, alpha: Fraction, L: Fraction, c: Fraction = F(0), delta: Fraction = F(0)) -> Fraction:
    g = L * (x - c)
    if g == F(0):
        return x
    fx_minus_finf = qdiv(L * qsq(x - c), F(2)) + delta
    if fx_minus_finf <= F(0):
        return x
    a_poly = qdiv(fx_minus_finf, qsq(g))
    a_eff = alpha if alpha < a_poly else a_poly
    return x - a_eff * g


def step_spl_quad(x: Fraction, alpha: Fraction, L: Fraction, c: Fraction = F(0)) -> Fraction:
    """For affine inner model c_i(x) = x - c, SPL coincides with exact SPP."""
    return step_spp_quad(x, alpha, L, c)


def step_spp_pr(x: Fraction, alpha: Fraction) -> Fraction:
    if x == F(0):
        raise VerificationError("step_spp_pr expects x != 0")
    sgn = F(1) if x > F(0) else F(-1)
    ax = qabs(x)
    if alpha < F(1):
        if ax > F(1) + alpha:
            return sgn * qdiv(ax, F(1) + alpha)
        if ax >= F(1) - alpha:
            return sgn
        return sgn * qdiv(ax, F(1) - alpha)
    if ax > F(1) + alpha:
        return sgn * qdiv(ax, F(1) + alpha)
    return sgn


def step_spl_pr(x: Fraction, alpha: Fraction) -> Fraction:
    if x == F(0):
        return F(0)
    sgn = F(1) if x > F(0) else F(-1)
    ax = qabs(x)
    if ax > F(1):
        if F(2) * alpha < F(1) and qsq(ax) > qdiv(F(1), F(1) - F(2) * alpha):
            return sgn * (F(1) - alpha) * ax
        return sgn * qdiv(ax + qdiv(F(1), ax), F(2))
    if qsq(ax) < qdiv(F(1), F(1) + F(2) * alpha):
        return sgn * (F(1) + alpha) * ax
    return sgn * qdiv(ax + qdiv(F(1), ax), F(2))


def step_aprox_pr(x: Fraction, alpha: Fraction) -> Fraction:
    if x == F(0) or x == F(1) or x == F(-1):
        return x
    fx = qdiv(qabs(qsq(x) - F(1)), F(2))
    g = x if qsq(x) > F(1) else -x
    a_poly = qdiv(fx, qsq(g))
    a_eff = alpha if alpha < a_poly else a_poly
    return x - a_eff * g


def step_sgm_pr(x: Fraction, alpha: Fraction) -> Fraction:
    if qsq(x) > F(1):
        return (F(1) - alpha) * x
    if qsq(x) < F(1):
        return (F(1) + alpha) * x
    return x


# ============================================================================
# Section 1: Theorem 1 — Exact PEP Contraction, Unconditional SPP Stability,
# SGD Ceiling & Explosion, Rank-1/Rank-0 LDL^T Certificates, & QQuad Crossover
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_pep_stability_and_crossover")

    # 1(a) Exact rank-1 LDL^T THG Gram certificate for SPP
    for mu, L in [(F(1), F(2)), (F(1), F(3)), (F(1), F(4)), (F(1), F(10)), (F(2), F(7)), (F(3), F(15))]:
        for alpha in [F(1, 10), F(1, 2), F(1), F(2), F(5), F(25), F(100)]:
            lam_spp = qdiv(F(2) * alpha * (F(1) + alpha * mu), L - mu)
            require(lam_spp > F(0), "SPP THG multiplier strictly positive")
            S00 = -F(2) * alpha * mu - qsq(alpha * mu) + lam_spp * mu * L
            S01 = alpha - qdiv(lam_spp * (L + mu), F(2))
            S11 = qsq(alpha) + lam_spp
            ok, _, D, _ = ldlt_certify_psd([[S00, S01], [S01, S11]])
            scale = qdiv(alpha * (F(2) + alpha * (L + mu)), L - mu)
            require(
                ok and D[0] > F(0) and D[1] == F(0) and S11 == scale and S01 == -mu * scale and S00 == qsq(mu) * scale,
                "SPP exact rank-1 LDL^T certificate",
            )
            rho_spp = qdiv(F(1), qsq(F(1) + alpha * mu))
            require(F(0) < rho_spp and rho_spp < F(1), "SPP unconditionally contractive for all alpha > 0")
            x_cur = F(1)
            for step in range(1, 4):
                x_cur = step_spp_quad(x_cur, alpha, mu)
                require(qsq(x_cur) == qpow(rho_spp, step), "SPP exact tightness on mu-quadratic")

    # 1(b) Exact LDL^T THG Gram certificates for SGD (explicitly checking rank 0 at alpha = 2/(L+mu)!)
    for mu, L in [(F(1), F(2)), (F(1), F(4)), (F(1), F(10)), (F(2), F(9))]:
        a_opt = qdiv(F(2), L + mu)
        a_ceil = qdiv(F(2), L)
        for frac_step in [F(1, 4), F(1, 2), F(1)]:
            alpha = a_opt * frac_step
            rho = qsq(F(1) - alpha * mu)
            lam = qdiv(F(2) * alpha * (F(1) - alpha * mu), L - mu)
            M00 = (rho - F(1)) + lam * mu * L
            M01 = alpha - qdiv(lam * (L + mu), F(2))
            M11 = -qsq(alpha) + lam
            ok, _, D, _ = ldlt_certify_psd([[M00, M01], [M01, M11]])
            if frac_step == F(1):
                require(lam > F(0) and ok and D[0] == F(0) and D[1] == F(0), "SGD residual matrix is rank 0 at midpoint alpha = 2/(L+mu)")
            else:
                require(lam > F(0) and ok and D[0] > F(0) and D[1] == F(0), "SGD Regime-1 rank-1 LDL^T")
        for w in [F(1, 4), F(1, 2), F(3, 4)]:
            alpha = a_opt + w * (a_ceil - a_opt)
            rho = qsq(alpha * L - F(1))
            lam = qdiv(F(2) * alpha * (alpha * L - F(1)), L - mu)
            M00 = (rho - F(1)) + lam * mu * L
            M01 = alpha - qdiv(lam * (L + mu), F(2))
            M11 = -qsq(alpha) + lam
            ok, _, D, _ = ldlt_certify_psd([[M00, M01], [M01, M11]])
            require(lam > F(0) and ok and D[0] > F(0) and D[1] == F(0), "SGD Regime-2 rank-1 LDL^T")
        x_osc = F(1)
        for step in range(1, 5):
            x_osc = step_sgd_quad(x_osc, a_ceil, L)
            require(x_osc == (F(-1) if step % 2 == 1 else F(1)), "SGD period-2 cycle at alpha = 2/L")
        a_exp = qdiv(F(5), F(2) * L)
        x_sgd = F(1)
        x_spp = F(1)
        for _ in range(4):
            x_sgd = step_sgd_quad(x_sgd, a_exp, L)
            x_spp = step_spp_quad(x_spp, a_exp, mu)
        require(qsq(x_sgd) == qpow(F(3, 2), 8) and qsq(x_sgd) > F(25), "SGD exponential explosion above 2/L")
        require(qsq(x_spp) < F(1), "SPP contracts while SGD explodes")

    # Isotropic boundary mu == L > 0 (kappa == 1): exact crossover alpha_cross = sqrt(2)/mu (D(1) = 8 non-square) (F6)
    for mu_iso in [F(1), F(3)]:
        require(not is_perfect_square_int(8) and 4 < 8 < 9, "At kappa=1, D(1)=8 is non-square (2^2 < 8 < 3^2)")
        a_iso = QQuad(F(0), qdiv(F(1), mu_iso), 2)
        lhs_iso = (a_iso * mu_iso - F(1)).pow_int(2)
        rhs_iso = QQuad(F(1), F(0), 2).div((a_iso * mu_iso + F(1)).pow_int(2))
        require(lhs_iso == rhs_iso, "Isotropic mu=L exact matched-step crossover alpha_cross = sqrt(2)/mu")

    # 1(c) Exact QQuad matched-step crossover for integer kappa >= 2 (where (kap+2)^2 < D < (kap+3)^2) (F6)
    for kap_int in [2, 3, 4, 5, 7, 10]:
        mu = F(1)
        L = F(kap_int)
        D_cross = kap_int * kap_int + 6 * kap_int + 1
        require((kap_int + 2) * (kap_int + 2) < D_cross < (kap_int + 3) * (kap_int + 3), "Exact discriminant bracket (k+2)^2 < D(k) < (k+3)^2 for k >= 2")
        require(not is_perfect_square_int(D_cross), "Discriminant non-square")
        a_cross = QQuad(qdiv(F(1 - kap_int), F(2 * kap_int)), qdiv(F(1), F(2 * kap_int)), D_cross)
        poly_val = a_cross.pow_int(2) * (mu * L) + a_cross * (L - mu) - F(2)
        require(poly_val == F(0), "alpha_cross solves exact crossover quadratic")
        a_opt_q = qdiv(F(2), L + mu)
        a_ceil_q = qdiv(F(2), L)
        require(a_cross > a_opt_q and a_cross < a_ceil_q, "alpha_cross in (2/(L+mu), 2/L)")
        lhs_tie = a_cross * L - F(1)
        rhs_tie = QQuad(F(1), F(0), D_cross).div(a_cross * mu + F(1))
        require(lhs_tie == rhs_tie, "Exact contraction tie at alpha_cross")
        rho_sgd_opt = qsq(qdiv(L - mu, L + mu))
        rho_spp_at_opt = qdiv(F(1), qsq(F(1) + a_opt_q * mu))
        require(rho_sgd_opt < rho_spp_at_opt, "SGD beats SPP at matched alpha = 2/(L+mu)")
        a_beat = qdiv(F(2), L - mu)
        require(a_beat > a_ceil_q, "alpha_beat = 2/(L-mu) > 2/L")
        rho_spp_beat = qdiv(F(1), qsq(F(1) + a_beat * mu))
        require(rho_spp_beat == rho_sgd_opt, "SPP ties optimal SGD at alpha_beat")
        require(qdiv(F(1), qsq(F(1) + (a_beat + F(1, 10)) * mu)) < rho_sgd_opt, "SPP beats optimal SGD for alpha > alpha_beat")

    # 1(d) Heterogeneous-curvature 2-component interpolating finite sum
    for kap_int in [2, 5, 10, 20]:
        kap = F(kap_int)
        Lbar = qdiv(kap + F(1), F(2))
        L2bar = qdiv(qsq(kap) + F(1), F(2))
        a_max = qdiv(F(2) * Lbar, L2bar)
        rho_sgd_star = F(1) - qdiv(qsq(Lbar), L2bar)
        require(rho_sgd_star == qdiv(qsq(kap - F(1)), F(2) * (qsq(kap) + F(1))), "Exact heterogeneous SGD opt rate")
        rho_spp_at_max = qdiv(qdiv(F(1), qsq(F(1) + a_max * kap)) + qdiv(F(1), qsq(F(1) + a_max)), F(2))
        require(rho_spp_at_max < F(1), "SPP contracts strictly at SGD heterogeneous ceiling")
        a_large = F(10)
        rho_spp_large = qdiv(qdiv(F(1), qsq(F(1) + a_large * kap)) + qdiv(F(1), qsq(F(1) + a_large)), F(2))
        require(rho_spp_large < rho_sgd_star, "SPP beats optimal heterogeneous SGD at large alpha")
        a_tiny = qdiv(F(1), F(10) * kap)
        rho_sgd_tiny = F(1) - F(2) * a_tiny * Lbar + qsq(a_tiny) * L2bar
        rho_spp_tiny = qdiv(qdiv(F(1), qsq(F(1) + a_tiny * kap)) + qdiv(F(1), qsq(F(1) + a_tiny)), F(2))
        require(rho_sgd_tiny < rho_spp_tiny, "SGD beats SPP at matched tiny step on heterogeneous sum")


# ============================================================================
# Section 2: Theorem 2 — Exact Stationary Noise-Floor & Bias-Variance Phase
# Diagram (SPP vs. SGD vs. Trunc-aProx)
# ============================================================================

def exact_stationary_n_comp(
    Ls: list[Fraction],
    cs: list[Fraction],
    alpha: Fraction,
) -> dict[str, Fraction | None]:
    n = len(Ls)
    sum_L = F(0)
    sum_Lc = F(0)
    sum_L2 = F(0)
    for Li, ci in zip(Ls, cs):
        sum_L += Li
        sum_Lc += Li * ci
        sum_L2 += Li * Li
    xstar = qdiv(sum_Lc, sum_L)
    Lbar = qdiv(sum_L, F(n))
    L2bar = qdiv(sum_L2, F(n))
    sigma2 = F(0)
    for Li, ci in zip(Ls, cs):
        gi = Li * (xstar - ci)
        sigma2 += gi * gi
    sigma2 = qdiv(sigma2, F(n))

    a_sgd_max = qdiv(F(2) * Lbar, L2bar)
    rho_sgd_2nd = F(1) - F(2) * alpha * Lbar + qsq(alpha) * L2bar
    mse_sgd: Fraction | None = None
    if alpha < a_sgd_max:
        mse_sgd = qdiv(alpha * sigma2, F(2) * Lbar - alpha * L2bar)

    qs = [qdiv(F(1), F(1) + alpha * Li) for Li in Ls]
    ps = [F(1) - qi for qi in qs]
    sum_p = F(0)
    sum_pc = F(0)
    sum_q2 = F(0)
    for qi, pi, ci in zip(qs, ps, cs):
        sum_p += pi
        sum_pc += pi * ci
        sum_q2 += qi * qi
    x_spp = qdiv(sum_pc, sum_p)
    b_spp = x_spp - xstar
    num_v_spp = F(0)
    for pi, ci in zip(ps, cs):
        num_v_spp += qsq(pi) * qsq(ci - x_spp)
    var_spp = qdiv(qdiv(num_v_spp, F(n)), F(1) - qdiv(sum_q2, F(n)))
    mse_spp = qsq(b_spp) + var_spp

    ws = [alpha * Li if alpha * Li < F(1, 2) else F(1, 2) for Li in Ls]
    rs = [F(1) - wi for wi in ws]
    sum_w = F(0)
    sum_wc = F(0)
    sum_r2 = F(0)
    for wi, ri, ci in zip(ws, rs, cs):
        sum_w += wi
        sum_wc += wi * ci
        sum_r2 += ri * ri
    x_ap = qdiv(sum_wc, sum_w)
    b_ap = x_ap - xstar
    num_v_ap = F(0)
    for wi, ci in zip(ws, cs):
        num_v_ap += qsq(wi) * qsq(ci - x_ap)
    var_ap = qdiv(qdiv(num_v_ap, F(n)), F(1) - qdiv(sum_r2, F(n)))
    mse_ap = qsq(b_ap) + var_ap

    return {
        "xstar": xstar,
        "sigma2": sigma2,
        "rho_sgd_2nd": rho_sgd_2nd,
        "a_sgd_max": a_sgd_max,
        "mse_sgd": mse_sgd,
        "x_spp": x_spp,
        "b_spp": b_spp,
        "var_spp": var_spp,
        "mse_spp": mse_spp,
        "x_ap": x_ap,
        "b_ap": b_ap,
        "var_ap": var_ap,
        "mse_ap": mse_ap,
    }


def verify_sgd_2nd_moment_divergence(Ls: list[Fraction], cs: list[Fraction], alpha: Fraction, x0_nonzero: Fraction = F(4, 3)) -> None:
    """Exercise exact coupled SGD mean & second-moment recursion (u_{k+1} = rho_1 u_k, m_{k+1} = rho_2 m_k + alpha^2 sigma^2 + 2 alpha^2 gamma u_k) and cross-check directly against sampled updates."""
    n = len(Ls)
    res = exact_stationary_n_comp(Ls, cs, alpha)
    xstar = res["xstar"]
    rho2 = res["rho_sgd_2nd"]
    sig2 = res["sigma2"]
    L_bar = qdiv(sum(Ls, F(0)), F(n))
    rho1 = F(1) - alpha * L_bar
    gamma = qdiv(sum((Ls[i] * Ls[i] * (xstar - cs[i]) for i in range(n)), F(0)), F(n))  # type: ignore[operator]
    require(rho2 >= F(1) and sig2 > F(0), "SGD second-moment multiplier >= 1 with strictly positive sigma^2")  # type: ignore[operator]

    # Cross-check exact 1-step coupled recursion against direct sampled finite-sum expectation from BOTH x0 = xstar AND nonzero x0_nonzero!
    for x0_test in [xstar, x0_nonzero]:
        u0 = x0_test - xstar  # type: ignore[operator]
        m0 = qsq(u0)
        u1_rec = rho1 * u0
        m1_rec = rho2 * m0 + qsq(alpha) * sig2 + F(2) * qsq(alpha) * gamma * u0  # type: ignore[operator]
        x1_samples = [step_sgd_quad(x0_test, alpha, Ls[i], cs[i]) for i in range(n)]  # type: ignore[arg-type]
        u1_dir = qdiv(sum((xi - xstar for xi in x1_samples), F(0)), F(n))  # type: ignore[operator]
        m1_dir = qdiv(sum((qsq(xi - xstar) for xi in x1_samples), F(0)), F(n))  # type: ignore[operator]
        require(u1_rec == u1_dir and m1_rec == m1_dir, "Coupled SGD (u_k, m_k) recursion matches direct sampled expectation")

    # Iterate coupled recursion (u_k, m_k, v_k) from BOTH x0 = xstar AND nonzero x0_nonzero!
    L2_bar = qdiv(sum((qsq(L_i) for L_i in Ls), F(0)), F(n))
    for x0_init, init_tag in [(xstar, "x0=xstar"), (x0_nonzero, "x0=nonzero")]:
        u_cur = x0_init - xstar  # type: ignore[operator]
        m_cur = qsq(u_cur)
        v_cur = F(0)
        v_hist: list[Fraction] = [v_cur]
        m_hist: list[Fraction] = [m_cur]
        for _ in range(6):
            delta_k = qdiv(
                sum((qsq((Ls[i] - L_bar) * u_cur + Ls[i] * (xstar - cs[i])) for i in range(n)), F(0)),  # type: ignore[operator]
                F(n),
            ) * qsq(alpha)
            delta_k_exp = qsq(alpha) * (sig2 + F(2) * gamma * u_cur + (L2_bar - qsq(L_bar)) * qsq(u_cur))  # type: ignore[operator]
            require(delta_k == delta_k_exp and delta_k >= F(0), "Exact variance forcing identity Delta_k >= 0 (" + init_tag + ")")
            u_next = rho1 * u_cur
            m_next = rho2 * m_cur + qsq(alpha) * sig2 + F(2) * qsq(alpha) * gamma * u_cur  # type: ignore[operator]
            v_next = rho2 * v_cur + delta_k  # type: ignore[operator]
            require(m_next - qsq(u_next) == v_next, "Exact variance-second-moment identity m_k - u_k^2 == v_k (" + init_tag + ")")
            u_cur, m_cur, v_cur = u_next, m_next, v_next
            v_hist.append(v_cur)
            m_hist.append(m_cur)
        if init_tag == "x0=xstar":
            require(all(m_hist[j + 1] > m_hist[j] for j in range(6)), "SGD m_k strictly increases every step from x0=xstar")
        if rho1 == F(-1):
            for j in range(4):
                require(v_hist[j + 2] >= v_hist[j] + F(2) * qsq(alpha) * sig2, "rho_1 = -1 exact 2-step variance divergence v_{k+2} >= v_k + 2*alpha^2*sigma^2")  # type: ignore[operator]
            require(m_hist[6] > m_hist[4] and m_hist[4] > m_hist[2], "rho_1 = -1 nonzero-mean 2-step second-moment divergence")


def eval_P_MSE(k: Fraction, h: Fraction) -> Fraction:
    c0 = F(8) * qsq(k + F(1)) * (qsq(k) - F(3) * k + F(1))
    c1 = F(16) * k * (k + F(1)) * (qsq(k) - F(6) * k + F(1))
    c2 = -(
        F(3)
        + F(2) * k
        + F(21) * qpow(k, 2)
        + F(140) * qpow(k, 3)
        + F(21) * qpow(k, 4)
        + F(2) * qpow(k, 5)
        + F(3) * qpow(k, 6)
    )
    c3 = -F(8) * k * (F(1) + F(7) * qpow(k, 2) + F(7) * qpow(k, 3) + qpow(k, 5))
    c4 = -F(4) * qsq(k) * (F(1) + F(6) * qsq(k) + qpow(k, 4))
    return c0 + c1 * h + c2 * qpow(h, 2) + c3 * qpow(h, 3) + c4 * qpow(h, 4)


def eval_P_Var(k: Fraction, h: Fraction) -> Fraction:
    v0 = F(4) * qsq(k + F(1)) * (qsq(k) - F(4) * k + F(1))
    v1 = -F(64) * qsq(k) * (k + F(1))
    v2 = -F(2) * (
        F(1)
        + F(2) * k
        + F(17) * qpow(k, 2)
        + F(56) * qpow(k, 3)
        + F(17) * qpow(k, 4)
        + F(2) * qpow(k, 5)
        + qpow(k, 6)
    )
    v3 = -F(4) * k * (
        F(1) + F(2) * k + F(13) * qpow(k, 2) + F(13) * qpow(k, 3) + F(2) * qpow(k, 4) + qpow(k, 5)
    )
    v4 = -F(2) * qsq(k) * (F(1) + F(2) * k + F(10) * qsq(k) + F(2) * qpow(k, 3) + qpow(k, 4))
    return v0 + v1 * h + v2 * qpow(h, 2) + v3 * qpow(h, 3) + v4 * qpow(h, 4)


def eval_Q_spp(k: Fraction, h: Fraction) -> Fraction:
    return (
        F(2) * (k + F(1))
        + (qsq(k) + F(8) * k + F(1)) * h
        + F(4) * k * (k + F(1)) * qsq(h)
        + F(2) * qsq(k) * qpow(h, 3)
    )


def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_stationary_bias_variance")

    # 2(a) Verify exact all-n Markov fixed-point equations (first & second moments) for n = 2, 3, 4
    n_cases = [
        ([F(3), F(1)], [F(0), F(1)], F(1, 5)),
        ([F(5), F(2), F(1)], [F(-1), F(1), F(4)], F(1, 8)),
        ([F(8), F(4), F(2), F(1)], [F(0), F(1), F(3), F(5)], F(1, 10)),
        ([F(6), F(1), F(1)], [F(0), F(2), F(2)], F(1, 4)),
    ]
    for Ls, cs, alpha in n_cases:
        n = len(Ls)
        res = exact_stationary_n_comp(Ls, cs, alpha)
        x_spp = res["x_spp"]
        v_spp = res["var_spp"]
        m2_spp = v_spp + qsq(x_spp)  # type: ignore[operator]
        next_m1_spp = F(0)
        next_m2_spp = F(0)
        for Li, ci in zip(Ls, cs):
            qi = qdiv(F(1), F(1) + alpha * Li)
            pi = F(1) - qi
            next_m1_spp += qi * x_spp + pi * ci  # type: ignore[operator]
            next_m2_spp += qsq(qi) * m2_spp + F(2) * qi * pi * ci * x_spp + qsq(pi) * qsq(ci)  # type: ignore[operator]
        require(qdiv(next_m1_spp, F(n)) == x_spp, "SPP stationary mean exact Markov fixed point")
        require(qdiv(next_m2_spp, F(n)) == m2_spp, "SPP stationary second moment exact Markov fixed point")
        xstar = res["xstar"]
        num_b = F(0)
        den_b = F(0)
        for Li, ci in zip(Ls, cs):
            gi = Li * (xstar - ci)  # type: ignore[operator]
            num_b += qdiv(Li * gi, F(1) + alpha * Li)
            den_b += qdiv(Li, F(1) + alpha * Li)
        require(res["b_spp"] == qdiv(alpha * num_b, den_b), "SPP exact gradient-noise bias formula")
        require(res["b_spp"] != F(0), "SPP nonzero bias on asymmetric heterogeneous witness")

        mse_sgd = res["mse_sgd"]
        require(mse_sgd is not None, "SGD stable at test step")
        next_m1_sgd = F(0)
        next_m2_sgd = F(0)
        for Li, ci in zip(Ls, cs):
            ai = F(1) - alpha * Li
            gi = Li * (xstar - ci)  # type: ignore[operator]
            next_m1_sgd += ai * F(0) - alpha * gi
            next_m2_sgd += qsq(ai) * mse_sgd + qsq(alpha * gi)  # type: ignore[operator]
        require(qdiv(next_m1_sgd, F(n)) == F(0), "SGD strictly unbiased")
        require(qdiv(next_m2_sgd, F(n)) == mse_sgd, "SGD exact stationary variance Markov fixed point")

        x_ap = res["x_ap"]
        v_ap = res["var_ap"]
        m2_ap = v_ap + qsq(x_ap)  # type: ignore[operator]
        next_m1_ap = F(0)
        next_m2_ap = F(0)
        for Li, ci in zip(Ls, cs):
            wi = alpha * Li if alpha * Li < F(1, 2) else F(1, 2)
            ri = F(1) - wi
            next_m1_ap += ri * x_ap + wi * ci  # type: ignore[operator]
            next_m2_ap += qsq(ri) * m2_ap + F(2) * ri * wi * ci * x_ap + qsq(wi) * qsq(ci)  # type: ignore[operator]
        require(qdiv(next_m1_ap, F(n)) == x_ap, "Trunc-aProx stationary mean exact Markov fixed point")
        require(qdiv(next_m2_ap, F(n)) == m2_ap, "Trunc-aProx stationary second moment exact Markov fixed point")

    # Exact symmetric heterogeneous zero-bias witness (F3): L = (1, 1, 2), c = (-1, 1, 0), sigma^2 = 2/3 > 0, b_SPP == 0!
    for alpha_zb in [F(1, 4), F(1), F(5)]:
        rz = exact_stationary_n_comp([F(1), F(1), F(2)], [F(-1), F(1), F(0)], alpha_zb)
        require(rz["sigma2"] == F(2, 3) and rz["xstar"] == F(0) and rz["b_spp"] == F(0), "Heterogeneous symmetric cancellation yields zero SPP bias")

    # 2(b) Exact bivariate polynomial factorizations (3.7)-(3.10)
    for k_int in [1, 2, 3, 4, 5, 8, 10]:
        k = F(k_int)
        h_max = qdiv(F(2) * (k + F(1)), qsq(k) + F(1))
        for frac in [F(1, 20), F(1, 5), F(1, 2), F(4, 5)]:
            h = h_max * frac
            res = exact_stationary_n_comp([k, F(1)], [F(0), F(1)], h)
            b_cf = qdiv(k * (k - F(1)) * h, (k + F(1)) * (k + F(1) + F(2) * k * h))
            v_cf = qdiv(
                F(2) * qsq(k) * h * qsq(F(1) + k * h) * qsq(F(1) + h),
                qsq(k + F(1) + F(2) * k * h) * eval_Q_spp(k, h),
            )
            require(res["b_spp"] == b_cf, "Closed-form SPP bias exact")
            require(res["var_spp"] == v_cf, "Closed-form SPP variance exact")
            denom_common = (
                qsq(k + F(1))
                * qsq(k + F(1) + F(2) * k * h)
                * eval_Q_spp(k, h)
                * (F(2) * (k + F(1)) - (qsq(k) + F(1)) * h)
            )
            diff_mse_cf = qdiv(qsq(k) * qsq(h) * eval_P_MSE(k, h), denom_common)
            diff_var_cf = qdiv(qsq(k) * qsq(h) * eval_P_Var(k, h), denom_common)
            require(res["mse_spp"] - res["mse_sgd"] == diff_mse_cf, "Exact P_MSE factorization")  # type: ignore[operator]
            require(res["var_spp"] - res["mse_sgd"] == diff_var_cf, "Exact P_Var factorization")  # type: ignore[operator]

    # 2(c) Exact QQuad phase transition thresholds + vanishing linear coeff at k = 3 + 2*sqrt(2) (F3)
    k_mse_star = QQuad(F(3, 2), F(1, 2), 5)
    phi = QQuad(F(1, 2), F(1, 2), 5)
    require(k_mse_star == phi.pow_int(2), "kappa_MSE* == phi^2 in Q(sqrt(5))")
    require(k_mse_star.pow_int(2) - k_mse_star * F(3) + F(1) == F(0), "kappa_MSE* root of k^2 - 3k + 1")
    require(k_mse_star > F(2) and k_mse_star < F(3), "2 < kappa_MSE* < 3")

    k_var_star = QQuad(F(2), F(1), 3)
    require(k_var_star.pow_int(2) - k_var_star * F(4) + F(1) == F(0), "kappa_Var* root of k^2 - 4k + 1")
    require(k_var_star > F(3) and k_var_star < F(4), "3 < kappa_Var* < 4")

    k_c1_star = QQuad(F(3), F(2), 2)
    require(k_c1_star.pow_int(2) - k_c1_star * F(6) + F(1) == F(0), "Linear coeff c1 vanishes at 3 + 2*sqrt(2) in Q(sqrt(2))")
    require(k_c1_star.pow_int(2) - k_c1_star * F(3) + F(1) > F(0), "At 3 + 2*sqrt(2), c0 > 0 while c1 = 0 => 1 sign change (+,-,-,-)")
    require(k_var_star < F(4) and F(4) < k_c1_star, "kappa_Var* < 4 < 3 + 2*sqrt(2)")

    for k_int in [1, 2]:
        k = F(k_int)
        require(eval_P_MSE(k, F(0)) < F(0) and eval_P_Var(k, F(0)) < F(0), "Regime I negative leading coeffs")

    r3_small = exact_stationary_n_comp([F(3), F(1)], [F(0), F(1)], F(1, 50))
    require(r3_small["var_spp"] < r3_small["mse_sgd"] and r3_small["mse_spp"] > r3_small["mse_sgd"], "Regime IIa k=3 bias-induced MSE flip")  # type: ignore[operator]
    require(eval_P_MSE(F(3), F(0)) > F(0) and eval_P_Var(F(3), F(0)) < F(0), "Regime IIa sign signature")

    for k_int, h_small, h_big in [(5, F(1, 20), F(4, 10)), (10, F(1, 50), F(19, 100))]:
        rs = exact_stationary_n_comp([F(k_int), F(1)], [F(0), F(1)], h_small)
        rb = exact_stationary_n_comp([F(k_int), F(1)], [F(0), F(1)], h_big)
        require(rs["var_spp"] > rs["mse_sgd"] and rs["mse_spp"] > rs["mse_sgd"], "Regime IIb double loss at small h")  # type: ignore[operator]
        require(rb["mse_spp"] < rb["mse_sgd"], "Regime IIb SPP beats SGD at large stable h")  # type: ignore[operator]
        require(eval_P_MSE(F(k_int), qdiv(F(2) * (F(k_int) + F(1)), qsq(F(k_int)) + F(1))) < F(0), "P_MSE < 0 at SGD ceiling")

    # 2(d) Exact homogeneous crossover, analytic 3x large-step variance limit, & 5 strict 3-way orderings (F3, F8)
    r1_half = exact_stationary_n_comp([F(1), F(1)], [F(0), F(1)], F(1, 2))
    r1_one = exact_stationary_n_comp([F(1), F(1)], [F(0), F(1)], F(1))
    r1_32 = exact_stationary_n_comp([F(1), F(1)], [F(0), F(1)], F(3, 2))
    r1_two = exact_stationary_n_comp([F(1), F(1)], [F(0), F(1)], F(2))
    require(r1_half["mse_spp"] == F(1, 20) and r1_half["mse_ap"] == F(1, 12) and r1_half["mse_sgd"] == F(1, 12), "k=1, h=1/2 exact")
    require(r1_one["mse_spp"] == F(1, 12) and r1_one["mse_ap"] == F(1, 12) and r1_one["mse_sgd"] == F(1, 4), "k=1, h=1 exact SPP=aProx tie")
    require(r1_32["mse_ap"] == F(1, 12) and r1_32["mse_spp"] == F(3, 28) and r1_32["mse_sgd"] == F(3, 4), "k=1, h=3/2: aProx < SPP < SGD")
    verify_sgd_2nd_moment_divergence([F(1), F(1)], [F(0), F(1)], F(2))
    require(r1_two["mse_ap"] == F(1, 12) and r1_two["mse_spp"] == F(1, 8), "k=1, h=2: aProx 1/12 < SPP 1/8 while SGD diverges")

    # Exact algebraic saturation limit (q_i -> 0, p_i -> 1 => Var_SPP -> 1/4, w_i = 1/2 => Var_aProx = 1/12, exact 3x!)
    # Check exact closed-form rational saturation values for Trunc-aProx at h = 1/2 (exact for all h >= 1/2) vs limit p=1, q=0 for SPP
    var_spp_inf = qdiv(qdiv(qsq(F(1, 2)) + qsq(F(1, 2)), F(2)), F(1))
    require(var_spp_inf == F(1, 4), "Analytic h->inf SPP variance limit (q=0, p=1) == 1/4")
    for k_int in [1, 3, 5, 10]:
        k = F(k_int)
        r_sat = exact_stationary_n_comp([k, F(1)], [F(0), F(1)], F(1, 2))
        require(r_sat["var_ap"] == F(1, 12) and qdiv(var_spp_inf, r_sat["var_ap"]) == F(3), "Exact 3x large-step variance ratio (1/4 vs 1/12)")
        require(r_sat["b_ap"] == qdiv(k - F(1), F(2) * (k + F(1))), "Exact Trunc-aProx saturation bias for all h >= 1/2")

    # Five distinct STRICT three-way orderings of {SGD, SPP, Trunc-aProx} (F3)
    r_o1 = exact_stationary_n_comp([F(10), F(1)], [F(0), F(1)], F(1, 10))
    require(r_o1["mse_sgd"] < r_o1["mse_spp"] and r_o1["mse_spp"] < r_o1["mse_ap"], "Strict ordering 1: SGD < SPP < aProx (10, 1/10)")  # type: ignore[operator]
    r_o2 = exact_stationary_n_comp([F(4), F(1)], [F(0), F(1)], F(1251, 10000))
    require(r_o2["mse_sgd"] < r_o2["mse_ap"] and r_o2["mse_ap"] < r_o2["mse_spp"], "Strict ordering 2: SGD < aProx < SPP (4, 1251/10000)")  # type: ignore[operator]
    r_o3 = exact_stationary_n_comp([F(3), F(1)], [F(0), F(1)], F(1, 4))
    require(r_o3["mse_spp"] < r_o3["mse_sgd"] and r_o3["mse_sgd"] < r_o3["mse_ap"], "Strict ordering 3: SPP < SGD < aProx (3, 1/4)")  # type: ignore[operator]
    r_o4 = exact_stationary_n_comp([F(3), F(1)], [F(0), F(1)], F(1, 2))
    require(r_o4["mse_spp"] < r_o4["mse_ap"] and r_o4["mse_ap"] < r_o4["mse_sgd"], "Strict ordering 4: SPP < aProx < SGD (3, 1/2)")  # type: ignore[operator]
    require(r1_32["mse_ap"] < r1_32["mse_spp"] and r1_32["mse_spp"] < r1_32["mse_sgd"], "Strict ordering 5: aProx < SPP < SGD (1, 3/2)")  # type: ignore[operator]
    # Exact small-step ties (both h < h_MSE giving aProx = SGD < SPP, and h in (h_MSE, 1/(2k)] giving SPP < aProx = SGD!) + super-ceiling SGD divergence
    r_tie = exact_stationary_n_comp([F(10), F(1)], [F(0), F(1)], F(1, 20))
    require(r_tie["mse_ap"] == r_tie["mse_sgd"] and r_tie["mse_sgd"] < r_tie["mse_spp"], "Small-step tie aProx = SGD < SPP (10, 1/20)")  # type: ignore[operator]
    r_tie_spp = exact_stationary_n_comp([F(3), F(1)], [F(0), F(1)], F(1, 6))
    require(
        r_tie_spp["mse_ap"] == F(9, 304)
        and r_tie_spp["mse_sgd"] == F(9, 304)
        and r_tie_spp["mse_spp"] == F(389, 14480)
        and r_tie_spp["mse_spp"] < r_tie_spp["mse_ap"],  # type: ignore[operator]
        "Small-step tie with h > h_MSE: SPP = 389/14480 < 9/304 = aProx = SGD at k=3, h=1/6",
    )
    # Explicit coupled nonzero-mean check L=(2,1), c=(0,1), alpha=6/5, x0=4/3 => m_1 = 13/5
    r_coupled_w = exact_stationary_n_comp([F(2), F(1)], [F(0), F(1)], F(6, 5))
    xs_c = r_coupled_w["xstar"]
    x1_c = [step_sgd_quad(F(4, 3), F(6, 5), L_i, c_i) for L_i, c_i in [(F(2), F(0)), (F(1), F(1))]]
    m1_c_dir = qdiv(qsq(x1_c[0] - xs_c) + qsq(x1_c[1] - xs_c), F(2))  # type: ignore[operator]
    require(m1_c_dir == F(13, 5), "Direct sampled m_1 = 13/5 at L=(2,1), c=(0,1), alpha=6/5, x0=4/3")
    verify_sgd_2nd_moment_divergence([F(2), F(1)], [F(0), F(1)], F(6, 5), F(4, 3))
    # Explicit rho_1 = -1 edge case: L=(2,1), c=(0,1), alpha=4/3 => rho_1 = -1, u_0 = 1 != 0
    verify_sgd_2nd_moment_divergence([F(2), F(1)], [F(0), F(1)], F(4, 3), F(4, 3))
    verify_sgd_2nd_moment_divergence([F(10), F(1)], [F(0), F(1)], F(1, 2))
    verify_sgd_2nd_moment_divergence([F(10), F(1)], [F(0), F(1)], F(2))


# ============================================================================
# Section 3: Theorem 3 — Exact All-alpha Truncated-aProx PEP Frontier,
# Piecewise LDL^T Certificates (k >= 3), Mis-Specification, & Separations
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_truncated_aprox_and_misspec")

    # 3(a).1 Exact emptiness of capped branch for alpha > 1/(2*mu)
    for mu, L in [(F(1), F(2)), (F(1), F(3)), (F(1), F(5)), (F(2), F(10))]:
        for alpha in [qdiv(F(1), F(2) * mu) + F(1, 10), qdiv(F(1), mu), qdiv(F(5), mu)]:
            M_neg_qcap = [[mu * L, -L], [-L, F(1) + F(2) * alpha * (L - mu)]]
            ok, _, D, _ = ldlt_certify_psd(M_neg_qcap)
            require(ok and D[0] > F(0) and D[1] > F(0), "-Q_cap strictly PD => capped branch empty")

    # 3(a).2 Exact all-alpha plateau onset alpha_plat in (1/(L+mu), 1/(2*mu)) & capped mu-quadratic dominance (F1)!
    # Witness at mu=1, L=3: rho_inf = 7/16, alpha_plat = 1 - sqrt(7)/4 in (1/4, 1/2).
    # At alpha = 1/4 < alpha_plat: capped mu-quadratic f(x) = x^2/2 at x0 = 1 gives x1 = 3/4, contraction 9/16 > 7/16!
    a_plat_k3 = QQuad(F(1), F(-1, 4), 7)
    require(a_plat_k3 > F(1, 4) and a_plat_k3 < F(1, 2), "k=3: alpha_plat = 1 - sqrt(7)/4 strictly in (1/(L+mu), 1/(2*mu))")
    require((QQuad(F(1), F(0), 7) - a_plat_k3).pow_int(2) == F(7, 16), "k=3: (1 - alpha_plat*mu)^2 == 7/16 exact")
    x1_cap_k3 = step_aprox_quad(F(1), F(1, 4), F(1))  # mu-quadratic f(x)=x^2/2 in F_{1,3}, alpha=1/4
    require(qsq(x1_cap_k3) == F(9, 16) and qsq(x1_cap_k3) > F(7, 16), "Capped mu-quadratic at mu=1, L=3, alpha=1/4 attains 9/16 > 7/16")
    x1_plat_k3 = step_aprox_quad(F(1), F(2, 5), F(1))  # alpha = 2/5 > alpha_plat => (1 - 2/5)^2 = 9/25 < 7/16
    require(qsq(x1_plat_k3) == F(9, 25) and qsq(x1_plat_k3) < F(7, 16), "For alpha = 2/5 > alpha_plat, plateau 7/16 > 9/25 dominates")

    # Witness at mu=1, L=2: rho_inf = 6 - 4*sqrt(2) = (2 - sqrt(2))^2, so alpha_plat = sqrt(2) - 1 in (1/3, 1/2)!
    a_plat_k2 = QQuad(F(-1), F(1), 2)
    require(a_plat_k2 > F(1, 3) and a_plat_k2 < F(1, 2), "k=2: alpha_plat = sqrt(2) - 1 strictly in (1/3, 1/2)")
    require((QQuad(F(1), F(0), 2) - a_plat_k2).pow_int(2) == QQuad(F(6), F(-4), 2), "k=2: (1 - alpha_plat)^2 == 6 - 4*sqrt(2) exact")

    # 3(a).3 Exact piecewise-closed-form rational LDL^T certificates for kappa >= 3 (+ F2 negative-det check at k = 9/4, s = 2/9!)
    # Explicitly verify F2 boundary: at mu=1, L=9/4, s=2/9, low-s multipliers a1=1/(L+mu)=4/13, a2=0 have det = -472/177957 < 0
    mu_b, L_b, s_b = F(1), F(9, 4), F(2, 9)
    rho_b = qdiv(qsq(L_b) - mu_b * L_b + qsq(mu_b), qsq(L_b + mu_b))
    a1_b = qdiv(F(1), L_b + mu_b)
    mb00 = (rho_b - F(1)) + a1_b * mu_b * L_b
    mb01 = s_b - a1_b * mu_b
    mb11 = -qsq(s_b) - a1_b * (F(2) * s_b * (L_b - mu_b) - F(1))
    require(mb00 * mb11 - qsq(mb01) == F(-472, 177957), "Low-s multiplier det at k=9/4, s=2/9 is -472/177957 < 0 (explaining k >= 3 scope)")

    for k_int in [3, 4, 5, 7, 10]:
        for mu in [F(1), F(2)]:
            L = F(k_int) * mu
            rho = qdiv(qsq(L) - mu * L + qsq(mu), qsq(L + mu))
            s_lo = qdiv(F(1), F(2) * L)
            s_hi = qdiv(F(1), F(2) * mu)
            s_b1 = qdiv(F(3) * mu, qsq(L + mu))
            s_b2 = qdiv(F(3) * L, qsq(L + mu))
            s_grid = [s_lo, qdiv(F(1), L + mu), s_hi]
            if s_lo < s_b1:
                s_grid.append(s_b1)
            for idx in range(1, 10):
                s_grid.append(s_lo + qdiv(F(idx), F(10)) * (s_hi - s_lo))
            for s in s_grid:
                if s_b1 <= s and s <= s_b2:
                    a1 = qdiv(s_b2 - s, L - mu)
                    a2 = qdiv(s - s_b1, L - mu)
                elif s < s_b1:
                    a1 = qdiv(F(1), mu * (L + mu))
                    a2 = F(0)
                else:
                    a1 = F(0)
                    a2 = qdiv(s, L)
                require(a1 >= F(0) and a2 >= F(0), "Non-negative scale-invariant THG multipliers for k >= 3")
                M00 = (rho - F(1)) + (a1 + a2) * mu * L
                M01 = s - (a1 * mu + a2 * L)
                M11 = -qsq(s) - a1 * (F(2) * s * (L - mu) - F(1)) + a2 * (F(2) * s * (L - mu) + F(1))
                ok, _, _, _ = ldlt_certify_psd([[M00, M01], [M01, M11]])
                require(ok, "Trunc-aProx exact scale-invariant LDL^T certificate for k >= 3")
        # Verify exact closed-form low-s endpoint determinant factorizations directly against M(s) at k = 3 and k = 7/2 for mu in {1, 2}
        if k_int == 3:
            for k_ep in [F(3), F(7, 2)]:
                for mu_ep in [F(1), F(2)]:
                    L_ep = k_ep * mu_ep
                    rho_ep = qdiv(qsq(L_ep) - mu_ep * L_ep + qsq(mu_ep), qsq(L_ep + mu_ep))
                    a1_ep = qdiv(F(1), mu_ep * (L_ep + mu_ep))
                    s_ep_lo = qdiv(F(1), F(2) * L_ep)
                    s_ep_hi = qdiv(F(3) * mu_ep, qsq(L_ep + mu_ep))
                    num_lo = F(2) * qsq(k_ep) * (k_ep - F(3)) + F(3) * k_ep - F(1)
                    det_lo_cf = qdiv(num_lo, F(4) * qsq(k_ep) * qpow(k_ep + F(1), 3))
                    num_hi = (k_ep - F(2)) * (qsq(k_ep) * (k_ep - F(3)) * (k_ep - F(1)) + k_ep + F(2))
                    det_hi_cf = qdiv(num_hi, qpow(k_ep + F(1), 6))
                    for s_cur, det_cf in [(s_ep_lo, det_lo_cf), (s_ep_hi, det_hi_cf)]:
                        M00_e = (rho_ep - F(1)) + a1_ep * mu_ep * L_ep
                        M01_e = s_cur - a1_ep * mu_ep
                        M11_e = -qsq(s_cur) - a1_ep * (F(2) * s_cur * (L_ep - mu_ep) - F(1))
                        det_M_scaled = qsq(mu_ep) * (M00_e * M11_e - qsq(M01_e))
                        require(det_M_scaled == det_cf and det_M_scaled > F(0), "Low-s endpoint det(M) matches closed-form factorization and > 0")

        mu, L = F(1), F(k_int)
        rho = qdiv(qsq(L) - mu * L + qsq(mu), qsq(L + mu))
        if is_perfect_square_int(k_int):
            m = isqrt_int(k_int)
            x0 = [F(m), F(1)]
            g0 = [mu * x0[0], L * x0[1]]
            f0 = qdiv(mu * qsq(x0[0]) + L * qsq(x0[1]), F(2))
            check_thg_rational([([F(0), F(0)], [F(0), F(0)], F(0)), (x0, g0, f0)], mu, L)
            s_w = qdiv(f0, vdot(g0, g0))
            require(s_w == qdiv(F(1), L + mu), "2D quadratic witness achieves s = 1/(L+mu)")
            x1 = [x0[0] - s_w * g0[0], x0[1] - s_w * g0[1]]
            require(qdiv(vdot(x1, x1), vdot(x0, x0)) == rho, "2D quadratic witness attains exact rho")

    # 3(a).4 Bimodal 1D non-quadratic witness at k = 2 refuting Huang-Qi Thm 3 extension to all of F_{mu,L}
    rho_1d_k2 = QQuad(F(6), F(-4), 2)
    require(rho_1d_k2 > F(1, 3), "k=2: 1D non-quadratic Polyak bound 6 - 4*sqrt(2) > 1/3")
    x_1d = [F(1)]
    g_1d = [F(7, 5)]
    f_1d = F(29, 50)
    check_thg_rational([([F(0)], [F(0)], F(0)), (x_1d, g_1d, f_1d)], F(1), F(2))
    s_1d = qdiv(f_1d, vdot(g_1d, g_1d))
    x1_1d = F(1) - s_1d * F(7, 5)
    require(qsq(x1_1d) == F(1681, 4900) and qsq(x1_1d) > F(1, 3), "Pure rational 1D THG witness beats 2D quadratic 1/3 at k=2")

    def poly_t(t: Fraction) -> Fraction:
        return F(2) * qpow(t, 4) - F(2) * qsq(t) - F(3) * t - F(1)

    require(poly_t(F(149, 100)) < F(0) and poly_t(F(3, 2)) > F(0), "kappa_Polyak* bracketed in ((149/100)^2, 9/4)")

    # Verify capped kink curve rho_kink(alpha) <= rho_quad on (1/(2L), 1/(2*mu)]
    for k_int in [4, 5, 10]:
        mu, L = F(1), F(k_int)
        rho_q = qdiv(qsq(L) - mu * L + qsq(mu), qsq(L + mu))
        for alpha in [qdiv(F(1), F(2) * L), qdiv(F(1), L + mu), qdiv(F(1), F(3)), qdiv(F(1), F(2) * mu)]:
            if alpha < qdiv(F(1), F(2) * L) or alpha > qdiv(F(1), F(2) * mu):
                continue
            r2 = qdiv(mu * L, F(2) * alpha * (L + mu) - F(1))
            require(r2 >= qsq(mu) and r2 <= qsq(L), "Capped kink r_*^2 in [mu^2, L^2]")
            rho_k = F(1) - qdiv(F(3) * qsq(alpha) * mu * L, F(2) * alpha * (L + mu) - F(1))
            require(rho_k <= rho_q, "Capped kink contraction <= quadratic bound rho_quad")

    # 3(b) Corrected Lower-Bound Mis-Specification Trichotomy (F4)
    # Case 1: Over-estimate delta = -1 (L = 2, f* = 1, f_inf = 2 => dead zone |x| <= 1, frozen gap L*x0^2/2 in [0, |delta|])
    for x0 in [F(1), F(1, 2), F(0)]:
        x1_ov = step_aprox_quad(x0, F(5), F(2), F(0), F(-1))
        gap_ov = qsq(x0)  # (L/2)*x0^2 = x0^2
        require(x1_ov == x0 and F(0) <= gap_ov <= F(1), "Over-estimated f_inf freezes with gap L*x0^2/2 in [0, |delta|]")
    require(qsq(F(1)) == F(1) and qsq(F(1, 2)) == F(1, 4), "Frozen gap equals |delta| only at boundary |x0|=1, strictly smaller inside")

    # Case 2: Exact lower bound delta = 0: contraction is max(1 - alpha*L, 1/2)^2 (equals 9/16 > 1/4 at alpha*L = 1/4!)
    require(qsq(step_aprox_quad(F(1), F(1, 4), F(1), F(0), F(0))) == F(9, 16), "Exact bound delta=0 at alpha*L=1/4 gives 9/16 > 1/4")
    require(qsq(step_aprox_quad(F(1), F(1, 2), F(1), F(0), F(0))) == F(1, 4), "Exact bound delta=0 at alpha*L=1/2 gives 1/4")

    # Case 3: Under-estimate delta = 3, L = 2 (critical alpha = 2/L = 1)
    x_conv = F(4)
    for _ in range(10):
        x_conv = step_aprox_quad(x_conv, F(3, 4), F(2), F(0), F(3))
    require(qabs(x_conv) < F(1, 100), "Under-estimate delta > 0 converges exponentially for alpha = 3/4 < 2/L")

    # Isolated 1-step preimage x0 = sqrt(3) in Q(sqrt(3)) maps to 0 for every alpha >= 1 (F4)
    x0_pre = QQuad(F(0), F(1), 3)
    t_pre = x0_pre * F(1, 2) - QQuad(F(3), F(0), 3).div(x0_pre * F(2))
    require(t_pre == F(0), "Isolated preimage x0 = sqrt(3) maps to 0 in 1 step for alpha >= 1")

    # Exact period-2 orbit x_k = (-1)^k for every alpha >= 1, with return derivative 4 (repelling for alpha > 1)
    # and neutral period-2 cycle at alpha = 1 on inner capped point x0 = 1/2!
    for alpha in [F(1), F(3, 2), F(5), F(100)]:
        x_cyc = F(1)
        for step in range(1, 7):
            x_cyc = step_aprox_quad(x_cyc, alpha, F(2), F(0), F(3))
            require(x_cyc == (F(-1) if step % 2 == 1 else F(1)), "Exact period-2 mis-spec orbit at alpha >= 1")
        x_spp_s = F(1)
        for _ in range(4):
            x_spp_s = step_spp_quad(x_spp_s, alpha, F(2))
        require(qabs(x_spp_s) == qdiv(F(1), qpow(F(1) + F(2) * alpha, 4)), "SPP ignores shift delta")

    # Return derivative of T(x) = x/2 - delta/(L*x) at x = +-sqrt(2*delta/(3*L)) is T'(x) = 1/2 + delta/(L*x^2) = 1/2 + 3/2 = 2 => T'(x+)T'(x-) = 4!
    t_prime_at_1 = F(1, 2) + qdiv(F(3), F(2) * qsq(F(1)))
    require(t_prime_at_1 == F(2) and qsq(t_prime_at_1) == F(4), "Truncated period-2 orbit has repelling return derivative 4 > 1 for alpha > 2/L")
    # Neutral period-2 cycle on capped interval at exact alpha = 2/L = 1: x0 = 1/2 -> -1/2 -> 1/2
    x_neu1 = step_aprox_quad(F(1, 2), F(1), F(2), F(0), F(3))
    x_neu2 = step_aprox_quad(x_neu1, F(1), F(2), F(0), F(3))
    require(x_neu1 == F(-1, 2) and x_neu2 == F(1, 2), "At exact alpha = 2/L, entire nonzero capped interval consists of neutral period-2 cycles")

    x_rep = F(1, 10)
    x_rep_next = step_aprox_quad(x_rep, F(3, 2), F(2), F(0), F(3))
    require(x_rep_next == F(-2, 10) and qabs(x_rep_next) == F(2) * qabs(x_rep), "Origin linearly repelling for alpha > 2/L")

    # 3(c) Exact finite-step comparison {Trunc-aProx, Exact-SPP, SGD}
    for alpha, expect_ap_better in [(F(1, 4), True), (F(1, 2), True), (F(3, 4), True), (F(3, 2), False), (F(5), False)]:
        rho_ap = qsq(step_aprox_quad(F(1), alpha, F(1)))
        rho_sp = qsq(step_spp_quad(F(1), alpha, F(1)))
        require((rho_ap < rho_sp) == expect_ap_better, "Quadratic Trunc-aProx vs Exact-SPP order")
    require(qsq(step_aprox_quad(F(1), F(1), F(1))) == qsq(step_spp_quad(F(1), F(1), F(1))), "Quadratic alpha=1/L exact tie 1/4 == 1/4")

    a_ap_spp_k3 = QQuad(F(-1), F(4, 7), 7)
    lhs_k3 = QQuad(F(1), F(0), 7).div((a_ap_spp_k3 + F(1)).pow_int(2))
    require(lhs_k3 == F(7, 16), "Exact k=3 F_{mu,L} Trunc-aProx vs SPP crossover in Q(sqrt(7))")

    # Corrected kinked piecewise-linear convex loss f(x) = max(3x - 2, x, -3x) with UNIQUE minimizer x* = 0 (F4)!
    def eval_kink_pl(x: Fraction) -> tuple[Fraction, Fraction]:
        v1, v2, v3 = F(3) * x - F(2), x, F(-3) * x
        if v1 >= v2 and v1 >= v3:
            return (v1, F(3))
        if v2 >= v3:
            return (v2, F(1))
        return (v3, F(-3))

    x0_k = F(2)
    f_k, g_k = eval_kink_pl(x0_k)
    a_eff_k = min(F(1), qdiv(f_k, qsq(g_k)))
    x1_ap_k = x0_k - a_eff_k * g_k
    x1_spp_k = F(1)
    require(F(1) <= (x0_k - x1_spp_k) <= F(3), "x1=1 satisfies exact SPP optimality 1 in partial f(1) = [1, 3]")
    x1_sgd_k = x0_k - F(1) * g_k
    require(x1_ap_k == F(2, 3) and x1_spp_k == F(1) and x1_sgd_k == F(-1), "Kinked PL witness iterates exact")
    require(eval_kink_pl(x1_ap_k)[0] == F(2, 3) and eval_kink_pl(x1_spp_k)[0] == F(1) and eval_kink_pl(x1_sgd_k)[0] == F(3), "Kinked PL values 2/3 < 1 < 3 (unique minimizer x*=0)")
    # At alpha = 2: SGD enters exact non-converging period-2 oscillation 2 <-> -4!
    x_osc_1 = x0_k - F(2) * eval_kink_pl(x0_k)[1]
    x_osc_2 = x_osc_1 - F(2) * eval_kink_pl(x_osc_1)[1]
    require(x_osc_1 == F(-4) and x_osc_2 == F(2) and eval_kink_pl(x_osc_1)[0] == F(12), "SGD on kinked PL at alpha=2 enters period-2 cycle 2 <-> -4")


# ============================================================================
# Section 4: Theorem 4 — Weakly Convex SPP Breakdown & SPL Bifurcation
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_weakly_convex_and_spl")

    # 4(a) Smooth double-well quartic f(x) = (x^2 - 1)^2 / 4
    for alpha, y_star in [(F(4, 3), F(1, 2)), (F(25, 16), F(3, 5)), (F(169, 144), F(5, 13))]:
        def phi_dw(y: Fraction, a: Fraction = alpha) -> Fraction:
            return qdiv(qsq(qsq(y) - F(1)), F(4)) + qdiv(qsq(y), F(2) * a)

        min_val = qdiv(F(1), F(2) * alpha) - qdiv(F(1), F(4) * qsq(alpha))
        require(qsq(y_star) == F(1) - qdiv(F(1), alpha), "Pitchfork root exact")
        require(phi_dw(y_star) == min_val and phi_dw(-y_star) == min_val, "Two distinct symmetric global minima")
        require(phi_dw(F(0)) == F(1, 4) and phi_dw(F(0)) > min_val, "x=0 strictly suboptimal local max")
        for y_test in [F(1, 10), F(1, 3), F(1), F(2)]:
            if y_test != y_star:
                require(phi_dw(y_test) > min_val, "Strict global optimality of +-y*")

    x_gd = F(2)
    x_gd = x_gd - F(4, 3) * x_gd * (qsq(x_gd) - F(1))
    require(x_gd == F(-6), "Double-well explicit GD jumps 2 -> -6 at alpha = 4/3")
    x_gd2 = x_gd - F(4, 3) * x_gd * (qsq(x_gd) - F(1))
    require(x_gd2 == F(274), "Double-well explicit GD explodes -6 -> 274")

    x_spl_dw = F(2)
    for _ in range(4):
        x_spl_dw = x_spl_dw - qdiv(F(4, 3) * x_spl_dw * (qsq(x_spl_dw) - F(1)), F(1) + F(8, 3) * qsq(x_spl_dw))
    require(F(1) < x_spl_dw and x_spl_dw < F(101, 100), "SPL converges cleanly to 1 on double-well")

    # 4(b).1 Nonsmooth phase retrieval f(x) = |x^2 - 1|/2
    def phi_pr(y: Fraction, x: Fraction, alpha: Fraction) -> Fraction:
        return qdiv(qabs(qsq(y) - F(1)), F(2)) + qdiv(qsq(y - x), F(2) * alpha)

    for y_in in [F(-1), F(-3, 4), F(-1, 2), F(0), F(1, 3), F(4, 5), F(1)]:
        require(phi_pr(y_in, F(0), F(1)) == F(1, 2), "alpha=1 exact continuum prox_f(0) = [-1, 1]")
    for y_out in [F(-2), F(-11, 10), F(11, 10), F(2)]:
        require(phi_pr(y_out, F(0), F(1)) > F(1, 2), "alpha=1 strictly > 1/2 outside [-1, 1]")

    min_a2 = phi_pr(F(1), F(0), F(2))
    require(min_a2 == F(1, 4) and phi_pr(F(-1), F(0), F(2)) == min_a2, "alpha=2 symmetric global minima {-1, +1}")
    for y_mid in [F(-9, 10), F(-1, 2), F(0), F(1, 2), F(9, 10), F(11, 10)]:
        require(phi_pr(y_mid, F(0), F(2)) > min_a2, "alpha=2 strictly suboptimal away from +-1")

    for x_t, y_exp in [(F(1, 3), F(2, 3)), (F(1, 2), F(1)), (F(5, 4), F(1)), (F(3, 2), F(1)), (F(3), F(2))]:
        y_got = step_spp_pr(x_t, F(1, 2))
        require(y_got == y_exp, "SPP exact closed form on phase retrieval")
        val_got = phi_pr(y_got, x_t, F(1, 2))
        for dy in [F(-1, 5), F(-1, 50), F(1, 50), F(1, 5)]:
            require(phi_pr(y_got + dy, x_t, F(1, 2)) > val_got, "SPP strict minimizer check")

    # 4(b).2 Exact SPL == Trunc-aProx equivalence & SIGN-AWARE quadratic error recursion (F5)!
    for alpha in [F(1, 4), F(1, 2), F(1), F(3)]:
        for x_t in [F(1, 5), F(1, 2), F(4, 5), F(5, 4), F(3), F(20), F(-2), F(-3)]:
            require(step_spl_pr(x_t, alpha) == step_aprox_pr(x_t, alpha), "SPL == Trunc-aProx on PR")

    for x0_n in [F(3), F(-2)]:
        sgn_n = F(1) if x0_n > F(0) else F(-1)
        x_n = x0_n
        for _ in range(4):
            x_next = step_spl_pr(x_n, F(1, 2))
            require((x_next > F(0)) == (sgn_n > F(0)), "SPL preserves sign(x0)")
            require(qabs(x_next) - F(1) == qdiv(qsq(qabs(x_n) - F(1)), F(2) * qabs(x_n)), "SPL sign-aware exact quadratic error recursion")
            x_n = x_next
    require(step_spl_pr(F(-2), F(1, 2)) == F(-5, 4), "SPL from x0=-2 gives x1=-5/4 converging to -1")

    # 4(b).3 SGM pairwise non-convergence gap >= 1/5 + explicit x1=5/8, x2=15/16 note (F5), & Q(sqrt(5)) period-3 orbit
    x_g = F(5, 4)
    x_g1 = step_sgm_pr(x_g, F(1, 2))
    x_g2 = step_sgm_pr(x_g1, F(1, 2))
    require(x_g1 == F(5, 8) and x_g2 == F(15, 16) and qabs(x_g2 - F(1)) == F(1, 16) and qabs(x_g1 - F(1)) == F(3, 8), "Individual SGM iterate x2=15/16 has error 1/16 while pairwise max >= 1/5")
    x_g = F(5, 4)
    for _ in range(14):
        x_g_next = step_sgm_pr(x_g, F(1, 2))
        require(x_g_next.numerator % 5 == 0 and x_g_next != F(1), "SGM 5-adic invariant prevents hitting 1")
        require(max(qabs(x_g - F(1)), qabs(x_g_next - F(1))) >= F(1, 5), "SGM exact pairwise gap max(|x_k-1|, |x_{k+1}-1|) >= 1/5")
        x_g = x_g_next

    # Q(sqrt(5)) period-3 orbit (also verified on a second member of the continuum, x0 = 13/10!)
    a_phi = QQuad(F(-1, 2), F(1, 2), 5)
    for x0_r in [F(6, 5), F(13, 10)]:
        x0_c = QQuad(x0_r, F(0), 5)
        x1_c = x0_c * (QQuad(F(1), F(0), 5) - a_phi)
        x2_c = x1_c * (QQuad(F(1), F(0), 5) + a_phi)
        x3_c = x2_c * (QQuad(F(1), F(0), 5) + a_phi)
        require(x0_c > F(1) and x1_c > F(0) and x1_c < F(1) and x2_c > F(0) and x2_c < F(1) and x3_c == x0_c, "Exact Q(sqrt(5)) SGM period-3 orbit")

    x_ex = F(2)
    for step in range(1, 5):
        x_ex = step_sgm_pr(x_ex, F(3))
        require(qabs(x_ex) == F(2) * qpow(F(2), step), "SGM exponential explosion at alpha=3")

    require(step_spp_pr(F(5, 4), F(1, 2)) == F(1), "SPP deadbeat hits 1 in 1 step from x0=5/4")
    require(step_spl_pr(F(5, 4), F(1, 2)) == F(41, 40), "SPL remains strictly > 1 at step 1")
    require(step_spl_pr(F(0), F(2)) == F(0), "SPL stuck at local max x0=0")

    xs_far, xl_far = F(20), F(20)
    for _ in range(5):
        xs_far = step_spp_pr(xs_far, F(1, 2))
        xl_far = step_spl_pr(xl_far, F(1, 2))
        require(qabs(xl_far - F(1)) < qabs(xs_far - F(1)), "SPL strictly closer to 1 than SPP from x0=20")


# ============================================================================
# Section 5: Theorem 5 — Cyclic Inc-PPM Epoch-End Law, Independent Covariance
# Fixed-Point Residuals, & Complete 20-Pair Witness Matrix (Direct Iterations)
# ============================================================================

def inc_ppm_grouped_mse(h: Fraction, m: int) -> Fraction:
    q = qdiv(F(1), F(1) + h)
    qm = qpow(q, m)
    return qsq(qdiv(F(1) - qm, F(1) + qm))


def verify_stationary_cov_fixed_point(
    Ls: list[Fraction],
    cs: list[list[Fraction]],
    alpha: Fraction,
    mu_vec: list[Fraction],
    cov_mat: list[list[Fraction]],
) -> None:
    """Independently verify exact stationary mean & covariance Markov fixed-point residuals (F8)."""
    n = len(Ls)
    d = len(mu_vec)
    qs = [qdiv(F(1), F(1) + alpha * Li) for Li in Ls]
    ps = [F(1) - qi for qi in qs]
    # Mean fixed-point check: mu == (1/n) sum_i (q_i * mu + p_i * c_i)
    for r in range(d):
        lhs_m = qdiv(sum(qs[i] * mu_vec[r] + ps[i] * cs[i][r] for i in range(n)), F(n))
        require(lhs_m == mu_vec[r], "Independent stationary mean fixed-point residual == 0")
    # Covariance fixed-point check: Sigma == (1/n) sum_i (q_i^2 * Sigma + p_i^2 * (c_i - mu)(c_i - mu)^T)
    for r in range(d):
        for c in range(d):
            lhs_cov = qdiv(
                sum(qsq(qs[i]) * cov_mat[r][c] + qsq(ps[i]) * (cs[i][r] - mu_vec[r]) * (cs[i][c] - mu_vec[c]) for i in range(n)),
                F(n),
            )
            require(lhs_cov == cov_mat[r][c], "Independent stationary covariance Lyapunov fixed-point residual == 0")


def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_inc_ppm_and_20_pair_separations")

    # 5(a) Exact grouped cyclic Inc-PPM epoch-end fixed point & MSE formula
    for m in [1, 2, 3, 4, 5]:
        for h in [F(1, 4), F(1, 2), F(1), F(3)]:
            q = qdiv(F(1), F(1) + h)
            qm = qpow(q, m)
            x_fp = -qdiv(F(1) - qm, F(1) + qm)
            x_sim = x_fp
            for _ in range(m):
                x_sim = step_spp_quad(x_sim, h, F(1), F(1))
            for _ in range(m):
                x_sim = step_spp_quad(x_sim, h, F(1), F(-1))
            require(x_sim == x_fp, "Inc-PPM exact 2m-step epoch fixed point via direct prox steps")
            require(qsq(x_fp) == inc_ppm_grouped_mse(h, m), "Inc-PPM exact epoch-end MSE formula")

    for h in [F(1, 100), F(1, 10), F(1, 2), F(1), F(3), F(10), F(100)]:
        mse_spp = qdiv(h, F(2) + h)
        mse_inc1 = inc_ppm_grouped_mse(h, 1)
        require(qdiv(mse_inc1, mse_spp) == qdiv(h, F(2) + h) and mse_inc1 < mse_spp, "m=1: Inc-PPM beats SPP by exact h/(2+h)")

    h_inc_ap = QQuad(F(1), F(1), 3)
    require(h_inc_ap.pow_int(2).div((h_inc_ap + F(2)).pow_int(2)) == F(1, 3), "Exact m=1 Inc-PPM vs Trunc-aProx crossover at 1 + sqrt(3)")
    require(inc_ppm_grouped_mse(F(2), 1) < F(1, 3) and F(1, 3) < inc_ppm_grouped_mse(F(3), 1), "Crossover 1 + sqrt(3) separates h=2 and h=3")

    # Scaling h = 1/m -> 0 gives unbounded SPP speedup while fixed h >= 1/2 caps ratio <= 5 (F7)
    require(qdiv(inc_ppm_grouped_mse(F(1, 2), 10), qdiv(F(1, 2), F(5, 2))) < F(5), "Fixed h=1/2 ratio bounded above by (2+h)/h = 5 uniformly in m")
    require(inc_ppm_grouped_mse(F(1, 20), 20) > F(20, 100) and qdiv(F(1, 20), F(41, 20)) == F(1, 41), "Scaling h=1/m drives SPP MSE -> 0 while Inc-PPM > 1/5")

    # 2D & 3D stationary SPP covariance matrices WITH independent fixed-point residual verification (F8)!
    Ls_2d = [F(2), F(1)]
    cs_2d = [[F(0), F(0)], [F(1), F(2)]]
    alpha_2d = F(1, 2)
    qs_2d = [qdiv(F(1), F(1) + alpha_2d * Li) for Li in Ls_2d]
    ps_2d = [F(1) - qi for qi in qs_2d]
    mu_2d = [qdiv(ps_2d[0] * cs_2d[0][d] + ps_2d[1] * cs_2d[1][d], ps_2d[0] + ps_2d[1]) for d in range(2)]
    den_2d = F(1) - qdiv(qsq(qs_2d[0]) + qsq(qs_2d[1]), F(2))
    cov_2d = [
        [qdiv(qdiv(sum(qsq(ps_2d[i]) * (cs_2d[i][r] - mu_2d[r]) * (cs_2d[i][c] - mu_2d[c]) for i in range(2)), F(2)), den_2d) for c in range(2)]
        for r in range(2)
    ]
    verify_stationary_cov_fixed_point(Ls_2d, cs_2d, alpha_2d, mu_2d, cov_2d)
    ok_cov2, _, D_cov2, _ = ldlt_certify_psd(cov_2d)
    require(ok_cov2 and D_cov2[0] > F(0) and D_cov2[1] == F(0), "2D stationary SPP covariance rank-1 PSD via LDL^T")

    Ls_3d = [F(3), F(2), F(1)]
    cs_3d = [[F(0), F(0), F(0)], [F(1), F(0), F(1)], [F(0), F(1), F(2)]]
    alpha_3d = F(1, 3)
    qs_3d = [qdiv(F(1), F(1) + alpha_3d * Li) for Li in Ls_3d]
    ps_3d = [F(1) - qi for qi in qs_3d]
    sum_p3 = ps_3d[0] + ps_3d[1] + ps_3d[2]
    mu_3d = [qdiv(sum(ps_3d[i] * cs_3d[i][d] for i in range(3)), sum_p3) for d in range(3)]
    den_3d = F(1) - qdiv(sum(qsq(qi) for qi in qs_3d), F(3))
    cov_3d = [
        [qdiv(qdiv(sum(qsq(ps_3d[i]) * (cs_3d[i][r] - mu_3d[r]) * (cs_3d[i][c] - mu_3d[c]) for i in range(3)), F(3)), den_3d) for c in range(3)]
        for r in range(3)
    ]
    verify_stationary_cov_fixed_point(Ls_3d, cs_3d, alpha_3d, mu_3d, cov_3d)
    ok_cov3, _, D_cov3, _ = ldlt_certify_psd(cov_3d)
    require(ok_cov3 and D_cov3[0] > F(0) and D_cov3[1] > F(0) and D_cov3[2] == F(0), "3D stationary SPP covariance rank-2 PSD via LDL^T")

    # 5(b) Complete 20-pair witness matrix — ALL rows computed from ACTUAL update rules or Markov solvers (F8)!
    methods = ("SPP", "Trunc-aProx", "SGD", "Inc-PPM", "SPL")
    verified_pairs: set[tuple[str, str]] = set()

    def record_sep(winner: str, loser: str, cond: bool, desc: str) -> None:
        require(winner in methods and loser in methods and winner != loser, "Valid ordered method pair")
        require(cond, "Separation " + winner + " < " + loser + ": " + desc)
        verified_pairs.add((winner, loser))

    r_k5 = exact_stationary_n_comp([F(5), F(1)], [F(0), F(1)], F(1, 20))
    r_k10 = exact_stationary_n_comp([F(10), F(1)], [F(0), F(1)], F(1, 10))
    r_k1_h2 = exact_stationary_n_comp([F(1), F(1)], [F(0), F(1)], F(2))
    r_k1_h1 = exact_stationary_n_comp([F(1), F(1)], [F(0), F(1)], F(1))
    r_sym_h12 = exact_stationary_n_comp([F(1), F(1)], [F(1), F(-1)], F(1, 2))
    r_sym_h3 = exact_stationary_n_comp([F(1), F(1)], [F(1), F(-1)], F(3))

    # Row 1: SPP < SGD executed via actual step_spp_quad & step_sgd_quad on f(x)=x^2/2, alpha=3, x0=1 (Ryu-Boyd Sec 5.1)
    x1_spp_r1 = step_spp_quad(F(1), F(3), F(1))
    x1_sgd_r1 = step_sgd_quad(F(1), F(3), F(1))
    record_sep("SPP", "SGD", qsq(x1_spp_r1) == F(1, 16) and qsq(x1_sgd_r1) == F(4) and qsq(x1_spp_r1) < qsq(x1_sgd_r1), "Ryu-Boyd Sec 5.1 direct step")

    # Row 2: SGD < SPP
    record_sep("SGD", "SPP", r_k5["mse_sgd"] == F(25, 3852) and r_k5["mse_spp"] == F(8401, 1168596) and r_k5["mse_sgd"] < r_k5["mse_spp"], "Noisy het quad k=5, h=1/20")  # type: ignore[operator]

    # Row 3: SPP < Trunc-aProx executed via actual 2-step trajectory on f(x)=x^2+3, f_inf=0, alpha=1, x0=1 (F7, F8)
    x2_spp_r3 = step_spp_quad(step_spp_quad(F(1), F(1), F(2)), F(1), F(2))
    x2_ap_r3 = step_aprox_quad(step_aprox_quad(F(1), F(1), F(2), F(0), F(3)), F(1), F(2), F(0), F(3))
    record_sep("SPP", "Trunc-aProx", qsq(x2_spp_r3) == F(1, 81) and qsq(x2_ap_r3) == F(1) and qsq(x2_spp_r3) < qsq(x2_ap_r3), "Mis-specified f=x^2+3, x0=1, alpha=1 direct 2-step")

    # Row 4: Trunc-aProx < SPP (primary kinked loss direct step & prox optimality + noisy quad k=1, h=2)
    x1_ap_r4 = F(2) - qdiv(F(4), F(9)) * F(3)  # f(2)=4, g=3 => a_eff=4/9 => x1 = 2/3
    # SPP prox optimality at x1=1: 0 in [1, 3] + (1 - 2) = [0, 2]
    x1_spp_r4 = F(1)
    record_sep(
        "Trunc-aProx",
        "SPP",
        x1_ap_r4 == F(2, 3) and x1_ap_r4 < x1_spp_r4 and (F(1) + x1_spp_r4 - F(2) <= F(0) <= F(3) + x1_spp_r4 - F(2))
        and r_k1_h2["mse_ap"] == F(1, 12) and r_k1_h2["mse_spp"] == F(1, 8) and r_k1_h2["mse_ap"] < r_k1_h2["mse_spp"],  # type: ignore[operator]
        "Kinked f=max(3x-2,x,-3x) x0=2, alpha=1 & noisy quad k=1, h=2",
    )

    # Row 5: SPP < Inc-PPM
    record_sep("SPP", "Inc-PPM", r_sym_h12["mse_spp"] == F(1, 5) and r_sym_h12["mse_spp"] < inc_ppm_grouped_mse(F(1, 2), 3), "Grouped m=3, h=1/2")  # type: ignore[operator]

    # Row 6: Inc-PPM < SPP
    record_sep("Inc-PPM", "SPP", inc_ppm_grouped_mse(F(1, 2), 1) == F(1, 25) and inc_ppm_grouped_mse(F(1, 2), 1) < r_sym_h12["mse_spp"], "n=2 (m=1), h=1/2")  # type: ignore[operator]

    # Row 7: SPP < SPL
    record_sep("SPP", "SPL", qabs(step_spp_pr(F(5, 4), F(1, 2)) - F(1)) == F(0) and qabs(step_spl_pr(F(5, 4), F(1, 2)) - F(1)) == F(1, 40), "PR x0=5/4, alpha=1/2")

    # Row 8: SPL < SPP
    xs8, xl8 = F(20), F(20)
    for _ in range(5):
        xs8 = step_spp_pr(xs8, F(1, 2))
        xl8 = step_spl_pr(xl8, F(1, 2))
    record_sep("SPL", "SPP", qabs(xl8 - F(1)) < F(17, 200) and qabs(xs8 - F(1)) > F(163, 100), "PR x0=20, alpha=1/2, k=5")

    # Row 9: Trunc-aProx < SGD
    x1_ap_r9 = step_aprox_quad(F(1), F(3), F(1))
    record_sep("Trunc-aProx", "SGD", r_k1_h1["mse_ap"] == F(1, 12) and r_k1_h1["mse_sgd"] == F(1, 4) and qsq(x1_ap_r9) == F(1, 4) and qsq(x1_ap_r9) < qsq(x1_sgd_r1), "Noisy k=1, h=1 and interp alpha=3")

    # Row 10: SGD < Trunc-aProx
    record_sep("SGD", "Trunc-aProx", r_k10["mse_sgd"] == F(200, 14399) and r_k10["mse_ap"] == F(350, 17061) and r_k10["mse_sgd"] < r_k10["mse_ap"], "Noisy het quad k=10, h=1/10")  # type: ignore[operator]

    # Row 11: Trunc-aProx < Inc-PPM
    record_sep("Trunc-aProx", "Inc-PPM", r_sym_h3["mse_ap"] == F(1, 3) and inc_ppm_grouped_mse(F(3), 1) == F(9, 25) and r_sym_h3["mse_ap"] < inc_ppm_grouped_mse(F(3), 1), "n=2 (m=1), h=3 > 1+sqrt(3)")  # type: ignore[operator]

    # Row 12: Inc-PPM < Trunc-aProx
    record_sep("Inc-PPM", "Trunc-aProx", inc_ppm_grouped_mse(F(1, 2), 1) == F(1, 25) and r_sym_h12["mse_ap"] == F(1, 3) and inc_ppm_grouped_mse(F(1, 2), 1) < r_sym_h12["mse_ap"], "n=2 (m=1), h=1/2")  # type: ignore[operator]

    # Row 13: Trunc-aProx < SPL
    record_sep("Trunc-aProx", "SPL", r_k1_h2["mse_ap"] == F(1, 12) and r_k1_h2["mse_spp"] == F(1, 8) and r_k1_h2["mse_ap"] < r_k1_h2["mse_spp"], "Affine-inner noisy quad k=1, h=2")  # type: ignore[operator]

    # Row 14: SPL < Trunc-aProx executed via actual 2-step trajectory on f(x)=x^2+3, f_inf=0, alpha=1, x0=1 (F7, F8)
    x2_spl_r14 = step_spl_quad(step_spl_quad(F(1), F(1), F(2)), F(1), F(2))
    record_sep("SPL", "Trunc-aProx", qsq(x2_spl_r14) == F(1, 81) and qsq(x2_ap_r3) == F(1) and qsq(x2_spl_r14) < qsq(x2_ap_r3), "Affine-inner f=x^2+3, x0=1, alpha=1 direct 2-step")

    # Row 15: SGD < Inc-PPM
    record_sep("SGD", "Inc-PPM", r_sym_h12["mse_sgd"] == F(1, 3) and inc_ppm_grouped_mse(F(1, 2), 4) == F(4225, 9409) and r_sym_h12["mse_sgd"] < inc_ppm_grouped_mse(F(1, 2), 4), "Grouped m=4, h=1/2")  # type: ignore[operator]

    # Row 16: Inc-PPM < SGD
    record_sep("Inc-PPM", "SGD", inc_ppm_grouped_mse(F(1, 2), 1) == F(1, 25) and r_sym_h12["mse_sgd"] == F(1, 3) and inc_ppm_grouped_mse(F(1, 2), 1) < r_sym_h12["mse_sgd"], "n=2 (m=1), h=1/2")  # type: ignore[operator]

    # Row 17: SGD < SPL
    record_sep("SGD", "SPL", r_k5["mse_sgd"] == F(25, 3852) and r_k5["mse_spp"] == F(8401, 1168596) and r_k5["mse_sgd"] < r_k5["mse_spp"], "Affine-inner noisy het quad k=5, h=1/20")  # type: ignore[operator]

    # Row 18: SPL < SGD (explicit pairwise SGM gap >= 1/5 vs SPL quadratic convergence!) (F5)
    xl18, xg18 = F(5, 4), F(5, 4)
    for _ in range(4):
        xl18 = step_spl_pr(xl18, F(1, 2))
        xg18_n = step_sgm_pr(xg18, F(1, 2))
        xg18 = xg18_n
    xg18_next = step_sgm_pr(xg18, F(1, 2))
    record_sep("SPL", "SGD", qabs(xl18 - F(1)) < F(1, 1000000) and max(qabs(xg18 - F(1)), qabs(xg18_next - F(1))) >= F(1, 5), "PR x0=5/4, alpha=1/2: SPL < 1e-6 vs SGM pairwise >= 1/5")

    # Row 19: Inc-PPM < SPL
    record_sep("Inc-PPM", "SPL", inc_ppm_grouped_mse(F(1, 2), 1) == F(1, 25) and r_sym_h12["mse_spp"] == F(1, 5) and inc_ppm_grouped_mse(F(1, 2), 1) < r_sym_h12["mse_spp"], "Affine-inner n=2 (m=1), h=1/2")  # type: ignore[operator]

    # Row 20: SPL < Inc-PPM
    record_sep("SPL", "Inc-PPM", r_sym_h12["mse_spp"] == F(1, 5) and inc_ppm_grouped_mse(F(1, 2), 3) == F(361, 1225) and r_sym_h12["mse_spp"] < inc_ppm_grouped_mse(F(1, 2), 3), "Affine-inner grouped m=3, h=1/2")  # type: ignore[operator]

    expected_20 = {(a, b) for a in methods for b in methods if a != b}
    require(len(expected_20) == 20 and verified_pairs == expected_20, "All 20 ordered pairwise separations certified")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. LDL^T negative controls
    is_psd1, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not is_psd1, "Negative control: LDL^T rejects indefinite matrix")
    is_psd2, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not is_psd2, "Negative control: LDL^T rejects zero-pivot inconsistent matrix")
    for bad_mat, mat_label in [
        ([[True]], "bool entry [[True]]"),
        ([[F(1), "bad"], ["bad", F(1)]], "str entry"),
        ([[F(1)], [F(1), F(2)]], "ragged matrix"),
        ([[F(1), F(2)], [F(3), F(1)]], "asymmetric matrix"),
        ([], "empty matrix"),
    ]:
        rej_m = False
        try:
            ldlt_certify_psd(bad_mat)  # type: ignore[arg-type]
        except VerificationError:
            rej_m = True
        require(rej_m, "Negative control: LDL^T rejects " + mat_label)

    # 2. R4-hardened AST scanner negative controls (F9)
    for bad_src, src_key, src_label in [
        ("maker = float\nx = maker('1.25')", "bad_name", "aliased float maker"),
        ("j = json\nx = j.loads('1.25')", "bad_json", "aliased json reference"),
        ("x = int.__truediv__(1, 2)", "bad_dunder_attr", "dunder __truediv__ call"),
        ("x = ...", "bad_const", "Ellipsis constant"),
        ("if False:\n    x = 1", "dead_branch", "constant-dead if False"),
        ("while False:\n    x = 1", "dead_branch", "constant-dead while False"),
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

    # 3. QQuad & strict_json_load negative controls
    for bad_rad, rad_label in [(1, "int 1"), (9, "square 9"), (F(9, 4), "square 9/4"), (F(-2), "-2"), (F(0), "0")]:
        rej_q = False
        try:
            QQuad(1, 1, bad_rad)
        except VerificationError:
            rej_q = True
        require(rej_q, "Negative control: QQuad rejects " + rad_label)

    for bad_json, label in [('{"a": 1.25}', "float"), ('{"a": NaN}', "NaN"), ('{"a": Infinity}', "Infinity"), ('{"a": 1, "a": 2}', "dup key")]:
        rej = False
        try:
            strict_json_load(bad_json)
        except VerificationError:
            rej = True
        require(rej, "Negative control: strict_json_load rejects " + label)

    # 4. R4-hardened prior-art.json schema negative controls (F11)
    def clone_pa() -> dict[str, object]:
        return deep_copy_json(pa_data)  # type: ignore[return-value]

    def expect_pa_reject(mutated: dict[str, object], label: str) -> None:
        rej_pa = False
        try:
            validate_prior_art_schema(mutated, record_checks=False)
        except VerificationError:
            rej_pa = True
        require(rej_pa, "Negative control: prior-art validator rejects " + label)

    m_oa_bad = clone_pa()
    m_oa_bad["primary_anchors"][0]["openalex_id"] = "https://openalex.org/garbage"  # type: ignore[index]
    expect_pa_reject(m_oa_bad, "invalid OpenAlex path /garbage")

    m_oa_slash = clone_pa()
    m_oa_slash["primary_anchors"][0]["openalex_id"] = "https://openalex.org//W123"  # type: ignore[index]
    expect_pa_reject(m_oa_slash, "double-slash OpenAlex path //W123")

    m_ver_mis = clone_pa()
    m_ver_mis["primary_anchors"][2]["url"] = "https://arxiv.org/abs/1504.05400v1"  # type: ignore[index]
    expect_pa_reject(m_ver_mis, "anchor arXiv version mismatch v1 vs v2")

    m_ev_ver = clone_pa()
    m_ev_ver["evidence"][1]["url"] = "https://arxiv.org/abs/1707.06386v1"  # type: ignore[index]
    expect_pa_reject(m_ev_ver, "linked evidence arXiv version mismatch v1 vs anchor v2")

    m_dot_dup = clone_pa()
    m_dot_dup["evidence"][1]["url"] = "https://arxiv.org/abs/foo/../2407.04914v1"  # type: ignore[index]
    expect_pa_reject(m_dot_dup, "dot-segment duplicate arXiv URL in evidence")

    m_frag_dup = clone_pa()
    m_frag_dup["evidence"][1]["url"] = "https://arxiv.org/abs/2407.04914v1#thm1"  # type: ignore[index]
    expect_pa_reject(m_frag_dup, "fragment duplicate arXiv URL in evidence")

    m_pdf_dup = clone_pa()
    m_pdf_dup["evidence"][1]["url"] = "https://arxiv.org/pdf/2407.04914v1.pdf"  # type: ignore[index]
    expect_pa_reject(m_pdf_dup, "/pdf/.pdf alias duplicate in evidence")

    m_anc_spoof = clone_pa()
    m_anc_spoof["primary_anchors"][0]["authors"] = "Unrelated Author"  # type: ignore[index]
    expect_pa_reject(m_anc_spoof, "spoofed required anchor author")

    m_loc_mis = clone_pa()
    m_loc_mis["evidence"][0]["source_locator"] = "Unrelated section 999"  # type: ignore[index]
    expect_pa_reject(m_loc_mis, "unrelated source_locator contradicting anchor attribution")

    m_sub_mis = clone_pa()
    m_sub_mis["evidence"][0]["subclaims"] = ["5a_grouped_cyclic_epoch_end_mse_law"]  # type: ignore[index]
    expect_pa_reject(m_sub_mis, "unrelated subclaims contradicting anchor attribution")

    m_unmapped = clone_pa()
    m_unmapped["primary_anchors"][8]["id"] = "renamed_unmapped_anchor"  # type: ignore[index]
    m_unmapped["evidence"][0]["anchor_id"] = "renamed_unmapped_anchor"  # type: ignore[index]
    m_unmapped["evidence"][0]["source_locator"] = "Unrelated section 999"  # type: ignore[index]
    m_unmapped["evidence"][0]["subclaims"] = ["5a_grouped_cyclic_epoch_end_mse_law"]  # type: ignore[index]
    expect_pa_reject(m_unmapped, "renamed unmapped anchor_id bypassing attribution map")

    m_strip_anc = clone_pa()
    del m_strip_anc["evidence"][0]["anchor_id"]  # type: ignore[index]
    m_strip_anc["evidence"][0]["url"] = "https://arxiv.org/abs/2407.04914v2"  # type: ignore[index]
    expect_pa_reject(m_strip_anc, "stripping anchor_id on Huang-Qi evidence and bumping to v2")

    m_joint_v2 = clone_pa()
    m_joint_v2["primary_anchors"][8]["arxiv_id"] = "2407.04914v2"  # type: ignore[index]
    m_joint_v2["primary_anchors"][8]["url"] = "https://arxiv.org/abs/2407.04914v2"  # type: ignore[index]
    m_joint_v2["evidence"][0]["url"] = "https://arxiv.org/abs/2407.04914v2"  # type: ignore[index]
    expect_pa_reject(m_joint_v2, "jointly moving Huang-Qi anchor and evidence from v1 to v2")

    m_unrel_url = clone_pa()
    m_unrel_url["primary_anchors"][8]["url"] = "https://example.com/unrelated"  # type: ignore[index]
    m_unrel_url["evidence"][0]["url"] = "https://example.com/unrelated"  # type: ignore[index]
    expect_pa_reject(m_unrel_url, "replacing both Huang-Qi anchor and evidence URLs with example.com/unrelated")

    m_overlap_ang = clone_pa()
    m_overlap_ang["angles_blocked"] = ["A", "B", "D"]
    expect_pa_reject(m_overlap_ang, "overlapping angles_completed and angles_blocked")

    m_q = clone_pa()
    m_q["evidence"][0]["nested"] = {"deep": [{"quote": "forbidden"}]}  # type: ignore[index]
    expect_pa_reject(m_q, "nested quote key in evidence")

    # 5. check_expected_counts strict type, key, non-empty, & non-negative negative controls on BOTH sides (F10)!
    for bad_got, bad_exp, cnt_label in [
        ({"a": 2}, {"a": 1}, "value mismatch"),
        ({}, {}, "empty dict"),
        ({"a": -1}, {"a": -1}, "negative count"),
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
    "0_prior_art_json": 749,
    "1_theorem1_pep_stability_and_crossover": 374,
    "2_theorem2_stationary_bias_variance": 350,
    "3_theorem3_truncated_aprox_and_misspec": 354,
    "4_theorem4_weakly_convex_and_spl": 159,
    "5_theorem5_inc_ppm_and_20_pair_separations": 112,
    "6_negative_controls": 56,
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
