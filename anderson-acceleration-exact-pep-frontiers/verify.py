#!/usr/bin/env python3
"""Exact zero-float rational, quadratic-field (QQuad), symbolic polynomial, and
pivoted LDL^T verifier for Anderson Acceleration (AA(m)/AA(1)/AA(2)), Type-I vs.
Type-II AA, and Step-Norm Tikhonov Regularized Nonlinear Acceleration (SN-RNA)
exact PEP frontiers, damping phase transitions, non-monotonicity rebound
ceilings, singularity bifurcations, C^{1,1} golden-ratio obstructions, and
finite-step separations (Theorems 1-5).

Note: Verifies exact rational and quadratic-field instances, symbolic polynomial
identities, LDL^T PSD certificates, AST hygiene, and prior-art.json schema; does
not parse prose inside proof.md.

Pure Python 3 standard library only (`ast`, `fractions.Fraction`, `json`, `os`,
`sys`, `urllib.parse.urlsplit`); -B -I -O -W error safe; strictly zero float or
complex literals/calls/attributes, zero assert statements, zero true-division (/)
operators, and zero power (**) operators.
"""

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational, Polynomial, QQuad, Vector/Matrix, & LDL^T Algebra
# ============================================================================

class CheckCounter:
    def __init__(self):
        self.sections = {}
        self.current = "init"

    def section(self, name):
        self.current = name
        if name not in self.sections:
            self.sections[name] = 0

    def bump(self, count=1):
        self.sections[self.current] = self.sections.get(self.current, 0) + count

    def total(self):
        s = 0
        for v in self.sections.values():
            s += v
        return s


COUNTS = CheckCounter()


def require(cond, msg):
    if type(cond) is not bool:
        raise TypeError("require() expects strict bool: " + msg)
    if not cond:
        raise ValueError("VERIFICATION FAILED: " + msg)
    COUNTS.bump(1)


def F(num, den=1):
    if type(num) is not int or type(den) is not int:
        raise TypeError("F() requires strict int numerator and denominator")
    if den == 0:
        raise ValueError("F() denominator cannot be zero")
    return Fraction(num, den)


def to_f(x):
    if type(x) is Fraction:
        return x
    if type(x) is int:
        return Fraction(x, 1)
    raise TypeError("Expected int or Fraction, got " + type(x).__name__)


def div_f(a, b):
    fa = to_f(a)
    fb = to_f(b)
    if fb.numerator == 0:
        raise ValueError("Division by zero in div_f")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def sq_f(a):
    fa = to_f(a)
    return fa * fa


def abs_f(a):
    fa = to_f(a)
    return -fa if fa < F(0) else fa


def pow_int_f(a, n):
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


def poly_trim(p):
    out = [to_f(c) for c in p]
    while len(out) > 1 and out[-1] == F(0):
        out.pop()
    return out if len(out) > 0 else [F(0)]


def poly_add(p, q):
    n = len(p) if len(p) >= len(q) else len(q)
    out = []
    for i in range(n):
        a = to_f(p[i]) if i < len(p) else F(0)
        b = to_f(q[i]) if i < len(q) else F(0)
        out.append(a + b)
    return poly_trim(out)


def poly_sub(p, q):
    n = len(p) if len(p) >= len(q) else len(q)
    out = []
    for i in range(n):
        a = to_f(p[i]) if i < len(p) else F(0)
        b = to_f(q[i]) if i < len(q) else F(0)
        out.append(a - b)
    return poly_trim(out)


def poly_mul(p, q):
    out = [F(0) for _ in range(len(p) + len(q) - 1)]
    for i, ci in enumerate(p):
        fi = to_f(ci)
        for j, cj in enumerate(q):
            out[i + j] = out[i + j] + fi * to_f(cj)
    return poly_trim(out)


def poly_scale(c, p):
    fc = to_f(c)
    return poly_trim([fc * to_f(x) for x in p])


def poly_eval(p, x):
    fx = to_f(x)
    acc = F(0)
    for c in reversed(p):
        acc = acc * fx + to_f(c)
    return acc


def isqrt_int(n):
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


def is_perfect_square_int(n):
    if type(n) is not int or n < 0:
        return False
    r = isqrt_int(n)
    return r * r == n


def squarefree_decompose_int(n):
    """Decompose positive integer n = s^2 * D where D >= 1 is square-free."""
    if type(n) is not int or n <= 0:
        raise ValueError("squarefree_decompose_int requires positive int")
    s = 1
    rem = n
    d = 2
    while d * d <= rem:
        while rem % (d * d) == 0:
            rem = rem // (d * d)
            s = s * d
        d = d + 1 if d == 2 else d + 2
    return (s, rem)


class QQuad:
    """Exact element a + b*sqrt(D) of the real quadratic field Q(sqrt(D))."""

    __slots__ = ("a", "b", "D")

    def __init__(self, a, b, D):
        if type(D) is not int or D <= 1:
            raise ValueError("QQuad requires int discriminant D > 1")
        if is_perfect_square_int(D):
            raise ValueError("QQuad rejects perfect-square discriminant D=" + str(D))
        self.a = to_f(a)
        self.b = to_f(b)
        self.D = D

    def _compat(self, other):
        if isinstance(other, QQuad):
            if other.D != self.D:
                raise ValueError("QQuad discriminant mismatch")
            return other
        return QQuad(to_f(other), F(0), self.D)

    def __add__(self, other):
        o = self._compat(other)
        return QQuad(self.a + o.a, self.b + o.b, self.D)

    def __sub__(self, other):
        o = self._compat(other)
        return QQuad(self.a - o.a, self.b - o.b, self.D)

    def __neg__(self):
        return QQuad(-self.a, -self.b, self.D)

    def __mul__(self, other):
        o = self._compat(other)
        return QQuad(
            self.a * o.a + self.b * o.b * F(self.D),
            self.a * o.b + self.b * o.a,
            self.D,
        )

    def div(self, other):
        o = self._compat(other)
        norm = o.a * o.a - o.b * o.b * F(self.D)
        if norm == F(0):
            raise ValueError("Division by zero in QQuad.div")
        conj = QQuad(o.a, -o.b, self.D)
        num = self * conj
        return QQuad(div_f(num.a, norm), div_f(num.b, norm), self.D)

    def sign(self):
        if self.a == F(0) and self.b == F(0):
            return 0
        if self.a >= F(0) and self.b >= F(0):
            return 1
        if self.a <= F(0) and self.b <= F(0):
            return -1
        lhs = self.a * self.a
        rhs = self.b * self.b * F(self.D)
        if lhs == rhs:
            raise ValueError("Impossible equality in non-square QQuad")
        if self.a > F(0):
            return 1 if lhs > rhs else -1
        return 1 if rhs > lhs else -1

    def __eq__(self, other):
        if isinstance(other, QQuad):
            return self.D == other.D and self.a == other.a and self.b == other.b
        if type(other) is Fraction or type(other) is int:
            return self.b == F(0) and self.a == to_f(other)
        return False

    def __lt__(self, other):
        return (self - self._compat(other)).sign() < 0

    def __le__(self, other):
        return (self - self._compat(other)).sign() <= 0

    def __gt__(self, other):
        return (self - self._compat(other)).sign() > 0

    def __ge__(self, other):
        return (self - self._compat(other)).sign() >= 0


def ldlt_certify_psd(M):
    """Exact rational pivoted LDL^T PSD certificate over Q.

    Checks all row lengths in a dedicated pass BEFORE symmetry so ragged matrices
    like [[F(1), F(0)], []] always raise ValueError cleanly.
    """
    if not isinstance(M, list) or len(M) == 0:
        raise ValueError("Matrix must be a non-empty list of rows")
    n = len(M)
    for i in range(n):
        if not isinstance(M[i], list) or len(M[i]) != n:
            raise ValueError("Matrix must be square (ragged row at index " + str(i) + ")")
    A = [[to_f(M[i][j]) for j in range(n)] for i in range(n)]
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
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]

        d_k = A[k][k]
        if d_k < F(0):
            return (False, [], [], [])
        D[k] = d_k
        if d_k == F(0):
            for i in range(k + 1, n):
                if A[i][k] != F(0):
                    return (False, [], [], [])
                L[i][k] = F(0)
        else:
            for i in range(k + 1, n):
                L[i][k] = div_f(A[i][k], d_k)
            for i in range(k + 1, n):
                lik = L[i][k]
                for j in range(i, n):
                    val = A[i][j] - lik * L[j][k] * d_k
                    A[i][j] = val
                    A[j][i] = val

    # Exact reconstruction check: L * diag(D) * L^T == M[perm[i]][perm[j]]
    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != to_f(M[perm[i]][perm[j]]):
                return (False, [], [], [])
    return (True, L, D, perm)


def dot_f(u, v):
    if len(u) != len(v):
        raise ValueError("Vector dimension mismatch in dot_f")
    s = F(0)
    for ui, vi in zip(u, v):
        s = s + to_f(ui) * to_f(vi)
    return s


def vec_add_f(u, v):
    if len(u) != len(v):
        raise ValueError("Vector dimension mismatch in vec_add_f")
    return [to_f(ui) + to_f(vi) for ui, vi in zip(u, v)]


def vec_sub_f(u, v):
    if len(u) != len(v):
        raise ValueError("Vector dimension mismatch in vec_sub_f")
    return [to_f(ui) - to_f(vi) for ui, vi in zip(u, v)]


def vec_scale_f(c, u):
    fc = to_f(c)
    return [fc * to_f(ui) for ui in u]


def mat_vec_f(A, v):
    out = []
    for row in A:
        out.append(dot_f(row, v))
    return out


def solve_ls_f(cols, b):
    """Exact rational full-rank least-squares solver via normal equations.

    Explicitly rejects rank-deficient column tuples with ValueError rather than
    silently returning a wrong vector.
    """
    p = len(cols)
    if p == 0:
        raise ValueError("solve_ls_f requires at least one column")
    G = [[dot_f(cols[i], cols[j]) for j in range(p)] for i in range(p)]
    rhs = [dot_f(cols[i], b) for i in range(p)]
    aug = [G[i][:] + [rhs[i]] for i in range(p)]
    for c in range(p):
        piv = None
        for r in range(c, p):
            if aug[r][c] != F(0):
                piv = r
                break
        if piv is None:
            raise ValueError("Rank-deficient least-squares system in solve_ls_f")
        aug[c], aug[piv] = aug[piv], aug[c]
        pv = aug[c][c]
        for j in range(c, p + 1):
            aug[c][j] = div_f(aug[c][j], pv)
        for r in range(p):
            if r != c and aug[r][c] != F(0):
                fac = aug[r][c]
                for j in range(c, p + 1):
                    aug[r][j] = aug[r][j] - fac * aug[c][j]
    return [aug[i][p] for i in range(p)]


def check_thg_rational(pts, mu, L):
    """Verify Taylor-Hendrickx-Glineur F_{mu,L} interpolation on all ordered pairs."""
    n = len(pts)
    require(L > mu and mu >= F(0), "THG requires 0 <= mu < L")
    two_gap = F(2) * (L - mu)
    checked = 0
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = vec_sub_f(xj, xi)
            dg = vec_sub_f(gj, gi)
            rhs_num = dot_f(dg, dg) + mu * L * dot_f(dx, dx) - F(2) * mu * dot_f(dg, dx)
            slack = (fj - fi - dot_f(gi, dx)) - div_f(rhs_num, two_gap)
            require(slack >= F(0), "THG interpolation failed at pair (" + str(i) + ", " + str(j) + ")")
            checked += 1
    return checked


# ============================================================================
# Section 0: Self-Auditing Hardened AST Hygiene & prior-art.json Validation
# ============================================================================

PROTECTED_JSON_NAMES = frozenset({
    "json",
    "strict_json_load",
    "reject_float",
    "reject_const",
    "reject_dups",
})


def _collect_target_names(node, out):
    if isinstance(node, ast.Name):
        out.append(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_target_names(node.value, out)


def _is_canonical_strict_json_call(call_node):
    """Return True iff call_node is exactly json.loads(<arg>, parse_float=reject_float,
    parse_constant=reject_const, object_pairs_hook=reject_dups)."""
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
    kw_map = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            return False
        if kw.arg in kw_map:
            return False
        kw_map[kw.arg] = kw.value
    expected_kw = {
        "parse_float": "reject_float",
        "parse_constant": "reject_const",
        "object_pairs_hook": "reject_dups",
    }
    if set(kw_map.keys()) != set(expected_kw.keys()):
        return False
    for k, expected_name in expected_kw.items():
        val = kw_map[k]
        if not (isinstance(val, ast.Name) and val.id == expected_name):
            return False
    return True


def scan_source_ast(src_text, filename="<probe>"):
    """Fail-closed AST hygiene scanner returning (ok, reason).

    Enforces:
    - Whitelisted stdlib imports with zero aliases and zero relative imports
    - Zero assert, /, **, float/complex constants
    - Zero dynamic execution/import/attribute-lookup builtins
    - Zero shadowing or rebinding of json / strict_json_load / hook bindings
    - Only the canonical strict_json_load call may touch the json module
    """
    try:
        tree = ast.parse(src_text, filename=filename)
    except SyntaxError as exc:
        return (False, "SyntaxError: " + str(exc))

    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {
        "fractions": {"Fraction"},
        "urllib.parse": {"urlsplit"},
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
    forbidden_attrs = {
        "float",
        "complex",
        "eval",
        "exec",
        "__dict__",
        "__builtins__",
        "__import__",
        "load",
    }

    # Build parent map to check exact context of json usage & canonical defs
    parent_map = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    def enclosing_func_names(node):
        names = []
        cur = parent_map.get(node)
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.append(cur.name)
            cur = parent_map.get(cur)
        return names

    strict_load_defs = 0
    hook_def_counts = {"reject_float": 0, "reject_const": 0, "reject_dups": 0}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_imports or alias.asname is not None:
                    return (False, "Disallowed import: " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                return (False, "Relative import forbidden")
            mod = node.module or ""
            if mod not in allowed_from:
                return (False, "Disallowed from-import module: " + mod)
            for alias in node.names:
                if alias.name not in allowed_from[mod] or alias.asname is not None:
                    return (False, "Disallowed from-import name: " + mod + "." + alias.name)
        elif isinstance(node, ast.Assert):
            return (False, "Forbidden assert statement")
        elif isinstance(node, ast.Div):
            return (False, "Forbidden true-division (/) operator")
        elif isinstance(node, ast.Pow):
            return (False, "Forbidden power (**) operator")
        elif isinstance(node, ast.Constant):
            tname = type(node.value).__name__
            if tname == "float" or tname == "complex":
                return (False, "Forbidden float/complex constant")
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
                    return (False, "Unauthorized use of json module outside canonical strict_json_load")
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_attrs:
                return (False, "Forbidden attribute access: " + node.attr)
            if node.attr == "loads":
                p = parent_map.get(node)
                enc = enclosing_func_names(node)
                if not (
                    p is not None
                    and _is_canonical_strict_json_call(p)
                    and enc == ["strict_json_load"]
                ):
                    return (False, "Unauthorized .loads attribute access outside canonical strict_json_load")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            enc = enclosing_func_names(node)
            if node.name == "strict_json_load":
                if len(enc) != 0:
                    return (False, "Nested redefinition of strict_json_load forbidden")
                strict_load_defs += 1
            elif node.name in ("reject_float", "reject_const", "reject_dups"):
                if enc != ["strict_json_load"]:
                    return (False, "Hook def " + node.name + " allowed only directly inside strict_json_load")
                hook_def_counts[node.name] = hook_def_counts[node.name] + 1
                if hook_def_counts[node.name] > 1:
                    return (False, "Duplicate hook definition inside strict_json_load: " + node.name)
            elif node.name in PROTECTED_JSON_NAMES:
                return (False, "Shadowing protected function name: " + node.name)
            all_args = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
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
            all_args = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for a in all_args:
                if a.arg in PROTECTED_JSON_NAMES or a.arg in forbidden_names:
                    return (False, "Shadowed lambda parameter: " + a.arg)
        elif isinstance(node, ast.Assign):
            bound = []
            for t in node.targets:
                _collect_target_names(t, bound)
            for nm in bound:
                if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                    return (False, "Rebinding protected name: " + nm)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            bound = []
            _collect_target_names(node.target, bound)
            for nm in bound:
                if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                    return (False, "Rebinding protected name: " + nm)
        elif isinstance(node, ast.NamedExpr):
            if node.target.id in PROTECTED_JSON_NAMES or node.target.id in forbidden_names:
                return (False, "Walrus rebinding protected name: " + node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            bound = []
            _collect_target_names(node.target, bound)
            for nm in bound:
                if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                    return (False, "Loop target shadows protected name: " + nm)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    bound = []
                    _collect_target_names(item.optional_vars, bound)
                    for nm in bound:
                        if nm in PROTECTED_JSON_NAMES or nm in forbidden_names:
                            return (False, "With target shadows protected name: " + nm)
        elif isinstance(node, ast.ExceptHandler):
            if node.name in PROTECTED_JSON_NAMES or node.name in forbidden_names:
                return (False, "Except handler shadows protected name: " + str(node.name))

    if strict_load_defs > 1:
        return (False, "Multiple strict_json_load definitions forbidden")
    if strict_load_defs == 1:
        for hname, hcnt in hook_def_counts.items():
            if hcnt != 1:
                return (False, "strict_json_load must define exactly one " + hname + " hook")
    return (True, "ok")


def verify_ast_hygiene():
    COUNTS.section("0_ast_hygiene")
    here = os.path.abspath(__file__)
    with open(here, "r", encoding="utf-8") as fh:
        src = fh.read()
    ok, reason = scan_source_ast(src, filename=here)
    require(ok, "AST hygiene self-audit passed cleanly: " + reason)


def strict_json_load(raw_text):
    def reject_float(s):
        raise ValueError("Float literal forbidden in JSON: " + s)

    def reject_const(s):
        raise ValueError("Non-finite constant forbidden in JSON: " + s)

    def reject_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("Duplicate JSON key: " + k)
            out[k] = v
        return out

    return json.loads(
        raw_text,
        parse_float=reject_float,
        parse_constant=reject_const,
        object_pairs_hook=reject_dups,
    )


def deep_copy_json(obj):
    """Iterative deep copy for JSON-like dicts/lists without calling json.loads."""
    if isinstance(obj, dict):
        return {k: deep_copy_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_copy_json(v) for v in obj]
    return obj


EXPECTED_THEOREM_KEYS = {
    "Theorem_1_exact_damped_aa1_pep_frontiers_and_saddle_point_damping",
    "Theorem_2_exact_nonmonotonicity_rebound_ceilings_and_rna_regularization_threshold",
    "Theorem_3_exact_type1_vs_type2_singularity_bifurcation_and_bidirectional_separation",
    "Theorem_4_exact_c11_strongly_convex_obstructions_and_golden_ratio_safeguarding",
    "Theorem_5_exact_bidirectional_four_way_aa_gd_hb_nag_gmres_separations",
}


FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')
ASCII_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def is_valid_rfc1123_hostname(host):
    if len(host) < 3 or len(host) > 253 or "." not in host:
        return False
    if host.startswith(".") or host.endswith("."):
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    for lbl in labels:
        if len(lbl) == 0 or len(lbl) > 63:
            return False
        if lbl[0] == "-" or lbl[-1] == "-":
            return False
        for ch in lbl:
            ok = ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or (ch == "-")
            if not ok:
                return False
    tld = labels[-1]
    has_alpha = False
    for ch in tld:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            has_alpha = True
    return has_alpha


def is_valid_https_url(url_val):
    """Hardened ASCII HTTPS URL validator (RFC-1123 host, bounded port, single fragment, %XX hex)."""
    if type(url_val) is not str or len(url_val) < 11 or not url_val.isascii():
        return False
    if url_val.count("#") > 1:
        return False
    for idx, ch in enumerate(url_val):
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in FORBIDDEN_URL_CHARS:
            return False
        if ch == "%":
            if idx + 2 >= len(url_val):
                return False
            if url_val[idx + 1] not in ASCII_HEX_CHARS or url_val[idx + 2] not in ASCII_HEX_CHARS:
                return False
    try:
        parsed = urlsplit(url_val)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    netloc = parsed.netloc
    if not netloc:
        return False
    if ":" in netloc:
        if netloc.count(":") != 1:
            return False
        raw_host, port_str = netloc.split(":", 1)
        if not (1 <= len(port_str) <= 5) or not port_str.isascii() or not port_str.isdigit():
            return False
        port = int(port_str)
        if not (1 <= port <= 65535):
            return False
    else:
        raw_host = netloc
    host = parsed.hostname
    if type(host) is not str or host != raw_host.lower():
        return False
    return is_valid_rfc1123_hostname(raw_host)


def canonicalize_url(url_val):
    """Canonical HTTPS URL for deduplication: lowercase host, strip :443, strip #fragment."""
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    port = p.port
    netloc = host if (port is None or port == 443) else (host + ":" + str(port))
    path = p.path if p.path else "/"
    q = ("?" + p.query) if p.query else ""
    return "https://" + netloc + path + q


def is_valid_doi(doi_val):
    """Strict ASCII DOI validator: 10.<4-9 digits>/<non-empty printable ASCII without whitespace>."""
    if type(doi_val) is not str or not doi_val.isascii():
        return False
    if not doi_val.startswith("10."):
        return False
    slash = doi_val.find("/")
    if slash < 7 or slash == len(doi_val) - 1:
        return False
    registrant = doi_val[3:slash]
    if not (4 <= len(registrant) <= 9) or not registrant.isdigit():
        return False
    suffix = doi_val[slash + 1:]
    for ch in suffix:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in FORBIDDEN_URL_CHARS:
            return False
    return True


def is_valid_arxiv_id(aid):
    """Strict modern-era arXiv ID validator: YYMM.NNNN[vK] (0704-1412) or YYMM.NNNNN[vK] (1501+)."""
    if type(aid) is not str or not aid.isascii():
        return False
    if "v" in aid:
        parts = aid.split("v")
        if len(parts) != 2:
            return False
        base, ver = parts[0], parts[1]
        if len(ver) == 0 or not ver.isdigit() or ver[0] == "0":
            return False
    else:
        base = aid
    dot_parts = base.split(".")
    if len(dot_parts) != 2:
        return False
    yymm, seq = dot_parts[0], dot_parts[1]
    if len(yymm) != 4 or not yymm.isdigit():
        return False
    yy = int(yymm[0:2])
    mm = int(yymm[2:4])
    if not (1 <= mm <= 12):
        return False
    ym = yy * 100 + mm
    if ym < 704:
        return False
    if not seq.isdigit() or int(seq) < 1:
        return False
    if ym <= 1412:
        return len(seq) == 4
    return len(seq) == 5


def strip_arxiv_version(aid):
    return aid.split("v", 1)[0]


def _url_matches_arxiv_id(url_val, aid):
    """Verify arXiv URL host and /abs/ or /pdf/ path agree with aid; when aid is
    version-pinned (contains 'v'), require exact version agreement, whereas an
    unversioned aid matches any bare or versioned URL with the same base ID."""
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    if host not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org"):
        return True
    path = p.path
    extracted = None
    if path.startswith("/abs/"):
        extracted = path[5:]
    elif path.startswith("/pdf/"):
        extracted = path[5:]
        if extracted.endswith(".pdf"):
            extracted = extracted[:-4]
    else:
        return False
    if not is_valid_arxiv_id(extracted):
        return False
    if strip_arxiv_version(extracted) != strip_arxiv_version(aid):
        return False
    if ("v" in aid) and ("v" in extracted):
        return extracted == aid
    if ("v" in aid) and ("v" not in extracted):
        return False
    return True


def _url_matches_doi(url_val, doi_val):
    """Verify DOI-bearing URLs (doi.org, api.openalex.org, api.crossref.org) match doi_val."""
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    dl = doi_val.lower()
    pl = p.path.lower()
    if host in ("doi.org", "dx.doi.org"):
        return pl == "/" + dl
    if host == "api.openalex.org" and pl.startswith("/works/https://doi.org/"):
        return pl == "/works/https://doi.org/" + dl
    if host == "api.crossref.org" and pl.startswith("/works/"):
        return pl == "/works/" + dl
    return True


def is_valid_iso_date(val):
    if type(val) is not str or len(val) != 10:
        return False
    if val[4] != "-" or val[7] != "-":
        return False
    y, m, d = val[0:4], val[5:7], val[8:10]
    for part in (y, m, d):
        for ch in part:
            if not ("0" <= ch <= "9"):
                return False
    yi, mi, di = int(y), int(m), int(d)
    if not (1900 <= yi <= 2100 and 1 <= mi <= 12):
        return False
    is_leap = (yi % 4 == 0 and yi % 100 != 0) or (yi % 400 == 0)
    max_days = (0, 31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[mi]
    return 1 <= di <= max_days


def contains_forbidden_key(obj, key_name):
    """Iterative stack-based check for a forbidden dict key (no recursion limit)."""
    stack = [obj]
    while stack:
        curr = stack.pop()
        if isinstance(curr, dict):
            if key_name in curr:
                return True
            for v in curr.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(curr, list):
            for item in curr:
                if isinstance(item, (dict, list)):
                    stack.append(item)
    return False


def validate_prior_art_schema(data):
    """Fail-closed schema validator for prior-art.json. Returns (ok, reason)."""
    if not isinstance(data, dict):
        return (False, "prior-art.json top-level must be object")
    if contains_forbidden_key(data, "quote"):
        return (False, "Forbidden quote key found in prior-art.json")

    required_keys = {
        "schema_version",
        "problem_id",
        "problem",
        "verdict",
        "exact_match",
        "step0_sweep_date",
        "angles_completed",
        "no_exact_duplicate_found_in_searched_sources",
        "pedigree_verification",
        "primary_sources",
        "searched_sources",
        "evidence",
        "theorem_novelty",
        "unresolved_gaps",
        "recall_caveat",
    }
    if set(data.keys()) != required_keys:
        return (False, "Exact top-level key set required (unknown or missing field)")

    if data["schema_version"] != "step0-prior-art-v2":
        return (False, "schema_version must be step0-prior-art-v2")
    if data["problem_id"] != "anderson_acceleration_exact_frontiers":
        return (False, "Matching problem_id required")
    if type(data["problem"]) is not str or len(data["problem"].strip()) < 30:
        return (False, "Non-empty problem description required")

    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    v_top = data["verdict"]
    if type(v_top) is not str or v_top not in valid_cls:
        return (False, "verdict must be a string in NOVEL/PARTIAL_OVERLAP/OVERLAPPED")
    ex_m = data["exact_match"]
    no_dup = data["no_exact_duplicate_found_in_searched_sources"]
    if type(ex_m) is not bool or type(no_dup) is not bool:
        return (False, "exact_match and no_exact_duplicate_found_in_searched_sources must be strict bool")
    if v_top == "OVERLAPPED":
        if not (ex_m is True and no_dup is False):
            return (False, "OVERLAPPED verdict inconsistent with exact_match/no_exact_duplicate flags")
    else:
        if not (ex_m is False and no_dup is True):
            return (False, "Non-OVERLAPPED verdict inconsistent with exact_match/no_exact_duplicate flags")

    if not is_valid_iso_date(data["step0_sweep_date"]):
        return (False, "step0_sweep_date must be valid ASCII YYYY-MM-DD")
    if data["angles_completed"] != ["A", "B", "C", "D", "E"]:
        return (False, "All 5 angles A-E required")

    allowed_ped_keys = {
        "doi",
        "arxiv_id",
        "url",
        "http_status",
        "openalex_cited_by_count",
        "crossref_cited_by_count",
        "venue_tier",
        "verified_date",
    }
    ped = data["pedigree_verification"]
    if not isinstance(ped, dict) or len(ped) < 5:
        return (False, "pedigree_verification must have at least 5 entries")
    seen_ped_dois = set()
    seen_ped_arxivs = set()
    seen_ped_urls = set()
    for pk, pv in ped.items():
        if type(pk) is not str or not isinstance(pv, dict) or len(pv) == 0:
            return (False, "pedigree_verification entries must be non-empty dicts")
        if not set(pv.keys()).issubset(allowed_ped_keys):
            return (False, "Unknown key in pedigree_verification entry: " + pk)
        vt = pv.get("venue_tier")
        vd = pv.get("verified_date")
        if type(vt) is not str or len(vt.strip()) < 5:
            return (False, "pedigree_verification entry missing venue_tier: " + pk)
        if not is_valid_iso_date(vd):
            return (False, "pedigree_verification entry invalid verified_date: " + pk)
        st_p = pv.get("http_status")
        if type(st_p) is not int or st_p != 200:
            return (False, "pedigree_verification requires successful HTTP 200 status: " + pk)
        purl = pv.get("url")
        if not is_valid_https_url(purl):
            return (False, "pedigree_verification entry invalid url: " + pk)
        cpurl = canonicalize_url(purl)
        if cpurl in seen_ped_urls:
            return (False, "Duplicate canonical url in pedigree_verification: " + cpurl)
        seen_ped_urls.add(cpurl)
        has_id = False
        if "doi" in pv:
            dv = pv["doi"]
            if not is_valid_doi(dv):
                return (False, "pedigree_verification invalid doi in " + pk)
            if not _url_matches_doi(purl, dv):
                return (False, "pedigree_verification url/doi mismatch in " + pk)
            dnorm = dv.lower()
            if dnorm in seen_ped_dois:
                return (False, "Duplicate pedigree_verification doi: " + dnorm)
            seen_ped_dois.add(dnorm)
            has_id = True
        if "arxiv_id" in pv:
            av = pv["arxiv_id"]
            if not is_valid_arxiv_id(av):
                return (False, "pedigree_verification invalid arxiv_id in " + pk)
            if not _url_matches_arxiv_id(purl, av):
                return (False, "pedigree_verification url/arxiv_id mismatch in " + pk)
            anorm = strip_arxiv_version(av)
            if anorm in seen_ped_arxivs:
                return (False, "Duplicate pedigree_verification arxiv_id: " + anorm)
            seen_ped_arxivs.add(anorm)
            has_id = True
        if not has_id:
            return (False, "pedigree_verification entry requires doi or arxiv_id: " + pk)
        for p_field in ("openalex_cited_by_count", "crossref_cited_by_count"):
            if p_field in pv:
                p_val = pv[p_field]
                if type(p_val) is not int or p_val < 0:
                    return (False, "pedigree_verification invalid citation count in " + pk)

    allowed_ps_keys = {"authors", "title", "venue", "year", "doi", "arxiv_id", "url", "target_claim"}
    ps = data["primary_sources"]
    if not isinstance(ps, list) or len(ps) < 15:
        return (False, "At least 15 primary_sources required")
    seen_ps_titles = set()
    seen_ps_urls = set()
    seen_ps_dois = set()
    seen_ps_arxivs = set()
    for src in ps:
        if not isinstance(src, dict):
            return (False, "primary_sources entries must be dicts")
        if not set(src.keys()).issubset(allowed_ps_keys):
            return (False, "Unknown key in primary_sources entry")
        auth = src.get("authors")
        if not isinstance(auth, list) or len(auth) == 0:
            return (False, "primary_sources authors must be non-empty list")
        for a in auth:
            if type(a) is not str or len(a.strip()) == 0:
                return (False, "primary_sources author names must be non-empty strings")
        for field in ("title", "venue", "target_claim"):
            v = src.get(field)
            if type(v) is not str or len(v.strip()) == 0:
                return (False, "primary_sources missing string field: " + field)
        yr = src.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return (False, "primary_sources year must be valid int")
        t_key = (src["title"].strip().lower(), yr)
        if t_key in seen_ps_titles:
            return (False, "Duplicate (title, year) in primary_sources: " + src["title"])
        seen_ps_titles.add(t_key)
        surl = src.get("url")
        if not is_valid_https_url(surl):
            return (False, "primary_sources requires valid HTTPS url")
        csurl = canonicalize_url(surl)
        if csurl in seen_ps_urls:
            return (False, "Duplicate canonical url in primary_sources: " + csurl)
        seen_ps_urls.add(csurl)
        if "doi" in src:
            sd = src["doi"]
            if not is_valid_doi(sd):
                return (False, "primary_sources invalid doi: " + str(sd))
            if not _url_matches_doi(surl, sd):
                return (False, "primary_sources url/doi mismatch: " + surl)
            sdn = sd.lower()
            if sdn in seen_ps_dois:
                return (False, "Duplicate doi in primary_sources: " + sdn)
            seen_ps_dois.add(sdn)
        if "arxiv_id" in src:
            sa = src["arxiv_id"]
            if not is_valid_arxiv_id(sa):
                return (False, "primary_sources invalid arxiv_id: " + str(sa))
            if not _url_matches_arxiv_id(surl, sa):
                return (False, "primary_sources url/arxiv_id mismatch: " + surl)
            san = strip_arxiv_version(sa)
            if san in seen_ps_arxivs:
                return (False, "Duplicate arxiv_id base in primary_sources: " + san)
            seen_ps_arxivs.add(san)

    ss = data["searched_sources"]
    if not isinstance(ss, list) or len(ss) < 5:
        return (False, "At least 5 searched_sources required")
    for s_item in ss:
        if type(s_item) is not str or len(s_item.strip()) <= 20:
            return (False, "searched_sources entries must be non-empty strings")

    allowed_ev_keys = {"id", "venue", "url", "http_status", "summary", "notes"}
    ev = data["evidence"]
    if not isinstance(ev, list) or len(ev) < 10:
        return (False, "At least 10 evidence entries required")
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ids = set()
    seen_ev_urls = set()
    seen_venues = set()
    for rec in ev:
        if not isinstance(rec, dict):
            return (False, "evidence entries must be dicts")
        if set(rec.keys()) != allowed_ev_keys:
            return (False, "Exact evidence key set required")
        eid = rec.get("id")
        if type(eid) is not str or len(eid.strip()) == 0:
            return (False, "evidence entry missing id")
        if eid in seen_ids:
            return (False, "Duplicate evidence id: " + eid)
        seen_ids.add(eid)
        ven = rec.get("venue")
        if type(ven) is not str or ven not in valid_venues:
            return (False, "Invalid evidence venue: " + str(ven))
        seen_venues.add(ven)
        eurl = rec.get("url")
        if not is_valid_https_url(eurl):
            return (False, "Invalid RFC-1123 HTTPS URL for " + eid)
        ceurl = canonicalize_url(eurl)
        if ceurl in seen_ev_urls:
            return (False, "Duplicate canonical url in evidence: " + ceurl)
        seen_ev_urls.add(ceurl)
        st_e = rec.get("http_status")
        if type(st_e) is not int or st_e != 200:
            return (False, "Evidence requires successful HTTP 200 status for " + eid)
        summ = rec.get("summary")
        notes = rec.get("notes")
        if type(summ) is not str or len(summ.strip()) <= 15:
            return (False, "Missing/short summary in " + eid)
        if type(notes) is not str or len(notes.strip()) <= 15:
            return (False, "Missing/short notes in " + eid)
    if seen_venues != valid_venues:
        return (False, "evidence must cover all 5 venues A-E")

    novelty = data["theorem_novelty"]
    if not isinstance(novelty, dict) or set(novelty.keys()) != EXPECTED_THEOREM_KEYS:
        return (False, "Exact theorem_novelty key set required")
    for tk, tv in novelty.items():
        if not isinstance(tv, dict) or set(tv.keys()) != {"classification", "rationale"}:
            return (False, "Exact theorem_novelty entry keys required for " + tk)
        cls_v = tv.get("classification")
        rat_v = tv.get("rationale")
        if type(cls_v) is not str or cls_v not in valid_cls:
            return (False, "Valid classification required for " + tk)
        if type(rat_v) is not str or len(rat_v.strip()) < 40:
            return (False, "Valid rationale (>= 40 chars) required for " + tk)

    gaps = data["unresolved_gaps"]
    if not isinstance(gaps, list) or len(gaps) < 1:
        return (False, "Non-empty unresolved_gaps list required")
    for g_item in gaps:
        if type(g_item) is not str or len(g_item.strip()) <= 15:
            return (False, "unresolved_gaps entries must be non-empty strings")

    caveat = data["recall_caveat"]
    if type(caveat) is not str or len(caveat.strip()) < 30:
        return (False, "Non-empty recall_caveat required")

    return (True, "ok")


def verify_prior_art_json():
    COUNTS.section("0_prior_art_json")
    here_dir = os.path.dirname(os.path.abspath(__file__))
    pa_path = os.path.join(here_dir, "prior-art.json")
    require(os.path.isfile(pa_path), "prior-art.json must exist")
    with open(pa_path, "rb") as fh:
        raw_bytes = fh.read()
    raw_text = raw_bytes.decode("utf-8")
    data = strict_json_load(raw_text)
    ok_schema, reason = validate_prior_art_schema(data)
    require(ok_schema, "prior-art.json full strict schema validation: " + reason)
    ev = data["evidence"]
    require(isinstance(ev, list) and len(ev) >= 18, "At least 18 evidence records verified")
    for rec in ev:
        require(rec["venue"] in {"A", "B", "C", "D", "E"}, "Evidence venue valid: " + rec["id"])
        require("quote" not in rec, "No quote field in " + rec["id"])
    return data


# ============================================================================
# Section 1: Theorem 1 — Damped AA(1) 1-Step & 2-Step PEP Frontiers
# ============================================================================

def verify_theorem_1():
    COUNTS.section("1_theorem1_damped_aa1_pep_frontiers")

    spectral_cases = [
        (F(1, 3), F(1)),      # kappa = 3, eta = 1/L
        (F(1, 5), F(1)),      # kappa = 5, eta = 1/L
        (F(1, 2), F(3, 2)),   # kappa = 3, eta = 2/(L+mu)
        (F(1, 5), F(9, 5)),   # kappa = 9, eta = 2/(L+mu)
    ]
    for alpha, Lambda in spectral_cases:
        bstar = div_f(F(2), Lambda + alpha)
        bcrit = div_f(F(2), Lambda)
        rho = div_f(Lambda - alpha, Lambda + alpha)
        require(bstar < bcrit, "Critical damping beta* < beta_crit")

        betas = [
            div_f(bstar, F(2)),
            bstar,
            div_f(bstar + bcrit, F(2)),
            bcrit,
            bcrit + F(1, 4),
        ]
        for beta in betas:
            c1 = abs_f(F(1) - beta * alpha)
            c2 = abs_f(F(1) - beta * Lambda)
            c_max = c1 if c1 >= c2 else c2
            c_sq = sq_f(c_max)
            ok_proj, _, D_proj, _ = ldlt_certify_psd([[c_sq, -c_sq], [-c_sq, c_sq]])
            require(ok_proj and D_proj[0] == c_sq and D_proj[1] == F(0), "1-step projection LDL^T PSD")

            # Exact symbolic polynomial identity in b: c^2 - (1 - beta*b)^2 == SOS factorization
            p_lhs = poly_sub([c_sq], poly_mul([F(1), -beta], [F(1), -beta]))
            p_quad = poly_scale(sq_f(beta), poly_mul([-alpha, F(1)], [Lambda, F(-1)]))
            if beta <= bstar:
                p_lin = poly_scale(beta * (F(2) - beta * (alpha + Lambda)), [-alpha, F(1)])
            else:
                p_lin = poly_scale(beta * (beta * (alpha + Lambda) - F(2)), [Lambda, F(-1)])
            require(p_lhs == poly_add(p_quad, p_lin), "Exact polynomial coefficient identity for 1-step damped AA(1)")

            for b in [alpha, div_f(F(3) * alpha + Lambda, F(4)), div_f(alpha + Lambda, F(2)), Lambda]:
                require(poly_eval(p_lhs, b) >= F(0), "Non-negative 1-step spectral gap on [alpha, Lambda]")

            # Attaining 2D arbitrary-history witness on B = diag(alpha, Lambda) with Delta r_k != 0
            if beta <= bstar:
                rk = [F(1), F(0)]
                drk = [F(0), F(1)]
            else:
                rk = [F(0), F(1)]
                drk = [F(1), F(0)]
            gam = div_f(dot_f(rk, drk), dot_f(drk, drk))
            require(gam == F(0), "Attaining 1-step witness has gamma_k == 0 (theta_k == 1)")
            rbar = vec_sub_f(rk, vec_scale_f(gam, drk))
            r_next = [(F(1) - beta * alpha) * rbar[0], (F(1) - beta * Lambda) * rbar[1]]
            require(div_f(dot_f(r_next, r_next), dot_f(rk, rk)) == c_sq, "Exact 1-step witness attains C_1^2")
            if beta > bcrit:
                require(c_sq > F(1), "Over-damping beta > beta_crit breaks 1-step contraction")
            elif beta == bcrit:
                require(c_sq == F(1), "Exact contraction-breaking boundary at beta == beta_crit")
            elif beta == bstar:
                require(c_sq == sq_f(rho), "Exact minimax 1-step factor rho at beta == beta*")

    for kap_i in [2, 3, 5, 9, 25]:
        kap = F(kap_i)
        bstar_1L = div_f(F(2) * kap, kap + F(1))
        require(F(1) < bstar_1L and bstar_1L < F(2), "At eta=1/L, optimal beta* lies strictly in (1, 2)")
        bcrit_opt = F(1) + div_f(F(1), kap)
        require(F(1) < bcrit_opt and bcrit_opt < F(2), "At eta=2/(L+mu), beta_crit = 1 + 1/kappa < 2")

    # 1(b) Exact 2-step minimax saddle-point theorem from Picard start x_1 = G(x_0)
    for alpha, Lambda in spectral_cases:
        bstar = div_f(F(2), Lambda + alpha)
        rho = div_f(Lambda - alpha, Lambda + alpha)
        rho2 = sq_f(rho)
        rho4 = sq_f(rho2)

        w1 = div_f(Lambda, Lambda + alpha)
        w2 = div_f(alpha, Lambda + alpha)
        alpha_mr = div_f(w1 * alpha + w2 * Lambda, w1 * sq_f(alpha) + w2 * sq_f(Lambda))
        require(alpha_mr == bstar, "2D endpoint witness has exact alpha_MR == beta*")
        rbar1_sq = w1 * sq_f(F(1) - alpha_mr * alpha) + w2 * sq_f(F(1) - alpha_mr * Lambda)
        require(rbar1_sq == rho2, "2D endpoint witness attains exact Kantorovich bound rho^2")

        # Exact polynomial coefficient identity in beta:
        # w1*(1-beta*alpha)^2 + w2*(1-beta*Lambda)^2 == rho^2 + alpha*Lambda*(beta - beta*)^2
        p_w1 = poly_scale(w1, poly_mul([F(1), -alpha], [F(1), -alpha]))
        p_w2 = poly_scale(w2, poly_mul([F(1), -Lambda], [F(1), -Lambda]))
        p_pen_lhs = poly_add(p_w1, p_w2)
        p_pen_rhs = poly_add([rho2], poly_scale(alpha * Lambda, poly_mul([-bstar, F(1)], [-bstar, F(1)])))
        require(p_pen_lhs == p_pen_rhs, "Exact polynomial coefficient identity for 2-step quadratic penalty in beta")

        for beta in [F(1, 2), F(1), bstar, F(3, 2), F(9, 5), F(2)]:
            r2_sq = rho2 * poly_eval(p_pen_lhs, beta)
            exact_penalty = rho2 * (rho2 + alpha * Lambda * sq_f(beta - bstar))
            require(r2_sq == exact_penalty, "Exact 2-step quadratic penalty identity verified")
            if beta == bstar:
                require(r2_sq == rho4, "Exact saddle-point attainment rho^4 at beta = beta*")
            else:
                require(r2_sq > rho4, "Strict uniqueness of beta*: strictly larger than rho^4 for beta != beta*")

        # Direct 3D interior-spectrum rational simulation where BOTH spectral gap terms are strictly positive!
        b_mid = div_f(F(3) * alpha + Lambda, F(4))
        eigs3 = [alpha, b_mid, Lambda]
        for r0 in ([F(4), F(2), F(1)], [F(2), F(1), F(5)], [F(7), F(3), F(1)]):
            Br0 = [eigs3[i] * r0[i] for i in range(3)]
            a_mr = div_f(dot_f(r0, Br0), dot_f(Br0, Br0))
            G_r = [[dot_f(r0, r0), dot_f(r0, Br0)], [dot_f(r0, Br0), dot_f(Br0, Br0)]]
            ok_g, _, _, _ = ldlt_certify_psd(G_r)
            require(ok_g, "2x2 Gram matrix of (r_0, B r_0) certified PSD via LDL^T on interior spectrum")
            rbar1 = vec_sub_f(r0, vec_scale_f(a_mr, Br0))
            r_opt_step = vec_sub_f(r0, vec_scale_f(bstar, Br0))
            diff1 = dot_f(r_opt_step, r_opt_step) - dot_f(rbar1, rbar1)
            require(diff1 == sq_f(a_mr - bstar) * dot_f(Br0, Br0) and diff1 >= F(0), "Exact Kantorovich projection gap")
            r2_star = [(F(1) - bstar * eigs3[i]) * rbar1[i] for i in range(3)]
            spec_r0 = F(0)
            spec_rb = F(0)
            for i in range(3):
                spec_r0 = spec_r0 + sq_f(bstar) * (eigs3[i] - alpha) * (Lambda - eigs3[i]) * sq_f(r0[i])
                spec_rb = spec_rb + sq_f(bstar) * (eigs3[i] - alpha) * (Lambda - eigs3[i]) * sq_f(rbar1[i])
            require(spec_r0 > F(0) and spec_rb > F(0), "Both interior-spectrum gap terms strictly positive")
            total_gap = rho4 * dot_f(r0, r0) - dot_f(r2_star, r2_star)
            require(total_gap == rho2 * diff1 + rho2 * spec_r0 + spec_rb and total_gap > F(0), "Exact 2-step SOS identity on 3D interior spectrum")

    # Exact 2-step over-mixing rebound strictly inside beta in (0, 2)
    a_rb, L_rb, b_rb = F(1, 5), F(9, 5), F(9, 5)
    r0_rb = [F(7), F(1)]
    x0_rb = [div_f(-r0_rb[0], a_rb), div_f(-r0_rb[1], L_rb)]
    x1_rb = [(F(1) - a_rb) * x0_rb[0], (F(1) - L_rb) * x0_rb[1]]
    r1_rb = [-a_rb * x1_rb[0], -L_rb * x1_rb[1]]
    dr1_rb = vec_sub_f(r1_rb, r0_rb)
    dx1_rb = vec_sub_f(x1_rb, x0_rb)
    gam1_rb = div_f(dot_f(r1_rb, dr1_rb), dot_f(dr1_rb, dr1_rb))
    xbar_rb = vec_sub_f(x1_rb, vec_scale_f(gam1_rb, dx1_rb))
    rbar_rb = vec_sub_f(r1_rb, vec_scale_f(gam1_rb, dr1_rb))
    x2_rb = vec_add_f(xbar_rb, vec_scale_f(b_rb, rbar_rb))
    r2_rb = [-a_rb * x2_rb[0], -L_rb * x2_rb[1]]
    ratio_rb = div_f(dot_f(r2_rb, r2_rb), dot_f(r0_rb, r0_rb))
    require(ratio_rb == F(2734592, 2640625) and ratio_rb > F(1), "Exact 2-step over-mixing rebound > 1 at beta=9/5 < 2")


# ============================================================================
# Section 2: Theorem 2 — Non-Monotonicity Rebound Ceilings & Step-Norm RNA
# ============================================================================

def verify_theorem_2():
    COUNTS.section("2_theorem2_rebound_ceilings_and_rna")

    # 2(a) Zero-gap Euclidean-distance ceiling (kappa + 1/kappa)/2 and
    # objective-gap ceiling (kappa + 1)^2 / (4*kappa) on B = alpha * diag(1, kappa)
    for kap_i in [2, 3, 4, 5, 10, 20]:
        kap = F(kap_i)
        a = div_f(F(1), kap)
        L = F(1)
        c_dist = div_f(sq_f(kap) + F(1), F(2) * kap)
        c_dist_sq = sq_f(c_dist)
        tau_dist = div_f(F(1), sq_f(a)) + div_f(F(1), sq_f(L))
        for b in [a, div_f(a + L, F(2)), div_f(a + F(3) * L, F(4)), L]:
            b2 = sq_f(b)
            M_d = [
                [c_dist_sq, div_f(-tau_dist * b2, F(2))],
                [div_f(-tau_dist * b2, F(2)), tau_dist * b2 - F(1)],
            ]
            ok_md, _, _, _ = ldlt_certify_psd(M_d)
            require(ok_md, "Distance rebound 2x2 LDL^T PSD at kappa=" + str(kap_i))
            det_md = M_d[0][0] * M_d[1][1] - sq_f(M_d[0][1])
            det_fac = div_f(sq_f(sq_f(a) + sq_f(L)) * (b2 - sq_f(a)) * (sq_f(L) - b2), F(4) * sq_f(a * L) * sq_f(a * L))
            require(det_md == det_fac, "Exact determinant factorization for distance ceiling")

        # Attaining rational 2D AA(1) witness on B = a * diag(1, kap) = diag(1/kap, 1)
        ek = [F(1), kap]
        dx = [-kap, F(1)]
        rk = [-a * ek[0], -L * ek[1]]
        dr = [-a * dx[0], -L * dx[1]]
        gam = div_f(dot_f(rk, dr), dot_f(dr, dr))
        require(gam == div_f(sq_f(kap) - F(1), F(2) * kap), "Exact gamma on distance witness")
        ebar = vec_sub_f(ek, vec_scale_f(gam, dx))
        rbar = vec_sub_f(rk, vec_scale_f(gam, dr))
        require(dot_f(rbar, vec_sub_f(rk, rbar)) == F(0), "Exact minimal-residual orthogonality")
        require(div_f(dot_f(ebar, ebar), dot_f(ek, ek)) == c_dist_sq, "Exact attainment of (kappa + 1/kappa)^2 / 4")
        r_ratio = div_f(dot_f(rbar, rbar), dot_f(rk, rk))
        require(
            r_ratio == div_f(sq_f(sq_f(kap) + F(1)), F(2) * (pow_int_f(kap, 4) + F(1))) and r_ratio < F(1),
            "Strict residual decrease during Theta(kappa) distance rebound",
        )

        # Full update at eta = 1/L (I - B = diag(1 - 1/kap, 0))
        e_next = [(F(1) - a) * ebar[0], F(0)]
        r_next = [-a * e_next[0], F(0)]
        e_next_rat = div_f(dot_f(e_next, e_next), dot_f(ek, ek))
        expected_enext = div_f(sq_f(kap - F(1)) * (sq_f(kap) + F(1)), F(4) * sq_f(kap))
        require(e_next_rat == expected_enext, "Exact full-step distance ratio at eta=1/L")
        if kap_i >= 3:
            require(e_next_rat > F(1), "Strict full-step Euclidean distance blowup ||e_{k+1}|| > ||e_k|| for kappa >= 3")
        r_next_rat = div_f(dot_f(r_next, r_next), dot_f(rk, rk))
        require(r_next_rat < F(1, 4), "Full-step residual shrinks by > 4x while Euclidean error blows up")

        # Objective-gap ceiling (kappa + 1)^2 / (4*kappa)
        c_obj = div_f(sq_f(kap + F(1)), F(4) * kap)
        tau_obj = F(1) + div_f(F(1), kap)
        for ev_a in [F(1), div_f(F(1) + kap, F(2)), kap]:
            M_o = [
                [c_obj, div_f(-tau_obj * ev_a, F(2))],
                [div_f(-tau_obj * ev_a, F(2)), tau_obj * ev_a - F(1)],
            ]
            ok_mo, _, _, _ = ldlt_certify_psd(M_o)
            require(ok_mo, "Objective rebound 2x2 LDL^T PSD at kappa=" + str(kap_i))
        ek_o = [F(1), F(1)]
        rk_o = [-a * ek_o[0], -L * ek_o[1]]
        gam_o = div_f(dot_f(rk_o, dr), dot_f(dr, dr))
        ebar_o = vec_sub_f(ek_o, vec_scale_f(gam_o, dx))
        rbar_o = vec_sub_f(rk_o, vec_scale_f(gam_o, dr))
        fk_o = sq_f(ek_o[0]) + kap * sq_f(ek_o[1])
        fbar_o = sq_f(ebar_o[0]) + kap * sq_f(ebar_o[1])
        require(div_f(fbar_o, fk_o) == c_obj, "Exact attainment of Kantorovich objective rebound ceiling (kappa+1)^2/(4*kappa)")
        require(dot_f(rbar_o, rbar_o) < dot_f(rk_o, rk_o), "Strict residual decrease during objective rebound")

    # 2(b) Exact closed-form Step-Norm Tikhonov-RNA distance ceiling C_RNA(alpha, Lambda; lambda)^2
    # Explicitly verify the lambda >= 0 and lambda > lambda_raw criterion at (alpha, Lambda, lambda) = (1/2, 1, 0):
    a_ce, L_ce = F(1, 2), F(1)
    a2_ce, L2_ce = sq_f(a_ce), sq_f(L_ce)
    rho2_ce = sq_f(div_f(L_ce - a_ce, L_ce + a_ce))
    c0_ce = F(1) + div_f(sq_f(L2_ce - a2_ce), F(4) * a2_ce * L2_ce)
    lraw_ce = div_f(pow_int_f(L_ce - a_ce, 4) * sq_f(L_ce + a_ce) - F(16) * pow_int_f(a_ce * L_ce, 3), F(16) * a_ce * L_ce * (a2_ce + L2_ce))
    require(lraw_ce < F(0) and rho2_ce * c0_ce == F(25, 144) and rho2_ce * c0_ce < F(1),
            "At (alpha, Lambda, lambda)=(1/2, 1, 0): lambda_raw < 0 and rho^2 * C_RNA^2 == 25/144 < 1")

    for kap_i in [2, 3, 4, 5, 10]:
        kap = F(kap_i)
        a = div_f(F(2), kap + F(1))
        L = div_f(F(2) * kap, kap + F(1))
        rho = div_f(kap - F(1), kap + F(1))
        rho2 = sq_f(rho)
        a2, L2 = sq_f(a), sq_f(L)

        for lam in [F(0), F(1, 4), F(1), F(4)]:
            den_rna = a2 * L2 + lam * (a2 + L2)
            tau_lam = div_f(a2 + L2 + F(4) * lam, den_rna)
            c_rna_sq = F(1) + div_f(sq_f(L2 - a2), F(4) * den_rna)

            # Exact symbolic polynomial identity in x = b^2 for det M_lambda(b) == (tau*)^2/4 * (x - a^2)(L^2 - x)
            p_m00 = [c_rna_sq + tau_lam * lam]
            p_m11 = [tau_lam * lam - F(1), tau_lam]
            p_m01 = [div_f(-tau_lam * F(2) * lam, F(2)), div_f(-tau_lam, F(2))]
            p_det_lhs = poly_sub(poly_mul(p_m00, p_m11), poly_mul(p_m01, p_m01))
            p_det_rhs = poly_scale(div_f(sq_f(tau_lam), F(4)), poly_mul([-a2, F(1)], [L2, F(-1)]))
            require(p_det_lhs == p_det_rhs, "Exact symbolic polynomial identity for det M_lambda(b) in b^2")

            for b in [a, div_f(a + L, F(2)), L]:
                b2 = sq_f(b)
                M_r = [
                    [c_rna_sq + tau_lam * lam, div_f(-tau_lam * (b2 + F(2) * lam), F(2))],
                    [div_f(-tau_lam * (b2 + F(2) * lam), F(2)), tau_lam * (b2 + lam) - F(1)],
                ]
                ok_mr, _, _, _ = ldlt_certify_psd(M_r)
                require(ok_mr, "Tikhonov-RNA 2x2 LDL^T PSD at kappa=" + str(kap_i) + ", lam=" + str(lam))

            # Exact closed-form expressions for Q(alpha) and Q(Lambda) (matching corrected proof line 144-146!)
            ra = div_f(a2 + L2 + F(4) * lam, F(2) * (a2 + F(2) * lam))
            rL = div_f(a2 + L2 + F(4) * lam, F(2) * (L2 + F(2) * lam))
            Qa = (a2 + lam) * sq_f(ra) - (a2 + F(2) * lam) * ra + lam
            QL = (L2 + lam) * sq_f(rL) - (L2 + F(2) * lam) * rL + lam
            Qa_closed = div_f((L2 - a2) * (a2 * (L2 + a2) + lam * (L2 + F(3) * a2)), F(4) * sq_f(a2 + F(2) * lam))
            QL_closed = div_f(-(L2 - a2) * (L2 * (L2 + a2) + lam * (F(3) * L2 + a2)), F(4) * sq_f(L2 + F(2) * lam))
            require(Qa == Qa_closed and QL == QL_closed and Qa > F(0) and QL < F(0),
                    "Exact closed-form Q(alpha) > 0 > Q(Lambda) verified")

            ratio_sq = div_f(-Qa, QL)
            s_n, d_n = squarefree_decompose_int(ratio_sq.numerator)
            s_d, d_d = squarefree_decompose_int(ratio_sq.denominator)
            D_sf = d_n * d_d
            if D_sf == 1:
                c2_val = F(s_n, s_d)
                ek_w = [F(1), c2_val]
                ebar_w = [ra * ek_w[0], rL * ek_w[1]]
                dx_w = vec_sub_f(ek_w, ebar_w)
                rk_w = [-a * ek_w[0], -L * ek_w[1]]
                dr_w = [-a * dx_w[0], -L * dx_w[1]]
                gam_w = div_f(dot_f(rk_w, dr_w), dot_f(dr_w, dr_w) + lam * dot_f(dx_w, dx_w))
                require(gam_w == F(1), "Exact Q SN-RNA(1) attaining witness has gamma == 1")
                require(div_f(dot_f(ebar_w, ebar_w), dot_f(ek_w, ek_w)) == c_rna_sq, "Exact Q SN-RNA(1) attainment")
            else:
                coeff = F(s_n, s_d * d_d)
                c1_q = QQuad(F(1), F(0), D_sf)
                c2_q = QQuad(F(0), coeff, D_sf)
                require(c2_q * c2_q == ratio_sq, "Exact QQuad square identity for SN-RNA witness")
                eb1_q = c1_q * ra
                eb2_q = c2_q * rL
                dx1_q = c1_q - eb1_q
                dx2_q = c2_q - eb2_q
                rk1_q = -c1_q * a
                rk2_q = -c2_q * L
                dr1_q = -dx1_q * a
                dr2_q = -dx2_q * L
                num_g = rk1_q * dr1_q + rk2_q * dr2_q
                den_g = dr1_q * dr1_q + dr2_q * dr2_q + (dx1_q * dx1_q + dx2_q * dx2_q) * lam
                require(num_g.div(den_g) == F(1), "Exact QQuad SN-RNA(1) attaining witness has gamma == 1")
                n_eb = eb1_q * eb1_q + eb2_q * eb2_q
                n_ek = c1_q * c1_q + c2_q * c2_q
                require(n_eb.div(n_ek) == c_rna_sq, "Exact QQuad attainment of C_RNA(alpha, Lambda; lambda)^2")

        num_lreg = pow_int_f(L - a, 4) * sq_f(L + a) - F(16) * pow_int_f(a * L, 3)
        den_lreg = F(16) * a * L * (a2 + L2)
        cubic_val = pow_int_f(kap, 3) - F(3) * sq_f(kap) - kap - F(1)
        if kap_i <= 3:
            require(cubic_val < F(0) and num_lreg < F(0), "For kappa <= 3, lambda_raw < 0 so lambda = 0 already contracts")
            c0_sq = F(1) + div_f(sq_f(L2 - a2), F(4) * a2 * L2)
            require(rho2 * c0_sq < F(1), "At kappa <= 3, unregularized AA(m) contracts Euclidean distance at beta*")
        else:
            require(cubic_val > F(0) and num_lreg > F(0), "For kappa >= 4, lambda_raw = lambda_reg* > 0")
            lreg = div_f(num_lreg, den_lreg)
            c_at = F(1) + div_f(sq_f(L2 - a2), F(4) * (a2 * L2 + lreg * (a2 + L2)))
            require(rho2 * c_at == F(1), "Exact boundary rho^2 * C_RNA(lambda_raw)^2 == 1")
            l_lo = div_f(lreg, F(2))
            c_lo = F(1) + div_f(sq_f(L2 - a2), F(4) * (a2 * L2 + l_lo * (a2 + L2)))
            require(rho2 * c_lo > F(1), "Below lambda_raw, Euclidean contraction fails")
            l_hi = lreg + F(1, 10)
            c_hi = F(1) + div_f(sq_f(L2 - a2), F(4) * (a2 * L2 + l_hi * (a2 + L2)))
            require(rho2 * c_hi < F(1), "Above lambda_raw, SN-RNA restores strict Euclidean contraction")


# ============================================================================
# Section 3: Theorem 3 — Type-I vs. Type-II AA(1) Bifurcations & Separations
# ============================================================================

def verify_theorem_3():
    COUNTS.section("3_theorem3_type1_vs_type2_bifurcation")

    # 3(a) Exact symmetric-part spectral boundary S_a = I - (M_a + M_a^T)/2 > 0 iff |a| < 2
    for a_val in [F(0), F(1), F(3, 2), F(19, 10)]:
        S_ok = [[F(1), div_f(-a_val, F(2))], [div_f(-a_val, F(2)), F(1)]]
        ok_s, _, D_s, _ = ldlt_certify_psd(S_ok)
        require(
            ok_s and D_s[0] == F(1) and D_s[1] == F(1) - div_f(sq_f(a_val), F(4)) and D_s[1] > F(0),
            "S_a strictly PD for |a| < 2",
        )
    # Direct-sum infinite-dimensional counterexample blocks M_{2 - 1/n}: each block PD, yet min eigenvalue = 1/(2n) -> 0
    for n_blk in [2, 10, 100]:
        a_n = F(2) - F(1, n_blk)
        S_n = [[F(1), div_f(-a_n, F(2))], [div_f(-a_n, F(2)), F(1)]]
        ok_sn, _, D_sn, _ = ldlt_certify_psd(S_n)
        require(ok_sn and D_sn[1] > F(0), "Block S_{2-1/n} pointwise PD")
        v_n = [F(1), F(1)]
        ray_n = div_f(dot_f(v_n, mat_vec_f(S_n, v_n)), dot_f(v_n, v_n))
        require(ray_n == F(1, 2 * n_blk), "Block S_{2-1/n} Rayleigh quotient == 1/(2n) -> 0")

    S_crit = [[F(1), F(-1)], [F(-1), F(1)]]
    ok_sc, _, D_sc, _ = ldlt_certify_psd(S_crit)
    require(ok_sc and D_sc == [F(1), F(0)], "Exact zero eigenvalue of S_a at a = 2")
    S_bad = [[F(1), F(-3, 2)], [F(-3, 2), F(1)]]
    ok_sb, _, _, _ = ldlt_certify_psd(S_bad)
    require(not ok_sb, "S_a indefinite for a = 3 > 2")

    # Exact zero-denominator pole at a = 2 on nilpotent M_2
    M2 = [[F(0), F(2)], [F(0), F(0)]]
    x0_p = [F(-3), F(-1)]
    x1_p = mat_vec_f(M2, x0_p)
    x2_pic = mat_vec_f(M2, x1_p)
    require(x1_p == [F(-2), F(0)] and x2_pic == [F(0), F(0)], "Picard terminates within 2 steps on M_2")
    r0_p = vec_sub_f(x1_p, x0_p)
    r1_p = vec_sub_f(x2_pic, x1_p)
    dx1_p = vec_sub_f(x1_p, x0_p)
    dr1_p = vec_sub_f(r1_p, r0_p)
    require(dot_f(dx1_p, dr1_p) == F(0) and dot_f(dx1_p, r1_p) == F(2), "Exact Type-I 2/0 zero-denominator pole at a=2")
    gam2_p = div_f(dot_f(r1_p, dr1_p), dot_f(dr1_p, dr1_p))
    require(dot_f(dr1_p, dr1_p) == F(2) and gam2_p == F(1), "Type-II denominator == 2 > 0 at a = 2")

    # Exact Theta(1/eps) Type-I explosion at beta = 1 for a = 2 - eps vs uniform Type-II boundedness
    for eps in [F(1, 2), F(1, 10), F(1, 100), F(1, 1000)]:
        a_e = F(2) - eps
        M_e = [[F(0), a_e], [F(0), F(0)]]
        x0_e = [-F(1) - a_e, F(-1)]
        x1_e = mat_vec_f(M_e, x0_e)
        x2_e_pic = mat_vec_f(M_e, x1_e)
        require(x2_e_pic == [F(0), F(0)], "Picard terminates within 2 steps on M_{2-eps}")
        r0_e = vec_sub_f(x1_e, x0_e)
        r1_e = vec_sub_f(x2_e_pic, x1_e)
        dx1_e = vec_sub_f(x1_e, x0_e)
        dr1_e = vec_sub_f(r1_e, r0_e)
        den_I = dot_f(dx1_e, dr1_e)
        require(den_I == -eps, "Exact Type-I denominator == -eps")
        gam_I = div_f(dot_f(dx1_e, r1_e), den_I)
        require(gam_I == div_f(-a_e, eps), "Exact Type-I weight == -a/eps")
        xbar_I = vec_sub_f(x1_e, vec_scale_f(gam_I, dx1_e))
        rbar_I = vec_sub_f(r1_e, vec_scale_f(gam_I, dr1_e))
        x2_I = vec_add_f(xbar_I, rbar_I)
        require(x2_I == [div_f(sq_f(a_e), eps), F(0)], "Exact Type-I blowup x_2^I == (a^2/eps, 0)")
        require(dot_f(x2_I, x2_I) == div_f(pow_int_f(a_e, 4), sq_f(eps)), "Exact ||x_2^I||^2 == a^4/eps^2")
        gam_II = div_f(dot_f(r1_e, dr1_e), dot_f(dr1_e, dr1_e))
        xbar_II = vec_sub_f(x1_e, vec_scale_f(gam_II, dx1_e))
        rbar_II = vec_sub_f(r1_e, vec_scale_f(gam_II, dr1_e))
        x2_II = vec_add_f(xbar_II, rbar_II)
        require(dot_f(x2_II, x2_II) <= F(4), "Type-II stays uniformly bounded ||x_2^II|| <= 2")
        require(dot_f(x2_I, x2_I) > dot_f(x2_II, x2_II), "Type-I strictly worse than Type-II near pole")

    # 3(b) Exact BB1/Cauchy vs BB2/GMRES(1) duality and bidirectional separation on Q_{mu,L}
    for kap_i in [2, 4, 9, 16]:
        kap = F(kap_i)
        q_val = div_f(F(1), kap)
        for e0 in ([F(1), F(1)], [F(2), F(1)], [F(4), F(1)], [F(1), F(3)]):
            r0 = [-q_val * e0[0], -e0[1]]
            Br0 = [q_val * r0[0], r0[1]]
            G_bb = [[dot_f(r0, r0), dot_f(r0, Br0)], [dot_f(r0, Br0), dot_f(Br0, Br0)]]
            ok_bb, _, D_bb, _ = ldlt_certify_psd(G_bb)
            require(ok_bb and D_bb[0] > F(0) and D_bb[1] > F(0), "Strict Gram PD proves alpha_II < alpha_I")
            aI = div_f(dot_f(r0, r0), dot_f(r0, Br0))
            aII = div_f(dot_f(r0, Br0), dot_f(Br0, Br0))
            require(F(0) < aII and aII < aI and aI < kap, "Exact ordering 0 < alpha_II < alpha_I < 1/q")
            e1 = [(F(1) - q_val) * e0[0], F(0)]
            r1 = [-q_val * e1[0], F(0)]
            dx1 = vec_sub_f(e1, e0)
            dr1 = vec_sub_f(r1, r0)
            gI = div_f(dot_f(dx1, r1), dot_f(dx1, dr1))
            gII = div_f(dot_f(r1, dr1), dot_f(dr1, dr1))
            require(F(1) - gI == aI and F(1) - gII == aII, "Exact BB1/BB2 equivalence verified")
            e2_I = vec_add_f(vec_sub_f(e1, vec_scale_f(gI, dx1)), vec_sub_f(r1, vec_scale_f(gI, dr1)))
            e2_II = vec_add_f(vec_sub_f(e1, vec_scale_f(gII, dx1)), vec_sub_f(r1, vec_scale_f(gII, dr1)))
            r2_I = [-q_val * e2_I[0], -e2_I[1]]
            r2_II = [-q_val * e2_II[0], -e2_II[1]]
            f2_I = sq_f(e2_I[0]) + kap * sq_f(e2_I[1])
            f2_II = sq_f(e2_II[0]) + kap * sq_f(e2_II[1])
            require(dot_f(e2_I, e2_I) < dot_f(e2_II, e2_II), "Type-I beats Type-II in Euclidean error")
            require(dot_f(r2_I, r2_I) < dot_f(r2_II, r2_II), "Type-I beats Type-II in residual norm")
            require(f2_I < f2_II, "Type-I beats Type-II in objective gap")

    a_r, L_r = F(1, 5), F(9, 5)
    e0_r = [F(20), F(5, 9)]
    r0_r = [-a_r * e0_r[0], -L_r * e0_r[1]]
    require(r0_r == [F(-4), F(-1)], "r0 == (-4, -1)")
    e1_r = [(F(1) - a_r) * e0_r[0], (F(1) - L_r) * e0_r[1]]
    r1_r = [-a_r * e1_r[0], -L_r * e1_r[1]]
    dx1_r = vec_sub_f(e1_r, e0_r)
    dr1_r = vec_sub_f(r1_r, r0_r)
    gI_r = div_f(dot_f(dx1_r, r1_r), dot_f(dx1_r, dr1_r))
    gII_r = div_f(dot_f(r1_r, dr1_r), dot_f(dr1_r, dr1_r))
    rbar_I_r = vec_sub_f(r1_r, vec_scale_f(gI_r, dr1_r))
    rbar_II_r = vec_sub_f(r1_r, vec_scale_f(gII_r, dr1_r))
    r2_I_r = [(F(1) - a_r) * rbar_I_r[0], (F(1) - L_r) * rbar_I_r[1]]
    r2_II_r = [(F(1) - a_r) * rbar_II_r[0], (F(1) - L_r) * rbar_II_r[1]]
    n_r0 = dot_f(r0_r, r0_r)
    require(div_f(dot_f(rbar_I_r, rbar_I_r), n_r0) == F(17408, 10625), "Type-I extrapolated residual rebounds > 1")
    require(
        div_f(dot_f(r2_I_r, r2_I_r), n_r0) == F(278528, 265625) and dot_f(r2_I_r, r2_I_r) > n_r0,
        "Type-I full-step residual rebounds > 1",
    )
    require(
        div_f(dot_f(r2_II_r, r2_II_r), n_r0) == F(16384, 41225) and dot_f(r2_II_r, r2_II_r) < n_r0,
        "Type-II strictly contracts on the same witness",
    )


# ============================================================================
# Section 4: Theorem 4 — C^{1,1} F_{mu,L}(R) Obstructions & Safeguarding
# ============================================================================

def eval_c11_f(x, mu, L):
    """Evaluate globally C^{1,1} strongly convex even objective (f(x), f'(x))."""
    if x > F(1):
        fp = L + mu * (x - F(1))
        fv = div_f(L, F(2)) + L * (x - F(1)) + div_f(mu * sq_f(x - F(1)), F(2))
        return (fv, fp)
    if x < F(-1):
        fp = -L + mu * (x + F(1))
        fv = div_f(L, F(2)) - L * (x + F(1)) + div_f(mu * sq_f(x + F(1)), F(2))
        return (fv, fp)
    return (div_f(L * sq_f(x), F(2)), L * x)


def verify_theorem_4():
    COUNTS.section("4_theorem4_c11_obstructions_and_safeguarding")

    # 4(a) Exact 1D fixed-pair damping-beta & eta invariance and THG F_{mu,L} interpolation
    for kap_i in [6, 9]:
        mu, L = F(1), F(kap_i)
        samples = [F(-9), F(-5), F(-2), F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(2), F(5), F(9)]
        pts = []
        for xv in samples:
            fv, gv = eval_c11_f(xv, mu, L)
            pts.append(([xv], [gv], fv))
        n_pairs = check_thg_rational(pts, mu, L)
        require(n_pairs == 110, "THG F_{mu,L} interpolation verified on all 110 ordered pairs")

    mu6, L6 = F(1), F(6)
    x0_inv, x1_inv = F(5, 2), F(5, 4)
    _, g0_inv = eval_c11_f(x0_inv, mu6, L6)
    _, g1_inv = eval_c11_f(x1_inv, mu6, L6)
    for eta_v in [F(1, 12), F(1, 6), F(2, 7)]:
        for beta in [F(1, 4), F(1, 2), F(1), F(3, 2), F(7, 4)]:
            r0 = -eta_v * g0_inv
            r1 = -eta_v * g1_inv
            gam = div_f(r1, r1 - r0)
            xbar = x1_inv - gam * (x1_inv - x0_inv)
            rbar = r1 - gam * (r1 - r0)
            require(rbar == F(0), "1D bar_r_k == 0 identically")
            x2_b = xbar + beta * rbar
            require(x2_b == F(-5), "Fixed-pair 1D AA(1) strictly invariant to beta and eta")

    # 4(b) Exact Q(sqrt(5)) certification of kappa_c = 3 + sqrt(5) = 2*phi^2,
    # q_c = (3 + 2*sqrt(5))/11, attracting period-4 cycle (A, B, -A, -B), T'(B) = -phi^{-2},
    # 4-step multiplier T'(B)^2 = phi^{-4}, and periodic-orbit jump ratios == phi!
    phi = QQuad(F(1, 2), F(1, 2), 5)
    phi2 = phi * phi
    phi4 = phi2 * phi2
    kap_c = QQuad(F(3), F(1), 5)
    require(kap_c == phi2 * F(2), "kappa_c == 3 + sqrt(5) == 2*phi^2")
    q_c = (kap_c - F(1)).div(kap_c + F(1))
    require(q_c == QQuad(F(3, 11), F(2, 11), 5), "At eta=2/(L+mu), kappa_c gives exact q_c = (3+2*sqrt(5))/11")
    rho_1L = QQuad(F(1), F(0), 5) - QQuad(F(1), F(0), 5).div(kap_c)
    require(rho_1L == QQuad(F(1, 4), F(1, 4), 5), "At eta=1/L, kappa_c gives monotone factor (1+sqrt(5))/4")

    for A_q in (QQuad(F(5), F(0), 5), kap_c - F(1)):
        B_q = A_q * QQuad(F(-2), F(1), 5)
        require(B_q >= F(1), "B >= 1 on outer affine branch")
        require(B_q * phi * phi * phi == A_q, "Exact amplitude ratio B/A == phi^{-3}")
        fp_A = A_q * F(2)
        fp_B = A_q + B_q
        fp_mA = -fp_A
        fp_mB = -fp_B
        gam_1 = fp_B.div(fp_B - fp_A)
        x_next_1 = B_q - gam_1 * (B_q - A_q)
        require(x_next_1 == -A_q, "Cycle step (A, B) -> -A exact in Q(sqrt(5))")
        require(gam_1 == -phi, "Exact periodic-orbit jump-step weight gamma == -phi")
        require(fp_A.div(fp_B) == phi, "Exact periodic-orbit jump-step residual rebound == phi")
        gam_2 = fp_mA.div(fp_mA - fp_B)
        x_next_2 = (-A_q) - gam_2 * ((-A_q) - B_q)
        require(x_next_2 == -B_q, "Cycle step (B, -A) -> -B exact in Q(sqrt(5))")
        require(gam_2 * phi == F(1), "Contracting-step weight gamma == phi^{-1}")
        gam_3 = fp_mB.div(fp_mB - fp_mA)
        x_next_3 = (-B_q) - gam_3 * ((-B_q) - (-A_q))
        require(x_next_3 == A_q, "Cycle step (-A, -B) -> A exact in Q(sqrt(5))")
        gam_4 = fp_A.div(fp_A - fp_mB)
        x_next_4 = A_q - gam_4 * (A_q - (-B_q))
        require(x_next_4 == B_q, "Cycle step (-B, A) -> B exact in Q(sqrt(5))")
        denom_t = A_q * F(3) + B_q
        t_prime = (-(A_q * A_q * F(4))).div(denom_t * denom_t)
        require(t_prime == QQuad(F(-3, 2), F(1, 2), 5), "Exact 2-step multiplier T'(B) == -(3-sqrt(5))/2")
        require(t_prime * phi2 == F(-1), "Exact T'(B) == -phi^{-2}")
        require((t_prime * t_prime) * phi4 == F(1), "Exact 4-step return multiplier T'(B)^2 == phi^{-4}")

    # Verify exact algebraic trapping numerator 2*A*(A^2 - 4*A - 1) and contraction |T'(b)| < 4/9!
    def T_map(b, A):
        return div_f(A * (A - b), F(3) * A + b)

    # Symbolic polynomial identity for numerator of T(T(1)) - 1:
    # (A^2 - 3A)(3A + 1) - (A + 1)*A*(A - 1) == 2*A*(A^2 - 4A - 1)
    p_trap_lhs = poly_sub(
        poly_mul([F(0), F(-3), F(1)], [F(1), F(3)]),
        poly_mul(poly_mul([F(1), F(1)], [F(0), F(1)]), [F(-1), F(1)]),
    )
    p_trap_rhs = poly_mul([F(0), F(2)], [F(-1), F(-4), F(1)])
    require(p_trap_lhs == p_trap_rhs, "Exact symbolic polynomial identity: T(T(1)) - 1 numerator == 2A(A^2 - 4A - 1)")

    for kap_i, eta_t, x0_t in [
        (6, F(1, 6), F(5, 2)),
        (6, F(2, 7), F(15, 4)),
        (9, F(1, 9), F(3)),
        (12, F(1, 12), F(4)),
    ]:
        mu_t, L_t = F(1), F(kap_i)
        A_t = L_t - mu_t
        t1 = T_map(F(1), A_t)
        tt1 = T_map(t1, A_t)
        expected_tt1_m1 = div_f(F(2) * A_t * (sq_f(A_t) - F(4) * A_t - F(1)), (F(3) * A_t + F(1)) * (F(3) * A_t + t1))
        require(tt1 - F(1) == expected_tt1_m1 and tt1 > F(1), "Exact T(T(1)) - 1 == 2A(A^2-4A-1)/((3A+1)(3A+T(1))) > 0")
        require(F(1) < tt1 and tt1 < t1 and t1 < A_t, "Trapping interval [T(T(1)), T(1)] strictly inside (1, A)")
        require(T_map(tt1, A_t) <= t1 and T_map(t1, A_t) >= tt1, "T maps I(kappa) into itself")
        for b_chk in (tt1, div_f(tt1 + t1, F(2)), t1):
            abs_tp = div_f(F(4) * sq_f(A_t), sq_f(F(3) * A_t + b_chk))
            require(abs_tp < F(4, 9), "Strict contraction |T'(b)| < 4/9 on I(kappa)")
        xs = [x0_t]
        _, g0 = eval_c11_f(x0_t, mu_t, L_t)
        x1 = x0_t - eta_t * g0
        xs.append(x1)
        require(tt1 <= x1 and x1 <= t1, "Clean Picard step x_1 lands directly inside trapping interval I(kappa)")
        for k in range(1, 15):
            _, gp = eval_c11_f(xs[k - 1], mu_t, L_t)
            _, gc = eval_c11_f(xs[k], mu_t, L_t)
            gam = div_f(gc, gc - gp)
            xs.append(xs[k] - gam * (xs[k] - xs[k - 1]))
        for j in range(1, 7):
            require(abs_f(xs[2 * j]) == A_t, "Even iterate stays exactly at +-A")
            require(tt1 <= abs_f(xs[2 * j + 1]) and abs_f(xs[2 * j + 1]) <= t1, "Odd iterate stays inside I(kappa)")
        if kap_i == 6 and eta_t == F(1, 6) and x0_t == F(5, 2):
            require(xs[8] == F(5) and xs[9] == F(13, 11), "Basin pair (5, 13/11) equals (x_8, x_9) of the 5/2 trajectory")

    # 4(c) Distinct periodic-orbit threshold (phi) vs incoming-trajectory thresholds
    def run_safeguarded_res(x_init_pair, tau, steps):
        xs = [x_init_pair[0], x_init_pair[1]]
        fb = 0
        for k in range(1, steps):
            _, gp = eval_c11_f(xs[k - 1], F(1), F(6))
            _, gc = eval_c11_f(xs[k], F(1), F(6))
            if gc == F(0):
                xs.append(xs[k])
                continue
            if gc == gp:
                xs.append(xs[k] - F(1, 6) * gc)
                fb += 1
                continue
            gam = div_f(gc, gc - gp)
            xc = xs[k] - gam * (xs[k] - xs[k - 1])
            _, g_cand = eval_c11_f(xc, F(1), F(6))
            if isinstance(tau, QQuad):
                cond_fb = QQuad(abs_f(g_cand), F(0), 5) > tau * abs_f(gc)
            else:
                cond_fb = abs_f(g_cand) > tau * abs_f(gc)
            if cond_fb:
                xs.append(xs[k] - F(1, 6) * gc)
                fb += 1
            else:
                xs.append(xc)
        return (xs, fb)

    def run_safeguarded_weight(x_init_pair, Gamma, steps):
        xs = [x_init_pair[0], x_init_pair[1]]
        fb = 0
        for k in range(1, steps):
            _, gp = eval_c11_f(xs[k - 1], F(1), F(6))
            _, gc = eval_c11_f(xs[k], F(1), F(6))
            if gc == F(0):
                xs.append(xs[k])
                continue
            if gc == gp:
                xs.append(xs[k] - F(1, 6) * gc)
                fb += 1
                continue
            gam = div_f(gc, gc - gp)
            if isinstance(Gamma, QQuad):
                cond_fb = QQuad(abs_f(gam), F(0), 5) > Gamma
            else:
                cond_fb = abs_f(gam) > Gamma
            if cond_fb:
                xs.append(xs[k] - F(1, 6) * gc)
                fb += 1
            else:
                xs.append(xs[k] - gam * (xs[k] - xs[k - 1]))
        return (xs, fb)

    # Universal post-fallback termination proof across ALL thresholds < incoming max:
    # From each possible first-rejection iterate x_k in {5/4, -15/13, 13/11}, verify
    # Picard lands strictly in (-1, 1) and secant from (x_k, G(x_k)) also lands strictly in (-1, 1),
    # whence both Picard and secant hit exact 0 on the next step!
    for xk_pf, exp_xk1, exp_xk2 in (
        (F(5, 4), F(5, 24), F(-5, 96)),
        (F(-15, 13), F(-5, 39), F(5, 273)),
        (F(13, 11), F(5, 33), F(-25, 957)),
    ):
        _, g_k = eval_c11_f(xk_pf, F(1), F(6))
        xk1_pf = xk_pf - F(1, 6) * g_k
        require(xk1_pf == exp_xk1 and abs_f(xk1_pf) < F(1), "Picard fallback lands strictly in (-1, 1)")
        _, g_k1 = eval_c11_f(xk1_pf, F(1), F(6))
        require(xk1_pf - F(1, 6) * g_k1 == F(0), "Picard from (-1, 1) hits exact 0")
        xk2_sec = xk1_pf - div_f(g_k1 * (xk1_pf - xk_pf), g_k1 - g_k)
        require(xk2_sec == exp_xk2 and abs_f(xk2_sec) < F(1), "Post-fallback secant candidate lands strictly in (-1, 1)")
        _, g_k2 = eval_c11_f(xk2_sec, F(1), F(6))
        require(xk2_sec - F(1, 6) * g_k2 == F(0), "Picard from x_{k+2} hits exact 0")
        xk3_sec = xk2_sec - div_f(g_k2 * (xk2_sec - xk1_pf), g_k2 - g_k1)
        require(xk3_sec == F(0), "Secant from two iterates in (-1, 1) hits exact 0")

    # Incoming clean Picard start (5/2, 5/4): exact residual threshold is 13/8 > phi!
    # At tau = phi and at tau = 81/50 in (phi, 13/8): fallback triggers at step 3 and reaches exact 0!
    for tau_brk in [F(1), F(3, 2), F(8, 5), phi, F(81, 50)]:
        xs_s, fb_s = run_safeguarded_res((F(5, 2), F(5, 4)), tau_brk, 18)
        require(fb_s >= 1 and xs_s[-1] == F(0), "Incoming residual safeguard tau < 13/8 breaks to exact 0")
    for tau_trap in [F(13, 8), F(5, 3), F(2)]:
        xs_s, fb_s = run_safeguarded_res((F(5, 2), F(5, 4)), tau_trap, 18)
        require(fb_s == 0 and abs_f(xs_s[18]) == F(5), "Incoming residual safeguard tau >= 13/8 remains trapped at +-5")

    # Incoming weight safeguard from (5/2, 5/4): step 1 has |gamma_1| == 5, so Gamma = 2 rejects step 1 immediately!
    xs_w52, fb_w52 = run_safeguarded_weight((F(5, 2), F(5, 4)), F(2), 18)
    require(fb_w52 >= 1 and xs_w52[-1] == F(0), "From (5/2, 5/4), weight safeguard Gamma = 2 rejects step 1 (|gamma_1| = 5)")

    # Basin-pair start (5, 13/11) == (x_8, x_9): exact incoming weight threshold is 34/21 > phi!
    for gam_brk in [F(1), F(3, 2), F(8, 5), phi]:
        xs_w, fb_w = run_safeguarded_weight((F(5), F(13, 11)), gam_brk, 18)
        require(fb_w >= 1 and xs_w[-1] == F(0), "From (5, 13/11), weight safeguard Gamma < 34/21 breaks to exact 0")
    for gam_trap in [F(34, 21), F(5, 3), F(2)]:
        xs_w, fb_w = run_safeguarded_weight((F(5), F(13, 11)), gam_trap, 18)
        require(fb_w == 0 and abs_f(xs_w[18]) == F(5), "From (5, 13/11), weight safeguard Gamma >= 34/21 stays trapped")


# ============================================================================
# Section 5: Theorem 5 — Exact Finite-Step Separations
# ============================================================================

def run_aa_m_linear(M, x0, m, beta, steps):
    xs = [list(x0)]
    rs = [vec_sub_f(mat_vec_f(M, x0), x0)]
    x1 = mat_vec_f(M, x0)
    xs.append(x1)
    rs.append(vec_sub_f(mat_vec_f(M, x1), x1))
    rbars = [rs[0]]
    for k in range(1, steps):
        mk = m if m < k else k
        dxs = [vec_sub_f(xs[k - j], xs[k - j - 1]) for j in range(mk)]
        drs = [vec_sub_f(rs[k - j], rs[k - j - 1]) for j in range(mk)]
        gam = solve_ls_f(drs, rs[k])
        xbar = list(xs[k])
        rbar = list(rs[k])
        for j in range(mk):
            xbar = vec_sub_f(xbar, vec_scale_f(gam[j], dxs[j]))
            rbar = vec_sub_f(rbar, vec_scale_f(gam[j], drs[j]))
        rbars.append(rbar)
        xnext = vec_add_f(xbar, vec_scale_f(beta, rbar))
        xs.append(xnext)
        rs.append(vec_sub_f(mat_vec_f(M, xnext), xnext))
    return (xs, rs, rbars)


def gmres_residual_k(M, r0, k):
    """Exact minimal residual min_{p in P_k, p(0)=1} ||p(I - M) r0||^2 in Krylov subspace."""
    d = len(r0)
    B_mat = [[(F(1) if i == j else F(0)) - M[i][j] for j in range(d)] for i in range(d)]
    cols = []
    cur = list(r0)
    for _ in range(k):
        cur = mat_vec_f(B_mat, cur)
        cols.append(cur)
    coeffs = solve_ls_f(cols, r0)
    r_gmres = list(r0)
    for j in range(k):
        r_gmres = vec_sub_f(r_gmres, vec_scale_f(coeffs[j], cols[j]))
    return r_gmres


def verify_theorem_5():
    COUNTS.section("5_theorem5_four_way_separations")

    # 5(a) Exact finite-step termination of AA(2) at k = 3 vs non-terminating root-linear decay of GD, HB, NAG
    M2 = [[F(3, 5), F(0)], [F(0), F(-3, 5)]]
    x0_2 = [F(1), F(1)]
    xs_aa2, rs_aa2, rbars_aa2 = run_aa_m_linear(M2, x0_2, 2, F(1), 3)
    require(xs_aa2[3] == [F(0), F(0)] and rs_aa2[3] == [F(0), F(0)], "AA(2) hits exact 0 at k = 3 on 2D quadratic")

    x_gd = list(x0_2)
    for _ in range(3):
        x_gd = mat_vec_f(M2, x_gd)
    require(dot_f(x_gd, x_gd) == F(1458, 15625) and dot_f(x_gd, x_gd) > F(0), "GD strictly non-zero at k = 3")

    A2_d = [F(1), F(4)]
    xhb = [list(x0_2), [x0_2[i] - F(4, 9) * A2_d[i] * x0_2[i] for i in range(2)]]
    xnag = [list(x0_2), [x0_2[i] - F(1, 4) * A2_d[i] * x0_2[i] for i in range(2)]]
    for k in range(1, 6):
        xhb.append([
            xhb[k][i] - F(4, 9) * A2_d[i] * xhb[k][i] + F(1, 9) * (xhb[k][i] - xhb[k - 1][i])
            for i in range(2)
        ])
        yk = [xnag[k][i] + F(1, 3) * (xnag[k][i] - xnag[k - 1][i]) for i in range(2)]
        xnag.append([yk[i] - F(1, 4) * A2_d[i] * yk[i] for i in range(2)])
    for k in range(1, 7):
        hb_exp = [(F(1) + F(2 * k, 3)) * pow_int_f(F(1, 3), k), (F(1) + F(4 * k, 3)) * pow_int_f(F(-1, 3), k)]
        nag_exp = [(F(1) + F(k, 2)) * pow_int_f(F(1, 2), k), F(0)]
        require(xhb[k] == hb_exp and dot_f(xhb[k], xhb[k]) > F(0), "Exact HB closed-form coordinate formula at k=" + str(k))
        require(xnag[k] == nag_exp and dot_f(xnag[k], xnag[k]) > F(0), "Exact NAG closed-form coordinate formula at k=" + str(k))

    # 5(b) Bidirectional AA(1) vs HB/NAG separation
    A3_d = [F(1), F(4), F(9)]
    M3_1L = [[F(1) - F(1, 9) * A3_d[i] if i == j else F(0) for j in range(3)] for i in range(3)]
    x0_2m = [F(2), F(1), F(0)]
    xa_2m, _, _ = run_aa_m_linear(M3_1L, x0_2m, 1, F(1), 7)
    xh_2m = [list(x0_2m), [x0_2m[i] - F(1, 4) * A3_d[i] * x0_2m[i] for i in range(3)]]
    xn_2m = [list(x0_2m), [x0_2m[i] - F(1, 9) * A3_d[i] * x0_2m[i] for i in range(3)]]
    for k in range(1, 7):
        xh_2m.append([
            xh_2m[k][i] - F(1, 4) * A3_d[i] * xh_2m[k][i] + F(1, 4) * (xh_2m[k][i] - xh_2m[k - 1][i])
            for i in range(3)
        ])
        yk = [xn_2m[k][i] + F(1, 2) * (xn_2m[k][i] - xn_2m[k - 1][i]) for i in range(3)]
        xn_2m.append([yk[i] - F(1, 9) * A3_d[i] * yk[i] for i in range(3)])
    for k in [4, 5, 6, 7]:
        require(dot_f(xa_2m[k], xa_2m[k]) < dot_f(xh_2m[k], xh_2m[k]), "Parameter-free AA(1) beats optimal HB at k=" + str(k))
        require(dot_f(xa_2m[k], xa_2m[k]) < dot_f(xn_2m[k], xn_2m[k]), "Parameter-free AA(1) beats optimal NAG at k=" + str(k))
    require(F(44) * dot_f(xa_2m[5], xa_2m[5]) < dot_f(xh_2m[5], xh_2m[5]), "AA(1) beats optimal HB by > 44x at k = 5")
    require(F(456) * dot_f(xa_2m[5], xa_2m[5]) < dot_f(xn_2m[5], xn_2m[5]), "AA(1) beats optimal NAG by > 456x at k = 5")

    A3_b = [F(1), F(5), F(9)]
    M3_opt = [[F(1) - F(1, 5) * A3_b[i] if i == j else F(0) for j in range(3)] for i in range(3)]
    x0_3m = [F(1), F(1), F(1)]
    xa_3m, _, _ = run_aa_m_linear(M3_opt, x0_3m, 1, F(1), 9)
    xh_3m = [list(x0_3m), [x0_3m[i] - F(1, 4) * A3_b[i] * x0_3m[i] for i in range(3)]]
    for k in range(1, 9):
        xh_3m.append([
            xh_3m[k][i] - F(1, 4) * A3_b[i] * xh_3m[k][i] + F(1, 4) * (xh_3m[k][i] - xh_3m[k - 1][i])
            for i in range(3)
        ])
    for k in [6, 7, 8, 9]:
        require(dot_f(xh_3m[k], xh_3m[k]) < dot_f(xa_3m[k], xa_3m[k]), "Optimal HB beats AA(1) on 3D quadratic at k=" + str(k))

    x0_c = F(3)
    mu9, L9, eta9 = F(1), F(9), F(1, 9)
    xg_c = [x0_c]
    for _ in range(16):
        _, g = eval_c11_f(xg_c[-1], mu9, L9)
        xg_c.append(xg_c[-1] - eta9 * g)
    _, g0_c = eval_c11_f(x0_c, mu9, L9)
    xn_c = [x0_c, x0_c - eta9 * g0_c]
    xh_c = [x0_c, x0_c - eta9 * g0_c]
    xa_c = [x0_c, x0_c - eta9 * g0_c]
    for k in range(1, 16):
        yk = xn_c[k] + F(1, 2) * (xn_c[k] - xn_c[k - 1])
        _, gy = eval_c11_f(yk, mu9, L9)
        xn_c.append(yk - eta9 * gy)
        _, gh = eval_c11_f(xh_c[k], mu9, L9)
        xh_c.append(xh_c[k] - eta9 * gh + F(1, 4) * (xh_c[k] - xh_c[k - 1]))
        _, gp = eval_c11_f(xa_c[k - 1], mu9, L9)
        _, gc = eval_c11_f(xa_c[k], mu9, L9)
        gam = div_f(gc, gc - gp)
        xa_c.append(xa_c[k] - gam * (xa_c[k] - xa_c[k - 1]))
    require(xg_c[2] != F(0) and xg_c[3] == F(0) and xg_c[16] == F(0), "GD first hits exact 0 at k = 3 on f_{1,9}")
    require(xn_c[2] != F(0) and xn_c[3] == F(0) and xn_c[16] == F(0), "Optimal NAG first hits exact 0 at k = 3 on f_{1,9}")
    require(abs_f(xh_c[14]) < F(1, 10000) and abs_f(xh_c[16]) < F(1, 10000), "HB already below 1e-4 at k = 14 on f_{1,9}")
    require(xa_c[14] == F(-8) and xa_c[16] == F(8), "AA(1) stays trapped forever at +-8 on f_{1,9}")

    # 5(c).1 Exact rational certification of Walker-Ni AA(k) == GMRES(k) equivalence
    r0_m2 = vec_sub_f(mat_vec_f(M2, x0_2), x0_2)
    for k_step in [1, 2]:
        r_gm = gmres_residual_k(M2, r0_m2, k_step)
        require(rbars_aa2[k_step] == r_gm, "Walker-Ni exact identity bar_r_k == r_k^{GMRES} on M2")
        require(rs_aa2[k_step + 1] == mat_vec_f(M2, r_gm), "Walker-Ni exact identity r_{k+1}^{AA} == M r_k^{GMRES} on M2")

    # 5(c).2 Exact gamma_1 = 0 skipped-acceleration witness on M = diag(1/4, -1/2), x0 = (4, 1)
    M_st = [[F(1, 4), F(0)], [F(0), F(-1, 2)]]
    x0_st = [F(4), F(1)]
    xs_st1, rs_st1, _ = run_aa_m_linear(M_st, x0_st, 1, F(1), 3)
    xs_st2, rs_st2, _ = run_aa_m_linear(M_st, x0_st, 2, F(1), 3)
    dr1_st = vec_sub_f(rs_st1[1], rs_st1[0])
    require(dot_f(rs_st1[1], dr1_st) == F(0), "Exact skipped-acceleration <r_1, dr_1> == 0")
    require(xs_st1[2] == mat_vec_f(M_st, xs_st1[1]), "AA(1) collapses to plain Picard step at k = 1")
    require(dot_f(rs_st1[3], rs_st1[3]) > F(0) and xs_st2[3] == [F(0), F(0)], "AA(2)/GMRES hits exact 0 at k=3 while AA(1) > 0")

    # 5(c).3 Exact symbolic polynomial proof of the closed-form Theta((1 - rho)^{-2}) limit == 3/2 on M_rho = rho P_3!
    # Symbolic polynomials in rho for n_rho = (1, -2*rho, rho^2) x (rho^3, rho, -2*rho^2):
    # n_rho = [3*rho^3, rho^2*(2 + rho^3), rho*(1 + 2*rho^3)]
    n0 = [F(0), F(0), F(0), F(3)]
    n1 = [F(0), F(0), F(2), F(0), F(0), F(1)]
    n2 = [F(0), F(1), F(0), F(0), F(2)]
    r0_p = [[F(-1)], [F(0), F(1)], [F(0)]]
    dot_nr0 = poly_add(poly_add(poly_mul(n0, r0_p[0]), poly_mul(n1, r0_p[1])), poly_mul(n2, r0_p[2]))
    expected_dot = [F(0), F(0), F(0), F(-1), F(0), F(0), F(1)]  # -rho^3*(1 - rho^3)
    require(dot_nr0 == expected_dot, "Exact symbolic polynomial <n_rho, r_0> == -rho^3*(1 - rho^3)")
    norm_n_sq = poly_add(poly_add(poly_mul(n0, n0), poly_mul(n1, n1)), poly_mul(n2, n2))
    den_poly = [F(1), F(0), F(4), F(4), F(9), F(4), F(4), F(0), F(1)]
    expected_norm_n_sq = poly_mul([F(0), F(0), F(1)], den_poly)
    require(norm_n_sq == expected_norm_n_sq, "Exact symbolic polynomial ||n_rho||^2 == rho^2 * (1 + 4r^2 + ... + r^8)")
    # Exact symbolic limit at rho = 1:
    # (1 - rho^3)/(1 - rho) = 1 + rho + rho^2 -> 3, den_poly(1) == 27 => lim ||r_3^{AA(2)}||^2 / (1-rho)^2 = 9/27 = 1/3
    q_factor = [F(1), F(1), F(1)]
    require(poly_mul([F(1), F(-1)], q_factor) == [F(1), F(0), F(0), F(-1)], "Exact factorization 1 - rho^3 == (1-rho)(1+rho+rho^2)")
    aa2_lim_coeff = div_f(sq_f(poly_eval(q_factor, F(1))), poly_eval(den_poly, F(1)))
    require(aa2_lim_coeff == F(1, 3), "Exact symbolic limit lim ||r_3^{AA(2)}||^2 / (1-rho)^2 == 1/3")
    # For AA(1) at rho = 1: D_1(1) = 6, r_1(1) = (0,-1,1), r_2(1) = (1/2,-1/2,0), dr_2(1) = (1/2,1/2,-1),
    # <r_2(1), dr_2(1)> = 0, ||dr_2(1)||^2 = 3/2 != 0 => lim ||r_3^{AA(1)}||^2 == ||r_2(1)||^2 == 1/2!
    r1_at1 = [F(0), F(-1), F(1)]
    r2_at1 = [F(1, 2), F(-1, 2), F(0)]
    dr2_at1 = vec_sub_f(r2_at1, r1_at1)
    require(dot_f(r2_at1, dr2_at1) == F(0) and dot_f(dr2_at1, dr2_at1) == F(3, 2), "Exact AA(1) denominator != 0 and gamma_2 -> 0 at rho = 1")
    aa1_lim_val = dot_f(r2_at1, r2_at1)
    require(aa1_lim_val == F(1, 2), "Exact symbolic limit lim ||r_3^{AA(1)}||^2 == 1/2")
    require(div_f(aa1_lim_val, aa2_lim_coeff) == F(3, 2), "Exact symbolic limit lim (1-rho)^2 * ||r_3^{AA(1)}||^2 / ||r_3^{AA(2)}||^2 == 3/2")

    # Rational trajectory verification across sample rho values
    for rho in [F(1, 2), F(4, 5), F(9, 10), F(99, 100), F(999, 1000)]:
        M_c = [
            [F(0), F(0), rho],
            [rho, F(0), F(0)],
            [F(0), rho, F(0)],
        ]
        x0_c3 = [F(1), F(0), F(0)]
        _, rs_c1, _ = run_aa_m_linear(M_c, x0_c3, 1, F(1), 4)
        _, rs_c2, rbars_c2 = run_aa_m_linear(M_c, x0_c3, 2, F(1), 4)
        xs_c3, rs_c3, _ = run_aa_m_linear(M_c, x0_c3, 3, F(1), 4)

        r0_c3 = vec_sub_f(mat_vec_f(M_c, x0_c3), x0_c3)
        require(rbars_c2[2] == gmres_residual_k(M_c, r0_c3, 2), "Walker-Ni exact identity on non-symmetric M_rho")
        require(xs_c3[4] == [F(0), F(0), F(0)] and rs_c3[4] == [F(0), F(0), F(0)], "AA(3)/GMRES(3) terminates at k = 4")

        exact_aa2_r3 = div_f(pow_int_f(rho, 6) * sq_f(F(1) - pow_int_f(rho, 3)), poly_eval(den_poly, rho))
        obs_aa2_r3 = dot_f(rs_c2[3], rs_c2[3])
        obs_aa1_r3 = dot_f(rs_c1[3], rs_c1[3])
        require(obs_aa2_r3 == exact_aa2_r3, "Exact closed-form rational law for ||r_3^{AA(2)}||^2 on M_rho")
        ratio_c = div_f(obs_aa1_r3, obs_aa2_r3)
        require(ratio_c > F(1), "AA(2)/GMRES strictly beats AA(1) on M_rho")
        if rho == F(99, 100):
            require(ratio_c > F(14700), "At rho=99/100, ratio exceeds 14,700x")


# ============================================================================
# Section 6: Fail-Closed Negative Controls & Strict Section-Count Enforcement
# ============================================================================

def check_section_counts(observed, expected):
    if not isinstance(observed, dict) or not isinstance(expected, dict):
        raise TypeError("check_section_counts requires dict inputs")
    for label, d in (("observed", observed), ("expected", expected)):
        for k, v in d.items():
            if type(k) is not str or type(v) is not int or v < 0:
                raise TypeError("Non-int/negative count in " + label + " for key " + repr(k))
    if observed != expected:
        raise ValueError(
            "Section count mismatch: got "
            + str(observed)
            + " vs expected "
            + str(expected)
        )


def verify_negative_controls(pa_data):
    COUNTS.section("6_negative_controls")

    # 1. Hardened AST scanner negative controls (rebound json, getattr, json.load, __import__, shadowed params/locals/outer defs)
    ast_probes = (
        ('import json\nj = json\nj.loads("0.25", parse_float=None)\n', "rebound json"),
        ('import json\ngetattr(json, "loads")("0.25")\n', "getattr(json, loads)"),
        ('import json\njson.load(None, parse_float=None)\n', "json.load"),
        ('__import__("builtins").__dict__["float"]("0.25")\n', "__import__ builtins float"),
        ('import json as j\n', "aliased json import"),
    )
    for src_probe, lbl in ast_probes:
        ok_p, _ = scan_source_ast(src_probe)
        require(not ok_p, "Negative control: AST scanner rejects " + lbl)

    for pname in ("json", "reject_float", "reject_const", "reject_dups", "strict_json_load"):
        ok_p1, r_p1 = scan_source_ast("def f(" + pname + "):\n    return " + pname + "\n")
        require((not ok_p1) and ("Shadowed parameter name: " + pname in r_p1), "AST rejects shadowed param " + pname)
        ok_p2, r_p2 = scan_source_ast("def f():\n    " + pname + " = 1\n    return " + pname + "\n")
        require((not ok_p2) and ("Rebinding protected name: " + pname in r_p2), "AST rejects local shadowing " + pname)
        if pname != "strict_json_load":
            ok_p3, r_p3 = scan_source_ast("def " + pname + "(x):\n    return x\n")
            require(not ok_p3, "AST rejects outer def shadowing " + pname)
        else:
            ok_p3, r_p3 = scan_source_ast("def outer():\n    def strict_json_load(x):\n        return x\n")
            require((not ok_p3) and ("Nested redefinition of strict_json_load" in r_p3), "AST rejects nested strict_json_load")

    dup_hook_src = (
        "import json\n"
        "def strict_json_load(s):\n"
        "    def reject_float(x):\n        raise ValueError(x)\n"
        "    def reject_float(x):\n        return x\n"
        "    def reject_const(x):\n        raise ValueError(x)\n"
        "    def reject_dups(p):\n        return dict(p)\n"
        "    return json.loads(s, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dups)\n"
    )
    ok_dh, r_dh = scan_source_ast(dup_hook_src)
    require((not ok_dh) and ("Duplicate hook definition inside strict_json_load: reject_float" in r_dh),
            "Negative control: AST scanner rejects duplicate reject_float hook inside strict_json_load")

    # 2. Pivoted ldlt_certify_psd rejects ragged, indefinite, & true zero-pivot nonzero-offdiag [[0,1],[1,0]]
    rej_rag = False
    try:
        ldlt_certify_psd([[F(1), F(0)], []])
    except ValueError:
        rej_rag = True
    require(rej_rag, "Negative control: LDL^T rejects ragged matrix [[1, 0], []]")

    ok_ind, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not ok_ind, "Negative control: LDL^T rejects indefinite matrix")

    ok_zp0, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not ok_zp0, "Negative control: LDL^T rejects true zero-pivot offdiag [[0, 1], [1, 0]]")

    ok_zp1, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(1)]])
    require(not ok_zp1, "Negative control: LDL^T rejects [[0, 1], [1, 1]]")

    ok_perm, _, D_perm, perm_out = ldlt_certify_psd([[F(0), F(0)], [F(0), F(5)]])
    require(ok_perm and D_perm == [F(5), F(0)] and perm_out == [1, 0], "Pivoted LDL^T handles leading zero diagonal")

    # 3. solve_ls_f rejects rank-deficient input explicitly
    rej_ls = False
    try:
        solve_ls_f([[F(1)], [F(1)]], [F(1)])
    except ValueError:
        rej_ls = True
    require(rej_ls, "Negative control: solve_ls_f rejects rank-deficient columns [[1], [1]]")

    # 4. False tightened PEP bound fails LDL^T
    tau_f = F(1) + F(1, 16)
    M_false = [
        [F(9, 2), div_f(-tau_f * F(16), F(2))],
        [div_f(-tau_f * F(16), F(2)), tau_f * F(16) - F(1)],
    ]
    ok_mf, _, _, _ = ldlt_certify_psd(M_false)
    require(not ok_mf, "Negative control: false tightened PEP distance bound fails LDL^T")

    # 5. Depth-1,500 nested JSON handled iteratively without RecursionError
    deep_clean = {"leaf": 1}
    deep_bad = {"quote": "forbidden"}
    for _ in range(1500):
        deep_clean = {"n": [deep_clean]}
        deep_bad = {"n": [deep_bad]}
    require(not contains_forbidden_key(deep_clean, "quote"), "Iterative key check handles depth-1500 clean JSON")
    require(contains_forbidden_key(deep_bad, "quote"), "Iterative key check catches depth-1500 forbidden quote")

    # 6. strict_json_load rejects float, NaN, and duplicate key
    for bad_json, lbl in [('{"x": 1.5}', "float"), ('{"x": NaN}', "NaN"), ('{"x": 1, "x": 2}', "duplicate key")]:
        rej = False
        try:
            strict_json_load(bad_json)
        except ValueError:
            rej = True
        require(rej, "Negative control: strict_json_load rejects " + lbl)

    # 7. require(False) fails closed
    rej_req = False
    try:
        require(False, "intentional negative control failure")
    except ValueError:
        rej_req = True
    require(rej_req, "Negative control: require(False) raises ValueError")

    # 8. Hardened URL, identifier, dedup, allowed-fields, & HTTP-200 schema negative controls
    def copy_pa():
        return deep_copy_json(pa_data)

    bad_urls = (
        "https://",
        "https:///",
        "http://arxiv.org/abs/2612.02735v1",
        "https://user@arxiv.org/abs/2612.02735v1",
        "https://arxiv.org:99999/abs/2612.02735v1",
        "https://arxiv.org:" + ("9" * 5000) + "/abs/2612.02735v1",
        "https://arxiv.org:/abs/2612.02735v1",
        "https://arxiv.org/abs/2612.02735v1#x#y",
        "https://arxiv.org/abs/<x>",
        "https://arxiv.org/abs/[x]",
        "https://arxiv.org/abs/{x}",
        "https://arxiv.org/abs/%ZZ",
        "https://arxiv.org/abs/\u00e9",
        "https://example..com/paper",
        "https://-bad.example/paper",
    )
    for bu in bad_urls:
        d_b = copy_pa()
        d_b["evidence"][0]["url"] = bu
        ok_u, _ = validate_prior_art_schema(d_b)
        require(not ok_u, "Negative control: schema rejects bad URL " + repr(bu[:60]))

    # Invalid http_status (99, 404, 600, True) in evidence and pedigree_verification
    for bad_st in (99, 404, 600, True):
        d_s1 = copy_pa()
        d_s1["evidence"][0]["http_status"] = bad_st
        require(not validate_prior_art_schema(d_s1)[0], "Negative control: rejects bad evidence http_status=" + str(bad_st))
        d_s2 = copy_pa()
        first_ped = next(iter(d_s2["pedigree_verification"]))
        d_s2["pedigree_verification"][first_ped]["http_status"] = bad_st
        require(not validate_prior_art_schema(d_s2)[0], "Negative control: rejects bad pedigree http_status=" + str(bad_st))

    # Malformed DOI, malformed arXiv ID, and /abs/ + /pdf/ URL-to-ID mismatches
    d_bdoi = copy_pa()
    d_bdoi["primary_sources"][0]["doi"] = "invalid doi"
    require(not validate_prior_art_schema(d_bdoi)[0], "Negative control: rejects malformed DOI")

    d_barx = copy_pa()
    d_barx["primary_sources"][7]["arxiv_id"] = "invalid arxiv id"
    require(not validate_prior_art_schema(d_barx)[0], "Negative control: rejects malformed arXiv ID")

    require(
        _url_matches_arxiv_id("https://arxiv.org/pdf/2612.02735v1.pdf", "2612.02735v1"),
        "Positive control: /pdf/ arXiv URL matches matching arXiv ID",
    )
    require(
        not _url_matches_arxiv_id("https://arxiv.org/pdf/1910.08590v2.pdf", "2612.02735v1"),
        "Negative control: /pdf/ arXiv URL mismatch rejected",
    )
    require(
        not _url_matches_arxiv_id("https://arxiv.org/pdf/2202.05295v2.pdf", "2202.05295v1"),
        "Negative control: /pdf/ arXiv version mismatch (v2 vs v1) rejected",
    )
    require(
        not _url_matches_arxiv_id("https://arxiv.org/abs/2202.05295", "2202.05295v1"),
        "Negative control: unversioned arXiv URL rejected for version-pinned ID",
    )

    d_mm = copy_pa()
    d_mm["primary_sources"][7]["url"] = "https://arxiv.org/pdf/2612.02735v1.pdf"
    require(not validate_prior_art_schema(d_mm)[0], "Negative control: schema rejects /pdf/ URL-to-arXiv-ID mismatch")

    # Duplicate DOI in primary_sources, duplicate arXiv version alias, and canonical URL dedup (uppercase host + :443 + #frag)
    d_ddoi = copy_pa()
    d_ddoi["primary_sources"][1]["doi"] = d_ddoi["primary_sources"][0]["doi"]
    d_ddoi["primary_sources"][1]["url"] = "https://example.org/different-url"
    require(not validate_prior_art_schema(d_ddoi)[0], "Negative control: rejects duplicate DOI in primary_sources")

    d_darx = copy_pa()
    # primary_sources[7] has arxiv_id 1903.08764v1; set primary_sources[8] to 1903.08764v2
    d_darx["primary_sources"][8]["arxiv_id"] = "1903.08764v2"
    require(not validate_prior_art_schema(d_darx)[0], "Negative control: rejects duplicate arXiv version alias in primary_sources")

    d_canon = copy_pa()
    d_canon["evidence"][1]["url"] = "https://ARXIV.ORG:443/abs/2612.02735v1#sec1"
    require(not validate_prior_art_schema(d_canon)[0], "Negative control: rejects duplicate canonical URL (case/port/fragment)")

    # Unknown top-level field rejected
    d_unk = copy_pa()
    d_unk["extra_unknown_key"] = 123
    require(not validate_prior_art_schema(d_unk)[0], "Negative control: rejects unknown top-level key")

    # Duplicate URLs in pedigree_verification, primary_sources, and evidence
    d_dp = copy_pa()
    ped_keys = list(d_dp["pedigree_verification"].keys())
    d_dp["pedigree_verification"][ped_keys[1]]["url"] = d_dp["pedigree_verification"][ped_keys[0]]["url"]
    require(not validate_prior_art_schema(d_dp)[0], "Negative control: rejects duplicate URL in pedigree_verification")

    d_dps = copy_pa()
    d_dps["primary_sources"][1]["url"] = d_dps["primary_sources"][0]["url"]
    require(not validate_prior_art_schema(d_dps)[0], "Negative control: rejects duplicate URL in primary_sources")

    d_dev = copy_pa()
    d_dev["evidence"][1]["url"] = d_dev["evidence"][0]["url"]
    require(not validate_prior_art_schema(d_dev)[0], "Negative control: rejects duplicate URL in evidence")

    # Invalid verdict, unhashable verdict, flag inconsistency, duplicate (title, year), and unknown theorem key
    for bad_v in ("KNOWN", ["PARTIAL_OVERLAP"]):
        d_iv = copy_pa()
        d_iv["verdict"] = bad_v
        require(not validate_prior_art_schema(d_iv)[0], "Negative control: rejects invalid verdict " + repr(bad_v))

    d_inc = copy_pa()
    d_inc["exact_match"] = True
    require(not validate_prior_art_schema(d_inc)[0], "Negative control: rejects inconsistent exact_match flag")

    d_dty = copy_pa()
    d_dty["primary_sources"][1]["title"] = d_dty["primary_sources"][0]["title"].upper()
    d_dty["primary_sources"][1]["year"] = d_dty["primary_sources"][0]["year"]
    require(not validate_prior_art_schema(d_dty)[0], "Negative control: rejects duplicate (title.lower(), year) in primary_sources")

    d_tk = copy_pa()
    d_tk["theorem_novelty"]["Theorem_6_unknown"] = {"classification": "NOVEL", "rationale": "A" * 50}
    require(not validate_prior_art_schema(d_tk)[0], "Negative control: rejects unknown theorem key")

    # QQuad invalid discriminants and THG slope-violation negative controls
    for bad_D in (0, -5, 1, 4, 9):
        rej_d = False
        try:
            _ = QQuad(F(1), F(1), bad_D)
        except ValueError:
            rej_d = True
        require(rej_d, "Negative control: QQuad rejects invalid discriminant D=" + str(bad_D))

    rej_thg = False
    try:
        check_thg_rational([([F(0)], [F(0)], F(0)), ([F(1)], [F(5)], F(5, 2))], F(1), F(3))
    except ValueError:
        rej_thg = True
    require(rej_thg, "Negative control: THG rejects slope 5 > L=3")

    # check_section_counts() tampering & Boolean negative controls
    tampered = dict(EXPECTED_COUNTS)
    tampered["0_ast_hygiene"] = tampered["0_ast_hygiene"] + 1
    rej_cnt = False
    try:
        check_section_counts(tampered, EXPECTED_COUNTS)
    except ValueError:
        rej_cnt = True
    require(rej_cnt, "Negative control: check_section_counts rejects tampered section counts")

    for g_map, e_map, blbl in (
        ({"s": True}, {"s": 1}, "bool True on observed side"),
        ({"s": 1}, {"s": True}, "bool True on expected side"),
    ):
        rej_bool = False
        try:
            check_section_counts(g_map, e_map)
        except TypeError:
            rej_bool = True
        require(rej_bool, "Negative control: check_section_counts rejects " + blbl)


EXPECTED_COUNTS = {
    "0_ast_hygiene": 1,
    "0_prior_art_json": 43,
    "1_theorem1_damped_aa1_pep_frontiers": 295,
    "2_theorem2_rebound_ceilings_and_rna": 291,
    "3_theorem3_type1_vs_type2_bifurcation": 143,
    "4_theorem4_c11_obstructions_and_safeguarding": 390,
    "5_theorem5_four_way_separations": 67,
    "6_negative_controls": 86,
}


def main():
    verify_ast_hygiene()
    pa_data = verify_prior_art_json()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_theorem_5()
    verify_negative_controls(pa_data)

    check_section_counts(COUNTS.sections, EXPECTED_COUNTS)

    print("ALL VERIFICATION CHECKS PASSED.")
    for sec, cnt in COUNTS.sections.items():
        print("  " + sec + ": " + str(cnt) + " exact checks")
    print("  TOTAL: " + str(COUNTS.total()) + " exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
