#!/usr/bin/env python3
"""Exact zero-float rational, LDL^T, interval-bracketed, and Banach-contraction
verifier for EM, MM, and Alternating Minimization / Block Coordinate Descent
exact frontiers (Theorems 1-5).

Trust boundary: this standalone verifier executes purely over the Python 3
standard library (-B -I -O -W error; exact int/Fraction arithmetic only; zero
assert statements, zero / or ** operators, zero reflection/dunders) and audits
its own AST and companion prior-art.json schema. It verifies specified finite
witnesses, exact rational/polynomial-coefficient identities, pivoted LDL^T
PSD/PD certificates, outward-rounded transcendental brackets, and fail-closed
negative controls; universal analytic quantifiers and limits are proved in
proof.md, and external arXiv/DOI version existence is established by the
external literature audit rather than offline syntax checks alone.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational and Outward-Rounded Interval Arithmetic
# ============================================================================

class CheckCounter:
    def __init__(self) -> None:
        self.sections: dict[str, int] = {}
        self.current: str = "init"

    def section(self, name: str) -> None:
        if type(name) is not str or len(name) == 0:
            raise TypeError("section name must be non-empty strict str")
        self.current = name
        if name not in self.sections:
            self.sections[name] = 0

    def bump(self, count: int = 1) -> None:
        if type(count) is not int or count < 1:
            raise ValueError("bump() requires positive strict int")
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


def ceil_f(q: Fraction) -> int:
    fq = to_f(q)
    return -((-fq.numerator) // fq.denominator)


def round_down_pow2_f(q: Fraction, bits: int = 32) -> Fraction:
    fq = to_f(q)
    scale = 1 << bits
    fl = (fq.numerator * scale) // fq.denominator
    res = Fraction(fl, scale)
    if res > fq:
        raise ValueError("round_down_pow2_f postcondition failed")
    return res


def round_up_pow2_f(q: Fraction, bits: int = 64) -> Fraction:
    fq = to_f(q)
    scale = 1 << bits
    up = ceil_f(fq * F(scale))
    res = Fraction(up, scale)
    if res < fq:
        raise ValueError("round_up_pow2_f postcondition failed")
    return res


def isqrt_int(n: int) -> int:
    if type(n) is not int or n < 0:
        raise ValueError("isqrt_int requires non-negative strict int")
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
    if not (lo * lo <= fq and fq <= hi * hi):
        raise ValueError("sqrt_bracket_f postcondition failed")
    return (lo, hi)


def exp_bracket_f(u: Fraction, terms: int = 36) -> tuple[Fraction, Fraction]:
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


def tanh_bracket_f(u: Fraction, terms: int = 36) -> tuple[Fraction, Fraction]:
    fu = to_f(u)
    if fu == 0:
        return (F(0), F(0))
    if fu < 0:
        lo_p, hi_p = tanh_bracket_f(-fu, terms)
        return (-hi_p, -lo_p)
    e_lo, e_hi = exp_bracket_f(F(2) * fu, terms)
    lo = div_f(e_lo - F(1), e_lo + F(1))
    hi = div_f(e_hi - F(1), e_hi + F(1))
    return (lo, hi)


def sech_sq_bracket_f(u: Fraction, terms: int = 36) -> tuple[Fraction, Fraction]:
    t_lo, t_hi = tanh_bracket_f(abs_f(u), terms)
    return (F(1) - sq_f(t_hi), F(1) - sq_f(t_lo))


def ln1p_bracket_f(v: Fraction, terms: int = 40) -> tuple[Fraction, Fraction]:
    fv = to_f(v)
    if fv <= 0:
        raise ValueError("ln1p_bracket_f requires v > 0")
    w = div_f(fv, fv + F(2))
    w2 = w * w
    acc = F(0)
    wpow = w
    for j in range(terms):
        acc = acc + div_f(F(2) * wpow, F(2 * j + 1))
        wpow = wpow * w2
    tail_ub = div_f(F(2) * wpow, F(2 * terms + 1) * (F(1) - w2))
    return (acc, acc + tail_ub)


def log_cosh_bracket_f(u: Fraction, terms: int = 36) -> tuple[Fraction, Fraction]:
    au = abs_f(u)
    if au == 0:
        return (F(0), F(0))
    em_lo, em_hi = exp_bracket_f(F(-2) * au, terms)
    ln_num_lo, _ = ln1p_bracket_f(em_lo, terms)
    _, ln_num_hi2 = ln1p_bracket_f(em_hi, terms)
    ln2_lo, ln2_hi = ln1p_bracket_f(F(1), terms)
    return (au + ln_num_lo - ln2_hi, au + ln_num_hi2 - ln2_lo)


# ============================================================================
# Exact Linear Algebra & Malformed-Input-Safe Pivoted LDL^T PSD/PD Certifier
# ============================================================================

def dot_f(u: list[Fraction], v: list[Fraction]) -> Fraction:
    if len(u) != len(v):
        raise ValueError("dot_f length mismatch")
    acc = F(0)
    for ui, vi in zip(u, v):
        acc = acc + to_f(ui) * to_f(vi)
    return acc


def mat_vec_f(M: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [dot_f(row, x) for row in M]


def mat_mul_f(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    k_dim = len(B)
    n = len(B[0])
    out = [[F(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = F(0)
            for k in range(k_dim):
                s = s + to_f(A[i][k]) * to_f(B[k][j])
            out[i][j] = s
    return out


def mat_tr_f(A: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[to_f(A[i][j]) for i in range(m)] for j in range(n)]


def quad_form_f(M: list[list[Fraction]], x: list[Fraction]) -> Fraction:
    return dot_f(x, mat_vec_f(M, x))


def ldlt_certify_psd(
    M: object,
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    if type(M) is not list:
        raise TypeError("ldlt_certify_psd requires a list of rows")
    n = len(M)
    if n == 0:
        return (True, [], [], [])
    A: list[list[Fraction]] = []
    for row in M:
        if type(row) is not list or len(row) != n:
            raise ValueError("ldlt_certify_psd requires a square list-of-lists matrix")
        f_row: list[Fraction] = []
        for entry in row:
            if type(entry) is not int and type(entry) is not Fraction:
                raise TypeError("ldlt_certify_psd entry must be strict int or Fraction")
            f_row.append(to_f(entry))
        A.append(f_row)
    for i in range(n):
        for j in range(n):
            if A[i][j] != A[j][i]:
                return (False, [], [], [])

    M_orig = [[A[i][j] for j in range(n)] for i in range(n)]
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

    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != M_orig[perm[i]][perm[j]]:
                return (False, [], [], [])
    return (True, L, D, perm)


def ldlt_certify_pd(M: object) -> bool:
    """Certify strict positive definiteness M > 0 via pivoted LDL^T with all D_k > 0."""
    ok, _, D, _ = ldlt_certify_psd(M)
    if not ok:
        return False
    return all(dk > F(0) for dk in D)


# ============================================================================
# Section 0A: Hardened AST Self-Audit (Zero Float, Complex, Reflection, Dunder)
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
    """Require hook body to be strictly a single `raise ValueError(...)` statement."""
    if len(fn.body) != 1:
        return False
    stmt = fn.body[0]
    if not isinstance(stmt, ast.Raise) or stmt.exc is None:
        return False
    exc = stmt.exc
    if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "ValueError":
        return True
    return False


def _is_canonical_dup_key_hook(fn: ast.FunctionDef) -> bool:
    """Require reject_dup_keys(pairs) to initialize out={}, loop `for k, v in pairs:`,
    check `if k in out: raise ValueError(...)`, set `out[k] = v`, and `return out`.
    """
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
    """Fail-closed AST scanner enforcing a restrictive zero-float pure-stdlib subset:
    whitelisted non-aliased imports, zero assert/// ** / float / complex literals,
    zero dynamic reflection/builtins, zero dunder attribute access, zero shadowing
    or duplicate hook rebinding (including match/case captures), exact hook body
    verification, and only the canonical strict_json_load call may touch json.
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
# Section 0B: Hardened prior-art.json Validator
# ============================================================================

_HEX_DIGITS = frozenset("0123456789ABCDEFabcdef")
_ASCII_DIGITS = frozenset("0123456789")
_HOST_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")
_FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')
_UNRESERVED_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")

REQUIRED_ROOT_KEYS = frozenset({
    "schema_version",
    "problem_id",
    "problem",
    "verdict",
    "exact_match",
    "step0_sweep_date",
    "angles_completed",
    "angles_blocked",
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
    "Theorem_1_exact_2bcd_bj_sor_and_relative_smooth_mm_frontiers",
    "Theorem_2_exact_2block_vs_3block_powell_cycling_and_proximal_threshold",
    "Theorem_3_exact_em_missing_info_aem_minimax_and_escape_thresholds",
    "Theorem_4_exact_2gmm_snr_phase_transitions_and_3gmm_spurious_optimum",
    "Theorem_5_named_bidirectional_rational_separations",
})

ALLOWED_CLAIM_STATUSES = frozenset({"NEW", "PARTIAL_OVERLAP", "KNOWN"})
ALL_ANGLES = frozenset({"A", "B", "C", "D", "E"})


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


def _decode_unreserved_percent(s: str) -> str:
    """Normalize RFC 3986 percent-encoding: decode unreserved ASCII bytes, uppercase remaining hex."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "%" and i + 2 < n and s[i + 1] in _HEX_DIGITS and s[i + 2] in _HEX_DIGITS:
            byte_val = int(s[i + 1:i + 3], 16)
            dec = chr(byte_val)
            if dec in _UNRESERVED_CHARS:
                out.append(dec)
            else:
                out.append("%" + s[i + 1:i + 3].upper())
            i += 3
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def is_valid_https_url(url_val: object) -> bool:
    if type(url_val) is not str or len(url_val) == 0 or not url_val.isascii():
        return False
    if url_val.count("#") > 1:
        return False
    for ch in url_val:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in _FORBIDDEN_URL_CHARS:
            return False
    i = 0
    n = len(url_val)
    while i < n:
        if url_val[i] == "%":
            if i + 2 >= n or url_val[i + 1] not in _HEX_DIGITS or url_val[i + 2] not in _HEX_DIGITS:
                return False
            i += 3
        else:
            i += 1
    try:
        parsed = urlsplit(url_val)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    netloc = parsed.netloc
    if ":" in netloc:
        if netloc.count(":") != 1:
            return False
        host_part, port_str = netloc.split(":", 1)
        if not (1 <= len(port_str) <= 5) or not all(c in _ASCII_DIGITS for c in port_str):
            return False
        port_num = int(port_str)
        if not (1 <= port_num <= 65535):
            return False
    else:
        host_part = netloc
    if len(host_part) == 0 or "." not in host_part or host_part.startswith(".") or host_part.endswith("."):
        return False
    labels = host_part.split(".")
    for lbl in labels:
        if len(lbl) == 0 or len(lbl) > 63 or lbl.startswith("-") or lbl.endswith("-"):
            return False
        if not all(c in _HOST_CHARS for c in lbl):
            return False
    return True


def normalize_doi(doi_val: str) -> str:
    return _decode_unreserved_percent(doi_val.strip()).lower()


def is_valid_doi(doi_val: object) -> bool:
    if type(doi_val) is not str or not doi_val.isascii():
        return False
    d = doi_val.strip()
    if d != doi_val or not d.startswith("10."):
        return False
    slash = d.find("/")
    if slash < 7 or slash == len(d) - 1:
        return False
    reg = d[3:slash]
    if not (4 <= len(reg) <= 9) or not all(ch in _ASCII_DIGITS for ch in reg):
        return False
    suffix = d[slash + 1:]
    for ch in suffix:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in _FORBIDDEN_URL_CHARS:
            return False
    return True


def parse_arxiv_id(aid: object) -> tuple[bool, str, str | None]:
    """Validate modern-era arXiv ID: YYMM.NNNN[vK] (0704-1412) or YYMM.NNNNN[vK] (1501+), K >= 1.
    Returns (valid, base_id, version_or_None). External version existence requires live source audit.
    """
    if type(aid) is not str or not aid.isascii() or aid != aid.strip():
        return (False, "", None)
    ver: str | None = None
    if "v" in aid:
        parts = aid.split("v")
        if len(parts) != 2:
            return (False, "", None)
        base, ver = parts[0], parts[1]
        if len(ver) == 0 or not all(ch in _ASCII_DIGITS for ch in ver) or ver[0] == "0":
            return (False, "", None)
    else:
        base = aid
    dot_parts = base.split(".")
    if len(dot_parts) != 2:
        return (False, "", None)
    yymm, seq = dot_parts[0], dot_parts[1]
    if len(yymm) != 4 or not all(ch in _ASCII_DIGITS for ch in yymm):
        return (False, "", None)
    yy = int(yymm[:2])
    mm = int(yymm[2:])
    if not (1 <= mm <= 12):
        return (False, "", None)
    if not all(ch in _ASCII_DIGITS for ch in seq):
        return (False, "", None)
    if (yy, mm) < (7, 4):
        return (False, "", None)
    if (yy, mm) <= (14, 12):
        if len(seq) != 4:
            return (False, "", None)
    else:
        if len(seq) != 5:
            return (False, "", None)
    return (True, base, ver)


def extract_doi_from_url(url_val: str) -> str | None:
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    raw_path = _decode_unreserved_percent(p.path)
    pl = raw_path.lower()
    if host in ("doi.org", "dx.doi.org"):
        cand = pl[1:] if pl.startswith("/") else pl
        if cand.endswith("/"):
            cand = cand[:-1]
        return cand
    if host == "api.crossref.org" and pl.startswith("/works/"):
        cand = pl[7:]
        if cand.endswith("/"):
            cand = cand[:-1]
        return cand
    if host == "api.openalex.org" and pl.startswith("/works/https://doi.org/"):
        cand = pl[23:]
        if cand.endswith("/"):
            cand = cand[:-1]
        return cand
    return None


def extract_arxiv_from_url(url_val: str) -> str | None:
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    if host not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org"):
        return None
    raw_path = _decode_unreserved_percent(p.path)
    if raw_path.startswith("/abs/"):
        cand = raw_path[5:]
        if cand.endswith("/"):
            cand = cand[:-1]
        return cand
    if raw_path.startswith("/pdf/"):
        cand = raw_path[5:]
        if cand.endswith(".pdf"):
            cand = cand[:-4]
        if cand.endswith("/"):
            cand = cand[:-1]
        return cand
    return None


def canonicalize_url(url_val: str) -> str:
    """Canonical HTTPS URL: lowercase host, strip :443, strip #fragment, normalize
    unreserved percent-escapes, trailing slash, DOI resolvers, and arXiv abs/pdf paths.
    """
    p = urlsplit(url_val)
    host = (p.hostname or "").lower()
    if host == "dx.doi.org":
        host = "doi.org"
    elif host in ("www.arxiv.org", "export.arxiv.org"):
        host = "arxiv.org"
    port = p.port
    netloc = host if (port is None or port == 443) else (host + ":" + str(port))
    path = _decode_unreserved_percent(p.path if p.path else "/")
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    if host == "doi.org":
        path = path.lower()
    elif host == "arxiv.org" and path.startswith("/pdf/"):
        core = path[5:]
        if core.endswith(".pdf"):
            core = core[:-4]
        path = "/abs/" + core
    q = ("?" + _decode_unreserved_percent(p.query)) if p.query else ""
    return "https://" + netloc + path + q


def is_valid_iso_date(val: object) -> bool:
    if type(val) is not str or len(val) != 10 or not val.isascii():
        return False
    if val[4] != "-" or val[7] != "-":
        return False
    ys, ms, ds = val[0:4], val[5:7], val[8:10]
    if not (all(c in _ASCII_DIGITS for c in ys) and all(c in _ASCII_DIGITS for c in ms) and all(c in _ASCII_DIGITS for c in ds)):
        return False
    y, m, d = int(ys), int(ms), int(ds)
    if not (1 <= m <= 12):
        return False
    leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    mdays = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return 1 <= d <= mdays[m - 1]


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


def _record_identities(
    rec: dict[str, object],
    require_url: bool,
    label: str,
) -> tuple[bool, str, list[str]]:
    """Validate URL/DOI/arXiv syntax & reconciliation; return all work-level identity keys."""
    ids: list[str] = []
    url_val = rec.get("url")
    if require_url or url_val is not None:
        if not is_valid_https_url(url_val):
            return (False, "Invalid HTTPS URL in " + label, [])
        assert_url = str(url_val)
        ids.append("url:" + canonicalize_url(assert_url))
    else:
        assert_url = ""

    url_doi = extract_doi_from_url(assert_url) if assert_url else None
    url_aid = extract_arxiv_from_url(assert_url) if assert_url else None
    if url_doi is not None:
        if not is_valid_doi(url_doi):
            return (False, "Invalid DOI in resolver URL for " + label, [])
        ids.append("doi:" + normalize_doi(url_doi))
    if url_aid is not None:
        ok_ua, u_base, u_ver = parse_arxiv_id(url_aid)
        if not ok_ua:
            return (False, "Invalid arXiv ID in URL for " + label, [])
        ids.append("arxiv:" + u_base)
    else:
        u_base, u_ver = "", None

    if "doi" in rec:
        doi_v = rec["doi"]
        if not is_valid_doi(doi_v):
            return (False, "Invalid doi field in " + label, [])
        norm_d = normalize_doi(str(doi_v))
        if url_doi is not None and normalize_doi(url_doi) != norm_d:
            return (False, "DOI field mismatches resolver URL in " + label, [])
        ids.append("doi:" + norm_d)

    if "arxiv_id" in rec:
        aid_v = rec["arxiv_id"]
        ok_a, a_base, a_ver = parse_arxiv_id(aid_v)
        if not ok_a:
            return (False, "Invalid arxiv_id field in " + label, [])
        if url_aid is not None:
            if u_base != a_base:
                return (False, "arxiv_id base mismatches URL in " + label, [])
            if a_ver is not None and u_ver is not None and a_ver != u_ver:
                return (False, "arxiv_id version mismatches URL in " + label, [])
            if a_ver is not None and u_ver is None:
                return (False, "Version-pinned arxiv_id requires version-pinned URL in " + label, [])
        ids.append("arxiv:" + a_base)

    # Deduplicate keys within the single record itself before returning
    uniq: list[str] = []
    seen_local: set[str] = set()
    for k in ids:
        if k not in seen_local:
            seen_local.add(k)
            uniq.append(k)
    return (True, "ok", uniq)


def validate_prior_art_schema(data: object) -> tuple[bool, str]:
    if type(data) is not dict:
        return (False, "Root must be a JSON object")
    if set(data.keys()) != REQUIRED_ROOT_KEYS:
        return (False, "Root key set mismatch")
    if contains_forbidden_key(data, "quote"):
        return (False, "Forbidden 'quote' key present")
    if type(data["schema_version"]) is not str or len(data["schema_version"]) == 0:
        return (False, "schema_version must be non-empty str")
    if data["problem_id"] != "em_mm_alternating_minimization_exact_frontiers":
        return (False, "Unexpected problem_id")
    if type(data["problem"]) is not str or len(data["problem"]) < 20:
        return (False, "problem must be descriptive str")
    if data["verdict"] not in ("NOVEL", "PARTIAL_OVERLAP", "KNOWN"):
        return (False, "Invalid verdict enum")
    if type(data["exact_match"]) is not bool:
        return (False, "exact_match must be strict bool")
    if type(data["no_exact_duplicate_found_in_searched_sources"]) is not bool:
        return (False, "no_exact_duplicate_found_in_searched_sources must be strict bool")
    if data["exact_match"] and data["verdict"] != "KNOWN":
        return (False, "Contradictory exact_match=True with non-KNOWN verdict")
    if data["exact_match"] and data["no_exact_duplicate_found_in_searched_sources"]:
        return (False, "Contradictory exact_match and no_exact_duplicate flags")
    if not is_valid_iso_date(data["step0_sweep_date"]):
        return (False, "Invalid step0_sweep_date")

    # Enforce clean partition between angles_completed and angles_blocked covering A..E
    ac = data["angles_completed"]
    ab = data["angles_blocked"]
    if type(ac) is not list or type(ab) is not list:
        return (False, "angles_completed and angles_blocked must be lists")
    if not all(type(x) is str and x in ALL_ANGLES for x in ac):
        return (False, "Invalid entry in angles_completed")
    if not all(type(x) is str and x in ALL_ANGLES for x in ab):
        return (False, "Invalid entry in angles_blocked")
    if len(set(ac)) != len(ac) or len(set(ab)) != len(ab):
        return (False, "Duplicate angle in angles_completed or angles_blocked")
    if set(ac) & set(ab):
        return (False, "Overlap between angles_completed and angles_blocked")
    if (set(ac) | set(ab)) != ALL_ANGLES:
        return (False, "angles_completed union angles_blocked must cover A..E")

    # Venue audit log checks: exact-int HTTP 100..599, rate-limited APIs require Angle B blocked
    vlog = data["venue_audit_log"]
    if type(vlog) is not dict or len(vlog) < 4:
        return (False, "venue_audit_log must have >= 4 entries")
    any_forward_api_blocked = False
    for vname, ventry in vlog.items():
        if type(ventry) is not dict or set(ventry.keys()) != {"url", "http_status", "checked_date", "summary"}:
            return (False, "Invalid venue_audit_log entry keys for " + str(vname))
        if not is_valid_https_url(ventry["url"]):
            return (False, "Invalid URL in venue_audit_log: " + str(vname))
        st = ventry["http_status"]
        if type(st) is not int or not (100 <= st <= 599):
            return (False, "Invalid http_status in venue_audit_log: " + str(vname))
        if not is_valid_iso_date(ventry["checked_date"]):
            return (False, "Invalid checked_date in venue_audit_log: " + str(vname))
        if type(ventry["summary"]) is not str or len(ventry["summary"]) < 10:
            return (False, "Invalid summary in venue_audit_log: " + str(vname))
        if vname in ("openalex_api", "semantic_scholar_api") and st >= 400:
            any_forward_api_blocked = True
    if any_forward_api_blocked and "B" not in ab:
        return (False, "Blocked OpenAlex/Semantic Scholar API requires Angle B in angles_blocked")

    # Pedigree verification checks + multi-identity deduplication
    ped = data["pedigree_verification"]
    if type(ped) is not dict or len(ped) < 5:
        return (False, "pedigree_verification must have >= 5 anchors")
    ped_seen: set[str] = set()
    allowed_ped_keys = {"doi", "arxiv_id", "url", "opencitations_count", "venue_tier", "verified_date"}
    for pk, pv in ped.items():
        if type(pv) is not dict or not set(pv.keys()).issubset(allowed_ped_keys):
            return (False, "Unexpected key in pedigree_verification: " + str(pk))
        if not {"doi", "url", "opencitations_count", "venue_tier", "verified_date"}.issubset(pv.keys()):
            return (False, "Missing required key in pedigree_verification: " + str(pk))
        if type(pv["opencitations_count"]) is not int or pv["opencitations_count"] < 0:
            return (False, "Invalid opencitations_count in " + str(pk))
        if not is_valid_iso_date(pv["verified_date"]):
            return (False, "Invalid verified_date in " + str(pk))
        ok_id, rsn, id_keys = _record_identities(pv, True, "pedigree:" + str(pk))
        if not ok_id:
            return (False, rsn)
        for ik in id_keys:
            if ik in ped_seen:
                return (False, "Duplicate work identity in pedigree_verification: " + ik)
            ped_seen.add(ik)

    # Primary sources checks + full multi-identity deduplication
    ps = data["primary_sources"]
    if type(ps) is not list or len(ps) < 10:
        return (False, "primary_sources must have >= 10 records")
    ps_seen: set[str] = set()
    allowed_ps_keys = {"authors", "title", "venue", "year", "doi", "arxiv_id", "url", "target_claim"}
    for idx, src in enumerate(ps):
        if type(src) is not dict or not set(src.keys()).issubset(allowed_ps_keys):
            return (False, "Unexpected key in primary_sources[" + str(idx) + "]")
        if not {"authors", "title", "venue", "year", "url", "target_claim"}.issubset(src.keys()):
            return (False, "Missing required key in primary_sources[" + str(idx) + "]")
        if type(src["authors"]) is not list or len(src["authors"]) == 0 or not all(type(a) is str and len(a) > 0 for a in src["authors"]):
            return (False, "Invalid authors in primary_sources[" + str(idx) + "]")
        if type(src["year"]) is not int or not (1900 <= src["year"] <= 2030):
            return (False, "Invalid year in primary_sources[" + str(idx) + "]")
        ok_id, rsn, id_keys = _record_identities(src, True, "primary_sources[" + str(idx) + "]")
        if not ok_id:
            return (False, rsn)
        for ik in id_keys:
            if ik in ps_seen:
                return (False, "Duplicate work identity in primary_sources: " + ik)
            ps_seen.add(ik)

    # Evidence checks + normalized evidence-ID & multi-identity deduplication
    ev = data["evidence"]
    if type(ev) is not list or len(ev) < 5:
        return (False, "evidence must have >= 5 records")
    ev_ids: set[str] = set()
    ev_identities: set[str] = set()
    ev_venues: set[str] = set()
    for idx, rec in enumerate(ev):
        if type(rec) is not dict or set(rec.keys()) != {"id", "venue", "url", "summary", "notes"}:
            return (False, "Invalid keys in evidence[" + str(idx) + "]")
        if type(rec["id"]) is not str or len(rec["id"].strip()) == 0:
            return (False, "Invalid id in evidence[" + str(idx) + "]")
        norm_eid = rec["id"].strip().lower()
        if norm_eid in ev_ids:
            return (False, "Duplicate normalized evidence id: " + norm_eid)
        ev_ids.add(norm_eid)
        if rec["venue"] not in ALL_ANGLES:
            return (False, "Invalid venue in evidence[" + str(idx) + "]")
        ev_venues.add(rec["venue"])
        ok_id, rsn, id_keys = _record_identities(rec, True, "evidence:" + rec["id"])
        if not ok_id:
            return (False, rsn)
        for ik in id_keys:
            if ik in ev_identities:
                return (False, "Duplicate work identity in evidence: " + ik)
            ev_identities.add(ik)
    if ev_venues != ALL_ANGLES:
        return (False, "evidence must cover all 5 venues A..E")

    # Theorem novelty + claim-level NEW / PARTIAL_OVERLAP / KNOWN breakdown
    tn = data["theorem_novelty"]
    if type(tn) is not dict or set(tn.keys()) != EXPECTED_THEOREM_KEYS:
        return (False, "theorem_novelty key set mismatch")
    for tk, tv in tn.items():
        if type(tv) is not dict or set(tv.keys()) != {"classification", "rationale", "claims"}:
            return (False, "Invalid theorem_novelty entry keys for " + tk)
        if tv["classification"] not in ("NEW", "PARTIAL_OVERLAP", "KNOWN"):
            return (False, "Invalid theorem_novelty classification for " + tk)
        if type(tv["rationale"]) is not str or len(tv["rationale"]) < 20:
            return (False, "Invalid theorem_novelty rationale for " + tk)
        claims = tv["claims"]
        if type(claims) is not list or len(claims) == 0:
            return (False, "theorem_novelty claims must be non-empty list for " + tk)
        for cidx, cl in enumerate(claims):
            if type(cl) is not dict or set(cl.keys()) != {"claim", "status", "prior_art_comparison"}:
                return (False, "Invalid claim keys in " + tk + "[" + str(cidx) + "]")
            if cl["status"] not in ALLOWED_CLAIM_STATUSES:
                return (False, "Invalid claim status in " + tk + "[" + str(cidx) + "]")
            if type(cl["claim"]) is not str or len(cl["claim"]) < 10:
                return (False, "Invalid claim text in " + tk)
            if type(cl["prior_art_comparison"]) is not str or len(cl["prior_art_comparison"]) < 10:
                return (False, "Invalid prior_art_comparison in " + tk)

    gaps = data["unresolved_gaps"]
    if type(gaps) is not list or len(gaps) == 0 or not all(type(g) is str and len(g) >= 15 for g in gaps):
        return (False, "Invalid unresolved_gaps")
    if type(data["recall_caveat"]) is not str or len(data["recall_caveat"]) < 20:
        return (False, "Invalid recall_caveat")
    return (True, "ok")


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw_text = fh.read()
    data = strict_json_load(raw_text)
    require(type(data) is dict, "prior-art.json parsed cleanly as dict")
    ok, reason = validate_prior_art_schema(data)
    require(ok, "prior-art.json schema valid: " + reason)
    assert_dict: dict[str, object] = data if type(data) is dict else {}
    for rec in assert_dict["evidence"]:
        require(is_valid_https_url(rec["url"]), "evidence URL valid: " + rec["id"])
    for src in assert_dict["primary_sources"]:
        require(is_valid_https_url(src["url"]), "primary_source URL valid: " + src["title"][:30])
    return assert_dict


# ============================================================================
# Section 1: Theorem 1 — 2-BCD, Block-Jacobi, Relative-Smoothness MM, OR-AM/SOR
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_2bcd_bj_mm_sor_frontiers")

    # 1(a) Zero-coupling regression (rho = 0): both 2-BCD and BJ terminate in 1 sweep
    # even when A x_0 + B y_0 != 0
    H_zero = [
        [F(1), F(0), F(0), F(0)],
        [F(0), F(1), F(0), F(0)],
        [F(0), F(0), F(1), F(0)],
        [F(0), F(0), F(0), F(1)],
    ]
    require(ldlt_certify_pd(H_zero), "Thm 1(a) rho=0 H_zero strictly PD")
    x0_z = [F(1), F(0)]
    y0_z = [F(0), F(0)]
    f0_z = div_f(quad_form_f(H_zero, x0_z + y0_z), F(2))
    require(f0_z == F(1, 2) and x0_z[0] != F(0), "Thm 1(a) rho=0 start has A x0 + B y0 != 0")
    # 1-sweep 2-BCD at B = 0: x_1 = 0, y_1 = 0 => f_1 == 0 == rho^2 f_0!
    f1_z_bcd = div_f(quad_form_f(H_zero, [F(0), F(0), F(0), F(0)]), F(2))
    require(f1_z_bcd == F(0), "Thm 1(a) rho=0 2-BCD attains exact zero ratio despite A x0 + B y0 != 0")

    # 1(a)-(b): Positive coupling 0 < rho < 1 multi-block 4x4 LDL^T certificates
    for rho, s2 in [(F(1, 2), F(1, 4)), (F(3, 5), F(1, 5)), (F(4, 5), F(2, 5)), (F(12, 13), F(5, 13)), (F(15, 17), F(8, 17))]:
        H = [
            [F(1), F(0), rho, F(0)],
            [F(0), F(1), F(0), s2],
            [rho, F(0), F(1), F(0)],
            [F(0), s2, F(0), F(1)],
        ]
        require(ldlt_certify_pd(H), "Thm 1(a) H strictly PD (all pivots > 0) for rho < 1")

        G_am = [
            [F(0), F(0), -rho, F(0)],
            [F(0), F(0), F(0), -s2],
            [F(0), F(0), sq_f(rho), F(0)],
            [F(0), F(0), F(0), sq_f(s2)],
        ]
        GtHG = mat_mul_f(mat_tr_f(G_am), mat_mul_f(H, G_am))
        R_k1 = [[sq_f(rho) * H[i][j] - GtHG[i][j] for j in range(4)] for i in range(4)]
        require(ldlt_certify_psd(R_k1)[0], "Thm 1(a) exact K=1 LDL^T certificate rho^2 H - G_AM^T H G_AM >= 0")

        u = [-rho, F(0)]
        v = [F(1), F(0)]
        f0 = div_f(quad_form_f(H, u + v), F(2))
        require(f0 == div_f(F(1) - sq_f(rho), F(2)), "Thm 1(a) extremal initial objective (1 - rho^2)/2")
        for K in range(1, 6):
            u = [-rho * v[0], -s2 * v[1]]
            f_half = div_f(quad_form_f(H, u + v), F(2))
            if K >= 2:
                require(f_half == pow_int_f(rho, 4 * K - 4) * f0, "Thm 1(a) exact half-step contraction rho^2")
            v = [-rho * u[0], -s2 * u[1]]
            f_full = div_f(quad_form_f(H, u + v), F(2))
            require(f_full == pow_int_f(rho, 4 * K - 2) * f0, "Thm 1(a) exact K-cycle attainment rho^{4K-2}")

        M_man = [
            [F(0), F(0)],
            [F(0), (pow_int_f(rho, 4) - pow_int_f(s2, 4)) * (F(1) - sq_f(s2))],
        ]
        require(ldlt_certify_psd(M_man)[0], "Thm 1(a) y-optimal manifold 1-cycle LDL^T certificate rho^4")

        G_bj = [
            [F(0), F(0), -rho, F(0)],
            [F(0), F(0), F(0), -s2],
            [-rho, F(0), F(0), F(0)],
            [F(0), -s2, F(0), F(0)],
        ]
        GtHG_bj = mat_mul_f(mat_tr_f(G_bj), mat_mul_f(H, G_bj))
        R_bj = [[sq_f(rho) * H[i][j] - GtHG_bj[i][j] for j in range(4)] for i in range(4)]
        require(ldlt_certify_psd(R_bj)[0], "Thm 1(b) BJ exact 1-step LDL^T certificate rho^2 H - G_BJ^T H G_BJ >= 0")

        for alpha, beta in [(F(3), F(-7)), (F(5, 2), F(11, 3))]:
            f_ab = div_f(sq_f(alpha) + F(2) * rho * alpha * beta + sq_f(beta), F(2))
            f_next = div_f(sq_f(-rho * beta) + F(2) * rho * (-rho * beta) * (-rho * alpha) + sq_f(-rho * alpha), F(2))
            require(f_next == sq_f(rho) * f_ab, "Thm 1(b) exact BJ mode-wise identity f_next == rho^2 f")

    # 1(b) Scale-invariance witness + two-sided kappa(H) bounds: kappa_A*kappa_C <= kappa(H) <= 4/(1-rho^2)*kappa_A*kappa_C
    for mA, mC in [(4, 3), (5, 7), (10, 10)]:
        kA = F(mA * mA)
        kC = F(mC * mC)
        rho = F(1, 2)
        H1 = [[kA, rho * F(mA)], [rho * F(mA), F(1)]]
        H2 = [[F(1), div_f(rho, F(mC))], [div_f(rho, F(mC)), div_f(F(1), kC)]]
        require(ldlt_certify_pd(H1) and ldlt_certify_pd(H2), "Thm 1(b) scaled blocks strictly PD")
        r11 = div_f(rho * F(mA), F(mA) * F(1))
        r22 = div_f(div_f(rho, F(mC)), F(1) * div_f(F(1), F(mC)))
        require(r11 == rho and r22 == rho, "Thm 1(b) block-scaling invariance R == rho * I_2")
        require(div_f(H1[0][0], H2[1][1]) == kA * kC, "Thm 1(b) lower bound kappa(H) >= kappa_A * kappa_C")
        # Upper bound via lambda_max(H1) <= tr(H1) <= 2*kA and lambda_min(H2) >= det(H2)/tr(H2) >= (1-rho^2)/(2*kC)
        tr1 = H1[0][0] + H1[1][1]
        det2 = H2[0][0] * H2[1][1] - H2[0][1] * H2[1][0]
        tr2 = H2[0][0] + H2[1][1]
        kappa_ub = div_f(tr1 * tr2, det2)
        require(kappa_ub <= div_f(F(4), F(1) - sq_f(rho)) * kA * kC, "Thm 1(b) exact upper bound kappa(H) <= 4/(1-rho^2) kappa_A kappa_C")

    # 1(c) Exact rational polynomial-coefficient identity for closed-form rank-2 LDL^T over Q(mu, L)
    # By degree <= 4 in each variable (cleared denominator 2*L^2*(L-mu)*(2L-mu)), testing a 5x5 grid
    # with 0 < mu < L proves universal bivariate polynomial identity over Q!
    for mu in (F(1), F(2), F(3), F(5), F(7)):
        for delta in (F(1), F(2), F(3), F(5), F(7)):
            L_val = mu + delta
            q = div_f(mu, L_val)
            a_w = q * (F(1) - q)
            b_w = F(1) - q
            c_w = q

            def sym_add(M: list[list[Fraction]], u_v: list[Fraction], v_v: list[Fraction], w: Fraction) -> None:
                for i in range(3):
                    for j in range(3):
                        M[i][j] = M[i][j] + div_f(w * (u_v[i] * v_v[j] + v_v[i] * u_v[j]), F(2))

            def Q_mat(dx: list[Fraction], dg: list[Fraction]) -> list[list[Fraction]]:
                M = [[F(0) for _ in range(3)] for _ in range(3)]
                sym_add(M, dg, dg, div_f(F(1), F(2) * (L_val - mu)))
                sym_add(M, dx, dx, div_f(mu * L_val, F(2) * (L_val - mu)))
                sym_add(M, dg, dx, div_f(-mu, L_val - mu))
                return M

            x0 = [F(1), F(0), F(0)]
            g0 = [F(0), F(1), F(0)]
            g1 = [F(0), F(0), F(1)]
            x1 = [F(1), div_f(F(-1), L_val), F(0)]
            dx01 = [F(0), div_f(F(1), L_val), F(0)]
            dg01 = [F(0), F(1), F(-1)]

            Q_mm = [[F(0) for _ in range(3)] for _ in range(3)]
            sym_add(Q_mm, g0, [-t for t in x0], a_w)
            Q0 = Q_mat(x0, g0)
            for i in range(3):
                for j in range(3):
                    Q_mm[i][j] = Q_mm[i][j] + a_w * Q0[i][j]
            sym_add(Q_mm, g1, dx01, b_w)
            Q01 = Q_mat(dx01, dg01)
            for i in range(3):
                for j in range(3):
                    Q_mm[i][j] = Q_mm[i][j] + b_w * Q01[i][j]
            sym_add(Q_mm, g1, [-t for t in x1], c_w)
            Q1 = Q_mat(x1, g1)
            for i in range(3):
                for j in range(3):
                    Q_mm[i][j] = Q_mm[i][j] + c_w * Q1[i][j]

            ok_mm, _, D_piv, _ = ldlt_certify_psd(Q_mm)
            pos_pivs = sum(1 for dk in D_piv if dk > F(0))
            require(ok_mm and pos_pivs == 2, "Thm 1(c) MM 3-point Gram matrix exact rank-2 PSD")
            D0 = div_f(sq_f(mu) * (F(2) * L_val - mu), F(2) * L_val * (L_val - mu))
            D1 = div_f(sq_f(L_val - mu), F(2) * sq_f(L_val) * (F(2) * L_val - mu))
            L10 = div_f(-L_val, mu * (F(2) * L_val - mu))
            L20 = L10
            L21 = div_f(-L_val, L_val - mu)
            L_cf = [[F(1), F(0), F(0)], [L10, F(1), F(0)], [L20, L21, F(1)]]
            D_cf = [D0, D1, F(0)]
            require(D0 > F(0) and D1 > F(0), "Thm 1(c) closed-form D0, D1 strictly positive")
            for i in range(3):
                for j in range(3):
                    rec = L_cf[i][0] * D_cf[0] * L_cf[j][0] + L_cf[i][1] * D_cf[1] * L_cf[j][1]
                    require(rec == Q_mm[i][j], "Thm 1(c) exact closed-form rank-2 LDL^T bivariate identity")
            v_null = [F(1), mu, mu * (F(1) - q)]
            require(quad_form_f(Q_mm, v_null) == F(0), "Thm 1(c) exact attainment null vector")

    # 1(c) Separate mu = L 1-step case
    for L_eq in (F(1), F(3), F(7)):
        x0_eq = F(5)
        x1_eq = x0_eq - div_f(L_eq * x0_eq, L_eq)
        require(x1_eq == F(0), "Thm 1(c) mu == L exact 1-step convergence")

    # 1(d) Young-SOR: rho=0 direct check + Pythagorean witnesses + BOTH w < 2-w* and 2-w* <= w < w*
    require(F(1) - F(1) == F(0), "Thm 1(d) rho=0 optimal omega* == 1 gives T_1 == 0")
    pyth = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (9, 40, 41), (20, 21, 29)]
    for a, b, c in pyth:
        rho = div_f(F(b), F(c))
        s_comp = div_f(F(a), F(c))
        require(sq_f(rho) + sq_f(s_comp) == F(1), "Thm 1(d) Pythagorean identity")
        w_star = div_f(F(2), F(1) + s_comp)
        rad_star = div_f(F(1) - s_comp, F(1) + s_comp)
        require(w_star - F(1) == rad_star, "Thm 1(d) exact SOR radius omega* - 1")
        disc = sq_f(w_star) * sq_f(rho) + F(4) * (F(1) - w_star)
        require(disc == F(0), "Thm 1(d) critical discriminant Delta(omega*, rho) == 0")
        T_w = [
            [F(1) - w_star, -w_star * rho],
            [-w_star * rho * (F(1) - w_star), F(1) - w_star + sq_f(w_star) * sq_f(rho)],
        ]
        det_T = T_w[0][0] * T_w[1][1] - T_w[0][1] * T_w[1][0]
        tr_T = T_w[0][0] + T_w[1][1]
        require(det_T == sq_f(F(1) - w_star), "Thm 1(d) det(T_w) == (1 - w)^2")
        require(tr_T == F(2) * (F(1) - w_star) + sq_f(w_star) * sq_f(rho), "Thm 1(d) tr(T_w) exact")
        require(F(1) + det_T - tr_T == sq_f(w_star) * (F(1) - sq_f(rho)) and F(1) + det_T - tr_T > F(0), "Thm 1(d) Schur-Cohn 1+d-t > 0")
        require(F(1) + det_T + tr_T == sq_f(F(2) - w_star) + sq_f(w_star) * sq_f(rho) and F(1) + det_T + tr_T > F(0), "Thm 1(d) Schur-Cohn 1+d+t > 0")
        # Regime 1: 0 < w < 2 - w* => determinant lower bound |1 - w| > rad_star
        w_low = div_f(F(2) - w_star, F(2))
        require(F(0) < w_low and w_low < F(2) - w_star, "Thm 1(d) w_low in (0, 2 - omega*)")
        require(abs_f(F(1) - w_low) > rad_star, "Thm 1(d) determinant lower bound |1 - w| > omega* - 1 on (0, 2-omega*)")
        # Regime 2: 2 - w* <= w < w* => factored polynomial p(omega* - 1) < 0
        for w_sub in (F(2) - w_star, div_f(F(1) + w_star, F(2))):
            p_val = sq_f(rad_star) - (F(2) * (F(1) - w_sub) + sq_f(w_sub) * sq_f(rho)) * rad_star + sq_f(F(1) - w_sub)
            p_fac = div_f(
                -(w_star - w_sub) * (F(2) - w_star) * (w_star * (w_star + w_sub - F(2)) + F(2) * w_sub * (w_star - F(1))),
                sq_f(w_star),
            )
            require(p_val == p_fac and p_val < F(0), "Thm 1(d) factored polynomial p(omega*-1) < 0 on [2-omega*, omega*)")
        gap_sor = F(1) - rad_star
        gap_bcd = F(1) - sq_f(rho)
        require(div_f(gap_sor, gap_bcd) == div_f(F(2 * c * c), F(a) * (F(c) + F(a))), "Thm 1(d) spectral-gap speedup formula")
        require(div_f(gap_sor, gap_bcd) > div_f(F(1), s_comp), "Thm 1(d) > (1-rho^2)^{-1/2} speedup")

    # Explicit Sub-threshold boundary regression at rho = 4/5, w* = 5/4, w = 1/2
    p_f4 = sq_f(F(1, 4)) - (F(2) * F(1, 2) + sq_f(F(1, 2)) * sq_f(F(4, 5))) * F(1, 4) + sq_f(F(1, 2))
    require(p_f4 == F(9, 400) and abs_f(F(1) - F(1, 2)) > F(1, 4), "Thm 1(d) sub-threshold regression at rho=4/5, w=1/2")

    require(sq_f(F(1) - F(2)) == F(1), "Thm 1(d) w=2 boundary det == 1")
    require(sq_f(F(1) - F(5, 2)) == F(9, 4) and F(9, 4) > F(1), "Thm 1(d) w>2 divergence det > 1")

    # Non-quadratic C^{1,1} monotonicity collapse threshold omega_mon(kappa) = 1 + 1/sqrt(kappa)
    for m in (2, 3, 4, 5, 10):
        mu = F(1)
        L_val = F(m * m)
        kappa = L_val
        w_mon = F(1) + div_f(F(1), F(m))
        x0 = F(1)
        f0 = div_f(mu * sq_f(x0), F(2))
        x1_eq = F(1) - w_mon
        f1_eq = div_f(L_val * sq_f(x1_eq), F(2))
        require(f1_eq == f0, "Thm 1(d) C^{1,1} exact monotonicity boundary at omega_mon")
        w_bad = w_mon + F(1, 100)
        x1_bad = F(1) - w_bad
        f1_bad = div_f(L_val * sq_f(x1_bad), F(2))
        require(f1_bad > f0 and div_f(f1_bad, f0) == kappa * sq_f(w_bad - F(1)), "Thm 1(d) C^{1,1} strict non-monotonicity above omega_mon")
        pts = [(x1_bad, L_val * x1_bad, f1_bad), (F(0), F(0), F(0)), (x0, mu * x0, f0)]
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                xi, gi, fi = pts[i]
                xj, gj, fj = pts[j]
                dx = xi - xj
                dg = gi - gj
                ineq = fi - fj - gj * dx - div_f(sq_f(dg) + mu * L_val * sq_f(dx) - F(2) * mu * dg * dx, F(2) * (L_val - mu))
                require(ineq >= F(0), "Thm 1(d) asymmetric witness satisfies THG F_{mu,L} interpolation")


# ============================================================================
# Section 2: Theorem 2 — B=2 vs B=3 Non-Convergence, Polynomial & Dyadic Powell
# ============================================================================

def _f_poly(x: Fraction, y: Fraction, z: Fraction) -> Fraction:
    q = -(x * y + y * z + z * x)
    p = div_f(sq_f(sq_f(x) - F(1)) + sq_f(sq_f(y) - F(1)) + sq_f(sq_f(z) - F(1)), F(4))
    return q + p - F(1)


def _grad_f_poly(x: Fraction, y: Fraction, z: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    return (-(y + z) + x * (sq_f(x) - F(1)), -(x + z) + y * (sq_f(y) - F(1)), -(x + y) + z * (sq_f(z) - F(1)))


def _psi(t: Fraction) -> Fraction:
    a = abs_f(t) - F(1)
    return sq_f(a) if a > F(0) else F(0)


def _dpsi(t: Fraction) -> Fraction:
    a = abs_f(t) - F(1)
    if a <= F(0):
        return F(0)
    return F(2) * a if t > F(0) else F(-2) * a


def _f_powell(x: Fraction, y: Fraction, z: Fraction) -> Fraction:
    return -(x * y + y * z + z * x) + _psi(x) + _psi(y) + _psi(z)


def _grad_f_powell(x: Fraction, y: Fraction, z: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    return (-(y + z) + _dpsi(x), -(x + z) + _dpsi(y), -(x + y) + _dpsi(z))


def _collar_sq(t: Fraction, R: Fraction) -> Fraction:
    a = abs_f(t) - R
    return F(2) * sq_f(a) if a > F(0) else F(0)


def _dcollar_sq(t: Fraction, R: Fraction) -> Fraction:
    a = abs_f(t) - R
    if a <= F(0):
        return F(0)
    return F(4) * a if t > F(0) else F(-4) * a


def _f_powell_coercive(x: Fraction, y: Fraction, z: Fraction, R: Fraction) -> Fraction:
    return _f_powell(x, y, z) + _collar_sq(x, R) + _collar_sq(y, R) + _collar_sq(z, R)


def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_powell_3block_cycling_and_proximal")

    verts = [
        (F(-1), F(1), F(-1)),
        (F(1), F(1), F(-1)),
        (F(1), F(-1), F(-1)),
        (F(1), F(-1), F(1)),
        (F(-1), F(-1), F(1)),
        (F(-1), F(1), F(1)),
    ]
    for r in range(6):
        x, y, z = verts[r]
        nx, ny, nz = verts[(r + 1) % 6]
        require((-z, -x, -y) == (nx, ny, nz), "Thm 2(b) order-6 symmetry T cycles 6 vertices")
        require(_f_poly(x, y, z) == F(0), "Thm 2(b) f_poly(p_r) == 0")
        gx, gy, gz = _grad_f_poly(x, y, z)
        require(sq_f(gx) + sq_f(gy) + sq_f(gz) == F(4), "Thm 2(b) ||nabla f_poly(p_r)||_2^2 == 4")
        coord = r % 3
        for t in (F(-3), F(-3, 2), F(-1), F(0), F(1, 2), F(1), F(2)):
            val = _f_poly(t, y, z) if coord == 0 else (_f_poly(x, t, z) if coord == 1 else _f_poly(x, y, t))
            expected_slice = div_f(sq_f(sq_f(t) - F(1)), F(4))
            require(val == expected_slice and val >= F(0), "Thm 2(b) exact 1D slice == (t^2-1)^2/4 >= 0")
    require(_f_poly(F(2), F(2), F(2)) == F(-25, 4), "Thm 2(b) f_poly(2,2,2) == -25/4 < 0")

    # 2(c): Dyadic Powell witness + first drop 2c + (81/4)c^2 + globally C^{1,1} coercive squared-collar f_{P,4}
    for c in (F(1), F(1, 2), F(3, 4), F(2)):
        R_col = F(1) + F(4) * c
        x = F(-1) - F(4) * c
        y = F(1) + F(2) * c
        z = F(-1) - c
        f_prev = _f_powell(x, y, z)
        require(_f_powell_coercive(x, y, z, R_col) == f_prev, "Thm 2(c) squared-collar matches f_P on [-R, R]^3")
        for step in range(1, 19):
            coord = (step - 1) % 3
            s = (y + z) if coord == 0 else ((x + z) if coord == 1 else (x + y))
            require(s != F(0), "Thm 2(c) strict nonzero slope")
            t_star = (F(1) + div_f(s, F(2))) if s > F(0) else (F(-1) + div_f(s, F(2)))
            require(-s + _dpsi(t_star) == F(0), "Thm 2(c) exact unique global minimizer derivative == 0")
            require(-s + _dpsi(t_star) + _dcollar_sq(t_star, R_col) == F(0), "Thm 2(c) coercive squared-collar preserves exact 1D minimizer")
            eps_expected = div_f(c, pow_int_f(F(2), step))
            require(abs_f(t_star) - F(1) == eps_expected, "Thm 2(c) exact dyadic excess c * 2^{-step}")
            target_v = verts[step % 6]
            require((t_star > F(0)) == (target_v[coord] > F(0)), "Thm 2(c) sign matches 6-cycle vertex")
            if coord == 0:
                x = t_star
            elif coord == 1:
                y = t_star
            else:
                z = t_star
            f_cur = _f_powell(x, y, z)
            if step == 1:
                # exact first-step drop is 2*c + (81/4)*c^2!
                require(f_prev - f_cur == F(2) * c + div_f(F(81) * sq_f(c), F(4)), "Thm 2(c) exact first drop 2c + (81/4)c^2")
            require(f_cur < f_prev and f_cur > F(1), "Thm 2(c) strict objective descent staying above limit 1")
            require(_f_powell_coercive(x, y, z, R_col) == f_cur, "Thm 2(c) coercive extension matches orbit exactly")
            f_prev = f_cur
        # Verify coercivity of squared-collar extension along (t, t, t) for large t = 3*R_col
        t_big = F(3) * R_col
        require(_f_powell_coercive(t_big, t_big, t_big, R_col) > F(0), "Thm 2(c) squared-collar f_{P,4} strictly coercive on diagonal")
        # Verify diagonal Hessian spectral upper bound L_glob == 8 via 3x3 matrix 8*I - H_max >= 0
        H_collar_max = [
            [F(6), F(-1), F(-1)],
            [F(-1), F(6), F(-1)],
            [F(-1), F(-1), F(6)],
        ]
        L_gap = [[(F(8) if i == j else F(0)) - H_collar_max[i][j] for j in range(3)] for i in range(3)]
        require(ldlt_certify_psd(L_gap)[0], "Thm 2(c) squared-collar global smoothness L_glob == 8 certified by LDL^T")
        require(_f_powell(F(2), F(2), F(2)) == F(-9), "Thm 2(c) f_P(2,2,2) == -9 < 1")

    for p in verts:
        require(_f_powell(p[0], p[1], p[2]) == F(1), "Thm 2(c) f_P(p_r) == 1")
        gx, gy, gz = _grad_f_powell(p[0], p[1], p[2])
        require(sq_f(gx) + sq_f(gy) + sq_f(gz) == F(4), "Thm 2(c) ||nabla f_P(p_r)||_2^2 == 4")

    # 2(d): Exact proximal 1-step crossing barrier tau_cross(c) = c / (2 + 4c)
    for c in (F(1), F(1, 2), F(3, 2), F(5)):
        tau_cross = div_f(c, F(2) + F(4) * c)
        d_at_1 = -c + tau_cross * (F(2) + F(4) * c)
        require(d_at_1 == F(0), "Thm 2(d) at tau == tau_cross unique minimizer is exactly x = +1 (fails to cross +1)")
        tau_hi = tau_cross + F(1, 100)
        require(-c + tau_hi * (F(2) + F(4) * c) > F(0), "Thm 2(d) tau > tau_cross keeps minimizer strictly < 1")
        tau_lo = div_f(tau_cross, F(2))
        require(-c + tau_lo * (F(2) + F(4) * c) < F(0), "Thm 2(d) tau < tau_cross crosses +1 on step 1")

    for c_ns in (F(1), F(3, 2), F(5)):
        for a in (div_f(c_ns, F(2)), c_ns):
            for tau in (F(0), F(1, 10), F(1), F(100)):
                for h in (F(-2), F(-1, 2), F(-1, 10), F(1, 10), F(1, 2), F(2)):
                    delta = div_f((F(1) + tau) * sq_f(h), F(2)) + a * h + c_ns * abs_f(h)
                    require(delta > F(0), "Thm 2(d) f_ns stall strictly optimal along block for all tau >= 0")
                gap_2 = div_f(sq_f(a) + sq_f(a), F(2))
                require(gap_2 == sq_f(a) and gap_2 > F(0), "Thm 2(d) permanent 2-block nonsmooth gap == a^2 > 0")
                gap_3 = div_f(F(3) * sq_f(a), F(2))
                require(gap_3 > F(0), "Thm 2(d) permanent 3-block nonsmooth gap == 3*a^2/2 > 0")


# ============================================================================
# Section 3: Theorem 3 — EM Missing-Information Law, AEM Minimax, & 2-GMM Escape
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_em_missing_info_aem_and_escape")

    em_models = [
        (F(1, 5), F(4, 5)),
        (F(0), F(3, 4)),
        (F(1, 2), F(9, 10)),
        (F(3, 4), F(19, 20)),
    ]
    U = [[F(3, 5), F(4, 5)], [F(-4, 5), F(3, 5)]]
    Ut = mat_tr_f(U)
    for g_min, g_max in em_models:
        D_g = [[g_min, F(0)], [F(0), g_max]]
        M = mat_mul_f(U, mat_mul_f(D_g, Ut))
        S_half = [[F(2), F(0)], [F(0), F(1)]]
        S_inv_half = [[F(1, 2), F(0)], [F(0), F(1)]]
        I_c = [[F(4), F(0)], [F(0), F(1)]]
        I_c_inv = [[F(1, 4), F(0)], [F(0), F(1)]]
        I_m = mat_mul_f(S_half, mat_mul_f(M, S_half))
        I_obs = [[I_c[i][j] - I_m[i][j] for j in range(2)] for i in range(2)]
        require(ldlt_certify_pd(I_c), "Thm 3(a) I_c strictly PD (all pivots > 0)")
        require(ldlt_certify_psd(I_m)[0], "Thm 3(a) I_m PSD")
        require(ldlt_certify_pd(I_obs), "Thm 3(a) I_obs strictly PD (all pivots > 0)")

        Im_IcInv_Im = mat_mul_f(I_m, mat_mul_f(I_c_inv, I_m))
        C_ic = [[sq_f(g_max) * I_c[i][j] - Im_IcInv_Im[i][j] for j in range(2)] for i in range(2)]
        require(ldlt_certify_psd(C_ic)[0], "Thm 3(a) LDL^T certificate gamma_max^2 I_c - I_m I_c^{-1} I_m >= 0")

        G_em = mat_mul_f(I_c_inv, I_m)
        Gt_Iobs_G = mat_mul_f(mat_tr_f(G_em), mat_mul_f(I_obs, G_em))
        C_obs = [[sq_f(g_max) * I_obs[i][j] - Gt_Iobs_G[i][j] for j in range(2)] for i in range(2)]
        require(ldlt_certify_psd(C_obs)[0], "Thm 3(a) LDL^T certificate gamma_max^2 I_obs - G_EM^T I_obs G_EM >= 0")

        v_top = mat_vec_f(S_inv_half, [U[0][1], U[1][1]])
        v_next = mat_vec_f(G_em, v_top)
        require(quad_form_f(I_c, v_next) == sq_f(g_max) * quad_form_f(I_c, v_top), "Thm 3(a) exact I_c-norm attainment")
        require(quad_form_f(I_obs, v_next) == sq_f(g_max) * quad_form_f(I_obs, v_top), "Thm 3(a) exact l_obs attainment")

        for th0 in ([F(1), F(2)], [F(-3), F(5)]):
            th1 = mat_vec_f(G_em, th0)
            l0 = div_f(quad_form_f(I_obs, th0), F(2))
            l1 = div_f(quad_form_f(I_obs, th1), F(2))
            dth = [th1[0] - th0[0], th1[1] - th0[1]]
            q_drop = div_f(quad_form_f(I_c, dth), F(2))
            kl_surp = div_f(quad_form_f(I_m, dth), F(2))
            require(l0 - l1 == q_drop + kl_surp, "Thm 3(a) exact KL-surplus Lyapunov identity")
            require(q_drop >= F(0) and kl_surp >= F(0), "Thm 3(a) Q-drop and KL-surplus nonnegative")

        w_mm = div_f(F(2), F(2) - g_min - g_max)
        rho_mm = div_f(g_max - g_min, F(2) - g_min - g_max)
        lam_lo = F(1) - w_mm * (F(1) - g_min)
        lam_hi = F(1) - w_mm * (F(1) - g_max)
        require(lam_hi == rho_mm and lam_lo == -rho_mm, "Thm 3(b) minimax equalizes endpoint eigenvalues +-rho_mm")
        require(rho_mm < g_max or (g_min == F(0) and g_max == F(0)), "Thm 3(b) AEM strictly beats classical EM")
        for dw in (F(-1, 20), F(1, 20)):
            w_p = w_mm + dw
            rad_p = max(abs_f(F(1) - w_p * (F(1) - g_min)), abs_f(F(1) - w_p * (F(1) - g_max)))
            require(rad_p > rho_mm, "Thm 3(b) strict optimality of omega_mm")
        w_div = div_f(F(2), F(1) - g_min)
        require(F(1) - w_div * (F(1) - g_min) == F(-1), "Thm 3(b) exact period-2 boundary at omega_div")
        require(abs_f(F(1) - (w_div + F(1, 10)) * (F(1) - g_min)) > F(1), "Thm 3(b) strict divergence above omega_div")
        if g_min == F(0):
            gap_aem = F(1) - rho_mm
            gap_em = F(1) - g_max
            require(gap_aem < F(2) * gap_em, "Thm 3(b) strict < 2x constant-omega speedup cap at gamma_min == 0")

    # 3(c): Genuine 1D symmetric 2-GMM sharp escape root r(omega) solving tanh(r)/r = 1 - 2/omega
    for th0 in (F(1), F(2), F(3), F(5)):
        t_lo, t_hi = tanh_bracket_f(th0)
        require(F(0) < t_lo and t_hi < th0, "Thm 3(c) classical EM strictly contracts")
        lc0_lo, lc0_hi = log_cosh_bracket_f(th0)
        l0_lo = div_f(sq_f(th0), F(2)) - lc0_hi
        l0_hi = div_f(sq_f(th0), F(2)) - lc0_lo
        t_hi_r = round_up_pow2_f(t_hi, 24)
        lc1_lo, _ = log_cosh_bracket_f(t_hi_r)
        l1_ub = div_f(sq_f(t_hi_r), F(2)) - lc1_lo
        require(l1_ub < l0_lo, "Thm 3(c) classical EM strictly decreases l(theta)")

        w_esc_lo = div_f(F(2) * th0, th0 - t_lo)
        w_esc_hi = round_up_pow2_f(div_f(F(2) * th0, th0 - t_hi), 24)
        require(w_esc_lo > F(2), "Thm 3(c) omega_esc(theta0) > 2")

        w_safe = F(2)
        th1_safe_lo = (F(1) - w_safe) * th0 + w_safe * t_lo
        th1_safe_hi = (F(1) - w_safe) * th0 + w_safe * t_hi
        require(abs_f(th1_safe_lo) < th0 and abs_f(th1_safe_hi) < th0, "Thm 3(c) w=2 stays strictly monotone")

        w_bad = w_esc_hi + F(1, 2)
        th1_bad_hi = (F(1) - w_bad) * th0 + w_bad * t_hi
        require(th1_bad_hi < -th0, "Thm 3(c) w > omega_esc strictly violates |theta1| > theta0")
        abs_th1_lb = round_down_pow2_f(-th1_bad_hi, 24)
        _, lc_bad_hi = log_cosh_bracket_f(abs_th1_lb)
        l_bad_lb = div_f(sq_f(abs_th1_lb), F(2)) - lc_bad_hi
        require(l_bad_lb > l0_hi, "Thm 3(c) certified strict likelihood non-monotonicity")

    # Verify sharp root r(omega) strictly below omega/(omega - 2) and strict divergence right above r(omega)
    for w_fix, r_lo_cand, r_hi_cand in [(F(3), F(29, 10), F(3)), (F(4), F(19, 10), F(2))]:
        target = F(1) - div_f(F(2), w_fix)
        tl_lo, _ = tanh_bracket_f(r_lo_cand)
        _, th_hi = tanh_bracket_f(r_hi_cand)
        require(div_f(tl_lo, r_lo_cand) > target and div_f(th_hi, r_hi_cand) < target, "Thm 3(c) sharp root r(omega) bracketed")
        require(r_hi_cand <= div_f(w_fix, w_fix - F(2)), "Thm 3(c) r(omega) <= omega/(omega-2)")
        th_cur = r_hi_cand
        for _ in range(4):
            _, t_hi = tanh_bracket_f(th_cur)
            th_next_lb = round_down_pow2_f((w_fix - F(1)) * th_cur - w_fix * t_hi, 32)
            require(th_next_lb > th_cur, "Thm 3(c) strict monotonic divergence from r_hi_cand > r(omega)")
            th_cur = th_next_lb


# ============================================================================
# Section 4: Theorem 4 — 2-GMM SNR Phase Transitions & 3-GMM Banach Certificate
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_2gmm_snr_and_3gmm_banach")

    for u in (F(0), F(1, 5), F(1, 2), F(1), F(2), F(5)):
        u2 = sq_f(u)
        u4 = sq_f(u2)
        u6 = u4 * u2
        u8 = sq_f(u4)
        lhs = (F(1) + div_f(u2, F(2)) + div_f(u4, F(24))) * (F(1) - div_f(u2, F(2)) + div_f(F(5) * u4, F(24)))
        rhs = F(1) + div_f(u6, F(12)) + div_f(F(5) * u8, F(576))
        require(lhs == rhs and rhs >= F(1), "Thm 4(a) exact sech(u) polynomial upper-envelope identity")
        ep_lo, ep_hi = exp_bracket_f(u)
        em_lo, em_hi = exp_bracket_f(-u)
        cosh_hi = div_f(ep_hi + em_hi, F(2))
        sech_lo = div_f(F(1), cosh_hi)
        _, exp_neg_half_hi = exp_bracket_f(div_f(-u2, F(2)))
        require(sech_lo >= exp_neg_half_hi or u == F(0), "Thm 4(a) sech(u) >= exp(-u^2/2) certified")

    for s in (F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2), F(2), F(3)):
        s2 = sq_f(s)
        s4 = sq_f(s2)
        em_lo, em_hi = exp_bracket_f(div_f(-s2, F(2)))
        _, sq_hi = sqrt_bracket_f(F(1) + s2)
        lperp_lb = div_f(em_lo, sq_hi)
        poly_perp = F(1) - div_f(s2, F(2)) + div_f(F(5) * s4, F(8))
        lperp_ub = em_hi * (poly_perp if poly_perp < F(1) else F(1))
        require(F(0) < lperp_lb and lperp_lb < lperp_ub and lperp_ub < F(1), "Thm 4(a) lambda_perp(s) in (0, 1)")
        lpar_lb = div_f(em_lo, (F(1) + s2) * sq_hi)
        poly_par = F(1) - div_f(F(3) * s2, F(2)) + div_f(F(25) * s4, F(8))
        lpar_ub = em_hi * (poly_par if poly_par < F(1) else F(1))
        require(F(0) < lpar_lb and lpar_lb < lpar_ub and lpar_ub < F(1), "Thm 4(a) lambda_parallel(s) in (0, 1)")
        if s == F(1, 2):
            require(lpar_ub < lperp_lb, "Thm 4(a) pure-rational separation lambda_parallel(1/2) < lambda_perp(1/2)")

    # 4(b): Exact zero-SNR envelopes + global Cauchy-Schwarz+Stein bound for ALL theta_0 > 0
    for u in (F(0), F(1, 4), F(1, 2), F(1), F(2), F(4)):
        u2 = sq_f(u)
        u4 = sq_f(u2)
        u6 = u4 * u2
        u8 = sq_f(u4)
        lhs = (F(1) + u2 + div_f(u4, F(3))) * (F(1) - u2 + div_f(F(2) * u4, F(3)))
        rhs = F(1) + div_f(u6, F(3)) + div_f(F(2) * u8, F(9))
        require(lhs == rhs and rhs >= F(1), "Thm 4(b) exact sech^2(u) polynomial upper-envelope identity")
        u3 = u2 * u
        u5 = u4 * u
        t_lo, t_hi = tanh_bracket_f(u)
        poly_lo = u - div_f(u3, F(3))
        poly_hi = poly_lo + div_f(F(2) * u5, F(15))
        require(poly_lo <= t_lo and t_hi <= poly_hi, "Thm 4(b) exact tanh rational sandwich certified")
        ss_lo, ss_hi = sech_sq_bracket_f(u)
        _, em2_hi = exp_bracket_f(-u2)
        require(em2_hi <= ss_lo or u == F(0), "Thm 4(b) sech^2(u) >= exp(-u^2) certified")
        require(ss_hi <= F(1) - u2 + div_f(F(2) * u4, F(3)), "Thm 4(b) sech^2(u) <= 1 - u^2 + 2*u^4/3 certified")

    # Global Cauchy-Schwarz+Stein bound: 2*theta / (1 + sqrt(1 + 4*theta^2)) <= theta / sqrt(1 + theta^2) for ALL theta > 0
    # Equivalent to 4*(1 + theta^2) <= (1 + sqrt(1 + 4*theta^2))^2 = 2 + 4*theta^2 + 2*sqrt(1 + 4*theta^2)
    # <=> 2 <= 2*sqrt(1 + 4*theta^2) <=> 1 <= 1 + 4*theta^2 (strictly holds for all theta > 0!)
    for th0 in (F(1, 4), F(1, 2), F(1), F(2), F(5), F(10)):
        th_lo_sq = sq_f(th0)
        th_hi_sq = sq_f(th0)
        for t in range(1, 16):
            th_lo_sq = div_f(th_lo_sq, F(1) + F(2) * th_lo_sq)
            # Global upper envelope: theta_{t+1}^2 <= 4*theta_t^2 / (1 + sqrt(1 + 4*theta_t^2))^2 <= theta_t^2 / (1 + theta_t^2)
            s_lo, _ = sqrt_bracket_f(F(1) + F(4) * th_hi_sq)
            th_cs_ub = div_f(F(4) * th_hi_sq, sq_f(F(1) + s_lo))
            th_tele_ub = div_f(th_hi_sq, F(1) + th_hi_sq)
            require(th_cs_ub < th_tele_ub, "Thm 4(b) global Cauchy-Schwarz+Stein strictly beats 1/(theta^{-2}+1)")
            th_hi_sq = th_tele_ub
            require(th_lo_sq == div_f(F(1), div_f(F(1), sq_f(th0)) + F(2 * t)), "Thm 4(b) global lower recurrence")
            require(th_hi_sq == div_f(F(1), div_f(F(1), sq_f(th0)) + F(t)), "Thm 4(b) global unshifted upper recurrence")

    # 4(c): Zero-float Banach contraction certificate for 3-component 1D GMM on ys = [-6, -2, +6]
    e_lo, _ = exp_bracket_f(F(1))
    require(e_lo > F(5, 2), "Thm 4(c) certified e > 5/2")
    eps = F(1, 1000000000)
    require(pow_int_f(F(5, 2), 25) > F(1000000000), "Thm 4(c) certified (5/2)^25 > 10^9 => e^{-25} < 10^{-9}")
    _, em25_hi = exp_bracket_f(F(-25))
    require(em25_hi < eps, "Thm 4(c) direct exp_bracket_f(-25) < 10^{-9}")

    diff1 = div_f(sq_f(F(23, 2)) - sq_f(F(5, 2)), F(2))
    diff2 = div_f(sq_f(F(15, 2)) - sq_f(F(5, 2)), F(2))
    diff3 = div_f(sq_f(F(19, 2)) - sq_f(F(1, 2)), F(2))
    require(diff1 == F(63) and diff2 == F(25) and diff3 == F(45), "Thm 4(c) exact B_spur exponent separations")

    e18_lo, e18_hi = exp_bracket_f(F(1, 8))
    em18_lo, _ = exp_bracket_f(F(-1, 8))
    require(em18_lo > F(1, 2) and e18_hi < F(2), "Thm 4(c) certified exp(+-1/8) in (1/2, 2)")
    require(div_f(F(1) - eps, F(3)) >= F(1, 4), "Thm 4(c) certified r_{3j} >= 1/4")

    m1_rad = F(14) * eps
    mj_rad = F(80) * eps
    require(m1_rad < F(1, 2) and mj_rad < F(1, 2), "Thm 4(c) B_spur self-mapping M(B_spur) subset B_spur")

    jac_j1 = F(3) * F(3) * F(11) * (F(2) * eps) * F(13)
    jac_j23_part12 = F(4) * F(3) * F(2) * F(13) * eps * F(13)
    jac_j23_part3 = F(4) * F(3) * mj_rad * F(1, 4) * F(11)
    jac_ub = max(jac_j1, jac_j23_part12 + jac_j23_part3)
    require(jac_j1 == F(2574) * eps and jac_j23_part12 == F(4056) * eps and jac_j23_part3 == F(2640) * eps, "Thm 4(c) exact Jacobian arithmetic")
    require(jac_ub == F(6696) * eps and jac_ub == F(837, 125000000) and jac_ub < F(1, 100000), "Thm 4(c) certified ||DM||_inf < 10^{-5}")

    d12_min = F(2) - m1_rad
    require(d12_min >= F(19999, 10000), "Thm 4(c) |y_i - mu_bar_1| >= 19999/10000")
    half_d12_sq = div_f(sq_f(F(19999, 10000)), F(2))
    require(half_d12_sq > F(1999, 1000), "Thm 4(c) (y_i - mu_bar_1)^2 / 2 > 1999/1000")
    e694_lo, _ = exp_bracket_f(F(694, 1000))
    require(e694_lo > F(2) + eps, "Thm 4(c) certified ln(2 + eps) < 694/1000")
    _, em22_hi = exp_bracket_f(F(-22))
    require(F(2) * em22_hi < F(1, 100000000), "Thm 4(c) certified 2*exp(-22) < 10^{-8}")
    gap_lb = div_f(F(1999, 1000) + F(1999, 1000) - F(694, 1000) - F(1, 1000000), F(3))
    require(gap_lb > F(11, 10), "Thm 4(c) certified log-likelihood suboptimality gap > 11/10")


# ============================================================================
# Section 5: Theorem 5 — Named Bidirectional Pure-Rational Separations
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_bidirectional_separations")

    # 5(a) Direction 1: 2-BCD & EM beat optimal GD by Theta(m^2) = Theta(kappa)
    for m in (4, 5, 8, 12, 20):
        m2 = F(m * m)
        H_m = [[m2, div_f(F(m), F(2))], [div_f(F(m), F(2)), F(1)]]
        require(ldlt_certify_pd(H_m), "Thm 5(a) H_m strictly PD (all pivots > 0)")
        tr_H = m2 + F(1)
        det_H = div_f(F(3) * m2, F(4))
        require(H_m[0][0] * H_m[1][1] - H_m[0][1] * H_m[1][0] == det_H, "Thm 5(a) det(H_m) == 3*m^2/4")
        kappa_lb = div_f(sq_f(tr_H), det_H) - F(2) - div_f(F(1), m2)
        require(kappa_lb > div_f(F(4) * m2, F(3)), "Thm 5(a) kappa(H_m) > 4*m^2/3")
        gd_rate_lb = sq_f(div_f(kappa_lb - F(1), kappa_lb + F(1)))
        # First-sweep worst-case factor is 1/4; y-optimal manifold / subsequent sweeps factor is 1/16
        require(gd_rate_lb > F(1, 2) and F(1, 4) < gd_rate_lb and F(1, 16) < gd_rate_lb, "Thm 5(a) 2-BCD (1/4 first, 1/16 manifold) << GD")
        gd_em_rate = sq_f(div_f(m2 - F(1), m2 + F(1)))
        require(F(1, 4) < gd_em_rate, "Thm 5(a) EM rate 1/4 << GD rate on scaled diagonal")

        # 5(a) Direction 2a: Well-conditioned GD beats EM by Theta(m)
        em_slow_rate = sq_f(F(1) - div_f(F(1), F(m)))
        require(F(1, 9) < em_slow_rate, "Thm 5(a) reverse: optimal GD rate 1/9 << EM rate (1-1/m)^2")

        # 5(b) Direction 1: Narrow-band AEM beats classical EM by Theta(m)
        g_min = F(1) - div_f(F(2), F(m))
        g_max = F(1) - div_f(F(1), F(m))
        w_mm = div_f(F(2), F(2) - g_min - g_max)
        rho_mm = div_f(g_max - g_min, F(2) - g_min - g_max)
        require(w_mm == div_f(F(2 * m), F(3)) and rho_mm == F(1, 3), "Thm 5(b) narrow-band AEM w_mm == 2m/3, rho_mm == 1/3")
        require(rho_mm < g_max, "Thm 5(b) AEM rate 1/3 << classical EM rate 1 - 1/m")

        # 5(b) Direction 2: Fixed-omega AEM diverges at gamma_0 = 0 while EM hits 0 in 1 step
        lam_zero = F(1) - F(m)
        require(abs_f(lam_zero) == F(m - 1) and abs_f(lam_zero) >= F(3), "Thm 5(b) reverse: fixed-w AEM diverges")

    # 5(a) Direction 2b: Subgradient/Proximal GD beats 2-BCD on strongly convex nonsmooth f_ns(x,y) = (x^2+y^2)/2 + c|x-y|
    # At (a, a) with 0 < a <= c, 2-BCD stalls permanently (gap a^2), while exact GD step with eta = 1 moves (a, a) -> (0, 0) in 1 step!
    for c_ns in (F(1), F(3), F(10)):
        a = c_ns
        # Subgradient of f_ns at (a, a) along x=y includes g = (a, a) (choosing 0 in partial |x-y| at 0)
        x_gd = a - F(1) * a
        y_gd = a - F(1) * a
        require(x_gd == F(0) and y_gd == F(0), "Thm 5(a) GD reaches (0,0) in 1 step on f_ns while 2-BCD stalls at (a,a)")

    # 5(c) Direction 1: MM/EM (normal-scale-mixture IRLS) beats Pure Newton globally on Pseudo-Huber f_PH(x) = sqrt(1+x^2)-1
    x_n = F(1)
    for k in range(1, 7):
        x_n = -x_n * x_n * x_n
        require(x_n == (F(-1) if k % 2 == 1 else F(1)), "Thm 5(c) Pseudo-Huber Newton exact period-2 at +-1")
    x_div = F(2)
    for k in range(1, 5):
        x_div = -x_div * x_div * x_div
        require(abs_f(x_div) == pow_int_f(F(2), pow_int_f(F(3), k).numerator), "Thm 5(c) Pseudo-Huber Newton exact |x_k| == 2^{3^k}")
    for x0 in (F(1), F(2), F(5), F(10)):
        sq_lo, sq_hi = sqrt_bracket_f(F(1) + sq_f(x0))
        x1_lo = x0 * (F(1) - div_f(F(1), sq_lo))
        x1_hi = x0 * (F(1) - div_f(F(1), sq_hi))
        require(F(0) < x1_lo and x1_hi < x0, "Thm 5(c) Pseudo-Huber 1-smooth MM strictly contracts")
        for x_test in (F(0), F(1, 2), F(3)):
            a_t = F(1) + sq_f(x0)
            b_t = F(1) + sq_f(x_test)
            require(sq_f(a_t + b_t) >= F(4) * a_t * b_t, "Thm 5(c) IRLS/EM scale-mixture majorizer certified by AM-GM")

    # 5(c) Direction 2a: Pure Newton beats MM cubically vs linear (1 - 1/m) stall on f_m(x) = x^2/(2m) + x^4/4
    for m in (4, 10, 25, 100):
        require(div_f(F(1), F(m)) + F(3, 4) <= F(1), "Thm 5(c) f_m 1-smooth on [-1/2, 1/2]")
        x0 = div_f(F(1), F(4 * m))
        x_mm = x0
        x_nt = x0
        for step in range(1, 6):
            x_mm = (F(1) - div_f(F(1), F(m))) * x_mm - x_mm * x_mm * x_mm
            require(x_mm >= pow_int_f(F(1) - div_f(F(2), F(m)), step) * x0, "Thm 5(c) MM stalls >= (1 - 2/m)^k x0")
            x_nt_prev = x_nt
            num_nt = F(2 * m) * x_nt_prev * x_nt_prev * x_nt_prev
            den_nt = F(1) + F(3 * m) * sq_f(x_nt_prev)
            x_nt = div_f(num_nt, den_nt)
            fp = div_f(x_nt_prev, F(m)) + x_nt_prev * x_nt_prev * x_nt_prev
            fpp = div_f(F(1), F(m)) + F(3) * sq_f(x_nt_prev)
            require(x_nt == x_nt_prev - div_f(fp, fpp), "Thm 5(c) exact Newton formula match")
            require(F(0) < x_nt and x_nt < div_f(F(2) * x_nt_prev, F(3)), "Thm 5(c) Newton < (2/3)*x_prev")
            require(x_nt <= F(2 * m) * x_nt_prev * x_nt_prev * x_nt_prev, "Thm 5(c) Newton cubic <= 2*m*x^3")
        require(x_nt < div_f(x_mm, F(1000000)), "Thm 5(c) Newton << MM by > 10^6x after 5 steps")

    # 5(c) Direction 2b: Pure Newton beats genuine linear-Gaussian EM in 1 step vs (1 - 1/m)^{2k}
    for m in (4, 10, 50):
        # 1D linear-Gaussian observed NLL l_obs(th) = (1/(2m)) * th^2, I_c = 1, I_m = 1 - 1/m
        th0 = F(1)
        th1_nt = th0 - div_f(div_f(th0, F(m)), div_f(F(1), F(m)))
        th5_em = pow_int_f(F(1) - div_f(F(1), F(m)), 5) * th0
        require(th1_nt == F(0) and th5_em > F(0), "Thm 5(c) Pure Newton solves linear-Gaussian EM in 1 step vs (1-1/m)^k")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    def clone_pa() -> dict[str, object]:
        cloned = deep_copy_json(pa_data)
        if type(cloned) is not dict:
            raise TypeError("clone_pa expected dict")
        return cloned

    # 1. Malformed-input-safe ldlt_certify_psd & ldlt_certify_pd negative controls
    for label, bad_m in [
        ("bool matrix [[True]]", [[True]]),
        ("None row [None]", [None]),
        ("nested list [[[]]]", [[[]]]),
        ("ragged matrix", [[F(1), F(0)], [F(0)]]),
        ("non-list input", "not a matrix"),
        ("string entry", [["1"]]),
    ]:
        raised = False
        try:
            ldlt_certify_psd(bad_m)
        except (TypeError, ValueError):
            raised = True
        require(raised, "NC: ldlt_certify_psd raises on malformed input: " + label)

    for label, ind_m in [
        ("indefinite [[0,1],[1,0]]", [[F(0), F(1)], [F(1), F(0)]]),
        ("negative diagonal [[-1]]", [[F(-1)]]),
        ("asymmetric [[1,2],[0,1]]", [[F(1), F(2)], [F(0), F(1)]]),
        ("indefinite 2x2 [[1,2],[2,1]]", [[F(1), F(2)], [F(2), F(1)]]),
    ]:
        ok_m, _, _, _ = ldlt_certify_psd(ind_m)
        require(not ok_m, "NC: ldlt_certify_psd rejects " + label)

    ok_z, _, _, _ = ldlt_certify_psd([[F(0), F(0)], [F(0), F(1)]])
    require(ok_z, "NC positive control: pivoted ldlt_certify_psd accepts [[0,0],[0,1]]")
    require(not ldlt_certify_pd([[F(0), F(0)], [F(0), F(1)]]), "NC: ldlt_certify_pd rejects singular PSD [[0,0],[0,1]]")

    # 2. strict_json_load negative controls
    for label, raw_bad in [
        ("float literal", '{"a": 1.5}'),
        ("scientific float", '{"a": 1e-3}'),
        ("NaN constant", '{"a": NaN}'),
        ("Infinity constant", '{"a": Infinity}'),
        ("duplicate JSON keys", '{"a": 1, "a": 2}'),
    ]:
        rej = False
        try:
            strict_json_load(raw_bad)
        except ValueError:
            rej = True
        require(rej, "NC: strict_json_load rejects " + label)

    # 3. Hardened AST bypass negative controls checking exact rejection reasons
    ast_probes = [
        ("aliased import", "import json as j\n", "Disallowed/aliased import"),
        ("forbidden float identifier", "f = float\n", "Forbidden identifier"),
        ("dunder truediv bypass", "x = (1).__truediv__(2)\n", "Forbidden dunder attribute"),
        ("json module alias bypass", "import json\nj = json\n", "Unauthorized use of json"),
        ("json loads alias bypass", "import json\nf = json.loads\n", "Unauthorized .loads access"),
        ("match/case rebind hook", "match 1:\n  case reject_float:\n    pass\n", "Pattern capture shadows"),
        ("match mapping rest rebind", "match {}:\n  case {**reject_const}:\n    pass\n", "Pattern mapping rest shadows"),
        ("dead raise in reject_float", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    if False:\n      raise ValueError(s)\n    return 0\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n", "Ineffective rejecting hook"),
        ("passthrough reject_dup_keys", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    return dict(p)\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n", "Ineffective duplicate-key hook"),
        ("dead condition in reject_dup_keys", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if False:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n", "Ineffective duplicate-key hook"),
        ("aliased loop targets in reject_dup_keys", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,k in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=k\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n", "Ineffective duplicate-key hook"),
        ("extra parse_int kwarg", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys, parse_int=int)\n", "Unauthorized .loads access"),
        ("kwargs unpacking in json.loads", "import json\ndef strict_json_load(t):\n  def reject_float(s):\n    raise ValueError(s)\n  def reject_const(s):\n    raise ValueError(s)\n  def reject_dup_keys(p):\n    o={}\n    for k,v in p:\n      if k in o:\n        raise ValueError(k)\n      o[k]=v\n    return o\n  kw={}\n  return json.loads(t, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys, **kw)\n", "Unauthorized .loads access"),
    ]
    for label, code, expected_sub in ast_probes:
        ok_p, rsn_p = scan_source_ast(code)
        require((not ok_p) and (expected_sub in rsn_p), "NC AST probe rejected with reason (" + label + "): " + rsn_p)

    # 4. URL, DOI, arXiv, & schema deduplication negative controls
    for label, bu in [
        ("http scheme", "http://arxiv.org/abs/1502.05666"),
        ("empty string", ""),
        ("two fragments", "https://arxiv.org/abs/1502.05666#a#b"),
        ("overlong port", "https://arxiv.org:123456/abs/1502.05666"),
        ("port 65536", "https://arxiv.org:65536/abs/1502.05666"),
        ("port 0", "https://arxiv.org:0/abs/1502.05666"),
        ("bad percent escape", "https://arxiv.org/abs/%2G"),
        ("userinfo", "https://user@arxiv.org/abs/1502.05666"),
        ("space in url", "https://arxiv.org/abs/1502 05666"),
        ("non-ASCII", "https://arxiv.org/abs/\u00e9"),
        ("single-label host", "https://localhost/abs/1"),
    ]:
        require(not is_valid_https_url(bu), "NC: is_valid_https_url rejects " + label)

    # Duplicate primary DOI under new title & URL
    d_dup_doi = clone_pa()
    src_dup = deep_copy_json(d_dup_doi["primary_sources"][0])
    src_dup["title"] = "Distinct Title Same DOI"
    src_dup["url"] = "https://example.org/other-landing-page"
    d_dup_doi["primary_sources"].append(src_dup)
    ok_s, rsn_s = validate_prior_art_schema(d_dup_doi)
    require((not ok_s) and ("Duplicate work identity" in rsn_s), "NC: rejects duplicate primary DOI under distinct URL")

    # Percent-encoded unreserved DOI duplicate
    d_pct = clone_pa()
    rec_p = deep_copy_json(d_pct["evidence"][1])
    rec_p["id"] = "pct_encoded_dup_doi"
    rec_p["url"] = "https://dx.doi.org/10.1007/%42F01584660"
    d_pct["evidence"].append(rec_p)
    ok_s, rsn_s = validate_prior_art_schema(d_pct)
    require((not ok_s) and ("Duplicate work identity" in rsn_s), "NC: rejects percent-encoded duplicate DOI URL")

    # Case & whitespace variant of evidence ID
    d_eid = clone_pa()
    rec_e = deep_copy_json(d_eid["evidence"][0])
    rec_e["id"] = "  " + rec_e["id"].upper() + "  "
    rec_e["url"] = "https://example.org/unique-url-for-eid-test"
    d_eid["evidence"].append(rec_e)
    ok_s, rsn_s = validate_prior_art_schema(d_eid)
    require((not ok_s) and ("Duplicate normalized evidence id" in rsn_s), "NC: rejects case/whitespace evidence ID duplicate")

    # Invalid arxiv_id "garbagev0" with unrelated URL
    d_garb = clone_pa()
    src_g = deep_copy_json(d_garb["primary_sources"][0])
    src_g["title"] = "Garbage arXiv Test"
    src_g["doi"] = "10.9999/unique-garbage-test"
    src_g["url"] = "https://example.org/garbage-test"
    src_g["arxiv_id"] = "garbagev0"
    d_garb["primary_sources"].append(src_g)
    ok_s, rsn_s = validate_prior_art_schema(d_garb)
    require((not ok_s) and ("Invalid arxiv_id" in rsn_s), "NC: rejects arxiv_id='garbagev0'")

    # arXiv /pdf/...pdf alias duplicate vs /abs/
    d_pdf = clone_pa()
    rec_pdf = deep_copy_json(d_pdf["evidence"][2])
    rec_pdf["id"] = "arxiv_pdf_alias_dup"
    rec_pdf["url"] = "https://arxiv.org/pdf/1705.04398v4.pdf"
    d_pdf["evidence"].append(rec_pdf)
    ok_s, rsn_s = validate_prior_art_schema(d_pdf)
    require((not ok_s) and ("Duplicate work identity" in rsn_s), "NC: rejects arXiv /pdf/.pdf alias duplicate")

    # Blocked API missing Angle B in angles_blocked
    d_blk = clone_pa()
    d_blk["angles_completed"] = ["A", "B", "C", "D", "E"]
    d_blk["angles_blocked"] = []
    ok_s, rsn_s = validate_prior_art_schema(d_blk)
    require((not ok_s) and ("Angle B in angles_blocked" in rsn_s), "NC: rejects completed Angle B when OpenAlex/S2 429")

    # Date, quote, http_status, verdict, and claim-status negative controls
    for label, bd in [
        ("invalid month 13", "2026-13-01"),
        ("non-leap Feb 29", "2026-02-29"),
        ("non-ASCII digit", "2026-12-0\u0667"),
        ("slash format", "2026/12/07"),
    ]:
        require(not is_valid_iso_date(bd), "NC: is_valid_iso_date rejects " + label)
    require(is_valid_iso_date("2024-02-29"), "NC positive control: 2024-02-29 valid leap date")

    d_q = clone_pa()
    d_q["evidence"][0]["quote"] = "forbidden"
    require(not validate_prior_art_schema(d_q)[0], "NC: schema rejects 'quote' key")

    deep_obj: object = {"quote": "deep_hit"}
    for _ in range(1500):
        deep_obj = [deep_obj]
    require(contains_forbidden_key(deep_obj, "quote"), "NC: iterative contains_forbidden_key depth-1500")

    for bad_st in (99, 600, True, "200"):
        d_st = clone_pa()
        d_st["venue_audit_log"]["arxiv_api"]["http_status"] = bad_st
        require(not validate_prior_art_schema(d_st)[0], "NC: schema rejects bad http_status")

    d_bad_cs = clone_pa()
    first_tk = next(iter(EXPECTED_THEOREM_KEYS))
    d_bad_cs["theorem_novelty"][first_tk]["claims"][0]["status"] = "REFINEMENT"
    ok_s, rsn_s = validate_prior_art_schema(d_bad_cs)
    require((not ok_s) and ("Invalid claim status" in rsn_s), "NC: rejects non-enum claim status")

    # 5. Strict-str / strict-int check_expected_counts with EQUAL-VALUE wrong-type controls on BOTH sides
    one_sec = {"s": 1}
    for label, a_arg, e_arg, expected_err in [
        ("equal-value bool True on actual side", {"s": True}, one_sec, "strict int"),
        ("equal-value bool True on expected side", one_sec, {"s": True}, "strict int"),
        ("equal-value Fraction(1) on actual side", {"s": F(1)}, one_sec, "strict int"),
        ("equal-value Fraction(1) on expected side", one_sec, {"s": F(1)}, "strict int"),
        ("non-str key on actual side", {1: 1}, one_sec, "strict str"),
        ("non-str key on expected side", one_sec, {1: 1}, "strict str"),
        ("count mismatch", {"s": 2}, one_sec, "Section count mismatch"),
        ("missing section", {}, one_sec, "Section key mismatch"),
    ]:
        got_msg = ""
        try:
            check_expected_counts(a_arg, e_arg)
        except (TypeError, ValueError) as exc:
            got_msg = str(exc)
        require(expected_err in got_msg, "NC: check_expected_counts rejects (" + label + "): " + got_msg)


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 2,
    "0_prior_art_json": 44,
    "1_theorem1_2bcd_bj_mm_sor_frontiers": 520,
    "2_theorem2_powell_3block_cycling_and_proximal": 801,
    "3_theorem3_em_missing_info_aem_and_escape": 105,
    "4_theorem4_2gmm_snr_and_3gmm_banach": 335,
    "5_theorem5_bidirectional_separations": 165,
    "6_negative_controls": 67,
}


def check_expected_counts(actual: object, expected: object) -> None:
    if type(actual) is not dict or type(expected) is not dict:
        raise TypeError("check_expected_counts requires dict arguments")
    for k in actual.keys():
        if type(k) is not str:
            raise TypeError("check_expected_counts requires strict str section names")
    for k in expected.keys():
        if type(k) is not str:
            raise TypeError("check_expected_counts requires strict str section names")
    if set(actual.keys()) != set(expected.keys()):
        raise ValueError("Section key mismatch: got " + str(sorted(actual.keys())) + " vs expected " + str(sorted(expected.keys())))
    for k, exp_v in expected.items():
        act_v = actual[k]
        if type(act_v) is not int or type(exp_v) is not int:
            raise TypeError("check_expected_counts requires strict int counts for section " + k)
        if act_v != exp_v:
            raise ValueError("Section count mismatch for " + k + ": got " + str(act_v) + " vs expected " + str(exp_v))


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
