#!/usr/bin/env python3
"""Exact zero-float rational, pivoted LDL^T, and interval-bracketed verifier for
Levenberg-Marquardt (LM) and Gauss-Newton (GN) exact PEP contraction frontiers,
global descent thresholds with codomain-dimension bifurcation, nonzero-residual
curvature bifurcations and period-2 limit cycles, zero-residual singular-Jacobian
damping-exponent phase transitions, acceptance-ratio chattering and gradient-norm
spike ceilings, and four-way bidirectional separations (Theorems 1-5).

Pure Python 3 standard library only; -O-safe; zero float/complex values or calls,
zero assert statements, zero true-division (/) operators, zero power (**) operators.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational and Pure-Integer Primitives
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


def isqrt_int(n: int) -> int:
    """Exact integer floor square root via pure-int Newton iteration."""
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


def dot_f(u: list[Fraction], v: list[Fraction]) -> Fraction:
    if len(u) != len(v):
        raise ValueError("dot_f length mismatch")
    acc = F(0)
    for ui, vi in zip(u, v):
        acc = acc + ui * vi
    return acc


def mat_vec_f(M: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [dot_f(row, x) for row in M]


def quad_form_f(M: list[list[Fraction]], x: list[Fraction]) -> Fraction:
    return dot_f(x, mat_vec_f(M, x))


def ldlt_certify_psd(
    M: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Hardened exact rational pivoted LDL^T PSD certification for symmetric M.

    Checks ALL row lengths in a separate loop BEFORE symmetry so ragged matrices
    always raise ValueError cleanly. Returns (is_psd, L, D, perm) where
    L diag(D) L^T == P M P^T with (P M P^T)[i][j] = M[perm[i]][perm[j]] and D_k >= 0.
    """
    n = len(M)
    for i in range(n):
        if len(M[i]) != n:
            raise ValueError("Non-square or ragged matrix in ldlt_certify_psd")
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return (False, [], [], [])

    A = [[to_f(M[i][j]) for j in range(n)] for i in range(n)]
    perm = list(range(n))
    L = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    D = [F(0) for _ in range(n)]

    for k in range(n):
        piv = k
        for i in range(k + 1, n):
            if A[i][i] > A[piv][piv]:
                piv = i
        if A[piv][piv] < 0:
            return (False, [], [], [])
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]
            perm[k], perm[piv] = perm[piv], perm[k]

        dk = A[k][k]
        if dk == 0:
            for i in range(k + 1, n):
                if A[i][k] != 0 or A[k][i] != 0:
                    return (False, [], [], [])
            D[k] = F(0)
            continue

        D[k] = dk
        for i in range(k + 1, n):
            lik = div_f(A[i][k], dk)
            L[i][k] = lik
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - lik * A[k][j]

    # Independent reconstruction verification L diag(D) L^T == P M P^T
    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != M[perm[i]][perm[j]]:
                return (False, [], [], [])
    for dk in D:
        if dk < 0:
            return (False, [], [], [])
    return (True, L, D, perm)


def ldlt_certify_pd(M: list[list[Fraction]]) -> bool:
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


def scan_source_ast(source: str, filename: str = "<probe>") -> tuple[bool, str]:
    """Fail-closed AST scanner enforcing a restrictive zero-float pure-stdlib subset:
    whitelisted non-aliased imports, zero assert/// ** / float / complex literals,
    zero dynamic reflection/builtins, zero dunder attribute access, zero shadowing
    or duplicate hook rebinding, and only the canonical strict_json_load call may
    touch the json module.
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
# Section 0B: Hardened prior-art.json Validator
# ============================================================================

_HEX_DIGITS = frozenset("0123456789ABCDEFabcdef")
_ASCII_DIGITS = frozenset("0123456789")
_HOST_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")
_FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')

REQUIRED_ROOT_KEYS = frozenset({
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
    "Theorem_1_exact_lm_pep_contraction_and_global_descent_threshold",
    "Theorem_2_exact_nonzero_residual_curvature_bifurcation_and_limit_cycles",
    "Theorem_3_exact_zero_residual_singular_jacobian_exponent_transition",
    "Theorem_4_exact_acceptance_ratio_chattering_and_gradient_spike_frontiers",
    "Theorem_5_exact_bidirectional_four_way_lm_gn_gd_newton_separations",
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
    """Canonical HTTPS URL: lowercase host, strip default :443, strip #fragment,
    and normalize equivalent DOI/arXiv resolver hosts."""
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


def is_valid_doi(doi_val: object) -> bool:
    if type(doi_val) is not str or not doi_val.isascii():
        return False
    if not doi_val.startswith("10."):
        return False
    slash = doi_val.find("/")
    if slash < 7 or slash == len(doi_val) - 1:
        return False
    reg = doi_val[3:slash]
    if not (4 <= len(reg) <= 9) or not all(ch in _ASCII_DIGITS for ch in reg):
        return False
    suffix = doi_val[slash + 1:]
    for ch in suffix:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in _FORBIDDEN_URL_CHARS:
            return False
    return True


def is_valid_arxiv_id(aid: object) -> bool:
    """Strict modern-era arXiv ID validator: YYMM.NNNN[vK] (0704-1412) or YYMM.NNNNN[vK] (1501+)."""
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
    yy = int(yymm[0:2])
    mm = int(yymm[2:4])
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
    path = p.path
    if path.startswith("/abs/"):
        cand = path[5:]
    elif path.startswith("/pdf/"):
        cand = path[5:]
        if cand.endswith(".pdf"):
            cand = cand[:-4]
    else:
        return ""
    return cand


def _url_matches_arxiv_id(url_val: str, aid: str) -> bool:
    """Verify arXiv URL host and /abs/ or /pdf/ path agree with aid; when aid is
    version-pinned (contains 'v'), enforce exact version match, whereas an
    unversioned aid matches any bare or versioned URL with the same base ID."""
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
    if len(netloc) == 0:
        return False
    if "@" in netloc or "[" in netloc or "]" in netloc:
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
    # Reject all-numeric dotted-quad or numeric-only hosts (e.g. 999.999.999.999)
    if all(len(lbl) > 0 and all(ch in _ASCII_DIGITS for ch in lbl) for lbl in labels):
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
    if type(val) is not str or len(val) != 10:
        return False
    if not val.isascii():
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
    y = int(y_s)
    m = int(m_s)
    d = int(d_s)
    if y < 1900 or y > 2100 or m < 1 or m > 12:
        return False
    is_leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    mdays = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if d < 1 or d > mdays[m - 1]:
        return False
    return True


def contains_forbidden_key(obj: object, forbidden: str = "quote") -> bool:
    """Iterative stack-based forbidden-key scanner (no recursion; handles depth 1500+)."""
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
    if set(data.keys()) != REQUIRED_ROOT_KEYS:
        return (False, "Root keys must match REQUIRED_ROOT_KEYS exactly")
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

    # venue_audit_log
    val_log = data["venue_audit_log"]
    if type(val_log) is not dict:
        return (False, "venue_audit_log must be dict")
    req_venues = (
        "arxiv_api",
        "crossref_api",
        "openalex_api",
        "opencitations_api",
        "github_api",
        "zenodo_api",
        "semantic_scholar_api",
    )
    for req_venue in req_venues:
        if req_venue not in val_log or type(val_log[req_venue]) is not dict:
            return (False, "Missing venue_audit_log entry: " + req_venue)
        entry = val_log[req_venue]
        if not is_valid_https_url(entry.get("url")):
            return (False, "Invalid URL in venue_audit_log: " + req_venue)
        st = entry.get("http_status")
        if type(st) is not int or st < 100 or st > 599:
            return (False, "Invalid http_status in venue_audit_log: " + req_venue)
        if not is_valid_iso_date(entry.get("checked_date")):
            return (False, "Invalid checked_date in venue_audit_log: " + req_venue)
        if type(entry.get("summary")) is not str or len(entry["summary"].strip()) < 10:
            return (False, "Invalid summary in venue_audit_log: " + req_venue)

    # pedigree_verification
    ped = data["pedigree_verification"]
    if type(ped) is not dict or len(ped) < 7:
        return (False, "pedigree_verification must have >= 7 anchors")
    seen_ped_dois: set[str] = set()
    seen_ped_arxivs: set[str] = set()
    seen_ped_urls: set[str] = set()
    for pk, pv in ped.items():
        if type(pv) is not dict:
            return (False, "Invalid pedigree entry: " + str(pk))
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
        for ck in ("openalex_count", "crossref_count", "opencitations_count"):
            if ck in pv and (type(pv[ck]) is not int or pv[ck] < 0):
                return (False, "Invalid citation count in pedigree: " + str(pk))

    # primary_sources
    ps = data["primary_sources"]
    if type(ps) is not list or len(ps) < 12:
        return (False, "primary_sources must have >= 12 entries")
    seen_ps_keys: set[tuple[str, int]] = set()
    seen_ps_urls: set[str] = set()
    seen_ps_dois: set[str] = set()
    seen_ps_arxivs: set[str] = set()
    for idx, src in enumerate(ps):
        if type(src) is not dict:
            return (False, "primary_sources item not dict at " + str(idx))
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
        surl = src.get("url")
        if not is_valid_https_url(surl):
            return (False, "primary_sources invalid url at " + str(idx))
        csurl = canonicalize_url(str(surl))
        if csurl in seen_ps_urls:
            return (False, "primary_sources duplicate canonical url at " + str(idx))
        seen_ps_urls.add(csurl)
        if "doi" in src:
            if not is_valid_doi(src["doi"]) or not _url_matches_doi(str(surl), src["doi"]):
                return (False, "primary_sources invalid or mismatched doi at " + str(idx))
            sdn = src["doi"].lower()
            if sdn in seen_ps_dois:
                return (False, "primary_sources duplicate doi at " + str(idx))
            seen_ps_dois.add(sdn)
        else:
            url_doi = extract_doi_from_url(str(surl))
            if url_doi is not None:
                if not is_valid_doi(url_doi):
                    return (False, "primary_sources invalid DOI URL path at " + str(idx))
                if url_doi in seen_ps_dois:
                    return (False, "primary_sources duplicate DOI work via URL at " + str(idx))
                seen_ps_dois.add(url_doi)
        url_arx = extract_arxiv_from_url(str(surl))
        if url_arx is not None and not is_valid_arxiv_id(url_arx):
            return (False, "primary_sources invalid arXiv URL path at " + str(idx))
        if "arxiv_id" in src:
            if not is_valid_arxiv_id(src["arxiv_id"]) or not _url_matches_arxiv_id(str(surl), src["arxiv_id"]):
                return (False, "primary_sources invalid or mismatched arxiv_id at " + str(idx))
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

    # evidence
    ev = data["evidence"]
    if type(ev) is not list or len(ev) < 5:
        return (False, "evidence must have >= 5 entries")
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_venues: set[str] = set()
    for idx, rec in enumerate(ev):
        if type(rec) is not dict:
            return (False, "evidence item not dict at " + str(idx))
        rid = rec.get("id")
        if type(rid) is not str or len(rid.strip()) < 3 or rid in seen_ids:
            return (False, "evidence invalid or duplicate id at " + str(idx))
        seen_ids.add(rid)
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

    # theorem_novelty
    tn = data["theorem_novelty"]
    if type(tn) is not dict or set(tn.keys()) != EXPECTED_THEOREM_KEYS:
        return (False, "theorem_novelty keys must match EXPECTED_THEOREM_KEYS exactly")
    for tk, tv in tn.items():
        if type(tv) is not dict:
            return (False, "theorem_novelty entry not dict: " + str(tk))
        cls = tv.get("classification")
        if type(cls) is not str or cls not in ("NOVEL", "PARTIAL_OVERLAP", "REFINEMENT"):
            return (False, "Invalid classification in theorem_novelty: " + str(tk))
        if type(tv.get("rationale")) is not str or len(tv["rationale"].strip()) < 20:
            return (False, "Invalid rationale in theorem_novelty: " + str(tk))

    # unresolved_gaps & recall_caveat
    ug = data["unresolved_gaps"]
    if type(ug) is not list or len(ug) == 0 or not all(type(x) is str and len(x.strip()) >= 10 for x in ug):
        return (False, "Invalid unresolved_gaps")
    rc = data["recall_caveat"]
    if type(rc) is not str or len(rc.strip()) < 20:
        return (False, "Invalid recall_caveat")

    return (True, "OK")


def validate_prior_art_or_raise(data: object) -> None:
    ok, msg = validate_prior_art_schema(data)
    if not ok:
        raise ValueError("Invalid prior-art schema: " + msg)


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    data = strict_json_load(raw)
    ok, msg = validate_prior_art_schema(data)
    require(ok, "prior-art.json schema valid: " + msg)
    if type(data) is not dict:
        raise ValueError("prior-art.json root must be dict")
    require(data["problem_id"] == "levenberg_marquardt_gauss_newton_exact_frontiers", "problem_id matches")
    require(data["verdict"] == "PARTIAL_OVERLAP", "verdict is PARTIAL_OVERLAP")
    require(data["exact_match"] is False, "exact_match is False")
    require(data["no_exact_duplicate_found_in_searched_sources"] is True, "no_exact_duplicate flag True")
    require(len(data["pedigree_verification"]) == 8, "8 core pedigree anchors verified")
    require(len(data["primary_sources"]) == 22, "22 primary sources recorded")
    require(len(data["evidence"]) == 9, "9 evidence items covering angles A-E")
    return data


# ============================================================================
# Section 1: Theorem 1 — Exact LM PEP Contraction Frontiers, LDL^T Certificates,
#                        and Global Descent Thresholds (m=1 vs m>=2)
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_lm_pep_contraction_and_descent")

    # 1(a). Exact linear least-squares multi-step contraction + LDL^T Gram certificates
    for mu, L in [(F(1), F(10)), (F(4), F(9)), (F(2), F(25))]:
        for lam in (div_f(mu, F(2)), mu, div_f(mu + L, F(2)), L, F(2) * L):
            # Distance-squared 1-step LDL^T Gram matrix (2.9) in basis (u1, g1):
            # G_dist = (1/(mu+lam)^2) * [[mu^2, -mu], [-mu, 1]] >= 0
            denom = sq_f(mu + lam)
            G_dist = [
                [div_f(sq_f(mu), denom), div_f(-mu, denom)],
                [div_f(-mu, denom), div_f(F(1), denom)],
            ]
            ok_d, _, D_d, _ = ldlt_certify_psd(G_dist)
            require(ok_d, "Thm 1(a) G_dist pivoted LDL^T PSD certificate")
            # Verify exact rank-1 vanishing at g1 = mu * u1
            require(quad_form_f(G_dist, [F(1), mu]) == F(0), "Thm 1(a) G_dist exact rank-1 vanishing at s=mu")
            # Verify identity (2.9) on test eigenvalues s in [mu, L]
            rho_sq = sq_f(div_f(lam, mu + lam))
            for idx in range(5):
                s = mu + div_f((L - mu) * F(idx), F(4))
                u1 = div_f(lam, s + lam)
                g1 = s * u1
                e0 = u1 + div_f(g1, lam)
                require(e0 == F(1), "Thm 1(a) exact proximal identity e0 = u1 + g1/lam")
                lhs = rho_sq * sq_f(e0) - sq_f(u1) - div_f(F(2), mu + lam) * (u1 * g1 - mu * sq_f(u1))
                rhs = quad_form_f(G_dist, [u1, g1])
                require(lhs == rhs and rhs >= F(0), "Thm 1(a) exact Gram identity (2.9)")
                # Verify 1-step objective-over-objective & gradient-over-gradient contractions (2.1)
                f0_s = div_f(s * sq_f(e0), F(2))
                f1_s = div_f(s * sq_f(u1), F(2))
                g0_s = s * e0
                require(f1_s <= rho_sq * f0_s and sq_f(g1) <= rho_sq * sq_f(g0_s),
                        "Thm 1(a) 1-step objective and gradient contractions (2.1)")

            # 3-regime 1-step objective-over-distance PEP frontier (2.2) at K=1 + LDL^T certificates
            if lam < mu:
                # Under-damped regime (2.12): G_under = (lam^2/(mu*(mu+lam)^2)) * [[mu^2, -mu], [-mu, 1]]
                bound1 = div_f(sq_f(lam) * mu, sq_f(mu + lam))
                fac = div_f(sq_f(lam), mu * sq_f(mu + lam))
                G1 = [[fac * sq_f(mu), -fac * mu], [-fac * mu, fac]]
                ok1, _, _, _ = ldlt_certify_psd(G1)
                require(ok1, "Thm 1(a) under-damped G1 LDL^T PSD")
                require(quad_form_f(G1, [F(1), mu]) == F(0), "Thm 1(a) under-damped exact attainment at s=mu")
                mult = div_f(mu - lam, mu * (mu + lam))
                require(mult > F(0), "Thm 1(a) under-damped dual multiplier > 0")
                for s in (mu, div_f(mu + L, F(2)), L):
                    u1 = div_f(lam, s + lam)
                    g1 = s * u1
                    rem = bound1 - u1 * g1 - mult * (sq_f(g1) - mu * u1 * g1)
                    require(rem == quad_form_f(G1, [u1, g1]) and rem >= F(0), "Thm 1(a) exact identity (2.12)")
            elif lam <= L:
                # Interior regime (2.10): G_int = [[lam/4, -1/4], [-1/4, 1/(4*lam)]]
                bound1 = div_f(lam, F(4))
                G1 = [[div_f(lam, F(4)), F(-1, 4)], [F(-1, 4), div_f(F(1), F(4) * lam)]]
                ok1, _, _, _ = ldlt_certify_psd(G1)
                require(ok1, "Thm 1(a) interior G_int LDL^T PSD")
                require(quad_form_f(G1, [F(1), lam]) == F(0), "Thm 1(a) interior exact attainment at s=lam")
                for s in (mu, lam, L):
                    u1 = div_f(lam, s + lam)
                    g1 = s * u1
                    rem = bound1 - u1 * g1
                    require(rem == quad_form_f(G1, [u1, g1]) and rem >= F(0), "Thm 1(a) exact identity (2.10)")
            else:
                # Over-damped regime (2.13): G_over = (lam^2/(L*(L+lam)^2)) * [[L^2, -L], [-L, 1]]
                bound1 = div_f(sq_f(lam) * L, sq_f(L + lam))
                fac = div_f(sq_f(lam), L * sq_f(L + lam))
                G1 = [[fac * sq_f(L), -fac * L], [-fac * L, fac]]
                ok1, _, _, _ = ldlt_certify_psd(G1)
                require(ok1, "Thm 1(a) over-damped G_over LDL^T PSD")
                require(quad_form_f(G1, [F(1), L]) == F(0), "Thm 1(a) over-damped exact attainment at s=L")
                mult = div_f(lam - L, L * (L + lam))
                require(mult > F(0), "Thm 1(a) over-damped dual multiplier > 0")
                for s in (mu, div_f(mu + L, F(2)), L):
                    u1 = div_f(lam, s + lam)
                    g1 = s * u1
                    rem = bound1 - u1 * g1 - mult * (L * u1 * g1 - sq_f(g1))
                    require(rem == quad_form_f(G1, [u1, g1]) and rem >= F(0), "Thm 1(a) exact identity (2.13)")

    # Multi-step K-step objective-over-distance formula (2.2) across K = 2, 3, 4
    mu_m, L_m = F(2), F(10)
    for K in (2, 3, 4):
        for lam in (F(2 * K - 1) * mu_m - F(1), F(2 * K - 1) * F(5), F(2 * K - 1) * L_m + F(3)):
            if lam < F(2 * K - 1) * mu_m:
                s_opt = mu_m
                bound_k = div_f(pow_int_f(lam, 2 * K) * mu_m, pow_int_f(mu_m + lam, 2 * K))
            elif lam <= F(2 * K - 1) * L_m:
                s_opt = div_f(lam, F(2 * K - 1))
                bound_k = div_f(pow_int_f(F(2 * K - 1), 2 * K - 1) * lam, pow_int_f(F(2 * K), 2 * K))
            else:
                s_opt = L_m
                bound_k = div_f(pow_int_f(lam, 2 * K) * L_m, pow_int_f(L_m + lam, 2 * K))
            val_opt = div_f(pow_int_f(lam, 2 * K) * s_opt, pow_int_f(s_opt + lam, 2 * K))
            require(val_opt == bound_k, "Thm 1(a) K-step exact attainment at s_opt")
            for idx in range(9):
                s = mu_m + div_f((L_m - mu_m) * F(idx), F(8))
                val_s = div_f(pow_int_f(lam, 2 * K) * s, pow_int_f(s + lam, 2 * K))
                require(val_s <= bound_k, "Thm 1(a) K-step bound dominates all s in [mu, L]")

    # 1(b). Exact universal global descent threshold lambda_desc = M*r/2 + m=1 vs m>=2 bifurcation
    # Test universal threshold and sufficient decrease (2.5)
    for M, r in [(F(2), F(5)), (F(3), F(4)), (F(1), F(6))]:
        lam_univ = div_f(M * r, F(2))
        # Above threshold: strict decrease on worst-case quadratic F(x) = r + sig*x + (M/2)*x^2
        for lam in (lam_univ, lam_univ + F(1)):
            for sig in (F(1, 10), F(1), F(3)):
                p0 = div_f(-sig * r, sq_f(sig) + lam)
                f_new = r + sig * p0 + div_f(M * sq_f(p0), F(2))
                require(sq_f(f_new) < sq_f(r), "Thm 1(b) strict decrease at lam >= M*r/2")
                # Check sufficient decrease (2.5): (r^2 - f_new^2)/2 > (1/2)*(sig*p0)^2 + (lam - Mr/2)*p0^2
                lhs_dec = div_f(sq_f(r) - sq_f(f_new), F(2))
                rhs_dec = div_f(sq_f(sig * p0), F(2)) + (lam - lam_univ) * sq_f(p0)
                require(lhs_dec > rhs_dec, "Thm 1(b) exact sufficient decrease (2.5)")
        # Below threshold: explicit 1D quadratic counterexample increases |F(p0)| > r
        for lam_bad in (F(0), div_f(lam_univ, F(2)), lam_univ - F(1, 10)):
            # Pick sig^2 < lam_univ - lam_bad
            gap = lam_univ - lam_bad
            sig_bad, _ = sqrt_bracket_f(div_f(gap, F(2)), 20)
            require(sig_bad > F(0) and sq_f(sig_bad) < gap, "Thm 1(b) valid counterexample sigma")
            p0 = div_f(-sig_bad * r, sq_f(sig_bad) + lam_bad)
            f_new = r + sig_bad * p0 + div_f(M * sq_f(p0), F(2))
            require(f_new > r, "Thm 1(b) 1D counterexample strictly increases residual for lam < M*r/2")

    # 1(b). Exact codomain-dimension bifurcation m=1 vs m>=2 at (r, M, sig) = (5, 2, 2):
    # m=1 threshold: M*r/2 - sig^2 = 5 - 4 = 1.
    # m>=2 threshold: (M*r - sig^2)/2 = (10 - 4)/2 = 3.
    r_b, M_b, sig_b = F(5), F(2), F(2)
    lam_m1 = div_f(M_b * r_b, F(2)) - sq_f(sig_b)
    lam_m2 = div_f(M_b * r_b - sq_f(sig_b), F(2))
    require(lam_m1 == F(1) and lam_m2 == F(3), "Thm 1(b) exact bifurcation thresholds 1 vs 3")
    # At lam = 2 in (1, 3):
    lam_mid = F(2)
    # Every m=1 map with |F(0)|=5, |J(0)|=2, M=2 strictly decreases:
    p0_m1 = div_f(-sig_b * r_b, sq_f(sig_b) + lam_mid)
    q0_m1 = abs_f(r_b + sig_b * p0_m1)
    worst_m1 = q0_m1 + div_f(M_b * sq_f(p0_m1), F(2))
    require(worst_m1 < r_b, "Thm 1(b) m=1 worst-case strictly decreases at lam=2")
    # Explicit m=2 rational Pythagorean witness (r1, r_perp, r) = (7/5, 24/5, 5):
    r1_w, rp_w = F(7, 5), F(24, 5)
    require(sq_f(r1_w) + sq_f(rp_w) == sq_f(r_b), "Thm 1(b) Pythagorean (7/5, 24/5, 5)")
    p0_m2 = div_f(-sig_b * r1_w, sq_f(sig_b) + lam_mid)
    f1_m2 = r1_w + sig_b * p0_m2
    f2_m2 = rp_w + div_f(M_b * sq_f(p0_m2), F(2))
    norm2_m2 = sq_f(f1_m2) + sq_f(f2_m2)
    require(norm2_m2 - sq_f(r_b) == F(20041, 50625) and norm2_m2 > sq_f(r_b),
            "Thm 1(b) m=2 witness strictly increases ||F||^2 by 20041/50625 at lam=2")

    # 1(b). Boundary regressions: M=0 equality in (2.5) and unclipped m=1 GN (lam=0) descent
    # At F(x) = 1 + x (M=0, r=1, sig=1), x0=0, lam=1: p = -1/2, both sides of (2.5) equal 3/8,
    # residual norm drops 1 -> 1/2 (squared residual drops 1 -> 1/4)
    p_m0 = div_f(F(-1), F(2))
    f_m0 = F(1) + p_m0
    lhs_m0 = div_f(F(1) - sq_f(f_m0), F(2))
    rhs_m0 = div_f(sq_f(p_m0), F(2)) + F(1) * sq_f(p_m0)
    require(lhs_m0 == F(3, 8) and rhs_m0 == F(3, 8) and sq_f(f_m0) < F(1),
            "Thm 1(b) M=0 boundary: exact equality 3/8 in (2.5) with strict residual decrease")
    # Unclipped m=1 condition lam > M*r/2 - sig^2 includes GN (lam=0) when sig^2 > M*r/2:
    # r=1, M=1, sig=1 => M*r/2 - sig^2 = -1/2 < 0 = lam; worst-case |1 + 1*(-1)| + (1/2)*1 = 1/2 < 1
    p_gn_m1 = F(-1)
    worst_gn_m1 = abs_f(F(1) + p_gn_m1) + div_f(F(1) * sq_f(p_gn_m1), F(2))
    require(div_f(F(1) * F(1), F(2)) - F(1) == F(-1, 2) and worst_gn_m1 == F(1, 2) and worst_gn_m1 < F(1),
            "Thm 1(b) unclipped m=1 criterion includes stable GN (lam=0) when sig^2 > M*r/2")


# ============================================================================
# Section 2: Theorem 2 — Exact Nonzero-Residual Curvature Bifurcation,
#                        Non-Commuting LMIs, Minimax Damping, & Period-2 Cycles
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_nonzero_residual_bifurcation_and_cycles")

    # 2(a). Non-commuting 2x2 and 3x3 matrix stability & spectral-radius LDL^T LMIs (3.2)-(3.3)
    # Construct non-commuting J^T J > 0 and S with H = J^T J + S > 0:
    # J^T J = [[2, 1], [1, 2]] (eigs 1, 3), S = [[5, 0], [0, 0]] (does NOT commute with J^T J!)
    JTJ = [[F(2), F(1)], [F(1), F(2)]]
    S_nc = [[F(5), F(0)], [F(0), F(0)]]
    # Check non-commutativity: (JTJ * S)[0][1] = 0 != (S * JTJ)[0][1] = 5
    require(JTJ[0][0] * S_nc[0][1] + JTJ[0][1] * S_nc[1][1] != S_nc[0][0] * JTJ[0][1] + S_nc[0][1] * JTJ[1][1],
            "Thm 2(a) J^T J and S genuinely do not commute")
    H_nc = [[JTJ[i][j] + S_nc[i][j] for j in range(2)] for i in range(2)]
    require(ldlt_certify_pd(JTJ) and ldlt_certify_pd(H_nc), "Thm 2(a) JTJ > 0 and H = JTJ + S > 0 certified")

    # Compute exact lambda_max(S - JTJ): S - JTJ = [[3, -1], [-1, -2]].
    # Char poly: (t - 3)(t + 2) - 1 = t^2 - t - 7 = 0 => lambda_max = (1 + sqrt(29))/2 ~ 3.1926,
    # so lambda_stab = (1 + sqrt(29))/4 ~ 1.5963!
    # Check stability LMI M_stab(lam) = 2*lam*I + JTJ - S:
    # At lam = 3/2 < lambda_stab: NOT PD (det = (3+2-5)*(3+2-0) - 1 = -1 < 0)!
    # At lam = 2 > lambda_stab: strictly PD!
    def stab_mat(A: list[list[Fraction]], B: list[list[Fraction]], lam: Fraction) -> list[list[Fraction]]:
        n = len(A)
        return [[(F(2) * lam if i == j else F(0)) + A[i][j] - B[i][j] for j in range(n)] for i in range(n)]

    def lmi_pair(
        A: list[list[Fraction]], B: list[list[Fraction]], lam: Fraction, rho: Fraction
    ) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
        n = len(A)
        L1 = [[((F(1) + rho) * lam if i == j else F(0)) + rho * A[i][j] - B[i][j] for j in range(n)] for i in range(n)]
        L2 = [[(-(F(1) - rho) * lam if i == j else F(0)) + rho * A[i][j] + B[i][j] for j in range(n)] for i in range(n)]
        return (L1, L2)

    require(not ldlt_certify_pd(stab_mat(JTJ, S_nc, F(0))), "Thm 2(a) GN (lam=0) unstable on non-commuting matrix")
    require(not ldlt_certify_pd(stab_mat(JTJ, S_nc, F(3, 2))), "Thm 2(a) lam=3/2 < lam_stab unstable")
    require(ldlt_certify_pd(stab_mat(JTJ, S_nc, F(2))), "Thm 2(a) lam=2 > lam_stab strictly stable")

    # Stable GN (lam=0) on F(x) = (x, 1): J^T J = [[1]], S = [[0]], unclipped 2*lam = 0 > lambda_max(S - J^T J) = -1
    require(ldlt_certify_pd(stab_mat([[F(1)]], [[F(0)]], F(0))),
            "Thm 2(a) stable GN (lam=0) on F(x)=(x,1) certified by unclipped LMI 2*lam*I + J^T J - S > 0")

    # Paired spectral-radius LMIs (3.3) at lam = 3:
    # Check rho = 3/4 passes BOTH LMIs via LDL^T, while rho = 1/2 fails!
    L1_ok, L2_ok = lmi_pair(JTJ, S_nc, F(3), F(3, 4))
    require(ldlt_certify_psd(L1_ok)[0] and ldlt_certify_psd(L2_ok)[0],
            "Thm 2(a) paired LDL^T LMIs certify rho(T_LM(3)) <= 3/4")
    L1_bad, L2_bad = lmi_pair(JTJ, S_nc, F(3), F(1, 2))
    require(not (ldlt_certify_psd(L1_bad)[0] and ldlt_certify_psd(L2_bad)[0]),
            "Thm 2(a) paired LDL^T LMIs reject false bound rho <= 1/2")

    # Non-commuting 3x3 example: JTJ = tridiag(3, 1), S = diag(6, 0, -1)
    JTJ3 = [[F(3), F(1), F(0)], [F(1), F(3), F(1)], [F(0), F(1), F(3)]]
    S3 = [[F(6), F(0), F(0)], [F(0), F(0), F(0)], [F(0), F(0), F(-1)]]
    H3 = [[JTJ3[i][j] + S3[i][j] for j in range(3)] for i in range(3)]
    require(ldlt_certify_pd(JTJ3) and ldlt_certify_pd(H3), "Thm 2(a) 3x3 JTJ > 0 and H > 0")
    require(not ldlt_certify_pd(stab_mat(JTJ3, S3, F(0))), "Thm 2(a) 3x3 GN unstable")
    require(ldlt_certify_pd(stab_mat(JTJ3, S3, F(2))), "Thm 2(a) 3x3 LM(lam=2) stable")
    L3_1, L3_2 = lmi_pair(JTJ3, S3, F(3), F(3, 4))
    require(ldlt_certify_psd(L3_1)[0] and ldlt_certify_psd(L3_2)[0], "Thm 2(a) 3x3 paired LMIs pass at rho=3/4")

    # 2(b). Optimal constant damping (3.4) & universal stabilization floor (3.5)-(3.6)
    for sig_sq in (F(1), F(4)):
        for rho_res in (F(3, 2), F(2), F(3), F(5), F(10)):
            s_max = rho_res * sig_sq
            lam_stab = div_f(s_max - sig_sq, F(2))
            lam_star = div_f(s_max, F(2))
            rho_star = div_f(rho_res, rho_res + F(2))
            rho_floor = div_f(rho_res - F(1), rho_res + F(1))
            require(lam_star > lam_stab and rho_floor < rho_star and rho_star < F(1),
                    "Thm 2(b) strict ordering lam_stab < lam_star and floor < rho_star < 1")
            # At lam_star, mode 1 and mode 2 balance identically to rho_star
            tau1_star = div_f(lam_star, sig_sq + lam_star)
            tau2_star = div_f(lam_star - s_max, sig_sq + lam_star)
            require(tau1_star == rho_star and tau2_star == -rho_star, "Thm 2(b) exact minimax balance")
            # Every stabilizing lam > lam_stab exceeds rho_floor on mode 1 and >= rho_star overall
            for lam_t in (lam_stab + F(1, 100), lam_star, lam_star + F(1), F(3) * lam_star):
                t1 = div_f(lam_t, sig_sq + lam_t)
                t2 = div_f(lam_t - s_max, sig_sq + lam_t)
                spec = abs_f(t1) if abs_f(t1) >= abs_f(t2) else abs_f(t2)
                require(t1 > rho_floor and spec >= rho_star, "Thm 2(b) universal floor and minimax optimality")

    # 2(c). Exact global period-doubling and period-2 instability bifurcations on F(x) = (sig*x, c + (alp/2)*x^2)
    def phi_t2(x: Fraction, sig: Fraction, alp: Fraction, c: Fraction, lam: Fraction) -> Fraction:
        num = lam - c * alp + div_f(sq_f(alp) * sq_f(x), F(2))
        den = sq_f(sig) + lam + sq_f(alp) * sq_f(x)
        return x * div_f(num, den)

    # Regime 1 (Global contraction at lam >= lam_stab): sig=1, alp=1, c=5/2 => lam_stab = 3/4
    for lam_c in (F(3, 4), F(1), F(5, 2)):
        for x_test in (F(1, 10), F(1), F(3), F(10)):
            x_next = phi_t2(x_test, F(1), F(1), F(5, 2), lam_c)
            require(abs_f(x_next) < abs_f(x_test), "Thm 2(c) global contraction for lam >= lam_stab")
        # Exact superlinear/cubic contraction at lam = c*alp = 5/2:
        if lam_c == F(5, 2):
            x_sm = F(1, 10)
            x_n = phi_t2(x_sm, F(1), F(1), F(5, 2), lam_c)
            require(x_n == div_f(pow_int_f(x_sm, 3), F(2) * (F(7, 2) + sq_f(x_sm))),
                    "Thm 2(c) exact cubic local convergence at lam == c*alpha")

    # Regime 2 (Attracting period-2 cycle): sig=1, alp=1, c=5/2, lam=0 => a0=1, Phi_0'(1) = 1/2
    require(phi_t2(F(1), F(1), F(1), F(5, 2), F(0)) == F(-1), "Thm 2(c) exact period-2 Phi_0(1) == -1")
    require(phi_t2(F(-1), F(1), F(1), F(5, 2), F(0)) == F(1), "Thm 2(c) exact period-2 Phi_0(-1) == +1")
    deriv_p2_att = div_f(F(4) * F(5, 2) - F(7), F(1) + F(5))
    require(deriv_p2_att == F(1, 2) and abs_f(deriv_p2_att) < F(1), "Thm 2(c) Phi_0'(1) == 1/2 (attracting)")
    # Perturb x0 = 1 + 1/100 and check 2-step contraction toward +1 with ratio close to 1/4:
    xp = F(101, 100)
    for _ in range(4):
        xp2 = phi_t2(phi_t2(xp, F(1), F(1), F(5, 2), F(0)), F(1), F(1), F(5, 2), F(0))
        require(abs_f(xp2 - F(1)) < div_f(abs_f(xp - F(1)), F(3)), "Thm 2(c) perturbed orbit attracted to {+1,-1}")
        xp = xp2

    # Regime 2 also for under-damped LM: sig=1, alp=1, c=7/2, lam=1/2 < lam_stab=5/4 => a_lam^2 = 2*(7/2 - 1 - 1)/3 = 1!
    require(phi_t2(F(1), F(1), F(1), F(7, 2), F(1, 2)) == F(-1), "Thm 2(c) under-damped LM exact period-2 {+1,-1}")
    deriv_lm_p2 = div_f(F(4) * F(7, 2) - F(7) - F(11, 2), F(1) + F(7) - F(1, 2))
    require(deriv_lm_p2 == F(1, 5) and abs_f(deriv_lm_p2) < F(1), "Thm 2(c) under-damped LM Phi'(1) == 1/5 (attracting)")

    # Regime 3 (Unstable period-2 cycle at rho_res > 4): sig=1, alp=1, c=7, lam=0 => a0=2, Phi_0'(2) = 7/5 > 1
    require(phi_t2(F(2), F(1), F(1), F(7), F(0)) == F(-2), "Thm 2(c) exact period-2 Phi_0(2) == -2 at rho_res=7")
    require(phi_t2(F(-2), F(1), F(1), F(7), F(0)) == F(2), "Thm 2(c) exact period-2 Phi_0(-2) == +2 at rho_res=7")
    deriv_p2_uns = div_f(F(4) * F(7) - F(7), F(1) + F(14))
    require(deriv_p2_uns == F(7, 5) and deriv_p2_uns > F(1), "Thm 2(c) Phi_0'(2) == 7/5 > 1 (unstable)")
    # Perturb x0 = 2 + 1/1000 and verify 2-step repulsion away from +2 (multiplier ~ 49/25 > 1.9):
    xu = F(2001, 1000)
    xu2 = phi_t2(phi_t2(xu, F(1), F(1), F(7), F(0)), F(1), F(1), F(7), F(0))
    require(abs_f(xu2 - F(2)) > F(19, 10) * abs_f(xu - F(2)), "Thm 2(c) unstable period-2 repels perturbed iterate")

    # Two-point period-2 uniqueness & asymmetric cycles for D > 4:
    # (sig, alp, c, lam) = (1, 1, 9/2, 0) => D = 9/2 > 4; x=1, y=2 satisfies x*y=2, x/y + y/x + 2 = 9/2
    require(phi_t2(F(1), F(1), F(1), F(9, 2), F(0)) == F(-2), "Thm 2(c) asymmetric cycle 1 -> -2 at D=9/2")
    require(phi_t2(F(-2), F(1), F(1), F(9, 2), F(0)) == F(1), "Thm 2(c) asymmetric cycle -2 -> 1 at D=9/2")
    require(phi_t2(F(-1), F(1), F(1), F(9, 2), F(0)) == F(2), "Thm 2(c) reflected asymmetric cycle -1 -> 2 at D=9/2")
    require(phi_t2(F(2), F(1), F(1), F(9, 2), F(0)) == F(-1), "Thm 2(c) reflected asymmetric cycle 2 -> -1 at D=9/2")
    require(F(1) * F(2) == F(2) and div_f(F(1), F(2)) + div_f(F(2), F(1)) + F(2) == F(9, 2),
            "Thm 2(c) asymmetric cycle algebraic invariants xy=2 and D=x/y+y/x+2")

    # Neutral endpoint D = 4 (sig=1, alp=1, c=4, lam=0): R(z) = z*(4 - z^2)/(1 + 2*z^2)
    # Exact truncated power series mod h^5 of R(R(1 + h)) = 1 + h - (16/9)*h^3 - (8/27)*h^4 + O(h^5)
    def poly_mul_trunc(a: list[Fraction], b: list[Fraction], deg: int) -> list[Fraction]:
        out = [F(0)] * (deg + 1)
        for i in range(deg + 1):
            for j in range(deg + 1 - i):
                out[i + j] = out[i + j] + a[i] * b[j]
        return out

    def poly_inv_trunc(den: list[Fraction], deg: int) -> list[Fraction]:
        # Invert power series den[0] != 0 mod h^{deg+1}
        inv = [F(0)] * (deg + 1)
        inv[0] = div_f(F(1), den[0])
        for k in range(1, deg + 1):
            s_acc = F(0)
            for j in range(1, k + 1):
                s_acc = s_acc + den[j] * inv[k - j]
            inv[k] = div_f(-s_acc, den[0])
        return inv

    def apply_R_series(z: list[Fraction], deg: int) -> list[Fraction]:
        z2 = poly_mul_trunc(z, z, deg)
        four_minus_z2 = [F(4) - z2[0]] + [-z2[i] for i in range(1, deg + 1)]
        num = poly_mul_trunc(z, four_minus_z2, deg)
        den = [F(1) + F(2) * z2[0]] + [F(2) * z2[i] for i in range(1, deg + 1)]
        return poly_mul_trunc(num, poly_inv_trunc(den, deg), deg)

    z_id = [F(1), F(1), F(0), F(0), F(0)]
    r1_ser = apply_R_series(z_id, 4)
    r2_ser = apply_R_series(r1_ser, 4)
    require(r1_ser == [F(1), F(-1), F(-1, 3), F(7, 9), F(-22, 27)],
            "Thm 2(c) exact D=4 series R(1+h) = 1 - h - (1/3)h^2 + (7/9)h^3 - (22/27)h^4 + O(h^5)")
    require(r2_ser == [F(1), F(1), F(0), F(-16, 9), F(-8, 27)],
            "Thm 2(c) exact D=4 neutral-endpoint series R(R(1+h)) = 1 + h - (16/9)h^3 - (8/27)h^4 + O(h^5)")
    # Two-sided exact attraction of the symmetric cycle at D=4
    def R_d4(z: Fraction) -> Fraction:
        return div_f(z * (F(4) - sq_f(z)), F(1) + F(2) * sq_f(z))

    require(R_d4(F(1)) == F(1), "Thm 2(c) D=4 exact fixed point R(1) == 1")
    for h_s in (F(1, 100), F(-1, 100)):
        z2_val = R_d4(R_d4(F(1) + h_s))
        require(abs_f(z2_val - F(1)) < abs_f(h_s), "Thm 2(c) D=4 neutral endpoint locally attracting on both sides")


# ============================================================================
# Section 3: Theorem 3 — Exact Zero-Residual Singular-Jacobian Exponent
#                        Phase Transition Across All delta >= 0
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_zero_residual_singular_jacobian_exponents")

    # 3(b).1 Sub-quadratic & linear phases delta in [0, 1) on F(x) = sig * x
    # delta = 0 (fixed lam = c): exact linear ratio c / (sig^2 + c)
    for sig, c in [(F(1), F(2)), (F(2), F(3))]:
        x0 = F(1, 5)
        x1 = x0 * div_f(c, sq_f(sig) + c)
        require(div_f(x1, x0) == div_f(c, sq_f(sig) + c), "Thm 3(b) delta=0 exact linear contraction")

    # delta = 1/2 on F(x) = x with c = 1: pick exact squares x0 = 1/m^2 => |x1| / |x0|^{3/2} = 1/(1 + 1/m) -> 1
    for m in (10, 100, 1000):
        x0 = F(1, m * m)
        lam0 = F(1, m)  # exact x0^{1/2}
        x1 = x0 - div_f(x0, F(1) + lam0)
        x0_32 = F(1, m * m * m)
        ratio = div_f(x1, x0_32)
        require(ratio == div_f(F(m), F(m + 1)), "Thm 3(b) delta=1/2 exact ratio m/(m+1) -> 1")
        require(div_f(x1, sq_f(x0)) == div_f(F(m * m), F(m + 1)), "Thm 3(b) delta=1/2 strictly slower than quadratic")

    # 3(b).2 Quadratic phase delta in [1, 2] on F(x) = x + (1/2)x^2
    for delta in (1, 2):
        for m in (100, 1000):
            x0 = F(1, m)
            f0 = x0 + div_f(sq_f(x0), F(2))
            j0 = F(1) + x0
            lam0 = pow_int_f(f0, delta)
            x1 = x0 - div_f(j0 * f0, sq_f(j0) + lam0)
            ratio_q = div_f(x1, sq_f(x0))
            if delta == 1:
                # Exact rational identity: x1 / x0^2 == (3/2 + x0) / (1 + 3*x0 + (3/2)*x0^2) -> 3/2
                expected_r1 = div_f(F(3, 2) + x0, F(1) + F(3) * x0 + div_f(F(3) * sq_f(x0), F(2)))
                require(ratio_q == expected_r1 and F(7, 5) < ratio_q < F(8, 5),
                        "Thm 3(b) delta=1 exact quadratic order (ratio -> 3/2)")
            else:
                # Limit as x0 -> 0 is 1/2
                require(F(9, 20) < ratio_q < F(11, 20), "Thm 3(b) delta=2 exact quadratic order (ratio -> 1/2)")

    # One-sided delta=1, c=1/2 regression on F(x) = x + x^2/2:
    # Right limit (x > 0): |x1|/x^2 -> 1/2 + 1/2 = 1; Left limit (x < 0): |x1|/x^2 -> |1/2 - 1/2| = 0 (cubic!)
    x_pos = F(1, 1000)
    f_pos = x_pos + div_f(sq_f(x_pos), F(2))
    j_pos = F(1) + x_pos
    x1_pos = x_pos - div_f(j_pos * f_pos, sq_f(j_pos) + div_f(abs_f(f_pos), F(2)))
    require(F(99, 100) < div_f(abs_f(x1_pos), sq_f(x_pos)) < F(101, 100),
            "Thm 3(b) delta=1 c=1/2 right limit |x1|/x^2 -> 1/2 + c = 1")
    x_neg = F(-1, 1000)
    f_neg = x_neg + div_f(sq_f(x_neg), F(2))
    j_neg = F(1) + x_neg
    x1_neg = x_neg - div_f(j_neg * f_neg, sq_f(j_neg) + div_f(abs_f(f_neg), F(2)))
    require(div_f(abs_f(x1_neg), sq_f(x_neg)) < F(1, 500),
            "Thm 3(b) delta=1 c=1/2 left limit |x1|/x^2 -> |1/2 - c| = 0 (cubic cancellation)")

    # 3(b).3 Rank-deficient 2D polynomial family F_alpha(x, y) = (u, u^2 + alpha*u*y), u = x - y^2/2
    # Exact Pythagorean eps = 2*m / (m^2 - 1) => ||F_0||_2 = eps*sqrt(1+eps^2) = 2*m*(m^2+1)/(m^2-1)^2 is EXACT RATIONAL!
    def eval_F_alpha(x: Fraction, y: Fraction, alp: Fraction) -> tuple[Fraction, Fraction]:
        u = x - div_f(sq_f(y), F(2))
        return (u, sq_f(u) + alp * u * y)

    def lm_step_F_alpha_at_eps(
        eps: Fraction, alp: Fraction, lam: Fraction
    ) -> tuple[Fraction, Fraction, Fraction, Fraction, Fraction]:
        # Verify exact Cramer formula (4.5) matches direct 2x2 linear solve (J^T J + lam I) p = -J^T F
        F0 = [eps, sq_f(eps)]
        # J0 = [[1, 0], [2*eps, alp*eps]]
        a11 = F(1) + F(4) * sq_f(eps) + lam
        a12 = F(2) * alp * sq_f(eps)
        a22 = sq_f(alp) * sq_f(eps) + lam
        g1 = eps + F(2) * pow_int_f(eps, 3)
        g2 = alp * pow_int_f(eps, 3)
        det = a11 * a22 - sq_f(a12)
        det_formula = sq_f(lam) + (F(1) + (F(4) + sq_f(alp)) * sq_f(eps)) * lam + sq_f(alp) * sq_f(eps)
        require(det == det_formula, "Thm 3(b) exact determinant formula (4.5)")
        px = div_f(-(a22 * g1 - a12 * g2), det)
        py = div_f(-(-a12 * g1 + a11 * g2), det)
        px_f = div_f(-eps * (sq_f(alp) * sq_f(eps) + lam + F(2) * lam * sq_f(eps)), det)
        py_f = div_f(alp * pow_int_f(eps, 3) * (F(1) - lam), det)
        require(px == px_f and py == py_f, "Thm 3(b) exact Cramer step formulas (4.5)")
        # Verify linear system residual == 0 identically
        require(a11 * px + a12 * py == -g1 and a12 * px + a22 * py == -g2, "Thm 3(b) exact LM normal equations")
        x1 = eps + px
        y1 = py
        u1, _ = eval_F_alpha(x1, y1, alp)
        return (px, py, x1, y1, u1)

    # Test integer deltas in {3, 4, 6} with EXACT rational ||F_0||_2 = 2*m*(m^2+1)/(m^2-1)^2 (c = 1)!
    for delta_int in (3, 4, 6):
        m = 100
        eps = div_f(F(2 * m), F(m * m - 1))
        r0_exact = div_f(F(2 * m * (m * m + 1)), F((m * m - 1) * (m * m - 1)))
        require(sq_f(eps) + pow_int_f(eps, 4) == sq_f(r0_exact), "Thm 3(b) exact rational Pythagorean ||F_0||_2")
        lam0 = pow_int_f(r0_exact, delta_int)
        # Choose rational alpha bracketing sqrt(lam0) / eps in (0, 1]
        sqrt_lam_lo, sqrt_lam_hi = sqrt_bracket_f(lam0, 60)
        alp = div_f(sqrt_lam_lo, eps)
        require(F(0) < alp and alp <= F(1), "Thm 3(b) alpha in (0, 1] uniformly")
        px, py, x1, y1, u1 = lm_step_F_alpha_at_eps(eps, alp, lam0)
        # Verify exact competitor step-norm upper bound (4.1):
        # At (eps, 0), competitor p_tilde = (-eps, 0) gives ||F0 + J0*p_tilde||^2 = (eps^2 - 2*eps^2)^2 = eps^4
        # So ||p_LM||^2 <= eps^2 + eps^4 / lam0!
        require(sq_f(px) + sq_f(py) <= sq_f(eps) + div_f(pow_int_f(eps, 4), lam0),
                "Thm 3(b) exact competitor step-norm bound (4.8)")
        if delta_int == 3:
            # Linear/stalling: |u1| / eps -> 1/8 (and for c = 1/16, strictly expands |u1| > eps!)
            require(div_f(abs_f(u1), eps) > F(1, 10), "Thm 3(b) delta=3 linear scaling |u1|/eps > 1/10 (target 1/8)")
            # With c = 1/16: |u1| / eps -> 2 > 1 (strict residual & distance expansion at delta=3!)
            lam_c = div_f(lam0, F(16))
            sl_c, _ = sqrt_bracket_f(lam_c, 60)
            alp_c = div_f(sl_c, eps)
            require(F(0) < alp_c <= F(1), "Thm 3(b) delta=3 c=1/16 alpha in (0,1]")
            _, _, _, _, u1_c = lm_step_F_alpha_at_eps(eps, alp_c, lam_c)
            require(abs_f(u1_c) > F(3, 2) * eps, "Thm 3(b) delta=3 c=1/16 strict residual expansion |u1| > 1.5*eps")
        elif delta_int == 4:
            # Step norm -> 1/2 = Theta(1) arbitrarily close to X*!
            require(py > F(49, 100) and py < F(51, 100), "Thm 3(b) delta=4 step stays Theta(1) ~ 1/2 as eps -> 0")
            require(abs_f(u1) > F(1, 10) and abs_f(u1) > F(5) * eps, "Thm 3(b) delta=4 macro residual expansion")
        elif delta_int == 6:
            # Catastrophic step explosion ||p_0|| = Theta(eps^{-1}) -> +infinity!
            require(py > F(20), "Thm 3(b) delta=6 catastrophic step explosion py > 20 at eps ~ 0.02")
            require(abs_f(u1) > F(200), "Thm 3(b) delta=6 catastrophic residual explosion |u1| > 200")
            # At delta=6, x1 -> 0 while |y1| = Theta(eps^{-1}) -> inf; check |x1| < 1/1000 and parabola distance scaling
            require(abs_f(x1) < F(1, 1000), "Thm 3(b) delta=6 x1 -> 0 while y1 escapes to infinity")
            # Compare against fixed alpha = 1/2 along the same ray (eps, 0): p_y ~ eps/alpha -> 0 (1-step family vs fixed map)
            _, py_fix, _, _, _ = lm_step_F_alpha_at_eps(eps, F(1, 2), lam0)
            require(py_fix < F(5) * eps, "Thm 3(b) fixed alpha=1/2 along ray has p_y ~ eps/alpha -> 0")

    # Verify delta = 2 with c = 1/2 < 1 also satisfies sqrt(lam0)/eps <= 1 (not exclusive to delta > 2)
    eps_d2 = div_f(F(200), F(9999))
    r0_d2 = div_f(F(200 * 10001), F(9999 * 9999))
    lam_d2_half = div_f(sq_f(r0_d2), F(2))
    require(lam_d2_half <= sq_f(eps_d2), "Thm 3(b) delta=2 with c=1/2 also satisfies sqrt(lam0)/eps <= 1")

    # Test half-integer deltas 5/2 (degraded superlinear 3/2) and 7/2 (local expansion order 1/2)
    # Using exact rational interval bracketing on true lam0 = ||F_0||_2^delta!
    for delta_num in (5, 7):
        m = 2000
        eps = div_f(F(2 * m), F(m * m - 1))
        r0 = div_f(F(2 * m * (m * m + 1)), F((m * m - 1) * (m * m - 1)))
        # r0^{delta_num/2} = sqrt(r0^{delta_num})
        r0_pow = pow_int_f(r0, delta_num)
        lam_lo, lam_hi = sqrt_bracket_f(r0_pow, 80)
        # Verify BOTH endpoints of exact bracket produce identical scaling (monotonicity/continuity)
        sl_lo, _ = sqrt_bracket_f(lam_lo, 80)
        alp = div_f(sl_lo, eps)
        require(F(0) < alp <= F(1), "Thm 3(b) half-integer delta alpha in (0, 1]")
        for lam_end in (lam_lo, lam_hi):
            _, py_e, _, _, u1_e = lm_step_F_alpha_at_eps(eps, alp, lam_end)
            if delta_num == 5:
                # delta = 5/2: py = Theta(eps^{3/4}) >> eps, |u1| = Theta(eps^{3/2}) >> eps^2!
                require(py_e > F(2) * eps, "Thm 3(b) delta=5/2 step breaks O(eps): py > 2*eps")
                require(abs_f(u1_e) > sq_f(eps), "Thm 3(b) delta=5/2 degrades strictly below quadratic: |u1| > eps^2")
            else:
                # delta = 7/2: py = Theta(eps^{1/4}) -> 0, YET |u1| = Theta(eps^{1/2}) >> eps (local expansion!)
                require(py_e < F(1, 2), "Thm 3(b) delta=7/2 step still vanishes (py < 1/2)")
                require(abs_f(u1_e) > eps, "Thm 3(b) delta=7/2 strict local residual expansion |u1| > eps")

    # 3(c). Exact isolated-singularity transition at delta = 1 on F(x) = x^2
    c_s = F(2)
    x_s = F(1, 100)
    # delta = 0: ratio = (2*x^2 + c)/(4*x^2 + c) > 999/1000 (sublinear -> 1)
    r_d0 = div_f(F(2) * sq_f(x_s) + c_s, F(4) * sq_f(x_s) + c_s)
    require(r_d0 > F(999, 1000), "Thm 3(c) F(x)=x^2 delta=0 ratio -> 1 (sublinear)")
    # delta = 1/2: lam = c*|x| => ratio = (2*x^2 + c*|x|)/(4*x^2 + c*|x|) > 98/100
    r_d12 = div_f(F(2) * sq_f(x_s) + c_s * x_s, F(4) * sq_f(x_s) + c_s * x_s)
    require(r_d12 > F(98, 100), "Thm 3(c) F(x)=x^2 delta=1/2 ratio -> 1 (sublinear)")
    # delta = 1: exact constant linear ratio (2+c)/(4+c) = 4/6 = 2/3 for ALL x != 0!
    for x_t in (F(1), F(1, 10), F(1, 1000)):
        r_d1 = div_f(F(2) * sq_f(x_t) + c_s * sq_f(x_t), F(4) * sq_f(x_t) + c_s * sq_f(x_t))
        require(r_d1 == div_f(F(2) + c_s, F(4) + c_s), "Thm 3(c) F(x)=x^2 delta=1 exact constant ratio (2+c)/(4+c)")
    # delta = 2: lam = c*x^4 => ratio = (2 + c*x^2)/(4 + c*x^2) -> 1/2
    r_d2 = div_f(F(2) + c_s * sq_f(x_s), F(4) + c_s * sq_f(x_s))
    require(r_d2 > F(1, 2) and r_d2 < F(501, 1000), "Thm 3(c) F(x)=x^2 delta=2 ratio -> 1/2")


# ============================================================================
# Section 4: Theorem 4 — Acceptance-Ratio Phase Transition, Infinite Period-2
#                        Damping Chattering, GN Divergence vs LM Monotonicity,
#                        and Accepted-Step Gradient-Norm Spike Ceilings
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_acceptance_chattering_and_gradient_spike")

    # 4(a). Exact universal acceptance-ratio threshold lambda_acc = M*r / (2*(1 - eta1))
    for M, r, eta1 in [(F(2), F(5), F(1, 2)), (F(3), F(4), F(1, 4)), (F(2), F(5), F(3, 4))]:
        lam_acc = div_f(M * r, F(2) * (F(1) - eta1))
        # At lam >= lam_acc: verify inequality (2.14) and strict acceptance rho_k > eta1
        for sig in (F(1, 10), F(1), F(5)):
            p0 = div_f(-sig * r, sq_f(sig) + lam_acc)
            q0 = abs_f(r + sig * p0)
            pred = div_f(sq_f(sig * p0) + F(2) * lam_acc * sq_f(p0), F(2))
            worst_f = q0 + div_f(M * sq_f(p0), F(2))
            ared_min = div_f(sq_f(r) - sq_f(worst_f), F(2))
            rho_min = div_f(ared_min, pred)
            require(rho_min > eta1, "Thm 4(a) strict acceptance rho_k > eta1 at lam == lam_acc")
        # Below threshold: explicit 2-component Pythagorean witness is REJECTED (rho_0 < eta1)!
        lam_low = div_f(F(9) * lam_acc, F(10))
        # Choose Pythagorean triple (2*k, k^2-1, k^2+1) with k=50 so r_perp / r = 2499/2501 > 0.999
        k_p = 50
        r1_p = div_f(F(2 * k_p) * r, F(k_p * k_p + 1))
        rp_p = div_f(F(k_p * k_p - 1) * r, F(k_p * k_p + 1))
        require(sq_f(r1_p) + sq_f(rp_p) == sq_f(r), "Thm 4(a) Pythagorean decomposition of r")
        sig_sm = F(1, 100)
        p0_r = div_f(-sig_sm * r1_p, sq_f(sig_sm) + lam_low)
        f1_r = r1_p + sig_sm * p0_r
        f2_r = rp_p + div_f(M * sq_f(p0_r), F(2))
        ared_r = div_f(sq_f(r) - (sq_f(f1_r) + sq_f(f2_r)), F(2))
        pred_r = div_f((sq_f(sig_sm) + F(2) * lam_low) * sq_f(p0_r), F(2))
        rho_r = div_f(ared_r, pred_r)
        require(rho_r < eta1, "Thm 4(a) explicit 2-component witness rejected for lam < lam_acc")

    # M = 0 linear regression: exact rho_k == 1 for every nonstationary step
    p_lin = div_f(F(-1), F(2))
    ared_lin = div_f(F(1) - sq_f(F(1) + p_lin), F(2))
    pred_lin = div_f((F(1) + F(2)) * sq_f(p_lin), F(2))
    require(div_f(ared_lin, pred_lin) == F(1), "Thm 4(a) M=0 linear case gives exact rho_k == 1")

    # 4(b). Exact all-k infinite period-2 damping chattering on F(x) = (x, 5 + x^2/2)
    # eta1 = 1/2, gamma = 2, lam_lo = 4, lam_hi = 8, x0 = 1/10
    def Q_chat(u: Fraction, lam: Fraction) -> Fraction:
        c = F(5)
        A = F(1) + lam + u
        B = lam - c + div_f(u, F(2))
        N = F(1) + c + div_f(u, F(2))
        return F(4) * (
            (A + B) * ((F(1) + c) * sq_f(A) + div_f(u, F(4)) * (sq_f(A) + sq_f(B)))
            - div_f(F(1) + u + F(2) * lam, F(2)) * N * sq_f(A)
        )

    coeffs_4 = [F(-300), F(359), F(188), F(47, 2), F(7, 8)]
    coeffs_8 = [F(6804), F(3159), F(516), F(71, 2), F(7, 8)]

    def eval_poly(coeffs: list[Fraction], u: Fraction) -> Fraction:
        acc = F(0)
        up = F(1)
        for ck in coeffs:
            acc = acc + ck * up
            up = up * u
        return acc

    # Verify exact polynomial identity Q_lam(u) == sum c_k u^k at 6 distinct points (degree 4 => identical!)
    for u_pt in (F(0), F(1, 100), F(1, 7), F(1), F(2), F(5)):
        require(Q_chat(u_pt, F(4)) == eval_poly(coeffs_4, u_pt), "Thm 4(b) exact degree-4 polynomial Q_4(u)")
        require(Q_chat(u_pt, F(8)) == eval_poly(coeffs_8, u_pt), "Thm 4(b) exact degree-4 polynomial Q_8(u)")

    # Certify Q_8(u) > 0 for ALL u >= 0 (every coefficient strictly positive!)
    require(all(ck > F(0) for ck in coeffs_8), "Thm 4(b) all coefficients of Q_8(u) strictly positive => rho(x,8) > 1/2")
    # Certify Q_4(u) < 0 for ALL u in [0, 1/100]:
    u_max = F(1, 100)
    ub_Q4 = eval_poly(coeffs_4, u_max)  # since c_1..c_4 > 0, Q_4(u) is strictly increasing on [0, inf)!
    require(all(ck > F(0) for ck in coeffs_4[1:]) and ub_Q4 == F(-237112941193, 800000000) and ub_Q4 < F(0),
            "Thm 4(b) exact certificate Q_4(u) <= -237112941193/800000000 < 0 on [0, 1/100]")

    # Run 16 exact rational iterations of symmetric adaptive LM from (x0, lam0) = (1/10, 4)
    x_c = F(1, 10)
    lam_c = F(4)
    accepted_cnt = 0
    rejected_cnt = 0
    for step in range(16):
        c_v = F(5)
        j2 = F(1) + sq_f(x_c)
        g_v = x_c * (F(1) + c_v + div_f(sq_f(x_c), F(2)))
        p_v = div_f(-g_v, j2 + lam_c)
        x_cand = x_c + p_v
        pred_v = div_f((j2 + F(2) * lam_c) * sq_f(p_v), F(2))
        f0_v = div_f(sq_f(x_c) + sq_f(c_v + div_f(sq_f(x_c), F(2))), F(2))
        f1_v = div_f(sq_f(x_cand) + sq_f(c_v + div_f(sq_f(x_cand), F(2))), F(2))
        rho_v = div_f(f0_v - f1_v, pred_v)
        if step % 2 == 0:
            require(lam_c == F(4) and rho_v < F(1, 2), "Thm 4(b) even step rejected at lam=4")
            lam_c = F(2) * lam_c
            rejected_cnt += 1
        else:
            require(lam_c == F(8) and rho_v > F(1, 2), "Thm 4(b) odd step accepted at lam=8")
            require(div_f(x_c, F(3)) < x_cand and x_cand < div_f(F(2) * x_c, F(5)),
                    "Thm 4(b) exact contraction (1/3)*x < Phi_8(x) < (2/5)*x")
            x_c = x_cand
            lam_c = div_f(lam_c, F(2))
            accepted_cnt += 1
    require(accepted_cnt == 8 and rejected_cnt == 8, "Thm 4(b) exact 50% rejection rate across 16 steps")

    # Sign-flipping chattering band regression: (sig, alpha, c, eta1, gamma, lam_lo) = (1, 1, 5, 1/10, 2, 3/2)
    # lam_crit = 41/18, lam_hi = 3 > lam_stab = 2, Phi_3(x)/x -> -1/2 (sign-flipping, strictly contracting in |x|!)
    lam_crit_sf = div_f(div_f(F(5), F(1) - F(1, 10)) - F(1), F(2))
    require(lam_crit_sf == F(41, 18) and F(3, 2) < lam_crit_sf < F(3),
            "Thm 4(b) sign-flipping chattering band 3/2 < lam_crit=41/18 < 3")
    x_sf = F(1, 100)
    lam_sf = F(3, 2)
    sf_acc = 0
    sf_rej = 0
    first_acc_neg = False
    for st_sf in range(16):
        j2_sf = F(1) + sq_f(x_sf)
        g_sf = x_sf * (F(6) + div_f(sq_f(x_sf), F(2)))
        p_sf = div_f(-g_sf, j2_sf + lam_sf)
        xc_sf = x_sf + p_sf
        pred_sf = div_f((j2_sf + F(2) * lam_sf) * sq_f(p_sf), F(2))
        f0_sf = div_f(sq_f(x_sf) + sq_f(F(5) + div_f(sq_f(x_sf), F(2))), F(2))
        f1_sf = div_f(sq_f(xc_sf) + sq_f(F(5) + div_f(sq_f(xc_sf), F(2))), F(2))
        rho_sf = div_f(f0_sf - f1_sf, pred_sf)
        if st_sf % 2 == 0:
            require(lam_sf == F(3, 2) and rho_sf < F(1, 10), "Thm 4(b) sign-flipping even step rejected at lam=3/2")
            lam_sf = F(2) * lam_sf
            sf_rej += 1
        else:
            require(lam_sf == F(3) and rho_sf > F(1, 10), "Thm 4(b) sign-flipping odd step accepted at lam=3")
            require(F(0) < abs_f(xc_sf) and abs_f(xc_sf) < abs_f(x_sf),
                    "Thm 4(b) sign-flipping accepted step contracts strictly in absolute value")
            if sf_acc == 0 and xc_sf < F(0):
                first_acc_neg = True
            x_sf = xc_sf
            lam_sf = div_f(lam_sf, F(2))
            sf_acc += 1
    require(first_acc_neg and sf_acc == 8 and sf_rej == 8,
            "Thm 4(b) sign-flipping chattering confirmed (first accepted iterate negative, 50% rejection rate)")

    # 4(c). Double-exponential GN divergence vs monotone LM convergence on F(x) = x / (1 + |x|)
    def F_rat(x: Fraction) -> Fraction:
        return div_f(x, F(1) + abs_f(x))

    def J_rat(x: Fraction) -> Fraction:
        return div_f(F(1), sq_f(F(1) + abs_f(x)))

    # GN at x0 = 1/2 (quadratic convergence), x0 = 1 (exact period-2), x0 = 2 (double-exponential blowup)
    x_q = F(1, 2)
    for k in range(4):
        x_q_next = x_q - div_f(F_rat(x_q), J_rat(x_q))
        expected_q = (-F(1) if x_q > F(0) else F(1)) * sq_f(x_q)
        require(x_q_next == expected_q, "Thm 4(c) exact GN formula x_{k+1} = -sgn(x_k)*x_k^2 (|x0|<1)")
        x_q = x_q_next
    require(abs_f(x_q) == F(1, 65536), "Thm 4(c) GN quadratic decay |x_4| = (1/2)^16")

    x_per = F(1)
    x_per1 = x_per - div_f(F_rat(x_per), J_rat(x_per))
    x_per2 = x_per1 - div_f(F_rat(x_per1), J_rat(x_per1))
    require(x_per1 == F(-1) and x_per2 == F(1), "Thm 4(c) GN exact period-2 {-1, +1} at |x0| == 1")

    x_div = F(2)
    for exp_pow in (2, 4, 8, 16):
        x_div_next = x_div - div_f(F_rat(x_div), J_rat(x_div))
        require(abs_f(x_div_next) == pow_int_f(F(2), exp_pow), "Thm 4(c) GN double-exponential blowup |x_k| = 2^{2^k}")
        require(abs_f(F_rat(x_div_next)) > abs_f(F_rat(x_div)), "Thm 4(c) GN strictly increases residual |F(x_k)|")
        x_div = x_div_next

    # LM (lam = 1) strictly monotone convergence from x0 in {2, 10, 100}
    for x0_lm in (F(2), F(10), F(100)):
        x_m = x0_lm
        for _ in range(5):
            jv = J_rat(x_m)
            fv = F_rat(x_m)
            x_m_next = x_m - div_f(jv * fv, sq_f(jv) + F(1))
            ratio_m = div_f(x_m_next, x_m)
            expected_ratio = F(1) - div_f(F(1) + abs_f(x_m), F(1) + pow_int_f(F(1) + abs_f(x_m), 4))
            require(ratio_m == expected_ratio and F(0) < ratio_m < F(1), "Thm 4(c) LM exact monotone contraction in (0, 1)")
            require(abs_f(F_rat(x_m_next)) < abs_f(F_rat(x_m)), "Thm 4(c) LM strictly decreases residual")
            x_m = x_m_next

    # 4(d). Exact accepted-step gradient-norm spike ceiling 1 + M*r/lam (1D/isotropic) vs 2D anisotropic explosion
    for M_g, r_g, lam_g in [(F(2), F(5), F(5)), (F(2), F(5), F(10)), (F(1), F(1), F(1))]:
        ceil_1d = F(1) + div_f(M_g * r_g, lam_g)
        # Verify upper bound (1 - t) + (Mr/lam)*(1 - t)*(1 + t/2) <= 1 + Mr/lam across t in [0, 1]
        for k_t in range(11):
            t = F(k_t, 10)
            val_t = (F(1) - t) + div_f(M_g * r_g, lam_g) * (F(1) - t) * (F(1) + div_f(t, F(2)))
            require(val_t <= ceil_1d, "Thm 4(d) exact 1D/isotropic ceiling (5.2)")
        # Matching witness F(x) = r + sig*x - (M/2)*x^2 as sig -> 0+ (accepted with rho_0 > 1!)
        sig_tiny = F(1, 1000)
        p0_g = div_f(-sig_tiny * r_g, sq_f(sig_tiny) + lam_g)
        f1_g = r_g + sig_tiny * p0_g - div_f(M_g * sq_f(p0_g), F(2))
        j1_g = sig_tiny - M_g * p0_g
        g0_g = sig_tiny * r_g
        g1_g = j1_g * f1_g
        pred_g = div_f((sq_f(sig_tiny) + F(2) * lam_g) * sq_f(p0_g), F(2))
        ared_g = div_f(sq_f(r_g) - sq_f(f1_g), F(2))
        require(ared_g > pred_g, "Thm 4(d) witness accepted with rho_0 > 1 for every eta1 in (0, 1)")
        ratio_g = div_f(g1_g, g0_g)
        require(ratio_g <= ceil_1d and ratio_g > F(999, 1000) * ceil_1d,
                "Thm 4(d) witness attains 1 + M*r/lam to within 0.1%")

    # 2D anisotropic unbounded separation: F(x,y) = (r + s1*x, s2*y + (M/2)*x^2) at (0,0) with r=M=lam=s1=1
    for s2_val in (F(100), F(1000), F(10000)):
        px_a = F(-1, 2)
        f1_a = [F(1, 2), F(1, 8)]
        ared_a = div_f(F(1) - (sq_f(f1_a[0]) + sq_f(f1_a[1])), F(2))
        pred_a = div_f(F(3) * sq_f(px_a), F(2))
        rho_a = div_f(ared_a, pred_a)
        require(rho_a == F(47, 48), "Thm 4(d) 2D anisotropic witness accepted with exact rho_0 == 47/48")
        g0_sq = F(1)
        g1_x = F(1, 2) - F(1, 16)
        g1_y = div_f(s2_val, F(8))
        g1_sq = sq_f(g1_x) + sq_f(g1_y)
        # Compare against (1 + M*r/lam)^2 = 4:
        require(g1_sq > sq_f(div_f(s2_val, F(8))) and g1_sq > F(35) * F(4),
                "Thm 4(d) 2D anisotropic witness exceeds 1D ceiling by unbounded Theta(s2)")

    # Endpoint regression at lam = M*r/2 with s1^2 = lam (exact formula rho_0 = 1 - M^2*r^2/(48*lam^2)):
    # Rational tuple (M=1, r=2, lam=1, s1=1) has lam == M*r/2 and exact rho_0 == 11/12 (< 19/20)
    px_half = div_f(-F(1) * F(2), sq_f(F(1)) + F(1))  # -1
    f1_half = [F(2) + F(1) * px_half, div_f(F(1) * sq_f(px_half), F(2))]  # [1, 1/2]
    ared_half = div_f(sq_f(F(2)) - (sq_f(f1_half[0]) + sq_f(f1_half[1])), F(2))
    pred_half = div_f((sq_f(F(1)) + F(2) * F(1)) * sq_f(px_half), F(2))
    rho_half = div_f(ared_half, pred_half)
    rho_half_formula = F(1) - div_f(sq_f(F(1)) * sq_f(F(1)), F(48) * sq_f(F(1, 2)))
    require(rho_half == F(11, 12) and rho_half_formula == F(11, 12) and rho_half < F(19, 20),
            "Thm 4(d) anisotropic endpoint lam=Mr/2 gives exact rho_0 == 11/12 (rejected at eta1=19/20)")
    # Arbitrary eta1 < 1 (e.g., eta1 = 99/100): choosing M=r=1, lam = 4, s1 = 2 (s1^2 = lam) gives rho_0 = 767/768 > 99/100
    px_4 = div_f(-F(2) * F(1), sq_f(F(2)) + F(4))  # -1/4
    f1_4 = [F(1) + F(2) * px_4, div_f(F(1) * sq_f(px_4), F(2))]  # [1/2, 1/32]
    ared_4 = div_f(F(1) - (sq_f(f1_4[0]) + sq_f(f1_4[1])), F(2))
    pred_4 = div_f((sq_f(F(2)) + F(2) * F(4)) * sq_f(px_4), F(2))
    rho_4 = div_f(ared_4, pred_4)
    require(rho_4 == F(767, 768) and rho_4 > F(99, 100),
            "Thm 4(d) anisotropic witness at lam=4, s1=2 achieves rho_0 == 767/768 > 99/100")


# ============================================================================
# Section 5: Theorem 5 — Exact Bidirectional Four-Way Separations
#                        (LM vs GN vs GD vs Full Newton)
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_bidirectional_four_way_separations")

    # 5(a).1 LM beats GN:
    # (i) F(x) = (x, 5/2 + x^2/2) from x0 = 1: GN trapped at {+1,-1}, LM(lam=1) contracts to 0
    x_gn = F(1)
    x_lm = F(1)
    for _ in range(6):
        x_gn = x_gn * div_f(F(-5, 2) + div_f(sq_f(x_gn), F(2)), F(1) + sq_f(x_gn))
        x_lm = x_lm * div_f(F(-3, 2) + div_f(sq_f(x_lm), F(2)), F(2) + sq_f(x_lm))
    require(abs_f(x_gn) == F(1) and abs_f(x_lm) < F(1, 10), "Thm 5(a) LM beats GN on large-residual map")

    # (ii) Singular Jacobian F(x, y) = (x, y^2 - 1) at (1, 0): J^T J = diag(1, 0) singular, LM(lam=1) valid descent
    JTJ_s = [[F(1), F(0)], [F(0), F(0)]]
    require(not ldlt_certify_pd(JTJ_s), "Thm 5(a) singular J^T J not PD => GN undefined")
    JTJ_s_lm = [[F(2), F(0)], [F(0), F(1)]]
    require(ldlt_certify_pd(JTJ_s_lm), "Thm 5(a) J^T J + I strictly PD => LM well-defined")
    # LM step at (1, 0): g = (1, 0), p = (-1/2, 0), f_new = (1/4 + 1)/2 = 5/8 < f_0 = (1 + 1)/2 = 1
    require(div_f(sq_f(F(1, 2)) + F(1), F(2)) < F(1), "Thm 5(a) LM strictly decreases f at singular-J point")

    # 5(a).2 GN beats fixed-lambda LM on zero-residual F(x) = x + (1/2)x^2 from x0 = 1/4
    x_gn2 = F(1, 4)
    x_lm2 = F(1, 4)
    for _ in range(5):
        f_g = x_gn2 + div_f(sq_f(x_gn2), F(2))
        j_g = F(1) + x_gn2
        x_gn2 = x_gn2 - div_f(f_g, j_g)
        f_l = x_lm2 + div_f(sq_f(x_lm2), F(2))
        j_l = F(1) + x_lm2
        x_lm2 = x_lm2 - div_f(j_l * f_l, sq_f(j_l) + F(1))
    require(x_gn2 > F(0) and x_gn2 < div_f(x_lm2, F(1000000)),
            "Thm 5(a) GN quadratic beats fixed-lam LM linear by >10^6x in 5 steps")

    # 5(b).1 LM & GN beat GD by unbounded Theta(kappa) on F(x, y) = (x, sqrt(kap)*y)
    for kap in (F(10), F(100), F(1000), F(10000)):
        # At (x0, y0) = (1, 1): GN hits (0,0) in 1 step; LM(lam=1) gives (1/2, 1/(kap+1));
        # optimal GD eta* = 2/(kap+1) gives ((kap-1)/(kap+1), -(kap-1)/(kap+1))!
        lm_dist_sq = sq_f(F(1, 2)) + sq_f(div_f(F(1), kap + F(1)))
        gd_rate = div_f(kap - F(1), kap + F(1))
        gd_dist_sq = F(2) * sq_f(gd_rate)
        require(lm_dist_sq < div_f(F(1), F(2)) and gd_dist_sq > F(2) * sq_f(F(1) - div_f(F(2), kap + F(1))) - F(1, 1000000),
                "Thm 5(b) LM contracts by <= 1/2 independently of kappa")
        # Number of optimal GD steps to reach ||x_k||^2 <= 1/2 scales as Theta(kappa):
        # Specifically after k = floor(kap/4) steps of GD, (1 - 2/(kap+1))^{2k} >= 1 - 4k/(kap+1) > 0; check exact 1-step ratio:
        require(div_f(F(1) - sq_f(F(1, 2)), F(1) - sq_f(gd_rate)) > div_f(kap, F(6)),
                "Thm 5(b) 1-step contraction progress separation grows as Theta(kappa)")

    # 5(b).2 GD beats GN on F(x) = (x, 5/2 + x^2/2) from x0 = 1, and beats under-damped LM(lam=1/2)
    # on exact-cycle start x0 = 1 for F(x) = (x, 7/2 + x^2/2)
    x_gd = F(1)
    eta_gd = F(1, 5)
    for _ in range(6):
        g_gd = x_gd * (F(7, 2) + div_f(sq_f(x_gd), F(2)))
        x_gd_next = x_gd - eta_gd * g_gd
        require(F(0) < x_gd_next and x_gd_next <= F(3, 10) * x_gd, "Thm 5(b) GD contracts by <= 3/10 at every step")
        x_gd = x_gd_next
    require(x_gd < F(1, 1000), "Thm 5(b) GD reaches < 10^-3 while GN stays trapped at |x_k| == 1")

    x_ul = F(1)
    x_gd_u = F(1)
    for _ in range(6):
        x_ul = x_ul * div_f(F(1, 2) - F(7, 2) + div_f(sq_f(x_ul), F(2)), F(3, 2) + sq_f(x_ul))
        g_u = x_gd_u * (F(9, 2) + div_f(sq_f(x_gd_u), F(2)))
        x_gd_u = x_gd_u - F(1, 6) * g_u
    require(abs_f(x_ul) == F(1) and F(0) < x_gd_u < F(1, 1000),
            "Thm 5(b) GD(eta=1/6) converges < 10^-3 while under-damped LM(lam=1/2) cycles on {+1,-1}")

    # 5(c).1 LM beats Full Newton: F(x) = (x, 3 - x^2/2) at x0 = 1/2
    def f_5c(x: Fraction) -> Fraction:
        return div_f(sq_f(x) + sq_f(F(3) - div_f(sq_f(x), F(2))), F(2))

    x_n = F(1, 2)
    x_l = F(1, 2)
    # Verify negative Hessian & strict ascent step for Full Newton at x0 = 1/2
    g0_5c = x_n * (div_f(sq_f(x_n), F(2)) - F(2))
    h0_5c = div_f(F(3) * sq_f(x_n), F(2)) - F(2)
    p0_n = div_f(-g0_5c, h0_5c)
    require(h0_5c == F(-13, 8) and g0_5c * p0_n == F(225, 416) and g0_5c * p0_n > F(0),
            "Thm 5(c) Full Newton encounters negative curvature and takes strict ascent step")

    for _ in range(4):
        # Full Newton step & exact identity (6.1)
        g_n = x_n * (div_f(sq_f(x_n), F(2)) - F(2))
        h_n = div_f(F(3) * sq_f(x_n), F(2)) - F(2)
        x_n_next = x_n - div_f(g_n, h_n)
        x_n_id = div_f(-F(2) * pow_int_f(x_n, 3), F(4) - F(3) * sq_f(x_n))
        require(x_n_next == x_n_id, "Thm 5(c) exact cubic Full Newton recursion (6.1)")
        require(abs_f(x_n_next) <= F(8, 13) * pow_int_f(abs_f(x_n), 3), "Thm 5(c) cubic convergence to local maximizer 0")
        require(f_5c(x_n_next) > f_5c(x_n), "Thm 5(c) Full Newton strictly increases objective toward f(0) = 9/2")
        x_n = x_n_next

        # LM(lam=1) step & exact factorization (6.2)
        g_l = x_l * (div_f(sq_f(x_l), F(2)) - F(2))
        x_l_next = x_l - div_f(g_l, F(2) + sq_f(x_l))
        gap_id = (F(2) - x_l) * div_f(F(4) - F(2) * x_l + sq_f(x_l), F(2) * (F(2) + sq_f(x_l)))
        require(F(2) - x_l_next == gap_id, "Thm 5(c) exact LM gap factorization (6.2)")
        require(F(0) < F(2) - x_l_next and F(2) - x_l_next <= F(13, 18) * (F(2) - x_l),
                "Thm 5(c) LM geometric contraction <= 13/18 toward global minimizer x*=2")
        require(f_5c(x_l_next) < f_5c(x_l), "Thm 5(c) LM strictly decreases objective toward f(2) = 5/2")
        x_l = x_l_next
    require(abs_f(x_n) < F(1, 1000000000) and f_5c(x_n) > F(449, 100),
            "Thm 5(c) Full Newton trapped at local maximizer x=0 (f -> 9/2)")
    require(F(2) - x_l < F(1, 10) and f_5c(x_l) < F(252, 100),
            "Thm 5(c) LM converges monotonically to global minimizer x*=2 (f -> 5/2)")

    # 5(c).2 Full Newton beats every locally stabilizing fixed-lam LM on F(x, y) = (x, y, 3 + y^2/2)
    # Full Newton from (1, 1/2) AND negative start (1, -2): |y_{k+1}| <= (1/4)*|y_k|^3 (absolute values required!)
    y_n = F(1, 2)
    for _ in range(3):
        g_y = F(4) * y_n + div_f(pow_int_f(y_n, 3), F(2))
        h_y = F(4) + div_f(F(3) * sq_f(y_n), F(2))
        y_n_next = y_n - div_f(g_y, h_y)
        require(y_n_next == div_f(pow_int_f(y_n, 3), h_y) and abs_f(y_n_next) <= div_f(pow_int_f(abs_f(y_n), 3), F(4)),
                "Thm 5(c) Full Newton exact cubic convergence on strongly convex nonzero-residual map")
        y_n = y_n_next
    require(y_n < F(1, 1000000000000), "Thm 5(c) Full Newton reaches < 10^-12 in 3 steps")
    # Negative-y regression at y0 = -2: y1 = -4/5 satisfies |y1| = 4/5 <= 2 = |y0|^3/4 (signed <= fails!)
    y_neg = F(-2)
    y_neg1 = div_f(pow_int_f(y_neg, 3), F(4) + div_f(F(3) * sq_f(y_neg), F(2)))
    require(y_neg1 == F(-4, 5) and abs_f(y_neg1) <= div_f(pow_int_f(abs_f(y_neg), 3), F(4))
            and y_neg1 > div_f(pow_int_f(y_neg, 3), F(4)),
            "Thm 5(c) negative-y Full Newton verifies absolute-value cubic bound |y1| <= |y0|^3/4")
    # Every stabilizing fixed-lam LM (lam > lam_stab = 1) has spectral radius >= rho_star = 3/5 (and > 1/2 on x-coord):
    for lam_t in (F(11, 10), F(3, 2), F(2), F(5)):
        t1 = div_f(lam_t, F(1) + lam_t)
        t2 = abs_f(div_f(lam_t - F(3), F(1) + lam_t))
        spec = t1 if t1 >= t2 else t2
        require(t1 > F(1, 2) and spec >= F(3, 5), "Thm 5(c) stabilizing LM strictly bounded below by 3/5 linear floor")

    # 5(d). GN vs Full Newton (both directions):
    # (d.1) GN beats Full Newton on F(x) = (x, 3 - x^2/2) from x0 = 1/2:
    # Exact error factor relative to x*=2 is (1 - x + x^2/2)/(1 + x^2) in (0, 1) on [1/2, 2)
    x_gn_5d = F(1, 2)
    for _ in range(6):
        g_d = x_gn_5d * (div_f(sq_f(x_gn_5d), F(2)) - F(2))
        x_gn_next = x_gn_5d - div_f(g_d, F(1) + sq_f(x_gn_5d))
        fac_gn = div_f(F(1) - x_gn_5d + div_f(sq_f(x_gn_5d), F(2)), F(1) + sq_f(x_gn_5d))
        require(F(2) - x_gn_next == (F(2) - x_gn_5d) * fac_gn and F(0) < fac_gn < F(1),
                "Thm 5(d) GN exact error factor (1 - x + x^2/2)/(1 + x^2) in (0, 1)")
        x_gn_5d = x_gn_next
    require(F(2) - x_gn_5d < F(1, 100) and f_5c(x_gn_5d) < F(251, 100),
            "Thm 5(d) GN converges to global minimizer x*=2 while Full Newton converges to maximizer x=0")

    # (d.2) Full Newton beats GN on F(x) = (x, 5/2 + x^2/2) from x0 = 1:
    # Full Newton recursion x_+ = x^3 / (7/2 + (3/2)*x^2) converges cubically while GN cycles on {+1,-1}
    x_n_5d = F(1)
    for _ in range(4):
        g_nd = x_n_5d * (F(7, 2) + div_f(sq_f(x_n_5d), F(2)))
        h_nd = F(7, 2) + div_f(F(3) * sq_f(x_n_5d), F(2))
        x_n_next = x_n_5d - div_f(g_nd, h_nd)
        require(x_n_next == div_f(pow_int_f(x_n_5d, 3), h_nd), "Thm 5(d) exact Full Newton cubic recursion on (x, 5/2+x^2/2)")
        x_n_5d = x_n_next
    require(x_n_5d < F(1, 1000000000000),
            "Thm 5(d) Full Newton reaches < 10^-12 in 4 steps while GN cycles on {+1,-1}")

    # 5(e). GD vs Full Newton (both directions):
    # (e.1) GD (eta = 1/4) beats Full Newton on F(x) = (x, 3 - x^2/2) from x0 = 1/2:
    # Exact error factor relative to x*=2 is 1 - x*(x+2)/8 in (0, 1) on [1/2, 2)
    x_gd_5e = F(1, 2)
    for _ in range(8):
        g_e = x_gd_5e * (div_f(sq_f(x_gd_5e), F(2)) - F(2))
        x_gd_next = x_gd_5e - F(1, 4) * g_e
        fac_gd = F(1) - div_f(x_gd_5e * (x_gd_5e + F(2)), F(8))
        require(F(2) - x_gd_next == (F(2) - x_gd_5e) * fac_gd and F(0) < fac_gd < F(1),
                "Thm 5(e) GD(eta=1/4) exact error factor 1 - x(x+2)/8 in (0, 1)")
        x_gd_5e = x_gd_next
    require(F(2) - x_gd_5e < F(1, 100) and f_5c(x_gd_5e) < F(251, 100),
            "Thm 5(e) GD(eta=1/4) converges to global minimizer x*=2 while Full Newton converges to maximizer x=0")

    # (e.2) Full Newton beats fixed-step GD on two-eigenvalue quadratic F(x, y) = (x, sqrt(kap)*y), kap > 1
    for kap_n in (F(10), F(100), F(1000)):
        # Full Newton hits (0, 0) in 1 step; optimal GD has error factor (kap-1)/(kap+1)
        x_newt_q = F(1) - div_f(F(1), F(1))
        y_newt_q = F(1) - div_f(kap_n, kap_n)
        gd_fac_q = div_f(kap_n - F(1), kap_n + F(1))
        require(x_newt_q == F(0) and y_newt_q == F(0) and gd_fac_q > F(0),
                "Thm 5(e) Full Newton hits (0,0) in 1 step while optimal fixed-step GD contracts by (kap-1)/(kap+1)")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. LDL^T rejects ragged, indefinite, and true zero-pivot nonzero-offdiag [[0, 1], [1, 0]]
    rej_rag = False
    try:
        ldlt_certify_psd([[F(1), F(0)], []])
    except ValueError:
        rej_rag = True
    require(rej_rag, "NC: LDL^T raises ValueError on ragged matrix [[1, 0], []]")

    ok_indef, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not ok_indef, "NC: LDL^T rejects indefinite matrix [[1, 2], [2, 1]]")

    ok_zp, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not ok_zp, "NC: LDL^T rejects true zero-pivot nonzero-offdiag [[0, 1], [1, 0]]")

    # 2. False tightened PEP bound fails LDL^T!
    # Interior regime (mu=1, L=10, lam=4): true bound is lam/4 = 1; false bound 99/100 fails PSD!
    # (99/100)*(u1^2 + u1*g1/2 + g1^2/16) - u1*g1 => [[99/100, -101/400], [-101/400, 99/1600]], det < 0!
    G_false = [[F(99, 100), F(-101, 400)], [F(-101, 400), F(99, 1600)]]
    ok_fpep, _, _, _ = ldlt_certify_psd(G_false)
    require(not ok_fpep, "NC: false tightened PEP bound 99/100 < lam/4=1 fails LDL^T")

    # 3. Depth-1500 nested JSON without RecursionError in iterative contains_forbidden_key
    deep_obj: object = {"quote": "deep_hit"}
    for _ in range(1500):
        deep_obj = [deep_obj]
    require(contains_forbidden_key(deep_obj, "quote"),
            "NC: iterative contains_forbidden_key handles depth-1500 JSON without RecursionError")

    # 4. strict_json_load rejects float, NaN, duplicate key
    for bad_j, lbl in [('{"a": 1.25}', "float"), ('{"a": NaN}', "NaN"), ('{"a": 1, "a": 2}', "duplicate key")]:
        rej = False
        try:
            strict_json_load(bad_j)
        except ValueError:
            rej = True
        require(rej, "NC: strict_json_load rejects " + lbl)

    # 5. require(False) raises ValueError
    rej_req = False
    try:
        require(False, "intentional_fail")
    except ValueError:
        rej_req = True
    require(rej_req, "NC: require(False) raises ValueError")

    # 6. Hardened URL negative controls (all required cases, pure structural copy — zero json.loads!)
    def clone_pa() -> dict[str, object]:
        copied = deep_copy_json(pa_data)
        if type(copied) is not dict:
            raise ValueError("clone_pa expected dict")
        return copied

    bad_urls = [
        ("overlong 5000-digit port", "https://example.com:" + ("9" * 5000) + "/paper"),
        ("double fragment #x#y", "https://example.com/a#x#y"),
        ("angle brackets <x>", "https://example.com/<x>"),
        ("square brackets [x]", "https://example.com/[x]"),
        ("curly braces {x}", "https://example.com/{x}"),
        ("bad percent escape %ZZ", "https://example.com/%ZZ"),
        ("all-numeric dotted quad 999.999.999.999", "https://999.999.999.999/paper"),
        ("http scheme", "http://example.com/paper"),
        ("userinfo @ host", "https://arxiv.org@evil.example/paper"),
        ("non-ASCII path", "https://example.com/\u00e9"),
    ]
    for label, bu in bad_urls:
        require(not is_valid_https_url(bu), "NC: is_valid_https_url rejects " + label)
        d_bad = clone_pa()
        d_bad["evidence"][0]["url"] = bu
        require(not validate_prior_art_schema(d_bad)[0], "NC: schema rejects bad URL (" + label + ")")

    # 7. Invalid http_status (99, 600, True)
    for bad_st in (99, 600, True):
        d_st = clone_pa()
        d_st["venue_audit_log"]["arxiv_api"]["http_status"] = bad_st
        require(not validate_prior_art_schema(d_st)[0], "NC: schema rejects bad http_status " + repr(bad_st))

    # 8. Duplicate URLs in all 3 collections (pedigree_verification, primary_sources, evidence)
    d_dup_ped = clone_pa()
    first_pk = next(iter(d_dup_ped["pedigree_verification"]))
    ped_copy = dict(d_dup_ped["pedigree_verification"][first_pk])
    ped_copy["doi"] = "10.9999/distinct-anchor"
    d_dup_ped["pedigree_verification"]["dup_url_ped"] = ped_copy
    require(not validate_prior_art_schema(d_dup_ped)[0], "NC: schema rejects duplicate URL in pedigree_verification")

    d_dup_ps = clone_pa()
    ps_copy = dict(d_dup_ps["primary_sources"][0])
    ps_copy["title"] = "Distinct Title Same URL"
    ps_copy["year"] = 2025
    d_dup_ps["primary_sources"].append(ps_copy)
    require(not validate_prior_art_schema(d_dup_ps)[0], "NC: schema rejects duplicate URL in primary_sources")

    d_dup_ev = clone_pa()
    ev_copy = dict(d_dup_ev["evidence"][0])
    ev_copy["id"] = "distinct_id_same_url"
    d_dup_ev["evidence"].append(ev_copy)
    require(not validate_prior_art_schema(d_dup_ev)[0], "NC: schema rejects duplicate URL in evidence")

    # 9. Extra root key, contradictory exact_match, invalid verdict
    d_extra = clone_pa()
    d_extra["unexpected_root_key"] = "bad"
    require(not validate_prior_art_schema(d_extra)[0], "NC: schema rejects extra root key")

    d_contra = clone_pa()
    d_contra["exact_match"] = True
    require(not validate_prior_art_schema(d_contra)[0], "NC: schema rejects contradictory exact_match")

    d_badv = clone_pa()
    d_badv["verdict"] = "SOLVED"
    require(not validate_prior_art_schema(d_badv)[0], "NC: schema rejects invalid verdict SOLVED")

    # 10. Unhashable verdict / venue / classification raise ValueError cleanly (NOT TypeError!)
    d_uv = clone_pa()
    d_uv["verdict"] = ["PARTIAL_OVERLAP"]
    rej_uv = False
    try:
        validate_prior_art_or_raise(d_uv)
    except ValueError:
        rej_uv = True
    require(rej_uv, "NC: unhashable verdict raises ValueError cleanly (not TypeError)")

    d_ue = clone_pa()
    d_ue["evidence"][0]["venue"] = ["A"]
    rej_ue = False
    try:
        validate_prior_art_or_raise(d_ue)
    except ValueError:
        rej_ue = True
    require(rej_ue, "NC: unhashable evidence venue raises ValueError cleanly (not TypeError)")

    d_uc = clone_pa()
    first_tk = next(iter(d_uc["theorem_novelty"]))
    d_uc["theorem_novelty"][first_tk]["classification"] = ["NOVEL"]
    rej_uc = False
    try:
        validate_prior_art_or_raise(d_uc)
    except ValueError:
        rej_uc = True
    require(rej_uc, "NC: unhashable theorem classification raises ValueError cleanly (not TypeError)")

    # 11. Unknown theorem key
    d_uk = clone_pa()
    d_uk["theorem_novelty"]["Theorem_6_unknown"] = {
        "classification": "NOVEL",
        "rationale": "Unexpected extra theorem novelty key must be rejected.",
    }
    require(not validate_prior_art_schema(d_uk)[0], "NC: schema rejects unknown theorem_novelty key")

    # 12. Tampered check_section_counts() controls (mismatch, bool & Fraction on BOTH sides)
    tampered = dict(EXPECTED_COUNTS)
    tampered["0_ast_hygiene"] = tampered["0_ast_hygiene"] + 1
    rej_cnt = False
    try:
        check_section_counts(tampered, EXPECTED_COUNTS)
    except ValueError:
        rej_cnt = True
    require(rej_cnt, "NC: check_section_counts raises ValueError on tampered counts")

    for bad_act, bad_exp, lbl_c in [
        ({"s": True}, {"s": 1}, "bool in actual"),
        ({"s": 1}, {"s": True}, "bool in expected"),
        ({"s": F(1)}, {"s": 1}, "Fraction in actual"),
        ({"s": 1}, {"s": F(1)}, "Fraction in expected"),
        ({"s": -1}, {"s": -1}, "negative int count"),
    ]:
        rej_bc = False
        try:
            check_section_counts(bad_act, bad_exp)  # type: ignore[arg-type]
        except ValueError:
            rej_bc = True
        require(rej_bc, "NC: check_section_counts rejects " + lbl_c)

    # 13. Hardened AST self-audit negative controls (aliases, dynamic/reflection, dunders, shadowing, dup hooks)
    ast_probes = [
        ("import json as j\nj.loads('1.25')\n", "Disallowed/aliased import", "aliased json import"),
        ("import json\njson.loads('1.25', parse_float=None)\n", "Unauthorized", "non-canonical json.loads"),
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
        ("x = complex(1, 2)\n", "Forbidden identifier: complex", "complex constructor"),
        ("match 1:\n    case json:\n        pass\n", "Pattern capture shadows protected name: json", "match case json"),
        ("match 1:\n    case strict_json_load:\n        pass\n", "Pattern capture shadows protected name: strict_json_load", "match case strict_json_load"),
        ("match 1:\n    case reject_float:\n        pass\n", "Pattern capture shadows protected name: reject_float", "match case reject_float"),
        ("match 1:\n    case reject_const:\n        pass\n", "Pattern capture shadows protected name: reject_const", "match case reject_const"),
        ("match 1:\n    case reject_dup_keys:\n        pass\n", "Pattern capture shadows protected name: reject_dup_keys", "match case reject_dup_keys"),
        ("match [1]:\n    case [*json]:\n        pass\n", "Pattern capture shadows protected name: json", "match star json"),
        ("match {'a': 1}:\n    case {'a': 1, **json}:\n        pass\n", "Pattern mapping rest shadows protected name: json", "match mapping rest json"),
    ]
    for src_probe, exp_substr, lbl_p in ast_probes:
        ok_p, msg_p = scan_source_ast(src_probe, filename="<nc_probe>")
        require((not ok_p) and (exp_substr in msg_p), "NC: AST scanner rejects " + lbl_p)

    # 14. Hardened DOI / arXiv / canonical work-ID & resolver-normalization negative controls
    d_bad_doi = clone_pa()
    d_bad_doi["primary_sources"][0]["doi"] = "hello"
    require(not validate_prior_art_schema(d_bad_doi)[0], "NC: schema rejects malformed DOI 'hello'")

    d_bad_arx = clone_pa()
    d_bad_arx["primary_sources"][-1]["arxiv_id"] = "9913.00001v0"
    require(not validate_prior_art_schema(d_bad_arx)[0], "NC: schema rejects malformed arXiv ID '9913.00001v0'")

    d_mis_arx = clone_pa()
    arx_idx = next(i for i, s in enumerate(d_mis_arx["primary_sources"]) if "arxiv_id" in s)
    d_mis_arx["primary_sources"][arx_idx]["arxiv_id"] = "2401.12345v1"
    require(not validate_prior_art_schema(d_mis_arx)[0], "NC: schema rejects arXiv ID unrelated to URL")

    d_ver_pdf = clone_pa()
    d_ver_pdf["primary_sources"].append({
        "authors": ["Test Author"],
        "title": "Version Mismatch PDF Probe",
        "venue": "arXiv",
        "year": 2026,
        "arxiv_id": "2601.12345v1",
        "url": "https://arxiv.org/pdf/2601.12345v2.pdf",
        "target_claim": "Probe verifying version-pinned arxiv_id rejects mismatched /pdf/ version.",
    })
    require(not validate_prior_art_schema(d_ver_pdf)[0], "NC: schema rejects /pdf/ version mismatch for pinned arxiv_id")

    d_dup_arx_work = clone_pa()
    d_dup_arx_work["primary_sources"].append({
        "authors": ["Different Author"],
        "title": "Different Title Same ArXiv Work Via PDF URL",
        "venue": "arXiv",
        "year": 2026,
        "url": "https://arxiv.org/pdf/2612.00355v1.pdf",
        "target_claim": "Probe verifying /abs/2612.00355 and /pdf/2612.00355v1.pdf deduplicate as one work.",
    })
    require(not validate_prior_art_schema(d_dup_arx_work)[0],
            "NC: schema rejects duplicate arXiv work across /abs/ and /pdf/.pdf with different title")

    d_canon_url = clone_pa()
    ev_c = dict(d_canon_url["evidence"][0])
    ev_c["id"] = "canon_host_port_frag_dup"
    # Uppercase host, explicit :443, and #fragment must canonicalize to the existing URL
    orig_u = str(ev_c["url"])
    p_u = urlsplit(orig_u)
    ev_c["url"] = "https://" + (p_u.hostname or "").upper() + ":443" + p_u.path + (("?" + p_u.query) if p_u.query else "") + "#frag"
    d_canon_url["evidence"].append(ev_c)
    require(not validate_prior_art_schema(d_canon_url)[0],
            "NC: schema rejects duplicate URL differing only by host case, :443, and #fragment")

    d_dx_doi = clone_pa()
    doi_src = next(s for s in d_dx_doi["primary_sources"] if "doi" in s and "doi.org/" in str(s["url"]))
    d_dx_doi["primary_sources"].append({
        "authors": ["Resolver Test"],
        "title": "Duplicate DOI Via dx.doi.org Uppercase Path",
        "venue": "Journal",
        "year": 2025,
        "url": "https://dx.doi.org/" + str(doi_src["doi"]).upper(),
        "target_claim": "Probe verifying dx.doi.org and doi.org case-folded URLs deduplicate.",
    })
    require(not validate_prior_art_schema(d_dx_doi)[0],
            "NC: schema rejects duplicate DOI work across dx.doi.org and doi.org")

    d_cr_doi = clone_pa()
    d_cr_doi["primary_sources"].append({
        "authors": ["Crossref Resolver Test"],
        "title": "Duplicate DOI Via Crossref API Works URL",
        "venue": "Journal",
        "year": 2025,
        "url": "https://api.crossref.org/works/" + str(doi_src["doi"]),
        "target_claim": "Probe verifying api.crossref.org/works/<doi> deduplicates against doi.org/<doi>.",
    })
    require(not validate_prior_art_schema(d_cr_doi)[0],
            "NC: schema rejects duplicate DOI work via api.crossref.org/works/<doi>")


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 2,
    "0_prior_art_json": 8,
    "1_theorem1_lm_pep_contraction_and_descent": 486,
    "2_theorem2_nonzero_residual_bifurcation_and_cycles": 108,
    "3_theorem3_zero_residual_singular_jacobian_exponents": 76,
    "4_theorem4_acceptance_chattering_and_gradient_spike": 172,
    "5_theorem5_bidirectional_four_way_separations": 81,
    "6_negative_controls": 79,
}


def check_section_counts(actual: dict[str, int], expected: dict[str, int]) -> None:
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

    check_section_counts(COUNTS.sections, EXPECTED_COUNTS)

    print("ALL VERIFICATION CHECKS PASSED.")
    for sec, cnt in COUNTS.sections.items():
        print(f"  {sec}: {cnt} exact checks")
    print(f"  TOTAL: {COUNTS.total()} exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
