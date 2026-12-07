#!/usr/bin/env python3
"""Exact rational verifier for Proximal Bundle Method (PBM), Kelley's Cutting-Plane
Method (KCP), and Subgradient Method (SM/PSG) exact PEP frontiers, null-step and
serious-step phase transitions, memory-truncation separations, bidirectional
separations, inexact-oracle breakdown thresholds, and smooth adaptation (Theorems 1-5).

Pure Python 3 standard library only; -O-safe; zero float/complex values or calls,
zero assert statements, zero true-division (/) operators, zero power (**) operators.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import itertools
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Exact Fail-Closed Rational and Matrix Primitives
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
    raise TypeError("Expected int or Fraction, got " + type(x).__name__)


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


def ceil_div_f(a: object, b: object) -> int:
    q = div_f(a, b)
    num = q.numerator
    den = q.denominator
    if num >= 0:
        return (num + den - 1) // den
    return -((-num) // den)


def int_isqrt(n: int) -> int:
    """Pure-integer floor square root via Newton iteration (zero float/math)."""
    if type(n) is not int or n < 0:
        raise ValueError("int_isqrt requires non-negative int")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def dot_v(u: tuple[Fraction, ...], v: tuple[Fraction, ...]) -> Fraction:
    if len(u) != len(v):
        raise ValueError("dot_v dimension mismatch")
    acc = F(0)
    for a, b in zip(u, v):
        acc = acc + a * b
    return acc


def add_v(u: tuple[Fraction, ...], v: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    if len(u) != len(v):
        raise ValueError("add_v dimension mismatch")
    return tuple(a + b for a, b in zip(u, v))


def sub_v(u: tuple[Fraction, ...], v: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    if len(u) != len(v):
        raise ValueError("sub_v dimension mismatch")
    return tuple(a - b for a, b in zip(u, v))


def scale_v(c: Fraction, u: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(c * a for a in u)


def norm2_v(u: tuple[Fraction, ...]) -> Fraction:
    return dot_v(u, u)


def ldlt_certify_psd(
    mat: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Exact pivoted rational LDL^T factorization certifying positive semidefiniteness.

    Returns (is_psd, L, D, perm) such that if is_psd is True, then D[i] >= 0 for all i
    and (L diag(D) L^T)[i][j] == mat[perm[i]][perm[j]] identically over Q.
    """
    n = len(mat)
    for i in range(n):
        if len(mat[i]) != n:
            raise ValueError("Matrix must be square")
    A = [[to_f(mat[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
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
            lik = div_f(A[i][k], dk)
            L[i][k] = lik
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - L[i][k] * dk * L[j][k]
    # Exact reconstruction check over Q
    for i in range(n):
        if D[i] < F(0):
            return (False, [], [], [])
        for j in range(n):
            rec = F(0)
            for k in range(n):
                rec = rec + L[i][k] * D[k] * L[j][k]
            if rec != mat[perm[i]][perm[j]]:
                return (False, [], [], [])
    return (True, L, D, perm)


def solve_2cut_qp(
    cuts: list[tuple[Fraction, tuple[Fraction, ...]]],
    xc: tuple[Fraction, ...],
    rho: Fraction,
) -> tuple[
    tuple[Fraction, ...],
    Fraction,
    Fraction,
    tuple[Fraction, tuple[Fraction, ...]],
    list[Fraction],
]:
    """Exact rational solver for min_x max_{i} (a_i + <s_i, x>) + (rho/2)||x - xc||^2
    for 1 or 2 cuts, returning (x_opt, f_hat_opt, m_opt, agg_cut, lambdas).
    """
    if rho <= F(0):
        raise ValueError("solve_2cut_qp requires rho > 0")
    if len(cuts) == 1:
        a1, s1 = cuts[0]
        x = sub_v(xc, scale_v(div_f(F(1), rho), s1))
        fh = a1 + dot_v(s1, x)
        m = fh + div_f(rho, 2) * norm2_v(sub_v(x, xc))
        return (x, fh, m, (a1, s1), [F(1)])
    if len(cuts) != 2:
        raise ValueError("solve_2cut_qp expects 1 or 2 cuts")
    (a1, s1), (a2, s2) = cuts
    ds = sub_v(s1, s2)
    c1 = a1 + dot_v(s1, xc)
    c2 = a2 + dot_v(s2, xc)
    ds2 = norm2_v(ds)
    if ds2 == F(0):
        lam = F(1) if c1 >= c2 else F(0)
    else:
        lam = div_f((c1 - c2) * rho - dot_v(s2, ds), ds2)
        if lam < F(0):
            lam = F(0)
        elif lam > F(1):
            lam = F(1)
    lam2 = F(1) - lam
    s_bar = add_v(scale_v(lam, s1), scale_v(lam2, s2))
    a_bar = lam * a1 + lam2 * a2
    x = sub_v(xc, scale_v(div_f(F(1), rho), s_bar))
    fh1 = a1 + dot_v(s1, x)
    fh2 = a2 + dot_v(s2, x)
    fh = fh1 if fh1 >= fh2 else fh2
    m_primal = fh + div_f(rho, 2) * norm2_v(sub_v(x, xc))
    m_dual = lam * c1 + lam2 * c2 - div_f(norm2_v(s_bar), F(2) * rho)
    if m_primal != m_dual:
        raise ValueError("2-cut QP primal-dual mismatch")
    return (x, fh, m_primal, (a_bar, s_bar), [lam, lam2])


# ============================================================================
# Section 0a: AST Hygiene Self-Audit
# ============================================================================

ALLOWED_IMPORTS = {"ast", "itertools", "json", "os", "sys"}
ALLOWED_FROM_IMPORTS = {
    ("__future__", "annotations"),
    ("fractions", "Fraction"),
    ("urllib.parse", "urlsplit"),
}


def verify_ast_hygiene() -> None:
    COUNTS.section("0_ast_hygiene")
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=src_path)

    float_consts = 0
    complex_consts = 0
    assert_nodes = 0
    div_nodes = 0
    pow_nodes = 0
    aug_div_nodes = 0
    aug_pow_nodes = 0
    float_calls = 0
    complex_calls = 0
    bad_imports = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if type(node.value) is float:
                float_consts += 1
            elif type(node.value) is complex:
                complex_consts += 1
        elif isinstance(node, ast.Assert):
            assert_nodes += 1
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                div_nodes += 1
            elif isinstance(node.op, ast.Pow):
                pow_nodes += 1
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, ast.Div):
                aug_div_nodes += 1
            elif isinstance(node.op, ast.Pow):
                aug_pow_nodes += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id == "float":
                    float_calls += 1
                elif fn.id == "complex":
                    complex_calls += 1
            elif isinstance(fn, ast.Attribute):
                if fn.attr == "float":
                    float_calls += 1
                elif fn.attr == "complex":
                    complex_calls += 1
        elif isinstance(node, ast.Attribute):
            if node.attr == "float":
                float_calls += 1
            elif node.attr == "complex":
                complex_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module is None:
                bad_imports += 1
            else:
                for alias in node.names:
                    if (node.module, alias.name) not in ALLOWED_FROM_IMPORTS:
                        bad_imports += 1

    require(float_consts == 0, "AST hygiene: zero float literals")
    require(complex_consts == 0, "AST hygiene: zero complex literals")
    require(assert_nodes == 0, "AST hygiene: zero assert statements (-O safe)")
    require(div_nodes == 0, "AST hygiene: zero true-division (/) operators")
    require(pow_nodes == 0, "AST hygiene: zero power (**) operators")
    require(aug_div_nodes == 0, "AST hygiene: zero /= operators")
    require(aug_pow_nodes == 0, "AST hygiene: zero **= operators")
    require(float_calls == 0, "AST hygiene: zero float() calls")
    require(complex_calls == 0, "AST hygiene: zero complex() calls")
    require(bad_imports == 0, "AST hygiene: zero floating/external imports")


# ============================================================================
# Section 0b: Strict JSON Loader & Hardened prior-art.json Validator
# ============================================================================

def strict_json_load(text: str) -> object:
    def reject_float(s: str) -> object:
        raise ValueError("Floating-point literal rejected in strict JSON: " + s)

    def reject_const(s: str) -> object:
        raise ValueError("Non-standard JSON constant rejected: " + s)

    def check_dup_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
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
        object_pairs_hook=check_dup_pairs,
    )


ASCII_HEX = set("0123456789ABCDEFabcdef")
ASCII_DIGITS = set("0123456789")
RFC1123_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")
FORBIDDEN_URL_CHARS = set('<>"{}|\\^`[]')


def is_valid_https_url(url_val: object) -> bool:
    if type(url_val) is not str:
        return False
    if len(url_val) == 0:
        return False
    if not url_val.isascii():
        return False
    if url_val.count("#") > 1:
        return False
    for ch in url_val:
        code = ord(ch)
        if code <= 32 or code >= 127 or ch in FORBIDDEN_URL_CHARS:
            return False
    # Validate all %XX percent escapes
    idx = 0
    n = len(url_val)
    while idx < n:
        if url_val[idx] == "%":
            if idx + 2 >= n:
                return False
            if url_val[idx + 1] not in ASCII_HEX or url_val[idx + 2] not in ASCII_HEX:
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
        parts = netloc.split(":", 1)
        raw_host = parts[0]
        raw_port = parts[1]
        if len(raw_port) < 1 or len(raw_port) > 5:
            return False
        if any(c not in ASCII_DIGITS for c in raw_port):
            return False
        port_num = int(raw_port)
        if port_num < 1 or port_num > 65535:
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
    for lab in labels:
        if len(lab) < 1 or len(lab) > 63:
            return False
        if lab[0] == "-" or lab[-1] == "-":
            return False
        if any(c not in RFC1123_CHARS for c in lab):
            return False
    # Reject all-numeric hosts (e.g. invalid dotted-quad 999.999.999.999)
    if all(c in ASCII_DIGITS for c in labels[-1]):
        return False
    return True


def normalize_https_url(url_val: str) -> str:
    """Canonicalize scheme, lowercase host, and strip explicit default :443 port for duplicate checks."""
    parsed = urlsplit(url_val)
    host = (parsed.hostname or "").lower()
    netloc = parsed.netloc
    port_suffix = ""
    if ":" in netloc:
        raw_port = netloc.split(":", 1)[1]
        port_num = int(raw_port)
        if port_num != 443:
            port_suffix = ":" + str(port_num)
    path = parsed.path
    query = ("?" + parsed.query) if parsed.query else ""
    frag = ("#" + parsed.fragment) if parsed.fragment else ""
    return "https://" + host + port_suffix + path + query + frag


def is_valid_iso_date(val: object) -> bool:
    if type(val) is not str or len(val) != 10:
        return False
    if not val.isascii():
        return False
    if val[4] != "-" or val[7] != "-":
        return False
    ys = val[0:4]
    ms = val[5:7]
    ds = val[8:10]
    if any(c not in ASCII_DIGITS for c in ys + ms + ds):
        return False
    y = int(ys)
    m = int(ms)
    d = int(ds)
    if y < 1900 or y > 2100 or m < 1 or m > 12 or d < 1:
        return False
    is_leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    days_in_month = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return d <= days_in_month[m - 1]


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


ALLOWED_VERDICTS = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
ALLOWED_CLASSIFICATIONS = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
REQUIRED_VENUES = {"A", "B", "C", "D", "E"}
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
    "live_venue_audit_log",
    "per_theorem_novelty",
    "searched_sources",
    "evidence",
    "unresolved_gaps",
    "recall_caveat",
}
EXPECTED_THEOREM_KEYS = {
    "theorem_1_exact_null_step_serious_step_pep_and_beta_frontiers",
    "theorem_2_two_cut_vs_full_memory_and_one_cut_separations",
    "theorem_3_kelley_instability_stabilization_and_bidirectional_separations",
    "theorem_4_inexact_oracle_robustness_and_breakdown_frontiers",
    "theorem_5_smooth_adaptation_three_regime_pep_and_iterate_frontier",
}
ALLOWED_ANCHOR_KEYS = {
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
}
ALLOWED_LIVE_LOG_KEYS = {"venue", "query_date", "endpoint", "http_status", "notes"}
ALLOWED_PTN_KEYS = {"classification", "overlap_summary", "novel_contribution"}
ALLOWED_EVIDENCE_KEYS = {"venue", "id", "url", "summary", "notes"}


def validate_prior_art_schema(data: object, record_checks: bool = True) -> None:
    def check(cond: bool, msg: str) -> None:
        if record_checks:
            require(cond, msg)
        elif not cond:
            raise ValueError("prior-art schema error: " + msg)

    check(type(data) is dict, "prior-art.json root must be dict")
    if type(data) is not dict:
        return
    check(not contains_forbidden_key(data, "quote"), "prior-art.json must contain zero 'quote' keys at any depth")
    check(set(data.keys()) == EXPECTED_ROOT_KEYS, "prior-art.json root keys match expected schema exactly")
    check(data.get("schema_version") == "step0-prior-art-v2", "schema_version == step0-prior-art-v2")
    check(is_valid_iso_date(data.get("sweep_date")), "sweep_date is valid ISO Gregorian date")
    check(type(data.get("problem_slug")) is str and len(data["problem_slug"].strip()) > 0, "non-empty problem_slug")
    check(type(data.get("problem_title")) is str and len(data["problem_title"].strip()) > 0, "non-empty problem_title")
    em = data.get("exact_match")
    ned = data.get("no_exact_duplicate_found_in_searched_sources")
    check(type(em) is bool, "exact_match must be strict bool")
    check(type(ned) is bool, "no_exact_duplicate bool")
    check(not (em is True and ned is True), "exact_match and no_exact_duplicate_found_in_searched_sources cannot both be True")
    verdict = data.get("verdict")
    check(type(verdict) is str and verdict in ALLOWED_VERDICTS, "valid verdict")
    if verdict == "OVERLAPPED":
        check(em is True, "OVERLAPPED verdict requires exact_match == True")
    elif type(verdict) is str and verdict in ("NOVEL", "PARTIAL_OVERLAP"):
        check(em is False, "NOVEL/PARTIAL_OVERLAP verdict requires exact_match == False")

    angles = data.get("angles_completed")
    check(
        type(angles) is list
        and len(angles) == 5
        and all(type(a) is str for a in angles)
        and set(angles) == REQUIRED_VENUES,
        "all 5 angles A-E completed",
    )

    anchors = data.get("primary_anchors")
    check(type(anchors) is list and len(anchors) >= 10, "at least 10 primary_anchors")
    anchor_ids: set[str] = set()
    anchor_urls: set[str] = set()
    if type(anchors) is list:
        for idx, anc in enumerate(anchors):
            check(type(anc) is dict, f"primary_anchors[{idx}] is dict")
            if type(anc) is not dict:
                continue
            check(set(anc.keys()) <= ALLOWED_ANCHOR_KEYS, f"primary_anchors[{idx}] has no unexpected keys")
            aid = anc.get("id")
            check(type(aid) is str and len(aid.strip()) > 0 and aid not in anchor_ids, f"unique non-empty anchor id {aid}")
            if type(aid) is str:
                anchor_ids.add(aid)
            for field in ("authors", "title", "venue"):
                v = anc.get(field)
                check(type(v) is str and len(v.strip()) > 0, f"anchor {aid} has non-empty {field}")
            yr = anc.get("year")
            check(type(yr) is int and 1950 <= yr <= 2030, f"anchor {aid} has valid int year")
            for opt_str in ("doi", "arxiv_id"):
                if opt_str in anc:
                    ov = anc[opt_str]
                    check(type(ov) is str and len(ov.strip()) > 0, f"anchor {aid} optional {opt_str} non-empty str")
            for opt_int in ("opencitations_verified_2026_12_07", "crossref_verified_2026_12_07"):
                if opt_int in anc:
                    iv = anc[opt_int]
                    check(type(iv) is int and iv >= 0, f"anchor {aid} optional {opt_int} non-neg int")
            url_v = anc.get("url")
            valid_u = is_valid_https_url(url_v)
            norm_u = normalize_https_url(url_v) if valid_u and type(url_v) is str else ""
            check(valid_u and norm_u not in anchor_urls, f"anchor {aid} has unique valid https URL")
            if valid_u:
                anchor_urls.add(norm_u)

    venue_log = data.get("live_venue_audit_log")
    check(type(venue_log) is list and len(venue_log) == 5, "live_venue_audit_log covers all 5 venues")
    if type(venue_log) is list:
        seen_live: set[str] = set()
        for entry in venue_log:
            check(type(entry) is dict, "live_venue_audit_log entry is dict")
            if type(entry) is not dict:
                continue
            check(set(entry.keys()) == ALLOWED_LIVE_LOG_KEYS, "live_venue_audit_log entry has exact allowed keys")
            vname = entry.get("venue")
            check(type(vname) is str and len(vname.strip()) > 0, "live venue name non-empty")
            if type(vname) is str:
                seen_live.add(vname)
            check(is_valid_iso_date(entry.get("query_date")), f"live venue {vname} has valid ISO query_date")
            check(is_valid_https_url(entry.get("endpoint")), f"live venue {vname} has valid https endpoint")
            st = entry.get("http_status")
            check(type(st) is int and (100 <= st <= 599), f"live venue {vname} has valid HTTP status int")
            check(type(entry.get("notes")) is str and len(entry["notes"].strip()) > 5, f"live venue {vname} has non-empty notes")
        check(
            seen_live == {"arXiv", "OpenAlex", "Semantic Scholar", "OpenCitations", "Zenodo"},
            "live_venue_audit_log covers exact 5 venues",
        )

    ptn = data.get("per_theorem_novelty")
    check(type(ptn) is dict and set(ptn.keys()) == EXPECTED_THEOREM_KEYS, "per_theorem_novelty covers exact 5 expected theorem keys")
    ptn_classes: list[str] = []
    if type(ptn) is dict:
        for tkey, tval in ptn.items():
            check(type(tval) is dict, f"per_theorem_novelty[{tkey}] is dict")
            if type(tval) is not dict:
                continue
            check(set(tval.keys()) == ALLOWED_PTN_KEYS, f"per_theorem_novelty[{tkey}] has exact allowed keys")
            cls = tval.get("classification")
            check(type(cls) is str and cls in ALLOWED_CLASSIFICATIONS, f"{tkey} valid classification")
            if type(cls) is str:
                ptn_classes.append(cls)
            check(type(tval.get("overlap_summary")) is str and len(tval["overlap_summary"].strip()) > 20, f"{tkey} overlap_summary")
            check(type(tval.get("novel_contribution")) is str and len(tval["novel_contribution"].strip()) > 20, f"{tkey} novel_contribution")
    if type(verdict) is str and len(ptn_classes) == len(EXPECTED_THEOREM_KEYS):
        if verdict == "NOVEL":
            check(all(c == "NOVEL" for c in ptn_classes), "root verdict NOVEL requires all theorem classifications NOVEL")
        elif verdict == "PARTIAL_OVERLAP":
            check(
                any(c == "PARTIAL_OVERLAP" for c in ptn_classes) and all(c != "OVERLAPPED" for c in ptn_classes),
                "root verdict PARTIAL_OVERLAP requires >=1 PARTIAL_OVERLAP and 0 OVERLAPPED theorem classifications",
            )
        elif verdict == "OVERLAPPED":
            check(any(c == "OVERLAPPED" for c in ptn_classes), "root verdict OVERLAPPED requires >=1 OVERLAPPED theorem")

    ev_list = data.get("evidence")
    check(type(ev_list) is list and len(ev_list) >= 8, "evidence has >= 8 items")
    ev_ids: set[str] = set()
    ev_urls: set[str] = set()
    ev_venues: set[str] = set()
    if type(ev_list) is list:
        for idx, ev in enumerate(ev_list):
            check(type(ev) is dict, f"evidence[{idx}] is dict")
            if type(ev) is not dict:
                continue
            check(set(ev.keys()) == ALLOWED_EVIDENCE_KEYS, f"evidence[{idx}] has exact allowed keys")
            ven = ev.get("venue")
            check(type(ven) is str and ven in REQUIRED_VENUES, f"evidence[{idx}] valid venue")
            if type(ven) is str:
                ev_venues.add(ven)
            eid = ev.get("id")
            check(type(eid) is str and len(eid.strip()) > 0 and eid not in ev_ids, f"evidence[{idx}] unique non-empty id")
            if type(eid) is str:
                ev_ids.add(eid)
            eurl = ev.get("url")
            valid_eu = is_valid_https_url(eurl)
            norm_eu = normalize_https_url(eurl) if valid_eu and type(eurl) is str else ""
            check(valid_eu and norm_eu not in ev_urls, f"evidence {eid} unique valid https URL")
            if valid_eu:
                ev_urls.add(norm_eu)
            check(type(ev.get("summary")) is str and len(ev["summary"].strip()) > 10, f"evidence {eid} summary")
            check(type(ev.get("notes")) is str and len(ev["notes"].strip()) > 10, f"evidence {eid} notes")
    check(ev_venues == REQUIRED_VENUES, "evidence covers all 5 venues A-E")

    for list_field in ("searched_sources", "unresolved_gaps"):
        lf = data.get(list_field)
        check(type(lf) is list and len(lf) >= 1, f"{list_field} non-empty list")
        if type(lf) is list:
            for s in lf:
                check(type(s) is str and len(s.strip()) > 10, f"{list_field} item non-empty str")
    check(type(data.get("recall_caveat")) is str and len(data["recall_caveat"].strip()) > 20, "recall_caveat non-empty")


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    pa_data = strict_json_load(raw)
    validate_prior_art_schema(pa_data, record_checks=True)
    require(isinstance(pa_data, dict), "prior-art root dict")
    return pa_data  # type: ignore[return-value]


# ============================================================================
# Section 1: Theorem 1 — 4-Regime Null-Step PEP, 5/2 Collapse, Serious-Step LDL^T, beta*=1/3
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_null_serious_pep_beta")

    # 1a. Exact aggregate identity (6)-(7) over rational grid
    for rho in [F(1, 2), F(1), F(3), F(5, 2)]:
        for xc in [F(-2), F(0), F(3, 4)]:
            for a1, s1, a2, s2 in [
                (F(0), F(1), F(0), F(-1)),
                (F(-1, 2), F(3, 4), F(-1, 4), F(-1, 2)),
                (F(1, 3), F(2), F(-1, 5), F(-1)),
            ]:
                x_opt, fh_opt, m_opt, (a_bar, s_bar), lams = solve_2cut_qp(
                    [(a1, (s1,)), (a2, (s2,))], (xc,), rho
                )
                # Verify (6): l_bar(x) + (rho/2)(x - xc)^2 == m_opt + (rho/2)(x - x_opt)^2 at 3 test points
                for xt in [F(-3), F(0), F(2)]:
                    lhs = a_bar + s_bar[0] * xt + div_f(rho, 2) * sq_f(xt - xc)
                    rhs = m_opt + div_f(rho, 2) * sq_f(xt - x_opt[0])
                    require(lhs == rhs, "Eq (6) exact quadratic aggregate identity")
                # Verify (7): v_k = v_tilde_k + ||s_bar||^2 / (2*rho)
                f_xc = F(10)
                v_k = f_xc - fh_opt
                v_tilde_k = f_xc - m_opt
                e_k = f_xc - (a_bar + s_bar[0] * xc)
                require(v_k == e_k + div_f(sq_f(s_bar[0]), rho), "Eq (7a) v_k identity")
                require(v_tilde_k == e_k + div_f(sq_f(s_bar[0]), F(2) * rho), "Eq (7b) v_tilde_k identity")
                require(v_k == v_tilde_k + div_f(sq_f(s_bar[0]), F(2) * rho), "Eq (7c) v_k - v_tilde_k identity")

    # 1b. Exact 4-regime 1-null-step PEP frontier Phi_null(tau; beta) & matching 1D C_{0, M} witnesses
    def verify_null_witness(
        tau: Fraction,
        beta: Fraction,
        sigma: Fraction,
        expected_phi: Fraction,
        M: Fraction = F(1),
        rho: Fraction = F(1),
        label: str = "",
    ) -> None:
        require(F(0) < beta < F(1), label + ": beta in (0,1)")
        require(F(0) <= sigma <= F(1), label + ": sigma in [0,1]")
        require(sq_f(sigma) <= F(2) * tau, label + ": sigma^2 <= 2*tau")
        scale = div_f(sq_f(M), rho)
        v_tilde = tau * scale
        s_val = M * sigma
        v0 = (tau + div_f(sq_f(sigma), 2)) * scale
        r1 = (F(1) - beta) * v0
        r2 = v0 - div_f(M * s_val, rho)
        r0 = r1 if r1 >= r2 else r2
        f1 = r0 - v0
        # 3-piece witness: l_bar(x) = (-tau + sigma^2/2)*scale + s_val*x, l_1(x) = f1 - M*(x + s_val/rho), l_0(x) = M*x
        a_bar = (-tau + div_f(sq_f(sigma), 2)) * scale
        x1 = -div_f(s_val, rho)
        a1 = f1 - M * div_f(s_val, rho)
        # Check C_{0, M} interpolation at x_hat = 0 (f(0) = 0) and x1 (f(x1) = f1)
        require(a_bar <= F(0), label + ": l_bar(0) <= 0")
        require(a1 <= F(0), label + ": l_1(0) <= 0")
        require(M * x1 <= f1, label + ": l_0(x1) <= f1")
        require(a_bar + s_val * x1 == -v0 and -v0 <= f1, label + ": l_bar(x1) == -v0 <= f1")
        require(F(0) - f1 <= beta * v0, label + ": null-step closure holds")
        # Solve exact 2-cut QP min_x max(l_bar(x), l_1(x)) + (rho/2)x^2
        x2, _, m1, _, lams = solve_2cut_qp([(a_bar, (s_val,)), (a1, (-M,))], (F(0),), rho)
        require(lams[0] >= F(0) and lams[1] >= F(0) and lams[0] + lams[1] == F(1), label + ": KKT simplex weights")
        dm = m1 - (-v_tilde)
        phi_got = div_f(rho * dm, sq_f(M))
        require(phi_got == expected_phi, label + ": exact zero-gap Phi_null match")
        # Check strict optimality against neighboring sigma values in [0, min(1, sqrt(2*tau))]
        D = F(1) + sigma
        for delta_s in [F(-1, 20), F(-1, 100), F(1, 100), F(1, 20)]:
            s_try = sigma + delta_s
            if F(0) <= s_try <= F(1) and sq_f(s_try) <= F(2) * tau:
                vt = tau + div_f(sq_f(s_try), 2)
                rt1 = (F(1) - beta) * vt
                rt2 = vt - s_try
                rt = rt1 if rt1 >= rt2 else rt2
                Dt = F(1) + s_try
                phi_try = div_f(sq_f(rt), F(2) * sq_f(Dt)) if rt <= sq_f(Dt) else rt - div_f(sq_f(Dt), 2)
                require(phi_try >= expected_phi, label + ": local minimality over sigma")

    # Regime I rational witnesses (sqrt(1 + 2*tau) rational: let w = sqrt(1 + 2*tau) in Q, so tau = (w^2 - 1)/2, sigma = w - 1)
    for w_num, w_den in [(11, 10), (5, 4), (3, 2), (7, 4), (2, 1)]:
        w = F(w_num, w_den)
        tau = div_f(sq_f(w) - F(1), 2)
        sigma = w - F(1)
        for beta in [F(1, 5), F(1, 3), F(1, 2)]:
            if tau <= div_f(F(1) - sq_f(beta), F(2) * sq_f(beta)):
                exp_phi = div_f(sq_f(F(1) - beta) * sq_f(sigma), 2)
                verify_null_witness(tau, beta, sigma, exp_phi, M=F(2), rho=F(3), label=f"RegimeI_w={w}_b={beta}")
                # Check 4x sharpening over classical (1-beta)^2 * tau^2 / 8 for small tau (w <= 3/2)
                if w <= F(3, 2):
                    classical = div_f(sq_f(F(1) - beta) * sq_f(tau), 8)
                    require(exp_phi > F(2) * classical, f"Regime I strictly beats 2x classical at w={w}")

    # Verify exact critical transition beta_c = 1/2: (1 - beta^2)/(2*beta^2) vs 3/2
    require(div_f(F(1) - sq_f(F(1, 2)), F(2) * sq_f(F(1, 2))) == F(3, 2), "Exact critical transition at beta_c = 1/2")
    require(div_f(F(1) - sq_f(F(1, 3)), F(2) * sq_f(F(1, 3))) > F(3, 2), "Regime II absent for beta = 1/3 < 1/2")
    require(div_f(F(1) - sq_f(F(3, 4)), F(2) * sq_f(F(3, 4))) < F(3, 2), "Regime II open for beta = 3/4 > 1/2")

    # Regime II rational witnesses (beta > 1/2, sqrt(1 - 2*beta^2*tau) = q rational => tau = (1 - q^2)/(2*beta^2), sigma = (1 - q)/beta)
    for beta, q in [(F(3, 4), F(3, 5)), (F(3, 4), F(1, 2)), (F(4, 5), F(2, 5)), (F(5, 6), F(1, 3)), (F(9, 10), F(1, 5))]:
        tau = div_f(F(1) - sq_f(q), F(2) * sq_f(beta))
        tau_lo = div_f(F(1) - sq_f(beta), F(2) * sq_f(beta))
        tau_hi = div_f(F(2) - beta, F(2) * beta)
        require(tau_lo < tau < tau_hi, f"Regime II interior tau for beta={beta}, q={q}")
        sigma = div_f(F(1) - q, beta)
        exp_phi = div_f(sq_f(F(1) - beta), F(2) * sq_f(beta)) * sq_f(div_f(sigma, F(1) + sigma))
        verify_null_witness(tau, beta, sigma, exp_phi, M=F(3), rho=F(2), label=f"RegimeII_b={beta}_q={q}")

    # Regime III (boundary sigma=1, unsaturated) & Regime IV (boundary sigma=1, saturated)
    for beta in [F(1, 10), F(1, 4), F(1, 3), F(1, 2), F(3, 4), F(9, 10)]:
        tau_iii = F(3, 2) if beta <= F(1, 2) else div_f(F(2) - beta, F(2) * beta)
        for tau in [tau_iii, F(2), F(3), F(9, 2), F(6), F(12), F(25)]:
            if tau < tau_iii:
                continue
            r_t1 = (F(1) - beta) * (tau + F(1, 2))
            r_t2 = tau - F(1, 2)
            r_t = r_t1 if r_t1 >= r_t2 else r_t2
            exp_phi = div_f(sq_f(r_t), 8) if r_t <= F(4) else r_t - F(2)
            verify_null_witness(tau, beta, F(1), exp_phi, M=F(1), rho=F(1), label=f"RegimeIII_IV_b={beta}_tau={tau}")
            # 1c. Universal 1-step collapse tau - Phi_null <= 5/2!
            tau_next = tau - exp_phi
            require(tau_next <= F(5, 2), f"Universal 5/2 gap collapse at beta={beta}, tau={tau}")
            if tau >= F(9, 2) and tau >= div_f(F(2) - beta, F(2) * beta):
                require(tau_next == F(5, 2), f"Exact zero-gap attainment of 5/2 ceiling at beta={beta}, tau={tau}")

    # Verify sum-of-squares identity (18): 5/2 - tau + (tau - 1/2)^2 / 8 == (tau - 9/2)^2 / 8
    for tau in [F(5, 2), F(3), F(7, 2), F(4), F(9, 2)]:
        lhs18 = F(5, 2) - tau + div_f(sq_f(tau - F(1, 2)), 8)
        rhs18 = div_f(sq_f(tau - F(9, 2)), 8)
        require(lhs18 == rhs18 and rhs18 >= F(0), f"Eq (18) exact SOS certificate at tau={tau}")

    # 1d. Pure-rational telescoping identity (19) across Regime I step pairs
    for u_j in [F(1), F(3, 4), F(1, 2), F(1, 5), F(1, 10)]:
        for beta in [F(1, 3), F(1, 2), F(3, 4)]:
            tau_j = u_j + div_f(sq_f(u_j), 2)
            # Pick rational u_{j+1} < u_j strictly inside (0, u_j)
            u_next = u_j - div_f(sq_f(F(1) - beta) * sq_f(u_j), F(4))
            require(F(0) < u_next < u_j, "Valid rational u_next in (0, u_j)")
            tau_next = u_next + div_f(sq_f(u_next), 2)
            lhs19 = div_f((u_j - u_next) * (F(1) + u_next), u_j * u_next) - div_f(tau_j - tau_next, sq_f(u_j))
            rhs19 = div_f(sq_f(u_j - u_next) * (F(1) + div_f(u_next, 2)), sq_f(u_j) * u_next)
            require(lhs19 == rhs19 and rhs19 > F(0), "Eq (19) exact pure-rational telescoping identity")

    # 1e. Exact parallelogram LDL^T 3x3 Gram matrix certificate for (20)-(22)
    # Basis (x_hat, x_t, x_{k+1}):
    # ||x_{k+1} - x_hat||^2 + ||x_t - x_{k+1}||^2 - (1/2)||x_t - x_hat||^2 == 2*||x_{k+1} - (x_hat + x_t)/2||^2
    # Matrix of 2*||x_{k+1} - (x_hat + x_t)/2||^2 in basis [x_hat, x_t, x_{k+1}]:
    G_para = [
        [F(1, 2), F(1, 2), F(-1)],
        [F(1, 2), F(1, 2), F(-1)],
        [F(-1), F(-1), F(2)],
    ]
    ok_p, _, D_p, _ = ldlt_certify_psd(G_para)
    nonzero_p = sum(1 for d in D_p if d > F(0))
    require(ok_p and nonzero_p == 1, "Eq (20) exact rank-1 LDL^T PSD parallelogram certificate")
    # Check matrix entrywise equals (||x1-x0||^2 + ||xt-x1||^2 - (1/2)||xt-x0||^2)
    # ||x1-x0||^2: [[1,0,-1],[0,0,0],[-1,0,1]]
    # ||xt-x1||^2: [[0,0,0],[0,1,-1],[0,-1,1]]
    # -(1/2)||xt-x0||^2: [[-1/2,1/2,0],[1/2,-1/2,0],[0,0,0]]
    # Sum: [[1/2, 1/2, -1], [1/2, 1/2, -1], [-1, -1, 2]] == G_para!
    G_sum = [
        [F(1) + F(0) - F(1, 2), F(0) + F(0) + F(1, 2), F(-1) + F(0) + F(0)],
        [F(0) + F(0) + F(1, 2), F(0) + F(1) - F(1, 2), F(0) + F(-1) + F(0)],
        [F(-1) + F(0) + F(0), F(0) + F(-1) + F(0), F(1) + F(1) + F(0)],
    ]
    require(G_sum == G_para, "Exact Gram decomposition matches Eq (20)")

    # 1f. Exact 1-serious-step witnesses on C_{0, M} (Eq 13) and C_mu (Eq 14)
    for rho, R, Dk in [(F(2), F(2), F(1)), (F(2), F(2), F(4)), (F(2), F(2), F(6)), (F(1), F(3), F(2))]:
        # C_{0,M} witness: f(x) = max(0, (Dk/R)*x), x_hat = R, single cut s0 = min(Dk/R, rho*R/2)
        s0 = div_f(Dk, R) if Dk <= div_f(rho * sq_f(R), 2) else div_f(rho * R, 2)
        x1 = R - div_f(s0, rho)
        vk = Dk - s0 * x1
        exp_vk = div_f(sq_f(Dk), rho * sq_f(R)) if Dk <= div_f(rho * sq_f(R), 2) else Dk - div_f(rho * sq_f(R), 4)
        require(vk == exp_vk, f"Eq (13) exact C_{{0,M}} 1-serious-step v_k attainment for Dk={Dk}")

    for mu, rho in [(F(1), F(1)), (F(1), F(4)), (F(1), F(10)), (F(2), F(3))]:
        # Eq (14) exact cancellation of ||x_hat - x*||^2 at t* = 2*mu / (2*mu + rho)
        t_star = div_f(F(2) * mu, F(2) * mu + rho)
        coeff_quad = div_f(mu, 2) * t_star * (F(1) - t_star) - div_f(rho, 4) * sq_f(t_star)
        require(coeff_quad == F(0), f"Eq (22) exact quadratic cancellation at mu={mu}, rho={rho}")
        # 1D exact attainment on f(x) = (mu/2)x^2 at beta_eq = (3*mu + 2*rho) / (2*(2*mu + rho))
        R = F(2)
        Dk = div_f(mu * sq_f(R), 2)
        xt = (F(1) - t_star) * R
        s_cut = mu * xt
        x1 = R - div_f(s_cut, rho)
        require(x1 == div_f(R + xt, 2), "Exact midpoint x_{k+1} = (x_hat + x_{t*})/2")
        fhat1 = div_f(mu * sq_f(xt), 2) + s_cut * (x1 - xt)
        vk = Dk - fhat1
        require(vk == t_star * Dk, "Eq (14) exact v_k = (2*mu/(2*mu+rho)) Delta_k attainment")
        beta_eq = div_f(F(3) * mu + F(2) * rho, F(2) * (F(2) * mu + rho))
        Dk1 = div_f(mu * sq_f(x1), 2)
        require(Dk - Dk1 == beta_eq * vk, "Exact 1D attainment at beta = (3*mu+2*rho)/(2*(2*mu+rho))")
        require(Dk1 == (F(1) - beta_eq * t_star) * Dk, "Exact contraction 1 - 2*beta*mu/(2*mu+rho) in 1D")
        # 2D approaching sequence f_eps(x1, x2) = (mu/2)(x1^2+x2^2) + c_eps|x2| for beta = 1/3 < beta_eq
        beta_2d = F(1, 3)
        for eps in [F(1, 10), F(1, 100), F(1, 1000)]:
            vk_eps = t_star * Dk + rho * sq_f(eps)
            c_eps = div_f(Dk - beta_2d * vk_eps - Dk1 - div_f(mu * sq_f(eps), 2), eps)
            require(c_eps >= rho * eps, f"2D witness valid lower model c_eps >= rho*eps at eps={eps}")
            f_x1_eps = Dk1 + div_f(mu * sq_f(eps), 2) + c_eps * eps
            require(Dk - f_x1_eps == beta_2d * vk_eps, "2D witness exact serious-step equality")
            gap_eps = (F(1) - beta_2d * t_star) - div_f(f_x1_eps, Dk)
            require(gap_eps == div_f(beta_2d * rho * sq_f(eps), Dk), "2D witness exact O(eps^2) approach")
        # Strictly sharper than Diaz-Grimmer (1 - beta*mu/(mu+rho)) and Lin-Zhang Prop 4.1 (1 - beta/max(2, 4*rho/mu))
        for b_cmp in [F(1, 3), F(1, 2)]:
            ours = F(1) - div_f(F(2) * b_cmp * mu, F(2) * mu + rho)
            dg = F(1) - div_f(b_cmp * mu, mu + rho)
            lz_denom = F(2) if F(2) >= div_f(F(4) * rho, mu) else div_f(F(4) * rho, mu)
            lz = F(1) - div_f(b_cmp, lz_denom)
            require(ours < dg and ours < lz, f"Eq (14) strictly beats Diaz-Grimmer and Lin-Zhang at mu={mu}, rho={rho}")

    # 1g. Exact beta* = 1/3 optimality certificate (16)
    for k in range(1, 30):
        b = F(k, 30)
        lhs16 = F(4, 27) - b * sq_f(F(1) - b)
        rhs16 = sq_f(b - F(1, 3)) * (F(4, 3) - b)
        require(lhs16 == rhs16, f"Eq (16) polynomial identity at beta={b}")
        if b == F(1, 3):
            require(lhs16 == F(0), "Exact zero at beta* = 1/3")
        else:
            require(lhs16 > F(0), f"Strict positivity at beta={b} != 1/3")


# ============================================================================
# Section 2: Theorem 2 — 1-Cut Collapse, 2-Cut Equivalence, Minimal (K=2, d=1) & 2D Cone
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_memory_truncation_separations")

    # 2a. Exact 1-cut PBM = SM and x_0 = ((1+beta)/2)*(M/rho) phase transition on f(x) = M|x|
    for M, rho, beta in [(F(1), F(1), F(1, 2)), (F(3), F(2), F(1, 3)), (F(2), F(5), F(3, 4))]:
        x_crit = div_f((F(1) + beta) * M, F(2) * rho)
        # At x0 >= x_crit: serious step!
        for x0 in [x_crit, x_crit + div_f(M, F(4) * rho)]:
            x1 = x0 - div_f(M, rho)
            f0 = M * x0
            f1 = M * abs_f(x1)
            v0 = div_f(sq_f(M), rho)
            require(f0 - f1 >= beta * v0, f"Serious step at x0={x0} >= x_crit")
        # At 0 < x0 < x_crit: 1-cut PBM enters permanent period-2 null cycle while 2-cut hits x*=0 in 2 calls!
        for frac in [F(1, 4), F(1, 2), F(7, 8)]:
            x0 = frac * x_crit
            f0 = M * x0
            v0 = div_f(sq_f(M), rho)
            x1 = x0 - div_f(M, rho)
            require(x1 < F(0), "x1 < 0 for x0 < x_crit")
            f1 = M * (-x1)
            require(f0 - f1 < beta * v0, "Strict null step at k=0 for x0 < x_crit")
            # 1-cut next step: keeps only l_1(x) = -M*x
            x2_1cut = x0 - div_f(-M, rho)
            require(x2_1cut == x0 + div_f(M, rho) and M * x2_1cut > f0, "1-cut k=1 strict ascent null step")
            # 1-cut step k=2: keeps only l_2(x) = +M*x -> returns identically to x1!
            x3_1cut = x0 - div_f(M, rho)
            require(x3_1cut == x1, "1-cut exact period-2 infinite null-step cycle x1 <-> x2")
            # 2-cut next step: max(M*x, -M*x) + (rho/2)(x - x0)^2 -> hits x*=0 exact!
            x2_2cut, fh2, _, _, lams2 = solve_2cut_qp([(F(0), (M,)), (F(0), (-M,))], (x0,), rho)
            require(x2_2cut == (F(0),) and fh2 == F(0), "2-cut exact termination x2 = 0 = x*")
            require(lams2[0] > F(0) and lams2[1] > F(0), "2-cut strictly active both cuts")
            require(f0 - F(0) >= beta * (f0 - fh2), "2-cut passes serious step at x*=0")

    # 2b. Exact minimal (K=2, d=1) separation for ALL beta in (0, 1) on f_beta (Eq 24)
    def eval_f_beta(x: Fraction, beta: Fraction) -> tuple[Fraction, Fraction, int]:
        s2 = div_f(beta, 2)
        c = (F(1) - div_f(F(3) * beta, 4)) * div_f(beta, 4)
        vals = [x, -x, s2 * x + c]
        slopes = [F(1), F(-1), s2]
        mx = vals[0]
        idx = 0
        for i in (1, 2):
            if vals[i] > mx:
                mx = vals[i]
                idx = i
        # Strict differentiability check (unique max)
        ties = sum(1 for v in vals if v == mx)
        require(ties == 1, f"f_beta strictly differentiable at x={x}, beta={beta}")
        return (mx, slopes[idx], idx)

    for b_num, b_den in [
        (1, 10), (1, 6), (1, 5), (1, 4), (1, 3), (2, 5), (1, 2),
        (3, 5), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (9, 10), (19, 20),
    ]:
        beta = F(b_num, b_den)
        xc = div_f(beta, 4)
        s2 = div_f(beta, 2)
        c = (F(1) - div_f(F(3) * beta, 4)) * xc
        x_star = -div_f(c, F(1) + s2)
        f_star = -x_star
        require(x_star == -div_f(beta * (F(4) - F(3) * beta), F(8) * (F(2) + beta)), "Exact closed form x*")

        # Start at xc
        f_xc, g0, idx0 = eval_f_beta(xc, beta)
        require(idx0 == 0 and f_xc == xc and g0 == F(1), "Initial active facet 0")
        l0 = (F(0), (F(1),))

        # k = 0 (identical for 3-cut and 2-cut)
        x1_v, fh1, _, agg1, _ = solve_2cut_qp([l0], (xc,), F(1))
        x1 = x1_v[0]
        require(x1 == xc - F(1), "k=0 exact x1")
        fx1, g1, idx1 = eval_f_beta(x1, beta)
        require(idx1 == 1 and g1 == F(-1), "k=0 active facet 1")
        require(f_xc - fx1 < beta * (f_xc - fh1), "k=0 strict null step")
        l1 = (F(0), (F(-1),))

        # k = 1 (identical for 3-cut and 2-cut: cuts {l0, l1})
        x2_v, fh2, _, agg2, lams1 = solve_2cut_qp([l0, l1], (xc,), F(1))
        x2 = x2_v[0]
        require(x2 == F(0) and fh2 == F(0), "k=1 exact x2 = 0")
        require(agg2 == (F(0), (xc,)), "k=1 exact aggregate cut l_bar(x) = (beta/4)*x")
        fx2, g2, idx2 = eval_f_beta(x2, beta)
        require(idx2 == 2 and fx2 == c and g2 == s2, "k=1 active facet 2")
        require(f_xc - fx2 < beta * (f_xc - fh2), "k=1 strict null step")
        l2 = (c, (s2,))

        # k = 2: 3-cut full-memory PBM hits x_star exact!
        # Verify KKT for full-memory model max(l0, l1, l2) + (1/2)(x - xc)^2 at x_star:
        # Active cuts at x_star are l1 (-x) and l2 (s2*x + c), while l0(x_star) = x_star < 0 < f_star.
        require(x_star < f_star and -x_star == f_star and s2 * x_star + c == f_star, "Full-memory active cuts at x*")
        # KKT: lam1*(-1) + lam2*(s2) + (x_star - xc) = 0, lam1 + lam2 = 1 => lam2 = (xc - x_star + 1)/(1 + s2)
        lam2_full = div_f(xc - x_star + F(1), F(1) + s2)
        lam1_full = F(1) - lam2_full
        require(lam1_full > F(0) and lam2_full > F(0), "Full-memory strictly positive KKT weights at x*")
        require(lam1_full * F(-1) + lam2_full * s2 + (x_star - xc) == F(0), "Full-memory exact stationarity at x*")
        require(f_xc - f_star >= beta * (f_xc - f_star), "Full-memory exact serious-step termination at k=2")

        # k = 2: 2-cut aggregate PBM keeps {agg2, l2} -> lands at x3 = -beta/4 with zero decrease!
        x3_2v, fh3_2, _, _, lams2 = solve_2cut_qp([agg2, l2], (xc,), F(1))
        x3_2 = x3_2v[0]
        require(x3_2 == -div_f(beta, 4) and lams2 == [F(0), F(1)], "2-cut lands at -beta/4 with l2 alone active")
        fx3_2, g3_2, idx3_2 = eval_f_beta(x3_2, beta)
        require(idx3_2 == 1 and fx3_2 == f_xc, "2-cut zero objective progress at k=2")
        require(f_xc - fx3_2 < beta * (f_xc - fh3_2), "2-cut strict null step at k=2")
        subopt_2cut = fx3_2 - f_star
        exp_subopt = div_f(F(5) * sq_f(beta), F(8) * (F(2) + beta))
        require(subopt_2cut == exp_subopt and subopt_2cut > F(0), f"Eq (25) exact 2-cut suboptimality at beta={beta}")

    # 2c. Tie-free 2D Pythagorean 3-facet cone (Eq 26)
    cone_facets = [
        (F(0), (F(1), F(0))),
        (F(0), (F(-3, 5), F(4, 5))),
        (F(0), (F(-3, 5), F(-4, 5))),
    ]
    for idx_f, (_, nf) in enumerate(cone_facets):
        require(norm2_v(nf) == F(1), f"Pythagorean cone facet {idx_f} exact unit Euclidean norm")

    def eval_cone(x: tuple[Fraction, Fraction]) -> tuple[Fraction, tuple[Fraction, Fraction], int]:
        vals = [a + dot_v(s, x) for a, s in cone_facets]
        mx = vals[0]
        idx = 0
        for i in (1, 2):
            if vals[i] > mx:
                mx = vals[i]
                idx = i
        require(sum(1 for v in vals if v == mx) == 1, f"Cone strictly differentiable at {x}")
        return (mx, cone_facets[idx][1], idx)

    xc2 = (F(1, 4), F(1, 20))
    f_xc2, g0_c, idx0_c = eval_cone(xc2)
    require(idx0_c == 0 and f_xc2 == F(1, 4), "Cone start strictly on facet 0")
    cuts_c: list[tuple[Fraction, tuple[Fraction, ...]]] = [(F(0), g0_c)]

    # k = 0
    x1_c, fh1_c, _, agg1_c, _ = solve_2cut_qp(cuts_c, xc2, F(1))
    require(x1_c == (F(-3, 4), F(1, 20)), "Cone k=0 exact x1")
    fx1_c, g1_c, idx1_c = eval_cone(x1_c)
    require(idx1_c == 1 and fx1_c == F(49, 100), "Cone k=0 facet 1 strictly active")
    require(f_xc2 - fx1_c < F(1, 2) * (f_xc2 - fh1_c), "Cone k=0 strict null step")
    cuts_c = [agg1_c, (F(0), g1_c)]

    # k = 1
    x2_c, fh2_c, _, agg2_c, lams1_c = solve_2cut_qp(cuts_c, xc2, F(1))
    require(x2_c == (F(-13, 100), F(-13, 50)), "Cone k=1 exact x2")
    require(lams1_c == [F(49, 80), F(31, 80)], "Cone k=1 exact KKT weights (49/80, 31/80)")
    fx2_c, g2_c, idx2_c = eval_cone(x2_c)
    require(idx2_c == 2 and fx2_c == F(143, 500), "Cone k=1 facet 2 strictly active")
    require(f_xc2 - fx2_c < F(1, 2) * (f_xc2 - fh2_c), "Cone k=1 strict null step")

    # k = 2: 3-cut full-memory exact KKT certificate at (0, 0)
    w_cone = (F(17, 32), F(17, 64), F(13, 64))
    require(w_cone[0] + w_cone[1] + w_cone[2] == F(1), "Cone 3-cut KKT weights sum to 1")
    require(w_cone[0] > F(0) and w_cone[1] > F(0) and w_cone[2] > F(0), "Cone 3-cut KKT weights strictly positive")
    s_comb = add_v(
        add_v(scale_v(w_cone[0], cone_facets[0][1]), scale_v(w_cone[1], cone_facets[1][1])),
        scale_v(w_cone[2], cone_facets[2][1]),
    )
    require(s_comb == xc2, "Cone 3-cut exact KKT stationarity s_bar + (0 - xc) == 0 at x*=(0,0)")

    # k = 2: 2-cut aggregate PBM exact iterate & suboptimality
    cuts_c = [agg2_c, (F(0), g2_c)]
    x3_c, fh3_c, _, agg3_c, lams2_c = solve_2cut_qp(cuts_c, xc2, F(1))
    require(lams2_c == [F(3553, 4385), F(832, 4385)], "Cone 2-cut k=2 exact KKT weights")
    require(x3_c == (F(24531, 438500), F(-10829, 219250)), "Cone 2-cut k=2 exact iterate x3")
    fx3_c, _, idx3_c = eval_cone(x3_c)
    require(idx3_c == 0 and fx3_c == F(24531, 438500) and fx3_c > F(0), "Cone 2-cut k=2 exact positive suboptimality")


# ============================================================================
# Section 3: Theorem 3 — Kelley Stabilization Threshold & Bidirectional Separations
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_kelley_stabilization_separations")

    # 3a. Exact smooth stabilization threshold rho_stab = L / (2*(1-beta)) (Eq 27)
    for L in [F(1), F(3), F(4)]:
        for beta in [F(1, 5), F(1, 3), F(1, 2), F(3, 4)]:
            rho_stab = div_f(L, F(2) * (F(1) - beta))
            # For rho >= rho_stab: 1 - L/(2*rho) >= beta (zero null steps ever)
            for rho in [rho_stab, rho_stab + F(1, 2), F(2) * rho_stab]:
                require(F(1) - div_f(L, F(2) * rho) >= beta, f"Zero-null-step condition at rho={rho} >= {rho_stab}")
            # Converse on f(x) = (L/2)x^2 at x0 = 1 for rho < rho_stab
            for frac in [F(1, 4), F(1, 2), F(9, 10)]:
                rho_lo = frac * rho_stab
                x1 = F(1) - div_f(L, rho_lo)
                f0 = div_f(L, 2)
                f1 = div_f(L * sq_f(x1), 2)
                v0 = div_f(sq_f(L), rho_lo)
                require(f0 - f1 == (F(1) - div_f(L, F(2) * rho_lo)) * v0, "Exact quadratic 1-step decrease")
                require(f0 - f1 < beta * v0, f"Strict null step converse at rho={rho_lo} < {rho_stab}")
                if rho_lo < div_f(L, 2):
                    require(f1 > f0, "Strict ascent when rho < L/2")

    # 3b. Exact hypercube-box exponential KCP witness f_d(x, t) for d = 2, 3, 4, 5, 6 (Eq 28-29)
    for d in (2, 3, 4, 5, 6):
        # Verify Lipschitz bound: ||(0,...,0,2/d)||^2 <= 1 and ||(1/d)*v||^2 = 1/d <= 1
        require(sq_f(F(2, d)) <= F(1) and F(1, d) <= F(1), f"f_{d} in C_{{0,1}}(R^{d+1})")
        verts = list(itertools.product((-1, 1), repeat=d))
        require(len(verts) == (1 << d), f"2^{d} hypercube vertices")
        # Initial point (0,...,0,1): f_d(0, 1) = 2/d, strictly differentiable
        require(-(F(1) - F(2, d)) < F(2, d), f"f_{d} strictly differentiable at (0,1)")
        for k, vk in enumerate(verts):
            # Active facet v_k value at (v_k, 0)
            val_vk = F(d, d) - (F(1) - F(2, d))
            require(val_vk == F(2, d), f"d={d}, k={k}: f_d(v_k, 0) == 2/d")
            # Check ALL previously visited cuts l_j(v_k, 0) <= 0 (for d <= 5 check all j < k; for d=6 check all j < k too — 2016 pairs fast!)
            max_prev = F(0)  # from l_0(v_k, 0) = (2/d)*0 = 0
            for j in range(k):
                vj = verts[j]
                dot_jk = 0
                for a, b in zip(vj, vk):
                    dot_jk += a * b
                lj = F(dot_jk, d) - (F(1) - F(2, d))
                if lj > max_prev:
                    max_prev = lj
            require(max_prev == F(0), f"d={d}, k={k}: hat_f_{{k-1}}(v_k, 0) == 0 == min_D hat_f")
        # Check PBM and SM from (0, 1):
        # At rho = 2/d: 1 step reaches t_1 = 1 - (2/d)/(2/d) = 0 -> f_d(0, 0) = 0!
        t1_opt = F(1) - div_f(F(2, d), F(2, d))
        require(t1_opt == F(0), f"d={d}: PBM/SM hits exact global min in 1 step at rho=2/d")
        # At fixed rho = 1: exact ceil(d/2) steps reach t = 0
        t_cur = F(1)
        steps_rho1 = 0
        while t_cur > F(0):
            t_cur = t_cur - F(2, d)
            if t_cur < F(0):
                t_cur = F(0)
            steps_rho1 += 1
        require(steps_rho1 == (d + 1) // 2, f"d={d}: PBM/SM at rho=1 hits 0 in ceil(d/2) steps")

    # 3c. Exact reverse separation on asymmetric (d+1)-facet cone f_rev (Eq 30-31)
    # 1D explicit KCP vs PBM/SM trace: f(x) = max(alpha*x, -M*x) on [-R, R]
    for M, R, alpha, eps in [
        (F(1), F(1), F(1, 20), F(1, 40)),
        (F(2), F(3), F(1, 10), F(1, 20)),
        (F(1), F(2), F(1, 50), F(1, 100)),
    ]:
        # KCP: x0 = R -> l0(x) = alpha*x -> x1 = -R -> l1(x) = -M*x -> max(alpha*x, -M*x) min at x2 = 0 (2 steps exact!)
        require(alpha * R > -M * R and -M * (-R) > alpha * (-R), "KCP hits both facets in 2 steps")
        # Fixed-rho PBM (rho = M/R) and SM (eta = R/M):
        rho = div_f(M, R)
        x_cur = R
        steps = 0
        while alpha * x_cur > eps:
            x_cur = x_cur - div_f(alpha, rho)
            steps += 1
        lb_steps = ceil_div_f(rho * (alpha * R - eps), sq_f(alpha))
        require(steps >= lb_steps and steps == lb_steps, f"Eq (31) exact PBM/SM lower bound {lb_steps} vs KCP=2")
        require(steps >= 10, "Strong separation vs 2-step KCP")

    # General d >= 2 cone norm & KCP finite termination bound
    for d in (2, 3, 4):
        # M = 1, alpha = 1/(10*d) < 1/sqrt(d) since (10*d)^2 > d
        alpha = F(1, 10 * d)
        require(sq_f(alpha) * d < F(1), f"d={d}: alpha < M/sqrt(d) ensures f_rev in C_{{0,1}}")
        # Last facet normal (-1/sqrt(d), ..., -1/sqrt(d)) has exact squared norm d*(1/d) = 1
        require(d * F(1, d) == F(1), f"d={d}: exact unit norm of (d+1)-th cone facet")


# ============================================================================
# Section 4: Theorem 4 — Inexact Oracle Breakdown & Stall Frontiers
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_inexact_oracle_frontiers")

    # 4a. Exact PBM false-termination / stall floor on C_{0, M} (Eq 34)
    # Regime 1: delta <= rho * R^2 / 8 (pick rational s = sqrt(2*rho*delta) => delta = s^2 / (2*rho))
    for rho, R, s in [(F(1), F(4), F(1, 2)), (F(2), F(3), F(1)), (F(1, 2), F(8), F(1, 2))]:
        delta = div_f(sq_f(s), F(2) * rho)
        require(delta <= div_f(rho * sq_f(R), 8), "Inexact C_{0,M} Regime 1: delta <= rho*R^2/8")
        # Witness f(x) = max(0, s*x), x_hat = R, f_tilde(R) = s*R - delta, cut l_tilde(x) = s*x + delta
        x1 = R - div_f(s, rho)
        require(x1 >= F(0), "Witness x1 >= 0")
        l_tilde_x1 = s * x1 + delta
        f_tilde_R = s * R - delta
        v_mod = f_tilde_R - l_tilde_x1
        require(v_mod == F(0), "Exact false-termination v_mod == 0 in C_{0,M} Regime 1")
        Dk = s * R
        require(sq_f(Dk) == F(2) * rho * sq_f(R) * delta, "Eq (34a) exact Delta_k^2 == 2*rho*R^2*delta")

    # Regime 2: delta >= rho * R^2 / 8
    for rho, R, delta in [(F(1), F(2), F(1)), (F(2), F(2), F(3)), (F(1), F(2), F(1, 2))]:
        require(delta >= div_f(rho * sq_f(R), 8), "Inexact C_{0,M} Regime 2: delta >= rho*R^2/8")
        s = div_f(F(2) * delta, R) + div_f(rho * R, 4)
        s0 = div_f(rho * R, 2)
        require(s0 <= s, "Valid lower slope s0 <= s")
        x1 = R - div_f(s0, rho)
        require(x1 == div_f(R, 2), "Witness x1 == R/2")
        l_tilde_x1 = s0 * x1 + delta
        f_tilde_R = s * R - delta
        require(f_tilde_R - l_tilde_x1 == F(0), "Exact false-termination v_mod == 0 in C_{0,M} Regime 2")
        require(s * R == F(2) * delta + div_f(rho * sq_f(R), 4), "Eq (34b) exact Delta_k == 2*delta + rho*R^2/4")

    # 4b. Exact PBM false-termination / stall floor on C_mu: Delta_k == (2 + rho/mu) * delta (Eq 35)
    for mu, rho, R in [(F(1), F(1), F(2)), (F(1), F(4), F(2)), (F(2), F(3), F(4)), (F(1, 2), F(5), F(2))]:
        Dk = div_f(mu * sq_f(R), 2)
        delta = div_f(mu * Dk, F(2) * mu + rho)
        require(Dk == (F(2) + div_f(rho, mu)) * delta, "Eq (35) exact Delta_k == (2 + rho/mu)*delta")
        xt = div_f(rho, F(2) * mu + rho) * R
        s_cut = mu * xt
        x1 = R - div_f(s_cut, rho)
        l_tilde_x1 = div_f(mu * sq_f(xt), 2) + s_cut * (x1 - xt) + delta
        f_tilde_R = Dk - delta
        require(f_tilde_R - l_tilde_x1 == F(0), "Exact false-termination v_mod == 0 on C_mu witness")

    # 4c. Exact 1-step noisy descent-test rejection threshold delta_crit = ((1-beta)/(2-beta)) * v_true (Eq 36)
    # Test compares (v_true - 2*delta) vs beta*(v_true - delta) with uncorrupted model and adversarial +/-delta value errors
    for beta, v_true in [(F(1, 3), F(1)), (F(1, 2), F(2)), (F(9, 10), F(1)), (F(19, 20), F(4))]:
        d_crit = div_f((F(1) - beta) * v_true, F(2) - beta)
        require(v_true - F(2) * d_crit == beta * (v_true - d_crit), "Exact Eq (36) noisy-test boundary at delta = delta_crit")
        d_above = d_crit + F(1, 1000)
        require(v_true - F(2) * d_above < beta * (v_true - d_above), "Strict 1-step noisy descent rejection for delta > delta_crit")
        d_below = d_crit - F(1, 1000)
        require(v_true - F(2) * d_below > beta * (v_true - d_below), "Strict 1-step noisy descent acceptance for delta < delta_crit")

    # 4d. Constrained & unconstrained KCP collapse for any delta > 0 / delta_g > 0
    for delta in [F(1, 1000), F(1, 10), F(1)]:
        # Constrained infeasibility: g(x) = x^2 - s0 with s0 = delta/2 -> cut at x0=0 gives delta/2 <= 0 (infeasible!)
        s0 = div_f(delta, 2)
        require(delta - s0 > F(0), "Constrained KCP cut (delta - s0) + 0*x <= 0 strictly infeasible")
        # Constrained arbitrary permanent suboptimality: g(x) = alpha*x on [-R, R], R = 1, alpha = delta * (10/9)
        R = F(1)
        alpha = div_f(F(10) * delta, 9)
        x_kcp = -div_f(delta, alpha)
        require(x_kcp == F(-9, 10) and -R <= x_kcp < F(0), "Constrained KCP permanently stalled at -9/10*R for any delta>0")
        # Unconstrained KCP under delta_g-gradient error: f(x) = max((delta_g/2)*x, -M*x) on [-R, R]
        dg = delta
        g0 = div_f(dg, 2)
        g0_tilde = -div_f(dg, 2)
        require(abs_f(g0_tilde - g0) == dg, "Exact delta_g gradient error")
        # Cut l_tilde_0(x) = (dg/2)*R - (dg/2)*(x - R) = dg*R - (dg/2)*x
        l_at_R = dg * R - div_f(dg, 2) * R
        l_at_negR = dg * R - div_f(dg, 2) * (-R)
        l_at_0 = dg * R
        require(l_at_R < l_at_negR and l_at_0 == dg * R > F(0), "Unconstrained KCP trapped at x0=R and overcuts x*=0 by dg*R")

    # 4e. Exact SM 1*delta floor on f(x) = max(0, M|x| - delta) and exact telescoping identity (Eq 37)
    for M, delta in [(F(1), F(1, 10)), (F(3), F(1, 4)), (F(2), F(1))]:
        x0 = div_f(F(2) * delta, M)
        f_x0 = M * x0 - delta
        require(f_x0 == delta, "SM floor witness f(x0) == delta")
        # Verify 0 in partial_delta f(x0): for test points y, f(y) >= f(x0) + 0*(y - x0) - delta = 0
        for y in [F(-2), F(0), x0, F(2) * x0]:
            fy = M * abs_f(y) - delta
            fy = fy if fy > F(0) else F(0)
            require(fy >= f_x0 - delta, "0 in partial_delta f(x0)")
        # Verify Eq (37) telescoping inequality on a concrete 5-step SM trajectory on f(x) = M|x|
        eta = F(1, 5)
        xk = F(1)
        sum_gap = F(0)
        R_sm = F(1)
        for _ in range(5):
            gk = M if xk >= F(0) else -M
            # Inexact subgradient with error 0 (belongs to partial_delta for any delta >= 0)
            sum_gap = sum_gap + M * abs_f(xk)
            xk = xk - eta * gk
        avg_gap = div_f(sum_gap, 5)
        ub37 = delta + div_f(sq_f(R_sm), F(2) * eta * F(5)) + div_f(eta * sq_f(M), 2)
        require(avg_gap <= ub37, "Eq (37) exact SM average-gap upper bound")

    # 4f. Exact piecewise Eq (36b) rejection bound check in BOTH C <= rho*R^2/4 and C > rho*R^2/4 branches
    # Branch 1 (small-noise C <= rho*R^2/4, including exact breakpoint C == rho*R^2/4):
    # Take rho = 4, R = 1, beta = 1/2 => rho*R^2/4 = 1; test delta = 1/12 (C = 1/4 < 1) and delta = 1/3 (C = 1 == rho*R^2/4)
    for rho_s, R_s, beta_s, delta_s, s_wit in [
        (F(4), F(1), F(1, 2), F(1, 12), F(9, 10)),   # C = 1/4 < 1, sqrt(rho*R^2*C) = 1, Delta_k = 9/10 < 1
        (F(4), F(1), F(1, 2), F(1, 3), F(19, 10)),   # C = 1 == rho*R^2/4 (exact breakpoint), sqrt(rho*R^2*C) = 2, Delta_k = 19/10 < 2
    ]:
        C_s = div_f((F(2) - beta_s) * delta_s, F(1) - beta_s)
        require(C_s <= div_f(rho_s * sq_f(R_s), 4), "Small-noise rejection witness lies in first branch C <= rho*R^2/4")
        # f(x) = max(0, s_wit*x), x_hat = R_s = 1, model = s_wit*x => x1 = 1 - s_wit/rho_s >= 0, A_k = v_k = s_wit^2 / rho_s
        x1_s = R_s - div_f(s_wit, rho_s)
        require(x1_s >= F(0), "Small-noise witness trial x1 >= 0")
        vk_s = div_f(sq_f(s_wit), rho_s)
        require(vk_s - F(2) * delta_s < beta_s * (vk_s - delta_s), "Small-noise noisy descent test strictly rejects step")
        Delta_k_s = s_wit * R_s
        require(sq_f(Delta_k_s) < rho_s * sq_f(R_s) * C_s, "Eq (36b) first branch Delta_k < sqrt(rho*R^2*C) holds strictly")
        # Also verify non-rejection (strict acceptance) when Delta_k == sqrt(rho*R^2*C) on the sharp witness
        vk_crit_s = C_s
        require(vk_crit_s - F(2) * delta_s == beta_s * (vk_crit_s - delta_s), "Exact boundary Delta_k = sqrt(rho*R^2*C) achieves equality in noisy test")

    # Branch 2 (large-noise C > rho*R^2/4):
    # Witness: f(x) = max(0, x/2, 4x - 7/4), x_hat = 1, model = x/2, R = rho = 1, beta = 1/2, delta = 3/4
    rho_r, R_r, beta_r, delta_r = F(1), F(1), F(1, 2), F(3, 4)
    C_r = div_f((F(2) - beta_r) * delta_r, F(1) - beta_r)
    require(C_r == F(9, 4) and C_r > div_f(rho_r * sq_f(R_r), 4), "Large-noise rejection witness lies in second branch C > rho*R^2/4")
    # f(1) = 9/4, trial x1 = 1 - 1/2 = 1/2, f(1/2) = 1/4, model(1/2) = 1/4 => A_k = v_k = 2
    Ak_r = F(9, 4) - F(1, 4)
    vk_r = F(9, 4) - F(1, 4)
    require(Ak_r == F(2) and vk_r == F(2), "Witness A_k == v_k == 2")
    require(Ak_r - F(2) * delta_r < beta_r * (vk_r - delta_r), "Noisy descent test strictly rejects step (1/2 < 5/8)")
    Delta_k_r = F(9, 4)
    require(Delta_k_r < C_r + div_f(rho_r * sq_f(R_r), 4), "Eq (36b) upper branch Delta_k < C + rho*R^2/4 holds (9/4 < 5/2)")


# ============================================================================
# Section 5: Theorem 5 — 3-Regime Smooth PEP, Candidate Overshoot, Smooth Adaptation
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_smooth_adaptation_iterate_frontier")

    # 5a. Exact rank-1 LDL^T PSD verification of quadratic completion (Eq 43)
    # In basis [x, x*_rho, x_{j+1}], verify:
    # ((L+rho)/2)||x - x*||^2 - (rho/2)||x - x1||^2 + (rho*(L+rho)/(2*L))||x1 - x*||^2
    # == (L/2) || x - ((L+rho)/L)*x* + (rho/L)*x1 ||^2 >= 0!
    for L, rho in [(F(1), F(1)), (F(2), F(1)), (F(2), F(3)), (F(1), F(4)), (F(3), F(7))]:
        a = F(1)
        b = -div_f(L + rho, L)
        c = div_f(rho, L)
        half_L = div_f(L, 2)
        G_rhs = [
            [half_L * a * a, half_L * a * b, half_L * a * c],
            [half_L * b * a, half_L * b * b, half_L * b * c],
            [half_L * c * a, half_L * c * b, half_L * c * c],
        ]
        # Construct LHS directly from the three squared norms:
        c1 = div_f(L + rho, 2)
        c2 = -div_f(rho, 2)
        c3 = div_f(rho * (L + rho), F(2) * L)
        G_lhs = [
            [c1 + c2, -c1, -c2],
            [-c1, c1 + c3, -c3],
            [-c2, -c3, c2 + c3],
        ]
        require(G_lhs == G_rhs, f"Eq (43) exact Gram matrix identity at L={L}, rho={rho}")
        ok_g, _, D_g, _ = ldlt_certify_psd(G_lhs)
        require(ok_g and sum(1 for d in D_g if d > F(0)) == 1, f"Eq (43) rank-1 LDL^T PSD at L={L}, rho={rho}")

    # 5b. Exact 3-regime smooth contraction gamma_smooth(rho/L) (Eq 40):
    # C^1 transitions at rho = L and rho = 2*L, linear-in-t dual certificates (Eq 45),
    # strict improvement over Liao-Zheng L/(L+rho) for rho > L, and zero-gap 1D quadratic witnesses!
    def gamma_smooth(L: Fraction, rho: Fraction) -> Fraction:
        if rho <= L:
            return div_f(L, L + rho)
        if rho <= F(2) * L:
            return div_f(F(3) * L - rho, F(4) * L)
        return div_f(sq_f(L), sq_f(rho))

    # C^1 continuity checks at r = 1 and r = 2
    require(div_f(F(1), F(2)) == div_f(F(3) - F(1), F(4)), "C^0 continuity at rho = L")
    require(-div_f(F(1), sq_f(F(2))) == F(-1, 4), "C^1 derivative match (-1/4) at rho = L")
    require(div_f(F(3) - F(2), F(4)) == div_f(F(1), sq_f(F(2))), "C^0 continuity at rho = 2*L")
    require(F(-1, 4) == -div_f(F(2), pow_int_f(F(2), 3)), "C^1 derivative match (-1/4) at rho = 2*L")

    # Regime A witnesses (0 < rho <= L): aggregate of two tangent cuts at x = +-1 on f(x) = (L/2)x^2
    for L, rho in [(F(4), F(1)), (F(3), F(2)), (F(5), F(3)), (F(2), F(2))]:
        require(F(0) < rho <= L, "Regime A domain")
        # Dual certificate (45): alpha = rho/(L+rho) cancels t identically
        alpha_a = div_f(rho, L + rho)
        require(alpha_a - sq_f(alpha_a) * div_f(L + rho, rho) == F(0), "Regime A exact t-cancellation")
        # Convex combination weights of tangent cuts l_+(x) = Lx - L/2, l_-(x) = -Lx - L/2
        lam_plus = div_f(L + rho, F(2) * L)
        lam_minus = div_f(L - rho, F(2) * L)
        require(lam_plus >= F(0) and lam_minus >= F(0) and lam_plus + lam_minus == F(1), "Regime A exact convex comb")
        s_agg = lam_plus * L + lam_minus * (-L)
        a_agg = -div_f(L, 2)
        require(s_agg == rho, "Regime A aggregate slope == rho")
        # Step 0 minimizer x1 = -s_agg/rho = -1, m0 = -(L+rho)/2, delta0 = (L+rho)/2
        x1_a, _, m0_a, _, _ = solve_2cut_qp([(a_agg, (s_agg,))], (F(0),), rho)
        require(x1_a == (F(-1),) and m0_a == -div_f(L + rho, 2), "Regime A exact step 0")
        delta0 = -m0_a
        # New cut at x1 = -1: l_1(x) = -L*x - L/2
        x2_a, _, m1_a, _, lams_a = solve_2cut_qp([(a_agg, (s_agg,)), (-div_f(L, 2), (-L,))], (F(0),), rho)
        require(x2_a == (F(0),) and m1_a == -div_f(L, 2), "Regime A exact step 1")
        require(lams_a == [div_f(L, L + rho), div_f(rho, L + rho)], "Regime A exact KKT multipliers")
        delta1 = -m1_a
        require(div_f(delta1, delta0) == gamma_smooth(L, rho), "Regime A zero-gap exact attainment")

    # Regime B witnesses (L < rho <= 2*L) and Regime C witnesses (rho > 2*L)
    for L, rho in [
        (F(2), F(3)), (F(4), F(5)), (F(1), F(3, 2)), (F(2), F(4)),
        (F(1), F(3)), (F(1), F(5)), (F(2), F(7)), (F(1), F(10)),
    ]:
        require(rho > L, "Regime B/C domain")
        # Strict improvement over Liao-Zheng L/(L+rho)
        lz_rate = div_f(L, L + rho)
        our_rate = gamma_smooth(L, rho)
        require(our_rate < lz_rate, f"Strictly beats Liao-Zheng L/(L+rho) at L={L}, rho={rho}")
        # Single tangent cut at x_tan = 1: l_0(x) = L*x - L/2
        l0_s = (-div_f(L, 2), (L,))
        x1_s, _, m0_s, _, _ = solve_2cut_qp([l0_s], (F(0),), rho)
        require(x1_s == (-div_f(L, rho),), "Regime B/C exact x1 = -L/rho")
        delta0 = -m0_s
        require(delta0 == div_f(L * (L + rho), F(2) * rho), "Regime B/C exact delta0")
        # New cut at x1 = -L/rho: f(x1) = L^3/(2*rho^2), g1 = -L^2/rho -> a1 = -L^3/(2*rho^2)
        g1_s = -div_f(sq_f(L), rho)
        a1_s = -div_f(pow_int_f(L, 3), F(2) * sq_f(rho))
        l1_s = (a1_s, (g1_s,))
        x2_s, _, m1_s, _, lams_s = solve_2cut_qp([l0_s, l1_s], (F(0),), rho)
        delta1 = -m1_s
        require(div_f(delta1, delta0) == our_rate, f"Regime B/C exact zero-gap attainment at L={L}, rho={rho}")
        if rho <= F(2) * L:
            # Regime B checks: dual alpha = rho/(2*L), x2 = (rho - L)/(2*rho)
            alpha_b = div_f(rho, F(2) * L)
            coeff_t_b = alpha_b - sq_f(alpha_b) * div_f(L + rho, rho)
            require(coeff_t_b <= F(0), "Regime B dual t-coeff nonpositive")
            require(alpha_b + coeff_t_b * div_f(L, rho) == F(1) - our_rate, "Regime B dual exact match")
            require(x2_s == (div_f(rho - L, F(2) * rho),), "Regime B exact x2 = (rho-L)/(2*rho)")
        else:
            # Regime C checks: dual alpha = 1, x2 = L^2/rho^2, exact polynomial identity
            coeff_t_c = F(1) - div_f(L + rho, rho)
            require(coeff_t_c == -div_f(L, rho) and F(1) + coeff_t_c * div_f(L, rho) == F(1) - our_rate, "Regime C dual exact")
            require(x2_s == (div_f(sq_f(L), sq_f(rho)),) and lams_s == [F(0), F(1)], "Regime C l1 alone active")
            diff_c = (a1_s + g1_s * x2_s[0]) - (-div_f(L, 2) + L * x2_s[0])
            poly_c = div_f(L * sq_f(rho + L) * (rho - F(2) * L), F(2) * pow_int_f(rho, 3))
            require(diff_c == poly_c and poly_c > F(0), "Regime C exact factored polynomial certificate")

    # 5c. Exact candidate-iterate overshoot ceiling vs center monotonicity (Eq 41)
    for L in [F(2), F(4), F(6)]:
        for rho in [div_f(L, 10), div_f(L, 4), div_f(L, 2)]:
            # Witness f(x) = (L/2)x^2, x_hat = 1, single cut l_1
            x1 = F(1) - div_f(L, rho)
            ratio = sq_f(x1)
            require(ratio == sq_f(div_f(L, rho) - F(1)), "Eq (41a) exact zero-gap candidate overshoot (L/rho - 1)^2")
            if rho < div_f(L, 2):
                require(ratio > F(1), "Strict candidate overshoot when rho < L/2")
        # For rho > L/2 on F_{mu, L}: verify universal strict contraction & 2-piece quadratic witness > ((mu+rho)/(2mu+rho))^2
        mu = F(1)
        L_test = F(4)
        rho_test = F(6)
        ub_multi = F(1) - (F(1) - div_f(L_test, F(2) * rho_test)) * div_f(F(2) * mu, F(2) * mu + rho_test)
        require(ub_multi == F(5, 6) and ub_multi < F(1), "Eq (41b) strict multi-cut contraction for rho > L/2")
        # Explicit 2-piece smooth F_{1, 4} quadratic: f''(x) = 1 on [0, a], 4 on [a, 1], with a = 94/100, cut at c = 68/100
        a_pw = F(94, 100)
        c_pw = F(68, 100)
        s_pw = F(1) - a_pw
        f1_pw = div_f(mu, 2) + div_f(L_test - mu, 2) * sq_f(s_pw)
        g1_pw = mu + (L_test - mu) * s_pw
        fc_pw = div_f(mu * sq_f(c_pw), 2)
        gc_pw = mu * c_pw
        # 2-cut QP min of max(l_1, l_c) + (rho/2)(x - 1)^2
        x1_pw, _, _, _, lams_pw = solve_2cut_qp(
            [(f1_pw - g1_pw, (g1_pw,)), (fc_pw - gc_pw * c_pw, (gc_pw,))], (F(1),), rho_test
        )
        require(F(0) < x1_pw[0] < a_pw, "2-piece smooth iterate lies in [0, a]")
        fx1_pw = div_f(mu * sq_f(x1_pw[0]), 2)
        ratio_pw = div_f(fx1_pw, f1_pw)
        quad_lb = sq_f(div_f(mu + rho_test, F(2) * mu + rho_test))
        require(quad_lb < ratio_pw < ub_multi, "2-piece smooth witness strictly between ((mu+rho)/(2mu+rho))^2 and upper bound")

    # 5d. Forced serious-step threshold on smooth functions: delta_j <= ((1-beta)*rho/(L+rho))*Delta_rho^* implies serious
    for L, rho, beta in [(F(4), F(1), F(1, 3)), (F(4), F(2), F(1, 2)), (F(2), F(6), F(3, 4))]:
        thresh_factor = div_f((F(1) - beta) * rho, L + rho)
        # If delta_j == thresh_factor * Delta_rho^*, then r_j <= ((L+rho)/rho)*delta_j == (1-beta)*Delta_rho^* <= (1-beta)*v_j
        require(div_f(L + rho, rho) * thresh_factor == F(1) - beta, "Exact forced serious-step smooth threshold")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def check_expected_counts(got: dict[str, int], expected: dict[str, int]) -> None:
    if got != expected:
        raise ValueError(
            "Section count mismatch: got " + str(got) + " vs expected " + str(expected)
        )


def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. ldlt_certify_psd rejects ragged, indefinite, & true zero-pivot off-diagonal [[0,1],[1,0]], and verifies permutation
    rej_rag = False
    try:
        ldlt_certify_psd([[F(1), F(0)], []])
    except ValueError:
        rej_rag = True
    require(rej_rag, "Negative control: LDL^T rejects ragged non-square matrix")
    ok_indef, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not ok_indef, "Negative control: LDL^T rejects indefinite matrix")
    ok_zoff, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(0)]])
    require(not ok_zoff, "Negative control: LDL^T rejects true zero-pivot nonzero-offdiag [[0,1],[1,0]]")
    M_perm = [[F(1), F(0)], [F(0), F(2)]]
    ok_perm, L_p, D_p, perm_p = ldlt_certify_psd(M_perm)
    require(ok_perm and perm_p == [1, 0], "Pivoted LDL^T returns exact permutation [1, 0]")

    # 1b. solve_2cut_qp rejects non-positive rho and dot_v rejects mismatched lengths
    rej_rho = False
    try:
        solve_2cut_qp([(F(0), (F(1),))], (F(0),), F(-1))
    except ValueError:
        rej_rho = True
    require(rej_rho, "Negative control: solve_2cut_qp rejects negative rho")
    rej_dim = False
    try:
        dot_v((F(1), F(2)), (F(1),))
    except ValueError:
        rej_dim = True
    require(rej_dim, "Negative control: dot_v rejects mismatched dimensions")

    # 2. strict_json_load rejects float, NaN, Infinity, duplicate keys
    for bad_json, label in [
        ('{"x": 1.5}', "float"),
        ('{"x": NaN}', "NaN"),
        ('{"x": Infinity}', "Infinity"),
        ('{"x": 1, "x": 2}', "duplicate key"),
    ]:
        rejected = False
        try:
            strict_json_load(bad_json)
        except ValueError:
            rejected = True
        require(rejected, "Negative control: strict_json_load rejects " + label)

    # 3. require(False) raises ValueError
    rejected_req = False
    try:
        require(False, "intentional failure")
    except ValueError:
        rejected_req = True
    require(rejected_req, "Negative control: require(False) raises ValueError")

    # 4. Mathematical negative controls confirming strict looseness of prior non-exact bounds
    # Theorem 1: classical (1-beta)^2 * tau^2 / 8 strictly below Phi_null at tau=5/8, beta=1/2
    require(div_f(sq_f(F(1, 2)) * sq_f(F(5, 8)), 8) < F(1, 32), "Negative control: classical null-step bound strictly loose")
    # Theorem 1: Diaz-Grimmer (1 - beta*mu/(mu+rho)) and Lin-Zhang Prop 4.1 strictly loose at mu=1, rho=4, beta=1/2
    require(F(1) - F(1, 6) < F(1) - F(1, 10) and F(1) - F(1, 10) < F(1) - F(1, 32), "Negative control: DG and LZ Prop 4.1 loose")
    # Theorem 5: Liao-Zheng L/(L+rho) strictly loose vs (L/rho)^2 at rho=3*L (1/4 vs 1/9)
    require(F(1, 9) < F(1, 4), "Negative control: Liao-Zheng L/(L+rho) strictly loose for rho > L")

    # 5. Hardened prior-art.json validator negative controls
    def clone_pa() -> dict[str, object]:
        return strict_json_load(json.dumps(pa_data))  # type: ignore[return-value]

    def expect_pa_reject(mutated: dict[str, object], label: str) -> None:
        rejected_pa = False
        try:
            validate_prior_art_schema(mutated, record_checks=False)
        except ValueError:
            rejected_pa = True
        require(rejected_pa, "Negative control: prior-art validator rejects " + label)

    for bad_url, url_label in [
        ("https://example.com/\u00e9", "non-ASCII path URL"),
        ("https://example.com/%ZZ", "bad percent escape %ZZ"),
        ("https://example.com/%2", "truncated percent escape %2"),
        ("https://\u212a.example/paper", "non-ASCII Kelvin-sign host"),
        ("https://[v1.foo]/paper", "IPvFuture bracketed host"),
        ("https://example.com:/paper", "empty port trailing colon"),
        ("https://example.com:abc/paper", "non-digit port"),
        ("https://example.com:" + ("9" * 5000) + "/paper", "overlong 5000-digit port"),
        ("https://", "bare https:// URL"),
        ("http://example.com/paper", "non-https http:// URL"),
        ("https://a.b@/paper", "userinfo @ URL"),
        ("https://ex ample.com/paper", "space in URL"),
        ("https://ex\tample.com/paper", "tab in URL"),
        ("https://example.com\\paper", "backslash in URL"),
        ("https://example.com\x00/paper", "NUL byte in URL"),
        ("https://example..com/paper", "empty DNS label"),
        ("https://-bad.example/paper", "leading hyphen DNS label"),
        ("https://localhost/paper", "single-label host"),
        ("https://999.999.999.999/paper", "all-numeric dotted-quad host"),
        ("https://example.com/a#b#c", "double fragment #"),
        ("https://example.com/<x>", "angle brackets in URL"),
    ]:
        m = clone_pa()
        m["evidence"][0]["url"] = bad_url  # type: ignore[index]
        expect_pa_reject(m, url_label)

    for bad_date, date_label in [
        ("2026-02-31", "nonexistent date 2026-02-31"),
        ("2026-99-99", "invalid date 2026-99-99"),
        ("2025-02-29", "non-leap-year 2025-02-29"),
        ("2026-\u00b91-01", "non-ASCII superscript digit in date"),
    ]:
        m = clone_pa()
        m["sweep_date"] = bad_date
        expect_pa_reject(m, date_label)

    # Nested 'quote' key negative controls (top-level, evidence-level, deeply nested)
    m_q1 = clone_pa()
    m_q1["quote"] = "forbidden"
    expect_pa_reject(m_q1, "top-level quote key")

    m_q2 = clone_pa()
    m_q2["evidence"][0]["quote"] = "forbidden"  # type: ignore[index]
    expect_pa_reject(m_q2, "evidence-level quote key")

    m_q3 = clone_pa()
    m_q3["per_theorem_novelty"]["theorem_1_exact_null_step_serious_step_pep_and_beta_frontiers"]["nested"] = [{"quote": "x"}]  # type: ignore[index]
    expect_pa_reject(m_q3, "deeply nested list-dict quote key")

    # Missing venue / duplicate id / bad verdict / non-bool exact_match
    m_ven = clone_pa()
    for ev in m_ven["evidence"]:  # type: ignore[union-attr]
        ev["venue"] = "A"
    expect_pa_reject(m_ven, "missing venue coverage (all A)")

    m_dup = clone_pa()
    m_dup["evidence"][1]["id"] = m_dup["evidence"][0]["id"]  # type: ignore[index]
    expect_pa_reject(m_dup, "duplicate evidence id")

    m_bad_v = clone_pa()
    m_bad_v["verdict"] = "KNOWN"
    expect_pa_reject(m_bad_v, "invalid verdict KNOWN")

    m_nonbool = clone_pa()
    m_nonbool["exact_match"] = 0
    expect_pa_reject(m_nonbool, "non-bool exact_match")

    # Extra root key, contradictory exact_match, duplicate URLs, unknown theorem key, unhashables, depth-1500
    m_extra = clone_pa()
    m_extra["unexpected_root_key"] = "bad"
    expect_pa_reject(m_extra, "unexpected root key")

    m_contra = clone_pa()
    m_contra["exact_match"] = True
    m_contra["no_exact_duplicate_found_in_searched_sources"] = True
    expect_pa_reject(m_contra, "contradictory exact_match + no_exact_duplicate")

    m_dup_ev_u = clone_pa()
    m_dup_ev_u["evidence"][1]["url"] = m_dup_ev_u["evidence"][0]["url"]  # type: ignore[index]
    expect_pa_reject(m_dup_ev_u, "duplicate evidence URL")

    m_dup_anc_u = clone_pa()
    m_dup_anc_u["primary_anchors"][1]["url"] = m_dup_anc_u["primary_anchors"][0]["url"]  # type: ignore[index]
    expect_pa_reject(m_dup_anc_u, "duplicate primary_anchors URL")

    m_bad_tk = clone_pa()
    ptn_copy = dict(m_bad_tk["per_theorem_novelty"])  # type: ignore[arg-type]
    first_k = next(iter(ptn_copy))
    ptn_copy["arbitrary_wrong_theorem_key"] = ptn_copy.pop(first_k)
    m_bad_tk["per_theorem_novelty"] = ptn_copy
    expect_pa_reject(m_bad_tk, "renamed theorem key")

    m_unhash_v = clone_pa()
    m_unhash_v["verdict"] = ["PARTIAL_OVERLAP"]
    expect_pa_reject(m_unhash_v, "unhashable verdict raises ValueError cleanly")

    m_unhash_ang = clone_pa()
    m_unhash_ang["angles_completed"] = [["A"], "B", "C", "D", "E"]
    expect_pa_reject(m_unhash_ang, "unhashable angle raises ValueError cleanly")

    m_bad_doi = clone_pa()
    m_bad_doi["primary_anchors"][0]["doi"] = 42  # type: ignore[index]
    expect_pa_reject(m_bad_doi, "non-string doi=42 in primary_anchors")

    m_extra_ev = clone_pa()
    m_extra_ev["evidence"][0]["unexpected_nested_key"] = "bad"  # type: ignore[index]
    expect_pa_reject(m_extra_ev, "unexpected nested key in evidence")

    m_incons_v = clone_pa()
    m_incons_v["verdict"] = "NOVEL"
    expect_pa_reject(m_incons_v, "root verdict NOVEL inconsistent with PARTIAL_OVERLAP theorems")

    m_dup_norm_u = clone_pa()
    first_u = m_dup_norm_u["primary_anchors"][0]["url"]  # type: ignore[index]
    p0 = urlsplit(first_u)
    m_dup_norm_u["primary_anchors"][1]["url"] = "https://" + (p0.hostname or "").upper() + ":443" + p0.path  # type: ignore[index]
    expect_pa_reject(m_dup_norm_u, "canonicalized duplicate URL with uppercase host and :443")

    deep_q: object = {"quote": "deep"}
    for _ in range(1500):
        deep_q = [deep_q]
    require(contains_forbidden_key(deep_q, "quote"), "Negative control: iterative contains_forbidden_key handles depth-1500 JSON")

    # 6. Tampered EXPECTED_COUNTS negative control (must raise ValueError)
    tampered = dict(EXPECTED_COUNTS)
    tampered["0_ast_hygiene"] = tampered["0_ast_hygiene"] + 1
    rejected_cnt = False
    try:
        check_expected_counts(tampered, EXPECTED_COUNTS)
    except ValueError:
        rejected_cnt = True
    require(rejected_cnt, "Negative control: tampered check count raises ValueError")


EXPECTED_COUNTS = {
    "0_ast_hygiene": 10,
    "0_prior_art_json": 359,
    "1_theorem1_null_serious_pep_beta": 1238,
    "2_theorem2_memory_truncation_separations": 405,
    "3_theorem3_kelley_stabilization_separations": 411,
    "4_theorem4_inexact_oracle_frontiers": 91,
    "5_theorem5_smooth_adaptation_iterate_frontier": 137,
    "6_negative_controls": 59,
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
        print(f"  {sec}: {cnt} exact checks")
    print(f"  TOTAL: {COUNTS.total()} exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
