#!/usr/bin/env python3
"""Exact zero-float rational, LDL^T, parabolic-envelope, and interval-bracketed
verifier for exact PEP frontiers, (L_0, L_1)-smoothness phase transitions,
clipping-threshold bifurcations, non-monotonicity ceilings, and bidirectional
separations for Clipped GD, Normalized GD, and SignGD (Theorems 1-5).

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
# Exact Fail-Closed Rational and Outward-Rounded Interval Arithmetic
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


def ceil_f(q: Fraction) -> int:
    fq = to_f(q)
    num = fq.numerator
    den = fq.denominator
    return -((-num) // den)


def ceil_pow2_f(q: Fraction, bits: int = 32) -> Fraction:
    """Outward-rounded exact rational upper bound >= q with denominator dividing 2^bits."""
    scale = 1 << bits
    up = ceil_f(to_f(q) * F(scale))
    res = Fraction(up, scale)
    if res < q:
        raise ValueError("ceil_pow2_f postcondition failed")
    return res


def isqrt_int(n: int) -> int:
    """Exact integer square root floor(sqrt(n)) via pure-int Newton iteration."""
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


def exp_bracket_f(u: Fraction, terms: int = 30) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) bracketing exp(u) for u >= 0."""
    fu = to_f(u)
    if fu < 0:
        # exp(-v) = 1 / exp(v)
        lo_p, hi_p = exp_bracket_f(-fu, terms)
        return (div_f(F(1), hi_p), div_f(F(1), lo_p))
    if fu == 0:
        return (F(1), F(1))
    # Require terms > fu + 2 so geometric tail ratio r = fu / (terms + 1) < 1
    n_terms = terms
    while F(n_terms) <= fu + F(2):
        n_terms += 10
    acc = F(0)
    term = F(1)
    for k in range(n_terms):
        acc = acc + term
        term = div_f(term * fu, F(k + 1))
    # Remaining tail <= term / (1 - fu / (n_terms + 1))
    ratio = div_f(fu, F(n_terms + 1))
    tail_ub = div_f(term, F(1) - ratio)
    return (acc, acc + tail_ub)


def phi_bracket_f(u: Fraction, terms: int = 28) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) bracketing phi(u) = (exp(u) - 1 - u)/u^2 = sum_{j>=0} u^j/(j+2)! for u >= 0."""
    fu = to_f(u)
    if fu < 0:
        raise ValueError("phi_bracket_f requires u >= 0")
    if fu == 0:
        return (F(1, 2), F(1, 2))
    n_terms = terms
    while F(n_terms + 3) <= fu + F(2):
        n_terms += 10
    acc = F(0)
    term = F(1, 2)
    for j in range(n_terms):
        acc = acc + term
        term = div_f(term * fu, F(j + 3))
    ratio = div_f(fu, F(n_terms + 3))
    tail_ub = div_f(term, F(1) - ratio)
    return (acc, acc + tail_ub)


def ln1p_bracket_f(v: Fraction, terms: int = 40) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) bracketing ln(1 + v) for v > 0 via
    ln(1 + v) = 2 * sum_{j>=0} w^{2j+1} / (2j + 1) with w = v / (v + 2) in (0, 1).
    """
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
    # Remaining tail <= 2 * w^{2*terms+1} / ((2*terms + 1) * (1 - w^2))
    tail_ub = div_f(F(2) * wpow, F(2 * terms + 1) * (F(1) - w2))
    return (acc, acc + tail_ub)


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


def ldlt_certify_psd(M: list[list[Fraction]]) -> tuple[bool, list[list[Fraction]], list[Fraction]]:
    """Exact rational symmetric pivoted-free LDL^T factorization with zero-pivot handling.
    Returns (is_psd, L, D) where M == L diag(D) L^T and D_i >= 0 iff is_psd is True.
    """
    n = len(M)
    if n == 0:
        return (True, [], [])
    for i in range(n):
        if len(M[i]) != n:
            raise ValueError("Matrix must be square")
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                return (False, [], [])
    L = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    D = [F(0) for _ in range(n)]
    for j in range(n):
        s = F(0)
        for k in range(j):
            s = s + L[j][k] * L[j][k] * D[k]
        dj = M[j][j] - s
        if dj < 0:
            return (False, [], [])
        D[j] = dj
        for i in range(j + 1, n):
            s2 = F(0)
            for k in range(j):
                s2 = s2 + L[i][k] * L[j][k] * D[k]
            rem = M[i][j] - s2
            if dj == 0:
                if rem != 0:
                    return (False, [], [])
                L[i][j] = F(0)
            else:
                L[i][j] = div_f(rem, dj)
    # Independent reconstruction check M == L diag(D) L^T
    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != M[i][j]:
                return (False, [], [])
    return (True, L, D)


def sign_f(x: Fraction) -> Fraction:
    if x > 0:
        return F(1)
    if x < 0:
        return F(-1)
    return F(0)


def sign_vec_f(v: list[Fraction]) -> list[Fraction]:
    return [sign_f(x) for x in v]


def clip_scalar_f(val: Fraction, c: Fraction) -> Fraction:
    if val > c:
        return c
    if val < -c:
        return -c
    return val


# ============================================================================
# Section 0A: AST Self-Audit (Zero Float, Complex, Assert, /, **)
# ============================================================================

def verify_ast_hygiene() -> None:
    COUNTS.section("0_ast_hygiene")
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=src_path)

    div_nodes = 0
    pow_nodes = 0
    assert_nodes = 0
    float_consts = 0
    complex_consts = 0
    forbidden_calls = 0
    forbidden_imports = 0
    forbidden_call_names = {"float", "complex", "eval", "exec"}
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from_imports = {
        ("__future__", "annotations"),
        ("fractions", "Fraction"),
        ("urllib.parse", "urlsplit"),
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Div):
            div_nodes += 1
        elif isinstance(node, ast.Pow):
            pow_nodes += 1
        elif isinstance(node, ast.Assert):
            assert_nodes += 1
        elif isinstance(node, ast.Constant):
            if type(node.value) is float:
                float_consts += 1
            elif type(node.value) is complex:
                complex_consts += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_call_names:
                forbidden_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_call_names:
                forbidden_calls += 1
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_call_names:
                forbidden_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_imports:
                    forbidden_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module is None:
                forbidden_imports += 1
            else:
                for alias in node.names:
                    if (node.module, alias.name) not in allowed_from_imports:
                        forbidden_imports += 1

    require(div_nodes == 0, "AST zero ast.Div operators")
    require(pow_nodes == 0, "AST zero ast.Pow operators")
    require(assert_nodes == 0, "AST zero ast.Assert statements")
    require(float_consts == 0, "AST zero float constants")
    require(complex_consts == 0, "AST zero complex constants")
    require(forbidden_calls == 0, "AST zero forbidden calls or attributes (float/complex/eval/exec)")
    require(forbidden_imports == 0, "AST strict stdlib import allowlist satisfied")
    require(sys.version_info >= (3, 12), "Python 3.12+ runtime")


# ============================================================================
# Section 0B: Bulletproof prior-art.json Validator
# ============================================================================

_HEX_DIGITS = frozenset("0123456789ABCDEFabcdef")
_ASCII_DIGITS = frozenset("0123456789")
_HOST_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")
_FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')
EXPECTED_THEOREM_KEYS = frozenset({
    "Theorem_1_exact_1step_pep_clipping_bifurcation_and_period2",
    "Theorem_2_exact_L0L1_phase_transitions_and_bidirectional_separation",
    "Theorem_3_exact_signgd_trapping_rotation_threshold_and_collapse",
    "Theorem_4_exact_minimax_stochastic_bias_and_heavy_tail_separation",
    "Theorem_5_exact_multistep_ngd_ball_pep_and_clipgd_two_phase_frontier",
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
    # Check valid %XX escapes for every %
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
    # Reject empty or overlong port before calling int() (guards int_max_str_digits)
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
    if type(val) is not str or len(val) != 10:
        return False
    if not val.isascii():
        return False
    if val[4] != "-" or val[7] != "-":
        return False
    y_s, m_s, d_s = val[0:4], val[5:7], val[8:10]
    if not (all(c in _ASCII_DIGITS for c in y_s)
            and all(c in _ASCII_DIGITS for c in m_s)
            and all(c in _ASCII_DIGITS for c in d_s)):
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
    required_top = [
        "schema_version", "problem_id", "problem", "verdict", "exact_match",
        "step0_sweep_date", "angles_completed", "no_exact_duplicate_found_in_searched_sources",
        "venue_audit_log", "pedigree_verification", "primary_sources",
        "evidence", "theorem_novelty", "unresolved_gaps", "recall_caveat",
    ]
    for k in required_top:
        if k not in data:
            return (False, "Missing required top-level key: " + k)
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
    for req_venue in ("arxiv_api", "openalex_api", "semantic_scholar_api", "opencitations_api", "zenodo_api"):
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
    if type(ped) is not dict or len(ped) < 4:
        return (False, "pedigree_verification must have >= 4 anchors")
    seen_ped_anchors: set[str] = set()
    seen_ped_urls: set[str] = set()
    for pk, pv in ped.items():
        if type(pv) is not dict:
            return (False, "Invalid pedigree entry: " + str(pk))
        if not is_valid_iso_date(pv.get("verified_date")):
            return (False, "Invalid verified_date in pedigree: " + str(pk))
        purl = pv.get("url")
        if not is_valid_https_url(purl) or purl in seen_ped_urls:
            return (False, "Invalid or duplicate url in pedigree: " + str(pk))
        seen_ped_urls.add(purl)
        if type(pv.get("venue_tier")) is not str or len(pv["venue_tier"].strip()) < 5:
            return (False, "Invalid venue_tier in pedigree: " + str(pk))
        if "doi" in pv and (type(pv["doi"]) is not str or len(pv["doi"].strip()) < 5):
            return (False, "Invalid doi in pedigree: " + str(pk))
        if "arxiv_id" in pv and (type(pv["arxiv_id"]) is not str or len(pv["arxiv_id"].strip()) < 5):
            return (False, "Invalid arxiv_id in pedigree: " + str(pk))
        if "opencitations_count" in pv and (type(pv["opencitations_count"]) is not int or pv["opencitations_count"] < 0):
            return (False, "Invalid opencitations_count in pedigree: " + str(pk))
        anchor_id = pv.get("doi") or pv.get("arxiv_id") or purl
        if type(anchor_id) is not str or anchor_id.lower() in seen_ped_anchors:
            return (False, "Duplicate or invalid pedigree anchor: " + str(pk))
        seen_ped_anchors.add(anchor_id.lower())

    # primary_sources
    ps = data["primary_sources"]
    if type(ps) is not list or len(ps) < 10:
        return (False, "primary_sources must have >= 10 entries")
    seen_ps_keys: set[tuple[str, int]] = set()
    seen_ps_urls: set[str] = set()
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
        if "url" in src:
            surl = src["url"]
            if not is_valid_https_url(surl) or surl in seen_ps_urls:
                return (False, "primary_sources invalid or duplicate url at " + str(idx))
            seen_ps_urls.add(surl)
        if "doi" in src and (type(src["doi"]) is not str or len(src["doi"].strip()) < 5):
            return (False, "primary_sources invalid doi at " + str(idx))
        if "arxiv_id" in src and (type(src["arxiv_id"]) is not str or len(src["arxiv_id"].strip()) < 5):
            return (False, "primary_sources invalid arxiv_id at " + str(idx))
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
        if not is_valid_https_url(rurl) or rurl in seen_urls:
            return (False, "evidence invalid or duplicate url at " + str(idx))
        seen_urls.add(rurl)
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
    # Verify every URL in evidence and primary_sources individually
    for rec in data["evidence"]:
        require(is_valid_https_url(rec["url"]), "evidence URL valid: " + rec["id"])
    for src in data["primary_sources"]:
        if "url" in src:
            require(is_valid_https_url(src["url"]), "primary_source URL valid: " + src["title"][:30])
    return data


# ============================================================================
# Section 1: Theorem 1 — Exact 1-Step PEP, Clipping Bifurcation, Stabilization,
#                        and Period-2 Continuum for ClipGD and NGD
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_clipgd_ngd_1step_pep_period2")

    # 1(a). Exact Eq. (2.7) identity at strictly interior points Q_{mu,L} > 0
    # Phi(r) - ||x_0 - x^* - alpha*g_0||^2 == 2*alpha*Q_{mu,L}(x_0 - x^*, g_0) (note coefficient is 2*alpha, not 2*alpha/(L+mu))
    for mu_i, L_i, x0_i, g0_i, alpha_i in [
        (F(1), F(4), [F(1)], [F(2)], F(1)),
        (F(1), F(9), [F(2), F(1)], [F(5), F(4)], F(1, 3)),
    ]:
        D0_sq_i = dot_f(x0_i, x0_i)
        r_sq_i = dot_f(g0_i, g0_i)
        ip_i = dot_f(x0_i, g0_i)
        q_i = ip_i - div_f(r_sq_i, L_i + mu_i) - div_f(mu_i * L_i * D0_sq_i, L_i + mu_i)
        require(q_i > F(0), "Thm 1(a) interior point satisfies Q_{mu,L} > 0 strictly")
        phi_i = D0_sq_i - div_f(F(2) * alpha_i * (r_sq_i + mu_i * L_i * D0_sq_i), L_i + mu_i) + sq_f(alpha_i) * r_sq_i
        x1_i = [x0_i[k] - alpha_i * g0_i[k] for k in range(len(x0_i))]
        require(phi_i - dot_f(x1_i, x1_i) == F(2) * alpha_i * q_i, "Thm 1(a) exact Eq. (2.7) identity Phi(r) - ||x1||^2 == 2*alpha*Q_{mu,L}")

    # 1(a). Exact 2-point THG Gram residual and W_int identity
    # On v = [x_0 - x^*, g_0]^T, for fixed r = ||g_0|| and alpha > 0:
    # Phi(r) - ||x_0 - x^* - alpha*g_0||^2 - 2*alpha*Q_{mu,L} == 0 identically!
    # Also certify W_int(s) - ||x_1^NGD - x^*||^2 == (2*s/((L+mu)*r))*[(L+mu)*Q_{mu,L} + (r - sqrt(mu*L)*D0)^2] >= 0.
    pyth_triples = [
        (3, 4, 5),
        (5, 12, 13),
        (8, 15, 17),
        (7, 24, 25),
        (9, 40, 41),
    ]
    for a, b, c0 in pyth_triples:
        mu = F(a * a)
        L = F(b * b)
        # Note L + mu = c0^2, sqrt(mu*L) = a*b!
        require(L + mu == F(c0 * c0), "Pythagorean L + mu == c0^2")
        D0 = F(c0)
        # 2D exact witness: u0 = a, v0 = b => u0^2 + v0^2 = c0^2 = D0^2
        u0, v0 = F(a), F(b)
        g0 = [L * u0, mu * v0]
        r_gm = F(a * b) * D0  # sqrt(mu*L) * D0
        require(dot_f(g0, g0) == sq_f(r_gm), "Pythagorean 2D witness ||g0|| == sqrt(mu*L)*D0")
        # Verify THG co-coercivity exact equality Q_{mu,L} == 0
        ip = dot_f([u0, v0], g0)
        q_val = ip - div_f(dot_f(g0, g0), L + mu) - div_f(mu * L * sq_f(D0), L + mu)
        require(q_val == F(0), "Pythagorean 2D witness attains Q_{mu,L} == 0")

        # Verify NGD 1-step exact attainment of W_int(s) for multiple step sizes s
        for s_num in (1, 2, 3, 5):
            s = div_f(F(s_num) * F(a * b) * D0, F(c0 * c0))
            u1 = u0 - div_f(s * g0[0], r_gm)
            v1 = v0 - div_f(s * g0[1], r_gm)
            d1_sq = sq_f(u1) + sq_f(v1)
            w_int = sq_f(D0) - div_f(F(4 * a * b) * s * D0, L + mu) + sq_f(s)
            require(d1_sq == w_int, "Thm 1(a) NGD exact attainment ||x_1||^2 == W_int(s)")

        # Verify optimal NGD step s* = 2*sqrt(mu*L)/(L+mu)*D0 gives rho = (L-mu)/(L+mu)
        s_star = div_f(F(2 * a * b) * D0, L + mu)
        u1s = u0 - div_f(s_star * g0[0], r_gm)
        v1s = v0 - div_f(s_star * g0[1], r_gm)
        rho = div_f(L - mu, L + mu)
        require(u1s == -rho * u0 and v1s == rho * v0, "Thm 1(a) optimal NGD invariant-cone flip")
        require(sq_f(u1s) + sq_f(v1s) == sq_f(rho * D0), "Thm 1(a) optimal NGD attains ((L-mu)/(L+mu))^2 D0^2")

        # Verify exact contraction ceiling s_mon = 4*sqrt(mu*L)/(L+mu)*D0
        s_mon = div_f(F(4 * a * b) * D0, L + mu)
        w_at_mon = sq_f(D0) - div_f(F(4 * a * b) * s_mon * D0, L + mu) + sq_f(s_mon)
        require(w_at_mon == sq_f(D0), "Thm 1(a) exact non-contraction ceiling W_int(s_mon) == D0^2")
        # Contrast with 1D: s_mon < 2*D0 strictly (so 1D still strictly contracts!)
        require(s_mon < F(2) * D0, "Thm 1(a) 1D-vs-2D separation: s_mon < 2*D0")
        d1_1d = abs_f(D0 - s_mon)
        require(d1_1d < D0, "Thm 1(a) 1D strictly contracts at 2D non-contraction threshold")

    # Certify the Gram-matrix PSD form of (2.8): for any (x0, g0) satisfying Q_{mu,L} >= 0,
    # M_res(alpha) = [[alpha_c_11, alpha_c_12], [alpha_c_12, alpha_c_22]] is exact!
    # Also certify the exact 2x2 PSD matrix for unclipped GD contraction:
    # (1 - eta*mu)^2 ||x||^2 - ||x - eta*g||^2 - (2*eta/(L+mu))*((L+mu)<g,x> - ||g||^2 - mu*L||x||^2)
    # = eta*(2/(L+mu) - eta)*(||g||^2 - mu^2 ||x||^2) >= 0 when eta <= 2/(L+mu)!
    for mu, L in [(F(1), F(4)), (F(1), F(9)), (F(2), F(10)), (F(9), F(16))]:
        eta_opt = div_f(F(2), L + mu)
        for eta in [div_f(F(1), F(2) * L), div_f(F(1), L), eta_opt]:
            # Build 2x2 Gram matrix for: (1-eta*mu)^2 ||x||^2 - ||x - eta*g||^2 - (2*eta/(L+mu))*((L+mu)<x,g> - ||g||^2 - mu*L||x||^2)
            # Coeff of ||x||^2: (1-eta*mu)^2 - 1 + 2*eta*mu*L/(L+mu) = -2*eta*mu + eta^2*mu^2 + 2*eta*mu*L/(L+mu)
            # = eta*mu^2*(eta - 2/(L+mu))
            # Coeff of <x,g>: 2*eta - 2*eta = 0!
            # Coeff of ||g||^2: -eta^2 + 2*eta/(L+mu) = eta*(2/(L+mu) - eta)
            c_xx = sq_f(F(1) - eta * mu) - F(1) + div_f(F(2) * eta * mu * L, L + mu)
            c_xg = F(2) * eta - F(2) * eta
            c_gg = -sq_f(eta) + div_f(F(2) * eta, L + mu)
            require(c_xg == F(0), "Thm 1(b) exact cancellation of <x,g> in unclipped Gram identity")
            require(c_xx == -sq_f(mu) * c_gg, "Thm 1(b) unclipped residual equals c_gg*(||g||^2 - mu^2 ||x||^2)")
            require(c_gg >= F(0), "Thm 1(b) c_gg >= 0 for eta <= 2/(L+mu)")
            # Certify 2x2 PSD matrix for Q_{mu,L} residual at optimal step via LDL^T on [x - g/L, g - mu*x] basis
            # Directly certify M = [[c_gg*L^2, ...]] — even simpler: at eta = 2/(L+mu), c_gg == 0 and c_xx == 0!
            # And for M_quad = (1 - eta*mu)^2 * I - (I - eta*H)^2 on H = diag(L, mu):
            M_diag = [
                [sq_f(F(1) - eta * mu) - sq_f(F(1) - eta * L), F(0)],
                [F(0), F(0)],
            ]
            ok_psd, _, _ = ldlt_certify_psd(M_diag)
            require(ok_psd, "Thm 1(b) LDL^T PSD certification on diagonal spectrum")

    # 1(b). Exact 4-regime ClipGD PEP & exact quadratic penalty (2.5) at eta = 2/(L+mu)
    for a, b, c0 in [(3, 4, 5), (5, 12, 13), (7, 24, 25)]:
        mu, L, D0 = F(a * a), F(b * b), F(c0)
        eta_opt = div_f(F(2), L + mu)
        r_gm = F(a * b) * D0
        rho_sq_D0 = sq_f(div_f(L - mu, L + mu) * D0)
        # Check exact penalty (2.5) for c in (0, r_gm]
        for frac_c in (F(1, 4), F(1, 2), F(3, 4), F(1)):
            c = frac_c * r_gm
            w_int = sq_f(D0) - div_f(F(4 * a * b) * (eta_opt * c) * D0, L + mu) + sq_f(eta_opt * c)
            penalty = sq_f(eta_opt) * sq_f(r_gm - c)
            require(w_int - rho_sq_D0 == penalty, "Thm 1(b) exact quadratic clipping penalty (2.5)")
            if frac_c < F(1):
                require(w_int > rho_sq_D0, "Thm 1(b) strictly positive clipping penalty below r_gm")
            else:
                require(w_int == rho_sq_D0, "Thm 1(b) exact zero penalty at c == sqrt(mu*L)*D0")
        # Check c in (r_gm, L*D0): clipping active on [c, L*D0], yet zero worst-case penalty!
        c_mid = div_f(r_gm + L * D0, F(2))
        require(r_gm < c_mid and c_mid < L * D0, "Thm 1(b) c_mid strictly in (sqrt(mu*L)*D0, L*D0)")
        phi_mid = sq_f(D0) * (F(1) - div_f(F(2) * eta_opt * mu * L, L + mu)) + eta_opt * (eta_opt - div_f(F(2), L + mu)) * sq_f(c_mid)
        require(phi_mid == rho_sq_D0, "Thm 1(b) zero penalty at c_mid for eta = 2/(L+mu)")

        # Check bifurcation c*(eta) for sub-optimal eta < 2/(L+mu)
        eta_sub = div_f(F(1), L + mu)
        # P(c) = eta*c^2 - (4*a*b/(L+mu))*D0*c + mu*(2 - eta*mu)*D0^2
        def P_bif(c_val: Fraction) -> Fraction:
            return eta_sub * sq_f(c_val) - div_f(F(4 * a * b) * D0 * c_val, L + mu) + mu * (F(2) - eta_sub * mu) * sq_f(D0)

        require(P_bif(mu * D0) > F(0), "Thm 1(b) P(mu*D0) > 0")
        require(P_bif(r_gm) < F(0), "Thm 1(b) P(sqrt(mu*L)*D0) < 0")
        # Compute exact interval bracket for c*(eta_sub)
        disc_in = div_f(F(4) * mu * L, sq_f(L + mu)) - eta_sub * mu * (F(2) - eta_sub * mu)
        require(disc_in > F(0), "Thm 1(b) positive discriminant for c*(eta)")
        sd_lo, sd_hi = sqrt_bracket_f(disc_in, 80)
        c_star_lo = div_f(D0, eta_sub) * (div_f(F(2 * a * b), L + mu) - sd_hi)
        c_star_hi = div_f(D0, eta_sub) * (div_f(F(2 * a * b), L + mu) - sd_lo)
        require(mu * D0 < c_star_lo and c_star_hi < r_gm, "Thm 1(b) c*(eta) strictly in (mu*D0, sqrt(mu*L)*D0)")
        # Just below c*(eta): clipped-active (P > 0 => W_int > (1-eta*mu)^2 D0^2)
        c_below = div_f(mu * D0 + c_star_lo, F(2))
        require(P_bif(c_below) > F(0), "Thm 1(b) below c*(eta): clipped regime strictly dominates")
        # 1D ClipGD formula (2.5b) strictly smaller than 2D W_int(eta*c) when c < c*(eta)
        val_1d_below = max(
            sq_f(D0 - eta_sub * min(c_below, mu * D0)),
            sq_f(D0 - eta_sub * min(c_below, L * D0)),
        )
        w_int_below = sq_f(D0) - div_f(F(4 * a * b) * (eta_sub * c_below) * D0, L + mu) + sq_f(eta_sub * c_below)
        require(val_1d_below == sq_f(D0 - eta_sub * mu * D0), "Thm 1(b) 1D ClipGD exact formula (2.5b)")
        require(val_1d_below < w_int_below, "Thm 1(b) 1D ClipGD strictly smaller than 2D W_int below c*(eta)")
        # Just above c*(eta): unclipped worst-case dominates (P < 0 => W_int < (1-eta*mu)^2 D0^2)
        c_above = div_f(c_star_hi + r_gm, F(2))
        require(P_bif(c_above) < F(0), "Thm 1(b) above c*(eta): unclipped regime dominates")

    # 1(b) mu = 0 check
    for L_z in (F(2), F(5)):
        D0_z = F(3)
        eta_over = div_f(F(3), L_z)
        for c_z in (F(1), L_z * D0_z, F(2) * L_z * D0_z):
            eff_c = c_z if c_z < L_z * D0_z else L_z * D0_z
            expected_z = sq_f(D0_z) + eta_over * (eta_over - div_f(F(2), L_z)) * sq_f(eff_c)
            # Attained on 1D/2D quadratic at r = eff_c
            x_w = div_f(eff_c, L_z)
            # Extend to norm D0_z via zero-curvature second coordinate
            d1_sq_w = sq_f(x_w - eta_over * eff_c) + (sq_f(D0_z) - sq_f(x_w))
            require(d1_sq_w == expected_z, "Thm 1(b) mu=0 exact attainment")

    # 1(c). Exact over-stepped stabilization threshold c_stab(eta) for BOTH branches
    for a, b, c0 in [(3, 4, 5), (5, 12, 13)]:
        mu, L, D0 = F(a * a), F(b * b), F(c0)
        r_gm = F(a * b) * D0
        # Branch 1: 2/L < eta <= 4/(L+mu)
        eta_b1 = div_f(F(3), L)  # Check if <= 4/(L+mu)
        if eta_b1 > div_f(F(4), L + mu):
            eta_b1 = div_f(div_f(F(2), L) + div_f(F(4), L + mu), F(2))
        require(div_f(F(2), L) < eta_b1 and eta_b1 <= div_f(F(4), L + mu), "Thm 1(c) eta_b1 in Branch 1")
        require(sq_f(F(1) - eta_b1 * L) > F(1), "Thm 1(c) unclipped GD expands at eta_b1")
        c_stab_sq = sq_f(D0) * div_f(F(2) * mu * L, eta_b1 * (L + mu) - F(2))
        cs_lo, cs_hi = sqrt_bracket_f(c_stab_sq, 80)
        c_ok = div_f(r_gm + cs_lo, F(2))
        c_bad = div_f(cs_hi + L * D0, F(2))
        phi_ok = sq_f(D0) * (F(1) - div_f(F(2) * eta_b1 * mu * L, L + mu)) + eta_b1 * (eta_b1 - div_f(F(2), L + mu)) * sq_f(c_ok)
        phi_bad = sq_f(D0) * (F(1) - div_f(F(2) * eta_b1 * mu * L, L + mu)) + eta_b1 * (eta_b1 - div_f(F(2), L + mu)) * sq_f(c_bad)
        require(phi_ok < sq_f(D0) and sq_f(F(1) - eta_b1 * mu) < F(1), "Thm 1(c) Branch 1 strict contraction below c_stab")
        require(phi_bad > sq_f(D0), "Thm 1(c) Branch 1 strict expansion above c_stab")

        # Branch 2: eta > 4/(L+mu), including extreme eta = 5/mu > 2/mu!
        for eta_b2 in [div_f(F(6), L + mu), div_f(F(5), mu)]:
            require(eta_b2 > div_f(F(4), L + mu), "Thm 1(c) eta_b2 in Branch 2")
            c_stab2 = div_f(F(4 * a * b) * D0, eta_b2 * (L + mu))
            require(c_stab2 < r_gm, "Thm 1(c) Branch 2 c_stab < sqrt(mu*L)*D0")
            c_ok2 = div_f(F(3) * c_stab2, F(4))
            c_bad2 = div_f(F(5) * c_stab2, F(4))
            w_ok2 = sq_f(D0) - div_f(F(4 * a * b) * (eta_b2 * c_ok2) * D0, L + mu) + sq_f(eta_b2 * c_ok2)
            w_bad2 = sq_f(D0) - div_f(F(4 * a * b) * (eta_b2 * c_bad2) * D0, L + mu) + sq_f(eta_b2 * c_bad2)
            require(w_ok2 < sq_f(D0), "Thm 1(c) Branch 2 strict contraction below c_stab")
            require(w_bad2 > sq_f(D0), "Thm 1(c) Branch 2 strict expansion above c_stab")
            if eta_b2 >= div_f(F(2), mu):
                require(c_stab2 < mu * D0, "Thm 1(c) for eta >= 2/mu, c_stab < mu*D0 automatically")

    # 1(d). Exact period-2 continuum and exact zero-convergence set eta*c*Z
    for L_p, eta_p, c_p in [(F(2), F(3, 2), F(4)), (F(5), F(1), F(3)), (F(4), F(7, 4), F(2))]:
        require(eta_p > div_f(F(2), L_p), "Thm 1(d) over-stepped eta > 2/L")
        band_lo = div_f(c_p, L_p)
        band_hi = eta_p * c_p - div_f(c_p, L_p)
        require(band_lo < band_hi, "Thm 1(d) nonempty period-2 band (c/L, eta*c - c/L)")

        def T_clip(x: Fraction) -> Fraction:
            g = L_p * x
            if abs_f(g) <= c_p:
                return x - eta_p * g
            return x - eta_p * c_p * sign_f(g)

        # Closed period-2 endpoints +/- c/L and -/+ (eta*c - c/L) map to one another
        ep_lo_1 = T_clip(band_lo)
        ep_lo_2 = T_clip(ep_lo_1)
        require(ep_lo_1 == -band_hi and ep_lo_2 == band_lo, "Thm 1(d) closed endpoint c/L <-> -(eta*c - c/L) is exact period-2")
        ep_hi_1 = T_clip(band_hi)
        ep_hi_2 = T_clip(ep_hi_1)
        require(ep_hi_1 == -band_lo and ep_hi_2 == band_hi, "Thm 1(d) closed endpoint eta*c - c/L <-> -c/L is exact period-2")
        # Every interior point in (c/L, eta*c - c/L) is exact period-2
        for w in (F(1, 5), F(1, 2), F(4, 5)):
            x0 = band_lo + w * (band_hi - band_lo)
            x1 = T_clip(x0)
            x2 = T_clip(x1)
            require(x1 != x0 and x2 == x0, "Thm 1(d) exact period-2 orbit in (c/L, eta*c - c/L)")
        # Points in eta*c*Z terminate in exact |k| steps
        for k_int in (1, 2, 3, 5):
            xk = F(k_int) * eta_p * c_p
            for _ in range(k_int):
                xk = T_clip(xk)
            require(xk == F(0), "Thm 1(d) exact termination from k*eta*c in k steps")
        # Forward invariance of [-band_hi, band_hi] and non-convergence off eta*c*Z
        for x_init in [div_f(band_lo, F(3)), div_f(band_lo + band_hi, F(2)), band_hi + div_f(band_lo, F(2))]:
            x = x_init
            for _ in range(12):
                x = T_clip(x)
            require(abs_f(x) <= band_hi and x != F(0), "Thm 1(d) trapped nonzero inside [-band_hi, band_hi]")


# ============================================================================
# Section 2: Theorem 2 — Exact (L_0, L_1)-Smoothness Phase Transitions &
#                        Bidirectional Separations (ClipGD vs GD)
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_L0L1_phase_transitions_and_separations")

    # 2(a). Exact 1D convex (L_0, L_1) monotonicity bifurcation eta <= (2/(L_1*c))*ln(1 + L_1*c/L_0)
    # on f_ext(x) = (L_0 / L_1^2) * (exp(L_1*|x|) - L_1*|x| - 1)
    def f_ext_bracket(x: Fraction, L0: Fraction, L1: Fraction) -> tuple[Fraction, Fraction]:
        ax = abs_f(x)
        u = L1 * ax
        elo, ehi = exp_bracket_f(u, 32)
        pref = div_f(L0, sq_f(L1))
        return (pref * (elo - u - F(1)), pref * (ehi - u - F(1)))

    for L0, L1, c in [(F(1), F(1), F(1)), (F(1), F(2), F(3)), (F(2), F(3), F(4)), (F(3), F(1), F(2))]:
        v = div_f(L1 * c, L0)
        ln_lo, ln_hi = ln1p_bracket_f(v, 45)
        eta_crit_lo = div_f(F(2) * ln_lo, L1 * c)
        eta_crit_hi = div_f(F(2) * ln_hi, L1 * c)
        require(eta_crit_lo < eta_crit_hi, "Thm 2(a) valid rational bracket for eta_crit^1D")
        # Also verify eta_crit^1D < 2/L_0 strictly (since ln(1+v)/v < 1 for v > 0)
        require(eta_crit_hi < div_f(F(2), L0), "Thm 2(a) eta_crit^1D < 2/L_0 strictly")

        # At x0 = (1/L1)*ln(1 + L1*c/L0), f_ext'(x0) == c!
        # Take eta_below = (99/100)*eta_crit_lo and eta_above = (101/100)*eta_crit_hi
        eta_below = F(99, 100) * eta_crit_lo
        eta_above = F(101, 100) * eta_crit_hi
        x0_lo = div_f(ln_lo, L1)
        x0_hi = div_f(ln_hi, L1)
        # Since x1 = x0 - eta*c:
        # For eta_below: eta_below * c < 2 * x0_lo => |x1| = |x0 - eta_below*c| < x0
        step_below = eta_below * c
        require(step_below < F(2) * x0_lo, "Thm 2(a) below eta_crit: step < 2*x0 => strict descent")
        # Certify f_ext(x0_lo - step_below) < f_ext(x0_lo) via interval brackets
        # Wait: at x0 in [x0_lo, x0_hi], |x0 - step_below| <= max(x0_hi - step_below, step_below - x0_lo) < x0_lo!
        max_abs_x1_below = max(x0_hi - step_below, step_below - x0_lo)
        require(max_abs_x1_below < x0_lo, "Thm 2(a) below eta_crit: |x1| < x0_lo strictly")
        f1_b_lo, f1_b_hi = f_ext_bracket(max_abs_x1_below, L0, L1)
        f0_lo, f0_hi = f_ext_bracket(x0_lo, L0, L1)
        require(f1_b_hi < f0_lo, "Thm 2(a) below eta_crit: certified f_ext(x1) < f_ext(x0)")

        # For eta_above: step_above = eta_above * c > 2 * x0_hi => |x1| = step_above - x0 > x0_hi >= x0!
        step_above = eta_above * c
        min_abs_x1_above = step_above - x0_hi
        require(min_abs_x1_above > x0_hi, "Thm 2(a) above eta_crit: |x1| > x0_hi strictly")
        f1_a_lo, f1_a_hi = f_ext_bracket(min_abs_x1_above, L0, L1)
        f0_hi_lo, f0_hi_hi = f_ext_bracket(x0_hi, L0, L1)
        require(f1_a_lo > f0_hi_hi, "Thm 2(a) above eta_crit: certified f_ext(x1) > f_ext(x0) overshoot!")

        # Check monotonicity of psi(u) = ln(1+u)/u across g0 = c/2 vs g0 = c
        v_half = div_f(v, F(2))
        lnh_lo, lnh_hi = ln1p_bracket_f(v_half, 45)
        require(div_f(lnh_lo, v_half) > div_f(ln_hi, v), "Thm 2(a) ln(1+u)/u strictly decreasing")

    # 2(b). Sharp Hilbert-space Gronwall descent certificate (L_0 + L_1*c)*eta*phi(L_1*eta*c) < 1
    for L0, L1, c in [(F(1), F(2), F(1, 2)), (F(1), F(1), F(1)), (F(2), F(3), F(1)), (F(3), F(4), F(1, 2))]:
        eta = div_f(F(1), L0 + L1 * c)
        u = L1 * eta * c
        require(u < F(1), "Thm 2(b) u = L1*eta*c < 1 at eta = 1/(L0 + L1*c)")
        p_lo, p_hi = phi_bracket_f(u, 28)
        prod_hi = (L0 + L1 * c) * eta * p_hi
        require(prod_hi < F(3, 4), "Thm 2(b) (L0+L1*c)*eta*phi(u) < 3/4 < 1 strictly")
        delta_lo = F(1) - prod_hi
        require(delta_lo > F(1, 4), "Thm 2(b) descent margin delta > 1/4")

    # 2(c.1). Exact quartic (L_0, L_1)-smoothness factorization (3.5) and doubly-exponential GD explosion (3.6)
    for L0, L1 in [(F(1), F(2)), (F(2), F(1)), (F(3), F(4)), (F(5), F(2))]:
        coeff = div_f(L0 * sq_f(L1), F(16))
        for x_val in (F(0), div_f(F(1), L1), div_f(F(2), L1), div_f(F(3), L1), F(-5), F(10)):
            fp = F(4) * coeff * pow_int_f(x_val, 3)
            fpp = F(12) * coeff * sq_f(x_val)
            slack = L0 + L1 * abs_f(fp) - fpp
            t = L1 * abs_f(x_val)
            factored = div_f(L0, F(4)) * sq_f(t - F(2)) * (t + F(1))
            require(slack == factored and slack >= F(0), "Thm 2(c) exact quartic (L0,L1) factorization (3.5)")
            if t == F(2):
                require(slack == F(0), "Thm 2(c) exact equality at |x| == 2/L1")

    # Certify doubly-exponential GD divergence on f_4(x) = (1/4) x^4 (L0=1, L1=2) for arbitrary fixed eta > 0
    for eta_gd in (F(1, 100), F(1, 4), F(1), F(3)):
        # Pick integer x0 with x0^2 >= 3 / eta_gd (since L0*L1^2/4 = 1, 12/(eta*L0*L1^2) = 3/eta)
        rhs = div_f(F(3), eta_gd)
        x0_int = isqrt_int(ceil_f(rhs)) + 1
        x = F(x0_int)
        x0_ref = x
        require(eta_gd * sq_f(x0_ref) >= F(3), "Thm 2(c) GD explosion init eta*x0^2 >= 3")
        p3 = 1
        for k in range(5):
            # Lower bound 2^((3^k - 1)//2) * x0_ref
            exp2 = (p3 - 1) // 2
            lb = F(1 << exp2) * x0_ref
            require(abs_f(x) >= lb, "Thm 2(c) doubly-exponential GD bound |x_k| >= 2^((3^k-1)/2)*|x_0|")
            x = x - eta_gd * pow_int_f(x, 3)
            p3 = p3 * 3

    # Contrast: ClipGD on the exact same f_4(x) = (1/4) x^4 (L0=1, L1=2) from x0 = 10 with eta = 1/2, c = 1/2
    L0_q, L1_q = F(1), F(2)
    eta_q, c_q = F(1, 2), F(1, 2)
    _, phi_q_hi = phi_bracket_f(L1_q * eta_q * c_q, 28)
    delta_q_lo = F(1) - (L0_q + L1_q * c_q) * eta_q * phi_q_hi
    require(delta_q_lo > F(0), "Thm 2(c) ClipGD Gronwall condition holds on f_4")
    xq = F(10)
    f_prev = div_f(pow_int_f(xq, 4), F(4))
    min_stat = None
    for k in range(42):
        gq = pow_int_f(xq, 3)
        stat_k = min(sq_f(gq), c_q * abs_f(gq))
        if min_stat is None or stat_k < min_stat:
            min_stat = stat_k
        step_q = eta_q * clip_scalar_f(gq, c_q)
        xq = xq - step_q
        f_cur = div_f(pow_int_f(xq, 4), F(4))
        require(f_cur <= f_prev - delta_q_lo * eta_q * stat_k, "Thm 2(b-c) certified per-step Gronwall decrease on f_4")
        f_prev = f_cur
    require(abs_f(xq) < F(1, 2), "Thm 2(c) ClipGD strictly contracts into |x| < 1/2 from x0=10 on f_4")
    require(min_stat <= div_f(div_f(pow_int_f(F(10), 4), F(4)), delta_q_lo * eta_q * F(42)), "Thm 2(b) O(1/T) stationarity rate certified")

    # 2(c.2). Exact linear warmup penalty K_unclip on f(x) = (L/2) x^2
    for L_w, c_w, D0_w in [(F(2), F(1), F(10)), (F(5), F(2), F(7)), (F(3), F(1, 2), F(4))]:
        eta_w = div_f(F(1), L_w)
        k_req = ceil_f(div_f(D0_w - div_f(c_w, L_w), eta_w * c_w))
        xw = D0_w
        for step_idx in range(k_req):
            require(abs_f(xw) > div_f(c_w, L_w), "Thm 2(c.2) still clipped before K_unclip")
            gw = L_w * xw
            xw = xw - eta_w * clip_scalar_f(gw, c_w)
        require(abs_f(xw) <= div_f(c_w, L_w), "Thm 2(c.2) enters unclipped ball at exact step K_unclip")
        # Next step terminates at exact 0 (whereas unclipped GD terminated at step 1)
        xw_next = xw - eta_w * (L_w * xw)
        require(xw_next == F(0), "Thm 2(c.2) unclipped step hits exact 0")


# ============================================================================
# Section 3: Theorem 3 — Exact SignGD Trapping Radii, Axis-Aligned Speedup,
#                        Universal d-Dim Distance Non-Descent Threshold, and
#                        Theta(d*kappa) Descent Collapse
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_signgd_trapping_rotation_and_collapse")

    # 3(a). Exact 1-step smoothness equality (4.1) and all-time period-2 trapping radii (4.2)
    for d, lams in [(2, [F(1), F(5)]), (3, [F(1), F(3), F(9)]), (4, [F(2), F(4), F(6), F(8)])]:
        L_max = max(lams)
        eta = F(1)
        # Check exact equality in (4.1) on isotropic (L_max/2)||x||^2 for all support sizes m = 1..d
        for m in range(1, d + 1):
            x_iso = [F(3) if i < m else F(0) for i in range(d)]
            g_iso = [L_max * xi for xi in x_iso]
            s_iso = sign_vec_f(g_iso)
            x1_iso = [x_iso[i] - eta * s_iso[i] for i in range(d)]
            f0_iso = div_f(L_max * dot_f(x_iso, x_iso), F(2))
            f1_iso = div_f(L_max * dot_f(x1_iso, x1_iso), F(2))
            g1_norm = sum(abs_f(gi) for gi in g_iso)
            require(f1_iso - f0_iso == -eta * g1_norm + div_f(L_max * F(m) * sq_f(eta), F(2)), "Thm 3(a) exact equality in (4.1)")

        # Check period-2 trapping radii approaching (eta, sqrt(d)*eta, tr(H)*eta^2/2)
        eps = F(1, 1000)
        x_t = [eta - eps for _ in range(d)]
        x_t1 = [x_t[i] - eta * sign_f(lams[i] * x_t[i]) for i in range(d)]
        x_t2 = [x_t1[i] - eta * sign_f(lams[i] * x_t1[i]) for i in range(d)]
        require(x_t1 == [-eps for _ in range(d)] and x_t2 == x_t, "Thm 3(a) exact period-2 orbit near trapping ceiling")
        f_t0 = div_f(sum(lams[i] * sq_f(x_t[i]) for i in range(d)), F(2))
        tr_H = sum(lams)
        require(f_t0 == div_f(tr_H * sq_f(eta - eps), F(2)), "Thm 3(a) exact trapping objective value")

    # 3(b). Axis-aligned speedup of SignGD over GD and 1-step separation over NGD
    for d in (2, 4, 8):
        for kap in (F(5), F(20), F(100)):
            mu, L, R = F(1), kap, F(3)
            lams = [L] + [mu] * (d - 1)
            x0 = [R] * d
            g0 = [lams[i] * x0[i] for i in range(d)]
            # SignGD at eta = R hits exact 0 in 1 step!
            x1_sign = [x0[i] - R * sign_f(g0[i]) for i in range(d)]
            require(x1_sign == [F(0)] * d, "Thm 3(b) SignGD 1-step exact termination from R*1_d")
            # NGD optimal 1-step lower bound (4.3)
            min_ngd_sq = dot_f(x0, x0) - div_f(sq_f(dot_f(x0, g0)), dot_f(g0, g0))
            expected_ngd = sq_f(R) * div_f(F(d - 1) * sq_f(kap - F(1)), sq_f(kap) + F(d - 1))
            require(min_ngd_sq == expected_ngd, "Thm 3(b) exact NGD 1-step lower bound (4.3)")
            # GD at optimal step 2/(L+mu) after k=5 steps still has slow coordinates ((kap-1)/(kap+1))^5 * R
            eta_gd = div_f(F(2), L + mu)
            x_gd_slow = pow_int_f(F(1) - eta_gd * mu, 5) * R
            require(x_gd_slow == pow_int_f(div_f(kap - F(1), kap + F(1)), 5) * R, "Thm 3(b) exact GD slow-coordinate decay")

    # 3(c). Exact universal d-dimensional SignGD distance non-descent threshold kappa_crit(d) = (sqrt(d)+1)/(sqrt(d)-1)
    # Test pure-rational rank-one witnesses for perfect squares d = m^2 (m = 2, 3, 4, 5)
    for m in (2, 3, 4, 5):
        d = m * m
        kap_crit = div_f(F(m + 1), F(m - 1))
        # Build p_un = (m+1, 1, ..., 1), ||p_un||^2 = 2*m*(m+1)
        p_un = [F(m + 1)] + [F(1)] * (d - 1)
        p_norm_sq = F(2 * m * (m + 1))
        require(dot_f(p_un, p_un) == p_norm_sq, "Thm 3(c) rational rank-1 vector norm")

        # (i) Strictly above threshold: kappa = kap_crit + 1/5 => <x0, sign(H x0)> < 0!
        mu = F(1)
        L = kap_crit + F(1, 5)
        # H = mu*I + (L-mu)*(p_un p_un^T)/p_norm_sq; A = H^{-1} = (1/mu)*I - (1/mu - 1/L)*(p_un p_un^T)/p_norm_sq
        diff_inv = div_f(F(1), mu) - div_f(F(1), L)
        H = [
            [(mu if i == j else F(0)) + div_f((L - mu) * p_un[i] * p_un[j], p_norm_sq) for j in range(d)]
            for i in range(d)
        ]
        A = [
            [(div_f(F(1), mu) if i == j else F(0)) - div_f(diff_inv * p_un[i] * p_un[j], p_norm_sq) for j in range(d)]
            for i in range(d)
        ]
        # Verify H*A == I, H - mu*I >= 0, L*I - H >= 0 via LDL^T!
        for i in range(d):
            row_ha = mat_vec_f(H, A[i])
            require(row_ha[i] == F(1) and all(row_ha[j] == F(0) for j in range(d) if j != i), "Thm 3(c) exact H*A == I")
        H_lo = [[H[i][j] - (mu if i == j else F(0)) for j in range(d)] for i in range(d)]
        H_hi = [[(L if i == j else F(0)) - H[i][j] for j in range(d)] for i in range(d)]
        ok_lo, _, _ = ldlt_certify_psd(H_lo)
        ok_hi, _, _ = ldlt_certify_psd(H_hi)
        require(ok_lo and ok_hi, "Thm 3(c) LDL^T certifies mu*I <= H <= L*I")

        # Verify formula (4.5): e1^T A 1 = ((m-1)/(2*L))*(kap_crit - L) < 0
        ones = [F(1)] * d
        A_ones = mat_vec_f(A, ones)
        expected_e1 = div_f(F(m - 1), F(2) * L) * (kap_crit - L)
        require(A_ones[0] == expected_e1 and A_ones[0] < F(0), "Thm 3(c) exact formula (4.5) < 0")

        # Construct explicit g0 = e1 + eps * sum_{j>=2} e_j with <x0, sign(g0)> < 0
        eps = F(1, 100 * d)
        g0 = [F(1)] + [eps] * (d - 1)
        x0 = mat_vec_f(A, g0)
        require(mat_vec_f(H, x0) == g0, "Thm 3(c) exact H*x0 == g0")
        s0 = sign_vec_f(g0)
        require(s0 == ones, "Thm 3(c) sign(g0) == 1_d")
        ip_xs = dot_f(x0, s0)
        require(ip_xs < F(0), "Thm 3(c) strictly negative <x0, sign(H x0)> < 0")
        # Verify ||x0 - eta*s0||^2 > ||x0||^2 + d*eta^2 for arbitrary eta > 0
        for eta_t in (F(1, 10000), F(1, 10), F(1), F(10)):
            x1 = [x0[i] - eta_t * s0[i] for i in range(d)]
            require(dot_f(x1, x1) > dot_f(x0, x0) + F(d) * sq_f(eta_t), "Thm 3(c) SignGD increases ||x||^2 for every eta > 0")

        # (ii) At exact equality kappa == kap_crit: certify two-line quadratic-form proof (4.8)
        # AND strict positivity <x0, sign(g0)> > 0!
        L_eq = kap_crit
        diff_eq = div_f(F(1), mu) - div_f(F(1), L_eq)
        A_eq = [
            [(div_f(F(1), mu) if i == j else F(0)) - div_f(diff_eq * p_un[i] * p_un[j], p_norm_sq) for j in range(d)]
            for i in range(d)
        ]
        u_vec = [F(m + 1)] + [F(1)] * (d - 1)  # sqrt(d)*e1 + 1_d
        v_vec = [F(m - 1)] + [F(-1)] * (d - 1)  # sqrt(d)*e1 - 1_d
        lhs_48 = quad_form_f(A_eq, u_vec) - quad_form_f(A_eq, v_vec)
        rhs_48 = div_f(dot_f(u_vec, u_vec), L_eq) - div_f(dot_f(v_vec, v_vec), mu)
        require(lhs_48 == F(0) and rhs_48 == F(0), "Thm 3(c) exact equality in (4.8) at kappa == kap_crit")
        A_eq_ones = mat_vec_f(A_eq, ones)
        require(A_eq_ones[0] == F(0), "Thm 3(c) e1^T A_eq 1 == 0 at boundary")
        require(all(A_eq_ones[j] == div_f(div_f(F(1), L_eq) + div_f(F(1), mu), F(2)) and A_eq_ones[j] > F(0) for j in range(1, d)),
                "Thm 3(c) all other entries strictly positive at boundary => <x0, sign(Hx0)> > 0 strictly")

    # 3(c) 2D Pythagorean (5, 12, 13) rational rotation witness at kappa = 6 > 3 + 2*sqrt(2)
    c_p, s_p = F(12, 13), F(5, 13)
    require(sq_f(c_p) + sq_f(s_p) == F(1), "Thm 3(c) Pythagorean (5,12,13) orthogonal")
    mu_2, L_2 = F(1), F(6)
    h11 = L_2 * sq_f(c_p) + mu_2 * sq_f(s_p)
    h12 = (L_2 - mu_2) * c_p * s_p
    h22 = L_2 * sq_f(s_p) + mu_2 * sq_f(c_p)
    require(h12 == F(300, 169) and h22 == F(294, 169) and h12 > h22, "Thm 3(c) 2D kappa=6 has |h12| > h22")
    # Pick g0 = (1000, 1) => x0 = H^{-1} g0; since h22 - h12 = -6/169 < 0, <x0, (1, 1)> < 0!
    det_2 = h11 * h22 - sq_f(h12)
    require(det_2 == mu_2 * L_2, "Thm 3(c) 2D rotated determinant == mu*L")
    g0_2 = [F(1000), F(1)]
    x0_2 = [div_f(h22 * g0_2[0] - h12 * g0_2[1], det_2), div_f(-h12 * g0_2[0] + h11 * g0_2[1], det_2)]
    require(x0_2[0] + x0_2[1] < F(0), "Thm 3(c) 2D kappa=6 Pythagorean witness has <x0, sign(H x0)> < 0")
    for eta_2 in (F(1, 1000), F(1), F(5)):
        x1_2 = [x0_2[0] - eta_2, x0_2[1] - eta_2]
        require(dot_f(x1_2, x1_2) > dot_f(x0_2, x0_2) + F(2) * sq_f(eta_2), "Thm 3(c) 2D kappa=6 expands for every eta > 0")

    # 3(d). Exact (d-1)*kappa + 1 one-step optimal-stepsize descent collapse vs universal d*kappa ceiling
    for d in (2, 3, 4, 8):
        for kap in (F(2), F(5), F(10), F(50)):
            mu, L = F(1), kap
            eps = F(1, 10000)
            g0 = [F(1)] + [eps] * (d - 1)
            g1_norm = F(1) + F(d - 1) * eps
            g2_sq = F(1) + F(d - 1) * sq_f(eps)
            # Test both H_diag = diag(mu, L, ..., L) and H_rank1 = mu*I + (L-mu)*u*u^T with u = (0,1,...,1)/sqrt(d-1)
            gHg_diag = mu + F(d - 1) * L * sq_f(eps)
            sHs_diag = mu + F(d - 1) * L
            df_gd = div_f(sq_f(g2_sq), F(2) * gHg_diag)
            df_sign = div_f(sq_f(g1_norm), F(2) * sHs_diag)
            ratio = div_f(df_gd, df_sign)
            target = F(d - 1) * kap + F(1)
            # Check universal ceiling ratio <= d*kap and closeness to exact limit (d-1)*kap + 1
            require(ratio <= F(d) * kap, "Thm 3(d) universal ceiling ratio <= d*kappa")
            require(ratio > F(99, 100) * target, "Thm 3(d) diagonal witness approaches (d-1)*kappa + 1")
            # Rank-1 witness H = mu*I + (L-mu)*(v v^T)/(d-1), v = (0, 1, ..., 1):
            # g0^T H g0 = mu*g2_sq + (L-mu)*((d-1)*eps)^2/(d-1) = mu + (d-1)*L*eps^2 == gHg_diag!
            # 1^T H 1 = mu*d + (L-mu)*(d-1) = mu + (d-1)*L == sHs_diag!
            gHg_r1 = mu * g2_sq + div_f((L - mu) * sq_f(F(d - 1) * eps), F(d - 1))
            sHs_r1 = mu * F(d) + (L - mu) * F(d - 1)
            require(gHg_r1 == gHg_diag and sHs_r1 == sHs_diag, "Thm 3(d) rank-1 witness attains identical (d-1)*kappa + 1 collapse")

    # 3(d) Rotated 2D kappa=6 witness H = I + (5/145)*(1, 12)^T(1, 12) exceeding (d-1)*kappa + 1 = 7 -> 227/30 <= 12
    v_rot = [F(1), F(12)]
    H_rot = [[(F(1) if i == j else F(0)) + div_f(F(5) * v_rot[i] * v_rot[j], F(145)) for j in range(2)] for i in range(2)]
    H_rot_lo = [[H_rot[i][j] - (F(1) if i == j else F(0)) for j in range(2)] for i in range(2)]
    H_rot_hi = [[(F(6) if i == j else F(0)) - H_rot[i][j] for j in range(2)] for i in range(2)]
    ok_rl, _, _ = ldlt_certify_psd(H_rot_lo)
    ok_rh, _, _ = ldlt_certify_psd(H_rot_hi)
    require(ok_rl and ok_rh, "Thm 3(d) rotated H_rot certified in [I, 6I]")
    # Exact limit as eps -> 0+ at g0 = (1, eps): (1^T H_rot 1) / (e1^T H_rot e1) = (2 + 5*169/145) / (1 + 5/145) = 227/30 > 7
    sHs_rot = quad_form_f(H_rot, [F(1), F(1)])
    eHe_rot = quad_form_f(H_rot, [F(1), F(0)])
    lim_rot = div_f(sHs_rot, eHe_rot)
    require(lim_rot == F(227, 30) and lim_rot > F(7) and lim_rot <= F(12), "Thm 3(d) rotated witness limit == 227/30 in (7, 12]")
    g0_rot = [F(1), F(1, 10000)]
    r_rot = div_f(sq_f(dot_f(g0_rot, g0_rot)) * sHs_rot, quad_form_f(H_rot, g0_rot) * sq_f(g0_rot[0] + g0_rot[1]))
    require(r_rot > F(7) and r_rot <= F(12), "Thm 3(d) concrete rotated witness ratio strictly exceeds (d-1)*kappa+1 = 7")


# ============================================================================
# Section 4: Theorem 4 — Exact Minimax Stochastic Clipping & Sign Bias
#                        and Heavy-Tail Separation
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_minimax_stochastic_bias_and_heavy_tail")

    # 4(a). Regime A: sigma^2 + (c - g)^2 <= 4*c^2 (using Pythagorean triples so R = sqrt(sigma^2 + (c-g)^2) is exact!)
    # Include both g <= c AND g > c cases!
    regime_a_cases = [
        # (g, c, sigma, R) where (c-g)^2 + sigma^2 == R^2 and R <= 2*c
        (F(1), F(4), F(4), F(5)),        # c-g=3, sig=4, R=5 <= 8; g = sig^2/(4c) = 1 (exact reversal boundary!)
        (F(1, 2), F(7, 2), F(4), F(5)),  # c-g=3, sig=4, R=5 <= 7; g < sig^2/(4c) = 8/7 (strict reversal!)
        (F(2), F(5), F(4), F(5)),        # c-g=3, sig=4, R=5 <= 10; g > sig^2/(4c) = 4/5 (strictly positive!)
        (F(5), F(2), F(4), F(5)),        # g > c! c-g=-3, sig=4, R=5? Wait 5 > 2*c=4 => skip; use c=3, g=6 => c-g=-3, R=5 <= 6!
        (F(6), F(3), F(4), F(5)),        # g > c! c-g=-3, sig=4, R=5 <= 6!
        (F(1), F(13), F(5), F(13)),      # c-g=12, sig=5, R=13 <= 26!
        (F(2), F(7), F(12), F(13)),      # c-g=5, sig=12, R=13 <= 14!
    ]
    # Remove the invalid test entry (5,2,4,5) cleanly by keeping only valid ones:
    regime_a_cases = [t for t in regime_a_cases if t[3] <= F(2) * t[1]]

    for g, c, sig, R in regime_a_cases:
        require(sq_f(sig) + sq_f(c - g) == sq_f(R) and R <= F(2) * c, "Thm 4(a) Regime A exact Pythagorean parameters")
        q = div_f(F(1), F(4) * R)
        z_plus = (c - g) + R
        z_minus = (c - g) - R
        require(z_plus > F(0) and z_minus < F(0), "Thm 4(a) Regime A z_plus > 0, z_minus < 0")
        require(-z_minus * z_plus == sq_f(sig), "Thm 4(a) Regime A variance (-z_-)*z_+ == sigma^2")

        # Pointwise parabolic envelope verification P_A(z) <= clip_c(g + z) across dense grid of z
        for z_num in range(-25, 26):
            z = F(z_num)
            p_a = c - q * sq_f(z - z_plus)
            h_z = clip_scalar_f(g + z, c)
            require(p_a <= h_z, "Thm 4(a) Regime A pointwise envelope P_A(z) <= clip_c(g+z)")
            if -c - g <= z <= c - g:
                # Exact perfect-square identity (5.4)
                require(h_z - p_a == q * sq_f(z - z_minus), "Thm 4(a) exact perfect-square residual (5.4)")

        # Exact matching 2-point witness
        p_minus = div_f(z_plus, z_plus - z_minus)
        p_plus = div_f(-z_minus, z_plus - z_minus)
        require(p_minus + p_plus == F(1) and p_minus > F(0) and p_plus > F(0), "Thm 4(a) valid 2-point probabilities")
        require(p_minus * z_minus + p_plus * z_plus == F(0), "Thm 4(a) exact zero mean")
        require(p_minus * sq_f(z_minus) + p_plus * sq_f(z_plus) == sq_f(sig), "Thm 4(a) exact variance sigma^2")
        exp_clip = p_minus * clip_scalar_f(g + z_minus, c) + p_plus * clip_scalar_f(g + z_plus, c)
        expected_min = div_f(c + g - R, F(2))
        require(exp_clip == expected_min, "Thm 4(a) Regime A exact zero-gap attainment")
        # Check exact direction-reversal threshold g_rev = sigma^2 / (4*c)
        g_rev = div_f(sq_f(sig), F(4) * c)
        if sig <= F(2) * c:
            if g < g_rev:
                require(exp_clip < F(0), "Thm 4(a) strict reversal below sigma^2/(4c)")
            elif g == g_rev:
                require(exp_clip == F(0), "Thm 4(a) exact zero expectation at g == sigma^2/(4c)")
            else:
                require(exp_clip > F(0), "Thm 4(a) strictly positive above sigma^2/(4c)")

    # 4(a). Regime B: sigma^2 + (c - g)^2 > 4*c^2 (pure rational for EVERY rational (g, c, sigma)!)
    regime_b_cases = [
        (F(1), F(2), F(5)),      # sig > 2c, g = 1 < sig - c = 3 (strict reversal)
        (F(3), F(2), F(5)),      # sig > 2c, g = 3 == sig - c (exact zero)
        (F(4), F(2), F(5)),      # sig > 2c, g = 4 > sig - c (strictly positive)
        (F(1, 2), F(1), F(3)),   # sig > 2c, strict reversal
        (F(5), F(1), F(6)),      # sig > 2c, g == sig - c == 5 (exact zero)
        (F(7), F(2), F(6)),      # g > c and sigma^2 + (c-g)^2 = 36 + 25 = 61 > 16
    ]
    for g, c, sig in regime_b_cases:
        require(sq_f(sig) + sq_f(c - g) > F(4) * sq_f(c), "Thm 4(a) Regime B condition holds")
        z_minus = -(c + g)
        z_plus = div_f(sq_f(sig), c + g)
        require(z_plus > c - g, "Thm 4(a) Regime B z_plus > c - g")
        slope_at_zminus = div_f(F(4) * c, z_plus - z_minus)
        require(slope_at_zminus < F(1), "Thm 4(a) Regime B P_B'(z_-) < 1")

        # Pointwise envelope verification P_B(z) <= clip_c(g + z)
        denom_b = sq_f(z_plus - z_minus)
        for z_num in range(-20, 21):
            z = F(z_num)
            p_b = c - div_f(F(2) * c * sq_f(z - z_plus), denom_b)
            h_z = clip_scalar_f(g + z, c)
            require(p_b <= h_z, "Thm 4(a) Regime B pointwise envelope P_B(z) <= clip_c(g+z)")

        # Exact matching 2-point witness
        p_minus = div_f(z_plus, z_plus - z_minus)
        p_plus = div_f(-z_minus, z_plus - z_minus)
        require(p_minus * z_minus + p_plus * z_plus == F(0), "Thm 4(a) Regime B exact zero mean")
        require(p_minus * sq_f(z_minus) + p_plus * sq_f(z_plus) == sq_f(sig), "Thm 4(a) Regime B exact variance")
        exp_clip = p_minus * clip_scalar_f(g + z_minus, c) + p_plus * clip_scalar_f(g + z_plus, c)
        expected_min = c * div_f(sq_f(c + g) - sq_f(sig), sq_f(c + g) + sq_f(sig))
        require(exp_clip == expected_min, "Thm 4(a) Regime B exact zero-gap attainment")
        if sig > F(2) * c:
            if g < sig - c:
                require(exp_clip < F(0), "Thm 4(a) Regime B strict reversal for g < sigma - c")
            elif g == sig - c:
                require(exp_clip == F(0), "Thm 4(a) Regime B exact zero at g == sigma - c")
            else:
                require(exp_clip > F(0), "Thm 4(a) Regime B strictly positive for g > sigma - c")

    # 4(b). Exact SignSGD minimax infimum (g^2 - sigma^2)/(g^2 + sigma^2) and strict reversal iff 0 < g < sigma
    for g, sig in [(F(1, 2), F(1)), (F(1), F(1)), (F(2), F(1)), (F(3), F(4))]:
        z_plus = div_f(sq_f(sig), g)
        denom_s = sq_f(z_plus + g)
        for z_num in range(-12, 13):
            z = div_f(F(z_num), F(2))
            p_s = F(1) - div_f(F(2) * sq_f(z - z_plus), denom_s)
            s_z = sign_f(g + z)
            require(p_s <= s_z, "Thm 4(b) pointwise parabolic envelope P_sign(z) <= sign(g + z)")
            if z == -g:
                require(s_z - p_s == F(1), "Thm 4(b) strict gap == 1 at z == -g due to sign(0) == 0")
        # For 0 < g < sigma: explicit rational 2-point strict reversal witness
        if g < sig:
            eps_s = div_f(sig - g, F(2))
            zm = -(g + eps_s)
            zp = div_f(sq_f(sig), g + eps_s)
            pm = div_f(zp, zp - zm)
            pp = div_f(-zm, zp - zm)
            require(pm * zm + pp * zp == F(0) and pm * sq_f(zm) + pp * sq_f(zp) == sq_f(sig), "Thm 4(b) valid witness moments")
            exp_sign = pm * sign_f(g + zm) + pp * sign_f(g + zp)
            require(exp_sign == div_f(sq_f(g + eps_s) - sq_f(sig), sq_f(g + eps_s) + sq_f(sig)) and exp_sign < F(0),
                    "Thm 4(b) SignSGD strict sign-reversal witness for 0 < g < sigma")
            # Purely rational (a, b) witness with a in (g, sig), b in (a, sig^2/a): E[xi^2] = a*b < sig^2, E[sign] = (a-b)/(a+b) < 0
            a_r = div_f(g + sig, F(2))
            b_r = div_f(a_r + div_f(sq_f(sig), a_r), F(2))
            require(g < a_r and a_r < sig and a_r < b_r and a_r * b_r < sq_f(sig), "Thm 4(b) valid rational (a, b) witness")
            p_neg_r = div_f(b_r, a_r + b_r)
            p_pos_r = div_f(a_r, a_r + b_r)
            require(p_neg_r * (-a_r) + p_pos_r * b_r == F(0), "Thm 4(b) rational (a, b) exact zero mean")
            require(p_neg_r * sq_f(a_r) + p_pos_r * sq_f(b_r) == a_r * b_r, "Thm 4(b) rational (a, b) exact variance a*b < sig^2")
            exp_ab = p_neg_r * sign_f(g - a_r) + p_pos_r * sign_f(g + b_r)
            require(exp_ab == div_f(a_r - b_r, a_r + b_r) and exp_ab < F(0), "Thm 4(b) rational (a, b) strict sign reversal")

    # 4(c). Exact reverse heavy-tail / symmetric outlier separation vs unclipped SGD
    L_ht, x0_ht, eta_ht, c_ht, p_ht = F(2), F(1), F(1, 2), F(2), F(1, 10)
    # Note: 1 - eta*L = 0, (1-p)*(2*eta*L - eta^2*L^2)*x0^2 = (9/10)*1*1 = 9/10 > p*eta^2*c^2 = (1/10)*(1/4)*4 = 1/10!
    clip_e1_ref = None
    clip_e2_ref = None
    sign_e1_ref = None
    for M in (F(10), F(100), F(1000), F(100000)):
        require(M >= c_ht + L_ht * x0_ht, "Thm 4(c) outlier M >= c + L*x0")
        # Exact expectations over 3 outcomes: xi=0 (1-p), xi=+M (p/2), xi=-M (p/2)
        probs = [F(1) - p_ht, div_f(p_ht, F(2)), div_f(p_ht, F(2))]
        noises = [F(0), M, -M]
        sgd_e2 = F(0)
        clip_e1 = F(0)
        clip_e2 = F(0)
        sign_e1 = F(0)
        for pr, xi in zip(probs, noises):
            gt = L_ht * x0_ht + xi
            x1_sgd = x0_ht - eta_ht * gt
            x1_clip = x0_ht - eta_ht * clip_scalar_f(gt, c_ht)
            x1_sign = x0_ht - eta_ht * sign_f(gt)
            sgd_e2 = sgd_e2 + pr * sq_f(x1_sgd)
            clip_e1 = clip_e1 + pr * x1_clip
            clip_e2 = clip_e2 + pr * sq_f(x1_clip)
            sign_e1 = sign_e1 + pr * x1_sign
        require(sgd_e2 == sq_f(F(1) - eta_ht * L_ht) * sq_f(x0_ht) + sq_f(eta_ht) * p_ht * sq_f(M), "Thm 4(c) exact SGD M^2 explosion")
        require(clip_e1 == (F(1) - (F(1) - p_ht) * eta_ht * L_ht) * x0_ht, "Thm 4(c) exact ClipSGD mean independent of M")
        require(clip_e2 == (F(1) - p_ht) * sq_f(F(1) - eta_ht * L_ht) * sq_f(x0_ht) + p_ht * (sq_f(x0_ht) + sq_f(eta_ht * c_ht)),
                "Thm 4(c) exact ClipSGD second moment independent of M")
        require(clip_e2 < sq_f(x0_ht), "Thm 4(c) ClipSGD strictly contracts E[x1^2] < x0^2 regardless of M")
        require(sign_e1 == x0_ht - (F(1) - p_ht) * eta_ht, "Thm 4(c) SignSGD unbiased direction independent of M")
        if clip_e1_ref is None:
            clip_e1_ref, clip_e2_ref, sign_e1_ref = clip_e1, clip_e2, sign_e1
        else:
            require(clip_e1 == clip_e1_ref and clip_e2 == clip_e2_ref and sign_e1 == sign_e1_ref,
                    "Thm 4(c) exact invariance of ClipSGD & SignSGD as M grows 10^4x")


# ============================================================================
# Section 5: Theorem 5 — Exact Multi-Step Ball-PEP NGD Phase Transition,
#                        All-K Tightness, 1D Bisection, & Two-Phase ClipGD
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_multistep_ngd_ball_pep_and_clipgd_twophase")

    # 5(a). Ball-PEP phase transition at kappa = 3 + 2*sqrt(2) (kappa^2 - 6*kappa + 1 = 0)
    # Regime I: 1 <= kappa < 3 + 2*sqrt(2) — check Pythagorean triples with kap = b^2/a^2 < 3 + 2*sqrt(2):
    # (3, 4, 5): kap = 16/9 = 1.778; (5, 12, 13): kap = 144/25 = 5.76 < 5.8284; (8, 15, 17): kap = 225/64 = 3.516
    for a, b, c0 in [(3, 4, 5), (8, 15, 17), (5, 12, 13)]:
        mu, L, D0 = F(a * a), F(b * b), F(c0)
        kap = div_f(L, mu)
        require(sq_f(kap) - F(6) * kap + F(1) < F(0), "Thm 5(a) Regime I: 1 < kappa < 3 + 2*sqrt(2)")
        s_cross = div_f((L + mu) * D0, F(4 * a * b))
        s_bd = div_f(F(2 * a * b) * D0, L + mu)
        require(s_cross < s_bd, "Thm 5(a) Regime I: s_cross < s_bd")
        # At s = s_cross, A(s_cross) == B(s_cross) == s_cross^2
        B_cross = sq_f(D0) - div_f(F(4 * a * b) * s_cross * D0, L + mu) + sq_f(s_cross)
        require(B_cross == sq_f(s_cross), "Thm 5(a) Regime I exact balance A(s_cross) == B(s_cross)")
        # Perturbing s slightly down increases B(s), slightly up increases A(s)
        s_lo = div_f(F(99) * s_cross, F(100))
        s_hi = div_f(F(101) * s_cross, F(100))
        B_lo = sq_f(D0) - div_f(F(4 * a * b) * s_lo * D0, L + mu) + sq_f(s_lo)
        require(B_lo > sq_f(s_cross) and sq_f(s_hi) > sq_f(s_cross), "Thm 5(a) Regime I strict minimax optimality of s_cross")
        # Also verify s_bd has near-origin overshoot s_bd^2 > ((kap-1)/(kap+1))^2 D0^2!
        require(sq_f(s_bd) > sq_f(div_f(L - mu, L + mu) * D0), "Thm 5(a) Regime I near-origin overshoot beats Kantorovich rate")

    # 5(b). Regime II: kappa > 3 + 2*sqrt(2) — Exact ALL-K zero-gap tightness of geometric NGD!
    # Pythagorean triples with kap = b^2/a^2 > 3 + 2*sqrt(2):
    # (7, 24, 25) -> kap = 576/49 = 11.755; (9, 40, 41) -> kap = 1600/81 = 19.753; (11, 60, 61) -> kap = 3600/121 = 29.752
    for a, b, c0 in [(7, 24, 25), (9, 40, 41), (11, 60, 61)]:
        mu, L, D0 = F(a * a), F(b * b), F(c0)
        kap = div_f(L, mu)
        require(sq_f(kap) - F(6) * kap + F(1) > F(0), "Thm 5(b) Regime II: kappa > 3 + 2*sqrt(2)")
        s_bd = div_f(F(2 * a * b) * D0, L + mu)
        s_cross = div_f((L + mu) * D0, F(4 * a * b))
        rho = div_f(L - mu, L + mu)
        require(s_bd < s_cross and sq_f(s_bd) < sq_f(rho * D0), "Thm 5(b) Regime II: near-origin A(s_bd) < B(s_bd) == rho^2 D0^2")

        # Run K = 10 exact rational steps on f(u, v) = (L/2)u^2 + (mu/2)v^2 from (u0, v0) = (a, b)
        u, v = F(a), F(b)
        require(sq_f(u) + sq_f(v) == sq_f(D0), "Thm 5(b) ||x_0|| == D_0")
        rho_pow = F(1)
        for k in range(10):
            sk = s_bd * rho_pow
            gu, gv = L * u, mu * v
            gnorm = F(a * b) * D0 * rho_pow
            require(sq_f(gu) + sq_f(gv) == sq_f(gnorm), "Thm 5(b) exact gradient norm ||g_k|| == sqrt(mu*L)*rho^k*D_0")
            u = u - div_f(sk * gu, gnorm)
            v = v - div_f(sk * gv, gnorm)
            rho_pow = rho_pow * rho
            expected_u = (F(-1) if (k + 1) % 2 == 1 else F(1)) * rho_pow * F(a)
            expected_v = rho_pow * F(b)
            require(u == expected_u and v == expected_v, "Thm 5(b) exact invariant-cone iterate (6.4)")
            require(sq_f(u) + sq_f(v) == sq_f(rho_pow * D0), "Thm 5(b) exact K-step zero-gap tightness ||x_K|| == rho^K D_0")

    # 5(c). Exact 1D NGD bisection & d-D axis-aligned SignGD bisection (2^{-K} rate)
    D0_b = F(1)
    for x0 in [F(1), F(3, 5), F(-7, 11), F(1, 97), F(-1)]:
        x = x0
        for k in range(10):
            sk = div_f(D0_b, F(1 << (k + 1)))
            if x != F(0):
                x = x - sk * sign_f(x)
            require(abs_f(x) <= div_f(D0_b, F(1 << (k + 1))), "Thm 5(c) 1D NGD bisection bound |x_k| <= 2^{-k} D_0")
        if abs_f(x0) == D0_b:
            require(abs_f(x) == div_f(D0_b, F(1 << 10)), "Thm 5(c) 1D NGD bisection exact attainment at |x_0| == D_0")

    # 5(c) d-D separable SignGD bisection on anisotropic diagonal quadratic (kappa = 1000)
    lams_b = [F(1000), F(100), F(10), F(1)]
    R_b = F(1)
    x_vec = [F(1), F(-3, 7), F(5, 13), F(-1)]
    for k in range(10):
        etak = div_f(R_b, F(1 << (k + 1)))
        g_vec = [lams_b[i] * x_vec[i] for i in range(4)]
        s_vec = sign_vec_f(g_vec)
        x_vec = [x_vec[i] - etak * s_vec[i] for i in range(4)]
        bound_k = div_f(R_b, F(1 << (k + 1)))
        require(all(abs_f(xi) <= bound_k for xi in x_vec), "Thm 5(c) SignGD bisection ||x_k||_inf <= 2^{-k} R")
    require(max(abs_f(xi) for xi in x_vec) == div_f(R_b, F(1 << 10)), "Thm 5(c) SignGD bisection exact attainment")

    # 5(d). Exact two-phase ClipGD K-step frontier on F_{mu,L} at eta = 2/(L+mu)
    for a, b, c0 in [(3, 4, 5), (5, 12, 13)]:
        mu, L = F(a * a), F(b * b)
        eta = div_f(F(2), L + mu)
        c = F(a * b)  # So D_crit = c / sqrt(mu*L) = 1!
        D_crit = div_f(c, F(a * b))
        require(D_crit == F(1), "Thm 5(d) D_crit == c/sqrt(mu*L) == 1")
        D0 = F(c0)  # D0 = 5 or 13 > 1
        # Exact theoretical Phase-1 bound (6.6)
        dec_lb = div_f(F(2 * a * b) * c, sq_f(L + mu))
        k_phase1_ub = ceil_f(div_f(D0 - D_crit, dec_lb))
        # Simulate exact worst-case envelope recurrence D_{k+1}^2 = W_int(eta*c; D_k) while D_k > D_crit,
        # and verify 1-step exact attainment on 2D witness at k = 0!
        u0, v0 = F(a), F(b)
        g0 = [L * u0, mu * v0]
        r0 = F(a * b) * D0
        require(r0 > c, "Thm 5(d) clipped at k = 0")
        u1 = u0 - div_f(eta * c * g0[0], r0)
        v1 = v0 - div_f(eta * c * g0[1], r0)
        s = eta * c
        q_coeff = div_f(F(2 * a * b), L + mu)
        d1_sq_env = sq_f(D0) - F(2) * q_coeff * s * D0 + sq_f(s)
        require(sq_f(u1) + sq_f(v1) == d1_sq_env, "Thm 5(d) exact 1-step clipped attainment at k = 0")
        # Track upper bound on D_k using outward-rounded fixed-grid sqrt until <= D_crit
        D_hi = D0
        steps_taken = 0
        while D_hi > D_crit:
            next_sq = sq_f(D_hi) - F(2) * q_coeff * s * D_hi + sq_f(s)
            _, next_hi_raw = sqrt_bracket_f(next_sq, 48)
            next_hi = ceil_pow2_f(next_hi_raw, 36)
            require(sq_f(next_hi) >= next_sq, "Thm 5(d) outward-rounded upper bound valid")
            require(D_hi - next_hi > dec_lb, "Thm 5(d) strict linear decrement > 2*sqrt(mu*L)*c/(L+mu)^2")
            D_hi = next_hi
            steps_taken += 1
        require(steps_taken <= k_phase1_ub, "Thm 5(d) Phase-1 steps <= exact upper bound (6.6)")
        # Once D_hi <= D_crit: verify zero-penalty contraction (L-mu)/(L+mu)
        rho = div_f(L - mu, L + mu)
        require(F(a * b) * D_hi <= c, "Thm 5(d) inside zero-penalty ball sqrt(mu*L)*D_k <= c")
        # Verify on 2D quadratic with ||x|| = D_hi that ClipGD contracts by <= rho even if L*D_hi > c!
        # Check extreme point x = (D_hi, 0) where ||g|| = L*D_hi
        g_ext = L * D_hi
        step_ext = eta * clip_scalar_f(g_ext, c)
        x_next_ext = abs_f(D_hi - step_ext)
        require(x_next_ext <= rho * D_hi, "Thm 5(d) extreme L-eigenmode contracts by <= (L-mu)/(L+mu) inside D_crit")

    # 5(d) Explicit non-tightness example of linear-decrement upper bound (6.6):
    # (mu, L, c, D0) = (9, 16, 12, 7/4) => (6.6) gives ceil(25^2 * (3/4) / (2 * 12 * 12)) = 2,
    # whereas exact 1-step sphere envelope W_int(eta*c; D0) = 1517/2000 < 1 = D_crit^2 (enters in 1 step!)
    mu_e, L_e, c_e, D0_e = F(9), F(16), F(12), F(7, 4)
    D_crit_e = div_f(c_e, F(12))
    dec_lb_e = div_f(F(2 * 12) * c_e, sq_f(L_e + mu_e))
    k_ub_e = ceil_f(div_f(D0_e - D_crit_e, dec_lb_e))
    eta_e = div_f(F(2), L_e + mu_e)
    s_e = eta_e * c_e
    w1_e = sq_f(D0_e) - div_f(F(4 * 12) * s_e * D0_e, L_e + mu_e) + sq_f(s_e)
    require(D_crit_e == F(1) and k_ub_e == 2, "Thm 5(d) Eq. (6.6) gives upper bound 2 at (9, 16, 12, 7/4)")
    require(w1_e == F(1517, 2000) and w1_e < sq_f(D_crit_e), "Thm 5(d) exact 1-step envelope == 1517/2000 < 1 (enters in 1 step)")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. LDL^T rejects ragged, indefinite, and zero-pivot nonzero-offdiag matrices
    rej_rag = False
    try:
        ldlt_certify_psd([[F(1), F(0)], []])
    except ValueError:
        rej_rag = True
    require(rej_rag, "NC: LDL^T rejects ragged non-square matrix")
    ok1, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not ok1, "NC: LDL^T rejects indefinite matrix")
    ok2, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(1)]])
    require(not ok2, "NC: LDL^T rejects zero-pivot nonzero-offdiag matrix")

    # 2. strict_json_load rejects float, NaN, duplicate key
    for bad_j, lbl in [('{"a": 1.25}', "float"), ('{"a": NaN}', "NaN"), ('{"a": 1, "a": 2}', "duplicate key")]:
        rej = False
        try:
            strict_json_load(bad_j)
        except ValueError:
            rej = True
        require(rej, "NC: strict_json_load rejects " + lbl)

    # 3. require(False) raises ValueError and isqrt_int(-1) raises ValueError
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

    # 4. Mathematical falsification negative controls:
    # (a) False claim that ClipGD stabilizes at c = 1.01 * c_stab fails!
    mu_n, L_n, D0_n = F(9), F(16), F(5)
    eta_n = F(1, 2)  # > 4/(L+mu) = 4/25
    c_stab_n = div_f(F(4 * 12) * D0_n, eta_n * F(25))
    c_over = F(101, 100) * c_stab_n
    w_over = sq_f(D0_n) - div_f(F(48) * (eta_n * c_over) * D0_n, F(25)) + sq_f(eta_n * c_over)
    require(w_over > sq_f(D0_n), "NC: ClipGD strictly expands at 1.01 * c_stab")

    # (b) False claim that SignGD contracts in distance on 2D kappa=6 fails for every eta > 0
    # (Already constructed via (5,12,13), verify failure at eta = 1/100000)
    c_p, s_p = F(12, 13), F(5, 13)
    h11 = F(6) * sq_f(c_p) + sq_f(s_p)
    h12 = F(5) * c_p * s_p
    h22 = F(6) * sq_f(s_p) + sq_f(c_p)
    x0_bad = [div_f(h22 * F(1000) - h12 * F(1), F(6)), div_f(-h12 * F(1000) + h11 * F(1), F(6))]
    eta_tiny = F(1, 100000)
    x1_bad = [x0_bad[0] - eta_tiny, x0_bad[1] - eta_tiny]
    require(dot_f(x1_bad, x1_bad) > dot_f(x0_bad, x0_bad), "NC: SignGD fails distance contraction at kappa=6 even for eta=10^-5")

    # (c) False claim that ClipSGD keeps positive expectation below g_rev = sigma^2/(4c) fails:
    # Construct explicit 2-point zero-mean variance-sigma^2 witness at c = 7/2, g = 1/2 < g_rev = 8/7, sig = 4 (R = 5)
    c_nc, g_nc, sig_nc, R_nc = F(7, 2), F(1, 2), F(4), F(5)
    zm_nc = (c_nc - g_nc) - R_nc
    zp_nc = (c_nc - g_nc) + R_nc
    pm_nc = div_f(zp_nc, zp_nc - zm_nc)
    pp_nc = div_f(-zm_nc, zp_nc - zm_nc)
    e_clip_nc = pm_nc * clip_scalar_f(g_nc + zm_nc, c_nc) + pp_nc * clip_scalar_f(g_nc + zp_nc, c_nc)
    require(
        pm_nc * zm_nc + pp_nc * zp_nc == F(0)
        and pm_nc * sq_f(zm_nc) + pp_nc * sq_f(zp_nc) == sq_f(sig_nc)
        and e_clip_nc == F(-1, 2)
        and e_clip_nc < F(0),
        "NC: explicit 2-point witness reverses ClipSGD expected gradient below sigma^2/(4c)",
    )

    # 5. Bulletproof prior-art.json validator negative controls
    def clone_pa() -> dict[str, object]:
        return json.loads(json.dumps(pa_data))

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

    # Valid leap year date accepted (positive control on leap-year rule)
    require(is_valid_iso_date("2024-02-29"), "NC positive control: 2024-02-29 valid leap date")

    # Nested 'quote' key rejection at multiple depths
    d_q1 = clone_pa()
    d_q1["quote"] = "forbidden"
    ok_q1, _ = validate_prior_art_schema(d_q1)
    require(not ok_q1, "NC: schema rejects top-level 'quote' key")

    d_q2 = clone_pa()
    d_q2["evidence"][0]["quote"] = "forbidden"
    ok_q2, _ = validate_prior_art_schema(d_q2)
    require(not ok_q2, "NC: schema rejects evidence-level 'quote' key")

    d_q3 = clone_pa()
    d_q3["venue_audit_log"]["arxiv_api"]["nested"] = [{"quote": "deep"}]
    ok_q3, _ = validate_prior_art_schema(d_q3)
    require(not ok_q3, "NC: schema rejects deeply nested 'quote' key")

    # Deprecated classification & single-venue collapse & duplicate ID
    d_cls = clone_pa()
    first_tk = next(iter(d_cls["theorem_novelty"]))
    d_cls["theorem_novelty"][first_tk]["classification"] = "KNOWN"
    ok_c, _ = validate_prior_art_schema(d_cls)
    require(not ok_c, "NC: schema rejects deprecated KNOWN classification")

    d_v = clone_pa()
    for rec in d_v["evidence"]:
        rec["venue"] = "A"
    ok_v, _ = validate_prior_art_schema(d_v)
    require(not ok_v, "NC: schema rejects single-venue evidence")

    d_dup = clone_pa()
    d_dup["evidence"].append(dict(d_dup["evidence"][0]))
    ok_dup, _ = validate_prior_art_schema(d_dup)
    require(not ok_dup, "NC: schema rejects duplicate evidence id")

    # Duplicate evidence URL with distinct ID
    d_dup_url = clone_pa()
    rec_u = dict(d_dup_url["evidence"][0])
    rec_u["id"] = "distinct_id_same_url"
    d_dup_url["evidence"].append(rec_u)
    require(not validate_prior_art_schema(d_dup_url)[0], "NC: schema rejects duplicate evidence URL")

    # Invalid http_status (99, 600, True)
    for bad_st in (99, 600, True):
        d_st = clone_pa()
        d_st["venue_audit_log"]["arxiv_api"]["http_status"] = bad_st
        require(not validate_prior_art_schema(d_st)[0], "NC: schema rejects bad http_status " + repr(bad_st))

    # Invalid verdict ('SOLVED'), unhashable verdict/classification/venue, and aliased pedigree anchor
    d_sv2 = clone_pa()
    d_sv2["verdict"] = "SOLVED"
    require(not validate_prior_art_schema(d_sv2)[0], "NC: schema rejects non-v2 verdict SOLVED")

    d_uv = clone_pa()
    d_uv["verdict"] = ["PARTIAL_OVERLAP"]
    require(not validate_prior_art_schema(d_uv)[0], "NC: schema rejects unhashable verdict")

    d_uc = clone_pa()
    d_uc["theorem_novelty"][next(iter(d_uc["theorem_novelty"]))]["classification"] = ["PARTIAL_OVERLAP"]
    require(not validate_prior_art_schema(d_uc)[0], "NC: schema rejects unhashable classification")

    d_ue = clone_pa()
    d_ue["evidence"][0]["venue"] = ["A"]
    require(not validate_prior_art_schema(d_ue)[0], "NC: schema rejects unhashable evidence venue")

    d_alias = clone_pa()
    first_pk = next(iter(d_alias["pedigree_verification"]))
    d_alias["pedigree_verification"]["alias_dup"] = dict(d_alias["pedigree_verification"][first_pk])
    require(not validate_prior_art_schema(d_alias)[0], "NC: schema rejects aliased pedigree anchor")

    # Duplicate pedigree URL even with distinct doi/arxiv_id
    d_ped_url = clone_pa()
    ped_rec_u = dict(d_ped_url["pedigree_verification"][first_pk])
    ped_rec_u["arxiv_id"] = "9999.99999v1"
    ped_rec_u.pop("doi", None)
    d_ped_url["pedigree_verification"]["distinct_anchor_same_url"] = ped_rec_u
    require(not validate_prior_art_schema(d_ped_url)[0], "NC: schema rejects duplicate pedigree URL with distinct anchor")

    # Duplicate primary_sources URL even with distinct title/year
    d_ps_url = clone_pa()
    ps_with_url = next(s for s in d_ps_url["primary_sources"] if "url" in s)
    ps_dup = dict(ps_with_url)
    ps_dup["title"] = "Distinct Title Sharing Existing URL"
    ps_dup["year"] = 2025
    d_ps_url["primary_sources"].append(ps_dup)
    require(not validate_prior_art_schema(d_ps_url)[0], "NC: schema rejects duplicate primary_sources URL with distinct title/year")

    d_uk = clone_pa()
    d_uk["theorem_novelty"]["Theorem_6_unknown"] = {"classification": "NOVEL", "rationale": "Extra unknown theorem key not in expected set."}
    require(not validate_prior_art_schema(d_uk)[0], "NC: schema rejects unknown theorem_novelty key")

    # Depth-1500 nested JSON must not raise RecursionError in contains_forbidden_key
    deep_obj: object = {"quote": "deep_hit"}
    for _ in range(1500):
        deep_obj = [deep_obj]
    require(contains_forbidden_key(deep_obj, "quote"), "NC: iterative contains_forbidden_key handles depth-1500 JSON without RecursionError")

    # Tampered check-count detection negative control exercising check_section_counts() directly
    tampered = dict(EXPECTED_COUNTS)
    tampered["0_ast_hygiene"] = tampered["0_ast_hygiene"] + 1
    rej_cnt = False
    try:
        check_section_counts(tampered, EXPECTED_COUNTS)
    except ValueError:
        rej_cnt = True
    require(rej_cnt, "NC: check_section_counts raises ValueError on tampered counts")


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 8,
    "0_prior_art_json": 43,
    "1_theorem1_clipgd_ngd_1step_pep_period2": 241,
    "2_theorem2_L0L1_phase_transitions_and_separations": 206,
    "3_theorem3_signgd_trapping_rotation_and_collapse": 206,
    "4_theorem4_minimax_stochastic_bias_and_heavy_tail": 862,
    "5_theorem5_multistep_ngd_ball_pep_and_clipgd_twophase": 253,
    "6_negative_controls": 78,
}


def check_section_counts(actual: dict[str, int], expected: dict[str, int]) -> None:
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
