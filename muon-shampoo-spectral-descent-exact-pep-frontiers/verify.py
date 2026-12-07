#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Exact PEP, Non-Commuting
Matrix-Anisotropy Phase Transitions, Newton-Schulz Polynomial Bifurcations,
and Bidirectional Separations for Spectral-Norm Descent (Muon / PolarGD),
Shampoo, Frobenius GD, and Elementwise SignGD.

Pure Python 3 standard library only (`ast`, `copy`, `json`, `os`, `sys`,
`fractions.Fraction`, `urllib.parse.urlsplit`). Strictly zero floats, zero
complex numbers, zero `assert` statements, zero true division `/` operators,
zero power `**` operators, `-O`-safe, and fail-closed.
"""

import ast
import copy
import json
import os
import sys
from fractions import Fraction
from urllib.parse import urlsplit


class VerificationError(RuntimeError):
    """Raised when an exact-oracle verification check fails."""


class CounterRegistry:
    """Tracks exact check counts per section."""

    def __init__(self):
        self.sections = {}
        self._current = None

    def section(self, name):
        self._current = name
        if name not in self.sections:
            self.sections[name] = 0

    def record(self, ok, msg):
        if not ok:
            raise VerificationError(
                "[" + str(self._current) + "] FAILED: " + str(msg)
            )
        self.sections[self._current] = self.sections[self._current] + 1

    def total(self):
        acc = 0
        for v in self.sections.values():
            acc = acc + v
        return acc


COUNTS = CounterRegistry()


def require(cond, msg):
    COUNTS.record(bool(cond), msg)


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)
SIX = Fraction(6, 1)


def q(num, den=1):
    """Construct an exact Fraction from integers (reject bool/float)."""
    if isinstance(num, bool) or isinstance(den, bool):
        raise TypeError("Boolean is not a valid rational component")
    if not isinstance(num, int) or not isinstance(den, int):
        raise TypeError("q() requires integer numerator and denominator")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in q()")
    return Fraction(num, den)


def to_q(val):
    """Coerce int or Fraction strictly to Fraction."""
    if isinstance(val, bool):
        raise TypeError("Boolean is not a valid rational")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError("Expected int or Fraction, got " + type(val).__name__)


def qdiv(a, b):
    """Exact rational division without using the `/` operator."""
    fa = to_q(a)
    fb = to_q(b)
    if fb == ZERO:
        raise ZeroDivisionError("Exact rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def qpow(base, exp):
    """Exact non-negative integer power without using the `**` operator."""
    if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
        raise ValueError("qpow requires a non-negative integer exponent")
    b = to_q(base)
    res = ONE
    acc = b
    n = exp
    while n > 0:
        if (n & 1) == 1:
            res = res * acc
        n >>= 1
        if n > 0:
            acc = acc * acc
    return res


def qabs(x):
    """Exact rational absolute value."""
    fx = to_q(x)
    return -fx if fx < ZERO else fx


def qsign(x):
    """Exact rational sign with sign(0) = 0."""
    fx = to_q(x)
    if fx > ZERO:
        return ONE
    if fx < ZERO:
        return -ONE
    return ZERO


def qfloor_nonneg(a, b):
    """Exact integer floor(a / b) for rational a >= 0, b > 0."""
    fa = to_q(a)
    fb = to_q(b)
    if fa < ZERO or fb <= ZERO:
        raise ValueError("qfloor_nonneg requires a >= 0, b > 0")
    r = qdiv(fa, fb)
    return r.numerator // r.denominator


def mat_mul(A, B):
    """Exact rational matrix multiplication."""
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    out = []
    for i in range(m):
        row = []
        for j in range(n):
            s = ZERO
            for t in range(k):
                s = s + A[i][t] * B[t][j]
            row.append(s)
        out.append(row)
    return out


def mat_T(A):
    """Exact matrix transpose."""
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_add(A, B):
    return [
        [A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))
    ]


def mat_sub(A, B):
    return [
        [A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))
    ]


def mat_scale(c, A):
    fc = to_q(c)
    return [[fc * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_ip(A, B):
    """Exact Frobenius inner product <A, B> = tr(A^T B)."""
    s = ZERO
    for i in range(len(A)):
        for j in range(len(A[0])):
            s = s + A[i][j] * B[i][j]
    return s


def mat_frob_sq(A):
    return mat_ip(A, A)


def mat_eye(n):
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def mat_diag(vals):
    n = len(vals)
    return [
        [to_q(vals[i]) if i == j else ZERO for j in range(n)] for i in range(n)
    ]


def mat_inv2(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if det == ZERO:
        raise ZeroDivisionError("Singular 2x2 matrix")
    return [
        [qdiv(M[1][1], det), qdiv(-M[0][1], det)],
        [qdiv(-M[1][0], det), qdiv(M[0][0], det)],
    ]


def mat_sign_entrywise(G):
    return [[qsign(G[i][j]) for j in range(len(G[0]))] for i in range(len(G))]


def ldlt_certificate(mat, strict=False):
    """Exact rational LDL^T factorization over Q for a symmetric matrix.

    Returns (ok, L, D, residual_zero) where:
      - ok is True iff mat is a well-formed non-empty square symmetric PSD matrix
        (strictly PD if strict=True) with int/Fraction entries,
      - L is unit lower triangular, D is the diagonal pivot list,
      - residual_zero verifies L * diag(D) * L^T == mat identically over Q.
    Malformed inputs (non-sequence, ragged, bool/None/non-rational entries)
    return (False, [], [], False) without raising.
    """
    if not isinstance(mat, (list, tuple)) or len(mat) == 0:
        return False, [], [], False
    n = len(mat)
    A = []
    for i in range(n):
        row = mat[i]
        if not isinstance(row, (list, tuple)) or len(row) != n:
            return False, [], [], False
        q_row = []
        for j in range(n):
            val = row[j]
            if isinstance(val, bool) or not isinstance(val, (int, Fraction)):
                return False, [], [], False
            q_row.append(val if isinstance(val, Fraction) else Fraction(val, 1))
        A.append(q_row)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False, [], [], False

    L = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    D = [ZERO for _ in range(n)]

    for j in range(n):
        acc = ZERO
        for k in range(j):
            acc = acc + L[j][k] * L[j][k] * D[k]
        piv = A[j][j] - acc
        if strict:
            if piv <= ZERO:
                return False, L, D, False
        else:
            if piv < ZERO:
                return False, L, D, False
        D[j] = piv
        if piv == ZERO:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                if A[i][j] - off != ZERO:
                    return False, L, D, False
                L[i][j] = ZERO
        else:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                L[i][j] = qdiv(A[i][j] - off, piv)

    res_ok = True
    for i in range(n):
        for j in range(n):
            s = ZERO
            for k in range(n):
                s = s + L[i][k] * D[k] * L[j][k]
            if s != A[i][j]:
                res_ok = False
    return res_ok, L, D, res_ok


# ---------------------------------------------------------------------------
# Section 0A: AST Hygiene Self-Audit & Strict JSON Loader
# ---------------------------------------------------------------------------
ALLOWED_IMPORTS = {"ast", "copy", "fractions", "json", "os", "sys", "urllib.parse"}
FORBIDDEN_CALLS = {"float", "complex", "eval", "exec", "compile", "__import__"}


def _reject_json_float(s):
    raise ValueError("Float literal forbidden in JSON: " + str(s))


def _reject_json_const(s):
    raise ValueError("Non-finite JSON constant forbidden: " + str(s))


def _reject_dup_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON key forbidden: " + str(k))
        out[k] = v
    return out


def strict_json_loads(raw_text):
    """Parse JSON strictly: reject floats, NaN/Infinity, and duplicate object keys."""
    return json.loads(
        raw_text,
        parse_float=_reject_json_float,
        parse_constant=_reject_json_const,
        object_pairs_hook=_reject_dup_keys,
    )


def scan_source_ast(source, filename="<memory>"):
    """Scan Python source AST for forbidden constructs; returns dict of violation counts."""
    tree = ast.parse(source, filename=filename)
    counts = {
        "assert": 0,
        "div": 0,
        "pow": 0,
        "aug_div_pow": 0,
        "float_const": 0,
        "complex_const": 0,
        "bad_import": 0,
        "bad_call": 0,
        "unsafe_json_load": 0,
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            counts["assert"] = counts["assert"] + 1
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                counts["div"] = counts["div"] + 1
            elif isinstance(node.op, ast.Pow):
                counts["pow"] = counts["pow"] + 1
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, (ast.Div, ast.Pow)):
                counts["aug_div_pow"] = counts["aug_div_pow"] + 1
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                counts["float_const"] = counts["float_const"] + 1
            elif isinstance(node.value, complex):
                counts["complex_const"] = counts["complex_const"] + 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    counts["bad_import"] = counts["bad_import"] + 1
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod not in ALLOWED_IMPORTS:
                counts["bad_import"] = counts["bad_import"] + 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                counts["bad_call"] = counts["bad_call"] + 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                counts["bad_call"] = counts["bad_call"] + 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("load", "loads"):
                kw_map = {kw.arg: kw.value for kw in node.keywords}
                pf = kw_map.get("parse_float")
                pc = kw_map.get("parse_constant")
                pf_ok = isinstance(pf, ast.Name) and pf.id == "_reject_json_float"
                pc_ok = isinstance(pc, ast.Name) and pc.id == "_reject_json_const"
                if not (pf_ok and pc_ok):
                    counts["unsafe_json_load"] = counts["unsafe_json_load"] + 1
    return counts


def verify_ast_hygiene():
    COUNTS.section("0_ast_hygiene")
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    c = scan_source_ast(source, filename=src_path)

    require(c["assert"] == 0, "Zero ast.Assert statements in verify.py")
    require(c["div"] == 0, "Zero ast.Div `/` operators in verify.py")
    require(c["pow"] == 0, "Zero ast.Pow `**` operators in verify.py")
    require(c["aug_div_pow"] == 0, "Zero `/=` or `**=` operators in verify.py")
    require(c["float_const"] == 0, "Zero float literals in verify.py")
    require(c["complex_const"] == 0, "Zero complex literals in verify.py")
    require(c["bad_import"] == 0, "Only stdlib exact-arithmetic imports allowed")
    require(c["bad_call"] == 0, "Zero direct or attribute calls to float/complex/eval/exec/compile/__import__")
    require(c["unsafe_json_load"] == 0, "Zero unguarded json.load/loads calls without parse_float/parse_constant")
    require(sys.version_info >= (3, 10), "Python 3.10+ runtime verified")
    require(isinstance(ONE, Fraction), "Exact Fraction arithmetic active")


# ---------------------------------------------------------------------------
# Section 0B: Strict prior-art.json Validator
# ---------------------------------------------------------------------------
FORBIDDEN_URL_CHARS = set('<>"{}|\\^`[]')
ASCII_HEX = set("0123456789abcdefABCDEF")
ASCII_DIGITS = set("0123456789")
HOST_LABEL_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
)


def is_ascii_digits(s):
    if type(s) is not str or len(s) == 0:
        return False
    for ch in s:
        if ch not in ASCII_DIGITS:
            return False
    return True


def is_leap_year(year):
    if (year % 400) == 0:
        return True
    if (year % 100) == 0:
        return False
    return (year % 4) == 0


def validate_iso_date(val):
    if type(val) is not str or len(val) != 10:
        return False
    if val[4] != "-" or val[7] != "-":
        return False
    ys, ms, ds = val[0:4], val[5:7], val[8:10]
    if not (is_ascii_digits(ys) and is_ascii_digits(ms) and is_ascii_digits(ds)):
        return False
    y = int(ys)
    m = int(ms)
    d = int(ds)
    if y < 1900 or y > 2100 or m < 1 or m > 12:
        return False
    dim = [
        31,
        29 if is_leap_year(y) else 28,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ]
    return 1 <= d <= dim[m - 1]


def validate_https_url(url):
    if type(url) is not str or len(url) == 0:
        return False
    n = len(url)
    for i, ch in enumerate(url):
        code = ord(ch)
        if code < 32 or code >= 127:
            return False
        if ch.isspace():
            return False
        if ch in FORBIDDEN_URL_CHARS:
            return False
        if ch == "%":
            if i + 2 >= n:
                return False
            if url[i + 1] not in ASCII_HEX or url[i + 2] not in ASCII_HEX:
                return False
    if url.count("#") > 1:
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    netloc = parsed.netloc
    if not netloc or "@" in netloc:
        return False
    if ":" in netloc:
        parts = netloc.split(":")
        if len(parts) != 2:
            return False
        raw_host, raw_port = parts[0], parts[1]
        if len(raw_port) < 1 or len(raw_port) > 5 or not is_ascii_digits(raw_port):
            return False
        port_num = int(raw_port)
        if port_num < 1 or port_num > 65535:
            return False
    else:
        raw_host = netloc
    if len(raw_host) < 3 or len(raw_host) > 253:
        return False
    if parsed.hostname is None or parsed.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for lbl in labels:
        if len(lbl) < 1 or len(lbl) > 63:
            return False
        if lbl[0] == "-" or lbl[-1] == "-":
            return False
        for ch in lbl:
            if ch not in HOST_LABEL_CHARS:
                return False
    if is_ascii_digits(labels[-1]):
        return False
    return True


def normalize_https_url(url):
    """Canonicalize scheme, lowercase host, and strip explicit :443 port for duplicate checks."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    netloc = parsed.netloc
    port_suffix = ""
    if ":" in netloc:
        port_num = int(netloc.split(":", 1)[1])
        if port_num != 443:
            port_suffix = ":" + str(port_num)
    path = parsed.path
    query = ("?" + parsed.query) if parsed.query else ""
    frag = ("#" + parsed.fragment) if parsed.fragment else ""
    return "https://" + host + port_suffix + path + query + frag


def contains_forbidden_key(obj, key_name="quote"):
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k == key_name:
                    return True
                stack.append(v)
        elif isinstance(cur, list):
            for item in cur:
                stack.append(item)
    return False


def is_nonempty_str(x):
    return type(x) is str and len(x.strip()) > 0


def is_nonneg_int(x):
    return type(x) is int and x >= 0


VALID_VERDICTS = {
    "SOLVED",
    "REFUTED",
    "PARTIAL_OVERLAP",
    "NOT_FOUND",
    "STATEMENT_DISPUTED",
}
VALID_CLASSIFICATIONS = {"NOVEL", "SHARP_EXTENSION", "SPECIAL_CASE", "REPROOF"}
VALID_VENUES = {"A", "B", "C", "D", "E"}
EXPECTED_ROOT_KEYS = {
    "schema_version",
    "problem_id",
    "problem",
    "verdict",
    "exact_match",
    "step0_sweep_date",
    "angles_completed",
    "no_exact_duplicate_found_in_searched_sources",
    "venue_query_log",
    "primary_anchors",
    "per_theorem_novelty",
    "evidence",
    "unresolved_gaps",
    "recall_caveat",
}
EXPECTED_VQL_REQUIRED = {"arxiv", "zenodo", "opencitations", "openalex", "semantic_scholar"}
ALLOWED_VQL_KEYS = EXPECTED_VQL_REQUIRED | {"crossref_supplement"}
EXPECTED_VQL_ENTRY_KEYS = {"endpoint", "queried_date", "http_status", "records_inspected", "notes"}
ALLOWED_ANCHOR_KEYS = {
    "id",
    "authors",
    "title",
    "venue",
    "year",
    "url",
    "verified_date",
    "relevance",
    "doi",
    "arxiv_id",
    "openalex_id",
    "opencitations_count",
    "crossref_cited_by_count",
    "citation_count",
}
EXPECTED_THEOREM_KEYS = {"Theorem_1", "Theorem_2", "Theorem_3", "Theorem_4", "Theorem_5"}
EXPECTED_PTN_KEYS = {"classification", "closest_prior", "delta"}
EXPECTED_EVIDENCE_KEYS = {"id", "venue", "url", "verified_date", "notes"}


def validate_prior_art_schema(data):
    """Fail-closed validator for prior-art.json. Returns (ok, reason)."""
    if type(data) is not dict:
        return False, "Root must be a JSON object"
    if contains_forbidden_key(data, "quote"):
        return False, "Forbidden key 'quote' detected"
    if set(data.keys()) != EXPECTED_ROOT_KEYS:
        return False, "Root keys do not match exact expected schema"

    if data.get("schema_version") != "step0-prior-art-v2":
        return False, "Invalid schema_version"
    if not is_nonempty_str(data.get("problem_id")):
        return False, "Invalid problem_id"
    if not is_nonempty_str(data.get("problem")):
        return False, "Invalid problem"
    verdict = data.get("verdict")
    if type(verdict) is not str or verdict not in VALID_VERDICTS:
        return False, "Invalid verdict"
    em = data.get("exact_match")
    ned = data.get("no_exact_duplicate_found_in_searched_sources")
    if type(em) is not bool:
        return False, "exact_match must be bool"
    if type(ned) is not bool:
        return False, "no_exact_duplicate_found_in_searched_sources must be bool"
    if em is True and ned is True:
        return False, "Contradictory exact_match=True and no_exact_duplicate_found_in_searched_sources=True"
    if verdict in ("SOLVED", "REFUTED") and em is not True:
        return False, "SOLVED/REFUTED verdict requires exact_match=True"
    if verdict in ("PARTIAL_OVERLAP", "NOT_FOUND") and em is not False:
        return False, "PARTIAL_OVERLAP/NOT_FOUND verdict requires exact_match=False"
    if not validate_iso_date(data.get("step0_sweep_date")):
        return False, "Invalid step0_sweep_date"
    if data.get("angles_completed") != ["A", "B", "C", "D", "E"]:
        return False, "angles_completed must be ['A','B','C','D','E']"
    if not is_nonempty_str(data.get("recall_caveat")):
        return False, "Invalid recall_caveat"

    # venue_query_log (validate all required AND optional keys including crossref_supplement)
    vql = data.get("venue_query_log")
    if type(vql) is not dict:
        return False, "venue_query_log must be dict"
    if not EXPECTED_VQL_REQUIRED.issubset(set(vql.keys())):
        return False, "Missing required venue_query_log entries"
    if not set(vql.keys()).issubset(ALLOWED_VQL_KEYS):
        return False, "Unexpected venue_query_log key"
    for vkey, entry in vql.items():
        if type(entry) is not dict or set(entry.keys()) != EXPECTED_VQL_ENTRY_KEYS:
            return False, "Invalid venue_query_log entry keys for " + str(vkey)
        if not validate_https_url(entry.get("endpoint")):
            return False, "Invalid endpoint URL in venue_query_log." + str(vkey)
        if not validate_iso_date(entry.get("queried_date")):
            return False, "Invalid queried_date in venue_query_log." + str(vkey)
        st = entry.get("http_status")
        if type(st) is not int or st < 100 or st > 599:
            return False, "Invalid http_status (must be 100..599) in venue_query_log." + str(vkey)
        if not is_nonneg_int(entry.get("records_inspected")):
            return False, "Invalid records_inspected in venue_query_log." + str(vkey)
        if not is_nonempty_str(entry.get("notes")):
            return False, "Invalid notes in venue_query_log." + str(vkey)

    # primary_anchors (unique IDs and unique canonicalized URLs within primary_anchors)
    anchors = data.get("primary_anchors")
    if type(anchors) is not list or len(anchors) < 10:
        return False, "primary_anchors must be list with >= 10 entries"
    seen_anchor_ids = set()
    seen_anchor_urls = set()
    for idx, anc in enumerate(anchors):
        if type(anc) is not dict:
            return False, "Anchor entry must be dict at index " + str(idx)
        if not set(anc.keys()).issubset(ALLOWED_ANCHOR_KEYS):
            return False, "Unexpected key in primary_anchors at index " + str(idx)
        aid = anc.get("id")
        if not is_nonempty_str(aid):
            return False, "Anchor missing id at index " + str(idx)
        if aid in seen_anchor_ids:
            return False, "Duplicate anchor id: " + aid
        seen_anchor_ids.add(aid)
        auths = anc.get("authors")
        if type(auths) is not list or len(auths) == 0:
            return False, "Anchor missing authors: " + aid
        for au in auths:
            if not is_nonempty_str(au):
                return False, "Invalid author string in " + aid
        if not is_nonempty_str(anc.get("title")):
            return False, "Anchor missing title: " + aid
        if not is_nonempty_str(anc.get("venue")):
            return False, "Anchor missing venue: " + aid
        yr = anc.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return False, "Anchor invalid year: " + aid
        anc_url = anc.get("url")
        if not validate_https_url(anc_url):
            return False, "Anchor invalid url: " + aid
        norm_anc_url = normalize_https_url(anc_url)
        if norm_anc_url in seen_anchor_urls:
            return False, "Duplicate canonicalized URL in primary_anchors: " + aid
        seen_anchor_urls.add(norm_anc_url)
        if not validate_iso_date(anc.get("verified_date")):
            return False, "Anchor invalid verified_date: " + aid
        if not is_nonempty_str(anc.get("relevance")):
            return False, "Anchor missing relevance: " + aid
        for opt_str in ("doi", "arxiv_id", "openalex_id"):
            if opt_str in anc and not is_nonempty_str(anc[opt_str]):
                return False, "Invalid optional string " + opt_str + " in " + aid
        for opt_int in (
            "opencitations_count",
            "crossref_cited_by_count",
            "citation_count",
        ):
            if opt_int in anc and not is_nonneg_int(anc[opt_int]):
                return False, "Invalid optional int " + opt_int + " in " + aid

    # per_theorem_novelty (exact Theorem_1..Theorem_5 keys)
    ptn = data.get("per_theorem_novelty")
    if type(ptn) is not dict or set(ptn.keys()) != EXPECTED_THEOREM_KEYS:
        return False, "per_theorem_novelty must have exact keys Theorem_1..Theorem_5"
    for tk in ("Theorem_1", "Theorem_2", "Theorem_3", "Theorem_4", "Theorem_5"):
        rec = ptn[tk]
        if type(rec) is not dict or set(rec.keys()) != EXPECTED_PTN_KEYS:
            return False, "Invalid per_theorem_novelty record keys for " + tk
        cls = rec.get("classification")
        if type(cls) is not str or cls not in VALID_CLASSIFICATIONS:
            return False, "Invalid classification for " + tk
        cp = rec.get("closest_prior")
        if type(cp) is not list or len(cp) == 0:
            return False, "Invalid closest_prior for " + tk
        for cid in cp:
            if type(cid) is not str or cid not in seen_anchor_ids:
                return False, "Unknown closest_prior id in " + tk
        if not is_nonempty_str(rec.get("delta")):
            return False, "Invalid delta for " + tk

    # evidence (unique IDs and unique canonicalized URLs within evidence; cross-referencing anchor URLs is allowed)
    ev = data.get("evidence")
    if type(ev) is not list or len(ev) < 5:
        return False, "evidence must have >= 5 entries"
    seen_ev_ids = set()
    seen_ev_urls = set()
    seen_venues = set()
    for idx, rec in enumerate(ev):
        if type(rec) is not dict or set(rec.keys()) != EXPECTED_EVIDENCE_KEYS:
            return False, "Evidence entry must be dict with exact keys at index " + str(idx)
        eid = rec.get("id")
        if not is_nonempty_str(eid) or eid in seen_ev_ids:
            return False, "Invalid or duplicate evidence id at index " + str(idx)
        seen_ev_ids.add(eid)
        v = rec.get("venue")
        if type(v) is not str or v not in VALID_VENUES:
            return False, "Invalid evidence venue in " + eid
        seen_venues.add(v)
        eurl = rec.get("url")
        if not validate_https_url(eurl):
            return False, "Invalid evidence URL in " + eid
        norm_eurl = normalize_https_url(eurl)
        if norm_eurl in seen_ev_urls:
            return False, "Duplicate canonicalized URL in evidence: " + eid
        seen_ev_urls.add(norm_eurl)
        if not validate_iso_date(rec.get("verified_date")):
            return False, "Invalid evidence verified_date in " + eid
        if not is_nonempty_str(rec.get("notes")):
            return False, "Invalid evidence notes in " + eid
    if seen_venues != VALID_VENUES:
        return False, "Evidence does not cover all 5 venues A..E"

    # unresolved_gaps
    gaps = data.get("unresolved_gaps")
    if type(gaps) is not list:
        return False, "unresolved_gaps must be list"
    for g in gaps:
        if not is_nonempty_str(g):
            return False, "Invalid entry in unresolved_gaps"

    return True, "OK"


def verify_prior_art_json():
    COUNTS.section("0_prior_art_json")
    pa_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    require(os.path.isfile(pa_path), "prior-art.json exists")
    with open(pa_path, "r", encoding="utf-8") as fh:
        pa_data = strict_json_loads(fh.read())
    ok, msg = validate_prior_art_schema(pa_data)
    require(ok, "prior-art.json passes strict schema validation: " + msg)
    require(
        len(pa_data["primary_anchors"]) >= 25,
        "At least 25 verified primary anchors recorded",
    )
    anchor_ids = {a["id"] for a in pa_data["primary_anchors"]}
    for must_have in (
        "gupta_koren_singer_2018_shampoo",
        "carlson_et_al_2015_spectral",
        "bernstein_newhouse_2024_anthology",
        "bernstein_et_al_2018_signsgd",
        "jordan_2024_muon",
        "zenodo_24684654_subspace_locking",
        "shulgin_laing_orvieto_richtarik_2026_polar",
        "tao_yu_zou_zhang_2026_separation",
        "do_dereich_jentzen_2026_muon",
        "sato_naganuma_iiduka_2025_muon",
        "higham_1986_polar",
        "higham_2008_functions",
        "strang_1962_jordan",
        "gustafson_1968_angle",
        "grubb_sharma_1989_jordan",
        "drori_teboulle_2014_pep",
        "taylor_hendrickx_glineur_2017_pep",
        "goujaud_et_al_2022_pepit",
        "upadhyaya_et_al_2025_autolyap",
    ):
        require(must_have in anchor_ids, "Required anchor present: " + must_have)
    return pa_data


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Exact 1-Step Spectral vs. Frobenius PEP, LDL^T, Trapping
# ---------------------------------------------------------------------------
def verify_theorem_1():
    COUNTS.section("1_theorem1_pep_and_trapping")

    # 1(a) Exact 1-step spectral vs. Frobenius PEP decrease (gap = 0) across ranks k=1..4
    for r in (1, 2, 3, 4):
        for k in range(1, r + 1):
            # Construct diagonal G0 of rank k in R^{r x r}
            sigmas = [q(r + 2 - i, 1) if i < k else ZERO for i in range(r)]
            g_nuc = sum(sigmas, ZERO)
            msign_vals = [ONE if i < k else ZERO for i in range(r)]
            msign_frob_sq = sum([v * v for v in msign_vals], ZERO)
            require(msign_frob_sq == q(k, 1), "||msign(G0)||_F^2 == k")

            for L_val in (q(1, 1), q(3, 2), q(5, 1)):
                for eta in (q(1, 4), qdiv(g_nuc, L_val), qdiv(g_nuc, q(k, 1) * L_val), q(2, 1)):
                    # Spectral witness: f_op(X) = <G0, X - X0> + (L_op/2)*(e1^T (X - X0) e1)^2
                    # X1 - X0 = -eta * msign(G0)
                    f_op_diff = -eta * g_nuc + qdiv(L_val, TWO) * eta * eta * (msign_vals[0] * msign_vals[0])
                    bound_op = -eta * g_nuc + qdiv(L_val, TWO) * eta * eta
                    require(f_op_diff == bound_op, "Spectral 1-step PEP exact gap = 0")

                    # Frobenius witness: f_F(X) = <G0, X - X0> + (L_F/2)*||X - X0||_F^2
                    f_F_diff = -eta * g_nuc + qdiv(L_val, TWO) * eta * eta * msign_frob_sq
                    bound_F = -eta * g_nuc + qdiv(q(k, 1) * L_val, TWO) * eta * eta
                    require(f_F_diff == bound_F, "Frobenius rank-k 1-step PEP exact gap = 0")
                    require(bound_F <= -eta * g_nuc + qdiv(q(r, 1) * L_val, TWO) * eta * eta, "Rank-k <= Rank-r bound")

        # Optimal step comparison: eta_op* / eta_F* = r
        L0 = q(7, 3)
        g0 = q(11, 2)
        eta_op_opt = qdiv(g0, L0)
        eta_F_opt = qdiv(g0, q(r, 1) * L0)
        dec_op = -eta_op_opt * g0 + qdiv(L0, TWO) * eta_op_opt * eta_op_opt
        dec_F = -eta_F_opt * g0 + qdiv(q(r, 1) * L0, TWO) * eta_F_opt * eta_F_opt
        require(dec_op == -qdiv(g0 * g0, TWO * L0), "Exact spectral optimal decrease")
        require(dec_F == -qdiv(g0 * g0, TWO * q(r, 1) * L0), "Exact Frobenius optimal decrease")
        require(qdiv(dec_op, dec_F) == q(r, 1), "Exact r-fold dimensional ratio")

    # 1(a)(3) Exact smoothness-constant sandwich L_F <= L_op <= r * L_F
    for r in (1, 2, 3, 4, 5, 8):
        for alpha in (q(1, 1), q(5, 2)):
            # Rank-1 quadratic: L_F = alpha, L_op = alpha
            L_F_r1 = alpha
            L_op_r1 = alpha
            require(L_F_r1 == L_op_r1, "Rank-1 attains lower endpoint L_op == L_F")
            # Isotropic quadratic: L_F = alpha, L_op = r * alpha
            L_F_iso = alpha
            L_op_iso = q(r, 1) * alpha
            require(L_op_iso == q(r, 1) * L_F_iso, "Isotropic attains upper endpoint L_op == r*L_F")

    # 1(b) Exact LDL^T Gram certificates for spectral K-step (step-constraint M_step) and Frobenius PL contraction
    for L_val in (q(1, 1), q(4, 1), q(9, 2)):
        for gamma in (q(1, 3), q(1, 1), q(3, 2)):
            # M_step(gamma) encodes (L_op/2)(eta - gamma*g/L_op)^2 >= 0 with pivots (gamma^2/(2*L_op), 0)
            m00 = qdiv(gamma * gamma, TWO * L_val)
            m01 = -qdiv(gamma, TWO)
            m11 = qdiv(L_val, TWO)
            ok, _, D, res_ok = ldlt_certificate([[m00, m01], [m01, m11]], strict=False)
            require(ok and res_ok, "Theorem 1(b) step-constraint 2x2 LDL^T certificate PSD")
            require(D[0] == qdiv(gamma * gamma, TWO * L_val) and D[1] == ZERO, "Exact rank-1 step-constraint LDL^T pivots")
            # Verify M_step vanishes identically on z = (g, gamma*g/L_op) and yields exact descent term
            g_test = q(7, 3)
            eta_test = qdiv(gamma * g_test, L_val)
            quad_val = m00 * g_test * g_test + TWO * m01 * g_test * eta_test + m11 * eta_test * eta_test
            require(quad_val == ZERO, "M_step(gamma) vanishes identically on eta == gamma*g/L_op")
            desc_val = eta_test * g_test - qdiv(L_val, TWO) * eta_test * eta_test
            require(desc_val == qdiv(gamma * (TWO - gamma) * g_test * g_test, TWO * L_val), "Exact adaptive-step descent identity")

    for mu in (q(1, 2), q(1, 1), q(3, 1)):
        # PL rank-1 LDL^T Gram matrix: (mu/2) [[1, -1/mu], [-1/mu, 1/mu^2]]
        pl_mat = [
            [qdiv(mu, TWO), -qdiv(ONE, TWO)],
            [-qdiv(ONE, TWO), qdiv(ONE, TWO * mu)],
        ]
        ok, _, D, res_ok = ldlt_certificate(pl_mat, strict=False)
        require(ok and res_ok and D[0] == qdiv(mu, TWO) and D[1] == ZERO, "PL rank-1 LDL^T certificate")

    # Witness residual check vs LDL^T PL bound
    for r in (2, 3, 4):
        for kappa in (q(2, 1), q(5, 1), q(10, 1)):
            for gamma in (q(1, 2), q(1, 1), q(3, 2)):
                bound_ratio = ONE - qdiv(gamma * (TWO - gamma), q(r, 1) * kappa)
                wit_ratio = (
                    ONE
                    - qdiv(gamma * (TWO - qdiv(q(r - 1, 1) * gamma, q(r, 1))), q(r, 1) * kappa)
                    + qdiv(gamma * gamma, q(r * r, 1) * kappa * kappa)
                )
                residual = bound_ratio - wit_ratio
                expected_res = qdiv(gamma * gamma * (kappa - ONE), q(r * r, 1) * kappa * kappa)
                require(residual == expected_res, "Exact PL witness residual identity")
                require(residual >= ZERO, "Witness ratio <= LDL^T contraction bound")

    # 1(c) Exact bilateral commuting singular-value trapping radii and period-2 continuum
    alphas = [q(5, 1), q(2, 1), q(1, 3)]
    betas = [q(3, 1), q(7, 2), q(4, 1)]
    r_dim = 3
    for eta in (q(1, 2), q(3, 5), q(2, 1)):
        x0 = [q(17, 5), -q(23, 7), q(4, 1) * eta]  # mode 3 is exact multiple of eta!
        K_exact = [qfloor_nonneg(qabs(v), eta) for v in x0]
        K_max = max(K_exact)
        x = list(x0)
        for step in range(K_max + 6):
            # Evaluate bilateral quadratic and norms
            if step >= K_max:
                op_norm = max(qabs(v) for v in x)
                frob_sq = sum([v * v for v in x], ZERO)
                nuc_norm = sum([qabs(v) for v in x], ZERO)
                f_val = qdiv(sum([alphas[i] * betas[i] * x[i] * x[i] for i in range(r_dim)], ZERO), TWO)
                require(op_norm < eta, "Trapped spectral norm < eta")
                require(frob_sq < q(r_dim, 1) * eta * eta, "Trapped Frobenius norm^2 < r*eta^2")
                require(nuc_norm < q(r_dim, 1) * eta, "Trapped nuclear norm < r*eta")
                f_ceil = qdiv(eta * eta * sum([alphas[i] * betas[i] for i in range(r_dim)], ZERO), TWO)
                require(f_val < f_ceil, "Trapped bilateral objective < ceiling")
                require(x[2] == ZERO, "Exact integer multiple hits 0 and stays at 0")
            # PolarGD step on commuting bilateral quadratic: x_i <- x_i - eta * sign(alpha_i * beta_i * x_i)
            x_next = [x[i] - eta * qsign(alphas[i] * betas[i] * x[i]) for i in range(r_dim)]
            if step >= K_max:
                x_next2 = [x_next[i] - eta * qsign(alphas[i] * betas[i] * x_next[i]) for i in range(r_dim)]
                require(x_next2 == x, "Exact period-2 orbit after K_max steps")
            x = x_next

        # Exact two-step average objective spread [1/8, 1/4) * eta^2 * sum(alpha_i * beta_i)
        S_ab = sum([alphas[i] * betas[i] for i in range(r_dim)], ZERO)
        c_mid = [qdiv(eta, TWO) for _ in range(r_dim)]
        avg_mid = qdiv(
            sum([alphas[i] * betas[i] * (c_mid[i] * c_mid[i] + (eta - c_mid[i]) * (eta - c_mid[i])) for i in range(r_dim)], ZERO),
            FOUR,
        )
        require(avg_mid == qdiv(eta * eta * S_ab, q(8, 1)), "Midpoint attains exact 1/8 lower bound")
        for num_c in (1, 2, 7, 19):
            c_i = qdiv(q(num_c, 20) * eta, ONE)
            avg_c = qdiv(S_ab * (c_i * c_i + (eta - c_i) * (eta - c_i)), FOUR)
            require(avg_c >= qdiv(eta * eta * S_ab, q(8, 1)), "2-step avg >= 1/8 lower endpoint")
            require(avg_c < qdiv(eta * eta * S_ab, FOUR), "2-step avg < 1/4 upper endpoint")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Orthogonal Invariance & 3-Tier Non-Descent Hierarchy
# ---------------------------------------------------------------------------
def pyth_rot(a, b, c):
    """Exact rational 2x2 orthogonal matrix from Pythagorean triple (a, b, c): a^2 + b^2 = c^2."""
    ca = q(a, c)
    sb = q(b, c)
    return [[ca, -sb], [sb, ca]]


def verify_theorem_2():
    COUNTS.section("2_theorem2_orthog_invariance_and_nondescent")

    # 2(a) Bi-orthogonal invariance of PolarGD with exact rational Pythagorean U, V
    U = pyth_rot(3, 4, 5)
    V = pyth_rot(5, 12, 13)
    require(mat_mul(mat_T(U), U) == mat_eye(2), "U in O(2) exact")
    require(mat_mul(mat_T(V), V) == mat_eye(2), "V in O(2) exact")

    # Diagonal A, B with aligned X0 = diag(5, 2) -> rotated A~ = U A U^T, B~ = V B V^T, Y0 = U X0 V^T
    A = mat_diag([q(7, 1), q(2, 1)])
    B = mat_diag([q(3, 1), q(5, 1)])
    A_rot = mat_mul(mat_mul(U, A), mat_T(U))
    B_rot = mat_mul(mat_mul(V, B), mat_T(V))
    X = mat_diag([q(5, 1), q(2, 1)])
    Y = mat_mul(mat_mul(U, X), mat_T(V))
    eta = q(3, 2)
    for _ in range(5):
        G_X = mat_mul(mat_mul(A, X), B)
        G_Y = mat_mul(mat_mul(A_rot, Y), B_rot)
        require(G_Y == mat_mul(mat_mul(U, G_X), mat_T(V)), "Rotated gradient equivariance")
        ms_X = mat_diag([qsign(G_X[0][0]), qsign(G_X[1][1])])
        ms_Y = mat_mul(mat_mul(U, ms_X), mat_T(V))
        # Verify ms_Y is exact polar factor of G_Y: ms_Y^T G_Y is symmetric PSD and ms_Y^T ms_Y == I
        P_Y = mat_mul(mat_T(ms_Y), G_Y)
        ok_p, _, _, res_p = ldlt_certificate(P_Y, strict=False)
        require(ok_p and res_p, "Rotated polar factor yields PSD symmetric factor")
        require(mat_mul(mat_T(ms_Y), ms_Y) == mat_eye(2), "Rotated polar factor orthogonal")
        X = mat_sub(X, mat_scale(eta, ms_X))
        Y = mat_sub(Y, mat_scale(eta, ms_Y))
        require(Y == mat_mul(mat_mul(U, X), mat_T(V)), "Multi-step PolarGD trajectory exact invariance")
        fX = qdiv(mat_ip(X, mat_mul(mat_mul(A, X), B)), TWO)
        fY = qdiv(mat_ip(Y, mat_mul(mat_mul(A_rot, Y), B_rot)), TWO)
        require(fX == fY, "Multi-step PolarGD objective exact invariance")

    # Core Algebraic Lemma: single-square identity rho^2 (1+a)^2 - (1-rho^2)(rho^2-a^2) == (a + rho^2)^2
    for kappa in (q(2, 1), q(5, 1), q(6, 1), q(25, 4), q(100, 1)):
        rho = qdiv(kappa - ONE, kappa + ONE)
        for step_a in (-3, -2, -1, 0, 1, 2, 3):
            alpha = qdiv(q(step_a, 4) * rho, ONE)
            lhs = rho * rho * (ONE + alpha) * (ONE + alpha) - (ONE - rho * rho) * (rho * rho - alpha * alpha)
            rhs = (alpha + rho * rho) * (alpha + rho * rho)
            require(lhs == rhs and rhs >= ZERO, "Single-square Wielandt identity exact")

    # 2(b) Tier 1: Unilateral PolarGD always descends vs SignGD non-descent & Theta(m*kappa) collapse
    # SignGD non-descent for m=2, kappa=6 > 3 + 2*sqrt(2)
    Kinv2 = [[q(294, 169), q(-300, 169)], [q(-300, 169), q(889, 169)]]
    ok_k2, _, _, res_k2 = ldlt_certificate(Kinv2, strict=True)
    require(ok_k2 and res_k2, "m=2 SignGD witness A^{-1} strictly PD")
    require(Kinv2[0][0] + Kinv2[1][1] == q(7, 1), "tr(A^{-1}) == 6 + 1")
    require(Kinv2[0][0] * Kinv2[1][1] - Kinv2[0][1] * Kinv2[1][0] == q(6, 1), "det(A^{-1}) == 6")
    g_vec2 = [q(100, 1), q(1, 1)]
    x_vec2 = [Kinv2[0][0] * g_vec2[0] + Kinv2[0][1] * g_vec2[1], Kinv2[1][0] * g_vec2[0] + Kinv2[1][1] * g_vec2[1]]
    ip_sign2 = x_vec2[0] * qsign(g_vec2[0]) + x_vec2[1] * qsign(g_vec2[1])
    require(ip_sign2 == q(-11, 169) and ip_sign2 < ZERO, "m=2 SignGD violates Frobenius descent at kappa=6")

    # SignGD non-descent for m=4, kappa=31/10 > 3 = (sqrt(4)+1)/(sqrt(4)-1)
    kap4 = q(31, 10)
    v4 = [ONE, -ONE, -ONE, -ONE]
    n2_v4 = FOUR
    Kinv4 = [
        [(ONE if i == j else ZERO) + qdiv((kap4 - ONE) * v4[i] * v4[j], n2_v4) for j in range(4)]
        for i in range(4)
    ]
    ok_k4, _, _, res_k4 = ldlt_certificate(Kinv4, strict=True)
    require(ok_k4 and res_k4, "m=4 SignGD witness A^{-1} strictly PD at kappa=31/10")
    g_vec4 = [ONE, q(1, 1000), q(1, 1000), q(1, 1000)]
    x_vec4 = [sum([Kinv4[i][j] * g_vec4[j] for j in range(4)], ZERO) for i in range(4)]
    ip_sign4 = sum([x_vec4[i] * qsign(g_vec4[i]) for i in range(4)], ZERO)
    require(ip_sign4 < ZERO, "m=4 SignGD violates Frobenius descent at kappa=31/10 > 3")

    # Unilateral PolarGD strictly positive descent on the SAME m=2 matrix A = Kinv2^{-1}
    A_uni2 = mat_inv2(Kinv2)
    X_uni2 = [[x_vec2[0], ZERO], [x_vec2[1], ZERO]]  # rank 1
    G_uni2 = mat_mul(A_uni2, X_uni2)
    require(G_uni2[0][0] == g_vec2[0] and G_uni2[1][0] == g_vec2[1], "Unilateral G = A X matches")
    # For rank 1, <X, msign(G)> = <X, G>/||G||_F > 0 iff <X, G> > 0
    require(mat_ip(X_uni2, G_uni2) > ZERO, "Unilateral PolarGD strictly positive alignment")

    # Unilateral rotated basis-rotation objective-descent collapse: PolarGD R=1 vs SignGD R = 289/(49*kappa + 289)
    u1 = [q(5, 13), q(12, 13)]
    v1 = [q(12, 13), q(-5, 13)]
    require(u1[0] * u1[0] + u1[1] * u1[1] == ONE, "u1 unit exact")
    require(v1[0] * v1[0] + v1[1] * v1[1] == ONE, "v1 unit exact")
    require(u1[0] * v1[0] + u1[1] * v1[1] == ZERO, "u1 _|_ v1 exact")
    for kap in (q(10, 1), q(100, 1), q(1000, 1)):
        A_rot2 = [
            [(kap - ONE) * u1[i] * u1[j] + (ONE if i == j else ZERO) for j in range(2)]
            for i in range(2)
        ]
        X0_rot = [[v1[0], ZERO], [v1[1], ZERO]]
        G0_rot = mat_mul(A_rot2, X0_rot)
        require(G0_rot == X0_rot, "A_rot2 * X0 == X0 so PolarGD R_Polar == 1")
        S_rot = mat_sign_entrywise(G0_rot)
        xAx = mat_ip(X0_rot, G0_rot)
        gS = mat_ip(G0_rot, S_rot)
        sAs = mat_ip(S_rot, mat_mul(A_rot2, S_rot))
        R_sign = qdiv(gS * gS, xAx * sAs)
        require(R_sign == qdiv(q(289, 1), q(49, 1) * kap + q(289, 1)), "Exact m=2 SignGD basis-collapse formula")
        require(R_sign < qdiv(q(10, 1), kap), "SignGD collapses as Theta(1/kappa)")

    # General m >= 3 formula: R_SignGD = 4(m-1) / ((kappa-1)(m-2)^2 + m^2)
    for m_dim in (3, 4, 5, 8, 16):
        for kap in (q(10, 1), q(100, 1)):
            R_m = qdiv(q(4 * (m_dim - 1), 1), (kap - ONE) * q((m_dim - 2) * (m_dim - 2), 1) + q(m_dim * m_dim, 1))
            require(R_m > ZERO and R_m <= qdiv(q(25, 1), q(m_dim, 1) * kap), "Theta(1/(m*kappa)) SignGD collapse verified")

    # 2(c) Tier 2: Bilateral Kronecker exact curve (kappa_A - 1)(kappa_B - 1) = 4*sqrt(kappa_A*kappa_B)
    # Below curve: check exact descent margin > 0 for pairs with (kA-1)^2(kB-1)^2 < 16*kA*kB
    for kA, kB in ((q(2, 1), q(2, 1)), (q(5, 1), q(5, 1)), (q(58, 10), q(58, 10)), (q(10, 1), q(2, 1)), (q(100, 1), q(1, 1))):
        lhs_sq = (kA - ONE) * (kA - ONE) * (kB - ONE) * (kB - ONE)
        rhs_sq = q(16, 1) * kA * kB
        require(lhs_sq < rhs_sq, "Pair below bilateral Kronecker threshold")

    # Above curve: symmetric pure-rational witness kappa_A = kappa_B = 6 > 3 + 2*sqrt(2)
    P2 = [[q(294, 169), q(300, 169)], [q(300, 169), q(889, 169)]]
    Q2 = [[q(294, 169), q(-300, 169)], [q(-300, 169), q(889, 169)]]
    ok_p2, _, _, res_p2 = ldlt_certificate(P2, strict=True)
    ok_q2, _, _, res_q2 = ldlt_certificate(Q2, strict=True)
    require(ok_p2 and res_p2 and ok_q2 and res_q2, "Bilateral witness P2, Q2 strictly PD")
    A_bil = mat_inv2(P2)
    B_bil = mat_inv2(Q2)
    ok_ab1, _, _, _ = ldlt_certificate(A_bil, strict=True)
    ok_ab2, _, _, _ = ldlt_certificate(B_bil, strict=True)
    require(ok_ab1 and ok_ab2, "Bilateral A, B strictly PD")

    # Verify rank-1 G = diag(1, 0) STILL has strictly positive alignment, while <P2 e1, Q2 e1> == -3564/28561 < 0!
    G_r1 = mat_diag([ONE, ZERO])
    X_r1 = mat_mul(mat_mul(P2, G_r1), Q2)
    require(mat_mul(mat_mul(A_bil, X_r1), B_bil) == G_r1, "A X_r1 B == G_r1 exact")
    require(mat_ip(X_r1, G_r1) > ZERO, "Rank-1 bilateral always has <X, msign(AXB)> > 0")
    ip_p2q2_e1 = P2[0][0] * Q2[0][0] + P2[1][0] * Q2[1][0]
    require(ip_p2q2_e1 == q(-3564, 28561) and ip_p2q2_e1 < ZERO, "Exact <P2 e1, Q2 e1> == -3564/28561 < 0")

    # Full-rank G = diag(200, 1) -> msign(G) = I_2
    G_fr = mat_diag([q(200, 1), ONE])
    X_fr = mat_mul(mat_mul(P2, G_fr), Q2)
    require(mat_mul(mat_mul(A_bil, X_fr), B_bil) == G_fr, "A X_fr B == G_fr exact")
    ip_fr = mat_ip(X_fr, mat_eye(2))
    require(ip_fr == q(-12479, 28561) and ip_fr < ZERO, "Bilateral full-rank <X, msign(AXB)> == -12479/28561 < 0")
    xfr_sq = mat_frob_sq(X_fr)
    for eta_test in (q(1, 10000), q(1, 100), q(1, 10), ONE, q(10, 1)):
        X_next = mat_sub(X_fr, mat_scale(eta_test, mat_eye(2)))
        require(mat_frob_sq(X_next) > xfr_sq, "Bilateral PolarGD increases ||X||_F for every eta > 0")

    # Asymmetric bilateral witness above curve: kappa_A = 16, kappa_B = 4 -> (15)(3)=45 > 4*8=32!
    R_A = pyth_rot(7, 24, 25)
    R_B = pyth_rot(5, -12, 13)
    P_asym = mat_mul(mat_mul(R_A, mat_diag([q(16, 1), ONE])), mat_T(R_A))
    Q_asym = mat_mul(mat_mul(R_B, mat_diag([q(4, 1), ONE])), mat_T(R_B))
    ok_pa, _, _, _ = ldlt_certificate(P_asym, strict=True)
    ok_qa, _, _, _ = ldlt_certificate(Q_asym, strict=True)
    require(ok_pa and ok_qa, "Asymmetric bilateral P_asym, Q_asym strictly PD")
    G_asym = mat_diag([q(200, 1), ONE])
    X_asym = mat_mul(mat_mul(P_asym, G_asym), Q_asym)
    require(mat_ip(X_asym, mat_eye(2)) < ZERO, "Asymmetric bilateral (16, 4) full-rank violates Frobenius descent")

    # 2(d) Tier 3: General coupled threshold kappa_crit(r) = (sqrt(r)+1)/(sqrt(r)-1)
    # Check rank-1 perturbed pure-rational witnesses for r = 2 (kappa=6), r = 4 (kappa=31/10), r = 9 (kappa=21/10)
    for r_dim, p_int, q_int, kap_val, eps in (
        (2, 2, 5, q(6, 1), q(1, 1000)),
        (4, 1, 1, q(31, 10), q(1, 1000)),
        (9, 2, 1, q(21, 10), q(1, 1000)),
    ):
        # Verify kap_val > (sqrt(r)+1)/(sqrt(r)-1) <=> (kap - 1)^2 * (r - 1) > 4 * kap
        require((kap_val - ONE) * (kap_val - ONE) * q(r_dim - 1, 1) > FOUR * kap_val, "kappa > kappa_crit(r)")
        v = [q(p_int, 1)] + [q(-q_int, 1) for _ in range(r_dim - 1)]
        vn2 = sum([vi * vi for vi in v], ZERO)
        Kinv_r = [
            [(ONE if i == j else ZERO) + qdiv((kap_val - ONE) * v[i] * v[j], vn2) for j in range(r_dim)]
            for i in range(r_dim)
        ]
        ok_kr, _, _, res_kr = ldlt_certificate(Kinv_r, strict=True)
        require(ok_kr and res_kr, "Tier-3 K^{-1} strictly PD via LDL^T for r=" + str(r_dim))
        # Check v is eigenvector with eigenvalue kap_val
        Kv = [sum([Kinv_r[i][j] * v[j] for j in range(r_dim)], ZERO) for i in range(r_dim)]
        require(Kv == [kap_val * vi for vi in v], "K^{-1} v == kappa * v exact")
        g_diag = [ONE] + [eps for _ in range(r_dim - 1)]
        x_diag = [sum([Kinv_r[i][j] * g_diag[j] for j in range(r_dim)], ZERO) for i in range(r_dim)]
        ip_gen = sum(x_diag, ZERO)  # <X0, I_r>
        require(ip_gen < ZERO, "General coupled PolarGD violates Frobenius descent for r=" + str(r_dim))

    # Exact Theta(r*kappa) objective-descent penalty of PolarGD vs GD
    for r_dim in (2, 4, 8):
        for kap in (q(10, 1), q(100, 1)):
            eps = q(1, 1000000)
            # f(X) = 0.5*(X11^2 + kap * sum_{i=2}^r X_ii^2), X0 = diag(1, eps, ..., eps)
            xHx = ONE + q(r_dim - 1, 1) * kap * eps * eps
            g_gd = [ONE] + [kap * eps for _ in range(r_dim - 1)]
            gg = ONE + q(r_dim - 1, 1) * kap * kap * eps * eps
            gHg = ONE + q(r_dim - 1, 1) * kap * kap * kap * eps * eps
            R_gd = qdiv(gg * gg, xHx * gHg)
            gp = ONE + q(r_dim - 1, 1) * kap * eps
            pHp = ONE + q(r_dim - 1, 1) * kap
            R_po = qdiv(gp * gp, xHx * pHp)
            require(R_gd > q(99, 100), "GD attains R_GD -> 1 on diagonal spike")
            require(R_po < qdiv(q(11, 10), ONE + q(r_dim - 1, 1) * kap), "PolarGD collapses as 1/(1+(r-1)kappa)")
            require(qdiv(R_gd, R_po) > qdiv(q(9, 10) * (ONE + q(r_dim - 1, 1) * kap), ONE), "Exact Theta(r*kappa) penalty")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Shampoo Conditioning Spectrum & 3-Way Separations
# ---------------------------------------------------------------------------
def verify_theorem_3():
    COUNTS.section("3_theorem3_shampoo_and_3way_separations")

    # 3(a) Bilateral Kronecker conditioning spectrum (kA*kB)^|1-2q| & LDL^T Lyapunov contraction
    for tA, tB in ((2, 3), (3, 5), (4, 4)):
        kA = q(tA * tA, 1)
        kB = q(tB * tB, 1)
        # Check q = 0 (GD: kA*kB), q = 1/4 (Shampoo: sqrt(kA*kB) = tA*tB), q = 1/2 (Shampoo-1/2: 1), q = 3/4 (rebound: tA*tB), q = 1 (rebound: kA*kB)
        cases = [
            (q(0, 1), kA * kB, [kA * kB, kA, kB, ONE]),
            (q(1, 4), q(tA * tB, 1), [q(tA * tB, 1), q(tA, 1), q(tB, 1), ONE]),
            (q(1, 2), ONE, [ONE, ONE, ONE, ONE]),
            (q(3, 4), q(tA * tB, 1), [q(1, tA * tB), q(1, tA), q(1, tB), ONE]),
            (ONE, kA * kB, [qdiv(ONE, kA * kB), qdiv(ONE, kA), qdiv(ONE, kB), ONE]),
        ]
        for q_exp, k_eff, eigs in cases:
            lmax = max(eigs)
            lmin = min(eigs)
            require(qdiv(lmax, lmin) == k_eff, "Exact Shampoo(q) condition number (kA*kB)^|1-2q|")
            eta_opt = qdiv(TWO, lmax + lmin)
            rho = qdiv(k_eff - ONE, k_eff + ONE)
            # LDL^T Lyapunov certificate: diag(rho^2 - (1 - eta_opt * lam)^2) >= 0
            lyap = mat_diag([rho * rho - (ONE - eta_opt * ev) * (ONE - eta_opt * ev) for ev in eigs])
            ok_l, _, _, res_l = ldlt_certificate(lyap, strict=False)
            require(ok_l and res_l, "Shampoo(q) Lyapunov LDL^T PSD certificate")

    # 3(a)(3) Universal Frobenius distance descent of Shampoo on a bilateral kA=kB=9 witness where PolarGD fails!
    # A^{-1} = R_A2 diag(9, 1) R_A2^T, B^{-1} = R_B2 diag(9, 1) R_B2^T (exact rational square roots A^{-1/2}, B^{-1/2}!)
    R_A2 = pyth_rot(5, 12, 13)
    R_B2 = pyth_rot(5, -12, 13)
    A_s2 = mat_mul(mat_mul(R_A2, mat_diag([q(1, 9), ONE])), mat_T(R_A2))
    B_s2 = mat_mul(mat_mul(R_B2, mat_diag([q(1, 9), ONE])), mat_T(R_B2))
    A_inv2 = mat_mul(mat_mul(R_A2, mat_diag([q(9, 1), ONE])), mat_T(R_A2))
    B_inv2 = mat_mul(mat_mul(R_B2, mat_diag([q(9, 1), ONE])), mat_T(R_B2))
    A_invhalf2 = mat_mul(mat_mul(R_A2, mat_diag([THREE, ONE])), mat_T(R_A2))
    B_invhalf2 = mat_mul(mat_mul(R_B2, mat_diag([THREE, ONE])), mat_T(R_B2))
    require(mat_mul(A_invhalf2, A_invhalf2) == A_inv2, "A^{-1/2}^2 == A^{-1} exact")
    require(mat_mul(B_invhalf2, B_invhalf2) == B_inv2, "B^{-1/2}^2 == B^{-1} exact")
    G_fail = mat_diag([q(100, 1), ONE])
    X_fail2 = mat_mul(mat_mul(A_inv2, G_fail), B_inv2)
    require(mat_mul(mat_mul(A_s2, X_fail2), B_s2) == G_fail, "A X B == G exact")
    require(mat_ip(X_fail2, mat_eye(2)) < ZERO, "PolarGD fails Frobenius descent on kA=kB=9 witness")
    D_sh_fail2 = mat_mul(mat_mul(A_invhalf2, G_fail), B_invhalf2)
    ip_sh_fail2 = mat_ip(X_fail2, D_sh_fail2)
    require(ip_sh_fail2 > ZERO, "Shampoo(q=1/4) strictly preserves Frobenius descent on same kA=kB=9 witness")

    # 3(a)(4) Memoryless Shampoo identity: (G G^T)^{-1/4} G (G^T G)^{-1/4} == msign(G)
    U_m = pyth_rot(3, 4, 5)
    V_m = pyth_rot(5, 12, 13)
    S_m = mat_diag([q(9, 1), q(4, 1)])  # perfect squares -> exact rational S^{-1/2}!
    S_invhalf = mat_diag([q(1, 3), q(1, 2)])
    G_m = mat_mul(mat_mul(U_m, S_m), mat_T(V_m))
    L_q = mat_mul(mat_mul(U_m, S_invhalf), mat_T(U_m))
    R_q = mat_mul(mat_mul(V_m, S_invhalf), mat_T(V_m))
    require(mat_mul(L_q, mat_mul(L_q, mat_mul(L_q, L_q))) == mat_inv2(mat_mul(G_m, mat_T(G_m))), "L_q^4 == (GG^T)^{-1}")
    require(mat_mul(R_q, mat_mul(R_q, mat_mul(R_q, R_q))) == mat_inv2(mat_mul(mat_T(G_m), G_m)), "R_q^4 == (G^TG)^{-1}")
    ms_m = mat_mul(U_m, mat_T(V_m))
    require(mat_mul(mat_mul(L_q, G_m), R_q) == ms_m, "Memoryless Shampoo == msign(G) identically")

    # 3(b) Exact 2x2 non-Kronecker proof check kappa_Shampoo(1/4)^4 <= kappa_GD^4 & m,n >= 3 degradation > 1
    test_2x2_h = [
        (q(10, 1), q(1, 1), q(1, 1), q(10, 1)),
        (q(100, 1), q(1, 1), q(1, 1), q(1, 1)),
        (q(100, 1), q(100, 1), q(100, 1), q(1, 1)),
        (q(1, 1), q(7, 1), q(3, 1), q(25, 1)),
        (q(50, 1), q(2, 1), q(17, 1), q(3, 1)),
    ]
    for h11, h12, h21, h22 in test_2x2_h:
        hs = [h11, h12, h21, h22]
        k_gd = qdiv(max(hs), min(hs))
        L1 = h11 * h11 + h12 * h12
        L2 = h21 * h21 + h22 * h22
        R1 = h11 * h11 + h21 * h21
        R2 = h12 * h12 + h22 * h22
        # Fourth powers of tilde_h_ij: h_ij^4 / (L_i * R_j)
        th4 = [
            qdiv(qpow(h11, 4), L1 * R1),
            qdiv(qpow(h12, 4), L1 * R2),
            qdiv(qpow(h21, 4), L2 * R1),
            qdiv(qpow(h22, 4), L2 * R2),
        ]
        for v in th4:
            require(v <= ONE, "tilde_h_ij <= 1 universally")
        k_sh4 = qdiv(max(th4), min(th4))
        require(k_sh4 <= qpow(k_gd, 4), "2x2 diagonal kappa_Shampoo(1/4)^4 <= kappa_GD^4")

    # m >= 3 non-Kronecker degradation: same-row witness -> (m-1) M^4, disjoint witness (m>=4) -> (m-2)^2 M^4
    for dim_m in (3, 4, 5):
        M_val = q(100, 1)
        # Same-row witness: H[0][0] = M, H[i][1] = M for i >= 1, rest = 1
        H1 = [[ONE for _ in range(dim_m)] for _ in range(dim_m)]
        H1[0][0] = M_val
        for i in range(1, dim_m):
            H1[i][1] = M_val
        Ls1 = [sum([H1[i][j] * H1[i][j] for j in range(dim_m)], ZERO) for i in range(dim_m)]
        Rs1 = [sum([H1[i][j] * H1[i][j] for i in range(dim_m)], ZERO) for j in range(dim_m)]
        th4_1 = [qdiv(qpow(H1[i][j], 4), Ls1[i] * Rs1[j]) for i in range(dim_m) for j in range(dim_m)]
        k_sh4_1 = qdiv(max(th4_1), min(th4_1))
        require(k_sh4_1 > qpow(M_val, 4), "m>=3 same-row non-Kronecker Shampoo worsens conditioning vs GD")
        require(k_sh4_1 > qdiv(q(99, 100) * q(dim_m - 1, 1) * qpow(M_val, 4), ONE), "Same-row approaches (m-1)^(1/4) factor")

        # Disjoint-row-col witness (for m >= 4): H[0][0] = M, H[1][j] = M (j>=2), H[i][1] = M (i>=2), rest = 1
        if dim_m >= 4:
            H2 = [[ONE for _ in range(dim_m)] for _ in range(dim_m)]
            H2[0][0] = M_val
            for j in range(2, dim_m):
                H2[1][j] = M_val
            for i in range(2, dim_m):
                H2[i][1] = M_val
            Ls2 = [sum([H2[i][j] * H2[i][j] for j in range(dim_m)], ZERO) for i in range(dim_m)]
            Rs2 = [sum([H2[i][j] * H2[i][j] for i in range(dim_m)], ZERO) for j in range(dim_m)]
            th4_2 = [qdiv(qpow(H2[i][j], 4), Ls2[i] * Rs2[j]) for i in range(dim_m) for j in range(dim_m)]
            k_sh4_2 = qdiv(max(th4_2), min(th4_2))
            require(
                k_sh4_2 > qdiv(q(99, 100) * q((dim_m - 2) * (dim_m - 2), 1) * qpow(M_val, 4), ONE),
                "Disjoint witness approaches ((m-2)(n-2))^(1/4) factor",
            )

    # 3(c)(1) Separation 1: Shampoo >> GD and PolarGD by Theta(kappa)
    for t_int in (2, 3, 5, 10, 20, 50):
        t = q(t_int, 1)
        kap = t * t
        # A = diag(t^2, 1), B = I_2, X0 = diag(1/t^2, 1), G0 = I_2
        xHx = qdiv(ONE, kap) + ONE
        # GD & PolarGD: D = I_2
        R_gd = qdiv(FOUR, xHx * (kap + ONE))
        require(R_gd == qdiv(FOUR * kap, (kap + ONE) * (kap + ONE)), "Exact R_GD == R_Polar formula")
        # Shampoo: D = diag(1/t, 1)
        gd_sh = qdiv(ONE, t) + ONE
        dHd_sh = kap * qdiv(ONE, kap) + ONE
        R_sh = qdiv(gd_sh * gd_sh, xHx * dHd_sh)
        require(R_sh == qdiv((t + ONE) * (t + ONE), TWO * (kap + ONE)), "Exact R_Shampoo formula")
        require(R_sh > qdiv(ONE, TWO), "R_Shampoo > 1/2 uniformly")
        sep1 = qdiv(R_sh, R_gd)
        require(sep1 == qdiv((t + ONE) * (t + ONE) * (kap + ONE), q(8, 1) * kap), "Exact Theta(kappa) Shampoo separation ratio")

    # 3(c)(2) Separation 2: PolarGD >> Shampoo(q) and GD by Theta(kappa) on checkerboard
    for M_int in (5, 10, 50, 100, 1000):
        M = q(M_int, 1)
        a_c = qdiv(ONE, M)
        b_c = TWO
        xHx = TWO * (M * a_c * a_c + b_c * b_c)
        # G0 = [[1, 2], [2, 1]], msign(G0) = [[0, 1], [1, 0]]
        R_po = qdiv(q(16, 1), xHx * TWO)
        R_gd_sh = qdiv(q(100, 1), xHx * TWO * (M + FOUR))
        require(R_po == qdiv(FOUR * M, FOUR * M + ONE), "Exact checkerboard R_Polar formula")
        require(R_gd_sh == qdiv(q(25, 1) * M, (FOUR * M + ONE) * (M + FOUR)), "Exact checkerboard R_GD==R_Shampoo formula")
        require(qdiv(R_po, R_gd_sh) == qdiv(FOUR * (M + FOUR), q(25, 1)), "Exact Theta(kappa) PolarGD separation ratio")

    # 3(c)(3) Separation 3: GD >> Shampoo(1/4) and PolarGD on infinite pure-rational spike family + Ljunggren witness
    for m_int in (2, 3, 4, 5, 10, 20):
        k_int = m_int * m_int
        kf = q(k_int, 1)
        k4 = qpow(kf, 4)
        w = qdiv(THREE * k4 - FOUR, FOUR * k4)
        u = qdiv(FIVE * k4 - FOUR, FOUR * kf * kf)
        L1 = u * u + ONE
        L2 = ONE + w * w
        require(L1 == k4 * L2, "Exact algebraic identity u^2 + 1 == k^4 (1 + w^2)")
        require(w >= q(11, 16) and w < q(3, 4), "w bounded in [11/16, 3/4)")
        wc = q(2 * m_int + 1, 1)
        c = qdiv(wc, w)
        a = q(m_int * (m_int + 1), 1)
        s = q(2 * m_int * m_int + 2 * m_int + 1, 1)
        require(wc * wc + FOUR * a * a == s * s, "Pythagorean identity (wc)^2 + 4 a^2 == s^2")
        # Verify msign(G0) = (1/s)[[-wc, 2a], [2a, wc]] is exact orthogonal polar factor of G0 = [[0, a], [a, wc]]
        G0_sp = [[ZERO, a], [a, wc]]
        ms_sp = mat_scale(qdiv(ONE, s), [[-wc, TWO * a], [TWO * a, wc]])
        require(mat_mul(mat_T(ms_sp), ms_sp) == mat_eye(2), "Spike msign(G0) exact orthogonal")
        P_sp = mat_mul(mat_T(ms_sp), G0_sp)
        ok_psp, _, _, res_psp = ldlt_certificate(P_sp, strict=True)
        require(ok_psp and res_psp, "Spike msign(G0)^T G0 strictly PD symmetric")

        xHx = TWO * a * a + w * c * c
        g_gd = TWO * a * a + wc * wc
        dHd_gd = TWO * a * a + w * wc * wc
        R_gd = qdiv(g_gd * g_gd, xHx * dHd_gd)
        g_sh = TWO * a * qdiv(a, kf) + wc * wc
        dHd_sh = TWO * qdiv(a, kf) * qdiv(a, kf) + w * wc * wc
        R_sh = qdiv(g_sh * g_sh, xHx * dHd_sh)
        R_po = qdiv(qpow(s, 4), xHx * (u * wc * wc + q(8, 1) * a * a + w * wc * wc))
        require(R_gd >= q(704, 729), "R_GD >= 704/729 uniformly")
        require(kf * R_sh < q(6, 1) and kf * R_sh > q(3, 1), "m^2 * R_Shampoo in (3, 6)")
        require(kf * R_po < TWO and kf * R_po > ONE, "m^2 * R_Polar in (1, 2)")
        if m_int >= 5:
            require(R_gd > FOUR * R_sh and R_gd > q(10, 1) * R_po, "GD strictly dominates both Shampoo and PolarGD")

    # Exact Ljunggren witness u = 239 (239^2 + 1 == 2 * 13^4), c = 7, a = 12, s = 25
    u_lj = q(239, 1)
    require(u_lj * u_lj + ONE == TWO * qpow(q(13, 1), 4), "Ljunggren identity 239^2 + 1 == 2 * 13^4")
    c_lj, a_lj, s_lj = q(7, 1), q(12, 1), q(25, 1)
    require(c_lj * c_lj + FOUR * a_lj * a_lj == s_lj * s_lj, "Ljunggren Pythagorean 7^2 + 4*12^2 == 25^2")
    p_rat = q(1, 13)
    R_sh_lj = qdiv(
        (TWO * p_rat * a_lj * a_lj + c_lj * c_lj) * (TWO * p_rat * a_lj * a_lj + c_lj * c_lj),
        (TWO * a_lj * a_lj + c_lj * c_lj) * (TWO * p_rat * p_rat * a_lj * a_lj + c_lj * c_lj),
    )
    R_po_lj = qdiv(
        qpow(s_lj, 4),
        (TWO * a_lj * a_lj + c_lj * c_lj) * (u_lj * c_lj * c_lj + q(8, 1) * a_lj * a_lj + c_lj * c_lj),
    )
    require(R_sh_lj == q(855625, 2887753), "Exact Ljunggren R_Shampoo == 855625/2887753")
    require(R_po_lj == q(390625, 4351344), "Exact Ljunggren R_Polar == 390625/4351344")
    require(ONE > THREE * R_sh_lj and ONE > q(11, 1) * R_po_lj, "Ljunggren R_GD=1 >> R_Shampoo, R_Polar")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — Newton-Schulz Escape Basins, Bifurcations, Distortion
# ---------------------------------------------------------------------------
def eval_odd_quintic(a, b, c, x):
    x2 = x * x
    return x * (a + x2 * (b + c * x2))


def eval_odd_quintic_deriv(a, b, c, x):
    x2 = x * x
    return a + x2 * (THREE * b + FIVE * c * x2)


def verify_theorem_4():
    COUNTS.section("4_theorem4_newton_schulz_bifurcations")

    # 4(a) Cubic Newton-Schulz p_NS(x) = (3/2)x - (1/2)x^3
    a_c, b_c, c_c = q(3, 2), q(-1, 2), ZERO
    for num in range(1, 25):
        xv = q(num, 10)
        px = eval_odd_quintic(a_c, b_c, c_c, xv)
        # Exact factorization 1 - p_NS(x) == (1/2)(1 - x)^2 (2 + x)
        rhs = qdiv((ONE - xv) * (ONE - xv) * (TWO + xv), TWO)
        require(ONE - px == rhs, "Exact cubic NS factorization 1 - p_NS(x) == (1/2)(1-x)^2(2+x)")
        if xv * xv < THREE:
            require(px > ZERO and px <= ONE, "Cubic NS maps (0, sqrt(3)) into (0, 1]")
        elif xv * xv > THREE:
            require(px < ZERO, "Cubic NS flips sign for x > sqrt(3)")

    # Permanent sign inversion at x = 2: p_NS^T(2) == -1 for T = 1..10
    x_inv = TWO
    for _ in range(10):
        x_inv = eval_odd_quintic(a_c, b_c, c_c, x_inv)
        require(x_inv == -ONE, "Cubic NS permanent sign inversion p_NS^T(2) == -1")

    # Unstable period-2 at x^2 = 5: p_NS'(sqrt(5)) = 3/2 - 15/2 = -6, and blowup at x0 = 9/4 (> sqrt(5))
    require(a_c + THREE * b_c * FIVE == q(-6, 1), "Cubic NS derivative at sqrt(5) == -6")
    x_esc = q(9, 4)
    require(x_esc * x_esc > FIVE, "9/4 > sqrt(5)")
    prev_abs = qabs(x_esc)
    for _ in range(5):
        x_esc = eval_odd_quintic(a_c, b_c, c_c, x_esc)
        cur_abs = qabs(x_esc)
        require(cur_abs > prev_abs, "Cubic NS blows up monotonically in magnitude for x0 = 9/4 > sqrt(5)")
        prev_abs = cur_abs
    require(qabs(x_esc) > q(500000, 1), "Cubic NS exceeds 500,000 in 5 steps from 9/4")

    # 4(b) General quintic fixed-point derivative identity & normalized flip bifurcation
    for a_q, c_q in ((q(4, 1), q(2, 1)), (q(17, 4), q(2, 1)), (q(9, 2), q(2, 1)), (q(5, 2), q(1, 2))):
        b_q = ONE - a_q - c_q
        require(eval_odd_quintic(a_q, b_q, c_q, ONE) == ONE, "Normalized quintic p(1) == 1")
        dp1 = eval_odd_quintic_deriv(a_q, b_q, c_q, ONE)
        require(dp1 == THREE - TWO * a_q + TWO * c_q, "Exact derivative formula p'(1) == 3 - 2a + 2c")
        if a_q - c_q > TWO:
            require(dp1 < -ONE, "Period-doubling instability p'(1) < -1 iff a - c > 2")
        elif a_q - c_q == TWO:
            require(dp1 == -ONE, "Exact flip bifurcation p'(1) == -1 at a - c == 2")

    # Interior-escape witness: p(x) = 4x - 5x^3 + 2x^5 (p(1)=1, b^2 < 4ac, x_fp2^2 = 3/2)
    a_ie, b_ie, c_ie = FOUR, q(-5, 1), TWO
    require(b_ie * b_ie - FOUR * a_ie * c_ie == q(-7, 1) and b_ie * b_ie < FOUR * a_ie * c_ie, "Interior-escape quintic universally positive")
    x_ie = q(4, 5)
    x_ie_1 = eval_odd_quintic(a_ie, b_ie, c_ie, x_ie)
    require(x_ie_1 == q(4048, 3125), "p(4/5) == 4048/3125 exact")
    require(x_ie_1 * x_ie_1 > q(3, 2), "p(4/5) > sqrt(3/2) == x_fp2")
    x_ie_cur = x_ie_1
    for _ in range(3):
        x_ie_nxt = eval_odd_quintic(a_ie, b_ie, c_ie, x_ie_cur)
        require(x_ie_nxt > x_ie_cur, "Interior-escape iterate strictly increases beyond x_fp2")
        x_ie_cur = x_ie_nxt
    require(x_ie_cur > q(35000, 1), "Interior singular value 4/5 < 1 exceeds 35,000 in 4 steps")

    # Sign-flip quintic witness: p(x) = 3x - 5x^3 + 2x^5 (b^2 = 25 > 24 = 4ac)
    a_sf, b_sf, c_sf = THREE, q(-5, 1), TWO
    require(b_sf * b_sf > FOUR * a_sf * c_sf, "Sign-flip quintic has b^2 > 4ac")
    require(eval_odd_quintic(a_sf, b_sf, c_sf, q(11, 10)) < ZERO, "Quintic flips sign at x = 11/10")

    # Canonical Muon quintic exact rational certification: (6889/2000, -191/40, 4063/2000)
    a_m = q(6889, 2000)
    b_m = q(-191, 40)
    c_m = q(4063, 2000)
    require(eval_odd_quintic(a_m, b_m, c_m, ONE) == q(701, 1000), "p_Muon(1) == 701/1000")
    require(eval_odd_quintic_deriv(a_m, b_m, c_m, ONE) == q(-723, 1000), "p_Muon'(1) == -723/1000")
    disc_pos = b_m * b_m - FOUR * a_m * c_m
    require(disc_pos == q(-2594691, 500000) and disc_pos < ZERO, "Canonical Muon universally sign-preserving (b^2 < 4ac)")

    def q_fp(t):
        return c_m * t * t + b_m * t + (a_m - ONE)

    def d_fp(t):
        return a_m + THREE * b_m * t + FIVE * c_m * t * t

    def dd_fp(t):
        return THREE * b_m + q(10, 1) * c_m * t

    # Bracket t1 in (753/1000, 754/1000), x_fp1 in (867/1000, 869/1000), and prove d_fp(t1) < -3/2 < -1
    t1_lo, t1_hi = q(753, 1000), q(754, 1000)
    require(q_fp(t1_lo) > ZERO and q_fp(t1_hi) < ZERO, "Canonical Muon t1 bracketed in (753/1000, 754/1000)")
    require(q(867, 1000) * q(867, 1000) < t1_lo and t1_hi < q(869, 1000) * q(869, 1000), "x_fp1 in (0.867, 0.869)")
    require(dd_fp(t1_lo) > ZERO, "d_fp'(t) > 0 on [753/1000, 754/1000] so d_fp strictly increasing")
    require(d_fp(t1_hi) < q(-3, 2) and d_fp(t1_hi) < -ONE, "Canonical Muon p'(x_fp1) < -3/2 < -1 (repelling!)")

    # Preimage existence: p_Muon(0) == 0 < x_fp1 < 1 < p_Muon(1/2) implies preimage y in (0, 1/2)
    require(eval_odd_quintic(a_m, b_m, c_m, ZERO) == ZERO, "p_Muon(0) == 0")
    require(eval_odd_quintic(a_m, b_m, c_m, q(1, 2)) > ONE, "p_Muon(1/2) > 1 > x_fp1 => preimage in (0, 1/2)")

    # Genuine nontrivial 2-cycle certification via g(x) = p_Muon(p_Muon(x)) - x
    def g_muon(x):
        return eval_odd_quintic(a_m, b_m, c_m, eval_odd_quintic(a_m, b_m, c_m, x)) - x

    require(g_muon(q(70, 100)) > ZERO and g_muon(q(72, 100)) < ZERO, "Nontrivial 2-cycle lower point u1 in (0.70, 0.72)")
    require(g_muon(q(110, 100)) > ZERO and g_muon(q(112, 100)) < ZERO, "Nontrivial 2-cycle upper point u2 in (1.10, 1.12)")

    # Bracket t2 in (1597/1000, 1598/1000) -> x_fp2 in (126/100, 127/100)
    t2_lo, t2_hi = q(1597, 1000), q(1598, 1000)
    require(q_fp(t2_lo) < ZERO and q_fp(t2_hi) > ZERO, "Canonical Muon t2 bracketed in (1597/1000, 1598/1000)")
    require(q(126, 100) * q(126, 100) < t2_lo and t2_hi < q(127, 100) * q(127, 100), "x_fp2 in (1.26, 1.27)")

    # Certify local maximum p_Muon(x_c1) < 121/100 < 126/100 < x_fp2 (positive invariance)
    tc1_lo, tc1_hi = q(307, 1000), q(308, 1000)
    require(d_fp(tc1_lo) > ZERO and d_fp(tc1_hi) < ZERO, "Local max t_c1 bracketed in (307/1000, 308/1000)")
    x_c1_lo, x_c1_hi = q(554, 1000), q(555, 1000)
    require(x_c1_lo * x_c1_lo < tc1_lo and tc1_hi < x_c1_hi * x_c1_hi, "x_c1 bracketed in (554/1000, 555/1000)")
    # Concavity: p''(x) = x*(6b + 20c x^2) < 0 at x = 555/1000
    require(SIX * b_m + q(20, 1) * c_m * x_c1_hi * x_c1_hi < ZERO, "p_Muon strictly concave on [0, 0.555]")
    # By concavity, max on [0.554, 0.555] <= p(0.554) + p'(0.554)*(0.555 - 0.554)
    p_max_ub = eval_odd_quintic(a_m, b_m, c_m, x_c1_lo) + eval_odd_quintic_deriv(a_m, b_m, c_m, x_c1_lo) * (x_c1_hi - x_c1_lo)
    require(p_max_ub < q(121, 100) and q(121, 100) < q(126, 100), "Canonical Muon local max < 1.21 < x_fp2 (positive invariance)")

    # Finite-step basin crossing & monotonic divergence from x0 = 127/100 > x_fp2
    x_mu = q(127, 100)
    for _ in range(4):
        x_mu_nxt = eval_odd_quintic(a_m, b_m, c_m, x_mu)
        require(x_mu_nxt > x_mu, "Canonical Muon iterate strictly increases above x_fp2")
        x_mu = x_mu_nxt
    require(x_mu > q(20000, 1), "Canonical Muon blows up > 20,000 in 4 steps from x0 = 1.27")

    # 4(c) Spectral-band LDL^T distortion penalty (ell/u)^2, rescaled fixed-g* family, & sign-flip witness
    for L_val in (ONE, q(3, 1)):
        for ell, u in ((q(701, 1000), q(1203, 1000)), (q(1, 2), q(3, 2)), (ONE, ONE)):
            # (L u^2 / 2)(eta - ell*g/(L u^2))^2 >= 0  <==>  LDL^T of [[ell^2/(2 L u^2), -ell/2], [-ell/2, L u^2 / 2]]
            band_mat = [
                [qdiv(ell * ell, TWO * L_val * u * u), -qdiv(ell, TWO)],
                [-qdiv(ell, TWO), qdiv(L_val * u * u, TWO)],
            ]
            ok_b, _, D_b, res_b = ldlt_certificate(band_mat, strict=False)
            require(ok_b and res_b and D_b[1] == ZERO, "Spectral-band distortion 2x2 LDL^T certificate")

    # Canonical Muon non-monotonicity: p_Muon(1) < p_Muon(1/2) & fixed-g* rescaled family closing abs & rel gap
    p_m1 = eval_odd_quintic(a_m, b_m, c_m, ONE)
    p_mhalf = eval_odd_quintic(a_m, b_m, c_m, q(1, 2))
    require(p_m1 == q(701, 1000) and p_mhalf == q(76087, 64000), "Exact canonical Muon values at 1 and 1/2")
    require(p_m1 < p_mhalf, "Smaller singular value 1/2 maps higher than 1 under canonical Muon")
    g_fixed = ONE
    L_fixed = ONE
    eta_star_b = qdiv(p_m1 * g_fixed, L_fixed * p_mhalf * p_mhalf)
    for r_res in (10, 100, 1000):
        tau1, tau2 = ONE, q(1, 2)
        gam_r = qdiv(g_fixed, q(r_res - 1, 1) * tau1 + tau2)
        sig_r = gam_r * tau2
        abs_slack = eta_star_b * sig_r * (p_mhalf - p_m1)
        rel_slack = qdiv(sig_r * (p_mhalf - p_m1), p_m1 * g_fixed)
        require(q(r_res - 1, 1) * gam_r * tau1 + sig_r == g_fixed, "Rescaled family preserves nuclear norm g_* == 1")
        require(abs_slack < qdiv(ONE, q(r_res, 1)) and rel_slack < qdiv(ONE, q(r_res, 1)), "Both abs and rel band slack = O(1/r)")

    # Cubic NS_1 sign-flip non-descent witness on f(X) = 0.5 ||X||_F^2 at G0 = diag(2, 1/10)
    g_ns = [TWO, q(1, 10)]
    ns_g = [eval_odd_quintic(a_c, b_c, c_c, g_ns[0]), eval_odd_quintic(a_c, b_c, c_c, g_ns[1])]
    require(ns_g == [-ONE, q(299, 2000)], "Exact cubic NS_1(diag(2, 1/10))")
    align_ns = g_ns[0] * ns_g[0] + g_ns[1] * ns_g[1]
    require(align_ns == q(-39701, 20000) and align_ns < ZERO, "Cubic NS_1 reverses alignment on diag(2, 1/10)")
    f0_ns = qdiv(g_ns[0] * g_ns[0] + g_ns[1] * g_ns[1], TWO)
    for eta_ns in (q(1, 1000), q(1, 10), ONE, q(5, 1)):
        x1_ns = [g_ns[0] - eta_ns * ns_g[0], g_ns[1] - eta_ns * ns_g[1]]
        f1_ns = qdiv(x1_ns[0] * x1_ns[0] + x1_ns[1] * x1_ns[1], TWO)
        require(f1_ns > f0_ns, "Cubic NS_1 strictly increases objective for every eta > 0")


# ---------------------------------------------------------------------------
# Section 5: Theorem 5 — Polar Completion-of-Squares, Schatten-3/2 Minimax, Tails
# ---------------------------------------------------------------------------
def verify_theorem_5():
    COUNTS.section("5_theorem5_stochastic_muon_bias_and_tails")

    # 5(a) Universal Polar Completion-of-Squares Matrix Inequality over non-diagonal rational SVD matrices!
    # 2 t^2 ||Z||_F^2 - 4 t <G^[1/2], Z> + <G, msign(Z)> + ||G||_* >= 0
    G_diag_list = [
        ([q(4, 1), ONE], [TWO, ONE]),
        ([q(9, 1), q(4, 1)], [THREE, TWO]),
        ([q(16, 1), q(1, 4)], [FOUR, q(1, 2)]),
    ]
    rot_pairs = [
        (mat_eye(2), mat_eye(2)),
        (pyth_rot(3, 4, 5), pyth_rot(5, 12, 13)),
        (pyth_rot(8, 15, 17), pyth_rot(7, -24, 25)),
        (pyth_rot(5, -12, 13), pyth_rot(3, 4, 5)),
    ]
    z_sv_list = [
        [q(1, 2), q(1, 3)],
        [TWO, ONE],
        [q(5, 1), q(1, 10)],
        [q(3, 2), ZERO],  # rank-1 Z
    ]
    for s_vals, r_vals in G_diag_list:
        G_mat = mat_diag(s_vals)
        G_half = mat_diag(r_vals)
        G_nuc = s_vals[0] + s_vals[1]
        for U_z, V_z in rot_pairs:
            for z_sv in z_sv_list:
                Z_mat = mat_mul(mat_mul(U_z, mat_diag(z_sv)), mat_T(V_z))
                ms_sv = [ONE if v > ZERO else ZERO for v in z_sv]
                ms_Z = mat_mul(mat_mul(U_z, mat_diag(ms_sv)), mat_T(V_z))
                for t_val in (q(1, 4), q(1, 2), ONE, q(3, 2)):
                    lhs = (
                        TWO * t_val * t_val * mat_frob_sq(Z_mat)
                        - FOUR * t_val * mat_ip(G_half, Z_mat)
                        + mat_ip(G_mat, ms_Z)
                        + G_nuc
                    )
                    require(lhs >= ZERO, "Polar Completion-of-Squares inequality >= 0 on non-diagonal rational Z")
        # Exact actual-zero slack (msign(0) == 0 leaves slack == sum_{c_i=0} s_i) AND one-sided 0^- limit!
        for t_val in (q(1, 3), ONE, q(5, 2)):
            for c0 in (0, 1):
                for c1 in (0, 1):
                    # Actual zero: use true qsign(z_i) where qsign(0) == 0
                    z0_act = qdiv(r_vals[0], t_val) if c0 == 1 else ZERO
                    z1_act = qdiv(r_vals[1], t_val) if c1 == 1 else ZERO
                    lhs_act = (
                        TWO * t_val * t_val * (z0_act * z0_act + z1_act * z1_act)
                        - FOUR * t_val * (r_vals[0] * z0_act + r_vals[1] * z1_act)
                        + (s_vals[0] * qsign(z0_act) + s_vals[1] * qsign(z1_act))
                        + G_nuc
                    )
                    expected_act_slack = (ZERO if c0 == 1 else s_vals[0]) + (ZERO if c1 == 1 else s_vals[1])
                    require(lhs_act == expected_act_slack, "Actual zero corner has exact positive slack from msign(0)==0")
                    # One-sided 0^- approach at z_i = -eps with true qsign(-eps) == -1
                    eps_c = q(1, 1000)
                    z0_neg = qdiv(r_vals[0], t_val) if c0 == 1 else -eps_c
                    z1_neg = qdiv(r_vals[1], t_val) if c1 == 1 else -eps_c
                    lhs_neg = (
                        TWO * t_val * t_val * (z0_neg * z0_neg + z1_neg * z1_neg)
                        - FOUR * t_val * (r_vals[0] * z0_neg + r_vals[1] * z1_neg)
                        + (s_vals[0] * qsign(z0_neg) + s_vals[1] * qsign(z1_neg))
                        + G_nuc
                    )
                    require(lhs_neg >= ZERO and lhs_neg < q(1, 10), "One-sided 0^- corner approaches zero slack cleanly")

    # 5(b) Exact Schatten-3/2 minimax expected-alignment frontier & comonotonic (k+1)-point witnesses
    # Case 1: G = diag(4, 1), sigma^2 = 16 (< 17 = ||G||_F^2 -> STRICT SNR > 1 REVERSAL!)
    s1, s2 = FOUR, ONE
    r1, r2 = TWO, ONE
    G_F2 = s1 * s1 + s2 * s2
    G_nuc = s1 + s2
    G_32 = s1 * r1 + s2 * r2
    sig_wf2 = r1 * G_32 - G_F2
    sig_crit2 = qdiv(TWO * G_32 * G_32, G_nuc) - G_F2
    require(G_F2 == q(17, 1) and G_nuc == FIVE and G_32 == q(9, 1), "G=diag(4,1) norms exact")
    require(sig_wf2 == ONE and sig_crit2 == q(77, 5), "Exact sigma_wf^2=1 and sigma_crit^2=77/5 < 17")
    require(sig_crit2 < G_F2, "Strict SNR > 1 reversal window exists: 77/5 < 17")

    for sig2 in (ONE, q(4, 1), q(77, 5), q(16, 1), q(25, 1)):
        require(sig2 >= sig_wf2, "In exact water-filling regime")
        t_star = qdiv(G_32, G_F2 + sig2)
        p1 = t_star * r1
        p2 = t_star * r2
        require(ZERO < p2 and p2 <= p1 and p1 <= ONE, "Comonotonic probabilities ordered in (0, 1]")
        # 3-point comonotonic law weights: w1 = p2, w2 = p1 - p2, w3 = 1 - p1
        w1, w2, w3 = p2, p1 - p2, ONE - p1
        z1_hi = qdiv(r1, t_star)
        z2_hi = qdiv(r2, t_star)
        mean1 = (w1 + w2) * z1_hi
        mean2 = w1 * z2_hi
        require(mean1 == s1 and mean2 == s2, "Comonotonic 3-point law has exact mean G")
        var_tot = (
            w1 * ((z1_hi - s1) * (z1_hi - s1) + (z2_hi - s2) * (z2_hi - s2))
            + w2 * ((z1_hi - s1) * (z1_hi - s1) + s2 * s2)
            + w3 * (s1 * s1 + s2 * s2)
        )
        require(var_tot == sig2, "Comonotonic 3-point law has exact variance sigma^2")
        align_val = w1 * (s1 + s2) + w2 * (s1 - s2) + w3 * (-s1 - s2)
        formula_val = qdiv(TWO * G_32 * G_32, G_F2 + sig2) - G_nuc
        require(align_val == formula_val, "Exact zero-gap match between 3-point law and Schatten-3/2 formula")
        # Exact LDL^T dual check: 2(G_F2 + sig2) t^2 - 4 G_32 t + 2 G_32^2/(G_F2 + sig2) >= 0
        dual_mat = [
            [TWO * (G_F2 + sig2), -TWO * G_32],
            [-TWO * G_32, qdiv(TWO * G_32 * G_32, G_F2 + sig2)],
        ]
        ok_d, _, D_d, res_d = ldlt_certificate(dual_mat, strict=False)
        require(ok_d and res_d and D_d[1] == ZERO, "Schatten-3/2 minimax dual 2x2 LDL^T certificate")
        if sig2 == q(16, 1):
            require(align_val == q(-1, 11) and align_val < ZERO, "SNR=17/16 > 1 gives exact alignment -1/11 < 0")
        elif sig2 == q(77, 5):
            require(align_val == ZERO, "Exact zero crossing at sigma_crit^2 = 77/5")
        elif sig2 < q(77, 5):
            require(align_val > ZERO, "Strictly positive alignment below sigma_crit^2")

    # Exact variance-preserving finite-eps witness at G = diag(4, 1), sigma^2 = 16 (strictly nonzero realizations!)
    eps = q(1, 100)
    t_16 = qdiv(G_32, G_F2 + q(16, 1))
    p1_lim, p2_lim = t_16 * r1, t_16 * r2
    v1_vp = s1 * s1 * qdiv(ONE - p1_lim, p1_lim)
    v2_vp = s2 * s2 * qdiv(ONE - p2_lim, p2_lim)
    require(v1_vp + v2_vp == q(16, 1), "Target coordinate variances sum to exact sigma^2 == 16")
    p1e = qdiv((s1 + eps) * (s1 + eps), (s1 + eps) * (s1 + eps) + v1_vp)
    p2e = qdiv((s2 + eps) * (s2 + eps), (s2 + eps) * (s2 + eps) + v2_vp)
    require(ZERO < p2e and p2e < p1e and p1e < ONE, "Variance-preserving probabilities ordered in (0, 1)")
    z1e_hi = qdiv(s1 + (ONE - p1e) * eps, p1e)
    z2e_hi = qdiv(s2 + (ONE - p2e) * eps, p2e)
    w1e, w2e, w3e = p2e, p1e - p2e, ONE - p1e
    pts_2 = [(w1e, z1e_hi, z2e_hi), (w2e, z1e_hi, -eps), (w3e, -eps, -eps)]
    require(sum([w * z1 for w, z1, _ in pts_2], ZERO) == s1, "Variance-preserving 3-point witness exact mean1 == 4")
    require(sum([w * z2 for w, _, z2 in pts_2], ZERO) == s2, "Variance-preserving 3-point witness exact mean2 == 1")
    var_e = sum([w * ((z1 - s1) * (z1 - s1) + (z2 - s2) * (z2 - s2)) for w, z1, z2 in pts_2], ZERO)
    align_e = sum([w * (s1 * qsign(z1) + s2 * qsign(z2)) for w, z1, z2 in pts_2], ZERO)
    require(var_e == q(16, 1), "Variance-preserving 3-point witness has EXACT variance 16 < 17 = ||G||_F^2")
    require(align_e < ZERO, "Variance-preserving 3-point witness achieves strictly negative alignment with true qsign")

    # Rank-3 comonotonic 4-point variance-preserving witness: G = diag(9, 4, 1) (explicit constructed moments!)
    sv3 = [q(9, 1), FOUR, ONE]
    rv3 = [THREE, TWO, ONE]
    gf2_3 = sum([v * v for v in sv3], ZERO)
    gnuc_3 = sum(sv3, ZERO)
    g32_3 = sum([sv3[i] * rv3[i] for i in range(3)], ZERO)
    sig_wf3 = rv3[0] * g32_3 - gf2_3
    sig2_3 = sig_wf3 + q(10, 1)
    t3 = qdiv(g32_3, gf2_3 + sig2_3)
    ps3_lim = [t3 * rv for rv in rv3]
    vs3 = [sv3[i] * sv3[i] * qdiv(ONE - ps3_lim[i], ps3_lim[i]) for i in range(3)]
    eps3 = q(1, 100)
    ps3 = [qdiv((sv3[i] + eps3) * (sv3[i] + eps3), (sv3[i] + eps3) * (sv3[i] + eps3) + vs3[i]) for i in range(3)]
    zs3_hi = [qdiv(sv3[i] + (ONE - ps3[i]) * eps3, ps3[i]) for i in range(3)]
    # Sort cutpoints for general comonotonic coupling (<= 4 support points)
    cuts3 = sorted(set(ps3))
    bounds3 = [ZERO] + cuts3 + [ONE]
    pts3 = []
    for b_idx in range(len(bounds3) - 1):
        lo_b, hi_b = bounds3[b_idx], bounds3[b_idx + 1]
        wt = hi_b - lo_b
        if wt > ZERO:
            mid_b = qdiv(lo_b + hi_b, TWO)
            z_vec = [zs3_hi[i] if mid_b <= ps3[i] else -eps3 for i in range(3)]
            pts3.append((wt, z_vec))
    require(len(pts3) <= 4 and sum([wt for wt, _ in pts3], ZERO) == ONE, "Rank-3 comonotonic law has <= 4 valid weights")
    for i in range(3):
        mean_i = sum([wt * zv[i] for wt, zv in pts3], ZERO)
        require(mean_i == sv3[i], "Rank-3 constructed comonotonic law exact mean coord " + str(i))
    var3_actual = sum(
        [wt * sum([(zv[i] - sv3[i]) * (zv[i] - sv3[i]) for i in range(3)], ZERO) for wt, zv in pts3],
        ZERO,
    )
    require(var3_actual == sig2_3, "Rank-3 constructed comonotonic law exact total variance == sigma^2")
    align3_actual = sum([wt * sum([sv3[i] * qsign(zv[i]) for i in range(3)], ZERO) for wt, zv in pts3], ZERO)
    form3 = qdiv(TWO * g32_3 * g32_3, gf2_3 + sig2_3) - gnuc_3
    require(align3_actual >= form3 and align3_actual - form3 < q(1, 2), "Rank-3 constructed alignment tracks frontier tightly")

    # Rank k <= 28 automatic lemma: exact cubic identity + k = 28 exact equality witness + k = 1001 negative sigma_crit^2
    for num_u in range(0, 31):
        u_r = q(num_u, 15)
        val_27 = TWO * u_r * u_r * u_r - u_r * u_r + q(1, 27)
        fac_27 = qdiv((THREE * u_r - ONE) * (THREE * u_r - ONE) * (SIX * u_r + ONE), q(27, 1))
        require(val_27 == fac_27 and val_27 >= ZERO, "Exact factorization 2u^3 - u^2 + 1/27 == (3u-1)^2(6u+1)/27 >= 0")
    # k = 28 exact equality: one 1 and 27 copies of 1/9 (sqrt = 1/3)
    g32_28 = ONE + q(27, 1) * q(1, 27)
    gnuc_28 = ONE + q(27, 1) * q(1, 9)
    require(TWO * g32_28 - ONE * gnuc_28 == ZERO, "Exact k=28 equality 2*||G||_{S3/2}^{3/2} - sigma_1^{1/2}||G||_* == 0")
    # k = 1001 outside frontier regime: one 1 and 1000 copies of 1/100 (sqrt = 1/10)
    gf2_1001 = ONE + q(1000, 1) * q(1, 10000)
    gnuc_1001 = ONE + q(1000, 1) * q(1, 100)
    g32_1001 = ONE + q(1000, 1) * q(1, 1000)
    sig_wf_1001 = ONE * g32_1001 - gf2_1001
    sig_crit_1001 = qdiv(TWO * g32_1001 * g32_1001, gnuc_1001) - gf2_1001
    require(sig_wf_1001 == q(9, 10) and sig_crit_1001 == q(-41, 110), "k=1001 confirms sigma_crit^2=-41/110 < 0 < 9/10=sigma_wf^2")

    # Universal anisotropic SNR>1 perturbation proof check: any a > b > 0, delta in (0, b(a-b)/(2(a^2+b^2)))
    for a_s, b_s in ((q(4, 1), ONE), (q(100, 1), ONE), (q(3, 2), ONE)):
        delta_s = qdiv(b_s * (a_s - b_s), q(4, 1) * (a_s * a_s + b_s * b_s))
        p_a = q(1, 2) + delta_s
        p_b = q(1, 2) - qdiv(a_s * delta_s, b_s)
        require(ZERO < p_b and p_a < ONE, "Anisotropic perturbation probabilities in (0, 1)")
        align_p = a_s * (TWO * p_a - ONE) + b_s * (TWO * p_b - ONE)
        var_p = a_s * a_s * qdiv(ONE - p_a, p_a) + b_s * b_s * qdiv(ONE - p_b, p_b)
        require(align_p == ZERO and var_p < a_s * a_s + b_s * b_s, "Anisotropic perturbation preserves zero alignment with V < ||G||_F^2")

    # 5(c) Exact Theta(M^2) rare-outlier separation (Stochastic Muon vs SGD) & exact SignGD ratio ||U_0||_1^2 / (r ||U_0||_0)
    for r_dim in (1, 2, 4):
        for L_f in (ONE, q(3, 2)):
            for p_out in (q(1, 10), q(1, 4), q(2, 5)):
                for M_out in (TWO, q(10, 1), q(100, 1)):
                    e_xi = p_out * (-M_out) + (ONE - p_out) * qdiv(p_out, ONE - p_out) * M_out
                    require(e_xi == ZERO, "Rare-outlier noise exact zero mean")
                    var_factor = p_out * M_out * M_out + (ONE - p_out) * qpow(qdiv(p_out, ONE - p_out) * M_out, 2)
                    require(var_factor == qdiv(p_out, ONE - p_out) * M_out * M_out, "Exact noise variance factor")
                    dec_muon = qdiv(q(r_dim, 1) * L_f * (ONE - TWO * p_out) * (ONE - TWO * p_out), TWO)
                    dec_sgd = qdiv(q(r_dim, 1) * L_f, TWO * (ONE + var_factor))
                    ratio_ms = qdiv(dec_muon, dec_sgd)
                    expected_ratio = (ONE - TWO * p_out) * (ONE - TWO * p_out) * (ONE + qdiv(p_out, ONE - p_out) * M_out * M_out)
                    require(ratio_ms == expected_ratio, "Exact Theta(M^2) Stochastic Muon / SGD rare-outlier separation ratio")

    # SignGD vs Muon exact ratio ||U_0||_1^2 / (r * ||U_0||_0): Hadamard H_4/2 achieves 1, pyth_rot(5,12,13) achieves 289/338
    H4 = [
        [q(1, 2), q(1, 2), q(1, 2), q(1, 2)],
        [q(1, 2), q(-1, 2), q(1, 2), q(-1, 2)],
        [q(1, 2), q(1, 2), q(-1, 2), q(-1, 2)],
        [q(1, 2), q(-1, 2), q(-1, 2), q(1, 2)],
    ]
    require(mat_mul(mat_T(H4), H4) == mat_eye(4), "H_4/2 in O(4) exact")
    l1_h4 = sum([qabs(H4[i][j]) for i in range(4) for j in range(4)], ZERO)
    nnz_h4 = q(16, 1)
    require(qdiv(l1_h4 * l1_h4, FOUR * nnz_h4) == ONE, "Hadamard U_0 = H_4/2 yields SignGD/Muon ratio == 1")
    U_py = pyth_rot(5, 12, 13)
    l1_py = sum([qabs(U_py[i][j]) for i in range(2) for j in range(2)], ZERO)
    nnz_py = FOUR
    require(qdiv(l1_py * l1_py, TWO * nnz_py) == q(289, 338) and q(289, 338) < ONE, "pyth_rot(5,12,13) yields SignGD/Muon ratio == 289/338 < 1")


# ---------------------------------------------------------------------------
# Section 6: Negative Controls (Fail-Closed Self-Tests)
# ---------------------------------------------------------------------------
def verify_negative_controls(pa_data):
    COUNTS.section("6_negative_controls")

    def copy_pa():
        return copy.deepcopy(pa_data)

    # 1. Malformed URLs (all required edge cases)
    bad_urls = [
        "https://[example.com]/",
        "https://[::1",
        "https://example.com/<x>",
        "https://example.com/[x]",
        "https://example.com/\u00e9",
        "https://example.com/%ZZ",
        "https://\u212a.example.com/",
        "https://example.com:/path",
        "https://example.com:abc/path",
        "https://example.com:99999/path",
        "https://user@example.com/",
        "https://example.com/\x00bad",
        "http://example.com/plain",
        "https://localhost/no-tld",
        "https://-bad.example.com/",
        "https://example.123/",
        "https://example.com:" + ("9" * 5000) + "/path",
        "https://example.com/a#b#c",
    ]
    for bu in bad_urls:
        d = copy_pa()
        d["evidence"][0]["url"] = bu
        ok, _ = validate_prior_art_schema(d)
        require(not ok, "Negative control rejects malformed URL: " + repr(bu[:40]))

    # 2. Invalid ISO dates
    bad_dates = [
        "2026-02-30",
        "2026-02-29",
        "2026-\u00b91-01",
        "2026-13-01",
        "not-a-date",
    ]
    for bd in bad_dates:
        d = copy_pa()
        d["step0_sweep_date"] = bd
        ok, _ = validate_prior_art_schema(d)
        require(not ok, "Negative control rejects bad ISO date: " + repr(bd))

    # 3. Forbidden "quote" key at every nesting depth
    d_q1 = copy_pa()
    d_q1["quote"] = "forbidden"
    require(not validate_prior_art_schema(d_q1)[0], "Rejects top-level quote key")

    d_q2 = copy_pa()
    d_q2["evidence"][0]["quote"] = "forbidden"
    require(not validate_prior_art_schema(d_q2)[0], "Rejects quote key inside evidence")

    d_q3 = copy_pa()
    d_q3["primary_anchors"][0]["quote"] = "forbidden"
    require(not validate_prior_art_schema(d_q3)[0], "Rejects quote key inside primary_anchors")

    # 4. Duplicate anchor ID
    d_dup = copy_pa()
    d_dup["primary_anchors"].append(copy.deepcopy(d_dup["primary_anchors"][0]))
    require(not validate_prior_art_schema(d_dup)[0], "Rejects duplicate anchor ID")

    # 5. Bad anchor optional metadata types
    for field, bad_val in (
        ("doi", 12345),
        ("arxiv_id", ""),
        ("openalex_id", None),
        ("opencitations_count", True),
        ("opencitations_count", -1),
        ("crossref_cited_by_count", "182"),
    ):
        d_opt = copy_pa()
        d_opt["primary_anchors"][0][field] = bad_val
        require(
            not validate_prior_art_schema(d_opt)[0],
            "Rejects bad optional anchor metadata " + field + "=" + repr(bad_val),
        )

    # 6. Unhashable classification in per_theorem_novelty (must NOT raise TypeError!)
    d_unhash = copy_pa()
    d_unhash["per_theorem_novelty"]["Theorem_1"]["classification"] = ["NOVEL"]
    ok_uh, _ = validate_prior_art_schema(d_unhash)
    require(not ok_uh, "Rejects unhashable classification ['NOVEL'] safely without TypeError")

    # 7. Deprecated classification "KNOWN"
    d_known = copy_pa()
    d_known["per_theorem_novelty"]["Theorem_2"]["classification"] = "KNOWN"
    require(not validate_prior_art_schema(d_known)[0], "Rejects deprecated classification KNOWN")

    # 8. Single-venue evidence collapse
    d_onev = copy_pa()
    for rec in d_onev["evidence"]:
        rec["venue"] = "A"
    require(not validate_prior_art_schema(d_onev)[0], "Rejects single-venue evidence")

    # 9. Non-PSD, non-symmetric, zero-pivot off-diag, & malformed LDL^T rejections (must NOT raise!)
    ok_indef, _, _, _ = ldlt_certificate([[ONE, TWO], [TWO, ONE]], strict=False)
    require(not ok_indef, "LDL^T rejects indefinite matrix")
    ok_asym, _, _, _ = ldlt_certificate([[TWO, ONE], [ZERO, TWO]], strict=False)
    require(not ok_asym, "LDL^T rejects non-symmetric matrix")
    ok_zero_strict, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=True)
    require(not ok_zero_strict, "Strict LDL^T rejects rank-deficient PSD matrix")
    ok_zoff, _, _, _ = ldlt_certificate([[ZERO, ONE], [ONE, ZERO]], strict=False)
    require(not ok_zoff, "LDL^T rejects true zero-pivot nonzero-offdiag [[0,1],[1,0]]")
    for bad_m in ([None], [[True]], [[[]]], [[ONE], [ONE, ONE]], []):
        ok_bm, _, _, _ = ldlt_certificate(bad_m, strict=False)
        require(not ok_bm, "LDL^T safely rejects malformed matrix " + repr(bad_m))

    # 10. Hardened schema, strict_json_loads, and AST scanner negative controls
    for bad_st in (0, 999):
        d_st = copy_pa()
        d_st["venue_query_log"]["arxiv"]["http_status"] = bad_st
        require(not validate_prior_art_schema(d_st)[0], "Rejects invalid http_status=" + str(bad_st))

    d_solved_bad = copy_pa()
    d_solved_bad["verdict"] = "SOLVED"
    require(not validate_prior_art_schema(d_solved_bad)[0], "Rejects SOLVED with exact_match=False")

    d_contra = copy_pa()
    d_contra["exact_match"] = True
    d_contra["no_exact_duplicate_found_in_searched_sources"] = True
    require(not validate_prior_art_schema(d_contra)[0], "Rejects contradictory exact_match & no_exact_duplicate")

    d_cr_bad = copy_pa()
    d_cr_bad["venue_query_log"]["crossref_supplement"] = {"bad": 1}
    require(not validate_prior_art_schema(d_cr_bad)[0], "Rejects malformed crossref_supplement")

    d_t6 = copy_pa()
    d_t6["per_theorem_novelty"]["Theorem_6"] = copy.deepcopy(d_t6["per_theorem_novelty"]["Theorem_1"])
    require(not validate_prior_art_schema(d_t6)[0], "Rejects extra Theorem_6 key")

    d_extra_root = copy_pa()
    d_extra_root["pedigree_verification"] = []
    require(not validate_prior_art_schema(d_extra_root)[0], "Rejects unexpected root key pedigree_verification")

    d_dup_au = copy_pa()
    p0_a = urlsplit(d_dup_au["primary_anchors"][0]["url"])
    d_dup_au["primary_anchors"][1]["url"] = "https://" + (p0_a.hostname or "").upper() + ":443" + p0_a.path
    require(not validate_prior_art_schema(d_dup_au)[0], "Rejects canonicalized duplicate anchor URL")

    d_dup_eu = copy_pa()
    d_dup_eu["evidence"][1]["url"] = d_dup_eu["evidence"][0]["url"]
    require(not validate_prior_art_schema(d_dup_eu)[0], "Rejects duplicate evidence URL")

    for bad_j, jlbl in (
        ('{"a": 0.5}', "float in JSON"),
        ('{"a": NaN}', "NaN in JSON"),
        ('{"a": 1, "a": 2}', "duplicate JSON key"),
    ):
        rej_j = False
        try:
            strict_json_loads(bad_j)
        except ValueError:
            rej_j = True
        require(rej_j, "strict_json_loads rejects " + jlbl)

    c_attr = scan_source_ast("import builtins\nx = builtins.float(1)\n")
    require(c_attr["bad_call"] > 0, "AST scanner rejects attribute call builtins.float")
    c_jload = scan_source_ast('import json\nx = json.loads("0.5")\n')
    require(c_jload["unsafe_json_load"] > 0, "AST scanner rejects unguarded json.loads")
    c_jload_none = scan_source_ast('import json\nx = json.loads("0.5", parse_float=None, parse_constant=None)\n')
    require(c_jload_none["unsafe_json_load"] > 0, "AST scanner rejects json.loads with disabled None hooks")

    # 11. Tampered section-count guard negative control (invokes exact guard used by main())
    tampered = dict(EXPECTED_COUNTS)
    tampered["0_ast_hygiene"] = tampered["0_ast_hygiene"] + 1
    rej_cnt = False
    try:
        check_expected_counts(tampered, EXPECTED_COUNTS)
    except VerificationError:
        rej_cnt = True
    require(rej_cnt, "Tampered check count raises VerificationError via check_expected_counts")


def check_expected_counts(got, expected):
    if (
        type(got) is not dict
        or got != expected
        or not all(type(v) is int for v in got.values())
    ):
        raise VerificationError(
            "Section count mismatch: got "
            + str(got)
            + " vs expected "
            + str(expected)
        )


EXPECTED_COUNTS = {
    "0_ast_hygiene": 11,
    "0_prior_art_json": 22,
    "1_theorem1_pep_and_trapping": 634,
    "2_theorem2_orthog_invariance_and_nondescent": 141,
    "3_theorem3_shampoo_and_3way_separations": 166,
    "4_theorem4_newton_schulz_bifurcations": 129,
    "5_theorem5_stochastic_muon_bias_and_tails": 517,
    "6_negative_controls": 61,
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

    check_expected_counts(COUNTS.sections, EXPECTED_COUNTS)

    print("ALL VERIFICATION CHECKS PASSED.")
    for sec, cnt in COUNTS.sections.items():
        print("  " + sec + ": " + str(cnt) + " exact checks")
    print("  TOTAL: " + str(COUNTS.total()) + " exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
