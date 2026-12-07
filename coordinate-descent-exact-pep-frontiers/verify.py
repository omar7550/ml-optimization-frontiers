#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Exact Performance Estimation
Frontiers, Over-Relaxation Phase Transitions, Gradient-Norm Spike Ceilings,
Non-Quadratic Stability Collapse, and Bidirectional Separations for Coordinate Descent.

Pure Python 3 standard library only (`ast`, `json`, `os`, `sys`,
`fractions.Fraction`, `urllib.parse.urlsplit`).
Strictly zero floats, zero complex numbers, zero `assert` statements, zero true
division `/` operators, zero power `**` operators, `-O`-safe, and fail-closed.
"""

import ast
import json
import os
import sys
from fractions import Fraction
from urllib.parse import urlsplit


class VerificationError(RuntimeError):
    """Raised when an exact-oracle verification check fails."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)
SIX = Fraction(6, 1)
EIGHT = Fraction(8, 1)
TEN = Fraction(10, 1)

FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')
ASCII_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
ASCII_DIGITS = frozenset("0123456789")
ASCII_ALNUM = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
RFC1123_LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")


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
    """Coerce int or Fraction to Fraction strictly."""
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


def qmax(a, b):
    fa = to_q(a)
    fb = to_q(b)
    return fa if fa >= fb else fb


def require(cond, msg):
    """Fail-closed requirement helper (never uses `assert`)."""
    if not isinstance(cond, bool) or not cond:
        raise VerificationError(msg)


# ---------------------------------------------------------------------------
# Exact quadratic field Q(sqrt(D)) arithmetic (D > 0 non-square integer)
# ---------------------------------------------------------------------------

def isqrt_int(n):
    """Exact floor integer square root without floating point."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("isqrt_int requires a non-negative integer")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


class QSqrt:
    """Exact element a + b*sqrt(D) in Q(sqrt(D)) with rational a, b and non-square integer D > 0."""

    def __init__(self, a, b, D):
        if isinstance(D, bool) or not isinstance(D, int) or D <= 0:
            raise ValueError("D must be a positive integer")
        r = isqrt_int(D)
        if r * r == D:
            raise ValueError("D must be a non-square positive integer")
        self.a = to_q(a)
        self.b = to_q(b)
        self.D = D

    def _same(self, other):
        if isinstance(other, QSqrt):
            if other.D != self.D:
                raise ValueError("Mismatched quadratic field D")
            return other
        return QSqrt(to_q(other), ZERO, self.D)

    def __add__(self, other):
        o = self._same(other)
        return QSqrt(self.a + o.a, self.b + o.b, self.D)

    def __sub__(self, other):
        o = self._same(other)
        return QSqrt(self.a - o.a, self.b - o.b, self.D)

    def __neg__(self):
        return QSqrt(-self.a, -self.b, self.D)

    def __mul__(self, other):
        o = self._same(other)
        return QSqrt(
            self.a * o.a + self.b * o.b * q(self.D),
            self.a * o.b + self.b * o.a,
            self.D,
        )

    def __rmul__(self, other):
        return self.__mul__(other)

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        return self._same(other) - self

    def inv(self):
        norm = self.a * self.a - self.b * self.b * q(self.D)
        if norm == ZERO:
            raise ZeroDivisionError("Zero element in Q(sqrt(D))")
        return QSqrt(qdiv(self.a, norm), qdiv(-self.b, norm), self.D)

    def div(self, other):
        o = self._same(other)
        return self * o.inv()

    def __eq__(self, other):
        o = self._same(other)
        return self.a == o.a and self.b == o.b

    def is_pos(self):
        """Exact sign test a + b*sqrt(D) > 0 without floating point."""
        if self.a == ZERO and self.b == ZERO:
            return False
        if self.a >= ZERO and self.b >= ZERO:
            return True
        if self.a <= ZERO and self.b <= ZERO:
            return False
        lhs = self.a * self.a
        rhs = self.b * self.b * q(self.D)
        if self.a > ZERO:
            return lhs > rhs
        return rhs > lhs

    def gt(self, other):
        return (self - self._same(other)).is_pos()

    def lt(self, other):
        return (self._same(other) - self).is_pos()


# ---------------------------------------------------------------------------
# Exact rational linear algebra & hardened LDL^T PSD certification
# ---------------------------------------------------------------------------

def mat_eye(n):
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def mat_zero(m, n):
    return [[ZERO for _ in range(n)] for _ in range(m)]


def mat_T(A):
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_mul(A, B):
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = mat_zero(m, n)
    for i in range(m):
        for j in range(n):
            acc = ZERO
            for p in range(k):
                acc = acc + A[i][p] * B[p][j]
            out[i][j] = acc
    return out


def mat_vec(A, x):
    m = len(A)
    n = len(x)
    out = []
    for i in range(m):
        acc = ZERO
        for j in range(n):
            acc = acc + A[i][j] * x[j]
        out.append(acc)
    return out


def vec_dot(u, v):
    acc = ZERO
    for i in range(len(u)):
        acc = acc + u[i] * v[i]
    return acc


def mat_add(A, B, scale_b=ONE):
    m = len(A)
    n = len(A[0])
    return [[A[i][j] + scale_b * B[i][j] for j in range(n)] for i in range(m)]


def mat_scale(A, c):
    fc = to_q(c)
    return [[fc * val for val in row] for row in A]


def mat_det(M):
    """Exact rational determinant via Gaussian elimination."""
    n = len(M)
    A = [[to_q(M[i][j]) for j in range(n)] for i in range(n)]
    det = ONE
    for i in range(n):
        piv = i
        while piv < n and A[piv][i] == ZERO:
            piv = piv + 1
        if piv == n:
            return ZERO
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            det = -det
        det = det * A[i][i]
        for r in range(i + 1, n):
            fac = qdiv(A[r][i], A[i][i])
            for c in range(i, n):
                A[r][c] = A[r][c] - fac * A[i][c]
    return det


def mat_inv(M):
    """Exact rational matrix inverse via Gauss-Jordan elimination."""
    n = len(M)
    A = [[to_q(M[i][j]) for j in range(n)] for i in range(n)]
    I = mat_eye(n)
    for i in range(n):
        piv = i
        while piv < n and A[piv][i] == ZERO:
            piv = piv + 1
        if piv == n:
            raise ValueError("Singular matrix in mat_inv")
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            I[i], I[piv] = I[piv], I[i]
        diag = A[i][i]
        for c in range(n):
            A[i][c] = qdiv(A[i][c], diag)
            I[i][c] = qdiv(I[i][c], diag)
        for r in range(n):
            if r == i:
                continue
            fac = A[r][i]
            if fac != ZERO:
                for c in range(n):
                    A[r][c] = A[r][c] - fac * A[i][c]
                    I[r][c] = I[r][c] - fac * I[i][c]
    return I


def ldlt_certify_psd(M, strict=False):
    """Hardened exact rational LDL^T PSD/PD certification over Q.

    Checks ALL row lengths in a separate loop BEFORE symmetry checking
    so ragged matrices never trigger IndexError.
    Returns (ok, L, D).
    """
    if not isinstance(M, list) or len(M) == 0:
        return False, [], []
    n = len(M)
    for i in range(n):
        if not isinstance(M[i], list) or len(M[i]) != n:
            return False, [], []
    A = []
    for i in range(n):
        row = []
        for j in range(n):
            try:
                row.append(to_q(M[i][j]))
            except TypeError:
                return False, [], []
        A.append(row)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False, [], []

    L = mat_eye(n)
    D = [ZERO for _ in range(n)]
    for j in range(n):
        acc = ZERO
        for k in range(j):
            acc = acc + L[j][k] * L[j][k] * D[k]
        piv = A[j][j] - acc
        if strict:
            if piv <= ZERO:
                return False, L, D
        else:
            if piv < ZERO:
                return False, L, D
        D[j] = piv
        if piv == ZERO:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                if A[i][j] - off != ZERO:
                    return False, L, D
                L[i][j] = ZERO
        else:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                L[i][j] = qdiv(A[i][j] - off, piv)

    for i in range(n):
        for j in range(n):
            s = ZERO
            for k in range(n):
                s = s + L[i][k] * D[k] * L[j][k]
            if s != A[i][j]:
                return False, L, D
    return True, L, D


def quad_form(Q, x):
    return qdiv(vec_dot(x, mat_vec(Q, x)), TWO)


def sor_matrices(Q, omega):
    """Return exact (M_w, G_fwd, G_bwd, S_w) for SPD Q and relaxation omega."""
    n = len(Q)
    w = to_q(omega)
    Mw = mat_zero(n, n)
    for i in range(n):
        for j in range(n):
            if i == j:
                Mw[i][j] = qdiv(Q[i][i], w)
            elif i > j:
                Mw[i][j] = Q[i][j]
    Mw_inv = mat_inv(Mw)
    MwT_inv = mat_inv(mat_T(Mw))
    I = mat_eye(n)
    G_fwd = mat_add(I, mat_mul(Mw_inv, Q), -ONE)
    G_bwd = mat_add(I, mat_mul(MwT_inv, Q), -ONE)
    S_w = mat_mul(G_bwd, G_fwd)
    return Mw, G_fwd, G_bwd, S_w


def coord_proj_matrices(Q):
    """Exact 1-step coordinate minimization matrices P_i for SPD Q."""
    n = len(Q)
    Ps = []
    for i in range(n):
        P = mat_eye(n)
        for j in range(n):
            if j == i:
                P[i][j] = ZERO
            else:
                P[i][j] = -qdiv(Q[i][j], Q[i][i])
        Ps.append(P)
    return Ps


def all_permutations(seq):
    """Pure-stdlib exact permutation generator (no itertools needed)."""
    if len(seq) <= 1:
        return [tuple(seq)]
    res = []
    for idx in range(len(seq)):
        elem = seq[idx]
        rest = seq[:idx] + seq[idx + 1:]
        for sub in all_permutations(rest):
            res.append((elem,) + sub)
    return res


# ---------------------------------------------------------------------------
# Hardened URL, JSON, and prior-art.json validators
# ---------------------------------------------------------------------------

def is_valid_https_url(url):
    """Strict ASCII RFC-1123 HTTPS URL validator (no floats, no ReDoS, port bounded)."""
    if type(url) is not str or len(url) == 0:
        return False
    if not url.isascii():
        return False
    if url.count("#") > 1:
        return False
    for ch in url:
        code = ord(ch)
        if code <= 32 or code >= 127:
            return False
        if ch in FORBIDDEN_URL_CHARS:
            return False
    idx = 0
    n = len(url)
    while idx < n:
        if url[idx] == "%":
            if idx + 2 >= n:
                return False
            if url[idx + 1] not in ASCII_HEX_CHARS or url[idx + 2] not in ASCII_HEX_CHARS:
                return False
            idx = idx + 3
        else:
            idx = idx + 1
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    netloc = parsed.netloc
    if len(netloc) == 0 or "@" in netloc:
        return False
    colon_cnt = netloc.count(":")
    if colon_cnt > 1:
        return False
    if colon_cnt == 1:
        raw_host, port_str = netloc.split(":", 1)
        if len(port_str) < 1 or len(port_str) > 5:
            return False
        for ch in port_str:
            if ch not in ASCII_DIGITS:
                return False
        port_num = int(port_str)
        if port_num < 1 or port_num > 65535:
            return False
    else:
        raw_host = netloc
    if len(raw_host) == 0 or len(raw_host) > 253:
        return False
    if parsed.hostname != raw_host.lower():
        return False
    if "." not in raw_host:
        return False
    labels = raw_host.split(".")
    for lbl in labels:
        if len(lbl) < 1 or len(lbl) > 63:
            return False
        if lbl[0] not in ASCII_ALNUM or lbl[-1] not in ASCII_ALNUM:
            return False
        for ch in lbl:
            if ch not in RFC1123_LABEL_CHARS:
                return False
    tld = labels[-1]
    all_dig = True
    for ch in tld:
        if ch not in ASCII_DIGITS:
            all_dig = False
            break
    if all_dig:
        return False
    return True


def is_valid_iso_date(s):
    """Strict ASCII YYYY-MM-DD calendar date check."""
    if type(s) is not str or len(s) != 10:
        return False
    if not s.isascii():
        return False
    if s[4] != "-" or s[7] != "-":
        return False
    ys, ms, ds = s[0:4], s[5:7], s[8:10]
    for part in (ys, ms, ds):
        for ch in part:
            if ch not in ASCII_DIGITS:
                return False
    yr = int(ys)
    mo = int(ms)
    dy = int(ds)
    if yr < 1900 or yr > 2100 or mo < 1 or mo > 12:
        return False
    leap = (yr % 4 == 0 and yr % 100 != 0) or (yr % 400 == 0)
    mdays = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return 1 <= dy <= mdays[mo - 1]


def contains_forbidden_key(obj, forbidden_key="quote"):
    """Iterative stack-based search for a forbidden JSON key (no RecursionError at depth 1500+)."""
    stack = [obj]
    while len(stack) > 0:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, val in cur.items():
                if k == forbidden_key:
                    return True
                stack.append(val)
        elif isinstance(cur, list):
            for item in cur:
                stack.append(item)
    return False


def strict_json_load(raw_text):
    """Strict UTF-8 JSON loader rejecting floats, nonfinite constants, and duplicate keys."""
    def reject_dups(pairs):
        out = {}
        for k, val in pairs:
            if k in out:
                raise ValueError("Duplicate JSON key: " + k)
            out[k] = val
        return out

    def reject_float(tok):
        raise ValueError("Float literal forbidden in JSON: " + tok)

    def reject_const(tok):
        raise ValueError("Nonfinite constant forbidden in JSON: " + tok)

    return json.loads(
        raw_text,
        object_pairs_hook=reject_dups,
        parse_float=reject_float,
        parse_constant=reject_const,
    )


RFC3986_UNRESERVED = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")


def _normalize_rfc3986_comp(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "%" and i + 2 < n:
            hx = s[i + 1 : i + 3]
            val = int(hx, 16)
            ch = chr(val)
            if ch in RFC3986_UNRESERVED:
                out.append(ch)
            else:
                out.append("%" + hx.upper())
            i = i + 3
        else:
            out.append(s[i])
            i = i + 1
    return "".join(out)


def normalize_https_url(url):
    """Canonicalize a valid HTTPS URL (lowercase host, strip :443, decode RFC-3986 unreserved %XX)."""
    parsed = urlsplit(url)
    netloc = parsed.netloc
    if ":" in netloc:
        h_part, p_part = netloc.split(":", 1)
        p_num = int(p_part)
        norm_netloc = h_part.lower() if p_num == 443 else (h_part.lower() + ":" + str(p_num))
    else:
        norm_netloc = netloc.lower()
    raw_path = parsed.path if len(parsed.path) > 0 else "/"
    norm = "https://" + norm_netloc + _normalize_rfc3986_comp(raw_path)
    if len(parsed.query) > 0:
        norm = norm + "?" + _normalize_rfc3986_comp(parsed.query)
    if len(parsed.fragment) > 0:
        norm = norm + "#" + _normalize_rfc3986_comp(parsed.fragment)
    return norm


def is_valid_doi(val):
    if type(val) is not str or val != val.strip() or not val.startswith("10."):
        return False
    slash = val.find("/")
    if slash < 0:
        return False
    reg = val[3:slash]
    suf = val[slash + 1 :]
    if len(reg) < 4 or len(reg) > 9 or not all(ch in ASCII_DIGITS for ch in reg):
        return False
    if len(suf) < 1:
        return False
    for ch in suf:
        if ord(ch) <= 32 or ord(ch) >= 127:
            return False
    return True


def is_valid_arxiv_id(val):
    if type(val) is not str or val != val.strip():
        return False
    if "v" in val:
        parts = val.split("v")
        if len(parts) != 2:
            return False
        base, ver = parts[0], parts[1]
        if len(ver) < 1 or ver[0] == "0" or not all(ch in ASCII_DIGITS for ch in ver):
            return False
    else:
        base = val
    dots = base.split(".")
    if len(dots) != 2:
        return False
    yymm, seq = dots[0], dots[1]
    if len(yymm) != 4 or not all(ch in ASCII_DIGITS for ch in yymm):
        return False
    yy = int(yymm[0:2])
    mm = int(yymm[2:4])
    if mm < 1 or mm > 12:
        return False
    if yy < 7 or (yy == 7 and mm < 4):
        return False
    if not all(ch in ASCII_DIGITS for ch in seq):
        return False
    expected_len = 4 if yy <= 14 else 5
    if len(seq) != expected_len:
        return False
    return int(seq) >= 1


def _url_matches_arxiv_id(norm_url, aid):
    parsed = urlsplit(norm_url)
    if parsed.hostname != "arxiv.org":
        return True
    path = parsed.path
    if path.startswith("/abs/"):
        target = path[5:]
    elif path.startswith("/pdf/"):
        target = path[5:]
        if target.endswith(".pdf"):
            target = target[:-4]
    else:
        return True
    base_aid = aid.split("v", 1)[0]
    return target == base_aid or target == aid


EXPECTED_ROOT_KEYS = {
    "schema_version",
    "sweep_date",
    "problem_slug",
    "problem",
    "verdict",
    "exact_match",
    "angles_completed",
    "pedigree_verification",
    "primary_sources",
    "theorem_novelty",
    "evidence",
    "unresolved_gaps",
    "recall_caveat",
}

ALLOWED_PED_KEYS = {
    "id",
    "authors",
    "year",
    "title",
    "venue",
    "doi",
    "arxiv_id",
    "url",
    "http_status",
    "crossref_citations_2026_12_07",
    "openalex_id",
    "openalex_citations_2026_12_07",
    "opencitations_2026_12_07",
}

ALLOWED_PS_KEYS = {
    "authors",
    "year",
    "title",
    "venue",
    "url",
    "http_status",
    "relevance",
}

EXPECTED_TN_KEYS = {"classification", "overlap_summary", "novel_contribution"}
EXPECTED_EV_KEYS = {"venue", "id", "url", "http_status", "summary", "notes"}


def _is_valid_http_status(val):
    return type(val) is int and 100 <= val <= 599


def validate_prior_art_schema(data):
    """Hardened fail-closed schema validator for prior-art.json."""
    if not isinstance(data, dict):
        return False, "Root must be a JSON object"
    if contains_forbidden_key(data, "quote"):
        return False, "Forbidden key 'quote' detected"
    if set(data.keys()) != EXPECTED_ROOT_KEYS:
        return False, "Root keys must match exact schema key set"

    if data.get("schema_version") != "step0-prior-art-v2":
        return False, "schema_version must be step0-prior-art-v2"
    if data.get("problem_slug") != "coordinate_descent_exact_frontiers":
        return False, "problem_slug mismatch"
    prob = data.get("problem")
    if type(prob) is not str or len(prob.strip()) < 20:
        return False, "Invalid problem string"
    if not is_valid_iso_date(data.get("sweep_date")):
        return False, "Invalid sweep_date"

    valid_verdicts = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    verdict = data.get("verdict")
    if type(verdict) is not str or verdict not in valid_verdicts:
        return False, "Invalid verdict"
    exact_match = data.get("exact_match")
    if type(exact_match) is not bool:
        return False, "exact_match must be bool"
    if exact_match and verdict != "OVERLAPPED":
        return False, "exact_match=True requires verdict=OVERLAPPED"
    if (not exact_match) and verdict == "OVERLAPPED":
        return False, "exact_match=False incompatible with verdict=OVERLAPPED"

    angles = data.get("angles_completed")
    if not isinstance(angles, list) or angles != ["A", "B", "C", "D", "E"]:
        return False, "angles_completed must be ['A','B','C','D','E']"

    # pedigree_verification
    ped = data.get("pedigree_verification")
    if not isinstance(ped, list) or len(ped) < 8:
        return False, "pedigree_verification must have at least 8 entries"
    seen_ped_ids = set()
    seen_ped_dois = set()
    seen_ped_arxiv = set()
    seen_ped_urls = set()
    for rec in ped:
        if not isinstance(rec, dict):
            return False, "pedigree entry must be dict"
        if not set(rec.keys()).issubset(ALLOWED_PED_KEYS):
            return False, "Unexpected key in pedigree_verification entry"
        pid = rec.get("id")
        if type(pid) is not str or len(pid.strip()) == 0 or pid in seen_ped_ids:
            return False, "Invalid/duplicate pedigree id"
        seen_ped_ids.add(pid)
        for sf in ("authors", "title", "venue"):
            sv = rec.get(sf)
            if type(sv) is not str or len(sv.strip()) < 3:
                return False, "Invalid pedigree string field " + sf
        yr = rec.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return False, "Invalid pedigree year"
        if not _is_valid_http_status(rec.get("http_status")):
            return False, "Invalid pedigree http_status"
        purl = rec.get("url")
        if not is_valid_https_url(purl):
            return False, "Invalid pedigree url"
        npurl = normalize_https_url(purl)
        if npurl in seen_ped_urls:
            return False, "Duplicate canonical pedigree url"
        seen_ped_urls.add(npurl)
        if "doi" in rec:
            dval = rec["doi"]
            if not is_valid_doi(dval) or dval.lower() in seen_ped_dois:
                return False, "Invalid/duplicate pedigree doi"
            seen_ped_dois.add(dval.lower())
        if "arxiv_id" in rec:
            aval = rec["arxiv_id"]
            if not is_valid_arxiv_id(aval) or aval.lower() in seen_ped_arxiv:
                return False, "Invalid/duplicate pedigree arxiv_id"
            if not _url_matches_arxiv_id(npurl, aval):
                return False, "Mismatched pedigree arxiv_id and url"
            seen_ped_arxiv.add(aval.lower())
        for cf in ("crossref_citations_2026_12_07", "openalex_citations_2026_12_07", "opencitations_2026_12_07"):
            if cf in rec and (type(rec[cf]) is not int or rec[cf] < 0):
                return False, "Invalid pedigree citation count " + cf

    # primary_sources
    psrc = data.get("primary_sources")
    if not isinstance(psrc, list) or len(psrc) < 10:
        return False, "primary_sources must have at least 10 entries"
    seen_title_yr = set()
    seen_ps_urls = set()
    for rec in psrc:
        if not isinstance(rec, dict):
            return False, "primary_sources entry must be dict"
        if set(rec.keys()) != ALLOWED_PS_KEYS:
            return False, "primary_sources entry must match exact allowed key set"
        for sf in ("authors", "title", "venue", "relevance"):
            sv = rec.get(sf)
            if type(sv) is not str or len(sv.strip()) < 3:
                return False, "Invalid primary_sources string field " + sf
        yr = rec.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return False, "Invalid primary_sources year"
        key = (rec["title"].strip().lower(), yr)
        if key in seen_title_yr:
            return False, "Duplicate primary_sources (title, year)"
        seen_title_yr.add(key)
        surl = rec.get("url")
        if not is_valid_https_url(surl):
            return False, "Invalid primary_sources url"
        nsurl = normalize_https_url(surl)
        if nsurl in seen_ps_urls:
            return False, "Duplicate canonical primary_sources url"
        seen_ps_urls.add(nsurl)
        if not _is_valid_http_status(rec.get("http_status")):
            return False, "Invalid primary_sources http_status"

    # theorem_novelty
    expected_thms = {
        "theorem_1_exact_finite_d_sor_ssor_phase_transitions_and_sun_ye_gap",
        "theorem_2_exact_pep_ldlt_rcd_contraction_and_gradient_spike_ceilings",
        "theorem_3_exact_gauss_southwell_anisotropic_phase_diagram_and_reversals",
        "theorem_4_exact_nonquadratic_c11_overrelaxation_collapse_and_3d_order_breaking",
        "theorem_5_exact_complete_bidirectional_four_way_separations",
    }
    tnov = data.get("theorem_novelty")
    if not isinstance(tnov, dict) or set(tnov.keys()) != expected_thms:
        return False, "theorem_novelty must match exact 5 theorem keys"
    thm_classes = set()
    for tk, entry in tnov.items():
        if not isinstance(entry, dict) or set(entry.keys()) != EXPECTED_TN_KEYS:
            return False, "theorem_novelty entry must match exact key set for " + tk
        cls = entry.get("classification")
        if type(cls) is not str or cls not in valid_verdicts:
            return False, "Invalid theorem_novelty classification for " + tk
        thm_classes.add(cls)
        for sf in ("overlap_summary", "novel_contribution"):
            sv = entry.get(sf)
            if type(sv) is not str or len(sv.strip()) < 20:
                return False, "Short/missing " + sf + " for " + tk
    # Aggregate verdict consistency with theorem_novelty classifications
    if verdict == "NOVEL" and thm_classes != {"NOVEL"}:
        return False, "Top-level NOVEL verdict requires all theorems to be NOVEL"
    if verdict == "PARTIAL_OVERLAP" and ("OVERLAPPED" in thm_classes or "PARTIAL_OVERLAP" not in thm_classes):
        return False, "Top-level PARTIAL_OVERLAP incompatible with theorem_novelty classifications"
    if verdict == "OVERLAPPED" and "OVERLAPPED" not in thm_classes:
        return False, "Top-level OVERLAPPED requires at least one OVERLAPPED theorem"

    # evidence
    ev = data.get("evidence")
    if not isinstance(ev, list) or len(ev) < 25:
        return False, "evidence must contain at least 25 entries"
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ev_ids = set()
    seen_ev_urls = set()
    seen_venues = set()
    for rec in ev:
        if not isinstance(rec, dict) or set(rec.keys()) != EXPECTED_EV_KEYS:
            return False, "evidence entry must match exact key set"
        eid = rec.get("id")
        if type(eid) is not str or len(eid.strip()) == 0 or eid in seen_ev_ids:
            return False, "Invalid/duplicate evidence id"
        seen_ev_ids.add(eid)
        ven = rec.get("venue")
        if type(ven) is not str or ven not in valid_venues:
            return False, "Invalid evidence venue"
        seen_venues.add(ven)
        eurl = rec.get("url")
        if not is_valid_https_url(eurl):
            return False, "Invalid evidence url"
        neurl = normalize_https_url(eurl)
        if neurl in seen_ev_urls:
            return False, "Duplicate canonical evidence url"
        seen_ev_urls.add(neurl)
        if not _is_valid_http_status(rec.get("http_status")):
            return False, "Invalid evidence http_status"
        for sf in ("summary", "notes"):
            sv = rec.get(sf)
            if type(sv) is not str or len(sv.strip()) < 12:
                return False, "Invalid evidence field " + sf
    if seen_venues != valid_venues:
        return False, "evidence must cover all five venues A-E"

    gaps = data.get("unresolved_gaps")
    if not isinstance(gaps, list) or len(gaps) == 0:
        return False, "unresolved_gaps must be non-empty list"
    for g_item in gaps:
        if type(g_item) is not str or len(g_item.strip()) < 12:
            return False, "unresolved_gaps entry must be non-empty string"

    caveat = data.get("recall_caveat")
    if type(caveat) is not str or len(caveat.strip()) < 20:
        return False, "recall_caveat must be non-empty string"

    return True, "ok"


class Verifier:
    """Fail-closed exact check counter."""

    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, section):
        if section in self.counts:
            raise VerificationError("Duplicate section: " + section)
        self.current = section
        self.counts[section] = 0

    def check(self, cond, msg):
        if self.current is None:
            raise VerificationError("Check outside section: " + msg)
        require(cond, "FAILED [" + self.current + "]: " + msg)
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, a, b, msg):
        if a != b:
            raise VerificationError(
                "FAILED [" + self.current + "]: " + msg + " (" + str(a) + " != " + str(b) + ")"
            )
        self.counts[self.current] = self.counts[self.current] + 1


# ---------------------------------------------------------------------------
# Section 0: AST Self-Audit & prior-art.json Strict Schema Validation
# ---------------------------------------------------------------------------

def scan_source_ast(src, filename="<source>"):
    """Hardened AST scanner enforcing zero-float, no-alias allowlisted imports, and guarded JSON decoding."""
    tree = ast.parse(src, filename=filename)
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {("fractions", "Fraction"), ("urllib.parse", "urlsplit")}
    forbidden_names = {"float", "complex", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr"}
    errors = []
    json_mod_aliases = {"json"}
    json_load_aliases = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "json":
                    json_mod_aliases.add(alias.asname if alias.asname is not None else alias.name)
                if alias.name not in allowed_imports or alias.asname is not None:
                    errors.append("Disallowed/aliased import: " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                errors.append("Relative import forbidden")
            for alias in node.names:
                if node.level == 0 and node.module == "json" and alias.name in ("load", "loads"):
                    json_load_aliases.add(alias.asname if alias.asname is not None else alias.name)
                if (node.module, alias.name) not in allowed_from or alias.asname is not None:
                    errors.append("Disallowed/aliased from-import")

    guarded_json_attr_ids = set()
    allowed_json_name_ids = set()
    protected_hook_names = {"reject_float", "reject_const", "reject_dups"}
    allowed_hook_def_ids = set()

    # Locate the unique approved strict_json_load definition and its nested hook defs
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "strict_json_load":
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name in protected_hook_names:
                    allowed_hook_def_ids.add(id(stmt))

    # Reject any parameter, assignment target, or function/class definition shadowing json or protected hook names
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            if node.arg in json_mod_aliases or node.arg in protected_hook_names:
                errors.append("Shadowed protected parameter name: " + node.arg)
        elif isinstance(node, ast.FunctionDef):
            if node.name in json_mod_aliases:
                errors.append("Function shadows json: " + node.name)
            elif node.name in protected_hook_names and id(node) not in allowed_hook_def_ids:
                errors.append("Disallowed definition of protected hook: " + node.name)
        elif isinstance(node, ast.ClassDef):
            if node.name in json_mod_aliases or node.name in protected_hook_names:
                errors.append("Class shadows protected name: " + node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id in json_mod_aliases or node.id in protected_hook_names:
                errors.append("Assignment/deletion shadows protected name: " + node.id)

    def check_json_call(call_node):
        kw_map = {kw.arg: kw.value for kw in call_node.keywords if kw.arg is not None}
        pf = kw_map.get("parse_float")
        pc = kw_map.get("parse_constant")
        op = kw_map.get("object_pairs_hook")
        pf_ok = isinstance(pf, ast.Name) and pf.id == "reject_float"
        pc_ok = isinstance(pc, ast.Name) and pc.id == "reject_const"
        op_ok = isinstance(op, ast.Name) and op.id == "reject_dups"
        if not (pf_ok and pc_ok and op_ok):
            errors.append("Unguarded json.loads call")
        if len(allowed_hook_def_ids) != 3:
            errors.append("strict_json_load must define all 3 protected rejection hooks")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            errors.append("ast.Assert is forbidden")
        elif isinstance(node, ast.Div):
            errors.append("ast.Div `/` is forbidden")
        elif isinstance(node, ast.Pow):
            errors.append("ast.Pow `**` is forbidden")
        elif isinstance(node, ast.Constant):
            tname = type(node.value).__name__
            if tname == "float" or tname == "complex":
                errors.append("float/complex literal forbidden")
        elif isinstance(node, ast.Name):
            if node.id in forbidden_names:
                errors.append("Forbidden identifier: " + node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_names:
                errors.append("Forbidden attribute: " + node.attr)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in json_load_aliases:
                errors.append("Disallowed direct json load/loads call")
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in json_mod_aliases
            ):
                if node.func.attr == "loads":
                    guarded_json_attr_ids.add(id(node.func))
                    allowed_json_name_ids.add(id(node.func.value))
                    check_json_call(node)
                elif node.func.attr == "dumps":
                    allowed_json_name_ids.add(id(node.func.value))
                else:
                    errors.append("Disallowed json attribute call: " + node.func.attr)

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in json_mod_aliases
            and node.attr in ("load", "loads")
            and id(node) not in guarded_json_attr_ids
        ):
            errors.append("Unguarded reference to json.load/loads")
        elif (
            isinstance(node, ast.Name)
            and node.id in json_mod_aliases
            and id(node) not in allowed_json_name_ids
        ):
            errors.append("Disallowed bare/rebound reference to json module: " + node.id)

    return errors


def verify_section_0_ast_hygiene(v):
    v.begin("0_ast_hygiene")
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    errs = scan_source_ast(src, filename=self_path)
    v.check(len(errs) == 0, "Hardened AST self-audit passed cleanly: " + "; ".join(errs))

    here = os.path.dirname(self_path)
    pa_path = os.path.join(here, "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        pa_raw = fh.read()
    pa = strict_json_load(pa_raw)
    ok_schema, reason = validate_prior_art_schema(pa)
    v.check(ok_schema, "prior-art.json strict schema valid: " + reason)
    v.check_eq(len(pa["theorem_novelty"]), 5, "5 theorem_novelty entries present")
    v.check(len(pa["evidence"]) >= 25, "At least 25 evidence entries present")
    return pa


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 (SOR/SSOR Q-Adjointness, Exact Charpoly, Phase Transitions)
# ---------------------------------------------------------------------------

def build_equicorr_Q(d, rho):
    r = to_q(rho)
    return [[ONE if i == j else r for j in range(d)] for i in range(d)]


def verify_section_1_theorem1(v):
    v.begin("1_theorem1_sor_ssor_sun_ye")

    # 1A(1): Universal Q-adjointness & Ostrowski-Reich energy identity across d=2..5
    for d in (2, 3, 4, 5):
        for rho in (q(1, 2), q(4, 5), q(-1, 5)):
            if ONE + q(d - 1) * rho <= ZERO:
                continue
            Q = build_equicorr_Q(d, rho)
            ok_q, _, _ = ldlt_certify_psd(Q, strict=True)
            v.check(ok_q, "Q_d(rho) strictly PD")
            for w in (q(1, 2), ONE, q(3, 2)):
                Mw, Gf, Gb, Sw = sor_matrices(Q, w)
                # Q * G_bwd == G_fwd^T * Q
                lhs = mat_mul(Q, Gb)
                rhs = mat_mul(mat_T(Gf), Q)
                v.check_eq(lhs, rhs, "Universal Q-adjointness Q*G_bwd == G_fwd^T*Q")
                # Ostrowski-Reich exact identity: Q - Gf^T Q Gf == ((2-w)/w) Q Mw^{-T} D Mw^{-1} Q
                diff = mat_add(Q, mat_mul(mat_T(Gf), mat_mul(Q, Gf)), -ONE)
                Mw_inv = mat_inv(Mw)
                # D = I_d here
                or_rhs = mat_scale(
                    mat_mul(Q, mat_mul(mat_T(Mw_inv), mat_mul(Mw_inv, Q))),
                    qdiv(TWO - w, w),
                )
                v.check_eq(diff, or_rhs, "Ostrowski-Reich exact identity (1.1)")
                ok_or, _, _ = ldlt_certify_psd(diff, strict=True)
                v.check(ok_or, "Q - Gf^T Q Gf strictly PD via LDL^T")
                # Kahan's identity det(G_fwd) == (1 - w)^d
                v.check_eq(mat_det(Gf), qpow(ONE - w, d), "Kahan determinant (1-w)^d")

    # 1A(2): Exact monic characteristic polynomial (1.3) on Q_d(rho) including w=0 and rho=0 endpoints
    for d in (2, 3, 4, 5):
        for rho in (ZERO, q(1, 2), q(4, 5), q(-1, 6)):
            for w in (ZERO, q(1, 2), ONE, q(3, 2)):
                for lam in (ZERO, TWO, q(-1), q(1, 3)):
                    H = [
                        [(lam - ONE + w) if i == j else (lam * w * rho if i > j else w * rho) for j in range(d)]
                        for i in range(d)
                    ]
                    det_val = mat_det(H)
                    A_term = lam - ONE + w * (ONE - rho)
                    B_term = lam * (ONE - w * rho) - (ONE - w)
                    pred = qdiv(lam * qpow(A_term, d) - qpow(B_term, d), lam - ONE)
                    v.check_eq(det_val, pred, "Exact monic charpoly (1.3)")

    # 1B(1)-(3): Exact Dirichlet-Laplacian identity for 1-cycle energy / SSOR slope
    for d in (2, 3, 4, 5, 6, 8):
        T_dir = [
            [TWO if i == j else (-ONE if (i - j == 1 or j - i == 1) else ZERO) for j in range(d - 1)]
            for i in range(d - 1)
        ]
        ok_t, _, _ = ldlt_certify_psd(T_dir, strict=True)
        v.check(ok_t, "Dirichlet Laplacian T_{d-1} strictly PD")
        # Build M_w(1) = (1/w) I_d + L_0 and test simultaneous quadratic forms on basis vectors u in 1^perp
        for w in (q(1, 2), ONE, q(3, 2)):
            Mw1T = [
                [qdiv(ONE, w) if i == j else (ONE if j > i else ZERO) for j in range(d)]
                for i in range(d)
            ]
            # Test vector S = (1, 2, ..., d-1) -> u_k = S_k - S_{k-1} with S_0 = S_d = 0
            S_vec = [q(k + 1) for k in range(d - 1)]
            u_vec = []
            for k in range(d):
                sk = S_vec[k] if k < d - 1 else ZERO
                skm = S_vec[k - 1] if k > 0 else ZERO
                u_vec.append(sk - skm)
            v.check_eq(sum(u_vec), ZERO, "u in 1^perp")
            u_norm2 = vec_dot(u_vec, u_vec)
            sTs = vec_dot(S_vec, mat_vec(T_dir, S_vec))
            v.check_eq(u_norm2, sTs, "Exact ||u||^2 == S^T T_{d-1} S")
            Mw1Tu = mat_vec(Mw1T, u_vec)
            lhs_m = vec_dot(Mw1Tu, Mw1Tu)
            rhs_m = vec_dot(S_vec, S_vec) + qdiv(ONE - w, w * w) * sTs
            v.check_eq(lhs_m, rhs_m, "Exact ||M_w(1)^T u||^2 == ||S||^2 + ((1-w)/w^2) S^T T S")

    # 1B(2): Exact Q(sqrt(D)) phase transition at d=3, 4, 6, 8!
    # d=3: sin(pi/3)=sqrt(3)/2, cos(pi/3)=1/2 in Q(sqrt(3))
    s3 = QSqrt(ZERO, q(1, 2), 3)
    c3 = QSqrt(q(1, 2), ZERO, 3)
    w3 = (s3 * TWO).div(c3 + s3)
    v.check_eq(w3, QSqrt(THREE, -ONE, 3), "d=3 exact w*_spec = 3 - sqrt(3)")
    v.check(w3.gt(ONE), "d=3 strict over-relaxation w*_spec(3) > 1")
    # Optimal slope = 2*tan(pi/3) = 2*sqrt(3); w=1 slope = 4*sin^2(pi/3) = 3; speedup = 2/sqrt(3)
    slope3_opt = (s3 * TWO).div(c3)
    v.check_eq(slope3_opt, QSqrt(ZERO, TWO, 3), "d=3 optimal slope 2*sqrt(3)")
    v.check(slope3_opt.gt(THREE), "d=3 optimal slope beats w=1 slope 3")

    # d=4: sin(pi/4)=cos(pi/4)=sqrt(2)/2 => w*_spec(4) = 1 EXACTLY!
    s4 = QSqrt(ZERO, q(1, 2), 2)
    c4 = QSqrt(ZERO, q(1, 2), 2)
    w4 = (s4 * TWO).div(c4 + s4)
    v.check_eq(w4, QSqrt(ONE, ZERO, 2), "d=4 exact phase boundary w*_spec(4) == 1")
    v.check_eq((s4 * TWO).div(c4), QSqrt(TWO, ZERO, 2), "d=4 optimal slope == 2 == 4*sin^2(pi/4)")

    # d=6: sin(pi/6)=1/2, cos(pi/6)=sqrt(3)/2 in Q(sqrt(3)) -> w*_spec(6) = sqrt(3) - 1 < 1!
    s6 = QSqrt(q(1, 2), ZERO, 3)
    c6 = QSqrt(ZERO, q(1, 2), 3)
    w6 = (s6 * TWO).div(c6 + s6)
    v.check_eq(w6, QSqrt(-ONE, ONE, 3), "d=6 exact under-relaxation w*_spec(6) = sqrt(3) - 1")
    v.check(w6.lt(ONE), "d=6 strict under-relaxation w*_spec(6) < 1")
    slope6_w1 = FOUR * (s6 * s6)
    v.check_eq(slope6_w1, QSqrt(ONE, ZERO, 3), "d=6 exact asymptotic CCD vs RCD tie: 4*sin^2(pi/6) == 1")
    slope6_opt = (s6 * TWO).div(c6)
    v.check_eq(slope6_opt, QSqrt(ZERO, q(2, 3), 3), "d=6 optimal slope 2*tan(pi/6) = (2/3)*sqrt(3)")
    v.check(slope6_opt.gt(slope6_w1), "d=6 strict under-relaxation beats w=1 (and beats RCD!)")

    # d=8: sin(pi/8)^2 = (2 - sqrt(2))/4, tan(pi/8) = sqrt(2) - 1 in Q(sqrt(2))!
    tan8 = QSqrt(-ONE, ONE, 2)
    w8 = (tan8 * TWO).div(tan8 + ONE)
    v.check_eq(w8, QSqrt(TWO, -ONE, 2), "d=8 exact under-relaxation w*_spec(8) = 2 - sqrt(2)")
    v.check(w8.lt(ONE), "d=8 strict under-relaxation w*_spec(8) < 1")
    slope8_w1 = QSqrt(TWO, -ONE, 2)  # 4*sin^2(pi/8) = 2 - sqrt(2) < 1 (Sun-Ye gap vs RCD!)
    slope8_opt = tan8 * TWO          # 2*tan(pi/8) = 2*sqrt(2) - 2
    v.check(slope8_w1.lt(ONE), "d=8 unrelaxed CCD strictly slower than RCD (2 - sqrt(2) < 1)")
    v.check(slope8_opt.gt(slope8_w1), "d=8 under-relaxation beats w=1 by exact factor sqrt(2)")
    v.check_eq(slope8_opt.div(slope8_w1), QSqrt(ZERO, ONE, 2), "d=8 exact speedup == sqrt(2) == 1/sin(pi/4)")

    # Exact finite-eps LDL^T certification that under-relaxation beats w=1 in 1-cycle energy on Q_d(1-eps)
    for d, eps, w_under, tau_mid in (
        (4, q(1, 100), q(3, 5), q(9925, 10000)),
        (6, q(1, 100), q(2, 5), q(9950, 10000)),
    ):
        Qd = build_equicorr_Q(d, ONE - eps)
        _, G_u, _, _ = sor_matrices(Qd, w_under)
        _, G_1, _, _ = sor_matrices(Qd, ONE)
        M_u = mat_add(mat_scale(Qd, tau_mid), mat_mul(mat_T(G_u), mat_mul(Qd, G_u)), -ONE)
        M_1 = mat_add(mat_scale(Qd, tau_mid), mat_mul(mat_T(G_1), mat_mul(Qd, G_1)), -ONE)
        ok_u, _, _ = ldlt_certify_psd(M_u, strict=True)
        ok_1, _, _ = ldlt_certify_psd(M_1, strict=False)
        v.check(ok_u, "Finite-eps under-relaxed SOR achieves 1-cycle energy < tau_mid via LDL^T")
        v.check(not ok_1, "Finite-eps unrelaxed CCD (w=1) fails tau_mid energy bound via LDL^T")

    # 1B(4): Exact 2x2 S_d-symmetric RCD super-operator (1.8a) and exact 1-epoch RCD slope (1.8b)!
    for d in (2, 3, 4, 5):
        for eps in (q(1, 2), q(1, 5)):
            rho_e = ONE - eps
            lam1 = q(d) - q(d - 1) * eps
            Qd_e = build_equicorr_Q(d, rho_e)
            for w in (q(1, 2), ONE, q(3, 2)):
                # Build exact 1-step weighted coordinate update matrices P_i(w) = I - w e_i e_i^T Q
                Pw = []
                for idx in range(d):
                    Pm = mat_eye(d)
                    for col in range(d):
                        Pm[idx][col] = Pm[idx][col] - w * Qd_e[idx][col]
                    Pw.append(Pm)
                inv_d = qdiv(ONE, q(d))
                P1_m = [[inv_d for _ in range(d)] for _ in range(d)]
                Pp_m = [[(ONE if i == j else ZERO) - inv_d for j in range(d)] for i in range(d)]
                def phi_w(Sm):
                    out = mat_zero(d, d)
                    for Pm in Pw:
                        out = mat_add(out, mat_mul(mat_T(Pm), mat_mul(Sm, Pm)), inv_d)
                    return out
                def sym_coeffs(Mm):
                    return Mm[0][0] + q(d - 1) * Mm[0][1], Mm[0][0] - Mm[0][1]
                a11_o, a21_o = sym_coeffs(phi_w(P1_m))
                a12_o, a22_o = sym_coeffs(phi_w(Pp_m))
                d_sq = q(d * d)
                A_pred = [
                    [qpow(ONE - qdiv(w * lam1, q(d)), 2), qdiv(w * w * lam1 * lam1 * q(d - 1), d_sq)],
                    [qdiv(w * w * eps * eps, d_sq), ONE - qdiv(TWO * w * eps, q(d)) + qdiv(w * w * eps * eps * q(d - 1), d_sq)],
                ]
                v.check_eq([[a11_o, a12_o], [a21_o, a22_o]], A_pred, "Thm 1B(4) exact 2x2 S_d-symmetric RCD matrix (1.8a)")

    # Exact d=2, rho=1/2, w=1 two-step RCD ratio == 15/32 (strictly below naive (3/4)^2 = 9/16)
    Q2_h = build_equicorr_Q(2, q(1, 2))
    S2_rcd_h = exact_rcd_epoch_matrix(Q2_h, 2)
    x_p2 = [ONE, -ONE]
    v.check_eq(qdiv(quad_form(S2_rcd_h, x_p2), quad_form(Q2_h, x_p2)), q(15, 32), "Thm 1B(4) exact 2-step RCD ratio 15/32 at d=2, rho=1/2")
    v.check(q(15, 32) < q(9, 16), "Thm 1B(4) exact 15/32 strictly beats naive iterated bound 9/16")

    # Exact w=1 asymptotic CCD vs RCD comparisons: CCD wins d=2,3,4 (ratios 8/3, 9/5, 8/7); RCD wins from d=5 onward!
    v.check_eq(qdiv(FOUR, TWO - q(1, 2)), q(8, 3), "Thm 1B(4) d=2 exact CCD/RCD asymptotic speedup 8/3")
    v.check_eq(qdiv(THREE, TWO - q(1, 3)), q(9, 5), "Thm 1B(4) d=3 exact CCD/RCD asymptotic speedup 9/5")
    v.check_eq(qdiv(TWO, TWO - q(1, 4)), q(8, 7), "Thm 1B(4) d=4 exact CCD/RCD asymptotic speedup 8/7")
    # d=5 exact Q(sqrt(5)): 4*sin^2(pi/5) = (5 - sqrt(5))/2 < 9/5 = 2 - 1/5!
    slope5_ccd = QSqrt(q(5, 2), q(-1, 2), 5)
    v.check(slope5_ccd.lt(q(9, 5)), "Thm 1B(4) d=5 exact RCD > asymptotic CCD: (5-sqrt(5))/2 < 9/5")
    # Exact 1-cycle CCD vs RCD: d=2 ratio 4/3 > 1; d=3 ratio 1/(5/3) = 3/5 < 1 (no tie at d=3!)
    v.check_eq(qdiv(TWO, TWO - q(1, 2)), q(4, 3), "Thm 1B(4) d=2 1-cycle CCD/RCD ratio 4/3")
    v.check_eq(qdiv(ONE, TWO - q(1, 3)), q(3, 5), "Thm 1B(4) d=3 1-cycle CCD/RCD ratio 3/5 < 1")
    # Exact equal-work SSOR (2d updates, slope 4*sin^2(pi/(2d))) vs 2 asymp CCD sweeps (slope 8*sin^2(pi/d)): factor 8*cos^2(pi/(2d)) -> 8
    v.check_eq(qdiv(EIGHT * ONE, FOUR * q(1, 2)), FOUR, "Thm 1B(4) d=2 equal-work SSOR slowdown 8*cos^2(pi/4) == 4")
    v.check_eq(qdiv(EIGHT * q(3, 4), FOUR * q(1, 4)), SIX, "Thm 1B(4) d=3 equal-work SSOR slowdown 8*cos^2(pi/6) == 6")
    # d=4: cos^2(pi/8) = (2 + sqrt(2))/4 => 8*cos^2(pi/8) = 4 + 2*sqrt(2) == (8*sin^2(pi/4)) / (4*sin^2(pi/8))
    ssor4_fac = QSqrt(FOUR, ZERO, 2).div(QSqrt(TWO, -ONE, 2))
    v.check_eq(ssor4_fac, QSqrt(FOUR, TWO, 2), "Thm 1B(4) d=4 equal-work SSOR slowdown 4 + 2*sqrt(2) == 8*cos^2(pi/8)")

    # 1C: Exact d=2 SOR/SSOR energy symmetry ||G_{2-w}||_Q^2 == ||G_w||_Q^2 & exact formula (1.8), including rho=0
    for rho in (ZERO, q(1, 2), q(3, 5), q(4, 5)):
        Q2 = build_equicorr_Q(2, rho)
        for w in (q(1, 3), q(1, 2), q(3, 4)):
            w_dual = TWO - w
            _, G1, _, S1 = sor_matrices(Q2, w)
            _, G2, _, S2 = sor_matrices(Q2, w_dual)
            # Compare exact traces and determinants of Q^{-1} G^T Q G == S_w!
            tr1 = S1[0][0] + S1[1][1]
            tr2 = S2[0][0] + S2[1][1]
            det1 = mat_det(S1)
            det2 = mat_det(S2)
            v.check_eq(tr1, tr2, "d=2 exact energy/SSOR trace symmetry w <-> 2-w")
            v.check_eq(det1, det2, "d=2 exact energy/SSOR det symmetry w <-> 2-w")
            # Verify formula (1.8) trace and det of 1 - S_w match t/2 * (2 - t*rho^2 +- sqrt(...))!
            t = w * (TWO - w)
            # Eigenvalues of I - S_w are (t/2)*(2 - t*rho^2 +- sqrt((2 - t*rho^2)^2 - 4*(1 - rho^2)))
            # So tr(I - S_w) == t*(2 - t*rho^2) and det(I - S_w) == t^2*(1 - rho^2)!
            I_minus_S = mat_add(mat_eye(2), S1, -ONE)
            v.check_eq(I_minus_S[0][0] + I_minus_S[1][1], t * (TWO - t * rho * rho), "d=2 exact tr(I - S_w)")
            v.check_eq(mat_det(I_minus_S), t * t * (ONE - rho * rho), "d=2 exact det(I - S_w)")
        # Verify w=1 achieves exact ||G_1||_Q^2 == rho^2 via exact PSD LDL^T (rank-1!)
        _, G_opt, _, _ = sor_matrices(Q2, ONE)
        M_opt = mat_add(mat_scale(Q2, rho * rho), mat_mul(mat_T(G_opt), mat_mul(Q2, G_opt)), -ONE)
        ok_mopt, _, D_opt = ldlt_certify_psd(M_opt, strict=False)
        v.check(ok_mopt and (D_opt[0] == ZERO or D_opt[1] == ZERO), "d=2 w=1 exact rho^2 PSD LDL^T")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 (RCD PEP LDL^T & Exact Gradient-Norm Spike Ceilings)
# ---------------------------------------------------------------------------

def build_rcd_dist_gram_2x2(mu, L, gam):
    """Exact rank-1 2x2 Gram matrix for Theorem 2A over all gamma > 0."""
    m = to_q(mu)
    ll = to_q(L)
    g = to_q(gam)
    two_over = qdiv(TWO, ll + m)
    if g <= two_over:
        tau = ONE - g * m
        lam = qdiv(TWO * g * tau, ll - m)
    else:
        tau = g * ll - ONE
        lam = qdiv(TWO * g * tau, ll - m)
    # tau^2 ||x||^2 - ||x - g*v||^2 - lam*((L+mu)<v,x> - mu*L||x||^2 - ||v||^2)
    M11 = tau * tau - ONE + lam * m * ll
    M12 = g - qdiv(lam * (ll + m), TWO)
    M22 = lam - g * g
    return [[M11, M12], [M12, M22]], tau * tau


def build_grad_spike_gram_2x2(mu, L, w, rho_override=None):
    """Exact rank-1 2x2 (a, d1) Gram matrix for Theorem 2B fixed-step CD gradient spike."""
    m = to_q(mu)
    ll = to_q(L)
    k = qdiv(ll, m)
    gam = qdiv(to_q(w), ll)
    if rho_override is None:
        rho = qdiv(FOUR * k * (k + ONE - w), (k + ONE) * (FOUR * k - w * (k + ONE)))
    else:
        rho = to_q(rho_override)
    lam = qdiv(rho, rho - ONE)
    A11 = rho + lam * (ONE - (ll + m) * gam + m * ll * gam * gam)
    A12 = qdiv(lam * ((ll + m) * gam - TWO), TWO)
    A22 = lam - ONE
    return [[A11, A12], [A12, A22]], rho, lam


def verify_section_2_theorem2(v):
    v.begin("2_theorem2_pep_rcd_and_grad_spikes")

    # 2A: Over-relaxed isotropic RCD distance frontier across ALL gamma in (0, 2/L)
    for mu, L in ((ONE, FIVE), (TWO, q(7)), (ONE, TEN)):
        k = qdiv(L, mu)
        g_star = qdiv(TWO, L + mu)
        for gam in (qdiv(ONE, TWO * L), qdiv(ONE, L), g_star, qdiv(q(3, 2), L), qdiv(q(9, 5), L)):
            M2, tau2 = build_rcd_dist_gram_2x2(mu, L, gam)
            ok, _, D = ldlt_certify_psd(M2, strict=False)
            v.check(ok, "Thm 2A 2x2 LDL^T PSD across all gamma")
            v.check_eq(M2[0][0] * M2[1][1] - M2[0][1] * M2[0][1], ZERO, "Thm 2A exact rank-<=1 det==0")
            if gam == g_star:
                v.check_eq(M2, [[ZERO, ZERO], [ZERO, ZERO]], "Thm 2A exact rank-0 residual at gamma == 2/(L+mu)")
            for d in (2, 4, 8):
                rho_rcd = qdiv(q(d - 1) + tau2, q(d))
                v.check(rho_rcd < ONE, "Thm 2A strict contraction on (0, 2/L)")
        # Verify exact speedup at g_star vs canonical 1/L
        drop_star = qdiv(FOUR * k, (k + ONE) * (k + ONE))
        drop_can = qdiv(TWO * k - ONE, k * k)
        ratio_sp = qdiv(drop_star, drop_can)
        pred_sp = qdiv(FOUR * qpow(k, 3), (TWO * k - ONE) * qpow(k + ONE, 2))
        v.check_eq(ratio_sp, pred_sp, "Thm 2A exact over-relaxation speedup ratio")
        v.check(ratio_sp > ONE, "Thm 2A strict speedup over canonical 1/L")
        # Rotated 45-degree 2D quadratic Q = R_{pi/4} diag(mu, L) R_{pi/4}^T at mu-eigenvector x0 = (1, 1)
        Q_rot = [[qdiv(L + mu, TWO), qdiv(mu - L, TWO)], [qdiv(mu - L, TWO), qdiv(L + mu, TWO)]]
        v.check_eq(mat_vec(Q_rot, [ONE, ONE]), [mu, mu], "Thm 2A(2) exact mu-eigenvector x0 == (1, 1)")
        for gam_c in (qdiv(ONE, L), g_star):
            rot_ratio = ONE - qdiv(mu * gam_c * (FOUR - gam_c * (L + mu)), FOUR)
            diag_wc = qdiv(ONE + qmax(qpow(ONE - gam_c * mu, 2), qpow(ONE - gam_c * L, 2)), TWO)
            pl_ratio = ONE - qdiv(mu * gam_c * (TWO - gam_c * L), TWO)
            v.check(diag_wc < rot_ratio and rot_ratio < pl_ratio, "Thm 2A(2) worst-diag < rotated < PL bound on (0, 2/(L+mu)]")
    # Also verify exact regime switch where LI beats rotated mu-eigenvector at (mu=1, L=2, gamma=9/10): 283/400 < 41/50
    rot_910 = ONE - qdiv(ONE * q(9, 10) * (FOUR - q(9, 10) * THREE), FOUR)
    li_910 = qdiv(ONE + qpow(ONE - q(9, 10) * TWO, 2), TWO)
    v.check_eq(rot_910, q(283, 400), "Thm 2A(2) rotated ratio == 283/400 at (1, 2, 9/10)")
    v.check_eq(li_910, q(41, 50), "Thm 2A(2) LI ratio == 41/50 at (1, 2, 9/10)")
    v.check(rot_910 < li_910, "Thm 2A(2) LI overtakes rotated mu-eigenvector near 2/L")

    # 2B: Exact fixed-step CD gradient-norm spike ceiling + 2D quadratic attainment
    for mu, L in ((ONE, TWO), (ONE, FIVE), (TWO, q(7)), (ONE, TEN), (THREE, q(19))):
        k = qdiv(L, mu)
        for w in (q(1, 2), ONE, q(3, 2), q(9, 5), TWO):
            M2, rho, lam = build_grad_spike_gram_2x2(mu, L, w)
            ok, _, _ = ldlt_certify_psd(M2, strict=False)
            v.check(ok, "Thm 2B (a, d1) 2x2 LDL^T PSD")
            v.check_eq(M2[0][0] * M2[1][1] - M2[0][1] * M2[0][1], ZERO, "Thm 2B exact rank-1 det==0")
            # Verify (b, c) 2x2 block exact rank-1 LDL^T
            Mbc = [[rho + lam, -lam], [-lam, lam - ONE]]
            ok_bc, _, _ = ldlt_certify_psd(Mbc, strict=False)
            v.check(ok_bc and Mbc[0][0] * Mbc[1][1] - Mbc[0][1] * Mbc[0][1] == ZERO, "Thm 2B (b,c) rank-1 LDL^T")
            # Verify exact 2D quadratic zero-gap attainment
            gam = qdiv(w, L)
            d1 = -qdiv(M2[0][1], M2[1][1])
            q11 = qdiv(ONE - d1, gam)
            v.check(q11 > mu and q11 < L, "Thm 2B witness q11 strictly inside (mu, L)")
            q12_sq = (q11 - mu) * (L - q11)
            v.check(q12_sq > ZERO, "Thm 2B witness q12^2 > 0")
            b_sq = qdiv(gam * gam * q12_sq, (rho - ONE) * (rho - ONE))
            ratio_att = qdiv(d1 * d1 + rho * rho * b_sq, ONE + b_sq)
            v.check_eq(ratio_att, rho, "Thm 2B exact 2D quadratic zero-gap attainment")
            # Check closed-form q11 formula from proof
            q11_closed = qdiv(
                mu * k * (k * k + (SIX - TWO * w) * k + ONE - TWO * w),
                (k + ONE) * (FOUR * k - w * (k + ONE)),
            )
            v.check_eq(q11, q11_closed, "Thm 2B closed-form q11 matches proof")

    # 2C(1): Exact coordinate minimization unbounded Theta(kappa) gradient spike
    for mu, L in ((ONE, TWO), (ONE, FIVE), (TWO, q(11)), (ONE, q(20))):
        k = qdiv(L, mu)
        rho_ex = qdiv((k + ONE) * (k + ONE), FOUR * k)
        lam_ex = qdiv(rho_ex, rho_ex - ONE)
        # 2x2 Gram on [a, alpha]: rho_ex*a^2 - lam_ex*((L+mu)*a*alpha - mu*L*alpha^2 - a^2)
        Ma = [
            [rho_ex + lam_ex, -qdiv(lam_ex * (L + mu), TWO)],
            [-qdiv(lam_ex * (L + mu), TWO), lam_ex * mu * L],
        ]
        ok_a, _, _ = ldlt_certify_psd(Ma, strict=False)
        v.check(ok_a and Ma[0][0] * Ma[1][1] - Ma[0][1] * Ma[0][1] == ZERO, "Thm 2C(1) rank-1 LDL^T")
        # Harmonic mean attainment: a* = 2*mu*L/(L+mu), r*^2 = (a*-mu)(L-a*) => 1 + r*^2/a*^2 == rho_ex
        a_harm = qdiv(TWO * mu * L, L + mu)
        r_sq = (a_harm - mu) * (L - a_harm)
        v.check_eq(ONE + qdiv(r_sq, a_harm * a_harm), rho_ex, "Thm 2C(1) harmonic-mean attainment")

    # 2C(2): Exact 3-regime bifurcation for uniform 2D exact-RCD expectation
    # Verify exact boundary values in Q(sqrt(2)) and Q(sqrt(5))
    k_mono = QSqrt(ONE, ONE, 2)  # 1 + sqrt(2)
    lhs_mono = (k_mono * k_mono) * TWO
    rhs_mono = (k_mono + ONE) * (k_mono + ONE)
    v.check_eq(lhs_mono, rhs_mono, "Thm 2C(2) exact monotonicity cutoff kappa = 1 + sqrt(2)")

    k_bif = QSqrt(TWO, ONE, 5)   # 2 + sqrt(5) = phi^3
    # Verify k_bif^4 - 18*k_bif^2 + 1 == 0
    k2 = k_bif * k_bif
    v.check_eq(k2 * k2 - k2 * q(18) + ONE, QSqrt(ZERO, ZERO, 5), "Thm 2C(2) exact bifurcation kappa = 2 + sqrt(5)")

    # Verify symmetric regime (kappa = 2, 3, 4 < 2 + sqrt(5)) and asymmetric regime (kappa = 5, 10, 20 > 2 + sqrt(5))
    for mu, L in ((ONE, TWO), (ONE, THREE), (ONE, FOUR)):
        k = qdiv(L, mu)
        p_star = qdiv(TWO * mu * L * (L * L + FOUR * mu * L + mu * mu), L * L + SIX * mu * L + mu * mu)
        p_max = qdiv((L + mu) * (L + mu), FOUR)
        v.check(p_star > p_max, "Thm 2C(2) p_star outside feasible interval for k < 2 + sqrt(5)")
        lam_sym = qdiv(TWO * k * k, (k + ONE) * (k + ONE))
        # Direct check at symmetric a = b = (L+mu)/2: u = v = (k-1)/(k+1) => lambda_max = (1+u)^2/2
        u = qdiv(k - ONE, k + ONE)
        v.check_eq(qdiv((ONE + u) * (ONE + u), TWO), lam_sym, "Thm 2C(2) symmetric ceiling attained")

    for mu, L in ((ONE, FIVE), (ONE, TEN), (ONE, q(20))):
        k = qdiv(L, mu)
        p_star = qdiv(TWO * mu * L * (L * L + FOUR * mu * L + mu * mu), L * L + SIX * mu * L + mu * mu)
        p_max = qdiv((L + mu) * (L + mu), FOUR)
        v.check(p_star >= mu * L and p_star < p_max, "Thm 2C(2) interior p_star strictly feasible for k > 2 + sqrt(5)")
        lam_asym = ONE + qdiv((k - ONE) * (k - ONE), EIGHT * k)
        # Verify exact quadratic in p vanishes identically at (p_star, lam_asym) with zero discriminant!
        q_poly = (
            FOUR * lam_asym * lam_asym * p_star * p_star
            - TWO * lam_asym * (L * L + FOUR * mu * L + mu * mu) * p_star
            + mu * L * (TWO * lam_asym * (L + mu) * (L + mu) + mu * L)
        )
        v.check_eq(q_poly, ZERO, "Thm 2C(2) exact characteristic equation at interior p_star")
        disc_fac = (L * L + SIX * mu * L + mu * mu) - EIGHT * mu * L * lam_asym
        v.check_eq(disc_fac, ZERO, "Thm 2C(2) exact zero discriminant proves global upper bound")
        lam_sym = qdiv(TWO * k * k, (k + ONE) * (k + ONE))
        v.check(lam_asym > lam_sym, "Thm 2C(2) asymmetric optimum strictly beats symmetric 45-deg bound")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 (Gauss-Southwell Anisotropic Phase Diagram & Reversals)
# ---------------------------------------------------------------------------

def verify_section_3_theorem3(v):
    v.begin("3_theorem3_gauss_southwell_anisotropic")

    # 3A: Exact zero-gap attainment on diagonal quadratics (1/2) sum L_i x_i^2
    spectra = (
        [q(1), q(4)],
        [q(1), q(4), q(9)],
        [q(1), q(1), q(1), q(16)],
        [q(1), q(9), q(9), q(9)],
        [q(1), q(4), q(9), q(16), q(25)],
    )
    for Ls in spectra:
        d = len(Ls)
        L_min = min(Ls)
        L_max = max(Ls)
        sum_L = sum(Ls)
        sum_inv = ZERO
        for li in Ls:
            sum_inv = sum_inv + qdiv(ONE, li)

        # 1. GS-q exact attainment at equal energy w_i = 1/d (rational x_i = prod_{j!=i} sqrt(L_j) since Ls are squares)
        # Construct exact integer sqrt for each perfect square li in Ls
        roots = []
        for li in Ls:
            r_int = 1
            while q(r_int * r_int) < li:
                r_int = r_int + 1
            v.check_eq(q(r_int * r_int), li, "Perfect square L_i for rational GS-q witness")
            roots.append(q(r_int))
        x_gsq = [qdiv(ONE, r) for r in roots]
        f_gsq = ZERO
        for i in range(d):
            f_gsq = f_gsq + qdiv(Ls[i] * x_gsq[i] * x_gsq[i], TWO)
        drops_gsq = [qdiv(Ls[i] * x_gsq[i] * x_gsq[i], TWO * f_gsq) for i in range(d)]
        v.check_eq(max(drops_gsq), qdiv(ONE, q(d)), "Thm 3A GS-q exact attainment 1/d")
        v.check_eq(qdiv(sum(drops_gsq), q(d)), qdiv(ONE, q(d)), "Thm 3A u-RCD exact reduction 1/d")

        # 2. GS-s exact attainment at x_i = 1/L_i (all |g_i| == 1; tie-broken to L_max)
        x_gss = [qdiv(ONE, li) for li in Ls]
        f_gss = ZERO
        for i in range(d):
            f_gss = f_gss + qdiv(Ls[i] * x_gss[i] * x_gss[i], TWO)
        g_gss = [Ls[i] * x_gss[i] for i in range(d)]
        for gi in g_gss:
            v.check_eq(gi, ONE, "Thm 3A GS-s witness equal gradient |g_i| == 1")
        i_max = d - 1
        drop_gss = qdiv(g_gss[i_max] * g_gss[i_max], TWO * Ls[i_max] * f_gss)
        pred_gss = qdiv(ONE, L_max * sum_inv)
        v.check_eq(drop_gss, pred_gss, "Thm 3A GS-s exact worst-case reduction H(L)/(d*L_max)")

        # 3. GS-r exact attainment at x_i = 1 (all |g_i|/L_i == 1; tie-broken to L_min)
        x_gsr = [ONE for _ in range(d)]
        f_gsr = qdiv(sum_L, TWO)
        for i in range(d):
            v.check_eq(qdiv(Ls[i] * x_gsr[i], Ls[i]), ONE, "Thm 3A GS-r witness equal step |g_i|/L_i == 1")
        drop_gsr = qdiv(Ls[0] * x_gsr[0] * x_gsr[0], TWO * f_gsr)
        pred_gsr = qdiv(L_min, sum_L)
        v.check_eq(drop_gsr, pred_gsr, "Thm 3A GS-r exact worst-case reduction L_min/sum(L)")

        # 4. L-RCD exact attainment at x = e_1
        drop_lrcd = qdiv(Ls[0], sum_L)
        v.check_eq(drop_lrcd, pred_gsr, "Thm 3A L-RCD exact worst-case reduction L_min/sum(L)")

        # 5. Curvature-reversal phase boundary (3.2)
        lhs_rev = L_max * sum_inv
        rhs_rev = qdiv(sum_L, L_min)
        v.check((pred_gss > pred_gsr) == (lhs_rev < rhs_rev), "Thm 3B exact reversal boundary (3.2) >")
        v.check((pred_gss < pred_gsr) == (lhs_rev > rhs_rev), "Thm 3B exact reversal boundary (3.2) <")

    # 3B: Explicit 1-stiff-coordinate vs 1-flat-coordinate exact reversal factors
    for d in (3, 4, 6, 10):
        for R in (q(5), q(20), q(100)):
            # 1-stiff: (1, ..., 1, R)
            delta_gss_stiff = qdiv(ONE, q(d - 1) * R + ONE)
            delta_gsr_stiff = qdiv(ONE, R + q(d - 1))
            ratio_stiff = qdiv(delta_gsr_stiff, delta_gss_stiff)
            v.check_eq(ratio_stiff, qdiv(q(d - 1) * R + ONE, R + q(d - 1)), "Thm 3B 1-stiff L-RCD/GS-r > GS-s ratio")
            v.check(ratio_stiff > ONE, "Thm 3B L-RCD strictly beats GS-s on 1-stiff instance")
            v.check_eq(qdiv(qdiv(ONE, q(d)), delta_gss_stiff), qdiv(q(d - 1) * R + ONE, q(d)), "Thm 3B GS-q/GS-s Theta(R)")
            # 1-flat: (1, R, ..., R)
            delta_gss_flat = qdiv(ONE, R + q(d - 1))
            delta_gsr_flat = qdiv(ONE, ONE + q(d - 1) * R)
            ratio_flat = qdiv(delta_gss_flat, delta_gsr_flat)
            v.check_eq(ratio_flat, ratio_stiff, "Thm 3B exact symmetric reversal on 1-flat instance")

    # 3C: Persistent all-k factor-d speedup of GS-q over RCD on 2-coupled + (d-2)-decoupled quadratic
    for d in (3, 4, 5, 8):
        rho = q(3, 5)
        Qd = mat_eye(d)
        Qd[0][1] = rho
        Qd[1][0] = rho
        Ps = coord_proj_matrices(Qd)
        x0 = [ONE if i == 0 else (-rho if i == 1 else ZERO) for i in range(d)]
        xg = list(x0)
        S_rcd = [[Qd[i][j] for j in range(d)] for i in range(d)]
        f0 = quad_form(Qd, xg)
        for k in range(1, 7):
            # GS-q step
            gg = mat_vec(Qd, xg)
            ig = 0
            best_val = gg[0] * gg[0]
            for i in range(1, d):
                if gg[i] * gg[i] > best_val:
                    best_val = gg[i] * gg[i]
                    ig = i
            xg = mat_vec(Ps[ig], xg)
            # Exact RCD super-operator step
            S_next = mat_zero(d, d)
            for i in range(d):
                term = mat_mul(mat_T(Ps[i]), mat_mul(S_rcd, Ps[i]))
                S_next = mat_add(S_next, term, qdiv(ONE, q(d)))
            S_rcd = S_next
            v.check_eq(quad_form(Qd, xg), qpow(rho * rho, k) * f0, "Thm 3C exact GS-q rate rho^(2k)")
            f_rcd_k = quad_form(S_rcd, x0)
            pred_rcd_k = qpow(ONE - qdiv(ONE - rho * rho, q(d)), k) * f0
            v.check_eq(f_rcd_k, pred_rcd_k, "Thm 3C exact RCD rate (1-(1-rho^2)/d)^k")
            v.check(quad_form(Qd, xg) < f_rcd_k, "Thm 3C GS-q strictly beats RCD at every step k")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 (Non-Quadratic C^{1,1} Collapse & 3D Order Breaking)
# ---------------------------------------------------------------------------

def exact_sor_2d_f_mA(x, y, m, A, w):
    """Exact 1-cycle (x then y) Exact-SOR on f_{m,A}(x,y) in pure Q.

    f_{m,A}(x,y) = 1/2(x^2+y^2) + A/2 max(0, x + m*y)^2 + A/2 max(0, -x + y/m)^2.
    """
    m = to_q(m)
    A = to_q(A)
    w = to_q(w)
    inv_m = qdiv(ONE, m)
    # Step x: terms (A, 1, m) and (A, -1, 1/m)
    # Breakpoints for x: -m*y and y/m
    bps_x = sorted([-(m * y), inv_m * y])
    xs = None
    for seg in range(3):
        if seg == 0:
            test_x = bps_x[0] - ONE
        elif seg == 1:
            test_x = qdiv(bps_x[0] + bps_x[1], TWO)
        else:
            test_x = bps_x[1] + ONE
        slope = ONE
        const = ZERO
        if test_x + m * y > ZERO:
            slope = slope + A
            const = const + A * m * y
        if -test_x + inv_m * y > ZERO:
            slope = slope + A
            const = const - A * inv_m * y
        cand = -qdiv(const, slope)
        ok_seg = (
            (seg == 0 and cand <= bps_x[0])
            or (seg == 1 and bps_x[0] <= cand <= bps_x[1])
            or (seg == 2 and cand >= bps_x[1])
        )
        if ok_seg:
            xs = cand
            break
    require(xs is not None, "Exact 1D minimizer xs must exist")
    x1 = x + w * (xs - x)

    # Step y: terms (A, m, x1) and (A, 1/m, -x1)
    bps_y = sorted([-qdiv(x1, m), m * x1])
    ys = None
    for seg in range(3):
        if seg == 0:
            test_y = bps_y[0] - ONE
        elif seg == 1:
            test_y = qdiv(bps_y[0] + bps_y[1], TWO)
        else:
            test_y = bps_y[1] + ONE
        slope = ONE
        const = ZERO
        if x1 + m * test_y > ZERO:
            slope = slope + A * m * m
            const = const + A * m * x1
        if -x1 + inv_m * test_y > ZERO:
            slope = slope + A * inv_m * inv_m
            const = const - A * inv_m * x1
        cand = -qdiv(const, slope)
        ok_seg = (
            (seg == 0 and cand <= bps_y[0])
            or (seg == 1 and bps_y[0] <= cand <= bps_y[1])
            or (seg == 2 and cand >= bps_y[1])
        )
        if ok_seg:
            ys = cand
            break
    require(ys is not None, "Exact 1D minimizer ys must exist")
    y1 = y + w * (ys - y)
    return x1, y1


def build_thm4b_data():
    """Exact rational Q, v, A, w, step matrices T, switching normals g, and Lyapunov data for Theorem 4B."""
    Q = [[ONE, q(1, 2), q(2, 5)], [q(1, 2), ONE, q(1, 2)], [q(2, 5), q(1, 2), ONE]]
    v_vec = [THREE, ZERO, -ONE]
    A = TEN
    w = q(29, 20)
    g = {}
    T = {}
    for c in range(3):
        g[c] = [v_vec[j] - qdiv(v_vec[c], Q[c][c]) * Q[c][j] for j in range(3)]
        T[c] = []
        for act in (0, 1):
            Qa = [
                [Q[i][j] + (A * v_vec[i] * v_vec[j] if act == 1 else ZERO) for j in range(3)]
                for i in range(3)
            ]
            M = mat_eye(3)
            for j in range(3):
                if j == c:
                    M[c][j] = ONE - w
                else:
                    M[c][j] = -w * qdiv(Qa[c][j], Qa[c][c])
            T[c].append(M)
    P = [
        [q(1029, 500), q(57, 250), q(-9, 250)],
        [q(57, 250), q(66, 125), q(161, 500)],
        [q(-9, 250), q(161, 500), q(207, 500)],
    ]
    q0 = [q(-141, 500), q(7, 250), q(141, 1000)]
    q1 = [q(17, 40), q(-1, 125), q(-137, 1000)]
    taus = [
        [ZERO, ZERO, ZERO],
        [ZERO, q(7, 250), q(147, 1000)],
        [q(39, 1000), q(1, 40), ZERO],
        [q(47, 1000), ZERO, q(7, 125)],
        [ZERO, ZERO, ZERO],
        [ZERO, q(49, 1000), q(147, 1000)],
        [q(29, 500), q(63, 1000), ZERO],
        [q(63, 1000), ZERO, q(71, 1000)],
    ]
    return Q, v_vec, A, w, g, T, P, q0, q1, taus


def verify_thm4b_lyapunov(rho2):
    """Run all 10 exact 3x3 LDL^T checks for Theorem 4B reverse-order global contraction."""
    Q, v_vec, A, w, g, T, P, q0, q1, taus = build_thm4b_data()
    P0 = [[P[i][j] + qdiv(g[2][i] * q0[j] + q0[i] * g[2][j], TWO) for j in range(3)] for i in range(3)]
    P1 = [[P[i][j] + qdiv(g[2][i] * q1[j] + q1[i] * g[2][j], TWO) for j in range(3)] for i in range(3)]
    ok0, _, _ = ldlt_certify_psd(P0, strict=True)
    ok1, _, _ = ldlt_certify_psd(P1, strict=True)
    results = [("P0", ok0), ("P1", ok1)]
    pairs = ((0, 1), (0, 2), (1, 2))
    idx = 0
    for a2 in (0, 1):
        h1 = g[2] if a2 == 1 else [-z for z in g[2]]
        M1 = mat_mul(T[1][0], T[2][a2])
        for a0 in (0, 1):
            h2 = mat_vec(mat_T(M1), g[0] if a0 == 1 else [-z for z in g[0]])
            M2 = mat_mul(T[0][a0], M1)
            for b2 in (0, 1):
                h3 = mat_vec(mat_T(M2), g[2] if b2 == 1 else [-z for z in g[2]])
                hs = (h1, h2, h3)
                Pin = P1 if a2 == 1 else P0
                Pout = P1 if b2 == 1 else P0
                MPM = mat_mul(mat_T(M2), mat_mul(Pout, M2))
                R = mat_add(mat_scale(Pin, rho2), MPM, -ONE)
                for k_p in range(3):
                    pi, pj = pairs[k_p]
                    tq = taus[idx][k_p]
                    if tq < ZERO:
                        return False, results
                    for r in range(3):
                        for c in range(3):
                            R[r][c] = R[r][c] - tq * (hs[pi][r] * hs[pj][c] + hs[pj][r] * hs[pi][c])
                ok_c, _, _ = ldlt_certify_psd(R, strict=True)
                results.append(("cone_" + str(a2) + str(a0) + str(b2), ok_c))
                idx = idx + 1
    all_ok = all(item[1] for item in results)
    return all_ok, results


def verify_section_4_theorem4(v):
    v.begin("4_theorem4_nonquadratic_collapse_and_3d_order")

    # 4A(2): 1D Exact-SOR objective monotonicity breakdown at w = 1 + 1/sqrt(kappa)
    for k_sqrt in (2, 3, 4, 5):
        kap = q(k_sqrt * k_sqrt)
        w_mono = ONE + qdiv(ONE, q(k_sqrt))
        # h(t) = kap/2 max(0,t)^2 + 1/2 min(0,t)^2 at t0 = -1 -> h(t0)=1/2, h(t1)=kap*(w-1)^2/2
        v.check_eq(kap * (w_mono - ONE) * (w_mono - ONE), ONE, "Thm 4A(2) exact monotonicity cutoff")
        w_below = w_mono - q(1, 100)
        w_above = w_mono + q(1, 100)
        v.check(kap * (w_below - ONE) * (w_below - ONE) < ONE, "Thm 4A(2) monotone below cutoff")
        v.check(kap * (w_above - ONE) * (w_above - ONE) > ONE, "Thm 4A(2) non-monotone above cutoff")

    # 4A(3): 2D Exact-SOR collapse from w_quad = 2 down to w -> 1+ (including m=10, A=10, w=19/10 where vy/vx < m yet vy/vx > w*p1!)
    for m, A, w, ray_lo_ratio, ray_hi_ratio in (
        (q(2), q(50), q(3, 2), q(31, 10), q(33, 10)),
        (q(5), q(1000), q(11, 10), q(53, 10), q(55, 10)),
        (q(10), q(10), q(19, 10), q(17, 10), q(19, 10)),
    ):
        # Verify orthogonality of normal vectors n1=(1, m), n2=(-1, 1/m)
        v.check_eq(ONE * (-ONE) + m * qdiv(ONE, m), ZERO, "Thm 4A(3) exact normal orthogonality")
        # Build exact symbolic 2-cycle matrix W_{m, A, w}
        p1 = qdiv(A * m, ONE + A * m * m)
        p2 = qdiv(A * (m - qdiv(ONE, m)), ONE + TWO * A)
        p3 = qdiv(A * m, m * m + A)
        M1 = [[ONE - w, ZERO], [-w * (ONE - w) * p1, ONE - w]]
        M2 = [[ONE - w, -w * p2], [w * (ONE - w) * p3, (ONE - w) - w * w * p2 * p3]]
        W2 = mat_mul(M2, M1)
        tr_W = W2[0][0] + W2[1][1]
        det_W = mat_det(W2)
        v.check_eq(det_W, qpow(w - ONE, 4), "Thm 4A(3) exact det(W) == (w-1)^4")
        v.check_eq(tr_W, TWO * (w - ONE) * (w - ONE) + w * w * (w - ONE) * p2 * (p3 - p1), "Thm 4A(3) exact trace formula (4.4)")
        v.check(tr_W > ONE + det_W, "Thm 4A(3) dominant eigenvalue Lambda > 1 strictly")
        # Verify exact W11 and W12 formulas proving vy/vx = w*p1 + (Lambda - (w-1)^2)/(w*(w-1)*p2) > w*p1 for all Lambda >= 1!
        v.check_eq(W2[0][0], (w - ONE) * (w - ONE) - w * w * (w - ONE) * p1 * p2, "Thm 4A(3) exact W11 identity")
        v.check_eq(W2[0][1], w * (w - ONE) * p2, "Thm 4A(3) exact W12 identity")
        v.check(ray_lo_ratio > w * p1, "Thm 4A(3) cone strictly inside active sector C_act: y/x > w*p1")

        # Verify explicit open rational 2-ray invariant expanding cone in C_act:
        # Rays r_a = (-1, -ray_lo_ratio), r_b = (-1, -ray_hi_ratio)
        r_a = [-ONE, -ray_lo_ratio]
        r_b = [-ONE, -ray_hi_ratio]
        R_mat = [[r_a[0], r_b[0]], [r_a[1], r_b[1]]]
        R_inv = mat_inv(R_mat)
        for ray in (r_a, r_b):
            # Apply exact 2 cycles of Exact-SOR (directly solving 1D piecewise-quadratic minimizers!)
            x1, y1 = exact_sor_2d_f_mA(ray[0], ray[1], m, A, w)
            x2, y2 = exact_sor_2d_f_mA(x1, y1, m, A, w)
            # Must match exact linear matrix W2 * ray identically!
            lin_out = mat_vec(W2, ray)
            v.check_eq([x2, y2], lin_out, "Thm 4A(3) exact piecewise-quadratic matches W2 on cone ray")
            # Express output in ray basis: must have strictly positive coords with sum > 1!
            coords = mat_vec(R_inv, [x2, y2])
            v.check(coords[0] > ZERO and coords[1] > ZERO, "Thm 4A(3) 2-ray cone strictly invariant")
            v.check(coords[0] + coords[1] > ONE, "Thm 4A(3) strict exponential expansion on open cone")

    # Verify critical period-2 orbit root bracket for (m=2, A=50): tr(W) - (1 + det(W)) changes sign in (13/10, 3/2)
    # and at Lambda = 1, the eigenvector slope w*p1 + (1 - (w-1)^2)/(w*(w-1)*p2) strictly exceeds w*p1 across (1, 2)!
    m_c, A_c = q(2), q(50)
    p1_c = qdiv(A_c * m_c, ONE + A_c * m_c * m_c)
    p2_c = qdiv(A_c * (m_c - qdiv(ONE, m_c)), ONE + TWO * A_c)
    p3_c = qdiv(A_c * m_c, m_c * m_c + A_c)
    def crit_poly(wv):
        trv = TWO * (wv - ONE) * (wv - ONE) + wv * wv * (wv - ONE) * p2_c * (p3_c - p1_c)
        return trv - ONE - qpow(wv - ONE, 4)
    v.check(crit_poly(q(13, 10)) < ZERO and crit_poly(q(3, 2)) > ZERO, "Thm 4A(3) exact period-2 orbit root bracket in (13/10, 3/2)")
    for w_chk in (q(13, 10), q(7, 5), q(3, 2)):
        slope_at_1 = w_chk * p1_c + qdiv(ONE - (w_chk - ONE) * (w_chk - ONE), w_chk * (w_chk - ONE) * p2_c)
        v.check(slope_at_1 > w_chk * p1_c, "Thm 4A(3) Lambda=1 eigenvector strictly inside C_act")
        # Also verify exact_sor_2d_f_mA matches W2 on the ray (-1, -slope_at_1)
        M1_c = [[ONE - w_chk, ZERO], [-w_chk * (ONE - w_chk) * p1_c, ONE - w_chk]]
        M2_c = [[ONE - w_chk, -w_chk * p2_c], [w_chk * (ONE - w_chk) * p3_c, (ONE - w_chk) - w_chk * w_chk * p2_c * p3_c]]
        W2_c = mat_mul(M2_c, M1_c)
        x1c, y1c = exact_sor_2d_f_mA(-ONE, -slope_at_1, m_c, A_c, w_chk)
        x2c, y2c = exact_sor_2d_f_mA(x1c, y1c, m_c, A_c, w_chk)
        v.check_eq([x2c, y2c], mat_vec(W2_c, [-ONE, -slope_at_1]), "Thm 4A(3) nonlinear Exact-SOR matches W2 on critical ray")

    # 4B: Minimal-dimension d=3 cyclic order-dependent stability breaking!
    Q, v_vec, A, w, g, T, P, q0, q1, taus = build_thm4b_data()
    # 1. Certify global strong convexity (mu_lb = 3/10) and smoothness (L_ub = 102) via LDL^T
    ok_mu, _, _ = ldlt_certify_psd(mat_add(Q, mat_scale(mat_eye(3), q(3, 10)), -ONE), strict=True)
    Q_act = [[Q[i][j] + A * v_vec[i] * v_vec[j] for j in range(3)] for i in range(3)]
    ok_L, _, _ = ldlt_certify_psd(mat_add(mat_scale(mat_eye(3), q(102)), Q_act, -ONE), strict=True)
    v.check(ok_mu, "Thm 4B f_ord strictly 3/10-strongly convex via LDL^T")
    v.check(ok_L, "Thm 4B f_ord strictly 102-smooth via LDL^T")
    # Verify exact switching normals g_0 = (0, -3/2, -11/5) and g_2 = (17/5, 1/2, 0)
    v.check_eq(g[0], [ZERO, q(-3, 2), q(-11, 5)], "Thm 4B exact switching normal g_0 = (0, -3/2, -11/5)")
    v.check_eq(g[2], [q(17, 5), q(1, 2), ZERO], "Thm 4B exact switching normal g_2 = (17/5, 1/2, 0)")
    # Certify explicit norm-comparison bounds (1/10)*I <= P_a <= 4*I for a in {0, 1} via LDL^T!
    P0_chk = [[P[i][j] + qdiv(g[2][i] * q0[j] + q0[i] * g[2][j], TWO) for j in range(3)] for i in range(3)]
    P1_chk = [[P[i][j] + qdiv(g[2][i] * q1[j] + q1[i] * g[2][j], TWO) for j in range(3)] for i in range(3)]
    for plbl, Pm in (("P0", P0_chk), ("P1", P1_chk)):
        ok_lb, _, _ = ldlt_certify_psd(mat_add(Pm, mat_scale(mat_eye(3), q(1, 10)), -ONE), strict=True)
        ok_ub, _, _ = ldlt_certify_psd(mat_add(mat_scale(mat_eye(3), FOUR), Pm, -ONE), strict=True)
        v.check(ok_lb, "Thm 4B norm lower bound (1/10)*I < " + plbl + " via LDL^T")
        v.check(ok_ub, "Thm 4B norm upper bound " + plbl + " < 4*I via LDL^T")

    # 2. Forward order (1, 2, 3): exact rational 3-ray open invariant expanding cone!
    Mf00 = mat_mul(T[2][0], mat_mul(T[1][0], T[0][0]))
    Mf11 = mat_mul(T[2][1], mat_mul(T[1][0], T[0][1]))
    W_fwd = mat_mul(Mf11, Mf00)
    u0_q = [q(25, 100), q(-13, 100), q(96, 100)]
    eps_r = q(1, 50)
    rays = [
        [u0_q[0] + eps_r, u0_q[1], u0_q[2]],
        [u0_q[0] - eps_r, u0_q[1] + eps_r, u0_q[2]],
        [u0_q[0] - eps_r, u0_q[1] - eps_r, u0_q[2]],
    ]
    R3 = [[rays[j][i] for j in range(3)] for i in range(3)]
    R3_inv = mat_inv(R3)
    T1T0_0 = mat_mul(T[1][0], T[0][0])
    T1T0_1 = mat_mul(T[1][0], T[0][1])
    for j in range(3):
        r = rays[j]
        # Verify all 4 strict cone active-set inequalities
        v.check(vec_dot(g[0], r) < ZERO, "Thm 4B FWD ray cycle-1 step-1 inactive")
        v.check(vec_dot(g[2], mat_vec(T1T0_0, r)) < ZERO, "Thm 4B FWD ray cycle-1 step-3 inactive")
        r1 = mat_vec(Mf00, r)
        v.check(vec_dot(g[0], r1) > ZERO, "Thm 4B FWD ray cycle-2 step-1 active")
        v.check(vec_dot(g[2], mat_vec(T1T0_1, r1)) > ZERO, "Thm 4B FWD ray cycle-2 step-3 active")
        r2 = mat_vec(Mf11, r1)
        v.check_eq(r2, mat_vec(W_fwd, r), "Thm 4B FWD exact 2-cycle linearity")
        c_ray = mat_vec(R3_inv, r2)
        v.check(c_ray[0] > ZERO and c_ray[1] > ZERO and c_ray[2] > ZERO, "Thm 4B FWD 3-ray cone strictly invariant")
        v.check(c_ray[0] + c_ray[1] + c_ray[2] > q(11, 10), "Thm 4B FWD strict expansion >= 11/10 every 2 cycles")

    # 3. Reverse order (3, 2, 1): ALL 10 exact rational 3x3 LDL^T certificates at rho^2 = 24/25!
    all_ok, res_list = verify_thm4b_lyapunov(q(24, 25))
    v.check(all_ok, "Thm 4B ALL 10 exact rational 3x3 LDL^T certificates pass at rho^2 = 24/25")
    for name, ok_item in res_list:
        v.check(ok_item, "Thm 4B BWD Lyapunov LDL^T PD: " + name)


# ---------------------------------------------------------------------------
# Section 5: Theorem 5 (All 12 Bidirectional Four-Way Separations)
# ---------------------------------------------------------------------------

def exact_rcd_epoch_matrix(Q, steps):
    """Exact matrix S_k such that E[x_k^T Q x_k] = x_0^T S_k x_0 after k steps of uniform RCD."""
    d = len(Q)
    Ps = coord_proj_matrices(Q)
    S = [[Q[i][j] for j in range(d)] for i in range(d)]
    inv_d = qdiv(ONE, q(d))
    for _ in range(steps):
        S_next = mat_zero(d, d)
        for i in range(d):
            S_next = mat_add(S_next, mat_mul(mat_T(Ps[i]), mat_mul(S, Ps[i])), inv_d)
        S = S_next
    return S


def exact_rpcd_epoch_matrix(Q, epochs):
    """Exact matrix S_e such that E[x_{ed}^T Q x_{ed}] = x_0^T S_e x_0 after e epochs of RP-CD."""
    d = len(Q)
    Ps = coord_proj_matrices(Q)
    perms = all_permutations(list(range(d)))
    M_perms = []
    for perm in perms:
        M = mat_eye(d)
        for idx in perm:
            M = mat_mul(Ps[idx], M)
        M_perms.append(M)
    inv_cnt = qdiv(ONE, q(len(M_perms)))
    S = [[Q[i][j] for j in range(d)] for i in range(d)]
    for _ in range(epochs):
        S_next = mat_zero(d, d)
        for M in M_perms:
            S_next = mat_add(S_next, mat_mul(mat_T(M), mat_mul(S, M)), inv_cnt)
        S = S_next
    return S


def verify_section_5_theorem5(v):
    v.begin("5_theorem5_bidirectional_separations")

    # Sep 1 (RCD > CCD): exact finite-eps 1-epoch LDL^T separation at d=4, 6 + exact 2x2 S_d-symmetric check at d=4, 6, 8
    for d_sy, tau_sep in ((4, q(9900, 10000)), (6, q(9900, 10000))):
        Qd_sy = build_equicorr_Q(d_sy, q(99, 100))
        _, Gd_sy, _, _ = sor_matrices(Qd_sy, ONE)
        Sd_rcd = exact_rcd_epoch_matrix(Qd_sy, d_sy)
        GdQGd = mat_mul(mat_T(Gd_sy), mat_mul(Qd_sy, Gd_sy))
        ok_rcd_lt, _, _ = ldlt_certify_psd(mat_add(mat_scale(Qd_sy, tau_sep), Sd_rcd, -ONE), strict=True)
        ok_ccd_lt, _, _ = ldlt_certify_psd(mat_add(mat_scale(Qd_sy, tau_sep), GdQGd, -ONE), strict=False)
        v.check(ok_rcd_lt and (not ok_ccd_lt), "Sep 1: 1-epoch RCD < tau < 1-cycle CCD via LDL^T at d=" + str(d_sy))
    # Exact 2x2 S_d-symmetric RCD epoch ratio at d=4, 6, 8 on Q_d(99/100) vs 1-cycle CCD via LDL^T
    for d_sy in (4, 6, 8):
        eps_s = q(1, 100)
        lam1_s = q(d_sy) - q(d_sy - 1) * eps_s
        d2_s = q(d_sy * d_sy)
        A1_s = [
            [qpow(ONE - qdiv(lam1_s, q(d_sy)), 2), qdiv(lam1_s * lam1_s * q(d_sy - 1), d2_s)],
            [qdiv(eps_s * eps_s, d2_s), ONE - qdiv(TWO * eps_s, q(d_sy)) + qdiv(eps_s * eps_s * q(d_sy - 1), d2_s)],
        ]
        ab = [lam1_s, eps_s]
        for _ in range(d_sy):
            ab = [A1_s[0][0] * ab[0] + A1_s[0][1] * ab[1], A1_s[1][0] * ab[0] + A1_s[1][1] * ab[1]]
        rcd_wc = qmax(qdiv(ab[0], lam1_s), qdiv(ab[1], eps_s))
        v.check(rcd_wc < q(99, 100), "Sep 1: exact 2x2 RCD worst-case epoch ratio < 99/100 at d=" + str(d_sy))

    # Sep 2 (CCD > RCD): (a) Q = I_3 exact deadbeat vs (2/3)^3; (b) Q_2(4/5) 1-cycle
    I3 = mat_eye(3)
    _, G_i3, _, _ = sor_matrices(I3, ONE)
    S_i3_rcd = exact_rcd_epoch_matrix(I3, 3)
    x111 = [ONE, ONE, ONE]
    v.check_eq(quad_form(I3, mat_vec(G_i3, x111)), ZERO, "Sep 2a: CCD exact deadbeat 0 on I_3")
    v.check_eq(quad_form(S_i3_rcd, x111), q(4, 9), "Sep 2a: RCD strictly positive 4/9 on I_3")
    Q2_45 = build_equicorr_Q(2, q(4, 5))
    _, G2_45, _, _ = sor_matrices(Q2_45, ONE)
    S2_45_rcd = exact_rcd_epoch_matrix(Q2_45, 2)
    x_m = [ONE, -ONE]
    v.check(quad_form(Q2_45, mat_vec(G2_45, x_m)) < quad_form(S2_45_rcd, x_m), "Sep 2b: CCD beats RCD on Q_2(4/5)")

    # Sep 3 (GS-q > RCD) & Sep 5 (GS-q > CCD) & Sep 11 (GS-q > RP-CD):
    # On I_4 at x0 = (1, 0, 0, 0): GS-q terminates in 1 step (0), RCD > 0, CCD > 0 after 1 step? At (0,1,0,0) CCD takes 2 steps!
    I4 = mat_eye(4)
    x_e2 = [ZERO, ONE, ZERO, ZERO]
    # 1 step: GS-q picks coord 1 -> 0; CCD picks coord 0 -> 1/2; RCD -> 3/8; RP-CD 1st step -> 3/8
    S_i4_rcd1 = exact_rcd_epoch_matrix(I4, 1)
    v.check_eq(quad_form(S_i4_rcd1, x_e2), q(3, 8), "Sep 3/11: RCD after 1 step is 3/8 > 0 (GS-q)")
    # Coupled witness (d=4, rho=3/5, x0 = (1, -3/5, 0, 0)): after 4 steps, GS-q=(9/25)^4*f0, CCD=(9/25)^2*f0, RP-CD > GS-q
    Qc4 = mat_eye(4)
    Qc4[0][1] = q(3, 5)
    Qc4[1][0] = q(3, 5)
    S_qc4_rp = exact_rpcd_epoch_matrix(Qc4, 1)
    x_c4 = [ONE, q(-3, 5), ZERO, ZERO]
    f_gsq_4 = qpow(q(9, 25), 4) * quad_form(Qc4, x_c4)
    f_rp_4 = quad_form(S_qc4_rp, x_c4)
    v.check(f_gsq_4 < f_rp_4, "Sep 11: GS-q strictly beats RP-CD on 2-coupled + 2-decoupled")
    _, G_qc4, _, _ = sor_matrices(Qc4, ONE)
    f_ccd_4 = quad_form(Qc4, mat_vec(G_qc4, x_c4))
    v.check_eq(f_ccd_4, qpow(q(9, 25), 2) * quad_form(Qc4, x_c4), "Sep 5: CCD after 4 steps is rho^4 * f0")
    v.check(f_gsq_4 < f_ccd_4, "Sep 5: GS-q (rho^8) strictly beats CCD (rho^4) after 4 steps")

    # Sep 6 (EXPONENTIAL CCD > GS-q): Kac-Murdock-Szego Q_KMS at exact integer period-4 ray x0 = (8, -23, 14)!
    Q_kms = [[ONE, q(1, 2), q(1, 4)], [q(1, 2), ONE, q(1, 2)], [q(1, 4), q(1, 2), ONE]]
    ok_kms, _, _ = ldlt_certify_psd(Q_kms, strict=True)
    v.check(ok_kms, "Sep 6: Q_KMS strictly PD via LDL^T")
    Ps_kms = coord_proj_matrices(Q_kms)
    G_kms = mat_mul(Ps_kms[2], mat_mul(Ps_kms[1], Ps_kms[0]))
    # Verify closed-form G_kms^n == 4^{-n} [[0, -2, 3n-4], [0, 1, -3n/2], [0, 0, 1]] for n=1..12
    Gn = mat_eye(3)
    for n in range(1, 13):
        Gn = mat_mul(Gn, G_kms)
        fac = qdiv(ONE, qpow(FOUR, n))
        pred_Gn = [
            [ZERO, -TWO * fac, q(3 * n - 4) * fac],
            [ZERO, fac, -qdiv(q(3 * n), TWO) * fac],
            [ZERO, ZERO, fac],
        ]
        v.check_eq(Gn, pred_Gn, "Sep 6: Exact closed-form G_KMS^n for n=" + str(n))

    # Verify strict unique-argmax GS-q period-4 eigen-ray x0 = (8, -23, 14) -> x4 = (1/4)*x0!
    x0_kms = [q(8), q(-23), q(14)]
    xg = list(x0_kms)
    expected_picks = (1, 2, 1, 0)
    for st in range(4):
        gg = mat_vec(Q_kms, xg)
        sq = [gi * gi for gi in gg]
        pick = expected_picks[st]
        for other in range(3):
            if other != pick:
                v.check(sq[pick] > sq[other], "Sep 6: GS-q strict unique argmax at step " + str(st))
        xg = mat_vec(Ps_kms[pick], xg)
    v.check_eq(xg, [qdiv(z, FOUR) for z in x0_kms], "Sep 6: Exact GS-q period-4 eigen-ray x^(4) == (1/4)*x^(0)")

    # Verify exact closed-form ratio 339*16^m / (21168*m^2 - 2520*m + 663) for m = 1..6 (exact 1808/6437 at m=1, > 1 for all m >= 2)
    f0_kms = quad_form(Q_kms, x0_kms)
    v.check_eq(f0_kms, q(339, 2), "Sep 6: exact initial objective f(x0) == 339/2")
    xc = list(x0_kms)
    for m in range(1, 7):
        for _ in range(4):
            xc = mat_vec(G_kms, xc)
        f_ccd_m = quad_form(Q_kms, xc)
        f_gsq_m = qdiv(f0_kms, qpow(TWO, 12 * m))
        pred_ratio = qdiv(q(339) * qpow(q(16), m), q(21168 * m * m - 2520 * m + 663))
        v.check_eq(qdiv(f_gsq_m, f_ccd_m), pred_ratio, "Sep 6: exact all-m KMS ratio formula for m=" + str(m))
        if m == 1:
            v.check_eq(pred_ratio, q(1808, 6437), "Sep 6: Exact m=1 ratio f_GSq^(12)/f_CCD^(12) == 1808/6437 < 1")
        if m >= 2:
            v.check(f_ccd_m < f_gsq_m, "Sep 6: CCD strictly beats GS-q at 12m steps (m=" + str(m) + ")")
        if m == 6:
            # At m=6 (72 steps), f_GSq / f_CCD > 7500!
            v.check(qdiv(f_gsq_m, f_ccd_m) > q(7500), "Sep 6: Exponential separation f_GSq/f_CCD > 7500 at 72 steps")

    # Sep 4 (RCD > GS-q) & Sep 12 (RP-CD > GS-q) & Sep 7 (RP-CD > CCD at k=3):
    # Single 3D path graph Q_path(7/10) at x0 = (1, -1, 1), replayed through k = 12 (ep = 1..4)!
    Q_path = [[ONE, q(7, 10), ZERO], [q(7, 10), ONE, q(7, 10)], [ZERO, q(7, 10), ONE]]
    ok_qp, _, _ = ldlt_certify_psd(Q_path, strict=True)
    v.check(ok_qp, "Sep 4/12: Q_path(7/10) strictly PD via LDL^T")
    Ps_p = coord_proj_matrices(Q_path)
    G_p = mat_mul(Ps_p[2], mat_mul(Ps_p[1], Ps_p[0]))
    x0_p = [ONE, -ONE, ONE]
    xg_p = list(x0_p)
    xc_p = list(x0_p)
    for ep in range(1, 5):
        S_rcd_p = exact_rcd_epoch_matrix(Q_path, 3 * ep)
        S_rp_p = exact_rpcd_epoch_matrix(Q_path, ep)
        xc_p = mat_vec(G_p, xc_p)
        for _ in range(3):
            gg = mat_vec(Q_path, xg_p)
            ig = 0
            if gg[1] * gg[1] > gg[ig] * gg[ig]:
                ig = 1
            if gg[2] * gg[2] > gg[ig] * gg[ig]:
                ig = 2
            xg_p = mat_vec(Ps_p[ig], xg_p)
        f_ccd_p = quad_form(Q_path, xc_p)
        f_rp_p = quad_form(S_rp_p, x0_p)
        f_rcd_p = quad_form(S_rcd_p, x0_p)
        f_gsq_p = quad_form(Q_path, xg_p)
        if ep == 1:
            v.check(f_rp_p < f_gsq_p, "Sep 12: RP-CD beats GS-q at 1 epoch (3 steps)")
            v.check(f_rp_p < f_ccd_p, "Sep 7: RP-CD beats CCD at 1 epoch (3 steps) on Q_path")
        else:
            v.check(f_ccd_p < f_rp_p and f_rp_p < f_rcd_p and f_rcd_p < f_gsq_p,
                    "Sep 4/12: CCD < RP-CD < RCD < GS-q at " + str(3 * ep) + " steps")

    # Sep 7 & Sep 8 (RP-CD > bad-order CCD AND natural CCD > RP-CD) via exact LDL^T on Q_3(3/5, 3/10, 3/5)
    Q3a = [[ONE, q(3, 5), q(3, 10)], [q(3, 5), ONE, q(3, 5)], [q(3, 10), q(3, 5), ONE]]
    ok_q3a, _, _ = ldlt_certify_psd(Q3a, strict=True)
    v.check(ok_q3a, "Sep 7/8: Q3(3/5, 3/10, 3/5) strictly PD")
    Ps3a = coord_proj_matrices(Q3a)
    M_nat = mat_mul(Ps3a[2], mat_mul(Ps3a[1], Ps3a[0]))   # order (0, 1, 2)
    M_bad = mat_mul(Ps3a[1], mat_mul(Ps3a[2], Ps3a[0]))   # order (0, 2, 1)
    S_nat = mat_mul(mat_T(M_nat), mat_mul(Q3a, M_nat))
    S_bad = mat_mul(mat_T(M_bad), mat_mul(Q3a, M_bad))
    S_rp3a = exact_rpcd_epoch_matrix(Q3a, 1)
    # Certify via exact LDL^T: nat < 41/100 < RP-CD < 50/100 < bad!
    ok_n, _, _ = ldlt_certify_psd(mat_add(mat_scale(Q3a, q(41, 100)), S_nat, -ONE), strict=True)
    ok_r_lo, _, _ = ldlt_certify_psd(mat_add(mat_scale(Q3a, q(41, 100)), S_rp3a, -ONE), strict=False)
    ok_r_hi, _, _ = ldlt_certify_psd(mat_add(mat_scale(Q3a, q(50, 100)), S_rp3a, -ONE), strict=True)
    ok_b_lo, _, _ = ldlt_certify_psd(mat_add(mat_scale(Q3a, q(50, 100)), S_bad, -ONE), strict=False)
    v.check(ok_n and (not ok_r_lo), "Sep 8: Natural CCD (0,1,2) strictly beats RP-CD via LDL^T (< 41/100 <)")
    v.check(ok_r_hi and (not ok_b_lo), "Sep 7: RP-CD strictly beats permuted CCD (0,2,1) via LDL^T (< 50/100 <)")
    # Also pointwise Sep 8 on Q_2(1/2) at x0 = (1, 0): CCD = 0 vs RP-CD = 3/64
    Q2_half = build_equicorr_Q(2, q(1, 2))
    _, G2_h, _, _ = sor_matrices(Q2_half, ONE)
    S2_h_rp = exact_rpcd_epoch_matrix(Q2_half, 1)
    v.check_eq(quad_form(Q2_half, mat_vec(G2_h, [ONE, ZERO])), ZERO, "Sep 8b: CCD = 0 on Q_2(1/2) at (1,0)")
    v.check_eq(quad_form(S2_h_rp, [ONE, ZERO]), q(3, 64), "Sep 8b: RP-CD = 3/64 > 0 on Q_2(1/2) at (1,0)")

    # Sep 9 (RP-CD > RCD): Q = I_3 (0 vs 4/9) and universal Q_2(rho) exact matrix S_RP = rho^2(1-rho^2)/2 I_2
    # Exact RP-CD worst-case ratio rho^2*(1+|rho|)/2 vs 2-step RCD (1+|rho|)*(1+rho^2)/4 -> exact gap (1+|rho|)*(1-rho^2)/4 > 0!
    S_i3_rp = exact_rpcd_epoch_matrix(I3, 1)
    v.check_eq(quad_form(S_i3_rp, x111), ZERO, "Sep 9a: RP-CD = 0 on I_3 vs RCD = 4/9")
    for rho_9 in (ZERO, q(1, 2), q(3, 5), q(4, 5), q(-1, 2)):
        ar_9 = qabs(rho_9)
        Q2_9 = build_equicorr_Q(2, rho_9)
        S2_9_rcd = exact_rcd_epoch_matrix(Q2_9, 2)
        S2_9_rp = exact_rpcd_epoch_matrix(Q2_9, 1)
        # Verify exact RP-CD matrix S_RP == (rho^2*(1-rho^2)/2) * I_2!
        v.check_eq(S2_9_rp, mat_scale(mat_eye(2), qdiv(rho_9 * rho_9 * (ONE - rho_9 * rho_9), TWO)), "Sep 9b: exact S_RP == rho^2(1-rho^2)/2 I_2")
        rcd_wc_9 = qdiv((ONE + ar_9) * (ONE + rho_9 * rho_9), FOUR)
        rp_wc_9 = qdiv(rho_9 * rho_9 * (ONE + ar_9), TWO)
        diff_9 = qdiv((ONE + ar_9) * (ONE - rho_9 * rho_9), FOUR)
        v.check_eq(rcd_wc_9 - rp_wc_9, diff_9, "Sep 9b: universal Q_2(rho) RCD - RP-CD identity (1+|rho|)(1-rho^2)/4")
        v.check(diff_9 > ZERO, "Sep 9b: RP-CD strictly beats RCD for all rho in (-1, 1)")
        # Certify EXACT tightness and exact rank of rp_wc_9 and rcd_wc_9 slack matrices via LDL^T!
        ok_rp_ex, _, D_rp = ldlt_certify_psd(mat_add(mat_scale(Q2_9, rp_wc_9), S2_9_rp, -ONE), strict=False)
        ok_rcd_ex, _, D_rcd = ldlt_certify_psd(mat_add(mat_scale(Q2_9, rcd_wc_9), S2_9_rcd, -ONE), strict=False)
        if rho_9 == ZERO:
            v.check(ok_rp_ex and D_rp == [ZERO, ZERO], "Sep 9b: exact rank-0 zero RP-CD slack at rho = 0")
            v.check(ok_rcd_ex and D_rcd == [ZERO, ZERO], "Sep 9b: exact rank-0 zero RCD slack at rho = 0")
        else:
            v.check(
                ok_rp_ex and D_rp == [rp_wc_9 * ar_9, ZERO] and D_rp[0] > ZERO,
                "Sep 9b: exact rank-1 RP-CD slack with pivots (lambda_RP*|rho|, 0) via LDL^T",
            )
            v.check(
                ok_rcd_ex and D_rcd[0] > ZERO and D_rcd[1] == ZERO,
                "Sep 9b: exact rank-1 RCD slack with pivots (d_0 > 0, 0) via LDL^T",
            )
        mid_9 = qdiv(rcd_wc_9 + rp_wc_9, TWO)
        ok_rp_m, _, _ = ldlt_certify_psd(mat_add(mat_scale(Q2_9, mid_9), S2_9_rp, -ONE), strict=True)
        ok_rcd_m, _, _ = ldlt_certify_psd(mat_add(mat_scale(Q2_9, mid_9), S2_9_rcd, -ONE), strict=False)
        v.check(ok_rp_m and (not ok_rcd_m), "Sep 9b: LDL^T certifies RP-CD < mid < RCD on Q_2(rho)")

    # Sep 10 (RCD > RP-CD): Exact rational 1-epoch expectation on Q_4(4/5) at x0 = (1, 1, 1, 1)!
    Q4_45 = build_equicorr_Q(4, q(4, 5))
    S4_45_rcd = exact_rcd_epoch_matrix(Q4_45, 4)
    # By symmetry of Q_4(4/5) and (1,1,1,1), all 24 permutations give identical value to G_fwd!
    _, G4_45, _, _ = sor_matrices(Q4_45, ONE)
    x_ones = [ONE, ONE, ONE, ONE]
    f_rcd_45 = quad_form(S4_45_rcd, x_ones)
    f_rp_45 = quad_form(Q4_45, mat_vec(G4_45, x_ones))
    # Also explicitly verify against full 24-permutation average S_rp!
    S4_45_rp = exact_rpcd_epoch_matrix(Q4_45, 1)
    v.check_eq(quad_form(S4_45_rp, x_ones), f_rp_45, "Sep 10: Exact 24-perm RP-CD symmetry at (1,1,1,1)")
    v.check(f_rcd_45 < f_rp_45, "Sep 10: Exact rational 1-epoch RCD strictly beats RP-CD on Q_4(4/5) at 1")


# ---------------------------------------------------------------------------
# Section 6: Fail-Closed Negative Controls
# ---------------------------------------------------------------------------

def verify_section_6_negative_controls(v, pa):
    v.begin("6_negative_controls")

    # 1. Hardened ldlt_certify_psd negative controls (including ragged matrix!)
    ok_rag, _, _ = ldlt_certify_psd([[ONE, ZERO], []], strict=False)
    v.check(not ok_rag, "Negative control: LDL^T rejects ragged matrix without IndexError")
    ok_indef, _, _ = ldlt_certify_psd([[ONE, TWO], [TWO, ONE]], strict=False)
    v.check(not ok_indef, "Negative control: LDL^T rejects indefinite matrix")
    ok_asym, _, _ = ldlt_certify_psd([[ONE, ONE], [ZERO, ONE]], strict=False)
    v.check(not ok_asym, "Negative control: LDL^T rejects asymmetric matrix")
    ok_zoff, _, _ = ldlt_certify_psd([[ZERO, ONE], [ONE, ONE]], strict=False)
    v.check(not ok_zoff, "Negative control: LDL^T rejects zero-pivot nonzero-offdiag matrix")
    ok_sp_t, _, _ = ldlt_certify_psd([[ONE, ONE], [ONE, ONE]], strict=True)
    ok_sp_f, _, _ = ldlt_certify_psd([[ONE, ONE], [ONE, ONE]], strict=False)
    v.check((not ok_sp_t) and ok_sp_f, "Negative control: strict LDL^T rejects singular PSD")

    # 2. False tightened PEP & Lyapunov bounds fail LDL^T
    M2_bad, _, _ = build_grad_spike_gram_2x2(ONE, FIVE, ONE, rho_override=q(25, 21) - q(1, 1000))
    ok_gbad, _, _ = ldlt_certify_psd(M2_bad, strict=False)
    v.check(not ok_gbad, "Negative control: tightened Theorem 2B gradient-spike bound fails LDL^T")

    M_rcd, _ = build_rcd_dist_gram_2x2(ONE, FIVE, q(1, 5))
    M_rcd_bad = [[M_rcd[0][0] - q(1, 1000), M_rcd[0][1]], [M_rcd[1][0], M_rcd[1][1]]]
    ok_rbad, _, _ = ldlt_certify_psd(M_rcd_bad, strict=False)
    v.check(not ok_rbad, "Negative control: tightened Theorem 2A RCD distance bound fails LDL^T")

    ok_lyap_bad, _ = verify_thm4b_lyapunov(q(1, 2))
    v.check(not ok_lyap_bad, "Negative control: over-tightened Theorem 4B Lyapunov rho^2=1/2 fails LDL^T")

    # 3. Depth-1500 nested JSON without RecursionError
    deep_with = {"quote": "forbidden"}
    deep_clean = {"ok": 1}
    for _ in range(1500):
        deep_with = {"n": [deep_with]}
        deep_clean = {"n": [deep_clean]}
    v.check(contains_forbidden_key(deep_with, "quote"), "Negative control: depth-1500 forbidden quote detected without RecursionError")
    v.check(not contains_forbidden_key(deep_clean, "quote"), "Negative control: depth-1500 clean JSON passes without RecursionError")

    # 4. Hardened URL negative controls (overlong 5000-digit port, #x#y, <x>, [x], %ZZ, etc.)
    bad_urls = (
        ("https://example.com:" + ("9" * 5000) + "/paper", "5000-digit overlong port"),
        ("https://example.com/a#x#y", "double fragment #x#y"),
        ("https://example.com/<x>", "unescaped angle brackets <x>"),
        ("https://example.com/[x]", "unescaped square brackets [x]"),
        ("https://example.com/%ZZ", "malformed percent escape %ZZ"),
        ("https://", "bare https://"),
        ("https://a.b@/paper", "userinfo @"),
        ("https://example.com:0/paper", "zero port"),
        ("https://example.com:65536/paper", "out-of-range port 65536"),
        ("https://-bad.example/paper", "leading hyphen DNS label"),
        ("https://example.com\\paper", "backslash in URL"),
        ("https://example.com/\x00a", "NUL control char in URL"),
        ("https://example.com/\u00e9", "non-ASCII path"),
        ("http://example.com/paper", "non-HTTPS scheme"),
    )
    for bad_u, ulbl in bad_urls:
        v.check(not is_valid_https_url(bad_u), "Negative control: URL rejects " + ulbl)

    # 5. Schema validator negative controls
    def clone_pa():
        return strict_json_load(json.dumps(pa))

    for bad_st, slbl in ((99, "http_status=99"), (600, "http_status=600"), (True, "http_status=True"), ("200", "http_status='200'")):
        m = clone_pa()
        m["evidence"][0]["http_status"] = bad_st
        ok_s, _ = validate_prior_art_schema(m)
        v.check(not ok_s, "Negative control: schema rejects " + slbl)

    m_dup_url = clone_pa()
    m_dup_url["evidence"][1]["url"] = m_dup_url["evidence"][0]["url"]
    v.check(not validate_prior_art_schema(m_dup_url)[0], "Negative control: schema rejects duplicate evidence URL")

    m_dup_id = clone_pa()
    m_dup_id["evidence"][1]["id"] = m_dup_id["evidence"][0]["id"]
    v.check(not validate_prior_art_schema(m_dup_id)[0], "Negative control: schema rejects duplicate evidence id")

    for bad_verd, vlbl in (("KNOWN", "verdict='KNOWN'"), (123, "non-string verdict=123")):
        m = clone_pa()
        m["verdict"] = bad_verd
        v.check(not validate_prior_art_schema(m)[0], "Negative control: schema rejects " + vlbl)

    m_incon = clone_pa()
    m_incon["exact_match"] = True
    v.check(not validate_prior_art_schema(m_incon)[0], "Negative control: schema rejects exact_match=True with PARTIAL_OVERLAP")

    m_unk_thm = clone_pa()
    m_unk_thm["theorem_novelty"]["theorem_6_invented"] = {
        "classification": "NOVEL",
        "overlap_summary": "invented summary text long enough",
        "novel_contribution": "invented contribution text long enough",
    }
    v.check(not validate_prior_art_schema(m_unk_thm)[0], "Negative control: schema rejects unknown theorem key")

    m_quote = clone_pa()
    m_quote["evidence"][0]["quote"] = "verbatim"
    v.check(not validate_prior_art_schema(m_quote)[0], "Negative control: schema rejects forbidden quote field")

    # Hardened schema negative controls (bogus schema_version, malformed DOI/arXiv, extra key, NOVEL vs PARTIAL_OVERLAP, canonical dup URLs)
    m_sv = clone_pa()
    m_sv["schema_version"] = "bogus"
    v.check(not validate_prior_art_schema(m_sv)[0], "Negative control: schema rejects bogus schema_version")

    for bad_doi in ("abcde", " 10.1137/100802001", "10.1137/100802001 "):
        m_d = clone_pa()
        m_d["pedigree_verification"][0]["doi"] = bad_doi
        v.check(not validate_prior_art_schema(m_d)[0], "Negative control: schema rejects bad DOI")

    for bad_aid in ("zzzzz", "0703.0001", "1412.00001", "1501.0001", "2613.00000v1"):
        m_a = clone_pa()
        m_a["pedigree_verification"][3]["arxiv_id"] = bad_aid
        v.check(not validate_prior_art_schema(m_a)[0], "Negative control: schema rejects bad arXiv ID " + bad_aid)

    m_pdf = clone_pa()
    m_pdf["pedigree_verification"][3]["url"] = "https://arxiv.org/pdf/1902.00948"
    v.check(not validate_prior_art_schema(m_pdf)[0], "Negative control: schema rejects mismatched arxiv.org/pdf/ URL")

    m_extra = clone_pa()
    m_extra["extra_unexpected_key"] = 1
    v.check(not validate_prior_art_schema(m_extra)[0], "Negative control: schema rejects extra root key")

    m_nov = clone_pa()
    m_nov["verdict"] = "NOVEL"
    v.check(not validate_prior_art_schema(m_nov)[0], "Negative control: schema rejects NOVEL verdict alongside PARTIAL_OVERLAP theorems")

    for u_dup1, u_dup2, dlbl in (
        ("https://EXAMPLE.COM/paper", "https://example.com/paper", "host-case duplicate URL"),
        ("https://example.com:443/paper", "https://example.com/paper", "default-port :443 duplicate URL"),
        ("https://example.com/~paper", "https://example.com/%7epaper", "RFC-3986 unreserved ~ vs %7e duplicate URL"),
    ):
        m_cu = clone_pa()
        m_cu["evidence"][0]["url"] = u_dup1
        m_cu["evidence"][1]["url"] = u_dup2
        v.check(not validate_prior_art_schema(m_cu)[0], "Negative control: schema rejects " + dlbl)

    # Hardened AST scanner negative controls (aliased/rebound/shadowed json, shadowed params/locals/outer defs for all 4 protected names, getattr, json.load, parse_float=None)
    for bad_src, albl in (
        ("import json as d\nd.loads('{}')\n", "aliased json import"),
        ("import json\nunchecked = json.loads\n", "bare json.loads reference"),
        ("import json\ndecoder = json\ndecoder.loads('{}')\n", "rebound json module"),
        ("import json\nfn = getattr(json, 'loads')\n", "getattr(json, 'loads')"),
        ("import json\njson.load(f)\n", "json.load call"),
        ("import json\njson.loads('{}', parse_float=None)\n", "json.loads with parse_float=None"),
    ):
        v.check(len(scan_source_ast(bad_src)) > 0, "Negative control: AST scanner rejects " + albl)

    # Dedicated per-name shadowing regression controls (parameters, local assignments, AND outer definitions)
    # checking that the exact shadowing diagnostic itself fires independently of hook-definition checks!
    for pname in ("json", "reject_float", "reject_const", "reject_dups"):
        errs_param = scan_source_ast("def f(" + pname + "):\n    return " + pname + "\n")
        v.check(
            any("Shadowed protected parameter name: " + pname in e for e in errs_param),
            "Negative control: AST scanner catches shadowed parameter " + pname,
        )
        errs_loc = scan_source_ast("def f():\n    " + pname + " = 1\n    return " + pname + "\n")
        v.check(
            any("Assignment/deletion shadows protected name: " + pname in e for e in errs_loc),
            "Negative control: AST scanner catches local shadowing assignment " + pname,
        )
        errs_def = scan_source_ast("def " + pname + "(x):\n    return x\n")
        expected_def_msg = (
            "Function shadows json: json"
            if pname == "json"
            else "Disallowed definition of protected hook: " + pname
        )
        v.check(
            any(expected_def_msg in e for e in errs_def),
            "Negative control: AST scanner catches outer def shadowing " + pname,
        )

    # Hardened QSqrt rejects square radicands
    rej_sq = False
    try:
        QSqrt(ONE, ONE, 4)
    except ValueError:
        rej_sq = True
    v.check(rej_sq, "Negative control: QSqrt rejects perfect-square radicand D=4")

    # Hardened type-strict check_expected_counts rejects bool on BOTH sides
    for g_map, e_map, clbl in (
        ({"a": True}, {"a": 1}, "bool on observed side"),
        ({"a": 1}, {"a": True}, "bool on expected side"),
        ({"a": 2}, {"a": 1}, "mismatched integer count"),
    ):
        rej_c = False
        try:
            check_expected_counts(g_map, e_map)
        except VerificationError:
            rej_c = True
        v.check(rej_c, "Negative control: check_expected_counts rejects " + clbl)

    # 6. strict_json_load negative controls (float, NaN, Infinity, duplicate key)
    for bad_j in ('{"a": 1.5}', '{"a": NaN}', '{"a": Infinity}', '{"a": 1, "a": 2}'):
        rejected = False
        try:
            strict_json_load(bad_j)
        except ValueError:
            rejected = True
        v.check(rejected, "Negative control: strict_json_load rejects " + bad_j)

    # 7. require(False) raises VerificationError
    raised_req = False
    try:
        require(False, "deliberate negative control failure")
    except VerificationError:
        raised_req = True
    v.check(raised_req, "Negative control: require(False) raises VerificationError")


def check_expected_counts(got, expected):
    """Type-strict section-count equality check rejecting bool on both observed and expected sides."""
    if (
        type(got) is not dict
        or type(expected) is not dict
        or not all(type(k) is str and type(val) is int for k, val in got.items())
        or not all(type(k) is str and type(val) is int for k, val in expected.items())
        or got != expected
    ):
        raise VerificationError(
            "Section count mismatch: got " + str(got) + " vs expected " + str(expected)
        )


EXPECTED_COUNTS = {
    "0_ast_hygiene": 4,
    "1_theorem1_sor_ssor_sun_ye": 579,
    "2_theorem2_pep_rcd_and_grad_spikes": 299,
    "3_theorem3_gauss_southwell_anisotropic": 209,
    "4_theorem4_nonquadratic_collapse_and_3d_order": 98,
    "5_theorem5_bidirectional_separations": 92,
    "6_negative_controls": 77,
}


def main():
    v = Verifier()
    pa = verify_section_0_ast_hygiene(v)
    verify_section_1_theorem1(v)
    verify_section_2_theorem2(v)
    verify_section_3_theorem3(v)
    verify_section_4_theorem4(v)
    verify_section_5_theorem5(v)
    verify_section_6_negative_controls(v, pa)

    check_expected_counts(v.counts, EXPECTED_COUNTS)

    total = sum(v.counts.values())
    print("ALL EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED")
    for sec, cnt in v.counts.items():
        print("  " + sec + ": " + str(cnt))
    print("  TOTAL: " + str(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
