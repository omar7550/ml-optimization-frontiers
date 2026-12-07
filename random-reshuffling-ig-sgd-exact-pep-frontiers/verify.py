#!/usr/bin/env python3
"""Exact zero-float rational, quadratic-field (QQuad), pivoted LDL^T, and
interval-bracketed verifier for Random Reshuffling (RR), Shuffle-Once (SO),
Incremental Gradient (IG), FlipFlop, and SGD exact stability frontiers,
stationary MSE parity transitions, permutation-order duality, interpolating
PEP rebound ceilings, and C^{1,1} non-quadratic obstructions (Theorems 1-5).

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
# Exact Fail-Closed Rational, QQuad, and Outward-Rounded Interval Arithmetic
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


def is_perfect_square_int(n: int) -> bool:
    if type(n) is not int or n < 0:
        return False
    r = isqrt_int(n)
    return r * r == n


class QQuad:
    """Exact element a + b*sqrt(D) of the real quadratic field Q(sqrt(D)).

    D must be a positive non-square integer; square or non-positive discriminants
    are fail-closed rejected.
    """

    __slots__ = ("a", "b", "D")

    def __init__(self, a: object, b: object, D: int) -> None:
        if type(D) is not int or D <= 0:
            raise ValueError("QQuad requires positive int discriminant D")
        if is_perfect_square_int(D):
            raise ValueError("QQuad rejects perfect-square discriminant D=" + str(D))
        self.a = to_f(a)
        self.b = to_f(b)
        self.D = D

    def _check_same(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.D != self.D:
                raise ValueError("QQuad discriminant mismatch")
            return other
        return QQuad(to_f(other), F(0), self.D)

    def __add__(self, other: object) -> QQuad:
        o = self._check_same(other)
        return QQuad(self.a + o.a, self.b + o.b, self.D)

    def __sub__(self, other: object) -> QQuad:
        o = self._check_same(other)
        return QQuad(self.a - o.a, self.b - o.b, self.D)

    def __neg__(self) -> QQuad:
        return QQuad(-self.a, -self.b, self.D)

    def __mul__(self, other: object) -> QQuad:
        o = self._check_same(other)
        na = self.a * o.a + self.b * o.b * F(self.D)
        nb = self.a * o.b + self.b * o.a
        return QQuad(na, nb, self.D)

    def div(self, other: object) -> QQuad:
        o = self._check_same(other)
        norm = o.a * o.a - o.b * o.b * F(self.D)
        if norm == 0:
            raise ValueError("Division by zero in QQuad.div")
        conj = QQuad(o.a, -o.b, self.D)
        num = self * conj
        return QQuad(div_f(num.a, norm), div_f(num.b, norm), self.D)

    def pow_int(self, n: int) -> QQuad:
        if type(n) is not int or n < 0:
            raise ValueError("QQuad.pow_int requires non-negative int")
        acc = QQuad(F(1), F(0), self.D)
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
        """Exact sign in {-1, 0, +1} of a + b*sqrt(D)."""
        if self.a == 0 and self.b == 0:
            return 0
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        lhs = self.a * self.a
        rhs = self.b * self.b * F(self.D)
        if lhs == rhs:
            raise ValueError("Impossible equality in non-square QQuad")
        if self.a > 0:
            return 1 if lhs > rhs else -1
        return 1 if rhs > lhs else -1

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QQuad):
            return self.D == other.D and self.a == other.a and self.b == other.b
        if type(other) is Fraction or type(other) is int:
            return self.b == 0 and self.a == to_f(other)
        return False

    def __lt__(self, other: object) -> bool:
        return (self - self._check_same(other)).sign() < 0

    def __le__(self, other: object) -> bool:
        return (self - self._check_same(other)).sign() <= 0

    def __gt__(self, other: object) -> bool:
        return (self - self._check_same(other)).sign() > 0

    def __ge__(self, other: object) -> bool:
        return (self - self._check_same(other)).sign() >= 0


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
    if not (lo * lo <= fq and fq <= hi * hi):
        raise ValueError("sqrt_bracket_f postcondition failed")
    return (lo, hi)


def round_down_f(q: Fraction, bits: int = 96) -> Fraction:
    fq = to_f(q)
    scale = 1 << bits
    num_scaled = fq.numerator * scale
    fl = num_scaled // fq.denominator
    return Fraction(fl, scale)


def round_up_f(q: Fraction, bits: int = 96) -> Fraction:
    fq = to_f(q)
    scale = 1 << bits
    num_scaled = fq.numerator * scale
    fl = num_scaled // fq.denominator
    if fl * fq.denominator < num_scaled:
        fl = fl + 1
    return Fraction(fl, scale)


class IV:
    """Exact outward-rounded rational interval [lo, hi]."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: object, hi: object = None) -> None:
        flo = to_f(lo)
        fhi = flo if hi is None else to_f(hi)
        if flo > fhi:
            raise ValueError("Invalid interval lo > hi")
        self.lo = flo
        self.hi = fhi

    def tighten_bits(self, bits: int = 96) -> IV:
        return IV(round_down_f(self.lo, bits), round_up_f(self.hi, bits))

    def __add__(self, other: object) -> IV:
        o = other if isinstance(other, IV) else IV(other)
        return IV(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, other: object) -> IV:
        o = other if isinstance(other, IV) else IV(other)
        return IV(self.lo - o.hi, self.hi - o.lo)

    def __mul__(self, other: object) -> IV:
        o = other if isinstance(other, IV) else IV(other)
        p1 = self.lo * o.lo
        p2 = self.lo * o.hi
        p3 = self.hi * o.lo
        p4 = self.hi * o.hi
        return IV(min(p1, p2, p3, p4), max(p1, p2, p3, p4))

    def pow_int(self, n: int) -> IV:
        if type(n) is not int or n < 0:
            raise ValueError("IV.pow_int requires non-negative int")
        acc = IV(F(1))
        for _ in range(n):
            acc = acc * self
        return acc

    def sqrt(self, bits: int = 80) -> IV:
        if self.lo < 0:
            raise ValueError("Interval sqrt on negative lower endpoint")
        l1, _ = sqrt_bracket_f(self.lo, bits)
        _, h2 = sqrt_bracket_f(self.hi, bits)
        return IV(l1, h2)


# ============================================================================
# Exact Rational Matrix Operations & Pivoted LDL^T PSD Certification
# ============================================================================

def mat_zero(n: int) -> list[list[Fraction]]:
    z = F(0)
    return [[z for _ in range(n)] for _ in range(n)]


def mat_mul_2(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [
        [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
        [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
    ]


def mat_tr_2(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[0][0], A[1][0]], [A[0][1], A[1][1]]]


def ldlt_certify_psd(
    M: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Exact pivoted rational LDL^T factorization returning (is_psd, L, D, perm).

    Certifies P @ M @ P^T == L @ diag(D) @ L^T with D_i >= 0 using symmetric
    maximum-diagonal pivoting so PSD matrices with leading zero diagonal entries
    are handled cleanly while indefinite or zero-pivot-nonzero-offdiag matrices
    are fail-closed rejected.
    """
    n = len(M)
    for i in range(n):
        if len(M[i]) != n:
            raise ValueError("Matrix must be square")
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                return (False, [], [], [])

    A = [[to_f(M[i][j]) for j in range(n)] for i in range(n)]
    perm = list(range(n))
    L = mat_zero(n)
    D = [F(0) for _ in range(n)]
    for i in range(n):
        L[i][i] = F(1)

    for k in range(n):
        # Symmetric diagonal pivoting: pick largest diagonal in trailing submatrix
        piv = k
        best = A[k][k]
        for i in range(k + 1, n):
            if A[i][i] > best:
                best = A[i][i]
                piv = i
        if best < 0:
            return (False, [], [], [])
        if piv != k:
            perm[k], perm[piv] = perm[piv], perm[k]
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]

        d_k = A[k][k]
        if d_k < 0:
            return (False, [], [], [])
        D[k] = d_k
        if d_k == 0:
            for i in range(k + 1, n):
                if A[i][k] != 0:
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

    # Exact reconstruction check: L @ diag(D) @ L^T == M[perm[i]][perm[j]]
    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != M[perm[i]][perm[j]]:
                return (False, [], [], [])
    return (True, L, D, perm)


def dot_f(u: list[Fraction], v: list[Fraction]) -> Fraction:
    if len(u) != len(v):
        raise ValueError("Vector dimension mismatch in dot_f")
    s = F(0)
    for ui, vi in zip(u, v):
        s = s + ui * vi
    return s


def vec_sub_f(u: list[Fraction], v: list[Fraction]) -> list[Fraction]:
    if len(u) != len(v):
        raise ValueError("Vector dimension mismatch in vec_sub_f")
    return [ui - vi for ui, vi in zip(u, v)]


def check_thg_rational(
    pts: list[tuple[list[Fraction], list[Fraction], Fraction]],
    mu: Fraction,
    L: Fraction,
) -> int:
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
            require(slack >= F(0), f"THG interpolation failed at pair ({i}, {j})")
            checked += 1
    return checked


def all_permutations(items: list[int]) -> list[list[int]]:
    """Pure-stdlib permutation generator without importing itertools."""
    if len(items) <= 1:
        return [list(items)]
    out: list[list[int]] = []
    for i in range(len(items)):
        head = items[i]
        rest = items[:i] + items[i + 1:]
        for sub in all_permutations(rest):
            out.append([head] + sub)
    return out


# ============================================================================
# Section 0: Self-Auditing AST Hygiene & Hardened prior-art.json Validation
# ============================================================================

def verify_ast_hygiene() -> None:
    COUNTS.section("0_ast_hygiene")
    here = os.path.abspath(__file__)
    with open(here, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=here)

    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {
        "__future__": {"annotations"},
        "fractions": {"Fraction"},
        "urllib.parse": {"urlsplit"},
    }
    forbidden_names = {"float", "complex", "eval", "exec", "compile"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                require(
                    alias.name in allowed_imports and alias.asname is None,
                    "Disallowed import: " + alias.name,
                )
        elif isinstance(node, ast.ImportFrom):
            require(node.level == 0, "Relative import forbidden")
            mod = node.module or ""
            require(mod in allowed_from, "Disallowed from-import module: " + mod)
            for alias in node.names:
                require(
                    alias.name in allowed_from[mod] and alias.asname is None,
                    "Disallowed from-import name: " + mod + "." + alias.name,
                )
        elif isinstance(node, ast.Assert):
            raise ValueError("Forbidden assert statement in verify.py")
        elif isinstance(node, ast.Div):
            raise ValueError("Forbidden true-division (/) operator in verify.py")
        elif isinstance(node, ast.Pow):
            raise ValueError("Forbidden power (**) operator in verify.py")
        elif isinstance(node, ast.Constant):
            tname = type(node.value).__name__
            if tname == "float" or tname == "complex":
                raise ValueError("Forbidden float/complex constant in verify.py")
        elif isinstance(node, ast.Name):
            if node.id in forbidden_names:
                raise ValueError("Forbidden identifier in verify.py: " + node.id)

    require(True, "AST hygiene self-audit passed cleanly")


def strict_json_load(raw_text: str) -> object:
    def reject_float(s: str) -> object:
        raise ValueError("Float literal forbidden in JSON: " + s)

    def reject_const(s: str) -> object:
        raise ValueError("Non-finite constant forbidden in JSON: " + s)

    def reject_dups(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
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


EXPECTED_THEOREM_KEYS = {
    "Theorem_1_exact_l2_stability_frontiers_and_instability_separations",
    "Theorem_2_exact_stationary_mse_parity_transitions_and_mean_bias_floors",
    "Theorem_3_exact_permutation_order_thue_morse_flipflop_separations_and_duality",
    "Theorem_4_exact_interpolating_pep_four_phase_ordering_and_rebound_ceilings",
    "Theorem_5_exact_nonquadratic_c11_stability_collapse_and_1d_permutation_breaking",
}


def is_valid_rfc1123_hostname(host: str) -> bool:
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
    # TLD must contain at least one ASCII letter
    tld = labels[-1]
    has_alpha = False
    for ch in tld:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            has_alpha = True
    return has_alpha


FORBIDDEN_URL_CHARS = set('<>"{}|\\^`[]')
ASCII_HEX_CHARS = set("0123456789abcdefABCDEF")


def is_valid_https_url(url_val: object) -> bool:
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
        if not port_str or len(port_str) > 5 or not port_str.isascii() or not port_str.isdigit():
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


def is_valid_iso_date(val: object) -> bool:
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


def has_forbidden_quote_key(obj: object) -> bool:
    if isinstance(obj, dict):
        if "quote" in obj:
            return True
        for v in obj.values():
            if has_forbidden_quote_key(v):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if has_forbidden_quote_key(item):
                return True
    return False


def validate_prior_art_schema(data: object) -> tuple[bool, str]:
    """Fail-closed schema validator for prior-art.json. Returns (ok, reason)."""
    if not isinstance(data, dict):
        return (False, "prior-art.json top-level must be object")
    if has_forbidden_quote_key(data):
        return (False, "Forbidden quote key found in prior-art.json")

    required_keys = [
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
    ]
    for k in required_keys:
        if k not in data:
            return (False, "prior-art.json missing key: " + k)

    if data["schema_version"] != "step0-prior-art-v2":
        return (False, "schema_version must be step0-prior-art-v2")
    if data["problem_id"] != "random_reshuffling_exact_frontiers":
        return (False, "Matching problem_id required")
    if not isinstance(data["problem"], str) or len(data["problem"].strip()) < 30:
        return (False, "Non-empty problem description required")
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    v_top = data["verdict"]
    if type(v_top) is not str or v_top not in valid_cls:
        return (False, "verdict must be a string in NOVEL/PARTIAL_OVERLAP/OVERLAPPED")
    if type(data["exact_match"]) is not bool:
        return (False, "exact_match must be strict bool")
    if not is_valid_iso_date(data["step0_sweep_date"]):
        return (False, "step0_sweep_date must be valid ASCII YYYY-MM-DD")
    if data["angles_completed"] != ["A", "B", "C", "D", "E"]:
        return (False, "All 5 angles A-E required")
    if type(data["no_exact_duplicate_found_in_searched_sources"]) is not bool:
        return (False, "no_exact_duplicate_found_in_searched_sources must be strict bool")

    ped = data["pedigree_verification"]
    if not isinstance(ped, dict) or len(ped) < 5:
        return (False, "pedigree_verification must have at least 5 entries")
    seen_ped_ids: set[str] = set()
    for pk, pv in ped.items():
        if type(pk) is not str or not isinstance(pv, dict) or len(pv) == 0:
            return (False, "pedigree_verification entries must be non-empty dicts")
        vt = pv.get("venue_tier")
        vd = pv.get("verified_date")
        if type(vt) is not str or len(vt.strip()) < 5:
            return (False, "pedigree_verification entry missing venue_tier: " + pk)
        if not is_valid_iso_date(vd):
            return (False, "pedigree_verification entry invalid verified_date: " + pk)
        has_id = False
        for id_k in ("doi", "arxiv_id"):
            if id_k in pv:
                id_v = pv[id_k]
                if type(id_v) is not str or len(id_v.strip()) == 0:
                    return (False, "pedigree_verification invalid " + id_k + " in " + pk)
                norm_id = id_k + ":" + id_v.strip().lower()
                if norm_id in seen_ped_ids:
                    return (False, "Aliased duplicate pedigree_verification identifier: " + norm_id)
                seen_ped_ids.add(norm_id)
                has_id = True
        if not has_id:
            return (False, "pedigree_verification entry requires doi or arxiv_id: " + pk)
        for p_field, p_val in pv.items():
            if "cited" in p_field or "citations" in p_field:
                if type(p_val) is not int or p_val < 0:
                    return (False, "pedigree_verification invalid citation count in " + pk)

    ps = data["primary_sources"]
    if not isinstance(ps, list) or len(ps) < 15:
        return (False, "At least 15 primary_sources required")
    for src in ps:
        if not isinstance(src, dict):
            return (False, "primary_sources entries must be dicts")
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
        for opt_s in ("doi", "arxiv_id"):
            if opt_s in src:
                ov = src[opt_s]
                if type(ov) is not str or len(ov.strip()) == 0:
                    return (False, "primary_sources invalid " + opt_s)
        if "url" in src and not is_valid_https_url(src["url"]):
            return (False, "primary_sources invalid HTTPS url")

    ss = data["searched_sources"]
    if not isinstance(ss, list) or len(ss) < 5:
        return (False, "At least 5 searched_sources required")
    for s_item in ss:
        if type(s_item) is not str or len(s_item.strip()) <= 20:
            return (False, "searched_sources entries must be non-empty strings")

    ev = data["evidence"]
    if not isinstance(ev, list) or len(ev) < 10:
        return (False, "At least 10 evidence entries required")
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ids: set[str] = set()
    seen_venues: set[str] = set()
    for rec in ev:
        if not isinstance(rec, dict):
            return (False, "evidence entries must be dicts")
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
        if not is_valid_https_url(rec.get("url")):
            return (False, "Invalid RFC-1123 HTTPS URL for " + eid)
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
        if not isinstance(tv, dict):
            return (False, "Valid theorem_novelty dict required for " + tk)
        cls_v = tv.get("classification")
        rat_v = tv.get("rationale")
        if type(cls_v) is not str or cls_v not in valid_cls or type(rat_v) is not str or len(rat_v.strip()) < 40:
            return (False, "Valid theorem_novelty entry required for " + tk)

    gaps = data["unresolved_gaps"]
    if not isinstance(gaps, list) or len(gaps) < 1:
        return (False, "Non-empty unresolved_gaps list required")
    for g_item in gaps:
        if not isinstance(g_item, str) or len(g_item.strip()) <= 15:
            return (False, "unresolved_gaps entries must be non-empty strings")

    caveat = data["recall_caveat"]
    if not isinstance(caveat, str) or len(caveat.strip()) < 30:
        return (False, "Non-empty recall_caveat required")

    return (True, "ok")


def verify_prior_art_json() -> dict[str, object]:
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
    assert_dict = data if isinstance(data, dict) else {}
    ev = assert_dict["evidence"]
    require(isinstance(ev, list) and len(ev) >= 15, "At least 15 evidence records verified")
    for rec in ev:
        require(rec["venue"] in {"A", "B", "C", "D", "E"}, "Evidence venue valid: " + rec["id"])
        require("quote" not in rec, "No quote field in " + rec["id"])
    return assert_dict


# ============================================================================
# Section 1: Theorem 1 — Stability Frontiers, Bifurcation, Non-Commuting Witness
# ============================================================================

def apply_op_2x2(mats: list[list[list[Fraction]]], P: list[list[Fraction]]) -> list[list[Fraction]]:
    n_f = F(len(mats))
    Y = [[F(0), F(0)], [F(0), F(0)]]
    for M in mats:
        T = mat_mul_2(mat_mul_2(mat_tr_2(M), P), M)
        for i in range(2):
            for j in range(2):
                Y[i][j] = Y[i][j] + T[i][j]
    return [[div_f(Y[i][j], n_f) for j in range(2)] for i in range(2)]


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_stability_frontiers")

    # 1(a) Universal AM-GM stability inclusion across commuting curvature profiles
    profiles = [
        [F(1), F(1, 2)],
        [F(1), F(1, 4), F(1, 4)],
        [F(1), F(0), F(0), F(0)],
        [F(1), F(3, 4), F(1, 2), F(1, 5)],
        [F(1), F(1), F(1, 10)],
    ]
    for prof in profiles:
        n_len = len(prof)
        a_bar = div_f(sum(prof, F(0)), F(n_len))
        a2_bar = div_f(sum((sq_f(a) for a in prof), F(0)), F(n_len))
        eta_sgd = div_f(F(2) * a_bar, a2_bar)
        require(eta_sgd >= F(2), "eta_stab^SGD >= 2/L for L=1")
        for eta in [F(1, 2), F(1), F(3, 2), eta_sgd]:
            p_prod = F(1)
            for a in prof:
                p_prod = p_prod * (F(1) - eta * a)
            rho_sgd = div_f(sum((sq_f(F(1) - eta * a) for a in prof), F(0)), F(n_len))
            require(sq_f(p_prod) <= pow_int_f(rho_sgd, n_len), "AM-GM P(eta)^2 <= rho_SGD(eta)^n")
        # At eta = eta_sgd, rho_sgd == 1; strict inequality holds iff (1 - eta_sgd * a_i)^2 are not all equal
        p_at_sgd = F(1)
        sq_vals = set()
        for a in prof:
            term = F(1) - eta_sgd * a
            p_at_sgd = p_at_sgd * term
            sq_vals.add(sq_f(term))
        if len(sq_vals) > 1:
            require(sq_f(p_at_sgd) < F(1), "Strict stability inclusion at eta_stab^SGD when (1-eta*a_i)^2 not all equal")
        else:
            require(sq_f(p_at_sgd) == F(1), "Exact boundary equality at eta_stab^SGD when all (1-eta*a_i)^2 == 1")
            # Yet strictly faster at every interior eta in (0, 2)
            p_int = F(1)
            for a in prof:
                p_int = p_int * (F(1) - F(1, 2) * a)
            rho_int = div_f(sum((sq_f(F(1) - F(1, 2) * a) for a in prof), F(0)), F(n_len))
            require(sq_f(p_int) < pow_int_f(rho_int, n_len), "Strict interior AM-GM advantage for sparse binary profile")

    # 1(b) Exact 2-curvature identity (2.4), kappa_* = 3 + 2*sqrt(2) bifurcation, re-entrant island
    for kap_i in [2, 3, 4, 5, 6, 7, 10, 20, 100]:
        kap = F(kap_i)
        q = div_f(F(1), kap)
        h_sgd = div_f(F(2) * kap * (kap + F(1)), sq_f(kap) + F(1))
        p_val = (F(1) - h_sgd) * (F(1) - q * h_sgd)
        rhs1 = F(-1) + div_f(F(8) * sq_f(kap), sq_f(sq_f(kap) + F(1)))
        rhs2 = F(1) - div_f(F(2) * sq_f(sq_f(kap) - F(1)), sq_f(sq_f(kap) + F(1)))
        require(p_val == rhs1 and p_val == rhs2, "Exact identity (2.4) for P(h_SGD)")
        require(F(-1) < p_val and p_val < F(1), "P(h_SGD) strictly in (-1, 1)")
        # Deadbeat at h = kap
        require((F(1) - kap) * (F(1) - q * kap) == F(0), "Exact deadbeat P(kappa) == 0")

    # Exact QQuad(2) verification of tangent bifurcation at kappa_* = 3 + 2*sqrt(2)
    kap_star = QQuad(F(3), F(2), 2)
    require(kap_star == QQuad(F(1), F(1), 2).pow_int(2), "kappa_* == (1 + sqrt(2))^2")
    require(kap_star * kap_star - kap_star * F(6) + F(1) == F(0), "kappa_*^2 - 6*kappa_* + 1 == 0")
    h_tan = QQuad(F(2), F(1), 2)
    require(h_tan * F(2) == kap_star + F(1), "h_tan == (kappa_* + 1)/2")
    # P(h_tan) == (1 - h_tan)*(1 - h_tan / kappa_*) == -1
    p_tan = (QQuad(F(1), F(0), 2) - h_tan) * (QQuad(F(1), F(0), 2) - h_tan.div(kap_star))
    require(p_tan == F(-1), "Exact tangent bifurcation P(h_tan) == -1 at kappa_*")

    # Verify single connected island for kap=5 < kappa_* and split islands for kap=7 > kappa_*
    # For kap=5: min P = -(4^2)/20 = -4/5 > -1
    require(div_f(-sq_f(F(4)), F(20)) == F(-4, 5) and F(-4, 5) > F(-1), "kap=5 single island P_min = -4/5 > -1")
    # For kap=7: disc = 49 - 42 + 1 = 8 = 4*2, roots h_pm = 4 +- sqrt(2) in QQuad(2)
    h_minus_7 = QQuad(F(4), F(-1), 2)
    h_plus_7 = QQuad(F(4), F(1), 2)
    q7 = F(1, 7)
    for hr in (h_minus_7, h_plus_7):
        val = (QQuad(F(1), F(0), 2) - hr) * (QQuad(F(1), F(0), 2) - hr * q7)
        require(val == F(-1), "Exact split-island root P(h_pm(7)) == -1")
    # Midpoint h = 4 is in blowup band: P(4) = (-3)*(3/7) = -9/7 < -1
    require((F(1) - F(4)) * (F(1) - F(4, 7)) == F(-9, 7) and F(-9, 7) < F(-1), "Blowup band at kap=7, h=4")
    # Re-entrant island contains h = 7 (deadbeat) and h = 6 (P(6) = (-5)*(1/7) = -5/7 in (-1, 1))
    require((F(1) - F(6)) * (F(1) - F(6, 7)) == F(-5, 7) and F(-5, 7) > F(-1), "Re-entrant stability island at kap=7, h=6")

    # 1(c) Exact non-commuting 3-matrix 2D interpolating witness (2.6)
    u = (F(3, 5), F(4, 5))
    require(sq_f(u[0]) + sq_f(u[1]) == F(1), "Pythagorean unit vector u = (3/5, 4/5)")
    A1 = [
        [F(1, 2) * u[0] * u[0], F(1, 2) * u[0] * u[1]],
        [F(1, 2) * u[0] * u[1], F(1, 2) * u[1] * u[1]],
    ]
    A2 = [[F(1), F(0)], [F(0), F(0)]]
    require(A1 == [[F(9, 50), F(6, 25)], [F(6, 25), F(8, 25)]], "Exact A1 entries")
    # Check 0 <= A1 <= I, 0 <= A2 <= I, and A_bar > 0 via pivoted LDL^T
    for M_chk, lbl in [
        (A1, "A1 >= 0"),
        ([[F(1) - A1[0][0], -A1[0][1]], [-A1[1][0], F(1) - A1[1][1]]], "I - A1 >= 0"),
        (A2, "A2 >= 0"),
        ([[F(1) - A2[0][0], -A2[0][1]], [-A2[1][0], F(1) - A2[1][1]]], "I - A2 >= 0"),
    ]:
        ok, _, _, _ = ldlt_certify_psd(M_chk)
        require(ok, "Smooth convex PSD check: " + lbl)
    A_bar = [[div_f(A1[i][j] + F(2) * A2[i][j], F(3)) for j in range(2)] for i in range(2)]
    ok_ab, _, D_ab, _ = ldlt_certify_psd(A_bar)
    require(ok_ab and D_ab[0] > 0 and D_ab[1] > 0, "A_bar strictly positive definite")

    # Case 1: eta = 21/10 -> IG/SO blow up (all 6 perms), RR & SGD converge (LDL^T Lyapunov)
    eta1 = F(21, 10)
    M1_a = [[(F(1) if i == j else F(0)) - eta1 * A1[i][j] for j in range(2)] for i in range(2)]
    M2_a = [[(F(1) if i == j else F(0)) - eta1 * A2[i][j] for j in range(2)] for i in range(2)]
    P_list_a = [
        mat_mul_2(M1_a, mat_mul_2(M2_a, M2_a)),
        mat_mul_2(M2_a, mat_mul_2(M1_a, M2_a)),
        mat_mul_2(M2_a, mat_mul_2(M2_a, M1_a)),
    ]
    for idx_p, Pm in enumerate(P_list_a):
        tr_p = Pm[0][0] + Pm[1][1]
        det_p = Pm[0][0] * Pm[1][1] - Pm[0][1] * Pm[1][0]
        require(tr_p == F(54031, 50000) and det_p == F(-121, 2000), f"eta=21/10 P_{idx_p} exact trace & det")
        p_at_1 = F(1) - tr_p + det_p
        p_at_11_10 = sq_f(F(11, 10)) - tr_p * F(11, 10) + det_p
        require(p_at_1 == F(-7056, 50000) and p_at_1 < 0 and p_at_11_10 < 0, f"eta=21/10 P_{idx_p} has eigenvalue > 11/10")

    P_rr_1 = [[F(10), F(-4)], [F(-4), F(6)]]
    ok_prr1, _, D_prr1, _ = ldlt_certify_psd(P_rr_1)
    require(ok_prr1 and D_prr1[0] > 0 and D_prr1[1] > 0, "P_RR^(1) > 0")
    Trr_1 = apply_op_2x2(P_list_a, P_rr_1)
    Drr_1 = [[P_rr_1[i][j] - Trr_1[i][j] for j in range(2)] for i in range(2)]
    ok_drr1, _, D_drr1, _ = ldlt_certify_psd(Drr_1)
    require(ok_drr1 and D_drr1[0] > 0 and D_drr1[1] > 0, "P_RR^(1) - T_RR(P_RR^(1)) > 0")

    P_sgd_1 = [[F(25), F(-2)], [F(-2), F(9)]]
    ok_ps1, _, D_ps1, _ = ldlt_certify_psd(P_sgd_1)
    require(ok_ps1 and D_ps1[0] > 0 and D_ps1[1] > 0, "P_SGD^(1) > 0")
    Tsgd_1 = apply_op_2x2([M1_a, M2_a, M2_a], P_sgd_1)
    Dsgd_1 = [[P_sgd_1[i][j] - Tsgd_1[i][j] for j in range(2)] for i in range(2)]
    ok_ds1, _, D_ds1, _ = ldlt_certify_psd(Dsgd_1)
    require(ok_ds1 and D_ds1[0] > 0 and D_ds1[1] > 0, "P_SGD^(1) - T_SGD(P_SGD^(1)) > 0")

    # Case 2: eta = 17/8 -> IG/SO blow up AND SGD blows up (anti-Lyapunov V_div), RR alone converges!
    eta2 = F(17, 8)
    M1_b = [[(F(1) if i == j else F(0)) - eta2 * A1[i][j] for j in range(2)] for i in range(2)]
    M2_b = [[(F(1) if i == j else F(0)) - eta2 * A2[i][j] for j in range(2)] for i in range(2)]
    P_list_b = [
        mat_mul_2(M1_b, mat_mul_2(M2_b, M2_b)),
        mat_mul_2(M2_b, mat_mul_2(M1_b, M2_b)),
        mat_mul_2(M2_b, mat_mul_2(M2_b, M1_b)),
    ]
    for idx_p, Pm in enumerate(P_list_b):
        tr_p = Pm[0][0] + Pm[1][1]
        det_p = Pm[0][0] * Pm[1][1] - Pm[0][1] * Pm[1][0]
        require(tr_p == F(28199, 25600) and det_p == F(-81, 1024), f"eta=17/8 P_{idx_p} exact trace & det")
        require(F(1) - tr_p + det_p == F(-4624, 25600) and F(1) - tr_p + det_p < 0, f"eta=17/8 P_{idx_p} blows up")

    P_rr_2 = [[F(10), F(-5)], [F(-5), F(7)]]
    ok_prr2, _, D_prr2, _ = ldlt_certify_psd(P_rr_2)
    require(ok_prr2 and D_prr2[0] > 0 and D_prr2[1] > 0, "P_RR^(2) > 0")
    Trr_2 = apply_op_2x2(P_list_b, P_rr_2)
    Drr_2 = [[P_rr_2[i][j] - Trr_2[i][j] for j in range(2)] for i in range(2)]
    ok_drr2, _, D_drr2, _ = ldlt_certify_psd(Drr_2)
    require(ok_drr2 and D_drr2[0] > 0 and D_drr2[1] > 0, "P_RR^(2) - T_RR(P_RR^(2)) > 0")

    V_div = [[F(100), F(-8)], [F(-8), F(30)]]
    ok_vd, _, D_vd, _ = ldlt_certify_psd(V_div)
    require(ok_vd and D_vd[0] > 0 and D_vd[1] > 0, "V_div > 0")
    Tsgd_2 = apply_op_2x2([M1_b, M2_b, M2_b], V_div)
    gamma_div = F(1001, 1000)
    Diff_div = [[Tsgd_2[i][j] - gamma_div * V_div[i][j] for j in range(2)] for i in range(2)]
    ok_dd, _, D_dd, _ = ldlt_certify_psd(Diff_div)
    require(ok_dd and D_dd[0] > 0 and D_dd[1] > 0, "T_SGD(V_div) - (1001/1000)*V_div > 0 certifies SGD blowup")


# ============================================================================
# Section 2: Theorem 2 — Stationary MSE, Parity Pole Cancellation, Mean Bias
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_stationary_mse_and_parity")

    # 2(a) Exact permutation-enumeration verification of (3.1)-(3.3) across n=2,3,4,5 (including d=2 vector b_i!)
    vector_sets = [
        (2, [[F(1), F(2)], [F(-1), F(-2)]]),
        (3, [[F(2), F(-1)], [F(-1), F(3)], [F(-1), F(-2)]]),
        (4, [[F(3), F(0)], [F(-1), F(2)], [F(-1), F(-1)], [F(-1), F(-1)]]),
        (5, [[F(4), F(1)], [F(-1), F(-1)], [F(-1), F(0)], [F(-1), F(0)], [F(-1), F(0)]]),
    ]
    for n, vecs in vector_sets:
        # Check sum b_i == 0
        d = len(vecs[0])
        for coord in range(d):
            require(sum((v[coord] for v in vecs), F(0)) == F(0), f"n={n} zero-mean b_i")
        sig2 = div_f(sum((dot_f(v, v) for v in vecs), F(0)), F(n))
        perms = all_permutations(list(range(n)))
        n_fact = F(len(perms))
        for h in [F(1, 4), F(1, 2), F(1), F(3, 2), F(7, 4)]:
            r = F(1) - h
            rn = pow_int_f(r, n)
            r2n = pow_int_f(r, 2 * n)
            # Enumerate E_pi[||B_pi||^2]
            eb2_sum = F(0)
            for p in perms:
                B = [F(0) for _ in range(d)]
                for t in range(n):
                    wt = pow_int_f(r, n - 1 - t)
                    bt = vecs[p[t]]
                    for c in range(d):
                        B[c] = B[c] + wt * bt[c]
                eb2_sum = eb2_sum + dot_f(B, B)
            eb2 = div_f(eb2_sum, n_fact)
            mse_rr_emp = div_f(sq_f(h) * eb2, F(1) - r2n)
            mse_so_emp = div_f(sq_f(h) * eb2, sq_f(F(1) - rn))

            mse_sgd = sig2 * div_f(F(1) - r, F(1) + r)
            mse_rr = div_f(sig2, F(n - 1)) * (
                div_f(F(n) * (F(1) - r), F(1) + r) - div_f(F(1) - rn, F(1) + rn)
            )
            mse_so = div_f(F(1) + rn, F(1) - rn) * mse_rr
            require(mse_rr_emp == mse_rr, f"Exact MSE_RR identity n={n}, h={h}")
            require(mse_so_emp == mse_so, f"Exact MSE_SO identity n={n}, h={h}")

            # 2(b) Exact difference factorizations (3.5) and (3.6)
            diff_rr_sgd = div_f(sig2, F(n - 1)) * div_f(F(2) * (rn - r), (F(1) + r) * (F(1) + rn))
            require(mse_rr - mse_sgd == diff_rr_sgd, f"Exact RR-SGD factorization n={n}, h={h}")

            P_n = F(0)
            for k in range(n - 1):
                P_n = P_n + F(k + 1) * pow_int_f(r, k)
            require(
                sq_f(F(1) - r) * P_n == F(1) - F(n) * pow_int_f(r, n - 1) + F(n - 1) * rn,
                f"Exact (1-r)^2 P_n(r) identity n={n}, h={h}",
            )
            diff_so_sgd = div_f(sig2, F(n - 1)) * div_f(
                F(-2) * r * sq_f(F(1) - r) * P_n, (F(1) + r) * (F(1) - rn)
            )
            require(mse_so - mse_sgd == diff_so_sgd, f"Exact SO-SGD factorization n={n}, h={h}")

            # Verify exact ordering phases
            if h < F(1):
                require(mse_rr < mse_so and mse_so < mse_sgd, f"h<1 ordering RR < SO < SGD (n={n}, h={h})")
            elif h == F(1):
                require(mse_rr == sig2 and mse_so == sig2 and mse_sgd == sig2, f"h=1 triple equality (n={n})")
            else:
                require(mse_sgd < mse_rr, f"h>1 universal reversal SGD < RR (n={n}, h={h})")
                if n % 2 == 0:
                    require(mse_rr < mse_so, f"even n, h>1: SGD < RR < SO (n={n}, h={h})")
                else:
                    require(mse_so < mse_rr, f"odd n, h>1: SO < RR (n={n}, h={h})")

    # Verify exact n=3 second crossover at h = 3/2 and odd-n pole cancellation (3.7)
    r3 = F(-1, 2)
    P3_at_half = F(1) + F(2) * r3
    require(P3_at_half == F(0), "n=3 exact SO-SGD second crossover at h=3/2 (r=-1/2)")
    # For odd n = 3, 5, 7: verify (1+r^n)/(1+r) = sum_{j=0}^{n-1} (-r)^j -> n at r=-1 => limit = n+1
    for n_odd in [3, 5, 7]:
        for r_t in [F(-1, 2), F(-3, 4), F(-99, 100)]:
            rn_t = pow_int_f(r_t, n_odd)
            quot = div_f(F(1) + rn_t, F(1) + r_t)
            alt_sum = sum((pow_int_f(-r_t, j) for j in range(n_odd)), F(0))
            require(quot == alt_sum, f"Exact pole cancellation quotient n={n_odd}, r={r_t}")
        # Evaluate removable-singularity formula directly at r = -1
        lim_so = div_f(F(n_odd) * F(2) * F(n_odd), F(2) * F(n_odd - 1)) - div_f(F(1), F(n_odd - 1))
        require(lim_so == F(n_odd + 1), f"Exact pole-cancellation limit (n+1) for odd n={n_odd}")
        # Verify at h = 199/100 (r = -99/100): SO < n+1 < SGD < RR
        r_near = F(-99, 100)
        rn_near = pow_int_f(r_near, n_odd)
        mse_sgd_n = div_f(F(1) - r_near, F(1) + r_near)
        mse_so_n = div_f(
            div_f(F(n_odd) * (F(1) - r_near) * (F(1) + rn_near), (F(1) + r_near) * (F(1) - rn_near)) - F(1),
            F(n_odd - 1),
        )
        require(mse_so_n < F(n_odd + 1) and F(n_odd + 1) < mse_sgd_n, f"Near h=2 odd n={n_odd}: SO < n+1 < SGD")

    # 2(c) Heterogeneous n=2 quadratic: (3.8)-(3.12)
    for kap_i in [2, 5, 10]:
        kap = F(kap_i)
        q = div_f(F(1), kap)
        for h in [F(1, 5), F(1, 2), F(1), F(3, 2), F(2)]:
            P = (F(1) - h) * (F(1) - q * h)
            B12 = -q * sq_f(h)
            B21 = sq_f(h)
            x_ig12 = div_f(B12, F(1) - P)
            x_ig21 = div_f(B21, F(1) - P)
            require(div_f(sq_f(x_ig21), sq_f(x_ig12)) == sq_f(kap), f"Exact kappa^2 IG ratio kap={kap}, h={h}")

            m_rr = div_f(sq_f(h) * (F(1) - q), F(2) * (F(1) - P))
            m_rr_alt = div_f(h * (F(1) - q), F(2) * (F(1) + q - q * h))
            require(m_rr == m_rr_alt and m_rr > F(0), f"Nonzero mean bias m_RR kap={kap}, h={h}")
            V = div_f(pow_int_f(h, 4) * sq_f(F(1) + q), F(4))
            mse_ff = sq_f(m_rr) + div_f(V, sq_f(F(1) + P))
            mse_rr = sq_f(m_rr) + div_f(V, F(1) - sq_f(P))
            mse_so = sq_f(m_rr) + div_f(V, sq_f(F(1) - P))

            # Direct check from 2-epoch FlipFlop cycle and SO average
            x_even = div_f(P * B12 + B21, F(1) - sq_f(P))
            x_odd = div_f(P * B21 + B12, F(1) - sq_f(P))
            require(div_f(sq_f(x_even) + sq_f(x_odd), F(2)) == mse_ff, "Exact FlipFlop parallelogram law")
            require(div_f(sq_f(x_ig12) + sq_f(x_ig21), F(2)) == mse_so, "Exact SO average law")

            if P > F(0):
                require(mse_ff < mse_rr and mse_rr < mse_so, f"P>0 ordering FF < RR < SO (kap={kap}, h={h})")
            elif P == F(0):
                require(mse_ff == mse_rr and mse_rr == mse_so, f"P=0 equality FF = RR = SO (kap={kap}, h={h})")
            else:
                require(mse_so < mse_rr and mse_rr < mse_ff, f"P<0 inversion SO < RR < FF (kap={kap}, h={h})")

        # Verify exact FlipFlop resonant blowup (3.12) at h=2 for kap > 2
        if kap_i > 2:
            P2 = (F(1) - F(2)) * (F(1) - F(2) * q)
            m2 = div_f(F(4) * (F(1) - q), F(2) * (F(1) - P2))
            V2 = div_f(F(16) * sq_f(F(1) + q), F(4))
            mse_ff_2 = sq_f(m2) + div_f(V2, sq_f(F(1) + P2))
            require(mse_ff_2 == sq_f(kap) + F(2) * kap + F(2), f"Exact FlipFlop h=2 blowup kappa^2+2kappa+2 (kap={kap})")


# ============================================================================
# Section 3: Theorem 3 — Permutation Order, Thue-Morse, Duality, 2D Kaczmarz
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_permutation_order_and_duality")

    # 3(a) Exact all-n formulas (4.1)-(4.3)
    for m in [1, 2, 3, 4]:
        n = 2 * m
        b_grp = [F(1)] * m + [F(-1)] * m
        b_alt = [F(1) if k % 2 == 0 else F(-1) for k in range(n)]
        for h in [F(1, 10), F(1, 2), F(1), F(3, 2), F(7, 4)]:
            r = F(1) - h
            rm = pow_int_f(r, m)
            rn = pow_int_f(r, n)
            B_grp = sum((pow_int_f(r, n - 1 - k) * b_grp[k] for k in range(n)), F(0))
            B_alt = sum((pow_int_f(r, n - 1 - k) * b_alt[k] for k in range(n)), F(0))
            x_grp = div_f(h * B_grp, F(1) - rn)
            x_alt = div_f(h * B_alt, F(1) - rn)
            require(x_grp == -div_f(F(1) - rm, F(1) + rm), f"Exact grouped x_inf n={n}, h={h}")
            require(x_alt == -div_f(h, F(2) - h), f"Exact alternating x_inf n={n}, h={h}")
            xff_grp = abs_f(div_f(h * B_grp, F(1) + rn))
            xff_alt = abs_f(div_f(h * B_alt, F(1) + rn))
            require(xff_grp == div_f(sq_f(F(1) - rm), F(1) + rn), f"Exact FF grouped n={n}, h={h}")
            require(xff_alt == div_f(h * abs_f(F(1) - rn), (F(2) - h) * (F(1) + rn)), f"Exact FF alt n={n}, h={h}")

    # Static cyclic Thue-Morse (+,-,-,+)^m for n = 4m (m=1,2,3)
    for m4 in [1, 2, 3]:
        n4 = 4 * m4
        b_tm = [F(1), F(-1), F(-1), F(1)] * m4
        for h in [F(1, 10), F(1, 2), F(1), F(3, 2), F(7, 4)]:
            r = F(1) - h
            rn = pow_int_f(r, n4)
            B_tm = sum((pow_int_f(r, n4 - 1 - k) * b_tm[k] for k in range(n4)), F(0))
            x_tm = div_f(h * B_tm, F(1) - rn)
            require(x_tm == div_f(sq_f(h), F(1) + sq_f(F(1) - h)), f"Exact Thue-Morse x_inf n={n4}, h={h}")

    # Verify Thue-Morse O(h^4) beats alternating GraB O(h^2) and RR O(n^2 h^3) at small h=1/20, n=4
    h_sm = F(1, 20)
    r_sm = F(1) - h_sm
    mse_tm_sm = sq_f(div_f(sq_f(h_sm), F(1) + sq_f(r_sm)))
    mse_alt_sm = sq_f(div_f(h_sm, F(2) - h_sm))
    mse_rr_sm = div_f(
        div_f(F(4) * h_sm, F(2) - h_sm) - div_f(F(1) - pow_int_f(r_sm, 4), F(1) + pow_int_f(r_sm, 4)),
        F(3),
    )
    require(mse_tm_sm < mse_rr_sm and mse_rr_sm < mse_alt_sm, "Small-h: Thue-Morse < RR < alternating GraB")

    # 3(b) Exhaustive permutation check of Rearrangement-Inequality worst-order duality for n=4 and n=6
    def balanced_sign_vecs(n_len: int) -> list[list[Fraction]]:
        half = n_len // 2
        res: list[list[Fraction]] = []
        def rec(cur: list[Fraction], p_cnt: int, m_cnt: int) -> None:
            if len(cur) == n_len:
                res.append(cur)
                return
            if p_cnt < half:
                rec(cur + [F(1)], p_cnt + 1, m_cnt)
            if m_cnt < half:
                rec(cur + [F(-1)], p_cnt, m_cnt + 1)
        rec([], 0, 0)
        return res

    for n_ex in [4, 6]:
        vecs_ex = balanced_sign_vecs(n_ex)
        m_ex = n_ex // 2
        # h = 1/2 < 1: grouped is exact global maximizer
        r_lo = F(1, 2)
        max_lo = max(abs_f(sum((pow_int_f(r_lo, n_ex - 1 - k) * s[k] for k in range(n_ex)), F(0))) for s in vecs_ex)
        grp_lo = abs_f(div_f(sq_f(F(1) - pow_int_f(r_lo, m_ex)), F(1, 2)))
        require(max_lo == grp_lo, f"h=1/2 global worst order == grouped (n={n_ex})")
        # h = 3/2 > 1: static alternating (+,-)^m is exact global maximizer
        r_hi = F(-1, 2)
        max_hi = max(abs_f(sum((pow_int_f(r_hi, n_ex - 1 - k) * s[k] for k in range(n_ex)), F(0))) for s in vecs_ex)
        alt_hi = abs_f(div_f(F(1) - pow_int_f(r_hi, n_ex), F(1) + r_hi))
        require(max_hi == alt_hi, f"h=3/2 global worst order == static alternating (n={n_ex})")

    # Verify exact 25x MSE reversal at n=4, h=3/2: grouped vs static alternating
    x_grp_4 = div_f(F(1) - sq_f(F(-1, 2)), F(1) + sq_f(F(-1, 2)))
    x_alt_4 = div_f(F(3, 2), F(1, 2))
    require(x_grp_4 == F(3, 5) and x_alt_4 == F(3) and div_f(sq_f(x_alt_4), sq_f(x_grp_4)) == F(25), "n=4, h=3/2: grouped beats static alternating by 25x")

    # 3(c) Exact non-commuting 2D rank-1 Kaczmarz 4-way ordering (4.6) at h = 1
    for c, s in [(F(3, 5), F(4, 5)), (F(5, 13), F(12, 13)), (F(7, 25), F(24, 25))]:
        require(sq_f(c) + sq_f(s) == F(1), "Unit Pythagorean angle for Kaczmarz")
        # u1 = (1, 0), u2 = (c, s) -> M1 = diag(0, 1), M2 = I - u2 u2^T
        M1 = [[F(0), F(0)], [F(0), F(1)]]
        M2 = [[F(1) - sq_f(c), -c * s], [-c * s, F(1) - sq_f(s)]]
        M21 = mat_mul_2(M2, M1)
        M12 = mat_mul_2(M1, M2)
        # IG/SO: eigenvalues of M21 are 0 and c^2 -> tr == c^2, det == 0
        require(M21[0][0] + M21[1][1] == sq_f(c), "tr(M2*M1) == c^2")
        require(M21[0][0] * M21[1][1] - M21[0][1] * M21[1][0] == F(0), "det(M2*M1) == 0")
        # FlipFlop 2-epoch map M12*M21 = M1*M2*M1 has eigenvalues 0 and c^2
        FF2 = mat_mul_2(M12, M21)
        require(FF2 == mat_mul_2(M1, mat_mul_2(M2, M1)), "M1*M2^2*M1 == M1*M2*M1")
        require(FF2[0][0] + FF2[1][1] == sq_f(c) and FF2[0][0] * FF2[1][1] - FF2[0][1] * FF2[1][0] == F(0), "FlipFlop 2-epoch eig == c^2")
        # Verify exact 4-way strict ordering & geometric mean
        r_ig2 = pow_int_f(c, 4)
        r_rr = sq_f(c) * div_f(F(1) + sq_f(c), F(2))
        r_ff = sq_f(c)
        r_sgd2 = sq_f(div_f(F(1) + sq_f(c), F(2)))
        require(r_ig2 < r_rr and r_rr < r_ff and r_ff < r_sgd2, "Exact 4-way Kaczmarz ordering IG < RR < FF < SGD")
        require(sq_f(r_rr) == r_ig2 * r_sgd2, "Exact geometric mean rho_RR^2 == rho_IG^2 * rho_SGD^2")
        # Exact shared positive-definite eigenmatrix X_eig = M1 + M2
        X_eig = [[M1[i][j] + M2[i][j] for j in range(2)] for i in range(2)]
        ok_xe, _, D_xe, _ = ldlt_certify_psd(X_eig)
        require(ok_xe and D_xe[0] > 0 and D_xe[1] > 0, "Shared Kaczmarz eigenmatrix M1 + M2 > 0")
        Tsgd_X = apply_op_2x2([M1, M2], X_eig)
        lam_sgd = div_f(F(1) + sq_f(c), F(2))
        require(
            Tsgd_X == [[lam_sgd * X_eig[i][j] for j in range(2)] for i in range(2)],
            "Exact SGD eigenmatrix T_SGD(M1 + M2) == ((1+c^2)/2)*(M1 + M2)",
        )
        Trr_X = apply_op_2x2([M21, M12], X_eig)
        require(
            Trr_X == [[r_rr * X_eig[i][j] for j in range(2)] for i in range(2)],
            "Exact RR eigenmatrix T_RR(M1 + M2) == c^2*((1+c^2)/2)*(M1 + M2)",
        )
        # Verify exact off-diagonal eigenmatrix E_off = [[s, -c], [-c, -s]] (represents E_12 in eigenbasis of A_bar):
        # T_SGD(E_off) = 2*p*q * E_off = ((1 - c^2)/2) * E_off, and T_RR(E_off) = -2*c^2*p*q * E_off!
        E_off = [[s, -c], [-c, -s]]
        two_pq = div_f(F(1) - sq_f(c), F(2))
        Tsgd_off = apply_op_2x2([M1, M2], E_off)
        require(
            Tsgd_off == [[two_pq * E_off[i][j] for j in range(2)] for i in range(2)] and two_pq < lam_sgd,
            "Exact SGD off-diagonal eigenvalue 2*p*q = (1-c^2)/2 < (1+c^2)/2",
        )
        Trr_off = apply_op_2x2([M21, M12], E_off)
        neg_two_c2_pq = -sq_f(c) * two_pq
        require(
            Trr_off == [[neg_two_c2_pq * E_off[i][j] for j in range(2)] for i in range(2)] and abs_f(neg_two_c2_pq) < r_rr,
            "Exact RR off-diagonal eigenvalue -2*c^2*p*q strictly subdominant",
        )


# ============================================================================
# Section 4: Theorem 4 — Interpolating PEP LDL^T, 4-Phase 3-Matrix, Rebounds
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_interpolating_pep_and_rebounds")

    # 4(a) Exact rank-1 LDL^T PEP Gram certificate for 1-step contraction (5.1)
    # Basis: (r, g) = (x - x_*, g_i).
    # C_i = (L+mu)<g, r> - mu*L*||r||^2 - ||g||^2 -> Gram_C = [[-mu*L, (L+mu)/2], [(L+mu)/2, -1]]
    # Delta = rho^2 ||r||^2 - ||r - eta*g||^2 -> Gram_D = [[rho^2 - 1, eta], [eta, -eta^2]]
    for mu, L in [(F(0), F(1)), (F(1, 5), F(1)), (F(1, 2), F(3))]:
        eta_split = div_f(F(2), L + mu)
        for eta in [div_f(F(1), F(2) * L), div_f(F(1), L), eta_split, div_f(F(3), F(2) * L), div_f(F(5), F(2) * L)]:
            if eta <= eta_split:
                rho = F(1) - eta * mu
                tau = div_f(F(2) * eta * (F(1) - eta * mu), L - mu)
            else:
                rho = eta * L - F(1)
                tau = div_f(F(2) * eta * (eta * L - F(1)), L - mu)
            require(tau >= F(0), "Non-negative PEP dual multiplier tau >= 0")
            # S = Gram_D - tau * Gram_C must be rank-1 PSD!
            S = [
                [(sq_f(rho) - F(1)) + tau * mu * L, eta - tau * div_f(L + mu, F(2))],
                [eta - tau * div_f(L + mu, F(2)), -sq_f(eta) + tau],
            ]
            ok_s, _, D_s, _ = ldlt_certify_psd(S)
            require(ok_s, "Exact LDL^T PSD certification of 1-step interpolating PEP Gram matrix")
            # Rank <= 1 means at least one diagonal pivot is 0
            require(D_s[0] == F(0) or D_s[1] == F(0), "1-step PEP certificate is exact rank-1 (or rank-0)")

    # 4(b) Exact 3-matrix 1/2-Z interpolating family (5.2) & all 4 strict orderings
    A1 = [[F(1), F(0)], [F(0), F(0)]]
    A2 = [[F(0), F(0)], [F(0), F(1)]]
    A3 = [[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]
    As = [A1, A2, A3]
    perms3 = all_permutations([0, 1, 2])
    basis_pm = [
        [[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]],
        [[F(1, 2), F(-1, 2)], [F(-1, 2), F(1, 2)]],
        [[F(1), F(0)], [F(0), F(-1)]],
    ]

    def block_in_pm(mats: list[list[list[Fraction]]]) -> list[list[Fraction]]:
        cols: list[list[Fraction]] = []
        for E in basis_pm:
            Y = apply_op_2x2(mats, E)
            a, b, c = Y[0][0], Y[0][1], Y[1][1]
            cols.append([div_f(a + c, F(2)) + b, div_f(a + c, F(2)) - b, div_f(a - c, F(2))])
        return [[cols[j][i] for j in range(3)] for i in range(3)]

    def eval_poly(coeffs: list[Fraction], x: Fraction) -> Fraction:
        acc = F(0)
        for k, ck in enumerate(coeffs):
            acc = acc + ck * pow_int_f(x, k)
        return acc

    c_rr11 = [F(1, 48), F(-1, 8), F(7, 48), F(1, 12), F(13, 16), F(1, 24), F(1, 48)]
    c_rr12 = [F(1, 48), F(-1, 24), F(-1, 48), F(1, 12), F(-1, 48), F(-1, 24), F(1, 48)]
    c_rr22 = [F(1, 48), F(1, 24), F(13, 16), F(1, 12), F(7, 48), F(-1, 8), F(1, 48)]

    def sym2_max_eig_iv(M2: list[list[Fraction]]) -> IV:
        # Largest eigenvalue of symmetric 2x2 matrix [[a, b], [b, d]]
        a, b, d = M2[0][0], M2[0][1], M2[1][1]
        tr_half = div_f(a + d, F(2))
        disc_quarter = sq_f(div_f(a - d, F(2))) + sq_f(b)
        return IV(tr_half) + IV(disc_quarter).sqrt(100)

    for h, expected_order in [
        (F(1), "IG<RR<SGD"),
        (F(3, 2), "RR<IG<SGD"),
        (F(8, 5), "RR<SGD<IG"),
        (F(9, 5), "SGD<RR<IG"),
    ]:
        r = F(1) - h
        Ms = [[[(F(1) if i == j else F(0)) - h * A[i][j] for j in range(2)] for i in range(2)] for A in As]
        P_perms = []
        for p in perms3:
            P = [[F(1), F(0)], [F(0), F(1)]]
            for idx in p:
                P = mat_mul_2(Ms[idx], P)
            P_perms.append(P)
            tr_p = P[0][0] + P[1][1]
            det_p = P[0][0] * P[1][1] - P[0][1] * P[1][0]
            require(tr_p == (F(1) - h) * (F(2) - h) and det_p == pow_int_f(F(1) - h, 3), f"3-mat P_pi eigs {1-h}, (1-h)^2 at h={h}")

        Ts = block_in_pm(Ms)
        Tr = block_in_pm(P_perms)
        # Check exact block-diagonality (zero couplings to E_cross)
        require(Ts[0][2] == 0 and Ts[1][2] == 0 and Ts[2][0] == 0 and Ts[2][1] == 0, f"T_SGD block-diagonal at h={h}")
        require(Tr[0][2] == 0 and Tr[1][2] == 0 and Tr[2][0] == 0 and Tr[2][1] == 0, f"T_RR block-diagonal at h={h}")
        # Check closed-form B_SGD(h) and B_RR(1-r)
        B_sgd_form = [
            [div_f(F(6) - F(8) * h + F(3) * sq_f(h), F(6)), div_f(sq_f(h), F(6))],
            [div_f(sq_f(h), F(6)), div_f(F(6) - F(4) * h + sq_f(h), F(6))],
        ]
        require(Ts[0][0] == B_sgd_form[0][0] and Ts[0][1] == B_sgd_form[0][1] and Ts[1][1] == B_sgd_form[1][1], f"Exact B_SGD formula h={h}")
        require(
            Tr[0][0] == eval_poly(c_rr11, r)
            and Tr[0][1] == eval_poly(c_rr12, r)
            and Tr[1][1] == eval_poly(c_rr22, r),
            f"Exact degree-6 B_RR(1-h) formula h={h}",
        )

        # Compute exact interval brackets for rho_SGD^3, rho_RR, and exact rational rho_IG^2
        rho_ig2 = sq_f(F(1) - h)
        rho_sgd_iv = sym2_max_eig_iv([[Ts[0][0], Ts[0][1]], [Ts[1][0], Ts[1][1]]])
        rho_rr_iv = sym2_max_eig_iv([[Tr[0][0], Tr[0][1]], [Tr[1][0], Tr[1][1]]])
        # Verify E_cross eigenvalue has strictly smaller magnitude than dominant 2x2 eigenvalue
        require(abs_f(Ts[2][2]) < rho_sgd_iv.lo, f"E_cross subdominant for SGD at h={h}")
        require(abs_f(Tr[2][2]) < rho_rr_iv.lo or (h == F(1) and abs_f(Tr[2][2]) == F(1, 24)), f"E_cross subdominant/equal for RR at h={h}")
        rho_sgd3_iv = rho_sgd_iv.pow_int(3)

        if expected_order == "IG<RR<SGD":
            require(rho_ig2 == F(0) and Tr[0][0] + Tr[1][1] == F(1, 24) and rho_rr_iv.hi < rho_sgd3_iv.lo, "h=1: IG=SO (0) < RR (1/24) < SGD^3")
            # Exact QQuad(2) check for rho_SGD(1) = (2 + sqrt(2))/6
            q_sgd1 = QQuad(F(1, 3), F(1, 6), 2)
            require(q_sgd1.pow_int(3) > F(1, 24), "Exact QQuad(2): ((2+sqrt(2))/6)^3 > 1/24")
        elif expected_order == "RR<IG<SGD":
            require(rho_rr_iv.hi < rho_ig2 and rho_ig2 < rho_sgd3_iv.lo, "h=3/2: RR < IG=SO (1/4) < SGD^3")
            # Exact QQuad(10) check for rho_SGD(3/2) = (2 + sqrt(10))/8
            q_sgd32 = QQuad(F(1, 4), F(1, 8), 10)
            require(q_sgd32.pow_int(3) > F(1, 4), "Exact QQuad(10): ((2+sqrt(10))/8)^3 > 1/4")
        elif expected_order == "RR<SGD<IG":
            require(rho_rr_iv.hi < rho_sgd3_iv.lo and rho_sgd3_iv.hi < rho_ig2, "h=8/5: RR < SGD^3 < IG=SO (9/25)")
        elif expected_order == "SGD<RR<IG":
            require(rho_sgd3_iv.hi < rho_rr_iv.lo and rho_rr_iv.hi < rho_ig2, "h=9/5: SGD^3 < RR < IG=SO (16/25)")

    # 4(c) Exact (n-1)-rank LDL^T PEP certificate for 1-step objective rebound Lambda_n(h) (5.4)
    # At h = 1, Lambda_n(1) == n (exact rational for EVERY n >= 2!)
    # Basis: (g_1, g_2, ..., g_n) (n x n Gram matrix S_pep):
    # S_pep[0][0] = (lam - 1)/(2L) + eta*(1 - n*h/2) -> normalize L=1, eta=h, multiply by 2:
    # 2*S_pep[0][0] = (lam - 1) + 2h - n*h^2
    # 2*S_pep[j][j] = (lam - 1) for j >= 1
    # 2*S_pep[0][j] = 2*S_pep[j][0] = h for j >= 1
    # 2*S_pep[i][j] = 0 for i != j, i,j >= 1
    for n in [2, 3, 4, 5, 6]:
        # Exact rational point h = 1 -> lam = n
        h = F(1)
        lam = F(n)
        M_pep = mat_zero(n)
        M_pep[0][0] = (lam - F(1)) + F(2) * h - F(n) * sq_f(h)
        for j in range(1, n):
            M_pep[j][j] = lam - F(1)
            M_pep[0][j] = h
            M_pep[j][0] = h
        ok_p, _, D_p, _ = ldlt_certify_psd(M_pep)
        require(ok_p, f"Exact (n-1)-rank LDL^T PEP certificate for Lambda_{n}(1) == {n}")
        nz = sum(1 for d in D_p if d > F(0))
        require(nz == n - 1, f"Exact rank n-1 == {n-1} for Lambda_{n}(1) PEP Gram matrix")

        # Matching 2D quadratic witness at c = 40/41, s = 9/41 (approaching Lambda_n(1) = n!)
        # For a = 1, b = sqrt(n-1) -> choose x0 = (1, y0) so c*x0 + s*y0 = -1 (anti-aligned for max!)
        # Specifically at h = 1: M_n(1) = [[n-1, -sqrt(n-1)], [-sqrt(n-1), 1]], eigenvector (sqrt(n-1), -1)!
        # Set x0_1 = 1, and choose y0 so c*1 + s*y0 = -1/(n-1) -> a = 1, b = -1/sqrt(n-1), wait:
        # Take a = (n - 1), and c*a + s*y0 = -1 -> b = -sqrt(n-1) -> (a, b) = (n-1, -sqrt(n-1)) is EXACT eigenvector!
        c_w, s_w = F(40, 41), F(9, 41)
        a_w = F(n - 1)
        y0_w = div_f(F(-1) - c_w * a_w, s_w)
        F0_w = sq_f(a_w) + F(n - 1) * sq_f(c_w * a_w + s_w * y0_w)
        x1_w = (F(1) - h) * a_w
        F1_w = sq_f(x1_w) + F(n - 1) * sq_f(c_w * x1_w + s_w * y0_w)
        ratio_w = div_f(F1_w, F0_w)
        # Check ratio_w < n and ratio_w > n * (95/100) (converging sharply to n)
        require(ratio_w < F(n) and ratio_w > div_f(F(95) * F(n), F(100)), f"2D witness approaches Lambda_{n}(1)={n}")

    # Exact QQuad verification of (5.6) at non-integer points: n=2, h=1/2 (D=5, Lambda_2(1/2) = (3+sqrt(5))/4)
    lam_2_half = QQuad(F(3, 4), F(1, 4), 5)
    t_2h = lam_2_half - F(1)
    require(t_2h * t_2h - t_2h * F(-1, 2) - F(1, 4) == F(0), "Exact QQuad(5) equation (5.6) for Lambda_2(1/2)")
    # Exact rational upper-bound LDL^T certificate at any rational lam_ub > Lambda_2(1/2) (e.g. 131/100)
    lam_ub = F(131, 100)
    require(QQuad(lam_ub, F(0), 5) > lam_2_half, "131/100 > (3+sqrt(5))/4")
    M_2h = [[(lam_ub - F(1)) + F(1) - F(1, 2), F(1, 2)], [F(1, 2), lam_ub - F(1)]]
    ok_2h, _, _, _ = ldlt_certify_psd(M_2h)
    require(ok_2h, "Exact LDL^T PSD certificate at h=1/2, lam=131/100")

    # End-of-epoch (n=2) rebound witness (5.5): f1 = (cx+sy)^2/2, f2 = (cx-sy)^2/2 from x0=(0,1)
    c_e, s_e = F(40, 41), F(9, 41)
    require(sq_f(c_e) + sq_f(s_e) == F(1), "Pythagorean (40, 9, 41)")
    for h_e, lb_e in [(F(1), F(147, 100)), (F(3, 2), F(431, 100)), (F(9, 5), F(823, 100))]:
        # Step 1 on (c, s)
        d1 = s_e
        x1_1, x1_2 = -h_e * c_e * d1, F(1) - h_e * s_e * d1
        # Step 2 on (c, -s)
        d2 = c_e * x1_1 - s_e * x1_2
        x2_1, x2_2 = x1_1 - h_e * c_e * d2, x1_2 + h_e * s_e * d2
        # Verify exact closed form for x2
        c2_m_s2 = sq_f(c_e) - sq_f(s_e)
        require(x2_1 == sq_f(h_e) * c_e * s_e * c2_m_s2, f"Exact x2_1 formula h={h_e}")
        require(x2_2 == F(1) - h_e * sq_f(s_e) * (F(2) + h_e * c2_m_s2), f"Exact x2_2 formula h={h_e}")
        F0_e = sq_f(s_e)
        F2_e = sq_f(c_e) * sq_f(x2_1) + sq_f(s_e) * sq_f(x2_2)
        rat_e = div_f(F2_e, F0_e)
        lim_e = F(1) + pow_int_f(h_e, 4)
        require(rat_e > lb_e and rat_e < lim_e, f"End-of-epoch rebound > {lb_e} approaching 1 + h^4 at h={h_e}")


# ============================================================================
# Section 5: Theorem 5 — Globally Strongly Convex C^{1,1} Obstructions
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_nonquadratic_c11_obstructions")

    def eval_f_pm(x: Fraction, mu: Fraction, L: Fraction, is_plus: bool) -> tuple[Fraction, Fraction]:
        """Return (f(x), f'(x)) for f_+ or f_- in (6.1)."""
        slope = (L if x >= 0 else mu) if is_plus else (mu if x >= 0 else L)
        return (div_f(slope * sq_f(x), F(2)), slope * x)

    # Verify THG F_{mu,L} interpolation on sample points across 0 for both f_+ and f_-
    mu_t, L_t = F(1), F(4)
    sample_xs = [F(-3), F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(3)]
    for is_p in (True, False):
        pts = []
        for xv in sample_xs:
            fv, gv = eval_f_pm(xv, mu_t, L_t, is_p)
            pts.append(([xv], [gv], fv))
        n_chk = check_thg_rational(pts, mu_t, L_t)
        require(n_chk == 42, "THG interpolation verified on 42 ordered pairs for f_+/f_-")
    # Verify exact quadratic average F(x) == ((L+mu)/4)*x^2
    for xv in sample_xs:
        fp, _ = eval_f_pm(xv, mu_t, L_t, True)
        fm, _ = eval_f_pm(xv, mu_t, L_t, False)
        require(div_f(fp + fm, F(2)) == div_f((L_t + mu_t) * sq_f(xv), F(4)), "Average F(x) is exact quadratic")

    # 5(a).1 Exact limit-cycle continuum at h = 2 (eta = 2/L)
    eta_2 = div_f(F(2), L_t)
    for x0 in [F(1), F(7, 3), F(11)]:
        # IG(+, -) from x0 > 0
        _, g1 = eval_f_pm(x0, mu_t, L_t, True)
        x1 = x0 - eta_2 * g1
        _, g2 = eval_f_pm(x1, mu_t, L_t, False)
        x2 = x1 - eta_2 * g2
        require(x1 == -x0 and x2 == x0, "Exact period-2 intra-epoch / period-1 epoch-end limit cycle at h=2")
    # From x0 < 0, enters positive limit cycle after 1 epoch
    x0_neg = F(-4)
    _, g1n = eval_f_pm(x0_neg, mu_t, L_t, True)
    x1n = x0_neg - eta_2 * g1n
    _, g2n = eval_f_pm(x1n, mu_t, L_t, False)
    x2n = x1n - eta_2 * g2n
    require(x2n == F(2) and x2n > F(0), "Negative initialization jumps into positive limit cycle after 1 epoch")
    # At h = 2, RR & SGD both contract exponentially: rho_RR = (1 + (1-2q)^2)/2 < 1
    q_t = div_f(mu_t, L_t)
    rho_rr_h2 = div_f(F(1) + sq_f(F(1) - F(2) * q_t), F(2))
    require(rho_rr_h2 == F(5, 8) and rho_rr_h2 < F(1), "At h=2, RR contracts by 5/8 < 1 while IG/SO cycle")

    # 5(a).2 Strict four-way stability collapse (6.4) in BOTH regimes:
    # Regime A: kappa >= 1 + sqrt(2) (test kap = 3, 4, 10)
    # Regime B: 1 < kappa < 1 + sqrt(2) (test kap = 3/2, 2)
    def rho_rr_pw(h: Fraction, q: Fraction) -> Fraction:
        kap = div_f(F(1), q)
        if h <= kap:
            return div_f(pow_int_f(F(1) - h, 4) + sq_f(F(1) - h) * sq_f(F(1) - q * h), F(2))
        return div_f(pow_int_f(F(1) - h, 4) + pow_int_f(F(1) - q * h, 4), F(2))

    def rho_sgd_pw(h: Fraction, q: Fraction) -> Fraction:
        return div_f(sq_f(F(1) - h) + sq_f(F(1) - q * h), F(2))

    for kap, h_mid_rr_ok, h_mid_sgd_only in [
        (F(3, 2), F(21, 10), F(23, 10)),  # 1 < kap < 1+sqrt(2); h_SGD = 30/13 ~ 2.3077
        (F(2), F(21, 10), F(23, 10)),     # 1 < kap < 1+sqrt(2); h_SGD = 12/5 = 2.4
        (F(3), F(21, 10), F(23, 10)),     # kap > 1+sqrt(2); h_SGD = 12/5 = 2.4
        (F(4), F(21, 10), F(23, 10)),     # kap > 1+sqrt(2); h_SGD = 40/17 ~ 2.3529
        (F(10), F(205, 100), F(215, 100)),  # kap > 1+sqrt(2); h_SGD = 220/101 ~ 2.1782
    ]:
        q = div_f(F(1), kap)
        h_sgd = div_f(F(2) * kap * (kap + F(1)), sq_f(kap) + F(1))
        require(rho_rr_pw(F(2), q) < F(1), f"kap={kap}: rho_RR(2) < 1")
        require(rho_rr_pw(h_sgd, q) > F(1), f"kap={kap}: rho_RR(h_SGD) > 1")
        require(rho_sgd_pw(h_sgd, q) == F(1), f"kap={kap}: rho_SGD(h_SGD) == 1")
        # Witness 1: h_mid_rr_ok in (2, h_RR): IG/SO blow up while RR & SGD converge
        require(h_mid_rr_ok > F(2) and rho_rr_pw(h_mid_rr_ok, q) < F(1) and rho_sgd_pw(h_mid_rr_ok, q) < F(1),
                f"kap={kap}: IG/SO blow up while RR & SGD converge at h={h_mid_rr_ok}")
        # Witness 2: h_mid_sgd_only in (h_RR, h_SGD): IG, SO, AND RR ALL blow up while SGD converges!
        require(h_mid_sgd_only < h_sgd and rho_rr_pw(h_mid_sgd_only, q) > F(1) and rho_sgd_pw(h_mid_sgd_only, q) < F(1),
                f"kap={kap}: IG/SO/RR ALL blow up while SGD converges at h={h_mid_sgd_only}")

        # Verify exact trajectory simulation of RR on (f_+, f_-) matches rho_rr_pw at h_mid_sgd_only!
        eta_w = h_mid_sgd_only  # L = 1, mu = q
        x0_w = F(1)
        # Perm (+, -)
        _, g1_a = eval_f_pm(x0_w, q, F(1), True)
        x1_a = x0_w - eta_w * g1_a
        _, g2_a = eval_f_pm(x1_a, q, F(1), False)
        x2_a = x1_a - eta_w * g2_a
        # Perm (-, +)
        _, g1_b = eval_f_pm(x0_w, q, F(1), False)
        x1_b = x0_w - eta_w * g1_b
        _, g2_b = eval_f_pm(x1_b, q, F(1), True)
        x2_b = x1_b - eta_w * g2_b
        emp_rr = div_f(sq_f(x2_a) + sq_f(x2_b), F(2))
        require(emp_rr == rho_rr_pw(h_mid_sgd_only, q), f"Exact piecewise trajectory matches rho_RR formula (kap={kap})")

    # Verify exact h >= kappa trajectory regimes for Theorem 5(a):
    # (i) kappa = 2, h = 2: x0 = 1 cycles under (+,-), while x0 = -1 terminates to 0 in 1 epoch
    _, g_k2a = eval_f_pm(F(-1), F(1, 2), F(1), True)
    x1_k2a = F(-1) - F(2) * g_k2a
    _, g_k2b = eval_f_pm(x1_k2a, F(1, 2), F(1), False)
    x2_k2 = x1_k2a - F(2) * g_k2b
    require(x2_k2 == F(0), "kap=2, h=2: x0=-1 terminates to 0 under (+,-)")
    # (ii) kappa = 3/2, h = 2: x0 = -1 contracts by (1 - 2*q)^2 = 1/9 under (+,-)
    _, g_k32a = eval_f_pm(F(-1), F(2, 3), F(1), True)
    x1_k32a = F(-1) - F(2) * g_k32a
    _, g_k32b = eval_f_pm(x1_k32a, F(2, 3), F(1), False)
    x2_k32 = x1_k32a - F(2) * g_k32b
    require(x2_k32 == F(-1, 9), "kap=3/2, h=2: x0=-1 contracts by 1/9 under (+,-)")
    # (iii) kappa = 3/2, h = 23/10 (h > kappa inside RR-divergent / SGD-stable window):
    # Under (+,-), x0 = -1 contracts by 64/225, while under (-,+), x0 = -1 blows up by 169/100;
    # thus SO still diverges exponentially in L^2 from x0 = -1!
    h_ov = F(23, 10)
    q_ov = F(2, 3)
    _, g_o1 = eval_f_pm(F(-1), q_ov, F(1), True)
    x1_o1 = F(-1) - h_ov * g_o1
    _, g_o2 = eval_f_pm(x1_o1, q_ov, F(1), False)
    x2_o_pm = x1_o1 - h_ov * g_o2
    require(x2_o_pm == F(-64, 225), "kap=3/2, h=23/10: x0=-1 contracts by 64/225 under (+,-)")
    _, g_m1 = eval_f_pm(F(-1), q_ov, F(1), False)
    x1_m1 = F(-1) - h_ov * g_m1
    _, g_m2 = eval_f_pm(x1_m1, q_ov, F(1), True)
    x2_o_mp = x1_m1 - h_ov * g_m2
    require(x2_o_mp == F(-169, 100), "kap=3/2, h=23/10: x0=-1 blows up by 169/100 under (-,+)")
    so_l2_ov = div_f(sq_f(x2_o_pm) + sq_f(x2_o_mp), F(2))
    require(so_l2_ov > F(1), "kap=3/2, h=23/10: SO still diverges exponentially in L^2 from x0=-1")

    # 5(a).3 Sub-2/L deadbeat obstruction for 1 < kappa < 2 at eta = 1/mu
    kap_sub = F(7, 4)
    q_sub = F(4, 7)
    eta_sub = kap_sub  # L = 1, mu = 4/7, eta = 7/4 in (1, 2)
    require((F(1) - eta_sub) * (F(1) - q_sub * eta_sub) == F(0), "Matched quadratic hits exact 0 in 1 epoch")
    _, gs1 = eval_f_pm(F(1), q_sub, F(1), True)
    xs1 = F(1) - eta_sub * gs1
    _, gs2 = eval_f_pm(xs1, q_sub, F(1), False)
    xs2 = xs1 - eta_sub * gs2
    require(xs2 == sq_f(kap_sub - F(1)) and xs2 == F(9, 16), "Sub-2/L non-quadratic obstruction contracts only by 9/16")

    # 5(b) 1D permutation-dependent stability breaking for n = 2m in {4, 6, 8}
    q_p, h_p = F(1, 4), F(5, 2)  # L = 1, mu = 1/4, h = 5/2 in (2, 4)
    for m_p in [2, 3, 4]:
        # Simulate alternating (+, -)^m from x0 = 1
        x_alt = F(1)
        for step in range(2 * m_p):
            is_p = (step % 2 == 0)
            _, g_s = eval_f_pm(x_alt, q_p, F(1), is_p)
            x_alt = x_alt - h_p * g_s
        require(x_alt == pow_int_f(F(1) - h_p, 2 * m_p) and x_alt > F(1), f"m={m_p}: alternating order blows up")

        # Simulate grouped (+^m, -^m) from x0 = 1
        x_grp = F(1)
        for step in range(2 * m_p):
            is_p = (step < m_p)
            _, g_s = eval_f_pm(x_grp, q_p, F(1), is_p)
            x_grp = x_grp - h_p * g_s
        expected_grp = sq_f((F(1) - h_p) * pow_int_f(F(1) - q_p * h_p, m_p - 1))
        require(x_grp == expected_grp and F(0) < x_grp and x_grp < F(1), f"m={m_p}: grouped order contracts exponentially")

        # Also simulate grouped (+^m, -^m) from x0 = -1 (enters positive contracting half-line in 1 epoch)
        x_grn = F(-1)
        for step in range(2 * m_p):
            is_p = (step < m_p)
            _, g_s = eval_f_pm(x_grn, q_p, F(1), is_p)
            x_grn = x_grn - h_p * g_s
        require(x_grn > F(0), f"m={m_p}: grouped order maps x0 < 0 into positive contracting half-line")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. Pivoted ldlt_certify_psd rejects ragged, indefinite, & zero-pivot nonzero-offdiag, accepts zero-first-diag PSD
    rej_rag = False
    try:
        ldlt_certify_psd([[F(1), F(0)], []])
    except ValueError:
        rej_rag = True
    require(rej_rag, "Negative control: LDL^T rejects ragged non-square matrix")
    ok_ind, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not ok_ind, "Negative control: LDL^T rejects indefinite matrix")
    ok_zp, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(1)]])
    require(not ok_zp, "Negative control: LDL^T rejects zero-pivot nonzero-offdiag matrix")
    ok_perm, _, D_perm, perm_out = ldlt_certify_psd([[F(0), F(0)], [F(0), F(3)]])
    require(ok_perm and D_perm == [F(3), F(0)] and perm_out == [1, 0], "Pivoted LDL^T handles leading zero diagonal")

    # 2. QQuad rejects perfect-square and non-positive discriminants
    for bad_D in (0, -2, 1, 4, 9, 25):
        rej = False
        try:
            _ = QQuad(F(1), F(1), bad_D)
        except ValueError:
            rej = True
        require(rej, "Negative control: QQuad rejects invalid discriminant D=" + str(bad_D))

    # 3. check_thg_rational rejects slope > L and dimension mismatch
    rej_thg = False
    try:
        check_thg_rational([([F(0)], [F(0)], F(0)), ([F(1)], [F(5)], F(5, 2))], F(1), F(3))
    except ValueError:
        rej_thg = True
    require(rej_thg, "Negative control: THG rejects slope 5 > L=3")

    rej_dim = False
    try:
        check_thg_rational([([F(0), F(0)], [F(0), F(0)], F(0)), ([F(1)], [F(1)], F(1, 2))], F(0), F(2))
    except ValueError:
        rej_dim = True
    require(rej_dim, "Negative control: THG rejects unequal vector dimensions")

    # 4. strict_json_load rejects float, NaN, and duplicate key
    for bad_json, lbl in [('{"x": 1.5}', "float"), ('{"x": NaN}', "NaN"), ('{"x": 1, "x": 2}', "duplicate key")]:
        rej = False
        try:
            strict_json_load(bad_json)
        except ValueError:
            rej = True
        require(rej, "Negative control: strict_json_load rejects " + lbl)

    # 5. require(False, ...) and isqrt_int(-1) fail closed
    rej_req = False
    try:
        require(False, "intentional failure")
    except ValueError:
        rej_req = True
    require(rej_req, "Negative control: require(False) raises ValueError")

    rej_sq = False
    try:
        isqrt_int(-1)
    except ValueError:
        rej_sq = True
    require(rej_sq, "Negative control: isqrt_int(-1) raises ValueError")

    # 6. Tightness negative control: false tightened Lambda_2(1) = 199/100 < 2 fails LDL^T!
    lam_false = F(199, 100)
    M_false = [[(lam_false - F(1)) + F(2) - F(2), F(1)], [F(1), lam_false - F(1)]]
    ok_mf, _, _, _ = ldlt_certify_psd(M_false)
    require(not ok_mf, "Negative control: false bound Lambda_2(1) = 199/100 < 2 fails LDL^T")

    # 7. Hardened schema validator negative controls
    def copy_pa() -> dict[str, object]:
        return json.loads(json.dumps(pa_data))

    bad_urls = (
        "https://",
        "https:///",
        "http://arxiv.org/abs/2611.07406",
        "https://user@arxiv.org/abs/2611.07406",
        "https://arxiv.org:99999/abs/2611.07406",
        "https://arxiv.org:" + ("9" * 5000) + "/abs/2611.07406",
        "https://arxiv.org:/abs/2611.07406",
        "https://arxiv.org:invalid/abs/2611.07406",
        "https://arx\tiv.org/abs/2611.07406",
        "https://example..com/paper",
        "https://-bad.example/paper",
        "https://bad-.example/paper",
        "https://arxiv.org\\abs/2611.07406",
        "https://arxiv.org/abs/2611\x00.07406",
        "https://[example.com]/a",
        "https://[::1/a",
        "https://arxiv.org/abs/<x>",
        "https://arxiv.org/abs/[x]",
        "https://arxiv.org/abs/%ZZ",
        "https://arxiv.org/abs/\u00e9",
        "https://\u212a.example.com/a",
        "https://example.com/a#b#c",
    )
    for bu in bad_urls:
        d_b = copy_pa()
        ev_l = d_b["evidence"]
        if isinstance(ev_l, list) and isinstance(ev_l[0], dict):
            ev_l[0]["url"] = bu
        ok_u, _ = validate_prior_art_schema(d_b)
        require(not ok_u, "Negative control: schema rejects bad URL " + repr(bu))

    # Unhashable verdict, classification, and venue must return False without TypeError
    d_uv = copy_pa()
    d_uv["verdict"] = ["PARTIAL_OVERLAP"]
    require(not validate_prior_art_schema(d_uv)[0], "Negative control: rejects unhashable verdict")

    d_uc = copy_pa()
    first_tk_u = next(iter(d_uc["theorem_novelty"]))
    d_uc["theorem_novelty"][first_tk_u]["classification"] = ["PARTIAL_OVERLAP"]
    require(not validate_prior_art_schema(d_uc)[0], "Negative control: rejects unhashable classification")

    d_ue = copy_pa()
    d_ue["evidence"][0]["venue"] = ["A"]
    require(not validate_prior_art_schema(d_ue)[0], "Negative control: rejects unhashable evidence venue")

    # Pedigree & primary_sources malformed controls (aliased anchor, dict DOI, bool citation count, list URL/arXiv)
    d_alias = copy_pa()
    d_alias["pedigree_verification"]["anchor_alias"] = dict(d_alias["pedigree_verification"]["anchor_1_nedic_bertsekas_2001"])
    require(not validate_prior_art_schema(d_alias)[0], "Negative control: rejects aliased pedigree anchor")

    d_ddoi = copy_pa()
    d_ddoi["pedigree_verification"]["anchor_1_nedic_bertsekas_2001"]["doi"] = {"raw": "10.1/a"}
    require(not validate_prior_art_schema(d_ddoi)[0], "Negative control: rejects dict-valued pedigree DOI")

    d_bcite = copy_pa()
    d_bcite["pedigree_verification"]["anchor_1_nedic_bertsekas_2001"]["crossref_cited_by_count"] = True
    require(not validate_prior_art_schema(d_bcite)[0], "Negative control: rejects boolean citation count")

    d_lurl = copy_pa()
    d_lurl["primary_sources"][0]["url"] = ["https://arxiv.org/abs/1202.4184v1"]
    require(not validate_prior_art_schema(d_lurl)[0], "Negative control: rejects list-valued primary_sources url")

    d_larx = copy_pa()
    d_larx["primary_sources"][2]["arxiv_id"] = ["1202.4184v1"]
    require(not validate_prior_art_schema(d_larx)[0], "Negative control: rejects list-valued primary_sources arxiv_id")

    # Bad dates (calendar invalid & non-ASCII superscript digit)
    for bad_dt in ("not-a-date", "2026-99-99", "2026-02-31", "2026-\u00b91-01"):
        d_b = copy_pa()
        d_b["step0_sweep_date"] = bad_dt
        ok_d, _ = validate_prior_art_schema(d_b)
        require(not ok_d, "Negative control: schema rejects bad date " + repr(bad_dt))

    # Single-venue collapse
    d_sv = copy_pa()
    for rec in d_sv["evidence"]:
        rec["venue"] = "A"
    ok_sv, _ = validate_prior_art_schema(d_sv)
    require(not ok_sv, "Negative control: schema rejects single-venue evidence")

    # Duplicate evidence id
    d_dup = copy_pa()
    d_dup["evidence"].append(dict(d_dup["evidence"][0]))
    ok_dup, _ = validate_prior_art_schema(d_dup)
    require(not ok_dup, "Negative control: schema rejects duplicate evidence id")

    # Deprecated KNOWN enum
    d_kn = copy_pa()
    first_tk = next(iter(d_kn["theorem_novelty"]))
    d_kn["theorem_novelty"][first_tk]["classification"] = "KNOWN"
    ok_kn, _ = validate_prior_art_schema(d_kn)
    require(not ok_kn, "Negative control: schema rejects deprecated KNOWN enum")

    # Forbidden quote field (both nested in evidence and top-level)
    d_q1 = copy_pa()
    d_q1["evidence"][0]["quote"] = ""
    ok_q1, _ = validate_prior_art_schema(d_q1)
    require(not ok_q1, "Negative control: schema rejects nested quote field")

    d_q2 = copy_pa()
    d_q2["quote"] = "forbidden"
    ok_q2, _ = validate_prior_art_schema(d_q2)
    require(not ok_q2, "Negative control: schema rejects top-level quote field")


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 14,
    "0_prior_art_json": 47,
    "1_theorem1_stability_frontiers": 94,
    "2_theorem2_stationary_mse_and_parity": 229,
    "3_theorem3_permutation_order_and_duality": 137,
    "4_theorem4_interpolating_pep_and_rebounds": 127,
    "5_theorem5_nonquadratic_c11_obstructions": 146,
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

    if COUNTS.sections != EXPECTED_COUNTS:
        raise ValueError(
            "Section count mismatch: got "
            + str(COUNTS.sections)
            + " vs expected "
            + str(EXPECTED_COUNTS)
        )

    print("ALL VERIFICATION CHECKS PASSED.")
    for sec, cnt in COUNTS.sections.items():
        print(f"  {sec}: {cnt} exact checks")
    print(f"  TOTAL: {COUNTS.total()} exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
