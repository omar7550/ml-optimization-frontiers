#!/usr/bin/env python3
"""Exact zero-float rational, QQuad, LDL^T, Jury, and interval-bracketed verifier
for Adam, AdamW, RMSProp, AMSGrad, SignGD, and GD exact convergence frontiers,
finite-sum (beta_1, beta_2, n) phase boundaries, decoupled weight-decay phase
diagrams, PEP variable-metric LDL^T certificates, momentum overshoot ceilings,
local and scale-invariant period-2 linear stability boundaries, and multi-way
non-asymptotic separations (Theorems 1-5).

Pure Python 3 standard library only; -O-safe; zero float/complex literals or
calls, zero assert statements, zero true-division (/) operators, zero power (**)
operators.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys
from urllib.parse import urlsplit


# ============================================================================
# Core Fail-Closed Exact Rational, Quadratic Field Q(sqrt(d)), and Interval Engine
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
        if type(count) is not int or count <= 0:
            raise TypeError("CheckCounter.bump requires positive strict int")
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
    raise TypeError("Expected strict int or Fraction, got " + type(x).__name__)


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


def isqrt_int(n: int) -> int:
    """Exact integer square root floor(sqrt(n)) via pure-int Newton iteration."""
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


class QQuad:
    """Exact element a + b*sqrt(d) of the real quadratic field Q(sqrt(d)) with d > 0."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a: object, b: object, d: object) -> None:
        self.a = to_f(a)
        self.b = to_f(b)
        self.d = to_f(d)
        if self.d <= F(0):
            raise ValueError("QQuad requires strictly positive radicand d")
        rn = isqrt_int(self.d.numerator)
        rd = isqrt_int(self.d.denominator)
        if rn * rn == self.d.numerator and rd * rd == self.d.denominator:
            raise ValueError("QQuad requires non-square rational radicand d")

    def _coerce(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise ValueError("QQuad radicand mismatch")
            return other
        return QQuad(to_f(other), F(0), self.d)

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
            self.a * o.a + self.b * o.b * self.d,
            self.a * o.b + self.b * o.a,
            self.d,
        )

    def inv(self) -> QQuad:
        norm = self.a * self.a - self.b * self.b * self.d
        if norm == F(0):
            raise ValueError("Zero norm in QQuad.inv")
        return QQuad(div_f(self.a, norm), div_f(-self.b, norm), self.d)

    def div(self, other: object) -> QQuad:
        o = self._coerce(other)
        return self * o.inv()

    def sign(self) -> int:
        """Exact sign in {-1, 0, +1} of a + b*sqrt(d) without floats."""
        a, b, d = self.a, self.b, self.d
        if a == F(0) and b == F(0):
            return 0
        if a >= F(0) and b >= F(0):
            return 1
        if a <= F(0) and b <= F(0):
            return -1
        lhs = a * a
        rhs = b * b * d
        if a > F(0):
            # a > 0, b < 0: sign(a - |b|sqrt(d)) = sign(a^2 - b^2 d)
            if lhs > rhs:
                return 1
            if lhs < rhs:
                return -1
            return 0
        # a < 0, b > 0: sign(b sqrt(d) - |a|) = sign(b^2 d - a^2)
        if rhs > lhs:
            return 1
        if rhs < lhs:
            return -1
        return 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QQuad):
            if self.d == other.d:
                return (self - other).sign() == 0
            return False
        if type(other) is Fraction or type(other) is int:
            return (self - QQuad(to_f(other), F(0), self.d)).sign() == 0
        return False

    def __lt__(self, other: object) -> bool:
        return (self - self._coerce(other)).sign() < 0

    def __le__(self, other: object) -> bool:
        return (self - self._coerce(other)).sign() <= 0

    def __gt__(self, other: object) -> bool:
        return (self - self._coerce(other)).sign() > 0

    def __ge__(self, other: object) -> bool:
        return (self - self._coerce(other)).sign() >= 0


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

    def __neg__(self) -> IV:
        return IV(-self.hi, -self.lo)

    def __mul__(self, other: object) -> IV:
        o = other if isinstance(other, IV) else IV(other)
        p1 = self.lo * o.lo
        p2 = self.lo * o.hi
        p3 = self.hi * o.lo
        p4 = self.hi * o.hi
        return IV(min(p1, p2, p3, p4), max(p1, p2, p3, p4))

    def sq(self) -> IV:
        a = self.lo * self.lo
        b = self.hi * self.hi
        if self.lo <= F(0) and self.hi >= F(0):
            return IV(F(0), max(a, b))
        return IV(min(a, b), max(a, b))

    def div(self, other: object) -> IV:
        o = other if isinstance(other, IV) else IV(other)
        if o.lo <= F(0) and o.hi >= F(0):
            raise ValueError("Interval division straddling zero")
        inv = IV(div_f(F(1), o.hi), div_f(F(1), o.lo))
        return self * inv

    def sqrt(self, bits: int = 80) -> IV:
        if self.lo < F(0):
            raise ValueError("Interval sqrt on negative lower endpoint")
        l1, _ = sqrt_bracket_f(self.lo, bits)
        _, h2 = sqrt_bracket_f(self.hi, bits)
        return IV(l1, h2)

    def abs_iv(self) -> IV:
        if self.lo >= F(0):
            return self
        if self.hi <= F(0):
            return -self
        return IV(F(0), max(-self.lo, self.hi))


# ============================================================================
# Hardened Exact Rational Linear Algebra, LDL^T PSD Certification, and THG
# ============================================================================

def mat_zero(n: int) -> list[list[Fraction]]:
    z = F(0)
    return [[z for _ in range(n)] for _ in range(n)]


def det3_f(M: list[list[Fraction]]) -> Fraction:
    if not isinstance(M, list) or len(M) != 3:
        raise ValueError("det3_f requires 3x3 matrix")
    for row in M:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("det3_f requires 3x3 matrix")
    a = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
    b = M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
    c = M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    return a - b + c


def ldlt_certify_psd(
    mat: object,
) -> tuple[bool, list[list[Fraction]], list[Fraction]]:
    """Hardened exact rational pivoted LDL^T PSD certifier with pre-index validation."""
    if not isinstance(mat, list) or len(mat) == 0:
        return (False, [], [])
    n = len(mat)
    clean: list[list[Fraction]] = []
    for row in mat:
        if not isinstance(row, list) or len(row) != n:
            return (False, [], [])
        clean_row: list[Fraction] = []
        for entry in row:
            if type(entry) is Fraction:
                clean_row.append(entry)
            elif type(entry) is int:
                clean_row.append(Fraction(entry, 1))
            else:
                return (False, [], [])
        clean.append(clean_row)

    for i in range(n):
        for j in range(i + 1, n):
            if clean[i][j] != clean[j][i]:
                return (False, [], [])

    A = [[clean[i][j] for j in range(n)] for i in range(n)]
    perm = list(range(n))
    L = mat_zero(n)
    D = [F(0) for _ in range(n)]
    for i in range(n):
        L[i][i] = F(1)

    for k in range(n):
        piv = k
        for i in range(k + 1, n):
            if A[i][i] > A[piv][piv]:
                piv = i
        if A[piv][piv] < F(0):
            return (False, [], [])
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            perm[k], perm[piv] = perm[piv], perm[k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]
        d_k = A[k][k]
        D[k] = d_k
        if d_k == F(0):
            for i in range(k + 1, n):
                if A[i][k] != F(0):
                    return (False, [], [])
            continue
        for i in range(k + 1, n):
            L[i][k] = div_f(A[i][k], d_k)
        for i in range(k + 1, n):
            for j in range(i, n):
                A[i][j] = A[i][j] - L[i][k] * d_k * L[j][k]
                A[j][i] = A[i][j]

    # Exact reconstruction check L @ diag(D) @ L^T == P @ clean @ P^T
    for i in range(n):
        if D[i] < F(0):
            return (False, [], [])
        for j in range(n):
            acc = F(0)
            for t in range(n):
                acc = acc + L[i][t] * D[t] * L[j][t]
            if acc != clean[perm[i]][perm[j]]:
                return (False, [], [])
    return (True, L, D)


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


# ============================================================================
# Section 0: Self-Auditing AST Hygiene & Bulletproof prior-art.json Validation
# ============================================================================

def scan_source_ast(src: str, filename: str = "<source>") -> list[str]:
    """Audit Python source AST for strict zero-float, allowlisted imports, and guarded JSON hooks."""
    tree = ast.parse(src, filename=filename)
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {
        "__future__": {"annotations"},
        "fractions": {"Fraction"},
        "urllib.parse": {"urlsplit"},
    }
    forbidden_names = {"float", "complex", "eval", "exec", "compile", "__import__", "getattr"}
    errors: list[str] = []

    json_mod_aliases: set[str] = {"json"}
    json_load_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "json":
                    json_mod_aliases.add(alias.asname if alias.asname is not None else alias.name)
                if alias.name not in allowed_imports or alias.asname is not None:
                    errors.append("Disallowed import: " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or mod not in allowed_from:
                errors.append("Disallowed from-import: " + mod)
            if node.level == 0 and mod == "json":
                for alias in node.names:
                    if alias.name in ("load", "loads"):
                        json_load_aliases.add(alias.asname if alias.asname is not None else alias.name)
            elif node.level == 0 and mod in allowed_from:
                for alias in node.names:
                    if alias.name not in allowed_from[mod] or alias.asname is not None:
                        errors.append("Disallowed from-import name: " + mod + "." + alias.name)

    guarded_json_attr_ids: set[int] = set()
    allowed_json_name_ids: set[int] = set()

    def check_json_call(call_node: ast.Call) -> None:
        kw_map = {kw.arg: kw.value for kw in call_node.keywords if kw.arg is not None}
        pf = kw_map.get("parse_float")
        pc = kw_map.get("parse_constant")
        pf_ok = isinstance(pf, ast.Name) and pf.id == "reject_float"
        pc_ok = isinstance(pc, ast.Name) and pc.id == "reject_const"
        if not (pf_ok and pc_ok):
            errors.append("Unguarded json.load/loads call")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            errors.append("Forbidden assert statement")
        elif isinstance(node, ast.Div):
            errors.append("Forbidden true-division (/) operator")
        elif isinstance(node, ast.Pow):
            errors.append("Forbidden power (**) operator")
        elif isinstance(node, ast.Constant):
            tname = type(node.value).__name__
            if tname == "float" or tname == "complex":
                errors.append("Forbidden float/complex constant")
        elif isinstance(node, ast.Name):
            if node.id in forbidden_names:
                errors.append("Forbidden identifier: " + node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_names:
                errors.append("Forbidden attribute: " + node.attr)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in json_load_aliases:
                check_json_call(node)
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in json_mod_aliases
            ):
                if node.func.attr in ("load", "loads"):
                    guarded_json_attr_ids.add(id(node.func))
                    allowed_json_name_ids.add(id(node.func.value))
                    check_json_call(node)
                elif node.func.attr == "dumps":
                    allowed_json_name_ids.add(id(node.func.value))

    # Reject non-call references to json.load/loads AND any rebinding/arbitrary use of json module binding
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


def verify_ast_hygiene() -> None:
    COUNTS.section("0_ast_hygiene")
    here = os.path.abspath(__file__)
    with open(here, "r", encoding="utf-8") as fh:
        src = fh.read()
    errs = scan_source_ast(src, filename=here)
    require(len(errs) == 0, "AST hygiene self-audit passed cleanly: " + "; ".join(errs))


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


FORBIDDEN_URL_CHARS = set('<>"{}|\\^`[]')
ASCII_HEX_CHARS = set("0123456789abcdefABCDEF")


def _is_ascii_alnum_dash(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or (ch == "-")


def _is_ascii_alpha(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def is_valid_https_url(url: object) -> bool:
    """Strict RFC-1123 ASCII HTTPS URL validator immune to DoS ports and control chars."""
    if type(url) is not str:
        return False
    if len(url) == 0 or not url.isascii():
        return False
    if url.count("#") > 1:
        return False
    for idx, ch in enumerate(url):
        oc = ord(ch)
        if oc <= 32 or oc >= 127:
            return False
        if ch in FORBIDDEN_URL_CHARS:
            return False
        if ch == "%":
            if idx + 2 >= len(url):
                return False
            if url[idx + 1] not in ASCII_HEX_CHARS or url[idx + 2] not in ASCII_HEX_CHARS:
                return False
    if not url.startswith("https://"):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme != "https":
        return False
    netloc = parts.netloc
    if len(netloc) == 0 or "@" in netloc:
        return False
    if parts.username is not None or parts.password is not None:
        return False
    if netloc.count(":") > 1:
        return False
    if ":" in netloc:
        raw_host, port_str = netloc.split(":", 1)
        if not (1 <= len(port_str) <= 5):
            return False
        for pch in port_str:
            if not ("0" <= pch <= "9"):
                return False
        port_val = int(port_str)
        if not (1 <= port_val <= 65535):
            return False
    else:
        raw_host = netloc

    if len(raw_host) == 0 or len(raw_host) > 253:
        return False
    if parts.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for lbl in labels:
        if not (1 <= len(lbl) <= 63):
            return False
        if lbl[0] == "-" or lbl[-1] == "-":
            return False
        for lch in lbl:
            if not _is_ascii_alnum_dash(lch):
                return False
    tld = labels[-1]
    if len(tld) < 2 or not any(_is_ascii_alpha(c) for c in tld):
        return False
    return True


def is_valid_iso_date(val: object) -> bool:
    """Pure-ASCII Gregorian leap-year YYYY-MM-DD date validator."""
    if type(val) is not str or len(val) != 10 or not val.isascii():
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
    """Recursively check for any 'quote' dict key at arbitrary nesting depth."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "quote":
                return True
            if has_forbidden_quote_key(v):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if has_forbidden_quote_key(item):
                return True
    return False


EXPECTED_THEOREM_KEYS = {
    "Theorem_1_exact_finite_sum_phase_boundary_rmsprop_adam",
    "Theorem_2_exact_adamw_vs_adaml2_fixed_point_and_stability_phase_diagram",
    "Theorem_3_exact_pep_ldlt_certificates_and_momentum_overshoot_ceilings",
    "Theorem_4_exact_local_and_scale_invariant_period2_bifurcations",
    "Theorem_5_exact_multiway_bidirectional_separations",
}


def _normalize_rfc3986_comp(comp: str) -> str:
    out: list[str] = []
    i = 0
    n = len(comp)
    while i < n:
        ch = comp[i]
        if ch == "%" and i + 2 < n:
            hx = comp[i + 1 : i + 3].upper()
            c = chr(int(hx, 16))
            if ("a" <= c <= "z") or ("A" <= c <= "Z") or ("0" <= c <= "9") or (c in "-._~"):
                out.append(c)
            else:
                out.append("%" + hx)
            i += 3
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def normalize_https_url(url: str) -> str:
    parts = urlsplit(url)
    netloc = parts.netloc
    if ":" in netloc:
        raw_host, port_str = netloc.split(":", 1)
        port_val = int(port_str)
        norm_netloc = raw_host.lower() if port_val == 443 else raw_host.lower() + ":" + str(port_val)
    else:
        norm_netloc = netloc.lower()
    raw_path = parts.path if len(parts.path) > 0 else "/"
    norm = "https://" + norm_netloc + _normalize_rfc3986_comp(raw_path)
    if len(parts.query) > 0:
        norm = norm + "?" + _normalize_rfc3986_comp(parts.query)
    if len(parts.fragment) > 0:
        norm = norm + "#" + _normalize_rfc3986_comp(parts.fragment)
    return norm


def is_valid_doi(val: object) -> bool:
    if type(val) is not str or not val.startswith("10."):
        return False
    slash = val.find("/")
    if slash < 0:
        return False
    reg = val[3:slash]
    suf = val[slash + 1 :]
    if len(reg) < 4 or not all("0" <= c <= "9" for c in reg):
        return False
    if len(suf) < 1:
        return False
    for ch in suf:
        if ord(ch) <= 32 or ord(ch) >= 127:
            return False
    return True


def is_valid_arxiv_id(val: object) -> bool:
    if type(val) is not str:
        return False
    if "v" in val:
        parts = val.split("v")
        if len(parts) != 2:
            return False
        base, ver = parts[0], parts[1]
        if len(ver) < 1 or ver[0] == "0" or not all("0" <= c <= "9" for c in ver):
            return False
    else:
        base = val
    dots = base.split(".")
    if len(dots) != 2:
        return False
    yymm, seq = dots[0], dots[1]
    if len(yymm) != 4 or not all("0" <= c <= "9" for c in yymm):
        return False
    yy = int(yymm[0:2])
    mm = int(yymm[2:4])
    if not (1 <= mm <= 12):
        return False
    # Enforce modern arXiv numbering eras: 0704-1412 use 4 digits; 1501+ use 5 digits
    if yy < 7 or (yy == 7 and mm < 4):
        return False
    if not all("0" <= c <= "9" for c in seq):
        return False
    expected_len = 4 if yy <= 14 else 5
    if len(seq) != expected_len:
        return False
    return int(seq) >= 1


def _arxiv_base_id(aid: str) -> str:
    return aid.split("v", 1)[0]


def _url_matches_arxiv_id(norm_url: str, aid: str) -> bool:
    parts = urlsplit(norm_url)
    if parts.hostname != "arxiv.org":
        return True
    path = parts.path
    if not path.startswith("/abs/"):
        return True
    target = path[5:]
    base_aid = _arxiv_base_id(aid)
    return target == base_aid or target == aid


EXPECTED_ROOT_KEYS = {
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

ALLOWED_PED_KEYS = {
    "arxiv_id",
    "doi",
    "url",
    "venue_tier",
    "verified_date",
    "crossref_cited_by_count",
    "opencitations_cited_by_count",
}

ALLOWED_PS_KEYS = {
    "authors",
    "title",
    "venue",
    "year",
    "doi",
    "arxiv_id",
    "url",
    "crossref_cited_by_count",
    "target_claim",
}

EXPECTED_EV_KEYS = {"id", "venue", "url", "summary", "notes"}
EXPECTED_TN_KEYS = {"classification", "rationale"}


def validate_prior_art_schema(data: object) -> tuple[bool, str]:
    """Fail-closed schema validator for prior-art.json with strict pre-type and cross-field checks."""
    if not isinstance(data, dict):
        return (False, "prior-art.json top-level must be object")
    if has_forbidden_quote_key(data):
        return (False, "Forbidden 'quote' key detected at some nesting depth")
    if set(data.keys()) != EXPECTED_ROOT_KEYS:
        return (False, "Exact top-level key set required")

    if data["schema_version"] != "step0-prior-art-v2":
        return (False, "schema_version must be step0-prior-art-v2")
    if data["problem_id"] != "adam_adamw_rmsprop_exact_frontiers":
        return (False, "Matching problem_id required")
    if type(data["problem"]) is not str or len(data["problem"].strip()) < 30:
        return (False, "Non-empty problem description required")

    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    verdict = data["verdict"]
    if type(verdict) is not str or verdict not in valid_cls:
        return (False, "verdict must be str in NOVEL/PARTIAL_OVERLAP/OVERLAPPED")
    if type(data["exact_match"]) is not bool:
        return (False, "exact_match must be strict bool")
    if not is_valid_iso_date(data["step0_sweep_date"]):
        return (False, "step0_sweep_date must be YYYY-MM-DD")
    if data["angles_completed"] != ["A", "B", "C", "D", "E"]:
        return (False, "All 5 angles A-E required")
    if type(data["no_exact_duplicate_found_in_searched_sources"]) is not bool:
        return (False, "no_exact_duplicate_found_in_searched_sources must be strict bool")
    if data["exact_match"] != (verdict == "OVERLAPPED"):
        return (False, "exact_match must agree with verdict == OVERLAPPED")
    if data["no_exact_duplicate_found_in_searched_sources"] != (not data["exact_match"]):
        return (False, "no_exact_duplicate_found_in_searched_sources must equal not exact_match")

    ped = data["pedigree_verification"]
    if not isinstance(ped, dict) or len(ped) < 8:
        return (False, "pedigree_verification must be dict with >= 8 anchors")
    seen_ped_urls: set[str] = set()
    for pk, pv in ped.items():
        if type(pk) is not str or len(pk.strip()) == 0 or not isinstance(pv, dict) or len(pv) == 0:
            return (False, "pedigree_verification entries must be non-empty dicts")
        if not set(pv.keys()).issubset(ALLOWED_PED_KEYS):
            return (False, "Unexpected key in pedigree_verification: " + pk)
        vt = pv.get("venue_tier")
        vd = pv.get("verified_date")
        if type(vt) is not str or len(vt.strip()) < 5:
            return (False, "pedigree_verification missing venue_tier: " + pk)
        if not is_valid_iso_date(vd):
            return (False, "pedigree_verification invalid verified_date: " + pk)
        if not any(f in pv for f in ("doi", "arxiv_id", "url")):
            return (False, "pedigree_verification missing verifiable anchor (doi/arxiv_id/url): " + pk)
        if "doi" in pv and not is_valid_doi(pv["doi"]):
            return (False, "pedigree_verification invalid doi: " + pk)
        if "arxiv_id" in pv and not is_valid_arxiv_id(pv["arxiv_id"]):
            return (False, "pedigree_verification invalid arxiv_id: " + pk)
        if "url" in pv:
            if not is_valid_https_url(pv["url"]):
                return (False, "pedigree_verification invalid url: " + pk)
            nu = normalize_https_url(pv["url"])
            if nu in seen_ped_urls:
                return (False, "Duplicate pedigree_verification url: " + pk)
            seen_ped_urls.add(nu)
            if "arxiv_id" in pv and not _url_matches_arxiv_id(nu, pv["arxiv_id"]):
                return (False, "Mismatched arxiv_id and url in pedigree_verification: " + pk)
        for cf in ("crossref_cited_by_count", "opencitations_cited_by_count"):
            if cf in pv and (type(pv[cf]) is not int or pv[cf] < 0):
                return (False, "pedigree_verification invalid citation count " + cf + ": " + pk)

    ps = data["primary_sources"]
    if not isinstance(ps, list) or len(ps) < 15:
        return (False, "At least 15 primary_sources required")
    seen_ps_keys: set[tuple[str, int]] = set()
    for idx, src in enumerate(ps):
        if not isinstance(src, dict):
            return (False, f"primary_sources[{idx}] must be dict")
        if not set(src.keys()).issubset(ALLOWED_PS_KEYS):
            return (False, f"primary_sources[{idx}] unexpected key")
        auth = src.get("authors")
        if not isinstance(auth, list) or len(auth) == 0:
            return (False, f"primary_sources[{idx}] authors must be non-empty list")
        for a in auth:
            if type(a) is not str or len(a.strip()) == 0:
                return (False, f"primary_sources[{idx}] author names must be non-empty str")
        for field in ("title", "venue", "target_claim"):
            v = src.get(field)
            if type(v) is not str or len(v.strip()) == 0:
                return (False, f"primary_sources[{idx}] missing str field: " + field)
        yr = src.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return (False, f"primary_sources[{idx}] year must be strict int in 1900..2100")
        ps_sig = (src["title"].strip().lower(), yr)
        if ps_sig in seen_ps_keys:
            return (False, f"Duplicate primary_sources entry at index {idx}")
        seen_ps_keys.add(ps_sig)
        if not any(f in src for f in ("doi", "arxiv_id", "url")):
            return (False, f"primary_sources[{idx}] missing verifiable anchor (doi/arxiv_id/url)")
        if "doi" in src and not is_valid_doi(src["doi"]):
            return (False, f"primary_sources[{idx}] invalid doi")
        if "arxiv_id" in src and not is_valid_arxiv_id(src["arxiv_id"]):
            return (False, f"primary_sources[{idx}] invalid arxiv_id")
        if "url" in src:
            if not is_valid_https_url(src["url"]):
                return (False, f"primary_sources[{idx}] invalid url")
            nu = normalize_https_url(src["url"])
            if "arxiv_id" in src and not _url_matches_arxiv_id(nu, src["arxiv_id"]):
                return (False, f"primary_sources[{idx}] mismatched arxiv_id and url")
        if "crossref_cited_by_count" in src:
            cc = src["crossref_cited_by_count"]
            if type(cc) is not int or cc < 0:
                return (False, f"primary_sources[{idx}] invalid crossref_cited_by_count")

    ss = data["searched_sources"]
    if not isinstance(ss, list) or len(ss) < 5:
        return (False, "At least 5 searched_sources required")
    for s_item in ss:
        if type(s_item) is not str or len(s_item.strip()) <= 20:
            return (False, "searched_sources entries must be non-empty str")

    ev = data["evidence"]
    if not isinstance(ev, list) or len(ev) < 15:
        return (False, "At least 15 evidence entries required")
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ids: set[str] = set()
    seen_ev_urls: set[str] = set()
    seen_venues: set[str] = set()
    for rec in ev:
        if not isinstance(rec, dict) or set(rec.keys()) != EXPECTED_EV_KEYS:
            return (False, "evidence entries must be dicts with exact schema keys")
        eid = rec.get("id")
        if type(eid) is not str or len(eid.strip()) == 0:
            return (False, "evidence entry missing str id")
        if eid in seen_ids:
            return (False, "Duplicate evidence id: " + eid)
        seen_ids.add(eid)
        ven = rec.get("venue")
        if type(ven) is not str or ven not in valid_venues:
            return (False, "Invalid evidence venue for " + eid)
        seen_venues.add(ven)
        if not is_valid_https_url(rec.get("url")):
            return (False, "Invalid HTTPS URL for " + eid)
        ev_nu = normalize_https_url(rec["url"])
        if ev_nu in seen_ev_urls:
            return (False, "Duplicate normalized evidence URL: " + ev_nu)
        seen_ev_urls.add(ev_nu)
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
    thm_classes: set[str] = set()
    for tk, tv in novelty.items():
        if not isinstance(tv, dict) or set(tv.keys()) != EXPECTED_TN_KEYS:
            return (False, "theorem_novelty value must have exact keys for " + tk)
        cls_val = tv.get("classification")
        rat_val = tv.get("rationale")
        if type(cls_val) is not str or cls_val not in valid_cls:
            return (False, "Invalid classification for " + tk)
        thm_classes.add(cls_val)
        if type(rat_val) is not str or len(rat_val.strip()) < 40:
            return (False, "Short/missing rationale for " + tk)
    if verdict == "OVERLAPPED" and "OVERLAPPED" not in thm_classes:
        return (False, "OVERLAPPED root verdict requires an OVERLAPPED theorem")
    if verdict == "NOVEL" and thm_classes != {"NOVEL"}:
        return (False, "NOVEL root verdict requires all theorems NOVEL")
    if verdict == "PARTIAL_OVERLAP" and ("OVERLAPPED" in thm_classes or "PARTIAL_OVERLAP" not in thm_classes):
        return (False, "PARTIAL_OVERLAP root verdict inconsistent with theorem classifications")

    gaps = data["unresolved_gaps"]
    if not isinstance(gaps, list) or len(gaps) < 1:
        return (False, "Non-empty unresolved_gaps list required")
    for g_item in gaps:
        if type(g_item) is not str or len(g_item.strip()) <= 15:
            return (False, "unresolved_gaps entries must be non-empty str")

    caveat = data["recall_caveat"]
    if type(caveat) is not str or len(caveat.strip()) < 30:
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
    require(ok_schema, "prior-art.json strict schema validation: " + reason)
    pa_dict = data if isinstance(data, dict) else {}
    ev = pa_dict["evidence"]
    require(isinstance(ev, list) and len(ev) >= 18, "At least 18 evidence records verified")
    for rec in ev:
        require(type(rec["venue"]) is str and rec["venue"] in {"A", "B", "C", "D", "E"}, "Valid venue: " + rec["id"])
        require(not has_forbidden_quote_key(rec), "No quote key in " + rec["id"])
    return pa_dict


# ============================================================================
# Section 1: Theorem 1 — Exact (beta_1, beta_2, n) Finite-Sum Phase Boundary
# ============================================================================

def thm1_q3_sign(b: Fraction, r: Fraction) -> int:
    """Exact sign in {-1, 0, +1} of S(0, b, 3, r) via rational polynomial Q_3(b, r)."""
    den = F(1) + b + b * b
    V0 = den + (r * r - F(1))
    V1 = den + (r * r - F(1)) * b
    V2 = den + (r * r - F(1)) * b * b
    lhs = r * r * V1 * V2 - V0 * (V1 + V2)
    poly = lhs * lhs - F(4) * V0 * V0 * V1 * V2
    if lhs > F(0) and poly > F(0):
        return 1
    if lhs > F(0) and poly == F(0):
        return 0
    return -1


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_finite_sum_phase_boundary")

    # 1. Periodic orbit exact recurrence check across (n, a, b, r)
    for n in (2, 3, 4, 5):
        for a, b, r in [(F(0), F(1, 2), F(n)), (F(1, 3), F(3, 4), F(n + 1)), (F(4, 5), F(9, 10), F(n, 1) + F(1, 2))]:
            an = pow_int_f(a, n)
            bn = pow_int_f(b, n)
            ms = [F(-1) + (r + F(1)) * div_f((F(1) - a) * pow_int_f(a, j), F(1) - an) for j in range(n)]
            vs = [F(1) + (r * r - F(1)) * div_f((F(1) - b) * pow_int_f(b, j), F(1) - bn) for j in range(n)]
            gs = [r] + [F(-1) for _ in range(n - 1)]
            for j in range(n):
                prev = (j - 1) % n
                require(ms[j] == a * ms[prev] + (F(1) - a) * gs[j], "Thm 1 periodic m_j recurrence")
                require(vs[j] == b * vs[prev] + (F(1) - b) * gs[j] * gs[j], "Thm 1 periodic v_j recurrence")
            require(sum(ms, F(0)) == r - F(n - 1), "Thm 1 sum(m_j) == r - (n - 1)")

    # 1(a).1 Exact n=2 factorization: (r-a)^2 (b r^2 + 1) - (1 - a r)^2 (r^2 + b) == (r^2 - 1)[b(r^2 - 2ar + 1) + a(2r - a(r^2+1))]
    for r in (F(3, 2), F(2), F(5), F(10)):
        for a in (F(0), F(1, 10), F(1, 4), F(1, 2), F(4, 5)):
            for b in (F(0), F(1, 4), F(1, 2), F(9, 10)):
                lhs = sq_f(r - a) * (b * r * r + F(1)) - sq_f(F(1) - a * r) * (r * r + b)
                rhs = (r * r - F(1)) * (b * (r * r - F(2) * a * r + F(1)) + a * (F(2) * r - a * (r * r + F(1))))
                require(lhs == rhs, "Thm 1(a) exact n=2 polynomial factorization")
                if a * r < F(1) and (a > F(0) or b > F(0)):
                    require(lhs > F(0), "Thm 1(a) n=2 strict positivity for (a,b) != (0,0)")
                if a == F(0) and b == F(0):
                    require(lhs == F(0), "Thm 1(a) n=2 SignGD exact stall at (0,0)")

    # 1(a).2 Exact n >= 3 Chebyshev-sum identity and strict negativity at r = n - 1
    for n in (3, 4, 5, 6):
        r_bd = F(n - 1)
        for a, b in [(F(0), F(0)), (F(0), F(1, 2)), (F(1, 2), F(3, 4)), (F(9, 10), F(99, 100))]:
            an = pow_int_f(a, n)
            bn = pow_int_f(b, n)
            ms = [F(-1) + (r_bd + F(1)) * div_f((F(1) - a) * pow_int_f(a, j), F(1) - an) for j in range(n)]
            vs = [F(1) + (r_bd * r_bd - F(1)) * div_f((F(1) - b) * pow_int_f(b, j), F(1) - bn) for j in range(n)]
            require(sum(ms, F(0)) == F(0), "Thm 1(a) boundary sum(m_j) == 0")
            # Interval-bracketed w_j = 1 / sqrt(v_j)
            ws = [IV(F(1)).div(IV(v).sqrt(80)) for v in vs]
            cheb = IV(F(0))
            direct = IV(F(0))
            for i in range(n):
                direct = direct + IV(ms[i]) * ws[i]
                for j in range(n):
                    cheb = cheb + IV(ms[i] - ms[j]) * (ws[i] - ws[j])
            cheb = cheb * IV(div_f(F(1), F(2 * n)))
            require(direct.hi < F(0) and cheb.hi < F(0), f"Thm 1(a) n={n} Chebyshev strict negativity")
            # Check monotonicity m_0 > m_1 >= ... >= m_{n-1} and v_0 > v_1 >= ... >= v_{n-1}
            require(ms[0] > ms[1] and vs[0] > vs[1], "Thm 1(a) strict drop from j=0 to j=1")
            for j in range(1, n - 1):
                require(ms[j] >= ms[j + 1] and vs[j] >= vs[j + 1], "Thm 1(a) monotone non-increasing sequence")

    # 1(b).1 Exact n=3 RMSProp algebraic boundary Q_3(b, r) = 0 and rational brackets
    require(thm1_q3_sign(F(0), F(3)) == -1, "Thm 1(b) n=3 r=3 b=0 diverges")
    require(thm1_q3_sign(F(9, 20), F(3)) == -1, "Thm 1(b) n=3 r=3 b=9/20 diverges")
    require(thm1_q3_sign(F(4723, 10000), F(3)) == -1, "Thm 1(b) n=3 r=3 b=4723/10000 < b_crit")
    require(thm1_q3_sign(F(1181, 2500), F(3)) == 1, "Thm 1(b) n=3 r=3 b=1181/2500 > b_crit")
    require(thm1_q3_sign(F(1, 2), F(3)) == 1, "Thm 1(b) n=3 r=3 b=1/2 converges")
    # Also bracket b_crit at r=4 and r=5
    require(thm1_q3_sign(F(317, 1000), F(4)) == -1 and thm1_q3_sign(F(318, 1000), F(4)) == 1, "Thm 1(b) r=4 bracket")
    require(thm1_q3_sign(F(236, 1000), F(5)) == -1 and thm1_q3_sign(F(237, 1000), F(5)) == 1, "Thm 1(b) r=5 bracket")

    # 1(b).2 Exact QQuad beta_{1,safe}(3, r) at beta_2 = 0
    # At r = 3: 5*(a^2 + a) - 3 = 0 => a_safe = (-5 + sqrt(85))/10 in Q(sqrt(85))
    a_safe_3 = QQuad(F(-1, 2), F(1, 10), F(85))
    poly_3 = a_safe_3 * a_safe_3 * F(5) + a_safe_3 * F(5) - F(3)
    require(poly_3 == F(0), "Thm 1(b) QQuad exact root beta_{1,safe}(3,3) = (-5+sqrt(85))/10")
    require(a_safe_3 > F(21, 50) and a_safe_3 < F(11, 25), "Thm 1(b) beta_{1,safe}(3,3) in (21/50, 11/25)")
    # Verify exact general formula S(a, 0, 3, r) == ((r^2 - r - 1)(a^2 + a) - r) / (r(1 + a + a^2))
    for r in (F(5, 2), F(3), F(4), F(7)):
        for a in (F(0), F(1, 5), F(2, 5), F(3, 5)):
            m0 = F(-1) + div_f(r + F(1), F(1) + a + a * a)
            m1 = F(-1) + div_f((r + F(1)) * a, F(1) + a + a * a)
            m2 = F(-1) + div_f((r + F(1)) * a * a, F(1) + a + a * a)
            s_direct = div_f(m0, r) + m1 + m2
            s_closed = div_f((r * r - r - F(1)) * (a * a + a) - r, r * (F(1) + a + a * a))
            require(s_direct == s_closed, "Thm 1(b) exact S(a, 0, 3, r) formula")

    # 1(b).3 Universal all-beta_2 momentum-safe region beta_1 >= 1/(r - 1)
    for r in (F(5, 2), F(3), F(4), F(6)):
        a_thresh = div_f(F(1), r - F(1))
        for a in (a_thresh, div_f(a_thresh + F(1), F(2))):
            m0 = F(-1) + div_f(r + F(1), F(1) + a + a * a)
            m1 = F(-1) + div_f((r + F(1)) * a, F(1) + a + a * a)
            m2 = F(-1) + div_f((r + F(1)) * a * a, F(1) + a + a * a)
            require(m1 > F(0), "Thm 1(b)(3) m_1 > 0 for beta_1 >= 1/(r-1)")
            lhs_comb = div_f(m0, r) + m2
            rhs_comb = div_f((r + F(1)) * a * ((r - F(1)) * a - F(1)), r * (F(1) + a + a * a))
            require(lhs_comb == rhs_comb and lhs_comb >= F(0), "Thm 1(b)(3) exact m_0/r + m_2 >= 0 identity")
            for b in (F(0), F(1, 100), F(1, 4), F(3, 4), F(99, 100)):
                den_b = F(1) + b + b * b
                v0 = F(1) + div_f(r * r - F(1), den_b)
                v1 = F(1) + div_f((r * r - F(1)) * b, den_b)
                v2 = F(1) + div_f((r * r - F(1)) * b * b, den_b)
                s_iv = IV(m0).div(IV(v0).sqrt(80)) + IV(m1).div(IV(v1).sqrt(80)) + IV(m2).div(IV(v2).sqrt(80))
                require(s_iv.lo > F(0), "Thm 1(b)(3) strict positivity across all beta_2")

    # Verify non-monotonicity subtlety at r = 11/5 near beta_{1,safe}(3, 11/5):
    # At r = 11/5: A = r^2 - r - 1 = 121/25 - 55/25 - 25/25 = 41/25.
    # Choose rational a = 762/1000 slightly above a_safe (so S(a, 0) > 0), check S(a, 1/100) < 0!
    r_nm = F(11, 5)
    a_nm = F(76154, 100000)
    m0_nm = F(-1) + div_f(r_nm + F(1), F(1) + a_nm + a_nm * a_nm)
    m1_nm = F(-1) + div_f((r_nm + F(1)) * a_nm, F(1) + a_nm + a_nm * a_nm)
    m2_nm = F(-1) + div_f((r_nm + F(1)) * a_nm * a_nm, F(1) + a_nm + a_nm * a_nm)
    require(div_f(m0_nm, r_nm) + m1_nm + m2_nm > F(0), "Thm 1(b) r=11/5 S(a_nm, 0) > 0")
    b_nm = F(1, 100)
    den_nm = F(1) + b_nm + b_nm * b_nm
    s_nm_iv = (
        IV(m0_nm).div(IV(F(1) + div_f(r_nm * r_nm - F(1), den_nm)).sqrt(90))
        + IV(m1_nm).div(IV(F(1) + div_f((r_nm * r_nm - F(1)) * b_nm, den_nm)).sqrt(90))
        + IV(m2_nm).div(IV(F(1) + div_f((r_nm * r_nm - F(1)) * b_nm * b_nm, den_nm)).sqrt(90))
    )
    require(s_nm_iv.hi < F(0), "Thm 1(b) certified non-monotonicity dip S(a_nm, 1/100) < 0")

    # 1(c) General-n sufficient and necessary rational bounds for RMSProp
    for n, r in [(3, F(3)), (4, F(4)), (5, F(5)), (6, F(7))]:
        # Sufficient: b^{n-1} >= (n-1)^2 / r^2
        b_hi = F(9, 10)
        if pow_int_f(b_hi, n - 1) >= div_f(F((n - 1) * (n - 1)), r * r):
            bn = pow_int_f(b_hi, n)
            vs = [F(1) + (r * r - F(1)) * div_f((F(1) - b_hi) * pow_int_f(b_hi, j), F(1) - bn) for j in range(n)]
            require(div_f(vs[0], vs[n - 1]) < div_f(r * r, F((n - 1) * (n - 1))), "Thm 1(c) v_max/v_min < r^2/(n-1)^2")
            s_iv = IV(r).div(IV(vs[0]).sqrt(80))
            for j in range(1, n):
                s_iv = s_iv - IV(F(1)).div(IV(vs[j]).sqrt(80))
            require(s_iv.lo > F(0), "Thm 1(c) general-n sufficient condition certifies S > 0")
        # Necessary (guaranteed divergence): b_lo = 1/10
        b_lo = F(1, 10)
        bn = pow_int_f(b_lo, n)
        vs = [F(1) + (r * r - F(1)) * div_f((F(1) - b_lo) * pow_int_f(b_lo, j), F(1) - bn) for j in range(n)]
        lhs_nec = (r * r - F((n - 1) * (n - 1))) * (F(1) - bn)
        rhs_nec = (r * r - F(1)) * (F(1) - b_lo) * (F((n - 1) * (n - 1)) - r * r * b_lo)
        require(lhs_nec <= rhs_nec, "Thm 1(c) algebraic divergence inequality holds at b=1/10")
        s_iv2 = IV(r).div(IV(vs[0]).sqrt(80))
        for j in range(1, n):
            s_iv2 = s_iv2 - IV(F(1)).div(IV(vs[j]).sqrt(80))
        require(s_iv2.hi < F(0), "Thm 1(c) general-n divergence condition certifies S < 0")

    # 1(d) Smooth kappa=1 quadratic finite-sum wrong-sign equilibrium in (3/10, 1/3)
    # F(x) = (1/3)[(1/2)(x+3)^2 + (x-1)^2] = (1/2)x^2 + (1/3)x + 11/6, x* = -1/3
    for xq in (F(-1, 3), F(0), F(3, 10), F(1, 3)):
        f_sum = div_f(div_f(sq_f(xq + F(3)), F(2)) + sq_f(xq - F(1)), F(3))
        f_closed = div_f(sq_f(xq), F(2)) + div_f(xq, F(3)) + F(11, 6)
        require(f_sum == f_closed, "Thm 1(d) exact kappa=1 quadratic identity")
    r_at_0 = div_f(F(3), F(1))
    r_at_lo = div_f(F(3, 10) + F(3), F(1) - F(3, 10))
    r_at_hi = div_f(F(1, 3) + F(3), F(1) - F(1, 3))
    require(r_at_lo == F(33, 7) and r_at_hi == F(5), "Thm 1(d) exact contrast ratios at 3/10 and 1/3")
    require(thm1_q3_sign(F(1, 4), r_at_0) == -1, "Thm 1(d) positive drift at x=0")
    require(thm1_q3_sign(F(1, 4), r_at_lo) == -1, "Thm 1(d) positive drift at x=3/10")
    require(thm1_q3_sign(F(1, 4), r_at_hi) == 1, "Thm 1(d) negative drift at x=1/3 -> x_eq in (3/10, 1/3)")
    require(F(3, 10) - F(-1, 3) == F(19, 30), "Thm 1(d) exact bias lower bound 19/30")
    # Direct outward-rounded interval simulation of cyclic RMSProp at eta = 1/100 from x_0 = x* = -1/3
    x_q_iv = IV(F(-1, 3))
    v_q_iv = IV(F(1))
    for _ep in range(350):
        for shift in (F(3), F(-1), F(-1)):
            g_q = x_q_iv + IV(shift)
            v_q_iv = (IV(F(1, 4)) * v_q_iv + IV(F(3, 4)) * g_q.sq()).tighten_bits(110)
            x_q_iv = (x_q_iv - (IV(F(1, 100)) * g_q).div(v_q_iv.sqrt(90))).tighten_bits(110)
    require(x_q_iv.lo > F(3, 10) and x_q_iv.hi < F(1, 3), "Thm 1(d) cyclic RMSProp at eta=1/100 drifts from x*=-1/3 into (3/10, 1/3)")


# ============================================================================
# Section 2: Theorem 2 — Exact AdamW vs Adam-L2 Phase Diagram
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_adamw_vs_adaml2")

    # 2(a) Exact AdamW fixed point x_i^W(eps) and log-barrier gradient identity (both rational-square and QQuad discriminants)
    test_cases = [
        (F(1), F(1), F(1), F(1, 2)),      # rational-square discriminant disc=9/4 -> exact x_w = 1/2!
        (F(4), F(2), F(1, 4), F(1, 10)),
        (F(10), F(1), F(1, 2), F(1, 100)),
        (F(3), F(5), F(1), F(1, 2)),
        (F(100), F(3), F(1, 2), F(1, 5)),
    ]
    for h, c, lam, eps in test_cases:
        inv_lam = div_f(F(1), lam)
        B = c + inv_lam + div_f(eps, h)
        C_const = div_f(c, lam)
        disc1 = B * B - F(4) * C_const
        disc2 = sq_f(c - inv_lam + div_f(eps, h)) + div_f(F(4) * eps, lam * h)
        require(disc1 == disc2 and disc1 > F(0), "Thm 2(a) exact discriminant identity")
        rn = isqrt_int(disc1.numerator)
        rd = isqrt_int(disc1.denominator)
        upper = c if c < inv_lam else inv_lam
        if rn * rn == disc1.numerator and rd * rd == disc1.denominator:
            sq_disc = F(rn, rd)
            x_w_q = div_f(B - sq_disc, F(2))
            if (h, c, lam, eps) == (F(1), F(1), F(1), F(1, 2)):
                require(disc1 == F(9, 4) and x_w_q == F(1, 2), "Thm 2(a) exact rational-discriminant case x_w = 1/2")
            require(x_w_q * x_w_q - x_w_q * B + C_const == F(0), "Thm 2(a) rational exact quadratic root")
            require(x_w_q > F(0) and x_w_q < upper, "Thm 2(a) rational fixed point in (0, min(c, 1/lam))")
            s_star_q = (c - x_w_q) * h
            require(s_star_q > F(0), "Thm 2(a) rational |g*| > 0")
            require((x_w_q * lam) * (s_star_q + eps) == s_star_q, "Thm 2(a) rational exact AdamW fixed-point balance")
            denom_bar_q = F(1) - x_w_q * lam
            require(denom_bar_q > F(0), "Thm 2(a) rational 1 - lam*x_w > 0")
            require((x_w_q - c) * h * denom_bar_q + x_w_q * (eps * lam) == F(0), "Thm 2(a) rational log-barrier stationarity")
            require(div_f(eps, s_star_q + eps) == denom_bar_q, "Thm 2(a) rational theta == 1 - lam*x_w")
        else:
            x_w = QQuad(div_f(B, F(2)), F(-1, 2), disc1)
            q_val = x_w * x_w - x_w * B + C_const
            require(q_val == F(0), "Thm 2(a) QQuad exact quadratic root")
            require(x_w > F(0) and x_w < upper, "Thm 2(a) unique fixed point in (0, min(c, 1/lam))")
            s_star = (QQuad(c, F(0), disc1) - x_w) * h
            require(s_star > F(0), "Thm 2(a) |g*| > 0")
            lhs_fp = (x_w * lam) * (s_star + eps)
            require(lhs_fp == s_star, "Thm 2(a) exact AdamW fixed-point balance")
            denom_bar = QQuad(F(1), F(0), disc1) - x_w * lam
            require(denom_bar > F(0), "Thm 2(a) 1 - lam*x_w > 0")
            stat_num = (x_w - c) * h * denom_bar + x_w * (eps * lam)
            require(stat_num == F(0), "Thm 2(a) exact log-barrier potential stationarity")
            theta_lhs = QQuad(eps, F(0), disc1).div(s_star + eps)
            require(theta_lhs == denom_bar, "Thm 2(a) exact theta == 1 - lam*x_w")

    # 2(b) Exact 3x3 Jacobian characteristic polynomial det(zI - J_W) == P_W(z) over Q
    for alpha, b1, b2, gamma, theta in [
        (F(9, 10), F(1, 2), F(9, 10), F(2), F(1, 5)),
        (F(3, 4), F(0), F(3, 4), F(3, 2), F(1, 4)),
        (F(4, 5), F(4, 5), F(1, 2), F(5), F(3, 10)),
        (F(99, 100), F(9, 10), F(999, 1000), F(50), F(1, 100)),
    ]:
        # Scaled Jacobian J_W in coordinates (dx, m_tilde, v_tilde):
        # m_tilde' = b1*m_tilde + (1-b1)*dx
        # v_tilde' = b2*v_tilde + (1-b2)*dx
        # dx' = alpha*dx - gamma*(b1*m_tilde + (1-b1)*dx) + gamma*(1-theta)*(b2*v_tilde + (1-b2)*dx)
        j00 = alpha - gamma * (F(1) - b1) + gamma * (F(1) - theta) * (F(1) - b2)
        j01 = -gamma * b1
        j02 = gamma * (F(1) - theta) * b2
        J_W = [
            [j00, j01, j02],
            [F(1) - b1, b1, F(0)],
            [F(1) - b2, F(0), b2],
        ]
        for z in (F(-2), F(-1), F(0), F(1, 2), F(1), F(2)):
            zI_J = [
                [(z if i == j else F(0)) - J_W[i][j] for j in range(3)]
                for i in range(3)
            ]
            d_val = det3_f(zI_J)
            p_val = (z - alpha) * (z - b1) * (z - b2) + gamma * z * (
                (F(1) - b1) * (z - b2) - (F(1) - theta) * (F(1) - b2) * (z - b1)
            )
            require(d_val == p_val, "Thm 2(b) exact det(zI - J_W) == P_W(z)")
        # Verify P_W(1) and P_W(0) and -P_W(-1) identities
        c2 = -(alpha + b1 + b2) + gamma * ((F(1) - b1) - (F(1) - theta) * (F(1) - b2))
        c1 = (alpha * b1 + alpha * b2 + b1 * b2) + gamma * ((F(1) - theta) * (F(1) - b2) * b1 - (F(1) - b1) * b2)
        c0 = -alpha * b1 * b2
        p1 = F(1) + c2 + c1 + c0
        pm1 = F(1) - c2 + c1 - c0
        require(p1 == (F(1) - b1) * (F(1) - b2) * (F(1) - alpha + gamma * theta) and p1 > F(0), "Thm 2(b) P_W(1) > 0")
        require(pm1 == (F(1) + alpha) * (F(1) + b1) * (F(1) + b2) - gamma * ((F(1) - b1) * (F(1) + b2) - (F(1) - theta) * (F(1) - b2) * (F(1) + b1)), "Thm 2(b) -P_W(-1) identity")
        require(abs_f(c0) < F(1), "Thm 2(b) |a_0| < 1")

    # 2(c) Exact RMSPropW (b1=0) single-inequality stability law and gamma_const - gamma_flip > 0 gap
    for alpha in (F(1, 2), F(9, 10), F(99, 100)):
        for b2 in (F(1, 10), F(1, 2), F(9, 10)):
            for theta in (F(1, 100), F(1, 4), F(1, 2), F(1)):
                g_flip = div_f((F(1) + alpha) * (F(1) + b2), F(2) * b2 + theta * (F(1) - b2))
                g_const = alpha + div_f(F(1), b2)
                gap_lb = div_f((F(1) - alpha) * (F(1) - b2), F(2) * b2)
                require(g_const - g_flip >= gap_lb and gap_lb > F(0), "Thm 2(c) exact gamma_const - gamma_flip gap")
                # Check quadratic Jury at gamma = (1 - 1/100)*g_flip (stable) vs (1 + 1/100)*g_flip (unstable)
                for scale_num, expect_stable in [(F(99, 100), True), (F(101, 100), False)]:
                    gam = scale_num * g_flip
                    B_q = gam * (theta + b2 - theta * b2) - alpha - b2
                    C_q = b2 * (alpha - gam)
                    q1 = F(1) + B_q + C_q
                    qm1 = F(1) - B_q + C_q
                    is_st = (q1 > F(0)) and (qm1 > F(0)) and (abs_f(C_q) < F(1))
                    require(is_st == expect_stable, "Thm 2(c) RMSPropW exact stability transition")

    # 2(c) Concrete boundary-coordinate stabilization witness: c = 2, lam = 1 (1/lam = 1), h = 1000, eta = 1/2, b2 = 1/2, eps -> 0+
    # Here |c| - 1/lam = 1, alpha = 1/2, gamma -> 1/2 < (3/2)*(3/2)/1 = 9/4 (STABLE at eps = 0!)
    # Whereas Adam-L2 requires eps > eta*(h+lam)/2 = 1001/4 (UNSTABLE for all eps <= 1001/4!)
    gam_lim = div_f(F(1, 2), F(2) - F(1))
    g_flip_0 = div_f((F(2) - F(1, 2)) * (F(1) + F(1, 2)), F(2) * F(1, 2))
    require(gam_lim == F(1, 2) and g_flip_0 == F(9, 4) and gam_lim < g_flip_0, "Thm 2(c) eps=0 boundary stabilization")

    # 2(d) Exact eps=0 SignGD-W trapping radius R_W = eta / (2 - eta*lam) and anisotropic separation
    for eta, lam in [(F(1, 5), F(1)), (F(1, 2), F(1, 2)), (F(1), F(1, 3))]:
        alpha = F(1) - eta * lam
        R_w = div_f(eta, F(2) - eta * lam)
        # Verify exact period-2 orbit x_+ = +R_w, x_- = -R_w for any c with |c| < R_w
        require(alpha * R_w - eta == -R_w and alpha * (-R_w) + eta == R_w, "Thm 2(d) exact SignGD-W period-2 orbit")
        require(div_f(R_w, div_f(eta, F(2))) == div_f(F(2), F(2) - eta * lam), "Thm 2(d) exact radius ratio 2/(2 - eta*lam)")
    # Anisotropic separation witness: L=100, mu=1/10, lam=1
    # Interior c = 1/2 < 1: Adam-L2 error on slow coord = lam/(mu+lam) = 10/11
    err_l2_slow = div_f(F(1), F(1, 10) + F(1))
    require(err_l2_slow == F(10, 11), "Thm 2(d) Adam-L2 10/11 relative slow-coord bias")
    # Boundary c = 2 > 1: Adam-L2 fast coord = (100/101)*2 = 200/101 > 1 (violates l_inf ball!)
    x1_l2_bd = div_f(F(100), F(101)) * F(2)
    require(x1_l2_bd > F(1), "Thm 2(d) Adam-L2 violates l_inf ball on high-curvature coordinate")


# ============================================================================
# Section 3: Theorem 3 — Exact PEP LDL^T Certificates & Momentum Overshoot
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_pep_ldlt_and_overshoot")

    # 3(a).1 Exact rank-1 LDL^T variable-metric contraction Gram PSD certificates across both regimes
    for mu, L in [(F(1), F(4)), (F(1), F(10)), (F(2), F(10)), (F(1, 4), F(5))]:
        a_split = div_f(F(2), L + mu)
        a_max_list = [
            div_f(F(1), F(2) * L),
            div_f(F(1), L),
            a_split,
            div_f(a_split + div_f(F(2), L), F(2)),
            div_f(F(19), F(10) * L),
        ]
        for amax in a_max_list:
            if amax <= a_split:
                sigma = div_f(F(2) * (F(1) - mu * amax), L - mu)
                c_rate = mu * (F(2) - mu * amax)
                expected_ratio = sq_f(F(1) - mu * amax)
            else:
                sigma = div_f(F(2) * (L * amax - F(1)), L - mu)
                c_rate = L * (F(2) - L * amax)
                expected_ratio = sq_f(F(1) - L * amax)
            require(sigma >= amax and c_rate > F(0), "Thm 3(a) valid dual multiplier sigma >= amax")
            M = [
                [sigma * mu * L - c_rate, F(1) - div_f(sigma * (L + mu), F(2))],
                [F(1) - div_f(sigma * (L + mu), F(2)), sigma - amax],
            ]
            ok, Lmat, Dvec = ldlt_certify_psd(M)
            require(ok, "Thm 3(a) exact LDL^T PSD Gram certificate")
            # Verify rank <= 1 (second pivot D[1] == 0!)
            require(Dvec[1] == F(0), "Thm 3(a) exact rank-1 LDL^T certificate")
            # Verify isotropic limit recovers exact Polyak contraction factor
            require(F(1) - amax * c_rate == expected_ratio, "Thm 3(a) isotropic limit == Polyak factor")

    # 3(a).1 Also verify THG interpolation check on an explicit F_{mu,L} trajectory point pair
    mu_t, L_t = F(1), F(5)
    pts_t = [
        ([F(0), F(0)], [F(0), F(0)], F(0)),
        ([F(2), F(1)], [F(10), F(1)], F(21, 2)),
    ]
    n_thg = check_thg_rational(pts_t, mu_t, L_t)
    require(n_thg == 2, "Thm 3(a) THG interpolation sanity verification")

    # 3(a).2 Exact attainment of coordinate-wise 1-step descent-plus-overshoot law
    Ls = [F(2), F(7), F(13)]
    x0 = [F(3), F(-2), F(5)]
    eta = F(1, 2)
    b2 = F(3, 4)  # sqrt(1 - b2) = 1/2 exact rational!
    sq_1mb2 = F(1, 2)
    g0 = [Li * xi for Li, xi in zip(Ls, x0)]
    f0 = div_f(sum(Li * sq_f(xi) for Li, xi in zip(Ls, x0)), F(2))
    # Cold-start v0 = 0, eps = 0 => sqrt(v1_i) = (1/2)|g0_i|
    x1 = [xi - div_f(eta * gi, sq_1mb2 * abs_f(gi)) for xi, gi in zip(x0, g0)]
    f1 = div_f(sum(Li * sq_f(xi) for Li, xi in zip(Ls, x1)), F(2))
    rhs_bound = -sum(div_f(eta * sq_f(gi), sq_1mb2 * abs_f(gi)) for gi in g0) + div_f(sq_f(eta) * sum(Ls, F(0)), F(2) * (F(1) - b2))
    require(f1 - f0 == rhs_bound, "Thm 3(a)(2) exact attainment of coordinate-wise 1-step overshoot law")

    # 3(b).1 RMSProp non-monotone periodic weight-variation obstruction: g_{2t}=3, g_{2t+1}=1, b2=1/2, v_0=11/3
    # Under v_{k+1} = b2*v_k + (1-b2)*g_k^2: v_{2t+1} = 19/3, v_{2t+2} = 11/3
    v_2t1 = div_f(F(9) + F(1, 2), F(3, 2))
    v_2t2 = div_f(F(1) + F(9, 2), F(3, 2))
    require(v_2t1 == F(19, 3) and v_2t2 == F(11, 3), "Thm 3(b) exact periodic RMSProp variances v_{2t+1}=19/3, v_{2t+2}=11/3")
    require(F(1, 2) * v_2t2 + F(1, 2) * F(9) == v_2t1 and F(1, 2) * v_2t1 + F(1, 2) * F(1) == v_2t2, "Thm 3(b) periodic cycle check")
    # Certify sqrt(19/3) - sqrt(11/3) > 3/5 via exact integer squaring: 723^2 = 522729 > 522500 = 4*625*209
    require(sq_f(F(723)) == F(522729) and F(4) * F(625) * F(209) == F(522500) and F(522729) > F(522500), "Thm 3(b) exact integer squaring > 3/5")
    diff_iv = IV(v_2t1).sqrt(80) - IV(v_2t2).sqrt(80)
    require(diff_iv.lo > F(3, 5), "Thm 3(b) interval-verified positive weight variation > 3/5 per cycle")

    # 3(b).2 Unconstrained global linear Lyapunov contraction check on F_{mu,L} for eps > eta*L/2
    mu_l, L_l, eta_l, eps_l = F(1), F(4), F(1, 2), F(2)
    require(eps_l > div_f(eta_l * L_l, F(2)), "Thm 3(b)(2) safe damping eps > eta*L/2")
    # Check 1-step contraction factor on f(x) = (1/2)(4 x1^2 + x2^2) from x0 = (1, 1), v0 = 0
    g0_l = [F(4), F(1)]
    f0_l = div_f(F(4) + F(1), F(2))
    G0_sq = F(2) * L_l * f0_l  # 2 * 4 * 5/2 = 20
    G0_hi = IV(G0_sq).sqrt(80).hi
    rate_hi = F(1) - div_f(F(2) * mu_l * eta_l, G0_hi + eps_l) * (F(1) - div_f(eta_l * L_l, F(2) * eps_l))
    require(rate_hi > F(0) and rate_hi < F(1), "Thm 3(b)(2) strictly contractive Lyapunov factor < 1")

    # 3(c).1 Exact Cauchy-Schwarz momentum overshoot ceilings M_k(b1, b2) & exact attainment
    for b1, b2 in [(F(1, 2), F(3, 4)), (F(9, 10), F(99, 100)), (F(4, 5), F(1, 2)), (F(1, 2), F(1, 4))]:
        k = 4
        ratio = div_f(b1, b2)
        g_hist = [pow_int_f(ratio, k - t) for t in range(k + 1)]
        m_val = (F(1) - b1) * sum(pow_int_f(b1, k - t) * g_hist[t] for t in range(k + 1))
        v_val = (F(1) - b2) * sum(pow_int_f(b2, k - t) * sq_f(g_hist[t]) for t in range(k + 1))
        M_k_sq = div_f(sq_f(F(1) - b1), F(1) - b2) * sum(pow_int_f(div_f(b1 * b1, b2), t) for t in range(k + 1))
        require(div_f(sq_f(m_val), v_val) == M_k_sq, "Thm 3(c)(1) exact Cauchy-Schwarz attainment")

    # Verify amplification threshold over RMSProp: b1 > 2*b2 / (1 + b2)
    for b2 in (F(1, 2), F(3, 4), F(9, 10)):
        b1_th = div_f(F(2) * b2, F(1) + b2)
        b1_lo = div_f(b1_th, F(2))
        b1_hi = div_f(b1_th + IV(b2).sqrt(40).lo, F(2))
        # Check M_inf^2(b1, b2) / M_inf^2(0, b2) = (1 - b1)^2 / (1 - b1^2/b2)
        r_th = div_f(sq_f(F(1) - b1_th), F(1) - div_f(b1_th * b1_th, b2))
        r_lo = div_f(sq_f(F(1) - b1_lo), F(1) - div_f(b1_lo * b1_lo, b2))
        r_hi = div_f(sq_f(F(1) - b1_hi), F(1) - div_f(b1_hi * b1_hi, b2))
        require(r_th == F(1) and r_lo < F(1) and r_hi > F(1), "Thm 3(c)(1) exact 2*b2/(1+b2) amplification threshold")

    # 3(c).2 Exact 2-step bias-corrected identity M_hat_1^2 == 1 + (b2 - b1)^2 / (b2 * (1 + b1)^2)
    for b1, b2 in [(F(1, 2), F(3, 4)), (F(9, 10), F(999, 1000)), (F(3, 4), F(1, 2)), (F(1, 2), F(1, 2))]:
        g0_w = div_f(b1, b2)
        g1_w = F(1)
        m2 = (F(1) - b1) * (b1 * g0_w + g1_w)
        v2 = (F(1) - b2) * (b2 * sq_f(g0_w) + sq_f(g1_w))
        mh2 = div_f(m2, F(1) - b1 * b1)
        vh2 = div_f(v2, F(1) - b2 * b2)
        lhs_m1 = div_f(sq_f(mh2), vh2)
        rhs_m1 = F(1) + div_f(sq_f(b2 - b1), b2 * sq_f(F(1) + b1))
        require(lhs_m1 == rhs_m1, "Thm 3(c)(2) exact M_hat_1^2 identity")
        if b1 != b2:
            require(lhs_m1 > F(1), "Thm 3(c)(2) strict overshoot > 1 for b1 != b2")

    # 3(c).3 Exact 1-step rebound from exact minimizer x_1 = 0
    for b1, b2 in [(F(1, 2), F(3, 4)), (F(9, 10), F(999, 1000)), (F(1, 2), F(1, 100))]:
        # x0 = 1, L = 1, eta = 1 => g0 = 1, mh1 = 1, vh1 = 1 => x1 = 0, g1 = 0
        m2_r = b1 * (F(1) - b1)
        v2_r = b2 * (F(1) - b2)
        mh2_r = div_f(m2_r, F(1) - b1 * b1)
        vh2_r = div_f(v2_r, F(1) - b2 * b2)
        rebound_sq = div_f(sq_f(mh2_r), vh2_r)
        closed_reb_sq = div_f(b1 * b1 * (F(1) + b2), b2 * sq_f(F(1) + b1))
        require(rebound_sq == closed_reb_sq and rebound_sq > F(0), "Thm 3(c)(3) exact optimum rebound ratio")
    # Standard Adam (9/10, 999/1000): exact rebound ratio 161919/360639 > 44/100
    reb_std = div_f(sq_f(F(9, 10)) * (F(1) + F(999, 1000)), F(999, 1000) * sq_f(F(19, 10)))
    require(reb_std == F(161919, 360639) and reb_std > F(44, 100), "Thm 3(c)(3) standard Adam 161919/360639 rebound")


# ============================================================================
# Section 4: Theorem 4 — Local & Scale-Invariant Period-2 Bifurcations
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_local_and_period2_bifurcations")

    # 4(a) Exact local Jacobian optimal spectral-radius window and flip threshold
    for s_b1 in (F(1, 2), F(2, 3), F(3, 4), F(4, 5)):
        b1 = s_b1 * s_b1
        t_lo = div_f(F(1) - s_b1, F(1) + s_b1)
        t_hi = div_f(F(1) + s_b1, F(1) - s_b1)
        t_flip = div_f(F(2) * (F(1) + b1), F(1) - b1)
        for tau in (t_lo, t_hi):
            disc = sq_f(F(1) + b1 - (F(1) - b1) * tau) - F(4) * b1
            require(disc == F(0), "Thm 4(a) exact discriminant zero at optimal window endpoints")
        t_mid = div_f(t_lo + t_hi, F(2))
        require(sq_f(F(1) + b1 - (F(1) - b1) * t_mid) - F(4) * b1 < F(0), "Thm 4(a) interior complex-conjugate roots")
        # q(-1) == 0 at tau = t_flip
        q_m1 = F(1) + (F(1) + b1 - (F(1) - b1) * t_flip) + b1
        require(q_m1 == F(0), "Thm 4(a) exact flip bifurcation q(-1) == 0")
    require(div_f(F(2) * (F(1) + F(9, 10)), F(1) - F(9, 10)) == F(38), "Thm 4(a) standard Adam tau_flip == 38")

    # 4(b) Exact supercritical period-2 orbit verification for eps = 0 and eps > 0
    for eta, L, b1, b2, eps in [
        (F(2), F(3), F(0), F(1, 2), F(0)),
        (F(2), F(3), F(1, 2), F(9, 10), F(0)),
        (F(4), F(5), F(1, 3), F(3, 4), F(1, 2)),
        (F(1), F(40), F(9, 10), F(999, 1000), F(1)),
    ]:
        A = div_f(eta * (F(1) - b1), F(2) * (F(1) + b1)) - div_f(eps, L)
        require(A > F(0), "Thm 4(b) period-2 amplitude A > 0")
        m_star = div_f((F(1) - b1) * L * A, F(1) + b1)
        v_star = sq_f(L * A)
        # Step from (+A, -m_star, v_star)
        m1 = b1 * (-m_star) + (F(1) - b1) * L * A
        v1 = b2 * v_star + (F(1) - b2) * sq_f(L * A)
        x1 = A - div_f(eta * m1, L * A + eps)
        require(m1 == m_star and v1 == v_star and x1 == -A, "Thm 4(b) exact half-period map verification")

    # 4(c) Exact 3x3 half-period Floquet determinant det(zI - DT) == Q_P2(z) and Jury J4+ factorization
    for b1 in (F(0), F(1, 10), F(1, 6), F(1, 4), F(1, 3), F(1, 2), F(9, 10)):
        for b2 in (F(0), F(1, 9), F(1, 2), F(9, 10), F(999, 1000)):
            for rho in (F(1, 10), F(1, 2), F(1)):
                cm = div_f(F(2) * (F(1) + b1), F(1) - b1)
                DT = [
                    [F(-1) + cm * (F(1) - b1) - F(2) * rho * (F(1) - b2), cm * b1, F(-2) * rho * b2],
                    [-(F(1) - b1), -b1, F(0)],
                    [F(1) - b2, F(0), b2],
                ]
                for z in (F(-1), F(0), F(1), F(2)):
                    zI_DT = [
                        [(z if i == j else F(0)) - DT[i][j] for j in range(3)]
                        for i in range(3)
                    ]
                    q_alg = (z - F(1)) * (z - b1) * (z - b2) + F(2) * rho * (F(1) - b2) * z * (z + b1)
                    require(det3_f(zI_DT) == q_alg, "Thm 4(c) exact det(zI - DT) == Q_P2(z)")
                a2 = -(F(1) + b1 + b2) + F(2) * rho * (F(1) - b2)
                a1 = b1 + b2 + b1 * b2 + F(2) * rho * b1 * (F(1) - b2)
                a0 = -b1 * b2
                j4_lhs = (F(1) - a0 * a0) - (a1 - a0 * a2)
                j4_rhs = (F(1) - b2) * ((F(1) - b1) * (F(1) - b1 * b2) - F(2) * rho * b1 * (F(1) + b2))
                require(j4_lhs == j4_rhs, "Thm 4(c) exact J4+ polynomial factorization")
                require(a1 - a0 * a2 >= F(0), "Thm 4(c) a1 - a0*a2 >= 0 unconditionally")
                q_p2_1 = F(1) + a2 + a1 + a0
                neg_q_p2_m1 = F(1) - a2 + a1 - a0
                require(q_p2_1 > F(0) and abs_f(a0) < F(1), "Thm 4(c) Q_P2(1) > 0 and |a_0| < 1")
                if b1 == F(0) and b2 == F(0) and rho == F(1):
                    require(neg_q_p2_m1 == F(0), "Thm 4(c) exact neutral SignGD corner (0, 0, 1) has Q_P2(-1) == 0")
                else:
                    require(neg_q_p2_m1 > F(0), "Thm 4(c) strict -Q_P2(-1) > 0 away from (0, 0, 1)")
                if b1 == F(1, 3) and b2 == F(0) and rho == F(1):
                    require(j4_lhs == F(0), "Thm 4(c) exact neutral corner (1/3, 0, 1) has J4+ == 0")

    # 4(d) Exact RMSProp node-to-spiral transition, QQuad 3 - 2*sqrt(2), and standard Adam window
    # RMSProp discriminant (3*b2 - 1)^2 - 4*b2 == (9*b2 - 1)*(b2 - 1)
    for b2 in (F(0), F(1, 18), F(1, 9), F(1, 2), F(9, 10)):
        require(sq_f(F(3) * b2 - F(1)) - F(4) * b2 == (F(9) * b2 - F(1)) * (b2 - F(1)), "Thm 4(d) RMSProp discriminant")
    # QQuad verification of b1_star = 3 - 2*sqrt(2): b1^2 - 6*b1 + 1 == 0
    b1_uncond = QQuad(F(3), F(-2), F(2))
    require(b1_uncond * b1_uncond - b1_uncond * F(6) + F(1) == F(0), "Thm 4(d) QQuad 3 - 2*sqrt(2) exact root")
    require(b1_uncond > F(17, 100) and b1_uncond < F(18, 100), "Thm 4(d) 3 - 2*sqrt(2) in (17/100, 18/100)")
    # Scale-invariant beta_{2,NS}(b1) = (1 - 3*b1)/(b1*(3 - b1)) at b1 = 1/4 => (1/4)/(11/16) = 4/11
    b2_ns_q = div_f(F(1) - F(3, 4), F(1, 4) * (F(3) - F(1, 4)))
    require(b2_ns_q == F(4, 11), "Thm 4(d) b1=1/4 => b2_NS = 4/11")
    # Check J4+ > 0 at b2 = 1/3 < 4/11 and J4+ < 0 at b2 = 2/5 > 4/11
    j4_st = (F(1) - F(3, 4)) - F(1, 3) * F(1, 4) * (F(3) - F(1, 4))
    j4_un = (F(1) - F(3, 4)) - F(2, 5) * F(1, 4) * (F(3) - F(1, 4))
    require(j4_st > F(0) and j4_un < F(0), "Thm 4(d) exact scale-invariant sign flip across b2 = 4/11")

    # Standard Adam (9/10, 999/1000) exact rational stability window (38, 13673160/358811)
    b1_s, b2_s = F(9, 10), F(999, 1000)
    tau_flip_s = div_f(F(2) * (F(1) + b1_s), F(1) - b1_s)
    rho_ns_s = div_f((F(1) - b1_s) * (F(1) - b1_s * b2_s), F(2) * b1_s * (F(1) + b2_s))
    tau_ns_s = div_f(tau_flip_s, F(1) - rho_ns_s)
    require(tau_flip_s == F(38), "Thm 4(d) standard Adam tau_flip == 38")
    require(rho_ns_s == F(1009, 359820), "Thm 4(d) standard Adam rho_NS == 1009/359820")
    require(tau_ns_s == F(13673160, 358811), "Thm 4(d) standard Adam tau_NS == 13673160/358811")
    require(tau_ns_s > F(381, 10) and tau_ns_s < F(3811, 100), "Thm 4(d) tau_NS in (38.1, 38.11)")
    rel_w = div_f(tau_ns_s - tau_flip_s, tau_flip_s)
    require(rel_w == F(1009, 358811) and rel_w < F(3, 1000), "Thm 4(d) relative window < 3/1000")

    # Direct outward-rounded interval trajectory verification straddling b2_NS = 4/11 at b1 = 1/4, eps = 0!
    # At b2 = 1/5 < 4/11 (stable): small perturbation shrinks; at b2 = 4/5 > 4/11 (unstable): perturbation grows!
    b1_tr = F(1, 4)
    A_tr = div_f(F(1) - b1_tr, F(2) * (F(1) + b1_tr))  # eta=1, L=1 => A = 3/10
    m_tr = div_f((F(1) - b1_tr) * A_tr, F(1) + b1_tr)  # 9/50
    v_tr = sq_f(A_tr)                                   # 9/100
    delta0 = F(1, 1000)
    for b2_tr, expect_contract in [(F(1, 5), True), (F(4, 5), False)]:
        x_iv = IV(A_tr + delta0)
        m_iv = IV(-m_tr)
        v_iv = IV(v_tr)
        for _ in range(20):
            # Two half-steps (one full period-2 cycle)
            for _h in range(2):
                g_iv = x_iv
                m_iv = (IV(b1_tr) * m_iv + IV(F(1) - b1_tr) * g_iv).tighten_bits(120)
                v_iv = (IV(b2_tr) * v_iv + IV(F(1) - b2_tr) * g_iv.sq()).tighten_bits(120)
                x_iv = (x_iv - m_iv.div(v_iv.sqrt(100))).tighten_bits(120)
        err_iv = (x_iv - IV(A_tr)).abs_iv()
        if expect_contract:
            require(err_iv.hi < div_f(delta0, F(10)), "Thm 4(d) interval trajectory contracts to period-2 at b2=1/5 < 4/11")
        else:
            require(err_iv.lo > F(2) * delta0, "Thm 4(d) interval trajectory destabilizes from period-2 at b2=4/5 > 4/11")

    # Also verify interval trajectory straddling tau_NS for regularized Adam (b1=1/2, b2=1/2, eps=1, L=1):
    # tau_flip = 6, rho_NS = (1/2)*(3/4)/(3/2) = 1/4, tau_NS = 6 / (3/4) = 8!
    # Check tau = 7 in (6, 8) contracts to period-2 while tau = 12 > 8 destabilizes!
    b1_r, b2_r = F(1, 2), F(1, 2)
    tau_flip_r = div_f(F(2) * (F(1) + b1_r), F(1) - b1_r)
    rho_ns_r = div_f((F(1) - b1_r) * (F(1) - b1_r * b2_r), F(2) * b1_r * (F(1) + b2_r))
    tau_ns_r = div_f(tau_flip_r, F(1) - rho_ns_r)
    require(tau_flip_r == F(6) and rho_ns_r == F(1, 4) and tau_ns_r == F(8), "Thm 4(d) exact regularized window (6, 8)")
    for eta_r_t, expect_st_r in [(F(7), True), (F(12), False)]:
        A_rt = div_f(eta_r_t * (F(1) - b1_r), F(2) * (F(1) + b1_r)) - F(1)
        m_rt = div_f((F(1) - b1_r) * A_rt, F(1) + b1_r)
        v_rt = sq_f(A_rt)
        d0_rt = F(1, 1000)
        x_iv = IV(A_rt + d0_rt)
        m_iv = IV(-m_rt)
        v_iv = IV(v_rt)
        for _ in range(20):
            for _h in range(2):
                g_iv = x_iv
                m_iv = (IV(b1_r) * m_iv + IV(F(1) - b1_r) * g_iv).tighten_bits(160)
                v_iv = (IV(b2_r) * v_iv + IV(F(1) - b2_r) * g_iv.sq()).tighten_bits(160)
                x_iv = (x_iv - (IV(eta_r_t) * m_iv).div(v_iv.sqrt(140) + IV(F(1)))).tighten_bits(160)
        err_rt = (x_iv - IV(A_rt)).abs_iv()
        if expect_st_r:
            require(err_rt.hi < div_f(d0_rt, F(2)), "Thm 4(d) regularized Adam contracts inside tau in (6, 8)")
        else:
            require(err_rt.lo > F(2) * d0_rt, "Thm 4(d) regularized Adam destabilizes above tau_NS = 8")


# ============================================================================
# Section 5: Theorem 5 — Multi-Way Non-Asymptotic Bidirectional Separations
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_multiway_separations")

    # 5(a) Axis-aligned scale-invariance Theta(kappa) speedup vs orthogonal rotation Theta(d*kappa) collapse
    # Direction 1: Axis-aligned exact coordinate-invariance for bias-corrected RMSProp (eta=1 hits 0 in 1 step;
    # geometric schedule eta_k = 2^{-k-1} hits 2^{-k} for all k and all kappa!)
    for kap in (F(10), F(50), F(100)):
        L_a, mu_a = kap, F(1)
        # Step 0 of bias-corrected RMSProp from z0 = (1, 1) with eta = 1
        g0_a = [L_a, mu_a]
        z1_rms = [F(1) - div_f(g0_a[i], g0_a[i]) for i in range(2)]
        require(z1_rms == [F(0), F(0)], "Thm 5(a) axis-aligned RMSProp 1-step exact convergence")
        # Optimal GD at eta = 2/(L+mu) has slow-mode contraction (kap-1)/(kap+1)
        eta_gd = div_f(F(2), L_a + mu_a)
        rho_gd = F(1) - eta_gd * mu_a
        require(rho_gd == div_f(kap - F(1), kap + F(1)), "Thm 5(a) optimal GD contraction factor")

    # Direction 2: Orthogonal rotation H = mu*I_d + (L-mu)*u*u^T exact Theta(d*kappa) frozen SignGD orbit
    for d in (2, 4, 6, 10):
        for kap in (F(10), F(50), F(100)):
            L_r, mu_r, eta_r = kap, F(1), F(1)
            # Build exact rational H
            h_diag = mu_r + div_f(L_r - mu_r, F(d))
            h_off = div_f(L_r - mu_r, F(d))
            H = [[h_diag if i == j else h_off for j in range(d)] for i in range(d)]
            # Verify Jacobi diagonal is scalar multiple of I_d
            for i in range(d):
                require(H[i][i] == div_f(L_r + F(d - 1) * mu_r, F(d)), "Thm 5(a) identical diagonal entries")
            # Frozen SignGD orbit: x0 = (eta/2)*1 + (kap*eta/3)*s
            s_vec = [F(1) if i % 2 == 0 else F(-1) for i in range(d)]
            x0 = [div_f(eta_r, F(2)) + div_f(kap * eta_r, F(3)) * s_vec[i] for i in range(d)]
            g0 = [dot_f(H[i], x0) for i in range(d)]
            for gi in g0:
                require(gi > F(0), "Thm 5(a) g(x0) > 0 coordinate-wise")
            x1 = [x0[i] - eta_r for i in range(d)]
            g1 = [dot_f(H[i], x1) for i in range(d)]
            for gi in g1:
                require(gi < F(0), "Thm 5(a) g(x1) < 0 coordinate-wise")
            x2 = [x1[i] + eta_r for i in range(d)]
            require(x2 == x0, "Thm 5(a) exact frozen period-2 SignGD orbit")
            f_rot = div_f(dot_f(x0, g0), F(2))
            f_rot_closed = F(d) * L_r * sq_f(eta_r) * (F(1, 8) + div_f(kap, F(18)))
            require(f_rot == f_rot_closed, "Thm 5(a) exact frozen suboptimality d*L*eta^2*(1/8 + kap/18)")
            f_diag_p2 = div_f((L_r + F(d - 1) * mu_r) * sq_f(eta_r), F(8))
            ratio_dk = div_f(f_rot, f_diag_p2)
            ratio_closed = div_f(F(d) * (F(1) + div_f(F(4) * kap, F(9))), F(1) + div_f(F(d - 1), kap))
            require(ratio_dk == ratio_closed, "Thm 5(a) exact basis-rotation blowup ratio")
            if kap >= F(d - 1):
                require(ratio_dk >= div_f(F(2) * F(d) * kap, F(9)), "Thm 5(a) exact >= (2/9)*d*kappa collapse")
            # Same-instance rotated comparison against unrotated post-transient trapping bound (L + mu)*eta^2/2
            f_diag_trap = div_f((L_r + mu_r) * sq_f(eta_r), F(2))
            same_inst_ratio = div_f(f_rot, f_diag_trap)
            require(same_inst_ratio >= div_f(F(d) * kap, F(18)), "Thm 5(a) same-instance rotated ratio >= d*kappa/18")

    # 5(b).1 AMSGrad beats Adam/RMSProp on Theorem 1 cyclic witness (r=3, b2=1/4, eps=0)
    b2_ams = F(1, 4)
    v_cur = F(0)
    v_hat = F(0)
    gs_cyc = [F(3), F(-1), F(-1)]
    for epoch in range(5):
        epoch_score = IV(F(0))
        for g_c in gs_cyc:
            v_cur = b2_ams * v_cur + (F(1) - b2_ams) * g_c * g_c
            if v_cur > v_hat:
                v_hat = v_cur
            require(v_hat <= F(9), "Thm 5(b)(1) AMSGrad v_hat <= 9")
            epoch_score = epoch_score + IV(g_c).div(IV(v_hat).sqrt(80))
        require(epoch_score.lo >= F(1, 3), "Thm 5(b)(1) AMSGrad epoch descent score >= 1/3")

    # 5(b).2 RMSProp beats AMSGrad by Theta(M/log M) iterations after single transient spike on f_M in F_{1,M}(R)
    # Exact integer power identity (4/3)^3 = 64/27 > 2
    require(pow_int_f(F(4, 3), 3) == F(64, 27) and F(64, 27) > F(2), "Thm 5(b)(2) (4/3)^3 > 2")
    require(pow_int_f(F(3, 4), 3) == F(27, 64) and F(27, 64) < F(1, 2), "Thm 5(b)(2) (3/4)^3 < 1/2")
    for M_int, r_pow in [(2, 0), (100, 10), (1000, 17)]:
        M_f = F(M_int)
        # Verify 2^r_pow >= (M+1)^2 / 12
        pow2 = F(1 << r_pow)
        require(pow2 >= div_f(sq_f(M_f + F(1)), F(12)), "Thm 5(b)(2) 2^r >= (M+1)^2 / 12")
        k_ub = 3 * r_pow + 3
        # Step 0 exact rational verification: x0=2, g0=M+1, b2=3/4, eta=1/2
        v1 = div_f(sq_f(M_f + F(1)), F(4))
        sq_v1 = div_f(M_f + F(1), F(2))
        require(sq_f(sq_v1) == v1, "Thm 5(b)(2) exact rational sqrt(v1) == (M+1)/2")
        x1 = F(2) - div_f(F(1, 2) * (M_f + F(1)), sq_v1)
        require(x1 == F(1), "Thm 5(b)(2) exact rational landing x1 == 1")
        # Exact outward-rounded interval simulation of RMSProp from x_1 = 1 up to iterate index k = k_ub
        x_iv = IV(F(1))
        v_iv = IV(v1)
        hit_half = False
        for next_idx in range(2, k_ub + 1):
            v_iv = (IV(F(3, 4)) * v_iv + IV(F(1, 4)) * x_iv.sq()).tighten_bits(120)
            x_iv = (x_iv - (IV(F(1, 2)) * x_iv).div(v_iv.sqrt(100))).tighten_bits(120)
            if M_int == 2 and next_idx == 2:
                require(v_iv.lo == F(31, 16) and v_iv.hi == F(31, 16), "Thm 5(b)(2) M=2 exact v_2 == 31/16")
                require(x_iv.lo > F(1, 2) and x_iv.hi < F(2, 3), "Thm 5(b)(2) M=2 exact 1/2 < x_2 < 2/3")
            if M_int == 2 and next_idx == 3:
                require(v_iv.lo > F(1) and v_iv.hi < F(16, 9), "Thm 5(b)(2) M=2 exact 1 < v_3 < 16/9")
                require(x_iv.lo > F(0) and x_iv.hi < F(5, 12), "Thm 5(b)(2) M=2 exact 0 < x_3 < 5/12 < 1/2")
            if x_iv.abs_iv().hi < F(1, 2):
                hit_half = True
                break
        require(hit_half, f"Thm 5(b)(2) RMSProp hits |x_k| < 1/2 by index k_ub={k_ub} for M={M_int}")
        # AMSGrad at the exact same iterate index k_ub: x_k^{AMSGrad} = (M/(M+1))^{k-1}
        t_ams = M_int // 2
        x_ams_lb = F(1) - div_f(F(t_ams), M_f + F(1))
        require(x_ams_lb > F(1, 2), "Thm 5(b)(2) AMSGrad Bernoulli lower bound > 1/2 at t = floor(M/2)")
        x_ams_at_kub = pow_int_f(div_f(M_f, M_f + F(1)), k_ub - 1)
        if M_int >= 100:
            require(x_ams_at_kub > F(7, 10), f"Thm 5(b)(2) AMSGrad still > 7/10 at index k_ub={k_ub} for M={M_int}")
        else:
            require(x_ams_at_kub == F(4, 9), "Thm 5(b)(2) M=2 exact AMSGrad iterate x_3 == (2/3)^2 == 4/9 at k_ub=3")

    # 5(c) Exact Adam vs RMSProp Theta(sqrt(kappa)) local spectral-gap speedup
    for sq_kap in (F(3), F(5), F(9), F(11)):
        kap = sq_kap * sq_kap
        rho_rms = div_f(kap - F(1), kap + F(1))
        rho_adam = div_f(sq_kap - F(1), sq_kap + F(1))
        b1_opt = sq_f(rho_adam)
        # Verify tau_L = sq_kap and tau_mu = 1/sq_kap are exact optimal-window endpoints
        require(div_f(F(1) + rho_adam, F(1) - rho_adam) == sq_kap, "Thm 5(c) tau_L == sqrt(kappa)")
        require(div_f(F(1) - rho_adam, F(1) + rho_adam) == div_f(F(1), sq_kap), "Thm 5(c) tau_mu == 1/sqrt(kappa)")
        gap_ratio = div_f(F(1) - rho_adam, F(1) - rho_rms)
        require(gap_ratio == div_f(kap + F(1), sq_kap + F(1)), "Thm 5(c) exact spectral-gap speedup")
        require(gap_ratio > div_f(sq_kap, F(2)), "Thm 5(c) gap speedup > sqrt(kappa)/2")
        require(b1_opt > F(0) and b1_opt < F(1), "Thm 5(c) valid optimal beta_1*")


# ============================================================================
# Section 6: Comprehensive Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. Hardened ldlt_certify_psd: ragged, empty, non-list, bad entry, indefinite, zero-pivot, asymmetric
    for bad_mat, label in [
        ([], "empty matrix"),
        ([[F(1), F(0)], [F(0)]], "ragged matrix"),
        ([[F(1)], [F(0), F(1)]], "ragged matrix (short first row)"),
        ("not-a-matrix", "non-list input"),
        ([[F(1), True], [True, F(1)]], "bool entry in matrix"),
        ([[F(1), F(2)], [F(2), F(1)]], "indefinite matrix"),
        ([[F(0), F(1)], [F(1), F(0)]], "zero-pivot nonzero-offdiag [[0,1],[1,0]]"),
        ([[F(2), F(1)], [F(0), F(2)]], "non-symmetric matrix"),
    ]:
        ok_m, _, _ = ldlt_certify_psd(bad_mat)
        require(not ok_m, "Negative control: ldlt_certify_psd rejects " + label)

    # 1b. QQuad square-radicand rejection, CheckCounter.bump(True) rejection, AST scanner bypass tests
    rej_qq = False
    try:
        QQuad(2, 1, 4)
    except ValueError:
        rej_qq = True
    require(rej_qq, "Negative control: QQuad rejects square radicand d = 4")

    rej_bump = False
    try:
        CheckCounter().bump(True)  # type: ignore[arg-type]
    except TypeError:
        rej_bump = True
    require(rej_bump, "Negative control: CheckCounter.bump rejects bool True")

    for bad_src, lbl_ast in [
        ("import json as data\ndata.loads(raw)", "aliased import json as data"),
        ("from json import loads\nloads(raw)", "from json import loads"),
        ("decoder = json.loads", "bare reference decoder = json.loads"),
        ("builtins.float(1)", "attribute call builtins.float"),
        ("json.loads(s, parse_float=None, parse_constant=None)", "json.loads with None hooks"),
    ]:
        require(len(scan_source_ast(bad_src)) > 0, "Negative control: scan_source_ast rejects " + lbl_ast)

    # 2. Hardened is_valid_https_url: oversized port, double fragment, brackets, forbidden chars, bad %XX, non-ASCII, Kelvin sign
    bad_urls = [
        ("https://arxiv.org:" + ("9" * 5000) + "/abs/1412.6980", "oversized port 9*5000"),
        ("https://arxiv.org/a#b#c", "double fragment a#b#c"),
        ("https://[::1]/abs/1412.6980", "bracketed IPv6 authority"),
        ("https://arxiv.org/<x>", "angle brackets <x>"),
        ("https://arxiv.org/[x]", "square brackets [x]"),
        ("https://arxiv.org/%ZZ", "invalid percent hex %ZZ"),
        ("https://arxiv.org/%A", "truncated percent hex %A"),
        ("https://arxiv.org/\u00e9", "non-ASCII /e-acute"),
        ("https://arxiv.org/\u212a", "Kelvin sign U+212A"),
        ("https://arxiv.org:0/x", "port 0"),
        ("https://arxiv.org:65536/x", "port 65536"),
        ("https://arxiv.org:80:80/x", "multiple colons"),
        ("https://user@arxiv.org/x", "userinfo @"),
        ("https://localhost/x", "single-label host"),
        ("https://-bad.org/x", "leading hyphen label"),
        ("https://bad-.org/x", "trailing hyphen label"),
        ("https://123.456/x", "numeric-only TLD"),
        ("http://arxiv.org/abs/1412.6980", "http scheme"),
        ("https://arxiv.org/a b", "space in URL"),
        ("https://arxiv.org/a\tb", "tab in URL"),
        (["https://arxiv.org/x"], "non-str URL"),
    ]
    for bu, label in bad_urls:
        require(not is_valid_https_url(bu), "Negative control: is_valid_https_url rejects " + label)

    # 3. strict_json_load negative controls
    for bad_json, label in [
        ('{"x": 1.5}', "float"),
        ('{"x": NaN}', "NaN"),
        ('{"x": 1, "x": 2}', "duplicate key"),
    ]:
        rejected = False
        try:
            strict_json_load(bad_json)
        except ValueError:
            rejected = True
        require(rejected, "Negative control: strict_json_load rejects " + label)

    # 4. require(False) and isqrt_int(-1) and THG slope > L
    for fn_call, label in [
        (lambda: require(False, "intentional"), "require(False)"),
        (lambda: isqrt_int(-1), "isqrt_int(-1)"),
        (lambda: check_thg_rational([([F(0)], [F(0)], F(0)), ([F(1)], [F(5)], F(5, 2))], F(1), F(3)), "THG slope > L"),
    ]:
        rejected = False
        try:
            fn_call()
        except ValueError:
            rejected = True
        require(rejected, "Negative control: raises ValueError on " + label)

    # 5. Schema validator negative controls: unhashable fields, malformed anchors/sources/dates, nested 'quote'
    def copy_pa() -> dict[str, object]:
        return strict_json_load(json.dumps(pa_data))  # type: ignore[return-value]

    # Unhashable verdict, classification, venue, evidence id
    d1 = copy_pa()
    d1["verdict"] = ["PARTIAL_OVERLAP"]
    require(not validate_prior_art_schema(d1)[0], "Negative control: unhashable verdict list")

    d2 = copy_pa()
    first_tk = next(iter(d2["theorem_novelty"]))
    d2["theorem_novelty"][first_tk]["classification"] = {"cls": "NOVEL"}
    require(not validate_prior_art_schema(d2)[0], "Negative control: unhashable classification dict")

    d3 = copy_pa()
    d3["evidence"][0]["venue"] = ["A"]
    require(not validate_prior_art_schema(d3)[0], "Negative control: unhashable venue list")

    d4 = copy_pa()
    d4["evidence"][0]["id"] = ["unhashable"]
    require(not validate_prior_art_schema(d4)[0], "Negative control: unhashable evidence id")

    # Deprecated KNOWN classification
    d5 = copy_pa()
    d5["theorem_novelty"][first_tk]["classification"] = "KNOWN"
    require(not validate_prior_art_schema(d5)[0], "Negative control: deprecated KNOWN classification")

    # Malformed anchors and primary_sources (bool year, bool citation count, bad URL, bad leap date)
    d6 = copy_pa()
    first_pk = next(iter(d6["pedigree_verification"]))
    d6["pedigree_verification"][first_pk]["verified_date"] = "2025-02-29"
    require(not validate_prior_art_schema(d6)[0], "Negative control: non-leap-year 2025-02-29")

    d7 = copy_pa()
    d7["pedigree_verification"][first_pk]["crossref_cited_by_count"] = True
    require(not validate_prior_art_schema(d7)[0], "Negative control: bool citation count in anchor")

    d8 = copy_pa()
    d8["pedigree_verification"][first_pk]["url"] = "https://arxiv.org/<bad>"
    require(not validate_prior_art_schema(d8)[0], "Negative control: bad URL in anchor")

    d9 = copy_pa()
    d9["primary_sources"][0]["year"] = True
    require(not validate_prior_art_schema(d9)[0], "Negative control: bool year in primary_sources")

    d10 = copy_pa()
    d10["primary_sources"][0]["crossref_cited_by_count"] = False
    require(not validate_prior_art_schema(d10)[0], "Negative control: bool citation count in primary_sources")

    d11 = copy_pa()
    d11["primary_sources"][0]["doi"] = 12345
    require(not validate_prior_art_schema(d11)[0], "Negative control: non-str doi in primary_sources")

    # Recursive nested 'quote' key rejection at multiple depths
    d12 = copy_pa()
    d12["quote"] = "top"
    require(not validate_prior_art_schema(d12)[0], "Negative control: top-level quote key")

    d13 = copy_pa()
    d13["evidence"][0]["quote"] = ""
    require(not validate_prior_art_schema(d13)[0], "Negative control: evidence quote key")

    d14 = copy_pa()
    d14["pedigree_verification"][first_pk]["nested"] = [{"quote": "deep"}]
    require(not validate_prior_art_schema(d14)[0], "Negative control: deeply nested quote key")

    d15 = copy_pa()
    d15["step0_sweep_date"] = "2026-\u00b91-01"
    require(not validate_prior_art_schema(d15)[0], "Negative control: non-ASCII digit in date")

    # New strict schema controls: garbage DOI/arXiv, mismatched arXiv URL, contradictory flags, duplicate source, extra key, dup URL
    d16 = copy_pa()
    d16["primary_sources"][0]["doi"] = "garbage"  # type: ignore[index]
    require(not validate_prior_art_schema(d16)[0], "Negative control: malformed doi 'garbage'")

    d17 = copy_pa()
    d17["primary_sources"][0]["arxiv_id"] = "garbage"  # type: ignore[index]
    require(not validate_prior_art_schema(d17)[0], "Negative control: malformed arxiv_id 'garbage'")

    d18 = copy_pa()
    d18["pedigree_verification"][first_pk]["url"] = "https://arxiv.org/abs/9999.99999"  # type: ignore[index]
    require(not validate_prior_art_schema(d18)[0], "Negative control: mismatched arXiv URL vs arxiv_id")

    d19 = copy_pa()
    d19["exact_match"] = True
    require(not validate_prior_art_schema(d19)[0], "Negative control: contradictory exact_match=True & no_exact_duplicate=True")

    d20 = copy_pa()
    d20["primary_sources"].append(dict(d20["primary_sources"][0]))  # type: ignore[union-attr,index]
    require(not validate_prior_art_schema(d20)[0], "Negative control: duplicate primary_sources entry")

    d21 = copy_pa()
    d21["extra_unexpected_key"] = 1
    require(not validate_prior_art_schema(d21)[0], "Negative control: extra root key rejected")

    d22 = copy_pa()
    d22["evidence"][0]["url"] = "https://example.com/~paper"  # type: ignore[index]
    d22["evidence"][1]["url"] = "https://example.com/%7epaper"  # type: ignore[index]
    require(not validate_prior_art_schema(d22)[0], "Negative control: canonical duplicate evidence URL (~ vs %7e)")

    # Modern arXiv era controls, missing primary-source anchor, rebound json module, expected-side bool
    for bad_aid in ("0703.0001", "1412.00001", "1501.0001"):
        d_aid = copy_pa()
        d_aid["primary_sources"][0]["arxiv_id"] = bad_aid  # type: ignore[index]
        require(not validate_prior_art_schema(d_aid)[0], "Negative control: invalid arXiv era " + bad_aid)

    d23 = copy_pa()
    for anchor_k in ("doi", "arxiv_id", "url"):
        d23["primary_sources"][0].pop(anchor_k, None)  # type: ignore[index,union-attr]
    require(not validate_prior_art_schema(d23)[0], "Negative control: primary_source with zero verifiable anchors rejected")

    require(len(scan_source_ast("import json\ndecoder = json\ndecoder.loads('{}')\n")) > 0, "Negative control: rebound json module rejected by AST scanner")

    # check_expected_counts negative controls (tampered count + bool True masquerading as int 1 on either side)
    rej_cnt1 = False
    try:
        check_expected_counts({"a": 2}, {"a": 1})
    except ValueError:
        rej_cnt1 = True
    require(rej_cnt1, "Negative control: check_expected_counts rejects mismatched count")

    rej_cnt2 = False
    try:
        check_expected_counts({"a": True}, {"a": 1})  # type: ignore[dict-item]
    except ValueError:
        rej_cnt2 = True
    require(rej_cnt2, "Negative control: check_expected_counts rejects bool True on observed side")

    rej_cnt3 = False
    try:
        check_expected_counts({"a": 1}, {"a": True})  # type: ignore[dict-item]
    except ValueError:
        rej_cnt3 = True
    require(rej_cnt3, "Negative control: check_expected_counts rejects bool True on expected side")

    # 6. Mathematical boundary violation negative controls
    # Theorem 1: false claim that b2 = 47/100 converges at n=3, r=3
    require(thm1_q3_sign(F(47, 100), F(3)) == -1, "Negative control: b2=47/100 fails convergence at n=3, r=3")
    # Theorem 4: false claim that standard Adam period-2 is stable at tau = 38.2 > 13673160/358811
    tau_bad = F(382, 10)
    rho_bad = F(1) - div_f(F(38), tau_bad)
    j4_bad = (F(1) - F(9, 10)) * (F(1) - F(9, 10) * F(999, 1000)) - F(2) * rho_bad * F(9, 10) * (F(1) + F(999, 1000))
    require(j4_bad < F(0), "Negative control: standard Adam period-2 is unstable at tau = 38.2")


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 1,
    "0_prior_art_json": 39,
    "1_theorem1_finite_sum_phase_boundary": 413,
    "2_theorem2_adamw_vs_adaml2": 194,
    "3_theorem3_pep_ldlt_and_overshoot": 109,
    "4_theorem4_local_and_period2_bifurcations": 885,
    "5_theorem5_multiway_separations": 328,
    "6_negative_controls": 75,
}


def check_expected_counts(got: dict[str, int], expected: dict[str, int]) -> None:
    if (
        type(got) is not dict
        or type(expected) is not dict
        or not all(type(k) is str and type(v) is int for k, v in got.items())
        or not all(type(k) is str and type(v) is int for k, v in expected.items())
        or got != expected
    ):
        raise ValueError(
            "Section count mismatch: got "
            + str(got)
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

    check_expected_counts(COUNTS.sections, EXPECTED_COUNTS)

    print("ALL VERIFICATION CHECKS PASSED.")
    for sec, cnt in COUNTS.sections.items():
        print(f"  {sec}: {cnt} exact checks")
    print(f"  TOTAL: {COUNTS.total()} exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
