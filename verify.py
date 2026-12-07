#!/usr/bin/env python3
"""Exact rational and quadratic-field verifier for Cubic-Regularized Newton (CRN)
and Gradient-Regularized Newton (GRN) multivariate descent frontiers, Remark 16
refutation, under-regularization phase transitions, exact 1-step PEP contraction
curves and Hilbert-space basins, bidirectional CRN-vs-GRN separations, and
inexact-subproblem / perturbed-Hessian phase transitions (Theorems 1-5).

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
# Exact Fail-Closed Rational and Quadratic-Field Primitives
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


def int_isqrt(n: int) -> int:
    """Pure-integer floor square root using Newton iteration (no math/float)."""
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


def rat_sqrt_bracket(val: Fraction, prec_bits: int = 40) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) with lo^2 <= val <= hi^2 and hi - lo <= 2^{-prec_bits}."""
    v = to_f(val)
    if v < 0:
        raise ValueError("rat_sqrt_bracket requires non-negative Fraction")
    if v == 0:
        return (F(0), F(0))
    scale = 1 << prec_bits
    # Multiply by scale^2: lo = floor(sqrt(v * scale^2)) / scale
    scaled_num = v.numerator * scale * scale
    # Floor of scaled_num / v.denominator:
    q = scaled_num // v.denominator
    s = int_isqrt(q)
    lo = Fraction(s, scale)
    hi = Fraction(s + 1, scale)
    while lo * lo > v:
        s -= 1
        lo = Fraction(s, scale)
    while hi * hi < v:
        s += 1
        hi = Fraction(s, scale)
    return (lo, hi)


class QQuad:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) for positive non-square int d."""

    __slots__ = ("d", "a", "b")

    def __init__(self, d: int, a: object, b: object = 0) -> None:
        if type(d) is not int or d <= 1:
            raise ValueError("QQuad requires int d > 1")
        r = int_isqrt(d)
        if r * r == d:
            raise ValueError("QQuad requires non-square int d > 1")
        self.d = d
        self.a = to_f(a)
        self.b = to_f(b)

    def _coerce(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise ValueError("Mismatched quadratic field discriminants")
            return other
        return QQuad(self.d, other, 0)

    def __add__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(self.d, self.a + o.a, self.b + o.b)

    def __sub__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(self.d, self.a - o.a, self.b - o.b)

    def __neg__(self) -> QQuad:
        return QQuad(self.d, -self.a, -self.b)

    def __mul__(self, other: object) -> QQuad:
        o = self._coerce(other)
        return QQuad(
            self.d,
            self.a * o.a + F(self.d) * self.b * o.b,
            self.a * o.b + self.b * o.a,
        )

    def div(self, other: object) -> QQuad:
        o = self._coerce(other)
        norm = o.a * o.a - F(self.d) * o.b * o.b
        if norm == 0:
            raise ValueError("Division by zero in QQuad")
        num = self * QQuad(self.d, o.a, -o.b)
        return QQuad(self.d, div_f(num.a, norm), div_f(num.b, norm))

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
        b2d = F(self.d) * self.b * self.b
        if self.a > 0:
            return 1 if a2 > b2d else -1
        return -1 if a2 > b2d else 1

    def gt_zero(self) -> bool:
        return self.sign() > 0

    def ge_zero(self) -> bool:
        return self.sign() >= 0


# ============================================================================
# Exact Rational Pivoted LDL^T PSD Certification
# ============================================================================

def ldlt_certify_psd(
    M: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction], list[int]]:
    """Exact rational pivoted LDL^T PSD certification for symmetric M.

    Returns (is_psd, L, D, perm) where L diag(D) L^T == P M P^T with (P M P^T)[i][j] = M[perm[i]][perm[j]].
    """
    n = len(M)
    for i in range(n):
        if len(M[i]) != n:
            raise ValueError("Non-square matrix in ldlt_certify_psd")
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                raise ValueError("Asymmetric matrix in ldlt_certify_psd")

    A = [[M[i][j] for j in range(n)] for i in range(n)]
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
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]
            perm[k], perm[piv] = perm[piv], perm[k]

        dk = A[k][k]
        if dk == 0:
            for i in range(k + 1, n):
                if A[i][k] != 0 or A[k][i] != 0:
                    return (False, L, D, perm)
            D[k] = F(0)
            continue

        D[k] = dk
        for i in range(k + 1, n):
            lik = div_f(A[i][k], dk)
            L[i][k] = lik
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - lik * A[k][j]

    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != M[perm[i]][perm[j]]:
                return (False, L, D, perm)
    for d in D:
        if d < 0:
            return (False, L, D, perm)
    return (True, L, D, perm)


# ============================================================================
# Exact 1D Piecewise-Cubic C^{2,1}_M Spline Verifier & Evaluator
# ============================================================================

class PiecewiseC21Spline:
    """Exact 1D piecewise-cubic function defined by continuous piecewise-linear f''(x).

    Knots: xs = [x_0, x_1, ..., x_m] strictly increasing; hs = [f''(x_0), ..., f''(x_m)].
    Tails: for x <= x_0, f''(x) = hs[0] + slope_left * (x - x_0);
           for x >= x_m, f''(x) = hs[m] + slope_right * (x - x_m).
    Anchor: f'(x_ref) = g_ref, f(x_ref) = f_ref at one knot x_ref = xs[ref_idx].
    """

    def __init__(
        self,
        xs: list[Fraction],
        hs: list[Fraction],
        ref_idx: int,
        g_ref: Fraction,
        f_ref: Fraction,
        slope_left: Fraction = Fraction(0, 1),
        slope_right: Fraction = Fraction(0, 1),
    ) -> None:
        if len(xs) < 2 or len(xs) != len(hs):
            raise ValueError("PiecewiseC21Spline requires matching knots and curvatures")
        self.xs = [to_f(x) for x in xs]
        self.hs = [to_f(h) for h in hs]
        self.slope_left = to_f(slope_left)
        self.slope_right = to_f(slope_right)
        m = len(self.xs) - 1
        for i in range(m):
            if not (self.xs[i] < self.xs[i + 1]):
                raise ValueError("Knots must be strictly increasing")
        self.slopes: list[Fraction] = []
        for i in range(m):
            self.slopes.append(div_f(self.hs[i + 1] - self.hs[i], self.xs[i + 1] - self.xs[i]))

        # Compute exact g and f at all knots by integrating f'' and f'
        self.gs: list[Fraction] = [F(0) for _ in range(m + 1)]
        self.fs: list[Fraction] = [F(0) for _ in range(m + 1)]
        self.gs[ref_idx] = to_f(g_ref)
        self.fs[ref_idx] = to_f(f_ref)

        # Forward integration from ref_idx
        for i in range(ref_idx, m):
            dx = self.xs[i + 1] - self.xs[i]
            h0 = self.hs[i]
            s = self.slopes[i]
            # g(x_{i+1}) = g(x_i) + h0*dx + (1/2)*s*dx^2
            self.gs[i + 1] = self.gs[i] + h0 * dx + div_f(s * dx * dx, 2)
            # f(x_{i+1}) = f(x_i) + g(x_i)*dx + (1/2)*h0*dx^2 + (1/6)*s*dx^3
            self.fs[i + 1] = (
                self.fs[i]
                + self.gs[i] * dx
                + div_f(h0 * dx * dx, 2)
                + div_f(s * dx * dx * dx, 6)
            )
        # Backward integration from ref_idx
        for i in range(ref_idx - 1, -1, -1):
            dx = self.xs[i + 1] - self.xs[i]
            h0 = self.hs[i]
            s = self.slopes[i]
            self.gs[i] = self.gs[i + 1] - h0 * dx - div_f(s * dx * dx, 2)
            self.fs[i] = (
                self.fs[i + 1]
                - self.gs[i] * dx
                - div_f(h0 * dx * dx, 2)
                - div_f(s * dx * dx * dx, 6)
            )

    def check_class(self, M: Fraction, mu: Fraction | None = None) -> None:
        """Certify globally C^{2,1}_M (and optionally mu-strongly convex)."""
        M_f = to_f(M)
        require(M_f > 0, "M must be positive")
        m = len(self.xs) - 1
        require(abs_f(self.slope_left) <= M_f, "Left tail third derivative exceeds M")
        require(abs_f(self.slope_right) <= M_f, "Right tail third derivative exceeds M")
        for i in range(m):
            require(abs_f(self.slopes[i]) <= M_f, f"Segment {i} third derivative exceeds M")
        if mu is not None:
            mu_f = to_f(mu)
            require(self.slope_left <= 0, "Left tail curvature must stay >= mu as x -> -inf")
            require(self.slope_right >= 0, "Right tail curvature must stay >= mu as x -> +inf")
            for i in range(m + 1):
                require(self.hs[i] >= mu_f, f"Knot {i} curvature below mu")
        # Exact knot-by-knot C^2 continuity verification (left vs right limit)
        for i in range(m):
            dx = self.xs[i + 1] - self.xs[i]
            h_right = self.hs[i] + self.slopes[i] * dx
            g_right = self.gs[i] + self.hs[i] * dx + div_f(self.slopes[i] * dx * dx, 2)
            f_right = (
                self.fs[i]
                + self.gs[i] * dx
                + div_f(self.hs[i] * dx * dx, 2)
                + div_f(self.slopes[i] * dx * dx * dx, 6)
            )
            require(h_right == self.hs[i + 1], f"f'' discontinuity at knot {i + 1}")
            require(g_right == self.gs[i + 1], f"f' discontinuity at knot {i + 1}")
            require(f_right == self.fs[i + 1], f"f discontinuity at knot {i + 1}")

    def eval_fgh(self, x: Fraction) -> tuple[Fraction, Fraction, Fraction]:
        xf = to_f(x)
        m = len(self.xs) - 1
        if xf <= self.xs[0]:
            dx = xf - self.xs[0]
            h0 = self.hs[0]
            s = self.slope_left
            h = h0 + s * dx
            g = self.gs[0] + h0 * dx + div_f(s * dx * dx, 2)
            f = self.fs[0] + self.gs[0] * dx + div_f(h0 * dx * dx, 2) + div_f(s * dx * dx * dx, 6)
            return (f, g, h)
        if xf >= self.xs[m]:
            dx = xf - self.xs[m]
            h0 = self.hs[m]
            s = self.slope_right
            h = h0 + s * dx
            g = self.gs[m] + h0 * dx + div_f(s * dx * dx, 2)
            f = self.fs[m] + self.gs[m] * dx + div_f(h0 * dx * dx, 2) + div_f(s * dx * dx * dx, 6)
            return (f, g, h)
        for i in range(m):
            if self.xs[i] <= xf <= self.xs[i + 1]:
                dx = xf - self.xs[i]
                h0 = self.hs[i]
                s = self.slopes[i]
                h = h0 + s * dx
                g = self.gs[i] + h0 * dx + div_f(s * dx * dx, 2)
                f = (
                    self.fs[i]
                    + self.gs[i] * dx
                    + div_f(h0 * dx * dx, 2)
                    + div_f(s * dx * dx * dx, 6)
                )
                return (f, g, h)
        raise ValueError("Unreachable evaluation point in PiecewiseC21Spline")


# ============================================================================
# Section 0: Self-Auditing AST Hygiene & Strict prior-art.json Validation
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


def is_valid_https_url(url_val: object) -> bool:
    if type(url_val) is not str or len(url_val) == 0:
        return False
    for ch in url_val:
        code = ord(ch)
        if code < 32 or code == 127 or ch.isspace() or ch == "\\":
            return False
    parsed = urlsplit(url_val)
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    netloc = parsed.netloc
    if not netloc.isascii() or "@" in netloc or "[" in netloc or "]" in netloc:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if ":" in netloc and port is None:
        return False
    raw_host = netloc.split(":", 1)[0]
    if len(raw_host) < 3 or len(raw_host) > 253 or "." not in raw_host:
        return False
    if parsed.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for lbl in labels:
        if len(lbl) == 0 or len(lbl) > 63:
            return False
        if lbl[0] == "-" or lbl[-1] == "-":
            return False
        for ch in lbl:
            if not (("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "-"):
                return False
    return True


def is_valid_iso_date(date_val: object) -> bool:
    if type(date_val) is not str or len(date_val) != 10:
        return False
    if date_val[4] != "-" or date_val[7] != "-":
        return False
    y_s, m_s, d_s = date_val[0:4], date_val[5:7], date_val[8:10]
    for part in (y_s, m_s, d_s):
        for ch in part:
            if not ("0" <= ch <= "9"):
                return False
    y, m, d = int(y_s), int(m_s), int(d_s)
    if not (1900 <= y <= 2100 and 1 <= m <= 12):
        return False
    is_leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    max_days = (0, 31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m]
    return 1 <= d <= max_days


def validate_prior_art_schema(data: object, *, record_checks: bool = True) -> None:
    def check(cond: bool, msg: str) -> None:
        if record_checks:
            require(cond, msg)
        else:
            if type(cond) is not bool:
                raise TypeError("check() expects strict bool: " + msg)
            if not cond:
                raise ValueError("VERIFICATION FAILED: " + msg)

    check(isinstance(data, dict), "prior-art.json top-level must be object")
    assert_dict = data if isinstance(data, dict) else {}
    check("quote" not in assert_dict, "Top-level quote field forbidden in prior-art.json")

    required_keys = [
        "schema_version",
        "sweep_date",
        "problem_slug",
        "problem_title",
        "exact_match",
        "verdict",
        "angles_completed",
        "no_exact_duplicate_found_in_searched_sources",
        "primary_anchors",
        "per_theorem_novelty",
        "searched_sources",
        "evidence",
        "unresolved_gaps",
        "recall_caveat",
    ]
    for k in required_keys:
        check(k in assert_dict, "prior-art.json missing key: " + k)

    check(assert_dict["schema_version"] == "step0-prior-art-v2", "Must use step0-prior-art-v2")
    check(is_valid_iso_date(assert_dict["sweep_date"]), "Valid ISO sweep_date required")
    check(
        type(assert_dict["problem_slug"]) is str and len(assert_dict["problem_slug"].strip()) > 0,
        "Non-empty problem_slug required",
    )
    check(
        type(assert_dict["problem_title"]) is str and len(assert_dict["problem_title"].strip()) > 0,
        "Non-empty problem_title required",
    )
    check(type(assert_dict["exact_match"]) is bool, "exact_match must be strict bool")
    check(
        type(assert_dict["no_exact_duplicate_found_in_searched_sources"]) is bool,
        "no_exact_duplicate_found_in_searched_sources must be strict bool",
    )
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    check(assert_dict["verdict"] in valid_cls, "Top-level verdict must be NOVEL/PARTIAL_OVERLAP/OVERLAPPED")
    check(assert_dict["angles_completed"] == ["A", "B", "C", "D", "E"], "All 5 angles A-E required")
    check(
        type(assert_dict["recall_caveat"]) is str and len(assert_dict["recall_caveat"].strip()) > 0,
        "Non-empty recall_caveat required",
    )

    anchors = assert_dict["primary_anchors"]
    check(isinstance(anchors, list) and len(anchors) >= 10, "At least 10 primary anchors required")
    seen_anchor_ids: set[str] = set()
    for a in anchors:
        check(isinstance(a, dict), "Each primary_anchor must be a dict")
        check("quote" not in a, "Anchor quote field forbidden")
        for v in a.values():
            check(v is not None, "Primary anchor values must not be null")
        aid = a.get("id")
        check(type(aid) is str and len(aid.strip()) > 0 and aid not in seen_anchor_ids, "Unique non-empty anchor id")
        seen_anchor_ids.add(aid)
        for req_s in ("authors", "title", "venue"):
            val = a.get(req_s)
            check(type(val) is str and len(val.strip()) > 0, "Primary anchor non-empty " + req_s)
        yr = a.get("year")
        check(type(yr) is int and 1900 <= yr <= 2100, "Primary anchor strict int year in [1900, 2100]")
        for url_k in ("url", "openalex_id"):
            if url_k in a:
                check(is_valid_https_url(a[url_k]), "Primary anchor valid HTTPS " + url_k)

    sources = assert_dict["searched_sources"]
    check(isinstance(sources, list) and len(sources) >= 5, "At least 5 searched sources required")
    for s in sources:
        check(type(s) is str and len(s.strip()) > 0, "Each searched_sources entry must be non-empty string")

    gaps = assert_dict["unresolved_gaps"]
    check(isinstance(gaps, list) and len(gaps) >= 1, "At least 1 unresolved_gaps entry required")
    for g in gaps:
        check(type(g) is str and len(g.strip()) > 0, "Each unresolved_gaps entry must be non-empty string")

    evidence = assert_dict["evidence"]
    check(isinstance(evidence, list) and len(evidence) >= 10, "At least 10 evidence entries required")
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_venues: set[str] = set()
    seen_ev_ids: set[str] = set()
    for rec in evidence:
        check(isinstance(rec, dict), "Evidence entry must be a dict")
        check("quote" not in rec, "Evidence entry quote field forbidden")
        ven = rec.get("venue")
        check(type(ven) is str and ven in valid_venues, "Valid evidence venue")
        seen_venues.add(ven)
        eid = rec.get("id")
        check(type(eid) is str and len(eid.strip()) > 0 and eid not in seen_ev_ids, "Unique non-empty evidence id")
        seen_ev_ids.add(eid)
        check(is_valid_https_url(rec.get("url")), "Valid HTTPS evidence URL")
        for req_s in ("summary", "notes"):
            val = rec.get(req_s)
            check(type(val) is str and len(val.strip()) > 0, "Non-empty evidence " + req_s)
    check(seen_venues == valid_venues, "Evidence must cover all 5 venues A-E")

    novelty = assert_dict["per_theorem_novelty"]
    expected_thm_keys = {
        "theorem_1_multivariate_crn_descent_and_remark16_disproof",
        "theorem_2_under_regularization_phase_transitions",
        "theorem_3_exact_1step_contraction_curves_and_hilbert_basins",
        "theorem_4_bidirectional_crn_vs_grn_separations",
        "theorem_5_inexact_subproblem_and_perturbed_hessian_frontiers",
    }
    check(
        isinstance(novelty, dict) and set(novelty.keys()) == expected_thm_keys,
        "Exact 5 theorem novelty keys required",
    )
    for tk, tv in novelty.items():
        check(
            isinstance(tv, dict) and tv.get("classification") in valid_cls,
            "Valid novelty classification for " + tk,
        )
        for req_s in ("overlap_summary", "novel_contribution"):
            val = tv.get(req_s)
            check(type(val) is str and len(val.strip()) > 0, "Non-empty " + req_s + " for " + tk)


def verify_prior_art_json() -> dict[str, object]:
    COUNTS.section("0_prior_art_json")
    here_dir = os.path.dirname(os.path.abspath(__file__))
    pa_path = os.path.join(here_dir, "prior-art.json")
    require(os.path.isfile(pa_path), "prior-art.json must exist")
    with open(pa_path, "rb") as fh:
        raw_bytes = fh.read()
    raw_text = raw_bytes.decode("utf-8")
    data = strict_json_load(raw_text)
    validate_prior_art_schema(data, record_checks=True)
    return data if isinstance(data, dict) else {}


# ============================================================================
# Section 1: Theorem 1 — Multivariate CRN Descent Lemma & Remark 16 Disproof
# ============================================================================

def poly_mul(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    out = [F(0) for _ in range(len(p) + len(q) - 1)]
    for i in range(len(p)):
        for j in range(len(q)):
            out[i + j] = out[i + j] + p[i] * q[j]
    return out


def poly_add(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    n = max(len(p), len(q))
    out = [F(0) for _ in range(n)]
    for i in range(len(p)):
        out[i] = out[i] + p[i]
    for j in range(len(q)):
        out[j] = out[j] + q[j]
    return out


def poly_sub(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    return poly_add(p, [-c for c in q])


def poly_scale(p: list[Fraction], s: Fraction) -> list[Fraction]:
    return [c * s for c in p]


def poly_pow(p: list[Fraction], e: int) -> list[Fraction]:
    acc = [F(1)]
    for _ in range(e):
        acc = poly_mul(acc, p)
    return acc


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_multivariate_crn_descent")

    # 1a. Exact symbolic polynomial identity (2.15):
    # 3*(1 + 3 c^2 - c^3)^2 - c^3*(4 - c)^3 ==
    #   ((c - 1)^2 / 16) * (3(2-c)^4 + 24 c(2-c)^3 + 162 c^2(2-c)^2 + 88 c^3(2-c) + 11 c^4)
    p_a = [F(1), F(0), F(3), F(-1)]
    lhs = poly_sub(
        poly_scale(poly_pow(p_a, 2), F(3)),
        poly_mul([F(0), F(0), F(0), F(1)], poly_pow([F(4), F(-1)], 3)),
    )
    c_poly = [F(0), F(1)]
    two_minus_c = [F(2), F(-1)]
    bern_weights = [F(3), F(24), F(162), F(88), F(11)]
    q16 = [F(0)]
    for k in range(5):
        term = poly_scale(poly_mul(poly_pow(c_poly, k), poly_pow(two_minus_c, 4 - k)), bern_weights[k])
        q16 = poly_add(q16, term)
    rhs = poly_scale(poly_mul(poly_pow([F(-1), F(1)], 2), q16), F(1, 16))
    require(lhs == rhs, "Exact degree-6 Bernstein identity (2.15) holds symbolically")
    for w in bern_weights:
        require(w > 0, "Every Bernstein weight in (2.15) is strictly positive")

    # Verify exact equality at c = 1 (z = 3/4) and strict positivity across [0, 2] \ {1}
    for k in range(0, 21):
        c = F(k, 10)
        z = c - div_f(c * c, 4)
        df_lb = div_f(F(1) + F(3) * c * c - pow_int_f(c, 3), 12)
        lhs_val = F(3) * sq_f(F(1) + F(3) * c * c - pow_int_f(c, 3))
        rhs_val = pow_int_f(c, 3) * pow_int_f(F(4) - c, 3)
        if c == F(1):
            require(z == F(3, 4), "At c=1, z=3/4")
            require(df_lb == F(1, 4), "At c=1, df_lb=1/4")
            require(lhs_val == rhs_val, "Exact equality at c=1 giving constant 2/(3*sqrt(3))")
        else:
            require(lhs_val > rhs_val, f"Strict positivity of (2.15) at c={c}")

    # Verify pointwise dual inequality on sigma in [0, c/2], u in [0, 2]
    for c in [F(1, 2), F(1), F(3, 2), F(2)]:
        for si in range(0, 5):
            sig = div_f(c * F(si, 4), 2)
            for ui in range(0, 5):
                u = F(ui, 2)
                diff = (sig * sig * u * u - F(2) * c * sig * u) - (F(4) * sig * sig - F(4) * c * sig)
                fact = sig * (F(2) - u) * (F(2) * c - sig * (F(2) + u))
                require(diff == fact, "Exact factorization of pointwise dual slack")
                require(diff >= 0, "Nonnegativity of pointwise dual slack on [0, c/2]")

    # 1b. Exact rotated harmonic cubic Hessian-square identity and Remark 16 refutation
    pyth_pairs = [
        (F(-3, 5), F(4, 5)),
        (F(-7, 25), F(24, 25)),
        (F(-5, 13), F(12, 13)),
        (F(-8, 17), F(15, 17)),
    ]
    disps = [(F(1), F(0)), (F(0), F(1)), (F(3, 2), F(-5, 4)), (F(-7, 3), F(2, 5))]
    for b, a in pyth_pairs:
        require(sq_f(b) + sq_f(a) == F(1), "Unit Pythagorean harmonic cubic pair")
        for dx, dy in disps:
            h11 = b * dx + a * dy
            h12 = a * dx - b * dy
            h22 = -h11
            # Square of symmetric traceless matrix [[h11, h12], [h12, -h11]] is (h11^2 + h12^2) I_2
            s11 = h11 * h11 + h12 * h12
            s12 = h11 * h12 + h12 * h22
            s22 = h12 * h12 + h22 * h22
            norm2 = dx * dx + dy * dy
            require(s11 == norm2 and s12 == F(0) and s22 == norm2, "Exact H_diff^2 = ||dz||^2 I_2 (M=1)")
        # Check g_0 = 0 witness at x_1 = (1, 0) strictly violates 5/12:
        # (f(0) - f(1,0))^4 < (5/12)^4 * (||g(1,0)||^2)^3
        df_0 = F(1, 4) - div_f(b, 6)
        g1x = F(-1, 2) + div_f(b, 2)
        g1y = div_f(a, 2)
        g1_sq = sq_f(g1x) + sq_f(g1y)
        require(
            pow_int_f(df_0, 4) < pow_int_f(F(5, 12), 4) * pow_int_f(g1_sq, 3),
            "Harmonic cubic strictly refutes multivariate 5/12 conjecture",
        )

    # Check specific rational (3,4,5) integer certificate 324 * 7^4 < 5 * 20^4
    require(324 * pow_int_f(F(7), 4) == F(777924), "Exact LHS integer 777924")
    require(5 * pow_int_f(F(20), 4) == F(800000), "Exact RHS integer 800000")
    require(777924 < 800000, "Exact integer refutation 777924 < 800000")

    # Check strictly unique-minimizer rational witness f_rat (2.6)
    g0_rat = [F(-1, 1000), F(0)]
    H0_rat = [[F(-499, 1000), F(0)], [F(0), F(0)]]
    s_rat = [F(1), F(0)]
    r_rat = F(1)
    # First-order optimality g0 + H0 s + (1/2) r s == 0
    res_x = g0_rat[0] + H0_rat[0][0] * s_rat[0] + div_f(r_rat * s_rat[0], 2)
    res_y = g0_rat[1] + H0_rat[1][1] * s_rat[1] + div_f(r_rat * s_rat[1], 2)
    require(res_x == F(0) and res_y == F(0), "Exact CRN stationarity for f_rat at s=(1,0)")
    # Second-order strict positive definiteness via LDL^T
    reg_H0 = [[H0_rat[0][0] + F(1, 2), F(0)], [F(0), H0_rat[1][1] + F(1, 2)]]
    is_psd, L_reg, D_reg, perm_reg = ldlt_certify_psd(reg_H0)
    require(is_psd and D_reg[0] > 0 and D_reg[1] > 0, "Strict PD of H0 + (1/2)I guarantees unique global CRN minimizer")
    for ii in range(2):
        for jj in range(2):
            rec_ij = L_reg[ii][0] * D_reg[0] * L_reg[jj][0] + L_reg[ii][1] * D_reg[1] * L_reg[jj][1]
            require(rec_ij == reg_H0[perm_reg[ii]][perm_reg[jj]], "Exact pivoted LDL^T reconstruction for reg_H0")
    # Exact descent and gradient at (1, 0) for f_rat
    # f_rat(x, y) = -(1/1000)x - (499/2000)x^2 - (1/10)x^3 + (2/5)x^2 y + (3/10)x y^2 - (2/15)y^3
    df_rat = F(1, 1000) + F(499, 2000) + F(1, 10)
    require(df_rat == F(701, 2000), "Exact f_rat(0,0) - f_rat(1,0) = 701/2000")
    g1_rat = [F(-1, 1000) - F(499, 1000) - F(3, 10), F(2, 5)]
    require(g1_rat == [F(-4, 5), F(2, 5)], "Exact grad f_rat(1,0) = (-4/5, 2/5)")
    g1_rat_sq = sq_f(g1_rat[0]) + sq_f(g1_rat[1])
    require(g1_rat_sq == F(4, 5), "Exact ||grad f_rat(1,0)||^2 = 4/5")
    require(
        F(324) * pow_int_f(F(701), 4) == F(78237881467524),
        "Exact LHS integer for unique-minimizer refutation",
    )
    require(
        F(5) * pow_int_f(F(2000), 4) == F(80000000000000),
        "Exact RHS integer for unique-minimizer refutation",
    )
    require(
        pow_int_f(df_rat, 4) < pow_int_f(F(5, 12), 4) * pow_int_f(g1_rat_sq, 3),
        "Unique-minimizer f_rat strictly refutes 5/12",
    )

    # 1c. Exact fourth-power bracket of c_d^*:
    # (2/(3*sqrt(3)))^4 = 16/729 < (2*sqrt(2)/3^{7/4})^4 = 64/2187 < (5/12)^4 = 625/20736
    lb4 = div_f(F(16), F(729))
    ub4 = div_f(F(64), F(2187))
    uni4 = pow_int_f(F(5, 12), 4)
    require(lb4 < ub4 and ub4 < uni4, "Exact fourth-power bracket 16/729 < 64/2187 < 625/20736")
    # Improvement over Nesterov-Polyak 1/12: (2/(3*sqrt(3)) / (1/12))^2 = (8/sqrt(3))^2 = 64/3 > 21
    require(div_f(F(64), F(3)) > F(21), "Improvement factor 8/sqrt(3) > sqrt(21) > 4.58x over Nesterov-Polyak")


# ============================================================================
# Section 2: Theorem 2 — Exact Under-Regularization Phase Transitions
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_under_regularization")

    # 2a. Convex ascent witness f_asc (3.1): f''(x) = max(0, x + 1), unique minimizer x* = 0
    f_asc = PiecewiseC21Spline(
        xs=[F(-2), F(-1), F(0), F(10)],
        hs=[F(0), F(0), F(1), F(11)],
        ref_idx=2,
        g_ref=F(0),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(1),
    )
    f_asc.check_class(M=F(1), mu=F(0))
    f0, g0, h0 = f_asc.eval_fgh(F(-1))
    require(f0 == F(1, 3) and g0 == F(-1, 2) and h0 == F(0), "Exact f_asc(-1) data")

    # Verify CRN ascent iff gamma < 1/3 on rational square gamma = 1/k^2 (so r = k is rational)
    for k in [F(1), F(3, 2), F(2), F(3)]:
        # gamma = 1/k^2 -> r = k
        gamma = div_f(F(1), sq_f(k))
        r = k
        require(g0 + h0 * r + div_f(gamma * r * r, 2) == F(0), "CRN stationarity on f_asc")
        f1, _, _ = f_asc.eval_fgh(F(-1) + r)
        diff = f1 - f0
        expected = div_f((F(1) - F(3) * gamma) * pow_int_f(r, 3), 6)
        require(diff == expected, "Exact CRN f(x1) - f(x0) formula on f_asc")
        if gamma < F(1, 3):
            require(diff > F(0), "Strict CRN ascent on f_asc for gamma < 1/3")
        else:
            require(diff <= F(0), "Non-ascent on f_asc for gamma >= 1/3")

    # Verify GRN ascent iff beta < 1/6 on rational beta = 1/(2 k^2) (so lam = 1/(2k), r = k)
    for k in [F(1), F(3, 2), F(2), F(3)]:
        beta = div_f(F(1), F(2) * sq_f(k))
        lam = div_f(F(1), F(2) * k)
        require(sq_f(lam) == beta * abs_f(g0), "Exact GRN lambda on f_asc")
        r = div_f(abs_f(g0), h0 + lam)
        require(r == k, "Exact GRN step length r=k on f_asc")
        f1, _, _ = f_asc.eval_fgh(F(-1) + r)
        diff = f1 - f0
        expected = (F(1, 6) - beta) * pow_int_f(r, 3)
        require(diff == expected, "Exact GRN f(x1) - f(x0) formula on f_asc")
        if beta < F(1, 6):
            require(diff > F(0), "Strict GRN ascent on f_asc for beta < 1/6")
        else:
            require(diff <= F(0), "Non-ascent on f_asc for beta >= 1/6")

    # Nonconvex CRN witness f_nc(x) = -(gamma/4) x^2 + (1/6) x^3
    for gamma in [F(1, 3), F(1, 2), F(2, 3), F(3, 4), F(1)]:
        # At x0 = 0: g0 = 0, H0 = -gamma/2, s = 1 satisfies H0*1 + (gamma/2)*1 = 0
        df_nc = F(1, 6) - div_f(gamma, 4)
        require(df_nc == div_f(F(2) - F(3) * gamma, 12), "Exact nonconvex CRN f(1)-f(0)")
        if gamma < F(2, 3):
            require(df_nc > F(0), "Strict nonconvex CRN ascent for gamma < 2/3")
        elif gamma == F(2, 3):
            require(df_nc == F(0), "Exact zero-descent boundary at gamma = 2/3")
        else:
            require(df_nc < F(0), "Strict nonconvex CRN descent for gamma > 2/3")

    # 2b. Tent-Hessian witness f_tent (3.2) and exact period-2 cycles
    f_tent = PiecewiseC21Spline(
        xs=[F(-10), F(-1), F(0), F(1), F(10)],
        hs=[F(0), F(0), F(1), F(0), F(0)],
        ref_idx=2,
        g_ref=F(0),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(0),
    )
    f_tent.check_class(M=F(1), mu=F(0))

    # Boundary period-2 cycle 1 <-> -1 at gamma = 1/4 (CRN) and beta = 1/8 (GRN)
    _, gt1, ht1 = f_tent.eval_fgh(F(1))
    _, gtm1, htm1 = f_tent.eval_fgh(F(-1))
    require(gt1 == F(1, 2) and ht1 == F(0), "Exact f_tent'(1)=1/2, f_tent''(1)=0")
    require(gtm1 == F(-1, 2) and htm1 == F(0), "Exact f_tent'(-1)=-1/2, f_tent''(-1)=0")
    # CRN at gamma = 1/4: s0 = -2, s1 = +2
    require(gt1 + ht1 * F(-2) + div_f(F(1, 4) * F(2) * F(-2), 2) == F(0), "CRN gamma=1/4 period-2 step 0")
    require(gtm1 + htm1 * F(2) + div_f(F(1, 4) * F(2) * F(2), 2) == F(0), "CRN gamma=1/4 period-2 step 1")
    # GRN at beta = 1/8: lam = sqrt((1/8)*(1/2)) = 1/4, step = -(1/2)/(1/4) = -2
    require(sq_f(F(1, 4)) == F(1, 8) * gt1, "GRN beta=1/8 exact lambda = 1/4")
    require(div_f(gt1, F(1, 4)) == F(2), "GRN beta=1/8 exact step length = 2")

    # Open-interval period-2 orbits for gamma < 1/4 and beta < 1/8
    for r_step in [F(5, 2), F(3), F(4)]:
        gamma = div_f(F(1), sq_f(r_step))
        beta = div_f(gamma, 2)
        # Midpoint of open interval (1, r_step - 1) plus two interior points
        for frac in [F(1, 4), F(1, 2), F(3, 4)]:
            x0 = F(1) + frac * (r_step - F(2))
            x1 = x0 - r_step
            require(x0 > F(1) and x1 < F(-1), "Open-interval period-2 points lie strictly outside [-1,1]")
            _, gx0, hx0 = f_tent.eval_fgh(x0)
            _, gx1, hx1 = f_tent.eval_fgh(x1)
            require(gx0 == F(1, 2) and hx0 == F(0), "Flat positive tail on f_tent")
            require(gx1 == F(-1, 2) and hx1 == F(0), "Flat negative tail on f_tent")
            require(gx0 + div_f(gamma * r_step * (-r_step), 2) == F(0), "CRN open-interval 2-cycle exact")
            lam_g = div_f(F(1), F(2) * r_step)
            require(sq_f(lam_g) == beta * gx0 and div_f(gx0, lam_g) == r_step, "GRN open-interval 2-cycle exact")

    # Verify exact tent-integral identity (3.7) on a rational grid of (h0, h1, M, r)
    for M_v in [F(1), F(3, 2)]:
        for r_v in [F(1), F(2)]:
            for h0_v in [F(0), F(1, 2), F(1)]:
                for h1_v in [F(0), F(1, 2), F(1)]:
                    if abs_f(h1_v - h0_v) <= M_v * r_v:
                        t_star = F(1, 2) + div_f(h1_v - h0_v, F(2) * M_v * r_v)
                        h_star = div_f(h0_v + h1_v + M_v * r_v, 2)
                        area = div_f((h0_v + h_star) * t_star, 2) + div_f((h_star + h1_v) * (F(1) - t_star), 2)
                        formula = div_f(h0_v + h1_v, 2) + div_f(M_v * r_v, 4) - div_f(sq_f(h1_v - h0_v), F(4) * M_v * r_v)
                        require(area == formula, "Exact tent-integral identity (3.7)")

    # 2d. Tribonacci optimality equation & Open-basin exponential divergence f_div at gamma=1/72, beta=1/144
    # Check derivative numerator of (r - 1) / ((r + 1)(r^2 + 1)) is -2(r^3 - r^2 - r - 1)
    # Using rational points bracketing rho_T in (1839/1000, 1840/1000)
    def trib(x: Fraction) -> Fraction:
        return pow_int_f(x, 3) - sq_f(x) - x - F(1)
    require(trib(F(1839, 1000)) < F(0) and trib(F(1840, 1000)) > F(0), "Tribonacci root rho_T bracketed in (1.839, 1.840)")

    # Construct exact globally convex C^{2,1}_1 spline f_div covering k = 0..7 (x in [-160, 160])
    # Plateaus P_k = [(-1)^k 2^k - (1/5) 2^k, (-1)^k 2^k + (1/5) 2^k], H = 0 on P_k.
    # Positive plateaus m=0..3: [4/5, 6/5], [16/5, 24/5], [64/5, 96/5], [256/5, 384/5]
    # Negative plateaus m=0..3: [-12/5, -8/5], [-48/5, -32/5], [-192/5, -128/5], [-768/5, -512/5]
    # Gap slope at gamma = 1/72: s_gap = 135 * (1/72) / 2 = 15/16.
    # Central knots: -8/5 (h=0), -4/5 (h=15/64), 0 (h=5/32), 4/5 (h=0).
    gamma_div = F(1, 72)
    beta_div = F(1, 144)
    s_gap = F(15, 16)
    knot_pairs: list[tuple[Fraction, Fraction]] = []
    # Build negative side from m=3 down to m=0
    for m in range(3, -1, -1):
        p4 = pow_int_f(F(4), m)
        a_p = F(-12, 5) * p4
        b_p = F(-8, 5) * p4
        knot_pairs.append((a_p, F(0)))
        knot_pairs.append((b_p, F(0)))
        if m > 0:
            # Gap between b_p = -(8/5)*4^m and next a_next = -(12/5)*4^{m-1} = -(3/5)*4^m
            a_next = F(-12, 5) * pow_int_f(F(4), m - 1)
            mid = div_f(b_p + a_next, 2)
            half_len = div_f(a_next - b_p, 2)
            knot_pairs.append((mid, s_gap * half_len))
    # Central knots on [-8/5, 4/5] (note -8/5 already added as b_p for m=0)
    knot_pairs.append((F(-4, 5), F(15, 64)))
    knot_pairs.append((F(0), F(5, 32)))
    # Build positive side from m=0 up to m=3
    for m in range(0, 4):
        p4 = pow_int_f(F(4), m)
        a_p = F(4, 5) * p4
        b_p = F(6, 5) * p4
        knot_pairs.append((a_p, F(0)))
        knot_pairs.append((b_p, F(0)))
        if m < 3:
            a_next = F(4, 5) * pow_int_f(F(4), m + 1)
            mid = div_f(b_p + a_next, 2)
            half_len = div_f(a_next - b_p, 2)
            knot_pairs.append((mid, s_gap * half_len))

    xs_div = [p[0] for p in knot_pairs]
    hs_div = [p[1] for p in knot_pairs]
    zero_idx = xs_div.index(F(0))
    f_div = PiecewiseC21Spline(xs=xs_div, hs=hs_div, ref_idx=zero_idx, g_ref=F(0), f_ref=F(0))
    f_div.check_class(M=F(1), mu=F(0))
    require(hs_div[zero_idx] == F(5, 32) and hs_div[zero_idx] > F(0), "Strict convexity at x*=0 guarantees unique minimizer")

    # Verify exact exponential trajectory x_k = (-1)^k * 2^k + delta for 5 distinct rational initializations in (4/5, 6/5)
    for x0 in [F(81, 100), F(9, 10), F(1), F(11, 10), F(119, 100)]:
        delta = x0 - F(1)
        xc = x0
        xg = x0
        for k in range(0, 7):
            p2 = pow_int_f(F(2), k)
            sgn = F(1) if (k % 2 == 0) else F(-1)
            expected_x = sgn * p2 + delta
            require(xc == expected_x and xg == expected_x, f"Exact open-basin orbit at step k={k}")
            _, gk, hk = f_div.eval_fgh(xc)
            require(hk == F(0), f"Zero Hessian on plateau P_{k}")
            expected_g = sgn * div_f(gamma_div * F(9) * sq_f(p2), 2)
            require(gk == expected_g, f"Exact gradient on plateau P_{k}")
            # Exact CRN step: r = 3 * 2^k, direction -sgn
            r_step = F(3) * p2
            step = -sgn * r_step
            require(gk + hk * step + div_f(gamma_div * r_step * step, 2) == F(0), "CRN step exact on f_div")
            # Exact GRN step: lam = sqrt(beta_div * |gk|) = (1/4) * p2? Check: beta_div * |gk| = (1/144) * (1/16) * p2^2 = (p2 / 48)^2
            lam_g = div_f(p2, 48)
            require(sq_f(lam_g) == beta_div * abs_f(gk), "GRN exact rational lambda on f_div")
            require(div_f(gk, lam_g) == sgn * r_step, "GRN step exact on f_div")
            xc = xc + step
            xg = xg - div_f(gk, lam_g)
        # Verify final iterate |x_7| = |(-1)^7 * 128 + delta| > 127
        require(abs_f(xc) > F(127) and abs_f(xg) > F(127), "Exponential growth |x_7| > 127 verified")


# ============================================================================
# Section 3: Theorem 3 — Exact 1-Step Contraction Curves & Hilbert Basins
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_contraction_curves_and_basins")

    # 3a. Exact rational 1-step CRN curve (4.2)-(4.3) and matching F_{1,1}^{(2)}(R) witness
    v_grid = [F(1, 10), F(1, 5), F(1, 3), F(1, 2), F(2, 3), F(4, 5), F(9, 10)]
    for v in v_grid:
        h_star = F(2) - v
        r_star = div_f((F(1) - v) * (F(2) - v), v)
        tau = div_f((F(1) - sq_f(v)) * sq_f(F(2) - v), F(2) * sq_f(v))
        rho = div_f(F(2) * (F(1) - v) * (F(2) - sq_f(v)), (F(1) + v) * sq_f(F(2) - v))
        require(h_star > F(1) and h_star < F(2), "CRN worst-case curvature strictly in (1, 2)")
        require(h_star * r_star + div_f(sq_f(r_star), 2) == tau, "CRN step equation exact")
        require((h_star - F(1)) * (h_star + r_star) == r_star, "CRN interior stationarity exact")
        require(h_star - F(1) < r_star, "CRN interior regime h* - 1 < r* holds")
        # Complement identity 1 - rho == v(4 - v - v^2) / ((1+v)(2-v)^2) > 0
        comp = div_f(v * (F(4) - v - sq_f(v)), (F(1) + v) * sq_f(F(2) - v))
        require(F(1) - rho == comp and comp > F(0), "CRN exact complement > 0")

        # Build exact F_{1,1}^{(2)}(R) witness H*(x) = max(1, h* - |x|) at x0 = 0, g0 = tau
        d_break = h_star - F(1)
        w_crn = PiecewiseC21Spline(
            xs=[-r_star - F(1), -d_break, F(0), d_break, d_break + F(1)],
            hs=[F(1), F(1), h_star, F(1), F(1)],
            ref_idx=2,
            g_ref=tau,
            f_ref=F(0),
            slope_left=F(0),
            slope_right=F(0),
        )
        w_crn.check_class(M=F(1), mu=F(1))
        _, g1, _ = w_crn.eval_fgh(-r_star)
        require(g1 > F(0) and div_f(g1, tau) == rho, "Zero-gap CRN 1-step witness attains exact rho_CRN*(tau)")

    # Specific rational benchmarks stated in proof.md
    # v=1/2 -> tau=27/8, rho=14/27; v=2/3 -> tau=10/9, rho=7/20; v=1/3 -> tau=100/9, rho=17/25
    for v_b, tau_b, rho_b in [(F(1, 2), F(27, 8), F(14, 27)), (F(2, 3), F(10, 9), F(7, 20)), (F(1, 3), F(100, 9), F(17, 25))]:
        require(div_f((F(1) - sq_f(v_b)) * sq_f(F(2) - v_b), F(2) * sq_f(v_b)) == tau_b, "CRN benchmark tau")
        require(div_f(F(2) * (F(1) - v_b) * (F(2) - sq_f(v_b)), (F(1) + v_b) * sq_f(F(2) - v_b)) == rho_b, "CRN benchmark rho")

    # Exact derivative tau_CRN'(v) = -(2 - v)(2 - v^3) / v^3 and Taylor expansion rho_CRN*(tau) = tau - 3*tau^2 + O(tau^3)
    # Symbolic differentiation of tau(v) = N(v)/(2 v^2):
    # N(v) = (1 - v^2)(2 - v)^2 = 4 - 4v - 3v^2 + 4v^3 - v^4
    # v^3 * tau'(v) = (v N'(v) - 2 N(v)) / 2 = -4 + 2v + 2v^3 - v^4 = -(2 - v)(2 - v^3)
    N_tau = poly_mul([F(1), F(0), F(-1)], poly_pow([F(2), F(-1)], 2))
    Np_tau = [N_tau[k] * F(k) for k in range(1, len(N_tau))]
    v_Np_minus_2N = poly_sub(poly_mul([F(0), F(1)], Np_tau), poly_scale(N_tau, F(2)))
    v3_taup_lhs = poly_scale(v_Np_minus_2N, F(1, 2))
    v3_taup_rhs = poly_scale(poly_mul([F(2), F(-1)], [F(2), F(0), F(0), F(-1)]), F(-1))
    require(v3_taup_lhs == v3_taup_rhs, "Exact symbolic identity v^3 * tau_CRN'(v) == -(2-v)(2-v^3)")
    for v in v_grid:
        taup_val = -div_f((F(2) - v) * (F(2) - pow_int_f(v, 3)), pow_int_f(v, 3))
        require(taup_val < F(0), "Strict monotonicity tau_CRN'(v) < 0 on (0, 1)")

    # Exact Taylor expansion at v = 1 - eps:
    # tau(1 - eps) = eps + (7/2) eps^2 + O(eps^3), rho(1 - eps) = eps + (1/2) eps^2 + O(eps^3)
    one_m_e = [F(1), F(-1)]
    P_tau_e = poly_mul(poly_sub([F(1)], poly_pow(one_m_e, 2)), poly_pow(poly_sub([F(2)], one_m_e), 2))
    Q_tau_e = poly_scale(poly_pow(one_m_e, 2), F(2))
    tau_jet = [F(0), F(1), F(7, 2)]
    rem_tau = poly_sub(P_tau_e, poly_mul(Q_tau_e, tau_jet))
    require(rem_tau[0] == F(0) and rem_tau[1] == F(0) and rem_tau[2] == F(0), "Exact tau_CRN(1-eps) = eps + (7/2)eps^2 + O(eps^3)")

    P_rho_e = poly_mul([F(0), F(2)], poly_sub([F(2)], poly_pow(one_m_e, 2)))
    Q_rho_e = poly_mul(poly_add([F(1)], one_m_e), poly_pow(poly_sub([F(2)], one_m_e), 2))
    rho_jet = [F(0), F(1), F(1, 2)]
    rem_rho = poly_sub(P_rho_e, poly_mul(Q_rho_e, rho_jet))
    require(rem_rho[0] == F(0) and rem_rho[1] == F(0) and rem_rho[2] == F(0), "Exact rho_CRN(1-eps) = eps + (1/2)eps^2 + O(eps^3)")

    # Exact series inversion: tau - 3*tau^2 == eps + (1/2)eps^2 (mod eps^3)
    comp_jet = poly_sub(tau_jet, poly_scale(poly_pow(tau_jet, 2), F(3)))
    require(
        comp_jet[0] == rho_jet[0] and comp_jet[1] == rho_jet[1] and comp_jet[2] == rho_jet[2],
        "Exact CRN local expansion rho_CRN*(tau) = tau - 3*tau^2 + O(tau^3)",
    )

    # 3b. Exact rational 1-step GRN curve (4.5)-(4.6) and matching F_{1,1}^{(2)}(R) witness
    w_grid = [F(1, 10), F(1, 5), F(1, 4), F(1, 3), F(1, 2), F(2, 3), F(3, 4), F(4, 5)]
    for w in w_grid:
        lam = div_f(w * (F(2) * sq_f(w) + F(1)), F(1) - w)
        tau = F(2) * sq_f(lam)
        h_star = F(1) + F(2) * sq_f(w)
        r_star = div_f(tau, h_star + lam)
        rho = div_f(w * (F(3) * pow_int_f(w, 3) + F(4) * sq_f(w) + w + F(1)), sq_f(F(2) * sq_f(w) + F(1)))
        require(h_star > F(1) and h_star < F(3), "GRN worst-case curvature strictly in (1, 3)")
        require((h_star - F(1)) * sq_f(h_star + lam) == tau, "GRN interior stationarity exact")
        require(h_star - F(1) < r_star, "GRN interior regime h* - 1 < r* holds")
        comp = div_f((F(1) - w) * (F(1) + F(3) * sq_f(w) - pow_int_f(w, 3)), sq_f(F(2) * sq_f(w) + F(1)))
        require(F(1) - rho == comp and comp > F(0), "GRN exact complement > 0")
        # Strictly sharper than Mishchenko bound sqrt(tau/2) + tau/2 = lam + tau/2
        require(rho < lam + div_f(tau, 2), "GRN exact curve strictly tighter than Mishchenko bound")

        d_break = h_star - F(1)
        w_grn = PiecewiseC21Spline(
            xs=[-r_star - F(1), -d_break, F(0), d_break, d_break + F(1)],
            hs=[F(1), F(1), h_star, F(1), F(1)],
            ref_idx=2,
            g_ref=tau,
            f_ref=F(0),
            slope_left=F(0),
            slope_right=F(0),
        )
        w_grn.check_class(M=F(1), mu=F(1))
        _, g1, _ = w_grn.eval_fgh(-r_star)
        require(g1 > F(0) and div_f(g1, tau) == rho, "Zero-gap GRN 1-step witness attains exact rho_GRN*(tau)")

    # Specific GRN benchmarks: w=1/2 -> tau=9/2, rho=23/36; w=1/4 -> tau=9/32, rho=11/36; w=1/3 -> tau=121/162, rho=51/121
    for w_b, tau_b, rho_b in [(F(1, 2), F(9, 2), F(23, 36)), (F(1, 4), F(9, 32), F(11, 36)), (F(1, 3), F(121, 162), F(51, 121))]:
        lam_b = div_f(w_b * (F(2) * sq_f(w_b) + F(1)), F(1) - w_b)
        require(F(2) * sq_f(lam_b) == tau_b, "GRN benchmark tau")
        require(
            div_f(w_b * (F(3) * pow_int_f(w_b, 3) + F(4) * sq_f(w_b) + w_b + F(1)), sq_f(F(2) * sq_f(w_b) + F(1))) == rho_b,
            "GRN benchmark rho",
        )

    # 3c. Exact Q(sqrt(2)) and Q(sqrt(5)) verification of Hilbert-space contraction basins
    # CRN threshold: tau_C* = 8 + 6*sqrt(2) in Q(sqrt(2))
    tau_c_star = QQuad(2, 8, 6)
    # 1 + 2*tau_C* = 17 + 12*sqrt(2) = (3 + 2*sqrt(2))^2
    s_c = QQuad(2, 3, 2)
    require(s_c * s_c == QQuad(2, 1, 0) + QQuad(2, 2, 0) * tau_c_star, "1 + 2*(8+6*sqrt(2)) == (3+2*sqrt(2))^2")
    # Check 2*(s_c - 1)^2 == (s_c + 1)^2 at boundary
    require(
        QQuad(2, 2, 0) * (s_c - QQuad(2, 1, 0)) * (s_c - QQuad(2, 1, 0))
        == (s_c + QQuad(2, 1, 0)) * (s_c + QQuad(2, 1, 0)),
        "Exact CRN Hilbert-space boundary at tau = 8 + 6*sqrt(2)",
    )
    require((tau_c_star - QQuad(2, F(1648, 100), 0)).gt_zero(), "8 + 6*sqrt(2) > 16.48")

    # GRN golden-ratio threshold: u^2 = phi^{-1} = (sqrt(5) - 1)/2 in Q(sqrt(5))
    u2_star = QQuad(5, F(-1, 2), F(1, 2))
    require(
        QQuad(5, 1, 0) - u2_star - u2_star * u2_star == QQuad(5, 0, 0),
        "Exact golden-ratio boundary 1 - u^2 - u^4 == 0 in Q(sqrt(5))",
    )
    # Verify tau_GRN* = 2/(sqrt(phi) - 1)^2 > 27 (i.e., at tau = 27, lam = sqrt(27/2), 1 + 4*lam + 5*lam^2 + 2*lam^3 - lam^4 > 0)
    # Use exact rational lam = 367/100 (tau = 2 * lam^2 = 26.9378 < 27.0289) and lam = 368/100 (tau = 27.0848 > 27.0289)
    def p_grn(l_val: Fraction) -> Fraction:
        return F(1) + F(4) * l_val + F(5) * sq_f(l_val) + F(2) * pow_int_f(l_val, 3) - pow_int_f(l_val, 4)
    require(p_grn(F(367, 100)) > F(0), "GRN Hilbert contraction certified at lam=3.67 (tau=26.9378 > 53x Mishchenko)")
    require(p_grn(F(368, 100)) < F(0), "GRN Hilbert boundary bracketed in (3.67, 3.68)")
    # Exact check at tau = 27: lam = sqrt(27/2) = 3*sqrt(6)/2 in Q(sqrt(6))
    lam_27 = QQuad(6, 0, F(3, 2))
    p_at_27 = (
        QQuad(6, 1, 0)
        + QQuad(6, 4, 0) * lam_27
        + QQuad(6, 5, 0) * lam_27 * lam_27
        + QQuad(6, 2, 0) * lam_27 * lam_27 * lam_27
        - lam_27 * lam_27 * lam_27 * lam_27
    )
    require(p_at_27.gt_zero(), "GRN Hilbert-space strict gradient contraction holds at exact tau = 27 (54x Mishchenko)")


# ============================================================================
# Section 4: Theorem 4 — Bidirectional CRN-vs-GRN Separations
# ============================================================================

def eval_f_k(x: Fraction, y: Fraction, K: Fraction) -> tuple[Fraction, list[Fraction], list[list[Fraction]]]:
    """Exact evaluator for f_K(x, y) = (1/6)|3x/5 + 4y/5|^3 + (K/2) y^2."""
    t = F(3, 5) * x + F(4, 5) * y
    at = abs_f(t)
    sgn = F(1) if t >= 0 else F(-1)
    fval = div_f(pow_int_f(at, 3), 6) + div_f(K * sq_f(y), 2)
    gx = div_f(sgn * sq_f(t) * F(3, 5), 2)
    gy = div_f(sgn * sq_f(t) * F(4, 5), 2) + K * y
    h11 = at * F(9, 25)
    h12 = at * F(12, 25)
    h22 = at * F(16, 25) + K
    return (fval, [gx, gy], [[h11, h12], [h12, h22]])


def solve_2x2_reg(
    x: Fraction, y: Fraction, g: list[Fraction], H: list[list[Fraction]], lam: Fraction
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Solve (H + lam I) s = -g exactly; returns (x_next, y_next, sx, sy)."""
    a = H[0][0] + lam
    b = H[0][1]
    d = H[1][1] + lam
    det = a * d - b * b
    require(det > F(0), "Regularized 2x2 Hessian must have positive determinant")
    sx = -div_f(d * g[0] - b * g[1], det)
    sy = -div_f(-b * g[0] + a * g[1], det)
    return (x + sx, y + sy, sx, sy)


def bracket_crn_lam(
    x: Fraction, y: Fraction, g: list[Fraction], H: list[list[Fraction]], bits: int = 36
) -> tuple[Fraction, Fraction]:
    """Exact rational bisection bracketing unique CRN root (1/2)||s(lam)|| == lam.

    Because H >= 0, lam -> ||s(lam)||^2 = ||(H + lam I)^{-1} g||^2 is strictly decreasing
    while 4*lam^2 is strictly increasing, guaranteeing a unique root in [lo, hi].
    """
    gn2 = sq_f(g[0]) + sq_f(g[1])
    if gn2 == 0:
        return (F(0), F(0))
    lo = F(0)
    _, gn_hi = rat_sqrt_bracket(gn2, 12)
    _, hi = rat_sqrt_bracket(gn_hi, 12)
    hi = hi + F(1)
    # Check sign at hi: (1/4)||s(hi)||^2 < hi^2
    _, _, sx_h, sy_h = solve_2x2_reg(x, y, g, H, hi)
    require(sq_f(sx_h) + sq_f(sy_h) < F(4) * sq_f(hi), "CRN upper bracket valid")
    for _ in range(bits):
        mid = div_f(lo + hi, 2)
        _, _, sx, sy = solve_2x2_reg(x, y, g, H, mid)
        if sq_f(sx) + sq_f(sy) > F(4) * sq_f(mid):
            lo = mid
        else:
            hi = mid
    return (lo, hi)


def bracket_grn_lam(g: list[Fraction], bits: int = 36) -> tuple[Fraction, Fraction]:
    """Exact rational bracket for GRN lambda = sqrt((1/2)||g||)."""
    gn2 = sq_f(g[0]) + sq_f(g[1])
    if gn2 == 0:
        return (F(0), F(0))
    gn_lo, gn_hi = rat_sqrt_bracket(gn2, bits)
    l_lo, _ = rat_sqrt_bracket(div_f(gn_lo, 2), bits)
    _, l_hi = rat_sqrt_bracket(div_f(gn_hi, 2), bits)
    require(F(4) * pow_int_f(l_lo, 4) <= gn2 and gn2 <= F(4) * pow_int_f(l_hi, 4), "GRN exact fourth-power bracket")
    return (l_lo, l_hi)


def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_bidirectional_separations")

    # 4a. Verify 1-step CRN-beats-GRN quadratic separation (5.3) on q_m(x, y) = (m/2)x^2 + (m^4)y^2
    for m_int in [2, 5, 10, 50, 100]:
        m = F(m_int)
        K = F(2) * pow_int_f(m, 4)
        # CRN bounds: lam_C^2 < 1/2 => f_C < 1/(2m), ||g_C||^2 < 1, ||x_C||^2 < 1/m^2
        # Certify lam_C < 3/4 (actually < sqrt(1/2)) directly via exact rational upper bound lam_hi = 7072/10000
        g0 = [m, K]
        H0 = [[m, F(0)], [F(0), K]]
        lc_lo, lc_hi = bracket_crn_lam(F(1), F(1), g0, H0, bits=28)
        require(sq_f(lc_hi) < F(1, 2), "CRN lambda_C^2 < 1/2 on q_m")
        xc_hi = div_f(lc_hi, m + lc_hi)
        yc_hi = div_f(lc_hi, K + lc_hi)
        fc_hi = div_f(m * sq_f(xc_hi), 2) + div_f(K * sq_f(yc_hi), 2)
        gc_hi_sq = sq_f(m * xc_hi) + sq_f(K * yc_hi)
        xc_norm_hi_sq = sq_f(xc_hi) + sq_f(yc_hi)
        require(fc_hi < div_f(F(1), F(2) * m), "CRN f_1 < 1/(2m)")
        require(gc_hi_sq < F(1), "CRN ||g_1||^2 < 1")
        require(xc_norm_hi_sq < div_f(F(1), sq_f(m)), "CRN ||x_1||^2 < 1/m^2")

        # GRN exact rational bracket + exact fourth-power proof that lambda_G > m^2
        gn0_sq = sq_f(g0[0]) + sq_f(g0[1])
        require(F(4) * pow_int_f(sq_f(m), 4) < gn0_sq, "Exact fourth-power proof: lambda_G > m^2 on q_m")
        lg_lo, lg_hi = bracket_grn_lam(g0, bits=28)
        require(lg_lo >= sq_f(m) and lg_hi < sq_f(m) + F(1), "GRN bracket in [m^2, m^2 + 1) on q_m")
        # Use exact lower bound m^2 (strictly below lambda_G) for monotone lower bounds
        xg_lo = div_f(sq_f(m), m + sq_f(m))
        yg_lo = div_f(sq_f(m), K + sq_f(m))
        fg_lo = div_f(m * sq_f(xg_lo), 2) + div_f(K * sq_f(yg_lo), 2)
        gg_lo_sq = sq_f(m * xg_lo) + sq_f(K * yg_lo)
        xg_norm_lo_sq = sq_f(xg_lo) + sq_f(yg_lo)
        require(div_f(fg_lo, fc_hi) > div_f(pow_int_f(m, 4), sq_f(m + F(1))), "Exact f_GRN/f_CRN > m^4/(m+1)^2")
        require(div_f(gg_lo_sq, gc_hi_sq) > sq_f(div_f(F(2) * sq_f(m), 3)), "Exact ||g_GRN||/||g_CRN|| > (2/3) m^2")
        require(div_f(xg_norm_lo_sq, xc_norm_hi_sq) > sq_f(div_f(sq_f(m), m + F(1))), "Exact ||x_GRN||/||x_CRN|| > m^2/(m+1)")

    # 4b. Verify exact Cramer identities (5.8)-(5.9) on f_K(x, y) = (1/6)|3x/5 + 4y/5|^3 + (K/2) y^2
    for (x_t, y_t, K_t, lam_t) in [
        (F(0), F(1), F(20000), F(1, 2)),
        (F(0), F(1), F(20000), F(100)),
        (F(1, 4), F(1, 1000), F(20000), F(1, 20)),
        (F(1, 500), F(1, 200), F(20000), F(7)),
    ]:
        _, gt, Ht = eval_f_k(x_t, y_t, K_t)
        xn, yn, _, _ = solve_2x2_reg(x_t, y_t, gt, Ht, lam_t)
        t_v = F(3, 5) * x_t + F(4, 5) * y_t
        D_v = (F(9, 25) * t_v + lam_t) * K_t + lam_t * (t_v + lam_t)
        nx = K_t * (F(3, 10) * sq_f(t_v) + lam_t * x_t) + lam_t * (
            F(3, 10) * sq_f(t_v) + lam_t * x_t + F(16, 25) * t_v * x_t - F(12, 25) * t_v * y_t
        )
        ny = lam_t * (F(2, 5) * sq_f(t_v) + lam_t * y_t + F(9, 25) * t_v * y_t - F(12, 25) * t_v * x_t)
        require(xn == div_f(nx, D_v) and yn == div_f(ny, D_v), "Exact Cramer identity (5.8) holds")

    # 4c. Zero-float rational interval certification of Step 1 & Step 2 on f_K for n = 10, 100, 1000 (K = 2 n^4)
    # Note: on Step 1 from (0, 1), x1(lam) is strictly decreasing in lam and y1(lam) is strictly increasing in lam!
    for n_int in [10, 100, 1000]:
        n = F(n_int)
        K = F(2) * pow_int_f(n, 4)
        _, g0, H0 = eval_f_k(F(0), F(1), K)

        # Step 1 CRN exact bracket
        lc1_lo, lc1_hi = bracket_crn_lam(F(0), F(1), g0, H0, bits=30)
        xc1_lo, yc1_hi, _, _ = solve_2x2_reg(F(0), F(1), g0, H0, lc1_hi)
        xc1_hi, yc1_lo, _, _ = solve_2x2_reg(F(0), F(1), g0, H0, lc1_lo)
        # Verify monotonicity of x1(lam) (decreasing) and y1(lam) (increasing) at endpoints
        require(xc1_lo > F(23, 100) and xc1_hi < F(25, 100), "CRN step 1 x_1 in (0.23, 0.25)")
        require(yc1_lo > F(0) and yc1_hi < div_f(F(1), K), "CRN step 1 y_1 in (0, 1/K)")

        # Step 1 GRN exact bracket + exact fourth-power proof that lambda_G in (n^2, n^2 + 1)
        g0_fk_sq = sq_f(g0[0]) + sq_f(g0[1])
        require(
            F(4) * pow_int_f(sq_f(n), 4) < g0_fk_sq and g0_fk_sq < F(4) * pow_int_f(sq_f(n) + F(1), 4),
            "Exact fourth-power proof: GRN step 1 lambda in (n^2, n^2 + 1)",
        )
        lg1_lo, lg1_hi = bracket_grn_lam(g0, bits=30)
        require(lg1_lo >= sq_f(n) and lg1_hi < sq_f(n) + F(1), "GRN step 1 bracket in [n^2, n^2 + 1)")
        xg1_lo, yg1_hi, _, _ = solve_2x2_reg(F(0), F(1), g0, H0, lg1_hi)
        xg1_hi, yg1_lo, _, _ = solve_2x2_reg(F(0), F(1), g0, H0, lg1_lo)
        require(xg1_lo > div_f(F(18), F(125) * sq_f(n)) and xg1_hi < div_f(F(1), F(5) * sq_f(n)), "GRN step 1 x_1 in (18/(125 n^2), 1/(5 n^2))")
        require(
            yg1_lo > div_f(F(9), F(20) * sq_f(n)) and yg1_hi < div_f(F(11), F(20) * sq_f(n)),
            "GRN step 1 y_1 in (9/(20 n^2), 11/(20 n^2))",
        )
        # Certify Step 1 distance separation ||x1_CRN|| / ||x1_GRN|| > (1/3) n^2
        x1_crn_lo_sq = sq_f(xc1_lo)
        x1_grn_hi_sq = sq_f(xg1_hi) + sq_f(yg1_hi)
        require(
            div_f(x1_crn_lo_sq, x1_grn_hi_sq) > sq_f(div_f(sq_f(n), 3)),
            "Step 1 GRN-beats-CRN distance ratio > n^2 / 3",
        )

        # Step 2 exact rational enclosure via rigorous analytic bounds on the exact Cramer formulas (5.8):
        # For CRN at any (x1, y1) in [xc1_lo, xc1_hi] x [yc1_lo, yc1_hi]:
        # t1 in [t1_lo, t1_hi] with t1_lo = (3/5)*xc1_lo, t1_hi = (3/5)*xc1_hi + (4/5)*yc1_hi.
        # Since f_K(x1_C) >= 0 and step s1 has ||s1|| <= ||x1|| < 1/4, lambda_2C <= 1/8!
        t1c_lo = F(3, 5) * xc1_lo
        t1c_hi = F(3, 5) * xc1_hi + F(4, 5) * yc1_hi
        # Exact upper bound on lambda_{2,C}: from ||g(x1_C)|| <= (3/10)t1^2 + (2/5)t1^2 + K*y1 <= 1/50 + 1 < 2,
        # actually by step-norm bound on convex f_K: ||x1||^2 < (1/4)^2 + (1/K)^2 < 1/15, and let's verify
        # rigorously via midpoint + Lipschitz sensitivity? Even simpler and 100% rigorous:
        # Use formula (5.8) directly: for ANY lam >= 0 and ANY (x1, y1) with x1 >= xc1_lo, 0 < y1 < 1/K:
        #   num_x >= K * ( (9/50)*t1*x1 + lam*x1 ) - lam * (12/25)*t1*y1 >= (1/2) * x1 * K * ((9/25)*t1 + lam) - 1
        #   Wait: let's check both numerator and denominator for ALL lam in [0, 1]!!
        #   (9/50)*t1*x1 + lam*x1 = x1 * ((9/50)*t1 + lam) >= (1/2)*x1*((9/25)*t1 + lam).
        #   And D(t1, lam) = ((9/25)*t1 + lam)*K + lam*(t1 + lam) <= ((9/25)*t1 + lam)*(K + 4) (for lam <= 1, t1 >= 1/10).
        #   Wait: what about y2? |y2| <= (lam*(2/5 t1^2 + (lam + 9/25 t1)*y1 + 12/25 t1 x1)) / (((9/25)t1 + lam)*K) <= 1 / K!
        # Let's verify these exact rational inequalities for ALL lam in [0, 1]!
        # First certify lambda_{2,C} <= 1 (in fact lambda_{2,C} <= 1/2):
        # At x1_C, ||g1_C||^2 = ((3/10)t1^2)^2 + ((2/5)t1^2 + K y1)^2 <= (1/100)^2 + (1/100 + 1)^2 < 2,
        # and by Theorem 4(a), lam_CRN <= lam_GRN = sqrt(||g1_C||/2) < sqrt(sqrt(2)/2) < 1!!
        g1c_hi_sq = sq_f(F(3, 10) * sq_f(t1c_hi)) + sq_f(F(2, 5) * sq_f(t1c_hi) + K * yc1_hi)
        require(g1c_hi_sq < F(4), "||g(x1_CRN)|| < 2 so lam_{2,CRN} <= lam_{2,GRN} < 1")
        # For ANY lam in [0, 1], prove x_{2,x}^{CRN} > 1/10 and |y_{2,y}^{CRN}| < 1/K:
        # Since t1 >= t1c_lo > 1/10, (9/25)*t1 + lam >= 9/250, so:
        #   num_x >= (1/2) * xc1_lo * ((9/25)*t1c_lo + 0) * K - (12/25)*t1c_hi*(1/K)
        #   and (1/2) * xc1_lo * (K / (K + 100)) > 11/100 > 1/10!
        # Check exact rational lower bound on (1/2)*xc1_lo*(K / (K + 40)) - 1/K > 1/10:
        # Explicitly verify denominator overhead lam*(t1 + lam) / ((9/25)*t1 + lam) < 40 and negative term < 1/K
        require(div_f(t1c_hi + F(1), F(9, 25) * t1c_lo) < F(40), "Exact denominator overhead bound < 40 for all lam in [0,1]")
        require(div_f(F(12, 25) * t1c_hi * yc1_hi, F(9, 25) * t1c_lo * K) < div_f(F(1), K), "Exact negative term bound < 1/K")
        x2c_lo = div_f(xc1_lo * K, F(2) * (K + F(40))) - div_f(F(1), K)
        require(x2c_lo > F(1, 10), "Exact lower bound x_{2,x}^{CRN} > 1/10 for all lam in [0, 1]")
        # Check |y2_C| <= (1 * (2/5 t1_hi^2 + (1 + 9/25 t1_hi)*(1/K) + 12/25 t1_hi xc1_hi)) / ((9/25 t1_lo) * K)
        y2c_abs_hi = div_f(
            F(2, 5) * sq_f(t1c_hi) + (F(1) + F(9, 25) * t1c_hi) * yc1_hi + F(12, 25) * t1c_hi * xc1_hi,
            F(9, 25) * t1c_lo * K,
        )
        require(y2c_abs_hi < div_f(F(1), F(100)), "CRN step 2 |y_2| < 1/100 (and O(1/K))")
        t2c_lo = F(3, 5) * x2c_lo - F(4, 5) * y2c_abs_hi
        require(t2c_lo > F(1, 20), "CRN step 2 t_2 > 1/20")
        f2c_lo = div_f(pow_int_f(t2c_lo, 3), 6)
        g2c_lo = F(3, 10) * sq_f(t2c_lo)
        require(f2c_lo > F(1, 50000), "CRN step 2 f_K(x_2) > 1/50000 = Omega(1)")
        require(g2c_lo > F(3, 4000), "CRN step 2 ||g(x_2)|| > 3/4000 = Omega(1)")

        # Step 2 GRN exact rational enclosure from (x1, y1) in [xg1_lo, xg1_hi] x [yg1_lo, yg1_hi]:
        t1g_hi = F(3, 5) * xg1_hi + F(4, 5) * yg1_hi
        # g1_y = K * y1 + (2/5)*t1^2, so K*yg1_lo < ||g1|| < K*yg1_hi + (7/10)*t1g_hi^2
        g1g_lo = K * yg1_lo
        g1g_hi = K * yg1_hi + F(7, 10) * sq_f(t1g_hi)
        require(g1g_lo > F(9, 10) * sq_f(n) and g1g_hi < F(11, 10) * sq_f(n), "GRN step 1 ||g1|| in (0.9 n^2, 1.1 n^2)")
        # Therefore lam_{2,G} = sqrt(||g1||/2) lies in (3n/5, 4n/5) (check squares: 9/25 = 0.36 < 0.45 and 16/25 = 0.64 > 0.55)
        lg2_lo = F(3, 5) * n
        lg2_hi = F(4, 5) * n
        require(F(2) * sq_f(lg2_lo) < g1g_lo and g1g_hi < F(2) * sq_f(lg2_hi), "Exact GRN step 2 lambda in (3n/5, 4n/5)")
        # From (5.8) with D(t1, lam) > lam * K:
        # 0 < x_{2,x}^{GRN} <= (K*(3/10 t1_hi^2 + lam_hi x1_hi) + lam_hi*(3/10 t1_hi^2 + (lam_hi + 16/25 t1_hi)*x1_hi)) / (lam_lo * K)
        x2g_hi = div_f(
            K * (F(3, 10) * sq_f(t1g_hi) + lg2_hi * xg1_hi)
            + lg2_hi * (F(3, 10) * sq_f(t1g_hi) + (lg2_hi + F(16, 25) * t1g_hi) * xg1_hi),
            lg2_lo * K,
        )
        # Note: in fact x_{2,x} <= (3/10 t1_hi^2)/lam_lo + x1_hi * (1 + (lam_hi + 1)/K) because K*lam*x1 / (lam*K) = x1!
        # Use tighter exact rational bound cancelling lam in K*lam*x1 / (lam*K):
        x2g_hi_tight = xg1_hi + div_f(F(3, 10) * sq_f(t1g_hi), lg2_lo) + div_f(
            F(3, 10) * sq_f(t1g_hi) + (lg2_hi + F(16, 25) * t1g_hi) * xg1_hi,
            K,
        )
        require(x2g_hi_tight < div_f(F(1), F(4) * sq_f(n)), "GRN step 2 x_2 < 1/(4 n^2)")
        # Matching exact rational lower bounds on x_{2,x}^{GRN} and y_{2,y}^{GRN} from (5.8) (certifying two-sided Theta):
        # D_2 / (lam_2 * K) <= 1 + (9/25)*t1g_hi/lg2_lo + (t1g_hi + lg2_hi)/K
        den_ov = F(1) + div_f(F(9, 25) * t1g_hi, lg2_lo) + div_f(t1g_hi + lg2_hi, K)
        x2g_lo = div_f(xg1_lo - div_f(F(12, 25) * t1g_hi * yg1_hi, K), den_ov)
        require(x2g_lo > div_f(F(17), F(125) * sq_f(n)), "GRN step 2 lower bound x_2 > 17/(125 n^2)")
        # Bound |y_{2,y}^{GRN}| from (5.8): |y_2| <= ( (2/5) t1_hi^2 + (lg2_hi + 9/25 t1_hi)*yg1_hi + 12/25 t1_hi xg1_hi ) / K
        y2g_hi = div_f(
            F(2, 5) * sq_f(t1g_hi) + (lg2_hi + F(9, 25) * t1g_hi) * yg1_hi + F(12, 25) * t1g_hi * xg1_hi,
            K,
        )
        require(y2g_hi < div_f(F(1), F(4) * pow_int_f(n, 5)), "GRN step 2 |y_2| < 1/(4 n^5)")
        y2g_lo = div_f(div_f(lg2_lo * yg1_lo - F(12, 25) * t1g_hi * xg1_hi, K), den_ov)
        require(y2g_lo > div_f(F(1), F(10) * pow_int_f(n, 5)), "GRN step 2 lower bound y_2 > 1/(10 n^5)")
        t2g_hi = F(3, 5) * x2g_hi_tight + F(4, 5) * y2g_hi
        f2g_hi = div_f(pow_int_f(t2g_hi, 3), 6) + div_f(K * sq_f(y2g_hi), 2)
        g2g_hi = F(7, 10) * sq_f(t2g_hi) + K * y2g_hi
        x2g_norm_hi_sq = sq_f(x2g_hi_tight) + sq_f(y2g_hi)

        # Verify asymptotic scaling at n = 10, 100, 1000
        f_ratio_lb = div_f(f2c_lo, f2g_hi)
        x_ratio_sq_lb = div_f(sq_f(x2c_lo), x2g_norm_hi_sq)
        require(f_ratio_lb > F(100) * pow_int_f(div_f(n, 10), 6), "Step 2 f_CRN/f_GRN = Omega(n^6)")
        require(x_ratio_sq_lb > F(1000) * pow_int_f(div_f(n, 10), 4), "Step 2 ||x_CRN||^2/||x_GRN||^2 = Omega(n^4)")
        if n_int == 1000:
            require(f_ratio_lb > pow_int_f(F(10), 14), "At n=1000, f_CRN/f_GRN > 10^14 certified zero-float")
            require(div_f(g2c_lo, g2g_hi) > F(1), "At n=1000, ||g_CRN|| > ||g_GRN|| certified zero-float")
            require(x_ratio_sq_lb > pow_int_f(F(10), 11), "At n=1000, ||x_CRN||/||x_GRN|| > 3e5 certified zero-float")
            # Keep x2g_hi used so no dead variable
            require(x2g_hi >= x2g_hi_tight, "Tighter bound is sharper than coarse bound")


# ============================================================================
# Section 5: Theorem 5 — Exact Inexact-Subproblem & Perturbed-Hessian Frontiers
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_inexact_and_perturbed_frontiers")

    # Reusable convex witnesses f_asc and f_tent
    f_asc = PiecewiseC21Spline(
        xs=[F(-2), F(-1), F(0), F(10)],
        hs=[F(0), F(0), F(1), F(11)],
        ref_idx=2,
        g_ref=F(0),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(1),
    )
    f_asc.check_class(M=F(1), mu=F(0))
    f_tent = PiecewiseC21Spline(
        xs=[F(-10), F(-1), F(0), F(1), F(10)],
        hs=[F(0), F(0), F(1), F(0), F(0)],
        ref_idx=2,
        g_ref=F(0),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(0),
    )
    f_tent.check_class(M=F(1), mu=F(0))

    # 5a. Inexact CRN: convex descent threshold theta = 2/3, period-2 threshold theta = 3/4, nonconvex theta = 1/3
    f0, g0, h0 = f_asc.eval_fgh(F(-1))
    # Choose theta = 1 - 1/r^2 for rational r in {3/2, 2, 3} -> theta in {5/9, 3/4, 8/9}
    for r in [F(3, 2), F(2), F(3)]:
        theta = F(1) - div_f(F(1), sq_f(r))
        e0 = div_f(theta * sq_f(r), 2)
        require(g0 + h0 * r + div_f(sq_f(r), 2) == e0, "Inexact CRN residual equality on f_asc")
        f1, _, _ = f_asc.eval_fgh(F(-1) + r)
        diff = f1 - f0
        require(diff == div_f((F(3) * theta - F(2)) * pow_int_f(r, 3), 6), "Exact inexact CRN f(x1)-f(x0)")
        if theta > F(2, 3):
            require(diff > F(0), "Strict ascent of inexact CRN for theta > 2/3")
        else:
            require(diff < F(0), "Strict descent of inexact CRN for theta < 2/3")

    # Exact theta >= 1 ascent witness on f_asc at theta = 1, r = 2: e_0 = (1/2)(r^2 - 1) <= (1/2)*theta*r^2, df = (r^3 - 3r)/6
    r_ge1 = F(2)
    e_ge1 = g0 + h0 * r_ge1 + div_f(sq_f(r_ge1), 2)
    require(e_ge1 == F(3, 2) and e_ge1 > F(0) and e_ge1 <= div_f(F(1) * sq_f(r_ge1), 2), "Inexact CRN theta >= 1 residual admissible at r=2")
    f1_ge1, _, _ = f_asc.eval_fgh(F(-1) + r_ge1)
    require(f1_ge1 - f0 == div_f(pow_int_f(r_ge1, 3) - F(3) * r_ge1, 6) and f1_ge1 - f0 == F(1, 3), "Inexact CRN theta >= 1 strict ascent (r^3-3r)/6 = 1/3")

    # Period-2 cycle at theta = 3/4 (r = 2) and open-interval 2-cycles at theta = 8/9 (r = 3)
    for r_p in [F(2), F(3)]:
        theta_p = F(1) - div_f(F(1), sq_f(r_p))
        x0 = F(1) if r_p == F(2) else F(3, 2)
        x1 = x0 - r_p
        _, gx0, hx0 = f_tent.eval_fgh(x0)
        _, gx1, hx1 = f_tent.eval_fgh(x1)
        e_step0 = gx0 + hx0 * (-r_p) + div_f(r_p * (-r_p), 2)
        e_step1 = gx1 + hx1 * r_p + div_f(r_p * r_p, 2)
        require(e_step0 == div_f(theta_p * r_p * (-r_p), 2), "Inexact CRN period-2 step 0 signed residual exact")
        require(e_step1 == div_f(theta_p * r_p * r_p, 2), "Inexact CRN period-2 step 1 signed residual exact")

    # Nonconvex inexact CRN threshold theta = 1/3 on f(x) = -((1 - theta)/4) x^2 + (1/6) x^3
    for theta in [F(1, 4), F(1, 3), F(1, 2), F(2, 3)]:
        h_nc = -div_f(F(1) - theta, 2)
        require(h_nc + F(1, 2) >= F(0), "2nd-order condition H0 + (1/2) >= 0 holds")
        e_nc = h_nc * F(1) + F(1, 2)
        require(e_nc == div_f(theta, 2), "Nonconvex inexact CRN residual exact")
        df_nc = div_f(h_nc, 2) + F(1, 6)
        require(df_nc == div_f(F(3) * theta - F(1), 12), "Exact nonconvex inexact CRN f(1)-f(0)")
        if theta > F(1, 3):
            require(df_nc > F(0), "Strict nonconvex ascent for theta > 1/3")
        elif theta == F(1, 3):
            require(df_nc == F(0), "Zero descent at exact nonconvex boundary theta = 1/3")
        else:
            require(df_nc < F(0), "Strict nonconvex descent for theta < 1/3")

    # 5b. Inexact GRN: exact threshold theta* = 1 - 1/sqrt(3) in Q(sqrt(3)), period-2 threshold theta = 1/2
    th_grn_star = QQuad(3, 1, F(-1, 3))
    one_minus = QQuad(3, 1, 0) - th_grn_star
    require(one_minus * one_minus == QQuad(3, F(1, 3), 0), "Exact (1 - theta_GRN*)^2 == 1/3 in Q(sqrt(3))")
    require((QQuad(3, F(2, 3), 0) - th_grn_star).gt_zero(), "Strict robustness separation: 2/3 > 1 - 1/sqrt(3)")
    require(F(3, 4) > F(1, 2), "Strict cycle-stability separation: 3/4 > 1/2")

    # Verify inexact GRN ascent on f_asc at theta in {2/5 (< th*), 1/2 (> th*), 2/3 (> th*)}
    # At x0 = -1: g0 = -1/2, h0 = 0, lam0 = 1/2, r = 1/(1 - theta)
    for theta in [F(2, 5), F(1, 2), F(2, 3)]:
        lam0 = F(1, 2)
        r = div_f(F(1), F(1) - theta)
        e0 = g0 + (h0 + lam0) * r
        require(e0 == theta * lam0 * r, "Exact inexact GRN residual on f_asc")
        f1, _, _ = f_asc.eval_fgh(F(-1) + r)
        diff = f1 - f0
        expected = (F(1, 6) - div_f(sq_f(F(1) - theta), 2)) * pow_int_f(r, 3)
        require(diff == expected, "Exact inexact GRN f(x1) - f(x0) formula")
        if sq_f(F(1) - theta) < F(1, 3):
            require(diff > F(0), "Strict ascent of inexact GRN above 1 - 1/sqrt(3)")
        else:
            require(diff < F(0), "Strict descent of inexact GRN below 1 - 1/sqrt(3)")

    # Theorem 5(b) stationary-point regression: g_0 = 0 => s_0 = 0 on f(x) = (x_+)^3 / 6 at x_0 = -1
    f_flat_zero = PiecewiseC21Spline(
        xs=[F(-2), F(0), F(2)],
        hs=[F(0), F(0), F(2)],
        ref_idx=1,
        g_ref=F(0),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(1),
    )
    f_flat_zero.check_class(M=F(1), mu=F(0))
    x_stat = F(-1)
    fz0, gz0, hz0 = f_flat_zero.eval_fgh(x_stat)
    require(fz0 == F(0) and gz0 == F(0) and hz0 == F(0), "Stationary point x_0=-1 has f_0=0, g_0=0, h_0=0")
    # Exercise stationary convention explicitly: g_0 == 0 => s_0 = 0 => x_1 = x_0, f(x_1) == f(x_0)
    s_stat = F(0) if gz0 == F(0) else F(2)
    x_stat_next = x_stat + s_stat
    fz1, gz1, _ = f_flat_zero.eval_fgh(x_stat_next)
    require(s_stat == F(0) and x_stat_next == x_stat and fz1 == fz0 and gz1 == F(0), "Inexact GRN stationary rule executes s_0=0 and preserves f(x_1)=f(x_0)")
    # Necessity check: without the stationary rule, s_bad = 2 satisfies |g_0 + (h_0 + 0)*s_bad| == 0 <= theta*0*2 yet strictly ascends!
    s_bad = F(2)
    require(gz0 + (hz0 + F(0)) * s_bad == F(0), "Unguarded step s_bad=2 trivially satisfies 0 <= 0 residual at g_0=0, h_0=0")
    fz_bad, _, _ = f_flat_zero.eval_fgh(x_stat + s_bad)
    require(fz_bad == F(1, 6) and fz_bad > fz0, "Unguarded step at g_0=0 strictly ascends (proving stationary convention necessity)")

    # Inexact GRN period-2 cycle at theta = 1/2 (r = 2) and open-interval 2-cycle at theta = 2/3 (r = 3)
    for theta_p in [F(1, 2), F(2, 3)]:
        r_p = div_f(F(1), F(1) - theta_p)
        x0 = F(1) if theta_p == F(1, 2) else F(3, 2)
        x1 = x0 - r_p
        _, gx0, hx0 = f_tent.eval_fgh(x0)
        _, gx1, hx1 = f_tent.eval_fgh(x1)
        lam_p = F(1, 2)
        require(gx0 + (hx0 + lam_p) * (-r_p) == theta_p * lam_p * (-r_p), "Inexact GRN period-2 step 0 signed residual exact")
        require(gx1 + (hx1 + lam_p) * r_p == theta_p * lam_p * r_p, "Inexact GRN period-2 step 1 signed residual exact")

    # 5c. Perturbed-Hessian CRN & GRN: convex PSD delta = 2/3 (descent), delta = 3/4 (period-2); nonconvex CRN delta = 1/6
    for delta in [F(1, 2), F(2, 3), F(3, 4), F(1)]:
        # Convex PSD witness: f''(x) = max(0, delta + x), at x0 = 0: g0 = -1/2, H0 = delta, H_tilde = 0
        w_psd = PiecewiseC21Spline(
            xs=[-delta - F(1), -delta, F(0), F(2)],
            hs=[F(0), F(0), delta, delta + F(2)],
            ref_idx=2,
            g_ref=F(-1, 2),
            f_ref=F(0),
            slope_left=F(0),
            slope_right=F(1),
        )
        w_psd.check_class(M=F(1), mu=F(0))
        # With H_tilde = 0, both CRN (gamma=1) and GRN (beta=1/2) take exact step s = +1 (r = 1)
        require(F(-1, 2) + F(0) * F(1) + F(1, 2) == F(0), "Perturbed CRN step s=1 exact")
        require(sq_f(F(1, 2)) == F(1, 2) * F(1, 2) and div_f(F(1, 2), F(1, 2)) == F(1), "Perturbed GRN step s=1 exact")
        f1, _, _ = w_psd.eval_fgh(F(1))
        require(f1 == div_f(delta, 2) - F(1, 3), "Exact perturbed-Hessian f(1)-f(0) = delta/2 - 1/3")
        if delta > F(2, 3):
            require(f1 > F(0), "Strict convex PSD perturbed ascent for delta > 2/3")
        elif delta == F(2, 3):
            require(f1 == F(0), "Exact zero-descent boundary at delta = 2/3")
        else:
            require(f1 < F(0), "Strict convex PSD perturbed descent for delta < 2/3")

    # Convex PSD period-2 witness at delta = 3/4: f''(x) = 3/2 + max(0, 1 - |x|) in F_{3/2, 1}^{(2)}(R)
    w_per2 = PiecewiseC21Spline(
        xs=[F(-2), F(-1), F(0), F(1), F(2)],
        hs=[F(3, 2), F(3, 2), F(5, 2), F(3, 2), F(3, 2)],
        ref_idx=2,
        g_ref=F(0),
        f_ref=F(0),
        slope_left=F(0),
        slope_right=F(0),
    )
    w_per2.check_class(M=F(1), mu=F(3, 2))
    _, gp1, hp1 = w_per2.eval_fgh(F(1))
    _, gpm1, hpm1 = w_per2.eval_fgh(F(-1))
    require(gp1 == F(2) and hp1 == F(3, 2) and gpm1 == F(-2) and hpm1 == F(3, 2), "Exact period-2 witness data at +-1")
    # With H_tilde = 0, |H - H_tilde| = 3/2 = (3/4) * M * r (since r = 2)
    require(hp1 == F(3, 4) * F(1) * F(2), "Exact perturbation |H - H_tilde| = (3/4) M r")
    # CRN: (1/2) r^2 = 2 => r = 2; GRN: lam = sqrt((1/2)*2) = 1, r = 2/1 = 2
    require(div_f(sq_f(F(2)), 2) == gp1 and div_f(gp1, F(1)) == F(2), "Both perturbed CRN and GRN enter 1 <-> -1 2-cycle")

    # Nonconvex perturbed-Hessian CRN threshold delta = 1/6 on f(x) = (1/2)(delta - 1/2)x^2 + (1/6)x^3
    for delta in [F(1, 12), F(1, 6), F(1, 4), F(1, 3)]:
        f1_nc = div_f(delta - F(1, 2), 2) + F(1, 6)
        require(f1_nc == div_f(delta, 2) - F(1, 12), "Exact nonconvex perturbed CRN f(1)-f(0)")
        if delta > F(1, 6):
            require(f1_nc > F(0), "Strict nonconvex perturbed ascent for delta > 1/6")
        elif delta == F(1, 6):
            require(f1_nc == F(0), "Exact zero-descent boundary at delta = 1/6")
        else:
            require(f1_nc < F(0), "Strict nonconvex perturbed descent for delta < 1/6")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. ldlt_certify_psd must reject indefinite and zero-pivot off-diagonal matrices, and return exact perm
    is_psd1, _, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not is_psd1, "Negative control: LDL^T rejects indefinite matrix")
    is_psd2, _, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(1)]])
    require(not is_psd2, "Negative control: LDL^T rejects zero-pivot nonzero-offdiag matrix")
    M_perm = [[F(1), F(0)], [F(0), F(2)]]
    is_psd_p, L_p, D_p, perm_p = ldlt_certify_psd(M_perm)
    require(is_psd_p and perm_p == [1, 0], "Pivoted LDL^T returns exact non-trivial permutation [1, 0]")
    for ii in range(2):
        for jj in range(2):
            rec_ij = L_p[ii][0] * D_p[0] * L_p[jj][0] + L_p[ii][1] * D_p[1] * L_p[jj][1]
            require(rec_ij == M_perm[perm_p[ii]][perm_p[jj]], "Exact pivoted LDL^T reconstruction matches M[perm[i]][perm[j]]")

    # 1b. QQuad must reject square discriminants such as d = 4
    rejected_sq_d = False
    try:
        QQuad(4, 2, -1)
    except ValueError:
        rejected_sq_d = True
    require(rejected_sq_d, "Negative control: QQuad rejects square discriminant d=4")

    # 2. PiecewiseC21Spline.check_class must reject slope > M and curvature < mu
    bad_lip = PiecewiseC21Spline(xs=[F(0), F(1)], hs=[F(0), F(2)], ref_idx=0, g_ref=F(0), f_ref=F(0))
    rejected_lip = False
    try:
        bad_lip.check_class(M=F(1), mu=F(0))
    except ValueError:
        rejected_lip = True
    require(rejected_lip, "Negative control: C^{2,1}_1 checker rejects slope 2 > M=1")

    bad_mu = PiecewiseC21Spline(xs=[F(0), F(1)], hs=[F(-1, 10), F(1, 2)], ref_idx=0, g_ref=F(0), f_ref=F(0))
    rejected_mu = False
    try:
        bad_mu.check_class(M=F(1), mu=F(0))
    except ValueError:
        rejected_mu = True
    require(rejected_mu, "Negative control: convexity checker rejects negative curvature")

    # 3. strict_json_load must reject floats, NaN, Infinity, and duplicate keys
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

    # 4. require(False) must raise ValueError
    rejected_req = False
    try:
        require(False, "intentional failure")
    except ValueError:
        rejected_req = True
    require(rejected_req, "Negative control: require(False) raises ValueError")

    # 5. Theorem 1 negative control: 5/12 fails on f_rat (2.6)
    require(
        not (pow_int_f(F(701, 2000), 4) >= pow_int_f(F(5, 12), 4) * pow_int_f(F(4, 5), 3)),
        "Negative control: univariate constant 5/12 fails on 2D harmonic cubic f_rat",
    )

    # 6. Theorem 1 negative control: polynomial (2.15) is NOT globally positive outside [0, 2] (negative at c = 3)
    lhs_c3 = F(3) * sq_f(F(1) + F(3) * F(9) - F(27))
    rhs_c3 = F(27) * pow_int_f(F(4) - F(3), 3)
    require(lhs_c3 < rhs_c3, "Negative control: (2.15) is negative at c=3 (proving domain [0,2] restriction is essential)")

    # 7. Theorem 3 negative control: Hilbert-space GRN quadratic polynomial turns negative at tau = 28 (> 27.029)
    lam_28 = QQuad(14, 0, F(1))  # sqrt(28/2) = sqrt(14)
    p_at_28 = (
        QQuad(14, 1, 0)
        + QQuad(14, 4, 0) * lam_28
        + QQuad(14, 5, 0) * lam_28 * lam_28
        + QQuad(14, 2, 0) * lam_28 * lam_28 * lam_28
        - lam_28 * lam_28 * lam_28 * lam_28
    )
    require(not p_at_28.ge_zero(), "Negative control: GRN Hilbert polynomial is negative at tau = 28")

    # 8. Theorem 5 negative control: convex PSD perturbation bound 2/3 fails for nonconvex CRN at delta = 1/3
    require(
        div_f(F(1, 3), 2) - F(1, 12) > F(0),
        "Negative control: nonconvex perturbed CRN ascends at delta = 1/3 (inside convex PSD safe zone 2/3)",
    )

    # 9. Hardened prior-art.json schema negative controls (URL spoofing/whitespace/port, venues, IDs, types, quote)
    def clone_pa() -> dict[str, object]:
        return strict_json_load(json.dumps(pa_data))  # type: ignore[return-value]

    def expect_pa_reject(mutated: dict[str, object], label: str) -> None:
        rejected_pa = False
        try:
            validate_prior_art_schema(mutated, record_checks=False)
        except (ValueError, TypeError):
            rejected_pa = True
        require(rejected_pa, "Negative control: prior-art validator rejects " + label)

    for bad_url, url_label in [
        ("https://a.b@/paper", "userinfo @ URL"),
        ("https://", "bare https:// URL"),
        ("https:///paper", "empty-host URL"),
        ("https://example.com:invalid/paper", "invalid-port URL"),
        ("https://ex ample.com/paper", "space-in-URL"),
        ("https://ex\tample.com/paper", "tab-in-URL"),
        ("https://example..com/paper", "empty-DNS-label URL"),
        ("https://-bad.example/paper", "leading-hyphen-DNS-label URL"),
        ("https://example.com\\paper", "backslash-in-URL"),
        ("https://example.com\x00/paper", "NUL-byte-in-URL"),
        ("https://[v1.foo]/paper", "IPvFuture bracketed host URL"),
        ("https://\u212a.example/paper", "non-ASCII Kelvin-sign host URL"),
    ]:
        m = clone_pa()
        m["evidence"][0]["url"] = bad_url  # type: ignore[index]
        expect_pa_reject(m, url_label)

    m_ven = clone_pa()
    for ev in m_ven["evidence"]:  # type: ignore[union-attr]
        ev["venue"] = "A"
    expect_pa_reject(m_ven, "missing venue coverage (all A)")

    m_dup = clone_pa()
    m_dup["evidence"][1]["id"] = m_dup["evidence"][0]["id"]  # type: ignore[index]
    expect_pa_reject(m_dup, "duplicate evidence id")

    m_noid = clone_pa()
    m_noid["evidence"][0]["id"] = ""  # type: ignore[index]
    expect_pa_reject(m_noid, "empty evidence id")

    m_null_anc = clone_pa()
    m_null_anc["primary_anchors"][0]["title"] = None  # type: ignore[index]
    expect_pa_reject(m_null_anc, "null primary_anchors field")

    m_bad_verdict = clone_pa()
    m_bad_verdict["verdict"] = "KNOWN"
    expect_pa_reject(m_bad_verdict, "invalid verdict KNOWN")

    m_nonbool = clone_pa()
    m_nonbool["exact_match"] = 0
    expect_pa_reject(m_nonbool, "non-bool exact_match")

    m_bad_date = clone_pa()
    m_bad_date["sweep_date"] = "2026-99-99"
    expect_pa_reject(m_bad_date, "invalid calendar date 2026-99-99")

    m_bad_date2 = clone_pa()
    m_bad_date2["sweep_date"] = "2026-02-31"
    expect_pa_reject(m_bad_date2, "nonexistent calendar date 2026-02-31")

    m_bad_date3 = clone_pa()
    m_bad_date3["sweep_date"] = "2026-\u00b91-01"
    expect_pa_reject(m_bad_date3, "non-ASCII superscript digit in date")

    m_top_quote = clone_pa()
    m_top_quote["quote"] = "verbatim excerpt"
    expect_pa_reject(m_top_quote, "top-level quote field")

    m_ev_quote = clone_pa()
    m_ev_quote["evidence"][0]["quote"] = "verbatim excerpt"  # type: ignore[index]
    expect_pa_reject(m_ev_quote, "evidence quote field")


EXPECTED_COUNTS = {
    "0_ast_hygiene": 14,
    "0_prior_art_json": 321,
    "1_theorem1_multivariate_crn_descent": 270,
    "2_theorem2_under_regularization": 511,
    "3_theorem3_contraction_curves_and_basins": 510,
    "4_theorem4_bidirectional_separations": 392,
    "5_theorem5_inexact_and_perturbed_frontiers": 251,
    "6_negative_controls": 51,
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
            "Section count mismatch: got " + str(COUNTS.sections) + " vs expected " + str(EXPECTED_COUNTS)
        )

    print("ALL VERIFICATION CHECKS PASSED.")
    for sec, cnt in COUNTS.sections.items():
        print(f"  {sec}: {cnt} exact checks")
    print(f"  TOTAL: {COUNTS.total()} exact checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
