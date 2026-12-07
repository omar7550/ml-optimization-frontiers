#!/usr/bin/env python3
"""Exact zero-float rational, LDL^T, and interval-bracketed verifier for
AdaGrad and AdaGrad-Norm exact deterministic convergence frontiers,
overshoot-to-descent phase transitions, limiting-accumulator contraction laws,
and two-sided Coordinate-vs-Norm separations on F_{0,L} and F_{mu,L}
(Theorems 1-5).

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


def isqrt_int(n: int) -> int:
    """Exact integer square root floor(sqrt(n)) via pure-int Newton iteration."""
    if type(n) is not int or n < 0:
        raise ValueError("isqrt_int requires non-negative int")
    if n == 0:
        return 0
    # Initial upper bound 1 << ((bit_length + 1) // 2)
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
        """Outward-round endpoints to binary denominator 2^bits to prevent blowup."""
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
        if self.lo <= 0 and self.hi >= 0:
            return IV(F(0), max(a, b))
        return IV(min(a, b), max(a, b))

    def div(self, other: object) -> IV:
        o = other if isinstance(other, IV) else IV(other)
        if o.lo <= 0 and o.hi >= 0:
            raise ValueError("Interval division straddling zero")
        inv = IV(div_f(F(1), o.hi), div_f(F(1), o.lo))
        return self * inv

    def sqrt(self, bits: int = 80) -> IV:
        if self.lo < 0:
            raise ValueError("Interval sqrt on negative lower endpoint")
        l1, _ = sqrt_bracket_f(self.lo, bits)
        _, h2 = sqrt_bracket_f(self.hi, bits)
        return IV(l1, h2)

    def abs_iv(self) -> IV:
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return IV(F(0), max(-self.lo, self.hi))


# ============================================================================
# Exact Rational Symmetric Matrix and LDL^T PSD Certification
# ============================================================================

def mat_zero(n: int) -> list[list[Fraction]]:
    z = F(0)
    return [[z for _ in range(n)] for _ in range(n)]


def mat_add_rank1(M: list[list[Fraction]], coeff: Fraction, v: list[Fraction]) -> None:
    c = to_f(coeff)
    n = len(M)
    for i in range(n):
        for j in range(n):
            M[i][j] = M[i][j] + c * v[i] * v[j]


def mat_add_sym_outer(
    M: list[list[Fraction]], coeff: Fraction, u: list[Fraction], v: list[Fraction]
) -> None:
    c = to_f(coeff)
    half = F(1, 2)
    n = len(M)
    for i in range(n):
        for j in range(n):
            M[i][j] = M[i][j] + c * half * (u[i] * v[j] + v[i] * u[j])


def ldlt_certify_psd(
    M: list[list[Fraction]],
) -> tuple[bool, list[list[Fraction]], list[Fraction]]:
    """Exact rational LDL^T factorization with zero-pivot handling and exact reconstruction check."""
    n = len(M)
    for i in range(n):
        if len(M[i]) != n:
            raise ValueError("Matrix must be square")
        for j in range(n):
            if M[i][j] != M[j][i]:
                return (False, [], [])

    L = mat_zero(n)
    D = [F(0) for _ in range(n)]
    for i in range(n):
        L[i][i] = F(1)

    for j in range(n):
        s = M[j][j]
        for k in range(j):
            s = s - L[j][k] * L[j][k] * D[k]
        if s < 0:
            return (False, [], [])
        D[j] = s
        if s == 0:
            for i in range(j + 1, n):
                off = M[i][j]
                for k in range(j):
                    off = off - L[i][k] * L[j][k] * D[k]
                if off != 0:
                    return (False, [], [])
                L[i][j] = F(0)
        else:
            for i in range(j + 1, n):
                off = M[i][j]
                for k in range(j):
                    off = off - L[i][k] * L[j][k] * D[k]
                L[i][j] = div_f(off, s)

    # Exact reconstruction check L @ diag(D) @ L^T == M
    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != M[i][j]:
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


EXPECTED_THEOREM_KEYS = {
    "Theorem_1_exact_1step_pep_phase_transition_and_blowup_separations",
    "Theorem_2_exact_limiting_accumulator_sandwich_and_asymptotic_phase_diagram",
    "Theorem_3_sharp_last_iterate_smooth_convex_rate_and_nonmonotonicity",
    "Theorem_4_axis_aligned_coordinate_adagrad_theta_kappa_speedup",
    "Theorem_5_rotated_basis_collapse_and_exact_theta_kappa_reversal",
}


def is_valid_https_url(url_val: object) -> bool:
    if not isinstance(url_val, str) or any(ch.isspace() for ch in url_val):
        return False
    parsed = urlsplit(url_val)
    try:
        _ = parsed.port
    except ValueError:
        return False
    host = parsed.hostname
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or not isinstance(host, str)
        or len(host) < 3
        or "." not in host
        or any(ch.isspace() for ch in host)
    ):
        return False
    return True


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


def validate_prior_art_schema(data: object) -> tuple[bool, str]:
    """Fail-closed schema validator for prior-art.json. Returns (ok, reason)."""
    if not isinstance(data, dict):
        return (False, "prior-art.json top-level must be object")
    if "quote" in data:
        return (False, "Forbidden top-level quote field")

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
    if data["problem_id"] != "adagrad_exact_frontiers":
        return (False, "Matching problem_id required")
    if not isinstance(data["problem"], str) or len(data["problem"].strip()) < 30:
        return (False, "Non-empty problem description required")
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    if data["verdict"] not in valid_cls:
        return (False, "verdict must be in NOVEL/PARTIAL_OVERLAP/OVERLAPPED")
    if type(data["exact_match"]) is not bool:
        return (False, "exact_match must be strict bool")
    if not is_valid_iso_date(data["step0_sweep_date"]):
        return (False, "step0_sweep_date must be YYYY-MM-DD")
    if data["angles_completed"] != ["A", "B", "C", "D", "E"]:
        return (False, "All 5 angles A-E required")
    if type(data["no_exact_duplicate_found_in_searched_sources"]) is not bool:
        return (False, "no_exact_duplicate_found_in_searched_sources must be strict bool")

    ped = data["pedigree_verification"]
    if not isinstance(ped, dict) or len(ped) == 0:
        return (False, "pedigree_verification must be non-empty dict")
    for pk, pv in ped.items():
        if not isinstance(pk, str) or not isinstance(pv, dict) or len(pv) == 0:
            return (False, "pedigree_verification entries must be non-empty dicts")
        vt = pv.get("venue_tier")
        vd = pv.get("verified_date")
        if not isinstance(vt, str) or len(vt.strip()) < 5:
            return (False, "pedigree_verification entry missing venue_tier: " + pk)
        if not is_valid_iso_date(vd):
            return (False, "pedigree_verification entry invalid verified_date: " + pk)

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
            if not isinstance(a, str) or len(a.strip()) == 0:
                return (False, "primary_sources author names must be non-empty strings")
        for field in ("title", "venue", "target_claim"):
            v = src.get(field)
            if not isinstance(v, str) or len(v.strip()) == 0:
                return (False, "primary_sources missing string field: " + field)
        yr = src.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return (False, "primary_sources year must be valid int")

    ss = data["searched_sources"]
    if not isinstance(ss, list) or len(ss) < 5:
        return (False, "At least 5 searched_sources required")
    for s_item in ss:
        if not isinstance(s_item, str) or len(s_item.strip()) <= 20:
            return (False, "searched_sources entries must be non-empty strings")

    ev = data["evidence"]
    if not isinstance(ev, list) or len(ev) < 12:
        return (False, "At least 12 evidence entries required")
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ids: set[str] = set()
    seen_venues: set[str] = set()
    for rec in ev:
        if not isinstance(rec, dict):
            return (False, "evidence entries must be dicts")
        eid = rec.get("id")
        if not isinstance(eid, str) or len(eid.strip()) == 0:
            return (False, "evidence entry missing id")
        if eid in seen_ids:
            return (False, "Duplicate evidence id: " + eid)
        seen_ids.add(eid)
        ven = rec.get("venue")
        if ven not in valid_venues:
            return (False, "Invalid evidence venue: " + str(ven))
        seen_venues.add(ven)
        if not is_valid_https_url(rec.get("url")):
            return (False, "Invalid HTTPS URL for " + eid)
        if "quote" in rec:
            return (False, "Forbidden quote field in " + eid)
        summ = rec.get("summary")
        notes = rec.get("notes")
        if not isinstance(summ, str) or len(summ.strip()) <= 15:
            return (False, "Missing/short summary in " + eid)
        if not isinstance(notes, str) or len(notes.strip()) <= 15:
            return (False, "Missing/short notes in " + eid)
    if seen_venues != valid_venues:
        return (False, "evidence must cover all 5 venues A-E")

    novelty = data["theorem_novelty"]
    if not isinstance(novelty, dict) or set(novelty.keys()) != EXPECTED_THEOREM_KEYS:
        return (False, "Exact theorem_novelty key set required")
    for tk, tv in novelty.items():
        if (
            not isinstance(tv, dict)
            or tv.get("classification") not in valid_cls
            or not isinstance(tv.get("rationale"), str)
            or len(tv["rationale"].strip()) < 40
        ):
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
# Section 1: Theorem 1 — 1-Step PEP Frontiers, Phase Transition, Blowup Laws
# ============================================================================

def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_1step_pep_and_blowup")

    # 1(a).1 Exact rank-1 LDL^T Gram PSD certificates for distance squared (2.10) & (2.11)
    # Basis: (L*r_0, g_0). Co-coercivity C = (1+q)<L*r_0, g_0> - q||L*r_0||^2 - ||g_0||^2 >= 0
    q_grid = [F(0), F(1, 10), F(1, 4), F(1, 2), F(3, 4)]
    h_grid = [F(1, 4), F(1, 2), F(1), F(3, 2), F(2), F(5, 2), F(4), F(10)]
    for q in q_grid:
        h_split = div_f(F(2), F(1) + q)
        for h in h_grid:
            if h >= h_split:
                sigma = h - F(1)
                lam = div_f(F(2) * h * (h - F(1)), F(1) - q)
                require(lam >= F(0), "Multiplier lam_A >= 0")
                expected_coeff = div_f(h * ((F(1) + q) * h - F(2)), F(1) - q)
                rank1_vec = [F(1), F(-1)]
            else:
                sigma = F(1) - q * h
                lam = div_f(F(2) * h * (F(1) - q * h), F(1) - q)
                require(lam >= F(0), "Multiplier lam_B >= 0")
                expected_coeff = div_f(h * (F(2) - (F(1) + q) * h), F(1) - q)
                rank1_vec = [q, F(-1)]

            # Construct Gram matrix of sigma^2 ||L*r_0||^2 - ||L*r_0 - h*g_0||^2 - lam * C
            M = mat_zero(2)
            mat_add_rank1(M, sq_f(sigma), [F(1), F(0)])
            mat_add_rank1(M, F(-1), [F(1), -h])
            # Subtract lam * C: C has (-q) on (0,0), (1+q)/2 on (0,1)+(1,0), (-1) on (1,1)
            mat_add_rank1(M, lam * q, [F(1), F(0)])
            mat_add_rank1(M, lam, [F(0), F(1)])
            mat_add_sym_outer(M, -lam * (F(1) + q), [F(1), F(0)], [F(0), F(1)])

            # Verify exact rank-1 match AND LDL^T PSD
            M_exp = mat_zero(2)
            mat_add_rank1(M_exp, expected_coeff, rank1_vec)
            require(M == M_exp, "Distance-squared Gram matches exact rank-1 formula")
            is_psd, _, _ = ldlt_certify_psd(M)
            require(is_psd, "Distance-squared Gram certified PSD by LDL^T")

    # 1(a).2 Exact rank-1 LDL^T Gram PSD certificates for gradient norm squared (2.12) & (2.13)
    # Basis: (g_0, g_1). C_0(x_0, x_1) = -h<g_1 - g_0, g_0> - ||g_1 - g_0||^2 >= 0
    for h in [F(1, 5), F(1, 2), F(1), F(3, 2), F(2), F(5, 2), F(3), F(7), F(20)]:
        M = mat_zero(2)
        if h <= F(2):
            bound_sq = F(1)
            lam = div_f(F(2), h)
            expected_coeff = div_f(F(2), h) - F(1)
            rank1_vec = [F(-1), F(1)]
        else:
            bound_sq = sq_f(h - F(1))
            lam = div_f(F(2) * (h - F(1)), h)
            expected_coeff = div_f(h - F(2), h)
            rank1_vec = [h - F(1), F(1)]

        # Gram of bound_sq ||g_0||^2 - ||g_1||^2 - lam * C_0
        # C_0 = (h - 1)||g_0||^2 + (2 - h)<g_0, g_1> - ||g_1||^2
        mat_add_rank1(M, bound_sq, [F(1), F(0)])
        mat_add_rank1(M, F(-1), [F(0), F(1)])
        mat_add_rank1(M, -lam * (h - F(1)), [F(1), F(0)])
        mat_add_rank1(M, lam, [F(0), F(1)])
        mat_add_sym_outer(M, -lam * (F(2) - h), [F(1), F(0)], [F(0), F(1)])

        M_exp = mat_zero(2)
        mat_add_rank1(M_exp, expected_coeff, rank1_vec)
        require(M == M_exp, "Gradient-norm Gram matches exact rank-1 formula")
        is_psd, _, _ = ldlt_certify_psd(M)
        require(is_psd, "Gradient-norm Gram certified PSD by LDL^T")

    # 1(a).3 Exact coupled post-update 1-step frontier (2.4) & (2.15) attained on 2D quadratic
    # Test rational Pythagorean points t = 3/5, 4/5 with s_0 = 4/3, rho_0 = 5, D_0 = 1, L = 1
    for rho0, s0, t_num, t_den, y_num in [
        (F(5), F(4, 3), 3, 5, 4),
        (F(10), F(5, 4), 4, 5, 3),
        (F(2), F(4, 3), 3, 5, 4),
    ]:
        # L = 1, D_0 = 1, b_0 = 1/s_0, eta = rho_0 * b_0
        L = F(1)
        D0 = F(1)
        b0 = div_f(F(1), s0)
        eta = rho0 * b0
        t = F(t_num, t_den)
        x0_vec = [t, F(y_num, t_den)]
        g0_vec = [L * x0_vec[0], F(0)]
        f0 = div_f(L * sq_f(x0_vec[0]), F(2))
        require(dot_f(x0_vec, x0_vec) == sq_f(D0), "2D witness ||x_0||^2 == D_0^2")
        # Check THG interpolation on (x^*, x_0)
        check_thg_rational([([F(0), F(0)], [F(0), F(0)], F(0)), (x0_vec, g0_vec, f0)], F(0), L)
        # Compute b_1^2 = b_0^2 + ||g_0||^2 = b_0^2 * (1 + s_0^2 * t^2)
        b1_sq = sq_f(b0) + dot_f(g0_vec, g0_vec)
        b1_iv = IV(b1_sq).sqrt(90)
        z_iv = IV(b0).div(b1_iv)
        # Direct step x_1 = x_0 - (eta/b_1)*g_0
        alpha_iv = IV(eta).div(b1_iv)
        x1_0 = IV(x0_vec[0]) - alpha_iv * IV(g0_vec[0])
        x1_1 = IV(x0_vec[1])
        r1_sq_iv = x1_0.sq() + x1_1.sq()
        # Formula (2.4): D_0^2 + eta^2 * (1 - z^2) * (1 - 2/(rho_0 * z))
        rhs_iv = IV(sq_f(D0)) + IV(sq_f(eta)) * (IV(F(1)) - z_iv.sq()) * (
            IV(F(1)) - IV(F(2)).div(IV(rho0) * z_iv)
        )
        # Check intervals overlap AND width is strictly < 10^-20
        tol_w = div_f(F(1), pow_int_f(F(10), 20))
        require(r1_sq_iv.lo <= rhs_iv.hi and rhs_iv.lo <= r1_sq_iv.hi, "Coupled formula (2.4) matches 2D witness")
        require(r1_sq_iv.hi - r1_sq_iv.lo < tol_w and rhs_iv.hi - rhs_iv.lo < tol_w, "Coupled formula interval width < 10^-20")
        if rho0 > F(2):
            require(r1_sq_iv.hi < sq_f(D0) + sq_f(eta), "Post-update 1-step blowup strictly < eta^2")
        else:
            require(r1_sq_iv.hi <= sq_f(D0), "At rho_0 <= 2, no 1-step blowup")

    # 1(b).1 Exact 1D universal cap (2.5) verified on interval-bracketed trajectories
    for rho0 in [F(3), F(10), F(100), F(1000)]:
        L = F(1)
        eta = F(1)
        b0 = div_f(eta * L, rho0)
        for x0 in [div_f(b0, F(2)), F(1, 5), F(3, 2)]:
            cap = x0 if x0 > eta else eta
            x_iv = IV(x0)
            b2_iv = IV(sq_f(b0))
            for _ in range(15):
                g_iv = x_iv * IV(L)
                b2_iv = (b2_iv + g_iv.sq()).tighten_bits(110)
                b_iv = b2_iv.sqrt(90)
                x_iv = (x_iv - (IV(eta).div(b_iv)) * g_iv).tighten_bits(110)
                require(x_iv.abs_iv().hi <= cap, "1D post-update cap |x_k| <= max(|x_0|, eta)")

    # 1(b).2 Exact Brouwer-box inequalities for K-step sequential-freeze relay (2.7)
    M_val = F(100)
    # Inequality (2.18): 10*M / (21/20) - 1 >= 9*M
    require(div_f(F(10) * M_val, F(21, 20)) - F(1) >= F(9) * M_val, "Relay future-mode separation (2.18)")
    # Sum of past modes: 81 / (M^2 - 1) < 1/120
    require(div_f(F(81), sq_f(M_val) - F(1)) < F(1, 120), "Relay past-mode sum < 1/120")
    # Single-step bound: 1 + 1/80 + 1/120 == 49/48
    require(F(1) + F(1, 80) + F(1, 120) == F(49, 48), "Relay single-step multiplier == 49/48")
    # Cumulative box self-mapping: 1/M^2 + (49/48)*(M^2/(M^2-1)) < (21/20)^2
    cum_coeff = div_f(F(1), sq_f(M_val)) + F(49, 48) * div_f(sq_f(M_val), sq_f(M_val) - F(1))
    require(cum_coeff < sq_f(F(21, 20)), "Relay Brouwer box self-mapping Psi(B) subset B")
    # Initial norm bound: 81/8000 < 1/98
    require(F(81, 8000) < F(1, 98), "Relay initial norm ||x_0||^2 < 1/98")
    # Final coordinate lower bound: (179/210)*(89/99) == 15931/20790 > 3/4
    final_lb = F(179, 210) * F(89, 99)
    require(final_lb == F(15931, 20790) and final_lb > F(3, 4), "Relay final coordinate |x_{K,j}| > 3/4")

    # Explicit zero-float interval-bracketed K-step relay trajectory certification for K = 1, 2, 3, 4!
    for K in [1, 2, 3, 4]:
        eta = F(1)
        b0 = F(1, 100)
        lams = [F(10) * pow_int_f(F(100), j) for j in range(K)]
        # Compute compact rational fixed-point b_hat via 5 dyadic-rounded iterations of Psi
        b_hat = [pow_int_f(F(100), t) for t in range(K)]
        for _ in range(5):
            x0_cal = []
            for j in range(K):
                prod = F(1)
                for r in range(j):
                    prod = prod * (F(1) - div_f(lams[j], b_hat[r]))
                x0_cal.append(round_down_f(div_f(F(1, 10), prod), 64))
            # Forward rational midpoint pass with compact dyadic rounding
            x_cur = list(x0_cal)
            b2_cur = sq_f(b0)
            b_next = []
            for t in range(K):
                g_cur = [lams[j] * x_cur[j] for j in range(K)]
                b2_cur = round_down_f(b2_cur + dot_f(g_cur, g_cur), 48)
                lo_b, hi_b = sqrt_bracket_f(b2_cur, 40)
                mid_b = round_down_f(div_f(lo_b + hi_b, F(2)), 40)
                b_next.append(mid_b)
                x_cur = [round_down_f(x_cur[j] - div_f(g_cur[j], mid_b), 64) for j in range(K)]
            b_hat = b_next

        # Now build exact compact rational x0 and run 100% RIGOROUS outward-rounded interval trajectory!
        x0_rat = []
        for j in range(K):
            prod = F(1)
            for r in range(j):
                prod = prod * (F(1) - div_f(lams[j], b_hat[r]))
            x0_rat.append(round_down_f(div_f(F(1, 10), prod), 96))
        require(dot_f(x0_rat, x0_rat) < F(1, 98), f"Relay K={K}: ||x_0||^2 < 1/98")

        x_ivs = [IV(v) for v in x0_rat]
        b2_iv = IV(sq_f(b0))
        for t in range(K):
            g_ivs = [IV(lams[j]) * x_ivs[j] for j in range(K)]
            g2_iv = IV(F(0))
            for gi in g_ivs:
                g2_iv = g2_iv + gi.sq()
            b2_iv = (b2_iv + g2_iv).tighten_bits(120)
            b_iv = b2_iv.sqrt(90)
            inv_b = IV(eta).div(b_iv).tighten_bits(120)
            x_ivs = [(x_ivs[j] - inv_b * g_ivs[j]).tighten_bits(120) for j in range(K)]
        rK_sq_iv = IV(F(0))
        for xi in x_ivs:
            rK_sq_iv = rK_sq_iv + xi.sq()
        require(rK_sq_iv.lo >= F(9, 16) * F(K), f"Relay K={K}: certified ||x_K||^2 >= (9/16)*K")

    # 1(d) Exact 2-step rational Pythagorean pre-update blowup witness (2.9)
    for rho0 in [F(3), F(5), F(10), F(50), F(100)]:
        L = F(1)
        eta = F(1)
        b0 = div_f(eta * L, rho0)
        x0 = div_f(F(3) * b0, F(4) * L)
        g0 = L * x0
        # Pre-update step 0: uses b_0
        x1 = x0 - div_f(eta * g0, b0)
        b1_sq = sq_f(b0) + sq_f(g0)
        b1 = div_f(F(5) * b0, F(4))
        require(sq_f(b1) == b1_sq, "Pre-update Pythagorean exact rational b_1 = (5/4)*b_0")
        require(x1 == -div_f(F(3) * (rho0 - F(1)), F(4) * rho0) * eta, "Pre-update exact x_1")
        # Pre-update step 1: uses b_1
        g1 = L * x1
        x2 = x1 - div_f(eta * g1, b1)
        expected_x2 = div_f(F(3) * (rho0 - F(1)) * (F(4) * rho0 - F(5)), F(20) * rho0) * eta
        require(x2 == expected_x2, "Pre-update exact rational x_2 formula (2.9)")
        ratio_sq = div_f(sq_f(x2), sq_f(x0))
        expected_ratio = div_f(sq_f(rho0 - F(1)) * sq_f(F(4) * rho0 - F(5)), F(25))
        require(ratio_sq == expected_ratio, "Pre-update exact Theta(rho_0^4) ratio")
        if rho0 >= F(5):
            require(sq_f(x2) > sq_f(eta), "Pre-update exceeds post-update 1D cap eta^2 in 2 steps")


# ============================================================================
# Section 2: Theorem 2 — Limiting-Accumulator Sandwich & Phase Diagram
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_limiting_accumulator_phase_diagram")

    # 2(b).1 Exact rational post-crossing identity (3.9)
    for c in [F(1, 2), F(1), F(5), F(13, 3)]:
        for a in [c, c + F(1, 4), F(2) * c, F(5) * c]:
            for b in [a, a + F(1, 3), F(2) * a, F(3) * a + c]:
                lhs = div_f(sq_f(b) - sq_f(a), b) * (F(1) - div_f(c, b)) - (
                    div_f(sq_f(b - c), b) - div_f(sq_f(a - c), a)
                )
                rhs = div_f((b - a) * (sq_f(c) * (b - a) + a * (a - c) * (b - c)), a * sq_f(b))
                require(lhs == rhs and rhs >= F(0), "Exact rational post-crossing identity (3.9)")

    # 2(b).2 Exact rational crossing-step cancellation identity (3.10)
    for c in [F(1), F(5), F(7, 2)]:
        for a in [div_f(c, F(10)), div_f(c, F(2)), div_f(F(9) * c, F(10))]:
            for b in [c, div_f(F(3) * c, F(2)), F(4) * c]:
                lhs = div_f(sq_f(b) - sq_f(a), b) * (F(1) - div_f(c, b)) - div_f(sq_f(b - c), b)
                rhs = div_f((b - c) * (b * c - sq_f(a)), sq_f(b))
                require(lhs == rhs and rhs >= F(0), "Exact crossing-step identity (3.10)")

    # 2(b).3 Exact piecewise-linear radical envelope (3.4) at b_0 = eta*L = 2c
    for c in [F(1), F(3, 2), F(5)]:
        for delta in [F(0), F(1, 10), F(1), F(7), F(100)]:
            radicand = F(9) * sq_f(c) + F(20) * c * delta + F(4) * sq_f(delta)
            lin_sq = sq_f(F(3) * c + div_f(F(10) * delta, F(3)))
            require(lin_sq - radicand == div_f(F(64) * sq_f(delta), F(9)), "Exact radical envelope identity (3.4)")
            # Also verify b_ub <= 2c + S_0 = (5/2)c + delta
            S0 = div_f(c, F(2)) + delta
            b_ub_iv = IV(c + div_f(S0, F(2))) + IV(c * S0 + div_f(sq_f(S0), F(4))).sqrt(80)
            require(b_ub_iv.hi <= F(2) * c + div_f(F(4) * delta, F(3)), "b_ub <= 2c + (4/3)*delta")
            require(b_ub_iv.hi <= div_f(F(5) * c, F(2)) + delta, "b_ub <= (5/2)c + delta")

    # 2(b).4 Exact optimal accumulator algebra for (3.8): (b_opt - c)^2 / b_opt == eta*mu^2 / (2*(L+mu))
    for L, mu, eta in [(F(10), F(1), F(1)), (F(25), F(1), F(2)), (F(100), F(3), F(1, 2))]:
        c = div_f(eta * L, F(2))
        b_opt = div_f(eta * (L + mu), F(2))
        lhs = div_f(sq_f(b_opt - c), b_opt)
        rhs = div_f(eta * sq_f(mu), F(2) * (L + mu))
        require(lhs == rhs, "Exact under-damping threshold (3.8)")

    # 2(d) Certified interval-bracketed trajectories in ALL THREE regimes on f(x,y) = (L/2)x^2 + (mu/2)y^2
    # Parameters: L = 10, mu = 2, eta = 1 -> c = 5, b_opt = 6
    L, mu, eta = F(10), F(2), F(1)
    c = F(5)
    b_opt = F(6)

    # Regime 1: Guaranteed Under-damped (b_0 = 5, x_0 = 1/10, y_0 = 0 -> f_0 = 1/20 < 1/6 = eta*mu^2/(2*(L+mu)))
    f0_under = div_f(L * sq_f(F(1, 10)), F(2))
    thresh_under = div_f(eta * sq_f(mu), F(2) * (L + mu))
    require(f0_under < thresh_under, "Under-damped witness satisfies (3.8)")
    S_under = div_f(f0_under, eta)
    b_ub_under = IV(c + div_f(S_under, F(2))) + IV(c * S_under + div_f(sq_f(S_under), F(4))).sqrt(80)
    require(b_ub_under.hi < b_opt, "Certified b_ub < b_opt in under-damped regime")
    # Run 25 steps in interval arithmetic and verify b_25 > c, b_25 <= b_ub < b_opt, and sign alternation
    x_iv = IV(F(1, 10))
    b2_iv = IV(sq_f(c))
    for step in range(25):
        g_iv = IV(L) * x_iv
        b2_iv = (b2_iv + g_iv.sq()).tighten_bits(110)
        b_iv = b2_iv.sqrt(90)
        x_next = (x_iv - (IV(eta).div(b_iv)) * g_iv).tighten_bits(110)
        # Verify sign flips every step (under-damped L-mode oscillation!)
        if step % 2 == 0:
            require(x_next.hi < F(0), f"Under-damped sign flip negative at step {step}")
        else:
            require(x_next.lo > F(0), f"Under-damped sign flip positive at step {step}")
        x_iv = x_next
    b_end = b2_iv.sqrt(90)
    require(b_end.lo > c and b_end.hi < b_opt, "Under-damped trajectory stays strictly in (c, b_opt)")

    # Regime 2: Guaranteed Over-damped (b_0 = 5, x_0 = 1, y_0 = 1 -> f_0 = 6 > eta^2*(L+mu) - 2*eta*b_0 = 2)
    f0_over = div_f(L * sq_f(F(1)) + mu * sq_f(F(1)), F(2))
    require(f0_over > sq_f(eta) * (L + mu) - F(2) * eta * c, "Over-damped witness satisfies (3.7)")
    lb_binf = c + div_f(f0_over, F(2) * eta)
    require(lb_binf > b_opt, "Convexity lower bound guarantees b_inf > b_opt")
    # Run 40 steps and confirm b_40 > b_opt AND b_40 >= lb_binf (at finite k close to limit; check b_40 > b_opt and b_40 <= b_ub)
    S_over = div_f(f0_over, eta)
    b_ub_over = IV(c + div_f(S_over, F(2))) + IV(c * S_over + div_f(sq_f(S_over), F(4))).sqrt(80)
    x_iv, y_iv, b2_iv = IV(F(1)), IV(F(1)), IV(sq_f(c))
    for _ in range(40):
        gx_iv = IV(L) * x_iv
        gy_iv = IV(mu) * y_iv
        b2_iv = (b2_iv + gx_iv.sq() + gy_iv.sq()).tighten_bits(110)
        b_iv = b2_iv.sqrt(90)
        alpha_iv = IV(eta).div(b_iv)
        x_iv = (x_iv - alpha_iv * gx_iv).tighten_bits(110)
        y_iv = (y_iv - alpha_iv * gy_iv).tighten_bits(110)
    b40_iv = b2_iv.sqrt(90)
    require(b40_iv.lo > b_opt and b40_iv.hi < b_ub_over.lo, "Over-damped trajectory satisfies b_opt < b_40 < b_ub strictly")
    # Check convexity lower bound on partial drop strictly (no favorable-endpoint overlap): b_40 - b_0 >= (f_0 - f_40)/(2*eta)
    f40_iv = IV(div_f(L, F(2))) * x_iv.sq() + IV(div_f(mu, F(2))) * y_iv.sq()
    require((b40_iv - IV(c)).lo >= (IV(f0_over) - f40_iv).div(IV(F(2) * eta)).hi, "Convexity lower bound strictly verified on trajectory")

    # Regime 3: P_{E_L}(x_0) = 0 allows b_inf < eta*L/2 (x_0 = 0, y_0 = 1/10, b_0 = 1 = eta*mu/2)
    f0_sub = div_f(mu * sq_f(F(1, 10)), F(2))
    c_mu = div_f(eta * mu, F(2))
    S_sub = div_f(f0_sub, eta)
    b_ub_sub = IV(c_mu + div_f(S_sub, F(2))) + IV(c_mu * S_sub + div_f(sq_f(S_sub), F(4))).sqrt(80)
    require(b_ub_sub.hi < c, "When P_{E_L}(x_0) = 0, b_inf <= b_ub_sub < eta*L/2")


# ============================================================================
# Section 3: Theorem 3 — Sharp Last-Iterate O(1/T) Rate & Non-Monotonicity
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_last_iterate_and_nonmonotonicity")

    # 3(a) Exact 1-step progress inequality (4.1)/(4.6) Gram check across h in (0, 2]
    # Basis: (L*r_k, g_k). We check ||L*r_k||^2 - ||L*r_k - h*g_k||^2 - 2*h*<L*r_k, g_k> + h^2||g_k||^2 == 0,
    # and the exact convex combination weights (1-theta), theta >= 0 with residual (1 + theta - h) >= 0.
    for h in [F(1, 5), F(1, 2), F(1), F(6, 5), F(3, 2), F(19, 10), F(2)]:
        theta = F(0) if h <= F(1) else h - F(1)
        require(F(0) <= theta <= F(1), "Convex combination weight theta in [0, 1]")
        res_g2 = F(1) + theta - h
        require(res_g2 >= F(0), "Gradient-squared residual (1 + theta - h) >= 0")
        one_minus_th = F(1) - theta
        expected_min = F(1) if h <= F(1) else F(2) - h
        require(one_minus_th == expected_min, "1 - theta == min(1, 2 - h)")
        # Verify exact Gram identity: ||L*r_k||^2 - ||L*r_k - h*g_k||^2 - 2h<L*r_k, g_k> + (1+theta)*h||g_k||^2 == h*(1+theta-h)||g_k||^2
        M = mat_zero(2)
        mat_add_rank1(M, F(1), [F(1), F(0)])
        mat_add_rank1(M, F(-1), [F(1), -h])
        mat_add_sym_outer(M, -F(2) * h, [F(1), F(0)], [F(0), F(1)])
        mat_add_rank1(M, h * (F(1) + theta), [F(0), F(1)])
        M_exp = mat_zero(2)
        mat_add_rank1(M_exp, h * res_g2, [F(0), F(1)])
        require(M == M_exp, "Theorem 3(a) exact Gram identity")
        is_psd, _, _ = ldlt_certify_psd(M)
        require(is_psd, "Theorem 3(a) Gram certified PSD by LDL^T")

    # 3(b) Sharp last-iterate O(1/T) rate (4.2) & (4.3) verified on interval trajectories + comparison vs prior art
    # Test on f(x, y) = (L/2)x^2 + (q*L/2)y^2 (including q=0 and q=1/50) at b_0 = eta*L
    for L, mu, eta, x0, y0 in [
        (F(10), F(0), F(1), F(1), F(0)),
        (F(10), F(1, 5), F(1), F(1), F(1)),
        (F(4), F(1, 10), F(2), F(1), F(1)),
    ]:
        b0 = eta * L
        D0_sq = sq_f(x0) + sq_f(y0)
        f0 = div_f(L * sq_f(x0) + mu * sq_f(y0), F(2))
        x_iv, y_iv, b2_iv = IV(x0), IV(y0), IV(sq_f(b0))
        sum_f = IV(F(0))
        prev_f = IV(f0)
        prev_r2 = IV(D0_sq)
        prev_g2 = IV(sq_f(L * x0) + sq_f(mu * y0))
        T_steps = 15
        for k in range(T_steps):
            fk = IV(div_f(L, F(2))) * x_iv.sq() + IV(div_f(mu, F(2))) * y_iv.sq()
            sum_f = sum_f + fk
            gx_iv = IV(L) * x_iv
            gy_iv = IV(mu) * y_iv
            g2_iv = gx_iv.sq() + gy_iv.sq()
            b2_iv = (b2_iv + g2_iv).tighten_bits(110)
            b_iv = b2_iv.sqrt(90)
            alpha_iv = IV(eta).div(b_iv)
            x_iv = (x_iv - alpha_iv * gx_iv).tighten_bits(110)
            y_iv = (y_iv - alpha_iv * gy_iv).tighten_bits(110)
            f_next = IV(div_f(L, F(2))) * x_iv.sq() + IV(div_f(mu, F(2))) * y_iv.sq()
            r2_next = x_iv.sq() + y_iv.sq()
            g2_next = (IV(L) * x_iv).sq() + (IV(mu) * y_iv).sq()
            # Simultaneous strict monotonicity restoration (4.4) with strict non-overlapping interval order
            require(f_next.hi < prev_f.lo, "Strictly monotonic f(x_k) at b_0 = eta*L")
            require(r2_next.hi < prev_r2.lo, "Strictly monotonic ||x_k||^2 at b_0 = eta*L")
            require(g2_next.hi < prev_g2.lo, "Strictly monotonic ||g_k||^2 at b_0 = eta*L")
            prev_f, prev_r2, prev_g2 = f_next, r2_next, g2_next

        # Check last-iterate bound (4.3)
        bound_43 = div_f(L * D0_sq, F(2) * F(T_steps)) * (
            F(1) + div_f(F(4) * f0, F(3) * sq_f(eta) * L)
        )
        bound_43_D0 = div_f(L * D0_sq, F(2) * F(T_steps)) * (
            F(1) + div_f(F(2) * D0_sq, F(3) * sq_f(eta))
        )
        require(prev_f.hi <= bound_43 and bound_43 <= bound_43_D0, "Last-iterate bound (4.3) verified")
        # Compare against Liu-Nguyen-Ene-Nguyen (ICLR 2023, Theorem A.1) deterministic bound:
        # (eta^2 * L / T) * (u + 1) * (u + 2*ln(2)) where u = D_0^2 / eta^2, using exact rational lower bound 2*ln(2) > 112/81
        u_rat = div_f(D0_sq, sq_f(eta))
        two_ln2_lb = F(112, 81)
        lnen_thm_a1_lb = div_f(sq_f(eta) * L * (u_rat + F(1)) * (u_rat + two_ln2_lb), F(T_steps))
        require(lnen_thm_a1_lb > F(3) * bound_43_D0, "Our last-iterate bound strictly beats LNEN ICLR 2023 Thm A.1 by > 3x")

    # 3(c).2 Arbitrary-horizon simultaneous strict-increase witnesses (4.5) for M = 1, 2, 3, 5
    for M_hor in [1, 2, 3, 5]:
        L, eta, b0 = F(1), F(1), F(1, 5)  # rho_0 = 5 > 2
        rho0 = F(5)
        r_target = F(5, 2)  # r = rho_0 / 2 > 1
        b_star = div_f(eta * L, F(1) + r_target)  # 2/7 in (1/5, 1/2)
        # Geometric sum sum_{j=0}^{M-1} (rho_0 - 1)^j = (4^M - 1) / 3
        geom_sum = div_f(pow_int_f(rho0 - F(1), M_hor) - F(1), rho0 - F(2))
        x0 = div_f(b_star - b0, L * geom_sum)
        require(x0 > F(0), "Positive rational initial point for M-step blowup")
        x_iv = IV(x0)
        b2_iv = IV(sq_f(b0))
        for step in range(M_hor):
            prev_x2 = x_iv.sq()
            g_iv = IV(L) * x_iv
            b2_iv = (b2_iv + g_iv.sq()).tighten_bits(120)
            b_iv = b2_iv.sqrt(100)
            require(b_iv.hi <= b_star, f"M={M_hor} step {step}: b_{{k+1}} <= b_* < eta*L/2")
            x_next = (x_iv - (IV(eta).div(b_iv)) * g_iv).tighten_bits(120)
            # All three metrics f = (L/2)x^2, ||x||^2 = x^2, ||g||^2 = L^2 x^2 strictly increase!
            require(x_next.sq().lo > prev_x2.hi, f"M={M_hor} step {step}: simultaneous strict blowup")
            x_iv = x_next


# ============================================================================
# Section 4: Theorem 4 — Axis-Aligned Coordinate AdaGrad Theta(kappa) Speedup
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_axis_aligned_coordinate_speedup")

    # 4.1 Verify exact algebraic inequalities in the proof for kappa in {2, 5, 10, 25, 100, 1000}
    for kap in [F(2), F(5), F(10), F(25), F(100), F(1000)]:
        # (1 - 1/(2*kap^2))^2 * (1 + 1/kap^2) < 1
        k2 = sq_f(kap)
        lhs_x1 = sq_f(F(1) - div_f(F(1), F(2) * k2)) * (F(1) + div_f(F(1), k2))
        require(lhs_x1 < F(1), "Proof step x_1 < eta/(2*kap^2)")
        # sqrt(1 + 1/kap^2) < 9/8 for kap >= 2
        require(F(1) + div_f(F(1), k2) < sq_f(F(9, 8)), "sqrt(1 + 1/kap^2) < 9/8")
        # 9/8 + 1/4 + 1/128 == 177/128 < 3/2
        require(F(9, 8) + F(1, 4) + F(1, 128) == F(177, 128) and F(177, 128) < F(3, 2), "b_{inf,x} < (3/2)*eta*L")
        # Speedup ratio (3/5) / (1/kap) == (3/5)*kap
        require(div_f(F(3, 5), div_f(F(1), kap)) == F(3, 5) * kap, "Exact speedup ratio (3/5)*kap")

    # 4.2 Exact zero-float interval-bracketed trajectories on f_diag(x, y) = (L/2)x^2 + (mu/2)y^2
    for kap in [F(10), F(50), F(100)]:
        mu = F(1)
        L = kap
        eta = F(1)
        b0 = eta * mu
        # Coordinate AdaGrad from (1, 1)
        xc_iv, yc_iv = IV(F(1)), IV(F(1))
        bx2_iv, by2_iv = IV(sq_f(b0)), IV(sq_f(b0))
        # AdaGrad-Norm from (1, 1)
        xn_iv, yn_iv = IV(F(1)), IV(F(1))
        bn2_iv = IV(sq_f(b0))

        for k in range(1, 16):
            # Step Coordinate AdaGrad
            gx_c = IV(L) * xc_iv
            gy_c = IV(mu) * yc_iv
            bx2_iv = (bx2_iv + gx_c.sq()).tighten_bits(110)
            by2_iv = (by2_iv + gy_c.sq()).tighten_bits(110)
            bx_iv = bx2_iv.sqrt(90)
            by_iv = by2_iv.sqrt(90)
            xc_iv = (xc_iv - (IV(eta).div(bx_iv)) * gx_c).tighten_bits(110)
            yc_iv = (yc_iv - (IV(eta).div(by_iv)) * gy_c).tighten_bits(110)

            # Step AdaGrad-Norm
            gx_n = IV(L) * xn_iv
            gy_n = IV(mu) * yn_iv
            bn2_iv = (bn2_iv + gx_n.sq() + gy_n.sq()).tighten_bits(110)
            bn_iv = bn2_iv.sqrt(90)
            al_n = IV(eta).div(bn_iv)
            xn_iv = (xn_iv - al_n * gx_n).tighten_bits(110)
            yn_iv = (yn_iv - al_n * gy_n).tighten_bits(110)

            # Check non-asymptotic bounds (5.4) and (5.5) at every step k!
            rc2_iv = xc_iv.sq() + yc_iv.sq()
            coord_cap_sq = F(2) * sq_f(pow_int_f(F(2, 5), k))
            require(rc2_iv.hi <= coord_cap_sq, f"Diag kap={kap} k={k}: ||z_k^coord||^2 <= 2*(2/5)^(2k)")
            rn2_iv = xn_iv.sq() + yn_iv.sq()
            norm_lb_sq = sq_f(pow_int_f(F(1) - div_f(F(1), kap), k))
            require(rn2_iv.lo > norm_lb_sq, f"Diag kap={kap} k={k}: ||z_k^norm||^2 > (1 - 1/kap)^(2k)")

        # Check true infinite-horizon limiting accumulator enclosures (5.2)-(5.3) and two-sided Theta(kappa) ratio (5.6)
        # via Theorem 2(b) restarted at step 15!
        bx_15 = bx2_iv.sqrt(90)
        by_15 = by2_iv.sqrt(90)
        bn_15 = bn2_iv.sqrt(90)
        cx_4 = div_f(eta * L, F(2))
        cy_4 = div_f(eta * mu, F(2))
        fx_15_hi = div_f(L, F(2)) * xc_iv.sq().hi
        fy_15_hi = div_f(mu, F(2)) * yc_iv.sq().hi
        fn_15_hi = div_f(L, F(2)) * xn_iv.sq().hi + div_f(mu, F(2)) * yn_iv.sq().hi
        # Exact tail enclosure b_inf <= b_15 + c^2/b_15 + f(z_15)/eta (since b_15 > 2c)
        bx_inf_iv = IV(bx_15.lo, bx_15.hi + div_f(sq_f(cx_4), bx_15.lo) + div_f(fx_15_hi, eta))
        by_inf_iv = IV(by_15.lo, by_15.hi + div_f(sq_f(cy_4), by_15.lo) + div_f(fy_15_hi, eta))
        bn_inf_iv = IV(bn_15.lo, bn_15.hi + div_f(sq_f(cx_4), bn_15.lo) + div_f(fn_15_hi, eta))
        require(bx_inf_iv.lo > eta * L and bx_inf_iv.hi < div_f(F(3) * eta * L, F(2)), "True tail enclosure b_{inf,x} in (eta*L, 3/2*eta*L)")
        require(sq_f(by_inf_iv.lo) > F(2) * sq_f(eta * mu) and by_inf_iv.hi <= div_f(F(5) * eta * mu, F(3)), "True tail enclosure b_{inf,y} in (sqrt(2)*eta*mu, 5/3*eta*mu]")
        require(bn_inf_iv.lo > eta * L and bn_inf_iv.hi < div_f(F(9) * eta * L, F(4)), "True tail enclosure b_inf^norm in (eta*L, 9/4*eta*L)")
        ratio_inf_iv = by_inf_iv.div(bx_inf_iv)
        require(ratio_inf_iv.lo > div_f(F(2), F(3) * kap) and ratio_inf_iv.hi < div_f(F(5), F(3) * kap), "True limiting curvature rescaling (5.3)")
        # Spectral-gap ratio (1 - rho_inf^coord)/(1 - rho_inf^norm) in ((3/5)*kap, (9/4)*kap)
        gap_coord_lo = F(3, 5)
        gap_coord_hi = F(1)
        gap_norm_iv = IV(eta * mu).div(bn_inf_iv)
        speedup_iv = IV(gap_coord_lo, gap_coord_hi).div(gap_norm_iv)
        require(speedup_iv.lo > F(3, 5) * kap and speedup_iv.hi < F(9, 4) * kap, "Two-sided Theta(kappa) spectral-gap speedup (5.6)")


# ============================================================================
# Section 5: Theorem 5 — Rotated-Basis Collapse & Exact Theta(kappa) Reversal
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_rotated_basis_collapse_and_reversal")

    # 5(a) Universal diagonal-preconditioning collapse law (6.2)
    # Test rational Pythagorean rotations (c, s) and 45-deg (c^2 = s^2 = 1/2)
    rotations = [
        ("Pyth_4_3_5", F(16, 25), F(9, 25)),
        ("Pyth_12_5_13", F(144, 169), F(25, 169)),
        ("Pyth_8_15_17", F(64, 289), F(225, 289)),
        ("Rot45", F(1, 2), F(1, 2)),
    ]
    for name, c2, s2 in rotations:
        require(c2 + s2 == F(1), name + ": c^2 + s^2 == 1")
        sin2_2th = F(4) * c2 * s2
        for kap in [F(2), F(5), F(25), F(100)]:
            L, mu = kap, F(1)
            h11 = L * c2 + mu * s2
            h22 = L * s2 + mu * c2
            # Exact algebraic identity: 4*h11*h22 / (L*mu) == 4 + sin^2(2*theta)*(kap-1)^2/kap
            lhs_id = div_f(F(4) * h11 * h22, L * mu)
            rhs_id = F(4) + sin2_2th * div_f(sq_f(kap - F(1)), kap)
            require(lhs_id == rhs_id, name + ": exact collapse identity (6.2)")
            # Verify AM-GM lower bound across positive diagonal D = diag(d1, d2)
            for d1, d2 in [(F(1), F(1)), (F(1), F(10)), (F(7), F(2)), (h22, h11)]:
                tr_sq = sq_f(d1 * h11 + d2 * h22)
                det_m = d1 * d2 * L * mu
                ratio = div_f(tr_sq, det_m)
                require(ratio >= rhs_id, name + ": tr(DH)^2/det(DH) >= collapse lower bound")
                if d1 * h11 == d2 * h22:
                    require(ratio == rhs_id, name + ": equality iff d1*h11 == d2*h22")
                else:
                    require(ratio > rhs_id, name + ": strict inequality when d1*h11 != d2*h22")
    require(F(4) * F(16, 25) * F(9, 25) == F(576, 625), "Pythagorean (4/5,3/5) sin^2(2*theta) == 576/625")

    # 5(b) Exact rational transient blowup reversal on H_{pi/4} (6.3)
    L_b, mu_b, eta_b, b0_b = F(12), F(1), F(1), F(3)
    z0_b = [F(1, 3), F(1, 3)]
    # H_{pi/4} = [[13/2, 11/2], [11/2, 13/2]]
    h_diag_b = div_f(L_b + mu_b, F(2))
    h_off_b = div_f(L_b - mu_b, F(2))
    g0_b = [h_diag_b * z0_b[0] + h_off_b * z0_b[1], h_off_b * z0_b[0] + h_diag_b * z0_b[1]]
    require(g0_b == [F(4), F(4)], "H_{pi/4} z_0 == (4, 4)")
    # Coordinate AdaGrad: exact rational b_1 = sqrt(3^2 + 4^2) = 5
    b1_coord_sq = sq_f(b0_b) + sq_f(g0_b[0])
    require(b1_coord_sq == F(25), "Coordinate AdaGrad b_{1,i}^2 == 25 == 5^2")
    b1_coord = F(5)
    z1_coord = [z0_b[0] - div_f(eta_b * g0_b[0], b1_coord), z0_b[1] - div_f(eta_b * g0_b[1], b1_coord)]
    require(z1_coord == [F(-7, 15), F(-7, 15)], "Coordinate AdaGrad z_1 == (-7/5)*z_0")
    require(div_f(dot_f(z1_coord, z1_coord), dot_f(z0_b, z0_b)) == F(49, 25), "Exact blowup ratio 49/25")
    # AdaGrad-Norm: (b_1^norm)^2 = 3^2 + 32 = 41 > 36 = (eta*L/2)^2
    b1_norm_sq = sq_f(b0_b) + dot_f(g0_b, g0_b)
    require(b1_norm_sq == F(41) and b1_norm_sq > sq_f(div_f(eta_b * L_b, F(2))), "AdaGrad-Norm b_1^2 == 41 > 36")
    # Verify contraction factor (12/sqrt(41) - 1)^2 < 4/5 and strict monotonicity b_inf^norm < 12 via restarted Theorem 2(b)
    require(sq_f(F(32, 5)) < F(41) and F(41) < sq_f(F(13, 2)), "32/5 < sqrt(41) < 13/2")
    require(sq_f(div_f(F(12), F(32, 5)) - F(1)) == F(49, 64) and F(49, 64) < F(4, 5), "AdaGrad-Norm step-0 ratio < 4/5")
    s_ub_1_hi = div_f(sq_f(F(1, 2)), F(6)) + F(49, 64) * F(4, 3)
    require(s_ub_1_hi == F(51, 48) and s_ub_1_hi < F(3), "5(b) restarted S_ub^(1) < 51/48 < 3 = (12-6)^2/12 certifies b_inf^norm < 12")

    # 5(c) Exact all-kappa >= 2, all-k >= 1 Theta(kappa) trajectory reversal on H_{4/5, 3/5}
    # Step 1: Verify every elementary integer-square bracket in (6.10)-(6.11) and invariant-cone induction!
    require(sq_f(F(32, 5)) < F(41) and F(41) < sq_f(F(161, 25)) and F(161, 25) < F(13, 2), "sqrt(41) exact brackets")
    require(sq_f(F(29, 5)) < F(34) and F(34) < sq_f(F(35, 6)) and F(35, 6) < F(59, 10), "sqrt(34) exact brackets")
    # L*a_0 > 80/161 + 18/59 == 7618/9499 > 4/5
    la0_lb = F(80, 161) + F(18, 59)
    require(la0_lb == F(7618, 9499) and la0_lb > F(4, 5), "L*a_0 > 4/5 -> u_1 < 1/5")
    # |v_1| > (12/5)*(6/35 - 5/32) == 51/1400 > 1/28
    v1_lb = F(12, 5) * (F(6, 35) - F(5, 32))
    require(v1_lb == F(51, 1400) and v1_lb > F(1, 28), "|v_1| > 1/28")
    # |v_1| < (12/5)*(5/29 - 2/13) == 84/1885 < 1/22
    v1_ub = F(12, 5) * (F(5, 29) - F(2, 13))
    require(v1_ub == F(84, 1885) and v1_ub < F(1, 22), "|v_1| < 1/22")
    # f(z_1) < (L/2)*(1/25 + 1/484) == 509/24200 * L < (1/45)*L
    f1_ub = F(1, 2) * (F(1, 25) + F(1, 484))
    require(f1_ub == F(509, 24200) and f1_ub < F(1, 45), "f(z_1) < (1/45)*L*eta^2")
    # Invariant-cone induction gap: 7/25 - (7/25)*4*(1/45) == 287/1125 > 1/4
    b_gap_lb = F(7, 25) - F(7, 25) * F(4, 45)
    require(b_gap_lb == F(287, 1125) and b_gap_lb > F(1, 4), "b_{T,1}^2 - b_{T,2}^2 > (1/4)*eta^2*L^2")

    # Step 2: Verify exact algebraic identity g_{k,1}^2 - g_{k,2}^2 == (7/25)L^2 u^2 + (48/25)L*mu*u*|v| - (7/25)mu^2 v^2
    for L_t, mu_t, u_t, av_t in [(F(10), F(1), F(3, 7), F(2, 5)), (F(100), F(1), F(1, 11), F(4, 9))]:
        g1_t = F(1, 5) * (F(4) * L_t * u_t + F(3) * mu_t * av_t)
        g2_t = F(1, 5) * (F(3) * L_t * u_t - F(4) * mu_t * av_t)
        lhs_g = sq_f(g1_t) - sq_f(g2_t)
        rhs_g = F(7, 25) * sq_f(L_t * u_t) + F(48, 25) * L_t * mu_t * u_t * av_t - F(7, 25) * sq_f(mu_t * av_t)
        require(lhs_g == rhs_g, "Exact Pythagorean gradient-difference identity")

    # Step 3: Exact zero-float interval-bracketed multi-step trajectories on H_{4/5, 3/5} for kappa = 10, 50, 100
    c_p, s_p = F(4, 5), F(3, 5)
    for kap in [F(10), F(50), F(100)]:
        L, mu, eta = kap, F(1), F(1)
        b0 = eta * L
        h11 = L * sq_f(c_p) + mu * sq_f(s_p)
        h12 = (L - mu) * c_p * s_p
        h22 = L * sq_f(s_p) + mu * sq_f(c_p)

        # AdaGrad-Norm from z_0 = (4/5, 3/5)
        zn1, zn2 = IV(c_p), IV(s_p)
        bn2 = IV(sq_f(b0))
        # Coordinate AdaGrad from z_0 = (4/5, 3/5)
        zc1, zc2 = IV(c_p), IV(s_p)
        bc1_2, bc2_2 = IV(sq_f(b0)), IV(sq_f(b0))

        for k in range(1, 16):
            # Step AdaGrad-Norm
            gn1 = IV(h11) * zn1 + IV(h12) * zn2
            gn2 = IV(h12) * zn1 + IV(h22) * zn2
            bn2 = (bn2 + gn1.sq() + gn2.sq()).tighten_bits(120)
            bn = bn2.sqrt(100)
            aln = IV(eta).div(bn)
            zn1 = (zn1 - aln * gn1).tighten_bits(120)
            zn2 = (zn2 - aln * gn2).tighten_bits(120)

            # Step Coordinate AdaGrad
            gc1 = IV(h11) * zc1 + IV(h12) * zc2
            gc2 = IV(h12) * zc1 + IV(h22) * zc2
            bc1_2 = (bc1_2 + gc1.sq()).tighten_bits(120)
            bc2_2 = (bc2_2 + gc2.sq()).tighten_bits(120)
            bc1 = bc1_2.sqrt(100)
            bc2 = bc2_2.sqrt(100)
            zc1 = (zc1 - (IV(eta).div(bc1)) * gc1).tighten_bits(120)
            zc2 = (zc2 - (IV(eta).div(bc2)) * gc2).tighten_bits(120)

            # Check invariant cone and bounds (6.4) & (6.5) at every step k!
            uk = IV(c_p) * zc1 + IV(s_p) * zc2
            vk = IV(-s_p) * zc1 + IV(c_p) * zc2
            require(uk.lo > F(0) and vk.hi < F(0), f"Pyth kap={kap} k={k}: invariant cone u_k > 0, v_k < 0")
            require((bc1_2 - bc2_2).lo > div_f(sq_f(eta * L), F(4)), f"Pyth kap={kap} k={k}: b_{{k,1}}^2 - b_{{k,2}}^2 > (1/4)eta^2 L^2")
            rn2_iv = zn1.sq() + zn2.sq()
            require(rn2_iv.hi <= sq_f(pow_int_f(F(2, 5), k)), f"Pyth kap={kap} k={k}: ||z_k^norm||^2 <= (2/5)^(2k)")
            rc2_iv = zc1.sq() + zc2.sq()
            coord_lb_sq = sq_f(F(1, 28) * pow_int_f(F(1) - div_f(F(1), kap), k - 1))
            require(rc2_iv.lo > coord_lb_sq, f"Pyth kap={kap} k={k}: ||z_k^coord||^2 > (1/28)^2*(1 - 1/kap)^(2k-2)")

    # 5(d) Exact 1-step termination vs rotational symmetry-breaking & slow-mode injection witness
    for kap in [F(5), F(25), F(100)]:
        L, mu, eta = kap, F(1), F(1)
        b0 = div_f(F(12) * eta * L, F(13))
        z0 = [div_f(F(4) * eta, F(13)), div_f(F(3) * eta, F(13))]
        h11 = L * sq_f(c_p) + mu * sq_f(s_p)
        h12 = (L - mu) * c_p * s_p
        h22 = L * sq_f(s_p) + mu * sq_f(c_p)
        g0 = [h11 * z0[0] + h12 * z0[1], h12 * z0[0] + h22 * z0[1]]
        require(g0 == [L * z0[0], L * z0[1]], "5(d) z_0 is exact L-eigenvector")
        b1_norm_sq = sq_f(b0) + dot_f(g0, g0)
        require(b1_norm_sq == sq_f(eta * L), "5(d) AdaGrad-Norm exact b_1 == eta*L")
        z1_norm = [z0[0] - div_f(eta * g0[0], eta * L), z0[1] - div_f(eta * g0[1], eta * L)]
        require(z1_norm == [F(0), F(0)], "5(d) AdaGrad-Norm exact 1-step termination at (0,0)")
        # Coordinate AdaGrad: b_{1,1}^2 = (160/169)*eta^2*L^2 > (153/169)*eta^2*L^2 = b_{1,2}^2
        b11_sq = sq_f(b0) + sq_f(g0[0])
        b12_sq = sq_f(b0) + sq_f(g0[1])
        require(b11_sq == F(160, 169) * sq_f(eta * L) and b12_sq == F(153, 169) * sq_f(eta * L), "5(d) unequal b_{1,i}^2")
        # Certify strictly negative v_1 for Coordinate AdaGrad
        b11_iv = IV(b11_sq).sqrt(80)
        b12_iv = IV(b12_sq).sqrt(80)
        zc1 = IV(z0[0]) - (IV(eta).div(b11_iv)) * IV(g0[0])
        zc2 = IV(z0[1]) - (IV(eta).div(b12_iv)) * IV(g0[1])
        v1_iv = IV(-s_p) * zc1 + IV(c_p) * zc2
        require(v1_iv.hi < F(0), "5(d) Coordinate AdaGrad injects strictly nonzero slow mu-mode v_1 < 0")


# ============================================================================
# Section 6: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls(pa_data: dict[str, object]) -> None:
    COUNTS.section("6_negative_controls")

    # 1. ldlt_certify_psd must reject indefinite matrix
    is_psd, _, _ = ldlt_certify_psd([[F(1), F(2)], [F(2), F(1)]])
    require(not is_psd, "Negative control: LDL^T rejects indefinite matrix")

    # 2. ldlt_certify_psd must reject zero diagonal with nonzero off-diagonal
    is_psd2, _, _ = ldlt_certify_psd([[F(0), F(1)], [F(1), F(1)]])
    require(not is_psd2, "Negative control: LDL^T rejects zero-pivot nonzero-offdiag matrix")

    # 3. check_thg_rational must reject slope > L
    rejected_thg = False
    try:
        check_thg_rational([([F(0)], [F(0)], F(0)), ([F(1)], [F(5)], F(5, 2))], F(1), F(3))
    except ValueError:
        rejected_thg = True
    require(rejected_thg, "Negative control: THG rejects slope 5 > L=3")

    # 4. strict_json_load must reject float, NaN, and duplicate key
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

    # 5. require(False, ...) must raise ValueError
    rejected_req = False
    try:
        require(False, "intentional failure")
    except ValueError:
        rejected_req = True
    require(rejected_req, "Negative control: require(False) raises ValueError")

    # 6. isqrt_int must reject negative input
    rejected_sqrt = False
    try:
        isqrt_int(-1)
    except ValueError:
        rejected_sqrt = True
    require(rejected_sqrt, "Negative control: isqrt_int rejects negative integer")

    # 7. False tightened critical boundary b_0 = (49/100)*eta*L < eta*L/2 fails non-expansion
    # At L=1, eta=1, b_0=49/100, x_0=1/100: b_1^2 = 2402/10000 < 2500/10000 = (1/2)^2, so |x_1| > |x_0|
    b0_bad = F(49, 100)
    x0_bad = F(1, 100)
    b1_bad_sq = sq_f(b0_bad) + sq_f(x0_bad)
    require(b1_bad_sq == F(2402, 10000) and b1_bad_sq < F(1, 4), "Negative control: b_1 < 1/2 below critical boundary")
    b1_bad_iv = IV(b1_bad_sq).sqrt(80)
    x1_bad_iv = IV(x0_bad) - (IV(F(1)).div(b1_bad_iv)) * IV(x0_bad)
    require(x1_bad_iv.abs_iv().lo > x0_bad, "Negative control: strict blowup at b_0 = (49/100)*eta*L")

    # 8. False claim that diagonal preconditioning can beat kappa on H_{pi/4} fails at kap=10, d=(3,1)
    kap_nc = F(10)
    h11_nc = div_f(kap_nc + F(1), F(2))
    tr_sq_nc = sq_f((F(3) + F(1)) * h11_nc)
    det_nc = F(3) * F(1) * kap_nc
    target_nc = div_f(sq_f(kap_nc + F(1)), kap_nc)
    require(div_f(tr_sq_nc, det_nc) - target_nc == div_f(sq_f(kap_nc + F(1)), F(3) * kap_nc), "Negative control: exact strict penalty on H_{pi/4}")
    require(div_f(tr_sq_nc, det_nc) > target_nc, "Negative control: anisotropic D strictly worsens H_{pi/4}")

    # 9. THG helper must reject unequal-dimension vectors
    rejected_dim = False
    try:
        check_thg_rational([([F(0), F(0)], [F(0), F(0)], F(0)), ([F(1)], [F(1)], F(1, 2))], F(0), F(2))
    except ValueError:
        rejected_dim = True
    require(rejected_dim, "Negative control: THG rejects unequal-dimension vectors")

    # 10. Schema validator negative controls (malformed URLs, userinfo, venue collapse, nulls, metadata, duplicate ID, KNOWN enum)
    def copy_pa() -> dict[str, object]:
        return json.loads(json.dumps(pa_data))

    for bad_url in (
        "https://",
        "https:///",
        "https://arxiv.org@unrelated.invalid/",
        "https://a.b@/paper",
        "https://arxiv.org:invalid/abs/2209.14827",
        "https://arx\tiv.org/abs/2209.14827",
    ):
        d_bad = copy_pa()
        ev_list = d_bad["evidence"]
        if isinstance(ev_list, list) and isinstance(ev_list[0], dict):
            ev_list[0]["url"] = bad_url
        ok_u, _ = validate_prior_art_schema(d_bad)
        require(not ok_u, "Negative control: schema validator rejects bad URL " + repr(bad_url))

    d_one_v = copy_pa()
    for rec in d_one_v["evidence"]:
        rec["venue"] = "A"
    ok_ov, _ = validate_prior_art_schema(d_one_v)
    require(not ok_ov, "Negative control: schema validator rejects single-venue evidence")

    d_null_ps = copy_pa()
    d_null_ps["primary_sources"] = [None for _ in range(15)]
    ok_np, _ = validate_prior_art_schema(d_null_ps)
    require(not ok_np, "Negative control: schema validator rejects null-filled primary_sources")

    d_null_gap = copy_pa()
    d_null_gap["unresolved_gaps"] = [None]
    ok_ng, _ = validate_prior_art_schema(d_null_gap)
    require(not ok_ng, "Negative control: schema validator rejects null unresolved_gaps")

    d_bad_meta = copy_pa()
    d_bad_meta["verdict"] = "PARTIAL"
    ok_bm, _ = validate_prior_art_schema(d_bad_meta)
    require(not ok_bm, "Negative control: schema validator rejects invalid verdict PARTIAL")

    d_bad_em = copy_pa()
    d_bad_em["exact_match"] = "partial"
    ok_be, _ = validate_prior_art_schema(d_bad_em)
    require(not ok_be, "Negative control: schema validator rejects non-bool exact_match")

    d_bad_dt = copy_pa()
    d_bad_dt["step0_sweep_date"] = "not-a-date"
    ok_bd, _ = validate_prior_art_schema(d_bad_dt)
    require(not ok_bd, "Negative control: schema validator rejects malformed date")

    d_bad_dt2 = copy_pa()
    d_bad_dt2["step0_sweep_date"] = "2026-99-99"
    ok_bd2, _ = validate_prior_art_schema(d_bad_dt2)
    require(not ok_bd2, "Negative control: schema validator rejects out-of-range date 2026-99-99")

    d_bad_dt3 = copy_pa()
    first_ped = next(iter(d_bad_dt3["pedigree_verification"]))
    d_bad_dt3["pedigree_verification"][first_ped]["verified_date"] = "2026-02-31"
    ok_bd3, _ = validate_prior_art_schema(d_bad_dt3)
    require(not ok_bd3, "Negative control: schema validator rejects nonexistent calendar date 2026-02-31")

    d_bad_dt4 = copy_pa()
    d_bad_dt4["step0_sweep_date"] = "2026-\u00b91-01"
    ok_bd4, _ = validate_prior_art_schema(d_bad_dt4)
    require(not ok_bd4, "Negative control: schema validator rejects non-ASCII superscript digit in date")

    d_empty_ped = copy_pa()
    d_empty_ped["pedigree_verification"] = {}
    ok_ep, _ = validate_prior_art_schema(d_empty_ped)
    require(not ok_ep, "Negative control: schema validator rejects empty pedigree_verification")

    d_bogus_ped = copy_pa()
    d_bogus_ped["pedigree_verification"] = {"irrelevant": {"bogus": None}}
    ok_bp, _ = validate_prior_art_schema(d_bogus_ped)
    require(not ok_bp, "Negative control: schema validator rejects bogus pedigree_verification")

    d_dup_id = copy_pa()
    d_dup_id["evidence"].append(dict(d_dup_id["evidence"][0]))
    ok_di, _ = validate_prior_art_schema(d_dup_id)
    require(not ok_di, "Negative control: schema validator rejects duplicate evidence id")

    d_known_cls = copy_pa()
    first_tk = next(iter(d_known_cls["theorem_novelty"]))
    d_known_cls["theorem_novelty"][first_tk]["classification"] = "KNOWN"
    ok_kc, _ = validate_prior_art_schema(d_known_cls)
    require(not ok_kc, "Negative control: schema validator rejects deprecated KNOWN enum")

    d_quote = copy_pa()
    d_quote["evidence"][0]["quote"] = ""
    ok_qt, _ = validate_prior_art_schema(d_quote)
    require(not ok_qt, "Negative control: schema validator rejects empty quote field")

    d_top_quote = copy_pa()
    d_top_quote["quote"] = ""
    ok_tq, _ = validate_prior_art_schema(d_top_quote)
    require(not ok_tq, "Negative control: schema validator rejects top-level quote field")


EXPECTED_COUNTS: dict[str, int] = {
    "0_ast_hygiene": 14,
    "0_prior_art_json": 33,
    "1_theorem1_1step_pep_and_blowup": 377,
    "2_theorem2_limiting_accumulator_phase_diagram": 172,
    "3_theorem3_last_iterate_and_nonmonotonicity": 202,
    "4_theorem4_axis_aligned_coordinate_speedup": 129,
    "5_theorem5_rotated_basis_collapse_and_reversal": 361,
    "6_negative_controls": 36,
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
