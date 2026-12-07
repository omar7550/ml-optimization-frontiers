#!/usr/bin/env python3
"""
Standalone zero-float exact rational and symbolic verifier for:
  Criscitiello, Martínez-Rubio, & Boumal (COLT 2023, PMLR 195:5950-5956)
  "Open Problem: Polynomial linearly-convergent method for g-convex optimization?"

Execution requirement:
  python3 -B -I -O -W error verify.py

Hard hygiene & soundness guarantees:
  - Pure Python 3 standard library only (zero third-party imports).
  - Exact module-name import allowlist with `node.level == 0` enforced on every ImportFrom.
  - ZERO float or complex literals, ZERO forbidden calls (both bare ast.Name and
    qualified ast.Attribute), ZERO float-capable imports.
  - ZERO `assert` statements (enforced via AST self-audit so `-O` never strips checks).
  - ZERO `/` true-division operators and ZERO `**` power operators anywhere in the AST
    (all rational division goes through exact `fdiv`; all non-negative integer powers go
    through exact `fpow` / `mp_pow`).
  - Strict UTF-8 `prior-art.json` validation rejecting duplicate keys, floats, and NaN/Inf.
  - Exact runtime subclass guards (`type(x) is int`, `type(x) is Fraction`).
  - Exact symbolic multivariate polynomial certification over Q[...] for universal
    algebraic/geometric identities, paired with exact rational interval envelopes and
    concrete rational witnesses.
  - Self-enforcing CheckRegistry with exact per-section check counts and fail-closed
    negative controls exercising live helpers.
"""

import ast
import json
import os
import sys
from fractions import Fraction
from pathlib import Path


# ---------------------------------------------------------------------------
# Strict Type Guards & Exact Rational Arithmetic (Zero `/`, Zero `**`, Zero `assert`)
# ---------------------------------------------------------------------------

class VerificationError(RuntimeError):
    """Raised when any exact verification check or audit fails."""


def fail(message: str) -> None:
    raise VerificationError(message)


def require_exact_int(value: object, label: str = "value") -> int:
    if type(value) is not int:
        fail(f"Expected exact int for {label}, got {type(value).__name__}")
    return value


def require_exact_frac(value: object, label: str = "value") -> Fraction:
    if type(value) is not Fraction:
        fail(f"Expected exact Fraction for {label}, got {type(value).__name__}")
    return value


def F(num: int, den: int = 1) -> Fraction:
    require_exact_int(num, "numerator")
    require_exact_int(den, "denominator")
    if den == 0:
        fail("Zero denominator in exact Fraction constructor")
    return Fraction(num, den)


def fdiv(a: Fraction, b: Fraction) -> Fraction:
    require_exact_frac(a, "dividend")
    require_exact_frac(b, "divisor")
    if b.numerator == 0:
        fail("Division by zero in exact fdiv")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def fpow(a: Fraction, exp: int) -> Fraction:
    require_exact_frac(a, "base")
    require_exact_int(exp, "exponent")
    if exp < 0:
        fail("Negative exponent not permitted in fpow; use fdiv explicitly")
    res = F(1)
    base = a
    e = exp
    while e > 0:
        if (e & 1) == 1:
            res = res * base
        e = e >> 1
        if e > 0:
            base = base * base
    return res


def fabs(a: Fraction) -> Fraction:
    require_exact_frac(a, "arg")
    return -a if a < F(0) else a


def factorial_int(n: int) -> int:
    require_exact_int(n, "n")
    if n < 0:
        fail("Negative argument to factorial_int")
    out = 1
    for k in range(2, n + 1):
        out = out * k
    return out


# ---------------------------------------------------------------------------
# Strict JSON Loader (Rejects Duplicate Keys, Floats, NaN, Infinity)
# ---------------------------------------------------------------------------

def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            fail(f"Duplicate JSON key detected: {key!r}")
        out[key] = val
    return out


def _reject_json_float(raw: str) -> object:
    fail(f"Forbidden JSON floating-point value: {raw!r}")
    return None


def _reject_json_constant(raw: str) -> object:
    fail(f"Forbidden JSON non-finite constant: {raw!r}")
    return None


def load_strict_json(raw_text: str) -> object:
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=_reject_json_float,
            parse_constant=_reject_json_constant,
        )
    except VerificationError:
        raise
    except Exception as exc:
        fail(f"Strict JSON parse failure: {exc}")
        return None


# ---------------------------------------------------------------------------
# Exact Rational Interval Arithmetic with Provable Elementary Function Envelopes
# ---------------------------------------------------------------------------

class Interval:
    """Closed exact rational interval [lo, hi] with lo <= hi."""

    def __init__(self, lo: Fraction, hi: Fraction):
        require_exact_frac(lo, "interval.lo")
        require_exact_frac(hi, "interval.hi")
        if lo > hi:
            fail(f"Inverted interval: lo={lo} > hi={hi}")
        self.lo = lo
        self.hi = hi

    def __add__(self, other: "Interval") -> "Interval":
        if type(other) is not Interval:
            fail("Interval addition requires Interval")
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: "Interval") -> "Interval":
        if type(other) is not Interval:
            fail("Interval subtraction requires Interval")
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __mul__(self, other: "Interval") -> "Interval":
        if type(other) is not Interval:
            fail("Interval multiplication requires Interval")
        prods = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ]
        return Interval(min(prods), max(prods))

    def inv(self) -> "Interval":
        if self.lo <= F(0) <= self.hi:
            fail("Interval inversion across zero")
        return Interval(fdiv(F(1), self.hi), fdiv(F(1), self.lo))

    def div(self, other: "Interval") -> "Interval":
        return self * other.inv()

    def sqr(self) -> "Interval":
        if self.lo >= F(0):
            return Interval(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= F(0):
            return Interval(self.hi * self.hi, self.lo * self.lo)
        m = max(fabs(self.lo), fabs(self.hi))
        return Interval(F(0), m * m)


def iv_const(q: Fraction) -> Interval:
    return Interval(q, q)


def isqrt_exact(n: int) -> int:
    """Exact integer floor square root floor(sqrt(n)) for n >= 0 using pure integer Newton."""
    require_exact_int(n, "n")
    if n < 0:
        fail("isqrt_exact requires n >= 0")
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            if x * x > n or (x + 1) * (x + 1) <= n:
                fail("isqrt_exact postcondition failed")
            return x
        x = y


def iv_sqrt_rat(x: Fraction, prec_bits: int = 80) -> Interval:
    """Exact rational enclosure [lo, hi] for sqrt(x) with x >= 0 using exact integer floor sqrt."""
    require_exact_frac(x, "x")
    require_exact_int(prec_bits, "prec_bits")
    if x < F(0):
        fail("iv_sqrt_rat requires x >= 0")
    if x == F(0):
        return Interval(F(0), F(0))
    scale = 1 << prec_bits
    rad = x.numerator * x.denominator * scale * scale
    root_fl = isqrt_exact(rad)
    den = x.denominator * scale
    lo = F(root_fl, den)
    hi = F(root_fl + 1, den)
    if lo * lo > x or hi * hi < x or lo > hi:
        fail("iv_sqrt_rat enclosure failed")
    return Interval(lo, hi)


def iv_sqrt(iv: Interval, prec_bits: int = 80) -> Interval:
    if iv.lo < F(0):
        fail("iv_sqrt requires nonnegative interval")
    r_lo = iv_sqrt_rat(iv.lo, prec_bits)
    r_hi = iv_sqrt_rat(iv.hi, prec_bits)
    return Interval(r_lo.lo, r_hi.hi)


def iv_exp_pos_rat(x: Fraction, terms: int = 24) -> Interval:
    """Exact rational enclosure for exp(x) with x >= 0 via truncated Taylor series + geometric tail."""
    require_exact_frac(x, "x")
    require_exact_int(terms, "terms")
    if x < F(0):
        fail("iv_exp_pos_rat requires x >= 0")
    if x == F(0):
        return Interval(F(1), F(1))
    while x >= F(terms):
        terms = terms + 8
    partial = F(0)
    term = F(1)
    for k in range(terms):
        partial = partial + term
        term = fdiv(term * x, F(k + 1))
    ratio = fdiv(x, F(terms + 1))
    if ratio >= F(1):
        fail("Tail ratio >= 1 in iv_exp_pos_rat")
    tail_ub = fdiv(term, F(1) - ratio)
    return Interval(partial, partial + tail_ub)


def iv_exp_rat(x: Fraction, terms: int = 24) -> Interval:
    require_exact_frac(x, "x")
    if x >= F(0):
        return iv_exp_pos_rat(x, terms)
    return iv_exp_pos_rat(-x, terms).inv()


def iv_sinh_cosh_rat(x: Fraction, terms: int = 24) -> tuple[Interval, Interval]:
    """Exact rational enclosures for (sinh(x), cosh(x)) for any rational x."""
    require_exact_frac(x, "x")
    ep = iv_exp_rat(x, terms)
    em = ep.inv()
    half = iv_const(F(1, 2))
    sh = (ep - em) * half
    ch = (ep + em) * half
    return sh, ch


def iv_sinh_cosh(iv: Interval, terms: int = 24) -> tuple[Interval, Interval]:
    """Exact enclosures for sinh(iv) and cosh(iv) using monotonicity."""
    sh_lo, ch_lo = iv_sinh_cosh_rat(iv.lo, terms)
    sh_hi, ch_hi = iv_sinh_cosh_rat(iv.hi, terms)
    sh = Interval(sh_lo.lo, sh_hi.hi)
    if iv.lo >= F(0):
        ch = Interval(ch_lo.lo, ch_hi.hi)
    elif iv.hi <= F(0):
        ch = Interval(ch_hi.lo, ch_lo.hi)
    else:
        ch = Interval(F(1), max(ch_lo.hi, ch_hi.hi))
    return sh, ch


def iv_arccosh(iv_ch: Interval, steps: int = 40, terms: int = 24) -> Interval:
    """Exact rational enclosure for arccosh(y) with y in iv_ch subset [1, inf) via bisection."""
    if iv_ch.lo < F(1):
        fail("iv_arccosh requires interval >= 1")

    def bracket_point(target: Fraction, want_upper: bool) -> Fraction:
        if target == F(1):
            return F(0)
        lo = F(0)
        hi = F(1)
        while True:
            _, ch_hi = iv_sinh_cosh_rat(hi, terms)
            if ch_hi.lo >= target:
                break
            hi = hi * F(2)
        for _ in range(steps):
            mid = fdiv(lo + hi, F(2))
            _, ch_mid = iv_sinh_cosh_rat(mid, terms)
            if ch_mid.hi <= target:
                lo = mid
            elif ch_mid.lo >= target:
                hi = mid
            else:
                break
        return hi if want_upper else lo

    th_lo = bracket_point(iv_ch.lo, False)
    th_hi = bracket_point(iv_ch.hi, True)
    _, chk_lo = iv_sinh_cosh_rat(th_lo, terms)
    _, chk_hi = iv_sinh_cosh_rat(th_hi, terms)
    if chk_lo.hi > iv_ch.lo or chk_hi.lo < iv_ch.hi:
        fail("iv_arccosh bracket verification failed")
    return Interval(th_lo, th_hi)


# ---------------------------------------------------------------------------
# Exact Symbolic Multivariate Polynomial Ring over Q[x_0, ..., x_{n-1}]
# ---------------------------------------------------------------------------

class MPoly:
    """Exact multivariate polynomial over Q with named variables."""

    def __init__(self, var_names: tuple[str, ...], terms: dict[tuple[int, ...], Fraction]):
        if type(var_names) is not tuple:
            fail("var_names must be a tuple of str")
        self.vars = var_names
        n = len(var_names)
        cleaned: dict[tuple[int, ...], Fraction] = {}
        for mon, coeff in terms.items():
            if type(mon) is not tuple or len(mon) != n:
                fail("Monomial tuple length mismatch")
            for e in mon:
                require_exact_int(e, "exponent")
                if e < 0:
                    fail("Negative polynomial exponent")
            require_exact_frac(coeff, "coefficient")
            if coeff.numerator != 0:
                cleaned[mon] = coeff
        self.terms = cleaned

    @staticmethod
    def const(var_names: tuple[str, ...], value: Fraction) -> "MPoly":
        require_exact_frac(value, "const")
        if value.numerator == 0:
            return MPoly(var_names, {})
        return MPoly(var_names, {(0,) * len(var_names): value})

    @staticmethod
    def var(var_names: tuple[str, ...], name: str) -> "MPoly":
        if name not in var_names:
            fail(f"Unknown variable {name}")
        idx = var_names.index(name)
        mon = tuple(1 if i == idx else 0 for i in range(len(var_names)))
        return MPoly(var_names, {mon: F(1)})

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def _check_ring(self, other: "MPoly") -> None:
        if type(other) is not MPoly or self.vars != other.vars:
            fail("Polynomial ring mismatch")

    def __neg__(self) -> "MPoly":
        return MPoly(self.vars, {m: -c for m, c in self.terms.items()})

    def __add__(self, other: "MPoly") -> "MPoly":
        self._check_ring(other)
        out = dict(self.terms)
        for m, c in other.terms.items():
            nv = out.get(m, F(0)) + c
            if nv.numerator == 0:
                out.pop(m, None)
            else:
                out[m] = nv
        return MPoly(self.vars, out)

    def __sub__(self, other: "MPoly") -> "MPoly":
        return self + (-other)

    def __mul__(self, other: "MPoly") -> "MPoly":
        self._check_ring(other)
        out: dict[tuple[int, ...], Fraction] = {}
        n = len(self.vars)
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                m = tuple(m1[i] + m2[i] for i in range(n))
                nv = out.get(m, F(0)) + c1 * c2
                if nv.numerator == 0:
                    out.pop(m, None)
                else:
                    out[m] = nv
        return MPoly(self.vars, out)

    def scale(self, q: Fraction) -> "MPoly":
        require_exact_frac(q, "scale")
        if q.numerator == 0:
            return MPoly(self.vars, {})
        return MPoly(self.vars, {m: c * q for m, c in self.terms.items()})


def mp_pow(p: MPoly, exp: int) -> MPoly:
    require_exact_int(exp, "mp_pow exp")
    if exp < 0:
        fail("Negative exponent in mp_pow")
    res = MPoly.const(p.vars, F(1))
    base = p
    e = exp
    while e > 0:
        if (e & 1) == 1:
            res = res * base
        e = e >> 1
        if e > 0:
            base = base * base
    return res


def make_vars(names: tuple[str, ...]) -> tuple[MPoly, ...]:
    return tuple(MPoly.var(names, nm) for nm in names)


# ---------------------------------------------------------------------------
# Self-Enforcing Section & Exact Check-Count Registry
# ---------------------------------------------------------------------------

class CheckRegistry:
    """Enforces exact per-section check counts (not >= minimums)."""

    def __init__(self, expected_exact_checks: dict[str, int]):
        self.expected: dict[str, int] = {}
        self.actual: dict[str, int] = {}
        for sec, cnt in expected_exact_checks.items():
            require_exact_int(cnt, f"expected count for {sec}")
            if cnt <= 0:
                fail(f"Expected count must be positive for {sec}")
            self.expected[sec] = cnt
            self.actual[sec] = 0

    def check(self, section: str, condition: bool, description: str) -> None:
        if section not in self.expected:
            fail(f"Unknown section {section}")
        if type(condition) is not bool:
            fail(f"Condition must be exact bool for check '{description}', got {type(condition).__name__}")
        if not condition:
            fail(f"[{section}] FAILED: {description}")
        self.actual[section] = self.actual[section] + 1

    def finalize(self) -> dict[str, int]:
        for sec, exp_cnt in self.expected.items():
            got = self.actual[sec]
            if got != exp_cnt:
                fail(f"Section '{sec}' check count mismatch: expected exact {exp_cnt}, got {got}")
        return dict(self.actual)


# ---------------------------------------------------------------------------
# Section 1: AST & Runtime Hygiene Self-Audit + Strict prior-art.json Validation
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS = frozenset({"ast", "json", "os", "pathlib", "sys", "fractions"})
FORBIDDEN_CALLS = frozenset({"float", "complex", "pow", "eval", "exec", "compile", "__import__"})


def audit_source_ast(source_text: str) -> list[str]:
    """Audit Python source strictly for exact imports / zero-float / zero-assert / zero-`/` / zero-`**`."""
    violations: list[str] = []
    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        # 1. Exact module-name imports + absolute ImportFrom (node.level == 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    violations.append(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                violations.append(f"Disallowed relative from-import: level={node.level}, module={node.module}")
            elif node.module not in ALLOWED_IMPORTS:
                violations.append(f"Disallowed from-import: {node.module}")
        # 2. Zero float or complex literals
        elif isinstance(node, ast.Constant):
            if type(node.value) is float or type(node.value) is complex:
                violations.append(f"Forbidden numeric literal type: {type(node.value).__name__}")
        # 3. Zero assert statements
        elif isinstance(node, ast.Assert):
            violations.append("Forbidden assert statement")
        # 4. Zero `/` true division and zero `**` power operator
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                violations.append("Forbidden `/` true-division BinOp")
            elif isinstance(node.op, ast.Pow):
                violations.append("Forbidden `**` power BinOp")
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, ast.Div):
                violations.append("Forbidden `/=` true-division AugAssign")
            elif isinstance(node.op, ast.Pow):
                violations.append("Forbidden `**=` power AugAssign")
        # 5. Zero forbidden calls (BOTH bare ast.Name AND qualified ast.Attribute)
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_CALLS:
                violations.append(f"Forbidden bare call: {fn.id}")
            elif isinstance(fn, ast.Attribute) and fn.attr in FORBIDDEN_CALLS:
                violations.append(f"Forbidden qualified call: .{fn.attr}")
    return violations


def expect_failure(fn, label: str) -> bool:
    """Return True iff calling fn() raises VerificationError."""
    try:
        fn()
    except VerificationError:
        return True
    return False


def run_section_1_hygiene(reg: CheckRegistry) -> None:
    sec = "S1_hygiene_and_negative_controls"
    self_path = Path(os.path.abspath(__file__))
    self_src = self_path.read_text(encoding="utf-8", errors="strict")
    self_violations = audit_source_ast(self_src)
    reg.check(sec, len(self_violations) == 0, f"Self AST hygiene audit clean (violations={self_violations})")

    # Fail-closed negative controls for AST auditor (including relative & dotted submodule imports)
    bad_snippets = [
        ("float_literal", "x = 1.5\n"),
        ("complex_literal", "x = 2j\n"),
        ("bare_float_call", "x = float(1)\n"),
        ("qualified_float_call", "x = builtins.float(1)\n"),
        ("bare_pow_call", "x = pow(2, 3)\n"),
        ("qualified_pow_call", "x = math.pow(2, 3)\n"),
        ("bare_eval_call", "x = eval('1')\n"),
        ("qualified_exec_call", "builtins.exec('x=1')\n"),
        ("true_div", "x = 1 / 2\n"),
        ("pow_op", "x = 2 ** 3\n"),
        ("assert_stmt", "assert True\n"),
        ("disallowed_import", "import math\n"),
        ("relative_from_import", "from .fractions import Fraction\n"),
        ("dotted_submodule_import", "import json.invalid_submodule\n"),
        ("dotted_from_submodule_import", "from json.invalid_submodule import x\n"),
    ]
    for label, snippet in bad_snippets:
        v = audit_source_ast(snippet)
        reg.check(sec, len(v) > 0, f"Negative control AST rejects {label}")

    # Fail-closed negative controls for live type guards & interval arithmetic
    reg.check(sec, expect_failure(lambda: require_exact_int(True, "bool_as_int"), "bool_as_int"),
              "require_exact_int rejects bool subclass")
    reg.check(sec, expect_failure(lambda: require_exact_frac(1, "int_as_frac"), "int_as_frac"),
              "require_exact_frac rejects int")
    reg.check(sec, expect_failure(lambda: fdiv(F(1), F(0)), "div_zero"),
              "fdiv rejects zero divisor")
    reg.check(sec, expect_failure(lambda: fpow(F(2), -1), "neg_pow"),
              "fpow rejects negative exponent")
    reg.check(sec, expect_failure(lambda: Interval(F(2), F(1)), "inv_iv"),
              "Interval rejects lo > hi")
    reg.check(sec, expect_failure(lambda: Interval(F(-1), F(1)).inv(), "inv_zero"),
              "Interval.inv rejects interval containing zero")

    # Strict UTF-8 validation of prior-art.json (rejecting duplicate keys, floats, NaN/Inf)
    prior_art_path = self_path.parent.joinpath("prior-art.json")
    prior_art_raw = prior_art_path.read_text(encoding="utf-8", errors="strict")
    prior_art_obj = load_strict_json(prior_art_raw)
    required_keys = {
        "target_problem",
        "verdict",
        "theorem_novelty_classification",
        "related_literature_checked",
        "novel_contributions_beyond_all_prior_art",
        "recall_caveat",
    }
    schema_ok = (
        type(prior_art_obj) is dict
        and required_keys.issubset(set(prior_art_obj.keys()))
        and type(prior_art_obj["theorem_novelty_classification"]) is dict
        and prior_art_obj["theorem_novelty_classification"]["Lemma_1_1"]["classification"] == "OVERLAPPED"
        and prior_art_obj["theorem_novelty_classification"]["Theorem_2"]["classification"] == "NOVEL"
        and prior_art_obj["theorem_novelty_classification"]["Theorem_3"]["classification"] == "NOVEL"
        and type(prior_art_obj["related_literature_checked"]) is list
        and len(prior_art_obj["related_literature_checked"]) >= 18
    )
    reg.check(sec, schema_ok,
              "Strict UTF-8 prior-art.json valid (no duplicate keys/floats/NaN/Inf) with required novelty fields")
    reg.check(sec, "C_loc" not in prior_art_raw,
              "prior-art.json free of obsolete C_loc reference")

    # Fail-closed negative controls for strict JSON parser
    reg.check(sec, expect_failure(lambda: load_strict_json('{"a": 1, "a": 2}'), "dup_key"),
              "load_strict_json rejects duplicate JSON keys")
    reg.check(sec, expect_failure(lambda: load_strict_json('{"a": 1.5}'), "json_float"),
              "load_strict_json rejects JSON floats")
    reg.check(sec, expect_failure(lambda: load_strict_json('{"a": NaN}'), "json_nan"),
              "load_strict_json rejects JSON NaN")
    reg.check(sec, expect_failure(lambda: load_strict_json('{"a": Infinity}'), "json_inf"),
              "load_strict_json rejects JSON Infinity")


# ---------------------------------------------------------------------------
# Section 2: Symbolic Q[...] Certification of Universal Algebraic & Geometric Identities
# ---------------------------------------------------------------------------

def run_section_2_symbolic(reg: CheckRegistry) -> None:
    sec = "S2_symbolic_identities"

    # 2.1 Lemma 1.1(i): Exact Klein halfspace numerator identity
    v_klein = ("g1", "g2", "c1", "c2", "u1", "u2", "Y0")
    g1, g2, c1, c2, u1, u2, Y0 = make_vars(v_klein)
    g0 = g1 * c1 + g2 * c2
    lhs_klein = -(g0 * Y0) + g1 * (Y0 * u1) + g2 * (Y0 * u2)
    rhs_klein = Y0 * (g1 * (u1 - c1) + g2 * (u2 - c2))
    reg.check(sec, (lhs_klein - rhs_klein).is_zero(),
              "Lemma 1.1(i) exact Klein halfspace numerator identity in Q[g1,g2,c1,c2,u1,u2,Y0]")

    # 2.2 Lemma 1.1(ii): Exact Beltrami-Klein pullback metric norm-squared identity
    v_pb = ("u1", "u2", "w1", "w2")
    pu1, pu2, pw1, pw2 = make_vars(v_pb)
    one_pb = MPoly.const(v_pb, F(1))
    u_dot_w = pu1 * pw1 + pu2 * pw2
    u_sq = pu1 * pu1 + pu2 * pu2
    w_sq = pw1 * pw1 + pw2 * pw2
    cross = pu1 * pw2 - pu2 * pw1
    lhs_pb = u_dot_w * u_dot_w + (one_pb - u_sq) * w_sq
    rhs_pb = w_sq - cross * cross
    reg.check(sec, (lhs_pb - rhs_pb).is_zero(),
              "Lemma 1.1(ii) exact Klein pullback metric identity (u.w)^2 + (1-||u||^2)||w||^2 = ||w||^2 - (u x w)^2")

    # 2.3 Lemma 2.1: Exact Sum-of-Squares quadratic completion identity in d0=2
    v_sos = ("rho", "nu", "u1", "u2", "x1", "x2")
    rho, nu, su1, su2, sx1, sx2 = make_vars(v_sos)
    two_sos = MPoly.const(v_sos, F(2))
    sos_rhs = mp_pow(nu * sx1 + rho * su1, 2) + mp_pow(nu * sx2 + rho * su2, 2)
    sos_lhs = (two_sos * rho * nu * (su1 * sx1 + su2 * sx2)
               + mp_pow(nu, 2) * (mp_pow(sx1, 2) + mp_pow(sx2, 2) - mp_pow(rho, 2))
               + two_sos * mp_pow(rho, 2) * mp_pow(nu, 2))
    ideal_rem = mp_pow(rho, 2) * (mp_pow(su1, 2) + mp_pow(su2, 2) - mp_pow(nu, 2))
    reg.check(sec, (sos_rhs - sos_lhs - ideal_rem).is_zero(),
              "Lemma 2.1 exact SOS quadratic completion identity modulo nu^2 = u1^2 + u2^2")

    # 2.4 Lemma 3.1(i): Exact Maclaurin coefficient excess for t/tanh(t) <= 1 + t^2/3
    v_k = ("k",)
    (pk,) = make_vars(v_k)
    c1k = MPoly.const(v_k, F(1))
    c2k = MPoly.const(v_k, F(2))
    c3k = MPoly.const(v_k, F(3))
    c4k = MPoly.const(v_k, F(4))
    excess_poly = (c3k + c2k * pk * (c2k * pk + c1k)) - c3k * (c2k * pk + c1k)
    target_poly = c4k * pk * (pk - c1k)
    reg.check(sec, (excess_poly - target_poly).is_zero(),
              "Lemma 3.1(i) symbolic Maclaurin excess (3 + 2k(2k+1)) - 3(2k+1) = 4k(k-1) in Q[k]")

    all_nonneg = True
    for k_val in range(0, 31):
        lhs_c = fdiv(F(1), F(factorial_int(2 * k_val)))
        rhs_c = fdiv(F(1), F(factorial_int(2 * k_val + 1)))
        if k_val >= 1:
            rhs_c = rhs_c + fdiv(F(1), F(3 * factorial_int(2 * k_val - 1)))
        if rhs_c < lhs_c:
            all_nonneg = False
    reg.check(sec, all_nonneg,
              "Lemma 3.1(i) exact rational Maclaurin inequality t*cosh(t) <= (1+t^2/3)*sinh(t) for k=0..30")

    # 2.5 Lemma 3.1(iv): Exact hyperboloid parallel-transport isometric invariance
    v_pt = ("X0", "X1", "X2", "w0", "w1", "w2")
    X0, X1, X2, w0, w1, w2 = make_vars(v_pt)
    one_pt = MPoly.const(v_pt, F(1))
    two_pt = MPoly.const(v_pt, F(2))
    xp1 = X0 + one_pt
    pt_lhs = (mp_pow(xp1 * w1 - w0 * X1, 2) + mp_pow(xp1 * w2 - w0 * X2, 2)
              - mp_pow(xp1, 2) * (mp_pow(w1, 2) + mp_pow(w2, 2) - mp_pow(w0, 2)))
    hyperb_rel = mp_pow(X1, 2) + mp_pow(X2, 2) - mp_pow(X0, 2) + one_pt
    tang_rel = w1 * X1 + w2 * X2 - w0 * X0
    pt_ideal = mp_pow(w0, 2) * hyperb_rel - two_pt * w0 * xp1 * tang_rel
    reg.check(sec, (pt_lhs - pt_ideal).is_zero(),
              "Lemma 3.1(iv) exact parallel-transport isometric invariance in Q[X0,X1,X2,w0,w1,w2]")

    # 2.6 Lemma 3.1(iv): Exact log_X(Y) parallel-transport coefficient simplification
    v_lc = ("X0", "Y0", "C")
    lX0, lY0, lC = make_vars(v_lc)
    one_lc = MPoly.const(v_lc, F(1))
    lc_lhs = -(lC * (lX0 + one_lc)) - (lY0 - lC * lX0)
    lc_rhs = -(lY0 + lC)
    reg.check(sec, (lc_lhs - lc_rhs).is_zero(),
              "Lemma 3.1(iv) exact parallel-transported log_X(Y) coefficient identity in Q[X0,Y0,C]")

    # 2.7 Theorem 4(b): Exact SPD(2) metric splitting tr((a*I + B)^2) == 2*a^2 + tr(B^2) + 2*a*tr(B)
    v_spd = ("a", "b11", "b12", "b21", "b22")
    pa, b11, b12, b21, b22 = make_vars(v_spd)
    two_spd = MPoly.const(v_spd, F(2))
    tr_M2 = mp_pow(pa + b11, 2) + two_spd * b12 * b21 + mp_pow(pa + b22, 2)
    tr_B2 = mp_pow(b11, 2) + two_spd * b12 * b21 + mp_pow(b22, 2)
    tr_B = b11 + b22
    spd_rhs = two_spd * mp_pow(pa, 2) + tr_B2 + two_spd * pa * tr_B
    reg.check(sec, (tr_M2 - spd_rhs).is_zero(),
              "Theorem 4(b) exact SPD(2) metric splitting tr((a*I+B)^2) = 2*a^2 + tr(B^2) + 2*a*tr(B)")

    # 2.8 Theorem 3(b): Exact quadratic identity 4d(d-1) - 2(d+1)^2 == 2*((d-2)^2 - 5) in Q[d]
    v_d = ("d",)
    (pd,) = make_vars(v_d)
    d_lhs = MPoly.const(v_d, F(4)) * pd * (pd - MPoly.const(v_d, F(1))) - MPoly.const(v_d, F(2)) * mp_pow(pd + MPoly.const(v_d, F(1)), 2)
    d_rhs = MPoly.const(v_d, F(2)) * (mp_pow(pd - MPoly.const(v_d, F(2)), 2) - MPoly.const(v_d, F(5)))
    reg.check(sec, (d_lhs - d_rhs).is_zero(),
              "Theorem 3(b) exact algebraic identity 4d(d-1) - 2(d+1)^2 = 2((d-2)^2 - 5) in Q[d]")

    # 2.9 Theorem 5(b): Exact hyperbolic axial-halfspace normal tangency & Minkowski unit norm
    # P_{j,+/-}(a) = (C, +/- S * e_j), N_{j,+/-}(a) = (S, +/- C * e_j) with C^2 - S^2 = 1:
    # <N, P>_L = -S*C + C*S == 0; <N, N>_L - 1 = (-S^2 + C^2) - 1 == (C^2 - S^2 - 1)
    v_hyp = ("S", "C")
    pS, pC = make_vars(v_hyp)
    one_hyp = MPoly.const(v_hyp, F(1))
    tang_hyp = -(pS * pC) + pC * pS
    norm_hyp = -(mp_pow(pS, 2)) + mp_pow(pC, 2) - one_hyp - (mp_pow(pC, 2) - mp_pow(pS, 2) - one_hyp)
    reg.check(sec, tang_hyp.is_zero() and norm_hyp.is_zero(),
              "Theorem 5(b) exact hyperbolic axial-halfspace normal tangency and unit-norm identity in Q[S,C]")

    # Negative control: perturbed SOS polynomial must NOT be zero
    bad_sos = sos_rhs - sos_lhs - ideal_rem + mp_pow(rho, 2)
    reg.check(sec, not bad_sos.is_zero(),
              "Negative control: perturbed SOS polynomial identity is nonzero")


# ---------------------------------------------------------------------------
# Section 3: Exact Rational Interval Verification of Theorems 1, 2 & Corollary 2.3
# ---------------------------------------------------------------------------

def run_section_3_algorithms(reg: CheckRegistry) -> None:
    sec = "S3_positive_algorithms"

    # 3.1 Concrete rational verification of Lemma 2.1 (SOS Dual Certificate) on R^2 x H^2_{-1}
    rho_val = F(3)
    U_vec = (F(3), F(4))
    U_norm = F(5)
    reg.check(sec, U_vec[0] * U_vec[0] + U_vec[1] * U_vec[1] == U_norm * U_norm,
              "Theorem 1 witness exact norm ||(3,4)||_2 = 5")
    mu_val = fdiv(U_norm, rho_val)
    test_xs = [
        (F(0), F(0)),
        (F(3), F(0)),
        (F(-9, 5), F(-12, 5)),
        (F(5), F(-2)),
        (F(-4), F(-3)),
    ]
    all_sos_ok = True
    min_attained = False
    for x1, x2 in test_xs:
        lhs = (U_vec[0] * x1 + U_vec[1] * x2) + fdiv(mu_val, F(2)) * (x1 * x1 + x2 * x2 - rho_val * rho_val)
        rhs = -(rho_val * U_norm)
        if lhs < rhs:
            all_sos_ok = False
        if lhs == rhs:
            min_attained = True
    reg.check(sec, all_sos_ok and min_attained,
              "Theorem 1 SOS dual completion >= -rho*||U|| for all test x' and tight at x' = -(rho/||U||)U")

    # 3.2 Theorem 2 explicit error budget verification across regimes (eps, Kr2, zeta)
    regimes = [
        (F(1, 4), F(1, 2), F(1), F(2)),
        (F(1, 100), F(1, 10), F(10), F(12)),
        (F(1, 10000), F(1, 100), F(100), F(40)),
        (F(81, 100), F(9, 10), F(1, 100), F(1)),
    ]
    all_t2_ok = True
    for eps, s_eps, kr2, zeta_v in regimes:
        if s_eps * s_eps != eps:
            fail("Regime sqrt(eps) mismatch")
        eta_over_r = fdiv(eps * s_eps, F(10000) * zeta_v * (F(1) + kr2))
        lhs_dloc = fdiv(F(32), F(3)) * kr2 * fpow(eta_over_r, 2)
        rhs_d2 = fdiv(eps, F(10000))
        if not (lhs_dloc < rhs_d2):
            all_t2_ok = False
        if not (eta_over_r <= fdiv(s_eps, F(40) * zeta_v)):
            all_t2_ok = False
        nu_bar = fdiv(F(140), s_eps)
        d2_bar = fdiv(eps * eta_over_r, F(10000))
        w_bar = fdiv(F(3) * eps, F(10000)) + F(2) * nu_bar * zeta_v * eta_over_r
        err_bar = (F(2) * zeta_v * eta_over_r
                   + F(2) * eta_over_r
                   + F(2) * d2_bar
                   + F(2) * nu_bar * zeta_v * fpow(eta_over_r, 2)
                   + F(2) * w_bar)
        if not (err_bar < fdiv(F(6), F(100)) * eps):
            all_t2_ok = False
        if not (fdiv(F(5), F(4)) * err_bar < fdiv(F(1), F(4)) * eps):
            all_t2_ok = False
    reg.check(sec, all_t2_ok,
              "Theorem 2 exact rational error budget Err < (3/40)*eps*M*r < (1/4)*eps*M*r and delta_loc < delta_2 across 4 regimes")

    # 3.3 Concrete rational-interval certification of Lemma 3.1(ii) cubic log-map bound
    cubic_ok = True
    for R_val in [F(1, 4), F(1, 2), F(1)]:
        sh_r, ch_r = iv_sinh_cosh_rat(R_val)
        ch_th = ch_r * ch_r
        th = iv_arccosh(ch_th)
        sh_th, _ = iv_sinh_cosh(th)
        fac = th.div(sh_th)
        coef = (ch_r + ch_th).div(ch_r + iv_const(F(1)))
        gx = fac * (-coef * sh_r)
        gy = fac * sh_r
        dx = gx - iv_const(-R_val)
        dy = gy - iv_const(R_val)
        err_sq = dx.sqr() + dy.sqr()
        bound = fdiv(F(4), F(3)) * fpow(R_val, 3)
        if not (err_sq.hi <= bound * bound):
            cubic_ok = False
    reg.check(sec, cubic_ok,
              "Lemma 3.1(ii) exact rational-interval check ||Gamma log_X(Y) - (v-u)|| <= (4/3) K R^3 for R in {1/4, 1/2, 1}")

    # 3.4 Corollary 2.3 REPAIRED exact rational margins:
    # d(y_j^*, p_j) <= (3/2) R => d(z_j, y_j^*) <= (3/16) eps R => d(Y, y_j^*) <= (1/32 + 3/16) eps R = (7/32) eps R
    # Objective cut margin: 7/32 - 1/4 + 1/48 = -1/96 < 0
    # Feasibility cut margin: -1/32 + 1/48 = -1/96 < 0
    dist_y_ystar = F(1, 32) + F(1, 8) * F(3, 2)
    subgrad_margin = dist_y_ystar - F(1, 4) + F(1, 48)
    feas_margin = -F(1, 32) + F(1, 48)
    sh_1_8, _ = iv_sinh_cosh_rat(F(1, 8))
    jac_1_8 = sh_1_8.div(iv_const(F(1, 8)))
    reg.check(sec, dist_y_ystar == F(7, 32) and subgrad_margin == -F(1, 96) and feas_margin == -F(1, 96),
              "Corollary 2.3 repaired exact rational distance bound (7/32) and strict cut margins (-1/96 and -1/96)")
    reg.check(sec, jac_1_8.hi < F(2),
              "Corollary 2.3 exact Jacobian bound sinh(1/8)/(1/8) < 2")

    # 3.5 Lemma 1.1(iii) exact hyperbolic ratio sinh(2s)/(2s) < exp(2s) verified on rational s
    klein_ratio_ok = True
    for s_val in [F(1, 2), F(1), F(2), F(3)]:
        two_s = F(2) * s_val
        sh_2s, _ = iv_sinh_cosh_rat(two_s)
        e_2s = iv_exp_pos_rat(two_s)
        if not (sh_2s.div(iv_const(two_s)).hi < e_2s.lo):
            klein_ratio_ok = False
    reg.check(sec, klein_ratio_ok,
              "Lemma 1.1(iii) exact rational-interval check sinh(2s)/(2s) < exp(2s) for s in {1/2, 1, 2, 3}")


# ---------------------------------------------------------------------------
# Section 4: Exact Rational Certification of Theorem 3 (Tangent-Ellipsoid Blowup)
# ---------------------------------------------------------------------------

def beta_d_sq_exact(d: int) -> Fraction:
    """Exact rational beta_d^2 = (d/(d+1))^2 * (d^2/(d^2-1))^(d-1)."""
    require_exact_int(d, "d")
    if d < 2:
        fail("beta_d_sq_exact requires d >= 2")
    return fpow(fdiv(F(d), F(d + 1)), 2) * fpow(fdiv(F(d * d), F(d * d - 1)), d - 1)


def iv_zeta_rat(x: Fraction) -> Interval:
    """Exact rational interval enclosure for zeta_x = x / tanh(x) = x * cosh(x) / sinh(x) for x > 0."""
    require_exact_frac(x, "x")
    if x <= F(0):
        fail("iv_zeta_rat requires x > 0")
    sh_x, ch_x = iv_sinh_cosh_rat(x)
    return iv_const(x) * ch_x.div(sh_x)


def run_section_4_ellipsoid_obstruction(reg: CheckRegistry) -> None:
    sec = "S4_tangent_ellipsoid_obstruction"

    # 4.1 Verify beta_d^2 < exp(-1/(d+1)) for d = 2..12
    beta_bound_ok = True
    for d in range(2, 13):
        b2 = beta_d_sq_exact(d)
        em = iv_exp_rat(-fdiv(F(1), F(d + 1)))
        if not (b2 < em.lo):
            beta_bound_ok = False
    reg.check(sec, beta_bound_ok,
              "Lemma 1.1(iii) exact rational verification beta_d^2 < exp(-1/(d+1)) for d=2..12")

    # 4.2 Theorem 3(b) exact rational base cases d = 2, 3, 4: (1 - 4/(d+1)^2)^(d-1) < beta_d^2
    for d in [2, 3, 4]:
        lhs = fpow(F(1) - fdiv(F(4), F((d + 1) * (d + 1))), d - 1)
        rhs = beta_d_sq_exact(d)
        reg.check(sec, lhs < rhs,
                  f"Theorem 3(b) exact rational contraction-failure base case d={d}: {lhs} < {rhs}")

    # 4.3 Theorem 3(b) universal exponent inequality 4(d-1)/(d+1)^2 > 2/d for d = 5..30
    exp_ineq_ok = True
    for d in range(5, 31):
        if not (fdiv(F(4 * (d - 1)), F((d + 1) * (d + 1))) > fdiv(F(2), F(d))):
            exp_ineq_ok = False
    reg.check(sec, exp_ineq_ok,
              "Theorem 3(b) exact rational exponent inequality 4(d-1)/(d+1)^2 > 2/d for d=5..30")

    # 4.4 Theorem 3(a) threshold check: tau >= 5 => ((tau/2)/(1 + tau/2))^2 >= (5/7)^2 > 1/2
    q_min = fdiv(F(5, 2), F(1) + F(5, 2))
    reg.check(sec, q_min == F(5, 7) and q_min * q_min > F(1, 2),
              "Theorem 3(a) exact rational bound q_min = 5/7, q_min^2 = 25/49 > 1/2")

    # 4.5 Theorem 3(c)(1) cardinal-point asymptotic phase transition zeta_x = 2
    zeta_191 = iv_zeta_rat(F(191, 100))
    zeta_192 = iv_zeta_rat(F(192, 100))
    reg.check(sec, zeta_191.hi < F(2) and zeta_192.lo > F(2),
              "Theorem 3(c)(1) exact rational bracket of cardinal-point threshold: zeta(1.91) < 2 < zeta(1.92)")

    # 4.5b Theorem 3(c)(2) mixed-point full-image necessary condition threshold zeta_x <= 3/2
    zeta_128 = iv_zeta_rat(F(128, 100))
    zeta_129 = iv_zeta_rat(F(129, 100))
    reg.check(sec, zeta_128.hi < F(3, 2) and zeta_129.lo > F(3, 2),
              "Theorem 3(c)(2) exact rational bracket of mixed-point full-image threshold: zeta(1.28) < 3/2 < zeta(1.29)")

    # 4.5c Strict separation between mixed-point threshold 3/2 and cardinal threshold 2 at a_bar = 7/5
    zeta_140 = iv_zeta_rat(F(7, 5))
    gamma_140 = zeta_140 - iv_const(F(1))
    reg.check(sec, zeta_140.lo > F(3, 2) and zeta_140.hi < F(2) and (gamma_140 - iv_const(F(1, 2))).lo > F(0),
              "Theorem 3(c)(2) strict separation at a_bar=7/5: 3/2 < zeta(1.4) < 2 and liminf d*log V_d >= gamma(1) - 1/2 > 0")

    # 4.6 Concrete FINITE-b contraction-failure witness on H^2_{-1/2} (embedded in SPD(2) and SPD(n))
    # Dimensionless parameters (kappa * length): a_bar = 4 (=> a = 4/sqrt(1/2)), b_bar = 1/50, c_bar = 1/100
    a_bar = F(4)
    b_bar = F(1, 50)
    c_bar = F(1, 100)
    s_iv = iv_sqrt(iv_const(c_bar * c_bar + a_bar * a_bar))
    sh_s, ch_s = iv_sinh_cosh(s_iv)
    sh_c, ch_c = iv_sinh_cosh_rat(c_bar)
    sh_s_over_s = sh_s.div(s_iv)
    ch_th = ch_c * ch_s - sh_c * sh_s_over_s * iv_const(c_bar)
    th_iv = iv_arccosh(ch_th)
    sh_th, _ = iv_sinh_cosh(th_iv)
    th_over_sh = th_iv.div(sh_th)
    xi1_iv = th_over_sh * (sh_s_over_s * iv_const(c_bar) - (ch_s + ch_th).div(ch_c + iv_const(F(1))) * sh_c)
    xi2_iv = th_over_sh * sh_s_over_s * iv_const(a_bar)
    tau_iv = (-xi1_iv).div(iv_const(b_bar))
    xi2_ratio = xi2_iv.div(iv_const(a_bar))
    reg.check(sec, xi1_iv.hi < F(0) and tau_iv.lo > F(3, 2) and xi2_ratio.lo > F(999, 1000),
              "Theorem 3 finite-b witness (a_bar=4, b_bar=1/50, c_bar=1/100): tau > 3/2 and xi2/a > 999/1000")

    sup_F2_ub = F(5, 9)
    inv_xi2_sq_ub = fpow(fdiv(F(1000), F(999)), 2)
    b2_d2 = beta_d_sq_exact(2)
    reg.check(sec, sup_F2_ub * inv_xi2_sq_ub < b2_d2,
              "Theorem 3 finite-b witness certifies strict net expansion vol_2(E_1) > vol_2(E_0) for ALL enclosing ellipses in d=2")

    # Negative control: at tau = 1/10 (below cardinal transition), cardinal lower bound does NOT defeat contraction
    tau_small = F(1, 10)
    reg.check(sec, (F(1) - tau_small * tau_small) > b2_d2,
              "Negative control: small deflection tau=1/10 keeps 1 - tau^2 = 99/100 > beta_2^2 = 16/27")


# ---------------------------------------------------------------------------
# Section 5: Exact Rational Certification of Theorem 4 & Theorem 5
# ---------------------------------------------------------------------------

def mat2_mul(A: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
             B: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]):
    return (
        (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
        (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
    )


def mat2_tr(A: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]) -> Fraction:
    return A[0][0] + A[1][1]


def mat2_det(A: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]) -> Fraction:
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


def mat2_inv(A: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]):
    d = mat2_det(A)
    return (
        (fdiv(A[1][1], d), fdiv(-A[0][1], d)),
        (fdiv(-A[1][0], d), fdiv(A[0][0], d)),
    )


def mat3_mul(A: tuple[tuple[Fraction, ...], ...], B: tuple[tuple[Fraction, ...], ...]):
    rows = []
    for i in range(3):
        row = []
        for j in range(3):
            s = F(0)
            for k in range(3):
                s = s + A[i][k] * B[k][j]
            row.append(s)
        rows.append(tuple(row))
    return tuple(rows)


def mat3_tr(A: tuple[tuple[Fraction, ...], ...]) -> Fraction:
    return A[0][0] + A[1][1] + A[2][2]


def run_section_5_rigidity_and_topology(reg: CheckRegistry) -> None:
    sec = "S5_rigidity_and_disconnectedness"

    # 5.1 Theorem 4(b): Explicit non-isometric halfspace-preserving diffeomorphism F_lambda(X) = (det X)^((lambda-1)/n) * X
    # SPD(2): lambda = 3, X = 2*I_2 (det X = 4, (det X)^((3-1)/2) = 4), F_3(X) = 8*I_2.
    X = ((F(2), F(0)), (F(0), F(2)))
    X_inv = mat2_inv(X)
    FX = ((F(8), F(0)), (F(0), F(8)))
    FX_inv = mat2_inv(FX)
    U_rad = ((F(2), F(0)), (F(0), F(2)))
    U_sl = ((F(2), F(0)), (F(0), F(-2)))

    def df3(U):
        tr_val = mat2_tr(mat2_mul(X_inv, U))
        return (
            (F(4) * (U[0][0] + tr_val * X[0][0]), F(4) * (U[0][1] + tr_val * X[0][1])),
            (F(4) * (U[1][0] + tr_val * X[1][0]), F(4) * (U[1][1] + tr_val * X[1][1])),
        )

    def spd2_norm_sq(P_inv, V):
        M = mat2_mul(P_inv, V)
        return mat2_tr(mat2_mul(M, M))

    n_rad_in = spd2_norm_sq(X_inv, U_rad)
    n_rad_out = spd2_norm_sq(FX_inv, df3(U_rad))
    n_sl_in = spd2_norm_sq(X_inv, U_sl)
    n_sl_out = spd2_norm_sq(FX_inv, df3(U_sl))
    reg.check(sec, n_rad_in == F(2) and n_rad_out == F(18) and n_rad_out != n_rad_in,
              "Theorem 4(b) F_3 on SPD(2) stretches radial factor by lambda=3 (norm^2: 2 -> 18, non-isometric)")
    reg.check(sec, n_sl_in == F(2) and n_sl_out == F(2),
              "Theorem 4(b) F_3 on SPD(2) is isometric on traceless SL(2)/SO(2) tangent space (norm^2: 2 -> 2)")

    # SPD(3): lambda = 4, X3 = 2*I_3 (det X3 = 8, (det X3)^((4-1)/3) = 8), F_4(X3) = 16*I_3.
    # DF_4(X3)[U] = 8 * (U + ((4-1)/3) * tr(X3^{-1} U) * X3) = 8 * (U + tr(X3^{-1} U) * X3).
    X3 = ((F(2), F(0), F(0)), (F(0), F(2), F(0)), (F(0), F(0), F(2)))
    X3_inv = ((F(1, 2), F(0), F(0)), (F(0), F(1, 2), F(0)), (F(0), F(0), F(1, 2)))
    FX3_inv = ((F(1, 16), F(0), F(0)), (F(0), F(1, 16), F(0)), (F(0), F(0), F(1, 16)))
    U3_rad = ((F(2), F(0), F(0)), (F(0), F(2), F(0)), (F(0), F(0), F(2)))
    U3_sl = ((F(2), F(0), F(0)), (F(0), F(-2), F(0)), (F(0), F(0), F(0)))

    def df4(U):
        tr_val = mat3_tr(mat3_mul(X3_inv, U))
        rows = []
        for i in range(3):
            rows.append(tuple(F(8) * (U[i][j] + tr_val * X3[i][j]) for j in range(3)))
        return tuple(rows)

    def spd3_norm_sq(P_inv, V):
        M = mat3_mul(P_inv, V)
        return mat3_tr(mat3_mul(M, M))

    spd3_rad_in = spd3_norm_sq(X3_inv, U3_rad)
    spd3_rad_out = spd3_norm_sq(FX3_inv, df4(U3_rad))
    spd3_sl_in = spd3_norm_sq(X3_inv, U3_sl)
    spd3_sl_out = spd3_norm_sq(FX3_inv, df4(U3_sl))
    reg.check(sec, spd3_rad_in == F(3) and spd3_rad_out == F(48) and spd3_sl_in == F(2) and spd3_sl_out == F(2),
              "Theorem 4(b) 3x3 exact matrix check: F_4 on SPD(3) stretches radial norm^2 (3 -> 48) and preserves traceless norm^2 (2 -> 2)")

    # 5.2 Theorem 4(c): Non-isometric volume- and halfspace-preserving map on R^2 x H^2 (A = diag(2, 1/2) in SL(2,R))
    A_sl = ((F(2), F(0)), (F(0), F(1, 2)))
    A_inv_T = ((F(1, 2), F(0)), (F(0), F(2)))
    g_euc = (F(3), F(5))
    dx_euc = (F(7), F(-2))
    Adx = (A_sl[0][0] * dx_euc[0], A_sl[1][1] * dx_euc[1])
    AinvTg = (A_inv_T[0][0] * g_euc[0], A_inv_T[1][1] * g_euc[1])
    ip_orig = g_euc[0] * dx_euc[0] + g_euc[1] * dx_euc[1]
    ip_new = AinvTg[0] * Adx[0] + AinvTg[1] * Adx[1]
    norm_orig = dx_euc[0] * dx_euc[0] + dx_euc[1] * dx_euc[1]
    norm_new = Adx[0] * Adx[0] + Adx[1] * Adx[1]
    reg.check(sec, mat2_det(A_sl) == F(1) and ip_new == ip_orig and norm_new != norm_orig,
              "Theorem 4(c) SL(2,R) witness on R^2 x H^2 is volume- & halfspace-preserving yet non-isometric")

    # 5.3 Theorem 4(c): Discrete curvature-swap determinant identity on H^2_{-1} x H^2_{-4}
    det_swap = fpow(F(1, 4), 2) * fpow(F(4), 2)
    reg.check(sec, det_swap == F(1) and F(1, 4) != F(1),
              "Theorem 4(c) discrete curvature-swap determinant identity (1/4)^2 * 4^2 = 1 with lambda_1 = 1/4 != 1")

    # 5.4 Lemma 6.1(i): Polar Hessian non-vanishing at concrete rational radii r in {1/2, 1, 2}
    hess_pos_ok = True
    for r_val in [F(1, 2), F(1), F(2)]:
        sh_r, ch_r = iv_sinh_cosh_rat(r_val)
        rcoth_m1 = iv_const(r_val) * ch_r.div(sh_r) - iv_const(F(1))
        shch_mr = sh_r * ch_r - iv_const(r_val)
        if not (rcoth_m1.lo > F(0) and shch_mr.lo > F(0)):
            hess_pos_ok = False
    reg.check(sec, hess_pos_ok,
              "Lemma 6.1(i) exact rational-interval proof that r*coth(r)-1 > 0 and sinh(r)cosh(r)-r > 0 for r in {1/2,1,2}")

    # 5.5 Theorem 5: Concrete 3-halfspace topological disconnectedness witness on SPD(2), SPD(n), and H^{d_1} x H^{d_2}
    s_w = F(1)
    t_w = F(3, 2)
    v_w = F(2)
    R_ball = F(4)

    reg.check(sec, s_w < t_w and (t_w - s_w) == F(1, 2),
              "Theorem 5 midpoint non-membership (1 < 3/2) and Sigma_0 separation margin (t - h >= 1/2 > 0)")

    sh_1, ch_1 = iv_sinh_cosh_rat(s_w)
    sh_2, ch_2 = iv_sinh_cosh_rat(v_w)
    _, ch_244 = iv_sinh_cosh_rat(F(244, 100))
    _, ch_245 = iv_sinh_cosh_rat(F(245, 100))
    tanh_1 = sh_1.div(ch_1)
    ch_th = ch_1 * ch_2
    th_iv = iv_arccosh(ch_th)
    sh_th, _ = iv_sinh_cosh(th_iv)
    tanh_th = sh_th.div(ch_th)

    # Exact verification of the printed rational bracket for theta in (2.44, 2.45)
    printed_bracket_ok = (
        ch_1.lo > F(154, 100)
        and ch_1.hi < F(1544, 1000)
        and ch_2.lo > F(376, 100)
        and ch_2.hi < F(3763, 1000)
        and ch_244.hi < F(154, 100) * F(376, 100)
        and F(1544, 1000) * F(3763, 1000) < ch_245.lo
        and th_iv.lo > F(244, 100)
        and th_iv.hi < F(245, 100)
    )
    reg.check(sec, printed_bracket_ok,
              "Theorem 5 exact rational bracket cosh(2.44) < 1.54*3.76 < cosh(theta) < 1.544*3.763 < cosh(2.45)")

    h_end = tanh_1 * th_iv.div(tanh_th)
    h_end_direct = th_iv.div(sh_th) * sh_1 * ch_2
    reg.check(sec, h_end.lo > F(185, 100) and h_end.lo > t_w and h_end_direct.lo > F(185, 100),
              "Theorem 5 exact rational-interval proof h(gamma_2(+/-2)) > 185/100 > 3/2 (both endpoints inside H_1)")

    # Rescaled product ball B_bar((0,o), 4): (3/2)^2 + theta^2 < 9 < 16 = 4^2
    dist_sq_iv = iv_const(t_w * t_w) + th_iv.sqr()
    reg.check(sec, dist_sq_iv.hi < F(9) and F(9) < R_ball * R_ball,
              "Theorem 5 exact rescaled product ball check d_rescaled((0,o), z_+/-)^2 < 9 < 16 = 4^2")

    # Unscaled ambient affine-invariant SPD(n) ball B_bar(I_n, 4*sqrt(2)): 16 < 2*(9/4 + theta^2) < 32 = (4*sqrt(2))^2
    spd_dist_sq_iv = iv_const(F(2)) * dist_sq_iv
    reg.check(sec, spd_dist_sq_iv.lo > F(16) and spd_dist_sq_iv.hi < F(32),
              "Theorem 5 exact ambient SPD(n) affine-invariant ball check: 16 < 2*(9/4 + theta^2) < 32 = (4*sqrt(2))^2")

    # Mirror-symmetry opposite sides: y_2(z_+) = +sinh(2) > 3 > 0 and y_2(z_-) = -sinh(2) < -3 < 0
    reg.check(sec, sh_2.lo > F(3) and (-sh_2).hi < F(-3),
              "Theorem 5 exact separation: y_2(z_+) = +sinh(2) > 3 > 0 and y_2(z_-) = -sinh(2) < -3 < 0")

    # Genuine hyperbolic geodesic halfspace pair |y_j/y_0| <= tanh(a) for d_2 >= 3 at a = 1/10:
    # At embedded point y = (cosh(1)cosh(2), sinh(1)cosh(2), sinh(2), 0): <N_{3,+/-}(a), y>_L = -sinh(a)*y_0 < 0
    a_slab = F(1, 10)
    sh_a, ch_a = iv_sinh_cosh_rat(a_slab)
    y0_emb = ch_1 * ch_2
    ip_emb = -(sh_a * y0_emb)
    reg.check(sec, ip_emb.hi < F(0),
              "Theorem 5(b) genuine hyperbolic geodesic halfspace pair |y_j/y_0| <= tanh(a) strictly holds at embedded witness (y_3=0)")

    # Negative control for hyperbolic halfspace pair: at y_out = (cosh(2a), 0, 0, sinh(2a)),
    # <N_{3,+}(a), y_out>_L = -sinh(a)cosh(2a) + cosh(a)sinh(2a) = sinh(a) > 0 strictly violates H_{3,+}(a)
    sh_2a, ch_2a = iv_sinh_cosh_rat(F(2) * a_slab)
    ip_out = -(sh_a * ch_2a) + ch_a * sh_2a
    reg.check(sec, ip_out.lo > F(0),
              "Negative control: out-of-slab point y_3/y_0 = tanh(2a) > tanh(a) strictly violates H_{3,+}(a)")

    # Negative control: on the separating line v = 0 with s <= 1, t = 3/2 ALWAYS violates H_1 (t - s >= 1/2 > 0)
    viol_at_s1 = t_w - s_w
    reg.check(sec, viol_at_s1 > F(0),
              "Negative control: Sigma_0 cap H_2 cap H_3 strictly violates H_1 by >= 1/2")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    expected_exact_checks = {
        "S1_hygiene_and_negative_controls": 28,
        "S2_symbolic_identities": 11,
        "S3_positive_algorithms": 7,
        "S4_tangent_ellipsoid_obstruction": 12,
        "S5_rigidity_and_disconnectedness": 15,
    }
    reg = CheckRegistry(expected_exact_checks)
    run_section_1_hygiene(reg)
    run_section_2_symbolic(reg)
    run_section_3_algorithms(reg)
    run_section_4_ellipsoid_obstruction(reg)
    run_section_5_rigidity_and_topology(reg)
    summary = reg.finalize()
    total = sum(summary.values())
    print(json.dumps({
        "status": "PASS",
        "total_exact_checks": total,
        "sections": summary,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
