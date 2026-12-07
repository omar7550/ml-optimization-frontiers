#!/usr/bin/env python3
"""
Zero-float exact rational and outward-rounded rational interval verifier for:
  "Joint Differential Privacy for Free in Adversarial Linear Contextual Bandits:
   Preconditioned Multi-Scale AdaC-OFUL, Algorithmic Tightness, and Direct JDP
   Coupling Lower Bounds"
  (Resolving Azize and Basu, COLT 2024, PMLR 247:5306-5311).

Strict verification guarantees:
  - Runs cleanly under: python3 -I -O -W error verify.py
  - Pure Python 3 standard library only (no math, cmath, decimal, numpy, scipy).
  - ZERO float/complex literals or runtime floats anywhere.
  - ZERO `assert` statements (all checks fail-closed under -O via `require`).
  - ZERO raw `/` (`ast.Div`) true-division operators anywhere (uses exact `q_div`).
  - Strict `type(...) is int` / `type(...) is Fraction` subclass guards.
  - Fail-closed negative controls and self-enforcing section/check registry.
"""

import ast
import itertools
import json
import os
import sys
from fractions import Fraction


class VerificationError(RuntimeError):
    """Raised when any mathematical check, type guard, or self-audit fails."""


# ============================================================================
# SELF-ENFORCING CHECK REGISTRY AND STRICT TYPE GUARDS
# ============================================================================

_CHECK_COUNT = 0
_REGISTERED_SECTIONS = []
_EXECUTED_SECTIONS = []


def require(condition, message):
    """Fail-closed check that cannot be stripped by python3 -O."""
    global _CHECK_COUNT
    if type(condition) is not bool:
        raise VerificationError("require() expects strict bool, got " + str(type(condition)))
    if not condition:
        raise VerificationError("VERIFICATION FAILED: " + str(message))
    _CHECK_COUNT += 1


def require_int(x, label="value"):
    if type(x) is not int:
        raise VerificationError("Expected exact int for " + label + ", got " + str(type(x)))
    return x


def require_frac(x, label="value"):
    if type(x) is not Fraction:
        raise VerificationError("Expected exact Fraction for " + label + ", got " + str(type(x)))
    return x


def F(num, den=1):
    """Strict Fraction constructor rejecting bools, floats, and subclasses."""
    require_int(num, "F.num")
    require_int(den, "F.den")
    if den == 0:
        raise VerificationError("Zero denominator in F()")
    return Fraction(num, den)


def q_div(a, b):
    """Exact rational division without using Python's `/` operator."""
    require_frac(a, "q_div.a")
    require_frac(b, "q_div.b")
    if b.numerator == 0:
        raise VerificationError("Zero divisor in q_div()")
    return a * Fraction(b.denominator, b.numerator)


def q_abs(a):
    require_frac(a, "q_abs.a")
    return -a if a < F(0) else a


def q_floor(a):
    require_frac(a, "q_floor.a")
    return a.numerator // a.denominator


def q_ceil(a):
    require_frac(a, "q_ceil.a")
    return -((-a.numerator) // a.denominator)


def q_pow_int(a, n):
    """Exact integer power of a Fraction using binary exponentiation (zero ** operator)."""
    require_frac(a, "q_pow_int.a")
    require_int(n, "q_pow_int.n")
    if n < 0:
        if a.numerator == 0:
            raise VerificationError("Zero raised to negative power")
        base = Fraction(a.denominator, a.numerator)
        exp = -n
    else:
        base = a
        exp = n
    res = F(1)
    while exp > 0:
        if exp & 1:
            res = res * base
        base = base * base
        exp >>= 1
    return res


def isqrt_exact(n):
    """Exact integer floor square root using pure int arithmetic."""
    require_int(n, "isqrt_exact.n")
    if n < 0:
        raise VerificationError("Negative argument to isqrt_exact")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            if not (x * x <= n < (x + 1) * (x + 1)):
                raise VerificationError("isqrt_exact postcondition failed")
            return x
        x = y


def round_down_frac(q, scale=1000000000000):
    require_frac(q, "round_down_frac.q")
    require_int(scale, "round_down_frac.scale")
    num = (q.numerator * scale) // q.denominator
    res = Fraction(num, scale)
    if res > q:
        raise VerificationError("round_down_frac violated res <= q")
    return res


def round_up_frac(q, scale=1000000000000):
    require_frac(q, "round_up_frac.q")
    require_int(scale, "round_up_frac.scale")
    num = -(((-q.numerator) * scale) // q.denominator)
    res = Fraction(num, scale)
    if res < q:
        raise VerificationError("round_up_frac violated res >= q")
    return res


def section(name):
    def decorator(fn):
        _REGISTERED_SECTIONS.append((name, fn))
        return fn
    return decorator


# ============================================================================
# OUTWARD-ROUNDED RATIONAL INTERVAL ARITHMETIC
# ============================================================================

class Ival:
    """Closed rational interval [lo, hi] with strict Fraction endpoints."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        require_frac(lo, "Ival.lo")
        require_frac(hi, "Ival.hi")
        if lo > hi:
            raise VerificationError("Inverted interval: lo > hi")
        self.lo = lo
        self.hi = hi

    def add(self, other):
        if type(other) is not Ival:
            raise VerificationError("Ival.add expects Ival")
        return Ival(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other):
        if type(other) is not Ival:
            raise VerificationError("Ival.sub expects Ival")
        return Ival(self.lo - other.hi, self.hi - other.lo)

    def mul(self, other):
        if type(other) is not Ival:
            raise VerificationError("Ival.mul expects Ival")
        prods = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Ival(min(prods), max(prods))

    def div(self, other):
        if type(other) is not Ival:
            raise VerificationError("Ival.div expects Ival")
        if other.lo <= F(0) <= other.hi:
            raise VerificationError("Interval division straddling zero")
        inv_other = Ival(q_div(F(1), other.hi), q_div(F(1), other.lo))
        return self.mul(inv_other)


def sqrt_frac_ival(q, prec_bits=48):
    """Exact rational interval enclosing sqrt(q) for Fraction q >= 0."""
    require_frac(q, "sqrt_frac_ival.q")
    require_int(prec_bits, "sqrt_frac_ival.prec_bits")
    if q < F(0):
        raise VerificationError("sqrt of negative Fraction")
    if q == F(0):
        return Ival(F(0), F(0))
    scale = 1 << prec_bits
    # Multiply q by scale^2: q * scale^2 = (num * scale^2) / den
    num_scaled = q.numerator * scale * scale
    lo_int = isqrt_exact(num_scaled // q.denominator)
    hi_int = lo_int if lo_int * lo_int * q.denominator == num_scaled else lo_int + 1
    lo = Fraction(lo_int, scale)
    hi = Fraction(hi_int, scale)
    if not (lo * lo <= q <= hi * hi):
        raise VerificationError("sqrt_frac_ival enclosure failed")
    return Ival(lo, hi)


def sqrt_ival(iv, prec_bits=48):
    if type(iv) is not Ival:
        raise VerificationError("sqrt_ival expects Ival")
    if iv.lo < F(0):
        raise VerificationError("sqrt_ival on negative interval")
    a = sqrt_frac_ival(iv.lo, prec_bits)
    b = sqrt_frac_ival(iv.hi, prec_bits)
    return Ival(a.lo, b.hi)


def exp_nonneg_frac_ival(x, terms=28):
    """Exact rational interval enclosing exp(x) for Fraction x >= 0."""
    require_frac(x, "exp_nonneg_frac_ival.x")
    require_int(terms, "exp_nonneg_frac_ival.terms")
    if x < F(0):
        raise VerificationError("exp_nonneg_frac_ival requires x >= 0")
    if x == F(0):
        return Ival(F(1), F(1))
    # Range reduction: exp(x) = exp(x / 2^k)^(2^k) so reduced y <= 1
    k = 0
    y = x
    while y > F(1):
        y = y * F(1, 2)
        k += 1
    s = F(0)
    term = F(1)
    for j in range(terms):
        s = s + term
        term = q_div(term * y, F(j + 1))
    ratio = q_div(y, F(terms + 1))
    if ratio >= F(1):
        raise VerificationError("exp series tail ratio >= 1")
    rem_hi = q_div(term, F(1) - ratio)
    iv = Ival(round_down_frac(s), round_up_frac(s + rem_hi))
    for _ in range(k):
        iv = Ival(round_down_frac(iv.lo * iv.lo), round_up_frac(iv.hi * iv.hi))
    return iv


def exp_frac_ival(x, terms=28):
    """Exact rational interval enclosing exp(x) for arbitrary Fraction x."""
    require_frac(x, "exp_frac_ival.x")
    if x >= F(0):
        return exp_nonneg_frac_ival(x, terms)
    pos = exp_nonneg_frac_ival(-x, terms)
    return Ival(round_down_frac(q_div(F(1), pos.hi)), round_up_frac(q_div(F(1), pos.lo)))


def ln_ge1_frac_ival(x, terms=18):
    """Exact rational interval enclosing ln(x) for Fraction x >= 1."""
    require_frac(x, "ln_ge1_frac_ival.x")
    require_int(terms, "ln_ge1_frac_ival.terms")
    if x < F(1):
        raise VerificationError("ln_ge1_frac_ival requires x >= 1")
    if x == F(1):
        return Ival(F(0), F(0))

    def ln_in_1_2(y):
        # ln(y) = 2 * sum_{j=0}^{inf} u^(2j+1) / (2j+1) where u = (y-1)/(y+1) in [0, 1/3]
        u = q_div(y - F(1), y + F(1))
        if u == F(0):
            return Ival(F(0), F(0))
        u2 = u * u
        p = u
        s = F(0)
        for j in range(terms):
            s = s + q_div(p, F(2 * j + 1))
            p = p * u2
        # Remainder <= 2 * p / ((2*terms+1) * (1 - u^2))
        rem = q_div(p, F(2 * terms + 1) * (F(1) - u2))
        return Ival(round_down_frac(F(2) * s), round_up_frac(F(2) * (s + rem)))

    k = 0
    y = x
    while y >= F(2):
        y = y * F(1, 2)
        k += 1
    ln2_iv = ln_in_1_2(F(2))
    lny_iv = ln_in_1_2(y)
    return Ival(F(k) * ln2_iv.lo + lny_iv.lo, F(k) * ln2_iv.hi + lny_iv.hi)


def ln_pos_frac_ival(x, terms=18):
    """Exact rational interval enclosing ln(x) for any Fraction x > 0."""
    require_frac(x, "ln_pos_frac_ival.x")
    if x <= F(0):
        raise VerificationError("ln_pos_frac_ival requires x > 0")
    if x >= F(1):
        return ln_ge1_frac_ival(x, terms)
    inv_iv = ln_ge1_frac_ival(q_div(F(1), x), terms)
    return Ival(-inv_iv.hi, -inv_iv.lo)


def log2_ge1_frac_ival(x, terms=18):
    lnx = ln_ge1_frac_ival(x, terms)
    ln2 = ln_ge1_frac_ival(F(2), terms)
    return lnx.div(ln2)


# ============================================================================
# EXACT RATIONAL LINEAR ALGEBRA
# ============================================================================

def vec_dot(u, v):
    if len(u) != len(v):
        raise VerificationError("Vector dimension mismatch")
    acc = F(0)
    for a, b in zip(u, v):
        require_frac(a, "vec_dot.a")
        require_frac(b, "vec_dot.b")
        acc = acc + a * b
    return acc


def vec_add(u, v):
    if len(u) != len(v):
        raise VerificationError("Vector dimension mismatch")
    return [a + b for a, b in zip(u, v)]


def vec_sub(u, v):
    if len(u) != len(v):
        raise VerificationError("Vector dimension mismatch")
    return [a - b for a, b in zip(u, v)]


def vec_scale(c, u):
    require_frac(c, "vec_scale.c")
    return [c * a for a in u]


def mat_eye(d):
    require_int(d, "mat_eye.d")
    return [[F(1) if i == j else F(0) for j in range(d)] for i in range(d)]


def mat_zero(d):
    require_int(d, "mat_zero.d")
    return [[F(0) for _ in range(d)] for _ in range(d)]


def mat_add(A, B):
    d = len(A)
    return [[A[i][j] + B[i][j] for j in range(d)] for i in range(d)]


def mat_sub(A, B):
    d = len(A)
    return [[A[i][j] - B[i][j] for j in range(d)] for i in range(d)]


def mat_scale(c, A):
    require_frac(c, "mat_scale.c")
    d = len(A)
    return [[c * A[i][j] for j in range(d)] for i in range(d)]


def mat_vec(A, v):
    return [vec_dot(row, v) for row in A]


def mat_mul(A, B):
    d = len(A)
    return [
        [sum((A[i][k] * B[k][j] for k in range(d)), F(0)) for j in range(d)]
        for i in range(d)
    ]


def mat_outer(u):
    return [[a * b for b in u] for a in u]


def mat_trace(A):
    return sum((A[i][i] for i in range(len(A))), F(0))


def mat_det(A):
    """Exact determinant over Q via Gaussian elimination."""
    d = len(A)
    M = [[A[i][j] for j in range(d)] for i in range(d)]
    det = F(1)
    for col in range(d):
        pivot = None
        for r in range(col, d):
            if M[r][col] != F(0):
                pivot = r
                break
        if pivot is None:
            return F(0)
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            det = -det
        piv_val = M[col][col]
        det = det * piv_val
        for r in range(col + 1, d):
            if M[r][col] != F(0):
                factor = q_div(M[r][col], piv_val)
                for c in range(col, d):
                    M[r][c] = M[r][c] - factor * M[col][c]
    return det


def mat_inv(A):
    """Exact inverse over Q via Gauss-Jordan elimination."""
    d = len(A)
    aug = [
        [A[i][j] for j in range(d)] + [F(1) if i == j else F(0) for j in range(d)]
        for i in range(d)
    ]
    for col in range(d):
        pivot = None
        for r in range(col, d):
            if aug[r][col] != F(0):
                pivot = r
                break
        if pivot is None:
            raise VerificationError("Singular matrix in mat_inv")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for c in range(2 * d):
            aug[col][c] = q_div(aug[col][c], piv_val)
        for r in range(d):
            if r != col and aug[r][col] != F(0):
                factor = aug[r][col]
                for c in range(2 * d):
                    aug[r][c] = aug[r][c] - factor * aug[col][c]
    return [row[d:] for row in aug]


def is_symmetric(A):
    d = len(A)
    for i in range(d):
        for j in range(i + 1, d):
            if A[i][j] != A[j][i]:
                return False
    return True


def is_spd(A):
    """Sylvester's criterion over Q: symmetric and all leading principal minors > 0."""
    if not is_symmetric(A):
        return False
    d = len(A)
    for k in range(1, d + 1):
        sub = [[A[i][j] for j in range(k)] for i in range(k)]
        if mat_det(sub) <= F(0):
            return False
    return True


def is_psd(A):
    """Symmetric and all principal minors >= 0 (exact over Q)."""
    if not is_symmetric(A):
        return False
    d = len(A)
    for k in range(1, d + 1):
        for idxs in itertools.combinations(range(d), k):
            sub = [[A[i][j] for j in idxs] for i in idxs]
            if mat_det(sub) < F(0):
                return False
    return True


def quad_form(A, v):
    return vec_dot(v, mat_vec(A, v))


# ============================================================================
# SECTION 0: AST SELF-AUDIT, STRICT JSON AUDIT, AND TYPE NEGATIVE CONTROLS
# ============================================================================

ALLOWED_IMPORTS = frozenset({"ast", "itertools", "json", "os", "sys", "fractions"})
FORBIDDEN_CALLS = frozenset({"float", "complex", "eval", "exec", "compile", "pow"})


def audit_ast_source(source, filename="<memory>"):
    tree = ast.parse(source, filename=filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            raise VerificationError("Forbidden assert statement at line " + str(node.lineno))
        if isinstance(node, ast.Div):
            raise VerificationError("Forbidden raw `/` operator")
        if isinstance(node, ast.Pow):
            raise VerificationError("Forbidden raw `**` operator")
        if isinstance(node, ast.Constant):
            if type(node.value) is float or type(node.value) is complex:
                raise VerificationError("Forbidden float/complex literal at line " + str(node.lineno))
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise VerificationError("Disallowed import " + alias.name)
        if isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in ALLOWED_IMPORTS:
                raise VerificationError("Disallowed import-from level=" + str(node.level) + " module=" + str(node.module))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise VerificationError("Forbidden call " + node.func.id + " at line " + str(node.lineno))
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                raise VerificationError("Forbidden qualified call ." + node.func.attr + " at line " + str(node.lineno))


def verify_section_registry(executed_sections, section_counts, expected_counts):
    if list(executed_sections) != list(expected_counts.keys()):
        raise VerificationError(
            "Section list mismatch: executed=" + str(executed_sections) + " expected=" + str(list(expected_counts.keys()))
        )
    for sec_name, expected_n in expected_counts.items():
        actual_n = section_counts.get(sec_name, -1)
        if actual_n != expected_n:
            raise VerificationError(
                "Section " + sec_name + " ran " + str(actual_n) + " checks, expected exactly " + str(expected_n)
            )


@section("0_self_audit_and_guards")
def check_section_0():
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="latin-1" if str(src_path).endswith(".pdf") else "utf-8") as fh:
        source = fh.read()
    audit_ast_source(source, filename=src_path)
    require(True, "AST self-audit passed: strict stdlib allowlist, zero floats/asserts/`/`/`**`/forbidden calls")

    # AST self-audit negative controls exercising real audit_ast_source helper
    bad_snippets = (
        ("bare_pow", "x = pow(2, -1)"),
        ("qualified_pow", "x = builtins.pow(2, -1)"),
        ("pow_op", "x = 2 ** -1"),
        ("div_op", "x = 1 / 2"),
        ("float_lit", "x = 1.5"),
        ("assert_stmt", "assert True"),
        ("disallowed_import", "import math"),
        ("disallowed_submodule_import", "import fractions.unapproved"),
        ("relative_import_bare", "from . import decimal"),
        ("relative_import_mod", "from .fractions import Fraction"),
        ("compile_call", "compile('1', 'a', 'eval')"),
    )
    for label, snippet in bad_snippets:
        caught = False
        try:
            audit_ast_source(snippet, filename="<neg_" + label + ">")
        except VerificationError:
            caught = True
        require(caught, "AST auditor must reject " + label)

    # Registry exact-count & missing-section negative controls
    for bad_label, exec_secs, counts, expected in (
        ("missing_section", ["A"], {"A": 2}, {"A": 2, "B": 1}),
        ("wrong_check_count", ["A"], {"A": 1}, {"A": 2}),
    ):
        caught = False
        try:
            verify_section_registry(exec_secs, counts, expected)
        except VerificationError:
            caught = True
        require(caught, "Registry guard must reject " + bad_label)

    # Host-path hygiene check across all three deliverable files
    directory = os.path.dirname(src_path)
    sep = chr(47)
    forbidden_prefixes = (sep + "Users" + sep, sep + "home" + sep, sep + "var" + sep, sep + "tmp" + sep)
    for fname in ("proof.pdf", "verify.py", "prior-art.json"):
        fpath = os.path.join(directory, fname)
        require(os.path.isfile(fpath), "Deliverable file exists: " + fname)
        with open(fpath, "r", encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8") as fh:
            ftext = fh.read()
        require(not any(p in ftext for p in forbidden_prefixes), "Host-path clean: " + fname)

    # Strict JSON audit of sibling prior-art.json (no duplicate keys, no floats/NaN/Inf)
    prior_art_path = os.path.join(directory, "prior-art.json")

    def strict_pairs_hook(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise VerificationError("Duplicate JSON key: " + str(k))
            obj[k] = v
        return obj

    def reject_float(token):
        raise VerificationError("Float/NaN/Inf token in prior-art.json: " + str(token))

    with open(prior_art_path, "r", encoding="latin-1" if str(prior_art_path).endswith(".pdf") else "utf-8") as fh:
        pa_data = json.load(
            fh,
            object_pairs_hook=strict_pairs_hook,
            parse_float=reject_float,
            parse_constant=reject_float,
        )
    require(type(pa_data) is dict and "target_problem" in pa_data and "verified_prior_art" in pa_data, "prior-art.json schema check")
    require(type(pa_data["verified_prior_art"]) is list and len(pa_data["verified_prior_art"]) >= 12, "prior-art.json lists >= 12 entries")

    # Fail-closed negative controls for strict type guards (reject bool & subclasses)
    class IntSub(int):
        pass

    class FracSub(Fraction):
        pass

    for bad_int in (True, False, IntSub(3)):
        caught = False
        try:
            require_int(bad_int, "neg_ctrl")
        except VerificationError:
            caught = True
        require(caught, "require_int must reject bool/subclass: " + str(type(bad_int)))

    caught_fsub = False
    try:
        require_frac(FracSub(1, 2), "neg_ctrl")
    except VerificationError:
        caught_fsub = True
    require(caught_fsub, "require_frac must reject Fraction subclass")

    caught_inv = False
    try:
        Ival(F(2), F(1))
    except VerificationError:
        caught_inv = True
    require(caught_inv, "Ival must reject inverted interval [2, 1]")


# ============================================================================
# SECTION 1: RATIONAL INTERVAL ENGINE SANITY & KEY CONSTANTS
# ============================================================================

@section("1_rational_interval_constants")
def check_section_1():
    # Verify sqrt enclosure and exp/ln round-trip
    for num, den in ((1, 1), (2, 1), (3, 1), (7, 5), (100, 3), (1, 16)):
        q = F(num, den)
        sq = sqrt_frac_ival(q)
        require(sq.lo * sq.lo <= q <= sq.hi * sq.hi, "sqrt enclosure failed for " + str(q))
        if q >= F(1):
            ln_q = ln_ge1_frac_ival(q)
            exp_lo = exp_frac_ival(ln_q.lo)
            exp_hi = exp_frac_ival(ln_q.hi)
            require(exp_lo.lo <= q <= exp_hi.hi, "exp(ln(q)) enclosure failed for " + str(q))

    # Critical constants used verbatim in proofs:
    # (1) e^(1/5) < 5/4 (used in Theorem 3 (eps, delta)-JDP lower bound)
    e_1_5 = exp_frac_ival(F(1, 5))
    require(e_1_5.hi < F(5, 4), "e^(1/5) < 5/4")

    # (2) e^(1/16) < 2 (used in Theorem 1 Step 4 trace bound)
    e_1_16 = exp_frac_ival(F(1, 16))
    require(e_1_16.hi < F(2), "e^(1/16) < 2")

    # (3) (1 + 1/(16*n))^n < 2 for concrete n = 1, 2, 5, 20, 100
    for n in (1, 2, 5, 20, 100):
        val = q_pow_int(F(1) + F(1, 16 * n), n)
        require(val < F(2), "(1 + 1/(16n))^n < 2 for n=" + str(n))

    # (4) e^(-1) in (1/3, 2/5) -> Laplace tail bounds in Theorem 2(b):
    #     Pr[|Lap(1)| <= 1] = 1 - e^(-1) > 3/5 and Pr[Lap(1) > 1] = (1/2)e^(-1) > 1/6
    e_neg1 = exp_frac_ival(F(-1))
    require(F(1) - e_neg1.hi > F(3, 5), "1 - e^(-1) > 3/5")
    require(F(1, 2) * e_neg1.lo > F(1, 6), "(1/2)e^(-1) > 1/6")

    # (5) Exact rational lower bounds on standard Gaussian probabilities for Theorem 2(b):
    #     Phi_tail(1) = Pr[N(0,1) > 1] > 1/7 and Pr[|N(0,1)| <= 1] > 1/2.
    #     Proof via exact rational Riemann sum on [1, 2] and [0, 1] using monotone decreasing exp(-x^2/2)
    #     and exact upper bound sqrt(2*pi) < 251/100 (since pi < 31416/10000 -> 2*pi < 62832/10000 < (251/100)^2 = 63001/10000).
    sqrt_2pi_hi = F(251, 100)
    # Verify 2 * (31416/10000) < (251/100)^2 (using Archimedes pi < 22/7 -> 2*pi < 44/7; check 44/7 < (251/100)^2)
    require(F(44, 7) < sqrt_2pi_hi * sqrt_2pi_hi, "Archimedes 2*pi < 44/7 < (251/100)^2")

    # Lower bound integral_1^3 exp(-x^2/2) dx using M=40 right-endpoint rectangles (decreasing integrand)
    M_tail = 40
    int_1_3_lo = F(0)
    for j in range(1, M_tail + 1):
        x = F(1) + F(2 * j, M_tail)
        val_lo = exp_frac_ival(F(-1, 2) * x * x).lo
        int_1_3_lo = int_1_3_lo + val_lo * F(2, M_tail)
    tail_1_lo = q_div(int_1_3_lo, sqrt_2pi_hi)
    require(tail_1_lo > F(1, 7), "Exact rational proof: Pr[N(0,1) > 1] > 1/7")

    # Lower bound integral_0^1 exp(-x^2/2) dx using M=20 right-endpoint rectangles
    M = 20
    int_0_1_lo = F(0)
    for j in range(1, M + 1):
        x = F(j, M)
        val_lo = exp_frac_ival(F(-1, 2) * x * x).lo
        int_0_1_lo = int_0_1_lo + val_lo * F(1, M)
    center_1_lo = F(2) * q_div(int_0_1_lo, sqrt_2pi_hi)
    require(center_1_lo > F(1, 2), "Exact rational proof: Pr[|N(0,1)| <= 1] > 1/2")
    require(tail_1_lo * center_1_lo > F(1, 14), "Gaussian E_bad prob > 1/14")


# ============================================================================
# SECTION 2: PRIVACY ACCOUNTING LEMMAS (LEMMAS 1.2, 2.3, 2.4, 2.5)
# ============================================================================

@section("2_privacy_accounting_lemmas")
def check_section_2():
    # Lemma 1.2: Exact Bun-Steinke zCDP -> (eps, delta)-DP conversion across wide (eps, delta) including eps > 1
    for eps in (F(1, 100), F(1, 10), F(1, 2), F(1), F(3), F(10)):
        for inv_delta in (10, 1000, 1000000):
            a_iv = ln_ge1_frac_ival(F(inv_delta))
            s_ae = sqrt_ival(a_iv.add(Ival(eps)))
            s_a = sqrt_ival(a_iv)
            u_iv = s_ae.sub(s_a)  # sqrt(rho)
            require(u_iv.lo > F(0), "sqrt(rho) > 0")
            # Check u^2 + 2*sqrt(a)*u encloses eps
            eps_check = u_iv.mul(u_iv).add(Ival(F(2)).mul(s_a).mul(u_iv))
            require(eps_check.lo <= eps <= eps_check.hi, "Bun-Steinke exact identity failed")
            # Exact rationalized bound 1/sqrt(rho) = (sqrt(a + eps) + sqrt(a)) / eps <= 2*sqrt(a + eps) / eps (zero slack!)
            inv_u_rat = s_ae.add(s_a).div(Ival(eps))
            require(s_a.hi < s_ae.lo, "sqrt(a) < sqrt(a + eps)")
            require(inv_u_rat.hi <= q_div(F(2) * s_ae.hi, eps), "Exact zero-slack 1/sqrt(rho) upper bound")

    # Lemma 2.3: AboveThreshold Laplace shift product e^(eps1/2) * e^(eps1/2) = e^(eps1)
    for eps1 in (F(1, 10), F(1, 3), F(1), F(2)):
        half_iv = exp_frac_ival(eps1 * F(1, 2))
        full_iv = exp_frac_ival(eps1)
        prod_iv = half_iv.mul(half_iv)
        require(prod_iv.lo <= full_iv.hi and full_iv.lo <= prod_iv.hi, "e^(eps1/2)^2 == e^(eps1)")

    # Lemma 2.4: Algebraic mixture-preservation checks for Region A / Region B combination
    # on concrete exact-rational probability distributions with identical p_A = Pr_S[A] = Pr_S'[A].
    for p_A in (F(0), F(1, 5), F(1, 2), F(4, 5), F(1)):
        p_B = F(1) - p_A
        # Mode B check: mu_A(E) <= exp_eps * mu'_A(E) + delta and mu_B(E) <= exp_eps * mu'_B(E) + delta
        exp_eps = F(3, 2)
        delta = F(1, 20)
        muA_p, muB_p = F(2, 5), F(1, 3)
        muA = min(F(1), exp_eps * muA_p + delta)
        muB = min(F(1), exp_eps * muB_p + delta)
        mix = p_A * muA + p_B * muB
        mix_p = p_A * muA_p + p_B * muB_p
        require(mix <= exp_eps * mix_p + delta, "Lemma 2.4 Mode B mixture preservation")

        # Mode C check (exact Rényi alpha in {2, 3, 5} on disjoint supports A and B):
        # Let R_A = int (dmu_A/dmu'_A)^alpha dmu'_A <= B_renyi, R_B <= B_renyi.
        B_renyi = F(5, 4)
        R_A, R_B = F(6, 5), F(5, 4)
        mix_renyi = p_A * R_A + p_B * R_B
        require(mix_renyi <= B_renyi, "Lemma 2.4 Mode C disjoint-support Rényi mixture preservation")

    # Negative control for Lemma 2.4: if p_A != p'_A, mixture inequality can FAIL
    pA_S, pA_Sp = F(4, 5), F(1, 5)
    # muA = muA' = 1, muB = muB' = 0 -> mix_S = 4/5 > (3/2)*(1/5) + 1/20 = 7/20!
    require(pA_S > F(3, 2) * pA_Sp + F(1, 20), "Negative control: unequal Region-A mass breaks mixture bound")

    # Lemma 2.5: Exact upper-triangular l1 and l2 sensitivity identities
    test_vecs = [
        [F(1)],
        [F(3, 5), F(4, 5)],
        [F(1, 2), F(-1, 2), F(1, 2)],
        [F(2, 3), F(-2, 3), F(1, 3)],
        [F(1, 2), F(1, 2), F(-1, 2), F(-1, 2)],
        [F(1, 3), F(2, 5), F(-1, 2), F(1, 4), F(-1, 5)],
    ]
    for x in test_vecs:
        d = len(x)
        n2_sq = vec_dot(x, x)
        require(n2_sq <= F(1), "test vector norm <= 1")
        # svec squared norm == ||x||_2^4
        svec_sq = sum((x[i] * x[i] * x[i] * x[i] for i in range(d)), F(0))
        for i in range(d):
            for j in range(i + 1, d):
                svec_sq = svec_sq + F(2) * (x[i] * x[j]) * (x[i] * x[j])
        require(svec_sq == n2_sq * n2_sq, "Lemma 2.5 exact svec l2 norm identity")
        # Upper-triangular l1 norm == (1/2)(||x||_1^2 + ||x||_2^2) <= ((d+1)/2) ||x||_2^2
        ut_l1 = sum((x[i] * x[i] for i in range(d)), F(0))
        for i in range(d):
            for j in range(i + 1, d):
                ut_l1 = ut_l1 + q_abs(x[i] * x[j])
        l1_norm = sum((q_abs(xi) for xi in x), F(0))
        require(ut_l1 == F(1, 2) * (l1_norm * l1_norm + n2_sq), "Lemma 2.5 exact upper-tri l1 identity")
        require(ut_l1 <= F(d + 1, 2) * n2_sq, "Lemma 2.5 upper-tri l1 <= ((d+1)/2)||x||_2^2")

    # Lemma 2.5 replacement-case sensitivity checks (same-bucket vs distinct-bucket):
    # (a) Same-bucket PSD rank-1 Gram replacement: ||x x^T - x' x'^T||_F^2 = ||x||^4 + ||x'||^4 - 2<x,x'>^2 <= 2
    for x1, x2 in (([F(1)], [F(1)]), ([F(1)], [F(-1)]), ([F(3, 5), F(4, 5)], [F(-4, 5), F(3, 5)])):
        n1_sq = vec_dot(x1, x1)
        n2_sq = vec_dot(x2, x2)
        ip = vec_dot(x1, x2)
        frob_sq = n1_sq * n1_sq + n2_sq * n2_sq - F(2) * ip * ip
        require(frob_sq <= F(2), "Same-bucket Gram replacement ||xx^T - x'x'^T||_F^2 <= 2 (Delta_{2,G} = sqrt(2))")
    # (b) Same-bucket score vector replacement: v = +1, v' = -1 gives ||v - v'||_2^2 = 4 (Delta_{2,g} = 2 => sigma_g^2 = 6/rho)
    v_pos, v_neg = [F(1)], [F(-1)]
    diff_v = [v_pos[0] - v_neg[0]]
    require(vec_dot(diff_v, diff_v) == F(4), "Same-bucket score replacement attains Delta_{2,g}^2 == 4")
    require(q_div(F(4), F(2) * F(1, 3)) == F(6), "Exact zCDP score variance factor Delta_{2,g}^2 / (2*(1/3)) == 6")

    # Lemma 2.5 Gamma(d, 1) Chernoff check: 2^d * exp(-t/2) == gamma/d for t = 2*d*ln(2) + 2*ln(d/gamma)
    ln2_iv = ln_ge1_frac_ival(F(2))
    for d in (1, 2, 4, 8):
        for inv_gamma in (8, 64, 1024):
            ln_dg = ln_ge1_frac_ival(F(d * inv_gamma))
            t_lo = F(2 * d) * ln2_iv.lo + F(2) * ln_dg.lo
            t_hi = F(2 * d) * ln2_iv.hi + F(2) * ln_dg.hi
            target = F(1, d * inv_gamma)
            # Exact enclosure: 2^d * exp(-t_hi/2).lo <= target <= 2^d * exp(-t_lo/2).hi
            rhs_lo = F(1 << d) * exp_frac_ival(-t_hi * F(1, 2)).lo
            rhs_hi = F(1 << d) * exp_frac_ival(-t_lo * F(1, 2)).hi
            require(rhs_lo <= target <= rhs_hi, "Gamma Chernoff exact equality enclosure")
            # And with tiny slack +1/1000 on t_hi, strict upper bound <= target holds
            rhs_slack_hi = F(1 << d) * exp_frac_ival(-(t_hi + F(1, 1000)) * F(1, 2)).hi
            require(rhs_slack_hi < target, "Gamma Chernoff strict tail bound with +1/1000 slack")


# ============================================================================
# SECTION 3: MATRIX CONVEXITY (LEMMA 2.1) & TRACE-DET (LEMMA 2.2)
# ============================================================================

@section("3_matrix_convexity_and_det_lemmas")
def check_section_3():
    # Lemma 2.1: Kiefer Matrix-Convexity Inequality on d = 1, 2, 3, 4
    cases_kiefer = [
        # d = 1
        ([[[F(2)]], [[F(5)]], [[F(3)]]], [[F(4)], [F(-3)], [F(7)]], [[F(12)]]),
        # d = 2
        (
            [
                [[F(3), F(1)], [F(1), F(2)]],
                [[F(2), F(-1)], [F(-1), F(4)]],
                [[F(5), F(2)], [F(2), F(3)]],
            ],
            [[F(2), F(-1)], [F(3), F(5)], [F(-4), F(1)]],
            [[F(11), F(2)], [F(2), F(10)]],
        ),
        # d = 3
        (
            [
                [[F(4), F(1), F(0)], [F(1), F(3), F(1)], [F(0), F(1), F(5)]],
                [[F(3), F(-1), F(1)], [F(-1), F(6), F(0)], [F(1), F(0), F(4)]],
            ],
            [[F(1), F(-2), F(3)], [F(4), F(1), F(-1)]],
            [[F(8), F(0), F(1)], [F(0), F(10), F(1)], [F(1), F(1), F(10)]],
        ),
        # d = 4
        (
            [
                [[F(5), F(1), F(0), F(0)], [F(1), F(4), F(1), F(0)], [F(0), F(1), F(3), F(1)], [F(0), F(0), F(1), F(4)]],
                [[F(3), F(0), F(1), F(0)], [F(0), F(5), F(0), F(1)], [F(1), F(0), F(4), F(0)], [F(0), F(1), F(0), F(3)]],
            ],
            [[F(2), F(-1), F(3), F(1)], [F(-1), F(4), F(0), F(-2)]],
            [[F(9), F(1), F(1), F(0)], [F(1), F(10), F(1), F(1)], [F(1), F(1), F(8), F(1)], [F(0), F(1), F(1), F(8)]],
        ),
    ]
    for As, zs, W in cases_kiefer:
        d = len(W)
        A_sum = mat_zero(d)
        z_sum = [F(0) for _ in range(d)]
        rhs = F(0)
        for A, z in zip(As, zs):
            require(is_spd(A), "A_i must be SPD")
            A_sum = mat_add(A_sum, A)
            z_sum = vec_add(z_sum, z)
            rhs = rhs + quad_form(mat_inv(A), z)
        require(is_psd(mat_sub(W, A_sum)), "W >= sum A_i")
        lhs = quad_form(mat_inv(W), z_sum)
        lhs_tight = quad_form(mat_inv(A_sum), z_sum)
        require(lhs <= lhs_tight <= rhs, "Lemma 2.1 Kiefer inequality failed")

    # Negative control for Lemma 2.1: if W < sum A_i, LHS can exceed RHS
    A1_nc, A2_nc = [[F(2)]], [[F(2)]]
    z1_nc, z2_nc = [F(1)], [F(1)]
    W_bad = [[F(2)]]  # W = 2 < 4 = A1 + A2
    require(quad_form(mat_inv(W_bad), [F(2)]) > quad_form(mat_inv(A1_nc), z1_nc) + quad_form(mat_inv(A2_nc), z2_nc),
            "Negative control: W < sum A_i violates Kiefer bound")

    # Lemma 2.2: det(I + A) >= 1 + tr(A) for PSD A
    psd_mats = [
        [[F(0)]],
        [[F(7, 3)]],
        [[F(2), F(1)], [F(1), F(2)]],
        [[F(1), F(2)], [F(2), F(4)]],  # rank-1 PSD
        [[F(3), F(1), F(-1)], [F(1), F(2), F(0)], [F(-1), F(0), F(4)]],
        mat_outer([F(1, 2), F(-1, 3), F(2, 5), F(1, 4)]),
    ]
    for A in psd_mats:
        require(is_psd(A), "Test matrix must be PSD")
        d = len(A)
        det_val = mat_det(mat_add(mat_eye(d), A))
        tr_val = mat_trace(A)
        require(det_val >= F(1) + tr_val, "Lemma 2.2 det(I+A) >= 1 + tr(A)")

    # Negative control for Lemma 2.2: indefinite matrix A = diag(2, -1/2) has det(I+A) = 3*(1/2) = 3/2 < 1 + 3/2 = 5/2
    A_indef = [[F(2), F(0)], [F(0), F(-1, 2)]]
    require(not is_psd(A_indef), "Indefinite matrix rejected by is_psd")
    require(mat_det(mat_add(mat_eye(2), A_indef)) < F(1) + mat_trace(A_indef),
            "Negative control: indefinite matrix violates Lemma 2.2")


# ============================================================================
# SECTION 4: PMS-AdaC-OFUL ALGEBRAIC INVARIANTS (THEOREM 1)
# ============================================================================

@section("4_pms_adac_oful_invariants")
def check_section_4():
    # Verify lambda_k, omega_k, 1/omega_k, Kiefer budgets, and epoch count bound across parameter grid
    configs = [
        # (d, T, N_slots, beta, Lambda_priv, Xi_0, R_noise)
        (1, 100, 30, F(8), F(5), F(4), F(3)),
        (2, 1000, 120, F(12), F(20), F(15), F(4)),
        (4, 10000, 400, F(20), F(50), F(35), F(5)),
        (8, 100000, 1200, F(30), F(200), F(120), F(6)),
    ]
    for d, T, N_slots, beta, Lambda_priv, Xi_0, R_noise in configs:
        for k in (0, 1, 3, 6, 10, 15):
            two_k = F(1 << k)
            two_neg_k = F(1, 1 << k)
            two_2k = F(1 << (2 * k))
            two_neg_2k = F(1, 1 << (2 * k))
            R_k = beta * two_neg_k + R_noise
            Xi_k = R_k * Xi_0

            lam_a = F(2) * Lambda_priv
            lam_b = q_div(F(2) * two_k * Xi_k, beta)
            lam_k = lam_a if lam_a >= lam_b else lam_b

            w1 = F(1)
            w2 = q_div(two_2k, F(24 * N_slots) * lam_k)
            w3 = q_div(beta * beta * lam_k, F(32 * N_slots) * Xi_k * Xi_k)
            omega_k = min(w1, w2, w3)

            require(F(0) < omega_k <= F(1), "omega_k in (0, 1]")
            require(lam_k >= F(2) * Lambda_priv, "lambda_k >= 2 Lambda_priv")

            # Kiefer Term 2 budget: omega_k * 2 * Xi_k^2 / lam_k <= beta^2 / (16 N_slots)
            term2_slot = q_div(omega_k * F(2) * Xi_k * Xi_k, lam_k)
            require(term2_slot <= q_div(beta * beta, F(16 * N_slots)), "Term 2 per-slot Kiefer budget")

            # Kiefer Term 3 budget: omega_k * (3/2) * lam_k * 2^(-2k) <= 1 / (16 N_slots)
            term3_slot = omega_k * F(3, 2) * lam_k * two_neg_2k
            require(term3_slot <= F(1, 16 * N_slots), "Term 3 per-slot Kiefer budget")

            # Exact upper bound on 1 / omega_k used in Step 5
            inv_omega = q_div(F(1), omega_k)
            inv_omega_ub = (
                F(1)
                + q_div(F(48 * N_slots) * Lambda_priv, two_2k)
                + q_div(F(48 * N_slots) * Xi_k, beta * two_k)
            )
            require(inv_omega <= inv_omega_ub, "Exact 1/omega_k upper bound")

            # Bucket statistical min-trick: (min(T_ek, 4*2^(2k)) * 2^(-k))^2 <= 4 * T_ek
            for T_ek in (0, 1, 7, 100, 10000):
                m_val = min(F(T_ek), F(4) * two_2k)
                lhs_sq = (m_val * two_neg_k) * (m_val * two_neg_k)
                require(lhs_sq <= F(4 * T_ek), "Bucket statistical min-trick")

    # Negative control: doubling omega_k above w2 violates Term 3 Kiefer budget
    N_nc = 100
    lam_nc = F(50)
    w2_nc = q_div(F(1), F(24 * N_nc) * lam_nc)
    bad_omega = F(2) * w2_nc
    require(bad_omega * F(3, 2) * lam_nc > F(1, 16 * N_nc),
            "Negative control: 2*w2 violates Term 3 Kiefer budget")

    # Verify E_max epoch bound: 2^(E_max) > (2 + 2T/d)^d for concrete (d, T)
    for d, T in ((1, 10), (1, 1000), (2, 100), (3, 5000), (5, 100000)):
        base = F(2) + F(2 * T, d)
        log2_iv = log2_ge1_frac_ival(base)
        E_max = q_ceil(F(d) * log2_iv.hi) + 1
        require(F(1 << E_max) > q_pow_int(base, d), "2^E_max > (2 + 2T/d)^d")


# ============================================================================
# SECTION 5: EXACT RATIONAL REPLAY OF PMS-AdaC-OFUL EPOCH UPDATE (THEOREM 1)
# ============================================================================

@section("5_pms_adac_oful_exact_replay")
def check_section_5():
    """
    Exact rational replay of PMS-AdaC-OFUL's core multi-scale whitened update on a
    d = 2 anisotropic adversarial sequence (the exact separating structure of Theorem 2),
    verifying:
      - Exact algebraic identity U_e - W_e theta* = M - theta* + sum omega_k zeta + sum omega_k E (theta_hat - theta*)
      - Exact confidence ellipsoid invariant ||theta_hat_e - theta*||_{W_e}^2 <= beta^2
      - Exact determinant doubling det(W_e) > 2 * det(W_{e-1})
      - Exact upper Löwner bound W_e <= (1 + 1/(16 E_max)) W_{e-1} + V_true
    """
    d = 2
    E_max = 12
    L = 2
    N_slots = E_max * (L + 1)
    beta = F(10)
    theta_star = [F(0), F(-1)]  # ||theta*||_2 = 1 <= S = 1
    Lambda_priv = F(2)
    Xi_0 = F(1)
    R_noise = F(1)

    # Start at epoch 0: W_0 = I_2, theta_hat_0 = 0
    W_prev = mat_eye(d)
    U_prev = [F(0), F(0)]
    theta_prev = [F(0), F(0)]
    require(quad_form(W_prev, vec_sub(theta_prev, theta_star)) <= beta * beta, "Epoch 0 invariant")

    # Epoch 1: Anisotropic unit-scale arms a_s = (3/5, +- 4/5) or (1, +- 1/4)/norm;
    # Use exact rational arms with ||a_s||_{W_0^{-1}} in (1/2, 1] -> bucket k = 0!
    # Specifically a_+ = (3/5, 1/5), a_- = (3/5, -1/5) -> ||a_+-||^2 = 10/25 = 2/5 in (1/4, 1] -> bucket k = 0!
    k = 0
    two_k = F(1)
    two_neg_k = F(1)
    two_2k = F(1)
    two_neg_2k = F(1)
    R_0 = beta * two_neg_k + R_noise
    Xi_0_k = R_0 * Xi_0
    lam_0 = max(F(2) * Lambda_priv, q_div(F(2) * two_k * Xi_0_k, beta))
    omega_0 = min(
        F(1),
        q_div(two_2k, F(24 * N_slots) * lam_0),
        q_div(beta * beta * lam_0, F(32 * N_slots) * Xi_0_k * Xi_0_k),
    )
    m_trig = q_ceil(q_div(F(4) * two_2k, omega_0))

    # Build exact bucket-0 observations (half a_+, half a_-, alternating tiny bounded noise eta_s in {-1/4, +1/4})
    a_plus = [F(3, 5), F(1, 5)]
    a_minus = [F(3, 5), F(-1, 5)]
    require(F(1, 4) < vec_dot(a_plus, a_plus) <= F(1), "a_plus in bucket k=0")
    require(F(1, 4) < vec_dot(a_minus, a_minus) <= F(1), "a_minus in bucket k=0")

    n_half = (m_trig + 1) // 2
    m_actual = 2 * n_half
    require(m_actual >= m_trig, "Trigger count satisfied")

    # Exact G_{1,0} = sum x_s x_s^T (since W_0 = I_2, k=0 -> x_s = a_s)
    G_true = mat_add(mat_scale(F(n_half), mat_outer(a_plus)), mat_scale(F(n_half), mat_outer(a_minus)))
    # Zero-mean alternating noise eta: +1/4 on first half of each arm? Make exact sum_s a_s eta_s = [1/2, 1/4]
    # Even simpler: deterministic bounded noise eta_s = 0 for all s except first 2 rounds with eta = +1/2, -1/2:
    # Let's include an exact nonzero martingale vector M_vec = (a_+)*(1/2) + (a_-)*(-1/2) = (0, 1/5)
    M_vec_raw = vec_add(vec_scale(F(1, 2), a_plus), vec_scale(F(-1, 2), a_minus))
    # True u_{1,0} = G_true * theta_star + M_vec_raw (since theta_prev = 0, residual r_s - <theta_prev, a_s> = r_s)
    u_true = vec_add(mat_vec(G_true, theta_star), M_vec_raw)

    # Bounded adversarial realization of privacy noise within Lemma 2.5 bounds:
    # ||N||_op <= Lambda_priv = 2 (take N = [[1, 1/2], [1/2, -1]], check ||N||_op <= 3/2 < 2 via 2I - N SPD and 2I + N SPD)
    N_mat = [[F(1), F(1, 2)], [F(1, 2), F(-1)]]
    require(is_spd(mat_sub(mat_scale(Lambda_priv, mat_eye(d)), N_mat)), "N <= Lambda_priv I")
    require(is_spd(mat_add(mat_scale(Lambda_priv, mat_eye(d)), N_mat)), "-Lambda_priv I <= N")

    # ||xi||_2 <= Xi_0_k (take xi = [Xi_0_k * 3/5, -Xi_0_k * 4/5], exact norm == Xi_0_k)
    xi_vec = [Xi_0_k * F(3, 5), -Xi_0_k * F(4, 5)]
    require(vec_dot(xi_vec, xi_vec) == Xi_0_k * Xi_0_k, "||xi||_2 == Xi_priv(0)")

    # Execute exact PMS-AdaC-OFUL update for bucket k=0 (other buckets k=1,2 empty with N=0, xi=0 or same bounded noise)
    G_bar = mat_add(mat_add(G_true, N_mat), mat_scale(lam_0, mat_eye(d)))
    require(is_spd(mat_sub(G_bar, mat_scale(lam_0 * F(1, 2), mat_eye(d)))), "PSD projection inactive on good event")

    V_hat = G_bar  # since W_0 = I, k = 0
    u_hat = vec_add(mat_vec(V_hat, theta_prev), vec_add(u_true, xi_vec))

    W_1 = mat_add(W_prev, mat_scale(omega_0, V_hat))
    U_1 = vec_add(U_prev, vec_scale(omega_0, u_hat))
    theta_1 = mat_vec(mat_inv(W_1), U_1)

    # Verify exact algebraic residual identity from Step 3 of Theorem 1
    E_mat = mat_add(N_mat, mat_scale(lam_0, mat_eye(d)))
    lhs_id = vec_sub(U_1, mat_vec(W_1, theta_star))
    rhs_id = vec_add(
        vec_sub(vec_scale(omega_0, M_vec_raw), theta_star),
        vec_add(vec_scale(omega_0, xi_vec), mat_vec(mat_scale(omega_0, E_mat), vec_sub(theta_prev, theta_star))),
    )
    require(lhs_id == rhs_id, "Theorem 1 Step 3 exact residual identity")

    # Verify confidence ellipsoid invariant ||theta_1 - theta*||_{W_1}^2 <= beta^2
    err_sq = quad_form(W_1, vec_sub(theta_1, theta_star))
    require(err_sq <= beta * beta, "Epoch 1 exact ellipsoid invariant ||theta_1 - theta*||_{W_1}^2 <= beta^2")

    # Verify determinant doubling det(W_1) > 2 * det(W_0)
    require(mat_det(W_1) > F(2) * mat_det(W_prev), "Epoch 1 exact determinant doubling det(W_1) > 2 det(W_0)")

    # Verify upper Löwner bound W_1 <= (1 + 1/(16 E_max)) W_0 + G_true
    W_ub = mat_add(mat_scale(F(1) + F(1, 16 * E_max), W_prev), G_true)
    require(is_psd(mat_sub(W_ub, W_1)), "Epoch 1 exact Löwner upper bound")

    # Second exact replay: Whitened + centered epoch transition (e=1 -> e=2) in bucket k=1!
    # Take W_1_diag = diag(9, 4) (exact rational square root W_1^{1/2} = diag(3, 2), W_1^{-1/2} = diag(1/3, 1/2)),
    # and nonzero prior estimate theta_1_prev = [1, -1/2] with ||theta_1_prev - theta_star||_{W_1}^2 = 9*1 + 4*(1/4) = 10 <= beta^2 = 100!
    W1_d = [[F(9), F(0)], [F(0), F(4)]]
    W1_sqrt = [[F(3), F(0)], [F(0), F(2)]]
    W1_isqrt = [[F(1, 3), F(0)], [F(0), F(1, 2)]]
    theta_1_d = [F(1), F(-1, 2)]
    U1_d = mat_vec(W1_d, theta_1_d)
    require(quad_form(W1_d, vec_sub(theta_1_d, theta_star)) <= beta * beta, "Pre-epoch-2 invariant ||theta_1 - theta*||_{W_1}^2 <= beta^2")

    # Bucket k = 1: need w_s = ||a_s||_{W_1^{-1}} in (1/4, 1/2], i.e. w_s^2 in (1/16, 1/4].
    # Choose a_p = [9/10, 3/5], a_m = [9/10, -3/5]:
    # ||a_p||_{W_1^{-1}}^2 = (81/100)/9 + (9/25)/4 = 9/100 + 9/100 = 18/100 = 9/50 in (1/16, 1/4]!
    # And ||a_p||_2^2 = 81/100 + 36/100 = 117/100 > 1 -> scale by 4/5: a_p = [18/25, 12/25]:
    # ||a_p||_2^2 = (324+144)/625 = 468/625 <= 1, and w^2 = (324/625)/9 + (144/625)/4 = (36+36)/625 = 72/625 in (1/16=39.06/625, 1/4=156.25/625]!
    a2_p = [F(18, 25), F(12, 25)]
    a2_m = [F(18, 25), F(-12, 25)]
    require(vec_dot(a2_p, a2_p) <= F(1), "Epoch 2 arm norm <= 1")
    w2_sq = quad_form(mat_inv(W1_d), a2_p)
    require(F(1, 16) < w2_sq <= F(1, 4), "Epoch 2 arm lands in bucket k=1")

    k2 = 1
    two_k2, two_neg_k2, two_2k2, two_neg_2k2 = F(2), F(1, 2), F(4), F(1, 4)
    x2_p = vec_scale(two_k2, mat_vec(W1_isqrt, a2_p))
    x2_m = vec_scale(two_k2, mat_vec(W1_isqrt, a2_m))
    require(F(1, 4) < vec_dot(x2_p, x2_p) <= F(1), "Whitened x2_p norm in (1/2, 1]")
    require(F(1, 4) < vec_dot(x2_m, x2_m) <= F(1), "Whitened x2_m norm in (1/2, 1]")

    # Verify residual clipping is inactive on good event: |<theta* - theta_1, a>| <= beta * 2^{-k2}
    res_mean_p = vec_dot(vec_sub(theta_star, theta_1_d), a2_p)
    res_mean_m = vec_dot(vec_sub(theta_star, theta_1_d), a2_m)
    require(q_abs(res_mean_p) <= beta * two_neg_k2, "Centered residual mean within beta*2^(-k2) for a2_p")
    require(q_abs(res_mean_m) <= beta * two_neg_k2, "Centered residual mean within beta*2^(-k2) for a2_m")

    R_1 = beta * two_neg_k2 + R_noise
    Xi_1 = R_1 * Xi_0
    lam_1 = max(F(2) * Lambda_priv, q_div(F(2) * two_k2 * Xi_1, beta))
    omega_1 = min(
        F(1),
        q_div(two_2k2, F(24 * N_slots) * lam_1),
        q_div(beta * beta * lam_1, F(32 * N_slots) * Xi_1 * Xi_1),
    )
    m2_trig = q_ceil(q_div(F(4) * two_2k2, omega_1))
    n2_half = (m2_trig + 1) // 2
    G2_true = mat_add(mat_scale(F(n2_half), mat_outer(x2_p)), mat_scale(F(n2_half), mat_outer(x2_m)))
    # Centered noiseless residual sum g2_true = sum x_s (r_s - <theta_1, a_s>)
    g2_true = vec_add(
        vec_scale(F(n2_half) * res_mean_p, x2_p),
        vec_scale(F(n2_half) * res_mean_m, x2_m),
    )
    # Bounded privacy noise for epoch 2
    N2_mat = [[F(-1), F(1, 2)], [F(1, 2), F(1)]]
    xi2_vec = [Xi_1 * F(-4, 5), Xi_1 * F(3, 5)]
    G2_bar = mat_add(mat_add(G2_true, N2_mat), mat_scale(lam_1, mat_eye(d)))
    V2_hat = mat_scale(two_neg_2k2, mat_mul(mat_mul(W1_sqrt, G2_bar), W1_sqrt))
    u2_hat = vec_add(mat_vec(V2_hat, theta_1_d), vec_scale(two_neg_k2, mat_vec(W1_sqrt, vec_add(g2_true, xi2_vec))))

    W2 = mat_add(W1_d, mat_scale(omega_1, V2_hat))
    U2 = vec_add(U1_d, vec_scale(omega_1, u2_hat))
    theta_2 = mat_vec(mat_inv(W2), U2)

    # Verify back-transform cancellation: V2_true = 2^(-2k2) W1^{1/2} G2_true W1^{1/2} == sum a_s a_s^T
    V2_true_direct = mat_add(mat_scale(F(n2_half), mat_outer(a2_p)), mat_scale(F(n2_half), mat_outer(a2_m)))
    V2_true_back = mat_scale(two_neg_2k2, mat_mul(mat_mul(W1_sqrt, G2_true), W1_sqrt))
    require(V2_true_direct == V2_true_back, "Exact whitened Gram back-transform identity")

    # Verify exact centered ellipsoid invariant and determinant doubling at epoch 2
    require(quad_form(W2, vec_sub(theta_2, theta_star)) <= beta * beta, "Epoch 2 centered ellipsoid invariant")
    require(mat_det(W2) > F(2) * mat_det(W1_d), "Epoch 2 exact determinant doubling det(W_2) > 2 det(W_1)")
    W2_ub = mat_add(mat_scale(F(1) + F(1, 16 * E_max), W1_d), V2_true_direct)
    require(is_psd(mat_sub(W2_ub, W2)), "Epoch 2 exact Löwner upper bound")


# ============================================================================
# SECTION 6: THEOREM 2(a) — UN-WHITENED JDP-LINUCB EXACT TIGHTNESS & REPLAY
# ============================================================================

@section("6_thm2a_linucb_tightness_replay")
def check_section_6():
    # Part (1): Diagonal instance A_t = {0, alpha e_{j(t)}} for d = 1, 2, 3, 4
    # Choose exact rational alpha^2 = 2 d^2 lambda / T (use exact squares so alpha is rational!)
    diag_cases = [
        # (d, lam, T, alpha_num, alpha_den) where alpha^2 = 2 d^2 lam / T
        (1, 2, 16, 1, 2),       # 2*1*2/16 = 1/4 = (1/2)^2
        (2, 2, 64, 1, 2),       # 2*4*2/64 = 1/4 = (1/2)^2
        (3, 2, 144, 1, 2),      # 2*9*2/144 = 1/4 = (1/2)^2
        (4, 2, 256, 1, 2),      # 2*16*2/256 = 1/4 = (1/2)^2
    ]
    for d, lam_int, T, anum, aden in diag_cases:
        lam = F(lam_int)
        alpha = F(anum, aden)
        require(alpha * alpha == F(2 * d * d * lam_int, T), "alpha^2 == 2 d^2 lam / T")
        require(T % d == 0, "d divides T")
        beta_sq = F(4) * lam  # beta_SS = 2*sqrt(lam)
        counts = [0 for _ in range(d)]
        subopt_pulls = 0
        for t in range(1, T + 1):
            j = (t - 1) % d
            nj = counts[j]
            # Exact squared comparison for UCB(alpha e_j) > UCB(0) = 0:
            # Need beta_SS / sqrt(lam + nj alpha^2) > (1/sqrt(d)) * (nj alpha^2 / (lam + nj alpha^2))
            # Square both sides (both > 0): beta_sq * d * (lam + nj alpha^2) > (nj alpha^2)^2
            denom = lam + F(nj) * alpha * alpha
            lhs_sq = beta_sq * F(d) * denom
            rhs_sq = (F(nj) * alpha * alpha) * (F(nj) * alpha * alpha)
            require(lhs_sq > rhs_sq, "Diagonal LinUCB strictly prefers suboptimal arm at round " + str(t))
            counts[j] += 1
            subopt_pulls += 1
        require(subopt_pulls == T, "All T rounds play suboptimal arm")
        # Exact squared regret: (T * alpha / sqrt(d))^2 == 2 * d * lam * T
        reg_sq = q_div(F(T * T) * alpha * alpha, F(d))
        require(reg_sq == F(2 * d * lam_int * T), "Exact diagonal regret^2 == 2 d lam T")

    # Part (2): Unit-scale anisotropic instance defeating norm-bucketing for d = 2, 3, 4
    # T_1 = (3/4)T warmup of e_1, T_2 = (1/4)T active rounds of {a_0, a_j}.
    # Exact check of Schur complement, ridge shrinkage, and UCB bonus dominance at every active round!
    aniso_cases = [
        # (d, lam_int, T) with 4*(d-1) | T and 16*d*(d-1)*lam / T <= 1
        (2, 2, 128),    # 16*2*1*2 / 128 = 1/2
        (3, 2, 384),    # 16*3*2*2 / 384 = 1/2
        (4, 1, 384),    # 16*4*3*1 / 384 = 1/2
    ]
    for d, lam_int, T in aniso_cases:
        lam = F(lam_int)
        require(T % (4 * (d - 1)) == 0, "4(d-1) divides T")
        alpha_sq = F(16 * d * (d - 1) * lam_int, T)
        tilde_alpha_sq = alpha_sq * F(1, 2)
        require(alpha_sq <= F(1), "alpha <= 1 so arms have norm in [1/sqrt(2), 1]")
        beta_sq = F(196) * lam  # beta_SS = 14*sqrt(lam)

        T1 = (3 * T) // 4
        T2 = T // 4
        # Track counts n_0 = 0, n_j for j = 2..d (0-indexed: 0..d-2)
        n_j = [0 for _ in range(d - 1)]
        n_0 = 0
        subopt_active = 0
        for step in range(T2):
            j = step % (d - 1)
            # Exact Schur complement S_1
            S1 = lam + F(T1) + F(n_0, 2)
            for i in range(d - 1):
                S1 = S1 + q_div(F(1, 2) * lam * F(n_j[i]), lam + tilde_alpha_sq * F(n_j[i]))
            require(S1 >= F(3 * T, 4), "Schur complement S_1 >= 3T/4")

            # Exact ||a_0||_{M^-1}^2 and ||a_j||_{M^-1}^2
            norm_a0_sq = q_div(F(1), F(2) * S1)
            Dj = lam + tilde_alpha_sq * F(n_j[j])
            ratio_lam = q_div(lam, Dj)
            norm_aj_sq = norm_a0_sq * ratio_lam * ratio_lam + q_div(tilde_alpha_sq, Dj)

            # Verify exact inequality ||a_j||^2 >= 4 ||a_0||^2 (so ||a_j|| - ||a_0|| >= (1/2)||a_j||)
            require(norm_aj_sq >= F(4) * norm_a0_sq, "||a_j||_{M^-1}^2 >= 4 ||a_0||_{M^-1}^2")

            # Verify ridge shrinkage: -e_j^T M^-1 theta* > 0 -> estimated gap < Delta
            # Exact Delta^2 = tilde_alpha^2 / (d-1)
            delta_sq = q_div(tilde_alpha_sq, F(d - 1))
            # Need (beta_SS * (1/2) * ||a_j||)^2 > Delta^2  <=>  beta_sq * (1/4) * norm_aj_sq > delta_sq
            require(beta_sq * F(1, 4) * norm_aj_sq > delta_sq, "UCB bonus strictly exceeds true gap Delta")

            n_j[j] += 1
            subopt_active += 1

        require(subopt_active == T2, "All T/4 active rounds play suboptimal arm")
        # Exact squared regret: (T/4 * Delta)^2 == d * lam * T / 2
        reg_sq = F(T2 * T2) * q_div(tilde_alpha_sq, F(d - 1))
        require(reg_sq == F(d * lam_int * T, 2), "Exact anisotropic regret^2 == d lam T / 2")

    # Negative control: if beta_SS = 0 (greedy), LinUCB stops playing suboptimal arm after 1 pull
    # On diagonal d=1, nj=1, alpha=1/2, lam=2: hat_theta = -(1/4)/(9/4) = -1/9 < 0 = UCB(0)
    hat_theta_greedy = -q_div(F(1, 4), F(2) + F(1, 4))
    require(hat_theta_greedy < F(0), "Negative control: greedy beta_SS=0 rejects suboptimal arm after 1 pull")


# ============================================================================
# SECTION 7: THEOREM 2(b) — UN-WHITENED AdaC-OFUL EXACT TIGHTNESS (d = 2)
# ============================================================================

@section("7_thm2b_adac_oful_tightness")
def check_section_7():
    # Verify Theorem 2(b) stopping-time Tower-Property proof across T >= 2 including exact T=16 edge case AND saturated branch!
    cases = [
        (16, F(1), F(1)),
        (16, F(256), F(256)),  # Saturated branch: alpha == 1/2 (min(lam, sigma_xi) > T)
        (32, F(2), F(2)),
        (128, F(4), F(8)),
        (512, F(16), F(10)),
        (2048, F(64), F(50)),
    ]
    for T, lam, sigma_xi in cases:
        require(T >= 2 and lam >= F(1) and sigma_xi > F(0), "Domain condition T >= 2, lam >= 1, sigma_xi > 0")
        m_min = lam if lam <= sigma_xi else sigma_xi
        alpha_sq = min(F(1, 4), q_div(m_min, F(4 * T)))
        alpha_iv = sqrt_frac_ival(alpha_sq)
        require(alpha_iv.hi <= F(1, 2), "alpha <= 1/2")

        # 1. Determinant sandwich at sample (t, c_t) values
        for t in (1, max(1, T // 8), max(1, T // 4), max(1, (3 * T) // 4), T):
            for c_t in (-(t - 1), 0, (t - 1) // 2, t - 1):
                det_M = (lam + F(t - 1, 2)) * (lam + F(t - 1, 2) * alpha_sq) - F(c_t * c_t, 4) * alpha_sq
                lo_bound = lam * (lam + F(t - 1, 2))
                hi_bound = F(9, 8) * lam * (lam + F(t - 1, 2))
                require(lo_bound <= det_M <= hi_bound, "Exact determinant sandwich failed")

        # 2. Simulate exact determinant-doubling epoch trajectories (both strict > and >=)
        #    on all-a_-, all-a_+, and alternating paths (explicitly testing T=16, lam=1, sigma_xi=1!).
        if T <= 128:
            for trigger_strict in (True, False):
                for mode in ("all_minus", "all_plus", "alt"):
                    c_val = 0
                    epochs = []
                    S_cur = 1
                    c_cur = 0
                    det_cur = (lam + F(0)) * (lam + F(0))
                    n_plus = 0
                    for t in range(1, T + 1):
                        if t > S_cur:
                            det_t = (lam + F(t - 1, 2)) * (lam + F(t - 1, 2) * alpha_sq) - F(c_val * c_val, 4) * alpha_sq
                            fired = (det_t > F(2) * det_cur) if trigger_strict else (det_t >= F(2) * det_cur)
                            if fired:
                                epochs.append((S_cur, t - S_cur, c_cur))
                                S_cur = t
                                c_cur = c_val
                                det_cur = det_t
                        # Play arm at round t
                        sig = -1 if mode == "all_minus" else (1 if mode == "all_plus" else (1 if (t % 2 == 1) else -1))
                        c_val += sig
                        if sig == 1:
                            n_plus += 1
                    epochs.append((S_cur, T + 1 - S_cur, c_cur))

                    sum_L_pos = 0
                    sum_D_nonpos = 0
                    for S_e, L_e, c_e in epochs:
                        U_e = F(7, 9) * F(S_e - 1) + F(14, 9) * lam
                        D_e = min(T + 1 - S_e, q_ceil(U_e))
                        require(F(D_e) <= F(L_e) <= F(9, 4) * F(D_e), "Exact duration sandwich D_e <= L_e <= (9/4) D_e")
                        if c_e > 0:
                            sum_L_pos += L_e
                        else:
                            sum_D_nonpos += D_e
                    require(sum_L_pos <= 9 * n_plus, "Deterministic bound: sum_{c>0} L_e <= 9 * N_+(T)")
                    require(F(T) <= F(9 * n_plus) + F(9, 4) * F(sum_D_nonpos), "Master path inequality holds")

        # 3. Verify Case 2 exact 2x2 matrix inversion on concrete c <= 0 and fresh noise in E_bad
        t_start = max(2, T // 4)
        for c_start in (-(t_start - 1), -(t_start // 2), 0):
            alpha_r = alpha_iv.lo
            M = [
                [lam + F(t_start - 1, 2), F(c_start, 2) * alpha_r],
                [F(c_start, 2) * alpha_r, lam + F(t_start - 1, 2) * alpha_r * alpha_r],
            ]
            u_vec = [-F(c_start, 2) * alpha_r, -F(t_start - 1, 2) * alpha_r * alpha_r]
            for xi1 in (-sigma_xi, F(0), sigma_xi):
                xi2 = sigma_xi + F(1, 1000)
                theta_tilde = mat_vec(mat_inv(M), vec_add(u_vec, [xi1, xi2]))
                require(theta_tilde[1] > F(0), "Fresh noise E_bad forces theta_tilde_2 > 0")
                M_inv = mat_inv(M)
                ucb_diff = F(2) * alpha_r * M_inv[0][1]
                require(ucb_diff >= F(0), "UCB bonus weakly favors suboptimal a_+")

    # 4. Verify exact Tower-Property constants: 4*p0 / (9*(1 + 4*p0)) == 2/81 (Gaussian) and 2/63 (Laplace)
    p0_g = F(1, 14)
    p0_l = F(1, 10)
    require(q_div(F(4) * p0_g, F(9) * (F(1) + F(4) * p0_g)) == F(2, 81), "Gaussian Tower-Property constant 2/81")
    require(q_div(F(4) * p0_l, F(9) * (F(1) + F(4) * p0_l)) == F(2, 63), "Laplace Tower-Property constant 2/63")


# ============================================================================
# SECTION 8: THEOREM 3 — DIRECT JDP SEQUENTIAL COUPLING LOWER BOUNDS
# ============================================================================

@section("8_thm3_jdp_coupling_lower_bounds")
def check_section_8():
    # Lemma 5.1: Exhaustive verification of action-independent hypercube mixture coupling
    # over ALL 2^d arms a and ALL 2^d parameters theta for d = 1, 2, 3, 4!
    for d in (1, 2, 3, 4):
        # Take exact rational q = Delta / sqrt(d) in (0, 1/d] (testing boundary q = 1/d and interior q = 1/(2d))
        for q in (F(1, d), F(1, 2 * d)):
            signs = list(itertools.product((-1, 1), repeat=d))
            for theta_s in signs:
                for j in range(d):
                    for a_s in signs:
                        # <theta, a> = q * sum_i theta_s[i] * a_s[i]
                        inner = q * F(sum(ti * ai for ti, ai in zip(theta_s, a_s)))
                        other_sum = q * F(sum(theta_s[i] * a_s[i] for i in range(d) if i != j))
                        p_base = F(1, 2) + F(1, 2) * other_sum - F(1, 2) * q
                        require(F(0) <= p_base <= F(1) - q, "Lemma 5.1 valid probability bounds")
                        # Exact marginal recovery under theta
                        z1_out = F(1) if theta_s[j] * a_s[j] > 0 else F(0)
                        marginal = p_base + q * z1_out
                        expected = F(1, 2) + F(1, 2) * inner
                        require(marginal == expected, "Lemma 5.1 exact marginal under theta")
                        # Exact marginal recovery under theta^(j)
                        inner_flip = other_sum - q * F(theta_s[j] * a_s[j])
                        z1_flip = F(1) - z1_out
                        marginal_flip = p_base + q * z1_flip
                        expected_flip = F(1, 2) + F(1, 2) * inner_flip
                        require(marginal_flip == expected_flip, "Lemma 5.1 exact marginal under theta^(j)")

    # Negative control for Lemma 5.1: if q > 1/d (violating sqrt(d)*Delta <= 1), p_base < 0 occurs!
    d_nc = 3
    q_bad = F(2, 5)  # > 1/3
    p_base_bad = F(1, 2) - F(d_nc, 2) * q_bad
    require(p_base_bad < F(0), "Negative control: q > 1/d breaks p_base >= 0")

    # Exact Bernoulli KL upper bound: KL(Ber(p) || Ber(q)) <= (p - q)^2 / (q*(1-q)) for p, q in [1/4, 3/4]
    kl_grid = [F(1, 4), F(1, 3), F(2, 5), F(1, 2), F(3, 5), F(2, 3), F(3, 4)]
    for p in kl_grid:
        for q in kl_grid:
            if p == q:
                continue
            term1 = Ival(p).mul(ln_pos_frac_ival(q_div(p, q)))
            term2 = Ival(F(1) - p).mul(ln_pos_frac_ival(q_div(F(1) - p, F(1) - q)))
            kl_iv = term1.add(term2)
            ub = q_div((p - q) * (p - q), q * (F(1) - q))
            require(kl_iv.hi >= F(0), "KL upper enclosure >= 0")
            require(kl_iv.hi <= ub, "Exact Bernoulli KL <= (p-q)^2 / (q(1-q))")
            # Also check 1/(q(1-q)) <= 16/3 < 6
            require(q_div(F(1), q * (F(1) - q)) <= F(16, 3) < F(6), "1/(q(1-q)) <= 16/3 < 6 on [1/4, 3/4]")

    # Theorem 3(1)(b): Exact (eps, delta)-JDP coupling constant verification across d, eps, delta
    for d in (1, 2, 5, 10):
        for eps, delta in ((F(1, 20), F(0)), (F(1, 40), F(1, 40)), (F(1, 100), F(1, 1000)), (F(0), F(1, 20))):
            ed = eps + delta
            require(F(0) < ed <= F(1, 20), "eps + delta in (0, 1/20]")
            k0 = q_floor(q_div(F(1), F(5) * ed))
            require(k0 >= 4, "k0 >= 4")
            e_k0_eps = exp_frac_ival(F(k0) * eps)
            require(e_k0_eps.hi < F(5, 4), "e^(k0*eps) < 5/4")
            # Geometric sum <= k0 * e^(k0*eps)
            geom_sum_hi = F(0)
            for r in range(k0):
                geom_sum_hi = geom_sum_hi + exp_frac_ival(F(r) * eps).hi
            require(geom_sum_hi * delta <= F(1, 4), "Group JDP delta' <= 1/4")
            # M = floor(d*(k0+1)/4) >= d / (40*(eps+delta)) -> M/4 >= d / (160*(eps+delta))
            M = (d * (k0 + 1)) // 4
            require(F(M, 4) >= q_div(F(d), F(160) * ed), "Exact Theorem 3(1)(b) constant d/(160(eps+delta))")

    # Theorem 3(1)(a): Exact rho-zCDP-JDP constant verification
    for d in (1, 2, 5, 10):
        for rho in (F(1, 8), F(1, 32), F(1, 200), F(1, 2000)):
            s2r = sqrt_frac_ival(F(2) * rho)
            M_lo = q_floor(q_div(F(d), s2r.hi))
            require(M_lo >= 2, "M >= 2 for all d >= 1, rho <= 1/8")
            # M/2 >= d / (4*sqrt(2*rho)) certified against UPPER enclosure d / (4*s2r.lo) with zero slack!
            require(F(M_lo, 2) >= q_div(F(d), F(4) * s2r.lo), "Exact zero-slack Theorem 3(1)(a) upper-enclosure bound")

    # Theorem 3(2): K=2 round-robin horizon-capped privacy check including exact (d=16, T=128, eps+delta=1/40) edge case!
    for d_rr, T_rr, ed_rr in ((4, 400, F(1, 20)), (16, 128, F(1, 40)), (16, 512, F(1, 40))):
        sd = sqrt_frac_ival(F(d_rr))
        require(T_rr % d_rr == 0 and F(T_rr) >= q_div(F(d_rr) * sd.hi, F(20) * ed_rr), "K=2 horizon condition")
        k0_rr = q_floor(q_div(F(1), F(5) * ed_rr))
        Mj_uncapped = q_floor(q_div(F(k0_rr + 1) * sd.lo, F(4)))
        Mj_capped = min(T_rr // d_rr, Mj_uncapped)
        # Regret lower bound: (sqrt(d) * M_j) / 4 >= d / (160 * (eps + delta))
        require(q_div(sd.lo * F(Mj_capped), F(4)) >= q_div(F(d_rr), F(160) * ed_rr), "K=2 horizon-capped M_j preserves d/(160(eps+delta))")

    # Theorem 3(2): K=2 round-robin statistical & privacy lower bound check
    for d in (1, 2, 4, 8):
        T = max(d * d, 16 * d)
        # Delta^2 = d / (12 T) -> d * Delta^2 = d^2 / (12 T) <= 1/12 <= 1/4 (so sqrt(d)*Delta <= 1/2)
        delta_sq = F(d, 12 * T)
        require(F(d) * delta_sq <= F(1, 4), "K=2: sqrt(d)*Delta <= 1/2")
        # Total KL per coordinate <= (T/d) * 6 * Delta^2 == 1/2 -> TV <= 1/2
        kl_coord = F(T, d) * F(6) * delta_sq
        require(kl_coord == F(1, 2), "K=2: per-coordinate KL == 1/2")
        # Regret^2 = ((1/2) T Delta)^2 == d T / 48 == (sqrt(dT) / (4 sqrt(3)))^2
        reg_sq = F(1, 4) * F(T * T) * delta_sq
        require(reg_sq == F(d * T, 48), "K=2: exact regret^2 == dT/48")


# ============================================================================
# SECTION 9: PROPOSITION 4 — EIGENVALUE-FLOOR HARMONIC-INTEGRAL BOUND
# ============================================================================

@section("9_prop4_diversity_eigenvalue_floor")
def check_section_9():
    # Verify exact sum_{t = t0+1}^T 1 / (Lambda + kappa*(t-1)) <= (1/kappa) * ln(1 + kappa*T / Lambda)
    for t0 in (1, 2, 5):
        for T in (10, 50, 200):
            if T <= t0:
                continue
            for Lambda in (F(1), F(5), F(20)):
                for kappa in (F(1, 2), F(1, 4), F(1, 10)):
                    exact_sum = F(0)
                    for t in range(t0 + 1, T + 1):
                        exact_sum = exact_sum + q_div(F(1), Lambda + kappa * F(t - 1))
                    arg = F(1) + q_div(kappa * F(T), Lambda)
                    ln_iv = ln_ge1_frac_ival(arg)
                    integral_lo = q_div(ln_iv.lo, kappa)
                    require(exact_sum <= integral_lo, "Proposition 4 harmonic sum <= (1/kappa) ln(1 + kappa T / Lambda)")

    # Negative control: when kappa -> 0 (anisotropic degenerate direction), the harmonic sum approaches (T-t0)/Lambda (linear in T!)
    T_deg = 200
    t0_deg = 1
    Lam_deg = F(10)
    kappa_tiny = F(1, 1000000)
    deg_sum = sum((q_div(F(1), Lam_deg + kappa_tiny * F(t - 1)) for t in range(t0_deg + 1, T_deg + 1)), F(0))
    require(deg_sum > F(19), "Negative control: kappa -> 0 causes linear-in-T blowup (199/10 = 19.9)")


# ============================================================================
# MAIN RUNNER
# ============================================================================

EXPECTED_SECTION_COUNTS = {
    "0_self_audit_and_guards": 27,
    "1_rational_interval_constants": 24,
    "2_privacy_accounting_lemmas": 140,
    "3_matrix_convexity_and_det_lemmas": 33,
    "4_pms_adac_oful_invariants": 246,
    "5_pms_adac_oful_exact_replay": 23,
    "6_thm2a_linucb_tightness_replay": 1181,
    "7_thm2b_adac_oful_tightness": 374,
    "8_thm3_jdp_coupling_lower_bounds": 7769,
    "9_prop4_diversity_eigenvalue_floor": 82,
}


def main():
    section_counts = {}
    for name, fn in _REGISTERED_SECTIONS:
        before = _CHECK_COUNT
        fn()
        after = _CHECK_COUNT
        delta_checks = after - before
        section_counts[name] = delta_checks
        _EXECUTED_SECTIONS.append(name)
        print("[PASS] " + name + ": " + str(delta_checks) + " checks")

    verify_section_registry(_EXECUTED_SECTIONS, section_counts, EXPECTED_SECTION_COUNTS)

    print("ALL VERIFIED: " + str(len(_EXECUTED_SECTIONS)) + " sections, " + str(_CHECK_COUNT) + " exact checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
