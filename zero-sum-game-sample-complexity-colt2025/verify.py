#!/usr/bin/env python3
"""Exact zero-float rational and symbolic verifier for Theorems 1-6 on
Arnab Maiti's COLT 2025 Open Problem (PMLR 291:6230-6234):
"Open Problem: Optimal Instance-Dependent Sample Complexity for finding
Nash Equilibrium in Two Player Zero-Sum Matrix games".

Strict execution contract:
- Pure Python 3 standard library only (ast, fractions, pathlib, sys).
- Must pass under: python3 -I -O -W error verify.py
- ZERO float/complex literals, ZERO float/complex/pow calls, ZERO assert,
  ZERO true division (/), ZERO power operator (**), enforced by AST self-audit
  with fail-closed negative controls.
- Exact type(x) is int / type(x) is Fraction guards and strict=True on every zip.
- Exact per-section check counts via CheckRegistry.
"""

import ast
from fractions import Fraction
from pathlib import Path
import sys


class VerificationError(RuntimeError):
    """Raised whenever a mathematical check, AST guard, or count fails."""


# ---------------------------------------------------------------------------
# Exact zero-float arithmetic primitives (no /, no **, no float/complex/pow)
# ---------------------------------------------------------------------------

def to_frac(val):
    """Strictly convert int or Fraction to Fraction; reject bool, float, etc."""
    if type(val) is Fraction:
        return val
    if type(val) is int:
        return Fraction(val, 1)
    raise TypeError("Expected int or Fraction, got " + type(val).__name__)


def frac_inv(a):
    """Exact reciprocal 1/a without using / operator."""
    a = to_frac(a)
    if a.numerator == 0:
        raise ZeroDivisionError("Zero reciprocal in frac_inv")
    return Fraction(a.denominator, a.numerator)


def frac_div(a, b):
    """Exact rational quotient a/b without using / operator."""
    a = to_frac(a)
    b = to_frac(b)
    if b.numerator == 0:
        raise ZeroDivisionError("Division by zero in frac_div")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def frac_sq(a):
    """Exact square a*a without using ** operator."""
    a = to_frac(a)
    return a * a


def frac_pow(a, exp):
    """Exact non-negative integer power without using ** or pow."""
    a = to_frac(a)
    if type(exp) is not int or exp < 0:
        raise ValueError("Exponent must be a non-negative int")
    res = Fraction(1, 1)
    base = a
    e = exp
    while e > 0:
        if (e & 1) == 1:
            res = res * base
        base = base * base
        e >>= 1
    return res


def frac_abs(a):
    a = to_frac(a)
    return -a if a < 0 else a


def frac_pos(a):
    a = to_frac(a)
    return a if a > 0 else Fraction(0, 1)


# ---------------------------------------------------------------------------
# Exact CheckRegistry with exact per-section check counts
# ---------------------------------------------------------------------------

class CheckRegistry:
    """Tracks checks per section and enforces exact expected check counts."""

    def __init__(self):
        self._sections = {}
        self._current = None

    def begin_section(self, name):
        if type(name) is not str or not name:
            raise VerificationError("Section name must be a non-empty str")
        if name in self._sections:
            raise VerificationError("Duplicate section: " + name)
        self._sections[name] = 0
        self._current = name

    def check(self, cond, label):
        if self._current is None:
            raise VerificationError("check() called outside an active section")
        if type(cond) is not bool:
            raise VerificationError(
                "Non-boolean check condition for " + repr(label)
            )
        if not cond:
            raise VerificationError("FAILED [" + self._current + "]: " + label)
        self._sections[self._current] += 1

    def end_section(self, expected_exact_checks):
        if self._current is None:
            raise VerificationError("end_section() called with no active section")
        if type(expected_exact_checks) is not int or expected_exact_checks <= 0:
            raise VerificationError("expected_exact_checks must be a positive int")
        actual = self._sections[self._current]
        if actual != expected_exact_checks:
            raise VerificationError(
                "Section "
                + self._current
                + " check count mismatch: expected "
                + str(expected_exact_checks)
                + ", got "
                + str(actual)
            )
        self._current = None

    def summary(self):
        total = 0
        for count in self._sections.values():
            total += count
        return dict(self._sections), total


# ---------------------------------------------------------------------------
# AST Self-Audit (exact import allowlist, zero float/complex, /, **, assert,
# and forbidden bare/qualified calls)
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS = frozenset({"ast", "fractions", "pathlib", "sys"})
FORBIDDEN_CALL_NAMES = frozenset({"float", "complex", "eval", "exec", "compile", "pow"})


def audit_source_ast(source_text):
    """Return a list of AST violation strings for source_text."""
    tree = ast.parse(source_text)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    violations.append(
                        "unapproved import "
                        + alias.name
                        + " at line "
                        + str(getattr(node, "lineno", 0))
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                violations.append(
                    "relative import at line " + str(getattr(node, "lineno", 0))
                )
            elif node.module not in ALLOWED_IMPORTS:
                violations.append(
                    "unapproved from-import "
                    + str(node.module)
                    + " at line "
                    + str(getattr(node, "lineno", 0))
                )
        elif isinstance(node, ast.Assert):
            violations.append("assert at line " + str(getattr(node, "lineno", 0)))
        elif isinstance(node, ast.Constant):
            if type(node.value) in (float, complex):
                violations.append(
                    type(node.value).__name__
                    + " literal at line "
                    + str(getattr(node, "lineno", 0))
                )
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                violations.append("true division / at line " + str(getattr(node, "lineno", 0)))
            elif isinstance(node.op, ast.Pow):
                violations.append("power ** at line " + str(getattr(node, "lineno", 0)))
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, ast.Div):
                violations.append("augmented /= at line " + str(getattr(node, "lineno", 0)))
            elif isinstance(node.op, ast.Pow):
                violations.append("augmented **= at line " + str(getattr(node, "lineno", 0)))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALL_NAMES:
                violations.append(
                    "forbidden call "
                    + func.id
                    + "() at line "
                    + str(getattr(node, "lineno", 0))
                )
            elif isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_CALL_NAMES:
                violations.append(
                    "forbidden attr call ."
                    + func.attr
                    + "() at line "
                    + str(getattr(node, "lineno", 0))
                )
    return violations


EXPECTED_SECTION_COUNTS = {
    "ast_self_audit_and_guards": 25,
    "symbolic_polynomial_identities": 28,
    "theorem1_characteristic_time": 24,
    "theorem2_shapley_snow_stability": 19,
    "theorem3_kl_lower_bounds": 19,
    "theorem4_structural_separations": 60,
    "theorem5_and_6_glr_and_uncoupled": 28,
}


# ---------------------------------------------------------------------------
# Exact Multivariate Polynomial Ring Q[x_0, ..., x_{k-1}]
# ---------------------------------------------------------------------------

class MPoly:
    """Sparse exact multivariate polynomial over Q with sorted tuple exponents."""

    def __init__(self, terms):
        cleaned = {}
        for mon, coeff in terms.items():
            c = to_frac(coeff)
            if c != 0:
                prev = cleaned.get(mon, Fraction(0, 1))
                nxt = prev + c
                if nxt == 0:
                    cleaned.pop(mon, None)
                else:
                    cleaned[mon] = nxt
        self.terms = cleaned

    @staticmethod
    def const(val):
        return MPoly({(): to_frac(val)})

    @staticmethod
    def var(name):
        if type(name) is not str or not name:
            raise ValueError("Variable name must be non-empty str")
        return MPoly({((name, 1),): Fraction(1, 1)})

    def is_zero(self):
        return len(self.terms) == 0

    def __neg__(self):
        return MPoly({m: -c for m, c in self.terms.items()})

    def __add__(self, other):
        if not isinstance(other, MPoly):
            other = MPoly.const(other)
        out = dict(self.terms)
        for m, c in other.terms.items():
            nxt = out.get(m, Fraction(0, 1)) + c
            if nxt == 0:
                out.pop(m, None)
            else:
                out[m] = nxt
        return MPoly(out)

    def __sub__(self, other):
        if not isinstance(other, MPoly):
            other = MPoly.const(other)
        return self + (-other)

    def __mul__(self, other):
        if not isinstance(other, MPoly):
            other = MPoly.const(other)
        out = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                mon = _mul_monomials(m1, m2)
                nxt = out.get(mon, Fraction(0, 1)) + c1 * c2
                if nxt == 0:
                    out.pop(mon, None)
                else:
                    out[mon] = nxt
        return MPoly(out)

    def __eq__(self, other):
        if not isinstance(other, MPoly):
            other = MPoly.const(other)
        return self.terms == other.terms


def _mul_monomials(m1, m2):
    acc = dict(m1)
    for var_name, deg in m2:
        acc[var_name] = acc.get(var_name, 0) + deg
    return tuple(sorted(acc.items()))


# ---------------------------------------------------------------------------
# Exact Rational Linear Algebra & Matrix-Game Primitives
# ---------------------------------------------------------------------------

def vec_dot(u, v):
    total = Fraction(0, 1)
    for a, b in zip(u, v, strict=True):
        total = total + to_frac(a) * to_frac(b)
    return total


def mat_vec(A, y):
    return [vec_dot(row, y) for row in A]


def mat_T(A):
    n = len(A)
    m = len(A[0])
    return [[to_frac(A[i][j]) for i in range(n)] for j in range(m)]


def mat_mul(A, B):
    n = len(A)
    k = len(A[0])
    m = len(B[0])
    if len(B) != k:
        raise ValueError("Incompatible matrix dimensions in mat_mul")
    BT = mat_T(B)
    return [[vec_dot(A[i], BT[j]) for j in range(m)] for i in range(n)]


def mat_inv_exact(M):
    """Exact Gauss-Jordan inverse over Q using frac_div (zero / operator)."""
    n = len(M)
    aug = [
        [to_frac(M[i][j]) for j in range(n)]
        + [Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("Singular matrix in mat_inv_exact")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        piv_val = aug[col][col]
        aug[col] = [frac_div(x, piv_val) for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [
                    a - fac * b for a, b in zip(aug[r], aug[col], strict=True)
                ]
    return [row[n:] for row in aug]


def is_simplex(v):
    total = Fraction(0, 1)
    for x in v:
        fx = to_frac(x)
        if fx < 0:
            return False
        total = total + fx
    return total == Fraction(1, 1)


def game_payoff(A, x, y):
    return vec_dot(x, mat_vec(A, y))


def row_gaps(A, x, y):
    Ay = mat_vec(A, y)
    val = vec_dot(x, Ay)
    return [val - Ay[i] for i in range(len(A))]


def col_gaps(A, x, y):
    ATx = mat_vec(mat_T(A), x)
    val = vec_dot(ATx, y)
    return [ATx[j] - val for j in range(len(A[0]))]


def is_eps_ne(A, x, y, eps):
    eps = to_frac(eps)
    if not (is_simplex(x) and is_simplex(y)):
        return False
    rg = row_gaps(A, x, y)
    cg = col_gaps(A, x, y)
    for g in rg:
        if eps + g < 0:
            return False
    for g in cg:
        if eps + g < 0:
            return False
    return True


def weighted_sq_dist(A, B, w):
    total = Fraction(0, 1)
    for ra, rb, rw in zip(A, B, w, strict=True):
        for a, b, wij in zip(ra, rb, rw, strict=True):
            diff = to_frac(a) - to_frac(b)
            total = total + to_frac(wij) * diff * diff
    return total


def variance_row_i(x, y, w, i):
    """Exact V^{(r)}_i(x, y; w); returns None if infinite (zero weight on support)."""
    n = len(x)
    m = len(y)
    total = Fraction(0, 1)
    for r in range(n):
        coeff_r = (Fraction(1, 1) if r == i else Fraction(0, 1)) - to_frac(x[r])
        if coeff_r == 0:
            continue
        cr2 = frac_sq(coeff_r)
        for c in range(m):
            yc = to_frac(y[c])
            if yc == 0:
                continue
            wrc = to_frac(w[r][c])
            if wrc <= 0:
                return None
            total = total + frac_div(cr2 * frac_sq(yc), wrc)
    return total


def variance_col_j(x, y, w, j):
    """Exact V^{(c)}_j(x, y; w); returns None if infinite."""
    n = len(x)
    m = len(y)
    total = Fraction(0, 1)
    for r in range(n):
        xr = to_frac(x[r])
        if xr == 0:
            continue
        xr2 = frac_sq(xr)
        for c in range(m):
            coeff_c = to_frac(y[c]) - (Fraction(1, 1) if c == j else Fraction(0, 1))
            if coeff_c == 0:
                continue
            wrc = to_frac(w[r][c])
            if wrc <= 0:
                return None
            total = total + frac_div(xr2 * frac_sq(coeff_c), wrc)
    return total


def exact_f_value(A, x, y, w, eps):
    """Exact f(A, x, y, w) from Theorem 1(1); handles vacuous V=0 and V=inf."""
    eps = to_frac(eps)
    rg = row_gaps(A, x, y)
    cg = col_gaps(A, x, y)
    best = None
    for i in range(len(A)):
        vi = variance_row_i(x, y, w, i)
        if vi is None:
            val = Fraction(0, 1)
        elif vi == 0:
            continue
        else:
            s = frac_pos(eps + rg[i])
            val = frac_div(frac_sq(s), Fraction(2, 1) * vi)
        if best is None or val < best:
            best = val
    for j in range(len(A[0])):
        vj = variance_col_j(x, y, w, j)
        if vj is None:
            val = Fraction(0, 1)
        elif vj == 0:
            continue
        else:
            s = frac_pos(eps + cg[j])
            val = frac_div(frac_sq(s), Fraction(2, 1) * vj)
        if best is None or val < best:
            best = val
    if best is None:
        raise ValueError("All constraints vacuous (degenerate 1x1 game)")
    return best


def verify_unnormalized_allocation(A, x, y, u, eps):
    """Check 2*V^{(r)}_i(u) <= (eps+Delta_r)^2 and 2*V^{(c)}_j(u) <= (eps+Delta_c)^2."""
    eps = to_frac(eps)
    n = len(A)
    m = len(A[0])
    rg = row_gaps(A, x, y)
    cg = col_gaps(A, x, y)
    I_supp = [r for r in range(n) if to_frac(x[r]) != 0]
    J_supp = [c for c in range(m) if to_frac(y[c]) != 0]
    # Precompute row sums R_r = sum_{c in J} y_c^2 / u_{r,c} for r in I_supp
    core_row_terms = {}
    for r in I_supp:
        acc = Fraction(0, 1)
        for c in J_supp:
            urc = to_frac(u[r][c])
            if urc <= 0:
                return False
            acc = acc + frac_div(frac_sq(y[c]), urc)
        core_row_terms[r] = acc
    core_row_weighted = Fraction(0, 1)
    for r in I_supp:
        core_row_weighted = core_row_weighted + frac_sq(x[r]) * core_row_terms[r]

    for i in range(n):
        xi = to_frac(x[i])
        if xi == Fraction(1, 1):
            continue
        if i in core_row_terms:
            vi = frac_sq(Fraction(1, 1) - xi) * core_row_terms[i] + (
                core_row_weighted - frac_sq(xi) * core_row_terms[i]
            )
        else:
            row_i_sum = Fraction(0, 1)
            for c in J_supp:
                uic = to_frac(u[i][c])
                if uic <= 0:
                    return False
                row_i_sum = row_i_sum + frac_div(frac_sq(y[c]), uic)
            vi = row_i_sum + core_row_weighted
        s = eps + rg[i]
        if s < 0 or Fraction(2, 1) * vi > frac_sq(s):
            return False

    # Precompute col sums C_c = sum_{r in I} x_r^2 / u_{r,c} for c in J_supp
    core_col_terms = {}
    for c in J_supp:
        acc = Fraction(0, 1)
        for r in I_supp:
            urc = to_frac(u[r][c])
            if urc <= 0:
                return False
            acc = acc + frac_div(frac_sq(x[r]), urc)
        core_col_terms[c] = acc
    core_col_weighted = Fraction(0, 1)
    for c in J_supp:
        core_col_weighted = core_col_weighted + frac_sq(y[c]) * core_col_terms[c]

    for j in range(m):
        yj = to_frac(y[j])
        if yj == Fraction(1, 1):
            continue
        if j in core_col_terms:
            vj = frac_sq(Fraction(1, 1) - yj) * core_col_terms[j] + (
                core_col_weighted - frac_sq(yj) * core_col_terms[j]
            )
        else:
            col_j_sum = Fraction(0, 1)
            for r in I_supp:
                urj = to_frac(u[r][j])
                if urj <= 0:
                    return False
                col_j_sum = col_j_sum + frac_div(frac_sq(x[r]), urj)
            vj = col_j_sum + core_col_weighted
        s = eps + cg[j]
        if s < 0 or Fraction(2, 1) * vj > frac_sq(s):
            return False
    return True


def mat_total(M):
    total = Fraction(0, 1)
    for row in M:
        for val in row:
            total = total + to_frac(val)
    return total


# ---------------------------------------------------------------------------
# Section 0: AST Self-Audit & Fail-Closed Guard Negative Controls
# ---------------------------------------------------------------------------

def run_section_0(reg):
    reg.begin_section("ast_self_audit_and_guards")
    src = Path(__file__).read_text(encoding="utf-8")
    self_viols = audit_source_ast(src)
    reg.check(
        len(self_viols) == 0,
        "verify.py passes import-allowlist and zero-float/zero-div/zero-pow/zero-assert AST audit",
    )

    neg_snippets = [
        ("float literal", "x = 1.5"),
        ("complex literal", "x = 2j"),
        ("true division", "x = a / b"),
        ("power operator", "x = a ** 2"),
        ("augmented /=", "x /= 2"),
        ("augmented **=", "x **= 2"),
        ("assert statement", "assert x == 1"),
        ("bare float call", "x = float(1)"),
        ("bare complex call", "x = complex(1, 0)"),
        ("bare pow call", "x = pow(2, 3)"),
        ("bare eval call", "x = eval('1')"),
        ("bare exec call", "exec('x = 1')"),
        ("bare compile call", "compile('1', '', 'eval')"),
        ("qualified float call", "x = builtins.float(1)"),
        ("qualified eval call", "x = builtins.eval('1')"),
        ("unapproved import", "import math"),
        ("unapproved submodule import", "import fractions.extra"),
        ("unapproved from-import", "from os import path"),
        ("relative import", "from . import foo"),
        ("relative from-import", "from .fractions import Fraction"),
    ]
    for label, snippet in neg_snippets:
        viols = audit_source_ast(snippet)
        reg.check(len(viols) >= 1, "AST negative control rejects " + label)

    # Type-guard negative controls on to_frac
    for bad_label, bad_val in [("bool", True), ("str", "1"), ("None", None)]:
        rejected = False
        try:
            to_frac(bad_val)
        except TypeError:
            rejected = True
        reg.check(rejected, "to_frac rejects " + bad_label)

    # CheckRegistry exact-count fail-closed negative control
    dummy = CheckRegistry()
    dummy.begin_section("dummy")
    dummy.check(True, "one check")
    mismatch_caught = False
    try:
        dummy.end_section(2)
    except VerificationError:
        mismatch_caught = True
    reg.check(mismatch_caught, "CheckRegistry rejects mismatched exact check count")

    reg.end_section(EXPECTED_SECTION_COUNTS["ast_self_audit_and_guards"])


# ---------------------------------------------------------------------------
# Section 1: Symbolic Multivariate Polynomial Identities over Q[...]
# ---------------------------------------------------------------------------

def run_section_1(reg):
    reg.begin_section("symbolic_polynomial_identities")
    V = MPoly.var
    C = MPoly.const

    # 1. Within-row Cauchy-Schwarz Lagrange identity (k=2):
    # (w1+w2)*(y1^2*w2 + y2^2*w1) - (y1+y2)^2*w1*w2 = (y1*w2 - y2*w1)^2
    w1, w2, w3 = V("w1"), V("w2"), V("w3")
    y1, y2, y3 = V("y1"), V("y2"), V("y3")
    lhs2 = (w1 + w2) * (y1 * y1 * w2 + y2 * y2 * w1) - (y1 + y2) * (y1 + y2) * w1 * w2
    rhs2 = (y1 * w2 - y2 * w1) * (y1 * w2 - y2 * w1)
    reg.check((lhs2 - rhs2).is_zero(), "Symbolic 2-term Cauchy-Schwarz Lagrange identity")

    # 2. Within-row Cauchy-Schwarz Lagrange identity (k=3):
    lhs3 = (
        (w1 + w2 + w3) * (y1 * y1 * w2 * w3 + y2 * y2 * w1 * w3 + y3 * y3 * w1 * w2)
        - (y1 + y2 + y3) * (y1 + y2 + y3) * w1 * w2 * w3
    )
    rhs3 = (
        w3 * (y1 * w2 - y2 * w1) * (y1 * w2 - y2 * w1)
        + w2 * (y1 * w3 - y3 * w1) * (y1 * w3 - y3 * w1)
        + w1 * (y2 * w3 - y3 * w2) * (y2 * w3 - y3 * w2)
    )
    reg.check((lhs3 - rhs3).is_zero(), "Symbolic 3-term Cauchy-Schwarz Lagrange identity")

    # 3. Half-space projection Cauchy-Schwarz identity (Theorem 1(1)):
    u1, u2, e1, e2 = V("u1"), V("u2"), V("e1"), V("e2")
    proj_lhs = (w1 * e1 * e1 + w2 * e2 * e2) * (u1 * u1 * w2 + u2 * u2 * w1) - (u1 * e1 + u2 * e2) * (u1 * e1 + u2 * e2) * w1 * w2
    proj_rhs = (w1 * u2 * e1 - w2 * u1 * e2) * (w1 * u2 * e1 - w2 * u1 * e2)
    reg.check((proj_lhs - proj_rhs).is_zero(), "Symbolic half-space projection Lagrange identity")

    # 4. Core variance simplex identity (Theorem 1(4)):
    # With x1 = 1 - x2 - x3, 2*(1-x1)^2 - ((1-x1)^2 + x2^2 + x3^2) = 2*x2*x3
    x2, x3 = V("x2"), V("x3")
    one_minus_x1 = x2 + x3
    core_diff = C(2) * one_minus_x1 * one_minus_x1 - (one_minus_x1 * one_minus_x1 + x2 * x2 + x3 * x3)
    reg.check((core_diff - C(2) * x2 * x3).is_zero(), "Symbolic core variance bound 2(1-x1)^2 - ((1-x1)^2+x2^2+x3^2) = 2*x2*x3")

    # 5. Strict-PSNE equal-gap waterfilling exactness (Theorem 1(3)):
    # (1/t + r^2/(1-t)) - (1+r)^2 = ((1+r)*t - 1)^2 / (t*(1-t))
    r, t = V("r"), V("t")
    wf_num = (C(1) - t) + r * r * t - (C(1) + r) * (C(1) + r) * t * (C(1) - t)
    wf_sq = ((C(1) + r) * t - C(1)) * ((C(1) + r) * t - C(1))
    reg.check((wf_num - wf_sq).is_zero(), "Symbolic strict-PSNE equal-gap waterfilling exactness identity")

    # 6. Symbolic 2x2 Shapley-Snow augmented matrix inverse (Theorem 2(2)):
    # M = [[a, b, -1], [c, d, -1], [1, 1, 0]], det(M) = D = a - b - c + d
    # M^{-1} = (1/D) * [[1, -1, d-b], [-1, 1, a-c], [c-d, b-a, a*d - b*c]]
    a, b, c, d = V("a"), V("b"), V("c"), V("d")
    D = a - b - c + d
    M_sym = [
        [a, b, C(-1)],
        [c, d, C(-1)],
        [C(1), C(1), C(0)],
    ]
    Adj_sym = [
        [C(1), C(-1), d - b],
        [C(-1), C(1), a - c],
        [c - d, b - a, a * d - b * c],
    ]
    # Check M * Adj = D * I_3 and Adj * M = D * I_3
    for i in range(3):
        for j in range(3):
            prod_lr = C(0)
            prod_rl = C(0)
            for k in range(3):
                prod_lr = prod_lr + M_sym[i][k] * Adj_sym[k][j]
                prod_rl = prod_rl + Adj_sym[i][k] * M_sym[k][j]
            target = D if i == j else C(0)
            reg.check((prod_lr - target).is_zero(), "Symbolic 2x2 Shapley-Snow M*Adj entry (" + str(i) + "," + str(j) + ")")
            reg.check((prod_rl - target).is_zero(), "Symbolic 2x2 Shapley-Snow Adj*M entry (" + str(i) + "," + str(j) + ")")

    # Check P_num * 1 = 0, 1^T * P_num = 0, A*P_num = D*I - 1*x*^T, P_num*A = D*I - y*1^T
    P_num = [[C(1), C(-1)], [C(-1), C(1)]]
    x_num = [d - c, a - b]  # note -row3 of Adj is (d-c, a-b)
    y_num = [d - b, a - c]  # col3 of Adj
    reg.check((P_num[0][0] + P_num[0][1]).is_zero() and (P_num[1][0] + P_num[1][1]).is_zero(), "Symbolic P_num * 1 = 0")
    reg.check((P_num[0][0] + P_num[1][0]).is_zero() and (P_num[0][1] + P_num[1][1]).is_zero(), "Symbolic 1^T * P_num = 0")
    A2 = [[a, b], [c, d]]
    ap_ok = True
    pa_ok = True
    for i in range(2):
        for j in range(2):
            ap_ij = A2[i][0] * P_num[0][j] + A2[i][1] * P_num[1][j]
            pa_ij = P_num[i][0] * A2[0][j] + P_num[i][1] * A2[1][j]
            if not (ap_ij - ((D if i == j else C(0)) - x_num[j])).is_zero():
                ap_ok = False
            if not (pa_ij - ((D if i == j else C(0)) - y_num[i])).is_zero():
                pa_ok = False
    reg.check(ap_ok, "Symbolic A*P = I - 1*x*^T")
    reg.check(pa_ok, "Symbolic P*A = I - y**1^T")

    # 7. Exact Theorem 6 pointwise identity: a*(1-b) - ((1-b)-(1-a)) = (1-a)*b
    pa, pb = V("a"), V("b")
    thm6_id = pa * (C(1) - pb) - ((C(1) - pb) - (C(1) - pa)) - (C(1) - pa) * pb
    reg.check(thm6_id.is_zero(), "Symbolic Theorem 6 pointwise identity a(1-b) - (1-b) + (1-a) = (1-a)b")

    reg.end_section(EXPECTED_SECTION_COUNTS["symbolic_polynomial_identities"])


# ---------------------------------------------------------------------------
# Section 2: Theorem 1 Concrete Rational Certificates
# ---------------------------------------------------------------------------

def run_section_2(reg):
    reg.begin_section("theorem1_characteristic_time")

    # Game G1: 4x3 game with unique support-2 NE:
    # A_{I,J} = [[2, 0], [0, 3]], x* = (3/5, 2/5, 0, 0), y* = (3/5, 2/5, 0), v = 6/5
    A1 = [
        [Fraction(2, 1), Fraction(0, 1), Fraction(2, 1)],
        [Fraction(0, 1), Fraction(3, 1), Fraction(3, 1)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(5, 1)],
        [Fraction(-1, 1), Fraction(1, 1), Fraction(-4, 1)],
    ]
    x1 = [Fraction(3, 5), Fraction(2, 5), Fraction(0, 1), Fraction(0, 1)]
    y1 = [Fraction(3, 5), Fraction(2, 5), Fraction(0, 1)]
    reg.check(is_eps_ne(A1, x1, y1, Fraction(0, 1)), "G1 exact Nash equilibrium")
    rg1 = row_gaps(A1, x1, y1)
    cg1 = col_gaps(A1, x1, y1)
    reg.check(
        rg1 == [Fraction(0, 1), Fraction(0, 1), Fraction(7, 10), Fraction(7, 5)],
        "G1 exact row gaps [0, 0, 7/10, 7/5]",
    )
    reg.check(
        cg1 == [Fraction(0, 1), Fraction(0, 1), Fraction(6, 5)],
        "G1 exact col gaps [0, 0, 6/5]",
    )

    # 1(a) Half-space projection witness B^{(i, xi)} in Alt(A1; x1, y1, eps)
    eps1 = Fraction(1, 10)
    # Build uniform-on-cross allocation vs allocation with mass on I^c x J^c
    w_cross = [
        [Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)],
        [Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)],
        [Fraction(1, 10), Fraction(1, 10), Fraction(0, 1)],
        [Fraction(1, 10), Fraction(1, 10), Fraction(0, 1)],
    ]
    w_with_off = [
        [Fraction(1, 12), Fraction(1, 12), Fraction(1, 12)],
        [Fraction(1, 12), Fraction(1, 12), Fraction(1, 12)],
        [Fraction(1, 12), Fraction(1, 12), Fraction(1, 12)],
        [Fraction(1, 12), Fraction(1, 12), Fraction(1, 12)],
    ]
    f_cross = exact_f_value(A1, x1, y1, w_cross, eps1)
    f_off = exact_f_value(A1, x1, y1, w_with_off, eps1)
    # Zeroing I^c x J^c (total mass 2/12 = 1/6) multiplies f by 1/(1 - 1/6) = 6/5 exactly
    reg.check(f_cross == frac_div(Fraction(6, 5), Fraction(1, 1)) * f_off, "Zeroing I^c x J^c scales f by exact factor 6/5")

    # Explicit attaining witness for row i=2 (off-support) with xi = 1/1000
    i_test = 2
    xi = Fraction(1, 1000)
    vi = variance_row_i(x1, y1, w_cross, i_test)
    s_i = eps1 + rg1[i_test]
    B_wit = [[A1[r][c] for c in range(3)] for r in range(4)]
    for r in range(4):
        cr = (Fraction(1, 1) if r == i_test else Fraction(0, 1)) - x1[r]
        for c in range(3):
            u_rc = cr * y1[c]
            if u_rc != 0:
                B_wit[r][c] = B_wit[r][c] + frac_div((s_i + xi) * u_rc, vi * w_cross[r][c])
    reg.check(not is_eps_ne(A1, x1, y1, Fraction(-1, 1)), "Negative check: eps=-1 rejected")
    reg.check(not is_eps_ne(B_wit, x1, y1, eps1), "Projection witness B_wit lies in Alt(A1; x1, y1, eps1)")
    kl_wit = frac_div(weighted_sq_dist(A1, B_wit, w_cross), Fraction(2, 1))
    kl_exact = frac_div(frac_sq(s_i + xi), Fraction(2, 1) * vi)
    reg.check(kl_wit == kl_exact, "Projection witness achieves exact weighted KL (s+xi)^2/(2*V_i)")

    # 1(b) Exact 3-way core mixture allocation from Theorem 1(4) on G1
    u_core = frac_div(Fraction(12 * 2, 1), frac_sq(eps1))
    u1 = [[Fraction(0, 1) for _ in range(3)] for _ in range(4)]
    for r in (0, 1):
        for c in (0, 1):
            u1[r][c] = frac_div(u_core, Fraction(3, 1)) * (
                frac_div(y1[c], Fraction(2, 1))
                + frac_div(x1[r], Fraction(2, 1))
                + x1[r] * y1[c]
            )
    for r in (2, 3):
        W_r = frac_div(Fraction(8, 3), frac_sq(eps1 + rg1[r]))
        for c in (0, 1):
            u1[r][c] = W_r * y1[c]
    W_c2 = frac_div(Fraction(8, 3), frac_sq(eps1 + cg1[2]))
    for r in (0, 1):
        u1[r][2] = W_c2 * x1[r]
    reg.check(verify_unnormalized_allocation(A1, x1, y1, u1, eps1), "Theorem 1(4) 3-way core mixture certifies G1")
    thm1_rhs = (
        frac_div(Fraction(24, 1), frac_sq(eps1))
        + frac_div(Fraction(8, 3), frac_sq(eps1 + rg1[2]))
        + frac_div(Fraction(8, 3), frac_sq(eps1 + rg1[3]))
        + frac_div(Fraction(8, 3), frac_sq(eps1 + cg1[2]))
    )
    reg.check(mat_total(u1) == thm1_rhs, "Theorem 1(4) total allocation matches closed-form upper bound exactly")

    # 1(c) Strict PSNE (k=1) exact waterfilling certificate (equal-gap K = r^2)
    for r_int in (1, 2, 3, 4):
        K = r_int * r_int
        gamma = Fraction(1, 2)
        a_val = frac_div(frac_sq(gamma), Fraction(2, 1))
        # Exact KKT solution: (a*u0 - 1)^2 = K => a*u0 = 1 + r_int => u0 = (1 + r_int) / a
        u0_star = frac_div(Fraction(1 + r_int, 1), a_val)
        kkt_sum = Fraction(K, 1) * frac_inv(frac_sq(a_val * u0_star - Fraction(1, 1)))
        reg.check(kkt_sum == Fraction(1, 1), "Strict-PSNE KKT equation exact for K=" + str(K))
        T_exact = u0_star + Fraction(K, 1) * frac_inv(a_val - frac_inv(u0_star))
        S_val = Fraction(K, 1) * frac_inv(frac_sq(gamma))
        inv_g = frac_inv(gamma)
        upper_closed = Fraction(2, 1) * frac_sq(inv_g + Fraction(r_int, 1) * inv_g)
        lower_closed = Fraction(2, 1) * (S_val + frac_sq(inv_g))
        reg.check(T_exact == upper_closed and T_exact > lower_closed, "Strict-PSNE equal-gap exact formula & lower bound for K=" + str(K))

    # 1(d) Global 1/sqrt(2)-Lipschitz check (squared form: |sqrt(f1)-sqrt(f2)| <= L/sqrt(2)
    # <=> (f1 + f2 - L^2/2)^2 <= 4*f1*f2 whenever f1+f2 >= L^2/2, or |f1 - f2| <= (L/sqrt(2))*(sqrt(f1)+sqrt(f2)))
    # Equivalent exact rational check without square roots:
    # Let D = L^2/2 = ||A - A'||_inf^2 / 2. Then |sqrt(f1) - sqrt(f2)| <= sqrt(D)
    # iff f1 + f2 - D <= 2*sqrt(f1*f2) iff (f1 + f2 - D <= 0) OR (f1 + f2 - D)^2 <= 4*f1*f2.
    A1_pert = [[A1[r][c] + (Fraction(1, 20) if (r + c) % 2 == 0 else Fraction(-1, 20)) for c in range(3)] for r in range(4)]
    L_inf = Fraction(1, 20)
    f_A = exact_f_value(A1, x1, y1, w_cross, eps1)
    f_Ap = exact_f_value(A1_pert, x1, y1, w_cross, eps1)
    D_lip = frac_div(frac_sq(L_inf), Fraction(2, 1))
    diff_lip = f_A + f_Ap - D_lip
    lip_ok = (diff_lip <= 0) or (frac_sq(diff_lip) <= Fraction(4, 1) * f_A * f_Ap)
    reg.check(lip_ok, "Theorem 1(5) global 1/sqrt(2)-Lipschitz bound certified on (A1, A1_pert)")

    # 1(e) Boundary / counterexample witnesses for Theorem 1(2), Theorem 1(3), and Stage 2 u.s.c.
    # (i) Zero-info witness: A = 0_{2x2}, x = y = e_1, eps = 0 -> f* = 0 allows off-cross w_{22} = 1
    A0_22 = [[Fraction(0, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(0, 1)]]
    e1_2 = [Fraction(1, 1), Fraction(0, 1)]
    w_on_cross = [[Fraction(1, 3), Fraction(1, 3)], [Fraction(1, 3), Fraction(0, 1)]]
    w_off_cross = [[Fraction(0, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]
    reg.check(
        is_eps_ne(A0_22, e1_2, e1_2, Fraction(0, 1))
        and exact_f_value(A0_22, e1_2, e1_2, w_on_cross, Fraction(0, 1)) == Fraction(0, 1)
        and exact_f_value(A0_22, e1_2, e1_2, w_off_cross, Fraction(0, 1)) == Fraction(0, 1),
        "Boundary witness (i): A=0_{2x2}, x=y=e_1, eps=0 has f*=0 attained by off-cross w_{22}=1",
    )

    # (ii) Non-unique fixed-block witness: A = 0_{2x3}, x = (1/2, 1/2), y = e_1, eps = 1
    A0_23 = [
        [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
    ]
    x_half = [Fraction(1, 2), Fraction(1, 2)]
    y_e1_3 = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    w_prop = [
        [Fraction(1, 8), Fraction(1, 16), Fraction(5, 16)],
        [Fraction(1, 8), Fraction(1, 16), Fraction(5, 16)],
    ]
    w_nonprop = [
        [Fraction(1, 8), Fraction(1, 16), Fraction(1, 8)],
        [Fraction(1, 8), Fraction(1, 16), Fraction(1, 2)],
    ]
    f_prop = exact_f_value(A0_23, x_half, y_e1_3, w_prop, Fraction(1, 1))
    f_nonprop = exact_f_value(A0_23, x_half, y_e1_3, w_nonprop, Fraction(1, 1))
    reg.check(
        mat_total(w_prop) == Fraction(1, 1)
        and mat_total(w_nonprop) == Fraction(1, 1)
        and f_prop == Fraction(1, 24)
        and f_nonprop == Fraction(1, 24),
        "Boundary witness (ii): A=0_{2x3} fixed-block proportional & non-proportional splits both attain f=1/24",
    )
    v_col3_prop = variance_col_j(x_half, y_e1_3, w_prop, 2)
    v_col3_nonprop = variance_col_j(x_half, y_e1_3, w_nonprop, 2)
    reg.check(
        v_col3_prop == Fraction(28, 5)
        and v_col3_nonprop == Fraction(13, 2)
        and v_col3_prop < v_col3_nonprop,
        "Boundary witness (ii): proportional split strictly minimizes col-3 variance (28/5 < 13/2)",
    )

    # (ii-b) Infinite-core boundary witness: x=(1/2, 1/2), y=e_1, w_{11}=0, w_{21}=1/2 => V_col2 = +inf for every split
    y_e1_2 = [Fraction(1, 1), Fraction(0, 1)]
    w_infcore_prop = [
        [Fraction(0, 1), Fraction(1, 4)],
        [Fraction(1, 2), Fraction(1, 4)],
    ]
    w_infcore_nonprop = [
        [Fraction(0, 1), Fraction(1, 8)],
        [Fraction(1, 2), Fraction(3, 8)],
    ]
    reg.check(
        mat_total(w_infcore_prop) == Fraction(1, 1)
        and mat_total(w_infcore_nonprop) == Fraction(1, 1)
        and variance_col_j(x_half, y_e1_2, w_infcore_prop, 1) is None
        and variance_col_j(x_half, y_e1_2, w_infcore_nonprop, 1) is None,
        "Boundary witness (ii-b): zero core weight w_{11}=0 yields infinite V_col2 for both splits",
    )

    # (iii) Discontinuity witness for f (upper semicontinuous, NOT jointly continuous):
    # A = 0_{2x2}, eps = 1, w = [[1/3,1/3],[1/3,0]]: f(e_1, e_1) = 1/12 vs f((1-h, h), e_1) = 0 for h > 0
    f_at_e1 = exact_f_value(A0_22, e1_2, e1_2, w_on_cross, Fraction(1, 1))
    disc_zero_ok = all(
        exact_f_value(A0_22, [Fraction(1, 1) - h, h], e1_2, w_on_cross, Fraction(1, 1)) == Fraction(0, 1)
        for h in (Fraction(1, 10), Fraction(1, 1000), Fraction(1, 1000000))
    )
    reg.check(
        f_at_e1 == Fraction(1, 12) and disc_zero_ok,
        "Boundary witness (iii): A=0_{2x2}, eps=1 discontinuity f=1/12 at e_1 vs f=0 at (1-h,h)",
    )

    # (iv) Weak PSNE at eps > 0 scalar waterfilling exact certificate (0_{3x3}, K=4=2^2, eps=1/2 -> T=72)
    A0_33 = [[Fraction(0, 1) for _ in range(3)] for _ in range(3)]
    e1_3 = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    u_weak_psne = [
        [Fraction(24, 1), Fraction(12, 1), Fraction(12, 1)],
        [Fraction(12, 1), Fraction(0, 1), Fraction(0, 1)],
        [Fraction(12, 1), Fraction(0, 1), Fraction(0, 1)],
    ]
    reg.check(
        is_eps_ne(A0_33, e1_3, e1_3, Fraction(0, 1))
        and verify_unnormalized_allocation(A0_33, e1_3, e1_3, u_weak_psne, Fraction(1, 2))
        and mat_total(u_weak_psne) == Fraction(72, 1),
        "Theorem 1(3) weak PSNE at eps=1/2 on 0_{3x3} attains exact waterfilling T=72",
    )

    reg.end_section(EXPECTED_SECTION_COUNTS["theorem1_characteristic_time"])


# ---------------------------------------------------------------------------
# Section 3: Theorem 2 Shapley-Snow Stability & Slack Conservation
# ---------------------------------------------------------------------------

def run_section_3(reg):
    reg.begin_section("theorem2_shapley_snow_stability")

    # Non-symmetric 5x4 game with unique support-3 NE (k = 3):
    # Active 3x3 block: cyclic Rock-Paper-Scissors + positive diagonal shift:
    # A_{I,J} = [[2, 0, 1], [1, 2, 0], [0, 1, 3]]
    # Solve M_{I,J} * [y*; v] = [0, 0, 0, 1]^T and [x*^T, -v] * M_{I,J} = [0, 0, 0, -1]
    A_core = [
        [Fraction(2, 1), Fraction(0, 1), Fraction(1, 1)],
        [Fraction(1, 1), Fraction(2, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(1, 1), Fraction(3, 1)],
    ]
    M_aug = [
        [A_core[0][0], A_core[0][1], A_core[0][2], Fraction(-1, 1)],
        [A_core[1][0], A_core[1][1], A_core[1][2], Fraction(-1, 1)],
        [A_core[2][0], A_core[2][1], A_core[2][2], Fraction(-1, 1)],
        [Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(0, 1)],
    ]
    M_inv = mat_inv_exact(M_aug)
    I4 = [[Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(4)] for i in range(4)]
    reg.check(mat_mul(M_aug, M_inv) == I4, "5x4 game (k=3) exact M_{I,J} * M_{I,J}^{-1} = I_4")
    reg.check(mat_mul(M_inv, M_aug) == I4, "5x4 game (k=3) exact M_{I,J}^{-1} * M_{I,J} = I_4")

    P = [[M_inv[i][j] for j in range(3)] for i in range(3)]
    y_core = [M_inv[i][3] for i in range(3)]
    x_core = [-M_inv[3][j] for j in range(3)]
    v_star = M_inv[3][3]
    reg.check(all(z > 0 for z in x_core) and sum(x_core) == Fraction(1, 1), "k=3 x*_I strictly positive on simplex")
    reg.check(all(z > 0 for z in y_core) and sum(y_core) == Fraction(1, 1), "k=3 y*_J strictly positive on simplex")

    # Verify the four Shapley-Snow identities of P
    ones3 = [Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)]
    zeros3 = [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]
    reg.check(mat_vec(P, ones3) == zeros3, "k=3 Shapley-Snow P * 1 = 0")
    reg.check(mat_vec(mat_T(P), ones3) == zeros3, "k=3 Shapley-Snow 1^T * P = 0")
    AP = mat_mul(A_core, P)
    PA = mat_mul(P, A_core)
    AP_target = [[(Fraction(1, 1) if i == j else Fraction(0, 1)) - x_core[j] for j in range(3)] for i in range(3)]
    PA_target = [[(Fraction(1, 1) if i == j else Fraction(0, 1)) - y_core[i] for j in range(3)] for i in range(3)]
    reg.check(AP == AP_target, "k=3 Shapley-Snow A_{I,J} * P = I - 1 * x*^T")
    reg.check(PA == PA_target, "k=3 Shapley-Snow P * A_{I,J} = I - y* * 1^T")

    # Embed A_core into 5x4 game A54 with strict off-support gaps
    A54 = [
        [Fraction(2, 1), Fraction(0, 1), Fraction(1, 1), Fraction(2, 1)],
        [Fraction(1, 1), Fraction(2, 1), Fraction(0, 1), Fraction(2, 1)],
        [Fraction(0, 1), Fraction(1, 1), Fraction(3, 1), Fraction(3, 1)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(4, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(-2, 1)],
    ]
    x54 = x_core + [Fraction(0, 1), Fraction(0, 1)]
    y54 = y_core + [Fraction(0, 1)]
    reg.check(is_eps_ne(A54, x54, y54, Fraction(0, 1)), "5x4 game exact NE verified")
    rg54 = row_gaps(A54, x54, y54)
    cg54 = col_gaps(A54, x54, y54)
    reg.check(rg54[3] > 0 and rg54[4] > 0 and cg54[3] > 0, "5x4 game strict BKS off-support gaps")

    # Construct a perturbed strategy pair (x_p, y_p) in NE_eps(A54) with nonzero off-support mass!
    x_p = [
        x_core[0] - Fraction(1, 100),
        x_core[1] + Fraction(1, 200),
        x_core[2] - Fraction(1, 400),
        Fraction(1, 200),
        Fraction(1, 400),
    ]
    y_p = [
        y_core[0] + Fraction(1, 200),
        y_core[1] - Fraction(1, 100),
        y_core[2] + Fraction(1, 400),
        Fraction(1, 400),
    ]
    # Compute exact smallest eps making (x_p, y_p) an eps-NE
    rg_p = row_gaps(A54, x_p, y_p)
    cg_p = col_gaps(A54, x_p, y_p)
    eps_p = max([frac_pos(-g) for g in rg_p] + [frac_pos(-g) for g in cg_p])
    reg.check(eps_p > 0 and is_eps_ne(A54, x_p, y_p, eps_p), "Perturbed pair (x_p, y_p) is exact eps_p-NE")

    # Verify all 4 Universal Slack Conservation laws (Theorem 2(1))
    val_p = game_payoff(A54, x_p, y_p)
    reg.check(v_star - eps_p <= val_p <= v_star + eps_p, "Theorem 2(1)(i) value bound")
    Ay_p = mat_vec(A54, y_p)
    ATx_p = mat_vec(mat_T(A54), x_p)
    slack_r = sum(x_core[r] * (eps_p + val_p - Ay_p[r]) for r in range(3))
    slack_c = sum(y_core[c] * (eps_p + ATx_p[c] - val_p) for c in range(3))
    reg.check(slack_r <= Fraction(2, 1) * eps_p and slack_c <= Fraction(2, 1) * eps_p, "Theorem 2(1)(ii) slack conservation <= 2*eps")
    abs_r = sum(x_core[r] * frac_abs(Ay_p[r] - v_star) for r in range(3))
    abs_c = sum(y_core[c] * frac_abs(ATx_p[c] - v_star) for c in range(3))
    reg.check(abs_r <= Fraction(4, 1) * eps_p and abs_c <= Fraction(4, 1) * eps_p, "Theorem 2(1)(iii) weighted L1 payoff bound <= 4*eps")
    off_r = x_p[3] * rg54[3] + x_p[4] * rg54[4]
    off_c = y_p[3] * cg54[3]
    reg.check(off_r <= Fraction(2, 1) * eps_p and off_c <= Fraction(2, 1) * eps_p, "Theorem 2(1)(iv) off-support mass bound <= 2*eps")

    # Verify exact Shapley-Snow perturbation identities for y_J - y*_J and x_I - x*_I (Theorem 2(2))
    rhs_y_vec = [Ay_p[r] - v_star - A54[r][3] * y_p[3] for r in range(3)]
    Py = mat_vec(P, rhs_y_vec)
    y_diff_pred = [Py[c] - y_p[3] * y_core[c] for c in range(3)]
    y_diff_actual = [y_p[c] - y_core[c] for c in range(3)]
    reg.check(y_diff_pred == y_diff_actual, "Theorem 2(2) exact perturbation identity for y_J - y*_J")

    rhs_x_vec = [ATx_p[c] - v_star - (A54[3][c] * x_p[3] + A54[4][c] * x_p[4]) for c in range(3)]
    PTx = mat_vec(mat_T(P), rhs_x_vec)
    x_diff_pred = [PTx[r] - (x_p[3] + x_p[4]) * x_core[r] for r in range(3)]
    x_diff_actual = [x_p[r] - x_core[r] for r in range(3)]
    reg.check(x_diff_pred == x_diff_actual, "Theorem 2(2) exact perturbation identity for x_I - x*_I")

    # Verify explicit l1-stability bounds ||y - y*||_1 <= kappa_c * eps and ||x - x*||_1 <= kappa_r * eps
    P_col_l1 = [sum(frac_abs(P[i][r]) for i in range(3)) for r in range(3)]
    P_row_l1 = [sum(frac_abs(P[c][j]) for j in range(3)) for c in range(3)]
    PA_off_col = mat_vec(P, [A54[r][3] for r in range(3)])
    PA_off_norm = sum(frac_abs(z) for z in PA_off_col)
    G_c = cg54[3]
    kappa_c = Fraction(4, 1) * max(frac_div(P_col_l1[r], x_core[r]) for r in range(3)) + frac_div(
        Fraction(2, 1) * (Fraction(2, 1) + PA_off_norm), G_c
    )
    y_l1 = sum(frac_abs(a - b) for a, b in zip(y_p, y54, strict=True))
    reg.check(y_l1 <= kappa_c * eps_p, "Theorem 2(2) explicit l1-stability ||y - y*||_1 <= kappa_c * eps")

    PT_off_norms = [
        sum(frac_abs(z) for z in mat_vec(mat_T(P), [A54[i][c] for c in range(3)]))
        for i in (3, 4)
    ]
    G_r = min(rg54[3], rg54[4])
    kappa_r = Fraction(4, 1) * max(frac_div(P_row_l1[c], y_core[c]) for c in range(3)) + frac_div(
        Fraction(2, 1) * (Fraction(2, 1) + max(PT_off_norms)), G_r
    )
    x_l1 = sum(frac_abs(a - b) for a, b in zip(x_p, x54, strict=True))
    reg.check(x_l1 <= kappa_r * eps_p, "Theorem 2(2) explicit l1-stability ||x - x*||_1 <= kappa_r * eps")

    reg.end_section(EXPECTED_SECTION_COUNTS["theorem2_shapley_snow_stability"])


# ---------------------------------------------------------------------------
# Section 4: Theorem 3 Disjoint-Block KL Lower Bound Witnesses
# ---------------------------------------------------------------------------

def run_section_4(reg):
    reg.begin_section("theorem3_kl_lower_bounds")

    # Game G3: 4x3 unique-NE game with balanced k=2 core [[2, 0], [0, 2]],
    # off-support rows [0, 0] (Delta_r = 1) and [-1, -1] (Delta_r = 2),
    # off-support col [2, 2]^T (Delta_c = 1).
    A3 = [
        [Fraction(2, 1), Fraction(0, 1), Fraction(2, 1)],
        [Fraction(0, 1), Fraction(2, 1), Fraction(2, 1)],
        [Fraction(0, 1), Fraction(0, 1), Fraction(5, 1)],
        [Fraction(-1, 1), Fraction(-1, 1), Fraction(-3, 1)],
    ]
    x3 = [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1)]
    y3 = [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)]
    eps3 = Fraction(1, 20)
    reg.check(is_eps_ne(A3, x3, y3, Fraction(0, 1)), "G3 exact Nash equilibrium")

    # Verify pairwise disjointness of the 4 perturbation blocks:
    # Core I x J = {0,1}x{0,1}, Row 2 on J = {2}x{0,1}, Row 3 on J = {3}x{0,1}, Col 2 on I = {0,1}x{2}
    blk_core = {(r, c) for r in (0, 1) for c in (0, 1)}
    blk_r2 = {(2, c) for c in (0, 1)}
    blk_r3 = {(3, c) for c in (0, 1)}
    blk_c2 = {(r, 2) for r in (0, 1)}
    all_blks = [blk_core, blk_r2, blk_r3, blk_c2]
    union_sz = len(blk_core | blk_r2 | blk_r3 | blk_c2)
    sum_sz = sum(len(b) for b in all_blks)
    reg.check(union_sz == sum_sz and union_sz == 10, "Disjoint blocks cover 10 of 12 entries with zero overlap")

    # Compute exact kappa_c, kappa_r on G3 to get certified upper bounds on overline_Delta
    # For core [[2,0],[0,2]]: M_inv has P = [[1/4, -1/4], [-1/4, 1/4]]
    M3 = [
        [Fraction(2, 1), Fraction(0, 1), Fraction(-1, 1)],
        [Fraction(0, 1), Fraction(2, 1), Fraction(-1, 1)],
        [Fraction(1, 1), Fraction(1, 1), Fraction(0, 1)],
    ]
    M3_inv = mat_inv_exact(M3)
    P3 = [[M3_inv[i][j] for j in range(2)] for i in range(2)]
    reg.check(P3 == [[Fraction(1, 4), Fraction(-1, 4)], [Fraction(-1, 4), Fraction(1, 4)]], "G3 exact Shapley-Snow P3")

    # On G3: A_{2, :} = [0, 0, 5], A_{3, :} = [-1, -1, -3], G_r = 1, G_c = 1
    # rho_r = rho_c = 1 - 2*eps3 = 9/10
    rho = Fraction(1, 1) - Fraction(2, 1) * eps3
    # For any (x, y) in NE_{eps3}(A3): y_2 <= 2*eps3/1 = 1/10, and <x, Ay> <= 1 + eps3,
    # (Ay)_2 = 5*y_2 >= 0, so <x, Ay> - (Ay)_2 <= 1 + eps3 = 21/20!
    # (Ay)_3 = -1*(1-y_2) - 3*y_2 = -1 - 2*y_2 >= -1 - 4*eps3, so <x, Ay> - (Ay)_3 <= 2 + 5*eps3 = 9/4.
    # For col 2: (A^T x)_2 = 2*(1 - x_2 - x_3) + 5*x_2 - 3*x_3 <= 2 + 3*x_2 <= 2 + 6*eps3 = 23/10,
    # <x, Ay> >= 1 - eps3 = 19/20, so (A^T x)_2 - <x, Ay> <= 1 + 7*eps3 = 27/20.
    eta_r2 = frac_div(eps3 + Fraction(21, 20) + Fraction(1, 100), (Fraction(1, 1) - Fraction(2, 1) * eps3) * rho)
    eta_r3 = frac_div(eps3 + Fraction(9, 4) + Fraction(1, 100), (Fraction(1, 1) - eps3) * rho)
    eta_c2 = frac_div(eps3 + Fraction(27, 20) + Fraction(1, 100), (Fraction(1, 1) - Fraction(2, 1) * eps3) * rho)

    B_r2 = [[A3[r][c] + (eta_r2 if (r, c) in blk_r2 else Fraction(0, 1)) for c in range(3)] for r in range(4)]
    B_r3 = [[A3[r][c] + (eta_r3 if (r, c) in blk_r3 else Fraction(0, 1)) for c in range(3)] for r in range(4)]
    B_c2 = [[A3[r][c] - (eta_c2 if (r, c) in blk_c2 else Fraction(0, 1)) for c in range(3)] for r in range(4)]

    # Core ensemble B_core^{(0)}, B_core^{(1)} with S = {0, 1}, p_S = 1, q_S = 1/2
    # eta_core = 8*eps / (rho * 1 * (1 - 1/2)) = 16*eps / rho
    eta_core = frac_div(Fraction(16, 1) * eps3, rho)
    B_core0 = [[A3[r][c] + (eta_core if r == 0 and c in (0, 1) else Fraction(0, 1)) for c in range(3)] for r in range(4)]
    B_core1 = [[A3[r][c] + (eta_core if r == 1 and c in (0, 1) else Fraction(0, 1)) for c in range(3)] for r in range(4)]

    # Test on 4 concrete (x, y) in NE_{eps3}(A3) including exact NE and boundary points
    test_pairs = [
        (x3, y3),
        ([Fraction(41, 80), Fraction(39, 80), Fraction(0, 1), Fraction(0, 1)],
         [Fraction(39, 80), Fraction(41, 80), Fraction(0, 1)]),
        ([Fraction(49, 100), Fraction(49, 100), Fraction(1, 50), Fraction(0, 1)],
         [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)]),
        ([Fraction(1, 2), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1)],
         [Fraction(49, 100), Fraction(49, 100), Fraction(1, 50)]),
    ]
    for idx, (tx, ty) in enumerate(test_pairs):
        reg.check(is_eps_ne(A3, tx, ty, eps3), "G3 test pair " + str(idx) + " in NE_eps(A3)")
        reg.check(
            (not is_eps_ne(B_r2, tx, ty, eps3))
            and (not is_eps_ne(B_r3, tx, ty, eps3))
            and (not is_eps_ne(B_c2, tx, ty, eps3)),
            "G3 test pair " + str(idx) + " excluded from all 3 off-support alternatives",
        )
        core_cov = Fraction(1, 2) * (
            (Fraction(1, 1) if is_eps_ne(B_core0, tx, ty, eps3) else Fraction(0, 1))
            + (Fraction(1, 1) if is_eps_ne(B_core1, tx, ty, eps3) else Fraction(0, 1))
        )
        # Bound (1 + q_S)/2 = 3/4
        reg.check(core_cov <= Fraction(3, 4), "G3 test pair " + str(idx) + " core ensemble overlap <= (1+q_S)/2 = 3/4")

    # Verify exact ensemble weighted KL denominator on I x J equals q_S * eta_core^2 = (1/2)*eta_core^2
    max_entry_sq = Fraction(0, 1)
    for r in range(4):
        for c in range(3):
            v = Fraction(1, 2) * frac_sq(A3[r][c] - B_core0[r][c]) + Fraction(1, 2) * frac_sq(A3[r][c] - B_core1[r][c])
            if (r, c) not in blk_core:
                if v != 0:
                    raise VerificationError("Core ensemble leaked outside I x J")
            if v > max_entry_sq:
                max_entry_sq = v
    reg.check(max_entry_sq == Fraction(1, 2) * frac_sq(eta_core), "Core ensemble max weighted shift = q_S * eta_core^2")

    # Strict PSNE (k=1) single-entry core perturbation certificate (Theorem 3(2))
    A_psne = [
        [Fraction(0, 1), Fraction(1, 2), Fraction(1, 1)],
        [Fraction(-1, 2), Fraction(1, 1), Fraction(1, 1)],
    ]
    eps_p1 = Fraction(1, 20)
    rho_p1 = Fraction(1, 1) - Fraction(2, 1) * frac_div(eps_p1, Fraction(1, 2))  # 4/5
    # On A_psne, for (x,y) in NE_{eps_p1}(A_psne): y_0 >= 4/5, x_0 >= 4/5, <x,Ay> <= eps_p1,
    # (Ay)_1 = -1/2 * y_0 + 1*(1 - y_0) >= -1/2, so <x,Ay> - (Ay)_1 <= 1/2 + eps_p1 = 11/20.
    eta_p1 = frac_div(eps_p1 + Fraction(11, 20) + Fraction(1, 100), frac_sq(rho_p1))
    B_psne = [
        [A_psne[0][0] - eta_p1, A_psne[0][1], A_psne[0][2]],
        [A_psne[1][0], A_psne[1][1], A_psne[1][2]],
    ]
    x_p1 = [Fraction(1, 1), Fraction(0, 1)]
    y_p1 = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    reg.check(is_eps_ne(A_psne, x_p1, y_p1, Fraction(0, 1)) and (not is_eps_ne(B_psne, x_p1, y_p1, eps_p1)), "Strict-PSNE single-entry core perturbation excludes PSNE")

    # Exact rho_c^2 / rho_r^2 prefactor check in Theorem 3(2) & 3(4) at fixed eps3 = 1/20 (rho = 9/10 < 1)
    q_s = Fraction(1, 2)
    coeff_with_rho = frac_div(
        frac_sq(rho) * frac_sq(Fraction(1, 1) - q_s),
        Fraction(32, 1) * q_s * frac_sq(eps3),
    )
    coeff_from_eta = frac_div(Fraction(2, 1), q_s * frac_sq(eta_core))
    coeff_no_rho = frac_div(
        frac_sq(Fraction(1, 1) - q_s),
        Fraction(32, 1) * q_s * frac_sq(eps3),
    )
    reg.check(
        coeff_with_rho == coeff_from_eta
        and coeff_with_rho == frac_sq(rho) * coeff_no_rho
        and coeff_with_rho < coeff_no_rho,
        "Theorem 3(2) retains exact rho_c^2 factor (81/100) strictly below rho=1 at fixed eps3=1/20",
    )
    asymp_core_slope = frac_sq(rho) * frac_div(
        frac_pow(Fraction(1, 1) - q_s, 3) * Fraction(2, 1),
        Fraction(64, 1) * frac_sq(eps3),
    )
    reg.check(
        asymp_core_slope == coeff_with_rho * frac_div(Fraction(1, 1) - q_s, Fraction(2, 1)),
        "Theorem 3(4) balanced core asymptotic slope retains exact max(rho_c^2, rho_r^2) factor",
    )

    reg.end_section(EXPECTED_SECTION_COUNTS["theorem3_kl_lower_bounds"])


# ---------------------------------------------------------------------------
# Section 5: Theorem 4 Exact Structural Separations (4a and 4b)
# ---------------------------------------------------------------------------

def run_section_5(reg):
    reg.begin_section("theorem4_structural_separations")

    # Theorem 4(a): Bounded n x 2 Shapley-Snow Leverage Separation
    cases_4a = [
        (3, Fraction(1, 40)),
        (10, Fraction(1, 40)),
        (50, Fraction(1, 100)),
        (10000, Fraction(1, 1000)),
    ]
    for n, eps in cases_4a:
        A = [[eps, -eps], [-eps, eps]] + [
            [-Fraction(10, 1) * eps + Fraction(1, 2), -Fraction(10, 1) * eps - Fraction(1, 2)]
            for _ in range(n - 2)
        ]
        # Bounded in [-1, 1]
        in_box = all(Fraction(-1, 1) <= val <= Fraction(1, 1) for row in A for val in row)
        reg.check(in_box, "4(a) A(" + str(n) + "," + str(eps) + ") in [-1,1]^{n x 2}")

        x_star = [Fraction(1, 2), Fraction(1, 2)] + [Fraction(0, 1)] * (n - 2)
        y_star = [Fraction(1, 2), Fraction(1, 2)]
        reg.check(is_eps_ne(A, x_star, y_star, Fraction(0, 1)), "4(a) exact NE verified for n=" + str(n))
        rg = row_gaps(A, x_star, y_star)
        reg.check(all(rg[i] == Fraction(10, 1) * eps for i in range(2, n)), "4(a) exact BKS gaps 10*eps for n=" + str(n))

        # Shifted eps/2-NE and exact rational allocation u
        x_til = x_star
        y_til = [Fraction(1, 4), Fraction(3, 4)]
        reg.check(is_eps_ne(A, x_til, y_til, frac_div(eps, Fraction(2, 1))), "4(a) shifted pair in NE_{eps/2} for n=" + str(n))

        inv_eps2 = frac_inv(frac_sq(eps))
        u = [[inv_eps2, Fraction(3, 1) * inv_eps2], [inv_eps2, Fraction(3, 1) * inv_eps2]] + [
            [Fraction(17, 2), Fraction(51, 2)] for _ in range(n - 2)
        ]
        reg.check(verify_unnormalized_allocation(A, x_til, y_til, u, eps), "4(a) allocation certifies T_ans* <= 8/eps^2 + 34(n-2) for n=" + str(n))
        T_up = mat_total(u)
        T_lo_exact_ne = frac_div(Fraction(2 * (n - 2), 1), Fraction(121, 1) * frac_sq(eps))
        reg.check(T_up == Fraction(8, 1) * inv_eps2 + Fraction(34 * (n - 2), 1), "4(a) exact allocation sum for n=" + str(n))
        if n == 10000 and eps == Fraction(1, 1000):
            # Exact separation ratio > 19
            reg.check(T_lo_exact_ne > Fraction(19, 1) * T_up, "4(a) separation ratio > 19 at n=10000, eps=1/1000")

        # Direct identical-gap-vector comparison game A_tilde(n, eps) with off-support rows (-10*eps, -10*eps)
        A_tilde = [[eps, -eps], [-eps, eps]] + [
            [-Fraction(10, 1) * eps, -Fraction(10, 1) * eps] for _ in range(n - 2)
        ]
        tilde_in_box = all(Fraction(-1, 1) <= val <= Fraction(1, 1) for row in A_tilde for val in row)
        reg.check(
            tilde_in_box
            and is_eps_ne(A_tilde, x_star, y_star, Fraction(0, 1))
            and row_gaps(A_tilde, x_star, y_star) == rg,
            "4(c) A_tilde(" + str(n) + "," + str(eps) + ") in [-1,1]^{n x 2} has identical exact NE & BKS gaps",
        )
        row_lb_coeff = frac_div(
            Fraction(2, 1) * frac_sq(Fraction(4, 5)),
            frac_sq(Fraction(12, 1) * eps),
        )
        reg.check(
            row_lb_coeff == frac_div(Fraction(2, 1), Fraction(225, 1) * frac_sq(eps)),
            "4(c) A_tilde whole-row Theorem 3(3) coefficient equals 2/(225*eps^2) for n=" + str(n),
        )
        if n == 10000 and eps == Fraction(1, 1000):
            reg.check(
                Fraction(n - 2, 1) * row_lb_coeff > Fraction(10, 1) * T_up,
                "4(c) identical-gap unrestricted PAC lower bound on A_tilde exceeds 10x T_ans*(A)",
            )

    # Theorem 4(b): Full-Support Skewed Collapse (vanishing 1/eps^2)
    cases_4b = [
        (2, Fraction(1, 2)),
        (3, Fraction(1, 10)),
        (5, Fraction(1, 100)),
        (10, Fraction(1, 100)),
    ]
    for k, eps in cases_4b:
        M = frac_div(Fraction(8 * (k - 1), 1), eps)
        A = [
            [(Fraction(1, 1) if i == 0 else M) if i == j else Fraction(0, 1) for j in range(k)]
            for i in range(k)
        ]
        denom = M + Fraction(k - 1, 1)
        x_star = [frac_div(M, denom)] + [frac_div(Fraction(1, 1), denom)] * (k - 1)
        y_star = list(x_star)
        reg.check(is_eps_ne(A, x_star, y_star, Fraction(0, 1)), "4(b) exact full-support NE for k=" + str(k))

        # Lower bound at exact NE >= (k-1)/eps^2
        t_lo = frac_div(
            Fraction(2 * (k - 1), 1) * frac_sq(Fraction(1, 1) - frac_inv(denom)),
            frac_sq(eps),
        )
        reg.check(t_lo >= frac_div(Fraction(k - 1, 1), frac_sq(eps)), "4(b) exact-NE lower bound >= (k-1)/eps^2 for k=" + str(k))

        # Shifted eps/2-NE (tilde_x, e_1) with pure column e_1
        x_til = [Fraction(1, 1) - frac_div(eps, Fraction(2, 1))] + [
            frac_div(eps, Fraction(2 * (k - 1), 1))
        ] * (k - 1)
        y_til = [Fraction(1, 1)] + [Fraction(0, 1)] * (k - 1)
        reg.check(is_eps_ne(A, x_til, y_til, frac_div(eps, Fraction(2, 1))), "4(b) shifted pair (tilde_x, e_1) in NE_{eps/2} for k=" + str(k))

        # Explicit eps-independent allocation u with total 5k + 11
        u = [[Fraction(0, 1) for _ in range(k)] for _ in range(k)]
        u[0][0] = Fraction(16, 1)
        for r in range(1, k):
            u[r][0] = Fraction(4, 1)
        for j in range(1, k):
            for r in range(k):
                u[r][j] = x_til[r]
        reg.check(verify_unnormalized_allocation(A, x_til, y_til, u, eps), "4(b) eps-independent allocation certifies k=" + str(k))
        T_up = mat_total(u)
        reg.check(T_up == Fraction(5 * k + 11, 1), "4(b) allocation total equals 5k + 11 for k=" + str(k))
        if k == 10 and eps == Fraction(1, 100):
            reg.check(t_lo > Fraction(1000, 1) * T_up, "4(b) separation ratio > 1000 at k=10, eps=1/100")

        # Direct full-support comparison against I_k (same support size k, empty off-support gaps)
        I_k = [
            [Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(k)]
            for i in range(k)
        ]
        u_unif = [Fraction(1, k)] * k
        reg.check(
            is_eps_ne(I_k, u_unif, u_unif, Fraction(0, 1))
            and all(g == Fraction(0, 1) for g in row_gaps(I_k, u_unif, u_unif))
            and all(g == Fraction(0, 1) for g in col_gaps(I_k, u_unif, u_unif)),
            "4(c) I_" + str(k) + " exact full-support NE with empty off-support gaps",
        )
        if k == 10 and eps == Fraction(1, 100):
            ik_lb_slope = frac_div(
                frac_pow(Fraction(1, 1) - Fraction(1, k), 3) * Fraction(k, 1),
                Fraction(64, 1) * frac_sq(eps),
            )
            reg.check(
                ik_lb_slope > Fraction(18, 1) * T_up,
                "4(c) I_10 Theorem 3(2) asymptotic lower bound exceeds 18x T_ans*(A(10, M))",
            )

    reg.end_section(EXPECTED_SECTION_COUNTS["theorem4_structural_separations"])


# ---------------------------------------------------------------------------
# Section 6: Theorem 5 (GLR-NE) & Theorem 6 (Uncoupled No-Regret Separation)
# ---------------------------------------------------------------------------

def run_section_6(reg):
    reg.begin_section("theorem5_and_6_glr_and_uncoupled")

    # Theorem 5(a): Gaussian-mixture variance factor N/(N+eta) >= 1/(1+eta) for N >= 1, eta > 0
    for N_int in (1, 2, 10, 1000):
        for eta in (Fraction(1, 100), Fraction(1, 4), Fraction(1, 1)):
            lhs = frac_div(Fraction(N_int, 1), Fraction(N_int, 1) + eta)
            rhs = frac_inv(Fraction(1, 1) + eta)
            reg.check(lhs >= rhs, "Lemma 5.1 ratio N/(N+eta) >= 1/(1+eta) for N=" + str(N_int) + ", eta=" + str(eta))

    # Theorem 5(b): Deterministic C-tracking deficit invariant over 60 rounds on 3x2 = 6 entries
    w_target = [
        Fraction(1, 3), Fraction(1, 6),
        Fraction(1, 6), Fraction(1, 12),
        Fraction(1, 6), Fraction(1, 12),
    ]
    counts = [0, 0, 0, 0, 0, 0]
    deficit_ok = True
    sum_zero_ok = True
    for t in range(1, 61):
        # Pull argmax_a (t * w_a - counts[a])
        best_idx = 0
        best_val = Fraction(t, 1) * w_target[0] - Fraction(counts[0], 1)
        for idx in range(1, 6):
            val = Fraction(t, 1) * w_target[idx] - Fraction(counts[idx], 1)
            if val > best_val:
                best_val = val
                best_idx = idx
        counts[best_idx] += 1
        deficits = [Fraction(t, 1) * w_target[idx] - Fraction(counts[idx], 1) for idx in range(6)]
        if sum(deficits) != Fraction(0, 1):
            sum_zero_ok = False
        if min(deficits) < Fraction(1, 6) - Fraction(1, 1) or max(deficits) > Fraction(5, 1):
            deficit_ok = False
    reg.check(sum_zero_ok and deficit_ok, "Theorem 5 pre-pull tracking invariants sum(D)=0 and D in [1/K-1, K-1]")

    # Theorem 5(c): GLR error-event dominance: if (x_hat, y_hat) not in NE_eps(A),
    # then (1/2) * ||A_hat - A||_N^2 >= N_tot * f(A_hat, x_hat, y_hat, N / N_tot)
    A_true = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]
    A_hat = [[Fraction(3, 5), Fraction(1, 2)], [Fraction(0, 1), Fraction(1, 5)]]
    x_hat = [Fraction(1, 1), Fraction(0, 1)]
    y_hat = [Fraction(0, 1), Fraction(1, 1)]
    eps_glr = Fraction(1, 10)
    # On A_hat: (A_hat e_2) = [1/2, 1/5], max=1/2 at row 1; (A_hat^T e_1) = [3/5, 1/2], min=1/2 at col 2
    reg.check(is_eps_ne(A_hat, x_hat, y_hat, eps_glr), "GLR witness (x_hat, y_hat) in NE_eps(A_hat)")
    reg.check(not is_eps_ne(A_true, x_hat, y_hat, eps_glr), "GLR witness (x_hat, y_hat) NOT in NE_eps(A_true) (fail-closed)")
    N_mat = [[Fraction(10, 1), Fraction(20, 1)], [Fraction(15, 1), Fraction(5, 1)]]
    N_tot = mat_total(N_mat)
    w_emp = [[frac_div(N_mat[r][c], N_tot) for c in range(2)] for r in range(2)]
    Z_glr = N_tot * exact_f_value(A_hat, x_hat, y_hat, w_emp, eps_glr)
    emp_kl = frac_div(weighted_sq_dist(A_hat, A_true, N_mat), Fraction(2, 1))
    reg.check(emp_kl >= Z_glr and Z_glr > 0, "Theorem 5 GLR error-event dominance (1/2)||A_hat - A||_N^2 >= Z_glr > 0")

    # Theorem 6: Exact verification of A_m in [-1, 1]^{2 x m} for perfect-square m
    for root_m in (4, 8, 16, 32):
        m = root_m * root_m
        Delta = Fraction(1, root_m)
        A_m = [
            [Fraction(0, 1)] + [Fraction(1, 2)] * (m - 1),
            [-Delta] + [Fraction(1, 1)] * (m - 1),
        ]
        in_box = all(Fraction(-1, 1) <= val <= Fraction(1, 1) for row in A_m for val in row)
        x_psne = [Fraction(1, 1), Fraction(0, 1)]
        y_psne = [Fraction(1, 1)] + [Fraction(0, 1)] * (m - 1)
        rg_m = row_gaps(A_m, x_psne, y_psne)
        cg_m = col_gaps(A_m, x_psne, y_psne)
        H_star = frac_inv(frac_sq(Delta)) + Fraction(m - 1, 1) * frac_inv(frac_sq(Fraction(1, 2)))
        reg.check(
            in_box
            and is_eps_ne(A_m, x_psne, y_psne, Fraction(0, 1))
            and rg_m[1] == Delta
            and all(cg_m[j] == Fraction(1, 2) for j in range(1, m))
            and H_star == Fraction(5 * m - 4, 1),
            "Theorem 6 A_m strict PSNE & H_star = 5m - 4 for m=" + str(m),
        )
        # Check stationary alternative B^{(j)} (col 1 replaced by (-1, -1)^T) inside closed box [-1, 1]^{2 x m}:
        eps_m = Fraction(1, 4 * m)
        B_j = [
            [A_m[0][c] if c != 1 else Fraction(-1, 1) for c in range(m)],
            [A_m[1][c] if c != 1 else Fraction(-1, 1) for c in range(m)],
        ]
        Bj_in_box = all(Fraction(-1, 1) <= val <= Fraction(1, 1) for row in B_j for val in row)
        min_gap_Bj = min(
            min(B_j[0][c] - B_j[0][1] for c in range(m) if c != 1),
            min(B_j[1][c] - B_j[1][1] for c in range(m) if c != 1),
        )
        max_shift_Bj = max(frac_abs(A_m[0][1] - B_j[0][1]), frac_abs(A_m[1][1] - B_j[1][1]))
        rho_r_m = Fraction(1, 1) - frac_div(Fraction(2, 1) * eps_m, Delta)
        reg.check(
            Bj_in_box
            and min_gap_Bj == Fraction(1, 1) - Delta
            and min_gap_Bj >= Fraction(3, 4)
            and max_shift_Bj == Fraction(2, 1)
            and rho_r_m >= Fraction(1, 2),
            "Theorem 6 bounded alternative B^{(j)} exact dominance & KL bounds for m=" + str(m),
        )
        # Bounded-B^{(j)} disjoint-answer-set check: 4*eps_m < 1 - eps_m / (1 - Delta)
        y_ub_Am = Fraction(4, 1) * eps_m
        y_lb_Bj = Fraction(1, 1) - frac_div(eps_m, Fraction(1, 1) - Delta)
        y_col1 = [Fraction(0, 1), Fraction(1, 1)] + [Fraction(0, 1)] * (m - 2)
        reg.check(
            y_ub_Am < y_lb_Bj
            and (not is_eps_ne(B_j, x_psne, y_psne, eps_m))
            and is_eps_ne(B_j, x_psne, y_col1, Fraction(0, 1))
            and (not is_eps_ne(A_m, x_psne, y_col1, eps_m)),
            "Theorem 6 bounded-B^{(j)} disjoint answer sets 4*eps < 1 - eps/(1-Delta) for m=" + str(m),
        )

    reg.end_section(EXPECTED_SECTION_COUNTS["theorem5_and_6_glr_and_uncoupled"])


def main():
    reg = CheckRegistry()
    run_section_0(reg)
    run_section_1(reg)
    run_section_2(reg)
    run_section_3(reg)
    run_section_4(reg)
    run_section_5(reg)
    run_section_6(reg)
    sections, total = reg.summary()
    if sections != EXPECTED_SECTION_COUNTS:
        raise VerificationError(
            "Section check counts mismatch: expected "
            + repr(EXPECTED_SECTION_COUNTS)
            + ", got "
            + repr(sections)
        )
    expected_total = sum(EXPECTED_SECTION_COUNTS.values())
    if total != expected_total:
        raise VerificationError(
            "Total check count mismatch: expected " + str(expected_total) + ", got " + str(total)
        )
    print("ALL VERIFICATION CHECKS PASSED (ZERO FLOATS, EXACT RATIONAL + SYMBOLIC)")
    for name, cnt in sections.items():
        print("  " + name + ": " + str(cnt) + " exact checks")
    print("TOTAL EXACT CHECKS: " + str(total))


if __name__ == "__main__":
    main()
