#!/usr/bin/env python3
"""
Standalone zero-float exact rational verifier for:
  Chae, Kim, & Kim (COLT 2023, PMLR 195:5957-5964)
  "Open Problem: Is There a First-Order Method that Only Converges to Local Minimax Optima?"

Execution requirement:
  python3 -I -O -W error verify.py

Hard hygiene & soundness guarantees:
  - Pure Python 3 standard library only (zero third-party imports).
  - ZERO float or complex literals, ZERO float/complex/pow calls, ZERO float-capable imports.
  - ZERO `assert` statements (enforced via AST self-audit so `-O` never strips checks).
  - ZERO `/` true-division operators and ZERO `**` power operators anywhere in the AST
    (all rational division goes through exact `fdiv`; all non-negative integer powers go
    through exact `fpow` / `mp_pow`).
  - Exact runtime subclass guards (`type(x) is int`, `type(x) is Fraction`).
  - Exact symbolic multivariate polynomial certification over Q[...] for universal
    algebraic identities, paired with exact rational witness checks.
  - Self-enforcing section and EXACT check-count registry with fail-closed negative controls.
"""

import ast
import json
import os
import sys
from fractions import Fraction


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
    for _ in range(exp):
        res = res * a
    return res


def fabs(a: Fraction) -> Fraction:
    require_exact_frac(a, "arg")
    return -a if a < F(0) else a


# ---------------------------------------------------------------------------
# Exact Symbolic Multivariate Polynomial Ring over Q[x_0, ..., x_{n-1}]
# ---------------------------------------------------------------------------

class MPoly:
    """Exact sparse multivariate polynomial over Q with fixed arity nvars."""

    def __init__(self, nvars: int, terms: dict) -> None:
        require_exact_int(nvars, "nvars")
        if nvars < 1:
            fail("nvars must be >= 1")
        self.nvars = nvars
        clean = {}
        for mon, coeff in terms.items():
            if type(mon) is not tuple or len(mon) != nvars:
                fail("Invalid monomial key in MPoly")
            for e in mon:
                require_exact_int(e, "monomial exponent")
                if e < 0:
                    fail("Negative monomial exponent in MPoly")
            require_exact_frac(coeff, "MPoly coefficient")
            if coeff != F(0):
                clean[mon] = coeff
        self.terms = clean

    def __eq__(self, other: object) -> bool:
        if type(other) is not MPoly:
            return False
        return self.nvars == other.nvars and self.terms == other.terms

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def _check_compat(self, other: "MPoly") -> None:
        if type(other) is not MPoly or other.nvars != self.nvars:
            fail("Incompatible MPoly operands")

    def __neg__(self) -> "MPoly":
        return MPoly(self.nvars, {m: -c for m, c in self.terms.items()})

    def __add__(self, other: "MPoly") -> "MPoly":
        self._check_compat(other)
        out = dict(self.terms)
        for m, c in other.terms.items():
            out[m] = out.get(m, F(0)) + c
        return MPoly(self.nvars, out)

    def __sub__(self, other: "MPoly") -> "MPoly":
        return self + (-other)

    def __mul__(self, other: "MPoly") -> "MPoly":
        self._check_compat(other)
        out = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                m = tuple(m1[k] + m2[k] for k in range(self.nvars))
                out[m] = out.get(m, F(0)) + c1 * c2
        return MPoly(self.nvars, out)


def mp_const(nvars: int, val: Fraction) -> MPoly:
    require_exact_frac(val, "mp_const val")
    zero_mon = tuple(0 for _ in range(nvars))
    return MPoly(nvars, {zero_mon: val} if val != F(0) else {})


def mp_var(nvars: int, idx: int) -> MPoly:
    require_exact_int(nvars, "nvars")
    require_exact_int(idx, "idx")
    if idx < 0 or idx >= nvars:
        fail("Variable index out of range")
    mon = tuple(1 if k == idx else 0 for k in range(nvars))
    return MPoly(nvars, {mon: F(1)})


def mp_pow(p: MPoly, exp: int) -> MPoly:
    require_exact_int(exp, "mp_pow exp")
    if exp < 0:
        fail("Negative exponent not permitted in mp_pow")
    res = mp_const(p.nvars, F(1))
    for _ in range(exp):
        res = res * p
    return res


def mp_mat_mul2(A: list, B: list) -> list:
    return [
        [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
        [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
    ]


def mp_mat_add2(A: list, B: list) -> list:
    return [
        [A[0][0] + B[0][0], A[0][1] + B[0][1]],
        [A[1][0] + B[1][0], A[1][1] + B[1][1]],
    ]


def mp_mat_scale2(s: MPoly, A: list) -> list:
    return [
        [s * A[0][0], s * A[0][1]],
        [s * A[1][0], s * A[1][1]],
    ]


def mp_mat_tr2(A: list) -> MPoly:
    return A[0][0] + A[1][1]


def mp_mat_det2(A: list) -> MPoly:
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


# ---------------------------------------------------------------------------
# Exact Matrix Algebra over Fraction (arbitrary n x m)
# ---------------------------------------------------------------------------

def mat_check(M: list, rows: int, cols: int) -> None:
    if type(M) is not list or len(M) != rows:
        fail(f"Matrix row count mismatch: expected {rows}")
    for row in M:
        if type(row) is not list or len(row) != cols:
            fail(f"Matrix col count mismatch: expected {cols}")
        for entry in row:
            require_exact_frac(entry, "matrix entry")


def mat_eye(n: int) -> list:
    require_exact_int(n, "n")
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def mat_mul(A: list, B: list) -> list:
    m = len(A)
    k = len(A[0])
    if len(B) != k:
        fail("Incompatible matrix dimensions in mat_mul")
    n = len(B[0])
    mat_check(A, m, k)
    mat_check(B, k, n)
    out = []
    for i in range(m):
        row = []
        for j in range(n):
            acc = F(0)
            for t in range(k):
                acc = acc + A[i][t] * B[t][j]
            row.append(acc)
        out.append(row)
    return out


def mat_add(A: list, B: list) -> list:
    m = len(A)
    n = len(A[0])
    mat_check(A, m, n)
    mat_check(B, m, n)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(m)]


def mat_scale(s: Fraction, A: list) -> list:
    require_exact_frac(s, "scalar")
    m = len(A)
    n = len(A[0])
    mat_check(A, m, n)
    return [[s * A[i][j] for j in range(n)] for i in range(m)]


def mat_transpose(A: list) -> list:
    m = len(A)
    n = len(A[0])
    mat_check(A, m, n)
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_tr2(A: list) -> Fraction:
    mat_check(A, 2, 2)
    return A[0][0] + A[1][1]


def mat_det2(A: list) -> Fraction:
    mat_check(A, 2, 2)
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


def schur_cohn_2x2(T: list) -> tuple:
    """Exact Schur-Cohn criterion for strict stability rho(T) < 1 of a 2x2 rational matrix."""
    t = mat_tr2(T)
    d = mat_det2(T)
    c1 = F(1) - d
    c2 = F(1) - t + d
    c3 = F(1) + t + d
    stable = (c1 > F(0)) and (c2 > F(0)) and (c3 > F(0))
    return stable, (c1, c2, c3)


def mat_block2x2(B00: list, B01: list, B10: list, B11: list) -> list:
    """Assemble 4x4 block matrix from four 2x2 blocks."""
    for blk in (B00, B01, B10, B11):
        mat_check(blk, 2, 2)
    return [
        B00[0] + B01[0],
        B00[1] + B01[1],
        B10[0] + B11[0],
        B10[1] + B11[1],
    ]


def poly_add(p: list, q: list) -> list:
    """Exact univariate polynomial addition (coeffs[k] is coeff of u^k)."""
    n = max(len(p), len(q))
    out = []
    for k in range(n):
        a = p[k] if k < len(p) else F(0)
        b = q[k] if k < len(q) else F(0)
        require_exact_frac(a, "poly coeff")
        require_exact_frac(b, "poly coeff")
        out.append(a + b)
    while len(out) > 1 and out[-1] == F(0):
        out.pop()
    return out


def poly_mul(p: list, q: list) -> list:
    """Exact univariate polynomial multiplication."""
    out = [F(0) for _ in range(len(p) + len(q) - 1)]
    for i, a in enumerate(p):
        require_exact_frac(a, "poly coeff")
        for j, b in enumerate(q):
            require_exact_frac(b, "poly coeff")
            out[i + j] = out[i + j] + a * b
    while len(out) > 1 and out[-1] == F(0):
        out.pop()
    return out


def poly_eval(p: list, x: Fraction) -> Fraction:
    require_exact_frac(x, "eval point")
    acc = F(0)
    for coeff in reversed(p):
        require_exact_frac(coeff, "poly coeff")
        acc = acc * x + coeff
    return acc


def verify_f_glob_sos(lhs_poly: list) -> bool:
    """Certify exact SOS decomposition: lhs_poly(u) == 9/16 + (u - 1/2)^2 * ((u + 1/2)^2 + 1/2)."""
    sq1 = poly_mul([F(-1, 2), F(1)], [F(-1, 2), F(1)])
    sq2_plus = poly_add(poly_mul([F(1, 2), F(1)], [F(1, 2), F(1)]), [F(1, 2)])
    rhs_glob = poly_add([F(9, 16)], poly_mul(sq1, sq2_plus))
    return lhs_poly == rhs_glob


def verify_f_nc_sos(lhs_poly: list) -> bool:
    """Certify exact SOS decomposition: lhs_poly(u) == u*(u - 1)^2 + 2*(u - 1/2)^2 + 1/2."""
    term1 = poly_mul([F(0), F(1)], poly_mul([F(-1), F(1)], [F(-1), F(1)]))
    term2 = poly_mul([F(2)], poly_mul([F(-1, 2), F(1)], [F(-1, 2), F(1)]))
    rhs_nc = poly_add(poly_add(term1, term2), [F(1, 2)])
    return lhs_poly == rhs_nc


# ---------------------------------------------------------------------------
# Self-Enforcing Section & EXACT Check-Count Registry
# ---------------------------------------------------------------------------

class CheckRegistry:
    def __init__(self, expected_sections: list) -> None:
        self.expected_sections = list(expected_sections)
        self.completed_sections = []
        self.current_section = None
        self.section_counts = {}
        self.total_checks = 0
        self.seen_check_ids = set()

    def begin_section(self, name: str) -> None:
        if self.current_section is not None:
            fail(f"Section {self.current_section!r} was not closed before starting {name!r}")
        if name not in self.expected_sections:
            fail(f"Unexpected section {name!r}")
        if name in self.completed_sections:
            fail(f"Duplicate execution of section {name!r}")
        self.current_section = name
        self.section_counts[name] = 0

    def check(self, check_id: str, condition: object, detail: str = "") -> None:
        if self.current_section is None:
            fail(f"Check {check_id!r} executed outside an active section")
        if type(condition) is not bool:
            fail(f"Check {check_id!r} condition must be exact bool, got {type(condition).__name__}")
        full_id = f"{self.current_section}::{check_id}"
        if full_id in self.seen_check_ids:
            fail(f"Duplicate check ID: {full_id}")
        self.seen_check_ids.add(full_id)
        if not condition:
            fail(f"FAILED [{full_id}]: {detail}")
        self.section_counts[self.current_section] += 1
        self.total_checks += 1

    def end_section(self, expected_exact_checks: int) -> None:
        require_exact_int(expected_exact_checks, "expected_exact_checks")
        if self.current_section is None:
            fail("end_section called with no active section")
        count = self.section_counts[self.current_section]
        if count != expected_exact_checks:
            fail(
                f"Section {self.current_section!r} ran {count} checks, expected exactly {expected_exact_checks}"
            )
        self.completed_sections.append(self.current_section)
        self.current_section = None

    def finalize(self) -> None:
        if self.current_section is not None:
            fail(f"Unclosed section {self.current_section!r} at finalization")
        if self.completed_sections != self.expected_sections:
            fail(
                f"Section execution mismatch: completed={self.completed_sections}, "
                f"expected={self.expected_sections}"
            )


# ---------------------------------------------------------------------------
# Section 0: AST Hygiene Self-Audit, Strict JSON Audit, & Host-Path Audit
# ---------------------------------------------------------------------------

FORBIDDEN_MODULES = frozenset(
    {
        "math",
        "cmath",
        "numpy",
        "scipy",
        "torch",
        "mpmath",
        "decimal",
        "statistics",
        "random",
        "sympy",
    }
)
FORBIDDEN_CALLS = frozenset({"float", "complex", "eval", "exec", "compile", "pow"})


def audit_ast_source(source: str, filename: str = "<memory>") -> dict:
    tree = ast.parse(source, filename=filename)
    counts = {
        "float_or_complex_nodes": 0,
        "assert_nodes": 0,
        "div_nodes": 0,
        "pow_nodes": 0,
        "forbidden_import_nodes": 0,
        "forbidden_call_nodes": 0,
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            counts["float_or_complex_nodes"] += 1
        if isinstance(node, ast.Assert):
            counts["assert_nodes"] += 1
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            counts["div_nodes"] += 1
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            counts["div_nodes"] += 1
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            counts["pow_nodes"] += 1
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Pow):
            counts["pow_nodes"] += 1
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_MODULES:
                    counts["forbidden_import_nodes"] += 1
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.split(".")[0] in FORBIDDEN_MODULES:
                counts["forbidden_import_nodes"] += 1
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                counts["forbidden_call_nodes"] += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                counts["forbidden_call_nodes"] += 1
    return counts


def strict_json_loads_no_dup_no_float(text: str) -> object:
    def reject_dups(pairs: list) -> dict:
        out = {}
        for k, v in pairs:
            if k in out:
                fail(f"Duplicate JSON key detected: {k!r}")
            out[k] = v
        return out

    def reject_const(token: str) -> None:
        fail(f"Forbidden JSON non-finite constant: {token!r}")

    def reject_float(token: str) -> None:
        fail(f"Unexpected JSON float literal: {token!r}")

    return json.loads(
        text,
        object_pairs_hook=reject_dups,
        parse_constant=reject_const,
        parse_float=reject_float,
    )


def run_section_0_audits(reg: CheckRegistry, script_path: str) -> None:
    reg.begin_section("S0_HYGIENE_AND_AST_AUDIT")

    with open(script_path, "r", encoding="latin-1" if str(script_path).endswith(".pdf") else "utf-8") as fh:
        source = fh.read()
    counts = audit_ast_source(source, filename=script_path)

    reg.check("ast_zero_float_complex_literals", counts["float_or_complex_nodes"] == 0, f"Found {counts}")
    reg.check("ast_zero_assert_statements", counts["assert_nodes"] == 0, f"Found {counts}")
    reg.check("ast_zero_true_division_ops", counts["div_nodes"] == 0, f"Found {counts}")
    reg.check("ast_zero_pow_ops", counts["pow_nodes"] == 0, f"Found {counts}")
    reg.check("ast_zero_forbidden_imports", counts["forbidden_import_nodes"] == 0, f"Found {counts}")
    reg.check("ast_zero_forbidden_calls", counts["forbidden_call_nodes"] == 0, f"Found {counts}")

    # Check deliverable files & host-path hygiene
    directory = os.path.dirname(os.path.abspath(script_path))
    sep = chr(47)
    forbidden_prefixes = (
        sep + "Users" + sep,
        sep + "home" + sep,
        sep + "var" + sep,
        sep + "tmp" + sep,
    )
    for fname in ("proof.pdf", "verify.py", "prior-art.json"):
        fpath = os.path.join(directory, fname)
        reg.check(f"file_exists_{fname}", os.path.isfile(fpath), f"Missing {fname}")
        with open(fpath, "r", encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8") as fh:
            text = fh.read()
        has_bad_prefix = any(pref in text for pref in forbidden_prefixes)
        reg.check(f"host_path_clean_{fname}", not has_bad_prefix, f"Host path prefix in {fname}")

    # Strict JSON validation on prior-art.json
    pa_path = os.path.join(directory, "prior-art.json")
    with open(pa_path, "r", encoding="latin-1" if str(pa_path).endswith(".pdf") else "utf-8") as fh:
        pa_text = fh.read()
    pa = strict_json_loads_no_dup_no_float(pa_text)
    reg.check("prior_art_is_dict", type(pa) is dict, "prior-art.json root must be object")
    reg.check(
        "prior_art_pmlr_vol_195",
        pa["target_problem"]["pmlr_volume"] == 195,
        "Expected PMLR volume 195 for COLT 2023",
    )
    reg.check(
        "prior_art_no_duplicate",
        pa["no_exact_duplicate_found_in_searched_sources"] is True,
        "Expected no_exact_duplicate_found_in_searched_sources == true",
    )
    reg.check(
        "prior_art_verbatim_quotes_nonempty",
        len(pa["target_problem"]["verbatim_quotes"]) >= 4,
        "Expected at least 4 verbatim quotes",
    )

    reg.end_section(expected_exact_checks=16)


# ---------------------------------------------------------------------------
# Section 1: Theorem 1A & Corollary 1A.1 (Symbolic Q[tau]/Q[r] + Rational Witnesses)
# ---------------------------------------------------------------------------

def theorem_1a_pair(tau: Fraction, L: Fraction) -> tuple:
    require_exact_frac(tau, "tau")
    require_exact_frac(L, "L")
    K = F(2) * fpow(tau, 3) + F(7) * fpow(tau, 2) + F(4) * tau + F(2)
    alpha = fdiv(L, K)
    a1 = alpha * fpow(tau, 2)
    b1 = -alpha * (F(2) * fpow(tau, 2) + F(3) * tau + F(2))
    c1 = F(0)
    a2 = alpha * (F(2) * fpow(tau, 3) + F(5) * fpow(tau, 2) + F(2) * tau)
    b2 = alpha * tau
    c2 = alpha * F(2) * tau * (tau + F(1))
    M1 = [[a1, c1], [c1, b1]]
    M2 = [[a2, c2], [c2, b2]]
    H1 = [[fdiv(a1, tau), fdiv(c1, tau)], [-c1, -b1]]
    H2 = [[fdiv(a2, tau), fdiv(c2, tau)], [-c2, -b2]]
    P = [[F(1), tau + F(1)], [-(tau + F(1)), -tau]]
    return M1, M2, H1, H2, P, alpha


def run_section_1_theorem_1a(reg: CheckRegistry) -> None:
    reg.begin_section("S1_THEOREM_1A_ISOSPECTRAL")

    # 0. Exact symbolic polynomial verification in Q[tau] for Theorem 1A!
    t = mp_var(1, 0)
    c0 = mp_const(1, F(0))
    c1 = mp_const(1, F(1))
    c2 = mp_const(1, F(2))
    c3 = mp_const(1, F(3))
    c5 = mp_const(1, F(5))
    t2 = mp_pow(t, 2)
    H1_sym = [[t, c0], [c0, c2 * t2 + c3 * t + c2]]
    H2_sym = [[c2 * t2 + c5 * t + c2, c2 * t + c2], [-(c2 * t * (t + c1)), -t]]
    P_sym = [[c1, t + c1], [-(t + c1), -t]]
    reg.check(
        "sym_thm1a_similarity_Q_tau",
        mp_mat_mul2(H2_sym, P_sym) == mp_mat_mul2(P_sym, H1_sym),
        "Symbolic H2^0(tau) P(tau) == P(tau) H1^0(tau) in Q[tau]",
    )
    reg.check(
        "sym_thm1a_detP_Q_tau",
        mp_mat_det2(P_sym) == t2 + t + c1,
        "Symbolic det P(tau) == tau^2 + tau + 1 in Q[tau]",
    )

    # 0b. Exact symbolic polynomial verification in Q[r] for Corollary 1A.1 (cleared by r)!
    r_v = mp_var(1, 0)
    r_H1_opt = [[mp_const(1, F(7)) * r_v, c0], [c0, r_v]]
    r_H2_opt = [[mp_const(1, F(9)) * r_v, mp_const(1, F(4))], [mp_const(1, F(-4)) * mp_pow(r_v, 2), -r_v]]
    P_opt_sym = [[c2, c1], [-r_v, -c2 * r_v]]
    reg.check(
        "sym_cor1a1_similarity_Q_r",
        mp_mat_mul2(r_H2_opt, P_opt_sym) == mp_mat_mul2(P_opt_sym, r_H1_opt),
        "Symbolic (r * H2_opt^0(r)) P_opt(r) == P_opt(r) (r * H1_opt^0(r)) in Q[r]",
    )
    reg.check(
        "sym_cor1a1_detP_Q_r",
        mp_mat_det2(P_opt_sym) == mp_const(1, F(-3)) * r_v,
        "Symbolic det P_opt(r) == -3r in Q[r]",
    )

    # 1-4. Concrete rational witness checks across (tau, L) grid
    tau_grid = [F(1, 5), F(1, 2), F(1), F(2), F(7, 3), F(10), F(100)]
    L_grid = [F(1), F(3, 2), F(5)]

    for idx_t, tau in enumerate(tau_grid):
        for idx_l, L in enumerate(L_grid):
            tag = f"t{idx_t}_l{idx_l}"
            M1, M2, H1, H2, P, alpha = theorem_1a_pair(tau, L)

            norm_M1 = fabs(M1[1][1])
            reg.check(f"m1_diag_order_{tag}", fabs(M1[1][1]) > M1[0][0] and M1[0][0] > F(0), "M1 order")
            reg.check(f"m1_smooth_{tag}", norm_M1 < L, "||M1||_2 < L")
            row1_M2 = M2[0][0] + M2[0][1]
            row2_M2 = M2[1][1] + M2[1][0]
            reg.check(f"m2_gershgorin_smooth_{tag}", row1_M2 < L and row2_M2 < L, "||M2||_inf < L")
            char_at_L = (L - M2[0][0]) * (L - M2[1][1]) - M2[0][1] * M2[1][0]
            reg.check(f"m2_exact_eig_bound_{tag}", L > M2[0][0] and char_at_L > F(0), "lam_max(M2) < L")

            schur_y_M2 = M2[1][1] - fdiv(M2[0][1] * M2[0][1], M2[0][0])
            reg.check(f"m1_strict_nash_{tag}", M1[0][0] > F(0) and M1[1][1] < F(0), "M1 strict Nash")
            reg.check(
                f"m2_strict_maximin_{tag}",
                M2[0][0] > F(0) and M2[1][1] > F(0) and schur_y_M2 < F(0),
                "M2 strict global maximin with b2 > 0",
            )

            detP = mat_det2(P)
            reg.check(f"det_P_exact_{tag}", detP == fpow(tau, 2) + tau + F(1) and detP >= F(1), "det(P)")
            reg.check(f"similarity_H2P_PH1_{tag}", mat_mul(H2, P) == mat_mul(P, H1), "H2 P == P H1")
            reg.check(
                f"distinct_pos_eigs_{tag}",
                H1[0][0] > F(0) and H1[1][1] > H1[0][0],
                "Distinct positive real eigenvalues",
            )

            I2 = mat_eye(2)
            eta = fdiv(F(1, 2), L)
            T1_gda = mat_add(I2, mat_scale(-eta, H1))
            T2_gda = mat_add(I2, mat_scale(-eta, H2))
            reg.check(f"conj_gda_{tag}", mat_mul(T2_gda, P) == mat_mul(P, T1_gda), "GDA conjugacy")
            T1_eg = mat_add(T1_gda, mat_scale(eta * eta, mat_mul(H1, H1)))
            T2_eg = mat_add(T2_gda, mat_scale(eta * eta, mat_mul(H2, H2)))
            reg.check(f"conj_eg_{tag}", mat_mul(T2_eg, P) == mat_mul(P, T1_eg), "EG conjugacy")
            st_eg, _ = schur_cohn_2x2(T2_eg)
            reg.check(f"eg_stable_on_maximin_{tag}", st_eg, "tau-EG strictly attracts strict global maximin M2")
            Z2 = [[F(0), F(0)], [F(0), F(0)]]
            C1_ogda = mat_block2x2(mat_add(I2, mat_scale(-F(2) * eta, H1)), mat_scale(eta, H1), I2, Z2)
            C2_ogda = mat_block2x2(mat_add(I2, mat_scale(-F(2) * eta, H2)), mat_scale(eta, H2), I2, Z2)
            P4 = mat_block2x2(P, Z2, Z2, P)
            reg.check(f"conj_ogda_4x4_{tag}", mat_mul(C2_ogda, P4) == mat_mul(P4, C1_ogda), "4x4 OGDA conjugacy")

    # 5. Corollary 1A.1: Optimal Theta(tau)-conditioned companion family for tau = r^2
    for idx_r, r in enumerate([F(1, 3), F(1), F(2), F(10), F(50)]):
        tau = r * r
        L = F(1)
        K_opt = F(9) * r * r + F(4) * r + F(1)
        a_opt = fdiv(L, K_opt)
        M1_opt = [[a_opt * F(7) * tau, F(0)], [F(0), -a_opt]]
        M2_opt = [[a_opt * F(9) * tau, a_opt * F(4) * r], [a_opt * F(4) * r, a_opt]]
        H1_opt = [[a_opt * F(7), F(0)], [F(0), a_opt]]
        H2_opt = [[a_opt * F(9), fdiv(a_opt * F(4), r)], [-a_opt * F(4) * r, -a_opt]]
        P_opt = [[F(2), F(1)], [-r, -F(2) * r]]
        reg.check(f"cor1a1_detP_{idx_r}", mat_det2(P_opt) == -F(3) * r and mat_det2(P_opt) != F(0), "det(P_opt)")
        reg.check(f"cor1a1_sim_{idx_r}", mat_mul(H2_opt, P_opt) == mat_mul(P_opt, H1_opt), "H2_opt P_opt == P_opt H1_opt")
        schur_opt = M2_opt[1][1] - fdiv(M2_opt[0][1] * M2_opt[0][1], M2_opt[0][0])
        reg.check(
            f"cor1a1_maximin_{idx_r}",
            M2_opt[0][0] > F(0) and M2_opt[1][1] > F(0) and schur_opt == fdiv(-F(7), F(9)) * a_opt,
            "Corollary 1A.1 strict maximin",
        )
        reg.check(
            f"cor1a1_smooth_{idx_r}",
            M2_opt[0][0] + M2_opt[0][1] < L and M2_opt[1][1] + M2_opt[1][0] < L and fabs(M1_opt[0][0]) < L,
            "Corollary 1A.1 L-smoothness",
        )

    reg.end_section(expected_exact_checks=297)


# ---------------------------------------------------------------------------
# Section 2: Theorem 1B & Theorem 1C (Symbolic Identities + Block-Method Witnesses)
# ---------------------------------------------------------------------------

def run_section_2_theorems_1b_1c(reg: CheckRegistry) -> None:
    reg.begin_section("S2_THEOREMS_1B_1C_BLOCK_METHODS")
    I2 = mat_eye(2)

    # 0a. Exact symbolic identities for Theorem 1C(1) (Alt-GDA in Q[tau, eta, a, b, c])
    #     Use cleared matrices tau*T_xy and tau*T_yx (exact polynomials in tau, eta, a, b, c).
    tau_v, eta_v, a_v, b_v, c_v = (mp_var(5, k) for k in range(5))
    one5 = mp_const(5, F(1))
    # T_xy = [[1 - eta*a/tau, -eta*c/tau], [eta*c*(1 - eta*a/tau), 1 + eta*b - eta^2*c^2/tau]]
    # Multiply row 0 by tau and row 1 by tau => tau*T_xy has entries in Q[tau, eta, a, b, c]
    tT_xy = [
        [tau_v - eta_v * a_v, -(eta_v * c_v)],
        [eta_v * c_v * (tau_v - eta_v * a_v), tau_v * (one5 + eta_v * b_v) - eta_v * eta_v * c_v * c_v],
    ]
    tT_yx = [
        [tau_v - eta_v * a_v - eta_v * eta_v * c_v * c_v, -(eta_v * c_v) * (one5 + eta_v * b_v)],
        [tau_v * eta_v * c_v, tau_v * (one5 + eta_v * b_v)],
    ]
    reg.check("sym_altgda_same_tr", mp_mat_tr2(tT_xy) == mp_mat_tr2(tT_yx), "Symbolic tr(T_xy) == tr(T_yx)")
    reg.check(
        "sym_altgda_det_exact",
        mp_mat_det2(tT_xy) == mp_mat_det2(tT_yx)
        and mp_mat_det2(tT_xy) == tau_v * (tau_v - eta_v * a_v) * (one5 + eta_v * b_v),
        "Symbolic det(T_xy) == det(T_yx) == (1 - eta*a/tau)*(1 + eta*b)",
    )

    # 0b. Exact symbolic universal 2x2 EG Schur-Cohn identities in Q[s, h11, h12, h21, h22]
    s_v, h11, h12, h21, h22 = (mp_var(5, k) for k in range(5))
    H_gen = [[h11, h12], [h21, h22]]
    I2_5 = [[one5, mp_const(5, F(0))], [mp_const(5, F(0)), one5]]
    T_gen = mp_mat_add2(
        mp_mat_add2(I2_5, mp_mat_scale2(-s_v, H_gen)),
        mp_mat_scale2(s_v * s_v, mp_mat_mul2(H_gen, H_gen)),
    )
    t_gen = mp_mat_tr2(H_gen)
    d_gen = mp_mat_det2(H_gen)
    trT = mp_mat_tr2(T_gen)
    detT = mp_mat_det2(T_gen)
    sym_id1 = s_v * t_gen * (one5 - s_v * t_gen) + s_v * s_v * d_gen * (one5 - s_v * s_v * d_gen) + mp_pow(s_v, 3) * t_gen * d_gen
    sym_id2 = s_v * s_v * d_gen * (one5 - s_v * t_gen + s_v * s_v * d_gen)
    sym_id3 = (
        mp_const(5, F(4))
        - mp_const(5, F(2)) * s_v * t_gen
        + s_v * s_v * (mp_const(5, F(2)) * t_gen * t_gen - mp_const(5, F(3)) * d_gen)
        - mp_pow(s_v, 3) * t_gen * d_gen
        + mp_pow(s_v, 4) * d_gen * d_gen
    )
    reg.check("sym_eg2x2_id1", one5 - detT == sym_id1, "Symbolic 1 - det(T_EG)")
    reg.check("sym_eg2x2_id2", one5 - trT + detT == sym_id2, "Symbolic 1 - tr + det")
    reg.check("sym_eg2x2_id3", one5 + trT + detT == sym_id3, "Symbolic 1 + tr + det")

    # 0c. Exact symbolic Alt2-EG-FTS determinant identity: g^2 * det(H_alt2) == c^2 - a*b in Q[g, s, a, b, c]
    g_v, s2_v, a2_v, b2_v, c2_v = (mp_var(5, k) for k in range(5))
    # Multiply row 0 by g^2 and row 1 by g => det is g^3 * det(H_alt2) == g * (c^2 - a*b)
    H_alt2_scaled = [
        [a2_v, c2_v],
        [-(g_v * c2_v) + s2_v * c2_v * a2_v, -(g_v * b2_v) + s2_v * c2_v * c2_v],
    ]
    reg.check(
        "sym_alt2_det_independent_of_s",
        mp_mat_det2(H_alt2_scaled) == g_v * (c2_v * c2_v - a2_v * b2_v),
        "Symbolic det(H_alt2) == (c^2 - ab)/tau identically (s cancels!)",
    )

    # 0d. Exact symbolic CO and SGA trace & determinant identities in Q[w, c, eps]
    w_v, cs_v, ep_v = (mp_var(3, k) for k in range(3))
    one3 = mp_const(3, F(1))
    zero3 = mp_const(3, F(0))
    H_sym3 = [[ep_v, cs_v], [-cs_v, -ep_v]]
    HT_sym3 = [[ep_v, -cs_v], [cs_v, -ep_v]]
    H_co_sym = mp_mat_add2(H_sym3, mp_mat_scale2(w_v, mp_mat_mul2(HT_sym3, H_sym3)))
    reg.check(
        "sym_co_tr_exact",
        mp_mat_tr2(H_co_sym) == mp_const(3, F(2)) * w_v * (cs_v * cs_v + ep_v * ep_v),
        "Symbolic tr(H_CO)",
    )
    reg.check(
        "sym_co_det_exact",
        mp_mat_det2(H_co_sym) == (cs_v * cs_v - ep_v * ep_v) * (one3 + w_v * w_v * (cs_v * cs_v - ep_v * ep_v)),
        "Symbolic det(H_CO)",
    )
    AT_sym3 = [[zero3, -cs_v], [cs_v, zero3]]
    H_sga_sym = mp_mat_add2(H_sym3, mp_mat_scale2(w_v, mp_mat_mul2(AT_sym3, H_sym3)))
    reg.check(
        "sym_sga_tr_exact",
        mp_mat_tr2(H_sga_sym) == mp_const(3, F(2)) * w_v * cs_v * cs_v,
        "Symbolic tr(H_SGA)",
    )
    reg.check(
        "sym_sga_det_exact",
        mp_mat_det2(H_sga_sym) == (cs_v * cs_v - ep_v * ep_v) * (one3 + w_v * w_v * cs_v * cs_v),
        "Symbolic det(H_SGA)",
    )

    # 1. Theorem 1B perturbed game M_+(eps) & diagonal case-(c) GDA realization
    for idx, (L, c, eps) in enumerate([(F(1), F(1, 2), F(1, 8)), (F(3), F(2), F(1, 2))]):
        norm_M = c + eps
        schur_y = eps - fdiv(c * c, eps)
        reg.check(f"thm1b_smooth_maximin_{idx}", norm_M < L and eps > F(0) and schur_y < F(0), "M_+(eps)")

    # Theorem 1B(2) case (c) realization: simultaneous GDA at tau=1, eta=1/(2L) on diag(a, t)
    L_diag, a_diag, eta_diag = F(1), F(1, 2), F(1, 2)
    T_neg = [[F(1) - eta_diag * a_diag, F(0)], [F(0), F(1) + eta_diag * F(-1, 2)]]
    T_zero = [[F(1) - eta_diag * a_diag, F(0)], [F(0), F(1)]]
    T_pos = [[F(1) - eta_diag * a_diag, F(0)], [F(0), F(1) + eta_diag * F(1, 2)]]
    ok_neg, _ = schur_cohn_2x2(T_neg)
    ok_zero, _ = schur_cohn_2x2(T_zero)
    ok_pos, _ = schur_cohn_2x2(T_pos)
    reg.check(
        "thm1b_diag_case_c_gda",
        ok_neg and (not ok_zero) and T_zero[1][1] == F(1) and (not ok_pos) and T_pos[1][1] > F(1),
        "Sim-GDA realizes case (c) on diag(a, t)",
    )

    # 2. Theorem 1C(1): Alternating tau-GDA (both x-then-y and y-then-x)
    for idx, (tau, L, eta, a, c, b) in enumerate([
        (F(1), F(1), F(1, 4), F(2, 3), F(1, 2), F(1, 10)),
        (F(10), F(1), F(1, 2), F(2, 3), F(1, 2), F(1, 20)),
        (F(100), F(2), F(1, 2), F(1), F(1), F(1, 200)),
        (F(1), F(1), F(1), F(1, 2), F(1, 2), F(1, 4)),
    ]):
        char_L = (L - a) * (L - b) - c * c
        reg.check(f"altgda_smooth_{idx}", L >= a and L >= b and char_L >= F(0), "M in Q_L")
        reg.check(f"altgda_maximin_{idx}", a > F(0) and b > F(0) and c * c > a * b, "Strict global maximin")
        reg.check(f"altgda_thresh_{idx}", b * (tau - eta * a) < a, "b < a/(tau - eta*a)")

        T_xy = [
            [F(1) - fdiv(eta * a, tau), -fdiv(eta * c, tau)],
            [eta * c * (F(1) - fdiv(eta * a, tau)), F(1) + eta * b - fdiv(eta * eta * c * c, tau)],
        ]
        T_yx = [
            [F(1) - fdiv(eta * a, tau) - fdiv(eta * eta * c * c, tau), -fdiv(eta * c, tau) * (F(1) + eta * b)],
            [eta * c, F(1) + eta * b],
        ]
        reg.check(f"altgda_same_tr_{idx}", mat_tr2(T_xy) == mat_tr2(T_yx), "tr(T_xy) == tr(T_yx)")
        reg.check(f"altgda_same_det_{idx}", mat_det2(T_xy) == mat_det2(T_yx), "det(T_xy) == det(T_yx)")
        ok_xy, _ = schur_cohn_2x2(T_xy)
        ok_yx, _ = schur_cohn_2x2(T_yx)
        reg.check(f"altgda_stable_both_{idx}", ok_xy and ok_yx, "Both Alt-GDA orders strictly attract maximin")

    # 3. Theorem 1C(2): Kim-Kim Alt2-EG-FTS (gamma = sqrt(tau)) witness + eta -> 0+ persistence witness
    for idx_g, g in enumerate([F(1), F(2), F(4), F(10), F(100)]):
        tau = g * g
        for idx_s, s in enumerate([F(1, 100), F(1, 4), F(1, 2), F(1)]):
            tag = f"g{idx_g}_s{idx_s}"
            c = F(1, 2)
            a = fdiv(s, F(16) * g)
            b = a
            reg.check(f"alt2_smooth_maximin_{tag}", c + a < F(1) and a > F(0) and c * c > a * b, "Alt2 M in Q_1")
            H_alt2 = [
                [fdiv(a, tau), fdiv(c, tau)],
                [-c + fdiv(s, g) * c * a, -b + fdiv(s, g) * c * c],
            ]
            t = mat_tr2(H_alt2)
            d = mat_det2(H_alt2)
            T_alt2 = mat_add(mat_add(I2, mat_scale(-s, H_alt2)), mat_scale(s * s, mat_mul(H_alt2, H_alt2)))
            ok, (m1, m2, m3) = schur_cohn_2x2(T_alt2)
            id1 = s * t * (F(1) - s * t) + s * s * d * (F(1) - s * s * d) + fpow(s, 3) * t * d
            id2 = s * s * d * (F(1) - s * t + s * s * d)
            id3 = F(4) - F(2) * s * t + s * s * (F(2) * t * t - F(3) * d) - fpow(s, 3) * t * d + fpow(s, 4) * d * d
            reg.check(f"alt2_eg_id1_{tag}", m1 == id1, "1 - det identity")
            reg.check(f"alt2_eg_id2_{tag}", m2 == id2, "1 - tr + det identity")
            reg.check(f"alt2_eg_id3_{tag}", m3 == id3, "1 + tr + det identity")
            reg.check(f"alt2_stable_{tag}", ok, "Alt2-EG-FTS strictly attracts maximin witness")

    # Alt2-EG-FTS persistence witness as eta -> 0+: L=1, tau=4, a=c=1/2, b=1/32
    for idx_p, s_p in enumerate([F(1, 1000), F(1, 100), F(1, 10), F(1, 2), F(1)]):
        a_p, b_p, c_p, tau_p, g_p = F(1, 2), F(1, 32), F(1, 2), F(4), F(2)
        H_p = [
            [fdiv(a_p, tau_p), fdiv(c_p, tau_p)],
            [-c_p + fdiv(s_p, g_p) * c_p * a_p, -b_p + fdiv(s_p, g_p) * c_p * c_p],
        ]
        T_p = mat_add(mat_add(I2, mat_scale(-s_p, H_p)), mat_scale(s_p * s_p, mat_mul(H_p, H_p)))
        ok_p, _ = schur_cohn_2x2(T_p)
        reg.check(
            f"alt2_persist_small_eta_{idx_p}",
            mat_tr2(H_p) == F(3, 32) + fdiv(s_p, F(8)) and mat_det2(H_p) == F(15, 256) and ok_p,
            "Alt2-EG-FTS fixed-b persistence as eta -> 0+",
        )

    # Alt2-EG-FTS finite-eta negative-trace stability witness: L=eta=1, tau=4, a=1/8, c=1/2, b=21/128
    a_nt, b_nt, c_nt, tau_nt, g_nt, s_nt = F(1, 8), F(21, 128), F(1, 2), F(4), F(2), F(1)
    H_nt = [
        [fdiv(a_nt, tau_nt), fdiv(c_nt, tau_nt)],
        [-c_nt + fdiv(s_nt, g_nt) * c_nt * a_nt, -b_nt + fdiv(s_nt, g_nt) * c_nt * c_nt],
    ]
    T_nt = mat_add(mat_add(I2, mat_scale(-s_nt, H_nt)), mat_scale(s_nt * s_nt, mat_mul(H_nt, H_nt)))
    ok_nt, _ = schur_cohn_2x2(T_nt)
    reg.check(
        "alt2_finite_eta_neg_trace_stable",
        mat_tr2(H_nt) == F(-1, 128) and ok_nt,
        "Alt2-EG-FTS stabilizes negative-trace H at finite eta=1",
    )

    # 4. Theorem 1C(3): Consensus Optimization exact identities & spurious O(L) maximin
    for idx, (L, gamma, c, eps) in enumerate([
        (F(1), F(1, 2), F(1, 2), F(1, 4)),
        (F(1), F(2), F(1, 2), F(1, 3)),
        (F(2), F(1), F(1), F(3, 4)),
    ]):
        eta = fdiv(gamma, F(2) * (F(1) + gamma * gamma * c * c))
        H = [[eps, c], [-c, -eps]]
        HT = mat_transpose(H)
        H_co = mat_add(H, mat_scale(gamma, mat_mul(HT, H)))
        tr_co = mat_tr2(H_co)
        det_co = mat_det2(H_co)
        reg.check(f"co_tr_id_{idx}", tr_co == F(2) * gamma * (c * c + eps * eps), "tr(H_CO)")
        reg.check(
            f"co_det_id_{idx}",
            det_co == (c * c - eps * eps) * (F(1) + gamma * gamma * (c * c - eps * eps)),
            "det(H_CO)",
        )
        T_co = mat_add(I2, mat_scale(-eta, H_co))
        ok_co, _ = schur_cohn_2x2(T_co)
        reg.check(f"co_smooth_maximin_stable_{idx}", c + eps < L and eps > F(0) and ok_co, "CO attracts maximin")

    # 5. Theorem 1C(4): Symplectic Gradient Adjustment (fixed positive weight lambda > 0)
    for idx, (L, lam, c, eps) in enumerate([
        (F(1), F(1, 2), F(1, 2), F(1, 4)),
        (F(1), F(2), F(1, 2), F(1, 3)),
        (F(2), F(1), F(1), F(3, 4)),
    ]):
        eta = fdiv(lam, F(1) + lam * lam * c * c)
        H = [[eps, c], [-c, -eps]]
        AT = [[F(0), -c], [c, F(0)]]
        H_sga = mat_add(H, mat_scale(lam, mat_mul(AT, H)))
        tr_sga = mat_tr2(H_sga)
        det_sga = mat_det2(H_sga)
        reg.check(f"sga_tr_id_{idx}", tr_sga == F(2) * lam * c * c, "tr(H_SGA)")
        reg.check(
            f"sga_det_id_{idx}",
            det_sga == (c * c - eps * eps) * (F(1) + lam * lam * c * c),
            "det(H_SGA)",
        )
        T_sga = mat_add(I2, mat_scale(-eta, H_sga))
        ok_sga, _ = schur_cohn_2x2(T_sga)
        reg.check(f"sga_smooth_maximin_stable_{idx}", c + eps < L and eps > F(0) and ok_sga, "SGA attracts maximin")

    reg.end_section(expected_exact_checks=161)


# ---------------------------------------------------------------------------
# Section 3: Theorem 2A (Symbolic beta-EG Identity, Barriers, & Beyond-1/L Alt2 Witness)
# ---------------------------------------------------------------------------

def beta_eg_x_y1_matrix(a: Fraction, c: Fraction, beta: Fraction, eta: Fraction, eps: Fraction) -> list:
    I2 = mat_eye(2)
    H = [[-a * eps, c * eps], [-c, F(0)]]
    H2 = mat_mul(H, H)
    return mat_add(mat_add(I2, mat_scale(-eta, H)), mat_scale(beta * eta * eta, H2))


def run_section_3_theorem_2a(reg: CheckRegistry) -> None:
    reg.begin_section("S3_THEOREM_2A_BETA_EG_BARRIER")

    # 0. Exact SYMBOLIC epsilon-quadratic determinant identity in Q[eps, eta, beta, a, c]!
    ep_v, et_v, be_v, a_v, c_v = (mp_var(5, k) for k in range(5))
    one5 = mp_const(5, F(1))
    zero5 = mp_const(5, F(0))
    two5 = mp_const(5, F(2))
    I2_5 = [[one5, zero5], [zero5, one5]]
    H_sym = [[-(a_v * ep_v), c_v * ep_v], [-c_v, zero5]]
    T_sym = mp_mat_add2(
        mp_mat_add2(I2_5, mp_mat_scale2(-et_v, H_sym)),
        mp_mat_scale2(be_v * et_v * et_v, mp_mat_mul2(H_sym, H_sym)),
    )
    lhs_det_minus_1 = mp_mat_det2(T_sym) - one5
    rhs_det_minus_1 = (
        ep_v * et_v * (a_v - (two5 * be_v - one5) * et_v * c_v * c_v)
        + ep_v * ep_v * be_v * et_v * et_v * (a_v * a_v + et_v * a_v * c_v * c_v + be_v * et_v * et_v * mp_pow(c_v, 4))
    )
    reg.check(
        "sym_beta_eg_det_id_Q5",
        lhs_det_minus_1 == rhs_det_minus_1,
        "Symbolic beta-EG det(T)-1 identity in Q[eps, eta, beta, a, c] (including eps^3 cancellation)",
    )
    # Also explicitly certify maximum eps-degree in lhs_det_minus_1 is 2 (zero eps^3 or higher)
    max_eps_deg = max((mon[0] for mon in lhs_det_minus_1.terms), default=0)
    reg.check("sym_beta_eg_eps_deg_eq_2", max_eps_deg == 2, f"Expected eps-degree 2, got {max_eps_deg}")

    # 1. Verify exact epsilon-quadratic determinant identity across concrete rational grid
    for idx_b, beta in enumerate([F(1, 4), F(1, 2), F(1), F(2), F(4), F(10)]):
        for idx_p, (a, c, eta, eps) in enumerate([
            (F(1), F(1), F(1, 3), F(1, 50)),
            (F(1), F(2), F(1, 4), F(1, 10)),
            (F(3, 2), F(1), F(2, 5), F(2)),
        ]):
            T = beta_eg_x_y1_matrix(a, c, beta, eta, eps)
            det_minus_1 = mat_det2(T) - F(1)
            rhs = (
                eps * eta * (a - (F(2) * beta - F(1)) * eta * c * c)
                + eps * eps * beta * eta * eta * (a * a + eta * a * c * c + beta * eta * eta * fpow(c, 4))
            )
            reg.check(f"det_id_b{idx_b}_p{idx_p}", det_minus_1 == rhs, "Exact beta-EG det(T)-1 identity")

    # 2. Verify eps_beta*(eta) < 2*c^2/a^2 < 4*c^2/a^2 (automatic complex-conjugate eigenvalues)
    for idx, (beta, a, c, mult) in enumerate([
        (F(3, 5), F(1), F(1), F(11, 10)),
        (F(1), F(1), F(2), F(6, 5)),
        (F(4), F(1), F(1), F(77, 75)),
        (F(10), F(3), F(5), F(3, 2)),
    ]):
        eta_min = fdiv(a, (F(2) * beta - F(1)) * c * c)
        eta = eta_min * mult
        eps_crit = fdiv(
            (F(2) * beta - F(1)) * eta * c * c - a,
            beta * eta * (a * a + eta * a * c * c + beta * eta * eta * fpow(c, 4)),
        )
        reg.check(
            f"complex_regime_bound_{idx}",
            eps_crit > F(0) and eps_crit < fdiv(F(2) * c * c, a * a),
            "eps_crit < 2*c^2/a^2 < 4*c^2/a^2",
        )

    # 3. Standard beta=1 EG impossibility witness: a=1, c=1, L=2 (s_0 = 1/2 > 1/4 = 1/(2L))
    a_w, c_w, L_w = F(1), F(1), F(2)
    reg.check("w1_smooth_exact", a_w < L_w and c_w * c_w <= L_w * (L_w - a_w), "||M||_2 = L = 2")
    s0_w = fdiv(a_w, F(2) * c_w * c_w)
    reg.check("w1_s0_above_half_L", s0_w == F(1, 2) and s0_w >= fdiv(F(1), F(2) * L_w), "s_0 = 1/2 >= 1/4")
    for idx_e, eta in enumerate([F(1, 10), F(1, 4), F(49, 100), F(1, 2), F(3, 4), F(2)]):
        if eta < fdiv(F(1), L_w):
            for idx_t, eps in enumerate([F(1, 1000), F(1, 10), F(1), F(10)]):
                T = beta_eg_x_y1_matrix(a_w, c_w, F(1), eta, eps)
                reg.check(f"w1_det_gt1_e{idx_e}_t{idx_t}", mat_det2(T) > F(1), "det(T_EG) > 1")
        else:
            mu_y2 = F(1) - eta * L_w + (eta * L_w) * (eta * L_w)
            reg.check(f"w1_y2_unstable_e{idx_e}", mu_y2 >= F(1), "y2 eigenvalue >= 1")

    # 4. Strict separation: beta=4 stabilizes a=1, c=1, L=5/3 where beta=1 fails for ALL (eta, tau)
    a_s, c_s, L_s = F(1), F(1), F(5, 3)
    reg.check("sep_b4_smooth", a_s < L_s and c_s * c_s <= L_s * (L_s - a_s), "c^2=1 <= 10/9")
    s0_s = fdiv(a_s, F(2) * c_s * c_s)
    reg.check("sep_b4_s0_window", s0_s >= fdiv(F(1), F(2) * L_s) and s0_s < fdiv(F(7), F(8) * L_s), "3/10 < 1/2 < 21/40")
    beta4 = F(4)
    eta4 = F(11, 75)
    tau_crit4 = fdiv(
        beta4 * eta4 * (a_s * a_s + eta4 * a_s * c_s * c_s + beta4 * eta4 * eta4 * fpow(c_s, 4)),
        (F(2) * beta4 - F(1)) * eta4 * c_s * c_s - a_s,
    )
    reg.check("sep_b4_tau_crit_exact", tau_crit4 == F(152548, 5625), "Exact tau_4*(11/75) = 152548/5625")
    T_b4_stable = beta_eg_x_y1_matrix(a_s, c_s, beta4, eta4, F(1, 100))
    ok_b4, _ = schur_cohn_2x2(T_b4_stable)
    mu_y2_b4 = F(1) - eta4 * L_s + beta4 * eta4 * eta4 * L_s * L_s
    reg.check("sep_b4_stable_tau100", ok_b4 and mu_y2_b4 > F(0) and mu_y2_b4 < F(1), "beta=4 stable at tau=100")
    T_b4_below = beta_eg_x_y1_matrix(a_s, c_s, beta4, eta4, F(1, 27))
    reg.check("sep_b4_unstable_tau27", mat_det2(T_b4_below) > F(1), "beta=4 unstable at tau=27 < tau_crit")

    # 5. At AND STRICTLY BEYOND s_0 = 1/L: Kim-Kim Alt2-EG-FTS succeeds!
    I2 = mat_eye(2)
    tau_k, gamma_k, eta_k = F(100), F(10), F(1, 4)
    H_alt2 = [
        [-fdiv(a_w, tau_k), fdiv(c_w, tau_k)],
        [-c_w - fdiv(eta_k, gamma_k) * c_w * a_w, fdiv(eta_k, gamma_k) * c_w * c_w],
    ]
    T_alt2 = mat_add(mat_add(I2, mat_scale(-eta_k, H_alt2)), mat_scale(eta_k * eta_k, mat_mul(H_alt2, H_alt2)))
    ok_alt2, _ = schur_cohn_2x2(T_alt2)
    mu_y2_alt2_L2 = F(1) - eta_k * L_w + eta_k * eta_k * L_w * L_w
    reg.check("alt2_stabilizes_s0_eq_1_over_L", ok_alt2 and mu_y2_alt2_L2 == F(3, 4), "Alt2-EG-FTS at L=2 (s_0 = 1/L)")

    # Upgraded strict beyond-1/L witness: a=1, c=1, L=5/2 => s_0 = 1/2 > 2/5 = 1/L!
    L_beyond = F(5, 2)
    reg.check(
        "alt2_beyond_smooth_and_strict_s0",
        a_w < L_beyond and c_w * c_w <= L_beyond * (L_beyond - a_w) and s0_w > fdiv(F(1), L_beyond),
        "L=5/2: ||M||_2 = 5/2 and s_0 = 1/2 > 2/5 = 1/L",
    )
    mu_y2_alt2_beyond = F(1) - eta_k * L_beyond + eta_k * eta_k * L_beyond * L_beyond
    reg.check(
        "alt2_stabilizes_strictly_beyond_1_over_L",
        ok_alt2 and mu_y2_alt2_beyond == F(49, 64) and mu_y2_alt2_beyond > F(0) and mu_y2_alt2_beyond < F(1),
        "Alt2-EG-FTS strictly stabilizes s_0 = 1/2 > 2/5 = 1/L with mu_y2 = 49/64",
    )

    reg.end_section(expected_exact_checks=49)


# ---------------------------------------------------------------------------
# Section 4: Theorem 2B (Symbolic Cohn-Jury + Sharpness + Separation from tau-EG)
# ---------------------------------------------------------------------------

def run_section_4_theorem_2b(reg: CheckRegistry) -> None:
    reg.begin_section("S4_THEOREM_2B_OGDA_BARRIER")

    # 0. Exact SYMBOLIC Cohn-Jury identity in Q[u, r] (with Re(w) = -(1/2)*r*u)!
    u_v, r_v = mp_var(2, 0), mp_var(2, 1)
    one2 = mp_const(2, F(1))
    two2 = mp_const(2, F(2))
    three2 = mp_const(2, F(3))
    re_w_sym = mp_const(2, F(-1, 2)) * r_v * u_v
    lhs_cohn_sym = mp_pow(one2 - u_v, 2) - (
        mp_pow(two2 * u_v - one2, 2) + two2 * (two2 * u_v - one2) * re_w_sym + u_v
    )
    rhs_cohn_sym = u_v * ((one2 - r_v) + u_v * (two2 * r_v - three2))
    reg.check("sym_ogda_cohn_id_Q2", lhs_cohn_sym == rhs_cohn_sym, "Symbolic Delta_OGDA in Q[u, r]")

    # 1. Verify exact polynomial identity for Cohn-Jury discriminant on rational witnesses
    for idx, (a, c, eta, eps) in enumerate([
        (F(1), F(1), F(1, 2), F(1, 100)),
        (F(1), F(2), F(1, 4), F(1, 20)),
        (F(3), F(1), F(1, 3), F(1, 10)),
    ]):
        u = eta * eta * c * c * eps
        re_w = -fdiv(eta * a * eps, F(2))
        r = fdiv(a, eta * c * c)
        lhs = fpow(F(1) - u, 2) - (fpow(F(2) * u - F(1), 2) + F(2) * (F(2) * u - F(1)) * re_w + u)
        rhs = u * ((F(1) - r) + u * (F(2) * r - F(3)))
        reg.check(f"ogda_cohn_id_{idx}", lhs == rhs, "Exact Cohn-Jury identity for tau-OGDA")

    # 2. Verify exact symbolic algebraic factorization of upper bound in Q[r]:
    #    r^2 * (1 - r) + 4 * (2r - 3) == -(r - 2)^2 * (r + 3)
    r1 = mp_var(1, 0)
    lhs_fac_sym = mp_pow(r1, 2) * (mp_const(1, F(1)) - r1) + mp_const(1, F(4)) * (mp_const(1, F(2)) * r1 - mp_const(1, F(3)))
    rhs_fac_sym = mp_const(1, F(-1)) * mp_pow(r1 - mp_const(1, F(2)), 2) * (r1 + mp_const(1, F(3)))
    reg.check("ogda_factorization_poly_exact", lhs_fac_sym == rhs_fac_sym, "Symbolic factorization in Q[r]")

    rhs_poly = poly_mul([F(-1)], poly_mul(poly_mul([F(-2), F(1)], [F(-2), F(1)]), [F(3), F(1)]))
    for idx, r in enumerate([F(1), F(3, 2), F(2), F(5, 2), F(3), F(10)]):
        ub = fdiv(poly_eval(rhs_poly, r), r * r)
        reg.check(f"ogda_ub_nonpos_{idx}", ub <= F(0), "Upper bound <= 0 for all r >= 1")

    # 3. Verify decoupled y2 Schur-Cohn bound: 2 - 3*eta*L > 0 <=> eta < 2/(3L), plus endpoint root -1!
    for idx, (L, eta, expect_stable) in enumerate([
        (F(3), F(1, 5), True),
        (F(3), F(2, 9), False),
        (F(3), F(1, 4), False),
    ]):
        C_y2 = [[F(1) - F(2) * eta * L, eta * L], [F(1), F(0)]]
        ok_y2, _ = schur_cohn_2x2(C_y2)
        reg.check(f"ogda_y2_bound_{idx}", ok_y2 == expect_stable, "y2 Schur-Cohn threshold 2/(3L)")

    # Endpoint check at eta = 2/(3L): q_L(-1) = (-1)^2 - (1 - 2*eta*L)*(-1) - eta*L == 0
    L_ep, eta_ep = F(3), F(2, 9)
    q_L_at_neg1 = F(1) + (F(1) - F(2) * eta_ep * L_ep) - eta_ep * L_ep
    reg.check("ogda_y2_endpoint_root_neg1", q_L_at_neg1 == F(0), "q_L(-1) == 0 at eta = 2/(3L)")

    # 4. Theorem 2B(3) Sharpness witness: s_0 < 1/(3L) strictly stabilized for tau > tau_OGDA*(eta)!
    #    a=1, c=2, L=2 => ||M||_2 = (1 + sqrt(17))/2 > 2? WAIT: check c^2 <= L(L - a)!
    #    At a=1, c=1, L=2: c^2 = 1 <= 2*(2-1) = 2, s_0 = 1/2 >= 1/6.
    #    Pick a=1, c=2, L=5/2? L(L-a) = (5/2)*(3/2) = 15/4 < 4!
    #    Pick a=1, c=2, L=3? s_0 = 1/8 >= 1/9 = 1/(3L).
    #    Pick a=1, c=3, L=4: L(L-a) = 4*3 = 12 >= 9 = c^2! Exact ||M||_2 = 4!
    #    s_0 = a/(2*c^2) = 1/18 < 1/12 = 1/(3L)!
    #    Step size window: (2*s_0, 2/(3L)) = (1/9, 1/6). Pick eta = 5/36 in (4/36, 6/36)!
    a_sh, c_sh, L_sh = F(1), F(3), F(4)
    reg.check(
        "ogda_sharp_smooth",
        a_sh < L_sh and c_sh * c_sh <= L_sh * (L_sh - a_sh),
        "a=1, c=3, L=4 satisfies c^2=9 <= 12=L(L-a), so ||M||_2 = 4",
    )
    s0_sh = fdiv(a_sh, F(2) * c_sh * c_sh)  # 1/18
    reg.check(
        "ogda_sharp_s0_below",
        s0_sh == F(1, 18) and s0_sh < fdiv(F(1), F(3) * L_sh),
        "s_0 = 1/18 < 1/12 = 1/(3L)",
    )
    eta_sh = F(5, 36)
    tau_ogda_crit = fdiv(
        eta_sh * eta_sh * c_sh * c_sh * (F(3) * eta_sh * c_sh * c_sh - F(2) * a_sh),
        eta_sh * c_sh * c_sh - a_sh,
    )
    # eta*c^2 = 5/4, eta^2*c^2 = 25/144, (3*5/4 - 2)/(5/4 - 1) = 7 => tau_ogda_crit = 175/144
    reg.check("ogda_sharp_tau_crit_exact", tau_ogda_crit == F(175, 144), "Exact tau_OGDA*(5/36) = 175/144")
    # Check exact zero of Delta_OGDA at tau == tau_ogda_crit
    r_sh = fdiv(a_sh, eta_sh * c_sh * c_sh)  # 4/5 < 1
    u_crit = fdiv(eta_sh * eta_sh * c_sh * c_sh, tau_ogda_crit)
    delta_crit = u_crit * ((F(1) - r_sh) + u_crit * (F(2) * r_sh - F(3)))
    reg.check("ogda_sharp_delta_zero_at_crit", delta_crit == F(0), "Delta_OGDA == 0 at tau == tau_OGDA*")
    # Check strict stability at tau = 2 > 175/144: y2 Schur-Cohn + Cohn-Jury (u < 1, u < 4/r^2, Delta > 0)
    C_y2_sh = [[F(1) - F(2) * eta_sh * L_sh, eta_sh * L_sh], [F(1), F(0)]]
    ok_y2_sh, _ = schur_cohn_2x2(C_y2_sh)
    u_above = fdiv(eta_sh * eta_sh * c_sh * c_sh, F(2))
    delta_above = u_above * ((F(1) - r_sh) + u_above * (F(2) * r_sh - F(3)))
    reg.check(
        "ogda_sharp_stable_tau2",
        ok_y2_sh and r_sh < F(1) and u_above < F(1) and u_above < fdiv(F(4), r_sh * r_sh) and delta_above > F(0),
        "tau-OGDA strictly stabilizes at tau=2 > 175/144",
    )
    # Check tightness at tau = 1 < 175/144: Delta_OGDA < 0 (unstable)
    u_below = fdiv(eta_sh * eta_sh * c_sh * c_sh, F(1))
    delta_below = u_below * ((F(1) - r_sh) + u_below * (F(2) * r_sh - F(3)))
    reg.check(
        "ogda_sharp_unstable_tau1",
        u_below < fdiv(F(4), r_sh * r_sh) and delta_below < F(0),
        "tau-OGDA unstable at tau=1 < 175/144",
    )

    # 5. Explicit integer separation: a=1, c=2, L=3 (s_0 = 1/8 in [1/9, 1/6))
    a_i, c_i, L_i = F(1), F(2), F(3)
    reg.check("ogda_sep_smooth", a_i < L_i and c_i * c_i <= L_i * (L_i - a_i), "||M||_2 = 3")
    s0_i = fdiv(a_i, F(2) * c_i * c_i)
    reg.check(
        "ogda_sep_s0_interval",
        s0_i == F(1, 8) and s0_i >= fdiv(F(1), F(3) * L_i) and s0_i < fdiv(F(1), F(2) * L_i),
        "1/9 <= 1/8 < 1/6",
    )
    eta_eg = F(7, 24)
    tau_crit_eg = fdiv(
        eta_eg * (a_i * a_i + eta_eg * a_i * c_i * c_i + eta_eg * eta_eg * fpow(c_i, 4)),
        eta_eg * c_i * c_i - a_i,
    )
    reg.check("ogda_sep_eg_tau_crit", tau_crit_eg == F(889, 144), "Exact tau_1*(7/24) = 889/144")
    T_eg_sep = beta_eg_x_y1_matrix(a_i, c_i, F(1), eta_eg, F(1, 20))
    ok_eg_sep, _ = schur_cohn_2x2(T_eg_sep)
    mu_y2_sep = F(1) - eta_eg * L_i + eta_eg * eta_eg * L_i * L_i
    reg.check(
        "ogda_sep_eg_stable",
        ok_eg_sep and mu_y2_sep > F(0) and mu_y2_sep < F(1),
        "tau-EG strictly stabilizes integer game where tau-OGDA fails for all (eta, tau)",
    )
    T_eg_sep_below = beta_eg_x_y1_matrix(a_i, c_i, F(1), eta_eg, F(1, 6))
    reg.check("ogda_sep_eg_tight_tau6", mat_det2(T_eg_sep_below) > F(1), "Tightness: tau=6 < 889/144 unstable")

    reg.end_section(expected_exact_checks=26)


# ---------------------------------------------------------------------------
# Section 5: Theorems 3A, 3B, 3C (Taxonomy, SOS Witnesses, Invariance Dichotomy)
# ---------------------------------------------------------------------------

def run_section_5_part_iii_taxonomy(reg: CheckRegistry) -> None:
    reg.begin_section("S5_PART_III_TAXONOMY_AND_INVARIANCE")

    # 1. Theorem 3B(3): Exact SOS certificate for f_glob via dedicated helper
    lhs_glob = [F(3, 4), F(-1, 2), F(0), F(0), F(1)]
    reg.check("f_glob_sos_poly_exact", verify_f_glob_sos(lhs_glob), "Exact SOS identity for f_glob")

    for idx, x in enumerate([F(1, 10), F(1, 2), F(-3, 5), F(7, 10)]):
        val_diag = -F(1, 2) * x * x + fpow(x, 4) + x * x - F(1, 4) * fpow(x, 4)
        val_zero = -F(1, 2) * x * x + fpow(x, 4)
        reg.check(
            f"f_glob_witness_{idx}",
            val_diag == F(1, 2) * x * x + F(3, 4) * fpow(x, 4) and val_diag > F(0) and val_zero < F(0),
            "f_glob CLM yet not LRM",
        )

    # 2. Theorem 3B(4): Exact SOS certificate for f_nc via dedicated helper
    lhs_nc = [F(1), F(-1), F(0), F(1)]
    reg.check("f_nc_sos_poly_exact", verify_f_nc_sos(lhs_nc), "Exact SOS identity for f_nc")
    for idx, u in enumerate([F(0), F(1, 4), F(1, 2), F(1), F(5)]):
        reg.check(f"f_nc_pos_{idx}", poly_eval(lhs_nc, u) >= F(1, 2), "u^3 - u + 1 >= 1/2")

    # 3. Theorem 3C(1): Exact SL_2(Z) non-invariance of Local Restricted Minimax
    A = [[F(-1)]]
    B = [[F(-1), F(0)], [F(0), F(0)]]
    B_pinv = [[F(-1), F(0)], [F(0), F(0)]]
    C = [[F(0), F(2)]]
    reg.check("sl2_pinv_axiom1", mat_mul(mat_mul(B, B_pinv), B) == B, "B B^+ B == B")
    reg.check("sl2_pinv_axiom2", mat_mul(mat_mul(B_pinv, B), B_pinv) == B_pinv, "B^+ B B^+ == B^+")
    S_orig = mat_add(A, mat_scale(F(-1), mat_mul(mat_mul(C, B_pinv), mat_transpose(C))))
    reg.check("sl2_S_orig_neg", S_orig == [[F(-1)]], "Original S = -1 < 0 (NOT LRM)")

    Q = [[F(1), F(0)], [F(1), F(1)]]
    reg.check("sl2_det_Q_one", mat_det2(Q) == F(1), "Q in SL_2(Z)")
    B_tilde = mat_mul(mat_mul(mat_transpose(Q), B), Q)
    C_tilde = mat_mul(C, Q)
    reg.check("sl2_B_tilde_same", B_tilde == B, "B_tilde == B so B_tilde^+ == B^+")
    reg.check("sl2_C_tilde_exact", C_tilde == [[F(2), F(2)]], "C_tilde == [[2, 2]]")
    S_tilde = mat_add(A, mat_scale(F(-1), mat_mul(mat_mul(C_tilde, B_pinv), mat_transpose(C_tilde))))
    reg.check("sl2_S_tilde_pos", S_tilde == [[F(3)]], "Sheared S_tilde = +3 > 0 (LRM)")

    # 4. Theorem 3C(2): Exact invariance for conformal orthogonal Q in R_{>0} * O(2)
    U = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]
    reg.check("orth_U_exact", mat_mul(mat_transpose(U), U) == mat_eye(2), "U^T U == I")
    s_conf = F(3, 2)
    Q_conf = mat_scale(s_conf, U)
    B_conf = mat_mul(mat_mul(mat_transpose(Q_conf), B), Q_conf)
    B_conf_pinv = mat_scale(fdiv(F(1), s_conf * s_conf), mat_mul(mat_mul(mat_transpose(U), B_pinv), U))
    reg.check("conf_pinv_axiom1", mat_mul(mat_mul(B_conf, B_conf_pinv), B_conf) == B_conf, "B_conf pinv 1")
    reg.check("conf_pinv_axiom2", mat_mul(mat_mul(B_conf_pinv, B_conf), B_conf_pinv) == B_conf_pinv, "B_conf pinv 2")
    C_conf = mat_mul(C, Q_conf)
    S_conf = mat_add(A, mat_scale(F(-1), mat_mul(mat_mul(C_conf, B_conf_pinv), mat_transpose(C_conf))))
    reg.check("conf_preserves_S", S_conf == S_orig, "Conformal orthogonal Q preserves S identically")

    # 5. Theorem 3C(2) converse witness: non-conformal diagonal scaling Q = diag(2, 1) breaks LRM
    Q_diag = [[F(2), F(0)], [F(0), F(1)]]
    B_nc = [[F(-1), F(-1)], [F(-1), F(-1)]]
    B_nc_pinv = [[F(-1, 4), F(-1, 4)], [F(-1, 4), F(-1, 4)]]
    reg.check("nonconf_pinv_orig", mat_mul(mat_mul(B_nc, B_nc_pinv), B_nc) == B_nc, "B_nc pinv")
    C_nc = [[F(1), F(-1)]]
    A_nc = [[F(-9, 50)]]
    S_nc_orig = mat_add(A_nc, mat_scale(F(-1), mat_mul(mat_mul(C_nc, B_nc_pinv), mat_transpose(C_nc))))
    B_nc_t = mat_mul(mat_mul(mat_transpose(Q_diag), B_nc), Q_diag)
    B_nc_t_pinv = mat_scale(F(-1, 25), [[F(4), F(2)], [F(2), F(1)]])
    reg.check("nonconf_pinv_tilde", mat_mul(mat_mul(B_nc_t, B_nc_t_pinv), B_nc_t) == B_nc_t, "B_nc_t pinv")
    C_nc_t = mat_mul(C_nc, Q_diag)
    S_nc_tilde = mat_add(A_nc, mat_scale(F(-1), mat_mul(mat_mul(C_nc_t, B_nc_t_pinv), mat_transpose(C_nc_t))))
    reg.check(
        "nonconf_diag_flips_lrm",
        S_nc_orig == [[F(-9, 50)]] and S_nc_tilde == [[F(9, 50)]],
        "Diagonal rescaling Q=diag(2,1) flips LRM from False to True",
    )

    # 6. Theorem 3C(3): GL_dx x GL_dy invariance of S_res(DF) >= 0 on a rank-deficient 2x2x2 game
    R_gl = [[F(1), F(1)], [F(0), F(1)]]
    Q_gl = [[F(1), F(0)], [F(1), F(1)]]
    A_gl = [[F(1), F(0)], [F(0), F(-1)]]
    B_gl = [[F(-1), F(0)], [F(0), F(0)]]
    C_gl = [[F(0), F(0)], [F(0), F(1)]]
    A_t = mat_mul(mat_mul(mat_transpose(R_gl), A_gl), R_gl)
    B_t = mat_mul(mat_mul(mat_transpose(Q_gl), B_gl), Q_gl)
    C_t = mat_mul(mat_mul(mat_transpose(R_gl), C_gl), Q_gl)
    v_t = [[F(1)], [F(0)]]
    u_t = [[F(0)], [F(0)]]
    reg.check(
        "sres_gl_constraint",
        mat_mul(mat_transpose(C_t), v_t) == mat_scale(F(-1), mat_mul(B_t, u_t)),
        "Transformed subspace constraint C_t^T v_t == -B_t u_t",
    )
    qval = mat_mul(mat_mul(mat_transpose(v_t), A_t), v_t)[0][0]
    reg.check("sres_gl_value_preserved", qval == F(1), "S_res quadratic form value preserved under GL_2 x GL_2")

    reg.end_section(expected_exact_checks=27)


# ---------------------------------------------------------------------------
# Section 6: Fail-Closed Negative Controls
# ---------------------------------------------------------------------------

def expect_raises(fn, label: str) -> bool:
    try:
        fn()
    except VerificationError:
        return True
    return False


def run_section_6_negative_controls(reg: CheckRegistry) -> None:
    reg.begin_section("S6_FAIL_CLOSED_NEGATIVE_CONTROLS")

    # 1. Exact subclass guard rejects bool (which is a subclass of int)
    reg.check("neg_bool_rejected_as_int", expect_raises(lambda: require_exact_int(True, "bool"), "bool"), "bool rejected")

    # 2. Exact Fraction guard rejects int
    reg.check("neg_int_rejected_as_frac", expect_raises(lambda: require_exact_frac(1, "int"), "int"), "int rejected")

    # 3. Division by zero & negative fpow exponent rejected
    reg.check("neg_fdiv_zero_rejected", expect_raises(lambda: fdiv(F(1), F(0)), "zero div"), "zero div rejected")
    reg.check("neg_fpow_neg_exp_rejected", expect_raises(lambda: fpow(F(2), -1), "neg exp"), "neg fpow rejected")

    # 4. Strict JSON parser rejects duplicate keys, float literals, and NaN
    reg.check(
        "neg_json_dup_key_rejected",
        expect_raises(lambda: strict_json_loads_no_dup_no_float('{"a": 1, "a": 2}'), "dup json"),
        "dup JSON key rejected",
    )
    reg.check(
        "neg_json_float_rejected",
        expect_raises(lambda: strict_json_loads_no_dup_no_float('{"a": 1.5}'), "float json"),
        "JSON float rejected",
    )
    reg.check(
        "neg_json_nan_rejected",
        expect_raises(lambda: strict_json_loads_no_dup_no_float('{"a": NaN}'), "nan json"),
        "JSON NaN rejected",
    )

    # 5. Corrupted similarity matrix fails H2 P == P H1
    _, _, H1, H2, P, _ = theorem_1a_pair(F(2), F(1))
    P_bad = [[P[0][0] + F(1), P[0][1]], [P[1][0], P[1][1]]]
    reg.check("neg_corrupted_P_fails", mat_mul(H2, P_bad) != mat_mul(P_bad, H1), "Corrupted P fails similarity")

    # 6. Unstable matrix fails Schur-Cohn
    T_unstable = [[F(2), F(0)], [F(0), F(1, 2)]]
    ok_u, _ = schur_cohn_2x2(T_unstable)
    reg.check("neg_unstable_fails_schur_cohn", not ok_u, "Unstable matrix rejected by Schur-Cohn")

    # 7. Corrupted SOS polynomials fail the actual positive SOS certificate helpers
    reg.check(
        "neg_corrupted_f_glob_sos_fails",
        not verify_f_glob_sos([F(3, 4), F(-1, 2), F(0), F(0), F(2)]),
        "Perturbed f_glob polynomial rejected by verify_f_glob_sos",
    )
    reg.check(
        "neg_corrupted_f_nc_sos_fails",
        not verify_f_nc_sos([F(1), F(-1), F(0), F(2)]),
        "Perturbed f_nc polynomial rejected by verify_f_nc_sos",
    )

    # 8. Exact-count CheckRegistry fails closed on wrong check count
    def wrong_count_registry() -> None:
        tmp = CheckRegistry(["A"])
        tmp.begin_section("A")
        tmp.check("c1", True, "ok")
        tmp.end_section(expected_exact_checks=2)

    reg.check("neg_registry_exact_count_enforced", expect_raises(wrong_count_registry, "count"), "exact count enforced")

    # 9. AST audit rejects bare and qualified pow calls, ** operator, true division, float literal, and assert
    reg.check("neg_ast_catches_pow_call", audit_ast_source("x = pow(2, -1)")["forbidden_call_nodes"] == 1, "pow caught")
    reg.check(
        "neg_ast_catches_qualified_pow_call",
        audit_ast_source("x = builtins.pow(2, -1)")["forbidden_call_nodes"] == 1,
        "qualified pow caught",
    )
    reg.check("neg_ast_catches_pow_op", audit_ast_source("x = 2 ** -1")["pow_nodes"] == 1, "** caught")
    reg.check("neg_ast_catches_div_op", audit_ast_source("x = 1 / 2")["div_nodes"] == 1, "/ caught")
    reg.check("neg_ast_catches_float", audit_ast_source("x = 1.5")["float_or_complex_nodes"] == 1, "float caught")
    reg.check("neg_ast_catches_assert", audit_ast_source("assert True")["assert_nodes"] == 1, "assert caught")

    reg.end_section(expected_exact_checks=18)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    expected_sections = [
        "S0_HYGIENE_AND_AST_AUDIT",
        "S1_THEOREM_1A_ISOSPECTRAL",
        "S2_THEOREMS_1B_1C_BLOCK_METHODS",
        "S3_THEOREM_2A_BETA_EG_BARRIER",
        "S4_THEOREM_2B_OGDA_BARRIER",
        "S5_PART_III_TAXONOMY_AND_INVARIANCE",
        "S6_FAIL_CLOSED_NEGATIVE_CONTROLS",
    ]
    reg = CheckRegistry(expected_sections)

    script_path = os.path.abspath(__file__)
    run_section_0_audits(reg, script_path)
    run_section_1_theorem_1a(reg)
    run_section_2_theorems_1b_1c(reg)
    run_section_3_theorem_2a(reg)
    run_section_4_theorem_2b(reg)
    run_section_5_part_iii_taxonomy(reg)
    run_section_6_negative_controls(reg)
    reg.finalize()

    print("ALL VERIFICATION SECTIONS PASSED (ZERO-FLOAT EXACT SYMBOLIC + RATIONAL CERTIFICATES)")
    for sec in reg.completed_sections:
        print(f"  [PASS] {sec}: {reg.section_counts[sec]} checks")
    print(f"TOTAL EXACT CHECKS PASSED: {reg.total_checks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
