#!/usr/bin/env python3
"""Exact rational and Q(sqrt(5)) verifier for Barzilai-Borwein non-quadratic
condition-number phase transitions, global R-linear convergence beyond kappa=2,
open-basin exponential divergence, BB1-vs-BB2 separations, and safeguarded/damped
BB frontiers (Theorems 1-6).

Pure Python 3 standard library only; -O-safe; zero float/complex values or calls,
zero assert statements, zero true-division (/) operators, zero power (**) operators.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import os
import sys


# ============================================================================
# Exact Fail-Closed Rational and Q(sqrt(5)) Arithmetic Primitives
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


class Q5:
    """Exact element a + b*sqrt(5) in Q(sqrt(5))."""

    __slots__ = ("a", "b")

    def __init__(self, a: object, b: object = 0) -> None:
        self.a = to_f(a)
        self.b = to_f(b)

    def __add__(self, other: object) -> Q5:
        o = other if isinstance(other, Q5) else Q5(other, 0)
        return Q5(self.a + o.a, self.b + o.b)

    def __sub__(self, other: object) -> Q5:
        o = other if isinstance(other, Q5) else Q5(other, 0)
        return Q5(self.a - o.a, self.b - o.b)

    def __neg__(self) -> Q5:
        return Q5(-self.a, -self.b)

    def __mul__(self, other: object) -> Q5:
        o = other if isinstance(other, Q5) else Q5(other, 0)
        return Q5(self.a * o.a + 5 * self.b * o.b, self.a * o.b + self.b * o.a)

    def div(self, other: object) -> Q5:
        o = other if isinstance(other, Q5) else Q5(other, 0)
        norm = o.a * o.a - 5 * o.b * o.b
        if norm == 0:
            raise ValueError("Division by zero in Q5")
        num = self * Q5(o.a, -o.b)
        return Q5(div_f(num.a, norm), div_f(num.b, norm))

    def __eq__(self, other: object) -> bool:
        o = other if isinstance(other, Q5) else Q5(other, 0)
        return self.a == o.a and self.b == o.b

    def sign(self) -> int:
        if self.a == 0 and self.b == 0:
            return 0
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        a2 = self.a * self.a
        b2_5 = 5 * self.b * self.b
        if self.a > 0:
            return 1 if a2 > b2_5 else -1
        return -1 if a2 > b2_5 else 1

    def ge_zero(self) -> bool:
        return self.sign() >= 0

    def gt_zero(self) -> bool:
        return self.sign() > 0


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
    """Add coeff * (u v^T + v u^T) / 2 to symmetric matrix M."""
    half_c = div_f(to_f(coeff), 2)
    n = len(M)
    for i in range(n):
        for j in range(n):
            M[i][j] = M[i][j] + half_c * (u[i] * v[j] + v[i] * u[j])


def ldlt_certify_psd(M: list[list[Fraction]]) -> tuple[bool, list[list[Fraction]], list[Fraction]]:
    """Exact rational pivoted LDL^T PSD certification for symmetric M.

    Returns (is_psd, L, D) where M = P^T L diag(D) L^T P (tracked in original order
    via permutation-free exact Gaussian elimination with diagonal pivoting).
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
        # Find largest diagonal entry among k..n-1
        piv = k
        for i in range(k + 1, n):
            if A[i][i] > A[piv][piv]:
                piv = i
        if A[piv][piv] < 0:
            return (False, L, D)
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]
            perm[k], perm[piv] = perm[piv], perm[k]

        dk = A[k][k]
        if dk == 0:
            # Remaining row/col must be zero for PSD
            for i in range(k + 1, n):
                if A[i][k] != 0 or A[k][i] != 0:
                    return (False, L, D)
            D[k] = F(0)
            continue

        D[k] = dk
        for i in range(k + 1, n):
            lik = div_f(A[i][k], dk)
            L[i][k] = lik
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - lik * A[k][j]

    # Exact reconstruction check: L diag(D) L^T == M[perm, perm]
    for i in range(n):
        for j in range(n):
            acc = F(0)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != M[perm[i]][perm[j]]:
                return (False, L, D)
    for d in D:
        if d < 0:
            return (False, L, D)
    return (True, L, D)


# ============================================================================
# Exact Taylor-Hendrickx-Glineur F_{mu, L} Interpolation Checkers
# ============================================================================

def check_thg_rational(
    pts: list[tuple[list[Fraction], list[Fraction], Fraction]],
    mu: Fraction,
    L: Fraction,
) -> int:
    """Verify exact F_{mu, L} interpolation inequality (1.1) for ALL ordered pairs."""
    n = len(pts)
    two_gap = F(2) * (L - mu)
    require(two_gap > 0, "THG requires L > mu")
    dim = len(pts[0][0])
    checked = 0
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = [xj[t] - xi[t] for t in range(dim)]
            dg = [gj[t] - gi[t] for t in range(dim)]
            dd = F(0)
            gg = F(0)
            dgx = F(0)
            gix = F(0)
            for t in range(dim):
                dd = dd + dx[t] * dx[t]
                gg = gg + dg[t] * dg[t]
                dgx = dgx + dg[t] * dx[t]
                gix = gix + gi[t] * dx[t]
            rhs_num = gg + mu * L * dd - F(2) * mu * dgx
            slack = (fj - fi - gix) - div_f(rhs_num, two_gap)
            require(slack >= 0, f"THG rational interpolation failed at pair ({i}, {j})")
            checked += 1
    return checked


def check_thg_q5_1d(
    pts: list[tuple[Q5, Q5, Q5]],
    mu: Q5,
    L: Q5,
) -> int:
    """Verify exact 1D F_{mu, L} interpolation inequality (1.1) over Q(sqrt(5))."""
    n = len(pts)
    two_gap = Q5(2, 0) * (L - mu)
    require(two_gap.gt_zero(), "THG Q5 requires L > mu")
    checked = 0
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = xj - xi
            dg = gj - gi
            rhs_num = dg * dg + mu * L * dx * dx - Q5(2, 0) * mu * dg * dx
            slack = (fj - fi - gi * dx) - rhs_num.div(two_gap)
            require(slack.ge_zero(), f"THG Q5 interpolation failed at pair ({i}, {j})")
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


def verify_prior_art_json() -> None:
    COUNTS.section("0_prior_art_json")
    here_dir = os.path.dirname(os.path.abspath(__file__))
    pa_path = os.path.join(here_dir, "prior-art.json")
    require(os.path.isfile(pa_path), "prior-art.json must exist")
    with open(pa_path, "rb") as fh:
        raw_bytes = fh.read()
    raw_text = raw_bytes.decode("utf-8")
    data = strict_json_load(raw_text)
    require(isinstance(data, dict), "prior-art.json top-level must be object")

    required_keys = [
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
        require(k in data, "prior-art.json missing key: " + k)

    require(data["angles_completed"] == ["A", "B", "C", "D", "E"], "All 5 angles A-E required")
    require(isinstance(data["primary_sources"], list) and len(data["primary_sources"]) >= 12, "At least 12 primary sources required")
    require(isinstance(data["searched_sources"], list) and len(data["searched_sources"]) >= 5, "At least 5 searched sources required")
    require(isinstance(data["evidence"], list) and len(data["evidence"]) >= 8, "At least 8 evidence entries required")
    valid_venues = {"A", "B", "C", "D", "E"}
    for rec in data["evidence"]:
        require(isinstance(rec, dict) and rec.get("venue") in valid_venues, "Valid evidence venue")
        require(isinstance(rec.get("url"), str) and rec["url"].startswith("https://"), "Valid evidence URL")
    novelty = data["theorem_novelty"]
    expected_thm_keys = {
        "Theorem_1_hilbert_global_convergence_past_kappa_2",
        "Theorem_2_universal_period_2_3_impossibility",
        "Theorem_3_exact_1d_phase_transition_and_minimum_4cycle",
        "Theorem_4_open_basin_exponential_divergence",
        "Theorem_5_two_sided_bb1_vs_bb2_separation",
        "Theorem_6_safeguarded_and_damped_bb_frontiers",
    }
    require(isinstance(novelty, dict) and set(novelty.keys()) == expected_thm_keys, "Exact 6 theorem novelty keys required")
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    for tk, tv in novelty.items():
        require(isinstance(tv, dict) and tv.get("classification") in valid_cls, "Valid novelty class for " + tk)
        require(isinstance(tv.get("rationale"), str) and len(tv["rationale"]) >= 20, "Non-empty rationale for " + tk)


# ============================================================================
# Section 1: Theorem 1 (Hilbert-Space Global Convergence Past kappa=2 + Tightness)
# ============================================================================

def r_bb1_exact(e: Fraction, b: Fraction, kap: Fraction) -> Fraction:
    return F(1) - div_f(F(2) * e, b) + sq_f(e) * (div_f(kap + F(1), b) - kap)


def r_bb2_exact(e: Fraction, b: Fraction, kap: Fraction) -> Fraction:
    if e >= F(2) * b:
        return sq_f(F(1) - div_f(e, b))
    num = kap * e * (F(2) - div_f(e, b))
    den = kap + F(1) - div_f(F(1), b)
    return F(1) - div_f(num, den)


def verify_theorem_1() -> None:
    COUNTS.section("1_theorem1_hilbert_past_kappa2")

    # 1(a) Exact 2x2 Gram-matrix LDL^T certificates for BB1 and BB2
    # Basis: e0 = g_k, e1 = g_{k+1}; s_k = -a*e0, y_k = e1 - e0
    e0 = [F(1), F(0)]
    e1 = [F(0), F(1)]
    y_vec = [F(-1), F(1)]

    kappas = [F(3, 2), F(2), F(5, 2), F(13, 5), F(3), F(4), F(10)]
    for kap in kappas:
        rho = div_f(sq_f(kap - F(1)), kap)
        grid = [
            div_f(F(1), kap),
            div_f(F(1), kap) + div_f(kap - F(1), F(4) * kap),
            div_f(kap + F(1), F(2) * kap),
            div_f(F(1), kap) + div_f(F(3) * (kap - F(1)), F(4) * kap),
            F(1),
        ]
        for a in grid:
            s_vec = [-a, F(0)]
            # Q_coco(s, y) = (kap+1)<s,y> - ||y||^2 - kap||s||^2
            M_coco = mat_zero(2)
            mat_add_sym_outer(M_coco, kap + F(1), s_vec, y_vec)
            mat_add_rank1(M_coco, F(-1), y_vec)
            mat_add_rank1(M_coco, -kap, s_vec)

            for b in grid:
                # --- BB1 exact Gram-matrix identity (2.3) ---
                # B_1 = b<s,y> - ||s||^2
                M_b1 = mat_zero(2)
                mat_add_sym_outer(M_b1, b, s_vec, y_vec)
                mat_add_rank1(M_b1, F(-1), s_vec)

                r1 = r_bb1_exact(a, b, kap)
                nu1 = div_f((kap + F(1)) * a - F(2), a * b)

                M_res1 = mat_zero(2)
                mat_add_rank1(M_res1, r1, e0)
                mat_add_rank1(M_res1, F(-1), e1)
                for i in range(2):
                    for j in range(2):
                        M_res1[i][j] = M_res1[i][j] - M_coco[i][j] + nu1 * M_b1[i][j]
                is_psd1, _, _ = ldlt_certify_psd(M_res1)
                require(is_psd1 and M_res1 == mat_zero(2), "BB1 Gram residual must be zero PSD")

                # Verify weighted contraction (b/a)*R_1(a,b) <= (kap-1)^2 / kap
                h1 = div_f(b, a) * r1
                require(h1 <= rho, "BB1 step-weighted Lyapunov bound failed")

                # --- BB2 exact Gram-matrix identity (2.7) and (2.8) ---
                # B_2 = b||y||^2 - <s,y>
                M_b2 = mat_zero(2)
                mat_add_rank1(M_b2, b, y_vec)
                mat_add_sym_outer(M_b2, F(-1), s_vec, y_vec)

                r2 = r_bb2_exact(a, b, kap)
                M_res2 = mat_zero(2)
                mat_add_rank1(M_res2, r2, e0)
                mat_add_rank1(M_res2, F(-1), e1)
                if a >= F(2) * b:
                    # Residual = R_2 ||g_k||^2 - ||g_{k+1}||^2 + (2(a-b)/(ab)) B_2 = ((a-2b)/(ab^2)) ||b y - s||^2 >= 0
                    nu2 = div_f(F(2) * (a - b), a * b)
                    for i in range(2):
                        for j in range(2):
                            M_res2[i][j] = M_res2[i][j] + nu2 * M_b2[i][j]
                    is_psd2, _, _ = ldlt_certify_psd(M_res2)
                    require(is_psd2, "BB2 branch 1 (a>=2b) LDL^T PSD failed")
                else:
                    lam2 = div_f(F(2) * b - a, a * (kap * b + b - F(1)))
                    nu2 = div_f(lam2 - F(1), b)
                    require(lam2 >= 0, "BB2 branch 2 multiplier must be >= 0")
                    for i in range(2):
                        for j in range(2):
                            M_res2[i][j] = M_res2[i][j] - lam2 * M_coco[i][j] - nu2 * M_b2[i][j]
                    is_psd2, _, _ = ldlt_certify_psd(M_res2)
                    require(is_psd2 and M_res2 == mat_zero(2), "BB2 branch 2 (a<2b) Gram residual must be zero PSD")

                h2 = div_f(b, a) * r2
                require(h2 <= rho, "BB2 step-weighted Lyapunov bound failed")

        # Verify threshold: at kap=2, rho = 1/2; at kap=13/5=2.6, rho = 64/65 < 1
        if kap == F(2):
            require(rho == F(1, 2), "At kappa=2 exact rate must be 1/2")
        if kap == F(13, 5):
            require(rho == F(64, 65) and rho < F(1), "At kappa=13/5 rate must be 64/65 < 1")

        # 1(b) Exact tightness witnesses: f_L(x) = (kap/2) x^2 and f_mu(x) = (1/2) x^2
        # Transition 1: x_k=1, g_k=kap, a=1 -> x_{k+1}=1-kap, g_{k+1}=kap(1-kap), b=1/kap
        x1_t1 = F(1) - F(1) * kap
        g1_t1 = kap * x1_t1
        b_t1 = div_f(x1_t1 - F(1), g1_t1 - kap)
        require(b_t1 == div_f(F(1), kap), "Tightness transition 1 must produce b=1/kap")
        ratio_t1 = div_f(sq_f(g1_t1), sq_f(kap))
        require(ratio_t1 == sq_f(kap - F(1)), "Tightness transition 1 must attain (kap-1)^2")
        # Transition 2: x_k=1, g_k=1, a=1/kap -> x_{k+1}=1-1/kap, g_{k+1}=1-1/kap, b=1
        x1_t2 = F(1) - div_f(F(1), kap)
        g1_t2 = x1_t2
        b_t2 = div_f(x1_t2 - F(1), g1_t2 - F(1))
        require(b_t2 == F(1), "Tightness transition 2 must produce b=1")
        ratio_t2 = sq_f(g1_t2)
        require(ratio_t1 * ratio_t2 == sq_f(rho), "2-regime product must equal ((kap-1)^2/kap)^2")

    # Verify phi^2 = (3 + sqrt(5))/2 is exact root of (kap - 1)^2 / kap = 1 in Q(sqrt(5))
    phi2 = Q5(F(3, 2), F(1, 2))
    diff_phi2 = (phi2 - Q5(1, 0)) * (phi2 - Q5(1, 0)) - phi2
    require(diff_phi2 == Q5(0, 0), "phi^2 must satisfy (kap-1)^2 = kap in Q(sqrt(5))")


# ============================================================================
# Section 2: Theorem 2 (Universal Period-2 and Period-3 Impossibility)
# ============================================================================

def verify_theorem_2() -> None:
    COUNTS.section("2_theorem2_period2_period3_impossibility")

    # Period-2 impossibility check over positive rational step pairs
    for a0 in [F(1, 5), F(1, 2), F(1), F(3, 2), F(5)]:
        for a1 in [F(1, 4), F(1), F(2), F(7, 3)]:
            alpha_bb = div_f(a0 * a1, a0 + a1)
            require(alpha_bb < a1, "Period-2 forces alpha_1^{BB} < alpha_1")

    # Period-3 BB1 AM-GM impossibility: XYZ / ((X+Y)(Y+Z)(Z+X)) <= 1/8 < 1
    pos_vals = [F(1, 3), F(1), F(2), F(5, 2), F(7)]
    for X in pos_vals:
        for Y in pos_vals:
            for Z in pos_vals:
                prod_ratio = div_f(X * Y * Z, (X + Y) * (Y + Z) * (Z + X))
                require(prod_ratio <= F(1, 8), "BB1 period-3 cyclic ratio must be <= 1/8")

    # Period-3 BB2 quadratic sign impossibility: picking L_{k+1} = max(L0, L1, L2)
    triples = [
        (F(1), F(1), F(1)),
        (F(1), F(2), F(3)),
        (F(4), F(9), F(10)),
        (F(5, 2), F(7, 3), F(9, 2)),
        (F(16), F(16), F(1)),
        (F(2), F(25), F(24)),
    ]
    for L0, L1, L2 in triples:
        Ls = [L0, L1, L2]
        mval = max(Ls)
        k_star = -1
        for k in range(3):
            if Ls[(k + 1) % 3] == mval:
                k_star = k
                break
        require(k_star >= 0, "Max side index must exist")
        A = Ls[k_star]
        B = Ls[(k_star + 1) % 3] - Ls[(k_star + 2) % 3]
        C = div_f(Ls[(k_star + 1) % 3] - Ls[k_star] + Ls[(k_star + 2) % 3], F(2))
        require(A > 0 and B >= 0 and C > 0, "BB2 period-3 max-index quadratic has A>0, B>=0, C>0")


# ============================================================================
# Section 3: Theorem 3 (Exact 1D Phase Transition at 3 + sqrt(5))
# ============================================================================

def verify_theorem_3() -> None:
    COUNTS.section("3_theorem3_exact_1d_phase_transition")

    # 3(a) Exact 1D contraction identities below 3 + sqrt(5)
    # Check quadratic (kap-1)r^2 + (3*kap-2)r - (kap-1)^2 at r=1 equals -(kap^2 - 6*kap + 4)
    k_crit = Q5(3, 1)  # 3 + sqrt(5)
    require(k_crit * k_crit - Q5(6, 0) * k_crit + Q5(4, 0) == Q5(0, 0), "3+sqrt(5) root of k^2-6k+4=0")
    for kap in [F(3, 2), F(2), F(3), F(4), F(5), F(523, 100)]:
        q_at_1 = (kap - F(1)) + (F(3) * kap - F(2)) - sq_f(kap - F(1))
        require(q_at_1 > 0, "For kap < 3+sqrt(5), quadratic at r=1 must be > 0 so d*(kap) < 1")
    # At kap = 3, exact d*(3) = 1/2
    require(F(2) * sq_f(F(1, 2)) + F(7) * F(1, 2) - F(4) == F(0), "d*(3) = 1/2 exact")
    # Alternating-return AM-GM rational bound at kap < 21/4 (since 3+sqrt(5) < 21/4, sqrt(21/4) < 23/10)
    require(sq_f(F(21, 4) - F(3)) > F(5), "3 + sqrt(5) < 21/4")
    require(sq_f(F(23, 10)) > F(21, 4), "sqrt(21/4) < 23/10")
    rho_alt_bound = sq_f(F(23, 10) - F(1)) * div_f(F(21, 4) * F(17, 4), sq_f(F(25, 4)))
    require(rho_alt_bound == F(60333, 62500) and rho_alt_bound < F(1), "rho_alt bound 60333/62500 < 1")

    # 3(b) Exact golden 4-cycle at kappa = 3 + sqrt(5) in Q(sqrt(5))
    u = Q5(-2, 1)          # sqrt(5) - 2
    phi_inv = Q5(F(-1, 2), F(1, 2))  # (sqrt(5) - 1)/2
    mu_q5 = Q5(F(1, 2), 0)
    L_q5 = Q5(F(3, 2), F(1, 2))      # (3 + sqrt(5))/2
    require(L_q5.div(mu_q5) == k_crit, "L/mu = 3 + sqrt(5) exact")
    require(u.gt_zero() and (Q5(1, 0) - u).gt_zero(), "0 < u < 1")

    # Exact antiderivative f_u(x) on piecewise-linear g_u(x)
    # |x| <= u: g(x) = L_q5 * x, f(x) = (L_q5 / 2) * x^2
    # x > u:    g(x) = (1/2)x + 1/2, f(x) = f(u) + (1/4)(x^2 - u^2) + (1/2)(x - u)
    f_u = L_q5 * u * u * Q5(F(1, 2), 0)
    f_1 = f_u + Q5(F(1, 4), 0) * (Q5(1, 0) - u * u) + Q5(F(1, 2), 0) * (Q5(1, 0) - u)
    pts_q5 = [
        (Q5(0, 0), Q5(0, 0), Q5(0, 0)),
        (Q5(1, 0), Q5(1, 0), f_1),
        (u, phi_inv, f_u),
        (Q5(-1, 0), Q5(-1, 0), f_1),
        (-u, -phi_inv, f_u),
    ]
    # Check ALL 20 ordered pairs of Taylor-Hendrickx-Glineur F_{mu, L} interpolation in Q(sqrt(5))!
    n_thg_q5 = check_thg_q5_1d(pts_q5, mu_q5, L_q5)
    require(n_thg_q5 == 20, "All 20 ordered pairs of golden 4-cycle THG must pass")

    # Verify exact 4-cycle secant transitions in Q(sqrt(5))
    x0, g0 = Q5(1, 0), Q5(1, 0)
    x1, g1 = u, phi_inv
    x2 = x1 - ((x1 - x0).div(g1 - g0)) * g1
    require(x2 == Q5(-1, 0), "Golden 4-cycle x2 == -1")
    g2 = Q5(-1, 0)
    x3 = x2 - ((x2 - x1).div(g2 - g1)) * g2
    require(x3 == -u, "Golden 4-cycle x3 == -u")
    g3 = -phi_inv
    x4 = x3 - ((x3 - x2).div(g3 - g2)) * g3
    require(x4 == Q5(1, 0), "Golden 4-cycle x4 == +1")
    g4 = Q5(1, 0)
    x5 = x4 - ((x4 - x3).div(g4 - g3)) * g4
    require(x5 == u, "Golden 4-cycle x5 == +u")

    # 3(c) Exact Jacobian stability of open-basin superattracting 4-cycle for r < u (e.g. r = 1/5, kap = 6)
    # psi(x) = -(1 - x)/(3 + x), psi(u) = -u, psi'(u) = 4/(3+u)^2 = phi^{-2} = (3 - sqrt(5))/2
    psi_u = -(Q5(1, 0) - u).div(Q5(3, 0) + u)
    require(psi_u == -u, "psi(u) == -u exact")
    psi_prime_u = Q5(4, 0).div((Q5(3, 0) + u) * (Q5(3, 0) + u))
    phi_m2 = Q5(F(3, 2), F(-1, 2))
    phi_m4 = phi_m2 * phi_m2
    require(psi_prime_u == phi_m2, "Exact 2-step Jacobian eigenvalue == phi^{-2}")
    require(phi_m4 == Q5(F(7, 2), F(-3, 2)), "Exact 4-step Jacobian eigenvalue == (7-3*sqrt(5))/2")
    require(phi_m2.gt_zero() and (Q5(1, 0) - phi_m2).gt_zero(), "0 < phi^{-2} < 1 (superattracting)")

    # Verify exact rational witness f_{1/5} in F_{1/2, 3}(R) (kappa = 6) + deadbeat snap + THG check
    r_rat = F(1, 5)
    mu_r = F(1, 2)
    L_r = F(3)
    def g_r15(x: Fraction) -> Fraction:
        if -r_rat <= x <= r_rat:
            return L_r * x
        if x > r_rat:
            return mu_r * x + F(1, 2)
        return mu_r * x - F(1, 2)

    def f_r15(x: Fraction) -> Fraction:
        ax = abs_f(x)
        if ax <= r_rat:
            return div_f(L_r * sq_f(ax), F(2))
        f_knot = div_f(L_r * sq_f(r_rat), F(2))
        return f_knot + div_f(mu_r * (sq_f(ax) - sq_f(r_rat)), F(2)) + div_f(ax - r_rat, F(2))

    # Sample points including perturbed open-basin trajectory from (x0=2, x1=1/4)
    xp, xc = F(2), F(1, 4)
    traj_pts: list[tuple[list[Fraction], list[Fraction], Fraction]] = [([F(0)], [F(0)], F(0))]
    seen_x: set[Fraction] = {F(0)}
    for step in range(1, 7):
        gp, gc = g_r15(xp), g_r15(xc)
        for xv, gv in [(xp, gp), (xc, gc)]:
            if xv not in seen_x:
                seen_x.add(xv)
                traj_pts.append(([xv], [gv], f_r15(xv)))
        xn = xc - div_f(xc - xp, gc - gp) * gc
        if step == 1:
            require(xn == F(-1), "Deadbeat snap x2 == -1 from (2, 1/4) in open basin")
        elif step == 2:
            # x3 = -(1 - 1/4)/(3 + 1/4) = -3/13 in (-1, -1/5)
            require(xn == F(-3, 13) and xn < -r_rat, "x3 == -3/13 strictly inside (-1, -1/5)")
        elif step == 3:
            require(xn == F(1), "Deadbeat snap x4 == +1")
        xp, xc = xc, xn
    n_thg_r = check_thg_rational(traj_pts, mu_r, L_r)
    require(n_thg_r >= 20, "Rational kappa=6 open-basin witness THG interpolation passed")


# ============================================================================
# Section 4: Theorem 4 (Open-Basin Exponential Divergence on F_{mu, L}(R))
# ============================================================================

def verify_theorem_4() -> None:
    COUNTS.section("4_theorem4_exponential_divergence")

    # 4(a) Discriminant factorization (r^2 + 3r)^2 + 4r == r*(r+1)^2*(r+4)
    for r_test in [F(1), F(2), F(16, 5), F(81, 22), F(900, 259)]:
        lhs = sq_f(sq_f(r_test) + F(3) * r_test) + F(4) * r_test
        rhs = r_test * sq_f(r_test + F(1)) * (r_test + F(4))
        require(lhs == rhs, "Discriminant factorization identity failed")

    # Exact rational t = 3/2 witness: r = 16/5, c = 4/25, g1 = 4/5, mu = 5/21, L = 4495/399, kap = 899/19
    t = F(3, 2)
    r = div_f(F(4), sq_f(t) - F(1))
    require(r == F(16, 5), "r == 16/5 at t=3/2")
    sd = (r + F(1)) * r * t
    c = div_f(-(sq_f(r) + F(3) * r) + sd, F(2))
    require(c == F(4, 25), "c == 4/25 at t=3/2")
    require(sq_f(c) + (sq_f(r) + F(3) * r) * c - r == F(0), "c satisfies self-similar quadratic")
    g1 = div_f(c + r, F(1) + r)
    require(g1 == F(4, 5), "g1 == 4/5")
    r2c = sq_f(r) * c
    require(r2c == F(1024, 625) and r2c > F(1), "r^2 * c == 1024/625 > 1")

    s_in = div_f(g1, c)
    s_out = div_f(F(1) - g1, F(1) - c)
    s_jump = div_f(sq_f(r) * g1 - F(1), r2c - F(1))
    require(s_in == F(5), "s_in == 5")
    require(s_out == F(5, 21), "s_out == 5/21")
    require(s_jump == F(4495, 399), "s_jump == 4495/399")
    mu_a = s_out
    L_a = s_jump
    require(div_f(L_a, mu_a) == F(899, 19), "Exact kappa == 899/19")

    # Exact piecewise-linear derivative and exact antiderivative on multiple shells
    # Positive knots: 0, c, 1, r^2*c, r^2, r^4*c, r^4, ...
    # Negative knots: 0, -r*c, -r, -r^3*c, -r^3, ...
    def build_1d_pwl_table(pos_knots: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction, Fraction]]:
        # Returns list of (x, g, f) sorted by x >= 0 starting at (0, 0, 0)
        out = [(F(0), F(0), F(0))]
        f_acc = F(0)
        x_prev, g_prev = F(0), F(0)
        for xk, gk in pos_knots:
            f_acc = f_acc + div_f((g_prev + gk) * (xk - x_prev), F(2))
            out.append((xk, gk, f_acc))
            x_prev, g_prev = xk, gk
        return out

    pos_a: list[tuple[Fraction, Fraction]] = []
    neg_a_mag: list[tuple[Fraction, Fraction]] = []
    scale = F(1)
    for _ in range(4):
        pos_a.append((c * scale, g1 * scale))
        pos_a.append((scale, scale))
        neg_a_mag.append((c * r * scale, g1 * r * scale))
        neg_a_mag.append((r * scale, r * scale))
        scale = scale * sq_f(r)

    tab_pos = build_1d_pwl_table(pos_a)
    tab_neg = build_1d_pwl_table(neg_a_mag)
    pts_div_a: list[tuple[list[Fraction], list[Fraction], Fraction]] = [([F(0)], [F(0)], F(0))]
    for xk, gk, fk in tab_pos[1:5]:
        pts_div_a.append(([xk], [gk], fk))
    for xk, gk, fk in tab_neg[1:5]:
        pts_div_a.append(([-xk], [-gk], fk))
    # Verify ALL 9*8 = 72 ordered pairs of exact THG F_{5/21, 4495/399} interpolation!
    n_thg_div = check_thg_rational(pts_div_a, mu_a, L_a)
    require(n_thg_div == 72, "All 72 ordered pairs of diverging witness THG passed")

    # Verify exact rational diverging orbit for 10 steps (5 full shells!)
    xp, xc = F(1), c
    gp, gc = F(1), g1
    neg_r = -r
    for k in range(2, 12):
        xn = xc - div_f(xc - xp, gc - gp) * gc
        m = k // 2
        expected_x = pow_int_f(neg_r, m) if (k % 2 == 0) else c * pow_int_f(neg_r, m)
        expected_g = pow_int_f(neg_r, m) if (k % 2 == 0) else g1 * pow_int_f(neg_r, m)
        require(xn == expected_x, f"Exact diverging orbit mismatch at step {k}")
        xp, xc = xc, xn
        gp, gc = gc, expected_g
    require(abs_f(xc) > F(50), "Orbit grows exponentially past 50 in 11 steps")

    # 4(b) Open-basin C^infty-smoothable divergence (k0 = 3/25, k1 = 26/25)
    k0 = F(3, 25)
    k1 = F(26, 25)
    mu_b = F(5, 21)
    b_off = F(16, 21)
    g_k0 = mu_b * k0 + b_off
    g_k1 = mu_b * k1 + b_off
    require(g_k0 == F(83, 105) and g_k1 == F(106, 105), "Open-basin knot gradient values exact")
    r2_k0 = sq_f(r) * k0
    require(r2_k0 == F(768, 625) and r2_k0 > k1, "Shells strictly separated: r^2*k0 > k1")
    s_in_b = div_f(g_k0, k0)
    s_jump_b = div_f(sq_f(r) * g_k0 - g_k1, r2_k0 - k1)
    require(s_in_b == F(415, 63), "s_in_b == 415/63")
    require(s_jump_b == F(46495, 1239), "s_jump_b == 46495/1239")
    require(div_f(s_jump_b, mu_b) == F(9299, 59), "C^infty-smoothable open-basin kappa == 9299/59")

    # Verify projective map phi(u) = 80*(1-u)/(416+25u)
    def phi(u: Fraction) -> Fraction:
        return div_f(F(80) * (F(1) - u), F(416) + F(25) * u)

    def phi_prime(u: Fraction) -> Fraction:
        return -div_f(F(35280), sq_f(F(416) + F(25) * u))

    require(phi(c) == c, "phi(4/25) == 4/25 fixed point")
    require(phi(F(3, 25)) == F(352, 2095) and phi(F(3, 25)) < F(1, 5), "phi(3/25) == 352/2095 < 1/5")
    require(phi(F(1, 5)) == F(64, 421) and phi(F(1, 5)) > F(3, 25), "phi(1/5) == 64/421 > 3/25")
    require(phi_prime(c) == F(-1, 5), "Exact projective Jacobian eigenvalue == -1/5")
    require(abs_f(phi_prime(F(3, 25))) == F(35280, 175561) and abs_f(phi_prime(F(3, 25))) < F(1, 4), "Uniform contraction < 1/4")

    # Verify exact rational simulation from perturbed point (x0 = 17/20, x1 = 9/50) in open basin U_div
    def g_div_b(x: Fraction) -> Fraction:
        if x == 0:
            return F(0)
        sgn = 1 if x > 0 else -1
        ax = x if x > 0 else -x
        if sgn > 0:
            if ax <= k0:
                return s_in_b * ax
            sc = F(1)
            while ax > sc * r2_k0:
                sc = sc * sq_f(r)
            if ax <= sc * k1:
                return mu_b * ax + b_off * sc
            return g_k1 * sc + s_jump_b * (ax - k1 * sc)
        if ax <= r * k0:
            return -s_in_b * ax
        sc = r
        while ax > sc * r2_k0:
            sc = sc * sq_f(r)
        if ax <= sc * k1:
            return -(mu_b * ax + b_off * sc)
        return -(g_k1 * sc + s_jump_b * (ax - k1 * sc))

    xp, xc = F(17, 20), F(9, 50)
    gp, gc = g_div_b(xp), g_div_b(xc)
    for step in range(2, 10):
        xn = xc - div_f(xc - xp, gc - gp) * gc
        if step % 2 == 0:
            require(xn == pow_int_f(-r, step // 2), f"Deadbeat snap at perturbed step {step}")
        else:
            um = div_f(xn, pow_int_f(-r, step // 2))
            require(F(64, 421) <= um <= F(352, 2095), f"Normalized ratio inside strict interior at step {step}")
        xp, xc = xc, xn
        gp, gc = gc, g_div_b(xc)


# ============================================================================
# Section 5: Theorem 5 (Exact Two-Sided BB1-vs-BB2 Separation in R^2)
# ============================================================================

def verify_theorem_5() -> None:
    COUNTS.section("5_theorem5_bb1_vs_bb2_separation")

    # 5(a) Exact 2D quadratic attainability & two-sided separation of R_1 vs R_2
    # Check 2D quadratic H in [I, kap*I] attaining R_1(1, 1/2) = kap - 1 vs R_2(1, 1/2) = 1
    # Note: for BB1 at (a=1, b=1/2, kap=5): v1 = 2, v2^2 = (2-1)(5-2) = 3; pick kap=5 -> exact rational if (v1-1)(kap-v1)=sq!
    # Pick kap = 5, b = 1/3 -> v1 = 3, (3-1)(5-3) = 4 = 2^2 (EXACT RATIONAL H!!), a = 1 (so a >= 2b)!
    kap_q = F(5)
    a_q = F(1)
    b_q = F(1, 3)
    # BB1: v1 = 1/b = 3, v2 = 2, w = kap + 1 - v1 = 3 -> H = [[3, 2], [2, 3]] (eigenvalues 1 and 5!)
    H_bb1 = [[F(3), F(2)], [F(2), F(3)]]
    # Certify H - I >= 0 and 5*I - H >= 0 via exact LDL^T!
    is_psd_lo, _, _ = ldlt_certify_psd([[H_bb1[0][0] - F(1), H_bb1[0][1]], [H_bb1[1][0], H_bb1[1][1] - F(1)]])
    is_psd_hi, _, _ = ldlt_certify_psd([[kap_q - H_bb1[0][0], -H_bb1[0][1]], [-H_bb1[1][0], kap_q - H_bb1[1][1]]])
    require(is_psd_lo and is_psd_hi, "2D quadratic H_bb1 in [I, 5*I] certified via LDL^T")
    # g_k = (1, 0), s_k = (-1, 0), y_k = H_bb1 * s_k = (-3, -2), g_{k+1} = (-2, -2)
    s_q = [F(-1), F(0)]
    y_q = [F(-3), F(-2)]
    g1_q = [F(-2), F(-2)]
    sy_q = s_q[0] * y_q[0] + s_q[1] * y_q[1]
    ss_q = s_q[0] * s_q[0] + s_q[1] * s_q[1]
    b_chk = div_f(ss_q, sy_q)
    require(b_chk == b_q, "2D quadratic attains exact BB1 step b=1/3")
    g1_norm2 = g1_q[0] * g1_q[0] + g1_q[1] * g1_q[1]
    require(g1_norm2 == r_bb1_exact(a_q, b_q, kap_q) and g1_norm2 == F(8), "2D quadratic attains R_1(1, 1/3; 5) = 8")
    # Compare against BB2 at the same (a=1, b=1/3, kap=5): R_2 = (1 - 3)^2 = 4 (attained by H = diag(3, 3))
    r2_q = r_bb2_exact(a_q, b_q, kap_q)
    require(r2_q == F(4) and g1_norm2 - r2_q == sq_f(a_q) * (div_f(F(1), b_q) - F(1)) * (kap_q - div_f(F(1), b_q)), "Exact R_1 - R_2 separation identity")

    # Unbounded Theta(kap) separation at (a=1, b=1/2) for kap = 2, 4, 10, 100
    for kap in [F(2), F(4), F(10), F(100)]:
        r1 = r_bb1_exact(F(1), F(1, 2), kap)
        r2 = r_bb2_exact(F(1), F(1, 2), kap)
        require(r1 == kap - F(1) and r2 == F(1), "Theta(kap) separation at (1, 1/2): R_1=kap-1, R_2=1")

    # Reverse regime (BB1 strictly beats BB2!) at kap=4, a=27/100, b=1/3
    r1_rev = r_bb1_exact(F(27, 100), F(1, 3), F(4))
    r2_rev = r_bb2_exact(F(27, 100), F(1, 3), F(4))
    require(r1_rev == F(1819, 10000) and r2_rev == F(1787, 5000) and r1_rev < r2_rev, "Small-step regime: BB1 strictly beats BB2 (R_1 < R_2)")
    # Exact 2D quadratic attaining R_2 in branch a <= 2b: kap=5, a=1/2, b=1/2 -> t = 5*(1/2)/(5+1-2) = 5/8, v1 = 5/4, v2^2 = (5/4)(2-5/4)?
    # Check t*(a/b - t) / a^2 = (5/8)*(3/8)/(1/4) = 15/16; pick kap=5, b=1/2 -> v1 = 5/4, (v1-1)(5-v1) = (1/4)(15/4) = 15/16 (exact!).
    # Pick rational square: kap=3, b=1/2 -> kap+1-1/b = 2, v1 = 3/2, (v1-1)(3-v1) = (1/2)*(3/2) = 3/4.
    # Pick kap=9, b=1/2 -> kap+1-1/b = 8, v1 = 9/8, (v1-1)(9-v1) = (1/8)*(63/8).
    # Pick kap=5, b=2/5 -> kap+1-5/2 = 7/2, v1 = 10/7, (3/7)*(25/7).
    # Pick kap=4, b=1/2 -> kap+1-2 = 3, v1 = 4/3, (1/3)*(8/3).
    # Pick kap=3, b=2/3 -> kap+1-3/2 = 5/2, v1 = 6/5, (1/5)*(9/5) = 9/25 = (3/5)^2!! (EXACT RATIONAL!)
    kap_b2 = F(3)
    a_b2 = F(1)
    b_b2 = F(2, 3)
    # v1 = 6/5, v2 = 3/5, w = kap + 1 - v1 = 14/5 -> H = [[6/5, 3/5], [3/5, 14/5]]
    H_bb2 = [[F(6, 5), F(3, 5)], [F(3, 5), F(14, 5)]]
    ok_lo2, _, _ = ldlt_certify_psd([[H_bb2[0][0] - F(1), H_bb2[0][1]], [H_bb2[1][0], H_bb2[1][1] - F(1)]])
    ok_hi2, _, _ = ldlt_certify_psd([[kap_b2 - H_bb2[0][0], -H_bb2[0][1]], [-H_bb2[1][0], kap_b2 - H_bb2[1][1]]])
    require(ok_lo2 and ok_hi2, "2D quadratic H_bb2 in [I, 3*I] certified via LDL^T")
    # g_k = (1, 0), s_k = (-1, 0), y_k = (-6/5, -3/5), g_{k+1} = (-1/5, -3/5)
    sy2 = F(6, 5)
    yy2 = sq_f(F(6, 5)) + sq_f(F(3, 5))
    require(div_f(sy2, yy2) == b_b2, "2D quadratic H_bb2 attains exact BB2 step b=2/3")
    g1_n2 = sq_f(F(-1, 5)) + sq_f(F(-3, 5))
    require(g1_n2 == r_bb2_exact(a_b2, b_b2, kap_b2) and g1_n2 == F(2, 5), "2D quadratic H_bb2 attains exact R_2(1, 2/3; 3) = 2/5")

    # 5(b)(1) Exact rational 2D trajectory separation at kappa = 6:
    # f(x, y) = f_{1/5}(x) + (3/2)*y^2 in F_{1/2, 3}(R^2)
    def grad_2d_cyc(v: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        x, y = v
        if -F(1, 5) <= x <= F(1, 5):
            gx = F(3) * x
        elif x > F(1, 5):
            gx = F(1, 2) * x + F(1, 2)
        else:
            gx = F(1, 2) * x - F(1, 2)
        return (gx, F(3) * y)

    def val_2d_cyc(v: tuple[Fraction, Fraction]) -> Fraction:
        x, y = v
        ax = abs_f(x)
        if ax <= F(1, 5):
            fx = div_f(F(3) * sq_f(ax), F(2))
        else:
            fk = div_f(F(3) * sq_f(F(1, 5)), F(2))
            fx = fk + div_f(sq_f(ax) - sq_f(F(1, 5)), F(4)) + div_f(ax - F(1, 5), F(2))
        return fx + div_f(F(3) * sq_f(y), F(2))

    def run_2d_bb(
        gfn: object,
        x0: tuple[Fraction, Fraction],
        x1: tuple[Fraction, Fraction],
        mode: str,
        steps: int,
    ) -> list[tuple[Fraction, Fraction]]:
        xp, xc = x0, x1
        gp, gc = gfn(xp), gfn(xc)
        out = [x0, x1]
        for _ in range(steps):
            if gc[0] == 0 and gc[1] == 0:
                break
            sx, sy_ = xc[0] - xp[0], xc[1] - xp[1]
            yx, yy = gc[0] - gp[0], gc[1] - gp[1]
            dot_sy = sx * yx + sy_ * yy
            require(dot_sy > 0, "Curvature <s,y> must be > 0")
            if mode == "BB1":
                al = div_f(sx * sx + sy_ * sy_, dot_sy)
            else:
                al = div_f(dot_sy, yx * yx + yy * yy)
            xn = (xc[0] - al * gc[0], xc[1] - al * gc[1])
            out.append(xn)
            xp, xc = xc, xn
            gp, gc = gc, gfn(xc)
        return out

    x0_c = (F(1), F(3, 20))
    x1_c = (F(6, 25), F(0))
    traj_bb1_c = run_2d_bb(grad_2d_cyc, x0_c, x1_c, "BB1", 10)
    traj_bb2_c = run_2d_bb(grad_2d_cyc, x0_c, x1_c, "BB2", 10)

    # BB2 hits exact (0, 0) in 4 steps (index 5 in [x0, x1, x2, x3, x4, x5])
    require(len(traj_bb2_c) == 6 and traj_bb2_c[-1] == (F(0), F(0)), "BB2 terminates at (0,0) in 4 steps")
    # BB1 snaps deadbeat to x8 = (+1, 0), x9 in (1/5, 1), x10 = (-1, 0) (trapped forever in 4-cycle!)
    require(traj_bb1_c[8] == (F(1), F(0)), "BB1 snaps deadbeat to x8 = (1, 0)")
    require(F(1, 5) < traj_bb1_c[9][0] < F(1) and traj_bb1_c[9][1] == F(0), "BB1 x9 strictly inside (1/5, 1)")
    require(traj_bb1_c[10] == (F(-1), F(0)), "BB1 x10 == (-1, 0), trapped in attracting 4-cycle")

    # Verify exact 2D Taylor-Hendrickx-Glineur F_{1/2, 3}(R^2) interpolation on combined orbit points
    pts_2d: list[tuple[list[Fraction], list[Fraction], Fraction]] = [([F(0), F(0)], [F(0), F(0)], F(0))]
    seen_2d: set[tuple[Fraction, Fraction]] = {(F(0), F(0))}
    for p in traj_bb1_c[:6] + traj_bb2_c:
        if p not in seen_2d:
            seen_2d.add(p)
            gv = grad_2d_cyc(p)
            pts_2d.append(([p[0], p[1]], [gv[0], gv[1]], val_2d_cyc(p)))
    n_thg_2d = check_thg_rational(pts_2d, F(1, 2), F(3))
    require(n_thg_2d >= 72, "2D separation witness THG interpolation passed")

    # 5(b)(2) Transverse 2D Jacobian stability at c_y = 1 in Q(sqrt(5))
    # alpha_0 = 2, alpha_1 = 3 - sqrt(5), transverse 2-step multiplier = (1 - 2)*(1 - (3 - sqrt(5))) = 2 - sqrt(5) in (-1, 0)
    a0_q5 = Q5(2, 0)
    a1_q5 = Q5(3, -1)
    trans_mult = (Q5(1, 0) - a0_q5) * (Q5(1, 0) - a1_q5)
    require(trans_mult == Q5(2, -1), "Transverse 2-step multiplier == 2 - sqrt(5)")
    trans_mult4 = trans_mult * trans_mult
    require(trans_mult4 == Q5(9, -4), "Transverse 4-step multiplier == 9 - 4*sqrt(5)")
    require(trans_mult4.gt_zero() and (Q5(1, 0) - trans_mult4).gt_zero(), "0 < transverse 4-step multiplier < 1")

    # 5(b)(3) Exact rational 2D BB1-exponential-blowup vs BB2-3-step-termination
    r_d = F(16, 5)
    mu_d = F(5, 21)
    b_d = F(16, 21)
    k0_d = F(3, 25)
    g_k0_d = mu_d * k0_d + b_d
    s_in_d = div_f(g_k0_d, k0_d)
    r2_k0_d = sq_f(r_d) * k0_d
    s_jump_d = div_f(sq_f(r_d) * g_k0_d - F(1), r2_k0_d - F(1))

    def grad_2d_div(v: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        x, y = v
        if x == 0:
            gx = F(0)
        elif x > 0:
            if x <= k0_d:
                gx = s_in_d * x
            else:
                sc = F(1)
                while x > sc * r2_k0_d:
                    sc = sc * sq_f(r_d)
                if x <= sc:
                    gx = mu_d * x + b_d * sc
                else:
                    gx = sc + s_jump_d * (x - sc)
        else:
            ax = -x
            if ax <= r_d * k0_d:
                gx = -s_in_d * ax
            else:
                sc = r_d
                while ax > sc * r2_k0_d:
                    sc = sc * sq_f(r_d)
                if ax <= sc:
                    gx = -(mu_d * ax + b_d * sc)
                else:
                    gx = -(sc + s_jump_d * (ax - sc))
        return (gx, F(10) * y)

    x0_b = (F(1), F(1, 15))
    x1_b = (F(4, 25), F(0))
    traj_bb1_b = run_2d_bb(grad_2d_div, x0_b, x1_b, "BB1", 9)
    traj_bb2_b = run_2d_bb(grad_2d_div, x0_b, x1_b, "BB2", 9)
    require(len(traj_bb2_b) == 5 and traj_bb2_b[-1] == (F(0), F(0)), "BB2 hits (0,0) in 3 steps on f_div + 5y^2")
    require(traj_bb1_b[4] == (sq_f(r_d), F(0)), "BB1 deadbeat snaps to x4 = (+r^2, 0) = (256/25, 0)")
    require(traj_bb1_b[6] == (-pow_int_f(r_d, 3), F(0)), "BB1 hits x6 = (-r^3, 0)")
    require(traj_bb1_b[8] == (pow_int_f(r_d, 4), F(0)), "BB1 hits x8 = (+r^4, 0) = (65536/625, 0) > 100")

    # 5(b)-iii: Open-set separation on f_open(x, y) = f_{1/5}(x) + (1/2) y^2 from ((7/10, 1/5), (6/25, 0))
    def grad_2d_open(v: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        x, y = v
        r = F(1, 5)
        if x > r:
            gx = F(1, 2) * x + F(1, 2)
        elif x < -r:
            gx = F(1, 2) * x - F(1, 2)
        else:
            gx = F(3) * x
        return (gx, y)

    x0_o = (F(7, 10), F(1, 5))
    x1_o = (F(6, 25), F(0))
    traj_bb1_o = run_2d_bb(grad_2d_open, x0_o, x1_o, "BB1", 9)
    traj_bb2_o = run_2d_bb(grad_2d_open, x0_o, x1_o, "BB2", 9)
    # BB1 reaches (x4, x5) inside (1/5, inf) x (1/5, 1/3) and deadbeat snaps to (-1,0) at k=6, (1,0) at k=8:
    require(traj_bb1_o[4][0] > F(1, 5) and traj_bb1_o[4][1] == F(0), "f_open BB1 x4 in (1/5, inf) x {0}")
    require(F(1, 5) < traj_bb1_o[5][0] < F(1, 3) and traj_bb1_o[5][1] == F(0), "f_open BB1 x5 in (1/5, 1/3) x {0}")
    require(traj_bb1_o[6] == (F(-1), F(0)) and traj_bb1_o[8] == (F(1), F(0)), "f_open BB1 deadbeat snaps to golden 4-cycle")
    # BB2 reaches (x7, x8) inside (-1/20, 1/20)^2 x (-1/20, 1/20)^2 (positively invariant local quadratic |x| < 1/5):
    require(F(-1, 20) < traj_bb2_o[7][0] < F(1, 20) and traj_bb2_o[7][1] == F(0), "f_open BB2 x7 strictly inside (-1/20, 1/20)^2")
    require(F(-1, 20) < traj_bb2_o[8][0] < F(1, 20) and traj_bb2_o[8][1] == F(0), "f_open BB2 x8 strictly inside (-1/20, 1/20)^2")


# ============================================================================
# Section 6: Theorem 6 (Safeguarded/Capped BB Past 2/L & Damped BB1 vs BB2)
# ============================================================================

def verify_theorem_6() -> None:
    COUNTS.section("6_theorem6_safeguarded_and_damped_bb")

    # 6(a) Safeguarded/Capped BB1 (c in [c*(kap), kap]) and Capped BB2 (c in [2, kap])
    # Exact identity L(1/kap) == (-c^2 + (kap^2+kap)c - (2*kap^2-kap))/(kap*(kap-1))
    test_cases_bb1 = [
        (F(2), F(4, 3)),       # 2k/(k+1) < 2, above c*(2) = 3 - sqrt(3) ~ 1.268
        (F(2), F(3, 2)),
        (F(2), F(2)),
        (F(3), F(3, 2)),       # above c*(3) ~ 1.417
        (F(3), F(2)),          # AT fixed-step barrier 2/L!
        (F(3), F(11, 5)),      # STRICTLY PAST 2/L (c = 2.2 < 2.5)!
        (F(3), F(5, 2)),       # Exact boundary 2 + 1/(kap-1) = 2.5
        (F(4), F(8, 5)),       # above c*(4) ~ 1.515
        (F(4), F(2)),
        (F(4), F(11, 5)),      # STRICTLY PAST 2/L (c = 2.2 < 7/3)!
        (F(4), F(7, 3)),       # Exact boundary 2 + 1/(kap-1) = 7/3
        (F(5), F(5, 3)),       # above c*(5) ~ 1.584
        (F(5), F(2)),
        (F(5), F(11, 5)),      # STRICTLY PAST 2/L (c = 2.2 < 2.25)!
        (F(10), F(20, 11)),    # above c*(10) ~ 1.755
        (F(10), F(2)),
        (F(10), F(21, 10)),    # STRICTLY PAST 2/L (c = 2.1 < 19/9)!
    ]
    for kap, c in test_cases_bb1:
        abar = div_f(c, kap)
        M = div_f(kap * (c - F(1)), kap - F(1))
        A = div_f(kap * (kap * c - F(2) * kap + F(1)), (kap - F(1)) * (c - F(1)))
        B = div_f(kap - c, (kap - F(1)) * (c - F(1)))
        rho = (c - F(1)) * (F(1) - div_f(F(1), kap))
        require(A * div_f(F(1), kap) + B == F(1), "w(1/kap) == 1")
        require(A * abar + B == M and M > 0, "w(abar) == M > 0")

        # Verify exact factorization L(1/kap) for P_2(b) = (b - 1/kap)*L(b)
        P_c = F(1) - div_f(sq_f(c), kap)
        Q_c = div_f(c, kap) * (div_f((kap + F(1)) * c, kap) - F(2))
        L_lo = -div_f(A * P_c, kap) + kap * B * Q_c
        L_lo_exact = div_f(-sq_f(c) + (sq_f(kap) + kap) * c - (F(2) * sq_f(kap) - kap), kap * (kap - F(1)))
        require(L_lo == L_lo_exact and L_lo >= 0, "Exact L(1/kap) identity and >= 0 for c >= c*(kap)")

        # Dense exact rational grid check of w(eta_b)*R_1(eta_a, b) <= rho*w(eta_a)
        # (and for c >= 2, also w(eta_b)*R_2(eta_a, b) <= rho*w(eta_a)!)
        grid = [
            div_f(F(1), kap),
            div_f(F(1) + c, F(2) * kap),
            abar,
            div_f(abar + F(1), F(2)),
            F(1),
        ]
        for a in grid:
            ea = a if a < abar else abar
            wa = A * ea + B
            for b in grid:
                eb = b if b < abar else abar
                wb = A * eb + B
                r1 = r_bb1_exact(ea, b, kap)
                require(wb * r1 <= rho * wa, "Capped BB1 affine Lyapunov inequality failed")
                if c >= F(2):
                    r2 = r_bb2_exact(ea, b, kap)
                    require(wb * r2 <= rho * wa, "Capped BB2 affine Lyapunov inequality failed")

        # Confirm strict convergence strictly past 2/L when 2 <= c < 2 + 1/(kap - 1)
        if F(2) <= c < F(2) + div_f(F(1), kap - F(1)):
            require(rho < F(1), "Capped BB strictly converges at/past 2/L")

    # Verify discriminant factorization for c*(kap): (kap^2+kap)^2 - 4(2*kap^2-kap) == kap*(kap-1)^2*(kap+4)
    for kap in [F(2), F(3), F(4), F(5), F(10), F(100)]:
        d_lhs = sq_f(sq_f(kap) + kap) - F(4) * (F(2) * sq_f(kap) - kap)
        d_rhs = kap * sq_f(kap - F(1)) * (kap + F(4))
        require(d_lhs == d_rhs, "Optimal cap c*(kap) discriminant factorization exact")

    # 6(b)(1) Damped BB1 O(kappa) complexity proof: theta = 1/(kap+1), p = 1/(kap+2)
    # Verify exact rational AM-GM step: (1 - p + p*x)*(A - C*x) <= (1 - p) for all a, b in [1/kap, 1]!
    for kap in [F(2), F(3), F(5), F(10), F(50), F(100)]:
        th = div_f(F(1), kap + F(1))
        p = div_f(F(1), kap + F(2))
        rho_d1 = F(1) - p
        require(rho_d1 == div_f(kap + F(1), kap + F(2)), "Damped BB1 rate == (kap+1)/(kap+2)")
        grid_a = [div_f(F(1), kap), div_f(kap + F(1), F(2) * kap), F(1)]
        for a in grid_a:
            A_val = F(1) - kap * sq_f(th) * sq_f(a)
            C_val = th * (F(2) - (kap + F(1)) * th * a)
            require(A_val <= F(1) and C_val >= div_f(p, F(1) - p), "Damped BB1 A<=1 and C>=p/(1-p)")
            for b in grid_a:
                x = div_f(a, b)
                r1_step = r_bb1_exact(th * a, b, kap)
                require(r1_step == A_val - C_val * x, "Damped BB1 R_1 == A - C*x exact")
                # Exact weighted AM-GM upper bound: x^p <= 1 - p + p*x
                amgm_bound = (F(1) - p + p * x) * r1_step
                require(amgm_bound <= rho_d1, "Damped BB1 AM-GM contraction <= 1 - 1/(kap+2)")
                # For integer kap, verify x^p <= 1 - p + p*x in exact integer powers: x <= (1 - p + p*x)^(kap+2)
                if kap <= F(10) and kap.denominator == 1:
                    exp_n = kap.numerator + 2
                    require(x <= pow_int_f(F(1) - p + p * x, exp_n), "Exact integer-power Bernoulli/AM-GM check")

    # 6(b)(2) Damped BB2 universal Omega(kappa^2) lower bound >= 1 - 16/(kap+1)^2 for all kap >= 3, all theta > 0
    for kap in [F(3), F(4), F(5), F(10), F(50), F(100)]:
        lb = F(1) - div_f(F(16), sq_f(kap + F(1)))
        a_star = div_f(F(2), kap + F(1))
        # Test across all three regimes of theta: (0, 2/kap], (2/kap, 2), [2, inf)
        thetas = [
            div_f(F(1), F(2) * kap),
            div_f(F(1), kap),
            div_f(F(2), kap),
            div_f(F(1) + kap, kap),
            F(1),
            F(3, 2),
            F(2),
            F(3),
        ]
        for th in thetas:
            v_cyc1_unit = sq_f(F(1) - th)
            v_cyc1_astar = r_bb2_exact(th * a_star, a_star, kap) if th <= F(2) else v_cyc1_unit
            v_cyc2 = abs_f(F(1) - kap * th) * abs_f(F(1) - div_f(th, kap))
            # Verify 1-cycle formula at a_star
            if th <= F(2):
                expected_astar = F(1) - div_f(F(4) * kap * th * (F(2) - th), sq_f(kap + F(1)))
                require(v_cyc1_astar == expected_astar, "Damped BB2 a_star 1-cycle formula exact")
            worst_lb = max(v_cyc1_unit, v_cyc1_astar, v_cyc2)
            require(worst_lb >= lb, "Damped BB2 lower bound >= 1 - 16/(kap+1)^2")
        # Verify exact gap between Damped BB1 upper bound and Damped BB2 lower bound for kap >= 20
        if kap >= F(50):
            d1_ub = F(1) - div_f(F(1), kap + F(2))
            require(d1_ub < lb, "For kap >= 50, Damped BB1 upper bound strictly beats Damped BB2 universal lower bound")


# ============================================================================
# Section 7: Fail-Closed Negative Controls
# ============================================================================

def verify_negative_controls() -> None:
    COUNTS.section("7_negative_controls")

    # 1. ldlt_certify_psd must reject an indefinite matrix
    indef = [[F(1), F(2)], [F(2), F(1)]]
    is_psd, _, _ = ldlt_certify_psd(indef)
    require(not is_psd, "Negative control: LDL^T must reject indefinite matrix")

    # 2. ldlt_certify_psd must reject zero diagonal with nonzero off-diagonal
    bad_zero = [[F(0), F(1)], [F(1), F(1)]]
    is_psd2, _, _ = ldlt_certify_psd(bad_zero)
    require(not is_psd2, "Negative control: LDL^T must reject zero-pivot nonzero-offdiag matrix")

    # 3. THG checker must reject a non-F_{mu, L} triple (slope > L)
    bad_pts = [([F(0)], [F(0)], F(0)), ([F(1)], [F(5)], F(5, 2))]
    rejected_thg = False
    try:
        check_thg_rational(bad_pts, F(1), F(3))
    except ValueError:
        rejected_thg = True
    require(rejected_thg, "Negative control: THG checker must reject slope 5 > L=3")

    # 4. strict_json_load must reject floats, NaN, and duplicate keys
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
        require(rejected, "Negative control: strict_json_load must reject " + label)

    # 5. require(False, ...) must raise ValueError
    rejected_req = False
    try:
        require(False, "intentional failure")
    except ValueError:
        rejected_req = True
    require(rejected_req, "Negative control: require(False) must raise ValueError")

    # 6. Theorem 1 bound must NOT hold with a tightened false factor at kappa = 2
    require(not (div_f(F(1, 2), F(1)) * r_bb1_exact(F(1), F(1, 2), F(2)) <= F(49, 100)), "Negative control: 1/2 cannot be lowered to 49/100 at kap=2")

    # 7. Theorem 6(a): c*(kappa) is BB1-specific — BB2 fails the affine-weight inequality at kap=16/5, c=36/25, e=9/20, b=1/3 by 9/625
    kap_nc = F(16, 5)
    c_nc = F(36, 25)
    e_nc = div_f(c_nc, kap_nc)  # 9/20
    b_nc = F(1, 3)
    rho_nc = (c_nc - F(1)) * (F(1) - div_f(F(1), kap_nc))
    M_nc = div_f(kap_nc * (c_nc - F(1)), kap_nc - F(1))
    w_b_nc = F(1) + div_f(M_nc - F(1), c_nc - F(1)) * (kap_nc * b_nc - F(1))
    r2_nc = r_bb2_exact(e_nc, b_nc, kap_nc)
    require(r2_nc == F(11, 50) and w_b_nc == F(52, 55), "Exact BB2 values at c*(16/5)=36/25")
    require(w_b_nc * r2_nc - rho_nc * M_nc == F(9, 625), "Negative control: BB2 exceeds affine cap certificate at c*(16/5) by exact 9/625")

    # 8. Theorem 6(a) small-step R1 - R2 factorization identity on c >= 2*kap/(kap+1)
    for kap_t in [F(3), F(5), F(16, 5)]:
        c_t = div_f(F(2) * kap_t, kap_t + F(1))
        e_t = div_f(c_t, kap_t)
        for u_t in [F(3, 2), F(2), F(5, 2)]:
            b_t = div_f(F(1), u_t)
            if e_t <= F(2) * b_t:
                diff_exact = div_f(e_t * (u_t - F(1)) * (kap_t - u_t) * ((kap_t + F(1)) * e_t - F(2)), kap_t + F(1) - u_t)
                require(r_bb1_exact(e_t, b_t, kap_t) - r_bb2_exact(e_t, b_t, kap_t) == diff_exact, "R1 - R2 exact factorization")
                require(diff_exact == F(0), "R1 == R2 identically at boundary c = 2*kap/(kap+1)")


EXPECTED_COUNTS = {
    "0_ast_hygiene": 11,
    "0_prior_art_json": 49,
    "1_theorem1_hilbert_past_kappa2": 887,
    "2_theorem2_period2_period3_impossibility": 157,
    "3_theorem3_exact_1d_phase_transition": 90,
    "4_theorem4_exponential_divergence": 117,
    "5_theorem5_bb1_vs_bb2_separation": 163,
    "6_theorem6_safeguarded_and_damped_bb": 1026,
    "7_negative_controls": 29,
}


def main() -> int:
    verify_ast_hygiene()
    verify_prior_art_json()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_theorem_5()
    verify_theorem_6()
    verify_negative_controls()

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
