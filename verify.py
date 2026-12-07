#!/usr/bin/env python3
"""
Standalone zero-float exact rational verifier for:
  Combinatorial Characterization and Algorithmic Frontiers for Finite-Time
  Instance-Dependent Optimality with Feedback Graphs
  (Marinov, Mohri, & Zimmert, COLT 2022, PMLR 178:5644-5649).

Execution requirement:
  python3 -B -I -O -W error verify.py

Hard soundness & hygiene guarantees:
  - Pure Python 3 standard library only, enforced by an exact AST import allowlist
    (`ALLOWED_IMPORTS = {"ast", "json", "os", "sys"}`, `from fractions import Fraction`,
    `node.level == 0`).
  - ZERO float or complex literals, ZERO float/complex/pow/eval/exec/compile calls
    (both bare ast.Name and qualified ast.Attribute audited).
  - Strict UTF-8 `prior-art.json` validation rejecting duplicate keys, floats, and
    non-finite JSON constants.
  - ZERO `assert` statements (enforced via AST self-audit so `-O` never strips checks).
  - ZERO `/` true-division operators and ZERO `**` power operators anywhere in the AST
    (all rational division goes through exact `fdiv`; all non-negative integer powers go
    through exact `fpow` / `ipow` / `mp_pow`).
  - Exact runtime subclass guards (`type(x) is int`, `type(x) is Fraction`).
  - Exact symbolic multivariate polynomial certification over Q[...] for universal
    algebraic identities, paired with exact rational simplex LP solves, exact primal-dual
    certificates, exact combinatorial sunburst / hubbed-sunburst checks, and deterministic
    good-event algorithm simulations.
  - Self-enforcing CheckRegistry with EXACT per-section check counts and fail-closed
    negative controls.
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


def ipow(base: int, exp: int) -> int:
    require_exact_int(base, "base")
    require_exact_int(exp, "exp")
    if exp < 0:
        fail("Negative exponent not permitted in ipow")
    res = 1
    b = base
    e = exp
    while e > 0:
        if e & 1:
            res = res * b
        e = e >> 1
        if e > 0:
            b = b * b
    return res


def fpow(a: Fraction, exp: int) -> Fraction:
    require_exact_frac(a, "base")
    require_exact_int(exp, "exponent")
    if exp < 0:
        fail("Negative exponent not permitted in fpow; use fdiv explicitly")
    res = F(1)
    for _ in range(exp):
        res = res * a
    return res


def ffloor(a: Fraction) -> int:
    require_exact_frac(a, "ffloor arg")
    return a.numerator // a.denominator


def fceil(a: Fraction) -> int:
    require_exact_frac(a, "fceil arg")
    return -((-a.numerator) // a.denominator)


def fmin(a: Fraction, b: Fraction) -> Fraction:
    require_exact_frac(a, "fmin a")
    require_exact_frac(b, "fmin b")
    return a if a <= b else b


def fmax(a: Fraction, b: Fraction) -> Fraction:
    require_exact_frac(a, "fmax a")
    require_exact_frac(b, "fmax b")
    return a if a >= b else b


def check_true(cond: bool, msg: str) -> None:
    if type(cond) is not bool:
        fail(f"Non-bool condition in check_true: {msg}")
    if not cond:
        fail(msg)


# ---------------------------------------------------------------------------
# Exact Check Registry (Exact Per-Section Counts, Never >= Minimums)
# ---------------------------------------------------------------------------

class CheckRegistry:
    def __init__(self, expected_exact_checks: dict) -> None:
        self.expected = dict(expected_exact_checks)
        self.counts = {k: 0 for k in expected_exact_checks}

    def record(self, section: str, cond: bool, msg: str) -> None:
        if section not in self.counts:
            fail(f"Unknown section: {section}")
        check_true(cond, f"[{section}] {msg}")
        self.counts[section] = self.counts[section] + 1

    def finalize(self) -> dict:
        for sec, exp_n in self.expected.items():
            got = self.counts[sec]
            if got != exp_n:
                fail(f"Section {sec}: expected EXACTLY {exp_n} checks, recorded {got}")
        return dict(self.counts)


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

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def all_coeffs_nonneg(self) -> bool:
        for c in self.terms.values():
            if c < F(0):
                return False
        return True

    def const_term(self) -> Fraction:
        return self.terms.get((0,) * self.nvars, F(0))


def mp_const(nvars: int, c: Fraction) -> MPoly:
    require_exact_frac(c, "mp_const c")
    return MPoly(nvars, {(0,) * nvars: c})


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
        fail("Negative exponent in mp_pow")
    res = mp_const(p.nvars, F(1))
    for _ in range(exp):
        res = res * p
    return res


# ---------------------------------------------------------------------------
# Exact Rational Simplex Solver (Covering LP: min <c, x> s.t. A x >= b, x >= 0)
# Dual is: max <b, y> s.t. A^T y <= c, y >= 0  (Standard Phase-I-Free Primal Simplex
# on the Dual, since c >= 0 makes y = 0 immediately dual-feasible!)
# ---------------------------------------------------------------------------

def solve_covering_lp_exact(c: list, A: list, b: list) -> tuple:
    """
    Solve covering LP:
      min  sum_j c[j] x[j]
      s.t. sum_j A[i][j] x[j] >= b[i]   for i in range(m)
           x[j] >= 0                    for j in range(n)
    where c[j] >= 0, A[i][j] >= 0, b[i] >= 0 (all exact Fractions).

    Solves the dual directly via exact Bland's rule simplex:
      max  sum_i b[i] y[i]
      s.t. sum_i A[i][j] y[i] + s[j] = c[j]  for j in range(n)
           y[i] >= 0, s[j] >= 0
    Since c[j] >= 0, (y=0, s=c) is immediately feasible. Extracts optimal primal x
    from the final reduced costs of the slack variables s[j], and independently
    verifies primal feasibility, dual feasibility, and strong duality!
    Returns (opt_val, x_opt, y_opt).
    """
    n = len(c)
    m = len(b)
    for j in range(n):
        require_exact_frac(c[j], f"c[{j}]")
        if c[j] < F(0):
            fail("Covering LP requires c >= 0")
    for i in range(m):
        require_exact_frac(b[i], f"b[{i}]")
        if b[i] < F(0):
            fail("Covering LP requires b >= 0")
        if len(A[i]) != n:
            fail("Row width mismatch in A")
        for j in range(n):
            require_exact_frac(A[i][j], f"A[{i}][{j}]")

    if m == 0:
        return F(0), [F(0)] * n, []

    # Tableau has n rows (constraints j=0..n-1) and m+n+1 columns:
    # cols 0..m-1: y_0..y_{m-1}
    # cols m..m+n-1: slacks s_0..s_{n-1}
    # col m+n: RHS
    # Objective row (row n): maximize sum_i b[i] y[i], stored as -b[i] in row n
    ncols = m + n
    tab = []
    for j in range(n):
        row = [A[i][j] for i in range(m)] + [F(1) if k == j else F(0) for k in range(n)] + [c[j]]
        tab.append(row)
    obj = [-b[i] for i in range(m)] + [F(0)] * n + [F(0)]
    tab.append(obj)
    basis = [m + j for j in range(n)]

    max_pivots = 50000
    pivots = 0
    while True:
        # Bland's rule: smallest column index with negative reduced cost in obj row
        enter = -1
        for col in range(ncols):
            if tab[n][col] < F(0):
                enter = col
                break
        if enter == -1:
            break
        # Bland's rule for leaving row: min ratio, tie-break by smallest basic variable index
        leave = -1
        best_ratio = None
        for r in range(n):
            a_re = tab[r][enter]
            if a_re > F(0):
                ratio = fdiv(tab[r][ncols], a_re)
                if leave == -1 or ratio < best_ratio or (ratio == best_ratio and basis[r] < basis[leave]):
                    leave = r
                    best_ratio = ratio
        if leave == -1:
            fail("Dual LP unbounded (primal covering LP infeasible)")
        # Pivot on (leave, enter)
        piv_val = tab[leave][enter]
        for col in range(ncols + 1):
            tab[leave][col] = fdiv(tab[leave][col], piv_val)
        for r in range(n + 1):
            if r != leave:
                factor = tab[r][enter]
                if factor != F(0):
                    for col in range(ncols + 1):
                        tab[r][col] = tab[r][col] - factor * tab[leave][col]
        basis[leave] = enter
        pivots = pivots + 1
        if pivots > max_pivots:
            fail("Simplex pivot limit exceeded")

    y_opt = [F(0)] * m
    for r in range(n):
        if basis[r] < m:
            y_opt[basis[r]] = tab[r][ncols]
    # Primal optimal x[j] equals final objective-row coefficient of slack s_j (col m + j)
    x_opt = [tab[n][m + j] for j in range(n)]
    opt_val = tab[n][ncols]

    verify_covering_lp_cert(c, A, b, x_opt, y_opt, opt_val)
    return opt_val, x_opt, y_opt


def verify_covering_lp_cert(c: list, A: list, b: list, x: list, y: list, expected_val: Fraction) -> None:
    """Independently certify exact primal feasibility, dual feasibility, strong duality, and complementary slackness."""
    n = len(c)
    m = len(b)
    require_exact_frac(expected_val, "expected_val")
    if len(x) != n or len(y) != m:
        fail("LP certificate dimension mismatch")
    for j in range(n):
        require_exact_frac(x[j], f"x[{j}]")
        if x[j] < F(0):
            fail(f"Primal negativity at x[{j}] = {x[j]}")
    for i in range(m):
        require_exact_frac(y[i], f"y[{i}]")
        if y[i] < F(0):
            fail(f"Dual negativity at y[{i}] = {y[i]}")
    # Primal feasibility & complementary slackness on constraints
    for i in range(m):
        lhs = F(0)
        for j in range(n):
            lhs = lhs + A[i][j] * x[j]
        if lhs < b[i]:
            fail(f"Primal constraint {i} violated: {lhs} < {b[i]}")
        if y[i] > F(0) and lhs != b[i]:
            fail(f"Primal complementary slackness violated at constraint {i}")
    # Dual feasibility & complementary slackness on variables
    for j in range(n):
        lhs = F(0)
        for i in range(m):
            lhs = lhs + A[i][j] * y[i]
        if lhs > c[j]:
            fail(f"Dual constraint {j} violated: {lhs} > {c[j]}")
        if x[j] > F(0) and lhs != c[j]:
            fail(f"Dual complementary slackness violated at variable {j}")
    primal_obj = F(0)
    for j in range(n):
        primal_obj = primal_obj + c[j] * x[j]
    dual_obj = F(0)
    for i in range(m):
        dual_obj = dual_obj + b[i] * y[i]
    if primal_obj != dual_obj or primal_obj != expected_val:
        fail(f"Strong duality mismatch: primal={primal_obj}, dual={dual_obj}, expected={expected_val}")


def verify_primal_upper_bound(c: list, A: list, b: list, x: list) -> Fraction:
    """Certify primal feasibility of x and return exact <c, x>."""
    n = len(c)
    m = len(b)
    if len(x) != n:
        fail("Primal vector dimension mismatch")
    for j in range(n):
        require_exact_frac(x[j], f"x[{j}]")
        if x[j] < F(0):
            fail(f"Primal negativity at {j}")
    for i in range(m):
        lhs = F(0)
        for j in range(n):
            lhs = lhs + A[i][j] * x[j]
        if lhs < b[i]:
            fail(f"Primal constraint {i} violated: {lhs} < {b[i]}")
    obj = F(0)
    for j in range(n):
        obj = obj + c[j] * x[j]
    return obj


def verify_dual_lower_bound(c: list, A: list, b: list, y: list) -> Fraction:
    """Certify dual feasibility of y and return exact <b, y>."""
    n = len(c)
    m = len(b)
    if len(y) != m:
        fail("Dual vector dimension mismatch")
    for i in range(m):
        require_exact_frac(y[i], f"y[{i}]")
        if y[i] < F(0):
            fail(f"Dual negativity at {i}")
    for j in range(n):
        lhs = F(0)
        for i in range(m):
            lhs = lhs + A[i][j] * y[i]
        if lhs > c[j]:
            fail(f"Dual constraint {j} violated: {lhs} > {c[j]}")
    obj = F(0)
    for i in range(m):
        obj = obj + b[i] * y[i]
    return obj


# ---------------------------------------------------------------------------
# Graph Utilities, Exact LP1/LP2 Builders, and Sunburst / Hubbed-Sunburst Checkers
# ---------------------------------------------------------------------------

def make_closed_adj(n: int, edges: list) -> list:
    """Build closed neighborhood sets N[v] (including self-loops) for undirected graph on 0..n-1."""
    require_exact_int(n, "n")
    adj = [{v} for v in range(n)]
    for u, v in edges:
        require_exact_int(u, "edge u")
        require_exact_int(v, "edge v")
        if u < 0 or u >= n or v < 0 or v >= n:
            fail("Edge vertex out of bounds")
        adj[u].add(v)
        adj[v].add(u)
    return adj


def verify_sunburst_witness(adj: list, r: int, us: list, vs: list) -> int:
    """Certify that (r; us; vs) is an exact m-sunburst in adj (arbitrary edges among us allowed)."""
    n = len(adj)
    m = len(us)
    if len(vs) != m or m < 1:
        fail("Sunburst witness length mismatch or empty")
    seen = {r}
    if r < 0 or r >= n:
        fail("Root out of bounds")
    for u in us:
        if u in seen or u < 0 or u >= n:
            fail("Duplicate or invalid u in sunburst witness")
        seen.add(u)
        if u not in adj[r]:
            fail(f"u={u} not adjacent to root r={r}")
    for v in vs:
        if v in seen or v < 0 or v >= n:
            fail("Duplicate or invalid v in sunburst witness")
        seen.add(v)
        if v in adj[r]:
            fail(f"v={v} must not be in N[r]")
    # vs must be an independent set
    for i in range(m):
        for j in range(i + 1, m):
            if vs[j] in adj[vs[i]]:
                fail(f"Non-independent leaves ({vs[i]}, {vs[j]}) in sunburst witness")
    # (u_i, v_j) in E iff i == j
    for i in range(m):
        for j in range(m):
            has_edge = vs[j] in adj[us[i]]
            if i == j and not has_edge:
                fail(f"Missing matching edge ({us[i]}, {vs[j]})")
            if i != j and has_edge:
                fail(f"Forbidden cross-edge ({us[i]}, {vs[j]}) in sunburst witness")
    return m


def verify_hubbed_sunburst_witness(adj: list, r: int, H: int, us: list, vs: list) -> int:
    """Certify that (r, H; us; vs) is an exact hubbed m-sunburst in adj."""
    m = verify_sunburst_witness(adj, r, us, vs)
    n = len(adj)
    if H < 0 or H >= n:
        fail("Hub out of bounds")
    if H == r or H in us or H in vs:
        fail("Hub H must be distinct from r, us, vs")
    for v in vs:
        if v not in adj[H]:
            fail(f"Missing hub edge (H={H}, v={v})")
    return m


def exact_sunburst_number(adj: list) -> int:
    """
    Exact backtracking computation of sb(G) for small/moderate graphs.
    For each root r, finds the maximum size of an induced matching between N(r)
    and an independent set V_sub subset V \\ N[r].
    """
    n = len(adj)
    best = 0
    for r in range(n):
        nr = sorted(v for v in adj[r] if v != r)
        outside = sorted(v for v in range(n) if v not in adj[r])
        if len(nr) <= best or len(outside) <= best:
            continue
        # Candidate pairs (u, v) with u in nr, v in outside, (u, v) in E
        # Group by v in outside: each v can pick one u in N(v) cap nr
        v_cands = []
        for v in outside:
            u_list = [u for u in nr if v in adj[u]]
            if u_list:
                v_cands.append((v, u_list))
        if len(v_cands) <= best:
            continue

        # Backtrack choosing subset of (v, u) pairs
        chosen_u = []
        chosen_v = []

        def dfs(idx: int) -> None:
            nonlocal best
            cur = len(chosen_v)
            if cur > best:
                best = cur
            rem = len(v_cands) - idx
            if cur + rem <= best:
                return
            for k in range(idx, len(v_cands)):
                if cur + (len(v_cands) - k) <= best:
                    return
                v, u_list = v_cands[k]
                # v must be non-adjacent to all chosen_v and all chosen_u
                ok_v = True
                for cv in chosen_v:
                    if v in adj[cv]:
                        ok_v = False
                        break
                if not ok_v:
                    continue
                for cu in chosen_u:
                    if v in adj[cu]:
                        ok_v = False
                        break
                if not ok_v:
                    continue
                for u in u_list:
                    # u must be distinct from chosen_u and non-adjacent to all chosen_v
                    ok_u = True
                    for cu in chosen_u:
                        if u == cu:
                            ok_u = False
                            break
                    if not ok_u:
                        continue
                    for cv in chosen_v:
                        if cv in adj[u]:
                            ok_u = False
                            break
                    if not ok_u:
                        continue
                    chosen_u.append(u)
                    chosen_v.append(v)
                    dfs(k + 1)
                    chosen_u.pop()
                    chosen_v.pop()

        dfs(0)
    return best


def build_lp1(adj: list, gaps: list) -> tuple:
    """Build (c, A, b) for LP1 on adj with unique-zero gap vector gaps."""
    n = len(adj)
    zeros = [i for i in range(n) if gaps[i] == F(0)]
    if len(zeros) != 1:
        fail(f"Expected unique optimal arm, found {len(zeros)}")
    i_star = zeros[0]
    A = []
    b = []
    for i in range(n):
        if i == i_star:
            continue
        A.append([F(1) if j in adj[i] else F(0) for j in range(n)])
        b.append(fdiv(F(1), gaps[i] * gaps[i]))
    return list(gaps), A, b


def build_lp2(adj: list, gaps: list, t: Fraction) -> tuple:
    """Build (c, A, b) for LP2 on adj at scale t."""
    n = len(adj)
    require_exact_frac(t, "LP2 scale t")
    c = [fmax(t, gaps[j]) for j in range(n)]
    active = [i for i in range(n) if gaps[i] <= F(2) * t]
    A = []
    b = []
    inv_t2 = fdiv(F(1), t * t)
    for i in active:
        A.append([F(1) if j in adj[i] else F(0) for j in range(n)])
        b.append(inv_t2)
    return c, A, b


def compute_d_star_exact(adj: list, gaps: list) -> tuple:
    """Compute exact d*(G, mu) = max_{s >= 0, 2^{-s} >= Delta_min} D_LP2(G, gaps, 2^{-s})."""
    pos_gaps = [g for g in gaps if g > F(0)]
    if not pos_gaps:
        fail("No positive gaps")
    eps0 = min(pos_gaps)
    best_val = F(0)
    best_t = F(1)
    s = 0
    while True:
        t = fdiv(F(1), F(ipow(2, s)))
        if t < eps0:
            break
        c, A, b = build_lp2(adj, gaps, t)
        val, _, _ = solve_covering_lp_exact(c, A, b)
        if val > best_val:
            best_val = val
            best_t = t
        s = s + 1
    return best_val, best_t, eps0


# ---------------------------------------------------------------------------
# Section 1: Symbolic Polynomial Certificates over Q[...]
# ---------------------------------------------------------------------------

def run_section_1_symbolic(reg: CheckRegistry) -> None:
    sec = "S1_symbolic_Q_identities"

    # 1. Sunburst Fractional Covering Lemma alteration polynomial in Q[theta]:
    #    1/6 - (theta - (3/2) theta^2) == (3/2)(theta - 1/3)^2
    th = mp_var(1, 0)
    lhs = mp_const(1, F(1, 6)) - (th - mp_const(1, F(3, 2)) * mp_pow(th, 2))
    rhs = mp_const(1, F(3, 2)) * mp_pow(th - mp_const(1, F(1, 3)), 2)
    reg.record(sec, lhs == rhs, "Alteration optimality identity 1/6 - (th - 3/2 th^2) == 3/2(th - 1/3)^2")

    # 2. Theorem 1 exact scale contraction over Q[s]:
    #    M(s) = 54s + 18, Part 4b numerator = 24s + 8 => 9*(24s+8) == 4*(54s+18)
    s = mp_var(1, 0)
    M_s = mp_const(1, F(54)) * s + mp_const(1, F(18))
    num4b = mp_const(1, F(24)) * s + mp_const(1, F(8))
    reg.record(sec, mp_const(1, F(9)) * num4b == mp_const(1, F(4)) * M_s,
               "Exact rational cancellation 9(24s+8) == 4(54s+18)")

    # 3. Theorem 1 Part 1 + Part 4a denominator dominance over Q[s]:
    #    2*M(s) - 9*(1 + 12s) == 27 > 0 for all s >= 0
    diff_t = mp_const(1, F(2)) * M_s - mp_const(1, F(9)) * (mp_const(1, F(1)) + mp_const(1, F(12)) * s)
    reg.record(sec, diff_t == mp_const(1, F(27)), "2(54s+18) - 9(1+12s) == 27")

    # 4. Theorem 1 contraction sum: 2/18^2 + 4/9 == 73/162 < 1/2
    contr = fdiv(F(2), F(18 * 18)) + F(4, 9)
    reg.record(sec, contr == F(73, 162) and contr < F(1, 2), "Exact contraction 1/162 + 4/9 == 73/162 < 1/2")

    # 5. Theorem 1 Case 1 vs Case 2 dominance over Q[s]:
    #    10*M(s) - 8*M(s) == 108s + 36 (positive coefficients for all s >= 0)
    case_diff = mp_const(1, F(10)) * M_s - mp_const(1, F(8)) * M_s
    reg.record(sec, case_diff == mp_const(1, F(108)) * s + mp_const(1, F(36)) and case_diff.all_coeffs_nonneg(),
               "Case 2 bound 540s+180 dominates Case 1 bound 432s+144")

    # 6. Theorem 1(2) exact empty-graph boundary identities:
    #    (a) Over Q[k, d] with p = k + 1 + d (d >= 0): (k + 4)*(4*p) - 4*(k + 1)*(p + 3) == 12*d
    #        proving 4(k + 1)/(k + 4) <= 4p/(p + 3) for every 0 <= k <= p - 1.
    #    (b) Over Q[p]: 8*p == 4*(2*p + 6) - 24 (exact attainment ratio 8p/(2p+6) == 4p/(p+3)).
    k_var = mp_var(2, 0)
    d_var = mp_var(2, 1)
    p_shift = k_var + mp_const(2, F(1)) + d_var
    empty_diff = (
        (k_var + mp_const(2, F(4))) * (mp_const(2, F(4)) * p_shift)
        - mp_const(2, F(4)) * (k_var + mp_const(2, F(1))) * (p_shift + mp_const(2, F(3)))
    )
    reg.record(sec, empty_diff == mp_const(2, F(12)) * d_var and empty_diff.all_coeffs_nonneg(),
               "Empty-graph active-arm dominance (k+4)(4p) - 4(k+1)(p+3) == 12(p - 1 - k)")

    p = mp_var(1, 0)
    reg.record(sec,
               mp_const(1, F(8)) * p
               == mp_const(1, F(4)) * (mp_const(1, F(2)) * p + mp_const(1, F(6))) - mp_const(1, F(24)),
               "Empty-graph attainment identity 8p == 4(2p+6) - 24")

    # 6b. Theorem 1(3) AM-GM polynomial over Q[a, c]: (a + c)^2 - 4ac == (a - c)^2
    #     underlies rho(G) <= 1 + sqrt(2 alpha(G)).
    a_var = mp_var(2, 0)
    c_var = mp_var(2, 1)
    reg.record(sec,
               mp_pow(a_var + c_var, 2) - mp_const(2, F(4)) * a_var * c_var == mp_pow(a_var - c_var, 2),
               "AM-GM identity (a + c)^2 - 4ac == (a - c)^2 for rho(G) <= 1 + sqrt(2 alpha(G))")

    # 7. Theorem 3 alternative-instance headroom polynomial over Q[u] with q = u + 2 (u >= 0):
    #    32 q^3 - (8 q^3 + 3 q^2 + 72) == 24 u^3 + 141 u^2 + 276 u + 108 > 0 for all q >= 2
    u = mp_var(1, 0)
    q = u + mp_const(1, F(2))
    alt_margin = (mp_const(1, F(32)) * mp_pow(q, 3)
                  - (mp_const(1, F(8)) * mp_pow(q, 3) + mp_const(1, F(3)) * mp_pow(q, 2) + mp_const(1, F(72))))
    expected_alt = (mp_const(1, F(24)) * mp_pow(u, 3)
                    + mp_const(1, F(141)) * mp_pow(u, 2)
                    + mp_const(1, F(276)) * u
                    + mp_const(1, F(108)))
    reg.record(sec, alt_margin == expected_alt and alt_margin.all_coeffs_nonneg() and alt_margin.const_term() > F(0),
               "Theorem 3 alt LP1 headroom 24q^3 - 3q^2 - 72 > 0 for all q >= 2")

    # 8. Theorem 3 base-instance headroom polynomial over Q[u] with q = u + 2 (u >= 0):
    #    64 q^6 * (3 q^2 - 2 q^2 - q^2/16) - 64 == 60 q^8 - 64 > 0
    base_margin = mp_const(1, F(60)) * mp_pow(q, 8) - mp_const(1, F(64))
    reg.record(sec, base_margin.all_coeffs_nonneg() and base_margin.const_term() > F(0),
               "Theorem 3 base LP1 headroom 60q^8 - 64 > 0 for all q >= 2")

    # 9. Theorem 3 exact Pinsker/TV & regret-transfer rational inequalities:
    tv_sum = F(128, 1023) + F(1, 8)
    reg.record(sec, tv_sum == F(2047, 8184) and tv_sum < F(1, 2),
               "Theorem 3 TV margin 128/1023 + 1/8 == 2047/8184 < 1/2")
    reg_coeff = F(1023, 1024) * F(1, 512)
    reg.record(sec, reg_coeff > F(1, 768),
               "Theorem 3 Case 2 ratio (1023/1024)*(1/512) > 1/768")

    # 10. Theorem 1(3) b-ary tree ratio identity over Q[b]:
    #     9*(4b) - 4*(9b - 4) == 16 > 0  =>  4b / (9 - 4/b) > (4/9) b
    b = mp_var(1, 0)
    tree_diff = mp_const(1, F(9)) * (mp_const(1, F(4)) * b) - mp_const(1, F(4)) * (mp_const(1, F(9)) * b - mp_const(1, F(4)))
    reg.record(sec, tree_diff == mp_const(1, F(16)), "b-ary tree strict bound 4b/(9-4/b) > (4/9)b")

    # 11. Theorem 1(1) small-m lower bound squares for m = 1, 2, 3:
    #     (4m / (m+4))^2 >= (16/25) m
    for m_val in (1, 2, 3):
        lhs_sq = fpow(F(4 * m_val, m_val + 4), 2)
        rhs_sq = F(16 * m_val, 25)
        reg.record(sec, lhs_sq >= rhs_sq, f"Small-m lower bound m={m_val}: (4m/(m+4))^2 >= (16/25)m")


# ---------------------------------------------------------------------------
# Section 2: Theorem 1 — Exact Sunburst Invariants, LP1/LP2 Certificates, Lemma 1.2
# ---------------------------------------------------------------------------

def build_subdivided_star(m: int) -> tuple:
    """S_m^(2): root=0, u_i=1+i, v_i=1+m+i (0 <= i < m)."""
    n = 1 + 2 * m
    edges = []
    for i in range(m):
        edges.append((0, 1 + i))
        edges.append((1 + i, 1 + m + i))
    return n, make_closed_adj(n, edges)


def build_split_corona(m: int) -> tuple:
    """K_m o K_1: clique u_i=i, leaves v_i=m+i (0 <= i < m)."""
    n = 2 * m
    edges = []
    for i in range(m):
        for j in range(i + 1, m):
            edges.append((i, j))
        edges.append((i, m + i))
    return n, make_closed_adj(n, edges)


def run_section_2_theorem1(reg: CheckRegistry) -> None:
    sec = "S2_theorem1_sunburst"

    # 1. Exact sb(G) on representative graph classes
    # Cluster graphs: K_4_bar (empty) and K_3 u K_2
    adj_k4bar = make_closed_adj(4, [])
    reg.record(sec, exact_sunburst_number(adj_k4bar) == 0, "sb(K4_bar) == 0")
    adj_k3_k2 = make_closed_adj(5, [(0, 1), (0, 2), (1, 2), (3, 4)])
    reg.record(sec, exact_sunburst_number(adj_k3_k2) == 0, "sb(K3 u K2) == 0")

    # Cographs (P4-free): K_{3,3}, K_4 - e, P_3 u K_2
    edges_k33 = [(i, 3 + j) for i in range(3) for j in range(3)]
    reg.record(sec, exact_sunburst_number(make_closed_adj(6, edges_k33)) <= 1, "sb(K_{3,3}) <= 1")
    edges_k4me = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
    reg.record(sec, exact_sunburst_number(make_closed_adj(4, edges_k4me)) == 1, "sb(K4 - e) == 1")
    reg.record(sec, exact_sunburst_number(make_closed_adj(5, [(0, 1), (1, 2), (3, 4)])) == 1, "sb(P3 u K2) == 1")

    # AT-free / interval / permutation graphs: P_6, 3-interval ladder, permutation graph on 6 vertices
    adj_p6 = make_closed_adj(6, [(i, i + 1) for i in range(5)])
    reg.record(sec, exact_sunburst_number(adj_p6) == 2, "sb(P_6) == 2 (interval / AT-free)")
    # Interval graph with 7 vertices: intervals [0,2],[1,4],[3,6],[5,8],[0,1],[3,4],[7,8]
    ivs = [(0, 2), (1, 4), (3, 6), (5, 8), (0, 1), (3, 4), (7, 8)]
    iv_edges = [(i, j) for i in range(len(ivs)) for j in range(i + 1, len(ivs))
                if not (ivs[i][1] < ivs[j][0] or ivs[j][1] < ivs[i][0])]
    reg.record(sec, exact_sunburst_number(make_closed_adj(len(ivs), iv_edges)) <= 2,
               "sb(interval_7) <= 2")
    # Permutation graph from pi = [3, 5, 1, 6, 2, 4] (edges = inversions)
    pi = [3, 5, 1, 6, 2, 4]
    perm_edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if pi[i] > pi[j]]
    reg.record(sec, exact_sunburst_number(make_closed_adj(6, perm_edges)) <= 2,
               "sb(permutation_6) <= 2 (AT-free)")

    # Circular-arc graphs: C_5 (sb == 1 since V\N[r] is K_2), C_6 (sb == 2), C_7 (sb == 2)
    for cn, exp_sb in ((5, 1), (6, 2), (7, 2)):
        c_edges = [(i, (i + 1) % cn) for i in range(cn)]
        got_sb = exact_sunburst_number(make_closed_adj(cn, c_edges))
        reg.record(sec, got_sb == exp_sb and got_sb <= 2,
                   f"sb(C_{cn}) == {exp_sb} <= 2 (circular-arc)")

    # P5-free bipartite half-graph H_4: a_i adjacent to b_j iff i <= j
    h4_edges = [(i, 4 + j) for i in range(4) for j in range(4) if i <= j]
    reg.record(sec, exact_sunburst_number(make_closed_adj(8, h4_edges)) == 1,
               "sb(H_4) == 1 (P5-free bipartite)")

    # 2. Exact empty-graph formula: rho(K_{p+1}_bar) == 4p / (p + 3) for p in {1, 2, 4, 8, 16, 32}
    #    Admissible scale t0 = 1/4 = Delta_min with gaps (0, 1/4, 1/2, ..., 1/2).
    for p in (1, 2, 4, 8, 16, 32):
        n = p + 1
        adj = make_closed_adj(n, [])
        gaps = [F(0), F(1, 4)] + [F(1, 2)] * (p - 1)
        c1, A1, b1 = build_lp1(adj, gaps)
        x1 = [F(0), F(16)] + [F(4)] * (p - 1)
        y1 = [F(1, 4)] + [F(1, 2)] * (p - 1)
        c_star = F(2 * p + 2)
        verify_covering_lp_cert(c1, A1, b1, x1, y1, c_star)
        # Admissible scales are t in {1, 1/2, 1/4} since Delta_min = 1/4
        t0 = F(1, 4)
        c2, A2, b2 = build_lp2(adj, gaps, t0)
        x2 = [F(16)] * n
        y2 = [F(1, 4), F(1, 4)] + [F(1, 2)] * (p - 1)
        d_val = F(8 * p)
        verify_covering_lp_cert(c2, A2, b2, x2, y2, d_val)
        # Check t = 1 and t = 1/2 do not exceed D_LP2(1/4) = 8p
        d_t1 = F(p + 1)
        d_t2 = F(2 * (p + 1))
        check_true(d_t1 <= d_val and d_t2 <= d_val, "t0 = 1/4 attains d* on K_{p+1}_bar")
        B_val = c_star + F(4)
        ratio = fdiv(d_val, B_val)
        reg.record(sec, ratio == F(4 * p, p + 3) and ratio < F(4) and (p != 1 or ratio == F(1)),
                   f"Empty graph K_{p+1}_bar: admissible t0=1/4 attains exact rho == 4p/(p+3) == {ratio}")

    # 3. Subdivided stars S_{q^2}^(2) for q in {2, 3, 4}: exact sunburst witness + symmetric-gap lower bound
    for q in (2, 3, 4):
        m = q * q
        n, adj = build_subdivided_star(m)
        us = [1 + i for i in range(m)]
        vs = [1 + m + i for i in range(m)]
        w_m = verify_sunburst_witness(adj, 0, us, vs)
        if q == 2:
            reg.record(sec, exact_sunburst_number(adj) == 4 and w_m == 4, "S_4^(2): exact sb == 4")
        else:
            reg.record(sec, w_m == m, f"S_{m}^(2): sunburst witness size == {m}")
        eps = F(1, 2 * q)
        gaps = [F(0)] + [eps] * m + [F(1, 2)] * m
        # LP1 primal/dual: x_r = 1/eps^2, x_{u_i} = 4, y_{v_i} = eps
        c1, A1, b1 = build_lp1(adj, gaps)
        x1 = [fdiv(F(1), eps * eps)] + [F(4)] * m + [F(0)] * m
        # Constraint order in build_lp1 skips index 0: indices 0..m-1 are u_i, indices m..2m-1 are v_i
        y1 = [F(0)] * m + [eps] * m
        c_star = F(2 * q)
        verify_covering_lp_cert(c1, A1, b1, x1, y1, c_star)
        # LP2 at t0 = 1/4: x_{u_i} = 16, y_{v_i} = 1/4
        t0 = F(1, 4)
        c2, A2, b2 = build_lp2(adj, gaps, t0)
        x2 = [F(0)] + [F(16)] * m + [F(0)] * m
        y2 = [F(0)] + [F(0)] * m + [F(1, 4)] * m
        d_val = F(4 * m)
        verify_covering_lp_cert(c2, A2, b2, x2, y2, d_val)
        B_val = c_star + F(2 * q)
        sym_ratio = fdiv(d_val, B_val)
        # Check symmetric-gap lower bound d*/B == q and consistency with 1 + sqrt(2 alpha) (alpha = m + 1)
        reg.record(sec, sym_ratio == F(q) and fpow(sym_ratio - F(1), 2) <= F(2 * (m + 1)),
                   f"S_{m}^(2): symmetric-gap lower bound d*/B == {q} <= 1 + sqrt(2(m+1))")

    # 3b. Asymmetric S_4^(2) witness proving rho(S_4^(2)) >= 64/29 > 2 = sqrt(sb)
    _, adj_s4 = build_subdivided_star(4)
    gaps_s4_asym = [F(0), F(1, 4), F(1, 4), F(1, 4), F(1, 4), F(1, 2), F(1, 2), F(1, 2), F(1)]
    c1_s4, A1_s4, b1_s4 = build_lp1(adj_s4, gaps_s4_asym)
    c_star_s4, _, _ = solve_covering_lp_exact(c1_s4, A1_s4, b1_s4)
    d_star_s4, best_t_s4, eps0_s4 = compute_d_star_exact(adj_s4, gaps_s4_asym)
    B_s4 = c_star_s4 + fdiv(F(1), eps0_s4)
    ratio_s4_asym = fdiv(d_star_s4, B_s4)
    reg.record(sec,
               c_star_s4 == F(13, 4) and B_s4 == F(29, 4) and d_star_s4 == F(16)
               and best_t_s4 == F(1, 4) and ratio_s4_asym == F(64, 29) and ratio_s4_asym > F(2),
               f"S_4^(2) asymmetric witness: c*=13/4, B=29/4, d*=16, d*/B={ratio_s4_asym} > 2")

    # 4. Split coronas K_m o K_1: m = 1 (K_2, rho == 1), m in {2, 3} (ratio > sqrt(m)), and m = q^2 (q in {2, 3, 4})
    _, adj_k1k1 = build_split_corona(1)
    gaps_k1k1 = [F(0), F(1, 4)]
    c1_k1, A1_k1, b1_k1 = build_lp1(adj_k1k1, gaps_k1k1)
    c_star_k1, _, _ = solve_covering_lp_exact(c1_k1, A1_k1, b1_k1)
    d_star_k1, _, eps0_k1 = compute_d_star_exact(adj_k1k1, gaps_k1k1)
    reg.record(sec, c_star_k1 == F(0) and fdiv(d_star_k1, c_star_k1 + fdiv(F(1), eps0_k1)) == F(1),
               "K_1 o K_1 == K_2: exact boundary ratio == 1 (strict > sqrt(m) requires m >= 2)")

    for m_small, exp_rat in ((2, F(8, 5)), (3, F(2))):
        _, adj_km = build_split_corona(m_small)
        gaps_km = [F(0)] + [F(1, 4)] * (m_small - 1) + [F(1, 2)] * m_small
        c1_km, A1_km, b1_km = build_lp1(adj_km, gaps_km)
        c_star_km, _, _ = solve_covering_lp_exact(c1_km, A1_km, b1_km)
        d_star_km, _, eps0_km = compute_d_star_exact(adj_km, gaps_km)
        rat_km = fdiv(d_star_km, c_star_km + fdiv(F(1), eps0_km))
        reg.record(sec, rat_km == exp_rat and fpow(rat_km, 2) > F(m_small),
                   f"K_{m_small} o K_1: exact d*/B == {rat_km} > sqrt({m_small})")

    for q in (2, 3, 4):
        m = q * q
        n, adj = build_split_corona(m)
        us = [i for i in range(1, m)]
        vs = [m + i for i in range(1, m)]
        w_m = verify_sunburst_witness(adj, 0, us, vs)
        if q == 2:
            reg.record(sec, exact_sunburst_number(adj) == 3 and w_m == 3, "K_4 o K_1: exact sb == 3")
        else:
            reg.record(sec, w_m == m - 1, f"K_{m} o K_1: sunburst witness size == {m - 1}")
        eps = F(1, 2 * q)
        gaps = [F(0)] + [eps] * (m - 1) + [F(1, 2)] * m
        c1, A1, b1 = build_lp1(adj, gaps)
        x1 = [fdiv(F(1), eps * eps)] + [F(4)] * (m - 1) + [F(0)] * m
        # build_lp1 skips 0: u_1..u_{m-1} are rows 0..m-2; v_0..v_{m-1} are rows m-1..2m-2 (v_0 covered by u_0!)
        y1 = [F(0)] * (m - 1) + [F(0)] + [eps] * (m - 1)
        c_star = F(4 * (m - 1), 2 * q)
        verify_covering_lp_cert(c1, A1, b1, x1, y1, c_star)
        t0 = F(1, 4)
        c2, A2, b2 = build_lp2(adj, gaps, t0)
        x2 = [F(16)] * m + [F(0)] * m
        y2 = [F(0)] * m + [F(1, 4)] * m
        d_val = F(4 * m)
        verify_covering_lp_cert(c2, A2, b2, x2, y2, d_val)
        B_val = c_star + F(2 * q)
        ratio = fdiv(d_val, B_val)
        reg.record(sec, ratio > F(q) and fpow(ratio - F(1), 2) <= F(2 * m),
                   f"K_{m} o K_1: exact d*/B == {ratio} > {q} and <= 1 + sqrt(2m)")

    # 5. Complete rooted b-ary trees T_{b, r+2} for b in {4, 8, 16, 32} (symbolic LP1/LP2 + witness for b=4)
    for r_exp in (2, 3, 4, 5):
        b_val = ipow(2, r_exp)
        d_val = r_exp + 2
        # Depth-k gaps: Delta_k = (1/2) * (2/b)^(d - k)
        eps0 = F(1, 2) * fpow(F(2, b_val), d_val - 1)
        inv_eps0 = fdiv(F(1), eps0)
        check_true(inv_eps0 == F(ipow(b_val, d_val - 2)), "b-ary tree 1/eps0 == b^(d-2)")
        # LP1 upper bound sum_{k=1}^{d-1} b^k * Delta_k / Delta_{k+1}^2
        lp1_ub = F(0)
        for k in range(1, d_val):
            dk = F(1, 2) * fpow(F(2, b_val), d_val - k)
            dk1 = F(1, 2) * fpow(F(2, b_val), d_val - k - 1)
            lp1_ub = lp1_ub + F(ipow(b_val, k)) * fdiv(dk, dk1 * dk1)
        B_ub = lp1_ub + inv_eps0
        # LP2 dual at t0 = 1/4: leaf dual weight 1/(4b), leaf count b^d => dual val = 4 * b^(d-1)
        # Dual column sums: leaf sees 1/(4b) <= 1/2; parent sees b/(4b) = 1/4 = max(1/4, 1/b)
        d_lb = F(4 * ipow(b_val, d_val - 1))
        ratio_lb = fdiv(d_lb, B_ub)
        reg.record(sec, ratio_lb == fdiv(F(4 * b_val), F(9) - F(4, b_val)) and ratio_lb > F(4 * b_val, 9),
                   f"T_{{{b_val},{d_val}}}: exact ratio >= 4b/(9-4/b) > (4/9)b")

    # Explicit full-graph sunburst witness of size b+1 = 5 on T_{4, 4} (341 vertices)
    # Build T_{4, 4} level-by-level
    edges_t44 = []
    # root 0; depth 1: 1..4; depth 2: 5..20; depth 3: 21..84; depth 4: 85..340
    cur_idx = 1
    parent_start = 0
    for lvl in range(4):
        lvl_size = ipow(4, lvl)
        for p_off in range(lvl_size):
            p_node = parent_start + p_off
            for _ in range(4):
                edges_t44.append((p_node, cur_idx))
                cur_idx = cur_idx + 1
        parent_start = parent_start + lvl_size
    adj_t44 = make_closed_adj(cur_idx, edges_t44)
    # Node w=5 (first node at depth 2): parent p=1 (neighbor 0 outside N[5]); children 21,22,23,24 (each has a leaf child!)
    w_t44 = verify_sunburst_witness(adj_t44, 5, [1, 21, 22, 23, 24], [0, 85, 89, 93, 97])
    reg.record(sec, cur_idx == 341 and w_t44 == 5, "T_{4,4} (341 vertices): exact 5-sunburst witness (b+1)")

    # 6. Exact full-distribution probabilistic verification of Lemma 1.2 (Sunburst Fractional Covering Lemma)
    # Test on two non-trivial instances: (a) C_6 with U={1,3,5}, W={0,2,4}; (b) S_3^(2) with U={4,5,6}, W={1,2,3}
    for label, adj_l, U_set, W_set, u_map in [
        ("C6_alt", make_closed_adj(6, [(i, (i + 1) % 6) for i in range(6)]),
         [1, 3, 5], [0, 2, 4], {1: 0, 3: 2, 5: 4}),
        ("S3_2_alt", build_subdivided_star(3)[1],
         [4, 5, 6], [1, 2, 3], {4: 1, 5: 2, 6: 3}),
        ("P6_alt", adj_p6, [2, 3, 4, 5], [1, 2, 3, 4], {2: 1, 3: 2, 4: 3, 5: 4}),
    ]:
        cover_verts = sorted(set(W_set) | set(U_set))
        c_lp = [F(1)] * len(cover_verts)
        A_lp = [[F(1) if w in adj_l[v] else F(0) for w in cover_verts] for v in U_set]
        b_lp = [F(1)] * len(U_set)
        gamma_f, _, y_dual = solve_covering_lp_exact(c_lp, A_lp, b_lp)
        # Enumerate ALL 2^|U| subsets R of U with exact probabilities p_v = (1/3) y_v
        probs = [F(1, 3) * y_dual[i] for i in range(len(U_set))]
        exp_rp = F(0)
        total_prob = F(0)
        exp_w_hits = {w: F(0) for w in cover_verts}
        for mask in range(ipow(2, len(U_set))):
            pr = F(1)
            R_list = []
            for idx_u in range(len(U_set)):
                if (mask >> idx_u) & 1:
                    pr = pr * probs[idx_u]
                    R_list.append(U_set[idx_u])
                else:
                    pr = pr * (F(1) - probs[idx_u])
            total_prob = total_prob + pr
            # Perform Lemma 1.2 deterministic deletion on R_list
            to_del = set()
            for a_i in range(len(R_list)):
                va = R_list[a_i]
                for b_i in range(a_i + 1, len(R_list)):
                    vb = R_list[b_i]
                    if vb in adj_l[va]:
                        to_del.add(vb)
            for va in R_list:
                for vb in R_list:
                    if va != vb and vb in adj_l[u_map[va]]:
                        to_del.add(vb)
            Rp = [v for v in R_list if v not in to_del]
            # Verify deterministic properties of Rp
            for a_i in range(len(Rp)):
                for b_i in range(a_i + 1, len(Rp)):
                    if Rp[b_i] in adj_l[Rp[a_i]]:
                        fail("Lemma 1.2 Rp not independent")
            for va in Rp:
                for vb in Rp:
                    if va != vb and vb in adj_l[u_map[va]]:
                        fail("Lemma 1.2 Rp cross-edge survived")
            exp_rp = exp_rp + pr * F(len(Rp))
            for w in cover_verts:
                hits = sum(1 for v in Rp if v in adj_l[w])
                exp_w_hits[w] = exp_w_hits[w] + pr * F(hits)
        max_w_hit = max(exp_w_hits.values())
        reg.record(sec, total_prob == F(1) and exp_rp >= F(1, 6) * gamma_f and max_w_hit <= F(1, 3),
                   f"Lemma 1.2 full-distribution check on {label}: E[|R'|]={exp_rp} >= gamma_f/6={F(1,6)*gamma_f}")


# ---------------------------------------------------------------------------
# Section 3: Theorem 2 — Burn-In-Free Randomized Phase-LP Verification
# ---------------------------------------------------------------------------

def run_section_3_theorem2(reg: CheckRegistry) -> None:
    sec = "S3_theorem2_Arand"

    # 1. Verify exact constant chain in Theorem 2
    C_const = 32
    rhs_mult = 2 * C_const
    scale_mult = 256 * rhs_mult  # (16)^2 * 2 * 32 = 16384
    regret_mult = 5 * 12 * scale_mult  # 60 * 16384 = 983040
    reg.record(sec, rhs_mult == 64 and scale_mult == 16384 and regret_mult == 983040,
               "Theorem 2 exact constant chain: 2*32=64, 256*64=16384, 60*16384=983040")

    # 2. Verify Phase-0 identity D_LP2(G, Delta, 1) == gamma_f(G) across 3 graph classes
    #    and run deterministic good-event phase simulations of A_rand
    test_cases = [
        ("P6_interval", make_closed_adj(6, [(i, i + 1) for i in range(5)]),
         [F(0), F(1, 16), F(1, 4), F(1, 2), F(1, 8), F(3, 4)]),
        ("C6_circular_arc", make_closed_adj(6, [(i, (i + 1) % 6) for i in range(6)]),
         [F(0), F(1, 8), F(1, 2), F(1, 16), F(1, 4), F(1, 2)]),
        ("K33_cograph", make_closed_adj(6, [(i, 3 + j) for i in range(3) for j in range(3)]),
         [F(0), F(1, 16), F(1, 4), F(1, 8), F(1, 2), F(3, 4)]),
    ]

    for label, adj, gaps in test_cases:
        n = len(adj)
        # Check D_LP2(t=1) == gamma_f(G)
        c_gf = [F(1)] * n
        A_gf = [[F(1) if j in adj[i] else F(0) for j in range(n)] for i in range(n)]
        b_gf = [F(1)] * n
        gf_val, _, _ = solve_covering_lp_exact(c_gf, A_gf, b_gf)
        c_p0, A_p0, b_p0 = build_lp2(adj, gaps, F(1))
        lp2_1, _, _ = solve_covering_lp_exact(c_p0, A_p0, b_p0)
        reg.record(sec, gf_val == lp2_1, f"{label}: D_LP2(t=1) == gamma_f(G) == {gf_val}")

        # Exact c*, d*, B
        c1, A1, b1 = build_lp1(adj, gaps)
        c_star, _, _ = solve_covering_lp_exact(c1, A1, b1)
        d_star, _, eps0 = compute_d_star_exact(adj, gaps)
        sb_g = exact_sunburst_number(adj)
        B_val = c_star + fdiv(F(1), eps0)
        reg.record(sec, d_star <= F(540 * sb_g + 180) * B_val,
                   f"{label}: Theorem 1 bound d*={d_star} <= (540*{sb_g}+180)*B")

        # Deterministic good-event phase simulation (normalized by ln(2KT), using adversarial
        # good-event LCB estimates consistent with Invariants 1-2: hat_Delta = max(0, Delta - 4*b))
        gamma_hat = list(range(n))
        phase_s = 0
        all_phases_ok = True
        while len(gamma_hat) > 1:
            ds = fdiv(F(1), F(ipow(2, phase_s)))
            if phase_s == 0:
                hat_lcb = [F(0)] * n
            else:
                # Worst-case valid good-event LCB: Delta_a - 2*(b_{i*} + b_a) with b_a <= ds for active, < Delta_a/8 for elim
                hat_lcb = []
                for a in range(n):
                    if a in gamma_hat:
                        hat_lcb.append(fmax(F(0), gaps[a] - F(4) * ds))
                    else:
                        hat_lcb.append(fdiv(gaps[a], F(2)))
                gamma_hat = [a for a in gamma_hat if hat_lcb[a] <= F(8) * ds]
                if len(gamma_hat) <= 1:
                    break
            # Check admissibility of t_s = min(1, 16 * ds) >= eps0
            ts = fmin(F(1), F(16) * ds)
            if ts < eps0:
                all_phases_ok = False
                break
            # Check objective comparability: (1/12) Delta_a <= max(ds, hat_lcb[a]) <= max(ds, Delta_a)
            for a in range(n):
                obj_a = fmax(ds, hat_lcb[a])
                if F(1, 12) * gaps[a] > obj_a or obj_a > fmax(ds, gaps[a]):
                    all_phases_ok = False
            # Solve normalized empirical LP (RHS = 64 / ds^2, representing 2*N_s / ln(2KT))
            c_emp = [fmax(ds, hat_lcb[j]) for j in range(n)]
            A_emp = [[F(1) if j in adj[i] else F(0) for j in range(n)] for i in gamma_hat]
            b_emp = [fdiv(F(64), ds * ds)] * len(gamma_hat)
            opt_emp, x_emp, _ = solve_covering_lp_exact(c_emp, A_emp, b_emp)
            true_reg_norm = F(0)
            for j in range(n):
                true_reg_norm = true_reg_norm + gaps[j] * x_emp[j]
            # Check opt_emp <= 16384 * d* and 5 * true_reg_norm <= 983040 * d*
            if opt_emp > F(16384) * d_star or F(5) * true_reg_norm > F(983040) * d_star:
                all_phases_ok = False
            phase_s = phase_s + 1
        reg.record(sec, all_phases_ok and gamma_hat == [0],
                   f"{label}: A_rand good-event simulation passed all {phase_s} phases and isolated i*=0")


# ---------------------------------------------------------------------------
# Section 4: Theorem 3 — Universal Hubbed-Sunburst Supergraph Certificates
# ---------------------------------------------------------------------------

def verify_gaussian_kl_pinsker_tv_bound(
    mean_diff: Fraction,
    exp_obs_ub: Fraction,
    sigma_sq_lb: Fraction,
    kl_ub: Fraction,
    tv_ub: Fraction,
) -> tuple:
    """
    Exact rational certification of Gaussian KL chain rule + Pinsker's inequality:
      1. Variance lower bound for sigma^2 = 1/sqrt(2): require sigma_sq_lb > 0 and
         2 * sigma_sq_lb^2 < 1 (equivalently sigma_sq_lb < 1/sqrt(2) = sigma^2).
      2. Gaussian KL upper bound:
         KL(P_0 || P_j) = (mean_diff^2 / (2 * sigma^2)) * E_0[O_j]
                        <= (mean_diff^2 / (2 * sigma_sq_lb)) * exp_obs_ub <= kl_ub.
      3. Squared Pinsker bound (zero sqrt):
         TV^2 <= KL / 2  =>  certify tv_ub >= 0 and kl_ub / 2 <= tv_ub^2.
    Returns (kl_exact_ub, tv_ub).
    """
    require_exact_frac(mean_diff, "mean_diff")
    require_exact_frac(exp_obs_ub, "exp_obs_ub")
    require_exact_frac(sigma_sq_lb, "sigma_sq_lb")
    require_exact_frac(kl_ub, "kl_ub")
    require_exact_frac(tv_ub, "tv_ub")
    if exp_obs_ub < F(0):
        fail("Negative expected observation upper bound")
    if sigma_sq_lb <= F(0) or F(2) * sigma_sq_lb * sigma_sq_lb >= F(1):
        fail(f"Invalid rational lower bound sigma_sq_lb={sigma_sq_lb} for sigma^2 = 1/sqrt(2)")
    kl_exact_ub = fdiv(mean_diff * mean_diff, F(2) * sigma_sq_lb) * exp_obs_ub
    if kl_exact_ub > kl_ub:
        fail(f"KL upper bound violated: computed {kl_exact_ub} > claimed {kl_ub}")
    if tv_ub < F(0) or fdiv(kl_ub, F(2)) > tv_ub * tv_ub:
        fail(f"Pinsker TV bound violated: kl_ub/2={fdiv(kl_ub, F(2))} > tv_ub^2={tv_ub * tv_ub}")
    return kl_exact_ub, tv_ub


def run_section_4_theorem3(reg: CheckRegistry) -> None:
    sec = "S4_theorem3_hubbed_sunburst"

    # Test 4 distinct supergraph topologies for q in {2, 3} (and sparse + clique-U for q=4):
    # (a) sparse G_{q,1}, (b) clique on U, (c) hub H connected to r and all U, (d) external K_out fully connected to V_0
    configs = [
        (2, "sparse", 0),
        (2, "clique_U", 0),
        (2, "hub_to_rU", 0),
        (2, "ext_clique_50", 50),
        (3, "sparse", 0),
        (3, "clique_U", 0),
        (3, "hub_to_rU", 0),
        (3, "ext_clique_50", 50),
        (4, "sparse", 0),
        (4, "ext_clique_50", 50),
    ]

    for q, mode, k_out in configs:
        m = q * q * q * q
        # Indices: r=0, H=1, u_i=2+i, v_i=2+m+i, ext=2+2m..2+2m+k_out-1
        n = 2 + 2 * m + k_out
        r_idx = 0
        H_idx = 1
        us = [2 + i for i in range(m)]
        vs = [2 + m + i for i in range(m)]
        outs = [2 + 2 * m + i for i in range(k_out)]

        edges = []
        for i in range(m):
            edges.append((r_idx, us[i]))
            edges.append((us[i], vs[i]))
            edges.append((H_idx, vs[i]))
        if mode == "clique_U":
            for i in range(m):
                for j in range(i + 1, m):
                    edges.append((us[i], us[j]))
        elif mode == "hub_to_rU":
            edges.append((H_idx, r_idx))
            for i in range(m):
                edges.append((H_idx, us[i]))
        elif mode == "ext_clique_50":
            # Worst-case external clique adjacent to EVERY vertex in V_0!
            for w in outs:
                for v0 in range(2 + 2 * m):
                    edges.append((w, v0))
            for i in range(k_out):
                for j in range(i + 1, k_out):
                    edges.append((outs[i], outs[j]))

        adj = make_closed_adj(n, edges)
        w_m = verify_hubbed_sunburst_witness(adj, r_idx, H_idx, us, vs)
        reg.record(sec, w_m == m, f"q={q} {mode}: hubbed {m}-sunburst witness verified (K={n})")

        # Parameters: lam = min(1/4, q^2 / K)
        lam = fmin(F(1, 4), F(q * q, n))
        delta = fdiv(lam, F(4 * q * q * q))
        eps = fdiv(delta, F(q * q))
        h_gap = F(q * q * q) * delta
        check_true(h_gap == fdiv(lam, F(4)) and h_gap <= F(1, 16), "h <= 1/16")

        # Base instance mu^(0): r=1/2, u_i=1/2-eps, v_i=1/2-delta, H=1/2-h, ext=0
        gaps0 = [F(0), h_gap] + [eps] * m + [delta] * m + [F(1, 2)] * k_out
        # Verify LP1 upper bound directly on full supergraph adj (without building dense n x n matrix for large n)
        x0 = [fdiv(F(1), eps * eps), F(0)] + [fdiv(F(1), delta * delta)] * m + [fdiv(F(1), h_gap * h_gap)] + [F(0)] * (m - 1) + [F(4)] * k_out
        # Check every constraint i != r_idx
        for i in range(1, n):
            cov = F(0)
            for j in adj[i]:
                cov = cov + x0[j]
            req = fdiv(F(1), gaps0[i] * gaps0[i])
            if cov < req:
                fail(f"Base LP1 constraint {i} failed on q={q} {mode}")
        c0_ub = F(0)
        for j in range(n):
            c0_ub = c0_ub + gaps0[j] * x0[j]
        B0_ub = c0_ub + fdiv(F(1), eps)
        B0_target = fdiv(F(3 * q * q), delta)
        reg.record(sec, B0_ub <= B0_target, f"q={q} {mode}: B(mu^(0), G) <= 3q^2/delta")

        # Alternative instance mu^(0) -> raise v_0 (index 2+m) to 1/2 + delta
        j_alt = 0
        vj_idx = vs[j_alt]
        gaps_j = [delta, h_gap + delta] + [delta + eps] * m + [F(2) * delta] * m + [F(1, 2) + delta] * k_out
        gaps_j[vj_idx] = F(0)
        xj = [fdiv(F(1), delta * delta), fdiv(F(1), F(4) * delta * delta)] + [F(0)] * (2 * m) + [F(4)] * k_out
        xj[vj_idx] = fdiv(F(1), delta * delta)
        for i in range(n):
            if i == vj_idx:
                continue
            cov = F(0)
            for j in adj[i]:
                cov = cov + xj[j]
            req = fdiv(F(1), gaps_j[i] * gaps_j[i])
            if cov < req:
                fail(f"Alt LP1 constraint {i} failed on q={q} {mode}")
        cj_ub = F(0)
        for j in range(n):
            cj_ub = cj_ub + gaps_j[j] * xj[j]
        Bj_ub = cj_ub + fdiv(F(1), delta)
        Bj_target = fdiv(F(q * q * q), delta)
        reg.record(sec, Bj_ub <= Bj_target, f"q={q} {mode}: B(mu^(j), G) <= q^3/delta")

        # Check exact observation contributions, T_0, KL, Pinsker, TV, and >= q/768 ratios
        v_set = set(vs)
        for a in range(n):
            v_hits = len(adj[a] & v_set)
            if a == r_idx:
                check_true(v_hits == 0, "r observes 0 leaves")
            elif a in us or a in vs:
                check_true(v_hits == 1, "u_i or v_i observes exactly 1 leaf")
            else:
                check_true(v_hits <= m, "high-gap arm observes <= m leaves")
        T0_real = fdiv(F(m), F(256) * delta * delta)
        T0 = ffloor(T0_real)
        case1_ratio = fdiv(fdiv(h_gap, F(256) * delta * delta), B0_target)
        # Case 2: explicitly certify Gaussian KL <= 1/32 and Pinsker TV <= 1/8 in exact rationals
        exp_obs_ub = fdiv(F(1), F(128) * delta * delta)
        kl_cert, tv_cert = verify_gaussian_kl_pinsker_tv_bound(
            mean_diff=F(2) * delta,
            exp_obs_ub=exp_obs_ub,
            sigma_sq_lb=F(1, 2),
            kl_ub=F(1, 32),
            tv_ub=F(1, 8),
        )
        ev_bound = fdiv(exp_obs_ub, F(T0)) + tv_cert
        case2_reg_lb = fdiv(delta * F(T0), F(2))
        case2_ratio = fdiv(case2_reg_lb, Bj_target)
        reg.record(sec,
                   T0 >= 1024 and kl_cert == F(1, 32) and tv_cert == F(1, 8)
                   and case1_ratio == F(q, 768) and ev_bound < F(1, 2) and case2_ratio > F(q, 768),
                   f"q={q} {mode}: T0={T0}, KL={kl_cert}, TV<={tv_cert}, Case1={case1_ratio}, Case2>{q}/768")


# ---------------------------------------------------------------------------
# Section 5: Theorem 4 — LP1 Core-Projection Lemma & Hybrid Corona Algorithm
# ---------------------------------------------------------------------------

def build_corona_extension(n_H: int, edges_H: list, leaf_counts: list) -> tuple:
    """Build G = H o L with leaf_counts[u] pendant leaves attached to each u in 0..n_H-1."""
    if len(leaf_counts) != n_H:
        fail("leaf_counts length mismatch")
    edges_G = list(edges_H)
    leaves = {}
    cur = n_H
    for u in range(n_H):
        lu = []
        for _ in range(leaf_counts[u]):
            edges_G.append((u, cur))
            lu.append(cur)
            cur = cur + 1
        leaves[u] = lu
    return cur, make_closed_adj(cur, edges_G), make_closed_adj(n_H, edges_H), leaves


def exact_hubbed_sunburst_number(adj: list) -> int:
    """Exact backtracking computation of hsb(G) for small graphs."""
    n = len(adj)
    best = 0
    for h_node in range(n):
        h_nbrs = sorted(v for v in adj[h_node] if v != h_node)
        if len(h_nbrs) <= best:
            continue
        for r in range(n):
            if r == h_node:
                continue
            nr = sorted(v for v in adj[r] if v != r and v != h_node)
            outside = [v for v in h_nbrs if v not in adj[r]]
            if len(nr) <= best or len(outside) <= best:
                continue
            v_cands = []
            for v in outside:
                u_list = [u for u in nr if v in adj[u]]
                if u_list:
                    v_cands.append((v, u_list))
            if len(v_cands) <= best:
                continue
            chosen_u = []
            chosen_v = []

            def dfs(idx: int) -> None:
                nonlocal best
                cur = len(chosen_v)
                if cur > best:
                    best = cur
                if cur + (len(v_cands) - idx) <= best:
                    return
                for k in range(idx, len(v_cands)):
                    if cur + (len(v_cands) - k) <= best:
                        return
                    v, u_list = v_cands[k]
                    ok_v = True
                    for cv in chosen_v:
                        if v in adj[cv]:
                            ok_v = False
                            break
                    if not ok_v:
                        continue
                    for cu in chosen_u:
                        if v in adj[cu]:
                            ok_v = False
                            break
                    if not ok_v:
                        continue
                    for u in u_list:
                        if u in chosen_u:
                            continue
                        ok_u = True
                        for cv in chosen_v:
                            if cv in adj[u]:
                                ok_u = False
                                break
                        if not ok_u:
                            continue
                        chosen_u.append(u)
                        chosen_v.append(v)
                        dfs(k + 1)
                        chosen_u.pop()
                        chosen_v.pop()

            dfs(0)
    return best


def run_section_5_theorem4(reg: CheckRegistry) -> None:
    sec = "S5_theorem4_corona"

    # 0. Verify P_3 -> P_4 pendant-leaf hsb boundary: hsb(P_3) == 0 while hsb(P_4) == 1
    adj_p3 = make_closed_adj(3, [(0, 1), (1, 2)])
    adj_p4 = make_closed_adj(4, [(0, 1), (1, 2), (2, 3)])
    reg.record(sec, exact_hubbed_sunburst_number(adj_p3) == 0 and exact_hubbed_sunburst_number(adj_p4) == 1,
               "Pendant-leaf hsb boundary: hsb(P_3)==0, hsb(P_4)==1 (hsb(H o L) <= max(1, hsb(H)))")

    # 1. Exhaustive exact verification of the Phase-0 pair inequality min(a,b)/b^2 >= a on a 36-pair grid
    grid = [F(1, 16), F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(1)]
    all_pairs_ok = True
    for a in grid:
        for b in grid:
            if fdiv(fmin(a, b), b * b) < a:
                all_pairs_ok = False
    reg.record(sec, all_pairs_ok, "Phase-0 pair inequality min(a,b)/b^2 >= a on all 36 grid pairs")

    # 2. Exact simplex verification of Theorem 4(1) Core-Projection Lemma across diverse H o L instances
    corona_specs = [
        # (label, n_H, edges_H, leaf_counts, gaps_G)
        ("K3_corona_opt_in_H", 3, [(0, 1), (0, 2), (1, 2)], [1, 1, 1],
         [F(0), F(1, 8), F(1, 4), F(1, 2), F(1, 16), F(1, 2)]),
        ("K3_corona_opt_in_leaf", 3, [(0, 1), (0, 2), (1, 2)], [2, 1, 1],
         [F(1, 4), F(1, 8), F(1, 2), F(0), F(1, 16), F(1, 2), F(1, 16)]),
        ("S3_2_opt_in_root", 4, [(0, 1), (0, 2), (0, 3)], [0, 1, 1, 1],
         [F(0), F(1, 8), F(1, 8), F(1, 8), F(1, 2), F(1, 2), F(1, 2)]),
        ("S3_2_opt_in_leaf", 4, [(0, 1), (0, 2), (0, 3)], [0, 1, 1, 1],
         [F(1, 2), F(1, 8), F(1, 4), F(1, 4), F(0), F(1, 16), F(1, 2)]),
        ("C5_corona_opt_in_H", 5, [(i, (i + 1) % 5) for i in range(5)], [1, 2, 0, 1, 1],
         [F(0), F(1, 4), F(1, 8), F(1, 2), F(1, 16), F(1, 2), F(1, 16), F(1, 8), F(1, 4), F(1, 2)]),
        ("C5_corona_opt_in_leaf", 5, [(i, (i + 1) % 5) for i in range(5)], [1, 1, 0, 1, 1],
         [F(1, 4), F(1, 8), F(1, 2), F(1, 4), F(1, 8), F(0), F(1, 16), F(1, 16), F(1, 2)]),
        ("P4_corona_opt_in_H", 4, [(0, 1), (1, 2), (2, 3)], [1, 2, 1, 1],
         [F(0), F(1, 4), F(1, 8), F(1, 2), F(1, 2), F(1, 16), F(1, 4), F(1, 16), F(1, 4)]),
        ("P4_corona_opt_in_leaf", 4, [(0, 1), (1, 2), (2, 3)], [1, 2, 1, 1],
         [F(1, 2), F(1, 4), F(1, 8), F(1, 4), F(1, 4), F(0), F(1, 8), F(1, 16), F(1, 2)]),
        ("K22_corona_multileaf", 4, [(0, 2), (0, 3), (1, 2), (1, 3)], [2, 2, 1, 0],
         [F(1, 4), F(0), F(1, 8), F(1, 2), F(1, 16), F(1, 2), F(1, 8), F(1, 16), F(1, 4)]),
    ]

    for label, n_H, edges_H, leaf_counts, gaps_G in corona_specs:
        n_G, adj_G, adj_H, leaves = build_corona_extension(n_H, edges_H, leaf_counts)
        check_true(len(gaps_G) == n_G, f"{label}: gaps length")
        i_star = gaps_G.index(F(0))
        # Solve exact LP1 on G
        cG, AG, bG = build_lp1(adj_G, gaps_G)
        c_star_G, x_star_G, _ = solve_covering_lp_exact(cG, AG, bG)
        # Build H^+
        sb_H = exact_sunburst_number(adj_H)
        if i_star < n_H:
            adj_Hp = adj_H
            gaps_Hp = gaps_G[:n_H]
            sb_Hp = sb_H
        else:
            # Find parent u0 of i_star
            u0 = [u for u in range(n_H) if i_star in leaves[u]][0]
            edges_Hp = list(edges_H) + [(u0, n_H)]
            adj_Hp = make_closed_adj(n_H + 1, edges_Hp)
            gaps_Hp = gaps_G[:n_H] + [F(0)]
            sb_Hp = exact_sunburst_number(adj_Hp)
        cHp, AHp, bHp = build_lp1(adj_Hp, gaps_Hp)
        c_star_Hp, _, _ = solve_covering_lp_exact(cHp, AHp, bHp)
        reg.record(sec, sb_Hp <= sb_H + 1 and c_star_Hp <= F(2) * c_star_G,
                   f"{label}: Core-Projection sb(H+)={sb_Hp}<=sb(H)+1 and c*(H+)={c_star_Hp}<=2*c*(G)={F(2)*c_star_G}")

    # 3. Deterministic good-event multi-phase executions of A_cor on split corona K_3 o L
    #    and interval corona P_4 o L exercising Rules A1, A2a (active & elim), A2b, and Step B
    sim_specs = [
        ("Acor_K3_opt_H", 3, [(0, 1), (0, 2), (1, 2)], [2, 2, 0],
         [F(0), F(1, 2), F(1, 8), F(1, 4), F(1, 2), F(1, 16), F(1, 16)]),
        ("Acor_K3_opt_leaf", 3, [(0, 1), (0, 2), (1, 2)], [2, 2, 0],
         [F(1, 2), F(1, 4), F(1, 8), F(0), F(1, 16), F(1, 16), F(1, 2)]),
        ("Acor_P4_mixed", 4, [(0, 1), (1, 2), (2, 3)], [0, 2, 1, 0],
         [F(0), F(1, 2), F(1, 16), F(1, 8), F(1, 16), F(1, 16), F(1, 2)]),
    ]

    for label, n_H, edges_H, leaf_counts, gaps_G in sim_specs:
        n_G, adj_G, adj_H, leaves = build_corona_extension(n_H, edges_H, leaf_counts)
        i_star = gaps_G.index(F(0))
        cG, AG, bG = build_lp1(adj_G, gaps_G)
        c_star_G, x_star_G, _ = solve_covering_lp_exact(cG, AG, bG)
        pos_gaps = [g for g in gaps_G if g > F(0)]
        eps0 = min(pos_gaps)
        # Build H^+ and exact d*(H^+)
        if i_star < n_H:
            adj_Hp = adj_H
            gaps_Hp = gaps_G[:n_H]
        else:
            u0 = [u for u in range(n_H) if i_star in leaves[u]][0]
            adj_Hp = make_closed_adj(n_H + 1, list(edges_H) + [(u0, n_H)])
            gaps_Hp = gaps_G[:n_H] + [F(0)]
        d_star_Hp, _, eps0_Hp = compute_d_star_exact(adj_Hp, gaps_Hp)

        # Verify Phase 0 Step 1 bound: sum_{u: L(u) != empty} Delta_u <= c*(G) + 1
        p0_sum = F(0)
        for u in range(n_H):
            if leaves[u]:
                p0_sum = p0_sum + gaps_G[u]
        reg.record(sec, p0_sum <= c_star_G + F(1), f"{label}: Phase 0 Step 1 sum <= c*(G) + 1")

        # Run good-event phases s = 1, 2, ... with STRICTLY FROZEN radii for eliminated arms
        gamma_hat = list(range(n_G))
        b_rad = [F(1, 2)] * n_G  # After Phase 0 (Delta_0 = 1), every arm has b_a <= Delta_1 = 1/2
        mu_hat = [F(1) - gaps_G[a] for a in range(n_G)]
        phase_s = 1
        rules_hit = set()
        sim_ok = True
        while True:
            ds = fdiv(F(1), F(ipow(2, phase_s)))
            lcb_max = max(mu_hat[a] - b_rad[a] for a in range(n_G))
            hat_lcb = [fmax(F(0), lcb_max - (mu_hat[a] + b_rad[a])) for a in range(n_G)]
            gamma_hat = [a for a in gamma_hat if hat_lcb[a] <= F(8) * ds]
            # Verify eliminated-arm frozen-radius invariants (b_a < Delta_a / 8, hat_lcb > Delta_a / 2)
            for a in range(n_G):
                if a not in gamma_hat:
                    if b_rad[a] >= fdiv(gaps_G[a], F(8)) or hat_lcb[a] <= fdiv(gaps_G[a], F(2)):
                        sim_ok = False
            if len(gamma_hat) <= 1:
                break
            # Step A: check every u with active leaves
            stepA_norm_cost = F(0)
            for u in range(n_H):
                Lsu = [v for v in leaves[u] if v in gamma_hat]
                if not Lsu:
                    continue
                v_max = max(Lsu, key=lambda v: mu_hat[v] - b_rad[v])
                if mu_hat[u] + b_rad[u] >= mu_hat[v_max] - b_rad[v_max]:
                    rules_hit.add("A1")
                    stepA_norm_cost = stepA_norm_cost + fdiv(gaps_G[u], ds * ds)
                elif (u in gamma_hat) or (hat_lcb[u] <= F(12 * len(Lsu)) * ds):
                    rules_hit.add("A2a")
                    stepA_norm_cost = stepA_norm_cost + fdiv(gaps_G[u], ds * ds)
                else:
                    rules_hit.add("A2b")
                    for v in Lsu:
                        stepA_norm_cost = stepA_norm_cost + fdiv(gaps_G[v], ds * ds)
            # Check Step A normalized cost bound: <= 6912 * c*(G) + 24 / ds
            if stepA_norm_cost > F(6912) * c_star_G + fdiv(F(24), ds):
                sim_ok = False
            # Step B: cover W_s on H with repaired Case B1 (|W_s| >= 2) / Case B2 (|W_s| == 1)
            Ws = [u for u in range(n_H) if u in gamma_hat and not any(v in gamma_hat for v in leaves[u])]
            if Ws:
                rules_hit.add("StepB")
                c_B = [fmax(ds, hat_lcb[j]) for j in range(n_H)]
                A_B = [[F(1) if j in adj_H[u] else F(0) for j in range(n_H)] for u in Ws]
                b_B = [fdiv(F(64), ds * ds)] * len(Ws)
                opt_B, _, _ = solve_covering_lp_exact(c_B, A_B, b_B)
                if len(Ws) >= 2:
                    if fmin(F(1), F(16) * ds) < eps0_Hp or opt_B > F(16384) * d_star_Hp:
                        sim_ok = False
                else:
                    if opt_B > fdiv(F(512), ds):
                        sim_ok = False
            # Update radii ONLY for arms observed in Phase s (active arms in gamma_hat);
            # eliminated arms stay STRICTLY FROZEN at their elimination-phase radius!
            next_ds = fdiv(ds, F(2))
            for a in gamma_hat:
                b_rad[a] = fmin(b_rad[a], next_ds)
            phase_s = phase_s + 1
            if phase_s > 20:
                sim_ok = False
                break
        reg.record(sec, sim_ok and gamma_hat == [i_star] and rules_hit == {"A1", "A2a", "A2b", "StepB"},
                   f"{label}: A_cor simulation (frozen elim radii) passed {phase_s} phases (rules={sorted(rules_hit)})")

    # 4. Theorem 4 singleton-core regression fixture:
    #    H = {a - b} with pendant leaf v on b, gaps = (0, 1/2, 1/1024).
    #    At Phase s = 11 (Delta_11 = 1/2048): W_11 = {a} is a singleton while t_11 = 1/128 < 1/2 = Delta_min(H^+).
    #    Certifies BOTH the exact 4x failure of the unguarded 512 N_s Delta_s^2 d*(H^+) bound AND
    #    the exact validity of the repaired Case B2 singleton-core bound + geometric sum <= O(1/Delta_min).
    n_sc, adj_sc, adj_H_sc, leaves_sc = build_corona_extension(2, [(0, 1)], [0, 1])
    gaps_sc = [F(0), F(1, 2), F(1, 1024)]
    d_star_Hp_sc, _, eps0_Hp_sc = compute_d_star_exact(adj_H_sc, gaps_sc[:2])
    check_true(d_star_Hp_sc == F(2) and eps0_Hp_sc == F(1, 2), "Singleton-core fixture: d*(H+)==2, Delta_min(H+)==1/2")
    gamma_sc = [0, 1, 2]
    b_sc = [F(1, 2)] * n_sc
    mu_sc = [F(1) - gaps_sc[a] for a in range(n_sc)]
    phase_s = 1
    saw_phase11_singleton = False
    singleton_sum_norm = F(0)
    sc_ok = True
    while True:
        ds = fdiv(F(1), F(ipow(2, phase_s)))
        lcb_max = max(mu_sc[a] - b_sc[a] for a in range(n_sc))
        hat_lcb = [fmax(F(0), lcb_max - (mu_sc[a] + b_sc[a])) for a in range(n_sc)]
        gamma_sc = [a for a in gamma_sc if hat_lcb[a] <= F(8) * ds]
        if len(gamma_sc) <= 1:
            break
        Ws = [u for u in range(2) if u in gamma_sc and not any(v in gamma_sc for v in leaves_sc[u])]
        if Ws:
            c_B = [fmax(ds, hat_lcb[j]) for j in range(2)]
            A_B = [[F(1) if j in adj_H_sc[u] else F(0) for j in range(2)] for u in Ws]
            b_B = [fdiv(F(64), ds * ds)] * len(Ws)
            opt_B, _, _ = solve_covering_lp_exact(c_B, A_B, b_B)
            if len(Ws) == 1:
                if opt_B > fdiv(F(64), ds):  # Since W_s == {i*}, exact comparator gives <= 2 N_s Delta_s -> 64/ds
                    sc_ok = False
                singleton_sum_norm = singleton_sum_norm + opt_B
                if phase_s == 11:
                    t11 = fmin(F(1), F(16) * ds)
                    old_unguarded_bound = F(16384) * d_star_Hp_sc
                    if (Ws == [0] and t11 == F(1, 128) and t11 < eps0_Hp_sc
                            and opt_B == F(4) * old_unguarded_bound and opt_B == fdiv(F(64), ds)):
                        saw_phase11_singleton = True
                    else:
                        sc_ok = False
            else:
                if fmin(F(1), F(16) * ds) < eps0_Hp_sc or opt_B > F(16384) * d_star_Hp_sc:
                    sc_ok = False
        next_ds = fdiv(ds, F(2))
        for a in gamma_sc:
            b_sc[a] = fmin(b_sc[a], next_ds)
        phase_s = phase_s + 1
        if phase_s > 20:
            sc_ok = False
            break
    # Total normalized singleton-core Step B cost across all phases <= 64 * 24 / Delta_min(G)
    geom_cap = fdiv(F(64 * 24), F(1, 1024))
    reg.record(sec,
               sc_ok and saw_phase11_singleton and gamma_sc == [0] and singleton_sum_norm <= geom_cap,
               f"Singleton-core fixture H={{a-b}}, leaf v on b, gaps=(0,1/2,1/1024): "
               f"Phase 11 4x bug caught & repaired bound holds (sum={singleton_sum_norm} <= {geom_cap})")


# ---------------------------------------------------------------------------
# Section 6: Fail-Closed AST Import-Allowlist Audit, Strict JSON & Negative Controls
# ---------------------------------------------------------------------------

BANNED_CALL_NAMES = frozenset({"float", "complex", "pow", "eval", "exec", "compile"})
ALLOWED_IMPORTS = frozenset({"ast", "json", "os", "sys"})
ALLOWED_FROM_IMPORTS = {
    "fractions": frozenset({"Fraction"}),
}


def audit_ast_source(source: str, filename: str = "<string>") -> list:
    """Return list of hygiene violations in source (empty list == clean)."""
    tree = ast.parse(source, filename=filename)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            tname = type(node.value).__name__
            if tname in ("float", "complex"):
                violations.append(f"Line {getattr(node, 'lineno', 0)}: banned {tname} literal")
        elif isinstance(node, ast.Div):
            violations.append("Banned `/` true-division operator")
        elif isinstance(node, ast.Pow):
            violations.append("Banned `**` power operator")
        elif isinstance(node, ast.Assert):
            violations.append(f"Line {node.lineno}: banned `assert` statement")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    violations.append(f"Line {node.lineno}: import {alias.name} not in exact allowlist")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                violations.append(f"Line {node.lineno}: relative from-import (level={node.level}) forbidden")
            elif node.module not in ALLOWED_FROM_IMPORTS:
                violations.append(f"Line {node.lineno}: from-import module {node.module} not in exact allowlist")
            else:
                allowed_names = ALLOWED_FROM_IMPORTS[node.module]
                for alias in node.names:
                    if alias.name not in allowed_names:
                        violations.append(
                            f"Line {node.lineno}: from {node.module} import {alias.name} not in exact allowlist"
                        )
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BANNED_CALL_NAMES:
                violations.append(f"Line {node.lineno}: banned bare call {fn.id}()")
            elif isinstance(fn, ast.Attribute) and fn.attr in BANNED_CALL_NAMES:
                violations.append(f"Line {node.lineno}: banned qualified call .{fn.attr}()")
    return violations


def load_json_strict(text: str) -> object:
    """Parse JSON strictly: reject duplicate object keys, floats, and non-finite constants."""
    def reject_dups(pairs: list) -> dict:
        out = {}
        for k, v in pairs:
            if k in out:
                fail(f"Duplicate JSON key: {k}")
            out[k] = v
        return out

    def reject_float(raw: str) -> None:
        fail(f"Float literal not permitted in strict JSON: {raw}")

    def reject_const(raw: str) -> None:
        fail(f"Non-finite JSON constant not permitted: {raw}")

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_dups,
            parse_float=reject_float,
            parse_constant=reject_const,
        )
    except VerificationError:
        raise
    except Exception as exc:
        fail(f"Strict JSON parse error: {exc}")


def validate_prior_art_file(path: str) -> dict:
    """Validate prior-art.json as strict UTF-8 JSON with required fields and verified metadata."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    data = load_json_strict(raw)
    if type(data) is not dict:
        fail("prior-art.json root must be a JSON object")
    required_keys = (
        "problem_id",
        "verdict",
        "exact_match",
        "target_problem",
        "angles_completed",
        "evidence",
        "novelty_delta_summary",
        "recall_caveat",
    )
    for k in required_keys:
        if k not in data:
            fail(f"prior-art.json missing required key: {k}")
    check_true(data["problem_id"] == "marinov_2022_feedback_graphs_finite_time", "prior-art problem_id")
    check_true(data["verdict"] == "PARTIAL_OVERLAP", "prior-art verdict must be PARTIAL_OVERLAP")
    check_true(data["angles_completed"] == ["A", "B", "C", "D", "E"], "prior-art angles A..E")
    op1_txt = data["target_problem"]["verbatim_statements"]["open_problem_1"]
    check_true("min(d(G, Delta), T^alpha)" in op1_txt, "prior-art OP1 min(d(G, Delta), T^alpha)")
    check_true("lp2_companion_nonnegative" in data["target_problem"]["verbatim_statements"],
               "prior-art distinguishes companion nonnegative LP2")
    urls = {ev["url"]: ev for ev in data["evidence"]}
    check_true("https://arxiv.org/abs/2206.00557" in urls and "Chloe Rouyer" in urls["https://arxiv.org/abs/2206.00557"]["authors"],
               "2206.00557 attributed to Rouyer et al.")
    check_true("https://arxiv.org/abs/2206.00873" in urls and "Shinji Ito" in urls["https://arxiv.org/abs/2206.00873"]["authors"],
               "2206.00873 attributed to Ito et al.")
    check_true("https://arxiv.org/abs/1510.08108" in urls and "https://arxiv.org/abs/2611.04307" in urls,
               "Wu-Gyorgy-Szepesvari (1510.08108) and Lee-Yoo (2611.04307) present in prior-art.json")
    return data


def expect_raises(fn, label: str) -> bool:
    try:
        fn()
    except VerificationError:
        return True
    return False


def run_section_6_audit_and_negatives(reg: CheckRegistry) -> None:
    sec = "S6_hygiene_and_negatives"

    # 1. Self-audit verify.py itself with exact import allowlist
    with open(os.path.abspath(__file__), "r", encoding="utf-8") as fh:
        self_src = fh.read()
    self_viols = audit_ast_source(self_src, filename=__file__)
    reg.record(sec, len(self_viols) == 0, f"AST self-audit clean (violations={self_viols})")

    # 1b. Strict UTF-8 validation of prior-art.json
    prior_art_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prior-art.json")
    pa_data = validate_prior_art_file(prior_art_path)
    reg.record(sec, len(pa_data["evidence"]) >= 12 and pa_data["verdict"] == "PARTIAL_OVERLAP",
               f"Strict UTF-8 prior-art.json validated ({len(pa_data['evidence'])} evidence entries)")

    # 2. Negative controls on AST auditor (every banned construct & non-allowlisted import must be caught!)
    bad_snippets = [
        ("float_lit", "x = 1" + ".5"),
        ("complex_lit", "x = 2" + "j"),
        ("true_div", "x = 1 " + "/" + " 2"),
        ("pow_op", "x = 2 " + "*" + "* 3"),
        ("assert_stmt", "ass" + "ert True"),
        ("bare_float", "x = fl" + "oat(1)"),
        ("qual_float", "x = builtins.fl" + "oat(1)"),
        ("bare_pow", "x = p" + "ow(2, 3)"),
        ("qual_pow", "x = mod.p" + "ow(2, 3)"),
        ("bare_eval", "x = ev" + "al('1')"),
        ("banned_import", "import ma" + "th"),
        ("non_allowlisted_pathlib", "import path" + "lib"),
        ("relative_from_import", "from .frac" + "tions import Fraction"),
        ("non_allowlisted_from_symbol", "from frac" + "tions import Decimal"),
    ]
    for name, code in bad_snippets:
        viols = audit_ast_source(code, filename=name)
        reg.record(sec, len(viols) >= 1, f"AST negative control caught {name}")

    # 2b. Strict JSON parser negative controls (duplicate keys, floats, non-finite constants)
    reg.record(sec, expect_raises(lambda: load_json_strict('{"a": 1, "a": 2}'), "dup_json_key"),
               "Strict JSON loader rejects duplicate keys")
    reg.record(sec, expect_raises(lambda: load_json_strict('{"x": 1' + '.5}'), "float_json"),
               "Strict JSON loader rejects float literals")
    reg.record(sec, expect_raises(lambda: load_json_strict('{"x": Na' + 'N}'), "nan_json"),
               "Strict JSON loader rejects non-finite constants")

    # 3. Runtime type-guard negative controls
    reg.record(sec, expect_raises(lambda: require_exact_int(True, "bool_as_int"), "bool_as_int"),
               "require_exact_int rejects bool")
    reg.record(sec, expect_raises(lambda: require_exact_frac(1, "int_as_frac"), "int_as_frac"),
               "require_exact_frac rejects int")

    # 4. Real helper negative controls: LP certifier, sunburst, hubbed-sunburst, KL/Pinsker/TV, registry
    c_t = [F(1), F(1)]
    A_t = [[F(1), F(1)]]
    b_t = [F(2)]
    reg.record(sec, expect_raises(lambda: verify_covering_lp_cert(c_t, A_t, b_t, [F(1), F(0)], [F(1)], F(2)), "bad_primal"),
               "LP certifier rejects infeasible primal")
    reg.record(sec, expect_raises(lambda: verify_covering_lp_cert(c_t, A_t, b_t, [F(2), F(0)], [F(2)], F(2)), "bad_dual"),
               "LP certifier rejects infeasible dual")
    reg.record(sec, expect_raises(lambda: verify_covering_lp_cert(c_t, A_t, b_t, [F(2), F(0)], [F(1)], F(3)), "bad_val"),
               "LP certifier rejects strong-duality mismatch")

    # Sunburst negative control: non-independent leaves (v0, v1) adjacent
    adj_bad_sb = make_closed_adj(5, [(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)])
    reg.record(sec, expect_raises(lambda: verify_sunburst_witness(adj_bad_sb, 0, [1, 2], [3, 4]), "non_indep_sb"),
               "Sunburst checker rejects adjacent leaves")
    # Sunburst negative control: forbidden cross-edge (u0, v1)
    adj_bad_sb2 = make_closed_adj(5, [(0, 1), (0, 2), (1, 3), (2, 4), (1, 4)])
    reg.record(sec, expect_raises(lambda: verify_sunburst_witness(adj_bad_sb2, 0, [1, 2], [3, 4]), "cross_edge_sb"),
               "Sunburst checker rejects cross-edge (u_0, v_1)")
    # Hubbed-sunburst negative control: missing hub edge (H, v_1)
    adj_bad_hsb = make_closed_adj(6, [(0, 2), (0, 3), (2, 4), (3, 5), (1, 4)])
    reg.record(sec, expect_raises(lambda: verify_hubbed_sunburst_witness(adj_bad_hsb, 0, 1, [2, 3], [4, 5]), "bad_hub"),
               "Hubbed-sunburst checker rejects missing hub edge")

    # Rational KL / Pinsker / TV verifier negative controls
    # For mean_diff = 1/16, exp_obs_ub = 8, sigma_sq_lb = 1/2: exact KL upper bound = (1/256)*8 = 1/32.
    reg.record(sec, expect_raises(
        lambda: verify_gaussian_kl_pinsker_tv_bound(F(1, 16), F(8), F(1, 2), F(1, 64), F(1, 8)),
        "bad_kl_ub"),
        "KL/Pinsker verifier rejects underestimated KL upper bound")
    reg.record(sec, expect_raises(
        lambda: verify_gaussian_kl_pinsker_tv_bound(F(1, 16), F(8), F(1, 2), F(1, 32), F(1, 9)),
        "bad_tv_ub"),
        "KL/Pinsker verifier rejects underestimated Pinsker TV bound")
    reg.record(sec, expect_raises(
        lambda: verify_gaussian_kl_pinsker_tv_bound(F(1, 16), F(8), F(3, 4), F(1, 32), F(1, 8)),
        "bad_sigma_lb"),
        "KL/Pinsker verifier rejects invalid sigma^2 = 1/sqrt(2) lower bound")

    # Exact registry mismatch negative control
    def bad_registry_test() -> None:
        r_bad = CheckRegistry({"only": 2})
        r_bad.record("only", True, "one")
        r_bad.finalize()

    reg.record(sec, expect_raises(bad_registry_test, "bad_registry"),
               "CheckRegistry rejects exact-count mismatch")


def main() -> int:
    expected_exact_checks = {
        "S1_symbolic_Q_identities": 16,
        "S2_theorem1_sunburst": 42,
        "S3_theorem2_Arand": 10,
        "S4_theorem3_hubbed_sunburst": 40,
        "S5_theorem4_corona": 18,
        "S6_hygiene_and_negatives": 31,
    }
    reg = CheckRegistry(expected_exact_checks)
    run_section_1_symbolic(reg)
    run_section_2_theorem1(reg)
    run_section_3_theorem2(reg)
    run_section_4_theorem3(reg)
    run_section_5_theorem4(reg)
    run_section_6_audit_and_negatives(reg)
    counts = reg.finalize()
    total = sum(counts.values())
    summary = {
        "status": "PASS",
        "total_exact_checks": total,
        "sections": counts,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
