#!/usr/bin/env python3
"""
Strictly zero-float exact verifier for:
  Refutation of Nie, Warmuth, Vishwanathan & Zhang (COLT 2013, PMLR 30:1076-1079)
  Conjecture 2 and Direct Hadamard Refutation of Conjecture 1 at t = Theta(sqrt(n)).

Uses ONLY exact integer (`int`) and exact rational (`fractions.Fraction`) arithmetic.
Enforces zero-float hygiene via AST self-audit, verifies prior-art.json, and scans
all deliverable files for forbidden host paths.
"""

import ast
import itertools
import json
import os
from fractions import Fraction


# ---------------------------------------------------------------------------
# 0. AST Self-Audit (Strictly Zero Floats) & Host-Path / JSON Hygiene
# ---------------------------------------------------------------------------

FORBIDDEN_MODULES = frozenset(
    {"math", "cmath", "numpy", "scipy", "torch", "mpmath", "decimal", "statistics"}
)
FORBIDDEN_CALLS = frozenset({"float", "complex"})


def ast_zero_float_audit(script_path: str) -> None:
    with open(script_path, "r", encoding="latin-1" if str(script_path).endswith(".pdf") else "utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=script_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(
                f"Forbidden float/complex literal {node.value!r} at line {node.lineno}"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    raise AssertionError(
                        f"Forbidden float-capable import {alias.name!r} at line {node.lineno}"
                    )
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_MODULES:
                raise AssertionError(
                    f"Forbidden float-capable import from {node.module!r} at line {node.lineno}"
                )
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise AssertionError(
                    f"Forbidden call {node.func.id}() at line {node.lineno}"
                )


def host_path_and_json_audit(directory: str) -> None:
    # Construct forbidden prefixes without embedding literal host paths in source.
    slash = "/"
    forbidden_prefixes = (
        slash + "Users" + slash,
        slash + "home" + slash,
        slash + "var" + slash,
        slash + "tmp" + slash,
    )
    required_files = ("proof.pdf", "verify.py", "prior-art.json")
    for fname in required_files:
        fpath = os.path.join(directory, fname)
        assert os.path.isfile(fpath), f"Missing required deliverable file: {fname}"
        with open(fpath, "r", encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8") as fh:
            text = fh.read()
        for prefix in forbidden_prefixes:
            if prefix in text:
                raise AssertionError(f"Forbidden host path prefix found in {fname}")
    pa_path = os.path.join(directory, "prior-art.json")
    with open(pa_path, "r", encoding="latin-1" if str(pa_path).endswith(".pdf") else "utf-8") as fh:
        data = json.load(fh)
    assert data.get("no_exact_duplicate_found_for_novel_claims") is True
    assert "open_status_verified" not in data


# ---------------------------------------------------------------------------
# 1. Exact Combinatorial & Linear-Algebra Primitives (Pure Integer / Fraction)
# ---------------------------------------------------------------------------

def sylvester_hadamard(k: int):
    r"""Exact Sylvester Hadamard matrix H_{2^k} = H_2^{\otimes k} as list of lists of +1/-1."""
    H = [[1]]
    for _ in range(k):
        H = [row + row for row in H] + [row + [-x for x in row] for row in H]
    return H


def verify_hadamard_and_normalized(H) -> None:
    n = len(H)
    assert all(len(row) == n for row in H)
    assert all(x in (-1, 1) for row in H for x in row)
    assert all(x == 1 for x in H[0]), "First row must be all +1"
    for i in range(n):
        for j in range(n):
            dot = sum(H[i][c] * H[j][c] for c in range(n))
            expected = n if i == j else 0
            assert dot == expected, f"Orthogonality failed at ({i},{j}): {dot} != {expected}"


def build_counterexample_H4():
    """Explicit Hall Class IV 16x16 Hadamard matrix H^{(4)} from Section 3.2."""
    H8 = sylvester_hadamard(3)
    perm = [2, 4, 1, 6, 0, 3, 5, 7]
    signs = [1, -1, -1, 1, -1, 1, -1, -1]
    B = [[H8[i][perm[j]] * signs[j] for j in range(8)] for i in range(8)]
    H = [H8[i] + H8[i] for i in range(8)] + [B[i] + [-x for x in B[i]] for i in range(8)]
    verify_hadamard_and_normalized(H)
    return H


def verify_primal_dual_certificate(U, cols, gamma: Fraction, y_int, w_int) -> None:
    """
    Certify exact equality min_{w in S^t} ||U_cols w||_inf == gamma via Lemma 2:
      - Dual: y_int in Z^m, ||y_int||_1 > 0, and min_{j in cols} (y_int^T U)_j >= gamma * ||y_int||_1.
      - Primal: w_int in Z_{>=0}^t, sum(w_int) > 0, and max_r |(U_cols w_int)_r| <= gamma * sum(w_int).
    """
    m = len(U)
    t = len(cols)
    assert len(y_int) == m and len(w_int) == t
    y_l1 = sum(abs(v) for v in y_int)
    assert y_l1 > 0
    min_dual_ip = min(sum(y_int[r] * U[r][c] for r in range(m)) for c in cols)
    assert Fraction(min_dual_ip, y_l1) >= gamma, (
        f"Dual check failed on {cols}: {Fraction(min_dual_ip, y_l1)} < {gamma}"
    )

    assert all(v >= 0 for v in w_int)
    w_sum = sum(w_int)
    assert w_sum > 0
    max_primal_row = max(
        abs(sum(U[r][cols[idx]] * w_int[idx] for idx in range(t))) for r in range(m)
    )
    assert Fraction(max_primal_row, w_sum) <= gamma, (
        f"Primal check failed on {cols}: {Fraction(max_primal_row, w_sum)} > {gamma}"
    )
    assert Fraction(min_dual_ip, y_l1) == gamma and Fraction(max_primal_row, w_sum) == gamma


def exact_binom(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    num = 1
    den = 1
    for i in range(1, k + 1):
        num *= n - k + i
        den *= i
    assert num % den == 0
    return num // den


# ---------------------------------------------------------------------------
# 2. Baseline Sanity Checks (n = 2, 4, 8 and Boundary t = 1, 2, n-1, n)
# ---------------------------------------------------------------------------

def verify_baseline_small_orders() -> None:
    # n = 2: H_hat_2 = [[1, -1]]
    H2 = sylvester_hadamard(1)
    verify_hadamard_and_normalized(H2)
    U2 = H2[1:]
    verify_primal_dual_certificate(U2, (0,), Fraction(1, 1), (1,), (1,))
    # For t = n = 2, ||U2 w||_inf >= 0 trivially, and w = (1/2, 1/2) attains 0:
    assert max(abs(U2[r][0] * 1 + U2[r][1] * 1) for r in range(1)) == 0

    # n = 4: H_hat_4 has gap_1 = 1, gap_2 = 1, gap_3 = 1/3, gap_4 = 0
    H4 = sylvester_hadamard(2)
    verify_hadamard_and_normalized(H4)
    U4 = H4[1:]
    # Every 2-subset has a constant row
    for cols in itertools.combinations(range(4), 2):
        assert any(abs(U4[r][cols[0]] + U4[r][cols[1]]) == 2 for r in range(3))
    # Every 3-subset has exact value 1/3 (Parseval lower bound sqrt((4-3)/(3*3)) = 1/3)
    for cols in itertools.combinations(range(4), 3):
        # Uniform w = (1,1,1)/3 achieves 1/3; dual is the sign of the uniform row sums!
        sums = [sum(U4[r][c] for c in cols) for r in range(3)]
        assert all(abs(s) == 1 for s in sums)
        verify_primal_dual_certificate(U4, cols, Fraction(1, 3), tuple(sums), (1, 1, 1))

    # n = 8: H_hat_8 has gap_3 = 1, gap_4 = 1/2, gap_7 = 1/7
    H8 = sylvester_hadamard(3)
    verify_hadamard_and_normalized(H8)
    U8 = H8[1:]
    for cols in itertools.combinations(range(8), 3):
        assert any(abs(sum(U8[r][c] for c in cols)) == 3 for r in range(7))
    # t = 4 witness (0, 1, 2, 4) achieves 1/2 (Wait: 0,1,2,4 are affine-independent in F_2^3!)
    # Check primal = 1/2 with uniform (1,1,1,1); dual: sum of rows where sum is +2 vs -2?
    # For (0,1,2,4), every row has sum in {-2, 0, +2}; specifically 3 rows of +2, 1 row of -2:
    # Let's check exact primal and dual for (0,1,2,4):
    sums_8_4 = [sum(U8[r][c] for c in (0, 1, 2, 4)) for r in range(7)]
    y_8_4 = tuple(1 if s == 2 else (-1 if s == -2 else 0) for s in sums_8_4)
    verify_primal_dual_certificate(U8, (0, 1, 2, 4), Fraction(1, 2), y_8_4, (1, 1, 1, 1))
    # t = 7: every 7-subset has exact value 1/7 (Parseval sqrt(1/(7*7)) = 1/7)
    for cols in itertools.combinations(range(8), 7):
        sums = [sum(U8[r][c] for c in cols) for r in range(7)]
        assert all(abs(s) == 1 for s in sums)
        verify_primal_dual_certificate(U8, cols, Fraction(1, 7), tuple(sums), (1,) * 7)


# ---------------------------------------------------------------------------
# 3. Theorem 1: Explicit n = 16 Counterexample (Both Proof A and Proof B)
# ---------------------------------------------------------------------------

ORBITS_T4 = [
    ((0, 1, 2, 3), 224, Fraction(1, 1), (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 1, 0)),
    ((0, 1, 2, 4), 672, Fraction(1, 1), (0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0), (0, 0, 1, 0)),
    ((0, 1, 2, 7), 112, Fraction(1, 2), (0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1), (1, 1, 1, 1)),
    ((0, 1, 2, 8), 672, Fraction(1, 1), (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 1, 0)),
    ((0, 1, 2, 15), 112, Fraction(1, 1), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0), (0, 0, 1, 0)),
    ((0, 1, 8, 9), 28, Fraction(1, 1), (0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), (0, 1, 0, 0)),
]

ORBITS_T6 = [
    ((0, 1, 2, 3, 4, 5), 448, Fraction(1, 1), (0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0)),
    ((0, 1, 2, 3, 4, 7), 1344, Fraction(1, 2), (0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 0, 0, -1, 1), (1, 1, 1, 0, 0, 1)),
    ((0, 1, 2, 3, 4, 8), 2688, Fraction(1, 2), (0, 0, 1, 1, 0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 0), (1, 1, 1, 1, 2, 2)),
    ((0, 1, 2, 3, 4, 10), 448, Fraction(5, 9), (1, 0, 0, 2, 0, -1, -1, 0, 0, -2, -2, 0, 0, 0, 0), (1, 1, 2, 1, 2, 2)),
    ((0, 1, 2, 3, 4, 12), 896, Fraction(3, 7), (0, 0, 2, 0, 0, 0, -1, 0, 0, -2, 0, 0, 1, 0, 1), (1, 1, 1, 1, 1, 2)),
    ((0, 1, 2, 3, 7, 11), 448, Fraction(3, 7), (0, -1, 0, 2, 0, 0, 0, -1, 0, 0, -2, 0, 0, -1, 0), (1, 1, 1, 1, 2, 1)),
    ((0, 1, 2, 3, 8, 9), 336, Fraction(1, 1), (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0)),
    ((0, 1, 2, 4, 8, 9), 672, Fraction(1, 2), (1, 1, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0), (1, 1, 2, 2, 1, 1)),
    ((0, 1, 2, 4, 8, 10), 336, Fraction(1, 2), (1, 0, 0, 1, 0, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0), (1, 2, 1, 2, 1, 1)),
    ((0, 1, 2, 7, 8, 9), 336, Fraction(1, 2), (0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1), (0, 0, 1, 1, 1, 1)),
    ((0, 1, 2, 8, 9, 10), 56, Fraction(1, 1), (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0)),
]

ORBITS_T10 = [
    ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), 1344, Fraction(2, 7), (0, 0, 0, 2, 0, 2, 0, -1, 0, -3, 0, 0, -3, -2, 1), (3, 9, 8, 2, 4, 6, 4, 6, 5, 9)),
    ((0, 1, 2, 3, 4, 5, 6, 7, 8, 15), 448, Fraction(1, 3), (0, 0, 1, 0, 1, 1, 0, -1, 0, -3, 0, 0, -1, 0, 1), (0, 1, 1, 1, 1, 1, 1, 1, 3, 2)),
    ((0, 1, 2, 3, 4, 5, 6, 8, 9, 10), 448, Fraction(1, 3), (1, 1, -1, 2, 0, 0, 0, 0, 0, -2, 0, 0, -2, 0, 0), (2, 1, 1, 0, 2, 2, 0, 0, 1, 3)),
    ((0, 1, 2, 3, 4, 5, 6, 8, 9, 11), 2688, Fraction(3, 11), (0, 1, 0, 2, -1, 0, 1, -1, 0, -2, 1, 0, -1, -1, 0), (3, 4, 2, 3, 6, 6, 4, 5, 4, 7)),
    ((0, 1, 2, 3, 4, 5, 6, 8, 9, 14), 896, Fraction(1, 4), (0, 0, 0, 0, 0, 2, 0, 0, 0, -2, 0, -1, -1, -1, 1), (2, 3, 2, 2, 4, 4, 3, 4, 3, 5)),
    ((0, 1, 2, 3, 4, 5, 7, 8, 9, 13), 448, Fraction(1, 4), (0, 2, 0, 0, 0, 0, 0, -1, 2, -1, 0, 0, -1, 0, 1), (1, 1, 2, 2, 2, 2, 2, 1, 1, 2)),
    ((0, 1, 2, 3, 4, 5, 8, 9, 10, 11), 336, Fraction(1, 3), (0, 1, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 0, 4, 1, 1, 1, 1)),
    ((0, 1, 2, 3, 4, 5, 8, 9, 10, 12), 672, Fraction(1, 3), (0, 1, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0), (2, 1, 6, 2, 3, 2, 2, 3, 0, 3)),
    ((0, 1, 2, 3, 4, 5, 8, 9, 10, 13), 336, Fraction(1, 3), (0, 1, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0), (1, 2, 2, 2, 0, 1, 1, 0, 0, 3)),
    ((0, 1, 2, 3, 4, 5, 8, 9, 11, 12), 336, Fraction(1, 3), (0, 1, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0), (1, 1, 4, 3, 3, 0, 3, 3, 1, 5)),
    ((0, 1, 2, 3, 4, 8, 9, 10, 11, 12), 56, Fraction(1, 3), (0, 1, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 1, 2, 1, 2, 2, 1, 0, 3)),
]


def compute_automorphism_group(U):
    """Find and verify all 2688 signed-row-preserving column permutations of U = H_hat^{(4)}."""
    # Construct AGL(3, 2) of order 1344
    gl3 = []
    for cols in itertools.permutations(range(1, 8), 3):
        if (cols[0] ^ cols[1]) != cols[2]:
            mp = [0] * 8
            for x in range(8):
                v = 0
                if x & 1:
                    v ^= cols[0]
                if x & 2:
                    v ^= cols[1]
                if x & 4:
                    v ^= cols[2]
                mp[x] = v
            gl3.append(mp)
    assert len(gl3) == 168
    agl3 = [[x ^ b for x in mp] for mp in gl3 for b in range(8)]
    assert len(agl3) == 1344

    row_set = set()
    for row in U:
        row_set.add(tuple(row))
        row_set.add(tuple(-x for x in row))
    assert len(row_set) == 30

    autos = []
    for p in agl3:
        for r_star in range(7, 15):
            for sgn in (1, -1):
                f = [
                    0 if (U[7][p[j]] * U[r_star][j] * sgn == 1) else 1
                    for j in range(8)
                ]
                pi = [p[j] + 8 * f[j] for j in range(8)] + [
                    p[j] + 8 * (1 - f[j]) for j in range(8)
                ]
                # Full exact verification across ALL 15 rows of U!
                if all(tuple(U[r][pi[j]] for j in range(16)) in row_set for r in range(15)):
                    autos.append(tuple(pi))
    assert len(autos) == 2688
    assert len(set(autos)) == 2688
    return autos


def verify_theorem_1() -> None:
    # 1. Sylvester H_16 benchmarks
    H16 = sylvester_hadamard(4)
    verify_hadamard_and_normalized(H16)
    Hhat16 = H16[1:]
    # Confirm val_D(Hhat16) = 0
    assert all(sum(row) == 0 for row in Hhat16)
    # Confirm t = 4: every 4-subset has a constant row -> gap_4(Hhat16) = 1
    for cols in itertools.combinations(range(16), 4):
        assert any(abs(sum(Hhat16[r][c] for c in cols)) == 4 for r in range(15))
    # Confirm t = 6 Maiorana-McFarland bent witness achieves exact Parseval bound 1/3
    bent6 = tuple(
        i for i in range(16) if ((((i >> 3) & 1) * ((i >> 1) & 1)) ^ (((i >> 2) & 1) * (i & 1))) == 1
    )
    assert bent6 == (5, 7, 10, 11, 13, 14)
    sums_b6 = [sum(Hhat16[r][c] for c in bent6) for r in range(15)]
    assert all(abs(s) == 2 for s in sums_b6)
    # Exact dual: y_r = sign(sum_r) gives ||y||_1 = 15, (y^T Hhat16)_c = 5 for all c in bent6 -> 5/15 = 1/3!
    y_b6 = tuple(1 if s == 2 else -1 for s in sums_b6)
    verify_primal_dual_certificate(Hhat16, bent6, Fraction(1, 3), y_b6, (1,) * 6)

    # Confirm t = 10 complementary bent witness achieves exact Parseval bound 1/5
    bent10 = tuple(i for i in range(16) if i not in bent6)
    assert bent10 == (0, 1, 2, 3, 4, 6, 8, 9, 12, 15)
    sums_b10 = [sum(Hhat16[r][c] for c in bent10) for r in range(15)]
    assert all(abs(s) == 2 for s in sums_b10)
    y_b10 = tuple(1 if s == 2 else -1 for s in sums_b10)
    verify_primal_dual_certificate(Hhat16, bent10, Fraction(1, 5), y_b10, (1,) * 10)

    # 2. Explicit counterexample U = H_hat^{(4)}
    H4_mat = build_counterexample_H4()
    U = H4_mat[1:]
    assert all(sum(row) == 0 for row in U), "val_D(U) must be 0"

    # Proof A: Independent exhaustive zero-bent check over all C(16, 6) = 8008 subsets!
    # (Also implies zero bent-10 subsets since each row sums to 0, verified explicitly too.)
    min_max_rowsum_6 = 16
    for cols in itertools.combinations(range(16), 6):
        mx = max(abs(sum(U[r][c] for c in cols)) for r in range(15))
        if mx < min_max_rowsum_6:
            min_max_rowsum_6 = mx
    assert min_max_rowsum_6 == 4, f"Expected min max|rowsum| == 4 (> 2), got {min_max_rowsum_6}"

    min_max_rowsum_10 = 16
    for cols in itertools.combinations(range(16), 10):
        mx = max(abs(sum(U[r][c] for c in cols)) for r in range(15))
        if mx < min_max_rowsum_10:
            min_max_rowsum_10 = mx
    assert min_max_rowsum_10 == 4, f"Expected min max|rowsum| == 4 (> 2), got {min_max_rowsum_10}"

    # Proof B: Full 2688-automorphism group orbit partition + exact primal-dual certification!
    autos = compute_automorphism_group(U)

    for t, orbit_table, expected_min in (
        (4, ORBITS_T4, Fraction(1, 2)),
        (6, ORBITS_T6, Fraction(3, 7)),
        (10, ORBITS_T10, Fraction(1, 4)),
    ):
        covered = set()
        min_val = Fraction(2, 1)
        for rep, expected_size, gamma, y_int, w_int in orbit_table:
            verify_primal_dual_certificate(U, rep, gamma, y_int, w_int)
            orb = {tuple(sorted(pi[j] for j in rep)) for pi in autos}
            assert len(orb) == expected_size, (
                f"t={t} rep={rep}: expected orbit size {expected_size}, got {len(orb)}"
            )
            assert covered.isdisjoint(orb), f"Overlapping orbits at t={t} rep={rep}"
            covered |= orb
            if gamma < min_val:
                min_val = gamma
        total_subsets = exact_binom(16, t)
        assert len(covered) == total_subsets, (
            f"t={t}: covered {len(covered)} != C(16,{t})={total_subsets}"
        )
        assert min_val == expected_min

    # Strict refutation inequalities of Theorem 1:
    assert Fraction(3, 7) > Fraction(1, 3)
    assert Fraction(1, 4) > Fraction(1, 5)


# ---------------------------------------------------------------------------
# 4. Theorem 2: Order-16 Hadamard Equivalence Class Sanity Check
# ---------------------------------------------------------------------------

def row_quad_count(H) -> int:
    n = len(H)
    cnt = 0
    for a, b, c, d in itertools.combinations(range(n), 4):
        ra, rb, rc, rd = H[a], H[b], H[c], H[d]
        p0 = ra[0] * rb[0] * rc[0] * rd[0]
        if all(ra[j] * rb[j] * rc[j] * rd[j] == p0 for j in range(1, n)):
            cnt += 1
    return cnt


def verify_theorem_2() -> None:
    """
    Verify on explicit representatives of four distinct Hall classes of order 16
    (row-quadruple counts 140, 76, 44, 28) that Sylvester (140) is the ONLY one
    with gap_4 == 1, while every non-Sylvester representative has a 4-subset
    without a constant row (gap_4 <= 1/2 < 1), illustrating Proposition 2.1.
    """
    H8 = sylvester_hadamard(3)
    specs = [
        ("Class I (Sylvester)", [0, 1, 2, 3, 4, 5, 6, 7], [1] * 8, 140, True),
        ("Class II", [0, 1, 2, 3, 4, 5, 7, 6], [1] * 8, 76, False),
        ("Class III", [0, 1, 2, 3, 4, 6, 7, 5], [1] * 8, 44, False),
        ("Class IV", [2, 4, 1, 6, 0, 3, 5, 7], [1, -1, -1, 1, -1, 1, -1, -1], 28, False),
    ]
    for name, perm, signs, expected_quads, expect_all_const4 in specs:
        B = [[H8[i][perm[j]] * signs[j] for j in range(8)] for i in range(8)]
        H = [H8[i] + H8[i] for i in range(8)] + [B[i] + [-x for x in B[i]] for i in range(8)]
        verify_hadamard_and_normalized(H)
        assert row_quad_count(H) == expected_quads, f"{name} quad count mismatch"
        U = H[1:]
        no_const4_witness = None
        for cols in itertools.combinations(range(16), 4):
            if all(abs(sum(U[r][c] for c in cols)) < 4 for r in range(15)):
                no_const4_witness = cols
                break
        if expect_all_const4:
            assert no_const4_witness is None
        else:
            assert no_const4_witness is not None
            # Uniform weight w = (1/4, 1/4, 1/4, 1/4) certifies gap_4(U) <= 1/2 < 1!
            mx = max(abs(sum(U[r][c] for c in no_const4_witness)) for r in range(15))
            assert Fraction(mx, 4) <= Fraction(1, 2) < Fraction(1, 1)


# ---------------------------------------------------------------------------
# 5. Theorem 3: Exact Gold-Map Walsh Sums over GF(2^m) (Even & Odd k)
# ---------------------------------------------------------------------------

def gf_mul(a: int, b: int, m: int, poly: int) -> int:
    res = 0
    for _ in range(m):
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & (1 << m):
            a ^= poly
    return res


def gf_trace(x: int, m: int, poly: int) -> int:
    acc = x
    cur = x
    for _ in range(m - 1):
        cur = gf_mul(cur, cur, m, poly)
        acc ^= cur
    assert acc in (0, 1)
    return acc


def verify_theorem_3() -> None:
    # Primitive polynomials over F_2 for m = 2, 3, 4, 5 (and trivial m = 1)
    polys = {
        1: 0b11,       # x + 1
        2: 0b111,      # x^2 + x + 1
        3: 0b1011,     # x^3 + x + 1
        4: 0b10011,    # x^4 + x + 1
        5: 0b100101,   # x^5 + x^2 + 1
    }
    for m, poly in polys.items():
        q = 1 << m
        # Verify GF(2^m) trace is nontrivial and Galois-invariant: Tr(z^2) == Tr(z)
        traces = [gf_trace(x, m, poly) for x in range(q)]
        assert sum(traces) == q // 2
        for x in range(q):
            assert gf_trace(gf_mul(x, x, m, poly), m, poly) == traces[x]

        # Verify Gold cube map x -> x^3 and exact Walsh sums W(a, b)
        cubes = [gf_mul(gf_mul(x, x, m, poly), x, m, poly) for x in range(q)]
        max_w = 0
        for a in range(q):
            for b in range(q):
                if a == 0 and b == 0:
                    continue
                s = 0
                for x in range(q):
                    val = gf_mul(a, x, m, poly) ^ gf_mul(b, cubes[x], m, poly)
                    s += -1 if traces[val] else 1
                if abs(s) > max_w:
                    max_w = abs(s)
        # Even k = 2m: t = q = sqrt(n), bound_sq = 2*q (odd m) or 4*q (even m)
        bound_sq_even = (2 * q) if (m % 2 == 1) else (4 * q)
        assert max_w * max_w <= bound_sq_even, f"Gold bound failed at m={m}"
        # Equivalently (max_w / t)^2 <= 2/t (odd m) or 4/t (even m)
        gap_sq_even = Fraction(max_w * max_w, q * q)
        assert gap_sq_even <= Fraction(2 if m % 2 == 1 else 4, q)

        # Odd k = 2m + 1: ACTUALLY construct the doubled column set T_odd in H_hat_{2^{2m+1}}
        # and verify EVERY row sum directly for m <= 3 (k = 3, 5, 7; n_odd = 8, 32, 128)!
        t_odd = 2 * q
        if m <= 3:
            n_even = q * q
            n_odd = 2 * n_even
            # Even Gold columns: z(x) = (x, x^3) -> index (x << m) | cubes[x] in [0, n_even)
            even_cols = [(x << m) | cubes[x] for x in range(q)]
            assert len(set(even_cols)) == q
            # Doubled column set T_odd = even_cols U {n_even + c : c in even_cols}
            odd_cols = even_cols + [n_even + c for c in even_cols]
            assert len(set(odd_cols)) == t_odd
            H_odd = sylvester_hadamard(2 * m + 1)
            max_odd_sum = 0
            for r in range(1, n_odd):
                row_sum = sum(H_odd[r][c] for c in odd_cols)
                if r >= n_even:
                    # Middle row (r = n_even) and all bottom-block rows MUST cancel identically to 0!
                    assert row_sum == 0, f"Doubled odd-k row {r} did not cancel: {row_sum}"
                else:
                    if abs(row_sum) > max_odd_sum:
                        max_odd_sum = abs(row_sum)
            assert max_odd_sum == 2 * max_w
            gap_sq_odd = Fraction(max_odd_sum * max_odd_sum, t_odd * t_odd)
            assert gap_sq_odd <= Fraction(4 if m % 2 == 1 else 8, t_odd)
            assert gap_sq_odd <= Fraction(8, t_odd)
        # Universal bound for all k >= 2: gap^2 <= 8 / t
        assert gap_sq_even <= Fraction(8, q)
        assert Fraction(max_w * max_w, q * q) <= Fraction(8, t_odd)


# ---------------------------------------------------------------------------
# 6. Theorem 4: Exact Rational Certification of Constants, Lemmas & Boundary Tests
# ---------------------------------------------------------------------------

def exact_e_brackets():
    """
    Certify exact rational lower and upper brackets for e = sum_{j>=0} 1/j!
    using finite Taylor partial sums + geometric remainder bound.
    """
    N = 12
    fact = 1
    s = Fraction(0, 1)
    for j in range(N + 1):
        if j > 0:
            fact *= j
        s += Fraction(1, fact)
    # Remainder sum_{j>=N+1} 1/j! < (1/(N+1)!) * (1 / (1 - 1/(N+2))) = (N+2)/((N+1)*(N+1)!)
    e_lo = s
    e_hi = s + Fraction(N + 2, (N + 1) * fact * (N + 1))
    assert Fraction(5, 2) < e_lo < e_hi < Fraction(28, 10)
    return e_lo, e_hi


def exact_ln2_brackets():
    """
    Certify exact rational brackets for ln(2) = 2 * sum_{m>=0} 1 / ((2m+1) * 3^{2m+1})
    (identity ln((1+z)/(1-z)) at z = 1/3).
    """
    M = 12
    s = Fraction(0, 1)
    pow3 = 3
    for m in range(M):
        s += Fraction(2, (2 * m + 1) * pow3)
        pow3 *= 9
    # Tail: sum_{m>=M} 2 / ((2m+1) 3^{2m+1}) <= (2 / ((2M+1) 3^{2M+1})) * (1 / (1 - 1/9))
    tail_hi = Fraction(2, (2 * M + 1) * pow3) * Fraction(9, 8)
    ln2_lo = s
    ln2_hi = s + tail_hi
    assert Fraction(6931, 10000) < ln2_lo < ln2_hi < Fraction(7, 10)
    return ln2_lo, ln2_hi


def verify_theorem_4_inequalities_and_adversarial() -> None:
    e_lo, e_hi = exact_e_brackets()
    ln2_lo, ln2_hi = exact_ln2_brackets()

    # --- Lemma 4.1: Exact balanced-to-Rademacher ratio > 1/8 for concrete n = 64, 128 ---
    for n, t in ((64, 8), (64, 10), (128, 16)):
        assert n >= 64 and n % 2 == 0 and t % 2 == 0 and t * t <= 2 * n
        denom = exact_binom(n, n // 2)
        pow2t = 1 << t
        min_ratio = Fraction(10, 1)
        for r in range(t + 1):
            ratio = Fraction(pow2t * exact_binom(n - t, n // 2 - r), denom)
            if ratio < min_ratio:
                min_ratio = ratio
        # Must exceed e^{-2} > 1/8 (certified in exact direction: min_ratio > 1/e_lo^2? Wait:
        # to prove min_ratio >= e^{-2}, compare against UPPER bound 1/e_lo^2! And prove 1/e_hi^2 > 1/8!)
        assert min_ratio > Fraction(1, 1) / (e_lo * e_lo), (
            f"Balanced ratio at n={n},t={t}: {min_ratio} not > e^{{-2}}"
        )
        assert Fraction(1, 1) / (e_hi * e_hi) > Fraction(1, 8)
        assert min_ratio > Fraction(1, 8)

    # --- Lemma 4.2 scalar inequalities in exact rational direction ---
    # 1) e_lo > 5/2 => tanh(1/2) = (e - 1)/(e + 1) > (5/2 - 1)/(5/2 + 1) = 3/7 > 3/8 = (3/4)*(1/2)
    tanh_half_lo = (e_lo - 1) / (e_lo + 1)
    assert tanh_half_lo > Fraction(3, 7) > Fraction(3, 8)
    # 2) Subcase 2a exponent: 64 * ln(2) < 288 (use UPPER bound ln2_hi!)
    assert 64 * ln2_hi < 288
    # 3) Case 1 Paley-Zygmund prefactor: 3/16 > 1/8; Subcase 2a: 1/4 > 1/8; Subcase 2b: 3/8 > 1/8
    assert Fraction(3, 16) > Fraction(1, 8)
    assert Fraction(1, 4) > Fraction(1, 8)
    assert Fraction(3, 8) > Fraction(1, 8)
    # 4) Subcase 2b tilt arithmetic: -12*8 + (3/8)*64 = -72, and -72 * 4 = -288
    assert -12 * 8 + Fraction(3, 8) * 64 == -72
    assert -72 * 4 == -288

    # --- Adversarial & boundary concrete tests of Lemma 4.2 exact Rademacher tail ---
    # Compute EXACT probability Pr[|sum w_j xi_j| >= eps] over all 2^t signs for t <= 12
    # spanning Case 1 (||w||_2 >= 2 eps), Subcase 2a (head >= eps), and Subcase 2b (spread weights)!
    adversarial_cases = [
        # Case 1 (concentrated / boundary vertex w = (1, 0, ...))
        ("Case 1 vertex", [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)], Fraction(1, 2)),
        # Case 1 (two-point support)
        ("Case 1 two-point", [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1)], Fraction(1, 4)),
        # Subcase 2a / 2b boundary (uniform on t = 8, eps = 1/4: ||w||_2^2 = 1/8 < 4*1/16 = 1/4)
        ("Case 2 uniform t=8", [Fraction(1, 8)] * 8, Fraction(1, 4)),
        # Case 2 skewed (one heavy + uniform tail, t = 10, eps = 1/5)
        ("Case 2 skewed t=10", [Fraction(1, 5)] + [Fraction(4, 45)] * 9, Fraction(1, 5)),
        # Case 2 uniform t=12, eps = 1/3 (L = 4/3, high tail!)
        ("Case 2 uniform t=12", [Fraction(1, 12)] * 12, Fraction(1, 3)),
    ]
    for label, w, eps in adversarial_cases:
        t = len(w)
        assert sum(w) == 1 and all(x >= 0 for x in w)
        assert Fraction(0, 1) < eps <= Fraction(1, 2)
        hits = 0
        total = 1 << t
        for mask in range(total):
            z = Fraction(0, 1)
            for j in range(t):
                z += w[j] if ((mask >> j) & 1) else -w[j]
            if abs(z) >= eps:
                hits += 1
        exact_prob = Fraction(hits, total)
        # Lemma 4.2 lower bound: (1/8) * exp(-288 * eps^2 * t).
        # Certify upper bracket of RHS using exp(-x) <= 1 / (1 + x) for x >= 0!
        L = eps * eps * t
        rhs_upper_bound = Fraction(1, 8) / (1 + 288 * L)
        assert exact_prob >= rhs_upper_bound, (
            f"Lemma 4.2 failed on {label}: exact={exact_prob} < {rhs_upper_bound}"
        )

    # --- Explicit Exact Subcase 2b Tilted Tail Check (uniform weights t = 16384, eps = 1/128) ---
    # Verify that this instance truly falls in Subcase 2b:
    #   ||w||_2^2 = 1/t = 1/16384 < 4*eps^2 = 4/16384 (Case 2) AND
    #   head threshold 1/(64*eps) = 2 => w_j = 1/16384 < 1/(64*eps*t) = 1/8192? Wait:
    #   for uniform w_j = 1/t, max_j w_j = 1/16384 < eps/4 = 1/512, and sum of heavy coords is 0 < eps (Subcase 2b!).
    t_2b = 16384
    eps_2b = Fraction(1, 128)
    assert Fraction(1, t_2b) < 4 * eps_2b * eps_2b  # strictly Case 2
    assert Fraction(1, t_2b) < eps_2b / 4  # strictly zero heavy coordinates -> Subcase 2b!
    # Exact Rademacher sum S = (2*k - t_2b) / t_2b; |S| >= eps_2b <=> |2*k - t_2b| >= t_2b * eps_2b = 128
    # <=> k <= (16384 - 128)//2 = 8128 or k >= 8256. Compute exact integer binomial tail in O(t_2b):
    cutoff_k = (t_2b - int(t_2b * eps_2b)) // 2  # 8128
    binom_val = 1
    half_tail = 0
    for k_idx in range(cutoff_k + 1):
        half_tail += binom_val
        binom_val = (binom_val * (t_2b - k_idx)) // (k_idx + 1)
    exact_hits_2b = 2 * half_tail
    L_2b = eps_2b * eps_2b * t_2b  # == 1
    assert L_2b == Fraction(1, 1)
    # Compare exact_prob_2b = exact_hits_2b / 2^{t_2b} >= (1/8) * exp(-288)
    # Using strict upper bracket exp(-288) < 1 / (1 + 288) = 1/289 (even stronger: 1 / 2^{288} < exp(-288)? No, 2 < e so e^{-288} < 2^{-288}!):
    # Wait: 2 < e => 1/e^288 < 1/2^288! So proving exact_prob_2b >= (1/8) * 2^{-288} strictly certifies exact_prob_2b > (1/8) * e^{-288}!
    assert exact_hits_2b * (1 << 291) >= (1 << t_2b), "Exact Subcase 2b tilted tail check failed!"

    # --- Theorem 4 union-bound constant inequalities (exact integer / rational) ---
    # 1) 80 * 2^{3/4} < 135  <=>  80^4 * 8 < 135^4
    assert (80 ** 4) * 8 < 135 ** 4
    # 2) 135 < 64^{5/4}  <=>  135^4 < 64^5
    assert 135 ** 4 < 64 ** 5
    # 3) 3 * sqrt(2) < 9/2  <=>  18 < 81/4
    assert 18 < Fraction(81, 4)
    # 4) 45 * ln(2) > 4 (use LOWER bound ln2_lo!)
    assert 45 * ln2_lo > 4
    # 5) Union-bound threshold at k = 45:
    #    (9/2) / (63/4096) == 2048/7; need (2048/7) * 45 * ln2_hi < 2^{14} < 2^{72/5}
    assert Fraction(9, 2) / Fraction(63, 4096) == Fraction(2048, 7)
    assert Fraction(2048, 7) * 45 * ln2_hi < (1 << 14)
    # 6) Derivative positivity for k >= 45: (8/25) * 2^{14} > 2048/7
    assert Fraction(8, 25) * (1 << 14) > Fraction(2048, 7)
    # 7) eps < 1/40 < 1/2 for k >= 45: ln(n) / sqrt(n) < 1 at k = 45 (45 * ln2_hi < 2^{22})
    assert 45 * ln2_hi < (1 << 22)
    # 8) Ratio > 1 for k >= 74000:
    #    gap_t(U) / gap_t(H_hat) >= sqrt(ln n) / (160 sqrt(2)) > 1 <=> ln(n) > 51200
    assert (160 ** 2) * 2 == 51200
    assert 74000 * ln2_lo > 51200  # Use LOWER bound ln2_lo in the logically required direction!


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ast_zero_float_audit(os.path.abspath(__file__))
    print("[PASS] AST zero-float self-audit (zero float literals, float(), or float libs)")

    host_path_and_json_audit(here)
    print("[PASS] Host-path scan & prior-art.json validity audit")

    verify_baseline_small_orders()
    print("[PASS] Baseline sanity checks (Sylvester n=2, 4, 8 and boundary t)")

    verify_theorem_1()
    print("[PASS] Theorem 1: Explicit n=16 refutation (Proof A zero-bent + Proof B 2688-auto 11-orbit exact certificates: 3/7 > 1/3 at t=6, 1/4 > 1/5 at t=10)")

    verify_theorem_2()
    print("[PASS] Theorem 2: Order-16 Hadamard trade-off verified across Hall Classes I-IV (quads 140, 76, 44, 28)")

    verify_theorem_3()
    print("[PASS] Theorem 3: Exact Gold-map Walsh sums over GF(2^m) (m=1..5, even & odd k)")

    verify_theorem_4_inequalities_and_adversarial()
    print("[PASS] Theorem 4: Exact rational brackets, Lemma 4.1-4.3 & union-bound/ratio thresholds, plus adversarial Rademacher tail tests")

    print("ALL CHECKS PASSED (ZERO FLOATS, EXIT 0).")


if __name__ == "__main__":
    main()
