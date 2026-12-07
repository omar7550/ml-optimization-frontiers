#!/usr/bin/env python3
"""Exact rational machine verifier for Fissler & Ziegel (arXiv:1503.08123v3,
Section 2.1, p. 6; companion preprint to Ann. Stat. 44(4):1680-1707, 2016)
Open Question on Oriented Strict Identification Functions.

Scope: Certifies the encoded exact rational arithmetic over Q across Theorems 1-4
(including the discrete 4-corner cancellation algebra on a specified sampled
rational vector field); does not read or audit proof.md or prior-art.json.

Pure Python 3 stdlib only. Zero floats, zero complex numbers, zero `assert`
statements, zero raw int/int true divisions (100% of checks execute under
`python3 -I -O verify.py`).
"""

from __future__ import annotations

import ast
from fractions import Fraction
import itertools
from pathlib import Path
import sys


class VerificationError(RuntimeError):
    """Raised when any mathematical verification check or guard fails."""


CHECKS_PASSED = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS_PASSED
    if type(cond) is not bool:
        raise VerificationError(f"Non-bool condition in check ({type(cond).__name__}): {msg}")
    if not cond:
        raise VerificationError(f"CHECK FAILED: {msg}")
    CHECKS_PASSED += 1


def expect_error(fn, exc_type, msg: str) -> None:
    """Negative control: verify `fn()` raises `exc_type`."""
    try:
        fn()
    except exc_type:
        check(exc_type is not None, f"negative control caught {exc_type.__name__}: {msg}")
        return
    except Exception as exc:
        raise VerificationError(
            f"Negative control expected {exc_type.__name__} but got {type(exc).__name__}: {msg}"
        ) from exc
    raise VerificationError(f"Negative control did NOT raise {exc_type.__name__}: {msg}")


# ---------------------------------------------------------------------------
# Fail-closed exact scalar, vector, and matrix primitives
# ---------------------------------------------------------------------------

def to_frac(val) -> Fraction:
    """Strict exact conversion: accepts only int (not bool) or Fraction."""
    if isinstance(val, bool):
        raise TypeError("bool is not an exact rational scalar")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError(f"Unsupported scalar type: {type(val).__name__}")


def fdiv(a, b) -> Fraction:
    """Fail-closed exact Fraction division."""
    fa = to_frac(a)
    fb = to_frac(b)
    if fb == 0:
        raise ZeroDivisionError("Exact division by zero")
    return fa / fb


def to_vec(v, expected_len: int | None = None) -> tuple[Fraction, ...]:
    if not isinstance(v, (list, tuple)):
        raise TypeError(f"Vector must be list or tuple, got {type(v).__name__}")
    if len(v) == 0:
        raise ValueError("Vector must be non-empty")
    if expected_len is not None:
        if isinstance(expected_len, bool) or not isinstance(expected_len, int) or expected_len <= 0:
            raise ValueError("expected_len must be a positive int")
        if len(v) != expected_len:
            raise ValueError(f"Vector length mismatch: got {len(v)}, expected {expected_len}")
    return tuple(to_frac(x) for x in v)


def to_mat(m, rows: int | None = None, cols: int | None = None) -> tuple[tuple[Fraction, ...], ...]:
    if not isinstance(m, (list, tuple)):
        raise TypeError(f"Matrix must be list or tuple, got {type(m).__name__}")
    if len(m) == 0:
        raise ValueError("Matrix must have at least one row")
    out: list[tuple[Fraction, ...]] = []
    width: int | None = None
    for row in m:
        r = to_vec(row)
        if width is None:
            width = len(r)
        elif len(r) != width:
            raise ValueError(f"Ragged matrix: row length {len(r)} != {width}")
        out.append(r)
    if rows is not None:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
            raise ValueError("rows must be a positive int")
        if len(out) != rows:
            raise ValueError(f"Matrix row count {len(out)} != {rows}")
    if cols is not None:
        if isinstance(cols, bool) or not isinstance(cols, int) or cols <= 0:
            raise ValueError("cols must be a positive int")
        if width != cols:
            raise ValueError(f"Matrix col count {width} != {cols}")
    return tuple(out)


def to_square_mat(m, dim: int | None = None) -> tuple[tuple[Fraction, ...], ...]:
    mat = to_mat(m)
    if len(mat) != len(mat[0]):
        raise ValueError(f"Matrix must be square, got {len(mat)}x{len(mat[0])}")
    if dim is not None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive int")
        if len(mat) != dim:
            raise ValueError(f"Square matrix dim {len(mat)} != {dim}")
    return mat


def vec_add(u, v) -> tuple[Fraction, ...]:
    fu = to_vec(u)
    fv = to_vec(v, expected_len=len(fu))
    return tuple(a + b for a, b in zip(fu, fv, strict=True))


def vec_sub(u, v) -> tuple[Fraction, ...]:
    fu = to_vec(u)
    fv = to_vec(v, expected_len=len(fu))
    return tuple(a - b for a, b in zip(fu, fv, strict=True))


def vec_scale(s, v) -> tuple[Fraction, ...]:
    fs = to_frac(s)
    fv = to_vec(v)
    return tuple(fs * x for x in fv)


def vec_dot(u, v) -> Fraction:
    fu = to_vec(u)
    fv = to_vec(v, expected_len=len(fu))
    return sum((a * b for a, b in zip(fu, fv, strict=True)), Fraction(0, 1))


def outer(u, v) -> tuple[tuple[Fraction, ...], ...]:
    fu = to_vec(u)
    fv = to_vec(v)
    return tuple(tuple(a * b for b in fv) for a in fu)


def mat_add(A, B) -> tuple[tuple[Fraction, ...], ...]:
    fA = to_mat(A)
    fB = to_mat(B, rows=len(fA), cols=len(fA[0]))
    return tuple(
        tuple(a + b for a, b in zip(rA, rB, strict=True))
        for rA, rB in zip(fA, fB, strict=True)
    )


def mat_sub(A, B) -> tuple[tuple[Fraction, ...], ...]:
    fA = to_mat(A)
    fB = to_mat(B, rows=len(fA), cols=len(fA[0]))
    return tuple(
        tuple(a - b for a, b in zip(rA, rB, strict=True))
        for rA, rB in zip(fA, fB, strict=True)
    )


def mat_scale(s, A) -> tuple[tuple[Fraction, ...], ...]:
    fs = to_frac(s)
    fA = to_mat(A)
    return tuple(tuple(fs * x for x in row) for row in fA)


def mat_transpose(A) -> tuple[tuple[Fraction, ...], ...]:
    fA = to_mat(A)
    rows, cols = len(fA), len(fA[0])
    return tuple(tuple(fA[r][c] for r in range(rows)) for c in range(cols))


def mat_mul(A, B) -> tuple[tuple[Fraction, ...], ...]:
    fA = to_mat(A)
    fB = to_mat(B)
    if len(fA[0]) != len(fB):
        raise ValueError(f"mat_mul shape mismatch: {len(fA)}x{len(fA[0])} vs {len(fB)}x{len(fB[0])}")
    fBt = mat_transpose(fB)
    return tuple(
        tuple(vec_dot(rA, cB) for cB in fBt)
        for rA in fA
    )


def mat_vec(A, v) -> tuple[Fraction, ...]:
    fA = to_mat(A)
    fv = to_vec(v, expected_len=len(fA[0]))
    return tuple(vec_dot(row, fv) for row in fA)


def mat_sym(A) -> tuple[tuple[Fraction, ...], ...]:
    fA = to_square_mat(A)
    half = Fraction(1, 2)
    return mat_scale(half, mat_add(fA, mat_transpose(fA)))


def mat_trace(A) -> Fraction:
    fA = to_square_mat(A)
    return sum((fA[i][i] for i in range(len(fA))), Fraction(0, 1))


def mat_frob(A, B) -> Fraction:
    fA = to_mat(A)
    fB = to_mat(B, rows=len(fA), cols=len(fA[0]))
    return sum(
        (vec_dot(rA, rB) for rA, rB in zip(fA, fB, strict=True)),
        Fraction(0, 1),
    )


def mat_is_symmetric(A) -> bool:
    fA = to_square_mat(A)
    n = len(fA)
    for i in range(n):
        for j in range(i + 1, n):
            if fA[i][j] != fA[j][i]:
                return False
    return True


def mat_det(A) -> Fraction:
    """Exact determinant via Bareiss / Gaussian elimination over Q."""
    fA = to_square_mat(A)
    n = len(fA)
    M = [list(row) for row in fA]
    sign = Fraction(1, 1)
    det = Fraction(1, 1)
    for col in range(n):
        pivot_row = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            return Fraction(0, 1)
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]
            sign = -sign
        piv = M[col][col]
        det *= piv
        for r in range(col + 1, n):
            if M[r][col] != 0:
                factor = fdiv(M[r][col], piv)
                for c in range(col, n):
                    M[r][c] -= factor * M[col][c]
    return sign * det


def mat_inv(A) -> tuple[tuple[Fraction, ...], ...]:
    """Exact Gauss-Jordan matrix inverse over Q."""
    fA = to_square_mat(A)
    n = len(fA)
    aug = [
        list(fA[i]) + [Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot_row = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            raise ValueError("Matrix is singular")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        aug[col] = [fdiv(x, piv) for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return tuple(tuple(row[n:]) for row in aug)


def mat_rank(A) -> int:
    """Exact rank over Q via Gaussian elimination."""
    fA = to_mat(A)
    rows, cols = len(fA), len(fA[0])
    M = [list(row) for row in fA]
    r = 0
    for c in range(cols):
        pivot_row = None
        for i in range(r, rows):
            if M[i][c] != 0:
                pivot_row = i
                break
        if pivot_row is None:
            continue
        M[r], M[pivot_row] = M[pivot_row], M[r]
        piv = M[r][c]
        for i in range(r + 1, rows):
            if M[i][c] != 0:
                factor = fdiv(M[i][c], piv)
                for j in range(c, cols):
                    M[i][j] -= factor * M[r][j]
        r += 1
        if r == rows:
            break
    return r


def ldlt_pd_check(A) -> tuple[bool, tuple[Fraction, ...]]:
    """Exact rational LDL^T factorization verifying strict positive definiteness.
    Rejects non-symmetric matrices (fail-closed) BEFORE factorization.
    Returns (is_pd, pivots) and reconstructs L D L^T == A when PD.
    """
    fA = to_square_mat(A)
    if not mat_is_symmetric(fA):
        raise ValueError("ldlt_pd_check requires a symmetric matrix")
    n = len(fA)
    L = [[Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(n)] for i in range(n)]
    D: list[Fraction] = [Fraction(0, 1)] * n
    for j in range(n):
        s = sum((L[j][k] * L[j][k] * D[k] for k in range(j)), Fraction(0, 1))
        dj = fA[j][j] - s
        D[j] = dj
        if dj <= 0:
            return False, tuple(D[: j + 1])
        for i in range(j + 1, n):
            s_ij = sum((L[i][k] * L[j][k] * D[k] for k in range(j)), Fraction(0, 1))
            L[i][j] = fdiv(fA[i][j] - s_ij, dj)
    # Reconstruct L * diag(D) * L^T and verify exact equality with fA
    Dmat = [[D[i] if i == j else Fraction(0, 1) for j in range(n)] for i in range(n)]
    reconstructed = mat_mul(mat_mul(L, Dmat), mat_transpose(L))
    if reconstructed != fA:
        raise VerificationError("Internal LDL^T reconstruction mismatch")
    return True, tuple(D)


def quad_form(v, A) -> Fraction:
    fA = to_square_mat(A)
    fv = to_vec(v, expected_len=len(fA))
    return vec_dot(fv, mat_vec(fA, fv))


def flatten_mat(A) -> tuple[Fraction, ...]:
    fA = to_mat(A)
    return tuple(x for row in fA for x in row)


# ---------------------------------------------------------------------------
# Section 0: Self-AST Hygiene Audit & Fail-Closed Negative Controls
# ---------------------------------------------------------------------------

def section_0_ast_and_negative_controls() -> None:
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    assert_nodes: list[int] = []
    float_nodes: list[int] = []
    bad_calls: list[tuple[int, str]] = []
    bad_zips: list[int] = []
    int_div_nodes: list[int] = []
    tautology_checks: list[int] = []
    allowed_imports = {"__future__", "ast", "fractions", "itertools", "pathlib", "sys"}
    found_imports: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                found_imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Assert):
            assert_nodes.append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_nodes.append(node.lineno)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in {"float", "complex"}:
                    bad_calls.append((node.lineno, node.func.id))
                elif node.func.id == "zip":
                    has_strict_true = any(
                        kw.arg == "strict"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_strict_true:
                        bad_zips.append(node.lineno)
                elif node.func.id == "check" and node.args:
                    if isinstance(node.args[0], ast.Constant) and node.args[0].value is True:
                        tautology_checks.append(node.lineno)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            # Disallow raw int/int true division anywhere (force Fraction/fdiv)
            if (
                isinstance(node.left, ast.Constant) and isinstance(node.left.value, int)
            ) or (
                isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)
            ):
                int_div_nodes.append(node.lineno)

    check(found_imports <= allowed_imports, f"Pure stdlib imports only: {sorted(found_imports)}")
    check(len(assert_nodes) == 0, f"Zero assert statements in verify.py: {assert_nodes}")
    check(len(float_nodes) == 0, f"Zero float/complex literals in verify.py: {float_nodes}")
    check(len(bad_calls) == 0, f"Zero float()/complex() calls in verify.py: {bad_calls}")
    check(len(bad_zips) == 0, f"Every zip() passes strict=True: {bad_zips}")
    check(len(int_div_nodes) == 0, f"Zero raw int true-divisions: {int_div_nodes}")
    check(len(tautology_checks) == 0, f"Zero tautological check(True): {tautology_checks}")

    # Explicit negative controls on fail-closed primitives
    expect_error(lambda: to_frac(True), TypeError, "to_frac rejects bool")
    expect_error(lambda: to_frac("1/2"), TypeError, "to_frac rejects str")
    expect_error(lambda: to_frac(None), TypeError, "to_frac rejects None")
    expect_error(lambda: fdiv(1, 0), ZeroDivisionError, "fdiv rejects zero denominator")
    expect_error(lambda: to_vec([]), ValueError, "to_vec rejects empty vector")
    expect_error(lambda: to_vec([1, 2], expected_len=3), ValueError, "to_vec enforces expected_len")
    expect_error(lambda: to_mat([[1, 2], [3]]), ValueError, "to_mat rejects ragged matrix")
    expect_error(lambda: to_square_mat([[1, 2, 3], [4, 5, 6]]), ValueError, "to_square_mat rejects non-square")
    expect_error(lambda: ldlt_pd_check([[1, 2], [0, 1]]), ValueError, "ldlt_pd_check rejects non-symmetric")
    expect_error(lambda: mat_inv([[1, 2], [2, 4]]), ValueError, "mat_inv rejects singular matrix")
    expect_error(lambda: check(1, "non-bool"), VerificationError, "check rejects non-bool truthy int")
    expect_error(lambda: check(False, "deliberate fail"), VerificationError, "check raises on False")

    # Verify ldlt_pd_check rejects indefinite & semidefinite matrices
    is_pd_indef, _ = ldlt_pd_check([[1, 0], [0, -1]])
    check(not is_pd_indef, "ldlt_pd_check detects indefinite matrix")
    is_pd_psd, _ = ldlt_pd_check([[1, 1], [1, 1]])
    check(not is_pd_psd, "ldlt_pd_check detects singular PSD matrix")
    print("[Section 0] AST hygiene audit & fail-closed negative controls PASSED")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 (k = 1 Zero-Regularity Characterization & Sharpness)
# ---------------------------------------------------------------------------

def section_1_theorem1() -> None:
    # Part (c): Discontinuous involution on Delta_2 = [0, 1]
    def T_inv(p: Fraction) -> Fraction:
        fp = to_frac(p)
        if fp < 0 or fp > 1:
            raise ValueError("p outside [0, 1]")
        if Fraction(1, 3) <= fp <= Fraction(2, 3):
            return Fraction(1, 1) - fp
        return fp

    # Verify involution T_inv(T_inv(p)) == p on a dense exact rational grid including breakpoints
    grid = sorted({
        Fraction(k, 24) for k in range(25)
    } | {
        Fraction(1, 3), Fraction(2, 3), Fraction(1, 2),
        Fraction(1, 3) - Fraction(1, 100), Fraction(1, 3) + Fraction(1, 100),
        Fraction(2, 3) - Fraction(1, 100), Fraction(2, 3) + Fraction(1, 100),
    })
    for p in grid:
        check(T_inv(T_inv(p)) == p, f"T_inv is involution at p={p}")

    # Verify strict 1-identifiability of V(x, y) = 1_{y=1} - T_inv(x) and strict 1-elicitability
    # of S(x, y) = (T_inv(x) - 1_{y=1})^2 across all pairs (x, p) in grid x grid.
    # For Bernoulli(p): E_p[V(x, Y)] = p - T_inv(x),
    # E_p[S(x, Y)] - E_p[S(T_inv(p), Y)] = (T_inv(x) - p)^2.
    for p in grid:
        tp = T_inv(p)
        s_opt = p * (T_inv(tp) - Fraction(1, 1)) ** 2 + (Fraction(1, 1) - p) * (T_inv(tp) ** 2)
        for x in grid:
            v_bar = p - T_inv(x)
            s_val = p * (T_inv(x) - Fraction(1, 1)) ** 2 + (Fraction(1, 1) - p) * (T_inv(x) ** 2)
            diff = s_val - s_opt
            check(diff == (T_inv(x) - p) ** 2, f"Brier excess exact identity at x={x}, p={p}")
            if x == tp:
                check(v_bar == 0, f"V_bar vanishes at x=T(p)={x}")
                check(diff == 0, f"S excess vanishes at x=T(p)={x}")
            else:
                check(v_bar != 0, f"V_bar nonzero at x={x} != T(p)={tp}")
                check(diff > 0, f"S strictly greater at x={x} != T(p)={tp}")

    # Verify exact non-convexity obstruction at x = 1/2
    x0 = Fraction(1, 2)
    p1 = Fraction(0, 1)
    p2 = Fraction(2, 3)
    lam = Fraction(3, 4)
    p_mix = (Fraction(1, 1) - lam) * p1 + lam * p2
    check(p_mix == Fraction(1, 2), "Convex combination (1/4)*0 + (3/4)*(2/3) == 1/2")
    check(T_inv(p1) == Fraction(0, 1) and T_inv(p1) < x0, "p1 = 0 in F_<(1/2)")
    check(T_inv(p2) == Fraction(1, 3) and T_inv(p2) < x0, "p2 = 2/3 in F_<(1/2)")
    check(T_inv(p_mix) == Fraction(1, 2) and not (T_inv(p_mix) < x0), "p_mix = 1/2 not in F_<(1/2)")

    # Direct orientation impossibility on Delta_2: ANY affine f(p) = a*p + b vanishing at p = 1/2
    # satisfies f(0) = -a/2 and f(2/3) = +a/6, which have OPPOSITE signs for every a != 0,
    # whereas both p1 = 0 and p2 = 2/3 have x0 - T(p) > 0!
    check(
        (p1 - Fraction(1, 2)) * (p2 - Fraction(1, 2)) == Fraction(-1, 12) < 0,
        "Any affine V_bar(1/2, p) = a*(p - 1/2) gives opposite signs at p1=0 and p2=2/3",
    )

    # Verify Theorem 1(a) sign-flipping repair on a mixture-continuous functional with discontinuous V:
    # Mean T(p) = p on [0, 1] with discontinuous sign-flipped V(x, y) = sigma(x) * (x - 1_{y=1})
    def sigma_disc(x: Fraction) -> Fraction:
        return Fraction(-1, 1) if x < Fraction(1, 2) else Fraction(1, 1)

    for x in grid:
        if x == 0 or x == 1:
            continue
        # Detect s(x) from any p_minus < x
        p_minus = Fraction(0, 1)
        v_minus = sigma_disc(x) * (x - p_minus)
        s_x = Fraction(1, 1) if v_minus > 0 else Fraction(-1, 1)
        for p in grid:
            if p != x:
                val = (x - p) * (s_x * sigma_disc(x) * (x - p))
                check(val > 0, f"Sign-flip repair orients discontinuous V at x={x}, p={p}")

    print("[Section 1] Theorem 1 (k=1 characterization, repair, & Delta_2 counterexample) PASSED")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 (Frobenius Identity & Rank-1 Zero-Sum Principle)
# ---------------------------------------------------------------------------

def section_2_theorem2() -> None:
    # Verify exact Frobenius inner product identity u^T H v == <H, u v^T>_F
    test_H = [
        [[Fraction(3, 1), Fraction(-2, 5)], [Fraction(7, 3), Fraction(11, 2)]],
        [
            [Fraction(1, 1), Fraction(-4, 1), Fraction(2, 3)],
            [Fraction(5, 2), Fraction(0, 1), Fraction(-1, 1)],
            [Fraction(-3, 7), Fraction(8, 1), Fraction(1, 5)],
        ],
    ]
    test_uv = [
        ([Fraction(2, 1), Fraction(-3, 1)], [Fraction(5, 7), Fraction(1, 2)]),
        (
            [Fraction(1, 2), Fraction(-2, 1), Fraction(3, 5)],
            [Fraction(-1, 1), Fraction(4, 3), Fraction(2, 1)],
        ),
    ]
    for H, (u, v) in zip(test_H, test_uv, strict=True):
        lhs = vec_dot(u, mat_vec(H, v))
        rhs = mat_frob(H, outer(u, v))
        check(lhs == rhs, "Exact Frobenius identity u^T H v == <H, u v^T>_F")

    # Verify singular all-ones boundary counterexample for Theorem 2(a):
    # On closed simplex Delta_3 supported on {0, e_1, e_2} in R^2 with T(p) = (p2, p3),
    # V(x, y) = x - y, at boundary report x = (0, 0), H = 1 1^T is SINGULAR (det = 0)
    # yet satisfies (0 - T(p))^T H V_bar(0, p) = (p2 + p3)^2 > 0 for all p in Delta_3 \ L_0.
    H_ones = ((Fraction(1, 1), Fraction(1, 1)), (Fraction(1, 1), Fraction(1, 1)))
    check(mat_det(H_ones) == Fraction(0, 1), "All-ones matrix H = 1 1^T is singular (det == 0)")
    check(mat_rank(H_ones) == 1, "All-ones matrix H = 1 1^T has rank 1")
    simplex_off_fiber = [
        (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)),
        (Fraction(1, 2), Fraction(0, 1), Fraction(1, 2)),
        (Fraction(0, 1), Fraction(1, 2), Fraction(1, 2)),
        (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
        (Fraction(4, 5), Fraction(1, 10), Fraction(1, 10)),
        (Fraction(9, 10), Fraction(1, 10), Fraction(0, 1)),
    ]
    x_bdy = (Fraction(0, 1), Fraction(0, 1))
    for p in simplex_off_fiber:
        check(sum(p, Fraction(0, 1)) == Fraction(1, 1) and all(c >= 0 for c in p), f"p={p} in Delta_3")
        t_p = (p[1], p[2])
        check(t_p != x_bdy, f"p={p} off fiber L_0")
        dx = vec_sub(x_bdy, t_p)
        v_bar = vec_sub(x_bdy, t_p)
        ip = vec_dot(dx, mat_vec(H_ones, v_bar))
        check(ip == (p[1] + p[2]) ** 2 and ip > 0, f"Singular H=11^T gives (p2+p3)^2 > 0 at p={p}")

    # Contrast with interior report x_int = (1/4, 1/4) where 0 in int{V_bar(x_int, p)}:
    # p_ker = (1/2, 1/2, 0) lies off fiber L_{x_int} and has V_bar(x_int, p_ker) in ker(H_ones).
    x_int = (Fraction(1, 4), Fraction(1, 4))
    p_ker = (Fraction(1, 2), Fraction(1, 2), Fraction(0, 1))
    v_ker = vec_sub(x_int, (p_ker[1], p_ker[2]))
    check(v_ker == (Fraction(-1, 4), Fraction(1, 4)), "V_bar(x_int, p_ker) == (-1/4, 1/4) != 0")
    check(mat_vec(H_ones, v_ker) == (Fraction(0, 1), Fraction(0, 1)), "V_bar(x_int, p_ker) in ker(H_ones)")
    check(vec_dot(v_ker, mat_vec(H_ones, v_ker)) == Fraction(0, 1), "Interior image kills singular H=11^T")

    print("[Section 2] Theorem 2 (Frobenius identity & singular boundary counterexample) PASSED")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3(a)-(b) (Minkowski R^{2,1} Identities & Sub-Polytope Witnesses)
# ---------------------------------------------------------------------------

def section_3_theorem3_ab() -> None:
    J_skew = ((Fraction(0, 1), Fraction(-1, 1)), (Fraction(1, 1), Fraction(0, 1)))

    # 3.1 Verify universal 2x2 identity: det(sym(M)) == det(M) - (1/4) tr(J M)^2
    sample_M = [
        [[Fraction(2, 1), Fraction(5, 1)], [Fraction(-3, 1), Fraction(7, 1)]],
        [[Fraction(-1, 3), Fraction(4, 5)], [Fraction(9, 2), Fraction(-6, 7)]],
        [[Fraction(16, 1), Fraction(7, 1)], [Fraction(-3, 1), Fraction(1, 1)]],
    ]
    for M in sample_M:
        lhs = mat_det(mat_sym(M))
        tr_jm = mat_trace(mat_mul(J_skew, M))
        rhs = mat_det(M) - Fraction(1, 4) * tr_jm * tr_jm
        check(lhs == rhs, "2x2 identity det(sym(M)) == det(M) - (1/4) tr(J M)^2")

    # 3.2 Verify exact Minkowski R^{2,1} algebraic identities from Case 3 of Theorem 3(b)
    def mink_dot(x, y) -> Fraction:
        fx = to_vec(x, expected_len=3)
        fy = to_vec(y, expected_len=3)
        return fx[0] * fy[0] + fx[1] * fy[1] - fx[2] * fy[2]

    def X_param(u: Fraction, b: Fraction, w: Fraction):
        return ((u + w, b), (-b, u - w))

    # Test Minkowski norm identity ||a_0||_{2,1}^2 == (c.d + 1)^2 - (1 - ||c||^2)(1 - ||d||^2)
    # and exact det(sym(H_tilde X)) == ||a_0||_{2,1}^2 ||x||_{2,1}^2 - <a_0, x>_{2,1}^2
    c_d_pairs = [
        ((Fraction(1, 2), Fraction(1, 3)), (Fraction(1, 4), Fraction(-2, 5))),
        ((Fraction(3, 5), Fraction(1, 5)), (Fraction(-1, 5), Fraction(2, 5))),
        ((Fraction(0, 1), Fraction(4, 5)), (Fraction(3, 5), Fraction(-1, 5))),
    ]
    x_samples = [
        (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(21, 20), Fraction(1, 1), Fraction(19, 20)),
        (Fraction(-17, 20), Fraction(-1, 1), Fraction(-19, 20)),
        (Fraction(5, 2), Fraction(-3, 4), Fraction(7, 5)),
    ]
    for c, d in c_d_pairs:
        c1, c2 = c
        d1, d2 = d
        alpha = -(c2 + d2)
        beta = c1 + d1
        gamma = c1 * d2 - c2 * d1
        a0 = (alpha, beta, -gamma)
        # Check ell_+(a0) == 0 and ell_-(a0) == 0
        check(c1 * alpha + c2 * beta - (-gamma) == 0, "ell_+(a0) == 0")
        check(d1 * alpha + d2 * beta + (-gamma) == 0, "ell_-(a0) == 0")
        # Check exact ||a0||_{2,1}^2 identity
        norm_a0_sq = mink_dot(a0, a0)
        cdotd = c1 * d1 + c2 * d2
        c_sq = c1 * c1 + c2 * c2
        d_sq = d1 * d1 + d2 * d2
        rhs_norm = (cdotd + Fraction(1, 1)) ** 2 - (Fraction(1, 1) - c_sq) * (Fraction(1, 1) - d_sq)
        check(norm_a0_sq == rhs_norm, "Exact Minkowski ||a0||_{2,1}^2 identity")
        check(norm_a0_sq > 0, "||a0||_{2,1}^2 > 0 for ||c||,||d|| < 1 and c+d != 0")

        H_tilde = ((-beta, gamma - alpha), (gamma + alpha, -beta))
        check(mat_det(H_tilde) == norm_a0_sq, "det(H_tilde) == ||a0||_{2,1}^2")
        for x in x_samples:
            X = X_param(*x)
            check(mat_det(X) == mink_dot(x, x), "det(X(u,b,w)) == ||x||_{2,1}^2")
            M = mat_mul(H_tilde, X)
            tr_jm = mat_trace(mat_mul(J_skew, M))
            # Exact sign check: (1/2) tr(J H_tilde X) == -<a0, x>_{2,1}
            check(Fraction(1, 2) * tr_jm == -mink_dot(a0, x), "(1/2) tr(J H_tilde X) == -<a0, x>_{2,1}")
            det_sym_M = mat_det(mat_sym(M))
            gram_det = norm_a0_sq * mink_dot(x, x) - mink_dot(a0, x) ** 2
            check(det_sym_M == gram_det, "det(sym(H_tilde X)) == Gram determinant in R^{2,1}")

    # 3.3 Constructive Case-3 Triangle Replay (explicit triangle with det(M) < 0)
    # Three vertices in X(u,b,w) coordinates:
    # v1 = (1, 0, 0) -> X1 = I_2
    # v2 = (1/10, 1, 19/20) -> u+w = 21/20, u-w = -17/20, det = 1/100 + 1 - 361/400 = 43/400 > 0
    # v3 = (1/10, -1, -19/20) -> u+w = -17/20, u-w = 21/20, det = 43/400 > 0
    # Wait: check convex hull of v1, v2, v3 stays strictly outside light cones K_+, K_-!
    v1 = (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))
    v2 = (Fraction(1, 10), Fraction(1, 1), Fraction(19, 20))
    v3 = (Fraction(1, 10), Fraction(-1, 1), Fraction(-19, 20))
    # Explicit strict separators c = (1/5, 19/20)? Check ||c||^2 = 1/25 + 361/400 = 377/400 < 1!
    c_tri = (Fraction(1, 5), Fraction(19, 20))
    d_tri = (Fraction(1, 5), Fraction(-19, 20))
    check(vec_dot(c_tri, c_tri) < Fraction(1, 1), "||c_tri||_2 < 1")
    check(vec_dot(d_tri, d_tri) < Fraction(1, 1), "||d_tri||_2 < 1")
    for idx, vx in enumerate((v1, v2, v3), start=1):
        lp = c_tri[0] * vx[0] + c_tri[1] * vx[1] - vx[2]
        lm = d_tri[0] * vx[0] + d_tri[1] * vx[1] + vx[2]
        check(lp > 0, f"Case-3 replay: ell_+(v{idx}) > 0 (={lp})")
        check(lm > 0, f"Case-3 replay: ell_-(v{idx}) > 0 (={lm})")
    # Construct H_tilde directly from theorem's formula and verify sym(H_tilde X_i) > 0 for all i=1,2,3!
    al = -(c_tri[1] + d_tri[1])
    be = c_tri[0] + d_tri[0]
    ga = c_tri[0] * d_tri[1] - c_tri[1] * d_tri[0]
    H_tri = ((-be, ga - al), (ga + al, -be))
    # Flip sign if top-left of sym(H_tri X_1) is negative
    if mat_sym(mat_mul(H_tri, X_param(*v1)))[0][0] < 0:
        H_tri = mat_scale(Fraction(-1, 1), H_tri)
    for idx, vx in enumerate((v1, v2, v3), start=1):
        is_pd, _ = ldlt_pd_check(mat_sym(mat_mul(H_tri, X_param(*vx))))
        check(is_pd, f"Case-3 constructive H_tri makes sym(H_tri X_{idx}) strictly PD")

    # 3.4 4-Vertex 2D Convex Quadrilateral in aff(v1, v2, v3) (Theorem 3(b) m > 3 extension)
    # v4 = (11/20)*v2 + (11/20)*v3 - (1/10)*v1 = (1/100, 0, 0) lies in the 2D affine hull
    # and forms a strictly convex diamond with v1, v2, v3 inside GL_2^+(R).
    w_aff = (Fraction(-1, 10), Fraction(11, 20), Fraction(11, 20))
    check(sum(w_aff, Fraction(0, 1)) == Fraction(1, 1), "Affine weights for v4 sum to 1")
    v4 = vec_add(vec_add(vec_scale(w_aff[0], v1), vec_scale(w_aff[1], v2)), vec_scale(w_aff[2], v3))
    check(v4 == (Fraction(1, 100), Fraction(0, 1), Fraction(0, 1)), "v4 == (1/100, 0, 0) in aff(v1,v2,v3)")
    check(c_tri[0] * v4[0] + c_tri[1] * v4[1] - v4[2] == Fraction(1, 500) > 0, "ell_+(v4) == 1/500 > 0")
    check(d_tri[0] * v4[0] + d_tri[1] * v4[1] + v4[2] == Fraction(1, 500) > 0, "ell_-(v4) == 1/500 > 0")
    check(mat_det(X_param(*v4)) == Fraction(1, 10000) > 0, "det(X(v4)) > 0")
    is_pd_v4, _ = ldlt_pd_check(mat_sym(mat_mul(H_tri, X_param(*v4))))
    check(is_pd_v4, "Same H_tri makes sym(H_tri X(v4)) strictly PD on 4-vertex 2D polytope")

    print("[Section 3] Theorem 3(a)-(b) (2x2 & Minkowski R^{2,1} identities + triangle & 4-vertex replay) PASSED")


# ---------------------------------------------------------------------------
# Section 4: Theorem 3(c) (Sharp Failures at (k=2, m=4) and (k=3, m=3))
# ---------------------------------------------------------------------------

def section_4_theorem3_c() -> None:
    # =======================================================================
    # Part (c)(i): (k = 2, dim L_0 = 3, m = 4) on int(Delta_6)
    # =======================================================================
    J_mats = [
        ((Fraction(16, 1), Fraction(7, 1)), (Fraction(-3, 1), Fraction(1, 1))),
        ((Fraction(10, 1), Fraction(-5, 1)), (Fraction(-9, 1), Fraction(5, 1))),
        ((Fraction(1, 1), Fraction(-2, 1)), (Fraction(7, 1), Fraction(6, 1))),
        ((Fraction(0, 1), Fraction(2, 1)), (Fraction(-23, 1), Fraction(7, 1))),
    ]
    expected_dets = [Fraction(37, 1), Fraction(5, 1), Fraction(20, 1), Fraction(46, 1)]
    for i, (Ji, d_exp) in enumerate(zip(J_mats, expected_dets, strict=True), start=1):
        check(mat_det(Ji) == d_exp and d_exp > 0, f"det(J_{i}) == {d_exp} > 0")

    # Compute exact symmetric bilinear form 2*B_{ij} = det(J_i + J_j) - det(J_i) - det(J_j)
    # Wait: for q^T B q = det(sum q_i J_i):
    # Diagonal: B_{ii} = det(J_i), so 2*B_{ii} = 2*det(J_i).
    # Off-diagonal: 2*B_{ij} = det(J_i + J_j) - det(J_i) - det(J_j).
    two_B = []
    for i in range(4):
        row = []
        for j in range(4):
            if i == j:
                row.append(Fraction(2, 1) * mat_det(J_mats[i]))
            else:
                row.append(mat_det(mat_add(J_mats[i], J_mats[j])) - mat_det(J_mats[i]) - mat_det(J_mats[j]))
        two_B.append(tuple(row))
    two_B_expected = (
        (Fraction(74, 1), Fraction(138, 1), Fraction(42, 1), Fraction(279, 1)),
        (Fraction(138, 1), Fraction(10, 1), Fraction(82, 1), Fraction(-27, 1)),
        (Fraction(42, 1), Fraction(82, 1), Fraction(40, 1), Fraction(-53, 1)),
        (Fraction(279, 1), Fraction(-27, 1), Fraction(-53, 1), Fraction(92, 1)),
    )
    check(tuple(two_B) == two_B_expected, "Exact 2B matrix matches polarization of det(sum q_i J_i)")
    B = mat_scale(Fraction(1, 2), two_B)

    # Cross-check q^T B q == det(sum q_i J_i) on rational test points in Delta_4
    for q in [
        (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)),
        (Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(4, 10)),
        (Fraction(7, 13), Fraction(2, 13), Fraction(1, 13), Fraction(3, 13)),
        (Fraction(0, 1), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
    ]:
        J_sum = mat_scale(q[0], J_mats[0])
        for qi, Ji in zip(q[1:], J_mats[1:], strict=True):
            J_sum = mat_add(J_sum, mat_scale(qi, Ji))
        check(mat_det(J_sum) == quad_form(q, B), f"Exact det(sum q_i J_i) == q^T B q at q={q}")

    # Diananda copositivity certificate B = S + N, N >= 0, S > 0 via exact rational LDL^T
    two_N = (
        (Fraction(0, 1), Fraction(138, 1), Fraction(42, 1), Fraction(279, 1)),
        (Fraction(138, 1), Fraction(0, 1), Fraction(63, 1), Fraction(0, 1)),
        (Fraction(42, 1), Fraction(63, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(279, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
    )
    check(mat_is_symmetric(two_N), "2N is symmetric")
    check(all(x >= 0 for row in two_N for x in row), "2N is entrywise nonnegative")
    N = mat_scale(Fraction(1, 2), two_N)
    S = mat_sub(B, N)
    is_pd_S, pivots_S = ldlt_pd_check(S)
    expected_pivots = (Fraction(37, 1), Fraction(5, 1), Fraction(39, 20), Fraction(358, 39))
    check(is_pd_S and pivots_S == expected_pivots, f"Diananda S = B - N is strictly PD with exact pivots {expected_pivots}")
    print(f"  [Thm 3(c)(i)] Exact LDL^T pivots of S = B - N: {[str(p) for p in pivots_S]}")

    # Exact 5-term integer rank-1 zero-sum certificate (0-indexed J)
    cert_k2 = [
        (113065225, 1, (2, 5)),
        (71311450, 3, (2, 3)),
        (10719337, 2, (5, 1)),
        (22822940, 0, (1, -5)),
        (6444243, 2, (5, -6)),
    ]
    zero_2x2 = ((Fraction(0, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(0, 1)))
    acc_2x2 = zero_2x2
    rank_rows_k2 = []
    for lam, idx, v in cert_k2:
        check(lam > 0, f"k=2 certificate weight {lam} > 0")
        fv = to_vec(v, expected_len=2)
        check(vec_dot(fv, fv) > 0, "k=2 certificate vector nonzero")
        R_mat = outer(fv, mat_vec(J_mats[idx], fv))
        rank_rows_k2.append(flatten_mat(R_mat))
        acc_2x2 = mat_add(acc_2x2, mat_scale(lam, R_mat))
    check(acc_2x2 == zero_2x2, "k=2 5-term rank-1 integer certificate sums to 0_{2x2}")
    check(mat_rank(rank_rows_k2) == 4, "k=2 5-term rank-1 matrices span R^{2x2} (rank == 4)")

    # Verify every 3-subset of {J_1..J_4} admits an explicit integer H with sym(H J_i) > 0
    sub_H_k2 = [
        (0, ((96, -5), (-26, 12))),
        (1, ((97, -6), (17, 19))),
        (2, ((3, -8), (1, 5))),
        (3, ((4, 0), (0, 3))),
    ]
    for dropped, H_int in sub_H_k2:
        check(mat_det(H_int) > 0, f"k=2 triple dropping J_{dropped+1}: det(H) > 0")
        for j in range(4):
            if j == dropped:
                continue
            is_pd, _ = ldlt_pd_check(mat_sym(mat_mul(H_int, J_mats[j])))
            check(is_pd, f"k=2 triple dropping J_{dropped+1}: sym(H J_{j+1}) > 0")

    # Verify Delta_6 realization properties: b_bar surjectivity, L_0 dim = 3, lifting rank(J_1 - J_3) = 2
    # Outcomes: (J1, e1), (J1, -e1), (J2, e2), (J2, -e2), (J3, 0), (J4, 0)
    # b_bar(p) = (p1 - p2, p3 - p4); tangent vectors delta in T Delta_6 satisfy sum delta_i = 0.
    # For delta^{(1)} = (1, -1, 0, 0, 0, 0), b_bar(delta^{(1)}) = (2, 0);
    # For delta^{(2)} = (0, 0, 1, -1, 0, 0), b_bar(delta^{(2)}) = (0, 2);
    # Fiber tangent basis: (1,1,-1,-1,0,0), (1,1,0,0,-2,0), (1,1,0,0,0,-2) -> rank 3 == 5 - 2
    L0_basis_k2 = [
        (1, 1, -1, -1, 0, 0),
        (1, 1, 0, 0, -2, 0),
        (1, 1, 0, 0, 0, -2),
    ]
    for dvec in L0_basis_k2:
        check(sum(dvec) == 0, "L_0 tangent vector lies in T Delta_6")
        check(dvec[0] - dvec[1] == 0 and dvec[2] - dvec[3] == 0, "L_0 tangent vector in ker(b_bar)")
    check(mat_rank(L0_basis_k2) == 3, "affdim(L_0) == 3 == 5 - 2 for (k=2, m=4)")
    check(mat_rank(mat_sub(J_mats[0], J_mats[2])) == 2, "rank(J_1 - J_3) == 2 for lifting")

    # =======================================================================
    # Part (c)(ii): (k = 3, dim L_0 = 2, m = 3) on int(Delta_6)
    # =======================================================================
    K_mats = [
        (
            (Fraction(-1, 1), Fraction(-1, 1), Fraction(-3, 1)),
            (Fraction(-3, 1), Fraction(2, 1), Fraction(-3, 1)),
            (Fraction(0, 1), Fraction(3, 1), Fraction(2, 1)),
        ),
        (
            (Fraction(5, 1), Fraction(2, 1), Fraction(-1, 1)),
            (Fraction(-2, 1), Fraction(2, 1), Fraction(-1, 1)),
            (Fraction(-2, 1), Fraction(-4, 1), Fraction(7, 1)),
        ),
        (
            (Fraction(4, 1), Fraction(8, 1), Fraction(0, 1)),
            (Fraction(2, 1), Fraction(4, 1), Fraction(-7, 1)),
            (Fraction(-1, 1), Fraction(4, 1), Fraction(3, 1)),
        ),
    ]
    # Exact Levi-Civita expansion of det(q_1 K_1 + q_2 K_2 + q_3 K_3)
    perms_3 = [
        ((0, 1, 2), Fraction(1, 1)),
        ((1, 2, 0), Fraction(1, 1)),
        ((2, 0, 1), Fraction(1, 1)),
        ((0, 2, 1), Fraction(-1, 1)),
        ((2, 1, 0), Fraction(-1, 1)),
        ((1, 0, 2), Fraction(-1, 1)),
    ]
    cubic_coeffs: dict[tuple[int, int, int], Fraction] = {}
    for a, b, c in itertools.product(range(3), repeat=3):
        key = (
            (1 if a == 0 else 0) + (1 if b == 0 else 0) + (1 if c == 0 else 0),
            (1 if a == 1 else 0) + (1 if b == 1 else 0) + (1 if c == 1 else 0),
            (1 if a == 2 else 0) + (1 if b == 2 else 0) + (1 if c == 2 else 0),
        )
        contrib = Fraction(0, 1)
        for perm, sgn in perms_3:
            contrib += sgn * K_mats[a][0][perm[0]] * K_mats[b][1][perm[1]] * K_mats[c][2][perm[2]]
        cubic_coeffs[key] = cubic_coeffs.get(key, Fraction(0, 1)) + contrib

    expected_cubic = {
        (3, 0, 0): Fraction(8, 1),
        (2, 1, 0): Fraction(16, 1),
        (2, 0, 1): Fraction(57, 1),
        (1, 2, 0): Fraction(35, 1),
        (1, 1, 1): Fraction(540, 1),
        (1, 0, 2): Fraction(175, 1),
        (0, 3, 0): Fraction(70, 1),
        (0, 2, 1): Fraction(238, 1),
        (0, 1, 2): Fraction(286, 1),
        (0, 0, 3): Fraction(168, 1),
    }
    check(cubic_coeffs == expected_cubic, "All 10 cubic monomial coefficients of det(sum q_i K_i) match exactly")
    check(len(cubic_coeffs) == 10 and all(val >= 8 for val in cubic_coeffs.values()), "All 10 cubic coeffs >= 8 > 0")

    # Cross-check cubic polynomial against direct mat_det on rational points in Delta_3
    for q in [
        (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
        (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
        (Fraction(2, 7), Fraction(3, 7), Fraction(2, 7)),
        (Fraction(5, 11), Fraction(1, 11), Fraction(5, 11)),
    ]:
        K_sum = mat_add(
            mat_add(mat_scale(q[0], K_mats[0]), mat_scale(q[1], K_mats[1])),
            mat_scale(q[2], K_mats[2]),
        )
        poly_val = sum(
            (coeff * (q[0] ** e0) * (q[1] ** e1) * (q[2] ** e2) for (e0, e1, e2), coeff in cubic_coeffs.items()),
            Fraction(0, 1),
        )
        check(mat_det(K_sum) == poly_val and poly_val > 0, f"det(sum q_i K_i) matches cubic expansion at q={q}")

    # Exact 10-term integer rank-1 zero-sum certificate (0-indexed K)
    cert_k3 = [
        (3452970, 0, (0, 0, 1)),
        (4698325, 0, (2, 1, -1)),
        (3026570, 0, (4, 2, -1)),
        (888880, 0, (4, 3, -1)),
        (1038720, 1, (0, 2, 1)),
        (1820716, 1, (0, 3, 1)),
        (168990, 1, (1, -4, -1)),
        (730420, 1, (1, -4, 0)),
        (1566500, 2, (3, -1, -1)),
        (1071005, 2, (4, -1, -1)),
    ]
    zero_3x3 = tuple(tuple(Fraction(0, 1) for _ in range(3)) for _ in range(3))
    acc_3x3 = zero_3x3
    rank_rows_k3 = []
    for lam, idx, v in cert_k3:
        check(lam > 0, f"k=3 certificate weight {lam} > 0")
        fv = to_vec(v, expected_len=3)
        check(vec_dot(fv, fv) > 0, "k=3 certificate vector nonzero")
        R_mat = outer(fv, mat_vec(K_mats[idx], fv))
        rank_rows_k3.append(flatten_mat(R_mat))
        acc_3x3 = mat_add(acc_3x3, mat_scale(lam, R_mat))
    check(acc_3x3 == zero_3x3, "k=3 10-term rank-1 integer certificate sums to 0_{3x3}")
    check(mat_rank(rank_rows_k3) == 9, "k=3 10-term rank-1 matrices span R^{3x3} (rank == 9)")

    # Verify every 2-subset of {K_1, K_2, K_3} admits an explicit integer H with sym(H K_i) > 0
    sub_H_k3 = [
        (0, ((4, -4, -3), (5, 3, -1), (1, -1, 5))),
        (1, ((2, -2, 1), (0, -1, 3), (-1, -2, 1))),
        (2, ((2, -8, 8), (11, 7, 3), (-6, -4, 6))),
    ]
    for dropped, H_int in sub_H_k3:
        check(mat_det(H_int) > 0, f"k=3 pair dropping K_{dropped+1}: det(H) > 0")
        for j in range(3):
            if j == dropped:
                continue
            is_pd, _ = ldlt_pd_check(mat_sym(mat_mul(H_int, K_mats[j])))
            check(is_pd, f"k=3 pair dropping K_{dropped+1}: sym(H K_{j+1}) > 0")

    # Verify Delta_6 realization for (k=3, m=3): affdim(L_0) = 2 = 5 - 3, rank(K_1 - K_2) = 3
    L0_basis_k3 = [
        (1, 1, -1, -1, 0, 0),
        (1, 1, 0, 0, -1, -1),
    ]
    for dvec in L0_basis_k3:
        check(sum(dvec) == 0, "k=3 L_0 tangent vector in T Delta_6")
        check(dvec[0] == dvec[1] and dvec[2] == dvec[3] and dvec[4] == dvec[5], "k=3 L_0 tangent in ker(b_bar)")
    check(mat_rank(L0_basis_k3) == 2, "affdim(L_0) == 2 == 5 - 3 for (k=3, m=3)")
    check(mat_rank(mat_sub(K_mats[0], K_mats[1])) == 3, "rank(K_1 - K_2) == 3 for lifting")

    print("[Section 4] Theorem 3(c) (exact (k=2, m=4) & (k=3, m=3) certificates + sub-polytopes) PASSED")


# ---------------------------------------------------------------------------
# Section 5: Theorem 4(a) (Strictly Elicitable !=> Orientable)
# ---------------------------------------------------------------------------

def section_5_theorem4_a() -> None:
    # 5.1 (mean, variance) global orientation identity:
    # V_mv((m, v), y) = (m - y, v - (y - m)^2) = [[1, 0], [-2m, 1]] * (m - y, v + m^2 - y^2)
    # H(m, v) = diag(v, 1) on V_mv gives v0*(m - m0)^2 + (v - v0)^2 > 0
    for m, v, m0, v0 in [
        (Fraction(2, 1), Fraction(3, 1), Fraction(-1, 2), Fraction(1, 5)),
        (Fraction(-5, 3), Fraction(1, 4), Fraction(4, 3), Fraction(7, 2)),
        (Fraction(0, 1), Fraction(1, 10), Fraction(3, 1), Fraction(1, 100)),
    ]:
        dx = (m - m0, v - v0)
        v_bar_mv = (m - m0, v - v0 - (m - m0) ** 2)
        H_diag = ((v, Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1)))
        lhs = vec_dot(dx, mat_vec(H_diag, v_bar_mv))
        rhs = v0 * (m - m0) ** 2 + (v - v0) ** 2
        check(lhs == rhs and lhs > 0, "Exact (mean, variance) global orientation identity")
        # Also verify change-of-basis from canonical V_can = (m - E[Y], v + m^2 - E[Y^2])
        v_bar_can = (m - m0, v + m * m - (v0 + m0 * m0))
        B_change = ((Fraction(1, 1), Fraction(0, 1)), (Fraction(-2, 1) * m, Fraction(1, 1)))
        check(mat_vec(B_change, v_bar_can) == v_bar_mv, "V_mv == [[1,0],[-2m,1]] * V_can")

    # 5.2 Single-shear bounded orientation & unbounded psi_quad failure
    # For psi_quad(u, v) = (u, v + u^2), on [-R, R], Lipschitz constant of u^2 is 2R,
    # so M > R^2 makes (du, dv + du*(u0+u)) . diag(M, 1) (du, dv) > 0.
    M_test = Fraction(5, 1)  # > R^2 for R = 2
    pts_1d = [Fraction(-2, 1), Fraction(-1, 2), Fraction(0, 1), Fraction(3, 4), Fraction(2, 1)]
    for u0 in pts_1d:
        for v0 in (Fraction(-1, 1), Fraction(1, 2)):
            for u in pts_1d:
                for v in (Fraction(-1, 1), Fraction(1, 2)):
                    if (u0, v0) == (u, v):
                        continue
                    du = u0 - u
                    dv = v0 - v
                    dP = u0 * u0 - u * u
                    val = M_test * du * du + dv * (dv + dP)
                    sq_form = (dv + fdiv(dP, 2)) ** 2 + (M_test * du * du - fdiv(dP * dP, 4))
                    check(val == sq_form and val > 0, "Bounded single-shear orientation exact square completion")

    # 5.3 Area-preserving quartic automorphism psi_4
    def psi4(u: Fraction, v: Fraction) -> tuple[Fraction, Fraction]:
        w = v + u * u
        return (u - Fraction(4, 1) * w * w, w)

    def psi4_inv(x: Fraction, y: Fraction) -> tuple[Fraction, Fraction]:
        u = x + Fraction(4, 1) * y * y
        return (u, y - u * u)

    def D_psi4(u: Fraction, v: Fraction):
        w = v + u * u
        return (
            (Fraction(1, 1) - Fraction(16, 1) * u * w, Fraction(-8, 1) * w),
            (Fraction(2, 1) * u, Fraction(1, 1)),
        )

    for u in (Fraction(-3, 2), Fraction(-1, 2), Fraction(0, 1), Fraction(1, 1), Fraction(5, 3)):
        for v in (Fraction(-2, 1), Fraction(0, 1), Fraction(3, 4)):
            x, y = psi4(u, v)
            check(psi4_inv(x, y) == (u, v), f"psi4_inv(psi4({u},{v})) == ({u},{v})")
            check(psi4(*psi4_inv(u, v)) == (u, v), f"psi4(psi4_inv({u},{v})) == ({u},{v})")
            check(mat_det(D_psi4(u, v)) == Fraction(1, 1), f"det(D psi4({u},{v})) == 1")
            # Local strict orientation via H_loc = D_psi4:
            # H_loc * J_V = D_psi4 * D_psi4^{-1} = I_2 > 0, and D_psi4^T * H_loc = D_psi4^T D_psi4 > 0
            J_loc = D_psi4(u, v)
            is_pd_loc, _ = ldlt_pd_check(mat_mul(mat_transpose(J_loc), J_loc))
            check(is_pd_loc, f"psi4 locally strictly orientable at ({u},{v})")

    # Verify P_1-integrable strictly consistent loss S(x, y) = ||psi4_inv(x)||^2 - 2 psi4_inv(x)^T y:
    # E_F[S(x, Y)] - E_F[S(T(F), Y)] == ||psi4_inv(x) - mu_F||^2 > 0 for x != T(F).
    for mu in ((Fraction(0, 1), Fraction(0, 1)), (Fraction(1, 1), Fraction(0, 1)), (Fraction(-1, 2), Fraction(3, 4))):
        t_mu = psi4(*mu)
        s_opt = vec_dot(mu, mu) - Fraction(2, 1) * vec_dot(mu, mu)
        for x_rep in ((Fraction(0, 1), Fraction(0, 1)), (Fraction(-3, 1), Fraction(1, 1)), (Fraction(1, 2), Fraction(-1, 3))):
            z = psi4_inv(*x_rep)
            s_val = vec_dot(z, z) - Fraction(2, 1) * vec_dot(z, mu)
            excess = s_val - s_opt
            diff_z = vec_sub(z, mu)
            check(excess == vec_dot(diff_z, diff_z), "Exact P_1-integrable loss excess == ||psi4_inv(x) - mu||^2")
            if x_rep == t_mu:
                check(excess == Fraction(0, 1), "Loss excess vanishes at x == T(F)")
            else:
                check(excess > Fraction(0, 1), "Loss excess strictly positive for x != T(F)")

    # Exact barycentric identity p0 = (1/3) q1 + (2/3) q2 and direct zero-regularity contradiction on int(Delta_3)
    p0 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    q1 = (Fraction(7, 12), Fraction(1, 3), Fraction(1, 12))
    q2 = (Fraction(5, 24), Fraction(1, 3), Fraction(11, 24))
    for name, p in (("p0", p0), ("q1", q1), ("q2", q2)):
        check(sum(p, Fraction(0, 1)) == Fraction(1, 1) and all(x > 0 for x in p), f"{name} in int(Delta_3)")
    p0_mix = vec_add(vec_scale(Fraction(1, 3), q1), vec_scale(Fraction(2, 3), q2))
    check(p0_mix == p0, "Exact barycentric identity p0 == (1/3)*q1 + (2/3)*q2 on int(Delta_3)")

    def uv_of_p(p):
        return (Fraction(4, 1) * (p[0] - Fraction(1, 3)), Fraction(4, 1) * (p[1] - Fraction(1, 3)))

    check(uv_of_p(p0) == (Fraction(0, 1), Fraction(0, 1)), "(u,v)(p0) == (0,0)")
    check(uv_of_p(q1) == (Fraction(1, 1), Fraction(0, 1)), "(u,v)(q1) == (1,0)")
    check(uv_of_p(q2) == (Fraction(-1, 2), Fraction(0, 1)), "(u,v)(q2) == (-1/2,0)")

    T_p0 = psi4(*uv_of_p(p0))
    T_q1 = psi4(*uv_of_p(q1))
    T_q2 = psi4(*uv_of_p(q2))
    check(T_p0 == (Fraction(0, 1), Fraction(0, 1)), "T(p0) == (0,0)")
    check(T_q1 == (Fraction(-3, 1), Fraction(1, 1)), "T(q1) == (-3, 1)")
    check(T_q2 == (Fraction(-3, 4), Fraction(1, 4)), "T(q2) == (-3/4, 1/4)")
    check(T_q2 == vec_scale(Fraction(1, 4), T_q1), "T(q2) == (1/4) T(q1)")
    # x_* = T(q2) lies strictly on the open line segment (T(q1), T(p0)): x_* = (1/4) T(q1) + (3/4) T(p0)
    x_star = vec_add(vec_scale(Fraction(1, 4), T_q1), vec_scale(Fraction(3, 4), T_p0))
    check(x_star == T_q2, "x_* = T(q2) == (1/4)*T(q1) + (3/4)*T(p0) on open segment (T(q1), 0)")

    # Direct non-orientability check without fiber-spanning:
    # For ANY affine V_tilde(0, p) vanishing at p0 = (1/3) q1 + (2/3) q2,
    # V_tilde(0, q1) == -2 * V_tilde(0, q2) and ip1 == -8 * ip2 (cannot both be > 0).
    # Test across a spanning basis of 2x3 matrices M with M * p0 == 0.
    ker_p0_rows = [
        (Fraction(1, 1), Fraction(-1, 1), Fraction(0, 1)),
        (Fraction(1, 1), Fraction(0, 1), Fraction(-1, 1)),
        (Fraction(2, 1), Fraction(-5, 1), Fraction(3, 1)),
        (Fraction(-4, 1), Fraction(1, 1), Fraction(3, 1)),
    ]
    for r1, r2 in zip(ker_p0_rows, ker_p0_rows[1:] + ker_p0_rows[:1], strict=True):
        M_cand = (r1, r2)
        check(mat_vec(M_cand, p0) == (Fraction(0, 1), Fraction(0, 1)), "Candidate V_tilde(0, p0) == 0")
        vq1 = mat_vec(M_cand, q1)
        vq2 = mat_vec(M_cand, q2)
        check(vq1 == vec_scale(Fraction(-2, 1), vq2), "Affinity at p0 forces V_tilde(0, q1) == -2 V_tilde(0, q2)")
        ip1 = vec_dot(vec_sub(T_p0, T_q1), vq1)
        ip2 = vec_dot(vec_sub(T_p0, T_q2), vq2)
        check(ip1 == Fraction(-8, 1) * ip2, "Direct orientation sign contradiction: ip1 == -8 * ip2")
        check(not (ip1 > 0 and ip2 > 0), "Cannot have both ip1 > 0 and ip2 > 0")

    # V_bar(0, q) = psi4_inv(0, 0) - uv_of_p(q) = -uv_of_p(q)
    V_q1 = vec_sub(psi4_inv(Fraction(0, 1), Fraction(0, 1)), uv_of_p(q1))
    V_q2 = vec_sub(psi4_inv(Fraction(0, 1), Fraction(0, 1)), uv_of_p(q2))
    check(V_q1 == (Fraction(-1, 1), Fraction(0, 1)), "V_bar(0, q1) == (-1, 0)")
    check(V_q2 == (Fraction(1, 2), Fraction(0, 1)), "V_bar(0, q2) == (1/2, 0)")

    M_q1 = outer(vec_sub(T_p0, T_q1), V_q1)
    M_q2 = outer(vec_sub(T_p0, T_q2), V_q2)
    zero_2x2 = ((Fraction(0, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(0, 1)))
    check(
        mat_add(mat_scale(Fraction(1, 1), M_q1), mat_scale(Fraction(8, 1), M_q2)) == zero_2x2,
        "Exact 2-point zero-sum: 1*(0 - T(q1))V(0,q1)^T + 8*(0 - T(q2))V(0,q2)^T == 0",
    )

    # Verify 3-point support {(-1,-1), (2,0), (0,2)} inside P_1(R^2) embeds (0,0), (1,0), (-1/2,0) in int(Delta_3)
    # and satisfies the exact same barycentric identity w0 == (1/3)*w1 + (2/3)*w2!
    support = (
        (Fraction(-1, 1), Fraction(-1, 1)),
        (Fraction(2, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(2, 1)),
    )
    w0 = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4))
    w1 = (Fraction(1, 4), Fraction(5, 8), Fraction(1, 8))
    w2 = (Fraction(5, 8), Fraction(1, 16), Fraction(5, 16))
    check(vec_add(vec_scale(Fraction(1, 3), w1), vec_scale(Fraction(2, 3), w2)) == w0, "P_1(R^2) barycentric w0 == (1/3)*w1 + (2/3)*w2")
    bary_targets = [
        ((Fraction(0, 1), Fraction(0, 1)), w0),
        ((Fraction(1, 1), Fraction(0, 1)), w1),
        ((Fraction(-1, 2), Fraction(0, 1)), w2),
    ]
    for target, w in bary_targets:
        check(sum(w, Fraction(0, 1)) == Fraction(1, 1) and all(wi > 0 for wi in w), f"Weights {w} in int(Delta_3)")
        mean = (
            sum((wi * pt[0] for wi, pt in zip(w, support, strict=True)), Fraction(0, 1)),
            sum((wi * pt[1] for wi, pt in zip(w, support, strict=True)), Fraction(0, 1)),
        )
        check(mean == target, f"3-point support mean matches {target}")

    print("[Section 5] Theorem 4(a) (single-shear, P_1-integrable loss, & direct psi_4 contradiction) PASSED")


# ---------------------------------------------------------------------------
# Section 6: Theorem 4(b) (Uniformly Globally Orientable !=> Elicitable)
# ---------------------------------------------------------------------------

def section_6_theorem4_b() -> None:
    I2 = ((Fraction(1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1)))
    J_rot = ((Fraction(1, 1), Fraction(-1, 1)), (Fraction(1, 1), Fraction(1, 1)))
    J_y = (I2, J_rot, I2, I2)
    b_y = (
        (Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1)),
        (Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1)),
    )

    def J_bar(p):
        fp = to_vec(p, expected_len=4)
        acc = mat_scale(fp[0], J_y[0])
        for pi, Ji in zip(fp[1:], J_y[1:], strict=True):
            acc = mat_add(acc, mat_scale(pi, Ji))
        return acc

    def b_bar(p):
        fp = to_vec(p, expected_len=4)
        acc = vec_scale(fp[0], b_y[0])
        for pi, bi in zip(fp[1:], b_y[1:], strict=True):
            acc = vec_add(acc, vec_scale(pi, bi))
        return acc

    def T_helicoid(p):
        fp = to_vec(p, expected_len=4)
        denom = Fraction(1, 1) + fp[1] * fp[1]
        return (
            fdiv(fp[2] + fp[1] * fp[3], denom),
            fdiv(-fp[1] * fp[2] + fp[3], denom),
        )

    def p_param(x1: Fraction, x2: Fraction, t: Fraction):
        p2 = t
        p3 = x1 - t * x2
        p4 = x2 + t * x1
        p1 = Fraction(1, 1) - p2 - p3 - p4
        return (p1, p2, p3, p4)

    # 6.1 Verify exact uniform global orientation (x - T(p))^T V_bar(x, p) == ||x - T(p)||_2^2
    # and exact closed-form T(p) == J_bar(p)^{-1} b_bar(p) across test points
    test_ps = [
        (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)),
        (Fraction(1, 10), Fraction(3, 10), Fraction(2, 10), Fraction(4, 10)),
        (Fraction(2, 7), Fraction(1, 7), Fraction(3, 7), Fraction(1, 7)),
    ]
    test_xs = [
        (Fraction(0, 1), Fraction(0, 1)),
        (Fraction(1, 2), Fraction(-3, 4)),
        (Fraction(-2, 5), Fraction(7, 3)),
    ]
    for p in test_ps:
        Jb = J_bar(p)
        bb = b_bar(p)
        check(mat_sym(Jb) == I2, "sym(J_bar(p)) == I_2 identically")
        check(mat_det(Jb) == Fraction(1, 1) + p[1] * p[1], "det(J_bar(p)) == 1 + p_2^2")
        tp = T_helicoid(p)
        check(mat_vec(Jb, tp) == bb, "J_bar(p) T(p) == b_bar(p)")
        for x in test_xs:
            v_bar = vec_sub(mat_vec(Jb, x), bb)
            dx = vec_sub(x, tp)
            check(vec_dot(dx, v_bar) == vec_dot(dx, dx), "(x - T(p))^T V_bar(x, p) == ||x - T(p)||_2^2")
            # Also verify directional line-segment identity v^T V_bar(T(p) + s v, p) == s * ||v||_2^2
            for s in (Fraction(-3, 2), Fraction(0, 1), Fraction(5, 7)):
                for v in ((Fraction(1, 1), Fraction(0, 1)), (Fraction(3, 5), Fraction(4, 5))):
                    x_s = vec_add(tp, vec_scale(s, v))
                    v_bar_s = vec_sub(mat_vec(Jb, x_s), bb)
                    check(
                        vec_dot(v, v_bar_s) == s * vec_dot(v, v),
                        "Exact directional orientation v^T V_bar(T(p)+sv, p) == s ||v||_2^2",
                    )

    # 6.2 Exact interval bounds proving p(U x [1/8, 1/4]) subset int(Delta_4)
    # Since p1, p2, p3, p4 are multilinear in (x1, x2, t), extrema on [1/10, 3/10]^2 x [1/8, 1/4]
    # are attained at the 8 corners of the box!
    x_ends = (Fraction(1, 10), Fraction(3, 10))
    t_ends = (Fraction(1, 8), Fraction(1, 4))
    min_coords = [Fraction(1, 1)] * 4
    for x1, x2, t in itertools.product(x_ends, x_ends, t_ends):
        p = p_param(x1, x2, t)
        check(sum(p, Fraction(0, 1)) == Fraction(1, 1), "sum p(x,t) == 1")
        for i in range(4):
            if p[i] < min_coords[i]:
                min_coords[i] = p[i]
        check(T_helicoid(p) == (x1, x2), f"T(p({x1},{x2},{t})) == ({x1},{x2})")
    check(all(c > 0 for c in min_coords), f"All 4 coordinates strictly positive on closure(U) x [1/8,1/4]: mins={min_coords}")
    check(min_coords[0] == Fraction(3, 20) and min_coords[0] > Fraction(3, 40), f"Exact min p1 == 3/20 > 3/40 (got {min_coords[0]})")
    check(min_coords[1] == Fraction(1, 8), f"Exact min p2 == 1/8 (got {min_coords[1]})")
    check(min_coords[2] == Fraction(1, 40), f"Exact min p3 == 1/40 (got {min_coords[2]})")
    check(min_coords[3] == Fraction(9, 80), f"Exact min p4 == 9/80 (got {min_coords[3]})")

    # 6.3 Exact subgradient rotation & 4-corner boundary cancellation algebra
    def R_t(t: Fraction):
        return ((Fraction(1, 1), -t), (t, Fraction(1, 1)))

    t0 = Fraction(1, 8)
    t1 = Fraction(1, 4)
    Rt0_T = mat_transpose(R_t(t0))
    Rt1_T = mat_transpose(R_t(t1))
    M_rel = mat_mul(Rt1_T, mat_inv(Rt0_T))
    alpha = Fraction(66, 65)
    beta = Fraction(8, 65)
    J_T = ((Fraction(0, 1), Fraction(1, 1)), (Fraction(-1, 1), Fraction(0, 1)))
    M_expected = mat_add(mat_scale(alpha, I2), mat_scale(beta, J_T))
    check(M_rel == M_expected, "Exact identity R_{1/4}^T (R_{1/8}^T)^{-1} == (66/65) I_2 + (8/65) J^T")

    # Verify exact algebraic cancellation: for any symbolic/test vector field h(x),
    # g^{(t)}(x) = R_t^T h(x), check (I_disc(t1) - alpha I_disc(t0)) / (-beta)
    # equals the positive sum of the two edge differences on a Riemann midpoint grid!
    h_grid = {
        (i, j): (Fraction(3 * i + 2 * j + 1, 7), Fraction(-i + 5 * j + 2, 11))
        for i in (0, 1, 2)
        for j in (0, 1, 2)
    }

    def g_at(t: Fraction, ij: tuple[int, int]):
        return mat_vec(mat_transpose(R_t(t)), h_grid[ij])

    # Discrete boundary sum matching I(t) at midpoint sample (i=1 on horizontal, j=1 on vertical)
    def I_sample(t: Fraction) -> Fraction:
        return (g_at(t, (1, 0))[0] - g_at(t, (1, 2))[0]) + (g_at(t, (2, 1))[1] - g_at(t, (0, 1))[1])

    lhs_cancel = fdiv(I_sample(t1) - alpha * I_sample(t0), -beta)
    rhs_pos_sum = (g_at(t0, (1, 2))[1] - g_at(t0, (1, 0))[1]) + (g_at(t0, (2, 1))[0] - g_at(t0, (0, 1))[0])
    check(lhs_cancel == rhs_pos_sum, "Exact 4-corner linear-combination sign identity (I(t1) - alpha I(t0))/(-beta)")

    # 6.4 Theorem 4(c): Relabeled twisted helicoid (NEITHER orientable NOR elicitable)
    # Verify exact norm bound ||T(p)||^2 == (p3^2 + p4^2)/(1 + p2^2) < 1 on int(Delta_4)
    for p in test_ps:
        tp = T_helicoid(p)
        num = (p[2] + p[1] * p[3]) ** 2 + (-p[1] * p[2] + p[3]) ** 2
        factored = (Fraction(1, 1) + p[1] * p[1]) * (p[2] * p[2] + p[3] * p[3])
        check(num == factored, "Exact norm numerator identity (p3+p2 p4)^2 + (-p2 p3+p4)^2 == (1+p2^2)(p3^2+p4^2)")
        norm_sq = vec_dot(tp, tp)
        check(norm_sq == fdiv(p[2] * p[2] + p[3] * p[3], Fraction(1, 1) + p[1] * p[1]), "Exact ||T(p)||^2 formula")
        check(norm_sq < Fraction(1, 1), f"||T(p)||^2 < 1 at p={p}")

    z_new = (Fraction(2, 1), Fraction(1, 8))
    check(vec_dot(z_new, z_new) == Fraction(257, 64) and vec_dot(z_new, z_new) > Fraction(1, 1), "z_new = (2, 1/8) strictly outside A (||z_new||^2 = 257/64 > 1)")

    a_rep = (Fraction(1, 8), Fraction(1, 8))
    m_rep = (Fraction(3, 16), Fraction(1, 8))
    b_rep = (Fraction(1, 4), Fraction(1, 8))
    p_minus = p_param(a_rep[0], a_rep[1], Fraction(1, 8))
    p_mid = p_param(m_rep[0], m_rep[1], Fraction(1, 8))
    p_plus = p_param(b_rep[0], b_rep[1], Fraction(1, 8))
    check(p_minus == (Fraction(5, 8), Fraction(1, 8), Fraction(7, 64), Fraction(9, 64)), "Exact p_minus coordinates")
    check(p_mid == (Fraction(71, 128), Fraction(1, 8), Fraction(11, 64), Fraction(19, 128)), "Exact p_mid coordinates")
    check(p_plus == (Fraction(31, 64), Fraction(1, 8), Fraction(15, 64), Fraction(5, 32)), "Exact p_plus coordinates")
    for name, p in (("p_minus", p_minus), ("p_mid", p_mid), ("p_plus", p_plus)):
        check(sum(p, Fraction(0, 1)) == Fraction(1, 1) and all(c > 0 for c in p), f"{name} in int(Delta_4)")
    check(
        vec_add(vec_scale(Fraction(1, 2), p_minus), vec_scale(Fraction(1, 2), p_plus)) == p_mid,
        "Exact midpoint identity p_mid == (1/2)*p_minus + (1/2)*p_plus",
    )
    check(T_helicoid(p_minus) == a_rep and T_helicoid(p_mid) == m_rep and T_helicoid(p_plus) == b_rep, "Original helicoid values at p_minus, p_mid, p_plus")

    def T_relabeled(p):
        val = T_helicoid(p)
        return z_new if val == a_rep else val

    check(T_relabeled(p_minus) == z_new, "T_tilde(p_minus) == (2, 1/8)")
    check(T_relabeled(p_mid) == m_rep, "T_tilde(p_mid) == (3/16, 1/8) unchanged")
    check(T_relabeled(p_plus) == b_rep, "T_tilde(p_plus) == (1/4, 1/8)")
    disp_minus = vec_sub(m_rep, T_relabeled(p_minus))
    disp_plus = vec_sub(m_rep, T_relabeled(p_plus))
    check(disp_minus == (Fraction(-29, 16), Fraction(0, 1)), "m - T_tilde(p_minus) == (-29/16, 0)")
    check(disp_plus == (Fraction(-1, 16), Fraction(0, 1)), "m - T_tilde(p_plus) == (-1/16, 0)")
    check(disp_minus == vec_scale(Fraction(29, 1), disp_plus), "Same-side displacement: m - T_tilde(p_minus) == 29*(m - T_tilde(p_plus))")

    # Verify directly across a basis of affine maps V_tilde(m, .) vanishing at p_mid that ip_minus == -29 * ip_plus
    # Basis of ker(p_mid^T) in R^4:
    ker_pmid_rows = [
        (Fraction(16, 1), Fraction(-71, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(11, 1), Fraction(-8, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(19, 1), Fraction(0, 1), Fraction(-16, 1)),
    ]
    for r1, r2 in zip(ker_pmid_rows, ker_pmid_rows[1:] + ker_pmid_rows[:1], strict=True):
        M_relab = (r1, r2)
        check(mat_vec(M_relab, p_mid) == (Fraction(0, 1), Fraction(0, 1)), "Candidate V_tilde(m, p_mid) == 0")
        vm = mat_vec(M_relab, p_minus)
        vp = mat_vec(M_relab, p_plus)
        check(vm == vec_scale(Fraction(-1, 1), vp), "Affinity at p_mid forces V_tilde(m, p_minus) == -V_tilde(m, p_plus)")
        ip_m = vec_dot(disp_minus, vm)
        ip_p = vec_dot(disp_plus, vp)
        check(ip_m == Fraction(-29, 1) * ip_p, "Relabeled helicoid orientation contradiction: ip_minus == -29 * ip_plus")
        check(not (ip_m > 0 and ip_p > 0), "Cannot have both ip_minus > 0 and ip_plus > 0")

    # 6.5 Theorem 4(d): k = 3 fixed-mass disjoint-outcome-block product lift on int(Delta_6)
    def lift_iota_k3(p):
        fp = to_vec(p, expected_len=4)
        return (
            Fraction(1, 2) * fp[0],
            Fraction(1, 2) * fp[1],
            Fraction(1, 2) * fp[2],
            Fraction(1, 2) * fp[3],
            Fraction(1, 4),
            Fraction(1, 4),
        )

    def T_lift_k3(P):
        fP = to_vec(P, expected_len=6)
        w = sum(fP[:4], Fraction(0, 1))
        pi = tuple(fdiv(c, w) for c in fP[:4])
        t0 = T_helicoid(pi)
        return (t0[0], t0[1], fP[4])

    for p in test_ps:
        P_emb = lift_iota_k3(p)
        check(sum(P_emb, Fraction(0, 1)) == Fraction(1, 1) and all(c > 0 for c in P_emb), "iota(p) in int(Delta_6)")
        w_emb = sum(P_emb[:4], Fraction(0, 1))
        check(w_emb == Fraction(1, 2) and w_emb > Fraction(1, 4), "Fixed block-1 mass w(iota(p)) == 1/2 > 1/4")
        t0_p = T_helicoid(p)
        check(T_lift_k3(P_emb) == (t0_p[0], t0_p[1], Fraction(1, 4)), "T_3(iota(p)) == (T_0(p), 1/4)")
        # Check orientation inner product on general X = (x, r) for lifted V_3
        for x in test_xs:
            for r in (Fraction(1, 4), Fraction(1, 3)):
                X = (x[0], x[1], r)
                v0_bar = vec_sub(mat_vec(J_bar(p), x), b_bar(p))
                v3_bar = (w_emb * v0_bar[0], w_emb * v0_bar[1], r - P_emb[4])
                dX = vec_sub(X, T_lift_k3(P_emb))
                dx = vec_sub(x, t0_p)
                dr = r - P_emb[4]
                check(
                    vec_dot(dX, v3_bar) == w_emb * vec_dot(dx, dx) + dr * dr,
                    "Exact lifted orientation identity (X - T_3(P))^T V_3(X, P) == w(P)||dx||^2 + ||dr||^2",
                )

    print("[Section 6] Theorem 4(b)-(d) (twisted helicoid, relabeled Quadrant 4, & k=3 product lift) PASSED")


def main() -> int:
    section_0_ast_and_negative_controls()
    section_1_theorem1()
    section_2_theorem2()
    section_3_theorem3_ab()
    section_4_theorem3_c()
    section_5_theorem4_a()
    section_6_theorem4_b()
    print(f"ALL VERIFICATION CHECKS PASSED ({CHECKS_PASSED} exact checks, 0 floats, 0 asserts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
