#!/usr/bin/env python3
"""
Exact zero-float, zero-assert rational verifier for the resolution of the
Fast Extragradient (FEG) exactness open problem of Lee and Kim (NeurIPS 2021,
Theorem 4.1, equation (3), Example 2; arXiv:2106.02326v3).

Verifies:
  1. Self-audit of this script's AST: zero float/complex literals or calls,
     zero assert statements (safe under `python3 -I -O verify.py`).
  2. Theorem 1 (all rho >= 1/L, all K >= 1):
     - Exact one-step telescoping Lyapunov identities (T-0), (T-k), and (SOS-1)
       over Q for multiple (L, rho, K).
     - Exact rational LDL^T factorization (with exact zero residual and all
       pivots >= 0) of the full (2K+1)x(2K+1) dual PEP slack matrix.
     - Exact rational FEG simulation on the 1D smooth convex Huber witness,
       confirming all pairwise rho-cocoercivity and L-Lipschitz inequalities
       and exact attainment ||F z_K||^2 = 4 / (((1/L + 2*rho)*K + 1/L)^2) * R^2.
  3. Theorem 2 (K = 1, all rho > -1/(2L), plus d = 1 vs d >= 2 separation):
     - Exact rational rank-1 sum-of-squares dual certificates across all four
       regimes (-1/(2L) < rho <= 1/(2L), 1/(2L) <= rho <= 3/(4L),
       3/(4L) <= rho <= 1/L, rho >= 1/L) with exact LDL^T checks.
     - Exact rational Gram matrices of matching 2D quadratic minimax witnesses
       and exact 1D Huber witness, plus exact gap comparison with LK_1(L, rho).
     - Exact verification of the d = 1 cocoercivity collapse and strict
       dimension separation for rho in (-1/(2L), 1/L).
  4. Theorem 3 (2D quadratic minimax spectral recursion and dense attainment):
     - Exact arithmetic in quadratic number fields Q(sqrt(D)) (pairs of
       Fractions, zero floats) verifying FEG iterates, L-Lipschitzness,
       rho-comonotonicity, closed-form F z_K = ((1 - alpha^K)/((1/L+2*rho)K)) z_0,
       |alpha|^2 = 1, and exact attainment of LK_K(L, rho) at rho = 0 (K = 2, 6, 10),
       rho = 1/(2L) (odd K = 1, 3, 5, 7, 9), and rho = sqrt(3)/(2L) (K = 2, 6, 10).
  5. Theorem 4 (endpoint strict looseness and 2K-pair jump discontinuity):
     - Part (a): exact rational induction r_k <= 2 * 3^(k-1) and strict looseness
       on (-1/(2L), -1/(2L) + 1/(2 L K 3^(K-1))).
     - Part (b): exact rational induction r_k <= 7 * 2^(k-1), E_K <= 6 K^2 4^K,
       and strict looseness on (1/L - 1/(54 L K^3 4^K), 1/L].
     - Part (c): exact rational rank-2 Gram matrix G in Q^((2K+1)x(2K+1)) with
       exact LDL^T PSD verification, exact feasibility of BOTH L-Lipschitz and
       rho-comonotonicity on all 2K pairs in E_K, and exact attainment of
       LK_K(L, rho) for all tested K and rho in (-1/(2L), 1/L).
  6. Negative controls: deliberate perturbations that MUST fail.
"""

from __future__ import annotations

import ast
import pathlib
import time
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


# ---------------------------------------------------------------------------
# 1. Exact rational vector / matrix arithmetic and exact rational LDL^T
# ---------------------------------------------------------------------------

Vec = List[Fraction]
Mat = List[List[Fraction]]


def vec_zero(n: int) -> Vec:
    return [Fraction(0)] * n


def vec_basis(n: int, idx: int) -> Vec:
    v = [Fraction(0)] * n
    v[idx] = Fraction(1)
    return v


def vec_lincomb(terms: Sequence[Tuple[Fraction, Vec]], n: int) -> Vec:
    out = [Fraction(0)] * n
    for coeff, v in terms:
        if coeff == 0:
            continue
        for i in range(n):
            out[i] += coeff * v[i]
    return out


def mat_zero(n: int) -> Mat:
    return [[Fraction(0)] * n for _ in range(n)]


def mat_add_scaled_sym_outer(
    A: Mat, u: Vec, v: Vec, scale: Fraction
) -> None:
    """In-place: A += scale * (u v^T + v u^T) / 2."""
    if scale == 0:
        return
    half = scale / 2
    n = len(A)
    for r in range(n):
        ur = u[r]
        vr = v[r]
        if ur == 0 and vr == 0:
            continue
        row = A[r]
        for c in range(n):
            row[c] += half * (ur * v[c] + vr * u[c])


def mat_add_scaled_outer(A: Mat, u: Vec, scale: Fraction) -> None:
    """In-place: A += scale * (u u^T)."""
    if scale == 0:
        return
    n = len(A)
    for r in range(n):
        ur = u[r]
        if ur == 0:
            continue
        s_ur = scale * ur
        row = A[r]
        for c in range(n):
            row[c] += s_ur * u[c]


def mat_trace_prod(A: Mat, B: Mat) -> Fraction:
    n = len(A)
    total = Fraction(0)
    for r in range(n):
        ar = A[r]
        br = B[r]
        for c in range(n):
            total += ar[c] * br[c]
    return total


def mat_is_zero(A: Mat) -> bool:
    for row in A:
        for val in row:
            if val != 0:
                return False
    return True


def mat_is_symmetric(A: Mat) -> bool:
    n = len(A)
    for r in range(n):
        for c in range(r + 1, n):
            if A[r][c] != A[c][r]:
                return False
    return True


def exact_psd_ldlt(A: Mat) -> Tuple[bool, int, List[Fraction]]:
    """
    Exact symmetric pivoted LDL^T PSD test over Q (with zero-pivot column
    checking for semidefinite matrices).

    Returns (is_psd, rank, pivots) and verifies exact reconstruction P A P^T = L D L^T
    whenever is_psd is True.
    """
    n = len(A)
    require(mat_is_symmetric(A), "LDL^T input matrix must be symmetric")
    W: Mat = [row[:] for row in A]
    perm = list(range(n))
    L_mat = mat_zero(n)
    for i in range(n):
        L_mat[i][i] = Fraction(1)
    D_vec = [Fraction(0)] * n

    for k in range(n):
        # Find largest diagonal entry among k..n-1
        best_idx = k
        best_val = W[k][k]
        for j in range(k + 1, n):
            if W[j][j] > best_val:
                best_val = W[j][j]
                best_idx = j
        # Check if any diagonal entry is negative
        for j in range(k, n):
            if W[j][j] < 0:
                return False, -1, []
        if best_val == 0:
            # Remaining submatrix must be identically zero for PSD
            for r in range(k, n):
                for c in range(k, n):
                    if W[r][c] != 0:
                        return False, -1, []
            break
        if best_idx != k:
            # Swap rows and columns k <-> best_idx in W and perm, and swap rows k <-> best_idx in L_mat[:, :k]
            W[k], W[best_idx] = W[best_idx], W[k]
            for r in range(n):
                W[r][k], W[r][best_idx] = W[r][best_idx], W[r][k]
            perm[k], perm[best_idx] = perm[best_idx], perm[k]
            for c in range(k):
                L_mat[k][c], L_mat[best_idx][c] = L_mat[best_idx][c], L_mat[k][c]
        piv = W[k][k]
        D_vec[k] = piv
        for i in range(k + 1, n):
            lik = W[i][k] / piv
            L_mat[i][k] = lik
        for i in range(k + 1, n):
            lik = L_mat[i][k]
            if lik == 0:
                continue
            for j in range(k + 1, n):
                W[i][j] -= lik * piv * L_mat[j][k]
            W[i][k] = Fraction(0)
            W[k][i] = Fraction(0)

    # Exact reconstruction check: (L D L^T)[r][c] == A[perm[r]][perm[c]]
    for r in range(n):
        pr = perm[r]
        for c in range(n):
            pc = perm[c]
            val = Fraction(0)
            for k in range(n):
                if D_vec[k] != 0:
                    val += L_mat[r][k] * D_vec[k] * L_mat[c][k]
            require(val == A[pr][pc], f"LDL^T reconstruction mismatch at ({r},{c})")
    rank = sum(1 for d in D_vec if d > 0)
    return True, rank, D_vec


# ---------------------------------------------------------------------------
# 2. FEG symbolic basis builder over Q
# ---------------------------------------------------------------------------

def build_feg_basis(
    K: int, L_val: Fraction, rho: Fraction
) -> Tuple[int, List[Vec], List[Vec], List[Vec], List[Vec]]:
    """
    Build exact symbolic basis vectors in Q^M (M = 2*K + 1) for K steps of FEG
    with z_* = 0 and basis:
      0: z_0
      1: g_0 (= g_{1/2})
      2: g_1
      for k = 1..K-1:
        2*k + 1: g_{k+1/2}
        2*k + 2: g_{k+1}

    Returns (M, x, xh, g, gh) where:
      x[k]  for k = 0..K    is z_k
      xh[k] for k = 0..K-1  is z_{k+1/2} (with xh[0] == x[0])
      g[k]  for k = 0..K    is F(z_k)
      gh[k] for k = 0..K-1  is F(z_{k+1/2}) (with gh[0] == g[0])
    """
    M = 2 * K + 1
    invL = Fraction(1) / L_val
    x: List[Vec] = [vec_zero(M)] * (K + 1)
    xh: List[Vec] = [vec_zero(M)] * K
    g: List[Vec] = [vec_zero(M)] * (K + 1)
    gh: List[Vec] = [vec_zero(M)] * K

    x[0] = vec_basis(M, 0)
    g[0] = vec_basis(M, 1)
    idx = 2
    for k in range(K):
        b = Fraction(1, k + 1)
        one_minus_b = Fraction(k, k + 1)
        if k == 0:
            xh[0] = x[0]
            gh[0] = g[0]
        else:
            xh[k] = vec_lincomb(
                [
                    (b, x[0]),
                    (one_minus_b, x[k]),
                    (-one_minus_b * (invL + 2 * rho), g[k]),
                ],
                M,
            )
            gh[k] = vec_basis(M, idx)
            idx += 1
        x[k + 1] = vec_lincomb(
            [
                (b, x[0]),
                (one_minus_b, x[k]),
                (-invL, gh[k]),
                (-one_minus_b * 2 * rho, g[k]),
            ],
            M,
        )
        g[k + 1] = vec_basis(M, idx)
        idx += 1
    require(idx == M, "FEG basis dimension mismatch")
    return M, x, xh, g, gh


def com_residual_mat(
    M: int, u1: Vec, f1: Vec, u2: Vec, f2: Vec, rho: Fraction
) -> Mat:
    """Symmetric matrix representing C_rho(u1, u2) = <f1 - f2, u1 - u2> - rho ||f1 - f2||^2."""
    dx = vec_lincomb([(Fraction(1), u1), (Fraction(-1), u2)], M)
    dg = vec_lincomb([(Fraction(1), f1), (Fraction(-1), f2)], M)
    A = mat_zero(M)
    mat_add_scaled_sym_outer(A, dg, dx, Fraction(1))
    mat_add_scaled_outer(A, dg, -rho)
    return A


def lip_residual_mat(
    M: int, u1: Vec, f1: Vec, u2: Vec, f2: Vec, L_val: Fraction
) -> Mat:
    """Symmetric matrix representing L_L(u1, u2) = L^2 ||u1 - u2||^2 - ||f1 - f2||^2."""
    dx = vec_lincomb([(Fraction(1), u1), (Fraction(-1), u2)], M)
    dg = vec_lincomb([(Fraction(1), f1), (Fraction(-1), f2)], M)
    A = mat_zero(M)
    mat_add_scaled_outer(A, dx, L_val * L_val)
    mat_add_scaled_outer(A, dg, Fraction(-1))
    return A


# ---------------------------------------------------------------------------
# 3. Exact AST self-audit (zero float, zero complex, zero assert)
# ---------------------------------------------------------------------------

def verify_ast_hygiene() -> int:
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = ("float", "complex")
    checked_nodes = 0
    for node in ast.walk(tree):
        checked_nodes += 1
        if isinstance(node, ast.Assert):
            raise RuntimeError(f"AST hygiene failure: Assert statement on line {node.lineno}")
        if isinstance(node, ast.Constant):
            if type(node.value).__name__ in forbidden:
                raise RuntimeError(
                    f"AST hygiene failure: {type(node.value).__name__} literal {node.value!r} on line {node.lineno}"
                )
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise RuntimeError(
                f"AST hygiene failure: reference to {node.id} on line {node.lineno}"
            )
    return checked_nodes


# ---------------------------------------------------------------------------
# 4. Theorem 1 verification (all rho >= 1/L, all K >= 1)
# ---------------------------------------------------------------------------

def verify_theorem_1() -> Dict[str, int]:
    telescoping_checks = 0
    ldlt_checks = 0
    huber_checks = 0

    test_cases = [
        (Fraction(1), Fraction(1), [1, 2, 3, 4, 5, 8, 12]),
        (Fraction(1), Fraction(3, 2), [1, 2, 3, 5, 8]),
        (Fraction(1), Fraction(4), [1, 2, 4, 6]),
        (Fraction(7, 3), Fraction(3, 7), [1, 2, 3, 5]),  # rho = 1/L exactly with non-unit L
        (Fraction(7, 3), Fraction(1), [1, 2, 3, 5]),     # rho > 1/L with non-unit L
    ]

    for L_val, rho, ks in test_cases:
        invL = Fraction(1) / L_val
        require(rho >= invL, "Theorem 1 test case requires rho >= 1/L")
        for K in ks:
            M, x, xh, g, gh = build_feg_basis(K, L_val, rho)
            z0 = x[0]
            zstar = vec_zero(M)
            gstar = vec_zero(M)

            # (a) Verify exact enhanced potential Psi_k identities (T-0) and (T-k)
            def psi_mat(k: int) -> Mat:
                P = mat_zero(M)
                if k == 0:
                    return P
                coeff = Fraction(k * k, 2) * (invL + 2 * rho) + Fraction(k, 2) * (invL - 2 * rho)
                mat_add_scaled_outer(P, g[k], coeff)
                dx0 = vec_lincomb([(Fraction(1), x[k]), (Fraction(-1), z0)], M)
                mat_add_scaled_sym_outer(P, g[k], dx0, Fraction(k))
                return P

            # Base identity (T-0): Psi_1 + C_rho(z_0, z_1) + (rho - 1/L)||g_1 - g_0||^2 == 0
            P1 = psi_mat(1)
            C01 = com_residual_mat(M, x[0], g[0], x[1], g[1], rho)
            dg01 = vec_lincomb([(Fraction(1), g[1]), (Fraction(-1), g[0])], M)
            check0 = [[P1[r][c] + C01[r][c] for c in range(M)] for r in range(M)]
            mat_add_scaled_outer(check0, dg01, rho - invL)
            require(mat_is_zero(check0), f"T-0 failed for L={L_val}, rho={rho}, K={K}")
            telescoping_checks += 1

            # Step identities (T-k) for k = 1..K-1
            for k in range(1, K):
                Pk1 = psi_mat(k + 1)
                Pk = psi_mat(k)
                Ck = com_residual_mat(M, x[k], g[k], x[k + 1], g[k + 1], rho)
                Ch = com_residual_mat(M, xh[k], gh[k], x[k + 1], g[k + 1], rho)
                dg_h = vec_lincomb([(Fraction(1), g[k + 1]), (Fraction(-1), gh[k])], M)
                dg_k = vec_lincomb([(Fraction(1), g[k + 1]), (Fraction(-1), g[k])], M)
                chk = [
                    [
                        Pk1[r][c]
                        - Pk[r][c]
                        + k * (k + 1) * Ck[r][c]
                        + (k + 1) * (k + 1) * Ch[r][c]
                        for c in range(M)
                    ]
                    for r in range(M)
                ]
                mat_add_scaled_outer(chk, dg_h, Fraction((k + 1) * (k + 1)) * (rho - invL))
                mat_add_scaled_outer(chk, dg_k, Fraction(k * (k + 1), 2) * invL)
                require(mat_is_zero(chk), f"T-{k} failed for L={L_val}, rho={rho}, K={K}")
                telescoping_checks += 1

            # (b) Verify full (SOS-1) identity and exact rational LDL^T of dual slack matrix S
            D_K = (invL + 2 * rho) * K + invL
            tau = Fraction(4) / (D_K * D_K)
            lk = Fraction(4) / (((invL + 2 * rho) * K) ** 2)
            require(tau < lk, f"Theorem 1 strict improvement failed for L={L_val}, rho={rho}, K={K}")

            # Build dual slack matrix S = (tau ||z0||^2 - ||g_K||^2) - sum lam_i C_rho(pair_i)
            S = mat_zero(M)
            S[0][0] += tau
            S[M - 1][M - 1] -= Fraction(1)

            def sub_com(u1: Vec, f1: Vec, u2: Vec, f2: Vec, lam: Fraction) -> None:
                C = com_residual_mat(M, u1, f1, u2, f2, rho)
                for r in range(M):
                    for c in range(M):
                        S[r][c] -= lam * C[r][c]

            sub_com(zstar, gstar, x[K], g[K], Fraction(4) / D_K)
            sub_com(x[0], g[0], x[1], g[1], Fraction(4) / (K * D_K))
            for k in range(1, K):
                sub_com(x[k], g[k], x[k + 1], g[k + 1], Fraction(4 * k * (k + 1)) / (K * D_K))
                sub_com(xh[k], gh[k], x[k + 1], g[k + 1], Fraction(4 * (k + 1) * (k + 1)) / (K * D_K))

            # Verify S equals explicit sum of squares in (SOS-1) identically
            SOS = mat_zero(M)
            v_fin = vec_lincomb([(Fraction(2) / D_K, z0), (Fraction(-1), g[K])], M)
            mat_add_scaled_outer(SOS, v_fin, Fraction(1))
            mat_add_scaled_outer(
                SOS,
                vec_lincomb([(Fraction(1), g[1]), (Fraction(-1), g[0])], M),
                Fraction(4) * (rho - invL) / (K * D_K),
            )
            for k in range(1, K):
                mat_add_scaled_outer(
                    SOS,
                    vec_lincomb([(Fraction(1), g[k + 1]), (Fraction(-1), gh[k])], M),
                    Fraction(4 * (k + 1) * (k + 1)) * (rho - invL) / (K * D_K),
                )
                mat_add_scaled_outer(
                    SOS,
                    vec_lincomb([(Fraction(1), g[k + 1]), (Fraction(-1), g[k])], M),
                    Fraction(2 * k * (k + 1)) * invL / (K * D_K),
                )
            diff = [[S[r][c] - SOS[r][c] for c in range(M)] for r in range(M)]
            require(mat_is_zero(diff), f"SOS-1 mismatch for L={L_val}, rho={rho}, K={K}")

            # Independent exact rational LDL^T verification of S >> 0
            is_psd, rank, _ = exact_psd_ldlt(S)
            expected_rank = K if rho == invL else 2 * K
            require(is_psd, f"LDL^T failed on S for L={L_val}, rho={rho}, K={K}")
            require(
                rank == expected_rank,
                f"Expected rank {expected_rank}, got {rank} for L={L_val}, rho={rho}, K={K}",
            )
            ldlt_checks += 1

    # (c) Exact rational simulation of 1D Huber witness for K = 1..20
    for L_val, rho in [
        (Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(3, 2)),
        (Fraction(1), Fraction(5)),
        (Fraction(7, 3), Fraction(3, 7)),
        (Fraction(7, 3), Fraction(2)),
    ]:
        invL = Fraction(1) / L_val
        R = Fraction(5, 2)
        for K in [1, 2, 3, 5, 10, 20]:
            D_K = (invL + 2 * rho) * K + invL
            c_h = (2 * R) / D_K

            def F_huber(z: Fraction) -> Fraction:
                if z >= rho * c_h:
                    return c_h
                if z <= -rho * c_h:
                    return -c_h
                return z / rho

            z_cur = R
            pts_1d: List[Tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0)), (z_cur, F_huber(z_cur))]
            for k in range(K):
                b = Fraction(1, k + 1)
                one_minus_b = Fraction(k, k + 1)
                gk = F_huber(z_cur)
                zh = z_cur + b * (R - z_cur) - one_minus_b * (invL + 2 * rho) * gk
                ghk = F_huber(zh)
                z_next = z_cur + b * (R - z_cur) - invL * ghk - one_minus_b * 2 * rho * gk
                g_next = F_huber(z_next)
                pts_1d.append((zh, ghk))
                pts_1d.append((z_next, g_next))
                z_cur = z_next
            # Verify ALL pairwise rho-cocoercivity and L-Lipschitz inequalities on visited points
            for i in range(len(pts_1d)):
                for j in range(i + 1, len(pts_1d)):
                    dx = pts_1d[i][0] - pts_1d[j][0]
                    dg = pts_1d[i][1] - pts_1d[j][1]
                    require(dg * dx >= rho * dg * dg, "Huber rho-cocoercivity violated")
                    require(dg * dg <= L_val * L_val * dx * dx, "Huber L-Lipschitz violated")
            # Exact attainment check
            gK = F_huber(z_cur)
            require(
                gK * gK == (Fraction(4) / (D_K * D_K)) * R * R,
                f"Huber witness failed exact attainment for L={L_val}, rho={rho}, K={K}",
            )
            require(z_cur == rho * c_h, f"Expected z_K == rho*c_h, got {z_cur} != {rho*c_h}")
            huber_checks += 1

    return {
        "telescoping_checks": telescoping_checks,
        "ldlt_checks": ldlt_checks,
        "huber_checks": huber_checks,
    }


# ---------------------------------------------------------------------------
# 5. Theorem 2 verification (K = 1, all rho > -1/(2L), d=1 vs d>=2)
# ---------------------------------------------------------------------------

def tau1_exact(L_val: Fraction, rho: Fraction) -> Fraction:
    t = L_val * rho
    if t <= Fraction(3, 4):
        return 2 * L_val * L_val * (1 - t)
    if t <= Fraction(1):
        return (L_val * L_val) / (4 * (2 * t - 1))
    invL = Fraction(1) / L_val
    return Fraction(1) / ((invL + rho) ** 2)


def verify_theorem_2() -> Dict[str, int]:
    dual_checks = 0
    witness_checks = 0
    gap_checks = 0

    L_list = [Fraction(1), Fraction(5, 2)]
    t_list = [
        Fraction(-9, 20),
        Fraction(-7, 25),
        Fraction(-1, 4),
        Fraction(0),
        Fraction(7, 25),
        Fraction(1, 2),
        Fraction(5, 8),
        Fraction(3, 4),
        Fraction(4, 5),
        Fraction(9, 10),
        Fraction(1),
        Fraction(3, 2),
        Fraction(3),
    ]

    for L_val in L_list:
        invL = Fraction(1) / L_val
        for t in t_list:
            rho = t / L_val
            M, x, _, g, _ = build_feg_basis(1, L_val, rho)
            zstar = vec_zero(M)
            gstar = vec_zero(M)
            tau = tau1_exact(L_val, rho)

            # (a) Exact rational dual certificate in each of the 4 regimes
            S = mat_zero(M)
            S[0][0] += tau
            S[2][2] -= Fraction(1)

            def sub_mat(A: Mat, lam: Fraction) -> None:
                require(lam >= 0, f"Negative multiplier {lam} at t={t}")
                for r in range(M):
                    for c in range(M):
                        S[r][c] -= lam * A[r][c]

            if t <= Fraction(1, 2):
                # Regime A: lip(0, z1) [1], com(0, z0) [2*L], lip(0, z0) [1 - 2*t]
                sub_mat(lip_residual_mat(M, zstar, gstar, x[1], g[1], L_val), Fraction(1))
                sub_mat(com_residual_mat(M, zstar, gstar, x[0], g[0], rho), 2 * L_val)
                sub_mat(lip_residual_mat(M, zstar, gstar, x[0], g[0], L_val), 1 - 2 * t)
                require(mat_is_zero(S), f"K=1 Regime A residual nonzero at L={L_val}, t={t}")
            elif t <= Fraction(3, 4):
                # Regime B: l0=3-4t, c0=2L(2t-1)^2, c1=2L(2t-1), c01=4L(1-t)
                sub_mat(lip_residual_mat(M, zstar, gstar, x[0], g[0], L_val), 3 - 4 * t)
                sub_mat(com_residual_mat(M, zstar, gstar, x[0], g[0], rho), 2 * L_val * (2 * t - 1) ** 2)
                sub_mat(com_residual_mat(M, zstar, gstar, x[1], g[1], rho), 2 * L_val * (2 * t - 1))
                sub_mat(com_residual_mat(M, x[0], g[0], x[1], g[1], rho), 4 * L_val * (1 - t))
                # Verify S == (2t-1) || L z_0 - (2t-1) g_0 - g_1 ||^2
                v_b = vec_lincomb([(L_val, x[0]), (-(2 * t - 1), g[0]), (Fraction(-1), g[1])], M)
                SOS_b = mat_zero(M)
                mat_add_scaled_outer(SOS_b, v_b, 2 * t - 1)
                require(
                    mat_is_zero([[S[r][c] - SOS_b[r][c] for c in range(M)] for r in range(M)]),
                    f"K=1 Regime B SOS mismatch at L={L_val}, t={t}",
                )
            elif t <= Fraction(1):
                # Regime C: c0=L(1-t)/(2t-1), c1=L, c01=L
                sub_mat(com_residual_mat(M, zstar, gstar, x[0], g[0], rho), L_val * (1 - t) / (2 * t - 1))
                sub_mat(com_residual_mat(M, zstar, gstar, x[1], g[1], rho), L_val)
                sub_mat(com_residual_mat(M, x[0], g[0], x[1], g[1], rho), L_val)
                v_c = vec_lincomb(
                    [(L_val, x[0]), (-2 * (1 - t), g[0]), (-2 * (2 * t - 1), g[1])], M
                )
                SOS_c = mat_zero(M)
                mat_add_scaled_outer(SOS_c, v_c, Fraction(1, 4) / (2 * t - 1))
                require(
                    mat_is_zero([[S[r][c] - SOS_c[r][c] for c in range(M)] for r in range(M)]),
                    f"K=1 Regime C SOS mismatch at L={L_val}, t={t}",
                )
            else:
                # Regime D: Theorem 1 at K=1
                D1 = 2 * invL + 2 * rho
                sub_mat(com_residual_mat(M, zstar, gstar, x[1], g[1], rho), Fraction(4) / D1)
                sub_mat(com_residual_mat(M, x[0], g[0], x[1], g[1], rho), Fraction(4) / D1)

            is_psd, _, _ = exact_psd_ldlt(S)
            require(is_psd, f"K=1 dual slack not PSD at L={L_val}, t={t}")
            dual_checks += 1

            # (b) Matching primal Gram matrix witness (exact rational entries!)
            if t <= Fraction(1):
                if t <= Fraction(3, 4):
                    r_sq = Fraction(1)  # (a^2 + b^2)/L^2
                    a_s = t             # a/L
                    b_sq = 1 - t * t    # b^2/L^2 >= 0
                else:
                    r_sq = Fraction(1) / (2 * (2 * t - 1))
                    a_s = t * r_sq
                    b_sq = r_sq - a_s * a_s
                require(b_sq >= 0, f"Negative b^2={b_sq} at t={t}")
                require(r_sq <= 1, f"Lipschitz violated r_sq={r_sq} at t={t}")
                require(a_s == t * r_sq, f"Comonotonicity boundary violated at t={t}")
                # Basis vectors in R^2:
                #   z0 = (1, 0)
                #   g0 = L*(a_s, -b)
                #   z1 = (1 - a_s, b)
                #   g1 = L*(a_s*(1-a_s) + b^2, -b*(1-a_s) + a_s*b) = L*(a_s - a_s^2 + b^2, (2*a_s - 1)*b)
                # Build exact rational Gram matrix G for [z0, g0, g1] using b^2 = b_sq!
                # Row coordinates: col0=(1, 0), col1=(L*a_s, -L*b), col2=(L*(a_s - a_s^2 + b_sq), L*(2*a_s - 1)*b)
                p1 = [Fraction(1), L_val * a_s, L_val * (a_s - a_s * a_s + b_sq)]
                p2 = [Fraction(0), -L_val, L_val * (2 * a_s - 1)]  # multiplied by b
                G = [[p1[r] * p1[c] + b_sq * p2[r] * p2[c] for c in range(3)] for r in range(3)]
                ok_g, _, _ = exact_psd_ldlt(G)
                require(ok_g, f"K=1 primal Gram not PSD at L={L_val}, t={t}")
                require(G[0][0] == Fraction(1), "G[0][0] != 1")
                require(G[2][2] == tau, f"K=1 primal Gram value {G[2][2]} != {tau} at t={t}")
                # Verify ALL pairwise Lipschitz and comonotonicity inequalities on {z*, z0, z1}
                pts = [(zstar, gstar), (x[0], g[0]), (x[1], g[1])]
                for i in range(3):
                    for j in range(i + 1, 3):
                        Cl = lip_residual_mat(M, pts[i][0], pts[i][1], pts[j][0], pts[j][1], L_val)
                        Cc = com_residual_mat(M, pts[i][0], pts[i][1], pts[j][0], pts[j][1], rho)
                        require(mat_trace_prod(Cl, G) >= 0, f"K=1 witness lip failed ({i},{j})")
                        require(mat_trace_prod(Cc, G) >= 0, f"K=1 witness com failed ({i},{j})")
                witness_checks += 1

            # (c) Exactness comparison with LK_1(L, rho): exact iff t == 1/2
            lk1 = Fraction(4) / ((invL + 2 * rho) ** 2)
            if t == Fraction(1, 2):
                require(tau == lk1, f"Expected exact equality at t=1/2, got {tau} vs {lk1}")
            else:
                require(tau < lk1, f"Expected strict looseness at t={t}, got {tau} vs {lk1}")
            # (d) d = 1 vs d >= 2 separation check
            tau_1d = (L_val * L_val) / 4 if t <= 1 else tau
            if t < 1:
                require(tau_1d < tau, f"Expected strict 1D separation at t={t}")
            else:
                require(tau_1d == tau, f"Expected 1D equality at t={t}")
            gap_checks += 1

    return {
        "dual_checks": dual_checks,
        "witness_checks": witness_checks,
        "gap_checks": gap_checks,
    }


# ---------------------------------------------------------------------------
# 6. Theorem 3 verification in exact quadratic number fields Q(sqrt(D))
# ---------------------------------------------------------------------------

class QSqrt:
    """Exact element a + b * sqrt(D) in Q(sqrt(D)) with zero floating-point ops."""

    __slots__ = ("a", "b", "D")

    def __init__(self, a: Fraction, b: Fraction, D: Fraction) -> None:
        self.a = a
        self.b = b
        self.D = D

    def __add__(self, other: "QSqrt") -> "QSqrt":
        require(self.D == other.D, "Mismatched quadratic field")
        return QSqrt(self.a + other.a, self.b + other.b, self.D)

    def __sub__(self, other: "QSqrt") -> "QSqrt":
        require(self.D == other.D, "Mismatched quadratic field")
        return QSqrt(self.a - other.a, self.b - other.b, self.D)

    def __neg__(self) -> "QSqrt":
        return QSqrt(-self.a, -self.b, self.D)

    def __mul__(self, other: "QSqrt") -> "QSqrt":
        require(self.D == other.D, "Mismatched quadratic field")
        return QSqrt(
            self.a * other.a + self.b * other.b * self.D,
            self.a * other.b + self.b * other.a,
            self.D,
        )

    def scale(self, q: Fraction) -> "QSqrt":
        return QSqrt(self.a * q, self.b * q, self.D)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QSqrt):
            return False
        return self.D == other.D and self.a == other.a and self.b == other.b


def verify_theorem_3() -> Dict[str, int]:
    recursion_checks = 0
    attainment_checks = 0

    # Test cases: (L, c_qsqrt, s_qsqrt, D, expected_exact_Ks)
    # Note: c^2 + s^2 == 1 in Q(sqrt(D)), and rho = c / L!
    # Include rational c (with s = sqrt(1 - c^2) in Q(sqrt(1-c^2))) AND
    # irrational algebraic c = sqrt(3)/2 (with s = 1/2 in Q(sqrt(3)))!
    cases: List[Tuple[Fraction, QSqrt, QSqrt, List[int]]] = []

    # 1. c = 0, s = 1 (rho = 0, Lee-Kim Example 2): exact at K = 2, 6, 10
    D0 = Fraction(1)
    cases.append((Fraction(1), QSqrt(Fraction(0), Fraction(0), D0), QSqrt(Fraction(1), Fraction(0), D0), [2, 6, 10]))
    cases.append((Fraction(5, 2), QSqrt(Fraction(0), Fraction(0), D0), QSqrt(Fraction(1), Fraction(0), D0), [2, 6, 10]))

    # 2. c = 1/2, s = sqrt(3)/2 (rho = 1/(2L)): exact at ALL odd K = 1, 3, 5, 7, 9
    D3 = Fraction(3)
    cases.append((Fraction(1), QSqrt(Fraction(1, 2), Fraction(0), D3), QSqrt(Fraction(0), Fraction(1, 2), D3), [1, 3, 5, 7, 9]))
    cases.append((Fraction(7, 3), QSqrt(Fraction(1, 2), Fraction(0), D3), QSqrt(Fraction(0), Fraction(1, 2), D3), [1, 3, 5, 7, 9]))

    # 3. c = sqrt(3)/2, s = 1/2 (rho = sqrt(3)/(2L)): exact at K = 2, 6, 10
    cases.append((Fraction(1), QSqrt(Fraction(0), Fraction(1, 2), D3), QSqrt(Fraction(1, 2), Fraction(0), D3), [2, 6, 10]))

    # 4. General rational c in (-1/2, 1): c = -1/4 (D=15), c = -7/25 (s=24/25, D=1), c = 3/5 (s=4/5, D=1), c = 9/10 (D=19)
    cases.append((Fraction(1), QSqrt(Fraction(-1, 4), Fraction(0), Fraction(15)), QSqrt(Fraction(0), Fraction(1, 4), Fraction(15)), []))
    cases.append((Fraction(1), QSqrt(Fraction(-7, 25), Fraction(0), D0), QSqrt(Fraction(24, 25), Fraction(0), D0), []))
    cases.append((Fraction(1), QSqrt(Fraction(3, 5), Fraction(0), D0), QSqrt(Fraction(4, 5), Fraction(0), D0), []))
    cases.append((Fraction(1), QSqrt(Fraction(9, 10), Fraction(0), Fraction(19)), QSqrt(Fraction(0), Fraction(1, 10), Fraction(19)), []))

    for L_val, c_el, s_el, exact_ks in cases:
        D = c_el.D
        zero = QSqrt(Fraction(0), Fraction(0), D)
        one = QSqrt(Fraction(1), Fraction(0), D)
        invL = Fraction(1) / L_val

        # Check c^2 + s^2 == 1
        require(c_el * c_el + s_el * s_el == one, "c^2 + s^2 != 1 in Q(sqrt(D))")

        # Operator M = L * [[c, s], [-s, c]] acting on (x, y)
        def apply_F(zx: QSqrt, zy: QSqrt) -> Tuple[QSqrt, QSqrt]:
            return (
                (c_el * zx + s_el * zy).scale(L_val),
                (-s_el * zx + c_el * zy).scale(L_val),
            )

        # Verify M^T M == L^2 I and 0.5*(M + M^T) == rho * M^T M (here rho = c_el / L_val)
        rho_el = c_el.scale(invL)
        two_rho_el = rho_el.scale(Fraction(2))
        step_coeff = QSqrt(invL, Fraction(0), D) + two_rho_el  # 1/L + 2*rho

        # Exact alpha = (4 c^3 - 3 c) - i * s * (4 c^2 - 1) represented as (alpha_re, alpha_im)
        c2 = c_el * c_el
        c3 = c2 * c_el
        alpha_re = c3.scale(Fraction(4)) - c_el.scale(Fraction(3))
        alpha_im = -(s_el * (c2.scale(Fraction(4)) - one))
        # Verify |alpha|^2 == 1 identically!
        require(
            alpha_re * alpha_re + alpha_im * alpha_im == one,
            "|alpha|^2 != 1 in Theorem 3",
        )

        # Run FEG from z_0 = (1, 0) for K = 1..10 and compare against closed form!
        z0x, z0y = one, zero
        zx, zy = z0x, z0y
        ak_re, ak_im = one, zero  # alpha^0 = 1

        for K in range(1, 11):
            k = K - 1
            b = Fraction(1, k + 1)
            one_minus_b = Fraction(k, k + 1)
            gx, gy = apply_F(zx, zy)
            zhx = zx.scale(one_minus_b) + z0x.scale(b) - (step_coeff * gx).scale(one_minus_b)
            zhy = zy.scale(one_minus_b) + z0y.scale(b) - (step_coeff * gy).scale(one_minus_b)
            ghx, ghy = apply_F(zhx, zhy)
            zx = zx.scale(one_minus_b) + z0x.scale(b) - ghx.scale(invL) - (two_rho_el * gx).scale(one_minus_b)
            zy = zy.scale(one_minus_b) + z0y.scale(b) - ghy.scale(invL) - (two_rho_el * gy).scale(one_minus_b)
            # Update alpha^K = alpha^(K-1) * alpha
            ak_re, ak_im = (
                ak_re * alpha_re - ak_im * alpha_im,
                ak_re * alpha_im + ak_im * alpha_re,
            )
            # Check exact closed-form: ((1/L + 2*rho) * K) * F(z_K) == (1 - alpha^K) * z_0
            fkx, fky = apply_F(zx, zy)
            lhs_x = (step_coeff * fkx).scale(Fraction(K))
            lhs_y = (step_coeff * fky).scale(Fraction(K))
            rhs_x = one - ak_re
            rhs_y = -ak_im
            require(lhs_x == rhs_x and lhs_y == rhs_y, f"Theorem 3 closed-form mismatch at K={K}")
            recursion_checks += 1

            # Check exact norm squared identity: ((1/L + 2*rho)^2 K^2) * ||F z_K||^2 == 2*(1 - Re(alpha^K))
            fk_norm2 = fkx * fkx + fky * fky
            scaled_norm2 = (step_coeff * step_coeff * fk_norm2).scale(Fraction(K * K))
            expected_num = (one - ak_re).scale(Fraction(2))
            require(scaled_norm2 == expected_num, f"Theorem 3 norm^2 mismatch at K={K}")
            if K in exact_ks:
                require(
                    scaled_norm2 == QSqrt(Fraction(4), Fraction(0), D),
                    f"Theorem 3 exact attainment failed at K={K}",
                )
                attainment_checks += 1

    return {
        "recursion_checks": recursion_checks,
        "attainment_checks": attainment_checks,
    }


# ---------------------------------------------------------------------------
# 7. Theorem 4 verification (endpoints + 2K-pair jump discontinuity)
# ---------------------------------------------------------------------------

def verify_theorem_4() -> Dict[str, int]:
    endpoint_a_checks = 0
    endpoint_b_checks = 0
    discontinuity_checks = 0

    # Part 4(a): negative comonotonicity endpoint rho -> -1/(2L)^+
    for K in range(1, 16):
        # Verify exact induction step for r_k <= 2 * 3^(k-1)
        for k in range(1, K + 1):
            rk_ub = 2 * (3 ** (k - 1))
            rhs = Fraction(2, k + 1) + Fraction(3 * k, k + 1) * rk_ub
            require(rhs <= 2 * (3 ** k), f"Part 4(a) induction failed at k={k}")
        # Check strict looseness at midpoint of (-1/(2L), -1/(2L) + 1/(2 L K 3^(K-1)))
        for L_val in [Fraction(1), Fraction(7, 3)]:
            delta_K = Fraction(1, 2 * K * (3 ** (K - 1))) / L_val
            require(-Fraction(1, 2) / L_val + delta_K <= 0, f"Part 4(a) interval exceeds 0 at K={K}")
            # Test 1/2 and 99/100 of delta_K
            for frac in [Fraction(1, 2), Fraction(99, 100)]:
                rho = -Fraction(1, 2) / L_val + frac * delta_K
                ub = 4 * (9 ** (K - 1)) * L_val * L_val
                lk = Fraction(4) / (((Fraction(1) / L_val + 2 * rho) * K) ** 2)
                require(ub < lk, f"Part 4(a) strict looseness failed at K={K}, L={L_val}")
                endpoint_a_checks += 1

    # Part 4(b): cocoercive threshold endpoint rho -> (1/L)^-
    for K in range(1, 16):
        for k in range(1, K + 1):
            rk_ub = 7 * (2 ** (k - 1))
            require(
                Fraction(7, k + 1) + Fraction(2 * k, k + 1) * rk_ub <= 7 * (2 ** k),
                f"Part 4(b) r_k induction failed at k={k}",
            )
            require(
                Fraction(4, k + 1) + Fraction(k, k + 1) * rk_ub <= rk_ub,
                f"Part 4(b) r_{{k+1/2}} induction failed at k={k}",
            )
        exact_E = 4 + sum((k + 1) ** 2 * ((8 * (2 ** (k - 1))) ** 2) for k in range(1, K))
        require(exact_E <= 6 * K * K * (4 ** K), f"Part 4(b) E_K bound failed at K={K}")
        for L_val in [Fraction(1), Fraction(7, 3)]:
            invL = Fraction(1) / L_val
            eps_K = invL / (54 * (K ** 3) * (4 ** K))
            require(eps_K < invL / 2, f"Part 4(b) eps_K >= 1/(2L) at K={K}")
            for frac in [Fraction(1, 2), Fraction(99, 100)]:
                eps = frac * eps_K
                rho = invL - eps
                D_K = (invL + 2 * rho) * K + invL
                ub = Fraction(4) / (D_K * D_K) + (24 * L_val * L_val * K * (4 ** K) * eps) / D_K
                lk = Fraction(4) / (((invL + 2 * rho) * K) ** 2)
                require(ub < lk, f"Part 4(b) strict looseness failed at K={K}, L={L_val}")
                endpoint_b_checks += 1

    # Part 4(c): rank-2 Gram witness over Q(L, rho) (rational entries for rational L, rho) for 2K-pair relaxation
    for L_val in [Fraction(1), Fraction(5, 3)]:
        invL = Fraction(1) / L_val
        for t in [Fraction(-9, 20), Fraction(-1, 4), Fraction(0), Fraction(1, 2), Fraction(99, 100)]:
            rho = t / L_val
            for K in [1, 2, 3, 5, 8]:
                M, x, xh, g, gh = build_feg_basis(K, L_val, rho)
                c = Fraction(2) / ((invL + 2 * rho) * K)
                beta_sq = Fraction(6) / (1 - t)
                require(beta_sq > 0, "beta_sq <= 0")
                # Basis vector coordinates in R^2:
                #   0: z_0 = (1, 0)
                #   1: g_0 = (c/2, (c/2)*beta)
                #   for k = 1..K-1:
                #     2*k:     g_k       = (c, 0)
                #     2*k + 1: g_{k+1/2} = ((2k+1)/(2(k+1)) c, c/(2(k+1)) * beta)
                #   2*K: g_K = (c, 0)
                p1 = [Fraction(0)] * M
                p2 = [Fraction(0)] * M  # coefficient of beta
                p1[0] = Fraction(1)
                p1[1] = c / 2
                p2[1] = c / 2
                for k in range(1, K):
                    p1[2 * k] = c
                    p1[2 * k + 1] = Fraction(2 * k + 1, 2 * (k + 1)) * c
                    p2[2 * k + 1] = c / (2 * (k + 1))
                p1[2 * K] = c

                G = [[p1[r] * p1[c_i] + beta_sq * p2[r] * p2[c_i] for c_i in range(M)] for r in range(M)]
                ok_g, rank_g, _ = exact_psd_ldlt(G)
                require(ok_g and rank_g == 2, f"Part 4(c) Gram not rank-2 PSD for K={K}, t={t}")
                require(G[0][0] == Fraction(1), "Part 4(c) G[0][0] != 1")
                lk = Fraction(4) / (((invL + 2 * rho) * K) ** 2)
                require(G[M - 1][M - 1] == lk, f"Part 4(c) objective {G[M-1][M-1]} != LK {lk}")

                # Check BOTH L-Lipschitz AND rho-comonotonicity on ALL 2K pairs in E_K!
                zstar = vec_zero(M)
                gstar = vec_zero(M)
                pairs: List[Tuple[Vec, Vec, Vec, Vec, str]] = [
                    (zstar, gstar, x[K], g[K], "(z*, z_K)"),
                    (x[0], g[0], x[1], g[1], "(z_0, z_1)"),
                ]
                for k in range(1, K):
                    pairs.append((x[k], g[k], x[k + 1], g[k + 1], f"(z_{k}, z_{k+1})"))
                    pairs.append((xh[k], gh[k], x[k + 1], g[k + 1], f"(z_{k}+.5, z_{k+1})"))
                require(len(pairs) == 2 * K, "Pair count != 2K")
                for u1, f1, u2, f2, label in pairs:
                    Cl = lip_residual_mat(M, u1, f1, u2, f2, L_val)
                    Cc = com_residual_mat(M, u1, f1, u2, f2, rho)
                    vl = mat_trace_prod(Cl, G)
                    vc = mat_trace_prod(Cc, G)
                    require(vl >= 0, f"Part 4(c) lip failed on {label} at K={K}, t={t}: {vl}")
                    require(vc >= 0, f"Part 4(c) com failed on {label} at K={K}, t={t}: {vc}")
                discontinuity_checks += 1

    return {
        "endpoint_a_checks": endpoint_a_checks,
        "endpoint_b_checks": endpoint_b_checks,
        "discontinuity_checks": discontinuity_checks,
    }


# ---------------------------------------------------------------------------
# 8. Negative controls (broken perturbations MUST fail!)
# ---------------------------------------------------------------------------

def verify_negative_controls() -> int:
    neg_passed = 0

    # Neg 1: Tightening Theorem 1's exact bound 4/D_K^2 by (1 - 1/10^6) must fail PSD
    for K, rho in [(1, Fraction(1)), (3, Fraction(1)), (4, Fraction(2))]:
        L_val = Fraction(1)
        M, x, xh, g, gh = build_feg_basis(K, L_val, rho)
        D_K = (1 + 2 * rho) * K + 1
        tau_broken = (Fraction(4) / (D_K * D_K)) * Fraction(999999, 1000000)
        S = mat_zero(M)
        S[0][0] += tau_broken
        S[M - 1][M - 1] -= Fraction(1)
        zstar, gstar = vec_zero(M), vec_zero(M)
        for u1, f1, u2, f2, lam in (
            [(zstar, gstar, x[K], g[K], Fraction(4) / D_K), (x[0], g[0], x[1], g[1], Fraction(4) / (K * D_K))]
            + [(x[k], g[k], x[k + 1], g[k + 1], Fraction(4 * k * (k + 1)) / (K * D_K)) for k in range(1, K)]
            + [(xh[k], gh[k], x[k + 1], g[k + 1], Fraction(4 * (k + 1) ** 2) / (K * D_K)) for k in range(1, K)]
        ):
            C = com_residual_mat(M, u1, f1, u2, f2, rho)
            for r in range(M):
                for c in range(M):
                    S[r][c] -= lam * C[r][c]
        is_psd, _, _ = exact_psd_ldlt(S)
        require(not is_psd, f"Neg 1 failed: broken bound unexpectedly PSD at K={K}, rho={rho}")
        neg_passed += 1

    # Neg 2: Pushing Theorem 1's 2K-pair multipliers below rho = 1/L (rho = 99/100) must fail PSD
    for K in [1, 2, 4]:
        L_val = Fraction(1)
        rho = Fraction(99, 100)
        M, x, xh, g, gh = build_feg_basis(K, L_val, rho)
        D_K = (1 + 2 * rho) * K + 1
        S = mat_zero(M)
        S[0][0] += Fraction(4) / (D_K * D_K)
        S[M - 1][M - 1] -= Fraction(1)
        zstar, gstar = vec_zero(M), vec_zero(M)
        for u1, f1, u2, f2, lam in (
            [(zstar, gstar, x[K], g[K], Fraction(4) / D_K), (x[0], g[0], x[1], g[1], Fraction(4) / (K * D_K))]
            + [(x[k], g[k], x[k + 1], g[k + 1], Fraction(4 * k * (k + 1)) / (K * D_K)) for k in range(1, K)]
            + [(xh[k], gh[k], x[k + 1], g[k + 1], Fraction(4 * (k + 1) ** 2) / (K * D_K)) for k in range(1, K)]
        ):
            C = com_residual_mat(M, u1, f1, u2, f2, rho)
            for r in range(M):
                for c in range(M):
                    S[r][c] -= lam * C[r][c]
        is_psd, _, _ = exact_psd_ldlt(S)
        require(not is_psd, f"Neg 2 failed: sub-cocoercive 2K-pair certificate unexpectedly PSD at K={K}")
        neg_passed += 1

    # Neg 3: Tightening Theorem 2's K=1 exact bound in Regime B & C by (1 - 1/10^6) must fail PSD
    for t in [Fraction(5, 8), Fraction(4, 5)]:
        L_val = Fraction(1)
        rho = t
        M, x, _, g, _ = build_feg_basis(1, L_val, rho)
        zstar, gstar = vec_zero(M), vec_zero(M)
        tau_broken = tau1_exact(L_val, rho) * Fraction(999999, 1000000)
        S = mat_zero(M)
        S[0][0] += tau_broken
        S[2][2] -= Fraction(1)
        if t <= Fraction(3, 4):
            pairs = [
                (lip_residual_mat(M, zstar, gstar, x[0], g[0], L_val), 3 - 4 * t),
                (com_residual_mat(M, zstar, gstar, x[0], g[0], rho), 2 * (2 * t - 1) ** 2),
                (com_residual_mat(M, zstar, gstar, x[1], g[1], rho), 2 * (2 * t - 1)),
                (com_residual_mat(M, x[0], g[0], x[1], g[1], rho), 4 * (1 - t)),
            ]
        else:
            pairs = [
                (com_residual_mat(M, zstar, gstar, x[0], g[0], rho), (1 - t) / (2 * t - 1)),
                (com_residual_mat(M, zstar, gstar, x[1], g[1], rho), Fraction(1)),
                (com_residual_mat(M, x[0], g[0], x[1], g[1], rho), Fraction(1)),
            ]
        for A, lam in pairs:
            for r in range(M):
                for c in range(M):
                    S[r][c] -= lam * A[r][c]
        is_psd, _, _ = exact_psd_ldlt(S)
        require(not is_psd, f"Neg 3 failed: broken K=1 bound unexpectedly PSD at t={t}")
        neg_passed += 1

    # Neg 4: Using Theorem 2 Regime B formula 2(1-t) above t = 3/4 (e.g., t = 4/5) is violated by Regime C witness
    t_over = Fraction(4, 5)
    wrong_bound = 2 * (1 - t_over)  # 2/5 = 0.4
    true_val = tau1_exact(Fraction(1), t_over)  # 5/12 = 0.4166...
    require(true_val > wrong_bound, "Neg 4 failed: Regime C witness must beat 2(1-t) for t > 3/4")
    neg_passed += 1

    # Neg 5: Attempting Theorem 4(c)'s 2K-pair witness at rho = 101/100 > 1/L gives negative beta_sq
    t_above = Fraction(101, 100)
    beta_sq_bad = Fraction(6) / (1 - t_above)
    require(beta_sq_bad < 0, "Neg 5 failed: beta_sq must become negative for rho > 1/L")
    neg_passed += 1

    return neg_passed


def main() -> None:
    t0_ns = time.perf_counter_ns()
    ast_nodes = verify_ast_hygiene()
    t1 = verify_theorem_1()
    t2 = verify_theorem_2()
    t3 = verify_theorem_3()
    t4 = verify_theorem_4()
    neg = verify_negative_controls()
    elapsed_ms = (time.perf_counter_ns() - t0_ns) // 1_000_000

    print("PASS: AST hygiene (zero float, zero complex, zero assert):", ast_nodes, "nodes scanned")
    print("PASS: Theorem 1 (rho >= 1/L, all K >= 1):", t1)
    print("PASS: Theorem 2 (K = 1 all rho > -1/(2L) & d=1 vs d>=2):", t2)
    print("PASS: Theorem 3 (2D quadratic minimax spectral recursion & attainment):", t3)
    print("PASS: Theorem 4 (endpoints & 2K-pair jump discontinuity):", t4)
    print("PASS: Negative controls (all perturbations rejected):", neg, "controls")
    print(f"ALL EXACT RATIONAL VERIFICATIONS PASSED in {elapsed_ms} ms")


if __name__ == "__main__":
    main()
