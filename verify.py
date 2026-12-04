#!/usr/bin/env python3
"""Exact rational/integer verifier for the refutation and phase-transition
analysis of Aouchiche-Hansen (LAA 2014) Conjecture 8.13 (preprint 8.12) /
Caporossi-Chasset-Furtula (GERAD G-2009-64, 2009) Conjecture 4 (and companion Conjecture 5).

Pure Python 3 standard library only:
  - Uses integers and fractions.Fraction exclusively (zero float/complex).
  - Uses explicit RuntimeError checks (zero assert statements), so
    `python3 -I -O verify.py` executes 100% of verification checks.
"""

from collections import deque
from fractions import Fraction
import math


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


# ---------------------------------------------------------------------------
# Exact rational linear algebra: symmetric Bunch-Kaufman / LDL^T inertia
# ---------------------------------------------------------------------------

def symmetric_inertia(mat):
    """Return exact inertia (n_pos, n_zero, n_neg) of a real symmetric matrix
    over Q (list of lists of Fraction/int) via exact congruent pivoting
    (1x1 pivots when a nonzero diagonal exists, 2x2 hyperbolic pivots when
    the remaining diagonal is identically zero).

    By Sylvester's law of inertia, congruence preserves (n_pos, n_zero, n_neg).
    """
    n = len(mat)
    A = [[Fraction(mat[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            check(A[i][j] == A[j][i], f"matrix not symmetric at ({i},{j})")

    n_pos = 0
    n_zero = 0
    n_neg = 0
    idx = 0
    while idx < n:
        # Look for a nonzero diagonal entry in [idx, n)
        piv = -1
        for k in range(idx, n):
            if A[k][k] != 0:
                piv = k
                break
        if piv != -1:
            if piv != idx:
                A[idx], A[piv] = A[piv], A[idx]
                for r in range(n):
                    A[r][idx], A[r][piv] = A[r][piv], A[r][idx]
            d = A[idx][idx]
            if d > 0:
                n_pos += 1
            else:
                n_neg += 1
            inv_d = Fraction(1, 1) / d
            for i in range(idx + 1, n):
                factor = A[i][idx] * inv_d
                if factor != 0:
                    for j in range(i, n):
                        val = A[i][j] - factor * A[idx][j]
                        A[i][j] = val
                        A[j][i] = val
            idx += 1
        else:
            # All remaining diagonal entries are 0; look for nonzero off-diagonal
            found_pair = None
            for i in range(idx, n):
                for j in range(i + 1, n):
                    if A[i][j] != 0:
                        found_pair = (i, j)
                        break
                if found_pair is not None:
                    break
            if found_pair is None:
                n_zero += n - idx
                break
            p, q = found_pair
            if p != idx:
                A[idx], A[p] = A[p], A[idx]
                for r in range(n):
                    A[r][idx], A[r][p] = A[r][p], A[r][idx]
                if q == idx:
                    q = p
            if q != idx + 1:
                A[idx + 1], A[q] = A[q], A[idx + 1]
                for r in range(n):
                    A[r][idx + 1], A[r][q] = A[r][q], A[r][idx + 1]
            # 2x2 block [[0, b], [b, 0]] with b != 0 has 1 positive, 1 negative
            b = A[idx][idx + 1]
            check(b != 0, "unexpected zero 2x2 off-diagonal pivot")
            n_pos += 1
            n_neg += 1
            # Inverse of [[0, b], [b, 0]] is [[0, 1/b], [1/b, 0]]
            inv_b = Fraction(1, 1) / b
            for i in range(idx + 2, n):
                u0 = A[i][idx]
                u1 = A[i][idx + 1]
                if u0 != 0 or u1 != 0:
                    for j in range(i, n):
                        v0 = A[idx][j]
                        v1 = A[idx + 1][j]
                        val = A[i][j] - (u0 * v1 + u1 * v0) * inv_b
                        A[i][j] = val
                        A[j][i] = val
            idx += 2
    check(n_pos + n_zero + n_neg == n, "inertia sum mismatch")
    return (n_pos, n_zero, n_neg)


def mat_mul(A, B):
    m = len(A)
    k = len(B)
    p = len(B[0])
    out = [[Fraction(0) for _ in range(p)] for _ in range(m)]
    for i in range(m):
        for t in range(k):
            ait = A[i][t]
            if ait != 0:
                for j in range(p):
                    out[i][j] += ait * B[t][j]
    return out


# ---------------------------------------------------------------------------
# Graph builders and exact BFS distance matrix
# ---------------------------------------------------------------------------

def bfs_distance_matrix(n, edges):
    """Build exact integer distance matrix via BFS; fail if disconnected."""
    adj = [[] for _ in range(n)]
    seen = set()
    for u, v in edges:
        check(0 <= u < n and 0 <= v < n and u != v, f"invalid edge {(u, v)}")
        e = (u, v) if u < v else (v, u)
        check(e not in seen, f"duplicate edge {e}")
        seen.add(e)
        adj[u].append(v)
        adj[v].append(u)
    D = [[-1] * n for _ in range(n)]
    for s in range(n):
        dist = D[s]
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = dist[u] + 1
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = du
                    q.append(v)
        for v in range(n):
            check(dist[v] >= 0, f"graph disconnected at ({s}, {v})")
    return D


def pk_params(n, m):
    """Return unique (k, ell, r) parameterizing Soltes graph PK_{n,m}
    for n >= 3 and n - 1 <= m < n*(n-1)//2.
    """
    check(n >= 3, f"n={n} must be >= 3")
    check(n - 1 <= m < n * (n - 1) // 2, f"m={m} out of range for n={n}")
    disc = 9 - 8 * n + 8 * m
    k = (3 + math.isqrt(disc)) // 2
    while (k + 1) * k // 2 + (n - (k + 1)) <= m:
        k += 1
    while k * (k - 1) // 2 + (n - k) > m:
        k -= 1
    ell = n - k
    r = m - k * (k - 1) // 2 - (ell - 1)
    check(2 <= k <= n - 1 and ell >= 1 and 1 <= r <= k - 1,
          f"invalid PK params {(k, ell, r)} for (n={n}, m={m})")
    check(k * (k - 1) // 2 + (ell - 1) + r == m, "PK edge count mismatch")
    return k, ell, r


def pk_edges(n, m):
    """Explicit edge list of PK_{n,m}:
      - Clique K_k on vertices 0..k-1, split into A={0..r-1} and B={r..k-1}.
      - Path u_1..u_ell on vertices k..n-1 with u_1=k adjacent to all of A.
    """
    k, ell, r = pk_params(n, m)
    edges = []
    for i in range(k):
        for j in range(i + 1, k):
            edges.append((i, j))
    for j in range(r):
        edges.append((j, k))
    for i in range(k, n - 1):
        edges.append((i, i + 1))
    check(len(edges) == m, "PK edge list length mismatch")
    return edges


def pk_symmetric_pencil(n, m):
    """Return exact integer symmetric matrices (SQ, S) of size (ell + 2) for
    the equitable partition of PK_{n,m} into A (size r), B (size k-r), and
    path singletons u_1, ..., u_ell.

    Since S is diagonal positive definite, the eigenvalues of Q = S^{-1}(SQ)
    are the generalized eigenvalues of (SQ, S), and for any t in Q the number
    of eigenvalues of Q strictly exceeding t equals n_pos(SQ - t*S).
    """
    k, ell, r = pk_params(n, m)
    b = k - r
    sizes = [r, b] + [1] * ell
    d = ell + 2
    SQ = [[Fraction(0) for _ in range(d)] for _ in range(d)]
    S = [[Fraction(sizes[i] if i == j else 0) for j in range(d)] for i in range(d)]
    SQ[0][0] = Fraction(r * (r - 1))
    SQ[0][1] = Fraction(r * b)
    SQ[1][0] = Fraction(r * b)
    SQ[1][1] = Fraction(b * (b - 1))
    for j in range(ell):
        idx = 2 + j
        SQ[0][idx] = Fraction(r * (j + 1))
        SQ[idx][0] = Fraction(r * (j + 1))
        SQ[1][idx] = Fraction(b * (j + 2))
        SQ[idx][1] = Fraction(b * (j + 2))
        for j2 in range(ell):
            SQ[idx][2 + j2] = Fraction(abs(j - j2))
    return SQ, S


def cmg_edges(parts):
    """Build complete multipartite graph K_{p_1, ..., p_gamma}."""
    n = sum(parts)
    color = []
    for c, p in enumerate(parts):
        check(p >= 2, f"CMG part {p} < 2")
        color.extend([c] * p)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if color[i] != color[j]:
                edges.append((i, j))
    return n, edges


def cmg_family_parts(n):
    """Explicit complete multipartite partition for every integer n >= 12
    giving m_n in [n, (n-2)(n-3)//2] and E_D(G_n) > E_D(PK_{n, m_n}).
    """
    check(n >= 12, f"CMG family defined for n >= 12, got {n}")
    if n == 12:
        return (6, 3, 3)
    q, rem = divmod(n, 5)
    if rem == 0:
        return (5,) * q
    if rem == 1:
        return (6,) + (5,) * (q - 1)
    if rem == 2:
        return (6, 6) + (5,) * (q - 2)
    if rem == 3:
        return (5,) * q + (3,)
    return (5,) * q + (4,)


def count_pencil_eigs_gt(SQ, S, t):
    """Exact count of generalized eigenvalues of (SQ, S) strictly > t."""
    d = len(SQ)
    M = [[SQ[i][j] - t * S[i][j] for j in range(d)] for i in range(d)]
    n_pos, n_zero, _ = symmetric_inertia(M)
    return n_pos, n_zero


def isolate_kth_largest_upper(SQ, S, k_idx, lo, hi, steps=45):
    """Pure rational bisection finding an upper bound U in Q strictly above
    the k_idx-th largest generalized eigenvalue (1-indexed) of (SQ, S),
    certified by Sylvester inertia.
    """
    lo = Fraction(lo)
    hi = Fraction(hi)
    # Verify lo has >= k_idx eigenvalues > lo and hi has < k_idx eigenvalues > hi
    p_hi, z_hi = count_pencil_eigs_gt(SQ, S, hi)
    check(p_hi < k_idx and (p_hi + z_hi) < k_idx,
          f"bad initial hi={hi} for k={k_idx}: p={p_hi}, z={z_hi}")
    for _ in range(steps):
        mid = (lo + hi) / 2
        p_mid, z_mid = count_pencil_eigs_gt(SQ, S, mid)
        if p_mid >= k_idx:
            lo = mid
        elif p_mid + z_mid < k_idx:
            hi = mid
        else:
            # mid is an exact eigenvalue; shift hi slightly above mid
            lo = mid
            break
    # Final strict certification at hi
    p_hi, z_hi = count_pencil_eigs_gt(SQ, S, hi)
    check(p_hi + z_hi < k_idx, f"certification failed at hi={hi}")
    return hi


def certify_pk_energy_strictly_less_than(n, m, target_bound):
    """Certify in pure rational arithmetic that E_D(PK_{n,m}) < target_bound.
    Returns (p_pos, rational_upper_bounds, exact_sum_bound).
    """
    SQ, S = pk_symmetric_pencil(n, m)
    p_pos, z_zero = count_pencil_eigs_gt(SQ, S, Fraction(0))
    check(p_pos >= 1, "expected at least one positive distance eigenvalue")
    # Row-sum upper bound on largest eigenvalue of Q = S^{-1}(SQ)
    d = len(SQ)
    max_row = Fraction(0)
    for i in range(d):
        row_sum = sum(SQ[i][j] for j in range(d)) / S[i][i]
        if row_sum > max_row:
            max_row = row_sum
    hi0 = max_row + 1
    uppers = []
    for k_idx in range(1, p_pos + 1):
        u_k = isolate_kth_largest_upper(SQ, S, k_idx, Fraction(0), hi0, steps=40)
        uppers.append(u_k)
    # Re-verify strict Sylvester inequalities for every bracket
    for k_idx, u_k in enumerate(uppers, 1):
        p_u, z_u = count_pencil_eigs_gt(SQ, S, u_k)
        check(p_u + z_u < k_idx,
              f"Sylvester upper certificate failed for lambda_{k_idx} at {u_k}")
    # Since tr(D(PK)) = 0 and all non-quotient eigenvalues equal -1 < 0,
    # E_D(PK) = 2 * sum_{i=1}^{p_pos} lambda_i < 2 * sum(uppers).
    ed_ub = 2 * sum(uppers, Fraction(0))
    check(ed_ub <= Fraction(target_bound),
          f"failed to prove E_D(PK_{n},{m}) < {target_bound}: got ub={ed_ub}")
    return p_pos, uppers, ed_ub


# ---------------------------------------------------------------------------
# Suite 1: Finite-order direct BFS & exact rational LDL^T proofs (12 <= n <= 56)
# ---------------------------------------------------------------------------

def suite1_all_n_12_to_56():
    print("[Suite 1] Exact rational certification for all 12 <= n <= 56...")
    # 1a. Direct full-matrix BFS verification of quotient equivalence and CMG
    #     spectra for 12 <= n <= 25 (plus the second n=12 witness K_{5,5,2}).
    for n in range(12, 26):
        parts_list = [cmg_family_parts(n)]
        if n == 12:
            parts_list.append((5, 5, 2))
        for parts in parts_list:
            nn, g_edges = cmg_edges(parts)
            check(nn == n, "CMG order mismatch")
            m = len(g_edges)
            ub = (n - 2) * (n - 3) // 2
            check(n <= m <= ub, f"m={m} outside [{n}, {ub}]")
            gamma = len(parts)

            # Verify D(G) directly via BFS and exact rational inertia of D(G) + 2I
            D_g = bfs_distance_matrix(n, g_edges)
            D_g_plus_2 = [
                [Fraction(D_g[i][j] + (2 if i == j else 0)) for j in range(n)]
                for i in range(n)
            ]
            gp, gz, gn = symmetric_inertia(D_g_plus_2)
            # D(G) + 2I = J + blkdiag(J_{p_i}) is PSD of exact rank gamma
            check((gp, gz, gn) == (gamma, n - gamma, 0),
                  f"unexpected inertia of D(CMG)+2I for {parts}: {(gp, gz, gn)}")
            # Also verify D(G) itself has exact negative inertia n - gamma
            # (meaning all gamma non-(-2) eigenvalues are >= 0!)
            dp, dz, dn = symmetric_inertia(D_g)
            check(dn == n - gamma,
                  f"unexpected negative inertia of D(CMG) for {parts}: {(dp, dz, dn)}")
            # Since all n - gamma negative eigenvalues equal -2 and tr(D_g) = 0:
            tr_g = sum(D_g[i][i] for i in range(n))
            check(tr_g == 0, "nonzero trace of D(CMG)")
            ed_g = 4 * (n - gamma)

            # Verify full n x n distance matrix of PK_{n,m} matches quotient pencil
            # and has exact eigenvalue -1 on the (k-2)-dimensional orthogonal complement.
            k, ell, r = pk_params(n, m)
            D_pk = bfs_distance_matrix(n, pk_edges(n, m))
            SQ, S = pk_symmetric_pencil(n, m)
            d = ell + 2
            # Partition indicator matrix P of size n x d
            P = [[Fraction(0) for _ in range(d)] for _ in range(n)]
            for i in range(r):
                P[i][0] = Fraction(1)
            for i in range(r, k):
                P[i][1] = Fraction(1)
            for j in range(ell):
                P[k + j][2 + j] = Fraction(1)
            D_pk_frac = [[Fraction(D_pk[i][j]) for j in range(n)] for i in range(n)]
            # Verify equitability: D_pk * P = P * (S^{-1} SQ)
            Q = [[SQ[i][j] / S[i][i] for j in range(d)] for i in range(d)]
            lhs = mat_mul(D_pk_frac, P)
            rhs = mat_mul(P, Q)
            check(lhs == rhs, f"PK equitability failed at (n={n}, m={m})")
            # Verify P^T * P == S
            PT = [[P[i][j] for i in range(n)] for j in range(d)]
            check(mat_mul(PT, P) == S, "P^T P != S")
            # Verify k-2 orthogonal eigenvectors with eigenvalue -1
            basis_neg1 = []
            for i in range(1, r):
                v = [0] * n
                v[0] = 1
                v[i] = -1
                basis_neg1.append(v)
            for i in range(r + 1, k):
                v = [0] * n
                v[r] = 1
                v[i] = -1
                basis_neg1.append(v)
            check(len(basis_neg1) == k - 2, "wrong count of -1 eigenvectors")
            for v in basis_neg1:
                for row_i in range(n):
                    val = sum(D_pk[row_i][col_j] * v[col_j] for col_j in range(n))
                    check(val == -v[row_i], "failed -1 eigenvector equation")
                # Check orthogonality to P
                for col_c in range(d):
                    ip = sum(v[row_i] * P[row_i][col_c] for row_i in range(n))
                    check(ip == 0, "eigenvector not orthogonal to partition")

    # 1b. Exact rational Sylvester certification E_D(PK_{n, m_n}) < E_D(G_n)
    #     for EVERY integer 12 <= n <= 56 (and both n=12 witnesses).
    certified_count = 0
    for n in range(12, 57):
        parts_list = [cmg_family_parts(n)]
        if n == 12:
            parts_list.append((5, 5, 2))
        for parts in parts_list:
            m = n * (n - 1) // 2 - sum(p * (p - 1) // 2 for p in parts)
            ub = (n - 2) * (n - 3) // 2
            check(n <= m <= ub, f"m={m} outside [{n}, {ub}]")
            ed_g = 4 * (n - len(parts))
            p_pos, uppers, ed_ub = certify_pk_energy_strictly_less_than(n, m, ed_g)
            certified_count += 1
            if n in (12, 13, 14, 15, 20, 30, 56):
                print(f"  n={n:2d}, parts={parts}, m={m:4d}<={ub:4d}: "
                      f"p+(PK)={p_pos}, E_D(PK) < {ed_ub.numerator}/{ed_ub.denominator} "
                      f"<= {ed_g} = E_D(CMG)")
    # 1c. Human-readable small-denominator rational certificates for headline
    #     counterexamples (matching exact tables in proof.md):
    #     - n=12, m=45: p+=1, lambda_1 < 357/20 => E_D(PK_{12,45}) < 357/10 < 36
    #     - n=13, m=55: p+=2, lambda_1 < 19, lambda_2 < 1/50 => E_D(PK_{13,55}) < 951/25 < 40
    #     - n=14, m=65: p+=2, lambda_1 < 207/10, lambda_2 < 1/5 => E_D(PK_{14,65}) < 209/5 < 44
    #     - n=15, m=75: p+=2, lambda_1 < 227/10, lambda_2 < 1/4 => E_D(PK_{15,75}) < 459/10 < 48
    headline_certs = [
        (12, 45, 36, [Fraction(357, 20)]),
        (13, 55, 40, [Fraction(19, 1), Fraction(1, 50)]),
        (14, 65, 44, [Fraction(207, 10), Fraction(1, 5)]),
        (15, 75, 48, [Fraction(227, 10), Fraction(1, 4)]),
    ]
    for hn, hm, hed_g, h_uppers in headline_certs:
        SQ, S = pk_symmetric_pencil(hn, hm)
        p0, z0 = count_pencil_eigs_gt(SQ, S, Fraction(0))
        check(p0 == len(h_uppers) and z0 == 0,
              f"headline inertia mismatch at ({hn},{hm}): p0={p0}, z0={z0}")
        for k_idx, u_k in enumerate(h_uppers, 1):
            pk_gt, zk_eq = count_pencil_eigs_gt(SQ, S, u_k)
            check(pk_gt + zk_eq < k_idx,
                  f"headline bound failed at ({hn},{hm}) k={k_idx}, u={u_k}")
        check(2 * sum(h_uppers, Fraction(0)) < Fraction(hed_g),
              f"headline total bound not < {hed_g}")
    print(f"  Certified {certified_count} exact finite cases across all 12 <= n <= 56 "
          f"(plus 4 clean small-denominator headline certificates).")


# ---------------------------------------------------------------------------
# Suite 2: Exact algebraic tail verification (n >= 57) for Theorem 1
# ---------------------------------------------------------------------------

def suite2_algebraic_tail_ge_57():
    print("[Suite 2] Exact algebraic tail verification for all n >= 57...")
    # Quadratic 9*n^2 - 524*n + 841 > 0 for all n >= 57:
    # At n = 57: value = 214 > 0, derivative 18*n - 524 = 502 > 0, second deriv = 18 > 0.
    v57 = 9 * 57 * 57 - 524 * 57 + 841
    d57 = 18 * 57 - 524
    check(v57 == 214 and v57 > 0, f"unexpected quadratic value at n=57: {v57}")
    check(d57 == 502 and d57 > 0, f"unexpected derivative at n=57: {d57}")
    # Also check 4 * 33 = 132 < 144 = 12^2 (used for 2*sqrt(33) < 12)
    check(4 * 33 < 12 * 12, "2*sqrt(33) < 12 check failed")
    # Spot-check exact integer-squared nuclear-norm inequality for 57 <= n <= 120
    for n in range(57, 121):
        parts = cmg_family_parts(n)
        m = n * (n - 1) // 2 - sum(p * (p - 1) // 2 for p in parts)
        ub = (n - 2) * (n - 3) // 2
        check(n <= m <= ub, f"tail m={m} out of bounds for n={n}")
        k, ell, r = pk_params(n, m)
        check(k == n - 3 and ell == 3 and (k - r) <= 11,
              f"unexpected PK params {(k, ell, r)} at n={n}")
        ed_g = 4 * (n - len(parts))
        # Need ed_g > 2n - 2 + 2*sqrt(14*(n-3)) + 2*sqrt(3*(k-r))
        # Since 2*sqrt(3*(k-r)) <= 2*sqrt(33) < 12, it suffices that
        # ed_g - (2n + 10) > 2*sqrt(14*(n-3)), i.e. LHS > 0 and LHS^2 > 56*(n-3).
        lhs = ed_g - (2 * n + 10)
        check(lhs > 0 and lhs * lhs > 56 * (n - 3),
              f"tail inequality failed at n={n}")
    print("  Verified exact algebraic tail for all n >= 57 (spot-checked 57..120).")


# ---------------------------------------------------------------------------
# Suite 3: Exact self-contained D(P_ell)^{-1} identity for Theorem 2
# ---------------------------------------------------------------------------

def suite3_path_inverse_identity():
    print("[Suite 3] Verifying exact D(P_ell)^{-1} identity for 2 <= ell <= 20...")
    for ell in range(2, 21):
        D = [[Fraction(abs(i - j)) for j in range(ell)] for i in range(ell)]
        # Graph Laplacian L(P_ell)
        L = [[Fraction(0) for _ in range(ell)] for _ in range(ell)]
        for i in range(ell - 1):
            L[i][i] += 1
            L[i + 1][i + 1] += 1
            L[i][i + 1] -= 1
            L[i + 1][i] -= 1
        # M = -(1/2)*L + (1/(2*(ell-1)))*(e_1 + e_ell)(e_1 + e_ell)^T
        c = Fraction(1, 2 * (ell - 1))
        M = [[Fraction(0) for _ in range(ell)] for _ in range(ell)]
        for i in range(ell):
            for j in range(ell):
                val = -Fraction(1, 2) * L[i][j]
                if i in (0, ell - 1) and j in (0, ell - 1):
                    val += c
                M[i][j] = val
        prod = mat_mul(M, D)
        for i in range(ell):
            for j in range(ell):
                expected = Fraction(1 if i == j else 0)
                check(prod[i][j] == expected,
                      f"M*D != I at ell={ell}, ({i},{j}): got {prod[i][j]}")
        # Also verify D(P_ell) has exact inertia (1, 0, ell - 1)
        ip, iz, ineg = symmetric_inertia(D)
        check((ip, iz, ineg) == (1, 0, ell - 1),
              f"unexpected inertia of D(P_{ell}): {(ip, iz, ineg)}")
    print("  Verified exact M_ell * D(P_ell) = I_ell and inertia (1, 0, ell-1) for ell=2..20.")


# ---------------------------------------------------------------------------
# Suite 4: Explicit Paley-complement family H_{p, t} = complement(t * P(p^2))
# ---------------------------------------------------------------------------

def find_quadratic_nonresidue(p):
    squares = {(a * a) % p for a in range(1, p)}
    for x in range(2, p):
        if x not in squares:
            return x
    raise RuntimeError(f"no quadratic nonresidue found for odd prime p={p}")


def build_paley_p2(p):
    """Construct exact Paley graph P(p^2) over F_{p^2} = F_p[x]/(x^2 - nu)."""
    nu = find_quadratic_nonresidue(p)
    elems = [(a, b) for a in range(p) for b in range(p)]
    squares = set()
    for a, b in elems:
        if (a, b) == (0, 0):
            continue
        squares.add(((a * a + nu * b * b) % p, (2 * a * b) % p))
    q = p * p
    check(len(squares) == (q - 1) // 2, f"wrong square count in F_{q}*")
    # Verify -1 is a square in F_{p^2}* (since q = p^2 == 1 mod 4)
    check((p - 1, 0) in squares, f"-1 not a square in F_{q}*")
    A = [[0] * q for _ in range(q)]
    for i, (a1, b1) in enumerate(elems):
        for j, (a2, b2) in enumerate(elems):
            if i == j:
                continue
            if ((a1 - a2) % p, (b1 - b2) % p) in squares:
                A[i][j] = 1
    # Verify symmetry and exact SRG identity: A^2 + A - ((q-1)/4)*I == ((q-1)/4)*J
    k_reg = (q - 1) // 2
    lam_srg = (q - 5) // 4
    mu_srg = (q - 1) // 4
    for i in range(q):
        check(sum(A[i]) == k_reg, f"P({q}) not {k_reg}-regular at {i}")
        for j in range(q):
            check(A[i][j] == A[j][i], f"P({q}) not symmetric at ({i},{j})")
            dot = sum(A[i][w] * A[w][j] for w in range(q))
            if i == j:
                check(dot == k_reg, "diagonal of A^2 mismatch")
            elif A[i][j] == 1:
                check(dot == lam_srg, "adjacent A^2 mismatch")
            else:
                check(dot == mu_srg, "non-adjacent A^2 mismatch")
    return A


def suite4_paley_complement_family():
    print("[Suite 4] Exact verification of Paley-complement family H_{p,t} and Omega(n^{1/6}) ratio...")
    # 4a. Direct graph construction, BFS diameter-2 verification, and exact
    #     integer distance-spectrum verification for (p, t) in {(3,2),(3,3),(5,2),(7,2)}.
    for p, t in [(3, 2), (3, 3), (5, 2), (7, 2)]:
        Ap = build_paley_p2(p)
        q = p * p
        n = t * q
        # Build edges of H_{p,t} = complement(t * P(q))
        edges = []
        for i in range(n):
            ci, ri = divmod(i, q)
            for j in range(i + 1, n):
                cj, rj = divmod(j, q)
                in_Abar = (ci == cj and Ap[ri][rj] == 1)
                if not in_Abar:
                    edges.append((i, j))
        m = len(edges)
        expected_m = n * (n - 1) // 2 - t * q * (q - 1) // 4
        check(m == expected_m, f"H_{{{p},{t}}} edge count mismatch")
        ub = (n - 2) * (n - 3) // 2
        check(n <= m <= ub, f"H_{{{p},{t}}} m={m} not in [{n}, {ub}]")

        D = bfs_distance_matrix(n, edges)
        # Verify D(H_{p,t}) == J - I + A(t * P(q)) entrywise (hence diameter 2)
        max_d = 0
        for i in range(n):
            ci, ri = divmod(i, q)
            for j in range(n):
                cj, rj = divmod(j, q)
                if D[i][j] > max_d:
                    max_d = D[i][j]
                if i == j:
                    exp_d = 0
                else:
                    exp_d = 1 + (1 if (ci == cj and Ap[ri][rj] == 1) else 0)
                check(D[i][j] == exp_d, f"D(H_{{{p},{t}}}) mismatch at ({i},{j})")
        check(max_d == 2, f"H_{{{p},{t}}} diameter != 2")

        # Verify exact integer eigenvalues and multiplicities via exact rational inertia!
        # Eigenvalues:
        #   e1 = n - 1 + (q-1)/2   (mult 1)
        #   e2 = (q-3)/2           (mult t - 1)
        #   e3 = (p-3)/2           (mult t*(q-1)/2)  [>= 0 for p >= 3]
        #   e4 = -(p+3)/2          (mult t*(q-1)/2)  [< 0]
        e1 = Fraction(n - 1 + (q - 1) // 2)
        e2 = Fraction((q - 3) // 2)
        e3 = Fraction((p - 3) // 2)
        e4 = Fraction(-(p + 3) // 2)
        m1, m2, m3, m4 = 1, t - 1, t * (q - 1) // 2, t * (q - 1) // 2
        check(m1 + m2 + m3 + m4 == n, "multiplicity sum mismatch")
        check(e1 * m1 + e2 * m2 + e3 * m3 + e4 * m4 == 0, "spectral trace != 0")
        # For smaller instances (n <= 50), verify exact multiplicities directly on D!
        if n <= 50:
            for eig, mult in [(e1, m1), (e2, m2), (e3, m3), (e4, m4)]:
                shifted = [
                    [Fraction(D[i][j]) - (eig if i == j else Fraction(0)) for j in range(n)]
                    for i in range(n)
                ]
                _, z_cnt, _ = symmetric_inertia(shifted)
                check(z_cnt == mult,
                      f"H_{{{p},{t}}} eig {eig} mult mismatch: got {z_cnt}, expected {mult}")
        ed_h = t * (q - 1) * (p + 3) // 2
        check(2 * (-e4) * m4 == ed_h, "E_D(H_{p,t}) formula mismatch")
        print(f"  Verified H_{{{p},{t}}} (n={n}, m={m}<={ub}): diam=2, exact E_D={ed_h}")

    # 4b. Directly certify the smallest Paley-complement counterexample H_{3,3}
    #     (n=27, m=297 <= 300, E_D(H_{3,3}) = 72 > E_D(PK_{27,297})) via Sylvester LDL^T!
    p_pos, _, ed_ub_27 = certify_pk_energy_strictly_less_than(27, 297, 72)
    # Direct small-denominator certificate for H_{3,3} (n=27, m=297):
    # p+(PK_{27,297}) = 2, lambda_1 < 176/5, lambda_2 < 19/25 => E_D < 1798/25 < 72 = E_D(H_{3,3})
    SQ27, S27 = pk_symmetric_pencil(27, 297)
    p27_0, z27_0 = count_pencil_eigs_gt(SQ27, S27, Fraction(0))
    check(p27_0 == 2 and z27_0 == 0, f"H_{{3,3}} PK inertia mismatch: {(p27_0, z27_0)}")
    p27_u1, z27_u1 = count_pencil_eigs_gt(SQ27, S27, Fraction(176, 5))
    p27_u2, z27_u2 = count_pencil_eigs_gt(SQ27, S27, Fraction(19, 25))
    check(p27_u1 == 0 and z27_u1 == 0, "PK_{27,297} lambda_1 < 176/5 failed")
    check(p27_u2 == 1 and z27_u2 == 0, "PK_{27,297} lambda_2 < 19/25 failed")
    check(2 * (Fraction(176, 5) + Fraction(19, 25)) == Fraction(1798, 25) and Fraction(1798, 25) < 72,
          "H_{3,3} sum check")
    print(f"  Direct Paley witness H_{{3,3}} (n=27, m=297): "
          f"E_D(PK) < {ed_ub_27.numerator}/{ed_ub_27.denominator} < 72 = E_D(H_{{3,3}}) "
          f"(clean cert: lambda_1 < 176/5, lambda_2 < 19/25 => E_D < 1798/25 < 72)")

    # 4c. Exact integer verification of the universal non-asymptotic Theorem 3
    #     inequalities for H_{p, p^4} across odd primes p in {3,5,7,11,13,17,19,23,29,31,97,101}.
    for p in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 97, 101]:
        q = p * p
        t = p ** 4
        n = p ** 6
        mbar = n * (q - 1) // 4
        m = n * (n - 1) // 2 - mbar
        ub = (n - 2) * (n - 3) // 2
        check(n <= m <= ub - 3, f"m bounds failed at p={p}")
        k, ell, r = pk_params(n, m)
        check(ell == (q + 3) // 4, f"exact ell formula failed at p={p}")
        check(k == n - ell, f"exact k formula failed at p={p}")
        check(k - r == ell * (ell + 1) // 2 - 1, f"exact k-r formula failed at p={p}")
        # Verify the elementary rational bounds used in Theorem 3's closed-form proof:
        # (i)   ell <= p^2 / 3
        check(3 * ell <= q, f"ell <= p^2/3 failed at p={p}")
        # (ii)  k * ell*(ell+1)*(2*ell+1)/6 < (14/729) * p^12 < (16/729) * p^12 = ((4/27)*p^6)^2
        #       => 2*sqrt(...) < (8/27)*p^6
        s2 = ell * (ell + 1) * (2 * ell + 1) // 6
        check(4 * k * s2 * 729 < 64 * (p ** 12), f"cross bound failed at p={p}")
        # (iii) ell*(ell-1) + 2*sqrt((k-r)*ell) - 2*ell - 2 < (1/27)*p^6
        #       Proof: (k-r)*ell < ell^3 => 2*sqrt((k-r)*ell) < 2*ell^2, and
        #       ell*(ell-1) + 2*ell^2 - 2*ell - 2 < 3*ell^2 <= p^4/3 <= p^6/27.
        check((k - r) * ell < ell ** 3, f"(k-r)*ell < ell^3 failed at p={p}")
        check(3 * ell * ell * 27 <= p ** 6, f"rest bound failed at p={p}")
        # (iv)  E_D(H_{p, p^4}) = p^4*(p^2-1)*(p+3)/2 > p^7/2 + p^6
        ed_h = t * (q - 1) * (p + 3) // 2
        check(2 * ed_h > p ** 7 + 2 * (p ** 6), f"E_D(H) lower bound failed at p={p}")
        # (v)   Hence E_D(H) / E_D(PK) > ((p^7/2 + p^6) / ((7/3)*p^6)) = (3/14)*p + 3/7 > 1
        ratio_lb = Fraction(3 * p + 6, 14)
        check(ratio_lb > 1, f"ratio_lb <= 1 at p={p}")
    # Direct BFS check of universal-vertex padding: H_{3,3} v K_1 has diameter 2 and contains D(H_{3,3}) as principal submatrix
    adj_p9 = build_paley_p2(3)
    n_h33 = 27
    edges_h33 = []
    for u in range(n_h33):
        cu, vu = divmod(u, 9)
        for v in range(u + 1, n_h33):
            cv, vv = divmod(v, 9)
            if cu != cv or adj_p9[vu][vv] == 0:
                edges_h33.append((u, v))
    D_h33 = bfs_distance_matrix(n_h33, edges_h33)
    edges_pad = list(edges_h33) + [(u, n_h33) for u in range(n_h33)]
    D_pad = bfs_distance_matrix(n_h33 + 1, edges_pad)
    check(max(max(row) for row in D_pad) == 2, "Padded graph H_{3,3} v K_1 does not have diameter 2")
    for i in range(n_h33):
        for j in range(n_h33):
            check(D_pad[i][j] == D_h33[i][j], "D(H_{3,3}) is not an exact principal submatrix of D(H_{3,3} v K_1)")
    print("  Verified universal closed-form ratio E_D(H_{p,p^4})/E_D(PK) > (3/14)*n^{1/6} + 3/7 for all tested primes p >= 3, plus universal-vertex padding principal-submatrix preservation.")


# ---------------------------------------------------------------------------
# Suite 5: Exact rational certification of all 12 violations of CCF Conj. 5
# ---------------------------------------------------------------------------

def suite5_ccf_conjecture5_violations():
    print("[Suite 5] Certifying all 12 violations of Caporossi-Chasset-Furtula Conjecture 5...")
    cases = [
        (5, 4), (5, 5),
        (6, 6), (6, 7), (6, 8),
        (7, 10), (7, 11), (7, 12),
        (8, 15), (8, 16),
        (9, 21),
        (10, 28),
    ]
    for n, m in cases:
        m_lo = (n - 2) * (n - 3) // 2
        m_hi = n * (n - 3) // 2
        check(m_lo <= m <= m_hi, f"({n},{m}) outside Conjecture 5 range [{m_lo}, {m_hi}]")
        c5 = Fraction(4 * n * (n * n - 2 * m - n), n * n - 2 * m)
        # Since E_D(G) >= 2 * lambda_1(D(G)), certifying lambda_1(D(PK)) > c5 / 2
        # (i.e., D(PK) - (c5/2)*I has >= 1 positive eigenvalue) proves E_D(PK) > c5!
        D = bfs_distance_matrix(n, pk_edges(n, m))
        if n == 5:
            # Also certify directly via uniform Rayleigh quotient 2*(1^T D 1)/n > C5
            rq2 = Fraction(2 * sum(D[i][j] for i in range(n) for j in range(n)), n)
            check(rq2 > c5, f"uniform Rayleigh check failed at ({n},{m}): {rq2} <= {c5}")
        half_c5 = c5 / 2
        shifted = [
            [Fraction(D[i][j]) - (half_c5 if i == j else Fraction(0)) for j in range(n)]
            for i in range(n)
        ]
        n_pos, _, _ = symmetric_inertia(shifted)
        check(n_pos >= 1, f"failed to certify E_D(PK_{n},{m}) > C5={c5}")
        print(f"  n={n:2d}, m={m:2d} in [{m_lo:2d},{m_hi:2d}]: "
              f"certified 2*lambda_1(PK) > C5 = {c5.numerator}/{c5.denominator}")
    print(f"  Certified all {len(cases)} exact rational violations of Conjecture 5.")


# ---------------------------------------------------------------------------
# Suite 6: Exact exhaustive positive verification for n = 6, m = 6
# ---------------------------------------------------------------------------

def suite6_exhaustive_n6_m6():
    print("[Suite 6] Exact exhaustive verification of Conjecture 8.13 (preprint 8.12) for n = 6, m = 6...")
    # All 15 pairs on 6 vertices; enumerate all C(15, 6) = 5005 6-edge graphs.
    # Group connected graphs by sorted degree sequence + sorted distance multiset
    # so we verify uniqueness of PK_{6,6} (lollipop C_3 + P_3) in exact rational arithmetic.
    n = 6
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def gen_comb(start, left, acc):
        if left == 0:
            yield tuple(acc)
            return
        for idx in range(start, len(all_pairs) - left + 1):
            acc.append(all_pairs[idx])
            yield from gen_comb(idx + 1, left - 1, acc)
            acc.pop()

    # Exact lower bound on E_D(PK_{6,6}): certify lambda_1(PK_{6,6}) > 1066/100
    # (exact E_D(PK_{6,6}) = 21.335926..., so 2 * 1066/100 = 2132/100 = 21.32).
    D_pk6 = bfs_distance_matrix(6, pk_edges(6, 6))
    t_lb = Fraction(1066, 100)
    sh_pk6 = [[Fraction(D_pk6[i][j]) - (t_lb if i == j else Fraction(0)) for j in range(6)] for i in range(6)]
    p_pk6, _, _ = symmetric_inertia(sh_pk6)
    check(p_pk6 == 1, "PK_{6,6} lower bound check failed")
    pk6_dist_sig = tuple(sorted(D_pk6[i][j] for i in range(6) for j in range(i + 1, 6)))
    pk6_deg_sig = tuple(sorted(sum(1 for j in range(6) if D_pk6[i][j] == 1) for i in range(6)))

    connected_count = 0
    extremal_count = 0
    strictly_smaller_count = 0
    for edges in gen_comb(0, 6, []):
        # Fast connectivity check via BFS
        adj = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        vis = [False] * n
        vis[0] = True
        q = deque([0])
        cnt = 1
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    cnt += 1
                    q.append(v)
        if cnt != n:
            continue
        connected_count += 1
        deg_sig = tuple(sorted(len(adj[i]) for i in range(n)))
        # Direct exact isomorphism check for PK_{6,6} (C_3 with P_3 attached):
        # deg sequence (1,2,2,2,2,3), the unique deg-3 vertex has two adjacent deg-2
        # neighbors (triangle) and one non-triangle deg-2 neighbor whose other
        # neighbor is a deg-2 vertex adjacent to the deg-1 leaf.
        is_pk6 = False
        if deg_sig == (1, 2, 2, 2, 2, 3):
            v3 = [i for i in range(n) if len(adj[i]) == 3][0]
            nbrs = adj[v3]
            adj_sets = [set(adj[i]) for i in range(n)]
            tri_pairs = [
                (nbrs[a], nbrs[b])
                for a in range(3)
                for b in range(a + 1, 3)
                if nbrs[b] in adj_sets[nbrs[a]]
            ]
            if len(tri_pairs) == 1:
                tri_set = set(tri_pairs[0])
                p1 = [w for w in nbrs if w not in tri_set][0]
                if len(adj[p1]) == 2:
                    p2 = [w for w in adj[p1] if w != v3][0]
                    if len(adj[p2]) == 2:
                        p3 = [w for w in adj[p2] if w != p1][0]
                        if len(adj[p3]) == 1:
                            is_pk6 = True
        if is_pk6:
            extremal_count += 1
            continue
        # Every non-PK_{6,6} connected (6,6) graph is directly certified via
        # exact rational Sylvester inertia to satisfy E_D(G) < 2 * t_lb = 21.32 < E_D(PK_{6,6}).
        D = bfs_distance_matrix(n, edges)
        p0, z0, _ = symmetric_inertia(D)
        check(p0 >= 1, "expected p_+(D) >= 1")
        if p0 == 1:
            sh = [[Fraction(D[i][j]) - (t_lb if i == j else Fraction(0)) for j in range(n)] for i in range(n)]
            pu, zu, _ = symmetric_inertia(sh)
            check(pu == 0 and zu == 0,
                  f"non-PK n=6 graph failed E_D < 21.32 check")
        else:
            I6 = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
            DF = [[Fraction(D[i][j]) for j in range(n)] for i in range(n)]
            uppers = [isolate_kth_largest_upper(DF, I6, k_i, Fraction(0), Fraction(25), steps=25)
                      for k_i in range(1, p0 + 1)]
            check(sum(uppers, Fraction(0)) < t_lb,
                  f"non-PK n=6 graph with p+={p0} failed E_D < 21.32")
        strictly_smaller_count += 1
    # Number of labeled copies of PK_{6,6}: 6! / |Aut(PK_{6,6})| = 720 / 2 = 360.
    check(extremal_count == 360, f"expected 360 labeled PK_{{6,6}}, got {extremal_count}")
    check(extremal_count + strictly_smaller_count == connected_count, "count mismatch")
    print(f"  Exhaustively certified ALL {connected_count} connected labeled (6,6) graphs directly "
          f"({strictly_smaller_count} strictly < 21.32; {extremal_count} isomorphic to PK_{{6,6}} with E_D > 21.32).")


# ---------------------------------------------------------------------------
# Suite 7: Explicit negative controls
# ---------------------------------------------------------------------------

def suite7_negative_controls():
    print("[Suite 7] Running explicit negative controls...")
    # Control 1: At n = 11, m = 36 = (11-2)(11-3)/2, the strongest CMG K_{5,3,3}
    # has E_D = 32, which is STRICTLY LESS than E_D(PK_{11, 36})!
    # Certify lambda_1(PK_{11, 36}) > 16 => E_D(PK_{11, 36}) > 32 = E_D(K_{5,3,3}).
    D11 = bfs_distance_matrix(11, pk_edges(11, 36))
    sh11 = [[Fraction(D11[i][j]) - (Fraction(16) if i == j else Fraction(0)) for j in range(11)] for i in range(11)]
    p11, _, _ = symmetric_inertia(sh11)
    check(p11 >= 1, "negative control n=11 failed: expected E_D(PK_{11,36}) > 32")

    # Control 2: Verify certify_pk_energy_strictly_less_than REJECTS a false bound
    # (claiming E_D(PK_{12, 45}) < 35, whereas E_D(PK_{12, 45}) > 35.68).
    rejected = False
    try:
        certify_pk_energy_strictly_less_than(12, 45, 35)
    except RuntimeError:
        rejected = True
    check(rejected, "negative control failed: verifier accepted false upper bound 35 for PK_{12,45}")

    # Control 3: Verify bfs_distance_matrix REJECTS a disconnected graph.
    rejected_disc = False
    try:
        bfs_distance_matrix(4, [(0, 1), (2, 3)])
    except RuntimeError:
        rejected_disc = True
    check(rejected_disc, "negative control failed: BFS accepted disconnected graph")

    # Control 4: Verify symmetric_inertia REJECTS an asymmetric matrix.
    rejected_asym = False
    try:
        symmetric_inertia([[0, 1], [2, 0]])
    except RuntimeError:
        rejected_asym = True
    check(rejected_asym, "negative control failed: inertia accepted asymmetric matrix")

    # Control 5: Verify NO complete multipartite graph (all parts >= 1, including singleton parts!)
    # beats PK_{n, m} for any 6 <= n <= 11 with n <= m <= (n-2)(n-3)/2.
    def parts_all(rem, mv):
        if rem == 0:
            yield ()
            return
        for first in range(min(rem, mv), 0, -1):
            for rest in parts_all(rem - first, first):
                yield (first,) + rest

    checked_cmg_ge2 = 0
    checked_cmg_sgl = 0
    for n in range(6, 12):
        ub = (n - 2) * (n - 3) // 2
        for parts in parts_all(n, n):
            if len(parts) < 2:
                continue
            m = n * (n - 1) // 2 - sum(p * (p - 1) // 2 for p in parts)
            if not (n <= m <= ub):
                continue
            SQ, S = pk_symmetric_pencil(n, m)
            if 1 not in parts:
                ed_cmg = Fraction(4 * (n - len(parts)))
                p_gt, _ = count_pencil_eigs_gt(SQ, S, ed_cmg / 2)
                check(p_gt >= 1, f"unexpected CMG (parts>=2) tie/win at n={n}, parts={parts}, m={m}")
                checked_cmg_ge2 += 1
            else:
                edges = []
                offset = 0
                groups = []
                for p in parts:
                    groups.append(list(range(offset, offset + p)))
                    offset += p
                for gi in range(len(groups)):
                    for gj in range(gi + 1, len(groups)):
                        for u in groups[gi]:
                            for v in groups[gj]:
                                edges.append((u, v))
                D_cmg = bfs_distance_matrix(n, edges)
                p0, _, _ = symmetric_inertia(D_cmg)
                In = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
                DF = [[Fraction(D_cmg[i][j]) for j in range(n)] for i in range(n)]
                uppers = [
                    isolate_kth_largest_upper(DF, In, k_i, Fraction(0), Fraction(2 * n), steps=30)
                    for k_i in range(1, p0 + 1)
                ]
                ed_ub = 2 * sum(uppers, Fraction(0))
                p_gt, _ = count_pencil_eigs_gt(SQ, S, ed_ub / 2)
                check(p_gt >= 1, f"unexpected CMG (singleton) tie/win at n={n}, parts={parts}, m={m}")
                checked_cmg_sgl += 1
    check(checked_cmg_ge2 == 17 and checked_cmg_sgl == 16,
          f"unexpected CMG count: ge2={checked_cmg_ge2}, sgl={checked_cmg_sgl}")
    print(f"  All 5 negative controls passed (incl. exact proof that all {checked_cmg_ge2 + checked_cmg_sgl} CMGs on n<=11 "
          f"[{checked_cmg_ge2} parts>=2 + {checked_cmg_sgl} with singletons] lose strictly to PK_{{n,m}}).")


def main():
    suite1_all_n_12_to_56()
    suite2_algebraic_tail_ge_57()
    suite3_path_inverse_identity()
    suite4_paley_complement_family()
    suite5_ccf_conjecture5_violations()
    suite6_exhaustive_n6_m6()
    suite7_negative_controls()
    print("\nALL 7 EXACT RATIONAL VERIFICATION SUITES PASSED.")


if __name__ == "__main__":
    main()
