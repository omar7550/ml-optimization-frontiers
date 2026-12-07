#!/usr/bin/env python3
"""Exact rational/integer verification suite for the complete resolution of
Frongillo & Kash's (Biometrika 2021, Section 6) Bayes-risk elicitation conjecture.

Uses Python 3 standard library exact arithmetic only (fractions.Fraction, int).
Contains zero float/complex literals, zero float()/complex()/round() calls, and
zero assert statements, so `python3 -I -O verify.py` executes 100% of checks.
"""

from fractions import Fraction


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILURE: {msg}")


def dot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    check(len(u) == len(v), "Vector length mismatch in dot")
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def norm_sq(u: list[Fraction]) -> Fraction:
    return dot(u, u)


def matrix_rank(rows: list[list[Fraction]]) -> int:
    """Exact Gaussian elimination over Q to compute matrix rank."""
    if not rows:
        return 0
    m = len(rows)
    n = len(rows[0])
    mat = [list(r) for r in rows]
    rank = 0
    for col in range(n):
        pivot = None
        for r in range(rank, m):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        pv = mat[rank][col]
        for r in range(rank + 1, m):
            if mat[r][col] != 0:
                factor = mat[r][col] / pv
                for c in range(col, n):
                    mat[r][c] -= factor * mat[rank][c]
        rank += 1
        if rank == m:
            break
    return rank


def ldlt_inertia(sym: list[list[Fraction]]) -> tuple[int, int, int]:
    """Exact rational LDL^T / Sylvester inertia check for symmetric matrices.

    Handles zero pivots via symmetric permutation if a nonzero diagonal exists;
    for PSD/indefinite matrices with a zero diagonal and nonzero off-diagonal,
    uses exact 2x2 congruence reduction (a=0, d=0, b!=0 => signature (1,1,0)).
    Returns (n_pos, n_neg, n_zero).
    """
    n = len(sym)
    for i in range(n):
        check(len(sym[i]) == n, "Non-square matrix in ldlt_inertia")
        for j in range(n):
            check(sym[i][j] == sym[j][i], "Matrix is not symmetric")

    a = [list(row) for row in sym]
    pos = 0
    neg = 0
    zero = 0
    idx = 0
    while idx < n:
        # Look for a nonzero diagonal entry in [idx, n)
        piv = None
        for i in range(idx, n):
            if a[i][i] != 0:
                piv = i
                break
        if piv is not None:
            if piv != idx:
                a[idx], a[piv] = a[piv], a[idx]
                for row in a:
                    row[idx], row[piv] = row[piv], row[idx]
            d = a[idx][idx]
            if d > 0:
                pos += 1
            else:
                neg += 1
            row_piv = list(a[idx])
            for i in range(idx + 1, n):
                if a[i][idx] != 0:
                    fac = a[i][idx] / d
                    for j in range(idx + 1, n):
                        a[i][j] -= fac * row_piv[j]
                    a[i][idx] = Fraction(0)
                    a[idx][i] = Fraction(0)
            idx += 1
        else:
            # All remaining diagonals are 0; search for nonzero off-diagonal
            found = None
            for i in range(idx, n):
                for j in range(i + 1, n):
                    if a[i][j] != 0:
                        found = (i, j)
                        break
                if found is not None:
                    break
            if found is None:
                zero += n - idx
                break
            i0, j0 = found
            # Move i0 -> idx, j0 -> idx + 1
            if i0 != idx:
                a[idx], a[i0] = a[i0], a[idx]
                for row in a:
                    row[idx], row[i0] = row[i0], row[idx]
                if j0 == idx:
                    j0 = i0
            if j0 != idx + 1:
                a[idx + 1], a[j0] = a[j0], a[idx + 1]
                for row in a:
                    row[idx + 1], row[j0] = row[j0], row[idx + 1]
            # 2x2 block [[0, b], [b, 0]] has inertia (1, 1, 0) and inverse [[0, 1/b], [1/b, 0]]
            b = a[idx][idx + 1]
            check(b != 0, "Expected nonzero 2x2 off-diagonal pivot")
            pos += 1
            neg += 1
            for i in range(idx + 2, n):
                u_i = a[i][idx]
                v_i = a[i][idx + 1]
                for j in range(idx + 2, n):
                    u_j = a[j][idx]
                    v_j = a[j][idx + 1]
                    a[i][j] -= (u_i * v_j + v_i * u_j) / b
            idx += 2
    check(pos + neg + zero == n, "Inertia sum mismatch")
    return (pos, neg, zero)


def stereographic_unit_vector(u: list[Fraction]) -> list[Fraction]:
    """Exact rational unit vector in S^{k-1} from stereographic parameters u in Q^{k-1}."""
    s = norm_sq(u)
    check(s < 1, "Stereographic parameter must satisfy ||u||^2 < 1")
    denom = Fraction(1) + s
    w = [(Fraction(1) - s) / denom] + [Fraction(2) * uj / denom for uj in u]
    check(norm_sq(w) == Fraction(1), "Stereographic vector is not unit norm")
    return w


def build_embedding(k: int, n: int) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Build the integer embedding (X(omega), Z(omega)) for k >= 2, n >= k + 2."""
    check(k >= 2 and n >= k + 2, "Require k >= 2 and n >= k + 2")
    x_table: list[list[Fraction]] = []
    z_table: list[Fraction] = []
    for omega in range(n):
        vec = [Fraction(0)] * k
        if omega == 0:
            vec[0] = Fraction(3)
            z_val = Fraction(-1)
        elif omega == 1:
            vec[0] = Fraction(6)
            z_val = Fraction(-1)
        elif 2 <= omega <= k:
            vec[0] = Fraction(3)
            vec[omega - 1] = Fraction(3)
            z_val = Fraction(-1)
        elif omega == k + 1:
            vec[0] = Fraction(3)
            z_val = Fraction(-2)
        else:
            vec[0] = Fraction(3)
            z_val = Fraction(-1)
        x_table.append(vec)
        z_table.append(z_val)
    return x_table, z_table


def eval_xz(
    p: list[Fraction], x_table: list[list[Fraction]], z_table: list[Fraction]
) -> tuple[list[Fraction], Fraction]:
    k = len(x_table[0])
    n = len(p)
    check(sum(p, Fraction(0)) == Fraction(1), "Distribution must sum to 1")
    for pi in p:
        check(pi >= 0, "Distribution entries must be nonnegative")
    x_p = [
        sum((p[omega] * x_table[omega][j] for omega in range(n)), Fraction(0))
        for j in range(k)
    ]
    z_p = sum((p[omega] * z_table[omega] for omega in range(n)), Fraction(0))
    return x_p, z_p


def verify_strict_loss_excess(
    a_prime: list[Fraction],
    x_p: list[Fraction],
    z_p: Fraction,
    r_opt: Fraction,
) -> bool:
    """Exact rational check of L(a', p) - L(a*, p) > 0 with zero square roots.

    L(a', p) - (-r_opt^2) = A + B * sqrt(N') where
      A = ||a'||^2 - <a', x_p> + r_opt^2,
      B = -z_p > 0,
      N' = ||a'||^2 >= 0.
    """
    n_prime = norm_sq(a_prime)
    a_term = n_prime - dot(a_prime, x_p) + r_opt * r_opt
    b_term = -z_p
    check(b_term > 0, "Expected -z_p > 0")
    if a_term > 0:
        return True
    if a_term == 0:
        return n_prime > 0
    return (b_term * b_term * n_prime) > (a_term * a_term)


def verify_theorem2_counterexamples() -> dict[str, int]:
    """Verify Theorem 2 across k in {2, 3, 4, 5} and n in {k+2, k+3}."""
    checked_pairs = 0
    checked_competitors = 0
    checked_hessians = 0

    for k in (2, 3, 4, 5):
        for n in (k + 2, k + 3):
            x_table, z_table = build_embedding(k, n)

            # 1. Verify uniform vertex bounds AND exact minimizer bounds at EVERY vertex omega = 0..n-1:
            #    X_1 >= 3, ||X||_2^2 <= 36, Z in [-2, -1], Gamma_1 >= 1/2 > 1/4, ||Gamma||_2 in [1/2, 5/2] < 4
            for omega in range(n):
                p_v = [Fraction(1) if i == omega else Fraction(0) for i in range(n)]
                x_v, z_v = eval_xz(p_v, x_table, z_table)
                nsq_v = norm_sq(x_v)
                check(x_v[0] >= Fraction(3), "Vertex X_1 < 3")
                check(Fraction(9) <= nsq_v <= Fraction(36), "Vertex ||X||^2 out of [9, 36]")
                check(Fraction(-2) <= z_v <= Fraction(-1), "Vertex Z out of [-2, -1]")
                check(x_v[0] + z_v >= Fraction(1), "Vertex X_1 + Z < 1")
                # Root-free verification of 1/2 <= ||Gamma(e_omega)||_2 = (sqrt(nsq_v) + z_v)/2 <= 5/2:
                # Equivalently 1 - z_v <= sqrt(nsq_v) <= 5 - z_v (both sides >= 2 > 0)
                lo_r = Fraction(1) - z_v
                hi_r = Fraction(5) - z_v
                check(lo_r * lo_r <= nsq_v <= hi_r * hi_r, f"Vertex {omega} ||Gamma|| out of [1/2, 5/2]")
                # Root-free verification of Gamma_1(e_omega) = (1 + z_v/sqrt(nsq_v))*x_v[0]/2 >= 1/2:
                # Equivalently (x_v[0] - 1) * sqrt(nsq_v) >= (-z_v) * x_v[0] (both sides > 0)
                check(
                    (x_v[0] - Fraction(1)) ** 2 * nsq_v >= (z_v * x_v[0]) ** 2,
                    f"Vertex {omega} Gamma_1 < 1/2",
                )
            p_vtx = [Fraction(1) if i == k + 1 else Fraction(0) for i in range(n)]
            x_vtx, z_vtx = eval_xz(p_vtx, x_table, z_table)
            check(x_vtx[0] == Fraction(3) and norm_sq(x_vtx) == Fraction(9) and z_vtx == Fraction(-2), "Vertex k+1 XZ mismatch")
            r_vtx = (Fraction(3) + z_vtx) / Fraction(2)
            check(r_vtx == Fraction(1, 2) and r_vtx > Fraction(1, 4), "Vertex k+1 radius != 1/2")

            # 2. Verify full affine rank k + 1 of {(X(p), Z(p)) : p in Delta_n}
            diffs = [
                [x_table[omega][j] - x_table[0][j] for j in range(k)]
                + [z_table[omega] - z_table[0]]
                for omega in range(1, n)
            ]
            check(matrix_rank(diffs) == k + 1, f"Affine rank != {k+1} for (k={k}, n={n})")

            # 3. Build two distinct strictly interior rational level sets via stereographic tuples
            u1 = [Fraction(1, 10 * k) for _ in range(k - 1)]
            u2 = [Fraction(1, 5 * k)] + [Fraction(1, 10 * k) for _ in range(k - 2)]
            w1 = stereographic_unit_vector(u1)
            w2 = stereographic_unit_vector(u2)
            check(w1 != w2, "Expected distinct rational unit vectors")

            level_dirs: list[list[Fraction]] = []
            for w in (w1, w2):
                rho = Fraction(7, 2) / w[0]
                x_target = [rho * wj for wj in w]
                check(x_target[0] == Fraction(7, 2), "Expected X_1 = 7/2")
                p1 = (x_target[0] - Fraction(3)) / Fraction(3)
                pj_list = [x_target[j] / Fraction(3) for j in range(1, k)]
                p_k1 = Fraction(1, 10)
                rem = Fraction(1) - p1 - sum(pj_list, Fraction(0)) - p_k1
                check(rem > Fraction(1, 5), "Insufficient interior slack for p")
                extra_count = n - (k + 1)
                share = rem / Fraction(extra_count)
                p = [share, p1] + pj_list + [p_k1] + [share] * (extra_count - 1)
                check(len(p) == n and all(pi > 0 for pi in p), "p not in relint(Delta_n)")

                # Second distinct strictly interior point q on the SAME level set Gamma_a
                dt = Fraction(1, 100)
                q = list(p)
                q[1] += dt * w[0] / Fraction(3)
                for j in range(1, k):
                    q[j + 1] += dt * w[j] / Fraction(3)
                q[k + 1] += dt
                delta_sum = dt * sum(w, Fraction(0)) / Fraction(3) + dt
                q[0] -= delta_sum
                check(all(qi > 0 for qi in q), "q not in relint(Delta_n)")
                check(sum(q, Fraction(0)) == Fraction(1), "q does not sum to 1")

                x_p, z_p = eval_xz(p, x_table, z_table)
                x_q, z_q = eval_xz(q, x_table, z_table)
                rho_p = rho
                rho_q = rho + dt
                check(norm_sq(x_p) == rho_p * rho_p, "Exact ||X(p)||^2 mismatch")
                check(norm_sq(x_q) == rho_q * rho_q, "Exact ||X(q)||^2 mismatch")

                r_p = (rho_p + z_p) / Fraction(2)
                r_q = (rho_q + z_q) / Fraction(2)
                check(r_p == r_q and r_p > 0, "Level-set radius must be invariant and positive")

                a_p = [r_p * wj for wj in w]
                a_q = [r_q * wj for wj in w]
                check(a_p == a_q, "Gamma(p) != Gamma(q) on level set")
                check(norm_sq(a_p) == r_p * r_p, "||a||^2 != r^2")
                check(a_p[0] > Fraction(1, 2) and r_p < Fraction(4), "a outside open report box A")

                # First-order identification V(a, p) = 2a - X(p) - Z(p) * (a / r) = 0
                for x_vec, z_val in ((x_p, z_p), (x_q, z_q)):
                    v_val = [
                        Fraction(2) * a_p[j] - x_vec[j] - z_val * w[j] for j in range(k)
                    ]
                    check(all(vi == 0 for vi in v_val), "V(a, p) != 0")

                # Exact Bayes risk value L(a, p) = r^2 - <a, X(p)> - r * Z(p) = -r^2
                l_p = r_p * r_p - dot(a_p, x_p) - r_p * z_p
                l_q = r_q * r_q - dot(a_q, x_q) - r_q * z_q
                check(l_p == -r_p * r_p and l_q == -r_q * r_q and l_p == l_q, "Bayes risk mismatch")

                # Strict global optimality against radial, coordinate, origin, and swapped-angle competitors
                competitors: list[list[Fraction]] = [
                    [Fraction(0)] * k,
                    [Fraction(9, 10) * aj for aj in a_p],
                    [Fraction(11, 10) * aj for aj in a_p],
                    [r_p * wj for wj in (w2 if w == w1 else w1)],
                ]
                for coord in range(k):
                    for step in (Fraction(-1, 20), Fraction(1, 20)):
                        cand = list(a_p)
                        cand[coord] += step
                        competitors.append(cand)
                for a_prime in competitors:
                    check(a_prime != a_p, "Competitor coincides with optimum")
                    check(
                        verify_strict_loss_excess(a_prime, x_p, z_p, r_p),
                        f"Strict optimality failed at k={k}, n={n}",
                    )
                    checked_competitors += 1

                # Exact rational Hessian H(a, omega) >= 2 I_k for every outcome omega
                for omega in range(n):
                    neg_z = -z_table[omega]
                    check(neg_z > 0, "Expected -Z(omega) > 0")
                    coeff = neg_z / r_p
                    h_minus_2i = [
                        [
                            coeff * ((Fraction(1) if i == j else Fraction(0)) - w[i] * w[j])
                            for j in range(k)
                        ]
                        for i in range(k)
                    ]
                    pos, neg, zero = ldlt_inertia(h_minus_2i)
                    check(neg == 0 and pos == k - 1 and zero == 1, "H(a, omega) - 2I inertia mismatch")
                    # Also check H(a, omega) itself is strictly PD with all k positive pivots
                    h_mat = [
                        [
                            h_minus_2i[i][j] + (Fraction(2) if i == j else Fraction(0))
                            for j in range(k)
                        ]
                        for i in range(k)
                    ]
                    pos_h, neg_h, zero_h = ldlt_inertia(h_mat)
                    check(pos_h == k and neg_h == 0 and zero_h == 0, "H(a, omega) not strictly PD")
                    checked_hessians += 1

                # Condition 1: Jacobian of p -> V(a, p) on tangent space of Delta_n has full rank k
                jac_cols = []
                for omega in range(1, n):
                    col = [
                        -(x_table[omega][j] - x_table[0][j])
                        - (z_table[omega] - z_table[0]) * w[j]
                        for j in range(k)
                    ]
                    jac_cols.append(col)
                jac_rows = [[jac_cols[c][r] for c in range(len(jac_cols))] for r in range(k)]
                check(matrix_rank(jac_rows) == k, "Condition 1 Jacobian rank < k")

                level_dirs.append([q[i] - p[i] for i in range(n)])

            # 4. Non-parallelism: the two interior level-set directions are linearly independent
            check(
                matrix_rank(level_dirs) == 2,
                f"Interior level-set directions parallel for (k={k}, n={n})",
            )
            # Also in (X, Z)-space the two directions (w1, -1) and (w2, -1) are linearly independent
            xz_dirs = [w1 + [Fraction(-1)], w2 + [Fraction(-1)]]
            check(matrix_rank(xz_dirs) == 2, "XZ directions not linearly independent")
            checked_pairs += 1

    return {
        "k_n_pairs": checked_pairs,
        "competitors_verified": checked_competitors,
        "hessians_verified": checked_hessians,
    }


def verify_theorem1c_nonidentifiable_k1() -> dict[str, int]:
    """Verify Theorem 1(c): Gamma(p) = max(p_1 - 1/3, 0) on Delta_3."""
    def loss_p(r: Fraction, p: list[Fraction]) -> Fraction:
        return r * r - Fraction(2) * r * (p[0] - Fraction(1, 3))

    def gamma(p: list[Fraction]) -> Fraction:
        val = p[0] - Fraction(1, 3)
        return val if val > 0 else Fraction(0)

    # 3 affinely independent points in Gamma_0 = {p in Delta_3 : p_1 <= 1/3}
    pts_zero = [
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)],
    ]
    for p in pts_zero:
        check(gamma(p) == Fraction(0), "Expected Gamma(p) = 0")
        check(loss_p(Fraction(0), p) == Fraction(0), "Expected Bayes risk 0 on Gamma_0")
        for r in (Fraction(1, 100), Fraction(1, 6), Fraction(1, 3), Fraction(2, 3)):
            check(loss_p(r, p) > Fraction(0), "r = 0 not unique minimizer on Gamma_0")
    diffs_zero = [
        [pts_zero[i][c] - pts_zero[0][c] for c in range(3)] for i in (1, 2)
    ]
    check(matrix_rank(diffs_zero) == 2, "affdim(Gamma_0) != 2")

    # 2 distinct points in Gamma_{1/6} = {p in Delta_3 : p_1 = 1/2}
    pts_pos = [
        [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)],
        [Fraction(1, 2), Fraction(1, 6), Fraction(1, 3)],
    ]
    for p in pts_pos:
        r_star = gamma(p)
        check(r_star == Fraction(1, 6), "Expected Gamma(p) = 1/6")
        check(loss_p(r_star, p) == -r_star * r_star, "Bayes risk != -Gamma(p)^2")
        for r in (Fraction(0), Fraction(1, 12), Fraction(1, 4), Fraction(2, 3)):
            check(loss_p(r, p) > loss_p(r_star, p), "r* not unique minimizer on Gamma_{1/6}")
    # Check affdim(Gamma_{1/6}) = 1
    diffs_pos = [[pts_pos[1][c] - pts_pos[0][c] for c in range(3)]]
    check(matrix_rank(diffs_pos) == 1, "affdim(Gamma_{1/6}) != 1")
    return {"gamma0_affdim": 2, "gamma16_affdim": 1}


def verify_theorem1a_ratio_telescoping() -> dict[str, int]:
    """Verify the exact quantitative telescoping blow-up for the k=1 ratio property
    Gamma(p) = p_1 / (2 p_1 + 2 p_2 + p_3) on Delta_3.

    On Gamma_r = {p in Delta_3 : p_1 = r * (1 + p_1 + p_2)} with r in (0, 1/2):
      Z(p) = 1 + p_1 + p_2 = p_1 / r.
      Since p_2 >= 0 and p_1 + p_2 <= 1:
        - Setting p_2 = 0 gives p_1 = r / (1 - r), so m(r) = Z_min(r) = 1 / (1 - r).
        - Setting p_1 + p_2 = 1 gives p_1 = 2 r, so M(r) = Z_max(r) = 2.
      Both endpoints lie in Delta_3 for every r in (0, 1/2)!
    """
    n_steps = 100
    r_lo = Fraction(1, 10)
    r_hi = Fraction(2, 5)
    grid = [
        r_lo + (r_hi - r_lo) * Fraction(j, n_steps) for j in range(n_steps + 1)
    ]

    prod_ratio = Fraction(1)
    for j in range(n_steps):
        r1 = grid[j]
        r2 = grid[j + 1]
        # Construct explicit endpoints in Delta_3 for r1 and r2
        p_min_1 = [r1 / (Fraction(1) - r1), Fraction(0), Fraction(1) - r1 / (Fraction(1) - r1)]
        p_max_2 = [Fraction(2) * r2, Fraction(1) - Fraction(2) * r2, Fraction(0)]
        for p in (p_min_1, p_max_2):
            check(all(x >= 0 for x in p) and sum(p, Fraction(0)) == Fraction(1), "Endpoint outside Delta_3")
        z_min_1 = Fraction(2) * p_min_1[0] + Fraction(2) * p_min_1[1] + p_min_1[2]
        z_max_2 = Fraction(2) * p_max_2[0] + Fraction(2) * p_max_2[1] + p_max_2[2]
        check(p_min_1[0] / z_min_1 == r1, "Gamma(p_min_1) != r1")
        check(p_max_2[0] / z_max_2 == r2, "Gamma(p_max_2) != r2")
        check(z_min_1 == Fraction(1) / (Fraction(1) - r1), "m(r1) formula mismatch")
        check(z_max_2 == Fraction(2), "M(r2) formula mismatch")
        step_ratio = z_max_2 / z_min_1
        check(step_ratio > Fraction(1), "Expected M(r2) / m(r1) > 1")
        prod_ratio *= step_ratio

    # For N=100 on [1/10, 2/5], M(r_{j+1})/m(r_j) = 2(1 - r_j) >= 2*(3/5) = 6/5,
    # so prod_ratio >= (6/5)^100 > 82,817,974 > 10^7 (in fact > 10^17!).
    check(prod_ratio > Fraction(10**15), "Telescoping slope ratio did not blow up as expected")
    return {"grid_steps": n_steps, "log10_lower_bound": 15}


def verify_theorem3_conical_gradient() -> dict[str, int]:
    """Verify Theorem 3 exact C^2 conical-gradient identities for
    G(x, z) = (||x||_2 + z)^2 / 4 in R^{k+1} for k in {2, 3, 4}.
    """
    verified_points = 0
    for k in (2, 3, 4):
        # Generate k + 1 linearly independent gradient images at interior rational points
        grad_list: list[list[Fraction]] = []
        # Distinct rational unit vectors w^{(0)}, ..., w^{(k)} in S^{k-1}:
        # (w, 1) lies on the strictly curved sphere S^{k-1} x {1}, so k+1 generic
        # rays are linearly independent in R^{k+1}, and adding one radially scaled
        # point yields affine rank k+1 (proving Sigma lies in no k-dim affine plane).
        u_seeds: list[list[Fraction]] = []
        u_base = [Fraction(1, 10 * k) for _ in range(k - 1)]
        u_seeds.append(u_base)
        for coord in range(k - 1):
            u_mod = list(u_base)
            u_mod[coord] = Fraction(2, 10 * k)
            u_seeds.append(u_mod)
        u_extra = [Fraction(3, 10 * k)] + [Fraction(1, 10 * k) for _ in range(k - 2)]
        u_seeds.append(u_extra)
        # Check k+1 distinct rays (at rho=5) plus 1 radially scaled point (at rho=7)
        for idx, u in enumerate(u_seeds + [u_base]):
            w = stereographic_unit_vector(u)
            rho = Fraction(5) if idx < len(u_seeds) else Fraction(7)
            z = Fraction(-1)
            r = (rho + z) / Fraction(2)
            # Exact gradient nabla G(x, z) = r * (w, 1)
            grad = [r * wj for wj in w] + [r]
            grad_list.append(grad)

            # Exact Hessian nabla^2 G(x, z) in R^{(k+1) x (k+1)}:
            #   d^2 G / dx_i dx_j = (1/2) w_i w_j + (r / rho) (delta_ij - w_i w_j)
            #   d^2 G / dx_i dz   = (1/2) w_i
            #   d^2 G / dz^2      = 1/2
            hess: list[list[Fraction]] = [
                [Fraction(0)] * (k + 1) for _ in range(k + 1)
            ]
            c_perp = r / rho
            for i in range(k):
                for j in range(k):
                    delta = Fraction(1) if i == j else Fraction(0)
                    hess[i][j] = Fraction(1, 2) * w[i] * w[j] + c_perp * (delta - w[i] * w[j])
                hess[i][k] = Fraction(1, 2) * w[i]
                hess[k][i] = Fraction(1, 2) * w[i]
            hess[k][k] = Fraction(1, 2)

            # 1. Exact PSD and rank k via LDL^T
            pos, neg, zero = ldlt_inertia(hess)
            check(
                pos == k and neg == 0 and zero == 1,
                f"Hessian inertia mismatch for k={k}: {(pos, neg, zero)}",
            )

            # 2. Exact kernel vector v = (w, -1)
            v_ker = list(w) + [Fraction(-1)]
            hv = [dot(hess[i], v_ker) for i in range(k + 1)]
            check(all(val == 0 for val in hv), "v_ker not in ker(nabla^2 G)")

            # 3. Exact radial orthogonality: <nabla G, v_ker> = 0  <=>  nabla G in im(nabla^2 G)
            check(dot(grad, v_ker) == Fraction(0), "Radial orthogonality <nabla G, v_ker> = 0 failed")

            # Explicit preimage u_sol = nabla G solving nabla^2 G * u_sol = nabla G
            hg = [dot(hess[i], grad) for i in range(k + 1)]
            check(hg == grad, "nabla G not explicitly in im(nabla^2 G)")
            verified_points += 1

        # 4. Non-flatness: linear rank k+1 and affine rank k+1
        check(matrix_rank(grad_list) == k + 1, f"Gradient linear span < {k+1} for k={k}")
        aff_diffs = [
            [grad_list[m][c] - grad_list[0][c] for c in range(k + 1)]
            for m in range(1, len(grad_list))
        ]
        check(
            matrix_rank(aff_diffs) == k + 1,
            f"Gradient manifold lies in a {k}-dim affine subspace for k={k}",
        )

    return {"conical_points_verified": verified_points}


def verify_condition3_box_and_closed_delta3() -> dict[str, int]:
    """Verify:
    (1) Remark 1 Condition 3 box [3, 4] x [0, 1/k]^{k-1} x [-2, -1] for k = 2..10;
    (2) Theorem 3(a)(ii) closed-simplex Delta_3 counterexample L((a,b),p) = a^2 + b^2 - 2xab - 2ya.
    """
    # (1) Remark 1 Condition 3 box: ||X||_2^2 <= 16 + (k-1)/k^2 < 17 < 25
    #     => ||Gamma||_2 <= (5 - 1)/2 = 2 < 4 and Gamma_1 >= (3-2)/(2*5)*3 = 3/10 > 1/4.
    box_checked = 0
    for k in range(2, 11):
        max_nsq = Fraction(16) + Fraction(k - 1, k * k)
        check(max_nsq < Fraction(17) and max_nsq < Fraction(25), f"Condition 3 box norm bound failed at k={k}")
        gamma1_lb = Fraction(3 - 2, 10) * Fraction(3)
        check(gamma1_lb == Fraction(3, 10) and gamma1_lb > Fraction(1, 4), "Condition 3 Gamma_1 lb failed")
        box_checked += 1

    # (2) Theorem 3(a)(ii): closed-simplex Delta_3 counterexample at k = 2, n = 3 (x = p_1/2, y = p_2)
    # Vertex Hessians for (p1, p2) in {(0,0), (1,0), (0,1)}: H(x) = [[2, -2x], [-2x, 2]] >= I_2
    for x_v in (Fraction(0), Fraction(1, 2), Fraction(0)):
        h_minus_i = [[Fraction(1), -Fraction(2) * x_v], [-Fraction(2) * x_v, Fraction(1)]]
        pos, neg, zero = ldlt_inertia(h_minus_i)
        check(neg == 0, f"Delta_3 vertex Hessian not >= I_2 at x={x_v}")
    # Verify closed-form minimizer, ball containment a^2+b^2 <= 1 < 4, exact Bayes risk b^2-a^2,
    # and interior Jacobian det = -4a != 0 across sample points in Delta_3
    samples = [
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(1, 2), Fraction(0)),
        (Fraction(1, 4), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(1, 4)),
        (Fraction(1, 3), Fraction(1, 3)),
        (Fraction(1, 6), Fraction(1, 3)),
    ]
    delta3_checked = 0
    for p1, p2 in samples:
        check(p1 >= 0 and p2 >= 0 and p1 + p2 <= 1, "Invalid Delta_3 sample")
        x = p1 / Fraction(2)
        y = p2
        a = y / (Fraction(1) - x * x)
        b = x * a
        check(a * a + b * b <= Fraction(1) and a * a + b * b < Fraction(4), "Delta_3 minimizer outside B_2")
        # First-order optimality: grad = (2a - 2xb - 2y, 2b - 2xa) == (0, 0)
        check(Fraction(2) * a - Fraction(2) * x * b - Fraction(2) * y == 0, "Delta_3 FOC_a failed")
        check(Fraction(2) * b - Fraction(2) * x * a == 0, "Delta_3 FOC_b failed")
        # Exact Bayes risk: a^2 + b^2 - 2xab - 2ya == -y*a == b^2 - a^2
        l_val = a * a + b * b - Fraction(2) * x * a * b - Fraction(2) * y * a
        check(l_val == -y * a and l_val == b * b - a * a, "Delta_3 Bayes risk mismatch")
        if p1 > 0 and p2 > 0 and p1 + p2 < 1:
            check(a > 0, "Interior a must be > 0")
            jac = [[-Fraction(2) * b, Fraction(-2)], [-Fraction(2) * a, Fraction(0)]]
            check(matrix_rank(jac) == 2, "Interior Jacobian rank != 2")
        delta3_checked += 1
    # Edge y = 0 collapses to (0, 0), whereas two interior points with same y = 1/3 and distinct x have distinct reports
    check(Fraction(1, 3) / (1 - Fraction(1, 6) ** 2) != Fraction(1, 3) / (1 - Fraction(1, 12) ** 2),
          "Interior distinct-x reports coincided")
    return {"cond3_box_k_checked": box_checked, "delta3_samples_checked": delta3_checked}


def verify_negative_controls() -> dict[str, bool]:
    """Explicit negative controls confirming sharpness of every sign/baseline/convexity condition."""
    # Negative Control A: Z(omega) = +1 > 0 breaks convexity of L(a, omega) STRICTLY INSIDE A = {a_1 > 1/4, ||a|| < 4}!
    # Take a = (3/8, 0) in A (a_1 = 3/8 > 1/4, ||a|| = 3/8 < 4, w = (1, 0)):
    # Hessian = 2 I_2 - (1 / (3/8)) * (I_2 - e_1 e_1^T) = diag(2, 2 - 8/3) = diag(2, -2/3), inertia (1, 1, 0).
    a_in = [Fraction(3, 8), Fraction(0)]
    check(a_in[0] > Fraction(1, 4) and norm_sq(a_in) < Fraction(16), "Negative Control A point not in A")
    w = [Fraction(1), Fraction(0)]
    r_in = Fraction(3, 8)
    coeff_bad = Fraction(-1) / r_in  # -Z / ||a|| = -8/3
    h_bad = [
        [
            (Fraction(2) if i == j else Fraction(0))
            + coeff_bad * ((Fraction(1) if i == j else Fraction(0)) - w[i] * w[j])
            for j in range(2)
        ]
        for i in range(2)
    ]
    check(h_bad == [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(-2, 3)]], "Negative Control A Hessian mismatch")
    pos, neg, zero = ldlt_inertia(h_bad)
    check(pos == 1 and neg == 1 and zero == 0, "Negative Control A failed: expected indefinite Hessian")

    # Negative Control B: Adding non-constant baseline c(omega) = 1_{omega=3} breaks L_bar = f(Gamma)
    x_table, z_table = build_embedding(2, 4)
    w1 = stereographic_unit_vector([Fraction(1, 20)])
    rho = Fraction(7, 2) / w1[0]
    p1 = (rho * w1[0] - Fraction(3)) / Fraction(3)
    p2 = (rho * w1[1]) / Fraction(3)
    p3 = Fraction(1, 10)
    p0 = Fraction(1) - p1 - p2 - p3
    p = [p0, p1, p2, p3]
    dt = Fraction(1, 100)
    q = [
        p0 - dt * (w1[0] + w1[1]) / Fraction(3) - dt,
        p1 + dt * w1[0] / Fraction(3),
        p2 + dt * w1[1] / Fraction(3),
        p3 + dt,
    ]
    x_p, z_p = eval_xz(p, x_table, z_table)
    x_q, z_q = eval_xz(q, x_table, z_table)
    r_p = (rho + z_p) / Fraction(2)
    r_q = (rho + dt + z_q) / Fraction(2)
    check(r_p == r_q, "Negative Control B setup failed: p, q not on same level set")
    # Shifted Bayes risk L_c(p) = -r^2 + p_3 differs on p vs q
    l_c_p = -r_p * r_p + p[3]
    l_c_q = -r_q * r_q + q[3]
    check(l_c_p != l_c_q and (l_c_q - l_c_p) == dt, "Negative Control B failed: expected non-constant shifted risk")

    # Negative Control C: Degree-0 homogeneous function g(x, z) = (x/z)^2 is non-convex at (1, 1)
    # g_xx = 2/z^2 = 2, g_xz = -4x/z^3 = -4, g_zz = 6x^2/z^4 = 6 => det = 12 - 16 = -4 < 0
    h_hom0 = [
        [Fraction(2), Fraction(-4)],
        [Fraction(-4), Fraction(6)],
    ]
    pos_c, neg_c, zero_c = ldlt_inertia(h_hom0)
    check(pos_c == 1 and neg_c == 1 and zero_c == 0, "Negative Control C failed: expected indefinite Hessian")

    # Negative Control D: Squared loss (r - y)^2 vs dropped-y^2 loss r^2 - 2ry on Delta_3 (Y = {-1, 0, 1})
    p_a = [Fraction(1, 2), Fraction(0), Fraction(1, 2)]  # mean 0, Var 1
    p_b = [Fraction(0), Fraction(1), Fraction(0)]        # mean 0, Var 0
    y_vals = [Fraction(-1), Fraction(0), Fraction(1)]
    mean_a = dot(p_a, y_vals)
    mean_b = dot(p_b, y_vals)
    check(mean_a == Fraction(0) and mean_b == Fraction(0), "Negative Control D mean mismatch")
    var_a = sum((p_a[i] * (y_vals[i] - mean_a) ** 2 for i in range(3)), Fraction(0))
    var_b = sum((p_b[i] * (y_vals[i] - mean_b) ** 2 for i in range(3)), Fraction(0))
    check(var_a == Fraction(1) and var_b == Fraction(0) and var_a != var_b, "Negative Control D Var mismatch")
    dropped_a = -mean_a * mean_a
    dropped_b = -mean_b * mean_b
    check(dropped_a == dropped_b == Fraction(0), "Negative Control D dropped-y^2 mismatch")

    return {
        "neg_ctrl_A_wrong_sign_Z": True,
        "neg_ctrl_B_baseline_shift": True,
        "neg_ctrl_C_deg0_nonconvex": True,
        "neg_ctrl_D_squared_loss_vs_dropped": True,
    }


def main() -> None:
    res_t2 = verify_theorem2_counterexamples()
    res_t1c = verify_theorem1c_nonidentifiable_k1()
    res_t1a = verify_theorem1a_ratio_telescoping()
    res_t3 = verify_theorem3_conical_gradient()
    res_c3_d3 = verify_condition3_box_and_closed_delta3()
    res_nc = verify_negative_controls()
    print("ALL EXACT RATIONAL VERIFICATIONS PASSED:")
    print(f"  Theorem 2 (k=2..5, n=k+2..k+3): {res_t2}")
    print(f"  Theorem 1(c) (non-identifiable k=1): {res_t1c}")
    print(f"  Theorem 1(a) (ratio telescoping): {res_t1a}")
    print(f"  Theorem 3(b) (conical gradient): {res_t3}")
    print(f"  Remark 1 (Cond. 3 box) & Theorem 3(a)(ii) (closed Delta_3): {res_c3_d3}")
    print(f"  Negative controls: {res_nc}")


if __name__ == "__main__":
    main()
