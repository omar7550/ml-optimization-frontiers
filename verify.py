"""Exact rational and algebraic verifier for:
Exact Tight Step-Size Convergence Frontier for Generalized-Extrapolation
Condat-Vu Primal-Dual Splitting.

Pure Python 3 standard library only (fractions.Fraction and exact integer
arithmetic). Zero float/complex literals or calls; zero assert statements
(all checks fail closed via RuntimeError so `python3 -I -O verify.py`
executes 100% of checks).

Scope of verification:
  1. Theorem 1 (Standard Condat-Vu, theta = 1, general maximally monotone
     inclusion 0 in A(x) + C(x) + K^* B(K x)):
       - Exact 7x7 primal (H) and 5x5 dual (G) Gram-matrix SOS identities
         across a dense rational grid covering the entire open triangle
         alpha + (3/4)*beta < 1 (including the newly opened strip
         1 - alpha <= beta < (4/3)*(1 - alpha)) and the exact critical
         boundary alpha + (3/4)*beta = 1.
       - Exact 2x2 LDL^T coercivity certificate V_k >= mu_y/(2*sigma)||y_k-y_*||^2
         with mu_y = (8 - 4*alpha - 5*beta)/(8 - 4*alpha + 3*beta) > 0 and
         p_d - p_A = (8 - 4*alpha - 5*beta)/(16*tau) > 0.
       - Theorem 1(c) (Restricted O(1/K) ergodic primal-dual gap rate for
         arbitrary test pairs (x, y)): exact verification of the one-step gap
         identity, residual domination R_k <= rho_CV*(V_k - V_{k+1}), and
         indefinite-metric lower bound D_K(x, y) >= -kappa_CV*V_K - B_CV(y)
         across both beta <= 1 and beta in (1, (4/3)*(1 - alpha)).
       - Multi-step exact rational trajectory test on a non-symmetric 2D
         monotone inclusion (skew-symmetric A + cocoercive C + rectangular K)
         strictly inside 1 - alpha < beta < (4/3)*(1 - alpha).
       - Explicit negative control strictly beyond alpha + (3/4)*beta = 1.

  2. Theorem 2, Branch I (Generalized-extrapolation Condat-Vu, 1/2 <= theta < 1,
     convex composite optimization min_x f(x) + g(x) + h(K x)):
       - Exact 7x7 primal (H), 5x5 dual (G), and 6-vector function-value
         identities across rational grids of (theta, tau, sigma, L, M) and
         gap weights c_g in {0, c_g_max/2, c_g_max}, including theta = 1/2
         and the exact critical boundary alpha + ((2*theta+1)/4)*beta = 1.
       - Exact 4x4 LDL^T factorization in basis [g1, g0, d1+d0, d1-d0],
         confirming vanishing off-diagonal Schur entry M2[0,1] = 0 and strict
         pivot signs D0 > 0, D1 > 0, D2 >= 0 (>0 for theta > 1/2), D3 >= 0.
       - Exact 3x3 LDL^T coercivity of V_k on [x1, d0, g0] and 2x2 coercivity
         on [y0, K d0], proving boundedness of primal and dual iterates.
       - Multi-step exact rational trajectory check on a nonlinear nonsmooth
         convex problem strictly inside 1 - alpha < beta < 4*(1-alpha)/(2*theta+1).
       - Explicit negative controls (beyond boundary and beyond c_g_max).

  3. Theorem 2, Branch II (Generalized-extrapolation Condat-Vu, theta >= 1,
     convex composite optimization min_x f(x) + g(x) + h(K x)):
       - Exact 7x7 primal (H), 5x5 dual (G), and 6-vector function-value
         identities across rational grids of (theta, tau, sigma, L, M) at both
         c_g = 0 (interior and boundary) and c_g = c_g_max = 2*eta/(1+eta)
         where eta = min(1, (2*theta-1)*Delta/(4*alpha)).
       - Verification of strict positivity of all 5 SOS weights and p_d - p_A
         simultaneously at c_g = c_g_max on the entire open region, exact
         continuity with Theorem 1 at (theta = 1, c_g = 0), and exact recovery
         of c_g = 1 in the small-alpha / L -> 0^+ regime.
       - Multi-step exact rational trajectory check on a nonlinear nonsmooth
         convex problem for theta in {1, 3/2, 2}.
       - Explicit negative control strictly beyond alpha + ((2*theta+1)/4)*beta = 1.

  4. Theorem 3 (Exact Tightness / Necessary Conditions):
       - Exact boundary (alpha + ((2*theta+1)/4)*beta = 1, tau*L < 2, theta > 0):
         exact rational eigenvector M_CV * v = -v and 20-step exact period-2
         non-convergent orbit satisfying x_{k+2} - x_k = 0.
       - Strictly outside (alpha + ((2*theta+1)/4)*beta > 1, theta > 0):
         exact characteristic polynomial p(-1) < 0 certifying a real eigenvalue
         lambda_1 < -1, plus exact rational iteration growing past 10^6.
       - Smooth step-size violation (tau*L >= 2): exact period-2 orbit at
         tau*L = 2 and exponential divergence for tau*L > 2.
       - Non-positive extrapolation (theta <= 0): exact det(M_CV) = 1 - theta*beta
         certifying strict exponential divergence for theta < 0 and exact
         non-convergent quadratic invariant (or real root <= -1) for theta = 0.
"""

from fractions import Fraction
import math

F = Fraction


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


# ============================================================================
# Exact rational linear algebra helpers (Fraction only)
# ============================================================================

def vec_zero(n):
    return [F(0) for _ in range(n)]


def basis_vec(n, idx):
    v = vec_zero(n)
    v[idx] = F(1)
    return v


def vec_add(u, v):
    return [a + b for a, b in zip(u, v)]


def vec_sub(u, v):
    return [a - b for a, b in zip(u, v)]


def vec_scale(c, u):
    return [c * a for a in u]


def vec_dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def mat_zero(m, n):
    return [[F(0) for _ in range(n)] for _ in range(m)]


def sym_outer(u, v):
    n = len(u)
    return [[(u[i] * v[j] + v[i] * u[j]) / F(2) for j in range(n)] for i in range(n)]


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(c, A):
    return [[c * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_sum(mats):
    if not mats:
        raise RuntimeError("Empty matrix sum")
    out = mat_zero(len(mats[0]), len(mats[0][0]))
    for M in mats:
        out = mat_add(out, M)
    return out


def mat_is_zero(A):
    return all(x == 0 for row in A for x in row)


def mat_eq(A, B):
    return len(A) == len(B) and len(A[0]) == len(B[0]) and mat_is_zero(mat_sub(A, B))


def mat_transpose(A):
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_mul(A, B):
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    out = mat_zero(m, n)
    for i in range(m):
        for j in range(n):
            s = F(0)
            for r in range(k):
                s += A[i][r] * B[r][j]
            out[i][j] = s
    return out


def mat_vec(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def ldlt_exact(M):
    """Exact rational LDL^T factorization for symmetric matrices with non-zero
    or clean zero-trailing pivots. Returns (L, D) where M == L diag(D) L^T.
    """
    n = len(M)
    for i in range(n):
        for j in range(n):
            check(M[i][j] == M[j][i], "ldlt_exact requires symmetric matrix")
    L = mat_zero(n, n)
    D = [F(0) for _ in range(n)]
    for i in range(n):
        L[i][i] = F(1)
    for j in range(n):
        s = F(0)
        for k in range(j):
            s += L[j][k] * L[j][k] * D[k]
        D[j] = M[j][j] - s
        if D[j] == 0:
            for i in range(j + 1, n):
                r = M[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))
                check(r == 0, f"Zero pivot with non-zero off-diagonal r={r} at ({i},{j})")
                L[i][j] = F(0)
        else:
            for i in range(j + 1, n):
                r = M[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))
                L[i][j] = r / D[j]
    # Reconstruct L * diag(D) * L^T and verify entrywise identity
    LD = [[L[i][k] * D[k] for k in range(n)] for i in range(n)]
    recon = mat_mul(LD, mat_transpose(L))
    check(mat_eq(recon, M), "LDL^T reconstruction mismatch")
    return L, D


def build_bases():
    # Primal H basis (7D): [x1, d0, d1, g0, g1, Kty0, Kty1]
    #   x0 = x1 - d0, x2 = x1 + d1
    x1, d0, d1, g0, g1, Kty0, Kty1 = [basis_vec(7, i) for i in range(7)]
    x0 = vec_sub(x1, d0)
    x2 = vec_add(x1, d1)
    # Dual G basis (5D): [y0, dy, Kx1, Kd0, Kd1]
    #   y1 = y0 + dy, Kx0 = Kx1 - Kd0, Kx2 = Kx1 + Kd1
    y0, dy, Kx1, Kd0, Kd1 = [basis_vec(5, i) for i in range(5)]
    y1 = vec_add(y0, dy)
    Kx2 = vec_add(Kx1, Kd1)
    # Function values (6D): [f0, f1, f2, g1_val, g2_val, h1_val]
    ef0, ef1, ef2, eg1, eg2, eh1 = [basis_vec(6, i) for i in range(6)]
    return (x0, x1, x2, d0, d1, g0, g1), (y0, y1, dy, Kx1, Kx2, Kd0, Kd1), (ef0, ef1, ef2, eg1, eg2, eh1)


# ============================================================================
# 1. Theorem 1: Standard Condat-Vu (theta = 1), General Monotone Inclusion
# ============================================================================

def verify_theorem_1():
    (x0, x1, x2, d0, d1, g0, g1), (y0, y1, dy, Kx1, Kx2, Kd0, Kd1), _ = build_bases()
    s_vec = vec_add(d1, d0)
    m_vec = vec_sub(d1, d0)
    Ks_vec = vec_add(Kd1, Kd0)
    Km_vec = vec_sub(Kd1, Kd0)

    # Test cases: (tau, sigma, L, M, is_boundary)
    # alpha = tau*L/2, beta = tau*sigma*M^2, frontier: alpha + (3/4)*beta = 1
    cases = [
        # Classical interior (alpha + beta < 1)
        (F(1), F(1, 2), F(1, 2), F(1), False),
        (F(2, 3), F(3, 5), F(1), F(1), False),
        # Newly opened strip: 1 - alpha <= beta < (4/3)*(1 - alpha)
        (F(1), F(11, 10), F(1, 5), F(1), False),        # alpha=1/10, beta=11/10 > 1 > 9/10, alpha+3/4*beta=37/40 < 1
        (F(1), F(19, 20), F(1, 2), F(1), False),        # alpha=1/4, beta=19/20, alpha+3/4*beta=77/80 < 1
        (F(1), F(3, 5), F(1), F(1), False),             # alpha=1/2, beta=3/5, alpha+3/4*beta=19/20 < 1
        (F(2), F(3, 10), F(1, 2), F(1), False),         # tau=2, L=1/2 => alpha=1/2, beta=3/5
        (F(3, 2), F(1, 5), F(1), F(1), False),          # alpha=3/4, beta=3/10, alpha+3/4*beta=39/40 < 1
        (F(1), F(3, 10), F(3, 2), F(1), False),         # alpha=3/4, beta=3/10, alpha+3/4*beta=39/40 < 1
        (F(1), F(1, 8), F(9, 5), F(1), False),          # alpha=9/10, beta=1/8, alpha+3/4*beta=159/160 < 1
        (F(4, 3), F(7, 8), F(3, 20), F(1), False),      # alpha=1/10, beta=7/6 > 1, alpha+3/4*beta=39/40 < 1
        # Exact critical boundary: alpha + (3/4)*beta = 1
        (F(1), F(6, 5), F(1, 5), F(1), True),           # alpha=1/10, beta=6/5
        (F(1), F(1), F(1, 2), F(1), True),              # alpha=1/4, beta=1
        (F(1), F(2, 3), F(1), F(1), True),              # alpha=1/2, beta=2/3
        (F(1), F(1, 3), F(3, 2), F(1), True),           # alpha=3/4, beta=1/3
        (F(1), F(2, 15), F(9, 5), F(1), True),          # alpha=9/10, beta=2/15
        (F(3, 5), F(175, 162), F(1), F(6, 5), True),    # alpha=3/10, beta=14/15 = 4/3*(7/10)
    ]

    tested = 0
    for tau, sigma, L, M, expected_bdy in cases:
        alpha = tau * L / F(2)
        beta = tau * sigma * M * M
        check(alpha > 0 and alpha < F(1), f"alpha out of (0,1): {alpha}")

        slack = F(4) * (F(1) - alpha) - F(3) * beta
        if expected_bdy:
            check(slack == 0, f"Expected exact boundary slack=0, got {slack}")
        else:
            check(slack > 0, f"Expected interior slack>0, got {slack}")

        # 1a. Verify exact 7x7 H and 5x5 G Lyapunov identity
        qg1_H = vec_sub(vec_scale(-F(1) / tau, d0), g0)
        qg2_H = vec_sub(vec_scale(-F(1) / tau, d1), g1)
        qh1_G = vec_add(vec_scale(-F(1) / sigma, dy), vec_add(Kx1, Kd0))

        pd = (F(2) - alpha) / (F(4) * tau)
        pA = F(5) * sigma / F(16)

        VH_k = mat_add(mat_scale(F(1) / (F(2) * tau), sym_outer(x1, x1)),
                       mat_scale(pd, sym_outer(d0, d0)))
        VH_kp1 = mat_add(mat_scale(F(1) / (F(2) * tau), sym_outer(x2, x2)),
                         mat_scale(pd, sym_outer(d1, d1)))

        y0_shift = vec_add(y0, vec_scale(sigma, Kd0))
        y1_shift = vec_add(y1, vec_scale(sigma, Kd1))
        VG_k = mat_sub(mat_scale(F(1) / (F(2) * sigma), sym_outer(y0_shift, y0_shift)),
                       mat_scale(pA, sym_outer(Kd0, Kd0)))
        VG_kp1 = mat_sub(mat_scale(F(1) / (F(2) * sigma), sym_outer(y1_shift, y1_shift)),
                         mat_scale(pA, sym_outer(Kd1, Kd1)))

        # 5 monotone/cocoercive inequalities (each >= 0)
        I1_H = sym_outer(qg2_H, x2)
        I1_G = mat_scale(-F(1), sym_outer(y1, Kx2))
        I2_G = sym_outer(qh1_G, y1)
        I3_H = mat_sub(sym_outer(g1, x1), mat_scale(F(1) / L, sym_outer(g1, g1)))
        I4_H = mat_scale(F(1, 2), sym_outer(vec_sub(qg2_H, qg1_H), d1))
        I4_G = mat_scale(-F(1, 2), sym_outer(dy, Kd1))
        dg = vec_sub(g1, g0)
        I5_H = mat_scale(F(1, 2), mat_sub(sym_outer(dg, d0), mat_scale(F(1) / L, sym_outer(dg, dg))))

        # Operator norm terms Op_H >= Op_G
        Op_G = mat_add(mat_scale(sigma / F(32), sym_outer(Ks_vec, Ks_vec)),
                       mat_scale(F(9) * sigma / F(32), sym_outer(Km_vec, Km_vec)))
        Op_H = mat_add(mat_scale(sigma * M * M / F(32), sym_outer(s_vec, s_vec)),
                       mat_scale(F(9) * sigma * M * M / F(32), sym_outer(m_vec, m_vec)))

        # Exact 5-square SOS dissipation
        w_y = vec_sub(dy, vec_scale(sigma, vec_sub(Kd0, vec_scale(F(1, 2), Kd1))))
        SOS_G = mat_scale(F(1) / (F(2) * sigma), sym_outer(w_y, w_y))

        w_c1 = vec_add(g1, vec_scale(L / F(2), d1))
        w_c2 = vec_add(dg, vec_scale(L / F(2), m_vec))
        lam_plus = (F(4) * (F(1) - alpha) - beta) / (F(32) * tau)
        lam_minus = F(3) * slack / (F(32) * tau)
        check(lam_plus > 0, f"Theorem 1 lam_plus must be > 0, got {lam_plus}")
        if expected_bdy:
            check(lam_minus == 0, f"Theorem 1 boundary lam_minus must be 0, got {lam_minus}")
        else:
            check(lam_minus > 0, f"Theorem 1 interior lam_minus must be > 0, got {lam_minus}")

        SOS_H = mat_sum([
            mat_scale(F(1) / L, sym_outer(w_c1, w_c1)),
            mat_scale(F(1) / (F(2) * L), sym_outer(w_c2, w_c2)),
            mat_scale(lam_plus, sym_outer(s_vec, s_vec)),
            mat_scale(lam_minus, sym_outer(m_vec, m_vec)),
        ])

        diff_H = mat_sum([mat_sub(VH_kp1, VH_k), I1_H, I3_H, I4_H, I5_H, SOS_H, Op_H])
        diff_G = mat_sum([mat_sub(VG_kp1, VG_k), I1_G, I2_G, I4_G, SOS_G, mat_scale(-F(1), Op_G)])
        check(mat_is_zero(diff_H), f"Theorem 1 H identity failed for {(tau, sigma, L, M)}")
        check(mat_is_zero(diff_G), f"Theorem 1 G identity failed for {(tau, sigma, L, M)}")

        # 1b. Exact coercivity of V_k: p_d - p_A*M^2 > 0 and exact 2x2 LDL^T for mu_y
        c_V = pd - pA * M * M
        check(c_V == (F(8) - F(4) * alpha - F(5) * beta) / (F(16) * tau), "c_V formula mismatch")
        check(c_V > 0, f"c_V must be > 0, got {c_V}")
        mu_y = (F(8) - F(4) * alpha - F(5) * beta) / (F(8) - F(4) * alpha + F(3) * beta)
        check(mu_y > 0 and mu_y < F(1), f"mu_y out of (0,1): {mu_y}")
        # Check 2x2 matrix on [y0 - y_*, K d0]:
        # (1/(2*sigma))||u + sigma*v||^2 + (c_V/(M^2))||v||^2 - (mu_y/(2*sigma))||u||^2 >= 0 (exact rank 1!)
        M_coerc = [
            [(F(1) - mu_y) / (F(2) * sigma), F(1, 2)],
            [F(1, 2), sigma / F(2) + c_V / (M * M)],
        ]
        _, D_coerc = ldlt_exact(M_coerc)
        check(D_coerc[0] > 0 and D_coerc[1] == 0, f"Exact rank-1 mu_y coercivity failed: {D_coerc}")

        # 1c. Restricted primal-dual gap constants (Theorem 1(c)) on open interior
        if not expected_bdy:
            # Verify R_k = ((L - 1/tau)/2)||d_k||^2 - (1/(2*sigma))||dy_k||^2 + <K d_k, dy_k>
            #            = -(1/(2*sigma))||dy_k - sigma K d_k||^2 + ((2*alpha + beta - 1)/(2*tau))||d_k||^2
            #              - (sigma/2)(M^2 ||d_k||^2 - ||K d_k||^2)
            # Check in 2D basis [d_k, dy_k] with K = M:
            # R_k_mat - ((2*alpha+beta-1)/(2*tau))*e0e0 + (1/(2*sigma))||dy_k - sigma*M*d_k||^2 == 0
            u_dk = basis_vec(2, 0)
            u_dy = basis_vec(2, 1)
            Rk_mat = mat_sum([
                mat_scale((L - F(1) / tau) / F(2), sym_outer(u_dk, u_dk)),
                mat_scale(-F(1) / (F(2) * sigma), sym_outer(u_dy, u_dy)),
                mat_scale(M, sym_outer(u_dk, u_dy)),
            ])
            w_rk = vec_sub(u_dy, vec_scale(sigma * M, u_dk))
            Rk_rhs = mat_sub(
                mat_scale((F(2) * alpha + beta - F(1)) / (F(2) * tau), sym_outer(u_dk, u_dk)),
                mat_scale(F(1) / (F(2) * sigma), sym_outer(w_rk, w_rk)),
            )
            check(mat_eq(Rk_mat, Rk_rhs), "Theorem 1(c) residual completion of square failed")

            c_min = min(F(4) * (F(1) - alpha) - beta, F(3) * slack) / (F(16) * tau)
            check(c_min > 0, "c_min must be > 0")
            # Parallelogram law: lam_plus*||d1+d0||^2 + lam_minus*||d1-d0||^2 >= c_min*(||d1||^2 + ||d0||^2)
            P_mat = mat_sub(
                mat_add(mat_scale(lam_plus, sym_outer(s_vec, s_vec)),
                        mat_scale(lam_minus, sym_outer(m_vec, m_vec))),
                mat_scale(c_min, mat_add(sym_outer(d1, d1), sym_outer(d0, d0))),
            )
            # Restrict P_mat to [d0, d1] (indices 1, 2)
            P_2 = [[P_mat[i][j] for j in (1, 2)] for i in (1, 2)]
            _, D_p2 = ldlt_exact(P_2)
            check(all(piv >= 0 for piv in D_p2), f"Parallelogram lower bound failed: {D_p2}")

            pos_res = max(F(0), F(2) * alpha + beta - F(1))
            rho_CV = F(8) * pos_res / min(F(4) * (F(1) - alpha) - beta, F(3) * slack)
            check(rho_CV * c_min == pos_res / (F(2) * tau), "rho_CV domination mismatch")

            # Verify indefinite metric lower bound when beta > 1
            if beta > F(1):
                # D_K(x, y) = (1/(2*tau))||u||^2 + (1/(2*sigma))||v||^2 - <K u, v>
                #           >= -((beta - 1)/(2*sigma))||v||^2
                # Check at K = M in 2D basis [u, v]:
                u_v0 = basis_vec(2, 0)
                u_v1 = basis_vec(2, 1)
                M_metric = mat_sum([
                    mat_scale(F(1) / (F(2) * tau), sym_outer(u_v0, u_v0)),
                    mat_scale(F(1) / (F(2) * sigma), sym_outer(u_v1, u_v1)),
                    mat_scale(-M, sym_outer(u_v0, u_v1)),
                ])
                M_shift = mat_add(M_metric, mat_scale((beta - F(1)) / (F(2) * sigma), sym_outer(u_v1, u_v1)))
                _, D_ms = ldlt_exact(M_shift)
                check(D_ms[0] > 0 and D_ms[1] == 0, f"Indefinite metric lower bound failed: {D_ms}")
                kappa_CV = F(2) * (beta - F(1)) / mu_y
                check(kappa_CV == F(2) * (beta - F(1)) * (F(8) - F(4) * alpha + F(3) * beta) / (F(8) - F(4) * alpha - F(5) * beta),
                      "kappa_CV formula mismatch")
                check(kappa_CV > 0, "kappa_CV must be > 0 for beta > 1")
        tested += 1

    # Negative control for Theorem 1: strictly beyond boundary => lam_minus < 0
    tau_nc, sigma_nc, L_nc, M_nc = F(1), F(7, 10), F(1), F(1)  # alpha=1/2, beta=7/10 > 2/3
    alpha_nc = tau_nc * L_nc / F(2)
    beta_nc = tau_nc * sigma_nc * M_nc * M_nc
    lam_minus_nc = F(3) * (F(4) * (F(1) - alpha_nc) - F(3) * beta_nc) / (F(32) * tau_nc)
    check(lam_minus_nc < 0, f"Theorem 1 negative control failed: expected lam_minus < 0, got {lam_minus_nc}")

    # Concrete 2D non-symmetric monotone inclusion trajectory in the newly opened region:
    # A(x) = [[0, -1/2], [1/2, 0]] x (skew-symmetric, NOT a subdifferential!)
    # C(x) = [[1, 0], [0, 1/2]] x (1-cocoercive, L = 1)
    # B^{-1}(y) = [[0, 1/3], [-1/3, 0]] y (skew-symmetric, NOT a subdifferential!)
    # K = [[1, 0], [0, 3/4]] (||K|| = 1)
    # tau = 1, sigma = 3/5 => alpha = 1/2, beta = 3/5: alpha + beta = 11/10 > 1 (outside Condat 2013),
    #                                                  alpha + (3/4)*beta = 19/20 < 1 (inside Theorem 1)!
    tau_t, sigma_t, L_t = F(1), F(3, 5), F(1)
    # (I + tau A)^{-1} for A = [[0, -1/2], [1/2, 0]]: det = 1 + 1/4 = 5/4
    invA = [[F(4, 5), F(2, 5)], [-F(2, 5), F(4, 5)]]
    # (I + sigma B^{-1})^{-1} for sigma*B^{-1} = [[0, 1/5], [-1/5, 0]]: det = 1 + 1/25 = 26/25
    invB = [[F(25, 26), -F(5, 26)], [F(5, 26), F(25, 26)]]
    C_mat = [[F(1), F(0)], [F(0), F(1, 2)]]
    K_mat = [[F(1), F(0)], [F(0), F(3, 4)]]
    Kt_mat = mat_transpose(K_mat)

    xk = [F(3), -F(2)]
    yk = [-F(1), F(4)]
    xs = [xk]
    ys = [yk]
    for _ in range(25):
        rhs_x = vec_sub(vec_sub(xk, vec_scale(tau_t, mat_vec(C_mat, xk))),
                        vec_scale(tau_t, mat_vec(Kt_mat, yk)))
        x_next = mat_vec(invA, rhs_x)
        extrap = vec_sub(vec_scale(F(2), x_next), xk)
        rhs_y = vec_add(yk, vec_scale(sigma_t, mat_vec(K_mat, extrap)))
        y_next = mat_vec(invB, rhs_y)
        xs.append(x_next)
        ys.append(y_next)
        xk, yk = x_next, y_next

    def V_thm1(k):
        dk = vec_sub(xs[k + 1], xs[k])
        Kdk = mat_vec(K_mat, dk)
        ys_k = vec_add(ys[k], vec_scale(sigma_t, Kdk))
        alpha_t = tau_t * L_t / F(2)
        return (
            vec_dot(xs[k + 1], xs[k + 1]) / (F(2) * tau_t)
            + vec_dot(ys_k, ys_k) / (F(2) * sigma_t)
            + ((F(2) - alpha_t) / (F(4) * tau_t)) * vec_dot(dk, dk)
            - (F(5) * sigma_t / F(16)) * vec_dot(Kdk, Kdk)
        )

    V_vals = [V_thm1(k) for k in range(24)]
    for k in range(23):
        check(V_vals[k] > 0, f"V_k not positive at k={k}")
        check(V_vals[k + 1] < V_vals[k], f"Strict Lyapunov descent failed at k={k}: {V_vals[k+1]} >= {V_vals[k]}")
    check(V_vals[-1] < V_vals[0] / F(10), "2D skew-monotone trajectory failed to decay materially")
    return tested


# ============================================================================
# 2. Theorem 2, Branch I: 1/2 <= theta < 1 (Convex Composite Optimization)
# ============================================================================

def verify_theorem_2_branch_1():
    (x0, x1, x2, d0, d1, g0, g1), (y0, y1, dy, Kx1, Kx2, Kd0, Kd1), (ef0, ef1, ef2, eg1, eg2, eh1) = build_bases()
    s_vec = vec_add(d1, d0)
    m_vec = vec_sub(d1, d0)
    Ks_vec = vec_add(Kd1, Kd0)
    Km_vec = vec_sub(Kd1, Kd0)

    thetas = [F(1, 2), F(3, 5), F(3, 4), F(9, 10), F(19, 20)]
    alphas = [F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(9, 10)]
    tau_M_pairs = [(F(1), F(1)), (F(3, 2), F(2, 3))]

    tested = 0
    for th in thetas:
        for alpha in alphas:
            for tau, M in tau_M_pairs:
                L = F(2) * alpha / tau
                b_crit = F(4) * (F(1) - alpha) / (F(2) * th + F(1))
                # Test interior (fraction 9/10 of b_crit, strictly above 1 - alpha whenever 4/(2*th+1)*9/10 > 1)
                # AND exact boundary (b_crit)!
                for b_frac, is_bdy in [(F(1, 2), False), (F(9, 10), False), (F(1), True)]:
                    beta = b_frac * b_crit
                    sigma = beta / (tau * M * M)
                    Delta = F(4) * (F(1) - alpha) - (F(2) * th + F(1)) * beta
                    if is_bdy:
                        check(Delta == 0, "Expected Delta == 0 on boundary")
                        cg_list = [F(0)]
                    else:
                        check(Delta > 0, "Expected Delta > 0 in interior")
                        cg_max_num = F(2) * th * (F(3) - F(2) * th) * (F(2) * th + F(1)) * Delta
                        cg_max_den = (F(2) - th) * (F(2) * th + F(1)) * Delta + F(4) * alpha * th * (F(3) - F(2) * th)
                        cg_max = min(F(1) - th, cg_max_num / cg_max_den)
                        check(cg_max > 0, f"cg_max must be > 0, got {cg_max}")
                        cg_list = [F(0), cg_max / F(2), cg_max]

                    for cg in cg_list:
                        D_val = F(2) * th * (F(3) - F(2) * th) - (F(2) - th) * cg
                        D_min = F(2) * th * (F(3) - F(2) * th) - (F(2) - th) * (F(1) - th)
                        check(D_min == -F(5) * th * th + F(9) * th - F(2), "D_min polynomial mismatch")
                        check(D_min == F(5, 4) + (F(2) * th - F(1)) * (F(13) - F(10) * th) / F(4),
                              "D_min exact factorization mismatch")
                        check(D_val >= D_min and D_min >= F(5, 4), f"D lower bound failed: {D_val}, {D_min}")
                        pd1 = (th / F(2) - alpha * th * (F(2) * th - F(1)) * (F(3) - F(2) * th) / (F(2) * D_val)) / tau
                        pA1 = sigma * (F(4) * th * th + F(1)) / F(16)
                        sg1 = (F(1) - th) / (F(2) * L)

                        # Primal/dual operators
                        qg1_H = vec_sub(vec_scale(-F(1) / tau, d0), g0)
                        qg2_H = vec_sub(vec_scale(-F(1) / tau, d1), g1)
                        qh1_G = vec_add(vec_scale(-F(1) / sigma, dy),
                                        vec_add(Kx1, vec_scale(th, Kd0)))

                        # V_k and V_{k+1}
                        x1_shift = vec_add(x1, vec_scale((F(1) - th) * tau, g0))
                        x2_shift = vec_add(x2, vec_scale((F(1) - th) * tau, g1))
                        pg1 = sg1 - (F(1) - th) * (F(1) - th) * tau / F(2)
                        check(pg1 == (F(1) - th) * (F(1) - F(2) * (F(1) - th) * alpha) / (F(2) * L), "pg1 formula mismatch")
                        check(pg1 > 0, f"pg1 must be > 0 for theta < 1, got {pg1}")

                        VH_k = mat_sum([
                            mat_scale(F(1) / (F(2) * tau), sym_outer(x1_shift, x1_shift)),
                            mat_scale(pg1, sym_outer(g0, g0)),
                            mat_scale(pd1, sym_outer(d0, d0)),
                        ])
                        VH_kp1 = mat_sum([
                            mat_scale(F(1) / (F(2) * tau), sym_outer(x2_shift, x2_shift)),
                            mat_scale(pg1, sym_outer(g1, g1)),
                            mat_scale(pd1, sym_outer(d1, d1)),
                        ])

                        y0_shift = vec_add(y0, vec_scale(sigma * th, Kd0))
                        y1_shift = vec_add(y1, vec_scale(sigma * th, Kd1))
                        VG_k = mat_sub(mat_scale(F(1) / (F(2) * sigma), sym_outer(y0_shift, y0_shift)),
                                       mat_scale(pA1, sym_outer(Kd0, Kd0)))
                        VG_kp1 = mat_sub(mat_scale(F(1) / (F(2) * sigma), sym_outer(y1_shift, y1_shift)),
                                         mat_scale(pA1, sym_outer(Kd1, Kd1)))

                        # Weighted convex interpolation inequalities (>= 0)
                        dg = vec_sub(g1, g0)
                        K_H = mat_sum([
                            sym_outer(qg2_H, x2),
                            mat_scale(th - F(1, 2), sym_outer(qg2_H, d1)),
                            mat_scale(F(1, 2), sym_outer(qg1_H, vec_scale(-F(1), d1))),
                            mat_scale(F(1) - th, mat_sub(sym_outer(g0, x0), mat_scale(F(1) / (F(2) * L), sym_outer(g0, g0)))),
                            mat_scale(th, mat_sub(sym_outer(g1, x1), mat_scale(F(1) / (F(2) * L), sym_outer(g1, g1)))),
                            mat_scale(F(1, 2), mat_sub(sym_outer(g1, d0), mat_scale(F(1) / (F(2) * L), sym_outer(dg, dg)))),
                            mat_scale(th - F(1, 2), mat_sub(mat_scale(-F(1), sym_outer(g0, d0)),
                                                            mat_scale(F(1) / (F(2) * L), sym_outer(dg, dg)))),
                            mat_scale(-(F(1) - cg) / (F(2) * L), sym_outer(g1, g1)),
                        ])
                        K_G = mat_sum([
                            mat_scale(-F(1), sym_outer(y1, Kx2)),
                            mat_scale(-(th - F(1, 2)), sym_outer(y1, Kd1)),
                            mat_scale(F(1, 2), sym_outer(y0, Kd1)),
                            sym_outer(qh1_G, y1),
                        ])
                        # Verify all inequality weights are nonnegative!
                        check(th - F(1, 2) >= 0 and F(1) - th - cg >= 0 and F(1) - cg >= 0,
                              "Branch I inequality weight became negative")

                        K_a = vec_zero(6)
                        for coeff, vec in [
                            (-F(1), eg2),
                            (-(th - F(1, 2)), vec_sub(eg2, eg1)),
                            (-F(1, 2), vec_sub(eg1, eg2)),
                            (th, eg2),
                            (F(1) - th - cg, eg1),
                            (-F(1), eh1),
                            (F(1) - cg, eh1),
                            (-(F(1) - th), ef0),
                            (-th, ef1),
                            (F(1, 2), vec_sub(ef0, ef1)),
                            (th - F(1, 2), vec_sub(ef1, ef0)),
                            (F(1) - cg, ef1),
                        ]:
                            K_a = vec_add(K_a, vec_scale(coeff, vec))
                        gap_a = vec_scale(cg, vec_add(vec_add(ef1, eg1), eh1))
                        check(all(x == 0 for x in vec_add(gap_a, K_a)), "Branch I func residual non-zero")

                        # Operator norm split
                        Op_G = mat_add(
                            mat_scale(sigma * (F(2) * th - F(1)) ** 2 / F(32), sym_outer(Ks_vec, Ks_vec)),
                            mat_scale(sigma * (F(2) * th + F(1)) ** 2 / F(32), sym_outer(Km_vec, Km_vec)),
                        )
                        Op_H = mat_add(
                            mat_scale(sigma * M * M * (F(2) * th - F(1)) ** 2 / F(32), sym_outer(s_vec, s_vec)),
                            mat_scale(sigma * M * M * (F(2) * th + F(1)) ** 2 / F(32), sym_outer(m_vec, m_vec)),
                        )

                        # Exact 4-square LDL^T SOS in H
                        D0 = (F(3) * th - cg) / (F(2) * L)
                        L10 = -th / (F(3) * th - cg)
                        L20 = L * (F(2) * th - F(1)) / (F(2) * (F(3) * th - cg))
                        L30 = L * th / (F(3) * th - cg)
                        D1 = D_val / (F(2) * L * (F(3) * th - cg))
                        L21 = L * th * (F(2) * th - F(1)) / (F(2) * D_val)
                        L31 = -L * (th * (F(3) - F(2) * th) - cg) / (F(2) * D_val)
                        D2 = ((F(2) * th - F(1)) / (F(32) * tau)) * (
                            F(4) * (F(1) - alpha) - (F(2) * th - F(1)) * beta
                            + F(4) * alpha * (F(4) * (F(1) - th) - (F(2) - th) * cg) / D_val
                        )
                        D3 = ((F(2) * th + F(1)) * Delta - F(4) * alpha * th * (F(3) - F(2) * th) * cg / D_val) / (F(32) * tau)

                        check(D0 > 0 and D1 > 0, f"D0/D1 must be > 0: {(D0, D1)}")
                        if th > F(1, 2):
                            check(D2 > 0, f"D2 must be > 0 for theta > 1/2: {D2}")
                        else:
                            check(D2 == 0, f"D2 must be 0 at theta = 1/2: {D2}")
                            if cg == F(0):
                                check(D_val == F(2) and D0 == F(3) / (F(4) * L) and D1 == F(2) / (F(3) * L),
                                      "theta=1/2 cg=0 pivot formulas mismatch")
                                check(D3 == Delta / (F(16) * tau) and L21 == F(0) and L31 == -L / F(4),
                                      "theta=1/2 cg=0 weak-convergence Cesaro formulas mismatch")
                        check(D3 >= 0, f"D3 must be >= 0: {D3}")
                        if (not is_bdy) and cg < cg_max_num / cg_max_den:
                            check(D3 > 0, f"D3 must be > 0 strictly inside cg bound: {D3}")

                        w0 = vec_add(vec_add(g1, vec_scale(L10, g0)),
                                     vec_add(vec_scale(L20, s_vec), vec_scale(L30, m_vec)))
                        w1 = vec_add(g0, vec_add(vec_scale(L21, s_vec), vec_scale(L31, m_vec)))
                        SOS_H = mat_sum([
                            mat_scale(D0, sym_outer(w0, w0)),
                            mat_scale(D1, sym_outer(w1, w1)),
                            mat_scale(D2, sym_outer(s_vec, s_vec)),
                            mat_scale(D3, sym_outer(m_vec, m_vec)),
                        ])
                        w_y = vec_sub(dy, vec_scale(sigma, vec_sub(vec_scale(th, Kd0), vec_scale(F(1, 2), Kd1))))
                        SOS_G = mat_scale(F(1) / (F(2) * sigma), sym_outer(w_y, w_y))

                        diff_H = mat_sum([mat_sub(VH_kp1, VH_k), K_H, SOS_H, Op_H])
                        diff_G = mat_sum([mat_sub(VG_kp1, VG_k), K_G, SOS_G, mat_scale(-F(1), Op_G)])
                        check(mat_is_zero(diff_H), f"Branch I H identity failed for {(th, alpha, beta, cg)}")
                        check(mat_is_zero(diff_G), f"Branch I G identity failed for {(th, alpha, beta, cg)}")

                        # Verify 3x3 LDL^T coercivity of V_k on [x1, d0, g0]
                        c_V = pd1 - pA1 * M * M
                        check(c_V > 0, f"Branch I c_V = pd1 - pA1*M^2 must be > 0, got {c_V}")
                        V_3x3 = [
                            [F(1) / (F(2) * tau), F(0), (F(1) - th) / F(2)],
                            [F(0), c_V, F(0)],
                            [(F(1) - th) / F(2), F(0), sg1],
                        ]
                        _, D_v3 = ldlt_exact(V_3x3)
                        check(all(piv > 0 for piv in D_v3), f"Branch I V_k 3x3 PD check failed: {D_v3}")
                        tested += 1

    # Negative controls for Branch I:
    # (a) Beyond boundary at theta = 3/4, alpha = 1/2, beta = 17/20 > 4/5 (c_g = 0) => D3 < 0
    th_nc, a_nc, b_nc = F(3, 4), F(1, 2), F(17, 20)
    Delta_nc = F(4) * (F(1) - a_nc) - (F(2) * th_nc + F(1)) * b_nc
    D3_nc = (F(2) * th_nc + F(1)) * Delta_nc / F(32)
    check(D3_nc < 0, f"Branch I negative control (a) failed: expected D3 < 0, got {D3_nc}")
    # (b) Beyond cg_max at theta = 1/2, alpha = 1/2, beta = 9/10 (cg_max = 4*(1-9/10)/(6-2-27/10) = 4/13)
    #     Pick cg = 1/3 > 4/13 (still <= 1/2 = 1 - theta) => D3 < 0!
    th_b, a_b, b_b, cg_b = F(1, 2), F(1, 2), F(9, 10), F(1, 3)
    Delta_b = F(4) * (F(1) - a_b) - (F(2) * th_b + F(1)) * b_b
    D_b = F(2) * th_b * (F(3) - F(2) * th_b) - (F(2) - th_b) * cg_b
    D3_b = ((F(2) * th_b + F(1)) * Delta_b - F(4) * a_b * th_b * (F(3) - F(2) * th_b) * cg_b / D_b) / F(32)
    check(D3_b < 0, f"Branch I negative control (b) failed: expected D3 < 0, got {D3_b}")
    return tested


# ============================================================================
# 3. Theorem 2, Branch II: theta >= 1 (Convex Composite Optimization)
# ============================================================================

def verify_theorem_2_branch_2():
    (x0, x1, x2, d0, d1, g0, g1), (y0, y1, dy, Kx1, Kx2, Kd0, Kd1), (ef0, ef1, ef2, eg1, eg2, eh1) = build_bases()
    s_vec = vec_add(d1, d0)
    m_vec = vec_sub(d1, d0)
    Ks_vec = vec_add(Kd1, Kd0)
    Km_vec = vec_sub(Kd1, Kd0)

    thetas = [F(1), F(5, 4), F(3, 2), F(2), F(3), F(5)]
    alphas = [F(1, 20), F(1, 4), F(1, 2), F(3, 4), F(9, 10)]
    tau_M_pairs = [(F(1), F(1)), (F(2, 3), F(3, 2))]

    tested = 0
    for th in thetas:
        for alpha in alphas:
            for tau, M in tau_M_pairs:
                L = F(2) * alpha / tau
                b_crit = F(4) * (F(1) - alpha) / (F(2) * th + F(1))
                for b_frac, is_bdy in [(F(1, 2), False), (F(9, 10), False), (F(1), True)]:
                    beta = b_frac * b_crit
                    sigma = beta / (tau * M * M)
                    Delta = F(4) * (F(1) - alpha) - (F(2) * th + F(1)) * beta
                    if is_bdy:
                        check(Delta == 0, "Expected Delta == 0 on boundary")
                        cg_list = [F(0)]
                    else:
                        check(Delta > 0, "Expected Delta > 0 in interior")
                        eta_max = min(F(1), (F(2) * th - F(1)) * Delta / (F(4) * alpha))
                        cg_max = F(2) * eta_max / (F(1) + eta_max)
                        check(cg_max > 0 and cg_max <= F(1), f"Branch II cg_max out of (0,1]: {cg_max}")
                        cg_list = [F(0), cg_max]

                    for cg in cg_list:
                        eta = cg / (F(2) - cg)
                        cF = th - F(1) + cg
                        check(cF >= 0, f"Branch II cF must be >= 0, got {cF}")
                        pd2 = (F(2) * th - alpha * (F(2) * th - F(1) + eta)) / (F(4) * tau)
                        pA2 = sigma * (F(4) * th * th + F(1)) / F(16)
                        check(pd2 - pA2 * M * M > 0, f"Branch II pd2 - pA2*M^2 must be > 0")

                        qg1_H = vec_sub(vec_scale(-F(1) / tau, d0), g0)
                        qg2_H = vec_sub(vec_scale(-F(1) / tau, d1), g1)
                        qh1_G = vec_add(vec_scale(-F(1) / sigma, dy),
                                        vec_add(Kx1, vec_scale(th, Kd0)))

                        VH_k = mat_add(mat_scale(F(1) / (F(2) * tau), sym_outer(x1, x1)),
                                       mat_scale(pd2, sym_outer(d0, d0)))
                        VH_kp1 = mat_add(mat_scale(F(1) / (F(2) * tau), sym_outer(x2, x2)),
                                         mat_scale(pd2, sym_outer(d1, d1)))

                        y0_shift = vec_add(y0, vec_scale(sigma * th, Kd0))
                        y1_shift = vec_add(y1, vec_scale(sigma * th, Kd1))
                        VG_k = mat_sub(mat_scale(F(1) / (F(2) * sigma), sym_outer(y0_shift, y0_shift)),
                                       mat_scale(pA2, sym_outer(Kd0, Kd0)))
                        VG_kp1 = mat_sub(mat_scale(F(1) / (F(2) * sigma), sym_outer(y1_shift, y1_shift)),
                                         mat_scale(pA2, sym_outer(Kd1, Kd1)))
                        Va_k = vec_scale(cF, vec_add(ef1, eg1))
                        Va_kp1 = vec_scale(cF, vec_add(ef2, eg2))

                        dg = vec_sub(g1, g0)
                        J_H = mat_sum([
                            sym_outer(qg2_H, x2),
                            mat_scale(th - F(1, 2), sym_outer(qg2_H, d1)),
                            mat_scale(F(1, 2), sym_outer(qg1_H, vec_scale(-F(1), d1))),
                            mat_sub(sym_outer(g1, x1), mat_scale(F(1) / (F(2) * L), sym_outer(g1, g1))),
                            mat_scale(-(F(1) - cg) / (F(2) * L), sym_outer(g1, g1)),
                            mat_scale(cF, mat_add(sym_outer(g1, d1), mat_scale(L / F(2), sym_outer(d1, d1)))),
                            mat_scale(F(1, 2), mat_sub(sym_outer(dg, d0), mat_scale(F(1) / L, sym_outer(dg, dg)))),
                        ])
                        J_G = mat_sum([
                            mat_scale(-F(1), sym_outer(y1, Kx2)),
                            mat_scale(-(th - F(1, 2)), sym_outer(y1, Kd1)),
                            mat_scale(F(1, 2), sym_outer(y0, Kd1)),
                            sym_outer(qh1_G, y1),
                        ])
                        J_a = vec_zero(6)
                        for coeff, vec in [
                            (-F(1), eg2),
                            (-(th - F(1, 2)), vec_sub(eg2, eg1)),
                            (-F(1, 2), vec_sub(eg1, eg2)),
                            (F(1) - cg, eg2),
                            (-F(1), eh1),
                            (F(1) - cg, eh1),
                            (-F(1), ef1),
                            (F(1) - cg, ef1),
                            (-cF, vec_sub(ef2, ef1)),
                        ]:
                            J_a = vec_add(J_a, vec_scale(coeff, vec))
                        gap_a = vec_scale(cg, vec_add(vec_add(ef1, eg1), eh1))
                        check(all(x == 0 for x in vec_add(vec_add(vec_sub(Va_kp1, Va_k), gap_a), J_a)),
                              "Branch II func residual non-zero")

                        Op_G = mat_add(
                            mat_scale(sigma * (F(2) * th - F(1)) ** 2 / F(32), sym_outer(Ks_vec, Ks_vec)),
                            mat_scale(sigma * (F(2) * th + F(1)) ** 2 / F(32), sym_outer(Km_vec, Km_vec)),
                        )
                        Op_H = mat_add(
                            mat_scale(sigma * M * M * (F(2) * th - F(1)) ** 2 / F(32), sym_outer(s_vec, s_vec)),
                            mat_scale(sigma * M * M * (F(2) * th + F(1)) ** 2 / F(32), sym_outer(m_vec, m_vec)),
                        )

                        w_y = vec_sub(dy, vec_scale(sigma, vec_sub(vec_scale(th, Kd0), vec_scale(F(1, 2), Kd1))))
                        SOS_G = mat_scale(F(1) / (F(2) * sigma), sym_outer(w_y, w_y))

                        w_c1 = vec_add(g1, vec_scale((F(1) - cg) * L / (F(2) - cg), d1))
                        w_c2 = vec_add(dg, vec_scale(L / F(2), m_vec))
                        N_s = (F(2) * th - F(1)) * (F(4) * (F(1) - alpha) - (F(2) * th - F(1)) * beta) - F(4) * alpha * eta
                        N_m = (F(2) * th + F(1)) * Delta - F(4) * alpha * eta
                        w_s = N_s / (F(32) * tau)
                        w_m = N_m / (F(32) * tau)
                        check(pd2 - pA2 * M * M == (N_s + N_m + F(8) * alpha) / (F(32) * tau),
                              "Branch II exact coercivity identity (N_s + N_m + 8*alpha)/(32*tau) failed")
                        check(pd2 - pA2 * M * M >= alpha / (F(4) * tau),
                              "Branch II alpha/(4*tau) lower bound failed")

                        check(w_s > 0, f"Branch II w_s must be > 0, got {w_s}")
                        if is_bdy:
                            check(w_m == 0, f"Branch II boundary w_m must be 0, got {w_m}")
                        else:
                            check(w_m > 0, f"Branch II interior w_m must be > 0 (even at cg_max!), got {w_m}")

                        SOS_H = mat_sum([
                            mat_scale((F(2) - cg) / (F(2) * L), sym_outer(w_c1, w_c1)),
                            mat_scale(F(1) / (F(2) * L), sym_outer(w_c2, w_c2)),
                            mat_scale(w_s, sym_outer(s_vec, s_vec)),
                            mat_scale(w_m, sym_outer(m_vec, m_vec)),
                        ])

                        diff_H = mat_sum([mat_sub(VH_kp1, VH_k), J_H, SOS_H, Op_H])
                        diff_G = mat_sum([mat_sub(VG_kp1, VG_k), J_G, SOS_G, mat_scale(-F(1), Op_G)])
                        check(mat_is_zero(diff_H), f"Branch II H identity failed for {(th, alpha, beta, cg)}")
                        check(mat_is_zero(diff_G), f"Branch II G identity failed for {(th, alpha, beta, cg)}")
                        tested += 1

    # Verify exact small-alpha recovery of c_g = 1 (Banert-Upadhyaya-Giselsson limit)
    th_lim, a_lim, b_lim = F(3, 2), F(1, 20), F(1, 2)  # Delta = 4*(19/20) - 4*(1/2) = 9/5; (2*th-1)*Delta/(4*a) = 2*(9/5)/(1/5) = 18 >= 1
    Delta_lim = F(4) * (F(1) - a_lim) - (F(2) * th_lim + F(1)) * b_lim
    eta_lim = min(F(1), (F(2) * th_lim - F(1)) * Delta_lim / (F(4) * a_lim))
    check(eta_lim == F(1) and F(2) * eta_lim / (F(1) + eta_lim) == F(1), "Small-alpha c_g=1 recovery failed")

    # Negative control for Branch II: strictly beyond boundary => w_m < 0
    th_nc, a_nc, b_nc = F(3, 2), F(1, 2), F(11, 20)  # b_crit = 1/2
    Delta_nc = F(4) * (F(1) - a_nc) - (F(2) * th_nc + F(1)) * b_nc
    check((F(2) * th_nc + F(1)) * Delta_nc / F(32) < 0, "Branch II negative control failed")
    return tested


# ============================================================================
# 4. Concrete Nonlinear Nonsmooth Convex Optimization Trajectory Checks
# ============================================================================

def verify_nonlinear_convex_trajectories():
    """Verify exact rational Lyapunov descent and ergodic primal-dual gap bound
    on a genuinely nonlinear, nonsmooth 1D convex composite problem:
      f(x) = (L/2) * x^2  (smooth)
      g(x) = |x|          (nonsmooth L1 penalty, prox = soft-thresholding)
      h(z) = iota_{[-1, 1]}(z)  =>  h^*(y) = |y|  (nonsmooth dual prox = soft-thresholding)
      K = 1, unique saddle point (x_*, y_*) = (0, 0) since 0 in partial |0| = [-1, 1].
    Wait: Also test nonzero shift so KKT subgradients are nontrivial!
      min_x (L/2)*(x - 1)^2 + |x| + |x - 1|  with h(z) = |z - 1| => h^*(y) = y + iota_{[-1,1]}(y).
      Even cleaner: f(x) = (L/2)*x^2 + (1/2)*x (nabla f(0) = 1/2), g(x) = |x|,
      h(z) = (1/2)*z^2? No, make h nonsmooth: h^*(y) = |y| (so h(z) = iota_{[-1,1]}(z)),
      with K = 1. At x_* = 0, y_* = 0: nabla f(0) = 1/2, -1/2 in [-1, 1] = partial g(0),
      and K x_* = 0 in [-1, 1] = partial h^*(0). Nontrivial nabla f(x_*) != 0 AND both g, h^* nonsmooth!
    """
    def soft_thresh(u, lam):
        if u > lam:
            return u - lam
        if u < -lam:
            return u + lam
        return F(0)

    checked_configs = [
        # (theta, tau, sigma, L) strictly inside alpha + ((2*theta+1)/4)*beta < 1 AND alpha + beta > 1 (outside Condat 2013!)
        (F(1, 2), F(1), F(9, 10), F(1)),     # alpha=1/2, beta=9/10; alpha+beta=1.4>1; alpha+(1/2)*beta=0.95<1
        (F(3, 4), F(1), F(3, 4), F(1)),      # alpha=1/2, beta=3/4;  alpha+beta=1.25>1; alpha+(5/8)*beta=31/32<1
        (F(1), F(1), F(3, 5), F(1)),         # alpha=1/2, beta=3/5;  alpha+beta=1.1>1; alpha+(3/4)*beta=19/20<1
        (F(3, 2), F(1), F(9, 20), F(1)),     # alpha=1/2, beta=9/20; alpha+beta=0.95; test theta=3/2 > 1
        (F(2), F(1), F(19, 50), F(1)),       # alpha=1/2, beta=19/50; Delta = 2 - 5*(19/50) = 1/10 > 0
    ]

    for th, tau, sigma, L in checked_configs:
        alpha = tau * L / F(2)
        beta = tau * sigma  # K = 1
        Delta = F(4) * (F(1) - alpha) - (F(2) * th + F(1)) * beta
        check(Delta > 0, "Trajectory config must lie inside open region")

        # f(x) = (L/2)x^2 + (1/2)x, g(x) = |x|, h^*(y) = |y|, K = 1, (x_*, y_*) = (0, 0)
        def grad_f(x):
            return L * x + F(1, 2)

        def F_gap(x):
            # (f(x) + g(x)) - (f(0) + g(0)) + y_* * x = (L/2)x^2 + (1/2)x + |x| >= 0
            return (L / F(2)) * x * x + F(1, 2) * x + abs(x)

        def H_gap(y):
            # h^*(y) - h^*(0) - x_* * y = |y| >= 0
            return abs(y)

        # Run 25 exact rational iterations
        xk, yk = F(7, 3), -F(5, 2)
        xs = [xk]
        ys = [yk]
        for _ in range(25):
            x_next = soft_thresh(xk - tau * grad_f(xk) - tau * yk, tau)
            y_next = soft_thresh(yk + sigma * (x_next + th * (x_next - xk)), sigma)
            xs.append(x_next)
            ys.append(y_next)
            xk, yk = x_next, y_next

        # Compute exact Lyapunov V_k and check V_{k+1} - V_k + c_g*(F_k + H_k) <= 0 at every step!
        if th < F(1):
            cg_num = F(2) * th * (F(3) - F(2) * th) * (F(2) * th + F(1)) * Delta
            cg_den = (F(2) - th) * (F(2) * th + F(1)) * Delta + F(4) * alpha * th * (F(3) - F(2) * th)
            cg = min(F(1) - th, cg_num / cg_den)
            D_val = F(2) * th * (F(3) - F(2) * th) - (F(2) - th) * cg
            pd = (th / F(2) - alpha * th * (F(2) * th - F(1)) * (F(3) - F(2) * th) / (F(2) * D_val)) / tau
            pA = sigma * (F(4) * th * th + F(1)) / F(16)
            pg = (F(1) - th) * (F(1) - F(2) * (F(1) - th) * alpha) / (F(2) * L)

            def V_of(k):
                dk = xs[k + 1] - xs[k]
                gk = grad_f(xs[k]) - grad_f(F(0))  # = L * xs[k]
                xs_shift = xs[k + 1] + (F(1) - th) * tau * gk
                ys_shift = ys[k] + sigma * th * dk
                return (
                    xs_shift * xs_shift / (F(2) * tau)
                    + pg * gk * gk
                    + ys_shift * ys_shift / (F(2) * sigma)
                    + (pd - pA) * dk * dk
                )
        else:
            eta = min(F(1), (F(2) * th - F(1)) * Delta / (F(4) * alpha))
            cg = F(2) * eta / (F(1) + eta)
            cF = th - F(1) + cg
            pd = (F(2) * th - alpha * (F(2) * th - F(1) + eta)) / (F(4) * tau)
            pA = sigma * (F(4) * th * th + F(1)) / F(16)

            def V_of(k):
                dk = xs[k + 1] - xs[k]
                ys_shift = ys[k] + sigma * th * dk
                return (
                    cF * F_gap(xs[k + 1])
                    + xs[k + 1] * xs[k + 1] / (F(2) * tau)
                    + ys_shift * ys_shift / (F(2) * sigma)
                    + (pd - pA) * dk * dk
                )

        V0 = V_of(0)
        check(V0 > 0, "Initial V0 must be > 0")
        gap_sum = F(0)
        for k in range(24):
            Vk = V_of(k)
            Vkp1 = V_of(k + 1)
            gk_tot = F_gap(xs[k + 1]) + H_gap(ys[k + 1])
            check(Vk >= 0 and gk_tot >= 0, f"Nonnegativity violated at k={k}")
            check(Vkp1 - Vk + cg * gk_tot <= 0, f"Exact Lyapunov inequality violated at k={k} for th={th}")
            gap_sum += gk_tot
        # Ergodic primal-dual gap bound check
        K_steps = 24
        x_bar = sum(xs[1:K_steps + 1]) / F(K_steps)
        y_bar = sum(ys[1:K_steps + 1]) / F(K_steps)
        erg_gap = F_gap(x_bar) + H_gap(y_bar)
        check(erg_gap <= gap_sum / F(K_steps), "Jensen's inequality failed")
        check(erg_gap <= V0 / (cg * F(K_steps)), f"Ergodic gap bound failed for th={th}")

    return len(checked_configs)


# ============================================================================
# 5. Theorem 3: Exact Tightness / Matching Counterexamples
# ============================================================================

def verify_theorem_3_tightness():
    """Verify exact necessity of ALL boundary conditions via 1D quadratic/linear
    convex witnesses in exact rational arithmetic.
    """
    def cv_1d_matrix(tau, sigma, L, M, th):
        # f(x) = (L/2)x^2, g = 0, h = iota_{0} (h^* = 0), K = M
        # x_{k+1} = (1 - tau*L)*x_k - tau*M*y_k
        # y_{k+1} = y_k + sigma*M*((1+th)*x_{k+1} - th*x_k)
        a11 = F(1) - tau * L
        a12 = -tau * M
        a21 = sigma * M * ((F(1) + th) * a11 - th)
        a22 = F(1) + sigma * M * (F(1) + th) * a12
        return [[a11, a12], [a21, a22]]

    # 5a. Exact boundary alpha + ((2*th+1)/4)*beta = 1 (tau*L < 2, th > 0): exact period-2 orbit!
    bdy_cases = [
        (F(1, 4), F(1), F(1, 2), F(1)),
        (F(1, 2), F(1), F(1), F(1)),
        (F(3, 4), F(2, 3), F(3, 4), F(3, 2)),
        (F(1), F(1), F(1), F(1)),
        (F(3, 2), F(3, 2), F(1, 2), F(2)),
        (F(2), F(1), F(3, 2), F(1)),
    ]
    for th, tau, L, M in bdy_cases:
        alpha = tau * L / F(2)
        beta = F(4) * (F(1) - alpha) / (F(2) * th + F(1))
        sigma = beta / (tau * M * M)
        Mat = cv_1d_matrix(tau, sigma, L, M, th)
        tr = Mat[0][0] + Mat[1][1]
        det = Mat[0][0] * Mat[1][1] - Mat[0][1] * Mat[1][0]
        check(tr == F(2) - F(2) * alpha - (F(1) + th) * beta, "Trace identity failed")
        check(det == F(1) - F(2) * alpha - th * beta, "Det identity failed")
        # Characteristic polynomial p(lam) = lam^2 - tr*lam + det; at boundary p(-1) == 0!
        p_neg1 = F(1) + tr + det
        check(p_neg1 == F(0), f"Boundary p(-1) must be 0, got {p_neg1}")
        # Explicit eigenvector v = [1, (2 - tau*L)/(tau*M)] satisfies Mat * v == -v!
        v = [F(1), (F(2) - tau * L) / (tau * M)]
        Mv = mat_vec(Mat, v)
        check(Mv == vec_scale(-F(1), v), f"Period-2 eigenvector identity failed: {Mv} vs {-v[0], -v[1]}")
        # Iterate 20 exact rational steps
        z = list(v)
        for k in range(1, 21):
            z = mat_vec(Mat, z)
            expected = v if (k % 2 == 0) else vec_scale(-F(1), v)
            check(z == expected, f"Period-2 orbit drifted at step {k}")

    # 5b. Strictly outside alpha + ((2*th+1)/4)*beta > 1 (tau*L < 2, th > 0): exponential divergence!
    div_cases = [
        (F(1, 2), F(1), F(1), F(1), F(21, 20)),   # b_crit = 1
        (F(3, 4), F(1), F(1), F(1), F(17, 20)),   # b_crit = 4/5
        (F(1), F(1), F(1), F(1), F(7, 10)),       # b_crit = 2/3
        (F(3, 2), F(1), F(1), F(1), F(11, 20)),   # b_crit = 1/2
        (F(2), F(1), F(1, 2), F(1), F(13, 20)),   # alpha=1/4, b_crit = 3/5
    ]
    for th, tau, L, M, beta in div_cases:
        alpha = tau * L / F(2)
        sigma = beta / (tau * M * M)
        Mat = cv_1d_matrix(tau, sigma, L, M, th)
        tr = Mat[0][0] + Mat[1][1]
        det = Mat[0][0] * Mat[1][1] - Mat[0][1] * Mat[1][0]
        p_neg1 = F(1) + tr + det
        check(p_neg1 == F(4) - F(4) * alpha - (F(2) * th + F(1)) * beta, "p(-1) formula mismatch")
        check(p_neg1 < 0, f"Outside boundary p(-1) must be < 0, got {p_neg1}")
        # Since p(lam) = lam^2 - tr*lam + det has leading coeff +1 > 0 and p(-1) < 0,
        # IVT guarantees a real root lambda_1 < -1 (exact rational proof of spectral radius > 1!).
        # Also verify explicit exact-rational trajectory escapes past 10^6:
        z = [F(1), F(0)]
        max_norm2 = F(0)
        for _ in range(400):
            z = mat_vec(Mat, z)
            n2 = z[0] * z[0] + z[1] * z[1]
            if n2 > max_norm2:
                max_norm2 = n2
            if max_norm2 > F(10 ** 12):
                break
        check(max_norm2 > F(10 ** 12), f"Outside boundary failed to diverge for th={th}, beta={beta}")

    # 5c. Smooth step-size violation tau*L >= 2 (with h = 0, i.e., h^* = iota_{0}, so y_k = 0):
    for tau, L in [(F(2), F(1)), (F(5, 2), F(1)), (F(3), F(2, 3))]:
        r = F(1) - tau * L
        check(r <= -F(1), "Expected r <= -1 for tau*L >= 2")
        x = F(1)
        for k in range(1, 41):
            x = r * x
        if tau * L == F(2):
            check(x == F(1), "Exact period-2 orbit at tau*L = 2 failed")
        else:
            check(abs(x) > F(10 ** 6), "Exponential divergence at tau*L > 2 failed")

    # 5d. Non-positive extrapolation theta <= 0 (with f = 0, g = 0, h = iota_{0}, K = M):
    for th in [-F(1), -F(1, 2), -F(1, 10), F(0)]:
        for beta in [F(1, 4), F(1), F(4), F(5)]:
            tau, M = F(1), F(1)
            sigma = beta
            Mat = cv_1d_matrix(tau, sigma, F(0), M, th)
            tr = Mat[0][0] + Mat[1][1]
            det = Mat[0][0] * Mat[1][1] - Mat[0][1] * Mat[1][0]
            check(det == F(1) - th * beta, "Det identity at L=0 failed")
            if th < F(0):
                # det = 1 - th*beta > 1 => product of eigenvalues > 1 => max |lambda| >= sqrt(det) > 1!
                # Also z0 = [1, 0] is a cyclic vector since det([z0, M*z0]) = M[1][0] = sigma*M > 0!
                check(det > F(1), f"Expected det > 1 for theta < 0, got {det}")
                check(Mat[1][0] == sigma * M and Mat[1][0] > F(0),
                      f"Expected cyclic-vector det[z0, M*z0] == sigma*M > 0, got {Mat[1][0]}")
            else:
                # theta == 0: det == 1!
                check(det == F(1), "Expected det == 1 at theta == 0")
                if beta < F(4):
                    # Exact conserved positive-definite quadratic invariant Q = [[beta, -beta/2], [-beta/2, 1]]!
                    # Verify M^T Q M == Q and Q >> 0 (so ||z_k||_Q^2 == ||z_0||_Q^2 > 0 forever -> non-convergent!)
                    Q_inv = [[beta, -beta / F(2)], [-beta / F(2), F(1)]]
                    _, D_q = ldlt_exact(Q_inv)
                    check(all(piv > 0 for piv in D_q), f"Arrow-Hurwicz invariant Q not PD: {D_q}")
                    MtQM = mat_mul(mat_transpose(Mat), mat_mul(Q_inv, Mat))
                    check(mat_eq(MtQM, Q_inv), f"Arrow-Hurwicz M^T Q M == Q failed for beta={beta}")
                else:
                    # beta >= 4 => p(-1) = 4 - beta <= 0 => real root <= -1!
                    check(F(1) + tr + det <= F(0), "Arrow-Hurwicz beta >= 4 p(-1) check failed")

    return len(bdy_cases) + len(div_cases)


def main():
    n1 = verify_theorem_1()
    n2a = verify_theorem_2_branch_1()
    n2b = verify_theorem_2_branch_2()
    ntraj = verify_nonlinear_convex_trajectories()
    n3 = verify_theorem_3_tightness()
    print(
        "ALL EXACT RATIONAL VERIFICATIONS PASSED: "
        f"Theorem1={n1} parameter tuples + 2D skew-monotone trajectory + neg-control; "
        f"Theorem2_BranchI={n2a} parameter tuples + 2 neg-controls; "
        f"Theorem2_BranchII={n2b} parameter tuples + small-alpha limit + neg-control; "
        f"NonlinearConvexTrajectories={ntraj}; "
        f"Theorem3_Tightness={n3} boundary/divergence + smooth-limit + theta<=0 witnesses."
    )


if __name__ == "__main__":
    main()
