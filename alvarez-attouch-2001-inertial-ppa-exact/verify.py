"""Exact rational verifier for Theorems 1-4 on the Alvarez-Attouch (2001)
Inertial Proximal Point Algorithm (iPPA) and Relaxed Inertial PPA (RIPA).

Zero floats, zero complex numbers, zero assert statements (all checks raise
RuntimeError so `python3 -I -O verify.py` executes 100% of checks).
"""

from fractions import Fraction


def require(cond, msg):
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    return [
        [sum((A[i][p] * B[p][j] for p in range(k)), Fraction(0)) for j in range(m)]
        for i in range(n)
    ]


def mat_T(A):
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(s, A):
    return [[s * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def exact_symmetric_ldlt_pivoted(M):
    """Exact rational pivoted LDL^T decomposition of a symmetric matrix M over Q.

    Returns (perm, L, D) such that P M P^T = L diag(D) L^T where L is unit lower
    triangular, or raises ValueError if a 2x2 indefinite block is encountered
    (which can only happen for a non-PSD matrix).
    """
    n = len(M)
    for i in range(n):
        for j in range(n):
            require(M[i][j] == M[j][i], "Matrix is not symmetric")

    A = [[M[i][j] for j in range(n)] for i in range(n)]
    perm = list(range(n))
    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    D = [Fraction(0) for _ in range(n)]

    for k in range(n):
        # Find largest-magnitude diagonal pivot in k..n-1 (prefer strictly positive)
        piv = k
        for i in range(k, n):
            if A[i][i] != 0 and (A[piv][piv] == 0 or abs(A[i][i]) > abs(A[piv][piv])):
                piv = i
        if A[piv][piv] == 0:
            # Remaining block has zero diagonal; check off-diagonals
            for i in range(k, n):
                for j in range(i + 1, n):
                    if A[i][j] != 0:
                        return perm, L, None  # Indefinite (2x2 off-diagonal with 0 diag)
            break
        if piv != k:
            perm[k], perm[piv] = perm[piv], perm[k]
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]

        d_k = A[k][k]
        D[k] = d_k
        for i in range(k + 1, n):
            L[i][k] = A[i][k] / d_k
        for i in range(k + 1, n):
            lik = L[i][k]
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - lik * A[k][j]

    # Reconstruct P M P^T and check exact equality with L diag(D) L^T
    PMP = [[M[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    Dmat = [[D[i] if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    recon = mat_mul(mat_mul(L, Dmat), mat_T(L))
    require(recon == PMP, "LDL^T reconstruction mismatch")
    return perm, L, D


def check_psd_exact(M, expected_rank=None, label=""):
    _, _, D = exact_symmetric_ldlt_pivoted(M)
    require(D is not None, f"{label}: matrix is indefinite (zero diag with nonzero off-diag)")
    for d in D:
        require(d >= 0, f"{label}: negative pivot {d} in LDL^T")
    rank = sum(1 for d in D if d > 0)
    if expected_rank is not None:
        require(rank == expected_rank, f"{label}: expected rank {expected_rank}, got {rank} (D={D})")
    return rank, D


def is_psd_exact(M):
    _, _, D = exact_symmetric_ldlt_pivoted(M)
    if D is None:
        return False
    return all(d >= 0 for d in D)


def schur_cohn_scaled_delta2(alpha, rho, tau, t_sq, q_sq=Fraction(1)):
    """Exact rational scaled Schur-Cohn Delta_2 for z^2 - m(1+a)z + m*a = 0
    tested against radius q (w = z/q, w^2 + (b/q)w + (c/q^2) = 0),
    where m = (1-rho) + rho / (1 + tau + i*t), t_sq = t^2 >= 0.

    Returns (Delta_1_scaled, Delta_2_scaled) where:
      Delta_1_scaled = q^4 - |c|^2
      Delta_2_scaled = (q^4 - |c|^2)^2 - q^2 * |b*q^2 - conj(b)*c|^2
    Note: By Lemma 2.2 applied to w = z/q, Delta_2_scaled < 0 certifies
    max(|z_1|, |z_2|) > q strictly.
    """
    denom = (1 + tau) ** 2 + t_sq
    # r = (1+tau - i*t) / denom
    m_re = (1 - rho) + rho * (1 + tau) / denom
    m_im_sq = (rho * rho * t_sq) / (denom * denom)
    m_abs_sq = m_re * m_re + m_im_sq

    # b = -(1+a)*m, c = a*m
    c_abs_sq = alpha * alpha * m_abs_sq
    d1 = q_sq * q_sq - c_abs_sq

    # b*q^2 - conj(b)*c = -(1+a)*(q^2 * m - a * |m|^2)
    # |q^2 * m - a * |m|^2|^2 = q^4 |m|^2 - 2*a*q^2*|m|^2*m_re + a^2*|m|^4
    inner_sq = m_abs_sq * (q_sq * q_sq - 2 * alpha * q_sq * m_re + alpha * alpha * m_abs_sq)
    term_sq = q_sq * (1 + alpha) ** 2 * inner_sq
    d2 = d1 * d1 - term_sq
    return d1, d2


def simulate_ripa_2d(alpha, rho, tau, t, steps):
    """Exact rational 2D simulation of RIPA on A = mu*I + omega*J (tau=gamma*mu, t=gamma*omega)
    from standard initialization x_0 = x_{-1} = (1, 0). Returns ||x_steps||^2.
    """
    denom = (1 + tau) ** 2 + t * t
    # m = (1-rho) + rho*(1+tau - i*t)/denom = m_re + i*m_im
    m_re = (1 - rho) + rho * (1 + tau) / denom
    m_im = -rho * t / denom

    x_prev_re, x_prev_im = Fraction(1), Fraction(0)
    x_curr_re, x_curr_im = Fraction(1), Fraction(0)
    for _ in range(steps):
        y_re = (1 + alpha) * x_curr_re - alpha * x_prev_re
        y_im = (1 + alpha) * x_curr_im - alpha * x_prev_im
        x_next_re = m_re * y_re - m_im * y_im
        x_next_im = m_re * y_im + m_im * y_re
        x_prev_re, x_prev_im = x_curr_re, x_curr_im
        x_curr_re, x_curr_im = x_next_re, x_next_im
    return x_curr_re * x_curr_re + x_curr_im * x_curr_im


def build_ripa_gram_M(P, alpha, rho, tau, q_sq, lam):
    """Build exact 3x3 symmetric Gram matrix M in basis (x_k, x_{k-1}, z_k) for:
    q^2 V_k - V_{k+1} + 2*lam*((1+tau)||z_k||^2 - <y_k, z_k>).
    """
    A_mat = [
        [(1 - rho) * (1 + alpha), -(1 - rho) * alpha, rho],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]
    B_mat = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0)],
    ]
    Q_mon = [
        [Fraction(0), Fraction(0), -lam * (1 + alpha)],
        [Fraction(0), Fraction(0), lam * alpha],
        [-lam * (1 + alpha), lam * alpha, 2 * lam * (1 + tau)],
    ]
    term_k = mat_scale(q_sq, mat_mul(mat_mul(mat_T(B_mat), P), B_mat))
    term_k1 = mat_mul(mat_mul(mat_T(A_mat), P), A_mat)
    return mat_add(mat_sub(term_k, term_k1), Q_mon)


def verify_theorem_1():
    print("--- Verifying Theorem 1: Complete (alpha, rho) stability frontier on M_0 ---")

    def rho_crit(a):
        return Fraction(2) * (1 - a) ** 2 / (1 - a + 2 * a * a)

    # 1(a) Peak at alpha = -1/3 giving rho_crit(-1/3) = 16/7 > 2
    peak = rho_crit(Fraction(-1, 3))
    require(peak == Fraction(16, 7), f"Expected 16/7, got {peak}")
    require(peak > Fraction(2), "Peak must exceed classical barrier 2")
    for num in range(-9, 10):
        a = Fraction(num, 10)
        require(rho_crit(a) < peak, f"rho_crit({a}) not strictly below peak 16/7")
    require(rho_crit(Fraction(1, 3)) == Fraction(1), "rho_crit(1/3) must equal 1")

    # 1(a) Exact factorization identity (7) & interior LDL^T certificates
    # Including negative-inertia super-over-relaxation (rho >= 2)!
    interior_cases = [
        (Fraction(-3, 4), Fraction(2)),
        (Fraction(-1, 2), Fraction(2)),
        (Fraction(-1, 2), Fraction(9, 4) - Fraction(1, 50)),
        (Fraction(-1, 3), Fraction(2)),
        (Fraction(-1, 3), Fraction(11, 5)),
        (Fraction(-1, 3), Fraction(16, 7) - Fraction(1, 100)),
        (Fraction(-1, 5), Fraction(11, 5)),
        (Fraction(0), Fraction(1)),
        (Fraction(0), Fraction(19, 10)),
        (Fraction(1, 5), Fraction(1)),
        (Fraction(1, 5), rho_crit(Fraction(1, 5)) - Fraction(1, 50)),
        (Fraction(1, 3), Fraction(99, 100)),
        (Fraction(1, 2), Fraction(49, 100)),
        (Fraction(2, 3), rho_crit(Fraction(2, 3)) - Fraction(1, 100)),
    ]
    for a, rho in interior_cases:
        s_star = (1 + a) * (2 * (1 - a) - rho * (1 - 2 * a)) / (2 * rho)
        c_star = s_star - a
        P_tilde = [[1 + a + c_star, -a - c_star], [-a - c_star, c_star]]
        check_psd_exact(P_tilde, expected_rank=2, label=f"Thm1a P_tilde({a},{rho})")

        D = [
            [(1 + a) * ((1 - a) * s_star - a), rho * a * s_star],
            [rho * a * s_star, rho * (2 - rho * (1 + s_star))],
        ]
        check_psd_exact(D, expected_rank=2, label=f"Thm1a D({a},{rho})")

        # Verify exact determinant factorization (7)
        det_D = D[0][0] * D[1][1] - D[0][1] * D[1][0]
        rhs_7 = (
            (1 + a)
            * (2 * (1 - a) ** 2 - (1 - a + 2 * a * a) * rho)
            * (2 * (1 + a) - (1 + 2 * a) * rho)
        )
        require(4 * det_D == rhs_7 and rhs_7 > 0, f"Eq. (7) mismatch at ({a},{rho})")

        # Verify lifted 3x3 Gram matrix M equals C^T D C identically (rank 2)
        M_3x3 = build_ripa_gram_M(P_tilde, a, rho, Fraction(0), Fraction(1), rho)
        # Change of basis: [d_k; r_k] = C [x_k; x_{k-1}; z_k]
        # d_k = x_k - x_{k-1}, r_k = (1+a)x_k - a x_{k-1} - z_k
        C = [
            [Fraction(1), Fraction(-1), Fraction(0)],
            [1 + a, -a, Fraction(-1)],
        ]
        lifted = mat_mul(mat_mul(mat_T(C), D), C)
        require(M_3x3 == lifted, f"Eq. (6) lifted 3x3 identity mismatch at ({a},{rho})")
        check_psd_exact(M_3x3, expected_rank=2, label=f"Thm1a M_3x3({a},{rho})")

    # 1(b) Exact critical-curve rank-1 second-difference identity (9)
    boundary_alphas = [
        Fraction(-3, 4),
        Fraction(-1, 2),
        Fraction(-1, 3),
        Fraction(-1, 5),
        Fraction(1, 5),
        Fraction(1, 3),
        Fraction(1, 2),
        Fraction(2, 3),
        Fraction(4, 5),
    ]
    for a in boundary_alphas:
        rho = rho_crit(a)
        s_star = a * (1 + a) / (1 - a)
        c_star = s_star - a
        P_tilde = [[1 + a + c_star, -a - c_star], [-a - c_star, c_star]]
        det_P = P_tilde[0][0] * P_tilde[1][1] - P_tilde[0][1] * P_tilde[1][0]
        require(det_P == a * a and det_P > 0, f"Boundary det(P) != a^2 at a={a}")
        check_psd_exact(P_tilde, expected_rank=2, label=f"Thm1b P_tilde({a})")

        M_3x3 = build_ripa_gram_M(P_tilde, a, rho, Fraction(0), Fraction(1), rho)
        # x_{k+1} - 2x_k + x_{k-1} in basis (x_k, x_{k-1}, z_k):
        # x_{k+1} = (1-rho)(1+a)x_k - (1-rho)a x_{k-1} + rho z_k
        v = [
            (1 - rho) * (1 + a) - 2,
            -(1 - rho) * a + 1,
            rho,
        ]
        coeff = a * a * (1 + a) / ((1 - a) ** 2)
        rank1 = [[coeff * v[i] * v[j] for j in range(3)] for i in range(3)]
        require(M_3x3 == rank1, f"Eq. (9) exact rank-1 identity failed at a={a}")
        check_psd_exact(M_3x3, expected_rank=1, label=f"Thm1b M_3x3({a})")

    # 1(c) Exact two-term Schur-Cohn polynomial identity (10)
    for a in [Fraction(-1, 2), Fraction(-1, 3), Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(1)]:
        for rho in [Fraction(1, 2), Fraction(1), Fraction(2), Fraction(5, 2)]:
            for t_sq in [Fraction(0), Fraction(1, 100), Fraction(1, 4), Fraction(1), Fraction(9)]:
                _, d2 = schur_cohn_scaled_delta2(a, rho, Fraction(0), t_sq, Fraction(1))
                c1 = rho * (1 + a) * (2 * (1 - a) ** 2 - (1 - a + 2 * a * a) * rho)
                c2 = rho * (1 - a * (1 - rho)) ** 2 * (2 * (1 + a) - (1 + 2 * a) * rho)
                rhs = (c1 * t_sq + c2 * t_sq * t_sq) / ((1 + t_sq) ** 2)
                require(d2 == rhs, f"Eq. (10) mismatch at a={a}, rho={rho}, t^2={t_sq}")

    # 1(c) Explicit exterior divergence witnesses (Schur-Cohn Delta_2 < 0 + trajectory blowup)
    exterior_witnesses = [
        # (alpha, rho, t, steps, min_norm_sq, label)
        (Fraction(1, 3) + Fraction(1, 30), Fraction(1), Fraction(1, 4), 450, Fraction(50), "Alvarez-Attouch alpha=11/30 > 1/3"),
        (Fraction(2, 5), Fraction(1), Fraction(1, 3), 220, Fraction(100), "Alvarez-Attouch alpha=2/5 > 1/3"),
        (Fraction(1, 2), Fraction(1), Fraction(1, 2), 60, Fraction(100), "Alvarez-Attouch alpha=1/2"),
        (Fraction(3, 4), Fraction(1), Fraction(1, 2), 40, Fraction(100), "Alvarez-Attouch alpha=3/4"),
        (Fraction(1), Fraction(1), Fraction(1, 2), 30, Fraction(100), "Boundary alpha=1, rho=1"),
        (Fraction(1), Fraction(1, 10), Fraction(1, 5), 250, Fraction(100), "Boundary alpha=1, small rho=1/10"),
        (Fraction(-1, 3), Fraction(16, 7) + Fraction(1, 10), Fraction(1, 2), 340, Fraction(100), "Above super-over-relaxation peak"),
        (Fraction(1, 2), Fraction(1, 2) + Fraction(1, 10), Fraction(1, 4), 500, Fraction(100), "Above rho_crit(1/2)=1/2"),
    ]
    for a, rho, t, steps, min_ns, label in exterior_witnesses:
        _, d2 = schur_cohn_scaled_delta2(a, rho, Fraction(0), t * t, Fraction(1))
        require(d2 < 0, f"Expected Delta_2 < 0 for {label}, got {d2}")
        norm_sq = simulate_ripa_2d(a, rho, Fraction(0), t, steps)
        require(norm_sq > min_ns, f"Expected blowup > {min_ns} for {label}")

    # 1(c) Degenerate boundary & 1D witnesses (all from x_0 = x_{-1} = 1)
    # (0, 2) on A = N_{0} (r = 0, m = -1): period-2 cycle
    x_p, x_c = Fraction(1), Fraction(1)
    for _ in range(10):
        x_n = -x_c
        x_p, x_c = x_c, x_n
    require(x_c == Fraction(1) and x_p == Fraction(-1), "(0,2) period-2 check failed")

    # (-1, 5/2) on A = N_{0} (m = -3/2): exponential divergence from x_0 = x_{-1} = 1
    x_p, x_c = Fraction(1), Fraction(1)
    for _ in range(20):
        x_n = Fraction(-3, 2) * x_p
        x_p, x_c = x_c, x_n
    require(x_c * x_c > Fraction(100), "(-1, 5/2) blowup check failed")

    # alpha = -5/4 < -1, rho = 1 on 1D A = (1/10) I (r = 10/11)
    norm_sq_neg = simulate_ripa_2d(Fraction(-5, 4), Fraction(1), Fraction(1, 10), Fraction(0), 60)
    require(norm_sq_neg > Fraction(100), "alpha=-5/4 blowup check failed")

    print("  Theorem 1: ALL checks passed (interior, super-over-relaxation rho > 2, critical boundary, exterior blowup).")


def verify_theorem_2():
    print("--- Verifying Theorem 2: Exact contraction factor & optimal inertia for iPPA on M_mu ---")

    def build_ippa_M_3x3(P, alpha, tau, q_sq):
        """3x3 matrix M(P; q^2) in basis (x_{k+1}, x_k, x_{k-1}), eq. (14)."""
        p11, p12, p22 = P[0][0], P[0][1], P[1][1]
        return [
            [2 * (1 + tau) - p11, -(1 + alpha) - p12, alpha],
            [-(1 + alpha) - p12, q_sq * p11 - p22, q_sq * p12],
            [alpha, q_sq * p12, q_sq * p22],
        ]

    # 2(a)-(b) Skew branch: optimal alpha*(tau) = 1/(3+4*tau), interior skew points,
    # and super-unit inertia alpha >= 1 for tau > 1/2!
    skew_cases = []
    for tau in [Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(3)]:
        a_star = Fraction(1) / (3 + 4 * tau)
        skew_cases.append((tau, a_star, True))
    # Additional skew interior + super-unit inertia cases
    skew_cases.extend([
        (Fraction(1, 4), Fraction(1, 2), False),
        (Fraction(1, 4), Fraction(7, 10), False),
        (Fraction(1, 2), Fraction(3, 5), False),
        (Fraction(1, 2), Fraction(9, 10), False),
        (Fraction(1), Fraction(1), False),      # super-unit boundary alpha = 1 at tau = 1
        (Fraction(1), Fraction(6, 5), False),   # super-unit inertia alpha > 1!
        (Fraction(1), Fraction(7, 5), False),   # super-unit inertia alpha = 1.4!
        (Fraction(2), Fraction(2), False),      # super-unit inertia alpha = 2!
    ])

    for tau, a, is_opt in skew_cases:
        D_skew = 8 * a * (1 + tau) - (1 + a) ** 2
        require(D_skew > 0, f"D_skew <= 0 at tau={tau}, a={a}")
        q_sq = 8 * a * a / D_skew
        require(Fraction(0) < q_sq < Fraction(1), f"q_sq not in (0,1) at tau={tau}, a={a}: {q_sq}")
        # Verify c_*^2 <= 1
        c_star_sq = q_sq * (1 + a) ** 2 / (16 * a * a)
        require(c_star_sq <= Fraction(1), f"Not in skew regime (c_*^2={c_star_sq}) at tau={tau}, a={a}")

        if is_opt:
            expected_opt = Fraction(1) / ((1 + tau) * (1 + 2 * tau))
            require(q_sq == expected_opt, f"Optimal q^2 mismatch at tau={tau}: {q_sq} != {expected_opt}")
            require(q_sq < Fraction(1) / ((1 + tau) ** 2), "Optimal iPPA must strictly beat non-inertial PPA")

        # Exact rational Lyapunov matrix P_skew (15)
        P_skew = [
            [(1 + a) ** 2 / (4 * a) + a / q_sq, -(1 + a) / 2],
            [-(1 + a) / 2, a],
        ]
        det_P = P_skew[0][0] * P_skew[1][1] - P_skew[0][1] * P_skew[1][0]
        require(det_P == a * a / q_sq and det_P > 0, "det(P_skew) mismatch")
        check_psd_exact(P_skew, expected_rank=2, label=f"Thm2 P_skew({tau},{a})")

        # Exact rank-1 Gram matrix M(P_skew; q_sq) matching (16)
        M = build_ippa_M_3x3(P_skew, a, tau, q_sq)
        v = [Fraction(1), -q_sq * (1 + a) / (2 * a), q_sq]
        coeff = a / q_sq
        rank1 = [[coeff * v[i] * v[j] for j in range(3)] for i in range(3)]
        require(M == rank1, f"Eq. (16) exact rank-1 identity failed at tau={tau}, a={a}")
        check_psd_exact(M, expected_rank=1, label=f"Thm2 M_skew({tau},{a})")

        # Exact tightness negative control 1: shrinking q_sq by eps breaks M >= 0
        eps = Fraction(1, 1000000)
        M_tight = build_ippa_M_3x3(P_skew, a, tau, q_sq - eps)
        require(not is_psd_exact(M_tight), f"Negative control failed: M(q^2 - eps) unexpectedly PSD at ({tau},{a})")

        # Exact tightness negative control 2: at exact t_*^2 = (1+a)^2 * (1 - c_*^2) / (4 * q_sq),
        # scaled Schur-Cohn Delta_2(t_*^2; q_sq) == 0 and Delta_2(t_*^2; q_sq - eps) < 0!
        t_star_sq = (1 + a) ** 2 * (1 - c_star_sq) / (4 * q_sq)
        require(t_star_sq >= 0, "t_*^2 must be nonnegative")
        d1_at, d2_at = schur_cohn_scaled_delta2(a, Fraction(1), tau, t_star_sq, q_sq)
        require(d2_at == 0 and d1_at > 0, f"Exact boundary Delta_2(t_*) != 0 at ({tau},{a}): d1={d1_at}, d2={d2_at}")
        _, d2_below = schur_cohn_scaled_delta2(a, Fraction(1), tau, t_star_sq, q_sq - eps)
        require(d2_below < 0, f"Tightness negative control failed: Delta_2(t_*; q^2-eps) >= 0 at ({tau},{a})")

    # 2(a) Real branch: construct exact rational triples (tau, alpha, z) solving
    # (1+tau)*z^2 - (1+alpha)*z + alpha = 0, plus exact rational transition point alpha = alpha_trans(tau)!
    # Parameterize: pick z in (-1, 1)\{0} and alpha, solve tau = ((1+alpha)*z - alpha)/z^2 - 1.
    real_cases = [
        # (alpha, z) -> tau = ((1+a)*z - a)/z^2 - 1
        (Fraction(1, 5), Fraction(2, 3)),    # EXACT transition point! tau = 7/20, (1+a)*z = 4/5 = 4*a (rank 1!)
        (Fraction(1, 10), Fraction(4, 5)),   # positive inertia, real branch interior (rank 2)
        (Fraction(0), Fraction(2, 3)),       # zero inertia (non-inertial PPA, tau = 1/2)
        (Fraction(-1, 4), Fraction(4, 5)),   # negative inertia, z > 0
        (Fraction(-1, 2), Fraction(4, 5)),   # negative inertia, z > 0
        (Fraction(-1), Fraction(1, 2)),      # alpha = -1, tau = 3
        (Fraction(-6, 5), Fraction(-4, 5)),  # alpha < -1, negative dominant root z < 0!
    ]
    for a, z in real_cases:
        tau = ((1 + a) * z - a) / (z * z) - 1
        require(tau > 0, f"Real case tau <= 0 for a={a}, z={z}")
        # Verify z is the dominant root (larger modulus) of (1+tau)z^2 - (1+a)z + a = 0
        require((1 + tau) * z * z - (1 + a) * z + a == 0, "Characteristic eq mismatch")
        other_root = a / ((1 + tau) * z)
        require(abs(z) >= abs(other_root) and abs(z) < Fraction(1), f"z not dominant contracting root: z={z}, other={other_root}")
        require((1 + a) * z >= 4 * a, f"Not in real branch: (1+a)z < 4a at a={a}, z={z}")

        P_real = [
            [1 + tau + (1 + a) / (2 * z), -(1 + a) / 2],
            [-(1 + a) / 2, (1 + a) * z / 2 - a],
        ]
        check_psd_exact(P_real, expected_rank=2, label=f"Thm2 P_real({tau},{a})")
        M = build_ippa_M_3x3(P_real, a, tau, z * z)
        exp_rank = 1 if ((1 + a) * z == 4 * a or a == Fraction(-1)) else 2
        check_psd_exact(M, expected_rank=exp_rank, label=f"Thm2 M_real({tau},{a})")
        # Nullvector check: M @ [z, 1, 1/z]^T == 0
        nv = [z, Fraction(1), Fraction(1) / z]
        for row in M:
            dot = sum((row[j] * nv[j] for j in range(3)), Fraction(0))
            require(dot == 0, f"Nullvector check failed at a={a}, z={z}")
        # Negative control: tightening q^2 to z^2 - eps breaks M >= 0 and gives Schur-Cohn Delta_2 < 0 at t = 0
        eps = Fraction(1, 1000000)
        require(not is_psd_exact(build_ippa_M_3x3(P_real, a, tau, z * z - eps)), "Real branch M negative control failed")
        d1_below, d2_below = schur_cohn_scaled_delta2(a, Fraction(1), tau, Fraction(0), z * z - eps)
        require(d1_below < 0 or d2_below < 0, f"Real branch Schur-Cohn negative control failed at a={a}, tau={tau}")

    # 2(c) Exact boundary failure at tau = 1/2, alpha_max(1/2) = 1 (rational boundary!)
    # At tau = 1/2, alpha = 1: q = 1, c_* = 1/2, t_*^2 = 3/4 -> exact unit-circle eigenvalues!
    d1_bnd, d2_bnd = schur_cohn_scaled_delta2(Fraction(1), Fraction(1), Fraction(1, 2), Fraction(3, 4), Fraction(1))
    require(d2_bnd == 0 and d1_bnd > 0, f"Boundary tau=1/2, alpha=1 unit-circle check failed: d1={d1_bnd}, d2={d2_bnd}")
    # Slightly above alpha_max(1/2) = 1 (e.g. alpha = 11/10): exponential divergence at t = 4/5!
    _, d2_out = schur_cohn_scaled_delta2(Fraction(11, 10), Fraction(1), Fraction(1, 2), Fraction(16, 25), Fraction(1))
    require(d2_out < 0, "Expected divergence for tau=1/2, alpha=11/10 > 1")
    norm_sq_out = simulate_ripa_2d(Fraction(11, 10), Fraction(1), Fraction(1, 2), Fraction(4, 5), 180)
    require(norm_sq_out > Fraction(100), f"Expected blowup at tau=1/2, alpha=11/10, got {norm_sq_out}")

    # Lower boundary alpha_min(tau) = -1 - tau/2: check z = -1 is exact root on A = mu*I, and below diverges!
    for tau in [Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2)]:
        a_min = -1 - tau / 2
        require((1 + tau) * (-1) ** 2 - (1 + a_min) * (-1) + a_min == 0, "alpha_min root z=-1 failed")
        _, d2_low = schur_cohn_scaled_delta2(a_min - Fraction(1, 10), Fraction(1), tau, Fraction(0), Fraction(1))
        require(d2_low < 0, f"Expected divergence below alpha_min at tau={tau}")

    print("  Theorem 2: ALL checks passed (skew rank-1, real rank-2, exact transition, optimal alpha*, super-unit inertia, tightness negative controls).")


def verify_theorem_3():
    print("--- Verifying Theorem 3: Joint (alpha, rho) minimax optimality & uniqueness of pure over-relaxation ---")

    # 3(c) Exact zero-slack identity (22) and strict contraction hierarchy across tau
    for tau in [Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(5)]:
        rho_star = 2 * (1 + tau) / (1 + 2 * tau)
        q_or_sq = Fraction(1) / ((1 + 2 * tau) ** 2)
        q_ippa_sq = Fraction(1) / ((1 + tau) * (1 + 2 * tau))
        q_ppa_sq = Fraction(1) / ((1 + tau) ** 2)
        require(q_or_sq < q_ippa_sq < q_ppa_sq, f"Hierarchy failed at tau={tau}")

        # Build 3x3 Gram matrix for ||x_k||^2 * q_or^2 - ||x_{k+1}||^2 + 2*lam*((1+tau)||z_k||^2 - <x_k, z_k>)
        # With P = diag(1, 0), alpha = 0, rho = rho_star, lam = 2*(1+tau)/(1+2*tau)^2 -> M == 0 identically!
        P_or = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
        lam_or = 2 * (1 + tau) / ((1 + 2 * tau) ** 2)
        M_or = build_ripa_gram_M(P_or, Fraction(0), rho_star, tau, q_or_sq, lam_or)
        zero_3x3 = [[Fraction(0) for _ in range(3)] for _ in range(3)]
        require(M_or == zero_3x3, f"Zero-slack identity (22) failed at tau={tau}: {M_or}")

        # 3(a)-(b) Exact rational negative controls: EVERY tested (alpha != 0, rho) fails to achieve q = 1/(1+2*tau)
        # Specifically, for each (alpha != 0, rho), we exhibit an explicit rational t_sq >= 0 (or r=0 limit)
        # where scaled Schur-Cohn Delta_2(t_sq; q_or_sq) < 0, proving spectral radius > 1/(1+2*tau)!
        q_sq = q_or_sq
        probe_t_sq = [
            Fraction(0),
            Fraction(1, 100),
            Fraction(1, 16),
            Fraction(1, 4),
            Fraction(1),
            Fraction(4),
            Fraction(25),
            Fraction(400),
            Fraction(10000),
        ]
        for a in [Fraction(-1, 5), Fraction(-1, 20), Fraction(1, 20), Fraction(1, 5), Fraction(1, 3)]:
            for drho in [Fraction(-1, 5), Fraction(-1, 20), Fraction(0), Fraction(1, 20), Fraction(1, 5)]:
                rho = rho_star + drho
                violated = False
                for t_sq in probe_t_sq:
                    d1, d2 = schur_cohn_scaled_delta2(a, rho, tau, t_sq, q_sq)
                    if d1 < 0 or d2 < 0:
                        violated = True
                        break
                require(violated, f"Unexpectedly no violation at tau={tau}, a={a}, rho={rho}")

    print("  Theorem 3: ALL checks passed (zero-slack identity, strict hierarchy, 150/150 nonzero-inertia negative controls strictly worse than 1/(1+2*tau)).")


def verify_theorem_4():
    print("--- Verifying Theorem 4: Exact Pythagorean rational cyclic-monotonicity dichotomy ---")

    # Exact Pythagorean point: 7^2 + 24^2 = 25^2 => tau = 49/576
    tau = Fraction(49, 576)
    sqrt_tau = Fraction(7, 24)
    sqrt_1_plus_tau = Fraction(25, 24)
    require(sqrt_tau * sqrt_tau == tau, "sqrt(tau) mismatch")
    require(sqrt_1_plus_tau * sqrt_1_plus_tau == 1 + tau, "sqrt(1+tau) mismatch")

    beta = sqrt_tau / sqrt_1_plus_tau
    require(beta == Fraction(7, 25), f"Expected beta=7/25, got {beta}")
    alpha_nag = (1 - beta) / (1 + beta)
    require(alpha_nag == Fraction(9, 16), f"Expected alpha_NAG=9/16, got {alpha_nag}")

    # Nesterov Lyapunov contraction factor 1 - beta = 18/25 strictly beats OR-PPA 1/(1+2*tau)^2!
    nag_factor = 1 - beta
    or_factor = Fraction(1) / ((1 + 2 * tau) ** 2)
    require(nag_factor == Fraction(18, 25), "Expected 18/25")
    require(or_factor == Fraction(82944, 113569), f"Unexpected OR factor {or_factor}")
    require(nag_factor < or_factor, "NAG Lyapunov factor must strictly beat OR-PPA at tau=49/576")

    # Verify exact algebraic Nesterov Lyapunov cancellation identity for arbitrary vectors
    # (represented in 3-variable Gram form over (y_k - x_*, v_k - x_*, g_k) where g_k = gamma * grad f_gamma(y_k))
    # Recall gamma = 1 (by scaling), mu_env = beta^2, L_env = 1, x_k = (1+beta)*y_k - beta*v_k,
    # v_{k+1} = (1-beta)*v_k + beta*y_k - (1/beta)*g_k.
    # Verify exact quadratic identity:
    #   (mu_env/2)||v_{k+1}||^2 - (1-beta)*(mu_env/2)||v_k||^2
    #   - (beta*mu_env/2)||y_k||^2 + (1/2)||g_k||^2
    #   + <g_k, (1-beta)*(y_k - x_k) + beta*y_k>
    #   == - (beta*(1-beta)*mu_env/2)||v_k - y_k||^2 !
    # Notice: y_k - x_k = beta*(v_k - y_k), so (1-beta)*(y_k - x_k) + beta*y_k = beta*(1-beta)*v_k + beta^2*y_k!
    mu_env = beta * beta
    # Build 3x3 symmetric Gram matrix in basis (y_k, v_k, g_k)
    # v_{k+1} = beta*y_k + (1-beta)*v_k - (1/beta)*g_k
    c_v1 = [beta, 1 - beta, -Fraction(1) / beta]
    lhs_M = [[(mu_env / 2) * c_v1[i] * c_v1[j] for j in range(3)] for i in range(3)]
    # Subtract (1-beta)*(mu_env/2)*||v_k||^2
    lhs_M[1][1] -= (1 - beta) * (mu_env / 2)
    # Subtract (beta*mu_env/2)*||y_k||^2
    lhs_M[0][0] -= (beta * mu_env) / 2
    # Subtract (1/2)*||g_k||^2 (from smoothness -gamma/2 ||grad||^2)
    lhs_M[2][2] -= Fraction(1, 2)
    # Add <g_k, beta^2 * y_k + beta*(1-beta) * v_k>
    lhs_M[0][2] += (beta * beta) / 2
    lhs_M[2][0] += (beta * beta) / 2
    lhs_M[1][2] += (beta * (1 - beta)) / 2
    lhs_M[2][1] += (beta * (1 - beta)) / 2
    # Expected RHS: -(beta*(1-beta)*mu_env/2) * ||v_k - y_k||^2
    c_diff = [Fraction(-1), Fraction(1), Fraction(0)]
    rhs_M = [[-(beta * (1 - beta) * mu_env / 2) * c_diff[i] * c_diff[j] for j in range(3)] for i in range(3)]
    require(lhs_M == rhs_M, "Nesterov Moreau-envelope Lyapunov Gram identity failed")

    # Simultaneously verify catastrophic divergence on M_mu(R^2) at exact same (tau=49/576, alpha=9/16)!
    q_skew_sq = 8 * alpha_nag * alpha_nag / (8 * alpha_nag * (1 + tau) - (1 + alpha_nag) ** 2)
    require(q_skew_sq == Fraction(648, 625), f"Expected q_skew^2 = 648/625, got {q_skew_sq}")
    require(q_skew_sq > Fraction(1), "Must exceed 1 (divergence)")

    # Exact rational Schur-Cohn Delta_2 < 0 at rational t = 1/2, plus trajectory blowup from x_0 = x_{-1} = (1, 0)!
    t_wit = Fraction(1, 2)
    _, d2_div = schur_cohn_scaled_delta2(alpha_nag, Fraction(1), tau, t_wit * t_wit, Fraction(1))
    require(d2_div < 0, f"Expected Delta_2 < 0 at tau=49/576, alpha=9/16, t=1/2; got {d2_div}")
    norm_sq_div = simulate_ripa_2d(alpha_nag, Fraction(1), tau, t_wit, 240)
    require(norm_sq_div > Fraction(1000), "Expected exponential blowup > 1000")

    print("  Theorem 4: ALL checks passed (exact Pythagorean witness tau=49/576, alpha=9/16: NAG 18/25 < OR-PPA vs M_mu blowup q^2=648/625 > 1).")


def main():
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    print("\nALL EXACT RATIONAL VERIFICATION CHECKS PASSED (0 floats, 0 asserts, 100% Fraction arithmetic).")


if __name__ == "__main__":
    main()
