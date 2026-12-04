"""Exact rational arithmetic verification for Tseng (2000) FBF & Korpelevich EG theorems.

Pure Python 3 stdlib only (fractions.Fraction and exact integers).
Zero floating-point or complex arithmetic; zero assert statements (all checks
raise RuntimeError so execution under `python3 -I -O verify.py` runs 100% of checks).
"""

from fractions import Fraction


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def mat_mul_2x2(A, B):
    return (
        (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
        (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
    )


def mat_vec_2(A, x):
    return (A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1])


def mat_inv_2x2(A):
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    require(det != 0, "Singular 2x2 matrix")
    return (
        (A[1][1] / det, -A[0][1] / det),
        (-A[1][0] / det, A[0][0] / det),
    )


def mat_transpose_2x2(A):
    return ((A[0][0], A[1][0]), (A[0][1], A[1][1]))


def norm2_vec2(x):
    return x[0] * x[0] + x[1] * x[1]


def verify_thm1_and_thm2():
    """Verify exact 2-square SOS/LDL^T identities, 1D C^{1,1} witness, optimal
    Regime-I over-relaxation, classical gap, normal-linear gap, and negative controls."""
    grid = [
        (Fraction(0), Fraction(1, 5), Fraction(1), Fraction(1, 2), Fraction(1)),
        (Fraction(1, 5), Fraction(0), Fraction(1), Fraction(7, 10), Fraction(1)),
        (Fraction(3, 10), Fraction(1, 5), Fraction(2), Fraction(1, 3), Fraction(1)),
        (Fraction(0), Fraction(4, 5), Fraction(1), Fraction(4, 5), Fraction(1)),
        (Fraction(3, 2), Fraction(0), Fraction(1), Fraction(1, 2), Fraction(1)),
        (Fraction(0), Fraction(1, 1), Fraction(1), Fraction(1, 2), Fraction(1)),
        (Fraction(0), Fraction(1, 5), Fraction(1), Fraction(1, 2), Fraction(3, 5)),
        (Fraction(0), Fraction(1, 5), Fraction(1), Fraction(1, 2), Fraction(6, 5)),
        (Fraction(0), Fraction(1, 5), Fraction(1), Fraction(1, 2), Fraction(24, 19)),
        (Fraction(3, 10), Fraction(1, 5), Fraction(2), Fraction(1, 3), Fraction(9, 8)),
        (Fraction(1, 4), Fraction(1, 4), Fraction(1), Fraction(1, 2), Fraction(6, 5)),
        (Fraction(1, 50), Fraction(0), Fraction(1), Fraction(5, 6), Fraction(66, 61)),
    ]

    for mu_A, mu_B, L, g, lam in grid:
        mu = mu_A + mu_B
        u = g * L
        v = g * mu
        require(0 < u < 1 and v > 0 and 0 <= mu_B <= L, "Invalid parameter point")
        alpha = (1 - u) / (1 - u + v)
        lam_crit = 2 * (1 - u + v) / (1 - u * u + 2 * v)
        require(1 < lam_crit < 2, f"lam_crit out of (1,2): {lam_crit}")
        require(lam <= lam_crit, f"lam={lam} exceeds lam_crit={lam_crit}")

        rho = 1 - lam * v * (1 - u) / (1 - u + v)
        require(0 < rho < 1, f"rho out of (0,1): {rho}")
        require(rho - lam * u > 0, f"rho - lam*u <= 0: {rho - lam * u}")

        # Exact 3x3 SOS matrix S in basis (x0, y0, d)
        S = (
            (rho * rho - (1 - lam) ** 2 - lam * rho * u, -lam * (1 - lam) - lam * rho * (1 - u), -g * lam * (1 - lam)),
            (-lam * (1 - lam) - lam * rho * (1 - u), lam * rho * (2 + 2 * v - u) - lam * lam, g * lam * (rho - lam)),
            (-g * lam * (1 - lam), g * lam * (rho - lam), g * lam * (rho - lam * u) / L),
        )

        # Verify S equals the explicit 2-square decomposition in eq. (6)
        d1 = g * lam * (rho - lam * u) / L
        v1 = (-L * (1 - lam) / (rho - lam * u), L * (rho - lam) / (rho - lam * u), Fraction(1))
        d2 = (lam * rho / (rho - lam * u)) * (2 * (1 - u + v) - lam * (1 - u * u + 2 * v))
        v2 = (-alpha, Fraction(1), Fraction(0))
        require(d1 > 0 and d2 >= 0, f"Invalid SOS pivots d1={d1}, d2={d2}")
        for i in range(3):
            for j in range(3):
                rebuilt = d1 * v1[i] * v1[j] + d2 * v2[i] * v2[j]
                require(S[i][j] == rebuilt, f"Thm 1/2 SOS mismatch at ({i},{j}): {S[i][j]} vs {rebuilt}")

        # Verify exact null vector w = (1, alpha, L*(1-alpha))
        w = (Fraction(1), alpha, L * (1 - alpha))
        for i in range(3):
            sw_i = S[i][0] * w[0] + S[i][1] * w[1] + S[i][2] * w[2]
            require(sw_i == 0, f"Null vector check failed at row {i}: {sw_i}")

        # Verify eq. (8) simplified form when lam == 1
        if lam == 1:
            d1_s = g * (1 - u) ** 2 / (L * (1 - u + v))
            v1_s = (Fraction(0), -v * L / (1 - u), Fraction(1))
            d2_s = rho * (1 - u + v)
            require(d1 == d1_s and v1 == v1_s and d2 == d2_s, "Eq. (8) mismatch at lam=1")

            # Verify exact classical bound gap eq. (9)
            rho_class_sq = (1 - u * u + 2 * u * u * v) / (1 - u * u + 2 * v)
            gap_class = v * v * (1 - u) ** 4 / ((1 - u * u + 2 * v) * (1 - u + v) ** 2)
            require(rho_class_sq - rho * rho == gap_class and gap_class > 0, "Classical gap eq. (9) failed")

            # Verify exact normal-linear gaps eq. (10) when mu_A == 0 and mu_B < L
            if mu_A == 0 and mu_B < L:
                g_mu = v * v * (u - v) / (1 - u + v)
                g_L = (1 - u) ** 2 * (u - v) / (1 - u + v)
                require(rho - (1 - v + v * v) == g_mu and g_mu > 0, "Normal-linear mu-gap failed")
                require(rho - (1 - u + u * u) == g_L and g_L > 0, "Normal-linear L-gap failed")

        # Verify 1D C^{1,1} witness eq. (7) attains exact contraction rho
        def B_1d(x):
            if x > alpha:
                return mu_B * alpha + L * (x - alpha)
            if x < -alpha:
                return -mu_B * alpha + L * (x + alpha)
            return mu_B * x

        x0 = Fraction(1)
        b0 = B_1d(x0)
        # J_{g A}(z) = z / (1 + g mu_A)
        y0 = (x0 - g * b0) / (1 + g * mu_A)
        require(y0 == alpha, f"1D witness y0={y0} != alpha={alpha}")
        by = B_1d(y0)
        x1 = (1 - lam) * x0 + lam * (y0 + g * (b0 - by))
        require(x1 == rho * x0, f"1D witness x1={x1} != rho={rho}")
        # Check slope bounds on all pairs among {0, y0, x0}
        for xa, xb in ((Fraction(0), y0), (Fraction(0), x0), (y0, x0)):
            slope = (B_1d(xb) - B_1d(xa)) / (xb - xa)
            require(mu_B <= slope <= L, f"1D witness slope {slope} outside [{mu_B}, {L}]")

    # Verify optimal Regime-I closed forms on rational s = sqrt(2*q)
    for s in (Fraction(1, 5), Fraction(1, 2), Fraction(2, 3), Fraction(1, 1), Fraction(3, 2)):
        q = s * s / 2
        u_opt = Fraction(1) / (1 + s)
        v_opt = q * u_opt
        lam_opt = 2 * (1 - u_opt + v_opt) / (1 - u_opt * u_opt + 2 * v_opt)
        lam_closed = 1 + s / (2 + 2 * s + s * s)
        require(lam_opt == lam_closed, f"Optimal lam** mismatch: {lam_opt} vs {lam_closed}")
        rho_opt = 1 - lam_opt * v_opt * (1 - u_opt) / (1 - u_opt + v_opt)
        rho_closed = (1 + s) / (1 + s + q)
        require(rho_opt == rho_closed, f"Optimal rho** mismatch: {rho_opt} vs {rho_closed}")
        # Compare against unrelaxed optimal (when sqrt(q) is rational too, check directly; in general compare squared/algebraically)
        # rho_FBF* = 1 - q / (1 + sqrt(q))^2; since (1 + sqrt(2q) + q) < (1 + 2 sqrt(q) + q) <=> sqrt(2) < 2 <=> 2 < 4!
        # Also verify optimality against nearby perturbations u_opt +/- eps
        for du in (Fraction(-1, 1000), Fraction(1, 1000)):
            u_p = u_opt + du
            if 0 < u_p < 1:
                v_p = q * u_p
                rho_p = (1 - u_p * u_p + 2 * u_p * v_p) / (1 - u_p * u_p + 2 * v_p)
                require(rho_p > rho_opt, f"u** not strict minimum at s={s}")

    # Verify Theorem 2(3) universal strict contraction on (0, Lambda) and matching A = N_{0} ceiling
    for u, vB, vA in (
        (Fraction(1, 2), Fraction(0), Fraction(1, 5)),
        (Fraction(1, 2), Fraction(1, 10), Fraction(0)),
        (Fraction(7, 10), Fraction(7, 50), Fraction(1, 5)),
    ):
        v = vA + vB
        lam_max = 2 * (1 - vB) / (1 - 2 * vB + u * u)
        require(lam_max > 1, f"Lambda must exceed 1: {lam_max}")
        require((2 - lam_max) + 2 * (lam_max - 1) * vB - lam_max * u * u == 0, "Lambda identity failed")
        for lam_in in (Fraction(1, 2), (1 + lam_max) / 2, lam_max - Fraction(1, 100)):
            a_coef = 2 * lam_in * v
            b_coef = lam_in * (lam_max - lam_in) * (1 - u) ** 2
            rho2_univ = 1 - (a_coef * b_coef) / (a_coef + b_coef)
            require(0 < rho2_univ < 1, f"Universal ceiling contraction failed: {rho2_univ}")
        ratio_at_max = (1 - lam_max) ** 2 + 2 * lam_max * (1 - lam_max) * vB + (lam_max * u) ** 2
        require(ratio_at_max == 1, f"A=N_0 ceiling mismatch: {ratio_at_max}")
        lam_above = lam_max + Fraction(1, 100)
        ratio_above = (1 - lam_above) ** 2 + 2 * lam_above * (1 - lam_above) * vB + (lam_above * u) ** 2
        require(ratio_above > 1, "Negative control: lam > lam_max must expand")
        if vB > 0:
            require(lam_max > Fraction(2) / (1 + u * u), "vB > 0 must enlarge stability ceiling")

    # Verify Remark 2.1: at mu_A = 0, mu_B = L, u = 1/2, 1D rate 1 - lam/4 stays exact up to lam = 8/3 > lam_crit = 8/7
    u_r, v_r = Fraction(1, 2), Fraction(1, 2)
    lam_crit_r = 2 * (1 - u_r + v_r) / (1 - u_r * u_r + 2 * v_r)
    require(lam_crit_r == Fraction(8, 7), f"Remark 2.1 lam_crit mismatch: {lam_crit_r}")
    for lam_r in (Fraction(8, 7), Fraction(2, 1), Fraction(8, 3)):
        rho_1d = 1 - lam_r * v_r * (1 - u_r) / (1 - u_r + v_r)
        exact_rate = max(abs(1 - lam_r / 2), abs(1 - lam_r / 4))
        require(rho_1d == exact_rate, f"Remark 2.1 mismatch at lam={lam_r}: {rho_1d} vs {exact_rate}")

    # Negative control 1: lam > lam_crit makes R11 < 0 in Regime-I certificate
    u, v = Fraction(1, 2), Fraction(1, 10)
    lam_crit = 2 * (1 - u + v) / (1 - u * u + 2 * v)
    lam_bad = lam_crit + Fraction(1, 100)
    rho_bad = 1 - lam_bad * v * (1 - u) / (1 - u + v)
    R11_bad = (lam_bad * rho_bad / (rho_bad - lam_bad * u)) * (2 * (1 - u + v) - lam_bad * (1 - u * u + 2 * v))
    require(R11_bad < 0, "Negative control failed: lam > lam_crit should break Regime-I PSD")

    # Negative control 2: gamma > 1/L expands on 1D linear B(x) = L x, A = 0
    for u_big in (Fraction(101, 100), Fraction(3, 2)):
        x1_lin = 1 - u_big + u_big * u_big
        require(x1_lin > 1, "Negative control failed: gamma > 1/L must expand")

    return len(grid)


def verify_thm3a_and_thm3b():
    """Verify exact 3-square SOS identity for Proximal EG (mu_A = 0, mu_B > 0) and
    exact 2-square SOS identity + polynomial dominance + beyond-1/L contraction for mu_A > 0."""
    # Theorem 3(a): mu_A = 0, mu_B > 0
    cases_3a = [
        (Fraction(1, 5), Fraction(1), Fraction(1, 2)),
        (Fraction(1, 5), Fraction(1), Fraction(9, 10)),
        (Fraction(4, 5), Fraction(1), Fraction(4, 5)),
        (Fraction(1, 1), Fraction(1), Fraction(99, 100)),
        (Fraction(1, 100), Fraction(3), Fraction(1, 4)),
    ]
    for mu, L, g in cases_3a:
        u, v = g * L, g * mu
        rho = (1 - u + u * v) / (1 - u + v)
        alpha = (1 - u) / (1 - u + v)
        c1 = rho
        cm = rho * (1 - u) / u
        t = g * rho / L

        S = (
            (rho * rho - rho * u, -rho * (1 - u), Fraction(0), Fraction(0)),
            (-rho * (1 - u), 2 * c1 * (1 + v) + 2 * cm - rho * u, -c1 - 2 * cm, g * (c1 + cm)),
            (Fraction(0), -c1 - 2 * cm, 2 * c1 + 2 * cm - 1, -g * (c1 + cm)),
            (Fraction(0), g * (c1 + cm), -g * (c1 + cm), t),
        )
        # Explicit 3-square decomposition eq. (17)
        p0, v0 = rho * (rho - u), (Fraction(1), -Fraction(1) / alpha, Fraction(0), Fraction(0))
        p1, v1 = rho / u, (Fraction(0), Fraction(-1), Fraction(1), -g)
        p2, v2 = (rho - u) / u, (Fraction(0), -rho / alpha, Fraction(1), Fraction(0))
        require(p0 > 0 and p1 > 0 and p2 > 0, "Thm 3(a) nonpositive pivot")
        for i in range(4):
            for j in range(4):
                rebuilt = p0 * v0[i] * v0[j] + p1 * v1[i] * v1[j] + p2 * v2[i] * v2[j]
                require(S[i][j] == rebuilt, f"Thm 3(a) SOS mismatch at ({i},{j})")

    # Theorem 3(b): mu_A > 0, mu_B = 0 (including gamma*L >= 1!)
    cases_3b = [
        (Fraction(1, 5), Fraction(1), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(1), Fraction(2, 5)),
        (Fraction(1, 2), Fraction(1), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(1), Fraction(4, 5)),
        (Fraction(1, 2), Fraction(1), Fraction(1, 1)),   # gamma = 1/L (beyond FBF!)
        (Fraction(1, 2), Fraction(1), Fraction(6, 5)),   # gamma > 1/L (still contracts!)
        (Fraction(2, 1), Fraction(1), Fraction(5, 1)),   # mu_A > sqrt(2)*L, huge step!
        (Fraction(2, 1), Fraction(1), Fraction(100, 1)), # mu_A > sqrt(2)*L, massive step!
    ]
    for mu_A, L, g in cases_3b:
        a, u = g * mu_A, g * L
        require(u < 1 + a, "Step size violates u < 1 + a")
        rho2 = (1 + a - u * u * (1 - a)) / ((1 + a) * ((1 + a) ** 2 - u * u))
        c = Fraction(1) / (1 + a)
        t = g * g / ((1 + a) ** 2)

        S = (
            (rho2 - t * L * L, t * L * L - c, Fraction(0), Fraction(0)),
            (t * L * L - c, 2 * c * (1 + a) - t * L * L, -c * (1 + a), g * c),
            (Fraction(0), -c * (1 + a), 2 * c * (1 + a) - 1, -g * c),
            (Fraction(0), g * c, -g * c, t),
        )
        v1 = (Fraction(0), Fraction(-1), Fraction(1), -g / (1 + a))
        d2 = 1 - u * u / ((1 + a) ** 2)
        alp = (1 + a - u * u) / ((1 + a) ** 2 - u * u)
        v2 = (-alp, Fraction(1), Fraction(0), Fraction(0))
        require(d2 > 0, "Thm 3(b) nonpositive second pivot")
        for i in range(4):
            for j in range(4):
                rebuilt = v1[i] * v1[j] + d2 * v2[i] * v2[j]
                require(S[i][j] == rebuilt, f"Thm 3(b) SOS mismatch at ({i},{j})")

        # Verify contraction equivalence (15): rho2 < 1 <=> 2 u^2 < (1+a)(2+a)
        require((rho2 < 1) == (2 * u * u < (1 + a) * (2 + a)), "Contraction equivalence (15) failed")
        if u < 1:
            fbf2 = ((1 - u + a * u) / (1 - u + a)) ** 2
            require(rho2 < fbf2, f"ProxEG not strictly better than FBF at a={a}, u={u}")

    # Exact bivariate polynomial proof of rho_ProxEG^2 < rho_FBF^2 for ALL a > 0, u in (0, 1)
    def poly_mul(p, q):
        r = {}
        for (i1, j1), c1 in p.items():
            for (i2, j2), c2 in q.items():
                k = (i1 + i2, j1 + j2)
                r[k] = r.get(k, 0) + c1 * c2
        return {k: val for k, val in r.items() if val != 0}

    def poly_sub(p, q):
        r = dict(p)
        for k, val in q.items():
            r[k] = r.get(k, 0) - val
        return {k: val for k, val in r.items() if val != 0}

    one = {(0, 0): 1}
    one_a = {(0, 0): 1, (1, 0): 1}
    one_t = {(0, 0): 1, (0, 1): 1}
    p1t = {(0, 1): 1, (1, 0): 1}             # t + a
    p3t = poly_sub(poly_mul(poly_mul(one_a, one_a), poly_mul(one_t, one_t)), one)
    q1t = {(0, 1): 1, (1, 0): 1, (1, 1): 1}  # t + a + a*t
    q2t = poly_sub(poly_mul(one_a, poly_mul(one_t, one_t)), {(0, 0): 1, (1, 0): -1})
    Dt = poly_sub(poly_mul(poly_mul(p1t, p1t), poly_mul(one_a, p3t)), poly_mul(poly_mul(q1t, q1t), q2t))
    expected_Dt = {
        (2, 2): 3, (2, 3): 2,
        (3, 1): 6, (3, 2): 9, (3, 3): 4,
        (4, 0): 3, (4, 1): 8, (4, 2): 7, (4, 3): 2,
        (5, 0): 1, (5, 1): 2, (5, 2): 1,
    }
    require(Dt == expected_Dt, f"Polynomial D(a,t) mismatch: {Dt}")
    require(all(c > 0 for c in Dt.values()), "Nonpositive polynomial coefficient in D(a,t)")

    # Negative control: at u >= 1 + a, Theorem 3(b) pivot d2 <= 0
    a_nc, u_nc = Fraction(1, 2), Fraction(3, 2)
    require(1 - u_nc * u_nc / ((1 + a_nc) ** 2) == 0, "Negative control boundary u = 1 + a failed")

    # Open Question 2: exact rational proof that (14) is NOT tight for the 3-point subdifferential
    # (pairwise-plus-3-cyclic, i.e., including eq. (11)) PEP SDP at a=1, u=9/10
    a_gap, u_gap = Fraction(1), Fraction(9, 10)
    rho2_gap = (1 + a_gap - u_gap * u_gap * (1 - a_gap)) / ((1 + a_gap) * ((1 + a_gap) ** 2 - u_gap * u_gap))
    k_gap = (1 + a_gap - u_gap * u_gap) / ((1 + a_gap) ** 2 - u_gap * u_gap)
    d_par_gap = ((rho2_gap - k_gap * k_gap - (u_gap * (1 - k_gap)) ** 2 / ((1 + a_gap) ** 2)) * (1 + a_gap)) / (2 * k_gap)
    d_perp_sq_gap = (u_gap * (1 - k_gap)) ** 2 - d_par_gap * d_par_gap
    x1_perp_sq_gap = d_perp_sq_gap / ((1 + a_gap) ** 2)
    rem_x1 = (k_gap + d_par_gap / (1 + a_gap)) * (1 - k_gap - d_par_gap / (1 + a_gap)) - x1_perp_sq_gap - a_gap * rho2_gap
    require(k_gap == Fraction(119, 319) and d_perp_sq_gap == Fraction(81, 319), "Open Q2 witness mismatch")
    require(rem_x1 == -2 * x1_perp_sq_gap, f"Open Q2 strong-monotonicity remainder mismatch: {rem_x1}")
    # Strong monotonicity of A at (x1, 0) forces ||gamma b_y||^2 >= (2 ||x1_perp||)^2 = d_perp_sq_gap,
    # contradicting L-Lipschitzness of B at (y0, 0): ||gamma b_y||^2 <= u^2 k^2.
    lip_ub = (u_gap * k_gap) ** 2
    require(lip_ub == Fraction(1147041, 10176100) and lip_ub < d_perp_sq_gap, "Open Q2 strict gap contradiction failed")

    return len(cases_3a), len(cases_3b)


def verify_thm3c():
    """Verify all-gamma exponential divergence of resolvent EG vs geometric convergence
    of Tseng FBF, strongly monotone divergence witness, and exact cocoercive cubic."""
    I = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
    J = ((Fraction(0), Fraction(-1)), (Fraction(1), Fraction(0)))

    # 1. All-gamma divergence on A = -(1 - delta)*L*J, B = L*J (L = 1)
    # Test across 5 orders of magnitude of step size u = gamma*L (including u = 1/100!)
    all_gamma_cases = [
        (Fraction(1, 100), Fraction(1, 20000)),
        (Fraction(1, 10), Fraction(1, 200)),
        (Fraction(1, 2), Fraction(1, 4)),
        (Fraction(9, 10), Fraction(1, 2)),
        (Fraction(99, 100), Fraction(1, 2)),
        (Fraction(3, 2), Fraction(1, 2)),  # also holds for u > 1
    ]
    for u, delta in all_gamma_cases:
        alpha = (1 - delta) * u
        # 2x2 matrices: g*A = -alpha*J, g*B = u*J
        gA = ((Fraction(0), alpha), (-alpha, Fraction(0)))
        gB = ((Fraction(0), -u), (u, Fraction(0)))
        I_plus_gA = ((I[0][0] + gA[0][0], I[0][1] + gA[0][1]), (I[1][0] + gA[1][0], I[1][1] + gA[1][1]))
        I_minus_gB = ((I[0][0] - gB[0][0], I[0][1] - gB[0][1]), (I[1][0] - gB[1][0], I[1][1] - gB[1][1]))
        R = mat_inv_2x2(I_plus_gA)

        x0 = (Fraction(1), Fraction(0))
        y0 = mat_vec_2(R, mat_vec_2(I_minus_gB, x0))
        # Resolvent EG step: x1_eg = R (x0 - g B y0)
        gBy = mat_vec_2(gB, y0)
        x1_eg = mat_vec_2(R, (x0[0] - gBy[0], x0[1] - gBy[1]))
        r2_eg = norm2_vec2(x1_eg)
        r2_formula = 1 + (delta * u * u * (u * u * (4 - 6 * delta + 4 * delta ** 2 - delta ** 3) - delta)) / ((1 + alpha * alpha) ** 2)
        require(r2_eg == r2_formula, f"EG divergence formula mismatch at u={u}: {r2_eg} vs {r2_formula}")
        require(r2_eg > 1, f"EG failed to diverge at u={u}, delta={delta}: r2={r2_eg}")

        # Tseng FBF step: x1_fbf = y0 + g B x0 - g B y0
        gBx0 = mat_vec_2(gB, x0)
        x1_fbf = (y0[0] + gBx0[0] - gBy[0], y0[1] + gBx0[1] - gBy[1])
        r2_fbf = norm2_vec2(x1_fbf)
        fbf_formula = 1 - ((1 - u * u) * delta * delta * u * u) / (1 + alpha * alpha)
        require(r2_fbf == fbf_formula, f"FBF formula mismatch at u={u}: {r2_fbf} vs {fbf_formula}")
        if u < 1:
            require(r2_fbf < 1, f"FBF failed to contract at u={u}: r2={r2_fbf}")

    # 2. Strongly monotone divergence witness (exact Pythagorean triple: 20^2 + 99^2 = 101^2? Check: 400 + 9801 = 10201 = 101^2!)
    # Even smaller mu_B/L = 9/41? 81 + 1600 = 1681 = 41^2 (mu_B/L ~ 0.219 too big);
    # Use Pythagorean triple (20, 99, 101)? 20/101 ~ 0.198; use (13, 84, 85)? 13/85 ~ 0.153;
    # Use (2*m, m^2 - 1, m^2 + 1) with m = 20 => (40, 399, 401): mu_B/L = 40/401 ~ 0.09975, b/L = 399/401!
    mu_B = Fraction(40, 401)
    b = Fraction(399, 401)
    require(mu_B * mu_B + b * b == 1, "Pythagorean triple invalid")
    u_sm = Fraction(99, 100)
    a_sm = Fraction(1, 2)
    gA = ((Fraction(0), u_sm * a_sm), (-u_sm * a_sm, Fraction(0)))
    gB = ((u_sm * mu_B, -u_sm * b), (u_sm * b, u_sm * mu_B))
    R = mat_inv_2x2(((1 + gA[0][0], gA[0][1]), (gA[1][0], 1 + gA[1][1])))
    x0 = (Fraction(1), Fraction(0))
    gBx0 = mat_vec_2(gB, x0)
    y0 = mat_vec_2(R, (x0[0] - gBx0[0], x0[1] - gBx0[1]))
    gBy = mat_vec_2(gB, y0)
    x1_eg = mat_vec_2(R, (x0[0] - gBy[0], x0[1] - gBy[1]))
    x1_fbf = (y0[0] + gBx0[0] - gBy[0], y0[1] + gBx0[1] - gBy[1])
    require(norm2_vec2(x1_eg) > 1, f"Strongly monotone EG divergence witness failed: {norm2_vec2(x1_eg)}")
    require(norm2_vec2(x1_fbf) < 1, f"FBF failed to contract on strongly monotone witness: {norm2_vec2(x1_fbf)}")

    # 3. Exact cocoercive-quadratic expansion cubic u^3 - 2 u^2 + 4 u - 2 = 0
    def cubic(u):
        return u ** 3 - 2 * u * u + 4 * u - 2

    u_lo = Fraction(638896, 1000000)
    u_hi = Fraction(638897, 1000000)
    require(cubic(u_lo) < 0 and cubic(u_hi) > 0, "Cubic root bracket failed")

    # Verify exact polynomial identity for the O(t^4) coefficient of det(D(u, t))
    # on 6 distinct rationals (uniquely certifying the degree-4 polynomial identity):
    for u_test in (Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(7, 10), Fraction(1), Fraction(2)):
        c4 = 1 + 10 * u_test - 19 * u_test ** 2 + 8 * u_test ** 3 - 4 * u_test ** 4
        rhs = (1 - u_test) * (1 + 3 * u_test) - 4 * u_test * cubic(u_test)
        require(c4 == rhs, f"O(t^4) identity mismatch at u={u_test}: {c4} vs {rhs}")

    # Verify exact 2x2 matrix T_EG(u, t) for A = alpha*J, B = diag(0, L) across u < u_exp, u > u_exp, u = 1, and u > 1
    t_small = Fraction(1, 1000)
    for u, should_expand in (
        (Fraction(63, 100), False),
        (Fraction(64, 100), True),
        (Fraction(7, 10), True),
        (Fraction(1, 1), True),
        (Fraction(3, 2), True),
    ):
        q = 1 - u + u * u
        denom = (1 + t_small * t_small) ** 2
        T = (
            ((1 + (1 + u) * t_small * t_small) / denom, t_small * (q + t_small * t_small) / denom),
            (t_small * (u - 1 - t_small * t_small) / denom, (q + t_small * t_small) / denom),
        )
        # Check D = I - T^T T via Sylvester's criterion (D_00 > 0 and det(D) > 0 iff ||T||_2 < 1)
        TT = mat_mul_2x2(mat_transpose_2x2(T), T)
        D00 = 1 - TT[0][0]
        D01 = -TT[0][1]
        D11 = 1 - TT[1][1]
        detD = D00 * D11 - D01 * D01
        if should_expand:
            require(detD < 0 or D00 < 0 or D11 < 0, f"Expected ||T_EG||_2 > 1 at u={u}, got D00={D00}, D11={D11}, detD={detD}")
        else:
            require(D00 > 0 and detD > 0, f"Expected ||T_EG||_2 < 1 at u={u}, got D00={D00}, detD={detD}")

    return len(all_gamma_cases)


def verify_thm4():
    """Verify exact 2-step Lipschitz contradiction eq. (20) and mu_B = L sharpness."""
    cases = [
        (Fraction(0), Fraction(1, 5), Fraction(1), Fraction(1, 2)),
        (Fraction(0), Fraction(1, 5), Fraction(1), Fraction(7, 10)),
        (Fraction(1, 5), Fraction(0), Fraction(1), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(0), Fraction(1), Fraction(7, 10)),
        (Fraction(1, 10), Fraction(1, 10), Fraction(1), Fraction(1, 2)),
        (Fraction(1, 3), Fraction(1, 2), Fraction(2), Fraction(1, 3)),
    ]
    for mu_A, mu_B, L, g in cases:
        mu = mu_A + mu_B
        u, v = g * L, g * mu
        alpha = (1 - u) / (1 - u + v)
        rho1 = (1 - u + u * v) / (1 - u + v)
        b0_par = L * (1 - alpha) + mu_B * alpha
        by0_par = mu_B * alpha
        b1_par = rho1 * b0_par
        slope_lb = (b1_par - by0_par) / (rho1 - alpha)
        closed = L + ((1 - u) ** 2 * (L - mu_B)) / (g * L * (1 - u + v))
        require(slope_lb == closed, f"Thm 4 slope mismatch: {slope_lb} vs {closed}")
        require(slope_lb > L, f"Thm 4 failed to violate L: {slope_lb} <= {L}")

    # Degenerate boundary mu_B = L: exact equality rho_K = rho_1^K for K = 1..5
    for mu_A, L, g in ((Fraction(0), Fraction(1), Fraction(1, 2)), (Fraction(1, 2), Fraction(2), Fraction(1, 3))):
        mu_B = L
        mu = mu_A + mu_B
        rho1 = (1 - g * L + g * g * mu * L) / (1 - g * L + g * mu)
        x = Fraction(1)
        for k in range(1, 6):
            y = (x - g * L * x) / (1 + g * mu_A)
            x = y + g * (L * x - L * y)
            require(x == rho1 ** k, f"Boundary mu_B=L mismatch at step {k}")

    return len(cases)


def main():
    n12 = verify_thm1_and_thm2()
    n3a, n3b = verify_thm3a_and_thm3b()
    n3c = verify_thm3c()
    n4 = verify_thm4()
    print(
        f"ALL EXACT RATIONAL CHECKS PASSED: "
        f"Thm1/2={n12} grid pts + opt/ceiling/neg-controls, "
        f"Thm3a={n3a} pts, Thm3b={n3b} pts + 12-term exact poly, "
        f"Thm3c={n3c} all-gamma cases + SM witness + cubic, "
        f"Thm4={n4} 2-step cases + mu_B=L boundary."
    )


if __name__ == "__main__":
    main()
