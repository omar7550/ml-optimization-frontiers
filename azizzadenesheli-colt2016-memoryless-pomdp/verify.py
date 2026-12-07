#!/usr/bin/env python3
"""Exact rational (zero-float, zero-complex) verification for the resolution of
Azizzadenesheli, Lazaric & Anandkumar (COLT 2016):
'Open Problem: Approximate Planning of POMDPs in the class of Memoryless Policies'.

Uses Python stdlib only (fractions.Fraction, itertools, math.isqrt, math.comb).
Every linear solve, matrix power, LDL^T positivity check, stationary balance
verification, Bellman solve, and simplex lattice rounding test is performed in
exact rational arithmetic over Q.
"""

from fractions import Fraction
import itertools
import math


# ---------------------------------------------------------------------------
# Exact rational linear algebra primitives (stdlib Fraction only)
# ---------------------------------------------------------------------------

def solve_linear_system(A, b):
    """Solve A x = b over Q via exact rational Gaussian elimination with pivoting."""
    n = len(A)
    M = [[Fraction(A[i][j]) for j in range(n)] + [Fraction(b[i])] for i in range(n)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Singular matrix in exact rational linear solve")
        M[col], M[pivot] = M[pivot], M[col]
        piv_val = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= piv_val
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def mat_mul(A, B):
    """Exact rational matrix multiplication A @ B."""
    rows = len(A)
    inner = len(B)
    cols = len(B[0])
    out = [[Fraction(0) for _ in range(cols)] for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            aik = A[i][k]
            if aik == 0:
                continue
            row_out = out[i]
            row_b = B[k]
            for j in range(cols):
                row_out[j] += aik * row_b[j]
    return out


def mat_pow(A, exp):
    """Exact rational matrix exponentiation A^exp via binary exponentiation."""
    n = len(A)
    res = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    base = [[Fraction(A[i][j]) for j in range(n)] for i in range(n)]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul(res, base)
        e >>= 1
        if e > 0:
            base = mat_mul(base, base)
    return res


def mat_vec(A, v):
    """Exact rational matrix-vector product A v."""
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def vec_mat(v, A):
    """Exact rational row-vector-matrix product v^T A."""
    cols = len(A[0])
    return [sum(v[i] * A[i][j] for i in range(len(v))) for j in range(cols)]


def solve_stationary(P):
    """Solve omega^T P = omega^T, sum(omega) = 1 over Q directly."""
    n = len(P)
    # (I - P^T) omega = 0 with last equation replaced by sum(omega) = 1
    A = [
        [Fraction(1 if i == j else 0) - P[j][i] for j in range(n)]
        for i in range(n)
    ]
    A[n - 1] = [Fraction(1) for _ in range(n)]
    b = [Fraction(0) for _ in range(n)]
    b[n - 1] = Fraction(1)
    omega = solve_linear_system(A, b)
    # Non-tautological independent verification of every balance equation
    omega_P = vec_mat(omega, P)
    for i in range(n):
        assert omega_P[i] == omega[i], f"Balance failed at state {i}"
        assert omega[i] >= 0, f"Negative stationary probability at state {i}"
    assert sum(omega) == Fraction(1)
    return omega


def solve_poisson_bias(P, r, eta, anchor=0):
    """Solve (I - P) h = r - eta * 1 with h[anchor] = 0 over Q."""
    n = len(P)
    A = [
        [Fraction(1 if i == j else 0) - P[i][j] for j in range(n)]
        for i in range(n)
    ]
    b = [r[i] - eta for i in range(n)]
    A[anchor] = [Fraction(1 if j == anchor else 0) for j in range(n)]
    b[anchor] = Fraction(0)
    h = solve_linear_system(A, b)
    # Independent verification of ALL n Poisson equations (including anchor row!)
    Ph = mat_vec(P, h)
    for i in range(n):
        assert r[i] + Ph[i] == eta + h[i], f"Poisson equation failed at state {i}"
    return h


def solve_discounted_value(P, r, lam):
    """Solve (I - lam * P) V = (1 - lam) r over Q."""
    n = len(P)
    A = [
        [Fraction(1 if i == j else 0) - lam * P[i][j] for j in range(n)]
        for i in range(n)
    ]
    b = [(Fraction(1) - lam) * r[i] for i in range(n)]
    V = solve_linear_system(A, b)
    # Independent verification of Bellman equation
    PV = mat_vec(P, V)
    for i in range(n):
        assert V[i] == (Fraction(1) - lam) * r[i] + lam * PV[i]
    return V


def verify_psd_via_ldlt(M):
    """Certify symmetric matrix M over Q is PSD via exact rational pivoted LDL^T."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            assert A[i][j] == A[j][i], "Matrix is not symmetric"
    for k in range(n):
        # Find largest diagonal entry among k..n-1
        piv = max(range(k, n), key=lambda idx: A[idx][idx])
        if A[piv][piv] < 0:
            return False
        if A[piv][piv] == 0:
            # Remaining submatrix must be identically zero for PSD
            for i in range(k, n):
                for j in range(k, n):
                    if A[i][j] != 0:
                        return False
            return True
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for i in range(n):
                A[i][k], A[i][piv] = A[i][piv], A[i][k]
        d = A[k][k]
        assert d > 0
        row_k = [A[k][j] for j in range(n)]
        for i in range(k + 1, n):
            lik = A[i][k] / d
            if lik != 0:
                for j in range(k + 1, n):
                    A[i][j] -= lik * row_k[j]
        for i in range(k + 1, n):
            A[i][k] = Fraction(0)
            A[k][i] = Fraction(0)
    return True


# ---------------------------------------------------------------------------
# Check 1: Lemma 1 (Distinct-Variable E3SAT Padding Gadgets)
# ---------------------------------------------------------------------------

def verify_lemma_1():
    # Width-2 clause (l1 v l2) <-> (l1 v l2 v u) & (l1 v l2 v ~u)
    # Check both equisatisfiability AND exact falsified-clause count preservation for every u in {0, 1}
    for l1, l2 in itertools.product((0, 1), repeat=2):
        orig_sat = int(bool(l1 or l2))
        orig_falsified = 1 - orig_sat
        for u in (0, 1):
            c1 = int(bool(l1 or l2 or u))
            c2 = int(bool(l1 or l2 or (1 - u)))
            padded_falsified = (1 - c1) + (1 - c2)
            assert padded_falsified == orig_falsified
        padded_all_u = all(
            (l1 or l2 or u) and (l1 or l2 or (1 - u))
            for u in (0, 1)
        )
        assert orig_sat == int(padded_all_u)

    # Width-1 clause (l1) <-> 4 clauses over (u, v)
    # Check both equisatisfiability AND exact falsified-clause count preservation for every (u, v) in {0, 1}^2
    for l1 in (0, 1):
        orig_sat = l1
        orig_falsified = 1 - orig_sat
        for u, v in itertools.product((0, 1), repeat=2):
            padded_falsified = sum(
                1 - int(bool(l1 or (u if su else 1 - u) or (v if sv else 1 - v)))
                for su, sv in itertools.product((0, 1), repeat=2)
            )
            assert padded_falsified == orig_falsified
        padded_all_uv = all(
            all(
                (l1 or (u if su else 1 - u) or (v if sv else 1 - v))
                for su, sv in itertools.product((0, 1), repeat=2)
            )
            for u, v in itertools.product((0, 1), repeat=2)
        )
        assert orig_sat == int(padded_all_uv)
    print("[PASS] Check 1: Lemma 1 (E3SAT distinct-variable padding gadgets & exact falsified-clause preservation)")


# ---------------------------------------------------------------------------
# Helper: E3SAT formulas and the clause-testing POMDP M(Phi; sigma, alpha, beta, gamma)
# ---------------------------------------------------------------------------

def eval_clause_fail_multilinear(clauses, p):
    """Exact multilinear failure fraction F(p) = (1/m) sum_j prod_{k=1}^3 bar_p(l_{j,k})."""
    m = len(clauses)
    total = Fraction(0)
    for clause in clauses:
        # Verify 3 distinct variables per clause
        vars_in_clause = [var for var, _ in clause]
        assert len(vars_in_clause) == 3 and len(set(vars_in_clause)) == 3
        prod = Fraction(1)
        for var, sat_bit in clause:
            fail_prob = (Fraction(1) - p[var]) if sat_bit == 1 else p[var]
            prod *= fail_prob
        total += prod
    return total / m


def min_binary_fail(clauses, n_vars):
    """Exact minimum of F(x) over all x in {0, 1}^n."""
    best = Fraction(2)
    best_x = None
    for bits in itertools.product((0, 1), repeat=n_vars):
        x = [Fraction(b) for b in bits]
        val = eval_clause_fail_multilinear(clauses, x)
        if val < best:
            best = val
            best_x = bits
    return best, best_x


def verify_lemma_2():
    # Instance A: Minimal UNSAT E3SAT (3 variables, all 8 clauses -> min F = 1/8)
    clauses_unsat_3 = [
        [(0, b0), (1, b1), (2, b2)]
        for b0, b1, b2 in itertools.product((0, 1), repeat=3)
    ]
    min_f3, _ = min_binary_fail(clauses_unsat_3, 3)
    assert min_f3 == Fraction(1, 8)
    grid = [Fraction(k, 4) for k in range(5)]
    for p in itertools.product(grid, repeat=3):
        val = eval_clause_fail_multilinear(clauses_unsat_3, p)
        assert val == Fraction(1, 8)  # All 8 clauses sum identically to 1, so F(p) == 1/8

    # Instance B: Nontrivial 4-variable UNSAT E3SAT with 9 clauses (non-constant F(p), min = 1/9)
    # 8 clauses on vars (0,1,2) except (0,0,0) replaced by two clauses with var 3:
    # (~x0 v ~x1 v x3) and (~x0 v ~x2 v ~x3) -- Wait: check UNSAT cleanly!
    # Take 7 clauses forcing (x0,x1,x2) = (1,1,1), plus (~x0 v ~x1 v x3) and (~x0 v ~x2 v ~x3):
    clauses_unsat_4 = [
        [(0, b0), (1, b1), (2, b2)]
        for b0, b1, b2 in itertools.product((0, 1), repeat=3)
        if (b0, b1, b2) != (0, 0, 0)
    ] + [
        [(0, 0), (1, 0), (3, 1)],  # (~x0 v ~x1 v x3)
        [(0, 0), (2, 0), (3, 0)],  # (~x0 v ~x2 v ~x3)
    ]
    min_f4, _ = min_binary_fail(clauses_unsat_4, 4)
    assert min_f4 == Fraction(1, 9)
    vals_seen = set()
    grid3 = [Fraction(k, 3) for k in range(4)]
    for p in itertools.product(grid3, repeat=4):
        val = eval_clause_fail_multilinear(clauses_unsat_4, p)
        assert val >= min_f4
        vals_seen.add(val)
    assert len(vals_seen) > 10  # Non-constant multilinear objective

    # Instance C: Satisfiable 4-variable, 5-clause E3SAT (min F = 0)
    clauses_sat_4 = [
        [(0, 1), (1, 0), (2, 1)],
        [(0, 0), (1, 1), (3, 1)],
        [(1, 1), (2, 0), (3, 0)],
        [(0, 1), (2, 1), (3, 0)],
        [(0, 0), (1, 0), (2, 1)],
    ]
    min_fsat, sat_x = min_binary_fail(clauses_sat_4, 4)
    assert min_fsat == Fraction(0)
    print(
        f"[PASS] Check 2: Lemma 2 (Multilinear Corner Lemma on 3-var UNSAT min={min_f3}, "
        f"4-var UNSAT min={min_f4}, 4-var SAT min={min_fsat} at x*={sat_x})"
    )
    return clauses_sat_4, sat_x, clauses_unsat_4, clauses_unsat_3


def build_pomdp_matrices(clauses, n_vars, sigma, alpha, beta, gamma, pi_vars, pi_id=None):
    """Build exact rational (P_pi, r_pi, O, state_names) for M(Phi; sigma, alpha, beta, gamma).

    State indexing:
      0: S
      1: R
      2: P
      3 + 3*j + k: (j, k) for j in 0..m-1, k in 0..2
    """
    m = len(clauses)
    X = 3 * m + 3
    idx_S, idx_R, idx_P = 0, 1, 2

    def idx_jk(j, k):
        return 3 + 3 * j + k

    # Observation matrix O (rows: observations, cols: states)
    # Observations:
    #   0..n_vars-1: y_0..y_{n_vars-1}
    #   n_vars, n_vars+1, n_vars+2: z_S, z_R, z_P
    #   if sigma > 0: n_vars+3 .. n_vars+3+3m-1: z_{(j,k)}
    if sigma == 0:
        Y = n_vars + 3
    else:
        Y = n_vars + 3 + 3 * m

    O = [[Fraction(0) for _ in range(X)] for _ in range(Y)]
    O[n_vars + 0][idx_S] = Fraction(1)
    O[n_vars + 1][idx_R] = Fraction(1)
    O[n_vars + 2][idx_P] = Fraction(1)
    for j in range(m):
        for k in range(3):
            var_i, _ = clauses[j][k]
            s_idx = idx_jk(j, k)
            O[var_i][s_idx] = Fraction(1) - sigma
            if sigma > 0:
                O[n_vars + 3 + 3 * j + k][s_idx] = sigma

    # Verify O is column-stochastic
    for col in range(X):
        assert sum(O[row][col] for row in range(Y)) == Fraction(1)

    # Policy pi(a=1 | y) for each observation y
    # pi_id maps (j, k) -> pi(1 - b_{j,k} | z_{(j,k)}) = u_{j,k} (default 0: optimal on z_{(j,k)})
    if pi_id is None:
        pi_id = {}
    pi_act1 = [Fraction(0) for _ in range(Y)]
    for i in range(n_vars):
        pi_act1[i] = Fraction(pi_vars[i])
    # Actions at z_S, z_R, z_P do not affect transitions or rewards
    if sigma > 0:
        for j in range(m):
            for k in range(3):
                _, sat_bit = clauses[j][k]
                u_jk = Fraction(pi_id.get((j, k), 0))
                # u_jk = Pr[a = 1 - sat_bit | z_{(j,k)}]
                pi_act1[n_vars + 3 + 3 * j + k] = (Fraction(1) - u_jk) if sat_bit == 1 else u_jk

    # Transition kernel f_T(x' | x, a) for a in {0, 1}, and induced P_pi
    P = [[Fraction(0) for _ in range(X)] for _ in range(X)]

    # From S (action-independent)
    for x_next in range(X):
        P[idx_S][x_next] = gamma / X
    for j in range(m):
        P[idx_S][idx_jk(j, 0)] += (Fraction(1) - gamma) / m

    # From R and P (action-independent)
    P[idx_R][idx_R] = Fraction(1) - alpha
    P[idx_R][idx_S] = alpha
    P[idx_P][idx_P] = Fraction(1) - beta
    P[idx_P][idx_S] = beta

    # From (j, k): induced directly via sum_{a,y} pi(a|y) f_O(y|x) f_T(x'|x,a)
    q_matrix = [[Fraction(0) for _ in range(3)] for _ in range(m)]
    for j in range(m):
        for k in range(3):
            s_idx = idx_jk(j, k)
            _, sat_bit = clauses[j][k]
            prob_a1 = sum(O[y][s_idx] * pi_act1[y] for y in range(Y))
            prob_a0 = Fraction(1) - prob_a1
            prob_sat = prob_a1 if sat_bit == 1 else prob_a0
            prob_fail = Fraction(1) - prob_sat
            q_matrix[j][k] = prob_fail
            P[s_idx][idx_R] = prob_sat
            if k < 2:
                P[s_idx][idx_jk(j, k + 1)] = prob_fail
            else:
                P[s_idx][idx_P] = prob_fail

    # Verify P is row-stochastic
    for row in range(X):
        assert sum(P[row]) == Fraction(1)

    r_vec = [Fraction(1 if x == idx_R else 0) for x in range(X)]
    return P, r_vec, O, q_matrix


def closed_form_stationary(clauses, alpha, beta, gamma, q_matrix):
    """Lemma 3(2) exact closed-form stationary vector and average reward."""
    m = len(clauses)
    X = 3 * m + 3
    # Unnormalized ratios w(x) / s
    ratios = [Fraction(0) for _ in range(X)]
    ratios[0] = Fraction(1)  # S
    for j in range(m):
        w1 = (Fraction(1) - gamma) / m + gamma / X
        w2 = q_matrix[j][0] * w1 + gamma / X
        w3 = q_matrix[j][1] * w2 + gamma / X
        ratios[3 + 3 * j + 0] = w1
        ratios[3 + 3 * j + 1] = w2
        ratios[3 + 3 * j + 2] = w3

    F_eff = sum(q_matrix[j][0] * q_matrix[j][1] * q_matrix[j][2] for j in range(m)) / m
    extra = Fraction(1) + sum(
        q_matrix[j][2] + q_matrix[j][1] * q_matrix[j][2] + q_matrix[j][0] * q_matrix[j][1] * q_matrix[j][2]
        for j in range(m)
    )
    pi_P = (Fraction(1) - gamma) * F_eff + (gamma / X) * extra
    pi_R = Fraction(1) - gamma / X - pi_P
    ratios[1] = pi_R / alpha
    ratios[2] = pi_P / beta

    L_val = Fraction(1) + sum(ratios[3:])
    total = L_val + ratios[1] + ratios[2]
    omega_cf = [val / total for val in ratios]
    return omega_cf, F_eff, pi_P, pi_R, L_val


# ---------------------------------------------------------------------------
# Check 3: Lemma 3, Theorem 1, and Theorem 2 (Exact Matrix & Gap Certification)
# ---------------------------------------------------------------------------

def verify_exclusive_state_revealing(O, n_vars, sigma):
    """Explicitly verify exclusive support of every identifying row z_x and LDL^T / l1 bounds."""
    Y = len(O)
    X = len(O[0])
    assert Y == n_vars + X, f"Expected Y = n_vars + X identifying rows, got Y={Y}, n_vars+X={n_vars + X}"
    # Every state x in 0..X-1 has exclusive identifying row y = n_vars + x
    for x in range(X):
        y = n_vars + x
        assert O[y][x] >= sigma, f"Identifying obs row {y} has O[{y}][{x}]={O[y][x]} < {sigma}"
        for c in range(X):
            if c != x:
                assert O[y][c] == Fraction(0), f"Identifying row {y} is not exclusive to state {x}: O[{y}][{c}]={O[y][c]}"
        # Also confirm total identifying mass in column x >= sigma (l1-state-revealing)
        id_mass = sum(O[row][x] for row in range(n_vars, Y))
        assert id_mass >= sigma

    # Certify O^T O - sigma^2 I >= 0 via exact rational pivoted LDL^T
    OtO = [
        [sum(O[y][i] * O[y][j] for y in range(Y)) - (sigma ** 2 if i == j else Fraction(0))
         for j in range(X)]
        for i in range(X)
    ]
    assert verify_psd_via_ldlt(OtO), "Observability PSD certificate failed"
    # Non-tautological sharpness check: when variables appear >= 2 times, sigma_min(O) == sigma
    sigma_plus = sigma + Fraction(1, 100)
    OtO_above = [
        [sum(O[y][i] * O[y][j] for y in range(Y)) - (sigma_plus ** 2 if i == j else Fraction(0))
         for j in range(X)]
        for i in range(X)
    ]
    assert not verify_psd_via_ldlt(OtO_above), "Expected non-PSD strictly above sigma_min(O) = sigma"


def verify_lemma_3_and_theorems_1_2(clauses_sat_4, sat_x, clauses_unsat_4, clauses_unsat_3):
    # Test Theorem 1 across multiple (sigma, delta, gamma_mode) regimes
    test_configs = [
        (Fraction(0), Fraction(1, 4), False),
        (Fraction(0), Fraction(1, 4), True),
        (Fraction(1, 2), Fraction(1, 4), True),
        (Fraction(9, 10), Fraction(1, 10), True),
    ]
    checked_instances = 0
    for sigma, delta, strictly_ergodic in test_configs:
        # 1) YES instance (4-var, 5-clause SAT)
        m_sat = len(clauses_sat_4)
        alpha = delta / 8
        beta = (Fraction(1) - sigma) ** 3 * delta ** 2 / (32 * m_sat)
        gamma = (Fraction(1) - sigma) ** 3 * delta ** 2 / (16 * m_sat) if strictly_ergodic else Fraction(0)
        P, r_vec, O, q_mat = build_pomdp_matrices(
            clauses_sat_4, 4, sigma, alpha, beta, gamma, [Fraction(b) for b in sat_x]
        )
        omega_ge = solve_stationary(P)
        omega_cf, F_eff, pi_P, pi_R, L_val = closed_form_stationary(clauses_sat_4, alpha, beta, gamma, q_mat)
        assert omega_ge == omega_cf, "Exact closed-form mismatch on YES instance"
        assert F_eff == Fraction(0)
        assert pi_P <= gamma
        if gamma > 0:
            assert pi_P < gamma
        assert pi_R >= Fraction(1) - Fraction(2, 3) * gamma
        assert Fraction(2) - gamma <= L_val <= Fraction(4) - gamma
        if strictly_ergodic:
            assert all(w > 0 for w in omega_ge), "Strictly ergodic must have omega > 0 everywhere"
            # Verify positive transition probability floor gamma / X
            X_sat = len(P)
            min_pos = min(P[i][j] for i in range(X_sat) for j in range(X_sat) if P[i][j] > 0)
            assert min_pos >= gamma / X_sat
        eta_yes = omega_ge[1]
        assert eta_yes > Fraction(1) - delta, f"YES bound failed: {eta_yes} <= {1 - delta}"

        # Certify exclusive-support sigma-state-revealing + LDL^T observability
        if sigma > 0:
            verify_exclusive_state_revealing(O, 4, sigma)

        # Certify 5-step Doeblin minorization P^5(x, S) >= rho_0 = min(alpha, beta) / 16
        rho_0 = min(alpha, beta) / 16
        P5 = mat_pow(P, 5)
        for x in range(len(P)):
            assert P5[x][0] >= rho_0, f"5-step Doeblin failed at state {x}"
        checked_instances += 1

        # 2) NO instance (4-var, 9-clause UNSAT) tested on several interior stochastic policies
        m_unsat = len(clauses_unsat_4)
        beta_u = (Fraction(1) - sigma) ** 3 * delta ** 2 / (32 * m_unsat)
        gamma_u = (Fraction(1) - sigma) ** 3 * delta ** 2 / (16 * m_unsat) if strictly_ergodic else Fraction(0)
        rho_0_u = min(alpha, beta_u) / 16
        stochastic_policies = [
            [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
            [Fraction(1), Fraction(1), Fraction(1), Fraction(1, 2)],
            [Fraction(3, 4), Fraction(2, 3), Fraction(4, 5), Fraction(1, 3)],
            [Fraction(0), Fraction(1), Fraction(0), Fraction(1)],
        ]
        for idx_pol, pi_v in enumerate(stochastic_policies):
            Pu, ru, Ou, qu = build_pomdp_matrices(
                clauses_unsat_4, 4, sigma, alpha, beta_u, gamma_u, pi_v
            )
            if sigma > 0 and idx_pol == 0:
                verify_exclusive_state_revealing(Ou, 4, sigma)
            omega_u = solve_stationary(Pu)
            omega_ucf, F_eff_u, pi_Pu, pi_Ru, L_u = closed_form_stationary(
                clauses_unsat_4, alpha, beta_u, gamma_u, qu
            )
            assert omega_u == omega_ucf
            assert F_eff_u >= (Fraction(1) - sigma) ** 3 / m_unsat
            assert Fraction(2) - gamma_u <= L_u <= Fraction(4) - gamma_u
            if strictly_ergodic:
                assert all(w > 0 for w in omega_u)
            eta_no = omega_u[1]
            assert eta_no < delta / 2, f"NO bound failed: {eta_no} >= {delta / 2}"
            # Verify 5-step Doeblin minorization INSIDE the loop for EVERY sampled NO policy
            Pu5 = mat_pow(Pu, 5)
            for x in range(len(Pu)):
                assert Pu5[x][0] >= rho_0_u, f"5-step Doeblin failed on NO policy {idx_pol} at state {x}"
            checked_instances += 1

    # Test Theorem 2 (1/64-padded X-independent constants alpha, beta, gamma)
    sigma_t2 = Fraction(1, 2)
    delta_t2 = Fraction(1, 4)
    c_sigma = (Fraction(1) - sigma_t2) ** 3 / 64
    alpha_t2 = delta_t2 / 8
    beta_t2 = c_sigma * delta_t2 ** 2 / 32
    gamma_t2 = 2 * beta_t2
    assert beta_t2 == (Fraction(1) - sigma_t2) ** 3 * delta_t2 ** 2 / 2048
    assert gamma_t2 == (Fraction(1) - sigma_t2) ** 3 * delta_t2 ** 2 / 1024
    assert beta_t2 < alpha_t2
    rho_0_t2 = min(alpha_t2, beta_t2) / 16
    assert rho_0_t2 == (Fraction(1) - sigma_t2) ** 3 * delta_t2 ** 2 / 32768
    assert Fraction(5) / rho_0_t2 == Fraction(163840) / ((Fraction(1) - sigma_t2) ** 3 * delta_t2 ** 2)

    P_t2_yes, r_t2_yes, O_t2_yes, _ = build_pomdp_matrices(
        clauses_sat_4, 4, sigma_t2, alpha_t2, beta_t2, gamma_t2, [Fraction(b) for b in sat_x]
    )
    verify_exclusive_state_revealing(O_t2_yes, 4, sigma_t2)
    w_t2_yes = solve_stationary(P_t2_yes)
    assert all(w > 0 for w in w_t2_yes)
    assert w_t2_yes[1] > Fraction(1) - delta_t2
    P_t2_yes_5 = mat_pow(P_t2_yes, 5)
    assert all(P_t2_yes_5[x][0] >= rho_0_t2 for x in range(len(P_t2_yes)))

    t2_no_policies = [
        [Fraction(1, 3), Fraction(2, 5), Fraction(3, 4)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(0), Fraction(1), Fraction(0)],
    ]
    P_t2_no = r_t2_no = w_t2_no = None
    for idx_pol, pi_t2 in enumerate(t2_no_policies):
        P_cur, r_cur, O_cur, _ = build_pomdp_matrices(
            clauses_unsat_3, 3, sigma_t2, alpha_t2, beta_t2, gamma_t2, pi_t2
        )
        if idx_pol == 0:
            verify_exclusive_state_revealing(O_cur, 3, sigma_t2)
        w_cur = solve_stationary(P_cur)
        assert all(w > 0 for w in w_cur)
        assert w_cur[1] < delta_t2 / 2
        P_cur_5 = mat_pow(P_cur, 5)
        assert all(P_cur_5[x][0] >= rho_0_t2 for x in range(len(P_cur)))
        if idx_pol == 0:
            P_t2_no, r_t2_no, w_t2_no = P_cur, r_cur, w_cur

    print(
        f"[PASS] Check 3: Lemma 3 & Theorems 1-2 ({checked_instances} exact rational POMDP checks, "
        f"exclusive-support + LDL^T observability, 5-step Doeblin on every policy rho_0={rho_0_t2}, "
        f"YES={w_t2_yes[1]} > {1 - delta_t2}, NO={w_t2_no[1]} < {delta_t2 / 2})"
    )
    return (P_t2_yes, r_t2_yes, w_t2_yes, P_t2_no, r_t2_no, w_t2_no, sigma_t2, delta_t2, rho_0_t2)


# ---------------------------------------------------------------------------
# Check 4: Theorem 3 (Discounted Bellman-to-Average Telescoping Identity)
# ---------------------------------------------------------------------------

def verify_theorem_3(t2_bundle):
    P_yes, r_yes, w_yes, P_no, r_no, w_no, sigma, delta, rho_0 = t2_bundle
    eps = 2 * delta
    lam = Fraction(1) - delta * rho_0 / 20
    assert lam == Fraction(1) - (Fraction(1) - sigma) ** 3 * eps ** 3 / 5242880

    # YES instance
    eta_yes = w_yes[1]
    h_yes = solve_poisson_bias(P_yes, r_yes, eta_yes, anchor=0)
    sp_yes = max(h_yes) - min(h_yes)
    assert sp_yes <= Fraction(5) / rho_0, f"Bias span bound failed: {sp_yes} > {Fraction(5)/rho_0}"
    V_yes = solve_discounted_value(P_yes, r_yes, lam)
    diff_yes = abs(V_yes[0] - eta_yes)
    assert diff_yes <= (Fraction(1) - lam) * sp_yes
    assert diff_yes <= delta / 4
    assert V_yes[0] > Fraction(1) - Fraction(5, 4) * delta

    # NO instance
    eta_no = w_no[1]
    h_no = solve_poisson_bias(P_no, r_no, eta_no, anchor=0)
    sp_no = max(h_no) - min(h_no)
    assert sp_no <= Fraction(5) / rho_0
    V_no = solve_discounted_value(P_no, r_no, lam)
    diff_no = abs(V_no[0] - eta_no)
    assert diff_no <= (Fraction(1) - lam) * sp_no
    assert diff_no <= delta / 4
    assert V_no[0] < Fraction(3, 4) * delta

    # Additive gap exceeds 1 - 2*delta = 1 - eps (here eps = 2*delta = 1/2)
    assert V_yes[0] - V_no[0] > Fraction(1) - eps

    print(
        f"[PASS] Check 4: Theorem 3 (Discounted telescoping at 1/64-repaired constant lambda={lam}, "
        f"sp(h_yes)={sp_yes} <= {Fraction(5)/rho_0}, V_yes={V_yes[0]} vs V_no={V_no[0]})"
    )


# ---------------------------------------------------------------------------
# Check 5: Theorem 4 (3-State Stochastic-vs-Deterministic Separation & Irrationality)
# ---------------------------------------------------------------------------

def verify_theorem_4():
    # Part (a): Symmetric 3-state POMDP M_sym(eps)
    for eps in (Fraction(1, 5), Fraction(1, 10), Fraction(1, 100)):
        alpha = eps / 4
        beta = eps ** 2 / 4

        def eval_sym(p):
            e1 = beta + (Fraction(1) - beta) * p
            e2 = Fraction(1) - (Fraction(1) - beta) * p
            P = [
                [Fraction(1) - e1, e1, Fraction(0)],
                [Fraction(0), Fraction(1) - e2, e2],
                [alpha, Fraction(0), Fraction(1) - alpha],
            ]
            w = solve_stationary(P)
            assert all(val > 0 for val in w)
            cf = (Fraction(1) / alpha) / (Fraction(1) / e1 + Fraction(1) / e2 + Fraction(1) / alpha)
            assert w[2] == cf
            return w[2]

        eta0 = eval_sym(Fraction(0))
        eta1 = eval_sym(Fraction(1))
        eta_half = eval_sym(Fraction(1, 2))
        assert eta0 == eta1 == eps / (Fraction(1) + eps + eps ** 2 / 4)
        assert eta0 < eps
        assert eta_half == (Fraction(1) + eps ** 2 / 4) / (Fraction(1) + eps ** 2 / 4 + eps)
        assert eta_half > Fraction(1) - eps
        # Check strict optimality of p = 1/2 on test grid
        for k in range(11):
            p = Fraction(k, 10)
            if p != Fraction(1, 2):
                assert eval_sym(p) < eta_half

    # Part (b): Asymmetric 3-state POMDP M_irr with irrational unique maximizer p* = (11 sqrt(2) - 12)/9
    def eval_irr(p, q_R=Fraction(0)):
        e1 = Fraction(1, 10) + Fraction(9, 10) * p
        e2 = Fraction(1, 2) - Fraction(9, 20) * p
        alpha = Fraction(1, 4)
        # Explicitly form the action-R mixture from action-independent f_T(. | R, a)
        fT_R_a0 = [alpha, Fraction(0), Fraction(1) - alpha]
        fT_R_a1 = [alpha, Fraction(0), Fraction(1) - alpha]
        row_R = [(Fraction(1) - q_R) * fT_R_a0[j] + q_R * fT_R_a1[j] for j in range(3)]
        P = [
            [Fraction(1) - e1, e1, Fraction(0)],
            [Fraction(0), Fraction(1) - e2, e2],
            row_R,
        ]
        w = solve_stationary(P)
        assert all(val > 0 for val in w)
        T_p = Fraction(10) / (Fraction(1) + 9 * p) + Fraction(20) / (Fraction(10) - 9 * p)
        eta_cf = Fraction(4) / (Fraction(4) + T_p)
        assert w[2] == eta_cf
        return w[2], T_p

    # Explicitly verify invariance under arbitrary action weights q_R = pi(1 | y_R)
    eta_ref_qR, T_ref_qR = eval_irr(Fraction(1, 2), Fraction(0))
    for q_R in (Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(1)):
        eta_qR, T_qR = eval_irr(Fraction(1, 2), q_R)
        assert eta_qR == eta_ref_qR and T_qR == T_ref_qR

    # Verify exact derivative numerator 81*p^2 + 216*p - 98 = 0 and non-square discriminant
    for k in range(11):
        p = Fraction(k, 10)
        eta_p, T_p = eval_irr(p)
        # Verify exact algebraic identity for T'(p)
        dT_exact = Fraction(-90) / (Fraction(1) + 9 * p) ** 2 + Fraction(180) / (Fraction(10) - 9 * p) ** 2
        dT_factored = Fraction(90) * (81 * p ** 2 + 216 * p - 98) / ((Fraction(1) + 9 * p) ** 2 * (Fraction(10) - 9 * p) ** 2)
        assert dT_exact == dT_factored
        # Strict convexity T''(p) > 0
        d2T = Fraction(1620) / (Fraction(1) + 9 * p) ** 3 + Fraction(3240) / (Fraction(10) - 9 * p) ** 3
        assert d2T > 0

    disc = 216 ** 2 - 4 * 81 * (-98)
    assert disc == 78408 == 2 * (198 ** 2)
    s_disc = math.isqrt(disc)
    assert s_disc * s_disc < disc < (s_disc + 1) ** 2  # Pure integer proof that disc is non-square -> p* not in Q

    # Pure rational bracket around p* = (11 sqrt(2) - 12)/9 using 1414213/1000000 < sqrt(2) < 1414214/1000000
    lo_sq2 = Fraction(1414213, 1000000)
    hi_sq2 = Fraction(1414214, 1000000)
    assert lo_sq2 ** 2 < 2 < hi_sq2 ** 2
    p_lo = (11 * lo_sq2 - 12) / 9
    p_hi = (11 * hi_sq2 - 12) / 9
    assert Fraction(0) < p_lo < p_hi < Fraction(1)
    assert 81 * p_lo ** 2 + 216 * p_lo - 98 < 0 < 81 * p_hi ** 2 + 216 * p_hi - 98
    # Verify exact algebraic value of eta(p*) in Q(sqrt(2)):
    # (37 + 10 sqrt(2))(37 - 10 sqrt(2)) = 37^2 - 200 = 1169
    assert 37 ** 2 - 2 * (10 ** 2) == 1169
    eta_lo_val, _ = eval_irr(p_lo)
    eta_star_ub = Fraction(22) * (Fraction(37) - 10 * lo_sq2) / 1169
    eta_star_lb = Fraction(22) * (Fraction(37) - 10 * hi_sq2) / 1169
    assert eta_star_lb < eta_lo_val < eta_star_ub

    # Part (c): Contrasting 2-state state-action reward irrational example (p* = sqrt(5) - 2)
    # P(1, 2) = (1 + p) / 4, P(2, 1) = 1 / 4; r(1, 1) = 1, r(1, 0) = 0 -> r^pi(1) = p;
    # r(2, 0) = 1, r(2, 1) = 0 -> r^pi(2) = 1 - p. Value eta(p) = (1 + p - p^2) / (2 + p).
    def eval_2state_sa(p):
        p12 = (Fraction(1) + p) / 4
        p21 = Fraction(1, 4)
        P2 = [
            [Fraction(1) - p12, p12],
            [p21, Fraction(1) - p21],
        ]
        r2 = [p, Fraction(1) - p]
        w2 = solve_stationary(P2)
        assert all(val > 0 for val in w2)
        eta2 = w2[0] * r2[0] + w2[1] * r2[1]
        eta2_cf = (Fraction(1) + p - p ** 2) / (Fraction(2) + p)
        assert eta2 == eta2_cf
        return eta2

    for k in range(11):
        p = Fraction(k, 10)
        eval_2state_sa(p)

    # Exact derivative numerator -(p^2 + 4p - 1) / (2 + p)^2 and non-square discriminant 20
    disc2 = 4 ** 2 - 4 * 1 * (-1)
    assert disc2 == 20
    s_disc2 = math.isqrt(disc2)
    assert s_disc2 * s_disc2 < disc2 < (s_disc2 + 1) ** 2  # Pure integer proof sqrt(5) not in Q
    lo_sq5 = Fraction(2236067, 1000000)
    hi_sq5 = Fraction(2236068, 1000000)
    assert lo_sq5 ** 2 < 5 < hi_sq5 ** 2
    p2_lo = lo_sq5 - 2
    p2_hi = hi_sq5 - 2
    assert Fraction(0) < p2_lo < p2_hi < Fraction(1)
    assert p2_lo ** 2 + 4 * p2_lo - 1 < 0 < p2_hi ** 2 + 4 * p2_hi - 1
    eta2_lo = eval_2state_sa(p2_lo)
    assert eta2_lo > eval_2state_sa(Fraction(0)) and eta2_lo > eval_2state_sa(Fraction(1))
    # Verify eta(p*) = 5 - 2 sqrt(5) bracket
    assert Fraction(5) - 2 * hi_sq5 < eta2_lo < Fraction(5) - 2 * lo_sq5

    print(
        f"[PASS] Check 5: Theorem 4 (3-state M_sym separation, M_irr irrational p* in ({p_lo}, {p_hi}) "
        f"[disc={disc}=2*198^2], and 2-state state-action contrast p* in ({p2_lo}, {p2_hi}) [disc={disc2}])"
    )


# ---------------------------------------------------------------------------
# Check 6: Theorem 5 & Corollary 5b (Simplex Lattice, Performance Difference, Reduced-MDP)
# ---------------------------------------------------------------------------

def simplex_lattice_round(q, N):
    """Constructive proof of Lemma 4 over Q."""
    A = len(q)
    assert sum(q) == Fraction(1) and all(val >= 0 for val in q)
    scaled = [val * N for val in q]
    m = [val.numerator // val.denominator for val in scaled]
    f = [scaled[a] - m[a] for a in range(A)]
    r = N - sum(m)
    assert 0 <= r < A
    order = sorted(range(A), key=lambda a: f[a], reverse=True)
    n_hat = list(m)
    for idx in range(r):
        n_hat[order[idx]] += 1
    assert sum(n_hat) == N
    q_hat = [Fraction(val, N) for val in n_hat]
    return q_hat


def verify_theorem_5_and_corollary_5b():
    # Part 1: Lemma 4 Simplex Lattice Rounding across A in {2, 3, 4, 5}, N in {1, 2, 3, 5, 7}
    lattice_tests = 0
    for A in (2, 3, 4, 5):
        for N in (1, 2, 3, 5, 7):
            assert math.comb(N + A - 1, A - 1) <= (N + 1) ** (A - 1)
            # Test deterministic diverse rational distributions in Delta(A)
            test_qs = []
            # Uniform
            test_qs.append([Fraction(1, A) for _ in range(A)])
            # Worst-case midpoint for A=2: (1/(2N), 1 - 1/(2N))
            if A == 2:
                test_qs.append([Fraction(1, 2 * N), Fraction(1) - Fraction(1, 2 * N)])
            # Skewed distributions with coprime denominators
            for denom in (A + 3, 2 * N + 1, 3 * N + 2):
                weights = [Fraction((a + 1) * (a + 2), 1) for a in range(A)]
                # perturb with denom
                weights[0] += Fraction(1, denom)
                s_w = sum(weights)
                test_qs.append([w / s_w for w in weights])
            for q in test_qs:
                q_hat = simplex_lattice_round(q, N)
                l1 = sum(abs(q[a] - q_hat[a]) for a in range(A))
                assert l1 <= Fraction(A, 2 * N), f"Lattice bound failed: A={A}, N={N}, l1={l1}"
                if A == 2 and q[0] == Fraction(1, 2 * N):
                    assert l1 == Fraction(1, N)  # Sharpness for A = 2
                lattice_tests += 1

    # Part 2: End-to-end exact verification of Lemma 5 (Performance Difference Identity +
    # Reduced-MDP equivalence) and Theorem 5 algorithm on a 5-state, 2-action, sigma-revealing
    # strictly ergodic POMDP with k = 1 ambiguous observation y_amb shared by states {0, 1},
    # plus 3 extra states {2, 3, 4} with unambiguous observations where optimal action is nontrivial.
    # States:
    #   0, 1: asymmetric 2-state corridor (sharing y_amb w.p. 1-sigma, unique z_0/z_1 w.p. sigma)
    #   2: reward choice state (unambiguous z_2): action 0 -> R_high (state 3), action 1 -> R_low (state 4)
    #   3: R_high (reward 1, unambiguous z_3): stay w.p. 3/4, jump to state 0 w.p. 1/4
    #   4: R_low (reward 1/3, unambiguous z_4): stay w.p. 1/2, jump to state 0 w.p. 1/2
    def run_5state_pomdp(sigma, p_amb, u_det):
        """u_det = (u0, u1, u2, u3, u4) in {0,1}^5 on unambiguous obs z_0..z_4."""
        X = 5
        # Effective action-1 probability at each state
        p1 = [
            (Fraction(1) - sigma) * p_amb + sigma * u_det[0],
            (Fraction(1) - sigma) * p_amb + sigma * u_det[1],
            Fraction(u_det[2]),
            Fraction(u_det[3]),
            Fraction(u_det[4]),
        ]
        # Transitions f_T(x'|x, a)
        # state 0: a=1 -> state 1 (1); a=0 -> state 1 (1/10), state 0 (9/10)
        # state 1: a=0 -> state 2 (1/2), state 1 (1/2); a=1 -> state 2 (1/20), state 1 (19/20)
        # state 2: a=0 -> state 3 (1); a=1 -> state 4 (1)
        # state 3: any a -> state 3 (3/4), state 0 (1/4)
        # state 4: any a -> state 4 (1/2), state 0 (1/2)
        e0 = Fraction(1, 10) + Fraction(9, 10) * p1[0]
        e1 = Fraction(1, 2) - Fraction(9, 20) * p1[1]
        P = [
            [Fraction(1) - e0, e0, Fraction(0), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(1) - e1, e1, Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1) - p1[2], p1[2]],
            [Fraction(1, 4), Fraction(0), Fraction(0), Fraction(3, 4), Fraction(0)],
            [Fraction(1, 2), Fraction(0), Fraction(0), Fraction(0), Fraction(1, 2)],
        ]
        r = [Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(1, 3)]
        return P, r

    def reduced_mdp_exact_solve(sigma, p_amb):
        """Exact optimization over all deterministic policies u in {0,1}^5 of reduced MDP."""
        # For u3, u4 actions do not affect transitions/rewards, fix u3=u4=0 -> 8 deterministic policies
        best_eta = Fraction(-1)
        best_u = None
        for u0, u1, u2 in itertools.product((0, 1), repeat=3):
            u = (u0, u1, u2, 0, 0)
            P, r = run_5state_pomdp(sigma, p_amb, u)
            w = solve_stationary(P)
            eta = sum(w[i] * r[i] for i in range(5))
            if eta > best_eta:
                best_eta = eta
                best_u = u
        return best_eta, best_u

    # Test A: Theorem 5 Ambiguous-Lattice + Reduced-MDP algorithm at sigma = 1/5, eps = 1/10
    sigma_5 = Fraction(1, 5)
    # Reference policy pi* has u* = (1, 0, 0, 0, 0) and exact optimal p_amb* (near 3/8)
    # Check Performance Difference Identity EXACTLY between pi_ref (p=3/8) and pi_tilde (p=1/2)
    P_ref, r_ref = run_5state_pomdp(sigma_5, Fraction(3, 8), (1, 0, 0, 0, 0))
    w_ref = solve_stationary(P_ref)
    eta_ref = sum(w_ref[i] * r_ref[i] for i in range(5))
    h_ref = solve_poisson_bias(P_ref, r_ref, eta_ref, anchor=0)
    H_ref = max(h_ref) - min(h_ref)

    P_til, r_til = run_5state_pomdp(sigma_5, Fraction(1, 2), (1, 0, 0, 0, 0))
    w_til = solve_stationary(P_til)
    eta_til = sum(w_til[i] * r_til[i] for i in range(5))

    # Exact Performance Difference Identity (Lemma 5(1)):
    # eta(pi_ref) - eta(pi_til) == w_til^T (r_ref - r_til) + w_til^T (P_ref - P_til) h_ref
    diff_r = [r_ref[i] - r_til[i] for i in range(5)]
    diff_P = [[P_ref[i][j] - P_til[i][j] for j in range(5)] for i in range(5)]
    pdl_rhs = sum(w_til[i] * diff_r[i] for i in range(5)) + sum(w_til[i] * mat_vec(diff_P, h_ref)[i] for i in range(5))
    assert eta_ref - eta_til == pdl_rhs, "Exact Performance Difference Identity failed"

    # Verify upper bound from Lemma 5(1) with Delta_1 = 2 * |3/8 - 1/2| = 1/4, sigma_min^state = 1/5
    delta_1 = Fraction(2) * abs(Fraction(3, 8) - Fraction(1, 2))
    ub_pdl = Fraction(1, 2) * (Fraction(1) - sigma_5) * (Fraction(1) + H_ref) * delta_1
    assert abs(eta_ref - eta_til) <= ub_pdl

    # Run Theorem 5 lattice algorithm with eps = 1/20 and H >= H_ref
    eps_alg = Fraction(1, 20)
    H_bound = Fraction(int(H_ref) + 2)
    A_alg = 2
    # N = ceil((1 - sigma_min^state) * (r_max + H) * A / (4 * eps))
    num_N = (Fraction(1) - sigma_5) * (Fraction(1) + H_bound) * A_alg / (4 * eps_alg)
    N_alg = max(1, (num_N.numerator + num_N.denominator - 1) // num_N.denominator)
    best_grid_eta = Fraction(-1)
    best_grid_p = None
    for j in range(N_alg + 1):
        p_hat = Fraction(j, N_alg)
        eta_g, u_g = reduced_mdp_exact_solve(sigma_5, p_hat)
        assert u_g == (1, 0, 0, 0, 0)
        if eta_g > best_grid_eta:
            best_grid_eta = eta_g
            best_grid_p = p_hat
    assert best_grid_eta >= eta_ref - eps_alg

    # Part 3: Corollary 5b (Single-LP Near-Full-Observability Phase Transition)
    # Pick sigma_near = 49/50 so 1 - sigma_near = 1/50; compare exact best p_amb=0 against
    # worst-case single-LP choice p_amb=1 so the certified gap is strictly positive and <= eps_cor5b.
    sigma_near = Fraction(49, 50)
    eta_opt_near, u_opt_near = reduced_mdp_exact_solve(sigma_near, Fraction(0))
    P_opt_n, r_opt_n = run_5state_pomdp(sigma_near, Fraction(0), u_opt_near)
    h_opt_n = solve_poisson_bias(P_opt_n, r_opt_n, eta_opt_near, anchor=0)
    H_opt_n = max(h_opt_n) - min(h_opt_n)
    eta_single_lp, _ = reduced_mdp_exact_solve(sigma_near, Fraction(1))
    eps_cor5b = (Fraction(1) - sigma_near) * (Fraction(1) + H_opt_n)
    assert Fraction(0) < eta_opt_near - eta_single_lp <= eps_cor5b

    # Part 4: Verify 2-state exponential bias-span example (switching prob 2^-b -> sp(h) = 2^(b-1))
    for b_bits in (4, 8, 12):
        sw = Fraction(1, 1 << b_bits)
        P_exp = [
            [Fraction(1) - sw, sw],
            [sw, Fraction(1) - sw],
        ]
        r_exp = [Fraction(1), Fraction(0)]
        w_exp = solve_stationary(P_exp)
        eta_exp = w_exp[0] * r_exp[0] + w_exp[1] * r_exp[1]
        assert eta_exp == Fraction(1, 2)
        h_exp = solve_poisson_bias(P_exp, r_exp, eta_exp, anchor=0)
        assert max(h_exp) - min(h_exp) == Fraction(1 << (b_bits - 1))

    print(
        f"[PASS] Check 6: Theorem 5 & Corollary 5b ({lattice_tests} simplex lattice checks, "
        f"exact PDL identity verified, N={N_alg} deterministic-completion grid eta={best_grid_eta} >= ref-eps, "
        f"Corollary 5b single-completion gap={eta_opt_near - eta_single_lp} <= {eps_cor5b}, "
        f"2-state exponential bias span sp(h)=2^(b-1) verified)"
    )


def main():
    verify_lemma_1()
    clauses_sat_4, sat_x, clauses_unsat_4, clauses_unsat_3 = verify_lemma_2()
    t2_bundle = verify_lemma_3_and_theorems_1_2(clauses_sat_4, sat_x, clauses_unsat_4, clauses_unsat_3)
    verify_theorem_3(t2_bundle)
    verify_theorem_4()
    verify_theorem_5_and_corollary_5b()
    print("ALL EXACT RATIONAL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
