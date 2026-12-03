"""Exact rational, zero-float, -O-safe verifier for the resolution of
Kim's (Math. Program. 2021, Eq. (32)) APPM saddle-point gap conjecture,
fixed-step resolvent minimax lower bounds, N=2 GPPM phase diagram,
standard PPM separation, and preconditioned / cocoercive transfers.

Uses pure Python standard library (fractions, time) with zero float or
complex literals, zero float() calls, and zero assert statements.
"""

from fractions import Fraction
import time


def require(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


# ---------------------------------------------------------------------------
# Exact rational linear algebra helpers
# ---------------------------------------------------------------------------

def vec_zero(n):
    return [Fraction(0) for _ in range(n)]


def vec_add(u, v):
    return [a + b for a, b in zip(u, v)]


def vec_sub(u, v):
    return [a - b for a, b in zip(u, v)]


def vec_scale(c, u):
    return [c * a for a in u]


def vec_dot(u, v):
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def vec_norm2(u):
    return vec_dot(u, u)


def mat_zero(m, n):
    return [[Fraction(0) for _ in range(n)] for _ in range(m)]


def mat_eye(n):
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_add(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_sub(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_scale(c, A):
    return [[c * a for a in row] for row in A]


def mat_transpose(A):
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_mul(A, B):
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = mat_zero(m, n)
    for i in range(m):
        for j in range(n):
            out[i][j] = sum((A[i][p] * B[p][j] for p in range(k)), Fraction(0))
    return out


def mat_vec(A, v):
    return [vec_dot(row, v) for row in A]


def mat_sym_outer(u, v):
    """Symmetric outer product u (x) v = (1/2)(u v^T + v u^T)."""
    n = len(u)
    half = Fraction(1, 2)
    return [[half * (u[i] * v[j] + v[i] * u[j]) for j in range(n)] for i in range(n)]


def mat_outer(u, v):
    return [[a * b for b in v] for a in u]


def mat_inv(A):
    """Exact Gauss-Jordan matrix inversion over Q."""
    n = len(A)
    aug = [list(A[i]) + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        require(pivot is not None, "Singular matrix in mat_inv")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def exact_psd_ldlt(M):
    """Exact rational pivoted LDL^T check for symmetric matrix M over Q.

    Verifies symmetry and returns (is_psd, rank, pivots) where M = P^T L D L^T P
    with exact rational L, D >= 0, and zero residual.
    """
    n = len(M)
    for i in range(n):
        for j in range(n):
            require(M[i][j] == M[j][i], f"Matrix not symmetric at ({i},{j})")
    R = [list(row) for row in M]
    pivots = []
    used = [False] * n
    rank = 0
    for _ in range(n):
        # Find remaining diagonal entry with largest value (or any nonzero)
        best_idx = None
        for i in range(n):
            if not used[i]:
                if R[i][i] < 0:
                    return False, rank, pivots
                if R[i][i] > 0 and (best_idx is None or R[i][i] > R[best_idx][best_idx]):
                    best_idx = i
        if best_idx is None:
            # All remaining diagonal entries are 0; off-diagonals must vanish for PSD
            for i in range(n):
                if not used[i]:
                    for j in range(n):
                        if not used[j] and R[i][j] != 0:
                            return False, rank, pivots
            break
        used[best_idx] = True
        d = R[best_idx][best_idx]
        pivots.append(d)
        rank += 1
        col = [R[i][best_idx] for i in range(n)]
        for i in range(n):
            if not used[i]:
                for j in range(n):
                    if not used[j]:
                        R[i][j] = R[i][j] - (col[i] * col[j]) / d
        for i in range(n):
            R[i][best_idx] = Fraction(0)
            R[best_idx][i] = Fraction(0)
    return True, rank, pivots


# ---------------------------------------------------------------------------
# Quadratic field Q(sqrt(D)) and Gaussian rational Q(i) arithmetic
# ---------------------------------------------------------------------------

def qsqrt_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def qsqrt_sub(x, y):
    return (x[0] - y[0], x[1] - y[1])


def qsqrt_mul(x, y, D):
    return (x[0] * y[0] + D * x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def qsqrt_dot_2d(u, v, D):
    """Inner product of two 2D vectors whose 1st coord is Q and 2nd coord is Q*sqrt(D)."""
    return u[0] * v[0] + D * u[1] * v[1]


def qi_add(z, w):
    return (z[0] + w[0], z[1] + w[1])


def qi_sub(z, w):
    return (z[0] - w[0], z[1] - w[1])


def qi_mul(z, w):
    return (z[0] * w[0] - z[1] * w[1], z[0] * w[1] + z[1] * w[0])


def qi_inv(z):
    n2 = z[0] * z[0] + z[1] * z[1]
    require(n2 > 0, "Zero division in Q(i)")
    return (z[0] / n2, -z[1] / n2)


def qi_dot(z, w):
    return z[0] * w[0] + z[1] * w[1]


# ---------------------------------------------------------------------------
# Kim (2021) PEP Gram matrices for arbitrary GPPM step matrix h
# ---------------------------------------------------------------------------

def kim_appm_h(N):
    """Kim (2021) Eq. (25) step coefficients h_{i,k} for 1 <= k <= i <= N-1."""
    h = {}
    for i in range(1, N):
        for k in range(1, i):
            h[(i, k)] = Fraction(-2 * k, i * (i + 1))
        h[(i, i)] = Fraction(2 * i, i + 1)
    return h


def std_ppm_h(N):
    """Standard PPM step coefficients: h_{i,i} = 1, h_{i,k} = 0 for k < i."""
    h = {}
    for i in range(1, N):
        for k in range(1, i):
            h[(i, k)] = Fraction(0)
        h[(i, i)] = Fraction(1)
    return h


def build_kim_gram_matrices(h, N, adjacent_only=False):
    """Build Kim (2021) Eq. (23) matrices A_{i,j}(h), B_i(h), C in Q^{(N+1)x(N+1)}.

    Basis: u_1, ..., u_N correspond to g_1, ..., g_N; u_{N+1} corresponds to (y_0 - x_*)/R.
    Indices returned use 1-based keys matching Kim (2021).
    """
    e = mat_eye(N + 1)
    # Y[l] represents (y_l - x_*)/R for l = 0, ..., N-1
    Y = [list(e[N])]
    for l in range(1, N):
        yl = list(Y[-1])
        for k in range(1, l + 1):
            yl = vec_sub(yl, vec_scale(h[(l, k)], e[k - 1]))
        Y.append(yl)
    # X[i] represents (x_{i+1} - x_*)/R for i = 0, ..., N-1 (1-based: x_1..x_N)
    X = [vec_sub(Y[i], e[i]) for i in range(N)]

    A = {}
    if adjacent_only:
        for i in range(2, N + 1):
            A[(i - 1, i)] = mat_scale(
                Fraction(-1),
                mat_sym_outer(vec_sub(X[i - 2], X[i - 1]), vec_sub(e[i - 2], e[i - 1])),
            )
    else:
        for i in range(1, N + 1):
            for j in range(i + 1, N + 1):
                # <x_i - x_j, g_i - g_j> >= 0  <=>  tr(A_{i,j} Z) <= 0
                A[(i, j)] = mat_scale(Fraction(-1), mat_sym_outer(vec_sub(X[i - 1], X[j - 1]), vec_sub(e[i - 1], e[j - 1])))
    B = {}
    if adjacent_only:
        B[N] = mat_scale(Fraction(-1), mat_sym_outer(X[N - 1], e[N - 1]))
    else:
        for i in range(1, N + 1):
            # <x_i - x_*, g_i> >= 0  <=>  tr(B_i Z) <= 0
            B[i] = mat_scale(Fraction(-1), mat_sym_outer(X[i - 1], e[i - 1]))
    C = mat_outer(e[N], e[N])
    return A, B, C


# ---------------------------------------------------------------------------
# Check 1: Lemma 1 & Proposition 4.1 equivalence + Hilbert-space SOS identity
# ---------------------------------------------------------------------------

def verify_check1_lemma1_and_sos():
    # Test on an exact 2D affine monotone operator M(x) = [[1/3, 2/5], [-2/5, 1/2]] (x - x_*)
    M_mat = [
        [Fraction(1, 3), Fraction(2, 5)],
        [Fraction(-2, 5), Fraction(1, 2)],
    ]
    x_star = [Fraction(3, 7), Fraction(-5, 11)]
    x0 = [Fraction(11, 5), Fraction(-2, 3)]
    lam = Fraction(7, 4)

    I2 = mat_eye(2)
    J_inv = mat_add(I2, mat_scale(lam, M_mat))
    J_lin = mat_inv(J_inv)

    def resolvent(y):
        return vec_add(x_star, mat_vec(J_lin, vec_sub(y, x_star)))

    N_max = 25
    # Run recursive APPM (Kim Proposition 4.1)
    xs_rec = [None]
    ys_rec = [list(x0)]
    qs_rec = [None]
    y_m1 = list(x0)
    x_prev = list(x0)
    for i in range(N_max):
        x_next = resolvent(ys_rec[i])
        q_next = vec_scale(Fraction(1) / lam, vec_sub(ys_rec[i], x_next))
        # Verify q_next == M(x_next)
        Mx = mat_vec(M_mat, vec_sub(x_next, x_star))
        require(q_next == Mx, f"Resolvent check failed at step {i+1}")
        xs_rec.append(x_next)
        qs_rec.append(q_next)
        c = Fraction(i, i + 2)
        y_next = vec_add(
            x_next,
            vec_sub(
                vec_scale(c, vec_sub(x_next, x_prev)),
                vec_scale(c, vec_sub(x_prev, y_m1)),
            ),
        )
        ys_rec.append(y_next)
        y_m1 = ys_rec[i]
        x_prev = x_next

    # Run GPPM matrix form (Kim Eq. (25))
    h = kim_appm_h(N_max)
    ys_gppm = [list(x0)]
    xs_gppm = [None]
    qs_gppm = [None]
    for i in range(N_max):
        x_next = resolvent(ys_gppm[i])
        q_next = vec_scale(Fraction(1) / lam, vec_sub(ys_gppm[i], x_next))
        xs_gppm.append(x_next)
        qs_gppm.append(q_next)
        if i < N_max - 1:
            y_next = list(ys_gppm[i])
            for k in range(1, i + 2):
                y_next = vec_add(y_next, vec_scale(h[(i + 1, k)], vec_sub(xs_gppm[k], ys_gppm[k - 1])))
            ys_gppm.append(y_next)

    # Check exact agreement across recursive APPM, GPPM, Lemma 1 (L1)-(L2), and Theorem 1 (SOS)
    S_sum = vec_zero(2)
    for n in range(1, N_max + 1):
        require(xs_rec[n] == xs_gppm[n], f"APPM vs GPPM x mismatch at n={n}")
        require(qs_rec[n] == qs_gppm[n], f"APPM vs GPPM q mismatch at n={n}")
        # Check (L1): y_{n-1} = x_0 - (2*lam/n) * S_{n-1}
        y_l1 = vec_sub(x0, vec_scale(Fraction(2, n) * lam, S_sum))
        require(ys_rec[n - 1] == y_l1, f"Lemma 1 (L1) y mismatch at n={n}")
        x_l1 = vec_sub(y_l1, vec_scale(lam, qs_rec[n]))
        require(xs_rec[n] == x_l1, f"Lemma 1 (L1) x mismatch at n={n}")
        # Check (L2) for n >= 2
        if n >= 2:
            lhs_l2 = vec_scale(Fraction((n - 1) * n) / lam, vec_sub(xs_rec[n - 1], xs_rec[n]))
            rhs_l2 = vec_sub(
                vec_scale(Fraction((n - 1) * n), vec_add(qs_rec[n], qs_rec[n - 1])),
                vec_scale(Fraction(2), S_sum),
            )
            require(lhs_l2 == rhs_l2, f"Lemma 1 (L2) mismatch at n={n}")
        # Check exact (SOS) identity for every n = 1..N_max
        lhs_sos = vec_norm2(vec_sub(x0, x_star)) / (Fraction(4 * n) * lam) - vec_dot(vec_sub(xs_rec[n], x_star), qs_rec[n])
        mono_sum = Fraction(0)
        for i in range(2, n + 1):
            term = vec_dot(vec_sub(xs_rec[i - 1], xs_rec[i]), vec_sub(qs_rec[i - 1], qs_rec[i]))
            require(term >= 0, f"Monotonicity violated at i={i}")
            mono_sum += Fraction((i - 1) * i, n) * term
        sq_vec = vec_sub(qs_rec[n], vec_scale(Fraction(1, 2 * n) / lam, vec_sub(x0, x_star)))
        sq_term = lam * Fraction(n) * vec_norm2(sq_vec)
        require(lhs_sos == mono_sum + sq_term, f"Theorem 1 (SOS) identity mismatch at n={n}")
        require(lhs_sos >= 0, f"Theorem 1 upper bound violated at n={n}")
        # Update S_sum = sum_{k=1}^n k q_k
        S_sum = vec_add(S_sum, vec_scale(Fraction(n), qs_rec[n]))

    return f"N=1..{N_max} recursive/GPPM/L1/L2/SOS exact match"


# ---------------------------------------------------------------------------
# Check 2: Theorem 1 Rank-1 Rational PEP Dual Certificate + 1D Tightness
# ---------------------------------------------------------------------------

def verify_check2_theorem1_dual_and_tightness():
    N_max = 30
    for N in range(1, N_max + 1):
        h = kim_appm_h(N)
        A, B, C = build_kim_gram_matrices(h, N, adjacent_only=True)
        S = mat_add(B[N], mat_scale(Fraction(1, 4 * N), C))
        for i in range(2, N + 1):
            S = mat_add(S, mat_scale(Fraction((i - 1) * i, N), A[(i - 1, i)]))
        # Expected exact rank-1 matrix N * (u_N - (1/(2N)) u_{N+1})(...)^T
        v = vec_zero(N + 1)
        v[N - 1] = Fraction(1)
        v[N] = Fraction(-1, 2 * N)
        expected = mat_scale(Fraction(N), mat_outer(v, v))
        require(S == expected, f"Theorem 1 dual matrix mismatch at N={N}")
        is_psd, rank, pivots = exact_psd_ldlt(S)
        require(is_psd and rank == 1 and pivots == [Fraction(N)], f"Theorem 1 LDL^T failed at N={N}")

    # 1D tight witness phi(u, 0) = c |u| with c = R / (2 * lam * N), including R = 0
    param_cases = [
        (Fraction(0), Fraction(1)),
        (Fraction(1), Fraction(1)),
        (Fraction(7, 3), Fraction(1, 5)),
        (Fraction(5, 2), Fraction(11, 4)),
    ]
    for R, lam in param_cases:
        for N in range(1, N_max + 1):
            c = R / (Fraction(2 * N) * lam)

            def prox_abs(y):
                # Exact prox_{lam * c * |.|}(y)
                thr = lam * c
                if y > thr:
                    return y - thr
                if y < -thr:
                    return y + thr
                return Fraction(0)

            x_prev = R
            y_cur = R
            y_prev = R
            xs = [R]
            qs = [None]
            for i in range(N):
                x_next = prox_abs(y_cur)
                q_next = (y_cur - x_next) / lam
                # Check q_next in partial (c |.|)(x_next)
                if x_next > 0:
                    require(q_next == c, f"Subdiff mismatch x>0 at N={N}, i={i}")
                elif x_next < 0:
                    require(q_next == -c, f"Subdiff mismatch x<0 at N={N}, i={i}")
                else:
                    require(-c <= q_next <= c, f"Subdiff mismatch x=0 at N={N}, i={i}")
                xs.append(x_next)
                qs.append(q_next)
                coeff = Fraction(i, i + 2)
                y_next = x_next + coeff * (x_next - x_prev) - coeff * (x_prev - y_prev)
                y_prev = y_cur
                x_prev = x_next
                y_cur = y_next

            gap_phi = c * abs(xs[N]) - Fraction(0)
            gap_ip = xs[N] * qs[N]
            target = (R * R) / (Fraction(4 * N) * lam)
            require(gap_phi == target, f"1D tight phi gap mismatch at N={N}, R={R}, lam={lam}")
            require(gap_ip == target, f"1D tight <x_N,q_N> mismatch at N={N}, R={R}, lam={lam}")
            # Verify both SOS slack terms vanish
            for i in range(2, N + 1):
                require((xs[i - 1] - xs[i]) * (qs[i - 1] - qs[i]) == 0, "SOS mono term nonzero on tight witness")
            require(qs[N] == R / (Fraction(2 * N) * lam), "SOS square term nonzero on tight witness")

    return f"N=1..{N_max} exact rank-1 Q duals + 1D tight witness (incl. R=0, N=1)"


# ---------------------------------------------------------------------------
# Check 3: Theorem 2(a) Span-Respecting Monotone Lower Bound in R^N
# ---------------------------------------------------------------------------

def build_nilpotent_shift_operator(N):
    U = mat_zero(N, N)
    for j in range(N - 1):
        U[j + 1][j] = Fraction(1)
    I_N = mat_eye(N)
    A = mat_mul(mat_sub(I_N, U), mat_inv(mat_add(I_N, U)))
    w = [Fraction(1 if j % 2 == 0 else -1) for j in range(N)]
    return U, A, w


def verify_check3_theorem2a_span_monotone():
    N_max = 14
    lam = Fraction(3, 5)
    for N in range(1, N_max + 1):
        U, A, w = build_nilpotent_shift_operator(N)
        I_N = mat_eye(N)
        # Verify A(I + U) == I - U
        require(mat_mul(A, mat_add(I_N, U)) == mat_sub(I_N, U), f"A_N identity failed at N={N}")
        # Verify (1/2)(A + A^T) == w w^T
        A_sym = mat_scale(Fraction(1, 2), mat_add(A, mat_transpose(A)))
        require(A_sym == mat_outer(w, w), f"Rank-1 symmetric part failed at N={N}")
        # Verify exact resolvent (I + A)^{-1} == (1/2)(I + U)
        J_lin = mat_inv(mat_add(I_N, A))
        require(J_lin == mat_scale(Fraction(1, 2), mat_add(I_N, U)), f"Resolvent formula failed at N={N}")

        # Scale R^2 = N so x_* = (1, 1, ..., 1) in Q^N and R^2 / (4 * lam * N) = 1 / (4 * lam)
        x_star = [Fraction(1) for _ in range(N)]
        R2 = vec_norm2(x_star)
        require(R2 == Fraction(N), "R^2 scaling check")
        expected_gap = R2 / (Fraction(4 * N) * lam)

        def res_M(y):
            return vec_add(x_star, mat_vec(J_lin, vec_sub(y, x_star)))

        # Test 4 distinct span-respecting algorithms:
        # (1) Kim APPM, (2) Standard PPM, (3) Halpern (y_k = (1/(k+1))y_0 + (k/(k+1))(2 x_k - y_{k-1})),
        # (4) Nonlinear state-dependent adaptive span algorithm
        algos = ["appm", "std_ppm", "halpern", "nonlinear_adaptive_span"]
        for algo in algos:
            y = vec_zero(N)
            ys = [y]
            xs = []
            gs = []
            y_prev = vec_zero(N)
            x_prev = vec_zero(N)
            for k in range(N):
                # Verify y_k in span{e_1, ..., e_k}
                for coord in range(k, N):
                    require(y[coord] == 0, f"{algo} span leak at N={N}, k={k}, coord={coord}")
                x_k = res_M(y)
                g_k = vec_sub(y, x_k)  # lam * q_k
                q_k = vec_scale(Fraction(1) / lam, g_k)
                # Verify q_k == (1/lam) A (x_k - x_*)
                require(q_k == vec_scale(Fraction(1) / lam, mat_vec(A, vec_sub(x_k, x_star))), "M(x_k) mismatch")
                # Verify Lemma 2 (L2-w): w^T (x_k - x_*) = (1/2) (-1)^N
                expected_wx = Fraction(1 if N % 2 == 0 else -1, 2)
                require(vec_dot(w, vec_sub(x_k, x_star)) == expected_wx, f"L2-w failed at N={N}, k={k}")
                xs.append(x_k)
                gs.append(g_k)
                if k == N - 1:
                    gap = vec_dot(vec_sub(x_k, x_star), q_k)
                    require(gap == expected_gap, f"Theorem 2(a) gap mismatch for {algo} at N={N}")
                else:
                    if algo == "appm":
                        c = Fraction(k, k + 2)
                        y_next = vec_add(
                            x_k,
                            vec_sub(vec_scale(c, vec_sub(x_k, x_prev)), vec_scale(c, vec_sub(x_prev, y_prev))),
                        )
                    elif algo == "std_ppm":
                        y_next = list(x_k)
                    elif algo == "halpern":
                        # Reflected Halpern: y_{k+1} = (k+1)/(k+2) * (2 x_k - y_k)
                        reflected = vec_sub(vec_scale(Fraction(2), x_k), y)
                        y_next = vec_scale(Fraction(k + 1, k + 2), reflected)
                    else:
                        # Nonlinear state-dependent adaptive span weights (bounded bit-length)
                        y_next = vec_zero(N)
                        for j in range(k + 1):
                            n2 = vec_norm2(gs[j])
                            regime_num = 3 if n2 > Fraction(1, 2) else 5
                            w_j = Fraction((-1) ** j * (j + 1) * regime_num, 2 * (k + 3))
                            y_next = vec_add(y_next, vec_scale(w_j, gs[j]))
                    y_prev = y
                    x_prev = x_k
                    y = y_next
                    ys.append(y)

    return f"N=1..{N_max} exact lower bound verified across 4 span algorithms (incl. nonlinear adaptive)"


# ---------------------------------------------------------------------------
# Check 4: Theorem 2(b) Exact Convex-Concave Saddle-Point Lower Bound in R^{2N}
# ---------------------------------------------------------------------------

def verify_check4_theorem2b_saddle_lower_bound():
    N_max = 12
    for lam in [Fraction(1), Fraction(3, 7)]:
        for N in range(1, N_max + 1):
            U, A, w = build_nilpotent_shift_operator(N)
            A_skew = mat_scale(Fraction(1, 2), mat_sub(A, mat_transpose(A)))
            # Verify A_skew^T == -A_skew
            require(mat_transpose(A_skew) == mat_scale(Fraction(-1), A_skew), "Skew check failed")

            # Scale r = sqrt(N) so R^2 = 2N, u_* = v_* = 1_N, coeff = r / (2*lam*sqrt(N)) = 1 / (2*lam)
            u_star = [Fraction(1) for _ in range(N)]
            v_star = [Fraction(1) for _ in range(N)]
            R2 = vec_norm2(u_star) + vec_norm2(v_star)
            require(R2 == Fraction(2 * N), "Saddle R^2 scaling")
            c_abs = Fraction(1, 2) / lam

            def phi_N(u, v):
                du = vec_sub(u, u_star)
                dv = vec_sub(v, v_star)
                return (
                    c_abs * abs(vec_dot(w, du))
                    - c_abs * abs(vec_dot(w, dv))
                    + (Fraction(1) / lam) * vec_dot(du, mat_vec(A_skew, dv))
                )

            # Verify saddle-point inequalities at (u_*, v_*) on test vectors
            require(phi_N(u_star, v_star) == 0, "phi(u_*, v_*) != 0")
            for idx in range(N):
                probe = [Fraction(1 if j == idx else -2) for j in range(N)]
                require(phi_N(probe, v_star) >= 0, "Saddle min inequality failed")
                require(phi_N(u_star, probe) <= 0, "Saddle max inequality failed")

            # Simulate joint span-respecting algorithms (APPM, Std PPM, Nonlinear adaptive span)
            J_lin = mat_scale(Fraction(1, 2), mat_add(mat_eye(N), U))
            expected_gap = R2 / (Fraction(4 * N) * lam)

            for algo in ["appm", "std_ppm", "nonlinear_adaptive_span"]:
                yu = vec_zero(N)
                yv = vec_zero(N)
                yu_prev = vec_zero(N)
                yv_prev = vec_zero(N)
                xu_prev = vec_zero(N)
                xv_prev = vec_zero(N)
                gu_hist = []
                gv_hist = []
                for k in range(N):
                    require(yu == yv and yu[N - 1] == 0, f"Diagonal / zero-chain violated at N={N}, k={k}")
                    # Candidate diagonal resolvent (x, x)
                    x_cand = vec_add(u_star, mat_vec(J_lin, vec_sub(yu, u_star)))
                    # Explicitly verify (x_cand, x_cand) solves (y - x, y - x) = lam * (grad_u phi, -grad_v phi)
                    wx = vec_dot(w, vec_sub(x_cand, u_star))
                    require(wx != 0, "Kink hit unexpectedly")
                    sgn = Fraction(1) if wx > 0 else Fraction(-1)
                    grad_u = vec_add(
                        vec_scale(c_abs * sgn, w),
                        vec_scale(Fraction(1) / lam, mat_vec(A_skew, vec_sub(x_cand, v_star))),
                    )
                    neg_grad_v = vec_add(
                        vec_scale(c_abs * sgn, w),
                        vec_scale(Fraction(-1) / lam, mat_vec(mat_transpose(A_skew), vec_sub(x_cand, u_star))),
                    )
                    require(vec_scale(lam, grad_u) == vec_sub(yu, x_cand), "Saddle resolvent u-equation failed")
                    require(vec_scale(lam, neg_grad_v) == vec_sub(yv, x_cand), "Saddle resolvent v-equation failed")
                    gu = vec_sub(yu, x_cand)
                    gv = vec_sub(yv, x_cand)
                    gu_hist.append(gu)
                    gv_hist.append(gv)
                    if k == N - 1:
                        gap_saddle = phi_N(x_cand, v_star) - phi_N(u_star, x_cand)
                        require(gap_saddle == expected_gap, f"Theorem 2(b) saddle gap mismatch at N={N}, {algo}")
                    else:
                        if algo == "appm":
                            c = Fraction(k, k + 2)
                            yu_next = vec_add(x_cand, vec_sub(vec_scale(c, vec_sub(x_cand, xu_prev)), vec_scale(c, vec_sub(xu_prev, yu_prev))))
                            yv_next = vec_add(x_cand, vec_sub(vec_scale(c, vec_sub(x_cand, xv_prev)), vec_scale(c, vec_sub(xv_prev, yv_prev))))
                        elif algo == "std_ppm":
                            yu_next = list(x_cand)
                            yv_next = list(x_cand)
                        else:
                            yu_next = vec_zero(N)
                            yv_next = vec_zero(N)
                            for j in range(k + 1):
                                n2 = vec_norm2(gu_hist[j])
                                tag = 2 if n2 > Fraction(1, 3) else -3
                                wt = Fraction((2 * j + 1) * tag, 3 * (k + 2))
                                yu_next = vec_add(yu_next, vec_scale(wt, gu_hist[j]))
                                yv_next = vec_add(yv_next, vec_scale(wt, gv_hist[j]))
                        yu_prev, yv_prev = yu, yv
                        xu_prev, xv_prev = x_cand, x_cand
                        yu, yv = yu_next, yv_next

    return f"N=1..{N_max} exact convex-concave saddle-point lower bound across 3 algorithms and 2 lambdas"


# ---------------------------------------------------------------------------
# Check 5: Theorem 2(c) Non-Span Deterministic Resisting Oracle in R^{2N-1}
# ---------------------------------------------------------------------------

def rational_householder(u):
    """Exact rational orthogonal Householder matrix H = I - 2 (u u^T)/(u^T u)."""
    d = len(u)
    n2 = vec_norm2(u)
    require(n2 > 0, "Zero Householder vector")
    return mat_sub(mat_eye(d), mat_scale(Fraction(2) / n2, mat_outer(u, u)))


def verify_check5_theorem2c_nonspan_oracle():
    """Verify Theorem 2(c) in R^{2N-1} with exact rational orthonormal bases (via Householder).

    We simulate a genuinely NON-SPAN deterministic algorithm that injects arbitrary
    components outside the span of past oracle outputs (including orthogonal complement
    components), verify causal oracle consistency against the fixed affine operator M on
    R^{2N-1}, verify maximal monotonicity on all of R^{2N-1}, and verify
    <x_N - x_*, q_N> = R^2/(4*lam*N) + (1/(4*lam)) ||P_perp y_{N-1}||^2 >= R^2/(4*lam*N)
    with strict inequality whenever P_perp y_{N-1} != 0.
    """
    lam = Fraction(5, 3)
    for N in range(1, 9):
        d = 2 * N - 1
        # Build a nontrivial rational orthogonal matrix Q in Q^{d x d} via product of Householder reflections
        Q = mat_eye(d)
        if d >= 2:
            u1 = [Fraction(i + 1) for i in range(d)]
            Q = mat_mul(Q, rational_householder(u1))
            u2 = [Fraction((-1) ** i * (2 * i + 1)) for i in range(d)]
            Q = mat_mul(Q, rational_householder(u2))
        require(mat_mul(mat_transpose(Q), Q) == mat_eye(d), f"Q not orthogonal at d={d}")

        # Let columns of Q be q_0, ..., q_{d-1}.
        # Assign e_1, ..., e_N to columns 0, 2, 4, ..., 2*(N-1) of Q,
        # and extra off-span directions z_1, ..., z_{N-1} to columns 1, 3, ..., 2*(N-1)-1 of Q.
        cols = [[Q[r][c] for r in range(d)] for c in range(d)]
        e_basis = [cols[2 * j] for j in range(N)]
        z_extra = [cols[2 * j + 1] for j in range(N - 1)]

        # Run a non-span algorithm: at step k (1 <= k <= N-1), y_k uses BOTH span(e_1..e_k)
        # AND an off-span vector z_k (which is orthogonal to e_1..e_N, representing an arbitrary
        # off-span guess perpendicular to the adversary's future e_{k+1}..e_N!).
        # Scale R^2 = N so x_* = sum_{j=1}^N e_j has ||x_*||^2 = N.
        x_star = vec_zero(d)
        for ej in e_basis:
            x_star = vec_add(x_star, ej)
        R2 = vec_norm2(x_star)
        require(R2 == Fraction(N), "Non-span R^2 check")

        # Adversary transcript computed causally (using ONLY e_1..e_{k+1} at step k)
        ys = [vec_zero(d)]
        xs_adv = []
        for k in range(N):
            yk = ys[k]
            # Verify causality: yk is orthogonal to e_{k+1}, ..., e_N
            for m in range(k, N):
                require(vec_dot(e_basis[m], yk) == 0, f"Causality orthogonality violated at N={N}, k={k}, m={m}")
            # Causal adversary answer (Eq. (Adv)): (1/2) y_k + (1/2) sum_{j=0}^{k-1} <e_{j+1}, y_k> e_{j+2} + (1/2) e_1
            xk = vec_add(vec_scale(Fraction(1, 2), yk), vec_scale(Fraction(1, 2), e_basis[0]))
            for j in range(k):
                xk = vec_add(xk, vec_scale(Fraction(1, 2) * vec_dot(e_basis[j], yk), e_basis[j + 1]))
            xs_adv.append(xk)
            if k < N - 1:
                # Non-span deterministic query: mix past iterates + off-span z_k!
                y_next = vec_scale(Fraction(3, 4), xk)
                y_next = vec_add(y_next, vec_scale(Fraction(k + 2, 5), z_extra[k]))
                ys.append(y_next)

        # Now build the FIXED global affine operator M on R^d:
        # U = sum_{j=0}^{N-2} e_{j+1} e_j^T
        U_full = mat_zero(d, d)
        for j in range(N - 1):
            U_full = mat_add(U_full, mat_outer(e_basis[j + 1], e_basis[j]))
        I_d = mat_eye(d)
        A_full = mat_mul(mat_sub(I_d, U_full), mat_inv(mat_add(I_d, U_full)))
        # Verify maximal monotonicity: (1/2)(A_full + A_full^T) is PSD on all of R^d!
        A_full_sym = mat_scale(Fraction(1, 2), mat_add(A_full, mat_transpose(A_full)))
        is_psd, rank_sym, _ = exact_psd_ldlt(A_full_sym)
        # On V_N symmetric part has rank 1; on V_N^perp (dim N-1) it is I_{N-1}; total rank = N!
        require(is_psd and rank_sym == N, f"Global A_full PSD/rank check failed at N={N}: psd={is_psd}, rank={rank_sym}")

        # Verify exact transcript consistency: J_{lam M}(y_k) == x_adv[k] for EVERY k = 0..N-1!
        J_full = mat_inv(mat_add(I_d, A_full))
        for k in range(N):
            x_fixed = vec_add(x_star, mat_vec(J_full, vec_sub(ys[k], x_star)))
            require(x_fixed == xs_adv[k], f"Fixed-operator transcript mismatch at N={N}, k={k}")

        # Verify final duality gap formula and lower bound >= R^2 / (4 * lam * N)
        xN = xs_adv[N - 1]
        qN = vec_scale(Fraction(1) / lam, vec_sub(ys[N - 1], xN))
        gap = vec_dot(vec_sub(xN, x_star), qN)
        # Compute ||P_perp y_{N-1}||^2 directly
        p_perp_norm2 = sum((vec_dot(z, ys[N - 1]) ** 2 for z in z_extra), Fraction(0))
        expected_exact = (R2 / (Fraction(4 * N) * lam)) + p_perp_norm2 / (Fraction(4) * lam)
        require(gap == expected_exact, f"Theorem 2(c) exact gap identity failed at N={N}")
        require(gap >= R2 / (Fraction(4 * N) * lam), f"Theorem 2(c) lower bound failed at N={N}")
        if N >= 2:
            require(p_perp_norm2 > 0 and gap > R2 / (Fraction(4 * N) * lam), "Off-span penalty should be strictly positive")

    return "N=1..8 non-span Householder resisting oracle in R^{2N-1} exact match"


# ---------------------------------------------------------------------------
# Check 6: Theorem 3(a) Complete N=2 GPPM Phase Diagram (All 5 Regimes)
# ---------------------------------------------------------------------------

def verify_check6_theorem3a_n2_phase_diagram():
    test_hs = [
        Fraction(-5), Fraction(-3), Fraction(-2), Fraction(-3, 2), Fraction(-1),
        Fraction(-9, 10), Fraction(-4, 5), Fraction(-3, 4), Fraction(-3, 5), Fraction(-1, 2),
        Fraction(-1, 3), Fraction(-1, 4), Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(1),
        Fraction(6, 5), Fraction(4, 3), Fraction(3, 2), Fraction(7, 4), Fraction(9, 5), Fraction(2),
        Fraction(5, 2), Fraction(3), Fraction(5),
    ]
    for h_val in test_hs:
        h_map = {(1, 1): h_val}
        A, B, C = build_kim_gram_matrices(h_map, 2)
        A12 = A[(1, 2)]
        B1 = B[1]
        B2 = B[2]

        # Select dual (a, b1, c) and exact factorization from the 5 regimes
        if h_val <= -1 or h_val >= 2:
            a = Fraction(0)
            b1 = h_val * (h_val - 1) / 2
            c = (h_val - 1) ** 2 / 4
            v1 = [h_val / 2, Fraction(1), Fraction(-1, 2)]
            v2 = [Fraction(1), Fraction(0), Fraction(-1)]
            fac = mat_add(mat_outer(v1, v1), mat_scale(h_val * (h_val - 2) / 4, mat_outer(v2, v2)))
            # Primal 1D witness
            g1 = Fraction(1)
            g2 = (Fraction(1) - h_val) / 2
            x1 = Fraction(1) - g1
            x2 = Fraction(1) - h_val * g1 - g2
            require(x1 * g1 >= 0 and (x1 - x2) * (g1 - g2) >= 0 and x2 * g2 == c, f"Regime 1/5 witness failed at h={h_val}")
        elif h_val <= Fraction(-1, 2):
            a = -(1 + h_val) / h_val
            b1 = -2 * h_val - 1
            c = -h_val
            v1 = [-1 - h_val / 2, Fraction(1), h_val / 2]
            v2 = [Fraction(1), Fraction(0), Fraction(-1)]
            fac = mat_add(mat_scale(Fraction(-1) / h_val, mat_outer(v1, v1)), mat_scale(Fraction(-3, 4) * h_val, mat_outer(v2, v2)))
            # Primal 1D witness
            g1 = Fraction(1)
            g2 = Fraction(1)
            x1 = Fraction(1) - g1
            x2 = Fraction(1) - h_val * g1 - g2
            require(x1 * g1 >= 0 and (x1 - x2) * (g1 - g2) >= 0 and x2 * g2 == c, f"Regime 2 witness failed at h={h_val}")
        elif h_val <= 1:
            a = Fraction(1)
            b1 = Fraction(0)
            c = Fraction(1, 4) / (h_val + 1)
            v1 = [(h_val - 1) / 2, Fraction(1), Fraction(-1, 4)]
            v2 = [Fraction(1), Fraction(0), Fraction(-1, 2) / (h_val + 1)]
            fac = mat_add(mat_scale(Fraction(2), mat_outer(v1, v1)), mat_scale((1 - h_val) * (h_val + 1) / 2, mat_outer(v2, v2)))
            # Primal 1D witness
            g1 = Fraction(1, 2) / (h_val + 1)
            g2 = g1
            x1 = Fraction(1) - g1
            x2 = Fraction(1) - h_val * g1 - g2
            require(x1 * g1 >= 0 and (x1 - x2) * (g1 - g2) >= 0 and x2 * g2 == c, f"Regime 3 witness failed at h={h_val}")
        else:
            # 1 < h_val < 2
            a = (2 - h_val) / h_val
            b1 = h_val - 1
            c = h_val / 8
            v1 = [h_val - 1, Fraction(1), -h_val / 4]
            fac = mat_scale(Fraction(2) / h_val, mat_outer(v1, v1))
            # Primal 2D witness in Q(sqrt(3)): (p, q) represents (p, q * sqrt(3))
            g1 = (Fraction(1, 4), Fraction(1, 4))
            g2 = (Fraction(1, 4), -(h_val - 1) / 4)
            x1 = (Fraction(3, 4), Fraction(-1, 4))
            x2 = ((3 - h_val) / 4, Fraction(-1, 4))
            require(x2[0] == 1 - h_val * g1[0] - g2[0] and x2[1] == -h_val * g1[1] - g2[1], "2D x2 update")
            require(qsqrt_dot_2d(x1, g1, 3) == 0, "2D <x1,g1>")
            dx = (x1[0] - x2[0], x1[1] - x2[1])
            dg = (g1[0] - g2[0], g1[1] - g2[1])
            require(qsqrt_dot_2d(dx, dg, 3) == 0, "2D <x1-x2,g1-g2>")
            require(qsqrt_dot_2d(x2, g2, 3) == c, f"2D <x2,g2> mismatch at h={h_val}")
            # Verify 1D impossibility bound: h(3h-4)/16 < h/8 for h in (1, 2)
            require(h_val * (3 * h_val - 4) / 16 < c, "1D impossibility check failed")

        require(a >= 0 and b1 >= 0 and c >= Fraction(1, 8), f"Dual sign / global min check failed at h={h_val}")
        if h_val != 1:
            require(c > Fraction(1, 8), f"Uniqueness of h=1 minimizer failed at h={h_val}")

        S = mat_add(mat_add(B2, mat_scale(a, A12)), mat_add(mat_scale(b1, B1), mat_scale(c, C)))
        require(S == fac, f"N=2 exact factorization mismatch at h={h_val}")
        is_psd, _, _ = exact_psd_ldlt(S)
        require(is_psd, f"N=2 LDL^T PSD check failed at h={h_val}")

    return f"All 5 regimes ({len(test_hs)} rational h points incl. boundaries) exact dual + primal + d_min=2 on (1,2)"


# ---------------------------------------------------------------------------
# Check 7: Theorem 3(b) Exact N=3 Std PPM (27/256) + 3(c) All-N >= 3 Separation
# ---------------------------------------------------------------------------

def verify_check7_theorem3bc_std_ppm():
    # Part (b): Exact N=3 Standard PPM dual certificate + Q(sqrt(7)) primal witness
    A, B, C = build_kim_gram_matrices(std_ppm_h(3), 3)
    a12 = Fraction(3, 8)
    a23 = Fraction(5, 3)
    b1 = Fraction(9, 64)
    c3 = Fraction(27, 256)
    S = mat_add(
        mat_add(B[3], mat_scale(c3, C)),
        mat_add(mat_scale(a12, A[(1, 2)]), mat_add(mat_scale(a23, A[(2, 3)]), mat_scale(b1, B[1]))),
    )
    l1 = [Fraction(1), Fraction(-4, 3), Fraction(32, 9), Fraction(-1, 2)]
    l2 = [Fraction(0), Fraction(1), Fraction(8, 3), Fraction(-3, 4)]
    S_fac = mat_add(mat_scale(Fraction(9, 64), mat_outer(l1, l1)), mat_scale(Fraction(1, 8), mat_outer(l2, l2)))
    require(S == S_fac, "N=3 Standard PPM exact rank-2 factorization mismatch")
    is_psd, rank, _ = exact_psd_ldlt(S)
    require(is_psd and rank == 2, f"N=3 Standard PPM PSD/rank failed: psd={is_psd}, rank={rank}")

    # Exact Q(sqrt(7)) primal witness
    g = [
        (Fraction(1, 8), Fraction(1, 8)),
        (Fraction(15, 64), Fraction(3, 64)),
        (Fraction(99, 512), Fraction(-9, 512)),
    ]
    x = []
    cur = (Fraction(1), Fraction(0))
    for gk in g:
        cur = (cur[0] - gk[0], cur[1] - gk[1])
        x.append(cur)
    require(qsqrt_dot_2d(x[0], g[0], 7) == 0, "N=3 <x1,g1> != 0")
    require(qsqrt_dot_2d(x[1], g[1], 7) == Fraction(3, 32), "N=3 <x2,g2> != 3/32")
    require(qsqrt_dot_2d(x[2], g[2], 7) == c3, "N=3 <x3,g3> != 27/256")
    for i in range(3):
        for j in range(i + 1, 3):
            dx = (x[i][0] - x[j][0], x[i][1] - x[j][1])
            dg = (g[i][0] - g[j][0], g[i][1] - g[j][1])
            require(qsqrt_dot_2d(dx, dg, 7) == 0, f"N=3 <x{i+1}-x{j+1}, g{i+1}-g{j+1}> != 0")
    require(c3 > Fraction(1, 12), "27/256 > 1/12")

    # Part (c): Exact rational 2D witness in Q(i) for EVERY N = 3..40
    N_max = 40
    for N in range(3, N_max + 1):
        w = Fraction(1, N)
        step_inv = qi_inv((Fraction(1), w))
        xs = []
        qs = []
        cur_x = (Fraction(1), Fraction(0))
        for _ in range(1, N):
            cur_x = qi_mul(cur_x, step_inv)
            q_k = qi_mul((Fraction(0), w), cur_x)
            xs.append(cur_x)
            qs.append(q_k)
        # Step N: q_N = ((1+i)/2) * w * x_{N-1}
        q_N = qi_mul((w / 2, w / 2), xs[-1])
        x_N = qi_sub(xs[-1], q_N)
        xs.append(x_N)
        qs.append(q_N)

        # Verify standard PPM update x_{k-1} - x_k == q_k for all k = 1..N
        prev = (Fraction(1), Fraction(0))
        for k in range(N):
            require(qi_sub(prev, xs[k]) == qs[k], f"Std PPM update failed at N={N}, k={k+1}")
            prev = xs[k]

        # Independently check ALL N + N*(N-1)/2 monotonicity inequalities
        for k in range(N):
            require(qi_dot(xs[k], qs[k]) >= 0, f"<x_k,q_k> < 0 at N={N}, k={k+1}")
        for i in range(N):
            for j in range(i + 1, N):
                require(qi_dot(qi_sub(xs[i], xs[j]), qi_sub(qs[i], qs[j])) >= 0, f"Mono failed at N={N}, ({i+1},{j+1})")

        # Check alternating series bounds a_m > 1/2, b_m >= 0 for u_m = (1 + i/N)^m, m = 0..N-2
        u_m = (Fraction(1), Fraction(0))
        for m in range(N - 1):
            require(u_m[0] > Fraction(1, 2) and u_m[1] >= 0, f"Alternating bound failed at N={N}, m={m}")
            u_m = qi_mul(u_m, (Fraction(1), w))

        # Check exact gap formula and strict violation of 1/(4N) by > 28/27
        gap = qi_dot(xs[-1], qs[-1])
        expected_gap = (Fraction(1, 2 * N) * (Fraction(1) - w)) / ((Fraction(1) + w * w) ** (N - 1))
        require(gap == expected_gap, f"Std PPM gap formula mismatch at N={N}")
        require(gap * Fraction(4 * N) > Fraction(28, 27), f"Std PPM ratio <= 28/27 at N={N}")
        # Check universal upper bound g <= 1 / (2*(sqrt(N) + 1)) <=> 2*g <= 1 and 4*g^2*N <= (1 - 2*g)^2
        require(2 * gap < 1 and 4 * gap * gap * N <= (1 - 2 * gap) ** 2, f"Universal upper bound violated at N={N}")

    return f"Exact N=3 (27/256 in Q(sqrt(7))) + N=3..{N_max} exact Q(i) separation witnesses"


# ---------------------------------------------------------------------------
# Check 8: Theorem 4 Preconditioned PDHG + Exact Beta-Cocoercive Forward Bound
# ---------------------------------------------------------------------------

def verify_check8_theorem4_precond_and_cocoercive():
    # Part (a): Preconditioned APPM / PDHG on phi(u, v) = (1/2) a u^2 + K u v - (1/2) b v^2
    # with P = [[1/tau, -K], [-K, 1/sigma]] > 0 (tau * sigma * K^2 < 1), lam = 1
    tau = Fraction(1, 2)
    sigma = Fraction(2, 5)
    K = Fraction(1, 2)
    a_q = Fraction(3, 4)
    b_q = Fraction(2, 3)
    require(tau * sigma * K * K < 1, "PDHG step condition")
    P = [
        [Fraction(1) / tau, -K],
        [-K, Fraction(1) / sigma],
    ]
    is_psd_P, rank_P, _ = exact_psd_ldlt(P)
    require(is_psd_P and rank_P == 2, "P must be SPD")

    M_saddle = [
        [a_q, K],
        [-K, b_q],
    ]
    # Preconditioned resolvent: x = (P + M)^{-1} P y
    P_plus_M_inv = mat_inv(mat_add(P, M_saddle))
    J_P = mat_mul(P_plus_M_inv, P)

    x0 = [Fraction(7, 3), Fraction(-5, 2)]
    x_star = [Fraction(0), Fraction(0)]
    y_cur = list(x0)
    y_prev = list(x0)
    x_prev = list(x0)
    xs = [None]
    qs = [None]
    N_pdhg = 15
    for i in range(N_pdhg):
        x_next = mat_vec(J_P, y_cur)
        q_next = mat_vec(P, vec_sub(y_cur, x_next))
        require(q_next == mat_vec(M_saddle, x_next), f"Preconditioned resolvent failed at i={i+1}")
        xs.append(x_next)
        qs.append(q_next)
        c = Fraction(i, i + 2)
        y_next = vec_add(
            x_next,
            vec_sub(vec_scale(c, vec_sub(x_next, x_prev)), vec_scale(c, vec_sub(x_prev, y_prev))),
        )
        y_prev = y_cur
        x_prev = x_next
        y_cur = y_next

    normP2_x0 = vec_dot(mat_vec(P, x0), x0)
    for n in range(1, N_pdhg + 1):
        u_n, v_n = xs[n][0], xs[n][1]
        # phi(u_n, 0) - phi(0, v_n) = (1/2) a u_n^2 + (1/2) b v_n^2
        gap_phi = Fraction(1, 2) * a_q * u_n * u_n + Fraction(1, 2) * b_q * v_n * v_n
        gap_ip = vec_dot(xs[n], qs[n])
        require(gap_phi <= gap_ip, f"PDHG phi gap > <x,q> at n={n}")
        require(gap_ip <= normP2_x0 / Fraction(4 * n), f"PDHG P-norm bound violated at n={n}")

    # Part (b): Exact Accelerated Forward Method for beta-cocoercive operators
    N_max = 30
    for N in range(2, N_max + 1):
        h = kim_appm_h(N)
        A, B, C = build_kim_gram_matrices(h, N, adjacent_only=True)
        e = mat_eye(N + 1)
        uNuN = mat_outer(e[N - 1], e[N - 1])
        S = mat_add(mat_sub(B[N], uNuN), mat_scale(Fraction(1, 4 * (N - 1)), C))
        for i in range(2, N + 1):
            S = mat_add(S, mat_scale(Fraction((i - 1) * i, N), A[(i - 1, i)]))
        v = vec_zero(N + 1)
        v[N - 1] = Fraction(1)
        v[N] = Fraction(-1, 2 * (N - 1))
        expected = mat_scale(Fraction(N - 1), mat_outer(v, v))
        require(S == expected, f"Cocoercive dual matrix mismatch at N={N}")
        is_psd, rank, _ = exact_psd_ldlt(S)
        require(is_psd and rank == 1, f"Cocoercive LDL^T failed at N={N}")

    # 1D tight witness for Accelerated Forward Method: Huber gradient T(y) = clip_{[-c,c]}(y/beta)
    for R, beta in [(Fraction(0), Fraction(1)), (Fraction(1), Fraction(1)), (Fraction(9, 4), Fraction(3, 5))]:
        # N = 1: T(y) = y / beta
        T_y0 = R / beta
        require(R * T_y0 == (R * R) / beta, "Cocoercive N=1 tight witness failed")
        # N >= 2: c = R / (2 * beta * (N - 1))
        for N in range(2, N_max + 1):
            c = R / (Fraction(2 * (N - 1)) * beta)

            def T_huber(y):
                val = y / beta
                if val > c:
                    return c
                if val < -c:
                    return -c
                return val

            y_cur = R
            y_prev = R
            x_prev = R
            ys_hist = []
            ts_hist = []
            for i in range(N):
                t_i = T_huber(y_cur)
                ys_hist.append(y_cur)
                ts_hist.append(t_i)
                x_next = y_cur - beta * t_i
                coeff = Fraction(i, i + 2)
                y_next = x_next + coeff * (x_next - x_prev) - coeff * (x_prev - y_prev)
                y_prev = y_cur
                x_prev = x_next
                y_cur = y_next

            # Verify beta-cocoercivity on all pairs (including x_* = 0, T(0) = 0)
            pts = ys_hist + [Fraction(0)]
            vals = ts_hist + [Fraction(0)]
            for a_i in range(len(pts)):
                for b_i in range(a_i + 1, len(pts)):
                    lhs = (pts[a_i] - pts[b_i]) * (vals[a_i] - vals[b_i])
                    rhs = beta * (vals[a_i] - vals[b_i]) ** 2
                    require(lhs >= rhs, f"Cocoercivity violated at N={N}")

            gap_fwd = ys_hist[N - 1] * ts_hist[N - 1]
            expected_fwd = (R * R) / (Fraction(4 * (N - 1)) * beta)
            require(gap_fwd == expected_fwd, f"Cocoercive tight witness mismatch at N={N}, R={R}, beta={beta}")

    # 8c. Exact 1D Accelerated ADMM lifted-initialization check (Kim Section 6.4, Eq. (56)):
    # f(x) = x^2 / 2, g = iota_{0}, A = 1, B = c = 0, rho = 1, nu_hat_0 = 1, x_0 = -1 (nu_* = 0).
    # Misprinted x_0-radius is (nu_hat_0 + x_0)^2 / 4 = 0, while actual lifted nu_0 = nu_hat_0 + x_1 = 1/2
    # yields x_1 = -1/2, z_0 = 0, nu_0 = 1/2, eta_0 = nu_0 = 1/2, x_2 = -1/4, nu_1 = 1/4, q_1 = 1/4,
    # and <nu_1 - nu_*, q_1> = 1/16 == (nu_0 - nu_*)^2 / 4 > 0.
    rho = Fraction(1)
    nu_hat_0 = Fraction(1)
    x_0 = Fraction(-1)
    false_radius_sq = (nu_hat_0 + rho * x_0) ** 2
    require(false_radius_sq == 0, "Expected misprinted ADMM x_0-radius to vanish")
    # x_1 = argmin_x (x^2/2 + (rho/2)(x + nu_hat_0/rho)^2) = -nu_hat_0 / (1 + rho)
    x_1 = -nu_hat_0 / (Fraction(1) + rho)
    nu_0 = nu_hat_0 + rho * x_1
    eta_0 = nu_0
    # Step 1 (N=1): z_0 = 0, nu_hat_1 = eta_0 = 1/2, x_2 = -nu_hat_1 / (1 + rho) = -1/4, nu_1 = nu_hat_1 + rho*x_2 = 1/4
    x_2 = -eta_0 / (Fraction(1) + rho)
    nu_1 = eta_0 + rho * x_2
    q_1 = eta_0 - nu_1
    require(x_1 == Fraction(-1, 2) and nu_0 == Fraction(1, 2), "ADMM lifted nu_0 mismatch")
    require(nu_1 == Fraction(1, 4) and q_1 == Fraction(1, 4), "ADMM lifted (nu_1, q_1) mismatch")
    require(q_1 == -rho * x_2, "ADMM q_1 consistency with primal residual mismatch")
    require(nu_1 * q_1 == (nu_0 * nu_0) / Fraction(4) == Fraction(1, 16), "ADMM lifted pairing bound mismatch")

    return f"Preconditioned PDHG (N=1..{N_pdhg}) + ADMM lifted init + beta-cocoercive duals & Huber tight witnesses (N=1..{N_max})"


def main():
    t0 = time.perf_counter_ns()
    checks = [
        ("Check 1 (Lemma 1 & SOS identity)", verify_check1_lemma1_and_sos),
        ("Check 2 (Theorem 1 dual & 1D tightness)", verify_check2_theorem1_dual_and_tightness),
        ("Check 3 (Theorem 2(a) span monotone lower bound)", verify_check3_theorem2a_span_monotone),
        ("Check 4 (Theorem 2(b) convex-concave saddle lower bound)", verify_check4_theorem2b_saddle_lower_bound),
        ("Check 5 (Theorem 2(c) non-span R^{2N-1} resisting oracle)", verify_check5_theorem2c_nonspan_oracle),
        ("Check 6 (Theorem 3(a) complete N=2 GPPM phase diagram)", verify_check6_theorem3a_n2_phase_diagram),
        ("Check 7 (Theorem 3(b-c) Std PPM 27/256 & all-N separation)", verify_check7_theorem3bc_std_ppm),
        ("Check 8 (Theorem 4 preconditioned PDHG & cocoercive forward)", verify_check8_theorem4_precond_and_cocoercive),
    ]
    for name, fn in checks:
        c0 = time.perf_counter_ns()
        summary = fn()
        dt_ms = (time.perf_counter_ns() - c0) // 1_000_000
        print(f"[PASS] {name}: {summary} ({dt_ms} ms)")
    total_ms = (time.perf_counter_ns() - t0) // 1_000_000
    print(f"ALL {len(checks)} EXACT RATIONAL VERIFICATION CHECKS PASSED ({total_ms} ms)")


if __name__ == "__main__":
    main()
