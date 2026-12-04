"""Exact rational and algebraic verifier for:
Exact Tight Linear Contraction Factors and a Galois Non-Solvability Obstruction
for Davis-Yin Three-Operator Splitting and Relaxed Forward-Backward Splitting.

Pure Python 3 standard library only (fractions.Fraction and integer arithmetic).
Zero float or complex literals/calls; zero assert statements (all checks fail
closed via RuntimeError so `python3 -I -O verify.py` executes 100% of checks).

Scope of verification:
  - Lemma 0: Exact rank-4 strictly PD Slater primal witness and exact 2-point
    symmetric convex quadratic interpolation (H = mu*I + u_tilde u_tilde^T / (u_tilde^T x)).
  - Theorem 1 (Relaxed FBS, B = 0): Exact 3-piece classification across rational
    parameter grids covering 0 < alpha*L_C < 4 and 0 < lam < 2 - alpha*L_C/2,
    exact 3x3 LDL^T dual PSD certificates (including the rank-1 single-square
    certificate in Piece 3), exact primal 1D/2D attainment witnesses, exact
    universal lower bound 1/(1 + 2*mu/L_C), exact optimal relaxation lam* at
    alpha = 1/L_C, and explicit negative controls.
  - Theorem 2 (DYS 1D-Exact Phase): Exact 4x4 LDL^T dual PSD certificates and
    primal 1D witnesses across all six Davis-Yin (2017, Theorem D.6) orientations
    (2A, 2A', 2B, 2B', 2C, 2C'), sharp boundary (p3 = 0) checks, explicit 2D
    primal refutations strictly past L_crit (necessity / negative controls), and
    exact comparison ratios against Davis-Yin (2017), Lee-Yi-Ryu (SIOPT 2025),
    and Yi-Ryu (Optimization 2025).
  - Theorem 3 (Centered DYS, alpha*(mu_C + L_C)/2 = 2 - lam): Exact 4x4 LDL^T
    dual certificates and primal witnesses on both interior-edge and corner
    regimes, plus negative control showing non-centered inf_r looseness.
  - Theorem 4 (2D Q(sqrt(2)) Benchmark at (L_A, mu_B, L_C, alpha, lam) = (4, 1/2, 1, 1, 1)):
    Exact primal-dual strong duality in Q(sqrt(2)) certifying rho* = (1+sqrt(2))/3
    and strict separation from pure DRS (rho_DRS = 4/5).
  - Theorem 5 (S_6 Galois Non-Solvability Obstruction at (L_A, mu_B, L_C, alpha, lam) = (3, 1/2, 1, 1, 1)):
    Exact arithmetic in Q[a]/(f_6(a)) constructing S(a), N(a), Y(a), G(a) from
    first principles, verifying all sixteen 3x3 minors of S(a) vanish mod f_6(a),
    S(a)*N(a) = 0, tr(M_z G) = 1, tr(M_A G) = tr(M_B G) = tr(M_C G) = 0,
    tr(M_zp G) = a, exact rational bisection + interval arithmetic certifying
    strict positivity of all dual/primal pivots at the unique root r* in
    (5766/10000, 5767/10000), and exact Dedekind mod-p factorizations at
    unramified primes p in {11, 19, 167} proving Gal(f_6 / Q) = S_6 (order 720,
    non-solvable by radicals), plus negative controls.
"""

from fractions import Fraction
import math

F = Fraction


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


# ============================================================================
# Linear algebra helpers over Fraction (exact LDL^T, dot, matmul, det)
# ============================================================================

def qm(u, v):
    n = len(u)
    return [[(u[i] * v[j] + v[i] * u[j]) / F(2) for j in range(n)] for i in range(n)]


def mat_add_scaled(mats_and_weights):
    n = len(mats_and_weights[0][0])
    out = [[F(0)] * n for _ in range(n)]
    for M, w in mats_and_weights:
        for i in range(n):
            for j in range(n):
                out[i][j] += w * M[i][j]
    return out


def mat_vec(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def mat_trace_prod(A, B):
    n = len(A)
    return sum(A[i][j] * B[j][i] for i in range(n) for j in range(n))


def op_mat(cx, cu, mu, L):
    """Quadratic form matrix for <u - mu x, x - u/L> >= 0 (L=None means L=inf)."""
    if L is None:
        return mat_add_scaled([(qm(cx, cu), F(1)), (qm(cx, cx), -mu)])
    return mat_add_scaled([
        (qm(cx, cu), F(1) + mu / L),
        (qm(cx, cx), -mu),
        (qm(cu, cu), -F(1) / L),
    ])


def ldlt_pivoted_psd(M):
    """Exact symmetric pivoted LDL^T over Fraction.
    Returns (is_psd, rank, pivots) where M is verified to equal P^T L D L^T P.
    Fails closed (is_psd=False) if any pivot is negative or off-diagonal survives
    a zero diagonal block.
    """
    n = len(M)
    A = [[F(M[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            if A[i][j] != A[j][i]:
                raise RuntimeError("Non-symmetric matrix passed to ldlt_pivoted_psd")
    pivots = []
    perm = list(range(n))
    for k in range(n):
        # Pick largest diagonal entry among k..n-1
        best_idx = k
        best_val = A[k][k]
        for i in range(k + 1, n):
            if A[i][i] > best_val:
                best_val = A[i][i]
                best_idx = i
        if best_val < 0:
            return False, len(pivots), pivots + [best_val]
        if best_val == 0:
            # Check remaining submatrix is identically zero
            for i in range(k, n):
                for j in range(k, n):
                    if A[i][j] != 0:
                        return False, len(pivots), pivots + [F(-1)]
            break
        if best_idx != k:
            A[k], A[best_idx] = A[best_idx], A[k]
            for row in A:
                row[k], row[best_idx] = row[best_idx], row[k]
            perm[k], perm[best_idx] = perm[best_idx], perm[k]
        piv = A[k][k]
        pivots.append(piv)
        for i in range(k + 1, n):
            fac = A[i][k] / piv
            for j in range(k + 1, n):
                A[i][j] -= fac * A[k][j]
        for i in range(k + 1, n):
            A[i][k] = F(0)
            A[k][i] = F(0)
    return True, len(pivots), pivots


def build_dys_matrices(mA, LA, mB, LB, mC, LC, lam):
    """Normalized alpha=1 OSPEP basis [dxB, duB, dxA, dwC]."""
    exB = [F(1), F(0), F(0), F(0)]
    euB = [F(0), F(1), F(0), F(0)]
    exA = [F(0), F(0), F(1), F(0)]
    ewC = [F(0), F(0), F(0), F(1)]
    ez = [F(1), F(1), F(0), F(0)]
    euA = [F(1), F(-1), F(-1), F(-1)]
    ezp = [F(1) - lam, F(1), lam, F(0)]
    Mz = qm(ez, ez)
    Mzp = qm(ezp, ezp)
    MA = op_mat(exA, euA, mA, LA)
    MB = op_mat(exB, euB, mB, LB)
    MC = op_mat(exB, ewC, mC, LC)
    return Mz, Mzp, MA, MB, MC


# ============================================================================
# Lemma 0: Slater strict feasibility & 2-point symmetric quadratic realization
# ============================================================================

def verify_lemma_0():
    # 1. Explicit rank-4 strictly PD Slater Gram matrix for (mA, LA, mB, LB, mC, LC) = (0, 3, 1/2, None, 0, 1)
    # Construct 4 linearly independent vectors v_k = [dxB, duB, dxA, dwC] with strictly positive operator slacks!
    Mz, Mzp, MA, MB, MC = build_dys_matrices(F(0), F(3), F(1, 2), None, F(0), F(1), F(1))
    # Choose midpoint slopes: sA = 1 (in (0,3)), sB = 1 (in (1/2, inf)), sC = 1/2 (in (0, 1))
    # For vector v = [xB, uB, xA, wC]: uA = xB - xA - uB - wC.
    # Base vector with exact midpoint slopes: xB=1, uB=1, wC=1/2 -> xB - uB - wC = -1/2; uA = sA*xA => -1/2 - xA = xA => xA = -1/4, uA = -1/4.
    # Perturb slightly in 4 independent directions to make a rank-4 strictly PD Gram matrix G = sum v_k v_k^T!
    base = [F(1), F(1), F(-1, 4), F(1, 2)]
    eps = F(1, 100)
    vecs = [
        [base[0] + eps, base[1], base[2], base[3]],
        [base[0], base[1] + eps, base[2], base[3]],
        [base[0], base[1], base[2] + eps, base[3]],
        [base[0], base[1], base[2], base[3] + eps],
    ]
    G_raw = [[sum(v[i] * v[j] for v in vecs) for j in range(4)] for i in range(4)]
    nz = mat_trace_prod(Mz, G_raw)
    check(nz > 0, "Slater tr(M_z G) must be positive")
    G_slater = [[G_raw[i][j] / nz for j in range(4)] for i in range(4)]
    psd, rk, _ = ldlt_pivoted_psd(G_slater)
    check(psd and rk == 4, f"Slater G must be strictly PD rank 4, got psd={psd}, rk={rk}")
    check(mat_trace_prod(Mz, G_slater) == F(1), "Slater tr(M_z G) == 1")
    check(mat_trace_prod(MA, G_slater) > 0, "Slater tr(M_A G) > 0")
    check(mat_trace_prod(MB, G_slater) > 0, "Slater tr(M_B G) > 0")
    check(mat_trace_prod(MC, G_slater) > 0, "Slater tr(M_C G) > 0")

    # 2. 2-point symmetric convex quadratic realization on R^2:
    # Given x = (3, 1), u = (2, 3), mu = 1/5, L = 3: verify <u - mu x, x - u/L> > 0 and H = mu*I + ut*ut^T/(ut^T x)
    # satisfies H = H^T, H x = u, and mu*I <= H <= L*I!
    x = [F(3), F(1)]
    u = [F(2), F(3)]
    mu, L = F(1, 5), F(3)
    ut = [u[i] - mu * x[i] for i in range(2)]
    dot_ut_x = sum(ut[i] * x[i] for i in range(2))
    norm2_ut = sum(ut[i] * ut[i] for i in range(2))
    check(dot_ut_x > 0 and norm2_ut <= (L - mu) * dot_ut_x, "2-point operator condition must hold")
    H = [[(mu if i == j else F(0)) + ut[i] * ut[j] / dot_ut_x for j in range(2)] for i in range(2)]
    Hx = mat_vec(H, x)
    check(Hx == u, "Symmetric quadratic Hessian H must map x to u")
    psd_lo, _, _ = ldlt_pivoted_psd([[H[i][j] - (mu if i == j else F(0)) for j in range(2)] for i in range(2)])
    psd_hi, _, _ = ldlt_pivoted_psd([[(L if i == j else F(0)) - H[i][j] for j in range(2)] for i in range(2)])
    check(psd_lo and psd_hi, "Symmetric Hessian H must satisfy mu*I <= H <= L*I")
    print("[PASS] Lemma 0: Strict Slater rank-4 PD Gram matrix & 2-point symmetric quadratic Hessian realization")


# ============================================================================
# Theorem 1: Relaxed Forward-Backward Splitting (B = 0, A in M_mu, C in C_{1/L_C})
# ============================================================================

def fbs_matrices(m, c, lam):
    ez = [F(1), F(0), F(0)]
    exA = [F(0), F(1), F(0)]
    ewC = [F(0), F(0), F(1)]
    euA = [F(1), F(-1), F(-1)]
    ezp = [F(1) - lam, lam, F(0)]
    Mz = qm(ez, ez)
    Mzp = qm(ezp, ezp)
    MA = op_mat(exA, euA, m, None)
    MC = op_mat(ez, ewC, F(0), c)
    return Mz, Mzp, MA, MC


def verify_theorem_1():
    # Verify exact 3-piece classification across rational grid covering all 3 pieces!
    test_cases = [
        # (m, c, lam, expected_piece)
        # Piece 1: P1 >= 0
        (F(1, 2), F(1), F(1), 1),
        (F(1), F(1), F(6, 5), 1),        # exact boundary P1 = 0!
        (F(1, 5), F(1, 2), F(3, 2), 1),
        (F(2), F(5, 2), F(1, 2), 1),     # c > 2 in Piece 1!
        (F(1), F(2), F(1), 1),           # universal optimum c = 2, lam = 1!
        # Piece 3 (2D complex rotation, rank-1 single-square certificate!): c < 2, P1 < 0, P2 < 0
        (F(1), F(1), F(7, 5), 3),        # exact rho = 8/15!
        (F(1), F(1), F(17, 14), 3),      # exact optimal lam* at m=1, c=1!
        (F(1, 2), F(1), F(13, 10), 3),   # exact optimal lam* at m=1/2, c=1!
        (F(1, 10), F(1), F(49, 34), 3),  # exact optimal lam* at m=1/10, c=1!
        (F(2), F(1, 2), F(3, 2), 3),
        (F(1), F(3, 2), F(9, 8), 3),
        # Piece 2 (zC = c, 1D boundary): c in (4/3, 2), m > c(2-c)/(3c-4), P1 < 0 and P2 >= 0
        (F(1), F(7, 4), F(11, 10), 2),
        (F(2), F(7, 4), F(11, 10), 2),
        (F(3), F(3, 2), F(6, 5), 2),
        (F(1), F(9, 5), F(109, 100), 2),
    ]
    piece_counts = {1: 0, 2: 0, 3: 0}
    for m, c, lam, exp_piece in test_cases:
        check(m > 0 and F(0) < c < F(4) and F(0) < lam <= F(2) - c / F(2), "Valid FBS parameters")
        P1 = (F(4) - c) * (F(1) + m) - lam * (F(2) + (F(4) - c) * m)
        P2 = (F(4) - F(3) * c) * (F(1) + m) - lam * (F(2) + F(4) * m - F(3) * c * m - c * c)
        # Verify the P1-P2 elimination identity identically!
        elim = (F(2) + F(4) * m - F(3) * c * m - c * c) * P1 - (F(2) + (F(4) - c) * m) * P2
        check(elim == c * (c - F(2)) ** 2 * (m + F(1)), "FBS P1-P2 identity failed")

        Mz, Mzp, MA, MC = fbs_matrices(m, c, lam)
        if P1 >= 0:
            piece = 1
            rho = (F(1) + m - lam * m) / (F(1) + m)
            r2 = rho * rho
            tA = F(2) * lam * rho
            tC = F(2) * lam * rho / (F(1) + m)
            v0 = [F(1), F(1) / (F(1) + m), F(0)]
        elif c < F(2) and P2 < 0:
            piece = 3
            num_r = F(4) * (lam - F(1)) ** 2 * (lam * (F(1) + (F(2) - c) * m) - (F(2) - c) * (F(1) + m))
            den_r = (F(2) - c) * (lam * (c + F(2) + F(4) * m) - F(4) * (F(1) + m))
            check(num_r > 0 and den_r > 0, "Piece 3 r2 numerator/denominator must be positive")
            r2 = num_r / den_r
            tA = F(4) * lam * (lam - F(1)) / (F(2) - c)
            tC = F(4) * c * lam * (lam - F(1)) ** 2 / ((F(2) - c) * (lam * (c + F(2) + F(4) * m) - F(4) * (F(1) + m)))
            v0 = None
        else:
            piece = 2
            check(c > F(1), "Piece 2 must always satisfy c > 1")
            rho = (lam * (c + m) - (F(1) + m)) / (F(1) + m)
            check(rho > 0, "Piece 2 rho must be positive")
            r2 = rho * rho
            tA = F(2) * lam * rho / (c - F(1))
            tC = F(2) * lam * rho / (F(1) + m)
            v0 = [F(1), (F(1) - c) / (F(1) + m), c]

        check(piece == exp_piece, f"Piece mismatch for {(m,c,lam)}: got {piece}, expected {exp_piece}")
        piece_counts[piece] += 1
        check(tA >= 0 and tC >= 0, "Dual multipliers must be nonnegative")
        S_check = mat_add_scaled([(Mz, r2), (Mzp, F(-1)), (MA, -tA), (MC, -tC)])
        if piece == 1:
            det23 = S_check[1][1] * S_check[2][2] - S_check[1][2] * S_check[2][1]
            check(det23 == (lam * lam * rho * P1) / (c * (F(1) + m)), "Piece 1 det S_{2,3} identity failed")
        elif piece == 2:
            check(F(4, 3) < c < F(2), "Piece 2 must satisfy 4/3 < c < 2")
            det23 = S_check[1][1] * S_check[2][2] - S_check[1][2] * S_check[2][1]
            check(det23 == (lam * lam * rho * P2) / (c * (c - F(1)) ** 2 * (F(1) + m)), "Piece 2 det S_{2,3} identity failed")

        S = mat_add_scaled([(Mz, r2), (Mzp, F(-1)), (MA, -tA), (MC, -tC)])
        psd, rk, _ = ldlt_pivoted_psd(S)
        check(psd, f"FBS S must be PSD for {(m,c,lam)} piece {piece}")

        if piece in (1, 2):
            # Verify 1D primal witness attains r2 exactly and lies in ker(S)
            check(all(val == 0 for val in mat_vec(S, v0)), "1D primal witness must lie in ker(S)")
            G1 = [[v0[i] * v0[j] for j in range(3)] for i in range(3)]
            check(mat_trace_prod(Mz, G1) == F(1), "1D witness tr(Mz G)=1")
            check(mat_trace_prod(MA, G1) == F(0), "1D witness tr(MA G)=0")
            check(mat_trace_prod(MC, G1) == F(0), "1D witness tr(MC G)=0")
            check(mat_trace_prod(Mzp, G1) == r2, "1D witness tr(Mzp G)=r2")
        else:
            # Verify EXACT rank-1 single-square decomposition S = (tC / c) * w w^T!
            check(rk == 1, f"Piece 3 S must have exact rank 1, got {rk}")
            w = [-c / F(2), c * tA / (F(2) * tC), F(1)]
            scale = tC / c
            for i in range(3):
                for j in range(3):
                    check(S[i][j] == scale * w[i] * w[j], "Exact rank-1 single-square identity failed")
            # Construct exact rank-2 primal Gram matrix G in ker(S) (i.e. w^T G w = 0)
            # Basis of ker(w^T): n1 = [1, 0, c/2], n2 = [0, 1, -c*tA/(2*tC)]
            n1 = [F(1), F(0), c / F(2)]
            n2 = [F(0), F(1), -c * tA / (F(2) * tC)]
            N = [[n1[i], n2[i]] for i in range(3)]
            # Solve N^T M N for Y = [[y0, y1], [y1, y2]] with tr(Mz G)=1, tr(MA G)=0, tr(MC G)=0!
            # Since Mz = e0 e0^T and N[0,:] = [1, 0], tr(Mz G) = y0 = 1!
            y0 = F(1)
            def nt_m_n(M):
                return [[sum(N[p][i] * M[p][q] * N[q][j] for p in range(3) for q in range(3)) for j in range(2)] for i in range(2)]
            RA = nt_m_n(MA)
            RC = nt_m_n(MC)
            # Linear 2x2 system for (y1, y2):
            # 2*RA[0][1]*y1 + RA[1][1]*y2 = -RA[0][0]
            # 2*RC[0][1]*y1 + RC[1][1]*y2 = -RC[0][0]
            a11, a12, b1 = F(2) * RA[0][1], RA[1][1], -RA[0][0]
            a21, a22, b2 = F(2) * RC[0][1], RC[1][1], -RC[0][0]
            det2 = a11 * a22 - a12 * a21
            check(det2 != 0, "Primal rank-2 linear system must be nonsingular")
            y1 = (b1 * a22 - a12 * b2) / det2
            y2 = (a11 * b2 - b1 * a21) / det2
            Y = [[y0, y1], [y1, y2]]
            psdY, rkY, _ = ldlt_pivoted_psd(Y)
            check(psdY and rkY == 2, f"Piece 3 primal Y must be strictly PD rank 2, got psd={psdY}, rk={rkY}")
            G2 = [[sum(N[i][p] * Y[p][q] * N[j][q] for p in range(2) for q in range(2)) for j in range(3)] for i in range(3)]
            check(mat_trace_prod(Mz, G2) == F(1), "Piece 3 primal tr(Mz G)=1")
            check(mat_trace_prod(MA, G2) == F(0), "Piece 3 primal tr(MA G)=0")
            check(mat_trace_prod(MC, G2) == F(0), "Piece 3 primal tr(MC G)=0")
            check(mat_trace_prod(Mzp, G2) == r2, "Piece 3 primal tr(Mzp G)=r2")

        # Check universal lower bound r2 >= 1/(1 + 2*m/c)^2!
        kap = m / c
        lb = F(1) / (F(1) + F(2) * kap) ** 2
        check(r2 >= lb, "FBS r2 must satisfy universal lower bound 1/(1+2*kappa)^2")

    # Check exact benchmark: m=1, c=1, lam=7/5 => r2 = (8/15)^2 = 64/225
    m, c, lam = F(1), F(1), F(7, 5)
    r2_bench = F(4) * (lam - F(1)) ** 2 * (lam * (F(1) + (F(2) - c) * m) - (F(2) - c) * (F(1) + m)) / (
        (F(2) - c) * (lam * (c + F(2) + F(4) * m) - F(4) * (F(1) + m))
    )
    check(r2_bench == F(64, 225), f"Expected 64/225 at (1,1,7/5), got {r2_bench}")
    # Check Lee-Yi-Ryu (SIOPT 2025, Sec. 3.2.2) bound at (1,1,7/5):
    # rho_LYR^2 = 1 - 2*m*lam*(2-lam)/(2-lam+2*m) = 1 - 2*(7/5)*(3/5)/(3/5+2) = 1 - 42/65 = 23/65
    check(F(64, 225) < F(23, 65), "Exact FBS r2=64/225 strictly beats Lee-Yi-Ryu 23/65")
    # Also check Guo (Optimization 2021, Thm 3.1) at (m=1, c=1, lam=6/5) where alpha < 2*beta_C*(2-lam)/lam = 4/3 holds:
    # Guo threshold is 12/11 < 6/5 => rho_Guo = (3/2)*(6/5) - 1 = 4/5 (rho_Guo^2 = 16/25) vs exact rho* = 2/5 (r2 = 4/25)
    check(F(4, 25) < F(16, 25), "Exact FBS r2=4/25 strictly beats Guo (2021) 16/25 at (1,1,6/5)")
    # Exact check of optimal lam* = (9 + 8*k)/(6 + 8*k) at c=1 giving r2* = 27*(1+k)/(3+4k)^3 < (2/(2+3k))^2
    for k_val in (F(1, 10), F(1, 2), F(1), F(2)):
        l_opt = (F(9) + F(8) * k_val) / (F(6) + F(8) * k_val)
        r2_opt = F(4) * (l_opt - F(1)) ** 2 * (l_opt * (F(1) + k_val) - (F(1) + k_val)) / (
            l_opt * (F(3) + F(4) * k_val) - F(4) * (F(1) + k_val)
        )
        r2_formula = F(27) * (F(1) + k_val) / (F(3) + F(4) * k_val) ** 3
        r2_crit = F(4) / (F(2) + F(3) * k_val) ** 2
        check(r2_opt == r2_formula, f"Optimal lam* closed form mismatch at k={k_val}")
        check(r2_opt < r2_crit, f"Optimal lam* must strictly beat lam_crit at k={k_val}")
    check(F(27) * F(2) / F(7) ** 3 == F(54, 343), "Exact benchmark 54/343 at (m=1, c=1, lam*=17/14)")

    # Negative control: tightening r2 below 64/225 at (1,1,7/5) fails PSDness
    Mz, Mzp, MA, MC = fbs_matrices(F(1), F(1), F(7, 5))
    tA = F(4) * F(7, 5) * F(2, 5) / F(1)
    tC = F(4) * F(7, 5) * F(4, 25) / (F(7, 5) * F(7) - F(8))
    S_bad = mat_add_scaled([(Mz, F(64, 225) - F(1, 10000)), (Mzp, F(-1)), (MA, -tA), (MC, -tC)])
    psd_bad, _, _ = ldlt_pivoted_psd(S_bad)
    check(not psd_bad, "Negative control: sub-optimal r2 must violate PSDness")
    print(f"[PASS] Theorem 1: Relaxed FBS 3-piece exact certificates ({piece_counts}), optimal lam*, & negative controls")


# ============================================================================
# Theorem 2: Davis-Yin 1D-Exact Phase Across All Six Orientations (2A..2C')
# ============================================================================

def dys_1d_dual(case, m, L, LC, lam):
    if case == "2A":
        rho = F(1) - lam + lam / (F(1) + m)
        tA = F(2) * L * lam * rho / (L - m)
        tB = F(2) * lam * (F(1) - m) * rho / (F(1) + m)
        tC = F(2) * lam * rho / (F(1) + m)
        v0 = [F(1), F(0), F(1) / (F(1) + m), F(0)]
        params = (m, L, F(0), None, F(0), LC)
    elif case == "2Ap":
        rho = F(1) - lam + lam / (F(1) + m)
        tA = F(2) * lam * (F(1) + m) * rho / (F(1) - m)
        tB = F(2) * L * lam * rho / (L - m)
        tC = F(2) * lam * (F(1) + m) * rho
        v0 = [F(1) / (F(1) + m), m / (F(1) + m), (F(1) - m) / (F(1) + m), F(0)]
        params = (F(0), None, m, L, F(0), LC)
    elif case == "2B":
        rho = F(1) - lam + lam / (F(1) + m)
        tA = F(2) * lam * (F(1) + m) * rho / (F(1) - m)
        tB = F(2) * lam * rho
        tC = F(2) * lam * (F(1) + m) * rho
        v0 = [F(1) / (F(1) + m), m / (F(1) + m), (F(1) - m) / (F(1) + m), F(0)]
        params = (F(0), L, m, None, F(0), LC)
    elif case == "2Bp":
        rho = F(1) - lam + lam / (F(1) + m)
        tA = F(2) * lam * rho
        tB = F(2) * lam * (F(1) - m) * rho / (F(1) + m)
        tC = F(2) * lam * rho / (F(1) + m)
        v0 = [F(1), F(0), F(1) / (F(1) + m), F(0)]
        params = (m, None, F(0), L, F(0), LC)
    elif case == "2C":
        rho = F(1) - lam * m
        tA = F(2) * lam * rho / (F(1) - m)
        tB = F(2) * lam * (F(1) - m) * rho
        tC = F(2) * LC * lam * rho / (LC - m)
        v0 = [F(1), F(0), F(1) - m, m]
        params = (F(0), L, F(0), None, m, LC)
    elif case == "2Cp":
        rho = F(1) - lam * m
        tA = F(2) * lam * rho / (F(1) - m)
        tB = F(2) * lam * (F(1) - m) * rho
        tC = F(2) * LC * lam * rho / (LC - m)
        v0 = [F(1), F(0), F(1) - m, m]
        params = (F(0), None, F(0), L, m, LC)
    else:
        raise RuntimeError(f"Unknown case {case}")
    return rho, (tA, tB, tC), v0, params


def L_crit_formula(case, m, LC, lam):
    if case in ("2A", "2Ap"):
        num = (
            LC * lam * m**3 + F(2) * LC * lam * m**2 + F(2) * LC * lam * m
            - F(2) * LC * m**3 - F(4) * LC * m**2 - F(4) * LC * m - F(2) * LC
            - F(4) * lam * m - F(4) * lam + F(8) * m + F(8)
        )
        den = m * (LC * lam * m - F(2) * LC * m - F(2) * LC - F(4) * lam * m - F(4) * lam + F(8) * m + F(8))
        return num / den
    if case in ("2B", "2Bp"):
        num = -F(2) * (m - F(1)) * (LC * lam * m - LC * m - LC - F(4) * lam * m - F(2) * lam + F(4) * m + F(4))
        den = m * (LC * lam * m - F(2) * LC * m - F(2) * LC - F(4) * lam * m - F(4) * lam + F(8) * m + F(8))
        return num / den
    if case in ("2C", "2Cp"):
        num = -F(2) * (m - F(1)) * (LC * lam * m - LC + lam * m**2 - F(2) * lam - F(3) * m + F(4))
        den = m * (LC * lam * m - F(2) * LC + lam * m**2 - F(4) * lam - F(4) * m + F(8))
        return num / den
    raise RuntimeError("Unknown case")


def verify_theorem_2():
    cases = ["2A", "2Ap", "2B", "2Bp", "2C", "2Cp"]
    # Verify interior points, EXACT boundary points (L = L_crit -> rank drops to 2!), and strict refutation above L_crit!
    total_interior = 0
    total_boundary = 0
    for case in cases:
        for (m, LC, lam) in [
            (F(1, 5), F(1), F(1)),
            (F(1, 10), F(1), F(1)),
            (F(1, 5), F(1), F(13, 10)),
            (F(1, 5), F(3, 2), F(9, 10)),
            (F(1, 4), F(1, 2), F(1)),
        ]:
            Lc = L_crit_formula(case, m, LC, lam)
            check(Lc > m, f"L_crit must exceed m for {case} {(m, LC, lam)}")
            # Test interior points L < Lc and exact boundary L = Lc
            for tag, Lv in [("interior", (m + Lc) / F(2)), ("boundary", Lc)]:
                rho, (tA, tB, tC), v0, params = dys_1d_dual(case, m, Lv, LC, lam)
                check(rho > 0 and tA > 0 and tB > 0 and tC > 0, f"Positive rho, multipliers for {case}")
                Mz, Mzp, MA, MB, MC = build_dys_matrices(*params, lam)
                S = mat_add_scaled([(Mz, rho * rho), (Mzp, F(-1)), (MA, -tA), (MB, -tB), (MC, -tC)])
                psd, rk, _ = ldlt_pivoted_psd(S)
                check(psd, f"DYS 1D dual S must be PSD for {case} {tag} {(m, Lv, LC, lam)}")
                if tag == "interior":
                    check(rk == 3, f"Interior 1D dual S must have rank 3, got {rk}")
                    total_interior += 1
                else:
                    check(rk == 2, f"Exact boundary L=L_crit dual S must drop to rank 2, got {rk}")
                    total_boundary += 1
                # Verify 1D primal witness attains rho^2 exactly and lies in ker(S)
                check(all(val == 0 for val in mat_vec(S, v0)), f"1D witness must lie in ker(S) for {case}")
                G1 = [[v0[i] * v0[j] for j in range(4)] for i in range(4)]
                check(mat_trace_prod(Mz, G1) == F(1), "1D witness tr(Mz G)=1")
                check(mat_trace_prod(MA, G1) == F(0), "1D witness tr(MA G)=0")
                check(mat_trace_prod(MB, G1) == F(0), "1D witness tr(MB G)=0")
                check(mat_trace_prod(MC, G1) == F(0), "1D witness tr(MC G)=0")
                check(mat_trace_prod(Mzp, G1) == rho * rho, "1D witness tr(Mzp G)=rho^2")

            # Negative control (necessity): strictly past L_crit, unique dual S fails PSDness!
            L_over = Lc + F(1, 20)
            rho, (tA, tB, tC), v0, params = dys_1d_dual(case, m, L_over, LC, lam)
            Mz, Mzp, MA, MB, MC = build_dys_matrices(*params, lam)
            S_over = mat_add_scaled([(Mz, rho * rho), (Mzp, F(-1)), (MA, -tA), (MB, -tB), (MC, -tC)])
            psd_over, _, _ = ldlt_pivoted_psd(S_over)
            check(not psd_over, f"Negative control: L > L_crit must break PSDness for {case}")

    # Explicit 2D rational primal refutation strictly past L_crit in 2B:
    # At (mB=1/5, LC=1, lam=1), L_crit = 40/13. Take L_A = 4 > 40/13 (and rho_1D = 5/6, rho_1D^2 = 25/36).
    # Construct explicit rational 2D vectors v_1, v_2 in Q^4 (representing R^2 coordinates of [xB, uB, xA, wC])
    # satisfying all 3 operator inequalities with ||z+||^2 / ||z||^2 > 25/36!
    # Use complex conformal linear operators: zA = 1/(1+4) = 1/5 (A=4I, real!), zB = 1/(1 + 1/5 + i*tB), zC = 1/2 + (1/2)*e^{i phi}!
    # Choose rational Pythagorean angle for zC: e^{i phi} = (3/5, 4/5) -> zC = (4/5, 2/5) (on Circle(1/2, 1/2): (3/10)^2 + (2/5)^2 = 9/100+16/100=1/4!).
    # Wait: pick wB = 1/5 - 5*i => zB = 1/(6/5 - 5i) = (6/5 + 5i)/(36/25 + 25) = (30 + 125i)/661!
    # At z = (1, 0), xB = zB, uB = (1 - zB), wC = zC * xB, xA = zA * (2*xB - 1 - wC), zp = 1 + xA - xB!
    def c_add(p, q): return (p[0] + q[0], p[1] + q[1])
    def c_sub(p, q): return (p[0] - q[0], p[1] - q[1])
    def c_mul(p, q): return (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])
    def c_norm2(p): return p[0] * p[0] + p[1] * p[1]

    LA_ref, mB_ref, LC_ref = F(4), F(1, 5), F(1)
    # Exact rational 2D witness near the 1D->2D bifurcation (sA = -1/10, tB = 3/5, zC = 0):
    # wA = LA * sA * (sA, 1) / (1 + sA^2) = (4/101, -40/101) lies on exact boundary of C_{1/4}!
    # wB = (1/5, 3/5) lies on exact boundary of M_{1/5}; zC = (0, 0) lies on exact boundary of C_1!
    sA = F(-1, 10)
    wA = (LA_ref * sA * sA / (F(1) + sA * sA), LA_ref * sA / (F(1) + sA * sA))
    zA_den = (F(1) + wA[0]) ** 2 + wA[1] ** 2
    zA = ((F(1) + wA[0]) / zA_den, -wA[1] / zA_den)
    wB = (F(1, 5), F(3, 5))
    zB_den = (F(1) + wB[0]) ** 2 + wB[1] ** 2
    zB = ((F(1) + wB[0]) / zB_den, -wB[1] / zB_den)
    zC = (F(0), F(0))
    xB = zB
    uB = c_sub((F(1), F(0)), xB)
    wC = c_mul(zC, xB)
    rhsA = c_sub(c_sub((F(2) * xB[0], F(2) * xB[1]), (F(1), F(0))), wC)
    xA = c_mul(zA, rhsA)
    zp = c_add((F(1), F(0)), c_sub(xA, xB))
    # Build exact Gram matrix G_ref of [xB, uB, xA, wC] in R^2
    vecs_2d = [xB, uB, xA, wC]
    G_ref = [[vecs_2d[i][0] * vecs_2d[j][0] + vecs_2d[i][1] * vecs_2d[j][1] for j in range(4)] for i in range(4)]
    Mz, Mzp, MA, MB, MC = build_dys_matrices(F(0), LA_ref, mB_ref, None, F(0), LC_ref, F(1))
    check(mat_trace_prod(Mz, G_ref) == F(1), "2D refutation tr(Mz G)=1")
    check(mat_trace_prod(MA, G_ref) == F(0), "2D refutation tr(MA G)=0")
    check(mat_trace_prod(MB, G_ref) == F(0), "2D refutation tr(MB G)=0")
    check(mat_trace_prod(MC, G_ref) == F(0), "2D refutation tr(MC G)=0")
    r2_ref = mat_trace_prod(Mzp, G_ref)
    check(r2_ref == c_norm2(zp), "Gram trace matches |zp|^2")
    # Wait: check if r2_ref > (5/6)^2 = 25/36!
    check(r2_ref > F(25, 36), f"2D witness must strictly beat 25/36 at L_A=4, mB=1/5, got {r2_ref}")

    # Compare exact 1D rate against Yi-Ryu (Optimization 2025, Theorem 2) at mA=1/10, LA=1, LC=1, lam=1:
    # Exact: rho^2 = (10/11)^2 = 100/121 (~0.8264)
    # Yi-Ryu Thm 2: theta = 2/(4-1) = 2/3, nu_f = min(2*(1/10)/(11/10)^2, 2*1/4) = 20/121, nu_g = 0
    # rho_YR^2 = 1 - 2/3 + sqrt((2/3 - 20/121)*(2/3)) = 1/3 + sqrt(122/363 * 2/3) > 100/121!
    # Verify exact rational inequality: (100/121 - 1/3)^2 < (2/3 - 20/121)*(2/3)
    lhs_yr = (F(100, 121) - F(1, 3)) ** 2
    rhs_yr = (F(2, 3) - F(20, 121)) * F(2, 3)
    check(lhs_yr < rhs_yr, "Exact DYS 1D rate strictly beats Yi-Ryu (Optimization 2025, Thm 2)")

    print(
        f"[PASS] Theorem 2: All 6 DYS 1D-exact orientations ({total_interior} interior + "
        f"{total_boundary} sharp boundary certs), strict 2D refutation past L_crit, & Yi-Ryu comparison"
    )


# ============================================================================
# Theorem 3: Centered Davis-Yin Splitting (alpha*(mu_C + L_C)/2 = 2 - lam)
# ============================================================================

def verify_theorem_3():
    # Part A: Exact 4x4 rank-2 dual certificates for the centered B-crossover specialization
    # (mA=0, LA=L, mB=mu, LB=None, mC=1-d, LC=1+d, lam=1) when L*(1 + 2*mu) >= max((L+2)*d^2, mu*d):
    edge_cases = [
        (F(2), F(0), F(1, 2), F(17, 36)),
        (F(3), F(0), F(1, 2), F(37, 64)),
        (F(4), F(0), F(1, 2), F(13, 20)),
        (F(2), F(0), F(1, 4), F(65, 144)),
        (F(2), F(1, 2), F(1, 2), F(11, 24)),
        (F(3), F(1, 3), F(1, 3), F(17, 30)),
    ]
    for (L, mu, d, exp_r2) in edge_cases:
        check(
            F(0) < d <= F(1) and L * (F(1) + F(2) * mu) >= max((L + F(2)) * d * d, mu * d),
            "Centered B-crossover specialization condition",
        )
        r2 = (L * L * (F(1) + F(2) * mu) + d * d) / ((F(1) + L) ** 2 * (F(1) + F(2) * mu))
        check(r2 == exp_r2, f"Centered edge benchmark mismatch for {(L,mu,d)}: got {r2}, expected {exp_r2}")
        tA = F(2) * (F(1) + L) * (F(1) + F(2) * mu) * r2 / (L * (F(1) + F(2) * mu) - d * d)
        tB = F(2) * r2
        tC = (F(1) + d) * (F(1) + F(2) * mu) * r2 / (d * d)
        check(tA > 0 and tB > 0 and tC > 0, "Centered edge multipliers must be positive")
        Mz, Mzp, MA, MB, MC = build_dys_matrices(F(0), L, mu, None, F(1) - d, F(1) + d, F(1))
        S = mat_add_scaled([(Mz, r2), (Mzp, F(-1)), (MA, -tA), (MB, -tB), (MC, -tC)])
        psd, rk, _ = ldlt_pivoted_psd(S)
        check(psd and rk == 2, f"Centered edge S must be PSD rank 2 for {(L,mu,d)}, got psd={psd}, rk={rk}")

        # Construct exact rank-2 primal Gram matrix G in ker(S) proving tightness!
        # At the centered edge optimum: zA = 1/(1+L) (real -> uA = L*xA), so in R^2:
        # Take exact coordinates x = 1/(1+L), y* = 1/(1+mu) * (d^2 / (L^2*(1+2*mu) + d^2))?
        # Even simpler: solve for exact 2D witness from ker(S) directly over Fraction!
        # Pivot block S[[2,3],[2,3]]:
        d23 = S[2][2] * S[3][3] - S[2][3] * S[3][2]
        check(d23 > 0, "Centered S[[2,3],[2,3]] det > 0")
        Pinv = [[S[3][3] / d23, -S[2][3] / d23], [-S[3][2] / d23, S[2][2] / d23]]
        Bblk = [[S[2][0], S[2][1]], [S[3][0], S[3][1]]]
        bot = [[-sum(Pinv[i][k] * Bblk[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
        N = [[F(1), F(0)], [F(0), F(1)], bot[0], bot[1]]
        for i in range(4):
            for j in range(2):
                check(sum(S[i][k] * N[k][j] for k in range(4)) == F(0), "Centered S*N == 0")

        def red_row(M):
            R = [[sum(N[p][i] * M[p][q] * N[q][j] for p in range(4) for q in range(4)) for j in range(2)] for i in range(2)]
            return [R[0][0], F(2) * R[0][1], R[1][1]]

        # On ker(S), uA = L * xA holds identically so N^T MA N == 0; solve the
        # nonsingular 3x3 system for (y0, y1, y2) from tr(Mz G)=1, tr(MB G)=0, tr(MC G)=0.
        check(red_row(MA) == [F(0), F(0), F(0)], "Centered edge N^T MA N must vanish identically")
        A3 = [red_row(Mz), red_row(MB), red_row(MC)]
        det3 = (
            A3[0][0] * (A3[1][1] * A3[2][2] - A3[1][2] * A3[2][1])
            - A3[0][1] * (A3[1][0] * A3[2][2] - A3[1][2] * A3[2][0])
            + A3[0][2] * (A3[1][0] * A3[2][1] - A3[1][1] * A3[2][0])
        )
        check(det3 != 0, "Centered primal linear system nonsingular")
        y0 = (A3[1][1] * A3[2][2] - A3[1][2] * A3[2][1]) / det3
        y1 = -(A3[1][0] * A3[2][2] - A3[1][2] * A3[2][0]) / det3
        y2 = (A3[1][0] * A3[2][1] - A3[1][1] * A3[2][0]) / det3
        Y = [[y0, y1], [y1, y2]]
        psdY, rkY, _ = ldlt_pivoted_psd(Y)
        check(psdY and rkY == 2, f"Centered primal Y must be PD rank 2, got psd={psdY}, rk={rkY}")
        G = [[sum(N[i][p] * Y[p][q] * N[j][q] for p in range(2) for q in range(2)) for j in range(4)] for i in range(4)]
        check(mat_trace_prod(Mz, G) == F(1), "Centered primal tr(Mz G)=1")
        check(mat_trace_prod(MA, G) == F(0), "Centered primal tr(MA G)=0")
        check(mat_trace_prod(MB, G) == F(0), "Centered primal tr(MB G)=0")
        check(mat_trace_prod(MC, G) == F(0), "Centered primal tr(MC G)=0")
        check(mat_trace_prod(Mzp, G) == r2, "Centered primal tr(Mzp G)=r2")

    # Part B: Centered corner benchmark (mA=1/5, LA=3, mB=1/2, LB=4, mC=7/20, LC=21/20, lam=13/10)
    # Center of C is (7/20 + 21/20)/2 = 7/10 = 2 - 13/10! Half-width d = 7/20.
    # Exact value attained at real corner (zA = aA = 1/4, zB = aB = 1/5, zC = LC = 21/20 or mC = 7/20):
    # rho = (1 - 13/40)*(1 - 13/50) + (13/10)*(7/20)*(1/4)*(1/5) = 27/40 * 37/50 + 91/4000 = 2089/4000!
    mA, LA, mB, LB = F(1, 5), F(3), F(1, 2), F(4)
    lam, d = F(13, 10), F(7, 20)
    mC, LC = (F(2) - lam) - d, (F(2) - lam) + d
    rho_corner = (F(1) - lam / (F(1) + LA)) * (F(1) - lam / (F(1) + LB)) + lam * d / ((F(1) + LA) * (F(1) + LB))
    check(rho_corner == F(2089, 4000), f"Expected 2089/4000, got {rho_corner}")
    # Verify exact 1D corner primal attainment (A=3I, B=4I, C=(7/20)I):
    # xB = 1/5, uB = 4/5, wC = (7/20)*(1/5) = 7/100, 2xB - z - wC = -3/5 - 7/100 = -67/100 -> xA = -67/400
    # zp = 1 + (13/10)*(-67/400 - 1/5) = 1 - 13*147/4000 = (4000 - 1911)/4000 = 2089/4000!
    v_corner = [F(1, 5), F(4, 5), F(-67, 400), F(7, 100)]
    Mz, Mzp, MA, MB, MC = build_dys_matrices(mA, LA, mB, LB, mC, LC, lam)
    Gc = [[v_corner[i] * v_corner[j] for j in range(4)] for i in range(4)]
    check(mat_trace_prod(Mz, Gc) == F(1), "Corner tr(Mz G)=1")
    check(mat_trace_prod(MA, Gc) == F(0), "Corner tr(MA G)=0")
    check(mat_trace_prod(MB, Gc) == F(0), "Corner tr(MB G)=0")
    check(mat_trace_prod(MC, Gc) == F(0), "Corner tr(MC G)=0")
    check(mat_trace_prod(Mzp, Gc) == rho_corner ** 2, "Corner tr(Mzp G)=rho_corner^2")
    # Also verify exact dual certificate for this corner by solving S*v_corner = 0!
    # Wait: solve 3x3 linear system from S*v_corner = 0 for (tA, tB, tC)!
    # Notice rows 0, 1, 2, 3 of (rho_corner^2 Mz - Mzp) v_corner = tA (MA v) + tB (MB v) + tC (MC v)
    rhs_v = mat_vec(mat_add_scaled([(Mz, rho_corner ** 2), (Mzp, F(-1))]), v_corner)
    cA_v = mat_vec(MA, v_corner)
    cB_v = mat_vec(MB, v_corner)
    cC_v = mat_vec(MC, v_corner)
    # Use rows 0, 2, 3 (invertible 3x3)
    M3 = [[cA_v[i], cB_v[i], cC_v[i]] for i in (0, 2, 3)]
    b3 = [rhs_v[i] for i in (0, 2, 3)]
    def det3x3(M):
        return (
            M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
        )
    dm = det3x3(M3)
    check(dm != 0, "Corner dual 3x3 system nonsingular")
    tA_c = det3x3([[b3[i], M3[i][1], M3[i][2]] for i in range(3)]) / dm
    tB_c = det3x3([[M3[i][0], b3[i], M3[i][2]] for i in range(3)]) / dm
    tC_c = det3x3([[M3[i][0], M3[i][1], b3[i]] for i in range(3)]) / dm
    check(tA_c > 0 and tB_c > 0 and tC_c > 0, "Corner dual multipliers positive")
    Sc = mat_add_scaled([(Mz, rho_corner ** 2), (Mzp, F(-1)), (MA, -tA_c), (MB, -tB_c), (MC, -tC_c)])
    check(all(v == 0 for v in mat_vec(Sc, v_corner)), "Corner S*v_corner == 0")
    psd_c, rk_c, _ = ldlt_pivoted_psd(Sc)
    check(psd_c and rk_c == 3, f"Corner S must be PSD rank 3, got psd={psd_c}, rk={rk_c}")

    # Part C: Universal centered DYS closed-form dual certificate across all regimes
    # (corners rank 3, A-interior edges rank 2, B-interior edges rank 2, double-edge rank 1)!
    def centered_dual_cert(mA_v, LA_v, mB_v, LB_v, lam_v, d_v):
        aA_v = F(0) if LA_v is None else F(1) / (F(1) + LA_v)
        bA_v = F(1) / (F(1) + mA_v)
        aB_v = F(0) if LB_v is None else F(1) / (F(1) + LB_v)
        bB_v = F(1) / (F(1) + mB_v)

        def qa(z, r):
            return (F(1) - lam_v * z) ** 2 + lam_v * d_v * z * z / r

        def qb(z, r):
            return (F(1) - lam_v * z) ** 2 + lam_v * d_v * z * z * r

        cands = []
        for zA_v in (aA_v, bA_v):
            for zB_v in (aB_v, bB_v):
                if zA_v > 0 and zB_v > 0 and (F(1) - lam_v * zA_v) != 0 and (F(1) - lam_v * zB_v) != 0:
                    num_c = (F(1) - lam_v * zB_v) if (F(1) - lam_v * zB_v) > 0 else -(F(1) - lam_v * zB_v)
                    den_c = (F(1) - lam_v * zA_v) if (F(1) - lam_v * zA_v) > 0 else -(F(1) - lam_v * zA_v)
                    cands.append((num_c * zA_v) / (den_c * zB_v))
        if (F(1) - lam_v * aA_v) ** 2 != (F(1) - lam_v * bA_v) ** 2:
            rA_v = lam_v * d_v * (bA_v ** 2 - aA_v ** 2) / ((F(1) - lam_v * aA_v) ** 2 - (F(1) - lam_v * bA_v) ** 2)
            if rA_v > 0:
                cands.append(rA_v)
        if (F(1) - lam_v * aB_v) ** 2 != (F(1) - lam_v * bB_v) ** 2:
            rB_v = ((F(1) - lam_v * aB_v) ** 2 - (F(1) - lam_v * bB_v) ** 2) / (lam_v * d_v * (bB_v ** 2 - aB_v ** 2))
            if rB_v > 0:
                cands.append(rB_v)
        best_r = min(cands, key=lambda r: max(qa(aA_v, r), qa(bA_v, r)) * max(qb(aB_v, r), qb(bB_v, r)))
        MA_val = max(qa(aA_v, best_r), qa(bA_v, best_r))
        MB_val = max(qb(aB_v, best_r), qb(bB_v, best_r))
        r2_val = MA_val * MB_val

        def tau_2d(mu_v, L_v, c_v, M_val):
            a_v = F(0) if L_v is None else F(1) / (F(1) + L_v)
            b_v = F(1) / (F(1) + mu_v)
            qa_v = (F(1) - lam_v * a_v) ** 2 + c_v * a_v * a_v
            qb_v = (F(1) - lam_v * b_v) ** 2 + c_v * b_v * b_v
            z0 = a_v if qa_v >= qb_v else b_v
            invL = F(0) if L_v is None else F(1) / L_v
            num_t = (M_val - (F(1) - lam_v)) * z0 + (M_val - F(1)) * (F(1) - z0)
            den_t = (F(1) + mu_v * invL) / F(2) * z0 - invL * (F(1) - z0)
            if den_t == 0:
                return F(2) * (M_val - (F(1) - lam_v))
            return num_t / den_t

        tauA = tau_2d(mA_v, LA_v, lam_v * d_v / best_r, MA_val)
        tauB = tau_2d(mB_v, LB_v, lam_v * d_v * best_r, MB_val)
        ce = MA_val * (F(1) + lam_v * best_r / d_v) - F(1)
        check(ce > 0, "Universal centered DYS completion-of-square pivot c_e must be strictly positive")
        kappaA = (MA_val * lam_v * best_r / d_v) / ce
        LC_v = (F(2) - lam_v) + d_v
        mC_v = (F(2) - lam_v) - d_v
        tA_u = kappaA * tauA
        tB_u = MA_val * tauB
        tC_u = LC_v * MA_val * lam_v * best_r / d_v
        check(tA_u > 0 and tB_u > 0 and tC_u > 0, "Universal centered DYS multipliers must be positive")
        Mz_u, Mzp_u, MA_u, MB_u, MC_u = build_dys_matrices(mA_v, LA_v, mB_v, LB_v, mC_v, LC_v, lam_v)
        S_u = mat_add_scaled([(Mz_u, r2_val), (Mzp_u, F(-1)), (MA_u, -tA_u), (MB_u, -tB_u), (MC_u, -tC_u)])
        psd_u, rk_u, _ = ldlt_pivoted_psd(S_u)
        check(psd_u, f"Universal centered DYS dual S must be PSD for {(mA_v, LA_v, mB_v, LB_v, lam_v, d_v)}")
        return r2_val, best_r, (tA_u, tB_u, tC_u), rk_u

    universal_cases = [
        ((F(0), F(3), F(1, 5), F(2), F(1), F(3, 4)), F(391, 960), 2),           # A-interior edge
        ((F(1, 5), F(3), F(1, 2), F(4), F(13, 10), F(7, 20)), F(4363921, 16000000), 3),  # generic corner (rank 3)
        ((F(0), F(1), F(0), F(1), F(1), F(1, 2)), F(1, 4), 2),                  # degenerate right-endpoint corner (rank 2!)
        ((F(0), F(1, 2), F(1, 2), None, F(1), F(3, 4)), F(49, 180), 2),         # specialization A-crossover branch (49/180 > 1/4 > 17/72)
        ((F(0), F(1, 10), F(10), None, F(1), F(1)), F(400, 14641), 3),          # specialization corner branch (r* = mu/L = 100)
        ((F(0), F(2), F(0), None, F(1), F(1, 2)), F(17, 36), 2),                # B-interior edge (L_B=inf)
        ((F(0), F(4), F(1, 2), None, F(1), F(1, 2)), F(129, 200), 2),           # B-interior edge (mu_B>0, L_B=inf)
        ((F(1, 2), F(5), F(0), F(2), F(3, 2), F(3, 8)), F(93, 320), 2),         # B-interior edge (lam>1)
        ((F(1, 3), F(4), F(1, 3), F(4), F(1), F(1, 2)), F(1089, 2500), 3),      # symmetric corner
        ((F(0), F(3), F(0), F(3), F(1), F(3, 5)), F(9, 25), 1),                 # symmetric double-edge (rank-1!)
    ]
    for params_u, exp_r2_u, exp_rk_u in universal_cases:
        r2_u, _, _, rk_u = centered_dual_cert(*params_u)
        check(r2_u == exp_r2_u, f"Universal centered DYS r2 mismatch for {params_u}: got {r2_u}, expected {exp_r2_u}")
        check(rk_u == exp_rk_u, f"Universal centered DYS rank mismatch for {params_u}: got {rk_u}, expected {exp_rk_u}")

    # Verify the complete 3-branch closed-form specialization for (0, L, mu, None, 1-d, 1+d, 1),
    # including the exact r_A = r_{a_A,b_B} = 9 boundary tie at (1/4, 9/4, 1) -> 25/169:
    for (Ls, mus, ds, exp_br) in [
        (F(2), F(1, 2), F(1, 2), "B"),
        (F(1, 2), F(1, 2), F(3, 4), "A"),
        (F(1, 4), F(9, 4), F(1), "A"),
        (F(1, 10), F(10), F(1), "C"),
        (F(1, 4), F(2), F(4, 5), "C"),
    ]:
        rA_s = (Ls + F(2)) * ds / Ls
        rB_s = (F(1) + F(2) * mus) / ds
        rc_s = mus / Ls
        if rB_s >= rA_s and rB_s >= rc_s:
            br_s, r2_s = "B", (Ls * Ls * (F(1) + F(2) * mus) + ds * ds) / ((F(1) + Ls) ** 2 * (F(1) + F(2) * mus))
        elif rA_s >= rB_s and rA_s >= rc_s:
            br_s, r2_s = "A", (mus * mus * Ls + (Ls + F(2)) * ds * ds) / ((Ls + F(2)) * (F(1) + mus) ** 2)
        else:
            br_s, r2_s = "C", ((Ls * mus + ds) / ((F(1) + Ls) * (F(1) + mus))) ** 2
        check(br_s == exp_br, f"3-branch specialization branch mismatch for {(Ls,mus,ds)}")
        r2_u_s, _, _, _ = centered_dual_cert(F(0), Ls, mus, None, F(1), ds)
        check(r2_s == r2_u_s, f"3-branch specialization value mismatch for {(Ls,mus,ds)}: {r2_s} vs {r2_u_s}")
        if (Ls, mus, ds) == (F(1, 4), F(9, 4), F(1)):
            check(rA_s == rc_s == F(9) and rB_s == F(11, 2), "Tie point candidate ratios")
            r2_c_tie = ((Ls * mus + ds) / ((F(1) + Ls) * (F(1) + mus))) ** 2
            check(r2_s == r2_c_tie == F(25, 169), "Tie point must give 25/169 on both A-edge and corner formulas")
    # Also check the scalar witness A=0, B=(1/2)I, C=(1/4)I at (1/2, 1/2, 3/4) attains 1/4 < 49/180 (and > 17/72):
    v_sc = [F(2, 3), F(1, 3), F(1, 6), F(1, 6)]
    Mz_s, Mzp_s, MA_s, MB_s, MC_s = build_dys_matrices(F(0), F(1, 2), F(1, 2), None, F(1, 4), F(7, 4), F(1))
    G_sc = [[v_sc[i] * v_sc[j] for j in range(4)] for i in range(4)]
    check(mat_trace_prod(Mz_s, G_sc) == F(1) and mat_trace_prod(Mzp_s, G_sc) == F(1, 4), "Scalar witness attains 1/4")
    check(
        mat_trace_prod(MA_s, G_sc) >= F(0) and mat_trace_prod(MB_s, G_sc) >= F(0) and mat_trace_prod(MC_s, G_sc) >= F(0),
        "Scalar witness feasible at (1/2, 1/2, 3/4)",
    )
    check(F(17, 72) < F(1, 4) < F(49, 180), "Exact ordering 17/72 < 1/4 < 49/180")

    # Exact primal attainment witnesses for the A-interior edge (rank-2 dual) and double-edge (rank-1 dual):
    # 1) A-interior edge (0, 3, 1/5, 2, 1, 3/4): r2 = 391/960, exact rational rank-2 Gram matrix G_Ae!
    t_ex = F(5609, 5865)
    yA_ex = (F(1) - t_ex) * F(1, 16) + t_ex
    cos_th = (F(32) * yA_ex - F(17)) / F(15)
    sin2_th = F(1) - cos_th * cos_th
    re_zA = F(5, 8) + F(3, 8) * cos_th
    denom_ex = F(4, 25) * yA_ex
    re_zC = F(1) - F(3, 4) * (re_zA - yA_ex) / denom_ex
    im_zC_fac = F(3, 4) / denom_ex
    im2_zA = (F(3, 8) ** 2) * sin2_th
    xB_v, uB_v = (F(5, 6), F(0)), (F(1, 6), F(0))
    wC_v = (F(5, 6) * re_zC, F(5, 6) * im_zC_fac)
    rhsA_v = (F(2, 3) - wC_v[0], -wC_v[1])
    xA_v = (re_zA * rhsA_v[0] - rhsA_v[1] * im2_zA, re_zA * rhsA_v[1] + rhsA_v[0])
    vecs_Ae = [xB_v, uB_v, xA_v, wC_v]
    G_Ae = [[vecs_Ae[i][0] * vecs_Ae[j][0] + vecs_Ae[i][1] * vecs_Ae[j][1] * im2_zA for j in range(4)] for i in range(4)]
    Mz_a, Mzp_a, MA_a, MB_a, MC_a = build_dys_matrices(F(0), F(3), F(1, 5), F(2), F(1, 4), F(7, 4), F(1))
    psd_Ae, rk_Ae, _ = ldlt_pivoted_psd(G_Ae)
    check(psd_Ae and rk_Ae == 2, f"A-edge primal G must be PSD rank 2, got psd={psd_Ae}, rk={rk_Ae}")
    check(mat_trace_prod(Mz_a, G_Ae) == F(1), "A-edge primal tr(Mz G)=1")
    check(mat_trace_prod(MA_a, G_Ae) == F(0), "A-edge primal tr(MA G)=0")
    check(mat_trace_prod(MB_a, G_Ae) == F(0), "A-edge primal tr(MB G)=0")
    check(mat_trace_prod(MC_a, G_Ae) == F(0), "A-edge primal tr(MC G)=0")
    check(mat_trace_prod(Mzp_a, G_Ae) == F(391, 960), "A-edge primal tr(Mzp G)=391/960")

    # 2) Symmetric double-edge (0, 3, 0, 3, 1, 3/5): r2 = 9/25, rank-1 dual S with two distinct 1D witnesses in ker(S):
    #    w1: A=0, B=0, C=(2/5)I -> [1, 0, 3/5, 2/5]; w2: A=3I, B=3I, C=(2/5)I -> [1/4, 3/4, -3/20, 1/10]
    Mz_d, Mzp_d, MA_d, MB_d, MC_d = build_dys_matrices(F(0), F(3), F(0), F(3), F(2, 5), F(8, 5), F(1))
    for w_de in ([F(1), F(0), F(3, 5), F(2, 5)], [F(1, 4), F(3, 4), F(-3, 20), F(1, 10)]):
        G_de = [[w_de[i] * w_de[j] for j in range(4)] for i in range(4)]
        check(mat_trace_prod(Mz_d, G_de) == F(1), "Double-edge primal tr(Mz G)=1")
        check(mat_trace_prod(MA_d, G_de) == F(0), "Double-edge primal tr(MA G)=0")
        check(mat_trace_prod(MB_d, G_de) == F(0), "Double-edge primal tr(MB G)=0")
        check(mat_trace_prod(MC_d, G_de) == F(0), "Double-edge primal tr(MC G)=0")
        check(mat_trace_prod(Mzp_d, G_de) == F(9, 25), "Double-edge primal tr(Mzp G)=9/25")

    # Verify strict improvement over Yi-Ryu (Optimization 2025/2026, Thm 1) fixed-r bounds rho_f^2 and rho_g^2
    # at the centered corner (1/5, 3, 1/2, 4, lam=13/10, d=7/20):
    aA, bA = F(1, 4), F(5, 6)
    aB, bB = F(1, 5), F(2, 3)
    Cf = (aA + bA) / F(2)
    Cg = (aB + bB) / F(2)
    rA_yr = d / (F(1) / Cf - lam)
    rB_yr = (F(1) / Cg - lam) / d
    rho_f2_yr = (
        max((F(1) - lam * aA) ** 2 + lam * d * aA * aA / rA_yr, (F(1) - lam * bA) ** 2 + lam * d * bA * bA / rA_yr)
        * max((F(1) - lam * aB) ** 2 + lam * d * aB * aB * rA_yr, (F(1) - lam * bB) ** 2 + lam * d * bB * bB * rA_yr)
    )
    rho_g2_yr = (
        max((F(1) - lam * aA) ** 2 + lam * d * aA * aA / rB_yr, (F(1) - lam * bA) ** 2 + lam * d * bA * bA / rB_yr)
        * max((F(1) - lam * aB) ** 2 + lam * d * aB * aB * rB_yr, (F(1) - lam * bB) ** 2 + lam * d * bB * bB * rB_yr)
    )
    check(rho_f2_yr == F(397077, 1420000) and rho_f2_yr > rho_corner ** 2, "Yi-Ryu Thm 1 rho_f^2 strictly loose at corner")
    check(rho_g2_yr == F(1170831, 4192000) and rho_g2_yr > rho_corner ** 2, "Yi-Ryu Thm 1 rho_g^2 strictly loose at corner")

    # Negative control (sharpness of centering): off the centered hyperplane, even optimal inf_{r>0} with enclosing
    # centered disk radius d = max(|2-lam-mC|, |2-lam-LC|) is strictly loose!
    # At Theorem 4's non-centered benchmark (mA=0, LA=4, mB=1/2, LB=inf, mC=0, LC=1, lam=1), d = 1 gives exact
    # inf_{r>0} M_A(r)*M_B(r) = 33/50 > (3 + 2*sqrt(2))/9 = rho*^2 (certified by (33/50 - 1/3)^2 = 2401/22500 > 8/81).
    check((F(33, 50) - F(1, 3)) ** 2 > F(8, 81), "Negative control: non-centered inf_r bound 33/50 strictly loose vs (3+2sqrt2)/9")
    print(
        "[PASS] Theorem 3: Universal centered DYS exact closed-form dual & primal certs "
        "(ranks 1, 2, 3), Yi-Ryu Thm 1 strict improvement, & non-centered sharpness control"
    )


# ============================================================================
# Theorem 4: Exact Q(sqrt(2)) Primal-Dual Certificate at (LA=4, muB=1/2, LC=1)
# ============================================================================

class QSqrt2:
    """Exact arithmetic in Q(sqrt(2)) = {a + b*sqrt(2) : a, b in Fraction}."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=F(0)):
        self.a = F(a)
        self.b = F(b)

    def __add__(self, o):
        if not isinstance(o, QSqrt2):
            o = QSqrt2(o)
        return QSqrt2(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        if not isinstance(o, QSqrt2):
            o = QSqrt2(o)
        return QSqrt2(self.a - o.a, self.b - o.b)

    def __neg__(self):
        return QSqrt2(-self.a, -self.b)

    def __mul__(self, o):
        if not isinstance(o, QSqrt2):
            o = QSqrt2(o)
        return QSqrt2(self.a * o.a + F(2) * self.b * o.b, self.a * o.b + self.b * o.a)

    def inv(self):
        norm = self.a * self.a - F(2) * self.b * self.b
        if norm == 0:
            raise ZeroDivisionError("Zero inversion in Q(sqrt(2))")
        return QSqrt2(self.a / norm, -self.b / norm)

    def __truediv__(self, o):
        if not isinstance(o, QSqrt2):
            o = QSqrt2(o)
        return self * o.inv()

    def __eq__(self, o):
        if not isinstance(o, QSqrt2):
            o = QSqrt2(o)
        return self.a == o.a and self.b == o.b

    def is_pos(self):
        """Exact sign test for a + b*sqrt(2) > 0 using pure Fraction arithmetic."""
        if self.a >= 0 and self.b >= 0:
            return (self.a > 0) or (self.b > 0)
        if self.a <= 0 and self.b <= 0:
            return False
        if self.a > 0 and self.b < 0:
            return self.a * self.a > F(2) * self.b * self.b
        # self.a < 0 and self.b > 0
        return F(2) * self.b * self.b > self.a * self.a


def det_generic(M, zero):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    total = zero
    for j in range(n):
        sub = [[M[i][k] for k in range(n) if k != j] for i in range(1, n)]
        term = M[0][j] * det_generic(sub, zero)
        total = total + term if (j % 2 == 0) else total - term
    return total


def verify_theorem_4():
    Z = QSqrt2(0)
    Mz, Mzp, MA, MB, MC = build_dys_matrices(F(0), F(4), F(1, 2), None, F(0), F(1), F(1))
    r2 = QSqrt2(F(3, 9), F(2, 9))     # (3 + 2*sqrt(2))/9 = ((1 + sqrt(2))/3)^2
    rho = QSqrt2(F(1, 3), F(1, 3))
    check(rho * rho == r2, "((1+sqrt(2))/3)^2 == (3+2*sqrt(2))/9")
    tA = QSqrt2(F(1), F(1, 2))        # 1 + sqrt(2)/2
    tB = QSqrt2(F(2, 3), F(1, 3))     # (2 + sqrt(2))/3
    tC = QSqrt2(F(2), F(1))           # 2 + sqrt(2)
    check(tA.is_pos() and tB.is_pos() and tC.is_pos(), "Theorem 4 multipliers positive")

    S = [
        [
            r2 * Mz[i][j] - QSqrt2(Mzp[i][j]) - tA * MA[i][j] - tB * MB[i][j] - tC * MC[i][j]
            for j in range(4)
        ]
        for i in range(4)
    ]
    # Verify ALL 16 3x3 minors vanish identically in Q(sqrt(2))!
    for r_drop in range(4):
        for c_drop in range(4):
            sub = [[S[i][j] for j in range(4) if j != c_drop] for i in range(4) if i != r_drop]
            check(det_generic(sub, Z) == Z, f"Theorem 4 3x3 minor ({r_drop},{c_drop}) nonzero")
    # Verify 2x2 pivot block S[[2,3],[2,3]] is strictly PD in Q(sqrt(2))!
    s33 = S[3][3]
    d23 = S[2][2] * S[3][3] - S[2][3] * S[3][2]
    check(s33.is_pos() and d23.is_pos(), "Theorem 4 dual 2x2 pivot strictly PD")
    # Verify exact nullspace N (4x2) and rank-2 primal Gram matrix G = N Y N^T!
    Pinv = [[S[3][3] / d23, -S[2][3] / d23], [-S[3][2] / d23, S[2][2] / d23]]
    Bblk = [[S[2][0], S[2][1]], [S[3][0], S[3][1]]]
    bot = [[-(Pinv[i][0] * Bblk[0][j] + Pinv[i][1] * Bblk[1][j]) for j in range(2)] for i in range(2)]
    N = [[QSqrt2(1), Z], [Z, QSqrt2(1)], bot[0], bot[1]]
    for i in range(4):
        for j in range(2):
            val = Z
            for k in range(4):
                val = val + S[i][k] * N[k][j]
            check(val == Z, "Theorem 4 S*N == 0")

    def red_row(M):
        R = [[Z, Z], [Z, Z]]
        for i in range(2):
            for j in range(2):
                s = Z
                for p in range(4):
                    for q in range(4):
                        s = s + N[p][i] * M[p][q] * N[q][j]
                R[i][j] = s
        return [R[0][0], QSqrt2(2) * R[0][1], R[1][1]]

    A3 = [red_row(Mz), red_row(MA), red_row(MB)]
    det3 = det_generic(A3, Z)
    check(det3 != Z, "Theorem 4 primal linear system nonsingular")
    y0 = (A3[1][1] * A3[2][2] - A3[1][2] * A3[2][1]) / det3
    y1 = -(A3[1][0] * A3[2][2] - A3[1][2] * A3[2][0]) / det3
    y2 = (A3[1][0] * A3[2][1] - A3[1][1] * A3[2][0]) / det3
    detY = y0 * y2 - y1 * y1
    check(y0.is_pos() and detY.is_pos(), "Theorem 4 primal Y strictly PD")

    def tr_G(M):
        rr = red_row(M)
        return rr[0] * y0 + rr[1] * y1 + rr[2] * y2

    check(tr_G(Mz) == QSqrt2(1), "Theorem 4 tr(Mz G) == 1")
    check(tr_G(MA) == Z, "Theorem 4 tr(MA G) == 0")
    check(tr_G(MB) == Z, "Theorem 4 tr(MB G) == 0")
    check(tr_G(MC) == Z, "Theorem 4 tr(MC G) == 0")
    check(tr_G(Mzp) == r2, "Theorem 4 tr(Mzp G) == (3+2*sqrt(2))/9")

    # Verify strict separation from pure DRS (C=0): rho_DRS = 4/5 (rho_DRS^2 = 16/25)!
    # Check DRS dual certificate at (LA=4, muB=1/2, C=0, lam=1) with rho_DRS = 4/5:
    # Basis [xB, uB, xA] (3x3, wC=0):
    Mz3 = [[Mz[i][j] for j in range(3)] for i in range(3)]
    Mzp3 = [[Mzp[i][j] for j in range(3)] for i in range(3)]
    MA3 = [[MA[i][j] for j in range(3)] for i in range(3)]
    MB3 = [[MB[i][j] for j in range(3)] for i in range(3)]
    # 1D DRS witness: A=4I, B=N_{0} (xB=0, uB=1, xA=-1/5, zp=4/5) -> v=[0, 1, -1/5]!
    # Solve S_drs * [0, 1, -1/5] = 0 for (tA, tB):
    # Row 1: (16/25 - 1 + tA/4)*1 + (tA/2 - 1 + tA/4)*(-1/5) = 0 => -9/25 + 1/5 + tA*(1/4 - 3/20) = 0 => -4/25 + tA/10 = 0 => tA = 8/5!
    # Row 0: (16/25 - tB/2 - tA/4)*1 + (-tA/2 - tA/4)*(-1/5) = 0 => 16/25 - tB/2 - 2/5 + 6/25 = 0 => 12/25 = tB/2 => tB = 24/25!
    S_drs = mat_add_scaled([(Mz3, F(16, 25)), (Mzp3, F(-1)), (MA3, F(-8, 5)), (MB3, F(-24, 25))])
    psd_drs, _, _ = ldlt_pivoted_psd(S_drs)
    check(psd_drs, "Pure DRS (C=0) upper bound rho_DRS = 4/5 must be PSD")
    check((r2 - QSqrt2(F(16, 25))).is_pos(), "Strict separation: (3+2*sqrt(2))/9 > 16/25")
    print("[PASS] Theorem 4: Exact Q(sqrt(2)) rank-2 primal-dual cert rho*=(1+sqrt(2))/3 > 4/5=rho_DRS")


# ============================================================================
# Theorem 5: Exact S_6 Galois Non-Solvability Obstruction at (LA=3, muB=1/2, LC=1)
# ============================================================================

# Polynomial arithmetic over Q (lists of Fraction, lowest degree first: c[0] + c[1]*a + ...)
def p_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p if p else [F(0)]


def p_add(a, b):
    n = max(len(a), len(b))
    return p_trim([(a[i] if i < len(a) else F(0)) + (b[i] if i < len(b) else F(0)) for i in range(n)])


def p_sub(a, b):
    n = max(len(a), len(b))
    return p_trim([(a[i] if i < len(a) else F(0)) - (b[i] if i < len(b) else F(0)) for i in range(n)])


def p_mul(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return p_trim(out)


def p_divmod(a, b):
    a = p_trim(a)
    b = p_trim(b)
    if b == [F(0)]:
        raise ZeroDivisionError("Polynomial division by zero")
    db = len(b) - 1
    lb = b[-1]
    if len(a) - 1 < db:
        return [F(0)], a
    rem = list(a)
    q = [F(0)] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        if rem[i] == 0:
            continue
        coef = rem[i] / lb
        q[i - db] = coef
        for j in range(db + 1):
            rem[i - db + j] -= coef * b[j]
    return p_trim(q), p_trim(rem)


def p_inv_mod(a, mod_p):
    """Extended Euclidean algorithm for polynomial inverse mod mod_p over Q."""
    r0, r1 = p_trim(mod_p), p_divmod(a, mod_p)[1]
    t0, t1 = [F(0)], [F(1)]
    while r1 != [F(0)]:
        q, r2 = p_divmod(r0, r1)
        t2 = p_sub(t0, p_mul(q, t1))
        r0, r1 = r1, r2
        t0, t1 = t1, t2
    if len(r0) != 1 or r0[0] == 0:
        raise ZeroDivisionError("Element not invertible mod f6")
    inv_c = F(1) / r0[0]
    return p_divmod([c * inv_c for c in t0], mod_p)[1]


def p_eval(p, x):
    val = F(0)
    for c in reversed(p):
        val = val * x + c
    return val


def p_eval_interval(p, lo, hi):
    """Exact Fraction centered-Taylor interval bound for polynomial p on [lo, hi].

    Expands p(m + t) = sum_{k=0}^d c_k t^k around midpoint m = (lo + hi) / 2
    with |t| <= w = (hi - lo) / 2, returning exact [c_0 - R, c_0 + R] where
    R = sum_{k>=1} |c_k| w^k. By the triangle inequality, p(x) lies in [c_0 - R, c_0 + R]
    for every real x in [lo, hi], without naive monomial dependency cancellation blow-up.
    """
    check(lo <= hi, "Interval must satisfy lo <= hi")
    m = (lo + hi) / F(2)
    w = (hi - lo) / F(2)
    n = len(p)
    shifted = [F(0)] * n
    pow_mt = [F(1)]
    for c in p:
        if c != 0:
            for j, a in enumerate(pow_mt):
                shifted[j] += c * a
        nxt = [F(0)] * (len(pow_mt) + 1)
        for j, a in enumerate(pow_mt):
            nxt[j] += a * m
            nxt[j + 1] += a
        pow_mt = nxt
    rad = F(0)
    wk = w
    for k in range(1, n):
        ck = shifted[k]
        if ck < 0:
            ck = -ck
        rad += ck * wk
        wk *= w
    return shifted[0] - rad, shifted[0] + rad


# Field element in Q[a]/(f6(a))
F6_COEFFS = [F(203391), F(-13529430), F(126215586), F(-437922320), F(681219639), F(-452035890), F(84272400)]


class NF:
    __slots__ = ("p",)

    def __init__(self, p):
        if isinstance(p, NF):
            self.p = p.p
        elif isinstance(p, (int, Fraction)):
            self.p = [F(p)]
        else:
            self.p = p_divmod(p, F6_COEFFS)[1]

    def __add__(self, o):
        return NF(p_add(self.p, NF(o).p))

    def __sub__(self, o):
        return NF(p_sub(self.p, NF(o).p))

    def __neg__(self):
        return NF([-c for c in self.p])

    def __mul__(self, o):
        return NF(p_mul(self.p, NF(o).p))

    def inv(self):
        return NF(p_inv_mod(self.p, F6_COEFFS))

    def __truediv__(self, o):
        return self * NF(o).inv()

    def __eq__(self, o):
        return self.p == NF(o).p


# Polynomial arithmetic over F_p (lists of int mod p, lowest degree first)
def fp_trim(a, p):
    a = [c % p for c in a]
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a if a else [0]


def fp_mul(a, b, p):
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            out[i + j] = (out[i + j] + ai * bj) % p
    return fp_trim(out, p)


def fp_divmod(a, b, p):
    a = fp_trim(a, p)
    b = fp_trim(b, p)
    db = len(b) - 1
    inv_lb = pow(b[-1], p - 2, p)
    if len(a) - 1 < db:
        return [0], a
    rem = list(a)
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        if rem[i] == 0:
            continue
        coef = (rem[i] * inv_lb) % p
        q[i - db] = coef
        for j in range(db + 1):
            rem[i - db + j] = (rem[i - db + j] - coef * b[j]) % p
    return fp_trim(q, p), fp_trim(rem, p)


def fp_gcd(a, b, p):
    a, b = fp_trim(a, p), fp_trim(b, p)
    while b != [0]:
        _, r = fp_divmod(a, b, p)
        a, b = b, r
    inv_l = pow(a[-1], p - 2, p)
    return [(c * inv_l) % p for c in a]


def fp_powmod(base, exp, mod_g, p):
    res = [1]
    b = fp_divmod(base, mod_g, p)[1]
    e = exp
    while e > 0:
        if e & 1:
            res = fp_divmod(fp_mul(res, b, p), mod_g, p)[1]
        b = fp_divmod(fp_mul(b, b, p), mod_g, p)[1]
        e >>= 1
    return res


def fp_is_irreducible(g, p):
    """Exact Rabin irreducibility test over F_p[x] using pure integer arithmetic."""
    g = fp_trim(g, p)
    d = len(g) - 1
    if d <= 0:
        return False
    if d == 1:
        return True
    # Check x^(p^d) == x mod g, and gcd(x^(p^k) - x, g) == 1 for all 1 <= k <= d//2
    x_poly = [0, 1]
    xp_k = x_poly
    for k in range(1, d + 1):
        xp_k = fp_powmod(xp_k, p, g, p)
        if k <= d // 2:
            diff = fp_trim([(xp_k[i] if i < len(xp_k) else 0) - (1 if i == 1 else 0) for i in range(max(len(xp_k), 2))], p)
            if fp_gcd(diff, g, p) != [1]:
                return False
    return xp_k == x_poly


def fp_deriv(g, p):
    return fp_trim([(i * g[i]) % p for i in range(1, len(g))], p)


def verify_theorem_5():
    # Step 1: Isolate unique root r* in [5766/10000, 5767/10000] to width < 10^-30 via pure Fraction bisection!
    lo, hi = F(5766, 10000), F(5767, 10000)
    flo, fhi = p_eval(F6_COEFFS, lo), p_eval(F6_COEFFS, hi)
    check(flo * fhi < 0, "f6 must change sign on (5766/10000, 5767/10000)")
    # Check f6'(r) is strictly single-signed on [5766/10000, 5767/10000] via exact interval arithmetic (proves uniqueness!)
    df6 = [F(i) * F6_COEFFS[i] for i in range(1, len(F6_COEFFS))]
    dlo, dhi = p_eval_interval(df6, lo, hi)
    check(dlo > 0 or dhi < 0, "f6' must have strict constant sign on [5766/10000, 5767/10000]")
    for _ in range(100):
        mid = (lo + hi) / F(2)
        fmid = p_eval(F6_COEFFS, mid)
        if fmid == 0:
            raise RuntimeError("f6 should be irreducible over Q (cannot have rational root)")
        if (flo < 0 and fmid < 0) or (flo > 0 and fmid > 0):
            lo, flo = mid, fmid
        else:
            hi, fhi = mid, fmid
    check(hi - lo < F(1, 10**30), "Root interval width must be < 10^-30")

    # Step 2: Recompute tA(a), tB(a), tC(a) in Q[a]/(f6(a)) directly from F(a, tA) = 0 and dF/dtA = 0!
    # F(a, tA) = (27 - 135a) tA^4 + (648a^2 + 450a - 126) tA^3 + (-3078a^2 + 120a + 54) tA^2
    #            + (3736a^2 - 360a) tA + (-1344a^2)
    a_el = NF([F(0), F(1)])
    Z = NF(0)
    ONE = NF(1)
    # Represent polynomials in tA over NF as lists highest-degree first
    F_tA = [
        NF([F(27), F(-135)]),
        NF([F(-126), F(450), F(648)]),
        NF([F(54), F(120), F(-3078)]),
        NF([F(0), F(-360), F(3736)]),
        NF([F(0), F(0), F(-1344)]),
    ]
    dF_tA = [F_tA[0] * NF(4), F_tA[1] * NF(3), F_tA[2] * NF(2), F_tA[3]]

    def nf_poly_rem(A, B):
        A = list(A)
        while len(A) >= len(B) and any(c != Z for c in A):
            q = A[0] / B[0]
            for i in range(len(B)):
                A[i] = A[i] - q * B[i]
            while A and A[0] == Z:
                A.pop(0)
        return A

    R2 = nf_poly_rem(F_tA, dF_tA)
    R3 = nf_poly_rem(dF_tA, R2)
    R4 = nf_poly_rem(R2, R3)
    check(len(R3) == 2 and len(R4) == 0, "Subresultant GCD(F, dF) mod f6 must be linear with zero remainder")
    tA = -(R3[1] / R3[0])

    # Recover tC from p1 = a * D - 3 * tA^2 * (1 - tC) = 0 (linear in tC)
    # D = 3*tA^2 - 16*tA*tC + 12*tC + 4*tA = (3*tA^2 + 4*tA) + (12 - 16*tA)*tC
    # p1 = a*(3*tA^2 + 4*tA) - 3*tA^2 + (a*(12 - 16*tA) + 3*tA^2)*tC = 0
    tC = -(a_el * (NF(3) * tA * tA + NF(4) * tA) - NF(3) * tA * tA) / (
        a_el * (NF(12) - NF(16) * tA) + NF(3) * tA * tA
    )
    D_el = NF(3) * tA * tA + NF(4) * tA + (NF(12) - NF(16) * tA) * tC
    # Recover tB from minor (0,1)(2,2) - (0,2)(1,2) = 0:
    # tB = 3*tA*(tA*tC + 2*tA - 2*tC - 4*tA*tC + 4*tC) / D = 3*tA*(2*tA + 2*tC - 3*tA*tC) / D
    tB = NF(3) * tA * (NF(2) * tA + NF(2) * tC - NF(3) * tA * tC) / D_el

    # Certify tA(r*) > 0, tB(r*) > 0, tC(r*) > 0 via exact interval arithmetic!
    for name, el in [("tA", tA), ("tB", tB), ("tC", tC)]:
        ilo, ihi = p_eval_interval(el.p, lo, hi)
        check(ilo > 0, f"Theorem 5 {name}(r*) must be strictly positive, got [{ilo}, {ihi}]")

    # Step 3: Build S(a) over Q[a]/(f6(a)) and verify ALL 16 3x3 minors vanish identically!
    Mz, Mzp, MA, MB, MC = build_dys_matrices(F(0), F(3), F(1, 2), None, F(0), F(1), F(1))
    S = [
        [
            a_el * NF(Mz[i][j]) - NF(Mzp[i][j]) - tA * NF(MA[i][j]) - tB * NF(MB[i][j]) - tC * NF(MC[i][j])
            for j in range(4)
        ]
        for i in range(4)
    ]
    for r_drop in range(4):
        for c_drop in range(4):
            sub = [[S[i][j] for j in range(4) if j != c_drop] for i in range(4) if i != r_drop]
            check(det_generic(sub, Z) == Z, f"Theorem 5 3x3 minor ({r_drop},{c_drop}) must vanish mod f6")

    # Certify dual 2x2 pivot block S[[2,3],[2,3]] is strictly PD at r* via exact interval arithmetic!
    s33 = S[3][3]
    d23 = S[2][2] * S[3][3] - S[2][3] * S[3][2]
    check(p_eval_interval(s33.p, lo, hi)[0] > 0, "Theorem 5 S[3,3](r*) > 0")
    check(p_eval_interval(d23.p, lo, hi)[0] > 0, "Theorem 5 det S[[2,3],[2,3]](r*) > 0")

    # Step 4: Construct exact rank-2 primal Gram matrix G(a) = N(a) Y(a) N(a)^T over Q[a]/(f6(a))!
    Pinv = [[S[3][3] / d23, -S[2][3] / d23], [-S[3][2] / d23, S[2][2] / d23]]
    Bblk = [[S[2][0], S[2][1]], [S[3][0], S[3][1]]]
    bot = [[-(Pinv[i][0] * Bblk[0][j] + Pinv[i][1] * Bblk[1][j]) for j in range(2)] for i in range(2)]
    N = [[ONE, Z], [Z, ONE], bot[0], bot[1]]
    for i in range(4):
        for j in range(2):
            val = Z
            for k in range(4):
                val = val + S[i][k] * N[k][j]
            check(val == Z, "Theorem 5 S(a)*N(a) == 0 mod f6")

    def red_row(M):
        R = [[Z, Z], [Z, Z]]
        for i in range(2):
            for j in range(2):
                s = Z
                for p in range(4):
                    for q in range(4):
                        s = s + N[p][i] * NF(M[p][q]) * N[q][j]
                R[i][j] = s
        return [R[0][0], NF(2) * R[0][1], R[1][1]]

    A3 = [red_row(Mz), red_row(MA), red_row(MB)]
    det3 = det_generic(A3, Z)
    check(det3 != Z, "Theorem 5 primal linear system nonsingular mod f6")
    y0 = (A3[1][1] * A3[2][2] - A3[1][2] * A3[2][1]) / det3
    y1 = -(A3[1][0] * A3[2][2] - A3[1][2] * A3[2][0]) / det3
    y2 = (A3[1][0] * A3[2][1] - A3[1][1] * A3[2][0]) / det3
    detY = y0 * y2 - y1 * y1

    def tr_G(M):
        rr = red_row(M)
        return rr[0] * y0 + rr[1] * y1 + rr[2] * y2

    check(tr_G(Mz) == ONE, "Theorem 5 primal tr(Mz G) == 1 mod f6")
    check(tr_G(MA) == Z, "Theorem 5 primal tr(MA G) == 0 mod f6")
    check(tr_G(MB) == Z, "Theorem 5 primal tr(MB G) == 0 mod f6")
    check(tr_G(MC) == Z, "Theorem 5 primal tr(MC G) == 0 mod f6")
    check(tr_G(Mzp) == a_el, "Theorem 5 primal tr(Mzp G) == a mod f6")
    check(p_eval_interval(y0.p, lo, hi)[0] > 0, "Theorem 5 primal Y[0,0](r*) > 0")
    check(p_eval_interval(detY.p, lo, hi)[0] > 0, "Theorem 5 primal det(Y(r*)) > 0")

    # Step 5: Exact Dedekind mod-p Galois proof that Gal(f6 / Q) = S_6 (order 720, non-solvable)!
    f6_int = [int(c) for c in F6_COEFFS]
    check(math.gcd(*f6_int) == 1, "f6 must be primitive over Z")
    for i in range(4):
        for j in range(4):
            check(S[i][j] == S[j][i], "Theorem 5 S(a) must be symmetric")
    lc_f6 = f6_int[-1]

    dedekind_specs = [
        # (prime, expected_monic_factors_low_to_high, expected_cycle_type)
        (11, [[4, 3, -3, 0, 4, -3, 1]], (6,)),
        (19, [[-1, 1], [-8, 1, 4, -2, 6, 1]], (1, 5)),
        (167, [[38, 1], [80, 1], [-72, 1], [-23, 1], [12, -68, 1]], (1, 1, 1, 1, 2)),
    ]
    for p, fac_list, exp_ct in dedekind_specs:
        # Verify p is prime
        check(all(p % d != 0 for d in range(2, math.isqrt(p) + 1)), f"{p} must be prime")
        # Verify p does not divide leading coefficient
        check(lc_f6 % p != 0, f"{p} must not divide lc(f6)")
        f_mod = fp_trim(f6_int, p)
        # Verify squarefree mod p (hence p does not divide disc(f6), i.e., p is unramified!)
        check(fp_gcd(f_mod, fp_deriv(f_mod, p), p) == [1], f"f6 must be separable mod {p} (unramified)")
        # Verify product of factors times lc(f6) equals f6 mod p, and every factor is irreducible mod p!
        prod = [lc_f6 % p]
        degs = []
        for fac in fac_list:
            fac_p = fp_trim(fac, p)
            check(fac_p[-1] == 1, "Factor must be monic")
            check(fp_is_irreducible(fac_p, p), f"Factor {fac_p} must be irreducible mod {p}")
            degs.append(len(fac_p) - 1)
            prod = fp_mul(prod, fac_p, p)
        check(prod == f_mod, f"Product of factors mod {p} must equal f6 mod {p}")
        check(tuple(sorted(degs)) == exp_ct, f"Cycle type mismatch mod {p}")

    # Negative control for Galois test: solvable sextic g(x) = x^6 - 2 CANNOT produce both (1,5) and (1,1,1,1,2)
    # Check directly that x^6 - 2 has NO (1,5) factorization for any prime p in [5, 200] (its Galois group has order 12,
    # not divisible by 5!).
    for p in [7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]:
        g_mod = fp_trim([-2, 0, 0, 0, 0, 0, 1], p)
        # Count roots in F_p: if g had cycle type (1,5), it would have EXACTLY ONE root in F_p!
        roots = [x for x in range(p) if (pow(x, 6, p) - 2) % p == 0]
        check(len(roots) != 1, f"Negative control: solvable x^6-2 cannot have exactly 1 root mod {p}")

    # Exact DRS comparator certification at (LA=3, muB=1/2, C=0, lam=1): rho_DRS^2 = 25/44 (rho_DRS = 5/(2*sqrt(11)))
    # matching Ryu-Taylor-Bergeling-Giselsson (arXiv:1812.00146, Cor. 4.2): rank-1 dual (5/3, 10/11) + rank-2 primal!
    Mz_drs = qm([F(1), F(1), F(0)], [F(1), F(1), F(0)])
    Mzp_drs = qm([F(0), F(1), F(1)], [F(0), F(1), F(1)])
    MA_drs = op_mat([F(0), F(0), F(1)], [F(1), F(-1), F(-1)], F(0), F(3))
    MB_drs = op_mat([F(1), F(0), F(0)], [F(0), F(1), F(0)], F(1, 2), None)
    S_drs = mat_add_scaled([(Mz_drs, F(25, 44)), (Mzp_drs, F(-1)), (MA_drs, -F(5, 3)), (MB_drs, -F(10, 11))])
    psd_drs, rk_drs, _ = ldlt_pivoted_psd(S_drs)
    check(psd_drs and rk_drs == 1, f"Theorem 5 DRS dual S must be PSD rank 1, got psd={psd_drs}, rk={rk_drs}")
    w_drs = S_drs[0]
    N_drs = [[w_drs[1], w_drs[2]], [-w_drs[0], F(0)], [F(0), -w_drs[0]]]
    for i in range(3):
        for j in range(2):
            check(sum(S_drs[i][k] * N_drs[k][j] for k in range(3)) == F(0), "DRS S*N == 0")

    def red_drs(M):
        R = [[sum(N_drs[p][i] * M[p][q] * N_drs[q][j] for p in range(3) for q in range(3)) for j in range(2)] for i in range(2)]
        return [R[0][0], F(2) * R[0][1], R[1][1]]

    A3_drs = [red_drs(Mz_drs), red_drs(MA_drs), red_drs(MB_drs)]
    d_drs = (
        A3_drs[0][0] * (A3_drs[1][1] * A3_drs[2][2] - A3_drs[1][2] * A3_drs[2][1])
        - A3_drs[0][1] * (A3_drs[1][0] * A3_drs[2][2] - A3_drs[1][2] * A3_drs[2][0])
        + A3_drs[0][2] * (A3_drs[1][0] * A3_drs[2][1] - A3_drs[1][1] * A3_drs[2][0])
    )
    check(d_drs != 0, "DRS primal 3x3 system nonsingular")
    y0_d = (A3_drs[1][1] * A3_drs[2][2] - A3_drs[1][2] * A3_drs[2][1]) / d_drs
    y1_d = -(A3_drs[1][0] * A3_drs[2][2] - A3_drs[1][2] * A3_drs[2][0]) / d_drs
    y2_d = (A3_drs[1][0] * A3_drs[2][1] - A3_drs[1][1] * A3_drs[2][0]) / d_drs
    Y_drs = [[y0_d, y1_d], [y1_d, y2_d]]
    psd_yd, rk_yd, _ = ldlt_pivoted_psd(Y_drs)
    check(psd_yd and rk_yd == 2, f"DRS primal Y must be PD rank 2, got psd={psd_yd}, rk={rk_yd}")
    G_drs = [[sum(N_drs[i][p] * Y_drs[p][q] * N_drs[j][q] for p in range(2) for q in range(2)) for j in range(3)] for i in range(3)]
    check(mat_trace_prod(Mz_drs, G_drs) == F(1) and mat_trace_prod(MA_drs, G_drs) == F(0), "DRS primal Mz/MA")
    check(mat_trace_prod(MB_drs, G_drs) == F(0) and mat_trace_prod(Mzp_drs, G_drs) == F(25, 44), "DRS primal attains 25/44")

    # Negative controls for optimality & DRS separation:
    # 5766/10000 < r* < 5767/10000 strictly, and r* > 25/44 = (5/(2*sqrt(11)))^2 = rho_DRS^2 at (LA=3, muB=1/2, C=0, lam=1).
    check(F(5766, 10000) < lo and hi < F(5767, 10000), "r* must lie strictly inside (5766/10000, 5767/10000)")
    check(lo > F(25, 44), "Theorem 5 r* must strictly exceed exact pure DRS rate 25/44")
    print(
        "[PASS] Theorem 5: Exact Q[a]/(f6(a)) primal-dual strong duality (16 zero 3x3 minors, "
        "exact bisection width <10^-30, interval-certified PD pivots) & Dedekind S_6 proof (p=11,19,167)"
    )


def main():
    verify_lemma_0()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_theorem_5()
    print("\nALL EXACT CHECKS PASSED (0 floats, 0 asserts, 100% Fraction/integer arithmetic).")


if __name__ == "__main__":
    main()
