#!/usr/bin/env python3
"""
Exact zero-float rational verifier for:
  Resolution of Ge-Jain-Kakade-Kidambi-Nagaraj-Netrapalli (COLT 2019):
  "Open Problem: Do Good Algorithms Necessarily Query Bad Points?"

Uses ONLY Python stdlib exact integers and fractions.Fraction.
Performs exact finite-instance arithmetic checks, symbolic integer polynomial
certificates, and exact companion/Lyapunov Gramian checks (never claiming
machine certification of infinite-dimensional analytic steps).
Includes AST self-audit (zero floats/complex/float-modules) and
zero-exemption host-path hygiene scan across all deliverables.
"""

import ast
import json
from fractions import Fraction
from pathlib import Path


# ---------------------------------------------------------------------------
# 0. Self-Audit & Host-Path Hygiene Scan
# ---------------------------------------------------------------------------

FORBIDDEN_MODULES = {
    "math", "cmath", "numpy", "scipy", "torch", "mpmath",
    "decimal", "statistics", "random", "sympy", "jax", "tensorflow",
}
FORBIDDEN_CALLS = {"float", "complex"}


def audit_self_ast(script_path: Path) -> None:
    source = script_path.read_text(encoding="latin-1" if str(script_path).endswith(".pdf") else "utf-8")
    tree = ast.parse(source, filename=str(script_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(f"Forbidden float/complex literal at line {node.lineno}: {node.value!r}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    raise AssertionError(f"Forbidden module import at line {node.lineno}: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_MODULES:
                raise AssertionError(f"Forbidden module import at line {node.lineno}: {node.module}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise AssertionError(f"Forbidden call at line {node.lineno}: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                raise AssertionError(f"Forbidden attribute call at line {node.lineno}: {node.func.attr}")


def audit_hygiene(directory: Path) -> None:
    sl = chr(47)
    bs = chr(92)
    forbidden_tokens = [
        sl + "Users" + sl,
        sl + "home" + sl,
        "C:" + bs + "Users",
        "Co-" + "Authored-By",
        "clau" + "de",
        "Clau" + "de",
        "anthro" + "pic",
        "Anthro" + "pic",
    ]
    for fname in ("proof.pdf", "verify.py", "prior-art.json"):
        fpath = directory / fname
        assert fpath.exists(), f"Missing deliverable: {fname}"
        text = fpath.read_text(encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8")
        for tok in forbidden_tokens:
            if tok in text:
                raise AssertionError(f"Hygiene violation: forbidden token detected in {fname}")
    # Validate prior-art.json structure
    pa = json.loads((directory / "prior-art.json").read_text(encoding="utf-8"))
    for key in ("problem_id", "target_problem", "verdict", "angles_completed", "evidence", "recall_caveat"):
        assert key in pa, f"prior-art.json missing required key: {key}"
    assert set(pa["angles_completed"]) == {"A", "B", "C", "D", "E"}


# ---------------------------------------------------------------------------
# Exact Rational Linear Algebra Helpers (Pure Fraction)
# ---------------------------------------------------------------------------

def F(p: int, q: int = 1) -> Fraction:
    return Fraction(p, q)


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    return [[sum((A[i][r] * B[r][j] for r in range(k)), F(0)) for j in range(m)] for i in range(n)]


def mat_vec(A, v):
    return [sum((A[i][j] * v[j] for j in range(len(v))), F(0)) for i in range(len(A))]


def mat_add(A, B, scale_b=F(1)):
    return [[A[i][j] + scale_b * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(A, c):
    return [[c * x for x in row] for row in A]


def mat_transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def eye(n: int):
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def invert_unit_lower(L):
    """Exact inverse of an n x n unit lower-triangular Fraction matrix."""
    n = len(L)
    inv = eye(n)
    for i in range(n):
        assert L[i][i] == F(1)
        for j in range(i):
            s = sum((L[i][k] * inv[k][j] for k in range(j, i)), F(0))
            inv[i][j] = -s
    return inv


def solve_linear_exact(M, rhs):
    """Exact Gaussian elimination over Fraction for nonsingular square M."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(M)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != F(0))
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != F(0):
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(n + 1)]
    return [aug[i][n] for i in range(n)]


def det_exact(M) -> Fraction:
    """Exact determinant via Fraction row reduction."""
    n = len(M)
    A = [row[:] for row in M]
    sign = F(1)
    det = F(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != F(0):
                piv = r
                break
        if piv is None:
            return F(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            sign = -sign
        pv = A[col][col]
        det *= pv
        for r in range(col + 1, n):
            if A[r][col] != F(0):
                fac = A[r][col] / pv
                for c in range(col, n):
                    A[r][c] -= fac * A[col][c]
    return sign * det


def is_pd_sylvester(M) -> bool:
    """Exact Sylvester leading-principal-minor positive-definiteness check."""
    n = len(M)
    for i in range(n):
        for j in range(n):
            assert M[i][j] == M[j][i], "Matrix is not symmetric"
    for k in range(1, n + 1):
        sub = [[M[i][j] for j in range(k)] for i in range(k)]
        if det_exact(sub) <= F(0):
            return False
    return True


def is_psd_2x2(M) -> bool:
    assert M[0][1] == M[1][0], "2x2 matrix not symmetric"
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return M[0][0] >= F(0) and M[1][1] >= F(0) and det >= F(0)


def is_pd_2x2(M) -> bool:
    assert M[0][1] == M[1][0], "2x2 matrix not symmetric"
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return M[0][0] > F(0) and det > F(0)


def poly_mul_list(p, q):
    res = [F(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            res[i + j] += a * b
    return res


def poly_pow_list(base, k: int):
    res = [F(1)]
    for _ in range(k):
        res = poly_mul_list(res, base)
    return res


# ---------------------------------------------------------------------------
# 1. Check Lemma 1.1 & Lemma 1.2 (Finite-T Resolvent, Hilbert Transfer,
#    Tail Block, Rank-1 Streaming LS Martingale Transfer & A(3)/A(2) Iso)
# ---------------------------------------------------------------------------

def verify_lemma_1_1_and_1_2() -> None:
    T = 10
    A_sgd = [[F(-1, j + 1) if j < t else F(0) for j in range(T)] for t in range(T)]
    A_pa = [[F(-(t - j), 2 * (t + 1)) if j < t else F(0) for j in range(T)] for t in range(T)]
    s_val, t0 = F(2), 5
    c0 = s_val * s_val + F(1, 2) * s_val
    c1 = -s_val * s_val + F(3, 2) * s_val
    A_2s = [
        [-(c0 / F(j + 1 + t0)) - (c1 * F(j + 1 + t0)) / F((t + 1 + t0) ** 2) if j < t else F(0) for j in range(T)]
        for t in range(T)
    ]
    A_arb = [
        [F((-1) ** (t + j) * (t - j + 1), (t + 2) * (j + 3)) if j < t else F(0) for j in range(T)]
        for t in range(T)
    ]

    L_val = F(3, 2)
    mu_val = F(1, 4)
    kappa = L_val / mu_val  # 6
    I_T = eye(T)
    ones = [F(1)] * T

    for name, A in [("SGD", A_sgd), ("PrimalAvg", A_pa), ("TwoState", A_2s), ("Arbitrary", A_arb)]:
        XL = invert_unit_lower(mat_add(I_T, A, -L_val))
        Xmu = invert_unit_lower(mat_add(I_T, A, -mu_val))
        RL = mat_add(XL, I_T, F(-1))
        Rmu = mat_add(Xmu, I_T, F(-1))

        # Hilbert resolvent identity: RL - kappa * Rmu == (kappa - 1) * RL * Rmu == (kappa - 1) * Rmu * RL
        lhs = mat_add(RL, Rmu, -kappa)
        rhs1 = mat_scale(mat_mul(RL, Rmu), kappa - F(1))
        rhs2 = mat_scale(mat_mul(Rmu, RL), kappa - F(1))
        assert lhs == rhs1 == rhs2, f"Hilbert transfer failed for {name}"

        # Inverse form: Rmu == (1/kappa) * RL * (I + (1 - 1/kappa) RL)^{-1}
        inv_factor = invert_unit_lower(mat_add(I_T, RL, F(1) - F(1) / kappa))
        Rmu_from_RL = mat_scale(mat_mul(RL, inv_factor), F(1) / kappa)
        assert Rmu_from_RL == Rmu, f"Inverse resolvent form failed for {name}"

        # Tail block identity for T2 = 4
        T2 = 4
        B = [[A[i][j] for j in range(T2, T)] for i in range(T2, T)]
        XB_L = invert_unit_lower(mat_add(eye(T - T2), B, -L_val))
        XL_tail = [[XL[i][j] for j in range(T2, T)] for i in range(T2, T)]
        assert XB_L == XL_tail, f"Tail block identity failed for {name}"

        # Direct linear-response simulation for Lemma 1.1(1)-(3)
        w_star = F(7, 3)
        sigma2 = F(5, 2)
        for h in (L_val, mu_val):
            Xh = invert_unit_lower(mat_add(I_T, A, -h))
            Rh = mat_add(Xh, I_T, F(-1))
            b_vec = mat_vec(Xh, ones)
            e_bias = []
            for t in range(T):
                wt = sum((A[t][j] * h * e_bias[j] for j in range(t)), F(0))
                e_bias.append(wt - w_star)
            for t in range(T):
                assert e_bias[t] == -b_vec[t] * w_star
            imp_e = []
            for k in range(T):
                e_imp = []
                for t in range(T):
                    wt = sum((A[t][j] * (h * e_imp[j] + (F(1) if j == k else F(0))) for j in range(t)), F(0))
                    e_imp.append(wt)
                for t in range(T):
                    assert h * e_imp[t] == Rh[t][k]
                imp_e.append(e_imp)
            # Independent check of Lemma 1.1(2)-(3) variance identities from raw impulse simulation (without Rh):
            for t in range(T):
                Vt = sum((Rh[t][j] * Rh[t][j] for j in range(t)), F(0))
                sim_var_A3 = F(1, 2) * h * sum(((imp_e[k][t] ** 2) * (sigma2 * h) for k in range(t)), F(0))
                sim_var_A2 = (h * h) * sum(((imp_e[k][t] ** 2) * sigma2 for k in range(t)), F(0))
                assert sim_var_A3 == F(1, 2) * sigma2 * Vt
                assert sim_var_A2 == sigma2 * Vt
                assert F(2) * sim_var_A3 == sim_var_A2

        # Exact Rademacher trajectory enumeration (2^6 = 64 paths) independently verifying Lemma 1.1(2)-(3)
        # and the exact Assumption (3) / Assumption (2) bias+variance isomorphism under w*_{A3} = sqrt(h) * w*_{A2}:
        T_enum = 6
        I_enum = eye(T_enum)
        A_enum = [[A[i][j] for j in range(T_enum)] for i in range(T_enum)]
        ones_enum = [F(1)] * T_enum
        sigma_rad = F(3, 2)
        sigma2_rad = sigma_rad * sigma_rad
        w_star_A2 = F(7, 3)
        for sqrt_h in (F(2), F(1, 2)):
            h_rad = sqrt_h * sqrt_h
            w_star_A3 = sqrt_h * w_star_A2
            Xh_e = invert_unit_lower(mat_add(I_enum, A_enum, -h_rad))
            Rh_e = mat_add(Xh_e, I_enum, F(-1))
            b_e = mat_vec(Xh_e, ones_enum)
            sum_risk_A3 = [F(0)] * T_enum
            sum_grad_A2 = [F(0)] * T_enum
            n_paths = 1 << T_enum
            for mask in range(n_paths):
                signs = [F(1) if ((mask >> j) & 1) else F(-1) for j in range(T_enum)]
                # Raw A3 trajectory with zeta_j = +- sigma * sqrt(h)
                e_A3 = []
                for t in range(T_enum):
                    wt = sum((A_enum[t][j] * (h_rad * e_A3[j] + signs[j] * sigma_rad * sqrt_h) for j in range(t)), F(0))
                    e_A3.append(wt - w_star_A3)
                    sum_risk_A3[t] += F(1, 2) * h_rad * (e_A3[t] ** 2)
                # Raw A2 trajectory with zeta_j = +- sigma
                e_A2 = []
                for t in range(T_enum):
                    wt = sum((A_enum[t][j] * (h_rad * e_A2[j] + signs[j] * sigma_rad) for j in range(t)), F(0))
                    e_A2.append(wt - w_star_A2)
                    sum_grad_A2[t] += (h_rad * e_A2[t]) ** 2
            for t in range(T_enum):
                Vt_e = sum((Rh_e[t][j] * Rh_e[t][j] for j in range(t)), F(0))
                emp_risk_A3 = sum_risk_A3[t] / F(n_paths)
                emp_grad_A2 = sum_grad_A2[t] / F(n_paths)
                assert emp_risk_A3 == F(1, 2) * h_rad * (w_star_A3 ** 2) * (b_e[t] ** 2) + F(1, 2) * sigma2_rad * Vt_e
                assert emp_grad_A2 == (h_rad ** 2) * (w_star_A2 ** 2) * (b_e[t] ** 2) + sigma2_rad * Vt_e
                assert F(2) * emp_risk_A3 == emp_grad_A2

    # Lemma 1.2: Rank-1 streaming least-squares realization moment & martingale variance transfer check
    # H = diag(L, L, mu, mu), d = 4, a_t = sqrt(d * h_{i_t}) e_{i_t}, i_t ~ Unif([d])
    hs = [L_val, L_val, mu_val, mu_val]
    d = len(hs)
    sigma2 = F(5, 2)
    e_vec = [F(3, 5), F(-2, 7), F(1, 3), F(4, 9)]  # arbitrary error w_t - w*
    # Exact expectation over i_t ~ Unif([d]):
    # (a_t a_t^T)_{k,l} = d * h_i if k == l == i else 0
    E_aaT = [[F(0)] * d for _ in range(d)]
    E_norm2_aaT = [[F(0)] * d for _ in range(d)]
    E_mult_cov = [[F(0)] * d for _ in range(d)]
    for i in range(d):
        # Matrix M_i = a_i a_i^T - H (diagonal)
        diag_Mi = [(F(d) * hs[i] - hs[k]) if k == i else (-hs[k]) for k in range(d)]
        E_aaT[i][i] += (F(d) * hs[i]) / F(d)
        E_norm2_aaT[i][i] += ((F(d) * hs[i]) ** 2) / F(d)
        v_i = [diag_Mi[k] * e_vec[k] for k in range(d)]
        for r in range(d):
            for c in range(d):
                E_mult_cov[r][c] += (v_i[r] * v_i[c]) / F(d)
    for k in range(d):
        assert E_aaT[k][k] == hs[k]
        assert E_norm2_aaT[k][k] == F(d) * (hs[k] ** 2) <= (F(d) * L_val) * hs[k]
        # Conditional innovation variance exceeds sigma^2 * h_k:
        assert E_mult_cov[k][k] + sigma2 * hs[k] >= sigma2 * hs[k]
    # Check E_mult_cov is symmetric PSD via exact quadratic form on basis & random rational probes
    for u in ([F(1), F(0), F(0), F(0)], [F(1), F(-1), F(2), F(-3)], [F(2), F(5), F(-1), F(4)]):
        qf = sum(u[r] * E_mult_cov[r][c] * u[c] for r in range(d) for c in range(d))
        assert qf >= F(0)

    print("[PASS] Check 1: Lemma 1.1 & 1.2 finite-T resolvent, Hilbert transfer, tail block, rank-1 streaming LS moments, and A(3)/A(2) isomorphism")


# ---------------------------------------------------------------------------
# 2. Check Theorem 1 (Schedule-Free beta < 1, beta = 1 Discrete Contraction &
#    Covariance Residual, and Cutkosky Alg. 2 Cor. 4 & Cor. 5 Lyapunov Gramians)
# ---------------------------------------------------------------------------

def verify_theorem_1() -> None:
    # Part 1(a): Schedule-Free with constant gamma and beta in [0, 1)
    # (i) Decoupled (e_t^x, e_t^y) algebraic identity (Eq. 2.0) across all regimes
    for beta in (F(0), F(1, 3), F(1, 2), F(9, 10)):
        for gamma, h in [(F(1, 2), F(1)), (F(3, 2), F(1)), (F(3), F(1)), (F(5), F(1))]:
            lam = F(1) - gamma * h * (F(1) - beta)
            for t in (1, 5, 20):
                c = F(1, t + 1)
                a21 = -gamma * h * beta
                a22 = lam
                b2 = -gamma
                a11 = (F(1) - c) + c * a21
                a12 = c * a22
                b1 = c * b2
                ex, z_v, zeta_v = F(7, 5), F(-3, 4), F(11, 7)
                ey = (F(1) - beta) * z_v + beta * ex
                ex_next = a11 * ex + a12 * z_v + b1 * zeta_v
                z_next = a21 * ex + a22 * z_v + b2 * zeta_v
                ey_next = (F(1) - beta) * z_next + beta * ex_next
                kt = F(1) / ((F(1) - beta) * F(t + 1))
                assert ex_next == (F(1) - kt) * ex + lam * kt * ey - (gamma / F(t + 1)) * zeta_v
                assert ey_next == -beta * kt * ex + lam * (F(1) + beta * kt) * ey - gamma * (F(1) - beta + beta / F(t + 1)) * zeta_v

    # (ii) Unconditional lower bound & strict stability upper bound on 0 < gamma h (1 - beta) < 2
    #      (testing both gamma h (1 - beta) < 1 and gamma h (1 - beta) in (1, 2))
    for beta, gamma in [(F(0), F(1, 4)), (F(1, 2), F(1, 2)), (F(1, 2), F(3)), (F(9, 10), F(1, 2))]:
        h = F(1)
        sigma2 = F(1)
        lam = F(1) - gamma * h * (F(1) - beta)
        assert F(0) < gamma * h * (F(1) - beta) < F(2)
        abs_lam = abs(lam)
        rho = (F(1) + abs_lam) / F(2)
        q0 = gamma * gamma * sigma2 * h
        xx, xz, zz = F(0), F(0), F(0)
        # Find t_* satisfying all three stability induction conditions from Theorem 1(1)
        t_star = 1
        while True:
            kt = F(1) / ((F(1) - beta) * F(t_star + 1))
            if kt <= F(1, 2) and abs_lam * (F(1) + beta * kt) <= rho and ((beta * kt) ** 2) <= F(1, 2) * ((F(1) - rho) ** 2):
                break
            t_star += 1
        M_bound = None
        if t_star == 1:
            M_bound = max(
                xx,
                F(0),
                (q0 * (F(1) - beta)) / ((F(1) - lam * lam) * F(t_star + 1)),
                (F(2) * q0) / (F(1) - rho),
            )
        checked_M = 0
        for t in range(1, max(30, t_star + 20)):
            c = F(1, t + 1)
            a21 = -gamma * h * beta
            a22 = lam
            b2 = -gamma
            a11 = (F(1) - c) + c * a21
            a12 = c * a22
            b1 = c * b2
            nxx = a11 * a11 * xx + F(2) * a11 * a12 * xz + a12 * a12 * zz + b1 * b1 * sigma2 * h
            nxz = a11 * a21 * xx + (a11 * a22 + a12 * a21) * xz + a12 * a22 * zz + b1 * b2 * sigma2 * h
            nzz = a21 * a21 * xx + F(2) * a21 * a22 * xz + a22 * a22 * zz + b2 * b2 * sigma2 * h
            xx, xz, zz = nxx, nxz, nzz
            yy = ((F(1) - beta) ** 2) * zz + F(2) * beta * (F(1) - beta) * xz + (beta ** 2) * xx
            risk_y = F(1, 2) * h * yy
            lb = F(1, 2) * ((F(1) - beta + beta / F(t + 1)) ** 2) * (gamma ** 2) * (h ** 2) * sigma2
            assert risk_y >= lb >= F(1, 2) * ((F(1) - beta) ** 2) * (gamma ** 2) * (h ** 2) * sigma2
            if t + 1 == t_star:
                M_bound = max(
                    xx,
                    yy,
                    (q0 * (F(1) - beta)) / ((F(1) - lam * lam) * F(t_star + 1)),
                    (F(2) * q0) / (F(1) - rho),
                )
            if M_bound is not None and t + 1 >= t_star:
                assert xx <= M_bound and yy <= M_bound
                checked_M += 1
        assert checked_M >= 20

    # (iii) Exact boundary counterexample regression at gamma h (1 - beta) = 2:
    #       beta = 1/2, gamma = 4, h = 1, sigma = 1, zero init, for t = 2..30 over Fraction
    beta_b, gamma_b, h_b, sigma2_b = F(1, 2), F(4), F(1), F(1)
    assert gamma_b * h_b * (F(1) - beta_b) == F(2)
    xx_b, xz_b, zz_b = F(0), F(0), F(0)
    cx_b, cz_b = F(0), F(0)
    v_seq = {1: F(0)}
    for t in range(1, 30):
        c = F(1, t + 1)
        a21 = -gamma_b * h_b * beta_b
        a22 = F(1) - gamma_b * h_b * (F(1) - beta_b)  # -1
        b2 = -gamma_b
        a11 = (F(1) - c) + c * a21
        a12 = c * a22
        b1 = c * b2
        nxx = a11 * a11 * xx_b + F(2) * a11 * a12 * xz_b + a12 * a12 * zz_b + b1 * b1 * sigma2_b * h_b
        nxz = a11 * a21 * xx_b + (a11 * a22 + a12 * a21) * xz_b + a12 * a22 * zz_b + b1 * b2 * sigma2_b * h_b
        nzz = a21 * a21 * xx_b + F(2) * a21 * a22 * xz_b + a22 * a22 * zz_b + b2 * b2 * sigma2_b * h_b
        xx_b, xz_b, zz_b = nxx, nxz, nzz
        if t == 1:
            cx_b, cz_b = b1, b2
        else:
            cx_b, cz_b = a11 * cx_b + a12 * cz_b, a21 * cx_b + a22 * cz_b
        tt = t + 1  # ranges from 2 to 30
        cy_b = (F(1) - beta_b) * cz_b + beta_b * cx_b
        vt = (F(-1) ** (tt + 1)) * F(tt) * cx_b
        v_seq[tt] = vt
        if tt in (2, 3):
            assert vt == F(4)
        else:
            assert vt == (F(2, tt - 1) * v_seq[tt - 1] + v_seq[tt - 2])
        assert vt >= F(4, 3) * F(tt)
        assert abs(cy_b) == F(1, 2) * (v_seq[tt] + v_seq[tt - 1]) + v_seq[tt] / F(2 * tt)
        assert abs(cy_b) >= F(4, 3) * F(tt) >= F(2, 3) * F(tt)
        yy_b = ((F(1) - beta_b) ** 2) * zz_b + F(2) * beta_b * (F(1) - beta_b) * xz_b + (beta_b ** 2) * xx_b
        risk_y_b = F(1, 2) * h_b * yy_b
        assert risk_y_b >= F(1, 2) * (cy_b ** 2) >= F(2, 9) * F(tt * tt)

    # (iv) Supercritical exponential divergence check at gamma h (1 - beta) > 2 (beta = 1/2, gamma = 6, h = 1 => lam = -2)
    beta_s, gamma_s, h_s = F(1, 2), F(6), F(1)
    lam_s = F(1) - gamma_s * h_s * (F(1) - beta_s)  # -2
    assert abs(lam_s) > F(1)
    k_s = 1  # kappa_1 = 1 / ((1/2) * 2) = 1 <= 1
    cx_s = -gamma_s / F(k_s + 1)
    cy_s = -gamma_s * (F(1) - beta_s + beta_s / F(k_s + 1))
    assert abs(cx_s) <= abs(cy_s)
    for t in range(k_s + 1, 20):
        kt = F(1) / ((F(1) - beta_s) * F(t + 1))
        cx_s, cy_s = (F(1) - kt) * cx_s + lam_s * kt * cy_s, -beta_s * kt * cx_s + lam_s * (F(1) + beta_s * kt) * cy_s
        assert abs(cx_s) <= abs(cy_s)
        assert abs(cy_s) >= gamma_s * (F(1) - beta_s) * (abs(lam_s) ** (t - k_s))

    # Part 1(b-i): Non-tautological 2x2 matrix covariance evolution checking energy conservation law
    for gamma, h, sigma2 in [(F(1, 2), F(1), F(1)), (F(1), F(1), F(3, 2)), (F(1, 3), F(3, 4), F(2))]:
        Sig = [[F(0), F(0)], [F(0), F(0)]]  # covariance of (w_t, z_t)
        sum_W = F(0)
        sum_diff = F(0)
        for t in range(1, 50):
            W, C, Z = Sig[0][0], Sig[0][1], Sig[1][1]
            # Exact 2x2 transition for (w_{t+1}, z_{t+1}) from (w_t, z_t)
            G_t = [
                [F(t, t + 1) - (gamma * h) / F(t + 1), F(1, t + 1)],
                [-gamma * h, F(1)],
            ]
            b_t = [-gamma / F(t + 1), -gamma]
            bbT = [[b_t[i] * b_t[j] for j in range(2)] for i in range(2)]
            Sig_next = mat_add(mat_mul(mat_mul(G_t, Sig), mat_transpose(G_t)), bbT, sigma2 * h)
            W_next, C_next, Z_next = Sig_next[0][0], Sig_next[0][1], Sig_next[1][1]
            # Non-tautological check of identity (ii) from independent 2x2 matrix update:
            assert Z_next == F(t + 1) * C_next - F(t) * C + gamma * h * F(t) * W
            # Exact E[(w_{t+1} - w_t)^2] from w_{t+1} - w_t = (z_{t+1} - w_t)/(t+1):
            # Compute via row difference of G_t - I and b_t:
            dw_row = [G_t[0][0] - F(1), G_t[0][1]]
            diff_sq_next = (
                dw_row[0] * dw_row[0] * W
                + F(2) * dw_row[0] * dw_row[1] * C
                + dw_row[1] * dw_row[1] * Z
                + b_t[0] * b_t[0] * sigma2 * h
            )
            assert F(2) * C_next == F(t + 1) * W_next - F(t) * W + W_next + F(t) * diff_sq_next
            sum_W += W
            lhs_energy = Z_next + gamma * h * F(t) * W + gamma * h * (F(1) - gamma * h) * sum_W + gamma * h * sum_diff
            assert lhs_energy == (gamma ** 2) * h * sigma2 * F(t)
            sum_diff += F(t) * diff_sq_next
            Sig = Sig_next

    # Part 1(b-ii): Exact rational 2x2 discrete leading-order contraction & covariance residual check (Theorem 1(2))
    # For arbitrary rational r = sqrt(p) > 0 (covering both p <= 1 and p > 1!), gamma > 0, sigma2 > 0:
    I2 = eye(2)
    for r, gamma, sigma2 in [
        (F(1, 2), F(1, 2), F(1)),
        (F(1), F(1), F(3, 2)),
        (F(3, 2), F(3, 4), F(2)),
        (F(2), F(2), F(5)),
    ]:
        p = r * r
        c = -(F(2) * p + F(1)) / (F(8) * r)
        S = [[F(0), c], [c, F(0)]]
        A1 = [[F(0), r], [-r, F(0)]]
        A2 = [[-(F(1) + p), F(0)], [F(0), F(-1, 2)]]
        # Transformed At_t = I + eps At1 + eps^2 At2 + O(eps^3)
        At1 = A1
        At2 = mat_add(A2, mat_add(mat_mul(S, A1), mat_mul(A1, S), F(-1)))
        assert At2 == [[-(F(3, 4) + p / F(2)), F(0)], [F(0), -(F(3, 4) + p / F(2))]]
        # Squared contraction At_t At_t^T = I + 0*eps + (-3/2) I * eps^2 + O(eps^3)
        G1 = mat_add(At1, mat_transpose(At1))
        G2 = mat_add(mat_mul(At1, mat_transpose(At1)), mat_add(At2, mat_transpose(At2)))
        assert G1 == [[F(0), F(0)], [F(0), F(0)]]
        assert G2 == [[F(-3, 2), F(0)], [F(0), F(-3, 2)]]
        # Reference covariance Sigma*_t = Sig0 + eps * Sig1 and noise Q_t = eps^2 Q2 + O(eps^3)
        Sig0 = mat_scale(I2, (gamma * sigma2) / F(3))
        Sig1 = [[F(0), (gamma * sigma2) / (F(4) * r)], [(gamma * sigma2) / (F(4) * r), F(0)]]
        Q2 = [[F(0), F(0)], [F(0), gamma * sigma2]]
        # Exact residual vanishings at orders eps^1 and eps^2 (so full residual is O(t^{-3/2})):
        res1 = mat_add(mat_mul(At1, Sig0), mat_mul(Sig0, mat_transpose(At1)))
        assert res1 == [[F(0), F(0)], [F(0), F(0)]]
        term_sig0 = mat_add(
            mat_add(mat_mul(At2, Sig0), mat_mul(Sig0, mat_transpose(At2))),
            mat_mul(mat_mul(At1, Sig0), mat_transpose(At1)),
        )
        term_sig1 = mat_add(mat_mul(At1, Sig1), mat_mul(Sig1, mat_transpose(At1)))
        res2 = mat_add(mat_add(term_sig0, term_sig1), Q2)
        assert res2 == [[F(0), F(0)], [F(0), F(0)]]
        # Resulting risk limit (h/2) * Sig0_{11} == gamma * h * sigma2 / 6 (where h = p / gamma):
        h_val = p / gamma
        assert F(1, 2) * h_val * Sig0[0][0] == (gamma * h_val * sigma2) / F(6)

    # Part 1(c): Cutkosky Algorithm 2 (unrestricted FTL) — BOTH Corollary 4 (unit weights) & Corollary 5 (linear weights)
    mu_val = F(3, 5)
    sigma2 = F(7, 4)
    for kappa in (F(1), F(2), F(4), F(16), F(64)):
        L_val = kappa * mu_val
        # (3a) Unit weights (alpha_t = 1, S_t = t): J = [[-1, 1], [1-kappa, -1]], M = J + (1/2) I
        J1 = [[F(-1), F(1)], [F(1) - kappa, F(-1)]]
        M1 = mat_add(J1, I2, F(1, 2))
        assert -(M1[0][0] + M1[1][1]) == F(1) > F(0)
        assert det_exact(M1) == kappa - F(3, 4) >= F(1, 4) > F(0)
        Q1 = [[F(0), F(0)], [F(0), (kappa * sigma2) / mu_val]]
        # Explicit closed-form Lyapunov solution Sigma_inf:
        Sig1_inf = mat_scale(
            [[F(1), F(1, 2)], [F(1, 2), kappa - F(1, 2)]],
            (kappa * sigma2) / (F(2) * mu_val * (kappa - F(3, 4))),
        )
        assert is_pd_2x2(Sig1_inf)
        lyap1 = mat_add(mat_mul(M1, Sig1_inf), mat_mul(Sig1_inf, mat_transpose(M1)))
        assert mat_add(lyap1, Q1) == [[F(0), F(0)], [F(0), F(0)]]
        # Check exact normalized excess risk limit (L/2) * Sig1_inf[0][0] / sigma^2 == kappa^2 / (4 kappa - 3)
        risk_lim_1 = (F(1, 2) * L_val * Sig1_inf[0][0]) / sigma2
        assert risk_lim_1 == (kappa * kappa) / (F(4) * kappa - F(3))
        # Verify discrete transition matrix matches I + (1/t) J1 + O(t^{-2}) at finite t
        for t in (5, 20):
            G1_t = mat_mul(
                [[F(1) - F(1, t + 1), F(1, t + 1)], [F(0), F(1)]],
                [[F(1), F(0)], [(F(1) - kappa) / F(t), F(1) - F(1, t)]],
            )
            diff1 = mat_add(G1_t, mat_add(I2, J1, F(1, t)), F(-1))
            # Exact O(t^{-2}) remainder check: G1_t - (I + J1/t) == [[(2-kappa)/(t(t+1)), -2/(t(t+1))], [0, 0]]
            assert diff1[0][0] == (F(2) - kappa) / F(t * (t + 1))
            assert diff1[0][1] == F(-2, t * (t + 1))
            assert diff1[1][0] == F(0) and diff1[1][1] == F(0)

        # (3b) Linear weights (alpha_t = t, S_t = t(t+1)/2): J2 = 2*J1, M2 = J2 + (1/2) I
        J2 = mat_scale(J1, F(2))
        M2 = mat_add(J2, I2, F(1, 2))
        TM2 = -(M2[0][0] + M2[1][1])
        detM2 = det_exact(M2)
        assert TM2 == F(3) > F(0)
        assert detM2 == F(4) * kappa - F(7, 4) >= F(9, 4) > F(0)
        Q2_cut = [[F(0), F(0)], [F(0), (F(4) * kappa * sigma2) / mu_val]]
        # Solve 2x2 Lyapunov M2 Sig2 + Sig2 M2^T = -Q2_cut via Cayley-Hamilton:
        N2 = mat_add(M2, I2, TM2)
        N2e2 = mat_vec(N2, [F(0), F(1)])
        assert N2e2 == [F(2), F(3, 2)]
        Sig2_inf = [
            [
                ((F(4) * kappa * sigma2) / mu_val)
                * ((detM2 if (i == 1 and j == 1) else F(0)) + N2e2[i] * N2e2[j])
                / (F(2) * TM2 * detM2)
                for j in range(2)
            ]
            for i in range(2)
        ]
        assert is_pd_2x2(Sig2_inf)
        lyap2 = mat_add(mat_mul(M2, Sig2_inf), mat_mul(Sig2_inf, mat_transpose(M2)))
        assert mat_add(lyap2, Q2_cut) == [[F(0), F(0)], [F(0), F(0)]]
        risk_lim_2 = (F(1, 2) * L_val * Sig2_inf[0][0]) / sigma2
        assert risk_lim_2 == (F(16) * kappa * kappa) / (F(48) * kappa - F(21))
        # Verify discrete transition matrix matches I + (1/t) J2 + O(t^{-2}) at finite t
        for t in (5, 20):
            a_t = F(2, t + 1)
            a_next = F(2, t + 2)
            G2_t = mat_mul(
                [[F(1) - a_next, a_next], [F(0), F(1)]],
                [[F(1), F(0)], [a_t * (F(1) - kappa), F(1) - a_t]],
            )
            diff2 = mat_add(G2_t, mat_add(I2, J2, F(1, t)), F(-1))
            # Check every entry of t^2 * diff2 is explicitly bounded by 4*(kappa + 2)
            for i in range(2):
                for j in range(2):
                    assert abs(F(t * t) * diff2[i][j]) <= F(4) * (kappa + F(2))

    print("[PASS] Check 2: Theorem 1 arithmetic checks — Schedule-Free (beta < 1 stability, boundary beta=1/2 quadratic divergence t=2..30, supercritical divergence), beta = 1 discrete 2x2 contraction/covariance residual (1/6 law), and Cutkosky Alg. 2 Lyapunov Gramians (Cor. 4 & Cor. 5)")


# ---------------------------------------------------------------------------
# 3. Check Theorem 2 (Finite-Matrix Probe Checks, Constants & Log-Bracket Checks)
# ---------------------------------------------------------------------------

def rational_log_bounds(x: Fraction, terms: int = 30):
    """
    Strict exact rational lower and upper bounds on ln(x) for rational x >= 1.
    Uses range reduction x = 2^k * y with y in [1, 2), and positive series
    ln(y) = 2 * sum_{m=0}^{infty} u^{2m+1} / (2m+1) where u = (y-1)/(y+1) in [0, 1/3).
    """
    assert x >= F(1)
    k = 0
    y = x
    while y >= F(2):
        y = y / F(2)
        k += 1

    def ln_y_bounds(z: Fraction, n_terms: int):
        u = (z - F(1)) / (z + F(1))
        u2 = u * u
        lo = F(0)
        pow_u = u
        for m in range(n_terms):
            lo += (F(2) * pow_u) / F(2 * m + 1)
            pow_u *= u2
        rem_ub = (F(2) * pow_u) / (F(2 * n_terms + 1) * (F(1) - u2))
        return lo, lo + rem_ub

    ln2_lo, ln2_hi = ln_y_bounds(F(2), terms)
    lny_lo, lny_hi = ln_y_bounds(y, terms)
    return F(k) * ln2_lo + lny_lo, F(k) * ln2_hi + lny_hi


def verify_theorem_2() -> None:
    # 1. Step 2 finite partial-sum check: sum_{t=j+1}^{N} t^{-(2x+1)} < j^{-2x} / (2x)
    for x in (1, 2, 4):
        for j in (1, 2, 5, 10):
            partial = sum((F(1, t ** (2 * x + 1)) for t in range(j + 1, j + 40)), F(0))
            bound = F(1, 2 * x * (j ** (2 * x)))
            assert partial < bound

    # 2. Step 2 finite-matrix probe checks on three test vectors
    T2 = 8
    N = 18
    tau = F(1)
    x = 8
    B = [[F(0)] * (N - T2) for _ in range(N - T2)]
    for i in range(1, N - T2):
        t = T2 + i
        for j in range(i):
            B[i][j] = F(1, t)
        row_sq = sum((B[i][j] ** 2 for j in range(i)), F(0))
        assert row_sq <= (F(4) * tau) / F(t)
    for u in (
        [F(1)] * (N - T2),
        [F(i + 1) for i in range(N - T2)],
        [F((-1) ** i, i + 1) for i in range(N - T2)],
    ):
        Bu = mat_vec(B, u)
        norm_u_sq = sum((F(1, (T2 + i) ** (2 * x)) * (u[i] ** 2) for i in range(N - T2)), F(0))
        norm_Bu_sq = sum((F(1, (T2 + i) ** (2 * x)) * (Bu[i] ** 2) for i in range(N - T2)), F(0))
        assert norm_Bu_sq <= ((F(2) * tau) / F(x)) * norm_u_sq

    # 3. Step 5 norm ratio constants
    for tau_v in (F(1, 2), F(1), F(3, 2), F(5), F(10)):
        T2_min = int(F(16) * tau_v)
        assert F(1) + (F(16) * tau_v - F(1)) / F(T2_min) <= F(2)
        assert F(64) * tau_v + F(1) <= F(66) * tau_v

    # 4. Eq. (3.1) => Eq. (3.2) rational log-bracket checks
    ln8_lo, ln8_hi = rational_log_bounds(F(8), 25)
    ln33_lo, ln33_hi = rational_log_bounds(F(33), 25)
    assert ln8_hi < ln33_lo

    for kappa_int in (16, 64, 256, 1024, 1000000):
        u_lo, u_hi = rational_log_bounds(F(kappa_int), 25)
        ln66u_lo, ln66u_hi = rational_log_bounds(F(66) * u_lo, 25)
        assert ln66u_lo > F(5)
        tau_ub = u_hi / (F(16) * ln66u_lo)
        assert tau_ub < u_lo
        ln66u_hi_lo, ln66u_hi_hi = rational_log_bounds(F(66) * u_hi, 25)
        lhs_hi = (ln8_hi - ln33_lo) + F(16) * tau_ub * ln66u_hi_hi
        assert lhs_hi < F(2) * u_lo, f"Failed for kappa={kappa_int}"

    print("[PASS] Check 3: Theorem 2 finite-matrix probe checks on three test vectors, constant arithmetic, and rational log-bracket checks for Eq. (3.1) -> (3.2)")


# ---------------------------------------------------------------------------
# 4. Check Theorem 3 (Repaired Harnack 9/32 Constant & Referee Rational Counterexample)
#    and Proposition 3b (2-Eigenvalue Rational Identities & Discrete m-State Realization)
# ---------------------------------------------------------------------------

def verify_theorem_3_and_prop_3b() -> None:
    # 1. Exact Harnack kernel inequality: x/(x^2 + t^2) >= (1/(2x)) * (1/2)/(1/4 + t^2) for all x >= 1/2, t in Q
    for x in (F(1, 2), F(3, 4), F(1), F(5, 2), F(10)):
        for t in (F(0), F(1, 3), F(1), F(7, 2), F(20)):
            lhs = x / (x * x + t * t)
            rhs = (F(1) / (F(2) * x)) * (F(1, 2) / (F(1, 4) + t * t))
            diff = lhs - rhs
            exact_diff = ((F(4) * x * x - F(1)) * t * t) / (F(4) * x * (x * x + t * t) * (F(1, 4) + t * t))
            assert diff == exact_diff >= F(0)

    # 2. Repaired Theorem 3 algebraic identities at x* = sqrt(kappa)/4 >= 1/2 for square kappa = s^2 >= 4
    for s_int in (2, 3, 4, 8, 16, 32, 101):
        s = F(s_int)
        kappa = s * s
        eps = F(1) / (kappa - F(1))
        C_val = F(1) + eps
        assert C_val == kappa / (kappa - F(1))
        a0_sq = (kappa - F(1)) / kappa
        q_half_sq = kappa - F(1)
        assert q_half_sq / a0_sq == s * s
        x_star = s / F(4)
        assert x_star >= F(1, 2)
        # Direct Harnack (without subtracting a0): q(x*) >= q(1/2)/(2 x*) = 2 a0 => |F(x*)| >= (3/4) C
        F_lb = F(3, 4) * C_val
        V_lb = F(2) * x_star * (F_lb ** 2)
        assert V_lb == F(9, 32) * (C_val ** 2) * s
        assert F(1, 2) * V_lb == F(9, 64) * (C_val ** 2) * s > F(9, 64) * s

    # 3. Referee rational counterexample regression check (refutes subtracted-Herglotz 9/16*(sqrt(kappa)-1)
    #    while confirming repaired Harnack bound 9/32*sqrt(kappa)):
    #    kappa = 10201 = 101^2, C = kappa/(kappa-1), Q(z) = 1 + (411/8)/(z + 1/100) - (75/4)/(z + 25),
    #    F(z) = C * (Q(z)^{-2} - 1).
    kappa_ce = F(10201)
    C_ce = kappa_ce / (kappa_ce - F(1))

    def Q_eval(z: Fraction) -> Fraction:
        return F(1) + F(411, 8) / (z + F(1, 100)) - F(75, 4) / (z + F(25))

    assert Q_eval(F(1, 2)) == F(101)
    assert C_ce * (F(1) / (Q_eval(F(1, 2)) ** 2) - F(1)) == F(-1)

    # Express Q(z) = N(z)/D(z), D(z) = (z + 1/100)(z + 25) = z^2 + (2501/100) z + 1/4
    D_poly = [F(1, 4), F(2501, 100), F(1)]
    N_poly = [
        D_poly[0] + F(411, 8) * F(25) - F(75, 4) * F(1, 100),
        D_poly[1] + F(411, 8) - F(75, 4),
        D_poly[2],
    ]
    # Quadratic N(z) is strictly Hurwitz iff all 3 coefficients > 0:
    assert all(c > F(0) for c in N_poly)

    # Certify Re Q(iy) >= 1/4 for all real y via exact quadratic polynomial in u = y^2 >= 0:
    # (Re Q(iy) - 1/4) * (u + 1/10000) * (u + 625) = p2 u^2 + p1 u + p0
    p2 = F(3, 4)
    p1 = F(3, 4) * (F(1, 10000) + F(625)) + F(411, 800) - F(1875, 4)
    p0 = F(3, 4) * F(625, 10000) + F(411, 800) * F(625) - F(1875, 4) * F(1, 10000)
    disc_P = p1 * p1 - F(4) * p2 * p0
    assert p2 > F(0) and p1 > F(0) and p0 > F(0) and disc_P < F(0)

    # Exact H^2 norm of F(z)/C = (D(z)^2 - N(z)^2)/N(z)^2 = B(z)/A(z) via 4x4 companion Lyapunov Gramian:
    A_poly = poly_mul_list(N_poly, N_poly)  # monic degree 4
    D2_poly = poly_mul_list(D_poly, D_poly)
    assert A_poly[4] == F(1) and D2_poly[4] == F(1)
    B_poly = [D2_poly[i] - A_poly[i] for i in range(4)]

    A_mat = [
        [F(0), F(1), F(0), F(0)],
        [F(0), F(0), F(1), F(0)],
        [F(0), F(0), F(0), F(1)],
        [-A_poly[0], -A_poly[1], -A_poly[2], -A_poly[3]],
    ]
    idx = {}
    pairs = []
    for i in range(4):
        for j in range(i, 4):
            idx[(i, j)] = len(pairs)
            idx[(j, i)] = len(pairs)
            pairs.append((i, j))
    M_sys = [[F(0)] * 10 for _ in range(10)]
    rhs_sys = [F(0)] * 10
    for eq, (i, j) in enumerate(pairs):
        for k in range(4):
            M_sys[eq][idx[(k, j)]] += A_mat[i][k]
            M_sys[eq][idx[(i, k)]] += A_mat[j][k]
        if i == 3 and j == 3:
            rhs_sys[eq] = F(-1)
    sol_P = solve_linear_exact(M_sys, rhs_sys)
    P_gram = [[sol_P[idx[(i, j)]] for j in range(4)] for i in range(4)]
    # Verify Lyapunov equation A_mat P + P A_mat^T == -e_4 e_4^T and P > 0 via Sylvester minors:
    lyap_res = mat_add(mat_mul(A_mat, P_gram), mat_mul(P_gram, mat_transpose(A_mat)))
    for i in range(4):
        for j in range(4):
            assert lyap_res[i][j] == (F(-1) if (i == 3 and j == 3) else F(0))
    assert is_pd_sylvester(P_gram)

    h2_over_C2 = sum(B_poly[i] * P_gram[i][j] * B_poly[j] for i in range(4) for j in range(4))
    assert h2_over_C2 == F(20811016822938705055814860575, 425400244861285430636788256)
    # Strictly below 49 < 225/4 (refuting old bound) and strictly above repaired 9/32 * 101 = 909/32:
    assert F(909, 32) <= h2_over_C2 < F(49) < F(225, 4)

    # 4. Proposition 3b: exact 2-eigenvalue Padé identities & discrete m-state realization check
    for r, m in [(F(3, 2), 4), (F(3, 2), 6), (F(5, 4), 16)]:
        kappa = r ** m
        assert kappa > F(4)
        eps = F(1) / (kappa - F(1))
        a = F(2) if m == 4 else F(4)
        delta = (F(1, 2) + a) * (r - F(1))
        ratio_half = (F(1, 2) + a) / (F(1, 2) + a + delta)
        assert ratio_half == F(1) / r
        F_half = (F(1) + eps) * (ratio_half ** m) - (F(1) + eps)
        Kmu_half = (F(1) / (kappa - F(1))) * (F(1) - (F(1) / ratio_half) ** m)
        assert F_half == F(-1) and Kmu_half == F(-1)
        for s_pt in (F(1), F(2), F(5)):
            rat = (s_pt + a) / (s_pt + a + delta)
            FL = (F(1) + eps) * (rat ** m) - (F(1) + eps)
            Kmu = (F(1) / (kappa - F(1))) * (F(1) - (F(1) / rat) ** m)
            Kmu_from_FL = ((F(1) / kappa) * FL) / (F(1) + (F(1) - F(1) / kappa) * FL)
            assert Kmu == Kmu_from_FL
        for w in (F(0), F(1), F(5), F(20)):
            z_sq = (a * a + w * w) / ((a + delta) ** 2 + w * w)
            assert z_sq <= F(1)
            assert F(1) / z_sq == F(1) + (F(2) * a * delta + delta * delta) / (a * a + w * w)

        # Verify explicit controllable-canonical m-state discrete realization (for m = 4, 6)
        if m <= 6:
            Pa = poly_pow_list([a, F(1)], m)
            Pad = poly_pow_list([a + delta, F(1)], m)
            DA = [(F(1) + eps) * Pa[i] - eps * Pad[i] for i in range(m + 1)]
            NA = [(F(1) + eps) * (Pa[i] - Pad[i]) for i in range(m)]
            assert DA[m] == F(1)
            M_A = [[F(0)] * m for _ in range(m)]
            for i in range(m - 1):
                M_A[i][i + 1] = F(1)
            for j in range(m):
                M_A[m - 1][j] = -DA[j]
            b_A = [F(0)] * (m - 1) + [F(1)]
            c_A = NA[:]
            J_A = [[M_A[i][j] - (F(1, 2) if i == j else F(0)) for j in range(m)] for i in range(m)]

            for h_ratio, exp_poly, kh_fn in [
                (F(1), Pad, lambda s_v: (F(1) + eps) * (((s_v + a) / (s_v + a + delta)) ** m - F(1))),
                (F(1) / kappa, Pa, lambda s_v: (F(1) / (kappa - F(1))) * (F(1) - ((s_v + a + delta) / (s_v + a)) ** m)),
            ]:
                # Exact closed-loop characteristic polynomial check
                cl_poly = [DA[j] - h_ratio * NA[j] for j in range(m)] + [F(1)]
                assert cl_poly == exp_poly
                # Transfer function & equilibrium unbiasedness check:
                M_h = [[M_A[i][j] + h_ratio * b_A[i] * c_A[j] for j in range(m)] for i in range(m)]
                J_h = [[J_A[i][j] + h_ratio * b_A[i] * c_A[j] for j in range(m)] for i in range(m)]
                x_star = solve_linear_exact(J_h, [h_ratio * b_A[i] for i in range(m)])
                assert sum(c_A[i] * x_star[i] for i in range(m)) == F(1)
                for s_pt in (F(1, 2), F(1), F(2)):
                    sI_Mh = [[(s_pt if i == j else F(0)) - M_h[i][j] for j in range(m)] for i in range(m)]
                    vec = solve_linear_exact(sI_Mh, [h_ratio * b_A[i] for i in range(m)])
                    assert sum(c_A[i] * vec[i] for i in range(m)) == kh_fn(s_pt)

    print("[PASS] Check 4: Theorem 3 Harnack kernel identity, repaired 9/32 constant, referee counterexample (4x4 Lyapunov Gramian < 49 < 225/4, Re Q >= 1/4), and Prop. 3b discrete m-state realization")


# ---------------------------------------------------------------------------
# 5. Check Theorem 4 (Two-State Rational-Gain Algorithm, Cayley-Hamilton S_{3/4},
#    Symbolic Integer Bernstein Certificate, Discrete Lowner Induction & Mult-Noise)
# ---------------------------------------------------------------------------

def poly_add(a: dict, b: dict) -> dict:
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, 0) + v
    return {k: v for k, v in r.items() if v != 0}


def poly_mul(a: dict, b: dict) -> dict:
    r = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            r[k1 + k2] = r.get(k1 + k2, 0) + v1 * v2
    return {k: v for k, v in r.items() if v != 0}


def poly_scale(a: dict, c: int) -> dict:
    return {k: v * c for k, v in a.items() if v * c != 0}


def shift_s_to_2_plus_r(p: dict) -> dict:
    res = {}
    for d, c in p.items():
        cur = {0: 1}
        for _ in range(d):
            cur = poly_mul(cur, {0: 2, 1: 1})
        res = poly_add(res, poly_scale(cur, c))
    return res


def verify_theorem_4() -> None:
    # 5A. Proposition 5.1 finite-T equivalence check
    L_val = F(3)
    s = F(4)
    c0 = s * s + F(1, 2) * s
    c1 = -s * s + F(3, 2) * s
    t0 = 10
    w1 = F(5, 7)
    u, v = w1, F(0)
    gs = []
    for t in range(1, 18):
        n = t + t0
        w_rec = u + v
        w_lin = w1 + sum(
            (-(c0 / (L_val * F(j + t0))) - (c1 * F(j + t0)) / (L_val * F((t + t0) ** 2))) * gs[j - 1]
            for j in range(1, t)
        )
        assert w_rec == w_lin, f"Prop 5.1 mismatch at t={t}"
        gt = F(3 * t - 7, t + 2)
        gs.append(gt)
        u = u - (c0 / (L_val * F(n))) * gt
        v = F(n * n, (n + 1) ** 2) * v - (c1 * F(n, (n + 1) ** 2) / L_val) * gt

    # 5B. Lemma 5.2 Cayley-Hamilton primal Lowner matrix S_{3/4}(gamma) & rational bounds
    for s_int in (2, 3, 4, 5, 8, 16, 32):
        s = F(s_int)
        c0 = s * s + F(1, 2) * s
        c1 = -s * s + F(3, 2) * s
        assert c0 + c1 == F(2) * s
        assert c1 <= F(-1)
        # Check repaired threshold 196 * 5 * s^3 < (480 * s^2)^2:
        assert F(196) * F(5) * (s ** 3) < (F(480) * s * s) ** 2
        b = [F(2) * s, c1]
        d = [c1, c1]
        for g in (F(1, s_int * s_int), F(1, s_int), F(1, 2), F(1)):
            if g < F(1, s_int * s_int):
                continue
            J = [[-F(2) * g * s, F(-2)], [-g * c1, F(-2)]]
            a = F(3, 4)
            M = [[J[0][0] + a, J[0][1]], [J[1][0], J[1][1] + a]]
            TM = -(M[0][0] + M[1][1])
            detM = M[0][0] * M[1][1] - M[0][1] * M[1][0]
            assert TM == F(1, 2) + F(2) * g * s
            assert detM == F(2) * g * s * s - F(1, 2) * g * s - F(15, 16)
            assert F(13, 16) * g * s * s <= detM <= F(2) * g * s * s
            assert detM >= F(9, 16) * g * s * s

            N = [[M[0][0] + TM, M[0][1]], [M[1][0], M[1][1] + TM]]
            Nb = mat_vec(N, b)
            assert Nb == [F(2) * s * s - F(1, 2) * s, F(-3, 4) * c1]
            V = [[b[0], Nb[0]], [b[1], Nb[1]]]
            detV = V[0][0] * V[1][1] - V[0][1] * V[1][0]
            assert detV == F(-2) * c0 * c1 and detV != F(0)
            Vinv = [[V[1][1] / detV, -V[0][1] / detV], [-V[1][0] / detV, V[0][0] / detV]]
            assert mat_vec(Vinv, b) == [F(1), F(0)]
            assert mat_vec(Vinv, d) == [F(5, 8), F(-1, 2)]
            assert mat_mul(mat_mul(Vinv, M), V) == [[-TM, -detM], [F(1), F(0)]]

            S = [[(detM * b[i] * b[j] + Nb[i] * Nb[j]) / (F(2) * TM * detM) for j in range(2)] for i in range(2)]
            assert is_pd_2x2(S)
            MS_SMt = mat_add(mat_mul(M, S), mat_mul(S, mat_transpose(M)))
            bbT = [[b[i] * b[j] for j in range(2)] for i in range(2)]
            assert mat_add(MS_SMt, bbT) == [[F(0), F(0)], [F(0), F(0)]]

            D2 = [[F(1), F(0)], [F(0), detM]]
            Sinv = mat_scale(mat_mul(mat_mul(mat_transpose(Vinv), D2), Vinv), F(2) * TM)
            assert mat_mul(S, Sinv) == eye(2)

            bSinvb = sum(b[i] * Sinv[i][j] * b[j] for i in range(2) for j in range(2))
            assert bSinvb == F(2) * TM <= F(1) + F(4) * s
            dSinvd = sum(d[i] * Sinv[i][j] * d[j] for i in range(2) for j in range(2))
            assert dSinvd == F(2) * TM * (F(25, 64) + detM / F(4)) < F(3) * (s ** 3)
            J_F2 = (TM + F(3, 4)) ** 2 + F(2) * detM + F(9, 16)
            assert J_F2 < F(11) * s * s
            left_sq = F(25, 64) + detM / F(4)
            right_sq = (F(4) * g * s + F(3)) ** 2 + ((F(4) * g * s * s + F(9, 4)) ** 2) / detM
            assert left_sq * right_sq < F(100) * (s ** 4)
            assert F(1, 2) * g * g * S[0][0] < F(3, 4) * s

            # Discrete-time drift Lowner bound (5.14) at n = 480 * s^2
            n_test = 480 * s_int * s_int
            rho_n = F(n_test * n_test, (n_test + 1) ** 2)
            Gn = [
                [F(1) - (g / F(n_test)) * (c0 + c1 * rho_n), -F(2 * n_test + 1, (n_test + 1) ** 2)],
                [-(g / F(n_test)) * c1 * rho_n, rho_n],
            ]
            alpha_n = F(n_test * (2 * n_test + 1), (n_test + 1) ** 2)
            beta_n = F(n_test * (3 * n_test + 2), (n_test + 1) ** 2)
            En = [[g * c1 * alpha_n, beta_n], [g * c1 * alpha_n, beta_n]]
            Gn_check = mat_add(mat_add(eye(2), J, F(1, n_test)), En, F(1, n_test * n_test))
            assert Gn == Gn_check
            lhs_drift = mat_mul(mat_mul(Gn, S), mat_transpose(Gn))
            rhs_drift = mat_add(
                mat_scale(S, F(1) - F(3, 2 * n_test) + F(36 * s_int * s_int, n_test * n_test)),
                bbT,
                F(-1, n_test),
            )
            diff_drift = mat_add(rhs_drift, lhs_drift, F(-1))
            assert is_psd_2x2(diff_drift), f"Drift Lowner bound failed at s={s_int}, g={g}"

    # 5C. Pure-integer symbolic Bernstein positivity certificate for (3/4) s - (1/2) g^2 S(g)_{11} > 0
    c0_p = {4: -45}
    c1_p = {3: -204, 4: 96}
    c2_p = {1: 112, 2: -32, 3: 256}
    c3_p = {0: 64, 1: -256}

    def eval_poly1(p: dict, x: Fraction) -> Fraction:
        return sum((F(coeff) * (x ** deg) for deg, coeff in p.items()), F(0))

    def eval_N(s_v: Fraction, u_v: Fraction) -> Fraction:
        return (
            eval_poly1(c0_p, s_v)
            + eval_poly1(c1_p, s_v) * u_v
            + eval_poly1(c2_p, s_v) * (u_v ** 2)
            + eval_poly1(c3_p, s_v) * (u_v ** 3)
        )

    for s_int in (2, 3, 5, 9):
        s_v = F(s_int)
        for u_v in (F(1), F(s_int), F(s_int * s_int + 1, 2), F(s_int * s_int)):
            g = u_v / (s_v * s_v)
            TM = F(1, 2) + F(2) * g * s_v
            detM = F(2) * g * s_v * s_v - F(1, 2) * g * s_v - F(15, 16)
            R_exact = (g * g * s_v * s_v) / TM + (g * g * s_v * s_v * ((F(2) * s_v - F(1, 2)) ** 2)) / (F(4) * TM * detM)
            denom = F(4) * s_v * (s_v + F(4) * u_v) * (F(32) * s_v * u_v - F(8) * u_v - F(15) * s_v)
            assert denom > F(0)
            assert (F(3, 4) * s_v - R_exact) * denom == eval_N(s_v, u_v)

    B0_3 = poly_scale(poly_add(poly_add(c0_p, c1_p), poly_add(c2_p, c3_p)), 3)
    B1_3 = poly_add(
        poly_add(poly_scale(c0_p, 3), poly_mul(c1_p, {0: 2, 2: 1})),
        poly_add(poly_mul(c2_p, {0: 1, 2: 2}), poly_scale(poly_mul(c3_p, {2: 1}), 3)),
    )
    B2_3 = poly_add(
        poly_add(poly_scale(c0_p, 3), poly_mul(c1_p, {0: 1, 2: 2})),
        poly_add(poly_mul(c2_p, {2: 2, 4: 1}), poly_scale(poly_mul(c3_p, {4: 1}), 3)),
    )
    B3_3 = poly_scale(
        poly_add(
            poly_add(c0_p, poly_mul(c1_p, {2: 1})),
            poly_add(poly_mul(c2_p, {4: 1}), poly_mul(c3_p, {6: 1})),
        ),
        3,
    )
    expected_shifted = [
        {0: 2640, 1: 5952, 2: 4512, 3: 1380, 4: 153},
        {0: 11184, 1: 35248, 2: 43496, 3: 26928, 4: 8833, 5: 1460, 6: 96},
        {0: 26928, 1: 104336, 2: 168528, 3: 147612, 4: 75849, 5: 22872, 6: 3744, 7: 256},
        {0: 13584, 1: 47328, 2: 66840, 3: 49320, 4: 20145, 5: 4332, 6: 384},
    ]
    for poly, exp in zip((B0_3, B1_3, B2_3, B3_3), expected_shifted):
        sh = shift_s_to_2_plus_r(poly)
        assert sh == exp, f"Bernstein polynomial mismatch: {sh} vs {exp}"
        assert all(v > 0 for v in sh.values())
    for r_v in (F(0), F(1), F(5, 2), F(7)):
        s_v = F(2) + r_v
        for lam in (F(0), F(1, 5), F(1, 2), F(4, 5), F(1)):
            u_v = (F(1) - lam) + lam * s_v * s_v
            bern = (
                eval_poly1(B0_3, s_v) * ((F(1) - lam) ** 3)
                + F(3) * eval_poly1(B1_3, s_v) * ((F(1) - lam) ** 2) * lam
                + F(3) * eval_poly1(B2_3, s_v) * (F(1) - lam) * (lam ** 2)
                + eval_poly1(B3_3, s_v) * (lam ** 3)
            )
            assert bern == F(3) * eval_N(s_v, u_v)

    # 5D. Exact arithmetic of (5.15) and step-decay inequalities
    assert F(3, 40) + F(5, 48) + F(1, 16) == F(58, 240) < F(1, 4)
    assert F(25, 16) * F(3, 4) == F(75, 64)
    for n in (2, 5, 20, 100, 1000):
        assert (F(1) - F(5, 4 * n)) * F(n + 1) < F(n)
        assert (F(n, n + 1) ** 5) > ((F(1) - F(5, 4 * n)) ** 4)

    # 5E. Finite-step d=3 Gaussian multiplicative-covariate-noise Lowner check
    s = F(2)
    c0 = s * s + F(1, 2) * s
    c1 = -s * s + F(3, 2) * s
    hs = [F(1), F(1, 2), F(1, 4)]
    d_dim = len(hs)
    t0 = 720 * 4 * 15
    S_blocks = []
    for g in hs:
        TM = F(1, 2) + F(2) * g * s
        detM = F(2) * g * s * s - F(1, 2) * g * s - F(15, 16)
        b_vec = [F(2) * s, c1]
        Nb_vec = [F(2) * s * s - F(1, 2) * s, F(-3, 4) * c1]
        S_g = [[(detM * b_vec[i] * b_vec[j] + Nb_vec[i] * Nb_vec[j]) / (F(2) * TM * detM) for j in range(2)] for i in range(2)]
        S_blocks.append(mat_scale(S_g, g))
    Sigmas = [[[F(0), F(0)], [F(0), F(0)]] for _ in range(d_dim)]
    for step in range(1, 61):
        n = step + t0
        W_diag = [Sigmas[i][0][0] for i in range(d_dim)]
        tr_HW = sum((hs[j] * W_diag[j] for j in range(d_dim)), F(0))
        rho_n = F(n * n, (n + 1) ** 2)
        bn = [c0 + c1 * rho_n, c1 * rho_n]
        bn_bnT = [[bn[i] * bn[j] for j in range(2)] for i in range(2)]
        for i, g in enumerate(hs):
            noise_var_i = g * tr_HW + g * g * W_diag[i] + g
            Gn = [
                [F(1) - (g / F(n)) * bn[0], -F(2 * n + 1, (n + 1) ** 2)],
                [-(g / F(n)) * bn[1], rho_n],
            ]
            Sig_next = mat_add(
                mat_mul(mat_mul(Gn, Sigmas[i]), mat_transpose(Gn)),
                bn_bnT,
                noise_var_i / F(n * n),
            )
            Sigmas[i] = Sig_next
            ub_i = mat_scale(S_blocks[i], F(25, 16 * (n + 1)))
            assert is_psd_2x2(mat_add(ub_i, Sigmas[i], F(-1))), f"Mult-noise Lowner failed at step={step}, i={i}"
        excess_risk = F(1, 2) * sum((hs[i] * Sigmas[i][0][0] for i in range(d_dim)), F(0))
        assert excess_risk <= F(75, 64) * s * F(d_dim, n + 1)

    print("[PASS] Check 5: Theorem 4 finite-step Prop. 5.1, Cayley-Hamilton S_{3/4}, symbolic integer Bernstein certificate, and d=3 mult-noise Lowner induction")


# ---------------------------------------------------------------------------
# 6. Check Theorem 5 (Special Case 3: Stochastic Gradient-Norm Checks)
# ---------------------------------------------------------------------------

def verify_theorem_5() -> None:
    # 1. Verify 2D Delta-independent instance and factor-h bias rescaling (w*_{A3}^2 = h * w*_{A2}^2)
    for L_val, kappa, Delta, sigma2 in [(F(2), F(16), F(5), F(3)), (F(1), F(64), F(1, 10), F(1))]:
        mu_val = L_val / kappa
        w1_sq = Delta / L_val
        w2_sq = Delta / mu_val
        F0 = F(1, 2) * L_val * w1_sq + F(1, 2) * mu_val * w2_sq
        assert F0 == Delta
        # Factor-h bias rescaling: h * (h * w_sq) == h^2 * w_sq matches Assumption-(2) grad norm bias
        for h, w_sq in ((L_val, w1_sq), (mu_val, w2_sq)):
            w_A3_sq = h * w_sq
            assert h * w_A3_sq == (h ** 2) * w_sq == h * Delta

    # 2. Verify repaired Hardy lower bound 9/32 * (kappa/(kappa-1))^2 * sqrt(kappa) vs Theorem 5(4) upper bound (3/2)*s
    for s_int in (2, 4, 8, 16):
        s = F(s_int)
        kappa = s * s
        lb_grad = F(9, 32) * ((kappa / (kappa - F(1))) ** 2) * s
        ub_grad = F(3, 2) * s
        assert F(9, 32) * s < lb_grad < ub_grad

    # 3. Finite-step 4D additive Assumption-(2) coordinate Lowner check for Theorem 5(4)
    s = F(4)
    c0 = s * s + F(1, 2) * s
    c1 = -s * s + F(3, 2) * s
    L_val = F(2)
    gs = [F(1, 16), F(1, 4), F(1, 2), F(1)]
    sigmas = [F(1, 10), F(3, 10), F(2, 5), F(1, 5)]
    assert sum(sigmas, F(0)) == F(1)
    t0 = 480 * 16  # 480 * s^2
    S_coords = []
    for g in gs:
        TM = F(1, 2) + F(2) * g * s
        detM = F(2) * g * s * s - F(1, 2) * g * s - F(15, 16)
        b_vec = [F(2) * s, c1]
        Nb_vec = [F(2) * s * s - F(1, 2) * s, F(-3, 4) * c1]
        S_g = [[(detM * b_vec[i] * b_vec[j] + Nb_vec[i] * Nb_vec[j]) / (F(2) * TM * detM) for j in range(2)] for i in range(2)]
        assert g * g * S_g[0][0] < F(3, 2) * s
        S_coords.append(mat_scale(S_g, F(1) / (L_val * L_val)))
    Sigmas = [[[F(0), F(0)], [F(0), F(0)]] for _ in gs]
    for step in range(1, 31):
        n = step + t0
        rho_n = F(n * n, (n + 1) ** 2)
        bn = [c0 + c1 * rho_n, c1 * rho_n]
        bn_bnT = [[bn[i] * bn[j] for j in range(2)] for i in range(2)]
        grad_sq_sum = F(0)
        for idx_i, (g, sig_i) in enumerate(zip(gs, sigmas)):
            Gn = [
                [F(1) - (g / F(n)) * bn[0], -F(2 * n + 1, (n + 1) ** 2)],
                [-(g / F(n)) * bn[1], rho_n],
            ]
            Sigmas[idx_i] = mat_add(
                mat_mul(mat_mul(Gn, Sigmas[idx_i]), mat_transpose(Gn)),
                bn_bnT,
                sig_i / (L_val * L_val * F(n * n)),
            )
            ub_i = mat_scale(S_coords[idx_i], (F(5, 4) * sig_i) / F(n + 1))
            assert is_psd_2x2(mat_add(ub_i, Sigmas[idx_i], F(-1)))
            h_i = g * L_val
            grad_sq_sum += (h_i * h_i) * Sigmas[idx_i][0][0]
        assert grad_sq_sum <= (F(15, 8) * s) / F(n + 1)

    print("[PASS] Check 6: Theorem 5 2D Delta-independent instance, bias-rescaling isomorphism, repaired 9/32 bound, and 4D additive-noise Lowner check")


def main() -> None:
    here = Path(__file__).resolve().parent
    audit_self_ast(Path(__file__).resolve())
    audit_hygiene(here)
    print("[PASS] Check 0: AST zero-float self-audit and host-path/deliverable hygiene scan")
    verify_lemma_1_1_and_1_2()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3_and_prop_3b()
    verify_theorem_4()
    verify_theorem_5()
    print("ALL VERIFICATION CHECKS PASSED (ZERO FLOATS, 100% EXACT RATIONAL ARITHMETIC).")


if __name__ == "__main__":
    main()
