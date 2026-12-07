#!/usr/bin/env python3
"""
Exact, zero-float, -O-safe verifier for the resolution of all three conjectured
exact mixed-measure worst-case bounds in Table 2 (and all three nontrivial
mu = 0 entries in Table 3) of:

  A. B. Taylor, J. M. Hendrickx, and F. Glineur (2018),
  "Exact Worst-Case Convergence Rates of the Proximal Gradient Method
   for Composite Convex Minimization", JOTA 178(2):455-476, arXiv:1705.04398.

Run with:
  uv run --no-project --python 3.12 --with sympy python3 -I -O verify.py

Guarantees:
  - ZERO float/complex literals, ZERO float()/math/numpy/scipy calls.
  - ZERO assert statements (all failures raise RuntimeError, safe under -O).
  - Universal symbolic proofs (SymPy) valid for ALL N >= 1, ALL 0 <= mu <= L.
  - Full global multi-step exact rational PEP Gram-matrix LDL^T certificates
    (pure fractions.Fraction) for N = 1..10 across short, standard (1/L),
    extended (> 1/L), and mu = 0 regimes.
  - Exact rational lower-bound witnesses checking all O(N^2) pairwise
    interpolation inequalities and exact equality with every upper bound.
"""

import ast
import json
from fractions import Fraction
from pathlib import Path
import sympy as sp


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


# ============================================================================
# 1. Self-audit: zero floats, zero asserts, zero numerical imports, zero paths
# ============================================================================

def run_self_audit():
    here = Path(__file__).resolve().parent
    src_path = Path(__file__).resolve()
    src = src_path.read_text(encoding="latin-1" if str(src_path).endswith(".pdf") else "utf-8")
    tree = ast.parse(src, filename=str(src_path))

    float_lits = 0
    assert_nodes = 0
    forbidden_imports = set()
    forbidden_calls = set()
    banned_mods = {"numpy", "scipy", "math", "cmath", "cvxpy", "mpmath"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_lits += 1
        elif isinstance(node, ast.Assert):
            assert_nodes += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_mods:
                    forbidden_imports.add(root)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in banned_mods:
                    forbidden_imports.add(root)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
                forbidden_calls.add(node.func.id)

    check(float_lits == 0, f"Found {float_lits} float/complex literals in verify.py")
    check(assert_nodes == 0, f"Found {assert_nodes} assert statements in verify.py")
    check(not forbidden_imports, f"Forbidden numerical imports: {sorted(forbidden_imports)}")
    check(not forbidden_calls, f"Forbidden float/complex calls: {sorted(forbidden_calls)}")

    # Check deliverables for host paths (construct prefix tokens without literal host paths)
    p_linux = "/" + "home" + "/"
    p_mac = "/" + "Users" + "/"
    for fname in ("verify.py", "proof.pdf", "prior-art.json"):
        fpath = here / fname
        check(fpath.exists(), f"Missing deliverable file: {fname}")
        txt = fpath.read_text(encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8")
        check(p_linux not in txt, f"Host path pattern found in {fname}")
        check(p_mac not in txt, f"Host path pattern found in {fname}")

    # Validate prior-art.json parses cleanly
    pa = json.loads((here / "prior-art.json").read_text(encoding="utf-8"))
    check(pa["primary_source"]["cited_by_count"] >= 50, "Primary source citation gate failed")
    check(pa["angles_completed"] == ["A", "B", "C", "D", "E"], "Incomplete Step 0 angles")

    print(
        "[PASS] 1. Self-audit: 0 float/complex literals, 0 asserts, "
        "0 banned imports, 0 host paths, valid prior-art.json "
        f"(OpenAlex cited_by_count={pa['primary_source']['cited_by_count']})"
    )


# ============================================================================
# 2. Universal Symbolic Verification (SymPy, all N >= 1, all 0 <= mu <= L)
# ============================================================================

def Qf_sym(xi, gi, xj, gj, mu, L):
    dx = xi - xj
    dg = gi - gj
    return (
        gj * dx
        + dg**2 / (2 * (L - mu))
        + mu * L * dx**2 / (2 * (L - mu))
        - mu * dg * dx / (L - mu)
    )


def Qf0_sym(xi, gi, xj, gj, L):
    return gj * (xi - xj) + (gi - gj)**2 / (2 * L)


def Qh_sym(xi, xj, sj):
    return sj * (xi - xj)


def verify_symbolic_theorem1():
    mu, L, gam = sp.symbols("mu L gam", positive=True)
    g0, g1, s0, s1 = sp.symbols("g0 g1 s0 s1")
    r = 1 - mu * gam
    tau1 = 2 * mu * r**2 / (1 - r**2)
    P_gam = 3 - 2 * (L + mu) * gam + mu * L * gam**2

    # Lemma 1.1: exact 1-step rank-1 sufficient decrease
    x0 = sp.Integer(0)
    x1 = -gam * (g0 + s1)
    lam01 = 2 * r / gam
    lam10 = lam01 - tau1
    check(
        sp.simplify(lam10 - 2 * r / (gam * (1 + r))) == 0,
        "Lemma 1.1: lam10 formula mismatch",
    )

    lhs_quad = (
        lam01 * Qf_sym(x0, g0, x1, g1, mu, L)
        + lam10 * Qf_sym(x1, g1, x0, g0, mu, L)
        + tau1 * Qh_sym(x0, x1, s1)
        - (g1 + s1)**2
    )
    rhs_sq = P_gam / (gam * (L - mu) * (2 - mu * gam)) * (g1 - r * g0 + mu * gam * s1)**2
    check(sp.simplify(lhs_quad - rhs_sq) == 0, "Lemma 1.1 exact rank-1 identity failed")

    # Verify gamma_crit < 2 / (L + mu) algebraically
    # P(2/(L+mu)) = -(L-mu)^2 / (L+mu)^2 < 0
    P_at_opt = sp.factor(P_gam.subs(gam, 2 / (L + mu)))
    check(
        sp.simplify(P_at_opt + (L - mu)**2 / (L + mu)**2) == 0,
        "P(2/(L+mu)) algebraic identity failed",
    )

    # Lemma 1.2: exact 1-step rank-2 residual contraction
    If_sym = -(Qf_sym(x0, g0, x1, g1, mu, L) + Qf_sym(x1, g1, x0, g0, mu, L))
    Ih_sym = (s0 - s1) * (x0 - x1)
    contr_res = sp.simplify(
        r**2 * (g0 + s0)**2
        - (g1 + s1)**2
        - (2 * r / gam) * If_sym
        - (2 * r**2 / gam) * Ih_sym
        - r**2 * (s0 - s1)**2
        - (2 - (L + mu) * gam) / (gam * (L - mu)) * (g1 - r * g0 + mu * gam * s1)**2
    )
    check(contr_res == 0, "Lemma 1.2 exact rank-2 contraction identity failed")

    # Proposition 1.3: sharpness of gamma_crit at N = 1 via 1D quadratic f(x) = (L/2)x^2
    # Use pole-free tau1_pf = 2*r^2 / (gam*(1+r)) so gamma = 1/mu (r = 0) has no 0^{-2} pole
    tau1_pf = 2 * r**2 / (gam * (1 + r))
    check(sp.simplify(tau1 - tau1_pf) == 0, "tau1 pole-free equivalence failed")
    ratio_quad = (L * (1 - L * gam))**2 / (L / 2 * (1 - (1 - L * gam)**2))
    diff_prop13 = sp.simplify(
        (ratio_quad - tau1_pf) - (-2 * (L - mu) * P_gam / ((2 - L * gam) * (2 - mu * gam)))
    )
    check(diff_prop13 == 0, "Proposition 1.3 exact counterexample identity failed")

    print("[PASS] 2a. Symbolic Theorem 1 (Lemma 1.1, Lemma 1.2, Proposition 1.3): exact 0 residual")


def verify_symbolic_theorem2():
    # Scale-homogeneous coordinates (gam = 1 wlog): L -> h, mu -> 1 - r
    h, r, rk, rM = sp.symbols("h r rk rM", positive=True)
    mu = 1 - r
    L = h

    Ak = (1 - rk) * (1 - rM) / (rk**2 * (1 - rM / rk))
    Akp1 = (1 - r * rk) * (1 - rM) / (r**2 * rk**2 * (1 - rM / (r * rk)))
    Bk = (1 - rM / rk**2) * (1 - rM) / (rk * (1 - rM / rk)**2)
    Bkp1 = (1 - rM / (r**2 * rk**2)) * (1 - rM) / (r * rk * (1 - rM / (r * rk))**2)

    lam1 = (1 - rM) * (1 - r * rk) / (r * rk * (rk - rM))
    lam2 = (1 - r) * (1 - rM) / (r * rk * (rk - rM))
    lam3 = (1 - r) * (1 - rM) * (1 - r * rk) / (r * (rk - rM) * (r * rk - rM))
    lam_h_star = (1 - r) * (1 - rM) * (r * rk * (1 - rk) + (rk - rM)) / (
        r * rk * (rk - rM) * (r * rk - rM)
    )

    # Check exact function-value balance identities
    check(sp.simplify(lam1 - lam2 - Ak) == 0, "Lemma 2.1: lam1 - lam2 != A_k")
    check(sp.simplify(lam1 + lam3 - Akp1) == 0, "Lemma 2.1: lam1 + lam3 != A_{k+1}")
    check(sp.simplify(Akp1 - Ak - lam_h_star) == 0, "Lemma 2.1: A_{k+1} - A_k formula mismatch")

    # Build exact 4x4 quadratic residual in z = (u, s1, v, x0) where g0 = mu*x0 + v, g1 = mu*x1 + u
    u, s1, v, x0 = sp.symbols("u s1 v x0")
    g0 = mu * x0 + v
    x1 = x0 - (g0 + s1)
    g1 = mu * x1 + u

    expr = (
        (mu / 2) * (Bk * x0**2 - Bkp1 * x1**2)
        + lam1 * Qf_sym(x0, g0, x1, g1, mu, L)
        + lam2 * Qf_sym(sp.Integer(0), sp.Integer(0), x0, g0, mu, L)
        + lam3 * Qf_sym(sp.Integer(0), sp.Integer(0), x1, g1, mu, L)
        + Ak * Qh_sym(x0, x1, s1)
        + lam_h_star * Qh_sym(sp.Integer(0), x1, s1)
    )
    vars4 = [u, s1, v, x0]
    M_mat = sp.Matrix([[sp.diff(sp.diff(expr, a), b) / 2 for b in vars4] for a in vars4])

    # Explicit closed-form LDL^T from proof.md Lemma 2.1
    N1 = (
        h * r**2 * rk**2 - h * r * rM * rk - h * r * rk + h * rM
        + r**3 * rk**2 - 3 * r**2 * rk**2 + 2 * r * rM * rk - r * rM + 2 * r * rk - rM
    )
    N2 = (
        h * r**2 * rM * rk**3 - h * r**2 * rM * rk**2 - h * r**2 * rk**4 + h * r**2 * rk**3
        + h * r * rM**2 * rk - 3 * h * r * rM * rk**2 + h * r * rM * rk + 2 * h * r * rk**3
        - h * r * rk**2 - h * rM**2 + 2 * h * rM * rk - h * rk**2
        - r**3 * rM * rk**2 + r**3 * rk**4 - 2 * r**2 * rM * rk**3 + 4 * r**2 * rM * rk**2
        + r**2 * rk**4 - 4 * r**2 * rk**3 + r**2 * rk**2 - 2 * r * rM**2 * rk + r * rM**2
        + 5 * r * rM * rk**2 - 4 * r * rM * rk - 2 * r * rk**3 + 2 * r * rk**2
        + rM**2 - 2 * rM * rk + rk**2
    )
    L21 = (
        h * r**2 * rM * rk**2 - h * r**2 * rk**3 - h * r * rM**2 * rk + h * r * rM * rk**2
        - h * r * rM * rk + h * r * rk**2 + h * rM**2 - h * rM * rk
        + r**3 * rM * rk**2 - 4 * r**2 * rM * rk**2 + 2 * r**2 * rk**3 - r**2 * rk**2
        + 2 * r * rM**2 * rk - r * rM**2 - r * rM * rk**2 + 4 * r * rM * rk - r * rk**2 - rM**2
    )

    D0 = (1 - rM) * (1 - r * rk) / (2 * r * rk * (r * rk - rM) * (h + r - 1))
    D1 = (1 - rM) * N1 / (2 * r * rk * (r * rk - rM)**2)
    D2 = (1 - r) * (1 - rM) * N2 / (2 * r * rk * (rk - rM)**2 * (h + r - 1) * N1)

    l0 = sp.Matrix([
        sp.Integer(1),
        h + r - 1,
        (h * (rM - rk) + (r - 2) * rM + rk) / (rM - rk),
        (1 - r) * rM * (h + r - 1) / (rM - rk),
    ])
    l1 = sp.Matrix([
        sp.Integer(0),
        sp.Integer(1),
        L21 / ((rM - rk) * N1),
        (1 - r) * rM / (rM - rk),
    ])
    l2 = sp.Matrix([sp.Integer(0), sp.Integer(0), sp.Integer(1), sp.Integer(0)])

    recon = D0 * (l0 * l0.T) + D1 * (l1 * l1.T) + D2 * (l2 * l2.T)
    for i in range(4):
        for j in range(4):
            check(
                sp.simplify(M_mat[i, j] - recon[i, j]) == 0,
                f"Lemma 2.1 LDL^T mismatch at ({i},{j})",
            )

    # Universal positivity of N1 and N2 for all M >= 2k+2 (rk = a in (0,1], rM = a^2*r^2*w, w in (0,1])
    a, w, A, W, R = sp.symbols("a w A W R", positive=True)
    subs_aw = {rk: a, rM: a**2 * r**2 * w}
    N1_aw = sp.expand(N1.subs(subs_aw))
    N2_aw = sp.expand(N2.subs(subs_aw))

    # Verify affine decrease in h: dN1/dh < 0 and dN2/dh < 0
    dN1_dh = sp.diff(N1_aw, h)
    dN2_dh = sp.diff(N2_aw, h)
    check(
        sp.simplify(dN1_dh - (-a * r * (1 - a * r) * (1 - a * r * w))) == 0,
        "dN1/dh formula mismatch",
    )
    check(
        sp.simplify(
            dN2_dh - (-a**2 * (1 - a * r) * (1 - a * r**2 * w) * ((1 - a * r) + r * (1 - a * r * w)))
        )
        == 0,
        "dN2/dh formula mismatch",
    )
    check(sp.diff(dN1_dh, h) == 0 and sp.diff(dN2_dh, h) == 0, "N1 or N2 not affine in h")

    # Verify h = 1 identities
    check(
        sp.simplify(N1_aw.subs(h, 1) - a * r * ((1 - a * r)**2 + a * r**2 * (1 - a) * (1 - w))) == 0,
        "N1(h=1) 1-line identity mismatch",
    )
    subs_proj = {a: 1 / (1 + A), w: 1 / (1 + W), r: 1 / (1 + R)}
    num_N2_h1, den_N2_h1 = sp.fraction(sp.together((N2_aw.subs(h, 1) / (a**2 * r)).subs(subs_proj)))
    check(
        sp.simplify(den_N2_h1 - (1 + A)**3 * (1 + W)**2 * (1 + R)**4) == 0,
        "N2(h=1) cleared denominator mismatch",
    )
    p_N2_h1 = sp.Poly(sp.expand(num_N2_h1), A, W, R)
    check(min(p_N2_h1.coeffs()) >= 1, "N2(h=1) has non-positive coefficient in (A,W,R)")

    # Verify extended threshold h = 1 + r*(1 - r) (gamma <= gamma_D2F(mu, L))
    h_ext = 1 + r * (1 - r)
    num_N1_ext, den_N1_ext = sp.fraction(sp.together((N1_aw.subs(h, h_ext) / (a * r)).subs(subs_proj)))
    num_N2_ext, den_N2_ext = sp.fraction(sp.together((N2_aw.subs(h, h_ext) / a**2).subs(subs_proj)))
    check(
        sp.simplify(den_N1_ext - (1 + A)**2 * (1 + W) * (1 + R)**4) == 0,
        "N1(h_ext) cleared denominator mismatch",
    )
    check(
        sp.simplify(den_N2_ext - (1 + A)**3 * (1 + W)**2 * (1 + R)**7) == 0,
        "N2(h_ext) cleared denominator mismatch",
    )
    p_N1_ext = sp.Poly(sp.expand(num_N1_ext), A, W, R)
    p_N2_ext = sp.Poly(sp.expand(num_N2_ext), A, W, R)
    check(min(p_N1_ext.coeffs()) >= 1, "N1(h_ext) has non-positive coefficient in (A,W,R)")
    check(min(p_N2_ext.coeffs()) >= 1, "N2(h_ext) has non-positive coefficient in (A,W,R)")

    # Verify N = 1 (M = 2, k = 0) specialization reaches gamma_crit
    N1_n1 = sp.simplify(N1.subs({rk: 1, rM: r**2}) - r * (1 - r)**2 * (2 - h))
    N2_n1 = sp.simplify(N2.subs({rk: 1, rM: r**2}) - (1 - r)**3 * (1 + r) * ((1 + 2 * r) - h * (1 + r)))
    check(N1_n1 == 0 and N2_n1 == 0, "Lemma 2.1 N=1 specialization mismatch")

    print(
        "[PASS] 2b. Symbolic Theorem 2 (Lemma 2.1): exact 4x4 rank-3 LDL^T = 0 residual; "
        f"positivity certificates: N2(h=1) {len(p_N2_h1.coeffs())} terms >= 1, "
        f"N1(h_ext) {len(p_N1_ext.coeffs())} terms >= 1, "
        f"N2(h_ext) {len(p_N2_ext.coeffs())} terms >= 1"
    )


def verify_symbolic_theorem3():
    # Lemma 3.1: exact 4-inequality 3-square middle bridge for odd N = 2m + 1
    mu, L, gam, r, rm = sp.symbols("mu L gam r rm", positive=True)
    # Substitute mu = (1 - r) / gam
    mu_s = (1 - r) / gam
    rN = r * rm**2
    Am = (1 - rm) * (1 - rN) / (rm**2 * (1 - r * rm))
    Bm = (1 - r) * (1 - rN) / (rm * (1 - r * rm)**2)
    al = (1 - rN) / rN
    be = (1 - r) * (1 - rN) / (r * rN)
    l2 = (1 - r) * (1 - rN) / (rN * (1 - r * rm))

    check(sp.simplify(al - Am - l2) == 0, "Lemma 3.1: alpha_m - A_m formula mismatch")
    check(
        sp.simplify(al * (rm**(-2) - 1) + be * rm**(-2) - (rN**(-1) - 1)**2) == 0,
        "Lemma 3.1: odd-N target assembly identity failed",
    )

    u, v, x0, s1 = sp.symbols("u v x0 s1")
    g0 = mu_s * x0 + v
    x1 = x0 - gam * (g0 + s1)
    g1 = mu_s * x1 + u

    quad_gap = (
        (mu_s / 2) * Bm * x0**2
        - (be / (2 * mu_s)) * (g1 + s1)**2
        + al * Qf_sym(x0, g0, x1, g1, mu_s, L)
        + l2 * Qf_sym(sp.Integer(0), sp.Integer(0), x0, g0, mu_s, L)
        + Am * Qh_sym(x0, x1, s1)
        + l2 * Qh_sym(sp.Integer(0), x1, s1)
    )
    three_squares = (
        (1 - L * gam) * (1 - rN) / (2 * r * rN * (L - mu_s)) * (u - v)**2
        + gam * (1 - rN) / (2 * rN) * (s1 + v - mu_s * r * rm / (1 - r * rm) * x0)**2
        + mu_s * gam * (1 - rN) / (2 * rN * (1 - r * rm) * (L - mu_s)) * v**2
    )
    check(sp.simplify(quad_gap - three_squares) == 0, "Lemma 3.1 exact 3-square identity failed")

    # Verify gamma_D2F <= gamma_crit (so even-N Theorem 3 holds on (0, gamma_D2F])
    diff_thresh = sp.simplify((1 + 2 * r) / (1 + r) - (1 + r * (1 - r)) - r**3 / (1 + r))
    check(diff_thresh == 0, "gamma_D2F <= gamma_crit algebraic identity failed")

    print("[PASS] 2c. Symbolic Theorem 3 (Lemma 3.1 odd-N 3-square bridge & target identity): exact 0 residual")


def verify_symbolic_theorem4():
    # --- Part (a): mu = L isotropic quadratic (0 < gam < 1/L) ---
    gam, r, rk, rM, rm = sp.symbols("gam r rk rM rm", positive=True)
    L_s = (1 - r) / gam
    xk, sk, sk1 = sp.symbols("xk sk sk1")
    xk1 = r * xk - gam * sk1
    fk = L_s / 2 * xk**2
    fk1 = L_s / 2 * xk1**2
    rk_v = L_s * xk + sk
    rk1_v = L_s * xk1 + sk1

    # (a1) F0FN2G
    tau1 = 2 * L_s * r**2 / (1 - r**2)
    check(sp.simplify(tau1 * (fk - fk1 + sk1 * (xk - xk1)) - rk1_v**2) == 0, "mu=L F0FN2G failed")

    # (a2) contraction
    check(
        sp.simplify(r**2 * rk_v**2 - rk1_v**2 - (2 * r**2 / gam) * (sk - sk1) * (xk - xk1) - r**2 * (sk - sk1)**2)
        == 0,
        "mu=L contraction failed",
    )

    # (a3) D2F 1-step Lyapunov
    Ak = (1 - rk) * (1 - rM) / (rk**2 * (1 - rM / rk))
    Akp1 = (1 - r * rk) * (1 - rM) / (r**2 * rk**2 * (1 - rM / (r * rk)))
    Bk = (1 - rM / rk**2) * (1 - rM) / (rk * (1 - rM / rk)**2)
    Bkp1 = (1 - rM / (r**2 * rk**2)) * (1 - rM) / (r * rk * (1 - rM / (r * rk))**2)
    a, w = sp.symbols("a w", positive=True)
    Phi = (1 - w) * ((1 - a * r) + r * (1 - a)) + w * (1 + r) * (1 - a * r)**2
    lhs_L_d2f = (
        Ak * fk - Akp1 * fk1
        + (L_s / 2) * (Bk * xk**2 - Bkp1 * xk1**2)
        + Ak * sk1 * (xk - xk1) + (Akp1 - Ak) * sk1 * (-xk1)
    ).subs({rk: a, rM: a**2 * r**2 * w})
    rhs_L_d2f = (
        (1 - a**2 * r**2 * w) * Phi / (2 * gam * (a - a**2 * r**2 * w)**2 * (a * r - a**2 * r**2 * w)**2)
        * (gam * (a - a**2 * r**2 * w) * sk1 - (1 - r) * (a**2 * r**2 * w) * xk)**2
    )
    check(sp.simplify(lhs_L_d2f - rhs_L_d2f) == 0, "mu=L D2F 1-step identity failed")

    # (a4) odd-N middle bridge
    rN = r * rm**2
    Am = (1 - rm) * (1 - rN) / (rm**2 * (1 - r * rm))
    Bm = (1 - r) * (1 - rN) / (rm * (1 - r * rm)**2)
    al = (1 - rN) / rN
    be = (1 - r) * (1 - rN) / (r * rN)
    lhs_L_mid = (
        Am * fk - al * fk1 + (L_s / 2) * Bm * xk**2 - (be / (2 * L_s)) * rk1_v**2
        + Am * sk1 * (xk - xk1) + (al - Am) * sk1 * (-xk1)
    )
    rhs_L_mid = (
        (1 - rN) / (2 * gam * rN * (1 - r * rm)**2)
        * (gam * (1 - r * rm) * sk1 - r * rm * (1 - r) * xk)**2
    )
    check(sp.simplify(lhs_L_mid - rhs_L_mid) == 0, "mu=L odd-N middle bridge failed")

    # --- Part (b): direct mu = 0 (F_{0, L}) Table 3 proofs ---
    L, M_s, k_s, m_s = sp.symbols("L M k m", positive=True)
    x0, g0, g1, s0, s1 = sp.symbols("x0 g0 g1 s0 s1")
    x1 = x0 - gam * (g0 + s1)

    # (b1) mu=0 F0FN2G 1-step
    res_0_f2g = sp.simplify(
        (2 / gam) * Qf0_sym(x0, g0, x1, g1, L)
        + (1 / gam) * Qf0_sym(x1, g1, x0, g0, L)
        + (1 / gam) * Qh_sym(x0, x1, s1)
        - (g1 + s1)**2
        - (3 - 2 * L * gam) / (2 * L * gam) * (g0 - g1)**2
    )
    check(res_0_f2g == 0, "mu=0 F0FN2G 1-step identity failed")

    # (b2) mu=0 contraction 1-step
    If0_sym = -(Qf0_sym(x0, g0, x1, g1, L) + Qf0_sym(x1, g1, x0, g0, L))
    Ih0_sym = (s0 - s1) * (x0 - x1)
    res_0_contr = sp.simplify(
        (g0 + s0)**2 - (g1 + s1)**2
        - (2 / gam) * (If0_sym + Ih0_sym)
        - (s0 - s1)**2
        - (2 - L * gam) / (L * gam) * (g0 - g1)**2
    )
    check(res_0_contr == 0, "mu=0 contraction 1-step identity failed")

    # (b3) mu=0 D2F 1-step Lyapunov exact rank-3 LDL^T and P1, P2 positivity
    ak = k_s / (M_s - k_s)
    akp1 = (k_s + 1) / (M_s - k_s - 1)
    bk = (M_s - 2 * k_s) / (2 * gam * (M_s - k_s)**2)
    bkp1 = (M_s - 2 * k_s - 2) / (2 * gam * (M_s - k_s - 1)**2)
    l1_0 = (k_s + 1) / (M_s - k_s)
    l2_0 = 1 / (M_s - k_s)
    l3_0 = (k_s + 1) / ((M_s - k_s) * (M_s - k_s - 1))
    lh_star_0 = M_s / ((M_s - k_s) * (M_s - k_s - 1))
    check(sp.simplify(akp1 - ak - lh_star_0) == 0, "mu=0 akp1 - ak mismatch")
    check(sp.simplify(l1_0 - l2_0 - ak) == 0, "mu=0 l1 - l2 mismatch")
    check(sp.simplify(l1_0 + l3_0 - akp1) == 0, "mu=0 l1 + l3 mismatch")

    expr_0_d2f = (
        bk * x0**2 - bkp1 * x1**2
        + l1_0 * Qf0_sym(x0, g0, x1, g1, L)
        + l2_0 * Qf0_sym(sp.Integer(0), sp.Integer(0), x0, g0, L)
        + l3_0 * Qf0_sym(sp.Integer(0), sp.Integer(0), x1, g1, L)
        + ak * Qh_sym(x0, x1, s1)
        + lh_star_0 * Qh_sym(sp.Integer(0), x1, s1)
    )
    vars4_0 = [g1, s1, g0, x0]
    Mat0 = sp.Matrix([[sp.diff(sp.diff(expr_0_d2f, a_), b_) / 2 for b_ in vars4_0] for a_ in vars4_0])
    d0 = sp.simplify(Mat0[0, 0])
    c0 = sp.Matrix([sp.simplify(Mat0[i, 0] / d0) for i in range(4)])
    Mat1 = (Mat0 - d0 * (c0 * c0.T)).applyfunc(sp.simplify)
    d1 = sp.simplify(Mat1[1, 1])
    c1 = sp.Matrix([sp.Integer(0)] + [sp.simplify(Mat1[i, 1] / d1) for i in range(1, 4)])
    Mat2 = (Mat1 - d1 * (c1 * c1.T)).applyfunc(sp.simplify)
    d2 = sp.simplify(Mat2[2, 2])
    c2 = sp.Matrix([sp.Integer(0), sp.Integer(0)] + [sp.simplify(Mat2[i, 2] / d2) for i in range(2, 4)])
    Mat3 = (Mat2 - d2 * (c2 * c2.T)).applyfunc(sp.simplify)
    check(Mat3 == sp.zeros(4, 4), "mu=0 D2F rank-3 LDL^T residual nonzero")

    d_sym, e_sym = sp.symbols("d e", nonnegative=True)
    subs_0 = {M_s: 2 * k_s + 2 + d_sym, L: (1 - e_sym) / gam}
    P1_0 = sp.expand(sp.simplify((d1 * 2 * (M_s - k_s - 1)**2 / gam).subs(subs_0)))
    P2_0 = sp.expand(sp.simplify((d2 * 2 * L * (M_s - k_s)**2 * (d1 * 2 * (M_s - k_s - 1)**2 / gam)).subs(subs_0)))
    poly_P1 = sp.Poly(P1_0, k_s, d_sym, e_sym)
    poly_P2 = sp.Poly(P2_0, k_s, d_sym, e_sym)
    check(min(poly_P1.coeffs()) >= 1, "mu=0 P1 has non-positive coeff")
    check(min(poly_P2.coeffs()) >= 1, "mu=0 P2 has non-positive coeff")

    # (b4) mu=0 odd-N middle bridge
    am_0 = m_s / (m_s + 1)
    bm_0 = 1 / (2 * gam * (m_s + 1)**2)
    l2_mid = 1 / (m_s + 1)
    res_0_mid = sp.simplify(
        bm_0 * x0**2 - (gam / 2) * (g1 + s1)**2
        + Qf0_sym(x0, g0, x1, g1, L)
        + l2_mid * Qf0_sym(sp.Integer(0), sp.Integer(0), x0, g0, L)
        + am_0 * Qh_sym(x0, x1, s1)
        + l2_mid * Qh_sym(sp.Integer(0), x1, s1)
        - (1 - L * gam) / (2 * L) * (g1 - g0)**2
        - (gam / 2) * (s1 + g0 - x0 / (gam * (m_s + 1)))**2
        - 1 / (2 * L * (m_s + 1)) * g0**2
    )
    check(res_0_mid == 0, "mu=0 odd-N middle bridge identity failed")

    print(
        "[PASS] 2d. Symbolic Theorem 4 (mu=L isotropic quadratic & direct mu=0 Table 3): "
        f"exact 0 residual; mu=0 P1 ({len(poly_P1.coeffs())} terms >= 1), "
        f"P2 ({len(poly_P2.coeffs())} terms >= 1)"
    )


# ============================================================================
# 3. Full Global Multi-Step Exact Rational PEP Gram-Matrix LDL^T Verification
#    (Pure Python fractions.Fraction — ZERO SymPy, ZERO floats!)
# ============================================================================

def sym_outer_add(S, u, v, coeff):
    """Add coeff * (u v^T + v u^T) / 2 to symmetric matrix S (in-place)."""
    if coeff == 0:
        return
    half = coeff / 2
    n = len(S)
    nz_u = [(i, ui) for i, ui in enumerate(u) if ui != 0]
    nz_v = [(j, vj) for j, vj in enumerate(v) if vj != 0]
    for i, ui in nz_u:
        for j, vj in nz_v:
            val = half * ui * vj
            S[i][j] += val
            S[j][i] += val


def sym_rank1_add(S, u, coeff):
    """Add coeff * (u u^T) to symmetric matrix S (in-place)."""
    if coeff == 0:
        return
    nz = [(i, ui) for i, ui in enumerate(u) if ui != 0]
    for i, ui in nz:
        c_ui = coeff * ui
        for j, uj in nz:
            S[i][j] += c_ui * uj


def exact_rational_ldlt_psd_check(S, label):
    """
    Exact symmetric diagonal-pivoted LDL^T decomposition over Q (Fraction).
    Verifies S is symmetric, finds permutation P, unit lower triangular L, and
    diagonal D >= 0 such that P S P^T == L D L^T identically.
    Raises RuntimeError if any pivot is negative or if a zero diagonal has
    nonzero off-diagonal entries (which would imply indefiniteness).
    """
    n = len(S)
    for i in range(n):
        for j in range(i + 1, n):
            check(S[i][j] == S[j][i], f"{label}: matrix not symmetric at ({i},{j})")

    # Working copy + permutation tracking
    A = [row[:] for row in S]
    perm = list(range(n))
    L = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n

    for k in range(n):
        # Check for negative diagonal immediately
        for i in range(k, n):
            check(A[i][i] >= 0, f"{label}: negative Schur diagonal {A[i][i]} at step {k}, idx {i}")

        # Choose pivot with maximum diagonal entry among k..n-1
        piv = max(range(k, n), key=lambda i: A[i][i])
        if A[piv][piv] == 0:
            # Remaining Schur complement must be identically zero for PSD
            for i in range(k, n):
                for j in range(k, n):
                    check(
                        A[i][j] == 0,
                        f"{label}: zero diagonal with nonzero off-diagonal A[{i}][{j}]={A[i][j]}",
                    )
            break

        if piv != k:
            perm[k], perm[piv] = perm[piv], perm[k]
            A[k], A[piv] = A[piv], A[k]
            for i in range(n):
                A[i][k], A[i][piv] = A[i][piv], A[i][k]
            for j in range(k):
                L[k][j], L[piv][j] = L[piv][j], L[k][j]

        dk = A[k][k]
        D[k] = dk
        for i in range(k + 1, n):
            L[i][k] = A[i][k] / dk
        for i in range(k + 1, n):
            lik = L[i][k]
            if lik == 0:
                continue
            for j in range(i, n):
                val = A[i][j] - lik * A[k][j]
                A[i][j] = val
                A[j][i] = val
        for i in range(k, n):
            A[i][k] = Fraction(0)
            A[k][i] = Fraction(0)

    # Independent exact reconstruction check: L D L^T == P S P^T
    for i in range(n):
        check(D[i] >= 0, f"{label}: negative pivot D[{i}]={D[i]}")
    for i in range(n):
        for j in range(i, n):
            acc = Fraction(0)
            for t in range(min(i, j) + 1):
                if D[t] != 0 and L[i][t] != 0 and L[j][t] != 0:
                    acc += L[i][t] * D[t] * L[j][t]
            orig = S[perm[i]][perm[j]]
            check(acc == orig, f"{label}: LDL^T reconstruction mismatch at ({i},{j})")

    rank = sum(1 for d in D if d > 0)
    return rank


def pep_basis_vectors(N, gam):
    """
    Global PEP basis for N steps of PGM (shifted so x_* = 0, g_* = 0, s_* = 0):
      index 0:          x_0
      indices 1..N+1:   g_0, ..., g_N
      indices N+2..2N+1: s_1, ..., s_N
    Total dimension = 2*N + 2.
    Point labels: 0..N are iterates x_0..x_N; label N+1 is x_*.
    """
    dim = 2 * N + 2
    STAR = N + 1

    def vx(k):
        v = [Fraction(0)] * dim
        if k == STAR:
            return v
        v[0] = Fraction(1)
        for j in range(k):
            v[1 + j] = -gam
            v[N + 2 + j] = -gam
        return v

    def vg(k):
        v = [Fraction(0)] * dim
        if k == STAR:
            return v
        v[1 + k] = Fraction(1)
        return v

    def vs(k):
        v = [Fraction(0)] * dim
        if k == STAR:
            return v
        check(1 <= k <= N, f"s_{k} not in basis (s_0 is never used!)")
        v[N + 2 + (k - 1)] = Fraction(1)
        return v

    return dim, STAR, vx, vg, vs


def add_f_interp(S, f_bal, i, j, weight, vx, vg, mu, L):
    """Add weight * (f_i - f_j - Q_f(i, j)) to dual certificate (so +weight*Q_f enters S)."""
    if weight == 0:
        return
    check(weight > 0, f"Negative f-multiplier ({i},{j}): {weight}")
    f_bal[i] += weight
    f_bal[j] -= weight
    xi, xj = vx(i), vx(j)
    gi, gj = vg(i), vg(j)
    dx = [xi[t] - xj[t] for t in range(len(xi))]
    dg = [gi[t] - gj[t] for t in range(len(gi))]
    # Q_f(i, j) = <g_j, dx> + 1/(2(L-mu)) ||dg||^2 + mu*L/(2(L-mu)) ||dx||^2 - mu/(L-mu) <dg, dx>
    sym_outer_add(S, gj, dx, weight)
    inv_Lm = Fraction(1) / (L - mu)
    sym_rank1_add(S, dg, weight * inv_Lm / 2)
    if mu > 0:
        sym_rank1_add(S, dx, weight * mu * L * inv_Lm / 2)
        sym_outer_add(S, dg, dx, -weight * mu * inv_Lm)


def add_h_interp(S, h_bal, i, j, weight, vx, vs):
    """Add weight * (h_i - h_j - <s_j, x_i - x_j>) to dual certificate (so +weight*Q_h enters S)."""
    if weight == 0:
        return
    check(weight > 0, f"Negative h-multiplier ({i},{j}): {weight}")
    h_bal[i] += weight
    h_bal[j] -= weight
    xi, xj = vx(i), vx(j)
    sj = vs(j)
    dx = [xi[t] - xj[t] for t in range(len(xi))]
    sym_outer_add(S, sj, dx, weight)


def add_dict(d, key, val):
    if val == 0:
        return
    check(val > 0, f"Negative dual multiplier at {key}: {val}")
    d[key] = d.get(key, Fraction(0)) + val


def collect_d2f_lyapunov_duals(lam_f, lam_h, M, num_steps, mu, gam, STAR):
    """Collect pure nonnegative dual multipliers (lam_f, lam_h) for k = 0..num_steps-1."""
    if mu > 0:
        r = 1 - mu * gam
        rM = r**M
        for k in range(num_steps):
            rk = r**k
            Ak = (1 - rk) * (1 - rM) / (rk**2 * (1 - rM / rk))
            lam1 = (1 - rM) * (1 - r * rk) / (r * rk * (rk - rM))
            lam2 = (1 - r) * (1 - rM) / (r * rk * (rk - rM))
            lam3 = (1 - r) * (1 - rM) * (1 - r * rk) / (r * (rk - rM) * (r * rk - rM))
            lh_star = (1 - r) * (1 - rM) * (r * rk * (1 - rk) + (rk - rM)) / (
                r * rk * (rk - rM) * (r * rk - rM)
            )
            add_dict(lam_f, (k, k + 1), lam1)
            add_dict(lam_f, (STAR, k), lam2)
            add_dict(lam_f, (STAR, k + 1), lam3)
            add_dict(lam_h, (k, k + 1), Ak)
            add_dict(lam_h, (STAR, k + 1), lh_star)
    else:
        for k in range(num_steps):
            ak = Fraction(k, M - k)
            lam1 = Fraction(k + 1, M - k)
            lam2 = Fraction(1, M - k)
            lam3 = Fraction(k + 1, (M - k) * (M - k - 1))
            lh_star = Fraction(M, (M - k) * (M - k - 1))
            add_dict(lam_f, (k, k + 1), lam1)
            add_dict(lam_f, (STAR, k), lam2)
            add_dict(lam_f, (STAR, k + 1), lam3)
            add_dict(lam_h, (k, k + 1), ak)
            add_dict(lam_h, (STAR, k + 1), lh_star)


def collect_f0fn2g_duals(lam_f, lam_h, start_idx, steps, scale, mu, gam):
    """Collect pure nonnegative dual multipliers for F0FN2G block."""
    if steps == 0:
        return
    if mu > 0:
        r = 1 - mu * gam
        S_sums = [sum(r**(2 * j) for j in range(k + 1)) for k in range(steps)]
        S_tot = S_sums[steps - 1]
        tau = 2 * mu / (r**(-2 * steps) - 1)
        for j in range(steps):
            k = start_idx + j
            lf_fwd = scale * (2 * r**(2 * (steps - j) - 1) * S_sums[j] / (gam * S_tot))
            lf_bwd = lf_fwd - scale * tau
            add_dict(lam_f, (k, k + 1), lf_fwd)
            add_dict(lam_f, (k + 1, k), lf_bwd)
            if j == 0:
                add_dict(lam_h, (k, k + 1), scale * tau)
            else:
                lh_bwd = scale * (2 * r**(2 * (steps - j)) * S_sums[j - 1] / (gam * S_tot))
                lh_fwd = lh_bwd + scale * tau
                add_dict(lam_h, (k, k + 1), lh_fwd)
                add_dict(lam_h, (k + 1, k), lh_bwd)
    else:
        tau = Fraction(1) / (gam * steps)
        for j in range(steps):
            k = start_idx + j
            lf_fwd = scale * (Fraction(2 * (j + 1), steps) / gam)
            lf_bwd = lf_fwd - scale * tau
            add_dict(lam_f, (k, k + 1), lf_fwd)
            add_dict(lam_f, (k + 1, k), lf_bwd)
            if j == 0:
                add_dict(lam_h, (k, k + 1), scale * tau)
            else:
                lh_bwd = scale * (Fraction(2 * j, steps) / gam)
                lh_fwd = lh_bwd + scale * tau
                add_dict(lam_h, (k, k + 1), lh_fwd)
                add_dict(lam_h, (k + 1, k), lh_bwd)


def collect_contraction_duals(lam_f, lam_h, start_idx, steps, scale, mu, gam):
    """Collect pure nonnegative dual multipliers for residual contraction chain."""
    r = (1 - mu * gam) if mu > 0 else Fraction(1)
    for j in range(steps):
        k = start_idx + j
        w = scale * r**(2 * (steps - 1 - j))
        lf = w * (2 * r / gam)
        lh = w * (2 * r**2 / gam)
        add_dict(lam_f, (k, k + 1), lf)
        add_dict(lam_f, (k + 1, k), lf)
        add_dict(lam_h, (k, k + 1), lh)
        add_dict(lam_h, (k + 1, k), lh)


def certify_pure_global_pep(
    N, mu, L, gam, lam_f, lam_h, c_x0, c_rN, exp_f_bal, exp_h_bal, label
):
    """
    Independently build the pure global (2N+2)x(2N+2) PEP Gram slack matrix
      S = c_x0 * (x_0 x_0^T) - c_rN * (r_N r_N^T) + sum lam_f * Q_f + sum lam_h * Q_h
    directly from the pure multiplier dicts (lam_f, lam_h) with ZERO hidden
    intermediate terms, verify every multiplier >= 0, exact f/h function-value
    balance, and exact rational pivoted LDL^T PSDness over Q.
    """
    dim, STAR, vx, vg, vs = pep_basis_vectors(N, gam)
    S = [[Fraction(0)] * dim for _ in range(dim)]
    f_bal = [Fraction(0)] * (N + 2)
    h_bal = [Fraction(0)] * (N + 2)

    sym_rank1_add(S, vx(0), c_x0)
    if c_rN != 0:
        rN = [vg(N)[t] + vs(N)[t] for t in range(dim)]
        sym_rank1_add(S, rN, -c_rN)

    for (i, j), w in lam_f.items():
        check(w > 0, f"{label}: non-positive lam_f[{(i,j)}]={w}")
        add_f_interp(S, f_bal, i, j, w, vx, vg, mu, L)
    for (i, j), w in lam_h.items():
        check(w > 0, f"{label}: non-positive lam_h[{(i,j)}]={w}")
        add_h_interp(S, h_bal, i, j, w, vx, vs)

    check(f_bal == exp_f_bal, f"{label}: f_bal mismatch {f_bal} != {exp_f_bal}")
    check(h_bal == exp_h_bal, f"{label}: h_bal mismatch {h_bal} != {exp_h_bal}")
    return exact_rational_ldlt_psd_check(S, label)


def verify_global_pep_certificates():
    total_certs = 0
    full_grid = [
        (Fraction(1, 5), Fraction(1), Fraction(1), "std_k1/5"),
        (Fraction(1, 2), Fraction(1), Fraction(1), "std_k1/2"),
        (Fraction(3, 7), Fraction(2), Fraction(1, 2), "std_L2"),
        (Fraction(1, 4), Fraction(1), Fraction(2, 3), "short_2/3"),
        (Fraction(0), Fraction(1), Fraction(1), "mu0_std"),
        (Fraction(0), Fraction(3), Fraction(1, 5), "mu0_short"),
    ]
    ext_d2f_grid = [
        (Fraction(1, 5), Fraction(1), Fraction(7, 6), "ext_d2f_7/6"),
    ]
    ext_f2g_grid = [
        (Fraction(1, 5), Fraction(1), Fraction(7, 5), "ext_f2g_7/5"),
        (Fraction(0), Fraction(1), Fraction(3, 2), "mu0_f2g_3/2"),
    ]

    def run_f0fn2g(N, mu, L, gam, tag):
        r = (1 - mu * gam) if mu > 0 else Fraction(1)
        tau = (2 * mu / (r**(-2 * N) - 1)) if mu > 0 else (Fraction(1) / (gam * N))
        lam_f, lam_h = {}, {}
        collect_f0fn2g_duals(lam_f, lam_h, 0, N, Fraction(1), mu, gam)
        exp = [Fraction(0)] * (N + 2)
        exp[0] = tau
        exp[N] = -tau
        certify_pure_global_pep(N, mu, L, gam, lam_f, lam_h, Fraction(0), Fraction(1), exp, exp, f"F0FN2G({tag},N={N})")

    def run_d2f(N, mu, L, gam, tag):
        STAR = N + 1
        r = (1 - mu * gam) if mu > 0 else Fraction(1)
        lam_f, lam_h = {}, {}
        collect_d2f_lyapunov_duals(lam_f, lam_h, 2 * N, N, mu, gam, STAR)
        c_x0 = (mu / 2) if mu > 0 else (Fraction(1) / (4 * gam * N))
        AN = (r**(-2 * N) - 1) if mu > 0 else Fraction(1)
        exp = [Fraction(0)] * (N + 2)
        exp[STAR] = AN
        exp[N] = -AN
        certify_pure_global_pep(N, mu, L, gam, lam_f, lam_h, c_x0, Fraction(0), exp, exp, f"D2F({tag},N={N})")

    def run_d2g(N, mu, L, gam, tag):
        STAR = N + 1
        r = (1 - mu * gam) if mu > 0 else Fraction(1)
        lam_f, lam_h = {}, {}
        if N % 2 == 0:
            m = N // 2
            collect_d2f_lyapunov_duals(lam_f, lam_h, 2 * m, m, mu, gam, STAR)
            if mu > 0:
                Am_even = r**(-2 * m) - 1
                sc = Am_even**2 / (2 * mu)
                c_x0 = mu / 2
                c_rN = sc
            else:
                Am_even = Fraction(1)
                sc = gam * m
                c_x0 = Fraction(1) / (4 * gam * m)
                c_rN = sc
            collect_f0fn2g_duals(lam_f, lam_h, m, m, sc, mu, gam)
            add_dict(lam_f, (N, STAR), Am_even)
            add_dict(lam_h, (N, STAR), Am_even)
        else:
            m = (N - 1) // 2
            collect_d2f_lyapunov_duals(lam_f, lam_h, N, m, mu, gam, STAR)
            if mu > 0:
                rm = r**m
                rN = r**N
                Am_odd = (1 - rm) * (1 - rN) / (rm**2 * (1 - r * rm)) if m > 0 else Fraction(0)
                al = (1 - rN) / rN
                be = (1 - r) * (1 - rN) / (r * rN)
                l2 = al - Am_odd
                add_dict(lam_f, (m, m + 1), al)
                add_dict(lam_f, (STAR, m), l2)
                add_dict(lam_h, (m, m + 1), Am_odd)
                add_dict(lam_h, (STAR, m + 1), l2)
                if m > 0:
                    tau_m = 2 * mu / (r**(-2 * m) - 1)
                    collect_f0fn2g_duals(lam_f, lam_h, m + 1, m, al / tau_m, mu, gam)
                    collect_contraction_duals(lam_f, lam_h, m + 1, m, be / (2 * mu * r**(2 * m)), mu, gam)
                add_dict(lam_f, (N, STAR), al)
                add_dict(lam_h, (N, STAR), al)
                c_x0 = mu / 2
                c_rN = (r**(-N) - 1)**2 / (2 * mu)
            else:
                am_odd = Fraction(m, m + 1)
                al = Fraction(1)
                l2 = Fraction(1, m + 1)
                add_dict(lam_f, (m, m + 1), al)
                add_dict(lam_f, (STAR, m), l2)
                add_dict(lam_h, (m, m + 1), am_odd)
                add_dict(lam_h, (STAR, m + 1), l2)
                if m > 0:
                    collect_f0fn2g_duals(lam_f, lam_h, m + 1, m, gam * m, mu, gam)
                    collect_contraction_duals(lam_f, lam_h, m + 1, m, gam / 2, mu, gam)
                add_dict(lam_f, (N, STAR), al)
                add_dict(lam_h, (N, STAR), al)
                c_x0 = Fraction(1) / (2 * gam * N)
                c_rN = gam * N / 2
        # Verify exact target ratio c_x0 / c_rN == exact Theorem 3 / Table 3 constant!
        expected_rate = (mu * mu / (r**(-N) - 1)**2) if mu > 0 else (Fraction(1) / (gam * gam * N * N))
        check(c_x0 / c_rN == expected_rate, f"D2G({tag},N={N}) rate ratio mismatch")
        zeros = [Fraction(0)] * (N + 2)
        certify_pure_global_pep(N, mu, L, gam, lam_f, lam_h, c_x0, c_rN, zeros, zeros, f"D2G({tag},N={N})")

    for mu, L, gam, tag in full_grid:
        for N in range(1, 11):
            run_f0fn2g(N, mu, L, gam, tag)
            run_d2f(N, mu, L, gam, tag)
            run_d2g(N, mu, L, gam, tag)
            total_certs += 3

    for mu, L, gam, tag in ext_d2f_grid:
        for N in range(1, 9):
            run_f0fn2g(N, mu, L, gam, tag)
            run_d2f(N, mu, L, gam, tag)
            total_certs += 2
            if N % 2 == 0:
                run_d2g(N, mu, L, gam, tag)
                total_certs += 1

    for mu, L, gam, tag in ext_f2g_grid:
        for N in range(1, 9):
            run_f0fn2g(N, mu, L, gam, tag)
            total_certs += 1
        if mu > 0:
            run_d2f(1, mu, L, gam, tag)
            total_certs += 1

    print(
        f"[PASS] 3. Global multi-step exact rational PEP Gram-matrix LDL^T certification: "
        f"{total_certs} pure global (2N+2)x(2N+2) certificates verified over Q (N=1..10, 0 floats)"
    )


# ============================================================================
# 4. Exact Rational Lower-Bound Witness Verification (All O(N^2) Pairs)
# ============================================================================

def verify_1d_witness_interpolation(xs, gs, fs, ss, hs, mu, L, label):
    """
    Verify EVERY pairwise interpolation inequality I_f(i,j) >= 0 and I_h(i,j) >= 0
    over Q (Fraction) on the exact 1D trajectory including x_*.
    """
    m = len(xs)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            dx = xs[i] - xs[j]
            dg = gs[i] - gs[j]
            if mu < L:
                If = (
                    fs[i] - fs[j] - gs[j] * dx
                    - dg * dg / (2 * (L - mu))
                    - mu * L * dx * dx / (2 * (L - mu))
                    + mu * dg * dx / (L - mu)
                )
                check(If >= 0, f"{label}: I_f({i},{j}) = {If} < 0")
            else:
                # mu == L isotropic quadratic check
                check(dg == L * dx, f"{label}: mu=L gradient linearity violated")
            if ss[j] is not None:
                Ih = hs[i] - hs[j] - ss[j] * dx
                check(Ih >= 0, f"{label}: I_h({i},{j}) = {Ih} < 0")


def verify_lower_bounds():
    cases = [
        (Fraction(1, 5), Fraction(1), Fraction(1), Fraction(3)),
        (Fraction(3, 7), Fraction(2), Fraction(1, 2), Fraction(5, 2)),
        (Fraction(1, 4), Fraction(1), Fraction(2, 3), Fraction(1)),
        (Fraction(1), Fraction(1), Fraction(1, 3), Fraction(2)),   # mu = L
        (Fraction(0), Fraction(1), Fraction(1), Fraction(4)),      # mu = 0
        (Fraction(0), Fraction(3), Fraction(1, 5), Fraction(7, 3)),
    ]
    checked = 0
    for mu, L, gam, R in cases:
        r = 1 - mu * gam
        for N in range(1, 11):
            # --- Witness A: attains exact equality in D2F ---
            c_d2f = (mu * R / (r**(-2 * N) - 1)) if mu > 0 else (R / (2 * gam * N))
            xs = [R]
            for k in range(N):
                y = xs[-1] - gam * (mu * xs[-1] + c_d2f)
                check(y >= 0, f"D2F witness crossed 0 at step {k}")
                xs.append(y)
            # Append x_* = 0
            xs_all = xs + [Fraction(0)]
            gs_all = [mu * x + c_d2f for x in xs_all]
            fs_all = [mu * x * x / 2 + c_d2f * x for x in xs_all]
            # s_k = 0 for k=1..N (since x_k >= 0 and y == x_k), s_* = -c_d2f in partial i_{>=0}(0)
            ss_all = [None] + [Fraction(0)] * N + [-c_d2f]
            hs_all = [Fraction(0)] * (N + 2)
            # Verify optimality condition at x_* = 0 and prox condition at every step
            check(gs_all[-1] + ss_all[-1] == 0, "D2F witness optimality condition failed")
            for k in range(N):
                check(
                    (xs[k] - xs[k + 1]) / gam - gs_all[k] == ss_all[k + 1],
                    "D2F witness prox relation failed",
                )
            verify_1d_witness_interpolation(xs_all, gs_all, fs_all, ss_all, hs_all, mu, L, f"D2F_W(N={N})")
            target_d2f = (mu * R * R / (2 * (r**(-2 * N) - 1))) if mu > 0 else (R * R / (4 * gam * N))
            check(fs_all[N] + hs_all[N] - (fs_all[-1] + hs_all[-1]) == target_d2f, "D2F lower bound mismatch")
            checked += 1

            # --- Witness B: simultaneously attains exact equality in D2G, F2G, and F0FN2G ---
            c_g = (mu * R / (r**(-N) - 1)) if mu > 0 else (R / (gam * N))
            xs = [R]
            for k in range(N):
                y = xs[-1] - gam * (mu * xs[-1] + c_g)
                check(y >= 0, f"D2G/F2G witness negative at step {k}")
                xs.append(y)
            check(xs[N] == 0, "D2G/F2G witness should land at x_N = 0")
            xs_all = xs + [Fraction(0)]
            gs_all = [mu * x + c_g for x in xs_all]
            fs_all = [mu * x * x / 2 + c_g * x for x in xs_all]
            ss_all = [None] + [Fraction(0)] * N + [-c_g]
            hs_all = [Fraction(0)] * (N + 2)
            check(gs_all[-1] + ss_all[-1] == 0, "D2G/F2G witness optimality condition failed")
            for k in range(N):
                check(
                    (xs[k] - xs[k + 1]) / gam - gs_all[k] == ss_all[k + 1],
                    "D2G/F2G witness prox relation failed",
                )
            verify_1d_witness_interpolation(xs_all, gs_all, fs_all, ss_all, hs_all, mu, L, f"G_W(N={N})")
            rN_sq = (gs_all[N] + ss_all[N])**2
            target_d2g = (mu * mu * R * R / (r**(-N) - 1)**2) if mu > 0 else (R * R / (gam * gam * N * N))
            F0_minus_FN = (fs_all[0] + hs_all[0]) - (fs_all[N] + hs_all[N])
            F0_minus_Fs = (fs_all[0] + hs_all[0]) - (fs_all[-1] + hs_all[-1])
            check(F0_minus_FN == F0_minus_Fs, "Witness B should satisfy F(x_N) == F_*")
            target_f2g = (
                (2 * mu / (r**(-2 * N) - 1)) * F0_minus_FN
                if mu > 0
                else (F0_minus_FN / (gam * N))
            )
            check(rN_sq == target_d2g, "D2G lower bound exact equality failed")
            check(rN_sq == target_f2g, "F2G/F0FN2G lower bound exact equality failed")
            checked += 1

    # Proposition 1.3 exact rational counterexamples beyond gamma_crit (using pole-free tau1)
    # (i) mu = 1/5, L = 1, gam = 3/2 in (gamma_crit, 2/L); (ii) mu = 3/5, L = 1, gam = 1/mu = 5/3 (rho = 0)
    for mu_c, L_c, gam_c in [
        (Fraction(1, 5), Fraction(1), Fraction(3, 2)),
        (Fraction(3, 5), Fraction(1), Fraction(5, 3)),
    ]:
        r_c = 1 - mu_c * gam_c
        x0_c = Fraction(1)
        x1_c = x0_c - gam_c * L_c * x0_c
        g1_c = L_c * x1_c
        F0_c = L_c * x0_c * x0_c / 2
        F1_c = L_c * x1_c * x1_c / 2
        tau1_c = 2 * r_c * r_c / (gam_c * (1 + r_c))
        bound_c = tau1_c * (F0_c - F1_c)
        check(g1_c * g1_c > bound_c, f"Proposition 1.3 counterexample failed at mu={mu_c}, gam={gam_c}")

    print(
        f"[PASS] 4. Exact rational lower-bound witnesses: {checked} full O(N^2)-pair "
        "interpolation + exact equality checks passed (plus Proposition 1.3 counterexample)"
    )


def main():
    run_self_audit()
    verify_symbolic_theorem1()
    verify_symbolic_theorem2()
    verify_symbolic_theorem3()
    verify_symbolic_theorem4()
    verify_global_pep_certificates()
    verify_lower_bounds()
    print("\nALL VERIFICATIONS PASSED WITH 0 FLOATS, 0 ASSERTS, AND EXACT 0 RESIDUALS.")


if __name__ == "__main__":
    main()
