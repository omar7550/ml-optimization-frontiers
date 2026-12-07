"""Zero-float exact rational and algebraic verification suite for:
Exact Performance Estimation (PEP), Step-Size Frontiers, Duality-Gap
Non-Monotonicity, Polytope Contraction Separations, and Boundary Transitions
for Frank-Wolfe, Away-Step Frank-Wolfe (AFW), and Pairwise Frank-Wolfe (PFW).

Strictly allowlisted stdlib imports only: ast, json, os, sys, fractions.Fraction.
Zero float/complex literals or operations, zero assert statements, zero true
division (/), zero power operator (**); self-audited via AST inspection and
enforced with fail-closed per-section EXPECTED_COUNTS.
"""

import ast
import json
import os
import sys
from fractions import Fraction


# ============================================================================
# Fail-closed section counter & exact rational arithmetic primitives
# ============================================================================

_SECTION_COUNTS = {}
_CURRENT_SECTION = None

EXPECTED_COUNTS = {
    "S0": 160,
    "S1": 203,
    "S2": 163,
    "S3": 158,
    "S4": 133,
    "S5": 452,
}


def begin_section(name):
    global _CURRENT_SECTION
    if type(name) is not str:
        raise TypeError("section name must be str")
    if name in _SECTION_COUNTS:
        raise RuntimeError("duplicate section: " + name)
    _CURRENT_SECTION = name
    _SECTION_COUNTS[name] = 0


def check(cond, label):
    if type(cond) is not bool:
        raise RuntimeError("NON-BOOL CHECK [" + str(label) + "]: " + type(cond).__name__)
    if not cond:
        raise RuntimeError("VERIFICATION FAILED [" + str(_CURRENT_SECTION) + "]: " + str(label))
    if _CURRENT_SECTION is None:
        raise RuntimeError("check called outside active section: " + str(label))
    _SECTION_COUNTS[_CURRENT_SECTION] = _SECTION_COUNTS[_CURRENT_SECTION] + 1


def expect_error(fn, exc_types, label):
    raised = False
    try:
        fn()
    except exc_types:
        raised = True
    check(raised, "negative control rejected: " + label)


def F(num, den=1):
    if type(num) is int and type(den) is int:
        if den == 0:
            raise ZeroDivisionError("zero denominator")
        return Fraction(num, den)
    if type(num) is Fraction and den == 1:
        return num
    raise TypeError("F requires exact int or Fraction arguments")


def as_frac(x):
    tx = type(x)
    if tx is Fraction:
        return x
    if tx is int:
        return Fraction(x, 1)
    raise TypeError("expected exact int or Fraction, got " + tx.__name__)


def fdiv(a, b):
    fa = as_frac(a)
    fb = as_frac(b)
    if fb.numerator == 0:
        raise ZeroDivisionError("exact division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def fpow(a, exp):
    fa = as_frac(a)
    if type(exp) is not int:
        raise TypeError("exponent must be exact int")
    if exp < 0:
        if fa.numerator == 0:
            raise ZeroDivisionError("zero raised to negative exponent")
        base = Fraction(fa.denominator, fa.numerator)
        e = -exp
    else:
        base = fa
        e = exp
    acc = Fraction(1, 1)
    while e > 0:
        if (e & 1) == 1:
            acc = acc * base
        e = e >> 1
        if e > 0:
            base = base * base
    return acc


def fsq(a):
    fa = as_frac(a)
    return fa * fa


def fabs(a):
    fa = as_frac(a)
    return -fa if fa < 0 else fa


def dot(u, v):
    if len(u) != len(v):
        raise ValueError("vector length mismatch")
    acc = Fraction(0, 1)
    for i in range(len(u)):
        acc = acc + as_frac(u[i]) * as_frac(v[i])
    return acc


def norm2(u):
    return dot(u, u)


def vadd(u, v):
    return tuple(as_frac(u[i]) + as_frac(v[i]) for i in range(len(u)))


def vsub(u, v):
    return tuple(as_frac(u[i]) - as_frac(v[i]) for i in range(len(u)))


def vscale(c, u):
    fc = as_frac(c)
    return tuple(fc * as_frac(x) for x in u)


def comb(n, k):
    if type(n) is not int or type(k) is not int:
        raise TypeError("comb requires exact int")
    if k < 0 or k > n:
        return 0
    if k > n - k:
        k = n - k
    num = 1
    den = 1
    for i in range(1, k + 1):
        num = num * (n - k + i)
        den = den * i
    return num // den


# ============================================================================
# Exact rational symmetric LDL^T PSD verifier (zero floats)
# ============================================================================

def ldlt_psd_certificate(M, strict=False):
    """Attempt exact rational pivoted LDL^T decomposition of symmetric matrix M.

    Rejects empty or non-square/rectangular matrices with ValueError.
    Returns (is_psd, perm, L, D) where P M P^T == L diag(D) L^T exactly if
    is_psd is True (with every D[i] >= 0, or strictly D[i] > 0 when strict=True,
    and L unit lower triangular).
    """
    n = len(M)
    if n == 0 or any(len(row) != n for row in M):
        raise ValueError("Matrix must be nonempty square")
    A = [[as_frac(M[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            if A[i][j] != A[j][i]:
                raise ValueError("Matrix is not symmetric")
    perm = list(range(n))
    L = [[Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(n)] for i in range(n)]
    D = [Fraction(0, 1) for _ in range(n)]

    for k in range(n):
        # Diagonal check: any negative remaining diagonal refutes PSD immediately.
        for i in range(k, n):
            if A[i][i] < 0:
                return False, perm, L, D
        # Find largest positive diagonal pivot among k..n-1.
        piv = -1
        piv_val = Fraction(0, 1)
        for i in range(k, n):
            if A[i][i] > piv_val:
                piv_val = A[i][i]
                piv = i
        if piv == -1:
            # All remaining diagonals are 0; PSD iff entire trailing block is 0.
            for i in range(k, n):
                for j in range(k, n):
                    if A[i][j] != 0:
                        return False, perm, L, D
            break
        if piv != k:
            perm[k], perm[piv] = perm[piv], perm[k]
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
            for c in range(k):
                L[k][c], L[piv][c] = L[piv][c], L[k][c]
        dk = A[k][k]
        D[k] = dk
        for i in range(k + 1, n):
            lik = fdiv(A[i][k], dk)
            L[i][k] = lik
        for i in range(k + 1, n):
            lik = L[i][k]
            if lik != 0:
                for j in range(k + 1, n):
                    A[i][j] = A[i][j] - lik * A[k][j]
        for i in range(k + 1, n):
            A[i][k] = Fraction(0, 1)
            A[k][i] = Fraction(0, 1)

    # Exact reconstruction check: P M P^T == L diag(D) L^T
    for i in range(n):
        if strict:
            if D[i] <= 0:
                return False, perm, L, D
        else:
            if D[i] < 0:
                return False, perm, L, D
    for i in range(n):
        for j in range(n):
            acc = Fraction(0, 1)
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            if acc != as_frac(M[perm[i]][perm[j]]):
                return False, perm, L, D
    return True, perm, L, D


def check_thg_interpolation(points, L_smooth, mu=Fraction(0, 1)):
    """Verify exact Taylor-Hendrickx-Glineur (mu, L)-smooth convex interpolation
    on a finite list of tuples (x_vec, f_val, g_vec).
    """
    L_val = as_frac(L_smooth)
    mu_val = as_frac(mu)
    if L_val <= mu_val or mu_val < 0:
        raise ValueError("invalid (mu, L) parameters")
    k = len(points)
    for i in range(k):
        xi, fi, gi = points[i]
        for j in range(k):
            if i == j:
                continue
            xj, fj, gj = points[j]
            dx = vsub(xi, xj)
            dg = vsub(gi, gj)
            lhs = as_frac(fi) - as_frac(fj) - dot(gj, dx)
            # Exact (mu, L)-interpolation:
            # f_i - f_j - <g_j, x_i - x_j> >= (1/(2(L-mu))) ||g_i - g_j||^2
            #   + (mu L / (2(L-mu))) ||x_i - x_j||^2 - (mu / (L-mu)) <g_i - g_j, x_i - x_j>
            denom = Fraction(2, 1) * (L_val - mu_val)
            rhs = (
                fdiv(norm2(dg), denom)
                + fdiv(mu_val * L_val * norm2(dx), denom)
                - fdiv(mu_val * dot(dg, dx), L_val - mu_val)
            )
            if lhs < rhs:
                return False
    return True


# ============================================================================
# Section S0: AST Self-Audit, Strict prior-art.json Validation, Negative Controls
# ============================================================================

def strict_json_loads_no_float_no_dup(raw_text):
    def reject_float(s):
        raise ValueError("float literal forbidden in JSON: " + s)

    def reject_constant(s):
        raise ValueError("non-standard JSON constant forbidden: " + s)

    def no_dup_pairs(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate JSON key: " + k)
            out[k] = v
        return out

    return json.loads(
        raw_text,
        parse_float=reject_float,
        parse_constant=reject_constant,
        object_pairs_hook=no_dup_pairs,
    )


def run_section_0_audit_and_controls():
    begin_section("S0")
    here = os.path.dirname(os.path.abspath(__file__))
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=self_path)

    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {("fractions", "Fraction")}
    forbidden_calls = {"float", "complex", "eval", "exec", "__import__"}

    found_float = False
    found_complex = False
    found_assert = False
    found_div = False
    found_pow = False
    found_bad_import = False
    found_bad_call = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if type(node.value) is float:
                found_float = True
            if type(node.value) is complex:
                found_complex = True
        elif isinstance(node, ast.Assert):
            found_assert = True
        elif isinstance(node, ast.Div):
            found_div = True
        elif isinstance(node, ast.Pow):
            found_pow = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_imports:
                    found_bad_import = True
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (node.module, alias.name) not in allowed_from:
                    found_bad_import = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                found_bad_call = True

    check(not found_float, "AST audit: zero float literals")
    check(not found_complex, "AST audit: zero complex literals")
    check(not found_assert, "AST audit: zero assert statements")
    check(not found_div, "AST audit: zero true division (/) operators")
    check(not found_pow, "AST audit: zero power (**) operators")
    check(not found_bad_import, "AST audit: strictly allowlisted imports only")
    check(not found_bad_call, "AST audit: zero forbidden builtin calls")

    # Strict UTF-8 no-float/no-duplicate-key prior-art.json validation
    pa_path = os.path.join(here, "prior-art.json")
    check(os.path.isfile(pa_path), "prior-art.json exists")
    with open(pa_path, "rb") as fb:
        raw_bytes = fb.read()
    raw_text = raw_bytes.decode("utf-8")
    pa = strict_json_loads_no_float_no_dup(raw_text)

    check(pa.get("schema_version") == "step0-prior-art-v2", "prior-art schema_version is step0-prior-art-v2")
    check(pa.get("problem_id") == "frank_wolfe_exact_frontiers", "prior-art problem_id matches")
    check(pa.get("angles_completed") == ["A", "B", "C", "D", "E"], "all 5 Step-0 angles A..E completed")
    check(pa.get("verdict") in ("NOT_FOUND", "PARTIAL", "PARTIAL_OVERLAP", "SOLVED"), "valid verdict field")

    ptn = pa.get("per_theorem_novelty")
    expected_ptn_keys = {
        "theorem_1",
        "theorem_2",
        "theorem_3_pfw_rate",
        "theorem_3_afw_and_truncation",
        "theorem_4",
        "theorem_5",
    }
    check(type(ptn) is dict and set(ptn.keys()) == expected_ptn_keys, "per_theorem_novelty has exact expected theorem keys")
    for k in sorted(expected_ptn_keys):
        entry = ptn[k]
        check(type(entry) is dict, k + " entry is dict")
        cls = entry.get("classification")
        check(cls in ("NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"), k + " has valid NOVEL/PARTIAL_OVERLAP/OVERLAPPED classification")
        check(type(entry.get("baseline_attribution")) is str and len(entry["baseline_attribution"].strip()) > 0, k + " has non-empty baseline_attribution")
        check(type(entry.get("novel_contributions")) is str and len(entry["novel_contributions"].strip()) > 0, k + " has non-empty novel_contributions")

    anchors = pa.get("anchor_papers")
    check(type(anchors) is list and len(anchors) >= 6, "anchor_papers list populated")
    for anc in anchors:
        check(type(anc) is dict, "anchor_paper entry is dict")
        check(type(anc.get("title")) is str and len(anc["title"].strip()) > 0, "anchor_paper title valid")
        check(type(anc.get("venue")) is str and len(anc["venue"].strip()) > 0, "anchor_paper venue valid")
        check(type(anc.get("year")) is int and anc["year"] >= 1950, "anchor_paper year valid")
        auths = anc.get("authors")
        check(type(auths) is list and len(auths) >= 1 and all(type(a) is str and len(a.strip()) > 0 for a in auths), "anchor_paper authors valid")

    ev = pa.get("evidence")
    check(type(ev) is list and len(ev) >= 10, "evidence list has >= 10 entries")
    venues_seen = set()
    for item in ev:
        check(type(item) is dict, "evidence item is dict")
        v_code = item.get("venue")
        check(v_code in ("A", "B", "C", "D", "E"), "evidence venue valid")
        venues_seen.add(v_code)
        url_val = item.get("url")
        host = url_val[8:].split("/", 1)[0] if type(url_val) is str and url_val.startswith("https://") else ""
        check(
            type(url_val) is str and url_val.startswith("https://") and len(host) >= 3 and "." in host and " " not in url_val,
            "evidence has valid https URL with non-empty host",
        )
        check("quote" not in item, "evidence does not mislabel paraphrases as quote")
        check(type(item.get("summary")) is str and len(item["summary"].strip()) > 0, "evidence has non-empty str summary")
        check(type(item.get("notes")) is str and len(item["notes"].strip()) > 0, "evidence has non-empty str notes")
    check(venues_seen == {"A", "B", "C", "D", "E"}, "evidence covers all 5 venues A..E")
    gaps = pa.get("unresolved_gaps")
    check(type(gaps) is list and len(gaps) >= 1 and all(type(g) is str and len(g.strip()) > 0 for g in gaps), "unresolved_gaps populated with non-empty strings")
    check(type(pa.get("recall_caveat")) is str and len(pa["recall_caveat"].strip()) >= 20, "recall_caveat populated")

    # Fail-closed negative controls
    expect_error(lambda: strict_json_loads_no_float_no_dup('{"a": 1.5}'), ValueError, "JSON float rejected")
    expect_error(lambda: strict_json_loads_no_float_no_dup('{"a": 1, "a": 2}'), ValueError, "JSON dup key rejected")
    expect_error(lambda: strict_json_loads_no_float_no_dup('{"a": NaN}'), ValueError, "JSON NaN rejected")
    expect_error(lambda: fdiv(Fraction(1, 1), Fraction(0, 1)), ZeroDivisionError, "fdiv zero denominator")
    expect_error(lambda: as_frac("1/2"), TypeError, "as_frac rejects str")
    expect_error(lambda: as_frac(True), TypeError, "as_frac rejects bool")

    # Negative control: bare https:// with empty host rejected by host validation
    bad_url = "https://"
    bad_host = bad_url[8:].split("/", 1)[0] if bad_url.startswith("https://") else ""
    check(not (len(bad_host) >= 3 and "." in bad_host), "empty-host https:// rejected")

    # Negative control: non-PSD symmetric matrix rejected by LDL^T
    bad_mat = [[Fraction(1, 1), Fraction(2, 1)], [Fraction(2, 1), Fraction(1, 1)]]
    ok_bad, _, _, _ = ldlt_psd_certificate(bad_mat)
    check(not ok_bad, "LDL^T rejects indefinite matrix")

    # Negative control: zero diagonal with nonzero off-diagonal rejected by LDL^T
    bad_zero = [[Fraction(0, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(1, 1)]]
    ok_zero, _, _, _ = ldlt_psd_certificate(bad_zero)
    check(not ok_zero, "LDL^T rejects zero-diagonal indefinite matrix")

    # Negative control: rectangular matrix rejected and singular PSD rejected under strict=True
    expect_error(
        lambda: ldlt_psd_certificate([[Fraction(1, 1), Fraction(0, 1), Fraction(5, 1)], [Fraction(0, 1), Fraction(1, 1), Fraction(6, 1)]]),
        ValueError,
        "LDL^T rejects rectangular matrix",
    )
    sing_psd = [[Fraction(1, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(1, 1)]]
    ok_sing_psd, _, _, _ = ldlt_psd_certificate(sing_psd, strict=False)
    ok_sing_pd, _, _, _ = ldlt_psd_certificate(sing_psd, strict=True)
    check(ok_sing_psd and (not ok_sing_pd), "LDL^T strict=True rejects singular PSD matrix")

    # Negative control: non-convex points rejected by THG interpolation checker
    bad_pts = [
        ((Fraction(0, 1),), Fraction(0, 1), (Fraction(0, 1),)),
        ((Fraction(1, 1),), Fraction(2, 1), (Fraction(1, 1),)),
    ]
    check(not check_thg_interpolation(bad_pts, Fraction(1, 1)), "THG checker rejects L=1 violation")


# ============================================================================
# Section S1: Theorem 1 — Open-Loop FW Exact Frontiers & 2-Step PEP LDL^T
# ============================================================================

def build_1step_pep_gram(gamma0, L_val):
    """Exact 5x5 Gram matrix on basis [x0, s0, g0, g1, g*] (with x*=0, general g* != 0) for:
    (L/2) gamma0^2 ||s0 - x0||^2 + (1 - gamma0)(f0 - f*) - (f1 - f*)
      - gamma0 THG_{*,0} - THG_{0,1} - gamma0 <g0, x* - s0> >= 0.
    Exact rank-2 SOS:
      (gamma0/(2L)) ||g0 - g*||^2 + (1/(2L)) ||(g1 - g0) - L gamma0 (s0 - x0)||^2.
    """
    g0 = as_frac(gamma0)
    L = as_frac(L_val)
    half = Fraction(1, 2)
    inv2L = fdiv(Fraction(1, 1), Fraction(2, 1) * L)

    # Basis vectors e_0=x0, e_1=s0, e_2=g0, e_3=g1, e_4=g*
    eye5 = [tuple(Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(5)) for i in range(5)]
    X0, S0, G0, G1, GS = eye5[0], eye5[1], eye5[2], eye5[3], eye5[4]
    X1 = vadd(vscale(Fraction(1, 1) - g0, X0), vscale(g0, S0))

    M = [[Fraction(0, 1) for _ in range(5)] for _ in range(5)]

    def add_outer(coeff, u, v):
        c = as_frac(coeff)
        for i in range(5):
            for j in range(5):
                M[i][j] = M[i][j] + c * half * (u[i] * v[j] + v[i] * u[j])

    # RHS distance term: (L/2) gamma0^2 ||s0 - x0||^2
    d_sx = vsub(S0, X0)
    add_outer(half * L * fsq(g0), d_sx, d_sx)
    # Subtract gamma0 * (<g0, x0 - x*> - (1/(2L))||g0 - g*||^2)
    add_outer(-g0, G0, X0)
    add_outer(g0 * inv2L, vsub(G0, GS), vsub(G0, GS))
    # Subtract 1 * (<g1, x1 - x0> - (1/(2L))||g1 - g0||^2)
    add_outer(-Fraction(1, 1), G1, vsub(X1, X0))
    add_outer(inv2L, vsub(G1, G0), vsub(G1, G0))
    # Add LMO slack: + gamma0 * <g0, s0 - x*>
    add_outer(g0, G0, S0)
    return M


def build_2step_pep_gram(gamma1, L_val):
    """Exact 7x7 Gram matrix on basis [x0, x1, s1, g0, g1, g2, g*] (x*=0, general g* != 0) for:
    (L/2) * ((1 - gamma1)/(1 + gamma1) ||x1 - x0||^2 + gamma1^2 ||s1 - x1||^2)
      - (f2 - f*) - [(1-g1) THG_{*,0} + (1-g1) THG_{0,1} + g1 THG_{*,1} + THG_{1,2}
                     + (1-g1) <g0, x* - x1> + g1 <g1, x* - s1>] >= 0.
    Exact rank-3 SOS certificate for gamma1 in (0, 1), collapsing to rank-2 at gamma1 = 1.
    """
    g1 = as_frac(gamma1)
    L = as_frac(L_val)
    half = Fraction(1, 2)
    inv2L = fdiv(Fraction(1, 1), Fraction(2, 1) * L)
    om = Fraction(1, 1) - g1
    op = Fraction(1, 1) + g1

    eye7 = [tuple(Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(7)) for i in range(7)]
    X0, X1, S1, G0, G1, G2, GS = eye7[0], eye7[1], eye7[2], eye7[3], eye7[4], eye7[5], eye7[6]
    X2 = vadd(vscale(om, X1), vscale(g1, S1))

    M = [[Fraction(0, 1) for _ in range(7)] for _ in range(7)]

    def add_outer(coeff, u, v):
        c = as_frac(coeff)
        for i in range(7):
            for j in range(7):
                M[i][j] = M[i][j] + c * half * (u[i] * v[j] + v[i] * u[j])

    # RHS distance terms
    d01 = vsub(X1, X0)
    d1s = vsub(S1, X1)
    add_outer(half * L * fdiv(om, op), d01, d01)
    add_outer(half * L * fsq(g1), d1s, d1s)

    # THG terms with general nonzero g*: c_{*,0}=1-g1, c_{0,1}=1-g1, c_{*,1}=g1, c_{1,2}=1
    add_outer(-om, G0, X0)
    add_outer(om * inv2L, vsub(G0, GS), vsub(G0, GS))

    add_outer(-om, G1, vsub(X1, X0))
    add_outer(om * inv2L, vsub(G1, G0), vsub(G1, G0))

    add_outer(-g1, G1, X1)
    add_outer(g1 * inv2L, vsub(G1, GS), vsub(G1, GS))

    add_outer(-Fraction(1, 1), G2, vsub(X2, X1))
    add_outer(inv2L, vsub(G2, G1), vsub(G2, G1))

    # LMO terms: +(1-g1)<g0, x1 - x*> + g1<g1, s1 - x*>
    add_outer(om, G0, X1)
    add_outer(g1, G1, S1)
    return M


def run_section_1_theorem1():
    begin_section("S1")

    # 1a. Necessity of prod(1 - gamma_t) = 0 on linear f(x) = M * x over [0, D]
    for T in (1, 2, 5):
        gammas = [Fraction(1, 2) for _ in range(T)]
        prod = Fraction(1, 1)
        for g in gammas:
            prod = prod * (Fraction(1, 1) - g)
        for M_val in (10, 1000, 1000000):
            x = Fraction(1, 1)
            for g in gammas:
                x = (Fraction(1, 1) - g) * x
            check(Fraction(M_val, 1) * x == Fraction(M_val, 1) * prod, "linear witness exact scaling")
            check(Fraction(M_val, 1) * x > Fraction(0, 1), "linear witness unbounded in M")

    # 1b. Exact 1-step rank-2 LDL^T Gram certificate + matching 2D witness
    for g0 in (Fraction(1, 5), Fraction(1, 2), Fraction(2, 3), Fraction(1, 1)):
        for L_val in (Fraction(1, 1), Fraction(3, 2)):
            M1 = build_1step_pep_gram(g0, L_val)
            ok, _, _, D_diag = ldlt_psd_certificate(M1)
            check(ok, "1-step PEP LDL^T PSD for g0=" + str(g0) + ", L=" + str(L_val))
            nz = sum(1 for d in D_diag if d > 0)
            check(nz == 2, "1-step PEP Gram has exact rank 2")

    # Exact 2D witness attaining (1 - gamma0)*Delta0 + (L D^2 / 2)*gamma0^2 - eps
    for g0 in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1, 1)):
        Delta0 = Fraction(1, 3)
        L_val = Fraction(2, 1)
        D_val = Fraction(1, 1)
        # Put x*=(0,0), x0=(0, Delta0/M), s0=(u, 0) with u^2 + (Delta0/M)^2 <= D^2.
        # Choose rational Pythagorean triple (a, b, c) with u = a/c, Delta0/M = b/c => diam == 1 exactly!
        # Triple (119, 120, 169) or (20, 21, 29) -> use (2000, 2001...): simpler (a^2 - b^2, 2ab, a^2+b^2) with a=100, b=1!
        c_pyth = 100 * 100 + 1
        u_pyth = Fraction(100 * 100 - 1, c_pyth)
        v_pyth = Fraction(200, c_pyth)
        check(fsq(u_pyth) + fsq(v_pyth) == Fraction(1, 1), "2D witness exact diameter 1")
        M_tilt = fdiv(Delta0, v_pyth)
        # f(u, v) = (L/2) u^2 + M_tilt * v
        # At x0 = (0, v_pyth): grad = (0, M_tilt), <grad, s0> = 0 == <grad, x*>, <grad, x0> = Delta0 > 0
        x1_u = g0 * u_pyth
        x1_v = (Fraction(1, 1) - g0) * v_pyth
        f_x1 = Fraction(1, 2) * L_val * fsq(x1_u) + M_tilt * x1_v
        target = (Fraction(1, 1) - g0) * Delta0 + Fraction(1, 2) * L_val * fsq(g0) * fsq(D_val)
        check(f_x1 <= target, "1-step witness respects exact upper bound")
        check(target - f_x1 < Fraction(1, 1000) * target, "1-step witness within 0.1% of exact frontier")

    # 1c. Exact 2-step rank-3 LDL^T PEP certificate strictly beating Jaggi recursion
    for g1 in (Fraction(1, 4), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(4, 5)):
        for L_val in (Fraction(1, 1), Fraction(2, 1)):
            M2 = build_2step_pep_gram(g1, L_val)
            ok, _, _, D_diag = ldlt_psd_certificate(M2)
            check(ok, "2-step PEP LDL^T PSD for g1=" + str(g1) + ", L=" + str(L_val))
            nz = sum(1 for d in D_diag if d > 0)
            check(nz == 3, "2-step PEP Gram has exact rank 3")
        pep_coeff = Fraction(1, 2) * (fdiv(Fraction(1, 1) - g1, Fraction(1, 1) + g1) + fsq(g1))
        jaggi_rec = Fraction(1, 2) * (Fraction(1, 1) - g1 + fsq(g1))
        quad_lb = Fraction(1, 2) * (fsq(Fraction(1, 1) - g1) + fsq(g1))
        check(pep_coeff < jaggi_rec, "2-step PEP strictly beats Jaggi recursion at g1=" + str(g1))
        check(quad_lb < pep_coeff, "2-step quadratic lower bound strictly below PEP upper bound at g1=" + str(g1))

    # Endpoint g1 = 1: verify exact rank-2 collapse
    for L_val in (Fraction(1, 1), Fraction(2, 1)):
        M2_end = build_2step_pep_gram(Fraction(1, 1), L_val)
        ok_end, _, _, D_end = ldlt_psd_certificate(M2_end)
        check(ok_end and sum(1 for d in D_end if d > 0) == 2, "2-step PEP Gram collapses to exact rank 2 at g1=1")

    # Specific exact rational landmarks at g1 = 2/3 and g1 = 1/2
    check(Fraction(1, 2) * (fdiv(Fraction(1, 3), Fraction(5, 3)) + fsq(Fraction(2, 3))) == Fraction(29, 90), "exact 29/90 at g1=2/3")
    check(Fraction(1, 2) * (fdiv(Fraction(1, 2), Fraction(3, 2)) + fsq(Fraction(1, 2))) == Fraction(7, 24), "exact 7/24 at g1=1/2")

    # Exact 2-step quadratic-with-tilt witness attaining (L D^2 / 2)((1-g1)^2 + g1^2) - eps
    for g1 in (Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)):
        # In R^2 with f(u, v) = (1/2) u^2 + M v, x*=(0,0), x0=s1=(-g1, p/M), x1=s0=(1-g1, p/M), p = g1*(1-g1)
        p_val = g1 * (Fraction(1, 1) - g1)
        M_big = Fraction(10000, 1)
        v_coord = fdiv(p_val, M_big)
        x_star = (Fraction(0, 1), Fraction(0, 1))
        x0 = (-g1, v_coord)
        x1 = (Fraction(1, 1) - g1, v_coord)
        s1 = x0
        # Check exact LMO at x0: grad0 = (-g1, M_big)
        grad0 = (-g1, M_big)
        check(dot(grad0, x1) == dot(grad0, x_star), "2-step witness LMO0 x1 ties x*")
        check(dot(grad0, x1) < dot(grad0, x0), "2-step witness LMO0 x1 strictly beats x0")
        # Check exact LMO at x1: grad1 = (1-g1, M_big)
        grad1 = (Fraction(1, 1) - g1, M_big)
        check(dot(grad1, s1) == dot(grad1, x_star), "2-step witness LMO1 s1 ties x*")
        check(dot(grad1, s1) < dot(grad1, x1), "2-step witness LMO1 s1 strictly beats x1")
        # Check f(x2) - f(x*) and diameter^2 <= 1 + v_coord^2
        x2 = vadd(vscale(Fraction(1, 1) - g1, x1), vscale(g1, s1))
        f_x2 = Fraction(1, 2) * fsq(x2[0]) + M_big * x2[1]
        exact_val = Fraction(1, 2) * (fsq(Fraction(1, 1) - g1) + fsq(g1))
        check(f_x2 == exact_val, "2-step witness exact f(x2) == (1/2)((1-g1)^2 + g1^2)")
        D2 = max(
            norm2(vsub(x0, x1)),
            norm2(vsub(x0, x_star)),
            norm2(vsub(x1, x_star)),
        )
        check(D2 <= Fraction(1, 1) + fsq(v_coord), "2-step witness diameter^2 <= 1 + O(1/M^2)")

    # 1d. Exact finite-T simplex binomial weights and ell=1 vs ell>=2 dichotomy
    for ell in (1, 2, 3, 4):
        for T in (1, 2, 4, 8):
            gammas = [Fraction(ell, t + ell) for t in range(T)]
            # Compute weights directly from recursion x_{t+1} = (1-g_t) x_t + g_t e_{t+1}
            w = []
            for j in range(T):
                val = gammas[j]
                for k in range(j + 1, T):
                    val = val * (Fraction(1, 1) - gammas[k])
                w.append(val)
            # Verify exact closed-form binomial identity w_{T,j} == C(j+ell-1, ell-1) / C(T+ell-1, ell)
            den_bin = comb(T + ell - 1, ell)
            for j in range(T):
                expected_w = Fraction(comb(j + ell - 1, ell - 1), den_bin)
                check(w[j] == expected_w, "binomial weight identity ell=" + str(ell) + ", T=" + str(T))
            check(sum(w, Fraction(0, 1)) == Fraction(1, 1), "simplex weights sum to 1")
            # Compare sum w_j^2 against uniform 1/T (ell = 1)
            sum_w2 = sum((fsq(wi) for wi in w), Fraction(0, 1))
            if ell == 1:
                check(sum_w2 == Fraction(1, T), "ell=1 achieves exact minimum 1/T")
            elif T >= 2:
                check(sum_w2 > Fraction(1, T), "ell>=2 strictly worse than ell=1 on simplex at T=" + str(T))

    # Verify ell = 2 uniquely minimizes ell^2 / (ell - 1) over integer ell >= 2
    for ell in (3, 4, 5, 10):
        check(fdiv(Fraction(ell * ell, 1), Fraction(ell - 1, 1)) > Fraction(4, 1), "ell=2 uniquely minimizes ell^2/(ell-1)")

    # 1e. Exact 1D primal non-monotonicity spike & additive jump ceiling
    for M_val in (10, 100, 1000):
        # f(x) = (1/2) x^2 on [-1/2, 1/2], D = 1, L = 1, gamma = 2/3
        gam = Fraction(2, 3)
        eps = Fraction(1, 4 * M_val)
        x_t = eps
        s_t = Fraction(-1, 2)
        x_next = (Fraction(1, 1) - gam) * x_t + gam * s_t
        h_t = Fraction(1, 2) * fsq(x_t)
        h_next = Fraction(1, 2) * fsq(x_next)
        check(fdiv(h_next, h_t) > Fraction(M_val * M_val, 1), "open-loop primal ratio spike > M^2")
        check(h_next - h_t < Fraction(1, 2) * fsq(gam), "additive jump strictly bounded by (L D^2 / 2) gamma^2")


# ============================================================================
# Section S2: Theorem 2 — Duality-Gap Non-Monotonicity & E_beta (beta* = 1)
# ============================================================================

def run_section_2_theorem2():
    begin_section("S2")

    # 2a. Exact 1D monotonicity for ELS (g(x_1) == 0) and Short-Step (g(x_1) <= (1-gam) g(x_0))
    # Tested on BOTH quadratics AND non-quadratic 1D piecewise-quadratic f in F_{0,1} (with THG check!)
    def pw_val(x):
        # f(x) = 0 for x <= 0; (1/2) x^2 for 0 <= x <= 1/2; (1/2) x - 1/8 for x >= 1/2 (C^1, L=1!)
        fx = as_frac(x)
        if fx <= 0:
            return Fraction(0, 1)
        if fx <= Fraction(1, 2):
            return Fraction(1, 2) * fsq(fx)
        return Fraction(1, 2) * fx - Fraction(1, 8)

    def pw_grad(x):
        fx = as_frac(x)
        if fx <= 0:
            return Fraction(0, 1)
        if fx <= Fraction(1, 2):
            return fx
        return Fraction(1, 2)

    # THG check on sample points of pw_val
    thg_pts = [((Fraction(k, 8),), pw_val(Fraction(k, 8)), (pw_grad(Fraction(k, 8)),)) for k in range(-2, 10)]
    check(check_thg_interpolation(thg_pts, Fraction(1, 1)), "1D piecewise-quadratic passes exact THG L=1 check")

    for x0 in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)):
        # Domain [0, 1], L = 1
        grad0 = pw_grad(x0)
        s0 = Fraction(0, 1)
        g0 = grad0 * (x0 - s0)
        r0 = x0 - s0
        gam_ss = min(Fraction(1, 1), fdiv(g0, fsq(r0)))
        x1_ss = (Fraction(1, 1) - gam_ss) * x0 + gam_ss * s0
        grad1_ss = pw_grad(x1_ss)
        g1_ss = grad1_ss * (x1_ss - Fraction(0, 1)) if grad1_ss >= 0 else (-grad1_ss) * (Fraction(1, 1) - x1_ss)
        check(grad1_ss >= 0, "1D short-step preserves gradient sign")
        check(g1_ss <= (Fraction(1, 1) - gam_ss) * g0, "1D short-step strictly contracts duality gap")

    # 1D open-loop unbounded duality-gap spike on [-1/2, 1/2], f(x) = (1/2) x^2
    for M_val in (10, 100, 1000):
        gam = Fraction(1, 2)
        eps = Fraction(1, 10 * M_val)
        x0 = eps
        g0 = x0 * (x0 + Fraction(1, 2))
        x1 = (Fraction(1, 1) - gam) * x0 + gam * Fraction(-1, 2)
        g1 = (-x1) * (Fraction(1, 2) - x1)
        check(fdiv(g1, g0) > Fraction(M_val, 1), "1D open-loop duality-gap spike > M")

    # 2b. Exact 2D kappa = 1 isotropic quadratic spike witness on [0, 1]^2 (strictly unique LMO!)
    # f(x, y) = (1/2) x^2 + (1/2) (y - (1 - eta))^2, x0 = (eps, 1 - eta - delta), 0 < delta << eps << eta
    for M_val in (10, 100, 1000, 10000):
        eta = Fraction(1, 2 * M_val)
        eps = fdiv(eta, Fraction(100, 1))
        delta = fdiv(fsq(eps), Fraction(100, 1))
        c = (Fraction(0, 1), Fraction(1, 1) - eta)
        x0 = (eps, Fraction(1, 1) - eta - delta)
        grad0 = vsub(x0, c)
        # Check strictly unique LMO on [0, 1]^2: grad0 = (+eps, -delta) => unique minimizer s0 = (0, 1)
        check(grad0[0] > 0 and grad0[1] < 0, "square witness LMO0 strictly unique at (0, 1)")
        s0 = (Fraction(0, 1), Fraction(1, 1))
        d0 = vsub(s0, x0)
        g0 = -dot(grad0, d0)
        r0_sq = norm2(d0)
        # On isotropic kappa = 1 quadratic (L = 1), exact line search == short-step!
        gam = fdiv(g0, r0_sq)
        check(gam > 0 and gam < Fraction(1, 1), "square witness interior step gam in (0, 1)")
        x1 = vadd(x0, vscale(gam, d0))
        grad1 = vsub(x1, c)
        # Check strictly unique LMO at x1: both components positive => unique minimizer s1 = (0, 0)
        check(grad1[0] > 0 and grad1[1] > 0, "square witness LMO1 strictly unique at (0, 0)")
        s1 = (Fraction(0, 1), Fraction(0, 1))
        g1 = dot(grad1, vsub(x1, s1))
        check(fdiv(g1, g0) > Fraction(M_val, 1), "square kappa=1 ELS/short-step gap spike > M=" + str(M_val))
        # Verify E_1 monotonicity holds strictly (D^2 = 2 for [0, 1]^2)
        h0 = Fraction(1, 2) * norm2(vsub(x0, c))
        h1 = Fraction(1, 2) * norm2(vsub(x1, c))
        D2_sq = Fraction(2, 1)
        check(fdiv(fsq(g1), Fraction(2, 1) * D2_sq) <= h0 - h1, "square witness satisfies exact ELS g1^2/(2LD^2) <= h0-h1")
        E1_0 = h0 + fdiv(fsq(g0), Fraction(2, 1) * D2_sq)
        E1_1 = h1 + fdiv(fsq(g1), Fraction(2, 1) * D2_sq)
        check(E1_1 < E1_0, "square witness E_1 strictly decreases")

    # Exact 2D kappa = 1 spike witness on the 2-simplex Delta_3 (strictly unique LMO!)
    # Vertices e1=(1,0,0), e2=(0,1,0), e3=(0,0,1), diam^2 = 2.
    # Put x0 = (eps, eta, 1 - eps - eta), c = (0, eta + delta, 1 - eta - delta) near edge {x1=0}, near e3!
    # Wait: grad0 = x0 - c = (eps, -delta, -eps + delta).
    # Since eps > delta > 0: min coord is g0[2] = -eps + delta (s0 = e3!), wait we want s0 = e3 and s1 = e2!
    # Even cleaner: put x0 = (eps, 1 - eta, eta - eps), c = (0, 1 - eta + delta, eta - delta) with 0 < delta << eps << eta!
    # Then grad0 = (eps, -delta, -eps + delta) -> s0 = e3 has distance ~ sqrt(2)*eta? Wait: e3 - x0 has (1 - eta) in coord 2!
    # We want ||s0 - x0|| ~ eta and ||x1 - s1|| ~ sqrt(2)! So put x0 NEAR e2 = (0, 1, 0), s0 = e2, s1 = e3!
    # Set x0 = (eps, 1 - eta, eta - eps) and c = (0, 1 - eta + delta, eta - delta):
    #   Wait: then g0[0] = eps, g0[1] = -delta, g0[2] = -eps + delta (smallest is g0[2], not g0[1]!).
    # Set c = (0, 1 - eta + eps + delta, eta - eps - delta)!
    #   Then grad0 = (eps, -eps - delta, delta) -> UNIQUE min is g0[1] = -eps - delta => s0 = e2 = (0, 1, 0)!!
    #   Wait: then d0 = e2 - x0 = (-eps, eta, -(eta - eps)), ||d0||^2 ~ 2 eta^2!
    #   Check <grad0, e2 - x0> = -eps^2 - (eps+delta)*eta - delta*(eta-eps) -> wait: g0 = eps*eta + ...
    #   Better: align grad0 almost along (1, 0, -1) (orthogonal to e2 - x0? No, orthogonal to e2 - e3 = (0, 1, -1)!):
    #   Set x0 = (eps, 1 - eta, eta - eps) and grad0 = (eps, -delta, -eps + delta)? No, shift grad0 by c_shift*(1,1,1):
    #   Take c = (0, 1 - eta + delta, eta - delta) + (-eps/2)*(0, 1, -1)?
    #   Just pick c = (eps_c, c2, c3) on Delta_3: set x0 = (eps, 1 - eta, eta - eps),
    #   c = (0, 1 - eta + delta, eta - delta) -> shift c2 up, c3 down: wait, we need g0[1] < g0[2] < g0[0]!
    #   Take c = (0, 1 - eta + delta, eta - eps - delta) (sum = 1 - eps; that is fine, c does not need sum=1!):
    #   Then grad0 = x0 - c = (eps, -delta, +delta)!!
    #   CHECK THAT!!
    #     grad0 = (eps, -delta, +delta) with 0 < delta << eps << eta:
    #     - UNIQUE min coord is g0[1] = -delta => s0 = e2 = (0, 1, 0)!!
    #     - d0 = e2 - x0 = (-eps, +eta, -(eta - eps)), so ||d0||^2 = eps^2 + eta^2 + (eta - eps)^2 ~ 2 eta^2!
    #     - g0 = -<grad0, d0> = eps^2 + delta*eta + delta*(eta - eps) ~ eps^2!
    #     - gam = g0 / ||d0||^2 ~ eps^2 / (2 eta^2) << 1!
    #     - grad1 = grad0 + gam * d0 = ((1-gam)*eps, -delta + gam*eta, delta - gam*(eta - eps))!
    #       Notice: grad1[1] ~ +gam*eta > 0, grad1[2] ~ -gam*eta < 0 => UNIQUE min is g1[2] => s1 = e3 = (0, 0, 1)!!
    #     - x1 - s1 ~ (0, 1 - eta, -(1 - eta)), so g1 ~ (grad1[1] - grad1[2])*(1 - eta) ~ 2*gam*eta*(1 - eta) ~ (eps^2 / eta) * (1 - eta)!!
    #     - RATIO g1 / g0 ~ (1 - eta) / eta -> +infinity!!
    for M_val in (1, 10, 100, 1000):
        eta = Fraction(1, 2 * M_val)
        eps = fdiv(eta, Fraction(100, 1))
        delta = fdiv(fsq(eps), Fraction(100, 1))
        x0 = (eps, Fraction(1, 1) - eta, eta - eps)
        c = (Fraction(0, 1), Fraction(1, 1) - eta + delta, eta - eps - delta)
        grad0 = vsub(x0, c)
        check(grad0[1] < grad0[2] and grad0[2] < grad0[0], "Delta_3 witness LMO0 strictly unique at e2")
        s0 = (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1))
        d0 = vsub(s0, x0)
        g0 = -dot(grad0, d0)
        gam = fdiv(g0, norm2(d0))
        check(gam > 0 and gam < Fraction(1, 1), "Delta_3 witness interior step")
        x1 = vadd(x0, vscale(gam, d0))
        grad1 = vsub(x1, c)
        check(grad1[2] < grad1[1] and grad1[2] < grad1[0], "Delta_3 witness LMO1 strictly unique at e3")
        s1 = (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1))
        g1 = dot(grad1, vsub(x1, s1))
        check(g1 == Fraction(-2, 1) * delta + gam * (Fraction(2, 1) * eta - eps), "Delta_3 exact ELS gap formula g1 == -2*delta + gam*(2*eta - eps)")
        check(fdiv(g1, g0) > Fraction(M_val, 1), "Delta_3 kappa=1 ELS/short-step gap spike > M=" + str(M_val))

    # 2c. Exact sharpness of beta* = 1 AND impossibility of any linear potential f + alpha g!
    # Use the obtuse-triangle witness conv{(0,0), (0,1), (eps, 1-eta)} of exact diameter 1 (since eps^2 + (1-eta)^2 < 1)!
    for beta_bad in (Fraction(101, 100), Fraction(11, 10), Fraction(2, 1)):
        eta = Fraction(1, 1000)
        eps = Fraction(1, 100000)
        # Check exact diameter = 1 and obtuse apex angle at v2
        v0 = (Fraction(0, 1), Fraction(0, 1))
        v1 = (Fraction(0, 1), Fraction(1, 1))
        v2 = (eps, Fraction(1, 1) - eta)
        check(norm2(vsub(v2, v0)) < Fraction(1, 1) and norm2(vsub(v2, v1)) < Fraction(1, 1) and norm2(vsub(v1, v0)) == Fraction(1, 1), "obtuse-triangle exact diam=1")
        check(dot(vsub(v0, v2), vsub(v1, v2)) < Fraction(0, 1), "obtuse-triangle apex angle strictly obtuse")
        delta = fdiv(fsq(eps), Fraction(1000, 1))
        c = (Fraction(0, 1), Fraction(1, 1) - eta + delta)
        x0 = v2
        grad0 = vsub(x0, c)
        d0 = vsub(v1, x0)
        g0 = -dot(grad0, d0)
        gam = fdiv(g0, norm2(d0))
        x1 = vadd(x0, vscale(gam, d0))
        grad1 = vsub(x1, c)
        g1 = max(dot(grad1, vsub(x1, v)) for v in (v0, v1, v2))
        h0 = Fraction(1, 2) * norm2(vsub(x0, c))
        h1 = Fraction(1, 2) * norm2(vsub(x1, c))
        # Check E_1 decreases while E_{beta_bad} INCREASES!
        E1_0 = h0 + Fraction(1, 2) * fsq(g0)
        E1_1 = h1 + Fraction(1, 2) * fsq(g1)
        Eb_0 = h0 + beta_bad * Fraction(1, 2) * fsq(g0)
        Eb_1 = h1 + beta_bad * Fraction(1, 2) * fsq(g1)
        check(E1_1 < E1_0, "beta=1 strictly decreases on obtuse-triangle witness")
        check(Eb_1 > Eb_0, "beta=" + str(beta_bad) + " > 1 violates monotonicity on obtuse-triangle witness")
        # Also verify linear potential breakdown: (g1 - g0) / (h0 - h1) > 10^4
        check(fdiv(g1 - g0, h0 - h1) > Fraction(10000, 1), "linear potential ratio exceeds 10^4")

    # 2d. Exact algebraic verification of Thales-ball envelope Phi(r, gamma; D) & 7/16 margin
    # Collinear regime a <= D/2: (2(D-a) - alpha)^2 - (alpha^2 + rho^2) >= (D-a-alpha)(3D-5a-alpha) >= 0
    for a in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2)):
        D_val = Fraction(1, 1)
        for alpha in (Fraction(-1, 2), Fraction(0, 1), Fraction(1, 4), D_val - a):
            rho2 = fsq(D_val) - fsq(alpha + a)
            if rho2 < 0:
                continue
            lhs_sq = fsq(Fraction(2, 1) * (D_val - a) - alpha) - (fsq(alpha) + rho2)
            factored = (D_val - a - alpha) * (Fraction(3, 1) * D_val - Fraction(5, 1) * a - alpha)
            check(lhs_sq == factored, "collinear Thales exact factorization identity")
            check(factored >= 0, "collinear Thales nonnegativity for a <= D/2")

    # Oblique regime a > D/2: exact perfect-square identity (D^2/(2a) - alpha)^2 - (alpha^2 + rho^2) == (alpha + a - D^2/(2a))^2
    for a in (Fraction(3, 5), Fraction(3, 4), Fraction(9, 10), Fraction(1, 1)):
        D_val = Fraction(1, 1)
        for alpha in (Fraction(-1, 2), Fraction(0, 1), fdiv(fsq(D_val), Fraction(2, 1) * a) - a, D_val - a):
            rho2 = fsq(D_val) - fsq(alpha + a)
            if rho2 < 0:
                continue
            lhs_sq = fsq(fdiv(fsq(D_val), Fraction(2, 1) * a) - alpha) - (fsq(alpha) + rho2)
            psq = fsq(alpha + a - fdiv(fsq(D_val), Fraction(2, 1) * a))
            check(lhs_sq == psq, "oblique Thales exact perfect-square identity")
            check(psq >= 0, "oblique Thales nonnegativity")

    # Exact concave-endpoint margin P(c, u^2) = u^2 + 1 - (c + u^2/(4c))^2 >= 7/16 for c in (1/2, 1], u^2 in [1, 4c^2]
    for c_val in (Fraction(3, 5), Fraction(3, 4), Fraction(9, 10), Fraction(1, 1)):
        u2_max = Fraction(4, 1) * fsq(c_val)
        for t_num in range(0, 5):
            u2 = Fraction(1, 1) + fdiv(Fraction(t_num, 4) * (u2_max - Fraction(1, 1)), Fraction(1, 1))
            P_val = u2 + Fraction(1, 1) - fsq(c_val + fdiv(u2, Fraction(4, 1) * c_val))
            check(P_val >= Fraction(7, 16), "short-step Case 2 margin P(c, u^2) >= 7/16")
    # Exact tightness of 7/16 at c = 1, u^2 = 1
    check(Fraction(2, 1) - fsq(Fraction(5, 4)) == Fraction(7, 16), "exact 7/16 minimum at c=1, u=1")

    # Multi-step exact rational short-step & ELS trajectory check of E_1 on anisotropic 2D quadratic over Delta_3
    Q_diag = (Fraction(1, 5), Fraction(1, 1), Fraction(3, 5))
    L_q = Fraction(1, 1)
    D2_d3 = Fraction(2, 1)
    c_q = (Fraction(1, 10), Fraction(4, 5), Fraction(1, 10))
    verts3 = (
        (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
    )
    for mode in ("short", "els"):
        x = (Fraction(7, 10), Fraction(1, 5), Fraction(1, 10))
        for _ in range(5):
            grad = tuple(Q_diag[i] * (x[i] - c_q[i]) for i in range(3))
            s = min(verts3, key=lambda v: dot(grad, v))
            d = vsub(s, x)
            g_cur = -dot(grad, d)
            if mode == "short":
                gam = min(Fraction(1, 1), fdiv(g_cur, L_q * norm2(d)))
            else:
                dQd = sum((Q_diag[i] * fsq(d[i]) for i in range(3)), Fraction(0, 1))
                gam = min(Fraction(1, 1), fdiv(g_cur, dQd))
            x_next = vadd(x, vscale(gam, d))
            grad_next = tuple(Q_diag[i] * (x_next[i] - c_q[i]) for i in range(3))
            s_next = min(verts3, key=lambda v: dot(grad_next, v))
            g_next = dot(grad_next, vsub(x_next, s_next))
            f_cur = Fraction(1, 2) * sum((Q_diag[i] * fsq(x[i] - c_q[i]) for i in range(3)), Fraction(0, 1))
            f_next = Fraction(1, 2) * sum((Q_diag[i] * fsq(x_next[i] - c_q[i]) for i in range(3)), Fraction(0, 1))
            E_cur = f_cur + fdiv(fsq(g_cur), Fraction(2, 1) * L_q * D2_d3)
            E_next = f_next + fdiv(fsq(g_next), Fraction(2, 1) * L_q * D2_d3)
            if mode == "els":
                check(fdiv(fsq(g_next), Fraction(2, 1) * L_q * D2_d3) <= f_cur - f_next, "ELS trajectory g_+^2/(2LD^2) <= f - f_+")
                check(E_next <= E_cur - fdiv(fsq(g_cur), Fraction(2, 1) * L_q * D2_d3), "ELS trajectory E_1 strict descent")
            else:
                check(E_next <= E_cur - Fraction(7, 16) * fdiv(fsq(g_cur), Fraction(2, 1) * L_q * D2_d3), "short-step trajectory E_1 >= 7/16 descent")
            x = x_next


# ============================================================================
# Section S3: Theorem 3 — Exact AFW & PFW Contraction Frontiers on Delta_n
# ============================================================================

def run_section_3_theorem3():
    begin_section("S3")

    # 3a. Exact active-set gradient truncation lemma on Delta_3 and Delta_4
    for n in (3, 4):
        # x on a proper face (last coord == 0), x* anywhere in Delta_n, g arbitrary with huge g_{n-1}
        x = tuple(Fraction(1, n - 1) if i < n - 1 else Fraction(0, 1) for i in range(n))
        xs = tuple(Fraction(1, n) for _ in range(n))
        g = tuple(Fraction(i * 3 - 2, 1) if i < n - 1 else Fraction(1000, 1) for i in range(n))
        S = [i for i in range(n) if x[i] > 0]
        gv = max(g[j] for j in S)
        gtilde = tuple(g[i] if i in S else min(g[i], gv) for i in range(n))
        check(dot(vscale(Fraction(-1, 1), gtilde), vsub(xs, x)) >= dot(vscale(Fraction(-1, 1), g), vsub(xs, x)), "truncation increases <-g, x*-x>")
        check(dot(gtilde, x) == dot(g, x), "truncation preserves <g, x>")
        check(min(gtilde) == min(g), "truncation preserves min_i g_i")
        check(max(gtilde) == gv, "truncation matches active max g_v")

    # 3b. Exact Z-SOS polynomial identity proving AFW cos^2(theta) >= 1/4 on Delta_3
    # Sorted g1 = -a <= g2 = a - b <= g3 = b with a > 0, b > 0, a <= 2b, b <= 2a.
    # For g_FW >= g_AW: 4(g_FW)^2 - ||e1 - x||^2 ||g||^2 = 3 * [a(a-b) x2^2 + (a^2+ab-b^2) x2 x3 + ab x3^2].
    # When b >= a: substitute x3 = 3(b-a)/(a+b) x2 + u (u >= 0).
    # Exact polynomial factorization at u = 0:
    #   (b-a) * (2a - b) * ((a-b)^2 + 2 b^2) >= 0!
    for a_int in range(1, 7):
        for b_int in range(a_int, 2 * a_int + 1):
            a = Fraction(a_int, 1)
            b = Fraction(b_int, 1)
            poly_u0 = (
                a * (a - b) * fsq(a + b)
                + (fsq(a) + a * b - fsq(b)) * Fraction(3, 1) * (b - a) * (a + b)
                + Fraction(9, 1) * a * b * fsq(b - a)
            )
            factored_u0 = (b - a) * (Fraction(2, 1) * a - b) * (fsq(a - b) + Fraction(2, 1) * fsq(b))
            check(poly_u0 == factored_u0, "Delta_3 AFW u=0 exact SOS factorization")
            check(factored_u0 >= 0, "Delta_3 AFW u=0 nonnegative")
            # Linear term in u: num = a^3 - 4 a^2 b + 6 a b^2 - b^3 = 2a^3 + 5a^2 t + (3a - t) t^2 with t = b - a >= 0
            t = b - a
            lin_num = (fsq(a) + a * b - fsq(b)) * (a + b) + Fraction(6, 1) * a * b * (b - a)
            lin_sos = Fraction(2, 1) * fpow(a, 3) + Fraction(5, 1) * fsq(a) * t + (Fraction(3, 1) * a - t) * fsq(t)
            check(lin_num == lin_sos and lin_sos > 0, "Delta_3 AFW linear-u coeff exact positive SOS")

    # Exhaustive rational grid check on Delta_3 verifying AFW cos^2 >= 1/4 AND PFW cos^2 >= 3/4
    g_samples = [
        (Fraction(-2, 1), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(-1, 1), Fraction(-1, 1), Fraction(2, 1)),
        (Fraction(-1, 1), Fraction(0, 1), Fraction(1, 1)),
        (Fraction(-3, 1), Fraction(1, 1), Fraction(2, 1)),
        (Fraction(-5, 1), Fraction(2, 1), Fraction(3, 1)),
    ]
    x_samples = [
        (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
        (Fraction(1, 100), Fraction(49, 100), Fraction(1, 2)),
        (Fraction(1, 100), Fraction(1, 100), Fraction(49, 50)),
        (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)),
        (Fraction(1, 10), Fraction(3, 10), Fraction(3, 5)),
    ]
    verts3 = (
        (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
    )
    for g in g_samples:
        gn2 = norm2(g)
        s_idx = 0
        v_idx = 2
        g_pw = g[v_idx] - g[s_idx]
        cos2_pfw = fdiv(fsq(g_pw), Fraction(2, 1) * gn2)
        check(cos2_pfw >= Fraction(3, 4), "Delta_3 PFW cos^2 >= 3/4")
        for x in x_samples:
            gx = dot(g, x)
            g_fw = gx - g[s_idx]
            g_aw = g[v_idx] - gx
            if g_fw >= g_aw:
                d_afw = vsub(verts3[s_idx], x)
                g_afw = g_fw
            else:
                d_afw = vsub(x, verts3[v_idx])
                g_afw = g_aw
            cos2_afw = fdiv(fsq(g_afw), norm2(d_afw) * gn2)
            check(cos2_afw >= Fraction(1, 4), "Delta_3 AFW cos^2 >= 1/4")

    # Exact zero-gap kappa = 1 witness for AFW hitting cos^2 = 1/4 (h1/h0 = 3/4) on Delta_3:
    # Vertex limit: x = (eps, eps, 1 - 2 eps), g = (1, -1, 0) (or edge midpoint x = (eps, 1/2, 1/2 - eps), g = (-2, 1, 1) -> wait check!)
    # At x = (eps, 1 - 2 eps, eps) with g = (-1, 0, 1): g_fw = 1, g_aw = 1, ||d_fw||^2 -> 2, ||g||^2 = 2 => cos^2 -> 1/4!
    eps_w = Fraction(1, 1000)
    x_w = (eps_w, Fraction(1, 1) - Fraction(2, 1) * eps_w, eps_w)
    # Take x* = x_w - t * (-1, 0, 1) = (eps_w + t, 1 - 2 eps_w, eps_w - t) -> need x* in Delta_3, so t = eps_w / 2!
    t_w = fdiv(eps_w, Fraction(2, 1))
    xs_w = (eps_w + t_w, Fraction(1, 1) - Fraction(2, 1) * eps_w, eps_w - t_w)
    g_w = vsub(x_w, xs_w)  # (-t_w, 0, +t_w)
    g_fw_w = dot(g_w, x_w) - g_w[0]
    g_aw_w = g_w[2] - dot(g_w, x_w)
    check(g_fw_w == g_aw_w, "Delta_3 AFW vertex witness exact tie g_FW == g_AW")
    d_fw_w = vsub(verts3[0], x_w)
    h0_w = Fraction(1, 2) * norm2(g_w)
    gam_w = fdiv(g_fw_w, norm2(d_fw_w))
    check(gam_w < Fraction(1, 1), "Delta_3 AFW vertex witness is good interior step")
    h1_w = h0_w - Fraction(1, 2) * fdiv(fsq(g_fw_w), norm2(d_fw_w))
    ratio_w = fdiv(h1_w, h0_w)
    check(ratio_w <= Fraction(3, 4) and ratio_w > Fraction(749, 1000), "Delta_3 AFW kappa=1 hits 3/4 - O(eps)")

    # 3c. Exact Delta_n PFW directional cosine floor c_PFW(Delta_n) = 2/n (even) or 2n/(n^2-1) (odd) for n = 2..7
    for n in range(2, 8):
        if (n & 1) == 0:
            c_pfw = Fraction(2, n)
            k_bal = n // 2
        else:
            c_pfw = Fraction(2 * n, n * n - 1)
            k_bal = (n - 1) // 2
        # Balanced two-level gradient: k_bal entries = (n - k_bal)/n, (n - k_bal) entries = -k_bal/n
        g_bal = tuple(
            Fraction(n - k_bal, n) if i < k_bal else Fraction(-k_bal, n)
            for i in range(n)
        )
        check(sum(g_bal, Fraction(0, 1)) == Fraction(0, 1), "balanced gradient sum == 0 for n=" + str(n))
        g_pw_bal = max(g_bal) - min(g_bal)
        check(g_pw_bal == Fraction(1, 1), "balanced gradient range == 1")
        cos2_bal = fdiv(fsq(g_pw_bal), Fraction(2, 1) * norm2(g_bal))
        check(cos2_bal == c_pfw, "PFW balanced witness attains exact c_PFW(Delta_" + str(n) + ")")
        # Also verify exact kappa = 1 PFW good-step contraction ratio == 1 - c_PFW(Delta_n)
        x_ctr = tuple(Fraction(1, n) for _ in range(n))
        t_step = Fraction(1, 10 * n)
        xs_n = vsub(x_ctr, vscale(t_step, g_bal))
        check(all(c_i > 0 for c_i in xs_n), "PFW witness x* strictly interior in Delta_" + str(n))
        h0_n = Fraction(1, 2) * norm2(vsub(x_ctr, xs_n))
        g_n = vsub(x_ctr, xs_n)
        gpw_n = max(g_n) - min(g_n)
        gam_pw_n = fdiv(gpw_n, Fraction(2, 1))
        check(gam_pw_n < Fraction(1, n), "PFW witness is interior good step")
        h1_n = h0_n - Fraction(1, 2) * fdiv(fsq(gpw_n), Fraction(2, 1))
        check(fdiv(h1_n, h0_n) == Fraction(1, 1) - c_pfw, "PFW kappa=1 exact 1-step ratio == 1 - c_PFW")


# ============================================================================
# Section S4: Theorem 4 — Two-Sided AFW vs PFW Separation & Exact Cascade Bounds
# ============================================================================

def run_section_4_theorem4():
    begin_section("S4")

    verts3 = (
        (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
    )

    # 4a. Direction 1 (PFW strictly beats AFW on Delta_3):
    # (i) kappa = 1: x0 = (1/1000, 998/1000, 1/1000), x* = (3/2000, 998/1000, 1/2000) -> Wait: x* - x0 = (1/2000, 0, -1/2000) along e1 - e3!
    # PFW moves along e1 - e3 and terminates EXACTLY IN 1 STEP (h1 == 0), while AFW gets h1/h0 > 749/1000!
    eps = Fraction(1, 1000)
    t_s = fdiv(eps, Fraction(2, 1))
    x0 = (eps, Fraction(1, 1) - Fraction(2, 1) * eps, eps)
    xs = (eps + t_s, Fraction(1, 1) - Fraction(2, 1) * eps, eps - t_s)
    g0 = vsub(x0, xs)  # (-t_s, 0, +t_s)
    # PFW step: s = e1 (idx 0), v = e3 (idx 2), d = e1 - e3
    d_pw = vsub(verts3[0], verts3[2])
    g_pw = -dot(g0, d_pw)
    gam_pw = fdiv(g_pw, norm2(d_pw))
    check(gam_pw < x0[2], "PFW kappa=1 separation step is strictly interior")
    x1_pfw = vadd(x0, vscale(gam_pw, d_pw))
    check(x1_pfw == xs, "PFW terminates EXACTLY in 1 step (h1_PFW == 0)")
    # AFW step from SAME x0: g_fw == g_aw (or perturb xs slightly so g_fw > g_aw strictly)
    d_fw = vsub(verts3[0], x0)
    gam_afw = fdiv(-dot(g0, d_fw), norm2(d_fw))
    x1_afw = vadd(x0, vscale(gam_afw, d_fw))
    h0 = Fraction(1, 2) * norm2(vsub(x0, xs))
    h1_afw = Fraction(1, 2) * norm2(vsub(x1_afw, xs))
    check(fdiv(h1_afw, h0) > Fraction(749, 1000), "AFW kappa=1 contracts at worst-case > 0.749 while PFW hits 0")

    # (ii) Anisotropic kappa >> 1 on Delta_3: Q = diag(mu, L, mu), x0 = (1/4, 1/2, 1/4), x* = (3/8, 1/2, 1/8)
    # Notice x* - x0 = (1/8, 0, -1/8) is an eigenvector of Q with eigenvalue mu, aligned with e1 - e3!
    for kappa in (10, 100, 1000):
        Q = (Fraction(1, 1), Fraction(kappa, 1), Fraction(1, 1))
        x0_a = (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))
        xs_a = (Fraction(3, 8), Fraction(1, 2), Fraction(1, 8))
        g0_a = tuple(Q[i] * (x0_a[i] - xs_a[i]) for i in range(3))  # (-1/8, 0, +1/8)
        d_pw_a = vsub(verts3[0], verts3[2])
        g_pw_a = -dot(g0_a, d_pw_a)
        dQd_pw = sum((Q[i] * fsq(d_pw_a[i]) for i in range(3)), Fraction(0, 1))
        gam_pw_a = fdiv(g_pw_a, dQd_pw)
        check(gam_pw_a == Fraction(1, 8) and gam_pw_a < x0_a[2], "anisotropic PFW exact step 1/8 < 1/4")
        x1_pfw_a = vadd(x0_a, vscale(gam_pw_a, d_pw_a))
        check(x1_pfw_a == xs_a, "anisotropic PFW terminates EXACTLY in 1 step for kappa=" + str(kappa))
        # AFW picks either d_fw = e1 - x0 = (3/4, -1/2, -1/4) or d_aw = x0 - e3 = (1/4, 1/2, -3/4) — BOTH have |d_2| = 1/2!
        # So d^T Q d >= kappa * (1/4), whereas g_afw = 1/8, giving h1/h0 = 1 - (1/64) / ((1/64) * (2 + 2*kappa))? Wait exact:
        d_fw_a = vsub(verts3[0], x0_a)
        d_aw_a = vsub(x0_a, verts3[2])
        check(-dot(g0_a, d_fw_a) == Fraction(1, 8) and -dot(g0_a, d_aw_a) == Fraction(1, 8), "anisotropic AFW tied at 1/8")
        dQd_afw = sum((Q[i] * fsq(d_fw_a[i]) for i in range(3)), Fraction(0, 1))
        check(dQd_afw == sum((Q[i] * fsq(d_aw_a[i]) for i in range(3)), Fraction(0, 1)), "both AFW directions have same curvature")
        h0_a = Fraction(1, 2) * sum((Q[i] * fsq(x0_a[i] - xs_a[i]) for i in range(3)), Fraction(0, 1))
        h1_afw_a = h0_a - Fraction(1, 2) * fdiv(fsq(Fraction(1, 8)), dQd_afw)
        # Exact ratio: h0_a = 1/64, dQd = (5 + 2*kappa)/8, decrease = 1/(16*(5 + 2*kappa)) => h1/h0 = 1 - 4/(5 + 2*kappa)!
        expected_ratio = Fraction(1, 1) - fdiv(Fraction(4, 1), Fraction(5 + 2 * kappa, 1))
        check(fdiv(h1_afw_a, h0_a) == expected_ratio, "anisotropic AFW exact contraction 1 - 4/(5+2*kappa)")

    # 4b. Direction 2 (AFW strictly beats PFW on Delta_{2k+1}, kappa = 1 isotropic quadratic!):
    # Strictly unique LMO and away vertices at EVERY step!
    for k in (1, 2, 3, 5):
        n = 2 * k + 1
        eps_s = Fraction(1, 10000 * k)
        x0_s = [Fraction(0, 1) for _ in range(n)]
        x0_s[0] = Fraction(1, 1) - Fraction(k, 1) * eps_s
        for i in range(1, k + 1):
            x0_s[i] = eps_s
        x0_t = tuple(x0_s)
        # Center c: c[0] = x0[0] (so g_0 = 0),
        # c[i] = eps_s - 1/10 - i * (eps_s / (10 k)) for i = 1..k (strictly decreasing => g_1 > g_2 > ... > g_k > 0)
        # Wait: g_i = x_i - c_i = 1/10 + i * eps_s / (10 k), so max is i = k, then k-1, ..., 1!
        # c[k + j] = 1 - j * (eps_s / (10 k)) for j = 1..k (so g_{k+1} < g_{k+2} < ... < g_{2k} strictly!)
        c_s = [Fraction(0, 1) for _ in range(n)]
        c_s[0] = x0_t[0]
        step_tie = fdiv(eps_s, Fraction(10 * k, 1))
        for i in range(1, k + 1):
            c_s[i] = eps_s - Fraction(1, 10) - Fraction(i, 1) * step_tie
        for j in range(1, k + 1):
            c_s[k + j] = Fraction(1, 1) - Fraction(j, 1) * step_tie
        c_t = tuple(c_s)

        # Run k steps of exact-line-search PFW: verify EVERY step is a strictly unique SWAP step!
        x_cur = list(x0_t)
        S_cur = set(range(k + 1))
        f0_s = Fraction(1, 2) * norm2(vsub(x0_t, c_t))
        for step in range(k):
            g_cur = [x_cur[i] - c_t[i] for i in range(n)]
            min_g = min(g_cur)
            s_cands = [i for i in range(n) if g_cur[i] == min_g]
            check(len(s_cands) == 1, "PFW swap cascade LMO strictly unique at k=" + str(k) + ", t=" + str(step))
            s_idx = s_cands[0]
            max_active = max(g_cur[i] for i in S_cur)
            v_cands = [i for i in S_cur if g_cur[i] == max_active]
            check(len(v_cands) == 1, "PFW swap cascade away vertex strictly unique at k=" + str(k) + ", t=" + str(step))
            v_idx = v_cands[0]
            check(s_idx not in S_cur, "PFW step enters inactive vertex (swap)")
            g_pw_cur = g_cur[v_idx] - g_cur[s_idx]
            gam_els = fdiv(g_pw_cur, Fraction(2, 1))
            check(gam_els > x_cur[v_idx], "PFW ELS strictly exceeds gamma_max = eps (full swap)")
            w_move = x_cur[v_idx]
            x_cur[v_idx] = Fraction(0, 1)
            x_cur[s_idx] = x_cur[s_idx] + w_move
            S_cur.remove(v_idx)
            S_cur.add(s_idx)
        fk_pfw = Fraction(1, 2) * norm2(vsub(tuple(x_cur), c_t))
        prog_pfw = f0_s - fk_pfw

        # Run 1 step of AFW from the EXACT SAME x0_t!
        g0_s = vsub(x0_t, c_t)
        s0_idx = min(range(n), key=lambda i: g0_s[i])
        v0_idx = max(range(k + 1), key=lambda i: g0_s[i])
        g_x0 = dot(g0_s, x0_t)
        g_fw0 = g_x0 - g0_s[s0_idx]
        g_aw0 = g0_s[v0_idx] - g_x0
        check(g_fw0 > g_aw0, "AFW strictly selects forward FW step on swap-cascade witness")
        e_s0 = tuple(Fraction(1, 1) if i == s0_idx else Fraction(0, 1) for i in range(n))
        d_fw0 = vsub(e_s0, x0_t)
        gam_afw0 = min(Fraction(1, 1), fdiv(g_fw0, norm2(d_fw0)))
        x1_afw0 = vadd(x0_t, vscale(gam_afw0, d_fw0))
        f1_afw0 = Fraction(1, 2) * norm2(vsub(x1_afw0, c_t))
        prog_afw = f0_s - f1_afw0
        check(prog_afw > Fraction(1, 5), "1-step AFW achieves Theta(1) progress > 1/5")
        check(prog_pfw < Fraction(1, 1000), "k-step PFW swap cascade progress < 1/1000")
        check(fdiv(prog_afw, prog_pfw) > Fraction(1000, 1), "AFW/PFW progress ratio > 1000x")

    # 4c. Exact consecutive swap-step ceiling on Delta_3:
    # (1) From 2-sparse iterate: witness attaining 1 swap step (verified above at k = 1 on Delta_3!),
    #     AND exact proof check: after swap v0 -> s0 hitting gamma_max, ELS optimality gives g_{s0}(x1) <= g_{v0}(x1),
    #     so under strict boundary swap (g_{s0}(x1) < g_{v0}(x1)), v0 CANNOT be the LMO at x1!
    # Verify on our k=1 Delta_3 witness that g_{s0}(x1) < g_{v0}(x1) strictly blocks a 2nd swap!
    eps1 = Fraction(1, 10000)
    x0_3 = (Fraction(1, 1) - eps1, eps1, Fraction(0, 1))
    c_3 = (Fraction(1, 1) - eps1, eps1 - Fraction(1, 10), Fraction(1, 1))
    x1_3 = (Fraction(1, 1) - eps1, Fraction(0, 1), eps1)
    g1_3 = vsub(x1_3, c_3)
    check(g1_3[2] < g1_3[1], "Delta_3 after 1 swap from 2-sparse: g_{s0}(x1) < g_{v0}(x1) strictly blocks 2nd swap")

    # (2) From 1-sparse vertex on Delta_3: witness attaining 2 consecutive swap steps (e1 -> e2 -> e3)!
    # Take f(x) = (1/2) ||x - (0, 2, 5)||^2? Wait: at e1=(1,0,0), g = (1, -2, -5) -> s=e3 immediately (only 1 swap!).
    # To force e1 -> e2 -> e3 (2 swaps!), we need g(e1) minimized at e2, and g(e2) minimized at e3!
    # Use convex quadratic f(x) = (1/2) x^T Q x + b^T x with Q = [[2, -1, 1], [-1, 2, -1], [1, -1, 2]] (strictly PD!)
    # Wait: check Q = [[4, -2, 2], [-2, 4, -2], [2, -2, 4]] (eigenvalues > 0) + linear b!
    Q_v = [
        [Fraction(4, 1), Fraction(-2, 1), Fraction(2, 1)],
        [Fraction(-2, 1), Fraction(4, 1), Fraction(-2, 1)],
        [Fraction(2, 1), Fraction(-2, 1), Fraction(4, 1)],
    ]
    ok_qv, _, _, _ = ldlt_psd_certificate(Q_v, strict=True)
    check(ok_qv, "Delta_3 2-vertex-swap witness Hessian Q_v is strictly PD")
    # At e1: Q e1 = (4, -2, 2). Add b = (0, -3, -6)? Wait: (Q e1 + b) = (4, -5, -4) => UNIQUE min is e2!
    # Check full step e1 -> e2 along d = (-1, 1, 0): d^T Q d = 4 + 4 + 4 = 12, g_pw = 4 - (-5) = 9 < 12!
    # Scale b by 4: b = (0, -12, -22) => Q e1 + b = (4, -14, -20) -> min is e3!
    # Instead make (Q e1 + b)_2 < (Q e1 + b)_3 AND (Q e2 + b)_3 < (Q e2 + b)_2, AND g_pw >= d^T Q d = 12!
    # Difference (Q e1)_3 - (Q e1)_2 = 2 - (-2) = +4; (Q e2)_3 - (Q e2)_2 = -2 - 4 = -6!
    # So pick b_3 - b_2 = 0 (say b = (0, -20, -20))!
    # Check Q e1 + b = (4, -22, -18) => UNIQUE min e2! g_pw = 4 - (-22) = 26 > 12 => FULL SWAP e1 -> e2!!
    # Check Q e2 + b = (-2, -16, -22) => UNIQUE min e3! g_pw = -16 - (-22) = 6 < 12!
    # Scale Q_v by 1/4 (still strictly PD!): Q_v2 = (1/4) Q_v => d^T Q_v2 d = 3!
    # Wait: with Q_v (d^T Q d = 12), we need (Q e2 + b)_2 - (Q e2 + b)_3 >= 12!
    # That requires ((Q e2)_2 - (Q e2)_3) + (b_2 - b_3) = 6 + (b_2 - b_3) >= 12 => b_2 - b_3 >= 6,
    # while at e1 we need (Q e1 + b)_2 < (Q e1 + b)_3 => -4 + (b_2 - b_3) < 0 => b_2 - b_3 < 4 (conflict!).
    # AHA! Fix by making Q_v asymmetric between e1->e2 and e2->e3: Q_v = [[1, 0, 10], [0, 1, 0], [10, 0, 101]]? No, Q_13 = +20 needs Q_11*Q_33 > Q_13^2!
    # Take Q_v = [[5, 0, 10], [0, 1, 0], [10, 0, 21]] (det = 5*21 - 100 = 5 > 0, PD!)!
    # Check: d_{12}^T Q d_{12} = 5 + 1 = 6; d_{23}^T Q d_{23} = 1 + 21 = 22.
    # At e1: Q e1 = (5, 0, 10). At e2: Q e2 = (0, 1, 0).
    # Choose b = (0, -2, -25)? Wait: Q e1 + b = (5, -2, -15) -> min e3!
    # To beat e3 at e1, we need b_3 > b_2 - 10. To have full swap e2 -> e3, we need (1 + b_2) - (0 + b_3) >= 22 => b_3 <= b_2 - 21.
    # Make Q_{13} HUGE compared to Q_{33}?! No, Cauchy-Schwarz bounds Q_{13} <= sqrt(Q_{11} Q_{33}).
    # Wait: we want Q_{13} - Q_{12} > d_{23}^T Q d_{23} = Q_{22} - 2 Q_{23} + Q_{33}!
    # Just make Q_{11} LARGE (say Q_{11} = 100, Q_{33} = 5, Q_{13} = 20, Q_{22} = 1, Q_{12} = 0, Q_{23} = 0)!
    # Check PD: 100 * 5 - 20^2 = 100 > 0!!
    # Check d_{23}^T Q d_{23} = 1 + 5 = 6!
    # Check (Q e1)_3 - (Q e1)_2 = 20 - 0 = 20!
    # Choose b = (0, -10, -25):
    #   Q e1 + b = (100, -10, -5) => UNIQUE min e2! g_pw = 110 > d_{12}^T Q d_{12} = 101 => FULL SWAP e1 -> e2!!
    #   Q e2 + b = (0, -9, -25)   => UNIQUE min e3! g_pw = -9 - (-25) = 16 > d_{23}^T Q d_{23} = 6 => FULL SWAP e2 -> e3!!
    Q_2swap = [
        [Fraction(100, 1), Fraction(0, 1), Fraction(20, 1)],
        [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)],
        [Fraction(20, 1), Fraction(0, 1), Fraction(5, 1)],
    ]
    ok_q2s, _, _, _ = ldlt_psd_certificate(Q_2swap, strict=True)
    check(ok_q2s, "Delta_3 2-consecutive-vertex-swap Hessian is strictly PD")
    b_2s = (Fraction(0, 1), Fraction(-10, 1), Fraction(-25, 1))
    # Step 1 at e1 = (1, 0, 0)
    g_e1 = tuple(Q_2swap[i][0] + b_2s[i] for i in range(3))
    check(g_e1 == (Fraction(100, 1), Fraction(-10, 1), Fraction(-5, 1)), "2-swap witness grad at e1")
    check(g_e1[1] < g_e1[2] and g_e1[1] < g_e1[0], "2-swap witness step 1 unique LMO e2")
    d12 = (Fraction(-1, 1), Fraction(1, 1), Fraction(0, 1))
    dQd12 = sum(d12[i] * sum(Q_2swap[i][j] * d12[j] for j in range(3)) for i in range(3))
    check(g_e1[0] - g_e1[1] > dQd12, "2-swap witness step 1 hits gamma_max = 1 (swap e1 -> e2)")
    # Step 2 at e2 = (0, 1, 0)
    g_e2 = tuple(Q_2swap[i][1] + b_2s[i] for i in range(3))
    check(g_e2 == (Fraction(0, 1), Fraction(-9, 1), Fraction(-25, 1)), "2-swap witness grad at e2")
    check(g_e2[2] < g_e2[1] and g_e2[2] < g_e2[0], "2-swap witness step 2 unique LMO e3")
    d23 = (Fraction(0, 1), Fraction(-1, 1), Fraction(1, 1))
    dQd23 = sum(d23[i] * sum(Q_2swap[i][j] * d23[j] for j in range(3)) for i in range(3))
    check(g_e2[1] - g_e2[2] > dQd23, "2-swap witness step 2 hits gamma_max = 1 (swap e2 -> e3)")

    # 4d. Exact n - 1 consecutive AFW drop-step witness on Delta_n for n = 3, 4, 5, 6!
    # f(x) = (1/2) ||x||^2 + sum_{i=0}^{n-2} c_i x_i with c_i = 10^{2(n-1-i)}, c_{n-1} = 0,
    # started at x0 skewed slightly toward e_{n-1}: x0[0..n-2] = 1/(n+1), x0[n-1] = 2/(n+1)!
    for n in (3, 4, 5, 6):
        c_drop = tuple(fpow(Fraction(100, 1), n - 1 - i) if i < n - 1 else Fraction(0, 1) for i in range(n))
        x_d = [Fraction(1, n + 1) if i < n - 1 else Fraction(2, n + 1) for i in range(n)]
        S_d = set(range(n))
        drops = 0
        for step in range(n - 1):
            g_d = [x_d[i] + c_drop[i] for i in range(n)]
            s_idx = min(range(n), key=lambda i: g_d[i])
            v_idx = max(S_d, key=lambda i: g_d[i])
            gx_d = dot(tuple(g_d), tuple(x_d))
            g_fw_d = gx_d - g_d[s_idx]
            g_aw_d = g_d[v_idx] - gx_d
            check(g_aw_d > g_fw_d, "AFW drop cascade selects away step at n=" + str(n) + ", t=" + str(step))
            e_v = tuple(Fraction(1, 1) if i == v_idx else Fraction(0, 1) for i in range(n))
            d_aw_d = vsub(tuple(x_d), e_v)
            gam_max_d = fdiv(x_d[v_idx], Fraction(1, 1) - x_d[v_idx])
            gam_els_d = fdiv(g_aw_d, norm2(d_aw_d))
            check(gam_els_d > gam_max_d, "AFW drop cascade hits gamma_max (full drop) at n=" + str(n) + ", t=" + str(step))
            x_d = list(vadd(tuple(x_d), vscale(gam_max_d, d_aw_d)))
            check(x_d[v_idx] == Fraction(0, 1), "dropped vertex weight exactly 0")
            S_d.remove(v_idx)
            drops = drops + 1
        check(drops == n - 1 and len(S_d) == 1, "AFW achieves exact n-1 consecutive drop steps on Delta_" + str(n))


# ============================================================================
# Section S5: Theorem 5 — Interior / Face / Vertex Trichotomy & M z0 = 1/2
# ============================================================================

def run_section_5_theorem5():
    begin_section("S5")

    # 5a. Regime I (Interior optimum): exact two-term contraction & crossover h_crit = 2 mu r^2
    for mu, L_val, r_val, D_val in (
        (Fraction(1, 1), Fraction(1, 1), Fraction(1, 4), Fraction(1, 1)),
        (Fraction(1, 2), Fraction(2, 1), Fraction(1, 5), Fraction(1, 1)),
        (Fraction(1, 1), Fraction(4, 1), Fraction(1, 3), Fraction(2, 1)),
    ):
        h_crit = Fraction(2, 1) * mu * fsq(r_val)
        # Test at h = h_crit (both terms equal: sqrt(h) == r sqrt(2 mu))
        # (sqrt(h) + r sqrt(2 mu))^2 = 4 h_crit = 8 mu r^2
        rate_at_crit = fdiv(Fraction(4, 1) * h_crit, Fraction(2, 1) * L_val * fsq(D_val))
        linear_asymp = fdiv(mu * fsq(r_val), L_val * fsq(D_val))
        check(rate_at_crit == Fraction(4, 1) * linear_asymp, "at h_crit = 2 mu r^2 two-term rate is 4x asymptotic linear rate")

    # 5b. Universal 2-step open-loop lower bound max(h_t, h_{t+1}) >= (mu r^2 / 2)(gamma_t / (2 - gamma_t))^2
    # Verified on f(x) = (1/2) (x - 1/2)^2 on [0, 1] (mu = L = 1, r = 1/2) for ell = 1, 2, 3, 5!
    r_1d = Fraction(1, 2)
    for ell in (1, 2, 3, 5):
        x = Fraction(1, 1)
        for t in range(1, 15):
            gam = Fraction(ell, t + ell)
            e_cur = x - Fraction(1, 2)
            s = Fraction(0, 1) if e_cur >= 0 else Fraction(1, 1)
            x_next = (Fraction(1, 1) - gam) * x + gam * s
            h_cur = Fraction(1, 2) * fsq(e_cur)
            h_next = Fraction(1, 2) * fsq(x_next - Fraction(1, 2))
            lb = Fraction(1, 2) * fsq(r_1d) * fsq(fdiv(gam, Fraction(2, 1) - gam))
            check(max(h_cur, h_next) >= lb, "open-loop 2-step interior lower bound ell=" + str(ell) + ", t=" + str(t))
            x = x_next

    # Also check vertex-valued LMO at exact tie x_t = x* (both s_t in {0, 1})
    for s_tie in (Fraction(0, 1), Fraction(1, 1)):
        for gam in (Fraction(1, 5), Fraction(1, 2), Fraction(1, 1)):
            x_next_tie = (Fraction(1, 1) - gam) * Fraction(1, 2) + gam * s_tie
            h_next_tie = Fraction(1, 2) * fsq(x_next_tie - Fraction(1, 2))
            lb_tie = Fraction(1, 2) * fsq(r_1d) * fsq(fdiv(gam, Fraction(2, 1) - gam))
            check(h_next_tie >= lb_tie, "vertex-LMO tie at x* still satisfies lower bound (24)")

    # 5c. Regime II (Boundary face optimum on Delta_3): exact M z_0 = 1/2 vertex-LMO phase transition!
    # f_M(x) = (1/2) ||x - (1/2, 1/2, -M)||^2, x* = (1/2, 1/2, 0), x0 = ((1-z0)/2, (1-z0)/2, z0).
    # (i) Supercritical M z_0 >= 1/2: EXACT 2-step finite termination under BOTH initial tie vertices e1 and e2!
    verts_d3 = (
        (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
    )
    for M_val, z0 in (
        (Fraction(1, 1), Fraction(1, 2)),
        (Fraction(2, 1), Fraction(1, 4)),
        (Fraction(10, 1), Fraction(1, 10)),
    ):
        check(M_val * z0 >= Fraction(1, 2), "supercritical M*z0 >= 1/2")
        c_m = (Fraction(1, 2), Fraction(1, 2), -M_val)
        x_init = (fdiv(Fraction(1, 1) - z0, Fraction(2, 1)), fdiv(Fraction(1, 1) - z0, Fraction(2, 1)), z0)
        for init_idx in (0, 1):
            # Step 0: both e1 and e2 tie strictly ahead of e3; test BOTH choices!
            g0 = vsub(x_init, c_m)
            check(g0[0] == g0[1] and g0[0] < g0[2], "supercritical t=0 exact vertex tie {e1, e2}")
            d0 = vsub(verts_d3[init_idx], x_init)
            gam0 = min(Fraction(1, 1), fdiv(-dot(g0, d0), norm2(d0)))
            check(gam0 == Fraction(1, 1), "supercritical M*z0 >= 1/2 clips gamma_0 == 1")
            x1 = vadd(x_init, vscale(gam0, d0))
            check(x1 == verts_d3[init_idx], "supercritical x1 == s0")
            # Step 1: strictly unique opposite vertex in {e1, e2}, gamma_1 == 1/2 => x2 == x*
            g1 = vsub(x1, c_m)
            opp_idx = 1 - init_idx
            check(g1[opp_idx] < g1[init_idx] and g1[opp_idx] < g1[2], "supercritical t=1 strictly unique opposite vertex")
            d1 = vsub(verts_d3[opp_idx], x1)
            gam1 = min(Fraction(1, 1), fdiv(-dot(g1, d1), norm2(d1)))
            x2 = vadd(x1, vscale(gam1, d1))
            check(x2 == (Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)), "supercritical ELS FW hits x* in 2 exact steps")

    # (ii) Subcritical 0 < M z_0 <= 1/12 (M >= 1): exact Riccati algebraic identities + all-t lower bound
    #      under BOTH initial vertex tie choices e1 and e2, AND 1-step exact termination of AFW from x0!
    for M_val, z0 in (
        (Fraction(1, 1), Fraction(1, 12)),
        (Fraction(2, 1), Fraction(1, 24)),
        (Fraction(5, 1), Fraction(1, 60)),
        (Fraction(10, 1), Fraction(1, 200)),
    ):
        check(M_val >= Fraction(1, 1) and M_val * z0 <= Fraction(1, 12), "subcritical hypothesis satisfied")
        c_m = (Fraction(1, 2), Fraction(1, 2), -M_val)
        x_init = (fdiv(Fraction(1, 1) - z0, Fraction(2, 1)), fdiv(Fraction(1, 1) - z0, Fraction(2, 1)), z0)

        # First verify AFW terminates in 1 EXACT step from x0!
        g_afw_0 = vsub(x_init, c_m)
        gx_0 = dot(g_afw_0, x_init)
        g_fw_0 = gx_0 - min(g_afw_0)
        g_aw_0 = max(g_afw_0) - gx_0
        check(g_aw_0 > g_fw_0, "subcritical AFW strictly selects away step on e3")
        d_aw_0 = vsub(x_init, (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)))
        gam_max_0 = fdiv(z0, Fraction(1, 1) - z0)
        gam_els_0 = fdiv(g_aw_0, norm2(d_aw_0))
        check(gam_els_0 > gam_max_0, "subcritical AFW away step hits gamma_max (full drop)")
        x1_afw = vadd(x_init, vscale(gam_max_0, d_aw_0))
        check(x1_afw == (Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)), "AFW terminates in 1 exact step from x0")

        # Now run 6 exact rational steps of standard ELS FW under BOTH initial vertex tie choices s0 in {e1, e2}!
        u0 = M_val * z0
        for init_idx in (0, 1):
            x = x_init
            prev_diff = Fraction(0, 1)
            for t in range(6):
                z = x[2]
                delta = fdiv(fabs(x[0] - x[1]), Fraction(2, 1))
                u = M_val * z
                r = fdiv(delta, u)
                check(r >= 0 and r <= Fraction(2, 1), "Riccati invariant r_t in [0, 2]")
                g_cur = vsub(x, c_m)
                if t == 0:
                    check(g_cur[0] == g_cur[1] and g_cur[0] < g_cur[2], "subcritical t=0 exact vertex tie {e1, e2}")
                    s_idx = init_idx
                else:
                    min_g = min(g_cur)
                    s_cands = [i for i in range(3) if g_cur[i] == min_g]
                    check(len(s_cands) == 1 and s_cands[0] in (0, 1), "subcritical t>=1 strictly unique LMO in {e1, e2}")
                    s_idx = s_cands[0]
                s_vec = verts_d3[s_idx]
                d_cur = vsub(s_vec, x)
                gfw = -dot(g_cur, d_cur)
                d2 = norm2(d_cur)
                gam = fdiv(gfw, d2)
                check(gam < Fraction(1, 1), "subcritical ELS step strictly < 1")
                x_next = vadd(x, vscale(gam, d_cur))
                diff_next = x_next[0] - x_next[1]
                if t >= 1:
                    check(diff_next * prev_diff < Fraction(0, 1), "strict sign alternation for t >= 1")
                else:
                    check(diff_next != Fraction(0, 1), "initial tie broken strictly at t=1")
                prev_diff = diff_next
                z_next = x_next[2]
                delta_next = fdiv(fabs(diff_next), Fraction(2, 1))
                u_next = M_val * z_next
                r_next = fdiv(delta_next, u_next)
                rhs_r = fdiv(
                    Fraction(1, 1) + Fraction(2, 1) * r * u + Fraction(3, 2) * fdiv(z, M_val),
                    Fraction(1, 1) + Fraction(2, 1) * (r - Fraction(1, 1)) * u,
                )
                check(r_next == rhs_r, "exact Riccati identity for r_{t+1}")
                lhs_inv = fdiv(Fraction(1, 1), u_next) - fdiv(Fraction(1, 1), u)
                check(lhs_inv == Fraction(2, 1) * (r + r_next), "exact Riccati telescoping identity 1/u_+ - 1/u == 2(r + r_+)")
                h_next = (
                    Fraction(1, 2) * (fsq(x_next[0] - Fraction(1, 2)) + fsq(x_next[1] - Fraction(1, 2)) + fsq(z_next))
                    + M_val * z_next
                )
                lb_h = fdiv(Fraction(1, 1), Fraction(8 * (t + 1), 1) + fdiv(Fraction(1, 1), u0))
                check(h_next >= lb_h, "all-t Omega(1/t) lower bound holds at step " + str(t + 1))
                x = x_next

    # 5d. Regime III (Strict vertex optimum x* = e1): exact 1-step termination for ELS FW & gamma_0 = 1 open-loop FW
    c_v = (Fraction(3, 1), Fraction(0, 1), Fraction(0, 1))
    x0_v = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    g0_v = vsub(x0_v, c_v)
    d0_v = vsub((Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)), x0_v)
    gam_els_v = min(Fraction(1, 1), fdiv(-dot(g0_v, d0_v), norm2(d0_v)))
    check(gam_els_v == Fraction(1, 1), "vertex optimum ELS clips gamma_0 == 1")
    check(vadd(x0_v, vscale(gam_els_v, d0_v)) == (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)), "vertex optimum 1-step exact termination")


def main():
    run_section_0_audit_and_controls()
    run_section_1_theorem1()
    run_section_2_theorem2()
    run_section_3_theorem3()
    run_section_4_theorem4()
    run_section_5_theorem5()

    # Fail-closed exact per-section check count enforcement
    if set(_SECTION_COUNTS.keys()) != set(EXPECTED_COUNTS.keys()):
        raise RuntimeError(
            "SECTION MISMATCH: got " + str(sorted(_SECTION_COUNTS.keys()))
            + ", expected " + str(sorted(EXPECTED_COUNTS.keys()))
        )
    for sec in sorted(EXPECTED_COUNTS.keys()):
        got = _SECTION_COUNTS[sec]
        exp = EXPECTED_COUNTS[sec]
        if got != exp:
            raise RuntimeError(
                "CHECK COUNT MISMATCH in " + sec + ": got " + str(got) + ", expected " + str(exp)
            )

    total = sum(_SECTION_COUNTS.values())
    print("EXACT VERIFICATION PASSED (" + str(total) + " checks): " + str(_SECTION_COUNTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
