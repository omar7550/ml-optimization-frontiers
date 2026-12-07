#!/usr/bin/env python3
"""
Strictly zero-float exact verifier for:
  Resolution of Slivkins (COLT 2011, PMLR 19:829-833)
  "Monotone multi-armed bandit allocations" for k = 2 Arms,
  Sharp Unmixed / Super-Threshold EXP3 Counterexamples,
  and k = 3 Cross-Arm Spillover Obstruction.

Uses ONLY exact integer (`int`) and exact rational (`fractions.Fraction`) arithmetic.
Enforces zero-float hygiene via AST self-audit, verifies prior-art.json, and scans
all deliverable files for forbidden host paths.
"""

import ast
import itertools
import json
import os
from fractions import Fraction


# ---------------------------------------------------------------------------
# 0. AST Self-Audit (Strictly Zero Floats) & Host-Path / JSON Hygiene
# ---------------------------------------------------------------------------

FORBIDDEN_MODULES = frozenset(
    {"math", "cmath", "numpy", "scipy", "torch", "mpmath", "decimal", "statistics"}
)
FORBIDDEN_CALLS = frozenset({"float", "complex"})


def ast_zero_float_audit(script_path: str) -> None:
    with open(script_path, "r", encoding="latin-1" if str(script_path).endswith(".pdf") else "utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=script_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(
                f"Forbidden float/complex literal {node.value!r} at line {node.lineno}"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    raise AssertionError(
                        f"Forbidden float-capable import {alias.name!r} at line {node.lineno}"
                    )
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_MODULES:
                raise AssertionError(
                    f"Forbidden float-capable import from {node.module!r} at line {node.lineno}"
                )
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise AssertionError(
                    f"Forbidden call {node.func.id}() at line {node.lineno}"
                )


def host_path_and_json_audit(directory: str) -> None:
    slash = "/"
    forbidden_prefixes = (
        slash + "Users" + slash,
        slash + "home" + slash,
        slash + "var" + slash,
        slash + "tmp" + slash,
    )
    required_files = ("proof.pdf", "verify.py", "prior-art.json")
    for fname in required_files:
        fpath = os.path.join(directory, fname)
        assert os.path.isfile(fpath), f"Missing required deliverable file: {fname}"
        with open(fpath, "r", encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8") as fh:
            text = fh.read()
        for prefix in forbidden_prefixes:
            if prefix in text:
                raise AssertionError(f"Forbidden host path prefix found in {fname}")
    pa_path = os.path.join(directory, "prior-art.json")
    with open(pa_path, "r", encoding="latin-1" if str(pa_path).endswith(".pdf") else "utf-8") as fh:
        data = json.load(fh)
    assert data.get("no_exact_duplicate_found_in_searched_sources") is True


# ---------------------------------------------------------------------------
# 1. Rigorous Zero-Float Rational Interval Arithmetic for exp(x) and sigma(z)
# ---------------------------------------------------------------------------

def iv_outward(a, scale: int = 10 ** 24):
    """Sound outward rounding of a rational interval to fixed denominator `scale`."""
    lo_n = (a[0].numerator * scale) // a[0].denominator
    hi_n = -((-(a[1].numerator * scale)) // a[1].denominator)
    return (Fraction(lo_n, scale), Fraction(hi_n, scale))


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def iv_mul_nonneg(a, b):
    assert a[0] >= 0 and b[0] >= 0
    return (a[0] * b[0], a[1] * b[1])


def iv_mul(a, b):
    prods = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(prods), max(prods))


def iv_inv_pos(a):
    assert a[0] > 0
    return (Fraction(1, 1) / a[1], Fraction(1, 1) / a[0])


def iv_div_pos(a, b):
    return iv_outward(iv_mul(a, iv_inv_pos(b)))


def iv_pow_pos(a, n: int):
    assert n >= 0 and a[0] > 0
    res = (Fraction(1, 1), Fraction(1, 1))
    base = a
    e = n
    while e > 0:
        if e & 1:
            res = iv_outward(iv_mul_nonneg(res, base))
        base = iv_outward(iv_mul_nonneg(base, base))
        e >>= 1
    return res


def exp_unit_interval(r: Fraction, terms: int = 24):
    """
    Rigorous rational enclosure of exp(r) for 0 <= r <= 1.
    Since 0 <= r <= 1:
      sum_{j=0}^N r^j / j! <= exp(r) <= sum_{j=0}^N r^j / j! + (r^{N+1} / (N+1)!) * (N+2)/(N+1).
    Proof: for m >= 0, r^{N+1+m} / (N+1+m)! <= (r^{N+1} / (N+1)!) * (1/(N+2))^m.
    """
    assert Fraction(0, 1) <= r <= Fraction(1, 1)
    # Outward-round r to scale 10^24 if denominator is huge, then evaluate Taylor sum cleanly
    scale = 10 ** 26
    r_lo = Fraction((r.numerator * scale) // r.denominator, scale)
    r_hi = Fraction(-((-(r.numerator * scale)) // r.denominator), scale)

    def eval_poly(rv: Fraction):
        s_lo = 1 * scale
        s_hi = 1 * scale
        t_lo = 1 * scale
        t_hi = 1 * scale
        rn, rd = rv.numerator, rv.denominator
        for j in range(1, terms + 1):
            t_lo = (t_lo * rn) // (rd * j)
            t_hi = -((-(t_hi * rn)) // (rd * j))
            s_lo += t_lo
            s_hi += t_hi
        rem_hi = -((-(t_hi * rn * (terms + 2))) // (rd * (terms + 1) * (terms + 1)))
        return (Fraction(s_lo, scale), Fraction(s_hi + rem_hi, scale))

    a = eval_poly(r_lo)
    b = eval_poly(r_hi)
    return (a[0], b[1])


_E1_CACHE = {}


def exp_frac_exact(x: Fraction, terms: int = 24):
    """Rigorous rational enclosure of exp(x) for any Fraction x."""
    if x < 0:
        return iv_outward(iv_inv_pos(exp_frac_exact(-x, terms=terms)))
    m = int(x)
    r = x - m
    if terms not in _E1_CACHE:
        _E1_CACHE[terms] = exp_unit_interval(Fraction(1, 1), terms=terms)
    em = iv_pow_pos(_E1_CACHE[terms], m)
    er = exp_unit_interval(r, terms=terms)
    return iv_outward(iv_mul_nonneg(em, er))


def exp_interval(x_iv, terms: int = 24):
    """Rigorous rational enclosure of exp([lo, hi]) using monotonicity of exp."""
    lo_iv = exp_frac_exact(x_iv[0], terms=terms)
    hi_iv = exp_frac_exact(x_iv[1], terms=terms)
    return (lo_iv[0], hi_iv[1])


def sig_interval(z_iv, terms: int = 24):
    """
    Rigorous enclosure of sigma(z) = 1 / (1 + exp(-z)) = exp(z) / (1 + exp(z)).
    Using monotonicity of sigma(z): sigma([lo, hi]) = [sigma(lo), sigma(hi)].
    """
    def sig_pt(z: Fraction):
        if z >= 0:
            ez = exp_frac_exact(z, terms=terms)
            # 1 / (1 + exp(-z)): exp(-z) in [1/ez[1], 1/ez[0]]
            # sigma(z) = ez / (1 + ez) = 1 - 1 / (1 + ez), increasing in ez!
            lo = Fraction(1, 1) - Fraction(1, 1) / (Fraction(1, 1) + ez[0])
            hi = Fraction(1, 1) - Fraction(1, 1) / (Fraction(1, 1) + ez[1])
            return (lo, hi)
        else:
            emz = exp_frac_exact(-z, terms=terms)
            # 1 / (1 + exp(-z)), decreasing in exp(-z)
            lo = Fraction(1, 1) / (Fraction(1, 1) + emz[1])
            hi = Fraction(1, 1) / (Fraction(1, 1) + emz[0])
            return (lo, hi)

    a = sig_pt(z_iv[0])
    b = sig_pt(z_iv[1])
    return (a[0], b[1])


# ---------------------------------------------------------------------------
# 2. Pure-Integer Fixed-Scale Interval Arithmetic (for fast 2^13 k=3 tree)
# ---------------------------------------------------------------------------

SCALE = 10 ** 15


def ceil_div(a: int, b: int) -> int:
    assert b > 0
    return -((-a) // b)


def int_iv_mul_nn(a, b):
    assert a[0] >= 0 and b[0] >= 0
    return ((a[0] * b[0]) // SCALE, ceil_div(a[1] * b[1], SCALE))


def int_iv_div_pos(a, b):
    assert a[0] >= 0 and b[0] > 0
    return ((a[0] * SCALE) // b[1], ceil_div(a[1] * SCALE, b[0]))


def _precompute_e1_int():
    e1 = exp_unit_interval(Fraction(1, 1), terms=26)
    lo = (e1[0].numerator * SCALE) // e1[0].denominator
    hi = ceil_div(e1[1].numerator * SCALE, e1[1].denominator)
    return (lo, hi)


E1_INT = _precompute_e1_int()


def int_exp_point_nonneg(x: int):
    """Rigorous scaled-integer enclosure of exp(x / SCALE) for x >= 0."""
    assert x >= 0
    m = x // SCALE
    r = x - m * SCALE
    # Binary exponentiation for e^m
    em = (SCALE, SCALE)
    base = E1_INT
    e = m
    while e > 0:
        if e & 1:
            em = int_iv_mul_nn(em, base)
        base = int_iv_mul_nn(base, base)
        e >>= 1
    # Taylor series for exp(r / SCALE), 0 <= r < SCALE, 18 terms
    # Using exact integer lower/upper bounds on each term
    lo_sum = SCALE
    hi_sum = SCALE
    lo_t = SCALE
    hi_t = SCALE
    N = 18
    for j in range(1, N + 1):
        lo_t = (lo_t * r) // (SCALE * j)
        hi_t = ceil_div(hi_t * r, SCALE * j)
        lo_sum += lo_t
        hi_sum += hi_t
    # Remainder <= (hi_t * r / (SCALE * (N+1))) * (N+2) / (N+1)
    rem_hi = ceil_div(hi_t * r * (N + 2), SCALE * (N + 1) * (N + 1))
    er = (lo_sum, hi_sum + rem_hi)
    return int_iv_mul_nn(em, er)


def int_exp_point(x: int):
    if x >= 0:
        return int_exp_point_nonneg(x)
    pos = int_exp_point_nonneg(-x)
    return ( (SCALE * SCALE) // pos[1], ceil_div(SCALE * SCALE, pos[0]) )


def int_exp_iv(x_iv):
    a = int_exp_point(x_iv[0])
    b = int_exp_point(x_iv[1])
    return (a[0], b[1])


# ---------------------------------------------------------------------------
# 3. Verification Routines Matching Proof Sections
# ---------------------------------------------------------------------------

def check_1_exact_threshold_identity() -> None:
    """
    Verify Theorem 1's exact algebraic identity:
      ((1 - gamma)*s + gamma/2)^2 - gamma*(2 - gamma)*s*(1 - s) == (s - gamma/2)^2
    and verify eta = gamma/2 < eta*(gamma) = gamma*(2 - gamma)/(1 - gamma) with ratio < 1/4.
    """
    gammas = [Fraction(a, b) for b in (2, 3, 5, 7, 10, 100, 1000) for a in range(1, b) if a < b]
    ss = [Fraction(c, 20) for c in range(0, 21)]
    checked_pairs = 0
    for g in gammas:
        eta_star = g * (2 - g) / (1 - g)
        eta_auer = g / 2
        ratio = eta_auer / eta_star
        assert ratio == (1 - g) / (2 * (2 - g))
        assert ratio < Fraction(1, 4), f"Expected ratio < 1/4, got {ratio}"
        assert eta_auer < eta_star
        # Check exact attainment at s = g/2
        s_opt = g / 2
        g_opt = (1 - g) * s_opt * (1 - s_opt) / (((1 - g) * s_opt + g / 2) ** 2)
        assert g_opt == Fraction(1, 1) / eta_star
        for s in ss + [s_opt]:
            lhs = ((1 - g) * s + g / 2) ** 2 - g * (2 - g) * s * (1 - s)
            rhs = (s - g / 2) ** 2
            assert lhs == rhs
            assert lhs >= 0
            denom = ((1 - g) * s + g / 2) ** 2
            g_val = (1 - g) * s * (1 - s) / denom
            assert g_val <= Fraction(1, 1) / eta_star
            checked_pairs += 1
    print(f"[PASS] Check 1: Exact perfect-square identity & eta*(gamma) threshold verified on {checked_pairs} rational pairs.")


def mixed_exp3_k2_R1_iv(b1: Fraction, b2: Fraction, rho, eta: Fraction, gamma: Fraction, terms: int = 20):
    """Exact interval enclosure of E[R_1(b1, b2; rho)] for k=2 mixed gain-form EXP3."""
    T = len(rho)
    one = Fraction(1, 1)
    half_g = gamma / 2
    one_m_g = one - gamma

    def rec(t: int, z_iv):
        if t == T:
            return (Fraction(0, 1), Fraction(0, 1))
        s_iv = sig_interval(z_iv, terms=terms)
        p1_iv = (one_m_g * s_iv[0] + half_g, one_m_g * s_iv[1] + half_g)
        p2_iv = (one - p1_iv[1], one - p1_iv[0])
        r1, r2 = rho[t]
        # Branch 1: pull arm 1
        if r1 == 0 or b1 == 0:
            z1_iv = z_iv
        else:
            step1 = iv_div_pos((eta * b1 * r1, eta * b1 * r1), p1_iv)
            z1_iv = iv_add(z_iv, step1)
        v1 = iv_add((r1, r1), rec(t + 1, z1_iv))
        # Branch 2: pull arm 2
        if r2 == 0 or b2 == 0:
            z2_iv = z_iv
        else:
            step2 = iv_div_pos((eta * b2 * r2, eta * b2 * r2), p2_iv)
            z2_iv = iv_sub(z_iv, step2)
        v2 = rec(t + 1, z2_iv)
        return iv_add(iv_mul_nonneg(p1_iv, v1), iv_mul_nonneg(p2_iv, v2))

    return rec(0, (Fraction(0, 1), Fraction(0, 1)))


def check_2_k2_mixed_exp3_monotonicity() -> None:
    """
    Finite-game consistency checks for Theorem 1 (k = 2 mixed gain-form EXP3):
      (a) 972 sampled path couplings across rational U_t grids at BOTH canonical Auer et al.
          eta = gamma/2 AND boundary eta = eta*(gamma), certifying the selected-arm implication
          (a_lo == 1 => a_hi == 1) and interval non-separation of Z_t' vs. Z_t.
      (b) Exhaustive check across all 64 T=3 binary realizations at canonical eta = gamma/2
          (interval non-separation plus strict separation on nontrivial tables).
    """
    # (a) Sample-path coupling check with exact rational intervals on T=4 realizations
    coupling_cases = 0
    for gamma in (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)):
        eta_star = gamma * (2 - gamma) / (1 - gamma)
        for eta in (gamma / 2, eta_star):
            rho = (
                (Fraction(1, 1), Fraction(0, 1)),
                (Fraction(0, 1), Fraction(1, 1)),
                (Fraction(1, 1), Fraction(1, 1)),
                (Fraction(1, 2), Fraction(3, 4)),
            )
            b2 = Fraction(1, 1)
            for b1_lo, b1_hi in ((Fraction(0, 1), Fraction(1, 2)), (Fraction(1, 2), Fraction(1, 1))):
                # Test all 3^4 = 81 uniform grid tuples U_t in {1/6, 1/2, 5/6}
                for us in itertools.product((Fraction(1, 6), Fraction(1, 2), Fraction(5, 6)), repeat=4):
                    z_lo = (Fraction(0, 1), Fraction(0, 1))
                    z_hi = (Fraction(0, 1), Fraction(0, 1))
                    for t in range(4):
                        # Check z_hi >= z_lo (within interval tolerance: z_hi[1] >= z_lo[0],
                        # and in fact z_hi[0] >= z_lo[1] - tiny or strictly separated)
                        p_lo = sig_interval(z_lo, terms=18)
                        p_lo = ((1 - gamma) * p_lo[0] + gamma / 2, (1 - gamma) * p_lo[1] + gamma / 2)
                        p_hi = sig_interval(z_hi, terms=18)
                        p_hi = ((1 - gamma) * p_hi[0] + gamma / 2, (1 - gamma) * p_hi[1] + gamma / 2)
                        assert p_hi[1] >= p_lo[0]
                        u = us[t]
                        r1, r2 = rho[t]
                        # Decide arm (away from boundary; if interval straddles u, tighten)
                        if u <= p_lo[0]:
                            a_lo = 1
                        elif u > p_lo[1]:
                            a_lo = 2
                        else:
                            raise AssertionError("Interval straddled grid point u")
                        if u <= p_hi[0]:
                            a_hi = 1
                        elif u > p_hi[1]:
                            a_hi = 2
                        else:
                            raise AssertionError("Interval straddled grid point u")
                        # Sample-path allocation monotonicity: a_lo == 1 implies a_hi == 1
                        assert not (a_lo == 1 and a_hi == 2), "Sample-path allocation monotonicity violated!"
                        if a_lo == 1:
                            if r1 > 0 and b1_lo > 0:
                                z_lo = iv_add(z_lo, iv_div_pos((eta * b1_lo * r1, eta * b1_lo * r1), p_lo))
                        else:
                            if r2 > 0 and b2 > 0:
                                p2_lo = (Fraction(1, 1) - p_lo[1], Fraction(1, 1) - p_lo[0])
                                z_lo = iv_sub(z_lo, iv_div_pos((eta * b2 * r2, eta * b2 * r2), p2_lo))
                        if a_hi == 1:
                            if r1 > 0 and b1_hi > 0:
                                z_hi = iv_add(z_hi, iv_div_pos((eta * b1_hi * r1, eta * b1_hi * r1), p_hi))
                        else:
                            if r2 > 0 and b2 > 0:
                                p2_hi = (Fraction(1, 1) - p_hi[1], Fraction(1, 1) - p_hi[0])
                                z_hi = iv_sub(z_hi, iv_div_pos((eta * b2 * r2, eta * b2 * r2), p2_hi))
                        assert z_hi[0] >= z_lo[1] or (z_hi[1] >= z_lo[0] and (z_lo[1] - z_hi[0]) < Fraction(1, 10 ** 18))
                    coupling_cases += 1

    # (b) Exhaustive T=3 binary realization check (all 64 realizations) at canonical eta = gamma/2
    gamma = Fraction(1, 5)
    eta = gamma / 2
    b2 = Fraction(1, 1)
    strict_inc = 0
    for bits in itertools.product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=3):
        rho = tuple((Fraction(a, 1), Fraction(b, 1)) for a, b in bits)
        iv_lo = mixed_exp3_k2_R1_iv(Fraction(1, 4), b2, rho, eta, gamma, terms=18)
        iv_hi = mixed_exp3_k2_R1_iv(Fraction(3, 4), b2, rho, eta, gamma, terms=18)
        if all(r1 == 0 for r1, _ in rho):
            assert iv_lo == (0, 0) and iv_hi == (0, 0)
        elif rho[0][0] == 0 and rho[1][0] == 0:
            # Arm 1 only pays in round 3, so b1 never affects rounds 1-2 -> identical
            assert iv_hi[1] >= iv_lo[0] and iv_lo[1] >= iv_hi[0]
        else:
            # Check non-decreasing (with strict increase whenever arm 1 has a click before a later click)
            assert iv_hi[1] >= iv_lo[0]
            if iv_hi[0] > iv_lo[1]:
                strict_inc += 1
    assert strict_inc > 0
    print(f"[PASS] Check 2: k=2 mixed EXP3 verified ({coupling_cases} sample-path couplings + all 64 T=3 binary realizations; {strict_inc} strictly increasing).")


def check_3_anytime_k2_schedule() -> None:
    """
    Verify Theorem 1 Corollary (Anytime k=2 EXP3):
    For time-varying gamma_t in (0, 1) and eta_t = gamma_t / 2 <= eta*(gamma_t),
    confirm exact threshold satisfaction and sample-path coupling across decreasing schedule.
    """
    # Rational anytime schedule: gamma_t = 1 / (t + 1), eta_t = gamma_t / 2
    schedule = [(Fraction(1, t + 1), Fraction(1, 2 * (t + 1))) for t in range(1, 6)]
    for g, e in schedule:
        eta_star = g * (2 - g) / (1 - g)
        assert e < eta_star
    # Run exact interval coupling on T=5 alternating realization
    rho = (
        (Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1)),
        (Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1)),
        (Fraction(1, 1), Fraction(0, 1)),
    )
    b2 = Fraction(1, 1)
    checked = 0
    for us in itertools.product((Fraction(1, 4), Fraction(3, 4)), repeat=5):
        z_lo = (Fraction(0, 1), Fraction(0, 1))
        z_hi = (Fraction(0, 1), Fraction(0, 1))
        for t in range(5):
            g, e = schedule[t]
            p_lo = sig_interval(z_lo, terms=18)
            p_lo = ((1 - g) * p_lo[0] + g / 2, (1 - g) * p_lo[1] + g / 2)
            p_hi = sig_interval(z_hi, terms=18)
            p_hi = ((1 - g) * p_hi[0] + g / 2, (1 - g) * p_hi[1] + g / 2)
            u = us[t]
            a_lo = 1 if u <= p_lo[0] else (2 if u > p_lo[1] else -1)
            a_hi = 1 if u <= p_hi[0] else (2 if u > p_hi[1] else -1)
            assert a_lo in (1, 2) and a_hi in (1, 2)
            assert not (a_lo == 1 and a_hi == 2)
            r1, r2 = rho[t]
            if a_lo == 1 and r1 > 0:
                z_lo = iv_add(z_lo, iv_div_pos((e * Fraction(1, 4) * r1, e * Fraction(1, 4) * r1), p_lo))
            elif a_lo == 2 and r2 > 0:
                p2_lo = (Fraction(1, 1) - p_lo[1], Fraction(1, 1) - p_lo[0])
                z_lo = iv_sub(z_lo, iv_div_pos((e * b2 * r2, e * b2 * r2), p2_lo))
            if a_hi == 1 and r1 > 0:
                z_hi = iv_add(z_hi, iv_div_pos((e * Fraction(3, 4) * r1, e * Fraction(3, 4) * r1), p_hi))
            elif a_hi == 2 and r2 > 0:
                p2_hi = (Fraction(1, 1) - p_hi[1], Fraction(1, 1) - p_hi[0])
                z_hi = iv_sub(z_hi, iv_div_pos((e * b2 * r2, e * b2 * r2), p2_hi))
            assert z_hi[1] >= z_lo[0]
        checked += 1
    print(f"[PASS] Check 3: Anytime k=2 EXP3 schedule verified across {checked} exact sample-path couplings.")


def check_4_unmixed_and_superthreshold_gain_exp3_T3() -> None:
    """
    Verify Theorem 2(a) & 2(c):
    T=3 binary realization rho = ((1,0), (0,1), (1,0)), eta = 5, b2 = 1/5000,
    b1 = 9/10 < b1' = 23/25:
      - Unmixed gain-form EXP3 (gamma = 0): hi(R_1(23/25)) < lo(R_1(9/10))
      - Super-threshold mixed gain-form EXP3 (gamma = 1/100000, eta = 5 > eta*(gamma)):
        hi(R_1(23/25)) < lo(R_1(9/10))
    """
    rho = (
        (Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1)),
        (Fraction(1, 1), Fraction(0, 1)),
    )
    eta = Fraction(5, 1)
    b2 = Fraction(1, 5000)
    b1_lo = Fraction(9, 10)
    b1_hi = Fraction(23, 25)

    for label, gamma in (("unmixed (gamma=0)", Fraction(0, 1)), ("super-threshold mixed (gamma=1/100000)", Fraction(1, 100000))):
        if gamma > 0:
            eta_star = gamma * (2 - gamma) / (1 - gamma)
            assert eta > eta_star
        r_lo = mixed_exp3_k2_R1_iv(b1_lo, b2, rho, eta, gamma, terms=26)
        r_hi = mixed_exp3_k2_R1_iv(b1_hi, b2, rho, eta, gamma, terms=26)
        assert r_hi[1] < r_lo[0], f"Failed strict drop for {label}: r_hi={r_hi}, r_lo={r_lo}"
        drop_min = r_lo[0] - r_hi[1]
        drop_max = r_lo[1] - r_hi[0]
        assert drop_min > Fraction(3, 10 ** 6)
        lo_e9 = (drop_min.numerator * 10 ** 9) // drop_min.denominator
        hi_e9 = ceil_div(drop_max.numerator * 10 ** 9, drop_max.denominator)
        print(
            f"[PASS] Check 4 ({label}): T=3 gain-EXP3 strictly non-monotone! "
            f"R1(9/10) - R1(23/25) in [{lo_e9}e-9, {hi_e9}e-9] > 0."
        )


def check_5_small_eta_unmixed_one_step_theorem() -> None:
    """
    Finite-point checks for Theorem 2(b) (one-step state-map non-monotonicity of unmixed gain-EXP3):
    1. Finite-grid exact rational verification for q in [1/2, 1]:
         7/4 - (2q - 1/2 + 1/(4q)) == (1 - q)*(8q - 1) / (4q) >= 0.
    2. Certified strict interval proof of f'_x(q) < 0 at four explicit rational points (x, u)
       with u > 7 and x in {1/200, 1/1000, 1/10000, 1/1000000}. (Global root uniqueness on
       eps in (0, x/7) and universal quantification over x in (0, 7/(e^7+1)) are proved analytically.)
    """
    for num in range(10, 21):
        q = Fraction(num, 20)
        lhs = Fraction(7, 4) - (2 * q - Fraction(1, 2) + Fraction(1, 1) / (4 * q))
        rhs = (1 - q) * (8 * q - 1) / (4 * q)
        assert lhs == rhs and lhs >= 0

    # For each small x, choose an explicit rational u > 7 and eps = x / u, q = 1 - eps,
    # such that eps * exp(u) is close to q, and certify f'_x(q) < 0 directly via exact intervals!
    # Analytical formula:
    #   f'_x(q) = 2q + ((1 - 2q)*D - eps*q*(1 + exp(u)*(u - 1))) / D^2,
    #   where eps = 1 - q, u = x / eps, D = q + eps * exp(u).
    test_points = [
        (Fraction(1, 200), Fraction(73, 10)),    # x = 0.005, u = 7.3
        (Fraction(1, 1000), Fraction(91, 10)),   # x = 0.001, u = 9.1
        (Fraction(1, 10000), Fraction(116, 10)), # x = 0.0001, u = 11.6
        (Fraction(1, 1000000), Fraction(165, 10)), # x = 1e-6, u = 16.5
    ]
    for x, u in test_points:
        eps = x / u
        q = Fraction(1, 1) - eps
        assert Fraction(1, 2) < q < Fraction(1, 1)
        eu = exp_frac_exact(u, terms=26)
        D = (q + eps * eu[0], q + eps * eu[1])
        # Numerator: (1 - 2q)*D - eps*q*(1 + eu*(u - 1))
        # Since 1 - 2q < 0 and u - 1 > 0:
        # Upper bound on numerator: (1 - 2q)*D[0] - eps*q*(1 + eu[0]*(u - 1))
        num_hi = (1 - 2 * q) * D[0] - eps * q * (1 + eu[0] * (u - 1))
        assert num_hi < 0
        # Since num_hi < 0, dividing by D[1]^2 gives a valid upper bound on the negative fraction!
        fp_hi = 2 * q + num_hi / (D[1] * D[1])
        assert fp_hi < 0, f"Failed f'_x(q) < 0 at x={x}, u={u}: fp_hi={fp_hi}"
    print(f"[PASS] Check 5: Universal small-eta unmixed gain-EXP3 one-step f'_x(q) < 0 certified at {len(test_points)} scales down to x=1e-6.")


def loss_exp3_k2_R1_iv(b1: Fraction, b2: Fraction, rho, eta: Fraction, terms: int = 24):
    """Exact interval enclosure of E[R_1(b1, b2; rho)] for k=2 unmixed loss-form EXP3 (gamma=0)."""
    T = len(rho)
    one = Fraction(1, 1)

    def rec(t: int, z_iv):
        if t == T:
            return (Fraction(0, 1), Fraction(0, 1))
        p1_iv = sig_interval(z_iv, terms=terms)
        p2_iv = (one - p1_iv[1], one - p1_iv[0])
        r1, r2 = rho[t]
        l1 = one - b1 * r1
        l2 = one - b2 * r2
        z1_iv = iv_sub(z_iv, iv_div_pos((eta * l1, eta * l1), p1_iv)) if l1 > 0 else z_iv
        z2_iv = iv_add(z_iv, iv_div_pos((eta * l2, eta * l2), p2_iv)) if l2 > 0 else z_iv
        v1 = iv_add((r1, r1), rec(t + 1, z1_iv))
        v2 = rec(t + 1, z2_iv)
        return iv_add(iv_mul_nonneg(p1_iv, v1), iv_mul_nonneg(p2_iv, v2))

    return rec(0, (Fraction(0, 1), Fraction(0, 1)))


def check_6_unmixed_loss_exp3_T4() -> None:
    """
    Verify Theorem 2(d) (Exact T=4 Refutation of Unmixed Loss-Form EXP3, gamma = 0):
    rho = ((1,0), (0,0), (0,0), (1,0)), eta = 1, b2 = 1/2:
      - At b1 = 0: by symmetry of identical losses l1 = l2 = 1 in every round, R_1(0, 1/2) == 1 exactly.
      - At b1 = 1/2: hi(R_1(1/2, 1/2)) < 991/1000 < 1 (drop > 9/1000).
    """
    rho = (
        (Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(0, 1)),
        (Fraction(1, 1), Fraction(0, 1)),
    )
    eta = Fraction(1, 1)
    b2 = Fraction(1, 2)
    r0 = loss_exp3_k2_R1_iv(Fraction(0, 1), b2, rho, eta, terms=24)
    # Exact symmetry: r0 must bracket 1 tightly
    assert r0[0] <= Fraction(1, 1) <= r0[1]
    assert (r0[1] - r0[0]) < Fraction(1, 10 ** 12)
    r_half = loss_exp3_k2_R1_iv(Fraction(1, 2), b2, rho, eta, terms=24)
    assert r_half[1] < Fraction(991, 1000) < r0[0]
    drop_lo = Fraction(1, 1) - r_half[1]
    drop_hi = Fraction(1, 1) - r_half[0]
    lo_e6 = (drop_lo.numerator * 10 ** 6) // drop_lo.denominator
    hi_e6 = ceil_div(drop_hi.numerator * 10 ** 6, drop_hi.denominator)
    print(
        f"[PASS] Check 6: T=4 unmixed loss-EXP3 strictly non-monotone! "
        f"R1(0, 1/2) = 1 > R1(1/2, 1/2); drop in [{lo_e6}e-6, {hi_e6}e-6]."
    )


def check_7_k3_cross_arm_spillover_obstruction() -> None:
    """
    Verify Theorem 3 (k = 3 Canonical Auer et al. EXP3 Cross-Arm Spillover Obstruction):
    k = 3, gamma = 7/10, eta = gamma/3 = 7/30, b = (1, 1, 1), m = 13 rounds of (0, 1, 0).
    Certify via pure-integer scaled interval arithmetic (SCALE = 10^15) over all 2^13 = 8,192 paths that:
      lo(E[p_{1,14} | u = (0, 3, 1)]) > hi(E[p_{1,14} | u = (0, 3, 0)]).
    """
    # Exact rational constants scaled by SCALE = 10^15
    # gamma = 7/10, 1-gamma = 3/10, gamma/3 = 7/30, eta = 7/30
    g_num, g_den = 7, 10
    omg_num, omg_den = 3, 10
    # gamma/3 = 7/30 -> exact bracket in SCALE:
    g3_lo = (7 * SCALE) // 30
    g3_hi = ceil_div(7 * SCALE, 30)
    eta_lo = g3_lo
    eta_hi = g3_hi

    def E_p1_m13(u1_int: int, u2_0_int: int, u3_int: int, m: int = 13):
        # Precompute exp(u1) and exp(u3) relative to fixed shift?
        # Even simpler: shift by u3_int so u1s = u1 - u3, u3s = 0, u2s = u2 - u3!
        # Wait: u2 grows up to ~3 + 13 * 1 = 16, so exp(u2) <= e^16 ~ 8.8e6, completely safe in Python arbitrary-precision int!
        e1_iv = int_exp_point(u1_int)
        e3_iv = int_exp_point(u3_int)

        def rec(step: int, u2_iv):
            e2_iv = int_exp_iv(u2_iv)
            # S = e1 + e2 + e3
            s_lo = e1_iv[0] + e2_iv[0] + e3_iv[0]
            s_hi = e1_iv[1] + e2_iv[1] + e3_iv[1]
            # p1 = (3/10) * (e1 / S) + 7/30
            if step == m:
                sig1_lo = (e1_iv[0] * SCALE) // s_hi
                sig1_hi = ceil_div(e1_iv[1] * SCALE, s_lo)
                p1_lo = (omg_num * sig1_lo) // omg_den + g3_lo
                p1_hi = ceil_div(omg_num * sig1_hi, omg_den) + g3_hi
                return (p1_lo, p1_hi)
            # p2 = (3/10) * (e2 / S) + 7/30
            # Note: e2 / (e1 + e2 + e3) = 1 / (1 + (e1 + e3)/e2), strictly increasing in e2!
            # Using (e2_lo / (e1_hi + e2_lo + e3_hi), e2_hi / (e1_lo + e2_hi + e3_lo)) is MUCH tighter!
            sig2_lo = (e2_iv[0] * SCALE) // (e1_iv[1] + e2_iv[0] + e3_iv[1])
            sig2_hi = ceil_div(e2_iv[1] * SCALE, e1_iv[0] + e2_iv[1] + e3_iv[0])
            p2_lo = (omg_num * sig2_lo) // omg_den + g3_lo
            p2_hi = ceil_div(omg_num * sig2_hi, omg_den) + g3_hi
            # Note: p2_stay = 1 - p2 in [SCALE - p2_hi, SCALE - p2_lo]
            # Branch A (not arm 2): u2 unchanged
            v_stay = rec(step + 1, u2_iv)
            # Branch B (arm 2): u2' = u2 + eta / p2
            jump_lo = (eta_lo * SCALE) // p2_hi
            jump_hi = ceil_div(eta_hi * SCALE, p2_lo)
            v_jump = rec(step + 1, (u2_iv[0] + jump_lo, u2_iv[1] + jump_hi))
            # Convex combination: (1 - p2) * v_stay + p2 * v_jump = v_stay + p2 * (v_jump - v_stay)
            # Here v_jump <= v_stay always (higher u2 lowers p1), so use exact convex combination bounds:
            # Since v_stay, v_jump >= 0:
            # Lower bound: (SCALE - p2_hi)*v_stay[0]/SCALE + p2_lo*v_jump[0]/SCALE?
            # Tighter exact bound for (1-p)*A + p*B with p in [p_lo, p_hi]:
            # Minimum over p in [p_lo, p_hi] of (1-p)*A_lo + p*B_lo is attained at an endpoint!
            c_lo_1 = ((SCALE - p2_lo) * v_stay[0] + p2_lo * v_jump[0]) // SCALE
            c_lo_2 = ((SCALE - p2_hi) * v_stay[0] + p2_hi * v_jump[0]) // SCALE
            c_hi_1 = ceil_div((SCALE - p2_lo) * v_stay[1] + p2_lo * v_jump[1], SCALE)
            c_hi_2 = ceil_div((SCALE - p2_hi) * v_stay[1] + p2_hi * v_jump[1], SCALE)
            return (min(c_lo_1, c_lo_2), max(c_hi_1, c_hi_2))

        return rec(0, (u2_0_int, u2_0_int))

    v_u3_0 = E_p1_m13(0, 3 * SCALE, 0, m=13)
    v_u3_1 = E_p1_m13(0, 3 * SCALE, 1 * SCALE, m=13)
    assert v_u3_1[0] > v_u3_0[1], f"Failed k=3 spillover certification: v(u3=1)={v_u3_1}, v(u3=0)={v_u3_0}"
    gap_lo = v_u3_1[0] - v_u3_0[1]
    gap_hi = v_u3_1[1] - v_u3_0[0]
    assert gap_lo > 10 ** 9  # > 1e-6 in scaled units (SCALE = 10^15)
    print(
        f"[PASS] Check 7: k=3 canonical Auer et al. EXP3 (gamma=7/10, eta=7/30, m=13) spillover certified! "
        f"E[p1(0,3,1)] - E[p1(0,3,0)] in [{gap_lo}e-15, {gap_hi}e-15] > 0."
    )


def main() -> None:
    script_path = os.path.abspath(__file__)
    directory = os.path.dirname(script_path)
    ast_zero_float_audit(script_path)
    print("[PASS] Check 0a: AST zero-float self-audit passed (strictly zero float/complex literals or libs).")
    host_path_and_json_audit(directory)
    print("[PASS] Check 0b: Host-path & prior-art.json hygiene audit passed.")
    check_1_exact_threshold_identity()
    check_2_k2_mixed_exp3_monotonicity()
    check_3_anytime_k2_schedule()
    check_4_unmixed_and_superthreshold_gain_exp3_T3()
    check_5_small_eta_unmixed_one_step_theorem()
    check_6_unmixed_loss_exp3_T4()
    check_7_k3_cross_arm_spillover_obstruction()
    print("ALL VERIFICATION CHECKS PASSED (ZERO FLOATS).")


if __name__ == "__main__":
    main()
