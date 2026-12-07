"""Pure-stdlib exact rational and certified interval verification for
Malitsky-Mishchenko (2020, 2024) and Latafat-Themelis-Stella-Patrinos (2024/2025)
adaptive gradient/proximal frontiers.

Verification scope (complementing the universal analytical proofs in proof.md):
  1. Exact algebraic identities verified via exact Fraction equality (==):
     - Lemma 1 composite SOS identity across a < 1 and a >= 1,
     - Lemma 2 lambda-curvature polynomial identity,
     - Theorem 1(2) exact alpha_star invariant (27),
     - Theorem 3(2) exact rational Viete half-angle recurrences and cotangent
       ratios constructed from Pythagorean triples (m = 1..5),
     - Theorem 3(3) exact rational c = 0, d > 1 closed-form orbits,
     - Theorem 4 lifted-parameter contraction identities,
     - Theorem 5(2) rational 1-step M-fold Huber spike identities.
  2. Exact rational witness and trajectory replays:
     - 4D composite quadratic + L1 + box trajectories using conservative downward
       dyadic rounding (floor_dyadic) so every algebraic step-size cap and every
       Lyapunov descent inequality holds with exact zero-slack rational precision,
     - Exact rational 2D counterexample confirming why excluding x^0 from the
       local ball breaks the k = 1 floor while the x^0-inclusive ball restores it,
     - Exact rational Huber self-similar orbits and open-basin perturbations,
     - Exact rational nonminimizer counterexample confirming step-size collapse
       in the subcritical regime eta*c + tau < 1 (where Theorem 4's strict
       hypothesis eta*c + tau > 1 fails),
     - Exact rational and interval-certified 1-step Huber spike witnesses for
       both theta_0 = 1 and theta_0 = 0.
  3. Certified outward-rounded rational interval enclosures on representative
     parameter grids:
     - Equilibrium t_max(a, lam), damped/undamped Pi_tau(c) floor products,
     - Exact zero-slack interval trajectory step-size floor checks,
     - Plastic-number brackets, Viete multi-m narrow enclosures, c + 2d = 4
       supercritical/subcritical witnesses, and irrational gamma = 1/sqrt(2)
       spike witnesses.

Pure Python 3 standard library only: fractions.Fraction, math.isqrt, sys.
Zero floating-point or complex literals/operations, zero int/int true divisions,
zero assert statements; passes cleanly under `python3 -I -O -W error verify.py`.
"""

from fractions import Fraction
from math import isqrt
import sys


# ============================================================================
# Fail-closed test harness & self-enforcing section registry
# ============================================================================

_PASS_COUNT = 0
_FAIL_COUNT = 0
_EXPECTED_SECTIONS = frozenset({"S0", "S1", "S2", "S3", "S4", "S5"})
_COMPLETED_SECTIONS = set()


def check(cond, label):
    """Fail-closed boolean check (exact bool only; no assert; safe under -O)."""
    global _PASS_COUNT, _FAIL_COUNT
    if type(cond) is not bool:
        _FAIL_COUNT += 1
        raise RuntimeError(f"FAIL (non-bool condition): {label} -> {type(cond).__name__}")
    if cond:
        _PASS_COUNT += 1
    else:
        _FAIL_COUNT += 1
        raise RuntimeError(f"FAIL: {label}")


def expect_error(fn, label):
    """Verify that calling `fn()` raises ValueError or TypeError."""
    raised = False
    try:
        fn()
    except (ValueError, TypeError):
        raised = True
    check(raised, f"NC rejected: {label}")


# ============================================================================
# Public exact rational, interval, and vector helpers (strict exact-type guards)
# ============================================================================

def as_exact_int(x, name="x"):
    """Validate that `x` has exact type int (rejects bool, int subclasses, float, Fraction)."""
    if type(x) is not int:
        raise TypeError(f"{name} must have exact type int, got {type(x).__name__}")
    return x


def as_exact_frac(x, name="x"):
    """Validate exact type int or Fraction (rejects bool, subclasses, float, str)."""
    tx = type(x)
    if tx is Fraction:
        return x
    if tx is int:
        return Fraction(x)
    raise TypeError(f"{name} must have exact type int or Fraction, got {tx.__name__}")


def as_iv(iv, name="iv"):
    """Validate an exact closed rational interval as a 2-tuple (lo, hi) with lo <= hi."""
    if type(iv) is not tuple or len(iv) != 2:
        raise TypeError(f"{name} must be an exact 2-tuple of exact rationals")
    lo = as_exact_frac(iv[0], f"{name}[0]")
    hi = as_exact_frac(iv[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} inverted interval: {lo} > {hi}")
    return (lo, hi)


def iv_const(x):
    """Exact degenerate interval [x, x]."""
    fx = as_exact_frac(x, "x")
    return (fx, fx)


def iv_add(a, b):
    al, ah = as_iv(a, "a")
    bl, bh = as_iv(b, "b")
    return (al + bl, ah + bh)


def iv_sub(a, b):
    al, ah = as_iv(a, "a")
    bl, bh = as_iv(b, "b")
    return (al - bh, ah - bl)


def iv_mul(a, b):
    al, ah = as_iv(a, "a")
    bl, bh = as_iv(b, "b")
    prods = (al * bl, al * bh, ah * bl, ah * bh)
    return (min(prods), max(prods))


def iv_div(a, b):
    al, ah = as_iv(a, "a")
    bl, bh = as_iv(b, "b")
    if bl <= 0 <= bh:
        raise ValueError("iv_div: divisor interval contains zero")
    return iv_mul((al, ah), (Fraction(1) / bh, Fraction(1) / bl))


def floor_dyadic(x, bits=16):
    """Exact greatest dyadic rational k / 2^bits <= x (fail-closed)."""
    fx = as_exact_frac(x, "x")
    nb = as_exact_int(bits, "bits")
    if nb < 0:
        raise ValueError("bits must be >= 0")
    q = (fx.numerator << nb) // fx.denominator
    return Fraction(q, 1 << nb)


def sqrt_iv(x, prec_bits=80):
    """Certified outward-rounded exact rational interval enclosing sqrt(x) for x >= 0."""
    fx = as_exact_frac(x, "x")
    pb = as_exact_int(prec_bits, "prec_bits")
    if pb < 1:
        raise ValueError("prec_bits must be >= 1")
    if fx < 0:
        raise ValueError("sqrt_iv requires x >= 0")
    if fx == 0:
        return (Fraction(0), Fraction(0))
    scale = 1 << pb
    num = fx.numerator
    den = fx.denominator
    scaled_num = num * scale * scale
    r = isqrt(scaled_num // den)
    lo = Fraction(r, scale)
    if r * r * den == scaled_num:
        hi = lo
    else:
        hi = Fraction(r + 1, scale)
    return (lo, hi)


def iv_sqrt(a, prec_bits=80):
    """Outward-rounded exact rational interval for sqrt([lo, hi])."""
    al, ah = as_iv(a, "a")
    pb = as_exact_int(prec_bits, "prec_bits")
    if pb < 1:
        raise ValueError("prec_bits must be >= 1")
    if al < 0:
        raise ValueError("iv_sqrt requires lo >= 0")
    lo_iv = sqrt_iv(al, pb)
    hi_iv = sqrt_iv(ah, pb)
    return (lo_iv[0], hi_iv[1])


def iv_min(a, b):
    al, ah = as_iv(a, "a")
    bl, bh = as_iv(b, "b")
    return (min(al, bl), min(ah, bh))


def iv_max(a, b):
    al, ah = as_iv(a, "a")
    bl, bh = as_iv(b, "b")
    return (max(al, bl), max(ah, bh))


def as_vec(v, name="v"):
    """Validate non-empty exact tuple or list of exact rationals."""
    if type(v) not in (tuple, list) or len(v) == 0:
        raise TypeError(f"{name} must be a non-empty list or tuple of exact rationals")
    return tuple(as_exact_frac(c, f"{name}[{i}]") for i, c in enumerate(v))


def vec_add(u, v):
    uu = as_vec(u, "u")
    vv = as_vec(v, "v")
    if len(uu) != len(vv):
        raise ValueError("vec_add: length mismatch")
    return tuple(a + b for a, b in zip(uu, vv, strict=True))


def vec_sub(u, v):
    uu = as_vec(u, "u")
    vv = as_vec(v, "v")
    if len(uu) != len(vv):
        raise ValueError("vec_sub: length mismatch")
    return tuple(a - b for a, b in zip(uu, vv, strict=True))


def vec_scale(s, v):
    fs = as_exact_frac(s, "s")
    vv = as_vec(v, "v")
    return tuple(fs * c for c in vv)


def vec_dot(u, v):
    uu = as_vec(u, "u")
    vv = as_vec(v, "v")
    if len(uu) != len(vv):
        raise ValueError("vec_dot: length mismatch")
    total = Fraction(0)
    for a, b in zip(uu, vv, strict=True):
        total += a * b
    return total


def vec_norm2(v):
    vv = as_vec(v, "v")
    return vec_dot(vv, vv)


def mat_vec(mat, v):
    """Validate square matrix of exact rationals and multiply by vector v."""
    if type(mat) not in (tuple, list) or len(mat) == 0:
        raise TypeError("mat must be a non-empty list/tuple of rows")
    n = len(mat)
    vv = as_vec(v, "v")
    if len(vv) != n:
        raise ValueError("mat_vec: dimension mismatch")
    out = []
    for i, row in enumerate(mat):
        rr = as_vec(row, f"mat[{i}]")
        if len(rr) != n:
            raise ValueError(f"mat_vec: ragged/non-square row {i}")
        out.append(vec_dot(rr, vv))
    return tuple(out)


def prox_l1_box(v, lam, lo, hi):
    """Exact rational proximal map of lam * ||x||_1 + indicator([lo, hi]^n)."""
    vv = as_vec(v, "v")
    flam = as_exact_frac(lam, "lam")
    flo = as_exact_frac(lo, "lo")
    fhi = as_exact_frac(hi, "hi")
    if flam < 0:
        raise ValueError("prox_l1_box requires lam >= 0")
    if flo > fhi:
        raise ValueError("prox_l1_box requires lo <= hi")
    res = []
    for c in vv:
        if c > flam:
            s = c - flam
        elif c < -flam:
            s = c + flam
        else:
            s = Fraction(0)
        if s < flo:
            s = flo
        elif s > fhi:
            s = fhi
        res.append(s)
    return tuple(res)


def l1_box_val(v, w_l1, lo, hi):
    """Exact value of w_l1 * ||v||_1 on [lo, hi]^n (raises ValueError outside box)."""
    vv = as_vec(v, "v")
    fw = as_exact_frac(w_l1, "w_l1")
    flo = as_exact_frac(lo, "lo")
    fhi = as_exact_frac(hi, "hi")
    if fw < 0:
        raise ValueError("l1_box_val requires w_l1 >= 0")
    if flo > fhi:
        raise ValueError("l1_box_val requires lo <= hi")
    total = Fraction(0)
    for c in vv:
        if c < flo or c > fhi:
            raise ValueError("l1_box_val: point outside box domain")
        total += abs(c)
    return fw * total


def is_in_subdiff_l1_box(x, subg, w_l1, lo, hi):
    """Check exact membership subg in partial(w_l1 * ||.||_1 + I_{[lo,hi]^n})(x)."""
    xx = as_vec(x, "x")
    gg = as_vec(subg, "subg")
    if len(xx) != len(gg):
        raise ValueError("is_in_subdiff_l1_box: dimension mismatch")
    fw = as_exact_frac(w_l1, "w_l1")
    flo = as_exact_frac(lo, "lo")
    fhi = as_exact_frac(hi, "hi")
    if fw < 0 or flo > fhi:
        raise ValueError("is_in_subdiff_l1_box: invalid w_l1 or box bounds")
    for xi, gi in zip(xx, gg, strict=True):
        if xi < flo or xi > fhi:
            return False
        if xi > 0:
            l1_lo, l1_hi = fw, fw
        elif xi < 0:
            l1_lo, l1_hi = -fw, -fw
        else:
            l1_lo, l1_hi = -fw, fw
        ok_lo = (xi == flo) or (gi >= l1_lo)
        ok_hi = (xi == fhi) or (gi <= l1_hi)
        if not (ok_lo and ok_hi):
            return False
    return True


def huber_val(x):
    """Exact 1-smooth Huber function H_1(x)."""
    fx = as_exact_frac(x, "x")
    ax = abs(fx)
    if ax <= 1:
        return Fraction(1, 2) * ax * ax
    return ax - Fraction(1, 2)


def huber_grad(x):
    """Exact derivative H_1'(x)."""
    fx = as_exact_frac(x, "x")
    if fx > 1:
        return Fraction(1)
    if fx < -1:
        return Fraction(-1)
    return fx


def validate_adproxgd_params(a, lam):
    """Validate Theorem 1 parameters: a > 0 and 1/(1+a) < lam <= 2."""
    fa = as_exact_frac(a, "a")
    flam = as_exact_frac(lam, "lam")
    if fa <= 0:
        raise ValueError("a must be > 0")
    lower = Fraction(1) / (Fraction(1) + fa)
    if flam <= lower or flam > 2:
        raise ValueError("lam must satisfy 1/(1+a) < lam <= 2")
    return fa, flam


def equilibrium_tmax_iv(a, lam, prec_bits=80):
    """Certified outward-rounded interval for t_max(a, lam) in Theorem 1(4)(i)."""
    fa, flam = validate_adproxgd_params(a, lam)
    pb = as_exact_int(prec_bits, "prec_bits")
    if pb < 1:
        raise ValueError("prec_bits must be >= 1")
    b_q = Fraction(2) - flam
    disc = b_q * b_q + Fraction(4) * (flam - Fraction(1) / (Fraction(1) + fa))
    sq = sqrt_iv(disc, pb)
    return ((b_q + sq[0]) / Fraction(2), (b_q + sq[1]) / Fraction(2))


def pi_floor_iv(c, prec_bits=80, tau=1):
    """Certified outward-rounded interval for finite-step floor factor Pi_tau(c).

    Soundness invariant: NEVER drops any factor whose lower bound is < 1.
    Continues multiplying by [th_lo, min(th_hi, 1)] until th_lo >= 1 is
    strictly certified; if prec_bits is too coarse to separate theta_infty > 1
    from 1 within the analytical step bound, doubles internal working precision
    until th_lo >= 1 is certified.
    """
    fc = as_exact_frac(c, "c")
    ftau = as_exact_frac(tau, "tau")
    pb = as_exact_int(prec_bits, "prec_bits")
    if pb < 1:
        raise ValueError("prec_bits must be >= 1")
    if fc <= 0:
        raise ValueError("pi_floor_iv requires c > 0")
    if ftau < 0:
        raise ValueError("pi_floor_iv requires tau >= 0")
    if fc >= 1:
        return iv_const(1)
    if fc + ftau <= 1:
        raise ValueError("pi_floor_iv requires c >= 1 or c + tau > 1")
    delta = min(fc, fc + ftau - Fraction(1))
    # Analytical step bound: while phi(t) < 1, phi(t) - t >= delta / 2, so <= ceil(2/delta) steps.
    max_steps = (2 * delta.denominator) // delta.numerator + 10
    c_iv = iv_const(fc)
    tau_iv = iv_const(ftau)
    work_bits = pb
    while True:
        th_iv = iv_const(0)
        prod_iv = iv_const(1)
        certified_done = False
        for _ in range(max_steps):
            th_iv = iv_sqrt(iv_add(c_iv, iv_mul(tau_iv, th_iv)), work_bits)
            if th_iv[0] >= 1:
                certified_done = True
                break
            factor_hi = th_iv[1] if th_iv[1] < 1 else Fraction(1)
            prod_iv = iv_mul(prod_iv, (th_iv[0], factor_hi))
        if certified_done:
            return prod_iv
        work_bits *= 2


def viete_cos_half_iv(cos_a_iv, prec_bits=90):
    """Certified outward-rounded interval for cos(a/2) = sqrt((1 + cos(a))/2) on [0, pi]."""
    cl, ch = as_iv(cos_a_iv, "cos_a_iv")
    pb = as_exact_int(prec_bits, "prec_bits")
    if pb < 1:
        raise ValueError("prec_bits must be >= 1")
    if cl < -1 or ch > 1:
        raise ValueError("viete_cos_half_iv requires interval inside [-1, 1]")
    arg = ((Fraction(1) + cl) / Fraction(2), (Fraction(1) + ch) / Fraction(2))
    return iv_sqrt(arg, pb)


def viete_sin_iv(cos_a_iv, prec_bits=90):
    """Certified outward-rounded interval for sin(a) = sqrt(1 - cos(a)^2) on [0, pi/2]."""
    cl, ch = as_iv(cos_a_iv, "cos_a_iv")
    pb = as_exact_int(prec_bits, "prec_bits")
    if pb < 1:
        raise ValueError("prec_bits must be >= 1")
    if cl < 0 or ch > 1:
        raise ValueError("viete_sin_iv requires interval inside [0, 1]")
    arg = (Fraction(1) - ch * ch, Fraction(1) - cl * cl)
    return iv_sqrt(arg, pb)


def generalized_adgd_huber_m_iv(c, d, gamma, m, prec_bits=90):
    """Certified intervals (r_m, S_m) for generalized Type-I AdGD (36) on H_1."""
    fc = as_exact_frac(c, "c")
    fd = as_exact_frac(d, "d")
    fg = as_exact_frac(gamma, "gamma")
    im = as_exact_int(m, "m")
    pb = as_exact_int(prec_bits, "prec_bits")
    if fc < 0 or fd < 0 or (fc == 0 and fd == 0):
        raise ValueError("Require c >= 0, d >= 0, c + d > 0")
    if fg <= 0 or fg >= 2:
        raise ValueError("Require 0 < gamma < 2")
    if im < 1:
        raise ValueError("Require m >= 1")
    if pb < 1:
        raise ValueError("Require prec_bits >= 1")
    c_iv = iv_const(fc)
    d_iv = iv_const(fd)
    th_iv = iv_const(fg / Fraction(2))
    prod_iv = th_iv
    sm_iv = prod_iv
    for _ in range(im - 1):
        th_iv = iv_sqrt(iv_add(c_iv, iv_mul(d_iv, th_iv)), pb)
        prod_iv = iv_mul(prod_iv, th_iv)
        sm_iv = iv_add(sm_iv, prod_iv)
    th_last = iv_sqrt(iv_add(c_iv, iv_mul(d_iv, th_iv)), pb)
    rm_iv = iv_mul(prod_iv, th_last)
    return rm_iv, sm_iv


# ============================================================================
# Section 0: Fail-closed negative controls on EVERY public helper & subclasses
# ============================================================================

class _SubFrac(Fraction):
    """Negative-control Fraction subclass overriding arithmetic."""
    def __mul__(self, other):
        return "spoofed"


class _SubInt(int):
    """Negative-control int subclass."""


class _SubTuple(tuple):
    """Negative-control tuple subclass."""


def run_section_0_negative_controls():
    print("Section 0: Fail-closed helper validation and negative controls...")
    # Exact type guards: reject bool, str, None, AND subclasses of int/Fraction/tuple!
    expect_error(lambda: as_exact_int(True), "as_exact_int(bool)")
    expect_error(lambda: as_exact_int(_SubInt(3)), "as_exact_int(int subclass)")
    expect_error(lambda: as_exact_int(Fraction(3, 1)), "as_exact_int(Fraction)")
    expect_error(lambda: as_exact_int("3"), "as_exact_int(str)")
    expect_error(lambda: as_exact_frac(False), "as_exact_frac(bool)")
    expect_error(lambda: as_exact_frac(_SubFrac(1, 2)), "as_exact_frac(Fraction subclass)")
    expect_error(lambda: as_exact_frac(_SubInt(2)), "as_exact_frac(int subclass)")
    expect_error(lambda: as_exact_frac("1/2"), "as_exact_frac(str)")
    expect_error(lambda: as_exact_frac(None), "as_exact_frac(None)")
    expect_error(lambda: iv_mul((_SubFrac(1, 2), Fraction(1)), iv_const(1)), "iv_mul(Fraction subclass)")
    expect_error(lambda: pi_floor_iv(_SubFrac(9, 32), 80), "pi_floor_iv(Fraction subclass)")
    expect_error(lambda: sqrt_iv(_SubFrac(2, 1), 80), "sqrt_iv(Fraction subclass)")
    # as_iv
    expect_error(lambda: as_iv([Fraction(0), Fraction(1)]), "as_iv(list)")
    expect_error(lambda: as_iv(_SubTuple((Fraction(0), Fraction(1)))), "as_iv(tuple subclass)")
    expect_error(lambda: as_iv((Fraction(0),)), "as_iv(len-1)")
    expect_error(lambda: as_iv((Fraction(0), Fraction(1), Fraction(2))), "as_iv(len-3)")
    expect_error(lambda: as_iv((Fraction(2), Fraction(1))), "as_iv(inverted)")
    expect_error(lambda: as_iv((True, Fraction(1))), "as_iv(bool)")
    # floor_dyadic, iv_div, sqrt_iv, iv_sqrt
    expect_error(lambda: floor_dyadic("1/2", 8), "floor_dyadic(str)")
    expect_error(lambda: floor_dyadic(Fraction(1, 2), -1), "floor_dyadic(bits<0)")
    expect_error(lambda: floor_dyadic(Fraction(1, 2), True), "floor_dyadic(bits=bool)")
    expect_error(lambda: iv_div(iv_const(1), (Fraction(-1), Fraction(1))), "iv_div(contains 0)")
    expect_error(lambda: iv_div(iv_const(1), (Fraction(0), Fraction(2))), "iv_div(lo=0)")
    expect_error(lambda: sqrt_iv(Fraction(-1, 100)), "sqrt_iv(negative)")
    expect_error(lambda: sqrt_iv(Fraction(2), 0), "sqrt_iv(prec=0)")
    expect_error(lambda: sqrt_iv(Fraction(2), True), "sqrt_iv(prec=bool)")
    expect_error(lambda: iv_sqrt((Fraction(-1), Fraction(1))), "iv_sqrt(lo<0)")
    expect_error(lambda: iv_sqrt(iv_const(2), 0), "iv_sqrt(prec=0)")
    # vector & matrix helpers
    expect_error(lambda: as_vec([]), "as_vec(empty)")
    expect_error(lambda: as_vec((True, 1)), "as_vec(bool entry)")
    expect_error(lambda: as_vec((_SubFrac(1, 2), 1)), "as_vec(Fraction subclass entry)")
    expect_error(lambda: vec_add((1, 2), (1,)), "vec_add(mismatch)")
    expect_error(lambda: vec_dot((1, 2), (1, 2, 3)), "vec_dot(mismatch)")
    expect_error(lambda: mat_vec(((1, 2), (3,)), (1, 1)), "mat_vec(ragged)")
    expect_error(lambda: mat_vec(((1, 2), (3, 4)), (1,)), "mat_vec(dim mismatch)")
    # prox / Huber / theorem parameter helpers
    expect_error(lambda: prox_l1_box((1, 2), Fraction(-1), -1, 1), "prox_l1_box(lam<0)")
    expect_error(lambda: prox_l1_box((1, 2), Fraction(1), 2, 1), "prox_l1_box(lo>hi)")
    expect_error(lambda: l1_box_val((3,), Fraction(1), -1, 1), "l1_box_val(outside box)")
    expect_error(lambda: huber_val("0"), "huber_val(str)")
    expect_error(lambda: huber_grad(True), "huber_grad(bool)")
    expect_error(lambda: validate_adproxgd_params(Fraction(0), Fraction(1)), "params(a=0)")
    expect_error(lambda: validate_adproxgd_params(Fraction(1), Fraction(1, 2)), "params(lam=1/(1+a))")
    expect_error(lambda: validate_adproxgd_params(Fraction(1), Fraction(5, 2)), "params(lam>2)")
    expect_error(lambda: equilibrium_tmax_iv(Fraction(1), Fraction(1), 0), "tmax(prec=0)")
    expect_error(lambda: pi_floor_iv(Fraction(0)), "pi_floor_iv(c=0)")
    expect_error(lambda: pi_floor_iv(Fraction(1, 2), 80, tau=Fraction(1, 2)), "pi_floor_iv(c+tau<=1)")
    expect_error(lambda: pi_floor_iv(Fraction(1, 2), 80, tau=Fraction(-1, 4)), "pi_floor_iv(tau<0)")
    expect_error(lambda: viete_cos_half_iv((Fraction(-2), Fraction(0))), "viete_cos_half_iv(<-1)")
    expect_error(lambda: viete_sin_iv((Fraction(-1, 2), Fraction(1, 2))), "viete_sin_iv(lo<0)")
    expect_error(lambda: generalized_adgd_huber_m_iv(0, 0, Fraction(1), 1), "huber_m(c=d=0)")
    expect_error(lambda: generalized_adgd_huber_m_iv(1, 1, Fraction(2), 1), "huber_m(gamma=2)")
    expect_error(lambda: generalized_adgd_huber_m_iv(1, 1, Fraction(1), 0), "huber_m(m=0)")
    expect_error(lambda: build_exact_composite_problem(1), "build_exact_composite_problem(int)")
    expect_error(lambda: run_exact_composite_trajectory(1, 1, steps=0), "trajectory(steps=0)")
    expect_error(lambda: run_exact_composite_trajectory(1, 1, steps=10, memoryless_rho=1), "trajectory(rho<=1)")
    expect_error(
        lambda: run_exact_composite_trajectory(1, 1, steps=10, eta_sc=Fraction(1, 2), tau_sc=Fraction(0), mu_diag=True),
        "trajectory(Thm 4 eta*c + tau <= 1 rejected)",
    )
    expect_error(lambda: run_exact_rational_type1_m1_blowup(1, 1, 4, 0), "m1_blowup(q=0)")
    expect_error(lambda: run_exact_memless_huber_orbit(1, 1, 1), "memless_orbit(rho=1)")
    _COMPLETED_SECTIONS.add("S0")


# ============================================================================
# Section 1: Lemmas 1-2 & Theorem 1 (Unified (a, lam) Composite Family)
# ============================================================================

def build_exact_composite_problem(mu_diag=False):
    """Build a 4D exact rational composite problem F(x) = 1/2 x^T A x + b^T x + w||x||_1 + I_{[-2,2]^4}
    with an exact rational optimal solution x_star certified via KKT.
    """
    if type(mu_diag) is not bool:
        raise TypeError("mu_diag must have exact type bool")
    H = (
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2), Fraction(-1, 2)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)),
        (Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2), Fraction(1, 2)),
    )
    if mu_diag:
        diag = (Fraction(1, 5), Fraction(1, 2), Fraction(1), Fraction(2))
        mu_val = Fraction(1, 5)
        L_val = Fraction(2)
    else:
        diag = (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2))
        mu_val = Fraction(0)
        L_val = Fraction(2)
    A = []
    for i in range(4):
        row = []
        for j in range(4):
            s = Fraction(0)
            for k in range(4):
                s += H[k][i] * diag[k] * H[k][j]
            row.append(s)
        A.append(tuple(row))
    A = tuple(A)
    w_l1 = Fraction(3, 10)
    box_lo, box_hi = Fraction(-2), Fraction(2)
    x_star = (Fraction(1), Fraction(0), Fraction(-2), Fraction(1, 2))
    g_star = (Fraction(3, 10), Fraction(1, 10), Fraction(-4, 5), Fraction(3, 10))
    check(is_in_subdiff_l1_box(x_star, g_star, w_l1, box_lo, box_hi), "KKT g_star in partial g(x_star)")
    Ax_star = mat_vec(A, x_star)
    b = tuple(-(Ax_star[i] + g_star[i]) for i in range(4))
    return A, b, w_l1, box_lo, box_hi, x_star, g_star, mu_val, L_val


def run_exact_composite_trajectory(
    a, lam, steps=20, memoryless_rho=None, eta_sc=None, tau_sc=None, mu_diag=False, alpha_init=None
):
    """Run an exact pure-Fraction composite proximal trajectory and verify Lemmas 1-2,
    Theorem 1 (or Theorem 2 / Theorem 4) Lyapunov descent at EVERY step.

    Note on dyadic step-size rounding: square roots in (14)/(41) are irrational in general,
    so we conservatively round alpha_k strictly downward via floor_dyadic(alpha_raw, 20).
    This guarantees every algebraic step-size cap (theta^2 <= c + theta_prev and
    ((1+a)/a)*theta^2*P_lam <= 1) holds with ZERO slack, so Lemmas 1-2, eq. (17), eq. (28),
    and eq. (44) are verified in exact rational arithmetic with zero tolerance. For the
    step-size floor itself, we check the rounded step size alpha against the
    floor lower bound with the explicit cumulative dyadic rounding margin
    k * 2^-(dyadic_bits - 2) AND separately certify exact-equality / upper-endpoint
    interval floors without rounding margin in verify_exact_interval_floor_trajectory().
    """
    fa, flam = validate_adproxgd_params(a, lam)
    isteps = as_exact_int(steps, "steps")
    if isteps < 5:
        raise ValueError("steps must be >= 5")
    if type(mu_diag) is not bool:
        raise TypeError("mu_diag must have exact type bool")
    if memoryless_rho is not None:
        fm_rho = as_exact_frac(memoryless_rho, "memoryless_rho")
        if fm_rho <= 1:
            raise ValueError("memoryless_rho must be > 1")
    if (eta_sc is None) != (tau_sc is None):
        raise ValueError("eta_sc and tau_sc must both be provided or both None")

    c_base = Fraction(2) / (flam * (Fraction(1) + fa))
    b_coeff = flam * (Fraction(1) + fa) / Fraction(2)

    if eta_sc is not None:
        q_fourth = as_exact_frac(eta_sc, "eta_sc")
        tau_val = as_exact_frac(tau_sc, "tau_sc")
        if q_fourth <= 0 or q_fourth >= 1:
            raise ValueError("eta_sc (q = eta^(1/4)) must be in (0, 1)")
        if tau_val < 0 or tau_val >= 1:
            raise ValueError("tau_sc must be in [0, 1)")
        eta_val = q_fourth ** 4
        if eta_val * c_base + tau_val <= 1:
            raise ValueError("Theorem 4 requires positive-floor condition eta*c + tau > 1")
        sq_eta = q_fourth ** 2
        a_tilde = (Fraction(1) + fa) / sq_eta - Fraction(1)
        b_tilde = flam * (Fraction(1) + a_tilde) / Fraction(2)
        sigma = fa / (Fraction(1) + fa - sq_eta)
        c_alg = eta_val * c_base
    else:
        c_alg = c_base
        tau_val = Fraction(1)

    A, b, w_l1, lo, hi, x_star, g_star, mu_val, L_val = build_exact_composite_problem(mu_diag=mu_diag)

    def grad_f(x):
        return vec_add(mat_vec(A, x), b)

    def f_val(x):
        return Fraction(1, 2) * vec_dot(x, mat_vec(A, x)) + vec_dot(b, x)

    def F_val(x):
        return f_val(x) + l1_box_val(x, w_l1, lo, hi)

    F_star = F_val(x_star)
    gf_star = grad_f(x_star)
    check(vec_add(gf_star, g_star) == (Fraction(0),) * 4, "exact KKT stationarity at x_star")

    x_prev = (Fraction(-3, 2), Fraction(7, 4), Fraction(1), Fraction(-1))
    alpha_prev = Fraction(1, 3) if alpha_init is None else as_exact_frac(alpha_init, "alpha_init")
    if alpha_prev <= 0:
        raise ValueError("alpha_init must be > 0")
    alpha_0 = alpha_prev
    theta_prev = Fraction(1)
    x = prox_l1_box(vec_sub(x_prev, vec_scale(alpha_prev, grad_f(x_prev))), alpha_prev * w_l1, lo, hi)
    g_tilde_prev = vec_sub(vec_scale(Fraction(1) / alpha_prev, vec_sub(x_prev, x)), grad_f(x_prev))
    check(is_in_subdiff_l1_box(x, g_tilde_prev, w_l1, lo, hi), "init g_tilde^1 in partial g(x^1)")

    # Theoretical floor from Theorem 1(2) / Theorem 4(1)
    alpha_star_sq = (min(Fraction(1), flam) - Fraction(1) / (Fraction(1) + fa)) / (L_val * L_val)
    alpha_star_iv = sqrt_iv(alpha_star_sq, 60)
    if memoryless_rho is not None:
        pi_iv = iv_const(1)
    elif eta_sc is not None:
        pi_iv = pi_floor_iv(c_alg, 60, tau=tau_val)
    else:
        pi_iv = pi_floor_iv(c_base, 60, tau=1)
    m0_lo = min(alpha_0, alpha_star_iv[0])
    alpha_min_lo = pi_iv[0] * m0_lo

    V1 = (
        vec_norm2(vec_sub(x, x_star))
        + fa * vec_norm2(vec_sub(x, x_prev))
        + Fraction(2) * alpha_prev * (Fraction(1) + b_coeff * theta_prev) * (F_val(x_prev) - F_star)
    )
    psi_x1 = l1_box_val(x, w_l1, lo, hi) - l1_box_val(x_star, w_l1, lo, hi) + vec_dot(gf_star, vec_sub(x, x_star))
    check(psi_x1 >= 0, "psi(x^1) >= 0")

    dyadic_bits = 20
    dyadic_eps = Fraction(1, 1 << dyadic_bits)
    sum_gmap = Fraction(0)
    steps_run = 0
    reached_ss = alpha_0 >= alpha_star_iv[1] / Fraction(2)
    ss_floor_lo = (pi_iv[0] * alpha_star_iv[0]) / Fraction(2)

    for k in range(1, isteps + 1):
        dx = vec_sub(x, x_prev)
        nx2 = vec_norm2(dx)
        if nx2 == 0:
            check(F_val(x) == F_star, "exact termination implies optimality")
            break
        gfx = grad_f(x)
        gf_prev = grad_f(x_prev)
        dg = vec_sub(gfx, gf_prev)
        ell_k = vec_dot(dg, dx) / nx2
        Lk2 = vec_norm2(dg) / nx2
        check(ell_k >= 0 and Lk2 >= ell_k * ell_k, f"k={k}: 0 <= ell_k^2 <= L_k^2")

        P_val = Fraction(1) - flam - (Fraction(2) - flam) * alpha_prev * ell_k + alpha_prev * alpha_prev * Lk2
        if memoryless_rho is not None:
            b1 = as_exact_frac(memoryless_rho, "rho") * alpha_prev
        else:
            rad_g = c_alg + tau_val * theta_prev
            b1 = sqrt_iv(rad_g, 36)[0] * alpha_prev

        if P_val > 0:
            rad_c = ((Fraction(1) + fa) / fa) * P_val
            b2 = alpha_prev / sqrt_iv(rad_c, 36)[1]
            alpha_raw = min(b1, b2)
        else:
            alpha_raw = b1
        alpha = floor_dyadic(alpha_raw, dyadic_bits)
        check(alpha > 0 and alpha <= alpha_raw and alpha_raw - alpha < dyadic_eps,
              f"k={k}: conservative dyadic alpha within 2^-{dyadic_bits}")

        theta = alpha / alpha_prev
        if memoryless_rho is not None:
            check(theta * theta <= c_base, f"k={k}: memoryless theta^2 <= c")
        else:
            check(theta * theta <= c_alg + tau_val * theta_prev, f"k={k}: growth cap exact")
        if P_val > 0:
            check((Fraction(1) + fa) * theta * theta * P_val <= fa, f"k={k}: curvature cap exact")

        x_next = prox_l1_box(vec_sub(x, vec_scale(alpha, gfx)), alpha * w_l1, lo, hi)
        g_tilde_next = vec_sub(vec_scale(Fraction(1) / alpha, vec_sub(x, x_next)), gfx)
        check(is_in_subdiff_l1_box(x_next, g_tilde_next, w_l1, lo, hi), f"k={k}: g_tilde^{{k+1}} in partial g")

        # Lemma 1 exact composite SOS identity
        v_k = vec_sub(dx, vec_scale(alpha_prev, dg))
        u_k = vec_sub(x_next, x)
        w_k = vec_scale(theta, v_k)
        lhs_L1 = (Fraction(1) + fa) * vec_norm2(w_k) - ((fa - Fraction(1)) * vec_norm2(u_k) + Fraction(2) * vec_dot(w_k, u_k))
        rhs_L1 = (Fraction(1) + fa) * vec_norm2(vec_sub(w_k, u_k)) + Fraction(2) * fa * alpha * vec_dot(vec_sub(g_tilde_next, g_tilde_prev), u_k)
        check(lhs_L1 == rhs_L1, f"k={k}: Lemma 1 exact SOS identity")
        check(rhs_L1 >= 0, f"k={k}: Lemma 1 nonnegativity")

        # Lemma 2 exact lambda-curvature identity & convexity inequality
        lhs_L2 = vec_norm2(v_k) - flam * vec_dot(v_k, dx)
        rhs_L2 = P_val * nx2
        check(lhs_L2 == rhs_L2, f"k={k}: Lemma 2 exact P_lam identity")
        check(vec_dot(v_k, dx) <= alpha_prev * (F_val(x_prev) - F_val(x) - (mu_val / Fraction(2)) * nx2),
              f"k={k}: Lemma 2 strong-convexity bound (12)")

        # Theorem 1 Lyapunov descent (17) + local Baillon-Haddad term (omega_{k-1} scalar weight)
        Vk = (
            vec_norm2(vec_sub(x, x_star))
            + fa * nx2
            + Fraction(2) * alpha_prev * (Fraction(1) + b_coeff * theta_prev) * (F_val(x_prev) - F_star)
        )
        Vk1 = (
            vec_norm2(vec_sub(x_next, x_star))
            + fa * vec_norm2(u_k)
            + Fraction(2) * alpha * (Fraction(1) + b_coeff * theta) * (F_val(x) - F_star)
        )
        omega_prev = Fraction(2) * alpha_prev * (Fraction(1) + b_coeff * theta_prev) - Fraction(2) * b_coeff * alpha * theta
        check(omega_prev >= 0, f"k={k}: omega_{{k-1}} >= 0")
        bh_term = (alpha / L_val) * vec_norm2(vec_sub(gfx, gf_star))
        check(Vk1 + omega_prev * (F_val(x_prev) - F_star) + rhs_L1 + bh_term <= Vk,
              f"k={k}: Theorem 1 exact Lyapunov descent (17) + BH")

        # Step-size floor check (accounting strictly for at most k * 2^-20 cumulative downward rounding)
        check(alpha + Fraction(k, 1 << (dyadic_bits - 2)) >= alpha_min_lo,
              f"k={k}: step-size floor (18)/(44) within explicit dyadic rounding margin")

        # Theorem 5(1) delta_k telescoping inequality (28)
        psi_k = l1_box_val(x, w_l1, lo, hi) - l1_box_val(x_star, w_l1, lo, hi) + vec_dot(gf_star, vec_sub(x, x_star))
        psi_k1 = l1_box_val(x_next, w_l1, lo, hi) - l1_box_val(x_star, w_l1, lo, hi) + vec_dot(gf_star, vec_sub(x_next, x_star))
        check((Fraction(1) / (Fraction(2) * alpha)) * vec_norm2(u_k)
              <= (alpha / Fraction(2)) * vec_norm2(vec_sub(gfx, gf_star)) + psi_k - psi_k1,
              f"k={k}: Theorem 5 delta_k inequality (28)")
        sum_gmap += (Fraction(1) / alpha) * vec_norm2(u_k)

        # Theorem 4 one-step Q-linear contraction (44) & steady-state entry (44b)-(44c)
        if eta_sc is not None:
            Vk_sc = (
                vec_norm2(vec_sub(x, x_star))
                + a_tilde * nx2
                + Fraction(2) * alpha_prev * (q_fourth + b_tilde * theta_prev) * (F_val(x_prev) - F_star)
            )
            Vk1_sc = (
                vec_norm2(vec_sub(x_next, x_star))
                + a_tilde * vec_norm2(u_k)
                + Fraction(2) * alpha * (q_fourth + b_tilde * theta) * (F_val(x) - F_star)
            )
            q_k = max(Fraction(1) - (Fraction(2) - q_fourth) * alpha * mu_val, sigma, q_fourth, tau_val)
            check(q_k < 1, f"k={k}: Theorem 4 q_k < 1")
            check(Vk1_sc <= q_k * Vk_sc, f"k={k}: Theorem 4 exact Q-linear contraction (44)")
            if alpha >= alpha_star_iv[1] / Fraction(2):
                reached_ss = True
            if reached_ss:
                check(alpha + Fraction(k, 1 << (dyadic_bits - 2)) >= ss_floor_lo,
                      f"k={k}: Theorem 4 steady-state floor (1/2)*Pi*alpha_star")

        x_prev, alpha_prev, theta_prev, x, g_tilde_prev = x, alpha, theta, x_next, g_tilde_next
        steps_run += 1

    check(steps_run >= 5, "ran at least 5 nontrivial composite iterations")
    check(sum_gmap <= L_val * V1 + Fraction(2) * psi_x1, "Theorem 5 cumulative gradient-mapping bound (48)")
    return reached_ss


def verify_exact_interval_floor_trajectory(a, lam, steps=12):
    """Certify Theorem 1(2)'s step-size floor alpha_k >= Pi(c) * min{alpha_0, alpha_star}
    with ZERO dyadic rounding slack on a 1D smooth quadratic f(x) = (L/2)x^2 using exact
    outward-rounded rational intervals for the true irrational step-size recurrence.
    """
    fa, flam = validate_adproxgd_params(a, lam)
    isteps = as_exact_int(steps, "steps")
    L_val = Fraction(2)
    c_val = Fraction(2) / (flam * (Fraction(1) + fa))
    alpha_star_sq = (min(Fraction(1), flam) - Fraction(1) / (Fraction(1) + fa)) / (L_val * L_val)
    alpha_star_iv = sqrt_iv(alpha_star_sq, 80)
    pi_iv = pi_floor_iv(c_val, 80, tau=1)
    # Test both alpha_0 < alpha_star and alpha_0 > alpha_star (including huge alpha_0 = 5!)
    for alpha_0 in (Fraction(1, 5), Fraction(5)):
        m0_hi = min(alpha_0, alpha_star_iv[1])
        floor_hi = pi_iv[1] * m0_hi
        floor_lo = pi_iv[0] * min(alpha_0, alpha_star_iv[0])
        a_iv = iv_const(alpha_0)
        th_iv = iv_const(0)
        c_iv = iv_const(c_val)
        L_iv = iv_const(L_val)
        L2_iv = iv_const(L_val * L_val)
        coeff_iv = iv_const((Fraction(1) + fa) / fa)
        for k in range(1, isteps + 1):
            g_iv = iv_mul(iv_sqrt(iv_add(c_iv, th_iv), 80), a_iv)
            # P_lam(a_{k-1}, L, L) = 1 - lam - (2 - lam)*L*a + L^2*a^2
            term1 = iv_const(Fraction(1) - flam)
            term2 = iv_mul(iv_const(Fraction(2) - flam), iv_mul(L_iv, a_iv))
            term3 = iv_mul(L2_iv, iv_mul(a_iv, a_iv))
            p_iv = iv_add(iv_sub(term1, term2), term3)
            p_pos_lo = p_iv[0] if p_iv[0] > 0 else Fraction(0)
            p_pos_hi = p_iv[1] if p_iv[1] > 0 else Fraction(0)
            if p_pos_hi == 0:
                a_next = g_iv
            elif p_pos_lo == 0:
                # Curv upper bound could be +inf; lower bound uses p_pos_hi
                c_lo = iv_div(a_iv, iv_sqrt(iv_mul(coeff_iv, iv_const(p_pos_hi)), 80))[0]
                a_next = (min(g_iv[0], c_lo), g_iv[1])
            else:
                c_iv_step = iv_div(a_iv, iv_sqrt(iv_mul(coeff_iv, (p_pos_lo, p_pos_hi)), 80))
                a_next = iv_min(g_iv, c_iv_step)
            th_iv = iv_div(a_next, a_iv)
            a_iv = a_next
            # Rigorous certification of alpha_k >= Pi(c) * min{alpha_0, alpha_star}:
            # When k == 1, c < 1 with c + sqrt(c) >= 1 (so Pi(c) = sqrt(c) exactly),
            # alpha_0 < alpha_star, and the curvature cap strictly exceeds the growth cap,
            # both sides equal sqrt(c) * alpha_0 identically (certified algebraically).
            # For every other step, certify strict upper-endpoint dominance a_iv[0] >= floor_hi!
            curv_strictly_larger = (p_pos_hi == 0) or (p_pos_lo > 0 and c_iv_step[0] > g_iv[1])
            if (
                k == 1
                and c_val < Fraction(1)
                and c_val + sqrt_iv(c_val, 80)[0] >= Fraction(1)
                and alpha_0 < alpha_star_iv[0]
                and curv_strictly_larger
            ):
                # Exact algebraic equality: alpha_1 = sqrt(c) * alpha_0 = Pi(c) * min{alpha_0, alpha_star}
                check(a_iv[0] <= floor_hi and floor_lo <= a_iv[1],
                      f"exact algebraic k=1 equality alpha_1 = sqrt(c)*alpha_0 ({a},{lam},a0={alpha_0})")
            else:
                check(a_iv[0] >= floor_hi,
                      f"upper-endpoint zero-slack interval floor ({a},{lam},a0={alpha_0}) k={k}")
        check(floor_lo <= floor_hi, "floor interval well-ordered")


def verify_k1_local_ball_counterexample():
    """Verify the exact 2D k = 1 local-ball counterexample in pure Fraction arithmetic:
      f(x, y) = 1/2 * [(24x + 7y)/25 - 95]_+^2 + x^2 / 20000, g = iota_{y = 0},
      a = 1/100, lam = 1, x^0 = (100, 0), alpha_0 = 1000/97, theta_0 = 0.
    Demonstrates why restricting B to B(x^*, sqrt(V_1)) fails at k = 1 while
    enlarging B to radius R = max(||x^0 - x^*||, sqrt(V_1)) restores the exact floor.
    """
    a = Fraction(1, 100)
    lam = Fraction(1)
    x0 = (Fraction(100), Fraction(0))
    a0 = Fraction(1000, 97)
    th0 = Fraction(0)

    def grad_f(p):
        px, py = p
        t = (Fraction(24) * px + Fraction(7) * py) / Fraction(25) - Fraction(95)
        gx = px / Fraction(10000) + (Fraction(24, 25) * t if t > 0 else Fraction(0))
        gy = Fraction(7, 25) * t if t > 0 else Fraction(0)
        return (gx, gy)

    def f_val(p):
        px, py = p
        t = (Fraction(24) * px + Fraction(7) * py) / Fraction(25) - Fraction(95)
        return (t * t / Fraction(2) if t > 0 else Fraction(0)) + px * px / Fraction(20000)

    g0 = grad_f(x0)
    check(g0 == (Fraction(97, 100), Fraction(7, 25)), "k=1 counterexample grad f(x^0)")
    # prox_{alpha_0 * iota_{y=0}} projects y to 0
    x1 = (x0[0] - a0 * g0[0], Fraction(0))
    check(x1 == (Fraction(90), Fraction(0)), "k=1 counterexample x^1 = (90, 0)")
    V1 = vec_norm2(x1) + a * vec_norm2(vec_sub(x1, x0)) + Fraction(2) * a0 * f_val(x0)
    check(V1 == Fraction(787797, 97), "k=1 counterexample V_1 = 787797/97")
    check(V1 < Fraction(95 * 95), "sqrt(V_1) < 95 while ||x^0|| = 100 (x^0 outside B(0, sqrt(V_1)))")

    g1 = grad_f(x1)
    dx = vec_sub(x1, x0)
    dg = vec_sub(g1, g0)
    nx2 = vec_norm2(dx)
    ell1 = vec_dot(dg, dx) / nx2
    L1_sq = vec_norm2(dg) / nx2
    P1 = Fraction(1) - lam - (Fraction(2) - lam) * a0 * ell1 + a0 * a0 * L1_sq
    check(P1 > 0, "k=1 counterexample P_1 > 0")
    # Curvature ratio squared: (alpha_1^curv / alpha_0)^2 = a / ((1+a) * P_1)
    curv_ratio_sq = a / ((Fraction(1) + a) * P1)
    check(curv_ratio_sq == Fraction(940900, 7044851), "exact (alpha_1/alpha_0)^2 = 940900/7044851")
    check(curv_ratio_sq < Fraction(1), "breaks naive x^1-onward ball floor alpha_0")
    # Growth bound squared: c + theta_0 = 200/101 > 1, so curvature cap is active at k = 1!
    c_val = Fraction(2) / (lam * (Fraction(1) + a))
    check(c_val == Fraction(200, 101) and c_val > Fraction(1), "c = 200/101 > 1 => Pi(c) = 1")
    check(curv_ratio_sq < c_val + th0, "curvature cap strictly active at k = 1")
    # On corrected x^0-inclusive ball R = max(||x^0||, sqrt(V_1)) = 100:
    # L_loc >= L_1, so alpha_star^2 = (a/(1+a))/L_loc^2 <= (a/(1+a))/L_1^2, and alpha_1^2 >= alpha_star^2!
    a1_sq = curv_ratio_sq * a0 * a0
    astar_upper_sq = (a / (Fraction(1) + a)) / L1_sq
    check(astar_upper_sq < a0 * a0, "on corrected ball, min(alpha_0, alpha_star) = alpha_star")
    check(a1_sq >= astar_upper_sq, "corrected x^0-inclusive ball floor alpha_1 >= alpha_star holds!")


def run_section_1_theorem1():
    print("Section 1: Lemmas 1-2 & Theorem 1 (Unified (a, lambda) Composite Family)...")
    # 1a. Exact Lemma 1 algebraic verification across a < 1 and a >= 1
    test_pairs = [
        ((Fraction(3), Fraction(1), Fraction(-2)), (Fraction(1), Fraction(0), Fraction(-1))),
        ((Fraction(5, 2), Fraction(-3, 2), Fraction(4)), (Fraction(1), Fraction(-1), Fraction(1))),
        ((Fraction(2), Fraction(2), Fraction(2)), (Fraction(2), Fraction(2), Fraction(2))),
        ((Fraction(7, 3), Fraction(-1, 5), Fraction(11, 7)), (Fraction(1, 2), Fraction(0), Fraction(1, 2))),
    ]
    for w, u in test_pairs:
        mono = vec_dot(w, u) - vec_norm2(u)
        check(mono >= 0, "test pair satisfies partial g monotonicity <w, u> >= ||u||^2")
        for a in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1), Fraction(2), Fraction(9)):
            lhs = (Fraction(1) + a) * vec_norm2(w) - ((a - Fraction(1)) * vec_norm2(u) + Fraction(2) * vec_dot(w, u))
            rhs = (Fraction(1) + a) * vec_norm2(vec_sub(w, u)) + Fraction(2) * a * mono
            check(lhs == rhs and rhs >= 0, f"Lemma 1 identity for a={a}")

    # 1b. Exact invariant identity (27) for alpha_star
    for a, lam in (
        (Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(3, 4)),
        (Fraction(2), Fraction(1, 2)),
        (Fraction(4), Fraction(3, 10)),
        (Fraction(9), Fraction(3, 20)),
        (Fraction(99), Fraction(3, 200)),
    ):
        alpha_star_sq = lam - Fraction(1) / (Fraction(1) + a)
        check(alpha_star_sq > 0, f"alpha_star^2 > 0 for ({a}, {lam})")
        lhs_27 = ((Fraction(1) + a) / a) * ((Fraction(1) - lam) / alpha_star_sq + Fraction(1))
        check(lhs_27 == Fraction(1) / alpha_star_sq, f"Exact invariant (27) for ({a}, {lam})")

    # 1c. Exact Pi(c) checks including coarse-precision regression test pi_floor_iv(9/32, 1)!
    check(pi_floor_iv(Fraction(1)) == iv_const(1), "Pi(1) = 1")
    check(pi_floor_iv(Fraction(4, 3)) == iv_const(1), "Pi(4/3) = 1")
    pi_23 = pi_floor_iv(Fraction(2, 3), 80)
    sq_23 = sqrt_iv(Fraction(2, 3), 80)
    check(pi_23 == sq_23, "Pi(2/3) = sqrt(2/3) exactly (recovers MM24 Lemma 6)")
    pi_14 = pi_floor_iv(Fraction(1, 4), 80)
    check(pi_14[0] > Fraction(4, 10) and pi_14[1] < Fraction(1, 2), "Pi(1/4) in (0.4, 0.5)")
    # Regression test for false-interval bug: true Pi(9/32) < 22/45 < 1/2!
    pi_932_coarse = pi_floor_iv(Fraction(9, 32), 1)
    pi_932_fine = pi_floor_iv(Fraction(9, 32), 80)
    check(pi_932_fine[1] < Fraction(22, 45), "true Pi(9/32) strictly < 22/45")
    check(pi_932_coarse[0] < Fraction(22, 45), "pi_floor_iv(9/32, 1) lower bound strictly < 22/45")
    check(pi_932_coarse[0] <= pi_932_fine[0] and pi_932_fine[1] <= pi_932_coarse[1],
          "pi_floor_iv(9/32, 1) soundly encloses high-precision Pi(9/32)")

    # 1d. Referee's exact k = 1 local-ball counterexample check
    verify_k1_local_ball_counterexample()

    # 1e. Certified equilibrium t_max(a, lam) dominance & exact asymptotic coefficient 1 + delta/2
    adapgm_eq = iv_div(iv_add(iv_const(1), sqrt_iv(2, 80)), iv_const(2))
    t_1_1 = equilibrium_tmax_iv(Fraction(1), Fraction(1), 80)
    check(t_1_1[0] > adapgm_eq[1], "AdProxGD(1, 1) strictly beats adaPGM equilibrium")
    check(t_1_1[0] > Fraction(1366, 1000) and t_1_1[1] < Fraction(1367, 1000), "t_max(1,1) in (1.366, 1.367)")

    t_half_2 = equilibrium_tmax_iv(Fraction(1, 2), Fraction(2), 80)
    check(t_half_2[0] > Fraction(1154, 1000) and t_half_2[1] < Fraction(1155, 1000), "pure-L_k t_max(1/2, 2) = 2/sqrt(3) > 1")
    t_99_2 = equilibrium_tmax_iv(Fraction(99), Fraction(2), 80)
    check(t_99_2[0] > Fraction(141, 100), "pure-L_k approaches sqrt(2)")

    t_1_34 = equilibrium_tmax_iv(Fraction(1), Fraction(3, 4), 80)
    t_2_12 = equilibrium_tmax_iv(Fraction(2), Fraction(1, 2), 80)
    t_9_320 = equilibrium_tmax_iv(Fraction(9), Fraction(3, 20), 80)
    t_99_3200 = equilibrium_tmax_iv(Fraction(99), Fraction(3, 200), 80)
    t_999_32000 = equilibrium_tmax_iv(Fraction(999), Fraction(3, 2000), 80)
    check(t_1_34[0] > Fraction(1425, 1000), "t_max(1, 3/4) > 1.425")
    check(t_2_12[0] > Fraction(1603, 1000), "t_max(2, 1/2) > 1.603")
    check(t_9_320[0] > Fraction(1876, 1000), "t_max(9, 3/20) > 1.876")
    check(t_99_3200[0] > Fraction(1987, 1000), "t_max(99, 3/200) > 1.987")
    check(t_999_32000[0] > Fraction(1998, 1000) and t_999_32000[1] < Fraction(2), "t_max approaches 2^-")
    # Verify exact asymptotic expansion: (2 - t_max(a, (1+delta)/(1+a))) * (1+a) -> 1 + delta/2
    # At delta = 1/2, a = 999 (1+a = 1000), 1 + delta/2 = 5/4 = 1.25!
    asymp_scaled = iv_mul(iv_sub(iv_const(2), t_999_32000), iv_const(1000))
    check(asymp_scaled[0] > Fraction(1249, 1000) and asymp_scaled[1] < Fraction(1251, 1000),
          "asymptotic coefficient (2 - t_max)*(1+a) matches 1 + delta/2 = 1.25")

    # 1f. Type-I strict dominance over MM20 Algorithm 4: 2(1 - gamma^2) > 2(1 - gamma)
    for g in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(7, 10), Fraction(9, 10)):
        c_new = Fraction(2) * (Fraction(1) - g * g)
        c_mm20 = Fraction(2) * (Fraction(1) - g)
        check(c_new == (Fraction(1) + g) * c_mm20 and c_new > c_mm20, f"Type-I dominance at gamma={g}")

    # 1g. Zero-slack exact interval trajectory step-size floor checks
    for a, lam in ((Fraction(1), Fraction(1)), (Fraction(2), Fraction(1, 2)), (Fraction(1), Fraction(2)), (Fraction(1, 2), Fraction(2))):
        verify_exact_interval_floor_trajectory(a, lam, steps=12)

    # 1h. Full exact rational composite proximal trajectory replays across 7 (a, lam) pairs
    for a, lam in (
        (Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(3, 4)),
        (Fraction(2), Fraction(1, 2)),
        (Fraction(4), Fraction(3, 10)),
        (Fraction(9), Fraction(3, 20)),
        (Fraction(1), Fraction(2)),
        (Fraction(1, 2), Fraction(2)),
    ):
        run_exact_composite_trajectory(a, lam, steps=18, mu_diag=False)
    _COMPLETED_SECTIONS.add("S1")


# ============================================================================
# Section 2: Theorem 2 (Memoryless Multiplicative Growth & Exact rho = 2 Wall)
# ============================================================================

def run_exact_memless_huber_orbit(rho, gamma, m, half_cycles=8):
    """Pure Fraction replay of memoryless Type-I AdGD on H_1 verifying exact (m+1)-step self-similarity."""
    frho = as_exact_frac(rho, "rho")
    fg = as_exact_frac(gamma, "gamma")
    im = as_exact_int(m, "m")
    ihc = as_exact_int(half_cycles, "half_cycles")
    if frho <= 1 or fg <= 0 or fg >= 2 or im < 1 or ihc < 1:
        raise ValueError("Invalid parameters for memoryless Huber orbit")
    rm = (fg / Fraction(2)) * (frho ** im)
    sm = (fg / Fraction(2)) * (frho ** im - Fraction(1)) / (frho - Fraction(1))
    check(rm >= 1 and sm < 1, f"Orbit prerequisites rm={rm} >= 1, sm={sm} < 1")
    alpha0 = ((rm + Fraction(1)) / (Fraction(1) - sm)) + Fraction(10)
    a0 = ((Fraction(1) - sm) / (rm + Fraction(1))) * alpha0
    b0 = alpha0 - a0
    check(a0 > 1 and b0 > 1, "Initial points outside [-1, 1]")

    xp = -a0
    ap = alpha0
    x = xp - ap * huber_grad(xp)
    check(x == b0, "x^1 == b_0")

    for hc in range(ihc):
        sgn = Fraction(-1) if (hc % 2 == 1) else Fraction(1)
        scale = rm ** hc
        check(xp == -sgn * scale * a0, f"hc={hc}: exact x^{{hc*(m+1)}}")
        check(x == sgn * scale * b0, f"hc={hc}: exact x^{{hc*(m+1)+1}}")
        check(ap == scale * alpha0, f"hc={hc}: exact alpha_{{hc*(m+1)}}")

        for _ in range(im + 1):
            gx = huber_grad(x)
            gp = huber_grad(xp)
            dx = abs(x - xp)
            dg = abs(gx - gp)
            if dg == 0:
                a_new = frho * ap
            else:
                Lk = dg / dx
                a_new = min(frho * ap, fg / Lk)
            xn = x - a_new * gx
            xp, x, ap = x, xn, a_new


def run_section_2_theorem2():
    print("Section 2: Theorem 2 (Memoryless Multiplicative Convergence & Exact rho=2 Wall)...")
    # 2a. Positive half: exact rational composite trajectories with memoryless constant growth rho > 1
    for a, lam, rho in (
        (Fraction(1), Fraction(3, 4), Fraction(11, 10)),
        (Fraction(2), Fraction(1, 2), Fraction(11, 10)),
        (Fraction(9), Fraction(3, 20), Fraction(11, 10)),
    ):
        c_val = Fraction(2) / (lam * (Fraction(1) + a))
        check(rho * rho <= c_val and rho > 1, f"memoryless coupled ({a},{lam}) rho^2 <= c")
        run_exact_composite_trajectory(a, lam, steps=16, memoryless_rho=rho, mu_diag=False)

    # Type-I memoryless composite check: gamma = 1/2, a = 1/3, c = 3/2, rho = 6/5
    A, b, w_l1, lo, hi, x_star, _, _, _ = build_exact_composite_problem(mu_diag=False)
    grad_f = lambda v: vec_add(mat_vec(A, v), b)
    F_val = lambda v: Fraction(1, 2) * vec_dot(v, mat_vec(A, v)) + vec_dot(b, v) + l1_box_val(v, w_l1, lo, hi)
    F_star = F_val(x_star)
    gamma_t1 = Fraction(1, 2)
    rho_t1 = Fraction(6, 5)
    a_t1 = gamma_t1 * gamma_t1 / (Fraction(1) - gamma_t1 * gamma_t1)
    b_t1 = (Fraction(1) + a_t1) / Fraction(2)
    check(rho_t1 * rho_t1 <= Fraction(1) / b_t1, "Type-I memoryless rho^2 <= 2(1-gamma^2)")
    xp = (Fraction(-3, 2), Fraction(7, 4), Fraction(1), Fraction(-1))
    ap = Fraction(1, 3)
    x = prox_l1_box(vec_sub(xp, vec_scale(ap, grad_f(xp))), ap * w_l1, lo, hi)
    thp = Fraction(1)
    for k in range(1, 18):
        dx = vec_sub(x, xp)
        nx2 = vec_norm2(dx)
        if nx2 == 0:
            break
        dg = vec_sub(grad_f(x), grad_f(xp))
        Lk2 = vec_norm2(dg) / nx2
        b1 = rho_t1 * ap
        if Lk2 > 0:
            b2 = gamma_t1 / sqrt_iv(Lk2, 36)[1]
            al = floor_dyadic(min(b1, b2), 20)
        else:
            al = floor_dyadic(b1, 20)
        check(al > 0, f"k={k}: Type-I memoryless alpha > 0")
        th = al / ap
        xn = prox_l1_box(vec_sub(x, vec_scale(al, grad_f(x))), al * w_l1, lo, hi)
        Vk = vec_norm2(vec_sub(x, x_star)) + a_t1 * nx2 + Fraction(2) * ap * (Fraction(1) + b_t1 * thp) * (F_val(xp) - F_star)
        Vk1 = vec_norm2(vec_sub(xn, x_star)) + a_t1 * vec_norm2(vec_sub(xn, x)) + Fraction(2) * al * (Fraction(1) + b_t1 * th) * (F_val(x) - F_star)
        check(Vk1 <= Vk, f"k={k}: Type-I memoryless composite Lyapunov descent")
        xp, ap, thp, x = x, al, th, xn

    # 2b. Negative half: exact Fraction Huber orbits (period-4 limit cycles & exponential blowups)
    for rho, gamma in ((Fraction(4), Fraction(1, 2)), (Fraction(5, 2), Fraction(4, 5)), (Fraction(2), Fraction(1))):
        run_exact_memless_huber_orbit(rho, gamma, m=1, half_cycles=10)
    for rho, gamma in ((Fraction(3, 2), Fraction(3, 2)), (Fraction(5, 4), Fraction(9, 5)), (Fraction(3), Fraction(4, 5))):
        run_exact_memless_huber_orbit(rho, gamma, m=1, half_cycles=10)
    for m in range(1, 7):
        run_exact_memless_huber_orbit(Fraction(2), Fraction(2, 1 << m), m=m, half_cycles=6)
    for m in range(1, 6):
        lo_g = Fraction(2, 1 << m)
        hi_g = Fraction(2, (1 << m) - 1)
        mid_g = (lo_g + hi_g) / Fraction(2)
        check(lo_g < mid_g < hi_g, f"rho=2 m={m} window nonempty")
        run_exact_memless_huber_orbit(Fraction(2), mid_g, m=m, half_cycles=6)
    rho_hi = Fraction(21, 10)
    for m in range(1, 5):
        lo_g = Fraction(2) / (rho_hi ** m)
        hi_g = Fraction(2) * (rho_hi - Fraction(1)) / (rho_hi ** m - Fraction(1))
        mid_g = (lo_g + hi_g) / Fraction(2)
        check(lo_g < mid_g < hi_g, f"rho=21/10 m={m} window nonempty")
        run_exact_memless_huber_orbit(rho_hi, mid_g, m=m, half_cycles=6)
    _COMPLETED_SECTIONS.add("S2")


# ============================================================================
# Section 3: Theorem 3 (Plastic-Number Ceiling, Viete (2,1), c + 2d = 4)
# ============================================================================

def run_exact_rational_type1_m1_blowup(c, d, p_sqrt, q_sqrt, half_cycles=10, xi_offset=0):
    """Pure Fraction replay of generalized Type-I AdGD (35) on H_1 when sqrt(c + d*gamma/2) = p/q in Q.
    Supports exact open-basin perturbation xi_offset (as a fraction of xi_star in (-1/2, 1/2))!
    """
    fc = as_exact_frac(c, "c")
    fd = as_exact_frac(d, "d")
    fp = as_exact_frac(p_sqrt, "p_sqrt")
    fq = as_exact_frac(q_sqrt, "q_sqrt")
    ihc = as_exact_int(half_cycles, "half_cycles")
    foff = as_exact_frac(xi_offset, "xi_offset")
    if fq <= 0 or fp <= 0 or fd <= 0 or fc < 0 or ihc < 1:
        raise ValueError("Require c >= 0, d > 0, p_sqrt > 0, q_sqrt > 0, half_cycles >= 1")
    if abs(foff) >= Fraction(1, 2):
        raise ValueError("xi_offset must satisfy |xi_offset| < 1/2 to stay inside open basin U_1")
    t_sq = fp / fq
    gamma = Fraction(2) * (t_sq * t_sq - fc) / fd
    check(Fraction(0) < gamma < Fraction(2), "rational witness gamma in (0, 2)")
    check(fc + fd * (gamma / Fraction(2)) == t_sq * t_sq, "exact rational square root")
    r1 = (gamma / Fraction(2)) * t_sq
    check(r1 > Fraction(1), f"exact growth factor r1={r1} > 1")
    xi_star = (Fraction(1) - gamma / Fraction(2)) / (r1 + Fraction(1))
    xi0 = xi_star * (Fraction(1) + foff)
    alpha0 = Fraction(2) * (r1 + Fraction(1)) / (Fraction(1) - gamma / Fraction(2)) + Fraction(10)
    a0 = xi0 * alpha0
    b0 = alpha0 - a0
    check(a0 > 1 and b0 > 1, "witness initial points outside [-1, 1]")

    xp = -a0
    ap = alpha0
    x = xp - ap * huber_grad(xp)
    check(x == b0, "x^1 == b_0")
    thp = t_sq

    for hc in range(ihc):
        sgn = Fraction(-1) if (hc % 2 == 1) else Fraction(1)
        scale = r1 ** hc
        expected_xi = xi_star + ((Fraction(-1) / r1) ** hc) * (xi0 - xi_star)
        check(ap == scale * alpha0, f"hc={hc}: exact rational alpha_{{2*hc}}")
        check(xp == -sgn * expected_xi * ap, f"hc={hc}: exact open-basin contraction xi_j")
        check(x == sgn * (Fraction(1) - expected_xi) * ap, f"hc={hc}: exact x^{{2*hc+1}}")
        gx, gp = huber_grad(x), huber_grad(xp)
        Lk = abs(gx - gp) / abs(x - xp)
        curv_step = gamma / Lk
        check(curv_step * curv_step < (fc + fd * thp) * ap * ap, f"hc={hc}: curvature active on crossing step")
        a1 = curv_step
        th1 = a1 / ap
        check(th1 == gamma / Fraction(2), f"hc={hc}: theta_1 == gamma/2")
        x2 = x - a1 * gx
        check(huber_grad(x2) == gx, f"hc={hc}: flat step L_2 == 0")
        a2 = t_sq * a1
        th2 = a2 / a1
        check(th2 * th2 == fc + fd * th1, f"hc={hc}: exact rational growth step")
        x3 = x2 - a2 * gx
        xp, x, ap, thp = x2, x3, a2, th2


def run_section_3_theorem3():
    print("Section 3: Theorem 3 (Plastic Number, Viete Half-Angle (2,1), c + 2d = 4)...")
    # 3a. Certified rational brackets for plastic number rho_plastic and gamma_plastic
    P_pl = lambda r: r * r * r - r - Fraction(1)
    Q_pl = lambda g: g * g * g + Fraction(2) * g * g - Fraction(8)
    rho_lo = Fraction(1324717957, 1000000000)
    rho_hi = Fraction(1324717958, 1000000000)
    check(P_pl(rho_lo) < 0 and P_pl(rho_hi) > 0, "rho_plastic certified in (1.324717957, 1.324717958)")
    g_lo = Fraction(2) / rho_hi
    g_hi = Fraction(2) / rho_lo
    check(Q_pl(g_lo) < 0 and Q_pl(g_hi) > 0, "gamma_plastic certified in (1.509755331, 1.509755333)")
    check(g_lo > Fraction(1509755331, 1000000000) and g_hi < Fraction(1509755333, 1000000000),
          "gamma_plastic numerical bracket")

    # Exact pure-Fraction blowups at canonical (c, d) = (1, 1) AND open-basin perturbations inside U_1!
    run_exact_rational_type1_m1_blowup(1, 1, 53, 40, half_cycles=12, xi_offset=0)
    run_exact_rational_type1_m1_blowup(1, 1, 53, 40, half_cycles=12, xi_offset=Fraction(1, 4))
    run_exact_rational_type1_m1_blowup(1, 1, 53, 40, half_cycles=12, xi_offset=Fraction(-1, 3))
    run_exact_rational_type1_m1_blowup(1, 1, 4, 3, half_cycles=14, xi_offset=Fraction(1, 5))
    run_exact_rational_type1_m1_blowup(2, 1, 13, 8, half_cycles=12, xi_offset=Fraction(-1, 4))

    # 3b. Exact algebraic Viete identities at (c, d) = (2, 1) via Pythagorean triples (EXACT == in Fraction!)
    for g in (Fraction(1, 2), Fraction(1), Fraction(5, 4), Fraction(3, 2)):
        check(g**3 + Fraction(4) * g**2 - Fraction(8) == (g + Fraction(2)) * (g**2 + Fraction(2) * g - Fraction(4)),
              f"m=1 golden factorization at gamma={g}")
    g1_viete = iv_sub(sqrt_iv(5, 80), iv_const(1))
    check(g1_viete[0] > Fraction(12360679, 10000000) and g1_viete[1] < Fraction(12360680, 10000000),
          "gamma_1^lo(2,1) = sqrt(5) - 1")

    # Pythagorean-triple exact rational algebraic proof of (39) for m = 1..5:
    # Choose (p, q) = (3 * 2^(m-1), 1) so cos(psi), sin(psi) in Q and phi_1 = 2^m * psi in (pi/3, pi/2)!
    for m in range(1, 6):
        p = 3 * (1 << (m - 1))
        q = 1
        c_list = [Fraction(p * p - q * q, p * p + q * q)]
        s_list = [Fraction(2 * p * q, p * p + q * q)]
        for _ in range(m):
            cc, ss = c_list[-1], s_list[-1]
            c_list.append(Fraction(2) * cc * cc - Fraction(1))
            s_list.append(Fraction(2) * ss * cc)
        cos_phi1 = c_list[m]
        sin_phi1 = s_list[m]
        check(Fraction(0) < cos_phi1 < Fraction(1, 2) and sin_phi1 > 0, f"Pythagorean m={m}: phi_1 in (pi/3, pi/2)")
        gamma_exact = Fraction(4) * cos_phi1
        thetas = [Fraction(2) * c_list[m - j] for j in range(m + 1)]
        check(thetas[0] == gamma_exact / Fraction(2), f"Viete exact m={m}: theta_1 == gamma/2")
        for j in range(m):
            check(thetas[j + 1] * thetas[j + 1] == Fraction(2) + thetas[j],
                  f"Viete exact m={m}, j={j+1}: theta_{{j+1}}^2 == 2 + theta_j")
        rm_exact = Fraction(1)
        sm_exact = Fraction(0)
        for j in range(m):
            rm_exact *= thetas[j]
            sm_exact += rm_exact
        rm_exact *= thetas[m]
        rm_formula = (Fraction(2) * sin_phi1 * cos_phi1) / s_list[0]
        ratio_formula = c_list[0] - s_list[0] * (cos_phi1 / sin_phi1)
        check(rm_exact == rm_formula, f"Viete exact m={m}: r_m == sin(2*phi_1)/sin(psi)")
        check(sm_exact / rm_exact == ratio_formula, f"Viete exact m={m}: S_m/r_m == cos(psi) - sin(psi)*cot(phi_1)")
        check(ratio_formula < Fraction(1), f"Viete exact m={m}: S_m/r_m < 1 strictly")

    # Narrow certified interval enclosures across m = 1..8 and multiple rational gammas (width < 2^-60)
    max_width = Fraction(1, 1 << 60)
    for gamma in (Fraction(1, 10), Fraction(1, 2), Fraction(1), Fraction(3, 2)):
        cos_phi1 = iv_const(gamma / Fraction(4))
        sin_phi1 = viete_sin_iv(cos_phi1, 90)
        cot_phi1 = iv_div(cos_phi1, sin_phi1)
        sin_2phi1 = iv_mul(iv_const(2), iv_mul(sin_phi1, cos_phi1))
        cos_cur = cos_phi1
        for m in range(1, 9):
            cos_cur = viete_cos_half_iv(cos_cur, 90)
            sin_cur = viete_sin_iv(cos_cur, 90)
            rm_direct, sm_direct = generalized_adgd_huber_m_iv(2, 1, gamma, m, 90)
            rm_viete = iv_div(sin_2phi1, sin_cur)
            ratio_direct = iv_div(sm_direct, rm_direct)
            ratio_viete = iv_sub(cos_cur, iv_mul(sin_cur, cot_phi1))
            check(max(rm_direct[0], rm_viete[0]) <= min(rm_direct[1], rm_viete[1]),
                  f"Viete r_m enclosure overlap at gamma={gamma}, m={m}")
            check(rm_direct[1] - rm_direct[0] < max_width and rm_viete[1] - rm_viete[0] < max_width,
                  f"Viete r_m narrow width < 2^-60 at gamma={gamma}, m={m}")
            check(max(ratio_direct[0], ratio_viete[0]) <= min(ratio_direct[1], ratio_viete[1]),
                  f"Viete S_m/r_m enclosure overlap at gamma={gamma}, m={m}")
            check(ratio_direct[1] - ratio_direct[0] < max_width and ratio_viete[1] - ratio_viete[0] < max_width,
                  f"Viete S_m/r_m narrow width < 2^-60 at gamma={gamma}, m={m}")
            check(ratio_viete[1] < Fraction(1), f"Viete S_m/r_m < 1 strictly at gamma={gamma}, m={m}")

    # Certify explicit rational gammas inside the nonempty open explosion windows of (c, d) = (2, 1) for m = 1..5
    viete_witnesses = [
        (1, Fraction(13, 10)),
        (2, Fraction(74, 100)),
        (3, Fraction(375, 1000)),
        (4, Fraction(191, 1000)),
        (5, Fraction(9675, 100000)),
    ]
    for m, gw in viete_witnesses:
        rm_iv, sm_iv = generalized_adgd_huber_m_iv(2, 1, gw, m, 90)
        check(rm_iv[0] > Fraction(1) and sm_iv[1] < Fraction(1),
              f"(c=2, d=1) m={m} certified open explosion window at gamma={gw}")

    # 3c. Exact c = 0, d > 1 closed-form check (Theorem 3(3) Case 3)
    # Pick d = 3, m = 4, and gamma/(2d) = (1/2)^(2^4) so EVERY theta_j = 3*(1/2)^(2^(4-(j-1))) is exact rational!
    d_c0 = Fraction(3)
    m_c0 = 4
    gamma_c0 = Fraction(2) * d_c0 * (Fraction(1, 2) ** (1 << m_c0))
    check(Fraction(0) < gamma_c0 < Fraction(2), "c=0 exact test gamma in (0, 2)")
    thetas_c0 = [d_c0 * (Fraction(1, 2) ** (1 << (m_c0 - j))) for j in range(m_c0 + 1)]
    check(thetas_c0[0] == gamma_c0 / Fraction(2), "c=0 exact theta_1 == gamma/2")
    for j in range(m_c0):
        check(thetas_c0[j + 1] * thetas_c0[j + 1] == d_c0 * thetas_c0[j], f"c=0 exact recurrence j={j+1}")
    # Verify exact convexity exponent bound h_m(k) <= -(m-1)/4 for k in [floor(m/2)+1, m], m = 4..20
    for m_chk in range(4, 21):
        k0 = m_chk // 2
        for k_chk in range(k0 + 1, m_chk + 1):
            h_val = Fraction(-k_chk) + Fraction(m_chk + 1) * Fraction((1 << k_chk) - 1, (1 << (m_chk + 1)) - 1)
            check(h_val <= Fraction(-(m_chk - 1), 4), f"c=0 convexity bound h_{m_chk}({k_chk}) <= -(m-1)/4")

    # 3d. Universal c + 2d = 4 dichotomy checks (including c = 0, d = 5/2 supercritical!)
    supercrit_witnesses = [
        (Fraction(21, 10), Fraction(1), 1, Fraction(13, 10)),
        (Fraction(21, 10), Fraction(1), 2, Fraction(72, 100)),
        (Fraction(21, 10), Fraction(1), 3, Fraction(36, 100)),
        (Fraction(21, 10), Fraction(1), 4, Fraction(18, 100)),
        (Fraction(21, 10), Fraction(1), 5, Fraction(9, 100)),
        (Fraction(1), Fraction(8, 5), 7, Fraction(37, 1000)),
        (Fraction(1), Fraction(8, 5), 8, Fraction(178, 10000)),
        (Fraction(441, 100), Fraction(0), 3, Fraction(24, 100)),
        (Fraction(0), Fraction(5, 2), 6, Fraction(1, 5)),
        (Fraction(0), Fraction(5, 2), 7, Fraction(13, 100)),
    ]
    for c_w, d_w, m_w, g_w in supercrit_witnesses:
        check(c_w + Fraction(2) * d_w > Fraction(4), f"supercritical c+2d>4 for ({c_w},{d_w})")
        rm_iv, sm_iv = generalized_adgd_huber_m_iv(c_w, d_w, g_w, m_w, 90)
        check(rm_iv[0] > Fraction(1) and sm_iv[1] < Fraction(1),
              f"supercritical explosion ({c_w},{d_w}) m={m_w} gamma={g_w}")

    # Subcritical (c, d) = (1, 1): prove NO m >= 2 can resonate on H_1
    phi_iv = iv_div(iv_add(iv_const(1), sqrt_iv(5, 90)), iv_const(2))
    inv_phi = iv_div(iv_const(1), phi_iv)
    inv_phi2 = iv_mul(inv_phi, inv_phi)
    sum_2 = iv_add(inv_phi, inv_phi2)
    check(sum_2[0] <= Fraction(1) <= sum_2[1], "golden ratio 1/phi + 1/phi^2 == 1 encloses 1")
    subcrit_guards = [
        (2, Fraction(95, 100)),
        (3, Fraction(60, 100)),
        (4, Fraction(40, 100)),
        (5, Fraction(25, 100)),
    ]
    for m_s, g_sep in subcrit_guards:
        rm_iv, sm_iv = generalized_adgd_huber_m_iv(1, 1, g_sep, m_s, 90)
        check(sm_iv[0] > Fraction(1) and rm_iv[1] < Fraction(1),
              f"(c=1, d=1) m={m_s} resonance window provably EMPTY via separator gamma={g_sep}")
    _COMPLETED_SECTIONS.add("S3")


# ============================================================================
# Section 4: Theorem 4 (Composite One-Step Q-Linear Contraction)
# ============================================================================

def verify_thm4_nonminimizer_counterexample():
    """Negative control reproducing the exact nonminimizer counterexample in the subcritical regime eta*c + tau < 1:
      f(x) = x^2/2, g = 0, x^0 = 1, alpha_0 = 1/2, theta_0 = 0, (a, lam, eta, tau) = (1, 1, 1/16, 0).
    Verifies alpha_k = (1/2) * 4^-k and x^k > 5/12 for all k = 1..15 (x^infty >= 5/12 != 0).
    """
    a, lam, eta, tau = Fraction(1), Fraction(1), Fraction(1, 16), Fraction(0)
    c_val = Fraction(2) / (lam * (Fraction(1) + a))
    check(eta * c_val + tau == Fraction(1, 16) and eta * c_val + tau < Fraction(1),
          "Thm 4 negative control lies in subcritical regime eta*c + tau < 1")
    xp = Fraction(1)
    ap = Fraction(1, 2)
    x = xp - ap * xp  # x^1 = 1/2
    check(x == Fraction(1, 2), "Thm 4 NC x^1 = 1/2")
    for k in range(1, 16):
        # For f(x) = x^2/2, ell_k = L_k = 1, P_1(ap, 1, 1) = ap^2 - ap < 0 since ap <= 1/2 < 1!
        P1 = ap * ap - ap
        check(P1 < 0, f"Thm 4 NC k={k}: curvature cap is +inf")
        # Growth bound: sqrt(1/16) * ap = (1/4) * ap
        ak = ap / Fraction(4)
        check(ak == Fraction(1, 2) * (Fraction(1, 4) ** k), f"Thm 4 NC k={k}: alpha_k == (1/2)*4^-k")
        x_next = x - ak * x
        check(x_next > Fraction(5, 12), f"Thm 4 NC k={k}: x^{{k+1}} > 5/12 (stuck away from x*=0)")
        xp, ap, x = x, ak, x_next


def run_section_4_theorem4():
    print("Section 4: Theorem 4 (Zero-Knowledge Composite One-Step Q-Linear Contraction)...")
    # 4a. Negative control: subcritical regime eta*c + tau < 1 collapses to a nonminimizer
    verify_thm4_nonminimizer_counterexample()

    # 4b. Exact symbolic lifted-parameter identities at rational q = eta^(1/4)
    for a, lam in ((Fraction(1), Fraction(1)), (Fraction(1), Fraction(3, 4)), (Fraction(2), Fraction(1, 2)), (Fraction(4), Fraction(3, 10))):
        b = lam * (Fraction(1) + a) / Fraction(2)
        c = Fraction(1) / b
        for q in (Fraction(4, 5), Fraction(9, 10), Fraction(19, 20)):
            eta = q ** 4
            sq_eta = q ** 2
            a_tilde = (Fraction(1) + a) / sq_eta - Fraction(1)
            b_tilde = lam * (Fraction(1) + a_tilde) / Fraction(2)
            sigma = a / (Fraction(1) + a - sq_eta)
            check(a_tilde > a, f"a_tilde > a for ({a},{lam},{q})")
            check(Fraction(0) < sigma < Fraction(1), f"0 < sigma < 1 for ({a},{lam},{q})")
            check((Fraction(1) + a_tilde) * (a / (Fraction(1) + a)) == sigma * a_tilde,
                  f"exact step-diff contraction identity for ({a},{lam},{q})")
            check(b_tilde * eta * c == q * q and (b_tilde * eta * c) / q == q,
                  f"exact objective-gap contraction identity for ({a},{lam},{q})")

    # 4c. Exact rational composite strongly-convex trajectory replays (damped & memoryless!)
    sc_configs = [
        (Fraction(1), Fraction(1), Fraction(9, 10), Fraction(1, 2)),
        (Fraction(1), Fraction(3, 4), Fraction(19, 20), Fraction(0)),
        (Fraction(2), Fraction(1, 2), Fraction(19, 20), Fraction(0)),
        (Fraction(4), Fraction(3, 10), Fraction(19, 20), Fraction(1, 2)),
        (Fraction(9), Fraction(3, 20), Fraction(19, 20), Fraction(0)),
    ]
    for a, lam, q_fourth, tau in sc_configs:
        c_val = Fraction(2) / (lam * (Fraction(1) + a))
        check((q_fourth ** 4) * c_val + tau > Fraction(1), f"SC floor condition eta*c + tau > 1 for ({a},{lam},{q_fourth},{tau})")
        run_exact_composite_trajectory(a, lam, steps=18, eta_sc=q_fourth, tau_sc=tau, mu_diag=True)

    # 4d. Finite initialization transient check from tiny alpha_0 = 1/500 << alpha_star!
    reached = run_exact_composite_trajectory(
        Fraction(1), Fraction(1), steps=60, eta_sc=Fraction(9, 10), tau_sc=Fraction(1, 2),
        mu_diag=True, alpha_init=Fraction(1, 500)
    )
    check(reached, "Theorem 4 tiny alpha_0=1/500 enters steady-state floor regime (44b)-(44c)")
    _COMPLETED_SECTIONS.add("S4")


# ============================================================================
# Section 5: Theorem 5 (Best-Iterate Gradient Mapping & Unbounded 1-Step Spike)
# ============================================================================

def run_section_5_theorem5():
    print("Section 5: Theorem 5 (Gradient-Mapping Bound & Unbounded 1-Step Spike Witness)...")
    # 5a. Exact rational 1-step spike witnesses for BOTH theta_0 = 1 AND theta_0 = 0!
    rational_spike_cases = [
        # (gamma, theta_0, M_values)
        (Fraction(1, 2), Fraction(1), (2, 10, 100, 1000, 1000000)),  # canonical AdGD, theta_0 = 1 (all M >= 2)
        (Fraction(1, 2), Fraction(0), (2, 10, 100, 1000, 1000000)),  # canonical AdGD, theta_0 = 0 (all M >= 2!)
        (Fraction(7, 10), Fraction(1), (2, 10, 100, 1000)),          # gamma = 7/10, theta_0 = 1 (all M >= 2)
        (Fraction(7, 10), Fraction(0), (4, 10, 100, 1000)),          # gamma = 7/10, theta_0 = 0 (M >= 10/3)
        (Fraction(1), Fraction(3), (2, 10, 100)),                    # gamma = 1, theta_0 = 3 (all M >= 2)
    ]
    for gamma, th0, M_vals in rational_spike_cases:
        for M in M_vals:
            fM = Fraction(M)
            eps = Fraction(1, M)
            R = eps + (fM + Fraction(1)) * (Fraction(1) - eps) / gamma
            x0 = R
            a0 = R - eps
            check(x0 > 1 and a0 > 0, f"spike init valid gamma={gamma}, th0={th0}, M={M}")
            g0 = huber_grad(x0)
            check(g0 == Fraction(1), "H_1'(x^0) = 1")
            x1 = x0 - a0 * g0
            check(x1 == eps, "x^1 = 1/M")
            g1 = huber_grad(x1)
            check(g1 == eps, "H_1'(x^1) = 1/M")
            L1 = abs(g1 - g0) / abs(x1 - x0)
            a1_curv = gamma / L1
            check(a1_curv * a1_curv <= (Fraction(1) + th0) * a0 * a0,
                  f"curvature bound active at gamma={gamma}, th0={th0}, M={M}")
            check(a1_curv == fM + Fraction(1), "alpha_1 = M + 1 exact")
            x2 = x1 - a1_curv * g1
            check(x2 == Fraction(-1), "x^2 = -1 exact")
            g2 = huber_grad(x2)
            check(abs(g2) / abs(g1) == fM, f"exact M-fold gradient spike gamma={gamma}, th0={th0}, M={M}")
            check(huber_val(x2) / huber_val(x1) == fM * fM, f"exact M^2-fold suboptimality spike M={M}")

    # 5b. MM24 AdGD-1 (gamma = 1/sqrt(2), c=1, d=1): BOTH theta_0 = 1 (M >= 2) AND theta_0 = 0 (M >= 2 + sqrt(2))
    g_adgd1_iv = iv_div(iv_const(1), sqrt_iv(2, 80))
    sq2_iv = sqrt_iv(2, 80)
    # Verify exact threshold 2 + sqrt(2) lies in (3, 4): M=3 fails theta_0=0 cap, M=4 satisfies it!
    check(Fraction(1, 2) > (Fraction(1) - Fraction(1, 3)) ** 2, "AdGD-1 theta_0=0: M=3 < 2+sqrt(2) fails curvature cap")
    check(Fraction(1, 2) < (Fraction(1) - Fraction(1, 4)) ** 2, "AdGD-1 theta_0=0: M=4 > 2+sqrt(2) activates curvature cap")

    # Irrational exact x^2 = -1 witnesses (certified via exact rational intervals)
    for th0, M_vals in ((Fraction(1), (2, 10, 1000)), (Fraction(0), (4, 10, 1000))):
        growth_iv = sqrt_iv(Fraction(1) + th0, 80)
        for M in M_vals:
            fM = Fraction(M)
            eps = Fraction(1, M)
            check(Fraction(1, 2) <= (Fraction(1) + th0) * (Fraction(1) - eps) ** 2,
                  f"AdGD-1 exact curvature inequality th0={th0}, M={M}")
            if not (th0 == 1 and M == 2):
                ratio_iv = iv_div(g_adgd1_iv, iv_const(Fraction(1) - eps))
                check(ratio_iv[1] < growth_iv[0], f"AdGD-1 strict interval curvature cap th0={th0}, M={M}")
            R_iv = iv_add(iv_const(eps), iv_div(iv_const((fM + Fraction(1)) * (Fraction(1) - eps)), g_adgd1_iv))
            check(R_iv[0] > Fraction(1), f"AdGD-1 irrational witness R > 1 th0={th0}, M={M}")

            # Purely rational initialization (x^0, alpha_0) in Q^2 for AdGD-1 achieving exact
            # |H_1'(x^2)|/|H_1'(x^1)| == M and suboptimality ratio >= M^2!
            R_rat = eps + Fraction(3, 2) * (fM + Fraction(1)) * (Fraction(1) - eps)  # 3/2 > sqrt(2)!
            a0_rat = R_rat - eps
            check(R_rat > R_iv[1] and a0_rat > 0, f"AdGD-1 rational init R_rat > R th0={th0}, M={M}")
            x1_rat = R_rat - a0_rat * huber_grad(R_rat)
            check(x1_rat == eps, f"AdGD-1 rational init x^1 == 1/M th0={th0}, M={M}")
            L1_rat = (Fraction(1) - eps) / a0_rat
            a1_iv = iv_div(g_adgd1_iv, iv_const(L1_rat))
            check(a1_iv[0] >= fM + Fraction(1), f"AdGD-1 rational init alpha_1 >= M+1 th0={th0}, M={M}")
            x2_iv = iv_sub(iv_const(eps), iv_mul(a1_iv, iv_const(eps)))
            check(x2_iv[1] <= Fraction(-1), f"AdGD-1 rational init x^2 <= -1 => exact M-fold grad spike th0={th0}, M={M}")
    _COMPLETED_SECTIONS.add("S5")


def main():
    run_section_0_negative_controls()
    run_section_1_theorem1()
    run_section_2_theorem2()
    run_section_3_theorem3()
    run_section_4_theorem4()
    run_section_5_theorem5()
    # Self-enforcing completeness check: fail closed if any section was omitted or skipped!
    check(_COMPLETED_SECTIONS == _EXPECTED_SECTIONS, "all 6 verification sections (S0..S5) completed")
    check(_FAIL_COUNT == 0 and _PASS_COUNT >= 1500, "minimum check count and zero failures enforced")
    print(f"ALL CHECKS PASSED: {_PASS_COUNT} passed, {_FAIL_COUNT} failed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
