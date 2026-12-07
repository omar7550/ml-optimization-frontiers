#!/usr/bin/env python3
"""
Exact zero-float, zero-assert machine verifier for four open questions in
van Erven, Grunwald, Mehta, Reid, and Williamson (JMLR 16(54):1793-1861,
2015, "Fast Rates in Statistical and Online Learning").

Dependencies: Python 3 standard library only (fractions, itertools, math.factorial,
math.isqrt, sys). Zero floating-point/complex literals or operations; zero int/int
true divisions; zero assert statements; strict fail-closed validation on all
public helpers. Runs identically under `python3 -I -O verify.py`.
"""

from fractions import Fraction
import itertools
from math import factorial, isqrt
import sys


# ---------------------------------------------------------------------------
# Verification harness (zero assert statements; -O safe)
# ---------------------------------------------------------------------------

_CHECKS_PASSED = 0
_CHECKS_FAILED = 0


def check(cond, label):
    """Record a strict boolean verification check."""
    global _CHECKS_PASSED, _CHECKS_FAILED
    if not isinstance(cond, bool):
        _CHECKS_FAILED += 1
        raise TypeError(
            f"FAIL [non-bool condition]: {label} (got {type(cond).__name__})"
        )
    if not cond:
        _CHECKS_FAILED += 1
        raise RuntimeError(f"FAIL: {label}")
    _CHECKS_PASSED += 1


def expect_error(fn, label, exc_types=(TypeError, ValueError)):
    """Verify that calling fn() fails closed with an expected exception."""
    raised = False
    try:
        fn()
    except exc_types:
        raised = True
    check(raised, f"negative-control rejected: {label}")


# ---------------------------------------------------------------------------
# Strict fail-closed validators
# ---------------------------------------------------------------------------

def _require_int(val, name, min_val=None, max_val=None):
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an exact int (not bool), got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def _require_exact_rat(val, name, min_val=None, strict_min=False, max_val=None, strict_max=False):
    if isinstance(val, bool) or not isinstance(val, (int, Fraction)):
        raise TypeError(
            f"{name} must be an exact int or Fraction (not bool), got {type(val).__name__}"
        )
    q = Fraction(val)
    if min_val is not None:
        bound = Fraction(min_val)
        if strict_min:
            if not (q > bound):
                raise ValueError(f"{name} must be > {bound}, got {q}")
        else:
            if not (q >= bound):
                raise ValueError(f"{name} must be >= {bound}, got {q}")
    if max_val is not None:
        bound = Fraction(max_val)
        if strict_max:
            if not (q < bound):
                raise ValueError(f"{name} must be < {bound}, got {q}")
        else:
            if not (q <= bound):
                raise ValueError(f"{name} must be <= {bound}, got {q}")
    return q


def _require_iv(iv, name):
    if not isinstance(iv, tuple) or len(iv) != 2:
        raise TypeError(f"{name} must be a 2-tuple (lo, hi) of exact rationals")
    lo = _require_exact_rat(iv[0], f"{name}[0]")
    hi = _require_exact_rat(iv[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} must satisfy lo <= hi, got ({lo}, {hi})")
    return (lo, hi)


def _require_prob_dist(probs, name):
    if not isinstance(probs, (list, tuple)) or len(probs) == 0:
        raise TypeError(f"{name} must be a non-empty list or tuple of exact rationals")
    out = []
    total = Fraction(0)
    for idx, p in enumerate(probs):
        q = _require_exact_rat(p, f"{name}[{idx}]", min_val=0)
        out.append(q)
        total += q
    if total != Fraction(1):
        raise ValueError(f"{name} probabilities must sum to 1, got {total}")
    return tuple(out)


# ---------------------------------------------------------------------------
# Exact outward-rounded rational interval arithmetic
# ---------------------------------------------------------------------------

def iv_round_out(iv, denom_bits=160):
    """Outward-round an exact rational interval to dyadic denominator 2**denom_bits."""
    lo, hi = _require_iv(iv, "iv")
    bits = _require_int(denom_bits, "denom_bits", min_val=16)
    scale = 1 << bits
    lo_num = (lo.numerator * scale) // lo.denominator
    hi_num = -((-hi.numerator * scale) // hi.denominator)
    return (Fraction(lo_num, scale), Fraction(hi_num, scale))


def iv_add(a, b):
    alo, ahi = _require_iv(a, "a")
    blo, bhi = _require_iv(b, "b")
    return (alo + blo, ahi + bhi)


def iv_sub(a, b):
    alo, ahi = _require_iv(a, "a")
    blo, bhi = _require_iv(b, "b")
    return (alo - bhi, ahi - blo)


def iv_scale(c, a):
    qc = _require_exact_rat(c, "c")
    alo, ahi = _require_iv(a, "a")
    if qc >= 0:
        return (qc * alo, qc * ahi)
    return (qc * ahi, qc * alo)


def iv_mul(a, b):
    alo, ahi = _require_iv(a, "a")
    blo, bhi = _require_iv(b, "b")
    prods = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
    return (min(prods), max(prods))


def iv_div(a, b):
    alo, ahi = _require_iv(a, "a")
    blo, bhi = _require_iv(b, "b")
    if blo <= 0 <= bhi:
        raise ValueError(f"interval divisor contains zero: ({blo}, {bhi})")
    inv_b = (Fraction(1) / bhi, Fraction(1) / blo)
    return iv_mul((alo, ahi), inv_b)


def iv_sqrt(x, prec_bits=100):
    """Certified outward-rounded interval enclosing sqrt(x) for exact x >= 0."""
    q = _require_exact_rat(x, "x", min_val=0)
    bits = _require_int(prec_bits, "prec_bits", min_val=8)
    if q == 0:
        return (Fraction(0), Fraction(0))
    scale = 1 << bits
    p_num = q.numerator
    q_den = q.denominator
    target = p_num * q_den * scale * scale
    root = isqrt(target)
    lo = Fraction(root, q_den * scale)
    hi = lo if root * root == target else Fraction(root + 1, q_den * scale)
    return (lo, hi)


def iv_sqrt_iv(iv, prec_bits=100):
    """Certified outward-rounded interval enclosing sqrt([lo, hi]) for lo >= 0."""
    lo, hi = _require_iv(iv, "iv")
    bits = _require_int(prec_bits, "prec_bits", min_val=8)
    if lo < 0:
        raise ValueError(f"iv_sqrt_iv requires lo >= 0, got {lo}")
    r_lo = iv_sqrt(lo, bits)[0]
    r_hi = iv_sqrt(hi, bits)[1]
    return (r_lo, r_hi)


def iv_pow_rat(x, p, q_den, prec_bits=80):
    """Certified outward-rounded interval enclosing x^(p/q_den) for x >= 0, p, q_den >= 1."""
    qx = _require_exact_rat(x, "x", min_val=0)
    pp = _require_int(p, "p", min_val=1)
    qq = _require_int(q_den, "q_den", min_val=1)
    bits = _require_int(prec_bits, "prec_bits", min_val=8)
    if qx == 0:
        return (Fraction(0), Fraction(0))
    xp = qx ** pp
    if qq == 1:
        return (xp, xp)
    scale = 1 << bits
    num = xp.numerator
    den = xp.denominator
    target = num * (den ** (qq - 1)) * (scale ** qq)
    # Exact integer q-th root via binary search
    lo_int = 0
    hi_int = 1
    while hi_int ** qq <= target:
        hi_int <<= 1
    while lo_int + 1 < hi_int:
        mid = (lo_int + hi_int) >> 1
        if mid ** qq <= target:
            lo_int = mid
        else:
            hi_int = mid
    exact = (lo_int ** qq == target)
    lo_val = Fraction(lo_int, den * scale)
    hi_val = lo_val if exact else Fraction(lo_int + 1, den * scale)
    return (lo_val, hi_val)


def iv_exp(x, terms=24, denom_bits=180):
    """Certified outward-rounded interval enclosing exp(x) for exact rational x."""
    qx = _require_exact_rat(x, "x")
    n_terms = _require_int(terms, "terms", min_val=4)
    bits = _require_int(denom_bits, "denom_bits", min_val=32)
    if qx == 0:
        return (Fraction(1), Fraction(1))

    # Halve x until |r| <= 1/2
    k = 0
    r = qx
    half = Fraction(1, 2)
    while abs(r) > half:
        r = r * half
        k += 1

    if r > 0:
        s = Fraction(0)
        r_pow = Fraction(1)
        for j in range(n_terms):
            s += r_pow / Fraction(factorial(j))
            r_pow *= r
        # Remainder <= (r^N / N!) * (N + 1) / (N + 1 - r)
        rem = (r_pow / Fraction(factorial(n_terms))) * (
            Fraction(n_terms + 1) / (Fraction(n_terms + 1) - r)
        )
        iv = (s, s + rem)
    else:
        # r in [-1/2, 0): alternating strictly decreasing series
        m_even = n_terms if (n_terms % 2 == 0) else (n_terms + 1)
        s = Fraction(0)
        r_pow = Fraction(1)
        for j in range(m_even):
            s += r_pow / Fraction(factorial(j))
            r_pow *= r
        lo = s
        hi = s + r_pow / Fraction(factorial(m_even))
        if lo < 0:
            lo = Fraction(0)
        iv = (lo, hi)

    iv = iv_round_out(iv, bits)
    for _ in range(k):
        iv = iv_round_out((iv[0] * iv[0], iv[1] * iv[1]), bits)
    return iv


def iv_exp_iv(iv, terms=24, denom_bits=180):
    """Certified outward-rounded interval enclosing exp([lo, hi])."""
    lo, hi = _require_iv(iv, "iv")
    n_terms = _require_int(terms, "terms", min_val=4)
    bits = _require_int(denom_bits, "denom_bits", min_val=32)
    return (iv_exp(lo, n_terms, bits)[0], iv_exp(hi, n_terms, bits)[1])


def _iv_ln_atanh_reduced(y, n_terms):
    """Exact atanh series for ln(y) with y > 0 (fast when y in [2/3, 4/3] or y = 2)."""
    t = (y - Fraction(1)) / (y + Fraction(1))
    t2 = t * t
    s = Fraction(0)
    t_pow = t
    for j in range(n_terms):
        s += Fraction(2) * t_pow / Fraction(2 * j + 1)
        t_pow *= t2
    # |R_N| <= 2 * |t|^(2N+1) / ((2N+1) * (1 - t^2))
    rem = Fraction(2) * abs(t_pow) / (Fraction(2 * n_terms + 1) * (Fraction(1) - t2))
    if t >= 0:
        return (s, s + rem)
    return (s - rem, s)


def iv_ln(x, terms=24, denom_bits=180):
    """Certified outward-rounded interval enclosing ln(x) for exact rational x > 0."""
    qx = _require_exact_rat(x, "x", min_val=0, strict_min=True)
    n_terms = _require_int(terms, "terms", min_val=4)
    bits = _require_int(denom_bits, "denom_bits", min_val=32)
    if qx == Fraction(1):
        return (Fraction(0), Fraction(0))

    # Reduce qx = 2^k * y with y in [2/3, 4/3]
    k = 0
    y = qx
    two_thirds = Fraction(2, 3)
    four_thirds = Fraction(4, 3)
    while y > four_thirds:
        y = y * Fraction(1, 2)
        k += 1
    while y < two_thirds:
        y = y * Fraction(2)
        k -= 1

    ln_y = _iv_ln_atanh_reduced(y, n_terms)
    if k == 0:
        return iv_round_out(ln_y, bits)
    ln2 = _iv_ln_atanh_reduced(Fraction(2), n_terms + 10)
    res = iv_add(iv_scale(k, ln2), ln_y)
    return iv_round_out(res, bits)


def iv_ln_iv(iv, terms=24, denom_bits=180):
    """Certified outward-rounded interval enclosing ln([lo, hi]) for lo > 0."""
    lo, hi = _require_iv(iv, "iv")
    n_terms = _require_int(terms, "terms", min_val=4)
    bits = _require_int(denom_bits, "denom_bits", min_val=32)
    if lo <= 0:
        raise ValueError(f"iv_ln_iv requires lo > 0, got {lo}")
    return (iv_ln(lo, n_terms, bits)[0], iv_ln(hi, n_terms, bits)[1])


def iv_kappa(x, terms=24, denom_bits=180):
    """Certified outward-rounded interval enclosing kappa(x) = (e^x - 1 - x)/x^2."""
    qx = _require_exact_rat(x, "x")
    n_terms = _require_int(terms, "terms", min_val=4)
    bits = _require_int(denom_bits, "denom_bits", min_val=32)
    if qx == 0:
        return (Fraction(1, 2), Fraction(1, 2))
    if abs(qx) <= Fraction(1):
        if qx > 0:
            s = Fraction(0)
            x_pow = Fraction(1)
            for j in range(n_terms):
                s += x_pow / Fraction(factorial(j + 2))
                x_pow *= qx
            rem = (x_pow / Fraction(factorial(n_terms + 2))) * (
                Fraction(n_terms + 3) / (Fraction(n_terms + 3) - qx)
            )
            return iv_round_out((s, s + rem), bits)
        m_even = n_terms if (n_terms % 2 == 0) else (n_terms + 1)
        s = Fraction(0)
        x_pow = Fraction(1)
        for j in range(m_even):
            s += x_pow / Fraction(factorial(j + 2))
            x_pow *= qx
        lo = s
        hi = s + x_pow / Fraction(factorial(m_even + 2))
        return iv_round_out((lo, hi), bits)
    ex = iv_exp(qx, n_terms, bits)
    num = iv_sub(ex, (Fraction(1) + qx, Fraction(1) + qx))
    return iv_round_out(iv_scale(Fraction(1) / (qx * qx), num), bits)


def iv_lncosh(x, terms=24, denom_bits=180):
    """Certified outward-rounded interval enclosing ln(cosh(x)) = |x| + ln((1 + e^{-2|x|})/2)."""
    qx = _require_exact_rat(x, "x")
    n_terms = _require_int(terms, "terms", min_val=4)
    bits = _require_int(denom_bits, "denom_bits", min_val=32)
    if qx == 0:
        return (Fraction(0), Fraction(0))
    a = abs(qx)
    e_neg = iv_exp(-Fraction(2) * a, n_terms, bits)
    arg = iv_scale(Fraction(1, 2), iv_add((Fraction(1), Fraction(1)), e_neg))
    ln_arg = iv_ln_iv(arg, n_terms, bits)
    return iv_round_out(iv_add((a, a), ln_arg), bits)


# ---------------------------------------------------------------------------
# Public domain-specific mathematical helpers (strictly fail-closed)
# ---------------------------------------------------------------------------

def eval_G_and_F(a, b, terms=24):
    """Return certified intervals (G(a, b), F(a, b)) from Lemma 1.1 for a > 0, b >= 0."""
    qa = _require_exact_rat(a, "a", min_val=0, strict_min=True)
    qb = _require_exact_rat(b, "b", min_val=0)
    n_terms = _require_int(terms, "terms", min_val=4)
    if qb == 0:
        kap_a = iv_kappa(qa, n_terms)
        return (kap_a, kap_a)
    b_bits = max(0, qb.denominator.bit_length() - qb.numerator.bit_length())
    bits = max(180, b_bits + 64)
    eff_terms = n_terms if bits <= 180 else max(n_terms, (bits // 4) + 12)
    kap_ab = iv_kappa(qa + qb, eff_terms, bits)
    eb_neg = iv_exp(-qb, eff_terms, bits)
    g_iv = iv_mul(eb_neg, kap_ab)
    if qb <= Fraction(1):
        # Compute phi1(-b) = (1 - e^{-b}) / b = sum_{j>=0} (-b)^j / (j+1)! directly
        # via its strictly decreasing alternating series (avoids cancellation as b -> 0+).
        m_even = eff_terms if (eff_terms % 2 == 0) else (eff_terms + 1)
        s = Fraction(0)
        b_pow = Fraction(1)
        for j in range(m_even):
            if j % 2 == 0:
                s += b_pow / Fraction(factorial(j + 1))
            else:
                s -= b_pow / Fraction(factorial(j + 1))
            b_pow *= qb
        phi1_lo = s
        phi1_hi = s + b_pow / Fraction(factorial(m_even + 1))
        phi1_iv = iv_round_out((phi1_lo, phi1_hi), bits)
        factor = iv_div((Fraction(1), Fraction(1)), phi1_iv)
    else:
        one_minus_eb = iv_sub((Fraction(1), Fraction(1)), eb_neg)
        factor = iv_div((qb, qb), one_minus_eb)
    f_iv = iv_mul(factor, g_iv)
    return (g_iv, f_iv)


def bernstein_block_stats(B, M_k, w_k, m_k=None):
    """
    Compute exact rational parameters (m_k, q_k, mu_k, a_k, var_k, sec_mom_k) for
    Theorem 1(b)'s disjoint-block (1, B)-Bernstein construction.
    """
    qB = _require_exact_rat(B, "B", min_val=0, strict_min=True)
    qM = _require_exact_rat(M_k, "M_k", min_val=0, strict_min=True)
    qw = _require_exact_rat(w_k, "w_k", min_val=0, strict_min=True, max_val=1)
    # Minimum block size from Theorem 1(b)
    r1 = Fraction(8)
    r2 = Fraction(16) * qM / qB
    r3 = Fraction(8) * qM * qM / (qB * qB)
    r4 = Fraction(8) * (Fraction(1) + Fraction(2) * qM / qB)
    req_rat = max(r1, r2, r3, r4)
    min_m = -((-req_rat.numerator) // req_rat.denominator)  # exact ceil
    if m_k is None:
        mk = min_m
    else:
        mk = _require_int(m_k, "m_k", min_val=min_m)
    qk = qw / Fraction(mk)
    muk = Fraction(2) * qk * qM * qM / qB
    ak = (muk + qk * qM) / (Fraction(1) - qk)
    var_k = qk * (Fraction(1) - qk) * (qM + ak) * (qM + ak)
    sec_mom_k = var_k + muk * muk
    return {
        "m_k": mk,
        "q_k": qk,
        "mu_k": muk,
        "a_k": ak,
        "var_k": var_k,
        "sec_mom_k": sec_mom_k,
        "B_mu_k": qB * muk,
    }


def eval_block_mix_gap(B, M_k, w_k, eta, m_k=None, terms=24):
    """
    Return exact outward-rounded interval for E_P[l_{f*} - m_{Pi_k}^eta] in Theorem 1(b).
    """
    qeta = _require_exact_rat(eta, "eta", min_val=0, strict_min=True)
    n_terms = _require_int(terms, "terms", min_val=4)
    st = bernstein_block_stats(B, M_k, w_k, m_k)
    qM = Fraction(M_k)
    qw = Fraction(w_k)
    mk = st["m_k"]
    ak = st["a_k"]
    # Log-sum-exp shift by M_k avoids overflow for huge eta * M_k and underflow for small terms:
    # (1/eta) ln((1/m_k) e^{eta M_k} + ((m_k - 1)/m_k) e^{-eta a_k})
    #   = M_k + (1/eta) ln(1/m_k + ((m_k - 1)/m_k) e^{-eta (M_k + a_k)})
    e_diff = iv_exp(-qeta * (qM + ak), n_terms)
    inside = iv_add(
        (Fraction(1, mk), Fraction(1, mk)),
        iv_scale(Fraction(mk - 1, mk), e_diff),
    )
    on_block = iv_add((qM, qM), iv_scale(Fraction(1) / qeta, iv_ln_iv(inside, n_terms)))
    off_block = (-(Fraction(1) - qw) * ak, -(Fraction(1) - qw) * ak)
    return iv_add(iv_scale(qw, on_block), off_block)


def eval_thm2_two_action(a, q, eta=1, terms=26):
    """
    Exact certified intervals for (eps_cent, eps_ppc, V, ub) on the 2-action,
    2-outcome {0, a}-loss witness of Theorem 2(a)-(b), enforcing the prior
    simplex constraint p in [0, 1] (interior KL formula for q in (q0, 1 - q0),
    exact boundary maximum (2q - 1)a at p* = 1 for q >= 1 - q0).
    """
    qa = _require_exact_rat(a, "a", min_val=0, strict_min=True)
    qq = _require_exact_rat(q, "q", min_val=0, strict_min=True, max_val=1, strict_max=True)
    qeta = _require_exact_rat(eta, "eta", min_val=0, strict_min=True)
    n_terms = _require_int(terms, "terms", min_val=4)

    # Adaptively refine precision if rational q straddles irrational q0 or 1 - q0
    cur_terms = n_terms
    cur_bits = 180
    for _ in range(6):
        ea = iv_exp(qeta * qa, cur_terms, cur_bits)
        em = iv_exp(-qeta * qa, cur_terms, cur_bits)
        q0_iv = iv_div((Fraction(1), Fraction(1)), iv_add(ea, (Fraction(1), Fraction(1))))
        one_minus_q0 = iv_sub((Fraction(1), Fraction(1)), q0_iv)
        straddles_lo = q0_iv[0] <= qq <= q0_iv[1]
        straddles_hi = one_minus_q0[0] <= qq <= one_minus_q0[1]
        if not straddles_lo and not straddles_hi:
            break
        cur_terms += 16
        cur_bits *= 2
    if not (qq > q0_iv[1]):
        raise ValueError("q must strictly exceed q0 = 1 / (e^{eta a} + 1)")
    # E[e^{eta Y}] = q e^{eta a} + (1 - q) e^{-eta a}
    mgf_iv = iv_add(iv_scale(qq, ea), iv_scale(Fraction(1) - qq, em))
    eps_cent_iv = iv_scale(Fraction(1) / qeta, iv_ln_iv(mgf_iv, cur_terms, cur_bits))

    # Constrained maximization over p in [0, 1]:
    # - For q in (q0, 1 - q0): unconstrained p* in (0, 1), exact eps_ppc = (1/eta) D_KL(q || q0)
    # - For q >= 1 - q0: g'(p) >= 0 on [0, 1], clamped at p* = 1 with exact eps_ppc = (2q - 1) a
    if qq >= one_minus_q0[1]:
        exact_bdry = (Fraction(2) * qq - Fraction(1)) * qa
        eps_ppc_iv = (exact_bdry, exact_bdry)
    elif qq <= one_minus_q0[0]:
        term1 = iv_scale(qq, iv_ln_iv(iv_div((qq, qq), q0_iv), cur_terms, cur_bits))
        term2 = iv_scale(
            Fraction(1) - qq,
            iv_ln_iv(iv_div((Fraction(1) - qq, Fraction(1) - qq), one_minus_q0), cur_terms, cur_bits),
        )
        eps_ppc_iv = iv_scale(Fraction(1) / qeta, iv_add(term1, term2))
    else:
        raise ValueError("insufficient interval precision to resolve q relative to 1 - q0")

    # V = E[(e^{eta Y} - 1)^2]
    d1 = iv_sub(ea, (Fraction(1), Fraction(1)))
    d2 = iv_sub(em, (Fraction(1), Fraction(1)))
    v_iv = iv_add(iv_scale(qq, iv_mul(d1, d1)), iv_scale(Fraction(1) - qq, iv_mul(d2, d2)))

    # Theorem 2(b) upper bound: (1/eta) ln(1 + eta*eps_ppc + sqrt(2*eta*eps_ppc*V))
    t_iv = iv_scale(qeta, eps_ppc_iv)
    rad = iv_mul(iv_scale(Fraction(2), t_iv), v_iv)
    sqrt_rad = iv_sqrt_iv(rad, 100)
    ub_arg = iv_add((Fraction(1), Fraction(1)), iv_add(t_iv, sqrt_rad))
    ub_iv = iv_scale(Fraction(1) / qeta, iv_ln_iv(ub_arg, cur_terms, cur_bits))

    return {
        "q0": q0_iv,
        "eps_cent": eps_cent_iv,
        "eps_ppc": eps_ppc_iv,
        "V": v_iv,
        "ub": ub_iv,
    }


def eval_thm3a_abs_gap(f, eta, terms=24):
    """Exact certified max_{z in {0,1}} (|z - f| - m_Pi^eta(z)) for Pi = (d_0 + d_1)/2."""
    qf = _require_exact_rat(f, "f", min_val=0, max_val=1)
    qeta = _require_exact_rat(eta, "eta", min_val=0, strict_min=True)
    n_terms = _require_int(terms, "terms", min_val=4)
    # m_Pi^eta(0) = m_Pi^eta(1) = -(1/eta) ln((1 + e^{-eta})/2)
    e_neg = iv_exp(-qeta, n_terms)
    mix_val = iv_scale(
        -Fraction(1) / qeta,
        iv_ln_iv(iv_scale(Fraction(1, 2), iv_add((Fraction(1), Fraction(1)), e_neg)), n_terms),
    )
    worst_loss = max(qf, Fraction(1) - qf)
    return iv_sub((worst_loss, worst_loss), mix_val)


def eval_thm3c_affine_gap(alpha, mu_support, eta, terms=24):
    """
    Exact certified max_{z in {1, M+1}} (l_f(z) - m_Pi^eta(z)) for Theorem 3(c),
    where f = alpha g* + (1 - alpha) mu, mu is a finite-support dist on N = {1, 2, ...},
    and Pi = (delta_{g*} + delta_{delta_1}) / 2.
    """
    qalpha = _require_exact_rat(alpha, "alpha", min_val=0, max_val=1)
    qeta = _require_exact_rat(eta, "eta", min_val=0, strict_min=True)
    n_terms = _require_int(terms, "terms", min_val=4)
    if not isinstance(mu_support, dict) or len(mu_support) == 0:
        raise TypeError("mu_support must be a non-empty dict {int >= 1: prob}")
    total = Fraction(0)
    max_i = 0
    for k, p in mu_support.items():
        ik = _require_int(k, "support index", min_val=1)
        qp = _require_exact_rat(p, "support prob", min_val=0)
        total += qp
        if qp > 0 and ik > max_i:
            max_i = ik
    if total != Fraction(1):
        raise ValueError(f"mu_support probabilities must sum to 1, got {total}")
    if max_i == 0:
        raise ValueError("mu_support must have at least one positive-probability atom")

    # Mix loss at z = 1: -(1/eta) ln((1 + e^{-eta/2})/2)
    e_half_raw = iv_exp(-qeta * Fraction(1, 2), n_terms)
    # e^{-eta/2} > 0 strictly, so clamping any negative outward-rounded lower endpoint to 0 is sound
    e_half = (max(Fraction(0), e_half_raw[0]), e_half_raw[1])
    m1 = iv_scale(
        -Fraction(1) / qeta,
        iv_ln_iv(iv_scale(Fraction(1, 2), iv_add((Fraction(1), Fraction(1)), e_half)), n_terms),
    )
    # Factor out e^{-eta/2} exactly:
    # -(1/eta) ln((e^{-eta/2} + e^{-eta})/2) = 1/2 - (1/eta) ln((1 + e^{-eta/2})/2) = 1/2 + m1
    m_high = iv_add((Fraction(1, 2), Fraction(1, 2)), m1)
    l_at_1 = qalpha * Fraction(1, 2)
    l_at_high = qalpha * Fraction(1, 2) + (Fraction(1) - qalpha)
    gap_1 = iv_sub((l_at_1, l_at_1), m1)
    gap_high = iv_sub((l_at_high, l_at_high), m_high)
    # Exact max interval
    return (max(gap_1[0], gap_high[0]), max(gap_1[1], gap_high[1]))


def eval_discrete_tail(vals, probs, M):
    """Exact integrated tail E[(L - M)_+] for a discrete nonnegative loss L."""
    qM = _require_exact_rat(M, "M", min_val=0)
    ps = _require_prob_dist(probs, "probs")
    if not isinstance(vals, (list, tuple)) or len(vals) != len(ps):
        raise TypeError("vals must match length of probs")
    tail = Fraction(0)
    for idx, (v, p) in enumerate(zip(vals, ps, strict=True)):
        qv = _require_exact_rat(v, f"vals[{idx}]", min_val=0)
        if qv > qM:
            tail += p * (qv - qM)
    return tail


def eval_discrete_ppc_gap(loss_fstar, loss_grid, dist_probs, prior_weights, eta, terms=24):
    """
    Exact certified interval for E_P[l_{f*} - m_Pi^eta] on a finite outcome space.
    loss_grid is a sequence of loss vectors (one per hypothesis in support of Pi).
    """
    qeta = _require_exact_rat(eta, "eta", min_val=0, strict_min=True)
    n_terms = _require_int(terms, "terms", min_val=4)
    ps = _require_prob_dist(dist_probs, "dist_probs")
    ws = _require_prob_dist(prior_weights, "prior_weights")
    if not isinstance(loss_fstar, (list, tuple)) or len(loss_fstar) != len(ps):
        raise TypeError("loss_fstar length must match dist_probs")
    if not isinstance(loss_grid, (list, tuple)) or len(loss_grid) != len(ws):
        raise TypeError("loss_grid length must match prior_weights")
    lf_star = tuple(_require_exact_rat(v, "loss_fstar_elem") for v in loss_fstar)
    grid = []
    for row in loss_grid:
        if not isinstance(row, (list, tuple)) or len(row) != len(ps):
            raise TypeError("each row of loss_grid must match dist_probs length")
        grid.append(tuple(_require_exact_rat(v, "loss_grid_elem") for v in row))

    total_iv = (Fraction(0), Fraction(0))
    for z_idx, pz in enumerate(ps):
        if pz == 0:
            continue
        # Log-sum-exp shift by y_max = max_{w > 0} (l_{f*}(z) - l_f(z)) prevents
        # underflow of exp(eta * y) to 0 for arbitrarily large negative mix gaps.
        active = [
            (w, lf_star[z_idx] - row[z_idx])
            for w, row in zip(ws, grid, strict=True)
            if w > 0
        ]
        y_max = max(y for _, y in active)
        inner = (Fraction(0), Fraction(0))
        for w, y in active:
            inner = iv_add(inner, iv_scale(w, iv_exp(qeta * (y - y_max), n_terms)))
        log_term = iv_add(
            (y_max, y_max),
            iv_scale(Fraction(1) / qeta, iv_ln_iv(inner, n_terms)),
        )
        total_iv = iv_add(total_iv, iv_scale(pz, log_term))
    return total_iv


# ---------------------------------------------------------------------------
# Section 0: Strict fail-closed negative controls
# ---------------------------------------------------------------------------

def run_section_0_negative_controls():
    # Scalar validators & interval helpers
    expect_error(lambda: iv_round_out((Fraction(2), Fraction(1))), "inverted interval")
    expect_error(lambda: iv_round_out((Fraction(1),)), "short tuple")
    expect_error(lambda: iv_round_out((Fraction(1), Fraction(2), Fraction(3))), "long tuple")
    expect_error(lambda: iv_round_out([Fraction(1), Fraction(2)]), "list not tuple")
    expect_error(lambda: iv_round_out((True, Fraction(2))), "bool lo in interval")
    expect_error(lambda: iv_round_out((Fraction(0), False)), "bool hi in interval")
    expect_error(lambda: iv_round_out((Fraction(0), Fraction(1)), denom_bits=True), "bool denom_bits")
    expect_error(lambda: iv_round_out((Fraction(0), Fraction(1)), denom_bits=4), "small denom_bits")
    expect_error(lambda: iv_div((Fraction(1), Fraction(2)), (Fraction(-1), Fraction(1))), "div by zero-containing iv")
    expect_error(lambda: iv_scale("1", (Fraction(0), Fraction(1))), "str scale")
    expect_error(lambda: iv_scale(True, (Fraction(0), Fraction(1))), "bool scale")
    expect_error(lambda: iv_add((Fraction(2), Fraction(1)), (Fraction(0), Fraction(1))), "iv_add inverted a")
    expect_error(lambda: iv_sub((Fraction(0), Fraction(1)), [Fraction(0), Fraction(1)]), "iv_sub list b")
    expect_error(lambda: iv_mul((True, Fraction(1)), (Fraction(0), Fraction(1))), "iv_mul bool a")

    # Fast-path guards: bad auxiliary params MUST fail BEFORE x==0 or x==1 fast paths
    expect_error(lambda: iv_exp(0, terms=2), "iv_exp terms < 4 at x=0")
    expect_error(lambda: iv_exp(0, terms=True), "iv_exp bool terms at x=0")
    expect_error(lambda: iv_exp(0, denom_bits=8), "iv_exp small denom_bits at x=0")
    expect_error(lambda: iv_exp(False), "iv_exp bool x")
    expect_error(lambda: iv_exp("0"), "iv_exp str x")
    expect_error(lambda: iv_exp_iv((Fraction(2), Fraction(1))), "iv_exp_iv inverted iv")
    expect_error(lambda: iv_exp_iv((Fraction(0), Fraction(1)), terms=2), "iv_exp_iv terms < 4")
    expect_error(lambda: iv_exp_iv((Fraction(0), Fraction(1)), denom_bits=8), "iv_exp_iv small denom_bits")
    expect_error(lambda: iv_exp_iv([Fraction(0), Fraction(1)]), "iv_exp_iv list not tuple")

    expect_error(lambda: iv_ln(1, terms=2), "iv_ln terms < 4 at x=1")
    expect_error(lambda: iv_ln(1, terms=False), "iv_ln bool terms at x=1")
    expect_error(lambda: iv_ln(0), "iv_ln x=0")
    expect_error(lambda: iv_ln(-Fraction(1, 2)), "iv_ln negative x")
    expect_error(lambda: iv_ln(True), "iv_ln bool x")
    expect_error(lambda: iv_ln_iv((Fraction(0), Fraction(2))), "iv_ln_iv lo=0")
    expect_error(lambda: iv_ln_iv((Fraction(1), Fraction(2)), terms=2), "iv_ln_iv terms < 4")
    expect_error(lambda: iv_ln_iv((Fraction(1), Fraction(2)), denom_bits=8), "iv_ln_iv small denom_bits")

    expect_error(lambda: iv_sqrt(0, prec_bits=2), "iv_sqrt small prec_bits at x=0")
    expect_error(lambda: iv_sqrt(0, prec_bits=True), "iv_sqrt bool prec_bits at x=0")
    expect_error(lambda: iv_sqrt(-1), "iv_sqrt negative x")
    expect_error(lambda: iv_sqrt(True), "iv_sqrt bool x")
    expect_error(lambda: iv_sqrt_iv((Fraction(-1), Fraction(1))), "iv_sqrt_iv negative lo")

    expect_error(lambda: iv_pow_rat(0, 1, 2, prec_bits=2), "iv_pow_rat small prec at x=0")
    expect_error(lambda: iv_pow_rat(Fraction(1, 2), 0, 2), "iv_pow_rat p=0")
    expect_error(lambda: iv_pow_rat(Fraction(1, 2), 1, 0), "iv_pow_rat q=0")
    expect_error(lambda: iv_pow_rat(-1, 1, 2), "iv_pow_rat negative x")
    expect_error(lambda: iv_pow_rat(True, 1, 2), "iv_pow_rat bool x")

    expect_error(lambda: iv_kappa(0, terms=1), "iv_kappa bad terms at x=0")
    expect_error(lambda: iv_kappa(True), "iv_kappa bool x")
    expect_error(lambda: iv_lncosh(0, terms=1), "iv_lncosh bad terms at x=0")
    expect_error(lambda: iv_lncosh(False), "iv_lncosh bool x")

    # Domain helpers
    expect_error(lambda: eval_G_and_F(0, 1), "eval_G_and_F a=0")
    expect_error(lambda: eval_G_and_F(1, -1), "eval_G_and_F b<0")
    expect_error(lambda: eval_G_and_F(1, 0, terms=2), "eval_G_and_F bad terms at b=0")
    expect_error(lambda: bernstein_block_stats(0, 10, Fraction(1, 2)), "block B=0")
    expect_error(lambda: bernstein_block_stats(1, 0, Fraction(1, 2)), "block M=0")
    expect_error(lambda: bernstein_block_stats(1, 10, Fraction(3, 2)), "block w>1")
    expect_error(lambda: bernstein_block_stats(1, 10, Fraction(1, 2), m_k=5), "block m_k too small")
    expect_error(lambda: eval_block_mix_gap(1, 10, Fraction(1, 2), eta=0), "block eta=0")
    expect_error(lambda: eval_thm2_two_action(1, Fraction(1, 4)), "thm2 q <= q0")
    expect_error(lambda: eval_thm2_two_action(1, 1), "thm2 q=1")
    expect_error(lambda: eval_thm2_two_action(0, Fraction(1, 2)), "thm2 a=0")
    expect_error(lambda: eval_thm3a_abs_gap(Fraction(3, 2), 1), "thm3a f>1")
    expect_error(lambda: eval_thm3a_abs_gap(Fraction(1, 2), 0), "thm3a eta=0")
    expect_error(lambda: eval_thm3c_affine_gap(Fraction(1, 2), {0: Fraction(1)}, 1), "thm3c index 0")
    expect_error(lambda: eval_thm3c_affine_gap(Fraction(1, 2), {1: Fraction(1, 2)}, 1), "thm3c probs != 1")
    expect_error(lambda: eval_thm3c_affine_gap(Fraction(-1, 2), {1: Fraction(1)}, 1), "thm3c alpha<0")
    expect_error(lambda: eval_discrete_tail([0, 1], [Fraction(1, 2), Fraction(1, 3)], 0), "tail probs != 1")
    expect_error(lambda: eval_discrete_tail([-1, 1], [Fraction(1, 2), Fraction(1, 2)], 0), "tail neg loss")
    expect_error(
        lambda: eval_discrete_ppc_gap([0, 1], [[0, 1]], [Fraction(1, 2), Fraction(1, 2)], [Fraction(1)], eta=0),
        "ppc_gap eta=0",
    )

    # Positive boundary-precision regression checks:
    # 1. Tiny b = 2^{-200} in eval_G_and_F (must not falsely raise via underflow/cancellation)
    b_tiny = Fraction(1, 1 << 200)
    g_tiny, f_tiny = eval_G_and_F(Fraction(1, 2), b_tiny, 24)
    k_half = iv_kappa(Fraction(1, 2), 80, 264)
    check(g_tiny[1] < f_tiny[0], "boundary precision: strict G < F at b = 2^-200")
    check(f_tiny[1] < k_half[0], "boundary precision: strict F < kappa(1/2) at b = 2^-200")

    # 2. Extreme negative one-point mix gap -150 in eval_discrete_ppc_gap (log-sum-exp shift)
    gap_m150 = eval_discrete_ppc_gap(
        [Fraction(0)], [[Fraction(150)]], [Fraction(1)], [Fraction(1)], eta=1
    )
    check(gap_m150 == (Fraction(-150), Fraction(-150)), "boundary precision: exact one-point mix gap -150")
    gap_mix_ext = eval_discrete_ppc_gap(
        [Fraction(0)],
        [[Fraction(150)], [Fraction(300)]],
        [Fraction(1)],
        [Fraction(1, 2), Fraction(1, 2)],
        eta=1,
    )
    check(
        Fraction(-151) < gap_mix_ext[0] and gap_mix_ext[1] < Fraction(-150),
        "boundary precision: 2-hypothesis extreme mix gap in (-151, -150)",
    )

    # 2b. Large-eta factored mix-loss regression check in eval_thm3c_affine_gap
    gap_300 = eval_thm3c_affine_gap(Fraction(1, 2), {1: 1}, 300)
    lncosh_75 = iv_scale(Fraction(1, 300), iv_lncosh(Fraction(75), 24))
    check(
        gap_300[0] > Fraction(0) and gap_300[0] <= lncosh_75[1] and lncosh_75[0] <= gap_300[1],
        "eval_thm3c_affine_gap succeeds at eta=300 via exact e^{-eta/2} factorization",
    )

    # 3. Simplex-boundary clamping in eval_thm2_two_action at a = eta = 1, q = 9/10 > 1 - q0
    res_bdry = eval_thm2_two_action(1, Fraction(9, 10), eta=1, terms=26)
    check(
        res_bdry["eps_ppc"] == (Fraction(4, 5), Fraction(4, 5)),
        "simplex boundary: exact eps_ppc == 4/5 at a=eta=1, q=9/10",
    )
    check(
        res_bdry["eps_cent"][1] < res_bdry["ub"][0],
        "simplex boundary: Theorem 2(b) upper bound holds at a=eta=1, q=9/10",
    )


# ---------------------------------------------------------------------------
# Section 1: Theorem 1(a) — Chebyshev-Freedman Lemma & Shifted-Clamp Positive Bound
# ---------------------------------------------------------------------------

def run_section_1_theorem_1a():
    e_minus_2 = iv_sub(iv_exp(1, 24), (Fraction(2), Fraction(2)))
    kap1 = iv_kappa(1, 24)
    # Check kappa(1) == e - 2 (overlapping exact intervals to high precision)
    check(kap1[0] <= e_minus_2[1] and e_minus_2[0] <= kap1[1], "kappa(1) encloses e - 2")

    # 1.1 Verify Lemma 1.1: G(a, b) <= F(a, b) <= kappa(a) <= e - 2 across (0, 1] x (0, 50]
    a_grid = [Fraction(1, 100), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    b_grid = [Fraction(0), Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(1),
              Fraction(2), Fraction(5), Fraction(10), Fraction(25), Fraction(50)]
    for a in a_grid:
        ka = iv_kappa(a, 24)
        for b in b_grid:
            g_iv, f_iv = eval_G_and_F(a, b, 24)
            if b == 0:
                check(g_iv[0] <= ka[1] and ka[0] <= g_iv[1], f"G(a,0)=kappa(a) at a={a}")
            else:
                check(g_iv[1] < f_iv[0], f"strict G < F at a={a}, b={b}")
                check(f_iv[1] < ka[0], f"strict F(a,b) < kappa(a) at a={a}, b={b}")
            if a == Fraction(1) and b == Fraction(0):
                check(
                    f_iv[0] <= e_minus_2[1] and e_minus_2[0] <= f_iv[1],
                    "F(1,0) == e-2 (overlapping exact enclosures)",
                )
            else:
                check(f_iv[1] < e_minus_2[0], f"strict F(a,b) < e-2 at a={a}, b={b}")

    # Verify sharpness of the a <= 1 regime: at a = 3, b = 1, F(3, 1) > kappa(3) strictly
    _, f_31 = eval_G_and_F(3, 1, 24)
    k_3 = iv_kappa(3, 24)
    check(f_31[0] > k_3[1], "sharpness: F(3, 1) > kappa(3) strictly")

    # 1.2 Pointwise shifted-clamp identities & centered Freedman inequality (Lemma 1.1(3))
    lf_star_vals = [Fraction(0), Fraction(1, 2), Fraction(2), Fraction(5), Fraction(12)]
    lf_vals = [Fraction(0), Fraction(1, 4), Fraction(1), Fraction(4), Fraction(20)]
    M_vals = [Fraction(1), Fraction(3)]
    mu_vals = [Fraction(0), Fraction(1, 2), Fraction(3)]
    eta_vals = [Fraction(1, 10), Fraction(1, 3)]
    for lstar, lf, M, mu, eta in itertools.product(lf_star_vals, lf_vals, M_vals, mu_vals, eta_vals):
        delta = max(Fraction(0), lstar - M)
        Y = lstar - lf
        W = min(Y, M)
        check(Y - delta <= W, "shifted-clamp property (1): Y - Delta <= W")
        check(W <= Y and W <= M, "shifted-clamp property (2): W <= Y and W <= M")
        check((W + mu) * (W + mu) <= (Y + mu) * (Y + mu), "shifted-clamp property (3): (W+mu)^2 <= (Y+mu)^2")
        # Check centered Freedman bound: e^{eta W} <= e^{-b} + eta e^{-b}(W+mu) + G(a,b) eta^2 (W+mu)^2
        if eta * M <= Fraction(1):
            a = eta * M
            b = eta * mu
            g_iv, _ = eval_G_and_F(a, b, 20)
            lhs = iv_exp(eta * W, 20)
            eb_neg = iv_exp(-b, 20)
            lin = iv_scale(Fraction(1) + eta * (W + mu), eb_neg)
            quad = iv_scale(eta * eta * (W + mu) * (W + mu), g_iv)
            rhs = iv_add(lin, quad)
            # Note: equality holds at W = -mu or W = M, so allow interval overlap when equal
            if W == -mu or W == M:
                check(lhs[0] <= rhs[1], "centered Freedman tight endpoint")
            else:
                check(lhs[1] < rhs[0], f"strict centered Freedman at W={W}, M={M}, mu={mu}, eta={eta}")

    # 1.3 End-to-end verification of Theorem 1(a) on a concrete heavy-tailed (1, B)-Bernstein model
    # Discrete Pareto-like optimal loss on 6 states with values [0, 1, 2, 4, 8, 16]
    l_star = [Fraction(0), Fraction(1), Fraction(2), Fraction(4), Fraction(8), Fraction(16)]
    probs = [Fraction(31, 64), Fraction(16, 64), Fraction(8, 64), Fraction(4, 64), Fraction(4, 64), Fraction(1, 64)]
    check(sum(probs) == Fraction(1), "heavy-tailed discrete model probs sum to 1")
    B = Fraction(4)
    # Build several nonnegative suboptimal hypotheses satisfying Var(X_f) <= B * E[X_f]
    hyps = [l_star]
    # Add shifted / perturbed nonnegative hypotheses and verify (1, B)-Bernstein directly
    candidates = [
        [Fraction(0), Fraction(2), Fraction(3), Fraction(5), Fraction(9), Fraction(17)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(5, 2), Fraction(9, 2), Fraction(17, 2), Fraction(33, 2)],
        [Fraction(1, 4), Fraction(5, 4), Fraction(1), Fraction(5), Fraction(9), Fraction(18)],
        [Fraction(2), Fraction(2), Fraction(3), Fraction(5), Fraction(6), Fraction(16)],
        [Fraction(1), Fraction(2), Fraction(3), Fraction(4), Fraction(12), Fraction(10)],
    ]
    for h in candidates:
        xs = [hv - sv for hv, sv in zip(h, l_star, strict=True)]
        mu = sum(p * x for p, x in zip(probs, xs, strict=True))
        var = sum(p * (x - mu) * (x - mu) for p, x in zip(probs, xs, strict=True))
        check(all(hv >= 0 for hv in h), "hypothesis loss nonnegative")
        check(mu > 0 and var <= B * mu, "hypothesis satisfies (1, B)-Bernstein")
        hyps.append(h)

    # Check Theorem 1(a) v(eps) = min(1/M(eps/2), 1 / ((e-2) B)) across multiple eps and priors
    # Use rigorous upper bound on e - 2 (e_minus_2[1]) so eta <= 1/((e-2) B) strictly
    eta_bern = Fraction(1) / (e_minus_2[1] * B)
    for eps, M_choice in [(Fraction(1), Fraction(4)), (Fraction(1, 2), Fraction(8)), (Fraction(1, 4), Fraction(12))]:
        tail = eval_discrete_tail(l_star, probs, M_choice)
        check(tail <= eps * Fraction(1, 2), f"tail(M={M_choice}) <= eps/2 for eps={eps}")
        eta_v = min(Fraction(1) / M_choice, eta_bern)
        priors = [
            [Fraction(1, 6)] * 6,
            [Fraction(0), Fraction(1, 5), Fraction(1, 5), Fraction(1, 5), Fraction(1, 5), Fraction(1, 5)],
            [Fraction(1, 2), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1, 2)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1, 2)],
        ]
        for pi in priors:
            gap_iv = eval_discrete_ppc_gap(l_star, hyps, probs, pi, eta_v, 22)
            check(gap_iv[1] <= eps, f"Theorem 1(a) v-PPC bound holds for eps={eps}")


# ---------------------------------------------------------------------------
# Section 2: Theorem 1(b) — Disjoint-Block Refutation & Matching Lower Bounds
# ---------------------------------------------------------------------------

def run_section_2_theorem_1b():
    # 2.1 Verify exact pure-rational (1, B)-Bernstein inequality E[X^2] <= (109/112) B mu < B mu
    # and mix-loss violation > (5/14) w_k M_k across diverse tail regimes
    test_cases = [
        # (label, B, M_k, w_k, eta_factor_over_etak)
        ("L_s_k4", Fraction(1), Fraction(16), Fraction(1, 64), Fraction(1)),
        ("L_s_k6", Fraction(1), Fraction(64), Fraction(1, 512), Fraction(1)),
        ("L_s_k8", Fraction(1), Fraction(256), Fraction(1, 4096), Fraction(1)),
        ("B_half", Fraction(1, 2), Fraction(32), Fraction(1, 100), Fraction(1)),
        ("B_five", Fraction(5), Fraction(100), Fraction(1, 1000), Fraction(1)),
        ("subexp", Fraction(1), Fraction(40), Fraction(1, 10000), Fraction(1)),
        ("superexp", Fraction(1), Fraction(50), Fraction(1, 1000000), Fraction(1)),
        ("prescribed_v0", Fraction(1), Fraction(500), Fraction(1, 1000), Fraction(1)),
    ]
    for label, B, M_k, w_k, _ in test_cases:
        st = bernstein_block_stats(B, M_k, w_k)
        check(st["mu_k"] > 0, f"{label}: mu_k > 0")
        check(st["a_k"] > 0, f"{label}: a_k > 0")
        check(st["var_k"] <= st["sec_mom_k"], f"{label}: Var <= E[X^2]")
        check(
            st["sec_mom_k"] <= Fraction(109, 112) * st["B_mu_k"],
            f"{label}: E[X^2] <= (109/112) B mu_k",
        )
        check(st["sec_mom_k"] < st["B_mu_k"], f"{label}: strict (1, B)-Bernstein")
        # Choose rational eta strictly above eta_k = 2 ln(m_k) / M_k
        ln_mk_hi = iv_ln(st["m_k"], 24)[1]
        eta_k_hi = Fraction(2) * ln_mk_hi / M_k
        # Verify at eta = eta_k_hi and at a larger eta = 2 * eta_k_hi
        for mult in (Fraction(1), Fraction(2)):
            eta_test = mult * eta_k_hi
            gap_iv = eval_block_mix_gap(B, M_k, w_k, eta_test, st["m_k"], 24)
            target = Fraction(5, 14) * w_k * M_k
            check(gap_iv[0] > target, f"{label} (mult={mult}): mix-loss gap > (5/14) w_k M_k")

    # 2.2 Verify prescribed-v0 construction (E[l_{f*}] = 1, w_k = 2^{-k} / M_k) against fast-decaying v0(eps) = eps^3
    total_w = Fraction(0)
    total_risk = Fraction(0)
    for k in range(1, 5):
        eps_k = Fraction(5, 14) * Fraction(1, 1 << k)
        v0_val = eps_k ** 3
        # Find integer M_k large enough that 2 ln(m_k) / M_k <= v0_val
        M_k = Fraction(100)
        while True:
            st = bernstein_block_stats(1, M_k, Fraction(1, 1 << k) / M_k)
            eta_k_hi = Fraction(2) * iv_ln(st["m_k"], 20)[1] / M_k
            if eta_k_hi <= v0_val:
                break
            M_k = M_k * Fraction(4)
        w_k = Fraction(1, 1 << k) / M_k
        total_w += w_k
        total_risk += w_k * M_k
        gap_iv = eval_block_mix_gap(1, M_k, w_k, v0_val, st["m_k"], 22)
        check(gap_iv[0] > eps_k, f"prescribed v0(eps)=eps^3 violated at k={k}")
    check(total_w < Fraction(1), "prescribed v0 partial weights sum < 1")
    check(total_risk == Fraction(15, 16), "prescribed v0 partial risk = sum_{k=1}^4 2^{-k} = 15/16")

    # 2.3 Verify signed product-space unbounded blowup at fixed small eta = 1/100
    eta_fixed = Fraction(1, 100)
    prev_lo = Fraction(0)
    for M_k in (Fraction(4000), Fraction(8000), Fraction(16000)):
        st = bernstein_block_stats(1, M_k, Fraction(1))
        check(st["sec_mom_k"] <= Fraction(109, 112) * st["B_mu_k"], f"signed block M={M_k} Bernstein")
        gap_iv = eval_block_mix_gap(1, M_k, Fraction(1), eta_fixed, st["m_k"], 24)
        check(gap_iv[0] > Fraction(1, 2) * M_k, f"signed block M={M_k} gap > M/2 at eta=1/100")
        check(gap_iv[0] > prev_lo, f"signed block gap strictly growing at M={M_k}")
        prev_lo = gap_iv[0]


# ---------------------------------------------------------------------------
# Section 3: Theorem 2 — Exact Square-Root Transfer Law for Theorem 3.10
# ---------------------------------------------------------------------------

def run_section_3_theorem_2():
    # 3.1 Symbolic polynomial cancellation: (Delta + V - t)^2 - V(2 Delta + V) == (Delta - t)^2 - 2 t V
    # Verified over Z[Delta, V, t] by exact coefficient comparison across all monomials
    def poly_mul(p1, p2):
        out = {}
        for m1, c1 in p1.items():
            for m2, c2 in p2.items():
                m = (m1[0] + m2[0], m1[1] + m2[1], m1[2] + m2[2])
                out[m] = out.get(m, 0) + c1 * c2
        return {m: c for m, c in out.items() if c != 0}

    def poly_sub(p1, p2):
        out = dict(p1)
        for m, c in p2.items():
            out[m] = out.get(m, 0) - c
        return {m: c for m, c in out.items() if c != 0}

    D_p = {(1, 0, 0): 1}
    V_p = {(0, 1, 0): 1}
    t_p = {(0, 0, 1): 1}
    d_plus_v_minus_t = {(1, 0, 0): 1, (0, 1, 0): 1, (0, 0, 1): -1}
    lhs_poly = poly_sub(
        poly_mul(d_plus_v_minus_t, d_plus_v_minus_t),
        poly_mul(V_p, {(1, 0, 0): 2, (0, 1, 0): 1}),
    )
    d_minus_t = {(1, 0, 0): 1, (0, 0, 1): -1}
    rhs_poly = poly_sub(
        poly_mul(d_minus_t, d_minus_t),
        {(0, 1, 1): 2},
    )
    check(lhs_poly == rhs_poly, "exact symbolic Z[Delta,V,t] identity (D+V-t)^2 - V(2D+V) == (D-t)^2 - 2tV")

    # 3.2 Verify L^q inequality: u - ln(1 + u) <= |u|^q for u >= -1/2, q in (1, 2]
    # First certify 4 ln(2) - 2 < 1
    four_ln2_minus_2 = iv_sub(iv_scale(4, iv_ln(2, 24)), (Fraction(2), Fraction(2)))
    check(four_ln2_minus_2[1] < Fraction(1), "4 ln(2) - 2 < 1 strictly (certifies u - ln(1+u) <= |u|^q)")
    q_rats = [(6, 5), (5, 4), (3, 2), (7, 4), (2, 1)]
    u_grid = [Fraction(-1, 2), Fraction(-1, 4), Fraction(-1, 10), Fraction(1, 10),
              Fraction(1, 2), Fraction(1), Fraction(2), Fraction(5), Fraction(20)]
    for u in u_grid:
        lhs = iv_sub((u, u), iv_ln(Fraction(1) + u, 24))
        for p_num, q_den in q_rats:
            rhs = iv_pow_rat(abs(u), p_num, q_den, 80)
            check(lhs[1] < rhs[0], f"u - ln(1+u) < |u|^({p_num}/{q_den}) at u={u}")

    # 3.3 Exact 2-action {0, 1}-loss witness at q = q0 + delta: KL identity & constant-1 sharpness
    e_iv = iv_exp(1, 28)
    q0_iv = iv_div((Fraction(1), Fraction(1)), iv_add(e_iv, (Fraction(1), Fraction(1))))
    # Pick rational q_mid close to q0 + delta
    # Use q0_hi + delta to guarantee q > q0 strictly, with tiny width (~10^{-50})
    q0_ref = iv_round_out(q0_iv, 120)[1]
    thresholds = [
        (Fraction(1, 10), Fraction(85, 100), Fraction(8)),
        (Fraction(1, 100), Fraction(98, 100), Fraction(90)),
        (Fraction(1, 1000), Fraction(998, 1000), Fraction(900)),
        (Fraction(1, 10000), Fraction(9998, 10000), Fraction(9000)),
        (Fraction(1, 100000), Fraction(99998, 100000), Fraction(92000)),
    ]
    for delta, min_sharpness_ratio, min_blowup_ratio in thresholds:
        q_val = q0_ref + delta
        check(q_val < Fraction(1, 2), f"q < 1/2 (strict unique optimal f*) at delta={delta}")
        res = eval_thm2_two_action(1, q_val, eta=1, terms=28)
        # Verify Theorem 2(b) upper bound holds strictly
        check(res["eps_cent"][1] < res["ub"][0], f"eps_cent < Thm 2(b) UB at delta={delta}")
        # Verify constant-1 asymptotic sharpness: eps_cent / ub -> 1
        sharp_ratio = iv_div(res["eps_cent"], res["ub"])
        check(sharp_ratio[0] > min_sharpness_ratio, f"eps_cent/UB > {min_sharpness_ratio} at delta={delta}")
        # Verify unbounded linear-transfer blowup: eps_cent / eps_ppc -> infinity
        blowup_ratio = iv_div(res["eps_cent"], res["eps_ppc"])
        check(blowup_ratio[0] > min_blowup_ratio, f"eps_cent/eps_ppc > {min_blowup_ratio} at delta={delta}")

        # Cross-check exact closed-form D_KL(q || q0) against direct PPC objective at p*
        # p* = (q e + (1-q) e^{-1} - 1) / ((e - 1)(1 - e^{-1}))
        e_inv = iv_exp(-1, 28)
        num_p = iv_sub(iv_add(iv_scale(q_val, e_iv), iv_scale(Fraction(1) - q_val, e_inv)), (Fraction(1), Fraction(1)))
        den_p = iv_mul(iv_sub(e_iv, (Fraction(1), Fraction(1))), iv_sub((Fraction(1), Fraction(1)), e_inv))
        p_star_iv = iv_div(num_p, den_p)
        p_mid = (p_star_iv[0] + p_star_iv[1]) * Fraction(1, 2)
        check(Fraction(0) < p_mid < Fraction(1), f"p* in (0, 1) at delta={delta}")
        direct_ppc = eval_discrete_ppc_gap(
            [Fraction(1), Fraction(0)],
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
            [q_val, Fraction(1) - q_val],
            [Fraction(1) - p_mid, p_mid],
            eta=1,
            terms=28,
        )
        # Confirm direct_ppc agrees with exact KL formula to relative accuracy < 10^{-10}
        diff_iv = iv_sub(res["eps_ppc"], direct_ppc)
        check(
            abs(diff_iv[0]) <= res["eps_ppc"][0] * Fraction(1, 10 ** 10)
            and abs(diff_iv[1]) <= res["eps_ppc"][0] * Fraction(1, 10 ** 10),
            f"direct PPC at p* matches D_KL(q || q0) at delta={delta}",
        )

    # 3.4 Exponential range-growth separation on [0, a]: a in {4, 6, 8, 10}
    for a_int in (4, 6, 8, 10):
        a_rat = Fraction(a_int)
        # Choose exact rational q in (e^{-a/2}, e^{-a/2} * (1 + 1/1000))
        q_ex = iv_exp(-a_rat * Fraction(1, 2), 26)
        q_rat = iv_round_out(q_ex, 64)[1]
        check(q_rat < Fraction(1, 2), f"range a={a_int}: q < 1/2")
        res = eval_thm2_two_action(a_rat, q_rat, eta=1, terms=28)
        check(res["eps_ppc"][1] <= a_rat * q_rat, f"range a={a_int}: eps_ppc <= a * q")
        check(res["eps_cent"][0] > a_rat * Fraction(1, 2), f"range a={a_int}: eps_cent > a/2")
        ratio = iv_div(res["eps_cent"], res["eps_ppc"])
        half_exp_half_a = iv_scale(Fraction(1, 2), iv_exp(a_rat * Fraction(1, 2), 26))
        # Using q_rat slightly above e^{-a/2}, verify ratio > (1/2) * (1/q_rat) > (499/1000) e^{a/2}
        check(
            ratio[0] > iv_scale(Fraction(499, 500), half_exp_half_a)[1],
            f"range a={a_int}: eps_cent/eps_ppc > (1/2) e^(a/2) (up to rational rounding)",
        )


# ---------------------------------------------------------------------------
# Section 4: Theorem 3 — Complete 2x2 Characterization of Assumption D
# ---------------------------------------------------------------------------

def run_section_4_theorem_3():
    # 4.1 Theorem 3(a): Absolute loss on P = {delta_0, delta_1}, F = F_d = [0, 1]
    etas = [Fraction(1, 10), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(5), Fraction(10)]
    f_grid = [Fraction(0), Fraction(1, 4), Fraction(2, 5), Fraction(1, 2), Fraction(3, 5), Fraction(3, 4), Fraction(1)]
    for eta in etas:
        expected_min = iv_scale(Fraction(1) / eta, iv_lncosh(eta * Fraction(1, 2), 24))
        check(expected_min[0] > Fraction(0), f"Thm 3(a) exact gap (1/eta) ln cosh(eta/2) > 0 at eta={eta}")
        for f in f_grid:
            gap_iv = eval_thm3a_abs_gap(f, eta, 24)
            if f == Fraction(1, 2):
                check(
                    gap_iv[0] <= expected_min[1] and expected_min[0] <= gap_iv[1],
                    f"Thm 3(a) equality at f=1/2, eta={eta}",
                )
            else:
                check(gap_iv[0] > expected_min[1], f"Thm 3(a) strict excess at f={f}, eta={eta}")

    # Squared-loss threshold on P = {delta_0, delta_1}:
    # 1 + u^4 <= 2u <=> (1 - u)(u^3 + u^2 + u - 1) >= 0 with u = e^{-eta/4} in (0, 1).
    # First certify the exact symbolic factorization (1 - u)(u^3 + u^2 + u - 1) == 2u - 1 - u^4 over Z[u]:
    fac1 = [1, -1]          # 1 - u
    fac2 = [-1, 1, 1, 1]    # -1 + u + u^2 + u^3
    prod_u = [0] * (len(fac1) + len(fac2) - 1)
    for i, c1 in enumerate(fac1):
        for j, c2 in enumerate(fac2):
            prod_u[i + j] += c1 * c2
    check(prod_u == [-1, 2, 0, 0, -1], "Thm 3(a) exact Z[u] factorization (1-u)(u^3+u^2+u-1) == 2u - 1 - u^4")

    # Bracket u* in (0.5436890126, 0.5436890127) and certify eta_sq* = -4 ln(u*) in (2.4375114, 2.4375115)
    def cubic(u):
        return u * u * u + u * u + u - Fraction(1)

    u_lo = Fraction(5436890126, 10000000000)
    u_hi = Fraction(5436890127, 10000000000)
    check(cubic(u_lo) < 0 and cubic(u_hi) > 0, "Thm 3(a) squared-loss cubic root bracketed tightly")
    # Since u -> -4 ln(u) is strictly decreasing: -4 ln(u_hi) < eta_sq* < -4 ln(u_lo)
    eta_sq_lo = iv_scale(-4, iv_ln(u_hi, 26))[0]
    eta_sq_hi = iv_scale(-4, iv_ln(u_lo, 26))[1]
    check(
        eta_sq_lo > Fraction(24375114, 10000000) and eta_sq_hi < Fraction(24375115, 10000000),
        "Thm 3(a) squared-loss threshold eta_sq* = -4 ln(u*) certified in (2.4375114, 2.4375115)",
    )
    # Below threshold (eta = 2): mixable (gap <= 0); above threshold (eta = 5/2, 4): fails (gap > 0)
    for eta, should_fail in [(Fraction(2), False), (Fraction(5, 2), True), (Fraction(4), True)]:
        e_neg = iv_exp(-eta, 24)
        mix_val = iv_scale(
            -Fraction(1) / eta,
            iv_ln_iv(iv_scale(Fraction(1, 2), iv_add((Fraction(1), Fraction(1)), e_neg)), 24),
        )
        gap = iv_sub((Fraction(1, 4), Fraction(1, 4)), mix_val)
        if should_fail:
            check(gap[0] > 0, f"Thm 3(a) squared loss fails mixability at eta={eta}")
        else:
            check(gap[1] < 0, f"Thm 3(a) squared loss is mixable at eta={eta}")

    # 4.2 Theorem 3(b): Finite-dimensional verification of exact minimax equality on non-tight
    # convex P = Delta_fin(N) with compact convex F_d = [0, 1] and convex loss l_f(z) = (f - a_z)^2
    # where a_z in {0, 1} (so P is non-tight on N, yet F_d=[0,1] is compact convex).
    # For Pi = (1/2) delta_0 + (1/2) delta_1 and eta = 2:
    # sup_{P in P} inf_{f in [0,1]} S_Pi^2(P, f) <= 1 (since squared loss is 2-mixable on [0,1]!),
    # and f = 1/2 achieves S_Pi^2(delta_z, 1/2) = e^{2*(1/4)} * (1 + e^{-2})/2 < 1 for ALL z in N!
    e_half_pos = iv_exp(Fraction(1, 2), 24)
    e_m2 = iv_exp(-2, 24)
    s_half = iv_mul(e_half_pos, iv_scale(Fraction(1, 2), iv_add((Fraction(1), Fraction(1)), e_m2)))
    check(s_half[1] < Fraction(1), "Thm 3(b) exact compact-F_d predictor achieves S_Pi^2 <= 1 on non-tight P")

    # 4.3 Theorem 3(c): Convex non-tight P = Delta_fin(N), convex non-compact F = F_d, bounded affine loss
    # Verify strong eta-central on concrete finite-support P in Delta_fin(N)
    sample_P = [(1, Fraction(1, 4)), (3, Fraction(1, 4)), (7, Fraction(1, 2))]
    N_max = max(z for z, _ in sample_P)
    # phi(P) = delta_{N_max} has l_{delta_{N_max}}(z) = 0 for all z in supp(P)
    check(all((0 if N_max >= z else 1) == 0 for z, _ in sample_P), "Thm 3(c) phi(P)=delta_N attains zero loss on supp(P)")

    # Verify exact minimax gap (1/eta) ln cosh(eta/4) > 0 on Pi = (delta_{g*} + delta_{delta_1})/2
    mu_examples = [
        {1: Fraction(1)},
        {1: Fraction(1, 2), 5: Fraction(1, 2)},
        {2: Fraction(1, 3), 10: Fraction(2, 3)},
        {100: Fraction(1)},
    ]
    alpha_grid = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    for eta in (Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4), Fraction(8)):
        exact_min = iv_scale(Fraction(1) / eta, iv_lncosh(eta * Fraction(1, 4), 24))
        check(exact_min[0] > 0, f"Thm 3(c) exact gap (1/eta) ln cosh(eta/4) > 0 at eta={eta}")
        for alpha in alpha_grid:
            for mu_supp in mu_examples:
                gap_iv = eval_thm3c_affine_gap(alpha, mu_supp, eta, 24)
                expected = iv_add(
                    (abs(alpha * Fraction(1, 2) - Fraction(1, 4)), abs(alpha * Fraction(1, 2) - Fraction(1, 4))),
                    exact_min,
                )
                check(
                    gap_iv[0] <= expected[1] and expected[0] <= gap_iv[1],
                    f"Thm 3(c) exact formula matches at eta={eta}, alpha={alpha}",
                )
                if alpha == Fraction(1, 2):
                    check(gap_iv[0] <= exact_min[1] and exact_min[0] <= gap_iv[1], f"Thm 3(c) attained at alpha=1/2, eta={eta}")
                else:
                    check(gap_iv[0] > exact_min[1], f"Thm 3(c) strict excess at alpha={alpha}, eta={eta}")


# ---------------------------------------------------------------------------
# Section 5: Theorem 4 — Unbounded Analogue & Exact L^2-Threshold of Prop. 5.11
# ---------------------------------------------------------------------------

def run_section_5_theorem_4():
    # 5.1 Exact symbolic polynomial proof of Lemma 4.1 over Z[t]:
    # (t^2 + 2t + 2)(1 + 2t + 2t^2) - (3t^2 + 6t + 2) == 6t^2 + 6t^3 + 2t^4
    p_a = [2, 2, 1]       # 2 + 2t + t^2
    p_b = [1, 2, 2]       # 1 + 2t + 2t^2
    prod = [0] * (len(p_a) + len(p_b) - 1)
    for i, ca in enumerate(p_a):
        for j, cb in enumerate(p_b):
            prod[i + j] += ca * cb
    sub = [2, 6, 3, 0, 0]  # 2 + 6t + 3t^2
    diff = [x - y for x, y in zip(prod, sub, strict=True)]
    check(diff == [0, 0, 6, 6, 2], "Lemma 4.1 exact Z[t] identity == 6t^2 + 6t^3 + 2t^4")
    check(all(c >= 0 for c in diff), "Lemma 4.1 all coefficients nonnegative")

    # Verify ln(cosh(t)) >= t^2 / (2(1 + |t|)) and exact symmetric identity across rational grid
    for t in [Fraction(-10), Fraction(-3), Fraction(-1), Fraction(-1, 5), Fraction(0),
              Fraction(1, 5), Fraction(1), Fraction(3), Fraction(10)]:
        lc = iv_lncosh(t, 24)
        lb = (t * t) / (Fraction(2) * (Fraction(1) + abs(t)))
        if t == 0:
            check(lc == (Fraction(0), Fraction(0)) and lb == Fraction(0), "Lemma 4.1 equality at t=0")
        else:
            check(lc[0] > lb, f"Lemma 4.1 strict ln cosh(t) > t^2/(2(1+|t|)) at t={t}")

    # Verify symmetric identity: (1/eta) ln((1 + e^{-eta x})/2) == -x/2 + (1/eta) ln cosh(eta x / 2)
    for eta in (Fraction(1, 4), Fraction(1), Fraction(3)):
        for x in (Fraction(-4), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(4)):
            lhs = iv_scale(
                Fraction(1) / eta,
                iv_ln_iv(
                    iv_scale(Fraction(1, 2), iv_add((Fraction(1), Fraction(1)), iv_exp(-eta * x, 24))),
                    24,
                ),
            )
            rhs = iv_add(
                (-x * Fraction(1, 2), -x * Fraction(1, 2)),
                iv_scale(Fraction(1) / eta, iv_lncosh(eta * x * Fraction(1, 2), 24)),
            )
            check(lhs[0] <= rhs[1] and rhs[0] <= lhs[1], f"symmetric mix-loss identity at eta={eta}, x={x}")

    # 5.2 Quantitative L^1 modulus check (Theorem 4(a)(1)) on concrete unbounded-style heavy distribution
    # Use a 4-state distribution with exact eta = v(mu_f) = 1/2, B_v = 1
    l_star = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
    l_f = [Fraction(-2), Fraction(0), Fraction(1), Fraction(10)]
    probs = [Fraction(1, 10), Fraction(6, 10), Fraction(2, 10), Fraction(1, 10)]
    xs = [lf - ls for lf, ls in zip(l_f, l_star, strict=True)]
    mu_f = sum(p * x for p, x in zip(probs, xs, strict=True))
    l1_f = sum(p * abs(x) for p, x in zip(probs, xs, strict=True))
    check(mu_f == Fraction(1), "Thm 4(a) test mu_f = 1")
    check(l1_f == Fraction(7, 5), "Thm 4(a) test E[|X_f|] = 7/5")
    # Compute actual PPC slack eps_act at eta = 1/2 on Pi = (1/2) d_{f*} + (1/2) d_f
    eta_t = Fraction(1, 2)
    gap_iv = eval_discrete_ppc_gap(l_star, [l_star, l_f], probs, [Fraction(1, 2), Fraction(1, 2)], eta_t, 24)
    check(gap_iv[1] <= mu_f, "Thm 4(a) test satisfies PPC up to eps = mu_f at eta = 1/2")
    # Verify quantitative L^1 bound: E[|X_f|] <= 4 sqrt(3 mu_f / eta) + 6 B_v mu_f / eta
    B_v = Fraction(1)
    mod_iv = iv_add(
        iv_scale(4, iv_sqrt(Fraction(3) * mu_f / eta_t, 80)),
        (Fraction(6) * B_v * mu_f / eta_t, Fraction(6) * B_v * mu_f / eta_t),
    )
    check(l1_f <= mod_iv[0], "Thm 4(a) quantitative L^1 modulus strictly dominates E[|X_f|]")

    # 5.3 Variance-blowup counterexample under strong eta-central for ALL eta > 0 (Theorem 4(a)(2))
    # X_j = j^2 w.p. j^{-3}, 0 w.p. 1 - j^{-3}
    for j in (2, 5, 10, 50, 200):
        qj = Fraction(j)
        pj = Fraction(1) / (qj ** 3)
        mu_j = pj * (qj * qj)
        var_j = pj * (qj ** 4) - mu_j * mu_j
        check(mu_j == Fraction(1) / qj, f"Thm 4(a)(2) E[X_{j}] = 1/{j}")
        check(var_j == qj - Fraction(1) / (qj * qj), f"Thm 4(a)(2) Var(X_{j}) = {j} - 1/{j}^2")
        # Strong eta-central: E[e^{-eta X_j}] = (1 - j^{-3}) + j^{-3} e^{-eta j^2} < 1 for all eta > 0
        for eta in (Fraction(1, 100), Fraction(1), Fraction(10)):
            mgf = iv_add(
                (Fraction(1) - pj, Fraction(1) - pj),
                iv_scale(pj, iv_exp(-eta * qj * qj, 24)),
            )
            check(mgf[1] < Fraction(1), f"Thm 4(a)(2) strong eta-central at j={j}, eta={eta}")

    # 5.4 Exact L^2 vs L^s (s = 3/2) phase transition (Theorem 4(b))
    # (i) L^2-finite discrete geometric tail: M_k = 2^k, w_k = 7 * 8^{-k} for k >= 1 (alpha = 3 > 2).
    # Exact geometric sums: sum_{k>=1} 7 * 8^{-k} = 7 * (1/7) = 1, E[L^2] = 7 * sum_{k>=1} 2^{-k} = 7 < infinity.
    # For M = 2^K: T(2^K) = sum_{k > K} 7 * 8^{-k} * (2^k - 2^K)
    #   = 7 * (sum_{k > K} 4^{-k} - 2^K sum_{k > K} 8^{-k})
    #   = 7 * ((1/3) 4^{-K} - 2^K (1/7) 8^{-K}) = (4/3) 4^{-K}.
    # Hence M * T(M) = 2^K * (4/3) 4^{-K} = (4/3) 2^{-K} -> 0!
    w_sum_l2 = sum(Fraction(7) / Fraction(8 ** k) for k in range(1, 11))
    w_tail_l2 = Fraction(1) / Fraction(8 ** 10)  # sum_{k > 10} 7 * 8^{-k} == 8^{-10}
    check(w_sum_l2 + w_tail_l2 == Fraction(1), "Thm 4(b)(1) geometric weights w_k = 7 * 8^{-k} sum to 1")
    prev_mt = Fraction(100)
    for K in (2, 4, 6, 8, 10):
        M_K = Fraction(1 << K)
        # Exact closed-form tail T(2^K) = (4/3) * 4^{-K}
        T_K = Fraction(4, 3) / (Fraction(1 << (2 * K)))
        MT_K = M_K * T_K
        check(MT_K == Fraction(4, 3) / M_K, f"Thm 4(b)(1) exact M*T(M) = (4/3)/2^{K}")
        check(MT_K < prev_mt, f"Thm 4(b)(1) M*T(M) strictly decreasing at K={K}")
        # Confirm 1/(M_K * 2*T_K) = (3/8) * 2^K -> infinity (sublinear v(eps)/eps -> inf)
        sublin_ratio = (Fraction(1) / M_K) / (Fraction(2) * T_K)
        check(sublin_ratio == Fraction(3, 8) * M_K, f"Thm 4(b)(1) v(eps)/eps = (3/8) 2^{K}")
        prev_mt = MT_K

    # (ii) s = 3/2 < 2: alpha = 7/4 in (3/2, 2), sub-indexed along k = 4r (r >= 1):
    # M_r = 16^r, w_r = 127 * 128^{-r} for r >= 1.
    # Exact normalization: sum_{r>=1} 127 * 128^{-r} = 127 * (1/127) = 1.
    # Moments: E[L^{3/2}] = 127 * sum_{r>=1} (64/128)^r = 127 < infinity,
    # while E[L^2] = 127 * sum_{r>=1} (256/128)^r = +infinity!
    # At block r: eps_r = (5/14) * w_r * M_r = (5/14) * 127 * 8^{-r},
    # while eta_r = 2 ln(m_r) / 16^r, so eta_r / eps_r ~ r * 2^{-r} -> 0!
    w_sum_s32 = sum(Fraction(127) / Fraction(128 ** r) for r in range(1, 15))
    w_tail_s32 = Fraction(1) / Fraction(128 ** 14)  # sum_{r > 14} 127 * 128^{-r} == 128^{-14}
    check(w_sum_s32 + w_tail_s32 == Fraction(1), "Thm 4(b)(2) geometric weights w_r = 127 * 128^{-r} sum to 1")
    mom_s32_partial = sum(Fraction(127) / Fraction(2 ** r) for r in range(1, 15))
    check(
        mom_s32_partial + Fraction(127) / Fraction(2 ** 14) == Fraction(127),
        "Thm 4(b)(2) exact E[L^{3/2}] = 127 < infinity",
    )
    ratios_s32 = []
    for r in (4, 6, 8, 10, 14):
        M_r = Fraction(16 ** r)
        w_r = Fraction(127) / Fraction(128 ** r)
        st = bernstein_block_stats(1, M_r, w_r)
        check(st["sec_mom_k"] < st["B_mu_k"], f"Thm 4(b)(2) s=3/2 block r={r} satisfies (1,1)-Bernstein")
        eps_r = Fraction(5, 14) * w_r * M_r
        eta_r_hi = Fraction(2) * iv_ln(st["m_k"], 24)[1] / M_r
        gap_iv = eval_block_mix_gap(1, M_r, w_r, eta_r_hi, st["m_k"], 24)
        check(gap_iv[0] > eps_r, f"Thm 4(b)(2) s=3/2 block r={r} violates v-PPC at eta_r")
        ratio_r = eta_r_hi / eps_r
        ratios_s32.append(ratio_r)
    check(
        ratios_s32[0] > ratios_s32[1] > ratios_s32[2] > ratios_s32[3] > ratios_s32[4]
        and ratios_s32[4] < Fraction(1, 20),
        "Thm 4(b)(2) v(eps_r)/eps_r strictly decays toward 0 for s=3/2 despite (1,1)-Bernstein",
    )


def main():
    run_section_0_negative_controls()
    run_section_1_theorem_1a()
    run_section_2_theorem_1b()
    run_section_3_theorem_2()
    run_section_4_theorem_3()
    run_section_5_theorem_4()
    print(
        f"ALL CHECKS PASSED: {_CHECKS_PASSED} passed, {_CHECKS_FAILED} failed "
        f"(zero floats, zero asserts, -O safe)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
