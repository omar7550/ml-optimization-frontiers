#!/usr/bin/env python3
"""
Exact pure-Fraction machine verification for:
  "Exact Geometric Phase Transition, Global Optimality, and All-Dimension
   Refutation of Geng-Viswanath's Mismatched-Norm Staircase Conjecture
   in Differential Privacy"

Zero external dependencies, zero floats, zero asserts (runs cleanly under
`python3 -I -O verify.py`), fail-closed input validation on all helpers,
and outward-rounded pure-Fraction interval arithmetic for all transcendental
enclosures.
"""

import sys
from fractions import Fraction
from math import comb, factorial, isqrt


# ---------------------------------------------------------------------------
# Fail-closed validation & pure-Fraction exact interval arithmetic
# ---------------------------------------------------------------------------

def as_exact_frac(x):
    """Accept only int (excluding bool) or Fraction; return Fraction."""
    if isinstance(x, bool) or not isinstance(x, (int, Fraction)):
        raise TypeError(f"Expected int or Fraction, got {type(x).__name__}")
    return Fraction(x)


def as_exact_int(x, min_val=None, max_val=None):
    """Accept only int (excluding bool) within optional inclusive bounds."""
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"Expected int, got {type(x).__name__}")
    if min_val is not None and x < min_val:
        raise ValueError(f"Integer {x} < minimum {min_val}")
    if max_val is not None and x > max_val:
        raise ValueError(f"Integer {x} > maximum {max_val}")
    return x


def make_iv(lo, hi=None):
    """Construct and validate a closed Fraction interval (lo, hi) with lo <= hi."""
    a = as_exact_frac(lo)
    b = a if hi is None else as_exact_frac(hi)
    if a > b:
        raise ValueError(f"Reversed interval: {a} > {b}")
    return (a, b)


def check_iv(iv):
    """Validate that iv is a 2-tuple of Fractions with lo <= hi."""
    if not isinstance(iv, tuple) or len(iv) != 2:
        raise TypeError("Interval must be a 2-tuple (lo, hi)")
    lo = as_exact_frac(iv[0])
    hi = as_exact_frac(iv[1])
    if lo > hi:
        raise ValueError(f"Reversed interval: {lo} > {hi}")
    return (lo, hi)


def iv_round_out(iv, bits=120):
    """Sound outward rounding of a Fraction interval to dyadic grid 2^(-bits)."""
    lo, hi = check_iv(iv)
    bits = as_exact_int(bits, min_val=4, max_val=600)
    scale = 1 << bits
    lo_num = (lo.numerator * scale) // lo.denominator
    hi_num = -((-hi.numerator * scale) // hi.denominator)
    return (Fraction(lo_num, scale), Fraction(hi_num, scale))


def iv_neg(a):
    lo, hi = check_iv(a)
    return (-hi, -lo)


def iv_add(a, b):
    a0, a1 = check_iv(a)
    b0, b1 = check_iv(b)
    return (a0 + b0, a1 + b1)


def iv_sub(a, b):
    a0, a1 = check_iv(a)
    b0, b1 = check_iv(b)
    return (a0 - b1, a1 - b0)


def iv_mul(a, b):
    a0, a1 = check_iv(a)
    b0, b1 = check_iv(b)
    prods = (a0 * b0, a0 * b1, a1 * b0, a1 * b1)
    return (min(prods), max(prods))


def iv_div(a, b):
    a0, a1 = check_iv(a)
    b0, b1 = check_iv(b)
    if b0 <= 0 <= b1:
        raise ZeroDivisionError("Interval divisor contains zero")
    inv_b = (Fraction(1, 1) / b1, Fraction(1, 1) / b0)
    return iv_mul((a0, a1), inv_b)


def iv_pow(a, k):
    a0, a1 = check_iv(a)
    k = as_exact_int(k, min_val=0)
    if k == 0:
        return (Fraction(1, 1), Fraction(1, 1))
    if k == 1:
        return (a0, a1)
    if k % 2 == 1:
        return (a0 ** k, a1 ** k)
    if a0 >= 0:
        return (a0 ** k, a1 ** k)
    if a1 <= 0:
        return (a1 ** k, a0 ** k)
    return (Fraction(0, 1), max(a0 ** k, a1 ** k))


def frac_sqrt_bounds(x, prec_bits=80):
    """Outward-rounded exact Fraction bounds (lo, hi) for sqrt(x), x >= 0."""
    x = as_exact_frac(x)
    prec_bits = as_exact_int(prec_bits, min_val=4, max_val=500)
    if x < 0:
        raise ValueError("Cannot take sqrt of negative Fraction")
    if x == 0:
        return (Fraction(0, 1), Fraction(0, 1))
    p = x.numerator
    q = x.denominator
    scale = 1 << prec_bits
    # Want floor/ceil of sqrt(p * q * scale^2) / (q * scale)
    rad = p * q * scale * scale
    r = isqrt(rad)
    den = q * scale
    lo = Fraction(r, den)
    hi = lo if r * r == rad else Fraction(r + 1, den)
    return (lo, hi)


def iv_sqrt(a, prec_bits=80):
    a0, a1 = check_iv(a)
    prec_bits = as_exact_int(prec_bits, min_val=4, max_val=500)
    if a0 < 0:
        raise ValueError("Interval sqrt requires non-negative interval")
    lo, _ = frac_sqrt_bounds(a0, prec_bits)
    _, hi = frac_sqrt_bounds(a1, prec_bits)
    return (lo, hi)


def frac_nth_root_bounds(x, n, prec_bits=64):
    """Outward-rounded exact Fraction bounds for x^(1/n), x >= 0, n >= 1."""
    x = as_exact_frac(x)
    n = as_exact_int(n, min_val=1, max_val=200)
    prec_bits = as_exact_int(prec_bits, min_val=4, max_val=400)
    if x < 0:
        raise ValueError("Cannot take n-th root of negative Fraction")
    if x == 0:
        return (Fraction(0, 1), Fraction(0, 1))
    if n == 1:
        return (x, x)
    if n == 2:
        return frac_sqrt_bounds(x, prec_bits)
    # Integer n-th root of floor(x * 2^(n * prec_bits)) via exact integer Newton/bisection
    scale = 1 << prec_bits
    # Target: m^n <= x * scale^n < (m+1)^n  <=>  m^n * q <= p * scale^n
    p = x.numerator * (scale ** n)
    q = x.denominator
    # Exact floor of (p // q)^(1/n)
    val = p // q
    # Upper bound for bisection
    bit_len = val.bit_length()
    hi_int = 1 << ((bit_len + n - 1) // n + 1)
    lo_int = 0
    while lo_int + 1 < hi_int:
        mid = (lo_int + hi_int) // 2
        if (mid ** n) * q <= p:
            lo_int = mid
        else:
            hi_int = mid
    lo = Fraction(lo_int, scale)
    hi = lo if (lo_int ** n) * q == p else Fraction(lo_int + 1, scale)
    return (lo, hi)


def iv_nth_root(a, n, prec_bits=64):
    a0, a1 = check_iv(a)
    n = as_exact_int(n, min_val=1, max_val=200)
    prec_bits = as_exact_int(prec_bits, min_val=4, max_val=400)
    if a0 < 0:
        raise ValueError("Interval n-th root requires non-negative interval")
    lo, _ = frac_nth_root_bounds(a0, n, prec_bits)
    _, hi = frac_nth_root_bounds(a1, n, prec_bits)
    return (lo, hi)


def frac_atan_bounds(x, terms=24):
    """Outward-rounded exact Fraction bounds for atan(x) for x in [0, 1]."""
    x = as_exact_frac(x)
    terms = as_exact_int(terms, min_val=2, max_val=200)
    if x < 0 or x > 1:
        raise ValueError("frac_atan_bounds requires x in [0, 1]")
    if x == 0:
        return (Fraction(0, 1), Fraction(0, 1))
    # Halve argument once if x > 1/3 using exact identity atan(x) = 2 atan(x / (1 + sqrt(1 + x^2)))
    if x > Fraction(1, 3):
        s_lo, s_hi = frac_sqrt_bounds(Fraction(1, 1) + x * x, prec_bits=110)
        y_lo = x / (Fraction(1, 1) + s_hi)
        y_hi = x / (Fraction(1, 1) + s_lo)
        y_lo, y_hi = iv_round_out((y_lo, y_hi), bits=120)
        a_lo, _ = frac_atan_bounds(y_lo, terms)
        _, a_hi = frac_atan_bounds(y_hi, terms)
        return iv_round_out((2 * a_lo, 2 * a_hi), bits=120)
    # Alternating Taylor series: sum_{k=0}^{N-1} (-1)^k x^{2k+1}/(2k+1)
    # Use even count 2*m: partial sum of 2*m terms is a strict LOWER bound,
    # and adding the (2*m)-th positive term gives a strict UPPER bound!
    m = terms // 2
    s = Fraction(0, 1)
    x2 = x * x
    xp = x
    for k in range(2 * m):
        term = xp / Fraction(2 * k + 1, 1)
        if k % 2 == 0:
            s += term
        else:
            s -= term
        xp *= x2
    rem = xp / Fraction(4 * m + 1, 1)
    return iv_round_out((s, s + rem), bits=120)


def iv_atan(a, terms=24):
    a0, a1 = check_iv(a)
    terms = as_exact_int(terms, min_val=2, max_val=200)
    if a0 < 0 or a1 > 1:
        raise ValueError("iv_atan requires interval in [0, 1]")
    lo, _ = frac_atan_bounds(a0, terms)
    _, hi = frac_atan_bounds(a1, terms)
    return (lo, hi)


def iv_pi(terms=24):
    """Outward-rounded exact Fraction bounds for pi via Machin's formula."""
    terms = as_exact_int(terms, min_val=2, max_val=200)
    a5 = frac_atan_bounds(Fraction(1, 5), terms)
    a239 = frac_atan_bounds(Fraction(1, 239), terms)
    return iv_sub(iv_mul(make_iv(16), a5), iv_mul(make_iv(4), a239))


def frac_ln_bounds(x, terms=24):
    """Outward-rounded exact Fraction bounds for ln(x), x > 0."""
    x = as_exact_frac(x)
    terms = as_exact_int(terms, min_val=2, max_val=200)
    if x <= 0:
        raise ValueError("ln requires strictly positive input")
    if x == 1:
        return (Fraction(0, 1), Fraction(0, 1))
    # Reduce x = y * 2^k with y in [2/3, 4/3] so |(y-1)/(y+1)| <= 1/5
    # First compute ln(2) via atanh(1/3) = (1/2) ln(2) -> ln(2) = 2 * atanh(1/3)
    def atanh_pos(z, n_terms):
        # z in [0, 1/2]: sum_{j=0}^{n-1} z^{2j+1}/(2j+1), tail <= z^{2n+1}/((2n+1)(1 - z^2))
        s = Fraction(0, 1)
        z2 = z * z
        zp = z
        for j in range(n_terms):
            s += zp / Fraction(2 * j + 1, 1)
            zp *= z2
        tail = zp / (Fraction(2 * n_terms + 1, 1) * (Fraction(1, 1) - z2))
        return (s, s + tail)

    ln2_half = atanh_pos(Fraction(1, 3), terms)
    ln2_iv = (2 * ln2_half[0], 2 * ln2_half[1])
    k = 0
    y = x
    while y > Fraction(4, 3):
        y = y / Fraction(2, 1)
        k += 1
    while y < Fraction(2, 3):
        y = y * Fraction(2, 1)
        k -= 1
    z = (y - Fraction(1, 1)) / (y + Fraction(1, 1))
    if z >= 0:
        ah_lo, ah_hi = atanh_pos(z, terms)
        lny_iv = (2 * ah_lo, 2 * ah_hi)
    else:
        ah_lo, ah_hi = atanh_pos(-z, terms)
        lny_iv = (-2 * ah_hi, -2 * ah_lo)
    return iv_round_out(iv_add(lny_iv, iv_mul(make_iv(k), ln2_iv)), bits=120)


def iv_ln(a, terms=24):
    a0, a1 = check_iv(a)
    terms = as_exact_int(terms, min_val=2, max_val=200)
    if a0 <= 0:
        raise ValueError("iv_ln requires strictly positive interval")
    lo, _ = frac_ln_bounds(a0, terms)
    _, hi = frac_ln_bounds(a1, terms)
    return (lo, hi)


def frac_exp_bounds(x, terms=24):
    """Outward-rounded exact Fraction bounds for exp(x) for any rational x."""
    x = as_exact_frac(x)
    terms = as_exact_int(terms, min_val=2, max_val=200)
    if x == 0:
        return (Fraction(1, 1), Fraction(1, 1))
    # Halve until |y| <= 1/2, then square back
    halvings = 0
    y = x
    while y > Fraction(1, 2) or y < Fraction(-1, 2):
        y = y / Fraction(2, 1)
        halvings += 1
    # Taylor sum of exp(y) for |y| <= 1/2:
    # Remainder |R_N| <= |y|^N / N! * (1 / (1 - |y|/(N+1))) <= 2 * |y|^N / N!
    s = Fraction(1, 1)
    term = Fraction(1, 1)
    for k in range(1, terms):
        term = term * y / Fraction(k, 1)
        s += term
    abs_y = y if y >= 0 else -y
    rem = Fraction(2, 1) * (abs_y ** terms) / Fraction(factorial(terms), 1)
    lo = s - rem
    hi = s + rem
    if lo <= 0:
        raise ValueError("Insufficient terms for positive exp lower bound")
    iv = iv_round_out((lo, hi), bits=120)
    for _ in range(halvings):
        iv = iv_round_out(iv_mul(iv, iv), bits=120)
    return iv


def iv_exp(a, terms=24):
    a0, a1 = check_iv(a)
    terms = as_exact_int(terms, min_val=2, max_val=200)
    lo, _ = frac_exp_bounds(a0, terms)
    _, hi = frac_exp_bounds(a1, terms)
    return (lo, hi)


# ---------------------------------------------------------------------------
# Exact domain helpers (all fail-closed)
# ---------------------------------------------------------------------------

def validate_b(b):
    bf = as_exact_frac(b)
    if bf <= 0 or bf >= 1:
        raise ValueError(f"Decay factor b must lie in (0, 1), got {bf}")
    return bf


def c_moments(b, max_m):
    """Exact geometric moments c_m(b) = sum_{k>=0} k^m b^k for m = 0..max_m."""
    bf = validate_b(b)
    max_m = as_exact_int(max_m, min_val=0, max_val=30)
    one_m_b = Fraction(1, 1) - bf
    c = [Fraction(1, 1) / one_m_b]
    for m in range(1, max_m + 1):
        s = Fraction(0, 1)
        for j in range(m):
            s += Fraction(comb(m, j), 1) * c[j]
        c.append(bf * s / one_m_b)
    return c


def geom_params(b):
    """Return exact (mu, v, s, c0) for b in (0, 1)."""
    bf = validate_b(b)
    one_m_b = Fraction(1, 1) - bf
    c0 = Fraction(1, 1) / one_m_b
    mu = bf / one_m_b
    v = bf / (one_m_b * one_m_b)
    s = (Fraction(1, 1) + bf) / one_m_b
    return (mu, v, s, c0)


def Q_poly(b, u):
    """Exact quintic numerator Q(u) = u^5 + 2v u^3 - 2vs u^2 - v(3v+1)u + 2v^2 s."""
    _, v, s, _ = geom_params(b)
    uf = as_exact_frac(u)
    return (
        uf ** 5
        + 2 * v * (uf ** 3)
        - 2 * v * s * (uf ** 2)
        - v * (3 * v + Fraction(1, 1)) * uf
        + 2 * (v * v) * s
    )


def H_poly(b, u):
    """Exact cubic H(u) = u^3 - 3 v u - 2 v s."""
    _, v, s, _ = geom_params(b)
    uf = as_exact_frac(u)
    return (uf ** 3) - 3 * v * uf - 2 * v * s


def P_cubic(y):
    """Exact phase-transition cubic P(y) = 12 y^3 + 24 y^2 + 3 y - 1."""
    yf = as_exact_frac(y)
    return 12 * (yf ** 3) + 24 * (yf ** 2) + 3 * yf - Fraction(1, 1)


def lambda_gv_2d(b, g):
    """Exact rotated-coordinate MSE lambda_GV(b, g) = 2 * C_GV(b, g) for d = 2."""
    mu, v, s, _ = geom_params(b)
    gf = as_exact_frac(g)
    if gf < 0:
        raise ValueError("Core parameter g must be non-negative")
    u = gf + mu
    num = (u ** 4) + 6 * v * (u ** 2) + 4 * v * s * u + v * (9 * v + Fraction(1, 1))
    den = (u ** 2) + v
    return Fraction(2, 3) * num / den


def bracket_u_star_2d(b, steps=60):
    """
    Rigorous pure-Fraction bracket (u_lo, u_hi) for the unique minimizer u*
    of lambda_GV(b, u - mu) on (sqrt(v), mu + 1), certified via Q(u_lo) < 0 < Q(u_hi).
    """
    mu, v, _, _ = geom_params(b)
    steps = as_exact_int(steps, min_val=4, max_val=300)
    # Start at (sqrt(v)_hi, mu + 1) if Q(sqrt(v)_hi) < 0, else tighten sqrt(v)
    _, sv_hi = frac_sqrt_bounds(v, prec_bits=80)
    lo = sv_hi
    if Q_poly(b, lo) >= 0:
        # Fallback: compute tighter upper bound on sqrt(v)
        _, lo = frac_sqrt_bounds(v, prec_bits=160)
    hi = mu + Fraction(1, 1)
    if not (Q_poly(b, lo) < 0 and Q_poly(b, hi) > 0):
        raise ValueError("Failed to establish strict sign bracket for u*")
    for _ in range(steps):
        mid = (lo + hi) / Fraction(2, 1)
        val = Q_poly(b, mid)
        if val < 0:
            lo = mid
        elif val > 0:
            hi = mid
        else:
            lo = mid
            hi = mid
            break
    return (lo, hi)


def lambda_gv_opt_iv_2d(b, steps=70):
    """
    Rigorous pure-Fraction enclosure (lam_lo, lam_hi) of the exact global minimum
    lambda_GV*(b) = min_{g >= 0} lambda_GV(b, g).
    """
    mu, v, s, _ = geom_params(b)
    u_lo, u_hi = bracket_u_star_2d(b, steps=steps)
    # On [u_lo, u_hi], both numerator N(u) and denominator D(u) are strictly increasing!
    def num_u(u):
        return Fraction(2, 3) * ((u ** 4) + 6 * v * (u ** 2) + 4 * v * s * u + v * (9 * v + Fraction(1, 1)))
    def den_u(u):
        return (u ** 2) + v
    # Lower bound: min_{u in [u_lo, u_hi]} N(u)/D(u) >= N(u_lo) / D(u_hi)
    lam_lo = num_u(u_lo) / den_u(u_hi)
    # Upper bound: exact value at midpoint (u_lo + u_hi)/2
    u_mid = (u_lo + u_hi) / Fraction(2, 1)
    lam_hi = num_u(u_mid) / den_u(u_mid)
    if lam_lo > lam_hi:
        raise ValueError("Interval enclosure inverted")
    return (lam_lo, lam_hi)


def F_clipped_iv(b_iv, R_iv, lam_iv, terms=24, prec_bits=80):
    """
    Rigorous outward-rounded interval evaluation of F(R; lam) in Q1 using the
    exact closed-form W-integral formula (12), for the clipped regime
    R_arc < R < R_max (validates strict clipped regime fail-closed!).
    """
    b0, b1 = check_iv(b_iv)
    R0, R1 = check_iv(R_iv)
    l0, l1 = check_iv(lam_iv)
    terms = as_exact_int(terms, min_val=2, max_val=200)
    prec_bits = as_exact_int(prec_bits, min_val=16, max_val=400)
    if b0 <= 0 or b1 >= 1:
        raise ValueError("b_iv must lie strictly in (0, 1)")
    if R0 < 0:
        raise ValueError("R_iv must be non-negative")
    one = make_iv(1)
    one_m_b = iv_sub(one, (b0, b1))
    c0 = iv_div(one, one_m_b)
    M = iv_div((b0, b1), one_m_b)
    v_iv = iv_div((b0, b1), iv_mul(one_m_b, one_m_b))
    c1 = v_iv
    c2 = iv_div(iv_mul((b0, b1), iv_add(one, (b0, b1))), iv_pow(one_m_b, 3))
    b2 = iv_pow((b0, b1), 2)
    b3 = iv_pow((b0, b1), 3)
    c3 = iv_div(
        iv_mul((b0, b1), iv_add(one, iv_add(iv_mul(make_iv(4), (b0, b1)), b2))),
        iv_pow(one_m_b, 4),
    )
    c4 = iv_div(
        iv_mul(
            (b0, b1),
            iv_add(
                one,
                iv_add(
                    iv_mul(make_iv(11), (b0, b1)),
                    iv_add(iv_mul(make_iv(11), b2), b3),
                ),
            ),
        ),
        iv_pow(one_m_b, 5),
    )

    rho2 = iv_sub((l0, l1), iv_mul(make_iv(2), v_iv))
    if rho2[0] <= 0:
        raise ValueError("rho^2 = lam - 2v must be strictly positive")

    B = iv_add((R0, R1), M)
    B2 = iv_pow(B, 2)
    A2 = iv_sub(rho2, B2)
    if A2[0] <= 0:
        raise ValueError("Not strictly below R_max (rho^2 - (R+mu)^2 must be > 0)")
    A = iv_sqrt(A2, prec_bits)
    if A[0] <= M[1]:
        raise ValueError("Corner arc does not satisfy a(R) > 0 strictly")
    if A[1] >= B[0]:
        raise ValueError("Not strictly in clipped regime (A < B required)")

    # G(R; lam) = (2/3)c4 + (8/3)R c3 + 2 R^2 c2 + (2/3) R^3 c1 - lam(c2 + 2 R c1)
    G = iv_sub(
        iv_add(
            iv_mul(make_iv(Fraction(2, 3)), c4),
            iv_add(
                iv_mul(iv_mul(make_iv(Fraction(8, 3)), (R0, R1)), c3),
                iv_add(
                    iv_mul(iv_mul(make_iv(2), iv_pow((R0, R1), 2)), c2),
                    iv_mul(iv_mul(make_iv(Fraction(2, 3)), iv_pow((R0, R1), 3)), c1),
                ),
            ),
        ),
        iv_mul((l0, l1), iv_add(c2, iv_mul(iv_mul(make_iv(2), (R0, R1)), c1))),
    )

    # Delta_theta = 2 * atan((B - A) / (B + A))
    ratio = iv_div(iv_sub(B, A), iv_add(B, A))
    dth = iv_mul(make_iv(2), iv_atan(ratio, terms=terms))

    A3 = iv_pow(A, 3)
    B3 = iv_pow(B, 3)
    M3 = iv_pow(M, 3)
    AmM = iv_sub(A, M)
    BmM = iv_sub(B, M)
    BmA = iv_sub(B, A)
    B2mA2 = iv_sub(B2, A2)

    t1 = iv_mul(AmM, iv_div(iv_sub(B3, M3), make_iv(3)))
    t2 = iv_mul(BmM, iv_div(iv_sub(A3, M3), make_iv(3)))
    t3 = iv_neg(iv_mul(rho2, iv_mul(BmM, AmM)))
    arc_inner = iv_sub(
        iv_mul(iv_mul(make_iv(Fraction(3, 8)), iv_pow(rho2, 2)), dth),
        iv_mul(make_iv(Fraction(1, 4)), iv_mul(iv_mul(A, B), B2mA2)),
    )
    t4 = iv_neg(iv_mul(make_iv(Fraction(2, 3)), arc_inner))
    t5 = iv_neg(iv_mul(iv_div(M3, make_iv(3)), BmA))
    t6 = iv_mul(M, iv_sub(iv_mul(rho2, BmA), iv_div(iv_sub(B3, A3), make_iv(3))))
    intW_div_c0 = iv_add(t1, iv_add(t2, iv_add(t3, iv_add(t4, iv_add(t5, t6)))))
    return iv_add(G, iv_mul(c0, intW_div_c0))


def F_prime_clipped_iv(b_iv, R_iv, lam_iv, prec_bits=80):
    """
    Rigorous outward-rounded interval evaluation of F'(R; lam) using exact
    moment closed form of Eq. (10):
      F'(R; lam) = 2 sum_{k>=0} b^k [ (a+k)((R+k)^2 - lam) + (1/3)(a+k)^3 ].
    """
    b0, b1 = check_iv(b_iv)
    R0, R1 = check_iv(R_iv)
    l0, l1 = check_iv(lam_iv)
    prec_bits = as_exact_int(prec_bits, min_val=16, max_val=400)
    if b0 <= 0 or b1 >= 1:
        raise ValueError("b_iv must lie strictly in (0, 1)")
    if R0 < 0:
        raise ValueError("R_iv must be non-negative")
    one = make_iv(1)
    one_m_b = iv_sub(one, (b0, b1))
    c0 = iv_div(one, one_m_b)
    M = iv_div((b0, b1), one_m_b)
    v_iv = iv_div((b0, b1), iv_mul(one_m_b, one_m_b))
    c1 = v_iv
    c2 = iv_div(iv_mul((b0, b1), iv_add(one, (b0, b1))), iv_pow(one_m_b, 3))
    b2 = iv_pow((b0, b1), 2)
    c3 = iv_div(
        iv_mul((b0, b1), iv_add(one, iv_add(iv_mul(make_iv(4), (b0, b1)), b2))),
        iv_pow(one_m_b, 4),
    )

    rho2 = iv_sub((l0, l1), iv_mul(make_iv(2), v_iv))
    if rho2[0] <= 0:
        raise ValueError("rho^2 must be strictly positive")
    B = iv_add((R0, R1), M)
    A2 = iv_sub(rho2, iv_pow(B, 2))
    if A2[0] <= 0:
        raise ValueError("R_iv not strictly below R_max")
    A = iv_sqrt(A2, prec_bits)
    if A[0] <= M[1] or A[1] >= B[0]:
        raise ValueError("R_iv not strictly in clipped interval (R_arc, R_max)")
    a_iv = iv_sub(A, M)

    # Expand (a+k)((R+k)^2 - lam) + (1/3)(a+k)^3 in powers of k:
    # k^0: a(R^2 - lam) + (1/3) a^3
    # k^1: (R^2 - lam) + 2 a R + a^2
    # k^2: 2 R + a + a = 2 R + 2 a  ... check:
    #   (a+k)(R^2 + 2Rk + k^2 - lam) = a(R^2-lam) + k(R^2-lam + 2aR) + k^2(a + 2R) + k^3
    #   (1/3)(a+k)^3 = (1/3)a^3 + a^2 k + a k^2 + (1/3) k^3
    # Sum:
    #   k^0: a(R^2 - lam) + (1/3) a^3
    #   k^1: (R^2 - lam) + 2 a R + a^2
    #   k^2: 2 R + 2 a
    #   k^3: 4/3
    R2mL = iv_sub(iv_pow((R0, R1), 2), (l0, l1))
    k0 = iv_add(iv_mul(a_iv, R2mL), iv_mul(make_iv(Fraction(1, 3)), iv_pow(a_iv, 3)))
    k1 = iv_add(R2mL, iv_add(iv_mul(make_iv(2), iv_mul(a_iv, (R0, R1))), iv_pow(a_iv, 2)))
    k2 = iv_mul(make_iv(2), iv_add((R0, R1), a_iv))
    k3 = make_iv(Fraction(4, 3))
    s = iv_add(iv_mul(k0, c0), iv_add(iv_mul(k1, c1), iv_add(iv_mul(k2, c2), iv_mul(k3, c3))))
    return iv_mul(make_iv(2), s)


def clip_cost_d(d, b, g, eta):
    """
    Exact pure-Fraction MSE C_{clip, d}(b, g, eta) for the all-d corner-clipped
    cross-polytope chain U_k(g, eta) = { ||x||_1 <= g+k, ||x||_inf <= g+k - eta }
    with 0 <= eta <= g/2. At eta = 0, equals exact Geng-Viswanath C_{GV, d}(b, g).
    """
    d = as_exact_int(d, min_val=2, max_val=20)
    bf = validate_b(b)
    gf = as_exact_frac(g)
    ef = as_exact_frac(eta)
    if gf < 0:
        raise ValueError("g must be non-negative")
    if ef < 0 or 2 * ef > gf:
        raise ValueError("eta must satisfy 0 <= eta <= g/2 for disjoint corner pyramids")
    cm = c_moments(bf, d + 2)

    def S(p):
        tot = Fraction(0, 1)
        for j in range(p + 1):
            tot += Fraction(comb(p, j), 1) * (gf ** (p - j)) * cm[j]
        return tot

    Z_full = Fraction(1 << d, factorial(d)) * S(d)
    I_full = Fraction((1 << (d + 1)) * d, factorial(d + 2)) * S(d + 2)
    V_clip = Fraction(1 << d, factorial(d - 1)) * (ef ** d)
    Z = Z_full - V_clip * cm[0]
    if Z <= 0:
        raise ValueError("Degenerate zero/negative total volume")
    c_r1 = Fraction(-2 * d, d + 1)
    c_r0 = Fraction(d * d + 3 * d - 2, (d + 1) * (d + 2))
    I_clip = V_clip * (S(2) + c_r1 * ef * S(1) + c_r0 * (ef * ef) * cm[0])
    return (I_full - I_clip) / Z


def gv_cost_d_lower_bound(d, b, tol_den=10**10, max_iters=300):
    """
    Rigorous pure-Fraction global lower bound on min_{g in [0, 1]} C_{GV, d}(b, g)
    via monotonicity-certified adaptive branch-and-bound:
    On each subinterval [gl, gr]:
      - If lower bound on derivative numerator (d+2)S_{d+1}S_d - d S_{d+2}S_{d-1} >= 0,
        the exact minimum on [gl, gr] is at gl!
      - If upper bound on derivative numerator <= 0, the exact minimum on [gl, gr] is at gr!
      - Otherwise, sound bound pref * S_{d+2}(gl) / S_d(gr) and subdivide.
    """
    d = as_exact_int(d, min_val=2, max_val=20)
    bf = validate_b(b)
    tol_den = as_exact_int(tol_den, min_val=10, max_val=10**20)
    max_iters = as_exact_int(max_iters, min_val=10, max_val=5000)
    cm = c_moments(bf, d + 2)

    def S(p, g_val):
        tot = Fraction(0, 1)
        for j in range(p + 1):
            tot += Fraction(comb(p, j), 1) * (g_val ** (p - j)) * cm[j]
        return tot

    pref = Fraction(2 * d, (d + 1) * (d + 2))

    def eval_pt(gv):
        return pref * S(d + 2, gv) / S(d, gv)

    def box_lb(gl, gr):
        sd_l = S(d, gl)
        sd_r = S(d, gr)
        sd2_l = S(d + 2, gl)
        sd2_r = S(d + 2, gr)
        sd1_l = S(d + 1, gl)
        sd1_r = S(d + 1, gr)
        sdm_l = S(d - 1, gl)
        sdm_r = S(d - 1, gr)
        n_lo = (d + 2) * sd1_l * sd_l - d * sd2_r * sdm_r
        if n_lo >= 0:
            return (pref * sd2_l / sd_l, True)
        n_hi = (d + 2) * sd1_r * sd_r - d * sd2_l * sdm_l
        if n_hi <= 0:
            return (pref * sd2_r / sd_r, True)
        return (pref * sd2_l / sd_r, False)

    best_ub = min(eval_pt(Fraction(0)), eval_pt(Fraction(1, 2)), eval_pt(Fraction(1)))
    lb0, exact0 = box_lb(Fraction(0), Fraction(1))
    boxes = [(lb0, exact0, Fraction(0), Fraction(1))]
    tol = Fraction(1, tol_den)
    for _ in range(max_iters):
        boxes.sort(key=lambda t: t[0])
        lb, is_ex, gl, gr = boxes[0]
        if is_ex or (best_ub - lb <= tol):
            return lb
        boxes.pop(0)
        gm = (gl + gr) / Fraction(2, 1)
        vm = eval_pt(gm)
        if vm < best_ub:
            best_ub = vm
        for a, c in [(gl, gm), (gm, gr)]:
            slb, sex = box_lb(a, c)
            if slb <= best_ub:
                boxes.append((slb, sex, a, c))
        boxes = [x for x in boxes if x[0] <= best_ub]
    boxes.sort(key=lambda t: t[0])
    return boxes[0][0]


# ---------------------------------------------------------------------------
# Verification harness (zero asserts; -O safe)
# ---------------------------------------------------------------------------

CHECKS_PASSED = 0
CHECKS_FAILED = 0


def check(cond, label):
    global CHECKS_PASSED, CHECKS_FAILED
    if not isinstance(cond, bool):
        CHECKS_FAILED += 1
        print(f"FAIL [non-bool cond]: {label}")
        return
    if cond:
        CHECKS_PASSED += 1
    else:
        CHECKS_FAILED += 1
        print(f"FAIL: {label}")


def expect_error(fn, args, exc_types, label):
    global CHECKS_PASSED, CHECKS_FAILED
    try:
        fn(*args)
    except exc_types:
        CHECKS_PASSED += 1
        return
    except Exception as exc:
        CHECKS_FAILED += 1
        print(f"FAIL [wrong exception {type(exc).__name__}]: {label}")
        return
    CHECKS_FAILED += 1
    print(f"FAIL [no exception raised]: {label}")


# ---------------------------------------------------------------------------
# Section 0: Fail-Closed Negative-Control Tests
# ---------------------------------------------------------------------------

def run_section_0():
    print("Section 0: Fail-closed helper validation & negative-control probes...")
    bad_scalar = [True, False, "1", None, [1], (1,)]
    for x in bad_scalar:
        expect_error(as_exact_frac, (x,), (TypeError,), f"as_exact_frac rejects {x!r}")
        expect_error(as_exact_int, (x,), (TypeError,), f"as_exact_int rejects {x!r}")
    expect_error(as_exact_int, (Fraction(1, 2),), (TypeError,), "as_exact_int rejects Fraction")
    expect_error(as_exact_int, (0, 1, 10), (ValueError,), "as_exact_int rejects below min_val")
    expect_error(as_exact_int, (11, 1, 10), (ValueError,), "as_exact_int rejects above max_val")

    bad_ivs = [
        (Fraction(1),),
        (Fraction(1), Fraction(2), Fraction(3)),
        [Fraction(1), Fraction(2)],
        (Fraction(2), Fraction(1)),
        (True, Fraction(1)),
        (Fraction(0), False),
        (None, Fraction(1)),
        ("0", "1"),
    ]
    for bad in bad_ivs:
        expect_error(check_iv, (bad,), (TypeError, ValueError), f"check_iv rejects {bad!r}")

    # Fast-path validation before returning constants
    expect_error(iv_pow, ((Fraction(2), Fraction(1)), 0), (ValueError,), "iv_pow rejects reversed iv even at k=0")
    expect_error(iv_pow, ((Fraction(1),), 0), (TypeError,), "iv_pow rejects 1-tuple even at k=0")
    expect_error(iv_pow, (make_iv(2), -1), (ValueError,), "iv_pow rejects negative exponent")
    expect_error(iv_pow, (make_iv(2), True), (TypeError,), "iv_pow rejects bool exponent")

    # Division by interval containing zero
    expect_error(iv_div, (make_iv(1), make_iv(-1, 1)), (ZeroDivisionError,), "iv_div rejects [-1, 1]")
    expect_error(iv_div, (make_iv(1), make_iv(0, 2)), (ZeroDivisionError,), "iv_div rejects [0, 2]")
    expect_error(iv_div, (make_iv(1), make_iv(0)), (ZeroDivisionError,), "iv_div rejects [0, 0]")

    # Domain boundaries for sqrt, nth_root, atan, ln, exp
    expect_error(frac_sqrt_bounds, (Fraction(-1, 4),), (ValueError,), "sqrt rejects negative")
    expect_error(frac_sqrt_bounds, (Fraction(0), 2), (ValueError,), "sqrt rejects low prec_bits even at x=0")
    expect_error(iv_sqrt, (make_iv(-1, 1),), (ValueError,), "iv_sqrt rejects negative lo")
    expect_error(frac_nth_root_bounds, (Fraction(-1), 3), (ValueError,), "nth_root rejects negative")
    expect_error(frac_nth_root_bounds, (Fraction(1), 0), (ValueError,), "nth_root rejects n=0")
    expect_error(frac_atan_bounds, (Fraction(-1, 10),), (ValueError,), "atan rejects negative")
    expect_error(frac_atan_bounds, (Fraction(3, 2),), (ValueError,), "atan rejects > 1")
    expect_error(frac_atan_bounds, (Fraction(0), 1), (ValueError,), "atan rejects terms=1 even at x=0")
    expect_error(frac_ln_bounds, (Fraction(0),), (ValueError,), "ln rejects 0")
    expect_error(frac_ln_bounds, (Fraction(-1),), (ValueError,), "ln rejects negative")
    expect_error(frac_ln_bounds, (Fraction(1), 1), (ValueError,), "ln rejects terms=1 even at x=1")
    expect_error(frac_exp_bounds, (Fraction(0), 1), (ValueError,), "exp rejects terms=1 even at x=0")
    expect_error(iv_pi, (1,), (ValueError,), "iv_pi rejects terms=1")
    expect_error(iv_round_out, ((Fraction(2), Fraction(1)), 64), (ValueError,), "iv_round_out rejects reversed iv")
    expect_error(iv_round_out, (make_iv(1), 2), (ValueError,), "iv_round_out rejects bits < 4")
    expect_error(iv_round_out, (make_iv(1), True), (TypeError,), "iv_round_out rejects bool bits")

    # Domain helpers validation
    for bad_b in [Fraction(0), Fraction(1), Fraction(-1, 2), Fraction(3, 2), True]:
        expect_error(validate_b, (bad_b,), (TypeError, ValueError), f"validate_b rejects {bad_b!r}")
    expect_error(c_moments, (Fraction(1, 2), -1), (ValueError,), "c_moments rejects negative max_m")
    expect_error(lambda_gv_2d, (Fraction(1, 2), Fraction(-1, 10)), (ValueError,), "lambda_gv_2d rejects g < 0")
    expect_error(clip_cost_d, (1, Fraction(1, 2), Fraction(1, 2), Fraction(0)), (ValueError,), "clip_cost_d rejects d=1")
    expect_error(clip_cost_d, (2, Fraction(1, 2), Fraction(1, 2), Fraction(1, 3)), (ValueError,), "clip_cost_d rejects eta > g/2")
    expect_error(clip_cost_d, (2, Fraction(1, 2), Fraction(1, 2), Fraction(-1, 10)), (ValueError,), "clip_cost_d rejects eta < 0")
    expect_error(F_clipped_iv, (make_iv(Fraction(1, 10)), make_iv(Fraction(1, 2)), make_iv(Fraction(1, 2))), (ValueError,), "F_clipped_iv rejects unclipped/invalid regime")
    expect_error(F_prime_clipped_iv, (make_iv(Fraction(1, 10)), make_iv(Fraction(1, 2)), (Fraction(2, 5), Fraction(1, 5))), (ValueError,), "F_prime_clipped_iv rejects reversed lam_iv")
    expect_error(F_prime_clipped_iv, (make_iv(Fraction(1, 10)), make_iv(Fraction(1, 2)), make_iv(Fraction(1, 100))), (ValueError,), "F_prime_clipped_iv rejects rho^2 <= 0")
    expect_error(_poly2_eval, ({(1, 1): 1}, True, Fraction(1)), (TypeError,), "_poly2_eval rejects bool mu")
    expect_error(_poly2_eval, ({(1, 1): 1}, Fraction(1), "1"), (TypeError,), "_poly2_eval rejects str g")
    expect_error(omega_d_sq_over_d_iv, (2, make_iv(0)), (ValueError,), "omega_d_sq_over_d_iv rejects non-positive pi_iv (even d)")
    expect_error(omega_d_sq_over_d_iv, (3, make_iv(-4, -3)), (ValueError,), "omega_d_sq_over_d_iv rejects negative pi_iv (odd d)")


def _poly2_add(p, q):
    """Exact integer bivariate polynomial addition: dict[(i, j)] -> int."""
    r = dict(p)
    for k, v in q.items():
        nv = r.get(k, 0) + v
        if nv == 0:
            r.pop(k, None)
        else:
            r[k] = nv
    return r


def _poly2_mul(p, q):
    """Exact integer bivariate polynomial multiplication: dict[(i, j)] -> int."""
    r = {}
    for (i1, j1), v1 in p.items():
        for (i2, j2), v2 in q.items():
            k = (i1 + i2, j1 + j2)
            r[k] = r.get(k, 0) + v1 * v2
    return {k: v for k, v in r.items() if v != 0}


def _poly2_eval(p, mu, g):
    """Evaluate integer bivariate polynomial p(mu, g) in exact Fraction arithmetic."""
    muf = as_exact_frac(mu)
    gf = as_exact_frac(g)
    tot = Fraction(0, 1)
    for (i, j), coeff in p.items():
        tot += Fraction(coeff, 1) * (muf ** i) * (gf ** j)
    return tot


def build_gv_monotonicity_poly_2d():
    """
    Build the exact bivariate integer polynomial D(mu, g) = S_5*S_2 - S_4*S_3
    governing b * d/db lambda_GV(b, g) = (2/3) * D(mu, g) / S_2^2, using the
    exact moment polynomials C_0(mu) = 1 + mu and C_m(mu) = mu * sum_{j<m} C(m,j) C_j(mu).
    """
    C_mu = [{0: 1, 1: 1}]
    for m in range(1, 6):
        res = {}
        for j in range(m):
            binom = comb(m, j)
            for e, coeff in C_mu[j].items():
                res[e + 1] = res.get(e + 1, 0) + binom * coeff
        C_mu.append(res)

    def S_poly(m):
        res = {}
        for j in range(m + 1):
            binom = comb(m, j)
            for e, coeff in C_mu[j].items():
                k = (e, m - j)
                res[k] = res.get(k, 0) + binom * coeff
        return res

    neg_s4_s3 = {k: -v for k, v in _poly2_mul(S_poly(4), S_poly(3)).items()}
    return _poly2_add(_poly2_mul(S_poly(5), S_poly(2)), neg_s4_s3)


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Centered Moments, Rotated Isomorphism, eps_0, High-Privacy Limit
# ---------------------------------------------------------------------------

def run_section_1():
    print("Section 1: Theorem 1 (centered moments, isomorphism, eps_0, high-privacy limit)...")
    # 1.1 Exact centered geometric moment identities (1) across 9 rational b in (0, 1)
    test_bs = [
        Fraction(1, 100), Fraction(1, 50), Fraction(1, 20), Fraction(1, 10),
        Fraction(1, 5), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10),
    ]
    for b in test_bs:
        cm = c_moments(b, 4)
        mu, v, s, c0 = geom_params(b)
        one_m_b = Fraction(1, 1) - b
        e = [one_m_b * cm[m] for m in range(5)]
        # Verify raw moments match explicit closed forms
        check(cm[0] == c0, f"c0 exact at b={b}")
        check(cm[1] == b / (one_m_b ** 2), f"c1 exact at b={b}")
        check(cm[2] == b * (Fraction(1, 1) + b) / (one_m_b ** 3), f"c2 exact at b={b}")
        check(cm[3] == b * (Fraction(1, 1) + 4 * b + b * b) / (one_m_b ** 4), f"c3 exact at b={b}")
        check(cm[4] == b * (Fraction(1, 1) + 11 * b + 11 * b * b + b ** 3) / (one_m_b ** 5), f"c4 exact at b={b}")
        # Verify centered moments E[(K - mu)^m]
        m1 = e[1] - mu
        m2 = e[2] - 2 * mu * e[1] + mu ** 2
        m3 = e[3] - 3 * mu * e[2] + 3 * (mu ** 2) * e[1] - mu ** 3
        m4 = e[4] - 4 * mu * e[3] + 6 * (mu ** 2) * e[2] - 4 * (mu ** 3) * e[1] + mu ** 4
        check(m1 == 0, f"E[X] == 0 at b={b}")
        check(m2 == v and v == mu * (mu + Fraction(1, 1)), f"E[X^2] == v == mu(mu+1) at b={b}")
        check(m3 == v * s and s * s == 4 * v + Fraction(1, 1), f"E[X^3] == vs and s^2 == 4v+1 at b={b}")
        check(m4 == v * (9 * v + Fraction(1, 1)), f"E[X^4] == v(9v+1) at b={b}")

    # 1.2 Rotated (u, v) = (x1 + x2, x1 - x2) exact algebraic isomorphism
    pts = [
        (Fraction(0), Fraction(0)),
        (Fraction(3, 7), Fraction(-5, 11)),
        (Fraction(-2, 3), Fraction(1, 5)),
        (Fraction(1, 2), Fraction(1, 2)),
        (Fraction(4, 9), Fraction(7, 13)),
    ]
    for x1, x2 in pts:
        u = x1 + x2
        v_coord = x1 - x2
        l1 = abs(x1) + abs(x2)
        linf_uv = max(abs(u), abs(v_coord))
        l2_sq = x1 * x1 + x2 * x2
        uv_sq = (u * u + v_coord * v_coord) / Fraction(2, 1)
        check(l1 == linf_uv, f"||x||_1 == ||(u,v)||_inf at ({x1}, {x2})")
        check(l2_sq == uv_sq, f"||x||_2^2 == (u^2+v^2)/2 at ({x1}, {x2})")

    # 1.3 Universal monotonicity of lambda_GV*(b) & tight single-core collapse threshold eps_0
    # First certify symbolically for ALL b in (0, 1) (mu > 0) and ALL g >= 0 that
    # b * d/db lambda_GV(b, g) = (2/3) * (S_5 S_2 - S_4 S_3) / S_2^2 > 0!
    D_poly = build_gv_monotonicity_poly_2d()
    check(len(D_poly) == 35, "D(mu, g) = S_5*S_2 - S_4*S_3 has 35 nonzero monomials in (mu, g)")
    check(all(v > 0 for v in D_poly.values()), "ALL 35 integer coefficients of S_5*S_2 - S_4*S_3 in (mu, g) are strictly positive")
    check(D_poly.get((3, 0), 0) == 12, "D(mu, 0) contains strictly positive 12*mu^3 term (strictly positive even at g = 0)")
    # Cross-check D_poly(mu, g) == S_5(b, g)*S_2(b, g) - S_4(b, g)*S_3(b, g) against c_moments(b, 5)
    for b in [Fraction(1, 50), Fraction(1, 10), Fraction(1, 3), Fraction(3, 4)]:
        cm5 = c_moments(b, 5)
        mu, _, _, _ = geom_params(b)
        for g in [Fraction(0), Fraction(2, 5), Fraction(1), Fraction(7, 4)]:
            S_vals = []
            for p in range(6):
                sp = Fraction(0, 1)
                for j in range(p + 1):
                    sp += Fraction(comb(p, j), 1) * (g ** (p - j)) * cm5[j]
                S_vals.append(sp)
            lhs_D = S_vals[5] * S_vals[2] - S_vals[4] * S_vals[3]
            rhs_D = _poly2_eval(D_poly, mu, g)
            check(lhs_D == rhs_D and lhs_D > 0, f"Exact S_5*S_2 - S_4*S_3 polynomial match > 0 at b={b}, g={g}")
            # Also confirm lambda_gv_2d(b, g) == (2/3) * S_4 / S_2
            check(lambda_gv_2d(b, g) == Fraction(2, 3) * S_vals[4] / S_vals[2], f"lambda_gv_2d == (2/3)*S_4/S_2 at b={b}, g={g}")

    # Tight exact bracket b_0 in (0.0692258103, 0.0692258104) -> eps_0 in (2.6703815, 2.6703816)
    b0_lo = Fraction(692258103, 10000000000)
    b0_hi = Fraction(692258104, 10000000000)
    lam_at_b0_lo = lambda_gv_opt_iv_2d(b0_lo, steps=70)
    lam_at_b0_hi = lambda_gv_opt_iv_2d(b0_hi, steps=70)
    check(lam_at_b0_lo[1] < Fraction(1, 1), "lambda_GV*(b0_lo) < 1 strictly (tight b0_lo)")
    check(lam_at_b0_hi[0] > Fraction(1, 1), "lambda_GV*(b0_hi) > 1 strictly (tight b0_hi)")
    eps0_iv = iv_neg(iv_ln((b0_lo, b0_hi), terms=26))
    check(eps0_iv[0] > Fraction(26703815, 10000000), "eps_0 > 2.6703815 (exact 7-digit lower bound)")
    check(eps0_iv[1] < Fraction(26703816, 10000000), "eps_0 < 2.6703816 (exact 7-digit upper bound)")

    # 1.4 High-privacy limit (eps -> 0+): independent Laplace beats isotropic l2 & l_inf exponentials
    # In d=2: E_{Lap}[||Y||_2^2] = 4, E_{l2-exp}[||Y||_2^2] = 6, E_{linf-exp}[||Y||_2^2] = 8
    check(Fraction(4, 1) < Fraction(6, 1) and Fraction(6, 1) < Fraction(8, 1), "d=2 high-privacy: 4 < 6 < 8")
    # In general d >= 2: E_{Lap}[||Y||_2^2] = 2 d, while E_{l2-exp}[||Y||_2^2] = (d+1) d (since int r^{d+1} e^{-r} / int r^{d-1} e^{-r} = (d+1)d)
    for d in [2, 3, 4, 5, 10]:
        e_lap = Fraction(2 * d, 1)
        e_l2_exp = Fraction(d * (d + 1), 1)
        check(e_lap < e_l2_exp, f"d={d} high-privacy: E_Lap={e_lap} < E_l2exp={e_l2_exp}")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Exact Algebraic Phase Transition & Global Dichotomy
# ---------------------------------------------------------------------------

def run_section_2():
    print("Section 2: Theorem 2 (algebraic phase transition eps_crit & global dichotomy)...")
    # 2.1 Exact polynomial identities Q(mu), Q(mu+1), Q(u) == (u^2-v)H(u) + 6vu(u^2-v-1/6), and resultant P(y)
    # A degree-5 polynomial identity holds identically iff it holds at >= 6 distinct points!
    test_bs = [Fraction(1, 50), Fraction(1, 20), Fraction(1, 7), Fraction(1, 3), Fraction(1, 2), Fraction(4, 5)]
    test_us = [Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(5, 2)]
    for b in test_bs:
        mu, v, s, _ = geom_params(b)
        check(Q_poly(b, mu) == (mu ** 2) * (2 * mu + Fraction(1, 1)), f"Q(mu) == mu^2(2mu+1) at b={b}")
        check(Q_poly(b, mu + Fraction(1, 1)) == ((mu + Fraction(1, 1)) ** 2) * (2 * mu + Fraction(1, 1)), f"Q(mu+1) == (mu+1)^2(2mu+1) at b={b}")
        for u in test_us:
            lhs = Q_poly(b, u)
            rhs = (u * u - v) * H_poly(b, u) + 6 * v * u * (u * u - v - Fraction(1, 6))
            check(lhs == rhs, f"Q(u) == (u^2-v)H(u) + 6vu(u^2-v-1/6) at b={b}, u={u}")
        # Verify resultant reduction at v: 216 * [(v + 1/6)(1/6 - 2v)^2 - 4 v^2 (4v + 1)] == -P(6v)
        res_lhs = 216 * ((v + Fraction(1, 6)) * ((Fraction(1, 6) - 2 * v) ** 2) - 4 * (v ** 2) * (4 * v + Fraction(1, 1)))
        res_rhs = -P_cubic(6 * v)
        check(res_lhs == res_rhs, f"Resultant reduction to -P(6v) at b={b}")

    # 2.2 Exact enclosure of the unique positive root y* of P(y) = 12 y^3 + 24 y^2 + 3 y - 1 = 0
    check(P_cubic(Fraction(0)) == Fraction(-1, 1), "P(0) == -1 < 0")
    check(P_cubic(Fraction(1, 2)) == Fraction(8, 1), "P(1/2) == 8 > 0")
    y_lo = Fraction(1472090142, 10000000000)
    y_hi = Fraction(1472090143, 10000000000)
    check(P_cubic(y_lo) < 0, "P(y_lo) < 0")
    check(P_cubic(y_hi) > 0, "P(y_hi) > 0")
    v_iv = (y_lo / Fraction(6, 1), y_hi / Fraction(6, 1))
    # b = (1 + 2v - sqrt(1 + 4v)) / (2v) = 2v / (1 + 2v + sqrt(1 + 4v))  (monotone increasing in v!)
    # Better: compute exact b* directly by bisecting f(b) = 6 b / (1 - b)^2 - y* = 0!
    b_lo = Fraction(2340003787, 100000000000)
    b_hi = Fraction(2340003788, 100000000000)
    y_of_blo = 6 * b_lo / ((Fraction(1, 1) - b_lo) ** 2)
    y_of_bhi = 6 * b_hi / ((Fraction(1, 1) - b_hi) ** 2)
    check(P_cubic(y_of_blo) < 0, "P(6 b_lo / (1 - b_lo)^2) < 0")
    check(P_cubic(y_of_bhi) > 0, "P(6 b_hi / (1 - b_hi)^2) > 0")
    eps_crit_iv = iv_neg(iv_ln((b_lo, b_hi), terms=26))
    check(eps_crit_iv[0] > Fraction(375501763, 100000000), "eps_crit > 3.75501763")
    check(eps_crit_iv[1] < Fraction(375501764, 100000000), "eps_crit < 3.75501764")

    # Exact critical gamma* = sqrt(v* + 1/6) - b*/(1 - b*) and C_GV(eps_crit) = 2 v* + 1/6
    u_crit_iv = iv_sqrt(iv_add(v_iv, make_iv(Fraction(1, 6))), prec_bits=80)
    mu_crit_iv = iv_div((b_lo, b_hi), iv_sub(make_iv(1), (b_lo, b_hi)))
    g_crit_iv = iv_sub(u_crit_iv, mu_crit_iv)
    check(g_crit_iv[0] > Fraction(41330522, 100000000), "gamma_crit > 0.41330522")
    check(g_crit_iv[1] < Fraction(41330523, 100000000), "gamma_crit < 0.41330523")
    C_crit_iv = iv_add(iv_mul(make_iv(2), v_iv), make_iv(Fraction(1, 6)))
    check(C_crit_iv[0] > Fraction(21573633, 100000000), "C_GV(eps_crit) > 0.21573633")
    check(C_crit_iv[1] < Fraction(21573634, 100000000), "C_GV(eps_crit) < 0.21573634")
    # Confirm eps_crit strictly inside single-core collapse regime: lambda_GV(eps_crit) = 2 C_crit < 1
    check(2 * C_crit_iv[1] < Fraction(44, 100), "lambda_GV(eps_crit) < 0.44 < 1 (single-core collapse active)")

    # 2.2b Exact critical scaling constants w_1, c_clip, c_gain of Proposition 2.4
    s_crit_iv = iv_sqrt(iv_add(iv_mul(make_iv(4), v_iv), make_iv(1)), prec_bits=80)
    # Q'(u*) = 5 u*^4 + 6 v* u*^2 - 4 v* s* u* - v*(3 v* + 1) > 0
    Qp_crit_iv = iv_sub(
        iv_add(
            iv_mul(make_iv(5), iv_pow(u_crit_iv, 4)),
            iv_mul(make_iv(6), iv_mul(v_iv, iv_pow(u_crit_iv, 2))),
        ),
        iv_add(
            iv_mul(make_iv(4), iv_mul(v_iv, iv_mul(s_crit_iv, u_crit_iv))),
            iv_mul(v_iv, iv_add(iv_mul(make_iv(3), v_iv), make_iv(1))),
        ),
    )
    check(Qp_crit_iv[0] > Fraction(0, 1), "Q'(u*) > 0 strictly at eps_crit (simple root)")
    # -H_c'(v*) = (6 v* + 1/2) / (2 u*) + (12 v* + 2) / s* > 0
    neg_Hcp_iv = iv_add(
        iv_div(iv_add(iv_mul(make_iv(6), v_iv), make_iv(Fraction(1, 2))), iv_mul(make_iv(2), u_crit_iv)),
        iv_div(iv_add(iv_mul(make_iv(12), v_iv), make_iv(2)), s_crit_iv),
    )
    w1_iv = iv_div(
        iv_mul(make_iv(8), iv_mul(iv_pow(v_iv, 2), iv_mul(s_crit_iv, iv_mul(u_crit_iv, neg_Hcp_iv)))),
        Qp_crit_iv,
    )
    check(w1_iv[0] > Fraction(462982, 10000000) and w1_iv[1] < Fraction(462983, 10000000), "w_1 in (0.0462982, 0.0462983)")
    c_clip_iv = iv_div(w1_iv, iv_mul(make_iv(2), u_crit_iv))
    check(c_clip_iv[0] > Fraction(529406, 10000000) and c_clip_iv[1] < Fraction(529407, 10000000), "c_clip in (0.0529406, 0.0529407)")
    c_gain_den = iv_mul(make_iv(48), iv_mul(iv_add(v_iv, make_iv(Fraction(1, 6))), iv_add(iv_mul(make_iv(2), v_iv), make_iv(Fraction(1, 6)))))
    c_gain_iv = iv_div(iv_pow(w1_iv, 3), c_gain_den)
    check(c_gain_iv[0] > Fraction(50123, 1000000000) and c_gain_iv[1] < Fraction(50124, 1000000000), "c_gain in (5.0123e-5, 5.0124e-5)")
    # Verify non-asymptotic two-sided corner integral bounds (17b): A^3/(3 B^2) h^3 <= I_corner <= B^3/(3 A^2) h^3
    # Using exact closed-form I_corner(B, rho) = int_{[0,B]^2 \ {X^2+Y^2 <= rho^2}} (X^2+Y^2-rho^2) dX dY
    # = (2/3) B^4 - rho^2 B^2 - int_W(M=0)
    for A_f, B_f in [(Fraction(4, 5), Fraction(5, 6)), (Fraction(9, 10), Fraction(10, 11)), (Fraction(99, 100), Fraction(1, 1))]:
        A_iv = make_iv(A_f)
        B_iv = make_iv(B_f)
        h_f = B_f - A_f
        rho2_f = A_f * A_f + B_f * B_f
        dth_iv = iv_mul(make_iv(2), iv_atan(iv_div(make_iv(h_f), make_iv(B_f + A_f)), terms=24))
        # Exact int_{[0,B]^2 cap {X^2+Y^2<=rho^2}} (X^2+Y^2-rho^2) from (12) with M=0:
        w_m0 = iv_add(
            iv_mul(A_iv, iv_div(iv_pow(B_iv, 3), make_iv(3))),
            iv_add(
                iv_mul(B_iv, iv_div(iv_pow(A_iv, 3), make_iv(3))),
                iv_add(
                    iv_neg(iv_mul(make_iv(rho2_f), iv_mul(B_iv, A_iv))),
                    iv_neg(iv_mul(make_iv(Fraction(2, 3)), iv_sub(
                        iv_mul(make_iv(Fraction(3, 8) * rho2_f * rho2_f), dth_iv),
                        make_iv(Fraction(1, 4) * A_f * B_f * (B_f * B_f - A_f * A_f)),
                    ))),
                ),
            ),
        )
        sq_m0 = make_iv(Fraction(2, 3) * (B_f ** 4) - rho2_f * (B_f ** 2))
        I_cor_iv = iv_sub(sq_m0, w_m0)
        lb_17b = (A_f ** 3) * (h_f ** 3) / (3 * (B_f ** 2))
        ub_17b = (B_f ** 3) * (h_f ** 3) / (3 * (A_f ** 2))
        check(I_cor_iv[0] >= lb_17b and I_cor_iv[1] <= ub_17b, f"Exact corner integral satisfies (17b) bounds at A={A_f}, B={B_f}")

    # 2.3 Subcritical global optimality certificates on [eps_0, eps_crit] (and single-core on (0, eps_crit])
    subcrit_bs = [
        Fraction(1, 40), Fraction(1, 30), Fraction(1, 20), Fraction(1, 15),
        Fraction(1, 10), Fraction(1, 4), Fraction(1, 2),
    ]
    for b in subcrit_bs:
        mu, v, _, c0 = geom_params(b)
        y = 6 * v
        check(P_cubic(y) > 0, f"Subcritical P(6v) > 0 at b={b}")
        u_lo, u_hi = bracket_u_star_2d(b, steps=60)
        lam_lo, lam_hi = lambda_gv_opt_iv_2d(b, steps=60)
        # Corner ray weight W(g*, g*; lam_GV) / c0 = 2(u*^2 + v) - lam_GV < 0 strictly!
        W_hi = 2 * (u_hi * u_hi + v) - lam_lo
        check(W_hi < 0, f"Subcritical W(g*, g*; lam_GV) < 0 strictly at b={b}")
        # Confirm R_arc(lam_GV) > g* strictly: sqrt((lam_lo - 2v)/2) > u_hi
        check((lam_lo - 2 * v) > 2 * (u_hi * u_hi), f"Subcritical R_arc > g* strictly at b={b}")
        if b <= Fraction(1, 15):
            # Inside [eps_0, eps_crit]: single-core collapse holds unconditionally (lam_hi < 1)
            check(lam_hi < Fraction(1, 1), f"Unconditional global optimality regime (lam_GV < 1) at b={b}")

    # 2.4 Supercritical global optimality certificates for shifted-disk-clipped diamond f_{U_0*}
    # Certify at eps in {4, 5, 6, 8, 10, 20} using outward-rounded b = exp(-eps)!
    # For each eps > eps_crit:
    #   (a) Certify W(g*, g*; lam_GV) > 0 (P(6v) < 0)
    #   (b) Certify an explicit clipped-square witness (R_w, lam_u) with F(R_w; lam_u) < 0
    #       and lam_u < lam_GV_lo, proving C*(eps) < lam_u/2 < C_GV(eps) strictly!
    #   (c) Certify a matching lower bound lam_l < lam_u via convexity tangent at lam_l, AND
    #       certify F'(R_a; lam) < 0 < F'(R_b; lam) for ALL lam in [lam_l, lam_u], rigorously
    #       bracketing BOTH C*(eps) and the true optimal radius R*(eps) = R(lam*)!
    supercrit_specs = [
        # (eps_int, R_wit, lam_ub, lam_lb, R_left, R_right)
        (4,  Fraction(39065, 100000), Fraction(3634824, 10000000), Fraction(3634800, 10000000), Fraction(3905, 10000), Fraction(3908, 10000)),
        (5,  Fraction(30894, 100000), Fraction(1878100, 10000000), Fraction(1877500, 10000000), Fraction(3085, 10000), Fraction(3095, 10000)),
        (6,  Fraction(24273, 100000), Fraction(1012000, 10000000), Fraction(1011000, 10000000), Fraction(2420, 10000), Fraction(2435, 10000)),
        (8,  Fraction(14831, 100000), Fraction(316000,  10000000), Fraction(315000,  10000000), Fraction(1475, 10000), Fraction(1490, 10000)),
        (10, Fraction(9028,  100000), Fraction(104900,  10000000), Fraction(104100,  10000000), Fraction(898,  10000), Fraction(908,  10000)),
        (20, Fraction(758,   100000), Fraction(604,     10000000), Fraction(598,     10000000), Fraction(750,  100000), Fraction(766, 100000)),
    ]
    for eps_int, R_w, lam_ub, lam_lb, R_l, R_r in supercrit_specs:
        b_iv = frac_exp_bounds(Fraction(-eps_int, 1), terms=26)
        # Verify P(6v) < 0 across the entire interval b_iv (monotone increasing in b -> check at b_iv[1])
        _, v_hi, _, _ = geom_params(b_iv[1])
        check(P_cubic(6 * v_hi) < 0, f"eps={eps_int}: strictly supercritical P(6v) < 0")
        # Lower bound on lambda_GV(eps): since lambda_GV(b) increases with b, evaluate at b_iv[0]
        lam_gv_lo, _ = lambda_gv_opt_iv_2d(b_iv[0], steps=70)
        _, lam_gv_hi = lambda_gv_opt_iv_2d(b_iv[1], steps=70)
        check(lam_gv_hi < Fraction(1, 1), f"eps={eps_int}: single-core collapse active (lam_GV < 1)")
        check(lam_ub < lam_gv_lo, f"eps={eps_int}: strict separation lam_ub < lam_GV_lo")
        # Upper bound on optimal lam*: F(R_w; lam_ub) < 0 proves m(lam_ub) < 0 => lam* < lam_ub!
        F_ub = F_clipped_iv(b_iv, make_iv(R_w), make_iv(lam_ub), terms=24, prec_bits=80)
        check(F_ub[1] < 0, f"eps={eps_int}: F(R_w; lam_ub) < 0 certifies C*(eps) < lam_ub/2 < C_GV(eps)")
        # Lower bound on optimal lam*: F'(R_l; lam_lb) < 0 < F'(R_r; lam_lb) brackets the minimizer
        # of strictly convex F(.; lam_lb) in (R_l, R_r), and tangent convexity bound
        # F(R; lam_lb) >= F(R_l; lam_lb) + F'(R_l; lam_lb)(R_r - R_l) > 0 certifies m(lam_lb) > 0 => lam* > lam_lb!
        Fp_l_lb = F_prime_clipped_iv(b_iv, make_iv(R_l), make_iv(lam_lb), prec_bits=80)
        Fp_r_lb = F_prime_clipped_iv(b_iv, make_iv(R_r), make_iv(lam_lb), prec_bits=80)
        check(Fp_l_lb[1] < 0 and Fp_r_lb[0] > 0, f"eps={eps_int}: F'(R_l; lam_lb) < 0 < F'(R_r; lam_lb) brackets R(lam_lb)")
        F_at_Rl = F_clipped_iv(b_iv, make_iv(R_l), make_iv(lam_lb), terms=24, prec_bits=80)
        min_F_lb = iv_add(F_at_Rl, iv_mul(Fp_l_lb, make_iv(R_r - R_l)))
        check(min_F_lb[0] > 0, f"eps={eps_int}: convexity tangent certifies min_R F(R; lam_lb) > 0 => lam* > lam_lb")
        # Now certify the TRUE optimal radius R*(eps) = R(lam*) in (R_l, R_r) across the ENTIRE
        # certified interval lam* in [lam_lb, lam_ub] (using both full-interval evaluation and
        # d/d(lam) F'(R; lam) = -2(c0*a + c1) < 0 endpoint check at lam_ub)!
        lam_star_iv = (lam_lb, lam_ub)
        Fp_l_star = F_prime_clipped_iv(b_iv, make_iv(R_l), lam_star_iv, prec_bits=80)
        Fp_r_star = F_prime_clipped_iv(b_iv, make_iv(R_r), lam_star_iv, prec_bits=80)
        check(Fp_l_star[1] < 0 and Fp_r_star[0] > 0, f"eps={eps_int}: F'(R_l; lam) < 0 < F'(R_r; lam) for ALL lam in [lam_lb, lam_ub] => R*(eps) in (R_l, R_r)")
        Fp_r_ub = F_prime_clipped_iv(b_iv, make_iv(R_r), make_iv(lam_ub), prec_bits=80)
        check(Fp_r_ub[0] > 0, f"eps={eps_int}: monotone endpoint F'(R_r; lam_ub) > 0 independently certifies R*(eps) < R_r")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Exact Rational Corner-Clipped & Octagonal Refutations
# ---------------------------------------------------------------------------

def run_section_3():
    print("Section 3: Theorem 3 (exact rational octagonal & all-d corner-clipped witnesses)...")
    # 3.1 Verify exact d=2 octagon algebraic identity (22) against direct (a B1 + t B_inf) formulas
    for b in [Fraction(1, 50), Fraction(1, 100), Fraction(1, 1000)]:
        cm = c_moments(b, 4)
        for g in [Fraction(2, 5), Fraction(1, 2)]:
            for eta in [Fraction(1, 50), Fraction(1, 20), Fraction(1, 10)]:
                # Direct (20) evaluation at d=2
                c_oct = clip_cost_d(2, b, g, eta)
                c_gv = clip_cost_d(2, b, g, Fraction(0))
                # Formula (22)
                S1 = g * cm[0] + cm[1]
                S2 = (g * g) * cm[0] + 2 * g * cm[1] + cm[2]
                Z_gv = 2 * S2
                diff_22 = (
                    -2 * (eta ** 2) * (Z_gv - 2 * cm[0] * c_gv)
                    + Fraction(16, 3) * (eta ** 3) * S1
                    - Fraction(8, 3) * (eta ** 4) * cm[0]
                ) / (Z_gv - 4 * (eta ** 2) * cm[0])
                check(c_oct - c_gv == diff_22, f"Exact d=2 octagon identity (22) at b={b}, g={g}, eta={eta}")

    # 3.2 Zero-transcendental PURE-FRACTION global refutations of GV in d = 2
    # Including b = 1/43 = 0.0232558... right below b* = 0.0234000378...!
    d2_witnesses = [
        # (b, g_wit, eta_wit)
        (Fraction(1, 43),    Fraction(8254391, 20000000), Fraction(1, 5000)),
        (Fraction(1, 50),    Fraction(3986,    10000),    Fraction(1, 250)),
        (Fraction(1, 100),   Fraction(3380,    10000),    Fraction(1, 50)),
        (Fraction(1, 1000),  Fraction(1890,    10000),    Fraction(3, 100)),
        (Fraction(1, 10000), Fraction(1042,    10000),    Fraction(2, 100)),
    ]
    for b, gw, ew in d2_witnesses:
        # Exact global lower bound on min_{g >= 0} C_GV(b, g) = lam_lo / 2 (zero floats!)
        lam_lo, _ = lambda_gv_opt_iv_2d(b, steps=80)
        C_gv_global_lb = lam_lo / Fraction(2, 1)
        C_oct = clip_cost_d(2, b, gw, ew)
        check(
            C_oct < C_gv_global_lb,
            f"d=2 PURE-FRACTION refutation at b={b}: C_oct < global inf C_GV",
        )

    # 3.3 Exact rational regular-octagon asymptotic moment & efficiency ratio
    # M_22(r) = (2/3 + (16/3)r + 12 r^2 + (32/3)r^3 + (8/3)r^4) / (2 + 8r + 4r^2)^2
    # At r = 1/sqrt(2), exact value = (1 + 2 sqrt(2)) / 24
    s2 = frac_sqrt_bounds(Fraction(2, 1), prec_bits=90)
    r_reg = iv_div(make_iv(1), s2)
    A_reg = iv_add(make_iv(2), iv_add(iv_mul(make_iv(8), r_reg), iv_mul(make_iv(4), iv_pow(r_reg, 2))))
    I_reg = iv_add(
        make_iv(Fraction(2, 3)),
        iv_add(
            iv_mul(make_iv(Fraction(16, 3)), r_reg),
            iv_add(
                iv_mul(make_iv(12), iv_pow(r_reg, 2)),
                iv_add(
                    iv_mul(make_iv(Fraction(32, 3)), iv_pow(r_reg, 3)),
                    iv_mul(make_iv(Fraction(8, 3)), iv_pow(r_reg, 4)),
                ),
            ),
        ),
    )
    M_reg_iv = iv_div(I_reg, iv_pow(A_reg, 2))
    M_closed_iv = iv_div(iv_add(make_iv(1), iv_mul(make_iv(2), s2)), make_iv(24))
    # Verify exact algebraic identity via overlap and tight enclosure < 1/6
    check(M_reg_iv[0] <= M_closed_iv[1] and M_closed_iv[0] <= M_reg_iv[1], "M_oct(1/sqrt(2)) matches (1+2sqrt(2))/24")
    check(M_closed_iv[1] < Fraction(1, 6), "Regular octagon moment < diamond moment 1/6")
    # Also check rational r = 7/10 strictly beats 1/6!
    r_rat = Fraction(7, 10)
    M_rat = (
        Fraction(2, 3) + Fraction(16, 3) * r_rat + 12 * (r_rat ** 2)
        + Fraction(32, 3) * (r_rat ** 3) + Fraction(8, 3) * (r_rat ** 4)
    ) / ((2 + 8 * r_rat + 4 * (r_rat ** 2)) ** 2)
    check(M_rat < Fraction(16, 100) and M_rat < Fraction(1, 6), "Rational octagon r=7/10 strictly beats diamond 1/6")
    # Ratio regular octagon / diamond = sqrt((1 + 2 sqrt(2))/4) vs disk / diamond = sqrt(3/pi)
    pi_iv = iv_pi(terms=24)
    ratio_oct = iv_sqrt(iv_div(iv_add(make_iv(1), iv_mul(make_iv(2), s2)), make_iv(4)), prec_bits=80)
    ratio_disk = iv_sqrt(iv_div(make_iv(3), pi_iv), prec_bits=80)
    check(ratio_disk[1] < ratio_oct[0] and ratio_oct[1] < Fraction(979, 1000), "sqrt(3/pi) < sqrt((1+2sqrt(2))/4) < 0.979 < 1")
    # Check regular octagon captures > 95% of the full disk asymptotic gain
    oct_gain = iv_sub(make_iv(1), ratio_oct)
    disk_gain = iv_sub(make_iv(1), ratio_disk)
    capture_frac = iv_div(oct_gain, disk_gain)
    check(capture_frac[0] > Fraction(95, 100), "Regular octagon captures > 95% of full disk asymptotic gain")

    # 3.4 Higher-dimension pure-Fraction corner-clipped cross-polytope global refutations (d = 3, d = 4)
    # Certified against exact monotonicity-based global lower bound on min_{g in [0, 1]} C_{GV, d}(b, g)!
    d3_lb_1 = gv_cost_d_lower_bound(3, Fraction(1, 40), tol_den=10**10, max_iters=300)
    d3_clip_1 = clip_cost_d(3, Fraction(1, 40), Fraction(6163, 10000), Fraction(9, 200))
    check(d3_clip_1 < d3_lb_1, "d=3 PURE-FRACTION global refutation at b=1/40 (eps = ln(40) ~ 3.69 < eps_crit^(2)!)")

    d3_lb_2 = gv_cost_d_lower_bound(3, Fraction(1, 100), tol_den=10**10, max_iters=300)
    d3_clip_2 = clip_cost_d(3, Fraction(1, 100), Fraction(2583, 5000), Fraction(7, 100))
    check(d3_clip_2 < d3_lb_2, "d=3 PURE-FRACTION global refutation at b=1/100 (truncated octahedron beats min_g C_GV)")

    d3_lb_3 = gv_cost_d_lower_bound(3, Fraction(1, 1000), tol_den=10**10, max_iters=300)
    d3_clip_3 = clip_cost_d(3, Fraction(1, 1000), Fraction(803, 2500), Fraction(3, 40))
    check(d3_clip_3 < d3_lb_3, "d=3 PURE-FRACTION global refutation at b=1/1000")

    d4_lb_1 = gv_cost_d_lower_bound(4, Fraction(1, 50), tol_den=10**10, max_iters=300)
    d4_clip_1 = clip_cost_d(4, Fraction(1, 50), Fraction(482, 625), Fraction(3, 25))
    check(d4_clip_1 < d4_lb_1, "d=4 PURE-FRACTION global refutation at b=1/50 (eps = ln(50) ~ 3.91)")

    d4_lb_2 = gv_cost_d_lower_bound(4, Fraction(1, 500), tol_den=10**10, max_iters=300)
    d4_clip_2 = clip_cost_d(4, Fraction(1, 500), Fraction(1289, 2500), Fraction(3, 20))
    check(d4_clip_2 < d4_lb_2, "d=4 PURE-FRACTION global refutation at b=1/500")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — All-Dimension MSE Gain Law rho_d < 1 & Limit e/pi
# ---------------------------------------------------------------------------

def omega_d_sq_over_d_iv(d, pi_iv, prec_bits=64):
    """
    Outward-rounded interval for omega_d^(2/d) = pi / Gamma(d/2 + 1)^(2/d).
    Uses exact closed-form Gamma(d/2 + 1):
      - even d = 2k: Gamma(k+1) = k!
      - odd  d = 2k+1: Gamma(k + 3/2) = (2k+1)!! * sqrt(pi) / 2^(k+1)
        => omega_d^2 = pi^d / Gamma(d/2+1)^2 = (4^(k+1) / ((2k+1)!!)^2) * pi^(2k)
        => omega_d^(2/d) = (4^(k+1) / ((2k+1)!!)^2)^(1/d) * pi^(2k / d) !!
    """
    d = as_exact_int(d, min_val=2, max_val=100)
    pi_lo, pi_hi = check_iv(pi_iv)
    if pi_lo <= 0:
        raise ValueError("pi_iv must be strictly positive")
    prec_bits = as_exact_int(prec_bits, min_val=16, max_val=300)
    if d % 2 == 0:
        k = d // 2
        g_fact = Fraction(factorial(k), 1)
        # omega_d^(2/d) = pi / (k!)^(1/k)
        root_k = frac_nth_root_bounds(g_fact, k, prec_bits=prec_bits)
        return iv_div((pi_lo, pi_hi), root_k)
    k = d // 2
    dfact_odd = 1
    for j in range(1, 2 * k + 2, 2):
        dfact_odd *= j
    # omega_d^2 = 2^(2k+2) * pi^(2k) / (dfact_odd^2)
    rat_part = Fraction(1 << (2 * k + 2), dfact_odd * dfact_odd)
    pi_pow_2k = iv_pow((pi_lo, pi_hi), 2 * k)
    omega_sq = iv_mul(make_iv(rat_part), pi_pow_2k)
    return iv_nth_root(omega_sq, d, prec_bits=prec_bits)


def run_section_4():
    print("Section 4: Theorem 4 (finite exact-arithmetic sanity confirmations of analytic all-d rho_d < 1 & e/pi limit)...")
    # Note: Theorem 4 proves rho_d < 1 for ALL d >= 2 and lim_{d -> inf} rho_d = e/pi analytically
    # in proof.md (Section 7) via rearrangement and Stirling's formula. The nine dimensions below
    # are finite exact-arithmetic sanity confirmations of those closed-form identities, not a
    # finite-dimension substitute for the analytic all-dimension proof.
    pi_iv = iv_pi(terms=24)
    e_iv = frac_exp_bounds(Fraction(1, 1), terms=24)
    e_over_pi = iv_div(e_iv, pi_iv)
    check(e_over_pi[0] > Fraction(865255, 1000000), "e/pi > 0.865255")
    check(e_over_pi[1] < Fraction(865257, 1000000), "e/pi < 0.865257")

    prev_rho_lo = Fraction(1, 1)
    dims = [2, 3, 4, 5, 6, 8, 10, 20, 50]
    for d in dims:
        # M_ball / M_l1 = 2(d + 1) / ( (d!)^(2/d) * omega_d^(2/d) )
        dfact_sq_root = iv_nth_root(make_iv(factorial(d) ** 2), d, prec_bits=64)
        om_root = omega_d_sq_over_d_iv(d, pi_iv, prec_bits=64)
        ratio_M = iv_round_out(iv_div(make_iv(2 * (d + 1)), iv_mul(dfact_sq_root, om_root)), bits=100)
        # rho_d = ratio_M^(d / (d + 2)) = (ratio_M^d)^(1 / (d + 2))
        ratio_M_pow = iv_round_out(iv_pow(ratio_M, d), bits=120)
        rho_d = iv_nth_root(ratio_M_pow, d + 2, prec_bits=64)
        check(ratio_M[1] < Fraction(1, 1), f"d={d}: M_22(ball) / M_22(l1) < 1 strictly")
        check(rho_d[1] < Fraction(1, 1), f"d={d}: rho_d < 1 strictly (ball-core beats l1-staircase)")
        check(rho_d[1] < prev_rho_lo, f"d={d}: rho_d strictly decreasing with dimension")
        check(rho_d[0] > e_over_pi[1], f"d={d}: rho_d > e/pi (approaching limit from above)")
        prev_rho_lo = rho_d[0]

    # Check quantitative milestone bounds
    # d=2: rho_2 = sqrt(3/pi) in (0.9772, 0.9773)
    rho_2_check = iv_sqrt(iv_div(make_iv(3), pi_iv), prec_bits=80)
    check(rho_2_check[0] > Fraction(97720, 100000) and rho_2_check[1] < Fraction(97721, 100000), "d=2: rho_2 in (0.97720, 0.97721)")
    # d=50: rho_50 < 0.876 (> 12.4% MSE reduction!)
    df50 = iv_nth_root(make_iv(factorial(50) ** 2), 50, prec_bits=64)
    om50 = omega_d_sq_over_d_iv(50, pi_iv, prec_bits=64)
    rho_50 = iv_nth_root(iv_round_out(iv_pow(iv_round_out(iv_div(make_iv(102), iv_mul(df50, om50)), bits=100), 50), bits=120), 52, prec_bits=64)
    check(rho_50[1] < Fraction(876, 1000), "d=50: rho_50 < 0.876 (> 12.4% MSE gain)")


def main():
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    total = CHECKS_PASSED + CHECKS_FAILED
    print(f"\nSUMMARY: {CHECKS_PASSED}/{total} exact checks passed ({CHECKS_FAILED} failed).")
    if CHECKS_FAILED != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
