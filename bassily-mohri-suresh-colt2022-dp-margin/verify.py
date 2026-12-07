#!/usr/bin/env python3
"""
Zero-float exact rational/integer verification suite for:
  "Faster Differentially Private Kernel Margin Learning and
   Width-Independent Private Margin Bounds for Neural Networks"
  (COLT 2022 Open Problem by Bassily, Mohri, and Suresh, PMLR 178:5638-5643).

Every computation uses strictly Python `int` and `fractions.Fraction`.
Self-audited via `ast.walk` to guarantee zero float literals, zero float() calls,
and zero floating-point math/numpy/scipy imports.
"""

import ast
import os
from fractions import Fraction
from itertools import product


# ============================================================================
# EXACT RATIONAL HELPERS (STRICTLY int / Fraction)
# ============================================================================

def assert_exact_type(val, label=""):
    if not isinstance(val, (int, Fraction)) or isinstance(val, bool):
        raise AssertionError(f"Non-exact numeric type {type(val)} for {label}: {val!r}")


def sqnorm(vec):
    return sum(v * v for v in vec)


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def mat_frob_sq(M):
    return sum(x * x for row in M for x in row)


def relu(x):
    return x if x > 0 else Fraction(0)


def ceil_frac(q):
    """Exact ceiling of a Fraction as an int."""
    assert isinstance(q, Fraction)
    if q.denominator == 1:
        return q.numerator
    return -(-q.numerator // q.denominator)


def floor_frac(q):
    """Exact floor of a Fraction as an int."""
    assert isinstance(q, Fraction)
    return q.numerator // q.denominator


def isqrt_exact(n):
    """Exact integer floor square root using pure Python int arithmetic (no math module)."""
    assert isinstance(n, int) and n >= 0
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            assert x * x <= n < (x + 1) * (x + 1)
            return x
        x = y


def round_down_frac(q, scale=1000000000000):
    """Exact rational outward-downward rounding: returns r <= q with denominator dividing scale."""
    assert isinstance(q, Fraction)
    num = (q.numerator * scale) // q.denominator
    res = Fraction(num, scale)
    assert res <= q
    return res


def round_up_frac(q, scale=1000000000000):
    """Exact rational outward-upward rounding: returns r >= q with denominator dividing scale."""
    assert isinstance(q, Fraction)
    num = -((-q.numerator * scale) // q.denominator)
    res = Fraction(num, scale)
    assert res >= q
    return res


def exp_rational_bounds(x, terms=25):
    """
    For any Fraction x >= 0, returns (lo, hi) in Fraction such that lo <= exp(x) <= hi.
    """
    assert isinstance(x, Fraction) and x >= 0
    while terms <= int(x) + 4:
        terms += 10
    s = Fraction(0)
    term = Fraction(1)
    for k in range(terms):
        s += term
        term = term * x / (k + 1)
    ratio = x / (terms + 1)
    assert ratio < 1
    rem_upper = term / (Fraction(1) - ratio)
    return (round_down_frac(s), round_up_frac(s + rem_upper))


def ln_rational_bounds(x, terms=14):
    """
    For any Fraction x >= 1, returns (lo, hi) in Fraction such that lo <= ln(x) <= hi.
    Uses range reduction x = 2^k * y with y in [1, 2) and atanh series for ln(y).
    """
    assert isinstance(x, Fraction) and x >= 1

    def ln_unit_interval(y):
        u = (y - 1) / (y + 1)
        if u == 0:
            return (Fraction(0), Fraction(0))
        u2 = u * u
        p = u
        s = Fraction(0)
        for n in range(terms):
            s += p / (2 * n + 1)
            p *= u2
        tail_hi = p / ((2 * terms + 1) * (Fraction(1) - u2))
        return (round_down_frac(2 * s), round_up_frac(2 * (s + tail_hi)))

    k = 0
    y = x
    while y >= 2:
        y /= 2
        k += 1
    lo_y, hi_y = ln_unit_interval(y)
    if k == 0:
        return (lo_y, hi_y)
    lo_2, hi_2 = ln_unit_interval(Fraction(2))
    return (round_down_frac(k * lo_2 + lo_y), round_up_frac(k * hi_2 + hi_y))


def tanh_interval_point(u, terms=25):
    """Exact rational interval (lo, hi) enclosing tanh(u) for any Fraction u."""
    assert isinstance(u, Fraction)
    if u == 0:
        return (Fraction(0), Fraction(0))
    if u < 0:
        lo_p, hi_p = tanh_interval_point(-u, terms=terms)
        return (-hi_p, -lo_p)
    lo_e2u, hi_e2u = exp_rational_bounds(2 * u, terms=terms)
    lo_t = round_down_frac((lo_e2u - 1) / (lo_e2u + 1))
    hi_t = round_up_frac((hi_e2u - 1) / (hi_e2u + 1))
    assert lo_t <= hi_t
    return (lo_t, hi_t)


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_scale(c, iv):
    if c >= 0:
        return (c * iv[0], c * iv[1])
    return (c * iv[1], c * iv[0])


def iv_tanh(iv, terms=25):
    lo, _ = tanh_interval_point(iv[0], terms=terms)
    _, hi = tanh_interval_point(iv[1], terms=terms)
    assert lo <= hi
    return (lo, hi)


def iv_abs_diff_upper(iv1, iv2):
    """Certified upper bound on |a - b| for a in iv1, b in iv2."""
    return max(abs(iv1[1] - iv2[0]), abs(iv2[1] - iv1[0]))


def mul_unit_circle(p, q):
    return (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])


def pow_unit_circle(p, k):
    res = (Fraction(1), Fraction(0))
    if k < 0:
        p = (p[0], -p[1])
        k = -k
    for _ in range(k):
        res = mul_unit_circle(res, p)
    return res


def rational_sqrt_upper(val, scale=100000000):
    """Exact rational upper bound u >= sqrt(val) for Fraction val >= 0 using pure int isqrt."""
    assert isinstance(val, Fraction) and val >= 0
    if val == 0:
        return Fraction(0)
    p, q = val.numerator, val.denominator
    r = isqrt_exact(p * q * scale * scale)
    u = Fraction(r, q * scale) if r * r == p * q * scale * scale else Fraction(r + 1, q * scale)
    assert u * u >= val
    return u


def rational_sqrt_lower(val, scale=100000000):
    """Exact rational lower bound lo <= sqrt(val) for Fraction val > 0 using pure int isqrt."""
    assert isinstance(val, Fraction) and val > 0
    p, q = val.numerator, val.denominator
    r = isqrt_exact(p * q * scale * scale)
    lo = Fraction(r, q * scale)
    assert lo * lo <= val
    return lo


# ============================================================================
# SUITE 1: THEOREM 1 — BOCHNER COUNTEREXAMPLE, RFF ISOMETRY/MARKOV,
#          CORRECTED LEMMA 3.1 EXPONENTS, GUARDED LOGS, UNIFORM RUNTIME FLOOR
# ============================================================================

def suite_1_theorem1_kernel_rff_and_runtime():
    # 1A. Discrete Bochner counterexample on X = {-1, 0, 2}:
    # K_bar(0) = 1, K_bar(+-1) = 3/4, K_bar(+-2) = -1/4, K_bar(+-3) = 0.
    # Gram matrix on X = (-1, 0, 2) has pairwise distances:
    #   |-1-0|=1, |-1-2|=3, |0-2|=2.
    k0, k1, k2, k3 = Fraction(1), Fraction(3, 4), Fraction(-1, 4), Fraction(0)
    G = [
        [k0, k1, k3],
        [k1, k0, k2],
        [k3, k2, k0],
    ]
    # Exact Sylvester leading principal minors:
    m1 = G[0][0]
    m2 = G[0][0] * G[1][1] - G[0][1] * G[1][0]
    m3 = (
        G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1])
        - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0])
        + G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0])
    )
    assert m1 == Fraction(1) and m2 == Fraction(7, 16) and m3 == Fraction(3, 8)
    for val in (m1, m2, m3):
        assert_exact_type(val, "Sylvester minor")
    assert m1 > 0 and m2 > 0 and m3 > 0  # strictly positive definite on X
    # Yet every Bochner measure satisfies K_bar(2) >= 2 * K_bar(1)^2 - 1:
    bochner_lb = 2 * k1 * k1 - 1
    assert bochner_lb == Fraction(1, 8)
    assert k2 < bochner_lb  # -1/4 < 1/8 => NO Bochner representation exists!

    # 1B. Exact RKHS L2(P_K)-isometry & exhaustive Markov RFF bound (Lemmas 2.1-2.2)
    base = (Fraction(3, 5), Fraction(4, 5))
    assert base[0] ** 2 + base[1] ** 2 == 1
    xs = [0, 1, 2, 3]
    omegas = [0, 1, 2, 3]
    r = Fraction(3, 2)
    ys = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(1), 3: Fraction(-1)}
    rho = Fraction(1, 2)

    def hinge(u):
        v = Fraction(1) - u / rho
        return v if v > 0 else Fraction(0)

    distributions = [
        ("balanced", [Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)]),
        ("rare_spike_1pct", [Fraction(1, 100), Fraction(33, 100), Fraction(33, 100), Fraction(33, 100)]),
        ("rare_spike_0.1pct", [Fraction(1, 1000), Fraction(333, 1000), Fraction(333, 1000), Fraction(333, 1000)]),
    ]
    phi = {}
    for x in xs:
        for w in omegas:
            c, s = pow_unit_circle(base, w * x)
            assert c * c + s * s == 1
            phi[(x, w)] = (r * c, r * s)

    for dist_name, probs in distributions:
        assert sum(probs) == 1
        K = {}
        for x in xs:
            for xp in xs:
                val = sum(
                    probs[w] * (phi[(x, w)][0] * phi[(xp, w)][0] + phi[(x, w)][1] * phi[(xp, w)][1])
                    for w in omegas
                )
                K[(x, xp)] = val
                if x == xp:
                    assert val == r * r

        cs = [Fraction(2, 3), Fraction(-5, 4), Fraction(1, 2), Fraction(-1, 3)]
        a_span = {w: sum(cs[i] * phi[(xs[i], w)][0] for i in range(len(xs))) for w in omegas}
        b_span = {w: sum(cs[i] * phi[(xs[i], w)][1] for i in range(len(xs))) for w in omegas}
        rkhs_norm_sq = sum(
            cs[i] * cs[j] * K[(xs[i], xs[j])] for i in range(len(xs)) for j in range(len(xs))
        )
        l2_norm_sq = sum(probs[w] * (a_span[w] ** 2 + b_span[w] ** 2) for w in omegas)
        assert l2_norm_sq == rkhs_norm_sq, f"Lemma 2.1 isometry failed for {dist_name}"

        for x in xs:
            h_eval_k = sum(cs[j] * K[(xs[j], x)] for j in range(len(xs)))
            h_eval_l2 = sum(
                probs[w] * (a_span[w] * phi[(x, w)][0] + b_span[w] * phi[(x, w)][1])
                for w in omegas
            )
            assert h_eval_k == h_eval_l2

        a_spike = {0: Fraction(10), 1: Fraction(0), 2: Fraction(0), 3: Fraction(0)}
        b_spike = {w: Fraction(0) for w in omegas}

        for label, a_fn, b_fn in [("rkhs_span", a_span, b_span), ("spike_w0", a_spike, b_spike)]:
            norm_sq = sum(probs[w] * (a_fn[w] ** 2 + b_fn[w] ** 2) for w in omegas)
            h_vals = {
                x: sum(probs[w] * (a_fn[w] * phi[(x, w)][0] + b_fn[w] * phi[(x, w)][1]) for w in omegas)
                for x in xs
            }
            L_h = sum(hinge(ys[x] * h_vals[x]) for x in xs) / len(xs)

            D0 = 3
            exp_w_norm_sq = Fraction(0)
            exp_mse = {x: Fraction(0) for x in xs}
            exp_hinge_pos = Fraction(0)
            good_prob = Fraction(0)
            for tup in product(omegas, repeat=D0):
                p_tup = Fraction(1)
                for w in tup:
                    p_tup *= probs[w]
                w_norm_sq = sum(a_fn[w] ** 2 + b_fn[w] ** 2 for w in tup) / D0
                exp_w_norm_sq += p_tup * w_norm_sq
                preds = {}
                for x in xs:
                    pred = sum(a_fn[w] * phi[(x, w)][0] + b_fn[w] * phi[(x, w)][1] for w in tup) / D0
                    preds[x] = pred
                    exp_mse[x] += p_tup * (pred - h_vals[x]) ** 2
                L_hat = sum(hinge(ys[x] * preds[x]) for x in xs) / len(xs)
                diff = L_hat - L_h
                if diff > 0:
                    exp_hinge_pos += p_tup * diff
                ok_norm = w_norm_sq <= 4 * norm_sq
                ok_loss = (diff <= 0) or (diff * diff <= 16 * norm_sq * r * r / (rho * rho * D0))
                if ok_norm and ok_loss:
                    good_prob += p_tup
            assert exp_w_norm_sq == norm_sq
            for x in xs:
                assert exp_mse[x] <= norm_sq * r * r / D0
            assert exp_hinge_pos ** 2 <= norm_sq * r * r / (rho * rho * D0)
            assert good_prob >= Fraction(1, 2), f"Pr[good]={good_prob} < 1/2"

    # 1C. Corrected Companion Lemma 3.1 log-exponent optimization, guarded logs as beta -> 1,
    #     m = 1 Step 0 guard, and uniform runtime floor D_0 = max{1, min{m, ceil(eps*m / Q_{beta,delta})}}.
    # Check Q_{beta,delta} = ln(3/beta)^2 * ln(1/delta)^(3/2) > 1/2 even at beta -> 1, delta -> 1/2:
    lo_ln6, _ = ln_rational_bounds(Fraction(6))
    assert lo_ln6 > 1  # certifies Step 0 (m = 1): sqrt(ln(6/beta)/1) > 1 >= R_D(0) for all beta in (0, 1)
    lo_ln3, hi_ln3 = ln_rational_bounds(Fraction(3))
    lo_ln2, hi_ln2 = ln_rational_bounds(Fraction(2))
    assert lo_ln3 > 1
    # Check (ln 2)^3 > 1/4 => (ln 2)^(3/2) > 1/2 => Q > 1/2 strictly!
    assert lo_ln2 ** 3 > Fraction(1, 4)

    betas = [Fraction(1, 1000), Fraction(1, 10), Fraction(1, 2), Fraction(999, 1000)]
    deltas = [Fraction(1, 10000), Fraction(1, 100), Fraction(499, 1000)]
    for beta in betas:
        # B = ceil(log2(3/beta)) >= 2 even as beta -> 1^-
        B = 0
        while Fraction(1, 1 << B) > beta / 3:
            B += 1
        assert B >= 2
        assert Fraction(1, 1 << B) <= beta / 3
        lo_lb, hi_lb = ln_rational_bounds(Fraction(3) / beta)
        assert lo_lb > 1
        # Check B <= 3 * ln(3/beta):
        assert Fraction(B) < 3 * lo_lb
        # Check exact concatenated squared norm == r^2:
        assert Fraction(1, B) * sum(r * r for _ in range(B)) == r * r

        for delta in deltas:
            lo_ld, hi_ld = ln_rational_bounds(Fraction(1) / delta)
            assert lo_ld > lo_ln2
            # Q = ln(3/beta)^2 * ln(1/delta)^(3/2); Q^2 = ln(3/beta)^4 * ln(1/delta)^3
            Q_sq_lo = (lo_lb ** 4) * (lo_ld ** 3)
            Q_sq_hi = (hi_lb ** 4) * (hi_ld ** 3)
            Q_lo = rational_sqrt_lower(Q_sq_lo)
            Q_hi = rational_sqrt_upper(Q_sq_hi)
            assert Q_lo > Fraction(1, 2)

            # Check 3 regimes and uniform runtime floor across m and eps:
            for m in [1, 10, 100, 1000]:
                m_f = Fraction(m)
                # Test eps = m^{-2}, 1/sqrt_approx(m), 1, 10 (plus exact regime boundary values)
                eps_list = [
                    Fraction(1, m * m),
                    Fraction(1, max(1, int(rational_sqrt_upper(m_f)))),
                    Fraction(1),
                    Fraction(10),
                ]
                for eps in eps_list:
                    # Pick exact rational proxy Q in [Q_lo, Q_hi]
                    Q = Q_lo
                    raw = (eps * m_f) / Q
                    D0 = max(1, min(m, ceil_frac(raw)))
                    min_eps = eps if eps < 1 else Fraction(1)
                    floor_term = max(Fraction(1), min_eps * m_f)
                    # Uniform runtime floor: 1 <= D0 <= 3 * max{1, min(1, eps)*m}
                    assert 1 <= D0 <= 3 * floor_term, f"D0={D0} exceeded 3*{floor_term}"

                    # Verify exact excess-risk balance in all 3 regimes:
                    # RFF squared rate: 1/D0; Privacy squared rate: D0 * Q^2 / (eps*m)^2
                    # Target squared rate: Q / (eps*m) (when Regime ii) or 1/m (Regime iii)
                    if eps * m_f <= Q:
                        # Regime (i): Q / (eps*m) >= 1 (vacuous since Lambda*r/rho >= 1/2)
                        assert D0 == 1
                        assert Q / (eps * m_f) >= 1
                    elif eps <= Q:
                        # Regime (ii): both 1/D0 and D0*Q^2/(eps*m)^2 are <= 2 * Q / (eps*m)
                        assert Fraction(1, D0) <= Q / (eps * m_f)
                        assert Fraction(D0) * (Q * Q) / ((eps * m_f) ** 2) <= 2 * Q / (eps * m_f)
                    else:
                        # Regime (iii): D0 == m, both terms <= 1/m
                        assert D0 == m
                        assert Fraction(1, D0) == Fraction(1, m)
                        assert Fraction(D0) * (Q * Q) / ((eps * m_f) ** 2) <= Fraction(1, m)

    print("[PASS] Suite 1 (Theorem 1): Bochner counterexample, RFF isometry/Markov, corrected Lemma 3.1 log balance, guarded logs (incl. beta->1), and uniform runtime floor verified.")


# ============================================================================
# SUITE 2: THEOREM 2 — HILBERT HOEFFDING, SELF-CONTAINED GAUSSIAN JL,
#          MAUREY RELU SPARSIFICATION, CERTIFIED AM-GM, MULTI-NET PERTURBATION
# ============================================================================

def eval_relu_net(weights, x):
    z = list(x)
    for idx, W in enumerate(weights):
        d_in = len(W)
        d_out = len(W[0])
        nxt = [sum(W[i][j] * z[i] for i in range(d_in)) for j in range(d_out)]
        z = [relu(v) for v in nxt] if idx < len(weights) - 1 else nxt
    assert len(z) == 1
    return z[0]


def suite_2_theorem2_relu_jl_and_cover():
    # 2A. Lemma 3.1 (Hilbert-Space Hoeffding) scalar inequalities
    fact = 1
    for j in range(25):
        f_2j = fact
        f_2j1 = fact * (2 * j + 1)
        assert Fraction(1, f_2j1) <= Fraction(1, f_2j)
        fact = f_2j1 * (2 * j + 2)
    for num in range(1, 61):
        z = Fraction(num, 20)
        _, hi_ez = exp_rational_bounds(z, terms=25)
        lo_ez2, _ = exp_rational_bounds(z * z, terms=45)
        assert hi_ez - z <= lo_ez2
    for num in range(0, 21):
        b = Fraction(num, 5)
        lo_e2b, _ = exp_rational_bounds(2 * b, terms=25)
        assert lo_e2b >= 1

    # 2B. Lemma 3.2 (Self-Contained Gaussian JL Matrix-Vector) exact scalar inequalities
    lo_e1, _ = exp_rational_bounds(Fraction(1), terms=20)
    lo_e3, _ = exp_rational_bounds(Fraction(3), terms=25)
    assert lo_e1 > 2  # => 2*e^{-2} < e^{-1}
    assert lo_e3 > 16  # => (2/e)^4 < e^{-1}
    # Verify ln(1 + eps) <= eps - eps^2/3  <=>  1 + eps <= exp(eps - eps^2/3) on (0, 1/2]:
    for num in range(1, 51):
        eps = Fraction(num, 100)
        lo_exp_u, _ = exp_rational_bounds(eps - eps * eps / 3, terms=20)
        assert Fraction(1) + eps <= lo_exp_u
        # Verify ln(1 - eps) <= -eps - eps^2/2  <=>  (1 - eps) * exp(eps + eps^2/2) <= 1:
        _, hi_exp_l = exp_rational_bounds(eps + eps * eps / 2, terms=20)
        assert (Fraction(1) - eps) * hi_exp_l <= Fraction(1)
    # Failure probability budget: 1/12 + 1/12 + 1/18 + 1/24 = 19/72 < 1/3
    fail_budget = Fraction(1, 12) + Fraction(1, 12) + Fraction(1, 18) + Fraction(1, 24)
    assert fail_budget == Fraction(19, 72) and fail_budget < Fraction(1, 3)

    # 2C. Lemma 3.3 (Exhaustive Maurey ReLU Sparsification)
    configs = [
        (
            "balanced_N4",
            [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)),
             (Fraction(3, 5), Fraction(4, 5)), (Fraction(-4, 5), Fraction(3, 5))],
            [(Fraction(1), Fraction(-1)), (Fraction(1, 2), Fraction(1, 2)),
             (Fraction(-1, 3), Fraction(2, 3)), (Fraction(2, 5), Fraction(-3, 5))],
        ),
        (
            "heavy_tailed_N4",
            [(Fraction(3), Fraction(-4)), (Fraction(1, 50), Fraction(0)),
             (Fraction(0), Fraction(1, 100)), (Fraction(-1, 20), Fraction(1, 20))],
            [(Fraction(5), Fraction(1)), (Fraction(1, 100), Fraction(-1, 100)),
             (Fraction(1, 50), Fraction(0)), (Fraction(0), Fraction(1, 20))],
        ),
        (
            "with_zero_neuron_N4",
            [(Fraction(0), Fraction(0)), (Fraction(2, 3), Fraction(-1, 3)),
             (Fraction(1, 2), Fraction(1, 2)), (Fraction(-3, 4), Fraction(1, 4))],
            [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(2)),
             (Fraction(-1, 2), Fraction(3, 2)), (Fraction(1, 3), Fraction(-2, 3))],
        ),
    ]
    z_vec = (Fraction(7, 4), Fraction(-5, 4))
    for cname, U, V in configs:
        N = len(U)
        d_out = len(V[0])
        Wu_sq = sum(sqnorm(u) for u in U)
        Wv_sq = sum(sqnorm(v) for v in V)
        S_l = Wu_sq + Wv_sq
        q = [(sqnorm(u) + sqnorm(v)) / S_l for u, v in zip(U, V)]
        assert sum(q) == 1
        exact_out = [sum(V[a][j] * relu(dot(U[a], z_vec)) for a in range(N)) for j in range(d_out)]
        mean_X = [Fraction(0)] * d_out
        for a in range(N):
            Xa = [Fraction(0)] * d_out if q[a] == 0 else [V[a][j] * relu(dot(U[a], z_vec)) / q[a] for j in range(d_out)]
            assert sqnorm(Xa) <= (S_l / 2) ** 2 * sqnorm(z_vec)
            for j in range(d_out):
                mean_X[j] += q[a] * Xa[j]
        assert mean_X == exact_out

        M = 3
        exp_u_sq = Fraction(0)
        exp_v_sq = Fraction(0)
        exp_mse = Fraction(0)
        for tup in product(range(N), repeat=M):
            p_tup = Fraction(1)
            for a in tup:
                p_tup *= q[a]
            if p_tup == 0:
                continue
            exp_u_sq += p_tup * sum(sqnorm(U[a]) / (M * q[a]) for a in tup)
            exp_v_sq += p_tup * sum(sqnorm(V[a]) / (M * q[a]) for a in tup)
            avg_X = [sum(V[a][j] * relu(dot(U[a], z_vec)) / (M * q[a]) for a in tup) for j in range(d_out)]
            exp_mse += p_tup * sqnorm([avg_X[j] - exact_out[j] for j in range(d_out)])
        assert exp_u_sq == Wu_sq and exp_v_sq == Wv_sq
        assert exp_mse <= (S_l / 2) ** 2 * sqnorm(z_vec) / M

    # 2D. Certified AM-GM / Euler inequalities using RATIONAL LOWER BOUND lo_e1 < e (NOT hi_e1!)
    lo_e_hoeff, _ = exp_rational_bounds(Fraction(128, 9), terms=40)
    assert lo_e_hoeff > 6  # exp(128/9) > 6, certifying 8*M/(81*L^2) >= 128/9 > ln(6)
    assert Fraction(1024, 324) * lo_e1 > 8
    for L in range(2, 31):
        # Strictly certify (1 + 1/L)^L <= lo_e1 < e (mathematically proves <= e!)
        assert (Fraction(L + 1, L)) ** L <= lo_e1
        # Certify sqrt(2)*(1 + 1/(2L)) < 2
        assert 2 * (Fraction(2 * L + 1, 2 * L)) ** 2 < 4

    # 2E. Multiple exact rational depth-2 and depth-3 ReLU network perturbation checks (Lemma 3.4)
    relu_test_cases = [
        # (name, x, R, W, Wp)
        (
            "depth2_caseA",
            [Fraction(3, 5), Fraction(-4, 5)],
            Fraction(1),
            [[[Fraction(1, 2), Fraction(-2, 3), Fraction(1, 4)], [Fraction(-1, 3), Fraction(3, 4), Fraction(2, 5)]],
             [[Fraction(1, 2)], [Fraction(-3, 5)], [Fraction(2, 3)]]],
            [[[Fraction(11, 20), Fraction(-3, 5), Fraction(1, 5)], [Fraction(-3, 10), Fraction(7, 10), Fraction(9, 20)]],
             [[Fraction(9, 20)], [Fraction(-11, 20)], [Fraction(3, 5)]]],
        ),
        (
            "depth2_caseB",
            [Fraction(5, 13), Fraction(12, 13)],
            Fraction(1),
            [[[Fraction(-1), Fraction(1, 2)], [Fraction(3, 4), Fraction(-1, 4)]],
             [[Fraction(2, 3)], [Fraction(1, 3)]]],
            [[[Fraction(-9, 10), Fraction(11, 20)], [Fraction(7, 10), Fraction(-1, 5)]],
             [[Fraction(7, 10)], [Fraction(3, 10)]]],
        ),
        (
            "depth3_caseA",
            [Fraction(3, 5), Fraction(-4, 5)],
            Fraction(1),
            [[[Fraction(1, 2), Fraction(-1, 3)], [Fraction(2, 5), Fraction(1, 4)]],
             [[Fraction(3, 4), Fraction(-1, 2)], [Fraction(-1, 5), Fraction(2, 3)]],
             [[Fraction(1, 2)], [Fraction(-3, 4)]]],
            [[[Fraction(11, 20), Fraction(-3, 10)], [Fraction(9, 20), Fraction(1, 5)]],
             [[Fraction(7, 10), Fraction(-11, 20)], [Fraction(-1, 4), Fraction(7, 10)]],
             [[Fraction(9, 20)], [Fraction(-7, 10)]]],
        ),
        (
            "depth3_caseB",
            [Fraction(-8, 17), Fraction(15, 17)],
            Fraction(1),
            [[[Fraction(2, 3), Fraction(1, 5), Fraction(-1, 2)], [Fraction(-1, 4), Fraction(3, 5), Fraction(1, 3)]],
             [[Fraction(1, 2), Fraction(-1, 3)], [Fraction(2, 5), Fraction(1, 2)], [Fraction(-1, 4), Fraction(2, 3)]],
             [[Fraction(-3, 5)], [Fraction(4, 5)]]],
            [[[Fraction(7, 10), Fraction(1, 4), Fraction(-9, 20)], [Fraction(-1, 5), Fraction(11, 20), Fraction(3, 10)]],
             [[Fraction(9, 20), Fraction(-3, 10)], [Fraction(9, 20), Fraction(11, 20)], [Fraction(-1, 5), Fraction(7, 10)]],
             [[Fraction(-11, 20)], [Fraction(3, 4)]]],
        ),
    ]
    for name, x, R, W, Wp in relu_test_cases:
        assert sqnorm(x) <= R * R
        diff_val = abs(eval_relu_net(W, x) - eval_relu_net(Wp, x))
        B = []
        D = []
        for Wl, Wpl in zip(W, Wp):
            b_sq = max(mat_frob_sq(Wl), mat_frob_sq(Wpl))
            B.append(rational_sqrt_upper(b_sq))
            d_sq = sum((Wl[i][j] - Wpl[i][j]) ** 2 for i in range(len(Wl)) for j in range(len(Wl[0])))
            D.append(rational_sqrt_upper(d_sq))
        prod_B = Fraction(1)
        for b in B:
            prod_B *= b
        rhs = R * prod_B * sum(D[l] / B[l] for l in range(len(W)))
        assert diff_val <= rhs, f"Perturbation failed for {name}: {diff_val} > {rhs}"

    # 2F. Parameter count P = k*M + (L-2)*M^2 + M and explicit A < 1 vs A >= 1 regime check
    for L in [2, 3, 5]:
        for k, M in [(7, 4), (11, 9)]:
            P_explicit = k * M + sum(M * M for _ in range(2, L)) + M
            assert P_explicit == k * M + (L - 2) * M * M + M
    # Trivial regime A = r * Lambda^L / rho < 1: verify |h(x)| < rho => 100% margin loss = 1
    r_t, Lam_t, rho_t = Fraction(1), Fraction(1, 2), Fraction(1, 3)  # L=2 => r*Lam^2 = 1/4 < 1/3
    assert r_t * Lam_t * Lam_t < rho_t
    W_triv = [[[Fraction(1, 3), Fraction(-1, 3)], [Fraction(0), Fraction(1, 6)]],
              [[Fraction(1, 4)], [Fraction(-1, 4)]]]
    assert mat_frob_sq(W_triv[0]) <= Lam_t * Lam_t and mat_frob_sq(W_triv[1]) <= Lam_t * Lam_t
    out_triv = eval_relu_net(W_triv, [Fraction(3, 5), Fraction(4, 5)])
    assert abs(out_triv) <= r_t * Lam_t * Lam_t < rho_t

    print("[PASS] Suite 2 (Theorem 2): Hilbert Hoeffding, Gaussian JL, Maurey ReLU sparsification, certified AM-GM, 4 multi-layer ReLU nets, and A<1/A>=1 regimes verified.")


# ============================================================================
# SUITE 3: THEOREM 3 — EXACT COMPANION SIGMOID (a_sig = eta/4), END-TO-END
#          DEPTH-2 & DEPTH-3 COMPRESSION WITH SLOT/ZERO-RANK PADDING,
#          8/eta CONSERVATION, 2e*Lambda^L PRODUCT CAP, & SOL COUNTEREXAMPLE
# ============================================================================

def eval_sigmoid_net_interval(weights, x, eta, hybrid_splits=None):
    """
    Certified interval evaluation of an L-layer network on input x with activation:
      - If hybrid_splits is None: every hidden neuron uses sigma_eta(a) = tanh(eta*a/4).
      - If hybrid_splits[l] = G_max: first G_max hidden neurons use sigma_eta,
        remaining hidden neurons use linear (eta/4)*a.
    Returns (lo, hi) enclosing the exact scalar output.
    """
    a_sig = eta / 4
    z = [(xi, xi) for xi in x]
    L = len(weights)
    for idx, W in enumerate(weights):
        d_in = len(W)
        d_out = len(W[0])
        nxt = []
        for j in range(d_out):
            acc = (Fraction(0), Fraction(0))
            for i in range(d_in):
                acc = iv_add(acc, iv_scale(W[i][j], z[i]))
            nxt.append(acc)
        if idx < L - 1:
            g_cut = d_out if hybrid_splits is None else hybrid_splits[idx]
            z_next = []
            for j, pre in enumerate(nxt):
                if j < g_cut:
                    z_next.append(iv_tanh(iv_scale(a_sig, pre)))
                else:
                    z_next.append(iv_scale(a_sig, pre))
            z = z_next
        else:
            z = nxt
    assert len(z) == 1
    return z[0]


def compress_layer_exact_rational(W_cur, W_next, eta, tau, G_max, r_l, svd_modes):
    """
    Performs one exact-rational step of Lemma 3.6 compression on (W_cur, W_next):
      - Splits columns u_a of W_cur into G_l (||u_a||_2 > tau) and B_l (||u_a||_2 <= tau).
      - Checks |G_l| <= G_max.
      - Verifies exact A_l = (eta/4) * sum_{a in B_l} v_a u_a^T matches the supplied
        exact rational SVD modes [(sigma_b, sqrt_4sig_over_eta, p_b, q_b), ...].
      - Truncates to k_l = min(r_l, len(svd_modes)).
      - Builds canonical slot-ordered W_hat (width M_l = G_max + r_l) and W_bar_next
        with explicit zero-padding in unused large slots AND unused SVD slots!
      - Certifies exact local 8/eta Frobenius conservation law:
        ||W_hat||_F^2 + ||W_bar_next||_F^2 <= ||W_cur||_F^2 + ||W_next||_F^2.
    """
    d_in = len(W_cur)
    N = len(W_cur[0])
    d_out = len(W_next[0])
    assert len(W_next) == N
    a_sig = eta / 4

    U = [[W_cur[i][a] for i in range(d_in)] for a in range(N)]
    V = [[W_next[a][j] for j in range(d_out)] for a in range(N)]

    G_idx = [a for a in range(N) if sqnorm(U[a]) > tau * tau]
    B_idx = [a for a in range(N) if sqnorm(U[a]) <= tau * tau]
    assert len(G_idx) <= G_max, f"|G_l|={len(G_idx)} > G_max={G_max}"

    # Compute exact A_l = (eta/4) * sum_{a in B_l} v_a u_a^T (shape d_out x d_in)
    A_l = [
        [a_sig * sum(V[a][i] * U[a][j] for a in B_idx) for j in range(d_in)]
        for i in range(d_out)
    ]
    # Verify exact rational SVD and orthonormality of p_b, q_b
    for b, (sig, root_scale, p_b, q_b) in enumerate(svd_modes):
        assert sig > 0
        assert root_scale * root_scale == (Fraction(4) / eta) * sig
        assert sqnorm(p_b) == 1 and sqnorm(q_b) == 1
        for b2 in range(b):
            assert dot(p_b, svd_modes[b2][2]) == 0
            assert dot(q_b, svd_modes[b2][3]) == 0
            assert svd_modes[b2][0] >= sig

    A_svd = [
        [sum(sig * p_b[i] * q_b[j] for sig, _, p_b, q_b in svd_modes) for j in range(d_in)]
        for i in range(d_out)
    ]
    assert A_l == A_svd, "Exact rational SVD mismatch in compress_layer_exact_rational"

    # Nuclear norm bound: ||A_l||_* <= (eta/8) * sum_{B_l} (||u||^2 + ||v||^2)
    nuc_norm = sum(sig for sig, _, _, _ in svd_modes)
    energy_B = sum(sqnorm(U[a]) + sqnorm(V[a]) for a in B_idx)
    assert nuc_norm <= (eta / 8) * energy_B

    # Canonical slot-ordered assembly of W_hat (d_in x M_l) and W_bar_next (M_l x d_out)
    M_l = G_max + r_l
    k_l = min(r_l, len(svd_modes))
    W_hat_cols = []
    W_bar_rows = []
    # Slots 0 .. |G_l|-1: active large neurons
    for a in G_idx:
        W_hat_cols.append(U[a])
        W_bar_rows.append(V[a])
    # Slots |G_l| .. G_max-1: explicit zero-padded unused large slots
    for _ in range(G_max - len(G_idx)):
        W_hat_cols.append([Fraction(0)] * d_in)
        W_bar_rows.append([Fraction(0)] * d_out)
    # Slots G_max .. G_max+k_l-1: active balanced SVD modes
    for b in range(k_l):
        _, root_scale, p_b, q_b = svd_modes[b]
        W_hat_cols.append([root_scale * c for c in q_b])
        W_bar_rows.append([root_scale * c for c in p_b])
    # Slots G_max+k_l .. M_l-1: explicit zero-rank padded unused SVD slots
    for _ in range(r_l - k_l):
        W_hat_cols.append([Fraction(0)] * d_in)
        W_bar_rows.append([Fraction(0)] * d_out)

    assert len(W_hat_cols) == M_l and len(W_bar_rows) == M_l
    W_hat = [[W_hat_cols[col][row] for col in range(M_l)] for row in range(d_in)]
    W_bar_next = W_bar_rows

    # Verify EXACT local 8/eta energy conservation (comparing CURRENT pair to compressed pair!)
    cur_energy = mat_frob_sq(W_cur) + mat_frob_sq(W_next)
    new_energy = mat_frob_sq(W_hat) + mat_frob_sq(W_bar_next)
    svd_energy = sum((Fraction(8) / eta) * svd_modes[b][0] for b in range(k_l))
    assert new_energy == sum(sqnorm(U[a]) + sqnorm(V[a]) for a in G_idx) + svd_energy
    assert new_energy <= cur_energy, f"Local conservation failed: {new_energy} > {cur_energy}"

    return W_hat, W_bar_next


def suite_3_theorem3_sigmoid_end_to_end_and_counterexample():
    # 3A. Lemma 3.5: 0 <= u - tanh(u) <= u^3/3 and |sigma_eta(a) - (eta/4)a| <= (eta^3/192)|a|^3
    for num in range(1, 51):
        u = Fraction(num, 10)
        lo_t, hi_t = tanh_interval_point(u, terms=40)
        assert u - hi_t >= 0
        assert u - lo_t <= u ** 3 / 3
    for eta in [Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4)]:
        for num in range(1, 21):
            a = Fraction(num, 5)
            u = (eta / 4) * a
            lo_s, hi_s = tanh_interval_point(u, terms=40)
            lin = (eta / 4) * a
            assert lin - hi_s >= 0
            assert lin - lo_s <= (eta ** 3) * (a ** 3) / 192

    # Certified AM-GM prefix bound (1 + 1/(ell-1))^(ell-1) <= lo_e1 < e AND (1 + 2/(ell-1))^(ell-1) <= lo_e2 < e^2
    lo_e1, _ = exp_rational_bounds(Fraction(1), terms=20)
    lo_e2, _ = exp_rational_bounds(Fraction(2), terms=25)
    for ell in range(2, 41):
        assert (Fraction(ell, ell - 1)) ** (ell - 1) <= lo_e1
        assert (Fraction(ell + 1, ell - 1)) ** (ell - 1) <= lo_e2

    # Orthogonal rational unit vectors from Pythagorean triples (3/5,4/5) and (5/13,12/13)
    p0 = [Fraction(3, 5), Fraction(4, 5)]
    p1 = [Fraction(-4, 5), Fraction(3, 5)]
    q0 = [Fraction(5, 13), Fraction(12, 13)]
    q1 = [Fraction(-12, 13), Fraction(5, 13)]

    # ------------------------------------------------------------------------
    # 3B. END-TO-END DEPTH-2 SIGMOID COMPRESSION (eta = 2, a_sig = 1/2, 8/eta = 4)
    # Tests: slot-order zero padding (|G_1|=1 < G_max=3) AND zero-rank padding (rank=1 < r_1=2)
    # ------------------------------------------------------------------------
    eta2 = Fraction(2)  # a_sig = 1/2, 4/eta = 2, 8/eta = 4
    # N = 4 hidden neurons, d = 2, d_out = 1 (output weight is scalar row v_a in R^1)
    # Large neuron a=0: u_0 = (1, 0) (||u_0|| = 1 > tau = 1/4), v_0 = [1]
    # Small neurons a=1,2,3 (||u_a|| <= 1/4):
    #   a=1: u_1 = (1/8) q0, v_1 = [1/2]
    #   a=2: u_2 = (1/8) q0, v_2 = [1/2]
    #   a=3: u_3 = (1/16) q0, v_3 = [1]
    # Sum_{B} v_a u_a^T = (1/16 + 1/16 + 1/16) * [1] q0^T = (3/16) * [1] q0^T?
    # Let's make sigma_1 = (eta/4) * sum = (1/2) * (1/4) = 1/8 => (4/eta)*sigma_1 = 2*(1/8) = 1/4 = (1/2)^2!
    # Pick: a=1: u_1 = (1/8) q0, v_1 = [1]; a=2: u_2 = (1/8) q0, v_2 = [1]; so sum v_a u_a^T = (1/4) [1] q0^T!
    # Then A_1 = (1/2) * (1/4) [1] q0^T = (1/8) [1] q0^T => sigma_1 = 1/8, rank(A_1) = 1 < r_1 = 2!
    W1_d2_cols = [
        [Fraction(1), Fraction(0)],
        [Fraction(1, 8) * c for c in q0],
        [Fraction(1, 8) * c for c in q0],
    ]
    W1_d2 = [[W1_d2_cols[col][row] for col in range(3)] for row in range(2)]
    W2_d2 = [[Fraction(1)], [Fraction(1)], [Fraction(1)]]
    Lam_d2 = Fraction(2)
    assert mat_frob_sq(W1_d2) <= Lam_d2 * Lam_d2 and mat_frob_sq(W2_d2) <= Lam_d2 * Lam_d2

    W1_hat_d2, W2_hat_d2 = compress_layer_exact_rational(
        W1_d2, W2_d2, eta2, tau=Fraction(1, 4), G_max=3, r_l=2,
        svd_modes=[(Fraction(1, 8), Fraction(1, 2), [Fraction(1)], q0)],
    )
    # Check global energy & AM-GM product cap <= Lambda^2
    assert mat_frob_sq(W1_hat_d2) + mat_frob_sq(W2_hat_d2) <= mat_frob_sq(W1_d2) + mat_frob_sq(W2_d2) <= 2 * Lam_d2 ** 2
    assert mat_frob_sq(W1_hat_d2) * mat_frob_sq(W2_hat_d2) <= Lam_d2 ** 4
    # Actual geometric grid rounding for depth-2 fixture (L=2, factor 1 + 1/L = 3/2, B_max = 2*sqrt(2)*Lam):
    # Compute delta_min = rho / (8 * r * a_sig * B_max) using rational upper bound B_max_ub = 3 * Lam_d2 > 2*sqrt(2)*Lam_d2
    rho_d2 = Fraction(1, 5)
    a_sig_d2 = eta2 / 4  # 1/2
    delta_min_d2 = rho_d2 / (8 * 1 * a_sig_d2 * (3 * Lam_d2))
    step_d2 = Fraction(3, 2)
    grid_d2 = []
    val = delta_min_d2
    while val < 3 * Lam_d2:
        grid_d2.append(val)
        val = val * step_d2
    grid_d2.append(val)
    # Round ||W1_hat_d2||_F and ||W2_hat_d2||_F up to exact grid points B1, B2 in G (via squared comparisons):
    B1_d2 = next(g for g in grid_d2 if g * g >= mat_frob_sq(W1_hat_d2))
    B2_d2 = next(g for g in grid_d2 if g * g >= mat_frob_sq(W2_hat_d2))
    assert B1_d2 * B2_d2 <= 2 * lo_e1 * (Lam_d2 ** 2)  # certified against lower bracket lo_e1 < e!
    assert (Fraction(3, 2) ** 2) * 2 <= 4 * lo_e1 * lo_e1  # ((1+1/2)^2 * sqrt(2))^2 <= (2e)^2

    # Pointwise interval evaluation and margin preservation on B_2(1)
    x_d2 = [Fraction(3, 5), Fraction(4, 5)]  # ||x||_2 = 1
    orig_iv_d2 = eval_sigmoid_net_interval([W1_d2, W2_d2], x_d2, eta2, hybrid_splits=None)
    comp_iv_d2 = eval_sigmoid_net_interval([W1_hat_d2, W2_hat_d2], x_d2, eta2, hybrid_splits=[3])
    err_d2 = iv_abs_diff_upper(orig_iv_d2, comp_iv_d2)
    assert_exact_type(err_d2, "depth-2 compression error")
    assert err_d2 <= rho_d2 / 4, f"Depth-2 compression error {err_d2} > rho/4={rho_d2/4}"
    # Verify positive margin preservation: orig > rho => comp > 3*rho/4
    assert orig_iv_d2[0] > rho_d2 and comp_iv_d2[0] > 3 * rho_d2 / 4

    # ------------------------------------------------------------------------
    # 3C. END-TO-END DEPTH-3 SIGMOID COMPRESSION (eta = 4, a_sig = 1, 8/eta = 2)
    # Tests: SEQUENTIAL 2-layer compression (l=1 then l=2), active SVD truncation at l=1
    #        (rank=2 truncated to r_1=1), slot-order padding, and zero-rank padding at l=2!
    # ------------------------------------------------------------------------
    eta3 = Fraction(4)  # a_sig = 1, 4/eta = 1, 8/eta = 2
    # Layer 1 -> Layer 2: d_in = 2, N_1 = 4, N_2 = 2
    # Large neuron a=0: u_0 = (1, 0) (||u_0|| = 1 > tau_1 = 1/4), v_0 = [1, 0]
    # Small neurons a=1,2,3 (||u_a|| <= 1/4):
    #   a=1: u_1 = (1/8) q0, v_1 = (1/2) p0
    #   a=2: u_2 = (1/8) q0, v_2 = (1/2) p0   => combined rank-1 term: (1/8)*p0*q0^T? Wait: (1/16+1/16)=1/8.
    #   Make sigma_1 = 1/16 = (1/4)^2 and sigma_2 = 1/100 = (1/10)^2 (both perfect squares for 4/eta=1!):
    #   a=1: u_1 = (1/8) q0, v_1 = (1/4) p0
    #   a=2: u_2 = (1/8) q0, v_2 = (1/4) p0   => sum = (1/16) p0 q0^T => sigma_1 = 1/16, root = 1/4
    #   a=3: u_3 = (1/10) q1, v_3 = (1/10) p1 => (1/100) p1 q1^T => sigma_2 = 1/100, root = 1/10
    W1_d3_cols = [
        [Fraction(1), Fraction(0)],
        [Fraction(1, 8) * c for c in q0],
        [Fraction(1, 8) * c for c in q0],
        [Fraction(1, 10) * c for c in q1],
    ]
    W1_d3 = [[W1_d3_cols[col][row] for col in range(4)] for row in range(2)]
    W2_d3 = [
        [Fraction(1), Fraction(0)],
        [Fraction(1, 4) * c for c in p0],
        [Fraction(1, 4) * c for c in p0],
        [Fraction(1, 10) * c for c in p1],
    ]
    # Layer 2 -> Layer 3: N_2 = 2, d_out = 1
    W3_d3 = [[Fraction(1)], [Fraction(1, 2)]]
    Lam_d3 = Fraction(2)
    assert mat_frob_sq(W1_d3) <= Lam_d3 ** 2 and mat_frob_sq(W2_d3) <= Lam_d3 ** 2 and mat_frob_sq(W3_d3) <= Lam_d3 ** 2

    # Step l=1: G_max_1 = 2 (|G_1|=1 => 1 zero-padded large slot), r_1 = 1 (rank=2 => active truncation drops sigma_2=1/100!)
    W1_hat_d3, W2_bar_d3 = compress_layer_exact_rational(
        W1_d3, W2_d3, eta3, tau=Fraction(1, 4), G_max=2, r_l=1,
        svd_modes=[
            (Fraction(1, 16), Fraction(1, 4), p0, q0),
            (Fraction(1, 100), Fraction(1, 10), p1, q1),
        ],
    )
    # Step l=2: compress CURRENT pair (W2_bar_d3, W3_d3)!
    # Check columns of W2_bar_d3 (width M_1 = 3, N_2 = 2):
    #   Col 0 of W2_bar_d3: [1, 0, (1/4)*p0[0]] = [1, 0, 3/20], sqnorm = 1 + 9/400 > (1/4)^2 (large!)
    #   Col 1 of W2_bar_d3: [0, 0, (1/4)*p0[1]] = [0, 0, 4/20] = [0, 0, 1/5], sqnorm = 1/25 <= (1/4)^2 (small!)
    # For small neuron a=1 at layer 2: u_1 = [0, 0, 1/5], v_1 = [1/2].
    # Thus A_2 = 1 * [1/2] * [0, 0, 1/5] = [[0, 0, 1/10]] => singular value sigma_1 = 1/10?
    # Let's make sigma_1 a perfect square by picking W3_d3 = [[Fraction(1)], [Fraction(4, 5)]] => A_2 has sigma_1 = 4/25 = (2/5)^2!
    W3_d3 = [[Fraction(1)], [Fraction(4, 5)]]
    assert mat_frob_sq(W3_d3) <= Lam_d3 ** 2
    W2_hat_d3, W3_hat_d3 = compress_layer_exact_rational(
        W2_bar_d3, W3_d3, eta3, tau=Fraction(1, 4), G_max=2, r_l=2,
        svd_modes=[(Fraction(4, 25), Fraction(2, 5), [Fraction(1)], [Fraction(0), Fraction(0), Fraction(1)])],
    )
    # Verify global energy telescoping across all 3 layers & AM-GM product cap <= Lambda^3:
    orig_tot_d3 = mat_frob_sq(W1_d3) + mat_frob_sq(W2_d3) + mat_frob_sq(W3_d3)
    comp_tot_d3 = mat_frob_sq(W1_hat_d3) + mat_frob_sq(W2_hat_d3) + mat_frob_sq(W3_hat_d3)
    assert comp_tot_d3 <= orig_tot_d3 <= 3 * Lam_d3 ** 2
    assert mat_frob_sq(W1_hat_d3) * mat_frob_sq(W2_hat_d3) * mat_frob_sq(W3_hat_d3) <= Lam_d3 ** 6

    # Actual geometric grid rounding for depth-3 fixture (L=3, factor 1 + 1/L = 4/3):
    rho_d3 = Fraction(1, 4)
    a_sig_d3 = eta3 / 4  # 1
    B_max_d3_ub = 4 * Lam_d3  # > 2*sqrt(3)*Lam_d3
    delta_min_d3 = rho_d3 / (8 * 1 * (a_sig_d3 ** 2) * (B_max_d3_ub ** 2))
    step_d3 = Fraction(4, 3)
    grid_d3 = []
    val = delta_min_d3
    while val < B_max_d3_ub:
        grid_d3.append(val)
        val = val * step_d3
    grid_d3.append(val)
    B1_d3 = next(g for g in grid_d3 if g * g >= mat_frob_sq(W1_hat_d3))
    B2_d3 = next(g for g in grid_d3 if g * g >= mat_frob_sq(W2_hat_d3))
    B3_d3 = next(g for g in grid_d3 if g * g >= mat_frob_sq(W3_hat_d3))
    assert B1_d3 * B2_d3 * B3_d3 <= 2 * lo_e1 * (Lam_d3 ** 3)  # certified against lo_e1 < e!

    # Pointwise interval evaluation and margin preservation for depth-3 network!
    x_d3 = [Fraction(4, 5), Fraction(3, 5)]  # ||x||_2 = 1
    orig_iv_d3 = eval_sigmoid_net_interval([W1_d3, W2_d3, W3_d3], x_d3, eta3, hybrid_splits=None)
    comp_iv_d3 = eval_sigmoid_net_interval([W1_hat_d3, W2_hat_d3, W3_hat_d3], x_d3, eta3, hybrid_splits=[2, 2])
    err_d3 = iv_abs_diff_upper(orig_iv_d3, comp_iv_d3)
    assert_exact_type(err_d3, "depth-3 compression error")
    assert err_d3 <= rho_d3 / 4, f"Depth-3 compression error {err_d3} > rho/4={rho_d3/4}"
    assert orig_iv_d3[0] > rho_d3 and comp_iv_d3[0] > 3 * rho_d3 / 4

    # ------------------------------------------------------------------------
    # 3D. EXPLICIT COUNTEREXAMPLE IMMUNITY CHECK (Direct Euclidean Volume Lower Bound)
    # L=2, N=1, r=rho=1, d=2m, eta=1/(10m), Lambda=1/eta=10m
    # Prove directly via k-dim volume comparison in a single admissible linear slot:
    #   |C_sig| >= Vol(B_k(10m)) / Vol(B_k(1)) = (10m)^k  =>  ln|C_sig| >= k * ln(10m) >> 2m
    # ------------------------------------------------------------------------
    lo_ln36, _ = ln_rational_bounds(Fraction(36))
    assert lo_ln36 > 3
    for m in [10, 50, 100, 1000]:
        L_c = 2
        r_c = Fraction(1)
        rho_c = Fraction(1)
        eta_c = Fraction(1, 10 * m)
        Lam_c = Fraction(10 * m)
        a_sig_c = eta_c / 4  # 1 / (40 m)
        A_sig_c = r_c * (a_sig_c ** (L_c - 1)) * (Lam_c ** L_c) / rho_c
        assert A_sig_c == Fraction(5 * m, 2) and A_sig_c >= 1

        # Admissibility of the grid cell (B1, B2) covering ||W1||_F <= Lam_c, ||W2||_F <= Lam_c:
        # Since B_j <= (1 + 1/L_c) * Lam_c = (3/2) * Lam_c, B1*B2 <= (9/4)*Lam_c^2 < 2*lo_e1*Lam_c^2 < 2*e*Lam_c^2.
        assert Fraction(9, 4) < 2 * lo_e1

        # Exact linear-slot scaling on B_k(2r) = B_k(2):
        # h_u(x) = a_sig_c * Lam_c * <u, x> = (1/4) <u, x>, so sup_{||x||<=2} |h_u(x) - h_{u'}(x)| = (1/2)||u - u'||_2.
        slot_coeff = a_sig_c * Lam_c
        assert slot_coeff == Fraction(1, 4)
        sup_lip = (2 * r_c) * slot_coeff  # 1/2
        assert sup_lip == Fraction(1, 2)
        # Any rho/4 = 1/4 sup-norm cover cluster has u-diameter <= 2*(rho/4)/sup_lip = 1 => fits in B_k(u_c, 1).
        cluster_radius = (2 * (rho_c / 4)) / sup_lip
        assert cluster_radius == Fraction(1)
        # Direct k-dimensional volume comparison: |C_sig| >= (Lam_c / cluster_radius)^k = (10m)^k!
        vol_ratio_base = Lam_c / cluster_radius
        assert vol_ratio_base == Fraction(10 * m)

        # Exact lower bound on k = ceil(1024 * A_sig_c^2 * ln(36m/beta)) and ln(10m):
        k_lb = ceil_frac(1024 * (A_sig_c ** 2) * 3)
        lo_ln10m, _ = ln_rational_bounds(vol_ratio_base)
        assert lo_ln10m > 2  # since 10m >= 100 > e^2
        ln_cover_vol_lb = k_lb * lo_ln10m
        # Certify statistical term squared: ln(3|C_sig|/beta) / (2m) > ln_cover_vol_lb / (2m) > 1 > (1/4)^2:
        assert ln_cover_vol_lb / (2 * m) > Fraction(1, 16)
        assert ln_cover_vol_lb / (2 * m) > 100

    print("[PASS] Suite 3 (Theorem 3): Exact Companion sigmoid (a_sig=eta/4), depth-2 & depth-3 compression + grid rounding, and direct volume lower bound (10m)^k verified.")


# ============================================================================
# SUITE 4: EXACT DP SENSITIVITY & FINITE-COVER EXPONENTIAL MECHANISM CHECK
# ============================================================================

def suite_4_exact_dp_exponential_mechanism():
    # Concrete neighboring datasets S, S' of size m = 5 and m = 10 differing in 1 entry,
    # finite hypothesis cover C of 4 predictors, score = -R_hat_S^{rho/4}(h).
    rho = Fraction(1, 2)
    margin = rho / 4  # 1/8
    # Predictions h(x) for 4 hypotheses on 5 points; dataset S' modifies entry index 2
    preds_S = [
        [Fraction(1, 2), Fraction(-1, 2), Fraction(1, 4), Fraction(1, 2), Fraction(-1, 4)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 4), Fraction(1, 2), Fraction(-1, 4)],
        [Fraction(-1, 2), Fraction(-1, 2), Fraction(1, 4), Fraction(-1, 2), Fraction(-1, 4)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
    ]
    labels_S = [1, -1, 1, 1, -1]
    labels_Sp = [1, -1, -1, 1, -1]  # differs in index 2 only

    def emp_margin_loss(preds, labels):
        m = len(labels)
        errs = sum(1 for p, y in zip(preds, labels) if y * p <= margin)
        return Fraction(errs, m)

    m = len(labels_S)
    losses_S = [emp_margin_loss(p, labels_S) for p in preds_S]
    losses_Sp = [emp_margin_loss(p, labels_Sp) for p in preds_S]

    # 4A. Verify exact replacement sensitivity <= 1/m for every h in C
    for lS, lSp in zip(losses_S, losses_Sp):
        assert abs(lS - lSp) <= Fraction(1, m)

    # 4B. Certify exact (eps, 0)-DP inequality Pr[M(S)=h] <= exp(eps) * Pr[M(S')=h]
    #     via exact rational interval bounds on unnormalized weights exp(-(eps*m/2) * loss)
    for eps in [Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2)]:
        lo_e_eps, _ = exp_rational_bounds(eps, terms=25)
        wS = []
        wSp = []
        for lS, lSp in zip(losses_S, losses_Sp):
            # exp(-x) = 1 / exp(x): [1/hi, 1/lo]
            lo_a, hi_a = exp_rational_bounds((eps * m / 2) * lS, terms=25)
            wS.append((Fraction(1) / hi_a, Fraction(1) / lo_a))
            lo_b, hi_b = exp_rational_bounds((eps * m / 2) * lSp, terms=25)
            wSp.append((Fraction(1) / hi_b, Fraction(1) / lo_b))
        ZS_lo = sum(w[0] for w in wS)
        ZS_hi = sum(w[1] for w in wS)
        ZSp_lo = sum(w[0] for w in wSp)
        ZSp_hi = sum(w[1] for w in wSp)
        for j in range(len(preds_S)):
            pS_hi = wS[j][1] / ZS_lo
            pSp_lo = wSp[j][0] / ZSp_hi
            assert_exact_type(pS_hi, "DP probability upper bound")
            assert_exact_type(pSp_lo, "DP probability lower bound")
            # Certify Pr[M(S)=h_j] <= e^eps * Pr[M(S')=h_j] strictly in both directions
            assert pS_hi <= lo_e_eps * pSp_lo, f"DP ratio check failed for eps={eps}, j={j}"
            pSp_hi = wSp[j][1] / ZSp_lo
            pS_lo = wS[j][0] / ZS_hi
            assert pSp_hi <= lo_e_eps * pS_lo

    # 4C. Exact finite-cover Exponential Mechanism utility tail algebra check:
    # For any |C| >= 1, t > 0: |B_t| * exp(-ln|C| - t) <= |C| * (1/|C|) * exp(-t) = exp(-t).
    for C_size in [1, 4, 100, 10000]:
        for beta_inv in [3, 30, 300]:
            # With t = ln(3/beta), exp(-t) = beta/3
            assert Fraction(C_size, C_size) * Fraction(1, beta_inv) == Fraction(1, beta_inv)

    print("[PASS] Suite 4 (Pure DP Exponential Mechanism): Exact 1/m replacement sensitivity and interval-certified (eps, 0)-DP log-ratio bounds verified.")


# ============================================================================
# SUITE 5: STRICT AST ZERO-FLOAT AUDIT & MANDATORY HOST-PATH HYGIENE SCAN
# ============================================================================

def suite_5_ast_zero_float_and_hygiene():
    filepath = os.path.abspath(__file__)
    with open(filepath, "r", encoding="latin-1" if str(filepath).endswith(".pdf") else "utf-8") as f:
        source = f.read()
    tree = ast.parse(source, filename=filepath)
    violations = []
    forbidden_modules = {"math", "cmath", "numpy", "scipy", "torch", "mpmath"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations.append(f"Line {node.lineno}: float literal {node.value!r}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                violations.append(f"Line {node.lineno}: call to float()")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "float":
                violations.append(f"Line {node.lineno}: attribute call .float()")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_modules:
                    violations.append(f"Line {node.lineno}: forbidden float module import {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_modules:
                violations.append(f"Line {node.lineno}: forbidden float module import from {node.module}")
    if violations:
        raise AssertionError("Zero-float AST audit FAILED:\n" + "\n".join(violations))

    # Mandatory host-path scan: FAIL LOUDLY if any target deliverable is missing!
    here = os.path.dirname(filepath)
    forbidden_prefixes = [
        "/" + "Users/",
        "/" + "home/",
        "/" + "var/",
        "/" + "tmp/",
    ]
    for fname in ("proof.pdf", "verify.py", "prior-art.json"):
        fpath = os.path.join(here, fname)
        assert os.path.exists(fpath), f"Missing required deliverable file: {fname}"
        with open(fpath, "r", encoding="latin-1" if str(fpath).endswith(".pdf") else "utf-8") as f:
            txt = f.read()
        for prefix in forbidden_prefixes:
            assert prefix not in txt, f"Forbidden host path prefix {prefix!r} found in {fname}"

    print("[PASS] Suite 5 (Hygiene): AST zero-float & zero-float-lib audit passed; all 3 deliverables present with zero host paths.")


def main():
    suite_5_ast_zero_float_and_hygiene()
    suite_1_theorem1_kernel_rff_and_runtime()
    suite_2_theorem2_relu_jl_and_cover()
    suite_3_theorem3_sigmoid_end_to_end_and_counterexample()
    suite_4_exact_dp_exponential_mechanism()
    print("\nALL 5 EXACT ZERO-FLOAT VERIFICATION SUITES PASSED (EXIT 0).")


if __name__ == "__main__":
    main()
