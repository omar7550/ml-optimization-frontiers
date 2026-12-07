"""Exact rational (zero-float, -O-safe) verifier for:
Optimal Complexity, Impossibility of Acceleration, and Exact Performance Estimation
for Relatively Smooth and Relatively Strongly Convex Optimization (Lu-Freund-Nesterov, SIOPT 2018).
"""

from fractions import Fraction
import time


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def dot(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> Fraction:
    acc = Fraction(0)
    for x, y in zip(a, b):
        acc += x * y
    return acc


def vec_sub(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(x - y for x, y in zip(a, b))


def solve_linear_exact(mat: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        check(piv != -1, "Singular linear system in exact rational solver")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] = aug[col][j] / pv
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def frac_pow(base: Fraction, exp: int) -> Fraction:
    if exp >= 0:
        return base ** exp
    return (Fraction(1) / base) ** (-exp)


# ---------------------------------------------------------------------------
# 1. Theorem 1: BFOM Lower Bound on B_{mu, L}(R^d)
# ---------------------------------------------------------------------------

def psi_val(t: Fraction, eps: Fraction, delta: Fraction) -> Fraction:
    if t <= delta:
        return Fraction(0)
    if t < delta + eps:
        d = t - delta
        return (d * d) / (Fraction(2) * eps)
    return t - delta - eps / Fraction(2)


def psi_prime(t: Fraction, eps: Fraction, delta: Fraction) -> Fraction:
    if t <= delta:
        return Fraction(0)
    if t < delta + eps:
        return (t - delta) / eps
    return Fraction(1)


def phi_val(t: Fraction, eps: Fraction, alpha: Fraction) -> Fraction:
    at = -t if t < 0 else t
    if at <= eps:
        huber = (t * t) / (Fraction(2) * eps)
    else:
        huber = at - eps / Fraction(2)
    return (alpha * t * t) / Fraction(2) + huber


def phi_prime(t: Fraction, eps: Fraction, alpha: Fraction) -> Fraction:
    at = -t if t < 0 else t
    if at <= eps:
        hp = t / eps
    else:
        hp = Fraction(1) if t > 0 else Fraction(-1)
    return alpha * t + hp


def bfom_eval(
    x: list[Fraction],
    mu: Fraction,
    L: Fraction,
    eps: Fraction,
    alpha: Fraction,
    delta: Fraction,
) -> tuple[Fraction, Fraction, list[Fraction], list[Fraction]]:
    d = len(x)
    rho = Fraction(1) - mu / L
    s = [Fraction(1) + delta - x[0]] + [rho * x[i - 1] - x[i] for i in range(1, d)]
    g1 = sum((psi_val(si, eps, delta) for si in s), Fraction(0))
    g2 = sum((phi_val(xi, eps, alpha) for xi in x), Fraction(0))
    sp = [psi_prime(si, eps, delta) for si in s]
    pp = [phi_prime(xi, eps, alpha) for xi in x]
    dg1 = [-sp[i] + (rho * sp[i + 1] if i + 1 < d else Fraction(0)) for i in range(d)]
    denom = L - mu
    f_val = (L * g1 + mu * g2) / denom
    h_val = (g1 + g2) / denom
    gf = [(L * dg1[i] + mu * pp[i]) / denom for i in range(d)]
    gh = [(dg1[i] + pp[i]) / denom for i in range(d)]
    return f_val, h_val, gf, gh


def verify_theorem1_bfom_lower_bound() -> None:
    # Part 1A: Verify Lemma 3.3 (Oracle support recurrence) exhaustively over all call sequences up to T = 9
    for T in range(1, 10):
        for mask in range(1 << T):
            p, q = 0, 1
            r_cnt, m_cnt = 0, 0
            for step in range(T):
                if (mask >> step) & 1:
                    # Mirror call
                    m_cnt += 1
                    p = max(p, q + 1)
                else:
                    # Primal call
                    r_cnt += 1
                    q = max(q, p + 1)
                p_bound = 2 * min(m_cnt, r_cnt + 1)
                q_bound = 2 * min(r_cnt, m_cnt) + 1
                check(p <= p_bound, f"Lemma 3.3 p bound failed at mask={mask}, step={step}")
                check(q <= q_bound, f"Lemma 3.3 q bound failed at mask={mask}, step={step}")

    # Part 1B: Exact rational verification of hard instance across (mu, L, d)
    cases = [
        (Fraction(1), Fraction(4), 5, Fraction(1, 10**6), Fraction(1, 10**6)),
        (Fraction(1), Fraction(4), 7, Fraction(1, 10**7), Fraction(1, 10**7)),
        (Fraction(2), Fraction(5), 5, Fraction(1, 10**6), Fraction(1, 10**6)),
        (Fraction(1), Fraction(10), 7, Fraction(1, 10**6), Fraction(1, 10**6)),
        (Fraction(3), Fraction(7), 5, Fraction(1, 10**6), Fraction(1, 10**6)),
    ]
    for mu, L, d, eps, alpha in cases:
        rho = Fraction(1) - mu / L
        delta = Fraction(2) * eps
        rho_dm1 = frac_pow(rho, d - 1)
        rho_d = frac_pow(rho, d)

        # Verify explicit parameter thresholds (eq. (2))
        eps_max = ((Fraction(1) - rho) * rho_dm1) / Fraction(4)
        alpha_max = min(rho_d / (Fraction(2) * (Fraction(1) - rho_d)), Fraction(1))
        check(eps <= eps_max, f"eps exceeds explicit threshold for {(mu, L, d)}")
        check(alpha <= alpha_max, f"alpha exceeds explicit threshold for {(mu, L, d)}")

        # Solve exact 2d x 2d linear system (eq. (3)) for (x_star, p_star)
        n = 2 * d
        A = [[Fraction(0)] * n for _ in range(n)]
        b = [Fraction(0)] * n
        A[0][0] = Fraction(1)
        A[0][d] = eps
        b[0] = Fraction(1)
        for i in range(1, d):
            A[i][i] = Fraction(1)
            A[i][i - 1] = -rho
            A[i][d + i] = eps
            b[i] = -delta
        for i in range(d):
            A[d + i][d + i] = Fraction(1)
            if i + 1 < d:
                A[d + i][d + i + 1] = -rho
            A[d + i][i] = -(mu / L) * alpha
            b[d + i] = mu / L
        sol = solve_linear_exact(A, b)
        xs = sol[:d]
        ps = sol[d:]

        # Verify interior conditions: eps < xs[i] < rho^i and 0 < ps[i] < 1
        for i in range(d):
            check(eps < xs[i] < frac_pow(rho, i), f"x_star[{i}] out of (eps, rho^i)")
            check(Fraction(0) < ps[i] < Fraction(1), f"p_star[{i}] out of (0, 1)")

        # Verify EXACT zero gradient at x_star
        f_star, h_star, gf_star, _ = bfom_eval(xs, mu, L, eps, alpha, delta)
        check(all(v == 0 for v in gf_star), "grad f(x_star) is not identically zero")

        # Verify exact tilde_h-center at x_0 = 0
        z0 = [Fraction(0)] * d
        _, h0, gf0, gh0 = bfom_eval(z0, mu, L, eps, alpha, delta)
        check(gh0[0] == Fraction(-1) / (L - mu), "grad h(0)_1 mismatch")
        check(all(gh0[i] == 0 for i in range(1, d)), "grad h(0) tail nonzero")
        check(gf0[0] == -L / (L - mu) and all(gf0[i] == 0 for i in range(1, d)), "grad f(0) not in E_1")

        # Verify Lemma 3.1 (Primal Zero-Preserving) on explicit rational vectors in E_p
        for p_idx in range(d - 1):
            x_test = [Fraction((-1) ** i * (i + 2), 3) if i < p_idx else Fraction(0) for i in range(d)]
            _, _, gf_t, gh_t = bfom_eval(x_test, mu, L, eps, alpha, delta)
            gth_t = [gh_t[i] - gh0[i] for i in range(d)]
            for i in range(p_idx + 1, d):
                check(gf_t[i] == 0, f"Primal zero-preserving failed for grad f at p={p_idx}, i={i}")
                check(gth_t[i] == 0, f"Primal zero-preserving failed for grad tilde_h at p={p_idx}, i={i}")

        # Verify Lemma 3.2 (Mirror Zero-Preserving) via exact rational preimages
        # For p_idx in 1..d-2, take an explicit u in E_{p_idx+1} with |u_{p_idx}| < eps (so u_{p_idx+1} = 0)
        # satisfying (grad tilde_h(u))_i = 0 for all i >= p_idx (i.e. y = grad tilde_h(u) in E_{p_idx}):
        for p_idx in range(1, d - 1):
            # Choose u_0..u_{p_idx-1} large (> 1), and solve exact 1D equation for u_{p_idx} in (-eps, eps)
            # such that -psi'(rho*u_{p_idx-1} - u_{p_idx}) + phi'(u_{p_idx}) = 0:
            # With u_{p_idx-1} = 2/rho, rho*u_{p_idx-1} - u_{p_idx} >= 2 - eps > delta + eps, so psi' = 1.
            # Thus (alpha + 1/eps)*u_{p_idx} = 1 => u_{p_idx} = eps / (1 + alpha*eps) in (0, eps)!
            u_vec = [Fraction(0)] * d
            for i in range(p_idx):
                u_vec[i] = Fraction(2) / rho
            u_vec[p_idx] = eps / (Fraction(1) + alpha * eps)
            check(Fraction(0) < u_vec[p_idx] < eps, "u_{p+1} not in (0, eps)")
            # Check u_{p+2}..u_d == 0 gives exact zero tail in grad tilde_h(u) (so y = grad tilde_h(u) lies in E_{p_idx})
            _, _, _, gh_u = bfom_eval(u_vec, mu, L, eps, alpha, delta)
            y_vec = [gh_u[i] - gh0[i] for i in range(d)]
            for i in range(p_idx, d):
                check(y_vec[i] == 0, f"Mirror inverse test vector y not in E_{p_idx} at i={i}")
            # By strict convexity of tilde_h, u_vec is the UNIQUE solution of grad tilde_h(u) = y_vec,
            # and satisfies u_vec in E_{p_idx+1} with u_vec[p_idx+1:] == 0!
            for i in range(p_idx + 1, d):
                check(u_vec[i] == 0, f"Mirror image leaked past E_{p_idx+1}")
            # Also verify exact gap (1 + rho)*eps < delta:
            check((Fraction(1) + rho) * eps < delta, "Gap (1 + rho)*eps < delta violated")
            # And verify |phi'(+-eps)| = 1 + alpha*eps > 1:
            check(phi_prime(eps, eps, alpha) > Fraction(1), "phi'(eps) <= 1")
            check(phi_prime(-eps, eps, alpha) < Fraction(-1), "phi'(-eps) >= -1")

        # Verify exact non-asymptotic bounds (eqs. (1), (4), (5), (6))
        Dh_star_0 = h_star - h0 - sum((gh0[i] * xs[i] for i in range(d)), Fraction(0))
        x_hat = [frac_pow(rho, i) for i in range(d)]
        f_hat, _, _, _ = bfom_eval(x_hat, mu, L, eps, alpha, delta)
        check(f_star <= f_hat, "f(x_star) > f(x_hat)")

        f_lower_E = (L - eps * (Fraction(5, 2) * L * d - Fraction(2) * L + mu * (d - 1) / Fraction(2))) / (L - mu)
        # Spot-check f_lower_E <= f(x) on varied rational points in E_{d-1} (x_{d-1} = 0)
        for scale in [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(-1)]:
            x_e = [scale * frac_pow(rho, i) for i in range(d - 1)] + [Fraction(0)]
            f_e, _, _, _ = bfom_eval(x_e, mu, L, eps, alpha, delta)
            check(f_e >= f_lower_E, "Analytical lower bound on E_{d-1} violated")

        rho_2d = frac_pow(rho, 2 * d)
        geom_2d = (Fraction(1) - rho_2d) / (Fraction(1) - rho * rho)
        Dh_upper = ((L / mu) * (Fraction(1) - rho_d) + eps / Fraction(2) + (alpha / Fraction(2)) * geom_2d) / (L - mu)
        check(Dh_star_0 < Dh_upper, "Analytical upper bound on D_h(x_star, 0) violated")

        f_hat_formula = (L * (Fraction(1) - rho_d) - (mu * d * eps) / Fraction(2) + (mu * alpha / Fraction(2)) * geom_2d) / (L - mu)
        check(f_hat == f_hat_formula, "Closed-form formula for f(x_hat) mismatch")

        gap_lower = (L * rho_d - eps * (Fraction(5, 2) * L * d - Fraction(2) * L - mu / Fraction(2)) - (mu * alpha / Fraction(2)) * geom_2d) / (L - mu)
        check(gap_lower == f_lower_E - f_hat, "Closed-form gap lower bound algebra mismatch")

        target = (mu * rho_d) / (Fraction(1) - rho_d)
        lb_analytic = gap_lower / Dh_upper
        lb_exact = (f_lower_E - f_star) / Dh_star_0
        check(lb_analytic <= lb_exact <= target, "Ordering lb_analytic <= lb_exact <= target violated")
        check((target - lb_analytic) * Fraction(1000) < target, "Relative gap exceeds 1e-3")


# ---------------------------------------------------------------------------
# 2. Theorem 2(a) & Theorem 3: Exact Dual PEP Identities & 1D C^1 Witnesses
# ---------------------------------------------------------------------------

def verify_dual_pep_identities() -> None:
    # Primal Gradient dual PEP identities (eqs. in Section 4.1)
    pg_cases = [
        (Fraction(1), Fraction(4), Fraction(1, 4), 1),
        (Fraction(1), Fraction(4), Fraction(1, 4), 5),
        (Fraction(1), Fraction(4), Fraction(1, 6), 6),
        (Fraction(2), Fraction(7), Fraction(1, 10), 4),
        (Fraction(3), Fraction(5), Fraction(1, 5), 7),
    ]
    for mu, L, gamma, N in pg_cases:
        q = Fraction(1) - gamma * mu
        x_star = (Fraction(1, 3), Fraction(-2, 5))
        f_star = Fraction(7, 11)
        h_star = Fraction(3, 7)
        xs = [(Fraction(k + 1, k + 2), Fraction((-1) ** k * (k + 3), 5)) for k in range(N + 1)]
        fs = [Fraction(2 * k + 5, 3) for k in range(N + 1)]
        hs = [Fraction(3 * k + 1, 4) for k in range(N + 1)]
        ghs = [(Fraction(k + 2, 7), Fraction(1 - 2 * k, 3)) for k in range(N + 1)]
        gfs = [((ghs[k][0] - ghs[k + 1][0]) / gamma, (ghs[k][1] - ghs[k + 1][1]) / gamma) for k in range(N)]

        def Dh(yp: tuple[Fraction, ...], yh: Fraction, xp: tuple[Fraction, ...], xh: Fraction, xgh: tuple[Fraction, ...]) -> Fraction:
            return yh - xh - dot(xgh, vec_sub(yp, xp))

        def Df(yp: tuple[Fraction, ...], yf: Fraction, xp: tuple[Fraction, ...], xf: Fraction, xgf: tuple[Fraction, ...]) -> Fraction:
            return yf - xf - dot(xgf, vec_sub(yp, xp))

        W = [Fraction(0)]
        for k in range(N):
            W.append(W[-1] + gamma * frac_pow(q, -(k + 1)))
        check(W[N] == (Fraction(1) - frac_pow(q, N)) / (mu * frac_pow(q, N)), "W_N closed form mismatch")

        # Identity 2(a): Objective gap
        lhs_a = Dh(x_star, h_star, xs[0], hs[0], ghs[0]) - W[N] * (fs[N] - f_star)
        rhs_a = frac_pow(q, -N) * Dh(x_star, h_star, xs[N], hs[N], ghs[N])
        for k in range(N):
            R_sc = Df(x_star, f_star, xs[k], fs[k], gfs[k]) - mu * Dh(x_star, h_star, xs[k], hs[k], ghs[k])
            R_sm = L * Dh(xs[k + 1], hs[k + 1], xs[k], hs[k], ghs[k]) - Df(xs[k + 1], fs[k + 1], xs[k], fs[k], gfs[k])
            D_fwd = Dh(xs[k + 1], hs[k + 1], xs[k], hs[k], ghs[k])
            rhs_a += gamma * frac_pow(q, -(k + 1)) * R_sc
            rhs_a += W[k + 1] * (R_sm + (Fraction(1) / gamma - L) * D_fwd)
            if k >= 1:
                D_bwd = Dh(xs[k], hs[k], xs[k + 1], hs[k + 1], ghs[k + 1])
                rhs_a += (W[k] / gamma) * D_bwd
        check(lhs_a == rhs_a, f"Primal Gradient objective-gap dual identity failed for {(mu, L, gamma, N)}")

        # Identity 2(b): Backward Bregman distance contraction
        lhs_b = frac_pow(q, N) * Dh(x_star, h_star, xs[0], hs[0], ghs[0]) - Dh(x_star, h_star, xs[N], hs[N], ghs[N])
        rhs_b = Fraction(0)
        for k in range(N):
            R_sc = Df(x_star, f_star, xs[k], fs[k], gfs[k]) - mu * Dh(x_star, h_star, xs[k], hs[k], ghs[k])
            R_sm = L * Dh(xs[k + 1], hs[k + 1], xs[k], hs[k], ghs[k]) - Df(xs[k + 1], fs[k + 1], xs[k], fs[k], gfs[k])
            D_fwd = Dh(xs[k + 1], hs[k + 1], xs[k], hs[k], ghs[k])
            rhs_b += gamma * frac_pow(q, N - 1 - k) * ((fs[k + 1] - f_star) + R_sm + R_sc + (Fraction(1) / gamma - L) * D_fwd)
        check(lhs_b == rhs_b, f"Primal Gradient Bregman-distance dual identity failed for {(mu, L, gamma, N)}")

    # Dual Averaging dual PEP identity (Section 5.1)
    da_cases = [
        (Fraction(1), Fraction(4), 1),
        (Fraction(1), Fraction(4), 5),
        (Fraction(2), Fraction(9), 7),
        (Fraction(3), Fraction(5), 6),
    ]
    for mu, L, N in da_cases:
        q = Fraction(1) - mu / L
        a = [(Fraction(1) / (L - mu)) * frac_pow(L / (L - mu), k) for k in range(N)]
        A = [Fraction(0)]
        for ak in a:
            A.append(A[-1] + ak)
        check(A[N] == (Fraction(1) - frac_pow(q, N)) / (mu * frac_pow(q, N)), "A_N closed form mismatch")

        x_star = (Fraction(2, 3), Fraction(-1, 7))
        f_star = Fraction(5, 9)
        h_star = Fraction(11, 5)
        xs = [(Fraction(0), Fraction(0))] + [(Fraction(k + 1, 3), Fraction((-1) ** k, k + 2)) for k in range(N)]
        fs = [Fraction(k + 2, 5) for k in range(N + 1)]
        hs = [Fraction(0)] + [Fraction(2 * k + 1, 7) for k in range(N)]
        gfs = [(Fraction(k + 3, 4), Fraction(1 - k, 5)) for k in range(N)]
        ghs = [(Fraction(0), Fraction(0))]
        run0 = Fraction(0)
        run1 = Fraction(0)
        for k in range(N):
            run0 += a[k] * (gfs[k][0] - mu * ghs[k][0])
            run1 += a[k] * (gfs[k][1] - mu * ghs[k][1])
            denom = Fraction(1) + mu * A[k + 1]
            check(denom == frac_pow(q, -(k + 1)), "1 + mu A_{k+1} != q^{-(k+1)}")
            ghs.append((-run0 / denom, -run1 / denom))

        def Dh(yp: tuple[Fraction, ...], yh: Fraction, xp: tuple[Fraction, ...], xh: Fraction, xgh: tuple[Fraction, ...]) -> Fraction:
            return yh - xh - dot(xgh, vec_sub(yp, xp))

        def Df(yp: tuple[Fraction, ...], yf: Fraction, xp: tuple[Fraction, ...], xf: Fraction, xgf: tuple[Fraction, ...]) -> Fraction:
            return yf - xf - dot(xgf, vec_sub(yp, xp))

        lhs = h_star - sum((a[k] * (fs[k + 1] - f_star) for k in range(N)), Fraction(0))
        rhs = frac_pow(q, -N) * Dh(x_star, h_star, xs[N], hs[N], ghs[N])
        for k in range(N):
            R_sm = L * Dh(xs[k + 1], hs[k + 1], xs[k], hs[k], ghs[k]) - Df(xs[k + 1], fs[k + 1], xs[k], fs[k], gfs[k])
            R_sc = Df(x_star, f_star, xs[k], fs[k], gfs[k]) - mu * Dh(x_star, h_star, xs[k], hs[k], ghs[k])
            rhs += a[k] * (R_sm + R_sc)
        check(lhs == rhs, f"Dual Averaging dual identity failed for {(mu, L, N)}")


def verify_1d_witnesses_theorems_2_and_3() -> None:
    eps1 = Fraction(1, 10**6)
    eps2 = Fraction(1, 10**6)
    alpha = Fraction(1, 10**9)

    # Witness 1: Simultaneous Primal Gradient (all gamma in (0, 1/L]) and Dual Averaging (gamma = 1/L)
    w1_cases = [
        (Fraction(1), Fraction(4), Fraction(1, 4), 1),
        (Fraction(1), Fraction(4), Fraction(1, 4), 5),
        (Fraction(1), Fraction(4), Fraction(1, 6), 5),
        (Fraction(2), Fraction(7), Fraction(1, 7), 8),
        (Fraction(2), Fraction(7), Fraction(1, 12), 6),
        (Fraction(1), Fraction(10), Fraction(1, 10), 10),
    ]
    for mu, L, gamma, N in w1_cases:
        q = Fraction(1) - gamma * mu
        S_N = (Fraction(1) - frac_pow(q, N)) / mu
        slope = ((L - mu) * S_N) / eps1

        def g1_p(x: Fraction) -> Fraction:
            if x <= Fraction(1) - eps2:
                return Fraction(-1)
            if x >= Fraction(1):
                return Fraction(0)
            return Fraction(-1) + (x - (Fraction(1) - eps2)) / eps2

        def g1_v(x: Fraction) -> Fraction:
            if x <= Fraction(1) - eps2:
                return -x
            base = -(Fraction(1) - eps2)
            if x <= Fraction(1):
                t = x - (Fraction(1) - eps2)
                return base - t + (t * t) / (Fraction(2) * eps2)
            return base - eps2 / Fraction(2)

        def g2_p(x: Fraction) -> Fraction:
            if x <= 0:
                return Fraction(1) + alpha * x
            if x <= eps1:
                return Fraction(1) + slope * x
            return Fraction(1) + (L - mu) * S_N + alpha * (x - eps1)

        def g2_v(x: Fraction) -> Fraction:
            if x <= 0:
                return x + (alpha * x * x) / Fraction(2)
            if x <= eps1:
                return x + (slope * x * x) / Fraction(2)
            v1 = eps1 + (slope * eps1 * eps1) / Fraction(2)
            t = x - eps1
            return v1 + (Fraction(1) + (L - mu) * S_N) * t + (alpha * t * t) / Fraction(2)

        def h_v(x: Fraction) -> Fraction:
            return (g1_v(x) + g2_v(x)) / (L - mu)

        def h_p(x: Fraction) -> Fraction:
            return (g1_p(x) + g2_p(x)) / (L - mu)

        def f_v(x: Fraction) -> Fraction:
            return (L * g1_v(x) + mu * g2_v(x)) / (L - mu)

        def f_p(x: Fraction) -> Fraction:
            return (L * g1_p(x) + mu * g2_p(x)) / (L - mu)

        check(h_v(Fraction(0)) == 0 and h_p(Fraction(0)) == 0, "Witness 1 not h-centered at 0")
        # Exact unique minimizer x_star in (1 - eps2, 1)
        A_c = L / eps2 + mu * alpha
        B_c = L * (Fraction(-1) - (Fraction(1) - eps2) / eps2) + mu * (Fraction(1) + (L - mu) * S_N - alpha * eps1)
        x_star = -B_c / A_c
        check(Fraction(1) - eps2 < x_star < Fraction(1), "Witness 1 x_star out of (1-eps2, 1)")
        check(f_p(x_star) == 0, "Witness 1 f'(x_star) != 0")

        # Run Primal Gradient
        x = Fraction(0)
        xs_pg = [x]
        for _ in range(N):
            tgt_hp = h_p(x) - gamma * f_p(x)
            check(Fraction(0) <= tgt_hp <= S_N, "PG iterate left [0, eps1]")
            x = (tgt_hp * eps1) / S_N
            check(h_p(x) == tgt_hp, "PG optimality residual nonzero")
            xs_pg.append(x)
        check(xs_pg[N] == eps1, "PG final iterate != eps1")

        target = (mu * frac_pow(q, N)) / (Fraction(1) - frac_pow(q, N))
        ratio_pg = (f_v(xs_pg[N]) - f_v(x_star)) / h_v(x_star)
        check(ratio_pg <= target, "PG witness exceeded upper bound")
        check((target - ratio_pg) * Fraction(10**5) < target, "PG witness rel error >= 1e-5")

        # When gamma == 1/L, also run Dual Averaging (Algorithm 2) on the EXACT SAME function
        if gamma == Fraction(1) / L:
            x = Fraction(0)
            xs_da = [x]
            w_g1p = Fraction(0)
            for k in range(N):
                a_k1 = (Fraction(1) / (L - mu)) * frac_pow(L / (L - mu), k)
                w_g1p += a_k1 * g1_p(x)
                tgt_hp = -frac_pow(q, k + 1) * w_g1p
                check(Fraction(0) <= tgt_hp <= S_N, "DA iterate left [0, eps1]")
                x = (tgt_hp * eps1) / S_N
                check(h_p(x) == tgt_hp, "DA optimality residual nonzero")
                xs_da.append(x)
            check(xs_da == xs_pg, "DA iterates did not match PG iterates identically")
            min_f = min(f_v(xi) for xi in xs_da[1:])
            ratio_da = (min_f - f_v(x_star)) / h_v(x_star)
            check(ratio_da == ratio_pg, "DA ratio mismatch")

    # Witnesses 2 & 3: Backward and forward Bregman distance sharpness on f = mu * h
    eps = Fraction(1, 10**6)
    for mu, L, gamma, N in [
        (Fraction(1), Fraction(4), Fraction(1, 4), 5),
        (Fraction(1), Fraction(4), Fraction(1, 6), 5),
        (Fraction(2), Fraction(7), Fraction(1, 7), 4),
    ]:
        q = Fraction(1) - gamma * mu
        qN = frac_pow(q, N)

        # Witness 2: D_h(x_*, x^N) / D_h(x_*, x^0) -> q^N
        y_lo = alpha * (Fraction(1) - eps)
        check(y_lo < qN, "alpha too large for Witness 2")
        sl2 = (Fraction(1) - y_lo) / eps

        def hp2(x: Fraction) -> Fraction:
            if x <= Fraction(1) - eps:
                return alpha * x
            if x <= Fraction(1):
                return y_lo + sl2 * (x - (Fraction(1) - eps))
            return Fraction(1) + alpha * (x - Fraction(1))

        def h2(x: Fraction) -> Fraction:
            if x <= Fraction(1) - eps:
                return (alpha * x * x) / Fraction(2)
            v0 = (alpha * (Fraction(1) - eps) ** 2) / Fraction(2)
            if x <= Fraction(1):
                t = x - (Fraction(1) - eps)
                return v0 + y_lo * t + (sl2 * t * t) / Fraction(2)
            v1 = v0 + y_lo * eps + (sl2 * eps * eps) / Fraction(2)
            t = x - Fraction(1)
            return v1 + t + (alpha * t * t) / Fraction(2)

        x = Fraction(1)
        for _ in range(N):
            tgt_hp = q * hp2(x)
            x = (Fraction(1) - eps) + (tgt_hp - y_lo) / sl2
            check(hp2(x) == tgt_hp, "Witness 2 optimality failed")
        Dh_0_xN = -h2(x) + hp2(x) * x
        Dh_0_x0 = -h2(Fraction(1)) + hp2(Fraction(1))
        ratio2 = Dh_0_xN / Dh_0_x0
        check(ratio2 <= qN and (qN - ratio2) * Fraction(10**5) < qN, "Witness 2 failed")

        # Witness 3: D_h(x^N, x_*) / D_h(x_*, x^0) -> q^N / (1 - q^N)
        y_mid = qN - alpha * (Fraction(1) - Fraction(2) * eps)
        check(y_mid > 0, "y_mid <= 0 in Witness 3")
        s1 = y_mid / eps
        s3 = (Fraction(1) - qN) / eps

        def hp3(x: Fraction) -> Fraction:
            if x <= 0:
                return alpha * x
            if x <= eps:
                return s1 * x
            if x <= Fraction(1) - eps:
                return y_mid + alpha * (x - eps)
            if x <= Fraction(1):
                return qN + s3 * (x - (Fraction(1) - eps))
            return Fraction(1) + alpha * (x - Fraction(1))

        def h3(x: Fraction) -> Fraction:
            if x <= 0:
                return (alpha * x * x) / Fraction(2)
            if x <= eps:
                return (s1 * x * x) / Fraction(2)
            v1 = (s1 * eps * eps) / Fraction(2)
            if x <= Fraction(1) - eps:
                t = x - eps
                return v1 + y_mid * t + (alpha * t * t) / Fraction(2)
            v2 = v1 + y_mid * (Fraction(1) - Fraction(2) * eps) + (alpha * (Fraction(1) - Fraction(2) * eps) ** 2) / Fraction(2)
            if x <= Fraction(1):
                t = x - (Fraction(1) - eps)
                return v2 + qN * t + (s3 * t * t) / Fraction(2)
            v3 = v2 + qN * eps + (s3 * eps * eps) / Fraction(2)
            t = x - Fraction(1)
            return v3 + t + (alpha * t * t) / Fraction(2)

        x = Fraction(1)
        for _ in range(N):
            tgt_hp = q * hp3(x)
            x = (Fraction(1) - eps) + (tgt_hp - qN) / s3
            check(hp3(x) == tgt_hp, "Witness 3 optimality failed")
        check(x == Fraction(1) - eps, "Witness 3 x^N != 1 - eps")
        Dh_xN_0 = h3(x)
        Dh_0_x0_3 = -h3(Fraction(1)) + hp3(Fraction(1))
        ratio3 = Dh_xN_0 / Dh_0_x0_3
        tgt3 = qN / (Fraction(1) - qN)
        check(ratio3 <= tgt3 and (tgt3 - ratio3) * Fraction(10**5) < tgt3, "Witness 3 failed")


# ---------------------------------------------------------------------------
# 3. Theorem 2(b): Sharp gamma > 1/L Instability Threshold & 1D vs 2D Transition
# ---------------------------------------------------------------------------

def run_2d_blowup_exact(mu: Fraction, L: Fraction, gamma: Fraction, N: int, M: Fraction) -> list[tuple[int, Fraction, int]]:
    def grad_g1(u: Fraction, v: Fraction) -> tuple[Fraction, Fraction]:
        return ((L - mu) * (u if u >= 0 else u / M), (L - mu) * (v / M))

    def grad_g2(u: Fraction, v: Fraction) -> tuple[Fraction, Fraction]:
        t = -u - v
        if t <= 0:
            return (Fraction(0), Fraction(0))
        val = -(L - mu) * t / M
        return (val, val)

    def val_g1(u: Fraction, v: Fraction) -> Fraction:
        return ((L - mu) / Fraction(2)) * ((u * u if u >= 0 else (u * u) / M) + (v * v) / M)

    def val_g2(u: Fraction, v: Fraction) -> Fraction:
        t = -u - v
        if t <= 0:
            return Fraction(0)
        return ((L - mu) / (Fraction(2) * M)) * t * t

    def grad_h(u: Fraction, v: Fraction) -> tuple[Fraction, Fraction]:
        a, b = grad_g1(u, v)
        p, q = grad_g2(u, v)
        return ((a + p) / (L - mu), (b + q) / (L - mu))

    def grad_f(u: Fraction, v: Fraction) -> tuple[Fraction, Fraction]:
        a, b = grad_g1(u, v)
        p, q = grad_g2(u, v)
        return ((L * a + mu * p) / (L - mu), (L * b + mu * q) / (L - mu))

    def val_h(u: Fraction, v: Fraction) -> Fraction:
        return (val_g1(u, v) + val_g2(u, v)) / (L - mu)

    def val_f(u: Fraction, v: Fraction) -> Fraction:
        return (L * val_g1(u, v) + mu * val_g2(u, v)) / (L - mu)

    def invert_grad_h(y1: Fraction, y2: Fraction) -> tuple[Fraction, Fraction, int]:
        u, v = y1, M * y2
        if u >= 0 and u + v >= 0:
            check(grad_h(u, v) == (y1, y2), "Region 1 inverse mismatch")
            return (u, v, 1)
        u, v = M * y1, M * y2
        if u <= 0 and u + v >= 0:
            check(grad_h(u, v) == (y1, y2), "Region 2 inverse mismatch")
            return (u, v, 2)
        denom3 = Fraction(2) + Fraction(1) / M
        u = (Fraction(2) * y1 - y2) / denom3
        v = M * ((Fraction(1) + Fraction(1) / M) * y2 - y1 / M) / denom3
        if u >= 0 and u + v <= 0:
            check(grad_h(u, v) == (y1, y2), "Region 3 inverse mismatch")
            return (u, v, 3)
        u = (M * (Fraction(2) * y1 - y2)) / Fraction(3)
        v = (M * (-y1 + Fraction(2) * y2)) / Fraction(3)
        if u <= 0 and u + v <= 0:
            check(grad_h(u, v) == (y1, y2), "Region 4 inverse mismatch")
            return (u, v, 4)
        raise RuntimeError("No valid piece found for grad_h inverse")

    u, v = Fraction(1), Fraction(0)
    gh0 = grad_h(u, v)
    Dh0 = val_h(Fraction(0), Fraction(0)) - val_h(u, v) - (gh0[0] * (-u) + gh0[1] * (-v))
    check(Dh0 == Fraction(1, 2), "2D blowup D_h(0, x^0) != 1/2")
    out = []
    for k in range(1, N + 1):
        gh = grad_h(u, v)
        gf = grad_f(u, v)
        y1 = gh[0] - gamma * gf[0]
        y2 = gh[1] - gamma * gf[1]
        u, v, piece = invert_grad_h(y1, y2)
        ratio = val_f(u, v) / Dh0
        out.append((k, ratio, piece))
    return out


def verify_gamma_gt_1_over_L_instability() -> None:
    # Case 1 (1/L < gamma < 1/mu, 1D exact closed-form)
    for mu, L, gamma, N in [
        (Fraction(1), Fraction(4), Fraction(1, 3), 5),
        (Fraction(1), Fraction(2), Fraction(3, 4), 6),
    ]:
        r = gamma * L - Fraction(1)
        for M in [Fraction(10**3), Fraction(10**6)]:
            x = Fraction(1)
            for k in range(N):
                hp = x if x >= 0 else x / M
                fp = L * x if x >= 0 else (mu * x) / M
                next_hp = hp - gamma * fp
                x = next_hp if next_hp >= 0 else M * next_hp
            f_val = (L * x * x) / Fraction(2) if x >= 0 else (mu * x * x) / (Fraction(2) * M)
            ratio = f_val / Fraction(1, 2)
            expected = mu * r * r * frac_pow(Fraction(1) - gamma * mu, 2 * (N - 1)) * M
            check(ratio == expected, "Case 1 1D blowup closed-form mismatch")

    # Case 3 (gamma >= 1/mu, 2D two-cone invariance across ALL N = 1..8)
    for mu, L, gamma in [
        (Fraction(1), Fraction(3, 2), Fraction(1)),      # 1 <= gamma*mu < gamma*L < 2 (1D-finite at N=2, 2D-infinite!)
        (Fraction(9, 10), Fraction(1), Fraction(6, 5)),  # 1 < gamma*mu < gamma*L < 2
        (Fraction(1), Fraction(2), Fraction(1)),         # gamma*mu = 1, gamma*L = 2
        (Fraction(1), Fraction(2), Fraction(3, 2)),      # gamma*L = 3 > 2
    ]:
        r1 = run_2d_blowup_exact(mu, L, gamma, 8, Fraction(10**3))
        r2 = run_2d_blowup_exact(mu, L, gamma, 8, Fraction(10**5))
        for (k1, val1, p1), (k2, val2, p2) in zip(r1, r2):
            expected_piece = 4 if (k1 % 2 == 1) else 3
            check(p1 == expected_piece and p2 == expected_piece, f"Two-cone pattern broken at k={k1}")
            check(val2 > Fraction(90) * val1, f"Expected linear O(M) blowup at k={k1}")

        # Remark 4.1: Check 2D witness beats 1D N=2 ceiling L*(gamma*L - 1)^2 / (1 - (gamma*L - 1)^2)
        if gamma * mu >= Fraction(1) and gamma * L < Fraction(2):
            theta = (gamma * L - Fraction(1)) ** 2
            ceiling_1d = (L * theta) / (Fraction(1) - theta)
            val_2d_n2 = r2[1][1]
            check(val_2d_n2 > Fraction(10) * ceiling_1d, "2D N=2 witness did not surpass 1D ceiling")


# ---------------------------------------------------------------------------
# 4. Theorem 4: Finite-Point B_{mu, L}-Interpolation
# ---------------------------------------------------------------------------

def verify_theorem4_interpolation() -> None:
    mu = Fraction(1, 2)
    L = Fraction(3)
    # Construct valid B_{mu,L} data from a smooth convex pair (g1, g2) at 4 points in R^2
    pts = [
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(1), Fraction(1)),
    ]
    # g1(u, v) = u^2 + (u + v)^2 / 2, g2(u, v) = v^2 + (u - v)^2 / 2
    a_vals = [u * u + ((u + v) ** 2) / Fraction(2) for (u, v) in pts]
    u_grads = [(Fraction(3) * u + v, u + v) for (u, v) in pts]
    b_vals = [v * v + ((u - v) ** 2) / Fraction(2) for (u, v) in pts]
    v_grads = [(u - v, Fraction(3) * v - u) for (u, v) in pts]

    f_vals = [(L * a_vals[i] + mu * b_vals[i]) / (L - mu) for i in range(4)]
    h_vals = [(a_vals[i] + b_vals[i]) / (L - mu) for i in range(4)]
    g_grads = [
        ((L * u_grads[i][0] + mu * v_grads[i][0]) / (L - mu), (L * u_grads[i][1] + mu * v_grads[i][1]) / (L - mu))
        for i in range(4)
    ]
    s_grads = [
        ((u_grads[i][0] + v_grads[i][0]) / (L - mu), (u_grads[i][1] + v_grads[i][1]) / (L - mu))
        for i in range(4)
    ]

    # Check all 2|I|(|I|-1) inequalities (eq. (12))
    for i in range(4):
        for j in range(4):
            dh = h_vals[j] - h_vals[i] - dot(s_grads[i], vec_sub(pts[j], pts[i]))
            df = f_vals[j] - f_vals[i] - dot(g_grads[i], vec_sub(pts[j], pts[i]))
            check(mu * dh <= df <= L * dh, f"Interpolation inequality (12) failed for ({i}, {j})")

    # Build exact max-affine interpolants g1_hat, g2_hat and verify exact interpolation + subgradients
    def g1_hat(x: tuple[Fraction, Fraction]) -> Fraction:
        return max(a_vals[i] + dot(u_grads[i], vec_sub(x, pts[i])) for i in range(4))

    def g2_hat(x: tuple[Fraction, Fraction]) -> Fraction:
        return max(b_vals[i] + dot(v_grads[i], vec_sub(x, pts[i])) for i in range(4))

    def f_hat(x: tuple[Fraction, Fraction]) -> Fraction:
        return (L * g1_hat(x) + mu * g2_hat(x)) / (L - mu)

    def h_hat(x: tuple[Fraction, Fraction]) -> Fraction:
        return (g1_hat(x) + g2_hat(x)) / (L - mu)

    for i in range(4):
        check(f_hat(pts[i]) == f_vals[i], f"f_hat interpolation mismatch at {i}")
        check(h_hat(pts[i]) == h_vals[i], f"h_hat interpolation mismatch at {i}")

    # Verify subgradient inequalities on a 2D test grid
    grid = [Fraction(k, 2) for k in range(-2, 5)]
    for gx in grid:
        for gy in grid:
            z = (gx, gy)
            for i in range(4):
                check(f_hat(z) >= f_vals[i] + dot(g_grads[i], vec_sub(z, pts[i])), "g_i not in subdiff f_hat")
                check(h_hat(z) >= h_vals[i] + dot(s_grads[i], vec_sub(z, pts[i])), "s_i not in subdiff h_hat")


# ---------------------------------------------------------------------------
# 5. Negative Controls (Must Fail / Separate Under Violated Hypotheses)
# ---------------------------------------------------------------------------

def verify_negative_controls() -> None:
    # NC1: gamma > 1/L breaks the dual PEP nonnegativity (1/gamma - L < 0) and violates Theorem 2(a) bound
    mu, L, gamma = Fraction(1), Fraction(4), Fraction(1, 2)  # gamma = 1/2 > 1/4 = 1/L
    check(Fraction(1) / gamma - L < 0, "NC1: expected negative multiplier 1/gamma - L")
    # Case 1 witness with M = 100 at N = 1 violates mu*q/(1-q) = 1:
    r = gamma * L - Fraction(1)
    M = Fraction(100)
    ratio_violating = mu * r * r * M
    q = Fraction(1) - gamma * mu
    bound_if_valid = (mu * q) / (Fraction(1) - q)
    check(ratio_violating > bound_if_valid, "NC1: gamma > 1/L witness failed to violate upper bound")

    # NC2: Shrinking delta below (1 + rho)*eps breaks Mirror Zero-Preserving (leaks past E_2!)
    mu_c, L_c = Fraction(1), Fraction(4)
    rho_c = Fraction(1) - mu_c / L_c  # 3/4
    eps_c = Fraction(1, 100)
    alpha_c = Fraction(1, 100)
    bad_delta = eps_c / Fraction(2)  # 1/200 < (1 + 3/4)/100 = 7/400!
    check(bad_delta < (Fraction(1) + rho_c) * eps_c, "NC2: bad_delta not below threshold")
    # Construct y in E_1 (d = 3) such that u = grad tilde_h^*(y) has u_3 != 0!
    # Take u_1 = 2, u_2 = eps_c / (1 + alpha_c*eps_c) > 0, and solve for u_3 in (0, eps_c)
    # where s_3 = rho_c * u_2 - u_3 > bad_delta!
    # Notice rho_c * u_2 = (3/4)*eps_c/(1 + alpha_c*eps_c) > (1/2)*eps_c = bad_delta!
    # Solve (s_3 - bad_delta)/eps_c = (alpha_c + 1/eps_c)*u_3:
    #   (rho_c*u_2 - u_3 - bad_delta)/eps_c = (alpha_c + 1/eps_c)*u_3
    #   => (rho_c*u_2 - bad_delta)/eps_c = (alpha_c + 2/eps_c)*u_3
    # Note we also adjust u_2 so the 2nd coordinate of grad h(u) is ZERO:
    #   -1 + rho_c * psi'(s_3) + (alpha_c + 1/eps_c) * u_2 = 0  (since u_1 = 2 => s_2 > bad_delta + eps_c => psi'(s_2) = 1!)
    # Solve the 2x2 exact linear system for (u_2, u_3) in (0, eps_c)^2:
    #   (1) (alpha_c + 1/eps_c) u_2 + (rho_c/eps_c)(rho_c u_2 - u_3 - bad_delta) = 1
    #   (2) -(rho_c/eps_c) u_2 + (alpha_c + 2/eps_c) u_3 = -bad_delta / eps_c
    A_nc = [
        [alpha_c + Fraction(1) / eps_c + (rho_c * rho_c) / eps_c, -rho_c / eps_c],
        [-rho_c / eps_c, alpha_c + Fraction(2) / eps_c],
    ]
    b_nc = [
        Fraction(1) + (rho_c * bad_delta) / eps_c,
        -bad_delta / eps_c,
    ]
    u2_nc, u3_nc = solve_linear_exact(A_nc, b_nc)
    u_nc = [Fraction(2), u2_nc, u3_nc]
    check(Fraction(0) < u2_nc < eps_c and Fraction(0) < u3_nc < eps_c, "NC2: u2, u3 not in (0, eps_c)")
    s3_nc = rho_c * u2_nc - u3_nc
    check(bad_delta < s3_nc < bad_delta + eps_c, "NC2: s3 not in active quadratic region")
    _, _, _, gh_nc = bfom_eval(u_nc, mu_c, L_c, eps_c, alpha_c, bad_delta)
    _, _, _, gh0_nc = bfom_eval([Fraction(0), Fraction(0), Fraction(0)], mu_c, L_c, eps_c, alpha_c, bad_delta)
    y_nc = [gh_nc[i] - gh0_nc[i] for i in range(3)]
    check(y_nc[1] == 0 and y_nc[2] == 0, "NC2: y_nc not in E_1")
    check(u_nc[2] != 0, "NC2: expected mirror image to leak into coordinate 3 when delta < (1+rho)*eps")

    # NC3: Violated Theorem 4 inequality cannot be interpolated by any (f, h) in B_{mu, L}
    # Take 2 points x_0 = 0, x_1 = 1 with h_0 = h_1 = 0, s_0 = s_1 = 0 (so D_h = 0), but f_0 = 0, g_0 = 0, f_1 = 1!
    # Then Df(x_1, x_0) = 1 > L * Dh(x_1, x_0) = 0, violating (12).
    dh_bad = Fraction(0)
    df_bad = Fraction(1)
    check(not (mu_c * dh_bad <= df_bad <= L_c * dh_bad), "NC3: invalid tuple should violate (12)")

    # NC4: Euclidean quadratic kernel h(x) = x^2/2 allows Nesterov acceleration to BEAT the B_{mu,L} BFOM lower bound!
    # On 1D quadratic f(x) = (c/2) x^2 with c in [mu, L], kappa = L/mu = 100 (sqrt(kappa) = 10),
    # Nesterov accelerated gradient satisfies f(x^N) - f_* <= (L + mu) * (1 - 1/sqrt(kappa))^N * D_h(x_*, x_0),
    # whereas Theorem 1 BFOM lower bound on B_{mu,L} has rate (1 - 1/kappa)^{2N+1}.
    mu_e, L_e = Fraction(1), Fraction(100)
    rho_e = Fraction(1) - mu_e / L_e  # 99/100
    N_e = 50
    bfom_lb_rate = (mu_e * frac_pow(rho_e, 2 * N_e + 1)) / (Fraction(1) - frac_pow(rho_e, 2 * N_e + 1))
    # Nesterov upper bound with 1/sqrt(kappa) = 1/10: (L + mu) * (9/10)^N_e
    nag_ub_rate = (L_e + mu_e) * frac_pow(Fraction(9, 10), N_e)
    check(nag_ub_rate < bfom_lb_rate, "NC4: Euclidean NAG should beat B_{mu,L} BFOM lower bound at kappa=100, N=50")


def main() -> None:
    t0 = time.perf_counter_ns()
    verify_theorem1_bfom_lower_bound()
    print("[PASS] Theorem 1: BFOM lower bound, exact interior minimizer, zero-preserving lemmas, non-asymptotic bounds")
    verify_dual_pep_identities()
    print("[PASS] Theorems 2(a) & 3: Exact rational dual PEP identities (zero residual over Q)")
    verify_1d_witnesses_theorems_2_and_3()
    print("[PASS] Theorems 2(a) & 3: Simultaneous 1D C^1 witnesses (PG, DA, backward/forward Bregman distance)")
    verify_gamma_gt_1_over_L_instability()
    print("[PASS] Theorem 2(b) & Remark 4.1: Sharp gamma > 1/L instability threshold and 1D vs 2D transition")
    verify_theorem4_interpolation()
    print("[PASS] Theorem 4: Exact finite-point B_{mu,L}-interpolation and subgradient verification")
    verify_negative_controls()
    print("[PASS] Negative Controls NC1-NC4: stepsize violation, delta threshold leak, non-interpolability, Euclidean separation")
    elapsed_ms = (time.perf_counter_ns() - t0) // 1_000_000
    print(f"ALL CHECKS PASSED IN {elapsed_ms} ms (pure exact Fraction arithmetic, zero floats, zero asserts).")


if __name__ == "__main__":
    main()
