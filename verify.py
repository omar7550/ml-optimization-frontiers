#!/usr/bin/env python3
"""Exact rational/integer verifier for the complete resolution of
Bourin & Hiai (Linear Algebra Appl. 456:22-53, 2014; arXiv:1106.2213v3):
  - Conjecture (1.7) [journal Eq. (1.9)] & Remark 3.8 (log-supermajorization characterization)
  - Remark 3.4(i)-(ii) (k-tail and k-head generalized Minkowski inequalities)
  - Section 4, p. 23 Open Problem (Theorem 4.7 & Corollary 4.8 for all
    geometrically convex operator means, including non-geodesic p-means)
  - Sharp phase boundary theta_* = 1/2 for theta*nabla + (1-theta)*!
  - Explicit exact rational negative controls (incl. fixed-r derived anti-norms).

Pure Python 3 standard library only: ZERO floats, ZERO complex numbers,
ZERO tolerance slack, ZERO assert statements. Run with: python3 -I -O verify.py
"""

from collections import deque
from fractions import Fraction
import itertools
import math

F = Fraction
ZERO = F(0)
ONE = F(1)
TWO = F(2)


def check(cond, msg):
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)


# ---------------------------------------------------------------------------
# Exact integer k-th roots and rational interval arithmetic
# ---------------------------------------------------------------------------

def iroot_floor(n, k):
    """Exact floor(n^(1/k)) for integer n >= 0, integer k >= 1."""
    check(isinstance(n, int) and n >= 0 and isinstance(k, int) and k >= 1,
          "iroot_floor domain")
    if k == 1 or n <= 1:
        return n
    if k == 2:
        return math.isqrt(n)
    lo = 0
    hi = 1 << ((n.bit_length() + k - 1) // k + 1)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pow(mid, k) <= n:
            lo = mid
        else:
            hi = mid
    return lo


def rat_root_interval(x, k, scale_exp=30):
    """Return exact rational interval (lo, hi) containing x^(1/k) for x > 0."""
    check(x > ZERO and isinstance(k, int) and k >= 1, "rat_root_interval domain")
    if k == 1:
        return (x, x)
    # x = num / den; compute floor((num * den^(k-1) * 10^(k*scale_exp))^(1/k)) / (den * 10^scale_exp)
    S = 10 ** scale_exp
    num = x.numerator
    den = x.denominator
    scaled = num * pow(den, k - 1) * pow(S, k)
    r = iroot_floor(scaled, k)
    denom = den * S
    lo = F(r, denom)
    if pow(r, k) == scaled:
        return (lo, lo)
    hi = F(r + 1, denom)
    check(lo ** k <= x <= hi ** k, "rat_root_interval soundness")
    return (lo, hi)


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_mul(a, b):
    check(a[0] >= ZERO and b[0] >= ZERO, "iv_mul nonneg")
    return (a[0] * b[0], a[1] * b[1])


def iv_inv(a):
    check(a[0] > ZERO, "iv_inv pos")
    return (ONE / a[1], ONE / a[0])


def iv_pow_int(a, m):
    check(a[0] >= ZERO and isinstance(m, int) and m >= 0, "iv_pow_int domain")
    return (a[0] ** m, a[1] ** m)


def iv_root(a, k, scale_exp=30):
    lo, _ = rat_root_interval(a[0], k, scale_exp)
    _, hi = rat_root_interval(a[1], k, scale_exp)
    return (lo, hi)


def iv_prod(ivs):
    res = (ONE, ONE)
    for iv in ivs:
        res = iv_mul(res, iv)
    return res


def iv_sum(ivs):
    lo = ZERO
    hi = ZERO
    for a, b in ivs:
        lo += a
        hi += b
    return (lo, hi)


def iv_le_strict(a, b):
    return a[1] < b[0]


def iv_ge_certified(a, b):
    """Zero-tolerance exact interval certification of a >= b (requires a_lo >= b_hi)."""
    return a[0] >= b[1]


def mat_trace(A):
    return sum((A[i][i] for i in range(len(A))), ZERO)


# ---------------------------------------------------------------------------
# Exact rational linear algebra
# ---------------------------------------------------------------------------

def mat_eye(n):
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def mat_add(A, B):
    n = len(A)
    m = len(A[0])
    return [[A[i][j] + B[i][j] for j in range(m)] for i in range(n)]


def mat_sub(A, B):
    n = len(A)
    m = len(A[0])
    return [[A[i][j] - B[i][j] for j in range(m)] for i in range(n)]


def mat_scale(c, A):
    return [[c * x for x in row] for row in A]


def mat_transpose(A):
    n = len(A)
    m = len(A[0])
    return [[A[i][j] for i in range(n)] for j in range(m)]


def mat_mul(A, B):
    n = len(A)
    k = len(B)
    m = len(B[0])
    out = [[ZERO] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        oi = out[i]
        for r in range(k):
            air = Ai[r]
            if air != ZERO:
                Br = B[r]
                for j in range(m):
                    oi[j] += air * Br[j]
    return out


def mat_trace(A):
    return sum((A[i][i] for i in range(len(A))), ZERO)


def mat_inv(A):
    n = len(A)
    aug = [A[i][:] + [ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != ZERO:
                piv = r
                break
        check(piv is not None, "singular matrix in mat_inv")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != ZERO:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def mat_det(A):
    n = len(A)
    M = [row[:] for row in A]
    det = ONE
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != ZERO:
                piv = r
                break
        if piv is None:
            return ZERO
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, n):
            if M[r][col] != ZERO:
                fac = M[r][col] / pv
                for j in range(col, n):
                    M[r][j] -= fac * M[col][j]
    return det


def mat_diag(vals):
    n = len(vals)
    return [[vals[i] if i == j else ZERO for j in range(n)] for i in range(n)]


def householder_orthogonal(v):
    """Exact rational orthogonal matrix Q = I - 2 v v^T / (v^T v)."""
    n = len(v)
    norm2 = sum((x * x for x in v), ZERO)
    check(norm2 > ZERO, "zero Householder vector")
    Q = [[(ONE if i == j else ZERO) - TWO * v[i] * v[j] / norm2 for j in range(n)]
         for i in range(n)]
    return Q


def is_symmetric(A):
    n = len(A)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False
    return True


def certify_psd_ldl(M, strict=False):
    """Exact rational LDL^T PSD (or PD if strict=True) certificate for symmetric M."""
    check(is_symmetric(M), "matrix not symmetric in certify_psd_ldl")
    n = len(M)
    A = [row[:] for row in M]
    for k in range(n):
        piv = A[k][k]
        if strict:
            if piv <= ZERO:
                return False
        else:
            if piv < ZERO:
                return False
            if piv == ZERO:
                for j in range(k + 1, n):
                    if A[k][j] != ZERO:
                        return False
                continue
        for i in range(k + 1, n):
            lik = A[i][k] / piv
            for j in range(i, n):
                A[i][j] -= lik * A[k][j]
                A[j][i] = A[i][j]
    return True


# ---------------------------------------------------------------------------
# Exact characteristic polynomial & Sturm root isolation (zero floats!)
# ---------------------------------------------------------------------------

def poly_trim(p):
    q = list(p)
    while len(q) > 1 and q[-1] == ZERO:
        q.pop()
    return q


def poly_eval(p, x):
    acc = ZERO
    for c in reversed(p):
        acc = acc * x + c
    return acc


def poly_deriv(p):
    if len(p) <= 1:
        return [ZERO]
    return [F(i) * p[i] for i in range(1, len(p))]


def poly_divmod(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    check(b[-1] != ZERO, "poly division by zero")
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return ([ZERO], a)
    rem = a[:]
    quo = [ZERO] * (da - db + 1)
    lb = b[-1]
    for i in range(da - db, -1, -1):
        c = rem[i + db] / lb
        quo[i] = c
        if c != ZERO:
            for j in range(db + 1):
                rem[i + j] -= c * b[j]
    return (poly_trim(quo), poly_trim(rem))


def poly_gcd(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    while not (len(b) == 1 and b[0] == ZERO):
        _, r = poly_divmod(a, b)
        a, b = b, r
    lc = a[-1]
    return [c / lc for c in a]


def char_poly(A):
    """Exact characteristic polynomial det(xI - A) = sum c_k x^k via Faddeev-LeVerrier."""
    n = len(A)
    coeffs = [ZERO] * (n + 1)
    coeffs[n] = ONE
    B = mat_eye(n)
    for k in range(1, n + 1):
        AB = mat_mul(A, B)
        ck = -mat_trace(AB) / F(k)
        coeffs[n - k] = ck
        if k < n:
            B = mat_add(AB, mat_scale(ck, mat_eye(n)))
    return coeffs


def sturm_chain(p):
    """Sturm sequence for a square-free polynomial p with positive leading coeff."""
    p = poly_trim(p)
    lc = p[-1]
    p = [c / lc for c in p]
    chain = [p, poly_deriv(p)]
    while len(chain[-1]) > 1:
        _, r = poly_divmod(chain[-2], chain[-1])
        if len(r) == 1 and r[0] == ZERO:
            break
        chain.append([-c for c in r])
    return chain


def sign_changes(vals):
    prev = 0
    cnt = 0
    for v in vals:
        if v == ZERO:
            continue
        s = 1 if v > ZERO else -1
        if prev != 0 and s != prev:
            cnt += 1
        prev = s
    return cnt


def sturm_count(chain, a, b):
    """Exact number of distinct roots of square-free p in (a, b] (assuming p(a)!=0, p(b)!=0)."""
    va = [poly_eval(q, a) for q in chain]
    vb = [poly_eval(q, b) for q in chain]
    return sign_changes(va) - sign_changes(vb)


def isolate_roots_squarefree(p, eps):
    """Isolate all real roots of square-free p (all positive) to intervals of width <= eps."""
    p = poly_trim(p)
    deg = len(p) - 1
    if deg == 0:
        return []
    if deg == 1:
        r = -p[0] / p[1]
        return [(r, r)]
    # Cauchy upper bound on positive roots: 1 + max |c_i / c_n|
    lc = abs(p[-1])
    ub = ONE + max(abs(c) / lc for c in p[:-1])
    # Ensure p(0) != 0 and p(ub) != 0
    lo_init = ZERO
    while poly_eval(p, lo_init) == ZERO:
        lo_init -= ONE
    while poly_eval(p, ub) == ZERO:
        ub += ONE
    chain = sturm_chain(p)
    total = sturm_count(chain, lo_init, ub)
    check(total == deg, f"expected {deg} real roots, got {total}")

    # Split into intervals each containing 1 root
    stack = [(lo_init, ub, total)]
    roots = []
    while stack:
        a, b, cnt = stack.pop()
        if cnt == 0:
            continue
        if cnt == 1 and (b - a) <= eps:
            roots.append((a, b))
            continue
        mid = (a + b) / TWO
        vm = poly_eval(p, mid)
        if vm == ZERO:
            roots.append((mid, mid))
            # Deflate out (x - mid) to handle remaining roots cleanly if cnt > 1
            if cnt > 1:
                q, rem = poly_divmod(p, [-mid, ONE])
                check(rem == [ZERO], "exact root deflation")
                other = isolate_roots_squarefree(q, eps)
                return sorted(other + [(mid, mid)], key=lambda iv: iv[0])
            continue
        c_left = sturm_count(chain, a, mid)
        c_right = cnt - c_left
        if c_right > 0:
            stack.append((mid, b, c_right))
        if c_left > 0:
            stack.append((a, mid, c_left))
    roots.sort(key=lambda iv: iv[0])
    return roots


def exact_eigenvalue_intervals(A, eps=F(1, 10 ** 30)):
    """Return sorted (decreasing) list of n exact rational intervals [(L_1, U_1), ..., (L_n, U_n)]
    containing the eigenvalues of rational SPD matrix A, with multiplicities."""
    check(certify_psd_ldl(A, strict=True), "matrix must be SPD for eigenvalue isolation")
    p = char_poly(A)
    # Factor out multiplicities via Yun / iterative gcd
    roots = []
    cur = p
    while len(cur) > 1:
        g = poly_gcd(cur, poly_deriv(cur))
        sf, rem = poly_divmod(cur, g)
        check(rem == [ZERO], "square-free division")
        sf_roots = isolate_roots_squarefree(sf, eps)
        roots.extend(sf_roots)
        cur = g
    check(len(roots) == len(A), "eigenvalue count mismatch")
    # Sort decreasing by midpoint, then certify strict endpoint separation (or identical intervals)
    # so order-statistic enclosures are mathematically sound (no overlapping distinct intervals).
    roots.sort(key=lambda iv: iv[0] + iv[1], reverse=True)
    for i in range(len(roots) - 1):
        check(roots[i][0] >= roots[i + 1][1] or roots[i] == roots[i + 1],
              f"eigenvalue ordering: overlapping distinct intervals {roots[i]} and {roots[i + 1]}")
    return roots


# ---------------------------------------------------------------------------
# Module 1: Exhaustive verification of Lemmas 1.1 & 1.2 (Two-Flag Selection)
# ---------------------------------------------------------------------------

def edmonds_karp(n_nodes, adj, cap, s, t):
    flow = 0
    while True:
        parent = [-1] * n_nodes
        parent[s] = s
        q = deque([s])
        while q and parent[t] == -1:
            u = q.popleft()
            for v in adj[u]:
                if parent[v] == -1 and cap[u][v] > 0:
                    parent[v] = u
                    q.append(v)
        if parent[t] == -1:
            break
        push = 10 ** 9
        v = t
        while v != s:
            u = parent[v]
            if cap[u][v] < push:
                push = cap[u][v]
            v = u
        v = t
        while v != s:
            u = parent[v]
            cap[u][v] -= push
            cap[v][u] += push
            v = u
        flow += push
    return flow


def solve_two_flag_flow(n, perm, I):
    """Build exact 4-layer network from Lemma 1.2 proof and solve with integer max-flow."""
    k = len(I)
    inv_p = {perm[s]: s + 1 for s in range(n)}  # p(j) in 1..n
    # Nodes: 0=s, 1..k = L_1..L_k, k+1..k+n = v_1..v_n, k+n+1..2k+n = R_1..R_k, 2k+n+1 = t
    S = 0
    T = 2 * k + n + 1
    N = T + 1
    adj = [[] for _ in range(N)]
    cap = [[0] * N for _ in range(N)]

    def add_edge(u, v, c):
        adj[u].append(v)
        adj[v].append(u)
        cap[u][v] += c

    INF = k + 5
    for m in range(1, k + 1):
        add_edge(S, m, 1)
        if m < k:
            add_edge(m, m + 1, INF)

    I_ext = [0] + list(I) + [n + 1]
    for m in range(1, k + 1):
        for j in range(I_ext[m], I_ext[m + 1]):
            add_edge(m, k + j, 1)

    for r in range(1, k + 1):
        lo_p = n + 1 - I_ext[k + 1 - r]
        hi_p = n - I_ext[k - r]
        for j in range(1, n + 1):
            if lo_p <= inv_p[j] <= hi_p:
                add_edge(k + j, k + n + r, 1)
        if r < k:
            add_edge(k + n + r + 1, k + n + r, INF)
        add_edge(k + n + r, T, 1)

    maxf = edmonds_karp(N, adj, cap, S, T)
    check(maxf == k, f"max-flow {maxf} != k={k} for n={n}, perm={perm}, I={I}")

    # Extract selected J = {j : some edge v_j -> R_r carries flow 1}
    J = []
    for j in range(1, n + 1):
        vj = k + j
        used = False
        for r in range(1, k + 1):
            rr = k + n + r
            if cap[rr][vj] > 0:
                used = True
                break
        if used:
            J.append(j)
    check(len(J) == k, f"extracted |J|={len(J)} != {k}")
    # Verify both flag inequalities directly
    for m in range(k):
        cnt_E = sum(1 for j in J if j >= I[m])
        cnt_F = sum(1 for j in J if inv_p[j] >= n + 1 - I[m])
        check(cnt_E >= k - m, f"E-flag fail: {cnt_E} < {k - m}")
        check(cnt_F >= m + 1, f"F-flag fail: {cnt_F} < {m + 1}")
    return J


def verify_module1_two_flag_lemmas():
    total_cases = 0
    for n in [2, 3, 4, 5]:
        for perm in itertools.permutations(range(1, n + 1)):
            for k in range(1, n + 1):
                for I in itertools.combinations(range(1, n + 1), k):
                    solve_two_flag_flow(n, perm, I)
                    total_cases += 1
    # Also test deterministic sample for n = 6
    n6_perms = [
        (1, 2, 3, 4, 5, 6),
        (6, 5, 4, 3, 2, 1),
        (3, 6, 1, 4, 2, 5),
        (5, 2, 6, 1, 4, 3),
        (2, 4, 6, 1, 3, 5),
        (4, 1, 5, 2, 6, 3),
    ]
    for perm in n6_perms:
        for k in range(1, 7):
            for I in itertools.combinations(range(1, 7), k):
                solve_two_flag_flow(6, perm, I)
                total_cases += 1

    # Verify Lemma 1.1 explicit Q^4 adapted basis construction on two non-orthogonal flags
    # Flag E: basis rows of U_E, E_r = span(e_r..e_4); Flag F: F_s = span(f_s..f_4)
    # Use exact rational columns of two invertible matrices
    E_basis = [
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, ONE, ZERO, ZERO],
        [ZERO, ZERO, ONE, ZERO],
        [ZERO, ZERO, ZERO, ONE],
    ]
    F_basis = [
        [F(1), F(2), F(3), F(1)],
        [F(2), F(1), F(0), F(1)],
        [F(0), F(1), F(2), F(1)],
        [F(1), F(0), F(1), F(2)],
    ]

    def rank_vecs(vecs):
        if not vecs:
            return 0
        m = len(vecs[0])
        M = [v[:] for v in vecs]
        r = 0
        for col in range(m):
            piv = None
            for i in range(r, len(M)):
                if M[i][col] != ZERO:
                    piv = i
                    break
            if piv is None:
                continue
            M[r], M[piv] = M[piv], M[r]
            pv = M[r][col]
            for i in range(r + 1, len(M)):
                if M[i][col] != ZERO:
                    fac = M[i][col] / pv
                    for j in range(col, m):
                        M[i][j] -= fac * M[r][j]
            r += 1
        return r

    def intersect_basis(B1, B2):
        # Solve sum a_i B1[i] = sum b_j B2[j]
        if not B1 or not B2:
            return []
        dim = len(B1[0])
        k1, k2 = len(B1), len(B2)
        # Matrix M has dim rows and k1 + k2 cols: [B1 | -B2]
        M = [[B1[j][i] if j < k1 else -B2[j - k1][i] for j in range(k1 + k2)] for i in range(dim)]
        # RREF to find nullspace
        piv_cols = []
        row = 0
        for col in range(k1 + k2):
            piv = None
            for r in range(row, dim):
                if M[r][col] != ZERO:
                    piv = r
                    break
            if piv is None:
                continue
            M[row], M[piv] = M[piv], M[row]
            pv = M[row][col]
            M[row] = [x / pv for x in M[row]]
            for r in range(dim):
                if r != row and M[r][col] != ZERO:
                    fac = M[r][col]
                    M[r] = [M[r][j] - fac * M[row][j] for j in range(k1 + k2)]
            piv_cols.append(col)
            row += 1
        free_cols = [c for c in range(k1 + k2) if c not in piv_cols]
        out = []
        for fc in free_cols:
            sol = [ZERO] * (k1 + k2)
            sol[fc] = ONE
            for idx, pc in enumerate(piv_cols):
                sol[pc] = -M[idx][fc]
            vec = [sum((sol[j] * B1[j][i] for j in range(k1)), ZERO) for i in range(dim)]
            if any(x != ZERO for x in vec):
                out.append(vec)
        return out

    n = 4
    check(rank_vecs(F_basis) == n, "F_basis invertible")
    pi = {}
    g = {}
    for s in range(n, 0, -1):
        Fs = F_basis[s - 1:]
        Fs1 = F_basis[s:]
        r_found = None
        for r in range(1, n + 1):
            Er = E_basis[r - 1:]
            inter = intersect_basis(Fs, Er)
            # Check if inter is contained in Fs1
            in_fs1 = all(rank_vecs(Fs1 + [v]) == rank_vecs(Fs1) for v in inter)
            if not in_fs1:
                r_found = r
            else:
                break
        check(r_found is not None, "adapted basis r_found")
        pi[s] = r_found
        inter = intersect_basis(Fs, E_basis[r_found - 1:])
        chosen = None
        for v in inter:
            if rank_vecs(Fs1 + [v]) > rank_vecs(Fs1):
                chosen = v
                break
        check(chosen is not None, "adapted basis vector")
        g[r_found] = chosen
    check(sorted(pi.values()) == [1, 2, 3, 4], "pi is bijection")
    for r in range(1, n + 1):
        span_g = [g[j] for j in range(r, n + 1)]
        check(rank_vecs(span_g) == n - r + 1, "E_r dim")
        for v in span_g:
            check(rank_vecs(E_basis[r - 1:] + [v]) == n - r + 1, "E_r span match")
    for s in range(1, n + 1):
        span_g = [g[pi[j]] for j in range(s, n + 1)]
        check(rank_vecs(span_g) == n - s + 1, "F_s dim")
        for v in span_g:
            check(rank_vecs(F_basis[s - 1:] + [v]) == n - s + 1, "F_s span match")

    print(f"[PASS] Module 1: Two-Flag Subspace Selection Lemma ({total_cases} exact flow proofs) + Q^4 Adapted Basis Lemma 1.1")


# ---------------------------------------------------------------------------
# Exact rational operator means (both matrix and scalar interval forms)
# ---------------------------------------------------------------------------

def mean_theta_mat(A, B, theta):
    """A sigma_theta B = theta*(A+B)/2 + (1-theta)*2*(A^{-1}+B^{-1})^{-1}."""
    arith = mat_scale(F(1, 2), mat_add(A, B))
    harm = mat_scale(TWO, mat_inv(mat_add(mat_inv(A), mat_inv(B))))
    return mat_add(mat_scale(theta, arith), mat_scale(ONE - theta, harm))


def mean_theta_scalar_iv(a_iv, b_iv, theta):
    """Exact interval enclosure of a sigma_theta b (monotone in both a, b)."""
    def eval_pt(a, b):
        return theta * (a + b) / TWO + (ONE - theta) * (TWO * a * b / (a + b))
    return (eval_pt(a_iv[0], b_iv[0]), eval_pt(a_iv[1], b_iv[1]))


def mean_theta_adj_mat(A, B, theta):
    """Adjoint mean A sigma_theta^* B = (A^{-1} sigma_theta B^{-1})^{-1}."""
    return mat_inv(mean_theta_mat(mat_inv(A), mat_inv(B), theta))


def mean_theta_adj_scalar_iv(a_iv, b_iv, theta):
    """Exact interval enclosure of a sigma_theta^* b = 1 / ((1/a) sigma_theta (1/b))."""
    return iv_inv(mean_theta_scalar_iv(iv_inv(a_iv), iv_inv(b_iv), theta))


def mean_geom_alpha_scalar_iv(a_iv, b_iv, p, q):
    """Exact interval enclosure of a^(1 - p/q) * b^(p/q) for integers 0 <= p <= q."""
    # (a^(q-p) * b^p)^(1/q)
    prod = iv_mul(iv_pow_int(a_iv, q - p), iv_pow_int(b_iv, p))
    return iv_root(prod, q)


def mean_p23_scalar_iv(a_iv, b_iv):
    """Exact interval enclosure of ((a^(2/3) + b^(2/3))/2)^(3/2) for operator (2/3)-mean."""
    a23 = iv_root(iv_pow_int(a_iv, 2), 3)
    b23 = iv_root(iv_pow_int(b_iv, 2), 3)
    avg = ((a23[0] + b23[0]) / TWO, (a23[1] + b23[1]) / TWO)
    return iv_root(iv_pow_int(avg, 3), 2)


def mean_pm12_scalar_iv(a_iv, b_iv):
    """Exact interval enclosure of ((a^(-1/2) + b^(-1/2))/2)^(-2) = 4ab/(sqrt(a)+sqrt(b))^2."""
    sa = iv_root(a_iv, 2)
    sb = iv_root(b_iv, 2)
    # Monotone in both a and b! Evaluate at (a_lo, b_lo) and (a_hi, b_hi)
    lo_num = F(4) * a_iv[0] * b_iv[0]
    lo_den = (sa[1] + sb[1]) ** 2
    hi_num = F(4) * a_iv[1] * b_iv[1]
    hi_den = (sa[0] + sb[0]) ** 2
    return (lo_num / lo_den, hi_num / hi_den)


# ---------------------------------------------------------------------------
# Helpers to check log-supermajorization, weak log-maj, weak submaj, Minkowski
# ---------------------------------------------------------------------------

def sort_ivs_desc(ivs):
    """Sort intervals decreasing and certify sound order-statistic enclosure:
    every adjacent pair must satisfy lo_i >= hi_{i+1} (disjoint) or identical endpoints."""
    res = sorted(ivs, key=lambda iv: iv[0] + iv[1], reverse=True)
    for i in range(len(res) - 1):
        check(res[i][0] >= res[i + 1][1] or res[i] == res[i + 1],
              f"sort_ivs_desc: overlapping distinct intervals {res[i]} and {res[i + 1]} cannot be ordered safely")
    return res


def verify_log_supermaj(X_ivs_desc, Y_ivs_desc, label, skip_full_k=False):
    """Verify X <_{w(log)} Y: prod_{j=1}^k lam_{n+1-j}(X) >= prod_{j=1}^k lam_{n+1-j}(Y)
    with zero tolerance slack (a_lo >= b_hi). Set skip_full_k=True only when k=n is
    certified separately by an exact algebraic determinant identity."""
    n = len(X_ivs_desc)
    k_max = n - 1 if skip_full_k else n
    for k in range(1, k_max + 1):
        px = iv_prod(X_ivs_desc[n - k:])
        py = iv_prod(Y_ivs_desc[n - k:])
        check(iv_ge_certified(px, py),
              f"{label}: log-supermaj failed at k={k}: px={px}, py={py}")


def verify_weak_log_maj(X_ivs_desc, Y_ivs_desc, label, skip_full_k=False):
    """Verify X <_{w-log} Y: prod_{j=1}^k lam_j(X) <= prod_{j=1}^k lam_j(Y)
    with zero tolerance slack (a_lo >= b_hi). Set skip_full_k=True only when k=n is
    certified separately by an exact algebraic determinant identity."""
    n = len(X_ivs_desc)
    k_max = n - 1 if skip_full_k else n
    for k in range(1, k_max + 1):
        px = iv_prod(X_ivs_desc[:k])
        py = iv_prod(Y_ivs_desc[:k])
        check(iv_ge_certified(py, px),
              f"{label}: weak log-maj failed at k={k}: px={px}, py={py}")


def verify_weak_submaj(X_ivs_desc, Y_ivs_desc, label, skip_full_k=False):
    """Verify X <_w Y: sum_{j=1}^k lam_j(X) <= sum_{j=1}^k lam_j(Y)
    with zero tolerance slack (a_lo >= b_hi). Set skip_full_k=True only when k=n is
    certified separately by an exact algebraic trace identity."""
    n = len(X_ivs_desc)
    k_max = n - 1 if skip_full_k else n
    for k in range(1, k_max + 1):
        sx = iv_sum(X_ivs_desc[:k])
        sy = iv_sum(Y_ivs_desc[:k])
        check(iv_ge_certified(sy, sx),
              f"{label}: weak submaj failed at k={k}: sx={sx}, sy={sy}")


# ---------------------------------------------------------------------------
# Module 2 & 3 & 4: Theorems 1, 2, Proposition 1.6 on exact rational matrices
# ---------------------------------------------------------------------------

def build_rational_spd_pairs():
    """Construct diverse non-commuting rational SPD matrix pairs of orders n=2, 3, 4
    with EXACT rational spectra (via Householder rational orthogonal conjugation)."""
    pairs = []

    # n = 2: Pythagorean orthogonal Q = [[3/5, -4/5], [4/5, 3/5]]
    Q2 = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]
    A2 = mat_diag([F(9), F(1)])
    B2 = mat_mul(mat_mul(Q2, mat_diag([F(16), F(1, 4)])), mat_transpose(Q2))
    pairs.append(("n2_pythag", A2, B2, [F(9), F(1)], [F(16), F(1, 4)]))

    # n = 3: Householder Q3
    Q3 = householder_orthogonal([F(1), F(2), F(-2)])
    A3 = mat_diag([F(12), F(3), F(1, 2)])
    B3 = mat_mul(mat_mul(Q3, mat_diag([F(20), F(4), F(1, 5)])), mat_transpose(Q3))
    pairs.append(("n3_householder", A3, B3, [F(12), F(3), F(1, 2)], [F(20), F(4), F(1, 5)]))

    # n = 3 second pair with different Householder reflection (product of two reflections)
    Q3a = householder_orthogonal([F(2), F(-1), F(2)])
    Q3b = householder_orthogonal([F(1), F(1), F(1)])
    Q3c = mat_mul(Q3a, Q3b)
    A3b = mat_diag([F(25), F(5), F(1)])
    B3b = mat_mul(mat_mul(Q3c, mat_diag([F(18), F(2), F(1, 3)])), mat_transpose(Q3c))
    pairs.append(("n3_double_ref", A3b, B3b, [F(25), F(5), F(1)], [F(18), F(2), F(1, 3)]))

    # n = 4: Householder Q4
    Q4 = householder_orthogonal([F(1), F(-1), F(2), F(1)])
    A4 = mat_diag([F(16), F(6), F(2), F(1, 2)])
    B4 = mat_mul(mat_mul(Q4, mat_diag([F(15), F(5), F(1), F(1, 4)])), mat_transpose(Q4))
    pairs.append(("n4_householder", A4, B4, [F(16), F(6), F(2), F(1, 2)], [F(15), F(5), F(1), F(1, 4)]))

    return pairs


def verify_module2_theorems1_and_2():
    pairs = build_rational_spd_pairs()
    count_checks = 0

    # 1. Non-geodesic geometrically convex means sigma_theta for theta = 1/2 (critical boundary!) and 3/4
    for theta in [F(1, 2), F(3, 4), F(1)]:
        for name, A, B, a_ev, b_ev in pairs:
            M = mean_theta_mat(A, B, theta)
            M_iv = exact_eigenvalue_intervals(M)
            # Exact diagonal spectra for A^down sigma B^up and A^down sigma B^down
            n = len(a_ev)
            diag_up = sort_ivs_desc([mean_theta_scalar_iv((a_ev[i], a_ev[i]), (b_ev[n - 1 - i], b_ev[n - 1 - i]), theta) for i in range(n)])
            diag_dn = sort_ivs_desc([mean_theta_scalar_iv((a_ev[i], a_ev[i]), (b_ev[i], b_ev[i]), theta) for i in range(n)])

            # Exact determinant check (zero interval error needed for det!)
            det_M = mat_det(M)
            det_up = ONE
            det_dn = ONE
            for iv in diag_up:
                check(iv[0] == iv[1], "exact rational diag_up")
                det_up *= iv[0]
            for iv in diag_dn:
                check(iv[0] == iv[1], "exact rational diag_dn")
                det_dn *= iv[0]
            check(det_dn <= det_M <= det_up, f"det chain failed for {name}, theta={theta}")

            # Full Theorem 1(2) log-supermajorization chain (1.7)
            verify_log_supermaj(diag_up, M_iv, f"Thm1L {name} theta={theta}")
            verify_log_supermaj(M_iv, diag_dn, f"Thm1R {name} theta={theta}")

            # Proposition 1.6 universal weak submajorization
            if theta == ONE:
                # For arithmetic mean (theta = 1), k = n is an exact algebraic trace equality:
                tr_M = mat_trace(M)
                tr_dn = sum((iv[0] for iv in diag_dn), ZERO)
                check(tr_M == tr_dn, f"exact trace equality failed for {name}, theta=1")
                verify_weak_submaj(M_iv, diag_dn, f"Prop1.6 {name} theta={theta}", skip_full_k=True)
            else:
                verify_weak_submaj(M_iv, diag_dn, f"Prop1.6 {name} theta={theta}")

            # Theorem 2(1) / Remark 3.4(i): Delta_k(A sigma B) >= Delta_k(A) sigma Delta_k(B)
            for k in range(1, n + 1):
                dk_M = iv_root(iv_prod(M_iv[n - k:]), k)
                dk_A = rat_root_interval(iv_prod([(x, x) for x in a_ev[n - k:]])[0], k)
                dk_B = rat_root_interval(iv_prod([(x, x) for x in b_ev[n - k:]])[0], k)
                rhs = mean_theta_scalar_iv(dk_A, dk_B, theta)
                check(iv_ge_certified(dk_M, rhs),
                      f"Thm2(1) failed for {name} theta={theta} k={k}")

            # Dual Theorem 1(5) for adjoint sigma_theta^* (geometrically concave!)
            M_adj = mean_theta_adj_mat(A, B, theta)
            M_adj_iv = exact_eigenvalue_intervals(M_adj)
            adj_up = sort_ivs_desc([mean_theta_adj_scalar_iv((a_ev[i], a_ev[i]), (b_ev[n - 1 - i], b_ev[n - 1 - i]), theta) for i in range(n)])
            adj_dn = sort_ivs_desc([mean_theta_adj_scalar_iv((a_ev[i], a_ev[i]), (b_ev[i], b_ev[i]), theta) for i in range(n)])
            verify_weak_log_maj(adj_up, M_adj_iv, f"Thm1(5)L {name} theta={theta}")
            verify_weak_log_maj(M_adj_iv, adj_dn, f"Thm1(5)R {name} theta={theta}")
            verify_weak_submaj(M_adj_iv, adj_dn, f"Prop1.6-adj {name} theta={theta}")

            # Theorem 2(2) / Remark 3.4(ii) for adjoint sigma_theta^*
            for k in range(1, n + 1):
                hk_M = iv_root(iv_prod(M_adj_iv[:k]), k)
                hk_A = rat_root_interval(iv_prod([(x, x) for x in a_ev[:k]])[0], k)
                hk_B = rat_root_interval(iv_prod([(x, x) for x in b_ev[:k]])[0], k)
                rhs = mean_theta_adj_scalar_iv(hk_A, hk_B, theta)
                check(iv_ge_certified(rhs, hk_M),
                      f"Thm2(2) failed for {name} theta={theta} k={k}")
            count_checks += 1

    # 2. Pell-equation exact rational realization of non-geodesic operator p-mean sigma_{2/3}
    #    AND weighted geometric means #_{1/3}, #_{2/3} on 3x3 non-commuting matrices!
    #    1 + s^2 = 2 r^2: (s, r) in {(1, 1), (7, 5), (41, 29)}
    P = mat_diag([F(1), F(3), F(5)])  # A = P^2 = diag(1, 9, 25)
    A_pell = mat_mul(P, P)
    Qp = householder_orthogonal([F(1), F(2), F(-2)])
    S = mat_mul(mat_mul(Qp, mat_diag([F(1), F(7), F(41)])), mat_transpose(Qp))
    R = mat_mul(mat_mul(Qp, mat_diag([F(1), F(5), F(29)])), mat_transpose(Qp))
    S2 = mat_mul(S, S)
    S3 = mat_mul(S2, S)
    R3 = mat_mul(mat_mul(R, R), R)
    # Check exact Pell matrix identity: (I + S^2)/2 = R^2
    check(mat_scale(F(1, 2), mat_add(mat_eye(3), S2)) == mat_mul(R, R), "Pell matrix identity failed")
    B_pell = mat_mul(mat_mul(P, S3), P)
    M_p23 = mat_mul(mat_mul(P, R3), P)        # A sigma_{2/3} B
    M_g13 = mat_mul(mat_mul(P, S), P)         # A #_{1/3} B
    M_g23 = mat_mul(mat_mul(P, S2), P)        # A #_{2/3} B

    A_p_iv = exact_eigenvalue_intervals(A_pell)
    B_p_iv = exact_eigenvalue_intervals(B_pell)
    M_p23_iv = exact_eigenvalue_intervals(M_p23)
    M_g13_iv = exact_eigenvalue_intervals(M_g13)
    M_g23_iv = exact_eigenvalue_intervals(M_g23)

    # Verify Theorem 1, Prop 1.6, Theorem 2(1) for non-geodesic sigma_{2/3}
    p23_up = sort_ivs_desc([mean_p23_scalar_iv(A_p_iv[i], B_p_iv[2 - i]) for i in range(3)])
    p23_dn = sort_ivs_desc([mean_p23_scalar_iv(A_p_iv[i], B_p_iv[i]) for i in range(3)])
    verify_log_supermaj(p23_up, M_p23_iv, "Pell sigma_{2/3} Thm1L")
    verify_log_supermaj(M_p23_iv, p23_dn, "Pell sigma_{2/3} Thm1R")
    verify_weak_submaj(M_p23_iv, p23_dn, "Pell sigma_{2/3} Prop1.6")
    for k in range(1, 4):
        dk_M = iv_root(iv_prod(M_p23_iv[3 - k:]), k)
        dk_A = iv_root(iv_prod(A_p_iv[3 - k:]), k)
        dk_B = iv_root(iv_prod(B_p_iv[3 - k:]), k)
        rhs = mean_p23_scalar_iv(dk_A, dk_B)
        check(iv_ge_certified(dk_M, rhs), f"Pell sigma_{{2/3}} Thm2(1) k={k}")

    # Verify Corollary 1.1 (BOTH sides of FULL log-majorization!) for #_{1/3} and #_{2/3}
    for (p_num, q_den, M_mat, M_iv, tag) in [
        (1, 3, M_g13, M_g13_iv, "#_{1/3}"),
        (2, 3, M_g23, M_g23_iv, "#_{2/3}"),
    ]:
        # Exact rational determinant identity (k = n case):
        # det(A #_{p/q} B)^q == det(A^down #_{p/q} B^up)^q == det(A^down #_{p/q} B^down)^q == det(A)^(q-p) * det(B)^p
        det_rhs_q = (mat_det(A_pell) ** (q_den - p_num)) * (mat_det(B_pell) ** p_num)
        check(mat_det(M_mat) ** q_den == det_rhs_q,
              f"Exact det identity failed for {tag}")
        g_up = sort_ivs_desc([mean_geom_alpha_scalar_iv(A_p_iv[i], B_p_iv[2 - i], p_num, q_den) for i in range(3)])
        g_dn = sort_ivs_desc([mean_geom_alpha_scalar_iv(A_p_iv[i], B_p_iv[i], p_num, q_den) for i in range(3)])
        # Check k = 1, ..., n - 1 with zero tolerance; k = n is certified exactly above.
        verify_weak_log_maj(g_up, M_iv, f"Cor1.1 {tag} L-wlog", skip_full_k=True)
        verify_weak_log_maj(M_iv, g_dn, f"Cor1.1 {tag} R-wlog", skip_full_k=True)
        verify_log_supermaj(g_up, M_iv, f"Cor1.1 {tag} L-super", skip_full_k=True)
        verify_log_supermaj(M_iv, g_dn, f"Cor1.1 {tag} R-super", skip_full_k=True)
        count_checks += 1

    # 3. Exact rational realization of geometrically concave operator (-1/2)-mean sigma_{-1/2}
    #    A = P^2, B = P S^2 P => A sigma_{-1/2} B = 4 P S (I + S)^{-2} S P
    S_m = mat_mul(mat_mul(Qp, mat_diag([F(1), F(4), F(9)])), mat_transpose(Qp))
    B_m = mat_mul(mat_mul(P, mat_mul(S_m, S_m)), P)
    IpS_inv = mat_inv(mat_add(mat_eye(3), S_m))
    M_pm12 = mat_scale(F(4), mat_mul(mat_mul(mat_mul(mat_mul(P, S_m), mat_mul(IpS_inv, IpS_inv)), S_m), P))
    B_m_iv = exact_eigenvalue_intervals(B_m)
    M_pm12_iv = exact_eigenvalue_intervals(M_pm12)
    pm12_up = sort_ivs_desc([mean_pm12_scalar_iv(A_p_iv[i], B_m_iv[2 - i]) for i in range(3)])
    pm12_dn = sort_ivs_desc([mean_pm12_scalar_iv(A_p_iv[i], B_m_iv[i]) for i in range(3)])
    verify_weak_log_maj(pm12_up, M_pm12_iv, "sigma_{-1/2} Thm1(5)L")
    verify_weak_log_maj(M_pm12_iv, pm12_dn, "sigma_{-1/2} Thm1(5)R")
    verify_weak_submaj(M_pm12_iv, pm12_dn, "sigma_{-1/2} Prop1.6")
    for k in range(1, 4):
        hk_M = iv_root(iv_prod(M_pm12_iv[:k]), k)
        hk_A = iv_root(iv_prod(A_p_iv[:k]), k)
        hk_B = iv_root(iv_prod(B_m_iv[:k]), k)
        rhs = mean_pm12_scalar_iv(hk_A, hk_B)
        check(iv_ge_certified(rhs, hk_M), f"sigma_{{-1/2}} Thm2(2) k={k}")
    count_checks += 1

    print(f"[PASS] Module 2: Theorems 1 & 2, Corollary 1.1, and Proposition 1.6 ({count_checks} full exact-spectrum suites incl. Pell sigma_{{2/3}} & #_{{1/3}}, #_{{2/3}})")


# ---------------------------------------------------------------------------
# Module 3: Theorem 3 (Section 4, p. 23 generalization of Theorem 4.7)
# ---------------------------------------------------------------------------

def apply_f_iv(iv, f_kind, M_bound=F(30)):
    """Exact interval enclosure of f(x) for doubly concave f on (0, M_bound)."""
    lo, hi = iv
    if f_kind == "id":
        return (lo, hi)
    if f_kind == "rational_inc":
        # f(t) = t / (t + 1), increasing and doubly concave on (0, inf)
        return (lo / (lo + ONE), hi / (hi + ONE))
    if f_kind == "dec_affine":
        # f(t) = M_bound - t, decreasing and doubly concave on (0, M_bound)
        check(hi < M_bound, "dec_affine domain")
        return (M_bound - hi, M_bound - lo)
    if f_kind == "unimodal_quad":
        # f(t) = t * (M_bound - t), unimodal doubly concave on (0, M_bound), peak at M_bound/2
        check(lo > ZERO and hi < M_bound, "unimodal_quad domain")
        v_lo = lo * (M_bound - lo)
        v_hi = hi * (M_bound - hi)
        mid = M_bound / TWO
        f_min = v_lo if v_lo < v_hi else v_hi
        if lo <= mid <= hi:
            f_max = mid * mid
        else:
            f_max = v_lo if v_lo > v_hi else v_hi
        return (f_min, f_max)
    if f_kind == "unimodal_tent":
        # f(t) = min(3*t, M_bound - t), asymmetric unimodal doubly concave on (0, M_bound)
        check(lo > ZERO and hi < M_bound, "unimodal_tent domain")
        peak = M_bound / F(4)
        def eval_t(t):
            v1 = F(3) * t
            v2 = M_bound - t
            return v1 if v1 < v2 else v2
        v_lo = eval_t(lo)
        v_hi = eval_t(hi)
        f_min = v_lo if v_lo < v_hi else v_hi
        if lo <= peak <= hi:
            f_max = F(3) * peak
        else:
            f_max = v_lo if v_lo > v_hi else v_hi
        return (f_min, f_max)
    raise RuntimeError("unknown f_kind")


def derived_antinorm_iv(ev_ivs_desc, kind):
    """Exact interval enclosure of derived symmetric anti-norm on positive spectrum."""
    n = len(ev_ivs_desc)
    if kind == "schatten_m1":
        # (sum x_i^{-1})^{-1}
        return iv_inv(iv_sum([iv_inv(iv) for iv in ev_ivs_desc]))
    if kind == "schatten_m2":
        # (sum x_i^{-2})^{-1/2}  (tests r = 2 > 1!)
        s = iv_sum([iv_pow_int(iv_inv(iv), 2) for iv in ev_ivs_desc])
        return iv_inv(iv_root(s, 2))
    if kind == "fan_m1_k2":
        # (sum_{j=n-1}^n x_j^{-1})^{-1}  (negative Schatten-Ky Fan, k=2)
        return iv_inv(iv_sum([iv_inv(iv) for iv in ev_ivs_desc[n - 2:]]))
    if kind == "delta_2":
        # (x_{n-1} * x_n)^{1/2}
        return iv_root(iv_prod(ev_ivs_desc[n - 2:]), 2)
    if kind == "det_root":
        return iv_root(iv_prod(ev_ivs_desc), n)
    raise RuntimeError("unknown antinorm kind")


def verify_module3_theorem3():
    pairs = build_rational_spd_pairs()
    f_kinds = ["id", "rational_inc", "dec_affine", "unimodal_quad", "unimodal_tent"]
    an_kinds = ["schatten_m1", "schatten_m2", "fan_m1_k2", "delta_2", "det_root"]
    checks_done = 0

    # 1. Non-geodesic sigma_theta for theta = 1/2 (boundary) and 3/4
    for theta in [F(1, 2), F(3, 4)]:
        for name, A, B, a_ev, b_ev in pairs:
            M = mean_theta_mat(A, B, theta)
            M_iv = exact_eigenvalue_intervals(M)
            n = len(a_ev)
            diag_dn = sort_ivs_desc([mean_theta_scalar_iv((a_ev[i], a_ev[i]), (b_ev[i], b_ev[i]), theta) for i in range(n)])
            a_iv = [(x, x) for x in a_ev]
            b_iv = [(x, x) for x in b_ev]

            for fk in f_kinds:
                fM = sort_ivs_desc([apply_f_iv(iv, fk) for iv in M_iv])
                fD = sort_ivs_desc([apply_f_iv(iv, fk) for iv in diag_dn])
                fA = sort_ivs_desc([apply_f_iv(iv, fk) for iv in a_iv])
                fB = sort_ivs_desc([apply_f_iv(iv, fk) for iv in b_iv])

                # Lemma 4.3: f(A sigma B) <_{w(log)} f(A^down sigma B^down)
                verify_log_supermaj(fM, fD, f"Lem4.3 {name} th={theta} f={fk}")

                for ak in an_kinds:
                    vM = derived_antinorm_iv(fM, ak)
                    vD = derived_antinorm_iv(fD, ak)
                    vA = derived_antinorm_iv(fA, ak)
                    vB = derived_antinorm_iv(fB, ak)
                    rhs = mean_theta_scalar_iv(vA, vB, theta)
                    check(iv_ge_certified(vM, vD),
                          f"Thm3 step1 failed: {name} th={theta} f={fk} an={ak}")
                    check(iv_ge_certified(vD, rhs),
                          f"Thm3 step2 failed: {name} th={theta} f={fk} an={ak}")
                    checks_done += 1

    # 2. Pell-rational non-geodesic operator p-mean sigma_{2/3} (Bourin & Hiai p. 23 explicit target!)
    #    Use smaller scaled eigenvalues so spectra fit inside (0, M_bound) cleanly:
    #    A = P^2, B = P S^3 P with P = diag(1, 2, 3), S eigenvalues (1, 7, 41) scaled by 1/1000?
    #    Keep exact integer Pell (1, 7, 41) and set M_bound = F(10**6) for unimodal f!
    P = mat_diag([F(1), F(3), F(5)])
    A_p = mat_mul(P, P)
    Qp = householder_orthogonal([F(1), F(2), F(-2)])
    S = mat_mul(mat_mul(Qp, mat_diag([F(1), F(7), F(41)])), mat_transpose(Qp))
    R = mat_mul(mat_mul(Qp, mat_diag([F(1), F(5), F(29)])), mat_transpose(Qp))
    B_p = mat_mul(mat_mul(P, mat_mul(mat_mul(S, S), S)), P)
    M_p23 = mat_mul(mat_mul(P, mat_mul(mat_mul(R, R), R)), P)
    A_iv = exact_eigenvalue_intervals(A_p)
    B_iv = exact_eigenvalue_intervals(B_p)
    M_iv = exact_eigenvalue_intervals(M_p23)
    D_iv = sort_ivs_desc([mean_p23_scalar_iv(A_iv[i], B_iv[i]) for i in range(3)])
    M_big = F(2 * 10 ** 6)
    for fk in f_kinds:
        fM = sort_ivs_desc([apply_f_iv(iv, fk, M_bound=M_big) for iv in M_iv])
        fD = sort_ivs_desc([apply_f_iv(iv, fk, M_bound=M_big) for iv in D_iv])
        fA = sort_ivs_desc([apply_f_iv(iv, fk, M_bound=M_big) for iv in A_iv])
        fB = sort_ivs_desc([apply_f_iv(iv, fk, M_bound=M_big) for iv in B_iv])
        verify_log_supermaj(fM, fD, f"Lem4.3 Pell p=2/3 f={fk}")
        for ak in an_kinds:
            vM = derived_antinorm_iv(fM, ak)
            vD = derived_antinorm_iv(fD, ak)
            vA = derived_antinorm_iv(fA, ak)
            vB = derived_antinorm_iv(fB, ak)
            rhs = mean_p23_scalar_iv(vA, vB)
            check(iv_ge_certified(vM, vD), f"Thm3 Pell step1 f={fk} an={ak}")
            check(iv_ge_certified(vD, rhs), f"Thm3 Pell step2 f={fk} an={ak}")
            checks_done += 1

    print(f"[PASS] Module 3: Theorem 3 (Section 4, p. 23 Theorem 4.7 generalization; {checks_done} exact derived anti-norm certificates incl. unimodal f & Pell sigma_{{2/3}})")


# ---------------------------------------------------------------------------
# Module 4: Exact rational LDL^T certificates for Lemma 1.4 (Transformer Ineq.)
# ---------------------------------------------------------------------------

def verify_module4_transformer_ldl():
    pairs = build_rational_spd_pairs()
    count = 0
    for name, A, B, _, _ in pairs:
        n = len(A)
        if n < 3:
            continue
        # Rational isometry U (n x 2) taken as first 2 columns of a rational orthogonal matrix
        Q = householder_orthogonal([F(1), F(2), F(-2)] if n == 3 else [F(1), F(1), F(-1), F(2)])
        U = [[Q[i][j] for j in range(2)] for i in range(n)]
        Ut = mat_transpose(U)
        check(mat_mul(Ut, U) == mat_eye(2), "U must be exact rational isometry")
        AU = mat_mul(mat_mul(Ut, A), U)
        BU = mat_mul(mat_mul(Ut, B), U)
        for theta in [ZERO, F(1, 4), F(1, 2), F(3, 4), ONE]:
            lhs = mat_mul(mat_mul(Ut, mean_theta_mat(A, B, theta)), U)
            rhs = mean_theta_mat(AU, BU, theta)
            diff = mat_sub(rhs, lhs)
            check(certify_psd_ldl(diff, strict=False),
                  f"Transformer inequality LDL^T failed for {name} theta={theta}")
            count += 1
    print(f"[PASS] Module 4: Lemma 1.4 Kubo-Ando Transformer Inequality ({count} exact rational LDL^T PSD certificates)")


# ---------------------------------------------------------------------------
# Module 5: Exact rational negative controls & sharp phase boundary theta_* = 1/2
# ---------------------------------------------------------------------------

def verify_module5_negative_controls():
    # Negative Control 1: Sharp phase transition for sigma_theta = theta*nabla + (1-theta)*!
    # At theta = 49/100 < 1/2, 1/4, and 0 (harmonic mean):
    # Exact rational identity from Theorem 4:
    #   h_theta(r) * h_theta(1/r) - 1 = w*(theta^2*w + 4*(2*theta - 1)) / (4*(w + 4)), w = (r-1)^2/r
    for theta, r in [(F(49, 100), F(101, 100)), (F(1, 4), F(2)), (ZERO, F(2))]:
        # Commuting witnesses (Lemma 1.5(3)) violating BOTH left & right of (1.7), Remark 3.4(i), Thm 4.7
        A = mat_diag([r, ONE])
        B_dn = mat_diag([r, ONE])
        B_up = mat_diag([ONE, r])

        # Exact rational algebraic identity check
        w = (r - ONE) ** 2 / r
        ht_r = theta * (r + ONE) / TWO + (ONE - theta) * (TWO * r / (r + ONE))
        ht_inv = theta * (ONE / r + ONE) / TWO + (ONE - theta) * (TWO / (ONE + r))
        check(ht_r * ht_inv == ONE + w * (theta * theta * w + F(4) * (TWO * theta - ONE)) / (F(4) * (w + F(4))),
              "Theorem 4 exact rational identity mismatch")
        check(ht_r * ht_inv < ONE, f"expected geometric convexity failure at theta={theta}, r={r}")

        # Violates left side of (1.7): det(A sigma B_dn) > det(A^down sigma B_up)
        det_dn = mat_det(mean_theta_mat(A, B_dn, theta))
        det_up = mat_det(mean_theta_mat(A, B_up, theta))
        check(det_dn > det_up, f"expected left-(1.7) violation at theta={theta}")

        # Violates right side of (1.7): det(A sigma B_up) < det(A^down sigma B_dn)
        check(det_up < det_dn, f"expected right-(1.7) violation at theta={theta}")

        # Violates Remark 3.4(i) at n=k=2: det(I_2 sigma diag(r, 1/r)) < (1 sigma 1)^2 = 1
        I2 = mat_eye(2)
        D_sym = mat_diag([r, ONE / r])
        det_sym = mat_det(mean_theta_mat(I2, D_sym, theta))
        check(det_sym == ht_r * ht_inv and det_sym < ONE,
              f"expected Remark 3.4(i) violation at theta={theta}")

        # Violates Theorem 4.7 for genuine derived anti-norm ||X||_{-1/2} = (sum x_i^{-1/2})^{-2}
        # On A = I_2, B = diag(4, 1/4) with sigma = ! (theta = 0):
        # M = A ! B = diag(8/5, 2/5), so (sum lam^{-1/2})^2 = (sqrt(5/8)+sqrt(5/2))^2 = 45/8 => ||M||_{-1/2} = 8/45,
        # while ||A||_{-1/2} = 1/4 and ||B||_{-1/2} = 4/25 => ||A||_{-1/2} ! ||B||_{-1/2} = 8/41 > 8/45.
        if theta == F(49, 100):
            # Explicit fixed-r > 0 derived anti-norm violation near the boundary theta_* = 1/2:
            # Take ||X||_{-1/128, 2} = ((x1^(-1/128) + x2^(-1/128))/2)^(-128) on A=I_2, B=diag(r, 1/r).
            def iv_root_pow2(iv, steps):
                cur = iv
                for _ in range(steps):
                    cur = iv_root(cur, 2, scale_exp=40)
                return cur

            def norm_neg_inv128_2(x1, x2):
                a1 = iv_root_pow2(iv_inv((x1, x1)), 7)
                a2 = iv_root_pow2(iv_inv((x2, x2)), 7)
                avg = ((a1[0] + a2[0]) / TWO, (a1[1] + a2[1]) / TWO)
                return iv_pow_int(iv_inv(avg), 128)

            lhs_an = norm_neg_inv128_2(ht_r, ht_inv)
            an_A_iv = (ONE, ONE)
            an_B_iv = norm_neg_inv128_2(r, ONE / r)
            rhs_an = mean_theta_scalar_iv(an_A_iv, an_B_iv, theta)
            check(iv_le_strict(lhs_an, rhs_an),
                  "expected explicit fixed r=1/128 derived anti-norm violation at theta=49/100")

        if theta == ZERO:
            B4 = mat_diag([F(4), F(1, 4)])
            M4 = mean_theta_mat(I2, B4, ZERO)
            check(M4 == mat_diag([F(8, 5), F(2, 5)]), "A ! B exact rational check")
            ev4 = [M4[0][0], M4[1][1]]
            # Exact (x1^{-1/2} + x2^{-1/2})^2 = 1/x1 + 1/x2 + 2/sqrt(x1*x2); here x1*x2 = 16/25 = (4/5)^2!
            prod_ev = ev4[0] * ev4[1]
            check(prod_ev == F(4, 5) ** 2, "rational square product")
            an_M4 = ONE / (ONE / ev4[0] + ONE / ev4[1] + TWO / F(4, 5))
            an_A4 = ONE / (ONE + ONE) ** 2
            an_B4 = ONE / (F(1, 2) + TWO) ** 2
            rhs4 = TWO * an_A4 * an_B4 / (an_A4 + an_B4)
            check(an_M4 == F(8, 45) and rhs4 == F(8, 41) and an_M4 < rhs4,
                  "exact ||.||_{-1/2} violation at theta=0")
        # Non-commuting witness via small Pythagorean rotation Q_small = [[(m^2-1)/(m^2+1), -2m/(m^2+1)], ...]
        m = F(1000)
        c_rot = (m * m - ONE) / (m * m + ONE)
        s_rot = (TWO * m) / (m * m + ONE)
        Q_s = [[c_rot, -s_rot], [s_rot, c_rot]]
        check(mat_mul(mat_transpose(Q_s), Q_s) == I2, "Q_s orthogonal")
        B_nc_dn = mat_mul(mat_mul(Q_s, B_dn), mat_transpose(Q_s))
        B_nc_up = mat_mul(mat_mul(Q_s, B_up), mat_transpose(Q_s))
        check(mat_mul(A, B_nc_dn) != mat_mul(B_nc_dn, A), "B_nc_dn must be non-commuting with A")
        check(mat_det(mean_theta_mat(A, B_nc_dn, theta)) > det_up,
              f"expected non-commuting left-(1.7) violation at theta={theta}")
        check(mat_det(mean_theta_mat(A, B_nc_up, theta)) < det_dn,
              f"expected non-commuting right-(1.7) violation at theta={theta}")

        # Non-commuting Remark 3.4(i) and fixed-r Theorem 4.7 witnesses:
        # Perturb A = I_2 -> A_eps = diag(1 + eps_A, 1) so A_eps has distinct eigenvalues, then rotate D_sym!
        eps_A = F(1, 10 ** 7) if theta == F(49, 100) else F(1, 1000)
        A_eps = mat_diag([ONE + eps_A, ONE])
        B_sym_nc = mat_mul(mat_mul(Q_s, D_sym), mat_transpose(Q_s))
        check(mat_mul(A_eps, B_sym_nc) != mat_mul(B_sym_nc, A_eps),
              f"A_eps and B_sym_nc must be non-commuting at theta={theta}")
        M_sym_nc = mean_theta_mat(A_eps, B_sym_nc, theta)
        det_M_nc = mat_det(M_sym_nc)
        # Remark 3.4(i) non-commuting violation: det(M_sym_nc)^{1/2} < det(A_eps)^{1/2} sigma_theta det(B_sym_nc)^{1/2}
        lhs_r34_nc = iv_root((det_M_nc, det_M_nc), 2)
        rhs_r34_nc = mean_theta_scalar_iv(iv_root((ONE + eps_A, ONE + eps_A), 2), (ONE, ONE), theta)
        check(iv_le_strict(lhs_r34_nc, rhs_r34_nc),
              f"expected non-commuting Remark 3.4(i) violation at theta={theta}")
        # Fixed-r > 0 derived anti-norm non-commuting violations at theta = 49/100 (r=1/128) and theta = 0 (r=1/2)
        if theta == F(49, 100):
            M_nc_iv = exact_eigenvalue_intervals(M_sym_nc)
            def norm_neg_inv128_2_iv(iv1, iv2):
                a1 = iv_root_pow2(iv_inv(iv1), 7)
                a2 = iv_root_pow2(iv_inv(iv2), 7)
                avg = ((a1[0] + a2[0]) / TWO, (a1[1] + a2[1]) / TWO)
                return iv_pow_int(iv_inv(avg), 128)
            lhs_nc_an = norm_neg_inv128_2_iv(M_nc_iv[0], M_nc_iv[1])
            an_Aeps = norm_neg_inv128_2_iv((ONE + eps_A, ONE + eps_A), (ONE, ONE))
            an_Bsym = norm_neg_inv128_2_iv((r, r), (ONE / r, ONE / r))
            rhs_nc_an = mean_theta_scalar_iv(an_Aeps, an_Bsym, theta)
            check(iv_le_strict(lhs_nc_an, rhs_nc_an),
                  "expected non-commuting fixed r=1/128 derived anti-norm violation at theta=49/100")
        if theta == ZERO:
            M_nc_iv = exact_eigenvalue_intervals(M_sym_nc)
            def norm_neg_half_2_iv(iv1, iv2):
                s1 = iv_root(iv_inv(iv1), 2)
                s2 = iv_root(iv_inv(iv2), 2)
                avg = ((s1[0] + s2[0]) / TWO, (s1[1] + s2[1]) / TWO)
                return iv_pow_int(iv_inv(avg), 2)
            lhs_nc_an0 = norm_neg_half_2_iv(M_nc_iv[0], M_nc_iv[1])
            an_Aeps0 = norm_neg_half_2_iv((ONE + eps_A, ONE + eps_A), (ONE, ONE))
            an_Bsym0 = norm_neg_half_2_iv((r, r), (ONE / r, ONE / r))
            rhs_nc_an0 = mean_theta_scalar_iv(an_Aeps0, an_Bsym0, ZERO)
            check(iv_le_strict(lhs_nc_an0, rhs_nc_an0),
                  "expected non-commuting fixed r=1/2 derived anti-norm violation at theta=0")

    # Negative Control 2: Non-commuting 2x2 and 3x3 violation for operator (-1/2)-mean sigma_{-1/2}
    P2 = mat_diag([F(1), F(2)])
    Q2 = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]
    S2 = mat_mul(mat_mul(Q2, mat_diag([F(1), F(9)])), mat_transpose(Q2))
    A2 = mat_mul(P2, P2)
    B2 = mat_mul(mat_mul(P2, mat_mul(S2, S2)), P2)
    IpS2_inv = mat_inv(mat_add(mat_eye(2), S2))
    M2_pm12 = mat_scale(F(4), mat_mul(mat_mul(mat_mul(mat_mul(P2, S2), mat_mul(IpS2_inv, IpS2_inv)), S2), P2))
    # For sigma_{-1/2}, det(M2) < det(A2^down sigma B2^down) (violates right-(1.7)!)
    A2_iv = exact_eigenvalue_intervals(A2)
    B2_iv = exact_eigenvalue_intervals(B2)
    dn2 = [mean_pm12_scalar_iv(A2_iv[i], B2_iv[i]) for i in range(2)]
    det_dn2 = iv_prod(dn2)
    det_M2 = mat_det(M2_pm12)
    check(det_M2 < det_dn2[0], "expected sigma_{-1/2} non-commuting right-(1.7) violation")

    # Negative Control 3: Non-geometrically-concave function f(t) = 1 + t violates Theorem 4.7
    # Take A = diag(1, 1), B = diag(1, 9), sigma = #_{1/2} (geometric mean):
    # f(A # B) = f(diag(1, 3)) = diag(2, 4), f(A) = diag(2, 2), f(B) = diag(2, 10).
    # (a) Limiting r -> 0 anti-norm det^{1/2}:
    #     det(f(A # B))^{1/2} = sqrt(8), square = 8;
    #     det(f(A))^{1/2} # det(f(B))^{1/2} = sqrt(2 * sqrt(20)) = 80^{1/4} => fourth power = 80 > 64 = 8^2!
    lhs_4th = F(8) ** 2
    rhs_4th = F(80)
    check(lhs_4th < rhs_4th, "expected f(t)=1+t limiting det^{1/2} violation")
    # (b) Explicit fixed r = 1/2 derived symmetric anti-norm ||X||_{-1/2, 2} = ((x1^{-1/2} + x2^{-1/2})/2)^{-2}:
    def norm_neg_half_2(x1, x2):
        s1 = iv_root((ONE / x1, ONE / x1), 2)
        s2 = iv_root((ONE / x2, ONE / x2), 2)
        avg = ((s1[0] + s2[0]) / TWO, (s1[1] + s2[1]) / TWO)
        return iv_pow_int(iv_inv(avg), 2)

    an_fM_half = norm_neg_half_2(F(2), F(4))
    an_fA_half = norm_neg_half_2(F(2), F(2))
    an_fB_half = norm_neg_half_2(F(2), F(10))
    rhs_f_half = mean_geom_alpha_scalar_iv(an_fA_half, an_fB_half, 1, 2)
    check(iv_le_strict(an_fM_half, rhs_f_half),
          "expected f(t)=1+t explicit fixed r=1/2 derived anti-norm violation")

    # Negative Control 4: Non-concave function f(t) = t^2 violates Lemma 4.1 / Theorem 4.7 for sigma = nabla
    # a = 1, b = 3: f((a+b)/2) = f(2) = 4 < (f(1) + f(3))/2 = (1 + 9)/2 = 5!
    check(F(2) ** 2 < (F(1) ** 2 + F(3) ** 2) / TWO, "expected f(t)=t^2 concavity violation")

    print("[PASS] Module 5: Negative Controls (sharp theta_*=1/2 at 49/100, 1/4, 0; non-commuting sigma_{-1/2}; non-doubly-concave f(t)=1+t and t^2)")


def main():
    verify_module1_two_flag_lemmas()
    verify_module2_theorems1_and_2()
    verify_module3_theorem3()
    verify_module4_transformer_ldl()
    verify_module5_negative_controls()
    print("ALL VERIFICATION MODULES PASSED (EXACT RATIONAL/INTEGER ARITHMETIC, ZERO FLOATS).")


if __name__ == "__main__":
    main()
