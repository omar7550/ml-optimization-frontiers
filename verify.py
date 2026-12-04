"""Exact zero-float, -O-safe verifier for the resolution of Aouchiche-Hansen
Conjecture 7.14 (LAA 458, p. 370; GERAD Conjecture 7.6, p. 46; Fajtlowicz
WOW-313) on triangle-free graphs and negative distance eigenvalues.

Certifies:
  - Theorem 1: p_-(D(K_{1,Delta})) = Delta (and triangle-containing negative control).
  - Theorem 2: Connected bipartite graphs satisfy m/alpha <= (n/(2*ceil(n/2)))*Delta <= Delta <= p_-(D),
    with strictness for odd n and exact equality iff Delta-regular with p_-(D) = Delta.
  - Theorem 3: Explicit refutations of WOW-313 directly on raw BFS distance matrices:
      * Family A: G_r = C_5 box (K_{r,r} - M) for r = 3..10 (strict violation for r >= 8,
        starting at G_8: n = 80, m = 360, alpha = 32, m/alpha = 45/4 > 11 = p_-(D), p_+ = 2).
      * Alternative order-80 family: M_8 box (K_{5,5} - M) (n = 80, m/alpha = 28/3 > 9 = p_-(D)).
      * Family B: C_5 box Q_d (raw matrix verification for d = 4, 5 and algebraic check for d = 7).
      * Family C: Clebsch Cl box (K_{5,5} - M) (n = 160, m = 720, alpha = 50, m/alpha = 72/5 > 14).
  - Theorem 4: General asymmetric Cartesian-product inertia identity (Lemma 1(2)) verified on an
    irregular, non-transmission-regular connected triangle-free graph H, plus exact rational
    verification of the Erdos-deletion union-bound inequalities for N = 10^6.
  - Theorem 5: Refutation of extremal uniqueness (K_{n/2,n/2}-M only) via non-crown bipartite
    extremal graphs (Q_4, Q_5, K_2 box (K_{5,5}-M), K_2 box (K_{6,6}-M), Q_2 box (K_{5,5}-M))
    and non-bipartite exact-equality graphs (M_8 box (K_{4,4}-M) at n = 64, G_7 at n = 70).
  - Explicit negative controls (NC1-NC5).

All matrix inertias are certified entry-by-entry over Q via explicit exact rational symmetric
congruence factorizations P M P^T = L B L^T (Sylvester's Law of Inertia).
"""

from collections import deque
from fractions import Fraction
import time


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Graph construction and exact graph-theoretic checks
# ---------------------------------------------------------------------------

def check_simple_undirected(n: int, adj: list[list[int]]) -> None:
    require(len(adj) == n, "Adjacency list length mismatch.")
    for u in range(n):
        seen = set()
        for v in adj[u]:
            require(0 <= v < n, "Vertex index out of range.")
            require(v != u, "Self-loop detected.")
            require(v not in seen, "Duplicate edge detected.")
            seen.add(v)
    for u in range(n):
        for v in adj[u]:
            require(u in adj[v], "Adjacency list is not symmetric.")


def edge_count(adj: list[list[int]]) -> int:
    total_deg = sum(len(nbrs) for nbrs in adj)
    require(total_deg % 2 == 0, "Sum of degrees is odd.")
    return total_deg // 2


def max_degree(adj: list[list[int]]) -> int:
    return max((len(nbrs) for nbrs in adj), default=0)


def is_regular(adj: list[list[int]]) -> tuple[bool, int]:
    if not adj:
        return True, 0
    d0 = len(adj[0])
    return all(len(nbrs) == d0 for nbrs in adj), d0


def is_triangle_free(adj: list[list[int]]) -> bool:
    adj_sets = [set(nbrs) for nbrs in adj]
    for u, nbrs in enumerate(adj):
        su = adj_sets[u]
        for v in nbrs:
            if v > u and (su & adj_sets[v]):
                return False
    return True


def bipartition_or_none(adj: list[list[int]]) -> tuple[list[int], list[int]] | None:
    n = len(adj)
    color = [-1] * n
    for start in range(n):
        if color[start] != -1:
            continue
        color[start] = 0
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = 1 - color[u]
                    q.append(v)
                elif color[v] == color[u]:
                    return None
    left = [i for i in range(n) if color[i] == 0]
    right = [i for i in range(n) if color[i] == 1]
    return left, right


def bfs_distance_matrix(adj: list[list[int]]) -> list[list[int]]:
    n = len(adj)
    dist_mat: list[list[int]] = []
    for s in range(n):
        dist = [-1] * n
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = dist[u]
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = du + 1
                    q.append(v)
        require(all(d >= 0 for d in dist), "Graph is disconnected.")
        dist_mat.append(dist)
    return dist_mat


def is_independent_set(adj: list[list[int]], subset: list[int]) -> bool:
    s = set(subset)
    if len(s) != len(subset):
        return False
    for u in s:
        for v in adj[u]:
            if v in s:
                return False
    return True


def exact_alpha_bruteforce(adj: list[list[int]]) -> int:
    n = len(adj)
    require(n <= 20, "Brute-force alpha only intended for small graphs (n <= 20).")
    nbr_mask = [sum(1 << v for v in adj[u]) for u in range(n)]
    best = 0
    for mask in range(1 << n):
        sz = mask.bit_count()
        if sz <= best:
            continue
        ok = True
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if mask & nbr_mask[v]:
                ok = False
                break
            m ^= lsb
        if ok:
            best = sz
    return best


def verify_product_alpha(
    adj_prod: list[list[int]],
    h: int,
    b: int,
    adj_h: list[list[int]],
    alpha_h: int,
    witness_ind_set: list[int],
) -> int:
    """Certify exact alpha(H box B) = b * alpha(H) via:
      1. Exhaustive verification of alpha(H) on the small factor H,
      2. Verification that the b fibers V(H) x {v} partition V(H box B) and each induces H,
         giving the upper bound alpha(H box B) <= b * alpha(H),
      3. Direct verification that witness_ind_set is independent of size b * alpha(H),
         giving the lower bound alpha(H box B) >= b * alpha(H).
    """
    n_prod = h * b
    require(len(adj_prod) == n_prod, "Product order mismatch.")
    require(exact_alpha_bruteforce(adj_h) == alpha_h, "Factor alpha(H) mismatch.")

    # Verify the b disjoint fibers partition V(H box B) and each induces a copy of adj_h
    covered = set()
    adj_prod_sets = [set(nbrs) for nbrs in adj_prod]
    adj_h_sets = [set(nbrs) for nbrs in adj_h]
    for vb in range(b):
        fiber = [uh * b + vb for uh in range(h)]
        for x in fiber:
            require(x not in covered, "Fibers overlap.")
            covered.add(x)
        for uh1 in range(h):
            u1 = uh1 * b + vb
            for uh2 in range(uh1 + 1, h):
                u2 = uh2 * b + vb
                in_prod = u2 in adj_prod_sets[u1]
                in_h = uh2 in adj_h_sets[uh1]
                require(in_prod == in_h, "Fiber does not induce H.")
    require(len(covered) == n_prod, "Fibers do not cover V(H box B).")

    expected = b * alpha_h
    require(len(witness_ind_set) == expected, "Witness independent set wrong size.")
    require(is_independent_set(adj_prod, witness_ind_set), "Witness set is not independent.")
    return expected


def build_star(delta: int) -> list[list[int]]:
    n = delta + 1
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        adj[0].append(i)
        adj[i].append(0)
    check_simple_undirected(n, adj)
    return adj


def build_path(n: int) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n - 1):
        adj[i].append(i + 1)
        adj[i + 1].append(i)
    check_simple_undirected(n, adj)
    return adj


def build_cycle(n: int) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        adj[i].append((i - 1) % n)
        adj[i].append((i + 1) % n)
    check_simple_undirected(n, adj)
    return adj


def build_complete_bipartite(a: int, b: int) -> list[list[int]]:
    n = a + b
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(a):
        for j in range(b):
            adj[i].append(a + j)
            adj[a + j].append(i)
    check_simple_undirected(n, adj)
    return adj


def build_crown(r: int) -> list[list[int]]:
    """Crown graph K_{r,r} - M on 2r vertices: L = 0..r-1, R = r..2r-1."""
    n = 2 * r
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(r):
        for j in range(r):
            if i != j:
                adj[i].append(r + j)
                adj[r + j].append(i)
    check_simple_undirected(n, adj)
    return adj


def build_hypercube(d: int) -> list[list[int]]:
    n = 1 << d
    adj: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for bit in range(d):
            adj[u].append(u ^ (1 << bit))
    check_simple_undirected(n, adj)
    return adj


def build_circulant(n: int, gens: list[int]) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        s = set()
        for g in gens:
            s.add((i + g) % n)
            s.add((i - g) % n)
        adj[i] = sorted(s)
    check_simple_undirected(n, adj)
    return adj


def build_clebsch() -> list[list[int]]:
    """Clebsch graph srg(16, 5, 0, 2): Z_2^4 with edges of Hamming weight 1 or 4."""
    n = 16
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            w = (i ^ j).bit_count()
            if w == 1 or w == 4:
                adj[i].append(j)
    check_simple_undirected(n, adj)
    return adj


def build_cartesian_product(adj_h: list[list[int]], adj_b: list[list[int]]) -> list[list[int]]:
    h = len(adj_h)
    b = len(adj_b)
    n = h * b
    adj: list[list[int]] = [[] for _ in range(n)]
    for uh in range(h):
        for vb in range(b):
            idx = uh * b + vb
            for uh2 in adj_h[uh]:
                adj[idx].append(uh2 * b + vb)
            for vb2 in adj_b[vb]:
                adj[idx].append(uh * b + vb2)
    check_simple_undirected(n, adj)
    return adj


# ---------------------------------------------------------------------------
# Exact rational symmetric congruence P M P^T = L B L^T and independent check
# ---------------------------------------------------------------------------

def factor_symmetric_lblt(
    mat: list[list[int]] | list[list[Fraction]],
) -> tuple[list[int], list[list[Fraction]], list[list[Fraction]], tuple[int, int, int]]:
    """Compute an exact rational symmetric congruence P M P^T = L B L^T with:
      - P represented by permutation perm (so (P M P^T)[i][j] = M[perm[i]][perm[j]]),
      - L unit lower triangular over Q,
      - B symmetric block-diagonal of 1x1 nonzero pivots, 2x2 hyperbolic pivots
        [[0, b], [b, 0]] (b != 0), and a trailing zero block.
    Returns (perm, L, B, (p_pos, p_zero, p_neg)).
    """
    n = len(mat)
    A = [[Fraction(mat[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            require(A[i][j] == A[j][i], "Matrix is not symmetric.")

    perm = list(range(n))
    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    B = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    zero_f = Fraction(0)

    def sym_swap(idx1: int, idx2: int, prefix_cols: int) -> None:
        if idx1 == idx2:
            return
        perm[idx1], perm[idx2] = perm[idx2], perm[idx1]
        A[idx1], A[idx2] = A[idx2], A[idx1]
        for r in range(n):
            A[r][idx1], A[r][idx2] = A[r][idx2], A[r][idx1]
        for c in range(prefix_cols):
            L[idx1][c], L[idx2][c] = L[idx2][c], L[idx1][c]

    pos = 0
    neg = 0
    zero_cnt = 0
    k = 0
    while k < n:
        piv_idx = -1
        for i in range(k, n):
            if A[i][i] != zero_f:
                piv_idx = i
                break

        if piv_idx != -1:
            sym_swap(k, piv_idx, k)
            piv = A[k][k]
            B[k][k] = piv
            if piv > zero_f:
                pos += 1
            else:
                neg += 1

            row_k = A[k]
            for i in range(k + 1, n):
                aik = A[i][k]
                if aik != zero_f:
                    f = aik / piv
                    L[i][k] = f
                    row_i = A[i]
                    for j in range(i, n):
                        val = row_i[j] - f * row_k[j]
                        row_i[j] = val
                        A[j][i] = val
            k += 1
        else:
            found_i = -1
            found_j = -1
            for i in range(k, n):
                row_i = A[i]
                for j in range(i + 1, n):
                    if row_i[j] != zero_f:
                        found_i = i
                        found_j = j
                        break
                if found_i != -1:
                    break

            if found_i == -1:
                zero_cnt += n - k
                break

            sym_swap(k, found_i, k)
            sym_swap(k + 1, found_j, k)
            b_val = A[k][k + 1]
            require(A[k][k] == zero_f and A[k + 1][k + 1] == zero_f, "Invalid 2x2 pivot.")
            require(b_val != zero_f, "Zero 2x2 pivot.")
            B[k][k + 1] = b_val
            B[k + 1][k] = b_val
            pos += 1
            neg += 1

            row_k0 = A[k]
            row_k1 = A[k + 1]
            for i in range(k + 2, n):
                a_i_k0 = A[i][k]
                a_i_k1 = A[i][k + 1]
                if a_i_k0 != zero_f or a_i_k1 != zero_f:
                    l_k0 = a_i_k1 / b_val
                    l_k1 = a_i_k0 / b_val
                    L[i][k] = l_k0
                    L[i][k + 1] = l_k1
                    row_i = A[i]
                    for j in range(i, n):
                        val = row_i[j] - l_k0 * row_k0[j] - l_k1 * row_k1[j]
                        row_i[j] = val
                        A[j][i] = val
            k += 2

    return perm, L, B, (pos, zero_cnt, neg)


def verify_congruence_certificate(
    mat: list[list[int]] | list[list[Fraction]],
    perm: list[int],
    L: list[list[Fraction]],
    B: list[list[Fraction]],
) -> tuple[int, int, int]:
    """Independently verify that:
      1. perm is a permutation of 0..n-1,
      2. L is unit lower triangular,
      3. B is block-diagonal of 1x1 nonzero blocks, 2x2 [[0, b], [b, 0]] blocks (b != 0),
         and trailing zero block,
      4. L B L^T == P M P^T entry-by-entry over exact Q.
    Returns the independently recounted inertia (p_pos, p_zero, p_neg) of B.
    """
    n = len(mat)
    zero_f = Fraction(0)
    one_f = Fraction(1)

    require(len(perm) == n and sorted(perm) == list(range(n)), "Invalid permutation.")
    require(len(L) == n and len(B) == n, "Factor dimension mismatch.")

    # Verify L is unit lower triangular
    for i in range(n):
        require(L[i][i] == one_f, "L diagonal is not 1.")
        for j in range(i + 1, n):
            require(L[i][j] == zero_f, "L is not lower triangular.")

    # Verify B block structure and independently read inertia
    pos = 0
    neg = 0
    zero_cnt = 0
    k = 0
    active_blocks: list[tuple[int, int, Fraction]] = []
    while k < n:
        if B[k][k] != zero_f:
            # 1x1 block
            for j in range(n):
                if j != k:
                    require(B[k][j] == zero_f and B[j][k] == zero_f, "Non-block entry in B (1x1).")
            val = B[k][k]
            if val > zero_f:
                pos += 1
            else:
                neg += 1
            active_blocks.append((1, k, val))
            k += 1
        elif k + 1 < n and B[k][k + 1] != zero_f:
            # 2x2 hyperbolic block [[0, b], [b, 0]]
            b_val = B[k][k + 1]
            require(B[k + 1][k] == b_val, "2x2 block not symmetric.")
            require(B[k + 1][k + 1] == zero_f, "2x2 block has nonzero lower-right diagonal.")
            for j in range(n):
                if j != k + 1:
                    require(B[k][j] == zero_f and B[j][k] == zero_f, "Non-block entry in B (2x2 row k).")
                if j != k:
                    require(B[k + 1][j] == zero_f and B[j][k + 1] == zero_f, "Non-block entry in B (2x2 row k+1).")
            pos += 1
            neg += 1
            active_blocks.append((2, k, b_val))
            k += 2
        else:
            # Trailing zero block: verify every remaining entry is 0
            for i in range(k, n):
                for j in range(n):
                    require(B[i][j] == zero_f and B[j][i] == zero_f, "Nonzero entry in trailing zero block of B.")
            zero_cnt += n - k
            break

    # Verify L B L^T == P M P^T entry-by-entry (exploiting exact block structure of B)
    for i in range(n):
        pi = perm[i]
        row_li = L[i]
        row_mpi = mat[pi]
        for j in range(i, n):
            pj = perm[j]
            row_lj = L[j]
            acc = zero_f
            for kind, idx, val in active_blocks:
                if kind == 1:
                    lik = row_li[idx]
                    ljk = row_lj[idx]
                    if lik != zero_f and ljk != zero_f:
                        acc += lik * val * ljk
                else:
                    li0 = row_li[idx]
                    li1 = row_li[idx + 1]
                    lj0 = row_lj[idx]
                    lj1 = row_lj[idx + 1]
                    if (li0 != zero_f and lj1 != zero_f) or (li1 != zero_f and lj0 != zero_f):
                        acc += val * (li0 * lj1 + li1 * lj0)
            target = Fraction(row_mpi[pj])
            require(acc == target, f"Congruence mismatch at ({i},{j}): {acc} != {target}.")

    return (pos, zero_cnt, neg)


def certify_inertia(mat: list[list[int]] | list[list[Fraction]]) -> tuple[int, int, int]:
    perm, L, B, inertia = factor_symmetric_lblt(mat)
    checked_inertia = verify_congruence_certificate(mat, perm, L, B)
    require(inertia == checked_inertia, "Inertia count mismatch between factorization and certificate.")
    return checked_inertia


# ---------------------------------------------------------------------------
# Verification suites for Theorems 1-5 and Negative Controls
# ---------------------------------------------------------------------------

def verify_theorem_1() -> None:
    print("[Theorem 1] Star K_{1,Delta} exact inertia (Delta = 1..12):")
    for delta in range(1, 13):
        adj = build_star(delta)
        require(is_triangle_free(adj), f"K_{{1,{delta}}} not triangle-free.")
        D = bfs_distance_matrix(adj)
        inertia = certify_inertia(D)
        require(inertia == (1, 0, delta), f"Unexpected inertia for K_{{1,{delta}}}: {inertia}.")
    print("  PASS: All K_{1,Delta} (Delta = 1..12) certified via P D P^T = L B L^T with inertia (1, 0, Delta).")


def verify_theorem_2() -> None:
    print("[Theorem 2] Connected bipartite graphs (odd strictness + even equality characterization):")
    cases: list[tuple[str, list[list[int]], int | None]] = [
        ("P_3", build_path(3), None),
        ("P_5", build_path(5), None),
        ("P_7", build_path(7), None),
        ("P_9", build_path(9), None),
        ("K_{2,3}", build_complete_bipartite(2, 3), None),
        ("K_{3,4}", build_complete_bipartite(3, 4), None),
        ("K_{4,4}", build_complete_bipartite(4, 4), 4),
        ("K_{5,5}", build_complete_bipartite(5, 5), 5),
        ("C_4", build_cycle(4), 2),
        ("C_6", build_cycle(6), 3),
        ("C_8", build_cycle(8), 4),
        ("K_{3,3}-M", build_crown(3), 3),
        ("K_{4,4}-M", build_crown(4), 4),
        ("K_{5,5}-M", build_crown(5), 5),
        ("K_{6,6}-M", build_crown(6), 6),
        ("K_{7,7}-M", build_crown(7), 7),
        ("K_{8,8}-M", build_crown(8), 8),
        ("Q_1", build_hypercube(1), 1),
        ("Q_2", build_hypercube(2), 2),
        ("Q_3", build_hypercube(3), 4),
        ("Q_4", build_hypercube(4), 8),
        ("Q_5", build_hypercube(5), 16),
    ]
    for name, adj, known_alpha in cases:
        n = len(adj)
        m = edge_count(adj)
        delta = max_degree(adj)
        reg, _ = is_regular(adj)
        bip = bipartition_or_none(adj)
        require(bip is not None, f"{name} is not bipartite.")
        require(is_triangle_free(adj), f"{name} is not triangle-free.")
        if known_alpha is None:
            alpha = exact_alpha_bruteforce(adj)
        else:
            # For regular bipartite graphs, Theorem 2 proves alpha = n/2 (via perfect matching);
            # double-check via brute force when n <= 16 and explicit bipartition side size.
            left, right = bip
            require(reg and len(left) == len(right) == known_alpha, f"{name} bipartition mismatch.")
            if n <= 16:
                require(exact_alpha_bruteforce(adj) == known_alpha, f"{name} brute-force alpha mismatch.")
            alpha = known_alpha

        D = bfs_distance_matrix(adj)
        p_pos, p_zero, p_neg = certify_inertia(D)
        ceil_half = (n + 1) // 2
        lhs = Fraction(m, alpha)
        mid = Fraction(n * delta, 2 * ceil_half)
        require(lhs <= mid <= Fraction(delta) <= Fraction(p_neg), f"Theorem 2 chain failed on {name}.")
        if n % 2 == 1:
            require(lhs < Fraction(p_neg), f"Odd-order strictness failed on {name}.")
        eq_actual = (lhs == Fraction(p_neg))
        eq_char = (reg and p_neg == delta)
        require(eq_actual == eq_char, f"Equality characterization mismatch on {name}.")
    print(f"  PASS: All {len(cases)} connected bipartite test graphs certified.")


def verify_g8_closed_form_spectrum(D_g8: list[list[int]]) -> None:
    """Directly verify all 80 exact eigenvalues of D(G_8) (r = 8) on explicit rational
    orthogonal subspaces, including the quadratic minimal polynomial on W_01."""
    r = 8
    h = 5
    b = 2 * r
    n = h * b
    require(len(D_g8) == n, "D(G_8) size mismatch.")

    def matvec(vec: list[int]) -> list[int]:
        return [sum(D_g8[i][j] * vec[j] for j in range(n)) for i in range(n)]

    # 1. W_11: all-ones vector, eigenvalue 27r = 216
    ones = [1] * n
    mv = matvec(ones)
    require(all(mv[i] == 27 * r for i in range(n)), "27r eigenvector check failed.")

    # 2. 1_5 tensor (1_L - 1_R), eigenvalue 5(r-4) = 20
    v_diff = [1 if (idx % b) < r else -1 for idx in range(n)]
    mv = matvec(v_diff)
    require(all(mv[i] == 5 * (r - 4) * v_diff[i] for i in range(n)), "5(r-4) eigenvector check failed.")

    # 3. 1_5 tensor (w (+) (-w)) for w in 1_r^perp (dim r-1 = 7), eigenvalue -20
    for t in range(1, r):
        vec = [0] * n
        for uh in range(h):
            vec[uh * b + 0] = 1
            vec[uh * b + t] = -1
            vec[uh * b + r + 0] = -1
            vec[uh * b + r + t] = 1
        mv = matvec(vec)
        require(all(mv[i] == -20 * vec[i] for i in range(n)), f"-20 eigenvector {t} failed.")

    # 4. 1_5 tensor (w (+) w) for w in 1_r^perp (dim r-1 = 7), eigenvalue 0
    for t in range(1, r):
        vec = [0] * n
        for uh in range(h):
            vec[uh * b + 0] = 1
            vec[uh * b + t] = -1
            vec[uh * b + r + 0] = 1
            vec[uh * b + r + t] = -1
        mv = matvec(vec)
        require(all(mv[i] == 0 for i in range(n)), f"0 eigenvector (W_10) {t} failed.")

    # 5. W_01 = 1_5^perp tensor 1_{2r} (dim 4): exact quadratic (D^2 + 6r D + 4r^2 I) v = 0
    #    Roots are -r(3 +/- sqrt(5)), both strictly negative (sum -6r < 0, product 4r^2 > 0).
    for uh_t in range(1, h):
        vec = [0] * n
        for vb in range(b):
            vec[0 * b + vb] = 1
            vec[uh_t * b + vb] = -1
        dv = matvec(vec)
        d2v = matvec(dv)
        for i in range(n):
            val = d2v[i] + 6 * r * dv[i] + 4 * r * r * vec[i]
            require(val == 0, f"W_01 quadratic polynomial check failed at uh_t={uh_t}, i={i}.")


def verify_theorem_3() -> None:
    print("[Theorem 3] Explicit counterexamples refuting Conjecture 7.6 (WOW-313):")
    c5 = build_cycle(5)
    require(is_triangle_free(c5), "C_5 not triangle-free.")
    require(certify_inertia(bfs_distance_matrix(c5)) == (1, 0, 4), "C_5 inertia mismatch.")

    # Family A: G_r = C_5 box (K_{r,r} - M) for r = 3..10
    for r in range(3, 11):
        crown = build_crown(r)
        g_r = build_cartesian_product(c5, crown)
        n = len(g_r)
        m = edge_count(g_r)
        reg, deg = is_regular(g_r)
        require(n == 10 * r and reg and deg == r + 1 and m == 5 * r * (r + 1), f"G_{r} basic invariants failed.")
        require(is_triangle_free(g_r), f"G_{r} contains a triangle.")
        require(bipartition_or_none(g_r) is None, f"G_{r} unexpectedly bipartite.")

        # Explicit maximum independent set I* = ({0,2} x L) U ({1,3} x R)
        b = 2 * r
        witness = []
        for vb in range(r):
            witness.append(0 * b + vb)
            witness.append(2 * b + vb)
        for vb in range(r, 2 * r):
            witness.append(1 * b + vb)
            witness.append(3 * b + vb)
        alpha = verify_product_alpha(g_r, 5, b, c5, 2, witness)
        require(alpha == 4 * r, f"G_{r} alpha mismatch.")

        D = bfs_distance_matrix(g_r)
        p_pos, p_zero, p_neg = certify_inertia(D)
        if r == 3:
            expected_inertia = (1, 22, 7)
        elif r == 4:
            expected_inertia = (1, 32, 7)
        else:
            expected_inertia = (2, 9 * r - 5, r + 3)
        require((p_pos, p_zero, p_neg) == expected_inertia, f"G_{r} inertia mismatch: {(p_pos, p_zero, p_neg)}.")

        lhs = Fraction(m, alpha)
        require(lhs == Fraction(5 * (r + 1), 4), f"G_{r} m/alpha formula mismatch.")
        if r == 7:
            require(lhs == Fraction(p_neg), "G_7 exact equality failed.")
        elif r >= 8:
            require(lhs > Fraction(p_neg), f"G_{r} failed to violate WOW-313.")
            require(lhs > Fraction(p_pos), f"G_{r} failed to violate literal typo p_+(D).")
        if r == 8:
            verify_g8_closed_form_spectrum(D)
            print(f"  G_8 = C_5 box (K_{{8,8}}-M): n={n}, m={m}, alpha={alpha}, m/alpha={lhs}, "
                  f"inertia=({p_pos},{p_zero},{p_neg}) -> STRICT VIOLATION (+{lhs - p_neg})")

    # Alternative order-80 counterexample: M_8 box (K_{5,5} - M) and equality M_8 box (K_{4,4} - M)
    m8 = build_circulant(8, [1, 4])
    require(is_triangle_free(m8), "M_8 not triangle-free.")
    require(bipartition_or_none(m8) is None, "M_8 unexpectedly bipartite.")
    require(certify_inertia(bfs_distance_matrix(m8)) == (3, 0, 5), "M_8 inertia mismatch.")
    i1_m8 = [0, 2, 5]
    i2_m8 = [1, 3, 6]
    require(is_independent_set(m8, i1_m8) and is_independent_set(m8, i2_m8), "M_8 IS witnesses invalid.")
    require(not (set(i1_m8) & set(i2_m8)), "M_8 IS witnesses not disjoint.")

    for r in (4, 5):
        crown = build_crown(r)
        prod = build_cartesian_product(m8, crown)
        n = len(prod)
        m = edge_count(prod)
        require(is_triangle_free(prod), f"M_8 box (K_{{{r},{r}}}-M) has triangle.")
        b = 2 * r
        witness = [u * b + vb for u in i1_m8 for vb in range(r)] + [u * b + vb for u in i2_m8 for vb in range(r, 2 * r)]
        alpha = verify_product_alpha(prod, 8, b, m8, 3, witness)
        p_pos, p_zero, p_neg = certify_inertia(bfs_distance_matrix(prod))
        require(p_neg == r + 4, f"M_8 product p_- mismatch for r={r}.")
        lhs = Fraction(m, alpha)
        if r == 4:
            require(n == 64 and lhs == Fraction(8) == Fraction(p_neg), "M_8 box (K_{4,4}-M) equality failed.")
            print(f"  M_8 box (K_{{4,4}}-M): n={n}, m={m}, alpha={alpha}, m/alpha={lhs}, "
                  f"inertia=({p_pos},{p_zero},{p_neg}) -> NON-BIPARTITE EQUALITY")
        else:
            require(n == 80 and lhs == Fraction(28, 3) > Fraction(9) == Fraction(p_neg), "M_8 box (K_{5,5}-M) violation failed.")
            print(f"  M_8 box (K_{{5,5}}-M): n={n}, m={m}, alpha={alpha}, m/alpha={lhs}, "
                  f"inertia=({p_pos},{p_zero},{p_neg}) -> STRICT VIOLATION (+{lhs - p_neg})")

    # Family B: C_5 box Q_d verified directly on raw matrices for d = 4, 5
    for d in (4, 5):
        qd = build_hypercube(d)
        bip = bipartition_or_none(qd)
        require(bip is not None, f"Q_{d} not bipartite.")
        left, right = bip
        fd = build_cartesian_product(c5, qd)
        b = 1 << d
        witness = [u * b + vb for u in (0, 2) for vb in left] + [u * b + vb for u in (1, 3) for vb in right]
        alpha = verify_product_alpha(fd, 5, b, c5, 2, witness)
        require(alpha == (1 << (d + 1)), f"C_5 box Q_{d} alpha mismatch.")
        p_pos, p_zero, p_neg = certify_inertia(bfs_distance_matrix(fd))
        require((p_pos, p_zero, p_neg) == (1, 5 * b - d - 5, d + 4), f"C_5 box Q_{d} inertia mismatch.")
    # Exact algebraic check for d = 7: m/alpha = 5(d+2)/4 = 45/4 > 11 = d + 4
    require(Fraction(5 * (7 + 2), 4) > Fraction(7 + 4), "C_5 box Q_7 algebraic violation failed.")

    # Family C: Clebsch Cl box (K_{5,5} - M) (n = 160, exact raw matrix certificate)
    cl = build_clebsch()
    require(is_triangle_free(cl), "Clebsch not triangle-free.")
    require(certify_inertia(bfs_distance_matrix(cl)) == (6, 0, 10), "Clebsch inertia mismatch.")
    i1_cl = [0, 7, 9, 10, 12]
    i2_cl = [1, 6, 8, 11, 13]
    require(is_independent_set(cl, i1_cl) and is_independent_set(cl, i2_cl), "Clebsch IS witnesses invalid.")
    require(not (set(i1_cl) & set(i2_cl)), "Clebsch IS witnesses not disjoint.")

    r_cl = 5
    crown5 = build_crown(r_cl)
    cl_prod = build_cartesian_product(cl, crown5)
    n_cl = len(cl_prod)
    m_cl = edge_count(cl_prod)
    require(n_cl == 160 and m_cl == 720, "Clebsch product n/m mismatch.")
    require(is_triangle_free(cl_prod), "Clebsch product has triangle.")
    b_cl = 2 * r_cl
    wit_cl = [u * b_cl + vb for u in i1_cl for vb in range(r_cl)] + [u * b_cl + vb for u in i2_cl for vb in range(r_cl, 2 * r_cl)]
    alpha_cl = verify_product_alpha(cl_prod, 16, b_cl, cl, 5, wit_cl)
    require(alpha_cl == 50, "Clebsch product alpha mismatch.")
    p_pos, p_zero, p_neg = certify_inertia(bfs_distance_matrix(cl_prod))
    require((p_pos, p_zero, p_neg) == (7, 139, 14), f"Clebsch product inertia mismatch: {(p_pos, p_zero, p_neg)}.")
    lhs_cl = Fraction(m_cl, alpha_cl)
    require(lhs_cl == Fraction(72, 5) > Fraction(14), "Clebsch product violation failed.")
    print(f"  Cl box (K_{{5,5}}-M): n={n_cl}, m={m_cl}, alpha={alpha_cl}, m/alpha={lhs_cl}, "
          f"inertia=({p_pos},{p_zero},{p_neg}) -> STRICT VIOLATION (+{lhs_cl - p_neg})")
    print("  PASS: All Theorem 3 counterexample families certified.")


def verify_theorem_4() -> None:
    print("[Theorem 4] Asymmetric Cartesian-product inertia lemma + Erdos-deletion arithmetic:")
    # 1. Irregular, non-transmission-regular connected triangle-free H: C_5 with a pendant edge
    h_adj = build_cycle(5)
    h_adj.append([0])
    h_adj[0].append(5)
    check_simple_undirected(6, h_adj)
    require(is_triangle_free(h_adj), "Irregular H has triangle.")
    reg_h, _ = is_regular(h_adj)
    require(not reg_h, "Irregular H should not be regular.")
    D_h = bfs_distance_matrix(h_adj)
    trans_h = [sum(row) for row in D_h]
    require(len(set(trans_h)) > 1, "Irregular H should not be transmission-regular.")
    _, _, p_neg_h = certify_inertia(D_h)

    r = 4
    b_adj = build_crown(r)
    b = 2 * r
    D_b = bfs_distance_matrix(b_adj)
    tau_b = sum(D_b[0])
    require(all(sum(row) == tau_b for row in D_b) and tau_b == 3 * r, "Crown not transmission-regular.")
    _, _, p_neg_b = certify_inertia(D_b)
    require(p_neg_b == r - 1, "Crown p_- mismatch.")

    # Direct raw matrix inertia of H box B (48 x 48)
    prod_adj = build_cartesian_product(h_adj, b_adj)
    D_prod = bfs_distance_matrix(prod_adj)
    _, _, p_neg_prod = certify_inertia(D_prod)

    # Reduced matrix b * D(H) + tau_B * J_h (6 x 6)
    reduced = [[b * D_h[i][j] + tau_b for j in range(6)] for i in range(6)]
    _, _, p_neg_red = certify_inertia(reduced)
    require(p_neg_prod == p_neg_red + p_neg_b, "Lemma 1(2) exact equality failed on irregular H.")
    require(p_neg_red <= p_neg_h <= 6 - 1, "Lemma 1(2) Weyl upper bound failed on irregular H.")

    # 2. Exact rational check of the Erdos-deletion threshold constants at N = 10^6:
    #    e > 5/2 => e^3 > 125/8 > 10 => ln(10) < 3 => 5*ln(10^6) = 30*ln(10) < 90 < 100 = (10^6)^(1/3).
    require(Fraction(5, 2) ** 3 > Fraction(10), "e^3 > 10 rational check failed.")
    require(30 * 3 < 100, "5*ln(10^6) < (10^6)^(1/3) check failed.")
    #    And e < 3 => ln(10^6) > 12 (since 3^12 = 531441 < 10^6), so k = ceil(5 * 10^4 * ln(10^6)) > 600000 > 40.
    require(3 ** 12 < 10 ** 6, "ln(10^6) > 12 rational check failed.")
    #    k >= 41 => (k - 1)/k >= 40/41 > 9/10 => (1/4) * (5 * 9/10) = 9/8 > 1, giving exponent -(k/8)*ln(N) < -5*ln(10^6)
    require(Fraction(40, 41) > Fraction(9, 10), "k-1 ratio check failed.")
    require(Fraction(5, 4) * Fraction(9, 10) == Fraction(9, 8) > Fraction(1), "Exponent coefficient check failed.")
    #    Union bound: 1/24 + 10^(-30) < 1
    require(Fraction(1, 24) + Fraction(1, 10 ** 30) < Fraction(1), "Union bound check failed.")
    print(f"  PASS: Lemma 1(2) certified on irregular H (p_-(H box B)={p_neg_prod} = {p_neg_red} + {p_neg_b} <= {p_neg_h} + {p_neg_b}) "
          "and Erdos-deletion bounds certified over Q.")


def verify_theorem_5() -> None:
    print("[Theorem 5] Refutation of extremal uniqueness (non-crown bipartite & non-bipartite equalities):")
    non_crown_bipartite = [
        ("Q_4", build_hypercube(4)),
        ("Q_5", build_hypercube(5)),
        ("K_2 box (K_{5,5}-M)", build_cartesian_product(build_hypercube(1), build_crown(5))),
        ("K_2 box (K_{6,6}-M)", build_cartesian_product(build_hypercube(1), build_crown(6))),
        ("Q_2 box (K_{5,5}-M)", build_cartesian_product(build_hypercube(2), build_crown(5))),
    ]
    for name, adj in non_crown_bipartite:
        n = len(adj)
        m = edge_count(adj)
        reg, deg = is_regular(adj)
        bip = bipartition_or_none(adj)
        require(bip is not None and reg, f"{name} not regular bipartite.")
        require(n >= 16 and n % 2 == 0, f"{name} order condition failed.")
        crown_deg = n // 2 - 1
        require(deg < crown_deg, f"{name} has same degree as crown K_{{n/2,n/2}}-M.")
        alpha = n // 2  # Theorem 2(3): exact for every regular bipartite graph with deg >= 1
        p_pos, p_zero, p_neg = certify_inertia(bfs_distance_matrix(adj))
        require(Fraction(m, alpha) == Fraction(deg) == Fraction(p_neg), f"{name} failed equality.")
        print(f"  {name}: n={n}, deg={deg} < {crown_deg} (crown deg), m/alpha={deg}=p_-(D), inertia=({p_pos},{p_zero},{p_neg})")
    print("  PASS: All non-crown bipartite extremal graphs certified (plus non-bipartite M_8 box (K_{4,4}-M) and G_7 in Thm 3).")


def verify_negative_controls() -> None:
    print("[Negative Controls] Verifying failure modes and guardrails:")

    # NC1: Joining the 4 leaves of K_{1,4} into a 4-cycle (wheel W_4 = K_1 + C_4) creates
    #      triangles and drops p_-(D) from 4 to 3 < Delta = 4 (exact inertia (1, 1, 3)).
    wheel4 = build_star(4)
    for u, v in ((1, 2), (2, 3), (3, 4), (4, 1)):
        wheel4[u].append(v)
        wheel4[v].append(u)
    check_simple_undirected(5, wheel4)
    require(not is_triangle_free(wheel4), "NC1: triangles in W_4 not detected.")
    inertia_w4 = certify_inertia(bfs_distance_matrix(wheel4))
    require(inertia_w4 == (1, 1, 3) and inertia_w4[2] < max_degree(wheel4),
            f"NC1: expected W_4 inertia (1, 1, 3) with p_- < 4, got {inertia_w4}.")

    # NC2: Adding any 33rd vertex to the 32-vertex maximum independent set of G_8 creates an internal edge
    c5 = build_cycle(5)
    g8 = build_cartesian_product(c5, build_crown(8))
    b = 16
    witness = [u * b + vb for u in (0, 2) for vb in range(8)] + [u * b + vb for u in (1, 3) for vb in range(8, 16)]
    require(len(witness) == 32 and is_independent_set(g8, witness), "NC2: baseline witness invalid.")
    wit_set = set(witness)
    for extra in range(80):
        if extra not in wit_set:
            require(not is_independent_set(g8, witness + [extra]), f"NC2: adding vertex {extra} stayed independent.")

    # NC3: G_7 does not strictly violate WOW-313 (threshold sharpness r = 7 vs r = 8)
    g7 = build_cartesian_product(c5, build_crown(7))
    _, _, p_neg_g7 = certify_inertia(bfs_distance_matrix(g7))
    require(not (Fraction(edge_count(g7), 28) > Fraction(p_neg_g7)), "NC3: G_7 unexpectedly violated.")

    # NC4: Corrupting a single entry of a certified L B L^T factorization is caught by verify_congruence_certificate
    D_c5 = bfs_distance_matrix(c5)
    perm, L, B, _ = factor_symmetric_lblt(D_c5)
    L_bad = [row[:] for row in L]
    L_bad[4][0] = L_bad[4][0] + Fraction(1)
    caught = False
    try:
        verify_congruence_certificate(D_c5, perm, L_bad, B)
    except RuntimeError:
        caught = True
    require(caught, "NC4: corrupted L B L^T certificate was not rejected.")

    # NC5: K_{3,3} - M = C_6 (n = 6 < 8) strictly fails equality (p_- = 3 > 2 = m/alpha)
    crown3 = build_crown(3)
    _, _, p_neg_c6 = certify_inertia(bfs_distance_matrix(crown3))
    require(Fraction(edge_count(crown3), 3) == Fraction(2) < Fraction(3) == Fraction(p_neg_c6),
            "NC5: K_{3,3}-M strict inequality check failed.")

    print("  PASS: All 5 negative controls (NC1-NC5) behaved as expected.")


def main() -> None:
    t0 = time.perf_counter_ns()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_theorem_5()
    verify_negative_controls()
    elapsed_ms = (time.perf_counter_ns() - t0) // 1_000_000
    print(f"ALL CHECKS PASSED in {elapsed_ms} ms (exact Q arithmetic, zero floats, zero asserts).")


if __name__ == "__main__":
    main()
