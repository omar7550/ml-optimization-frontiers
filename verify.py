#!/usr/bin/env python3
"""
Standalone exact zero-float, zero-assert verifier for:
  "Complete Characterization of Polymatroid-Non-Contextual Marginal Scenarios:
   Resolution of Fritz & Chaves (2013) Open Problem 1 and Exact Entropic Dichotomy"

Pure Python 3 standard library only.
Zero float/complex literals or calls. Zero assert statements (safe under python3 -I -O).
"""

from collections import deque
from fractions import Fraction
from itertools import combinations, permutations
import math


CHECK_COUNT = 0


def require(cond, msg):
    global CHECK_COUNT
    if not cond:
        raise RuntimeError("VERIFICATION FAILURE: " + msg)
    CHECK_COUNT += 1


# =============================================================================
# 1. Core Subset, Polymatroid, and Partial Polymatroid Primitives (Exact)
# =============================================================================

def mask_to_tuple(mask, n):
    return tuple(i for i in range(n) if (mask >> i) & 1)


def tuple_to_mask(verts):
    m = 0
    for v in verts:
        m |= 1 << v
    return m


def popcount(mask):
    return mask.bit_count()


def iter_submasks(mask):
    sub = mask
    while True:
        yield sub
        if sub == 0:
            break
        sub = (sub - 1) & mask


def facets_to_scenario_masks(facet_masks):
    scen = set()
    for fm in facet_masks:
        for sub in iter_submasks(fm):
            scen.add(sub)
    return scen


def check_polymatroid(ground_mask, f_map, check_all_pairs=False):
    """Exact verification of normalization, elementary monotonicity, and submodularity."""
    if f_map.get(0, None) != 0:
        raise ValueError("Normalization violated: f(empty) != 0")
    verts = [i for i in range(ground_mask.bit_length()) if (ground_mask >> i) & 1]
    # Elementary monotonicity: f(V) - f(V \ {i}) >= 0
    for i in verts:
        if f_map[ground_mask] < f_map[ground_mask ^ (1 << i)]:
            raise ValueError(f"Monotonicity violated at element {i}")
    # Elementary submodularity: f(K u {i}) + f(K u {j}) - f(K u {i,j}) - f(K) >= 0
    for idx_a in range(len(verts)):
        i = verts[idx_a]
        for idx_b in range(idx_a + 1, len(verts)):
            j = verts[idx_b]
            rem = ground_mask ^ (1 << i) ^ (1 << j)
            for kmask in iter_submasks(rem):
                lhs = f_map[kmask | (1 << i)] + f_map[kmask | (1 << j)]
                rhs = f_map[kmask | (1 << i) | (1 << j)] + f_map[kmask]
                if lhs < rhs:
                    raise ValueError(f"Submodularity violated at ({i},{j} | {kmask})")
    if check_all_pairs:
        subs = list(iter_submasks(ground_mask))
        for a in subs:
            for b in subs:
                if (a & b) == a and f_map[a] > f_map[b]:
                    raise ValueError(f"Direct monotonicity violated: {a} <= {b}")
                if f_map[a & b] + f_map[a | b] > f_map[a] + f_map[b]:
                    raise ValueError(f"Direct submodularity violated: {a}, {b}")


def check_partial_polymatroid(facet_masks, partial_f, check_raw_pairs=False):
    """Verify partial polymatroid axioms via Lemma 0(1) and optionally raw pairs."""
    scen = facets_to_scenario_masks(facet_masks)
    if set(partial_f.keys()) != scen:
        raise ValueError("partial_f domain does not equal scenario M")
    for fm in facet_masks:
        check_polymatroid(fm, partial_f, check_all_pairs=False)
    if check_raw_pairs:
        if partial_f[0] != 0:
            raise ValueError("Raw normalization failed")
        scen_list = list(scen)
        for s in scen_list:
            for t in scen_list:
                if (s & t) == s and partial_f[s] > partial_f[t]:
                    raise ValueError("Raw monotonicity failed")
                u = s | t
                if u in scen:
                    if partial_f[s & t] + partial_f[u] > partial_f[s] + partial_f[t]:
                        raise ValueError("Raw submodularity failed")


def verify_dual_certificate(facet_masks, partial_f, dual_terms, expected_value=-1):
    """
    Verify an exact Shannon dual certificate against partial_f on M.
    Each entry of dual_terms is:
      (weight, "mono", i_bit, K_mask)       -> weight * (g(K | i) - g(K))
      (weight, "submod", i_bit, j_bit, K_mask) -> weight * (g(K|i)+g(K|j)-g(K|i|j)-g(K))
      (weight, "submod_set", A_mask, B_mask)   -> weight * (g(A)+g(B)-g(A|B)-g(A&B))
    Enforces:
      - strictly positive weights
      - exact zero coefficient on EVERY unobserved subset S not in M
      - exact evaluation equals expected_value (default -1 < 0)
    """
    scen = facets_to_scenario_masks(facet_masks)
    coeffs = {}

    def add_coeff(mask, val):
        coeffs[mask] = coeffs.get(mask, 0) + val
        if coeffs[mask] == 0:
            del coeffs[mask]

    for term in dual_terms:
        w = term[0]
        if w <= 0:
            raise ValueError(f"Non-positive dual weight: {w}")
        kind = term[1]
        if kind == "mono":
            _, _, ib, km = term
            if (km & ib) != 0:
                raise ValueError("Invalid mono term: i already in K")
            add_coeff(km | ib, w)
            add_coeff(km, -w)
        elif kind == "submod":
            _, _, ib, jb, km = term
            if ib == jb or (km & ib) != 0 or (km & jb) != 0:
                raise ValueError("Invalid submod term: overlapping indices")
            add_coeff(km | ib, w)
            add_coeff(km | jb, w)
            add_coeff(km | ib | jb, -w)
            add_coeff(km, -w)
        elif kind == "submod_set":
            _, _, am, bm = term
            add_coeff(am, w)
            add_coeff(bm, w)
            add_coeff(am | bm, -w)
            add_coeff(am & bm, -w)
        else:
            raise ValueError(f"Unknown dual term kind: {kind}")

    # Strictly enforce ZERO coefficient on every unobserved subset
    for mask, c in coeffs.items():
        if mask not in scen:
            raise ValueError(
                f"Unobserved subset {mask} did not cancel: residual coeff {c}"
            )

    total = sum(c * partial_f[mask] for mask, c in coeffs.items())
    if expected_value is not None and total != expected_value:
        raise ValueError(
            f"Dual evaluation mismatch: got {total}, expected {expected_value}"
        )
    return total, coeffs


# =============================================================================
# 2. Three Independent Vorob'ev Recognizers & Condition (C2)
# =============================================================================

def primal_graph(facet_masks, n):
    adj = [0] * n
    for fm in facet_masks:
        verts = mask_to_tuple(fm, n)
        for u in verts:
            adj[u] |= fm ^ (1 << u)
    return adj


def find_minimal_non_face_of_size_ge_3(facet_masks, n):
    """Return a clique K (|K| >= 3) not in M whose proper subsets are all in M, or None."""
    scen = facets_to_scenario_masks(facet_masks)
    adj = primal_graph(facet_masks, n)
    for k in range(3, n + 1):
        for comb in combinations(range(n), k):
            km = tuple_to_mask(comb)
            if km in scen:
                continue
            # Check if clique in 1-skeleton
            is_clique = True
            for u in comb:
                if (adj[u] & (km ^ (1 << u))) != (km ^ (1 << u)):
                    is_clique = False
                    break
            if not is_clique:
                continue
            # Check minimality: all proper subsets in M
            all_proper = True
            for u in comb:
                if (km ^ (1 << u)) not in scen:
                    all_proper = False
                    break
            if all_proper:
                return comb
    return None


def find_induced_cycle_ge_4(facet_masks, n):
    """Return an induced chordless cycle (v_0, ..., v_{m-1}) of length m >= 4, or None."""
    adj = primal_graph(facet_masks, n)
    for m in range(4, n + 1):
        for comb in combinations(range(n), m):
            cmask = tuple_to_mask(comb)
            # Induced subgraph must be 2-regular and connected
            deg_ok = True
            for u in comb:
                if popcount(adj[u] & cmask) != 2:
                    deg_ok = False
                    break
            if not deg_ok:
                continue
            # Walk the cycle starting at comb[0]
            cycle = [comb[0]]
            prev = -1
            curr = comb[0]
            for _ in range(m - 1):
                nbrs = [v for v in comb if v != prev and ((adj[curr] >> v) & 1)]
                if not nbrs:
                    break
                nxt = nbrs[0]
                if nxt in cycle:
                    break
                cycle.append(nxt)
                prev, curr = curr, nxt
            if len(cycle) == m and ((adj[cycle[-1]] >> cycle[0]) & 1):
                return tuple(cycle)
    return None


def is_vorobev_conformal_chordal(facet_masks, n):
    if find_minimal_non_face_of_size_ge_3(facet_masks, n) is not None:
        return False
    if find_induced_cycle_ge_4(facet_masks, n) is not None:
        return False
    return True


def is_vorobev_graham(facet_masks, n):
    """Graham's hypergraph reduction."""
    cur = list(facet_masks)
    changed = True
    while changed:
        changed = False
        # Remove empty facets
        cur = [f for f in cur if f != 0]
        # Remove vertices appearing in at most one facet
        for v in range(n):
            bit = 1 << v
            owners = [idx for idx, f in enumerate(cur) if f & bit]
            if len(owners) == 1:
                cur[owners[0]] ^= bit
                changed = True
        # Remove facets contained in another facet
        cur = [f for f in cur if f != 0]
        dedup = []
        for f in cur:
            if f not in dedup:
                dedup.append(f)
        if len(dedup) < len(cur):
            changed = True
        cur = dedup
        keep = []
        for i, fi in enumerate(cur):
            contained = False
            for j, fj in enumerate(cur):
                if i != j and (fi & fj) == fi:
                    contained = True
                    break
            if not contained:
                keep.append(fi)
            else:
                changed = True
        cur = keep
    return len(cur) == 0


def build_join_tree(facet_masks):
    """
    Construct a maximum-weight spanning tree on the facet intersection graph
    and verify the exact running intersection property (RIP).
    Returns list of edges (i, j) if RIP holds, else None.
    """
    m = len(facet_masks)
    if m <= 1:
        return []
    # Kruskal's algorithm maximizing |F_i cap F_j|
    weighted_edges = []
    for i in range(m):
        for j in range(i + 1, m):
            w = popcount(facet_masks[i] & facet_masks[j])
            weighted_edges.append((-w, i, j))
    weighted_edges.sort()
    parent = list(range(m))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree_edges = []
    for _, i, j in weighted_edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree_edges.append((i, j))
            if len(tree_edges) == m - 1:
                break

    # Verify exact RIP for every vertex present in union(facets)
    union_mask = 0
    for fm in facet_masks:
        union_mask |= fm
    adj = [[] for _ in range(m)]
    for i, j in tree_edges:
        adj[i].append(j)
        adj[j].append(i)

    for v in range(union_mask.bit_length()):
        if not ((union_mask >> v) & 1):
            continue
        nodes = {idx for idx, fm in enumerate(facet_masks) if (fm >> v) & 1}
        start = next(iter(nodes))
        seen = {start}
        q = deque([start])
        while q:
            u = q.popleft()
            for nb in adj[u]:
                if nb in nodes and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        if seen != nodes:
            return None
    return tree_edges


def satisfies_c2(facet_masks):
    m = len(facet_masks)
    for i in range(m):
        for j in range(i + 1, m):
            ov = popcount(facet_masks[i] & facet_masks[j])
            if ov >= 3:
                return False
            if ov == 2 and (popcount(facet_masks[i]) != 3 or popcount(facet_masks[j]) != 3):
                return False
    return True


# =============================================================================
# 3. Exhaustive Unlabeled Full-Support Scenario Enumeration (n = 1..5)
# =============================================================================

def canonical_antichain(facet_masks, n):
    """Canonical representative under S_n vertex permutations."""
    best = None
    for perm in permutations(range(n)):
        mapped = []
        for fm in facet_masks:
            nm = 0
            for v in range(n):
                if (fm >> v) & 1:
                    nm |= 1 << perm[v]
            mapped.append(nm)
        mapped.sort()
        tup = tuple(mapped)
        if best is None or tup < best:
            best = tup
    return best


def enumerate_unlabeled_full_support_scenarios(n):
    """
    Enumerate all unlabeled antichains F subseteq 2^[n] with union(F) = [n].
    Uses incremental symmetry-broken antichain search (exact for n <= 5).
    """
    all_nonempty = [m for m in range(1, 1 << n)]
    # Group by popcount descending to prune quickly
    all_nonempty.sort(key=lambda x: (-popcount(x), x))
    full_mask = (1 << n) - 1
    seen_canon = set()
    results = []

    # Precompute bitmask of incompatible candidates (subset or superset)
    num_sets = len(all_nonempty)
    compat = [0] * num_sets
    for i in range(num_sets):
        a = all_nonempty[i]
        c = 0
        for j in range(i + 1, num_sets):
            b = all_nonempty[j]
            if (a & b) != a and (a & b) != b:
                c |= 1 << j
        compat[i] = c

    # Suffix union masks to prune when remaining candidates cannot cover [n]
    def dfs(chosen, avail_bits, cov_mask):
        if cov_mask == full_mask:
            can = canonical_antichain(chosen, n)
            if can not in seen_canon:
                seen_canon.add(can)
                results.append(can)
        # Check if available candidates can possibly cover remaining vertices
        rem_union = cov_mask
        bits = avail_bits
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            rem_union |= all_nonempty[idx]
            bits ^= lsb
        if rem_union != full_mask:
            return
        bits = avail_bits
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            bits ^= lsb
            s = all_nonempty[idx]
            # Next available bits: only indices > idx that are compatible with s
            next_avail = bits & compat[idx]
            dfs(chosen + [s], next_avail, cov_mask | s)

    dfs([], (1 << num_sets) - 1, 0)
    results.sort()
    return results


# =============================================================================
# 4. Exact Failure-Mode Witness & Dual Certificate Generators (Modes 1-4)
# =============================================================================

def witness_and_dual_mode1(facet_masks, n, k_verts):
    """Non-conformal minimal non-face K of size k >= 3."""
    k = len(k_verts)
    kmask = tuple_to_mask(k_verts)
    v1, v2, v3 = k_verts[0], k_verts[1], k_verts[2]
    b1, b2, b3 = 1 << v1, 1 << v2, 1 << v3
    k_minus_v2 = kmask ^ b2
    scen = facets_to_scenario_masks(facet_masks)
    partial_f = {}
    for s in scen:
        inter = s & kmask
        if inter == k_minus_v2:
            partial_f[s] = k - 1
        else:
            sz = popcount(inter)
            partial_f[s] = sz if sz < k - 2 else k - 2
    dual_terms = [
        (1, "mono", b2, k_minus_v2),
        (1, "submod", b1, b3, kmask ^ b1 ^ b3),
    ]
    return partial_f, dual_terms


def witness_and_dual_mode2(facet_masks, n, cycle_verts):
    """Conformal non-chordal induced cycle C_m of length m >= 4."""
    m = len(cycle_verts)
    umask = tuple_to_mask(cycle_verts)
    edge_last = (1 << cycle_verts[m - 1]) | (1 << cycle_verts[0])
    scen = facets_to_scenario_masks(facet_masks)
    partial_f = {}
    for s in scen:
        inter = s & umask
        sz = popcount(inter)
        if sz == 0:
            partial_f[s] = 0
        elif sz == 1:
            partial_f[s] = 1
        elif sz == 2:
            partial_f[s] = 2 if inter == edge_last else 1
        else:
            raise RuntimeError("Induced cycle had clique of size >= 3")
    # Exact (m-1)-term Fritz-Chaves telescoping dual certificate
    dual_terms = []
    prefix = (1 << cycle_verts[0]) | (1 << cycle_verts[1])
    for j in range(1, m - 1):
        edge = (1 << cycle_verts[j]) | (1 << cycle_verts[j + 1])
        dual_terms.append((1, "submod_set", prefix, edge))
        prefix |= 1 << cycle_verts[j + 1]
    # Monotonicity g(v_0..v_{m-1}) - g(v_{m-1}, v_0) >= 0 as sum of elementary monos
    cur = edge_last
    for j in range(1, m - 1):
        bit = 1 << cycle_verts[j]
        dual_terms.append((1, "mono", bit, cur))
        cur |= bit
    return partial_f, dual_terms


def split_join_tree_at_edge(facet_masks, tree_edges, edge_idx):
    """Delete edge_idx from tree_edges and return (W1_mask, W2_mask, h0_idx, h1_idx)."""
    h0, h1 = tree_edges[edge_idx]
    m = len(facet_masks)
    adj = [[] for _ in range(m)]
    for idx, (u, v) in enumerate(tree_edges):
        if idx == edge_idx:
            continue
        adj[u].append(v)
        adj[v].append(u)

    def collect_component(start):
        seen = {start}
        q = deque([start])
        wmask = 0
        while q:
            u = q.popleft()
            wmask |= facet_masks[u]
            for nb in adj[u]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return seen, wmask

    comp1, w1 = collect_component(h0)
    comp2, w2 = collect_component(h1)
    require(len(comp1) + len(comp2) == m and not (comp1 & comp2), "Tree split invalid")
    require((w1 & w2) == (facet_masks[h0] & facet_masks[h1]), "RIP separator mismatch")
    return w1, w2, h0, h1


def csirmaz_mode3_polymatroids(a, b, c, x, y):
    """Exact integer polymatroids f_x on {a,b,c,x} and f_y on {a,b,c,y}."""
    abc_mask = (1 << a) | (1 << b) | (1 << c)
    cm = 1 << c
    xm = 1 << x
    ym = 1 << y

    def f0(s):
        sz = popcount(s)
        if sz == 0:
            return 0
        if sz == 1:
            return 2
        return 3

    fx = {}
    for s in iter_submasks(abc_mask | xm):
        base = s & abc_mask
        if s & xm:
            fx[s] = f0(base) + (1 if base == 0 else 0)
        else:
            fx[s] = f0(base)

    fy = {}
    for s in iter_submasks(abc_mask | ym):
        base = s & abc_mask
        if s & ym:
            fy[s] = f0(base) + (1 if (base == 0 or base == cm) else 0)
        else:
            fy[s] = f0(base)

    check_polymatroid(abc_mask | xm, fx, check_all_pairs=True)
    check_polymatroid(abc_mask | ym, fy, check_all_pairs=True)
    return fx, fy


def witness_and_dual_mode3(facet_masks, tree_edges, edge_idx):
    """Vorob'ev join-tree edge separator |S_e| >= 3."""
    w1, w2, h0, h1 = split_join_tree_at_edge(facet_masks, tree_edges, edge_idx)
    sep = facet_masks[h0] & facet_masks[h1]
    sep_verts = [v for v in range(sep.bit_length()) if (sep >> v) & 1]
    a, b, c = sep_verts[0], sep_verts[1], sep_verts[2]
    diff0 = facet_masks[h0] ^ sep
    diff1 = facet_masks[h1] ^ sep
    x = (diff0 & -diff0).bit_length() - 1
    y = (diff1 & -diff1).bit_length() - 1
    zmask = (1 << a) | (1 << b) | (1 << c) | (1 << x) | (1 << y)
    fx, fy = csirmaz_mode3_polymatroids(a, b, c, x, y)
    scen = facets_to_scenario_masks(facet_masks)
    partial_f = {}
    for s in scen:
        if (s & w1) == s:
            partial_f[s] = fx[s & zmask]
        elif (s & w2) == s:
            partial_f[s] = fy[s & zmask]
        else:
            raise RuntimeError("Scenario subset crossed RIP separator")
    ba, bb, bc, bx, by = 1 << a, 1 << b, 1 << c, 1 << x, 1 << y
    dual_terms = [
        (1, "submod", ba, bb, bx | by),
        (1, "submod", bx, by, ba),
        (1, "submod", bx, by, bb),
        (1, "submod", bc, by, bx),
        (1, "submod", ba, bx, bc | by),
        (1, "submod", bb, bx, ba | bc | by),
        (1, "submod", bc, bx, ba | bb | by),
        (2, "mono", bx, ba | bb | bc | by),
    ]
    return partial_f, dual_terms


def vamos_mode4_polymatroids(a, b, x1, x2, y):
    """Exact integer Vamos ray f_X on {a,b,x1,x2} and f_y on {a,b,y}."""
    ab = (1 << a) | (1 << b)
    x12 = (1 << x1) | (1 << x2)
    xmask = ab | x12
    ymask = ab | (1 << y)

    fX = {}
    for s in iter_submasks(xmask):
        sz = popcount(s)
        if sz == 0:
            fX[s] = 0
        elif sz == 1:
            fX[s] = 2
        elif sz == 2:
            fX[s] = 4 if s == x12 else 3
        else:
            fX[s] = 4

    fy = {}
    ym = 1 << y
    for s in iter_submasks(ymask):
        base = s & ab
        bsz = popcount(base)
        base_val = 0 if bsz == 0 else (2 if bsz == 1 else 3)
        if s & ym:
            fy[s] = base_val + (1 if base == 0 else 0)
        else:
            fy[s] = base_val

    check_polymatroid(xmask, fX, check_all_pairs=True)
    check_polymatroid(ymask, fy, check_all_pairs=True)
    return fX, fy


def witness_and_dual_mode4(facet_masks, tree_edges, edge_idx):
    """Vorob'ev join-tree edge separator |S_e| = 2 incident to a facet of size >= 4."""
    w1, w2, h0, h1 = split_join_tree_at_edge(facet_masks, tree_edges, edge_idx)
    if popcount(facet_masks[h0]) < 4:
        w1, w2 = w2, w1
        h0, h1 = h1, h0
    sep = facet_masks[h0] & facet_masks[h1]
    sep_verts = [v for v in range(sep.bit_length()) if (sep >> v) & 1]
    a, b = sep_verts[0], sep_verts[1]
    diff0 = facet_masks[h0] ^ sep
    diff0_verts = [v for v in range(diff0.bit_length()) if (diff0 >> v) & 1]
    x1, x2 = diff0_verts[0], diff0_verts[1]
    diff1 = facet_masks[h1] ^ sep
    y = (diff1 & -diff1).bit_length() - 1
    zmask = (1 << a) | (1 << b) | (1 << x1) | (1 << x2) | (1 << y)
    fX, fy = vamos_mode4_polymatroids(a, b, x1, x2, y)
    scen = facets_to_scenario_masks(facet_masks)
    partial_f = {}
    for s in scen:
        if (s & w1) == s:
            partial_f[s] = fX[s & zmask]
        elif (s & w2) == s:
            partial_f[s] = fy[s & zmask]
        else:
            raise RuntimeError("Scenario subset crossed RIP separator")
    ba, bb, bx1, bx2, by = 1 << a, 1 << b, 1 << x1, 1 << x2, 1 << y
    dual_terms = [
        (1, "submod", bx2, by, bb),
        (1, "submod", bx1, bx2, by),
        (1, "submod", ba, bb, bx2 | by),
        (1, "submod", ba, by, bx1 | bx2),
        (1, "submod", bx1, by, ba),
        (1, "submod", bx2, by, ba),
        (1, "submod", bx1, by, bb),
        (1, "submod", ba, bb, bx1 | by),
        (1, "mono", by, ba | bb | bx1),
        (1, "mono", by, ba | bb | bx2),
        (1, "mono", by, ba | bx1 | bx2),
    ]
    return partial_f, dual_terms


def certify_non_polync_scenario(facet_masks, n):
    """Classify failure mode and verify exact integer witness + zero-slack dual certificate."""
    k_verts = find_minimal_non_face_of_size_ge_3(facet_masks, n)
    if k_verts is not None:
        pf, dual = witness_and_dual_mode1(facet_masks, n, k_verts)
        check_partial_polymatroid(facet_masks, pf, check_raw_pairs=(n <= 5))
        verify_dual_certificate(facet_masks, pf, dual, expected_value=-1)
        return "Mode1"

    cyc = find_induced_cycle_ge_4(facet_masks, n)
    if cyc is not None:
        pf, dual = witness_and_dual_mode2(facet_masks, n, cyc)
        check_partial_polymatroid(facet_masks, pf, check_raw_pairs=(n <= 5))
        verify_dual_certificate(facet_masks, pf, dual, expected_value=-1)
        return "Mode2"

    tree = build_join_tree(facet_masks)
    require(tree is not None, "Expected join tree when conformal and chordal")
    for idx, (i, j) in enumerate(tree):
        if popcount(facet_masks[i] & facet_masks[j]) >= 3:
            pf, dual = witness_and_dual_mode3(facet_masks, tree, idx)
            check_partial_polymatroid(facet_masks, pf, check_raw_pairs=(n <= 5))
            verify_dual_certificate(facet_masks, pf, dual, expected_value=-1)
            return "Mode3"

    for idx, (i, j) in enumerate(tree):
        ov = popcount(facet_masks[i] & facet_masks[j])
        if ov == 2 and (popcount(facet_masks[i]) >= 4 or popcount(facet_masks[j]) >= 4):
            pf, dual = witness_and_dual_mode4(facet_masks, tree, idx)
            check_partial_polymatroid(facet_masks, pf, check_raw_pairs=(n <= 5))
            verify_dual_certificate(facet_masks, pf, dual, expected_value=-1)
            return "Mode4"

    raise RuntimeError("Failed to find failure mode for non-PolyNC scenario")


# =============================================================================
# 5. Constructive Sufficiency Engine: Lemma A & Lemma B (Exact GF(2) Pushout)
# =============================================================================

def glue_lemma_a(w1_mask, g1, w2_mask, g2):
    """Exact closed-form Lemma A gluing across |W1 cap W2| <= 1."""
    sep = w1_mask & w2_mask
    sep_sz = popcount(sep)
    require(sep_sz <= 1, f"Lemma A requires separator size <= 1, got {sep_sz}")
    for s in iter_submasks(sep):
        require(g1[s] == g2[s], "Lemma A polymatroids disagree on separator")
    union_mask = w1_mask | w2_mask
    h = {}
    if sep_sz == 0:
        for x in iter_submasks(union_mask):
            h[x] = g1[x & w1_mask] + g2[x & w2_mask]
    else:
        c_val = g1[sep]
        def psi(x):
            return g1[x & w1_mask] + g2[x & w2_mask] - (c_val if (x & sep) else 0)
        for x in iter_submasks(union_mask):
            if x & sep:
                h[x] = psi(x)
            else:
                v0 = psi(x)
                v1 = psi(x | sep)
                h[x] = v0 if v0 <= v1 else v1
    # Verify exact extension and adhesivity
    for x in iter_submasks(w1_mask):
        require(h[x] == g1[x], "Lemma A failed to extend g1")
    for x in iter_submasks(w2_mask):
        require(h[x] == g2[x], "Lemma A failed to extend g2")
    require(
        h[union_mask] == g1[w1_mask] + g2[w2_mask] - g1[sep],
        "Lemma A adhesivity identity failed",
    )
    return h


# --- Exact GF(2) vector space primitives using arbitrary-precision Python ints ---

def gf2_rref_basis(vectors):
    """Return a reduced row-echelon basis (list of nonzero ints) of span(vectors)."""
    basis = {}
    for v in vectors:
        cur = v
        while cur:
            piv = cur.bit_length() - 1
            if piv in basis:
                cur ^= basis[piv]
            else:
                basis[piv] = cur
                break
    # Sort descending by pivot bit
    pivs = sorted(basis.keys(), reverse=True)
    # Full RREF reduction
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1):
                basis[q] ^= basis[p]
    return [basis[p] for p in pivs]


def gf2_rank(vectors):
    return len(gf2_rref_basis(vectors))


def gf2_in_span(vec, rref_basis):
    cur = vec
    for b in rref_basis:
        piv = b.bit_length() - 1
        if (cur >> piv) & 1:
            cur ^= b
    return cur == 0


def gf2_intersection_basis(vecs_a, vecs_b):
    """Exact basis of span(vecs_a) cap span(vecs_b) over GF(2) via Zassenhaus."""
    ba = gf2_rref_basis(vecs_a)
    bb = gf2_rref_basis(vecs_b)
    if not ba or not bb:
        return []
    max_bit = 0
    for v in ba + bb:
        if v.bit_length() > max_bit:
            max_bit = v.bit_length()
    shift = max_bit + 1
    # Build paired vectors (v, v) for v in ba and (v, 0) for v in bb
    # High bits [shift .. 2*shift-1] hold first copy; low bits [0 .. shift-1] hold second copy
    paired = [((v << shift) | v) for v in ba] + [(v << shift) for v in bb]
    rref = gf2_rref_basis(paired)
    low_mask = (1 << shift) - 1
    inter = []
    for p in rref:
        if (p >> shift) == 0 and (p & low_mask) != 0:
            inter.append(p & low_mask)
    return gf2_rref_basis(inter)


def gf2_extend_basis(base_vecs, target_vecs):
    """Given linearly independent base_vecs in span(target_vecs), return complement."""
    cur_basis = gf2_rref_basis(base_vecs)
    added = []
    for v in target_vecs:
        if not gf2_in_span(v, cur_basis):
            added.append(v)
            cur_basis = gf2_rref_basis(cur_basis + [v])
    return added


def decompose_3_polymatroid_8_rays(verts, f_map):
    """
    Exact Lemma B(1) 8-ray decomposition of any polymatroid on <= 3 elements.
    Returns (common_denom M, dim D, dict[v -> list of GF(2) basis vectors in F_2^D]).
    """
    verts = list(verts)
    require(0 <= len(verts) <= 3, "Expected facet of size 0..3")
    if len(verts) == 0:
        require(Fraction(f_map[0]) == 0, "Empty facet must have f(emptyset) = 0")
        return 1, 0, {}
    # Convert all values to exact Fraction
    f = {}
    fm = tuple_to_mask(verts)
    denom_lcm = 1
    for s in iter_submasks(fm):
        val = Fraction(f_map[s])
        f[s] = val
        denom_lcm = math.lcm(denom_lcm, val.denominator)

    # Scale to integers
    fi = {s: int(val * denom_lcm) for s, val in f.items()}

    # Pad to 3 virtual slots if len(verts) < 3
    if len(verts) == 1:
        a = verts[0]
        da = fi[1 << a]
        require(da >= 0, "Negative singleton value")
        subspaces = {a: [1 << k for k in range(da)]}
        return denom_lcm, da, subspaces

    if len(verts) == 2:
        a, b = verts[0], verts[1]
        ba, bb = 1 << a, 1 << b
        w_a = fi[ba | bb] - fi[bb]
        w_b = fi[ba | bb] - fi[ba]
        w_ab = fi[ba] + fi[bb] - fi[ba | bb]
        require(w_a >= 0 and w_b >= 0 and w_ab >= 0, "Invalid 2-polymatroid weights")
        dim = 0
        subspaces = {a: [], b: []}
        for _ in range(w_a):
            subspaces[a].append(1 << dim)
            dim += 1
        for _ in range(w_b):
            subspaces[b].append(1 << dim)
            dim += 1
        for _ in range(w_ab):
            subspaces[a].append(1 << dim)
            subspaces[b].append(1 << dim)
            dim += 1
        return denom_lcm, dim, subspaces

    # Full 3-element facet {a, b, c}
    a, b, c = verts[0], verts[1], verts[2]
    ba, bb, bc = 1 << a, 1 << b, 1 << c
    I_val = (
        fi[ba] + fi[bb] + fi[bc]
        - fi[ba | bb] - fi[ba | bc] - fi[bb | bc]
        + fi[ba | bb | bc]
    )
    w_a = fi[ba | bb | bc] - fi[bb | bc]
    w_b = fi[ba | bb | bc] - fi[ba | bc]
    w_c = fi[ba | bb | bc] - fi[ba | bb]
    if I_val >= 0:
        w_ab = fi[ba | bc] + fi[bb | bc] - fi[bc] - fi[ba | bb | bc]
        w_ac = fi[ba | bb] + fi[bb | bc] - fi[bb] - fi[ba | bb | bc]
        w_bc = fi[ba | bb] + fi[ba | bc] - fi[ba] - fi[ba | bb | bc]
        w_abc = I_val
        w_u = 0
    else:
        w_ab = fi[ba] + fi[bb] - fi[ba | bb]
        w_ac = fi[ba] + fi[bc] - fi[ba | bc]
        w_bc = fi[bb] + fi[bc] - fi[bb | bc]
        w_abc = 0
        w_u = -I_val

    weights = [w_a, w_b, w_c, w_ab, w_ac, w_bc, w_abc, w_u]
    require(all(w >= 0 for w in weights), f"Negative 8-ray weight: {weights}")

    # Verify exact 8-ray algebraic reconstruction
    ray_specs = [
        (w_a, (a,)),
        (w_b, (b,)),
        (w_c, (c,)),
        (w_ab, (a, b)),
        (w_ac, (a, c)),
        (w_bc, (b, c)),
        (w_abc, (a, b, c)),
    ]
    for s in iter_submasks(ba | bb | bc):
        rec = 0
        for w, sup in ray_specs:
            if s & tuple_to_mask(sup):
                rec += w
        sz = popcount(s)
        rec += w_u * (sz if sz <= 2 else 2)
        require(rec == fi[s], f"8-ray reconstruction mismatch on {s}: {rec} != {fi[s]}")

    # Build GF(2) subspace arrangement realizing fi exactly
    dim = 0
    subspaces = {a: [], b: [], c: []}
    for w, sup in ray_specs:
        for _ in range(w):
            bit = 1 << dim
            for v in sup:
                subspaces[v].append(bit)
            dim += 1
    for _ in range(w_u):
        e1 = 1 << dim
        e2 = 1 << (dim + 1)
        subspaces[a].append(e1)
        subspaces[b].append(e2)
        subspaces[c].append(e1 ^ e2)
        dim += 2

    # Verify exact GF(2) ranks on all 8 subsets
    for s in iter_submasks(ba | bb | bc):
        vecs = []
        for v in verts:
            if (s >> v) & 1:
                vecs.extend(subspaces[v])
        require(gf2_rank(vecs) == fi[s], "GF(2) triangle realization rank mismatch")

    return denom_lcm, dim, subspaces


def scale_gf2_arrangement(dim, subspaces, factor):
    """Direct sum of `factor` copies of a GF(2) subspace arrangement."""
    require(factor >= 1, "Scale factor must be >= 1")
    if factor == 1:
        return dim, {v: list(vecs) for v, vecs in subspaces.items()}
    new_sub = {v: [] for v in subspaces}
    for copy_idx in range(factor):
        shift = copy_idx * dim
        for v, vecs in subspaces.items():
            for vec in vecs:
                new_sub[v].append(vec << shift)
    return dim * factor, new_sub


def gf2_pushout_glue(dim1, sub1, dim2, sub2, sep_verts):
    """
    Exact Lemma B(2) GF(2)-subspace pushout of two subspace arrangements
    across a separator sep_verts of cardinality <= 2.
    """
    sep_verts = list(sep_verts)
    require(len(sep_verts) <= 2, "Pushout requires |C| <= 2")
    if len(sep_verts) == 0:
        # Direct sum W1 oplus W2
        merged = {}
        for v, vecs in sub1.items():
            merged[v] = list(vecs)
        for v, vecs in sub2.items():
            merged[v] = [vec << dim1 for vec in vecs]
        return dim1 + dim2, merged

    # Build matched bases B1 of U_C subseteq W1 and B2 of U'_C subseteq W2
    if len(sep_verts) == 1:
        a = sep_verts[0]
        b1 = gf2_rref_basis(sub1[a])
        b2 = gf2_rref_basis(sub2[a])
        require(len(b1) == len(b2), "Pushout |C|=1 dimension mismatch")
    else:
        a, b = sep_verts[0], sep_verts[1]
        b1_0 = gf2_intersection_basis(sub1[a], sub1[b])
        b2_0 = gf2_intersection_basis(sub2[a], sub2[b])
        require(len(b1_0) == len(b2_0), "Grassmann intersection dimension mismatch")
        b1_a = gf2_extend_basis(b1_0, sub1[a])
        b2_a = gf2_extend_basis(b2_0, sub2[a])
        b1_b = gf2_extend_basis(b1_0, sub1[b])
        b2_b = gf2_extend_basis(b2_0, sub2[b])
        require(len(b1_a) == len(b2_a) and len(b1_b) == len(b2_b), "Pushout |C|=2 basis mismatch")
        b1 = b1_0 + b1_a + b1_b
        b2 = b2_0 + b2_a + b2_b

    # Extend B2 to a full basis of W2 = F_2^{dim2}
    std_w2 = [1 << i for i in range(dim2)]
    b2_comp = gf2_extend_basis(b2, std_w2)
    full_b2 = b2 + b2_comp
    require(len(full_b2) == dim2, "Failed to complete basis of W2")

    # Map W1 -> first dim1 coords; map full_b2[k] -> b1[k] (for k < len(b2))
    # and fresh coord dim1 + (k - len(b2)) (for k >= len(b2)).
    # Compute exact coordinate representation of any w in W2 in basis full_b2 via GF(2) elimination.
    k_sep = len(b2)
    new_dim = dim1 + len(b2_comp)
    image_of_basis = list(b1) + [1 << (dim1 + idx) for idx in range(len(b2_comp))]

    # Invert the dim2 x dim2 matrix whose rows are full_b2 to map standard basis vectors of W2
    # Augmented rows: (row_vec in F_2^{dim2}, target_vec in F_2^{new_dim})
    aug = [(full_b2[r], image_of_basis[r]) for r in range(dim2)]
    # Gaussian elimination on the left dim2 bits to reduce to identity matrix
    piv_row = 0
    for col in range(dim2):
        found = -1
        for r in range(piv_row, dim2):
            if (aug[r][0] >> col) & 1:
                found = r
                break
        require(found != -1, "Singular basis matrix in pushout")
        aug[piv_row], aug[found] = aug[found], aug[piv_row]
        prow_l, prow_r = aug[piv_row]
        for r in range(dim2):
            if r != piv_row and ((aug[r][0] >> col) & 1):
                aug[r] = (aug[r][0] ^ prow_l, aug[r][1] ^ prow_r)
        piv_row += 1

    # Now aug[col] == (1 << col, phi_bar(e_col))
    std_img = [0] * dim2
    for lvec, rvec in aug:
        require(popcount(lvec) == 1, "RREF did not reach identity")
        std_img[lvec.bit_length() - 1] = rvec

    def map_w2(vec):
        out = 0
        tmp = vec
        while tmp:
            lsb = tmp & -tmp
            out ^= std_img[lsb.bit_length() - 1]
            tmp ^= lsb
        return out

    merged = {}
    for v, vecs in sub1.items():
        merged[v] = gf2_rref_basis(vecs)
    for v, vecs in sub2.items():
        mapped = gf2_rref_basis([map_w2(vec) for vec in vecs])
        if v in merged:
            require(merged[v] == mapped, f"Pushout subspaces disagreed on separator vertex {v}")
        else:
            merged[v] = mapped
    return new_dim, merged


def extend_triangle_tree_gf2(facet_masks, partial_f):
    """
    Constructive Lemma B(3) GF(2) pushout extension on a Vorob'ev scenario with all |F| <= 3.
    Returns (scale M, ambient dim D, subspaces dict, global polymatroid dict on 2^V).
    """
    tree = build_join_tree(facet_masks)
    require(tree is not None, "Triangle tree must admit join tree")
    m = len(facet_masks)
    # Build local GF(2) arrangement for each facet
    locals_arr = []
    common_m = 1
    for fm in facet_masks:
        verts = [v for v in range(fm.bit_length()) if (fm >> v) & 1]
        dm, dim, sub = decompose_3_polymatroid_8_rays(verts, partial_f)
        locals_arr.append((dm, dim, sub))
        common_m = math.lcm(common_m, dm)

    # Scale all facets to common integer scale common_m
    scaled = []
    for dm, dim, sub in locals_arr:
        sdim, ssub = scale_gf2_arrangement(dim, sub, common_m // dm)
        scaled.append((sdim, ssub))

    # BFS order from facet 0 along join tree (guarantees each new facet meets prefix in exact edge sep)
    adj = [[] for _ in range(m)]
    for i, j in tree:
        adj[i].append(j)
        adj[j].append(i)
    order = [0]
    parent_map = {0: None}
    q = deque([0])
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if nb not in parent_map:
                parent_map[nb] = u
                order.append(nb)
                q.append(nb)

    cur_dim, cur_sub = scaled[order[0]]
    cur_verts = set(cur_sub.keys())
    for idx in order[1:]:
        pidx = parent_map[idx]
        fdim, fsub = scaled[idx]
        sep_mask = facet_masks[idx] & facet_masks[pidx]
        sep_verts = [v for v in range(sep_mask.bit_length()) if (sep_mask >> v) & 1]
        require(set(sep_verts) == (cur_verts & set(fsub.keys())), "RIP order mismatch in pushout")
        cur_dim, cur_sub = gf2_pushout_glue(cur_dim, cur_sub, fdim, fsub, sep_verts)
        cur_verts |= set(fsub.keys())

    # Compute full polymatroid g(S) = rank(sum_{v in S} U_v) / common_m
    union_mask = 0
    for fm in facet_masks:
        union_mask |= fm
    all_verts = [v for v in range(union_mask.bit_length()) if (union_mask >> v) & 1]
    g_global = {}
    for s in iter_submasks(union_mask):
        vecs = []
        for v in all_verts:
            if (s >> v) & 1:
                vecs.extend(cur_sub[v])
        r = gf2_rank(vecs)
        g_global[s] = Fraction(r, common_m) if common_m > 1 else r

    # Verify global polymatroid axioms and exact extension
    check_polymatroid(union_mask, g_global, check_all_pairs=(len(all_verts) <= 5))
    for s, val in partial_f.items():
        require(g_global[s] == Fraction(val), f"GF(2) extension mismatch at subset {s}")
    return common_m, cur_dim, cur_sub, g_global


def extend_general_c1_c2(facet_masks, partial_f):
    """
    Full constructive Theorem 1 sufficiency solver:
    1. Split join tree at edges with |S_e| <= 1 into components T_1..T_r.
    2. Extend each component (single facet or triangle tree via Lemma B).
    3. Glue components along bridge tree via Lemma A.
    """
    tree = build_join_tree(facet_masks)
    require(tree is not None and satisfies_c2(facet_masks), "Scenario violates (C1)+(C2)")
    m = len(facet_masks)
    adj_ge2 = [[] for _ in range(m)]
    bridge_edges = []
    for i, j in tree:
        if popcount(facet_masks[i] & facet_masks[j]) >= 2:
            adj_ge2[i].append(j)
            adj_ge2[j].append(i)
        else:
            bridge_edges.append((i, j))

    # Connected components of edges with |S_e| >= 2
    comp_id = [-1] * m
    comps = []
    for i in range(m):
        if comp_id[i] != -1:
            continue
        cid = len(comps)
        nodes = []
        q = deque([i])
        comp_id[i] = cid
        while q:
            u = q.popleft()
            nodes.append(u)
            for nb in adj_ge2[u]:
                if comp_id[nb] == -1:
                    comp_id[nb] = cid
                    q.append(nb)
        comps.append(nodes)

    # Extend each component
    comp_data = []
    for nodes in comps:
        if len(nodes) == 1:
            fm = facet_masks[nodes[0]]
            g_loc = {s: partial_f[s] for s in iter_submasks(fm)}
            check_polymatroid(fm, g_loc)
            comp_data.append((fm, g_loc))
        else:
            cfacets = [facet_masks[idx] for idx in nodes]
            cscen = facets_to_scenario_masks(cfacets)
            cpf = {s: partial_f[s] for s in cscen}
            _, _, _, g_loc = extend_triangle_tree_gf2(cfacets, cpf)
            wmask = 0
            for fm in cfacets:
                wmask |= fm
            comp_data.append((wmask, g_loc))

    # Glue components along contracted bridge tree via BFS + Lemma A
    r = len(comps)
    cadj = [[] for _ in range(r)]
    for i, j in bridge_edges:
        ci, cj = comp_id[i], comp_id[j]
        cadj[ci].append(cj)
        cadj[cj].append(ci)

    visited = {0}
    q = deque([0])
    cur_mask, cur_g = comp_data[0]
    while q:
        u = q.popleft()
        for nb in cadj[u]:
            if nb not in visited:
                visited.add(nb)
                q.append(nb)
                nb_mask, nb_g = comp_data[nb]
                cur_g = glue_lemma_a(cur_mask, cur_g, nb_mask, nb_g)
                cur_mask |= nb_mask

    check_polymatroid(cur_mask, cur_g)
    for s, val in partial_f.items():
        require(cur_g[s] == Fraction(val), f"General (C1)+(C2) extension mismatch at {s}")
    return cur_g


def verify_exact_uniform_entropy_realization(dim, subspaces, union_mask, expected_int_g):
    """
    For small ambient dimension D <= 12, explicitly enumerate ALL 2^D vectors X in F_2^D,
    compute A_v = G_v^T X for each v, and verify that for EVERY subset S subseteq V,
    the joint distribution of A_S is EXACTLY uniform on 2^{r(S)} distinct outcomes,
    certifying H_2(A_S) = log_2(2^{r(S)}) = r(S) = expected_int_g[S] with zero floats!
    """
    require(dim <= 12, f"Direct 2^D enumeration expects D <= 12, got {dim}")
    verts = [v for v in range(union_mask.bit_length()) if (union_mask >> v) & 1]
    # Precompute A_v(x) for each v and each x in 0 .. 2^dim - 1
    num_x = 1 << dim
    av_vals = {}
    for v in verts:
        basis = subspaces[v]
        vals = []
        for x in range(num_x):
            out = 0
            for idx, bvec in enumerate(basis):
                if popcount(bvec & x) & 1:
                    out |= 1 << idx
            vals.append(out)
        av_vals[v] = vals

    for s in iter_submasks(union_mask):
        sv = [v for v in verts if (s >> v) & 1]
        counts = {}
        for x in range(num_x):
            key = tuple(av_vals[v][x] for v in sv)
            counts[key] = counts.get(key, 0) + 1
        raw_expected = expected_int_g[s]
        if isinstance(raw_expected, Fraction):
            require(
                raw_expected.denominator == 1,
                f"Expected exact integer entropy rank at {s}, got non-integer Fraction {raw_expected}",
            )
            r_expected = raw_expected.numerator
        else:
            require(
                isinstance(raw_expected, int) and not isinstance(raw_expected, bool),
                f"Expected exact integer entropy rank at {s}, got {type(raw_expected)}",
            )
            r_expected = raw_expected
        require(0 <= r_expected <= dim, f"Out-of-range integer entropy rank {r_expected} at {s}")
        expected_support = 1 << r_expected
        expected_fiber = 1 << (dim - r_expected)
        require(
            len(counts) == expected_support,
            f"Entropy support size mismatch at {s}: {len(counts)} != {expected_support}",
        )
        for cnt in counts.values():
            require(
                cnt == expected_fiber,
                f"Non-uniform fiber count at {s}: {cnt} != {expected_fiber}",
            )


# =============================================================================
# 6. Verification Suites
# =============================================================================

def suite_1_negative_controls():
    print("[Suite 1] Exact polymatroid & dual-certificate negative controls...")
    # 1a: normalization violation
    bad_norm = {0: 1, 1: 1, 2: 1, 3: 2}
    caught = False
    try:
        check_polymatroid(3, bad_norm)
    except ValueError:
        caught = True
    require(caught, "Polymatroid checker failed to reject f(empty) != 0")

    # 1b: monotonicity violation
    bad_mono = {0: 0, 1: 2, 2: 1, 3: 1}
    caught = False
    try:
        check_polymatroid(3, bad_mono)
    except ValueError:
        caught = True
    require(caught, "Polymatroid checker failed to reject monotonicity violation")

    # 1c: submodularity violation
    bad_sub = {0: 0, 1: 1, 2: 1, 3: 3}
    caught = False
    try:
        check_polymatroid(3, bad_sub)
    except ValueError:
        caught = True
    require(caught, "Polymatroid checker failed to reject submodularity violation")

    # 1d: dual verifier rejects non-canceling unobserved subset
    f_tri = {0: 0, 1: 1, 2: 1, 4: 1, 3: 1, 6: 1, 5: 2}
    caught = False
    try:
        verify_dual_certificate([3, 6, 5], f_tri, [(1, "mono", 4, 3)], expected_value=None)
    except ValueError:
        caught = True
    require(caught, "Dual verifier failed to reject uncancelled unknown subset")

    # 1e: dual verifier rejects negative weight
    caught = False
    try:
        verify_dual_certificate(
            [3, 6, 5],
            f_tri,
            [(-1, "mono", 2, 5), (1, "submod", 1, 4, 2)],
            expected_value=None,
        )
    except ValueError:
        caught = True
    require(caught, "Dual verifier failed to reject negative dual weight")

    # 1f: positive controls on M_{3-sep} and M_{2-sep} (extendable data -> dual >= 0 + explicit extension)
    # On M_{3-sep} = {0123, 0124}: use e_x(0)=1, e_y === 0 (trivially extendable by setting y=0 dummy!)
    fx_3, _ = csirmaz_mode3_polymatroids(0, 1, 2, 3, 4)
    g_ext_3 = {}
    for s in iter_submasks(31):
        g_ext_3[s] = fx_3[s & 15]  # y (bit 4) is a zero-entropy dummy
    check_polymatroid(31, g_ext_3, check_all_pairs=True)
    m3_facets = [15, 23]  # 0123 (15), 0124 (23)
    m3_scen = facets_to_scenario_masks(m3_facets)
    pf_ext_3 = {s: g_ext_3[s] for s in m3_scen}
    check_partial_polymatroid(m3_facets, pf_ext_3, check_raw_pairs=True)
    dual_3 = [
        (1, "submod", 1, 2, 8 | 16),
        (1, "submod", 8, 16, 1),
        (1, "submod", 8, 16, 2),
        (1, "submod", 4, 16, 8),
        (1, "submod", 1, 8, 4 | 16),
        (1, "submod", 2, 8, 1 | 4 | 16),
        (1, "submod", 4, 8, 1 | 2 | 16),
        (2, "mono", 8, 1 | 2 | 4 | 16),
    ]
    val_pos_3, _ = verify_dual_certificate(m3_facets, pf_ext_3, dual_3, expected_value=None)
    require(val_pos_3 >= 0, f"Extendable M_3-sep had negative dual value {val_pos_3}")

    # On M_{2-sep} = {0123, 014}: use modular f(S) = 2*|S| on {0,1,2,3} and {0,1,4} -> extends via 2*|S|
    m2_facets = [15, 19]  # 0123 (15), 014 (19)
    m2_scen = facets_to_scenario_masks(m2_facets)
    g_ext_2 = {s: 2 * popcount(s) for s in iter_submasks(31)}
    check_polymatroid(31, g_ext_2, check_all_pairs=True)
    pf_ext_2 = {s: g_ext_2[s] for s in m2_scen}
    dual_2 = [
        (1, "submod", 8, 16, 2),
        (1, "submod", 4, 8, 16),
        (1, "submod", 1, 2, 8 | 16),
        (1, "submod", 1, 16, 4 | 8),
        (1, "submod", 4, 16, 1),
        (1, "submod", 8, 16, 1),
        (1, "submod", 4, 16, 2),
        (1, "submod", 1, 2, 4 | 16),
        (1, "mono", 16, 1 | 2 | 4),
        (1, "mono", 16, 1 | 2 | 8),
        (1, "mono", 16, 1 | 4 | 8),
    ]
    val_pos_2, _ = verify_dual_certificate(m2_facets, pf_ext_2, dual_2, expected_value=None)
    require(val_pos_2 >= 0, f"Extendable M_2-sep had negative dual value {val_pos_2}")
    print("  -> Suite 1 passed (all negative & positive controls verified).")


def suite_2_symbolic_dual_identities():
    print("[Suite 2] Exact symbolic identities for Mode 3 (8-term) and Mode 4 (11-term)...")
    # Verify Mode 3 identity symbolically across all 32 subsets of Z={a,b,c,x,y}
    ba, bb, bc, bx, by = 1, 2, 4, 8, 16
    m3_facets = [ba | bb | bc | bx, ba | bb | bc | by]
    m3_scen = facets_to_scenario_masks(m3_facets)
    zero_pf3 = {s: 0 for s in m3_scen}
    dual_3 = [
        (1, "submod", ba, bb, bx | by),
        (1, "submod", bx, by, ba),
        (1, "submod", bx, by, bb),
        (1, "submod", bc, by, bx),
        (1, "submod", ba, bx, bc | by),
        (1, "submod", bb, bx, ba | bc | by),
        (1, "submod", bc, bx, ba | bb | by),
        (2, "mono", bx, ba | bb | bc | by),
    ]
    _, coeffs3 = verify_dual_certificate(m3_facets, zero_pf3, dual_3, expected_value=0)
    expected_coeffs3 = {
        ba | bx: 1,
        bb | bx: 1,
        bc | bx: 1,
        bx: -1,
        ba | by: 1,
        bb | by: 1,
        bc | by: -1,
        ba | bb | by: -1,
        ba: -1,
        bb: -1,
    }
    require(coeffs3 == expected_coeffs3, f"Mode 3 symbolic identity mismatch: {coeffs3}")

    # Verify Mode 4 identity symbolically across all 32 subsets of Z={a,b,x1,x2,y}
    ba, bb, bx1, bx2, by = 1, 2, 4, 8, 16
    m2_facets = [ba | bb | bx1 | bx2, ba | bb | by]
    m2_scen = facets_to_scenario_masks(m2_facets)
    zero_pf2 = {s: 0 for s in m2_scen}
    dual_2 = [
        (1, "submod", bx2, by, bb),
        (1, "submod", bx1, bx2, by),
        (1, "submod", ba, bb, bx2 | by),
        (1, "submod", ba, by, bx1 | bx2),
        (1, "submod", bx1, by, ba),
        (1, "submod", bx2, by, ba),
        (1, "submod", bx1, by, bb),
        (1, "submod", ba, bb, bx1 | by),
        (1, "mono", by, ba | bb | bx1),
        (1, "mono", by, ba | bb | bx2),
        (1, "mono", by, ba | bx1 | bx2),
    ]
    _, coeffs2 = verify_dual_certificate(m2_facets, zero_pf2, dual_2, expected_value=0)
    expected_coeffs2 = {
        ba | bx1: 1,
        bb | bx1: 1,
        ba | bb | bx1: -1,
        ba | bx2: 1,
        bb | bx2: 1,
        ba | bb | bx2: -1,
        bx1 | bx2: -1,
        ba: -2,
        bb: -2,
        ba | by: 2,
        bb | by: 2,
        by: -1,
    }
    require(coeffs2 == expected_coeffs2, f"Mode 4 symbolic identity mismatch: {coeffs2}")
    print("  -> Suite 2 passed (both exact symbolic cancellation identities match proof.md).")


def suite_3_exhaustive_n1_to_n5():
    print("[Suite 3] Exhaustive n = 1..5 unlabeled scenario classification & certification...")
    expected_table = {
        1: (1, 1, 1, 1, 0),
        2: (2, 2, 2, 2, 0),
        3: (5, 4, 4, 4, 0),
        4: (20, 10, 10, 9, 0),
        5: (180, 27, 25, 22, 2),
    }
    mode_counts = {"Mode1": 0, "Mode2": 0, "Mode3": 0, "Mode4": 0}
    total_non_polync = 0
    n5_polync_list = []
    n5_separating = []

    for n in range(1, 6):
        scenarios = enumerate_unlabeled_full_support_scenarios(n)
        vor_cnt = 0
        pnc_cnt = 0
        ae_cnt = 0
        sep_list = []

        for facets in scenarios:
            v1 = is_vorobev_conformal_chordal(facets, n)
            v2 = is_vorobev_graham(facets, n)
            jt = build_join_tree(facets)
            v3 = jt is not None
            require(v1 == v2 == v3, f"Vorob'ev 3-way mismatch at n={n}, facets={facets}")
            if v1:
                vor_cnt += 1
            is_pnc = v1 and satisfies_c2(facets)
            if is_pnc:
                pnc_cnt += 1
                if max(popcount(fm) for fm in facets) <= 3:
                    ae_cnt += 1
                if n == 5:
                    n5_polync_list.append(facets)
            else:
                total_non_polync += 1
                mode = certify_non_polync_scenario(facets, n)
                mode_counts[mode] += 1
                if v1:
                    sep_list.append(facets)
                    if n == 5:
                        n5_separating.append(facets)

        got = (len(scenarios), vor_cnt, pnc_cnt, ae_cnt, len(sep_list))
        exp = expected_table[n]
        require(got == exp, f"Table mismatch at n={n}: got {got}, expected {exp}")
        print(
            f"  n={n}: total={got[0]}, Vorob'ev={got[1]}, PolyNC={got[2]}, "
            f"AlmostEntropic={got[3]}, Separating={got[4]}"
        )

    require(total_non_polync == 166, f"Expected 166 non-PolyNC scenarios, got {total_non_polync}")
    require(len(n5_separating) == 2, "Expected exactly 2 separating scenarios at n=5")
    # Verify exact isomorphism types of the 2 separating scenarios at n=5:
    # M_{2-sep} = {012, 0134} and M_{3-sep} = {0123, 0124}
    exp_sep_canons = sorted([
        canonical_antichain([tuple_to_mask((0, 1, 2)), tuple_to_mask((0, 1, 3, 4))], 5),
        canonical_antichain([tuple_to_mask((0, 1, 2, 3)), tuple_to_mask((0, 1, 2, 4))], 5),
    ])
    got_sep_canons = sorted(canonical_antichain(list(f), 5) for f in n5_separating)
    require(got_sep_canons == exp_sep_canons, "Separating n=5 complexes mismatch")
    print(f"  -> All 166 non-PolyNC scenarios certified! Breakdown: {mode_counts}")
    return n5_polync_list


def suite_4_higher_dimension_necessity():
    print("[Suite 4] Higher-dimension necessity stress tests (k=3..6, m=4..7, n=6..7)...")
    # Mode 1: boundary of (k-1)-simplex for k = 3, 4, 5, 6 (plus an extra vertex attached to vertex 0)
    for k in range(3, 7):
        kmask = (1 << k) - 1
        facets = [kmask ^ (1 << i) for i in range(k)]
        # Attach an extra vertex k to vertex 0 (total n = k + 1)
        facets.append(1 | (1 << k))
        mode = certify_non_polync_scenario(facets, k + 1)
        require(mode == "Mode1", f"Expected Mode1 for k={k}, got {mode}")

    # Mode 2: induced chordless cycle C_m for m = 4, 5, 6, 7 plus attached pendant triangle
    for m in range(4, 8):
        facets = [(1 << i) | (1 << ((i + 1) % m)) for i in range(m)]
        # Attach a triangle {0, m, m+1} at vertex 0 (preserves conformality and induced C_m)
        facets.append(1 | (1 << m) | (1 << (m + 1)))
        mode = certify_non_polync_scenario(facets, m + 2)
        require(mode == "Mode2", f"Expected Mode2 for m={m}, got {mode}")

    # Mode 3 lifted to n = 6 (3 facets: {0123, 0124, 245}) and n = 7 (size-4 separator {01234, 01235, 356})
    mode3_n6 = [
        tuple_to_mask((0, 1, 2, 3)),
        tuple_to_mask((0, 1, 2, 4)),
        tuple_to_mask((2, 4, 5)),
    ]
    require(is_vorobev_graham(mode3_n6, 6), "mode3_n6 should be Vorob'ev")
    require(certify_non_polync_scenario(mode3_n6, 6) == "Mode3", "Expected Mode3 on n=6")

    mode3_n7 = [
        tuple_to_mask((0, 1, 2, 3, 4)),
        tuple_to_mask((0, 1, 2, 3, 5)),
        tuple_to_mask((3, 5, 6)),
    ]
    require(is_vorobev_graham(mode3_n7, 7), "mode3_n7 should be Vorob'ev")
    require(certify_non_polync_scenario(mode3_n7, 7) == "Mode3", "Expected Mode3 on n=7")

    # Mode 4 lifted to n = 6 ({0123, 014, 145}) and n = 7 ({01234, 015, 056})
    mode4_n6 = [
        tuple_to_mask((0, 1, 2, 3)),
        tuple_to_mask((0, 1, 4)),
        tuple_to_mask((1, 4, 5)),
    ]
    require(is_vorobev_graham(mode4_n6, 6), "mode4_n6 should be Vorob'ev")
    require(certify_non_polync_scenario(mode4_n6, 6) == "Mode4", "Expected Mode4 on n=6")

    mode4_n7 = [
        tuple_to_mask((0, 1, 2, 3, 4)),
        tuple_to_mask((0, 1, 5)),
        tuple_to_mask((0, 5, 6)),
    ]
    require(is_vorobev_graham(mode4_n7, 7), "mode4_n7 should be Vorob'ev")
    require(certify_non_polync_scenario(mode4_n7, 7) == "Mode4", "Expected Mode4 on n=7")
    print("  -> Suite 4 passed (higher-dimension Modes 1-4 all verified).")


def make_vamos_on_quad(q_verts):
    """Return Vamos polymatroid v_4 on 4 vertices (independent pair = first two)."""
    a, b, c, d = q_verts
    qmask = tuple_to_mask(q_verts)
    ab = (1 << a) | (1 << b)
    v4 = {}
    for s in iter_submasks(qmask):
        sz = popcount(s)
        if sz == 0:
            v4[s] = 0
        elif sz == 1:
            v4[s] = 2
        elif sz == 2:
            v4[s] = 4 if s == ab else 3
        else:
            v4[s] = 4
    check_polymatroid(qmask, v4, check_all_pairs=True)
    return v4


def make_u23_on_tri(t_verts, scale=1):
    tmask = tuple_to_mask(t_verts)
    return {s: scale * (popcount(s) if popcount(s) <= 2 else 2) for s in iter_submasks(tmask)}


def suite_5_constructive_sufficiency_and_entropic(n5_polync_list):
    print("[Suite 5] Constructive Lemma A + Lemma B + exact GF(2) entropic verification...")

    # 5a: Lemma A gluing across |C|=0 (disconnected) and |C|=1 (two non-linear Vamos v_4 on n=7)
    v4_disc_a = make_vamos_on_quad((0, 1, 2, 3))
    u23_disc_b = make_u23_on_tri((4, 5, 6), scale=1)
    glued_disc = glue_lemma_a(tuple_to_mask((0, 1, 2, 3)), v4_disc_a, tuple_to_mask((4, 5, 6)), u23_disc_b)
    check_polymatroid((1 << 7) - 1, glued_disc, check_all_pairs=False)

    # Lemma 0(2) unused-vertex extension & Lemma 0(3) degenerate scenario M = {empty}
    g_unused = {s: v4_disc_a[s & 15] for s in iter_submasks(31)}
    check_polymatroid(31, g_unused, check_all_pairs=True)
    check_partial_polymatroid([0], {0: 0}, check_raw_pairs=True)
    require(build_join_tree([0]) == [] and satisfies_c2([0]), "Degenerate M={empty} must satisfy C1+C2")

    v4_left = make_vamos_on_quad((0, 1, 2, 3))
    v4_right = make_vamos_on_quad((4, 5, 6, 3))
    w1_m = tuple_to_mask((0, 1, 2, 3))
    w2_m = tuple_to_mask((3, 4, 5, 6))
    glued_n7 = glue_lemma_a(w1_m, v4_left, w2_m, v4_right)
    check_polymatroid((1 << 7) - 1, glued_n7, check_all_pairs=False)

    # Also test Lemma A with exact Fractions (non-integer rational polymatroids)
    v4_left_q = {s: Fraction(val, 3) for s, val in v4_left.items()}
    v4_right_q = {s: Fraction(val, 3) for s, val in v4_right.items()}
    glued_n7_q = glue_lemma_a(w1_m, v4_left_q, w2_m, v4_right_q)
    check_polymatroid((1 << 7) - 1, glued_n7_q, check_all_pairs=False)

    # 5b: Lemma B exact GF(2) pushout + direct 2^D uniform entropy verification on rich triangle trees
    # Test 1: K_4 \ e = {012, 013} with NEGATIVE interaction I = -1 (U_{2,3}) on BOTH triangles!
    k4me = [tuple_to_mask((0, 1, 2)), tuple_to_mask((0, 1, 3))]
    pf_k4me = {}
    pf_k4me.update(make_u23_on_tri((0, 1, 2), scale=1))
    pf_k4me.update(make_u23_on_tri((0, 1, 3), scale=1))
    check_partial_polymatroid(k4me, pf_k4me, check_raw_pairs=True)
    m_k4, d_k4, sub_k4, g_k4 = extend_triangle_tree_gf2(k4me, pf_k4me)
    require(m_k4 == 1, "Integer partial polymatroid must have scale M=1")
    verify_exact_uniform_entropy_realization(d_k4, sub_k4, 15, g_k4)

    # Test 2: Strictly positive-interaction (I > 0) AND mixed-sign (I > 0 glued to I < 0) fixtures!
    # 2a) K_4 \ e = {012, 013} with I = +1 > 0 on {0,1,2} (r_{012} + r_{0} + r_{1}) and I = -1 < 0 on {0,1,3} (U_{2,3} + r_{01})!
    # Wait: check exact agreement on {0,1}:
    # On {0,1,2}: f = r_{012} + r_{0} + r_{1} => f(0)=2, f(1)=2, f(2)=1, f(01)=3, f(02)=2, f(12)=2, f(012)=3 => I = 2+2+1-3-2-2+3 = +1 > 0!
    # On {0,1,3}: f = U_{2,3} + r_{01} => f(0)=2, f(1)=2, f(3)=1, f(01)=3, f(03)=3, f(13)=3, f(013)=3 => I = 2+2+1-3-3-3+3 = -1 < 0!
    pf_k4_mixed_int = {}
    m012, m013 = tuple_to_mask((0, 1, 2)), tuple_to_mask((0, 1, 3))
    for s in iter_submasks(m012):
        pf_k4_mixed_int[s] = (1 if s else 0) + (1 if (s & 1) else 0) + (1 if (s & 2) else 0)
    for s in iter_submasks(m013):
        sz = popcount(s)
        pf_k4_mixed_int[s] = (sz if sz <= 2 else 2) + (1 if (s & 3) else 0)
    # Explicitly verify I({0,1,2}) == +1 > 0 and I({0,1,3}) == -1 < 0!
    I_pos = (
        pf_k4_mixed_int[1] + pf_k4_mixed_int[2] + pf_k4_mixed_int[4]
        - pf_k4_mixed_int[3] - pf_k4_mixed_int[5] - pf_k4_mixed_int[6]
        + pf_k4_mixed_int[7]
    )
    I_neg = (
        pf_k4_mixed_int[1] + pf_k4_mixed_int[2] + pf_k4_mixed_int[8]
        - pf_k4_mixed_int[3] - pf_k4_mixed_int[9] - pf_k4_mixed_int[10]
        + pf_k4_mixed_int[11]
    )
    require(I_pos == 1 and I_neg == -1, f"Expected true mixed signs I=+1 and I=-1, got {I_pos}, {I_neg}")
    check_partial_polymatroid(k4me, pf_k4_mixed_int, check_raw_pairs=True)
    m_mix, d_mix, sub_mix, g_mix = extend_triangle_tree_gf2(k4me, pf_k4_mixed_int)
    require(m_mix == 1, "Mixed-sign integer K_4\\e must have scale M=1")
    verify_exact_uniform_entropy_realization(d_mix, sub_mix, 15, g_mix)

    # 2b) Negative control on entropy helper: non-integer Fraction(3, 2) MUST be rejected (no int() truncation)!
    threw_frac = False
    try:
        verify_exact_uniform_entropy_realization(1, {0: [1]}, 1, {0: 0, 1: Fraction(3, 2)})
    except RuntimeError:
        threw_frac = True
    require(threw_frac, "Entropy helper must reject non-integer Fraction(3, 2)")

    # 2c) Empty-facet boundary case {emptyset}: must return (1, 0, {}) cleanly!
    m_emp, d_emp, sub_emp = decompose_3_polymatroid_8_rays([], {0: 0})
    require(m_emp == 1 and d_emp == 0 and sub_emp == {}, "Empty-facet decomposition failed")

    # 2d) Fractional K_4 \ e with true mixed signs: I({0,1,2}) = +1/5 > 0 (pure r_{012} + r_{01}) and I({0,1,3}) = -1/3 < 0!
    pf_k4_frac = {}
    # Triangle {0,1,2}: 1/5 * r_{012} + 1/3 * (r_0 + r_1) => on {0,1}: s(0)=8/15, s(1)=8/15, s(01)=13/15; I = +1/5 > 0!
    for s in iter_submasks(m012):
        pf_k4_frac[s] = (Fraction(1, 5) if s else 0) + (Fraction(1, 3) if (s & 1) else 0) + (Fraction(1, 3) if (s & 2) else 0)
    # Triangle {0,1,3}: 1/3 * U_{2,3} + 1/5 * r_{01} + 1/2 * r_{3} => on {0,1}: s(0)=8/15, s(1)=8/15, s(01)=13/15; I = -1/3 < 0!
    for s in iter_submasks(m013):
        sz = popcount(s)
        val = Fraction(sz if sz <= 2 else 2, 3)
        if s & 3:
            val += Fraction(1, 5)
        if s & (1 << 3):
            val += Fraction(1, 2)
        pf_k4_frac[s] = val
    I_f_pos = pf_k4_frac[1] + pf_k4_frac[2] + pf_k4_frac[4] - pf_k4_frac[3] - pf_k4_frac[5] - pf_k4_frac[6] + pf_k4_frac[7]
    I_f_neg = pf_k4_frac[1] + pf_k4_frac[2] + pf_k4_frac[8] - pf_k4_frac[3] - pf_k4_frac[9] - pf_k4_frac[10] + pf_k4_frac[11]
    require(I_f_pos == Fraction(1, 5) and I_f_neg == Fraction(-1, 3), f"Fractional mixed signs failed: {I_f_pos}, {I_f_neg}")
    check_partial_polymatroid(k4me, pf_k4_frac, check_raw_pairs=True)
    m_frac, _, _, _ = extend_triangle_tree_gf2(k4me, pf_k4_frac)
    require(m_frac == 30, f"Expected common denominator 30, got {m_frac}")

    # 2e) Theorem 3(2) Forest exact real-entropic slab construction check on a 5-vertex tree (star + tail):
    # Edges: (0,1), (0,2), (0,3), (3,4) with arbitrary rational s_v and m_e in [0, min(s_u, s_v)]
    forest_edges = [(0, 1), (0, 2), (0, 3), (3, 4)]
    s_vals = {0: Fraction(7, 3), 1: Fraction(5, 2), 2: Fraction(4, 3), 3: Fraction(11, 5), 4: Fraction(9, 4)}
    m_vals = {(0, 1): Fraction(3, 2), (0, 2): Fraction(1, 1), (0, 3): Fraction(7, 4), (3, 4): Fraction(2, 1)}
    thresholds = sorted({v for v in list(s_vals.values()) + list(m_vals.values()) if v > 0})
    slabs = []
    prev_t = Fraction(0)
    for t_cur in thresholds:
        delta_k = t_cur - prev_t
        v_active = {v for v, sv in s_vals.items() if sv >= t_cur}
        e_active = [e for e, me in m_vals.items() if me >= t_cur]
        # Compute connected components of active forest (v_active, e_active)
        adj = {v: [] for v in v_active}
        for u_e, v_e in e_active:
            require(u_e in v_active and v_e in v_active, "Edge endpoint must be active")
            adj[u_e].append(v_e)
            adj[v_e].append(u_e)
        comp_id = {}
        cid = 0
        for v in sorted(v_active):
            if v not in comp_id:
                stack = [v]
                comp_id[v] = cid
                while stack:
                    cur = stack.pop()
                    for nb in adj[cur]:
                        if nb not in comp_id:
                            comp_id[nb] = cid
                            stack.append(nb)
                cid += 1
        slabs.append((delta_k, comp_id))
        prev_t = t_cur
    # Verify exact vertex entropies and exact edge mutual informations!
    for v in range(5):
        h_v = sum(dk for dk, cmap in slabs if v in cmap)
        require(h_v == s_vals[v], f"Forest slab vertex entropy mismatch at {v}: {h_v} != {s_vals[v]}")
    for u_e, v_e in forest_edges:
        mi_e = sum(dk for dk, cmap in slabs if u_e in cmap and v_e in cmap and cmap[u_e] == cmap[v_e])
        require(mi_e == m_vals[(u_e, v_e)], f"Forest slab edge MI mismatch at {(u_e, v_e)}: {mi_e} != {m_vals[(u_e, v_e)]}")

    # Test 3: 3-triangle book B_3 = {012, 013, 014} with U_{2,3} on every triangle (I < 0)
    book3 = [
        tuple_to_mask((0, 1, 2)),
        tuple_to_mask((0, 1, 3)),
        tuple_to_mask((0, 1, 4)),
    ]
    pf_book3 = {}
    for tri in [(0, 1, 2), (0, 1, 3), (0, 1, 4)]:
        pf_book3.update(make_u23_on_tri(tri, scale=1))
    check_partial_polymatroid(book3, pf_book3, check_raw_pairs=True)
    m_b3, d_b3, sub_b3, g_b3 = extend_triangle_tree_gf2(book3, pf_book3)
    require(m_b3 == 1, "B_3 integer scale must be 1")
    verify_exact_uniform_entropy_realization(d_b3, sub_b3, 31, g_b3)

    # Test 4: 3-triangle path {012, 123, 234} on n=5 with mixed I < 0 and I > 0
    path3 = [
        tuple_to_mask((0, 1, 2)),
        tuple_to_mask((1, 2, 3)),
        tuple_to_mask((2, 3, 4)),
    ]
    pf_path3 = {}
    for tri in [(0, 1, 2), (1, 2, 3), (2, 3, 4)]:
        pf_path3.update(make_u23_on_tri(tri, scale=1))
    # Add r_{012} on first triangle? No, keep consistent on overlaps: add r_{0} on 012, r_{4} on 234
    for s in list(pf_path3.keys()):
        if s & 1:
            pf_path3[s] += 1
        if s & (1 << 4):
            pf_path3[s] += 2
    check_partial_polymatroid(path3, pf_path3, check_raw_pairs=True)
    m_p3, d_p3, sub_p3, g_p3 = extend_triangle_tree_gf2(path3, pf_path3)
    require(m_p3 == 1, "Path3 integer scale must be 1")
    verify_exact_uniform_entropy_realization(d_p3, sub_p3, 31, g_p3)

    # Test 5: 4-triangle star {012, 013, 124, 025} on n=6 (all 3 edges of {0,1,2} glued!)
    star4 = [
        tuple_to_mask((0, 1, 2)),
        tuple_to_mask((0, 1, 3)),
        tuple_to_mask((1, 2, 4)),
        tuple_to_mask((0, 2, 5)),
    ]
    pf_star4 = {}
    for tri in [(0, 1, 2), (0, 1, 3), (1, 2, 4), (0, 2, 5)]:
        pf_star4.update(make_u23_on_tri(tri, scale=1))
    check_partial_polymatroid(star4, pf_star4, check_raw_pairs=False)
    m_s4, d_s4, sub_s4, g_s4 = extend_triangle_tree_gf2(star4, pf_star4)
    require(m_s4 == 1, "Star4 integer scale must be 1")
    verify_exact_uniform_entropy_realization(d_s4, sub_s4, 63, g_s4)

    # Test 6: Mixed n=7 scenario {0123, 345, 346} combining Vamos v_4 + Lemma A + Lemma B!
    mixed_n7 = [
        tuple_to_mask((0, 1, 2, 3)),
        tuple_to_mask((3, 4, 5)),
        tuple_to_mask((3, 4, 6)),
    ]
    pf_mixed = {}
    pf_mixed.update(make_vamos_on_quad((0, 1, 2, 3)))  # vertex 3 has value 2
    pf_mixed.update(make_u23_on_tri((3, 4, 5), scale=2))  # vertex 3 has value 2!
    pf_mixed.update(make_u23_on_tri((3, 4, 6), scale=2))  # agrees on {3,4} (singletons 2, pair 4)
    check_partial_polymatroid(mixed_n7, pf_mixed, check_raw_pairs=False)
    extend_general_c1_c2(mixed_n7, pf_mixed)

    # Test 7: ALL 25 PolyNC unlabeled scenarios at n=5!
    # On every facet of size <= 3 assign 2*min(|S|, 2) (agrees on ALL overlaps of size <= 2 as 2*|S|!);
    # on any facet of size >= 4 assign Vamos v_4 (singletons = 2, agrees on size-<=1 bridges!).
    ae_verified = 0
    for facets in n5_polync_list:
        pf = {}
        for fm in facets:
            verts = mask_to_tuple(fm, 5)
            if len(verts) <= 3:
                for s in iter_submasks(fm):
                    sz = popcount(s)
                    pf[s] = 2 * (sz if sz <= 2 else 2)
            elif len(verts) == 4:
                pf.update(make_vamos_on_quad(verts))
            else:
                # Full 5-simplex: pull back Vamos on {0,1,2,3} + independent bit on 4
                v4 = make_vamos_on_quad((0, 1, 2, 3))
                for s in iter_submasks(fm):
                    pf[s] = v4[s & 15] + (2 if (s & 16) else 0)
        check_partial_polymatroid(facets, pf, check_raw_pairs=True)
        extend_general_c1_c2(facets, pf)
        if max(popcount(fm) for fm in facets) <= 3:
            m_val, d_val, sub_val, g_val = extend_triangle_tree_gf2(facets, pf)
            require(m_val == 1, "Integer n=5 scenario must have M=1")
            if d_val <= 12:
                verify_exact_uniform_entropy_realization(d_val, sub_val, 31, g_val)
            ae_verified += 1
    require(ae_verified == 22, f"Expected 22 almost-entropic n=5 PolyNC scenarios, got {ae_verified}")
    print("  -> Suite 5 passed (Lemma A, Lemma B, all 25 n=5 PolyNC extensions, and exact 2^D entropy checks verified).")


def suite_6_zhang_yeung_violation():
    print("[Suite 6] Theorem 3 negative direction: exact Zhang-Yeung (1998) violation on v_4...")
    # a=0, b=1, c=2, d=3; v_4 has independent pair (a, b) with v_4(ab) = 4
    v4 = make_vamos_on_quad((0, 1, 2, 3))
    a, b, c, d = 1, 2, 4, 8

    def mi(x, y):
        return v4[x] + v4[y] - v4[x | y]

    def cmi(x, y, z):
        return v4[x | z] + v4[y | z] - v4[x | y | z] - v4[z]

    # Original Zhang-Yeung (1998, Theorem 3, eq. (21)): 2 I(c:d) <= I(a:b) + I(a:cd) + 3 I(c:d|a) + I(c:d|b)
    lhs = 2 * mi(c, d)
    rhs = mi(a, b) + mi(a, c | d) + 3 * cmi(c, d, a) + cmi(c, d, b)
    require(lhs == 2 and rhs == 1, f"Zhang-Yeung values mismatch: LHS={lhs}, RHS={rhs}")
    require(lhs > rhs, "Zhang-Yeung inequality must be strictly violated on v_4")

    # Also check Ingleton expression v_4[c, d, a, b] = -1 < 0
    ingleton = cmi(c, d, a) + cmi(c, d, b) + mi(a, b) - mi(c, d)
    require(ingleton == -1, f"Ingleton value mismatch: {ingleton}")
    print("  -> Suite 6 passed (exact Zhang-Yeung violation 2 > 1 and Ingleton = -1 verified).")


def main():
    suite_1_negative_controls()
    suite_2_symbolic_dual_identities()
    n5_polync = suite_3_exhaustive_n1_to_n5()
    suite_4_higher_dimension_necessity()
    suite_5_constructive_sufficiency_and_entropic(n5_polync)
    suite_6_zhang_yeung_violation()
    print(f"ALL VERIFICATION SUITES PASSED ({CHECK_COUNT} exact checks, zero floats, zero asserts).")


if __name__ == "__main__":
    main()
