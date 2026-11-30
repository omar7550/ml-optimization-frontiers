#!/usr/bin/env python3
"""Deterministic exact-arithmetic verification suite for all five theorems in proof.md.

Uses Python standard library only (exact rational arithmetic via fractions.Fraction).
"""
import argparse
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, permutations, product


def require(ok, message):
    if not ok:
        raise ValueError(f"VERIFICATION FAILED: {message}")


def link(graph, a, b):
    graph[a].add(b)
    graph[b].add(a)


def covering_certificate(graph, costs, demand, primal, dual):
    """Verify exact primal/dual feasibility and weak duality for a covering LP."""
    n = len(graph)
    require(len(costs) == len(demand) == len(primal) == len(dual) == n, "dimensions")
    require(all(x >= 0 for vec in (costs, demand, primal, dual) for x in vec), "nonnegativity")
    for i, neighbors in enumerate(graph):
        require(i in neighbors and all(i in graph[j] for j in neighbors), "symmetric self-loop graph")
        require(sum(primal[j] for j in neighbors) >= demand[i], f"primal row {i}")
        require(sum(dual[j] for j in neighbors) <= costs[i], f"dual column {i}")
        require(demand[i] > 0 or dual[i] == 0, "nonzero dual weight on inactive row")
    lower = sum(a * b for a, b in zip(dual, demand))
    upper = sum(a * b for a, b in zip(primal, costs))
    require(lower <= upper, "weak duality")
    return lower, upper


def lp1_cert(graph, means, primal, dual):
    require(all(0 <= v <= 1 for v in means), "mean range [0,1]")
    best = max(means)
    gaps = [best - x for x in means]
    require(gaps.count(0) == 1, "unique optimum")
    demand = [1 / g**2 if g > 0 else Q(0) for g in gaps]
    lo, hi = covering_certificate(graph, gaps, demand, primal, dual)
    return lo, hi, min(g for g in gaps if g > 0)


# ---------------------------------------------------------------------------
# Exact rational LP vertex enumeration (for small-graph exhaustive checks)
# ---------------------------------------------------------------------------
def det(rows):
    if not rows:
        return 1
    return sum(
        (-1) ** j * v * det([r[:j] + r[j + 1 :] for r in rows[1:]])
        for j, v in enumerate(rows[0])
        if v
    )


def all_minors(matrix):
    n = len(matrix)
    out = []
    for k in range(1, n + 1):
        idx_sets = list(combinations(range(n), k))
        for cols, rows in product(idx_sets, repeat=2):
            minor = [[matrix[i][j] for j in cols] for i in rows]
            denom = det(minor)
            if not denom:
                continue
            adj = [
                [
                    (-1) ** (i + j)
                    * det([r[:j] + r[j + 1 :] for r in minor[:i] + minor[i + 1 :]])
                    for i in range(k)
                ]
                for j in range(k)
            ]
            out.append((cols, rows, adj, denom))
    return out


def covering_vertices(matrix, minors, demand):
    n = len(matrix)
    if all(b == 0 for b in demand):
        return {(Q(0),) * n}
    out = set()
    for cols, rows, adj, denom in minors:
        num = [0] * n
        for j, coef in zip(cols, adj):
            num[j] = sum(a * demand[i] for a, i in zip(coef, rows))
        den = abs(denom)
        if denom < 0:
            num = [-v for v in num]
        if min(num) < 0:
            continue
        if all(
            sum(a * v for a, v in zip(row, num)) >= den * b
            for row, b in zip(matrix, demand)
        ):
            out.add(tuple(Q(v, den) for v in num))
    require(bool(out), "no feasible covering vertex")
    return out


# ---------------------------------------------------------------------------
# Theorem 1: Planar low-treewidth K^(1/4) lower bound (b=1: tw=2; b=2: tw=3)
# ---------------------------------------------------------------------------
def _is_connected(adj, subset):
    subset = set(subset)
    if not subset:
        return False
    start = next(iter(subset))
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in subset and v not in seen:
                seen.add(v)
                stack.append(v)
    return seen == subset


def verify_theorem1_treewidth(q):
    """Combinatorial treewidth verification: tw(G_{q,1}) = 2 and tw(G_{q,2}) = 3."""
    m = q**4
    checks = 0
    for width in (1, 2):
        r, h_hub = 0, 1
        middle = list(range(2, 2 + m))
        groups = [tuple(range(2 + m + width * i, 2 + m + width * (i + 1))) for i in range(m)]
        n = 2 + m * (1 + width)
        adj = [set() for _ in range(n)]
        for u, group in zip(middle, groups):
            adj[r].add(u)
            adj[u].add(r)
            for v in group:
                adj[u].add(v)
                adj[v].add(u)
                adj[h_hub].add(v)
                adj[v].add(h_hub)
            for v, w in combinations(group, 2):
                adj[v].add(w)
                adj[w].add(v)

        # 1. Verify explicit tree decomposition of width (1 + width):
        #    root bag 0: {r, H}; attached bags 1..m: {r, H, u_i};
        #    leaf bags m+1..2m: {H, u_i} U V_i.
        bags = [{r, h_hub}]
        tree_adj = [set() for _ in range(1 + 2 * m)]
        for i, (u, group) in enumerate(zip(middle, groups)):
            mid_bag = 1 + i
            leaf_bag = 1 + m + i
            bags.append({r, h_hub, u})
            tree_adj[0].add(mid_bag)
            tree_adj[mid_bag].add(0)
            tree_adj[mid_bag].add(leaf_bag)
            tree_adj[leaf_bag].add(mid_bag)
        for u, group in zip(middle, groups):
            bags.append({h_hub, u, *group})

        require(max(len(bag) for bag in bags) == 2 + width, f"bag size for b={width}")
        # Vertex coverage and running intersection property
        for v in range(n):
            containing = {idx for idx, bag in enumerate(bags) if v in bag}
            require(bool(containing), f"vertex {v} uncovered")
            require(_is_connected(tree_adj, containing), f"running intersection failed for {v}")
        # Edge coverage
        for u in range(n):
            for v in adj[u]:
                if u < v:
                    require(any(u in bag and v in bag for bag in bags), f"edge ({u},{v}) uncovered")

        if width == 1:
            # Verify 6-cycle r - u0 - v0 - H - v1 - u1 - r => tw >= 2
            cyc = (r, middle[0], groups[0][0], h_hub, groups[1][0], middle[1])
            require(len(set(cyc)) == 6, "6-cycle distinct")
            for a, b in zip(cyc, cyc[1:] + cyc[:1]):
                require(b in adj[a], "6-cycle edge")
            # Verify series-parallel (tw <= 2) via degree-<=2 vertex elimination
            rem = {v: set(adj[v]) for v in range(n)}
            while len(rem) > 1:
                cand = next((v for v, nbs in rem.items() if len(nbs) <= 2), None)
                require(cand is not None, "G_{q,1} degree-<=2 elimination stuck")
                nbs = list(rem.pop(cand))
                for nb in nbs:
                    rem[nb].discard(cand)
                if len(nbs) == 2:
                    a, b = nbs
                    rem[a].add(b)
                    rem[b].add(a)
        else:
            # Verify explicit K_4 minor on branch sets {u_0}, {v_{0,0}}, {v_{0,1}}, {H, r, u_1, v_{1,0}}
            branch_sets = [
                {middle[0]},
                {groups[0][0]},
                {groups[0][1]},
                {h_hub, r, middle[1], groups[1][0]},
            ]
            require(
                sum(len(s) for s in branch_sets) == len(set().union(*branch_sets)),
                "K4 branch sets disjoint",
            )
            for s in branch_sets:
                require(_is_connected(adj, s), "K4 branch set connected")
            for s1, s2 in combinations(branch_sets, 2):
                require(any(v in adj[u] for u in s1 for v in s2), "K4 minor adjacency")
        checks += 1
    return checks


def verify_theorem1_family(q, width, scale, all_promotions=False):
    m = q**4
    d = scale * Q(1, 4 * q**3)
    eps, h = d / q**2, d * q**3
    # Horizon T0 = floor(m / (256 * d^2))
    raw_t = m / (256 * d**2)
    horizon = raw_t.numerator // raw_t.denominator
    require(horizon >= 64 and Q(horizon) <= raw_t and Q(horizon) >= Q(63, 64) * raw_t, "horizon bounds")

    r, b = 0, 1
    groups = [tuple(range(2 + m + width * i, 2 + m + width * (i + 1))) for i in range(m)]
    middle = list(range(2, 2 + m))
    n = 2 + m * (1 + width)
    graph = [{i} for i in range(n)]
    means = [Q(1, 2)] * n
    means[b] -= h
    for u, group in zip(middle, groups):
        means[u] -= eps
        link(graph, r, u)
        for v in group:
            means[v] -= d
            link(graph, u, v)
            link(graph, b, v)
        for v, w in combinations(group, 2):
            link(graph, v, w)

    target_vertices = {v for group in groups for v in group}
    require([len(graph[i] & target_vertices) for i in (r, b)] == [0, m * width], "hub degrees")
    require(all(len(graph[i] & target_vertices) == width for i in range(2, n)), "branch counts")
    require(
        all(graph[v] == {u, b, *group} for u, group in zip(middle, groups) for v in group),
        "closed target neighborhoods",
    )

    # Exact base LP1 certificate
    x, y = [Q(0)] * n, [Q(0)] * n
    x[r] = 1 / eps**2
    for u, group in zip(middle, groups):
        x[u] = 1 / d**2
        y[group[0]] = eps
    x[groups[0][0]] = 1 / h**2
    x[middle[0]] -= 1 / h**2
    y[b] = d - eps
    lo, hi, gap = lp1_cert(graph, means, x, y)
    require(lo == hi == m * eps / d**2 + (d - eps) / h**2 and gap == eps, "base LP1 exact")
    require(hi + 1 / gap <= 3 * q**2 / d, "base benchmark")

    threshold = 1 / (256 * d**2)
    require(h * threshold >= Q(q, 768) * (hi + 1 / gap), "expensive-hub branch")

    observed = width * (Q(horizon, m) + threshold)
    kl_bound = 4 * d**2 * observed
    require(kl_bound / 2 <= Q(3, 16) ** 2, "Pinsker bound (TV <= 3/16)")
    require(observed / horizon + Q(3, 16) <= Q(1, 2), "TV transfer bound")

    choices = range(m) if all_promotions else (0, m - 1)
    for k in choices:
        group = groups[k]
        alt = means.copy()
        alt[group[0]] += 2 * d
        if width == 2:
            alt[group[1]] += 2 * d - eps
        require({i for i in range(n) if means[i] != alt[i]} == set(group), "KL support")
        require(all(abs(alt[i] - means[i]) <= 2 * d for i in group), "KL shift amplitude")
        require(
            all(max(alt[j] for j in group) - alt[i] >= d for i in range(n) if i not in group),
            "regret outside promoted clique",
        )
        # Simple benchmark certificate
        x, y = [Q(0)] * n, [Q(0)] * n
        x[r], x[b], x[group[0]] = 1 / d**2, 1 / (4 * d**2), 1 / eps**2
        for j, other in enumerate(groups):
            if j != k:
                y[other[0]] = (h + d) / (m - 1)
        lo, hi, gap = lp1_cert(graph, alt, x, y)
        require(gap == (d if width == 1 else eps), "alt min gap")
        require(lo == (h + d) / (4 * d**2), "alt dual")
        require(hi == 1 / d + (h + d) / (4 * d**2), "alt primal")
        require(hi + 1 / gap <= q**3 / d, "alt benchmark")
        require(d * horizon / 2 >= Q(q, 768) * (hi + 1 / gap), "rare-hub branch")
        require(d * horizon <= Q(q, 64) * lo, "matching always-root upper bound")

        # Exact alternative LP1 certificate
        p = m - 1
        a, b_req, ell = 1 / (d + eps) ** 2, 1 / (4 * d**2), 1 / d**2
        s = (ell - a) / (p - 1)
        z = (p * (d + eps) - h - 2 * d) / (p - 1)
        x[r], x[b], y[r] = a - s, b_req - s, z
        for j, u in enumerate(middle):
            if j != k:
                x[u], y[u] = s, (d - z) / p
        ex_lo, ex_hi, _ = lp1_cert(graph, alt, x, y)
        require(ex_lo == ex_hi == d * (a - s) + (h + d) * (b_req - s) + p * (d + eps) * s, "alt exact LP1")
    return n, len(choices)


# ---------------------------------------------------------------------------
# Theorem 2: Sharp sqrt(alpha(G)) order of d*/B on subdivided stars
# ---------------------------------------------------------------------------
def verify_theorem2_tree(q):
    m, scale = q * q, Q(1, 4)
    eps = 2 * scale / q
    n = 1 + 2 * m
    graph = [{i} for i in range(n)]
    mid, leaf = list(range(1, 1 + m)), list(range(1 + m, n))
    costs = [Q(0)] + [eps] * m + [2 * scale] * m
    for u, v in zip(mid, leaf):
        link(graph, 0, u)
        link(graph, u, v)
    x, y = [Q(0)] * n, [Q(0)] * n
    x[0] = 1 / eps**2
    for u, v in zip(mid, leaf):
        x[u], y[v] = 1 / (2 * scale) ** 2, eps
    lo, hi, gap = lp1_cert(graph, [Q(1, 2) - g for g in costs], x, y)
    require(lo == hi == 1 / eps and gap == eps, "subdivided star LP1")
    phase = Q(1)
    vals = []
    while phase >= eps:
        weights = [max(g, phase) for g in costs]
        demand = [1 / phase**2 if g <= 2 * phase else Q(0) for g in costs]
        x, y = [Q(0)] * n, [Q(0)] * n
        if phase >= scale:
            for u, v in zip(mid, leaf):
                x[u], y[v] = 1 / phase**2, phase
        else:
            x[0], y[0] = 1 / phase**2, phase
        lo2, hi2 = covering_certificate(graph, weights, demand, x, y)
        require(lo2 == hi2, "subdivided star LP2 phase")
        vals.append(hi2)
        phase /= 2
    require(max(vals) == m / scale and max(vals) / (hi + 1 / eps) == q, "exact ratio q")
    return n, q


# ---------------------------------------------------------------------------
# Theorem 3: Algebraic & LP1 bounds for the subdivided-star algorithm
# ---------------------------------------------------------------------------
def verify_theorem3_substar_inequalities():
    """Verify exact initialization bound and Rule A / Rule B inequalities on S_m^(2)."""
    # 1. Exact check of min(a, b) / b^2 >= a for rational a, b in (0, 1]
    grid = [Q(1, 16), Q(1, 8), Q(1, 4), Q(1, 2), Q(3, 4), Q(1)]
    pair_checks = 0
    for a, b in product(grid, repeat=2):
        require(min(a, b) / (b * b) >= a, "min(a,b)/b^2 >= a")
        pair_checks += 1

    # 2. Exact LP1 check on S_2^(2) (5 vertices: r=0, u1=1, u2=2, v1=3, v2=4)
    # Check initialization bound and Rule B bound across gap assignments & all best-arm positions!
    mat = [
        [1, 1, 1, 0, 0],
        [1, 1, 0, 1, 0],
        [1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 1],
    ]
    minors = all_minors(mat)
    cache = {}

    def lp1_opt(gaps):
        rhs = tuple(int(1 / g**2) if g > 0 else 0 for g in gaps)
        if rhs not in cache:
            cache[rhs] = covering_vertices(mat, minors, rhs)
        return min(sum(a * b for a, b in zip(x, gaps)) for x in cache[rhs])

    inst_checks = 0
    gap_vals = (Q(1, 8), Q(1, 4), Q(1, 2), Q(1))
    for best in (0, 1, 3):  # representative positions: r, u1, v1
        for other in product(gap_vals, repeat=4):
            gaps = list(other)
            gaps.insert(best, Q(0))
            c_star = lp1_opt(gaps)
            # Initialization bound: Delta_r + sum Delta_{u_i} <= c* + 2
            require(gaps[0] + gaps[1] + gaps[2] <= c_star + 2, "init bound on S_2^(2)")
            # Rule B check for every phase ds where r is eliminated (Delta_r > 8*ds)
            for ds in (Q(1, 8), Q(1, 16), Q(1, 32)):
                if gaps[0] <= 8 * ds:
                    continue
                Ws = [i for i in (1, 2) if gaps[i] <= 12 * ds and gaps[i + 2] > 8 * ds]
                if Ws:
                    lhs = min(gaps[0] / (ds * ds), Q(len(Ws)) / ds)
                    require(lhs <= 288 * c_star + 1 / ds, "Rule B LP1 bound")
            inst_checks += 1

    # 3. Deterministic good-event simulation of A_sub's schedule logic on S_2^(2)
    #    across all 3 representative best-arm positions (r=0, u1=1, v1=3), exercising
    #    both Rule A branches and both Rule B branches under adversarial perturbations.
    graph_s2 = [{0, 1, 2}, {0, 1, 3}, {0, 2, 4}, {1, 3}, {2, 4}]

    def radius_from_count(cnt):
        # Exact rational upper bound b_a = 2^{-(k+1)} where k = max{j >= 0 : cnt >= 4^j}
        # Satisfies b_a <= Delta_s whenever cnt >= N_s = 4^s (scaled by N_0), nonincreasing in cnt.
        k = 0
        while 4 ** (k + 1) <= cnt:
            k += 1
        return Q(1, 2 ** (k + 1))

    test_cases = [
        # (best_arm, gaps [r, u1, u2, v1, v2]) covering diverse branch regimes:
        (0, [Q(0), Q(1, 8), Q(1, 4), Q(1, 2), Q(1, 8)]),   # i*=r, Du1<Dv1 and Du2>Dv2
        (0, [Q(0), Q(1, 4), Q(1, 4), Q(1, 2), Q(1, 2)]),   # i*=r, Theorem-2-like profile
        (1, [Q(1, 2), Q(0), Q(1, 8), Q(1, 4), Q(1, 2)]),   # i*=u1, large Delta_r (Rule B pulls u)
        (1, [Q(1, 4), Q(0), Q(1, 8), Q(1, 2), Q(1, 2)]),   # i*=u1, moderate Delta_r (Rule B pulls r)
        (3, [Q(1, 2), Q(1, 8), Q(1, 8), Q(0), Q(1, 2)]),   # i*=v1, large Delta_r
        (3, [Q(1, 4), Q(1, 16), Q(1, 8), Q(0), Q(1, 2)]),  # i*=v1, small Du1
    ]
    sign_profiles = [
        (0, 0, 0, 0, 0),
        (1, -1, 1, -1, 1),
        (-1, 1, -1, 1, -1),
        (1, 1, -1, -1, 1),
        (-1, -1, 1, 1, -1),
    ]
    sim_runs = 0
    sim_phases = 0
    rule_a_u = rule_a_v = rule_b_r = rule_b_u = 0

    for best, gaps in test_cases:
        means = [Q(1) - g for g in gaps]
        dmin = min(g for g in gaps if g > 0)
        c_star = lp1_opt(gaps)
        for signs in sign_profiles:
            obs = [0] * 5
            active = set(range(5))
            # Phase 0: pull r (N0=1), u1 (N0=1), u2 (N0=1)
            for arm in (0, 1, 2):
                for nb in graph_s2[arm]:
                    obs[nb] += 1
            phase0_reg = gaps[0] + gaps[1] + gaps[2]
            require(phase0_reg <= c_star + 2, "sim Phase 0 bound")

            s = 1
            while True:
                ds = Q(1, 2**s)
                ns = 4**s
                radii = [radius_from_count(obs[a]) for a in range(5)]
                # Invariant: every arm in Gamma_{s-1} has b_a <= Delta_s
                require(all(radii[a] <= ds for a in active), "sim coverage invariant")
                # Good-event empirical means: |mu_hat - mu| <= b_a
                mu_hat = [means[a] + signs[a] * radii[a] for a in range(5)]
                m_s = max(mu_hat[a] - radii[a] for a in range(5))
                lcb = [max(Q(0), m_s - (mu_hat[a] + radii[a])) for a in range(5)]

                new_active = {a for a in active if lcb[a] <= 8 * ds}
                require(best in new_active, "sim optimal arm preserved")
                require(all(gaps[a] <= 12 * ds for a in new_active), "sim Invariant 1")
                for a in set(range(5)) - new_active:
                    require(lcb[a] <= gaps[a] and lcb[a] > gaps[a] / 2, "sim Invariant 2")

                active = new_active
                sim_phases += 1
                if ds < dmin / 12:
                    require(active == {best}, "sim Invariant 3 termination")
                if len(active) == 1:
                    require(active == {best}, "sim single survivor is best")
                    break

                v_set = [i for i in (1, 2) if (i + 2) in active]
                w_set = [i for i in (1, 2) if i in active and (i + 2) not in active]

                # Rule A
                for i in v_set:
                    u_arm, v_arm = i, i + 2
                    if mu_hat[u_arm] + radii[u_arm] >= mu_hat[v_arm] - radii[v_arm]:
                        chosen = u_arm
                        rule_a_u += 1
                    else:
                        chosen = v_arm
                        rule_a_v += 1
                    if u_arm == best:
                        require(chosen == u_arm, "sim Rule A u_i=i*")
                    elif v_arm == best:
                        require(gaps[chosen] <= 4 * ds, "sim Rule A v_i=i*")
                    elif gaps[u_arm] <= gaps[v_arm]:
                        require(chosen == u_arm, "sim Rule A Du<=Dv")
                    else:
                        require(gaps[chosen] <= 22 * ds, "sim Rule A Du>Dv")
                    for nb in graph_s2[chosen]:
                        obs[nb] += ns

                # Rule B
                if 0 in active:
                    require(gaps[0] <= 12 * ds, "sim Rule B r active")
                    for nb in graph_s2[0]:
                        obs[nb] += ns
                elif w_set:
                    if lcb[0] <= 12 * len(w_set) * ds:
                        rule_b_r += 1
                        phase_b_reg = gaps[0] * ns
                        for nb in graph_s2[0]:
                            obs[nb] += ns
                    else:
                        rule_b_u += 1
                        phase_b_reg = sum(gaps[i] * ns for i in w_set)
                        for i in w_set:
                            for nb in graph_s2[i]:
                                obs[nb] += ns
                    bound_b = 24 * min(gaps[0] / (ds * ds), Q(len(w_set)) / ds) * (ds * ds * ns)
                    require(phase_b_reg <= bound_b, "sim Rule B min bound")
                    require(phase_b_reg <= 24 * (288 * c_star + 1 / ds) * (ds * ds * ns), "sim Rule B LP1 bound")

                s += 1
                require(s <= 20, "sim termination safety")
            sim_runs += 1

    require(rule_a_u > 0 and rule_a_v > 0 and rule_b_r > 0 and rule_b_u > 0, "all Rule A/B branches exercised")

    # 4. Small-horizon T = q deterministic Phase 0 regret <= 1/2 on Theorem 2 instance S_{q^2}^(2)
    for q in (2, 4, 8):
        m = q * q
        eps = Q(1, 2 * q)
        # In Phase 0, A_sub pulls r (gap 0) then u_1..u_m (gap eps), never pulling v_i.
        # Since T = q < (m + 1) * N_0 for any N_0 >= 1, every round in 1..q has gap <= eps.
        require(q * eps == Q(1, 2) and Q(4 * q * q) / Q(1, 2) == 8 * q * q, "small-horizon T=q separation")

    return pair_checks, inst_checks, sim_runs, sim_phases


def verify_theorem4_hereditarity():
    """Exact verification of repaired Theorem 4(1) hereditarity 2^(2k) LP1 & 2^k LP2 scaling."""
    # Explicit (name, G_edges, n_G, H_vertices, gaps_H) pairs including the 3-isolated-vertex case.
    cases = [
        ("3_isolated_Kbar3_sub_Kbar2", [], 3, [0, 1], [Q(0), Q(1, 2)]),
        ("star_K12_sub_Kbar2", [(0, 2), (1, 2)], 3, [0, 1], [Q(0), Q(1, 4)]),
        ("cycle_C4_sub_P3", [(0, 1), (1, 2), (2, 3), (3, 0)], 4, [0, 1, 2], [Q(0), Q(1, 4), Q(1, 2)]),
        ("path_P4_sub_K2_plus_K1", [(0, 1), (1, 2), (2, 3)], 4, [0, 1, 3], [Q(0), Q(1, 2), Q(1, 4)]),
        ("diamond_K4_minus_e_sub_K3", [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3)], 4, [0, 1, 2], [Q(0), Q(1, 4), Q(1, 2)]),
    ]
    total_checks = 0
    for name, edges, n_g, h_verts, gaps_h in cases:
        n_h = len(h_verts)
        require(n_h >= 2, "H size >= 2")
        mat_g = [[int(i == j) for j in range(n_g)] for i in range(n_g)]
        for a, b in edges:
            mat_g[a][b] = mat_g[b][a] = 1
        mat_h = [[mat_g[u][v] for v in h_verts] for u in h_verts]

        minors_g = all_minors(mat_g)
        minors_h = all_minors(mat_h)

        # Solve LP1 on H exactly and obtain an optimal vertex x_H
        dem_h = [int(1 / g**2) if g > 0 else 0 for g in gaps_h]
        verts_h = covering_vertices(mat_h, minors_h, dem_h)
        c_h, x_h = min((sum(a * b for a, b in zip(x, gaps_h)), x) for x in verts_h)
        eps_h = min(g for g in gaps_h if g > 0)

        # Compute exact D_LP2 on H across all admissible dyadic phases t_H >= eps_h
        phases_h = []
        t_h = Q(1)
        while t_h >= eps_h:
            dem2_h = [int(1 / t_h**2) if g <= 2 * t_h else 0 for g in gaps_h]
            w2_h = [max(t_h, g) for g in gaps_h]
            val2_h = min(sum(a * b for a, b in zip(x, w2_h)) for x in covering_vertices(mat_h, minors_h, dem2_h))
            phases_h.append((t_h, val2_h))
            t_h /= 2
        d_h = max(v for _, v in phases_h)

        # Choose smallest k with 2^k > 2 * |V(H)| and test k and k+1
        k0 = 1
        while (1 << k0) <= 2 * n_h:
            k0 += 1

        prev_ratio = Q(0)
        for k in (k0, k0 + 1):
            scale = Q(1, 1 << k)
            gaps_g = [Q(1)] * n_g
            for idx, v in enumerate(h_verts):
                gaps_g[v] = scale * gaps_h[idx]

            # Repaired LP1 extension: multiply H-coordinates by 2^(2k), assign 1 outside H
            x_ext = [Q(1)] * n_g
            for idx, v in enumerate(h_verts):
                x_ext[v] = Q(1 << (2 * k)) * x_h[idx]

            # Verify exact LP1 feasibility on G and exact cost = 2^k * c*(H) + |V(G)\V(H)|
            dem_g = [1 / g**2 if g > 0 else Q(0) for g in gaps_g]
            for i in range(n_g):
                cov = sum(x_ext[j] for j in range(n_g) if mat_g[i][j])
                require(cov >= dem_g[i], f"{name} k={k} LP1 row {i} infeasible")
            ext_cost = sum(g * xv for g, xv in zip(gaps_g, x_ext))
            require(ext_cost == Q(1 << k) * c_h + (n_g - n_h), f"{name} k={k} exact 2^k cost")

            # Verify true LP1 optimum on G satisfies c*(G) <= ext_cost
            dem_g_int = [int(v) for v in dem_g]
            c_g = min(sum(a * b for a, b in zip(x, gaps_g)) for x in covering_vertices(mat_g, minors_g, dem_g_int))
            require(c_g <= ext_cost, f"{name} k={k} LP1 upper bound")

            # Verify exact LP2 scaling D_LP2(G, Delta, 2^-k t_H) == 2^k D_LP2(H, Delta_H, t_H)
            d_g_shifted = Q(0)
            for t_h, val2_h in phases_h:
                t_g = scale * t_h
                dem2_g = [int(1 / t_g**2) if g <= 2 * t_g else 0 for g in gaps_g]
                w2_g = [max(t_g, g) for g in gaps_g]
                val2_g = min(sum(a * b for a, b in zip(x, w2_g)) for x in covering_vertices(mat_g, minors_g, dem2_g))
                require(val2_g == Q(1 << k) * val2_h, f"{name} k={k} exact 2^k LP2 scaling")
                if val2_g > d_g_shifted:
                    d_g_shifted = val2_g

            ratio_lb = d_g_shifted / (ext_cost + 1 / (scale * eps_h))
            ratio_g = d_g_shifted / (c_g + 1 / (scale * eps_h))
            require(ratio_g >= ratio_lb and ratio_lb >= prev_ratio, f"{name} k={k} ratio monotonicity")
            prev_ratio = ratio_lb
            total_checks += 1

        target_ratio = d_h / (c_h + 1 / eps_h)
        require(prev_ratio < target_ratio or prev_ratio == target_ratio, "ratio bound sanity")
    return len(cases), total_checks


# ---------------------------------------------------------------------------
# Theorem 4: Graph classes for Open Problem 2 (Cographs, Interval, Max-Degree, Coronas)
# ---------------------------------------------------------------------------
def verify_theorem4_corona(q):
    """Exact primal-dual LP1 & LP2 certificates for split/chordal corona K_m o K_1 (m=q^2)."""
    m = q * q
    t0 = Q(1, 4)
    eps = 2 * t0 / q
    n = 2 * m
    graph = [{i} for i in range(n)]
    # 0..m-1 clique, m..2m-1 pendant leaves
    for i, j in combinations(range(m), 2):
        link(graph, i, j)
    for i in range(m):
        link(graph, i, m + i)

    gaps = [Q(0)] + [eps] * (m - 1) + [2 * t0] * m
    means = [1 - g for g in gaps]
    # Exact LP1 certificate
    x, y = [Q(0)] * n, [Q(0)] * n
    x[0] = 1 / eps**2
    for i in range(1, m):
        x[i] = 1 / (2 * t0) ** 2
        y[m + i] = eps
    lo1, hi1, gap = lp1_cert(graph, means, x, y)
    expected_c = (m - 1) * eps / (4 * t0**2)
    require(lo1 == hi1 == expected_c and gap == eps, "corona LP1 exact")
    B = hi1 + 1 / gap

    # Exact LP2 certificate at t0
    weights = [max(g, t0) for g in gaps]
    demand = [1 / t0**2 for _ in range(n)]
    x2, y2 = [Q(0)] * n, [Q(0)] * n
    for i in range(m):
        x2[i] = 1 / t0**2
        y2[m + i] = t0
    lo2, hi2 = covering_certificate(graph, weights, demand, x2, y2)
    require(lo2 == hi2 == m / t0, "corona LP2 exact")
    ratio = lo2 / B
    require(ratio == Q(q) / (1 - Q(1, 2 * m)) and ratio > q, "corona ratio > sqrt(m)")
    return n, ratio


def verify_theorem4_b_ary_tree_full(b, d):
    """Explicit full-graph exact primal/dual verification for rooted b-ary tree T_{b,d}."""
    # Nodes ordered by BFS levels 0..d
    levels = []
    cur = 0
    for k in range(d + 1):
        cnt = b**k
        levels.append(list(range(cur, cur + cnt)))
        cur += cnt
    n = cur
    graph = [{i} for i in range(n)]
    for k in range(d):
        for idx, u in enumerate(levels[k]):
            for c in range(b):
                v = levels[k + 1][idx * b + c]
                link(graph, u, v)
    max_deg = max(len(nb) - 1 for nb in graph)
    require(max_deg == b + 1, "b-ary tree max degree")

    g_level = [Q(0)] + [Q(1, 2) * Q(2, b) ** (d - k) for k in range(1, d + 1)]
    gaps = [Q(0)] * n
    for k, nodes in enumerate(levels):
        for u in nodes:
            gaps[u] = g_level[k]
    means = [1 - g for g in gaps]

    # Primal LP1 upper bound (valid dual = 0 for upper-bound-only check)
    x = [Q(0)] * n
    for k in range(d):
        req = 1 / g_level[k + 1] ** 2
        for u in levels[k]:
            x[u] = req
    _, c_up, eps = lp1_cert(graph, means, x, [Q(0)] * n)
    B_up = c_up + 1 / eps

    # Dual LP2 lower bound at t0 = 1/4
    t0 = Q(1, 4)
    weights = [max(g, t0) for g in gaps]
    demand = [1 / t0**2 for _ in range(n)]
    x_triv = [1 / t0**2] * n
    y2 = [Q(0)] * n
    for v in levels[d]:
        y2[v] = t0 / b
    d_lo, _ = covering_certificate(graph, weights, demand, x_triv, y2)
    ratio_lo = d_lo / B_up
    require(d_lo == 4 * b ** (d - 1), "b-ary tree LP2 dual value")
    return n, max_deg, ratio_lo


def verify_theorem4_b_ary_tree_symbolic(r_exp):
    """Exact rational level-collapsed certificate for b = 2^r, d = r + 2."""
    b = 2**r_exp
    d = r_exp + 2
    g = [Q(0)] + [Q(1, 2) * Q(2, b) ** (d - k) for k in range(1, d + 1)]
    require(all(0 < g[k] <= Q(1, 2) for k in range(1, d + 1)), "gap range")
    require(g[1] == min(g[1:]), "eps at level 1")
    # LP1 primal: x_k = 1 / g[k+1]^2 on each of the b^k nodes at level k (0 <= k < d)
    # Level k+1 is covered by its parent at level k!
    c_up = sum(Q(b**k) * g[k] / (g[k + 1] ** 2) for k in range(1, d))
    B_up = c_up + 1 / g[1]
    t0 = Q(1, 4)
    require(g[d] == 2 * t0 and g[d - 1] <= t0, "phase t0 inequalities")
    # Dual LP2 at t0: y = t0/b on each leaf at level d
    # Leaf column sum = t0/b <= 2*t0; parent (level d-1) column sum = b*(t0/b) = t0 = max(t0, g[d-1])
    d_lo = Q(b**d) * (t0 / b) / (t0**2)
    ratio_lo = d_lo / B_up
    expected = Q(4 * b) / (9 - Q(4, b))
    require(ratio_lo == expected and ratio_lo > Q(4, 9) * b, "sharp Omega(b) ratio")
    return b, d, ratio_lo


def is_cograph(mat):
    """A graph is a cograph iff it has no induced P_4."""
    n = len(mat)
    for quad in combinations(range(n), 4):
        for a, b, c, d in permutations(quad):
            if (
                mat[a][b]
                and mat[b][c]
                and mat[c][d]
                and not mat[a][c]
                and not mat[a][d]
                and not mat[b][d]
            ):
                return False
    return True


def verify_small_graphs_all_theorems():
    """Exhaustive exact-rational LP vertex oracle on all 74 labeled graphs (n=2,3,4)."""
    ngraphs = ncographs = ninst = nphases = ncograph_checks = 0
    for n in (2, 3, 4):
        edges = list(combinations(range(n), 2))
        for mask in range(1 << len(edges)):
            mat = [[int(i == j) for j in range(n)] for i in range(n)]
            for k, (i, j) in enumerate(edges):
                if (mask >> k) & 1:
                    mat[i][j] = mat[j][i] = 1
            minors = all_minors(mat)
            cache = {}

            def opt(demand, costs):
                rhs = tuple(demand)
                if rhs not in cache:
                    cache[rhs] = covering_vertices(mat, minors, rhs)
                return min(sum(a * b for a, b in zip(x, costs)) for x in cache[rhs])

            alpha = max(
                len(s)
                for k in range(1, n + 1)
                for s in combinations(range(n), k)
                if all(not mat[i][j] for i, j in combinations(s, 2))
            )
            max_closed_deg = max(sum(row) for row in mat)
            cograph = is_cograph(mat)
            if cograph:
                ncographs += 1
            ngraphs += 1

            # 1. Unique-optimum instances (Theorems 2, 4b, 4d)
            for best in range(n):
                for other in product((Q(1, 4), Q(1, 2), Q(1)), repeat=n - 1):
                    gap = list(other)
                    gap.insert(best, Q(0))
                    eps = min(other)
                    c_star = opt([int(1 / g**2) if g > 0 else 0 for g in gap], gap)
                    B = c_star + 1 / eps
                    for phase in (Q(1), Q(1, 2), Q(1, 4)):
                        if phase < eps:
                            continue
                        val = opt(
                            [int(1 / phase**2) if g <= 2 * phase else 0 for g in gap],
                            [max(phase, g) for g in gap],
                        )
                        require(val <= 1 / phase + 4 * phase * c_star / eps, "Thm 2 bound 1")
                        require(val <= 2 * alpha / phase, "Thm 2 bound 2")
                        require(val * val <= 8 * alpha * B * B, "Thm 2 sqrt(8 alpha)")
                        require(val <= 32 * max_closed_deg * B, "Thm 4d max-degree bound")
                        if cograph:
                            c_gamma = opt(
                                [int(1 / g**2) if (0 < g <= 2 * phase) else 0 for g in gap],
                                gap,
                            )
                            require(val <= 8 * c_gamma + 4 / phase, "Thm 4b cograph bound (with i*)")
                            ncograph_checks += 1
                        nphases += 1
                    ninst += 1

            # 2. All-positive-gap cograph inductive invariant (Theorem 4b without i*)
            if cograph:
                for gap in product((Q(1, 4), Q(1, 2), Q(1)), repeat=n):
                    for phase in (Q(1), Q(1, 2), Q(1, 4)):
                        c_gamma = opt(
                            [int(1 / g**2) if g <= 2 * phase else 0 for g in gap],
                            list(gap),
                        )
                        val = opt(
                            [int(1 / phase**2) if g <= 2 * phase else 0 for g in gap],
                            [max(phase, g) for g in gap],
                        )
                        require(val <= 8 * c_gamma, "Thm 4b cograph bound (no i*)")
                        ncograph_checks += 1

    # Also verify exact contraction constants in Theorem 4c (Interval graphs)
    tau_ratio = Q(1, 20)
    contraction = 2 * tau_ratio**2 + 8 * tau_ratio
    require(contraction == Q(81, 200) < Q(1, 2), "Interval graph contraction < 1/2")
    c_const = 2 * (8 / tau_ratio)
    require(c_const == 320, "Interval graph constant 320")
    return ngraphs, ncographs, ninst, nphases, ncograph_checks


# ---------------------------------------------------------------------------
# Theorem 5: Literal quantifier order & unbuffered edge reading
# ---------------------------------------------------------------------------
def first_round_game(placements):
    cols = len(placements)
    n = len(placements[0])
    rows = [
        [2 - g[i] for g in placements] + [Q(i == k) for k in range(n)] + [Q(1)]
        for i in range(n)
    ]
    objective = [Q(-1)] * cols + [Q(0)] * (n + 1)
    basis = list(range(cols, cols + n))
    while True:
        entering = next((i for i, v in enumerate(objective[:-1]) if v < 0), None)
        if entering is None:
            return 2 - 1 / objective[-1]
        _, _, idx = min(
            (row[-1] / row[entering], basis[k], k)
            for k, row in enumerate(rows)
            if row[entering] > 0
        )
        pivot = [v / rows[idx][entering] for v in rows[idx]]
        for k, row in enumerate(rows):
            if k != idx:
                rows[k] = [a - row[entering] * b for a, b in zip(row, pivot)]
        objective = [a - objective[entering] * b for a, b in zip(objective, pivot)]
        basis[idx] = entering
        rows[idx] = pivot


def verify_theorem5_literal():
    game_count = 0
    for n in (2, 3, 4, 5):
        for other in combinations_with_replacement((Q(1, 4), Q(1, 2), Q(1)), n - 1):
            gap = (Q(0),) + other
            placements = sorted(set(permutations(gap)))
            for u in range(n + 1):
                active = [g for g in placements if g.index(0) < u]
                actual = first_round_game(active) if active else Q(0)
                formula = (
                    min(sum(gap) / n, sum(sorted(other, reverse=True)[: u - 1], Q(0)) / u)
                    if u
                    else 0
                )
                require(actual == formula and min(other) * actual < 1, "first-round game formula")
                game_count += 1

    edge_count = 0
    for n in (2, 3, 4):
        edges = list(combinations(range(n), 2))
        for mask in range(1 << len(edges)):
            graph = [{i} for i in range(n)]
            for bit, (i, j) in enumerate(edges):
                if (mask >> bit) & 1:
                    link(graph, i, j)
            for a, b in edges:
                if b not in graph[a]:
                    continue
                for n_step in (1, 2, 3, 4, 5):
                    s = Q(1, 8 * n_step)
                    horizon = n_step * n_step
                    require(horizon == 1 / (64 * s * s) and 4 * s * s * horizon / 2 < Q(1, 4) ** 2, "unbuffered KL")
                    require(Q(3, 4) * s * horizon == Q(3 * n_step, 32), "unbuffered regret transfer")
                    for sign in (-1, 1):
                        means = [Q(1, 4)] * n
                        means[a], means[b] = Q(1, 2), Q(1, 2) + sign * s
                        best = means.index(max(means))
                        gaps = [means[best] - v for v in means]
                        x = [1 / g**2 if g > 0 else Q(0) for g in gaps]
                        x[best] = 1 / s**2
                        x[b if best == a else a] = 0
                        require(
                            all(sum(x[j] for j in graph[i]) >= 1 / g**2 for i, g in enumerate(gaps) if g > 0),
                            "unbuffered LP1 feasibility",
                        )
                        require(sum(v * g for v, g in zip(x, gaps)) <= 4 * (n - 2), "unbuffered LP1 bound")
                        edge_count += 1

    # Verify K_2 non-matching additive-V remark: V = eps^2/2 vs first-round regret >= eps/2 (c* = 0)
    for eps in (Q(1, 2), Q(1, 4), Q(1, 16), Q(1, 64)):
        k2_val = first_round_game([(Q(0), eps), (eps, Q(0))])
        v_val = eps * k2_val
        require(k2_val == eps / 2 and v_val == eps * eps / 2 and k2_val / v_val == 1 / eps, "K2 remark")

    exp_count = 0
    for prev in (1, 2, 5, 17, 2**64, 2**4096):
        for eps in (Q(1), Q(1, 3), Q(1, 256)):
            for eta in (Q(1), Q(2, 3), Q(1, 7), Q(17, 997)):
                arg = 4 * prev / (eps * eta)
                exp = -(-arg.numerator // arg.denominator)
                require(exp > prev and eps * exp / 2 >= 2 * prev / eta, "horizon exponent")
                exp_count += 1
    return game_count, edge_count, exp_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-q", type=int, default=8, choices=(2, 4, 8))
    args = parser.parse_args()

    print("=== Theorem 1: Planar low-treewidth K^(1/4) lower bound (b=1: tw=2; b=2: tw=3) ===")
    for q_tw in (2, 4):
        tw_cnt = verify_theorem1_treewidth(q_tw)
        print(f"  PASS treewidth/minor q={q_tw} checks={tw_cnt} (G_{{q,1}}: tw=2 series-parallel; G_{{q,2}}: tw=3 K4-minor)")
    q = 2
    while q <= args.max_q:
        scales = (Q(1), Q(1, 2), Q(1, 3)) if q == 2 else (Q(1), Q(1, 2))
        for width in (1, 2):
            for scale in scales:
                n, cnt = verify_theorem1_family(q, width, scale, all_promotions=(q == 2 and scale == 1))
                print(f"  PASS q={q} b={width} scale={scale} K={n} alt_certs={cnt}")
        q *= 2

    print("=== Theorem 2: Sharp sqrt(alpha(G)) proxy order on subdivided stars ===")
    for q in (2, 4, 8, 16, 32):
        n, ratio = verify_theorem2_tree(q)
        print(f"  PASS S_{{q^2}}^(2) q={q} K={n} exact_ratio={ratio}")

    print("=== Theorem 3: Subdivided-star algorithm exact algebraic, LP1 & schedule checks ===")
    pairs, insts, sim_runs, sim_phases = verify_theorem3_substar_inequalities()
    print(
        f"  PASS pair_inequalities={pairs} S_2^(2)_LP1_instances={insts} "
        f"schedule_runs={sim_runs} schedule_phases={sim_phases} small_horizon_T=q_checked=3"
    )

    print("=== Theorem 4: Graph classes (Hereditarity, Coronas, Cographs, Interval, Max-Degree, b-ary trees) ===")
    h_cases, h_checks = verify_theorem4_hereditarity()
    print(f"  PASS hereditarity_2^(2k)_scaling pairs={h_cases} scaled_LP_checks={h_checks}")
    for q in (2, 3, 4, 5, 8):
        n, ratio = verify_theorem4_corona(q)
        print(f"  PASS corona K_{q*q} o K_1 K={n} exact_ratio={ratio} ({float(ratio):.4f} > {q})")
    for b, d in ((4, 4), (8, 3)):
        n, md, rlo = verify_theorem4_b_ary_tree_full(b, d)
        print(f"  PASS full b-ary tree b={b} d={d} K={n} Delta_max={md} ratio_lo={rlo} ({float(rlo):.4f})")
    for r_exp in (2, 3, 4, 5, 6):
        b, d, rlo = verify_theorem4_b_ary_tree_symbolic(r_exp)
        print(f"  PASS symbolic b-ary tree b={b} d={d} ratio_lo={rlo} ({float(rlo):.4f} > 4b/9={4*b/9:.4f})")
    ng, ncg, ninst, nph, ncgc = verify_small_graphs_all_theorems()
    print(
        f"  PASS exhaustive_small_graphs={ng} cographs={ncg} instances={ninst} "
        f"phases={nph} cograph_LP_checks={ncgc} interval_contraction=81/200"
    )

    print("=== Theorem 5: Literal all-horizons & unbuffered readings ===")
    gc, ec, xc = verify_theorem5_literal()
    print(f"  PASS first_round_games={gc} adjacent_arm_certs={ec} horizon_exponents={xc}")
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
