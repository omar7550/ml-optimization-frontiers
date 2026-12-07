#!/usr/bin/env python3
"""
Exact zero-float independent verifier for the resolution of Problem 6 of
Loizos Michael (COLT 2011, PMLR Vol. 19, pp. 825-827) for parities.

Strictly uses exact `int` and `fractions.Fraction` arithmetic only.
"""

from __future__ import annotations

import ast
import itertools
import json
from fractions import Fraction
from pathlib import Path


# ---------------------------------------------------------------------------
# Check 1: Zero-Float AST Self-Audit
# ---------------------------------------------------------------------------

def check_zero_float_ast() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__).name))
    forbidden_modules = {
        "math",
        "cmath",
        "numpy",
        "scipy",
        "random",
        "decimal",
        "statistics",
        "mpmath",
        "sympy",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(f"Forbidden float/complex literal at line {node.lineno}: {node.value!r}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden_modules:
                    raise AssertionError(f"Forbidden module import at line {node.lineno}: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in forbidden_modules:
                raise AssertionError(f"Forbidden module import at line {node.lineno}: {node.module}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"float", "complex"}:
                raise AssertionError(f"Forbidden call {node.func.id}() at line {node.lineno}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"float", "complex"}:
                raise AssertionError(f"Forbidden attribute call .{node.func.attr}() at line {node.lineno}")
    print("[PASS] Check 1: Zero-float AST self-audit passed (0 float literals, 0 float calls, 0 float libs).")


# ---------------------------------------------------------------------------
# Check 2: JSON Validity & Forbidden Host-Path Scan
# ---------------------------------------------------------------------------

def check_deliverables_and_host_paths() -> None:
    base_dir = Path(__file__).resolve().parent
    proof_path = base_dir / "proof.pdf"
    prior_path = base_dir / "prior-art.json"
    verify_path = base_dir / "verify.py"

    for p in (proof_path, prior_path, verify_path):
        if not p.is_file():
            raise AssertionError(f"Missing deliverable file: {p.name}")

    # Schema and value check on prior-art.json (not independent literature evidence).
    data = json.loads(prior_path.read_text(encoding="latin-1" if str(prior_path).endswith(".pdf") else "utf-8"))
    if data.get("no_exact_duplicate_found_in_searched_sources") is not True:
        raise AssertionError("prior-art.json must set no_exact_duplicate_found_in_searched_sources = true")
    if data.get("open_problem", {}).get("volume") != 19:
        raise AssertionError("prior-art.json open_problem.volume must be 19")

    # Construct forbidden host-path prefixes via concatenation (never as literals).
    forbidden_prefixes = [
        "/" + "Users" + "/",
        "/" + "home" + "/",
        "/" + "root" + "/",
        "/" + "tmp" + "/",
        "C:" + "\\" + "Users" + "\\",
        "file:" + "/" + "/" + "/",
    ]
    for p in (proof_path, prior_path, verify_path):
        content = p.read_text(encoding="latin-1" if str(p).endswith(".pdf") else "utf-8")
        for pref in forbidden_prefixes:
            if pref in content:
                raise AssertionError(f"Forbidden host-path prefix detected in {p.name}")

    print("[PASS] Check 2: prior-art.json valid and zero forbidden host-path prefixes across all 3 files.")


# ---------------------------------------------------------------------------
# Exact F_2 Linear Algebra Primitives (pure int bitmasks)
# ---------------------------------------------------------------------------

def popcount(x: int) -> int:
    return x.bit_count()


def p_full(x: int) -> int:
    return x.bit_count() & 1


def dot_f2(a: int, b: int) -> int:
    return (a & b).bit_count() & 1


def reduce_basis(vecs: list[int]) -> list[int]:
    """Maintain linearly independent descending-pivot basis over F_2."""
    basis: list[int] = []
    for v in vecs:
        cur = v
        for b in basis:
            hb = b.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= b
        if cur != 0:
            basis.append(cur)
            basis.sort(reverse=True)
    return basis


def in_span(v: int, basis: list[int]) -> bool:
    cur = v
    for b in basis:
        hb = b.bit_length() - 1
        if (cur >> hb) & 1:
            cur ^= b
    return cur == 0


def solve_f2(rows: list[int], rhs: list[int], num_vars: int) -> tuple[int, list[int]] | None:
    """Solve M z = rhs over F_2. Returns (particular_sol, nullspace_basis) or None."""
    m = len(rows)
    aug = [(rows[i], rhs[i]) for i in range(m)]
    pivots: dict[int, int] = {}
    r = 0
    for col in range(num_vars):
        piv = None
        for i in range(r, m):
            if (aug[i][0] >> col) & 1:
                piv = i
                break
        if piv is None:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        pr, pb = aug[r]
        for i in range(m):
            if i != r and ((aug[i][0] >> col) & 1):
                aug[i] = (aug[i][0] ^ pr, aug[i][1] ^ pb)
        pivots[col] = r
        r += 1
    for i in range(r, m):
        if aug[i][1] != 0:
            return None
    part = 0
    for col, row_idx in pivots.items():
        if aug[row_idx][1]:
            part |= 1 << col
    free_cols = [c for c in range(num_vars) if c not in pivots]
    null_basis: list[int] = []
    for fc in free_cols:
        vec = 1 << fc
        for col, row_idx in pivots.items():
            if (aug[row_idx][0] >> fc) & 1:
                vec |= 1 << col
        null_basis.append(vec)
    return part, null_basis


def affine_equations(A: tuple[int, list[int]], n: int) -> list[tuple[int, int]]:
    """Return defining parity equations (r_j, c_j) such that x in A iff <r_j, x> = c_j."""
    u0, basis = A
    # Orthogonal complement of D(A): solve <r, b_t> = 0 for all b_t in basis
    sol = solve_f2(basis, [0] * len(basis), n)
    assert sol is not None
    _, null_basis = sol
    return [(r_vec, dot_f2(r_vec, u0)) for r_vec in null_basis]


# ---------------------------------------------------------------------------
# Hypothesis Class H_aff-par: Evaluation & Circuit Representation
# ---------------------------------------------------------------------------

def eval_point(A: tuple[int, list[int]] | None, ell: tuple[int, int], x: int) -> int:
    if A is not None:
        u0, basis = A
        if in_span(x ^ u0, basis):
            w0, w = ell
            return w0 ^ dot_f2(w, x)
    return p_full(x)


def eval_point_circuit(A: tuple[int, list[int]] | None, ell: tuple[int, int], n: int, x: int) -> int:
    """Explicit O(n^2)-gate circuit evaluation from Proposition 1."""
    if A is None:
        ind_A = 0
    else:
        eqs = affine_equations(A, n)
        ind_A = 1
        for r_vec, c_bit in eqs:
            if (1 ^ c_bit ^ dot_f2(r_vec, x)) == 0:
                ind_A = 0
                break
    w0, w = ell
    ell_x = w0 ^ dot_f2(w, x)
    pf_x = p_full(x)
    return pf_x ^ (ind_A & (ell_x ^ pf_x))


def eval_obs_algebraic(
    A: tuple[int, list[int]] | None,
    ell: tuple[int, int],
    n: int,
    fixed_mask: int,
    fixed_vals: int,
) -> tuple[int | None, str, int | None]:
    """
    O(n^3) exact partial-observation evaluator from Lemma 1.
    Returns (prediction_or_None, case_tag, witness_uW_or_x).
    """
    full_mask = (1 << n) - 1
    star_mask = full_mask ^ fixed_mask
    k = popcount(star_mask)
    if k == 0:
        return eval_point(A, ell, fixed_vals), "C1", fixed_vals
    if A is None:
        return None, "ABSTAIN_EMPTY", None
    u0, basis = A
    d = len(basis)
    rows: list[int] = []
    rhs: list[int] = []
    for i in range(n):
        if (fixed_mask >> i) & 1:
            row = 0
            for t in range(d):
                if (basis[t] >> i) & 1:
                    row |= 1 << t
            rows.append(row)
            rhs.append(((u0 ^ fixed_vals) >> i) & 1)
    sol = solve_f2(rows, rhs, d)
    if sol is None:
        return None, "ABSTAIN_DISJOINT", None
    part_z, null_z = sol
    uW = u0
    for t in range(d):
        if (part_z >> t) & 1:
            uW ^= basis[t]
    dW: list[int] = []
    for nz in null_z:
        vec = 0
        for t in range(d):
            if (nz >> t) & 1:
                vec ^= basis[t]
        dW.append(vec)
    s = len(dW)
    w0, w = ell
    if s == k:
        if all(dot_f2(w, dv) == 0 for dv in dW):
            return w0 ^ dot_f2(w, uW), "C2", uW
        return None, "ABSTAIN_C2_NONCONST", None
    if s <= k - 2:
        return None, "ABSTAIN_LOW_DIM", None
    # Now s == k - 1
    if not all(p_full(dv) == 0 for dv in dW):
        return None, "ABSTAIN_WRONG_NORMAL", None
    if not all(dot_f2(w, dv) == 0 for dv in dW):
        return None, "ABSTAIN_C3_NONCONST", None
    val_W = w0 ^ dot_f2(w, uW)
    val_out = p_full(uW) ^ 1
    if val_W != val_out:
        return None, "ABSTAIN_C3_MISMATCH", None
    return val_W, "C3", uW


def eval_obs_bruteforce(
    A: tuple[int, list[int]] | None,
    ell: tuple[int, int],
    n: int,
    fixed_mask: int,
    fixed_vals: int,
) -> int | None:
    star_bits = [i for i in range(n) if not ((fixed_mask >> i) & 1)]
    seen: int | None = None
    for sub in range(1 << len(star_bits)):
        x = fixed_vals
        for idx, b in enumerate(star_bits):
            if (sub >> idx) & 1:
                x |= 1 << b
        val = eval_point(A, ell, x)
        if seen is None:
            seen = val
        elif seen != val:
            return None
    return seen


def update_state(
    known_pts: list[tuple[int, int]],
    A: tuple[int, list[int]] | None,
    n: int,
    x_new: int,
    y_new: int,
) -> tuple[list[tuple[int, int]], tuple[int, list[int]], tuple[int, int]]:
    """Sound update A <- aff(A U {x_new}) and exact F_2 extension of ell."""
    new_pts = known_pts + [(x_new, y_new)]
    if A is None:
        return new_pts, (x_new, []), (y_new, 0)
    u0, basis = A
    new_basis = reduce_basis(basis + [x_new ^ u0])
    if len(new_basis) != len(basis) + 1:
        raise AssertionError("Dimension failed to increase by 1 on update!")
    u0_y = new_pts[0][1]
    rows = [px ^ u0 for px, _ in new_pts[1:]]
    rhs = [py ^ u0_y for _, py in new_pts[1:]]
    sol = solve_f2(rows, rhs, n)
    if sol is None:
        raise AssertionError("Inconsistent linear system during sound update!")
    w_sol, _ = sol
    w0_sol = u0_y ^ dot_f2(w_sol, u0)
    return new_pts, (u0, new_basis), (w0_sol, w_sol)


# ---------------------------------------------------------------------------
# Check 3: Proposition 1 & Lemma 1 Exhaustive Truth-Table Verification
# ---------------------------------------------------------------------------

def check_proposition1_and_lemma1() -> None:
    branch_counts: dict[str, int] = {}
    total_obs_tests = 0
    total_circuit_tests = 0

    for n in (1, 2, 3, 4):
        # Construct affine subspaces covering every dimension d in {-1, 0, ..., n},
        # including non-parity hyperplanes, parity hyperplanes, and full space.
        subspaces: list[tuple[int, list[int]] | None] = [None]
        if n == 1:
            subspaces += [(0, []), (1, []), (0, [1])]
        elif n == 2:
            subspaces += [(0, []), (0, [1]), (0, [3]), (1, [3]), (0, [1, 2])]
        elif n == 3:
            subspaces += [
                (0, []),
                (0, [1]),
                (0, [3]),
                (0, [3, 5]),  # E_{0,1,2}
                (0, [1, 2]),  # non-parity hyperplane
                (1, [3, 5]),  # odd-parity hyperplane
                (0, [1, 2, 4]),
            ]
        else:  # n == 4
            subspaces += [
                (0, []),
                (0, [3]),
                (0, [1, 2]),
                (0, [3, 5]),       # dim 2 in Q_4 (low-dim overlap with *** *)
                (0, [3, 5, 9]),    # E_{0,1,2,3}
                (0, [1, 2, 4]),    # non-parity hyperplane
                (1, [3, 5, 9]),    # odd-parity hyperplane
                (0, [1, 2, 4, 8]),
            ]
        # Test multiple linear functionals ell = (w0, w)
        ell_list = [(0, 0), (1, 0), (0, 1), (0, (1 << n) - 1), (1, (1 << n) - 1)]
        if n >= 3:
            ell_list.append((0, 3))
            ell_list.append((1, 5))

        for A in subspaces:
            for ell in ell_list:
                # Proposition 1: circuit identity on all 2^n inputs
                for x in range(1 << n):
                    v1 = eval_point(A, ell, x)
                    v2 = eval_point_circuit(A, ell, n, x)
                    if v1 != v2:
                        raise AssertionError(f"Circuit mismatch n={n} A={A} ell={ell} x={x}: {v1} != {v2}")
                    total_circuit_tests += 1
                # Lemma 1: exhaustive agreement over all 3^n observations
                for obs_t in itertools.product((0, 1, 2), repeat=n):
                    fm = 0
                    fv = 0
                    for i, c in enumerate(obs_t):
                        if c != 2:
                            fm |= 1 << i
                            if c == 1:
                                fv |= 1 << i
                    pred_alg, tag, _ = eval_obs_algebraic(A, ell, n, fm, fv)
                    pred_bf = eval_obs_bruteforce(A, ell, n, fm, fv)
                    if pred_alg != pred_bf:
                        raise AssertionError(
                            f"Lemma 1 mismatch n={n} A={A} ell={ell} obs={obs_t}: alg={pred_alg} bf={pred_bf}"
                        )
                    branch_counts[tag] = branch_counts.get(tag, 0) + 1
                    total_obs_tests += 1

    required_tags = [
        "C1",
        "C2",
        "C3",
        "ABSTAIN_EMPTY",
        "ABSTAIN_DISJOINT",
        "ABSTAIN_C2_NONCONST",
        "ABSTAIN_LOW_DIM",
        "ABSTAIN_WRONG_NORMAL",
        "ABSTAIN_C3_NONCONST",
        "ABSTAIN_C3_MISMATCH",
    ]
    for tag in required_tags:
        if branch_counts.get(tag, 0) == 0:
            raise AssertionError(f"Branch {tag} was never exercised in Check 3!")

    print(
        f"[PASS] Check 3: Proposition 1 ({total_circuit_tests} point evals) & Lemma 1 "
        f"({total_obs_tests} obs evals across n=1..4) passed; all {len(required_tags)} branches exercised: {branch_counts}"
    )


# ---------------------------------------------------------------------------
# Check 4: Lemma 2 & Theorem 1a Exhaustive Online Mistake Bound & High-k C3
# ---------------------------------------------------------------------------

def run_online_adversary(n: int, a0: int, a: int, obs_order: list[tuple[int, ...]], homogeneous: bool) -> tuple[int, dict[str, int]]:
    if homogeneous:
        assert a0 == 0
        known_pts = [(0, 0)]
        A: tuple[int, list[int]] | None = (0, [])
        ell = (0, 0)
    else:
        known_pts = []
        A = None
        ell = (0, 0)

    mistakes = 0
    tag_hits: dict[str, int] = {"C1": 0, "C3": 0}
    while True:
        conflict = None
        for obs_t in obs_order:
            fm = 0
            fv = 0
            star_bits: list[int] = []
            for i, c in enumerate(obs_t):
                if c != 2:
                    fm |= 1 << i
                    if c == 1:
                        fv |= 1 << i
                else:
                    star_bits.append(i)
            pred, tag, witness = eval_obs_algebraic(A, ell, n, fm, fv)
            if pred is None:
                continue
            for sub in range(1 << len(star_bits)):
                x = fv
                for idx, b in enumerate(star_bits):
                    if (sub >> idx) & 1:
                        x |= 1 << b
                y = a0 ^ dot_f2(a, x)
                if pred != y:
                    conflict = (star_bits, y, tag, witness)
                    break
            if conflict is not None:
                break
        if conflict is None:
            break
        star_bits, y, tag, witness = conflict
        if tag not in ("C1", "C3"):
            raise AssertionError(f"Conflict in forbidden case {tag}!")
        tag_hits[tag] += 1
        mistakes += 1
        assert witness is not None
        if tag == "C1":
            x_new = witness
        else:
            # Lemma 2: EVERY star coordinate i0 in K must give exact label f(uW ^ e_i0) == y
            for sb in star_bits:
                cand = witness ^ (1 << sb)
                if (a0 ^ dot_f2(a, cand)) != y:
                    raise AssertionError(f"Lemma 2 soundness violation at n={n}, sb={sb}!")
            x_new = witness ^ (1 << star_bits[0])
        if (a0 ^ dot_f2(a, x_new)) != y:
            raise AssertionError("Update point has wrong label!")
        known_pts, A, ell = update_state(known_pts, A, n, x_new, y)
        # Verify invariant ell|_A == f|_A on all points of A
        u0, basis = A
        for sub in range(1 << len(basis)):
            x = u0
            for t in range(len(basis)):
                if (sub >> t) & 1:
                    x ^= basis[t]
            if (ell[0] ^ dot_f2(ell[1], x)) != (a0 ^ dot_f2(a, x)):
                raise AssertionError("Invariant ell|_A == f|_A violated!")
    return mistakes, tag_hits


def check_lemma2_and_theorem1a() -> None:
    total_targets = 0
    max_aff_ratio_ok = True
    c1_total = 0
    c3_total = 0

    for n in (1, 2, 3, 4):
        lex_obs = list(itertools.product((0, 1, 2), repeat=n))
        star_first_obs = sorted(lex_obs, key=lambda o: -o.count(2))
        for a0 in (0, 1):
            for a in range(1 << n):
                total_targets += 1
                for order in (lex_obs, star_first_obs):
                    m, hits = run_online_adversary(n, a0, a, order, homogeneous=False)
                    if m > n + 1:
                        max_aff_ratio_ok = False
                        raise AssertionError(f"Affine mistake bound exceeded: {m} > {n + 1}")
                    c1_total += hits["C1"]
                    c3_total += hits["C3"]
                if a0 == 0:
                    m_hom, _ = run_online_adversary(n, 0, a, star_first_obs, homogeneous=True)
                    if m_hom > n:
                        raise AssertionError(f"Homogeneous mistake bound exceeded: {m_hom} > {n}")

    assert max_aff_ratio_ok and c1_total > 0 and c3_total > 0

    # Explicitly exercise forced Case (C3) conflicts for every star count k = 1, 2, 3, 4, 5, 6!
    c3_k_verified: list[int] = []
    for k in (1, 2, 3, 4, 5, 6):
        n = k
        # Target f(x) = 1 ^ p_full(x): equals 1 on even-parity hyperplane E_K, 0 on odd parity.
        a0 = 1
        a = (1 << n) - 1
        # Build A = E_K directly by updating on 0 and e_0 ^ e_j for j = 1..k-1
        known_pts: list[tuple[int, int]] = []
        A: tuple[int, list[int]] | None = None
        ell = (0, 0)
        seed_pts = [0] + [(1 << 0) ^ (1 << j) for j in range(1, k)]
        for pt in seed_pts:
            y_pt = a0 ^ dot_f2(a, pt)
            known_pts, A, ell = update_state(known_pts, A, n, pt, y_pt)
        assert A is not None and len(A[1]) == k - 1
        # Now present all-star observation obs = (*, ..., *) with true example x* = 1 (weight 1, f(x*) = 0)
        pred, tag, uW = eval_obs_algebraic(A, ell, n, fixed_mask=0, fixed_vals=0)
        if pred != 1 or tag != "C3" or uW is None:
            raise AssertionError(f"Expected C3 pred=1 for k={k}, got pred={pred}, tag={tag}")
        y_true = a0 ^ dot_f2(a, 1)
        assert y_true == 0 and pred != y_true
        # Verify EVERY single i0 in {0..k-1} gives x_new not in A and f(x_new) == y_true!
        for i0 in range(k):
            x_cand = uW ^ (1 << i0)
            if in_span(x_cand ^ A[0], A[1]):
                raise AssertionError(f"x_cand unexpectedly in A for k={k}, i0={i0}")
            if (a0 ^ dot_f2(a, x_cand)) != y_true:
                raise AssertionError(f"C3 label mismatch for k={k}, i0={i0}")
        # Perform the update and confirm A becomes all of F_2^k (dim == k) and ell == f!
        known_pts, A2, ell2 = update_state(known_pts, A, n, uW ^ 1, y_true)
        assert len(A2[1]) == k and ell2 == (a0, a)
        c3_k_verified.append(k)

    # Tightness witness: adaptive adversary forcing exactly n+1 mistakes (affine) and n (homogeneous) for n=1..8
    for n in range(1, 9):
        # Affine tightness: present 0, e_0, e_1, ..., e_{n-1} choosing label = 1 ^ pred(x)
        known_pts = []
        A = None
        ell = (0, 0)
        pts = [0] + [1 << i for i in range(n)]
        forced_mistakes = 0
        for pt in pts:
            pred, tag, _ = eval_obs_algebraic(A, ell, n, (1 << n) - 1, pt)
            assert pred is not None and tag == "C1"
            y_adv = pred ^ 1
            forced_mistakes += 1
            known_pts, A, ell = update_state(known_pts, A, n, pt, y_adv)
        assert forced_mistakes == n + 1 and A is not None and len(A[1]) == n
        # Confirm an actual target f in C_PAR realizes all n+1 adversarial labels!
        w0_t, w_t = ell
        for pt, y_pt in known_pts:
            assert (w0_t ^ dot_f2(w_t, pt)) == y_pt

        # Homogeneous tightness: initialize A={0}, present e_0, ..., e_{n-1}
        known_h = [(0, 0)]
        A_h: tuple[int, list[int]] | None = (0, [])
        ell_h = (0, 0)
        forced_h = 0
        for i in range(n):
            pt = 1 << i
            pred, tag, _ = eval_obs_algebraic(A_h, ell_h, n, (1 << n) - 1, pt)
            assert pred is not None and tag == "C1"
            y_adv = pred ^ 1
            forced_h += 1
            known_h, A_h, ell_h = update_state(known_h, A_h, n, pt, y_adv)
        assert forced_h == n and A_h is not None and len(A_h[1]) == n and ell_h[0] == 0

    print(
        f"[PASS] Check 4: Lemma 2 & Theorem 1a passed across all {total_targets} affine parities (n=1..4; "
        f"C1={c1_total}, C3={c3_total}), explicit C3 updates verified for k={c3_k_verified}, "
        f"and exact tightness (n+1 affine, n homogeneous) verified for n=1..8."
    )


# ---------------------------------------------------------------------------
# Check 5: Theorem 1b Exact Rational PAC Failure Bound & Concrete Distribution
# ---------------------------------------------------------------------------

def exact_min_block_size(n: int, eps: Fraction, delta: Fraction) -> int:
    """Smallest integer m >= 1 such that (n + 2) * (1 - eps)^m <= delta (exact Fraction)."""
    one_minus = Fraction(1, 1) - eps
    target = delta / Fraction(n + 2, 1)
    if one_minus == 0:
        return 1
    power = Fraction(1, 1)
    m = 0
    while power > target:
        power *= one_minus
        m += 1
    return max(1, m)


def check_theorem1b_exact_pac() -> None:
    grid_n = (2, 4, 8, 16)
    grid_eps = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 10))
    grid_delta = (Fraction(1, 4), Fraction(1, 10), Fraction(1, 100))

    checked_triples = 0
    for n in grid_n:
        for eps in grid_eps:
            for delta in grid_delta:
                m = exact_min_block_size(n, eps, delta)
                # Exact rational union bound over at most n+2 stages (at most n+1 with error > 0):
                fail_bound_n2 = Fraction(n + 2, 1) * ((Fraction(1, 1) - eps) ** m)
                fail_bound_n1 = Fraction(n + 1, 1) * ((Fraction(1, 1) - eps) ** m)
                if fail_bound_n2 > delta:
                    raise AssertionError(f"Union bound failed for n={n}, eps={eps}, delta={delta}")
                if fail_bound_n1 >= delta:
                    raise AssertionError(f"Strict union bound failed for n={n}, eps={eps}, delta={delta}")
                # Also verify Bernoulli polynomial upper bound m_bern = ceil((n+2)/(eps*delta))
                m_bern = (Fraction(n + 2, 1) / (eps * delta))
                m_bern_int = int(m_bern) + (1 if m_bern.denominator != 1 else 0)
                if Fraction(n + 2, 1) * ((Fraction(1, 1) - eps) ** m_bern_int) > delta:
                    raise AssertionError("Bernoulli rational bound failed!")
                checked_triples += 1

    # Concrete non-uniform masked distribution sense(D; f; mask) on n = 4 with exact Fraction probabilities:
    # Target f(x) = x_0 ^ x_1 ^ 1 (affine parity a0=1, a=3)
    n = 4
    a0, a = 1, 3
    # Distribution over (fixed_mask, fixed_vals, x_true) summing exactly to 1:
    support: list[tuple[int, int, int, Fraction]] = [
        # (fixed_mask, fixed_vals, x_true, prob)
        (0b1111, 0b0000, 0b0000, Fraction(1, 6)),  # unmasked 0000 -> y=1
        (0b1111, 0b0011, 0b0011, Fraction(1, 6)),  # unmasked 0011 -> y=1
        (0b1100, 0b0100, 0b0101, Fraction(1, 3)),  # obs=(*,*,1,0), x*=(1,0,1,0) -> y=0
        (0b0000, 0b0000, 0b1010, Fraction(1, 6)),  # obs=(*,*,*,*), x*=(0,1,0,1) -> y=0
        (0b1010, 0b1000, 0b1101, Fraction(1, 6)),  # obs=(*,0,*,1), x*=(1,0,1,1) -> y=0
    ]
    assert sum(p for _, _, _, p in support) == Fraction(1, 1)
    for fm, fv, xt, _ in support:
        assert (xt & fm) == fv  # confirm obs masks x_true

    # Simulate exact stage-by-stage progression on conflicting support elements and verify exact conflict prob drops to 0
    known_pts: list[tuple[int, int]] = []
    A: tuple[int, list[int]] | None = None
    ell = (0, 0)
    stages = 0
    while True:
        err = Fraction(0, 1)
        first_conflict = None
        for fm, fv, xt, prob in support:
            y = a0 ^ dot_f2(a, xt)
            pred, tag, witness = eval_obs_algebraic(A, ell, n, fm, fv)
            if pred is not None and pred != y:
                err += prob
                if first_conflict is None:
                    star_bits = [i for i in range(n) if not ((fm >> i) & 1)]
                    first_conflict = (star_bits, y, tag, witness)
        if err == 0:
            break
        assert first_conflict is not None
        star_bits, y, tag, witness = first_conflict
        assert tag in ("C1", "C3") and witness is not None
        x_new = witness if tag == "C1" else (witness ^ (1 << star_bits[0]))
        known_pts, A, ell = update_state(known_pts, A, n, x_new, y)
        stages += 1
        assert stages <= n + 1

    print(
        f"[PASS] Check 5: Theorem 1b exact Fraction PAC union bound passed across {checked_triples} (n,eps,delta) "
        f"triples; concrete n=4 masked distribution reached exact conflict rate 0 in {stages} <= {n + 1} stages."
    )


# ---------------------------------------------------------------------------
# Check 6: Theorem 2 Exhaustive Uniqueness & Independent-Complement Check
# ---------------------------------------------------------------------------

def check_theorem2_uniqueness_and_hyperplanes() -> None:
    # Part (a): Exhaustively check all 2^(2^n) boolean functions for n = 1, 2, 3
    for n in (1, 2, 3):
        num_inputs = 1 << n
        abstaining_funcs: list[int] = []
        for tt in range(1 << num_inputs):
            ok = True
            for x in range(num_inputs):
                gx = (tt >> x) & 1
                for i in range(n):
                    gx_flip = (tt >> (x ^ (1 << i))) & 1
                    if gx == gx_flip:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                abstaining_funcs.append(tt)
        if len(abstaining_funcs) != 2:
            raise AssertionError(f"Expected exactly 2 full-abstaining functions for n={n}, got {len(abstaining_funcs)}")
        tt_pf = sum(p_full(x) << x for x in range(num_inputs))
        tt_not_pf = ((1 << num_inputs) - 1) ^ tt_pf
        if set(abstaining_funcs) != {tt_pf, tt_not_pf}:
            raise AssertionError(f"Abstaining functions for n={n} do not match {{p_full, 1^p_full}}!")

    # Part (b): Exhaustively enumerate all nonempty proper affine subspaces W of F_2^k for k = 1, 2, 3, 4
    total_subspaces_checked = 0
    matching_hyperplanes = 0
    for k in (1, 2, 3, 4):
        num_v = 1 << k
        # Enumerate unique affine subspaces W as frozensets of vertices
        seen_W: set[frozenset[int]] = set()
        # Generate all linear subspaces of F_2^k of dim 0..k-1
        lin_subs: set[frozenset[int]] = {frozenset([0])}
        for _ in range(k - 1):
            next_subs = set(lin_subs)
            for S in lin_subs:
                if len(S) == (1 << (k - 1)):
                    continue
                for v in range(num_v):
                    if v not in S:
                        next_subs.add(S | frozenset(s ^ v for s in S))
            lin_subs = next_subs
        for L in lin_subs:
            for u0 in range(num_v):
                seen_W.add(frozenset(u0 ^ s for s in L))

        for W in seen_W:
            assert 0 < len(W) < num_v
            total_subspaces_checked += 1
            comp = [x for x in range(num_v) if x not in W]
            # Check if comp is an independent set in Q_k
            comp_set = set(comp)
            is_indep = True
            for x in comp:
                for i in range(k):
                    if (x ^ (1 << i)) in comp_set:
                        is_indep = False
                        break
                if not is_indep:
                    break
            # Check algebraic condition: |W| == 2^(k-1) and D(W) == E_K (all x ^ u0 have even weight)
            u0 = next(iter(W))
            is_parity_hyperplane = (len(W) == (1 << (k - 1))) and all(p_full(x ^ u0) == 0 for x in W)
            if is_indep != is_parity_hyperplane:
                raise AssertionError(f"Theorem 2(b) mismatch at k={k}, W={sorted(W)}!")
            if is_parity_hyperplane:
                matching_hyperplanes += 1

    # There are exactly 2 parity hyperplanes (even and odd) for each k in {1, 2, 3, 4}, total 8.
    assert matching_hyperplanes == 8
    print(
        f"[PASS] Check 6: Theorem 2(a) verified exhaustively on all 4+16+256 boolean functions (n=1..3); "
        f"Theorem 2(b) verified on all {total_subspaces_checked} nonempty proper affine subspaces (k=1..4, "
        f"exactly {matching_hyperplanes} parity hyperplanes)."
    )


# ---------------------------------------------------------------------------
# Check 7: Theorem 3 Sharp Degree-2 Counterexamples
# ---------------------------------------------------------------------------

def check_theorem3_degree2_barrier() -> None:
    # Counterexample 1: n = 2, k = 2, f(x1, x2) = 1 ^ x1 ^ (x1 & x2), original p_full guard with l|_W = 1
    def f2(x: int) -> int:
        x1 = (x >> 0) & 1
        x2 = (x >> 1) & 1
        return 1 ^ x1 ^ (x1 & x2)

    W2 = [x for x in range(4) if p_full(x) == 0]  # {(0,0), (1,1)}
    C2_minus_W2 = [x for x in range(4) if p_full(x) == 1]  # {(1,0), (0,1)}
    assert all(f2(u) == 1 for u in W2)
    # Original guard p_full equals 1 on C2_minus_W2, so h_{W2, 1} == 1 everywhere on {0,1}^2
    assert all(p_full(x) == 1 for x in C2_minus_W2)
    x_star_2 = 0b01  # (1, 0)
    x_bad_2 = 0b10   # (0, 1) = (0,0) ^ e_2
    assert x_star_2 in C2_minus_W2 and f2(x_star_2) == 0
    assert x_bad_2 in C2_minus_W2 and f2(x_bad_2) == 1

    # Counterexample 2: n = 3, k = 3, f(x1, x2, x3) = 1 ^ x1 ^ (x1 & x2) ^ (x1 & x3), original p_full guard with l|_W = 1
    def f3(x: int) -> int:
        x1 = (x >> 0) & 1
        x2 = (x >> 1) & 1
        x3 = (x >> 2) & 1
        return 1 ^ x1 ^ (x1 & x2) ^ (x1 & x3)

    W3 = [x for x in range(8) if p_full(x) == 0]
    C3_minus_W3 = [x for x in range(8) if p_full(x) == 1]
    assert all(f3(u) == 1 for u in W3)
    assert all(p_full(x) == 1 for x in C3_minus_W3)
    x_star_3 = 0b001  # (1, 0, 0)
    x_bad_3 = 0b010   # (0, 1, 0)
    assert x_star_3 in C3_minus_W3 and f3(x_star_3) == 0
    assert x_bad_3 in C3_minus_W3 and f3(x_bad_3) == 1

    print("[PASS] Check 7: Theorem 3 degree-2 soundness counterexamples (original p_full guard) verified at (n=2,k=2) and (n=3,k=3).")


def main() -> None:
    check_zero_float_ast()
    check_deliverables_and_host_paths()
    check_proposition1_and_lemma1()
    check_lemma2_and_theorem1a()
    check_theorem1b_exact_pac()
    check_theorem2_uniqueness_and_hyperplanes()
    check_theorem3_degree2_barrier()
    print("ALL 7 EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
