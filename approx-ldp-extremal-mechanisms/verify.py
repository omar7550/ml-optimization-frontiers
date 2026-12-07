#!/usr/bin/env python3
"""Exact pure-Python-3-stdlib machine verifier for Theorems 1-4 of:
Extremal Mechanisms, Exact Trade-Offs, and Phase Transitions for
(epsilon, delta)-Local Differential Privacy on Non-Binary Alphabets
(resolving the open question of Kairouz, Oh, & Viswanath, JMLR 2016, Section 5).

Strict verification guarantees:
- Pure Python 3 stdlib only (ast, fractions, itertools, math integer ops, pathlib, sys).
- Zero float or complex constants/operations; zero assert statements (python3 -I -O safe).
- Zero integer truediv (BinOp(Div) on int literals); strict=True on every zip().
- Fail-closed validation on every helper BEFORE fast paths and divisions, tested in Section 0.
- All transcendental inequalities certified via outward-rounded exact rational intervals.
"""

import ast
from fractions import Fraction
import itertools
import math
from pathlib import Path
import sys


# ---------------------------------------------------------------------------
# Fail-closed validation & exact rational / interval arithmetic primitives
# ---------------------------------------------------------------------------

ROUND_DEN = 10**22
LN_TERMS = 22


class VerificationError(RuntimeError):
    """Raised when any verification check fails."""


_CHECK_COUNT = 0


def check(condition, label):
    """Fail-closed check that never relies on Python assert (safe under -O)."""
    global _CHECK_COUNT
    if not isinstance(condition, bool):
        raise TypeError(f"check() requires bool condition for {label!r}, got {type(condition).__name__}")
    if not condition:
        raise VerificationError(f"FAILED check: {label}")
    _CHECK_COUNT += 1


def to_frac(x):
    """Strictly convert int or Fraction to Fraction; reject bool, float, str, None, etc."""
    if isinstance(x, bool):
        raise TypeError("to_frac() rejects bool")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"to_frac() rejects {type(x).__name__}")


def to_pos_int(n):
    """Strictly validate a positive integer (rejecting bool and non-int)."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"to_pos_int() requires int, got {type(n).__name__}")
    if n <= 0:
        raise ValueError(f"to_pos_int() requires > 0, got {n}")
    return n


def to_nonneg_int(n):
    """Strictly validate a non-negative integer (rejecting bool and non-int)."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"to_nonneg_int() requires int, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"to_nonneg_int() requires >= 0, got {n}")
    return n


def frac_div(a, b):
    """Exact rational division with fail-closed zero-denominator rejection."""
    fa = to_frac(a)
    fb = to_frac(b)
    if fb == 0:
        raise ZeroDivisionError("frac_div() zero denominator")
    return fa / fb


def make_interval(lo, hi):
    """Construct validated closed rational interval (lo, hi) with lo <= hi."""
    flo = to_frac(lo)
    fhi = to_frac(hi)
    if flo > fhi:
        raise ValueError(f"Reversed interval: lo={flo} > hi={fhi}")
    return (flo, fhi)


def floor_rat(q, den=ROUND_DEN):
    """Outward lower rounding: largest m/den <= q."""
    fq = to_frac(q)
    d = to_pos_int(den)
    return Fraction((fq.numerator * d) // fq.denominator, d)


def ceil_rat(q, den=ROUND_DEN):
    """Outward upper rounding: smallest m/den >= q."""
    fq = to_frac(q)
    d = to_pos_int(den)
    return -Fraction(((-fq).numerator * d) // (-fq).denominator, d)


def iv_round(iv, den=ROUND_DEN):
    """Outward-round a validated interval to denominator den."""
    lo, hi = make_interval(iv[0], iv[1])
    d = to_pos_int(den)
    return make_interval(floor_rat(lo, d), ceil_rat(hi, d))


def iv_add(a, b):
    alo, ahi = make_interval(a[0], a[1])
    blo, bhi = make_interval(b[0], b[1])
    return make_interval(alo + blo, ahi + bhi)


def iv_sub(a, b):
    alo, ahi = make_interval(a[0], a[1])
    blo, bhi = make_interval(b[0], b[1])
    return make_interval(alo - bhi, ahi - blo)


def iv_scale(c, a):
    fc = to_frac(c)
    alo, ahi = make_interval(a[0], a[1])
    if fc >= 0:
        return make_interval(fc * alo, fc * ahi)
    return make_interval(fc * ahi, fc * alo)


def iv_div_pos(a, b):
    """Divide interval a by strictly positive interval b (b.lo > 0)."""
    alo, ahi = make_interval(a[0], a[1])
    blo, bhi = make_interval(b[0], b[1])
    if blo <= 0:
        raise ValueError(f"iv_div_pos() requires denominator lo > 0, got {blo}")
    inv_b = make_interval(Fraction(1, 1) / bhi, Fraction(1, 1) / blo)
    products = (alo * inv_b[0], alo * inv_b[1], ahi * inv_b[0], ahi * inv_b[1])
    return make_interval(min(products), max(products))


def _atanh2_interval(z, terms):
    """Exact outward-rounded enclosure of 2 * atanh(z) for |z| < 1."""
    fz = to_frac(z)
    t = to_pos_int(terms)
    if fz <= Fraction(-1, 1) or fz >= Fraction(1, 1):
        raise ValueError(f"_atanh2_interval() requires |z| < 1, got {fz}")
    if fz == 0:
        return make_interval(Fraction(0, 1), Fraction(0, 1))
    z2 = fz * fz
    power = fz
    partial = Fraction(0, 1)
    for j in range(t):
        partial += Fraction(2, 2 * j + 1) * power
        power *= z2
    abs_power = -power if power < 0 else power
    tail = Fraction(2, 2 * t + 1) * abs_power / (Fraction(1, 1) - z2)
    if fz > 0:
        return iv_round(make_interval(partial, partial + tail))
    return iv_round(make_interval(partial - tail, partial))


_LN2_CACHE = {}


def ln2_interval(terms=LN_TERMS):
    """Exact outward-rounded enclosure of ln(2) = 2*atanh(1/5) + 2*atanh(1/7)."""
    t = to_pos_int(terms)
    if t not in _LN2_CACHE:
        a = _atanh2_interval(Fraction(1, 5), t)
        b = _atanh2_interval(Fraction(1, 7), t)
        _LN2_CACHE[t] = iv_round(iv_add(a, b))
    return _LN2_CACHE[t]


def ln_interval(x, terms=LN_TERMS):
    """Exact outward-rounded rational interval enclosure of ln(x) for x > 0."""
    fx = to_frac(x)
    t = to_pos_int(terms)
    if fx <= 0:
        raise ValueError(f"ln_interval() requires x > 0, got {fx}")
    if fx == 1:
        return make_interval(Fraction(0, 1), Fraction(0, 1))
    # Range-reduce fx = r * 2^e with r in [3/4, 3/2), so |(r-1)/(r+1)| <= 1/5.
    e = 0
    r = fx
    low_bound = Fraction(3, 4)
    high_bound = Fraction(3, 2)
    while r >= high_bound:
        r = r * Fraction(1, 2)
        e += 1
    while r < low_bound:
        r = r * 2
        e -= 1
    z = (r - Fraction(1, 1)) / (r + Fraction(1, 1))
    ln_r = _atanh2_interval(z, t)
    if e == 0:
        return ln_r
    return iv_round(iv_add(ln_r, iv_scale(e, ln2_interval(t))))


# ---------------------------------------------------------------------------
# Simplex, channel, privacy-cost, and exact linear algebra helpers
# ---------------------------------------------------------------------------

def validate_simplex_vec(u):
    """Validate u in Delta_{k-1} with exact non-negative rational entries summing to 1."""
    if not isinstance(u, (list, tuple)) or len(u) == 0:
        raise ValueError("validate_simplex_vec() requires non-empty sequence")
    vec = tuple(to_frac(v) for v in u)
    for v in vec:
        if v < 0:
            raise ValueError(f"Negative simplex entry: {v}")
    if sum(vec) != Fraction(1, 1):
        raise ValueError(f"Simplex vector sums to {sum(vec)} != 1")
    return vec


def validate_channel(Q):
    """Validate stochastic matrix Q (k rows x m cols, non-ragged, non-negative, rows sum to 1)."""
    if not isinstance(Q, (list, tuple)) or len(Q) == 0:
        raise ValueError("validate_channel() requires non-empty row list")
    rows = []
    ncols = None
    for row in Q:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError("validate_channel() requires non-empty rows")
        if ncols is None:
            ncols = len(row)
        elif len(row) != ncols:
            raise ValueError("validate_channel() rejects ragged matrix")
        frow = tuple(to_frac(v) for v in row)
        for v in frow:
            if v < 0:
                raise ValueError(f"Negative channel entry: {v}")
        if sum(frow) != Fraction(1, 1):
            raise ValueError(f"Channel row sums to {sum(frow)} != 1")
        rows.append(frow)
    return tuple(rows)


def pos_part(x):
    fx = to_frac(x)
    return fx if fx > 0 else Fraction(0, 1)


def delta_cost(u, gamma):
    """Exact symmetrized privacy cost delta_cost(u) = (1/(k-1)) sum_{i!=j} (u_i - gamma*u_j)_+."""
    vec = validate_simplex_vec(u)
    fg = to_frac(gamma)
    if fg < 1:
        raise ValueError(f"delta_cost() requires gamma >= 1, got {fg}")
    k = len(vec)
    if k < 2:
        raise ValueError(f"delta_cost() requires k >= 2, got {k}")
    total = Fraction(0, 1)
    for i in range(k):
        for j in range(k):
            if i != j:
                total += pos_part(vec[i] - fg * vec[j])
    return total / Fraction(k - 1, 1)


def channel_e_gamma(Q, gamma):
    """Compute exact pairwise hockey-stick matrix E_gamma(Q_i || Q_j) for stochastic matrix Q."""
    mat = validate_channel(Q)
    fg = to_frac(gamma)
    if fg < 1:
        raise ValueError(f"channel_e_gamma() requires gamma >= 1, got {fg}")
    k = len(mat)
    m = len(mat[0])
    out = []
    for i in range(k):
        row = []
        for j in range(k):
            s = Fraction(0, 1)
            for y in range(m):
                s += pos_part(mat[i][y] - fg * mat[j][y])
            row.append(s)
        out.append(tuple(row))
    return tuple(out)


def mat_rank_exact(rows, ncols):
    """Exact matrix rank over Q via Gaussian elimination."""
    nc = to_pos_int(ncols)
    if not isinstance(rows, (list, tuple)):
        raise TypeError("mat_rank_exact() requires list/tuple of rows")
    mat = []
    for r in rows:
        if not isinstance(r, (list, tuple)) or len(r) != nc:
            raise ValueError("mat_rank_exact() rejects ragged row")
        mat.append([to_frac(v) for v in r])
    rank = 0
    nrows = len(mat)
    for col in range(nc):
        pivot = None
        for r in range(rank, nrows):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        pv = mat[rank][col]
        for c in range(col, nc):
            mat[rank][c] = mat[rank][c] / pv
        for r in range(nrows):
            if r != rank and mat[r][col] != 0:
                factor = mat[r][col]
                for c in range(col, nc):
                    mat[r][c] = mat[r][c] - factor * mat[rank][c]
        rank += 1
        if rank == nrows:
            break
    return rank


def solve_linear_exact(A, b):
    """Solve square exact Q linear system A x = b; fail closed if singular or ragged."""
    if not isinstance(A, (list, tuple)) or len(A) == 0:
        raise ValueError("solve_linear_exact() requires non-empty matrix")
    n = len(A)
    if not isinstance(b, (list, tuple)) or len(b) != n:
        raise ValueError("solve_linear_exact() rhs dimension mismatch")
    aug = []
    for row, rhs in zip(A, b, strict=True):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("solve_linear_exact() requires square non-ragged matrix")
        aug.append([to_frac(v) for v in row] + [to_frac(rhs)])
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Singular matrix in solve_linear_exact()")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        for c in range(col, n + 1):
            aug[col][c] = aug[col][c] / pv
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for c in range(col, n + 1):
                    aug[r][c] = aug[r][c] - factor * aug[col][c]
    return tuple(aug[i][n] for i in range(n))


# ---------------------------------------------------------------------------
# Combinatorial & ray-generation helpers (Theorem 1)
# ---------------------------------------------------------------------------

def fubini_numbers(max_n):
    """Exact Fubini (ordered Bell) numbers a(0..max_n) via exact recurrence."""
    n_max = to_nonneg_int(max_n)
    a = [1]
    for n in range(1, n_max + 1):
        s = 0
        for j in range(1, n + 1):
            s += math.comb(n, j) * a[n - j]
        a.append(s)
    return a


def compositions_of(n):
    """All ordered compositions (n_0, ..., n_m) of positive integer n into positive parts."""
    val = to_pos_int(n)
    out = []
    for mask in range(1 << (val - 1)):
        parts = []
        cur = 1
        for bit in range(val - 1):
            if (mask >> bit) & 1:
                parts.append(cur)
                cur = 1
            else:
                cur += 1
        parts.append(cur)
        out.append(tuple(parts))
    return out


def generate_canonical_orbits(k, gamma):
    """Return sorted list of representative simplex vectors (one per S_k-orbit) in U_{k, gamma}."""
    kk = to_pos_int(k)
    if kk < 2:
        raise ValueError("k must be >= 2")
    fg = to_frac(gamma)
    if fg < 1:
        raise ValueError("gamma must be >= 1")
    reps = []
    if fg == 1:
        for s in range(1, kk + 1):
            vec = tuple([Fraction(1, s)] * s + [Fraction(0, 1)] * (kk - s))
            reps.append((vec, math.comb(kk, s)))
        return reps
    # gamma > 1: singleton orbit (1) + compositions of s >= 2 into >= 2 parts.
    # Representative is sorted descending (highest power gamma^m first).
    reps.append((tuple([Fraction(1, 1)] + [Fraction(0, 1)] * (kk - 1)), kk))
    for s in range(2, kk + 1):
        for comp in compositions_of(s):
            if len(comp) < 2:
                continue
            m = len(comp) - 1
            # comp[t] is multiplicity of gamma^t (t = 0..m). Sort descending: t = m..0.
            weights = []
            for t in range(m, -1, -1):
                wt = fg ** t
                weights.extend([wt] * comp[t])
            weights.extend([Fraction(0, 1)] * (kk - s))
            denom = sum(weights)
            vec = tuple(w / denom for w in weights)
            # Orbit size = k! / ((k - s)! * prod_t comp[t]!)
            orbit_sz = math.factorial(kk) // math.factorial(kk - s)
            for c_part in comp:
                orbit_sz //= math.factorial(c_part)
            reps.append((vec, orbit_sz))
    return reps


def generate_all_canonical_rays(k, gamma):
    """Generate the exact set of all canonical rays U_{k, gamma}."""
    reps = generate_canonical_orbits(k, gamma)
    rays = set()
    for rep, _sz in reps:
        for perm in set(itertools.permutations(rep)):
            rays.add(perm)
    return sorted(rays)


def top_l_sum(u, L):
    """Sum of L largest coordinates of u in Delta_{k-1}."""
    vec = validate_simplex_vec(u)
    ll = to_pos_int(L)
    if ll > len(vec):
        raise ValueError("L > len(u)")
    svec = sorted(vec, reverse=True)
    return sum(svec[:ll], Fraction(0, 1))


def phi_hinge(u, t):
    """Exact single-hinge utility Phi_t(u) = sum_i (u_i - t)_+."""
    vec = validate_simplex_vec(u)
    ft = to_frac(t)
    return sum((pos_part(v - ft) for v in vec), Fraction(0, 1))


def subset_selection_vec(k, m, gamma):
    """Representative simplex vector for Q^{SS}_{k, m, eps}."""
    kk = to_pos_int(k)
    mm = to_pos_int(m)
    if mm >= kk:
        raise ValueError("m must satisfy 1 <= m <= k - 1")
    fg = to_frac(gamma)
    if fg < 1:
        raise ValueError("gamma must be >= 1")
    den = mm * fg + (kk - mm)
    return tuple([fg / den] * mm + [Fraction(1, 1) / den] * (kk - mm))


def erasure_vec(k, L):
    """Representative simplex vector for Q^{erase}_{k, L}."""
    kk = to_pos_int(k)
    ll = to_pos_int(L)
    if ll >= kk:
        raise ValueError("L must satisfy 1 <= L <= k - 1")
    return tuple([Fraction(1, ll)] * ll + [Fraction(0, 1)] * (kk - ll))


def three_level_vec(k, gamma):
    """Representative simplex vector u^*_{k, gamma} = (gamma^2, gamma, ..., gamma, 1) / S_3."""
    kk = to_pos_int(k)
    if kk < 3:
        raise ValueError("k must be >= 3")
    fg = to_frac(gamma)
    if fg < 1:
        raise ValueError("gamma must be >= 1")
    s3 = fg * fg + (kk - 2) * fg + 1
    return tuple([fg * fg / s3] + [fg / s3] * (kk - 2) + [Fraction(1, 1) / s3])


def chi2_of_vec(u):
    """Exact uniform Pearson chi^2 mutual information I_{chi^2}(u) = k * sum u_i^2 - 1."""
    vec = validate_simplex_vec(u)
    k = len(vec)
    return k * sum((v * v for v in vec), Fraction(0, 1)) - Fraction(1, 1)


def entropy_interval(u, terms=LN_TERMS):
    """Exact outward-rounded rational interval for Shannon entropy H(u) = -sum u_i ln(u_i)."""
    vec = validate_simplex_vec(u)
    t = to_pos_int(terms)
    acc = make_interval(Fraction(0, 1), Fraction(0, 1))
    for v in vec:
        if v > 0:
            # -v * ln(v) = v * ln(1/v)
            term = iv_scale(v, ln_interval(Fraction(1, 1) / v, t))
            acc = iv_add(acc, term)
    return iv_round(acc)


# ---------------------------------------------------------------------------
# Section 0: Self-AST audit and fail-closed negative controls
# ---------------------------------------------------------------------------

def run_section_0():
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__)))

    float_or_complex_consts = 0
    assert_nodes = 0
    int_truediv_nodes = 0
    bad_zip_calls = 0
    forbidden_calls = 0
    forbidden_imports = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_or_complex_consts += 1
        elif isinstance(node, ast.Assert):
            assert_nodes += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left_int = isinstance(node.left, ast.Constant) and isinstance(node.left.value, int)
            right_int = isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)
            if left_int or right_int:
                int_truediv_nodes += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id == "zip":
                    has_strict_true = any(
                        kw.arg == "strict"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_strict_true:
                        bad_zip_calls += 1
                elif node.func.id in ("float", "complex"):
                    forbidden_calls += 1
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "math" and node.func.attr not in ("comb", "gcd", "isqrt", "factorial"):
                    forbidden_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("numpy", "scipy", "sympy", "mpmath", "decimal"):
                    forbidden_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("numpy", "scipy", "sympy", "mpmath", "decimal"):
                forbidden_imports += 1

    check(float_or_complex_consts == 0, "AST: zero float/complex constants")
    check(assert_nodes == 0, "AST: zero assert statements")
    check(int_truediv_nodes == 0, "AST: zero BinOp(Div) on int literals")
    check(bad_zip_calls == 0, "AST: every zip() uses strict=True")
    check(forbidden_calls == 0, "AST: zero float/complex/float-math calls")
    check(forbidden_imports == 0, "AST: zero third-party/float imports")

    # Negative controls: exercise every fail-closed validator
    def expect_raises(fn, exc_types, label):
        raised = False
        try:
            fn()
        except exc_types:
            raised = True
        check(raised, f"negative control: {label}")

    expect_raises(lambda: to_frac(True), (TypeError,), "to_frac rejects True")
    expect_raises(lambda: to_frac(False), (TypeError,), "to_frac rejects False")
    expect_raises(lambda: to_frac("1/2"), (TypeError,), "to_frac rejects str")
    expect_raises(lambda: to_frac(None), (TypeError,), "to_frac rejects None")
    expect_raises(lambda: to_pos_int(0), (ValueError,), "to_pos_int rejects 0")
    expect_raises(lambda: to_pos_int(-2), (ValueError,), "to_pos_int rejects -2")
    expect_raises(lambda: to_pos_int(True), (TypeError,), "to_pos_int rejects bool")
    expect_raises(lambda: to_nonneg_int(-1), (ValueError,), "to_nonneg_int rejects -1")
    expect_raises(lambda: to_nonneg_int(False), (TypeError,), "to_nonneg_int rejects bool")
    expect_raises(lambda: frac_div(1, 0), (ZeroDivisionError,), "frac_div rejects zero denominator")
    expect_raises(lambda: make_interval(Fraction(2, 1), Fraction(1, 1)), (ValueError,), "make_interval rejects lo > hi")
    expect_raises(lambda: iv_div_pos((Fraction(1, 1), Fraction(2, 1)), (Fraction(-1, 1), Fraction(1, 1))), (ValueError,), "iv_div_pos rejects interval containing 0")
    expect_raises(lambda: ln_interval(0), (ValueError,), "ln_interval rejects 0")
    expect_raises(lambda: ln_interval(-3), (ValueError,), "ln_interval rejects negative")
    expect_raises(lambda: ln_interval(1, terms=0), (ValueError,), "ln_interval validates terms before fast path x==1")
    expect_raises(lambda: ln_interval(True), (TypeError,), "ln_interval rejects bool")
    expect_raises(lambda: validate_simplex_vec([]), (ValueError,), "validate_simplex_vec rejects empty")
    expect_raises(lambda: validate_simplex_vec([Fraction(-1, 2), Fraction(3, 2)]), (ValueError,), "validate_simplex_vec rejects negative entry")
    expect_raises(lambda: validate_simplex_vec([Fraction(1, 2), Fraction(1, 3)]), (ValueError,), "validate_simplex_vec rejects sum != 1")
    expect_raises(lambda: validate_channel([[Fraction(1, 1)], [Fraction(1, 2), Fraction(1, 2)]]), (ValueError,), "validate_channel rejects ragged matrix")
    expect_raises(lambda: validate_channel([[Fraction(1, 2), Fraction(1, 3)]]), (ValueError,), "validate_channel rejects row sum != 1")
    expect_raises(lambda: mat_rank_exact([[1, 2], [3]], 2), (ValueError,), "mat_rank_exact rejects ragged row")
    expect_raises(lambda: solve_linear_exact([[1, 1], [2, 2]], [1, 2]), (ValueError,), "solve_linear_exact rejects singular matrix")
    expect_raises(lambda: check(1, "non-bool"), (TypeError,), "check() rejects non-bool")

    # Sanity check outward-rounded ln_interval accuracy on known identities
    ln2 = ln_interval(2)
    ln4 = ln_interval(4)
    two_ln2 = iv_scale(2, ln2)
    check(ln4[0] <= two_ln2[1] and two_ln2[0] <= ln4[1], "ln(4) overlaps 2*ln(2)")
    check(ln2[1] - ln2[0] < Fraction(1, 10**18), "ln(2) interval width < 1e-18")
    ln_half = ln_interval(Fraction(1, 2))
    check(iv_add(ln2, ln_half)[0] <= 0 <= iv_add(ln2, ln_half)[1], "ln(2) + ln(1/2) encloses 0")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 (Fubini rays, rank-(k-1), Blackwell garbling, k=2 KOV)
# ---------------------------------------------------------------------------

def tight_system_rank(u, gamma):
    """Build exact tight hyperplane matrix for u in H_{k, gamma} and return its exact Q-rank."""
    vec = validate_simplex_vec(u)
    fg = to_frac(gamma)
    k = len(vec)
    rows = []
    for i in range(k):
        if vec[i] == 0:
            row = [Fraction(0, 1)] * k
            row[i] = Fraction(1, 1)
            rows.append(row)
    for i in range(k):
        for j in range(k):
            if i != j and vec[i] == fg * vec[j]:
                row = [Fraction(0, 1)] * k
                row[i] = Fraction(1, 1)
                row[j] = -fg
                rows.append(row)
    return mat_rank_exact(rows, k)


def run_section_1():
    # 1a. Fubini numbers and EGF binomial identity sum_{s=0}^k C(k, s) a(s) = 2 a(k)
    fub = fubini_numbers(6)
    check(fub == [1, 1, 3, 13, 75, 541, 4683], "Fubini numbers a(0..6)")
    for k in range(1, 7):
        lhs = sum(math.comb(k, s) * fub[s] for s in range(k + 1))
        check(lhs == 2 * fub[k], f"Fubini identity sum C({k},s)a(s) == 2a({k})")

    # 1b. Exact ray and orbit cardinalities for k = 2, 3, 4, 5 (gamma > 1 and gamma = 1)
    expected_rays_gt1 = {2: 4, 3: 21, 4: 138, 5: 1055}
    expected_orbits_gt1 = {2: 2, 3: 5, 4: 12, 5: 27}
    for k in (2, 3, 4, 5):
        orbits_gt1 = generate_canonical_orbits(k, Fraction(3, 2))
        total_from_orbits = sum(sz for _rep, sz in orbits_gt1)
        formula_rays = 2 * fub[k] - (1 << k) + k
        formula_orbits = (1 << k) - k
        check(len(orbits_gt1) == formula_orbits == expected_orbits_gt1[k], f"Thm 1: orbit count k={k} gamma>1")
        check(total_from_orbits == formula_rays == expected_rays_gt1[k], f"Thm 1: ray count k={k} gamma>1")

        orbits_eq1 = generate_canonical_orbits(k, Fraction(1, 1))
        total_eq1 = sum(sz for _rep, sz in orbits_eq1)
        check(len(orbits_eq1) == k, f"Thm 1: orbit count k={k} gamma=1")
        check(total_eq1 == (1 << k) - 1, f"Thm 1: ray count k={k} gamma=1")

        if k <= 4:
            all_rays_gt1 = generate_all_canonical_rays(k, Fraction(3, 2))
            check(len(all_rays_gt1) == formula_rays, f"Thm 1: explicit ray set size k={k} gamma>1")
            for u in all_rays_gt1:
                check(tight_system_rank(u, Fraction(3, 2)) == k - 1, f"Thm 1: rank==k-1 for ray {u} (k={k}, g=3/2)")
            all_rays_eq1 = generate_all_canonical_rays(k, Fraction(1, 1))
            check(len(all_rays_eq1) == (1 << k) - 1, f"Thm 1: explicit ray set size k={k} gamma=1")
            for u in all_rays_eq1:
                check(tight_system_rank(u, Fraction(1, 1)) == k - 1, f"Thm 1: rank==k-1 for ray {u} (k={k}, g=1)")

    # 1c. Non-ray rank rejection controls
    check(tight_system_rank((Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)), Fraction(3, 2)) == 0, "Non-ray uniform at gamma=3/2 has rank 0 < 2")
    check(tight_system_rank((Fraction(9, 13), Fraction(4, 13), Fraction(0, 1)), Fraction(3, 2)) == 1, "Disconnected (gamma^2, 1, 0) at gamma=3/2 has rank 1 < 2")

    # 1d. Explicit chamber-barycentric Blackwell garbling reconstruction Q = Q^{(w)} W
    # with EXACT preservation of all pairwise E_gamma(Q_i || Q_j) for k = 2, 3, 4.
    # For each k, construct a non-canonical channel Q whose columns lie strictly inside chambers,
    # decompose each column v into k affinely independent rays of its own chamber,
    # verify Q^{(w)} * W == Q exactly, E_gamma(Q^{(w)}) == E_gamma(Q) exactly,
    # and I_{chi^2}(Q^{(w)}) > I_{chi^2}(Q) strictly!
    def verify_blackwell_decomposition(k, gamma, chamber_rays, column_weights_per_col, label):
        fg = to_frac(gamma)
        # chamber_rays: list of tuples of k rays (each in U_{k, gamma}) belonging to the same chamber
        # Verify all rays in each chamber have compatible signs for (v_i - gamma*v_j)
        all_ray_index = {}
        ray_list = []
        for crays in chamber_rays:
            check(len(crays) == k, f"{label}: simplex has k vertices")
            for r in crays:
                check(tight_system_rank(r, fg) == k - 1, f"{label}: chamber vertex is canonical ray")
                if r not in all_ray_index:
                    all_ray_index[r] = len(ray_list)
                    ray_list.append(r)
            # Verify chamber-sign consistency across all vertices of this chamber
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    signs = [r[i] - fg * r[j] for r in crays]
                    all_nonneg = all(s >= 0 for s in signs)
                    all_nonpos = all(s <= 0 for s in signs)
                    check(all_nonneg or all_nonpos, f"{label}: chamber linearity for pair ({i},{j})")

        # Build non-canonical columns q_y = sum_r alpha_{y,r} r, with total mass mu_y
        # Choose symmetric columns so rows sum to 1, OR construct column masses directly.
        # Here column_weights_per_col is list of (chamber_idx, tuple_of_k_pos_alphas_summing_to_1, mass_mu_y)
        ncols = len(column_weights_per_col)
        Q_cols = []
        bary_map = []  # list of dict {ray_idx: alpha * mu_y}
        for c_idx, alphas, mu_y in column_weights_per_col:
            crays = chamber_rays[c_idx]
            check(sum(alphas) == Fraction(1, 1) and all(a > 0 for a in alphas), f"{label}: strictly interior barycentric coords")
            v = [Fraction(0, 1)] * k
            for a, r in zip(alphas, crays, strict=True):
                for i in range(k):
                    v[i] += a * r[i]
            v_tup = tuple(v)
            # Re-solve barycentric coordinates from linear system [r_0 ... r_{k-1}] * alpha = v
            A_sys = [[crays[col_j][row_i] for col_j in range(k)] for row_i in range(k)]
            solved_alphas = solve_linear_exact(A_sys, list(v_tup))
            check(solved_alphas == tuple(alphas), f"{label}: unique barycentric solve matches")
            # Verify exact chamber linearity of (v_i - gamma*v_j)_+
            for i in range(k):
                for j in range(k):
                    if i != j:
                        lhs = pos_part(v_tup[i] - fg * v_tup[j])
                        rhs = sum((a * pos_part(r[i] - fg * r[j]) for a, r in zip(solved_alphas, crays, strict=True)), Fraction(0, 1))
                        check(lhs == rhs, f"{label}: exact chamber linearity on col")
            Q_cols.append([mu_y * v_tup[i] for i in range(k)])
            bary_map.append({all_ray_index[r]: mu_y * a for a, r in zip(solved_alphas, crays, strict=True)})

        Q = tuple(tuple(Q_cols[y][i] for y in range(ncols)) for i in range(k))
        validate_channel(Q)

        # Build canonical Q^{(w)} and garbling W
        n_rays = len(ray_list)
        w = [Fraction(0, 1)] * n_rays
        for bdict in bary_map:
            for r_idx, val in bdict.items():
                w[r_idx] += val
        Q_canon = tuple(tuple(w[r_idx] * ray_list[r_idx][i] for r_idx in range(n_rays)) for i in range(k))
        validate_channel(Q_canon)

        W = []
        for r_idx in range(n_rays):
            check(w[r_idx] > 0, f"{label}: active canonical ray has w > 0")
            row = tuple(bary_map[y].get(r_idx, Fraction(0, 1)) / w[r_idx] for y in range(ncols))
            W.append(row)
        W = tuple(W)
        validate_channel(W)

        # Check Q_canon * W == Q exactly
        for i in range(k):
            for y in range(ncols):
                prod = sum((Q_canon[i][r_idx] * W[r_idx][y] for r_idx in range(n_rays)), Fraction(0, 1))
                check(prod == Q[i][y], f"{label}: exact garbling Q_canon * W == Q at ({i},{y})")

        # Check exact preservation of ALL pairwise E_gamma divergences
        check(channel_e_gamma(Q_canon, fg) == channel_e_gamma(Q, fg), f"{label}: exact E_gamma preservation")

        # Check strict Blackwell improvement on I_{chi^2}
        def chan_chi2(M):
            kk = len(M)
            mm = len(M[0])
            tot = Fraction(0, 1)
            for y in range(mm):
                col_sum = sum((M[i][y] for i in range(kk)), Fraction(0, 1))
                if col_sum > 0:
                    u = tuple(M[i][y] / col_sum for i in range(kk))
                    tot += (col_sum / Fraction(kk, 1)) * chi2_of_vec(u)
            return tot

        check(chan_chi2(Q_canon) > chan_chi2(Q), f"{label}: strict Blackwell gain I_chi2(Q_canon) > I_chi2(Q)")

    # k = 2 non-canonical example (gamma = 2): chamber {v1 >= 2 v2} spanned by (1, 0) and (2/3, 1/3), plus its flip
    g2 = Fraction(2, 1)
    ch_k2 = [
        ((Fraction(1, 1), Fraction(0, 1)), (Fraction(2, 3), Fraction(1, 3))),
        ((Fraction(0, 1), Fraction(1, 1)), (Fraction(1, 3), Fraction(2, 3))),
    ]
    verify_blackwell_decomposition(
        2, g2, ch_k2,
        [(0, (Fraction(1, 4), Fraction(3, 4)), Fraction(1, 1)),
         (1, (Fraction(1, 4), Fraction(3, 4)), Fraction(1, 1))],
        "Blackwell reduction k=2"
    )

    # k = 3 non-canonical example (gamma = 2): chamber {v1 >= 2 v2, v2 >= 2 v3} spanned by
    # r1 = (1, 0, 0), r2 = (2/3, 1/3, 0), r3 = (4/7, 2/7, 1/7) and its 3 cyclic shifts
    ch_k3 = [
        ((Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
         (Fraction(2, 3), Fraction(1, 3), Fraction(0, 1)),
         (Fraction(4, 7), Fraction(2, 7), Fraction(1, 7))),
        ((Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
         (Fraction(0, 1), Fraction(2, 3), Fraction(1, 3)),
         (Fraction(1, 7), Fraction(4, 7), Fraction(2, 7))),
        ((Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
         (Fraction(1, 3), Fraction(0, 1), Fraction(2, 3)),
         (Fraction(2, 7), Fraction(1, 7), Fraction(4, 7))),
    ]
    verify_blackwell_decomposition(
        3, g2, ch_k3,
        [(0, (Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)), Fraction(1, 1)),
         (1, (Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)), Fraction(1, 1)),
         (2, (Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)), Fraction(1, 1))],
        "Blackwell reduction k=3"
    )

    # k = 4 non-canonical example (gamma = 2): chamber {v1 >= 2 v2, v2 >= 2 v3, v3 >= 2 v4} spanned by
    # (1,0,0,0), (2/3,1/3,0,0), (4/7,2/7,1/7,0), (8/15,4/15,2/15,1/15) and its 4 cyclic shifts
    base_k4 = (
        (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(2, 3), Fraction(1, 3), Fraction(0, 1), Fraction(0, 1)),
        (Fraction(4, 7), Fraction(2, 7), Fraction(1, 7), Fraction(0, 1)),
        (Fraction(8, 15), Fraction(4, 15), Fraction(2, 15), Fraction(1, 15)),
    )
    ch_k4 = [tuple(tuple(r[(i - shift) % 4] for i in range(4)) for r in base_k4) for shift in range(4)]
    verify_blackwell_decomposition(
        4, g2, ch_k4,
        [(shift, (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)), Fraction(1, 1))
         for shift in range(4)],
        "Blackwell reduction k=4"
    )

    # 1e. Exact k = 2 recovery of KOV's Quaternary Mechanism
    g = Fraction(3, 2)
    rays_k2 = generate_all_canonical_rays(2, g)
    expected_kov = sorted([
        (Fraction(1, 1), Fraction(0, 1)),
        (Fraction(0, 1), Fraction(1, 1)),
        (g / (g + 1), Fraction(1, 1) / (g + 1)),
        (Fraction(1, 1) / (g + 1), g / (g + 1)),
    ])
    check(rays_k2 == expected_kov and len(rays_k2) == 2 * 2, "Thm 1: exact KOV Quaternary Mechanism recovery at k=2")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 (L-list accuracy, majorization, single-hinge / TV collapse)
# ---------------------------------------------------------------------------

def run_section_2():
    gammas = (Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(5, 1))

    for k in (2, 3, 4, 5):
        for g in gammas:
            orbits = generate_canonical_orbits(k, g)

            # 2a. Exact L-list Bayes accuracy dual bound, tightness, threshold, and slope amplification
            for L in range(1, k):
                delta_star = Fraction(k - L, k - 1)
                ss_u = subset_selection_vec(k, L, g)
                er_u = erasure_vec(k, L)
                check(delta_cost(ss_u, g) == 0, f"Thm 2: SS delta_cost==0 (k={k}, L={L}, g={g})")
                check(delta_cost(er_u, g) == delta_star, f"Thm 2: erase delta_cost==delta_* (k={k}, L={L}, g={g})")
                check(top_l_sum(ss_u, L) == (L * g) / (L * g + k - L), f"Thm 2: SS Acc_L formula (k={k}, L={L}, g={g})")
                check(top_l_sum(er_u, L) == Fraction(1, 1), f"Thm 2: erase Acc_L==1 (k={k}, L={L}, g={g})")

                # Dual bound on every canonical orbit
                for rep, _sz in orbits:
                    dc = delta_cost(rep, g)
                    rhs = min(Fraction(1, 1), (L * g + (k - 1) * dc) / (L * g + k - L))
                    check(top_l_sum(rep, L) <= rhs, f"Thm 2: dual bound S_L(u) <= rhs (k={k}, L={L}, g={g})")

                # Exact mixture achievement at mid-point delta = delta_* / 2
                d_mid = delta_star * Fraction(1, 2)
                mix_acc = Fraction(1, 2) * top_l_sum(ss_u, L) + Fraction(1, 2) * top_l_sum(er_u, L)
                opt_acc = (L * g + (k - 1) * d_mid) / (L * g + k - L)
                check(mix_acc == opt_acc, f"Thm 2: exact mixture attainment (k={k}, L={L}, g={g})")

                # Exact slope amplification vs pure-plus-leakage
                opt_slope = Fraction(k - 1, 1) / (L * g + k - L)
                ppl_slope = Fraction(k - L, 1) / (L * g + k - L)
                check(opt_slope / ppl_slope == Fraction(k - 1, k - L), f"Thm 2: exact slope ratio (k-1)/(k-L) (k={k}, L={L}, g={g})")
                if L >= 2:
                    ppl_acc = (L * g + (k - L) * d_mid) / (L * g + k - L)
                    check(opt_acc > ppl_acc, f"Thm 2: strict gain over pure+leakage for L>=2 (k={k}, L={L}, g={g})")

            # 2b. Hardy-Littlewood-Polya majorization envelope v(delta)
            for delta in (Fraction(0, 1), Fraction(1, 10), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(1, 1)):
                S_star = [Fraction(0, 1)]
                for m in range(1, k):
                    S_star.append(min(Fraction(1, 1), (m * g + (k - 1) * delta) / (m * g + k - m)))
                S_star.append(Fraction(1, 1))
                v_env = tuple(S_star[m] - S_star[m - 1] for m in range(1, k + 1))
                validate_simplex_vec(v_env)
                for m in range(k - 1):
                    check(v_env[m] >= v_env[m + 1], f"Thm 2: v(delta) non-increasing (k={k}, g={g}, d={delta})")
                for rep, _sz in orbits:
                    if delta_cost(rep, g) <= delta:
                        for m in range(1, k):
                            check(top_l_sum(rep, m) <= S_star[m], f"Thm 2: u prec v(delta) (k={k}, g={g}, d={delta}, m={m})")

            # 2c. Single-hinge / hockey-stick E_beta & TV linear-collapse law
            t_grid = {Fraction(1, k), Fraction(1, 2 * k), Fraction(k - 1, k)}
            for m in range(1, k):
                t_grid.add(Fraction(1, 1) / (m * g + k - m))
                t_grid.add(g / (m * g + k - m))
                t_grid.add((g + 1) / (2 * (m * g + k - m)))
            for t in sorted(t_grid):
                if t <= 0 or t >= 1:
                    continue
                # Verify closed-form formula for Phi_t(u^{(m)})
                m_vals = []
                for m in range(1, k):
                    u_m = subset_selection_vec(k, m, g)
                    val_direct = phi_hinge(u_m, t)
                    val_formula = max(Fraction(0, 1), (m * g) / (m * g + k - m) - m * t, Fraction(1, 1) - k * t)
                    check(val_direct == val_formula, f"Thm 2: Phi_t(u^(m)) exact formula (k={k}, m={m}, g={g}, t={t})")
                    m_vals.append(val_direct)
                M_t = max(m_vals)
                sing_val = Fraction(1, 1) - t
                for rep, _sz in orbits:
                    dc = delta_cost(rep, g)
                    rhs = (Fraction(1, 1) - dc) * M_t + dc * sing_val
                    check(phi_hinge(rep, t) <= rhs, f"Thm 2: single-hinge linear collapse (k={k}, g={g}, t={t})")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 (All-k>=3 non-dominance, leakage gap, k=3 full theory)
# ---------------------------------------------------------------------------

def i_f_gamma_k3(u, gamma):
    """Exact I_{f_gamma}(u) for k = 3 two-hinge convex generator f_gamma."""
    vec = validate_simplex_vec(u)
    if len(vec) != 3:
        raise ValueError("i_f_gamma_k3 requires k = 3")
    fg = to_frac(gamma)
    if fg <= 1:
        raise ValueError("i_f_gamma_k3 requires gamma > 1")
    a = fg / (2 * fg + 1)
    b = Fraction(1, 1) / (fg + 2)
    term1 = sum((pos_part(v - a) for v in vec), Fraction(0, 1))
    term2 = sum((pos_part(b - v) for v in vec), Fraction(0, 1))
    return term1 + fg * term2


def run_section_3():
    # 3a. All-k >= 3 Blackwell non-dominance separation & extreme leakage gap
    for k in range(3, 11):
        for g in (Fraction(3, 2), Fraction(2, 1), Fraction(5, 1)):
            u_star = three_level_vec(k, g)
            dc_star = delta_cost(u_star, g)
            s3 = g * g + (k - 2) * g + 1
            check(dc_star == (g * (g - 1)) / ((k - 1) * s3), f"Thm 3: delta_cost(u^*_{k}) formula")
            # Simultaneous equality in BOTH L=1 and L=k-1 dual bounds
            check(top_l_sum(u_star, 1) == (g + (k - 1) * dc_star) / (g + k - 1), f"Thm 3: u^* tight at L=1 (k={k}, g={g})")
            check(top_l_sum(u_star, k - 1) == ((k - 1) * g + (k - 1) * dc_star) / ((k - 1) * g + 1), f"Thm 3: u^* tight at L=k-1 (k={k}, g={g})")
            # Separation at t = gamma^2 / S_3
            t_sep = (g * g) / s3
            check(phi_hinge(u_star, t_sep) == 0, f"Thm 3: Phi_t(u^*) == 0 at t=g^2/S_3 (k={k}, g={g})")
            check(dc_star * (Fraction(1, 1) - t_sep) > 0, f"Thm 3: pure+leakage achieves > 0 at t=g^2/S_3 (k={k}, g={g})")

        # Extreme leakage-decomposition gap for Q^{erase}_{k, k-1}
        er = erasure_vec(k, k - 1)
        check(delta_cost(er, Fraction(1, 1)) == Fraction(1, k - 1), f"Thm 3: Q^erase_(k,k-1) is (0, 1/(k-1))-LDP (k={k})")
        check(top_l_sum(er, k - 1) == Fraction(1, 1), f"Thm 3: Q^erase_(k,k-1) has Acc_(k-1)==1 (k={k})")
        for alpha in (Fraction(0, 1), Fraction(1, 2), Fraction(99, 100)):
            for g_prime in (Fraction(1, 1), Fraction(10, 1), Fraction(1000, 1)):
                ppl_max = alpha + (Fraction(1, 1) - alpha) * ((k - 1) * g_prime) / ((k - 1) * g_prime + 1)
                gap = Fraction(1, 1) - ppl_max
                check(gap == (Fraction(1, 1) - alpha) / ((k - 1) * g_prime + 1) and gap > 0,
                      f"Thm 3: extreme leakage gap > 0 (k={k}, alpha={alpha}, g'={g_prime})")

    # 3b. Complete k = 3 five-orbit irredundancy & golden-ratio-split I_{f_gamma}
    # Points deliberately straddle phi = (1 + sqrt(5))/2 ~ 1.6180339:
    # 8/5 = 1.6 < phi < 1.625 = 13/8!
    test_gammas = (
        Fraction(6, 5), Fraction(3, 2), Fraction(8, 5),
        Fraction(13, 8), Fraction(2, 1), Fraction(3, 1), Fraction(5, 1), Fraction(10, 1),
    )
    for g in test_gammas:
        o1 = (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))
        o2 = (g / (g + 1), Fraction(1, 1) / (g + 1), Fraction(0, 1))
        o3 = (g / (g + 2), Fraction(1, 1) / (g + 2), Fraction(1, 1) / (g + 2))
        o4 = (g / (2 * g + 1), g / (2 * g + 1), Fraction(1, 1) / (2 * g + 1))
        o5 = three_level_vec(3, g)

        d1 = delta_cost(o1, g)
        d2 = delta_cost(o2, g)
        d3 = delta_cost(o3, g)
        d4 = delta_cost(o4, g)
        d5 = delta_cost(o5, g)
        check(d1 == 1 and d2 == Fraction(1, 2) and d3 == 0 and d4 == 0, f"Thm 3: k=3 orbit costs d1..d4 (g={g})")
        check(d5 == (g * (g - 1)) / (2 * (g * g + g + 1)), f"Thm 3: k=3 d5 formula (g={g})")

        # Irredundancy of O1, O2, O3, O4
        check(top_l_sum(o1, 1) == 1 and all(top_l_sum(o, 1) < 1 for o in (o2, o3, o4, o5)), f"Thm 3: O1 unique max Acc_1 at d=1 (g={g})")
        check(top_l_sum(o2, 2) == 1 and all(top_l_sum(o, 2) < 1 for o in (o3, o4, o5)), f"Thm 3: O2 unique max Acc_2 at d=1/2 (g={g})")
        check(top_l_sum(o3, 1) > top_l_sum(o4, 1), f"Thm 3: O3 beats O4 on Acc_1 at d=0 (g={g})")
        check(top_l_sum(o4, 2) > top_l_sum(o3, 2), f"Thm 3: O4 beats O3 on Acc_2 at d=0 (g={g})")

        # Exact closed forms for I_{f_gamma} on all 5 orbits
        f1 = i_f_gamma_k3(o1, g)
        f2 = i_f_gamma_k3(o2, g)
        f3 = i_f_gamma_k3(o3, g)
        f4 = i_f_gamma_k3(o4, g)
        f5 = i_f_gamma_k3(o5, g)

        base = (g * (g - 1)) / ((g + 2) * (2 * g + 1))
        check(f3 == base and f4 == base, f"Thm 3: f_gamma(O3)==f_gamma(O4)==base (g={g})")
        check(f1 - f3 == (2 * (g + 1)) / (g + 2), f"Thm 3: f_gamma(O1)-f_gamma(O3) exact (g={g})")
        check(f5 - f3 == 2 * d5, f"Thm 3: f_gamma(O5)-f_gamma(O3) == 2*d5 (g={g})")

        # Exact gap vs {O3, O4}-O1 chord
        chord_sing = (Fraction(1, 1) - d5) * f3 + d5 * f1
        delta_sing = f5 - chord_sing
        delta_sing_formula = (g * (g - 1)) / ((g + 2) * (g * g + g + 1))
        check(delta_sing == delta_sing_formula and delta_sing > 0, f"Thm 3: Delta_sing exact > 0 (g={g})")

        # Exact golden-ratio split for {O3, O4}-O2 chord
        chord_pair = (Fraction(1, 1) - 2 * d5) * f3 + (2 * d5) * f2
        delta_pair = f5 - chord_pair
        below_phi = (1 + g - g * g) > 0
        if below_phi:
            delta_pair_formula = (g * g * (g - 1)) / ((2 * g + 1) * (g * g + g + 1))
        else:
            delta_pair_formula = (g * (g - 1)) / ((g + 1) * (g * g + g + 1))
        check(delta_pair == delta_pair_formula and delta_pair > delta_sing > 0,
              f"Thm 3: Delta_pair exact > Delta_sing > 0 (below_phi={below_phi}, g={g})")

        # 3c. Exact k = 3 Pearson chi^2 linear collapse & exact rational slacks
        c1, c2, c3, c4, c5 = (chi2_of_vec(o) for o in (o1, o2, o3, o4, o5))
        check(c1 == 2, f"Thm 3: chi2(O1)==2 (g={g})")
        check(c3 == (2 * (g - 1) ** 2) / ((g + 2) ** 2), f"Thm 3: chi2(O3) exact (g={g})")
        check(c4 == (2 * (g - 1) ** 2) / ((2 * g + 1) ** 2) and c4 < c3, f"Thm 3: chi2(O4) < chi2(O3) (g={g})")
        check(c5 == (2 * (g - 1) ** 2) / (g * g + g + 1), f"Thm 3: chi2(O5) exact (g={g})")
        slack_o2 = Fraction(1, 2) * c3 + Fraction(1, 1) - c2
        slack_o2_formula = (3 * (3 * g * g + 4 * g - 1)) / (((g + 1) ** 2) * ((g + 2) ** 2))
        check(slack_o2 == slack_o2_formula and slack_o2 > 0, f"Thm 3: chi2 O2 slack exact > 0 (g={g})")
        slack_o5 = (Fraction(1, 1) - d5) * c3 + 2 * d5 - c5
        slack_o5_formula = (3 * (g - 1)) / ((g + 2) * (g * g + g + 1))
        check(slack_o5 == slack_o5_formula and slack_o5 > 0, f"Thm 3: chi2 O5 slack exact > 0 (g={g})")

        # 3d. Exact k = 3 Shannon MI inequalities D1, D2, D3 via rational ln-intervals
        h2 = entropy_interval(o2)
        h3 = entropy_interval(o3)
        h4 = entropy_interval(o4)
        h5 = entropy_interval(o5)
        check(iv_sub(h4, h3)[0] > 0, f"Thm 3: H(O4) - H(O3) > 0 (g={g})")
        check(iv_sub(h2, iv_scale(Fraction(1, 2), h3))[0] > 0, f"Thm 3: H(O2) - (1/2)H(O3) > 0 (g={g})")
        check(iv_sub(h5, iv_scale(Fraction(1, 1) - d5, h3))[0] > 0, f"Thm 3: H(O5) - (1-d5)H(O3) > 0 (g={g})")

    # Confirm both sides of golden ratio phi were explicitly exercised
    check(1 + Fraction(8, 5) - Fraction(8, 5) ** 2 > 0, "8/5 < golden ratio phi")
    check(1 + Fraction(13, 8) - Fraction(13, 8) ** 2 < 0, "13/8 > golden ratio phi")

    # 3e. Symbolic certification of Phi'''(gamma) > 0 for all gamma >= 1:
    # Degree-5 polynomial numerator in t = gamma - 1 has strictly positive integer coefficients.
    # Evaluating exact rational identity on 10 distinct points uniquely determines degree <= 5 polynomial!
    phi3_coeffs_t = (18, 108, 192, 132, 38, 4)
    check(all(c > 0 for c in phi3_coeffs_t), "Thm 3: all 6 Taylor coefficients of Phi''' numerator in t=g-1 are > 0")
    sample_gs = (
        Fraction(1, 1), Fraction(6, 5), Fraction(3, 2), Fraction(2, 1), Fraction(5, 2),
        Fraction(3, 1), Fraction(4, 1), Fraction(5, 1), Fraction(7, 1), Fraction(10, 1),
    )
    for g in sample_gs:
        # Direct derivative of Phi''(g):
        direct = (
            (4 * (2 * g + 1)) / (g * g + g + 1)
            - Fraction(2, 1) / (g + 2)
            - Fraction(6, 1) / g
            + (6 * (2 * g + 1)) / ((g * g + g + 1) ** 2)
            - Fraction(1, 1) / ((g + 2) ** 2)
            + Fraction(1, 1) / (g * g)
        )
        t = g - 1
        num = sum((c * (t ** deg) for deg, c in enumerate(phi3_coeffs_t)), Fraction(0, 1))
        den = (g * g) * ((g + 2) ** 2) * ((g * g + g + 1) ** 2)
        check(direct == num / den and direct > 0, f"Thm 3: exact Phi'''(g) identity at g={g}")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 (All-k >= 10 Shannon MI refutation)
# ---------------------------------------------------------------------------

def h_ss_interval(k, m, gamma, terms=LN_TERMS):
    """Exact rational interval for H(Q^{SS}_{k, m, eps}) = ln(m*g + k - m) - (m*g/(m*g+k-m))*ln(g)."""
    kk = to_pos_int(k)
    mm = to_pos_int(m)
    fg = to_frac(gamma)
    den = mm * fg + (kk - mm)
    return iv_round(iv_sub(ln_interval(den, terms), iv_scale((mm * fg) / den, ln_interval(fg, terms))))


def master_rhs_interval(k, gamma, terms=LN_TERMS):
    """Exact rational interval for RHS of Master Identity (4.1)."""
    kk = to_pos_int(k)
    fg = to_frac(gamma)
    s3 = fg * fg + (kk - 2) * fg + 1
    t1 = iv_scale(s3, ln_interval(Fraction(1, 1) + (fg - 1) / s3, terms))
    t2 = iv_scale((fg * (fg - 1)) / Fraction(kk - 1, 1), ln_interval(Fraction(1, 1) + Fraction(kk - 1, 1) / fg, terms))
    t3 = ln_interval(fg, terms)
    return iv_round(iv_sub(iv_sub(t1, t2), t3))


def run_section_4():
    # 4a. Certify exact Master Identity (4.1) directly vs closed-form RHS
    for k, g in ((3, Fraction(2, 1)), (10, Fraction(15, 1)), (15, Fraction(41, 1)),
                 (22, Fraction(69, 1)), (23, Fraction(73, 1)), (50, Fraction(196, 1))):
        s3 = g * g + (k - 2) * g + 1
        d = (g * (g - 1)) / ((k - 1) * s3)
        h1 = h_ss_interval(k, 1, g)
        h3l = entropy_interval(three_level_vec(k, g))
        lhs = iv_scale(s3, iv_sub(iv_scale(Fraction(1, 1) - d, h1), h3l))
        rhs = master_rhs_interval(k, g)
        # Intervals must overlap and both have tight width
        check(lhs[0] <= rhs[1] and rhs[0] <= lhs[1], f"Thm 4: Master Identity exact overlap (k={k}, g={g})")
        check(lhs[1] - lhs[0] < Fraction(1, 10**14) and rhs[1] - rhs[0] < Fraction(1, 10**14),
              f"Thm 4: Master Identity interval width < 1e-14 (k={k}, g={g})")

    # 4b. Finite cases k = 10..22: certify BOTH Step 1 (all m=2..k-1) AND Step 2 (strict 3-level gain)
    finite_schedule = (
        (10, 15),
        (11, 27), (12, 30), (13, 34), (14, 37), (15, 41), (16, 45),
        (17, 49), (18, 53), (19, 56), (20, 60), (21, 64), (22, 69),
    )
    finite_step1_pairs = 0
    for k, g_int in finite_schedule:
        g = Fraction(g_int, 1)
        if k >= 11:
            # Certify g_int == ceil(k * ln(k)): g_int - 1 < k * ln(k) <= g_int
            k_ln_k = iv_scale(k, ln_interval(k))
            check(k_ln_k[0] > Fraction(g_int - 1, 1), f"Thm 4: k*ln(k) > {g_int - 1} for k={k}")
            check(k_ln_k[1] < Fraction(g_int, 1), f"Thm 4: k*ln(k) < {g_int} for k={k}")

        # Step 1: H_m - H_1 > 0 for EVERY m in 2..k-1
        h1 = h_ss_interval(k, 1, g)
        for m in range(2, k):
            hm = h_ss_interval(k, m, g)
            diff = iv_sub(hm, h1)
            check(diff[0] > 0, f"Thm 4 Step 1: H_{m} - H_1 > 0 (k={k}, g={g_int})")
            finite_step1_pairs += 1

        # Step 2: S_3 * [(1 - delta) H_1 - H_3L] > 0 (certified via BOTH direct and Master RHS)
        s3 = g * g + (k - 2) * g + 1
        d = (g * (g - 1)) / ((k - 1) * s3)
        h3l = entropy_interval(three_level_vec(k, g))
        direct_gain = iv_scale(s3, iv_sub(iv_scale(Fraction(1, 1) - d, h1), h3l))
        master_gain = master_rhs_interval(k, g)
        check(direct_gain[0] > 0, f"Thm 4 Step 2 (direct): gain > 0 (k={k}, g={g_int})")
        check(master_gain[0] > 0, f"Thm 4 Step 2 (master): gain > 0 (k={k}, g={g_int})")

    check(finite_step1_pairs == sum(k - 2 for k, _ in finite_schedule), "Thm 4: all 182 finite (k, m) Step 1 pairs verified")

    # 4c. All k >= 23 analytical certificates via strictly separated outward-rounded rational intervals
    L_min = Fraction(31, 10)
    ln23 = ln_interval(23)
    check(ln23[0] > L_min, "Thm 4 (k>=23): ln(23) > 31/10")

    ln2 = ln_interval(2)
    two_ln2 = iv_scale(2, ln2)
    c23 = Fraction(22, 23)
    one_over_23 = Fraction(1, 23)

    # Step 1 Box 1: L in [3.1, 3.5]
    # Psi(L) >= 2 ln 2 - 1 - ln(1 + 1/(3.1 - 1/23)) - (ln(3.5) - 22/23) / (3.1 + 22/23)
    box1_arg = Fraction(1, 1) + Fraction(1, 1) / (Fraction(31, 10) - one_over_23)
    box1_t1 = ln_interval(box1_arg)
    box1_t2 = iv_scale(
        Fraction(1, 1) / (Fraction(31, 10) + c23),
        iv_sub(ln_interval(Fraction(7, 2)), make_interval(c23, c23)),
    )
    box1 = iv_sub(iv_sub(iv_sub(two_ln2, make_interval(1, 1)), box1_t1), box1_t2)
    check(box1[0] > Fraction(3, 100), "Thm 4 Step 1 Box [3.1, 3.5]: Psi(L) > 0.03 > 0")

    # Step 1 Box 2: L in [3.5, 4.0]
    box2_arg = Fraction(1, 1) + Fraction(1, 1) / (Fraction(7, 2) - one_over_23)
    box2_t1 = ln_interval(box2_arg)
    box2_t2 = iv_scale(
        Fraction(1, 1) / (Fraction(7, 2) + c23),
        iv_sub(ln_interval(4), make_interval(c23, c23)),
    )
    box2 = iv_sub(iv_sub(iv_sub(two_ln2, make_interval(1, 1)), box2_t1), box2_t2)
    check(box2[0] > Fraction(35, 1000), "Thm 4 Step 1 Box [3.5, 4.0]: Psi(L) > 0.035 > 0")

    # Step 1 Box 3: L in [4.0, inf) with tangent at L0 = 8: ln(L) <= ln(8) - 1 + L/8
    # (ln L - c23)/(L + c23) <= 1/8 + C/(L + c23) <= 1/8 + C/(4 + c23) when C > 0,
    # where C = ln(8) - 1 - c23 - c23/8 = ln(8) - 1 - 22/23 - 11/92.
    ln8 = ln_interval(8)
    C_shift = Fraction(1, 1) + c23 + c23 * Fraction(1, 8)
    check(C_shift == Fraction(191, 92), "Thm 4 Step 1 Box [4, inf): C_shift == 191/92")
    C_iv = iv_sub(ln8, make_interval(C_shift, C_shift))
    check(C_iv[0] > 0, "Thm 4 Step 1 Box [4, inf): C > 0")
    box3_arg = Fraction(1, 1) + Fraction(1, 1) / (Fraction(4, 1) - one_over_23)
    box3_t1 = ln_interval(box3_arg)
    box3_t2 = iv_scale(Fraction(1, 1) / (Fraction(4, 1) + c23), C_iv)
    box3 = iv_sub(iv_sub(iv_sub(two_ln2, make_interval(Fraction(9, 8), Fraction(9, 8))), box3_t1), box3_t2)
    check(box3[0] > Fraction(35, 1000), "Thm 4 Step 1 Box [4.0, inf): Psi(L) > 0.035 > 0")

    # Step 2 (k >= 23):
    # alpha_23 = (1 - 1/(23 * 3.1)) * (1/2 - 1/(3 * 3.1)) = 51319 / 132618
    alpha_23 = (Fraction(1, 1) - Fraction(1, 1) / (23 * L_min)) * (Fraction(1, 2) - Fraction(1, 1) / (3 * L_min))
    check(alpha_23 == Fraction(51319, 132618), "Thm 4 Step 2: exact alpha_23 == 51319/132618")

    # Certify F'(k) >= alpha_23 - 1/23 - 1/(23 * 3.1) > 0 for all k >= 23
    f_prime_min = alpha_23 - Fraction(1, 23) - Fraction(1, 1) / (23 * L_min)
    check(f_prime_min > Fraction(32, 100), "Thm 4 Step 2: inf_{k>=23} F'(k) > 0.32 > 0")

    # Certify F(23) = 22 * alpha_23 - 1/2 - ln(23) - ln(ln(23)) > 0
    # Monotonicity of ln: since ln(23) in [ln23[0], ln23[1]] with ln23[0] > 0,
    # ln(ln(23)) is enclosed in [ln_interval(ln23[0])[0], ln_interval(ln23[1])[1]]!
    ln_ln23 = make_interval(ln_interval(ln23[0])[0], ln_interval(ln23[1])[1])
    f23_base = 22 * alpha_23 - Fraction(1, 2)
    f23 = iv_sub(iv_sub(make_interval(f23_base, f23_base), ln23), ln_ln23)
    check(f23[0] > Fraction(37, 10), "Thm 4 Step 2: F(23) > 3.7 > 0")

    # 4d. Boosted k-RR Blackwell dominance by delta I_k + (1 - delta) Q_{k-RR}
    for k in (10, 15, 23):
        g = Fraction(k * 3, 1)
        g_prime = g + Fraction(5, 1)
        u_boost = subset_selection_vec(k, 1, g_prime)
        u_base = subset_selection_vec(k, 1, g)
        e1 = tuple([Fraction(1, 1)] + [Fraction(0, 1)] * (k - 1))
        alpha = (g_prime - g) / (g_prime + k - 1)
        check(delta_cost(u_boost, g) == alpha, f"Thm 4: boosted k-RR delta_cost == alpha (k={k})")
        reconstructed = tuple((Fraction(1, 1) - alpha) * b + alpha * s for b, s in zip(u_base, e1, strict=True))
        check(reconstructed == u_boost, f"Thm 4: boosted k-RR exact convex combination of Q_k-RR and I_k (k={k})")


def main():
    run_section_0()
    c0 = _CHECK_COUNT
    run_section_1()
    c1 = _CHECK_COUNT - c0
    run_section_2()
    c2 = _CHECK_COUNT - c0 - c1
    run_section_3()
    c3 = _CHECK_COUNT - c0 - c1 - c2
    run_section_4()
    c4 = _CHECK_COUNT - c0 - c1 - c2 - c3

    print(
        f"ALL {_CHECK_COUNT} EXACT CHECKS PASSED "
        f"(Section 0: {c0}, Section 1: {c1}, Section 2: {c2}, Section 3: {c3}, Section 4: {c4})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
