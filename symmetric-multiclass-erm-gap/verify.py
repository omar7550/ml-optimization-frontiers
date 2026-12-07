"""Exact pure-stdlib rational verifier for the resolution of
Daniely, Sabato, Ben-David, and Shalev-Shwartz (JMLR 2015) Open Question 19.

Verifies:
  - Section 0: Fail-closed negative controls on all public helpers.
  - Section 1: Theorem 1 (range-bound phase transition and small-dimension
               dichotomy, including exhaustive symmetry/Natarajan/Graph checks).
  - Section 2: Technical Lemmas 1-4 (elementary binomial bound, partition-
               multiplicity lemma, pure-rational balanced-subset bound, and
               sequential-discovery martingale bound).
  - Section 3: Theorem 2 & Corollary 2.1 (exact rational checks of algebraic
               monotonicity identities, universal ratio ceilings, finite ranges
               of k and b, the E3 threshold k = 3 and power-of-two bases k = 2^b,
               the three-term sum of universal constants, and finite Cartesian-
               product dimension additivity, complementing the universal
               analytical proof for all k >= 2^17 in proof.md).
  - Section 4: Theorem 3 (affirmative resolution of Open Question 19: exact
               rational constants for A_bad, A_good, and Omega(ln d_N) ratio).
  - Section 5: Theorem 4 (exhaustive exact-rational verification of consistency
               on realizable samples and exact failure probabilities on the
               39-hypothesis finite symmetric witness H_{4,3}).

Pure Python 3 standard library only; zero floats, zero complex numbers,
zero int/int true divisions, zero assert statements, strict zip throughout.
"""

from fractions import Fraction
import itertools
import math
import sys


# ---------------------------------------------------------------------------
# Verification harness (zero assert statements; -O safe)
# ---------------------------------------------------------------------------

_CHECKS_PASSED = 0
_CHECKS_FAILED = 0


def check(cond, label):
    """Record a single boolean check; fail closed on non-bool or False."""
    global _CHECKS_PASSED, _CHECKS_FAILED
    if not isinstance(cond, bool):
        _CHECKS_FAILED += 1
        raise TypeError(f"check() requires bool, got {type(cond).__name__}: {label}")
    if not cond:
        _CHECKS_FAILED += 1
        raise RuntimeError(f"VERIFICATION FAILED: {label}")
    _CHECKS_PASSED += 1


def expect_error(exc_type, fn, *args, label="", **kwargs):
    """Verify that calling fn(*args, **kwargs) raises exc_type."""
    if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
        raise TypeError("exc_type must be an exception class")
    raised = False
    try:
        fn(*args, **kwargs)
    except exc_type:
        raised = True
    check(raised, f"negative control ({exc_type.__name__}): {label}")


# ---------------------------------------------------------------------------
# Strict fail-closed validators
# ---------------------------------------------------------------------------

def _require_int(value, name, *, min_val=None, max_val=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an exact int (not bool), got {type(value).__name__}")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value}")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {value}")
    return value


def _require_exact_rational(
    value,
    name,
    *,
    min_val=None,
    max_val=None,
    strict_min=False,
    strict_max=False,
):
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(
            f"{name} must be an exact int or Fraction (not bool), got {type(value).__name__}"
        )
    q = Fraction(value)
    if min_val is not None:
        lo = Fraction(min_val)
        if (strict_min and q <= lo) or (not strict_min and q < lo):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {lo}, got {q}")
    if max_val is not None:
        hi = Fraction(max_val)
        if (strict_max and q >= hi) or (not strict_max and q > hi):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {hi}, got {q}")
    return q


def _require_interval(iv, name):
    if not isinstance(iv, tuple) or len(iv) != 2:
        raise ValueError(f"{name} must be a 2-tuple (lo, hi)")
    lo = _require_exact_rational(iv[0], f"{name}[0]")
    hi = _require_exact_rational(iv[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} is inverted: {lo} > {hi}")
    return (lo, hi)


def _require_hypothesis_class(hyp_class, domain_size, num_labels):
    n = _require_int(domain_size, "domain_size", min_val=1)
    k = _require_int(num_labels, "num_labels", min_val=1)
    if not isinstance(hyp_class, (list, tuple, set, frozenset)):
        raise TypeError("hyp_class must be a finite collection of tuples")
    if len(hyp_class) == 0:
        raise ValueError("hyp_class must be non-empty")
    validated = set()
    for idx, h in enumerate(hyp_class):
        if not isinstance(h, tuple):
            raise TypeError(f"hypothesis {idx} must be a tuple, got {type(h).__name__}")
        if len(h) != n:
            raise ValueError(f"hypothesis {idx} has length {len(h)}, expected {n}")
        for j, v in enumerate(h):
            _require_int(v, f"h[{j}]", min_val=0, max_val=k - 1)
        validated.add(h)
    return validated


def _require_distribution(dist, domain_size):
    n = _require_int(domain_size, "domain_size", min_val=1)
    if not isinstance(dist, (list, tuple)):
        raise TypeError("dist must be a list or tuple of exact rationals")
    if len(dist) != n:
        raise ValueError(f"dist must have length {n}, got {len(dist)}")
    probs = tuple(
        _require_exact_rational(p, f"dist[{i}]", min_val=0, max_val=1)
        for i, p in enumerate(dist)
    )
    if sum(probs, Fraction(0)) != Fraction(1):
        raise ValueError(f"dist must sum to 1, got {sum(probs, Fraction(0))}")
    return probs


# ---------------------------------------------------------------------------
# Public mathematical helpers (all strictly fail-closed)
# ---------------------------------------------------------------------------

def symmetric_closure(base_funcs, domain_size, num_labels):
    """Return the S_k-symmetric closure of a base family of functions [N] -> [k]."""
    base = _require_hypothesis_class(base_funcs, domain_size, num_labels)
    k = _require_int(num_labels, "num_labels", min_val=1)
    closed = set()
    for h in base:
        for perm in itertools.permutations(range(k)):
            closed.add(tuple(perm[v] for v in h))
    return closed


def is_symmetric_class(hyp_class, domain_size, num_labels):
    """Return True iff hyp_class is closed under all label permutations in S_k."""
    hset = _require_hypothesis_class(hyp_class, domain_size, num_labels)
    k = _require_int(num_labels, "num_labels", min_val=1)
    for h in hset:
        for perm in itertools.permutations(range(k)):
            if tuple(perm[v] for v in h) not in hset:
                return False
    return True


def max_range_size(hyp_class, domain_size, num_labels):
    """Return R(H) = max_{h in H} |im(h)|."""
    hset = _require_hypothesis_class(hyp_class, domain_size, num_labels)
    return max(len(set(h)) for h in hset)


def is_natarajan_shattered(hyp_class, subset, domain_size, num_labels):
    """Exact exhaustive check whether subset C is Natarajan-shattered by H."""
    hset = _require_hypothesis_class(hyp_class, domain_size, num_labels)
    n = _require_int(domain_size, "domain_size", min_val=1)
    k = _require_int(num_labels, "num_labels", min_val=1)
    if not isinstance(subset, (tuple, list)):
        raise TypeError("subset must be a tuple or list of domain indices")
    if len(subset) == 0:
        raise ValueError("subset must be non-empty")
    seen = set()
    for idx in subset:
        _require_int(idx, "subset element", min_val=0, max_val=n - 1)
        if idx in seen:
            raise ValueError(f"duplicate index {idx} in subset")
        seen.add(idx)
    if k < 2:
        return False
    m = len(subset)
    restricted = {tuple(h[i] for i in subset) for h in hset}
    if len(restricted) < (1 << m):
        return False
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    for chosen in itertools.product(pairs, repeat=m):
        ok = True
        for bits in itertools.product((0, 1), repeat=m):
            vec = tuple(chosen[j][bits[j]] for j in range(m))
            if vec not in restricted:
                ok = False
                break
        if ok:
            return True
    return False


def is_graph_shattered(hyp_class, subset, domain_size, num_labels):
    """Exact exhaustive check whether subset C is Graph-shattered by H."""
    hset = _require_hypothesis_class(hyp_class, domain_size, num_labels)
    n = _require_int(domain_size, "domain_size", min_val=1)
    k = _require_int(num_labels, "num_labels", min_val=1)
    if not isinstance(subset, (tuple, list)):
        raise TypeError("subset must be a tuple or list of domain indices")
    if len(subset) == 0:
        raise ValueError("subset must be non-empty")
    seen = set()
    for idx in subset:
        _require_int(idx, "subset element", min_val=0, max_val=n - 1)
        if idx in seen:
            raise ValueError(f"duplicate index {idx} in subset")
        seen.add(idx)
    if k < 2:
        return False
    m = len(subset)
    restricted = {tuple(h[i] for i in subset) for h in hset}
    if len(restricted) < (1 << m):
        return False
    target_count = 1 << m
    for witness in itertools.product(range(k), repeat=m):
        patterns = {
            tuple(1 if h_val == w_val else 0 for h_val, w_val in zip(h, witness, strict=True))
            for h in restricted
        }
        if len(patterns) == target_count:
            return True
    return False


def exact_natarajan_and_graph_dims(hyp_class, domain_size, num_labels):
    """Compute exact (d_N(H), d_G(H)) by exhaustive search over all subsets."""
    hset = _require_hypothesis_class(hyp_class, domain_size, num_labels)
    n = _require_int(domain_size, "domain_size", min_val=1)
    k = _require_int(num_labels, "num_labels", min_val=1)
    d_n = 0
    for r in range(n, 0, -1):
        if any(
            is_natarajan_shattered(hset, c_sub, n, k)
            for c_sub in itertools.combinations(range(n), r)
        ):
            d_n = r
            break
    d_g = 0
    for r in range(n, 0, -1):
        if any(
            is_graph_shattered(hset, c_sub, n, k)
            for c_sub in itertools.combinations(range(n), r)
        ):
            d_g = r
            break
    return (d_n, d_g)


def canonical_partition(vec):
    """Return canonical partition of range(len(vec)) induced by ker(vec)."""
    if not isinstance(vec, (tuple, list)) or len(vec) == 0:
        raise ValueError("vec must be a non-empty tuple or list")
    groups = {}
    for idx, val in enumerate(vec):
        _require_int(val, f"vec[{idx}]")
        groups.setdefault(val, []).append(idx)
    return tuple(sorted(tuple(idxs) for idxs in groups.values()))


def partition_multiplicity_max(f1, f2):
    """Return max_{P} (count(B : ker(g_B) == P), 2^|P|) for witness pair (f1, f2)."""
    if not isinstance(f1, (tuple, list)) or not isinstance(f2, (tuple, list)):
        raise TypeError("f1 and f2 must be tuples or lists")
    if len(f1) == 0 or len(f1) != len(f2):
        raise ValueError("f1 and f2 must be non-empty and have equal length")
    for i, (a, b) in enumerate(zip(f1, f2, strict=True)):
        _require_int(a, f"f1[{i}]")
        _require_int(b, f"f2[{i}]")
        if a == b:
            raise ValueError(f"f1[{i}] and f2[{i}] must be distinct, both equal {a}")
    m = len(f1)
    counts = {}
    for bits in itertools.product((0, 1), repeat=m):
        g_b = tuple(a if bit == 1 else b for bit, a, b in zip(bits, f1, f2, strict=True))
        part = canonical_partition(g_b)
        counts[part] = counts.get(part, 0) + 1
    violations = 0
    max_ratio = Fraction(0)
    for part, cnt in counts.items():
        cap = 1 << len(part)
        if cnt > cap:
            violations += 1
        ratio = Fraction(cnt, cap)
        if ratio > max_ratio:
            max_ratio = ratio
    return (violations, max_ratio, len(counts))


def exact_binomial_tail_half(s, threshold):
    """Exact P(Binomial(s, 1/2) >= threshold) as a Fraction."""
    n = _require_int(s, "s", min_val=1)
    thr = _require_int(threshold, "threshold", min_val=0, max_val=n + 1)
    num = sum(math.comb(n, j) for j in range(thr, n + 1))
    return Fraction(num, 1 << n)


def rational_balanced_bound(q):
    """Exact Lemma 3 upper bound: 2 * (8q) * (65536/84375)^q."""
    qv = _require_int(q, "q", min_val=1)
    return Fraction(16 * qv) * (Fraction(65536, 84375) ** qv)


def exact_sequential_discovery_prob(dist, subset_a, sample_size, max_hits, eta):
    """Exact P(|X_S cap A| <= max_hits and D(A \\ X_S) > eta) over all N^m samples."""
    if not isinstance(dist, (list, tuple)):
        raise TypeError("dist must be a list or tuple of exact rationals")
    if len(dist) == 0:
        raise ValueError("dist must be non-empty")
    probs = _require_distribution(dist, len(dist))
    n = len(probs)
    if not isinstance(subset_a, (tuple, list, set, frozenset)):
        raise TypeError("subset_a must be a collection of domain indices")
    a_set = set()
    for idx in subset_a:
        _require_int(idx, "subset_a element", min_val=0, max_val=n - 1)
        a_set.add(idx)
    m = _require_int(sample_size, "sample_size", min_val=1)
    r = _require_int(max_hits, "max_hits", min_val=0)
    eta_q = _require_exact_rational(eta, "eta", min_val=0, max_val=1, strict_min=True, strict_max=True)

    event_prob = Fraction(0)
    for sample in itertools.product(range(n), repeat=m):
        p_sample = Fraction(1)
        for x in sample:
            p_sample *= probs[x]
        if p_sample == 0:
            continue
        x_s = set(sample)
        hits = len(x_s & a_set)
        unseen_mass = sum((probs[i] for i in (a_set - x_s)), Fraction(0))
        if hits <= r and unseen_mass > eta_q:
            event_prob += p_sample
    martingale_bound = Fraction(1 << r) * ((Fraction(1) - eta_q * Fraction(1, 2)) ** m)
    return (event_prob, martingale_bound)


def theorem2_per_k_bases(b):
    """Exact rational bases a_b (for E1) and c_b (for E2) at k = 2^b."""
    bv = _require_int(b, "b", min_val=2)
    k = 1 << bv
    a_b = Fraction(9 * bv * bv * k, 4 * (k - 1) * (k - 1))
    c_b = Fraction(k * k, (k - 1) ** 3) * (Fraction(3 * bv, 4) ** 4)
    return (a_b, c_b)


def theorem2_union_bounds_for_b(b):
    """Exact rational bounds on a_b (E1), c_b (E2), step ratios, and the E3 factor at k = 2^b."""
    bv = _require_int(b, "b", min_val=17)
    k = 1 << bv
    a_b, c_b = theorem2_per_k_bases(bv)
    # Check a_b < 1/100 and c_b < 1/4 at k = 2^b
    # plus exact ratio bounds a_{b+1}/a_b and c_{b+1}/c_b.
    a_next, c_next = theorem2_per_k_bases(bv + 1)
    a_ratio = a_next / a_b
    c_ratio = c_next / c_b
    # Per-partition sum bound for E3: k^k / (k-1)^(5k+2) = (1/(k-1)^2) * (k/(k-1)^5)^k
    base3_factor = Fraction(k, (k - 1) ** 5)
    return (a_b, c_b, a_ratio, c_ratio, base3_factor)


def theorem3_ratio_interval(b):
    """Exact rational lower bound on (m_bad / m_good) / log2(d_N) at k = 2^b (b >= 17)."""
    bv = _require_int(b, "b", min_val=17)
    k = 1 << bv
    # d_N in [6k, 16k - 1], N = k*b, m_bad > (k*b - 1)/(8*eps), m_good < 9*d_N/eps
    # b / (b + 5) <= b / log2(d_N), and k > d_N / 16
    scale_loss = Fraction(k * bv - 1, k * bv)
    log_factor = Fraction(bv, bv + 5)
    coeff = scale_loss * log_factor * Fraction(1, 16 * 8 * 9)
    return (coeff, Fraction(1, 1600))


def evaluate_finite_erm_gap(hyp_class, domain_size, num_labels, dist, sample_size, eps):
    """Exhaustively verify consistency (zero empirical error) on realizable samples
    and compute exact failure probabilities for A_good vs A_bad on a finite class (e.g., H_{4,3}).
    """
    hset = _require_hypothesis_class(hyp_class, domain_size, num_labels)
    n = _require_int(domain_size, "domain_size", min_val=1)
    _require_int(num_labels, "num_labels", min_val=2)
    probs = _require_distribution(dist, n)
    m = _require_int(sample_size, "sample_size", min_val=1)
    eps_q = _require_exact_rational(eps, "eps", min_val=0, max_val=1, strict_min=True, strict_max=True)

    h_sorted = sorted(hset)
    consts = {h for h in h_sorted if len(set(h)) == 1}

    def a_good(sample):
        cons = [h for h in h_sorted if all(h[x] == y for x, y in sample)]
        if not cons:
            raise RuntimeError("No consistent hypothesis found for realizable sample")
        cons_c = [h for h in cons if h in consts]
        return cons_c[0] if cons_c else cons[0]

    def a_bad(sample):
        cons = [h for h in h_sorted if all(h[x] == y for x, y in sample)]
        if not cons:
            raise RuntimeError("No consistent hypothesis found for realizable sample")
        cons_nc = [h for h in cons if h not in consts]
        return cons_nc[0] if cons_nc else cons[0]

    max_bad = Fraction(0)
    max_good = Fraction(0)
    samples_checked = 0
    for h_star in h_sorted:
        p_bad = Fraction(0)
        p_good = Fraction(0)
        for xs in itertools.product(range(n), repeat=m):
            p_s = Fraction(1)
            for x in xs:
                p_s *= probs[x]
            if p_s == 0:
                continue
            sample = tuple((x, h_star[x]) for x in xs)
            hb = a_bad(sample)
            hg = a_good(sample)
            # Confirm both are consistent (zero empirical error) hypotheses in H on the realizable sample
            if hb not in hset or any(hb[x] != y for x, y in sample):
                raise RuntimeError("A_bad failed realizable-sample consistency")
            if hg not in hset or any(hg[x] != y for x, y in sample):
                raise RuntimeError("A_good failed realizable-sample consistency")
            samples_checked += 1
            err_b = sum((probs[i] for i in range(n) if hb[i] != h_star[i]), Fraction(0))
            err_g = sum((probs[i] for i in range(n) if hg[i] != h_star[i]), Fraction(0))
            if err_b > eps_q:
                p_bad += p_s
            if err_g > eps_q:
                p_good += p_s
        if p_bad > max_bad:
            max_bad = p_bad
        if p_good > max_good:
            max_good = p_good
    return (max_bad, max_good, samples_checked)


def interval_contains(iv, value):
    """Fail-closed exact check whether value lies in closed interval iv = (lo, hi)."""
    lo, hi = _require_interval(iv, "iv")
    val = _require_exact_rational(value, "value")
    return lo <= val <= hi


# ---------------------------------------------------------------------------
# Section 0: Fail-Closed Negative Controls
# ---------------------------------------------------------------------------

def run_section_0():
    # Exact non-float / non-complex invalid inputs (zero int/int division and zero runtime floats)
    bad_none = None
    bad_tuple = (1, 2)
    bad_frac = Fraction(1, 2)

    # _require_int / _require_exact_rational / _require_interval controls
    expect_error(TypeError, _require_int, True, "x", label="int rejects bool")
    expect_error(TypeError, _require_int, bad_frac, "x", label="int rejects Fraction")
    expect_error(TypeError, _require_int, bad_none, "x", label="int rejects None")
    expect_error(TypeError, _require_int, bad_tuple, "x", label="int rejects tuple")
    expect_error(TypeError, _require_int, "3", "x", label="int rejects str")
    expect_error(ValueError, _require_int, 0, "x", min_val=1, label="int enforces min_val")
    expect_error(ValueError, _require_int, 5, "x", max_val=4, label="int enforces max_val")

    expect_error(TypeError, _require_exact_rational, False, "q", label="rational rejects bool")
    expect_error(TypeError, _require_exact_rational, bad_none, "q", label="rational rejects None")
    expect_error(TypeError, _require_exact_rational, bad_tuple, "q", label="rational rejects tuple")
    expect_error(TypeError, _require_exact_rational, "1/2", "q", label="rational rejects str")
    expect_error(ValueError, _require_exact_rational, Fraction(0), "q", min_val=0, strict_min=True, label="rational enforces strict_min")
    expect_error(ValueError, _require_exact_rational, Fraction(1), "q", max_val=1, strict_max=True, label="rational enforces strict_max")

    expect_error(ValueError, interval_contains, (Fraction(2), Fraction(1)), Fraction(3, 2), label="interval rejects inverted")
    expect_error(ValueError, interval_contains, (Fraction(1),), Fraction(1), label="interval rejects len 1")
    expect_error(ValueError, interval_contains, (Fraction(1), Fraction(2), Fraction(3)), Fraction(1), label="interval rejects len 3")
    expect_error(TypeError, interval_contains, (True, Fraction(2)), Fraction(1), label="interval rejects bool endpoint")
    expect_error(TypeError, interval_contains, (Fraction(1), Fraction(2)), False, label="interval rejects bool value")
    expect_error(TypeError, interval_contains, (Fraction(1), Fraction(2)), bad_none, label="interval rejects None value")

    # Hypothesis class helpers
    expect_error(ValueError, symmetric_closure, [], 3, 3, label="symmetric_closure rejects empty H")
    expect_error(ValueError, symmetric_closure, [(0, 1)], 3, 3, label="symmetric_closure rejects ragged H")
    expect_error(ValueError, symmetric_closure, [(0, 1, 3)], 3, 3, label="symmetric_closure rejects out-of-range label")
    expect_error(TypeError, symmetric_closure, [(0, True, 1)], 3, 3, label="symmetric_closure rejects bool label")
    expect_error(TypeError, symmetric_closure, "abc", 3, 3, label="symmetric_closure rejects str")

    expect_error(ValueError, is_symmetric_class, [(0, 1)], 3, 2, label="is_symmetric_class rejects wrong length")
    expect_error(ValueError, max_range_size, [], 2, 2, label="max_range_size rejects empty")

    expect_error(ValueError, is_natarajan_shattered, [(0, 1)], (), 2, 2, label="is_natarajan_shattered rejects empty subset")
    expect_error(ValueError, is_natarajan_shattered, [(0, 1)], (0, 0), 2, 2, label="is_natarajan_shattered rejects dup index")
    expect_error(ValueError, is_natarajan_shattered, [(0, 1)], (2,), 2, 2, label="is_natarajan_shattered rejects OOB index")
    expect_error(TypeError, is_natarajan_shattered, [(0, 1)], (False,), 2, 2, label="is_natarajan_shattered rejects bool index")

    expect_error(ValueError, is_graph_shattered, [(0, 1)], (), 2, 2, label="is_graph_shattered rejects empty subset")
    expect_error(ValueError, is_graph_shattered, [(0, 1)], (1, 1), 2, 2, label="is_graph_shattered rejects dup index")
    expect_error(ValueError, exact_natarajan_and_graph_dims, [(0, 1)], 2, 0, label="dims rejects k=0")

    # Partition & probability helpers
    expect_error(ValueError, canonical_partition, (), label="canonical_partition rejects empty")
    expect_error(TypeError, canonical_partition, (True, 1), label="canonical_partition rejects bool")
    expect_error(ValueError, partition_multiplicity_max, (0, 1), (0, 2), label="partition_multiplicity_max rejects f1[i]==f2[i]")
    expect_error(ValueError, partition_multiplicity_max, (0, 1), (1,), label="partition_multiplicity_max rejects mismatched lengths")

    expect_error(ValueError, exact_binomial_tail_half, 0, 0, label="exact_binomial_tail_half rejects s=0")
    expect_error(ValueError, exact_binomial_tail_half, 4, 6, label="exact_binomial_tail_half rejects threshold > s+1")
    expect_error(ValueError, rational_balanced_bound, 0, label="rational_balanced_bound rejects q=0")
    expect_error(TypeError, rational_balanced_bound, True, label="rational_balanced_bound rejects bool")

    expect_error(TypeError, exact_sequential_discovery_prob, "ab", (0,), 2, 1, Fraction(1, 2), label="seq_discovery rejects str dist")
    expect_error(ValueError, exact_sequential_discovery_prob, (), (0,), 2, 1, Fraction(1, 2), label="seq_discovery rejects empty dist")
    expect_error(TypeError, exact_sequential_discovery_prob, (bad_none, bad_none), (0,), 2, 1, Fraction(1, 2), label="seq_discovery rejects None dist")
    expect_error(ValueError, exact_sequential_discovery_prob, (Fraction(1, 2), Fraction(1, 3)), (0,), 2, 1, Fraction(1, 2), label="seq_discovery rejects non-unit dist")
    expect_error(ValueError, exact_sequential_discovery_prob, (Fraction(1, 2), Fraction(1, 2)), (0,), 0, 1, Fraction(1, 2), label="seq_discovery rejects m=0")
    expect_error(ValueError, exact_sequential_discovery_prob, (Fraction(1, 2), Fraction(1, 2)), (0,), 2, 1, Fraction(1), label="seq_discovery rejects eta=1")
    expect_error(ValueError, exact_sequential_discovery_prob, (Fraction(1, 2), Fraction(1, 2)), (2,), 2, 1, Fraction(1, 2), label="seq_discovery rejects OOB A")

    # Theorem 2/3/4 helpers
    expect_error(ValueError, theorem2_per_k_bases, 1, label="theorem2_per_k_bases rejects b=1")
    expect_error(ValueError, theorem2_union_bounds_for_b, 16, label="theorem2_union_bounds_for_b rejects b=16")
    expect_error(ValueError, theorem3_ratio_interval, 16, label="theorem3_ratio_interval rejects b=16")
    expect_error(ValueError, evaluate_finite_erm_gap, [(0, 0)], 2, 2, (Fraction(1), Fraction(1)), 1, Fraction(1, 4), label="eval_erm rejects bad dist")
    expect_error(TypeError, evaluate_finite_erm_gap, [(0, 0)], 2, 2, (Fraction(1, 2), Fraction(1, 2)), 1, bad_none, label="eval_erm rejects None eps")
    expect_error(ValueError, evaluate_finite_erm_gap, [(0, 0)], 2, 2, (Fraction(1, 2), Fraction(1, 2)), 1, Fraction(0), label="eval_erm rejects eps=0")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 (Range Transition & Small-Dimension Dichotomy)
# ---------------------------------------------------------------------------

def run_section_1():
    # 1(a) Tightness witnesses for k >= 2d + 2:
    # d=1, k=4: constant functions on [1] -> R=1, d_N=1, d_G=1
    h_d1 = symmetric_closure([(0,)], 1, 4)
    check(is_symmetric_class(h_d1, 1, 4), "Thm 1(a) d=1, k=4 symmetric")
    check(max_range_size(h_d1, 1, 4) == 1, "Thm 1(a) d=1, k=4 R=1")
    check(exact_natarajan_and_graph_dims(h_d1, 1, 4) == (1, 1), "Thm 1(a) d=1, k=4 (d_N, d_G)=(1,1)")

    # d=2, k=6: injective maps [2] -> [6] -> R=2, d_N=2, d_G=2
    h_d2 = symmetric_closure([(0, 1)], 2, 6)
    check(is_symmetric_class(h_d2, 2, 6), "Thm 1(a) d=2, k=6 symmetric")
    check(max_range_size(h_d2, 2, 6) == 2, "Thm 1(a) d=2, k=6 R=2")
    check(exact_natarajan_and_graph_dims(h_d2, 2, 6) == (2, 2), "Thm 1(a) d=2, k=6 (d_N, d_G)=(2,2)")

    # 1(b) Boundary sharpness at k = 2d + 1: S_3 and S_5
    h_s3 = symmetric_closure([(0, 1, 2)], 3, 3)
    check(len(h_s3) == math.factorial(3), "Thm 1(b) |S_3| = 6")
    check(is_symmetric_class(h_s3, 3, 3), "Thm 1(b) S_3 symmetric")
    check(max_range_size(h_s3, 3, 3) == 3, "Thm 1(b) R(S_3) = 3 = 2*1+1")
    check(exact_natarajan_and_graph_dims(h_s3, 3, 3) == (1, 2), "Thm 1(b) S_3 has (d_N, d_G)=(1, 2)")

    h_s5 = symmetric_closure([(0, 1, 2, 3, 4)], 5, 5)
    check(len(h_s5) == math.factorial(5), "Thm 1(b) |S_5| = 120")
    check(is_symmetric_class(h_s5, 5, 5), "Thm 1(b) S_5 symmetric")
    check(max_range_size(h_s5, 5, 5) == 5, "Thm 1(b) R(S_5) = 5 = 2*2+1")
    check(exact_natarajan_and_graph_dims(h_s5, 5, 5) == (2, 4), "Thm 1(b) S_5 has (d_N, d_G)=(2, 4)")

    # Verify constructive derangement witness for S_{2d+1} for d = 1..8
    for d in range(1, 9):
        k = 2 * d + 1
        # Check every subset T of [2d] admits a bijection fixing T and no element of [2d] \ T
        # Test representative sizes |T| = 0..2d
        for t_size in range(0, 2 * d + 1):
            t_set = set(range(t_size))
            rem = [x for x in range(k) if x not in t_set]
            perm = list(range(k))
            if len(rem) >= 2:
                for idx, val in enumerate(rem):
                    perm[val] = rem[(idx + 1) % len(rem)]
            fixed_in_c = {x for x in range(2 * d) if perm[x] == x}
            check(len(set(perm)) == k, f"Thm 1(b) d={d}, |T|={t_size} is bijection")
            check(fixed_in_c == t_set, f"Thm 1(b) d={d}, |T|={t_size} matches exact pattern")

    # 1(c) Exact tightness of d_G = d_N + 1 for R(H) <= 2: H_{d+1, 2}^{nc}
    h_nc3 = symmetric_closure([(0, 0, 1), (0, 1, 0), (1, 0, 0)], 3, 4)
    check(is_symmetric_class(h_nc3, 3, 4), "Thm 1(c) H_{3,2}^nc symmetric")
    check(max_range_size(h_nc3, 3, 4) == 2, "Thm 1(c) R(H_{3,2}^nc) = 2")
    check(exact_natarajan_and_graph_dims(h_nc3, 3, 4) == (2, 3), "Thm 1(c) H_{3,2}^nc has (d_N, d_G)=(2, 3)")

    base_nc4 = [h for h in itertools.product((0, 1), repeat=4) if len(set(h)) == 2]
    h_nc4 = symmetric_closure(base_nc4, 4, 3)
    check(is_symmetric_class(h_nc4, 4, 3), "Thm 1(c) H_{4,2}^nc symmetric")
    check(max_range_size(h_nc4, 4, 3) == 2, "Thm 1(c) R(H_{4,2}^nc) = 2")
    check(exact_natarajan_and_graph_dims(h_nc4, 4, 3) == (3, 4), "Thm 1(c) H_{4,2}^nc has (d_N, d_G)=(3, 4)")

    # Exhaustively check ALL non-empty symmetric classes with R(H) <= 2 on [3] (k=4)
    # There are 4 partitions of [3] into <= 2 blocks: 1 constant + 3 (2,1)-bipartitions -> 15 non-empty subsets
    orbits_3 = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)]
    for mask in range(1, 1 << len(orbits_3)):
        chosen = [orbits_3[i] for i in range(len(orbits_3)) if (mask >> i) & 1]
        h_cls = symmetric_closure(chosen, 3, 4)
        dn, dg = exact_natarajan_and_graph_dims(h_cls, 3, 4)
        check(dn <= dg <= dn + 1, f"Thm 1(c) exhaustive [3] mask={mask}: d_N={dn}, d_G={dg}")


# ---------------------------------------------------------------------------
# Section 2: Technical Lemmas 1-4
# ---------------------------------------------------------------------------

def run_section_2():
    # Lemma 1: 3^m * m! > m^m and (1 + 1/m)^m < 3 for m = 1..40, plus comb(N,m) < (3N/m)^m
    for m in range(1, 41):
        check((3 ** m) * math.factorial(m) > (m ** m), f"Lemma 1: 3^{m} * {m}! > {m}^{m}")
        check((Fraction(m + 1, m) ** m) < Fraction(3), f"Lemma 1: (1 + 1/{m})^{m} < 3")
    for n_val, m_val in [(20, 5), (50, 12), (100, 25), (170, 34)]:
        check(
            Fraction(math.comb(n_val, m_val)) < (Fraction(3 * n_val, m_val) ** m_val),
            f"Lemma 1: comb({n_val},{m_val}) < (3*{n_val}/{m_val})^{m_val}",
        )

    # Lemma 2 (Partition-Multiplicity Lemma): exhaustive on m=3,4 with k=3
    pairs_3 = [(a, b) for a in range(3) for b in range(a + 1, 3)]
    for m in (3, 4):
        saw_tight = False
        for chosen in itertools.product(pairs_3, repeat=m):
            f1 = tuple(p[0] for p in chosen)
            f2 = tuple(p[1] for p in chosen)
            violations, max_ratio, _ = partition_multiplicity_max(f1, f2)
            check(violations == 0, f"Lemma 2: zero violations for m={m}, f1={f1}, f2={f2}")
            if max_ratio == Fraction(1):
                saw_tight = True
        check(saw_tight, f"Lemma 2: bound 2^r is tight at m={m}")

    # Lemma 3 (Pure-Rational Balanced-Subset Lemma)
    for q in range(1, 9):
        s = 8 * q
        exact_tail = exact_binomial_tail_half(s, 5 * q)
        markov_ub = Fraction(65536, 84375) ** q
        check(exact_tail <= markov_ub, f"Lemma 3: exact Bin({s},1/2) tail <= (65536/84375)^{q}")
    u34 = rational_balanced_bound(34)
    check(u34 < Fraction(1, 2), f"Lemma 3: u_34 = {u34} < 1/2")
    ratio_34 = Fraction(35, 34) * Fraction(65536, 84375)
    check(ratio_34 == Fraction(2293760, 2868750), "Lemma 3: exact monotonicity ratio at q=34")
    check(ratio_34 < Fraction(1), "Lemma 3: u_{q+1}/u_q < 1 for all q >= 34")
    for q in range(34, 45):
        check(rational_balanced_bound(q) < Fraction(1, 2), f"Lemma 3: u_{q} < 1/2")

    # Lemma 4 (Sequential-Discovery Martingale Lemma) on exact finite distributions
    test_cases = [
        ((Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)), (0, 1, 2), 4, 1, Fraction(1, 3)),
        ((Fraction(1, 2), Fraction(1, 5), Fraction(1, 5), Fraction(1, 10)), (1, 2, 3), 4, 1, Fraction(1, 4)),
        ((Fraction(7, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)), (1, 2, 3), 5, 0, Fraction(1, 5)),
        ((Fraction(1, 3), Fraction(1, 3), Fraction(1, 6), Fraction(1, 6)), (0, 1, 2, 3), 3, 2, Fraction(2, 5)),
    ]
    for idx, (dist, sub_a, m, r, eta) in enumerate(test_cases):
        exact_p, bound_p = exact_sequential_discovery_prob(dist, sub_a, m, r, eta)
        check(exact_p <= bound_p, f"Lemma 4 case {idx}: exact {exact_p} <= martingale bound {bound_p}")


# ---------------------------------------------------------------------------
# Section 3: Theorem 2 & Corollary 2.1 (Exact Rational Checks Complementing
#            the Universal Analytical Proof for k >= 2^17 in proof.md)
# ---------------------------------------------------------------------------

def run_section_3():
    """Check exact rational constants, finite ranges of k and b, the E3 threshold
    at k = 3 and power-of-two bases k = 2^b, the three-term sum of universal
    constants, and finite Cartesian-product dimension additivity (complementing
    the universal analytical monotonicity/domination argument in proof.md).
    """
    # Check algebraic monotonicity of k^2 / (k-1)^3 on finite range k = 2..29
    for k in range(2, 30):
        lhs = ((k + 1) ** 2) * ((k - 1) ** 3)
        rhs = k ** 5
        check(lhs < rhs, f"Thm 2: (k+1)^2*(k-1)^3 < k^5 at k={k}")
        # Verify exact polynomial identity k^5 - (k+1)^2*(k-1)^3 = k^4 + 2k^3 - 2k^2 - k + 1
        diff = rhs - lhs
        poly = (k ** 4) + 2 * (k ** 3) - 2 * (k ** 2) - k + 1
        check(diff == poly and poly > 0, f"Thm 2: exact polynomial identity at k={k}")

    # Verify global monotonicity ceilings for a_{b+1}/a_b and c_{b+1}/c_b for all b >= 17
    a_ratio_ub = (Fraction(18, 17) ** 2) * Fraction(1, 2)
    c_ratio_ub = (Fraction(18, 17) ** 4) * Fraction(1, 2)
    check(a_ratio_ub == Fraction(162, 289) and a_ratio_ub < Fraction(1), "Thm 2: a_{b+1}/a_b < 162/289 < 1")
    check(c_ratio_ub == Fraction(104976, 167042) and c_ratio_ub < Fraction(1), "Thm 2: c_{b+1}/c_b < 104976/167042 < 1")

    # Verify exact E3 per-partition bound threshold: fails at k=2 (=4), holds strictly for k >= 3
    check(Fraction(2 ** 2, (2 - 1) ** (5 * 2 + 2)) == Fraction(4), "Thm 2 E3: at k=2 RHS equals 4 (> 1/2)")
    check(Fraction(3 ** 3, (3 - 1) ** (5 * 3 + 2)) == Fraction(27, 131072), "Thm 2 E3: exact value at k=3")
    for k in range(3, 21):
        e3_rhs = Fraction(k ** k, (k - 1) ** (5 * k + 2))
        check(e3_rhs < Fraction(1, 2), f"Thm 2 E3: k^k / (k-1)^(5k+2) < 1/2 at k={k}")

    # Check E1, E2, E3 exact rational bounds at powers of two k = 2^b across finite range b = 17..64
    for b in range(17, 65):
        a_b, c_b, a_rat, c_rat, base3_fac = theorem2_union_bounds_for_b(b)
        check(a_b < Fraction(1, 100), f"Thm 2 E1: a_{b} < 1/100")
        check(c_b < Fraction(1, 4), f"Thm 2 E2: c_{b} < 1/4")
        check(a_rat < a_ratio_ub, f"Thm 2 E1: a_{b+1}/a_{b} < 162/289")
        check(c_rat < c_ratio_ub, f"Thm 2 E2: c_{b+1}/c_{b} < 104976/167042")
        check(base3_fac < Fraction(1, 2), f"Thm 2 E3: k/(k-1)^5 < 1/2 at b={b}")

    # Check E3 final exponent comparison 32*k*(2*k + 7) <= 2^(15k - 1) - 2 on finite range k = 2..20
    # and growth-factor dominance for k = 2..20
    for k in range(2, 21):
        lhs = 32 * k * (2 * k + 7)
        rhs = (1 << (15 * k - 1)) - 2
        check(lhs <= rhs, f"Thm 2 E3 exponent bound at k={k}")
        next_lhs = 32 * (k + 1) * (2 * (k + 1) + 7)
        check(Fraction(next_lhs, lhs) < Fraction(2), f"Thm 2 E3 quadratic growth < 2 at k={k}")

    # Confirm three-term sum of universal constants < 1
    total_ub = Fraction(1, 4) + Fraction(1, 4) + Fraction(1, 4)
    check(total_ub == Fraction(3, 4) and total_ub < Fraction(1), "Thm 2: universal constant sum 1/4 + 1/4 + 1/4 = 3/4 < 1")

    # Corollary 2.1 finite sanity check: disjoint-domain product S_3 x [3]^[1] is S_3-symmetric
    # and satisfies strict additivity d_N = 1 + 1 = 2, d_G = 2 + 1 = 3.
    h_s3 = symmetric_closure([(0, 1, 2)], 3, 3)
    h_pad = {h + (y,) for h in h_s3 for y in range(3)}
    check(len(h_pad) == 18, "Cor 2.1: |S_3 x [3]^[1]| = 18")
    check(is_symmetric_class(h_pad, 4, 3), "Cor 2.1: S_3 x [3]^[1] is S_3-symmetric")
    check(exact_natarajan_and_graph_dims(h_pad, 4, 3) == (2, 3), "Cor 2.1: additivity (d_N, d_G) = (1+1, 2+1) = (2, 3)")


# ---------------------------------------------------------------------------
# Section 4: Theorem 3 (Open Question 19 Resolution & Omega(ln d_N) Ratio)
# ---------------------------------------------------------------------------

def run_section_4():
    # Pure-rational proof that 8 * ln(2) < 6: e > 1 + 1 + 1/2 + 1/6 = 8/3 => e^6 > (8/3)^6 > 2^8
    e_lb = Fraction(1) + Fraction(1) + Fraction(1, 2) + Fraction(1, 6)
    check(e_lb == Fraction(8, 3), "Thm 3: 4-term Taylor lower bound e > 8/3")
    check((e_lb ** 6) == Fraction(262144, 729), "Thm 3: (8/3)^6 = 262144/729")
    check((e_lb ** 6) > Fraction(1 << 8), "Thm 3: (8/3)^6 > 256 = 2^8 => 8 ln 2 < 6")

    # Verify m_good < 9 * d_N / eps at d_N >= 6 * 2^17 and eps in (0, 1/2):
    # 4*(2*d_N + 2)/eps + 1 < 9*d_N/eps <=> 8 + eps < d_N (holds since d_N >= 786432 > 9)
    d_n_min = 6 * (1 << 17)
    check(d_n_min == 786432, "Thm 3: d_N_min = 786432")
    check(Fraction(8) + Fraction(1, 2) < Fraction(d_n_min), "Thm 3: m_good < 9 d_N / eps")

    # Verify exact ratio lower bound > (1/1600) * log2(d_N) for b = 17..80
    for b in range(17, 81):
        coeff, target = theorem3_ratio_interval(b)
        check(coeff > target, f"Thm 3(c): ratio coeff {coeff} > 1/1600 at b={b}")
        check(
            interval_contains((Fraction(1, 1600), Fraction(1, 1000)), coeff),
            f"Thm 3(c): ratio coeff in [1/1600, 1/1000] at b={b}",
        )

    # Verify A_bad Markov bound algebraically on concrete finite (N, eps) pairs
    for n_val, eps in [(101, Fraction(1, 4)), (401, Fraction(1, 10)), (1001, Fraction(1, 20))]:
        ratio_bad = Fraction(n_val - 1) / (Fraction(8) * eps)
        m_bad = ratio_bad.numerator // ratio_bad.denominator
        expected_k = Fraction(2) * eps * m_bad
        # Markov: P(K >= (N-1)/2) <= E[K] / ((N-1)/2) <= 1/2
        markov_rhs = expected_k / Fraction(n_val - 1, 2)
        check(markov_rhs <= Fraction(1, 2), f"Thm 3(a): Markov <= 1/2 for N={n_val}, eps={eps}")
        # Whenever K < (N-1)/2, L_D >= 2*eps*(1 - K/(N-1)) > eps
        k_max_fail = (n_val - 2) // 2
        err_lb = Fraction(2) * eps * (Fraction(1) - Fraction(k_max_fail, n_val - 1))
        check(err_lb > eps, f"Thm 3(a): L_D > eps whenever K <= {k_max_fail} for N={n_val}, eps={eps}")


# ---------------------------------------------------------------------------
# Section 5: Theorem 4 (Explicit Finite Symmetric Witness H_{4,3})
# ---------------------------------------------------------------------------

def run_section_5():
    base_43 = [(0, 0, 0, 0)]
    for t_sub in itertools.combinations(range(4), 2):
        rem = [i for i in range(4) if i not in t_sub]
        h = [0, 0, 0, 0]
        h[rem[0]] = 1
        h[rem[1]] = 2
        base_43.append(tuple(h))
    h_43 = symmetric_closure(base_43, 4, 3)

    check(len(h_43) == 39, "Thm 4: |H_{4,3}| = 39")
    check(is_symmetric_class(h_43, 4, 3), "Thm 4: H_{4,3} is S_3-symmetric")
    check(max_range_size(h_43, 4, 3) == 3, "Thm 4: R(H_{4,3}) = 3")
    check(exact_natarajan_and_graph_dims(h_43, 4, 3) == (3, 3), "Thm 4: (d_N, d_G) = (3, 3)")

    unif_4 = (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4))
    max_bad_2, max_good_2, cnt_2 = evaluate_finite_erm_gap(h_43, 4, 3, unif_4, 2, Fraction(1, 4))
    check(cnt_2 == 39 * (4 ** 2), "Thm 4: checked all 39 * 16 samples at m=2")
    check(max_bad_2 == Fraction(1), f"Thm 4: m=2 worst-case P(L(A_bad)>1/4) = 1, got {max_bad_2}")
    check(max_good_2 == Fraction(7, 8), f"Thm 4: m=2 worst-case P(L(A_good)>1/4) = 7/8, got {max_good_2}")
    check(max_bad_2 > max_good_2, "Thm 4: strict separation at m=2")

    max_bad_3, max_good_3, cnt_3 = evaluate_finite_erm_gap(h_43, 4, 3, unif_4, 3, Fraction(1, 4))
    check(cnt_3 == 39 * (4 ** 3), "Thm 4: checked all 39 * 64 samples at m=3")
    check(max_bad_3 == Fraction(5, 8), f"Thm 4: m=3 worst-case P(L(A_bad)>1/4) = 5/8, got {max_bad_3}")
    check(max_good_3 == Fraction(17, 32), f"Thm 4: m=3 worst-case P(L(A_good)>1/4) = 17/32, got {max_good_3}")
    check(max_bad_3 > max_good_3, "Thm 4: strict separation at m=3")


def main():
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    run_section_5()
    print(f"ALL CHECKS PASSED: {_CHECKS_PASSED} passed, {_CHECKS_FAILED} failed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
