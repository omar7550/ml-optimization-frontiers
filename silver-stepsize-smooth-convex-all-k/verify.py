"""Exact Q(sqrt(2)) coefficient, rank, and witness checks.

Run with: uv run --no-project --python 3.12 --with sympy python -I verify.py
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache

from sympy import QQ, sqrt

FIELD = QQ.algebraic_field(sqrt(2))
ZERO, ONE = FIELD.zero, FIELD.one
A = FIELD.from_sympy(sqrt(2) - 1)
RHO = A**-1
HALF = ONE / 2
STAR = -1


def check(cond, message):
    if not cond:
        raise RuntimeError(message)


@cache
def nonnegative(value):
    return bool(FIELD.to_sympy(value).is_nonnegative)


def unit(index):
    return {index: ONE}


def combine(*terms):
    result = defaultdict(lambda: ZERO)
    for scale, vector in terms:
        for i, x in vector.items():
            result[i] += scale * x
    return {i: x for i, x in result.items() if x}


def step(i):
    return ONE + RHO ** ((i & -i).bit_length() - 2)


def positions(n):
    points = [unit(0)]
    for i in range(1, n + 1):
        points.append(combine((ONE, points[-1]), (-step(i), unit(i))))
    return points


@dataclass
class Certificate:
    n: int
    tau: object
    edges: dict
    squares: list


def add_prefix(edges, k, coefficient):
    """Unrolled GSW Lemma 15. Our interpolation slack is half of their Q."""
    for i in range(2**k - 1):
        edges[STAR, i] += 2 * coefficient * step(i + 1)
    for level in range(1, k + 1):
        width = 2**level
        for block in range(2 ** (k - level)):
            left = block * width
            mid, end = left + width // 2 - 1, left + width - 1
            weight = 2 * coefficient * RHO ** (1 + 2 * block.bit_count())
            edges[mid, end] += weight
            edges[end, mid] += weight * RHO ** (level - 2)
            for i in range(mid + 1, end):
                edges[mid, i] += weight * step(i + 1)
                edges[end, i] += weight * step(i + 1)


def empty():
    return Certificate(
        0, HALF, {(STAR, 0): ONE}, [(HALF, combine((ONE, unit(0)), (-ONE, unit(1))))]
    )


def one_step():
    h = step(1)
    tau = ONE / (4 * h + 2)
    return Certificate(
        1,
        tau,
        {(STAR, 0): HALF, (STAR, 1): HALF, (0, 1): HALF},
        [
            (tau, {0: ONE, 1: -h - HALF, 2: -h - HALF}),
            ((3 * HALF - h) / 4, {1: ONE, 2: -ONE}),
        ],
    )


def dyadic_minus_one(j):
    n, q = 2**j - 1, RHO**j
    tau = ONE / (4 * q - 2)
    edges = defaultdict(lambda: ZERO)
    add_prefix(edges, j, tau)
    edges[STAR, n] += 2 * q * tau
    row = combine((ONE, positions(n)[-1]), (-q, unit(n + 1)))
    return Certificate(n, tau, dict(edges), [(tau, row)])


def lift(k, suffix, *, single_square=False):
    size, eta = 2**k, A**k
    check(suffix.n < size, f"suffix length {suffix.n} >= block size {size}")
    m = size - 1
    t, tau = A / eta, suffix.tau
    rate = A**2 * tau
    mass = ONE + sum((v for (i, j), v in suffix.edges.items() if j == STAR), ZERO)
    deficit = mass - 2 * rate / eta
    b = deficit / (mass + 2 * tau * t) if nonnegative(deficit) else ZERO
    if single_square:
        b = A
    if not nonnegative(A - b):
        raise ValueError("lifting condition fails")
    edges = defaultdict(lambda: ZERO)
    add_prefix(edges, k, rate)
    for (i, j), weight in suffix.edges.items():
        if i == STAR:
            edges[m, size + j] += (ONE - b) * weight
            edges[STAR, size + j] += b * weight
        elif j == STAR:
            edges[size + i, STAR] += weight
        else:
            edges[size + i, size + j] += weight
    edges[STAR, m] += 2 * (rate + tau * b * t)
    incoming = 2 * rate / eta + 2 * tau * b * t - mass * (ONE - b)
    if not nonnegative(incoming):
        raise ValueError("insufficient incoming mass")
    edges[m, STAR] += incoming
    p = combine((ONE, positions(m)[-1]), (-ONE, unit(m + 1)))
    start = combine((b, p), (-t, unit(m + 1)))
    squares = [(rate - tau * b * b, p)]
    for d, row in suffix.squares:
        moved = [(v, unit(size + i) if i else start) for i, v in row.items()]
        squares.append((d, combine(*moved)))
    return Certificate(
        size + suffix.n,
        rate,
        {e: v for e, v in edges.items() if v},
        [(d, row) for d, row in squares if d],
    )


def check_identity(cert):
    """Expand tau ||x0||^2 - f_N - sum lambda Q - sum d ||ell||^2."""
    n = cert.n
    x = dict(enumerate(positions(n)))
    grad = {i: unit(i + 1) for i in range(n + 1)}
    x[STAR], grad[STAR] = {}, {}
    linear = defaultdict(lambda: ZERO, {n: -ONE})
    gram = defaultdict(lambda: ZERO, {(0, 0): cert.tau})

    def product(scale, v, w):
        for i, vi in v.items():
            for j, wj in w.items():
                gram[min(i, j), max(i, j)] += scale * vi * wj

    for (i, j), weight in cert.edges.items():
        check(nonnegative(weight), f"negative edge weight on ({i}, {j}) at n={n}")
        linear[i] -= weight
        linear[j] += weight
        product(weight, grad[j], combine((ONE, x[i]), (-ONE, x[j])))
        dg = combine((ONE, grad[i]), (-ONE, grad[j]))
        product(weight / 2, dg, dg)
    for d, row in cert.squares:
        check(bool(d) and nonnegative(d), f"non-positive square weight at n={n}")
        product(-d, row, row)
    check(
        all(not v for i, v in linear.items() if i != STAR),
        f"nonzero function-value residual at n={n}",
    )
    check(not any(gram.values()), f"nonzero Gram residual at n={n}")
    # Rank of the explicit square rows, by independent elimination.
    pivots = {}
    for _, row in cert.squares:
        row = dict(row)
        while row:
            pivot = min(row)
            if pivot not in pivots:
                pivots[pivot] = combine((ONE / row[pivot], row))
                break
            row = combine((ONE, row), (-row[pivot], pivots[pivot]))
    check(
        len(pivots) == len(cert.squares),
        f"square rows linearly dependent at n={n}: {len(pivots)} != {len(cert.squares)}",
    )
    return len(pivots)


def check_witness(cert, odd):
    if not odd:
        x = ONE
        for i in range(1, cert.n + 1):
            x *= ONE - step(i)
        check(x * x / 2 == cert.tau, f"quadratic witness mismatch at n={cert.n}")
        return
    size = 1 << (cert.n.bit_length() - 1)
    t = step(size) - 1
    suffix_sum = sum((step(i) for i in range(size + 1, cert.n + 1)), ZERO)
    delta = t / (ONE + 2 * suffix_sum)
    x0 = ONE + sum((step(i) for i in range(1, size)), ZERO)
    x = x0
    for i in range(1, cert.n + 1):
        g = ONE if nonnegative(x - ONE) else (-delta if nonnegative(-delta - x) else x)
        x -= step(i) * g
    check(nonnegative(-delta - x), f"Huber witness left linear branch at n={cert.n}")
    check(
        -delta * x - delta * delta / 2 == cert.tau * x0 * x0,
        f"Huber witness value mismatch at n={cert.n}",
    )


def main():
    expanded_count = 0
    for k in range(1, 6):
        cert = lift(k, empty())
        rank = check_identity(cert)
        expanded_count += 1
        check_witness(cert, False)
        print(f"n={cert.n:3} power      rank={rank} exact")
        if k < 3:
            continue
        cert = lift(k, one_step())
        rank = check_identity(cert)
        expanded_count += 1
        check_witness(cert, True)
        print(f"n={cert.n:3} offset 1   rank={rank} exact")
        for j in range(1, k):
            cert = lift(k, lift(j, empty()))
            rank = check_identity(cert)
            expanded_count += 1
            check_witness(cert, False)
            print(f"n={cert.n:3} two bits   rank={rank} exact")
    for k, j in [(4, 2), (5, 2), (5, 3)]:
        cert = lift(k, dyadic_minus_one(j))
        rank = check_identity(cert)
        expanded_count += 1
        check_witness(cert, True)
        print(f"n={cert.n:3} Huber tail rank={rank} exact")
    for k in range(1, 6):
        cert = lift(k, empty(), single_square=True)
        check(check_identity(cert) == 1, f"expected rank 1 at k={k}")
        expanded_count += 1
        check_witness(cert, False)
        if k >= 3:
            for j in range(1, k - 1):
                cert = lift(k, dyadic_minus_one(j), single_square=True)
                check(check_identity(cert) == 1, f"expected rank 1 at k={k}, j={j}")
                expanded_count += 1
                check_witness(cert, True)
            for j in range(1, k):
                separated = k >= j + 2
                inner = lift(j, empty(), single_square=separated)
                cert = lift(k, inner, single_square=True)
                expected_rank = 1 if separated else 2
                check(
                    check_identity(cert) == expected_rank,
                    f"expected rank {expected_rank} at k={k}, j={j}",
                )
                expanded_count += 1
                check_witness(cert, False)
        print(f"k={k} reduced-rank constructions exact")
    for bits in [(1, 3, 5), (2, 4, 5), (1, 4, 5)]:
        cert = empty()
        for k in bits:
            cert = lift(k, cert)
        rank = check_identity(cert)
        expanded_count += 1
        check_witness(cert, False)
        print(f"n={cert.n:3} many bits  rank={rank} exact")
    # Exhaust all 63 nonempty bit patterns on positions 1 through 6,
    # expanding every accepted certificate (coefficients, signs, rank, and witness).
    accepted, rejected = 0, 0
    for mask in range(1, 64):
        bits = [k for k in range(1, 7) if mask & (1 << (k - 1))]
        cert, least = empty(), 0
        for count, k in enumerate(bits, 1):
            exponent = 2 * count - k
            if exponent > least + 1:
                try:
                    lift(k, cert)
                except ValueError:
                    rejected += 1
                    break
                raise RuntimeError("binary condition and transfer disagree")
            least = min(least, exponent)
            cert = lift(k, cert)
            check(
                cert.tau == A ** (2 * count) / 2,
                f"unexpected tau at mask={mask} count={count}",
            )
            mass = ONE + sum((w for (i, j), w in cert.edges.items() if j == STAR), ZERO)
            check(mass == A**least, f"unexpected mass at mask={mask} count={count}")
        else:
            check_identity(cert)
            expanded_count += 1
            check_witness(cert, False)
            accepted += 1
    check(
        accepted == 32 and rejected == 31,
        f"unexpected mask counts: accepted={accepted}, rejected={rejected}",
    )
    print(
        f"binary criterion sweep (positions 1..6): accepted={accepted} (all certificates expanded & witness-checked), rejected={rejected}"
    )
    # Explicit rank-5 replay at n = 170 = 2 + 8 + 32 + 128.
    cert170 = empty()
    for k in (1, 3, 5, 7):
        cert170 = lift(k, cert170)
    check(cert170.n == 170 and cert170.tau == A**8 / 2, "unexpected n=170 certificate")
    rank170 = check_identity(cert170)
    expanded_count += 1
    check(rank170 == 5, f"expected rank 5 at n=170, got {rank170}")
    check_witness(cert170, False)
    print(f"n={cert170.n:3} rank-5 replay exact (tau=a^8/2)")
    try:
        lift(2, lift(1, empty()))
    except ValueError:
        gap = ONE / (4 * sum((step(i) for i in range(1, 7)), ZERO) + 2) - A**4 / 2
        check(bool(gap) and nonnegative(gap), "n=6 Huber gap failed")
    else:
        raise RuntimeError("n=6 unexpectedly admitted")
    print(f"ALL CHECKS PASSED ({expanded_count} certificates fully expanded in Q(sqrt(2))).")


if __name__ == "__main__":
    main()
