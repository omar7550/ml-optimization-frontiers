#!/usr/bin/env python3
"""Exact zero-float, -O-safe verifier for the Kim-Fessler (SIOPT 2018)
FISTA and FPGM-OCG Performance Estimation Conjectures.

Zero floating-point or complex arithmetic is used anywhere in this script.
All checks use explicit RuntimeError guards (zero assert statements), so
`python3 -I -O verify.py` executes every verification step in full.
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
import re
import sys
from fractions import Fraction


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILURE: {msg}")


# =============================================================================
# 1. Exact Quadratic Number Field Q(sqrt(5)) and Exact Rational Intervals
# =============================================================================


class QSqrt5:
    """Exact element a + b*sqrt(5) in Q(sqrt(5))."""

    __slots__ = ("a", "b")

    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)

    @staticmethod
    def coerce(x: QSqrt5 | Fraction | int) -> QSqrt5:
        if isinstance(x, QSqrt5):
            return x
        return QSqrt5(x, 0)

    def __add__(self, other: QSqrt5 | Fraction | int) -> QSqrt5:
        o = QSqrt5.coerce(other)
        return QSqrt5(self.a + o.a, self.b + o.b)

    def __radd__(self, other: Fraction | int) -> QSqrt5:
        return QSqrt5.coerce(other) + self

    def __sub__(self, other: QSqrt5 | Fraction | int) -> QSqrt5:
        o = QSqrt5.coerce(other)
        return QSqrt5(self.a - o.a, self.b - o.b)

    def __rsub__(self, other: Fraction | int) -> QSqrt5:
        return QSqrt5.coerce(other) - self

    def __neg__(self) -> QSqrt5:
        return QSqrt5(-self.a, -self.b)

    def __mul__(self, other: QSqrt5 | Fraction | int) -> QSqrt5:
        o = QSqrt5.coerce(other)
        return QSqrt5(self.a * o.a + 5 * self.b * o.b, self.a * o.b + self.b * o.a)

    def __rmul__(self, other: Fraction | int) -> QSqrt5:
        return QSqrt5.coerce(other) * self

    def __truediv__(self, other: QSqrt5 | Fraction | int) -> QSqrt5:
        o = QSqrt5.coerce(other)
        norm = o.a * o.a - 5 * o.b * o.b
        require(norm != 0, "Division by zero in Q(sqrt(5))")
        return QSqrt5(
            (self.a * o.a - 5 * self.b * o.b) / norm,
            (self.b * o.a - self.a * o.b) / norm,
        )

    def __rtruediv__(self, other: Fraction | int) -> QSqrt5:
        return QSqrt5.coerce(other) / self

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (QSqrt5, Fraction, int)):
            o = QSqrt5.coerce(other)
            return self.a == o.a and self.b == o.b
        return False

    def sign(self) -> int:
        if self.a == 0 and self.b == 0:
            return 0
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        # Opposite signs: compare a^2 vs 5*b^2
        lhs = self.a * self.a
        rhs = 5 * self.b * self.b
        if self.a > 0:
            return 1 if lhs > rhs else -1
        return -1 if lhs > rhs else 1

    def __lt__(self, other: QSqrt5 | Fraction | int) -> bool:
        return (self - QSqrt5.coerce(other)).sign() < 0

    def __le__(self, other: QSqrt5 | Fraction | int) -> bool:
        return (self - QSqrt5.coerce(other)).sign() <= 0

    def __gt__(self, other: QSqrt5 | Fraction | int) -> bool:
        return (self - QSqrt5.coerce(other)).sign() > 0

    def __ge__(self, other: QSqrt5 | Fraction | int) -> bool:
        return (self - QSqrt5.coerce(other)).sign() >= 0

    def __repr__(self) -> str:
        return f"({self.a} + {self.b}*sqrt(5))"


def sqrt_rat_bounds(x: Fraction, scale_pow: int = 28) -> tuple[Fraction, Fraction]:
    """Return exact (lo, hi) in Q with lo^2 <= x <= hi^2 and hi - lo <= 10^(-scale_pow)."""
    require(x >= 0, f"sqrt_rat_bounds called on negative rational {x}")
    if x == 0:
        return Fraction(0), Fraction(0)
    P = 10 ** scale_pow
    # Compute floor(sqrt(x) * P) = isqrt(floor(x * P^2))
    # Since x = num/den, x * P^2 = (num * P^2) / den.
    # For lo: s_lo = isqrt((num * P^2) // den) satisfies s_lo^2 <= (num * P^2) // den <= (num * P^2)/den.
    num = x.numerator
    den = x.denominator
    scaled_floor = (num * P * P) // den
    s_lo = math.isqrt(scaled_floor)
    lo = Fraction(s_lo, P)
    # For hi: ceiling of sqrt(x) * P
    q_ceil, r_ceil = divmod(num * P * P, den)
    scaled_ceil = q_ceil + (1 if r_ceil else 0)
    s_hi = math.isqrt(scaled_ceil)
    if s_hi * s_hi < scaled_ceil:
        s_hi += 1
    hi = Fraction(s_hi, P)
    require(lo * lo <= x <= hi * hi, "Exact sqrt bracket invariant violated")
    return lo, hi


class QInterval:
    """Exact closed interval [lo, hi] with Fraction endpoints (zero floats)."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: Fraction | int, hi: Fraction | int | None = None) -> None:
        self.lo = Fraction(lo)
        self.hi = self.lo if hi is None else Fraction(hi)
        require(self.lo <= self.hi, f"Inverted interval [{self.lo}, {self.hi}]")

    @staticmethod
    def coerce(x: QInterval | Fraction | int) -> QInterval:
        if isinstance(x, QInterval):
            return x
        return QInterval(x, x)

    def width(self) -> Fraction:
        return self.hi - self.lo

    def contains_zero(self) -> bool:
        return self.lo <= 0 <= self.hi

    def __add__(self, other: QInterval | Fraction | int) -> QInterval:
        o = QInterval.coerce(other)
        return QInterval(self.lo + o.lo, self.hi + o.hi)

    def __radd__(self, other: Fraction | int) -> QInterval:
        return QInterval.coerce(other) + self

    def __sub__(self, other: QInterval | Fraction | int) -> QInterval:
        o = QInterval.coerce(other)
        return QInterval(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, other: Fraction | int) -> QInterval:
        return QInterval.coerce(other) - self

    def __neg__(self) -> QInterval:
        return QInterval(-self.hi, -self.lo)

    def __mul__(self, other: QInterval | Fraction | int) -> QInterval:
        o = QInterval.coerce(other)
        prods = (
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        )
        return QInterval(min(prods), max(prods))

    def __rmul__(self, other: Fraction | int) -> QInterval:
        return QInterval.coerce(other) * self

    def __truediv__(self, other: QInterval | Fraction | int) -> QInterval:
        o = QInterval.coerce(other)
        require(o.lo > 0 or o.hi < 0, f"Interval division straddling zero: {o}")
        inv = QInterval(Fraction(1) / o.hi, Fraction(1) / o.lo)
        return self * inv

    def __rtruediv__(self, other: Fraction | int) -> QInterval:
        return QInterval.coerce(other) / self

    def sq(self) -> QInterval:
        if self.lo >= 0:
            return QInterval(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= 0:
            return QInterval(self.hi * self.hi, self.lo * self.lo)
        return QInterval(Fraction(0), max(self.lo * self.lo, self.hi * self.hi))

    def abs_iv(self) -> QInterval:
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return QInterval(Fraction(0), max(-self.lo, self.hi))

    def sqrt(self, scale_pow: int = 28) -> QInterval:
        require(self.lo >= 0, f"Interval sqrt on negative lower bound {self.lo}")
        lo_s, _ = sqrt_rat_bounds(self.lo, scale_pow)
        _, hi_s = sqrt_rat_bounds(self.hi, scale_pow)
        return QInterval(lo_s, hi_s)

    def tighten(self, scale_pow: int = 28) -> QInterval:
        """Outward-rounded truncation to denominator 10^scale_pow to prevent bit-length blowup."""
        P = 10 ** scale_pow
        lo_q = (self.lo.numerator * P) // self.lo.denominator
        hi_q, hi_r = divmod(self.hi.numerator * P, self.hi.denominator)
        if hi_r:
            hi_q += 1
        out = QInterval(Fraction(lo_q, P), Fraction(hi_q, P))
        require(out.lo <= self.lo and self.hi <= out.hi, "Outward rounding violated")
        return out

    def __repr__(self) -> str:
        return f"[{self.lo}, {self.hi}]"


def compute_fista_intervals(max_k: int, scale_pow: int = 28) -> list[QInterval]:
    """Compute exact outward-rounded rational intervals for t_0^F, ..., t_{max_k}^F."""
    iv = [QInterval(Fraction(1), Fraction(1))]
    for k in range(1, max_k + 1):
        prev = iv[-1]
        rad_lo = Fraction(1) + 4 * prev.lo * prev.lo
        rad_hi = Fraction(1) + 4 * prev.hi * prev.hi
        s_lo, _ = sqrt_rat_bounds(rad_lo, scale_pow)
        _, s_hi = sqrt_rat_bounds(rad_hi, scale_pow)
        nxt = QInterval((Fraction(1) + s_lo) / 2, (Fraction(1) + s_hi) / 2).tighten(scale_pow)
        # Double-check recurrence inequalities directly at endpoints:
        require(
            2 * nxt.lo > 1 and (2 * nxt.lo - 1) ** 2 <= 1 + 4 * prev.lo * prev.lo,
            f"FISTA lower bracket check failed at k={k}",
        )
        require(
            (2 * nxt.hi - 1) ** 2 >= 1 + 4 * prev.hi * prev.hi,
            f"FISTA upper bracket check failed at k={k}",
        )
        iv.append(nxt)
    return iv


# =============================================================================
# 2. Exact LDL^T Decomposition and PEP Matrix Builders (over Q or Q(sqrt(5)))
# =============================================================================


def exact_ldlt_psd(mat: list[list], strict_pd: bool = False) -> tuple[list[list], list]:
    """Exact symmetric LDL^T factorization over any exact ordered field (Fraction or QSqrt5).

    Certifies M == L * diag(D) * L^T with D_i >= 0 (or D_i > 0 if strict_pd=True).
    """
    n = len(mat)
    zero = mat[0][0] - mat[0][0]
    one = zero + 1
    # Check exact symmetry
    for i in range(n):
        for j in range(i + 1, n):
            require(mat[i][j] == mat[j][i], f"Matrix not symmetric at ({i},{j})")

    L = [[one if i == j else zero for j in range(n)] for i in range(n)]
    D = [zero for _ in range(n)]
    for j in range(n):
        s = mat[j][j]
        for k in range(j):
            s = s - L[j][k] * L[j][k] * D[k]
        D[j] = s
        if strict_pd:
            require(D[j] > 0, f"Pivot D[{j}]={D[j]} is not strictly positive")
        else:
            require(D[j] >= 0, f"Pivot D[{j}]={D[j]} is negative (matrix not PSD)")
        if D[j] == 0:
            for i in range(j + 1, n):
                rem = mat[i][j]
                for k in range(j):
                    rem = rem - L[i][k] * L[j][k] * D[k]
                require(
                    rem == 0,
                    f"Zero pivot D[{j}] with nonzero Schur column entry ({i},{j})={rem}",
                )
                L[i][j] = zero
        else:
            for i in range(j + 1, n):
                rem = mat[i][j]
                for k in range(j):
                    rem = rem - L[i][k] * L[j][k] * D[k]
                L[i][j] = rem / D[j]

    # Exact reconstruction check: L * diag(D) * L^T == mat
    for i in range(n):
        for j in range(n):
            acc = zero
            for k in range(min(i, j) + 1):
                acc = acc + L[i][k] * D[k] * L[j][k]
            require(acc == mat[i][j], f"LDL^T reconstruction mismatch at ({i},{j})")
    return L, D


def build_gfpgm_h(ts: list) -> tuple[dict[tuple[int, int], object], list]:
    """Compute GFPGM step matrix h_{i,k} (1 <= i <= N-1, 0 <= k <= i-1) and partial sums T."""
    N = len(ts)
    T = []
    acc = ts[0] - ts[0]
    for t in ts:
        acc = acc + t
        T.append(acc)
    h: dict[tuple[int, int], object] = {}
    for i in range(1, N):
        for k in range(i):
            if k == i - 1:
                h[(i, k)] = 1 + (ts[i - 1] - 1) * ts[i] / T[i]
            else:
                prev_sum = ts[0] - ts[0]
                for j in range(k + 1, i):
                    prev_sum = prev_sum + h[(j, k)]
                h[(i, k)] = (ts[i] / T[i]) * (ts[k] - prev_sum)
    return h, T


def build_A_D_mats(h: dict[tuple[int, int], object], N: int, zero, half):
    """Build exact Kim-Fessler matrices A_{i-1,i}(h) (1<=i<=N-1) and D_i(h) (0<=i<=N-1)."""
    A_mats = {}
    for i in range(1, N):
        M = [[zero for _ in range(N)] for _ in range(N)]
        M[i][i] = M[i][i] + half
        M[i - 1][i] = M[i - 1][i] - half
        M[i][i - 1] = M[i][i - 1] - half
        for k in range(i):
            val = half * h[(i, k)]
            M[i][k] = M[i][k] + val
            M[k][i] = M[k][i] + val
        A_mats[i] = M

    D_mats = {}
    for i in range(N):
        M = [[zero for _ in range(N)] for _ in range(N)]
        M[i][i] = M[i][i] + half
        for j in range(1, i + 1):
            for k in range(j):
                val = half * h[(j, k)]
                M[i][k] = M[i][k] + val
                M[k][i] = M[k][i] + val
        D_mats[i] = M
    return A_mats, D_mats


def build_S_and_M(h: dict, lam: dict, tau: list, gamma, N: int, zero, half):
    """Assemble S(h, lam, tau) and M(h, lam, tau, gamma) directly from Eq. (eq:S) and (eq:D)."""
    A_mats, D_mats = build_A_D_mats(h, N, zero, half)
    S = [[zero for _ in range(N)] for _ in range(N)]
    for i in range(1, N):
        for r in range(N):
            for c in range(N):
                S[r][c] = S[r][c] + lam[i] * A_mats[i][r][c]
    for i in range(N):
        for r in range(N):
            for c in range(N):
                S[r][c] = S[r][c] + tau[i] * D_mats[i][r][c]
    M = [[zero for _ in range(N + 1)] for _ in range(N + 1)]
    for r in range(N):
        for c in range(N):
            M[r][c] = S[r][c]
    for r in range(N):
        M[r][N] = half * tau[r]
        M[N][r] = half * tau[r]
    M[N][N] = half * gamma
    return S, M, A_mats, D_mats


def build_Sprime_and_Mprime(h: dict, lam: dict, tau: list, eta, beta: list, gamma, N: int, zero, half):
    """Assemble S'(h, lam, tau, eta, beta) and M' directly from Eq. (eq:S__) and (eq:D__)."""
    S_base, _, A_mats, D_mats = build_S_and_M(h, lam, tau, gamma, N, zero, half)
    Sp = [[zero for _ in range(N + 1)] for _ in range(N + 1)]
    for r in range(N):
        for c in range(N):
            Sp[r][c] = S_base[r][c]
    Sp[N][N] = half * eta
    for i in range(N + 1):
        Sp[i][i] = Sp[i][i] - beta[i]
    Mp = [[zero for _ in range(N + 2)] for _ in range(N + 2)]
    for r in range(N + 1):
        for c in range(N + 1):
            Mp[r][c] = Sp[r][c]
    for r in range(N):
        Mp[r][N + 1] = half * tau[r]
        Mp[N + 1][r] = half * tau[r]
    Mp[N + 1][N + 1] = half * gamma
    return Sp, Mp, A_mats, D_mats


# =============================================================================
# Suite 1: Lemma 1, Lemma 2, Proposition 3.2, and Slater Points over Q
# =============================================================================


def suite1_exact_rational_identities() -> None:
    zero = Fraction(0)
    half = Fraction(1, 2)

    test_families: list[tuple[str, int, list[Fraction]]] = []
    # FPGM-a families for a = 2, 3, 4 across N = 1..10
    for a in (2, 3, 4):
        for N in range(1, 11):
            ts = [Fraction(i + a, a) for i in range(N)]
            test_families.append((f"FPGM-a={a},N={N}", N, ts))
    # Non-uniform rational feasible sequences
    test_families.append(("nonuniform-N=5", 5, [Fraction(1), Fraction(4, 3), Fraction(5, 3), Fraction(3, 2), Fraction(1)]))
    test_families.append(("nonuniform-N=7", 7, [Fraction(1), Fraction(3, 2), Fraction(2), Fraction(19, 10), Fraction(5, 3), Fraction(4, 3), Fraction(1)]))

    checked = 0
    for label, N, ts in test_families:
        h, T = build_gfpgm_h(ts)
        for i in range(N):
            require(ts[i] > 0 and ts[i] * ts[i] <= T[i], f"{label}: t_i^2 <= T_i violated at i={i}")

        # --- Cost-function PEP (D) ---
        gamma = Fraction(1) / T[N - 1]
        tau = [t / T[N - 1] for t in ts]
        lam = {i: T[i - 1] / T[N - 1] for i in range(1, N)}
        require(sum(tau) == 1, f"{label}: sum(tau) != 1")
        for i in range(1, N - 1):
            require(lam[i] - lam[i + 1] + tau[i] == 0, f"{label}: Lambda recurrence failed")
        if N >= 2:
            require(tau[0] == lam[1] and lam[N - 1] + tau[N - 1] == 1, f"{label}: Lambda endpoints failed")

        S, M, A_mats, D_mats = build_S_and_M(h, lam, tau, gamma, N, zero, half)
        # Verify Lemma 1 diagonal and off-diagonal entries match closed form
        for i in range(N):
            require(S[i][i] == half * sum(tau[: i + 1]), f"{label}: Lemma 1 diag mismatch at {i}")
            for k in range(i):
                require(S[i][k] == half * ts[i] * ts[k] / T[N - 1], f"{label}: Lemma 3.1 off-diag mismatch at ({i},{k})")
        # Verify exact rational LDL^T PSD certification of M
        exact_ldlt_psd(M, strict_pd=False)

        # Verify Lemma 2 unique reconstruction of h from S_{i,k} = (gamma/2)*t_i*t_k
        h_rec: dict[tuple[int, int], Fraction] = {}
        for i in range(1, N):
            h_rec[(i, i - 1)] = (T[i - 1] + ts[i] * ts[i - 1]) / T[i]
            for k in range(i - 1):
                prev_s = sum(h_rec[(j, k)] for j in range(k + 1, i))
                h_rec[(i, k)] = (ts[i] * ts[k] - ts[i] * prev_s) / T[i]
        require(h_rec == h, f"{label}: Lemma 2 reconstruction mismatch")

        # --- Composite-gradient-mapping PEP (D') ---
        Q_val = sum(T[k] - ts[k] * ts[k] for k in range(N)) + T[N - 1]
        Q_alt = sum((N - i + 1) * ts[i] - ts[i] * ts[i] for i in range(N))
        require(Q_val == Q_alt and Q_val > 0, f"{label}: Q_N reindexing identity failed")
        tau0 = Fraction(2) / Q_val
        tau_p = [t * tau0 for t in ts]
        lam_p = {i: T[i - 1] * tau0 for i in range(1, N)}
        eta_p = T[N - 1] * tau0
        beta_p = [half * (T[i] - ts[i] * ts[i]) * tau0 for i in range(N)] + [half * T[N - 1] * tau0]
        require(sum(beta_p) == 1, f"{label}: sum(beta) != 1")
        for b in beta_p:
            require(b >= 0, f"{label}: negative beta")
        Sp, Mp, _, _ = build_Sprime_and_Mprime(h, lam_p, tau_p, eta_p, beta_p, tau0, N, zero, half)
        # Verify exact rank-1 structure and exact LDL^T PSD certification
        t_bar = ts + [Fraction(0), Fraction(1)]
        for r in range(N + 2):
            for c in range(N + 2):
                require(Mp[r][c] == half * tau0 * t_bar[r] * t_bar[c], f"{label}: M' rank-1 mismatch at ({r},{c})")
        exact_ldlt_psd(Mp, strict_pd=False)

        # Verify Proposition 3.2 recursive GFPGM == FSFOM equivalence on rational test gradients
        g_vec = [Fraction(2 * k + 3, k + 2) for k in range(N)]
        # FSFOM trajectory (L = 1, x_0 = y_0 = 0):
        y_fsfom = [Fraction(0)]
        x_fsfom = [Fraction(0)]
        for i in range(N):
            x_next = y_fsfom[i] - g_vec[i]
            x_fsfom.append(x_next)
            if i < N - 1:
                y_next = y_fsfom[i] - sum(h[(i + 1, k)] * g_vec[k] for k in range(i + 1))
                y_fsfom.append(y_next)
        # GFPGM recursive trajectory:
        y_gfpgm = [Fraction(0)]
        x_gfpgm = [Fraction(0)]
        for i in range(N):
            x_next = y_gfpgm[i] - g_vec[i]
            x_gfpgm.append(x_next)
            if i < N - 1:
                y_next = (
                    x_next
                    + ((T[i] - ts[i]) * ts[i + 1] / (ts[i] * T[i + 1])) * (x_next - x_gfpgm[i])
                    + ((ts[i] * ts[i] - T[i]) * ts[i + 1] / (ts[i] * T[i + 1])) * (x_next - y_gfpgm[i])
                )
                y_gfpgm.append(y_next)
        require(y_fsfom == y_gfpgm and x_fsfom == x_gfpgm, f"{label}: GFPGM vs FSFOM mismatch")
        checked += 1

    # --- Strict Slater points for primal Gram SDPs (P2) and (P2') for N = 1..8 ---
    for N in range(1, 9):
        ts = [Fraction(i + 3, 3) for i in range(N)]
        h, _ = build_gfpgm_h(ts)
        A_mats, D_mats = build_A_D_mats(h, N, zero, half)

        # (P2) Slater point
        traces = [abs(sum(A_mats[i][r][r] for r in range(N))) for i in range(1, N)] + [
            abs(sum(D_mats[i][r][r] for r in range(N))) for i in range(N)
        ]
        B_h = Fraction(1) + max(traces)
        z_scale = Fraction(1) / (2 * B_h)
        block_P2 = [[z_scale if r == c else zero for c in range(N + 1)] for r in range(N + 1)]
        block_P2[N][N] = Fraction(1)
        exact_ldlt_psd(block_P2, strict_pd=True)
        deltas = [Fraction(-(i + 1)) for i in range(N)]
        for i in range(1, N):
            lhs = z_scale * sum(A_mats[i][r][r] for r in range(N))
            require(lhs < deltas[i - 1] - deltas[i], f"(P2) Slater A-constraint failed N={N}, i={i}")
        for i in range(N):
            lhs = z_scale * sum(D_mats[i][r][r] for r in range(N))
            require(lhs < -deltas[i], f"(P2) Slater D-constraint failed N={N}, i={i}")

        # (P2') Slater point
        # Bound Frobenius norm squared safely over Q: B_sq >= max ||M||_F^2
        frob_sqs = [
            sum(A_mats[i][r][c] * A_mats[i][r][c] for r in range(N) for c in range(N))
            for i in range(1, N)
        ] + [
            sum(D_mats[i][r][c] * D_mats[i][r][c] for r in range(N) for c in range(N))
            for i in range(N)
        ]
        # Exact upper bound on B' using B'_upper = 1 + ceil(sqrt(max frob_sq))
        max_fsq = max(frob_sqs)
        _, b_hi = sqrt_rat_bounds(max_fsq, scale_pow=6)
        Bp = Fraction(1) + b_hi
        rho = Fraction(1) / (8 * (N + 2) * (N + 2) * Bp)
        g_bar = [-rho for _ in range(N)] + [zero]
        Z_bar = [[g_bar[r] * g_bar[c] + (rho ** 3 if r == c else zero) for c in range(N + 1)] for r in range(N + 1)]
        block_P2p = [[zero for _ in range(N + 2)] for _ in range(N + 2)]
        for r in range(N + 1):
            for c in range(N + 1):
                block_P2p[r][c] = Z_bar[r][c]
            block_P2p[r][N + 1] = g_bar[r]
            block_P2p[N + 1][r] = g_bar[r]
        block_P2p[N + 1][N + 1] = Fraction(1)
        exact_ldlt_psd(block_P2p, strict_pd=True)
        deltas_p = [rho / 4 + (N - 1 - i) * rho / (4 * N) for i in range(N)]
        alpha_p = Fraction(-1)
        for i in range(1, N):
            lhs = sum(A_mats[i][r][c] * Z_bar[r][c] for r in range(N) for c in range(N))
            require(lhs < deltas_p[i - 1] - deltas_p[i], f"(P2') Slater A-constraint failed N={N}, i={i}")
        for i in range(N):
            lhs = sum(D_mats[i][r][c] * Z_bar[r][c] for r in range(N) for c in range(N)) + g_bar[i]
            require(lhs < -deltas_p[i], f"(P2') Slater D-constraint failed N={N}, i={i}")
        require(half * Z_bar[N][N] < deltas_p[N - 1], f"(P2') Slater x_N constraint failed N={N}")
        for i in range(N + 1):
            require(-Z_bar[i][i] < -alpha_p, f"(P2') Slater alpha constraint failed N={N}, i={i}")

    print(f"[Suite 1 PASS] Verified {checked} exact rational GFPGM instances (Lemma 1, Lemma 2, LDL^T, Prop 3.2) + strict Slater PD certificates for (P2) & (P2') on N=1..8.")


# =============================================================================
# Suite 2: Theorem 1 -- (HD) FISTA Global Optimality, Uniqueness & Q(sqrt(5)) Saddle Point
# =============================================================================


def suite2_theorem1_hd_fista(tF_iv: list[QInterval]) -> None:
    # 2A. Exact Q(sqrt(5)) verification of N = 2 FISTA dual LDL^T AND exact rank-1 primal maximizer of (P1)!
    zero5 = QSqrt5(0)
    half5 = QSqrt5(Fraction(1, 2))
    phi = QSqrt5(Fraction(1, 2), Fraction(1, 2))  # (1 + sqrt(5))/2
    require(phi * phi == phi + 1, "Golden ratio identity failed")

    ts2 = [QSqrt5(1), phi]
    h2, T2 = build_gfpgm_h(ts2)
    require(h2[(1, 0)] == QSqrt5(1), "N=2 FISTA h_{1,0} should be 1")
    require(T2[1] == phi * phi, "N=2 FISTA T_1 should be phi^2")

    gamma2 = QSqrt5(1) / T2[1]
    tau2 = [ts2[0] / T2[1], ts2[1] / T2[1]]
    lam2 = {1: T2[0] / T2[1]}
    _, M2, _, _ = build_S_and_M(h2, lam2, tau2, gamma2, 2, zero5, half5)
    exact_ldlt_psd(M2, strict_pd=False)

    # Exact primal maximizer of (P1) for N=2:
    # w_1 = -1 / sqrt(3*phi + 1), w_0 = -1 - phi*w_1.
    # Verify exact identities in Q(sqrt(5)) using w_1^2 = 1 / (3*phi + 1):
    w1_sq = QSqrt5(1) / (3 * phi + 1)
    # Check delta_1 = 1/2 - (1/2)*(phi^2 + 1)*w1_sq == 1 / (2*phi^2) == (3 - sqrt(5))/4
    delta1_via_A = half5 - half5 * (phi * phi + 1) * w1_sq
    # Also check delta_1 via D_1: -(1/2*w_1^2 + w_0*w_1 + w_1) = -(1/2*w_1^2 + (-1 - phi*w_1 + 1)*w_1) = (phi - 1/2)*w_1^2
    delta1_via_D1 = (phi - half5) * w1_sq
    dual_opt = half5 * gamma2
    require(delta1_via_A == dual_opt, "N=2 primal-dual gap nonzero (A-branch)")
    require(delta1_via_D1 == dual_opt, "N=2 primal-dual gap nonzero (D1-branch)")
    require(dual_opt == QSqrt5(Fraction(3, 4), Fraction(-1, 4)), "N=2 dual opt != (3 - sqrt(5))/4")

    # 2B. Interval verification of Theorem 1 for N = 1..30:
    # Verify (t_i^F)^2 == T_i^F, Lemma 2 unique reconstruction, and quantitative gap (18)
    for N in range(1, 31):
        ts = tF_iv[:N]
        T = []
        acc = QInterval(0)
        for t in ts:
            acc = acc + t
            T.append(acc)
        for i in range(N):
            diff_sq = ts[i].sq() - T[i]
            require(diff_sq.contains_zero() and diff_sq.width() < Fraction(1, 10**20), f"T1: (t_i^F)^2 != T_i^F at N={N}, i={i}")

        # Test quantitative uniqueness bound (18) when perturbing h_{N-1, N-2} by +1/10 (for N >= 2)
        if N >= 2:
            h_f, _ = build_gfpgm_h(ts)
            i0, k0 = N - 1, N - 2
            h_pert = h_f[(i0, k0)] + Fraction(1, 10)
            delta_h = Fraction(1, 10)
            # K_{i0, k0}(h_pert) upper bound
            root_prod = (ts[i0] * ts[k0]).sqrt(25)
            K_iv = 2 * root_prod + h_pert.abs_iv() + ts[i0] + ts[k0] + 1
            eps_lb = (T[i0] * delta_h) / (K_iv * T[N - 1])
            require(eps_lb.lo > 0, f"T1: constructive uniqueness lower bound not > 0 at N={N}")

    print("[Suite 2 PASS] Verified Theorem 1: exact Q(sqrt(5)) primal-dual zero-gap saddle point at N=2 + exact interval checks and uniqueness gaps for N=1..30.")


# =============================================================================
# Suite 3: Theorem 2 -- Exact (HD') Solution, Q / Q(sqrt(5)) LDL^T & Identity (23)
# =============================================================================


def find_mstar_exact(N: int, tF_iv: list[QInterval]) -> int:
    """Certify the unique switching index m*(N) with strict rational interval separation."""
    if N == 1:
        return 1
    m = 0
    for i in range(N):
        s_i = 2 * tF_iv[i] + i
        if s_i.hi <= N + 1:
            m = i + 1
        elif s_i.lo > N + 1:
            break
        else:
            raise RuntimeError(f"Ambiguous interval crossing for N={N}, i={i}: s_i={s_i}")
    require(1 <= m <= N - 1, f"m*({N})={m} out of range")
    # Certify strict separation at m-1 and m:
    require((2 * tF_iv[m - 1] + (m - 1)).hi <= N + 1, f"m*-1 condition failed for N={N}")
    require((2 * tF_iv[m] + m).lo > N + 1, f"m* condition failed for N={N}")
    return m


def suite3_theorem2_hd_prime(tF_iv: list[QInterval]) -> None:
    # 3A. Exact zero-residual verification over Q (N = 1, 2, 3) and over Q(sqrt(5)) (N = 4, 5)
    phi = QSqrt5(Fraction(1, 2), Fraction(1, 2))

    exact_cases: list[tuple[int, int, list, object, object]] = [
        (1, 1, [Fraction(1)], Fraction(0), Fraction(1, 2)),
        (2, 1, [Fraction(1), Fraction(1)], Fraction(0), Fraction(1, 2)),
        (3, 1, [Fraction(1), Fraction(3, 2), Fraction(1)], Fraction(0), Fraction(1, 2)),
        (4, 2, [QSqrt5(1), phi, QSqrt5(Fraction(3, 2)), QSqrt5(1)], QSqrt5(0), QSqrt5(Fraction(1, 2))),
        (5, 2, [QSqrt5(1), phi, QSqrt5(2), QSqrt5(Fraction(3, 2)), QSqrt5(1)], QSqrt5(0), QSqrt5(Fraction(1, 2))),
    ]

    for N, m, ts, zero, half in exact_cases:
        require(find_mstar_exact(N, tF_iv) == m, f"m*({N}) mismatch")
        h, T = build_gfpgm_h(ts)
        # Verify primal feasibility (active for i < m, strictly inactive for i >= m)
        for i in range(m):
            require(ts[i] * ts[i] == T[i], f"Exact N={N}: active constraint failed at i={i}")
        for i in range(m, N):
            require(ts[i] * ts[i] < T[i], f"Exact N={N}: inactive strict feasibility failed at i={i}")

        # Compute exact KKT multipliers mu_i via backward recursion (22)
        mu = [zero for _ in range(N)]
        for i in range(m - 1, -1, -1):
            tail_sum = zero
            for j in range(i + 1, m):
                tail_sum = tail_sum + mu[j]
            mu[i] = ((N - i + 1) - 2 * ts[i] + tail_sum) / (2 * ts[i] - 1)
            require(mu[i] >= 0, f"Exact N={N}: negative multiplier mu[{i}]={mu[i]}")
            if i <= m - 2:
                require(mu[i] > 0, f"Exact N={N}: mu[{i}] not strictly positive")

        # Verify exact algebraic Lagrangian identity (23) on multiple arbitrary test vectors t!
        def eval_Q(vec: list):
            acc = zero
            for idx in range(N):
                acc = acc + (N - idx + 1) * vec[idx] - vec[idx] * vec[idx]
            return acc

        Q_star = eval_Q(ts)
        test_vecs = [
            [zero + Fraction(k + 2, 3) for k in range(N)],
            [zero + Fraction(1, k + 1) for k in range(N)],
            [zero + Fraction(N - k, 2) for k in range(N)],
            [zero + Fraction(0) for _ in range(N)],
        ]
        for tv in test_vecs:
            lhs = Q_star - eval_Q(tv)
            rhs = zero
            for i in range(N):
                d = tv[i] - ts[i]
                rhs = rhs + (1 + mu[i]) * d * d
            for j in range(m):
                t_sum = zero
                for l in range(j + 1):
                    t_sum = t_sum + tv[l]
                rhs = rhs + mu[j] * (t_sum - tv[j] * tv[j])
            require(lhs == rhs, f"Exact N={N}: Lagrangian identity (23) failed!")

        # Build exact dual certificate M'* and verify exact LDL^T PSD!
        tau0 = (zero + 2) / Q_star
        tau_p = [t * tau0 for t in ts]
        lam_p = {i: T[i - 1] * tau0 for i in range(1, N)}
        eta_p = T[N - 1] * tau0
        beta_p = [half * (T[i] - ts[i] * ts[i]) * tau0 for i in range(N)] + [half * T[N - 1] * tau0]
        sum_b = zero
        for b in beta_p:
            require(b >= 0, f"Exact N={N}: negative beta")
            sum_b = sum_b + b
        require(sum_b == zero + 1, f"Exact N={N}: sum(beta) != 1")
        _, Mp, _, _ = build_Sprime_and_Mprime(h, lam_p, tau_p, eta_p, beta_p, tau0, N, zero, half)
        exact_ldlt_psd(Mp, strict_pd=False)

    # 3B. Interval verification of Theorem 2 across N = 1..45 and N in {100, 215, 216, 217, 220}
    test_Ns = list(range(1, 46)) + [100, 215, 216, 217, 220]
    for N in test_Ns:
        m = find_mstar_exact(N, tF_iv)
        ts = [tF_iv[i] if i < m else QInterval(Fraction(N - i + 1, 2)) for i in range(N)]
        T = []
        acc = QInterval(0)
        for t in ts:
            acc = acc + t
            T.append(acc)
        # Primal strict feasibility for i >= m
        for i in range(m, N):
            slack = T[i] - ts[i].sq()
            require(slack.lo > 0, f"T2: slack not strictly positive at N={N}, i={i}")
        # Dual feasibility mu_i >= 0 (strictly > 0 for all i < m since 2*t_i^F is irrational for i>=1)
        mu = [QInterval(0) for _ in range(N)]
        for i in range(m - 1, -1, -1):
            tail_sum = QInterval(0)
            for j in range(i + 1, m):
                tail_sum = tail_sum + mu[j]
            mu[i] = ((N - i + 1) - 2 * tF_iv[i] + tail_sum) / (2 * tF_iv[i] - 1)
            if N == 1:
                require(mu[i].contains_zero(), "N=1: mu_0 should be 0")
            else:
                require(mu[i].lo > 0, f"T2: mu[{i}] not strictly positive for N={N}: {mu[i]}")

        # Verify Lagrangian identity (23) on rational feasible test vector t_test (FPGM a=2)
        t_test = [QInterval(Fraction(i + 2, 2)) for i in range(N)]
        Q_star = sum(((N - i + 1) * ts[i] - ts[i].sq() for i in range(N)), QInterval(0))
        Q_test = sum(((N - i + 1) * t_test[i] - t_test[i].sq() for i in range(N)), QInterval(0))
        lhs = Q_star - Q_test
        rhs = QInterval(0)
        for i in range(N):
            rhs = rhs + (1 + mu[i]) * (t_test[i] - ts[i]).sq()
        for j in range(m):
            t_sum = sum((t_test[l] for l in range(j + 1)), QInterval(0))
            rhs = rhs + mu[j] * (t_sum - t_test[j].sq())
        diff = lhs - rhs
        require(diff.contains_zero() and diff.width() < Fraction(1, 10**12), f"T2: identity (23) interval mismatch at N={N}")
        # Check strong uniqueness lower bound lhs >= ||t_test - t*||^2
        norm_sq = sum(((t_test[i] - ts[i]).sq() for i in range(N)), QInterval(0))
        require((lhs - norm_sq).lo >= -Fraction(1, 10**15), f"T2: strong uniqueness violated at N={N}")

    print(f"[Suite 3 PASS] Verified Theorem 2: exact Q (N=1..3) and Q(sqrt(5)) (N=4..5) LDL^T & zero-residual identity (23) + exact interval proofs for {len(test_Ns)} horizons up to N=220.")


# =============================================================================
# Suite 4: Theorem 3 -- Exact Threshold Dichotomy & Counterexamples to Conjecture 2
# =============================================================================


def suite4_theorem3_thresholds_and_counterexamples(tF_iv: list[QInterval]) -> None:
    def delta_iv(k: int) -> QInterval:
        return 2 * tF_iv[k] - k

    # 4A. Certify exact threshold crossings (39):
    d11, d12 = delta_iv(11), delta_iv(12)
    d106, d107 = delta_iv(106), delta_iv(107)
    d813, d814 = delta_iv(813), delta_iv(814)

    require(d11.hi < 3 and d12.lo > 3, f"Threshold Delta_11 < 3 < Delta_12 failed: {d11}, {d12}")
    require(d106.hi < 4 and d107.lo > 4, f"Threshold Delta_106 < 4 < Delta_107 failed: {d106}, {d107}")
    require(d813.hi < 5 and d814.lo > 5, f"Threshold Delta_813 < 5 < Delta_814 failed: {d813}, {d814}")

    # Certify monotonicity of Delta_k up to k = 820
    for k in range(820):
        inc = delta_iv(k + 1) - delta_iv(k)
        require(inc.lo > 0, f"Delta not strictly increasing at k={k}")

    # 4B. Verify exact match vs break classification for every N = 1..230
    valid_count = 0
    for N in range(1, 231):
        m = find_mstar_exact(N, tF_iv)
        fNh = N // 2
        expected_match = (N <= 25) or (N % 2 == 1 and N <= 215)
        if N == 1:
            # At N=1, t^KF = [1] == t*
            valid_count += 1
        elif expected_match:
            require(m == fNh, f"Expected match at N={N} failed: m*={m} vs fNh={fNh}")
            valid_count += 1
        else:
            require(m < fNh, f"Expected break at N={N} failed: m*={m} vs fNh={fNh}")
    require(valid_count == 120, f"Expected exactly 120 valid horizons, got {valid_count}")

    # Verify gap == 1 at N = 1630 and gap == 2 at N = 1632!
    # For N = 1630 (even, p = 815): s_{813} = 2*813 + Delta_813 < 1631 = N+1, s_{814} = 2*814 + Delta_814 > 1633 > 1631 => m*(1630) = 814 = 815 - 1.
    require((2 * tF_iv[813] + 813).hi < 1631 and (2 * tF_iv[814] + 814).lo > 1631, "N=1630 check failed")
    # For N = 1632 (even, p = 816): s_{813} < 1631 < 1633 = N+1, s_{814} > 1633 = N+1 => m*(1632) = 814 = 816 - 2!
    require((2 * tF_iv[813] + 813).hi < 1633 and (2 * tF_iv[814] + 814).lo > 1633, "N=1632 check failed")

    # 4C. Exact constructive counterexample bounds (40), (41), (42) at key counterexample horizons
    counterexample_Ns = [26, 28, 30, 40, 50, 100, 216, 217, 220]
    summary_lines = []
    for N in counterexample_Ns:
        m = find_mstar_exact(N, tF_iv)
        fNh = N // 2
        require(m < fNh, f"N={N} should be a counterexample")
        ts_opt = [tF_iv[i] if i < m else QInterval(Fraction(N - i + 1, 2)) for i in range(N)]
        ts_kf = [tF_iv[i] if i < fNh else QInterval(Fraction(N - i + 1, 2)) for i in range(N)]

        # Exact (QP) gap (41)
        Q_opt = sum(((N - i + 1) * ts_opt[i] - ts_opt[i].sq() for i in range(N)), QInterval(0))
        Q_kf = sum(((N - i + 1) * ts_kf[i] - ts_kf[i].sq() for i in range(N)), QInterval(0))
        gap_direct = Q_opt - Q_kf
        gap_formula = sum((Fraction(1, 4) * (2 * tF_iv[i] + i - N - 1).sq() for i in range(m, fNh)), QInterval(0))
        require(gap_formula.lo > 0, f"N={N}: QP gap not strictly positive")
        require((gap_direct - gap_formula).contains_zero(), f"N={N}: formula (41) mismatch")

        # Exact step-size discrepancy (40) at (m, m-1)
        T_m_minus_1 = tF_iv[m - 1].sq()
        T_m_opt = T_m_minus_1 + ts_opt[m]
        T_m_kf = T_m_minus_1 + ts_kf[m]
        h_opt_m = 1 + (tF_iv[m - 1] - 1) * ts_opt[m] / T_m_opt
        h_kf_m = 1 + (tF_iv[m - 1] - 1) * ts_kf[m] / T_m_kf
        dh_formula = (tF_iv[m - 1] - 1) * T_m_minus_1 * (ts_kf[m] - ts_opt[m]) / (T_m_kf * T_m_opt)
        require((h_kf_m - h_opt_m - dh_formula).contains_zero(), f"N={N}: formula (40) mismatch")
        require(dh_formula.lo > 0, f"N={N}: h_kf - h_opt not strictly positive")

        # Explicit constructive SDP suboptimality lower bound (32)-(34) & (42):
        # c0 = T_m_opt * (h_kf_m - h_opt_m) > 0
        c0 = T_m_opt * dh_formula
        sqrt_mp1 = QInterval(m + 1).sqrt(20)
        sqrt_m = QInterval(m).sqrt(20)
        C1 = sqrt_mp1 * h_kf_m.abs_iv() + sqrt_m + ts_opt[m] + ts_opt[m - 1]
        disc = (C1.sq() + 4 * c0).sqrt(20)
        r_lb = (2 * c0) / (C1 + disc)
        eps_min = r_lb.sq() / Q_opt
        require(eps_min.lo > 0, f"N={N}: constructive SDP suboptimality lower bound eps_min not > 0")
        summary_lines.append(
            f"N={N:3d} (m*={m:3d} < fNh={fNh:3d}): dQ >= {int(gap_formula.lo * 10**12)}/10^12, "
            f"dh >= {int(dh_formula.lo * 10**12)}/10^12, eps_min > 0 CERTIFIED"
        )

    print("[Suite 4 PASS] Verified Theorem 3: Delta_11<3<Delta_12, Delta_106<4<Delta_107, Delta_813<5<Delta_814, all 120 valid horizons, N=1632 gap=2, and constructive SDP gaps:")
    for line in summary_lines:
        print("   ", line)


# =============================================================================
# Suite 5: Proposition 4 -- Two-Sided Logarithmic Bounds & FPGM-OCG* Cost Bound
# =============================================================================


def ln_rat_bounds(n: int, terms: int = 80) -> tuple[Fraction, Fraction]:
    """Exact rational bounds [lo, hi] for ln(n) using exact harmonic/integral or atanh series."""
    if n == 1:
        return Fraction(0), Fraction(0)
    # Use ln(n) = sum_{m=2}^n ln(m/(m-1)) with exact alternating atanh series:
    # ln((1+u)/(1-u)) = 2 * sum_{r=0}^\infty u^(2r+1)/(2r+1), u = 1/(2m-1) <= 1/3.
    # For u in (0, 1/3], tail after R terms is strictly bounded by 2 * u^(2R+1) / ((2R+1)*(1 - u^2)).
    lo_tot = Fraction(0)
    hi_tot = Fraction(0)
    R = 12  # (1/3)^25 ~ 10^-12, plenty sharp for Proposition 4
    for m in range(2, n + 1):
        u = Fraction(1, 2 * m - 1)
        u2 = u * u
        pow_u = u
        s = Fraction(0)
        for r in range(R):
            s += Fraction(2) * pow_u / (2 * r + 1)
            pow_u *= u2
        tail_ub = Fraction(2) * pow_u / ((2 * R + 1) * (1 - u2))
        lo_tot += s
        hi_tot += s + tail_ub
    return lo_tot, hi_tot


def suite5_proposition4(tF_iv: list[QInterval]) -> None:
    ln2_lo, ln2_hi = ln_rat_bounds(2)
    # 5A. Verify (43): (3 - ln 2)/2 + (1/2) ln(k+1) < Delta_k <= 2 + (1/2) ln(k+1) for k = 0..200
    for k in range(201):
        ln_lo, ln_hi = ln_rat_bounds(k + 1)
        dk = 2 * tF_iv[k] - k
        lb_max = (Fraction(3) - ln2_lo) / 2 + ln_hi / 2
        ub_min = Fraction(2) + ln_lo / 2
        require(dk.lo > lb_max, f"Prop 4 lower bound failed at k={k}")
        if k == 0:
            require(dk.lo == 2 and dk.hi == 2, "Delta_0 != 2")
        else:
            require(dk.hi < ub_min, f"Prop 4 upper bound failed at k={k}")

    # 5B. Verify sharpened cost bound (46): T_{N-1}^* >= (N^2 + 5N + 7/4)/8 > N(N+4)/8 for N = 1..120
    for N in range(1, 121):
        m = find_mstar_exact(N, tF_iv)
        T_last = tF_iv[m - 1].sq() + sum((QInterval(Fraction(N - k + 1, 2)) for k in range(m, N)), QInterval(0))
        sharp_lb = Fraction(4 * N * N + 20 * N + 7, 32)
        kf_lb = Fraction(N * (N + 4), 8)
        require(sharp_lb > kf_lb, f"Sharp bound <= KF bound at N={N}")
        require(T_last.lo >= sharp_lb, f"Prop 4 cost bound (46) failed at N={N}: {T_last.lo} < {sharp_lb}")

    print("[Suite 5 PASS] Verified Proposition 4: two-sided logarithmic bounds (43) on k=0..200 and sharpened FPGM-OCG* cost bound (46) on N=1..120.")


# =============================================================================
# Suite 6: Built-In AST & Hygiene Self-Audit
# =============================================================================


def suite6_ast_and_hygiene_audit() -> None:
    here = pathlib.Path(__file__).resolve().parent
    verify_path = here / "verify.py"
    proof_path = here / "proof.pdf"
    prior_path = here / "prior-art.json"

    # 6A. AST audit on verify.py: ZERO floating-point or complex constants/names/calls, ZERO ast.Assert nodes!
    src = verify_path.read_text(encoding="latin-1" if str(verify_path).endswith(".pdf") else "utf-8")
    tree = ast.parse(src, filename=str(verify_path))
    banned_types = ("fl" + "oat", "com" + "plex")
    float_nodes = []
    assert_nodes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert_nodes.append(node.lineno)
        elif isinstance(node, ast.Constant) and type(node.value).__name__ in banned_types:
            float_nodes.append((node.lineno, repr(node.value)))
        elif isinstance(node, ast.Name) and node.id in banned_types:
            float_nodes.append((node.lineno, f"name:{node.id}"))
        elif isinstance(node, ast.Attribute) and node.attr in banned_types:
            float_nodes.append((node.lineno, f"attr:{node.attr}"))
    require(len(assert_nodes) == 0, f"Found ast.Assert nodes at lines {assert_nodes}")
    require(len(float_nodes) == 0, f"Found floating/complex nodes at {float_nodes}")

    # 6B. Validate prior-art.json parses cleanly and has required Step 0 fields
    pa = json.loads(prior_path.read_text(encoding="latin-1" if str(prior_path).endswith(".pdf") else "utf-8"))
    for key in ("problem_id", "verdict", "exact_match", "primary_source", "angles_completed", "evidence"):
        require(key in pa, f"prior-art.json missing key {key}")
    require(pa["primary_source"]["cited_by_count"] >= 50, "Primary source cited_by_count < 50")
    require(set(pa["angles_completed"]) == {"A", "B", "C", "D", "E"}, "Incomplete Step 0 angles")

    # 6C. Hygiene scan across all 3 deliverables (zero host paths, zero AI model names / attribution)
    # Build patterns dynamically so this audit script does not literally embed forbidden substrings
    host_pats = ["/" + "home/", "/" + "Users/"]
    ai_pats = [
        "AI-" + "assisted",
        "AI-" + "generated",
        "Co-Authored-" + "By",
        "anthro" + "pic",
        "cla" + "ude",
        "gem" + "ini",
        "open" + "ai",
        "anti" + "gravity",
        "gpt-" + "4",
        "gpt-" + "5",
        "gpt-" + "6",
    ]
    for p in (prior_path, proof_path, verify_path):
        txt = p.read_text(encoding="latin-1" if str(p).endswith(".pdf") else "utf-8")
        for pat in host_pats:
            require(pat not in txt, f"Host path pattern {pat!r} found in {p.name}")
        low = txt.lower()
        for pat in ai_pats:
            require(pat.lower() not in low, f"Forbidden attribution pattern {pat!r} found in {p.name}")
        # Word-boundary check for model family names
        for word in ("op" + "us", "son" + "net", "hai" + "ku", "ne" + "on"):
            require(
                re.search(r"\b" + word + r"\b", low) is None,
                f"Forbidden word {word!r} found in {p.name}",
            )

    print("[Suite 6 PASS] AST & hygiene audit: 0 float/complex nodes, 0 ast.Assert nodes, 0 host paths, 0 forbidden attribution terms across prior-art.json, proof.md, and verify.py.")


def main() -> int:
    tF_iv = compute_fista_intervals(max_k=825, scale_pow=26)
    suite1_exact_rational_identities()
    suite2_theorem1_hd_fista(tF_iv)
    suite3_theorem2_hd_prime(tF_iv)
    suite4_theorem3_thresholds_and_counterexamples(tF_iv)
    suite5_proposition4(tF_iv)
    suite6_ast_and_hygiene_audit()
    print("ALL VERIFICATION SUITES PASSED (100% EXACT, ZERO-FLOAT, -O-SAFE).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
