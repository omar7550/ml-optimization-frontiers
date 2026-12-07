"""Exact zero-float stdlib verifier for Theorems 1-4:
Exact Step-Size Stability Frontiers, Shifted-Snapshot Lyapunov Theory, and
Super-(1/L) / Super-(1/(2L)) Convergence for Loopless SVRG and SAGA.

Pure Python 3 standard library only (fractions, math.isqrt, sys).
Zero float or complex literals/calls, zero assert statements (passes under
`python3 -I -O verify.py`), strict zip everywhere.
"""

from fractions import Fraction
from math import isqrt
import sys


# ============================================================================
# 1. Fail-closed verification harness (no assert statements)
# ============================================================================

class VerificationError(RuntimeError):
    """Raised immediately if any exact mathematical check fails."""


_CHECK_COUNT = 0


def check(condition: bool, label: str) -> None:
    global _CHECK_COUNT
    if not isinstance(condition, bool):
        raise VerificationError(f"Non-boolean condition in check({label!r})")
    if not condition:
        raise VerificationError(f"FAILED CHECK: {label}")
    _CHECK_COUNT += 1


# ============================================================================
# 2. Exact Multivariate Polynomial Ring over Q: Poly
# ============================================================================

class Poly:
    """Exact multivariate polynomial over Q with sorted (var, exp) monomial keys."""

    __slots__ = ("terms",)

    def __init__(self, terms: dict[tuple[tuple[str, int], ...], Fraction]):
        cleaned: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for mon, coeff in terms.items():
            c = Fraction(coeff)
            if c != 0:
                cleaned[mon] = cleaned.get(mon, Fraction(0)) + c
                if cleaned[mon] == 0:
                    del cleaned[mon]
        self.terms = cleaned

    @staticmethod
    def const(val: int | Fraction) -> "Poly":
        c = Fraction(val)
        return Poly({(): c} if c != 0 else {})

    @staticmethod
    def var(name: str) -> "Poly":
        return Poly({((name, 1),): Fraction(1)})

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)):
            return self == Poly.const(other)
        if not isinstance(other, Poly):
            return False
        return self.terms == other.terms

    def __neg__(self) -> "Poly":
        return Poly({m: -c for m, c in self.terms.items()})

    def __add__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)):
            other = Poly.const(other)
        out = dict(self.terms)
        for m, c in other.terms.items():
            nv = out.get(m, Fraction(0)) + c
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
        return Poly(out)

    def __radd__(self, other: int | Fraction) -> "Poly":
        return self + other

    def __sub__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)):
            other = Poly.const(other)
        return self + (-other)

    def __rsub__(self, other: int | Fraction) -> "Poly":
        return Poly.const(other) - self

    @staticmethod
    def _mul_mon(
        m1: tuple[tuple[str, int], ...],
        m2: tuple[tuple[str, int], ...],
    ) -> tuple[tuple[str, int], ...]:
        d = dict(m1)
        for v, e in m2:
            d[v] = d.get(v, 0) + e
        return tuple(sorted(d.items()))

    def __mul__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)):
            other = Poly.const(other)
        out: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                m = Poly._mul_mon(m1, m2)
                out[m] = out.get(m, Fraction(0)) + c1 * c2
        return Poly(out)

    def __rmul__(self, other: int | Fraction) -> "Poly":
        return self * other

    def __pow__(self, exp: int) -> "Poly":
        if not isinstance(exp, int) or exp < 0:
            raise ValueError("Polynomial exponent must be a nonnegative int")
        res = Poly.const(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def eval_at(self, env: dict[str, Fraction]) -> Fraction:
        total = Fraction(0)
        for mon, coeff in self.terms.items():
            prod = coeff
            for v, e in mon:
                prod *= env[v] ** e
            total += prod
        return total


def poly_det3(M: list[list[Poly]]) -> Poly:
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def frac_det3(M: list[list[Fraction]]) -> Fraction:
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


# ============================================================================
# 3. Exact Quadratic Field Arithmetic Q(sqrt(D)) & Sign Helper
# ============================================================================

def exact_sqrt_rat(r: Fraction) -> Fraction | None:
    """Return exact rational sqrt(r) >= 0 if r is a rational square, else None."""
    if r < 0:
        return None
    if r == 0:
        return Fraction(0)
    sn = isqrt(r.numerator)
    sd = isqrt(r.denominator)
    if sn * sn == r.numerator and sd * sd == r.denominator:
        return Fraction(sn, sd)
    return None


def sign_quad(a: Fraction, b: Fraction, D: Fraction) -> int:
    """Exact sign in {-1, 0, +1} of a + b * sqrt(D) for rational a, b and D >= 0."""
    if D < 0:
        raise ValueError("Radicand D must be nonnegative")
    if D == 0 or b == 0:
        return 1 if a > 0 else (-1 if a < 0 else 0)
    sq = exact_sqrt_rat(D)
    if sq is not None:
        val = a + b * sq
        return 1 if val > 0 else (-1 if val < 0 else 0)
    if a == 0:
        return 1 if b > 0 else -1
    if a > 0 and b > 0:
        return 1
    if a < 0 and b < 0:
        return -1
    lhs = a * a
    rhs = b * b * D
    if lhs == rhs:
        return 0
    if a > 0 and b < 0:
        return 1 if lhs > rhs else -1
    # a < 0 and b > 0
    return 1 if rhs > lhs else -1


class QuadField:
    """Exact element a + b * sqrt(D) in Q(sqrt(D)) with fixed rational D >= 0."""

    __slots__ = ("a", "b", "D")

    def __init__(self, a: int | Fraction, b: int | Fraction, D: int | Fraction):
        Df = Fraction(D)
        if Df < 0:
            raise ValueError("Radicand D must be nonnegative")
        af = Fraction(a)
        bf = Fraction(b)
        sq = exact_sqrt_rat(Df)
        if sq is not None:
            af = af + bf * sq
            bf = Fraction(0)
        self.a = af
        self.b = bf
        self.D = Df

    def _check_compat(self, other: "QuadField") -> None:
        if self.D != other.D and self.b != 0 and other.b != 0:
            raise ValueError("Incompatible quadratic fields")

    def __add__(self, other: "QuadField | int | Fraction") -> "QuadField":
        if isinstance(other, (int, Fraction)):
            return QuadField(self.a + Fraction(other), self.b, self.D)
        self._check_compat(other)
        D = self.D if self.b != 0 else other.D
        return QuadField(self.a + other.a, self.b + other.b, D)

    def __sub__(self, other: "QuadField | int | Fraction") -> "QuadField":
        if isinstance(other, (int, Fraction)):
            return QuadField(self.a - Fraction(other), self.b, self.D)
        self._check_compat(other)
        D = self.D if self.b != 0 else other.D
        return QuadField(self.a - other.a, self.b - other.b, D)

    def __neg__(self) -> "QuadField":
        return QuadField(-self.a, -self.b, self.D)

    def __mul__(self, other: "QuadField | int | Fraction") -> "QuadField":
        if isinstance(other, (int, Fraction)):
            c = Fraction(other)
            return QuadField(self.a * c, self.b * c, self.D)
        self._check_compat(other)
        D = self.D if self.b != 0 else other.D
        return QuadField(
            self.a * other.a + self.b * other.b * D,
            self.a * other.b + self.b * other.a,
            D,
        )

    def __truediv__(self, other: "QuadField | int | Fraction") -> "QuadField":
        if isinstance(other, (int, Fraction)):
            c = Fraction(other)
            if c == 0:
                raise ZeroDivisionError("Division by zero in QuadField")
            return QuadField(self.a / c, self.b / c, self.D)
        self._check_compat(other)
        D = self.D if self.b != 0 else other.D
        norm = other.a * other.a - other.b * other.b * D
        if norm == 0:
            raise ZeroDivisionError("Division by zero norm in QuadField")
        conj = QuadField(other.a, -other.b, D)
        num = self * conj
        return QuadField(num.a / norm, num.b / norm, D)

    def sign(self) -> int:
        return sign_quad(self.a, self.b, self.D)

    def is_zero(self) -> bool:
        return self.sign() == 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)):
            return (self - other).is_zero()
        if not isinstance(other, QuadField):
            return False
        if self.D != other.D and self.b != 0 and other.b != 0:
            return False
        return (self - other).is_zero()


def rat_sqrt_bounds(r: Fraction, prec_den: int = 1000000) -> tuple[Fraction, Fraction]:
    """Exact rational bracket (lo, hi) with lo <= sqrt(r) <= hi and hi - lo <= 1/prec_den."""
    if r < 0 or prec_den <= 0:
        raise ValueError("Invalid arguments to rat_sqrt_bounds")
    if r == 0:
        return (Fraction(0), Fraction(0))
    scaled = r * prec_den * prec_den
    n_num = scaled.numerator
    n_den = scaled.denominator
    # floor(sqrt(n_num / n_den)) = isqrt(n_num // n_den)
    k = isqrt(n_num // n_den)
    lo = Fraction(k, prec_den)
    if lo * lo == r:
        return (lo, lo)
    hi = Fraction(k + 1, prec_den)
    return (lo, hi)


# ============================================================================
# 4. Exact Rational Symmetric PSD / PD Certifier (LDL^T with Pivoting)
# ============================================================================

def exact_ldlt_check(M: list[list[Fraction]]) -> tuple[bool, bool, int, list[Fraction]]:
    """Exact rational symmetric PSD/PD test via diagonal pivoting LDL^T.
    Returns (is_psd, is_pd, rank, pivots).
    """
    n = len(M)
    for row in M:
        if len(row) != n:
            raise ValueError("Matrix must be square")
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                raise ValueError("Matrix must be symmetric")

    A = [[Fraction(M[i][j]) for j in range(n)] for i in range(n)]
    pivots: list[Fraction] = []
    rank = 0
    for k in range(n):
        # Find largest diagonal entry among k..n-1
        best_idx = k
        best_val = A[k][k]
        for i in range(k + 1, n):
            if A[i][i] > best_val:
                best_val = A[i][i]
                best_idx = i
        # Also verify no remaining diagonal entry is strictly negative
        for i in range(k, n):
            if A[i][i] < 0:
                return (False, False, rank, pivots)
        if best_val == 0:
            # All remaining diagonals are 0 -> PSD iff entire remaining block is 0
            for i in range(k, n):
                for j in range(k, n):
                    if A[i][j] != 0:
                        return (False, False, rank, pivots)
            break
        if best_idx != k:
            A[k], A[best_idx] = A[best_idx], A[k]
            for row in A:
                row[k], row[best_idx] = row[best_idx], row[k]
        piv = A[k][k]
        pivots.append(piv)
        rank += 1
        row_k = list(A[k])
        for i in range(k + 1, n):
            factor = row_k[i] / piv
            for j in range(k + 1, n):
                A[i][j] -= factor * row_k[j]
        for i in range(k + 1, n):
            A[i][k] = Fraction(0)
            A[k][i] = Fraction(0)
    is_pd = (rank == n) and all(pv > 0 for pv in pivots)
    return (True, is_pd, rank, pivots)


# ============================================================================
# 5. Helper Unit Tests (Edge Cases: Zero, Square, Boundary, Indefinite)
# ============================================================================

def verify_helpers() -> None:
    # Poly tests
    x = Poly.var("x")
    y = Poly.var("y")
    check((x + y) * (x - y) == x ** 2 - y ** 2, "Poly difference of squares")
    check((x - x).is_zero(), "Poly exact zero cancellation")
    check((x ** 0) == 1, "Poly zero power")

    # QuadField & sign_quad edge cases (D=0, square D, zero root, opposite signs)
    check(sign_quad(Fraction(0), Fraction(5), Fraction(0)) == 0, "sign_quad D=0, a=0")
    check(sign_quad(Fraction(-3), Fraction(5), Fraction(0)) == -1, "sign_quad D=0, a<0")
    check(sign_quad(Fraction(-2), Fraction(1), Fraction(4)) == 0, "sign_quad square D zero root")
    check(sign_quad(Fraction(2), Fraction(-1), Fraction(4)) == 0, "sign_quad square D zero root flip")
    check(sign_quad(Fraction(-3), Fraction(2), Fraction(2)) == -1, "sign_quad -3 + 2*sqrt(2) < 0")
    check(sign_quad(Fraction(-3), Fraction(2), Fraction(3)) == 1, "sign_quad -3 + 2*sqrt(3) > 0")
    check(sign_quad(Fraction(3), Fraction(-2), Fraction(2)) == 1, "sign_quad 3 - 2*sqrt(2) > 0")
    check(sign_quad(Fraction(3), Fraction(-2), Fraction(3)) == -1, "sign_quad 3 - 2*sqrt(3) < 0")
    check(sign_quad(Fraction(0), Fraction(0), Fraction(5)) == 0, "sign_quad 0 + 0*sqrt(5)")

    qf_zero = QuadField(-2, 1, 4)
    check(qf_zero.is_zero() and qf_zero.b == 0, "QuadField simplifies square radicand to zero")
    phi = QuadField(Fraction(1, 2), Fraction(1, 2), 5)
    phi_inv = QuadField(Fraction(-1, 2), Fraction(1, 2), 5)
    check(phi * phi_inv == 1, "QuadField golden ratio reciprocal")
    check(QuadField(1, 0, 5) / phi == phi_inv, "QuadField division by golden ratio")

    # Negative radicand rejection
    caught_neg_d = False
    try:
        sign_quad(Fraction(1), Fraction(1), Fraction(-1))
    except ValueError:
        caught_neg_d = True
    check(caught_neg_d, "sign_quad rejects negative radicand")

    # rat_sqrt_bounds edge cases
    lo0, hi0 = rat_sqrt_bounds(Fraction(0))
    check(lo0 == 0 and hi0 == 0, "rat_sqrt_bounds at 0")
    lo4, hi4 = rat_sqrt_bounds(Fraction(9, 16))
    check(lo4 == Fraction(3, 4) and hi4 == Fraction(3, 4), "rat_sqrt_bounds at exact square")
    lo2, hi2 = rat_sqrt_bounds(Fraction(2), 10000)
    check(lo2 * lo2 < 2 < hi2 * hi2 and hi2 - lo2 == Fraction(1, 10000), "rat_sqrt_bounds at 2")

    # exact_ldlt_check edge cases
    psd, pd, r, _ = exact_ldlt_check([[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]])
    check(psd and (not pd) and r == 0, "LDLT zero matrix PSD rank 0")
    psd, pd, r, _ = exact_ldlt_check([[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]])
    check((not psd) and (not pd), "LDLT zero-diag nonzero-offdiag rejected")
    psd, pd, r, _ = exact_ldlt_check([[Fraction(1), Fraction(-1)], [Fraction(-1), Fraction(1)]])
    check(psd and (not pd) and r == 1, "LDLT rank-1 PSD")
    psd, pd, r, _ = exact_ldlt_check([[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]])
    check(psd and pd and r == 2, "LDLT PD matrix")


# ============================================================================
# 6. Theorem 1: Symbolic Proofs, Rational Certificates, Boundary & Controls
# ============================================================================

def lsvrg_M_frac(x: Fraction, p: Fraction, u: Fraction) -> list[list[Fraction]]:
    c = Fraction(1) - u * x
    v = x * (Fraction(1) - x)
    u2v = u * u * v
    return [
        [c * c + u2v, -2 * u2v, u2v],
        [p * c, (Fraction(1) - p) * c, Fraction(0)],
        [p, Fraction(0), Fraction(1) - p],
    ]


def mat_vec3(M: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
    return [
        sum(a * b for a, b in zip(row, v, strict=True))
        for row in M
    ]


def verify_theorem_1() -> None:
    p = Poly.var("p")
    u = Poly.var("u")
    th = Poly.var("th")
    x = Poly.var("x")

    # 1A. Symbolic monotonicity numerator of u*_LSVRG(p)
    check(
        2 * (1 + 2 * p) ** 2 - 9 * p * (1 + p) == (1 - p) * (2 + p),
        "Thm 1: symbolic derivative numerator of u*_LSVRG(p)",
    )

    # 1B. Symbolic 3x3 matrix S for V_k(theta) in BOTH high-step and low-step regimes!
    # Clear denominator 4*p*th:
    # c = u*(2*th*(1-p)+p)/(2*p), beta = u^2*(2*th*(1-p)+p)/(4*p*th)
    # Note 4*th*(p*beta) = u^2*(2*th*(1-p)+p)
    p_beta_4th = u ** 2 * (2 * th * (1 - p) + p)

    # High-step: Sd = 2*u^2, l5 = u^2 - u*(th*(1-p)+p/2), l6 = u^2 + u*(th*(1-p)+p/2)
    # Multiply every entry of S by 4*th:
    # S11*4th = 4*p*th^2
    # S12*4th = 4*th*(th*(1-p)*u - l6/2) = 2*th*(2*th*(1-p)*u - u^2 - u*(th*(1-p)+p/2))
    #         = 2*th*(u*(th*(1-p)-p/2) - u^2) = -2*th*Delta_th
    Delta_th_2 = 2 * u ** 2 - u * (2 * th * (1 - p) - p)  # = 2 * Delta_th
    S11_4th = 4 * p * th ** 2
    S12_4th = -th * Delta_th_2
    # S13*4th = 2*th*(p*u + l5) = 2*th*(p*u + u^2 - u*(th*(1-p)+p/2)) = th*(2*u^2 - u*(2*th*(1-p)-p))
    S13_4th = th * Delta_th_2
    S22_4th = 4 * th * u ** 2 - u ** 2 * (4 * th * (1 - p) + p) + p_beta_4th
    S33_4th = 4 * th * u ** 2 + p * u ** 2 - p_beta_4th
    S23_4th = 2 * th * (1 - p) * u ** 2 - 4 * th * u ** 2

    check(S12_4th + S13_4th == 0, "Thm 1(a) high-step: symbolic S12 + S13 == 0")
    check(S22_4th == S33_4th, "Thm 1(a) high-step: symbolic S22 == S33")
    check(S22_4th + S23_4th == 0, "Thm 1(a) high-step: symbolic S22 == -S23")
    # Exact rank-2 Schur identity: (4*p*th)*(S22 - a0^2/(p*th)) == 4*p*th * w_hi
    # Multiply S22_4th by 4*p*th and subtract 4*(S12_4th)^2 / (4*th) ... cleaner:
    # 16*p*th^2 * (S22 - S12^2/S11) = 4*p*th * S22_4th - S12_4th^2 / th ... multiply by th:
    # S11_4th * S22_4th - S12_4th^2 == 16 * p * th^3 * w_hi
    # Note 4*p*th * w_hi = 2*p*th*(1+p)*u^2 - Delta_th^2 = (1/4)*(8*p*th*(1+p)*u^2 - Delta_th_2^2)
    # So 16*p*th^3 * w_hi = th^2 * (8*p*th*(1+p)*u^2 - Delta_th_2^2)
    check(
        S11_4th * S22_4th - S12_4th ** 2 == th ** 2 * (8 * p * th * (1 + p) * u ** 2 - Delta_th_2 ** 2),
        "Thm 1(a) high-step: symbolic exact 2-square Schur identity",
    )

    # Low-step: Sd = u*(2*th*(1-p)+p), l5 = 0, l6 = Sd
    Sd_lo = u * (2 * th * (1 - p) + p)
    S12_lo_4th = 4 * th * th * (1 - p) * u - 2 * th * Sd_lo
    S13_lo_4th = 2 * th * p * u
    S22_lo_4th = 2 * th * Sd_lo - u ** 2 * (4 * th * (1 - p) + p) + p_beta_4th
    S33_lo_4th = 2 * th * Sd_lo + p * u ** 2 - p_beta_4th
    S23_lo_4th = 2 * th * (1 - p) * u ** 2 - 2 * th * Sd_lo
    check(S12_lo_4th + S13_lo_4th == 0, "Thm 1(a) low-step: symbolic S12 + S13 == 0")
    check(S22_lo_4th == S33_lo_4th, "Thm 1(a) low-step: symbolic S22 == S33")
    check(S22_lo_4th + S23_lo_4th == 0, "Thm 1(a) low-step: symbolic S22 == -S23")
    # S11_4th * S22_lo_4th - S12_lo_4th^2 == 4*p*th^2 * u*(2*th*(1-p)+p)*(2*th - u)
    check(
        S11_4th * S22_lo_4th - S12_lo_4th ** 2 == 4 * p * th ** 2 * u * (2 * th * (1 - p) + p) * (2 * th - u),
        "Thm 1(a) low-step: symbolic exact 2-square Schur identity",
    )

    # 1C. Symbolic determinant (3.9) of I_3 - M_LSVRG(x, p, u)
    c_p = 1 - u * x
    v_p = x * (1 - x)
    IM_lsvrg = [
        [1 - (c_p ** 2 + u ** 2 * v_p), 2 * u ** 2 * v_p, -u ** 2 * v_p],
        [-p * c_p, 1 - (1 - p) * c_p, Poly.const(0)],
        [-p, Poly.const(0), p],
    ]
    det_lsvrg = poly_det3(IM_lsvrg)
    expected_det = p * u * x * (2 * p + u * (2 - 3 * p - 2 * u) * x + (1 + p) * u ** 2 * x ** 2)
    check(det_lsvrg == expected_det, "Thm 1(c): symbolic exact det(I_3 - M_LSVRG) identity (3.9)")

    # 1D. Dense exact rational grid verification of Theorem 1(b) (including u = 1 and u > 1!)
    for p_val in [Fraction(1, 100), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(9, 10), Fraction(1, 1)]:
        lo_rad, _ = rat_sqrt_bounds(2 * p_val * (1 + p_val), 100000)
        u_star_lo = Fraction(1) - Fraction(3, 2) * p_val + lo_rad
        check(u_star_lo > 1, f"Thm 1: u*_LSVRG({p_val}) > 1")
        test_us = [Fraction(1, 4), Fraction(1, 2), Fraction(1, 1), u_star_lo - Fraction(1, 1000)]
        for u_val in test_us:
            # Find an explicit rational theta in (max(u/2, theta_min), 1)
            th_val = Fraction(1) - Fraction(1, 10000)
            # Pick a comfortable rational theta giving positive margin
            for cand in [Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(7, 8), Fraction(19, 20), Fraction(99, 100), Fraction(999, 1000), Fraction(9999, 10000)]:
                if 2 * cand <= u_val:
                    continue
                lhs_hi = u_val - (cand * (1 - p_val) - p_val / 2)
                if lhs_hi <= 0 or lhs_hi * lhs_hi < 2 * p_val * cand * (1 + p_val):
                    th_val = cand
                    break
            c_val = u_val * (2 * th_val * (1 - p_val) + p_val) / (2 * p_val)
            b_val = u_val * u_val * (2 * th_val * (1 - p_val) + p_val) / (4 * p_val * th_val)
            check(c_val > b_val, f"Thm 1(b) coercivity c > beta at p={p_val}, u={u_val}")
            Sd_val = max(2 * u_val * u_val, 2 * p_val * c_val)
            l5 = (Sd_val - 2 * p_val * c_val) / 2
            l6 = (Sd_val + 2 * p_val * c_val) / 2
            S = [
                [p_val * th_val, th_val * (1 - p_val) * u_val - l6 / 2, (p_val * u_val + l5) / 2],
                [th_val * (1 - p_val) * u_val - l6 / 2, Sd_val / 2 - u_val * u_val * (1 - p_val + p_val / (4 * th_val)) + p_val * b_val, (1 - p_val) * u_val * u_val / 2 - Sd_val / 2],
                [(p_val * u_val + l5) / 2, (1 - p_val) * u_val * u_val / 2 - Sd_val / 2, Sd_val / 2 + p_val * (u_val * u_val / (4 * th_val) - b_val)],
            ]
            psd, _, rank, _ = exact_ldlt_check(S)
            check(psd and rank == 2, f"Thm 1(b) exact rational LDL^T PSD rank-2 at p={p_val}, u={u_val}")
            check(2 * (1 - th_val) * u_val > 0, f"Thm 1(b) strict O(1/K) descent at p={p_val}, u={u_val}")

    # 1E. Exact rational boundary stationary covariances Sigma* > 0 for L-SVRG!
    # Case 1: p = 1, u* = 3/2, x* = 2/3 (n = 3, m = 2)
    # Case 2: p = 1/7, 2*p*(1+p) = 16/49 = (4/7)^2 => u* = 1 - 3/14 + 4/7 = 19/14, x* = (4/7)/(19/14 * 8/7) = 7/19 (n = 19, m = 7)!
    boundary_cases = [
        (Fraction(1, 1), Fraction(3, 2), Fraction(2, 3)),
        (Fraction(1, 7), Fraction(19, 14), Fraction(7, 19)),
    ]
    for p_b, u_b, x_b in boundary_cases:
        M_b = lsvrg_M_frac(x_b, p_b, u_b)
        IM_b = [[(Fraction(1) if i == j else Fraction(0)) - M_b[i][j] for j in range(3)] for i in range(3)]
        check(frac_det3(IM_b) == 0, f"Thm 1(c) exact boundary det(I-M)==0 at p={p_b}, u={u_b}, x={x_b}")
        c_b = Fraction(1) - u_b * x_b
        s_xw = p_b * c_b / (Fraction(1) - (Fraction(1) - p_b) * c_b)
        s_vec = [Fraction(1), s_xw, Fraction(1)]
        check(mat_vec3(M_b, s_vec) == s_vec, f"Thm 1(c) exact stationary eigenvector M s* == s* at p={p_b}")
        Sigma_b = [[Fraction(1), s_xw], [s_xw, Fraction(1)]]
        psd_sig, pd_sig, _, _ = exact_ldlt_check(Sigma_b)
        check(psd_sig and pd_sig, f"Thm 1(c) stationary covariance Sigma* strictly PD at p={p_b}")

    # 1F. Canonical deterministic initialization s_0 = (1, 1, 1) exponential divergence past u*(p)!
    div_cases = [
        (Fraction(1, 1), Fraction(3, 2) + Fraction(1, 10), Fraction(2, 3)),
        (Fraction(1, 2), Fraction(8, 5), Fraction(11, 20)),
        (Fraction(1, 7), Fraction(19, 14) + Fraction(1, 5), Fraction(7, 19)),
    ]
    for p_d, u_d, x_d in div_cases:
        M_d = lsvrg_M_frac(x_d, p_d, u_d)
        IM_d = [[(Fraction(1) if i == j else Fraction(0)) - M_d[i][j] for j in range(3)] for i in range(3)]
        check(frac_det3(IM_d) < 0, f"Thm 1(c) det(I-M) < 0 past frontier at p={p_d}, u={u_d}")
        s = [Fraction(1), Fraction(1), Fraction(1)]
        for _ in range(180):
            s = mat_vec3(M_d, s)
        check(s[0] > Fraction(1000), f"Thm 1(c) canonical init s_0=(1,1,1) diverges (E[x_180^2] > 1000) at p={p_d}, u={u_d}")


# ============================================================================
# 7. Theorem 2: Symbolic Proofs, All-(p,q) Domination & Super-(1/L) Rates
# ============================================================================

def verify_theorem_2() -> None:
    p = Poly.var("p")
    u = Poly.var("u")
    th = Poly.var("th")
    r = Poly.var("r")
    t = Poly.var("t")
    Sd = Poly.var("Sd")

    # 2A. Symbolic general-(p, u, th, rho) bisymmetric Schur identities
    # Clear denominator 4*th*(2*p - r):
    # beta_eq = u^2/(4*th) + (1-p)*u^2/(2*p - r)
    # 4*th*(2*p - r)*beta_eq = u^2*(2*p - r) + 4*th*(1-p)*u^2
    D_b = 4 * th * (2 * p - r)
    beta_num = u ** 2 * (2 * p - r) + 4 * th * (1 - p) * u ** 2
    # S22 = Sd/2 - u^2*(1 - p + p/(4*th)) + p*beta_eq
    # Multiply by 2*D_b = 8*th*(2*p - r):
    S22_cl = D_b * Sd - 2 * u ** 2 * (2 * p - r) * (4 * th * (1 - p) + p) + 2 * p * beta_num
    S33_cl = D_b * Sd + 2 * (p - r) * (u ** 2 * (2 * p - r) - beta_num)
    S23_cl = (1 - p) * u ** 2 * D_b - D_b * Sd

    expected_S22_cl = D_b * Sd - 8 * th * (1 - p) * (p - r) * u ** 2
    check(S22_cl == expected_S22_cl, "Thm 2(a): symbolic S22 formula")
    check(S33_cl == S22_cl, "Thm 2(a): symbolic S22 == S33 identically for all (p, u, th, rho)")
    check(
        S22_cl + S23_cl == 4 * th * (1 - p) * u ** 2 * r,
        "Thm 2(a): symbolic W11 + W12 = S22 + S23 == (1-p)*u^2*rho / (2*(2p-rho)) >= 0",
    )
    check(
        S22_cl - S23_cl == 2 * D_b * Sd - 4 * th * (1 - p) * u ** 2 * (4 * p - 3 * r),
        "Thm 2(a): symbolic S22 - S23 formula",
    )

    # 2B. Symbolic Theorem 2(b) at u = 1/2, th = 1/2, rho = t*p
    rho_tp = t * p
    # 8*(p - rho)*(2*p - rho)*(c - beta_eq)
    # c = (1 - rho)/(4*(p - rho)), beta_eq = 1/8 + (1-p)/(4*(2*p - rho))
    cb_cl = 2 * (1 - rho_tp) * (2 * p - rho_tp) - (p - rho_tp) * (2 * p - rho_tp) - 2 * (1 - p) * (p - rho_tp)
    check(cb_cl == p * (2 - 3 * rho_tp) + rho_tp ** 2, "Thm 2(b): symbolic c - beta_eq numerator")

    # 2*(p - rho)*m1 = (p - rho) - rho*(1 - rho)
    m1_cl = (p - rho_tp) - rho_tp * (1 - rho_tp)
    check(m1_cl == p * (1 - 2 * t + p * t ** 2), "Thm 2(b): symbolic m1 numerator")

    # 16*(p - rho)*(2*p - rho)*W_-
    W_minus_cl = 2 * (p - rho_tp) * (4 * p + 4 * p ** 2 - rho_tp - 3 * p * rho_tp) - (2 * p - rho_tp) ** 3
    check(
        W_minus_cl == p ** 2 * (2 * (1 - t) * (4 - t) - p * t * (2 - t ** 2)),
        "Thm 2(b): symbolic exact Schur identity N(p, t*p)",
    )

    # 2C. Dense exact rational verification of Theorem 2(b) across (p, q) in (0, 1]^2
    grid_vals = [Fraction(1, 1000), Fraction(1, 100), Fraction(1, 20), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1, 1)]
    for pv in grid_vals:
        for qv in grid_vals:
            rho_star = min(pv / 2, (pv * qv) / (pv + qv))
            rho_khr = min(qv / 6, pv / 2)
            rho_hof = min(qv / 5, pv / 3)
            rho_fl = min(qv / 8, pv / 2)
            check(rho_star >= rho_khr, f"Thm 2(b): rho_star >= rho_KHR at p={pv}, q={qv}")
            if qv < 3 * pv:
                check(rho_star > rho_khr, f"Thm 2(b): strict domination over KHR at p={pv}, q={qv}")
            check(rho_star > rho_hof, f"Thm 2(b): strict domination over Hofmann 2015 at p={pv}, q={qv}")
            check(rho_star >= rho_fl, f"Thm 2(b): rho_star >= rho_FL at p={pv}, q={qv}")

            # Direct 3x3 exact LDL^T verification of S at u=1/2, th=1/2, rho=rho_star
            u_v = Fraction(1, 2)
            th_v = Fraction(1, 2)
            c_v = (Fraction(1) - rho_star) / (4 * (pv - rho_star))
            b_v = Fraction(1, 8) + (Fraction(1) - pv) / (4 * (2 * pv - rho_star))
            l5_v = rho_star / 4
            l6_v = (Fraction(2) - rho_star) / 4
            Sd_v = Fraction(1, 2)
            m3_v = Fraction(1, 2)
            m1_v = Fraction(1, 2) - 2 * c_v * rho_star
            check(c_v > b_v, f"Thm 2(b) c > beta at p={pv}, q={qv}")
            check(m1_v > 0, f"Thm 2(b) m1 > 0 at p={pv}, q={qv}")
            check((m3_v + m1_v) * qv / 2 > (1 - th_v) * rho_star, f"Thm 2(b) ||X||^2 contraction at p={pv}, q={qv}")
            S = [
                [th_v * (pv - rho_star), th_v * (1 - pv) * u_v - l6_v / 2, ((pv - rho_star) * u_v + l5_v) / 2],
                [th_v * (1 - pv) * u_v - l6_v / 2, Sd_v / 2 - u_v * u_v * (1 - pv + pv / (4 * th_v)) + pv * b_v, (1 - pv) * u_v * u_v / 2 - Sd_v / 2],
                [((pv - rho_star) * u_v + l5_v) / 2, (1 - pv) * u_v * u_v / 2 - Sd_v / 2, Sd_v / 2 + (pv - rho_star) * (u_v * u_v / (4 * th_v) - b_v)],
            ]
            psd, pd, rank, _ = exact_ldlt_check(S)
            if pv < 1:
                check(psd and pd, f"Thm 2(b) S strictly PD at p={pv}, q={qv}")
            else:
                check(psd and rank == 2, f"Thm 2(b) S PSD rank 2 at p=1, q={qv}")

    # 2D. Theorem 2(c): Explicit exact rational certificates at gamma = 1/L and gamma = 11/(10*L) (up to >10x KHR!)
    super_cases = [
        (Fraction(1, 2), Fraction(1, 1), Fraction(1, 20), Fraction(2, 3), Fraction(83, 1000)),     # 9.96x KHR at u=1
        (Fraction(1, 4), Fraction(1, 1), Fraction(1, 50), Fraction(7, 10), Fraction(33, 1000)),    # 9.90x KHR at u=1
        (Fraction(1, 10), Fraction(1, 1), Fraction(1, 100), Fraction(3, 4), Fraction(149, 10000)), # 8.94x KHR at u=1
        (Fraction(1, 100), Fraction(1, 1), Fraction(1, 1000), Fraction(9, 10), Fraction(1, 1000)), # 6.00x KHR at u=1
        (Fraction(1, 2), Fraction(11, 10), Fraction(1, 20), Fraction(3, 4), Fraction(84, 1000)),   # 10.08x KHR at u=1.1
        (Fraction(1, 4), Fraction(11, 10), Fraction(1, 50), Fraction(4, 5), Fraction(32, 1000)),   # 9.60x KHR at u=1.1
        (Fraction(1, 10), Fraction(11, 10), Fraction(1, 100), Fraction(5, 6), Fraction(13, 1000)), # 7.80x KHR at u=1.1
    ]
    for pv, uv, qv, thv, rhov in super_cases:
        c_v = uv * (2 * thv * (1 - pv) + pv - rhov) / (2 * (pv - rhov))
        b_v = uv * uv / (4 * thv) + (1 - pv) * uv * uv / (2 * pv - rhov)
        Sd_v = max(2 * uv * uv, 2 * c_v * (pv - rhov))
        l5_v = (Sd_v - 2 * c_v * (pv - rhov)) / 2
        l6_v = (Sd_v + 2 * c_v * (pv - rhov)) / 2
        m3_v = 2 * (1 - thv) * uv
        m1_v = 2 * (1 - thv) * uv - 2 * c_v * rhov
        check(c_v > b_v, f"Thm 2(c) c > beta_eq at p={pv}, u={uv}")
        check(m1_v > 0, f"Thm 2(c) m1 > 0 at p={pv}, u={uv}")
        check((m3_v + m1_v) * qv / 2 >= (1 - thv) * rhov, f"Thm 2(c) ||X||^2 contraction at p={pv}, u={uv}")
        S = [
            [thv * (pv - rhov), thv * (1 - pv) * uv - l6_v / 2, ((pv - rhov) * uv + l5_v) / 2],
            [thv * (1 - pv) * uv - l6_v / 2, Sd_v / 2 - uv * uv * (1 - pv + pv / (4 * thv)) + pv * b_v, (1 - pv) * uv * uv / 2 - Sd_v / 2],
            [((pv - rhov) * uv + l5_v) / 2, (1 - pv) * uv * uv / 2 - Sd_v / 2, Sd_v / 2 + (pv - rhov) * (uv * uv / (4 * thv) - b_v)],
        ]
        psd, pd, _, _ = exact_ldlt_check(S)
        check(psd and pd, f"Thm 2(c) exact rational 3x3 LDL^T PD at p={pv}, u={uv}, rho={rhov}")
        check(rhov >= 6 * min(qv / 6, pv / 2), f"Thm 2(c) >= 6x KHR at p={pv}, u={uv}")


# ============================================================================
# 8. Theorem 3: SAGA Exact Quadratic Frontier & Separation from L-SVRG
# ============================================================================

def saga_M_frac(n: int, u: Fraction) -> list[list[Fraction]]:
    p1 = Fraction(1, n)
    p2 = Fraction(1) - p1
    a = Fraction(1) - u
    b = u * p2
    f = -u * p1
    return [
        [p1 * a * a + p2, p1 * 2 * a * b + p2 * 2 * f, p1 * b * b + p2 * f * f],
        [p1 * a, p1 * b + p2, p2 * f],
        [p1, Fraction(0), p2],
    ]


def verify_theorem_3() -> None:
    n = Poly.var("n")
    u = Poly.var("u")

    # 3A. Symbolic cleared determinant n^5 * det(I_3 - M_SAGA(n, u))
    # Multiply row 1 by n^2, row 2 by n^2, row 3 by n -> total factor n^5!
    # Row 1 of n^2*(I - M): [n*(2*u - u^2), 2*u^2*(n - 1), -u^2*(n - 1)]
    # Check Row 1 col 0: n^2*(1 - (1/n)*(1-u)^2 - (1 - 1/n)) = n*(1 - (1 - 2u + u^2)) = n*(2u - u^2)
    # Check Row 1 col 1: -n^2*(2*u*(1-u)*(n-1)/n^2 - 2*u*(n-1)/n^2) = 2*u^2*(n-1)
    # Check Row 1 col 2: -n^2*(u^2*(n-1)^2/n^3 + u^2*(n-1)/n^3) = -u^2*(n-1)
    # Row 2 of n^2*(I - M): [n*(u - 1), n - u*(n - 1), u*(n - 1)]
    # Row 3 of n*(I - M):   [-1, 0, 1]
    IM_saga_cl = [
        [n * (2 * u - u ** 2), 2 * u ** 2 * (n - 1), -(u ** 2) * (n - 1)],
        [n * (u - 1), n - u * (n - 1), u * (n - 1)],
        [Poly.const(-1), Poly.const(0), Poly.const(1)],
    ]
    det_cl = poly_det3(IM_saga_cl)
    P_n = 2 * n ** 2 - n * (2 * n - 1) * u - (2 * n - 1) * (n - 1) * u ** 2
    check(det_cl == u * P_n, "Thm 3(1): symbolic exact n^5 * det(I_3 - M_SAGA) identity (5.2)")

    # Cross-check cleared matrix entries against saga_M_frac at rational points
    for nv in [2, 3, 4, 7, 15]:
        for uv in [Fraction(1, 2), Fraction(7, 10), Fraction(1, 1)]:
            M = saga_M_frac(nv, uv)
            IM = [[(Fraction(1) if i == j else Fraction(0)) - M[i][j] for j in range(3)] for i in range(3)]
            lhs = Fraction(nv) ** 5 * frac_det3(IM)
            rhs = det_cl.eval_at({"n": Fraction(nv), "u": uv})
            check(lhs == rhs, f"Thm 3(1) matrix-to-poly cross-check n={nv}, u={uv}")

    # 3B. Symbolic identities P_n(1) = -(2n^2 - 4n + 1) and (3n - 2)^2 * P_n(2n/(3n-2)) = -2*n^3*(n - 1)
    P_at_1 = 2 * n ** 2 - n * (2 * n - 1) - (2 * n - 1) * (n - 1)
    check(P_at_1 == -(2 * n ** 2 - 4 * n + 1), "Thm 3(3): symbolic P_n(1) == -(2n^2 - 4n + 1)")
    P_at_crit_cl = (
        2 * n ** 2 * (3 * n - 2) ** 2
        - n * (2 * n - 1) * (2 * n) * (3 * n - 2)
        - (2 * n - 1) * (n - 1) * (2 * n) ** 2
    )
    check(P_at_crit_cl == -2 * n ** 3 * (n - 1), "Thm 3(2): symbolic (3n-2)^2 * P_n(2n/(3n-2)) == -2*n^3*(n-1)")

    # 3B-sub. Symbolic subcritical residual identity for Sigma(u) with s_2(u) = (n - (2n-1)*u) / D(u), D(u) = n - (n-1)*u:
    # Cleared vector v_cl = [D, n - (2n-1)*u, D]. Verify IM_saga_cl * v_cl == [u * P_n(u), 0, 0] identically!
    D_poly = n - (n - 1) * u
    s2_num = n - (2 * n - 1) * u
    v_cl = [D_poly, s2_num, D_poly]
    res_cl = [
        IM_saga_cl[i][0] * v_cl[0] + IM_saga_cl[i][1] * v_cl[1] + IM_saga_cl[i][2] * v_cl[2]
        for i in range(3)
    ]
    check(res_cl[0] == u * P_n, "Thm 3(2): symbolic subcritical row-1 residual (I-T)(Sigma(u))_11 == u*P_n(u)/(n^2*D)")
    check(res_cl[1] == Poly.const(0), "Thm 3(2): symbolic subcritical row-2 residual == 0")
    check(res_cl[2] == Poly.const(0), "Thm 3(2): symbolic subcritical row-3 residual == 0")

    # 3C. Exact QuadField boundary covariance Sigma* > 0 and all-n L-SVRG vs SAGA separation
    for nv in [2, 3, 4, 5, 10, 50, 100]:
        D_n = Fraction(10 * nv - 9, 2 * nv - 1)
        u_q = QuadField(Fraction(-nv, 2 * (nv - 1)), Fraction(nv, 2 * (nv - 1)), D_n)
        # Verify P_n(u_q) == 0 identically in Q(sqrt(D_n))
        P_eval = (
            QuadField(2 * nv * nv, 0, D_n)
            - u_q * (nv * (2 * nv - 1))
            - (u_q * u_q) * ((2 * nv - 1) * (nv - 1))
        )
        check(P_eval.is_zero(), f"Thm 3(1) exact QuadField root P_{nv}(u_q) == 0")
        check((u_q - Fraction(1)).sign() == -1, f"Thm 3(3) u_SAGA^quad({nv}) < 1")
        # Exact stationary covariance off-diagonal s2* = (n - (2n-1)*u_q) / (n - (n-1)*u_q) in (-1, 1)
        num_s2 = QuadField(nv, 0, D_n) - u_q * (2 * nv - 1)
        den_s2 = QuadField(nv, 0, D_n) - u_q * (nv - 1)
        check(den_s2.sign() == 1, f"Thm 3(2) denominator > 0 at n={nv}")
        s2_star = num_s2 / den_s2
        check((QuadField(1, 0, D_n) - s2_star).sign() == 1, f"Thm 3(2) s2* < 1 at n={nv}")
        check((QuadField(1, 0, D_n) + s2_star).sign() == 1, f"Thm 3(2) s2* > -1 at n={nv}")
        # Check stationary eigenvector equation in Q(sqrt(D_n)): row 1 of (I - M) s* == 0
        # Row 1 of n^2*(I-M) applied to [1, s2*, 1]: n*(2u - u^2) + 2*u^2*(n-1)*s2* - u^2*(n-1) == 0
        r1 = (u_q * 2 - u_q * u_q) * nv + (u_q * u_q) * (2 * (nv - 1)) * s2_star - (u_q * u_q) * (nv - 1)
        check(r1.is_zero(), f"Thm 3(2) exact QuadField stationary equation M s* == s* at n={nv}")

        # Verify L-SVRG(p=1/n) > 1 > u_SAGA^quad(n)
        D_lsvrg = Fraction(2 * (nv + 1), nv * nv)
        u_lsvrg = QuadField(Fraction(2 * nv - 3, 2 * nv), Fraction(1), D_lsvrg)
        check((u_lsvrg - Fraction(1)).sign() == 1, f"Thm 3(3) u*_LSVRG(1/{nv}) > 1")

    # 3D. Canonical deterministic initialization s_0 = (1, 1, 1) exponential divergence past u_SAGA^quad(n)
    # including directly at u = 1 (gamma = 1/L, inside the L-SVRG vs. SAGA separation band)!
    for nv, uv, steps in [
        (2, Fraction(1, 1), 180),
        (3, Fraction(1, 1), 180),
        (4, Fraction(1, 1), 180),
        (10, Fraction(1, 1), 350),
        (2, Fraction(95, 100), 400),
    ]:
        M_d = saga_M_frac(nv, uv)
        IM_d = [[(Fraction(1) if i == j else Fraction(0)) - M_d[i][j] for j in range(3)] for i in range(3)]
        check(frac_det3(IM_d) < 0, f"Thm 3(2) det(I-M_SAGA) < 0 past frontier at n={nv}, u={uv}")
        s = [Fraction(1), Fraction(1), Fraction(1)]
        for _ in range(steps):
            s = mat_vec3(M_d, s)
        check(s[0] > Fraction(1000), f"Thm 3(2) canonical init s_0=(1,1,1) diverges (E[x_{steps}^2] > 1000) at n={nv}, u={uv}")


# ============================================================================
# 9. Theorem 4: Variance-Cancelling Convex SAGA Beyond 1/(3L) and 1/(2L)
# ============================================================================

def verify_theorem_4() -> None:
    n = Poly.var("n")
    u = Poly.var("u")
    s = Poly.var("s")
    ds = Poly.var("ds")

    # 4A. Symbolic identities (6.7), (6.11), and (6.12)
    Q_n = 4 * (n - 1) ** 2 * u ** 2 - 2 * (2 * n ** 2 - 6 * n + 3) * u + n * (n - 4)
    Q_half_cl = (n - 1) ** 2 - (2 * n ** 2 - 6 * n + 3) + n * (n - 4)
    check(Q_half_cl == -2, "Thm 4: symbolic Q_n(1/2) == -2 identically for all n")

    # Discriminant identity: (2n^2 - 6n + 3)^2 - 4*(n - 1)^2 * n*(n - 4) == 12*n^2 - 20*n + 9
    disc_q = (2 * n ** 2 - 6 * n + 3) ** 2 - 4 * (n - 1) ** 2 * n * (n - 4)
    check(disc_q == 12 * n ** 2 - 20 * n + 9, "Thm 4: symbolic discriminant of Q_n(u)")
    check(
        12 * n ** 2 - 20 * n + 9 == 12 * (n - 1) ** 2 + 4 * (n - 1) + 1,
        "Thm 4: symbolic positivity of discriminant 12n^2 - 20n + 9 > 0",
    )

    # Exact symbolic determinant of M_mean (6.11) cleared by (1 - s):
    # M11 = u*(1 - s), M12 = (n - 1)*u*(u - s), (1 - s)*M22 = u*(s - (2n - 1)*(1 - s)*(u - s))
    M11_p = u * (1 - s)
    M12_p = (n - 1) * u * (u - s)
    M22_cl = u * (s - (2 * n - 1) * (1 - s) * (u - s))
    det_M_cl = M11_p * M22_cl - (1 - s) * (M12_p ** 2)
    g_ns = s - (2 * n - 1) * (1 - s) * (u - s) - (n - 1) ** 2 * (u - s) ** 2
    check(det_M_cl == (u ** 2) * (1 - s) * g_ns, "Thm 4: symbolic cleared (1-s)*det(M_mean) == u^2*(1-s)*g_n(s; u) (6.11)")
    # Substitute s = 1/2 - ds:
    s_sub = Fraction(1, 2) - ds
    g_sub = s_sub - (2 * n - 1) * (1 - s_sub) * (u - s_sub) - (n - 1) ** 2 * (u - s_sub) ** 2
    B_poly = 1 + (2 * n - 1) * u + (n - 1) ** 2 * (2 * u - 1)
    expected_g_sub = (-Fraction(1, 4)) * Q_n - B_poly * ds - n ** 2 * ds ** 2
    check(g_sub == expected_g_sub, "Thm 4: symbolic exact delta_s expansion g_n(1/2 - ds; u) (6.12)")

    # Check exact special value u_SAGA^nl(4) = 11/18!
    check(Q_n.eval_at({"n": Fraction(4), "u": Fraction(11, 18)}) == 0, "Thm 4: exact rational root u_SAGA^nl(4) == 11/18")

    # 4B. Dense exact rational verification of Theorem 4 across n in {2, 3, 4, 5, 10, 50, 100}
    for nv in [2, 3, 4, 5, 10, 50, 100]:
        disc_val = Fraction(12 * nv * nv - 20 * nv + 9)
        lo_d, hi_d = rat_sqrt_bounds(disc_val, 100000)
        u_nl_lo = (Fraction(2 * nv * nv - 6 * nv + 3) + lo_d) / Fraction(4 * (nv - 1) ** 2)
        u_nl_hi = (Fraction(2 * nv * nv - 6 * nv + 3) + hi_d) / Fraction(4 * (nv - 1) ** 2)
        check(u_nl_lo > Fraction(1, 2), f"Thm 4: u_SAGA^nl({nv}) > 1/2")
        # Certify u_SAGA^nl(n) < u_SAGA^quad(n) strictly via upper bound of u_nl vs lower bound of u_quad!
        lo_q, _ = rat_sqrt_bounds(Fraction(10 * nv - 9, 2 * nv - 1), 100000)
        u_quad_lo = Fraction(nv, 2 * (nv - 1)) * (lo_q - 1)
        check(u_nl_hi < u_quad_lo, f"Thm 4 vs Thm 3: certified u_SAGA^nl({nv})_hi < u_SAGA^quad({nv})_lo")

        test_us = [Fraction(1, 3), Fraction(4, 9), Fraction(1, 2), u_nl_lo - Fraction(1, 10000)]
        for uv in test_us:
            if uv < Fraction(1, 2):
                sv = uv
                av = uv / (Fraction(1) - uv)
                cv = nv * av * uv
                bv = Fraction(0)
            else:
                Qv = 4 * (nv - 1) ** 2 * uv * uv - 2 * (2 * nv * nv - 6 * nv + 3) * uv + nv * (nv - 4)
                check(Qv < 0, f"Thm 4: Q_{nv}({uv}) < 0")
                g_half = -Qv / 4
                Bv = Fraction(1) + (2 * nv - 1) * uv + (nv - 1) ** 2 * (2 * uv - 1)
                delta_s = min(Fraction(1, 4), g_half / (Bv + Fraction(nv * nv, 2)))
                sv = Fraction(1, 2) - delta_s
                av = sv / (Fraction(1) - sv)
                cv = nv * av * uv
                bv = nv * nv * uv * (uv - sv)
            check(Fraction(0) <= bv < cv, f"Thm 4: coercivity 0 <= beta < c at n={nv}, u={uv}")
            check(2 * uv * (1 - av) > 0, f"Thm 4: strict O(1/K) descent at n={nv}, u={uv}")
            # Centered block exact check: u^2 - beta/n^2 == s*u
            check(uv * uv - bv / Fraction(nv * nv) == sv * uv, f"Thm 4: centered variance exact identity at n={nv}, u={uv}")
            # Mean 2x2 matrix exact LDL^T PD check!
            p_inv = Fraction(1, nv)
            tv = bv * p_inv
            M_mean = [
                [uv - uv * uv + p_inv * tv, (Fraction(1) - p_inv) * tv],
                [(Fraction(1) - p_inv) * tv, av * uv - (Fraction(2) - p_inv) * tv],
            ]
            psd, pd, _, _ = exact_ldlt_check(M_mean)
            check(psd and pd, f"Thm 4: exact rational 2x2 LDL^T PD of M_mean at n={nv}, u={uv}")


# ============================================================================
# 10. Strong Adversarial Negative Controls
# ============================================================================

def verify_negative_controls() -> None:
    # NC1: Perturb L-SVRG step size past u*(1) = 3/2 -> w_hi < 0, S NOT PSD, det(I - M) < 0
    p1 = Fraction(1)
    u_bad = Fraction(3, 2) + Fraction(1, 1000)
    th1 = Fraction(1)
    Delta_bad = u_bad * u_bad - u_bad * (th1 * (1 - p1) - p1 / 2)
    w_hi_bad = (1 + p1) * u_bad * u_bad / 2 - Delta_bad * Delta_bad / (4 * p1 * th1)
    check(w_hi_bad < 0, "NC1: L-SVRG w_hi < 0 past boundary u = 3/2 + 1/1000")
    Sd_bad = 2 * u_bad * u_bad
    c_bad = u_bad * (2 - p1) / (2 * p1)
    b_bad = u_bad * u_bad * (2 - p1) / (4 * p1)
    l5_bad = (Sd_bad - 2 * p1 * c_bad) / 2
    l6_bad = (Sd_bad + 2 * p1 * c_bad) / 2
    S_bad = [
        [p1, -l6_bad / 2, (p1 * u_bad + l5_bad) / 2],
        [-l6_bad / 2, Sd_bad / 2 - u_bad * u_bad / 4 + p1 * b_bad, -Sd_bad / 2],
        [(p1 * u_bad + l5_bad) / 2, -Sd_bad / 2, Sd_bad / 2 + p1 * (u_bad * u_bad / 4 - b_bad)],
    ]
    psd_bad, _, _, _ = exact_ldlt_check(S_bad)
    check(not psd_bad, "NC1: L-SVRG 3x3 matrix S fails PSD past boundary")
    M_bad = lsvrg_M_frac(Fraction(2, 3), p1, u_bad)
    IM_bad = [[(Fraction(1) if i == j else Fraction(0)) - M_bad[i][j] for j in range(3)] for i in range(3)]
    check(frac_det3(IM_bad) < 0, "NC1: L-SVRG det(I - M) < 0 past boundary")

    # NC2: Drop coercivity assumption u < 2*theta in Theorem 1(a) -> c < beta AND explicit negative V_k on f_i(x) = x^2/2
    p2 = Fraction(1, 2)
    u_nc2 = Fraction(5, 4)
    th_nc2 = Fraction(1, 2)  # violates u < 2*theta since 5/4 > 1
    c_nc2 = u_nc2 * (2 * th_nc2 * (1 - p2) + p2) / (2 * p2)
    b_nc2 = u_nc2 * u_nc2 * (2 * th_nc2 * (1 - p2) + p2) / (4 * p2 * th_nc2)
    check(c_nc2 < b_nc2, "NC2: dropping u < 2*theta breaks coercivity c < beta")
    # Explicit unit-curvature quadratic f(x) = (1/2)*x^2 (L=1, x*=0) at (x, w) = (-1/8, 1):
    x_nc2, w_nc2 = Fraction(-1, 8), Fraction(1)
    V_nc2 = (
        (Fraction(1) - th_nc2) * x_nc2 * x_nc2
        + th_nc2 * (x_nc2 - w_nc2 + (u_nc2 / (2 * th_nc2)) * w_nc2) ** 2
        + 2 * c_nc2 * (w_nc2 * w_nc2 / 2)
        - b_nc2 * (w_nc2 * w_nc2)
    )
    check(V_nc2 == Fraction(-19, 64) and V_nc2 < 0, "NC2: explicit negative potential V = -19/64 < 0 at (x, w) = (-1/8, 1)")

    # NC3: Theorem 2(b) rate pushed too high inside admissible domain rho < p (t = 19/20, p = 1/2 -> rho = 19/40 < p)
    p3 = Fraction(1, 2)
    t_bad = Fraction(19, 20)
    rho_bad = t_bad * p3
    check(Fraction(0) < rho_bad < p3, "NC3: rho = 19/40 lies strictly inside admissible domain (0, p)")
    m1_bad = (Fraction(1) - 2 * t_bad + p3 * t_bad * t_bad) / (2 * (Fraction(1) - t_bad))
    W_minus_bad = (
        p3 * p3 * (2 * (1 - t_bad) * (4 - t_bad) - p3 * t_bad * (2 - t_bad * t_bad))
    ) / (16 * (p3 - rho_bad) * (2 * p3 - rho_bad))
    check(m1_bad < 0 and W_minus_bad < 0, "NC3: Theorem 2(b) fails with m1 < 0 and W_- < 0 at admissible t = 19/20")

    # NC4: SAGA Theorem 4 perturbed just past exact rational u_SAGA^nl(4) = 11/18
    n4 = 4
    u4_bad = Fraction(11, 18) + Fraction(1, 1000)
    Q4_bad = 4 * (n4 - 1) ** 2 * u4_bad * u4_bad - 2 * (2 * n4 * n4 - 6 * n4 + 3) * u4_bad + n4 * (n4 - 4)
    check(Q4_bad > 0, "NC4: Q_4(11/18 + 1/1000) > 0 past Theorem 4 boundary")
    g4_bad = Fraction(1, 2) - (2 * n4 - 1) * Fraction(1, 2) * (u4_bad - Fraction(1, 2)) - (n4 - 1) ** 2 * (u4_bad - Fraction(1, 2)) ** 2
    check(g4_bad < 0, "NC4: det(M_mean) < 0 past Theorem 4 boundary")

    # NC5: Flip sign of -beta*||v_bar||^2 to +beta*||v_bar||^2 in SAGA at n=2, u=3/5 -> centered block fails
    n5 = 2
    u5 = Fraction(3, 5)
    # With +beta >= 0, effective variance coefficient is u^2 + beta/n^2 >= u^2 = 9/25 > u/2 = 3/10 (for any a <= 1)
    check(u5 * u5 > u5 / 2, "NC5: flipping -beta to +beta fails SAGA centered variance check for u > 1/2")

    # NC6: SAGA Theorem 3 past exact quadratic ceiling at n=2 (u = 1 > sqrt(11/3) - 1)
    M_s_bad = saga_M_frac(2, Fraction(1))
    IM_s_bad = [[(Fraction(1) if i == j else Fraction(0)) - M_s_bad[i][j] for j in range(3)] for i in range(3)]
    check(frac_det3(IM_s_bad) < 0, "NC6: SAGA det(I - M_SAGA) < 0 at n=2, u=1")


def main() -> int:
    verify_helpers()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_negative_controls()
    print(f"ALL {_CHECK_COUNT} EXACT ZERO-FLOAT CHECKS PASSED (Theorems 1-4 + Helpers + Negative Controls).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
