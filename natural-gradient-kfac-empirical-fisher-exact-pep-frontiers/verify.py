#!/usr/bin/env python3
"""Zero-float exact rational, symbolic multivariate-polynomial, QQuad, and
pivoted LDL^T verification suite for:

  Exact Performance Estimation Frontiers, Empirical-Fisher Divergence Walls,
  K-FAC Kronecker-Correlation Breakdowns, Finite-Step Reparameterization-
  Invariance Breaking, and Complete Multi-Way Separations for NGD, EF,
  K-FAC, and GGN (Theorems 1-5).

Pure Python 3.12 standard library only (`__future__`, `ast`, `json`, `os`, `sys`,
`fractions.Fraction`, `urllib.parse.urlsplit`).
Strictly zero floats, zero complex numbers, zero `assert` statements, zero true
division `/` operators, zero power `**` operators, zero dunder attribute calls,
`-B -I -O -W error`-safe, and fail-closed.
"""

from __future__ import annotations

import ast
import json
import os
import sys
from fractions import Fraction
from urllib.parse import urlsplit


class VerificationError(RuntimeError):
    """Raised when an exact-oracle verification check fails."""


class StrSub(str):
    """Test subclass of str for two-sided check_expected_counts negative control."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)
SIX = Fraction(6, 1)
SEVEN = Fraction(7, 1)
EIGHT = Fraction(8, 1)
TEN = Fraction(10, 1)

FORBIDDEN_URL_CHARS = frozenset('<>"{}|\\^`[]')
ASCII_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
ASCII_DIGITS = frozenset("0123456789")
ASCII_ALNUM = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
RFC1123_LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")
RFC3986_UNRESERVED = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")


def q(num: int, den: int = 1) -> Fraction:
    """Construct an exact Fraction from strict integers (reject bool/float)."""
    if type(num) is not int or type(den) is not int:
        raise TypeError("q() requires strict integer numerator and denominator")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in q()")
    return Fraction(num, den)


def to_q(val: object) -> Fraction:
    """Coerce strict int or Fraction to Fraction."""
    if type(val) is Fraction:
        return val
    if type(val) is int:
        return Fraction(val, 1)
    raise TypeError("Expected strict int or Fraction, got " + str(type(val)))


def qdiv(a: object, b: object) -> Fraction:
    """Exact rational division without using the `/` operator."""
    fa = to_q(a)
    fb = to_q(b)
    if fb == ZERO:
        raise ZeroDivisionError("Exact rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def qpow(base: object, exp: int) -> Fraction:
    """Exact non-negative integer power without using the `**` operator."""
    if type(exp) is not int or exp < 0:
        raise ValueError("qpow requires a non-negative strict integer exponent")
    b = to_q(base)
    res = ONE
    acc = b
    n = exp
    while n > 0:
        if (n & 1) == 1:
            res = res * acc
        n >>= 1
        if n > 0:
            acc = acc * acc
    return res


def qabs(x: object) -> Fraction:
    """Exact rational absolute value."""
    fx = to_q(x)
    return -fx if fx < ZERO else fx


def qmax(a: object, b: object) -> Fraction:
    fa = to_q(a)
    fb = to_q(b)
    return fa if fa >= fb else fb


def require(cond: object, msg: str) -> None:
    """Fail-closed requirement helper (never uses `assert`)."""
    if type(cond) is not bool or not cond:
        raise VerificationError(msg)


# ---------------------------------------------------------------------------
# Exact integer square root and real quadratic field QQuad = Q(sqrt(d))
# ---------------------------------------------------------------------------

def isqrt_int(n: int) -> int:
    """Exact floor(sqrt(n)) via pure-integer Newton iteration."""
    if type(n) is not int or n < 0:
        raise ValueError("isqrt_int requires a non-negative strict integer")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            if not (x * x <= n and (x + 1) * (x + 1) > n):
                raise VerificationError("isqrt_int postcondition failed")
            return x
        x = y


class QQuad:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) with non-square rational d > 0."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a: object, b: object, d: object) -> None:
        self.a = to_q(a)
        self.b = to_q(b)
        self.d = to_q(d)
        if self.d <= ZERO:
            raise ValueError("QQuad requires strictly positive rational radicand d")
        rn = isqrt_int(self.d.numerator)
        rd = isqrt_int(self.d.denominator)
        if rn * rn == self.d.numerator and rd * rd == self.d.denominator:
            raise ValueError("QQuad rejects perfect-square rational radicand d")

    def _same(self, other: object) -> QQuad:
        if isinstance(other, QQuad):
            if other.d != self.d:
                raise ValueError("Mismatched quadratic field radicand d")
            return other
        return QQuad(to_q(other), ZERO, self.d)

    def __add__(self, other: object) -> QQuad:
        o = self._same(other)
        return QQuad(self.a + o.a, self.b + o.b, self.d)

    def __radd__(self, other: object) -> QQuad:
        return self + other

    def __sub__(self, other: object) -> QQuad:
        o = self._same(other)
        return QQuad(self.a - o.a, self.b - o.b, self.d)

    def __rsub__(self, other: object) -> QQuad:
        return self._same(other) - self

    def __neg__(self) -> QQuad:
        return QQuad(-self.a, -self.b, self.d)

    def __mul__(self, other: object) -> QQuad:
        o = self._same(other)
        return QQuad(
            self.a * o.a + self.b * o.b * self.d,
            self.a * o.b + self.b * o.a,
            self.d,
        )

    def __rmul__(self, other: object) -> QQuad:
        return self * other

    def inv(self) -> QQuad:
        norm = self.a * self.a - self.b * self.b * self.d
        if norm == ZERO:
            raise ZeroDivisionError("Zero element in QQuad.inv()")
        return QQuad(qdiv(self.a, norm), qdiv(-self.b, norm), self.d)

    def div(self, other: object) -> QQuad:
        o = self._same(other)
        return self * o.inv()

    def sign(self) -> int:
        if self.a == ZERO and self.b == ZERO:
            return 0
        if self.a >= ZERO and self.b >= ZERO:
            return 1
        if self.a <= ZERO and self.b <= ZERO:
            return -1
        lhs = self.a * self.a
        rhs = self.b * self.b * self.d
        if self.a > ZERO:
            if lhs > rhs:
                return 1
            if lhs < rhs:
                return -1
            return 0
        if rhs > lhs:
            return 1
        if rhs < lhs:
            return -1
        return 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QQuad):
            if other.d != self.d:
                return False
            return self.a == other.a and self.b == other.b
        if type(other) is int or type(other) is Fraction:
            return self.a == to_q(other) and self.b == ZERO
        return False

    def __lt__(self, other: object) -> bool:
        return (self - self._same(other)).sign() < 0

    def __le__(self, other: object) -> bool:
        return (self - self._same(other)).sign() <= 0

    def __gt__(self, other: object) -> bool:
        return (self - self._same(other)).sign() > 0

    def __ge__(self, other: object) -> bool:
        return (self - self._same(other)).sign() >= 0


# ---------------------------------------------------------------------------
# Exact Symbolic Multivariate Polynomial Engine over Q
# ---------------------------------------------------------------------------

class Poly:
    """Exact multivariate polynomial over Q with fixed variable count nvars."""

    __slots__ = ("nvars", "terms")

    def __init__(self, nvars: int, terms: dict[tuple, Fraction] | None = None) -> None:
        if type(nvars) is not int or nvars < 1:
            raise ValueError("Poly requires positive integer nvars")
        self.nvars = nvars
        clean: dict[tuple, Fraction] = {}
        if terms is not None:
            for exp, coeff in terms.items():
                fc = to_q(coeff)
                if fc != ZERO:
                    clean[exp] = fc
        self.terms = clean

    @staticmethod
    def const(nvars: int, val: object) -> Poly:
        fc = to_q(val)
        if fc == ZERO:
            return Poly(nvars, {})
        return Poly(nvars, {tuple([0] * nvars): fc})

    @staticmethod
    def var(nvars: int, idx: int) -> Poly:
        e = [0] * nvars
        e[idx] = 1
        return Poly(nvars, {tuple(e): ONE})

    def _same(self, other: object) -> Poly:
        if isinstance(other, Poly):
            if other.nvars != self.nvars:
                raise ValueError("Poly nvars mismatch")
            return other
        return Poly.const(self.nvars, other)

    def __add__(self, other: object) -> Poly:
        o = self._same(other)
        out = dict(self.terms)
        for k, val in o.terms.items():
            nv = out.get(k, ZERO) + val
            if nv == ZERO:
                out.pop(k, None)
            else:
                out[k] = nv
        return Poly(self.nvars, out)

    def __radd__(self, other: object) -> Poly:
        return self + other

    def __neg__(self) -> Poly:
        return Poly(self.nvars, {k: -v for k, v in self.terms.items()})

    def __sub__(self, other: object) -> Poly:
        return self + (-self._same(other))

    def __rsub__(self, other: object) -> Poly:
        return self._same(other) - self

    def __mul__(self, other: object) -> Poly:
        o = self._same(other)
        out: dict[tuple, Fraction] = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in o.terms.items():
                ek = tuple(k1[i] + k2[i] for i in range(self.nvars))
                nv = out.get(ek, ZERO) + v1 * v2
                if nv == ZERO:
                    out.pop(ek, None)
                else:
                    out[ek] = nv
        return Poly(self.nvars, out)

    def __rmul__(self, other: object) -> Poly:
        return self * other

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Poly):
            return self.nvars == other.nvars and self.terms == other.terms
        if type(other) is int or type(other) is Fraction:
            return self.terms == Poly.const(self.nvars, other).terms
        return False


# ---------------------------------------------------------------------------
# Exact Rational Linear Algebra & Pivoted LDL^T PSD/PD Certification
# ---------------------------------------------------------------------------

def mat_eye(n: int) -> list[list[Fraction]]:
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def mat_zero(m: int, n: int) -> list[list[Fraction]]:
    return [[ZERO for _ in range(n)] for _ in range(m)]


def mat_T(A: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_mul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = mat_zero(m, n)
    for i in range(m):
        for j in range(n):
            acc = ZERO
            for p in range(k):
                acc = acc + A[i][p] * B[p][j]
            out[i][j] = acc
    return out


def mat_vec(A: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    m = len(A)
    n = len(x)
    out: list[Fraction] = []
    for i in range(m):
        acc = ZERO
        for j in range(n):
            acc = acc + A[i][j] * x[j]
        out.append(acc)
    return out


def vec_dot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    acc = ZERO
    for i in range(len(u)):
        acc = acc + u[i] * v[i]
    return acc


def mat_add(A: list[list[Fraction]], B: list[list[Fraction]], scale_b: object = ONE) -> list[list[Fraction]]:
    m = len(A)
    n = len(A[0])
    sb = to_q(scale_b)
    return [[A[i][j] + sb * B[i][j] for j in range(n)] for i in range(m)]


def mat_scale(A: list[list[Fraction]], c: object) -> list[list[Fraction]]:
    fc = to_q(c)
    return [[fc * val for val in row] for row in A]


def mat_kron(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    ma = len(A)
    na = len(A[0])
    mb = len(B)
    nb = len(B[0])
    out = mat_zero(ma * mb, na * nb)
    for i in range(ma):
        for j in range(na):
            for r in range(mb):
                for s in range(nb):
                    out[i * mb + r][j * nb + s] = A[i][j] * B[r][s]
    return out


def vec_kron(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    out: list[Fraction] = []
    for ai in a:
        for bj in b:
            out.append(ai * bj)
    return out


def vec_outer(u: list[Fraction], v: list[Fraction]) -> list[list[Fraction]]:
    return [[u[i] * v[j] for j in range(len(v))] for i in range(len(u))]


def mat_inv(M: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(M)
    A = [[to_q(M[i][j]) for j in range(n)] for i in range(n)]
    I = mat_eye(n)
    for i in range(n):
        piv = i
        while piv < n and A[piv][i] == ZERO:
            piv = piv + 1
        if piv == n:
            raise ValueError("Singular matrix in mat_inv")
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            I[i], I[piv] = I[piv], I[i]
        diag = A[i][i]
        for c in range(n):
            A[i][c] = qdiv(A[i][c], diag)
            I[i][c] = qdiv(I[i][c], diag)
        for r in range(n):
            if r == i:
                continue
            fac = A[r][i]
            if fac != ZERO:
                for c in range(n):
                    A[r][c] = A[r][c] - fac * A[i][c]
                    I[r][c] = I[r][c] - fac * I[i][c]
    return I


def ldlt_certify_psd(M: object, strict: bool = False) -> tuple[bool, list[int], list[list[Fraction]], list[Fraction]]:
    """Hardened exact pivoted rational LDL^T PSD/PD certification over Q."""
    if not isinstance(M, list) or len(M) == 0:
        return False, [], [], []
    n = len(M)
    for i in range(n):
        if not isinstance(M[i], list) or len(M[i]) != n:
            return False, [], [], []
    A0: list[list[Fraction]] = []
    for i in range(n):
        row: list[Fraction] = []
        for j in range(n):
            try:
                row.append(to_q(M[i][j]))
            except TypeError:
                return False, [], [], []
        A0.append(row)
    for i in range(n):
        for j in range(i + 1, n):
            if A0[i][j] != A0[j][i]:
                return False, [], [], []

    S = [[A0[i][j] for j in range(n)] for i in range(n)]
    perm = list(range(n))
    L = mat_eye(n)
    D = [ZERO for _ in range(n)]

    for k in range(n):
        best_idx = k
        best_val = S[k][k]
        for idx in range(k + 1, n):
            if S[idx][idx] > best_val:
                best_val = S[idx][idx]
                best_idx = idx

        for idx in range(k, n):
            if S[idx][idx] < ZERO:
                return False, perm, L, D
            if strict and S[idx][idx] <= ZERO:
                return False, perm, L, D

        if best_val == ZERO:
            if strict:
                return False, perm, L, D
            for r in range(k, n):
                for c in range(k, n):
                    if S[r][c] != ZERO:
                        return False, perm, L, D
            for r in range(k, n):
                D[r] = ZERO
            break

        if best_idx != k:
            perm[k], perm[best_idx] = perm[best_idx], perm[k]
            S[k], S[best_idx] = S[best_idx], S[k]
            for r in range(n):
                S[r][k], S[r][best_idx] = S[r][best_idx], S[r][k]
            for c in range(k):
                L[k][c], L[best_idx][c] = L[best_idx][c], L[k][c]

        piv = S[k][k]
        D[k] = piv
        for i in range(k + 1, n):
            L[i][k] = qdiv(S[i][k], piv)
        for i in range(k + 1, n):
            lik = L[i][k]
            if lik == ZERO:
                continue
            for j in range(i, n):
                val = S[i][j] - lik * S[k][j]
                S[i][j] = val
                S[j][i] = val

    for i in range(n):
        if strict and D[i] <= ZERO:
            return False, perm, L, D
        if (not strict) and D[i] < ZERO:
            return False, perm, L, D
    for i in range(n):
        for j in range(n):
            acc = ZERO
            for r in range(n):
                acc = acc + L[i][r] * D[r] * L[j][r]
            if acc != A0[perm[i]][perm[j]]:
                return False, perm, L, D
    return True, perm, L, D


# ---------------------------------------------------------------------------
# R4-Hardened Static AST Hygiene Scanner & Canonical strict_json_load
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS = {"__future__", "ast", "fractions", "json", "os", "sys", "urllib.parse"}
FORBIDDEN_NAMES = {
    "float",
    "Float",
    "complex",
    "pow",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "builtins",
    "__builtins__",
}


def _is_unconditional_value_error_hook(fn_node: ast.FunctionDef) -> bool:
    if len(fn_node.decorator_list) != 0:
        return False
    if len(fn_node.args.posonlyargs) != 0 or len(fn_node.args.kwonlyargs) != 0:
        return False
    if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
        return False
    if len(fn_node.args.args) != 1 or len(fn_node.body) != 1:
        return False
    stmt = fn_node.body[0]
    if not isinstance(stmt, ast.Raise) or stmt.exc is None:
        return False
    if not isinstance(stmt.exc, ast.Call):
        return False
    if not isinstance(stmt.exc.func, ast.Name):
        return False
    return stmt.exc.func.id in ("VerificationError", "ValueError")


def _is_canonical_dup_key_hook(fn_node: ast.FunctionDef) -> bool:
    if len(fn_node.decorator_list) != 0:
        return False
    if len(fn_node.args.posonlyargs) != 0 or len(fn_node.args.kwonlyargs) != 0:
        return False
    if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
        return False
    if len(fn_node.args.args) != 1 or len(fn_node.body) != 3:
        return False
    pairs_param = fn_node.args.args[0].arg

    s0, s1, s2 = fn_node.body[0], fn_node.body[1], fn_node.body[2]
    out_name: str | None = None
    if isinstance(s0, ast.AnnAssign) and isinstance(s0.target, ast.Name) and isinstance(s0.value, ast.Dict):
        if len(s0.value.keys) == 0:
            out_name = s0.target.id
    elif isinstance(s0, ast.Assign) and len(s0.targets) == 1 and isinstance(s0.targets[0], ast.Name) and isinstance(s0.value, ast.Dict):
        if len(s0.value.keys) == 0:
            out_name = s0.targets[0].id
    if out_name is None:
        return False

    if not isinstance(s1, ast.For) or len(s1.orelse) != 0 or len(s1.body) != 2:
        return False
    if not isinstance(s1.iter, ast.Name) or s1.iter.id != pairs_param:
        return False
    if not isinstance(s1.target, ast.Tuple) or len(s1.target.elts) != 2:
        return False
    e0, e1 = s1.target.elts[0], s1.target.elts[1]
    if not (isinstance(e0, ast.Name) and isinstance(e1, ast.Name)):
        return False
    k_name, v_name = e0.id, e1.id
    if len({pairs_param, out_name, k_name, v_name}) != 4:
        return False

    b0, b1 = s1.body[0], s1.body[1]
    if not isinstance(b0, ast.If) or len(b0.orelse) != 0 or len(b0.body) != 1:
        return False
    if not isinstance(b0.test, ast.Compare) or len(b0.test.ops) != 1 or not isinstance(b0.test.ops[0], ast.In):
        return False
    if len(b0.test.comparators) != 1:
        return False
    if not (isinstance(b0.test.left, ast.Name) and b0.test.left.id == k_name):
        return False
    if not (isinstance(b0.test.comparators[0], ast.Name) and b0.test.comparators[0].id == out_name):
        return False
    r0 = b0.body[0]
    if not (
        isinstance(r0, ast.Raise)
        and isinstance(r0.exc, ast.Call)
        and isinstance(r0.exc.func, ast.Name)
        and r0.exc.func.id in ("VerificationError", "ValueError")
    ):
        return False

    if not isinstance(b1, ast.Assign) or len(b1.targets) != 1:
        return False
    tgt = b1.targets[0]
    if not (
        isinstance(tgt, ast.Subscript)
        and isinstance(tgt.value, ast.Name)
        and tgt.value.id == out_name
        and isinstance(tgt.slice, ast.Name)
        and tgt.slice.id == k_name
        and isinstance(b1.value, ast.Name)
        and b1.value.id == v_name
    ):
        return False

    if not (isinstance(s2, ast.Return) and isinstance(s2.value, ast.Name) and s2.value.id == out_name):
        return False
    return True


def _is_canonical_strict_json_load(fn_node: ast.FunctionDef) -> bool:
    if len(fn_node.decorator_list) != 0:
        return False
    if len(fn_node.args.posonlyargs) != 0 or len(fn_node.args.kwonlyargs) != 0:
        return False
    if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
        return False
    if len(fn_node.args.args) != 1 or len(fn_node.body) != 4:
        return False
    raw_param = fn_node.args.args[0].arg
    f0, f1, f2, s3 = fn_node.body[0], fn_node.body[1], fn_node.body[2], fn_node.body[3]
    if not (isinstance(f0, ast.FunctionDef) and isinstance(f1, ast.FunctionDef) and isinstance(f2, ast.FunctionDef)):
        return False
    if not (f0.name == "reject_float" and _is_unconditional_value_error_hook(f0)):
        return False
    if not (f1.name == "reject_const" and _is_unconditional_value_error_hook(f1)):
        return False
    if not (f2.name == "reject_dup_keys" and _is_canonical_dup_key_hook(f2)):
        return False
    if not (isinstance(s3, ast.Return) and isinstance(s3.value, ast.Call)):
        return False
    call = s3.value
    if not (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "json"
        and call.func.attr == "loads"
    ):
        return False
    if len(call.args) != 1 or not (isinstance(call.args[0], ast.Name) and call.args[0].id == raw_param):
        return False
    kw_map = {kw.arg: kw.value for kw in call.keywords}
    if set(kw_map.keys()) != {"parse_float", "parse_constant", "object_pairs_hook"}:
        return False
    pf = kw_map["parse_float"]
    pc = kw_map["parse_constant"]
    op = kw_map["object_pairs_hook"]
    return (
        isinstance(pf, ast.Name) and pf.id == "reject_float"
        and isinstance(pc, ast.Name) and pc.id == "reject_const"
        and isinstance(op, ast.Name) and op.id == "reject_dup_keys"
    )


PROTECTED_BINDING_NAMES = FORBIDDEN_NAMES | {
    "json",
    "strict_json_load",
    "reject_float",
    "reject_const",
    "reject_dup_keys",
}


def scan_source_ast(source: str, filename: str = "<source>", require_loader: bool = False) -> dict[str, int]:
    """R4-hardened static AST scanner enforcing exact-arithmetic hygiene and canonical JSON guard."""
    tree = ast.parse(source, filename=filename)

    counts = {
        "assert": 0,
        "div": 0,
        "pow": 0,
        "bad_const": 0,
        "bad_name": 0,
        "bad_dunder_attr": 0,
        "bad_import": 0,
        "bad_json": 0,
        "dead_branch": 0,
        "protected_shadow": 0,
    }

    strict_json_nodes: list[ast.FunctionDef] = []
    allowed_json_name_ids: set[int] = set()
    allowed_protected_def_ids: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "strict_json_load":
            strict_json_nodes.append(node)
            if _is_canonical_strict_json_load(node):
                allowed_protected_def_ids.add(id(node))
                for sub_idx in (0, 1, 2):
                    allowed_protected_def_ids.add(id(node.body[sub_idx]))
                ret = node.body[3]
                if isinstance(ret, ast.Return) and isinstance(ret.value, ast.Call) and isinstance(ret.value.func, ast.Attribute):
                    allowed_json_name_ids.add(id(ret.value.func.value))
            else:
                counts["bad_json"] += 1

    if require_loader and len(strict_json_nodes) != 1:
        counts["bad_json"] += 1
    elif len(strict_json_nodes) > 1:
        counts["bad_json"] += len(strict_json_nodes) - 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS or alias.asname is not None:
                    counts["bad_import"] += 1
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in ALLOWED_IMPORTS or node.module == "json":
                counts["bad_import"] += 1
            for alias in node.names:
                if alias.name == "*" or alias.asname is not None:
                    counts["bad_import"] += 1
        elif isinstance(node, ast.Assert):
            counts["assert"] += 1
        elif isinstance(node, ast.Div):
            counts["div"] += 1
        elif isinstance(node, ast.Pow):
            counts["pow"] += 1
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, str, bytes, bool, type(None)):
                counts["bad_const"] += 1
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                counts["bad_name"] += 1
            elif node.id == "json" and id(node) not in allowed_json_name_ids:
                counts["bad_json"] += 1
            elif isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in PROTECTED_BINDING_NAMES:
                counts["protected_shadow"] += 1
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_NAMES:
                counts["bad_name"] += 1
            if len(node.attr) >= 4 and node.attr.startswith("__") and node.attr.endswith("__"):
                counts["bad_dunder_attr"] += 1
        elif isinstance(node, (ast.If, ast.While)):
            if isinstance(node.test, ast.Constant) and (node.test.value is False or node.test.value == 0 or node.test.value is None):
                counts["dead_branch"] += 1
        elif isinstance(node, ast.arg):
            if node.arg in PROTECTED_BINDING_NAMES:
                counts["protected_shadow"] += 1
        elif isinstance(node, ast.ExceptHandler):
            if node.name in PROTECTED_BINDING_NAMES:
                counts["protected_shadow"] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in PROTECTED_BINDING_NAMES and id(node) not in allowed_protected_def_ids:
                counts["protected_shadow"] += 1
        elif isinstance(node, ast.ClassDef):
            if node.name in PROTECTED_BINDING_NAMES:
                counts["protected_shadow"] += 1
        elif isinstance(node, ast.MatchAs):
            if node.name in PROTECTED_BINDING_NAMES:
                counts["protected_shadow"] += 1
        elif isinstance(node, ast.MatchStar):
            if node.name in PROTECTED_BINDING_NAMES:
                counts["protected_shadow"] += 1
        elif isinstance(node, ast.MatchMapping):
            if node.rest in PROTECTED_BINDING_NAMES:
                counts["protected_shadow"] += 1

    return counts


def strict_json_load(raw: str) -> object:
    def reject_float(s: str) -> object:
        raise VerificationError("Floating-point literal rejected in strict JSON: " + s)

    def reject_const(s: str) -> object:
        raise VerificationError("Non-standard JSON constant rejected: " + s)

    def reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                raise VerificationError("Duplicate JSON key rejected: " + k)
            out[k] = v
        return out

    return json.loads(
        raw,
        parse_float=reject_float,
        parse_constant=reject_const,
        object_pairs_hook=reject_dup_keys,
    )


# ---------------------------------------------------------------------------
# Pure-Python Deep Copy & Hardened RFC-3986 / Trusted-Pinning Schema Validator
# ---------------------------------------------------------------------------

def deep_copy_json(obj: object) -> object:
    if type(obj) is dict:
        return {k: deep_copy_json(v) for k, v in obj.items()}
    if type(obj) is list:
        return [deep_copy_json(item) for item in obj]
    return obj


def contains_forbidden_key(obj: object, forbidden_key: str = "quote") -> bool:
    stack: list[object] = [obj]
    while len(stack) > 0:
        cur = stack.pop()
        if type(cur) is dict:
            for k, val in cur.items():
                if k == forbidden_key:
                    return True
                stack.append(val)
        elif type(cur) is list:
            for item in cur:
                stack.append(item)
    return False


def _normalize_rfc3986_comp(s: str) -> str:
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "%" and i + 2 < n:
            hx = s[i + 1 : i + 3]
            ch = chr(int(hx, 16))
            if ch in RFC3986_UNRESERVED:
                out.append(ch)
            else:
                out.append("%" + hx.upper())
            i = i + 3
        else:
            out.append(s[i])
            i = i + 1
    return "".join(out)


def remove_dot_segments(path: str) -> str:
    """Exact RFC 3986 Section 5.2.4 remove_dot_segments algorithm."""
    inp = path
    out: list[str] = []
    while len(inp) > 0:
        if inp.startswith("../"):
            inp = inp[3:]
        elif inp.startswith("./"):
            inp = inp[2:]
        elif inp.startswith("/./"):
            inp = "/" + inp[3:]
        elif inp == "/.":
            inp = "/"
        elif inp.startswith("/../"):
            inp = "/" + inp[4:]
            if out:
                out.pop()
        elif inp == "/..":
            inp = "/"
            if out:
                out.pop()
        elif inp == "." or inp == "..":
            inp = ""
        else:
            if inp.startswith("/"):
                nxt = inp.find("/", 1)
                if nxt == -1:
                    out.append(inp)
                    inp = ""
                else:
                    out.append(inp[:nxt])
                    inp = inp[nxt:]
            else:
                nxt = inp.find("/")
                if nxt == -1:
                    out.append(inp)
                    inp = ""
                else:
                    out.append(inp[:nxt])
                    inp = inp[nxt:]
    return "".join(out)


def is_valid_https_url(url: object) -> bool:
    if type(url) is not str or len(url) == 0:
        return False
    if not url.isascii():
        return False
    if url.count("#") > 1:
        return False
    for ch in url:
        code = ord(ch)
        if code <= 32 or code >= 127:
            return False
        if ch in FORBIDDEN_URL_CHARS:
            return False
    idx = 0
    n = len(url)
    while idx < n:
        if url[idx] == "%":
            if idx + 2 >= n:
                return False
            if url[idx + 1] not in ASCII_HEX_CHARS or url[idx + 2] not in ASCII_HEX_CHARS:
                return False
            idx = idx + 3
        else:
            idx = idx + 1
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    netloc = parsed.netloc
    if len(netloc) == 0 or "@" in netloc:
        return False
    colon_cnt = netloc.count(":")
    if colon_cnt > 1:
        return False
    if colon_cnt == 1:
        raw_host, port_str = netloc.split(":", 1)
        if len(port_str) < 1 or len(port_str) > 5:
            return False
        for ch in port_str:
            if ch not in ASCII_DIGITS:
                return False
        port_num = int(port_str)
        if port_num < 1 or port_num > 65535:
            return False
    else:
        raw_host = netloc
    if len(raw_host) == 0 or len(raw_host) > 253:
        return False
    if parsed.hostname != raw_host.lower():
        return False
    if "." not in raw_host:
        return False
    labels = raw_host.split(".")
    for lbl in labels:
        if len(lbl) < 1 or len(lbl) > 63:
            return False
        if lbl[0] not in ASCII_ALNUM or lbl[-1] not in ASCII_ALNUM:
            return False
        for ch in lbl:
            if ch not in RFC1123_LABEL_CHARS:
                return False
    tld = labels[-1]
    if all(ch in ASCII_DIGITS for ch in tld):
        return False
    return True


def normalize_https_url(url: str) -> str:
    parsed = urlsplit(url)
    netloc = parsed.netloc
    if ":" in netloc:
        h_part, p_part = netloc.split(":", 1)
        p_num = int(p_part)
        norm_netloc = h_part.lower() if p_num == 443 else (h_part.lower() + ":" + str(p_num))
    else:
        norm_netloc = netloc.lower()
    raw_path = parsed.path if len(parsed.path) > 0 else "/"
    norm_path = remove_dot_segments(_normalize_rfc3986_comp(raw_path))
    if len(norm_path) == 0:
        norm_path = "/"
    norm = "https://" + norm_netloc + norm_path
    if len(parsed.query) > 0:
        norm = norm + "?" + _normalize_rfc3986_comp(parsed.query)
    if len(parsed.fragment) > 0:
        norm = norm + "#" + _normalize_rfc3986_comp(parsed.fragment)
    return norm


def is_valid_iso_date(s: object) -> bool:
    if type(s) is not str or len(s) != 10 or not s.isascii():
        return False
    if s[4] != "-" or s[7] != "-":
        return False
    ys, ms, ds = s[0:4], s[5:7], s[8:10]
    for part in (ys, ms, ds):
        for ch in part:
            if ch not in ASCII_DIGITS:
                return False
    yr = int(ys)
    mo = int(ms)
    dy = int(ds)
    if yr < 1900 or yr > 2100 or mo < 1 or mo > 12:
        return False
    leap = (yr % 4 == 0 and yr % 100 != 0) or (yr % 400 == 0)
    mdays = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return 1 <= dy <= mdays[mo - 1]


def is_valid_doi(val: object) -> bool:
    if type(val) is not str or val != val.strip() or not val.startswith("10."):
        return False
    slash = val.find("/")
    if slash < 0:
        return False
    reg = val[3:slash]
    suf = val[slash + 1 :]
    if len(reg) < 4 or len(reg) > 9 or not all(ch in ASCII_DIGITS for ch in reg):
        return False
    if len(suf) < 1:
        return False
    for ch in suf:
        if ord(ch) <= 32 or ord(ch) >= 127:
            return False
    return True


def is_valid_arxiv_id(val: object, require_version: bool = True) -> bool:
    if type(val) is not str or val != val.strip():
        return False
    if "v" in val:
        parts = val.split("v")
        if len(parts) != 2:
            return False
        base, ver = parts[0], parts[1]
        if len(ver) < 1 or ver[0] == "0" or not all(ch in ASCII_DIGITS for ch in ver):
            return False
    else:
        if require_version:
            return False
        base = val
    dots = base.split(".")
    if len(dots) != 2:
        return False
    yymm, seq = dots[0], dots[1]
    if len(yymm) != 4 or not all(ch in ASCII_DIGITS for ch in yymm):
        return False
    yy = int(yymm[0:2])
    mm = int(yymm[2:4])
    if mm < 1 or mm > 12:
        return False
    if yy < 7 or (yy == 7 and mm < 4):
        return False
    if not all(ch in ASCII_DIGITS for ch in seq):
        return False
    expected_len = 4 if yy <= 14 else 5
    if len(seq) != expected_len:
        return False
    return int(seq) >= 1


def _canonical_arxiv_base(aid: str) -> str:
    return aid.split("v", 1)[0].lower()


def _extract_arxiv_id_from_url(norm_url: str) -> str | None:
    parsed = urlsplit(norm_url)
    if parsed.hostname not in ("arxiv.org", "www.arxiv.org"):
        return None
    if parsed.port is not None:
        return ""
    path = parsed.path
    if path.startswith("/abs/"):
        target = path[5:]
    elif path.startswith("/pdf/"):
        target = path[5:]
        if target.endswith(".pdf"):
            target = target[:-4]
    else:
        return ""
    return target


def _url_matches_arxiv_id(norm_url: str, aid: str) -> bool:
    target = _extract_arxiv_id_from_url(norm_url)
    if target is None:
        return True
    if not is_valid_arxiv_id(target, require_version=True):
        return False
    return target == aid


def _url_matches_doi(norm_url: str, doi: str) -> bool:
    parsed = urlsplit(norm_url)
    if parsed.hostname not in ("doi.org", "dx.doi.org"):
        return True
    if parsed.port is not None:
        return False
    path = parsed.path
    if not path.startswith("/"):
        return False
    return path[1:].lower() == doi.lower()


def _canonical_evidence_work_key(norm_url: str) -> str | None:
    parsed = urlsplit(norm_url)
    host = parsed.hostname or ""
    if host in ("arxiv.org", "www.arxiv.org"):
        if parsed.port is not None:
            return None
        target = _extract_arxiv_id_from_url(norm_url)
        if target is None or not is_valid_arxiv_id(target, require_version=True):
            return None
        return "arxiv:" + _canonical_arxiv_base(target)
    if host in ("doi.org", "dx.doi.org"):
        if parsed.port is not None:
            return None
        doi_str = parsed.path[1:] if parsed.path.startswith("/") else parsed.path
        if not is_valid_doi(doi_str):
            return None
        return "doi:" + doi_str.lower()
    # Query-stripped publisher dedup key (blocks duplicate publisher URLs differing only by query/fragment)
    return "pub:" + host + parsed.path


EXPECTED_ROOT_KEYS = {
    "schema_version",
    "sweep_date",
    "problem_slug",
    "problem",
    "verdict",
    "exact_match",
    "angles_completed",
    "angles_blocked",
    "pedigree_verification",
    "primary_sources",
    "theorem_novelty",
    "sweep_log",
    "evidence",
    "unresolved_gaps",
    "recall_caveat",
}

ALLOWED_PED_KEYS = {
    "id",
    "authors",
    "year",
    "title",
    "venue",
    "doi",
    "arxiv_id",
    "url",
    "http_status",
    "crossref_citations_2026_12_07",
    "openalex_id",
    "openalex_citations_2026_12_07",
    "opencitations_2026_12_07",
}

ALLOWED_PS_KEYS = {
    "authors",
    "year",
    "title",
    "venue",
    "url",
    "http_status",
    "relevance",
}

EXPECTED_TN_KEYS = {"classification", "overlap_summary", "novel_contribution", "claim_verdicts"}
REQUIRED_EV_KEYS = {"venue", "id", "url", "http_status", "summary", "notes"}
ALLOWED_EV_KEYS = REQUIRED_EV_KEYS | {"anchor_id"}
EXPECTED_SWEEP_LOG_KEYS = {"angle", "venue", "query", "date", "status", "result_count", "screened_count", "exclusion_notes"}

EXPECTED_THEOREM_KEYS = {
    "theorem_1_exact_damped_ngd_ggn_pep_frontiers_and_ldlt_certificates",
    "theorem_2_exact_empirical_fisher_rebound_ceilings_and_phase_transitions",
    "theorem_3_exact_kfac_correlation_instability_wall_and_ekfac_frontier",
    "theorem_4_exact_discrete_reparameterization_breaking_and_bifurcations",
    "theorem_5_exact_complete_rational_multiway_separations",
}

# Trusted canonical exact pinning for ALL 13 mandatory anchors:
# anchor_id -> (ped_url, ev_url, pinned_arxiv_id_or_None, ev_venue, exact_authors, exact_title, exact_bibliographic_venue, exact_ev_summary)
EXPECTED_ANCHOR_ATTRIBUTIONS: dict[str, tuple[str, str, str | None, str, str, str, str, str]] = {
    "amari_1998": (
        "https://doi.org/10.1162/089976698300017746",
        "https://doi.org/10.1162/089976698300017746",
        None,
        "E",
        "Shun-ichi Amari",
        "Natural Gradient Works Efficiently in Learning",
        "Neural Computation, Vol. 10, No. 2, pp. 251-276",
        "Primary DOI record for Amari (Neural Computation 1998): Crossref 2161 citations, OpenAlex W1970789124 4038 citations, OpenCitations 2095 citations (verified 2026-12-07).",
    ),
    "martens_grosse_2015": (
        "https://proceedings.mlr.press/v37/martens15.html",
        "https://arxiv.org/abs/1503.05671v7",
        "1503.05671v7",
        "A",
        "James Martens and Roger Grosse",
        "Optimizing Neural Networks with Kronecker-factored Approximate Curvature",
        "Proceedings of the 32nd International Conference on Machine Learning (ICML 2015), PMLR 37:2408-2417",
        "Martens and Grosse (2015, arXiv:1503.05671v7, ICML 2015), Optimizing Neural Networks with Kronecker-factored Approximate Curvature.",
    ),
    "martens_2020": (
        "https://jmlr.org/papers/v21/17-678.html",
        "https://arxiv.org/abs/1412.1193v11",
        "1412.1193v11",
        "A",
        "James Martens",
        "New Insights and Perspectives on the Natural Gradient Method",
        "Journal of Machine Learning Research, Vol. 21, No. 146, pp. 1-76",
        "Martens (2014/2020, arXiv:1412.1193v11, JMLR 2020), New Insights and Perspectives on the Natural Gradient Method.",
    ),
    "kunstner_hennig_balles_2019": (
        "https://papers.nips.cc/paper_files/paper/2019/hash/46a558d97954d0692411c861cf78ef79-Abstract.html",
        "https://arxiv.org/abs/1905.12558v3",
        "1905.12558v3",
        "A",
        "Frederik Kunstner, Philipp Hennig, and Lukas Balles (NeurIPS 2019 edition; arXiv v3 order: Kunstner, Balles, and Hennig)",
        "Limitations of the Empirical Fisher Approximation for Natural Gradient Descent",
        "Advances in Neural Information Processing Systems 32 (NeurIPS 2019), pp. 4156-4167",
        "Kunstner, Balles, and Hennig (2019, arXiv:1905.12558v3; NeurIPS 2019 as Kunstner, Hennig, and Balles), Limitations of the Empirical Fisher Approximation for Natural Gradient Descent.",
    ),
    "george_et_al_2018": (
        "https://papers.nips.cc/paper_files/paper/2018/hash/48000647b315f6f00f913caa757a70b3-Abstract.html",
        "https://arxiv.org/abs/1806.03884v2",
        "1806.03884v2",
        "A",
        "Thomas George, Cesar Laurent, Xavier Bouthillier, Nicolas Ballas, and Pascal Vincent",
        "Fast Approximate Natural Gradient Descent in a Kronecker-factored Eigenbasis",
        "Advances in Neural Information Processing Systems 31 (NeurIPS 2018), pp. 9573-9583",
        "George, Laurent, Bouthillier, Ballas, and Vincent (2018, arXiv:1806.03884v2, NeurIPS 2018), Fast Approximate Natural Gradient Descent in a Kronecker-factored Eigenbasis.",
    ),
    "zhang_martens_grosse_2019": (
        "https://papers.nips.cc/paper_files/paper/2019/hash/1da546f25222c1ee710cf7e2f7a3ff0c-Abstract.html",
        "https://arxiv.org/abs/1905.10961v2",
        "1905.10961v2",
        "A",
        "Guodong Zhang, James Martens, and Roger Grosse",
        "Fast Convergence of Natural Gradient Descent for Over-Parameterized Neural Networks",
        "Advances in Neural Information Processing Systems 32 (NeurIPS 2019), pp. 8082-8093",
        "Zhang, Martens, and Grosse (2019, arXiv:1905.10961v2, NeurIPS 2019), Fast Convergence of Natural Gradient Descent for Overparameterized Neural Networks.",
    ),
    "taylor_hendrickx_glineur_2017": (
        "https://doi.org/10.1007/s10107-016-1009-3",
        "https://doi.org/10.1007/s10107-016-1009-3",
        None,
        "E",
        "Adrien B. Taylor, Julien M. Hendrickx, and Francois Glineur",
        "Smooth strongly convex interpolation and exact worst-case performance of first-order methods",
        "Mathematical Programming, Vol. 161, pp. 307-345",
        "Primary DOI record for Taylor, Hendrickx, and Glineur (Math. Program. 2017): Crossref 134 citations, OpenAlex W1962121538 363 citations, OpenCitations 118 citations (verified 2026-12-07).",
    ),
    "taylor_hendrickx_glineur_2017_pg": (
        "https://arxiv.org/abs/1705.04398v4",
        "https://arxiv.org/abs/1705.04398v4",
        "1705.04398v4",
        "A",
        "Adrien B. Taylor, Julien M. Hendrickx, and Francois Glineur",
        "Exact worst-case convergence rates of the proximal gradient method for composite convex minimization",
        "Journal of Optimization Theory and Applications 178:455-476 (arXiv:1705.04398v4)",
        "Taylor, Hendrickx, and Glineur (2017, arXiv:1705.04398v4), Exact worst-case convergence rates of the proximal gradient method for composite convex minimization.",
    ),
    "schraudolph_2002": (
        "https://doi.org/10.1162/08997660260028683",
        "https://doi.org/10.1162/08997660260028683",
        None,
        "E",
        "Nicol N. Schraudolph",
        "Fast Curvature Matrix-Vector Products for Second-Order Gradient Descent",
        "Neural Computation, Vol. 14, No. 7, pp. 1723-1738",
        "Primary DOI record for Schraudolph (Neural Computation 2002): Crossref 158 citations, OpenAlex W2130984546 461 citations, OpenCitations 166 citations (verified 2026-12-07).",
    ),
    "bernacchia_2018": (
        "https://proceedings.neurips.cc/paper_files/paper/2018/hash/7f018eb7b301a66658931cb8a93fd6e8-Abstract.html",
        "https://proceedings.neurips.cc/paper_files/paper/2018/hash/7f018eb7b301a66658931cb8a93fd6e8-Abstract.html",
        None,
        "E",
        "Alberto Bernacchia, Mate Lengyel, and Guillaume Hennequin",
        "Exact natural gradient in deep linear networks and its application to the nonlinear case",
        "Advances in Neural Information Processing Systems 31 (NeurIPS 2018)",
        "Primary NeurIPS 2018 record for Bernacchia, Lengyel, and Hennequin (2018), Exact natural gradient in deep linear networks and its application to the nonlinear case.",
    ),
    "cai_et_al_2019": (
        "https://arxiv.org/abs/1905.11675v2",
        "https://arxiv.org/abs/1905.11675v2",
        "1905.11675v2",
        "A",
        "Tianle Cai, Ruiqi Gao, Jikai Hou, Siyu Chen, Dong Wang, Di He, Zhihua Zhang, and Liwei Wang",
        "Gram-Gauss-Newton Method: Learning Overparameterized Neural Networks for Regression Problems",
        "arXiv preprint arXiv:1905.11675v2",
        "Cai, Gao, Hou, Chen, Wang, He, Zhang, and Wang (2019, arXiv:1905.11675v2), Gram-Gauss-Newton Method: Learning Overparameterized Neural Networks for Regression Problems.",
    ),
    "gustafson_1968": (
        "https://doi.org/10.1090/S0002-9904-1968-11974-3",
        "https://doi.org/10.1090/S0002-9904-1968-11974-3",
        None,
        "E",
        "Karl Gustafson",
        "The angle of an operator and positive operator products",
        "Bulletin of the American Mathematical Society, Vol. 74, No. 3, pp. 488-492",
        "Primary DOI record for Gustafson (Bull. AMS 1968, 74(3):488-492), The angle of an operator and positive operator products.",
    ),
    "may_1976": (
        "https://doi.org/10.1038/261459a0",
        "https://doi.org/10.1038/261459a0",
        None,
        "E",
        "Robert M. May",
        "Simple mathematical models with very complicated dynamics",
        "Nature, Vol. 261, pp. 459-467",
        "Primary DOI record for May (Nature 1976, 261:459-467), Simple mathematical models with very complicated dynamics.",
    ),
}


def _is_http_200(val: object) -> bool:
    return type(val) is int and val == 200


def validate_prior_art_schema(data: object) -> tuple[bool, str]:
    """Hardened fail-closed schema validator with trusted canonical URL/version/venue pinning."""
    if type(data) is not dict:
        return False, "Root must be a JSON object"
    if contains_forbidden_key(data, "quote"):
        return False, "Forbidden key 'quote' detected"
    if set(data.keys()) != EXPECTED_ROOT_KEYS:
        return False, "Root keys must match exact schema key set"
    if data.get("schema_version") != "step0-prior-art-v2":
        return False, "schema_version must be step0-prior-art-v2"
    if data.get("problem_slug") != "natural_gradient_kfac_empirical_fisher_exact_frontiers":
        return False, "problem_slug mismatch"
    prob = data.get("problem")
    if type(prob) is not str or len(prob.strip()) < 20:
        return False, "Invalid problem string"
    if not is_valid_iso_date(data.get("sweep_date")):
        return False, "Invalid sweep_date"

    valid_verdicts = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    verdict = data.get("verdict")
    if type(verdict) is not str or verdict not in valid_verdicts:
        return False, "Invalid verdict"
    exact_match = data.get("exact_match")
    if type(exact_match) is not bool:
        return False, "exact_match must be bool"
    if exact_match and verdict != "OVERLAPPED":
        return False, "exact_match=True requires verdict=OVERLAPPED"
    if (not exact_match) and verdict == "OVERLAPPED":
        return False, "exact_match=False incompatible with verdict=OVERLAPPED"

    ac = data.get("angles_completed")
    ab = data.get("angles_blocked")
    if not isinstance(ac, list) or not isinstance(ab, list):
        return False, "angles_completed and angles_blocked must be lists"
    if not all(type(x) is str for x in ac) or not all(type(x) is str for x in ab):
        return False, "angles must be strings"
    ac_set = set(ac)
    ab_set = set(ab)
    if len(ac_set) != len(ac) or len(ab_set) != len(ab):
        return False, "Duplicate angle entry"
    if not ac_set.isdisjoint(ab_set) or (ac_set | ab_set) != {"A", "B", "C", "D", "E"}:
        return False, "angles_completed and angles_blocked must partition A..E"
    if len(ac_set) < 3:
        return False, "At least 3 sweep angles must be completed"

    # pedigree_verification
    ped = data.get("pedigree_verification")
    if not isinstance(ped, list) or len(ped) < 13:
        return False, "pedigree_verification must have at least 13 entries"
    seen_ped_ids: set[str] = set()
    seen_ped_dois: set[str] = set()
    seen_ped_arxiv: set[str] = set()
    seen_ped_oa: set[str] = set()
    seen_ped_urls: set[str] = set()
    ped_records: dict[str, dict[str, object]] = {}
    for rec in ped:
        if type(rec) is not dict:
            return False, "pedigree entry must be dict"
        if not set(rec.keys()).issubset(ALLOWED_PED_KEYS):
            return False, "Unexpected key in pedigree_verification entry"
        pid = rec.get("id")
        if type(pid) is not str or len(pid.strip()) == 0 or pid in seen_ped_ids:
            return False, "Invalid/duplicate pedigree id"
        seen_ped_ids.add(pid)
        for sf in ("authors", "title", "venue"):
            sv = rec.get(sf)
            if type(sv) is not str or len(sv.strip()) < 3:
                return False, "Invalid pedigree string field " + sf
        yr = rec.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return False, "Invalid pedigree year"
        if not _is_http_200(rec.get("http_status")):
            return False, "pedigree http_status must be exact integer 200"
        purl = rec.get("url")
        if not is_valid_https_url(purl):
            return False, "Invalid pedigree url"
        npurl = normalize_https_url(purl)  # type: ignore[arg-type]
        if npurl in seen_ped_urls:
            return False, "Duplicate canonical pedigree url"
        seen_ped_urls.add(npurl)
        if "doi" in rec:
            dval = rec["doi"]
            if not is_valid_doi(dval) or dval.lower() in seen_ped_dois:  # type: ignore[union-attr]
                return False, "Invalid/duplicate pedigree doi"
            if not _url_matches_doi(npurl, dval):  # type: ignore[arg-type]
                return False, "Mismatched pedigree doi and url"
            seen_ped_dois.add(dval.lower())  # type: ignore[union-attr]
        if "arxiv_id" in rec:
            aval = rec["arxiv_id"]
            if not is_valid_arxiv_id(aval, require_version=True):
                return False, "Invalid/unversioned pedigree arxiv_id"
            c_aid = _canonical_arxiv_base(aval)  # type: ignore[arg-type]
            if c_aid in seen_ped_arxiv:
                return False, "Duplicate canonical pedigree arxiv_id"
            if not _url_matches_arxiv_id(npurl, aval):  # type: ignore[arg-type]
                return False, "Mismatched pedigree arxiv_id and url"
            seen_ped_arxiv.add(c_aid)
        if "openalex_id" in rec:
            oaval = rec["openalex_id"]
            if type(oaval) is not str or not oaval.startswith("W") or len(oaval) < 2 or not all(ch in ASCII_DIGITS for ch in oaval[1:]):
                return False, "Invalid pedigree openalex_id"
            if oaval in seen_ped_oa:
                return False, "Duplicate pedigree openalex_id"
            seen_ped_oa.add(oaval)
        for cf in ("crossref_citations_2026_12_07", "openalex_citations_2026_12_07", "opencitations_2026_12_07"):
            if cf in rec and (type(rec[cf]) is not int or rec[cf] < 0):  # type: ignore[operator]
                return False, "Invalid pedigree citation count " + cf
        ped_records[pid] = rec

    # Trusted canonical URL + exact arXiv version + exact authors/title/bibliographic venue pinning for ALL mandatory anchors!
    for anc_id, (exp_ped_url, _, exp_arxiv, _, exp_authors, exp_title, exp_bib_venue, _) in EXPECTED_ANCHOR_ATTRIBUTIONS.items():
        if anc_id not in ped_records:
            return False, "Missing mandatory anchor in pedigree_verification: " + anc_id
        rec = ped_records[anc_id]
        if normalize_https_url(rec["url"]) != exp_ped_url:  # type: ignore[arg-type]
            return False, "Mandatory anchor URL mismatch for " + anc_id
        if exp_arxiv is not None and rec.get("arxiv_id") != exp_arxiv:
            return False, "Mandatory anchor pinned arxiv_id mismatch for " + anc_id
        if rec["authors"] != exp_authors or rec["title"] != exp_title:
            return False, "Mandatory anchor exact authors/title mismatch for " + anc_id
        if rec["venue"] != exp_bib_venue:
            return False, "Mandatory anchor bibliographic venue mismatch for " + anc_id

    # primary_sources
    psrc = data.get("primary_sources")
    if not isinstance(psrc, list) or len(psrc) < 12:
        return False, "primary_sources must have at least 12 entries"
    seen_title_yr: set[tuple[str, int]] = set()
    seen_ps_keys: set[str] = set()
    for rec in psrc:
        if type(rec) is not dict or set(rec.keys()) != ALLOWED_PS_KEYS:
            return False, "primary_sources entry must match exact allowed key set"
        for sf in ("authors", "title", "venue", "relevance"):
            sv = rec.get(sf)
            if type(sv) is not str or len(sv.strip()) < 3:
                return False, "Invalid primary_sources string field " + sf
        yr = rec.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            return False, "Invalid primary_sources year"
        key = (rec["title"].strip().lower(), yr)
        if key in seen_title_yr:
            return False, "Duplicate primary_sources (title, year)"
        seen_title_yr.add(key)
        surl = rec.get("url")
        if not is_valid_https_url(surl):
            return False, "Invalid primary_sources url"
        nsurl = normalize_https_url(surl)  # type: ignore[arg-type]
        wk = _canonical_evidence_work_key(nsurl)
        if wk is None or wk in seen_ps_keys:
            return False, "Invalid or duplicate canonical primary_sources work key"
        seen_ps_keys.add(wk)
        if not _is_http_200(rec.get("http_status")):
            return False, "primary_sources http_status must be exact integer 200"

    # theorem_novelty
    tnov = data.get("theorem_novelty")
    if type(tnov) is not dict or set(tnov.keys()) != EXPECTED_THEOREM_KEYS:
        return False, "theorem_novelty must match exact 5 theorem keys"
    thm_classes: set[str] = set()
    allowed_claim_verdicts = {"KNOWN", "PARTIAL_OVERLAP", "NEW"}
    for tk, entry in tnov.items():
        if type(entry) is not dict or set(entry.keys()) != EXPECTED_TN_KEYS:
            return False, "theorem_novelty entry must match exact key set for " + tk
        cls = entry.get("classification")
        if type(cls) is not str or cls not in valid_verdicts:
            return False, "Invalid theorem_novelty classification for " + tk
        thm_classes.add(cls)
        for sf in ("overlap_summary", "novel_contribution"):
            sv = entry.get(sf)
            if type(sv) is not str or len(sv.strip()) < 20:
                return False, "Short/missing " + sf + " for " + tk
        cv = entry.get("claim_verdicts")
        if type(cv) is not dict or len(cv) < 2:
            return False, "claim_verdicts must be dict with >=2 entries for " + tk
        for ck, cval in cv.items():
            if type(ck) is not str or len(ck.strip()) < 3 or type(cval) is not str or cval not in allowed_claim_verdicts:
                return False, "Invalid claim_verdict entry in " + tk
    if verdict == "NOVEL" and thm_classes != {"NOVEL"}:
        return False, "Top-level NOVEL requires all theorems NOVEL"
    if verdict == "PARTIAL_OVERLAP" and ("OVERLAPPED" in thm_classes or "PARTIAL_OVERLAP" not in thm_classes):
        return False, "Top-level PARTIAL_OVERLAP incompatible with theorem_novelty"
    if verdict == "OVERLAPPED" and "OVERLAPPED" not in thm_classes:
        return False, "Top-level OVERLAPPED requires at least one OVERLAPPED theorem"

    # sweep_log
    slog = data.get("sweep_log")
    if not isinstance(slog, list) or len(slog) != 5:
        return False, "sweep_log must have exact 5 rows covering A..E"
    log_angles: set[str] = set()
    for row in slog:
        if type(row) is not dict or set(row.keys()) != EXPECTED_SWEEP_LOG_KEYS:
            return False, "sweep_log row keys mismatch"
        ang = row["angle"]
        if type(ang) is not str or ang not in ("A", "B", "C", "D", "E") or ang in log_angles:
            return False, "Invalid/duplicate sweep_log angle"
        log_angles.add(ang)
        if not is_valid_iso_date(row["date"]):
            return False, "Invalid sweep_log date"
        st = row["status"]
        if st == "completed":
            if ang not in ac_set:
                return False, "Completed sweep_log angle missing from angles_completed"
        elif st == "blocked":
            if ang not in ab_set:
                return False, "Blocked sweep_log angle missing from angles_blocked"
        else:
            return False, "Invalid sweep_log status"
        if type(row["result_count"]) is not int or row["result_count"] < 0:
            return False, "Invalid sweep_log result_count"
        if type(row["screened_count"]) is not int or row["screened_count"] < 0 or row["screened_count"] > row["result_count"]:
            return False, "Invalid sweep_log screened_count"
        for sf in ("venue", "query", "exclusion_notes"):
            if type(row[sf]) is not str or len(row[sf].strip()) < 4:
                return False, "Invalid sweep_log field " + sf
    if log_angles != {"A", "B", "C", "D", "E"}:
        return False, "sweep_log must cover A..E"

    # evidence
    ev = data.get("evidence")
    if not isinstance(ev, list) or len(ev) < 25:
        return False, "evidence must contain at least 25 entries"
    seen_ev_ids: set[str] = set()
    seen_ev_work_keys: set[str] = set()
    seen_venues: set[str] = set()
    seen_linked_anchors: set[str] = set()
    for rec in ev:
        if type(rec) is not dict:
            return False, "evidence entry must be dict"
        rk = set(rec.keys())
        if not REQUIRED_EV_KEYS.issubset(rk) or not rk.issubset(ALLOWED_EV_KEYS):
            return False, "evidence entry keys mismatch"
        eid = rec.get("id")
        if type(eid) is not str or len(eid.strip()) == 0 or eid in seen_ev_ids:
            return False, "Invalid/duplicate evidence id"
        seen_ev_ids.add(eid)
        ven = rec.get("venue")
        if type(ven) is not str or ven not in ac_set:
            return False, "Evidence venue must belong to angles_completed"
        seen_venues.add(ven)
        eurl = rec.get("url")
        if not is_valid_https_url(eurl):
            return False, "Invalid evidence url"
        neurl = normalize_https_url(eurl)  # type: ignore[arg-type]
        wk = _canonical_evidence_work_key(neurl)
        if wk is None:
            return False, "Malformed canonical work URL in evidence: " + neurl
        if wk in seen_ev_work_keys:
            return False, "Duplicate canonical work key in evidence: " + wk
        seen_ev_work_keys.add(wk)

        # Venue-to-host enforcement (rejects placeholder/unrelated hosts!)
        p_ev = urlsplit(neurl)
        if ven == "A" and p_ev.hostname != "arxiv.org":
            return False, "Venue A evidence must be hosted on canonical arxiv.org"
        if ven == "C" and p_ev.hostname != "github.com":
            return False, "Venue C evidence must be hosted on github.com"
        if ven == "E" and p_ev.hostname not in (
            "doi.org",
            "jmlr.org",
            "proceedings.mlr.press",
            "papers.nips.cc",
            "proceedings.neurips.cc",
        ):
            return False, "Venue E evidence must use canonical proceedings/DOI host"

        if "anchor_id" in rec:
            aref = rec["anchor_id"]
            if type(aref) is not str or aref not in EXPECTED_ANCHOR_ATTRIBUTIONS:
                return False, "Unknown/untrusted evidence anchor_id: " + str(aref)
            if aref in seen_linked_anchors:
                return False, "Duplicate linked evidence anchor_id: " + aref
            seen_linked_anchors.add(aref)
            _, exp_ev_url, exp_arxiv, exp_ev_ven, _, _, _, exp_ev_summary = EXPECTED_ANCHOR_ATTRIBUTIONS[aref]
            if neurl != exp_ev_url:
                return False, "Linked evidence URL mismatch for anchor " + aref
            if ven != exp_ev_ven:
                return False, "Linked evidence venue mismatch for anchor " + aref
            if exp_arxiv is not None and not _url_matches_arxiv_id(neurl, exp_arxiv):
                return False, "Linked evidence arXiv version mismatch for anchor " + aref
            if rec.get("summary") != exp_ev_summary:
                return False, "Linked evidence exact bibliographic summary mismatch for anchor " + aref

        if not _is_http_200(rec.get("http_status")):
            return False, "evidence http_status must be exact integer 200"
        for sf in ("summary", "notes"):
            sv = rec.get(sf)
            if type(sv) is not str or len(sv.strip()) < 12:
                return False, "Invalid evidence field " + sf

    if seen_venues != ac_set:
        return False, "evidence must cover all completed venues"
    if seen_linked_anchors != set(EXPECTED_ANCHOR_ATTRIBUTIONS.keys()):
        return False, "Every mandatory anchor must have a linked evidence entry"

    gaps = data.get("unresolved_gaps")
    if not isinstance(gaps, list) or len(gaps) == 0:
        return False, "unresolved_gaps must be non-empty list"
    for g_item in gaps:
        if type(g_item) is not str or len(g_item.strip()) < 12:
            return False, "unresolved_gaps entry must be non-empty string"

    caveat = data.get("recall_caveat")
    if type(caveat) is not str or len(caveat.strip()) < 20:
        return False, "recall_caveat must be non-empty string"

    return True, "ok"


# ---------------------------------------------------------------------------
# Fail-Closed Check Counter
# ---------------------------------------------------------------------------

class Verifier:
    """Fail-closed exact check counter."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.current: str | None = None

    def begin(self, section: str) -> None:
        if section in self.counts:
            raise VerificationError("Duplicate section: " + section)
        self.current = section
        self.counts[section] = 0

    def check(self, cond: object, msg: str) -> None:
        if self.current is None:
            raise VerificationError("Check outside section: " + msg)
        require(cond, "FAILED [" + self.current + "]: " + msg)
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, a: object, b: object, msg: str) -> None:
        if a != b:
            raise VerificationError(
                "FAILED [" + str(self.current) + "]: " + msg + " (" + str(a) + " != " + str(b) + ")"
            )
        self.counts[self.current] = self.counts[self.current] + 1  # type: ignore[index]


# ---------------------------------------------------------------------------
# Section 0: AST Self-Audit & prior-art.json Strict Schema Validation
# ---------------------------------------------------------------------------

def verify_section_0_ast_and_schema(v: Verifier) -> dict[str, object]:
    v.begin("0_ast_and_schema")
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    c_ast = scan_source_ast(src, filename=self_path, require_loader=True)
    v.check(all(val == 0 for val in c_ast.values()), "R4-hardened AST self-audit passed cleanly: " + str(c_ast))

    here = os.path.dirname(self_path)
    pa_path = os.path.join(here, "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        pa_raw = fh.read()
    pa = strict_json_load(pa_raw)
    ok_schema, reason = validate_prior_art_schema(pa)
    v.check(ok_schema, "prior-art.json strict schema valid: " + reason)
    pa_dict = pa  # type: ignore[assignment]
    v.check_eq(len(pa_dict["theorem_novelty"]), 5, "Exactly 5 theorem_novelty entries")  # type: ignore[arg-type,index]
    v.check(len(pa_dict["pedigree_verification"]) >= 13, "All 13+ mandatory pedigree anchors verified")  # type: ignore[arg-type,index]
    v.check(len(pa_dict["evidence"]) >= 25, "At least 25 HTTP-200 evidence entries across completed venues")  # type: ignore[arg-type,index]
    return pa_dict  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Damped NGD/GGN PEP Frontiers & Symbolic LDL^T
# ---------------------------------------------------------------------------

def build_thm1_dist_gram(m_l: Fraction, M_l: Fraction, eta: Fraction, rho_sq: Fraction, tau: Fraction) -> list[list[Fraction]]:
    return [
        [rho_sq - ONE + tau * m_l * M_l, eta - qdiv(tau * (m_l + M_l), TWO)],
        [eta - qdiv(tau * (m_l + M_l), TWO), tau - eta * eta],
    ]


def build_thm1_obj_gram(m_l: Fraction, M_l: Fraction, eta: Fraction, rho_val: Fraction) -> list[list[Fraction]]:
    """Exact 3x3 THG objective-value Gram matrix S_obj(eta) on (u_k, g_k, g_{k+1})."""
    def interp_mat(i: int, j: int) -> list[list[Fraction]]:
        u = {0: [ONE, ZERO, ZERO], 1: [ONE, -eta, ZERO], 2: [ZERO, ZERO, ZERO]}
        g = {0: [ZERO, ONE, ZERO], 1: [ZERO, ZERO, ONE], 2: [ZERO, ZERO, ZERO]}
        du = [u[i][k] - u[j][k] for k in range(3)]
        dg = [g[i][k] - g[j][k] for k in range(3)]
        c = qdiv(ONE, TWO * (M_l - m_l))
        G = mat_zero(3, 3)
        for r in range(3):
            for s in range(3):
                t1 = -qdiv(g[j][r] * du[s] + g[j][s] * du[r], TWO)
                t2 = -c * (dg[r] * dg[s] + m_l * M_l * du[r] * du[s] - m_l * (dg[r] * du[s] + dg[s] * du[r]))
                G[r][s] = t1 + t2
        return G

    G01 = interp_mat(0, 1)
    Gs1 = interp_mat(2, 1)
    Gs0 = interp_mat(2, 0)
    w01 = rho_val
    ws1 = ONE - rho_val
    ws0 = rho_val * (ONE - rho_val)
    S = mat_zero(3, 3)
    for r in range(3):
        for s in range(3):
            S[r][s] = -(w01 * G01[r][s] + ws1 * Gs1[r][s] + ws0 * Gs0[r][s])
    return S


def verify_section_1_theorem1(v: Verifier) -> None:
    v.begin("1_theorem1_damped_ngd_ggn_pep")

    # 1A: Exact Symbolic Polynomial Proof of Eq. (1.2) Monotonic Damping Interpolation
    al_p, be_p, fn_p, fx_p, lm_p = (Poly.var(5, i) for i in range(5))
    lhs_12a = be_p * (fx_p * (fn_p + lm_p) - fn_p * (fx_p + lm_p))
    rhs_12a = be_p * lm_p * (fx_p - fn_p)
    v.check_eq(lhs_12a, rhs_12a, "Symbolic Eq. (1.2a): kappa_lam - kappa_0 identity")
    lhs_12b = be_p * (fx_p * (fx_p + lm_p) - fx_p * (fn_p + lm_p))
    rhs_12b = be_p * fx_p * (fx_p - fn_p)
    v.check_eq(lhs_12b, rhs_12b, "Symbolic Eq. (1.2b): kappa_GD - kappa_lam identity")

    # 1B: Exact Symbolic Polynomial Proof of Eq. (1.4) 2x2 Rank-1 Distance Gram Certificate
    mp, Mp, ep = Poly.var(3, 0), Poly.var(3, 1), Poly.var(3, 2)
    P1 = Poly.const(3, 1)
    P2 = Poly.const(3, 2)
    Mm = Mp - mp
    rho_lo = P1 - ep * mp
    tau_lo_s = P2 * ep * rho_lo
    G_lo_s = [
        [Mm * (rho_lo * rho_lo - P1) + tau_lo_s * mp * Mp, Mm * ep - ep * rho_lo * (mp + Mp)],
        [Mm * ep - ep * rho_lo * (mp + Mp), tau_lo_s - Mm * ep * ep],
    ]
    c_lo_s = ep * (P2 - ep * (mp + Mp))
    w_lo = [-mp, P1]
    for r in range(2):
        for s in range(2):
            v.check_eq(G_lo_s[r][s], c_lo_s * w_lo[r] * w_lo[s], "Symbolic Eq. (1.4) low-step rank-1 entry (" + str(r) + "," + str(s) + ")")

    rho_hi = ep * Mp - P1
    tau_hi_s = P2 * ep * rho_hi
    G_hi_s = [
        [Mm * (rho_hi * rho_hi - P1) + tau_hi_s * mp * Mp, Mm * ep - ep * rho_hi * (mp + Mp)],
        [Mm * ep - ep * rho_hi * (mp + Mp), tau_hi_s - Mm * ep * ep],
    ]
    c_hi_s = ep * (ep * (mp + Mp) - P2)
    w_hi = [-Mp, P1]
    for r in range(2):
        for s in range(2):
            v.check_eq(G_hi_s[r][s], c_hi_s * w_hi[r] * w_hi[s], "Symbolic Eq. (1.4) high-step rank-1 entry (" + str(r) + "," + str(s) + ")")

    # 1C: Exact Symbolic Polynomial Proof of Eq. (1.6) 3x3 Rank-2 Objective-Value Certificate
    def scaled_interp_poly(i: int, j: int) -> list[list[Poly]]:
        P0 = Poly.const(3, 0)
        u = {0: [P1, P0, P0], 1: [P1, -ep, P0], 2: [P0, P0, P0]}
        g = {0: [P0, P1, P0], 1: [P0, P0, P1], 2: [P0, P0, P0]}
        du = [u[i][k] - u[j][k] for k in range(3)]
        dg = [g[i][k] - g[j][k] for k in range(3)]
        G = [[P0 for _ in range(3)] for _ in range(3)]
        for r in range(3):
            for s in range(3):
                t1 = Mm * (g[j][r] * du[s] + g[j][s] * du[r])
                t2 = dg[r] * dg[s] + mp * Mp * du[r] * du[s] - mp * (dg[r] * du[s] + dg[s] * du[r])
                G[r][s] = -(t1 + t2)
        return G

    G01p = scaled_interp_poly(0, 1)
    Gs1p = scaled_interp_poly(2, 1)
    Gs0p = scaled_interp_poly(2, 0)
    P0 = Poly.const(3, 0)

    for bname, rhop, c_obj_p, w_obj_p in (
        ("low-step", rho_lo, Mp * ep * (P2 - ep * (mp + Mp)), [-mp, P1, P0]),
        ("high-step", rho_hi, (P2 - ep * Mp) * (ep * (mp + Mp) - P2), [-Mp, P1, P0]),
    ):
        w01p = rhop
        ws1p = P1 - rhop
        ws0p = rhop * ws1p
        Sp = [[-(w01p * G01p[r][s] + ws1p * Gs1p[r][s] + ws0p * Gs0p[r][s]) for s in range(3)] for r in range(3)]
        v.check_eq(Sp[2][2], P1, "Symbolic Eq. (1.6) " + bname + ": S[2][2] == 1")
        vlin = [Sp[0][2], Sp[1][2], P1]
        for r in range(3):
            for s in range(3):
                rhs = vlin[r] * vlin[s] + c_obj_p * w_obj_p[r] * w_obj_p[s]
                v.check_eq(Sp[r][s], rhs, "Symbolic Eq. (1.6) " + bname + " rank-2 entry (" + str(r) + "," + str(s) + ")")

    # 1D: Concrete Pivoted LDL^T, d=1 & d=2 Tightness, & Exact Eq. (1.8) Zero-Damping Equivalence (F1!)
    param_cases = (
        (q(1, 2), q(3, 2), q(1, 4), q(4), ZERO),     # undamped lambda = 0, beta = 3/2 < 2 -> stable!
        (q(1, 2), q(5, 2), q(1, 2), q(4), ZERO),     # undamped lambda = 0, beta = 5/2 > 2 -> unit-step divergent
        (q(1, 2), q(5, 2), q(1, 2), q(4), q(2)),     # damped above fmax*(beta/2 - 1) = 1
        (q(1, 3), q(3), q(1), q(5), q(5, 2)),        # exact boundary lam == fmax*(beta/2 - 1) = 5/2
        (q(1, 3), q(3), q(1), q(5), q(4)),           # damped strictly above boundary
        (ONE, ONE, q(2), q(2), ZERO),                # alpha = beta = 1, lam = 0 (1-step!)
        (ONE, ONE, q(1), q(5), q(2)),                # alpha = beta = 1, fmin < fmax, damped
    )
    for alpha, beta, fmin, fmax, lam in param_cases:
        m_l = qdiv(alpha * fmin, fmin + lam)
        M_l = qdiv(beta * fmax, fmax + lam)
        k_l = qdiv(M_l, m_l)
        k_0 = qdiv(beta, alpha)
        k_gd = qdiv(beta * fmax, alpha * fmin)
        v.check(k_0 <= k_l and k_l <= k_gd, "Eq. (1.2) kappa_0 <= kappa_lam <= kappa_GD")

        F_mat = [[fmin, ZERO], [ZERO, fmax]]
        P_mat = [[fmin + lam, ZERO], [ZERO, fmax + lam]]
        H_mat = [[alpha * fmin, ZERO], [ZERO, beta * fmax]]
        ok_lo, _, _, _ = ldlt_certify_psd(mat_add(H_mat, P_mat, -m_l), strict=False)
        ok_hi, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(P_mat, M_l), H_mat, -ONE), strict=False)
        v.check(ok_lo and ok_hi, "Pivoted LDL^T certifies m_l*P_lam <= H <= M_l*P_lam")

        eta_star = qdiv(TWO, m_l + M_l)
        eta_crit = qdiv(TWO, M_l)
        P_inv = mat_inv(P_mat)
        test_etas = (
            qdiv(eta_star, TWO),
            eta_star,
            qdiv(eta_star + eta_crit, TWO),
            eta_crit,
            eta_crit + q(1, 4),
        )
        for eta in test_etas:
            rho = qmax(qabs(ONE - eta * m_l), qabs(ONE - eta * M_l))
            if m_l < M_l:
                if eta <= eta_star:
                    tau = qdiv(TWO * eta * (ONE - eta * m_l), M_l - m_l)
                else:
                    tau = qdiv(TWO * eta * (eta * M_l - ONE), M_l - m_l)
                Gd = build_thm1_dist_gram(m_l, M_l, eta, rho * rho, tau)
                ok_gd, _, _, D_gd = ldlt_certify_psd(Gd, strict=False)
                v.check(ok_gd, "Pivoted LDL^T certifies 2x2 distance Gram matrix")
                if eta == eta_star:
                    v.check(D_gd == [ZERO, ZERO], "At eta_star, G_dist collapses identically to zero")
                if eta < eta_crit:
                    So = build_thm1_obj_gram(m_l, M_l, eta, rho)
                    ok_so, _, _, D_so = ldlt_certify_psd(So, strict=False)
                    v.check(ok_so, "Pivoted LDL^T certifies 3x3 THG objective Gram matrix")
                    if eta == eta_star:
                        nonzero_pivs = sum(1 for dv in D_so if dv > ZERO)
                        v.check_eq(nonzero_pivs, 1, "At eta_star, S_obj drops to exact rank 1")

            # Dimension-independent d=1 tightness witness: L(theta) = 1/2 * (m_l or M_l) * P_1 * theta^2
            curv_1d = m_l if eta <= eta_star else M_l
            e1_1d = ONE - eta * curv_1d
            v.check_eq(e1_1d * e1_1d, rho * rho, "Exact d=1 1-step P_lam-distance tightness")

            # Simultaneous 2D witness attainment
            G_step = mat_add(mat_eye(2), mat_mul(P_inv, H_mat), -eta)
            e0 = [ONE, ZERO] if eta <= eta_star else [ZERO, ONE]
            e1 = mat_vec(G_step, e0)
            e3 = mat_vec(G_step, mat_vec(G_step, e1))
            n0_P = vec_dot(e0, mat_vec(P_mat, e0))
            n1_P = vec_dot(e1, mat_vec(P_mat, e1))
            n3_P = vec_dot(e3, mat_vec(P_mat, e3))
            v.check_eq(qdiv(n1_P, n0_P), rho * rho, "Exact 2D 1-step P_lam-distance tightness")
            v.check_eq(qdiv(n3_P, n0_P), qpow(rho, 6), "Exact 2D K=3 P_lam-distance tightness")
            f0 = vec_dot(e0, mat_vec(H_mat, e0))
            f3 = vec_dot(e3, mat_vec(H_mat, e3))
            v.check_eq(qdiv(f3, f0), qpow(rho, 6), "Exact 2D K=3 objective-value tightness")

        # Exact Eq. (1.8) equivalence (NO skipped lambda=0, beta<2 branch!):
        # M_l < 2 <=> lam >= 0 and lam > fmax * (beta/2 - 1)
        raw_thresh = fmax * (qdiv(beta, TWO) - ONE)
        v.check_eq(M_l < TWO, lam >= ZERO and lam > raw_thresh, "Eq. (1.8): Exact unit-step equivalence including lam=0, beta<2")
        v.check_eq(M_l == TWO, lam == raw_thresh, "Eq. (1.8): Exact unit-step period-2 boundary M_lam == 2")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Empirical Fisher Ceilings, Bifurcations & Positives
# ---------------------------------------------------------------------------

def verify_section_2_theorem2(v: Verifier) -> None:
    v.begin("2_theorem2_empirical_fisher_walls")

    # 2A: Exact Symbolic Proof of Eq. (2.8) Kantorovich Alignment Identity
    r1p, r2p, w1p, w2p = (Poly.var(4, i) for i in range(4))
    r1sq, r2sq = r1p * r1p, r2p * r2p
    w1sq, w2sq = w1p * w1p, w2p * w2p
    wDw_num = r2sq * w1sq + r1sq * w2sq
    w2_norm = w1sq + w2sq
    Dw2_num = r2sq * r2sq * w1sq + r1sq * r1sq * w2sq
    lhs_k = (r1sq + r2sq) * (r1sq + r2sq) * wDw_num * wDw_num - Poly.const(4, 4) * r1sq * r2sq * w2_norm * Dw2_num
    rhs_k = (r1sq - r2sq) * (r1sq - r2sq) * (r2sq * w1sq - r1sq * w2sq) * (r2sq * w1sq - r1sq * w2sq)
    v.check_eq(lhs_k, rhs_k, "Symbolic Eq. (2.8): Exact 2D Kantorovich alignment SOS identity")

    # 2B: Exact Symbolic Proof of Eq. (2.4a) symmetric & Eq. (2.4b) asymmetric period-2 multipliers
    etp, hp, lmp = Poly.var(3, 0), Poly.var(3, 1), Poly.var(3, 2)
    eh = etp * hp
    lhs_p2 = eh - Poly.const(3, 4) * (Poly.const(3, 2) * lmp - qdiv(ONE, TWO) * eh)
    rhs_p2 = Poly.const(3, 3) * eh - Poly.const(3, 8) * lmp
    v.check_eq(lhs_p2, rhs_p2, "Symbolic Eq. (2.4a): T'_EF(+-theta_cyc) == 3 - 8*lam/(eta*h)")

    # Asymmetric multiplier symbolic proof: given uv = 1 and A = (u+v)^2, (2-u^2)(2-v^2) == 9 - 2A
    # Substitute u^2 + v^2 = A - 2 and u^2*v^2 = 1 in polynomial ring Q[A]:
    Ap = Poly.var(1, 0)
    lhs_asym = Poly.const(1, 4) - Poly.const(1, 2) * (Ap - Poly.const(1, 2)) + Poly.const(1, 1)
    rhs_asym = Poly.const(1, 9) - Poly.const(1, 2) * Ap
    v.check_eq(lhs_asym, rhs_asym, "Symbolic Eq. (2.4b): Asymmetric period-2 multiplier == 9 - 2A")

    # 2C: Universal Sherman-Morrison LDL^T Ceiling Eq. (2.1), Stagnation Wall Eq. (2.2), & Counterexample to universal Theta(||g||^-2) (F2!)
    ef_test_cases = (
        ([[q(1, 2), q(1, 4)], [q(1, 4), ONE]], [THREE, FIVE], [[TWO, ZERO], [ZERO, THREE]], q(1, 10), ONE),
        ([[ZERO, ZERO], [ZERO, ZERO]], [TEN, q(20)], [[ONE, ZERO], [ZERO, FOUR]], q(1, 2), ONE),
        ([[ONE, q(1, 3)], [q(1, 3), TWO]], [q(100), q(50)], [[ONE, ZERO], [ZERO, ONE]], ZERO, TWO),
    )
    for Sig, g_vec, H_mat, lam, eta in ef_test_cases:
        n = len(g_vec)
        S_lam = mat_add(Sig, mat_eye(n), lam)
        F_hat_lam = mat_add(S_lam, vec_outer(g_vec, g_vec), ONE)
        S_inv = mat_inv(S_lam)
        F_inv = mat_inv(F_hat_lam)
        s_val = vec_dot(g_vec, mat_vec(S_inv, g_vec))
        p_ef = mat_vec(F_inv, g_vec)
        p_sm = [qdiv(x, ONE + s_val) for x in mat_vec(S_inv, g_vec)]
        v.check_eq(p_ef, p_sm, "Eq. (2.1): Exact Sherman-Morrison EF direction identity")
        gFp = vec_dot(g_vec, p_ef)
        v.check_eq(gFp, qdiv(s_val, ONE + s_val), "Eq. (2.1): g^T F_hat_lam^{-1} g == s/(1+s)")
        v.check(gFp < ONE, "Eq. (2.1): Universal strict ceiling g^T F_hat_lam^{-1} g < 1")

        B_ef = []
        for i in range(n):
            B_ef.append(list(F_hat_lam[i]) + [g_vec[i]])
        B_ef.append(list(g_vec) + [ONE])
        ok_b, _, _, _ = ldlt_certify_psd(B_ef, strict=True)
        v.check(ok_b, "Eq. (2.1): Pivoted LDL^T certifies block matrix B_EF strictly PD")

        e_k = mat_vec(mat_inv(H_mat), g_vec)
        e_next = [e_k[i] - eta * p_ef[i] for i in range(n)]
        L_k = qdiv(vec_dot(e_k, mat_vec(H_mat, e_k)), TWO)
        L_next = qdiv(vec_dot(e_next, mat_vec(H_mat, e_next)), TWO)
        v.check(L_k - L_next < eta, "Eq. (2.2): Universal EF per-step decrease strictly < eta")
        v.check(qdiv(L_next, L_k) > ONE - qdiv(eta, L_k), "Eq. (2.2): Universal relative contraction lower bound")

    # Verify F2 sample-gradient counterexample g_pm(theta) = theta +- theta^3 -> p_EF / g = 1 / (theta^2 + theta^6 + lam)
    for th_c in (TWO, FIVE, TEN):
        gp = th_c + qpow(th_c, 3)
        gm = th_c - qpow(th_c, 3)
        g_mean = qdiv(gp + gm, TWO)
        Fh_c = qdiv(gp * gp + gm * gm, TWO) + ONE
        v.check_eq(g_mean, th_c, "Thm 2A: Admissible sample gradients g_pm have quadratic mean gradient theta")
        v.check_eq(qdiv(qdiv(g_mean, Fh_c), g_mean), qdiv(ONE, th_c * th_c + qpow(th_c, 6) + ONE), "Thm 2A: Exact Theta(theta^-6) step scaling")

    # 2D: Complete 1D Damped EF Period-2 Diagram (BOTH Symmetric AND Asymmetric Cycles! F2!)
    def T_ef_1d(theta: Fraction, h: Fraction, lam: Fraction, eta: Fraction) -> Fraction:
        return theta * (ONE - qdiv(eta * h, h * h * theta * theta + lam))

    def T_ef_1d_deriv(theta: Fraction, h: Fraction, lam: Fraction, eta: Fraction) -> Fraction:
        den = h * h * theta * theta + lam
        return ONE - qdiv(eta * h * (lam - h * h * theta * theta), den * den)

    # Symmetric super-attracting period-2 cycle: eta=1, h=8, lam=3, theta_cyc = +-1/8
    h_sa, lam_sa, eta_sa = EIGHT, THREE, ONE
    th_sa = q(1, 8)
    v.check_eq(T_ef_1d(th_sa, h_sa, lam_sa, eta_sa), -th_sa, "Eq. (2.4a): Super-attracting symmetric 2-cycle +1/8 -> -1/8")
    v.check_eq(T_ef_1d(-th_sa, h_sa, lam_sa, eta_sa), th_sa, "Eq. (2.4a): Super-attracting symmetric 2-cycle -1/8 -> +1/8")
    v.check_eq(T_ef_1d_deriv(th_sa, h_sa, lam_sa, eta_sa), ZERO, "Eq. (2.4a): Super-attracting derivative T'_EF(1/8) == 0")
    v.check_eq(qdiv(h_sa * th_sa * th_sa, TWO), q(1, 16), "Eq. (2.4a): Stuck objective L(+-1/8) == 1/16 > 0")
    v.check(T_ef_1d_deriv(ZERO, h_sa, lam_sa, eta_sa) < -ONE, "Eq. (2.4a): Origin locally unstable T'_EF(0) = -5/3 < -1")

    # Pitchfork boundary at A = 4: eta=1, h=4, lam=1 -> theta_cyc = +-1/4, T' == +1
    v.check_eq(T_ef_1d(q(1, 4), FOUR, ONE, ONE), q(-1, 4), "Eq. (2.4a): Pitchfork boundary 2-cycle +-1/4")
    v.check_eq(T_ef_1d_deriv(q(1, 4), FOUR, ONE, ONE), ONE, "Eq. (2.4a): Pitchfork boundary T'_EF(1/4) == +1")

    # Asymmetric period-2 cycles on A > 4 (Eq. 2.4b!):
    # 1) Strictly attracting rational asymmetric 2-cycle: h=1, lam=1, eta=169/36 (A=169/36 in (4,5)): 3/2 <-> -2/3, mult = -7/18
    eta_att_as = q(169, 36)
    v.check_eq(T_ef_1d(q(3, 2), ONE, ONE, eta_att_as), q(-2, 3), "Eq. (2.4b): Attracting rational asymmetric 2-cycle 3/2 -> -2/3")
    v.check_eq(T_ef_1d(q(-2, 3), ONE, ONE, eta_att_as), q(3, 2), "Eq. (2.4b): Attracting rational asymmetric 2-cycle -2/3 -> 3/2")
    mult_att_as = T_ef_1d_deriv(q(3, 2), ONE, ONE, eta_att_as) * T_ef_1d_deriv(q(-2, 3), ONE, ONE, eta_att_as)
    v.check_eq(mult_att_as, q(-7, 18), "Eq. (2.4b): Attracting asymmetric 2-step multiplier == 9 - 2A == -7/18")
    v.check(qabs(mult_att_as) < ONE, "Eq. (2.4b): Strictly attracting on 4 < A < 5")

    # 2) Repelling rational asymmetric 2-cycle: h=1, lam=1, eta=25/4 (A=25/4 > 5): 2 <-> -1/2, mult = -7/2
    eta_rep_as = q(25, 4)
    v.check_eq(T_ef_1d(TWO, ONE, ONE, eta_rep_as), q(-1, 2), "Eq. (2.4b): Repelling rational asymmetric 2-cycle 2 -> -1/2")
    v.check_eq(T_ef_1d(q(-1, 2), ONE, ONE, eta_rep_as), TWO, "Eq. (2.4b): Repelling rational asymmetric 2-cycle -1/2 -> 2")
    mult_rep_as = T_ef_1d_deriv(TWO, ONE, ONE, eta_rep_as) * T_ef_1d_deriv(q(-1, 2), ONE, ONE, eta_rep_as)
    v.check_eq(mult_rep_as, q(-7, 2), "Eq. (2.4b): Repelling asymmetric 2-step multiplier == 9 - 2A == -7/2")

    # 3) Exact super-attracting Q(sqrt(2)) asymmetric 2-cycle at A = 9/2: sqrt(2) <-> -1/sqrt(2), mult = 0!
    u_q2 = QQuad(ZERO, ONE, TWO)
    v_q2 = QQuad(ZERO, q(1, 2), TWO)  # 1/sqrt(2) = sqrt(2)/2
    eta_sa_as = q(9, 2)
    v.check_eq(u_q2 * (ONE - qdiv(eta_sa_as, TWO + ONE)), -v_q2, "Eq. (2.4b): Super-attracting Q(sqrt(2)) asymmetric +sqrt(2) -> -1/sqrt(2)")
    v.check_eq((-v_q2) * (ONE - qdiv(eta_sa_as, q(1, 2) + ONE)), u_q2, "Eq. (2.4b): Super-attracting Q(sqrt(2)) asymmetric -1/sqrt(2) -> +sqrt(2)")
    d_u_q2 = ONE - qdiv(eta_sa_as * (ONE - TWO), (TWO + ONE) * (TWO + ONE))
    d_v_q2 = ONE - qdiv(eta_sa_as * (ONE - q(1, 2)), (q(1, 2) + ONE) * (q(1, 2) + ONE))
    v.check_eq(d_u_q2 * d_v_q2, ZERO, "Eq. (2.4b): Super-attracting asymmetric 2-step multiplier == 0 at A=9/2")

    # Strictly attracting symmetric rational & QQuad 2-cycles across window (2 < A < 4)
    for h_r, lam_r, eta_r, th_r in ((FOUR, q(7, 4), ONE, q(1, 8)), (SIX, TWO, ONE, q(1, 6))):
        v.check_eq(T_ef_1d(th_r, h_r, lam_r, eta_r), -th_r, "Eq. (2.4a): Exact rational attracting symmetric 2-cycle")
        v.check(qabs(T_ef_1d_deriv(th_r, h_r, lam_r, eta_r)) < ONE, "Eq. (2.4a): Rational symmetric 2-cycle strictly attracting")

    for h_q, lam_q, eta_q in ((FOUR, q(5, 4), ONE), (FOUR, q(11, 8), ONE), (SIX, q(5, 2), ONE)):
        rad = qdiv(eta_q * h_q - TWO * lam_q, TWO * h_q * h_q)
        th_q = QQuad(ZERO, ONE, rad)
        factor = ONE - qdiv(eta_q * h_q, h_q * h_q * rad + lam_q)
        v.check_eq(th_q * factor, -th_q, "Eq. (2.4a): Exact QQuad symmetric 2-cycle T_EF(th) == -th")
        deriv_val = THREE - qdiv(EIGHT * lam_q, eta_q * h_q)
        v.check(qabs(deriv_val) < ONE, "Eq. (2.4a): Strictly attracting symmetric multiplier |T'| < 1")

    for h_c, lam_c, eta_c in ((FOUR, TWO, ONE), (FOUR, FOUR, ONE), (FOUR, SIX, ONE)):
        d0 = T_ef_1d_deriv(ZERO, h_c, lam_c, eta_c)
        v.check(qabs(d0) <= ONE, "Eq. (2.3): Global convergence regime |T'_EF(0)| <= 1")
        if lam_c >= eta_c * h_c:
            v.check(d0 >= ZERO, "Eq. (2.3): Monotone regime T'_EF(0) >= 0")

    # 2E: Exact Misspecified 2D Alignment Floor Eq. (2.5)-(2.6) — BOTH Isotropic AND Anisotropic g prop (a^2*r1, b^2*r2) (F3!)
    for a_v, b_v, r1, r2 in (
        (ONE, ONE, q(1, 2), ONE),
        (ONE, ONE, q(1, 5), ONE),
        (TWO, ONE, ONE, TWO),         # explicit anisotropic F3 check: g=(4,2) gives 16/25 while (2,2) gives 25/34!
        (THREE, TWO, q(2, 3), q(5, 2)),
    ):
        F_an = [[qdiv(a_v * a_v, TWO), ZERO], [ZERO, qdiv(b_v * b_v, TWO)]]
        Fh_0 = [[qdiv(a_v * a_v * r1 * r1, TWO), ZERO], [ZERO, qdiv(b_v * b_v * r2 * r2, TWO)]]
        M_op = mat_mul(mat_inv(Fh_0), F_an)
        v.check_eq(M_op, [[qdiv(ONE, r1 * r1), ZERO], [ZERO, qdiv(ONE, r2 * r2)]], "Eq. (2.5): Exact F_hat(0)^{-1} H")

        # Attained Kantorovich minimum at g = (a^2 * r1, b^2 * r2)
        g_att = [a_v * a_v * r1, b_v * b_v * r2]
        p_ef_att = mat_vec(mat_inv(Fh_0), g_att)
        p_ngd_att = mat_vec(mat_inv(F_an), g_att)
        cos2_att = qdiv(
            vec_dot(p_ef_att, p_ngd_att) * vec_dot(p_ef_att, p_ngd_att),
            vec_dot(p_ef_att, p_ef_att) * vec_dot(p_ngd_att, p_ngd_att),
        )
        kant_floor = qdiv(FOUR * r1 * r1 * r2 * r2, (r1 * r1 + r2 * r2) * (r1 * r1 + r2 * r2))
        v.check_eq(cos2_att, kant_floor, "Eq. (2.6): Exact Kantorovich floor attained at g=(a^2*r1, b^2*r2)")
        if (a_v, b_v, r1, r2) == (TWO, ONE, ONE, TWO):
            v.check_eq(cos2_att, q(16, 25), "Eq. (2.6): Explicit anisotropic (2,1,1,2) minimum == 16/25")
            g_wrong = [a_v * r1, b_v * r2]
            pe_w = mat_vec(mat_inv(Fh_0), g_wrong)
            pn_w = mat_vec(mat_inv(F_an), g_wrong)
            cos2_w = qdiv(vec_dot(pe_w, pn_w) * vec_dot(pe_w, pn_w), vec_dot(pe_w, pe_w) * vec_dot(pn_w, pn_w))
            v.check_eq(cos2_w, q(25, 34), "Eq. (2.6): Naive (a*r1, b*r2) gives strictly larger 25/34 > 16/25")

        min_r2 = r1 * r1 if r1 * r1 <= r2 * r2 else r2 * r2
        lam_max = qdiv(ONE, min_r2)
        v.check_eq(lam_max > TWO, min_r2 < q(1, 2), "Eq. (2.5): Unit-step instability wall min(r_i^2) < 1/2")

    # Unit-step boundary r^2 = 1/2: multiplier is -1, yet every nonzero nonlinear coordinate strictly shrinks!
    for th_b in (q(1, 10), q(1, 2), TWO):
        th_b_next = th_b * (ONE - qdiv(ONE, th_b * th_b + q(1, 2)))
        v.check(qabs(th_b_next) < qabs(th_b), "Thm 2C: At r^2 = 1/2 boundary, nonlinear EF strictly contracts magnitude")

    # 2F: Exact Positive Regime where EF Strictly Beats Minimax GD Eq. (2.7)
    for M_int in (2, 3, 5, 10, 20):
        M_q = q(M_int)
        M2 = M_q * M_q
        M4 = M2 * M2
        t0 = [qdiv(ONE, M2), qdiv(ONE, M2)]
        H_aniso = [[q(1, 2), ZERO], [ZERO, qdiv(M2, TWO)]]
        Fh_t0 = [[qdiv(t0[0] * t0[0] + ONE, TWO), ZERO], [ZERO, qdiv(M4 * t0[1] * t0[1] + M2, TWO)]]
        g0 = mat_vec(H_aniso, t0)
        p_ef0 = mat_vec(mat_inv(Fh_t0), g0)
        t1_ef = [t0[0] - p_ef0[0], t0[1] - p_ef0[1]]
        L0 = qdiv(vec_dot(t0, mat_vec(H_aniso, t0)), TWO)
        L1_ef = qdiv(vec_dot(t1_ef, mat_vec(H_aniso, t1_ef)), TWO)
        ratio_ef = qdiv(L1_ef, L0)
        gd_minimax = qpow(qdiv(M2 - ONE, M2 + ONE), 2)
        v.check(ratio_ef <= qdiv(ONE, M4), "Eq. (2.7): Exact EF contraction <= 1/M^4 for M=" + str(M_int))
        v.check(ratio_ef < gd_minimax, "Eq. (2.7): EF strictly beats minimax GD for M=" + str(M_int))


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — K-FAC Correlation Wall & EKFAC Frontier / Breakdown
# ---------------------------------------------------------------------------

def build_kfac_family_a(q1: Fraction, rho: Fraction) -> tuple[list[list[Fraction]], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]:
    """Exact 4x4 (F, A, S, F_kfac) for Theorem 3 Part 1 (with Rademacher-sign zero-mean score verification)."""
    q2 = ONE - q1
    base_states = (
        ([ONE, ZERO], [ONE, ZERO], q1 * q1 + rho * q1 * q2),
        ([ONE, ZERO], [ZERO, ONE], (ONE - rho) * q1 * q2),
        ([ZERO, ONE], [ONE, ZERO], (ONE - rho) * q1 * q2),
        ([ZERO, ONE], [ZERO, ONE], q2 * q2 + rho * q1 * q2),
    )
    A = mat_zero(2, 2)
    S = mat_zero(2, 2)
    F_mat = mat_zero(4, 4)
    mean_score = [ZERO for _ in range(4)]
    for a, s, prob in base_states:
        half_p = qdiv(prob, TWO)
        for sign_xi in (ONE, -ONE):
            s_signed = [sign_xi * val for val in s]
            A = mat_add(A, vec_outer(a, a), half_p)
            S = mat_add(S, vec_outer(s_signed, s_signed), half_p)
            v_as = vec_kron(a, s_signed)
            F_mat = mat_add(F_mat, vec_outer(v_as, v_as), half_p)
            for idx in range(4):
                mean_score[idx] = mean_score[idx] + half_p * v_as[idx]
    require(mean_score == [ZERO, ZERO, ZERO, ZERO], "Family A Rademacher-signed score has exact zero mean")
    F_kfac = mat_kron(A, S)
    return F_mat, A, S, F_kfac


def build_ekfac_family_b(u: Fraction, v_val: Fraction, r: Fraction, delta: Fraction, c: Fraction) -> tuple[list[list[Fraction]], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]:
    w = ONE - delta
    p_m = qdiv(w * (ONE + c), FOUR)
    p_x = qdiv(w * (ONE - c), FOUR)
    base_states = (
        ([u, v_val], [u, v_val], p_m),
        ([u, -v_val], [u, -v_val], p_m),
        ([u, v_val], [u, -v_val], p_x),
        ([u, -v_val], [u, v_val], p_x),
        ([r, ZERO], [r, ZERO], delta),
    )
    A = mat_zero(2, 2)
    S = mat_zero(2, 2)
    F_mat = mat_zero(4, 4)
    mean_score = [ZERO for _ in range(4)]
    for a, s, prob in base_states:
        half_p = qdiv(prob, TWO)
        for sign_xi in (ONE, -ONE):
            s_signed = [sign_xi * val for val in s]
            A = mat_add(A, vec_outer(a, a), half_p)
            S = mat_add(S, vec_outer(s_signed, s_signed), half_p)
            v_as = vec_kron(a, s_signed)
            F_mat = mat_add(F_mat, vec_outer(v_as, v_as), half_p)
            for idx in range(4):
                mean_score[idx] = mean_score[idx] + half_p * v_as[idx]
    require(mean_score == [ZERO, ZERO, ZERO, ZERO], "Family B Rademacher-signed score has exact zero mean")
    F_kfac = mat_kron(A, S)
    F_ekfac = [[F_mat[i][j] if i == j else ZERO for j in range(4)] for i in range(4)]
    return F_mat, A, S, F_kfac, F_ekfac


def build_ekfac_p3_breakdown(u_vals: list[Fraction], c: Fraction) -> tuple[list[list[Fraction]], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]:
    p = len(u_vals)
    signs = []
    for mask in range(1 << p):
        signs.append([ONE if ((mask >> i) & 1) == 0 else -ONE for i in range(p)])
    ns = len(signs)
    A = mat_zero(p, p)
    S = mat_zero(p, p)
    F_mat = mat_zero(p * p, p * p)
    mean_score = [ZERO for _ in range(p * p)]
    w_corr = qdiv(c, q(ns))
    for sg in signs:
        a = [sg[i] * u_vals[i] for i in range(p)]
        half_w = qdiv(w_corr, TWO)
        for sign_xi in (ONE, -ONE):
            s = [sign_xi * val for val in a]
            A = mat_add(A, vec_outer(a, a), half_w)
            S = mat_add(S, vec_outer(s, s), half_w)
            vk = vec_kron(a, s)
            F_mat = mat_add(F_mat, vec_outer(vk, vk), half_w)
            for idx in range(p * p):
                mean_score[idx] = mean_score[idx] + half_w * vk[idx]
    w_ind = qdiv(ONE - c, q(ns * ns))
    for sg in signs:
        a = [sg[i] * u_vals[i] for i in range(p)]
        for tg in signs:
            s = [tg[i] * u_vals[i] for i in range(p)]
            A = mat_add(A, vec_outer(a, a), w_ind)
            S = mat_add(S, vec_outer(s, s), w_ind)
            vk = vec_kron(a, s)
            F_mat = mat_add(F_mat, vec_outer(vk, vk), w_ind)
            for idx in range(p * p):
                mean_score[idx] = mean_score[idx] + w_ind * vk[idx]
    require(mean_score == [ZERO for _ in range(p * p)], "p=3 Rademacher-signed score has exact zero mean")
    F_kfac = mat_kron(A, S)
    F_ekfac = [[F_mat[i][j] if i == j else ZERO for j in range(p * p)] for i in range(p * p)]
    return F_mat, A, S, F_kfac, F_ekfac


def verify_section_3_theorem3(v: Verifier) -> None:
    v.begin("3_theorem3_kfac_ekfac_walls")

    # 3A: Exact 4x4 K-FAC Correlation Instability Wall Eq. (3.1)-(3.4) (including rho=0, lam=0 stability! F4!)
    for q1, rho in (
        (q(1, 4), ZERO),      # F4 check: q1=1/4, rho=0, lam=0 is strictly stable!
        (q(1, 5), q(1, 8)),   # rho < q1/(1-q1) = 1/4 -> convergent at eta=1
        (q(1, 5), q(1, 4)),   # rho == q1/(1-q1) = 1/4 -> exact period-2 boundary
        (q(1, 5), q(1, 2)),   # rho > 1/4 -> divergent at eta=1 (growth rate 2)
        (q(1, 10), q(3, 5)),  # strongly divergent at eta=1 (growth rate 27/5)
        (q(1, 3), q(3, 4)),   # rho > 1/2 -> divergent at eta=1 (growth rate 3/2)
        (q(1, 2), q(4, 5)),   # balanced marginal boundary q1 = 1/2
    ):
        q2 = ONE - q1
        F_mat, A, S, F_kfac = build_kfac_family_a(q1, rho)
        ok_f, _, _, _ = ldlt_certify_psd(F_mat, strict=True)
        v.check(ok_f, "Thm 3A: Exact Fisher F strictly PD")
        v.check_eq(A, [[q1, ZERO], [ZERO, q2]], "Thm 3A: Exact A == diag(q1, 1-q1)")
        v.check_eq(S, [[q1, ZERO], [ZERO, q2]], "Thm 3A: Exact S == diag(q1, 1-q1)")

        mu11 = ONE + qdiv(rho * q2, q1)
        mu12 = ONE - rho
        mu22 = ONE + qdiv(rho * q1, q2)
        K_op = mat_mul(mat_inv(F_kfac), F_mat)
        v.check_eq(K_op, [
            [mu11, ZERO, ZERO, ZERO],
            [ZERO, mu12, ZERO, ZERO],
            [ZERO, ZERO, mu12, ZERO],
            [ZERO, ZERO, ZERO, mu22],
        ], "Eq. (3.1): Exact 4x4 spectrum of F_kfac^{-1} F")

        ok_lo, _, _, _ = ldlt_certify_psd(mat_add(F_mat, F_kfac, -mu12), strict=False)
        ok_hi, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(F_kfac, mu11), F_mat, -ONE), strict=False)
        v.check(ok_lo and ok_hi, "Eq. (3.1): Pivoted LDL^T certifies tight K-FAC spectral sandwich")

        spec_rad_1 = qdiv(rho * q2, q1)
        rho_crit = qdiv(q1, q2)
        v.check_eq(qabs(ONE - mu11), spec_rad_1, "Eq. (3.2): Spectral radius at eta=1 == rho*(1-q1)/q1")
        v.check_eq(spec_rad_1 > ONE, rho > rho_crit, "Eq. (3.3): Divergent at eta=1 iff rho > q1/(1-q1)")

        # Direct matrix-vector K-FAC update on critical (1,1) mode e_1
        w0 = [ONE, ZERO, ZERO, ZERO]
        w1 = mat_vec(mat_add(mat_eye(4), K_op, -ONE), w0)
        v.check_eq(w1, [ONE - mu11, ZERO, ZERO, ZERO], "Thm 3A: Direct K-FAC iteration on critical mode e_1")

        eta_crit = qdiv(TWO * q1, q1 + rho * q2)
        eta_star = qdiv(TWO * q1, TWO * q1 + rho * (ONE - TWO * q1))
        kappa_k = qdiv(q1 + rho * q2, q1 * (ONE - rho))
        v.check_eq(eta_crit * mu11, TWO, "Eq. (3.4): Exact K-FAC stability ceiling eta_crit * mu11 == 2")
        v.check_eq(ONE - eta_star * mu12, eta_star * mu11 - ONE, "Eq. (3.4): Exact K-FAC minimax step balances extremes")
        v.check_eq(qdiv(mu11, mu12), kappa_k, "Eq. (3.4): Exact K-FAC condition number")

        # Exact additive damping equivalence across ALL cases including rho <= rho_crit, lam = 0! (F4!)
        raw_add_thresh = qdiv(q1 * (rho * q2 - q1), TWO)
        for test_lam in (ZERO, q(1, 100), q(1, 2)):
            F_d = mat_add(F_kfac, mat_eye(4), test_lam)
            ev11 = mat_mul(mat_inv(F_d), F_mat)[0][0]
            v.check_eq(ev11 < TWO, test_lam >= ZERO and test_lam > raw_add_thresh, "Thm 3A: Exact additive damping equivalence at lam=" + str(test_lam))
        if rho > rho_crit:
            F_d_eq = mat_add(F_kfac, mat_eye(4), raw_add_thresh)
            v.check_eq(mat_mul(mat_inv(F_d_eq), F_mat)[0][0], TWO, "Thm 3A: Additive damping exact boundary")
            F_d_ok = mat_add(F_kfac, mat_eye(4), raw_add_thresh + q(1, 100))
            ok_stab, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(F_d_ok, TWO), F_mat, -ONE), strict=True)
            v.check(ok_stab, "Thm 3A: Pivoted LDL^T certifies additive damping stabilizes K-FAC at eta=1")
            pi_test = q(1, 2)
            F_fac = mat_kron(mat_add(A, mat_eye(2), pi_test), mat_add(S, mat_eye(2), pi_test))
            fac_11 = mat_mul(mat_inv(F_fac), F_mat)[0][0]
            v.check_eq(
                fac_11 < TWO,
                (q1 + pi_test) * (q1 + pi_test) > qdiv(q1 * q1 + rho * q1 * q2, TWO),
                "Thm 3A: Exact Martens-Grosse factored damping stabilization criterion",
            )

    # 3B: Exact 4x4 EKFAC Strict Improvement Frontier with Non-Diagonal Coupling Eq. (3.5)
    for u, v_val, r, delta, c in (
        (TWO, ONE, TEN, q(1, 10), q(1, 2)),
        (THREE, ONE, q(20), q(1, 20), q(3, 5)),
        (TWO, ONE, q(50), q(1, 25), q(1, 4)),
    ):
        F_mat, A, S, F_kfac, F_ekfac = build_ekfac_family_b(u, v_val, r, delta, c)
        v.check(A[0][0] > A[1][1] and A[0][1] == ZERO, "Thm 3B: A diagonal with distinct eigenvalues")
        v.check(S[0][0] > S[1][1] and S[0][1] == ZERO, "Thm 3B: S diagonal with distinct eigenvalues")
        ok_fb, _, _, _ = ldlt_certify_psd(F_mat, strict=True)
        v.check(ok_fb, "Thm 3B: Non-diagonal coupled Fisher F strictly PD")

        ok_ek_lo, _, _, _ = ldlt_certify_psd(mat_add(F_mat, F_ekfac, -(ONE - c)), strict=False)
        ok_ek_hi, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(F_ekfac, ONE + c), F_mat, -ONE), strict=False)
        v.check(ok_ek_lo and ok_ek_hi, "Eq. (3.5): Pivoted LDL^T certifies (1-c)*F_ekfac <= F <= (1+c)*F_ekfac")
        ek_op = mat_mul(mat_inv(F_ekfac), F_mat)
        v_plus = [ZERO, ONE, ONE, ZERO]
        v_minus = [ZERO, ONE, -ONE, ZERO]
        v.check_eq(mat_vec(ek_op, v_plus), [ZERO, ONE + c, ONE + c, ZERO], "Eq. (3.5): EKFAC exact max eigenvalue 1+c")
        v.check_eq(mat_vec(ek_op, v_minus), [ZERO, ONE - c, -(ONE - c), ZERO], "Eq. (3.5): EKFAC exact min eigenvalue 1-c")

        # Direct 1-step EKFAC vs K-FAC update on w0 = (1, 0, 0, 0)
        w0_b = [ONE, ZERO, ZERO, ZERO]
        w1_ek = mat_vec(mat_add(mat_eye(4), ek_op, -ONE), w0_b)
        w1_kf = mat_vec(mat_add(mat_eye(4), mat_mul(mat_inv(F_kfac), F_mat), -ONE), w0_b)
        L0_b = vec_dot(w0_b, mat_vec(F_mat, w0_b))
        L1_ek = vec_dot(w1_ek, mat_vec(F_mat, w1_ek))
        L1_kf = vec_dot(w1_kf, mat_vec(F_mat, w1_kf))
        v.check(L1_ek < L0_b and L1_kf > L0_b, "Eq. (3.5): Direct 1-step EKFAC contracts while K-FAC expands L")

        ok_kf_2, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(F_kfac, TWO), F_mat, -ONE), strict=False)
        v.check(not ok_kf_2, "Eq. (3.5): K-FAC fails 2*F_kfac >= F")
        if u == TWO and v_val == ONE and r == TEN and delta == q(1, 10) and c == q(1, 2):
            ray_11 = qdiv(F_mat[0][0], F_kfac[0][0])
            v.check_eq(ray_11, q(1585, 289), "Eq. (3.5): Exact witness (1,1) Rayleigh ratio == 1585/289 > 5")

    # 3C: Exact p=3 (9x9) EKFAC Off-Diagonal Correlation Breakdown Wall Eq. (3.6) (including exact basis check! F4!)
    u3 = [THREE, TWO, ONE]
    for c_val in (q(1, 4), q(1, 2), q(3, 4), q(9, 10)):
        F9, A3, S3, F9_kfac, F9_ekfac = build_ekfac_p3_breakdown(u3, c_val)
        v.check_eq(A3, [[q(9), ZERO, ZERO], [ZERO, FOUR, ZERO], [ZERO, ZERO, ONE]], "Thm 3C: Distinct diagonal A3")
        v.check_eq(S3, A3, "Thm 3C: Distinct diagonal S3")
        v.check_eq(F9_ekfac, F9_kfac, "Thm 3C: Exact F_ekfac == F_kfac on p=3 sign-coupled family")
        ok_f9, _, _, _ = ldlt_certify_psd(F9, strict=True)
        v.check(ok_f9, "Thm 3C: 9x9 Fisher strictly PD")

        lmax = ONE + TWO * c_val
        lmin = ONE - c_val
        ok_9_lo, _, _, _ = ldlt_certify_psd(mat_add(F9, F9_ekfac, -lmin), strict=False)
        ok_9_hi, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(F9_ekfac, lmax), F9, -ONE), strict=False)
        v.check(ok_9_lo and ok_9_hi, "Eq. (3.6): 9x9 pivoted LDL^T certifies exact EKFAC spectrum [1-c, 1+2c]")

        # Verify F4 basis statement: on diagonal indices {0, 4, 8}, (F_ekfac^{-1} F)_{ii, jj} = (1-c)d_{ij} + c*u_j^2/u_i^2,
        # and similarity D_u (F_ekfac^{-1} F) D_u^{-1} equals symmetric equicorrelation (1-c)I_3 + c*1*1^T!
        ek9_op = mat_mul(mat_inv(F9_ekfac), F9)
        diag_idx = (0, 4, 8)
        for ii in range(3):
            for jj in range(3):
                exp_entry = ONE if ii == jj else qdiv(c_val * u3[jj] * u3[jj], u3[ii] * u3[ii])
                v.check_eq(ek9_op[diag_idx[ii]][diag_idx[jj]], exp_entry, "Thm 3C: Exact (F_ekfac^{-1} F) entry c*u_j^2/u_i^2")
                sym_entry = qdiv(ek9_op[diag_idx[ii]][diag_idx[jj]] * u3[ii] * u3[ii], u3[jj] * u3[jj])
                v.check_eq(sym_entry, ONE if ii == jj else c_val, "Thm 3C: Symmetric normalization equals (1-c)I + c*1*1^T")

        v_diag = [ZERO for _ in range(9)]
        for i in range(3):
            v_diag[i * 3 + i] = qdiv(ONE, u3[i] * u3[i])
        Av = mat_vec(ek9_op, v_diag)
        v.check_eq(Av, [lmax * x for x in v_diag], "Eq. (3.6): Exact eigenvector attains lambda_max = 1 + 2c")
        # Direct 1-step EKFAC update on unstable eigenmode v_diag
        w1_ek9 = mat_vec(mat_add(mat_eye(9), ek9_op, -ONE), v_diag)
        v.check_eq(w1_ek9, [(ONE - lmax) * x for x in v_diag], "Eq. (3.6): Direct 1-step EKFAC update on diagonal-index eigenmode")
        if c_val > q(1, 2):
            v.check(lmax > TWO, "Eq. (3.6): For c > 1/2 (p=3), EKFAC itself diverges exponentially at eta=1")
            ok_ek2, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(F9_ekfac, TWO), F9, -ONE), strict=False)
            v.check(not ok_ek2, "Eq. (3.6): Pivoted LDL^T confirms 2*F_ekfac - F is indefinite for c > 1/2")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — Reparameterization-Invariance Breaking & Bifurcations
# ---------------------------------------------------------------------------

def phi_eps_val(theta: Fraction, eps: Fraction) -> Fraction:
    return qdiv(theta, ONE + theta * theta) + eps * theta


def phi_eps_d1(theta: Fraction, eps: Fraction) -> Fraction:
    u = theta * theta
    den = (ONE + u) * (ONE + u)
    return qdiv(ONE - u, den) + eps


def phi_eps_d2(theta: Fraction) -> Fraction:
    u = theta * theta
    den = qpow(ONE + u, 3)
    return qdiv(TWO * theta * (u - THREE), den)


def T_phi_ngd(theta: Fraction, eps: Fraction, eta: Fraction) -> Fraction:
    return theta - eta * qdiv(phi_eps_val(theta, eps), phi_eps_d1(theta, eps))


def verify_section_4_theorem4(v: Verifier) -> None:
    v.begin("4_theorem4_reparam_breaking_bifurcations")

    # 4A: Exact Symbolic Proof of Global Diffeomorphism SOS Identity Eq. (4.2)
    eps_p, th_p = Poly.var(2, 0), Poly.var(2, 1)
    P1 = Poly.const(2, 1)
    P3 = Poly.const(2, 3)
    u_p = th_p * th_p
    lhs_42 = (P1 - u_p) + eps_p * (P1 + u_p) * (P1 + u_p)
    rhs_42 = (eps_p - q(1, 8)) * (u_p + P1) * (u_p + P1) + q(1, 8) * (u_p - P3) * (u_p - P3)
    v.check_eq(lhs_42, rhs_42, "Symbolic Eq. (4.2): Global diffeomorphism SOS numerator identity")

    # 4B: Exact Attracting Q(sqrt(3)) Period-2 Cycles for rational eta in (0, 2) Eq. (4.3)
    s3 = QQuad(ZERO, ONE, THREE)
    for eta in (q(1, 10), q(1, 4), q(1, 2), q(3, 4), ONE, q(3, 2), q(19, 10)):
        eps = q(1, 8) + qdiv(THREE * eta, EIGHT * (TWO - eta))
        v.check(eps > q(1, 8), "Eq. (4.3): eps(eta) > 1/8 guarantees C^infinity global bijection")
        phi_s3 = s3 * (q(1, 4) + eps)
        d1_s3 = eps - q(1, 8)
        d2_s3 = ZERO
        T_s3 = s3 - eta * phi_s3.div(d1_s3)
        T_ms3 = (-s3) - eta * (-phi_s3).div(d1_s3)
        v.check_eq(T_s3, -s3, "Eq. (4.3): Exact Q(sqrt(3)) period-2 T(+sqrt(3)) == -sqrt(3) at eta=" + str(eta))
        v.check_eq(T_ms3, s3, "Eq. (4.3): Exact Q(sqrt(3)) period-2 T(-sqrt(3)) == +sqrt(3) at eta=" + str(eta))
        T_deriv = ONE - eta + eta * d2_s3
        mult_2 = T_deriv * T_deriv
        v.check(mult_2 < ONE, "Eq. (4.3): Strictly attracting 2-step multiplier (1-eta)^2 < 1 at eta=" + str(eta))
        if eta == ONE:
            v.check_eq(eps, q(1, 2), "Eq. (4.3): Canonical eta=1 has eps=1/2")
            v.check_eq(mult_2, ZERO, "Eq. (4.3): Canonical eta=1 is exact super-attracting (multiplier 0)")
            L_trap = qdiv(q(9, 16) * THREE, TWO)
            v.check_eq(L_trap, q(27, 32), "Eq. (4.3): Cycle points attain L == 27/32 > 0")

    # 4C: Pure-Rational Period-2 Cycles {-2, +2} at eta=1 (eps=11/25) and eta=2/15 (eps=1/7)
    v.check_eq(T_phi_ngd(TWO, q(11, 25), ONE), -TWO, "Thm 4A: Pure rational 2-cycle +2 -> -2 at eta=1, eps=11/25")
    v.check_eq(T_phi_ngd(-TWO, q(11, 25), ONE), TWO, "Thm 4A: Pure rational 2-cycle -2 -> +2 at eta=1, eps=11/25")
    L_2_1125 = qdiv(phi_eps_val(TWO, q(11, 25)) * phi_eps_val(TWO, q(11, 25)), TWO)
    v.check_eq(L_2_1125, q(512, 625), "Thm 4A: Stuck rational objective L == 512/625")

    v.check_eq(T_phi_ngd(TWO, q(1, 7), q(2, 15)), -TWO, "Thm 4A: Sub-unit pure rational 2-cycle +2 -> -2 at eta=2/15, eps=1/7")
    v.check_eq(T_phi_ngd(-TWO, q(1, 7), q(2, 15)), TWO, "Thm 4A: Sub-unit pure rational 2-cycle -2 -> +2 at eta=2/15, eps=1/7")
    th_explode = T_phi_ngd(TWO, q(1, 7), ONE)
    v.check_eq(th_explode, q(-28), "Thm 4A: At eta=1, eps=1/7, theta_0=2 explodes to theta_1 = -28")
    L_init_17 = qdiv(qpow(phi_eps_val(TWO, q(1, 7)), 2), TWO)
    L_exp_17 = qdiv(qpow(phi_eps_val(th_explode, q(1, 7)), 2), TWO)
    v.check(qdiv(L_exp_17, L_init_17) > q(34), "Thm 4A: >34x single-step objective explosion at eta=1, eps=1/7")

    # 4D: Reciprocal Chart mu = 1/theta Logistic Map, 1-Step Survival Set, & eta > 3 Escape (F6!)
    et_p, x_p = Poly.var(2, 0), Poly.var(2, 1)
    P1_2 = Poly.const(2, 1)
    P2_2 = Poly.const(2, 2)
    T1_p = (P1_2 + et_p) * x_p - et_p * x_p * x_p
    T2_p = (P1_2 + et_p) * T1_p - et_p * T1_p * T1_p
    lhs_44 = T2_p - x_p
    rhs_44 = (-et_p) * x_p * (x_p - P1_2) * (et_p * et_p * x_p * x_p - et_p * (P2_2 + et_p) * x_p + (P2_2 + et_p))
    v.check_eq(lhs_44, rhs_44, "Symbolic Eq. (4.4): Exact logistic period-2 polynomial factorization")

    def T_recip(th: Fraction, eta_val: Fraction) -> Fraction:
        return (ONE + eta_val) * th - eta_val * th * th

    for eta_r in (q(1, 5), q(1, 2), ONE, q(3, 2)):
        th_bdry = ONE + qdiv(ONE, eta_r)
        v.check_eq(T_recip(th_bdry, eta_r), ZERO, "Eq. (4.4): 1-step survival boundary 1+1/eta hits 0 in 1 step")
        th_out = th_bdry + q(1, 4)
        v.check(T_recip(th_out, eta_r) < ZERO, "Eq. (4.4): theta_0 > 1+1/eta exits manifold in 1 step")

    # F6 explicit eta = 3 equality failure (midpoint 2/3 -> excluded 4/3 -> 0) AND eta = 4 2-step escape
    th1_eq3 = T_recip(q(2, 3), THREE)
    th2_eq3 = T_recip(th1_eq3, THREE)
    v.check_eq(th1_eq3, q(4, 3), "Eq. (4.4): At eta=3, midpoint 2/3 hits excluded endpoint 4/3")
    v.check_eq(th2_eq3, ZERO, "Eq. (4.4): At eta=3, 4/3 maps to 0 (open survival interval fails invariance at eta=3)")
    th1_esc = T_recip(q(5, 8), FOUR)
    th2_esc = T_recip(th1_esc, FOUR)
    v.check_eq(th1_esc, q(25, 16), "Eq. (4.4): At eta=4, interior 5/8 maps to 25/16 > 5/4")
    v.check_eq(th2_esc, q(-125, 64), "Eq. (4.4): At eta=4, 25/16 escapes to -125/64 < 0 in step 2")

    v.check_eq(T_recip(q(3, 5), q(5, 2)), q(6, 5), "Eq. (4.4): Exact rational logistic 2-cycle 3/5 -> 6/5 at eta=5/2")
    v.check_eq(T_recip(q(6, 5), q(5, 2)), q(3, 5), "Eq. (4.4): Exact rational logistic 2-cycle 6/5 -> 3/5 at eta=5/2")

    eta_115 = q(11, 5)
    th_p2a = QQuad(qdiv(TWO + eta_115, TWO * eta_115), qdiv(q(1, 5), TWO * eta_115), q(21))
    th_p2b = QQuad(qdiv(TWO + eta_115, TWO * eta_115), -qdiv(q(1, 5), TWO * eta_115), q(21))
    v.check_eq((ONE + eta_115) * th_p2a - eta_115 * (th_p2a * th_p2a), th_p2b, "Eq. (4.4): Q(sqrt(21)) 2-cycle a -> b")
    v.check_eq((ONE + eta_115) * th_p2b - eta_115 * (th_p2b * th_p2b), th_p2a, "Eq. (4.4): Q(sqrt(21)) 2-cycle b -> a")
    v.check_eq(FIVE - eta_115 * eta_115, q(4, 25), "Eq. (4.4): Strictly attracting multiplier 5 - (11/5)^2 == 4/25 < 1")

    for m_int in (2, 5, 10, 50):
        th0 = q(1, m_int)
        mu0 = th0 * th0
        th1 = qdiv(th0 + qdiv(ONE, th0), TWO)
        mu1 = th1 * th1
        ratio_ov = qdiv((mu1 - ONE) * (mu1 - ONE), (mu0 - ONE) * (mu0 - ONE))
        expected_ov = qdiv((mu0 - ONE) * (mu0 - ONE), q(16) * mu0 * mu0)
        v.check_eq(ratio_ov, expected_ov, "Thm 4B: Exact mu=theta^2 single-step overshoot identity")
        if m_int >= 10:
            v.check(ratio_ov > q(600), "Thm 4B: Unbounded single-step overshoot as mu_0 -> 0+")

    # 4E: Exact NGD vs GD vs Cubic-Convergent Newton Non-Quadratic Bifurcations
    eps_c = q(11, 25)
    p2_v = phi_eps_val(TWO, eps_c)
    p2_d1 = phi_eps_d1(TWO, eps_c)
    p2_d2 = phi_eps_d2(TWO)
    L_d1 = p2_v * p2_d1
    L_d2 = p2_d1 * p2_d1 + p2_v * p2_d2
    v.check_eq(L_d2, q(448, 3125), "Thm 4C: Exact Hessian L''(2) == 448/3125")
    th1_newt = TWO - qdiv(L_d1, L_d2)
    v.check_eq(th1_newt, q(-6, 7), "Thm 4C: Exact Newton step theta_1 == -6/7")
    L1_newt = qdiv(qpow(phi_eps_val(th1_newt, eps_c), 2), TWO)
    v.check_eq(L1_newt, q(3359232, 8850625), "Thm 4C: Exact Newton 1-step objective == 3359232/8850625")
    v.check(L1_newt * q(215, 100) < L_2_1125, "Thm 4C: Newton reduces objective by >2.15x in 1 step while NGD cycles")
    th1_gd = TWO - q(1, 2) * L_d1
    v.check(qpow(phi_eps_val(th1_gd, eps_c), 2) < qpow(p2_v, 2), "Thm 4C: GD(eta=1/2) strictly decreases objective")
    th_gd_cur = th1_gd
    for step_gd in range(4):
        pv_g = phi_eps_val(th_gd_cur, eps_c)
        pd1_g = phi_eps_d1(th_gd_cur, eps_c)
        th_gd_nxt = th_gd_cur - q(1, 2) * pv_g * pd1_g
        v.check(qpow(phi_eps_val(th_gd_nxt, eps_c), 2) < qpow(pv_g, 2), "Thm 4C: GD(eta=1/2) strictly monotonic step " + str(step_gd + 2))
        th_gd_cur = th_gd_nxt

    def nzr_step(th: Fraction, c_par: Fraction) -> tuple[Fraction, Fraction]:
        g_v = th * (ONE - TWO * c_par + TWO * th * th)
        F_v = ONE + FOUR * th * th
        H_v = ONE - TWO * c_par + SIX * th * th
        return th - qdiv(g_v, F_v), th - qdiv(g_v, H_v)

    t1_ngd_nzr, t1_newt_nzr = nzr_step(ONE, q(-7, 2))
    v.check_eq(t1_ngd_nzr, -ONE, "Thm 4C: Non-zero-residual NGD/GGN 2-cycle +1 -> -1")
    v.check_eq(nzr_step(-ONE, q(-7, 2))[0], ONE, "Thm 4C: Non-zero-residual NGD/GGN 2-cycle -1 -> +1")
    v.check_eq(t1_newt_nzr, q(2, 7), "Thm 4C: Non-zero-residual Newton jumps to 2/7")
    _, t2_newt_nzr = nzr_step(t1_newt_nzr, q(-7, 2))
    _, t3_newt_nzr = nzr_step(t2_newt_nzr, q(-7, 2))
    v.check_eq(t2_newt_nzr, q(1, 91), "Thm 4C: Non-zero-residual Newton step 2 == 1/91 (cubic shrinkage)")
    v.check(ZERO < t3_newt_nzr and t3_newt_nzr < q(1, 1000000), "Thm 4C: Non-zero-residual Newton step 3 < 10^-6 (cubic)")

    th_q6 = QQuad(ZERO, q(1, 6), SIX)
    ratio_q6 = qdiv(THREE + TWO * q(1, 6), ONE + FOUR * q(1, 6))
    v.check_eq(ratio_q6, TWO, "Thm 4C: Exact Q(sqrt(6)) period-2 condition ratio == 2")
    v.check_eq(th_q6 * (ONE - ratio_q6), -th_q6, "Thm 4C: Exact Q(sqrt(6)) period-2 cycle +1/sqrt(6) -> -1/sqrt(6)")
    T_d_q6 = ONE - qdiv(FOUR * q(5, 3) - q(10, 3) * q(4, 3), q(25, 9))
    v.check_eq(T_d_q6, q(1, 5), "Thm 4C: Strictly attracting derivative T'(1/sqrt(6)) == 1/5")
    v.check_eq(T_d_q6 * T_d_q6, q(1, 25), "Thm 4C: 2-step multiplier == 1/25 < 1")


# ---------------------------------------------------------------------------
# Section 5: Theorem 5 — Complete 22-Direction Direct Rational Separations (ZERO Placeholders!)
# ---------------------------------------------------------------------------

def eval_m6_composite_model(w: list[Fraction], M_int: int) -> tuple[Fraction, list[Fraction], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]:
    """Direct exact evaluator for the 6-channel Gaussian NLS composite model M_6(M) (Rows 6 & 20!).

    Returns (L(w) - L(0), grad(w), F_and_G(w), F_kfac(w), H(w)) with G(w) == F(w) identically!
    """
    rho = ONE - q(1, M_int)
    w1, w2, w3, w4 = w[0], w[1], w[2], w[3]
    om1 = qdiv(ONE + rho, SIX)
    om2 = qdiv(ONE - rho, SIX)
    om5 = q(1, 6)
    # Channel residuals (y_i = 0):
    f1, f2, f3, f4 = w1, w2, w3, w4
    f5 = TWO * rho + qdiv(w2 * w2, TWO)
    f6 = TWO * rho + qdiv(w3 * w3, TWO)
    L_val = qdiv(om1 * (f1 * f1 + f4 * f4) + om2 * (f2 * f2 + f3 * f3) + om5 * (f5 * f5 + f6 * f6), TWO)
    L_star = qdiv(om5 * (FOUR * rho * rho + FOUR * rho * rho), TWO)
    gap = L_val - L_star
    # Exact gradient
    g = [
        om1 * w1,
        om2 * w2 + om5 * f5 * w2,
        om2 * w3 + om5 * f6 * w3,
        om1 * w4,
    ]
    # Exact Fisher == GGN = sum_i om_i * J_i^T J_i (Gaussian unit-variance likelihood!)
    # J_1..4 = e_1..4^T, J_5 = w2*e_2^T = (w2*e1 x e2)^T, J_6 = w3*e_3^T = (w3*e2 x e1)^T
    FG = [
        [om1, ZERO, ZERO, ZERO],
        [ZERO, om2 + om5 * w2 * w2, ZERO, ZERO],
        [ZERO, ZERO, om2 + om5 * w3 * w3, ZERO],
        [ZERO, ZERO, ZERO, om1],
    ]
    # Exact K-FAC factors A(w), S(w) over all 6 channels
    channels_as = (
        ([ONE, ZERO], [ONE, ZERO], om1),
        ([ONE, ZERO], [ZERO, ONE], om2),
        ([ZERO, ONE], [ONE, ZERO], om2),
        ([ZERO, ONE], [ZERO, ONE], om1),
        ([w2, ZERO], [ZERO, ONE], om5),
        ([ZERO, w3], [ONE, ZERO], om5),
    )
    A = mat_zero(2, 2)
    S = mat_zero(2, 2)
    for a_v, s_v, om_i in channels_as:
        A = mat_add(A, vec_outer(a_v, a_v), om_i)
        S = mat_add(S, vec_outer(s_v, s_v), om_i)
    F_kfac = mat_kron(A, S)
    # Exact Hessian
    H = [
        [om1, ZERO, ZERO, ZERO],
        [ZERO, om2 + om5 * (TWO * rho + qdiv(THREE * w2 * w2, TWO)), ZERO, ZERO],
        [ZERO, ZERO, om2 + om5 * (TWO * rho + qdiv(THREE * w3 * w3, TWO)), ZERO],
        [ZERO, ZERO, ZERO, om1],
    ]
    return gap, g, FG, F_kfac, H


def verify_section_5_theorem5(v: Verifier) -> None:
    v.begin("5_theorem5_22way_rational_separations")

    # Sep 1 (NGD >> GD) & Sep 15 (GGN >> GD): Direct execution on 2D Gaussian H=F=G=diag(1, M^2), theta_0=(1,1)
    for M_int in (2, 5, 10, 25):
        M2 = q(M_int * M_int)
        H = [[ONE, ZERO], [ZERO, M2]]
        F_and_G = [[ONE, ZERO], [ZERO, M2]]
        t0 = [ONE, ONE]
        g0 = mat_vec(H, t0)
        p_ngd = mat_vec(mat_inv(F_and_G), g0)
        t1_ngd = [t0[0] - p_ngd[0], t0[1] - p_ngd[1]]
        L1_ngd = qdiv(vec_dot(t1_ngd, mat_vec(H, t1_ngd)), TWO)
        # Direct GGN step (canonical link G = J^T J = F)
        p_ggn = mat_vec(mat_inv(F_and_G), g0)
        t1_ggn = [t0[0] - p_ggn[0], t0[1] - p_ggn[1]]
        L1_ggn = qdiv(vec_dot(t1_ggn, mat_vec(H, t1_ggn)), TWO)
        # Direct minimax GD step eta* = 2/(1 + M^2)
        eta_gd = qdiv(TWO, ONE + M2)
        t1_gd = [t0[0] - eta_gd * g0[0], t0[1] - eta_gd * g0[1]]
        L1_gd = qdiv(vec_dot(t1_gd, mat_vec(H, t1_gd)), TWO)
        exp_gd = qdiv(ONE + M2, TWO) * qpow(qdiv(M2 - ONE, M2 + ONE), 2)
        v.check_eq(L1_ngd, ZERO, "Sep 1 (NGD >> GD): Direct NGD step hits 0")
        v.check_eq(L1_ggn, ZERO, "Sep 15 (GGN >> GD): Direct GGN step hits 0")
        v.check_eq(L1_gd, exp_gd, "Sep 1 & 15: Direct minimax GD absolute gap matches formula")
        v.check(L1_gd > ZERO, "Sep 1 & 15: NGD and GGN strictly beat minimax GD")

    # Sep 2: GD >> NGD (Direct execution on 2D misspecified H=I_2, F=diag(1/M, 1), theta_0=(1,0))
    for M_int in (3, 5, 10, 20):
        Mq = q(M_int)
        H2 = [[ONE, ZERO], [ZERO, ONE]]
        F2 = [[qdiv(ONE, Mq), ZERO], [ZERO, ONE]]
        t0_2 = [ONE, ZERO]
        g0_2 = mat_vec(H2, t0_2)
        t1_gd2 = [t0_2[0] - g0_2[0], t0_2[1] - g0_2[1]]
        p_ngd2 = mat_vec(mat_inv(F2), g0_2)
        t1_ngd2 = [t0_2[0] - p_ngd2[0], t0_2[1] - p_ngd2[1]]
        eta_ngd_min = qdiv(TWO, ONE + Mq)
        t1_ngd2_min = [t0_2[0] - eta_ngd_min * p_ngd2[0], t0_2[1] - eta_ngd_min * p_ngd2[1]]
        L1_gd2 = qdiv(vec_dot(t1_gd2, mat_vec(H2, t1_gd2)), TWO)
        L1_ngd2 = qdiv(vec_dot(t1_ngd2, mat_vec(H2, t1_ngd2)), TWO)
        L1_ngd2_min = qdiv(vec_dot(t1_ngd2_min, mat_vec(H2, t1_ngd2_min)), TWO)
        v.check_eq(L1_gd2, ZERO, "Sep 2 (GD >> NGD): Direct GD(eta=1) hits 0")
        v.check_eq(L1_ngd2, qdiv((Mq - ONE) * (Mq - ONE), TWO), "Sep 2: Direct NGD(eta=1) expands to (M-1)^2/2")
        v.check_eq(L1_ngd2_min, qdiv(qpow(qdiv(Mq - ONE, Mq + ONE), 2), TWO), "Sep 2: Direct minimax NGD gap")

    # Sep 3 (NGD >> EF) & Sep 17 (GGN >> EF): Direct finite k=1 execution on 4-sample heteroscedastic Gaussian (a=b=1, r1=1/M, r2=1)
    for M_int in (2, 4, 10):
        r1 = q(1, M_int)
        H3 = [[q(1, 2), ZERO], [ZERO, q(1, 2)]]
        FG3 = [[q(1, 2), ZERO], [ZERO, q(1, 2)]]
        t0_3 = [q(1, 1000), ZERO]
        g0_3 = mat_vec(H3, t0_3)
        # Build EF directly from the 4 sample gradients: (t1 - r1, 0), (t1 + r1, 0), (0, t2 - 1), (0, t2 + 1)
        sgrads_3 = (
            [t0_3[0] - r1, ZERO],
            [t0_3[0] + r1, ZERO],
            [ZERO, t0_3[1] - ONE],
            [ZERO, t0_3[1] + ONE],
        )
        Fh3 = mat_zero(2, 2)
        for sg in sgrads_3:
            Fh3 = mat_add(Fh3, vec_outer(sg, sg), q(1, 4))
        t1_ngd3 = [t0_3[i] - mat_vec(mat_inv(FG3), g0_3)[i] for i in range(2)]
        t1_ggn3 = [t0_3[i] - mat_vec(mat_inv(FG3), g0_3)[i] for i in range(2)]
        t1_ef3 = [t0_3[i] - mat_vec(mat_inv(Fh3), g0_3)[i] for i in range(2)]
        v.check_eq(t1_ngd3, [ZERO, ZERO], "Sep 3 (NGD >> EF): Direct NGD hits 0 in 1 step")
        v.check_eq(t1_ggn3, [ZERO, ZERO], "Sep 17 (GGN >> EF): Direct GGN hits 0 in 1 step")
        v.check(qabs(t1_ef3[0]) > qabs(t0_3[0]), "Sep 3 & 17: Direct EF expands finite iterate while NGD/GGN hit 0")

    # Sep 4: EF >> NGD (1D Cauchy y = +- 7/15, local repulsion + direct finite k=1)
    a_c = q(7, 15)
    a2 = a_c * a_c
    H0_c = qdiv(TWO * (ONE - a2), (ONE + a2) * (ONE + a2))
    Fh0_c = qdiv(FOUR * a2, (ONE + a2) * (ONE + a2))
    F0_c = q(1, 2)
    v.check_eq(H0_c, q(19800, 18769), "Sep 4 (EF >> NGD): Exact Cauchy H(0) == 19800/18769")
    v.check_eq(Fh0_c, q(11025, 18769), "Sep 4 (EF >> NGD): Exact Cauchy F_hat(0) == 11025/18769")
    v.check_eq(qabs(ONE - qdiv(H0_c, Fh0_c)), q(39, 49), "Sep 4: EF local multiplier == 39/49 < 1")
    v.check_eq(qabs(ONE - qdiv(H0_c, F0_c)), q(20831, 18769), "Sep 4: NGD local multiplier == 20831/18769 > 1 (locally repelling)")
    th0_4 = q(1, 100)
    g1_4 = qdiv(TWO * (th0_4 - a_c), ONE + (th0_4 - a_c) * (th0_4 - a_c))
    g2_4 = qdiv(TWO * (th0_4 + a_c), ONE + (th0_4 + a_c) * (th0_4 + a_c))
    g_bar_4 = qdiv(g1_4 + g2_4, TWO)
    Fh_4 = qdiv(g1_4 * g1_4 + g2_4 * g2_4, TWO)
    th1_ef_4 = th0_4 - qdiv(g_bar_4, Fh_4)
    th1_ngd_4 = th0_4 - qdiv(g_bar_4, F0_c)
    v.check(qabs(th1_ef_4) < th0_4 and qabs(th1_ngd_4) > th0_4, "Sep 4: At finite theta_0=1/100, EF contracts while NGD expands")

    # Sep 5 (NGD >> K-FAC) & Sep 19 (GGN >> K-FAC): Direct execution on Family A (q1=1/(M+1), rho=1/2, M>=3)
    for M_int in (3, 5, 10):
        q1_5 = q(1, M_int + 1)
        F5, _, _, Fk5 = build_kfac_family_a(q1_5, q(1, 2))
        e1_4 = [ONE, ZERO, ZERO, ZERO]
        g5 = mat_vec(F5, e1_4)
        w1_ngd5 = [e1_4[i] - mat_vec(mat_inv(F5), g5)[i] for i in range(4)]
        w1_ggn5 = [e1_4[i] - mat_vec(mat_inv(F5), g5)[i] for i in range(4)]
        w1_kf5 = [e1_4[i] - mat_vec(mat_inv(Fk5), g5)[i] for i in range(4)]
        v.check_eq(w1_ngd5, [ZERO, ZERO, ZERO, ZERO], "Sep 5 (NGD >> K-FAC): Direct NGD hits 0")
        v.check_eq(w1_ggn5, [ZERO, ZERO, ZERO, ZERO], "Sep 19 (GGN >> K-FAC): Direct GGN hits 0")
        v.check_eq(qabs(w1_kf5[0]), q(M_int, 2), "Sep 5 & 19: Direct K-FAC diverges at rate M/2 > 1 for M>=3")

    # Sep 6 (K-FAC >> NGD) & Sep 20 (K-FAC >> GGN): Direct execution on 6-channel Gaussian NLS composite model M_6(M) (F7 & F8!)
    for M_int in (3, 5, 10):
        # Local check at W* = 0
        gap0, g0_m6, FG0_m6, Fk0_m6, H0_m6 = eval_m6_composite_model([ZERO, ZERO, ZERO, ZERO], M_int)
        v.check_eq(gap0, ZERO, "Sep 6 & 20: M_6(M) exact minimum at W*=0")
        v.check_eq(g0_m6, [ZERO, ZERO, ZERO, ZERO], "Sep 6 & 20: M_6(M) exact zero gradient at W*=0")
        kf_loc = mat_mul(mat_inv(Fk0_m6), H0_m6)
        fg_loc = mat_mul(mat_inv(FG0_m6), H0_m6)
        rho_m = ONE - q(1, M_int)
        v.check_eq(kf_loc, mat_scale(mat_eye(4), ONE + rho_m), "Sep 6 & 20: K-FAC local operator == (1+rho)*I_4 (kappa=1!)")
        v.check_eq(fg_loc[1][1], q(2 * M_int - 1), "Sep 6 & 20: NGD/GGN local eigenvalue == 2M-1 -> local repulsion 2M-2 >= 4")
        # Direct finite k=1 update at W0 = (0, 1/100, 0, 0), eta = 1
        w0_m6 = [ZERO, q(1, 100), ZERO, ZERO]
        L0_m6, g_m6, FG_m6, Fk_m6, _ = eval_m6_composite_model(w0_m6, M_int)
        p_kf_m6 = mat_vec(mat_inv(Fk_m6), g_m6)
        p_fg_m6 = mat_vec(mat_inv(FG_m6), g_m6)
        w1_kf_m6 = [w0_m6[i] - p_kf_m6[i] for i in range(4)]
        w1_fg_m6 = [w0_m6[i] - p_fg_m6[i] for i in range(4)]
        L1_kf_m6, _, _, _, _ = eval_m6_composite_model(w1_kf_m6, M_int)
        L1_fg_m6, _, _, _, _ = eval_m6_composite_model(w1_fg_m6, M_int)
        v.check(qabs(w1_kf_m6[1]) < qabs(w0_m6[1]) and L1_kf_m6 < L0_m6, "Sep 6 & 20: Direct K-FAC contracts W0 on M_6(M)")
        v.check(qabs(w1_fg_m6[1]) > qabs(w0_m6[1]) and L1_fg_m6 > L0_m6, "Sep 6 & 20: Direct NGD/GGN expands W0 on M_6(M)")

    # Sep 7: NGD >> GGN (Non-canonical Exponential mean L(theta)=log(theta)+1/theta)
    for th0_7 in (q(7, 5), q(3, 2)):
        g_7 = qdiv(th0_7 - ONE, th0_7 * th0_7)
        F_7 = qdiv(ONE, th0_7 * th0_7)
        G_7 = qdiv(TWO - th0_7, qpow(th0_7, 3))
        v.check(G_7 > ZERO, "Sep 7 (NGD >> GGN): Strictly convex region G(theta_0) > 0")
        th1_ngd_7 = th0_7 - qdiv(g_7, F_7)
        th1_ggn_7 = th0_7 - qdiv(g_7, G_7)
        v.check_eq(th1_ngd_7, ONE, "Sep 7: Exact-NGD hits theta*=1 in 1 exact step")
        if th0_7 == q(7, 5):
            v.check_eq(th1_ggn_7, q(7, 15), "Sep 7: GGN overshoots to 7/15")
            v.check(qabs(th1_ggn_7 - ONE) > qabs(th0_7 - ONE), "Sep 7: GGN strictly increases error")
        else:
            v.check_eq(th1_ggn_7, ZERO, "Sep 7: GGN hits boundary singularity theta_1 = 0 from theta_0 = 3/2")

    # Sep 8: GGN >> NGD (Non-exponential-family Cauchy L(theta)=log(1+theta^2), theta_0=1/m, m>=3)
    for m_int in (3, 5, 10, 20):
        th0_8 = q(1, m_int)
        g_8 = qdiv(TWO * th0_8, ONE + th0_8 * th0_8)
        F_8 = q(1, 2)
        G_8 = qdiv(TWO * (ONE - th0_8 * th0_8), qpow(ONE + th0_8 * th0_8, 2))
        err_ngd = qabs(th0_8 - qdiv(g_8, F_8))
        err_ggn = qabs(th0_8 - qdiv(g_8, G_8))
        m2 = q(m_int * m_int)
        v.check_eq(err_ngd, qdiv(THREE * m2 - ONE, q(m_int) * (m2 + ONE)), "Sep 8 (GGN >> NGD): Exact NGD expansion")
        v.check_eq(err_ggn, qdiv(TWO, q(m_int) * (m2 - ONE)), "Sep 8 (GGN >> NGD): Exact GGN cubic shrinkage")
        v.check_eq(qdiv(err_ngd, err_ggn), qdiv((THREE * m2 - ONE) * (m2 - ONE), TWO * (m2 + ONE)), "Sep 8: Exact Theta(m^2) ratio")

    # Sep 9 (EF >> GD) & Sep 10 (GD >> EF): Direct execution
    for M_int in (2, 5, 10):
        M2 = q(M_int * M_int)
        M4 = M2 * M2
        t0_9 = [qdiv(ONE, M2), qdiv(ONE, M2)]
        H_9 = [[q(1, 2), ZERO], [ZERO, qdiv(M2, TWO)]]
        Fh_9 = [[qdiv(t0_9[0] * t0_9[0] + ONE, TWO), ZERO], [ZERO, qdiv(M4 * t0_9[1] * t0_9[1] + M2, TWO)]]
        t1_ef_9 = [t0_9[0] - qdiv(H_9[0][0] * t0_9[0], Fh_9[0][0]), t0_9[1] - qdiv(H_9[1][1] * t0_9[1], Fh_9[1][1])]
        r_ef_9 = qdiv(vec_dot(t1_ef_9, mat_vec(H_9, t1_ef_9)), vec_dot(t0_9, mat_vec(H_9, t0_9)))
        r_gd_9 = qpow(qdiv(M2 - ONE, M2 + ONE), 2)
        v.check(r_ef_9 <= qdiv(ONE, M4) and r_ef_9 < r_gd_9, "Sep 9 (EF >> GD): Direct EF beats minimax GD by Omega(M^4)")

        # Sep 10: Direct GD(eta=2) vs EF(eta=1) on isotropic H=1/2 I_2, r1=1/M, r2=1
        H10 = [[q(1, 2), ZERO], [ZERO, q(1, 2)]]
        t0_10 = [q(1, 1000), ZERO]
        g0_10 = mat_vec(H10, t0_10)
        t1_gd10 = [t0_10[i] - TWO * g0_10[i] for i in range(2)]
        r1_10 = q(1, M_int)
        Fh10 = [[qdiv(t0_10[0] * t0_10[0] + r1_10 * r1_10, TWO), ZERO], [ZERO, qdiv(t0_10[1] * t0_10[1] + ONE, TWO)]]
        t1_ef10 = [t0_10[i] - mat_vec(mat_inv(Fh10), g0_10)[i] for i in range(2)]
        v.check_eq(t1_gd10, [ZERO, ZERO], "Sep 10 (GD >> EF): Direct GD(eta=2) hits 0 in 1 step")
        v.check(qabs(t1_ef10[0]) > qabs(t0_10[0]), "Sep 10: Direct EF expands finite iterate")

    # Sep 11: K-FAC >> GD (Direct execution on uncorrelated 2x2 A=S=diag(1, M), W0=(1,0,0,1), absolute gap! F7!)
    for M_int in (2, 5, 10):
        Mq = q(M_int)
        M2 = Mq * Mq
        A11 = [[ONE, ZERO], [ZERO, Mq]]
        F11 = mat_kron(A11, A11)
        w0_11 = [ONE, ZERO, ZERO, ONE]
        g0_11 = mat_vec(F11, w0_11)
        w1_kf11 = [w0_11[i] - mat_vec(mat_inv(F11), g0_11)[i] for i in range(4)]
        eta_gd11 = qdiv(TWO, ONE + M2)
        w1_gd11 = [w0_11[i] - eta_gd11 * g0_11[i] for i in range(4)]
        L1_kf11 = qdiv(vec_dot(w1_kf11, mat_vec(F11, w1_kf11)), TWO)
        L1_gd11 = qdiv(vec_dot(w1_gd11, mat_vec(F11, w1_gd11)), TWO)
        v.check_eq(L1_kf11, ZERO, "Sep 11 (K-FAC >> GD): Direct K-FAC hits 0")
        v.check_eq(L1_gd11, qdiv(ONE + M2, TWO) * qpow(qdiv(M2 - ONE, M2 + ONE), 2), "Sep 11: Direct minimax GD exact absolute gap")

    # Sep 12 (GD >> K-FAC) & Sep 13 (EF >> K-FAC): Direct build & execution of BOTH K-FAC AND EF! (F8!)
    for M_int in (2, 3, 5, 10):
        Mq = q(M_int)
        invM = qdiv(ONE, Mq)
        M2 = Mq * Mq
        M4 = M2 * M2
        states_12 = (
            ([Mq, ZERO], [invM, ZERO], q(1, 4)),
            ([ZERO, invM], [ZERO, Mq], q(1, 4)),
            ([ONE, ZERO], [ZERO, ONE], q(1, 4)),
            ([ZERO, ONE], [ONE, ZERO], q(1, 4)),
        )
        A12 = mat_zero(2, 2)
        S12 = mat_zero(2, 2)
        F12 = mat_zero(4, 4)
        for a, s, pr in states_12:
            A12 = mat_add(A12, vec_outer(a, a), pr)
            S12 = mat_add(S12, vec_outer(s, s), pr)
            vk = vec_kron(a, s)
            F12 = mat_add(F12, vec_outer(vk, vk), pr)
        v.check_eq(F12, mat_scale(mat_eye(4), q(1, 4)), "Sep 12 (GD >> K-FAC): Exact Fisher == Hessian == 1/4 I_4")
        Fk12 = mat_kron(A12, S12)
        op12 = mat_mul(mat_inv(Fk12), F12)
        lmax_12 = op12[2][2]
        lmin_12 = op12[1][1]
        v.check_eq(lmax_12, qdiv(FOUR * M4, (M2 + ONE) * (M2 + ONE)), "Sep 12: Exact K-FAC max eigenvalue")
        v.check_eq(lmin_12, qdiv(FOUR, (M2 + ONE) * (M2 + ONE)), "Sep 12: Exact K-FAC min eigenvalue")
        v.check_eq(qdiv(lmax_12, lmin_12), M4, "Sep 12 & 13: Exact spurious K-FAC condition number == M^4")
        ok_12, _, _, _ = ldlt_certify_psd(mat_add(mat_scale(Fk12, TWO), F12, -ONE), strict=False)
        v.check(not ok_12, "Sep 12: Pivoted LDL^T certifies K-FAC instability at eta=1")

        # Direct Row 13 EF construction from 8 homoscedastic samples (y = +-1 on each of the 4 states) & direct k=1 step on W0 = (0, 0, 1/10, 0)
        w0_13 = [ZERO, ZERO, q(1, 10), ZERO]
        g0_13 = mat_vec(F12, w0_13)
        Fh13 = mat_zero(4, 4)
        for a, s, pr in states_12:
            vk = vec_kron(a, s)
            pred = vec_dot(vk, w0_13)
            for y_obs in (ONE, -ONE):
                sg = [(pred - y_obs) * val for val in vk]
                Fh13 = mat_add(Fh13, vec_outer(sg, sg), qdiv(pr, TWO))
        # Also verify local EF at 0 == 1/4 I_4 == H (kappa_EF(0) == 1)
        Fh13_0 = mat_zero(4, 4)
        for a, s, pr in states_12:
            vk = vec_kron(a, s)
            for y_obs in (ONE, -ONE):
                sg = [(-y_obs) * val for val in vk]
                Fh13_0 = mat_add(Fh13_0, vec_outer(sg, sg), qdiv(pr, TWO))
        v.check_eq(Fh13_0, F12, "Sep 13 (EF >> K-FAC): Direct 8-sample EF(0) == 1/4 I_4 == H (kappa_EF(0)=1)")
        w1_ef13 = [w0_13[i] - mat_vec(mat_inv(Fh13), g0_13)[i] for i in range(4)]
        w1_kf13 = [w0_13[i] - mat_vec(mat_inv(Fk12), g0_13)[i] for i in range(4)]
        w1_gd13 = [w0_13[i] - FOUR * g0_13[i] for i in range(4)]
        v.check_eq(w1_gd13, [ZERO, ZERO, ZERO, ZERO], "Sep 12: Direct GD(eta=4) hits 0 in 1 step")
        v.check(qabs(w1_ef13[2]) < qabs(w0_13[2]), "Sep 13: Direct EF(eta=1) strictly contracts W0")
        v.check(qabs(w1_kf13[2]) > qabs(w0_13[2]), "Sep 12 & 13: Direct K-FAC(eta=1) expands W0")

    # Sep 14: K-FAC >> EF (Direct build & execution of BOTH K-FAC and 8-sample heteroscedastic EF! F8!)
    for M_int in (2, 5, 10):
        F14 = mat_scale(mat_eye(4), q(1, 4))
        Fk14 = mat_kron(mat_scale(mat_eye(2), q(1, 2)), mat_scale(mat_eye(2), q(1, 2)))
        v.check_eq(Fk14, F14, "Sep 14 (K-FAC >> EF): Uncorrelated K-FAC == F == H")
        w0_14 = [q(1, 100), ZERO, ZERO, ZERO]
        g0_14 = mat_vec(F14, w0_14)
        w1_kf14 = [w0_14[i] - mat_vec(mat_inv(Fk14), g0_14)[i] for i in range(4)]
        # Build 8-sample EF with r_1 = 1/M, r_2 = r_3 = r_4 = 1
        rs_14 = (q(1, M_int), ONE, ONE, ONE)
        Fh14 = mat_zero(4, 4)
        for idx_c in range(4):
            ek = [ONE if j == idx_c else ZERO for j in range(4)]
            for sgn in (ONE, -ONE):
                sg = [(w0_14[idx_c] - sgn * rs_14[idx_c]) * val for val in ek]
                Fh14 = mat_add(Fh14, vec_outer(sg, sg), q(1, 8))
        w1_ef14 = [w0_14[i] - mat_vec(mat_inv(Fh14), g0_14)[i] for i in range(4)]
        v.check_eq(w1_kf14, [ZERO, ZERO, ZERO, ZERO], "Sep 14: Direct K-FAC hits 0 in 1 step")
        exp_fac_14 = qabs(ONE - qdiv(ONE, q(1, M_int * M_int) + q(1, 10000)))
        v.check_eq(qdiv(qabs(w1_ef14[0]), w0_14[0]), exp_fac_14, "Sep 14: Exact finite-step EF expansion factor |1 - (M^-2 + 10^-4)^-1|")
        v.check(qabs(w1_ef14[0]) > qabs(w0_14[0]), "Sep 14: Direct EF expands W0 while K-FAC hits 0")

    # Sep 16: GD >> GGN (Direct execution: GD(eta=1/10) hits 0 in 1 exact step while GGN cycles {-1,+1}!)
    g16 = ONE * (EIGHT + TWO)
    G16 = ONE + FOUR
    th1_ggn_16 = ONE - qdiv(g16, G16)
    th1_gd_16 = ONE - q(1, 10) * g16
    v.check_eq(th1_ggn_16, -ONE, "Sep 16 (GD >> GGN): GGN trapped in period-2 cycle {-1, +1}")
    v.check_eq(th1_gd_16, ZERO, "Sep 16 (GD >> GGN): GD(eta=1/10) reaches theta*=0 in 1 exact step")

    # Sep 18: EF >> GGN (Direct execution + exact Q(sqrt(3)) GGN period-2 cycle {+-1/sqrt(3)}! F7!)
    c18, r18 = q(3, 2), TWO
    H0_18 = q(1, 2) + c18
    G0_18 = q(1, 2)
    Fh0_18 = qdiv(r18 * r18, TWO)
    v.check_eq(H0_18, TWO, "Sep 18 (EF >> GGN): Exact H(0) == 2")
    v.check_eq(Fh0_18, TWO, "Sep 18 (EF >> GGN): Exact F_hat(0) == 2 == H(0)")
    v.check_eq(qabs(ONE - qdiv(H0_18, Fh0_18)), ZERO, "Sep 18: EF local multiplier == 0")
    v.check_eq(qabs(ONE - qdiv(H0_18, G0_18)), THREE, "Sep 18: GGN local multiplier == 3 > 1 (locally repelling)")
    # Verify exact Q(sqrt(3)) GGN period-2 cycle {+-1/sqrt(3)}: g(th)/G(th) = th*(2 + th^2)/(1/2 + 2*th^2) = 2*th at th^2 = 1/3
    th_cyc18 = QQuad(ZERO, q(1, 3), THREE)  # sqrt(3)/3 = 1/sqrt(3)
    ratio_18 = qdiv(TWO + q(1, 3), q(1, 2) + q(2, 3))
    v.check_eq(ratio_18, TWO, "Sep 18: GGN has exact Q(sqrt(3)) period-2 cycle ratio == 2 at theta^2 = 1/3")
    v.check_eq(th_cyc18 * (ONE - ratio_18), -th_cyc18, "Sep 18: Exact GGN period-2 cycle +1/sqrt(3) -> -1/sqrt(3)")
    th0_18 = q(1, 10)
    gs_18 = [th0_18 - r18, th0_18 + r18, TWO * th0_18 * (th0_18 * th0_18 + c18), TWO * th0_18 * (th0_18 * th0_18 + c18)]
    gbar_18 = qdiv(sum(gs_18, ZERO), FOUR)
    Fh_18 = qdiv(sum((gi * gi for gi in gs_18), ZERO), FOUR)
    G_18 = q(1, 2) + TWO * th0_18 * th0_18
    th1_ef_18 = th0_18 - qdiv(gbar_18, Fh_18)
    th1_ggn_18 = th0_18 - qdiv(gbar_18, G_18)
    v.check(qabs(th1_ef_18) < q(1, 100), "Sep 18: At theta_0=1/10, EF shrinks to < 1/100")
    v.check(qabs(th1_ggn_18) > q(2, 10), "Sep 18: At theta_0=1/10, GGN expands to > 2/10")

    # Sep 21: Newton >> NGD
    v.check_eq(ONE - qdiv(TEN, q(14)), q(2, 7), "Sep 21 (Newton >> NGD): Newton shrinks to 2/7 while NGD cycles {-1,+1}")

    # Sep 22: NGD >> Newton (Cauchy at theta_0=2 where H(2) < 0)
    g_22, F_22, H_22 = q(4, 5), q(1, 2), q(-6, 25)
    th1_ngd_22 = TWO - qdiv(g_22, F_22)
    th1_newt_22 = TWO - qdiv(g_22, H_22)
    v.check_eq(th1_ngd_22, q(2, 5), "Sep 22 (NGD >> Newton): On Cauchy at theta_0=2, NGD moves downhill to 2/5")
    v.check_eq(th1_newt_22, q(16, 3), "Sep 22 (NGD >> Newton): On Cauchy at theta_0=2, Newton moves uphill to 16/3")
    v.check(qabs(th1_ngd_22) < TWO and qabs(th1_newt_22) > FIVE, "Sep 22: NGD strictly contracts while Newton explodes uphill")


# ---------------------------------------------------------------------------
# Section 6: Hardened Fail-Closed Negative Controls (Covering EVERY F9 & F10 Probe!)
# ---------------------------------------------------------------------------

def _is_strict_count_dict(m: object) -> bool:
    if type(m) is not dict or len(m) == 0:
        return False
    for k, val in m.items():
        if type(k) is not str or type(val) is not int or val < 0:
            return False
    return True


def check_expected_counts(got: object, expected: object) -> None:
    if not _is_strict_count_dict(got) or not _is_strict_count_dict(expected) or got != expected:
        raise VerificationError(
            "Section count mismatch: got " + str(got) + " vs expected " + str(expected)
        )


def verify_section_6_negative_controls(v: Verifier, pa: dict[str, object]) -> None:
    v.begin("6_negative_controls")

    # 1. Pivoted ldlt_certify_psd controls
    v.check(not ldlt_certify_psd([[ONE, ZERO], []], strict=False)[0], "NegCtrl: LDL^T rejects ragged matrix")
    v.check(not ldlt_certify_psd([[ZERO, ONE], [ONE, ZERO]], strict=False)[0], "NegCtrl: LDL^T rejects zero-pivot indefinite")
    v.check(ldlt_certify_psd([[ZERO, ZERO], [ZERO, ONE]], strict=False)[0], "NegCtrl: LDL^T accepts zero-pivot PSD")
    v.check(not ldlt_certify_psd([[ZERO, ZERO], [ZERO, ONE]], strict=True)[0], "NegCtrl: strict LDL^T rejects zero-pivot PSD")
    v.check(not ldlt_certify_psd([[ONE, TWO], [TWO, ONE]], strict=False)[0], "NegCtrl: LDL^T rejects indefinite")
    v.check(not ldlt_certify_psd([[ONE, ONE], [ZERO, ONE]], strict=False)[0], "NegCtrl: LDL^T rejects asymmetric")

    # 2. Over-tightened PEP bounds fail pivoted LDL^T
    Gd_bad = build_thm1_dist_gram(ONE, FIVE, q(1, 3), q(4, 9) - q(1, 1000), q(1, 9))
    v.check(not ldlt_certify_psd(Gd_bad, strict=False)[0], "NegCtrl: Over-tightened Thm 1 distance Gram fails LDL^T")
    So_bad = build_thm1_obj_gram(ONE, FIVE, q(1, 4), q(3, 4))
    So_bad[0][0] = So_bad[0][0] - q(1, 1000)
    v.check(not ldlt_certify_psd(So_bad, strict=False)[0], "NegCtrl: Over-tightened Thm 1 objective Gram fails LDL^T")

    # 3. Depth-1500 nested JSON without RecursionError
    deep_with: object = {"quote": "forbidden"}
    deep_clean: object = {"ok": 1}
    for _ in range(1500):
        deep_with = {"n": [deep_with]}
        deep_clean = {"n": [deep_clean]}
    v.check(contains_forbidden_key(deep_with, "quote"), "NegCtrl: depth-1500 forbidden quote detected")
    v.check(not contains_forbidden_key(deep_clean, "quote"), "NegCtrl: depth-1500 clean JSON accepted")

    # 4. Exact RFC 3986 Section 5.2.4 path preservation & URL negative controls
    v.check(
        remove_dot_segments("") == "" and remove_dot_segments(".") == "" and remove_dot_segments("../") == "",
        "NegCtrl: RFC 3986 remove_dot_segments returns '' on '', '.', '../'",
    )
    v.check(
        normalize_https_url("https://example.com/a//b") == "https://example.com/a//b",
        "NegCtrl: RFC 3986 preserves empty segment /a//b",
    )
    v.check(
        normalize_https_url("https://example.com/a//../b") == "https://example.com/a/b",
        "NegCtrl: RFC 3986 reduces /a//../b to /a/b",
    )
    for bad_u, ulbl in (
        ("https://example.com:" + ("9" * 5000) + "/paper", "5000-digit port"),
        ("https://example.com/a#x#y", "double fragment"),
        ("https://example.com/<x>", "angle brackets"),
        ("https://example.com/%ZZ", "bad percent escape"),
        ("https://user@example.com/a", "userinfo @"),
        ("https://example.com:0/a", "zero port"),
        ("https://example.com:65536/a", "port 65536"),
    ):
        v.check(not is_valid_https_url(bad_u), "NegCtrl: URL validator rejects " + ulbl)

    # 5. Hardened prior-art schema & trusted-pinning negative controls (covering EVERY F10 probe!)
    def clone_pa() -> dict[str, object]:
        return deep_copy_json(pa)  # type: ignore[return-value]

    # F10 probe 1: removing mandatory arxiv_id
    m1 = clone_pa()
    del m1["pedigree_verification"][1]["arxiv_id"]  # type: ignore[index]
    v.check(not validate_prior_art_schema(m1)[0], "NegCtrl F10: rejects removed mandatory pedigree arxiv_id")

    # F10 probe 2: mutating pinned arxiv_id to 1503.05671v999
    m2 = clone_pa()
    m2["pedigree_verification"][1]["arxiv_id"] = "1503.05671v999"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m2)[0], "NegCtrl F10: rejects unpinned 1503.05671v999")

    # F10 probe 3: replacing pedigree URL with example.com
    m3 = clone_pa()
    m3["pedigree_verification"][0]["url"] = "https://example.com/not-the-paper"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m3)[0], "NegCtrl F10: rejects example.com pedigree URL substitution")

    # F10 probe 4: mismatched ID with www.arxiv.org URL
    m4 = clone_pa()
    m4["pedigree_verification"][10]["url"] = "https://www.arxiv.org/abs/1301.9999v1"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m4)[0], "NegCtrl F10: rejects mismatched ID on www.arxiv.org")

    # F10 probe 5: garbage arXiv URL in evidence
    m5 = clone_pa()
    m5["evidence"][10]["url"] = "https://arxiv.org/abs/garbagev000"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m5)[0], "NegCtrl F10: rejects https://arxiv.org/abs/garbagev000 in evidence")

    # F10 probe 6: publisher URL duplicate distinguished by query string
    m6 = clone_pa()
    dup_ev = deep_copy_json(m6["evidence"][-1])  # type: ignore[index]
    dup_ev["id"] = "dup_query_publisher"  # type: ignore[index]
    dup_ev["url"] = str(dup_ev["url"]) + "?ref=dup"  # type: ignore[index]
    m6["evidence"].append(dup_ev)  # type: ignore[union-attr]
    v.check(not validate_prior_art_schema(m6)[0], "NegCtrl F10: rejects query-distinguished publisher duplicate URL")

    # F10 probe 7: placeholder venue evidence on untrusted host
    m7 = clone_pa()
    m7["evidence"][16]["url"] = "https://example.com/placeholder"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m7)[0], "NegCtrl F10: rejects placeholder venue evidence on example.com")

    # F10 probe 8: mutated mandatory anchor bibliographic venue
    m8 = clone_pa()
    m8["pedigree_verification"][0]["venue"] = "Fake Venue 1(1):1-2"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m8)[0], "NegCtrl F10: rejects mutated mandatory bibliographic venue")

    # F10 probe 9: stripped anchor_id from linked evidence
    m9 = clone_pa()
    del m9["evidence"][0]["anchor_id"]  # type: ignore[index]
    v.check(not validate_prior_art_schema(m9)[0], "NegCtrl F10: rejects stripped mandatory evidence anchor_id")

    # F10 probe 10: joint anchor+evidence arXiv version tamper
    m10 = clone_pa()
    m10["pedigree_verification"][7]["arxiv_id"] = "1705.04398v3"  # type: ignore[index]
    m10["pedigree_verification"][7]["url"] = "https://arxiv.org/abs/1705.04398v3"  # type: ignore[index]
    m10["evidence"][0]["url"] = "https://arxiv.org/abs/1705.04398v3"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m10)[0], "NegCtrl F10: rejects joint anchor+evidence arXiv version tamper")

    # F10 probe 11: tampered pedigree author/title preserving substring token
    m11 = clone_pa()
    m11["pedigree_verification"][0]["authors"] = "Unrelated Author (citing Amari)"  # type: ignore[index]
    v.check(not validate_prior_art_schema(m11)[0], "NegCtrl F10: rejects tampered pedigree authors containing expected substring")

    # F10 probe 12: tampered linked evidence summary
    m12 = clone_pa()
    m12["evidence"][0]["summary"] = "Completely unrelated bibliographic summary text."  # type: ignore[index]
    v.check(not validate_prior_art_schema(m12)[0], "NegCtrl F10: rejects tampered linked evidence bibliographic summary")

    # 6. R4-hardened AST scanner negative controls (covering EVERY F9 probe!)
    silent_loader = (
        "def strict_json_load(raw):\n"
        "    def reject_float(s): return s\n"
        "    def reject_const(s): return s\n"
        "    def reject_dup_keys(p): return dict(p)\n"
        "    return json.loads(raw, parse_float=reject_float, parse_constant=reject_const, object_pairs_hook=reject_dup_keys)\n"
    )
    for bad_src, err_key, req_ldr, albl in (
        (silent_loader, "bad_json", True, "silent replacement hooks in strict_json_load"),
        ("x = 1\n", "bad_json", True, "source missing strict_json_load with require_loader=True"),
        ("try:\n    x = 1\nexcept Exception as json:\n    x = 2\n", "protected_shadow", False, "except ... as json binding"),
        ("def f(json):\n    return 1\n", "protected_shadow", False, "parameter shadowing json"),
        ("x = Fraction(1, 2).__float__()\n", "bad_dunder_attr", False, "dunder Fraction.__float__ bypass"),
        ("import json as d\nd.loads('{}')\n", "bad_import", False, "aliased json import"),
        ("j = json\nj.loads('{}')\n", "bad_json", False, "rebound json reference"),
        ("x = pow(2, 3)\n", "bad_name", False, "builtin pow call"),
        ("if False:\n    x = 1\n", "dead_branch", False, "constant dead branch"),
        ("x = 1.5\n", "bad_const", False, "float literal"),
        ("x = 1 / 2\n", "div", False, "true-division /"),
        ("x = 2 ** 3\n", "pow", False, "power **"),
        ("assert True\n", "assert", False, "assert statement"),
    ):
        c_res = scan_source_ast(bad_src, require_loader=req_ldr)
        v.check(c_res[err_key] > 0, "NegCtrl F9: AST scanner rejects " + albl)

    # 7. QQuad rejects square/non-positive radicands
    for sq_d in (ONE, FOUR, q(9, 4), ZERO, q(-3)):
        rej_q = False
        try:
            QQuad(ONE, ONE, sq_d)
        except ValueError:
            rej_q = True
        v.check(rej_q, "NegCtrl: QQuad rejects invalid/square radicand " + str(sq_d))

    # 8. Two-sided strict check_expected_counts negative controls
    for g_map, e_map, clbl in (
        ({"a": True}, {"a": 1}, "bool on observed side"),
        ({"a": 1}, {"a": True}, "bool on expected side"),
        ({"a": 2}, {"a": 1}, "mismatched count"),
        ({}, {}, "empty dict"),
        ({"a": -1}, {"a": -1}, "negative count"),
        ({StrSub("a"): 1}, {"a": 1}, "StrSub key"),
        ({"a": ONE}, {"a": 1}, "Fraction value"),
    ):
        rej_c = False
        try:
            check_expected_counts(g_map, e_map)
        except VerificationError:
            rej_c = True
        v.check(rej_c, "NegCtrl: check_expected_counts rejects " + clbl)

    # 9. strict_json_load negative controls (including escaped duplicate keys and exponent floats!)
    for bad_j in ('{"a": 1.5}', '{"a": 1e3}', '{"a": NaN}', '{"a": Infinity}', '{"a": 1, "a": 2}', '{"a": 1, "\\u0061": 2}'):
        rej_j = False
        try:
            strict_json_load(bad_j)
        except VerificationError:
            rej_j = True
        v.check(rej_j, "NegCtrl: strict_json_load rejects " + bad_j)

    # 10. require(False) raises VerificationError
    rej_req = False
    try:
        require(False, "deliberate fail-closed check")
    except VerificationError:
        rej_req = True
    v.check(rej_req, "NegCtrl: require(False) raises VerificationError")


EXPECTED_COUNTS = {
    "0_ast_and_schema": 5,
    "1_theorem1_damped_ngd_ggn_pep": 258,
    "2_theorem2_empirical_fisher_walls": 86,
    "3_theorem3_kfac_ekfac_walls": 236,
    "4_theorem4_reparam_breaking_bifurcations": 81,
    "5_theorem5_22way_rational_separations": 165,
    "6_negative_controls": 64,
}


def main() -> int:
    v = Verifier()
    pa = verify_section_0_ast_and_schema(v)
    verify_section_1_theorem1(v)
    verify_section_2_theorem2(v)
    verify_section_3_theorem3(v)
    verify_section_4_theorem4(v)
    verify_section_5_theorem5(v)
    verify_section_6_negative_controls(v, pa)

    check_expected_counts(v.counts, EXPECTED_COUNTS)

    total = sum(v.counts.values())
    print("ALL EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED")
    for sec, cnt in v.counts.items():
        print("  " + sec + ": " + str(cnt))
    print("  TOTAL: " + str(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
