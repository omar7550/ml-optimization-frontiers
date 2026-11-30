#!/usr/bin/env python3
"""Standalone Exact Zero-Float Verifier for Six Pure-Dyadic Z[1/2] Characteristic-0 FMM Schemes.

Uses ONLY Python standard library integers and fractions.Fraction (AST-verified zero floats).
For every scheme JSON in schemes/:
  1. Verifies exact term count and confirms every term is nonzero in U, V, and W.
  2. Computes exact denominator LCMs (lcm_U, lcm_V, lcm_W) and asserts every denominator is
     a pure power of 2 (ring Z[1/2], zero odd prime denominators).
  3. Performs exact arbitrary-precision Python integer full-tensor contraction across ALL
     (m*k) * (k*n) * (m*n) entries of the matrix multiplication tensor T_<m,k,n>.
  4. Executes 8 deterministic exact integer matrix-product trials verifying exact equality
     with A @ B across all 8 * m * n output entries.
"""
from __future__ import annotations

import ast
import json
import pathlib
import random
from fractions import Fraction


EXPECTED = {
    "11x12x15_r1222.json": ((11, 15, 12), 1222, (2, 16, 16)),
    "11x13x16_r1434.json": ((11, 13, 16), 1434, (8, 1, 1)),
    "9x11x15_r941.json": ((9, 11, 15), 941, (4, 4, 64)),
    "9x11x16_r981.json": ((9, 11, 16), 981, (2, 8, 8)),
    "11x11x16_r1222.json": ((11, 11, 16), 1222, (2, 1, 8)),
    "12x12x14_r1231.json": ((12, 14, 12), 1231, (2, 16, 16)),
}


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _lcm(a: int, b: int) -> int:
    return (a // _gcd(a, b)) * b


def _is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _ast_zero_float_audit(script_path: pathlib.Path) -> None:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    banned = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(f"Forbidden float/complex literal at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"float", "complex"}:
            raise AssertionError(f"Forbidden {node.func.id}() call at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    raise AssertionError(f"Forbidden import {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in banned:
                raise AssertionError(f"Forbidden from-import {node.module}")


def _unpack_sparse_q(sp_rows: list, length: int) -> list[list[Fraction]]:
    out: list[list[Fraction]] = []
    for row in sp_rows:
        arr = [Fraction(0)] * length
        for idx, val in row:
            arr[int(idx)] = Fraction(val)
        out.append(arr)
    return out


def _scale_exact_int(mat: list[list[Fraction]]) -> tuple[list[list[int]], int]:
    lcm_val = 1
    for row in mat:
        for f in row:
            if f.denominator != 1:
                lcm_val = _lcm(lcm_val, f.denominator)
    scaled = [[int(f * lcm_val) for f in row] for row in mat]
    return scaled, lcm_val


def verify_scheme(path: pathlib.Path, n_trials: int = 8) -> int:
    exp_dims, exp_rank, exp_dens = EXPECTED[path.name]
    data = json.loads(path.read_text(encoding="utf-8"))
    dims = tuple(int(x) for x in data["dims"])
    assert dims == exp_dims, f"{path.name}: dims {dims} != {exp_dims}"
    m, k, n = dims
    mk, kn, mn = m * k, k * n, m * n
    rank = int(data["rank"])
    assert rank == exp_rank, f"{path.name}: rank {rank} != {exp_rank}"

    sc = data["scheme_q"]
    u_frac = _unpack_sparse_q(sc["u_sparse_q"], mk)
    v_frac = _unpack_sparse_q(sc["v_sparse_q"], kn)
    w_frac = _unpack_sparse_q(sc["w_sparse_q"], mn)
    assert len(u_frac) == len(v_frac) == len(w_frac) == rank

    for t in range(rank):
        assert any(x != 0 for x in u_frac[t])
        assert any(x != 0 for x in v_frac[t])
        assert any(x != 0 for x in w_frac[t])

    u_int, lcm_u = _scale_exact_int(u_frac)
    v_int, lcm_v = _scale_exact_int(v_frac)
    w_int, lcm_w = _scale_exact_int(w_frac)
    dens = (lcm_u, lcm_v, lcm_w)
    assert dens == exp_dens, f"{path.name}: denoms {dens} != {exp_dens}"
    assert all(_is_power_of_two(d) for d in dens), f"{path.name}: non-dyadic denoms {dens}"
    scale = lcm_u * lcm_v * lcm_w

    u_nz = [[(a, x) for a, x in enumerate(u_int[t]) if x] for t in range(rank)]
    v_nz = [[(b, y) for b, y in enumerate(v_int[t]) if y] for t in range(rank)]
    w_nz = [[(c, z) for c, z in enumerate(w_int[t]) if z] for t in range(rank)]

    tensor_entries = mk * kn * mn
    mismatches = 0
    for a in range(mk):
        i, p_i = divmod(a, k)
        acc = [[0] * mn for _ in range(kn)]
        for t in range(rank):
            ua = u_int[t][a]
            if not ua:
                continue
            wnz = w_nz[t]
            for b, y in v_nz[t]:
                uay = ua * y
                ra = acc[b]
                for c, z in wnz:
                    ra[c] += uay * z
        for b in range(kn):
            q_i, j = divmod(b, n)
            ra = acc[b]
            for c in range(mn):
                r_out, c_out = divmod(c, n)
                target = scale if (p_i == q_i and r_out == i and c_out == j) else 0
                if ra[c] != target:
                    mismatches += 1
    assert mismatches == 0, f"{path.name}: {mismatches} tensor mismatches"

    rng = random.Random(20261130 + m * 10000 + k * 100 + n)
    for _ in range(n_trials):
        A = [rng.randint(-1000, 1000) for _ in range(mk)]
        B = [rng.randint(-1000, 1000) for _ in range(kn)]
        C_ref = [0] * mn
        for i in range(m):
            ai = i * k
            ci = i * n
            for p_i in range(k):
                a_ip = A[ai + p_i]
                bp = p_i * n
                for j in range(n):
                    C_ref[ci + j] += a_ip * B[bp + j]
        C_scaled = [0] * mn
        for t in range(rank):
            su = 0
            for a, x in u_nz[t]:
                su += x * A[a]
            if su == 0:
                continue
            sv = 0
            for b, y in v_nz[t]:
                sv += y * B[b]
            if sv == 0:
                continue
            prod = su * sv
            for c, z in w_nz[t]:
                C_scaled[c] += prod * z
        for c in range(mn):
            assert C_scaled[c] == C_ref[c] * scale

    print(
        f"[PASS] <{m},{k},{n}> rank={rank} ring=Z[1/2] denoms={dens} "
        f"tensor_entries={tensor_entries:,} mismatches=0 trials={n_trials}/{n_trials}"
    )
    return tensor_entries


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent
    _ast_zero_float_audit(pathlib.Path(__file__).resolve())
    schemes_dir = here / "schemes"
    total_entries = 0
    for fname in EXPECTED:
        total_entries += verify_scheme(schemes_dir / fname)
    assert total_entries == 21681977, f"Unexpected total tensor entries: {total_entries}"
    print(f"ALL 6 PURE-DYADIC Z[1/2] SCHEMES VERIFIED: 0 / {total_entries:,} TENSOR MISMATCHES (ZERO FLOATS).")


if __name__ == "__main__":
    main()
