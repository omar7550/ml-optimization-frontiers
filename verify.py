#!/usr/bin/env python3
"""Zero-float exact rational verification suite for:
Exact Performance Estimation (PEP), Constrained-Face and Lazy-vs-Greedy
Divergence Frontiers, Non-Monotonicity Ceilings, Relative-Smoothness
Contraction Laws, and Two-Sided Separations for Nesterov's Dual Averaging
(DA/RDA) vs. Mirror Descent (MD/EG).

Pure Python 3 standard library ONLY:
  ast, json, os, sys, fractions.Fraction, urllib.parse.urlsplit.
Strictly zero floats, zero complex numbers, zero `assert` statements, zero true
division `/` operators, zero power `**` operators, `-O`-safe, fail-closed via
VerificationError, and enforced by exact per-section EXPECTED_COUNTS.
"""

import ast
import json
import os
import sys
from fractions import Fraction
from urllib.parse import urlsplit


class VerificationError(RuntimeError):
    """Raised when any exact-oracle verification check fails."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)


def q(num, den=1):
    """Construct an exact Fraction from integers (reject bool/float)."""
    if isinstance(num, bool) or isinstance(den, bool):
        raise TypeError("Boolean is not a valid rational component")
    if not isinstance(num, int) or not isinstance(den, int):
        raise TypeError("q() requires integer numerator and denominator")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in q()")
    return Fraction(num, den)


def to_q(val):
    """Strictly coerce int or Fraction to Fraction."""
    if isinstance(val, bool):
        raise TypeError("Boolean is not a valid rational")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError("Expected int or Fraction, got " + type(val).__name__)


def qdiv(a, b):
    """Exact rational division without using the `/` operator."""
    fa = to_q(a)
    fb = to_q(b)
    if fb == ZERO:
        raise ZeroDivisionError("Exact rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def qpow(base, exp):
    """Exact non-negative integer power without using the `**` operator."""
    if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
        raise ValueError("qpow requires a non-negative integer exponent")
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


def qabs(x):
    """Exact rational absolute value."""
    fx = to_q(x)
    return -fx if fx < ZERO else fx


def qmax(a, b):
    """Exact rational maximum of two rationals."""
    fa, fb = to_q(a), to_q(b)
    return fa if fa >= fb else fb


def qfloor(x):
    """Exact integer floor of a rational number."""
    fx = to_q(x)
    return fx.numerator // fx.denominator


def qceil(x):
    """Exact integer ceiling of a rational number."""
    fx = to_q(x)
    return -((-fx.numerator) // fx.denominator)


def soft_thresh(z, tau):
    """Exact rational soft-thresholding operator soft_tau(z)."""
    fz = to_q(z)
    ft = to_q(tau)
    if ft < ZERO:
        raise ValueError("soft_thresh requires tau >= 0")
    if fz > ft:
        return fz - ft
    if fz < -ft:
        return fz + ft
    return ZERO


def ldlt_certificate(mat, strict=False):
    """Exact rational LDL^T factorization over Q for a symmetric matrix.

    Returns (ok, L, D, residual_zero) where:
      - ok is True iff mat is symmetric PSD (strictly PD if strict=True),
      - L is unit lower triangular, D is the diagonal pivot list,
      - residual_zero certifies L * diag(D) * L^T == mat identically over Q.
    """
    n = len(mat)
    if n == 0:
        return False, [], [], False
    A = []
    for row in mat:
        if len(row) != n:
            return False, [], [], False
        A.append([to_q(x) for x in row])
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False, [], [], False

    L = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    D = [ZERO for _ in range(n)]

    for j in range(n):
        acc = ZERO
        for k in range(j):
            acc = acc + L[j][k] * L[j][k] * D[k]
        piv = A[j][j] - acc
        if strict:
            if piv <= ZERO:
                return False, L, D, False
        else:
            if piv < ZERO:
                return False, L, D, False
        D[j] = piv
        if piv == ZERO:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                if A[i][j] - off != ZERO:
                    return False, L, D, False
                L[i][j] = ZERO
        else:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                L[i][j] = qdiv(A[i][j] - off, piv)

    res_ok = True
    for i in range(n):
        for j in range(n):
            s = ZERO
            for k in range(n):
                s = s + L[i][k] * D[k] * L[j][k]
            if s != A[i][j]:
                res_ok = False
    return res_ok, L, D, res_ok


def _ln_unit_bounds(r, terms=18):
    """Exact rational lower/upper bounds on ln(r) for 1 <= r <= 2 (z <= 1/3)."""
    if r == ONE:
        return ZERO, ZERO
    z = qdiv(r - ONE, r + ONE)
    z2 = z * z
    lo = ZERO
    zp = z
    for j in range(terms):
        lo = lo + qdiv(zp, 2 * j + 1)
        zp = zp * z2
    rem = qdiv(zp, (2 * terms + 1) * (ONE - z2))
    return TWO * lo, TWO * (lo + rem)


def ln_bounds(r, terms=18):
    """Exact rational lower and upper bounds on ln(r) for any exact r > 0.

    Uses exact dyadic argument reduction r = 2^k * r' with 1 <= r' < 2 (so
    z = (r' - 1)/(r' + 1) < 1/3, giving geometric error < 9^{-terms}) and
    the exact atanh series:
      ln(r') = 2 * sum_{j=0}^{m-1} z^{2j+1} / (2j+1) + R_m,
      0 < R_m < 2 * z^{2m+1} / ((2m+1) * (1 - z^2)).
    For 0 < r < 1, uses ln(r) = -ln(1/r).
    """
    fr = to_q(r)
    if fr <= ZERO:
        raise ValueError("ln_bounds requires r > 0")
    if fr == ONE:
        return ZERO, ZERO
    if fr < ONE:
        lo, hi = ln_bounds(qdiv(ONE, fr), terms)
        return -hi, -lo
    k = 0
    reduced = fr
    while reduced >= TWO:
        reduced = qdiv(reduced, TWO)
        k = k + 1
    r_lo, r_hi = _ln_unit_bounds(reduced, terms)
    if k == 0:
        return r_lo, r_hi
    ln2_lo, ln2_hi = _ln_unit_bounds(TWO, terms)
    return q(k) * ln2_lo + r_lo, q(k) * ln2_hi + r_hi


def kl_binary_bounds(p, q_prob, terms=18):
    """Exact rational lower and upper bounds on binary KL(p || q_prob)."""
    fp = to_q(p)
    fq = to_q(q_prob)
    if fp <= ZERO or fp >= ONE or fq <= ZERO or fq >= ONE:
        raise ValueError("kl_binary_bounds requires p, q in (0, 1)")
    l1_lo, l1_hi = ln_bounds(qdiv(fp, fq), terms)
    l2_lo, l2_hi = ln_bounds(qdiv(ONE - fp, ONE - fq), terms)
    lo = fp * l1_lo + (ONE - fp) * l2_lo
    hi = fp * l1_hi + (ONE - fp) * l2_hi
    return lo, hi


class Verifier:
    """Fail-closed per-section check counter (never uses `assert`)."""

    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, section):
        if not isinstance(section, str) or not section:
            raise VerificationError("Invalid section name")
        if section in self.counts:
            raise VerificationError("Duplicate section: " + section)
        self.current = section
        self.counts[section] = 0

    def check(self, cond, label):
        if type(cond) is not bool:
            raise VerificationError("Non-bool condition for " + str(label))
        if self.current is None:
            raise VerificationError("Check outside active section: " + str(label))
        if not cond:
            raise VerificationError(
                "VERIFICATION FAILED [" + self.current + "]: " + str(label)
            )
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, a, b, label):
        self.check(bool(a == b), label + " (got " + str(a) + " vs " + str(b) + ")")


EXPECTED_THEOREM_KEYS = (
    "theorem_1_constrained_equivalence_and_two_sided_da_vs_md_separations",
    "theorem_2_bregman_relative_smoothness_symmetry_frontiers_and_bwda",
    "theorem_3_last_iterate_harmonic_laws_and_concave_da_energy_restoration",
    "theorem_4_rda_vs_proxmd_two_sided_support_phase_transitions",
    "theorem_5_entropic_eg_simplex_four_regime_phase_diagram",
)


HEX_DIGITS = "0123456789abcdefABCDEF"
FORBIDDEN_URL_CHARS = set('<>"{}|\\^`[]')


def contains_forbidden_key(obj, target_key):
    """Recursively check whether target_key appears as a dict key at any depth."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == target_key or contains_forbidden_key(v, target_key):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if contains_forbidden_key(item, target_key):
                return True
    return False


def validate_iso_date(val):
    """Strict ASCII Gregorian YYYY-MM-DD validator."""
    if type(val) is not str or len(val) != 10:
        raise VerificationError("Date must be YYYY-MM-DD string: " + repr(val))
    if not val.isascii() or val[4] != "-" or val[7] != "-":
        raise VerificationError("Date format invalid: " + val)
    ys, ms, ds = val[0:4], val[5:7], val[8:10]
    for seg in (ys, ms, ds):
        for ch in seg:
            if ch < "0" or ch > "9":
                raise VerificationError("Date contains non-ASCII digit: " + val)
    y, m, d = int(ys), int(ms), int(ds)
    if y < 1900 or y > 2100 or m < 1 or m > 12:
        raise VerificationError("Date year/month out of range: " + val)
    leap = (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
    days_in_month = (0, 31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    if d < 1 or d > days_in_month[m]:
        raise VerificationError("Invalid Gregorian calendar date: " + val)
    return True


def validate_https_url(url):
    """Strict ASCII RFC-3986 / RFC-1123 HTTPS URL validator (never raises raw ValueError)."""
    if type(url) is not str or not url:
        raise VerificationError("URL must be a non-empty string")
    if not url.isascii():
        raise VerificationError("URL must be pure ASCII: " + repr(url))
    for ch in url:
        oc = ord(ch)
        if oc < 32 or oc == 127 or ch.isspace() or ch in FORBIDDEN_URL_CHARS:
            raise VerificationError("URL contains forbidden/control/whitespace char: " + repr(url))
    # Validate every percent escape is strictly %XX with ASCII hex digits
    idx = 0
    ulen = len(url)
    while idx < ulen:
        if url[idx] == "%":
            if idx + 2 >= ulen or url[idx + 1] not in HEX_DIGITS or url[idx + 2] not in HEX_DIGITS:
                raise VerificationError("URL contains malformed percent-escape: " + url)
            idx = idx + 3
        else:
            idx = idx + 1
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise VerificationError("URL failed urlsplit: " + url + " (" + str(exc) + ")")
    if parts.scheme != "https":
        raise VerificationError("URL scheme must be https: " + url)
    netloc = parts.netloc
    if not netloc or "@" in netloc or "[" in netloc or "]" in netloc:
        raise VerificationError("URL netloc invalid or contains userinfo/brackets: " + url)
    if parts.username is not None or parts.password is not None:
        raise VerificationError("URL must not contain userinfo credentials: " + url)
    if ":" in netloc:
        if netloc.count(":") != 1:
            raise VerificationError("URL netloc has multiple colons: " + url)
        raw_host, port_str = netloc.split(":", 1)
        if not port_str or not all("0" <= ch <= "9" for ch in port_str):
            raise VerificationError("URL port must be non-empty ASCII digits: " + url)
        try:
            port_val = parts.port
        except ValueError as exc:
            raise VerificationError("URL port invalid: " + url + " (" + str(exc) + ")")
        if port_val is None or port_val < 1 or port_val > 65535:
            raise VerificationError("URL port out of range: " + url)
    else:
        raw_host = netloc
    if len(raw_host) < 3 or len(raw_host) > 253:
        raise VerificationError("URL hostname length invalid: " + url)
    host = parts.hostname
    if type(host) is not str or host != raw_host.lower():
        raise VerificationError("URL hostname mismatch: " + url)
    labels = raw_host.split(".")
    if len(labels) < 2:
        raise VerificationError("URL hostname must have at least two labels: " + url)
    for label in labels:
        if len(label) < 1 or len(label) > 63:
            raise VerificationError("URL hostname label length invalid: " + url)
        if label[0] == "-" or label[-1] == "-":
            raise VerificationError("URL hostname label has leading/trailing hyphen: " + url)
        for ch in label:
            is_alnum = ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9")
            if not (is_alnum or ch == "-"):
                raise VerificationError("URL hostname contains non-RFC1123 char: " + url)
    return True


def validate_prior_art_schema(pa):
    """Reusable fail-closed schema validator for step0-prior-art-v2 JSON."""
    if not isinstance(pa, dict):
        raise VerificationError("prior-art payload must be a JSON object")
    if contains_forbidden_key(pa, "quote"):
        raise VerificationError("Forbidden 'quote' field present in prior-art payload")
    if pa.get("schema_version") != "step0-prior-art-v2":
        raise VerificationError("schema_version must be 'step0-prior-art-v2'")
    validate_iso_date(pa.get("sweep_date"))
    if type(pa.get("problem_slug")) is not str or len(pa["problem_slug"].strip()) < 3:
        raise VerificationError("problem_slug must be a non-empty string")
    if type(pa.get("problem_title")) is not str or len(pa["problem_title"].strip()) < 10:
        raise VerificationError("problem_title must be a non-empty string")
    if type(pa.get("exact_match")) is not bool:
        raise VerificationError("exact_match must be a boolean")
    verdict = pa.get("verdict")
    if type(verdict) is not str or verdict not in {"NOT_FOUND", "PARTIAL_OVERLAP", "OVERLAPPED"}:
        raise VerificationError("verdict must be one of NOT_FOUND, PARTIAL_OVERLAP, OVERLAPPED")
    if pa.get("angles_completed") != ["A", "B", "C", "D", "E"]:
        raise VerificationError("angles_completed must be ['A','B','C','D','E']")

    ug = pa.get("unresolved_gaps")
    if not isinstance(ug, list) or len(ug) == 0:
        raise VerificationError("unresolved_gaps must be a non-empty list")
    for item in ug:
        if type(item) is not str or len(item.strip()) < 10:
            raise VerificationError("unresolved_gaps entry must be descriptive string")

    rc = pa.get("recall_caveat")
    if type(rc) is not str or len(rc.strip()) < 20:
        raise VerificationError("recall_caveat must be a non-empty descriptive string")

    ptn = pa.get("per_theorem_novelty")
    if not isinstance(ptn, dict):
        raise VerificationError("per_theorem_novelty must be an object")
    expected_set = set(EXPECTED_THEOREM_KEYS)
    actual_set = set(ptn.keys())
    if actual_set != expected_set:
        raise VerificationError(
            "per_theorem_novelty keys mismatch: extra="
            + str(sorted(actual_set - expected_set))
            + " missing="
            + str(sorted(expected_set - actual_set))
        )
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    for key in EXPECTED_THEOREM_KEYS:
        entry = ptn[key]
        if not isinstance(entry, dict):
            raise VerificationError("Novelty entry must be object: " + key)
        cls_val = entry.get("classification")
        if type(cls_val) is not str or cls_val not in valid_cls:
            raise VerificationError("Invalid novelty classification for " + key)
        if type(entry.get("overlap_summary")) is not str or len(entry["overlap_summary"]) < 20:
            raise VerificationError("Missing overlap_summary for " + key)
        if type(entry.get("novel_contribution")) is not str or len(entry["novel_contribution"]) < 20:
            raise VerificationError("Missing novel_contribution for " + key)

    anchors = pa.get("primary_anchors")
    if not isinstance(anchors, list) or len(anchors) < 3:
        raise VerificationError("primary_anchors must have at least 3 entries")
    seen_anchor_ids = set()
    for anc in anchors:
        if not isinstance(anc, dict):
            raise VerificationError("Invalid primary_anchor entry")
        aid = anc.get("id")
        if type(aid) is not str or len(aid) < 3:
            raise VerificationError("primary_anchor id must be a non-empty string")
        if aid in seen_anchor_ids:
            raise VerificationError("Duplicate primary_anchor id: " + aid)
        seen_anchor_ids.add(aid)
        if type(anc.get("authors")) is not str or len(anc["authors"].strip()) < 3:
            raise VerificationError("Invalid primary_anchor authors for " + aid)
        if type(anc.get("title")) is not str or len(anc["title"].strip()) < 5:
            raise VerificationError("Invalid primary_anchor title for " + aid)
        if type(anc.get("venue")) is not str or len(anc["venue"].strip()) < 3:
            raise VerificationError("Invalid primary_anchor venue for " + aid)
        yr = anc.get("year")
        if type(yr) is not int or yr < 1900 or yr > 2100:
            raise VerificationError("Invalid primary_anchor year for " + aid)
        if "doi" in anc and (type(anc["doi"]) is not str or len(anc["doi"].strip()) < 5):
            raise VerificationError("Invalid primary_anchor doi for " + aid)
        if "openalex_id" in anc and (type(anc["openalex_id"]) is not str or len(anc["openalex_id"].strip()) < 2):
            raise VerificationError("Invalid primary_anchor openalex_id for " + aid)
        for k_anc, v_anc in anc.items():
            if "citations" in k_anc:
                if type(v_anc) is not int or v_anc < 0:
                    raise VerificationError("Invalid citation count on primary_anchor " + aid)
        validate_https_url(anc.get("url"))

    ev = pa.get("evidence")
    if not isinstance(ev, list) or len(ev) < 20:
        raise VerificationError("evidence must contain at least 20 primary records")
    seen_ids = set()
    seen_venues = set()
    valid_venues = {"A", "B", "C", "D", "E"}
    for rec in ev:
        if not isinstance(rec, dict):
            raise VerificationError("evidence record must be an object")
        rid = rec.get("id")
        if type(rid) is not str or len(rid) < 3:
            raise VerificationError("evidence id must be a non-empty string")
        if rid in seen_ids:
            raise VerificationError("Duplicate evidence id: " + rid)
        seen_ids.add(rid)
        venue = rec.get("venue")
        if type(venue) is not str or venue not in valid_venues:
            raise VerificationError("Invalid venue for " + rid + ": " + str(venue))
        seen_venues.add(venue)
        validate_https_url(rec.get("url"))
        if type(rec.get("summary")) is not str or len(rec["summary"]) < 20:
            raise VerificationError("Missing evidence summary for " + rid)
        if type(rec.get("notes")) is not str or len(rec["notes"]) < 20:
            raise VerificationError("Missing evidence notes for " + rid)

    if seen_venues != valid_venues:
        raise VerificationError(
            "Evidence does not cover all 5 venues A-E; missing="
            + str(sorted(valid_venues - seen_venues))
        )
    return True


# ============================================================================
# Section 1: Theorem 1 — Constrained Equivalence & Two-Sided DA vs MD Gaps
# ============================================================================

def verify_section_1_theorem1(v):
    v.begin("sec1_theorem1_equivalence_and_two_sided_separations")

    # 1A: Exact Affine-Invariant Equivalence on relint(Delta_2) for Entropic DA == EG
    # Test rational multiplicative factors r_k = exp(-eta * g_k) directly on Delta_2!
    # For constant step, EG multiplies p by r_k and normalizes; DA accumulates multiplicative
    # product prod_{j=0}^k r_j from p_0 and normalizes. They are identically equal!
    p0 = (q(2, 5), q(3, 5))
    factors = [(q(3, 2), q(1, 2)), (q(2, 3), q(5, 4)), (q(7, 5), q(3, 4)), (q(1, 3), q(4, 3))]
    p_md = p0
    acc_r = (ONE, ONE)
    for step_idx, (r1, r2) in enumerate(factors):
        # Greedy MD (EG): multiply current normalized p_md by (r1, r2) and renormalize
        num1 = p_md[0] * r1
        num2 = p_md[1] * r2
        p_md = (qdiv(num1, num1 + num2), qdiv(num2, num1 + num2))
        # Lazy DA: accumulate dual product (equivalent to additive dual sum) and normalize from p0
        acc_r = (acc_r[0] * r1, acc_r[1] * r2)
        d1 = p0[0] * acc_r[0]
        d2 = p0[1] * acc_r[1]
        p_da = (qdiv(d1, d1 + d2), qdiv(d2, d1 + d2))
        v.check_eq(p_md, p_da, "1A Entropic DA == EG exact identity step " + str(step_idx + 1))

    # 1B(1): Exact rank-1 LDL^T certificate for constrained MD on F_{mu, L}(X)
    for L, mu, eta in [
        (ONE, q(1, 2), ONE),
        (ONE, q(1, 4), ONE),
        (ONE, q(1, 5), q(1, 2)),
        (TWO, q(1, 2), q(4, 5)),     # exact optimal 2/(L+mu) = 4/5
        (TWO, q(1, 2), q(9, 10)),    # upper branch (2/(L+mu), 2/L) = (4/5, 1)
        (THREE, ONE, q(3, 5)),       # upper branch > 2/4 = 1/2
    ]:
        cutoff = qdiv(TWO, L + mu)
        if eta <= cutoff:
            rho = ONE - eta * mu
            lam = qdiv(TWO * eta * (ONE - eta * mu) * (L + mu), L - mu)
            c_exp = qdiv(eta * (TWO - eta * (L + mu)), L - mu)
            vec = (-mu, ONE)
        else:
            rho = eta * L - ONE
            lam = qdiv(TWO * eta * (eta * L - ONE) * (L + mu), L - mu)
            c_exp = qdiv(eta * (eta * (L + mu) - TWO), L - mu)
            vec = (-L, ONE)
        v.check(lam >= ZERO and c_exp >= ZERO, "1B(1) multipliers nonnegative")
        M = [
            [rho * rho - ONE + qdiv(lam * mu * L, L + mu), eta - qdiv(lam, TWO)],
            [eta - qdiv(lam, TWO), qdiv(lam, L + mu) - eta * eta],
        ]
        # Verify exact rank-1 identity M == c_exp * vec * vec^T
        for i in range(2):
            for j in range(2):
                v.check_eq(M[i][j], c_exp * vec[i] * vec[j], "1B(1) exact rank-1 Gram entry")
        ok, _, D_piv, res_ok = ldlt_certificate(M, strict=False)
        v.check(ok and res_ok, "1B(1) exact rational LDL^T PSD certificate")
        v.check(D_piv[0] >= ZERO and D_piv[1] == ZERO, "1B(1) rank <= 1 pivot check")

    # 1B(2): Exact T=1 smooth convex (mu=0) rank-2 LDL^T certificate + Huber tightness
    M_t1 = [
        [q(1, 2), q(-1, 2), -ONE],
        [q(-1, 2), ONE, q(1, 2)],
        [-ONE, q(1, 2), q(5, 2)],
    ]
    ok_t1, _, D_t1, res_t1 = ldlt_certificate(M_t1, strict=False)
    v.check(ok_t1 and res_t1, "1B(2) T=1 smooth convex rank-2 LDL^T PSD")
    v.check_eq(D_t1, [q(1, 2), q(1, 2), ZERO], "1B(2) exact pivots [1/2, 1/2, 0]")
    # Huber witness: x0 = R = 1, L = 1, g0 = g1 = 1/3, x1 = 2/3, f(x1) = 1/6 == (L/6)*R^2
    d_h, g0_h, g1_h = ONE, q(1, 3), q(1, 3)
    quad_h = ZERO
    vh = (d_h, g0_h, g1_h)
    for i in range(3):
        for j in range(3):
            quad_h = quad_h + vh[i] * M_t1[i][j] * vh[j]
    v.check_eq(quad_h, ZERO, "1B(2) Huber extremal vanishes exact Gram quadratic form")
    f1_huber = q(1, 2) * q(1, 9) + q(1, 3) * (q(2, 3) - q(1, 3))
    v.check_eq(f1_huber, q(1, 6), "1B(2) Huber exact attainment f(x1) == 1/6")

    # 1B(3): Constrained DA boundary-pinning Omega(1/T^2) obstruction vs MD linear rate at eta = 1/L
    for L, mu in [(ONE, q(1, 2)), (ONE, q(1, 3)), (TWO, q(1, 2))]:
        eta = qdiv(ONE, L)
        R = ONE
        for T in (2, 5, 10, 16):
            num_a = (L - mu) * (L + mu) * R
            den_a = (L + mu) * (L + mu) + FOUR * mu * L * (T - 1)
            a = qdiv(num_a, den_a)
            v_inf = qdiv((L - mu) * a, L + mu)
            lb_da = qdiv(L * mu * a * a, L + mu)

            def grad_2d(u_val, v_val):
                du = u_val - a
                gu = qdiv((L + mu) * du + (L - mu) * v_val, TWO)
                gv = qdiv((L - mu) * du + (L + mu) * v_val, TWO)
                return gu, gv

            def fval_2d(u_val, v_val):
                du = u_val - a
                s1 = du + v_val
                s2 = du - v_val
                return qdiv(L * s1 * s1 + mu * s2 * s2, FOUR)

            um, vm = ZERO, R
            ud, vd = ZERO, R
            zu, zv = ZERO, R
            u_da_sum, v_da_sum = ZERO, ZERO
            for k in range(1, T + 1):
                gum, gvm = grad_2d(um, vm)
                um = qmax(ZERO, um - eta * gum)
                vm = vm - eta * gvm

                gud, gvd = grad_2d(ud, vd)
                zu = zu - eta * gud
                zv = zv - eta * gvd
                ud = qmax(ZERO, zu)
                vd = zv
                u_da_sum = u_da_sum + ud
                v_da_sum = v_da_sum + vd
                v.check(zu < ZERO and ud == ZERO, "1B(3) DA strictly pinned at u=0")
                v.check(vd > v_inf, "1B(3) v_k > v_inf inductive invariant")

            fd_last = fval_2d(ud, vd)
            fd_avg = fval_2d(qdiv(u_da_sum, T), qdiv(v_da_sum, T))
            fm_last = fval_2d(um, vm)
            d0_sq = a * a + R * R
            md_ub = qdiv(L * qpow(ONE - qdiv(mu, L), 2 * T) * d0_sq, TWO)
            v.check(fd_avg >= fd_last and fd_last >= lb_da, "1B(3) both avg and last DA >= exact Omega(1/T^2) bound")
            v.check(fm_last <= md_ub, "1B(3) MD obeys exact linear contraction bound")
            v.check(fd_last * md_ub >= lb_da * fm_last, "1B(3) exact exponential-vs-polynomial ratio lower bound")
            if T >= 16:
                v.check(fd_last > q(100) * fm_last, "1B(3) huge separation DA/MD > 100 at T >= 16")

    # 1B(4): 1D smooth convex boundary-pinning witness for eta*L in (1, 2)
    for h_step in (q(3, 2), q(7, 4)):
        L = ONE
        eta = h_step
        R = ONE
        T = 8
        a = qdiv((h_step - ONE) * R, T * h_step + ONE)
        xm = a + R
        xd = a + R
        zd = a + R
        for k in range(1, T + 1):
            xm = qmax(ZERO, xm - eta * L * (xm - a))
            zd = zd - eta * L * (xd - a)
            xd = qmax(ZERO, zd)
            v.check(xd == ZERO, "1B(4) 1D DA pinned at 0 for all k <= T")
        fm = qdiv(L * (xm - a) * (xm - a), TWO)
        fd = qdiv(L * (xd - a) * (xd - a), TWO)
        exact_fm = qdiv(L * qpow(h_step - ONE, 2 * (T - 1)) * a * a, TWO)
        v.check_eq(fm, exact_fm, "1B(4) exact 1D MD geometric decay")
        v.check_eq(qdiv(fd, fm), qdiv(ONE, qpow(h_step - ONE, 2 * (T - 1))), "1B(4) exact ratio (h-1)^(-2(T-1))")

    # 1C: Converse static nonsmooth convex separation (DA beats MD on f(u,v) = alpha*u + |v - beta*u|)
    for alpha, beta, eta in [(q(1, 2), TWO, ONE), (q(1, 3), THREE, q(1, 2)), (ONE, FOUR, ONE)]:
        M_cyc = qceil(qdiv(qdiv(beta, alpha) - ONE, TWO))
        K_lock = 2 * M_cyc
        U_sum_formula = M_cyc * (beta - M_cyc * alpha)

        def subgrad_1c(u_val, v_val):
            if v_val >= beta * u_val:
                return alpha - beta, ONE
            return alpha + beta, -ONE

        def f_1c(u_val, v_val):
            return alpha * u_val + qabs(v_val - beta * u_val)

        um, vm = ZERO, qdiv(eta, TWO)
        ud, vd = ZERO, qdiv(eta, TWO)
        zu, zv = ZERO, qdiv(eta, TWO)
        um_sum, vm_sum = ZERO, ZERO
        ud_sum, vd_sum = ZERO, ZERO
        horizon = K_lock + 6
        for k in range(1, horizon + 1):
            gum, gvm = subgrad_1c(um, vm)
            um = qmax(ZERO, um - eta * gum)
            vm = vm - eta * gvm
            um_sum = um_sum + um
            vm_sum = vm_sum + vm

            gud, gvd = subgrad_1c(ud, vd)
            zu = zu - eta * gud
            zv = zv - eta * gvd
            ud = qmax(ZERO, zu)
            vd = zv
            ud_sum = ud_sum + ud
            vd_sum = vd_sum + vd

            if (k & 1) == 1:
                v.check_eq(um, eta * (beta - alpha), "1C MD permanent odd-step false positive")
                v.check_eq(f_1c(um, vm), eta * (q(1, 2) + beta * beta - alpha * alpha), "1C MD odd-step error")
            else:
                v.check_eq(um, ZERO, "1C MD even-step zero")
            if k >= K_lock:
                v.check_eq(ud, ZERO, "1C DA permanently locked on optimal face u=0")
                v.check_eq(f_1c(ud, vd), qdiv(eta, TWO), "1C DA locked last-iterate error == eta/2")

        # Verify exact ergodic separation at even horizon
        m_half = horizon // 2
        fm_avg = f_1c(qdiv(um_sum, horizon), qdiv(vm_sum, horizon))
        fd_avg = f_1c(qdiv(ud_sum, horizon), qdiv(vd_sum, horizon))
        v.check_eq(fm_avg, qdiv(eta * (beta * beta - alpha * alpha), TWO), "1C MD exact non-vanishing ergodic error")
        v.check_eq(fd_avg, qdiv(eta * (alpha + beta) * U_sum_formula, horizon), "1C DA exact O(eta/m) ergodic error")
        v.check_eq(qdiv(fm_avg, fd_avg), qdiv(m_half * (beta - alpha), U_sum_formula), "1C exact linear-in-m ergodic separation ratio")


# ============================================================================
# Section 2: Theorem 2 — Relative Smoothness, Symmetry Breakdown, and BWDA
# ============================================================================

def verify_section_2_theorem2(v):
    v.begin("sec2_theorem2_bregman_relative_smoothness_and_bwda")

    # 2A(1): Norm-smooth 1-SC non-quadratic h preserves BOTH objective and Bregman Fejer monotonicity up to eta*L = 2
    # Test C^2 1-strongly convex h(x) = x^2/2 + (c/6)*max(x, 0)^3 on f(x) = (L/2)*(x - xs)^2 at eta = 2/L and 3/(2L)!
    def h_cub(x, c):
        return qdiv(x * x, TWO) + (qdiv(c * x * x * x, q(6)) if x > ZERO else ZERO)

    def hp_cub(x, c):
        return x + (qdiv(c * x * x, TWO) if x > ZERO else ZERO)

    def Dh_cub(x, y, c):
        return h_cub(x, c) - h_cub(y, c) - hp_cub(y, c) * (x - y)

    # Construct exact rational (x0, x1) transitions for h_cub with c = 2, L = 1:
    # From x1 > 0 and x0 < 0, choose xs so eta = (hp(x0) - hp(x1)) / (x0 - xs) <= 2!
    for c_val, x0, x1, xs in [
        (TWO, q(-2), ONE, q(-1, 2)),      # hp(x0)=-2, hp(x1)=2 => diff=-4, x0-xs=-3/2 => eta = 8/3? Check!
        (TWO, q(-3), ONE, q(-1, 2)),      # hp(x0)=-3, hp(x1)=2 => diff=-5, x0-xs=-5/2 => eta = 2!
        (TWO, q(-4), ONE, ZERO),          # hp(x0)=-4, hp(x1)=2 => diff=-6, x0-xs=-4 => eta = 3/2!
        (q(6), q(-5), ONE, ZERO),         # hp(x0)=-5, hp(x1)=4 => diff=-9, x0-xs=-5 => eta = 9/5!
    ]:
        eta = qdiv(hp_cub(x0, c_val) - hp_cub(x1, c_val), x0 - xs)
        if eta <= TWO:
            f0 = qdiv((x0 - xs) * (x0 - xs), TWO)
            f1 = qdiv((x1 - xs) * (x1 - xs), TWO)
            d0 = Dh_cub(xs, x0, c_val)
            d1 = Dh_cub(xs, x1, c_val)
            v.check(f1 <= f0, "2A(1) objective monotone for 1-SC cubic h at eta=" + str(eta))
            v.check(d1 <= d0, "2A(1) Bregman Fejer monotone for 1-SC cubic h at eta=" + str(eta))
            # Check exact upper bound D(xs, x1) - D(xs, x0) <= -eta*(1/L - eta/2)*g0^2
            g0 = x0 - xs
            v.check(d1 - d0 <= -eta * (ONE - qdiv(eta, TWO)) * g0 * g0, "2A(1) exact Fejer dissipation bound")

    # 2A(2): Exact symmetry coefficient alpha(h_{m^2}) = 1/m and zero-gap relative-smoothness breakdown at eta*L = 1 + 1/m
    for m in (2, 3, 4, 5):
        M = q(m * m)
        alpha = q(1, m)

        def h_M(x):
            return qdiv(x * x, TWO) if x <= ZERO else qdiv(M * x * x, TWO)

        def hp_M(x):
            return x if x <= ZERO else M * x

        def Dh_M(x, y):
            return h_M(x) - h_M(y) - hp_M(y) * (x - y)

        # Verify exact minimum of D(y, -t*y) / D(-t*y, y) at t = m gives alpha = 1/m, and >= 1/m for sample rational t > 0
        v.check_eq(qdiv(Dh_M(ONE, -q(m)), Dh_M(-q(m), ONE)), alpha, "2A(2) exact attainment of alpha(h_M) = 1/m at t=m")
        for t in (q(1, 2), ONE, q(m) - q(1, 2), q(m) + q(1, 2), q(2 * m)):
            ratio_t = qdiv(Dh_M(ONE, -t), Dh_M(-t, ONE))
            v.check(ratio_t >= alpha, "2A(2) symmetry ratio >= 1/m at t=" + str(t))
            # Algebraic proof identity: ratio_t - 1/m = (m - 1)*(t - m)^2 / (m * (t^2 + 2*m^2*t + m^2)) >= 0!
            alg_gap = qdiv((q(m) - ONE) * (t - q(m)) * (t - q(m)), q(m) * (t * t + TWO * M * t + M))
            v.check_eq(ratio_t - alpha, alg_gap, "2A(2) exact SOS gap identity for alpha(h_M) = 1/m")

        # Verify exact breakdown on f = L * h_M (L = 1, x0 = 1, xs = 0) straddling eta*L = 1 + 1/m!
        for eps_sign, eta_L in [(-1, ONE + alpha - q(1, 100)), (0, ONE + alpha), (1, ONE + alpha + q(1, 100)), (1, q(19, 10))]:
            x0 = ONE
            z1 = (ONE - eta_L) * M
            x1 = z1  # since z1 < 0, hp_M^{-1}(z1) = z1
            z2 = (ONE - eta_L) * z1
            x2 = qdiv(z2, M)  # since z2 > 0
            f0, f1, f2 = h_M(x0), h_M(x1), h_M(x2)
            d0, d1 = Dh_M(ZERO, x0), Dh_M(ZERO, x1)
            rebound = qpow(qdiv(eta_L - ONE, alpha), 2)
            v.check_eq(qdiv(f1, f0), rebound, "2A(2) exact f(x1)/f(x0) == ((eta*L - 1)/alpha)^2")
            v.check_eq(qdiv(d1, d0), rebound, "2A(2) exact D(x*,x1)/D(x*,x0) == ((eta*L - 1)/alpha)^2")
            v.check_eq(qdiv(f2, f0), qpow(eta_L - ONE, 4), "2A(2) exact 2-step cycle contraction (eta*L - 1)^4")
            if eps_sign < 0:
                v.check(f1 < f0 and d1 < d0, "2A(2) strict descent below 1 + alpha")
            elif eps_sign == 0:
                v.check(f1 == f0 and d1 == d0, "2A(2) exact equality at eta*L == 1 + alpha")
            else:
                v.check(f1 > f0 and d1 > d0, "2A(2) strict monotonicity failure past 1 + alpha")
                if eta_L < TWO:
                    v.check(f2 < f0, "2A(2) 2-step cycle still contracts below eta*L = 2")

    # 2A(3): Zero-symmetry Burg entropy h(x) = -ln(x) 1-step subproblem unboundedness for 0 < x0 <= (eta*L - 1)/(eta*b)
    for eta_L in (q(101, 100), q(11, 10), q(3, 2)):
        b = ONE
        L = ONE
        eta = eta_L
        x0_sub = qdiv(eta_L - ONE, TWO * eta * b)  # strictly below threshold
        x0_thr = qdiv(eta_L - ONE, eta * b)        # exact threshold
        v.check(x0_sub > ZERO and x0_thr > ZERO, "2A(3) valid strictly positive x0 in int(dom h)")
        c_sub = qdiv(ONE - eta_L, x0_sub) + eta * b
        c_thr = qdiv(ONE - eta_L, x0_thr) + eta * b
        v.check(c_sub < ZERO and c_thr == ZERO, "2A(3) subproblem linear coeff <= 0 => unbounded below on (0, inf)")

    # 2B: Symmetry-sharpened contraction (1 - eta*mu)/(1 + alpha*eta*mu) + zero-gap Burg tightness at alpha=0
    for alpha in (q(1, 5), q(1, 2), ONE):
        for mu_eta in (q(1, 4), q(1, 2)):
            sharp_rho = qdiv(ONE - mu_eta, ONE + alpha * mu_eta)
            lfn_rho = ONE - mu_eta
            v.check(sharp_rho < lfn_rho, "2B strict sharpening over Lu-Freund-Nesterov when alpha > 0")
    # Burg entropy alpha = 0 exact tightness as r0 = 1/x0 -> +inf:
    # D_h(1, x) = r - 1 - ln(r) where r = 1/x. Take eta*mu = 1/2, r0 = 10001 => r1 = 5001.
    mu_eta = q(1, 2)
    r0 = q(10001)
    r1 = ONE + (ONE - mu_eta) * (r0 - ONE)  # 5001
    ln_r0_lo, ln_r0_hi = ln_bounds(r0, terms=18)
    ln_r1_lo, ln_r1_hi = ln_bounds(r1, terms=18)
    D0_hi = r0 - ONE - ln_r0_lo
    D1_lo = r1 - ONE - ln_r1_hi
    ratio_lo = qdiv(D1_lo, D0_hi)
    # Check ratio_lo > 499/1000 (arbitrarily close to 1 - eta*mu = 1/2, beating (1 - eta*mu)^2 = 1/4!)
    v.check(ratio_lo > q(499, 1000) and ratio_lo < q(1, 2), "2B Burg alpha=0 ratio approaches 1-eta*mu = 1/2 (zero gap)")

    # 2C: Exact closed-form geometric Bregman-Weighted Dual Averaging (BWDA) on constrained 2D strongly convex quadratic
    for L, mu in [(ONE, q(1, 2)), (ONE, q(1, 4)), (TWO, q(1, 2))]:
        a = q(1, 10)
        R = ONE
        beta0 = ONE
        B = beta0
        A_sum = ZERO
        num_u, num_v = ZERO, beta0 * R
        ub, vb = ZERO, R
        xbar_u, xbar_v = ZERO, ZERO
        D0 = qdiv(a * a + R * R, TWO)
        for k in range(1, 11):
            w = qdiv(B, L - mu)
            du = ub - a
            gu = qdiv((L + mu) * du + (L - mu) * vb, TWO)
            gv = qdiv((L - mu) * du + (L + mu) * vb, TWO)
            num_u = num_u + w * (mu * ub - gu)
            num_v = num_v + w * (mu * vb - gv)
            B = B + mu * w
            ub = qmax(ZERO, qdiv(num_u, B))
            vb = qdiv(num_v, B)
            A_sum = A_sum + w
            xbar_u = xbar_u + w * ub
            xbar_v = xbar_v + w * vb
            u_avg = qdiv(xbar_u, A_sum)
            v_avg = qdiv(xbar_v, A_sum)
            s1 = (u_avg - a) + v_avg
            s2 = (u_avg - a) - v_avg
            f_avg = qdiv(L * s1 * s1 + mu * s2 * s2, FOUR)
            q_pow_k = qpow(ONE - qdiv(mu, L), k)
            closed_rate = qdiv(mu * q_pow_k, ONE - q_pow_k)
            v.check_eq(qdiv(beta0, A_sum), closed_rate, "2C exact BWDA rate identity beta0/A_T == mu*(1-mu/L)^T/(1-(1-mu/L)^T)")
            v.check(f_avg <= closed_rate * D0, "2C BWDA constrained ergodic suboptimality obeys exact geometric bound")


# ============================================================================
# Section 3: Theorem 3 — Harmonic Last-Iterate Laws & Concave DA Energy
# ============================================================================

def verify_section_3_theorem3(v):
    v.begin("sec3_theorem3_harmonic_laws_and_da_energy")

    # 3A + 3B: Exact zero-float rational harmonic witness (Harvey et al.) on R^T simultaneously for MD and DA
    for T in (1, 2, 4, 8, 12):
        eta = q(1, 3) if T == 8 else ONE
        a = [q(1, 2 * (T - j)) for j in range(T)]  # j=0..T-1 => T-j in T..1

        def eval_all_branches(x_vec):
            vals = []
            for i in range(T):
                s = ZERO
                for j in range(i):
                    s = s + a[j] * x_vec[j]
                vals.append(s - x_vec[i])
            s_last = ZERO
            for j in range(T):
                s_last = s_last + a[j] * x_vec[j]
            vals.append(s_last)
            return vals

        # Exact squared Lipschitz modulus G^2 < 5/4 on R^T
        G2_max = ZERO
        for i in range(T):
            n2 = ONE
            for j in range(i):
                n2 = n2 + a[j] * a[j]
            if n2 > G2_max:
                G2_max = n2
        n2_last = ZERO
        for j in range(T):
            n2_last = n2_last + a[j] * a[j]
        if n2_last > G2_max:
            G2_max = n2_last
        v.check(G2_max <= ONE + qdiv(ONE - q(1, T), FOUR), "3B exact G^2 <= 1 + (1 - 1/T)/4 on R^T")
        v.check(G2_max < q(5, 4), "3B strict G^2 < 5/4 on R^T")

        # Run BOTH MD and DA from x0 = 0 (checking both prefix xbar^(0) and post-step xbar^(1) averages!)
        x_md = [ZERO for _ in range(T)]
        x_da = [ZERO for _ in range(T)]
        z_da = [ZERO for _ in range(T)]
        x_sum0 = [ZERO for _ in range(T)]
        x_sum1 = [ZERO for _ in range(T)]
        f_hist = []
        for k in range(T):
            vals = eval_all_branches(x_md)
            fmax = vals[0]
            for val in vals:
                if val > fmax:
                    fmax = val
            v.check_eq(vals[k], fmax, "3B active subgradient branch k+1 attains max")
            f_hist.append(fmax)
            for j in range(T):
                x_sum0[j] = x_sum0[j] + x_md[j]
            # Subgradient g = h_{k+1}: a[j] for j<k, -1 for j=k, 0 for j>k
            for j in range(k):
                x_md[j] = x_md[j] - eta * a[j]
                z_da[j] = z_da[j] - eta * a[j]
            x_md[k] = x_md[k] + eta
            z_da[k] = z_da[k] + eta
            for j in range(T):
                x_da[j] = z_da[j]
                v.check_eq(x_md[j], x_da[j], "3B MD == DA identically on R^T")
                v.check(x_md[j] >= ZERO, "3B trajectory stays in nonnegative orthant")
                if j <= k:
                    v.check(x_md[j] >= qdiv(eta, TWO), "3B active coordinate >= eta/2")
                x_sum1[j] = x_sum1[j] + x_md[j]

        vals_T = eval_all_branches(x_md)
        fT = vals_T[0]
        for val in vals_T:
            if val > fT:
                fT = val
        v.check_eq(vals_T[T], fT, "3B final branch attains f_T(x_T)")
        H_T = ZERO
        inv_sq_sum = ZERO
        for m in range(1, T + 1):
            H_T = H_T + q(1, m)
            inv_sq_sum = inv_sq_sum + q(1, m * m)
        exact_fT = qdiv(eta * (H_T + inv_sq_sum), FOUR)
        v.check_eq(fT, exact_fT, "3B exact closed-form f_T(x_T) == (eta/4)*(H_T + sum 1/m^2)")

        # Prefix ergodic average xbar^(0) = (1/T) sum_{k=0}^{T-1} x_k
        x_bar0 = [qdiv(x_sum0[j], T) for j in range(T)]
        vals_bar0 = eval_all_branches(x_bar0)
        f_bar0 = vals_bar0[0]
        for val in vals_bar0:
            if val > f_bar0:
                f_bar0 = val
        v.check(f_bar0 <= qdiv(eta * G2_max, TWO), "3A ergodic bound f(x_bar^(0)) <= eta*G^2/2 (D0=0)")
        if T == 1:
            v.check_eq(f_bar0, ZERO, "3B prefix average at T=1 is x0=0 with f=0")
        else:
            v.check(qdiv(fT, f_bar0) > qdiv(TWO * (H_T + ONE), FIVE), "3B prefix separation f(x_T)/f(x_bar^(0)) > (2/5)*(H_T + 1)")

        # Post-step ergodic average xbar^(1) = (1/T) sum_{k=1}^T x_k (exact closed form eta*(3/8 + H_T/(8T)))
        x_bar1 = [qdiv(x_sum1[j], T) for j in range(T)]
        vals_bar1 = eval_all_branches(x_bar1)
        f_bar1 = vals_bar1[0]
        for val in vals_bar1:
            if val > f_bar1:
                f_bar1 = val
        exact_fbar1 = eta * (q(3, 8) + qdiv(H_T, q(8 * T)))
        v.check_eq(f_bar1, exact_fbar1, "3B exact closed-form post-step f_T(x_bar^(1)) == eta*(3/8 + H_T/(8T))")
        v.check(qdiv(fT, f_bar1) >= qdiv(H_T + ONE, TWO), "3B post-step separation f(x_T)/f(x_bar^(1)) >= (1/2)*(H_T + 1)")
        # Verify Theorem 3A upper bound on f(x_{T-1})
        H_Tm1 = H_T - q(1, T)
        v.check(f_hist[T - 1] <= qdiv(eta * G2_max * (ONE + H_Tm1), TWO), "3A last-iterate upper bound holds on witness")

    # 3C(1): Constant-beta constrained DA is universally objective-monotone (verify on 2D constrained quadratic at eta=1/L & 3/(2L))
    for eta in (ONE, q(3, 2)):
        L, mu, a = ONE, q(1, 2), q(1, 5)
        u, v_c = ZERO, TWO
        zu, zv = ZERO, TWO

        def f_3c(uu, vv):
            du = uu - a
            return qdiv(L * (du + vv) * (du + vv) + mu * (du - vv) * (du - vv), FOUR)

        f_prev = f_3c(u, v_c)
        for _ in range(8):
            du = u - a
            gu = qdiv((L + mu) * du + (L - mu) * v_c, TWO)
            gv = qdiv((L - mu) * du + (L + mu) * v_c, TWO)
            nu_u = zu - u  # normal-cone excess <= 0 when u == 0
            zu = zu - eta * gu
            zv = zv - eta * gv
            u_new = qmax(ZERO, zu)
            v_new = zv
            # Check normal-cone dissipation <nu_k, x_{k+1} - x_k> <= 0
            v.check(nu_u * (u_new - u) <= ZERO, "3C(1) normal-cone dissipation <= 0")
            f_new = f_3c(u_new, v_new)
            v.check(f_new <= f_prev, "3C(1) constant-beta constrained DA strictly monotone")
            f_prev = f_new
            u, v_c = u_new, v_new

    # 3C(2) + 3C(3): Growing-beta DA infinite objective rebound vs universal concave-schedule composite energy E_k
    # Linear schedule (concave, delta_k = 1/2): beta_0=1/2, beta_1=1, beta_2=3/2, beta_3=2 on f(x) = x^2/2, x0=1
    betas_lin = [q(1, 2), ONE, q(3, 2), TWO, q(5, 2)]
    s_acc = ZERO
    x_cur = ONE
    xs_lin = [x_cur]
    for k in range(len(betas_lin) - 1):
        s_acc = s_acc + x_cur
        x_cur = ONE - qdiv(s_acc, betas_lin[k + 1])
        xs_lin.append(x_cur)
    # Step 1 -> Step 2 exhibits infinite objective rebound f(x1) = 0 -> f(x2) = 1/18 > 0!
    f_lin = [qdiv(x * x, TWO) for x in xs_lin]
    v.check_eq(f_lin[1], ZERO, "3C(2) f(x1) == 0")
    v.check_eq(f_lin[2], q(1, 18), "3C(2) f(x2) == 1/18 > 0 (infinite rebound)")
    # Check composite energy E_k = f(x_k) + (beta_{k+1} - beta_k) * D_h(x_k, x_0) strictly decreases!
    E_lin = [
        f_lin[k] + (betas_lin[k + 1] - betas_lin[k]) * qdiv((xs_lin[k] - ONE) * (xs_lin[k] - ONE), TWO)
        for k in range(len(betas_lin) - 1)
    ]
    v.check_eq(E_lin[1], q(1, 4), "3C(3) E_1 == 1/4")
    v.check_eq(E_lin[2], q(1, 6), "3C(3) E_2 == 1/6 < E_1 despite infinite objective rebound")
    for k in range(len(E_lin) - 1):
        v.check(E_lin[k + 1] <= E_lin[k], "3C(3) linear-schedule E_k monotone")

    # Strictly concave schedule (sqrt-like increments 1, 1/2, 1/4, 1/8, 1/16) on constrained X = [1/5, inf)
    betas_conc = [ONE, TWO, q(5, 2), q(11, 4), q(23, 8), q(47, 16)]
    s_acc = ZERO
    x_cur = ONE
    xs_c = [x_cur]
    for k in range(len(betas_conc) - 1):
        s_acc = s_acc + x_cur
        x_cur = qmax(q(1, 5), ONE - qdiv(s_acc, betas_conc[k + 1]))
        xs_c.append(x_cur)
    for k in range(len(betas_conc) - 2):
        dk = betas_conc[k + 1] - betas_conc[k]
        dk1 = betas_conc[k + 2] - betas_conc[k + 1]
        v.check(dk >= dk1 and dk1 >= ZERO, "3C(3) concave increment schedule valid")
        Dh_k = qdiv((xs_c[k] - ONE) * (xs_c[k] - ONE), TWO)
        Dh_k1 = qdiv((xs_c[k + 1] - ONE) * (xs_c[k + 1] - ONE), TWO)
        Ek = qdiv(xs_c[k] * xs_c[k], TWO) + dk * Dh_k
        Ek1 = qdiv(xs_c[k + 1] * xs_c[k + 1], TWO) + dk1 * Dh_k1
        dx = xs_c[k + 1] - xs_c[k]
        diss = (dk - dk1) * Dh_k1 + qdiv((betas_conc[k] + betas_conc[k + 1] - ONE) * dx * dx, TWO)
        v.check(Ek1 - Ek <= -diss and Ek1 <= Ek, "3C(3) exact constrained concave-schedule dissipation inequality")


# ============================================================================
# Section 4: Theorem 4 — RDA vs ProxMD Two-Sided Support Phase Transitions
# ============================================================================

def verify_section_4_theorem4(v):
    v.begin("sec4_theorem4_rda_vs_proxmd_support_transitions")

    # 4A(1): Subcritical regime beta <= lambda -> both keep exact zero support for all k >= 1
    for beta, lam in [(q(1, 2), ONE), (ONE, ONE)]:
        eta = ONE
        um, vm = ZERO, q(1, 2)
        ur, vr = ZERO, q(1, 2)
        su, sv = ZERO, ZERO
        for k in range(1, 7):
            gum, gvm = (-beta, ONE) if vm >= beta * um else (beta, -ONE)
            um, vm = soft_thresh(um - eta * gum, eta * lam), vm - eta * gvm
            gur, gvr = (-beta, ONE) if vr >= beta * ur else (beta, -ONE)
            su, sv = su + gur, sv + gvr
            ur, vr = soft_thresh(-eta * su, k * eta * lam), q(1, 2) - eta * sv
            v.check(um == ZERO and ur == ZERO, "4A(1) subcritical beta<=lambda exact zero support")

    # 4A(2): Supercritical regime beta > lambda -> ProxMD permanent false-nonzero cycle vs RDA finite-step lock
    for beta, lam, eta in [(FIVE, ONE, ONE), (q(7, 2), ONE, q(1, 2)), (q(11, 3), ONE, ONE)]:
        K_zero = 2 * qceil(qdiv(qdiv(beta, lam) - ONE, TWO))
        um, vm = ZERO, qdiv(eta, TWO)
        ur, vr = ZERO, qdiv(eta, TWO)
        su, sv = ZERO, ZERO
        for k in range(1, K_zero + 5):
            gum, gvm = (-beta, ONE) if vm >= beta * um else (beta, -ONE)
            um, vm = soft_thresh(um - eta * gum, eta * lam), vm - eta * gvm
            gur, gvr = (-beta, ONE) if vr >= beta * ur else (beta, -ONE)
            su, sv = su + gur, sv + gvr
            ur, vr = soft_thresh(-eta * su, k * eta * lam), qdiv(eta, TWO) - eta * sv
            if (k & 1) == 1:
                v.check_eq(um, eta * (beta - lam), "4A(2) ProxMD permanent odd false-nonzero")
                Fm = qabs(vm - beta * um) + lam * qabs(um)
                v.check_eq(Fm, eta * (q(1, 2) + beta * beta - lam * lam), "4A(2) ProxMD exact odd suboptimality")
            else:
                v.check_eq(um, ZERO, "4A(2) ProxMD even zero")
            if k < K_zero and (k & 1) == 1:
                v.check(ur > ZERO, "4A(2) RDA still active before exact K_zero")
            if k >= K_zero:
                v.check_eq(ur, ZERO, "4A(2) RDA permanently locked at zero support")
                Fr = qabs(vr - beta * ur) + lam * qabs(ur)
                v.check_eq(Fr, qdiv(eta, TWO), "4A(2) RDA locked error == eta/2")

    # 4B(1): Converse 1D Quadratic Lasso re-activation lockout (ProxMD 1 step vs RDA 1 + floor(2*lam/delta) = Theta(1 + lam/delta))
    for L, lam, delta, eta in [
        (ONE, ONE, q(1, 5), q(3, 2)),
        (ONE, ONE, q(1, 7), q(7, 4)),
        (TWO, q(3, 2), q(1, 4), q(3, 4)),
        (ONE, ONE, THREE, q(3, 2)),   # delta > 2*lam => K_lock = 1, immediate step-2 reactivation!
    ]:
        a = qdiv(lam + delta, L)
        x_star = qdiv(delta, L)
        x0 = qdiv(eta * L * a + eta * lam, eta * L - ONE)
        K_lock = 1 + qfloor(qdiv(TWO * lam, delta))
        xm, xr, sr = x0, x0, ZERO
        for k in range(1, K_lock + 3):
            gm = L * (xm - a)
            xm = soft_thresh(xm - eta * gm, eta * lam)
            gr = L * (xr - a)
            sr = sr + gr
            xr = soft_thresh(x0 - eta * sr, k * eta * lam)
            if k == 1:
                v.check(xm == ZERO and xr == ZERO, "4B(1) both hit 0 at step 1")
            elif k == 2:
                v.check_eq(xm, eta * delta, "4B(1) ProxMD recovers true nonzero in 1 step")
                if K_lock >= 2:
                    v.check_eq(xr, ZERO, "4B(1) RDA still locked at 0 at step 2 when K_lock >= 2")
                else:
                    v.check(xr > ZERO, "4B(1) RDA reactivates at step 2 when delta > 2*lam")
            if k >= 2:
                v.check(xm > ZERO, "4B(1) ProxMD stays strictly positive")
                v.check_eq(qabs(xm - x_star), qpow(eta * L - ONE, k - 1) * x_star, "4B(1) ProxMD exact geometric error")
            if 1 <= k <= K_lock:
                v.check_eq(xr, ZERO, "4B(1) RDA locked at 0 through exact K_lock")
            elif k == K_lock + 1:
                v.check(xr > ZERO, "4B(1) RDA re-activates at exact step K_lock + 1")

    # 4B(2): Scale-invariant 2D Quadratic Lasso at canonical step size eta = 1/L (mu = L/2, kappa = 2)
    # Test multiple L in {1, 2}, fixed frame (5/13, 12/13) incl. tiny delta0 = 10^-9, and Pythagorean family c_q = 2q/(q^2+1)!
    cases_4b2 = [
        (ONE, ONE, q(1, 10), q(5, 13), q(12, 13)),
        (TWO, ONE, q(1, 10), q(5, 13), q(12, 13)),
        (ONE, ONE, q(1, 1000000000), q(5, 13), q(12, 13)),
        (TWO, q(3, 2), qdiv(q(400), q(10201)), q(20, 101), q(99, 101)),  # q=10: c=20/101, delta0 = c^2*lam => K_lb >= 25
    ]
    for L_val, lam_val, d0_val, c, s in cases_4b2:
        v.check_eq(c * c + s * s, ONE, "4B(2) exact Pythagorean orthogonal frame")
        mu_val = qdiv(L_val, TWO)
        eta_val = qdiv(ONE, L_val)
        tlam = qdiv(lam_val, L_val)
        td0 = qdiv(d0_val, L_val)
        a = (TWO + c * c) * tlam + TWO * td0
        R = qdiv((TWO - s * s) * a + TWO * tlam, c * s)
        u_star = TWO * (c * c * tlam + td0)
        v_star = qdiv(c * s * (a - u_star), TWO - c * c)
        v.check(u_star > ZERO, "4B(2) unique minimizer has u* > 0")
        m_inf = qdiv(TWO * (td0 + c * c * tlam), TWO - c * c)
        K_lb = 1 + qfloor(qdiv((TWO - c * c) * lam_val, d0_val + c * c * lam_val))

        def grad_4b2(u_val, v_val):
            du = u_val - a
            p_c = c * du + s * v_val
            q_c = s * du - c * v_val
            return L_val * p_c * c + mu_val * q_c * s, L_val * p_c * s - mu_val * q_c * c

        # Verify KKT optimality of (u_star, v_star)
        gus, gvs = grad_4b2(u_star, v_star)
        v.check_eq(gus + lam_val, ZERO, "4B(2) KKT u-stationarity at (u*, v*)")
        v.check_eq(gvs, ZERO, "4B(2) KKT v-stationarity at (u*, v*)")

        um, vm = ZERO, R
        ur, vr = ZERO, R
        su, sv = ZERO, ZERO
        r_fac = qdiv(c * c, TWO)
        release_step = None
        for k in range(1, K_lb + 6):
            gum, gvm = grad_4b2(um, vm)
            um = soft_thresh(um - eta_val * gum, eta_val * lam_val)
            vm = vm - eta_val * gvm

            gur, gvr = grad_4b2(ur, vr)
            if k >= 2 and ur == ZERO:
                # Verify exact closed-form net increment m_{k-1} = -eta*g_{k-1, u} - tlam
                mj_actual = -eta_val * gur - tlam
                mj_formula = m_inf - (m_inf - td0) * qpow(r_fac, k - 2)
                v.check_eq(mj_actual, mj_formula, "4B(2) exact closed-form RDA net increment m_j")
                v.check(mj_actual > ZERO and mj_actual < m_inf, "4B(2) 0 < m_j < m_inf")
            su = su + gur
            sv = sv + gvr
            ur = soft_thresh(-eta_val * su, k * eta_val * lam_val)
            vr = R - eta_val * sv

            if k == 1:
                v.check(um == ZERO and ur == ZERO, "4B(2) both hit u=0 at step 1 for any L > 0")
            elif k == 2:
                v.check_eq(um, td0, "4B(2) ProxMD recovers u_2 = delta0/L > 0 in 1 step")
            if k <= K_lb:
                v.check_eq(ur, ZERO, "4B(2) RDA stays trapped at u=0 through guaranteed K_lb")
            if ur > ZERO and release_step is None:
                release_step = k
        v.check(release_step is not None and release_step > K_lb, "4B(2) RDA releases strictly after K_lb")


# ============================================================================
# Section 5: Theorem 5 — Entropic EG Four-Regime Phase Diagram on Delta_2
# ============================================================================

def verify_section_5_theorem5(v):
    v.begin("sec5_theorem5_entropic_eg_simplex_phase_diagram")

    # 5A(1): Euclidean Projected GD vs EG doubling on symmetric f(p) = (A/2)*(2p - 1)^2
    # Euclidean linearized multiplier is 1 - 2*tau; EG linearized multiplier at u=0 is Phi_tau'(0) = 1 - tau.
    for tau, exp_pgd_lin, exp_eg_lin in [
        (q(1, 2), True, True),
        (ONE, False, True),
        (q(3, 2), False, True),
        (TWO, False, False),
        (q(5, 2), False, False),
    ]:
        pgd_mult = qabs(ONE - TWO * tau)
        eg_lin_mult = qabs(ONE - tau)
        v.check_eq(pgd_mult < ONE, exp_pgd_lin, "5A(1) PGD linear stability |1 - 2*tau| < 1 at tau=" + str(tau))
        v.check_eq(eg_lin_mult < ONE, exp_eg_lin, "5A(2) EG linear stability |1 - tau| < 1 at tau=" + str(tau))

    # 5A(2): Exact rational witnesses of strict contraction |u_1| < |u_0| at critical tau = 2
    # Let r = e^{u_0} in Q_{>1}, so u_0 = ln(r), tanh(u_0/2) = (r - 1)/(r + 1) in Q!
    # At tau = 2: u_1 = ln(r) - 4*(r - 1)/(r + 1).
    # Strict contraction |u_1| < u_0 <==> 0 < 4*(r - 1)/(r + 1) < 2*ln(r) <==> 2*(r - 1)/(r + 1) < ln(r)!
    # Notice ln(r) = 2*(z + z^3/3 + ...) > 2*z = 2*(r - 1)/(r + 1) STRICTLY FOR EVERY r > 1!
    for r in (q(3, 2), TWO, THREE, FIVE, q(9)):
        ln_lo, ln_hi = ln_bounds(r, terms=18)
        two_z = qdiv(TWO * (r - ONE), r + ONE)
        v.check(ln_lo > two_z, "5A(2) exact critical tau=2 strict contraction ln(r) > 2*(r-1)/(r+1) for r=" + str(r))
        # Check u_1 = ln(r) - 2*two_z satisfies -ln(r) < u_1 < ln(r)
        u1_lo = ln_lo - TWO * two_z
        u1_hi = ln_hi - TWO * two_z
        v.check(u1_lo > -ln_lo and u1_hi < ln_lo, "5A(2) exact |Phi_2(u_0)| < |u_0| bracket certified over Q")

    # 5A(3): Exact analytic locally stable period-2 limit cycles for every tau > 2 via rational r = e^{2*R*} > 1
    # R* = (1/2)*ln(r), tanh(R*) = (r - 1)/(r + 1), sinh(2*R*) = (r^2 - 1)/(2*r),
    # tau(r) = (r + 1)/(r - 1) * ln(r) > 2,
    # 1-step derivative Phi_tau'(2*R*) = 1 - 4*R*/sinh(2*R*) = 1 - 2*ln(r)/sinh(2*R*) in (-1, 1),
    # so period-2 Floquet multiplier mu_Floq = (Phi_tau'(2*R*))^2 in [0, 1)!
    for r in (TWO, THREE, FIVE, q(9)):
        ln_lo, ln_hi = ln_bounds(r, terms=18)
        tau_lo = qdiv((r + ONE) * ln_lo, r - ONE)
        tau_hi = qdiv((r + ONE) * ln_hi, r - ONE)
        v.check(tau_lo > TWO, "5A(3) exact period-2 cycle tau(r) > 2 for r=" + str(r))
        sinh_2R = qdiv(r * r - ONE, TWO * r)
        deriv_lo = ONE - qdiv(TWO * ln_hi, sinh_2R)
        deriv_hi = ONE - qdiv(TWO * ln_lo, sinh_2R)
        v.check(deriv_lo > -ONE and deriv_hi < ONE, "5A(3) exact 1-step derivative Phi_tau'(2R*) strictly in (-1, 1)")
        floq_hi = qmax(deriv_lo * deriv_lo, deriv_hi * deriv_hi)
        v.check(floq_hi < ONE, "5A(3) exact period-2 Floquet multiplier (Phi_tau'(2R*))^2 < 1")

    # 5B(1): Exact convexity of h''(p) = 1/p + 1/(1-p) => h''(p*+t) + h''(p*-t) > 2*h''(p*) algebraically!
    # Exact algebraic identity:
    #   h''(p+t) + h''(p-t) - 2*h''(p)
    #   = 2*t^2 / (p*(p^2 - t^2)) + 2*t^2 / ((1-p)*((1-p)^2 - t^2)) > 0!
    for pstar, t in [(q(1, 5), q(1, 10)), (q(1, 5), q(3, 20)), (q(1, 10), q(1, 20)), (q(1, 3), q(1, 6))]:
        hpp = lambda x: qdiv(ONE, x) + qdiv(ONE, ONE - x)
        lhs = hpp(pstar + t) + hpp(pstar - t) - TWO * hpp(pstar)
        rhs = qdiv(TWO * t * t, pstar * (pstar * pstar - t * t)) + qdiv(
            TWO * t * t, (ONE - pstar) * ((ONE - pstar) * (ONE - pstar) - t * t)
        )
        v.check_eq(lhs, rhs, "5B(1) exact rational midpoint-convexity identity for h''")
        v.check(lhs > ZERO, "5B(1) strict positivity proves global EG decrease up to 2/(p*(1-p*))")

    # 5B(2): Strict separation of KL Fejer non-monotonicity vs global objective monotonicity inside (8, 2/(p*(1-p*)))
    for pstar, p0, p1 in [
        (q(1, 5), q(9, 20), q(1, 22)),
        (q(1, 5), q(9, 20), q(1, 25)),
        (q(1, 10), q(7, 20), q(1, 200)),
    ]:
        # Exact ratio exp(u0 - u1) = (p0/(1-p0)) / (p1/(1-p1))
        ratio_u = qdiv(p0 * (ONE - p1), (ONE - p0) * p1)
        du_lo, du_hi = ln_bounds(ratio_u, terms=20)
        etaA_lo = qdiv(du_lo, p0 - pstar)
        etaA_hi = qdiv(du_hi, p0 - pstar)
        lim_local = qdiv(TWO, pstar * (ONE - pstar))
        v.check(etaA_lo > q(8), "5B(2) witness strictly above global Pinsker limit 8")
        v.check(etaA_hi < lim_local, "5B(2) witness strictly below local/global objective limit 2/(p*(1-p*))")
        # Objective strictly decreases:
        f0 = (p0 - pstar) * (p0 - pstar)
        f1 = (p1 - pstar) * (p1 - pstar)
        v.check(f1 < f0, "5B(2) strict 1-step objective decrease f(p1) < f(p0)")
        # KL Fejer divergence strictly INCREASES:
        kl0_lo, kl0_hi = kl_binary_bounds(pstar, p0, terms=20)
        kl1_lo, kl1_hi = kl_binary_bounds(pstar, p1, terms=20)
        v.check(kl1_lo > kl0_hi, "5B(2) strict KL Fejer violation KL(p*||p1) > KL(p*||p0) certified over Q")


# ============================================================================
# Section 6: AST Zero-Float Audit, Prior-Art Schema Validator & Negative Controls
# ============================================================================

def verify_section_6_hygiene_and_negatives(v):
    v.begin("sec6_ast_schema_and_negative_controls")
    here = os.path.dirname(os.path.abspath(__file__))

    # 1. AST self-audit of verify.py
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=self_path)
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {("fractions", "Fraction"), ("urllib.parse", "urlsplit")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                v.check(alias.name in allowed_imports, "Allowlisted import: " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            v.check(node.level == 0, "Absolute import only")
            for alias in node.names:
                v.check((node.module, alias.name) in allowed_from, "Allowlisted from-import")
        elif isinstance(node, ast.Assert):
            v.check(False, "Assert statements are forbidden")
        elif isinstance(node, ast.Div):
            v.check(False, "True division `/` is forbidden")
        elif isinstance(node, ast.Pow):
            v.check(False, "Power operator `**` is forbidden")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (float, complex)):
                v.check(False, "Float/complex literal is forbidden")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
                v.check(False, "float()/complex() calls are forbidden")
    v.check(True, "AST zero-float / allowlist / -O-safe audit passed")

    # 2. Strict UTF-8 JSON parse of prior-art.json + reusable validate_prior_art_schema(pa)
    pa_path = os.path.join(here, "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        pa_raw = fh.read()

    def reject_dups(pairs):
        obj = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON key: " + key)
            obj[key] = val
        return obj

    def reject_float(tok):
        raise ValueError("Float token forbidden in JSON: " + tok)

    def reject_const(tok):
        raise ValueError("Nonfinite JSON constant forbidden: " + tok)

    pa = json.loads(
        pa_raw,
        object_pairs_hook=reject_dups,
        parse_float=reject_float,
        parse_constant=reject_const,
    )
    v.check(validate_prior_art_schema(pa), "prior-art.json passes strict validate_prior_art_schema")

    # 3. Required negative controls on validate_prior_art_schema(pa)
    def expect_schema_reject(mutated, label):
        rejected = False
        try:
            validate_prior_art_schema(mutated)
        except VerificationError:
            rejected = True
        v.check(rejected, "Schema negative control rejected: " + label)

    def clone_pa():
        return json.loads(pa_raw)

    # (nc1) Missing unresolved_gaps
    m1 = clone_pa()
    del m1["unresolved_gaps"]
    expect_schema_reject(m1, "missing unresolved_gaps")

    # (nc2) Invented theorem key
    m2 = clone_pa()
    m2["per_theorem_novelty"]["theorem_99_invented"] = {
        "classification": "NOVEL",
        "overlap_summary": "Dummy overlap summary long enough.",
        "novel_contribution": "Dummy novel contribution long enough.",
    }
    expect_schema_reject(m2, "invented theorem key")

    # (nc3) Duplicate evidence ID
    m3 = clone_pa()
    m3["evidence"][1]["id"] = m3["evidence"][0]["id"]
    expect_schema_reject(m3, "duplicate evidence ID")

    # (nc4) Bare "https://" URL
    m4 = clone_pa()
    m4["evidence"][0]["url"] = "https://"
    expect_schema_reject(m4, "bare https:// URL")

    # (nc5) Userinfo empty-host "https://a.b@/paper"
    m5 = clone_pa()
    m5["evidence"][0]["url"] = "https://a.b@/paper"
    expect_schema_reject(m5, "userinfo empty-host https://a.b@/paper")

    # (nc6) Missing venue (remove all venue E records)
    m6 = clone_pa()
    m6["evidence"] = [rec for rec in m6["evidence"] if rec.get("venue") != "E"]
    expect_schema_reject(m6, "missing venue E")

    # (nc7) Unverified quote field rejected (direct, nested inside evidence, and attached to anchor)
    m7 = clone_pa()
    m7["evidence"][0]["quote"] = "Fabricated quote"
    expect_schema_reject(m7, "forbidden unverified quote field")

    m7b = clone_pa()
    m7b["evidence"][0]["nested"] = {"deep": [{"quote": "Hidden quote"}]}
    expect_schema_reject(m7b, "nested forbidden quote field inside evidence")

    m7c = clone_pa()
    m7c["primary_anchors"][0]["quote"] = "Anchor quote"
    expect_schema_reject(m7c, "forbidden quote field on primary_anchor")

    # (nc8) Invalid calendar dates & non-ASCII digits
    for bad_date, dlabel in [
        ("2026-02-30", "invalid Gregorian 2026-02-30"),
        ("2026-02-29", "non-leap 2026-02-29"),
        ("2026-\u00b91-01", "non-ASCII digit in date"),
    ]:
        md = clone_pa()
        md["sweep_date"] = bad_date
        expect_schema_reject(md, dlabel)

    # (nc9) Malformed URLs (invalid host char, nonnumeric/empty port, NUL, non-ASCII, bad %XX, brackets, angle brackets)
    for bad_url, ulabel in [
        ("https://bad_host.example/paper", "invalid hostname char underscore"),
        ("https://example.com:abc/paper", "nonnumeric port"),
        ("https://example.com:/paper", "empty port"),
        ("https://example.com/a\x00b", "NUL byte in URL path"),
        ("https://example.com/\u00e9", "non-ASCII path"),
        ("https://example.com/%ZZ", "malformed percent escape"),
        ("https://\u212a.example/paper", "Kelvin-sign host"),
        ("https://[v1.foo]/paper", "IPvFuture bracketed host"),
        ("https://[example.com]/", "bracketed domain ValueError guard"),
        ("https://[::1", "unclosed bracket ValueError guard"),
        ("https://example.com/<x>", "unescaped angle brackets"),
        ("https://example.com/[x]", "raw square brackets in URL path"),
    ]:
        mu_obj = clone_pa()
        mu_obj["evidence"][0]["url"] = bad_url
        expect_schema_reject(mu_obj, ulabel)

    # (nc10) Valid mixed-case host + explicit port + valid %20 escape accepted
    v.check(
        validate_https_url("https://ArXiv.org:443/abs/1906.02486?q=a%20b"),
        "Valid HTTPS URL with mixed-case host, port, and %20 accepted",
    )

    # (nc11) Invalid required metadata types, duplicate primary anchors, and unhashable classification
    m_slug = clone_pa()
    m_slug["problem_slug"] = 123
    expect_schema_reject(m_slug, "non-string problem_slug")

    m_em = clone_pa()
    m_em["exact_match"] = "false"
    expect_schema_reject(m_em, "non-bool exact_match")

    m_dup_anc = clone_pa()
    m_dup_anc["primary_anchors"][1]["id"] = m_dup_anc["primary_anchors"][0]["id"]
    expect_schema_reject(m_dup_anc, "duplicate primary_anchor id")

    m_unhash = clone_pa()
    m_unhash["per_theorem_novelty"][EXPECTED_THEOREM_KEYS[0]]["classification"] = ["NOVEL"]
    expect_schema_reject(m_unhash, "unhashable classification raises VerificationError not TypeError")

    m_doi = clone_pa()
    m_doi["primary_anchors"][1]["doi"] = []
    expect_schema_reject(m_doi, "non-string primary_anchor doi")

    m_oa = clone_pa()
    m_oa["primary_anchors"][1]["openalex_id"] = {}
    expect_schema_reject(m_oa, "non-string primary_anchor openalex_id")

    m_cit = clone_pa()
    m_cit["primary_anchors"][1]["openalex_citations_verified_2026_12_07"] = "many"
    expect_schema_reject(m_cit, "non-int primary_anchor citation count")

    # 4. Mathematical fail-closed negative controls
    # (a) LDL^T rejects indefinite, asymmetric, and strict-singular matrices
    ok_indef, _, _, _ = ldlt_certificate([[ONE, TWO], [TWO, ONE]], strict=False)
    ok_asym, _, _, _ = ldlt_certificate([[ONE, ONE], [ZERO, ONE]], strict=False)
    ok_sing_pd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=True)
    ok_sing_psd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=False)
    v.check(not ok_indef, "Math negative control: LDL^T rejects indefinite matrix")
    v.check(not ok_asym, "Math negative control: LDL^T rejects asymmetric matrix")
    v.check((not ok_sing_pd) and ok_sing_psd, "Math negative control: strict LDL^T rejects singular PSD")

    # (b) Theorem 1B(1) PEP Gram matrix MUST fail if we claim contraction tighter than rho^2!
    L_b, mu_b, eta_b = ONE, q(1, 2), ONE
    rho_fake = q(1, 2) - q(1, 100)
    lam_b = qdiv(TWO * eta_b * (ONE - eta_b * mu_b) * (L_b + mu_b), L_b - mu_b)
    M_bad_1b = [
        [rho_fake * rho_fake - ONE + qdiv(lam_b * mu_b * L_b, L_b + mu_b), eta_b - qdiv(lam_b, TWO)],
        [eta_b - qdiv(lam_b, TWO), qdiv(lam_b, L_b + mu_b) - eta_b * eta_b],
    ]
    ok_1b_bad, _, _, _ = ldlt_certificate(M_bad_1b, strict=False)
    v.check(not ok_1b_bad, "Math negative control: Theorem 1B LDL^T rejects fake rate < (1-eta*mu)^2")

    # (c) Theorem 1B(2) T=1 Gram matrix MUST fail if we claim factor 3 + 1/100 instead of 3!
    # Equivalently reducing d^2 coefficient from 1/2 to 1/2 - 1/100 breaks PSD!
    M_t1_bad = [
        [q(49, 100), q(-1, 2), -ONE],
        [q(-1, 2), ONE, q(1, 2)],
        [-ONE, q(1, 2), q(5, 2)],
    ]
    ok_t1_bad, _, _, _ = ldlt_certificate(M_t1_bad, strict=False)
    v.check(not ok_t1_bad, "Math negative control: T=1 LDL^T rejects tighter-than-1/6 constant")

    # (d) Strict JSON parser MUST reject duplicate keys, float tokens, NaN, and Infinity
    for bad_json in ('{"a": 1, "a": 2}', '{"a": 1.5}', '{"a": NaN}', '{"a": Infinity}'):
        rejected = False
        try:
            json.loads(
                bad_json,
                object_pairs_hook=reject_dups,
                parse_float=reject_float,
                parse_constant=reject_const,
            )
        except ValueError:
            rejected = True
        v.check(rejected, "Strict JSON negative control rejects " + bad_json)


EXPECTED_COUNTS = {
    "sec1_theorem1_equivalence_and_two_sided_separations": 409,
    "sec2_theorem2_bregman_relative_smoothness_and_bwda": 198,
    "sec3_theorem3_harmonic_laws_and_da_energy": 705,
    "sec4_theorem4_rda_vs_proxmd_support_transitions": 442,
    "sec5_theorem5_entropic_eg_simplex_phase_diagram": 52,
    "sec6_ast_schema_and_negative_controls": 51,
}


def main():
    v = Verifier()
    verify_section_1_theorem1(v)
    verify_section_2_theorem2(v)
    verify_section_3_theorem3(v)
    verify_section_4_theorem4(v)
    verify_section_5_theorem5(v)
    verify_section_6_hygiene_and_negatives(v)

    if v.counts != EXPECTED_COUNTS:
        raise VerificationError(
            "Section count mismatch: got " + str(v.counts) + " vs expected " + str(EXPECTED_COUNTS)
        )

    total = sum(v.counts.values())
    print("ALL EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED")
    for sec, cnt in v.counts.items():
        print("  " + sec + ": " + str(cnt))
    print("  TOTAL: " + str(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
