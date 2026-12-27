#!/usr/bin/env python3
"""
Independent, zero-dependency, pure Python 3 stdlib fixed-point integer interval verifier
for the 240-decimal-place rational lower bound on C_21c (de Bruijn-Newman constant of the
Davenport-Heilbronn function).

Zero third-party libraries (no flint, no mpmath, no float arithmetic in any bound).
Every arithmetic and transcendental operation (pi, ln 2, sqrt, exp, sin, cos, sinh, cosh)
uses provably outward-rounded 1660-bit fixed-point integer intervals with analytic
remainder bounds. Passes identically under `python3 -O` (zero assert statements).
Includes strict JSON parsing (rejecting floats, constants, duplicate keys), directed
decimal formatting, and 12/12 targeted negative controls.
"""

import copy
import json
import math
import re
import sys
import time
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction

BITS = 1660
SCALE = 1 << BITS
GUARD = 64

PRIOR_RECORD = Fraction(
    "230607361896454609860659507485535027597918436770159633845891238585085722604652798531080245854305543741662285472855001218"
) / (10**120)

REQUIRED_DECIMALS = 240


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"INTIV CHECK FAILED [{code}]: {msg}")


def parse_strict_json(raw: str) -> dict:
    def bad_float(tok: str):
        raise RuntimeError(f"INTIV CHECK FAILED [JSON_FLOAT]: float token disallowed: {tok}")

    def bad_const(tok: str):
        raise RuntimeError(f"INTIV CHECK FAILED [JSON_CONST]: nonstandard constant disallowed: {tok}")

    def no_dups(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise RuntimeError(f"INTIV CHECK FAILED [JSON_DUP_KEY]: duplicate JSON key {k!r}")
            d[k] = v
        return d

    parsed = json.loads(raw, parse_float=bad_float, parse_constant=bad_const, object_pairs_hook=no_dups)
    require(isinstance(parsed, dict), "JSON_TYPE", "top-level JSON must be an object")
    return parsed


def scan_no_floats(node, loc="root") -> None:
    if isinstance(node, float):
        raise RuntimeError(f"INTIV CHECK FAILED [JSON_FLOAT]: float literal disallowed at {loc}")
    if isinstance(node, dict):
        for k, v in node.items():
            scan_no_floats(v, f"{loc}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            scan_no_floats(v, f"{loc}[{i}]")


def is_pos_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def parse_pos_int_str(s: str, label: str) -> int:
    require(isinstance(s, str) and s.isascii() and s.isdigit(), "INT_STR", f"{label} must be an ASCII digit string")
    v = int(s)
    require(v > 0, "INT_POS", f"{label} must be strictly positive")
    return v


def format_exact_decimal(num: int, pow10: int) -> str:
    q, rem = divmod(num, 10**pow10)
    return f"{q}.{str(rem).zfill(pow10)}"


# --- Exact outward-rounded fixed-point integer interval primitives ---
# An interval (lo, hi) represents [lo / 2^BITS, hi / 2^BITS] with lo <= hi.

def fdiv(p: int, q: int) -> int:
    require(q != 0, "DIV_ZERO", "integer division by zero")
    if q < 0:
        p, q = -p, -q
    return p // q


def cdiv(p: int, q: int) -> int:
    require(q != 0, "DIV_ZERO", "integer division by zero")
    if q < 0:
        p, q = -p, -q
    return -((-p) // q)


def iv_from_int(n: int) -> tuple[int, int]:
    v = n << BITS
    return (v, v)


def iv_from_frac(num: int, den: int) -> tuple[int, int]:
    require(den > 0, "FRAC_DEN", "denominator must be > 0")
    return (fdiv(num << BITS, den), cdiv(num << BITS, den))


def iv_add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] - b[1], a[1] - b[0])


def iv_neg(a: tuple[int, int]) -> tuple[int, int]:
    return (-a[1], -a[0])


def iv_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = min(p1, p2, p3, p4) >> BITS
    hi = (max(p1, p2, p3, p4) + SCALE - 1) >> BITS
    return (lo, hi)


def iv_mul_int(a: tuple[int, int], n: int) -> tuple[int, int]:
    if n >= 0:
        return (a[0] * n, a[1] * n)
    return (a[1] * n, a[0] * n)


def iv_div_int(a: tuple[int, int], n: int) -> tuple[int, int]:
    require(n != 0, "DIV_ZERO", "division by zero")
    if n > 0:
        return (fdiv(a[0], n), cdiv(a[1], n))
    return (fdiv(a[1], n), cdiv(a[0], n))


def iv_div(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    require(b[0] > 0 or b[1] < 0, "DIV_ZERO", "interval denominator contains zero")
    lo = min(fdiv(p << BITS, q) for p in a for q in b)
    hi = max(cdiv(p << BITS, q) for p in a for q in b)
    return (lo, hi)


def iv_sqrt(a: tuple[int, int]) -> tuple[int, int]:
    require(a[0] >= 0, "SQRT_NEG", "sqrt argument lower bound < 0")
    lo = math.isqrt(a[0] << BITS)
    b_sh = a[1] << BITS
    h0 = math.isqrt(b_sh)
    hi = h0 if h0 * h0 == b_sh else h0 + 1
    return (lo, hi)


def iv_pow_int(a: tuple[int, int], m: int) -> tuple[int, int]:
    require(isinstance(m, int) and not isinstance(m, bool) and m >= 0, "POW_NEG", "exponent must be a nonnegative int")
    if m == 0:
        return (SCALE, SCALE)
    if m == 1:
        return a
    if m == 2:
        return iv_mul(a, a)
    res = (SCALE, SCALE)
    for _ in range(m):
        res = iv_mul(res, a)
    return res


def iv_rshift(a: tuple[int, int], k: int) -> tuple[int, int]:
    if k == 0:
        return a
    if k > 0:
        mask = (1 << k) - 1
        return (a[0] >> k, (a[1] + mask) >> k)
    return (a[0] << (-k), a[1] << (-k))


def iv_abs(a: tuple[int, int]) -> tuple[int, int]:
    if a[0] >= 0:
        return a
    if a[1] <= 0:
        return (-a[1], -a[0])
    return (0, max(-a[0], a[1]))


def iv_upper_pt(a: tuple[int, int]) -> tuple[int, int]:
    return (a[1], a[1])


def iv_lower_pt(a: tuple[int, int]) -> tuple[int, int]:
    return (a[0], a[0])


# --- Rigorous transcendental constants (pi, ln 2) ---

def _atan_inv_int(m: int) -> tuple[int, int]:
    """Rigorous enclosure of atan(1/m) for integer m >= 5 via alternating series at BITS+GUARD."""
    s_g = 1 << (BITS + GUARD)
    m2 = m * m
    pow_m = m
    lo_g = 0
    hi_g = 0
    k = 0
    while True:
        denom = (2 * k + 1) * pow_m
        t_lo = s_g // denom
        t_hi = t_lo + 1
        if k % 2 == 0:
            lo_g += t_lo
            hi_g += t_hi
        else:
            lo_g -= t_hi
            hi_g -= t_lo
        if t_lo == 0 and k % 2 == 1:
            # Next term (even k+1) is positive and < 1/s_g; alternating remainder is in (0, 1/s_g)
            hi_g += 1
            break
        pow_m *= m2
        k += 1
    return (lo_g >> GUARD, (hi_g + (1 << GUARD) - 1) >> GUARD)


def compute_pi() -> tuple[int, int]:
    a5 = _atan_inv_int(5)
    a239 = _atan_inv_int(239)
    return iv_sub(iv_mul_int(a5, 16), iv_mul_int(a239, 4))


def compute_ln2() -> tuple[int, int]:
    """Rigorous enclosure of ln(2) = 2 * sum_{k>=0} 1 / ((2k+1) * 3^(2k+1))."""
    s_g = 1 << (BITS + GUARD)
    pow3 = 3
    lo_g = 0
    hi_g = 0
    k = 0
    while True:
        denom = (2 * k + 1) * pow3
        t_lo = (2 * s_g) // denom
        t_hi = t_lo + 1
        lo_g += t_lo
        hi_g += t_hi
        if t_lo == 0:
            # Geometric tail bounded by (9/8) * (2 / denom) < 2 / s_g
            hi_g += 2
            break
        pow3 *= 9
        k += 1
    return (lo_g >> GUARD, (hi_g + (1 << GUARD) - 1) >> GUARD)


PI_IV = compute_pi()
PI_HALF_IV = iv_rshift(PI_IV, 1)
LN2_IV = compute_ln2()
LN2_MID = (LN2_IV[0] + LN2_IV[1]) >> 1


# --- Rigorous exp, sinh, cosh, sin, cos ---

def _exp_pt(x: int) -> tuple[int, int]:
    """Provably outward-rounded enclosure of exp(x / 2^BITS) for exact integer x."""
    # For x <= -1200 * SCALE, exp(x / SCALE) < exp(-1200) < 2^-1731 < 2^-BITS
    if x <= -1200 * SCALE:
        return (0, 1)
    # Argument reduction: x = k * ln(2) + r
    k = (x + (LN2_MID >> 1)) // LN2_MID if x >= 0 else -((-x + (LN2_MID >> 1)) // LN2_MID)
    r = iv_sub((x, x), iv_mul_int(LN2_IV, k))
    # Halve r by m = 8 bits so |r_red| < 1/128
    m = 8
    r_red = iv_rshift(r, m)
    require(max(abs(r_red[0]), abs(r_red[1])) < (SCALE >> 7), "EXP_RANGE", "exp reduced argument out of range")

    # Taylor series sum_{j=0}^{140} r_red^j / j!
    # Remainder <= (1/128)^141 / (141! * (1 - 1/128)) < 2^-1790 << 2^-1660 = 1 ULP
    acc = (SCALE, SCALE)
    term = (SCALE, SCALE)
    for j in range(1, 141):
        term = iv_div_int(iv_mul(term, r_red), j)
        acc = iv_add(acc, term)
    acc = (acc[0] - 1, acc[1] + 1)

    for _ in range(m):
        acc = iv_mul(acc, acc)
    return iv_rshift(acc, -k)


def iv_exp(a: tuple[int, int]) -> tuple[int, int]:
    lo = _exp_pt(a[0])[0]
    hi = _exp_pt(a[1])[1]
    return (lo, hi)


def iv_cosh_sinh(a: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    ep = iv_exp(a)
    em = iv_exp(iv_neg(a))
    ch = iv_rshift(iv_add(ep, em), 1)
    sh = iv_rshift(iv_sub(ep, em), 1)
    return ch, sh


def iv_sincos(a: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    """Provably outward-rounded enclosures of (sin(a), cos(a)) for real interval a."""
    mid = (a[0] + a[1]) >> 1
    pih_mid = (PI_HALF_IV[0] + PI_HALF_IV[1]) >> 1
    q = (mid + (pih_mid >> 1)) // pih_mid if mid >= 0 else -((-mid + (pih_mid >> 1)) // pih_mid)
    r = iv_sub(a, iv_mul_int(PI_HALF_IV, q))

    # Halve r by m = 6 bits so |r_red| < 1/32
    m = 6
    r_red = iv_rshift(r, m)
    require(max(abs(r_red[0]), abs(r_red[1])) < (SCALE >> 5), "TRIG_RANGE", "trig reduced argument out of range")

    r2 = iv_mul(r_red, r_red)
    # cos(r_red) = sum_{k=0}^{85} (-1)^k r_red^(2k) / (2k)!
    # sin(r_red) = sum_{k=0}^{85} (-1)^k r_red^(2k+1) / (2k+1)!
    # Remainder <= (1/32)^172 / 172! < 2^-1880 << 2^-1660 = 1 ULP
    c_acc = (SCALE, SCALE)
    s_acc = r_red
    c_term = (SCALE, SCALE)
    s_term = r_red
    for k in range(1, 86):
        c_term = iv_neg(iv_div_int(iv_mul(c_term, r2), (2 * k - 1) * (2 * k)))
        s_term = iv_neg(iv_div_int(iv_mul(s_term, r2), (2 * k) * (2 * k + 1)))
        c_acc = iv_add(c_acc, c_term)
        s_acc = iv_add(s_acc, s_term)
    c_acc = (c_acc[0] - 1, c_acc[1] + 1)
    s_acc = (s_acc[0] - 1, s_acc[1] + 1)

    for _ in range(m):
        # sin(2t) = 2 sin(t) cos(t), cos(2t) = 2 cos^2(t) - 1
        s_new = iv_rshift(iv_mul(s_acc, c_acc), -1)
        c_new = iv_sub(iv_rshift(iv_mul(c_acc, c_acc), -1), (SCALE, SCALE))
        s_acc, c_acc = s_new, c_new

    quad = q % 4
    if quad == 0:
        return s_acc, c_acc
    if quad == 1:
        return c_acc, iv_neg(s_acc)
    if quad == 2:
        return iv_neg(s_acc), iv_neg(c_acc)
    return iv_neg(c_acc), s_acc


def complex_cos(xr: tuple[int, int], yi: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    sx, cx = iv_sincos(xr)
    chy, shy = iv_cosh_sinh(yi)
    return iv_mul(cx, chy), iv_neg(iv_mul(sx, shy))


def complex_sin(xr: tuple[int, int], yi: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    sx, cx = iv_sincos(xr)
    chy, shy = iv_cosh_sinh(yi)
    return iv_mul(sx, chy), iv_mul(cx, shy)


def complex_abs(re: tuple[int, int], im: tuple[int, int]) -> tuple[int, int]:
    re_a = iv_abs(re)
    im_a = iv_abs(im)
    lo_sq = re_a[0] * re_a[0] + im_a[0] * im_a[0]
    hi_sq = re_a[1] * re_a[1] + im_a[1] * im_a[1]
    lo = math.isqrt(lo_sq)
    h0 = math.isqrt(hi_sq)
    hi = h0 if h0 * h0 == hi_sq else h0 + 1
    return (lo, hi)


def fmt_directed_iv(a: tuple[int, int], direction: str, sig: int = 6) -> str:
    """Provably directed decimal formatting for positive integer-interval endpoint."""
    pt = a[1] if direction == "up" else a[0]
    require(pt > 0, "FORMAT_SIGN", "fmt_directed_iv expects strictly positive bound")
    with localcontext() as lctx:
        lctx.prec = 520
        lctx.rounding = ROUND_CEILING if direction == "up" else ROUND_FLOOR
        exact_dec = Decimal(pt) / Decimal(SCALE)
    with localcontext() as lctx:
        lctx.prec = sig
        lctx.rounding = ROUND_CEILING if direction == "up" else ROUND_FLOOR
        rounded = +exact_dec
    # Exact rational soundness check against pt / SCALE
    r_frac = Fraction(rounded)
    pt_frac = Fraction(pt, SCALE)
    if direction == "up":
        require(r_frac >= pt_frac, "FORMAT_DIR", "Upward decimal formatting failed soundness check")
    else:
        require(r_frac <= pt_frac, "FORMAT_DIR", "Downward decimal formatting failed soundness check")
    return f"{rounded:.{sig - 1}e}"


def verify_certificate_intiv(cert: dict, verbose: bool = True) -> dict:
    t0_wall = time.time()

    scan_no_floats(cert)
    require(cert.get("constant") == "C_21c", "WRONG_CONSTANT", "constant must be C_21c")

    t0_n = parse_pos_int_str(cert["t0_num"], "t0_num")
    t0_p = cert["t0_den_pow10"]
    require(is_pos_int(t0_p) and t0_p == REQUIRED_DECIMALS, "WRONG_DECIMALS", f"t0_den_pow10 must equal {REQUIRED_DECIMALS}")
    require(cert.get("t0_decimal") == format_exact_decimal(t0_n, t0_p), "DECIMAL_MISMATCH", "t0_decimal string mismatch")

    t0_q = Fraction(t0_n, 10**t0_p)
    require(t0_q > PRIOR_RECORD, "STALE_RECORD", "t0 must strictly exceed prior 120-digit [Tir2026-21c-v2] record")

    x0_n = parse_pos_int_str(cert["x0_num"], "x0_num")
    x0_p = cert["x0_den_pow10"]
    y0_n = parse_pos_int_str(cert["y0_num"], "y0_num")
    y0_p = cert["y0_den_pow10"]
    r_n = parse_pos_int_str(cert["r_num"], "r_num")
    r_p = cert["r_den_pow10"]
    for nm, pw in [("x0_den_pow10", x0_p), ("y0_den_pow10", y0_p), ("r_den_pow10", r_p)]:
        require(is_pos_int(pw), "POW_INT", f"{nm} must be positive int")

    x0_q = Fraction(x0_n, 10**x0_p)
    y0_q = Fraction(y0_n, 10**y0_p)
    r_q = Fraction(r_n, 10**r_p)
    require(x0_q > r_q, "DISK_IMAG_AXIS", "Disk D(z0, r) not strictly in right half-plane")
    require(y0_q > r_q, "DISK_REAL_AXIS", "Disk D(z0, r) touches or crosses the real axis")

    qd = cert["quadrature"]
    require(isinstance(qd, dict), "QUAD_TYPE", "quadrature must be a dict")
    U_num, U_den = qd["U_num"], qd["U_den"]
    N, K = qd["N"], qd["K"]
    v0_num, v0_den = qd["v0_num"], qd["v0_den"]
    for nm, val in [("U_num", U_num), ("U_den", U_den), ("N", N), ("K", K), ("v0_num", v0_num), ("v0_den", v0_den)]:
        require(is_pos_int(val), "QUAD_INT", f"quadrature.{nm} must be positive int")
    require(Fraction(U_num, U_den) >= 2, "QUAD_U", "U must be >= 2")
    require(K >= 10 and N >= 10, "QUAD_KN", "K and N must be >= 10")

    c0 = iv_div_int(PI_IV, 5)
    rt5 = iv_sqrt(iv_from_int(5))
    kappa = iv_div(iv_sub(iv_sqrt(iv_sub(iv_from_int(10), iv_mul_int(rt5, 2))), iv_from_int(2)), iv_sub(rt5, iv_from_int(1)))
    require(kappa[0] > 0 and kappa[1] < SCALE, "KAPPA_RANGE", "kappa must lie strictly inside (0, 1)")
    coeff_mod5 = (iv_from_int(0), iv_from_int(1), kappa, iv_neg(kappa), iv_from_int(-1))

    t0_iv = iv_from_frac(t0_n, 10**t0_p)
    x0_iv = iv_from_frac(x0_n, 10**x0_p)
    y0_iv = iv_from_frac(y0_n, 10**y0_p)
    r_iv = iv_from_frac(r_n, 10**r_p)
    U_iv = iv_from_frac(U_num, U_den)
    h_iv = iv_div_int(U_iv, N)
    v0_iv = iv_from_frac(v0_num, v0_den)

    pi_over_8 = iv_rshift(PI_IV, 3)
    require(v0_iv[1] < pi_over_8[0], "INVALID_STRIP", "v0 must be strictly less than pi/8")
    _, sigma = iv_sincos(iv_mul_int(v0_iv, 4))
    require(sigma[0] > 0, "INVALID_STRIP", "cos(4*v0) must be strictly positive")

    X_bnd = iv_upper_pt(iv_add(x0_iv, r_iv))
    Y_bnd = iv_upper_pt(iv_add(y0_iv, r_iv))

    # Lemma 1: Theta truncation error
    kp1 = iv_from_int(K + 1)
    kp2 = iv_from_int(K + 2)
    require(iv_mul_int(iv_mul(c0, iv_from_int((K + 1) * (K + 1))), 4)[0] > 3 * SCALE, "LEMMA1_MONO", "4*c0*(K+1)^2 > 3 failed")
    rho_iv = iv_mul(iv_div(kp2, kp1), iv_exp(iv_neg(iv_mul_int(c0, 2 * K + 3))))
    require(rho_iv[1] < SCALE, "LEMMA1_RATIO", "rho_K >= 1")
    E_th_sup = iv_upper_pt(iv_div(iv_mul_int(iv_exp(iv_neg(iv_mul_int(c0, (K + 1) * (K + 1)))), 8 * (K + 1)), iv_sub(iv_from_int(1), rho_iv)))

    # Lemma 2: Discrete tail error
    c0_e4U = iv_mul(c0, iv_exp(iv_mul_int(U_iv, 4)))
    r_tail = iv_mul_int(iv_exp(iv_neg(iv_mul_int(c0_e4U, 3))), 2)
    require(r_tail[1] < SCALE, "LEMMA2_RATIO", "2*exp(-3*c0*exp(4U)) >= 1")
    C_tail = iv_upper_pt(iv_div(iv_from_int(8), iv_sub(iv_from_int(1), r_tail)))
    require(iv_sub(iv_mul_int(c0_e4U, 16), iv_mul_int(t0_iv, 2))[0] > 0, "LEMMA2_CONV", "16*c0*exp(4U) > 2*t0 failed")

    # Lemma 3: Poisson quadrature error
    A0 = iv_mul(sigma, c0)
    require(A0[0] > 0, "LEMMA3_A0", "A0 <= 0")
    e_const = iv_exp(iv_from_int(1))
    S_strip = iv_upper_pt(iv_add(iv_div(iv_from_int(2), iv_sqrt(iv_mul(A0, e_const))), iv_div(iv_from_int(1), A0)))
    u1 = iv_from_int(2)
    e8 = iv_exp(iv_from_int(8))
    require(iv_sub(iv_mul_int(iv_mul(A0, e8), 8), iv_mul_int(t0_iv, 2))[0] > 0, "LEMMA3_CONV", "8*A0*exp(8) > 2*t0 failed")
    p_den = iv_sub(iv_exp(iv_div(iv_mul_int(iv_mul(PI_IV, v0_iv), 2), h_iv)), iv_from_int(1))
    require(p_den[0] > 0, "LEMMA3_DEN", "Poisson denominator <= 0")

    YU = iv_mul(Y_bnd, U_iv)
    ch_YU, _ = iv_cosh_sinh(YU)
    t0_U2 = iv_mul(t0_iv, iv_mul(U_iv, U_iv))
    exp_t0U2 = iv_exp(t0_U2)
    U_plus_half_h = iv_add(U_iv, iv_rshift(h_iv, 1))
    u1_sq_plus_v0_sq = iv_add(iv_from_int(4), iv_mul(v0_iv, v0_iv))
    rad_u1 = iv_sqrt(u1_sq_plus_v0_sq)
    three_plus_Y = iv_add(iv_from_int(3), Y_bnd)
    t0_u1sq_plus = iv_add(iv_mul_int(t0_iv, 4), iv_mul_int(three_plus_Y, 2))
    prefac_q = iv_upper_pt(
        iv_div(
            iv_mul_int(iv_mul(S_strip, iv_exp(iv_sub(iv_mul(X_bnd, v0_iv), iv_mul(t0_iv, iv_mul(v0_iv, v0_iv))))), 16),
            p_den,
        )
    )

    err_tot = {}
    for m in (0, 1, 2):
        Um = iv_pow_int(U_iv, m)
        e_th = iv_upper_pt(iv_mul(iv_mul(iv_mul(E_th_sup, U_plus_half_h), Um), iv_mul(exp_t0U2, ch_YU)))

        al_m = iv_lower_pt(
            iv_sub(
                iv_sub(
                    iv_sub(iv_sub(iv_mul_int(c0_e4U, 4), iv_mul_int(iv_mul(t0_iv, U_iv), 2)), iv_from_int(3)),
                    Y_bnd,
                ),
                iv_div(iv_from_int(m), U_iv),
            )
        )
        require(al_m[0] > 0, "LEMMA2_ALPHA", f"alpha_{m} <= 0")
        fm_U = iv_upper_pt(
            iv_mul(
                iv_mul(iv_mul(C_tail, Um), ch_YU),
                iv_exp(iv_sub(iv_add(t0_U2, iv_mul_int(U_iv, 3)), c0_e4U)),
            )
        )
        q_step = iv_exp(iv_neg(iv_mul(al_m, h_iv)))
        require(q_step[1] < SCALE, "LEMMA2_STEP", f"exp(-alpha_{m}*h) >= 1")
        e_di = iv_upper_pt(iv_div(iv_mul(iv_mul(h_iv, fm_U), q_step), iv_sub(iv_from_int(1), q_step)))

        rad_m = iv_pow_int(rad_u1, m)
        part1 = iv_upper_pt(iv_mul(iv_mul_int(rad_m, 2), iv_exp(iv_sub(t0_u1sq_plus, iv_rshift(A0, 1)))))
        be_m = iv_lower_pt(
            iv_sub(
                iv_sub(
                    iv_sub(iv_mul_int(iv_mul(A0, e8), 2), iv_mul_int(t0_iv, 4)),
                    three_plus_Y,
                ),
                iv_div_int(iv_from_int(m), 2),
            )
        )
        require(be_m[0] > 0, "LEMMA3_BETA", f"beta_{m} <= 0")
        at_u1 = iv_upper_pt(iv_mul(rad_m, iv_exp(iv_sub(t0_u1sq_plus, iv_mul(iv_rshift(A0, 1), e8)))))
        part2 = iv_upper_pt(iv_div(at_u1, be_m))
        e_qu = iv_upper_pt(iv_mul(prefac_q, iv_add(part1, part2)))

        err_tot[m] = iv_upper_pt(iv_add(iv_add(e_th, e_di), e_qu))

    # Evaluate T_N^(0)(z0), T_N^(1)(z0), T_N^(2)(Z_box)
    x_box = (iv_sub(x0_iv, r_iv)[0], iv_add(x0_iv, r_iv)[1])
    y_box = (iv_sub(y0_iv, r_iv)[0], iv_add(y0_iv, r_iv)[1])

    T0_re = (0, 0)
    T0_im = (0, 0)
    T1_re = (0, 0)
    T1_im = (0, 0)
    T2_re = (0, 0)
    T2_im = (0, 0)

    for j in range(N + 1):
        u_j = iv_mul_int(h_iv, j)
        cu = iv_mul(c0, iv_exp(iv_mul_int(u_j, 4)))
        th_sum = (0, 0)
        for n in range(1, K + 1):
            r5 = n % 5
            if r5 != 0:
                term_e = iv_exp(iv_neg(iv_mul_int(cu, n * n)))
                th_sum = iv_add(th_sum, iv_mul(iv_mul_int(coeff_mod5[r5], n), term_e))
        wj = iv_rshift(h_iv, 1) if j == 0 else h_iv
        u2 = iv_mul(u_j, u_j)
        w_phi_e = iv_mul(iv_mul_int(wj, 8), iv_mul(iv_exp(iv_add(iv_mul_int(u_j, 3), iv_mul(t0_iv, u2))), th_sum))

        xu0 = iv_mul(x0_iv, u_j)
        yu0 = iv_mul(y0_iv, u_j)
        c0_re, c0_im = complex_cos(xu0, yu0)
        s0_re, s0_im = complex_sin(xu0, yu0)

        T0_re = iv_add(T0_re, iv_mul(w_phi_e, c0_re))
        T0_im = iv_add(T0_im, iv_mul(w_phi_e, c0_im))

        wu = iv_mul(w_phi_e, u_j)
        T1_re = iv_sub(T1_re, iv_mul(wu, s0_re))
        T1_im = iv_sub(T1_im, iv_mul(wu, s0_im))

        xub = iv_mul(x_box, u_j)
        yub = iv_mul(y_box, u_j)
        cb_re, cb_im = complex_cos(xub, yub)
        wu2 = iv_mul(w_phi_e, u2)
        T2_re = iv_sub(T2_re, iv_mul(wu2, cb_re))
        T2_im = iv_sub(T2_im, iv_mul(wu2, cb_im))

    H0_hi = iv_upper_pt(iv_add(complex_abs(T0_re, T0_im), err_tot[0]))
    H1_lo = iv_lower_pt(iv_sub(complex_abs(T1_re, T1_im), err_tot[1]))
    require(H1_lo[0] > 0, "DERIV_NOT_POS", "|H'(z0)| lower bound is not strictly positive")

    M2_hi = iv_upper_pt(iv_add(complex_abs(T2_re, T2_im), err_tot[2]))

    lhs_hi = iv_upper_pt(iv_add(H0_hi, iv_rshift(iv_mul(M2_hi, iv_mul(r_iv, r_iv)), 1)))
    rhs_lo = iv_lower_pt(iv_mul(H1_lo, r_iv))
    require(lhs_hi[1] < rhs_lo[0], "ROUCHE_FAIL", f"Rouche check FAILED: LHS={fmt_directed_iv(lhs_hi, 'up')} >= RHS={fmt_directed_iv(rhs_lo, 'down')}")

    margin_lo = iv_lower_pt(iv_div(rhs_lo, lhs_hi))
    elapsed = time.time() - t0_wall

    if verbose:
        print(f"[intiv] PASS in {elapsed:.3f}s (precision={BITS} bits, zero external deps)")
        print(f"  t0 (240d)  = {cert['t0_decimal']}")
        print(f"  y0 / r     >= {fmt_directed_iv(iv_div(y0_iv, r_iv), 'down', 6)} (strictly in upper half-plane)")
        print(f"  E_tot[0]   <= {fmt_directed_iv(err_tot[0], 'up')}")
        print(f"  E_tot[1]   <= {fmt_directed_iv(err_tot[1], 'up')}")
        print(f"  E_tot[2]   <= {fmt_directed_iv(err_tot[2], 'up')}")
        print(f"  |H(z0)|    <= {fmt_directed_iv(H0_hi, 'up')}")
        print(f"  |H'(z0)|   >= {fmt_directed_iv(H1_lo, 'down')}")
        print(f"  M2         <= {fmt_directed_iv(M2_hi, 'up')}")
        print(f"  Rouche LHS <= {fmt_directed_iv(lhs_hi, 'up')}")
        print(f"  Rouche RHS >= {fmt_directed_iv(rhs_lo, 'down')}")
        print(f"  Margin     >= {fmt_directed_iv(margin_lo, 'down', 6)}x")

    return {"elapsed": elapsed}


def run_negative_controls(raw_json: str, base_cert: dict) -> None:
    rejected = 0
    total = 0

    raw_f = re.sub(r'("U_den"\s*:\s*)\d+', r'\g<1>1.0', raw_json, count=1)
    raw_df = re.sub(r'("U_num"\s*:\s*\d+)', r'"U_num": 0.5, \1', raw_json, count=1)
    raw_di = re.sub(r'("U_num"\s*:\s*\d+)', r'\1, "U_num": 2', raw_json, count=1)
    require(raw_f != raw_json and raw_df != raw_json and raw_di != raw_json, "NEG_CTRL_SETUP", "Raw JSON mutation failed")
    raw_cases = [
        ("raw_json_float", raw_f, "JSON_FLOAT"),
        ("raw_json_dup_key", raw_df, "JSON_FLOAT"),
        ("raw_json_dup_int_key", raw_di, "JSON_DUP_KEY"),
    ]
    for name, bad_raw, tag in raw_cases:
        total += 1
        try:
            parsed = parse_strict_json(bad_raw)
            verify_certificate_intiv(parsed, verbose=False)
        except RuntimeError as exc:
            require(f"[{tag}]" in str(exc), "NEG_CTRL_WRONG_TAG", f"{name} raised {exc} without [{tag}]")
            rejected += 1
            print(f"  [NEG-CTRL REJECTED] {name}: {exc}")
        else:
            raise RuntimeError(f"NEGATIVE CONTROL FAILED TO REJECT: {name}")

    c_const = copy.deepcopy(base_cert)
    c_const["constant"] = "C_21a"

    c_pow = copy.deepcopy(base_cert)
    c_pow["t0_num"] = "230607361896454609860659507485535027597918436770159633845891238585085722604652798531080245854305543741662285472855001218"
    c_pow["t0_den_pow10"] = 120
    c_pow["t0_decimal"] = "0." + c_pow["t0_num"]

    c_stale = copy.deepcopy(base_cert)
    stale_s = "230607361896454609860659507485535027597918436770159633845891238585085722604652798531080245854305543741662285472855001218" + ("0" * 120)
    c_stale["t0_num"] = stale_s
    c_stale["t0_decimal"] = format_exact_decimal(int(stale_s), REQUIRED_DECIMALS)

    c_dec = copy.deepcopy(base_cert)
    ld = c_dec["t0_decimal"][-1]
    c_dec["t0_decimal"] = c_dec["t0_decimal"][:-1] + ("1" if ld == "0" else "0")

    c_disk = copy.deepcopy(base_cert)
    c_disk["r_num"] = base_cert["y0_num"]
    c_disk["r_den_pow10"] = base_cert["y0_den_pow10"]

    c_bump = copy.deepcopy(base_cert)
    nb = int(c_bump["t0_num"]) + 1
    c_bump["t0_num"] = str(nb)
    c_bump["t0_decimal"] = format_exact_decimal(nb, REQUIRED_DECIMALS)

    c_shift = copy.deepcopy(base_cert)
    r_q = Fraction(int(base_cert["r_num"]), 10 ** base_cert["r_den_pow10"])
    x_new = Fraction(int(base_cert["x0_num"]), 10 ** base_cert["x0_den_pow10"]) + 10000 * r_q
    c_shift["x0_num"] = str(int(x_new * (10 ** base_cert["x0_den_pow10"])))

    c_strip = copy.deepcopy(base_cert)
    c_strip["quadrature"]["v0_num"] = 1
    c_strip["quadrature"]["v0_den"] = 2

    c_lown = copy.deepcopy(base_cert)
    c_lown["quadrature"]["N"] = 200

    cert_cases = [
        ("wrong_constant", c_const, "WRONG_CONSTANT"),
        ("wrong_t0_den_pow10", c_pow, "WRONG_DECIMALS"),
        ("stale_t0_record", c_stale, "STALE_RECORD"),
        ("t0_decimal_mismatch", c_dec, "DECIMAL_MISMATCH"),
        ("disk_touches_real_axis", c_disk, "DISK_REAL_AXIS"),
        ("t0_bumped_1ulp_rouche_fail", c_bump, "ROUCHE_FAIL"),
        ("shifted_x0_center", c_shift, "ROUCHE_FAIL"),
        ("invalid_strip_v0", c_strip, "INVALID_STRIP"),
        ("insufficient_N", c_lown, "DERIV_NOT_POS"),
    ]
    for name, bad_cert, tag in cert_cases:
        total += 1
        try:
            verify_certificate_intiv(bad_cert, verbose=False)
        except RuntimeError as exc:
            require(f"[{tag}]" in str(exc), "NEG_CTRL_WRONG_TAG", f"{name} raised {exc} without [{tag}]")
            rejected += 1
            print(f"  [NEG-CTRL REJECTED] {name}: {exc}")
        else:
            raise RuntimeError(f"NEGATIVE CONTROL FAILED TO REJECT: {name}")

    require(rejected == total, "NEG_CTRL_COUNT", "Negative control count mismatch")
    print(f"[intiv] All {rejected}/{total} targeted negative controls rejected.")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "cert_c21c_240d.json"
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    cert = parse_strict_json(raw)
    verify_certificate_intiv(cert, verbose=True)
    run_negative_controls(raw, cert)


if __name__ == "__main__":
    main()
