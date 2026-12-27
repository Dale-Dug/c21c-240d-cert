#!/usr/bin/env python3
"""
Hardened python-flint (Arb/Acb) verifier for the 240-decimal-place rational lower bound
on C_21c (de Bruijn-Newman constant of the Davenport-Heilbronn function).

Passes identically under `python3 -O` (zero assert statements; all checks raise RuntimeError).
Features strict JSON parsing (rejecting floats, nonstandard constants, and duplicate keys),
directed decimal formatting for every printed inequality, and 11/11 targeted negative controls.
"""

import copy
import json
import re
import sys
import time
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction

import flint
from flint import arb, acb

PREV_RECORD = Fraction(
    "230607361896454609860659507485535027597918436770159633845891238585085722604652798531080245854305543741662285472855001218"
) / (10**120)

REQUIRED_DECIMALS = 240


def check(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED [{code}]: {msg}")


def strict_json_loads(raw: str) -> dict:
    """Parse JSON while strictly rejecting floats, NaN/Inf constants, and duplicate keys."""
    def reject_float(s: str):
        raise RuntimeError(f"VERIFICATION FAILED [JSON_FLOAT]: float token disallowed: {s}")

    def reject_const(s: str):
        raise RuntimeError(f"VERIFICATION FAILED [JSON_CONST]: nonstandard constant disallowed: {s}")

    def reject_dup_keys(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise RuntimeError(f"VERIFICATION FAILED [JSON_DUP_KEY]: duplicate JSON key {k!r}")
            obj[k] = v
        return obj

    data = json.loads(
        raw,
        parse_float=reject_float,
        parse_constant=reject_const,
        object_pairs_hook=reject_dup_keys,
    )
    check(isinstance(data, dict), "JSON_TYPE", "top-level JSON must be an object")
    return data


def reject_floats(obj, path="root") -> None:
    if isinstance(obj, float):
        raise RuntimeError(f"VERIFICATION FAILED [JSON_FLOAT]: float found in certificate at {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            reject_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            reject_floats(v, f"{path}[{i}]")


def parse_pos_int_str(s: str, name: str) -> int:
    check(isinstance(s, str) and s.isascii() and s.isdigit(), "INT_STR", f"{name} must be an ASCII digit string")
    val = int(s)
    check(val > 0, "INT_POS", f"{name} must be strictly positive")
    return val


def exact_decimal_str(num: int, pow10: int) -> str:
    q, rem = divmod(num, 10**pow10)
    return f"{q}.{str(rem).zfill(pow10)}"


def upper_arb(x: arb) -> arb:
    check(x.is_finite(), "NON_FINITE", "Non-finite arb encountered in upper_arb")
    return arb(x.upper())


def lower_arb(x: arb) -> arb:
    check(x.is_finite(), "NON_FINITE", "Non-finite arb encountered in lower_arb")
    return arb(x.lower())


def fmt_directed(x: arb, direction: str, sig: int = 6) -> str:
    """Format a positive arb with provably directed decimal rounding (ceil for 'up', floor for 'down')."""
    check(x.is_finite(), "NON_FINITE", "Non-finite arb in fmt_directed")
    endpoint = arb(x.upper()) if direction == "up" else arb(x.lower())
    check(endpoint > 0, "FORMAT_SIGN", "fmt_directed expects strictly positive bound")
    # Convert exact midpoint of endpoint ball to high-precision decimal string, then round strictly
    raw = endpoint.str(sig + 20, radius=False)
    d = Decimal(raw)
    # Adjust by 1 ulp of raw string in the safe direction before rounding to `sig` digits
    with localcontext() as lctx:
        lctx.prec = sig + 25
        adj = d.adjusted()
        safety = Decimal(1).scaleb(adj - (sig + 15))
        d_safe = d + safety if direction == "up" else d - safety
    with localcontext() as lctx:
        lctx.prec = sig
        lctx.rounding = ROUND_CEILING if direction == "up" else ROUND_FLOOR
        rounded = +d_safe
    # Verify rounded value against the exact arb endpoint
    r_arb = arb(str(rounded))
    if direction == "up":
        check(lower_arb(r_arb) >= upper_arb(endpoint), "FORMAT_DIR", "Upward decimal formatting failed soundness check")
    else:
        check(upper_arb(r_arb) <= lower_arb(endpoint), "FORMAT_DIR", "Downward decimal formatting failed soundness check")
    return f"{rounded:.{sig - 1}e}"


def verify_certificate(cert: dict, dps: int = 480, verbose: bool = True) -> dict:
    t_start = time.time()
    flint.ctx.dps = dps

    reject_floats(cert)
    check(cert.get("constant") == "C_21c", "WRONG_CONSTANT", "constant must be C_21c")

    t0_num = parse_pos_int_str(cert["t0_num"], "t0_num")
    t0_pow = cert["t0_den_pow10"]
    check(
        isinstance(t0_pow, int) and not isinstance(t0_pow, bool) and t0_pow == REQUIRED_DECIMALS,
        "WRONG_DECIMALS",
        f"t0_den_pow10 must equal {REQUIRED_DECIMALS}",
    )
    expected_dec = exact_decimal_str(t0_num, t0_pow)
    check(cert.get("t0_decimal") == expected_dec, "DECIMAL_MISMATCH", "t0_decimal mismatch with t0_num / 10^t0_den_pow10")

    t0_frac = Fraction(t0_num, 10**t0_pow)
    check(t0_frac > PREV_RECORD, "STALE_RECORD", "t0 does not strictly exceed previous 120-digit [Tir2026-21c-v2] record")

    x0_num = parse_pos_int_str(cert["x0_num"], "x0_num")
    x0_pow = cert["x0_den_pow10"]
    y0_num = parse_pos_int_str(cert["y0_num"], "y0_num")
    y0_pow = cert["y0_den_pow10"]
    r_num = parse_pos_int_str(cert["r_num"], "r_num")
    r_pow = cert["r_den_pow10"]
    for nm, pw in [("x0_den_pow10", x0_pow), ("y0_den_pow10", y0_pow), ("r_den_pow10", r_pow)]:
        check(isinstance(pw, int) and not isinstance(pw, bool) and pw >= 1, "POW_INT", f"{nm} must be positive int")

    x0_frac = Fraction(x0_num, 10**x0_pow)
    y0_frac = Fraction(y0_num, 10**y0_pow)
    r_frac = Fraction(r_num, 10**r_pow)
    check(x0_frac > r_frac, "DISK_IMAG_AXIS", "Disk D(z0, r) not strictly in right half-plane (x0 <= r)")
    check(y0_frac > r_frac, "DISK_REAL_AXIS", "Disk D(z0, r) not strictly in upper half-plane (y0 <= r)")

    q = cert["quadrature"]
    check(isinstance(q, dict), "QUAD_TYPE", "quadrature must be a dict")
    U_num = q["U_num"]
    U_den = q["U_den"]
    N = q["N"]
    K = q["K"]
    v0_num = q["v0_num"]
    v0_den = q["v0_den"]
    for nm, val in [("U_num", U_num), ("U_den", U_den), ("N", N), ("K", K), ("v0_num", v0_num), ("v0_den", v0_den)]:
        check(isinstance(val, int) and not isinstance(val, bool) and val > 0, "QUAD_INT", f"quadrature.{nm} must be positive int")
    check(Fraction(U_num, U_den) >= 2, "QUAD_U", "U must be >= 2")
    check(K >= 10 and N >= 10, "QUAD_KN", "K and N must be >= 10")

    pi = arb.pi()
    c0 = pi / 5
    s5 = arb(5).sqrt()
    kappa = ((arb(10) - 2 * s5).sqrt() - 2) / (s5 - 1)
    check(lower_arb(kappa) > 0 and upper_arb(kappa) < 1, "KAPPA_RANGE", "kappa must lie strictly in (0, 1)")
    a_mod = [arb(0), arb(1), kappa, -kappa, arb(-1)]

    t0 = arb(t0_num) / (arb(10) ** t0_pow)
    x0 = arb(x0_num) / (arb(10) ** x0_pow)
    y0 = arb(y0_num) / (arb(10) ** y0_pow)
    r = arb(r_num) / (arb(10) ** r_pow)
    U = arb(U_num) / arb(U_den)
    h = U / arb(N)
    v0 = arb(v0_num) / arb(v0_den)

    check(upper_arb(v0) < lower_arb(pi / 8), "INVALID_STRIP", "v0 must be strictly less than pi/8")
    sigma = (4 * v0).cos()
    sigma_lo = lower_arb(sigma)
    check(sigma_lo > 0, "INVALID_STRIP", "sigma = cos(4*v0) must be strictly positive")

    X_max = upper_arb(x0 + r)
    Y_max = upper_arb(y0 + r)

    # Lemma 1: Theta-series truncation error E_theta^(m) on [0, U]
    K1 = arb(K + 1)
    K2 = arb(K + 2)
    check(lower_arb(4 * c0 * K1 * K1) > 3, "LEMMA1_MONO", "4*c0*(K+1)^2 > 3 failed")
    rho_K = (K2 / K1) * (-c0 * (2 * K + 3)).exp()
    check(upper_arb(rho_K) < 1, "LEMMA1_RATIO", "rho_K must be < 1")
    E_theta_sup = upper_arb(8 * K1 * (-c0 * K1 * K1).exp() / (1 - rho_K))

    # Lemma 2: Discrete trapezoidal tail E_disc^(m) for j >= N + 1
    c0_e4U = c0 * (4 * U).exp()
    tail_ratio = 2 * (-3 * c0_e4U).exp()
    check(upper_arb(tail_ratio) < 1, "LEMMA2_RATIO", "2*exp(-3*c0*exp(4U)) must be < 1")
    C_tail = upper_arb(8 / (1 - tail_ratio))
    check(lower_arb(16 * c0_e4U - 2 * t0) > 0, "LEMMA2_CONV", "16*c0*exp(4U) > 2*t0 failed")

    # Lemma 3: Poisson-summation quadrature error E_quad^(m)
    A0 = sigma * c0
    check(lower_arb(A0) > 0, "LEMMA3_A0", "A0 = sigma*c0 must be > 0")
    e_const = arb(1).exp()
    S_strip = upper_arb(2 / (A0 * e_const).sqrt() + 1 / A0)
    u1 = arb(2)
    check(lower_arb(8 * A0 * (4 * u1).exp() - 2 * t0) > 0, "LEMMA3_CONV", "8*A0*exp(8) > 2*t0 failed")
    denom_poisson = (2 * pi * v0 / h).exp() - 1
    check(lower_arb(denom_poisson) > 0, "LEMMA3_DEN", "Poisson denominator must be > 0")

    E_tot = {}
    E_breakdown = {}
    for m in (0, 1, 2):
        E_th = upper_arb(E_theta_sup * (U + h / 2) * (U ** m) * (t0 * U * U).exp() * (Y_max * U).cosh())

        alpha_m = lower_arb(4 * c0_e4U - 2 * t0 * U - 3 - Y_max - arb(m) / U)
        check(alpha_m > 0, "LEMMA2_ALPHA", f"alpha_{m} must be > 0")
        f_m_U = upper_arb(C_tail * (U ** m) * (Y_max * U).cosh() * (t0 * U * U + 3 * U - c0_e4U).exp())
        exp_neg_ah = (-alpha_m * h).exp()
        check(upper_arb(exp_neg_ah) < 1, "LEMMA2_STEP", f"exp(-alpha_{m}*h) must be < 1")
        E_di = upper_arb(h * f_m_U * exp_neg_ah / (1 - exp_neg_ah))

        I_part1 = upper_arb(u1 * ((u1 * u1 + v0 * v0) ** (arb(m) / 2)) * (t0 * u1 * u1 + (3 + Y_max) * u1 - A0 / 2).exp())
        beta_m = lower_arb(2 * A0 * (4 * u1).exp() - 2 * t0 * u1 - (3 + Y_max) - arb(m) / u1)
        check(beta_m > 0, "LEMMA3_BETA", f"beta_{m} must be > 0")
        val_u1 = upper_arb(((u1 * u1 + v0 * v0) ** (arb(m) / 2)) * (t0 * u1 * u1 + (3 + Y_max) * u1 - (A0 / 2) * (4 * u1).exp()).exp())
        I_part2 = upper_arb(val_u1 / beta_m)
        I_m = upper_arb(I_part1 + I_part2)
        prefac = upper_arb(16 * S_strip * (X_max * v0 - t0 * v0 * v0).exp() / denom_poisson)
        E_qu = upper_arb(prefac * I_m)

        E_tot[m] = upper_arb(E_th + E_di + E_qu)
        E_breakdown[m] = (E_th, E_di, E_qu)

    # Evaluate T_N^(0)(z0), T_N^(1)(z0), and T_N^(2)(Z_box)
    z0_acb = acb(x0, y0)
    Z_box = acb(x0 + arb(0, r), y0 + arb(0, r))

    T0 = acb(0)
    T1 = acb(0)
    T2_box = acb(0)
    for j in range(N + 1):
        u = h * j
        c_u = c0 * (4 * u).exp()
        s_theta = arb(0)
        for n in range(1, K + 1):
            an = a_mod[n % 5]
            if an != 0:
                s_theta += (n * an) * (-c_u * (n * n)).exp()
        w = h * (arb("0.5") if j == 0 else arb(1))
        w_phi_e = w * 8 * (3 * u + t0 * u * u).exp() * s_theta

        zu0 = z0_acb * u
        T0 += acb(w_phi_e) * zu0.cos()
        T1 -= acb(w_phi_e * u) * zu0.sin()

        zub = Z_box * u
        T2_box -= acb(w_phi_e * u * u) * zub.cos()

    H0_abs_max = upper_arb(abs(T0) + E_tot[0])
    H1_abs_min = lower_arb(abs(T1) - E_tot[1])
    check(H1_abs_min > 0, "DERIV_NOT_POS", "Lower bound on |H'(z0)| is not strictly positive")

    M2_max = upper_arb(abs(T2_box) + E_tot[2])

    LHS = upper_arb(H0_abs_max + arb("0.5") * M2_max * r * r)
    RHS = lower_arb(H1_abs_min * r)
    check(LHS < RHS, "ROUCHE_FAIL", f"Rouche inequality FAILED: LHS={fmt_directed(LHS, 'up')} >= RHS={fmt_directed(RHS, 'down')}")

    margin = lower_arb(RHS / LHS)
    elapsed = time.time() - t_start

    if verbose:
        print(f"[Arb] PASS in {elapsed:.3f}s (dps={dps})")
        print(f"  t0 (240d)  = {cert['t0_decimal']}")
        print(f"  y0 / r     >= {fmt_directed(y0 / r, 'down', 6)} (strictly in upper half-plane)")
        print(
            f"  E_tot[0]   <= {fmt_directed(E_tot[0], 'up')} "
            f"(theta<={fmt_directed(E_breakdown[0][0], 'up', 4)}, "
            f"disc<={fmt_directed(E_breakdown[0][1], 'up', 4)}, "
            f"quad<={fmt_directed(E_breakdown[0][2], 'up', 4)})"
        )
        print(f"  E_tot[1]   <= {fmt_directed(E_tot[1], 'up')}")
        print(f"  E_tot[2]   <= {fmt_directed(E_tot[2], 'up')}")
        print(f"  |H(z0)|    <= {fmt_directed(H0_abs_max, 'up')}")
        print(f"  |H'(z0)|   >= {fmt_directed(H1_abs_min, 'down')}")
        print(f"  M2         <= {fmt_directed(M2_max, 'up')}")
        print(f"  Rouche LHS <= {fmt_directed(LHS, 'up')}")
        print(f"  Rouche RHS >= {fmt_directed(RHS, 'down')}")
        print(f"  Margin     >= {fmt_directed(margin, 'down', 6)}x")

    return {"margin": float(margin), "elapsed": elapsed}


def run_negative_controls(raw_json: str, base_cert: dict) -> None:
    rejected = 0
    total = 0

    # Raw JSON parser controls (whitespace-independent, independent of post-parse checks)
    raw_float = re.sub(r'("U_num"\s*:\s*)\d+', r'\g<1>2.0', raw_json, count=1)
    raw_dup = re.sub(r'("U_num"\s*:\s*\d+)', r'\1, "U_num": 2', raw_json, count=1)
    check(raw_float != raw_json and raw_dup != raw_json, "NEG_CTRL_SETUP", "Raw JSON mutation failed")
    raw_controls = [
        ("raw_json_float", raw_float, "JSON_FLOAT"),
        ("raw_json_dup_key", raw_dup, "JSON_DUP_KEY"),
    ]
    for name, bad_raw, expected_tag in raw_controls:
        total += 1
        try:
            parsed = strict_json_loads(bad_raw)
            verify_certificate(parsed, dps=480, verbose=False)
        except RuntimeError as exc:
            check(f"[{expected_tag}]" in str(exc), "NEG_CTRL_WRONG_TAG", f"{name} raised {exc} without [{expected_tag}]")
            rejected += 1
            print(f"  [NEG-CTRL REJECTED] {name}: {exc}")
        else:
            raise RuntimeError(f"NEGATIVE CONTROL FAILED TO REJECT: {name}")

    # Certificate-level semantic and analytic controls
    c_wrong_const = copy.deepcopy(base_cert)
    c_wrong_const["constant"] = "C_21b"

    c_wrong_dec = copy.deepcopy(base_cert)
    c_wrong_dec["t0_num"] = "230607361896454609860659507485535027597918436770159633845891238585085722604652798531080245854305543741662285472855001218"
    c_wrong_dec["t0_den_pow10"] = 120
    c_wrong_dec["t0_decimal"] = "0." + c_wrong_dec["t0_num"]

    c_stale = copy.deepcopy(base_cert)
    stale_num = "230607361896454609860659507485535027597918436770159633845891238585085722604652798531080245854305543741662285472855001218" + ("0" * 120)
    c_stale["t0_num"] = stale_num
    c_stale["t0_decimal"] = exact_decimal_str(int(stale_num), REQUIRED_DECIMALS)

    c_dec_mis = copy.deepcopy(base_cert)
    last_d = c_dec_mis["t0_decimal"][-1]
    c_dec_mis["t0_decimal"] = c_dec_mis["t0_decimal"][:-1] + ("1" if last_d == "0" else "0")

    c_disk = copy.deepcopy(base_cert)
    c_disk["r_num"] = base_cert["y0_num"]
    c_disk["r_den_pow10"] = base_cert["y0_den_pow10"]

    c_bump = copy.deepcopy(base_cert)
    n_bump = int(c_bump["t0_num"]) + 1
    c_bump["t0_num"] = str(n_bump)
    c_bump["t0_decimal"] = exact_decimal_str(n_bump, REQUIRED_DECIMALS)

    c_shift = copy.deepcopy(base_cert)
    r_scaled = Fraction(int(base_cert["r_num"]), 10 ** base_cert["r_den_pow10"])
    x_new = Fraction(int(base_cert["x0_num"]), 10 ** base_cert["x0_den_pow10"]) + 10000 * r_scaled
    c_shift["x0_num"] = str(int(x_new * (10 ** base_cert["x0_den_pow10"])))

    c_strip = copy.deepcopy(base_cert)
    c_strip["quadrature"]["v0_num"] = 1
    c_strip["quadrature"]["v0_den"] = 2

    c_low_n = copy.deepcopy(base_cert)
    c_low_n["quadrature"]["N"] = 200

    cert_controls = [
        ("wrong_constant", c_wrong_const, "WRONG_CONSTANT"),
        ("wrong_t0_den_pow10", c_wrong_dec, "WRONG_DECIMALS"),
        ("stale_t0_record", c_stale, "STALE_RECORD"),
        ("t0_decimal_mismatch", c_dec_mis, "DECIMAL_MISMATCH"),
        ("disk_touches_real_axis", c_disk, "DISK_REAL_AXIS"),
        ("t0_bumped_1ulp_rouche_fail", c_bump, "ROUCHE_FAIL"),
        ("shifted_x0_center", c_shift, "ROUCHE_FAIL"),
        ("invalid_strip_v0", c_strip, "INVALID_STRIP"),
        ("insufficient_N", c_low_n, "DERIV_NOT_POS"),
    ]

    for name, bad_cert, expected_tag in cert_controls:
        total += 1
        try:
            verify_certificate(bad_cert, dps=480, verbose=False)
        except RuntimeError as exc:
            check(f"[{expected_tag}]" in str(exc), "NEG_CTRL_WRONG_TAG", f"{name} raised {exc} without [{expected_tag}]")
            rejected += 1
            print(f"  [NEG-CTRL REJECTED] {name}: {exc}")
        else:
            raise RuntimeError(f"NEGATIVE CONTROL FAILED TO REJECT: {name}")

    check(rejected == total, "NEG_CTRL_COUNT", "Not all negative controls were rejected")
    print(f"[Arb] All {rejected}/{total} targeted negative controls rejected.")


def main() -> None:
    cert_path = sys.argv[1] if len(sys.argv) > 1 else "cert_c21c_240d.json"
    with open(cert_path, "r", encoding="utf-8") as f:
        raw = f.read()
    cert = strict_json_loads(raw)
    verify_certificate(cert, dps=480, verbose=True)
    run_negative_controls(raw, cert)


if __name__ == "__main__":
    main()
