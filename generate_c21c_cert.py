#!/usr/bin/env python3
"""
Generator for the 240-digit certified lower bound on C_21c
(de Bruijn-Newman constant of the Davenport-Heilbronn function).

Finds the double zero (t*, z*) of H_t(z) near z ~ 480.69023 to > 280 decimal digits,
truncates t* down to 240 exact decimal digits (t_0 = floor(t* * 10^240) / 10^240),
finds the simple nonreal zero z_0 = x_0 + i y_0 of H_{t_0}(z) in the upper half-plane,
and writes the pure-integer/rational-string certificate JSON (0 floats).
"""

import json
import time
from fractions import Fraction
from flint import arb, acb, ctx


def make_phi_nodes(U: arb, N: int, K: int):
    pi = arb.pi()
    s5 = arb(5).sqrt()
    kappa = ((arb(10) - 2 * s5).sqrt() - 2) / (s5 - 1)
    a_mod = [arb(0), arb(1), kappa, -kappa, arb(-1)]
    h = U / N
    u_nodes = [h * j for j in range(N + 1)]
    w_phi = []
    for j, u in enumerate(u_nodes):
        c = (pi / 5) * (4 * u).exp()
        s = arb(0)
        for n in range(1, K + 1):
            an = a_mod[n % 5]
            if an != 0:
                s += (n * an) * (-c * (n * n)).exp()
        w = h * (arb("0.5") if j == 0 else arb(1))
        w_phi.append(w * 8 * (3 * u).exp() * s)
    return u_nodes, w_phi


def eval_H_real(t: arb, z: arb, u_nodes, w_phi):
    H0 = arb(0)
    H1 = arb(0)
    H2 = arb(0)
    H3 = arb(0)
    for u, wp in zip(u_nodes, w_phi):
        wpe = wp * (t * u * u).exp()
        zu = z * u
        cs = zu.cos()
        sn = zu.sin()
        u2 = u * u
        H0 += wpe * cs
        H1 -= wpe * u * sn
        H2 -= wpe * u2 * cs
        H3 += wpe * (u2 * u) * sn
    return H0, H1, H2, H3


def eval_H_complex(t: arb, z: acb, u_nodes, w_phi):
    H0 = acb(0)
    H1 = acb(0)
    for u, wp in zip(u_nodes, w_phi):
        wpe = acb(wp * (t * u * u).exp())
        zu = z * u
        H0 += wpe * zu.cos()
        H1 -= wpe * u * zu.sin()
    return H0, H1


def arb_to_fixed_int(x: arb, pow10: int) -> int:
    scaled = x * (arb(10) ** pow10)
    return int(scaled.mid().floor().unique_fmpz())


def main():
    t_start = time.time()
    ctx.dps = 500
    U = arb(2)
    N = 1050
    K = 40
    u_nodes, w_phi = make_phi_nodes(U, N, K)

    # 1. Newton iteration for the real double zero (t*, z*)
    t = arb("0.230607361896454609860659507485535027597918436770159633845891238585085722604652798531080245854305543741662285472855001218")
    z = arb("480.69023")
    for it in range(15):
        H0, H1, H2, H3 = eval_H_real(t, z, u_nodes, w_phi)
        det = -H2 * H2 + H1 * H3
        dt = -(H2 * H0 - H1 * H1) / det
        dz = -(H3 * H0 - H2 * H1) / det
        t = arb((t + dt).mid())
        z = arb((z + dz).mid())
        if float(abs(dt)) < 1e-300 and float(abs(dz)) < 1e-300:
            break

    t_star = t
    z_star = z
    print(f"Found (t*, z*) in {time.time() - t_start:.2f}s")

    # 2. Truncate t* to 240 exact decimal digits (strictly below t*)
    t0_pow = 240
    t0_num = arb_to_fixed_int(t_star, t0_pow)
    t0_arb = arb(t0_num) / (arb(10) ** t0_pow)
    dt_gap = t_star - t0_arb
    print(f"t* - t0 = {float(dt_gap):.6e}")

    # 3. Initial guess for off-axis zero z_0 of H_{t_0}(z) in upper half-plane:
    #    y_0 ~ sqrt(2 * (t* - t_0))
    y_init = (2 * dt_gap).sqrt()
    z0 = acb(z_star, y_init)
    for it in range(10):
        H0, H1 = eval_H_complex(t0_arb, z0, u_nodes, w_phi)
        step = H0 / H1
        z0 = acb(z0.real.mid() - step.real.mid(), z0.imag.mid() - step.imag.mid())
        if float(abs(step)) < 1e-200:
            break

    print(f"Found z0 in {time.time() - t_start:.2f}s: Im(z0) ~ {float(z0.imag):.6e}")

    # 4. Express x0 and y0 as exact rational decimals to 135 digits
    xy_pow = 135
    x0_num = int((z0.real * (arb(10) ** xy_pow) + arb("0.5")).mid().floor().unique_fmpz())
    y0_num = int((z0.imag * (arb(10) ** xy_pow) + arb("0.5")).mid().floor().unique_fmpz())

    # Disk radius r = 10^-124 (strictly < y0 ~ 10^-120, huge Rouche margin)
    r_num = 1
    r_pow = 124

    t0_dec = "0." + str(t0_num).zfill(t0_pow)
    cert = {
        "constant": "C_21c",
        "description": "240-digit certified strict lower bound for the Davenport-Heilbronn de Bruijn-Newman constant C_21c",
        "t0_num": str(t0_num),
        "t0_den_pow10": t0_pow,
        "t0_decimal": t0_dec,
        "x0_num": str(x0_num),
        "x0_den_pow10": xy_pow,
        "y0_num": str(y0_num),
        "y0_den_pow10": xy_pow,
        "r_num": str(r_num),
        "r_den_pow10": r_pow,
        "quadrature": {
            "U_num": 2,
            "U_den": 1,
            "N": 1050,
            "K": 40,
            "v0_num": 1,
            "v0_den": 3
        }
    }

    out_path = "cert_c21c_240d.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2)
        f.write("\n")

    print(f"Wrote {out_path} in {time.time() - t_start:.2f}s")
    print(f"t0_decimal = {t0_dec}")
    print(f"y0 / r = {float(Fraction(y0_num, 10**xy_pow) / Fraction(r_num, 10**r_pow)):.2f}")


if __name__ == "__main__":
    main()
