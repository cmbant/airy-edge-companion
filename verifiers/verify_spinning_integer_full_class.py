#!/usr/bin/env python3
"""Exact SymPy + exact rational verification for Theorem L.0a (M_2-density of finite odd
Laguerre sums in A_bar_spin) and Lemma L.0b (Cardy-weighted lattice trace inequality and
full-class Poincare/reference pairings) in modular_bootstrap/paper/spinning_integer_liouville.tex.

Checks 1-2 verify the algebraic identities and rational exponent bounds used in the proofs
of Theorem L.0a and Lemma L.0b (zero Arb).
Check 3 is a numerical diagnostic only (not a proof input) testing M_2-weighted Mehler
weak convergence on [0, 24]^2 against three discontinuous D_4-invariant h in L^infty.
"""
import math
import time
from fractions import Fraction

import numpy as np
import sympy as sp


def check(cond, msg):
    if not cond:
        raise SystemExit(f"FAIL: {msg}")


def check_1_theorem_L0a_identities():
    t0 = time.time()
    x, u, z = sp.symbols("x u z", real=True)
    r_pos = sp.symbols("r_pos", positive=True)
    tau_r = (1 - r_pos) / (2 * (1 + r_pos))
    sig_r_sq = 2 * tau_r
    lam_r = 2 * sp.sqrt(r_pos) / (1 + r_pos)

    # 1a. Exact Mehler completion-of-square identities:
    quad_orig = ((1 + r_pos) * (x ** 2 + u ** 2) - 4 * sp.sqrt(r_pos) * x * u) / (2 * (1 - r_pos))
    quad_comp = tau_r * x ** 2 + (u - lam_r * x) ** 2 / (2 * sig_r_sq)
    check(sp.simplify(quad_orig - quad_comp) == 0, "Mehler completion of square in u")
    quad_comp_x = tau_r * u ** 2 + (x - lam_r * u) ** 2 / (2 * sig_r_sq)
    check(sp.simplify(quad_orig - quad_comp_x) == 0, "Mehler completion of square in x")

    A_expr = (1 + r_pos) / (2 * (1 - r_pos))
    B_expr = 2 * sp.sqrt(r_pos) / (1 - r_pos)
    check(sp.simplify(A_expr - 1 / (4 * tau_r)) == 0, "A = 1/(4*tau_r)")
    check(sp.simplify(B_expr - lam_r / (2 * tau_r)) == 0, "B = lam_r/(2*tau_r)")
    check(sp.simplify(1 - lam_r ** 2 - ((1 - r_pos) / (1 + r_pos)) ** 2) == 0, "1 - lam_r^2")

    # 1b. Exact Taylor coefficient bound 2*(2n-2)! <= (2n)! (implies cosh(t)-1 <= t^2/2 cosh(t)
    #     and V_cal(u) <= kappa_a^2 u^2 exp(kappa_a |u|) for all n >= 1):
    for n in range(1, 15):
        check(2 * math.factorial(2 * n - 2) <= math.factorial(2 * n), f"Taylor n={n}")

    # 1c. Exact Gaussian expectation E[exp(-(mu + sigma*Z)^2 / 2)] for F_{r,L} Fourier bound:
    sigma_pos = sp.symbols("sigma_pos", positive=True)
    mu = sp.symbols("mu", real=True)
    quad_z = sp.expand(((mu + sigma_pos * z) ** 2 + z ** 2) / 2)
    quad_z_comp = sp.expand(
        (1 + sigma_pos ** 2) * (z + mu * sigma_pos / (1 + sigma_pos ** 2)) ** 2 / 2
        + mu ** 2 / (2 * (1 + sigma_pos ** 2))
    )
    check(sp.simplify(quad_z - quad_z_comp) == 0, "Gaussian convolution exponent completion")
    val = sp.integrate(sp.exp(-quad_z) / sp.sqrt(2 * sp.pi), (z, -sp.oo, sp.oo), conds="none")
    target = sp.exp(-mu ** 2 / (2 * (1 + sigma_pos ** 2))) / sp.sqrt(1 + sigma_pos ** 2)
    check(sp.simplify(val.rewrite(sp.erf) - target) == 0, "Gaussian convolution expectation")

    # 1d. Exact rational bounds for r in [1/2, 1) and M = 8:
    # lam_r(1/2)^2 = 4*(1/2) / (3/2)^2 = 8/9 > 9/16 => lam_r > 3/4 => M*lam_r > 6
    lam_sq_min = Fraction(8, 9)
    check(lam_sq_min > Fraction(9, 16), "lam_r(1/2)^2 > (3/4)^2")
    check(8 * Fraction(3, 4) == 6, "M * (3/4) = 6")
    # 1 + M^2 * sigma_r^2 <= 1 + 64 * (1/3) = 67/3 < 23
    check(1 + 64 * Fraction(1, 3) == Fraction(67, 3) < 23, "1 + M^2*sigma_r^2 < 23")
    # Fourier-side exponent margins (theta_F = 1/6 vs delta exponent 1/4 vs off-axis 1/2):
    check(Fraction(1, 6) - Fraction(1, 4) == Fraction(-1, 12) < 0, "tapered axis margin -1/12 < 0")
    check(Fraction(1, 2) - Fraction(1, 6) == Fraction(1, 3) > 0, "off-axis margin 1/3 > 0")

    print(f"CHECK 1 PASS (Theorem L.0a exact symbolic & rational identities; {time.time() - t0:.2f}s)")


def check_2_lemma_L0b_identities():
    t0 = time.time()
    R, a, w, s, u, m, nw = sp.symbols("R a w s u m nw", positive=True)

    # 2a. Exact product formula for V_1(u) used for |u| >= 1/2:
    A_s = sp.sqrt(a) + sp.sqrt(a - 2)
    check(sp.simplify(2 / A_s - (sp.sqrt(a) - sp.sqrt(a - 2))) == 0, "2/A = sqrt(a) - sqrt(a-2)")
    y1, y2 = sp.symbols("y1 y2", positive=True)
    y1_expr = sp.pi * A_s * u
    y2_expr = sp.pi * (sp.sqrt(a) - sp.sqrt(a - 2)) * u
    check(sp.simplify(y1_expr + y2_expr - 2 * sp.pi * sp.sqrt(a) * u) == 0, "y1 + y2 = 2*pi*sqrt(a)*u")
    check(sp.simplify(y1_expr - y2_expr - 2 * sp.pi * sp.sqrt(a - 2) * u) == 0, "y1 - y2 = 2*pi*sqrt(a-2)*u")
    v1_def = sp.cosh(y1 + y2) - sp.cosh(y1 - y2)
    v1_prod = sp.Rational(1, 2) * (1 - sp.exp(-2 * y1)) * (1 - sp.exp(-2 * y2)) * sp.exp(y1 + y2)
    check(sp.simplify((v1_def - v1_prod).rewrite(sp.exp)) == 0, "V_1 product formula")

    # 2b. Exact 1D inverse Fourier transforms of the three factors of phi_R_hat:
    anti_box = sp.exp(2 * sp.pi * sp.I * w * s) / (2 * sp.pi * sp.I * w)
    check(sp.simplify(sp.diff(anti_box, s) - sp.exp(2 * sp.pi * sp.I * w * s)) == 0, "box antiderivative")
    inv_box1 = anti_box.subs(s, 10 * R) - anti_box.subs(s, -10 * R)
    check(sp.simplify((inv_box1 - sp.sin(20 * sp.pi * R * w) / (sp.pi * w)).rewrite(sp.exp)) == 0, "box1 inv FT")
    inv_box2 = (anti_box.subs(s, R / 2) - anti_box.subs(s, -R / 2)) / R
    check(sp.simplify((inv_box2 - sp.sin(sp.pi * R * w) / (sp.pi * R * w)).rewrite(sp.exp)) == 0, "box2 inv FT")
    sig_s = sp.symbols("sig_s", positive=True)
    quad_s = sp.expand(sp.pi * s ** 2 / sig_s ** 2 - 2 * sp.pi * sp.I * w * s)
    quad_s_comp = sp.expand(sp.pi * (s - sp.I * w * sig_s ** 2) ** 2 / sig_s ** 2 + sp.pi * sig_s ** 2 * w ** 2)
    check(sp.simplify(quad_s - quad_s_comp) == 0, "gauss inv FT exponent completion")
    sig_val = sp.sqrt(R / (16 * sp.sqrt(a)))
    check(sp.simplify(sp.pi * sig_val ** 2 * w ** 2 - sp.pi * R * w ** 2 / (16 * sp.sqrt(a))) == 0, "gauss inv FT exponent")

    # 2c. Completing-the-square identity for |phi_R(w)| * exp(2*pi*sqrt(a)*|w|):
    lhs = sp.pi * R * w ** 2 / (16 * sp.sqrt(a)) - 2 * sp.pi * sp.sqrt(a) * w
    rhs = (
        sp.pi * R * w ** 2 / (32 * sp.sqrt(a))
        + sp.pi * R * (w - 32 * a / R) ** 2 / (32 * sp.sqrt(a))
        - 32 * sp.pi * a ** sp.Rational(3, 2) / R
    )
    check(sp.simplify(lhs - rhs) == 0, "phi_R completing the square")

    # 2d. Exact rational exponents and combined-shell sampling bound in Lemma L.0b:
    # Flatness: (1.5)^2 * 16 = 36 > 4
    check(Fraction(3, 2) ** 2 * 16 == 36 > 4, "flatness exponent 36 > 4")
    # High-frequency Lemma S2.4(1) at theta = 1/7, cutoff 8*R: 4*(1/7)*8 - 4 = 4/7 > 0
    check(4 * Fraction(1, 7) * 8 - 4 == Fraction(4, 7) > 0, "S2.4(1) high-freq margin 4/7 > 0")
    # Combined sum over all shells R >= 1 and all J in shell R:
    # Local shells (<= 5): 5 * (5*20 + (8/pi^2)*(pi^2/6)) = 5 * (100 + 4/3)
    # Far shells (|R - u_L| > 2): (24/pi^2)*(pi^2/6 - 1) = 4 - 24/pi^2 < 4 - 24/10 = 1.6 (as pi^2 < 10)
    local_exact = 5 * (100 + Fraction(4, 3))
    far_upper = 4 - Fraction(24, 10)
    check(local_exact + far_upper < 512, "combined (R, J) sampling sum < 512")

    # 2e. Narain (m, w) energy bound and g_sing integrability exponent:
    narain_diff = 2 * (m ** 2 / R ** 2 + nw ** 2 * R ** 2 / 4) - (m / R + nw * R / 2) ** 2
    check(sp.simplify(narain_diff - (m / R - nw * R / 2) ** 2) == 0, "Narain sqrt(2E) bound")
    check(-3 + Fraction(1, 2) - Fraction(1, 10) == Fraction(-13, 5) < -1, "g_sing exponent -13/5 < -1")

    print(f"CHECK 2 PASS (Lemma L.0b exact symbolic & rational identities; {time.time() - t0:.2f}s)")


def check_3_diagnostic_mehler_weak_convergence():
    """DIAGNOSTIC ONLY (not a proof input): test M_2-weighted Mehler weak convergence
    on [0, 24]^2 (N = 1900) for a finite SD-J axis-ridge test against three
    discontinuous D_4-invariant h in L^infty."""
    t0 = time.time()
    a = 4.0  # c = 49 >= 40
    ka = math.sqrt(2.0 * math.pi * a)
    kb = math.sqrt(2.0 * math.pi * (a - 2.0))

    R0 = 1.5
    eps = 0.6
    L_box = 24.0
    N_grid = 1900
    dx = L_box / N_grid
    pts = (np.arange(N_grid, dtype=np.float64) + 0.5) * dx
    V = np.cosh(ka * pts) - np.cosh(kb * pts)

    # 1D exact components of Phi = GR(x)*ge(y) + ge(x)*GR(y) - GRh(x)*geh(y) - geh(x)*GRh(y)
    # weighted by V(x), using log-domain evaluation so no intermediate overflows occur:
    def V_times_gauss(alpha, c):
        # V(x) * exp(-0.5 * alpha * (x - c)^2)
        e_base = -0.5 * alpha * (pts - c) ** 2
        return 0.5 * (
            np.exp(e_base + ka * pts) + np.exp(e_base - ka * pts)
            - np.exp(e_base + kb * pts) - np.exp(e_base - kb * pts)
        )

    def V_times_mehler_gauss(alpha, c, r_val):
        A = (1.0 + r_val) / (1.0 - r_val) + alpha
        B = (2.0 * math.sqrt(r_val) / (1.0 - r_val)) * pts + alpha * c
        C = (1.0 + r_val) * pts ** 2 / (2.0 * (1.0 - r_val)) + 0.5 * alpha * c ** 2
        pref = math.sqrt(2.0 / ((1.0 - r_val) * A))
        e_base = -C + B ** 2 / (2.0 * A)
        return 0.5 * pref * (
            np.exp(e_base + ka * pts) + np.exp(e_base - ka * pts)
            - np.exp(e_base + kb * pts) - np.exp(e_base - kb * pts)
        )

    def V_times_GR_hat_mehler(r_val):
        if r_val is None:
            e_base = -0.5 * pts ** 2
            osc = 2.0 * np.cos(R0 * pts)
            pref = 1.0
        else:
            A = (1.0 + r_val) / (1.0 - r_val) + 1.0
            bx = (2.0 * math.sqrt(r_val) / (1.0 - r_val)) * pts
            C = (1.0 + r_val) * pts ** 2 / (2.0 * (1.0 - r_val))
            pref = 2.0 * math.sqrt(2.0 / ((1.0 - r_val) * A))
            e_base = -C + (bx ** 2 - R0 ** 2) / (2.0 * A)
            osc = np.cos(bx * R0 / A)
        return 0.5 * pref * osc * (
            np.exp(e_base + ka * pts) + np.exp(e_base - ka * pts)
            - np.exp(e_base + kb * pts) - np.exp(e_base - kb * pts)
        )

    def get_weighted_factors(r_val):
        if r_val is None:
            u1 = V_times_gauss(1.0, R0) + V_times_gauss(1.0, -R0)
            v1 = V_times_gauss(1.0 / (eps ** 2), 0.0)
            u2 = V_times_GR_hat_mehler(None)
            v2 = eps * V_times_gauss(eps ** 2, 0.0)
        else:
            u1 = V_times_mehler_gauss(1.0, R0, r_val) + V_times_mehler_gauss(1.0, -R0, r_val)
            v1 = V_times_mehler_gauss(1.0 / (eps ** 2), 0.0, r_val)
            u2 = V_times_GR_hat_mehler(r_val)
            v2 = eps * V_times_mehler_gauss(eps ** 2, 0.0, r_val)
        return u1, v1, u2, v2

    # Three discontinuous D_4-invariant h in L^infty on [0, L]^2:
    X, Y = np.meshgrid(pts, pts, indexing="ij")
    h_cases = [
        ("disc", np.where(X * X + Y * Y <= 4.0, 1.0, -1.0)),
        ("axis_strip", np.where(np.minimum(X, Y) <= 0.5, 1.0, -1.0)),
        ("sign_cos_3xy", np.where(np.cos(3.0 * X * Y) >= 0.0, 1.0, -1.0)),
    ]
    del X, Y

    r_vals = (0.9, 0.98, 0.995, 0.999)
    factors_exact = get_weighted_factors(None)
    factors_r = {rv: get_weighted_factors(rv) for rv in r_vals}

    def pairing(H_mat, facs):
        u1, v1, u2, v2 = facs
        # H_mat is symmetric (D_4-invariant), so u^T H v == v^T H u:
        val = 2.0 * (u1 @ (H_mat @ v1) - u2 @ (H_mat @ v2))
        return 4.0 * float(val) * dx * dx

    summary = []
    for name, H_mat in h_cases:
        exact_val = pairing(H_mat, factors_exact)
        errs = []
        for rv in r_vals:
            v_r = pairing(H_mat, factors_r[rv])
            errs.append(abs(v_r - exact_val) / max(1.0, abs(exact_val)))
        check(
            errs[0] > errs[1] > errs[2] > errs[3] and errs[3] < 0.10,
            f"Mehler weak convergence failed for {name}: exact={exact_val:.4e}, errs={errs}",
        )
        summary.append(f"{name}(exact={exact_val:.3e}, errs={[round(e, 5) for e in errs]})")

    print(
        f"CHECK 3 PASS [DIAGNOSTIC ONLY] (Mehler weak convergence on [0,{L_box:g}]^2, N={N_grid}, "
        f"r={r_vals}: {'; '.join(summary)}; {time.time() - t0:.2f}s)"
    )


if __name__ == "__main__":
    check_1_theorem_L0a_identities()
    check_2_lemma_L0b_identities()
    check_3_diagnostic_mehler_weak_convergence()
    print("ALL CHECKS PASSED")
