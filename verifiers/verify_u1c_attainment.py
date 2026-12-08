#!/usr/bin/env python3
"""Numerical checks for u1c_o1_upper.tex (U(1)^c upper attainment; upper half of general_theorems.tex Theorem 7.3).
The kernel identity, the Binet bound and the edge-phase inequalities checked in (1) are Lemmas T.1, T.2 and T.4 of
mellin_airy_toolkit.tex.

These are numerical checks of inequalities, identities and constants that the note PROVES analytically.
They do not prove anything themselves: each check evaluates the proved statement at finite parameters
(or on a finite grid) and a PASS means only that the evaluation is consistent with it.  Numerics are by
the evaluators in `u1c_attainment_lib.py`.  The tolerances are those of the external audit script this was
split from (no check was retuned).  The aliasing diagnosis, the delta/c positivity scans and the finite-c
two-level scan are in `explore_u1c_attainment_scan.py` (numerical evidence only).

Checks (numbering follows the external proof report):
  (1) Lemma U.3 (Mellin-strip lifting), analytic inputs: exact Mellin-strip kernel identity (1.1) to 1e-12;
      |R5_tilde(i tau)| <= 2 tau^5; |c S0_tilde(eps w)| < 1.1 on |w| <= 2/sqrt 3; Phi_Mel'(i tau; xi) >= L/2
      on |tau| <= tau_*(xi); global bounds on the second and third derivatives of Phi_Mel along i R.
  (2) Lemma U.1 (square-root expansion on the closed right half-plane) and Lemma U.2 (|omega|^{-5/2-r} decay):
      airye_safe seam against scipy; Airy-contour evaluation of tilde{F}_0(i w) against direct real-line and
      right-line quadrature; W(0) = -k d/2; the remainder W(w) - (W(0) - gamma_0 w^{1/2}) = O(|w|) on the rays
      arg w = 0, pi/4, pi/2 (|w| = 1e-2 ... 8e-5; tolerance: bounded by 5, successive differences decreasing,
      the last < 0.05, since the ratio converges like |w|^{1/2}); the r-th derivative of tilde{F}_0 along the imaginary axis ~ C_r v^{-5/2-r} at v = 100 (r = 0, 1, 2) against the exact constant.
  (4) Lemma U.3(1) / Theorem U.4, membership f_c in A_c (non-tautological): f_c(0) = -int f_c rho_0 and
      the direct Hankel transform hat f_c(Delta) = -f_c(Delta) at c = 4.0 and 6.5.
  (5) Theorem U.5 (two-level sharpness), analytic/seed parts: A_2^{*,U(1)}(0) = |z_2(alpha)|/beta_1 =
      0.4562986620; negative regression on the unrepaired two-level seed (1.15) of the superseded
      a research note (its (1+|a_n'|)^{3/2} F(a_n') -> 0, so it fails the (1+|u|)^{-3/2} floor);
      repaired seed at A_1 in {-0.20, 0, +0.20}: W(0) = -k d_2 N_theta/2, F_psi(u_1) > 0, and
      inf_{u <= z_2} (1+|u|)^{3/2} F_seed > 0.
Theorem U.6 (rate) is analytic constant tracking and has no check here.
Exit status is nonzero if any check fails.  Runtime about 10 s.
"""

import os
import sys
import time
from math import comb, factorial

import numpy as np
from scipy import integrate, special

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u1c_attainment_lib import (  # noqa: E402
    K_AI, BETA_1, C_SCALE, AIP_ZEROS, AI_ZEROS, A1P, OM3, airye_safe,
    make_one_level_seed, make_two_level_seed, eval_M_psi, eval_H_strip,
    eval_S0_tilde_imag, eval_B_binet, build_Ftilde_t_spline, eval_fc_rho0_accurate)

all_ok = True


def record(cond, msg):
    global all_ok
    ok = bool(cond)
    if not ok:
        all_ok = False
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")


def safe_max(a, b):
    return np.nan if (np.isnan(a) or np.isnan(b)) else max(float(a), float(b))


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    t0 = time.time()
    banner("CHECK (1): Exact Mellin-strip kernel (1.1), Binet & phase inequalities")
    max_k_err = 0.0
    for c_val in [2.0, 5.5, 40.0]:
        for xi in [0.06, 0.105, 0.35, 3.0]:
            for zeta in [0.0 + 0.0j, 0.0 + 0.4j, 0.2 - 0.7j, -0.3 + 0.5j]:
                z = c_val * (1.0 - zeta)
                lhs = np.exp(special.loggamma(z) - special.loggamma(c_val)
                             + c_val * zeta * np.log(2.0 * np.pi * c_val * xi)
                             + c_val * eval_H_strip(zeta))
                S0 = eval_H_strip(zeta) + (1.0 - zeta) * np.log(1.0 - zeta) + zeta + zeta * np.log(2.0 / np.pi)
                B_c = eval_B_binet(z) - eval_B_binet(c_val)
                rhs = ((1.0 - zeta) ** (-0.5)) * np.exp(B_c + c_val * (S0 + zeta * np.log((np.pi ** 2) * xi)))
                max_k_err = max(max_k_err, abs(lhs - rhs) / max(1.0, abs(lhs)))
    record(max_k_err < 1e-12, f"Exact Mellin-strip kernel (1.1) rel err = {max_k_err:.2e} (< 1e-12)")

    taus = np.logspace(-4, 2, 500)
    im_S0 = eval_S0_tilde_imag(taus)
    r5_vals = np.abs(im_S0 + (np.pi ** 2 / 36.0) * (taus ** 3)) / (taus ** 5)
    record(np.max(r5_vals) <= 2.0, f"sup_{{tau>0}} |R5_tilde(i*tau)| / tau^5 = {np.max(r5_vals):.5f} <= 2.0")

    max_cS0 = 0.0
    for c_val in [2.0, 3.0, 10.0, 100.0]:
        eps = c_val ** (-1.0 / 3.0)
        for r_w in np.linspace(0.05, 2.0 / np.sqrt(3.0), 15):
            for ang in np.linspace(0.5 * np.pi, np.pi, 15):
                zeta = eps * r_w * np.exp(1j * ang)
                S0 = eval_H_strip(zeta) + (1.0 - zeta) * np.log(1.0 - zeta) + zeta + zeta * np.log(2.0 / np.pi)
                max_cS0 = max(max_cS0, abs(c_val * S0))
    record(max_cS0 < 1.1, f"sup_{{c>=2, |w|<=2/sqrt(3)}} |c * S0_tilde(eps*w)| = {max_cS0:.5f} < 1.1")

    min_ratio = 1e9
    for L in np.logspace(-6, 1.5, 200):
        tau_star = np.sqrt(L) / np.pi if L <= 1.0 else np.exp(0.5 * (L - 1.0)) / np.pi
        ts = np.linspace(1e-10, tau_star, 60)
        xs = 0.5 * np.pi * ts
        phi_p = L + np.log(np.tanh(xs) / xs)
        min_ratio = min(min_ratio, np.min(phi_p) / L)
    record(min_ratio >= 0.5, f"inf_{{L>0, |tau|<=tau_*}} Phi_Mel'(i*tau; xi) / L = {min_ratio:.5f} >= 0.5")

    xs = 0.5 * np.pi * taus
    phi_pp = 0.5 * np.pi * np.abs(2.0 / np.sinh(2.0 * xs) - 1.0 / xs)
    phi_ppp = ((0.5 * np.pi) ** 2) * np.abs(1.0 / (xs ** 2) - 4.0 * np.cosh(2.0 * xs) / (np.sinh(2.0 * xs) ** 2))
    ok_pp = np.all(phi_pp <= np.minimum((np.pi ** 2 / 6.0) * taus, 1.0 / taus) + 1e-14)
    ok_ppp = np.all(phi_ppp <= np.pi ** 2 / 3.0 + 1e-9)
    record(ok_pp and ok_ppp, "Global bounds on |Phi_Mel''(i*tau)| and |Phi_Mel'''(i*tau)| verified on [1e-4, 100]")

    banner("CHECK (2): Lemma U.1 (closed half-plane square-root expansion) & Lemma U.2 (|v|^{-5/2-r} decay)")
    # Cross-check airye_safe asymptotic seam at |z| = 50000.1 against scipy.special.airye
    th_seam = np.linspace(-7.0 * np.pi / 12.0, 7.0 * np.pi / 12.0, 41)
    z_seam = 50000.1 * np.exp(1j * th_seam)
    a_s, ap_s = airye_safe(z_seam)
    a_ref, ap_ref, _, _ = special.airye(z_seam)
    seam_err = float(np.max(np.abs(a_s - a_ref) / np.abs(a_ref)) + np.max(np.abs(ap_s - ap_ref) / np.abs(ap_ref)))
    record(np.isfinite(seam_err) and seam_err < 1e-14,
           f"airye_safe vs scipy.special.airye at |z|=50000.1 max rel err = {seam_err:.2e}")

    delta_ref = 0.22
    d_ref = 0.25 * BETA_1 * delta_ref
    eta_ref = d_ref / (2.0 * abs(A1P))
    seed_1 = make_one_level_seed(d_ref, eta_ref)

    max_ov_err = 0.0
    for wt in [0.4 + 0.0j, 0.3 + 0.7j, 1.2 + 1.5j]:
        v_reg1 = seed_1.eval_Ftilde_regime_I(wt, n_gl=120)
        val_real, _ = integrate.quad(
            lambda u: float(np.real(K_AI * seed_1.eval_F(u) * np.exp(wt * u - (wt ** 3) / 12.0))),
            -450.0, 22.0, limit=400, epsabs=1e-12, epsrel=1e-12
        )
        val_imag, _ = integrate.quad(
            lambda u: float(np.imag(K_AI * seed_1.eval_F(u) * np.exp(wt * u - (wt ** 3) / 12.0))),
            -450.0, 22.0, limit=400, epsabs=1e-12, epsrel=1e-12
        )
        max_ov_err = safe_max(max_ov_err, abs(v_reg1 - (val_real + 1j * val_imag)))
        # Also cross-check against eval_Ftilde_right_line!
        v_rl = np.conj(seed_1.eval_Ftilde_right_line(np.real(wt), [np.imag(wt)], n_gl=100)[0])
        max_ov_err = safe_max(max_ov_err, abs(v_reg1 - v_rl))
    # Overlap on imaginary axis at Omega = 5.2 between Regime I and high-Omega steepest descent
    max_ov_err = safe_max(max_ov_err, abs(seed_1.eval_Ftilde_regime_I(5.2j, 120) - seed_1.eval_Ftilde_imag_axis([5.2], 120)[0]))
    record(np.isfinite(max_ov_err) and max_ov_err < 1e-11,
           f"Regime I vs real-line, right-line & steepest-descent max diff = {max_ov_err:.2e}")

    delta0_ref = 0.5 * BETA_1 * delta_ref
    gamma_0 = (K_AI / np.sqrt(np.pi)) * np.sqrt(C_SCALE) * seed_1.beta_inf
    W0_exact = -K_AI * 0.5 * d_ref
    W0_num = np.real(seed_1.eval_Ftilde_regime_I(0.0, n_gl=120))
    record(abs(W0_num - W0_exact) < 1e-12, f"W(0) = {W0_num:.13f} vs exact -k*d/2 = {W0_exact:.13f} (diff={abs(W0_num-W0_exact):.2e})")

    # Lemma U.1 is the expansion on the closed right half-plane only: test the rays arg w = 0, pi/4, pi/2.
    rem_ratios = []
    for ang in (0.0, np.pi / 4.0, np.pi / 2.0):
        row = []
        for r_test in [1e-2, 2e-3, 4e-4, 8e-5]:
            w_t = r_test * np.exp(1j * ang)
            W_t = eval_M_psi(w_t, delta0_ref, m=6) * seed_1.eval_Ftilde_regime_I(C_SCALE * w_t, n_gl=120)
            row.append(float(abs(W_t - (W0_exact - gamma_0 * np.sqrt(w_t))) / r_test))
        rem_ratios.append(row)
    record(max(max(row) for row in rem_ratios) < 5.0 and all(abs(row[-1] - row[-2]) < 0.05 and abs(row[-1] - row[-2]) < abs(row[-2] - row[-3]) for row in rem_ratios),
           f"square-root remainder |W(w) - (W(0) - gamma_0 w^{{1/2}})| / |w| on arg w = 0, pi/4, pi/2: "
           f"{[[round(x, 4) for x in row] for row in rem_ratios]}")

    c_lead_exact = (2.0 ** (5.0 / 3.0)) * abs(1.0 - eta_ref) / (np.sqrt(np.pi) * (C_SCALE ** 2.5))
    v_hi = 100.0
    h_fd = 1e-3
    f_pts = seed_1.eval_Ftilde_imag_axis(C_SCALE * np.array([v_hi - h_fd, v_hi, v_hi + h_fd]), n_gl=96)
    c_lead_num = abs(f_pts[1]) * (v_hi ** 2.5)
    c_d1_num = (abs(f_pts[2] - f_pts[0]) / (2.0 * h_fd)) * (v_hi ** 3.5)
    c_d2_num = (abs(f_pts[2] - 2.0 * f_pts[1] + f_pts[0]) / (h_fd ** 2)) * (v_hi ** 4.5)
    record(abs(c_lead_num - c_lead_exact) / c_lead_exact < 2e-3
           and abs(c_d1_num - 2.5 * c_lead_exact) / (2.5 * c_lead_exact) < 2e-3
           and abs(c_d2_num - 8.75 * c_lead_exact) / (8.75 * c_lead_exact) < 5e-3,
           f"v=100 (r=0,1,2): {c_lead_num:.5f} ({c_lead_exact:.5f}), {c_d1_num:.5f} ({2.5*c_lead_exact:.5f}), {c_d2_num:.5f} ({8.75*c_lead_exact:.5f})")

    banner("CHECK (4): Non-tautological A_c membership check (hat{f}_c = -f_c & f_c(0))")
    prec_4 = build_Ftilde_t_spline(seed_1, 81.0)
    for c_test in [4.0, 6.5]:
        c13_t = c_test ** (1.0 / 3.0)
        W_c13 = eval_M_psi(c13_t, delta0_ref, m=6) * seed_1.eval_Ftilde_right_line(C_SCALE * c13_t, [0.0], n_gl=80)[0]
        fc0_formula = float(np.real(-W0_exact + W_c13))

        # Composite s-quadrature on (0, inf):
        gl64, gw64 = np.polynomial.legendre.leggauss(64)
        t64 = 0.5 * (gl64 + 1.0)
        w64 = 0.5 * gw64
        # Segment A: [0, 0.20] with quadratic clustering at 0, plus [0.20, 1.0] and [1.0, 8.0]
        xi_a1 = 0.20 * (t64 ** 2)
        dxi_a1 = 0.40 * t64 * w64
        xi_a2 = 0.20 + 0.80 * t64
        dxi_a2 = 0.80 * w64
        xi_a3 = 1.0 + 7.0 * t64
        dxi_a3 = 7.0 * w64
        # Segment B (for -int f_c rho_0): y = (log(pi^2*xi))^{-1/2} in [y_min, y_max] where xi(y_max) = 8.0.
        # In variable y, g(y) := 2*c*xi(y)*y^{-3}*(f_c rho_0)(c*xi(y)) = g(0) + g_2 y^2 + O(y^4) is smooth and even at y = 0,
        # with g(0) = (gamma_0/sqrt(pi)) c^{-1/3}, so int_0^{y_min} g(y) dy = y_min * ((2/3)*g(0) + (1/3)*g(y_min)) + O(y_min^5).
        y_max = float(np.log((np.pi ** 2) * 8.0) ** (-0.5))
        y_min = 0.20
        y_nodes = y_min + (y_max - y_min) * t64
        wy_nodes = (y_max - y_min) * w64
        xi_y = np.exp(y_nodes ** (-2.0)) / (np.pi ** 2)
        dxi_y = 2.0 * xi_y * (y_nodes ** (-3.0)) * wy_nodes
        xi_ymin = float(np.exp(y_min ** (-2.0)) / (np.pi ** 2))

        xi_int = np.concatenate([xi_a1, xi_a2, xi_a3, xi_y, [xi_ymin]])
        fcrho_all = eval_fc_rho0_accurate(c_test, xi_int, seed_1, delta0_ref, m=6, precomp=prec_4)
        fcrho_int = fcrho_all[:-1]
        dxi_int = np.concatenate([dxi_a1, dxi_a2, dxi_a3, dxi_y])
        g0_tail = (gamma_0 / np.sqrt(np.pi)) * (c_test ** (-1.0 / 3.0))
        gy_min = 2.0 * c_test * xi_ymin * (y_min ** (-3.0)) * float(fcrho_all[-1])
        tail_corr = y_min * ((2.0 / 3.0) * g0_tail + (1.0 / 3.0) * gy_min)
        neg_int = -c_test * float(np.sum(fcrho_int * dxi_int)) - tail_corr
        record(abs(neg_int - fc0_formula) / abs(fc0_formula) < 5e-4,
               f"c={c_test}: -int_0^inf f_c(s) rho_0(s) ds = {neg_int:.6f} vs -W(0)+W(c^{{1/3}}) = {fc0_formula:.6f}")

        # Direct Bessel/Hankel transform on [0, 80*c] (above 80*c, |K_bess * f_c * rho_0| <= C * s^{-(2c+1)/4} < 1e-8)
        xi_h4 = 8.0 + 72.0 * (t64 ** 2)
        dxi_h4 = 144.0 * t64 * w64
        xi_quad = np.concatenate([xi_a1, xi_a2, xi_a3, xi_h4])
        dxi_quad = np.concatenate([dxi_a1, dxi_a2, dxi_a3, dxi_h4])
        fcrho_quad = np.concatenate([fcrho_int[:192], eval_fc_rho0_accurate(c_test, xi_h4, seed_1, delta0_ref, m=6, precomp=prec_4)])

        deltas_test = [0.25, 0.70, 1.40]
        fc_direct = eval_fc_rho0_accurate(c_test, np.array(deltas_test) / c_test, seed_1, delta0_ref, m=6, precomp=prec_4)
        rho0_deltas = ((2.0 * np.pi) ** c_test) * (np.array(deltas_test) ** (c_test - 1.0)) / special.gamma(c_test)
        fc_vals = fc_direct / rho0_deltas
        s_quad = c_test * xi_quad
        ds_quad = c_test * dxi_quad
        max_hankel_err = 0.0
        for idx_d, dlt in enumerate(deltas_test):
            arg = 4.0 * np.pi * np.sqrt(dlt * s_quad)
            K_bess = special.gamma(c_test) * ((0.5 * arg) ** (1.0 - c_test)) * special.jv(c_test - 1.0, arg)
            fhat_d = float(np.sum(K_bess * fcrho_quad * ds_quad))
            max_hankel_err = safe_max(max_hankel_err, abs(fhat_d + fc_vals[idx_d]) / max(1e-4, abs(fc_vals[idx_d])))
        record(np.isfinite(max_hankel_err) and max_hankel_err < 1e-3,
               f"c={c_test}: max rel err of direct Hankel hat{{f}}_c(Delta) = -f_c(Delta) = {max_hankel_err:.2e}")

    banner("CHECK (5): Two-level seed negative regression & repaired seed verification")
    seed_2_zero, p2_zero = make_two_level_seed(0.0, 0.22, m_spline=6)
    A2_star_0 = abs(p2_zero["z2"]) / BETA_1
    record(abs(A2_star_0 - 0.4562986620) < 1e-9,
           f"Two-level A_2^{{*,U(1)}}(0) = |z_2(alpha)|/beta_1 = {A2_star_0:.10f} (matches 0.4562986620)")

    anp_test = AIP_ZEROS[[9, 99, 499]]
    ai_anp = special.airy(anp_test)[0]
    u1_0, z2_0, ct_0, d2_0 = p2_zero["u1"], p2_zero["z2"], p2_zero["cos_t"], p2_zero["d2"]
    F_old_anp = (ct_0 ** 2) * (ai_anp ** 2) * (1.0 / ((anp_test - u1_0) * (anp_test - z2_0)) - d2_0 / ((anp_test - u1_0) ** 2))
    scaled_old = ((1.0 + np.abs(anp_test)) ** 1.5) * F_old_anp
    record(scaled_old[-1] < 0.05 * scaled_old[0],
           f"[negative regression] Unrepaired (1.15) (1+|a_n'|)^{{3/2}} F_old(a_n') at n=10,100,500 = {[round(float(x), 6) for x in scaled_old]} -> 0!")

    for A1_test in [-0.20, 0.00, 0.20]:
        s2, p2 = make_two_level_seed(A1_test, 0.22, m_spline=6)
        W0_2 = np.real(s2.eval_Ftilde_regime_I(0.0, n_gl=120))
        W0_2_exact = -0.5 * K_AI * p2["d2"] * p2["N_theta"]
        u_grid = np.concatenate([
            np.linspace(p2["z2"] - 400.0, p2["z2"], 4000),
            AIP_ZEROS[AIP_ZEROS < p2["z2"]],
            AI_ZEROS[AI_ZEROS < p2["z2"]]
        ])
        fl_vals = ((1.0 + np.abs(u_grid)) ** 1.5) * np.real(s2.eval_F(u_grid))
        min_fl = float(np.min(fl_vals))

        y_sp = np.linspace(0.0, 1.0, 300)
        x_ih = 6.0 * y_sp
        psi_ih = np.zeros_like(x_ih)
        for k_ih in range(7):
            psi_ih += ((-1) ** k_ih) * comb(6, k_ih) * (np.maximum(0.0, x_ih - k_ih) ** 5)
        psi_ih *= 6.0 / factorial(5)
        Fpsi_u1 = float(np.trapezoid(np.real(s2.eval_F(p2["u1"] + p2["delta_0"] * y_sp)) * psi_ih, y_sp))
        record(abs(W0_2 - W0_2_exact) < max(1e-11, 1e-6 * abs(W0_2_exact)) and min_fl > 0 and Fpsi_u1 > 0,
               f"A_1={A1_test:+.2f}: W(0)={W0_2:.6e} (exact {W0_2_exact:.6e}), F_psi(u_1)=+{Fpsi_u1:.4e}, inf_{{u<=z_2}}(1+|u|)^{{3/2}}F_seed=+{min_fl:.4e}")

    print("=" * 78)
    print(f"SUMMARY: {'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'} in {time.time() - t0:.2f}s")
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
