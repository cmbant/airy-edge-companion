#!/usr/bin/env python3
"""Numerical checks for ce_rate.tex (Lemma (L) of general_theorems.tex §7.8): NUMERICAL CHECKS of analytic
statements; the proofs are in the note, and the one computer input is certify_ce_dual_sign_change.py.

  Part 2 (Lemma L.2): x~^{5/2} X~(i x~) -> (2k/sqrt(pi)) beta_+(X) for X = S, D_infty; positivity and relative
          variation of W_S, W_D on |y| <= x/8.
  Part 3 (Proposition L.3): the subtracted Re z = 0 representation of hat h_c(Delta) - hat h_c(0) e^{-4 Delta}
          against the saddle-line evaluator (c = 200, Delta = 0.5), and c^{1/3} int |G_c(iy)| dy bounded for
          c = 2e2 .. 2e5.
  Part 4 (Lemma L.4, Proposition L.5): (1 - sigma) g'(sigma)/sigma in (3/4, 2); Im g(sigma + it) >= (1/7) min(g' t,
          1, sigma/t) on a grid; saddle-line value / leading term > 0.55 and |ratio - 1| <= 5 eps_L for three
          (delta, eps_S) pairs at c = 500, 4000.
"""
import os
import sys
import time

import mpmath as mp
import numpy as np
from scipy.special import airy, gammaln

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ce_lib import (  # noqa: E402
    A1, A1P, BETA_1, C_SCALE, K_AI, coeffs, W_combo, lobe_density, S0, eval_M_psi,
)
from u1c_attainment_lib import eval_H_strip  # noqa: E402

t_start = time.time()
all_ok = True


def check(cond, msg):
    global all_ok
    all_ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)

# =============================================================================
# PART 2: Lemma L.2 (real-axis Laplace asymptotics and Cauchy variation bounds)
# =============================================================================
print("\n=== Part 2: Numerical checks of Lemma L.2 (real-axis asymptotics and multiplier variation) ===")
from ce_lib import Ft_basis  # noqa: E402


def seed_vals(u, d_par, eta_par, eps_par):
    u = np.asarray(u, dtype=float)
    ai, aip, _, _ = airy(u)
    al = np.where(np.abs(u - A1) > 1e-6, ai / (u - A1), aip + 0.5 * A1 * ai * (u - A1))
    be = np.where(np.abs(u - A1P) > 1e-6, aip / (u - A1P), A1P * ai)
    g1 = al ** 2
    g1p = be ** 2
    f1 = (u - A1) * al ** 2
    Q = -f1 - d_par * g1 + eta_par * g1p
    S = eps_par * (g1 + g1p)
    return S, Q, S - 2.0 * Q


delta_t, eps_t = 0.22, 0.10
d_t = 0.25 * BETA_1 * delta_t
eta_inf_t = d_t / abs(A1P)
d0_t = 0.5 * BETA_1 * delta_t
coS_t = coeffs(0.0, eps_t, eps_t)
coD_t = coS_t - 2.0 * coeffs(1.0, -d_t, eta_inf_t)

ratios_S = []
ratios_D = []
for xt in [15.0, 30.0, 60.0]:
    F_vec = Ft_basis(xt / C_SCALE, [0.0])[:, 0]
    ft_S = float(np.real(coS_t @ F_vec))
    ft_D = float(np.real(coD_t @ F_vec))
    lead_S = (2.0 * K_AI / np.sqrt(np.pi)) * eps_t * (xt ** -2.5)
    lead_D = (2.0 * K_AI / np.sqrt(np.pi)) * (2.0 + eps_t - 2.0 * eta_inf_t) * (xt ** -2.5)
    ratios_S.append(ft_S / lead_S)
    ratios_D.append(ft_D / lead_D)
check(abs(ratios_S[-1] - 1.0) < 2e-3 and abs(ratios_D[-1] - 1.0) < 4e-3,
      f"Laplace limit x~^(5/2) X~(i x~) / [(2k/sqrt(pi)) beta_+(X)] at x~ = (15, 30, 60): "
      f"S -> ({ratios_S[0]:.4f}, {ratios_S[1]:.4f}, {ratios_S[2]:.4f}); "
      f"D_infty -> ({ratios_D[0]:.4f}, {ratios_D[1]:.4f}, {ratios_D[2]:.4f})")

max_lip_S, max_lip_D = 0.0, 0.0
min_pos = 1.0
for x in [0.02, 0.1, 0.5, 2.0, 8.0, 25.0]:
    ys = np.array([0.0, 0.05 * x, 0.125 * x])
    ws = W_combo(coS_t, d0_t, x, ys)
    wd = W_combo(coD_t, d0_t, x, ys)
    wS0, wD0 = float(np.real(ws[0])), float(np.real(wd[0]))
    min_pos = min(min_pos, wS0, wD0)
    max_lip_S = max(max_lip_S, float(np.max(np.abs(ws[1:] - wS0) / ((ys[1:] / x) * wS0))))
    max_lip_D = max(max_lip_D, float(np.max(np.abs(wd[1:] - wD0) / ((ys[1:] / x) * wD0))))
# Asymptotic logarithmic derivative x |W_X'(x)| / W_X(x) -> m + 5/2 = 8.5 as x -> +infty
check(min_pos > 0 and max_lip_S < 10.0 and max_lip_D < 15.0,
      f"Real-axis positivity & relative variation on |y| <= x/8: max |W_S(x+iy)-W_S(x)|/[(|y|/x)W_S(x)] = {max_lip_S:.3f}, "
      f"for W_D = {max_lip_D:.3f} (asymptotic slope m + 5/2 = 8.5)")


# =============================================================================
# PART 3: Proposition L.3 (Regime (L1): Re z = 0 integral and O(c^{-1/3}) rate)
# =============================================================================
print("\n=== Part 3: Numerical checks of Proposition L.3 (Regime (L1): uniform O(c^{-1/3}) convergence) ===")


def eta_tuned(c_val, d_par, d0_par):
    x = c_val ** (1.0 / 3.0)
    q0_0 = -K_AI * (-d_par) + float(np.real(W_combo(coeffs(1.0, -d_par, 0.0), d0_par, x, [0.0])[0]))
    q0_1 = -K_AI * (-d_par + abs(A1P)) + float(np.real(W_combo(coeffs(1.0, -d_par, 1.0), d0_par, x, [0.0])[0]))
    return q0_0 / (q0_0 - q0_1)


def eval_WD_imag_axis(coD, d0_par, v_arr):
    """Evaluate W_D(i v) for real array v >= 0 using RationalAirySeed.eval_Ftilde_imag_axis."""
    from ce_lib import combo_seed
    sd = combo_seed(coD)
    ft = sd.eval_Ftilde_imag_axis(C_SCALE * v_arr, n_gl=96)
    return eval_M_psi(1j * v_arr, d0_par, m=6) * ft


from scipy.special import gamma as sp_gamma  # noqa: E402

# Map y = t^2 on (0, 25) to resolve the y^{-1/2} integrable singularity at y = 0 cleanly
gl_t, gl_wt = np.polynomial.legendre.leggauss(160)
t_grid = 2.5 * (gl_t + 1.0)  # t in (0, 5), y = t^2 in (0, 25)
y_grid = t_grid ** 2
dy_weights = 2.0 * t_grid * 2.5 * gl_wt

scaled_L1_norms = []
cross_err = 0.0
for c_val in [200.0, 2000.0, 20000.0, 200000.0]:
    eta_c = eta_tuned(c_val, d_t, d0_t)
    coQ = coeffs(1.0, -d_t, eta_c)
    coS = coeffs(0.0, eps_t, eps_t)
    coD = coS - 2.0 * coQ
    c13 = c_val ** (1.0 / 3.0)
    ws_y = W_combo(coS, d0_t, c13, -y_grid / (c13 ** 2))
    wd_y = eval_WD_imag_axis(coD, d0_t, y_grid / (c13 ** 2))
    h0_val = float(np.real(W_combo(coS, d0_t, c13, [0.0])[0])) + K_AI * (
        eps_t * (1.0 + abs(A1P)) - 2.0 * (-d_t + eta_c * abs(A1P))
    )
    H_vals = np.array([eval_H_strip(1j * yv / c_val) for yv in y_grid])
    gam_iy = sp_gamma(1j * y_grid)
    Gc_iy = gam_iy * np.exp(-1j * y_grid * np.log(4.0)) * (
        np.exp(c_val * H_vals - 1j * y_grid * np.log(np.pi / 2.0)) * (ws_y + wd_y) - h0_val
    )
    l1_bound = float(np.sum(dy_weights * np.abs(Gc_iy))) / np.pi  # 2/(2*pi) * int_0^infty |G_c(iy)| dy
    scaled_L1_norms.append(c13 * l1_bound)
    if c_val == 200.0:
        # Cross-check exact subtracted Re z = 0 formula against saddle-line evaluator at Delta = 0.5
        Delta_chk = 0.5
        h_rez0 = h0_val * np.exp(-4.0 * Delta_chk) + float(
            np.sum(dy_weights * np.real(Gc_iy * np.exp(-1j * y_grid * np.log(Delta_chk))))
        ) / np.pi
        xi_chk = Delta_chk / c_val
        v_lobe = lobe_density(c_val, xi_chk, coS, coD, d0_t, nt=2000, span=30.0)
        Phi0 = float(np.real(S0(v_lobe[3])[0])) + v_lobe[3] * np.log(np.pi ** 2 * xi_chk)
        logrho = c_val * np.log(2.0 * np.pi) + (c_val - 1.0) * np.log(Delta_chk) - gammaln(c_val)
        h_sad = v_lobe[0] * np.exp(c_val * Phi0 - logrho)
        cross_err = abs(h_rez0 - h_sad) / abs(h_sad)

check(cross_err < 1e-7,
      f"Re z = 0 subtracted formula matches saddle-line evaluator at c=200, Delta=0.5 (rel diff {cross_err:.2e})")
check(max(scaled_L1_norms) < 5.0 and abs(scaled_L1_norms[-1] - scaled_L1_norms[-2]) / scaled_L1_norms[-1] < 0.08,
      "c^(1/3) * (1/(2pi)) int_R |G_c(iy)| dy at c = (2e2, 2e3, 2e4, 2e5): "
      f"({scaled_L1_norms[0]:.4f}, {scaled_L1_norms[1]:.4f}, {scaled_L1_norms[2]:.4f}, {scaled_L1_norms[3]:.4f})")


# =============================================================================
# PART 4: Lemma L.4 & Proposition L.5 (Regime (L2): phase bounds & saddle positivity)
# =============================================================================
print("\n=== Part 4: Numerical checks of Lemma L.4 & Proposition L.5 (Regime (L2): saddle positivity) ===")
sigs = np.concatenate([np.logspace(-7, -1, 150), np.linspace(0.1, 0.9, 150), 1.0 - np.logspace(-7, -1, 150)])
gp_sigs = np.pi / np.sin(np.pi * sigs) - 1.0 / sigs
scaled_gp = (1.0 - sigs) / sigs * gp_sigs

ts = np.logspace(-7, 3, 300)
SG, TG = np.meshgrid(sigs, ts, indexing="ij")
img_grid = np.where(
    np.pi * TG < 500.0,
    np.arctan(np.sinh(np.minimum(np.pi * TG, 500.0)) / np.sin(np.pi * SG)) - np.arctan(TG / SG),
    0.5 * np.pi - np.arctan(TG / SG),
)
GP_G = np.pi / np.sin(np.pi * SG) - 1.0 / SG
min_model = np.minimum(np.minimum(GP_G * TG, 1.0), SG / TG)
min_ratio_img = float(np.min(img_grid / min_model))

check(np.min(scaled_gp) > 0.75 and np.max(scaled_gp) < 2.0 and min_ratio_img > 1.0 / 7.0,
      f"(1-sigma)/sigma * g'(sigma) in [{np.min(scaled_gp):.4f}, {np.max(scaled_gp):.4f}] subset (3/4, 2); "
      f"min Im g / min(g' t, 1, sigma/t) = {min_ratio_img:.4f} > 1/7 = {1/7:.4f}")

# Test saddle-line positivity across 3 (delta, eps_S) pairs and c in {500, 4000}
param_pairs = [(0.50, 0.20), (0.22, 0.10), (0.08, 0.03)]
for delta_p, eps_p in param_pairs:
    d_p = 0.25 * BETA_1 * delta_p
    d0_p = 0.5 * BETA_1 * delta_p
    u0_p = A1 - 1.25 * d_p
    u_chk = np.linspace(-200.0, u0_p, 20001)
    S_chk, Q_chk, _ = seed_vals(u_chk, d_p, d_p / abs(A1P), eps_p)
    eps_star_num = float(np.min(2.0 * Q_chk / (S_chk / eps_p)))
    assert eps_p < eps_star_num, f"eps_S={eps_p} >= eps_*={eps_star_num}"
    min_val_norm = 1e9
    max_rel_err_over_epsL = 0.0
    for c_val in [500.0, 4000.0]:
        eta_c = eta_tuned(c_val, d_p, d0_p)
        coQ = coeffs(1.0, -d_p, eta_c)
        coS = coeffs(0.0, eps_p, eps_p)
        coD = coS - 2.0 * coQ
        c13 = c_val ** (1.0 / 3.0)
        # Test points from Delta = 2.0 up to S_eff = -2.0
        xis_test = [
            2.0 / c_val,
            0.03,
            float(np.exp(np.pi ** 2 * (-6.0) / (c13 ** 2)) / np.pi ** 2),
            float(np.exp(np.pi ** 2 * (-2.0) / (c13 ** 2)) / np.pi ** 2),
        ]
        for xi in xis_test:
            val, _, lead, sig, ws, wd = lobe_density(c_val, xi, coS, coD, d0_p, nt=360, span=14.0)
            gp_s = np.pi / np.sin(np.pi * sig) - 1.0 / sig
            eps_L = ((c_val * gp_s) ** -0.5) / min(sig, 1.0 - sig)
            min_val_norm = min(min_val_norm, val / lead)
            max_rel_err_over_epsL = max(max_rel_err_over_epsL, abs(val / lead - 1.0) / eps_L)
    check(min_val_norm > 0.55 and max_rel_err_over_epsL < 5.0,
          f"(delta={delta_p:.2f}, eps_S={eps_p:.2f} < eps_*={eps_star_num:.3f}): "
          f"min(val/lead) = {min_val_norm:.4f} > 0, max |val/lead - 1|/eps_L = {max_rel_err_over_epsL:.3f}")

print(f"\n{'ALL CHECKS PASSED' if all_ok else 'SOME CHECK FAILED'} in {time.time() - t_start:.2f}s")
raise SystemExit(0 if all_ok else 1)
