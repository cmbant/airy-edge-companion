"""Shared evaluators for the U(1)^c attainment checks (u1c_o1_upper.tex).

Library only: no checks and no printed output.  Imported by `verify_u1c_attainment.py` and
`explore_u1c_attainment_scan.py`.  Contents:
  - `airye_safe`: overflow- and AMOS-range-safe scaled Airy functions.
  - `RationalAirySeed`, `make_one_level_seed`, `make_two_level_seed`: the rational-Airy seeds F_0(u)
    (one-level F_{d,eta}; repaired two-level F_seed^{(2)} = G_0 - d_2 H_theta + eta_2 g_1' - eta_3 f_1)
    and the evaluators of tilde{F}_0 (Airy-contour regime I, imaginary axis, right line).
  - `eval_M_psi`: the B-spline smoothing multiplier M_psi.
  - `eval_H_strip`, `eval_S0_tilde_imag(_fast)`, `eval_B_binet`: Mellin-strip kernel pieces.
  - `build_Ftilde_t_spline`, `build_t_quad`, `eval_fc_rho0_accurate`: the aliasing-free evaluator of
    (f_c * rho_0)(c * xi) on sigma = 0.
Moved unchanged from the external proof-audit script (agy_scratch/verify_u1c_attainment_proof.py).
"""

import numpy as np
from scipy import interpolate, optimize, special

# Fundamental constants (matching general_theorems.tex §3, §7.2-§7.3)
K_AI = 2.0 ** (2.0 / 3.0)
C0_AI = (2.0 ** (-1.0 / 3.0)) / np.pi
BETA_1 = (np.pi ** 2 * np.sqrt(3.0)) ** (2.0 / 3.0)
C_SCALE = (np.pi ** 2 / 3.0) ** (1.0 / 3.0)
AI_ZEROS, AIP_ZEROS, _, _ = special.ai_zeros(600)
A1 = AI_ZEROS[0]
A2 = AI_ZEROS[1]
A1P = AIP_ZEROS[0]
A_OPT = abs(A1) / BETA_1
AI_A1P = special.airy(A1P)[0]
AIP_A1 = special.airy(A1)[1]

OM3 = np.exp(2j * np.pi / 3.0)
OM3B = np.exp(-2j * np.pi / 3.0)
EP = np.exp(1j * np.pi / 3.0)
EM = np.exp(-1j * np.pi / 3.0)


def airye_safe(z):
    """Overflow- and AMOS-range-safe evaluation of (airye(z), airye'(z)).
    Uses scipy.special.airye except when |z| > 5.0e4 and |arg z| <= 2.4 (well away from the
    Stokes line arg z = +-pi), where zeta = (2/3)*z^{3/2} > 7.4e6 makes the 4-term DLMF 9.7.5-9.7.6
    asymptotic expansion exact to < 1e-16 while avoiding AMOS zairy's |z| ~ 2.6e5 NaN cliff."""
    z_arr = np.asarray(z, dtype=complex)
    aie = np.empty_like(z_arr)
    aipe = np.empty_like(z_arr)
    big = (np.abs(z_arr) > 5.0e4) & (np.abs(np.angle(z_arr)) <= 2.4)
    if np.any(~big):
        a0, ap0, _, _ = special.airye(z_arr[~big])
        aie[~big] = a0
        aipe[~big] = ap0
    if np.any(big):
        zb = z_arr[big]
        inv_zeta = 1.5 * (zb ** (-1.5))
        c0 = 0.5 / np.sqrt(np.pi)
        s_ai = 1.0 - (5.0 / 72.0) * inv_zeta + (385.0 / 10368.0) * (inv_zeta ** 2) - (85085.0 / 2239488.0) * (inv_zeta ** 3)
        s_aip = 1.0 + (7.0 / 72.0) * inv_zeta - (455.0 / 10368.0) * (inv_zeta ** 2) + (95095.0 / 2239488.0) * (inv_zeta ** 3)
        aie[big] = c0 * (zb ** (-0.25)) * s_ai
        aipe[big] = -c0 * (zb ** 0.25) * s_aip
    return aie, aipe


# ---------------------------------------------------------------------------
# 1. Exact overflow-free vectorized Airy-seed and PWS evaluator
# ---------------------------------------------------------------------------

class RationalAirySeed:
    """Represents F_0(u) =(u)*Ai(u)^2 +(u)*Ai(u)*Ai'(u) +(u)*Ai'(u)^2."""

    def __init__(self, eval_R_fn, eval_F_fn, beta_inf, R0=6.0):
        self.eval_R = eval_R_fn    # array u -> away from poles
        self.eval_F = eval_F_fn    # array u -> F_0(u) entire
        self.beta_inf = float(beta_inf)
        self.R0 = float(R0)

    def eval_F_plus(self, u):
        z = OM3B * u
        aie, aipe = airye_safe(z)
        ex = np.exp(-(4.0 / 3.0) * (z ** 1.5))
        r00, r01, r11 = self.eval_R(u)
        return ((EP ** 2) * r00 * (aie ** 2) + r01 * aie * aipe + (EM ** 2) * r11 * (aipe ** 2)) * ex

    def eval_F_minus(self, u):
        z = OM3 * u
        aie, aipe = airye_safe(z)
        ex = np.exp(-(4.0 / 3.0) * (z ** 1.5))
        r00, r01, r11 = self.eval_R(u)
        return ((EM ** 2) * r00 * (aie ** 2) + r01 * aie * aipe + (EP ** 2) * r11 * (aipe ** 2)) * ex

    def eval_F_diag_neg(self, x):
        """F_0^{diag}(-x) on |arg x| <= pi/4, |x| >= R0 (exponentials cancel identically)."""
        u = -x
        z1 = OM3B * u
        z2 = OM3 * u
        aie1, aipe1 = airye_safe(z1)
        aie2, aipe2 = airye_safe(z2)
        r00, r01, r11 = self.eval_R(u)
        cross = (EP ** 2) * aie1 * aipe2 + (EM ** 2) * aipe1 * aie2
        return 2.0 * r00 * aie1 * aie2 + r01 * cross + 2.0 * r11 * aipe1 * aipe2

    def eval_Ftilde_regime_I(self, wt, n_gl=96):
        """Evaluate tilde{F}_0(i*wt) via Lemma 2.1 on |wt| <= 5, |arg wt| <= 3*pi/4."""
        wt = complex(wt)
        R0 = self.R0
        gl, gw = np.polynomial.legendre.leggauss(n_gl)

        u_hi = 25.0
        u1 = 0.5 * (u_hi + R0) * gl + 0.5 * (u_hi - R0)
        w1 = 0.5 * (u_hi + R0) * gw
        i_seg = np.sum(self.eval_F(u1) * np.exp(wt * u1) * w1)

        r = 0.5 * 24.0 * (gl + 1.0)
        wr = 0.5 * 24.0 * gw
        zp = -R0 + r * OM3
        zm = -R0 + r * OM3B
        i_gp = -np.sum(self.eval_F_plus(zp) * np.exp(wt * zp) * OM3 * wr)
        i_gm = -np.sum(self.eval_F_minus(zm) * np.exp(wt * zm) * OM3B * wr)
        E0 = K_AI * np.exp(-(wt ** 3) / 12.0) * (i_seg + i_gp + i_gm)

        # Smooth algebraic map x = R0 + rho * dir_x with rho = 16 * s^2 / (1 - s)^2 so s=0 and s=1 are smooth
        ang = 0.0j if abs(wt) < 1e-12 else (-0.25j * np.pi if np.imag(wt) >= 0 else +0.25j * np.pi)
        dir_x = np.exp(ang)
        s = 0.5 * (gl + 1.0)
        ws = 0.5 * gw
        rho = 16.0 * (s ** 2) / ((1.0 - s) ** 2)
        drho = 32.0 * s / ((1.0 - s) ** 3) * ws
        x_ray = R0 + rho * dir_x
        f_diag = self.eval_F_diag_neg(x_ray)
        lead_x = (self.beta_inf / (2.0 * np.pi)) * (x_ray ** (-1.5))
        int_R = np.sum((f_diag - lead_x) * np.exp(-wt * x_ray) * dir_x * drho)

        sq = np.sqrt(wt * R0)
        int_lead = (2.0 * (R0 ** (-0.5)) * np.exp(-wt * R0)
                    - 2.0 * np.sqrt(np.pi * wt) * np.exp(-wt * R0) * special.wofz(1j * sq))
        D0 = K_AI * np.exp(-(wt ** 3) / 12.0) * (int_lead * (self.beta_inf / (2.0 * np.pi)) + int_R)
        return E0 + D0

    def eval_Ftilde_imag_axis(self, omega_pos, n_gl=96):
        """Vectorized overflow-free evaluation of tilde{F}_0(-Omega) = tilde{F}_0(i * (i*Omega))
        for an array of real Omega >= 0."""
        om = np.atleast_1d(np.asarray(omega_pos, dtype=float))
        out = np.zeros(om.shape, dtype=complex)
        cut = 2.0 * np.sqrt(self.R0 + 1.0)
        lo = om <= cut
        if np.any(lo):
            for idx in np.where(lo)[0]:
                out[idx] = self.eval_Ftilde_regime_I(1j * om[idx], n_gl=n_gl)
        if np.any(~lo):
            b = 0.5 * om[~lo][:, None]   # shape (M, 1)
            wt = 2j * b
            s0 = 1j * b
            X0 = b ** 2
            gl, gw = np.polynomial.legendre.leggauss(n_gl)
            t01 = 0.5 * (gl + 1.0)[None, :]
            w01 = 0.5 * gw[None, :]

            # Piece 1 (int2): steepest-descent ray s = i*b + x * e^{-i*pi/12}, split at 24/b^2
            # to resolve both the O(1/b^2) F_0^+/F_0^{diag} boundary layer and the O(1/sqrt(b)) saddle!
            dir2 = np.exp(-1j * np.pi / 12.0)
            x_max = 12.0 / np.sqrt(b)
            x_mid = np.minimum(0.5 * x_max, 24.0 / (b ** 2))
            int2 = np.zeros(b.shape[0], dtype=complex)
            for xa, xb in [(np.zeros_like(x_mid), x_mid), (x_mid, x_max)]:
                x = xa + (xb - xa) * t01
                wx = (xb - xa) * w01
                s2 = s0 + x * dir2
                u2 = s2 ** 2
                aie2, aipe2 = airye_safe(u2)
                r00_2, r01_2, r11_2 = self.eval_R(u2)
                env2 = np.exp(-(4.0 / 3.0) * ((s2 - s0) ** 2) * (s2 + 0.5 * s0))
                int2 += np.sum((r00_2 * (aie2 ** 2) + r01_2 * aie2 * aipe2 + r11_2 * (aipe2 ** 2))
                               * env2 * (2.0 * s2) * dir2 * wx, axis=1)

            # Piece 2 (int_diag): x = X0 + rho * e^{-i*pi/4} on [0, 28/b] (where exp(-sqrt(2)*28) < 1e-17)
            dir_x = np.exp(-0.25j * np.pi)
            rho_max = 28.0 / b
            rho = rho_max * t01
            drho = rho_max * w01
            x_ray = X0 + rho * dir_x
            env_d = np.exp(-(4.0 / 3.0) * 1j * (b ** 3) - 2j * b * rho * dir_x)
            int_diag = np.sum(self.eval_F_diag_neg(x_ray) * env_d * dir_x * drho, axis=1)

            # Piece 3 (int_plus): u = -X0 + r * om3 on [0, 20/b]
            r_max_p = 20.0 / b
            r_p = r_max_p * t01
            wr_p = r_max_p * w01
            zp = -X0 + r_p * OM3
            env_p = np.exp(-(4.0 / 3.0) * 1j * (b ** 3) + 2j * b * r_p * OM3)
            int_plus = -np.sum(self.eval_F_plus(zp) * env_p * OM3 * wr_p, axis=1)

            # Piece 4 (int_minus): s = i*b + r * om3 on [0, 12/sqrt(b)]
            r_max_m = 12.0 / np.sqrt(b)
            r_m = r_max_m * t01
            wr_m = r_max_m * w01
            sm = 1j * b + r_m * OM3
            um = sm ** 2
            zm = OM3 * um
            aie_m, aipe_m = airye_safe(zm)
            r00_m, r01_m, r11_m = self.eval_R(um)
            # Exact exponent -(4/3)*(r_m*om3)^2*(1.5j*b + r_m*om3) = -sqrt(3)*b*r_m^2 + 1j*b*r_m^2 - (4/3)*r_m^3
            env_m = np.exp(-np.sqrt(3.0) * b * (r_m ** 2) + 1j * b * (r_m ** 2) - (4.0 / 3.0) * (r_m ** 3))
            int_minus = np.sum(((EM ** 2) * r00_m * (aie_m ** 2) + r01_m * aie_m * aipe_m + (EP ** 2) * r11_m * (aipe_m ** 2))
                               * env_m * (2.0 * sm) * (-OM3 * wr_m), axis=1)

            out[~lo] = K_AI * (int2 + int_diag + int_plus + int_minus)
        return out if np.ndim(omega_pos) > 0 else out[0]

    def eval_Ftilde_right_line(self, sigma_wt, omega_arr, n_gl=96):
        """Vectorized overflow-free evaluation of tilde{F}_0(i * (sigma_wt - i * omega))
        for fixed sigma_wt > 0 (e.g. C_SCALE * c^{1/3}) and real array omega >= 0,
        using the single straight steepest-descent line s(t) = s0 + t * e^{-i*pi/12}
        for t in [-a/cos(pi/12), +inf) plus the vertical imaginary ray above i*(b + a*tan(pi/12)).
        Along s(t), Re[-(4/3)*(s - s0)^2*(s + 0.5*s0)] <= -(0.75*a + b)*t^2 <= 0 everywhere!"""
        a = 0.5 * float(sigma_wt)
        om = np.atleast_1d(np.asarray(omega_arr, dtype=float))
        b = 0.5 * om[:, None]   # >= 0, shape (M, 1)
        s0 = a + 1j * b
        gl, gw = np.polynomial.legendre.leggauss(n_gl)
        t01 = 0.5 * (gl + 1.0)[None, :]
        w01 = 0.5 * gw[None, :]

        ang = np.pi / 12.0
        dir_sd = np.exp(-1j * ang)
        t_hit = a / np.cos(ang)
        b_hit = b + a * np.tan(ang)

        # 1. Vertical ray s = i*y, y in [b_hit, inf) (i.e. u <= -b_hit^2):
        # Split at -X_cut = -max(self.R0, b_hit^2) so [-X_cut, -b_hit^2] has bounded length <= R0,
        # and (-inf, -X_cut] uses non-oscillatory F_diag + F_plus + F_minus!
        min_damp = float(np.min(2.0 * a * (b_hit ** 2 - b ** 2) + (2.0 / 3.0) * (a ** 3)))
        if min_damp > 650.0:
            int_vert = np.zeros(om.shape, dtype=complex)
        else:
            wt_pos = 2.0 * s0
            wt_cube_12 = (wt_pos ** 3) / 12.0
            X_cut = np.maximum(self.R0, b_hit ** 2)
            # Bounded segment u in [-X_cut, -b_hit^2]
            seg_len = X_cut - (b_hit ** 2)
            u_seg_v = -X_cut + seg_len * t01
            wu_seg_v = seg_len * w01
            int_v_seg = np.sum(self.eval_F(u_seg_v) * np.exp(wt_pos * u_seg_v - wt_cube_12) * wu_seg_v, axis=1)
            # F_diag(-x) on x in [X_cut, X_cut + 32 / |wt_pos|] rotated by -pi/6 (Re(wt_pos * e^{-i*pi/6}) >= sqrt(3)*a + b)
            dir_vx = np.exp(-1j * np.pi / 6.0)
            rho_v_max = 32.0 / (np.sqrt(3.0) * a + b)
            rho_v = rho_v_max * t01
            drho_v = rho_v_max * w01
            x_v = X_cut + rho_v * dir_vx
            int_v_diag = np.sum(self.eval_F_diag_neg(x_v) * np.exp(-wt_pos * x_v - wt_cube_12) * dir_vx * drho_v, axis=1)
            # F_plus on u = -X_cut + r * om3 (Re(wt_pos * om3) = -a - sqrt(3)*b < 0!)
            r_vp_max = 24.0
            r_vp = r_vp_max * t01
            wr_vp = r_vp_max * w01
            z_vp = -X_cut + r_vp * OM3
            int_v_plus = -np.sum(self.eval_F_plus(z_vp) * np.exp(wt_pos * z_vp - wt_cube_12) * OM3 * wr_vp, axis=1)
            # F_minus on s = i*sqrt(X_cut) + r * om3
            s_v0 = 1j * np.sqrt(X_cut)
            r_vm_max = 12.0 / np.maximum(1.0, np.sqrt(b))
            r_vm = r_vm_max * t01
            wr_vm = r_vm_max * w01
            sm_v = s_v0 + r_vm * OM3
            um_v = sm_v ** 2
            zm_v = OM3 * um_v
            aie_vm, aipe_vm = airye_safe(zm_v)
            r00_vm, r01_vm, r11_vm = self.eval_R(um_v)
            env_vm = np.exp(-(4.0 / 3.0) * ((sm_v - s0) ** 2) * (sm_v + 0.5 * s0))
            int_v_minus = np.sum(((EM ** 2) * r00_vm * (aie_vm ** 2) + r01_vm * aie_vm * aipe_vm + (EP ** 2) * r11_vm * (aipe_vm ** 2))
                                 * env_vm * (2.0 * sm_v) * (-OM3 * wr_vm), axis=1)
            int_vert = int_v_seg + int_v_diag + int_v_plus + int_v_minus

        # 2. Straight steepest-descent line s(t) = s0 + t * e^{-i*pi/12} on [-t_left, +t_rad]:
        t_rad = 12.0 / np.sqrt(np.maximum(0.4, 0.75 * a + b))
        t_left = np.minimum(t_hit, t_rad)
        int_line = np.zeros(om.shape, dtype=complex)
        for t_lo, t_hi in [(-t_left, np.zeros_like(t_left)), (np.zeros_like(t_rad), t_rad)]:
            t_seg = t_lo + (t_hi - t_lo) * t01
            wt_seg = (t_hi - t_lo) * w01
            s_seg = s0 + t_seg * dir_sd
            u_seg = s_seg ** 2
            aie_s, aipe_s = airye_safe(u_seg)
            r00_s, r01_s, r11_s = self.eval_R(u_seg)
            env_s = np.exp(-(4.0 / 3.0) * ((s_seg - s0) ** 2) * (s_seg + 0.5 * s0))
            integrand_s = (r00_s * (aie_s ** 2) + r01_s * aie_s * aipe_s + r11_s * (aipe_s ** 2)) * env_s * (2.0 * s_seg) * dir_sd
            bad_s = ~np.isfinite(integrand_s)
            if np.any(bad_s):
                wt_mat = np.broadcast_to(2.0 * s0, u_seg.shape)
                integrand_s[bad_s] = (self.eval_F(u_seg[bad_s])
                                      * np.exp(wt_mat[bad_s] * u_seg[bad_s] - (wt_mat[bad_s] ** 3) / 12.0)
                                      * (2.0 * s_seg[bad_s]) * dir_sd)
            int_line += np.sum(integrand_s * wt_seg, axis=1)

        val_pos_im = K_AI * (int_vert + int_line)
        res = np.conj(val_pos_im)
        return res if np.ndim(omega_arr) > 0 else res[0]


def make_one_level_seed(d_par, eta_par):
    def eval_R(u):
        r00 = -(u - A1 + d_par) / ((u - A1) ** 2)
        r01 = np.zeros_like(u, dtype=complex)
        r11 = eta_par / ((u - A1P) ** 2)
        return r00, r01, r11

    def eval_F(u):
        u_arr = np.atleast_1d(np.asarray(u, dtype=complex))
        # Split real negative vs general complex to avoid any airye*exp overflow/underflow
        out = np.zeros(u_arr.shape, dtype=complex)
        is_neg_real = (np.abs(np.imag(u_arr)) < 1e-13) & (np.real(u_arr) <= 4.0)
        if np.any(is_neg_real):
            ur = np.real(u_arr[is_neg_real])
            ai, aip, _, _ = special.airy(ur)
            tmp = np.zeros_like(ur)
            m1 = np.abs(ur - A1) < 1e-5
            if np.any(~m1):
                uu = ur[~m1]
                tmp[~m1] += -(uu - A1 + d_par) * (ai[~m1] ** 2) / ((uu - A1) ** 2)
            if np.any(m1):
                du = ur[m1] - A1
                tmp[m1] += -(AIP_A1 ** 2) * (d_par + du + (A1 / 3.0) * d_par * (du ** 2))
            mp = np.abs(ur - A1P) < 1e-5
            if np.any(~mp):
                uu = ur[~mp]
                tmp[~mp] += eta_par * (aip[~mp] ** 2) / ((uu - A1P) ** 2)
            if np.any(mp):
                du = ur[mp] - A1P
                tmp[mp] += eta_par * (AI_A1P ** 2) * ((A1P ** 2) + A1P * du + (0.25 + A1P ** 3 / 3.0) * (du ** 2))
            out[is_neg_real] = tmp
        if np.any(~is_neg_real):
            uc = u_arr[~is_neg_real]
            aie, aipe = airye_safe(uc)
            ex = np.exp(-(4.0 / 3.0) * (uc ** 1.5))
            tmp = np.zeros_like(uc, dtype=complex)
            m1 = np.abs(uc - A1) < 1e-5
            if np.any(~m1):
                uu = uc[~m1]
                tmp[~m1] += -(uu - A1 + d_par) * (aie[~m1] ** 2) * ex[~m1] / ((uu - A1) ** 2)
            if np.any(m1):
                du = uc[m1] - A1
                tmp[m1] += -(AIP_A1 ** 2) * (d_par + du + (A1 / 3.0) * d_par * (du ** 2))
            mp = np.abs(uc - A1P) < 1e-5
            if np.any(~mp):
                uu = uc[~mp]
                tmp[~mp] += eta_par * (aipe[~mp] ** 2) * ex[~mp] / ((uu - A1P) ** 2)
            if np.any(mp):
                du = uc[mp] - A1P
                tmp[mp] += eta_par * (AI_A1P ** 2) * ((A1P ** 2) + A1P * du + (0.25 + A1P ** 3 / 3.0) * (du ** 2))
            out[~is_neg_real] = tmp
        return out if np.ndim(u) > 0 else out[0]

    return RationalAirySeed(eval_R, eval_F, beta_inf=1.0 + eta_par, R0=5.0)


def make_two_level_seed(A1_val, delta, m_spline=6):
    """Construct repaired two-level seed F_seed^{(2)} = G_0 - d_2 H_theta + eta_2 g_1' - eta_3 f_1."""
    u1 = -BETA_1 * A1_val
    ai_u1, aip_u1, _, _ = special.airy(u1)
    norm_u1 = np.hypot(ai_u1, aip_u1)
    cos_t = -aip_u1 / norm_u1
    sin_t = -ai_u1 / norm_u1

    def S_theta_real(x):
        ai, aip, _, _ = special.airy(x)
        return cos_t * ai - sin_t * aip

    grid = np.linspace(A2 + 1e-9, A1 - 1e-9, 400)
    vals = S_theta_real(grid)
    idx_chg = np.where(vals[:-1] * vals[1:] <= 0)[0][-1]
    z2 = optimize.brentq(S_theta_real, grid[idx_chg], grid[idx_chg + 1], xtol=1e-14)

    K_u1 = aip_u1 ** 2 - u1 * (ai_u1 ** 2)
    N_theta = K_u1 / (norm_u1 ** 2)
    Sp_u1 = -K_u1 / norm_u1
    G0_prime_u1 = (Sp_u1 ** 2) / (u1 - z2)

    delta_0 = 0.5 * BETA_1 * delta
    c_G = 0.25 * G0_prime_u1 * delta_0
    H_sup = 2.0 * (Sp_u1 ** 2)
    f1_sup = 2.0 * (ai_u1 ** 2) / (u1 - A1)
    d2 = min(0.25, 0.25 * c_G / max(H_sup, 1.0))
    eta2 = 0.5 * N_theta * d2 / abs(A1P)
    eta3 = min(0.25, 0.25 * c_G / max(f1_sup, 1.0))
    beta_inf = eta3 + eta2 + (1.0 - d2) * (sin_t ** 2)

    def eval_R(u):
        q_base = 1.0 / ((u - u1) * (u - z2)) - d2 / ((u - u1) ** 2)
        r00 = (cos_t ** 2) * q_base - eta3 / (u - A1)
        r01 = -2.0 * cos_t * sin_t * q_base
        r11 = (sin_t ** 2) * q_base + eta2 / ((u - A1P) ** 2)
        return r00, r01, r11

    def eval_F(u):
        u_arr = np.atleast_1d(np.asarray(u, dtype=complex))
        shape_orig = u_arr.shape
        uf = u_arr.ravel()
        out = np.zeros(uf.shape, dtype=complex)
        is_neg_real = (np.abs(np.imag(uf)) < 1e-13) & (np.real(uf) <= 4.0)
        aie = np.empty_like(uf)
        aipe = np.empty_like(uf)
        ex = np.ones_like(uf)
        if np.any(is_neg_real):
            ur = np.real(uf[is_neg_real])
            ai_r, aip_r, _, _ = special.airy(ur)
            aie[is_neg_real] = ai_r
            aipe[is_neg_real] = aip_r
        if np.any(~is_neg_real):
            uc = uf[~is_neg_real]
            a_c, ap_c = airye_safe(uc)
            aie[~is_neg_real] = a_c
            aipe[~is_neg_real] = ap_c
            ex[~is_neg_real] = np.exp(-(4.0 / 3.0) * (uc ** 1.5))
        Se = cos_t * aie - sin_t * aipe

        near_u1 = np.abs(uf - u1) < 1e-5
        near_z2 = (~near_u1) & (np.abs(uf - z2) < 1e-5)
        reg = ~(near_u1 | near_z2)
        if np.any(reg):
            uu = uf[reg]
            out[reg] += (Se[reg] ** 2) * ex[reg] * (1.0 / ((uu - u1) * (uu - z2)) - d2 / ((uu - u1) ** 2))
        if np.any(near_u1 | near_z2):
            th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            for idx_pt in np.where(near_u1 | near_z2)[0]:
                w_c = uf[idx_pt] + 1e-3 * np.exp(1j * th)
                ai_c, aip_c, _, _ = special.airy(w_c)
                S_c = cos_t * ai_c - sin_t * aip_c
                out[idx_pt] += np.mean((S_c ** 2) * (1.0 / ((w_c - u1) * (w_c - z2)) - d2 / ((w_c - u1) ** 2)))

        mp = np.abs(uf - A1P) < 1e-5
        if np.any(~mp):
            uu = uf[~mp]
            out[~mp] += eta2 * (aipe[~mp] ** 2) * ex[~mp] / ((uu - A1P) ** 2)
        if np.any(mp):
            du = uf[mp] - A1P
            out[mp] += eta2 * (AI_A1P ** 2) * ((A1P ** 2) + A1P * du + (0.25 + A1P ** 3 / 3.0) * (du ** 2))

        m1 = np.abs(uf - A1) < 1e-5
        if np.any(~m1):
            uu = uf[~m1]
            out[~m1] += -eta3 * (aie[~m1] ** 2) * ex[~m1] / (uu - A1)
        if np.any(m1):
            du = uf[m1] - A1
            out[m1] += -eta3 * (AIP_A1 ** 2) * du

        out = out.reshape(shape_orig)
        return out if np.ndim(u) > 0 else out[0]

    R0_val = max(6.0, abs(u1) + 2.0, abs(z2) + 2.0)
    seed = RationalAirySeed(eval_R, eval_F, beta_inf=beta_inf, R0=R0_val)
    params = dict(u1=u1, z2=z2, cos_t=cos_t, sin_t=sin_t, N_theta=N_theta,
                  d2=d2, eta2=eta2, eta3=eta3, delta_0=delta_0, m=m_spline)
    return seed, params


def eval_M_psi(w, delta_0, m=6):
    w_arr = np.atleast_1d(np.asarray(w, dtype=complex))
    z = C_SCALE * delta_0 * w_arr / (2.0 * m)
    out = np.ones_like(w_arr, dtype=complex)
    small = np.abs(z) < 1e-4
    if np.any(~small):
        zz = z[~small]
        # Write exp(-m*zz)*sinh(zz)^m = ((1 - exp(-2*zz))/(2*zz))^m for Re(zz)>=0 to prevent overflow at large Re(w)!
        pos_re = np.real(zz) >= 0
        res_ns = np.empty_like(zz)
        if np.any(pos_re):
            zp = zz[pos_re]
            res_ns[pos_re] = ((1.0 - np.exp(-2.0 * zp)) / (2.0 * zp)) ** m
        if np.any(~pos_re):
            zn = zz[~pos_re]
            res_ns[~pos_re] = np.exp(-m * zn) * ((np.sinh(zn) / zn) ** m)
        out[~small] = res_ns
    if np.any(small):
        zz = z[small]
        out[small] = np.exp(-m * zz) * ((1.0 + (zz ** 2) / 6.0 + (zz ** 4) / 120.0) ** m)
    return out if np.ndim(w) > 0 else out[0]


# ---------------------------------------------------------------------------
# 2. Mellin-strip kernel & fast precomputed evaluator of (f_c * rho_0)(c * xi)
# ---------------------------------------------------------------------------

def eval_H_strip(zeta):
    zeta = complex(zeta)
    gl, gw = np.polynomial.legendre.leggauss(64)
    t = 0.5 * zeta * (gl + 1.0)
    wt = 0.5 * zeta * gw
    val_log = np.zeros_like(t, dtype=complex)
    sm = np.abs(t) < 1e-5
    if np.any(~sm):
        tt = t[~sm]
        val_log[~sm] = np.log((1.0 - tt) * np.tan(0.5 * np.pi * tt) / tt)
    if np.any(sm):
        tt = t[sm]
        val_log[sm] = np.log(0.5 * np.pi) - tt - 0.5 * (tt ** 2) + (np.pi ** 2 / 12.0) * (tt ** 2)
    return np.sum(val_log * wt)


def eval_S0_tilde_imag(tau):
    """Exact Im(tilde{S}_0(i*tau)) for real tau, avoiding small-x cancellation."""
    tau_arr = np.atleast_1d(np.asarray(tau, dtype=float))
    gl, gw = np.polynomial.legendre.leggauss(64)
    s01 = 0.5 * (gl + 1.0)
    w01 = 0.5 * gw
    u = tau_arr[:, None] * s01[None, :]
    x = 0.5 * np.pi * np.abs(u)
    lg = np.zeros_like(x)
    sm = x < 0.05
    if np.any(~sm):
        xx = x[~sm]
        e2 = np.exp(-2.0 * xx)
        lg[~sm] = np.log1p(-e2) - np.log1p(e2) - np.log(xx)
    if np.any(sm):
        xx = x[sm]
        lg[sm] = -(xx ** 2) / 3.0 + (7.0 / 90.0) * (xx ** 4) - (62.0 / 2835.0) * (xx ** 6) + (127.0 / 18900.0) * (xx ** 8)
    im_s = np.sum(lg * w01[None, :], axis=1) * tau_arr
    return im_s if np.ndim(tau) > 0 else im_s[0]


_TAU_SPL_NODES = np.linspace(0.0, 6.0, 2401)
_S0_IMAG_SPL = interpolate.make_interp_spline(_TAU_SPL_NODES, eval_S0_tilde_imag(_TAU_SPL_NODES), k=5)


def eval_S0_tilde_imag_fast(tau_pos):
    """Fast 1e-15 spline evaluation of Im(tilde{S}_0(i*tau)) on tau >= 0."""
    t_arr = np.asarray(tau_pos, dtype=float)
    in_range = t_arr <= 6.0
    if np.all(in_range):
        return _S0_IMAG_SPL(t_arr)
    out = np.empty_like(t_arr)
    out[in_range] = _S0_IMAG_SPL(t_arr[in_range])
    out[~in_range] = eval_S0_tilde_imag(t_arr[~in_range])
    return out


def eval_B_binet(w):
    return special.loggamma(w) - ((w - 0.5) * np.log(w) - w + 0.5 * np.log(2.0 * np.pi))


def build_Ftilde_t_spline(seed, v_max, dt=0.01):
    """Build quintic B-spline of C^infty map t = sqrt(v) -> tilde{F}_0(-C_SCALE * t^2) on [0, sqrt(v_max)]."""
    T = np.sqrt(float(v_max))
    n_pts = int(np.ceil(T / dt)) + 1
    t_nodes = np.linspace(0.0, T, n_pts)
    vals = seed.eval_Ftilde_imag_axis(C_SCALE * (t_nodes ** 2), n_gl=96)
    spl_re = interpolate.make_interp_spline(t_nodes, np.real(vals), k=5)
    spl_im = interpolate.make_interp_spline(t_nodes, np.imag(vals), k=5)
    return float(v_max), spl_re, spl_im


def build_t_quad(T, npan, n_gl=16):
    edges = np.linspace(0.0, T, int(npan) + 1)
    gl, gw = np.polynomial.legendre.leggauss(n_gl)
    a = edges[:-1, None]
    b = edges[1:, None]
    t = (0.5 * (b - a) * gl[None, :] + 0.5 * (b + a)).ravel()
    wt = (0.5 * (b - a) * gw[None, :]).ravel()
    return t, wt


def eval_fc_rho0_accurate(c_val, xi_arr, seed, delta_0, m=6, use_smoothing=True, precomp=None, eig=-1):
    """Accurate overflow-free and aliasing-free evaluation of (f_c * rho_0)(c * xi) on sigma = 0,
    using t = sqrt(v) (removing the v^{1/2} branch singularity at v = 0) and phase-adapted panels.
    eig = -1 (default): the -1 eigenfunction with multiplier W(zeta/eps) - W((1-zeta)/eps);
    eig = +1: the +1 eigenfunction with multiplier W(zeta/eps) + W((1-zeta)/eps)."""
    eps = c_val ** (-1.0 / 3.0)
    c13 = c_val ** (1.0 / 3.0)
    if precomp is not None:
        v_max, spl_re, spl_im = precomp
    else:
        v_max = max(64.0, 28.0 / max(delta_0, 0.15) if use_smoothing else 225.0)
        v_max, spl_re, spl_im = build_Ftilde_t_spline(seed, v_max)

    T = np.sqrt(v_max)
    # Build smooth quintic spline for entire dual term t -> tilde{F}_0(i*C_SCALE*(c^{1/3} - i*t^2))
    t_d_nodes = np.linspace(0.0, T, 301)
    ft_d_nodes = seed.eval_Ftilde_right_line(C_SCALE * c13, C_SCALE * (t_d_nodes ** 2), n_gl=80)
    spl_d_re = interpolate.make_interp_spline(t_d_nodes, np.real(ft_d_nodes), k=5)
    spl_d_im = interpolate.make_interp_spline(t_d_nodes, np.imag(ft_d_nodes), k=5)

    def eval_on_t_grid(t, wt, xis_sub):
        vv = t * t
        jac = 2.0 * t * wt
        tau_pos = eps * vv
        ft_imag = spl_re(t) + 1j * spl_im(t)
        mp_imag = eval_M_psi(1j * vv, delta_0, m=m) if use_smoothing else np.ones_like(vv)
        ft_dual = spl_d_re(t) + 1j * spl_d_im(t)
        mp_dual = eval_M_psi(c13 - 1j * vv, delta_0, m=m) if use_smoothing else np.ones_like(vv)
        W_diff = mp_imag * ft_imag + eig * mp_dual * ft_dual
        im_S0 = eval_S0_tilde_imag_fast(tau_pos)
        B_c_pos = eval_B_binet(c_val * (1.0 - 1j * tau_pos)) - eval_B_binet(c_val)
        pref_K = ((1.0 - 1j * tau_pos) ** (-0.5)) * np.exp(B_c_pos + 1j * c_val * im_S0) * W_diff * jac
        L_sub = np.log((np.pi ** 2) * xis_sub)
        phases = np.exp(1j * c_val * L_sub[:, None] * tau_pos[None, :])
        return (eps / (np.pi * xis_sub)) * np.sum(np.real(phases * pref_K[None, :]), axis=1)

    xi_in = np.atleast_1d(np.asarray(xi_arr, dtype=float))
    L_abs = np.abs(np.log((np.pi ** 2) * xi_in))
    rates = 2.0 * T * (c_val ** (2.0 / 3.0)) * np.maximum(L_abs, 1e-3) * 1.2 + 60.0
    npans = np.ceil(rates * T / (2.0 * np.pi) / 2.5).astype(int) + 50

    if np.max(npans) <= 700:
        t, wt = build_t_quad(T, int(np.max(npans)), n_gl=16)
        out = eval_on_t_grid(t, wt, xi_in)
    else:
        out = np.empty(xi_in.shape, dtype=float)
        lo_mask = npans <= 700
        if np.any(lo_mask):
            t, wt = build_t_quad(T, int(np.max(npans[lo_mask])), n_gl=16)
            out[lo_mask] = eval_on_t_grid(t, wt, xi_in[lo_mask])
        for idx_hi in np.where(~lo_mask)[0]:
            t, wt = build_t_quad(T, int(npans[idx_hi]), n_gl=16)
            out[idx_hi] = eval_on_t_grid(t, wt, xi_in[idx_hi:idx_hi + 1])[0]

    return out if np.ndim(xi_arr) > 0 else out[0]
