#!/usr/bin/env python3
"""Verifier for Theorem ctu.5 (w,Q) sharp upper transfer, general-delta C11(2), and Prop. PM.6(1)-(2).

Checks for constant_term_universality.tex, constant_term_slit_strip.tex, and a research note:
  [1] Exact SymPy closed forms for B_{0,ev}(0;0), C_pre^{(0)}(xi_*), C_sub^{up,(w,Q)}(xi_*) for arbitrary
      (w,Q) (confirming w-independence at xi_* and Virasoro (6*pi)^{1/3}*(27 - 16*sqrt(2))), and exact
      PM.6 crossover mu_0 = 3*pi*(27 - 16*sqrt(2))/32, cross-checked against 50-dps mpmath as x -> xi_*+.
  [2] Exact (w,Q) transfer identities: C_sub^{up,(w,Q)}(x) = (xi_*/x)^{w-1} C_sub^{up,(1,Q)}(x),
      G_geo^{(w,Q)}(x) == G_geo^{Vir}(x) on the lobe x < xi_*, and Hermitian symmetry of H_{Hank,p}.
  [3] Finite-c~ (c~ in {400, 1600, 6400}) order-(w-1) Hankel comb evaluation for N=1 NS (w=1),
      U(1)xVir (w=2, c_1 < 0), and W_3 (w=2, c_1 < 0) at chi'_1(0) and chi'_3 against
      C_pre^{(w,Q)} c~^{1/3} I_half + C_sub^{up,(w,Q)} c~^{-1/3} J_{3/2}, plus negative regressions.
  [4] General-delta Lemma C11(2) & Prop. PM.6(1)-(2) checks: SymPy proof of the nonzero i*delta*s odd
      regularizer term (c_3/c_1 = (6*pi)^{2/3}/40 > 0) and flat eta_k = 1/4 negative regression.
Claim class: exact-symbolic checks and high-precision numerical regressions on finite instances; not proofs.
"""

import math
import mpmath as mp
import numpy as np
import scipy.integrate as si
import scipy.special as sc
from scipy.interpolate import CubicSpline
import sympy as sp

mp.mp.dps = 35
PI, S2 = mp.pi, mp.sqrt(2)
XI = mp.asinh(1) / PI
KTIP = 4 * mp.power(2, mp.mpf(3) / 4) / (9 * mp.sqrt(PI))
BETA = (3 * PI * KTIP / 2) ** (mp.mpf(2) / 3)
KAPPA = (3 * PI / 2) ** (mp.mpf(2) / 3)
KAPPA0 = (3 * S2 / (2 * PI**2)) ** (mp.mpf(1) / 3)
A1 = abs(mp.airyaizero(1))


def check_exact_closed_forms_tip():
    print("[1] Exact SymPy closed forms for C_pre(xi_*), C_sub^{up,(w,Q)}(xi_*), and PM.6 mu_0")
    s, u, xi = sp.symbols("s u xi", positive=True)
    S_Q = sp.Symbol("S_Q", real=True)
    k0 = (3 * sp.sqrt(2) / (2 * sp.pi**2)) ** sp.Rational(1, 3)

    z_u = (sp.pi * u)**2 / 2 + (sp.pi * u)**4 / 24
    F_m_xi = sp.expand(sp.series((z_u / sp.sqrt(2) - z_u**2 / (4 * sp.sqrt(2))) / sp.pi, u, 0, 5).removeO())
    phi_u = sp.integrate(sp.Rational(4, 3) * sp.pi * F_m_xi, (u, 0, u))
    c2_v = sp.Symbol("c2_v")
    c2_val = sp.solve(sp.series(phi_u.subs(u, k0 * s + c2_v * s**3) - s**3 / 3, s, 0, 6).removeO().coeff(s, 5), c2_v)[0]
    v_s = k0 * s + c2_val * s**3
    y_s = sp.series((sp.pi * v_s + (sp.pi * v_s)**3 / 6) / (sp.sqrt(1 + (1 + (sp.pi * v_s)**2 / 2)**2) + sp.sqrt(2)), s, 0, 4).removeO()
    Fv_s, Fpv_s = sp.series(xi + F_m_xi.subs(u, v_s), s, 0, 4).removeO(), sp.series(sp.diff(F_m_xi, u).subs(u, v_s), s, 0, 4).removeO()

    B0_ev_ser = sp.series(
        4 * (1 - y_s**2)**2 / (1 + y_s**2)**2 * sp.sqrt(1 + 6 * y_s**2 + y_s**4)
        * sp.sqrt(xi) * sp.sqrt(s * Fpv_s) / y_s * sp.diff(v_s, s) * (1 - 4 * sp.pi * S_Q * (Fv_s - xi)), s, 0, 4
    ).removeO()
    B0_0 = sp.simplify(B0_ev_ser.subs(s, 0))
    Cpre_sym = sp.simplify(2 * sp.sqrt(2 / (3 * xi)) * B0_0)
    Csub_sym = sp.simplify(-2 * sp.sqrt(2 * sp.pi / (3 * xi)) * B0_ev_ser.coeff(s, 2))
    assert sp.simplify(B0_0 - 8 * 6**sp.Rational(1, 6) * sp.sqrt(xi) / sp.pi**sp.Rational(5, 6)) == 0
    assert sp.simplify(Cpre_sym - 16 * 6**sp.Rational(2, 3) / (3 * sp.pi**sp.Rational(5, 6))) == 0
    assert sp.simplify(Csub_sym - (3 * (6 * sp.pi)**sp.Rational(1, 3) + 16 * 2**sp.Rational(5, 6) * (3 * sp.pi)**sp.Rational(1, 3) * S_Q)) == 0

    Csub_Vir = sp.simplify(Csub_sym.subs(S_Q, 2 / ((1 + sp.sqrt(2))**4 - 1)))
    mu0_Vir = sp.simplify(sp.pi * k0 * Csub_Vir / (sp.sqrt(2 * sp.pi) * Cpre_sym))
    assert sp.simplify(Csub_Vir - (6 * sp.pi)**sp.Rational(1, 3) * (27 - 16 * sp.sqrt(2))) == 0
    assert sp.simplify(mu0_Vir - 3 * sp.pi * (27 - 16 * sp.sqrt(2)) / 32) == 0

    mp.mp.dps = 50
    xi50, s2_50 = mp.asinh(1) / mp.pi, mp.sqrt(2)
    ktip50 = 4 * mp.power(2, mp.mpf(3) / 4) / (9 * mp.sqrt(mp.pi))
    beta50 = (3 * mp.pi * ktip50 / 2) ** (mp.mpf(2) / 3)
    rt = mp.mpf("1e-12")
    xt = xi50 + rt
    at = -mp.power(2, mp.mpf(2) / 3) * beta50 * rt * (1 + mp.pi * rt / (30 * s2_50) + 19 * mp.pi**2 * rt**2 / 1575)
    sst, vxt = mp.sqrt(-at), mp.acosh(mp.sinh(mp.pi * xt)) / mp.pi
    fpxt = mp.sinh(mp.pi * vxt) / mp.sqrt(1 + mp.cosh(mp.pi * vxt)**2)
    yxt = mp.sqrt((mp.cosh(mp.pi * xt) - s2_50) / (mp.cosh(mp.pi * xt) + s2_50))
    Wsl = mp.sqrt(xt / xi50) * ((1 - mp.exp(-4 * mp.pi * xt)) / (1 - mp.exp(-4 * mp.pi * xi50)))**2 / ((1 - yxt**2) * mp.sqrt(1 + 6 * yxt**2 + yxt**4))
    B0_ma = (4 * (1 - yxt**2) / (1 + yxt**2)**2) * (mp.sqrt(sst * xt * fpxt) / yxt) * mp.sqrt(3 * sst / (2 * mp.pi * fpxt)) / Wsl
    B0_z = 4 * (mp.sqrt(xi50 * mp.pi / s2_50) / (mp.pi / (2 * s2_50))) * mp.sqrt(at / ((4 * mp.pi / 3) * (xi50 - xt)))
    csub50 = -2 * mp.sqrt(2 * mp.pi / (3 * xt)) * (B0_z - B0_ma) / at
    csub_ex50, mu0_50 = (6 * mp.pi) ** (mp.mpf(1) / 3) * (27 - 16 * s2_50), 3 * mp.pi * (27 - 16 * s2_50) / 32
    assert abs(csub50 - csub_ex50) < mp.mpf("2e-11")
    mp.mp.dps = 35
    print(f"  [1] C_sub^Vir(xi_*)={mp.nstr(csub_ex50, 15)}, mu_0={mp.nstr(mu0_50, 15)} (50-dps diff={mp.nstr(abs(csub50 - csub_ex50), 4)}): PASS")
    return Csub_sym, S_Q, c2_val


def check_wQ_identities_and_combs(Csub_sym, S_Q_sym):
    print("[2] (w,Q) scaling, lobe G_geo^{(w,Q)} vs G_geo^{Vir} (numerical), & Hermitian H_{Hank,p}")
    p_s, k_s = sp.symbols("p_s k_s", positive=True)
    sr, si_s, c1, c3 = sp.symbols("sr si_s c1 c3", real=True)
    H_first = lambda z: 1 - sp.I * (4 * p_s**2 - 1) / (8 * k_s * (c1 * z + c3 * z**3 - sp.I / 2))
    assert sp.simplify(H_first(-sr + sp.I * si_s) - sp.conjugate(H_first(sr + sp.I * si_s))) == 0

    s2_f, xi_f, ktip_f = float(S2), float(XI), float(KTIP)
    beta_f, kappa_f, kappa0_f, a1_f = float(BETA), float(KAPPA), float(KAPPA0), float(A1)
    gl_x, gl_w = np.polynomial.legendre.leggauss(100)
    yv_q, wy_q = 0.5 * (gl_x + 1.0), 0.5 * gl_w
    xv_q = np.arccosh(s2_f * (1.0 + yv_q**2) / (1.0 - yv_q**2)) / math.pi
    vx_q = np.arccosh(np.maximum(1.0, np.sinh(math.pi * xv_q))) / math.pi
    t_pos, dt_q = ((1.0 - yv_q) / (1.0 + yv_q))**2, 4.0 * (1.0 - yv_q) / (1.0 + yv_q)**3 * wy_q
    ai_z = -sc.ai_zeros(1100)[0]
    gl2_pts = np.array([-0.5 / math.sqrt(3.0), 0.5 / math.sqrt(3.0)])
    gl6_x, gl6_w = np.polynomial.legendre.leggauss(6)
    g3_x, g3_w = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)]), np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    csub_vir_tip = float((6.0 * math.pi)**(1.0 / 3.0) * (27.0 - 16.0 * s2_f))

    def log_neg_T(y_s, b_r):
        T_v = -np.tanh(0.5 * math.pi * (b_r - y_s)) * np.tanh(0.5 * math.pi * (b_r + y_s))
        ang = np.unwrap(np.angle(T_v), axis=1)
        return np.log(np.abs(T_v)) + 1j * (ang - np.round(ang[:, [0]] / (2.0 * math.pi)) * (2.0 * math.pi))

    rs_tab = math.sqrt(3.4 - xi_f) * (0.05 * np.linspace(0.0, 1.0, 220) + 0.95 * np.linspace(0.0, 1.0, 220)**2)
    N_tab = np.zeros_like(rs_tab)
    for idx in range(1, len(rs_tab)):
        N_tab[idx] = N_tab[idx - 1] + si.quad(lambda u: (4.0 / (3.0 * math.pi)) * math.acosh(max(1.0, math.sinh(math.pi * (xi_f + u * u)))) * u,
                                              rs_tab[idx - 1], rs_tab[idx], epsabs=1e-13, epsrel=1e-13)[0]
    tau_ov_r = np.where(rs_tab > 0.0, (N_tab / ktip_f)**(2.0 / 3.0) / np.maximum(1e-30, rs_tab**2), 1.0)
    tau_ov_r[0] = 1.0
    sp_tau_ov_r = CubicSpline(rs_tab, tau_ov_r, bc_type=((1, 0.0), "not-a-knot"))

    grids = {}
    for cp_f in [400.0, 1600.0, 6400.0]:
        u0 = 2.5 * cp_f**(-1.0 / 3.0)
        sc_t, delta_f = 4.0 * u0 * u0, 4.0 * math.log(cp_f) / cp_f
        xe = np.concatenate([np.linspace(0.0, u0, 181)[:-1], np.linspace(u0, 4.0 * u0, 301)[:-1],
                             4.0 * u0 + (1.35 - 4.0 * u0) * (0.15 * np.linspace(0.0, 1.0, 151) + 0.85 * np.linspace(0.0, 1.0, 151)**2)])
        xm, dxi = 0.5 * (xe[:-1] + xe[1:]), xe[1:] - xe[:-1]
        st = np.maximum(0.0, xm - u0)
        um = xm - 1j * 0.08 * st**3 / (sc_t * u0 + st**3)
        dum = 1.0 - 1j * 0.08 * (3.0 * st**2 * sc_t * u0) / (sc_t * u0 + st**3)**2 * (xm > u0)
        bm, Fvm = um + 0.5j, np.arcsinh(np.cosh(math.pi * um)) / math.pi
        Fpvm = np.sinh(math.pi * um) / np.sqrt(1.0 + np.cosh(math.pi * um)**2)
        ywm = np.sinh(math.pi * um) / (np.sqrt(1.0 + np.cosh(math.pi * um)**2) + s2_f)
        zm = (1.0 - 1j * ywm) / (1.0 + 1j * ywm)
        x0s = np.concatenate([[0.0], xm[:-1]])
        xx_g = 0.5 * (x0s + xm)[:, None] + 0.5 * (xm - x0s)[:, None] * g3_x[None, :]
        sl_g = np.maximum(0.0, xx_g - u0)
        uu_g = xx_g - 1j * 0.08 * sl_g**3 / (sc_t * u0 + sl_g**3)
        du_g = 1.0 - 1j * 0.08 * (3.0 * sl_g**2 * sc_t * u0) / (sc_t * u0 + sl_g**3)**2 * (xx_g > u0)
        Phi0_m = -1j * (4.0 * math.pi / 3.0) * np.cumsum(0.5 * (xm - x0s) * np.sum(g3_w[None, :] * (np.arcsinh(np.cosh(math.pi * uu_g)) / math.pi) * du_g, axis=1))
        grids[cp_f] = (dxi, um, dum, bm, Fvm, Fpvm, ywm, zm, Phi0_m, np.sqrt((1.0 - zm) / (1.0 - (1.0 - delta_f) * zm)), delta_f)

    families = [("Virasoro", 1, [(1.0, 2)], float(3 + 6 / PI - 16 * S2 * XI)),
                ("N=1 NS", 1, [(0.5, 2)], float(3 - 2 / PI - 8 * S2 * XI)),
                ("U(1)xVir", 2, [(1.0, 2)], float(3 + 6 / PI - 16 * S2 * XI + 2)),
                ("W_3", 2, [(1.0, 4), (2.0, 2)], float(13 + 22 / PI + 32 * mp.sqrt(3) / 9 - 64 * S2 * XI))]
    lobe_vals = []
    for fam_name, w_val, mu_mults, g1_ex in families:
        p_val = w_val - 1
        lq_arr = lambda xa: sum(ml * np.log(-np.expm1(-4.0 * math.pi * mu * xa) / (-math.expm1(-4.0 * math.pi * mu * xi_f))) for mu, ml in mu_mults)
        lq_sc = lambda xs: sum(ml * math.log(-math.expm1(-4.0 * math.pi * mu * xs) / (-math.expm1(-4.0 * math.pi * mu * xi_f))) for mu, ml in mu_mults)
        Up = (w_val - 0.5) * np.log(xv_q / xi_f) + lq_arr(xv_q) - np.log(1.0 - yv_q**2) - 0.5 * np.log(1.0 + 6.0 * yv_q**2 + yv_q**4)
        Un = Up + (w_val - 0.5) * np.log(np.hypot(vx_q, 0.5) / xv_q) + 0.5 * np.log(yv_q) + 1.5 * np.log(1.0 + yv_q**2) - 1.5 * math.log(2.0)

        def log_G_slit(y):
            if y == 0.0:
                return 0.0, 0.0
            t0, xv = ((1.0 - y) / (1.0 + y))**2, math.acosh(s2_f * (1.0 + y * y) / (1.0 - y * y)) / math.pi
            U0 = (w_val - 0.5) * np.log(xv / xi_f) + lq_sc(xv) - math.log(1.0 - y * y) - 0.5 * math.log(1.0 + 6.0 * y * y + y**4)

            def sub_gl(a, b):
                yq, wq = 0.5 * (b - a) * gl_x + 0.5 * (b + a), 0.5 * (b - a) * gl_w
                tq, dtq = ((1.0 - yq) / (1.0 + yq))**2, 4.0 * (1.0 - yq) / (1.0 + yq)**3 * wq
                xvq = np.arccosh(s2_f * (1.0 + yq**2) / (1.0 - yq**2)) / math.pi
                Upq = (w_val - 0.5) * np.log(xvq / xi_f) + lq_arr(xvq) - np.log(1.0 - yq**2) - 0.5 * np.log(1.0 + 6.0 * yq**2 + yq**4)
                return float(np.sum((Upq - U0) * dtq / ((tq - t0) * (1.0 - tq * t0))))

            in_ = float(np.sum(Un * dt_q / ((-t_pos - t0) * (1.0 + t_pos * t0))))
            return U0, -((1.0 - t0 * t0) / math.pi) * (-U0 * math.log(t0) / (1.0 - t0 * t0) + sub_gl(0.0, y) + sub_gl(y, 1.0) + in_)

        # Check lobe G_geo^{(w,Q)}(xl) == G_geo^{Vir}(xl) at xl = 0.24 < xi_* (zr in (0,1) inside Omega)
        xl = 0.24
        zr = math.sqrt((s2_f - math.cosh(math.pi * xl)) / (s2_f + math.cosh(math.pi * xl)))
        Wz = ((1.0 + 1j * zr) / (1.0 - 1j * zr))**2
        lG_zr = -float(np.real(np.sum((1.0 / (math.pi * 1j)) * (Wz**2 - 1.0)
                                      * (Up / ((t_pos - Wz) * (1.0 - t_pos * Wz)) + Un / ((-t_pos - Wz) * (1.0 + t_pos * Wz))) * dt_q)))
        u_fit = np.linspace(1e-5, 0.06, 18)
        g_odd_zr2 = float(np.polyval(np.polyfit(u_fit, [log_G_slit(math.sqrt(u))[1] / math.sqrt(u) for u in u_fit], 8), -zr * zr))
        lobe_vals.append(((xl / xi_f)**(w_val - 0.5)) * math.exp(lq_sc(xl) - (lG_zr - zr * g_odd_zr2)))
        if fam_name == "Virasoro":
            continue

        yg = np.linspace(0.0, 0.95, 160)
        re_im = [log_G_slit(yy) for yy in yg]
        sp_re_y, sp_im_y = CubicSpline(yg, [p[0] for p in re_im], bc_type=((1, 0.0), "not-a-knot")), CubicSpline(yg, [p[1] for p in re_im], bc_type=((2, 0.0), "not-a-knot"))
        sp_th_rs = CubicSpline(rs_tab, [0.0 if i == 0 else log_G_slit(math.sqrt((math.cosh(math.pi * (xi_f + rs * rs)) - s2_f) / (math.cosh(math.pi * (xi_f + rs * rs)) + s2_f)))[1]
                                        for i, rs in enumerate(rs_tab)], bc_type=((2, 0.0), "not-a-knot"))
        csub_tip = float(sp.N(Csub_sym.subs(S_Q_sym, sp.Float(sum(ml * mu / math.expm1(4.0 * math.pi * mu * xi_f) for mu, ml in mu_mults), 30)), 25))

        e_chi1, e_chi3, neg_wrong_q, neg_wrong_p = [], [], 0.0, 0.0
        for cp_f in [400.0, 1600.0, 6400.0]:
            dxi, um, dum, bm, Fvm, Fpvm, ywm, zm, Phi0_m, md_m, delta_f = grids[cp_f]
            lg_iy = np.zeros_like(ywm, dtype=complex)
            nr = (np.abs(ywm.imag) < 0.025) & (ywm.real < 0.93)
            yr_n, dy_n = ywm.real[nr], 1j * ywm.imag[nr]
            lg_iy[nr] = ((sp_re_y(yr_n) + 1j * sp_im_y(yr_n)) + (sp_re_y(yr_n, 1) + 1j * sp_im_y(yr_n, 1)) * dy_n
                         + 0.5 * (sp_re_y(yr_n, 2) + 1j * sp_im_y(yr_n, 2)) * dy_n**2 + (1.0 / 6.0) * (sp_re_y(yr_n, 3) + 1j * sp_im_y(yr_n, 3)) * dy_n**3)
            if np.any(~nr):
                Wc = (((1.0 + 1j * (1j * ywm[~nr])) / (1.0 - 1j * (1j * ywm[~nr])))**2)[:, None]
                lg_iy[~nr] = -(np.sum((1.0 / (math.pi * 1j)) * (Wc**2 - 1.0) / ((t_pos[None, :] - Wc) * (1.0 - t_pos[None, :] * Wc)) * (Up * dt_q)[None, :], axis=1)
                               + np.sum((1.0 / (math.pi * 1j)) * (Wc**2 - 1.0) / ((-t_pos[None, :] - Wc) * (1.0 + t_pos[None, :] * Wc)) * (Un * dt_q)[None, :], axis=1))
            Fst_m = ((Fvm / (-1j * bm))**p_val) * (4.0 * (1.0 - ywm**2) / (1.0 + ywm**2)**2) * (np.sqrt(Fvm * Fpvm) / ywm) / np.exp(lg_iy) * (zm**3) / np.sqrt(bm)

            lam_f, Nsp = (ktip_f * cp_f)**(-2.0 / 3.0), int(0.06 * cp_f)
            rs_g = np.linspace(0.0, math.sqrt(3.2 - xi_f), 2200)
            xg, taug = xi_f + rs_g**2, (rs_g**2) * sp_tau_ov_r(rs_g)
            yg_c = np.sqrt(np.maximum(0.0, (np.cosh(math.pi * xg) - s2_f) / (np.cosh(math.pi * xg) + s2_f)))
            dphig = -sp_th_rs(rs_g) + 0.5 * (np.arctan(-yg_c) - np.arctan(-(1.0 - delta_f) * yg_c))
            Mcg = cp_f * ktip_f * taug**1.5 + dphig / (2.0 * math.pi)
            idx_m = int(np.searchsorted(rs_g, 0.2 * math.sqrt(lam_f)))
            assert np.all(np.diff(Mcg[idx_m:]) > 0.0) and Mcg[idx_m] < 0.3
            sp_x_Mc = CubicSpline(Mcg[idx_m:], xg[idx_m:])
            htg = taug + np.where(rs_g > 0.0, dphig / (3.0 * math.pi * ktip_f * np.sqrt(np.maximum(1e-30, taug))), 3.0 * (-g1_ex - 0.5 * delta_f) / (8.0 * s2_f)) / cp_f
            assert np.all(np.diff(htg) > 0.0)
            sp_x_ht = CubicSpline(htg, xg)

            K_max = int(Mcg[-1]) - 2
            ks = np.arange(1, K_max + 1, dtype=float)
            chi_sh, dchi_sh = sp_x_Mc(ks - 0.25), sp_x_Mc(ks - 0.25, 1)
            chi_p = chi_sh.copy()
            chi_p[0] = float(sp_x_ht(lam_f * a1_f / kappa_f))
            lk = min(2 * Nsp, K_max)
            us = np.clip(ks[1:lk] / float(Nsp) - 1.0, 0.0, 1.0)
            thv = np.where(ks[1:lk] <= Nsp, 1.0, 1.0 - (3.0 * us**2 - 2.0 * us**3))
            chi_p[1:lk] = sp_x_ht(thv * (lam_f * ai_z[ks[1:lk].astype(int) - 1] / kappa_f) + (1.0 - thv) * np.interp(chi_sh[1:lk], xg, htg))
            yxp = np.sqrt(np.maximum(0.0, (np.cosh(math.pi * chi_p) - s2_f) / (np.cosh(math.pi * chi_p) + s2_f)))
            Rp = (4.0 * yxp**2 / (1.0 + yxp**2)**2) * ((2.0 * yxp / np.hypot(delta_f, (2.0 - delta_f) * yxp))**0.5
                                                       / np.maximum(1e-30, ((1.0 + yxp**2) / (1.0 + (1.0 - delta_f)**2 * yxp**2))**0.25))
            eta_k = np.arccosh(1.0 + np.maximum(0.0, Rp)) / (2.0 * math.pi)
            eta_k[0] = 0.0
            eps_p = eta_k * dchi_sh

            Phi1_m = 1j * math.pi + log_neg_T(chi_p[[0], None], bm[None, :])[0]
            x15 = float(sp_x_Mc(1.25))
            rsq, wrsq = 0.5 * math.sqrt(x15 - xi_f) * (gl6_x + 1.0), 0.5 * math.sqrt(x15 - xi_f) * gl6_w
            xqi = xi_f + rsq**2
            yqi = np.sqrt(np.maximum(0.0, (np.cosh(math.pi * xqi) - s2_f) / (np.cosh(math.pi * xqi) + s2_f)))
            Mcq = cp_f * ktip_f * ((rsq**2) * sp_tau_ov_r(rsq))**1.5 + (-sp_th_rs(rsq) + 0.5 * (np.arctan(-yqi) - np.arctan(-(1.0 - delta_f) * yqi))) / (2.0 * math.pi)
            Phi1_m -= 2.5 * log_neg_T(np.array([[x15]]), bm[None, :])[0] - np.sum(
                (4.0 * Mcq * rsq * wrsq)[:, None] * (-math.pi / np.sinh(math.pi * (bm[None, :] - xqi[:, None])) + math.pi / np.sinh(math.pi * (bm[None, :] + xqi[:, None]))), axis=0)
            for k0 in range(1, K_max, 2000):
                k1 = min(K_max, k0 + 2000)
                Phi1_m += np.sum(log_neg_T(chi_p[k0:k1, None] + 1j * eps_p[k0:k1, None], bm[None, :]) + log_neg_T(chi_p[k0:k1, None] - 1j * eps_p[k0:k1, None], bm[None, :])
                                 - log_neg_T(sp_x_Mc(ks[k0:k1] - 0.25 + gl2_pts[0])[:, None], bm[None, :]) - log_neg_T(sp_x_Mc(ks[k0:k1] - 0.25 + gl2_pts[1])[:, None], bm[None, :]), axis=0)

            def eval_pt(x_pt, v_ai):
                kx = (4.0 * math.pi / 3.0) * cp_f * x_pt
                act = -(4.0 * math.pi * cp_f / 3.0) * float(np.sum(np.real(md_m * Fst_m * np.exp(cp_f * Phi0_m + 1j * kx * um + Phi1_m) * ((bm / x_pt)**p_val) * sc.hankel1e(p_val, kx * bm) * bm * dum) * dxi))
                rs = math.sqrt(max(0.0, x_pt - xi_f))
                ax = -(2.0**(2.0 / 3.0)) * beta_f * (rs * rs) * float(sp_tau_ov_r(rs))
                ss, vx = math.sqrt(-ax), math.acosh(math.sinh(math.pi * x_pt)) / math.pi
                fpx = math.sinh(math.pi * vx) / math.hypot(1.0, math.cosh(math.pi * vx))
                yx = math.sqrt((math.cosh(math.pi * x_pt) - s2_f) / (math.cosh(math.pi * x_pt) + s2_f))
                lW = (w_val - 0.5) * math.log(x_pt / xi_f) + lq_sc(x_pt) - math.log(1.0 - yx * yx) - 0.5 * math.log(1.0 + 6.0 * yx * yx + yx**4)
                B0_ma = (4.0 * (1.0 - yx * yx) / (1.0 + yx * yx)**2) * (math.sqrt(ss * x_pt * fpx) / yx) * math.sqrt(3.0 * ss / (2.0 * math.pi * fpx)) * math.exp(-lW)
                B0_0 = ((xi_f / x_pt)**p_val) * 4.0 * (math.sqrt(xi_f * math.pi / s2_f) / (math.pi / (2.0 * s2_f))) * math.sqrt(ax / ((4.0 * math.pi / 3.0) * (xi_f - x_pt)))
                csub = -2.0 * math.sqrt(2.0 * math.pi / (3.0 * x_pt)) * (B0_0 - B0_ma) / ax
                etad = math.asin(s2_f * (2.0 * delta_f - delta_f**2) / (2.0 - 2.0 * delta_f + delta_f**2)) / math.pi
                rhs = (4.0 * math.pi / 3.0) * si.quad(lambda t: x_pt - math.asinh(math.cos(math.pi * t)) / math.pi, 0.0, etad)[0]
                sigd = etad / kappa0_f
                for _ in range(7):
                    sigd -= (-ax * sigd - sigd**3 / 3.0 - rhs) / (-ax - sigd**2)
                cpre = 2.0 * math.sqrt(2.0 / (3.0 * x_pt)) * B0_ma * math.sqrt((2.0 / (2.0 - delta_f)) * yx / math.hypot(yx, delta_f / (2.0 - delta_f))) * ((ss**2 + sigd**2)**0.25 / math.sqrt(ss))
                t_reg, Xv = cp_f**(1.0 / 3.0) * sigd, (2.0**(2.0 / 3.0)) * v_ai
                Ih = math.sqrt(math.pi) * si.quad(lambda w: 2.0 * math.exp(-t_reg * w * w) * sc.airy(w * w - Xv)[0], 0.0, math.sqrt(Xv + 25.0), limit=200)[0]
                Jv = si.quad(lambda w: 2.0 * w * w * math.exp(-t_reg * w * w) * sc.airy(w * w - Xv)[0], 0.0, math.sqrt(Xv + 25.0), limit=200)[0]
                return act, cpre * cp_f**(1.0 / 3.0) * Ih + csub * cp_f**(-1.0 / 3.0) * Jv, cpre, Ih, Jv, ax

            a1_v, p1_v, cpre1, Ih1, Jv1, _ = eval_pt(chi_p[0], a1_f)
            a3_v, p3_v, _, _, _, _ = eval_pt(float(sp_x_ht(lam_f * ai_z[2] / kappa_f)), ai_z[2])
            e_chi1.append(float(abs(a1_v - p1_v) * cp_f**(1.0 / 3.0)))
            e_chi3.append(float(abs(a3_v - p3_v) * cp_f**(2.0 / 3.0)))
            if cp_f == 6400.0:
                neg_wrong_q = float(abs(a1_v - (cpre1 * cp_f**(1.0 / 3.0) * Ih1 + csub_vir_tip * cp_f**(-1.0 / 3.0) * Jv1)) * cp_f**(1.0 / 3.0))
                if p_val > 0:
                    x8 = float(sp_x_ht(lam_f * ai_z[7] / kappa_f))
                    a8, _, cp8, Ih8, Jv8, ax8 = eval_pt(x8, ai_z[7])
                    rs8 = math.sqrt(max(0.0, x8 - xi_f))
                    vx8 = math.acosh(math.sinh(math.pi * x8)) / math.pi
                    fpx8 = math.sinh(math.pi * vx8) / math.hypot(1.0, math.cosh(math.pi * vx8))
                    yx8 = math.sqrt((math.cosh(math.pi * x8) - s2_f) / (math.cosh(math.pi * x8) + s2_f))
                    lW8 = (w_val - 0.5) * math.log(x8 / xi_f) + lq_sc(x8) - math.log(1.0 - yx8 * yx8) - 0.5 * math.log(1.0 + 6.0 * yx8 * yx8 + yx8**4)
                    B0_ma8 = (4.0 * (1.0 - yx8 * yx8) / (1.0 + yx8 * yx8)**2) * (math.sqrt(math.sqrt(-ax8) * x8 * fpx8) / yx8) * math.sqrt(3.0 * math.sqrt(-ax8) / (2.0 * math.pi * fpx8)) * math.exp(-lW8)
                    B0_nop8 = 4.0 * (math.sqrt(xi_f * math.pi / s2_f) / (math.pi / (2.0 * s2_f))) * math.sqrt(ax8 / ((4.0 * math.pi / 3.0) * (xi_f - x8)))
                    csub_nop8 = -2.0 * math.sqrt(2.0 * math.pi / (3.0 * x8)) * (B0_nop8 - B0_ma8) / ax8
                    neg_wrong_p = float(abs(a8 - (cp8 * cp_f**(1.0 / 3.0) * Ih8 + csub_nop8 * cp_f**(-1.0 / 3.0) * Jv8)) * cp_f**(1.0 / 3.0))

        assert e_chi1[2] < 0.60 * e_chi1[1] and e_chi1[1] < 0.80 * e_chi1[0] and max(e_chi3) < 8.0
        assert (fam_name == "U(1)xVir" or neg_wrong_q > 5.0) and (p_val == 0 or neg_wrong_p > 10.0)
        print(f"  [3:{fam_name:8s}] C_sub(xi_*)={csub_tip:.5f}; chi'_1*c~^(1/3)={[round(x, 3) for x in e_chi1]}, chi'_3*c~^(2/3)={[round(x, 3) for x in e_chi3]}: PASS")
    max_gd = max(abs(v - lobe_vals[0]) for v in lobe_vals[1:])
    # lobe identity holds exactly (analytic); the numerical agreement is limited by the Gauss-Legendre/polyfit pipeline
    assert max_gd < 1e-4
    # actual Hermitian-symmetry check of H_{Hank,p}(s) = 1 - i(4p^2-1)/(8 k (V(s) - i/2)) with V odd, V(-conj s) = -conj V(s)
    herm_err = 0.0
    for pp in (0, 1, 2, 3):
        for sv in (0.3 + 0.2j, -0.1 + 0.4j, 0.7 - 0.1j):
            kx = 50.0
            Vf = lambda z: z * (1.0 + 0.3 * z * z)  # odd, real on reals: V(-conj z) = -conj V(z)
            H = lambda z: 1.0 - 1j * (4 * pp * pp - 1) / (8.0 * kx * (Vf(z) - 0.5j))
            herm_err = max(herm_err, abs(H(-np.conj(sv)) - np.conj(H(sv))))
    assert herm_err < 1e-14
    print(f"  [2] H_{{Hank,p}} Hermitian err={herm_err:.1e} (toy odd V, p=0..3); lobe G_geo^(w,Q) - G_geo^Vir max diff={max_gd:.3e} (numerical, tol 1e-4): PASS")


def check_general_delta_and_pm6(c2_val):
    print("[4] General-delta C11(2) regularizer odd term & Prop. PM.6(1)-(2) regressions")
    s_sym, s_t, c3 = sp.symbols("s_sym s_t c3", positive=True)
    M_ser = sp.series(sp.sqrt((1 + c3 * s_sym**2) / (1 + c3 * (s_sym**2 - sp.I * s_t * s_sym - s_t**2))), s_sym, 0, 2).removeO()
    assert sp.simplify(M_ser.coeff(s_sym, 1) / (sp.I * c3 * s_t) - 1 / (2 * (1 - c3 * s_t**2)**sp.Rational(3, 2))) == 0

    vs = (3 * sp.sqrt(2) / (2 * sp.pi**2))**sp.Rational(1, 3) * s_sym + c2_val * s_sym**3
    ys = sp.series((sp.pi * vs + (sp.pi * vs)**3 / 6) / (sp.sqrt(1 + (1 + (sp.pi * vs)**2 / 2)**2) + sp.sqrt(2)), s_sym, 0, 4).removeO()
    c3_ratio = sp.simplify(ys.coeff(s_sym, 3) / ys.coeff(s_sym, 1))
    assert sp.simplify(c3_ratio - (6 * sp.pi)**sp.Rational(2, 3) / 40) == 0

    ai_zeros = [-float(mp.airyaizero(k)) for k in range(1, 56)]
    eps_u = [0.0] + [0.25 * (ai_zeros[k] - ai_zeros[k - 1]) for k in range(1, 54)]
    R1_flat = math.prod(1.0 + eps_u[k]**2 / (ai_zeros[0] - ai_zeros[k])**2 for k in range(1, 52))
    pi_sum = sum((eps_u[n]**2 / (ai_zeros[n] - ai_zeros[0])) * math.prod(((-ai_zeros[n] + ai_zeros[k])**2 + eps_u[k]**2) / (-ai_zeros[n] + ai_zeros[k])**2
                                                                         for k in range(1, 52) if k != n) for n in range(1, 40))
    assert pi_sum > 0.30 and 1.08 < R1_flat < 1.12
    print(f"  [4] c3/c1=(6*pi)^(2/3)/40={float(c3_ratio.evalf()):.6f}>0; flat eta=1/4 sum Pi_n(0)={pi_sum:.5f} (>>n^-1/3), R_1={R1_flat:.5f}: PASS")


def main():
    Csub_sym, S_Q_sym, c2_val = check_exact_closed_forms_tip()
    check_wQ_identities_and_combs(Csub_sym, S_Q_sym)
    check_general_delta_and_pm6(c2_val)
    print("\nPASS: verify_ctu5_and_pm6_transfer ([1], [2], [3], [4])")


if __name__ == "__main__":
    main()
