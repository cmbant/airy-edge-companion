#!/usr/bin/env python3
"""Fast checks for the sharp O(c'^{-1} log c') upper mechanism, finite-c' band density, and PM.6.

Verifies, for constant_term_slit_strip.tex and a research note:
  [1] Global tip-kernel identity -(a_1 lam/kappa) d_y K(x, xi_*) = eps_tip(x) - a_1/(kappa sigma(x))
      for x > xi_*, smoothness across xi_* (value 7 pi/(15 sqrt(2))), and the Hadamard eps -> 0+
      Virasoro tip-dipole identity of Lemma PM.4 / Lemma C14(c).
  [2] Two-point secant Weierstrass division at {-a, -sigma_delta^2}, q(q+a) cross-term polynomial
      identity, and 1D Parseval test at c' * eta_delta = 8 log c' showing all higher
      (c' eta_delta)^{-1/2 - m} powers of h_{0,vac} cancel against I_half + secant J_{3/2} to
      O(c'^{-7/3} (log c')^{1/2}), plus negative regression omitting secant J_{3/2}.
  [3] Exact Airy-ODE identity (d_u + X) E_J(v, u) = S(v, u), J_{3/2}(v, 0^+) = 2^{1/3} pi (Ai'^2 + v Ai^2),
      Wronskian identity v'(n) = 1 / Ai'(a_n)^2, and square-completion bound I_half + M >= (1/2) 2^{2/3} pi^{3/2} Ai^2 - C(...).
  [4] Proposition PM.6(1)-(2) first-cell regularizer threshold shift at c'^{-1}: exact symbolic
      mu_crit = 3 pi/(2 sqrt(2)), true crossover mu_0 = 1.28783200... < mu_crit (from C_sub^up(xi_*) =
      11.63693043...), strict negativity of e^{c'L(chi'_1)} (-h_0^hat(t(chi'_1))) for all mu > mu_0,
      and Remark PM.5a CFU baseline d_3^CFU = -0.182403906461490...
  [5] Direct finite-c' comb Hankel transform comparison (c' in {500, 2000, 8000}): evaluates actual
      e^{c'L(x)} (-h_0^hat(c' x^2/3)) for the full comb h_0 = E_delta B_D at x = chi'_1(0) and chi'_3,
      verifying O(c'^{-2/3}) convergence to C_pre(x) c'^{1/3} I_half + C_sub^up(x) c'^{-1/3} J_{3/2}
      with the true C_sub^up(x) (and O(c'^{-1/3}) failure if C_sub^up is omitted or double-counted).
Claim class: exact-symbolic / high-precision numerical checks of finite instances; not proofs.
"""

import math
import mpmath as mp
import numpy as np
import scipy.integrate as si
import scipy.special as sc
from scipy.interpolate import CubicSpline
import sympy as sp

mp.mp.dps = 35

PI = mp.pi
S2 = mp.sqrt(2)
XI = mp.asinh(1) / PI
KTIP = 4 * mp.power(2, mp.mpf(3) / 4) / (9 * mp.sqrt(PI))
BETA = (3 * PI * KTIP / 2) ** (mp.mpf(2) / 3)
KAPPA = (3 * PI / 2) ** (mp.mpf(2) / 3)
KAPPA0 = (3 * S2 / (2 * PI**2)) ** (mp.mpf(1) / 3)
CSTAR = 2 * XI / (3 * BETA)
ALPHA_C = XI / (2 * S2 * PI)
A1 = abs(mp.airyaizero(1))
AI1_SQ = mp.airyai(-A1, derivative=1) ** 2
G1 = 3 + 6 / PI - 16 * S2 * XI
G3 = 7 - 18 / PI - 16 * S2 * XI / 3
GAMMA0 = (21 * PI - 78 + 8 * S2 * PI * XI) / 40


def tau_of_x(x):
    r = x - XI
    if abs(r) < mp.mpf('1e-11'):
        return r * (1 + PI * r / (30 * S2) + 19 * PI**2 * r**2 / 1575)
    if r > 0:
        j_int = mp.quad(lambda t: 2 * t * (mp.mpf(4) / (3 * PI))
                        * mp.acosh(max(mp.mpf(1), mp.sinh(PI * (XI + r * t**2)))) / mp.sqrt(r), [0, 1])
        return r * (j_int / (2 * KTIP)) ** (mp.mpf(2) / 3)
    mr = -r
    j_int = mp.quad(lambda t: 2 * t * (mp.mpf(4) / (3 * PI))
                    * mp.acos(min(mp.mpf(1), mp.sinh(PI * (XI - mr * t**2)))) / mp.sqrt(mr), [0, 1])
    return -mr * (j_int / (2 * KTIP)) ** (mp.mpf(2) / 3)


def check_global_tip_kernel_and_hadamard():
    print("[1] Global tip-kernel identity & Lemma PM.4 Virasoro Hadamard eps -> 0+ limit")
    r_s = sp.Symbol("r_s", positive=True)
    dy_logT_ser = sp.series(
        -2 * sp.pi * (sp.sqrt(2) + sp.pi * r_s + sp.sqrt(2) * (sp.pi * r_s)**2 / 2)
        / ((1 + sp.sqrt(2) * sp.pi * r_s + (sp.pi * r_s)**2 / 2)**2 - 1),
        r_s, 0, 2
    ).removeO()
    inv_tau_ser = sp.series(1 / (r_s * (1 + sp.pi * r_s / (30 * sp.sqrt(2)))), r_s, 0, 2).removeO()
    tip_val = sp.simplify(sp.limit(dy_logT_ser + inv_tau_ser, r_s, 0))
    assert sp.simplify(tip_val - 7 * sp.pi / (15 * sp.sqrt(2))) == 0

    cp0 = mp.mpf('400')
    lam0 = (KTIP * cp0) ** (-mp.mpf(2) / 3)
    max_id_err = mp.mpf(0)
    for dx in ['0.01', '0.05', '0.15']:
        x = XI + mp.mpf(dx)
        cx = mp.cosh(PI * x)
        y2 = (cx - S2) / (cx + S2)
        sig = tau_of_x(x) / lam0
        dyK = -2 * PI * cx / (mp.sinh(PI * x)**2 - 1) + 1 / tau_of_x(x)
        lhs = -(A1 * lam0 / KAPPA) * dyK
        rhs = (A1 / (BETA * cp0**(mp.mpf(2) / 3))) * (PI / (2 * S2)) * (1 / y2 - y2) - A1 / (KAPPA * sig)
        max_id_err = max(max_id_err, abs(lhs - rhs))
    assert max_id_err < mp.mpf('1e-30')

    y_sym = sp.Symbol("y_sym", positive=True)
    def_int = sp.simplify(sp.integrate((1 - y_sym**2) * (y_sym**(-2) - y_sym**2) / y_sym**2, (y_sym, r_s, 1))
                          - (1 / (3 * r_s**3) - 1 / r_s + r_s - r_s**3 / 3))
    assert def_int == 0
    print(f"  [1] d_y K(xi_*, xi_*)=7*pi/(15*sqrt(2)); tip identity err={mp.nstr(max_id_err, 4)}; "
          "PM.4 Virasoro Hadamard constant=0: PASS")


def check_secant_parseval_hvac():
    print("[2] Secant Weierstrass division & 1D Parseval test of all-orders h_{0,vac} capture")
    q, a, ah, sig = sp.symbols("q a ah sig")
    B0, B1, B2, B3 = sp.symbols("B0 B1 B2 B3")
    F_poly = B0 + B1 * q + B2 * q**2 + B3 * q**3
    Q_sec = sp.simplify((F_poly.subs(q, -sig**2) - F_poly.subs(q, -a)) / (a - sig**2))
    R_ev = sp.simplify((F_poly - F_poly.subs(q, -a) - (q + a) * Q_sec) / ((q + a) * (q + sig**2)))
    assert sp.simplify(R_ev - (B2 + B3 * (q - a - sig**2))) == 0
    assert sp.simplify(Q_sec.subs(sig, 0) - (F_poly.subs(q, 0) - F_poly.subs(q, -a)) / a) == 0
    assert sp.simplify(
        q * (q + a) - ((q + ah) * (q + sig**2) + (q + ah) * (a - ah - sig**2) - ah * (a - ah))
    ) == 0

    moms = {0: mp.sqrt(PI) / 2, 2: mp.sqrt(PI) / 16, 4: 3 * mp.sqrt(PI) / 128,
            6: 15 * mp.sqrt(PI) / 1024, 8: 105 * mp.sqrt(PI) / 8192}

    def hat_poly(coeffs, z):
        u0 = 1j * z / 8
        tot = mp.mpc(0)
        for k, ck in enumerate(coeffs):
            if ck == 0:
                continue
            tot += ck * sum(mp.binomial(k, j) * moms[j] * (u0**(k - j)) for j in range(0, k + 1, 2))
        return mp.exp(-z * z / 16) * tot

    def mul_p(p1, p2):
        out = [mp.mpf(0)] * (len(p1) + len(p2) - 1)
        for i, c1 in enumerate(p1):
            for j, c2 in enumerate(p2):
                out[i + j] += c1 * c2
        return out

    w_p = [mp.mpf('1'), -mp.mpf('0.5'), mp.mpf('0.3')]
    rem_c73 = []
    nosec_scaled = []
    for cp_i in [200, 800, 3200]:
        cp = mp.mpf(cp_i)
        eta = 8 * mp.log(cp) / cp
        tilde_eta = cp * eta

        def rem_z(z):
            s = z / cp
            fac = mp.exp(1j * PI / 4) / mp.sqrt(z + 1j * tilde_eta)
            c0 = s * s + eta * eta
            p_R = mul_p([s * s, mp.mpf(1)],
                        [c0 * (mp.mpf('0.2') + mp.mpf('0.05') * (s * s - eta * eta)), -mp.mpf('0.05') * c0])
            return mp.re(fac * mp.exp(1j * z**3 / (3 * cp**2)) * hat_poly(mul_p(w_p, p_R), z))

        def nosec_z(z):
            s = z / cp
            fac = mp.exp(1j * PI / 4) / mp.sqrt(z + 1j * tilde_eta)
            p_Q = [mp.mpf('0.7') + mp.mpf('0.2') * s**2 + mp.mpf('0.05') * s**4,
                   -mp.mpf('0.2') - mp.mpf('0.05') * s**2, mp.mpf('0.05')]
            p_N = mul_p([s * s, mp.mpf(1)], p_Q)
            return mp.re(fac * mp.exp(1j * z**3 / (3 * cp**2)) * hat_poly(mul_p(w_p, p_N), z))

        I_rem = (cp**(-mp.mpf(1) / 3) / mp.sqrt(2 * PI)) * mp.quad(rem_z, [-25, 0, 25])
        I_nosec = (cp**(-mp.mpf(1) / 3) / mp.sqrt(2 * PI)) * mp.quad(nosec_z, [-25, 0, 25])
        rem_c73.append(float(abs(I_rem) * cp**(mp.mpf(7) / 3) / mp.sqrt(mp.log(cp))))
        nosec_scaled.append(float(abs(I_nosec) * cp**(mp.mpf(1) / 3) * mp.log(cp)**mp.mpf('1.5')))

    assert max(rem_c73) < 0.8 and abs(rem_c73[-1] - rem_c73[-2]) < 0.02
    assert min(nosec_scaled) > 0.003
    print(f"  [2] |I_rem| * c'^(7/3) / log^(1/2) at c'=200,800,3200: {[round(x, 5) for x in rem_c73]} "
          f"(omitting secant J_3/2 gives c'^(-1/3)*log^(-3/2) coeff {round(nosec_scaled[-1], 5)}): PASS")


def check_airy_ode_and_wronskian():
    print("[3] Exact Airy-ODE identity (d_u + X) E_J = S(v, u), Wronskian v'(n), & square-completion bound")
    v_t = mp.mpf('4.0879')
    u_t = mp.mpf('0.03')
    X_t = mp.power(2, mp.mpf(2) / 3) * v_t

    def J32_mp(v, u):
        X = mp.power(2, mp.mpf(2) / 3) * v
        return mp.quad(lambda w: 2 * w**2 * mp.exp(-u * w**2) * mp.airyai(w**2 - X),
                       [0, mp.sqrt(X), mp.sqrt(X + 16), mp.inf])

    def EJ_mp(v, u):
        X = mp.power(2, mp.mpf(2) / 3) * v
        return J32_mp(v, u) - mp.sqrt(X) * mp.exp(-u * X)

    h_u = mp.mpf('1e-7')
    lhs_ode = (EJ_mp(v_t, u_t + h_u) - EJ_mp(v_t, u_t - h_u)) / (2 * h_u) + X_t * EJ_mp(v_t, u_t)
    K1_val = mp.quad(lambda w: 2 * mp.exp(-u_t * w**2) * mp.airyai(w**2 - X_t, derivative=1),
                     [0, mp.sqrt(X_t), mp.sqrt(X_t + 16), mp.inf])
    Ihalf_val = mp.sqrt(PI) * mp.quad(lambda w: 2 * mp.exp(-u_t * w**2) * mp.airyai(w**2 - X_t),
                                      [0, mp.sqrt(X_t), mp.sqrt(X_t + 16), mp.inf])
    rhs_ode = mp.mpf('0.5') * K1_val + (u_t / (2 * mp.sqrt(PI))) * Ihalf_val - u_t**2 * J32_mp(v_t, u_t)
    ode_err = abs(lhs_ode - rhs_ode)
    assert ode_err < mp.mpf('1e-13')

    j_zero_num = J32_mp(A1, mp.mpf(0))
    j_zero_exact = mp.power(2, mp.mpf(1) / 3) * PI * AI1_SQ
    assert abs(j_zero_num - j_zero_exact) < mp.mpf('1e-28')

    max_wron = mp.mpf(0)
    for n_idx in [1, 2, 5]:
        an = mp.airyaizero(n_idx)
        lhs_w = 1 / (PI**2 * mp.airybi(an)**2)
        rhs_w = mp.airyai(an, derivative=1) ** 2
        max_wron = max(max_wron, abs(lhs_w - rhs_w))
    assert max_wron < mp.mpf('1e-30')

    max_ratio = 0.0
    for tau_f in [1e-4, 1e-3, 1e-2, 1e-1]:
        for vf in [1.5, float(A1), 4.0879, 4.15, 7.944, 12.829, 25.0]:
            X = (2.0**(2.0 / 3.0)) * vf
            I_h = math.sqrt(math.pi) * si.quad(
                lambda w: 2.0 * math.exp(-tau_f * w * w) * sc.airy(w * w - X)[0], 0.0, math.sqrt(X + 20.0), limit=200
            )[0]
            M_v = (2.0**(-1.0 / 3.0)) * math.sqrt(math.pi / vf) * (1.0 - math.exp(-tau_f * X))
            ai_sq = (2.0**(2.0 / 3.0)) * (math.pi**1.5) * (sc.airy(-vf)[0] ** 2)
            neg_part = max(0.0, -(I_h + M_v - 0.5 * ai_sq))
            max_ratio = max(max_ratio, neg_part / (tau_f * vf**(-2.5) + (tau_f**2) * vf**(-1.5)))
    assert max_ratio < 0.5
    # E_J(v, 0^+) = -(2^{1/3}/(4v)) cos(4 v^{3/2}/3) + O(v^{-5/2}) (Lemma C11 proof, Ihalf-bnds)
    ej_scaled = []
    for vv in [mp.mpf(50), mp.mpf(200), mp.mpf(800)]:
        j0 = mp.power(2, mp.mpf(1) / 3) * PI * (mp.airyai(-vv, derivative=1) ** 2 + vv * mp.airyai(-vv) ** 2)
        e_j0 = j0 - mp.sqrt(mp.power(2, mp.mpf(2) / 3) * vv)
        lead = -mp.power(2, mp.mpf(1) / 3) / (4 * vv) * mp.cos(mp.mpf(4) / 3 * vv ** mp.mpf('1.5'))
        ej_scaled.append(abs(e_j0 - lead) * vv ** mp.mpf('2.5'))
    assert max(ej_scaled) < 2
    print(f"  [3] ODE err={mp.nstr(ode_err, 3)}, Wronskian err={mp.nstr(max_wron, 3)}, "
          f"square-completion max ratio={max_ratio:.6f} (< 0.5); "
          f"|E_J(v,0+) + 2^(1/3) cos(4v^(3/2)/3)/(4v)| v^(5/2) at v=50,200,800: "
          f"{[mp.nstr(x, 3) for x in ej_scaled]}: PASS")


def check_d3_obstruction_and_cfu_baseline():
    print("[4] Proposition PM.6(1)-(2) first-cell threshold shift & Remark PM.5a d_3^CFU baseline")
    mu_s = sp.Symbol("mu_s", positive=True)
    mu_crit_sym = sp.solve(sp.Eq((4 * sp.pi / 3) * (sp.sqrt(2) / sp.pi) * mu_s, 2 * sp.pi), mu_s)[0]
    assert sp.simplify(mu_crit_sym - 3 * sp.pi / (2 * sp.sqrt(2))) == 0

    def F_v(v): return mp.asinh(mp.cosh(PI * v)) / PI
    def Fp_v(v): return mp.sinh(PI * v) / mp.sqrt(1 + mp.cosh(PI * v)**2)
    def y_v(v): return mp.sinh(PI * v) / (mp.sqrt(1 + mp.cosh(PI * v)**2) + S2)
    def W_slit(y):
        x = mp.acosh(S2 * (1 + y**2) / (1 - y**2)) / PI
        return mp.sqrt(x / XI) * ((1 - mp.exp(-4 * PI * x)) / (1 - mp.exp(-4 * PI * XI)))**2 / (
            (1 - y**2) * mp.sqrt(1 + 6 * y**2 + y**4)
        )

    s_sm = mp.mpf('1e-5')
    v_s = KAPPA0 * s_sm
    for _ in range(5):
        ph = (4 * PI / 3) * mp.quad(lambda u: F_v(u) - XI, [0, v_s])
        v_s -= (ph - s_sm**3 / 3) / ((4 * PI / 3) * (F_v(v_s) - XI))
    Vs_sm = s_sm**2 / ((4 * PI / 3) * (F_v(v_s) - XI))
    ys_sm = y_v(v_s)
    B0_0 = 4 * (mp.sqrt(XI * PI / S2) / (PI / (2 * S2))) * mp.sqrt(KAPPA0)
    psi0_0 = G1 * (PI / (2 * S2)) * KAPPA0
    res_phase_sm = (G1 * ys_sm + G3 * ys_sm**3) - psi0_0 * s_sm
    Bs_ev = ((4 * (1 - ys_sm**2) / (1 + ys_sm**2)**2) * (mp.sqrt(F_v(v_s) * Fp_v(v_s)) / (ys_sm * W_slit(ys_sm)))
             * mp.sqrt(s_sm) * Vs_sm * mp.cos(res_phase_sm))
    Csub_tip = -2 * mp.sqrt(2 * PI / (3 * XI)) * ((Bs_ev - B0_0) / s_sm**2)
    Cpre_tip = 2 * mp.sqrt(2 / (3 * XI)) * B0_0

    mu_0 = (PI * KAPPA0 * Csub_tip) / (mp.sqrt(2 * PI) * Cpre_tip)
    mu_crit = 3 * PI / (2 * S2)
    assert mp.mpf('1.2878') < mu_0 < mp.mpf('1.2879') and mu_0 < mu_crit

    val_at_crit = mp.power(2, mp.mpf(1) / 3) * PI * AI1_SQ * (
        -(mp.sqrt(2 * PI) / (PI * KAPPA0)) * Cpre_tip * mu_crit + Csub_tip
    )
    assert val_at_crit < mp.mpf('-35.0')

    c0_star = 3 * (1 + 2 / PI) * XI / (4 * S2) - 4 * XI**2
    e1 = 2 * XI / 3
    e2 = mp.mpf(1) / 3 - PI * XI / (45 * S2)
    e3 = -PI / (45 * S2) - 46 * PI**2 * XI / 6300
    p_c = A1 / BETA
    q_c = c0_star / e1
    d3_cfu = e2 * q_c**2 + e3 * p_c**3 - c0_star * GAMMA0
    assert abs(d3_cfu - mp.mpf('-0.18240390646149007')) < mp.mpf('1e-15')
    print(f"  [4] mu_0={mp.nstr(mu_0, 9)} < mu_crit={mp.nstr(mu_crit, 9)}; "
          f"coeff(mu_crit)={mp.nstr(val_at_crit, 7)} < 0; d_3^CFU={mp.nstr(d3_cfu, 15)}: PASS")


def check_finite_c_comb_band_density():
    print("[5] Finite-c' actual comb -h_0^hat band-density comparison (c' in {500, 2000, 8000})")
    s2_f, xi_f, ktip_f = math.sqrt(2.0), float(XI), float(KTIP)
    beta_f, kappa_f, kappa0_f, a1_f = float(BETA), float(KAPPA), float(KAPPA0), float(A1)
    em4_xi = -math.expm1(-4.0 * math.pi * xi_f)

    gl_x, gl_w = np.polynomial.legendre.leggauss(120)
    yv_q, wy_q = 0.5 * (gl_x + 1.0), 0.5 * gl_w
    xv_q = np.arccosh(s2_f * (1.0 + yv_q**2) / (1.0 - yv_q**2)) / math.pi
    vx_q = np.arccosh(np.maximum(1.0, np.sinh(math.pi * xv_q))) / math.pi
    em4_xq = -np.expm1(-4.0 * math.pi * xv_q)
    U_pos_q = (0.5 * np.log(xv_q / xi_f) + 2.0 * np.log(em4_xq / em4_xi)
               - np.log(1.0 - yv_q**2) - 0.5 * np.log(1.0 + 6.0 * yv_q**2 + yv_q**4))
    U_neg_q = (0.5 * np.log(np.hypot(vx_q, 0.5) / xi_f) + 2.0 * np.log(em4_xq / em4_xi)
               - np.log(1.0 - yv_q**2) - 0.5 * np.log(1.0 + 6.0 * yv_q**2 + yv_q**4)
               + 0.5 * np.log(yv_q) + 1.5 * np.log(1.0 + yv_q**2) - 1.5 * math.log(2.0))
    t_pos_q = ((1.0 - yv_q) / (1.0 + yv_q))**2
    dt_q = 4.0 * (1.0 - yv_q) / (1.0 + yv_q)**3 * wy_q

    def log_G_outer_vec(z_arr):
        z = np.asarray(z_arr, dtype=complex)
        W = ((1.0 + 1j * z) / (1.0 - 1j * z))**2
        W_c, tp = W[:, None], t_pos_q[None, :]
        ker_p = (1.0 / (math.pi * 1j)) * (W_c**2 - 1.0) / ((tp - W_c) * (1.0 - tp * W_c))
        ker_n = (1.0 / (math.pi * 1j)) * (W_c**2 - 1.0) / ((-tp - W_c) * (1.0 + tp * W_c))
        return -(np.sum(ker_p * (U_pos_q * dt_q)[None, :], axis=1)
                 + np.sum(ker_n * (U_neg_q * dt_q)[None, :], axis=1))

    def log_G_slit_scalar(y):
        if y == 0.0:
            return 0.0, 0.0
        t0 = ((1.0 - y) / (1.0 + y))**2
        xv = math.acosh(s2_f * (1.0 + y * y) / (1.0 - y * y)) / math.pi
        U0 = (0.5 * math.log(xv / xi_f) + 2.0 * math.log(-math.expm1(-4.0 * math.pi * xv) / em4_xi)
              - math.log(1.0 - y * y) - 0.5 * math.log(1.0 + 6.0 * y * y + y**4))

        def sub_gl(a, b):
            yq, wq = 0.5 * (b - a) * gl_x + 0.5 * (b + a), 0.5 * (b - a) * gl_w
            tq = ((1.0 - yq) / (1.0 + yq))**2
            dtq = 4.0 * (1.0 - yq) / (1.0 + yq)**3 * wq
            xvq = np.arccosh(s2_f * (1.0 + yq**2) / (1.0 - yq**2)) / math.pi
            Upq = (0.5 * np.log(xvq / xi_f) + 2.0 * np.log(-np.expm1(-4.0 * math.pi * xvq) / em4_xi)
                   - np.log(1.0 - yq**2) - 0.5 * np.log(1.0 + 6.0 * yq**2 + yq**4))
            return float(np.sum((Upq - U0) * dtq / ((tq - t0) * (1.0 - tq * t0))))

        in_ = float(np.sum(U_neg_q * dt_q / ((-t_pos_q - t0) * (1.0 + t_pos_q * t0))))
        return U0, -((1.0 - t0 * t0) / math.pi) * (-U0 * math.log(t0) / (1.0 - t0 * t0) + sub_gl(0.0, y) + sub_gl(y, 1.0) + in_)

    y_sp_grid = np.linspace(0.0, 0.96, 220)
    re_yg = np.array([log_G_slit_scalar(yy)[0] for yy in y_sp_grid])
    im_yg = np.array([log_G_slit_scalar(yy)[1] for yy in y_sp_grid])
    sp_re_y = CubicSpline(y_sp_grid, re_yg, bc_type=((1, 0.0), 'not-a-knot'))
    sp_im_y = CubicSpline(y_sp_grid, im_yg, bc_type=((2, 0.0), 'not-a-knot'))

    u_tab = np.linspace(0.0, 1.0, 320)
    rs_tab = math.sqrt(4.0 - xi_f) * (0.05 * u_tab + 0.95 * u_tab**2)
    N_tab, re_tab, th_tab = np.zeros_like(rs_tab), np.zeros_like(rs_tab), np.zeros_like(rs_tab)
    for idx, rs in enumerate(rs_tab):
        if idx == 0:
            continue
        N_tab[idx] = N_tab[idx - 1] + si.quad(
            lambda u: (2.0 / (3.0 * math.pi)) * math.acosh(max(1.0, math.sinh(math.pi * (xi_f + u * u)))) * 2.0 * u,
            rs_tab[idx - 1], rs, epsabs=1e-14, epsrel=1e-14)[0]
        ch = math.cosh(math.pi * (xi_f + rs * rs))
        yh = math.sqrt((ch - s2_f) / (ch + s2_f))
        re_tab[idx], th_tab[idx] = log_G_slit_scalar(yh) if yh < 0.9999 else (re_tab[idx - 1], math.pi / 8.0)

    # Interpolate smooth even ratio (N / k_tip)^(2/3) / rs^2 = tau(xi_* + rs^2) / rs^2 for < 1e-14 tip precision
    tau_ov_r_tab = np.where(rs_tab > 0.0, (N_tab / ktip_f)**(2.0 / 3.0) / np.maximum(1e-30, rs_tab**2), 1.0)
    tau_ov_r_tab[0] = 1.0
    sp_tau_ov_r = CubicSpline(rs_tab, tau_ov_r_tab, bc_type=((1, 0.0), 'not-a-knot'))
    sp_th_rs = CubicSpline(rs_tab, th_tab, bc_type=((2, 0.0), 'not-a-knot'))
    sp_re_rs = CubicSpline(rs_tab, re_tab, bc_type=((1, 0.0), 'not-a-knot'))

    def cpre_csub(x_f, delta_f):
        rs = math.sqrt(max(0.0, x_f - xi_f))
        tau_x = (rs * rs) * float(sp_tau_ov_r(rs))
        a_x = -(2.0**(2.0 / 3.0)) * beta_f * tau_x
        s_star = math.sqrt(-a_x)
        vx = math.acosh(math.sinh(math.pi * x_f)) / math.pi
        fp_x = math.sinh(math.pi * vx) / math.hypot(1.0, math.cosh(math.pi * vx))
        Vs_star = math.sqrt(3.0 * s_star / (2.0 * math.pi * fp_x))
        ch = math.cosh(math.pi * x_f)
        yx = math.sqrt((ch - s2_f) / (ch + s2_f))
        B0_ma = (4.0 * (1.0 - yx * yx) / (1.0 + yx * yx)**2) * (math.sqrt(s_star * x_f * fp_x) / yx) * Vs_star * math.exp(-float(sp_re_rs(rs)))
        B0_0 = 4.0 * (math.sqrt(xi_f * math.pi / s2_f) / (math.pi / (2.0 * s2_f))) * math.sqrt(a_x / ((4.0 * math.pi / 3.0) * (xi_f - x_f)))
        csub_true = -2.0 * math.sqrt(2.0 * math.pi / (3.0 * x_f)) * (B0_0 - B0_ma) / a_x
        csub_dbl = -2.0 * math.sqrt(2.0 * math.pi / (3.0 * x_f)) * (B0_0 - B0_ma * math.cos(float(sp_th_rs(rs)))) / a_x
        eta_d = math.asin(s2_f * (2.0 * delta_f - delta_f**2) / (2.0 - 2.0 * delta_f + delta_f**2)) / math.pi
        rhs_eta = (4.0 * math.pi / 3.0) * si.quad(lambda t: x_f - math.asinh(math.cos(math.pi * t)) / math.pi, 0.0, eta_d)[0]
        sig_d = eta_d / kappa0_f
        for _ in range(7):
            sig_d -= (-a_x * sig_d - (sig_d**3) / 3.0 - rhs_eta) / (-a_x - sig_d**2)
        m_sq = (2.0 / (2.0 - delta_f)) * yx / math.hypot(yx, delta_f / (2.0 - delta_f))
        cpre = 2.0 * math.sqrt(2.0 / (3.0 * x_f)) * B0_ma * math.sqrt(m_sq) * ((s_star**2 + sig_d**2)**0.25 / math.sqrt(s_star))
        return cpre, csub_true, csub_dbl, sig_d

    ai_z = -sc.ai_zeros(1500)[0]
    gl2_pts = np.array([-0.5 / math.sqrt(3.0), 0.5 / math.sqrt(3.0)])
    gl6_x, gl6_w = np.polynomial.legendre.leggauss(6)

    def log_neg_T(y_s, b_r):
        T_v = -np.tanh(0.5 * math.pi * (b_r - y_s)) * np.tanh(0.5 * math.pi * (b_r + y_s))
        ang = np.unwrap(np.angle(T_v), axis=1)
        ang -= np.round(ang[:, [0]] / (2.0 * math.pi)) * (2.0 * math.pi)
        return np.log(np.abs(T_v)) + 1j * ang

    err_c13_chi1, err_c23_chi3 = [], []
    for cp_f in [500.0, 2000.0, 8000.0]:
        u0 = 2.5 * (cp_f**(-1.0 / 3.0))
        scale_t = 4.0 * u0 * u0
        xi_edges = np.concatenate([np.linspace(0.0, u0, 261)[:-1],
                                   np.linspace(u0, 4.0 * u0, 451)[:-1],
                                   4.0 * u0 + (1.4 - 4.0 * u0) * (0.15 * np.linspace(0.0, 1.0, 221) + 0.85 * np.linspace(0.0, 1.0, 221)**2)])
        xi_mid, dxi = 0.5 * (xi_edges[:-1] + xi_edges[1:]), xi_edges[1:] - xi_edges[:-1]
        st = np.maximum(0.0, xi_mid - u0)
        u_m = xi_mid - 1j * 0.08 * (st**3) / (scale_t * u0 + st**3)
        du_m = 1.0 - 1j * 0.08 * (3.0 * st**2 * scale_t * u0) / (scale_t * u0 + st**3)**2 * np.where(xi_mid > u0, 1.0, 0.0)
        b_m = u_m + 0.5j
        Fv_m = np.arcsinh(np.cosh(math.pi * u_m)) / math.pi
        Fpv_m = np.sinh(math.pi * u_m) / np.sqrt(1.0 + np.cosh(math.pi * u_m)**2)
        yw_m = np.sinh(math.pi * u_m) / (np.sqrt(1.0 + np.cosh(math.pi * u_m)**2) + s2_f)
        zeta_m = (1.0 - 1j * yw_m) / (1.0 + 1j * yw_m)

        lg_iy = np.zeros_like(yw_m, dtype=complex)
        near = (np.abs(yw_m.imag) < 0.025) & (yw_m.real < 0.94)
        yr_n, dy_n = yw_m.real[near], 1j * yw_m.imag[near]
        lg_iy[near] = ((sp_re_y(yr_n) + 1j * sp_im_y(yr_n)) + (sp_re_y(yr_n, 1) + 1j * sp_im_y(yr_n, 1)) * dy_n
                       + 0.5 * (sp_re_y(yr_n, 2) + 1j * sp_im_y(yr_n, 2)) * dy_n**2
                       + (1.0 / 6.0) * (sp_re_y(yr_n, 3) + 1j * sp_im_y(yr_n, 3)) * dy_n**3)
        if np.any(~near):
            lg_iy[~near] = log_G_outer_vec(1j * yw_m[~near])
        Fstar_m = (4.0 * (1.0 - yw_m**2) / (1.0 + yw_m**2)**2) * (np.sqrt(Fv_m * Fpv_m) / yw_m) / np.exp(lg_iy) * (zeta_m**3) / np.sqrt(b_m)

        intF_m = np.zeros_like(u_m, dtype=complex)
        for i, xx_end in enumerate(xi_mid):
            x0_s = 0.0 if i == 0 else xi_mid[i - 1]
            xm, xh = 0.5 * (x0_s + xx_end), 0.5 * (xx_end - x0_s)
            acc = 0.0j
            for gx, gw in zip([-math.sqrt(0.6), 0.0, math.sqrt(0.6)], [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]):
                xx = xm + xh * gx
                s_loc = max(0.0, xx - u0)
                uu = xx - 1j * 0.08 * (s_loc**3) / (scale_t * u0 + s_loc**3)
                duu = 1.0 - 1j * 0.08 * (3.0 * s_loc**2 * scale_t * u0) / (scale_t * u0 + s_loc**3)**2 * (1.0 if xx > u0 else 0.0)
                acc += xh * gw * (np.arcsinh(np.cosh(math.pi * uu)) / math.pi) * duu
            intF_m[i] = (0.0j if i == 0 else intF_m[i - 1]) + acc
        Phi0_m = -1j * (4.0 * math.pi / 3.0) * intF_m

        lam_f, delta_f, Nsp = (ktip_f * cp_f)**(-2.0 / 3.0), 4.0 * math.log(cp_f) / cp_f, int(0.06 * cp_f)
        rs_g = np.linspace(0.0, math.sqrt(3.8 - xi_f), 2800)
        x_g = xi_f + rs_g**2
        tau_g = (rs_g**2) * sp_tau_ov_r(rs_g)
        N_g = ktip_f * (tau_g**1.5)
        y_g = np.sqrt(np.maximum(0.0, (np.cosh(math.pi * x_g) - s2_f) / (np.cosh(math.pi * x_g) + s2_f)))
        dphi_g = -sp_th_rs(rs_g) + 0.5 * (np.arctan(-y_g) - np.arctan(-(1.0 - delta_f) * y_g))
        Mc_g = cp_f * N_g + dphi_g / (2.0 * math.pi)
        sp_x_Mc = CubicSpline(Mc_g, x_g)
        psi0_tip = 3.0 * (-float(G1) - 0.5 * delta_f) / (8.0 * s2_f)
        Psi_g = np.where(rs_g > 0.0, dphi_g / (3.0 * math.pi * ktip_f * np.sqrt(np.maximum(1e-30, tau_g))), psi0_tip)
        ht_g = tau_g + Psi_g / cp_f
        sp_x_ht = CubicSpline(ht_g, x_g)

        K_max = int(Mc_g[-1]) - 2
        ks = np.arange(1, K_max + 1, dtype=float)
        chi_sh, dchi_sh = sp_x_Mc(ks - 0.25), sp_x_Mc(ks - 0.25, 1)
        chi_p = chi_sh.copy()
        chi_p[0] = float(sp_x_ht(lam_f * a1_f / kappa_f))
        lim_k = min(2 * Nsp, K_max)
        ks_s = ks[1:lim_k]
        u_s = np.clip(ks_s / float(Nsp) - 1.0, 0.0, 1.0)
        th_v = np.where(ks_s <= Nsp, 1.0, 1.0 - (3.0 * u_s**2 - 2.0 * u_s**3))
        ak_v = ai_z[ks_s.astype(int) - 1]
        chi_p[1:lim_k] = sp_x_ht(th_v * (lam_f * ak_v / kappa_f) + (1.0 - th_v) * np.interp(chi_sh[1:lim_k], x_g, ht_g))

        yx_p = np.sqrt(np.maximum(0.0, (np.cosh(math.pi * chi_p) - s2_f) / (np.cosh(math.pi * chi_p) + s2_f)))
        q_p = 4.0 * yx_p**2 / (1.0 + yx_p**2)**2
        R_p = q_p * ((2.0 * yx_p / np.hypot(delta_f, (2.0 - delta_f) * yx_p))**0.5
                     / np.maximum(1e-30, ((1.0 + yx_p**2) / (1.0 + (1.0 - delta_f)**2 * yx_p**2))**0.25))
        eta_k = np.arccosh(1.0 + np.maximum(0.0, R_p)) / (2.0 * math.pi)
        eta_k[0] = 0.0
        eps_p = eta_k * dchi_sh

        Phi1_m = 1j * math.pi + log_neg_T(chi_p[[0], None], b_m[None, :])[0]
        Phi1_m -= 1.25 * np.sum(gl6_w[:, None] * log_neg_T(sp_x_Mc(0.875 + 0.625 * gl6_x - 0.25)[:, None], b_m[None, :]), axis=0)
        for k0 in range(1, K_max, 2000):
            k1 = min(K_max, k0 + 2000)
            cp_b, ep_b, ks_b = chi_p[k0:k1, None], eps_p[k0:k1, None], ks[k0:k1]
            lp = log_neg_T(cp_b + 1j * ep_b, b_m[None, :]) + log_neg_T(cp_b - 1j * ep_b, b_m[None, :])
            li = (log_neg_T(sp_x_Mc(ks_b - 0.25 + gl2_pts[0])[:, None], b_m[None, :])
                  + log_neg_T(sp_x_Mc(ks_b - 0.25 + gl2_pts[1])[:, None], b_m[None, :]))
            Phi1_m += np.sum(lp - li, axis=0)

        mdelta_m = np.sqrt((1.0 - zeta_m) / (1.0 - (1.0 - delta_f) * zeta_m))

        def eval_pt(x_pt, v_ai):
            kx = (4.0 * math.pi / 3.0) * cp_f * x_pt
            act = -(4.0 * math.pi * cp_f / 3.0) * float(np.sum(
                np.real(mdelta_m * Fstar_m * np.exp(cp_f * Phi0_m + 1j * kx * u_m + Phi1_m) * sc.hankel1e(0, kx * b_m) * b_m * du_m) * dxi
            ))
            cpre, csub_t, csub_d, sig_d = cpre_csub(x_pt, delta_f)
            t_reg, X_v = (cp_f**(1.0 / 3.0)) * sig_d, (2.0**(2.0 / 3.0)) * v_ai
            I_h = math.sqrt(math.pi) * si.quad(lambda w: 2.0 * math.exp(-t_reg * w * w) * sc.airy(w * w - X_v)[0], 0.0, math.sqrt(X_v + 25.0), limit=200)[0]
            J_v = si.quad(lambda w: 2.0 * w * w * math.exp(-t_reg * w * w) * sc.airy(w * w - X_v)[0], 0.0, math.sqrt(X_v + 25.0), limit=200)[0]
            p_t = cpre * (cp_f**(1.0 / 3.0)) * I_h + csub_t * (cp_f**(-1.0 / 3.0)) * J_v
            p_d = cpre * (cp_f**(1.0 / 3.0)) * I_h + csub_d * (cp_f**(-1.0 / 3.0)) * J_v
            p_0 = cpre * (cp_f**(1.0 / 3.0)) * I_h
            return act, p_t, p_d, p_0

        act1, pt1, pd1, p01 = eval_pt(chi_p[0], a1_f)
        act3, pt3, pd3, _ = eval_pt(float(sp_x_ht(lam_f * ai_z[2] / kappa_f)), ai_z[2])
        err_c13_chi1.append((int(cp_f), abs(act1 - pt1) * cp_f**(1.0 / 3.0), abs(act1 - pd1) * cp_f**(1.0 / 3.0), abs(act1 - p01) * cp_f**(1.0 / 3.0)))
        err_c23_chi3.append((int(cp_f), abs(act3 - pt3) * cp_f**(2.0 / 3.0), abs(act3 - pd3) * cp_f**(1.0 / 3.0)))

    print(f"  [5] chi'_1 |act-pred|*c'^(1/3) at c'=500,2000,8000: true={[round(x[1], 4) for x in err_c13_chi1]} "
          f"(double-phase={round(err_c13_chi1[2][2], 3)}, no-sec={round(err_c13_chi1[2][3], 3)} at 8000)")
    print(f"      chi'_3 |act-pred|*c'^(2/3) at c'=500,2000,8000: true={[round(x[1], 4) for x in err_c23_chi3]} "
          f"(double-phase * c'^(1/3) = {round(err_c23_chi3[2][2], 3)} at 8000)")
    # True C_sub^up residual * c'^(1/3) decays strictly as O(c'^(-1/3)), while double-phase & no-secant stay Omega(1)!
    assert err_c13_chi1[2][1] < 0.55 * err_c13_chi1[1][1] and err_c13_chi1[1][1] < 0.60 * err_c13_chi1[0][1]
    assert err_c13_chi1[2][2] > 7.0 and err_c13_chi1[2][3] > 17.0
    assert max(x[1] for x in err_c23_chi3) < 12.0 and err_c23_chi3[2][2] > 8.5
    print("      [5] scaling & negative regressions: PASS")


def main():
    check_global_tip_kernel_and_hadamard()
    check_secant_parseval_hvac()
    check_airy_ode_and_wronskian()
    check_d3_obstruction_and_cfu_baseline()
    check_finite_c_comb_band_density()
    print("\nPASS: verify_constant_term_c15_sharp_and_d3 ([1], [2], [3], [4], [5])")


if __name__ == "__main__":
    main()
