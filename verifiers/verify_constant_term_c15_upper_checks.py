#!/usr/bin/env python3
"""Fast checks for the two-sided O(c'^{-1} log c') Theorem C15 (Lemmas C10-C14).

Verifies, for constant_term_slit_strip.tex:
  [3a] Lemma C10(2) regression (distance factor must be capped at 1) and the C10(3) factor of 2
       (exact symbolic derivative of log m_delta), plus the involution identity of Lemma C3(3).
  [3b] Prefactor identity A_0(0) = 1/(sqrt(2) beta) (C11(2), C14(d)), unshifted saddle prefactor
       match, exact secant q_sub density cancellation, q(q+a) secant cross-term polynomial identity,
       true secant C_sub^up(xi_*) = 11.6369304... (single residual phase theta_out - psi_0 s = O(s^3)),
       and the negative regression "drop q_sub" (d ~ c'^{-1/3} (log c')^{-3/2} >> c'^{-4/3} log c').
  [3c] Airy-zero midpoint moment sum_k m_k = 3/(40 2^{1/3}) with O(K^{-1/3}) tail (C12(1)) and the
       C13(2) half-Euler jump -(pi^2/6) eta^2 at n = 2 N_split.
  [4a] Bookkeeping check (text/table consistency, not an analytic check): exponent and log-power
       table parsed directly from constant_term_slit_strip.tex (verifying all recorded lower and
       upper terms land at O(c'^{-1} log c') in Delta_best).
Claim class: exact-symbolic / high-precision numerical checks of finite instances ([4a] is text/table bookkeeping); not proofs.
"""

from fractions import Fraction
from pathlib import Path
import re
import mpmath as mp
import sympy as sp

mp.mp.dps = 35

TEX_PATH = Path(__file__).resolve().parent.parent / "modular_bootstrap" / "paper" / "constant_term_slit_strip.tex"


def check_upper_identities():
    print("[3] Upper-bound checks (Lemmas C10-C14)")
    xi = mp.asinh(1) / mp.pi
    g1 = 3 + 6 / mp.pi - 16 * mp.sqrt(2) * xi
    ktip = 4 * mp.power(2, mp.mpf(3) / 4) / (9 * mp.sqrt(mp.pi))
    beta = (3 * mp.pi * ktip / 2) ** (mp.mpf(2) / 3)
    cstar = 2 * xi / (3 * beta)
    kappa = (3 * mp.pi / 2) ** (mp.mpf(2) / 3)
    kappa0 = (3 * mp.sqrt(2) / (2 * mp.pi**2)) ** (mp.mpf(1) / 3)
    alpha_C = xi / (2 * mp.sqrt(2) * mp.pi)

    def F(v): return mp.asinh(mp.cosh(mp.pi * v)) / mp.pi
    def Fp(v): return mp.sinh(mp.pi * v) / mp.sqrt(1 + mp.cosh(mp.pi * v)**2)
    def y_v(v): return mp.sinh(mp.pi * v) / (mp.sqrt(1 + mp.cosh(mp.pi * v)**2) + mp.sqrt(2))

    # (3a) Involution identity + Lemma C10(2) large-|v| regression + Lemma C10(3) exact |d/dy log m_delta|
    max_inv = mp.mpf(0)
    for vf in [0.02, 0.2, 1.0, 2.0]:
        v = mp.mpf(str(vf))
        x, fp, y = F(v), Fp(v), y_v(v)
        psi = 2 * mp.atan(y)
        bx = v + mp.mpc(0, '0.5')
        K_edge = mp.sqrt(bx / (x * fp)) * y**3 * mp.exp(3j * psi)
        R_iy = K_edge * mp.exp(-1j * psi) * (1 + y**2) / (2 * y**2)
        lhs = ((1 + mp.exp(-2j * psi)) / R_iy) * mp.exp(3j * psi) * mp.sqrt(bx)
        rhs = 4 * (1 - y**2) / (1 + y**2)**2 * mp.sqrt(x * fp) / y
        max_inv = max(max_inv, abs(lhs - rhs))
    assert max_inv < mp.mpf('1e-28')

    delta_t = mp.mpf('0.05')
    v_big = mp.mpf('10.0')
    psi_big = 2 * mp.atan(y_v(v_big))
    fac_true = abs(1 - (1 - delta_t) * mp.exp(-1j * psi_big)) ** (-mp.mpf('0.5'))
    fac_uncapped = (v_big + delta_t) ** (-mp.mpf('0.5'))
    fac_capped = (min(mp.mpf(1), v_big) + delta_t) ** (-mp.mpf('0.5'))
    assert fac_true > 2.0 * fac_uncapped and fac_true <= 1.5 * fac_capped

    y_s, d_s = sp.symbols("y_s d_s", positive=True)
    log_m_edge = sp.Rational(1, 2) * (sp.log(2 * sp.I * y_s) - sp.log(d_s + sp.I * (2 - d_s) * y_s))
    dlog_m = sp.simplify(sp.diff(log_m_edge, y_s))
    mod_sq = sp.simplify(sp.re(dlog_m * sp.conjugate(dlog_m)))
    assert sp.simplify(mod_sq - d_s**2 / (4 * y_s**2 * (d_s**2 + (2 - d_s)**2 * y_s**2))) == 0
    print(f"  [3a] Involution err = {mp.nstr(max_inv, 4)}; C10(2) capped vs uncapped & C10(3) factor-of-2: PASS")

    # (3b) Prefactor identities (Lemma C11(2) & Lemma C14(d)) and secant q_sub indispensability
    xi_s = sp.Symbol("xi_s", positive=True)
    ktip_s = 4 * sp.Rational(1, 9) * 2**sp.Rational(3, 4) / sp.sqrt(sp.pi)
    beta_s = (3 * sp.pi * ktip_s / 2) ** sp.Rational(2, 3)
    kappa_s = (3 * sp.pi / 2) ** sp.Rational(2, 3)
    cstar_s = 2 * xi_s / (3 * beta_s)
    alphaC_s = xi_s / (2 * sp.sqrt(2) * sp.pi)
    A0_zero_rhs = sp.simplify((alphaC_s / cstar_s) * 4 * sp.Rational(1, 2)
                              * sp.sqrt(sp.pi * ktip_s**(-sp.Rational(2, 3)) / (2 * sp.sqrt(2) * kappa_s)))
    assert sp.simplify(A0_zero_rhs - 1 / (sp.sqrt(2) * beta_s)) == 0

    def W_slit(y):
        x = mp.acosh(mp.sqrt(2) * (1 + y**2) / (1 - y**2)) / mp.pi
        return mp.sqrt(x / xi) * ((1 - mp.exp(-4 * mp.pi * x)) / (1 - mp.exp(-4 * mp.pi * xi)))**2 / (
            (1 - y**2) * mp.sqrt(1 + 6 * y**2 + y**4)
        )

    def N_band(x):
        r = x - xi
        return (mp.mpf(2) / (3 * mp.pi)) * mp.quad(
            lambda u: mp.acosh(mp.sinh(mp.pi * (xi + u**2))) * 2 * u, [0, mp.sqrt(r)]
        )

    def Np_band(x):
        return (mp.mpf(2) / (3 * mp.pi)) * mp.acosh(mp.sinh(mp.pi * x))

    cp_test = mp.mpf('1e6')
    lam_t = (ktip * cp_test) ** (-mp.mpf(2) / 3)
    FKc1 = ((2 * mp.sqrt(2) / (mp.pi * lam_t))**mp.mpf('1.5')
            * (mp.sqrt(cp_test) * lam_t / (mp.sqrt(3) * mp.pi))
            * mp.sqrt(xi) * (1 - mp.exp(-4 * mp.pi * xi))**2)
    C_star = 4 * mp.pi * mp.sqrt(kappa)
    max_pref_match = mp.mpf(0)
    max_qsub_match = mp.mpf(0)
    for vf in ['0.05', '0.25', '0.6']:
        vx = mp.mpf(vf)
        x, fp, y = F(vx), Fp(vx), y_v(vx)
        Nx = N_band(x)
        tau_x = (Nx / ktip) ** (mp.mpf(2) / 3)
        taup_x = (mp.mpf(2) / 3) * (Nx / ktip) ** (-mp.mpf(1) / 3) * (Np_band(x) / ktip)
        dy_dx = (mp.sqrt(2) * mp.pi * mp.sinh(mp.pi * x)) / (y * (mp.cosh(mp.pi * x) + mp.sqrt(2))**2)
        q_y = 4 * y**2 / (1 + y**2)**2
        dvp_dx = kappa * taup_x / lam_t
        vp = kappa * tau_x / lam_t

        slit_side = (cp_test**(-mp.mpf(1) / 3) / cstar) * alpha_C * (1 - y**2) * q_y * (dy_dx / y**2)
        A0_val = slit_side / (cp_test**(-mp.mpf(2) / 3) * vp**(-mp.mpf('0.5')) * dvp_dx)

        s_star = mp.power(2, mp.mpf(1) / 3) * cp_test**(-mp.mpf(1) / 3) * mp.sqrt(vp)
        Vs_star = mp.sqrt(3 * s_star / (2 * mp.pi * fp))
        bx = vx + mp.mpc(0, '0.5')
        Fstar_edge = (1 - y**2) / W_slit(y) * q_y / abs(y**3 * mp.sqrt(bx / (x * fp)))
        B0_sad = mp.sqrt(s_star) * Fstar_edge * mp.sqrt(abs(bx)) * Vs_star
        Cpre_0 = 2 * mp.sqrt(2 / (3 * x)) * B0_sad
        V0_dt_dx = (mp.sqrt(cp_test) / (mp.sqrt(3) * mp.pi)) * mp.sqrt(x) * (1 - mp.exp(-4 * mp.pi * x))**2
        trans_A = (Cpre_0 * cp_test**(mp.mpf(1) / 3) * V0_dt_dx / (FKc1 * C_star)) / (
            mp.power(2, mp.mpf(1) / 3) / mp.sqrt(mp.pi) * cp_test**(-mp.mpf(2) / 3) * dvp_dx
        )
        max_pref_match = max(max_pref_match, abs(trans_A - A0_val))

        Tx = (mp.cosh(mp.pi * x) - mp.sqrt(2)) / (mp.cosh(mp.pi * x) + mp.sqrt(2))
        Ks = mp.log(Tx / tau_x) - mp.log(mp.pi / (2 * mp.sqrt(2)))
        Fstar_iy = (1 - y**2) / W_slit(y)
        G_geo = (mp.sqrt(x / xi) * ((1 - mp.exp(-4 * mp.pi * x)) / (1 - mp.exp(-4 * mp.pi * xi)))**2
                 * mp.exp(-mp.mpf('1.5') * Ks) * Fstar_iy / taup_x)
        Csub_dummy = mp.mpf('1.7')
        tau_reg_dummy = mp.mpf('0.03')
        q_sub_val = (Csub_dummy * cp_test**(-mp.mpf(1) / 3) * mp.sqrt(mp.power(2, mp.mpf(2) / 3) * vp)
                     * mp.exp(-mp.power(2, mp.mpf(2) / 3) * tau_reg_dummy * vp)) / (2 * Fstar_iy * Tx**(-mp.mpf('1.5')))
        sum_dens = G_geo * q_sub_val * (taup_x / lam_t) / (2 * mp.pi * mp.sqrt(kappa) * (tau_x / lam_t)**mp.mpf('1.5'))
        j32_dens = (Csub_dummy * cp_test**(-mp.mpf(1) / 3) * mp.sqrt(mp.power(2, mp.mpf(2) / 3) * vp)
                    * mp.exp(-mp.power(2, mp.mpf(2) / 3) * tau_reg_dummy * vp) * V0_dt_dx / (FKc1 * C_star))
        max_qsub_match = max(max_qsub_match, abs(sum_dens - j32_dens))

    assert max_pref_match < mp.mpf('1e-28')
    assert max_qsub_match < mp.mpf('1e-28')

    # Exact polynomial identity for the q(q+a) cross term in B_even(q; a) (Lemma C11(2)):
    q_s, a_s, ah_s, sg_s = sp.symbols("q_s a_s ah_s sg_s")
    cross_id = sp.simplify(
        q_s * (q_s + a_s)
        - ((q_s + ah_s) * (q_s + sg_s**2) + (q_s + ah_s) * (a_s - ah_s - sg_s**2) - ah_s * (a_s - ah_s))
    )
    assert cross_id == 0

    # Verify secant C_sub^up(x) = -2 sqrt(2 pi/(3 x)) (B_{0,ev}(0; a) - B_{0,ev}(-a; a)) / a
    # with true 1/G_outer(-iy) = exp(+i theta_out(y))/|G_outer(iy)| so residual phase is theta_out(y) - psi_0(0) s = O(s^3):
    g3 = 7 - 18 / mp.pi - 16 * mp.sqrt(2) * xi / 3
    s_sm = mp.mpf('1e-5')
    v_s = kappa0 * s_sm
    for _ in range(5):
        ph = (4 * mp.pi / 3) * mp.quad(lambda u: F(u) - xi, [0, v_s])
        v_s -= (ph - s_sm**3 / 3) / ((4 * mp.pi / 3) * (F(v_s) - xi))
    Vs_sm = s_sm**2 / ((4 * mp.pi / 3) * (F(v_s) - xi))
    ys_sm = y_v(v_s)
    B0_0 = 4 * (mp.sqrt(xi * mp.pi / mp.sqrt(2)) / (mp.pi / (2 * mp.sqrt(2)))) * mp.sqrt(kappa0)
    psi0_0 = g1 * (mp.pi / (2 * mp.sqrt(2))) * kappa0
    res_phase_sm = (g1 * ys_sm + g3 * ys_sm**3) - psi0_0 * s_sm
    assert abs(res_phase_sm) < mp.mpf('1e-14')
    Bs_ev = ((4 * (1 - ys_sm**2) / (1 + ys_sm**2)**2) * (mp.sqrt(F(v_s) * Fp(v_s)) / (ys_sm * W_slit(ys_sm)))
             * mp.sqrt(s_sm) * Vs_sm * mp.cos(res_phase_sm))
    dq_B0ev_0 = (Bs_ev - B0_0) / s_sm**2
    Csub_tip = -2 * mp.sqrt(2 * mp.pi / (3 * xi)) * dq_B0ev_0
    # Negative regression: at delta = K_d c'^{-1} log c' (tau_reg ~ c'^{-2/3} log c'), dropping q_sub leaves
    # Omega(c'^{-4/3} * tau_reg^{-3/2}) = Omega(c'^{-1/3} (log c')^{-3/2}) >> c'^{-4/3} log c' in d!
    exp_no_qsub_d = Fraction(4, 3) - Fraction(3, 2) * Fraction(2, 3)  # 1/3 < 4/3!
    assert mp.mpf('11.6369') < Csub_tip < mp.mpf('11.6370') and exp_no_qsub_d == Fraction(1, 3) < Fraction(4, 3)
    print(f"  [3b] Prefactor & secant q_sub match max err = {mp.nstr(max(max_pref_match, max_qsub_match), 4)}; "
          f"q(q+a) cross-term id=0, C_sub^up(xi_*)={mp.nstr(Csub_tip, 8)} "
          f"(dropping q_sub -> d ~ c'^(-1/3) log^(-3/2)): PASS")

    # (3c) Airy-zero midpoint moment (cts:airy-sum-zero, C12(1)) & C13(2) half-Euler jump at 2*N_split
    X_sym, a_sym = sp.symbols("X_sym a_sym", positive=True)
    int_ai = sp.simplify(sp.integrate((X_sym + (a_sym - sp.Rational(1, 4))**sp.Rational(2, 3))**(-2),
                                      (a_sym, sp.Rational(1, 4), sp.oo)))
    assert sp.simplify(int_ai - 3 * sp.pi / (4 * sp.sqrt(X_sym))) == 0
    int_init = sp.simplify(sp.integrate((a_sym - sp.Rational(1, 4))**sp.Rational(2, 3),
                                        (a_sym, sp.Rational(1, 4), sp.Rational(1, 2))))
    assert sp.simplify(int_init - 3 / (40 * 2**sp.Rational(1, 3))) == 0

    X_t = mp.mpf('9.0')
    z_t = kappa * X_t
    d2_log_ai = -kappa**2 * (z_t - (mp.airyai(z_t, derivative=1) / mp.airyai(z_t))**2)
    asymp_ai = 3 * mp.pi / (4 * mp.sqrt(X_t)) - 1 / (4 * X_t**2)
    assert abs(d2_log_ai - asymp_ai) * X_t**mp.mpf('3.5') < mp.mpf('0.2')

    tail_scaled = []
    for K in [40, 160, 640]:
        bk_sum = 2 * sum(abs(mp.airyaizero(k)) / kappa for k in range(1, K + 1))
        cont_int = mp.mpf(6) / 5 * (K + mp.mpf('0.25'))**(mp.mpf(5) / 3)
        tail_scaled.append((K, float((bk_sum - cont_int) * K**(mp.mpf(1) / 3))))
    c_tail_exact = float(-(1 + 5 / mp.pi**2) / 18)
    assert abs(tail_scaled[2][1] - tail_scaled[1][1]) < 0.3 * abs(tail_scaled[1][1] - tail_scaled[0][1])
    assert abs(tail_scaled[2][1] - c_tail_exact) < 5e-4

    eta_t = mp.mpf('0.05')
    half_euler = mp.sinh(mp.pi * eta_t) / (mp.pi * eta_t)
    full_euler = (mp.sinh(mp.pi * eta_t) / (mp.pi * eta_t)) ** 2
    rel_jump = (half_euler / full_euler - 1) / (-mp.pi**2 * eta_t**2 / 6)
    assert abs(rel_jump - 1) < mp.mpf('5e-3')
    print(f"  [3c] Airy midpoint moment tail*K^(1/3) at K=40,160,640: {[round(x[1], 6) for x in tail_scaled]}; "
          f"C13(2) 2*N_split jump ratio = {mp.nstr(rel_jump, 6)}: PASS")


def check_exponent_table_from_text():
    """Bookkeeping check: parse constant_term_slit_strip.tex and check recorded (exp, log_pow) orders."""
    print("\n[4a] Bookkeeping check (text/table consistency): (exponent, log_power) table parsed from constant_term_slit_strip.tex")
    tex = TEX_PATH.read_text(encoding="utf-8")

    # 1. Extract lower parameters (varepsilon = c'^{-2}, v_0 = c'^{4/7}) and upper cutoffs (cts:cutoffs)
    m_lower = re.search(r"\\varepsilon:=c'\^\{-(\d+)\}.*?v_0:=c'\^\{(\d+)/(\d+)\}", tex, re.S)
    assert m_lower, "Failed to parse lower-bound parameters from .tex"
    alpha_eps = Fraction(int(m_lower.group(1)), 1)
    alpha_v0 = Fraction(int(m_lower.group(2)), int(m_lower.group(3)))

    m_cut = re.search(
        r"\\label\{cts:cutoffs\}\s*"
        r"\\delta:=K_\\delta\\,c'\^\{-(\d+)\}\\log c',\s*"
        r"\\qquad\s*"
        r"N_\{\\mathrm\{split\}\}:=\\lfloor (?:\\nu_0|c_0) c'\\rfloor,\s*"
        r"\\qquad\s*"
        r"j_\{\\mathrm\{hole\}\}:=\\bigl\\lfloor c'\(\\log c'\)\^\{-(\d+)\}\\bigr\\rfloor",
        tex, re.S
    )
    assert m_cut, "Failed to parse cts:cutoffs from .tex"
    delta_exp, delta_lpow = Fraction(int(m_cut.group(1)), 1), 1      # delta ~ c'^{-1} (log c')^1
    Nsp_exp, Nsp_lpow = Fraction(1, 1), 0                            # N_split ~ c'^1
    jhole_exp, jhole_lpow = Fraction(1, 1), -int(m_cut.group(2))     # j_hole ~ c'^1 (log c')^{-1}

    # 2. Extract claimed Theorem C15 error orders from cts:exact-limit
    m_thm = re.search(
        r"\\label\{cts:exact-limit\}\s*-C_-c'\^\{-(\d+)\}(\\log c')?.*?C_\+c'\^\{-(\d+)\}\\log c'",
        tex, re.S
    )
    assert m_thm, "Failed to parse cts:exact-limit from .tex"
    claimed_lower = (Fraction(int(m_thm.group(1)), 1), 1 if m_thm.group(2) else 0)
    claimed_upper = (Fraction(int(m_thm.group(3)), 1), 1)
    assert alpha_eps == 2 and alpha_v0 == Fraction(4, 7)
    assert (delta_exp, delta_lpow) == (1, 1) and (Nsp_exp, Nsp_lpow) == (1, 0) and (jhole_exp, jhole_lpow) == (1, -1)
    assert claimed_lower == (1, 0) and claimed_upper == (1, 1)   # lower log-free (signed CFU, good circle), upper with log

    # 3. Derived intermediate upper-side scales O(c'^{-exp} (log c')^{lpow})
    lam = Fraction(2, 3)                    # lambda ~ c'^{-2/3}
    sigsp = Fraction(2, 3) * Nsp_exp        # sigma_split ~ c'^{2/3}
    r0 = lam - sigsp                        # 0 (macroscopic r_0 ~ 1)
    ysp = r0 / 2                            # 0 (macroscopic y_split ~ 1)
    tau_reg_exp, tau_reg_lpow = delta_exp - Fraction(1, 3), delta_lpow   # tau_reg ~ c'^{-2/3} log c'

    sec6 = tex[tex.index(r"\label{cts:s6}"):]
    for tok in [r"\sigma_{\mathrm{split}}\asymp c'^{2/3}", r"r_0:=x_{\mathrm{split}}-\xi_*\asymp 1",
                r"\tau_{\mathrm{reg}}(a):=c'^{1/3}\sigma_\delta(a)\asymp c'^{-2/3}\log c'"]:
        assert tok in sec6, f"Expected scale {tok} missing in Section 6"

    # 4. Lower-side error table in P_R(H) after the signed (log-free) lower proof:
    #    good circle eta_R = O(c'^{-1/3}) (FS.2, ctl:pass2); signed CFU pairing (FS.1) instead of the half-moment;
    #    Gaussian-window averaging cancels the first variation in ctl:freeze.
    eta_R = (Fraction(1, 3), 0)
    alpha_R = Fraction(2, 3)                                   # R ~ c'^{2/3}
    taper = 11 * (alpha_R - alpha_v0) + Fraction(1, 3)         # (2 v_0/R)^{11} B_1(R), B_1(R) ~ R^{-1/2}
    assert taper == Fraction(29, 21)
    freeze = Fraction(12, 7) + Fraction(1, 3)                  # n^{-12/7} W^2 against int P h <= n^{-1/3}
    assert freeze == Fraction(43, 21)
    lower_terms = [
        ("C7(3)/ctl:pass2 R-osc / D-orth / H2-orth arc c'^{-1} eta_R (good circle)", 1 + eta_R[0], eta_R[1]),
        ("C6/C7(4) dual-id O(c'^{-3/2} log(2/eps))", Fraction(3, 2), 1),
        ("C7(4) signed CFU pairing (FS.1): O(c'^{-1}) eta_R, no half-moment", 1 + eta_R[0], 0),
        ("C7(4)/C8 w_R taper (2v_0/R)^{11} B_1(R) = c'^{-29/21}", taper, 0),
        ("C8a/ctl:freeze Gaussian-averaged freezing n^{-43/21} log n", freeze, 1),
        ("C8 Boas Cardy Lemma B(c)", Fraction(4, 3), 0),
    ]
    min_lower_P = min((exp, -lpow) for _, exp, lpow in lower_terms)
    assert (min_lower_P[0] - Fraction(1, 3), -min_lower_P[1]) == claimed_lower

    # 5. Complete upper-side (exp, lpow) table in d (Delta_best order = (exp - 1/3, lpow))
    upper_d_terms = [
        ("C10(1)/C15 regularizer excess c'^{-1/3} delta^2", Fraction(1, 3) + 2 * delta_exp, 2 * delta_lpow),
        ("C13(3)/C15 first-cell positivity shift c'^{-1/3} delta", Fraction(1, 3) + delta_exp, delta_lpow),
        ("C15 chart O(c'^{-1}) cross terms -> O(c'^{-4/3}) in d", Fraction(4, 3), 0),
        ("C14 macro -h_0^hat osc IBP c'^{-4/3} r_0^{-2}", Fraction(4, 3) - 2 * r0, 0),
        ("C14 macro -h_0^hat SD rem c'^{-1/3} Nsp^{-1}", Fraction(1, 3) + Nsp_exp, 0),
        ("C14 E_mac 1/j_hole * Nsp^{-1/3}", jhole_exp + Nsp_exp / 3, -jhole_lpow),
        ("C14 E_mac n^{-1} log c' sum -> Nsp^{-4/3} log c'", Fraction(4, 3) * Nsp_exp, 1),
        ("C14 E_mac c'^{-1} y^{-2} -> c'^{-4/3} ysp^{-3}", Fraction(4, 3) - 3 * ysp, 0),
        ("C14 E_mac near-split eta_k-eta_II -> Nsp^{-4/3} c'^{-1} log^2", Fraction(4, 3) * Nsp_exp + 1, 2),
        ("C14 E_mac inside-hole j * c'^{-2} * Nsp^{-1/3}", -jhole_exp + 2 + Nsp_exp / 3, jhole_lpow),
        ("C14 E_buf Region-II buffer c'^{-1/3} * c'^{-1} log c'", Fraction(4, 3), 1),
        ("C14 macro 1+R_delta -> D_delta: c'^{-1/3} delta^2 ysp^{-1}", Fraction(1, 3) + 2 * delta_exp - ysp, 2 * delta_lpow),
        ("C13(1)/C14 tip trunc E_tr * sigma_split^{-1/2}", lam + Nsp_exp / 3 + sigsp / 2, 0),
        ("C13(1)/C14 smooth kernel E_sm(xi_*) * sigma_split^{-1/2}", Fraction(1, 1) + sigsp / 2, 0),
        ("C13(1)/C14 E_sm x-variation c'^{-5/3} sigma_split^{1/2}", Fraction(5, 3) - sigsp / 2, 0),
        ("C13(1)/C14 Xi_k^tip(xi_*) * signed int W_D^tip", Fraction(1, 1) + sigsp / 2, 0),
        ("C13(1)/C14 (+m/-m paired) Xi_k^tip - Xi_k^tip(xi_*)", 2 * lam, 1),
        ("C13(1)/C14 unpaired join mismatch c'^{-1} lam (log c')^2 n^{-1/3} against |W_D^tip| ~ n^{-1}, sum_n n^{-5/3}", Fraction(5, 3), 2),
        ("C13(1)/C14 variable-shift Cauchy RHS c'^{-1} * sigma_split^{-1/2}", 1 + sigsp / 2, 0),
        ("C14 Jacobian & Cardy O(c'^{-1}) frozen * sigma_split^{-1/2}", 1 + sigsp / 2, 0),
        ("C14 Jacobian & Cardy x-variation c'^{-5/3} sigma_split^{1/2}", Fraction(5, 3) - sigsp / 2, 0),
        ("C14(a) Wtip-vac tail > 2*Nsp: Nsp^{-7/3}", Fraction(7, 3) * Nsp_exp, 0),
        ("C14(a) Wtip-tail f_* osc IBP sigma_split^{-2}", 2 * sigsp, 0),
        ("C14(a) Wtip-tail W_0 - f_* site-shift Nsp^{-4/3} log c'", Fraction(4, 3) * Nsp_exp, 1),
        ("C14(a) Wtip-tail 2*Nsp step-jump Nsp^{-4/3} log c'", Fraction(4, 3) * Nsp_exp, 1),
        ("C14(a) (+m/-m paired) E_off sum against (G_geo - 1)", 2 * lam, 1),
        ("C14(b) G_geo quadratic & cell variation lam^2 log c'", 2 * lam, 1),
        ("C14(b) sigma_hat^{1/2} - sigma^{1/2} shift", 1 + sigsp / 2, 0),
        ("C14(c) Hadamard eps->0 global tip-dipole cancellation", 2 * lam, 1),
        ("C14(c) F_delta -> F_* in macro tip-dipole c'^{-1} delta", 1 + delta_exp, delta_lpow),
        ("C14(d) cells 2..n_0 sum c'^{-1/3} delta", Fraction(1, 3) + delta_exp, delta_lpow),
        ("C14(d) R(1-e) * (k^{-2} + c'^{-1/3} k^{-2/3}) buffer", lam + tau_reg_exp, tau_reg_lpow),
        ("C14(d) R(1-e) * (lam k^{-1/3} + c'^{-1} log c') buffer", 2 * lam, 1),
        ("C14(d) additive c'^{-2/3} tau_reg k^{-2/3} buffer sum", lam + tau_reg_exp, tau_reg_lpow),
        ("C14(d) additive c'^{-4/3} k^{1/3} buffer sum (J_{3/2} remainder), sum_k k^{-1} = log c'", Fraction(4, 3), 1),
        ("C14(d) additive c'^{-5/3} k^{2/3} + c'^{-2} k buffer sum", Fraction(5, 3) - Nsp_exp / 3, 0),
        ("C14(d) |m_delta(e^{-i psi})| - 1 slit integral c'^{-1/3} delta", Fraction(1, 3) + delta_exp, delta_lpow),
        ("C14(d) F_1 Airy-phase midpoint & boundary error", lam + tau_reg_exp, tau_reg_lpow),
        ("C14(d) v' -> v Jacobian shift c'^{-1} tau_reg^{1/2}", 1 + tau_reg_exp / 2, 1),
        ("C14(d) F_2 & secant J_{3/2} midpoint / asymp error", 2 * lam, 1),
        ("C14(d) T(v, tau_v) A_c' & tau_v' IBP", 2 * lam, 1),
        ("C14(d) A_c -> A_0 (Hermitian O(delta + c'^{-1})) * tau_reg^{-1/2}", lam + delta_exp - tau_reg_exp / 2, 1),
        ("C14(d) E_odd^up B_1 Ai Ai' IBP on [1, S]: c'^{-5/3}", Fraction(5, 3), 0),
        ("C14(d) E_CFU^up secant rem c'^{-2} S + (c'^{-7/3} log) tau_reg^{-3/2}", 2 - sigsp, 0),
        ("C14(d) [0, y_split] 1+R_delta -> D_delta: c'^{-1/3} delta", Fraction(1, 3) + delta_exp, delta_lpow),
    ]

    for name, exp, lpow in upper_d_terms:
        assert exp > Fraction(4, 3) or (exp == Fraction(4, 3) and lpow <= 1), (
            f"Upper (exp, log) failure on {name}: c'^(-{exp}) (log c')^{lpow}"
        )
    worst_upper = min((exp, -lpow) for _, exp, lpow in upper_d_terms)
    assert (worst_upper[0] - Fraction(1, 3), -worst_upper[1]) == claimed_upper
    n_crit = sum(1 for _, exp, lpow in upper_d_terms if exp == Fraction(4, 3) and lpow == 1)

    print(f"  Parsed cutoffs: delta=K_d c'^(-1) log c', N_split=floor(c_0 c'), j_hole=floor(c'/log c')")
    print(f"  Verified {len(lower_terms)} lower terms (-> -C_- c'^(-1) log c') and {len(upper_d_terms)} upper d-terms:")
    print(f"    all upper d-terms <= O(c'^(-4/3) log c') ({n_crit} tight at c'^(-4/3) log c') -> +C_+ c'^(-1) log c': PASS")


def main():
    check_upper_identities()
    check_exponent_table_from_text()
    print("\nPASS: verify_constant_term_c15_upper_checks ([3a], [3b], [3c], [4a])")


if __name__ == "__main__":
    main()
