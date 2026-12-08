#!/usr/bin/env python3
"""Single-core 1D Arb certificate for Part K's small-Delta regime Delta in (0, 5e-5]
using the compact 4-term exact-integer symbol P_4.

Certified for ALL Delta in (0, 5.0e-5] and ALL kappa in [kappa_* - 1e-4, kappa_*]
with delta := kappa_* - kappa <= Delta:
  - Check 1: Exact SymPy identities for P_4 (K.1(1) vanishing, K.1(4) subtraction)
             (c_quad = 58.8 is the exact-rational constant of K.4a(1); no Arb Taylor bound)
             + exact scalar real-collar checks (verify_spinning_integer_collar.py),
               including the signed real-part bound for the second Cauchy radius
               and q_orig, used by Part L's small-Delta two-radius inversion.
  - Check 2: Exact rational whole slit (200 finite + 40 rescaled tail cells,
             no angular/radial/Delta optimisation; Re e_a > 0).
  - Check 3: Edge u_0 in [0, inf) via 6 contiguous Delta-tiered ranges
             [0,4]@5e-5, [4,6]@5e-6, [6,10]@1e-7, [10,25]@1e-20, [25,100]@1e-40,
             [100,inf)@1e-40, with live trivial-tail transfer between tiers and
             explicit Lemma K.3 c >= 2 margins on every non-tail bin.
  - Check 4: Combined quadratic bound D_tot = D_s + D_e < c_quad =>
             12 C_1^{new}(kappa, Delta) <= -c_{1,P4} * Delta^2 < 0 (c_{1,P4} > 40).
"""
import os
import sys
import time
from fractions import Fraction
import sympy as sp
from flint import acb, arb, ctx

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import certify_spinning_integer_exact_slope as K
import spinning_integer_arb_lib as H
from verify_spinning_integer_collar import collar_bounds
from verify_spinning_integer_finite_slit import finite_slit_bounds
from verify_spinning_integer_slit_tail import slit_tail_bounds

J1 = K.J1
C1t = K.C1t

# Compact 4-term exact-integer symbol P_4:
#   P_4(q; zeta) = g_1*q + A_4*(w*q/(1-w*q) - w*q/(1-w*q_*)^2) + sum_{r=2}^3 g_r*(q^r - r*q_*^{r-1}*q)
#   g_r(zeta) = B^3 * z^2 * (c0 + c1*tau + (1-B)*(c2 + c3*tau + c4*tau^2))   [exact O(zeta^3) at zeta = 0]
#   A_4(zeta) = B^6 * 13 * z * (1 + (1/4)*sqrt(z)*tau)                       [exact O(zeta^6) at zeta = 0]
C_AMP_S, B0_AMP_S, M_B, POW_B = "13", "0.25", 6, 3
C1_W_S, C2_W_S, C3_W_S, C4_W_S = "0.01", "0.15", "0.03", "0.02"
P2_OMB = (7, 41, 356, -333, -106)
P3_OMB = (-13, -7, -1544, 1498, -535)
D_HI_S = "5.0e-5"


def eval_omb(coeffs, tau, omB):
    c0, c1, c2, c3, c4 = [arb(c) for c in coeffs]
    return c0 + c1 * tau + omB * (c2 + tau * (c3 + c4 * tau))


def eval_omb_j1(coeffs, tau_j, omB_j):
    c0, c1, c2, c3, c4 = [arb(c) for c in coeffs]
    return J1(acb(c0)) + tau_j * c1 + omB_j * (J1(acb(c2)) + tau_j * (J1(acb(c3)) + tau_j * c4))


def eval_P4_D012(q, qs, g1, A, w, g2, g3):
    dq = q - qs
    i1 = acb(1) / (acb(1) - w * qs)
    wq = w * q
    i2 = acb(1) / (acb(1) - wq)
    D0 = g1 * dq + A * ((w * dq * i1) ** 2) * i2 + g2 * (dq * dq) + g3 * (q**3 - qs**3 - 3 * qs * qs * dq)
    H1 = A * wq * (i2 * i2 - i1 * i1)
    D1 = g1 * q + H1 + 2 * g2 * (q * q - qs * q) + 3 * g3 * (q**3 - qs * qs * q)
    H2 = H1 + 2 * A * (wq * wq) * (i2 ** 3)
    D2 = g1 * q + H2 + 2 * g2 * (2 * q * q - qs * q) + 3 * g3 * (3 * q**3 - qs * qs * q)
    return D0, D1, D2


def eval_P4_edge_j1(u_iv):
    pi, _, _, _, g1_c, _ = K.consts()
    c_amp, b0_amp = arb(C_AMP_S), arb(B0_AMP_S)
    c1_w, c2_w, c3_w, c4_w = arb(C1_W_S), arb(C2_W_S), arb(C3_W_S), arb(C4_W_S)
    u_j = J1(u_iv, acb(1))
    th_v = K.mono_inc(lambda u: (pi * u).tanh(), u_iv)
    sech2_v = K.mono_dec(lambda u: arb(1) / ((pi * u).cosh() ** 2), u_iv)
    th_j = J1(th_v, pi * sech2_v)
    sech2_j = J1(sech2_v, -2 * pi * sech2_v * th_v)
    sq1s_j = (J1(acb(1)) + sech2_j).sqrt()
    s_j = th_j / sq1s_j
    rs_v = K.mono_dec(K.r_star_scalar, u_iv)
    urs_v = K.mono_inc(lambda u: u * K.r_star_scalar(u), u_iv)
    dash_v = pi * th_v / (1 + sech2_v).sqrt()
    drs_v = (2 * dash_v - 2 * u_iv * rs_v) / (H.arb_sq(u_iv) + arb("0.25"))
    rs_j = J1(rs_v, drs_v)
    F_j = J1(acb(rs_v / 2, urs_v), acb(drs_v / 2, rs_v + u_iv * drs_v))
    qs_j = (-F_j).exp()
    z_j = J1(acb(1)) - qs_j
    sz_j = z_j.sqrt()
    tau_j = sech2_j - acb(0, 1) * th_j * sq1s_j
    tau2_j = tau_j * tau_j
    B_j = (J1(acb(1)) - tau2_j) / 2
    omB_j = (J1(acb(1)) + tau2_j) / 2
    inv_den_j = s_j / (acb(0, -1) + c3_w * s_j * sz_j)
    ea_j = z_j * (c1_w * z_j + c2_w * sz_j * inv_den_j) + c4_w * omB_j
    w_j = (-ea_j).exp()
    B2 = B_j * B_j
    B3 = B2 * B_j
    B6 = B3 * B3
    A_j = B6 * c_amp * z_j * (J1(acb(1)) + b0_amp * sz_j * tau_j)
    t1_j = g1_c * (u_j + acb(0, arb("0.5"))) * th_j - acb(2)
    g1_j = t1_j * F_j.exp()
    pref_j = B3 * z_j * z_j
    g2_j = pref_j * eval_omb_j1(P2_OMB, tau_j, omB_j)
    g3_j = pref_j * eval_omb_j1(P3_OMB, tau_j, omB_j)
    return rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j, ea_j, th_v


def eval_P4_Phi0_j1(f_val, rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j):
    q_j = (-f_val * F_j).exp()
    dq_j = q_j - qs_j
    i1 = J1(acb(1)) / (J1(acb(1)) - w_j * qs_j)
    i2 = J1(acb(1)) / (J1(acb(1)) - w_j * q_j)
    wdq = w_j * dq_j * i1
    D0 = g1_j * dq_j + A_j * (wdq * wdq) * i2 + g2_j * (dq_j * dq_j) + g3_j * (dq_j * dq_j) * (q_j + qs_j * arb(2))
    return -(f_val - 1) * rs_j + D0


def eval_P4_D0_qth_j1(f_val, th_val, u_j, rs_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j):
    ct = th_val.cos()
    st = th_val.sin()
    r2_j = u_j * u_j + arb("0.25")
    q_j = (r2_j * rs_j * acb(-2 * ct * ct * f_val, 2 * ct * st * f_val)).exp()
    dq_j = q_j - qs_j
    i1 = J1(acb(1)) / (J1(acb(1)) - w_j * qs_j)
    i2 = J1(acb(1)) / (J1(acb(1)) - w_j * q_j)
    wdq = w_j * dq_j * i1
    D0 = g1_j * dq_j + A_j * (wdq * wdq) * i2 + g2_j * (dq_j * dq_j) + g3_j * (dq_j * dq_j) * (q_j + qs_j * arb(2))
    return -(f_val - 1) * rs_j + D0


# ---------------------------------------------------------------------------
# CHECK 1: Exact SymPy identities and real-collar bounds (c_quad = 58.8 from K.4a(1))
# ---------------------------------------------------------------------------
def check_1_sympy_and_collar():
    t0 = time.time()
    ctx.dps = 30
    # 1a. Exact SymPy identities for P_4:
    q, qs, w_s, A_s, g1_s, g2_s, g3_s = sp.symbols("q qs w A g1 g2 g3")
    P_raw = g1_s * q + A_s * (w_s * q / (1 - w_s * q) - w_s * q / (1 - w_s * qs) ** 2) + g2_s * (q**2 - 2 * qs * q) + g3_s * (q**3 - 3 * qs**2 * q)
    P_qs = P_raw.subs(q, qs)
    P_diff = g1_s * (q - qs) + A_s * (w_s * (q - qs) / (1 - w_s * qs)) ** 2 / (1 - w_s * q) + g2_s * (q - qs) ** 2 + g3_s * (q**3 - qs**3 - 3 * qs**2 * (q - qs))
    assert sp.simplify(P_raw - P_qs - P_diff) == 0
    # Check exact (1-B) -> tau polynomial conversion:
    tau_s = sp.Symbol("tau")
    omB_s = (1 + tau_s**2) / 2
    p2_expr = sp.expand(P2_OMB[0] + P2_OMB[1] * tau_s + omB_s * (P2_OMB[2] + P2_OMB[3] * tau_s + P2_OMB[4] * tau_s**2))
    p3_expr = sp.expand(P3_OMB[0] + P3_OMB[1] * tau_s + omB_s * (P3_OMB[2] + P3_OMB[3] * tau_s + P3_OMB[4] * tau_s**2))
    assert p2_expr == -53 * tau_s**4 - sp.Rational(333, 2) * tau_s**3 + 125 * tau_s**2 - sp.Rational(251, 2) * tau_s + 185
    assert p3_expr == -sp.Rational(535, 2) * tau_s**4 + 749 * tau_s**3 - sp.Rational(2079, 2) * tau_s**2 + 742 * tau_s - 785
    # Exact order of vanishing at zeta = 0: tau(zeta) = (zeta-1)/(zeta+1) => B(zeta) = (1-tau^2)/2 = 2*zeta/(zeta+1)^2 = O(zeta)
    # => B^3 = O(zeta^3), B^6 = O(zeta^6) identically:
    xi_s_sym = sp.Symbol("xi", positive=True)
    tau_z = (xi_s_sym - 1) / (xi_s_sym + 1)
    B_sym = sp.simplify((1 - tau_z**2) / 2)
    assert sp.simplify(B_sym - 2 * xi_s_sym / (xi_s_sym + 1) ** 2) == 0
    assert sp.series(B_sym**POW_B, xi_s_sym, 0, 3).removeO() == 0
    assert sp.series(B_sym**M_B, xi_s_sym, 0, 6).removeO() == 0

    # 1b. c_quad = 58.8 is the exact-rational K.4a(1) constant (verify_spinning_integer_k4_exact_checks.py);
    #     the K-side SymPy identities and the local continuation diagnostic are cheap and run here.
    pi, xi_s, k_s, _, g1_c, _ = K.consts()
    K.check_1_symbolic_identities()
    c_quad_lo = arb("58.8")

    # 1c--d. All five real-collar inequalities are now analytic (K.4(1)).
    # Verify the scalar constants independently, with the live coefficient tables.
    collar_bounds(P2_OMB, P3_OMB)
    print(
        f"[Check 1: P_4 SymPy + analytic collar] PASS in {time.time()-t0:.2f}s | "
        "c_quad = 58.8 (K.4a(1)), h_4/xi^2 < -0.59999, w_4 < 0.037, "
        "M15 < 69000, signed M_e05 < 0.397, q_orig < -2.99",
        flush=True,
    )
    return c_quad_lo


# ---------------------------------------------------------------------------
# CHECK 2: Whole slit, exact coefficient enclosures and analytic coercivity
# ---------------------------------------------------------------------------
def check_2_slit():
    t0 = time.time()
    ctx.dps = 30
    # Both rational slit certificates use the fixed paper constants.
    if not (Fraction(D_HI_S) == Fraction('0.00005')
            and (C_AMP_S, B0_AMP_S, M_B, POW_B) == ('13', '0.25', 6, 3)
            and (C1_W_S, C2_W_S, C3_W_S, C4_W_S) == ('0.01', '0.15', '0.03', '0.02')
            and P2_OMB == (7, 41, 356, -333, -106)
            and P3_OMB == (-13, -7, -1544, 1498, -535)):
        raise AssertionError('slit certificate parameter mismatch')
    finite_cost, finite_ea = finite_slit_bounds()
    tail_cost, tail_ea = slit_tail_bounds()
    ds = finite_cost + tail_cost
    if not (finite_ea > 0 and tail_ea > 0 and tail_cost < Fraction('1e-11')):
        raise AssertionError('slit certificate margin')
    Ds_tot = (arb(ds.numerator) / arb(ds.denominator)).upper()
    print(
        f"[Check 2: P_4 Slit [xi_*, inf)] PASS in {time.time()-t0:.2f}s | "
        "finite < 10.94, tail < 3e-15 (240 exact coefficient cells, zero angular/radial/Delta cells), "
        f"Ds_tot <= {float(Ds_tot):.5f}",
        flush=True,
    )
    return Ds_tot


# ---------------------------------------------------------------------------
# CHECK 3: Edge [0, inf) via 6 contiguous Delta-tiered ranges (1 core)
# ---------------------------------------------------------------------------
def _check_mmp_circle(rho_m, neg_thresh, qs, g1, A, w, g2, g3):
    pi = K.consts()[0]
    stk = [(-pi + 2 * pi * k / 32, -pi + 2 * pi * (k + 1) / 32, 0) for k in range(32)]
    while stk:
        aa, ab, dep = stk.pop()
        am = (aa + ab) / 2
        hr = (ab - aa) / 2
        q_m = rho_m * acb(0, am).exp()
        q_iv = rho_m * acb(0, aa.union(ab)).exp()
        if abs(acb(1) - w * q_iv).lower() <= arb("1e-6"):
            if dep < 6:
                stk.append((am, ab, dep + 1))
                stk.append((aa, am, dep + 1))
                continue
            return False
        d0_m, _, _ = eval_P4_D012(q_m, qs, g1, A, w, g2, g3)
        _, d1_iv, _ = eval_P4_D012(q_iv, qs, g1, A, w, g2, g3)
        ub = (d0_m.real.upper() + abs(d1_iv.imag).upper() * hr).upper()
        if ub < neg_thresh:
            continue
        elif dep < 6:
            stk.append((am, ab, dep + 1))
            stk.append((aa, am, dep + 1))
        else:
            return False
    return True


def cert_edge_fin_range(u_pts, D_hi, label):
    t0 = time.time()
    ctx.dps = 30
    pi, _, _, _, g1_c, gamma_c = K.consts()
    u_stk = list(reversed(list(zip(u_pts[:-1], u_pts[1:]))))
    tot_De = arb(0)
    min_ea = arb("1e9")
    max_c2 = arb(0)
    max_C0 = arb(0)
    n_bins = 0
    while u_stk:
        ua, ub = u_stk.pop()
        assert (ub - ua) > arb("1e-5"), f"{label}: split floor at u=[{float(ua):.4f},{float(ub):.4f}]"
        um = (ua + ub) / 2
        du_h = (ub - ua) / 2
        u_iv = ua.union(ub)
        rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j, ea_j, th_v = eval_P4_edge_j1(u_iv)
        rs_m, F_m, qs_m, g1_m, A_m, w_m, g2_m, g3_m, ea_m, _ = eval_P4_edge_j1(um)
        rs, F, qs, g1, A, w, g2, g3, ea = rs_j.v.real, F_j.v, qs_j.v, g1_j.v, A_j.v, w_j.v, g2_j.v, g3_j.v, ea_j.v
        ea_re_lo = (ea_m.v.real - abs(ea_j.d.real).upper() * du_h).lower().max(ea.real.lower())
        if not (ea_re_lo > 0):
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue

        D_lin_iv, om_th_iv, cq_iv, pL_iv, vL_iv = K.edge_A_shift_params(u_iv, arb(0), D_hi)
        hat_a_lo = (arb(1) - D_hi * D_lin_iv.upper().max(arb(0))).lower()
        w_abs = (-ea_re_lo).exp().upper()
        om_wqs_lo = abs(acb(1) - w * qs).lower()
        om_1_lo = (1 - w_abs).lower()
        g1_ub = (abs(g1_m.v) + abs(g1_j.d) * du_h).upper().min(abs(g1).upper())
        A_ub = (abs(A_m.v) + abs(A_j.d) * du_h).upper().min(abs(A).upper())
        g2_ub = (abs(g2_m.v) + abs(g2_j.d) * du_h).upper().min(abs(g2).upper())
        g3_ub = (abs(g3_m.v) + abs(g3_j.d) * du_h).upper().min(abs(g3).upper())
        W_l1 = (g1_ub + A_ub * (w_abs / om_1_lo + w_abs / (om_wqs_lo ** 2)) + 3 * g2_ub + 4 * g3_ub).upper()
        c2_val = (D_hi * (2 * W_l1 + rs.upper())).upper()
        if not (c2_val < gamma_c):
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue

        def M1_of_rho(rho):
            om_r = (1 - w_abs * rho).lower()
            return (
                g1_ub * rho + A_ub * w_abs * rho * (1 / (om_r ** 2) + 1 / (om_wqs_lo ** 2))
                + 2 * g2_ub * rho * (rho + abs(qs).upper()) + 3 * g3_ub * rho * (rho * rho + abs(qs).upper() ** 2)
            ).upper()

        def M2_of_rho(rho):
            om_r = (1 - w_abs * rho).lower()
            return (
                g1_ub * rho + A_ub * w_abs * rho * (1 / (om_r ** 2) + 1 / (om_wqs_lo ** 2) + 2 * w_abs * rho / (om_r ** 3))
                + 2 * g2_ub * rho * (2 * rho + abs(qs).upper()) + 3 * g3_ub * rho * (3 * rho * rho + abs(qs).upper() ** 2)
            ).upper()

        def W_l1_of_rho(rho):
            om_r = (1 - w_abs * rho).lower()
            return (
                g1_ub * (rho + abs(qs).upper())
                + A_ub * (w_abs * rho / om_r + w_abs * abs(qs).upper() / om_wqs_lo + w_abs * (rho + abs(qs).upper()) / (om_wqs_lo ** 2))
                + g2_ub * (rho**2 + 2 * rho * abs(qs).upper() + 3 * abs(qs).upper() ** 2)
                + g3_ub * (rho**3 + 3 * abs(qs).upper() ** 2 * rho + 4 * abs(qs).upper() ** 3)
            ).upper()

        r2_hi = (ub * ub + arb("0.25")).upper()
        cq_lo = cq_iv.lower()
        Dlin_hi = D_lin_iv.upper()
        om_abs = abs(om_th_iv).upper()
        cos2_ths_lo = (H.arb_sq(vL_iv) / (H.arb_sq(pL_iv) + H.arb_sq(vL_iv))).lower()
        F_max = (1 + 2 * W_l1 / (rs.lower() * hat_a_lo)).upper()
        th0_lo = (-(2 * ub).atan()).lower()
        th0_hi = (-(2 * ua).atan()).upper()
        th0_abs_hi = (-th0_lo).upper()
        th_star_iv = th0_lo.union(th0_hi) + (-om_abs * D_hi).union(om_abs * D_hi)
        u_j = J1(u_iv, acb(1))
        um_j = J1(um, acb(1))

        df = arb("0.08")
        k2_in = arb(-1)
        for df_try in ["0.08", "0.05", "0.03", "0.015", "0.008", "0.004", "0.002"]:
            df_c = arb(df_try) / (1 + arb("0.05") * um * um)
            f_in_c = (1 - df_c).union(1 + df_c)
            q_in_c = (-f_in_c * F).exp()
            if abs(acb(1) - w * q_in_c).lower() > arb("1e-6"):
                _, d1_in, d2_in = eval_P4_D012(q_in_c, qs, g1, A, w, g2, g3)
                k2_c = (-(F * F * d2_in).real).lower()
                if k2_c > arb("0.5"):
                    df, f_in, q_in, k2_in = df_c, f_in_c, q_in_c, k2_c
                    break

        def phi0_mv_ub(fa, fb):
            fm = (fa + fb) / 2
            hf = (fb - fa) / 2
            p_m = eval_P4_Phi0_j1(fm, rs_m, F_m, qs_m, g1_m, A_m, w_m, g2_m, g3_m).v.real
            p_du = eval_P4_Phi0_j1(fm, rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j).d.real
            ub_fm = (p_m + abs(p_du).upper() * du_h).upper()
            f_s = fa.union(fb)
            q_f = (-f_s * F).exp()
            if abs(acb(1) - w * q_f).lower() <= arb("1e-6"):
                return arb("1e9")
            d0_f, d1_f, _ = eval_P4_D012(q_f, qs, g1, A, w, g2, g3)
            ub_dir = (-(f_s - 1) * rs + d0_f.real).upper()
            dphi_df = abs(-rs - (F * d1_f).real).upper()
            return ub_dir.min((ub_fm + dphi_df * hf).upper())

        def direct_th_sweep(fa, fb, th_lo_s, th_hi_s, n_th_sub=12):
            fm = (fa + fb) / 2
            hf = (fb - fa) / 2
            f_s = fa.union(fb)
            r2_s = (ua * ua + arb("0.25")).union(ub * ub + arb("0.25"))
            stk = [(th_lo_s + (th_hi_s - th_lo_s) * kt / n_th_sub, th_lo_s + (th_hi_s - th_lo_s) * (kt + 1) / n_th_sub, 0) for kt in range(n_th_sub)]
            worst_th = arb("-1e9")
            while stk:
                ta, tb, dep = stk.pop()
                t_iv = ta.union(tb)
                d_iv = t_iv - th_star_iv
                s2_pen = arb(0) if (d_iv.lower() <= 0 <= d_iv.upper()) else (d_iv.lower().sin() ** 2).min(d_iv.upper().sin() ** 2).lower()
                if s2_pen > 0 and (-(f_s - 1) * rs + 2 * W_l1 + D_hi * fb * rs.upper() * Dlin_hi.max(arb(0)) - cq_lo * fa * rs.lower() * s2_pen / D_hi).upper() < 0:
                    worst_th = worst_th.max(arb("-1"))
                    continue
                tm = (ta + tb) / 2
                hr = (tb - ta) / 2
                ct_s = t_iv.cos()
                st_s = t_iv.sin()
                q_b = acb(-2 * r2_s * ct_s * ct_s * f_s * rs, 2 * r2_s * ct_s * st_s * f_s * rs).exp()
                if abs(acb(1) - w * q_b).lower() <= arb("1e-6"):
                    if dep < 7:
                        stk.append((tm, tb, dep + 1))
                        stk.append((ta, tm, dep + 1))
                        continue
                    return arb("1e9")
                p_mm = eval_P4_D0_qth_j1(fm, tm, um_j, rs_m, qs_m, g1_m, A_m, w_m, g2_m, g3_m).v.real
                p_du = eval_P4_D0_qth_j1(fm, tm, u_j, rs_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j).d.real
                _, d1_b, _ = eval_P4_D012(q_b, qs, g1, A, w, g2, g3)
                d1_ub = abs(d1_b).upper()
                ub_b = (p_mm + abs(p_du).upper() * du_h + (rs.upper() + 2 * r2_hi * rs.upper() * d1_ub) * hf + 2 * r2_hi * fb * rs.upper() * d1_ub * hr).upper()
                val_b = (ub_b + D_hi * fb * rs.upper() * Dlin_hi.max(arb(0)) - cq_lo * fa * rs.lower() * s2_pen / D_hi).upper()
                if val_b < 0:
                    worst_th = worst_th.max(val_b)
                elif dep < 7:
                    stk.append((tm, tb, dep + 1))
                    stk.append((ta, tm, dep + 1))
                else:
                    return val_b
            return worst_th

        def seg_tot_ub(fa, fb):
            den_loc = (cq_lo * fa * rs.lower()).lower()
            num0 = (D_hi * (2 * W_l1 + rs.upper() + D_hi * fb * rs.upper() * Dlin_hi.max(arb(0)))).upper()
            if not (den_loc > 0 and (num0 / den_loc).upper() < cos2_ths_lo):
                return direct_th_sweep(fa, fb, -pi / 2, pi / 2, n_th_sub=12)
            s2_loc = (num0 / den_loc).upper()
            W_cur = (2 * W_l1).upper()
            yl = pi / 2
            for _ in range(4):
                num_loc = (D_hi * (W_cur + rs.upper() + D_hi * fb * rs.upper() * Dlin_hi.max(arb(0)))).upper()
                s2_try = (num_loc / den_loc).upper()
                if s2_try < s2_loc:
                    s2_loc = s2_try
                yl_new = ((s2_loc.sqrt().asin() * arb("1.05") + arb("1e-9")).min(pi / 2)).upper() if s2_loc < arb("0.95") else pi / 2
                if yl_new >= yl:
                    break
                yl = yl_new
                th_c = (th0_abs_hi + yl + om_abs * D_hi).upper()
                if th_c < (pi / 2 - arb("0.005")):
                    ed_l = (2 * (ua * ua + arb("0.25")) * rs.lower() * (th_c.cos() ** 2).lower()).lower()
                    W_cur = W_l1_of_rho((-ed_l * fa).exp().upper())
                else:
                    break
            sc_l = K.exact_sinc(yl).lower()
            th_c = (th0_abs_hi + yl + om_abs * D_hi).upper()
            ed_l = (2 * (ua * ua + arb("0.25")) * rs.lower() * (th_c.cos() ** 2).lower()).lower() if th_c < (pi / 2 - arb("0.005")) else arb(0)
            rho_f = (-ed_l * fa).exp().upper()
            M1_f = M1_of_rho(rho_f)
            th_lo_s = (th0_lo - yl - om_abs * D_hi).max(-pi / 2).lower()
            th_hi_s = (th0_hi + yl + om_abs * D_hi).min(pi / 2).upper()
            th_s_iv = th_lo_s.union(th_hi_s)
            ct_s = th_s_iv.cos()
            st_s = th_s_iv.sin()
            r2_s = (ua * ua + arb("0.25")).union(ub * ub + arb("0.25"))
            q_box = acb(-2 * r2_s * ct_s * ct_s * fa.union(fb) * rs, 2 * r2_s * ct_s * st_s * fa.union(fb) * rs).exp()
            if abs(acb(1) - w * q_box).lower() > arb("1e-6"):
                _, d1_box, _ = eval_P4_D012(q_box, qs, g1, A, w, g2, g3)
                M1_f = M1_f.min(abs(d1_box).upper())
            Ly_f = (2 * r2_hi * rs.upper() * M1_f).upper()
            cost_f = (D_hi * (rs.upper() * Dlin_hi.max(arb(0)) + Ly_f * om_abs + (Ly_f * Ly_f) / (4 * cq_lo * rs.lower() * sc_l * sc_l))).upper()
            if fa >= arb("2.5"):
                fast_ub = (-(fa - 1) * rs.lower() + W_l1_of_rho(rho_f) + fb * cost_f).upper()
                if fast_ub < 0:
                    return fast_ub
            phi0_ub = phi0_mv_ub(fa, fb)
            res = (phi0_ub + fb * cost_f).upper()
            if not (res < 0):
                res = res.min(direct_th_sweep(fa, fb, th_lo_s, th_hi_s, n_th_sub=12))
            return res

        ok_bin = k2_in > arb("0.5")
        if ok_bin:
            p0_m = eval_P4_Phi0_j1(arb(0), rs_m, F_m, qs_m, g1_m, A_m, w_m, g2_m, g3_m).v.real
            p0_du = eval_P4_Phi0_j1(arb(0), rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j).d.real
            phi0_zero = (p0_m + abs(p0_du).upper() * du_h).upper()
            if not (phi0_zero < 0 and phi0_mv_ub(1 - df, 1 - df) < 0 and phi0_mv_ub(1 + df, 1 + df) < 0):
                ok_bin = False
        if ok_bin:
            f_zero = arb("0.01").min(1 - df)
            for _ in range(16):
                rad_re = (2 * r2_hi * f_zero * rs.upper()).upper()
                rad_im = (r2_hi * f_zero * rs.upper()).upper()
                q_box = acb((-rad_re).union(arb(0)), (-rad_im).union(rad_im)).exp()
                if abs(acb(1) - w * q_box).lower() > arb("1e-6"):
                    _, d1_box, _ = eval_P4_D012(q_box, qs, g1, A, w, g2, g3)
                    M1_z = M1_of_rho(arb(1)).min(abs(d1_box).upper())
                    if (phi0_zero + f_zero * rs.upper() * (2 * r2_hi * M1_z + D_hi * Dlin_hi.max(arb(0)))).upper() < 0:
                        break
                f_zero = f_zero / 2
            else:
                f_zero = arb(0)
            # Check MMP cutoff for f >= f_mmp (kills [f_mmp, F_max] in 1 circle sweep!):
            f_top = F_max
            y_big = ((pi / 2 - (2 * ub).atan()) / 4).lower()
            th_big = ((2 * ub).atan() + y_big + om_abs * D_hi).upper()
            if th_big < (pi / 2 - arb("0.002")):
                ed_big = (2 * (ua * ua + arb("0.25")) * rs.lower() * (th_big.cos() ** 2).lower()).lower()
                s2_big = (y_big.sin() ** 2).lower().min(cos2_ths_lo)
                f_out_big = (D_hi * (2 * W_l1 + rs.upper() + D_hi * F_max * rs.upper() * Dlin_hi.max(arb(0))) / (cq_lo * rs.lower() * s2_big)).upper()
                for fm_s in ["2.5", "4.0"]:
                    fm_c = arb(fm_s)
                    if fm_c < F_max and fm_c > f_out_big:
                        rho_m = (-ed_big * fm_c).exp().upper()
                        if _check_mmp_circle(rho_m, ((fm_c - 1) * rs.lower() * hat_a_lo).lower(), qs, g1, A, w, g2, g3):
                            f_top = fm_c
                            break
            f_segs = []
            if f_zero < 1 - df:
                for kf in range(12):
                    a_k = f_zero if kf == 0 else f_zero + (1 - df - f_zero) * kf / 12
                    b_k = (1 - df) if kf == 11 else f_zero + (1 - df - f_zero) * (kf + 1) / 12
                    f_segs.append((a_k, b_k))
            f_mid = f_top.min(arb("3.0"))
            if f_mid > 1 + df:
                for kf in range(6):
                    a_k = (1 + df) if kf == 0 else 1 + df + (f_mid - 1 - df) * kf / 6
                    b_k = f_mid if kf == 5 else 1 + df + (f_mid - 1 - df) * (kf + 1) / 6
                    f_segs.append((a_k, b_k))
            if f_top > arb("3.0"):
                cf = arb("3.0")
                while cf < f_top:
                    nf = (cf * arb("1.8")).min(f_top)
                    f_segs.append((cf, nf))
                    cf = nf
            while f_segs:
                fa, fb = f_segs.pop()
                tot_ub = seg_tot_ub(fa, fb)
                if not (tot_ub < 0):
                    fm = (fa + fb) / 2
                    if not (phi0_mv_ub(fm, fm) < 0):
                        ok_bin = False
                        break
                    min_w = arb("1e-5") if fb.upper() <= arb("3.1") else (arb("1e-4") * fa).upper()
                    if (fb - fa) > min_w:
                        f_segs.append((fm, fb))
                        f_segs.append((fa, fm))
                    else:
                        ok_bin = False
                        break
        if not ok_bin:
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue

        # Inner region f in [1 - df, 1 + df]:
        den_in = (cq_lo * (1 - df) * rs.lower()).lower()
        W_cur = (2 * W_l1).upper()
        y_cap = pi / 2
        for _ in range(4):
            num_in = (D_hi * (W_cur + rs.upper() + D_hi * (1 + df) * rs.upper() * Dlin_hi.max(arb(0)))).upper()
            s2_in = (num_in / den_in).upper()
            if s2_in >= cos2_ths_lo:
                break
            y_new = ((s2_in.sqrt().asin() * arb("1.05") + arb("1e-9")).min(pi / 2)).upper() if s2_in < arb("0.95") else pi / 2
            if y_new >= y_cap:
                break
            y_cap = y_new
            th_c = (th0_abs_hi + y_cap + om_abs * D_hi).upper()
            if th_c < (pi / 2 - arb("0.005")):
                ed_in = (2 * (ua * ua + arb("0.25")) * rs.lower() * (th_c.cos() ** 2).lower()).lower()
                W_cur = W_l1_of_rho((-ed_in * (1 - df)).exp().upper())
            else:
                break
        th_in_cap = (th0_abs_hi + y_cap + om_abs * D_hi).upper()
        ed_in = (2 * (ua * ua + arb("0.25")) * rs.lower() * (th_in_cap.cos() ** 2).lower()).lower() if th_in_cap < (pi / 2 - arb("0.002")) else arb(0)
        rho_in = (-ed_in * (1 - df)).exp().upper()
        M1_in = M1_of_rho(rho_in)
        M2_in = M2_of_rho(rho_in)
        th_in_iv = (th0_lo - y_cap - om_abs * D_hi).max(-pi / 2).union((th0_hi + y_cap + om_abs * D_hi).min(pi / 2))
        ct = th_in_iv.cos()
        st = th_in_iv.sin()
        r2_iv = (ua * ua + arb("0.25")).union(ub * ub + arb("0.25"))
        q_in_box = acb(-2 * r2_iv * ct * ct * f_in * rs, 2 * r2_iv * ct * st * f_in * rs).exp()
        if abs(acb(1) - w * q_in_box).lower() > arb("1e-6"):
            _, d1_ib, d2_ib = eval_P4_D012(q_in_box, qs, g1, A, w, g2, g3)
            M1_in = M1_in.min(abs(d1_ib).upper())
            M2_in = M2_in.min(abs(d2_ib).upper())
        L_y_in = (2 * r2_hi * rs.upper() * M1_in).upper()
        sc_prev = K.exact_sinc(y_cap).lower()
        A_y = (cq_lo * (1 - df) * rs.lower() * sc_prev * sc_prev).lower()
        B_y = (D_hi * L_y_in * (1 + df)).upper()
        C_y = (D_hi * D_hi * (1 + df) * (L_y_in * om_abs + rs.upper() * Dlin_hi.max(arb(0)))).upper()
        y_cap = y_cap.min(((B_y + (B_y * B_y + 4 * A_y * C_y).sqrt()) / (2 * A_y) + om_abs * D_hi).upper())
        th_in_iv = (th0_lo - y_cap - om_abs * D_hi).max(-pi / 2).union((th0_hi + y_cap + om_abs * D_hi).min(pi / 2))
        ct = th_in_iv.cos()
        st = th_in_iv.sin()
        q_in_box = acb(-2 * r2_iv * ct * ct * f_in * rs, 2 * r2_iv * ct * st * f_in * rs).exp()
        if abs(acb(1) - w * q_in_box).lower() > arb("1e-6"):
            _, d1_ib, d2_ib = eval_P4_D012(q_in_box, qs, g1, A, w, g2, g3)
            M1_in = M1_in.min(abs(d1_ib).upper())
            M2_in = M2_in.min(abs(d2_ib).upper())

        dlogq_0 = acb(0, 2) * rs * (acb(arb("0.5"), u_iv) ** 2)
        g1q = g1_c * acb(u_iv, arb("0.5")) * th_v - acb(2)
        b_y = abs((g1q * dlogq_0).real).upper()
        L_ft = (abs(dlogq_0) * abs(d1_in - f_in * F * d2_in)).upper()
        C_logq = (2 * r2_hi * (1 + df) * rs.upper()).upper()
        R_yy = (M2_in * C_logq * C_logq + 2 * M1_in * C_logq).upper()
        sc_lo = K.exact_sinc(y_cap + om_abs * D_hi).lower()
        A_q = (cq_lo * (1 - df) * rs.lower() * sc_lo * sc_lo).lower()
        B_q = (D_hi * (arb("0.5") * R_yy + L_ft * L_ft / k2_in)).upper()
        if not (A_q > B_q):
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue
        num_y = (b_y * b_y + 4 * A_q * b_y * om_abs + 4 * A_q * B_q * om_abs * om_abs).upper()
        De_bin = (
            (rs * D_lin_iv).upper().max(arb(0))
            + D_hi * ((rs.upper() * abs(D_lin_iv).upper()) ** 2) / k2_in
            + num_y / (4 * (A_q - B_q))
        ).upper()
        ds_bin = (K.s_of_u_scalar(ub) - K.s_of_u_scalar(ua)).upper()
        tot_De += (2 / pi) * ds_bin * De_bin
        min_ea = min_ea.min(ea_re_lo)
        max_c2 = max_c2.max(c2_val)
        max_C0 = max_C0.max((W_l1 / ua.max(arb(1))).upper())
        n_bins += 1
    print(f"  {label}: PASS in {time.time()-t0:.2f}s ({n_bins}b) | De={float(tot_De):.5f}, max_C0={float(max_C0):.1f}, min_ea={float(min_ea):.5f}, max_c2={float(max_c2):.4f}", flush=True)
    return tot_De.upper(), max_C0, min_ea


def cert_edge_asym_range(u_lo, u_hi, D_hi, n_init, label):
    t0 = time.time()
    ctx.dps = 30
    pi, _, _, _, g1_c, gamma_c = K.consts()
    u_pts = [arb(str(u_lo)) * ((arb(str(u_hi)) / arb(str(u_lo))) ** (arb(k) / n_init)) for k in range(n_init + 1)]
    u_pts[0], u_pts[-1] = arb(str(u_lo)), arb(str(u_hi))
    u_stk = list(reversed(list(zip(u_pts[:-1], u_pts[1:]))))
    tot_De = arb(0)
    max_C0 = arb(0)
    min_ea = arb("1e9")
    nb = 0
    while u_stk:
        ua, ub = u_stk.pop()
        assert (ub - ua) > arb("1e-5"), f"{label}: split floor at u=[{float(ua):.4f},{float(ub):.4f}]"
        um = (ua + ub) / 2
        du_h = (ub - ua) / 2
        u_iv = ua.union(ub)
        rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j, ea_j, th_v = eval_P4_edge_j1(u_iv)
        rs_m, F_m, qs_m, g1_m, A_m, w_m, g2_m, g3_m, ea_m, _ = eval_P4_edge_j1(um)
        rs, F, qs, g1, A, w, g2, g3, ea = rs_j.v.real, F_j.v, qs_j.v, g1_j.v, A_j.v, w_j.v, g2_j.v, g3_j.v, ea_j.v
        ea_re_lo = (ea_m.v.real - abs(ea_j.d.real).upper() * du_h).lower().max(ea.real.lower())
        if not (ea_re_lo > 0):
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue
        D_lin_iv, om_th_iv, cq_iv, pL_iv, vL_iv = K.edge_A_shift_params(u_iv, arb(0), D_hi)
        hat_a_lo = (arb(1) - D_hi * D_lin_iv.upper().max(arb(0))).lower()
        w_abs = (-ea_re_lo).exp().upper()
        om_wqs_lo = abs(acb(1) - w * qs).lower()
        om_1_lo = (1 - w_abs).lower()
        g1_ub = (abs(g1_m.v) + abs(g1_j.d) * du_h).upper().min(abs(g1).upper())
        A_ub = (abs(A_m.v) + abs(A_j.d) * du_h).upper().min(abs(A).upper())
        g2_ub = (abs(g2_m.v) + abs(g2_j.d) * du_h).upper().min(abs(g2).upper())
        g3_ub = (abs(g3_m.v) + abs(g3_j.d) * du_h).upper().min(abs(g3).upper())
        W_l1 = (g1_ub + A_ub * (w_abs / om_1_lo + w_abs / (om_wqs_lo ** 2)) + 3 * g2_ub + 4 * g3_ub).upper()
        assert (D_hi * (2 * W_l1 + rs.upper())).upper() < gamma_c
        r2_hi = (ub * ub + arb("0.25")).upper()
        cq_lo = cq_iv.lower()
        Dlin_hi = D_lin_iv.upper()
        om_abs = abs(om_th_iv).upper()
        cos2_ths_lo = (H.arb_sq(vL_iv) / (H.arb_sq(pL_iv) + H.arb_sq(vL_iv))).lower()
        F_max = (1 + 2 * W_l1 / (rs.lower() * hat_a_lo)).upper()
        M1_unit = (g1_ub + A_ub * w_abs * (1 / (om_1_lo ** 2) + 1 / (om_wqs_lo ** 2)) + 2 * g2_ub * (1 + abs(qs).upper()) + 3 * g3_ub * (1 + abs(qs).upper() ** 2)).upper()
        Ly_unit = (2 * r2_hi * rs.upper() * M1_unit).upper()
        cost_global = (D_hi * (rs.upper() * Dlin_hi.max(arb(0)) + Ly_unit * om_abs + (pi * pi * Ly_unit * Ly_unit) / (16 * cq_lo * rs.lower()))).upper()
        p0_m = eval_P4_Phi0_j1(arb(0), rs_m, F_m, qs_m, g1_m, A_m, w_m, g2_m, g3_m).v.real
        p0_du = eval_P4_Phi0_j1(arb(0), rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j).d.real
        phi0_zero = (p0_m + abs(p0_du).upper() * du_h).upper()
        y_big = ((pi / 2 - (2 * ub).atan()) / 50).lower()
        th_big = ((2 * ub).atan() + y_big + om_abs * D_hi).upper()
        ed_big = (2 * (ua * ua + arb("0.25")) * rs.lower() * (th_big.cos() ** 2).lower()).lower()
        s2_big = (y_big.sin() ** 2).lower().min(cos2_ths_lo)
        f_out_min = (D_hi * (2 * W_l1 + rs.upper() + D_hi * F_max * rs.upper() * Dlin_hi.max(arb(0))) / (cq_lo * rs.lower() * s2_big)).upper()
        f_zero = ((-phi0_zero) / (arb("2.0") * (2 * r2_hi * rs.upper() * M1_unit + D_hi * rs.upper() * Dlin_hi.max(arb(0))))).lower()
        ok_bin = (phi0_zero < 0) and (f_out_min < f_zero) and ((6 * cost_global).upper() < arb("0.05"))
        df = arb("0.08") / (1 + arb("0.05") * um * um)
        k2_in = arb(-1)
        if ok_bin:
            for c_df in ["0.08", "0.04", "0.02", "0.01", "0.004", "0.002", "0.001"]:
                df_c = arb(c_df) / (1 + arb("0.05") * um * um)
                f_in_c = (1 - df_c).union(1 + df_c)
                q_in_c = (-f_in_c * F).exp()
                if abs(acb(1) - w * q_in_c).lower() > arb("1e-6"):
                    _, d1_in, d2_in = eval_P4_D012(q_in_c, qs, g1, A, w, g2, g3)
                    k2_c = (-(F * F * d2_in).real).lower()
                    if k2_c > arb("1.0"):
                        df, f_in, q_in, k2_in = df_c, f_in_c, q_in_c, k2_c
                        break
        if not (ok_bin and k2_in > arb("1.0")):
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue

        f_mmp = arb("2.0")
        mmp_ok = False
        for fm_try in ["2.0", "3.0", "5.0"]:
            fm_c = arb(fm_try)
            rho_m = (-ed_big * fm_c).exp().upper()
            if _check_mmp_circle(rho_m, ((fm_c - 1) * rs.lower() * hat_a_lo).lower(), qs, g1, A, w, g2, g3):
                f_mmp = fm_c
                mmp_ok = True
                break
        if not mmp_ok:
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue

        def phi0_1d_ub(fa, fb):
            fm = (fa + fb) / 2
            hf = (fb - fa) / 2
            p_m = eval_P4_Phi0_j1(fm, rs_m, F_m, qs_m, g1_m, A_m, w_m, g2_m, g3_m).v.real
            p_du = eval_P4_Phi0_j1(fm, rs_j, F_j, qs_j, g1_j, A_j, w_j, g2_j, g3_j).d.real
            ub_fm = (p_m + abs(p_du).upper() * du_h).upper()
            f_s = fa.union(fb)
            q_f = (-f_s * F).exp()
            if abs(acb(1) - w * q_f).lower() <= arb("1e-6"):
                return arb("1e9")
            d0_f, d1_f, _ = eval_P4_D012(q_f, qs, g1, A, w, g2, g3)
            return ((-(f_s - 1) * rs + d0_f.real).upper()).min((ub_fm + abs(-rs - (F * d1_f).real).upper() * hf).upper())

        if not (phi0_1d_ub(1 - df, 1 - df) + arb("0.01") < 0 and phi0_1d_ub(1 + df, 1 + df) + arb("0.01") < 0):
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue
        f_segs = []
        for k in range(10):
            a_k = f_zero if k == 0 else f_zero + (1 - df - f_zero) * k / 10
            b_k = (1 - df) if k == 9 else f_zero + (1 - df - f_zero) * (k + 1) / 10
            f_segs.append((a_k, b_k))
        if f_mmp > 1 + df:
            for k in range(6):
                a_k = (1 + df) if k == 0 else 1 + df + (f_mmp - 1 - df) * k / 6
                b_k = f_mmp if k == 5 else 1 + df + (f_mmp - 1 - df) * (k + 1) / 6
                f_segs.append((a_k, b_k))
        while f_segs:
            fa, fb = f_segs.pop()
            val = (phi0_1d_ub(fa, fb) + fb * cost_global).upper()
            if not (val < 0):
                fm = (fa + fb) / 2
                if not ((phi0_1d_ub(fm, fm) + fb * cost_global).upper() < 0):
                    ok_bin = False
                    break
                if (fb - fa) > arb("1e-6"):
                    f_segs.append((fm, fb))
                    f_segs.append((fa, fm))
                else:
                    ok_bin = False
                    break
        if not ok_bin:
            u_stk.append((um, ub))
            u_stk.append((ua, um))
            continue

        y_cap = y_big.min(arb("1e-5"))
        M1_in = M1_unit
        M2_in = (g1_ub + A_ub * w_abs * (1 / om_1_lo**2 + 1 / om_wqs_lo**2 + 2 * w_abs / om_1_lo**3) + 6 * g2_ub + 12 * g3_ub).upper()
        dlogq_0 = acb(0, 2) * rs * (acb(arb("0.5"), u_iv) ** 2)
        g1q = g1_c * acb(u_iv, arb("0.5")) * th_v - acb(2)
        b_y = abs((g1q * dlogq_0).real).upper()
        L_ft = (abs(dlogq_0) * abs(d1_in - f_in * F * d2_in)).upper()
        C_logq = (2 * r2_hi * (1 + df) * rs.upper()).upper()
        R_yy = (M2_in * C_logq * C_logq + 2 * M1_in * C_logq).upper()
        sc_lo = K.exact_sinc(y_cap + om_abs * D_hi).lower()
        A_q = (cq_lo * (1 - df) * rs.lower() * sc_lo * sc_lo).lower()
        B_q = (D_hi * (arb("0.5") * R_yy + L_ft * L_ft / k2_in)).upper()
        assert A_q > B_q
        num_y = (b_y * b_y + 4 * A_q * b_y * om_abs + 4 * A_q * B_q * om_abs * om_abs).upper()
        De_bin = ((rs * D_lin_iv).upper().max(arb(0)) + D_hi * ((rs.upper() * abs(D_lin_iv).upper()) ** 2) / k2_in + num_y / (4 * (A_q - B_q))).upper()
        ds_bin = (arb("8.0") * (-2 * pi * ua).exp() * (ub - ua)).upper()
        tot_De += (2 / pi) * ds_bin * De_bin
        max_C0 = max_C0.max((W_l1 / ua).upper())
        min_ea = min_ea.min(ea_re_lo)
        nb += 1
    print(f"  {label}: PASS in {time.time()-t0:.2f}s ({nb}b) | De={float(tot_De):.3e}, max_C0={float(max_C0):.1f}, min_ea={float(min_ea):.6f}", flush=True)
    return tot_De.upper(), max_C0, min_ea


def _cert_p4_edge_tail_u100_impl(D_asym, max_C0_10_180):
    """Certify P_* edge tail:
      (i) Trivial tail u_0 >= 10 on Delta in [D_asym, 2e-7] using LIVE max_C0_tail = max(max_C0_10_180, max_C0_180);
      (ii) Full edge tail u_0 >= 180 on Delta in (0, D_asym] split at u_cut(Delta) = 0.075 * Delta^{-2/7}
           (Regions E-I, E-II, Small-phase cone 4a-4d, E-III, E-IIIb, E-IV, c>=2 margin, ultra-far tail).
    """
    ctx.dps = 35
    pi, xi_s, k_s, _, g1, c2m = K.consts()
    c_amp, b0_amp = arb(C_AMP_S), arb(B0_AMP_S)
    c1_w, c2_w, c3_w, c4_w = arb(C1_W_S), arb(C2_W_S), arb(C3_W_S), arb(C4_W_S)

    u_min = arb("100.0")
    t_max = (arb(1) / u_min.sqrt()).upper()
    ex_ub = (-2 * pi * u_min).exp().upper()
    eps_as = arb(0).union(2 * ex_ub)
    eps_as_t2 = arb(0).union(4 * u_min * ex_ub)
    sech2_iv = arb(0).union(4 * ex_ub)
    th_iv = (1 - 2 * ex_ub).union(arb(1))
    s_iv = (1 - 5 * ex_ub).union(arb(1))
    tau_iv = acb(sech2_iv, -th_iv * (1 + sech2_iv).sqrt())
    one_m_B_t4 = acb(arb(0).union(16 * u_min * u_min * ex_ub * ex_ub), (-4 * u_min * u_min * ex_ub * (1 + 4 * ex_ub).sqrt()).union(arb(0)))

    c_cut = arb("0.075")
    u_cut_min = (c_cut * (D_asym ** (-arb(2) / 7))).lower()
    assert u_cut_min > arb("30000")
    D_u12_max = (c_cut.sqrt() * (D_asym ** (arb(6) / 7))).upper()
    D_u_max = (c_cut * (D_asym ** (arb(5) / 7))).upper()
    D_u32_max = ((c_cut * c_cut.sqrt()) * (D_asym ** (arb(4) / 7))).upper()
    D_u2_max = ((c_cut * c_cut) * (D_asym ** (arb(3) / 7))).upper()
    D_u52_max = ((c_cut * c_cut * c_cut.sqrt()) * (D_asym ** (arb(2) / 7))).upper()
    D_u3_max = ((c_cut ** 3) * (D_asym ** (arb(1) / 7))).upper()

    # Exact A-shift bounds on u_0 >= 180, Delta <= D_asym, ALL delta in [0, Delta]:
    bt_min = H.arb_nonneg_sqrt((k_s - 3 * D_asym) / 4)
    bt_iv = bt_min.union(xi_s)
    gamma_hi = (3 * pi * (2 * pi * bt_iv).sinh() / (8 * bt_iv)).upper()
    du_per_D_hi = (gamma_hi / (2 * pi * (1 + (1 - gamma_hi * D_asym / 2).sqrt()))).upper()
    uA_ratio_lo = (1 - du_per_D_hi * D_asym / u_min).lower()
    cq_t8_lo = (4 * (uA_ratio_lo ** 4)).lower()
    D_lin_abs_ub = (arb(4) / (u_min * u_min) + 2 * du_per_D_hi / (u_min * uA_ratio_lo * uA_ratio_lo)).upper()
    om_th_per_t2_ub = ((du_per_D_hi + 2 / u_min) / (2 * u_min * uA_ratio_lo)).upper()
    eff_lin_lo = (1 - D_lin_abs_ub * D_asym).lower()
    assert cq_t8_lo > arb("3.999") and eff_lin_lo > arb("0.9999")

    # Exact 256-angle MMP upper bound on P_base(q) - P_base(qs) on u_0 >= 180:
    omB_iv = one_m_B_t4 * (t_max ** 4)
    pr_iv = [
        eval_omb(P2_OMB, tau_iv, omB_iv),
        eval_omb(P3_OMB, tau_iv, omB_iv),
    ]
    pb_Sr_max = arb(0)
    pb_diff_max = arb(0)
    q_dz = (pi + arb("0.01")) * t_max * t_max
    q_im = (-2 * (t_max ** 4)).union(2 * (t_max ** 4))
    for jq in range(16):
        qs_sub = acb((1 - q_dz * (jq + 1) / 16).union(1 - q_dz * jq / 16), q_im)
        for jj in range(256):
            ang = (2 * pi * jj / 256).union(2 * pi * (jj + 1) / 256)
            qq = acb(0, ang).exp()
            tot_Sr = acb(0)
            tot_diff = acb(0)
            S_r = acb(1)
            qsp = acb(1)
            qp = qq * qq
            qsp2 = qs_sub * qs_sub
            dq = qq - qs_sub
            for ri, pv in enumerate(pr_iv):
                r = ri + 2
                if r > 2:
                    qsp *= qs_sub
                    S_r = qq * S_r + (r - 1) * qsp
                    qp *= qq
                    qsp2 *= qs_sub
                tot_Sr += pv * S_r
                tot_diff += pv * (qp - qsp2 - r * (qsp * qs_sub) * dq)
            pb_Sr_max = pb_Sr_max.max(abs(tot_Sr).upper())
            pb_diff_max = pb_diff_max.max(abs(tot_diff).upper())
    B_iv = (acb(1) - tau_iv * tau_iv) / 2
    B3_z2_t4_ub = (abs(B_iv) ** 3 * ((pi + arb("0.01")) ** 2)).upper()
    pb_abs_ub = (B3_z2_t4_ub * pb_diff_max * (t_max ** 4)).upper()
    pb_quad_ub = (B3_z2_t4_ub * pb_Sr_max * (t_max ** 4)).upper()
    assert pb_abs_ub < arb("1.0") and pb_quad_ub < arb("2.0"), (pb_abs_ub, pb_quad_ub)

    def eval_C1t_at_t(t_iv):
        t2 = H.arb_sq(t_iv)
        t4 = H.arb_sq(t2)
        den_u = 1 + t4 / 4
        a_F = (pi + eps_as * t2) / den_u
        b_F = (-pi / 2 + 2 * eps_as_t2) / den_u
        z_c = K.one_m_exp_C1t_over_t2(a_F, t_iv * b_F, t_iv, t2)
        M_z = (z_c.r * z_c.r + t2 * z_c.i1 * z_c.i1).sqrt()
        R_s = ((M_z + z_c.r) / 2).sqrt()
        I_s1 = z_c.i1 / (2 * R_s)
        sz = acb(R_s, t_iv * I_s1) * t_iv
        tau_r = sech2_iv
        tau_i = -th_iv * (1 + sech2_iv).sqrt()
        fac_B0 = C1t(1 + b0_amp * t_iv * (R_s * tau_r - t_iv * I_s1 * tau_i), b0_amp * (R_s * tau_i + t_iv * I_s1 * tau_r), t2)
        B_c = C1t(B_iv.real, arb(0).union(8 * u_min * ex_ub), t2)
        B12 = B_c
        for _ in range(M_B - 1):
            B12 = B12 * B_c
        A_c = B12 * C1t(c_amp, arb(0), t2) * z_c * fac_B0
        z2_t4 = acb(z_c.r * z_c.r - t2 * z_c.i1 * z_c.i1, 2 * t_iv * z_c.r * z_c.i1)
        term_c3 = (c3_w * s_iv * s_iv) * z2_t4 / (acb(1) + acb(0, c3_w * s_iv) * sz)
        e_aF = (-t2 * a_F).exp()
        t4_bF = t4 * b_F
        I_z = e_aF * b_F * (1 - H.arb_sq(t4_bF) / 6).union(arb(1))
        I_s = I_z / (2 * R_s)
        re_ea_t4 = c1_w * z2_t4.real + c2_w * (-s_iv * t_iv * (z_c.r * I_s + I_z * R_s) + term_c3.real) + c4_w * one_m_B_t4.real
        im_ea_t3 = c1_w * t_iv * z2_t4.imag + c2_w * (s_iv * (z_c.r * R_s - t4 * I_z * I_s) + t_iv * term_c3.imag) + c4_w * t_iv * one_m_B_t4.imag
        w_c = K.exp_neg_C1t_scaled(re_ea_t4 * t2, im_ea_t3, t_iv, t2)
        om_wqs_c = K.one_m_exp_C1t_over_t2(a_F + re_ea_t4 * t2, t_iv * b_F + im_ea_t3, t_iv, t2)
        rat = w_c * z_c / om_wqs_c
        N1_c = A_c * rat * rat
        er_w = (-t4 * re_ea_t4).exp()
        x_w = t2 * t_iv * im_ea_t3
        sh_w = (1 - H.arb_sq(x_w) / 24).union(arb(1))
        sf_w = (1 - H.arb_sq(x_w) / 6).union(arb(1))
        R_D = re_ea_t4 * K.one_m_exp_over_w(acb(t4 * re_ea_t4)).real + er_w * (t2 * H.arb_sq(im_ea_t3) / 2) * H.arb_sq(sh_w)
        I_D = er_w * im_ea_t3 * sf_w
        re_H1 = (N1_c.r * R_D + N1_c.i1 * I_D) / (t2 * H.arb_sq(R_D) + H.arb_sq(I_D))
        g1_c = C1t(g1 * th_iv - 2 * t2, g1 * t_iv * th_iv / 2, t2) * K.exp_neg_C1t_scaled(-a_F, -t_iv * b_F, t_iv, t2)
        gt_c = g1_c - A_c * w_c / (om_wqs_c * om_wqs_c)
        g1_t2 = acb(g1_c.r, t_iv * g1_c.i1)
        A_t2_abs = (A_c.r * A_c.r + t2 * A_c.i1 * A_c.i1).sqrt().upper()
        om_wqs_abs = (om_wqs_c.r * om_wqs_c.r + t2 * om_wqs_c.i1 * om_wqs_c.i1).sqrt()
        one_m_w_t4 = re_ea_t4 * (1 - re_ea_t4 * t4 / 2)
        H_l1_t2 = (A_t2_abs / one_m_w_t4 + A_t2_abs / (om_wqs_abs * om_wqs_abs)).upper()
        C0_l1 = (abs(g1_t2).upper() + H_l1_t2 + pb_abs_ub * t2.upper()).upper()
        re_g1z = g1_c.r * z_c.r - t2 * g1_c.i1 * z_c.i1
        Aw_c = A_c * w_c
        qs_c = C1t(1 - t2 * z_c.r, -t2 * z_c.i1, t2)
        neg_Hqs_r = -(Aw_c * qs_c / om_wqs_c).r
        return {
            "t_iv": t_iv, "t2": t2, "t4": t4, "den_u": den_u, "a_F": a_F, "b_F": b_F,
            "re_ea_t4": re_ea_t4, "im_ea_t3": im_ea_t3, "g1_c": g1_c, "g1_t2": g1_t2,
            "gt_c": gt_c, "A_c": A_c, "w_c": w_c, "z_c": z_c, "om_wqs_c": om_wqs_c,
            "Aw_c": Aw_c, "neg_Hqs_r": neg_Hqs_r, "A_t2_abs": A_t2_abs,
            "om_wqs_abs_lo": om_wqs_abs.lower(),
            "H_qs_abs": (A_t2_abs / om_wqs_abs).upper(), "C0_l1": C0_l1,
            "re_g1z": re_g1z, "re_H1": re_H1,
        }

    N_t = 24
    bins_data = []
    max_C0 = arb(0)
    min_re_ea = arb("1e9")
    max_re_ea = arb(0)
    min_im_ea = arb("1e9")
    max_im_ea = arb(0)
    max_g1_t2 = arb(0)
    min_om_wqs_t2 = arb("1e9")
    max_z_re = arb(0)
    max_A_t2 = arb(0)
    min_gt_re = arb("1e9")
    max_gt_im_t = arb(0)
    max_Aw_r = arb(0)
    max_Aw_i1 = arb(0)
    max_neg_H_qs = arb("-1e9")
    max_D0_1 = arb("-1e9")
    max_H_qs = arb(0)
    for k in range(N_t):
        ta = t_max * k / N_t
        tb = t_max * (k + 1) / N_t
        d = eval_C1t_at_t(ta.union(tb))
        max_C0 = max_C0.max(d["C0_l1"])
        min_re_ea = min_re_ea.min(d["re_ea_t4"].lower())
        max_re_ea = max_re_ea.max(d["re_ea_t4"].upper())
        min_im_ea = min_im_ea.min(d["im_ea_t3"].lower())
        max_im_ea = max_im_ea.max(d["im_ea_t3"].upper())
        max_g1_t2 = max_g1_t2.max(abs(d["g1_t2"]).upper())
        min_om_wqs_t2 = min_om_wqs_t2.min(d["om_wqs_abs_lo"])
        max_z_re = max_z_re.max(d["z_c"].r.upper())
        max_A_t2 = max_A_t2.max(d["A_t2_abs"])
        min_gt_re = min_gt_re.min(d["gt_c"].r.lower())
        max_gt_im_t = max_gt_im_t.max(abs(d["gt_c"].i1).upper())
        max_Aw_r = max_Aw_r.max(abs(d["Aw_c"].r).upper())
        max_Aw_i1 = max_Aw_i1.max(abs(d["Aw_c"].i1).upper())
        max_neg_H_qs = max_neg_H_qs.max(d["neg_Hqs_r"].upper())
        max_H_qs = max_H_qs.max(d["H_qs_abs"])
        rs_hi = (2 * pi * tb * tb + 4 * ex_ub).upper()
        pb_q1 = (pb_quad_ub * ((arb("3.2") * tb * tb) ** 2)).upper()
        max_D0_1 = max_D0_1.max((rs_hi + d["re_g1z"] + d["re_H1"] + pb_q1).upper())
        bins_data.append((ta, tb, d))
    assert min_re_ea > arb("0.14") and min_im_ea > arb("0.75") and min_gt_re > arb("0.88") and max_D0_1 < arb("-19.0")

    # Exact Arb lower bound on |1 - w| / t^3 = |1 - exp(-e_a)| / t^3 >= exp(-Re(e_a)) * Im(e_a)/t^3 * sinc(Im(e_a)):
    om_w_t3_lo = ((-max_re_ea * (t_max ** 4)).exp() * min_im_ea * K.exact_sinc(max_im_ea * (t_max ** 3))).lower()
    assert om_w_t3_lo > arb("0.70")

    # (i) LIVE Trivial tail u_0 >= 10 on [D_asym, 2e-7] AND ultra-far tail u >= u_cut on (0, D_asym]:
    # Exact density bound: (2/pi)*ds/du_0 = 4*cosh(pi*u)/(cosh^2(pi*u)+1)^{3/2} < 4/cosh^2(pi*u) < 16*exp(-2*pi*u) for all u >= 0!
    max_C0_tail = max_C0.max(max_C0_10_180).upper()
    tail_u10_per_D = (arb("16.0") * (2 * max_C0_tail + 1) * (arb(10) / (2 * pi) + 1 / (4 * pi * pi)) * (-20 * pi).exp()).upper()
    tail_u10_per_D2 = (tail_u10_per_D / D_asym).upper()
    pass
    # Lemma K.3 c >= 2 margin on [180, u_cut]: Delta*(W_* - Re(h_*) + r_*) <= Delta*(2*W_* + r_*) <= 2*max_C0*D_u_max + 2*pi*t_max^2*D_asym < gamma:
    assert (2 * max_C0 * D_u_max + (2 * pi * t_max * t_max + 4 * ex_ub) * D_asym).upper() < c2m - arb("0.1")
    assert (4 * pi * c_cut * (D_asym ** (-arb(2) / 7))) > arb(20)
    tail_ultra_per_D2 = (arb("16.0") * (2 * max_C0_tail + 1) * (u_cut_min / (2 * pi) + 1 / (4 * pi * pi)) * (-2 * pi * u_cut_min).exp() / D_asym).upper()
    assert tail_ultra_per_D2.is_finite() and tail_ultra_per_D2 < arb("1e-100")

    # Exact enclosure of phi_* := pi/2 + theta_* = atan(2*v_L^2 / u_A) in [phi_s_lo*t^2, phi_s_hi*t^2]:
    vL_lo = (arb("0.5") - 2 * D_asym / (u_min * u_min * uA_ratio_lo * uA_ratio_lo)).lower()
    tan_phis_lo = (2 * vL_lo * vL_lo).lower()
    tan_phis_hi = (arb("0.5") / uA_ratio_lo).upper()
    phi_s_lo = (tan_phis_lo / (1 + tan_phis_hi * tan_phis_hi * (t_max ** 4))).lower()
    phi_s_hi = tan_phis_hi
    assert arb("0.49") < phi_s_lo and phi_s_hi < arb("0.51")

    # Region E-I (theta in [-pi/4, pi/2), all f >= 0):
    # Note as theta -> +pi/2, sin^2(theta - theta_*) >= cos^2(theta_*) = sin^2(phi_*) >= (phi_s_lo * t^2 * sinc(phi_s_hi * t_max^2))^2!
    sin2_EI_t4_lo = ((phi_s_lo * K.exact_sinc(phi_s_hi * t_max * t_max)) ** 2).lower()
    assert sin2_EI_t4_lo < ((pi / 4 - phi_s_hi * t_max * t_max).sin() ** 2).lower() / (t_max ** 4)
    r_EI = arb("0.004")
    # Subcase E-Ia (f*r_* >= r_EI * t^8): Pen * Delta * t^{-4} >= cq_t8_lo * r_EI * sin2_EI_t4_lo vs (2*W_* + r_*) * Delta * t^{-4} <= 2*max_C0*D_u3_max + 2*pi*D_u_max:
    assert (cq_t8_lo * r_EI * sin2_EI_t4_lo).lower() > (2 * max_C0 * D_u3_max + (2 * pi + 4 * ex_ub / (t_max * t_max)) * D_u_max).upper()
    # Subcase E-Ib (0 <= f*r_* <= r_EI * t^8): |log q| <= dq_EI_t4 * t^4 => MVT from q=1:
    dq_EI_t4 = (2 * (1 + (t_max ** 4) / 4) * r_EI).upper()
    om_EI_t3 = (om_w_t3_lo - dq_EI_t4 * t_max).lower()
    assert om_EI_t3 > arb("0.60")
    dP_EI = (max_g1_t2 * dq_EI_t4 * t_max * t_max + max_A_t2 * dq_EI_t4 * (1 / (om_EI_t3 ** 2) + t_max * t_max / (min_om_wqs_t2 ** 2)) + pb_abs_ub).upper()
    assert (max_D0_1 + dP_EI) < arb("-10.0")

    # Region E-II (theta in (-pi/2, -pi/4), |y| >= 0.015 * t^2):
    # Split phi_q := pi/2 + theta in (0, pi/4) at phi_cut = 1.04 * t^2:
    phi_cut_t2 = arb("1.04")
    assert ((phi_cut_t2 * t_max * t_max).tan() / (t_max * t_max)).upper() < arb("1.05")
    # Subcase E-II-near (phi_q <= 1.04*t^2):
    #   (a) f*r_* >= 0.20*t^2: Pen * t^2 >= cq_t8_lo * 0.20 * sin2_II_t4 / D_asym > 2*max_C0 + 2*pi*t_max^4:
    sin2_II_t4 = ((arb("0.015") * K.exact_sinc(arb("0.015") * t_max * t_max)) ** 2).lower()
    pen_IIa_t2 = (cq_t8_lo * arb("0.20") * sin2_II_t4 / D_asym).lower()
    rhs_IIa_t2 = (2 * max_C0 + 2 * pi * (t_max ** 4) + 4 * ex_ub * t_max * t_max).upper()
    assert pen_IIa_t2 > rhs_IIa_t2
    #   (b) 0 <= f*r_* <= 0.20*t^2 & phi_q <= 1.04*t^2 => x2 <= 2*(1+t_max^4/4)*0.20*1.04 < 0.52 and x1 <= 1.05*t^2*x2 (inside Small-phase cone 4a-4d!):
    assert (2 * (1 + (t_max ** 4) / 4) * arb("0.20") * phi_cut_t2).upper() < arb("0.52")
    # Subcase E-II-far (phi_q in [1.04*t^2, pi/4]): here sin(y) >= c_y_far * phi_q:
    c_y_far = ((phi_cut_t2 - phi_s_hi) * K.exact_sinc(phi_cut_t2 * t_max * t_max) / phi_cut_t2).lower().min(((pi / 4 - phi_s_hi * t_max * t_max).sin() / (pi / 4)).lower())
    assert c_y_far > arb("0.50")
    #   (a) 0 <= f*r_* <= 0.004*t^8: |log q| <= sqrt(2)*(1+t_max^4/4)*0.004*t^4 => MVT from q=1:
    dq_IIb_t4 = (arb(2).sqrt() * (1 + (t_max ** 4) / 4) * arb("0.004")).upper()
    om_IIb_t3 = (om_w_t3_lo - dq_IIb_t4 * t_max).lower()
    assert om_IIb_t3 > arb("0.60")
    dP_IIb = (max_g1_t2 * dq_IIb_t4 * t_max * t_max + max_A_t2 * dq_IIb_t4 * (1 / (om_IIb_t3 ** 2) + t_max * t_max / (min_om_wqs_t2 ** 2)) + pb_abs_ub).upper()
    assert (max_D0_1 + dP_IIb) < arb("-10.0")
    #   (b) x2 >= 0.005*t (so f*r_* >= 0.005*t^5 / (2*(1+t_max^4/4)*phi_q)): Pen*t^2 >= cq_t8_lo * 0.005 * c_y_far^2 * phi_cut_t2 / (2.01 * D_u12_max) > rhs_IIa_t2:
    assert (2 * (1 + (t_max ** 4) / 4)).upper() < arb("2.01")
    assert (cq_t8_lo * arb("0.005") * c_y_far * c_y_far * phi_cut_t2 / (arb("2.01") * D_u12_max)).lower() > rhs_IIa_t2
    #   (c) f*r_* > 0.004*t^8 and 0 <= x2 <= 0.005*t (x1 <= x2 <= 0.005*t): Im(ea + i*x2) >= min_im_ea*t^3 > 0 (no pole!),
    #       so P_*(q)-P_*(qs)+r_* <= C_no_pole_t / t, beaten by Pen*t >= cq_t8_lo * 0.004 * (c_y_far * phi_cut_t2)^2 / D_u52_max:
    om_nopole_t3_lo = ((-max_re_ea * (t_max ** 4) - arb("0.005") * t_max).exp() * min_im_ea * K.exact_sinc(max_im_ea * (t_max ** 3) + arb("0.005") * t_max)).lower()
    assert om_nopole_t3_lo > arb("0.60")
    C_no_pole_t = (max_A_t2 / om_nopole_t3_lo + max_g1_t2 * (arb("0.01") + (max_z_re + arb("0.05")) * t_max) + (max_H_qs + pb_abs_ub + 2 * pi * t_max * t_max) * t_max).upper()
    assert (cq_t8_lo * arb("0.004") * (c_y_far * phi_cut_t2) ** 2 / D_u52_max).lower() > C_no_pole_t
    # Also certify that for |y| <= 0.015*t^2 and f in [0, 0.05], (x1, x2) lies inside the Small-phase cone (4a-4d):
    phi_near_hi_t2 = (phi_s_hi + arb("0.015")).upper()
    assert (2 * (1 + (t_max ** 4) / 4) * arb("0.05") * (2 * pi + 4 * ex_ub / (t_max * t_max)) * phi_near_hi_t2).upper() < arb("0.52")
    assert ((phi_near_hi_t2 * t_max * t_max).tan() / (t_max * t_max)).upper() < arb("1.05")

    # Small-phase cone (0 <= x2 <= 0.52, 0 <= x1 <= 1.05*t^2*x2): Sub-regions 4a..4d!
    max_4a = arb("-1e9")
    for ta, tb, d in bins_data:
        t_iv, t2, t4 = d["t_iv"], d["t2"], d["t4"]
        rs_hi = (2 * pi * tb * tb + 4 * ex_ub).upper()
        for jl in range(12):
            l_iv = (arb("1.5") * jl / 12).union(arb("1.5") * (jl + 1) / 12)
            for jf in range(3):
                fr = (arb(jf) / 3).union(arb(jf + 1) / 3)
                x1_t5 = arb("1.05") * fr * l_iv
                om_q_c = K.one_m_exp_C1t_over_t2(t2 * t_iv * x1_t5, l_iv, t_iv, t2)
                dq_c = d["z_c"] - om_q_c
                rat_q = d["w_c"] * dq_c / d["om_wqs_c"]
                Nq_c = d["A_c"] * rat_q * rat_q
                re_q = d["re_ea_t4"] + t_iv * x1_t5
                im_q = d["im_ea_t3"] + l_iv
                er_q = (-t4 * re_q).exp()
                x_q = t2 * t_iv * im_q
                sh_q = (1 - H.arb_sq(x_q) / 24).union(arb(1))
                sf_q = (1 - H.arb_sq(x_q) / 6).union(arb(1))
                R_Dq = re_q * K.one_m_exp_over_w(acb(t4 * re_q)).real + er_q * (t2 * H.arb_sq(im_q) / 2) * H.arb_sq(sh_q)
                I_Dq = er_q * im_q * sf_q
                re_Hq = (Nq_c.r * R_Dq + Nq_c.i1 * I_Dq) / (t2 * H.arb_sq(R_Dq) + H.arb_sq(I_Dq))
                re_g1dq = d["g1_c"].r * dq_c.r - t2 * d["g1_c"].i1 * dq_c.i1
                dq2_hi = (H.arb_sq(dq_c.r) + t2 * H.arb_sq(dq_c.i1)).upper() * (tb ** 4)
                val = (rs_hi + re_g1dq + re_Hq + (B3_z2_t4_ub * pb_Sr_max * (tb ** 4) * dq2_hi).min(B3_z2_t4_ub * pb_diff_max * (tb ** 4))).upper()
                max_4a = max_4a.max(val)

    c_cos = ((1 - arb("0.52").cos()) / (arb("0.52") ** 2)).lower()
    a_4d = (min_gt_re * c_cos).lower()
    b_4d = max_gt_im_t.upper()
    c_4d = (min_gt_re * (pi + arb("0.01")) + max_gt_im_t * 2 * (t_max ** 3) + max_A_t2 * t_max / (arb("0.92") * 20) + max_H_qs + pb_abs_ub + 2 * pi * t_max * t_max + 4 * ex_ub).upper()
    assert b_4d / (2 * a_4d) < arb(20)
    val_4d = (-a_4d * 400 + b_4d * 20 + c_4d).upper()

    class _C1p:
        __slots__ = ("r", "i1", "p2")

        def __init__(self, r, i1, p2):
            self.r, self.i1, self.p2 = r, i1, p2

        def __sub__(self, o):
            return _C1p(self.r - o.r, self.i1 - o.i1, self.p2)

        def __mul__(self, o):
            return _C1p(self.r * o.r - self.p2 * self.i1 * o.i1, self.r * o.i1 + self.i1 * o.r, self.p2)

        def __truediv__(self, o):
            den = o.r * o.r + self.p2 * o.i1 * o.i1
            return _C1p((self.r * o.r + self.p2 * self.i1 * o.i1) / den, (self.i1 * o.r - self.r * o.i1) / den, self.p2)

    max_4b = arb("-1e9")
    for ja in range(10):
        aa, ab = (arb(2) / 3) * ja / 10, (arb(2) / 3) * (ja + 1) / 10
        al_iv = aa.union(ab)
        for jl in range(16):
            la, lb = arb("1.5") * jl / 16, arb("1.5") * (jl + 1) / 16
            l_iv = la.union(lb)
            if aa * la >= t_max:
                continue
            t_lo, t_hi = (aa * la).min(t_max), (ab * lb).min(t_max)
            t_iv = t_lo.union(t_hi)
            t2, l2 = H.arb_sq(t_iv), H.arb_sq(l_iv)
            d = eval_C1t_at_t(t_iv)
            A_cl = _C1p(d["A_c"].r, al_iv * d["A_c"].i1, l2)
            w_cl = _C1p(d["w_c"].r, al_iv * d["w_c"].i1, l2)
            z_cl = _C1p(d["z_c"].r, al_iv * d["z_c"].i1, l2)
            om_cl = _C1p(d["om_wqs_c"].r, al_iv * d["om_wqs_c"].i1, l2)
            rs_hi = (2 * pi * t_hi * t_hi + 4 * ex_ub).upper()
            for jf in range(3):
                fr = (arb(jf) / 3).union(arb(jf + 1) / 3)
                x1_t2 = arb("1.05") * fr * l_iv * t2
                x2 = l_iv * t2
                er_q = (-x1_t2 * t2).exp()
                sh_q = (1 - H.arb_sq(x2) / 24).union(arb(1))
                sf_q = (1 - H.arb_sq(x2) / 6).union(arb(1))
                om_q_r = x1_t2 * K.one_m_exp_over_w(acb(x1_t2 * t2)).real + er_q * (l2 * t2 / 2) * H.arb_sq(sh_q)
                dq_cl = z_cl - _C1p(om_q_r, er_q * sf_q, l2)
                rat_cl = w_cl * dq_cl / om_cl
                Nq_cl = A_cl * rat_cl * rat_cl
                re_c = H.arb_sq(al_iv) * (d["re_ea_t4"] + arb("1.05") * fr * l_iv)
                im_c = al_iv * d["im_ea_t3"] + 1
                er_wq = (-l2 * t2 * re_c).exp()
                x_wq = l_iv * t2 * im_c
                sh_wq = (1 - H.arb_sq(x_wq) / 24).union(arb(1))
                sf_wq = (1 - H.arb_sq(x_wq) / 6).union(arb(1))
                R_D = re_c * K.one_m_exp_over_w(acb(l2 * t2 * re_c)).real + er_wq * (H.arb_sq(im_c) * t2 / 2) * H.arb_sq(sh_wq)
                I_D = er_wq * im_c * sf_wq
                re_Hq = (Nq_cl.r * R_D + Nq_cl.i1 * I_D) / (l2 * H.arb_sq(R_D) + H.arb_sq(I_D))
                re_g1dq = d["g1_c"].r * dq_cl.r - l_iv * d["g1_t2"].imag * dq_cl.i1
                dq2_hi = (H.arb_sq(dq_cl.r) + l2 * H.arb_sq(dq_cl.i1)).upper() * (t_hi ** 4)
                max_4b = max_4b.max((rs_hi + re_g1dq + re_Hq + (B3_z2_t4_ub * pb_Sr_max * (t_hi ** 4) * dq2_hi).min(B3_z2_t4_ub * pb_diff_max * (t_hi ** 4))).upper())

    max_4c = arb("-1e9")
    s_grid = [arb(20) * k / 120 for k in range(121)]
    for js in range(len(s_grid) - 1):
        sa, sb = s_grid[js], s_grid[js + 1]
        s_iv_b = sa.union(sb)
        s2 = H.arb_sq(s_iv_b)
        al_hi = (arb(2) / 3) if sa == 0 else (arb(2) / 3).min(t_max / sa).min(arb("0.52") / (sa * sa))
        for ja in range(16):
            aa, ab = al_hi * ja / 16, al_hi * (ja + 1) / 16
            al_iv = aa.union(ab)
            a2 = H.arb_sq(al_iv)
            t_lo, t_hi = (aa * sa).min(t_max), (ab * sb).min(t_max)
            t_iv = t_lo.union(t_hi)
            t2 = H.arb_sq(t_iv)
            x2_iv = (aa * sa * sa).min(arb("0.52")).union((ab * sb * sb).min(arb("0.52")))
            d = eval_C1t_at_t(t_iv)
            A_ca = _C1p(d["A_c"].r, s_iv_b * d["A_c"].i1, a2)
            w_ca = _C1p(d["w_c"].r, s_iv_b * d["w_c"].i1, a2)
            om_ca = _C1p(d["om_wqs_c"].r, s_iv_b * d["om_wqs_c"].i1, a2)
            Aw_ca = A_ca * w_ca
            qs_ca = _C1p(1 - t2 * d["z_c"].r, -t2 * s_iv_b * d["z_c"].i1, a2)
            neg_Hqs_r = -(Aw_ca * qs_ca / om_ca).r
            rs_hi = (2 * pi * t_hi * t_hi + 4 * ex_ub).upper()
            for jf in range(3):
                fr = (arb(jf) / 3).union(arb(jf + 1) / 3)
                x1_iv = arb("1.05") * fr * t2 * x2_iv
                er_q = (-x1_iv).exp()
                sh_q = K.exact_sinc(x2_iv / 2)
                sf_q = K.exact_sinc(x2_iv)
                R_dq_const = d["z_c"].r - arb("1.05") * fr * x2_iv * K.one_m_exp_over_w(acb(x1_iv)).real
                R_dq = R_dq_const - er_q * (s2 / 2) * H.arb_sq(sh_q)
                I_dq = a2 * s_iv_b * d["z_c"].i1 - er_q * sf_q
                A_q = (d["gt_c"].r * er_q * H.arb_sq(sh_q) / 2).lower()
                B_q = (d["gt_c"].i1 * er_q * sf_q).upper()
                s_opt = (B_q / (2 * A_q)).max(sa).min(sb) if A_q > 0 else sb
                quad_s_ub = (-A_q * sa * sa + B_q * sa).upper().max((-A_q * sb * sb + B_q * sb).upper()).max((-A_q * s_opt * s_opt + B_q * s_opt).upper())
                re_gtdq = (d["gt_c"].r * R_dq_const - d["gt_c"].i1 * (a2 * s2 * d["z_c"].i1) + quad_s_ub).upper()
                q_ca = _C1p(er_q * x2_iv.cos(), -er_q * s2 * sf_q, a2)
                Awq_ca = Aw_ca * q_ca
                re_c = d["re_ea_t4"] * t2 + arb("1.05") * fr * x2_iv
                im_c = d["im_ea_t3"] * a2 * s_iv_b + 1
                er_wq = (-a2 * s2 * re_c).exp()
                x_wq = x2_iv * im_c
                sh_wq = (1 - H.arb_sq(x_wq) / 24).union(arb(1))
                sf_wq = (1 - H.arb_sq(x_wq) / 6).union(arb(1))
                R_D = re_c * K.one_m_exp_over_w(acb(a2 * s2 * re_c)).real + er_wq * (s2 * H.arb_sq(im_c) / 2) * H.arb_sq(sh_wq)
                I_D = er_wq * im_c * sf_wq
                re_Hq_part = a2 * (Awq_ca.r * R_D + Awq_ca.i1 * I_D) / (a2 * H.arb_sq(R_D) + H.arb_sq(I_D))
                dq2_hi = ((x2_iv.upper() * x2_iv.upper()) * (a2 * H.arb_sq(R_dq) + H.arb_sq(I_dq)).upper()).min(arb(4))
                max_4c = max_4c.max((rs_hi + re_gtdq + re_Hq_part + neg_Hqs_r + (B3_z2_t4_ub * pb_Sr_max * (t_hi ** 4) * dq2_hi).min(B3_z2_t4_ub * pb_diff_max * (t_hi ** 4))).upper())
    assert max_4a < 0 and max_4b < 0 and max_4c < 0 and val_4d < 0, (max_4a, max_4b, max_4c, val_4d)

    # Region E-III (ALL f >= 1.85, |y| <= 0.015*t^2, ALL phases, ALL constants derived in Arb):
    # Note for f >= 1.85 and |y| <= 0.015*t^2, phi_q >= (phi_s_lo - 0.015)*t^2 => x1 >= alpha_min_t2 * t^2:
    phi_near_lo_t2 = (phi_s_lo - arb("0.015")).lower()
    sin_near_lo_t2 = (phi_near_lo_t2 * K.exact_sinc(phi_near_hi_t2 * t_max * t_max)).lower()
    rs_t2_lo = (2 * pi / (1 + (t_max ** 4) / 4)).lower()
    alpha_min_t2 = (2 * arb("1.85") * rs_t2_lo * sin_near_lo_t2 * sin_near_lo_t2).lower()
    assert alpha_min_t2 > arb("5.0")
    om_e030 = (1 - (-arb("0.30")).exp()).lower()
    om_e008 = (1 - (-arb("0.08")).exp()).lower()
    # Linear A-shift perturbation on f >= 1.85 is absorbed by -(f - 1)*(eff_lin_lo)*r_* + D_lin*D*r_* <= D_lin_abs*D_asym*rs_hi:
    lin_shift_E3 = (D_lin_abs_ub * D_asym * (2 * pi * t_max * t_max + 4 * ex_ub)).upper()
    sq_c = (max_gt_im_t * max_gt_im_t / (2 * min_gt_re) + max_gt_im_t * 2 * (t_max ** 3)).upper()
    A_hi_c = (max_Aw_r + t_max * max_Aw_i1 / 2).upper()
    ub_1a = (-min_gt_re * (om_e030 - max_z_re * t_max * t_max) / (t_max * t_max) + sq_c + A_hi_c * t_max * t_max / om_e030 + max_neg_H_qs + pb_abs_ub + 2 * pi * t_max * t_max + lin_shift_E3).upper()
    ub_1b_mid = (-min_gt_re * (om_e008 - max_z_re * t_max * t_max) / (t_max * t_max) + sq_c + A_hi_c * t_max * t_max / om_e008 + max_neg_H_qs + pb_abs_ub + 2 * pi * t_max * t_max + lin_shift_E3).upper()
    alpha_lo = (om_e008 / arb("0.08") * alpha_min_t2).lower()
    rq_lo = (-arb("0.08")).exp().lower()
    C_fix = (min_gt_re * (max_z_re - alpha_lo) + max_gt_im_t * 2 * (t_max ** 3) + max_neg_H_qs + pb_abs_ub + 2 * pi * t_max * t_max + lin_shift_E3).upper()
    assert (-min_gt_re * rq_lo * arb(8) + max_gt_im_t * arb(2).sqrt()) < 0
    max_E3 = ub_1a.max(ub_1b_mid).max(((-min_gt_re * rq_lo * arb(8) + max_gt_im_t * arb(2).sqrt()) * arb(8) + A_hi_c / (alpha_lo + rq_lo * 64) + C_fix).upper())
    for k in range(200):
        ua, ub = arb(64) * k / 200, arb(64) * (k + 1) / 200
        max_E3 = max_E3.max((C_fix - min_gt_re * rq_lo * ua + max_gt_im_t * (2 * ub).sqrt() + A_hi_c / (alpha_lo + rq_lo * ua)).upper())
    assert max_E3.is_finite() and max_E3 < 0, max_E3

    # (a) Strip |y| in [1e-4*t^4, 0.015*t^2] for ALL f >= 0.05 (covers BOTH Region E-IIIb and Region E-IV!):
    # Bromwich quad penalty >= cq_t8_lo * 0.05 * rs_t2_lo * (1e-4 * sinc(1e-4*t_max^4))^2 / D_u2_max > 2*max_C0 + 100:
    sin_y4_lo = (arb("1e-4") * K.exact_sinc(arb("1e-4") * (t_max ** 4))).lower()
    assert (cq_t8_lo * arb("0.05") * rs_t2_lo * sin_y4_lo * sin_y4_lo / D_u2_max).lower() > (2 * max_C0 + arb("100"))
    # Verify |theta_* - theta_0| / t^4 <= om_th_per_t2_ub * D_u_max << 1e-8 (so |y_eff| <= 1.0001e-4 * t^4 whenever |y| <= 1e-4 * t^4):
    assert (om_th_per_t2_ub * D_u_max) < arb("1e-8")
    eta_t2_iv = (-arb("1.0001e-4")).union(arb("1.0001e-4"))

    # Region E-IIIb (f in [0.05, 0.95] U [1.05, 1.85], |y| <= 1e-4*t^4):
    t_mid = arb("0.015")
    t_mid2 = t_mid * t_mid
    # Exact Arb enclosure of unit phase x2_unit := x2 / f on t in [0, t_mid], |y_eff| <= 1.0001e-4*t^4:
    phi_3b_iv = arb("0.5") + (-t_mid2 * t_mid2 / 24).union(arb(0)) + eta_t2_iv * t_mid2
    sin_3b_iv = phi_3b_iv * K.exact_sinc(phi_3b_iv * t_mid2)
    cos_3b_iv = (phi_3b_iv * t_mid2).cos()
    rs_3b_t2 = (2 * pi + 2 * eps_as * t_mid2) / (1 + arb(0).union(t_mid2 * t_mid2 / 4))
    x2_unit_3b = 2 * (1 + arb(0).union(t_mid2 * t_mid2 / 4)) * rs_3b_t2 * sin_3b_iv * cos_3b_iv
    # Distance of f*x2_unit_3b from 2*pi*Z on [0.05, 0.95] U [1.05, 1.85]:
    dist_3b_lo = (
        (arb("0.05") * x2_unit_3b.lower())
        .min(2 * pi - arb("0.95") * x2_unit_3b.upper())
        .min(arb("1.05") * x2_unit_3b.lower() - 2 * pi)
        .min(4 * pi - arb("1.85") * x2_unit_3b.upper())
    ).lower()
    assert dist_3b_lo > arb("0.25")
    x1_3b_hi = (2 * (1 + t_mid2 * t_mid2 / 4) * arb("1.85") * rs_3b_t2.upper() * (sin_3b_iv.upper() ** 2) * t_mid2).upper()
    om_cos_lo = (1 - dist_3b_lo.cos()).lower()
    # |1 - w*q| >= exp(-x1 - re_ea) * sin(dist_3b_lo - max_im_ea * t_mid^3):
    om_wq_3b_lo = ((-x1_3b_hi - max_re_ea * (t_mid ** 4)).exp() * (dist_3b_lo - max_im_ea * (t_mid ** 3)).sin()).lower()
    assert om_wq_3b_lo > arb("0.20")
    lin_shift_3b = (arb("1.85") * D_lin_abs_ub * D_asym * (2 * pi * t_max * t_max + 4 * ex_ub)).upper()
    ub_3b_small = (-min_gt_re * (om_cos_lo - max_z_re * t_mid2) / t_mid2 + sq_c + (max_Aw_r + t_mid * max_Aw_i1) * t_mid2 / om_wq_3b_lo + max_neg_H_qs + pb_abs_ub + 2 * pi * t_mid2 + lin_shift_3b).upper()
    assert ub_3b_small < arb("-20.0")
    max_E3b = ub_3b_small
    f_segs = [(arb("0.05"), arb("0.95"), 90), (arb("1.05"), arb("1.85"), 80)]
    for kt in range(60):
        ta = t_mid + (t_max - t_mid) * kt / 60
        tb = t_mid + (t_max - t_mid) * (kt + 1) / 60
        d = eval_C1t_at_t(ta.union(tb))
        t_iv, t2, den_u = d["t_iv"], d["t2"], d["den_u"]
        rs_t2 = (2 * pi + 2 * eps_as * t2) / den_u
        rs_iv = rs_t2 * t2
        z = acb(d["z_c"].r, t_iv * d["z_c"].i1) * t2
        qs = acb(1) - z
        w = acb(d["w_c"].r, t_iv * d["w_c"].i1)
        A = acb(d["A_c"].r, t_iv * d["A_c"].i1) * t2
        gt = acb(d["gt_c"].r, t_iv * d["gt_c"].i1) / t2
        H_qs = acb(d["A_c"].r, t_iv * d["A_c"].i1) * w * qs / acb(d["om_wqs_c"].r, t_iv * d["om_wqs_c"].i1)
        at_over_t2 = ((tb * tb / 2).atan() / (tb * tb)).union((ta * ta / 2).atan() / (ta * ta))
        phi_e = at_over_t2 + eta_t2_iv * t2
        sin_over_t2 = phi_e * K.exact_sinc(phi_e * t2)
        cos_phi = (phi_e * t2).cos()
        x1_f = 2 * den_u * rs_t2 * H.arb_sq(sin_over_t2) * t2
        x2_f = 2 * den_u * rs_t2 * sin_over_t2 * cos_phi
        for f0, f1, nf in f_segs:
            fstk = [(f0 + (f1 - f0) * kf / nf, f0 + (f1 - f0) * (kf + 1) / nf, 0) for kf in range(nf)]
            while fstk:
                fa, fb, dep = fstk.pop()
                f_iv = fa.union(fb)
                q = acb(-f_iv * x1_f, -f_iv * x2_f).exp()
                D0 = gt * (q - qs) + A * w * q / (acb(1) - w * q) - H_qs
                val = (-(f_iv - 1) * rs_iv + fb * D_lin_abs_ub * D_asym * rs_iv.upper() + D0.real + pb_abs_ub).upper()
                if val < arb("-0.5") or dep >= 8:
                    max_E3b = max_E3b.max(val)
                else:
                    fm = (fa + fb) / 2
                    fstk.append((fa, fm, dep + 1))
                    fstk.append((fm, fb, dep + 1))
    assert max_E3b.is_finite() and max_E3b < arb("-0.1"), max_E3b

    # Region E-IV (|f - 1| <= 0.05, |y| <= 1e-4*t^4):
    # (b) |x| in [1.8*t, 0.05], ALL constants derived in Arb:
    t_iv_all = arb(0).union(t_max)
    t2_all = H.arb_sq(t_iv_all)
    t4_all = H.arb_sq(t2_all)
    phi_e_all = arb("0.5") + (-t4_all / 24).union(arb(0)) + eta_t2_iv * t2_all
    base_dphi_t2_all = (4 * pi + 4 * eps_as * t2_all) * ((-t2_all / 24).union(arb(0)) + eta_t2_iv) + 2 * eps_as_t2 + (4 * pi + 4 * eps_as * t2_all) * phi_e_all * (-2 * H.arb_sq(phi_e_all) * t2_all / 3).union(arb(0))
    # |x2 - 2*pi| = |2*pi*x + f * base_dphi_t2 * t^2| >= (2*pi*1.8 - 1.05*|base_dphi_t2|*t_max)*t =: dphi_4b_t_lo * t,
    # and |x2 - 2*pi| <= 2*pi*0.05 + 1.05*|base_dphi_t2|*t_max^2 =: dphi_4b_hi:
    dphi_4b_t_lo = (2 * pi * arb("1.8") - arb("1.05") * abs(base_dphi_t2_all).upper() * t_max).lower()
    dphi_4b_hi = (2 * pi * arb("0.05") + arb("1.05") * abs(base_dphi_t2_all).upper() * t_max * t_max).upper()
    assert dphi_4b_t_lo > arb("10.5") and dphi_4b_hi < arb("0.35")
    c_cos_4b = ((1 - dphi_4b_hi.cos()) / (dphi_4b_hi * dphi_4b_hi)).lower()
    x1_4b_hi = (2 * (1 + (t_max ** 4) / 4) * arb("1.05") * (2 * pi + 4 * ex_ub / (t_max * t_max)) * (phi_e_all.upper() ** 2) * t_max * t_max).upper()
    # |1 - w*q| / t >= exp(-x1 - re_ea) * (dphi_4b_t_lo - max_im_ea*t_max^2) * sinc(dphi_4b_hi + max_im_ea*t_max^3):
    om_wq_4b_t_lo = ((-x1_4b_hi - max_re_ea * (t_max ** 4)).exp() * (dphi_4b_t_lo - max_im_ea * t_max * t_max) * K.exact_sinc(dphi_4b_hi + max_im_ea * (t_max ** 3))).lower()
    assert om_wq_4b_t_lo > arb("5.0")
    lin_shift_E4 = (arb("1.05") * D_lin_abs_ub * D_asym * (2 * pi * t_max * t_max + 4 * ex_ub)).upper()
    ub_4i = (-min_gt_re * (c_cos_4b * (dphi_4b_t_lo ** 2) - max_z_re) + sq_c + A_hi_c * t_max / om_wq_4b_t_lo + max_neg_H_qs + pb_abs_ub + arb("0.05") * (2 * pi * t_max * t_max + 4 * ex_ub) + lin_shift_E4).upper()
    assert ub_4i < arb("-20.0")
    # (c) |x| in [0.15*t^2, 1.5*t^2]:
    max_e4_a = arb("-1e9")
    for kt in range(10):
        ta, tb = t_max * kt / 10, t_max * (kt + 1) / 10
        d = eval_C1t_at_t(ta.union(tb))
        t_iv, t2, t4, den_u = d["t_iv"], d["t2"], d["t4"], d["den_u"]
        at_rem = (-t4 / 24).union(arb(0))
        phi_e = arb("0.5") + at_rem + eta_t2_iv * t2
        s_fac = phi_e * (1 - H.arb_sq(phi_e) * t4 / 6).union(arb(1))
        rs_t2 = (2 * pi + 2 * eps_as * t2) / den_u
        base_dphi_t2 = (4 * pi + 4 * eps_as * t2) * ((-t2 / 24).union(arb(0)) + eta_t2_iv) + 2 * eps_as_t2 + (4 * pi + 4 * eps_as * t2) * phi_e * (-2 * H.arb_sq(phi_e) * t2 / 3).union(arb(0))
        g1_t2 = acb(d["g1_c"].r, t_iv * d["g1_c"].i1)
        A_t2 = acb(d["A_c"].r, t_iv * d["A_c"].i1)
        w_t0 = acb(d["w_c"].r, t_iv * d["w_c"].i1)
        om_wqs_t2 = acb(d["om_wqs_c"].r, t_iv * d["om_wqs_c"].i1)
        z_t2 = acb(d["z_c"].r, t_iv * d["z_c"].i1)
        for sgn in (-1, 1):
            for ks in range(18):
                sig_iv = (sgn * (arb("0.15") + arb("1.35") * ks / 18)).union(sgn * (arb("0.15") + arb("1.35") * (ks + 1) / 18))
                f_iv = 1 + sig_iv * t2
                a1_iv = 2 * den_u * f_iv * rs_t2 * H.arb_sq(s_fac)
                dphi_t2 = 2 * pi * sig_iv + f_iv * base_dphi_t2
                W_q = acb(a1_iv, dphi_t2)
                dq_t2 = z_t2 - W_q * K.one_m_exp_over_w(W_q * t2)
                W_wq = acb(a1_iv + d["re_ea_t4"] * t2, dphi_t2 + d["im_ea_t3"] * t_iv)
                om_wq_t2 = W_wq * K.one_m_exp_over_w(W_wq * t2)
                D0 = g1_t2 * dq_t2 + A_t2 * ((w_t0 * dq_t2 / om_wqs_t2) ** 2) / om_wq_t2
                max_e4_a = max_e4_a.max((-sig_iv * t2 * (rs_t2 * t2) + lin_shift_E4 + D0.real + pb_quad_ub * (abs(dq_t2).upper() ** 2) * (tb ** 4)).upper())
    assert max_e4_a.is_finite() and max_e4_a < arb("-0.3"), max_e4_a

    # (d) |x| in [1.5*t^2, min(0.05, 1.8*t)]:
    max_e4_b = arb("-1e9")
    s_g = [arb("1.8") * k / 24 for k in range(25)]
    for sgn in (-1, 1):
        for js in range(24):
            sa_s, sb_s = s_g[js], s_g[js + 1]
            s2 = H.arb_sq((sgn * sa_s).union(sgn * sb_s))
            s_abs = sa_s.union(sb_s)
            al_hi = (arb(2) / 3) if sa_s == 0 else (arb(2) / 3).min(t_max / sa_s).min(arb("0.05") / (sa_s * sa_s))
            for ja in range(10):
                aa, ab = al_hi * ja / 10, al_hi * (ja + 1) / 10
                al_iv = aa.union(ab)
                a2 = H.arb_sq(al_iv)
                t_lo, t_hi = (aa * sa_s).min(t_max), (ab * sb_s).min(t_max)
                t_iv = t_lo.union(t_hi)
                d = eval_C1t_at_t(t_iv)
                t2, t4, den_u = d["t2"], d["t4"], d["den_u"]
                x_iv = (sgn * al_iv * s2).lower().max(-arb("0.05")).union((sgn * al_iv * s2).upper().min(arb("0.05")))
                f_iv = 1 + x_iv
                phi_e = arb("0.5") + (-t4 / 24).union(arb(0)) + eta_t2_iv * t2
                s_fac = phi_e * (1 - H.arb_sq(phi_e) * t4 / 6).union(arb(1))
                rs_t2 = (2 * pi + 2 * eps_as * t2) / den_u
                a1_iv = 2 * den_u * f_iv * rs_t2 * H.arb_sq(s_fac)
                base_dphi_t2 = (4 * pi + 4 * eps_as * t2) * ((-t2 / 24).union(arb(0)) + eta_t2_iv) + 2 * eps_as_t2 + (4 * pi + 4 * eps_as * t2) * phi_e * (-2 * H.arb_sq(phi_e) * t2 / 3).union(arb(0))
                phi_c = 2 * pi * sgn + al_iv * f_iv * base_dphi_t2
                dphi_iv = (al_iv * s2 * phi_c).lower().max(-arb("0.35")).union((al_iv * s2 * phi_c).upper().min(arb("0.35")))
                er_q = (-a1_iv * t2).exp()
                sh_q = K.exact_sinc(abs(dphi_iv) / 2)
                sf_q = K.exact_sinc(abs(dphi_iv))
                R_dq = d["z_c"].r - a1_iv * K.one_m_exp_over_w(acb(a1_iv * t2)).real - er_q * (s2 * H.arb_sq(phi_c) / 2) * H.arb_sq(sh_q)
                I_dq = a2 * s_abs * d["z_c"].i1 - er_q * phi_c * sf_q
                re_gtdq = d["gt_c"].r * R_dq - (s_abs * d["gt_c"].i1) * I_dq
                re_c = a1_iv + d["re_ea_t4"] * t2
                im_c = phi_c + d["im_ea_t3"] * a2 * s_abs
                er_wq = (-t2 * re_c).exp()
                x_wq = al_iv * s2 * im_c
                sh_wq = K.exact_sinc(abs(x_wq) / 2)
                sf_wq = K.exact_sinc(abs(x_wq))
                R_D = re_c * K.one_m_exp_over_w(acb(t2 * re_c)).real + er_wq * (s2 * H.arb_sq(im_c) / 2) * H.arb_sq(sh_wq)
                I_D = er_wq * im_c * sf_wq
                A_ca = _C1p(d["A_c"].r, s_abs * d["A_c"].i1, a2)
                w_ca = _C1p(d["w_c"].r, s_abs * d["w_c"].i1, a2)
                om_ca = _C1p(d["om_wqs_c"].r, s_abs * d["om_wqs_c"].i1, a2)
                qs_ca = _C1p(1 - t2 * d["z_c"].r, -t2 * s_abs * d["z_c"].i1, a2)
                Aw_ca = A_ca * w_ca
                neg_Hqs_r = -(Aw_ca * qs_ca / om_ca).r
                Awq_ca = Aw_ca * _C1p(er_q * dphi_iv.cos(), -er_q * s2 * phi_c * sf_q, a2)
                re_Hq = a2 * (Awq_ca.r * R_D + Awq_ca.i1 * I_D) / (a2 * H.arb_sq(R_D) + H.arb_sq(I_D))
                dq2_hi = ((abs(dphi_iv).upper() + (a1_iv * t2).upper() + arb("3.2") * t2.upper()) ** 2).min(arb(4))
                pb_loc = (pb_quad_ub * dq2_hi).min(pb_abs_ub) * ((t_hi / t_max) ** 4)
                max_e4_b = max_e4_b.max((-x_iv * (rs_t2 * t2) + lin_shift_E4 + re_gtdq + re_Hq + neg_Hqs_r + pb_loc).upper())
    assert max_e4_b.is_finite() and max_e4_b < arb("-0.5"), max_e4_b

    # (e) Saddle core |sig| <= 0.15, |y| <= 1e-4*t^4: exact Arb 2D Hessian (h_{sig,sig}, b_y, M_{yy}, B_{sig,y})
    #     and exact Schur-complement bound D_e(u) <= C_sad on ALL u in [180, u_cut(Delta)]!
    min_hss = arb("1e9")
    b_y_t2 = arb(0)
    M_yy_t8 = arb(0)
    B_sy_t4 = arb(0)
    pb1_core = (2 * (t_max ** 6) * sum(abs(pv).upper() * (ri + 2) for ri, pv in enumerate(pr_iv)) * B3_z2_t4_ub).upper()
    pb2_core = (2 * (t_max ** 8) * sum(abs(pv).upper() * ((ri + 2) ** 2) for ri, pv in enumerate(pr_iv)) * B3_z2_t4_ub).upper()
    assert pb1_core < arb("0.05") and pb2_core < arb("0.05")
    for kt in range(10):
        ta, tb = t_max * kt / 10, t_max * (kt + 1) / 10
        d = eval_C1t_at_t(ta.union(tb))
        t_iv, t2, t4, den_u = d["t_iv"], d["t2"], d["t4"], d["den_u"]
        rs_t2 = (2 * pi + 2 * eps_as * t2) / den_u
        # Exact b_y_t2 = t^2 * |Re(t1 * dlogq/dy|_{1, theta_0})| at saddle (D1(q_*) = g1*q_* = t1 identically!):
        by_loc = abs(-2 * rs_t2 * (g1 * th_iv - 2 * t2) + 2 * (1 - t4 / 4) * rs_t2 * (g1 * th_iv / 2)).upper()
        b_y_t2 = b_y_t2.max(by_loc)
        phi_e = arb("0.5") + (-t4 / 24).union(arb(0)) + eta_t2_iv * t2
        s_fac = phi_e * (1 - H.arb_sq(phi_e) * t4 / 6).union(arb(1))
        base_dphi_t2 = (4 * pi + 4 * eps_as * t2) * ((-t2 / 24).union(arb(0)) + eta_t2_iv) + 2 * eps_as_t2 + (4 * pi + 4 * eps_as * t2) * phi_e * (-2 * H.arb_sq(phi_e) * t2 / 3).union(arb(0))
        F_eff = acb(2 * den_u * rs_t2 * H.arb_sq(s_fac) * t2, 2 * den_u * rs_t2 * s_fac * (phi_e * t2).cos())
        F_eff2 = F_eff * F_eff
        e_m2ith = -acb(0, -2 * phi_e * t2).exp()
        g1_t2 = acb(d["g1_c"].r, t_iv * d["g1_c"].i1)
        A_t2 = acb(d["A_c"].r, t_iv * d["A_c"].i1)
        w_t0 = acb(d["w_c"].r, t_iv * d["w_c"].i1)
        om_wqs_t2 = acb(d["om_wqs_c"].r, t_iv * d["om_wqs_c"].i1)
        for ks in range(6):
            s_loc = (-arb("0.15") + arb("0.30") * ks / 6).union(-arb("0.15") + arb("0.30") * (ks + 1) / 6)
            f_iv = 1 + s_loc * t2
            a1_iv = 2 * den_u * f_iv * rs_t2 * H.arb_sq(s_fac)
            dphi_t2 = 2 * pi * s_loc + f_iv * base_dphi_t2
            W_q = acb(a1_iv, dphi_t2)
            q = (-W_q * t2).exp()
            wq = w_t0 * q
            W_wq = acb(W_q.real + d["re_ea_t4"] * t2, W_q.imag + d["im_ea_t3"] * t_iv)
            om_wq_t2 = W_wq * K.one_m_exp_over_w(W_wq * t2)
            t2_D1 = g1_t2 * q + A_t2 * wq * (1 / (om_wq_t2 ** 2) - 1 / (om_wqs_t2 ** 2))
            t4_D2 = t2 * g1_t2 * q + A_t2 * wq * (t2 / (om_wq_t2 ** 2) - t2 / (om_wqs_t2 ** 2) + 2 * wq / (om_wq_t2 ** 3))
            min_hss = min_hss.min((-(F_eff2 * t4_D2).real - pb2_core * (abs(F_eff).upper() ** 2)).lower())
            dlogq_dy_t2 = acb(0, 2) * den_u * f_iv * rs_t2 * e_m2ith
            d2logq_dy2_t2 = 4 * den_u * f_iv * rs_t2 * e_m2ith
            M_yy_loc = (
                abs((t4_D2 * dlogq_dy_t2 * dlogq_dy_t2 + t4 * t2_D1 * d2logq_dy2_t2).real).upper()
                + pb2_core * (abs(dlogq_dy_t2).upper() ** 2)
                + (t_max ** 4) * pb1_core * abs(d2logq_dy2_t2).upper()
            ).upper()
            B_sy_loc = (
                abs((t4_D2 * (-F_eff) * dlogq_dy_t2 + t2 * t2_D1 * (dlogq_dy_t2 / f_iv)).real).upper()
                + pb2_core * abs(F_eff).upper() * abs(dlogq_dy_t2).upper()
                + (t_max ** 2) * pb1_core * abs(dlogq_dy_t2 / f_iv).upper()
            ).upper()
            M_yy_t8 = M_yy_t8.max(M_yy_loc)
            B_sy_t4 = B_sy_t4.max(B_sy_loc)
    assert min_hss.is_finite() and min_hss > arb("20.0"), min_hss
    assert b_y_t2.is_finite() and M_yy_t8.is_finite() and B_sy_t4.is_finite()
    # Exact 2D Schur-complement bound on D_e(u) <= C_sad for ALL u in [180, u_cut(Delta)]:
    sinc2_core = (K.exact_sinc(arb("1e-4") * (t_max ** 4)) ** 2).lower()
    K_y_t6 = (cq_t8_lo * (1 - arb("0.15") * t_max * t_max) * rs_t2_lo * sinc2_core - M_yy_t8 * D_u_max / 2).lower()
    assert K_y_t6 > arb("20.0"), K_y_t6
    K_sig = (min_hss / 2 - (B_sy_t4 * B_sy_t4 * D_u_max) / (2 * K_y_t6)).lower()
    assert K_sig > arb("10.0"), K_sig
    b_eff_t2 = (b_y_t2 + M_yy_t8 * om_th_per_t2_ub * D_u2_max).upper()
    L_sig_t2 = (D_lin_abs_ub * (2 * pi + 4 * ex_ub / (t_max * t_max)) * (t_max ** 6) + B_sy_t4 * om_th_per_t2_ub).upper()
    C_sad = (
        D_lin_abs_ub * arb("1.05") * (2 * pi * t_max * t_max + 4 * ex_ub)
        + b_y_t2 * om_th_per_t2_ub
        + (M_yy_t8 * om_th_per_t2_ub * om_th_per_t2_ub * D_u2_max) / 2
        + (b_eff_t2 * b_eff_t2 * t_max * t_max) / (2 * K_y_t6)
        + (L_sig_t2 * L_sig_t2 * D_u2_max) / (4 * K_sig)
    ).upper()
    De_tail_180_int = (arb("16.0") * C_sad / (2 * pi) * (-2 * pi * u_min).exp()).upper()
    assert De_tail_180_int.is_finite() and De_tail_180_int < arb("1e-200")
    return {
        "max_C0_180": max_C0,
        "min_re_ea": min_re_ea,
        "tail_u10_per_D2": tail_u10_per_D2,
        "tail_ultra_per_D2": tail_ultra_per_D2,
        "De_tail_180_int": De_tail_180_int,
        "min_hss": min_hss,
        "max_E3": max_E3,
        "max_E3b": max_E3b,
        "max_e4_a": max_e4_a,
        "max_e4_b": max_e4_b,
        "max_4c": max_4c,
    }


def cert_p4_edge_tail_u100(D_asym):
    """Certify P_4 edge tail u_0 >= 100 on ALL Delta in (0, D_asym] (t = 1/sqrt(u_0) in [0, 0.1])."""
    t0 = time.time()
    et = _cert_p4_edge_tail_u100_impl(D_asym, arb("500"))
    print(
        f"  P_4[100,inf)@1e-40: PASS in {time.time()-t0:.2f}s | max_C0={float(et['max_C0_180']):.1f}, "
        f"De_int={float(et['De_tail_180_int']):.3e}, ultra={float(et['tail_ultra_per_D2']):.3e}, "
        f"hss={float(et['min_hss']):.2f}, E3={float(et['max_E3']):.3f}, 4c={float(et['max_4c']):.3f}",
        flush=True,
    )
    return et

def check_3_edge():
    t0 = time.time()
    if os.environ.get("CERT_EDGE_EXACT", "0") == "1":
        from verify_spinning_integer_p4_edge_full import edge_bounds
        total = edge_bounds(int(os.environ.get("CERT_PROCS", "4")))
        De_tot = (arb(total.numerator) / total.denominator).upper()
        print(f"[Check 3: P_4 Edge [0, inf)] PASS in {time.time()-t0:.2f}s | "
              f"De_tot={float(De_tot):.5f} (exact rational; no Delta tiers)", flush=True)
        return De_tot
    pi = K.consts()[0]
    u_0_4 = [arb(k) * arb("0.02") for k in range(20)] + [arb("0.40") + arb(k) * arb("0.05") for k in range(1, 53)] + [arb("3.0") + arb(k) * arb("0.1") for k in range(1, 11)]
    u_4_6 = [arb("4.0") + arb(k) * arb("0.1") for k in range(21)]
    u_6_10 = [arb("6.0") + arb(k) * arb("0.2") for k in range(21)]

    if os.environ.get("CERT_EDGE_FINITE_EXACT", "0") == "1":
        # Exact finite-edge alternative. Keep the native noncompact
        # tiers below, including their live norm/tail transfer.
        from verify_spinning_integer_edge_coefficients import edge_coefficient_bounds
        from verify_spinning_integer_edge_local import local_edge_bounds
        from verify_spinning_integer_p4_edge_outer import outer_edge_bounds
        edge_coefficient_bounds()
        loc, _ = local_edge_bounds()
        out = outer_edge_bounds(int(os.environ.get("CERT_PROCS", "4")))
        total = loc + out
        De1 = (arb(total.numerator) / total.denominator).upper()
        print(f"  P_4[0,4]@5e-5: PASS exact local + outer radial residual | De={float(De1):.5f}", flush=True)
    else:
        De1, C0_1, ea1 = cert_edge_fin_range(u_0_4, arb("5.0e-5"), "P_4[0,4]@5e-5")
    De2, C0_2, ea2 = cert_edge_fin_range(u_4_6, arb("5.0e-6"), "P_4[4,6]@5e-6")
    De3, C0_3, ea3 = cert_edge_fin_range(u_6_10, arb("1.0e-7"), "P_4[6,10]@1e-7")
    De4, C0_4, ea4 = cert_edge_asym_range(10.0, 25.0, arb("1.0e-20"), 20, "P_4[10,25]@1e-20")
    De5, C0_5, ea5 = cert_edge_asym_range(25.0, 100.0, arb("1.0e-40"), 40, "P_4[25,100]@1e-40")
    et = cert_p4_edge_tail_u100(arb("1.0e-40"))

    # Live max_C0 over each tail [u_k, inf) using exact density (2/pi)*ds/du <= 16*exp(-2*pi*u)
    # and |E_eff(u, Delta)| <= Delta*(2*W_l1 + r_*) <= Delta*(2*C0*u + 2*pi/u) <= Delta*(2*C0 + 1)*u for u >= 4:
    C0_inf = et["max_C0_180"]
    C0_ge25 = C0_5.max(C0_inf)
    C0_ge10 = C0_4.max(C0_ge25)
    C0_ge6 = C0_3.max(C0_ge10)
    C0_ge4 = C0_2.max(C0_ge6)

    def tail_per_D2(u_cut, C0_t, D_lo):
        # int_{u_cut}^inf 16*(2*C0_t + 1)*u*exp(-2*pi*u) du = 16*(2*C0_t + 1)*(u_cut/(2*pi) + 1/(4*pi^2))*exp(-2*pi*u_cut)
        return (arb("16.0") * (2 * C0_t + 1) * (u_cut / (2 * pi) + 1 / (4 * pi * pi)) * (-2 * pi * u_cut).exp() / D_lo).upper()

    t_ge4 = tail_per_D2(arb("4.0"), C0_ge4, arb("5.0e-6"))
    t_ge6 = tail_per_D2(arb("6.0"), C0_ge6, arb("1.0e-7"))
    t_ge10 = tail_per_D2(arb("10.0"), C0_ge10, arb("1.0e-20"))
    t_ge25 = tail_per_D2(arb("25.0"), C0_ge25, arb("1.0e-40"))

    De_ranges = [
        (De1 + t_ge4).upper(),                                                 # Delta in [5e-6, 5e-5]
        (De1 + De2 + t_ge6).upper(),                                           # Delta in [1e-7, 5e-6]
        (De1 + De2 + De3 + t_ge10).upper(),                                    # Delta in [1e-20, 1e-7]
        (De1 + De2 + De3 + De4 + t_ge25).upper(),                              # Delta in [1e-40, 1e-20]
        (De1 + De2 + De3 + De4 + De5 + et["De_tail_180_int"] + et["tail_ultra_per_D2"]).upper(),  # Delta in (0, 1e-40]
    ]
    De_tot = arb(0)
    for d in De_ranges:
        assert d.is_finite()
        De_tot = De_tot.max(d)
    print(
        f"[Check 3: P_4 Edge [0, inf)] PASS in {time.time()-t0:.2f}s | "
        f"De_tot={float(De_tot):.5f} (tails: u>=4:{float(t_ge4):.3e}, u>=6:{float(t_ge6):.3e}, u>=10:{float(t_ge10):.3e}, u>=25:{float(t_ge25):.3e})",
        flush=True,
    )
    return De_tot


def main():
    t_all = time.time()
    print("Starting Part K small-Delta (0, 5.0e-5] 1-core certification for compact 4-term symbol P_4...", flush=True)
    c_quad_lo = check_1_sympy_and_collar()
    Ds_tot = check_2_slit()
    De_tot = check_3_edge()
    # Lean field k1_edge (SpinZEnclosures) uses D_e <= 3.73 on its own (k1_slit's D_s <= 10.94 is asserted in
    # verify_spinning_integer_finite_slit.py: 9.658 + 1.276 < 10.94, plus the 3e-15 tail of ..._slit_tail.py).
    # arb '<' is True only if the whole ball (its upper endpoint) is below the bound.
    assert De_tot < arb("3.73"), De_tot
    D_tot = (Ds_tot + De_tot).upper()
    c1_p4 = (c_quad_lo - D_tot).lower()
    assert D_tot.is_finite() and c1_p4.is_finite() and D_tot < arb("16.46") and c1_p4 > arb("40.0"), (D_tot, c1_p4)
    print(
        f"[Check 4: Combined P_4 (0, 5.0e-5]] PASS | "
        f"D_s={float(Ds_tot):.5f} + D_e={float(De_tot):.5f} => D_tot <= {float(D_tot):.5f} < c_quad={float(c_quad_lo):.4f} "
        f"=> 12 C1_new <= -{float(c1_p4):.4f}*D^2 < 0",
        flush=True,
    )
    print(f"ALL 4 SMALL-DELTA CHECKS PASSED in {time.time()-t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
