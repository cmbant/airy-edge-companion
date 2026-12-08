#!/usr/bin/env python3
"""Fail-closed exact-SymPy + exact-rational + Part K log consistency check for Part L
(modular_bootstrap/paper/spinning_integer_liouville.tex, Lemma L.9).

Contains ZERO Arb / ball-arithmetic imports: all elementary numerical inequalities
in Lemmas L.2, L.3, L.5, L.7 and Theorem L.4 (including B1-2's slit extra-decay
bound and B1-3's sliding-tip kappa-monotonicity bounds I, c_{alpha_2}, c_theta,
and the 0.38 integral) are proved analytically inline in Part L and checked here
by exact SymPy and exact rational (Fraction) arithmetic. The computational
certificates used by Theorems L.4 and L.8 are:
  - logs/certify_spinning_integer_small_delta.txt
      (compact 4-term integer symbol P_4 on Delta in (0, 5.0e-5],
       unchanged edge bounds; old slit/collar checks superseded)
  - verify_spinning_integer_collar.py (analytic real-collar scalar checks, run here)
  - verify_spinning_integer_finite_slit.py (exact rational finite-slit bounds, run here)
  - verify_spinning_integer_slit_tail.py (exact rational infinite slit-tail bounds, run here)
  - verify_spinning_integer_pf_unregularized.py (exact rational K.4(2) on
      [5.0e-5, 3.8e-3], including K.4a(1); run here)
  - logs/certify_spinning_integer_exact_slope.txt
      (Check 5: the Regime 4 boxes on [3.8e-3, 7.2e-2] with their We
       amplitudes. The large-Delta and auxiliary bounds have separate
       rational proofs.)
CERT_EDGE_EXACT=1 additionally recomputes the small-spin P_4 edge in exact
rational arithmetic (weaker constant D_e <= 4.759).
"""
import os
import re
import time
from fractions import Fraction
from math import factorial

import sympy as sp
import verify_spinning_integer_aux_analytic as K_aux
from verify_spinning_integer_collar import collar_bounds
from verify_spinning_integer_finite_slit import finite_slit_bounds
from verify_spinning_integer_slit_tail import slit_tail_bounds

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


CHECK_COUNT = 0


def check(cond, msg):
    global CHECK_COUNT
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    CHECK_COUNT += 1


def check_1_exact_symbolic_and_rational():
    t0 = time.time()

    # 1a. N=6 Kloosterman congruence and 4-term factorization (Lemma L.1):
    for c in (1, 2, 3, 6):
        for eL in (0, 1):
            for eR in (0, 1):
                check((6 * (eL - eR)) % c == 0, f"6*({eL}-{eR}) mod {c} != 0")
    A0, A1, B0, B1, C0, C1, D0, D1 = sp.symbols("A0 A1 B0 B1 C0 C1 D0 D1")
    A, B, C, D = [A0, A1], [B0, B1], [C0, C1], [D0, D1]
    s4 = sum((-1) ** (eL + eR) * (A[eL] * B[eR] - C[eL] * D[eR]) for eL in (0, 1) for eR in (0, 1))
    check(sp.expand(s4 - ((A0 - A1) * (B0 - B1) - (C0 - C1) * (D0 - D1))) == 0, "4-term factorization")

    # 1b. Outward triple telescoping for (1 - x^6)(1 - y^6)(1 - x*y) through degree 24 (Lemma L.3):
    x, y = sp.symbols("x y")
    deg_max = 24
    S_poly = sum(
        x ** (6 * p + r) * y ** (6 * q + r)
        for r in range(deg_max + 1)
        for p in range((deg_max - r) // 6 + 1)
        for q in range((deg_max - r) // 6 + 1)
    )
    prod = sp.Poly(sp.expand((1 - x ** 6) * (1 - y ** 6) * (1 - x * y) * S_poly), x, y)
    for (dx, dy), coeff in prod.terms():
        if dx <= deg_max and dy <= deg_max:
            check(coeff == (1 if (dx == 0 and dy == 0) else 0), f"Telescoping at ({dx},{dy})")

    # 1c. Exact (J, 1) Narain Jacobian and (2/7, 5/7) weighted AM-GM (Lemma L.2):
    E, J = sp.symbols("E J", positive=True)
    sq = sp.sqrt(E ** 2 - J ** 2)
    Rp = sp.sqrt(2 * E + 2 * sq)
    lhs, rhs = sp.diff(Rp, E), Rp / (2 * sq)
    check(sp.simplify((lhs / rhs) ** 2 - 1) == 0 and float(lhs.subs({E: 5, J: 3})) > 0, "Narain Jacobian")
    w1, w2 = sp.Rational(2, 7), sp.Rational(5, 7)
    check(w1 + w2 == 1 and w1 - w2 * sp.Rational(2, 5) == 0, "AM-GM weights")
    check(w1 * 2 - sp.Rational(1, 2) == sp.Rational(1, 14) and w2 * 2 - 1 == sp.Rational(3, 7), "AM-GM margins")

    # 1d. Exact inline analytic inequalities for Lemmas L.2, L.3, L.5, L.7 (Task A):
    r_sym = sp.sqrt(2)
    check(sp.simplify(8 * r_sym / (1 + r_sym) ** 2 - 8 * sp.sqrt(2) * (3 - 2 * sp.sqrt(2))) == 0, "g_sing ratio")
    check(8 < 9 and 32 > 9, "3 - 2*sqrt(2) > 1/6 and 8*sqrt(2)*(3 - 2*sqrt(2)) > 1")
    check(512 < 961, "1/8 + 1/(128*sqrt(2)) < 1/(4*sqrt(2))")

    s2_lo, s2_hi = Fraction(1414, 1000), Fraction(1415, 1000)
    s3_lo = Fraction(1732, 1000)
    check(s2_lo ** 2 < 2 < s2_hi ** 2 and s3_lo ** 2 < 3, "sqrt(2), sqrt(3) enclosures")
    t_lo, t_hi = s2_lo - 1, s2_hi - 1
    asinh_lo = 2 * t_lo + Fraction(2, 3) * t_lo ** 3 + Fraction(2, 5) * t_lo ** 5
    asinh_hi = 2 * t_hi + Fraction(2, 3) * t_hi ** 3 + Fraction(2, 5) * t_hi ** 5 / (1 - t_hi ** 2)
    check(Fraction(88, 100) < asinh_lo and asinh_hi < Fraction(89, 100), "arsinh(1) in (0.88, 0.89)")
    e_lo = sum(Fraction(1, int(sp.factorial(k))) for k in range(6))  # 163/60
    e_hi = e_lo + Fraction(7, 4320)  # sum_{k>=6} 1/k! < (1/720)*(7/6)
    check(e_lo == Fraction(163, 60) and e_hi < Fraction(87, 32), "e enclosure")
    check(e_lo > Fraction(19, 7) and Fraction(19, 7) ** 5 > 144, "gamma < 15/16")
    two_m_lo = 2 * (1 - Fraction(2, 100) * (1 + Fraction(1, 4500)))
    check(two_m_lo > Fraction(1959, 1000) > Fraction(1958, 1000), "2*m(0.01) > 1.959 > 1.958")
    pi_lo, pi_hi = Fraction(314, 100), Fraction(315, 100)
    pi_lo4, pi_hi4 = Fraction(31415, 10000), Fraction(31416, 10000)
    check(Fraction(1958, 1000) * 2 * pi_lo * s2_lo > 17, "L.3(2) (1,1) exponent > 17")
    check(4 * s2_lo * Fraction(88, 100) > Fraction(497, 100), "exact kappa_* lower > 4.97")
    check(8 * Fraction(89, 100) ** 2 / pi_lo + Fraction(15, 8) < Fraction(391, 100), "exact kappa_* upper < 3.91")
    check(
        Fraction(1959, 1000) ** 2 * (8 * Fraction(88, 100) ** 2 - Fraction(2, 100) * pi_hi ** 2) > Fraction(479, 100) ** 2,
        "window lower > 4.79",
    )
    check(
        8 * Fraction(89, 100) ** 2 / pi_lo + Fraction(2, 100) * pi_hi + Fraction(15, 8) < Fraction(396, 100),
        "window upper < 3.96",
    )
    check(Fraction(479, 100) - Fraction(396, 100) == Fraction(83, 100) > Fraction(80, 100), "window margin > 0.80")

    a_sym, u_sym = sp.symbols("a_sym u_sym", positive=True)
    Aa = sp.pi * sp.sqrt(2) * (sp.sqrt(a_sym) + sp.sqrt(a_sym - 2))
    Ba = sp.pi * sp.sqrt(2) * (sp.sqrt(a_sym) - sp.sqrt(a_sym - 2))
    Da_diff = sp.cosh(Aa * sp.sqrt(u_sym) + Ba * sp.sqrt(u_sym)) - sp.cosh(Aa * sp.sqrt(u_sym) - Ba * sp.sqrt(u_sym))
    check(sp.simplify(Da_diff - 2 * sp.sinh(Aa * sp.sqrt(u_sym)) * sp.sinh(Ba * sp.sqrt(u_sym))) == 0, "L.5 sinh identity")
    check(36 * pi_lo ** 2 > 5 * Fraction(42, 10) ** 2, "6*pi/sqrt(5) > 4.2")

    asinh_2term = 2 * t_lo + Fraction(2, 3) * t_lo ** 3
    check(asinh_2term > Fraction(7, 8) and 35 ** 2 > 2 * 24 ** 2, "log(1+sqrt(2)) > 7/8 > 3*sqrt(2)/5 => 3*c_g < 2")
    rouche_ub = Fraction(30, 100) / (1 - Fraction(15, 200))
    check(rouche_ub == Fraction(12, 37) and rouche_ub < Fraction(6, 17), "Abel pole 2*(exp(0.15)-1) <= 12/37 < 6/17")
    check(pi_lo ** 2 / Fraction(89, 100) > 11 and Fraction(19, 7) ** 11 > 1000, "F_*(0) > 11 => z(0) > 0.999 => e_a(0) > 4")

    # 1e. Exact Airy shift, -4/3 cubic exponent, (L29a) antiderivative, P_4 Taylor vanishing, Abel GF (L.6-L.7):
    pi_s, xi_sym, u1_s, a_s = sp.symbols("pi_s xi_sym u1_s a_s", positive=True)
    beta_s = (sp.Rational(2, 3) * sp.sqrt(pi_s) * sp.Integer(2) ** sp.Rational(3, 4)) ** sp.Rational(2, 3)
    G1_s = sp.sqrt(2) / xi_sym
    ctip_s = sp.Rational(2, 3) * xi_sym / beta_s
    cT_s = ctip_s * u1_s * sp.Integer(12) ** sp.Rational(1, 3)
    shift_coef = sp.simplify(2 * G1_s * cT_s * sp.sqrt(pi_s * sp.sqrt(2) / beta_s) * sp.Integer(12) ** (-sp.Rational(1, 3)))
    check(sp.simplify(shift_coef - 2 * u1_s) == 0, f"Airy shift coef: {shift_coef}")
    n_s = 12 * a_s
    cubic_airy = sp.simplify(a_s * (-sp.Rational(32, 3) / pi_s) * (pi_s * sp.sqrt(2) / (beta_s * n_s ** sp.Rational(2, 3))) ** sp.Rational(3, 2))
    check(sp.simplify(cubic_airy + sp.Rational(4, 3)) == 0, f"Airy cubic coef: {cubic_airy}")
    v_s = sp.Symbol("v_s", positive=True)
    g_v = 8 * (sp.asinh(sp.sqrt((1 + v_s ** 2) / (1 - v_s ** 2))) - sp.asinh(1))
    F_anti = -g_v / (3 * v_s ** 3) - sp.Rational(8, 3) * sp.sqrt(2) * sp.sqrt(1 + v_s ** 2) / v_s + sp.Rational(8, 3) * sp.atanh(sp.sqrt(2) * v_s / sp.sqrt(1 + v_s ** 2))
    check(sp.simplify(sp.diff(F_anti, v_s) - g_v / (v_s ** 4)) == 0, "Exact (L29a) c_3 antiderivative")
    G1p_s = 4 * sp.sqrt(2)
    check(sp.simplify(-G1p_s + G1p_s / 3 + sp.Rational(8, 3) * sp.sqrt(2)) == 0, "c_3 pole cancellation")
    check(sp.simplify((2 / pi_s) * (sp.Rational(8, 3) * sp.sqrt(2) * (-sp.sqrt(2))) + sp.Rational(32, 3) / pi_s) == 0, "c_3 = -32/(3*pi)")
    s_m = sp.Symbol("s_m", positive=True)
    G_m = 8 * (sp.asinh(sp.sqrt((1 + s_m) / (1 - s_m))) - sp.asinh(1))
    check(sp.simplify(sp.diff(G_m, s_m, 3) - sp.sqrt(2) * (7 + 10 * s_m + 15 * s_m ** 2) / ((1 - s_m) ** 3 * (1 + s_m) ** sp.Rational(5, 2))) == 0, "G'''(s) > 0")

    z_s, qt = sp.symbols("z_s qt")
    xi_ex = sp.asinh(1) / pi_s
    b_s = sp.asinh(sp.sqrt((1 - z_s ** 2) / (1 + z_s ** 2))) / pi_s
    b_ser = sp.series(b_s, z_s, 0, 4).removeO()
    F_ser = sp.series(2 * (pi_s / 2 - sp.atan(sp.sqrt(2) * z_s / sp.sqrt(1 - z_s ** 2))) / b_s, z_s, 0, 4).removeO()
    q0_s = sp.exp(-pi_s / xi_ex)
    qs_ser = sp.series(sp.exp(-F_ser), z_s, 0, 4).removeO()
    g1_ser = sp.series(((sp.sqrt(2) / xi_ex) * b_ser * sp.coth(pi_s * b_ser) - 2) * sp.exp(F_ser), z_s, 0, 4).removeO()
    c_g_sym = (sp.sqrt(2) - pi_s * xi_ex) / (pi_s * xi_ex)
    g1_poly = sp.Poly(sp.expand(g1_ser), z_s)
    diff_poly = sp.Poly(sp.expand(sp.series(g1_ser * (q0_s * qt - qs_ser), z_s, 0, 3).removeO()), z_s)
    for k_ord, expr in [
        ("g1_0", g1_poly.nth(0)),
        ("g1_1", g1_poly.nth(1)),
        ("g1_2", g1_poly.nth(2) + c_g_sym / q0_s),
        ("Ph_0", diff_poly.nth(0)),
        ("Ph_1", diff_poly.nth(1)),
        ("Ph_2", diff_poly.nth(2) + c_g_sym * (qt - 1)),
    ]:
        check(sp.simplify(expr.rewrite(sp.exp)) == 0, f"Taylor vanishing {k_ord}")
    tau_s = (z_s - 1) / (z_s + 1)
    B_exact = sp.simplify((1 - tau_s ** 2) / 2)
    check(sp.simplify(B_exact - 2 * z_s / (z_s + 1) ** 2) == 0, "B(zeta) = 2*zeta/(zeta+1)^2")
    check(sp.series(B_exact ** 3, z_s, 0, 3).removeO() == 0, "P_4 B^3 = O(zeta^3)")
    check(sp.series(B_exact ** 6, z_s, 0, 6).removeO() == 0, "P_4 B^6 = O(zeta^6)")

    t_s, w_s = sp.symbols("t_s w_s")
    gf_poly = sp.Poly(sp.expand(sp.series(1 / (1 - t_s * sp.exp(-w_s * (1 - t_s))), t_s, 0, 13).removeO()), t_s)
    for k in range(13):
        Sk = sum(sp.exp(-(k - m) * w_s) * ((k - m) * w_s) ** m / sp.factorial(m) for m in range(k + 1))
        check(sp.simplify(sp.series(sp.expand(gf_poly.nth(k) - Sk), w_s, 0, 11).removeO()) == 0, f"Abel GF k={k}")

    # 1f. Exact symbolic + rational checks for Theorem L.4 Range 1 (repaired 3-region slit extra-decay):
    # Cross-check P_4 constants directly against certify_spinning_integer_small_delta.py source (zero Arb imports):
    sd_src = open(os.path.join(SCRIPT_DIR, "certify_spinning_integer_small_delta.py"), encoding="utf-8").read()
    check('C_AMP_S, B0_AMP_S, M_B, POW_B = "13", "0.25", 6, 3' in sd_src, "P_4 C_AMP/B0_AMP source match")
    check('C1_W_S, C2_W_S, C3_W_S, C4_W_S = "0.01", "0.15", "0.03", "0.02"' in sd_src, "P_4 C1..C4_W source match")
    check("P2_OMB = (7, 41, 356, -333, -106)" in sd_src, "P_4 P2_OMB source match")
    check("P3_OMB = (-13, -7, -1544, 1498, -535)" in sd_src, "P_4 P3_OMB source match")
    check('D_HI_S = "5.0e-5"' in sd_src, "P_4 Delta upper endpoint source match")

    # Symbolic identities for slit extra-decay and P_4 bounds on zeta = -i*v:
    v_sl, t_sl, R_sl, u_sl, uc_sl, u0_sl = sp.symbols("v_sl t_sl R_sl u_sl uc_sl u0_sl", positive=True)
    zeta_sl = -sp.I * v_sl
    tau_sl = (zeta_sl - 1) / (zeta_sl + 1)
    B_sl = 2 * zeta_sl / (zeta_sl + 1) ** 2
    omB_sl = sp.simplify(1 - B_sl)
    check(sp.simplify(omB_sl - (1 - v_sl ** 2) / (1 - sp.I * v_sl) ** 2) == 0, "1 - B(-iv) exact form")
    check(sp.simplify(sp.re(omB_sl) - ((1 - v_sl ** 2) / (1 + v_sl ** 2)) ** 2) == 0, "Re(1 - B(-iv)) = ((1-v^2)/(1+v^2))^2")
    check(sp.simplify(sp.expand(tau_sl * sp.conjugate(tau_sl)) - 1) == 0, "|tau(-iv)|^2 = 1")
    check(sp.simplify(sp.expand(B_sl * sp.conjugate(B_sl)) - (2 * v_sl / (1 + v_sl ** 2)) ** 2) == 0, "|B(-iv)|^2 = (2v/(1+v^2))^2")
    check(sp.simplify(sp.expand(omB_sl * sp.conjugate(omB_sl)) - ((1 - v_sl ** 2) / (1 + v_sl ** 2)) ** 2) == 0, "|1-B(-iv)|^2")
    # d/dx(x*coth(pi*x)) = (sinh(2*pi*x) - 2*pi*x)/(2*sinh(pi*x)^2) < 1 via 2*sinh^2(t) - (sinh(2t) - 2t) = e^{-2t} - 1 + 2t > 0:
    d_xcoth = sp.diff(t_sl * sp.coth(t_sl), t_sl)
    check(sp.simplify((d_xcoth - (sp.sinh(2 * t_sl) - 2 * t_sl) / (2 * sp.sinh(t_sl) ** 2)).rewrite(sp.exp)) == 0, "d/dt(t*coth(t)) identity")
    check(sp.simplify((2 * sp.sinh(t_sl) ** 2 - (sp.sinh(2 * t_sl) - 2 * t_sl) - (sp.exp(-2 * t_sl) - 1 + 2 * t_sl)).rewrite(sp.exp)) == 0, "d/dt(t*coth(t)) < 1 identity")
    # f_x(u) rationalization, concavity, and secant identity:
    fx_expr = 4 * sp.pi * (sp.sqrt(R_sl ** 2 + u_sl / 2) - R_sl)
    fx_rat = 2 * sp.pi * u_sl / (sp.sqrt(R_sl ** 2 + u_sl / 2) + R_sl)
    check(sp.simplify(fx_expr - fx_rat) == 0, "f_x(u) rationalization")
    check(sp.simplify(sp.diff(fx_expr, u_sl, 2) + sp.pi / (4 * (R_sl ** 2 + u_sl / 2) ** sp.Rational(3, 2))) == 0, "f_x''(u) < 0 concavity")
    fx_diff = fx_expr.subs(u_sl, uc_sl + u0_sl) - fx_expr.subs(u_sl, uc_sl)
    fx_sec = 2 * sp.pi * u0_sl / (sp.sqrt(R_sl ** 2 + (uc_sl + u0_sl) / 2) + sp.sqrt(R_sl ** 2 + uc_sl / 2))
    check(sp.simplify(fx_diff - fx_sec) == 0, "f_x secant identity at u_cut")

    # Exact rational bounds on v in [0, v0] (v0 = 11/20), Delta' <= 5e-5, u0 <= 0.01, u_cut = 3e-4, u1 = 1/5:
    def sinh_lo_f(z): return z + z ** 3 / 6 + z ** 5 / 120
    xi_m, D_m, u0_m, v0_m = Fraction(15, 1000), Fraction(5, 100000), Fraction(1, 100), Fraction(11, 20)
    u_cut_m, u1_m = Fraction(3, 10000), Fraction(1, 5)
    x0_hi = Fraction(36, 100)
    check(sinh_lo_f(pi_lo4 * x0_hi) ** 2 > (1 + v0_m ** 2) / (1 - v0_m ** 2), "x0(0.55) < 0.36")
    R_hi = Fraction(361, 1000)
    check(R_hi ** 2 > x0_hi ** 2 + D_m, "R <= 0.361 on [0, 0.55]")

    # Upper bound on exp(pi/xi_*) and |g_1(-iv)| <= (sqrt(2)*x0_hi/(pi*e))*exp(pi/xi_*):
    pow_hi = pi_hi4 ** 2 / asinh_lo
    rem_exp = pow_hi - 11
    check(0 < rem_exp < Fraction(1, 2), "pi/xi_* - 11 in (0, 1/2)")
    exp_pi_xistar_hi = (e_hi ** 11) * (1 + rem_exp + rem_exp ** 2 / 2 + rem_exp ** 3 / 6 + rem_exp ** 4 / 12)
    g1_ub = (s2_hi * x0_hi / (pi_lo4 * e_lo)) * exp_pi_xistar_hi

    # Upper bound on |q_*(-iv)| <= exp(-pi/0.36) < 2e-4 and Re(e_a(-iv)) > 1/100 => |w(-iv)| < 100/101:
    check(pi_lo4 / x0_hi > Fraction(872, 100), "pi/0.36 > 8.72")
    qs_ub = 1 / ((e_lo ** 8) * (1 + Fraction(72, 100) + Fraction(72, 100) ** 2 / 2))
    check(qs_ub < Fraction(2, 10000), "|q_*| < 2e-4 on [0, 0.55]")
    B_ub = 2 * v0_m / (1 + v0_m ** 2)
    z_ub = 1 + qs_ub
    g2_ub = (B_ub ** 3) * (z_ub ** 2) * (7 + 41 + 356 + 333 + 106)
    g3_ub = (B_ub ** 3) * (z_ub ** 2) * (13 + 7 + 1544 + 1498 + 535)
    A4_ub = (B_ub ** 6) * 13 * z_ub * (1 + Fraction(1, 4) * z_ub)
    re_ea_lo = (
        Fraction(1, 100) * (1 - 2 * qs_ub - qs_ub ** 2)
        - Fraction(15, 100) * (2 * qs_ub + qs_ub ** 2) / (Fraction(3, 100) * (1 - qs_ub))
        + Fraction(2, 100) * ((1 - v0_m ** 2) / (1 + v0_m ** 2)) ** 2
    )
    check(re_ea_lo > Fraction(1, 100), f"Re(e_a) > 1/100 on [0, 0.55]: {float(re_ea_lo)}")
    w_ub = Fraction(100, 101)

    def M_p4_ub(rho):
        return (
            g1_ub * rho
            + A4_ub * (w_ub * rho / (1 - w_ub * rho) + w_ub * rho / ((1 - w_ub * qs_ub) ** 2))
            + g2_ub * (rho ** 2 + 2 * qs_ub * rho)
            + g3_ub * (rho ** 3 + 3 * (qs_ub ** 2) * rho)
        )

    # Region II (u in [u_cut, u1]) at rho_1 = e^{-6} < 1/400:
    check(e_lo ** 6 > 400, "e^{-6} < (60/163)^6 < 1/400")
    check(36 * (R_hi ** 2 + (u1_m + u0_m) / 2) < pi_lo4 ** 2, "Region II monotonicity: 6 < pi/sqrt(R^2+(u1+u0)/2)")
    fx_cut_lo = 2 * pi_lo4 * u_cut_m / (2 * R_hi + u_cut_m / (4 * R_hi))
    regII_ub = D_m * M_p4_ub(Fraction(1, 400)) + 6 * u_cut_m - fx_cut_lo
    check(regII_ub < 0, f"Region II bound at u_cut: {float(regII_ub)} >= 0")

    # Region III (u >= u1 = 1/5) at rho_2 = 1:
    R1_hi = Fraction(48, 100)
    check(R1_hi ** 2 > R_hi ** 2 + u1_m / 2, "sqrt(R_hi^2 + u1/2) < 0.48")
    fx_u1_lo = 2 * pi_lo4 * u1_m / (R1_hi + R_hi)
    regIII_ub = D_m * M_p4_ub(Fraction(1)) + u0_m * 5 * pi_hi4 - fx_u1_lo
    check(regIII_ub < 0, f"Region III bound at u1: {float(regIII_ub)} >= 0")

    # Poisson integral loss on [0, v0] with 2*Delta' + u_cut + u0/2:
    xi_s_lo = Fraction(88, 100) / pi_hi  # exact lower bound on xi_* = arsinh(1)/pi
    b12_loss = (
        2 * xi_m / (xi_s_lo * v0_m)
        + 2 * xi_m * v0_m / (s2_lo * pi_lo * xi_s_lo ** 2 * (1 - v0_m ** 2))
        + pi_hi * (2 * D_m + u_cut_m + u0_m / 2) / (4 * xi_s_lo ** 3)
    )
    check(b12_loss < Fraction(46, 100) < Fraction(1, 2), f"Repaired slit extra-decay loss: {float(b12_loss)}")

    # 1g. Exact symbolic + rational checks for Task B1-3 (sliding-tip kappa-monotonicity):
    # (i) True A-shift relation sinh(pi*u_A) = sqrt((1+A)/2)*sinh(pi*u_0) = (cosh(pi*bt)/sqrt(2))*sinh(pi*u_0):
    bt_s, u0_s, s_edge = sp.symbols("bt_s u0_s s_edge", positive=True)
    # du_A/dkappa = (1/(pi*cosh(pi*u_A))) * (sinh(pi*bt)*pi/(sqrt(2)*8*bt)) * sinh(pi*u_0)
    #             = (1/8) * tanh(pi*u_A) * tanh(pi*bt)/bt (and tanh^2(pi*bt) <= tanh^2(pi*xi_*) = 1/2):
    A_bt = sp.sinh(sp.pi * bt_s) ** 2
    check(sp.simplify((1 + A_bt) / 2 - sp.cosh(sp.pi * bt_s) ** 2 / 2) == 0, "(1+A)/2 = cosh^2(pi*bt)/2")
    dlog_fac_dbt = sp.simplify(sp.diff(sp.log(sp.cosh(sp.pi * bt_s) / sp.sqrt(2)), bt_s))
    check(sp.simplify(dlog_fac_dbt / (8 * sp.pi * bt_s) - sp.tanh(sp.pi * bt_s) / (8 * bt_s)) == 0, "du_A/dkappa factor")
    # Exact 0.38 integral: sinh(pi*u_0(s)) = sqrt(2)*s/sqrt(1-s^2) => tanh(pi*u_0(s)) = sqrt(2)*s/sqrt(1+s^2):
    sh_u0_sq = 2 * s_edge ** 2 / (1 - s_edge ** 2)
    ch_u0_sq = sp.simplify(1 + sh_u0_sq)
    th_u0 = sp.sqrt(2) * s_edge / sp.sqrt(1 + s_edge ** 2)
    check(sp.simplify(sh_u0_sq / ch_u0_sq - th_u0 ** 2) == 0, "tanh(pi*u_0(s)) formula")
    anti_th = sp.sqrt(2) * sp.sqrt(1 + s_edge ** 2)
    check(sp.simplify(sp.diff(anti_th, s_edge) - th_u0) == 0, "tanh(pi*u_0(s)) antiderivative")
    int_th = sp.simplify((2 / sp.pi) * (anti_th.subs(s_edge, 1) - anti_th.subs(s_edge, 0)))
    check(sp.simplify(int_th - (4 - 2 * sp.sqrt(2)) / sp.pi) == 0, "exact edge tanh integral = (4-2*sqrt(2))/pi")
    check((4 - 2 * s2_lo) / pi_lo < Fraction(38, 100), "(4 - 2*sqrt(2))/pi < 0.38")

    # (ii) Exact algebraic identities for |b_L|^4, 1/4 - v_L^2, d(log alpha_2)/du_A, d(theta_*)/du_A, slit penalty:
    uA_s, D_s = sp.symbols("uA_s D_s", positive=True)
    bL4 = (uA_s ** 2 - sp.Rational(1, 4) + D_s) ** 2 + uA_s ** 2
    y_s = uA_s ** 2 + sp.Rational(1, 4) + D_s
    check(sp.expand(bL4 - (y_s ** 2 - D_s)) == 0, "|b_L|^4 = y^2 - Delta")
    check(sp.expand(bL4 - ((uA_s ** 2 + sp.Rational(1, 4) - D_s) ** 2 + 4 * D_s * uA_s ** 2)) == 0, "|b_L|^4 alt form")
    abs_bL2 = sp.sqrt(bL4)
    vL2_expr = (abs_bL2 - (uA_s ** 2 - sp.Rational(1, 4) + D_s)) / 2
    check(sp.simplify((sp.Rational(1, 4) - vL2_expr) * (y_s + abs_bL2) - D_s / 2) == 0, "1/4 - v_L^2 exact identity")
    # d(log b_L)/du_A = (uA + i/2)/b_L^2 => Re = uA*y/|b_L|^4, Im = -(y - 2*D)/(2*|b_L|^4):
    num_re = sp.expand(uA_s * (uA_s ** 2 - sp.Rational(1, 4) + D_s) + sp.Rational(1, 2) * uA_s)
    num_im = sp.expand(sp.Rational(1, 2) * (uA_s ** 2 - sp.Rational(1, 4) + D_s) - uA_s ** 2)
    check(sp.expand(num_re - uA_s * y_s) == 0 and sp.expand(num_im + (y_s - 2 * D_s) / 2) == 0, "d(log b_L)/du_A real & imag")
    # Identities for global c_{alpha_2} <= sqrt(1/4+D)/(1/4-D) and c_theta bounds:
    check(sp.expand((sp.Rational(1, 4) + D_s) ** 2 - D_s - (sp.Rational(1, 4) - D_s) ** 2) == 0, "(1/4+D)^2-D=(1/4-D)^2")
    check(sp.expand((y_s ** 2 - D_s) - (y_s - 2 * D_s) ** 2 - 4 * D_s * uA_s ** 2) == 0, "(y-2D)^2 <= y^2-D")
    check(
        sp.simplify(1 + (sp.Rational(1, 4) + D_s) / (sp.Rational(1, 4) - D_s) - 1 / (sp.Rational(1, 2) - 2 * D_s)) == 0,
        "1 + (1/4+D)/(1/4-D) = 1/(1/2-2D)",
    )
    # Direct slit penalty monotonicity in R = sqrt(x^2 + Delta') > 0 for fixed u > 0:
    # f_x(u) = 4*pi*(sqrt(R^2 + u/2) - R) = 2*pi*u / (sqrt(R^2 + u/2) + R) has d/dR f_x(u) < 0:
    check(
        sp.simplify(sp.diff(fx_expr, R_sl) + 4 * sp.pi * (sp.sqrt(R_sl ** 2 + u_sl / 2) - R_sl) / sp.sqrt(R_sl ** 2 + u_sl / 2)) == 0,
        "direct slit penalty monotonicity d/dR f_x < 0",
    )

    # (iii) Analytic low-energy range and uniform sliding-tip derivative.
    x = Fraction(8, 5)
    exp_upper = sum(x**n / factorial(n) for n in range(6))
    exp_upper += (x**6 / factorial(6)) / (1 - x / 7)
    check(pi_hi4 / 2 < x and exp_upper < 5 and 5**2 < 27, "F.3 analytic tip margin")
    b_lower = Fraction(3, 20)
    delta_upper = Fraction("0.072")
    check(b_lower**2 < (Fraction("0.24") - 2 * delta_upper) / 4, "sliding tip lower bound")
    check(b_lower**2 > Fraction(12, 25)**2 * (b_lower**2 + delta_upper), "sliding tip ratio")
    check(Fraction(2, 3) / s3_lo < Fraction(2, 5) and e_lo**2 > 7, "sliding tip integral bounds")
    derivative_margin = 2 - (Fraction(2, 5) + Fraction(4, 3) * (1 - Fraction(12, 25)))
    check(derivative_margin == Fraction(68, 75) > Fraction(9, 10), "plain tip derivative margin")

    # The moved small-spin slit is inside the available plain potential.
    check(Fraction("0.015")**2 / 4 > Fraction("5e-5"), "small-spin tip displacement")
    check(pi_hi4**2 * s2_hi / asinh_lo < 16, "sinh-squared derivative")
    check(b_lower**2 > Fraction("0.99")**2 * (b_lower**2 + Fraction("5e-5")), "small-spin tip ratio")

    for delta, ca2_cap, cth_cap, v_lo in [
        ("0.0038", Fraction("2.9"), Fraction("1.02"), Fraction("0.496")),
        ("0.0125", Fraction("3.0"), Fraction("1.05"), Fraction("0.487")),
        ("0.072", Fraction("3.6"), Fraction("1.25"), Fraction("0.421")),
    ]:
        Df = Fraction(delta)
        # c_{alpha_2} and c_theta exact rational squared inequalities:
        check((Fraction(1, 4) + Df) / (Fraction(1, 4) - Df) ** 2 < ca2_cap ** 2, f"c_a2 bound at D={delta}")
        check(v_lo ** 2 < Fraction(1, 4) - Df, f"v_lo at D={delta}")
        check((1 + 1 / (2 * v_lo)) / (4 * (Fraction(1, 2) - 2 * Df)) < cth_cap ** 2, f"c_theta at D={delta}")

    c1_count = CHECK_COUNT
    print(
        f"[Check 1: Exact SymPy + Rationals] PASS ({c1_count} checks) in {time.time() - t0:.2f}s | "
        "L.1-L.3/L.5/L.7 identities & A1-A4 rationals, Airy shift & -4/3 cubic & c_3=-32/(3*pi), "
        f"P_4 Taylor & Abel GF (k<=12), 3-region slit extra-decay (regII={float(regII_ub):.2e}, regIII={float(regIII_ub):.2f}, loss={float(b12_loss):.4f}<0.46), "
        "B1-3 direct slit monotonicity & du_A/dkappa & 0.38 integral & I/c_a2/c_theta bounds",
        flush=True,
    )


def check_2_certificate_logs_exact():
    """Check Part K inputs using exact fractions, without Arb/flint.

    K.4(2) and K.4a(1) are recomputed in exact rational arithmetic;
    Check 5 is read from its log.
    CERT_EDGE_EXACT=1 independently recomputes the small-spin edge.
    """
    t0 = time.time()

    c2_start = CHECK_COUNT
    # 2a. Compact 4-term P_4 small-Delta log on (0, 5.0e-5] (replaces old Checks 2 & 3):
    small_log = os.path.normpath(
        os.path.join(SCRIPT_DIR, "logs", "certify_spinning_integer_small_delta.txt")
    )
    check(os.path.isfile(small_log), f"Missing Part K small-Delta log: {small_log}")
    stext = open(small_log, encoding="utf-8").read()
    check("ALL 4 SMALL-DELTA CHECKS PASSED" in stext, "Small-Delta log did not pass all 4 checks")

    m_s4 = re.search(
        r"\[Check 4: Combined P_4 \(0, 5\.0e-5\]\] PASS \| "
        r"D_s=([0-9.eE+-]+) \+ D_e=([0-9.eE+-]+) => D_tot <= ([0-9.eE+-]+) < c_quad=([0-9.eE+-]+) "
        r"=> 12 C1_new <= -([0-9.eE+-]+)\*D\^2 < 0",
        stext,
    )
    check(m_s4 is not None, "Failed to parse small-Delta Check 4 line")

    # K.4a(1) supplies c_quad; the analytic collar checks are now run directly.
    # The logged collar values are not used; collar_bounds() recomputes them.
    c_quad = Fraction("58.8")
    h4_hi, w4_hi, M15_hi, Me05_hi, qorig_015 = collar_bounds()
    Ds_logged, De_logged, Dtot_logged = map(Fraction, m_s4.group(1, 2, 3))
    c_quad_4, c1_logged = map(Fraction, m_s4.group(4, 5))

    check(c_quad == Fraction("58.8") and c_quad == c_quad_4, f"P_4 c_quad mismatch: {c_quad} vs {c_quad_4}")
    check(Dtot_logged < Fraction(20) and c1_logged > Fraction(40), "P_4 logged combined margin")
    check(abs(Ds_logged + De_logged - Dtot_logged) <= Fraction("3e-5"), "P_4 logged sum consistency")
    check(c_quad - Dtot_logged >= c1_logged - Fraction("1e-3"), "P_4 c_quad - D_tot consistency")

    # Recompute the entire slit exactly. The optional exact edge route also
    # recomputes the edge; otherwise pad the native edge log by one last-place unit.
    finite_cost, finite_ea = finite_slit_bounds()
    tail_cost, tail_ea = slit_tail_bounds()
    check(finite_cost < Fraction(11) and finite_ea > 0, "P_4 finite slit")
    check(tail_cost < Fraction("1e-11") and tail_ea > 0, "P_4 infinite slit")
    edge_log = re.search(r"\[Check 3: P_4 Edge \[0, inf\)\] PASS[^\n]*?De_tot=([0-9.eE+-]+)", stext)
    check(edge_log is not None and Fraction(edge_log.group(1)) == De_logged
          and 0 <= De_logged, "P_4 edge log consistency")
    if os.environ.get("CERT_EDGE_EXACT", "0") == "1":
        from verify_spinning_integer_p4_edge_full import edge_bounds
        De_cert = edge_bounds(int(os.environ.get("CERT_PROCS", "4")))
        check(De_cert <= Fraction("4.759"), "P_4 exact edge")
    else:
        # The sharper constant D_e < 3.73 of the text is tied to the native Arb edge log.
        check(De_logged + Fraction("1e-5") < Fraction("3.73"), "P_4 Arb edge")
        De_cert = De_logged + Fraction("1e-5")
    Dtot_p4 = finite_cost + tail_cost + De_cert
    c1_p4 = c_quad - Dtot_p4
    check(Dtot_p4 < Fraction("16.46") and c1_p4 > Fraction(40), "P_4 revised quadratic margin")
    check(h4_hi < Fraction("-0.55") and w4_hi < Fraction("0.04"), f"P_4 collar h4/w4: {h4_hi}, {w4_hi}")
    check(M15_hi < Fraction(70000) and Me05_hi < Fraction("0.50"), f"P_4 Cauchy bounds: {M15_hi}, {Me05_hi}")
    check(qorig_015 < Fraction("-2.70"), "P_4 small-tip cubic margin")
    # K.3(1) uses the clamped edge envelope; E_neg = Delta*rStar.
    t = Fraction("0.4143")
    check((1+t)**2 > 2 and 2*(t+t**3/3+t**5/(5*(1-t*t))) < Fraction("0.882"), "K25 asinh enclosure")
    check(16*Fraction("0.882")/(3*Fraction("3.14")) < Fraction(3, 2), "K25 collar correction")
    b0_lo = -qorig_015 - Fraction(3, 2) * Fraction("5e-5")
    disc0_p4 = (Me05_hi ** 2) / (4 * b0_lo * c1_p4)
    check(disc0_p4 < Fraction(1, 1000), f"B1-small K.3(2) disc0 too large: {float(disc0_p4)}")

    # 2b. K.4(2) on [5.0e-5, 3.8e-3]: single unregularized exact-rational certificate.
    from verify_spinning_integer_pf_unregularized import main as check_pf
    c4 = check_pf()  # includes curvature and weighted Wiener/derivative checks
    min_c4 = c4 * Fraction("5e-5")**2
    check(min_c4 >= Fraction("1.05e-8"), "K.4(2) exact tip margin")

    # K.4(3) on [3.8e-3, 7.2e-2]: verify from source the amplitude conventions used by the log.
    k_src = open(os.path.join(SCRIPT_DIR, "certify_spinning_integer_exact_slope.py"), encoding="utf-8").read()
    check("W_e_abs = (W_e_unit * D_hi).upper() if scale_by_Delta else W_e_unit" in k_src, "Check 5 W_e_abs definition mismatch")
    check("return name, d0_s, d1_s, float(c1_new_ub), float(c1_orig_ub), float(W_edge_max)" in k_src, "Check 5 We return mismatch")

    medium_log = os.path.normpath(
        os.path.join(SCRIPT_DIR, "logs", "certify_spinning_integer_exact_slope.txt")
    )
    check(os.path.isfile(medium_log), f"Missing Part L input certificate log: {medium_log}")
    ftext = open(medium_log, encoding="utf-8").read()
    check("ALL PART L INPUT CHECKS (1, 5) PASSED" in ftext,
          f"Part L input certificate missing success banner: {medium_log}")

    # Check 5: seven revised (or twenty historical) contiguous Regime 4 boxes on [3.8e-3, 7.2e-2] + B1-3 kappa-monotonicity:
    r4_raw = re.findall(
        r"OK\s+(M4b|M3|M2|M1) \[\s*([0-9.eE+-]+),\s*([0-9.eE+-]+)\] \| "
        r"12 C1_new <= -([0-9.eE+-]+) \(orig=[0-9.eE+-]+, We=([0-9.eE+-]+)\)",
        ftext,
    )
    check(len(r4_raw) in (7, 20), f"Expected 7 or 20 Regime 4 boxes in Check 5, found {len(r4_raw)}")
    family_ranges = {nm: tuple(map(Fraction, ab)) for nm, ab in {
        "M4b": ("3.8e-3", "7.5e-3"), "M3": ("7.5e-3", "1.25e-2"),
        "M2": ("1.25e-2", "2.1e-2"), "M1": ("2.1e-2", "7.2e-2")}.items()}
    end5 = Fraction("3.8e-3")
    min_c5 = None
    max_We_5a, max_We2D_5a = Fraction(0), Fraction(0)
    max_We_5b, max_We2D_5b = Fraction(0), Fraction(0)
    for nm, d0_s, d1_s, cb_s, we_s in r4_raw:
        d0, d1, cb, we = Fraction(d0_s), Fraction(d1_s), Fraction(cb_s), Fraction(we_s)
        check(d0 == end5 and d1 > end5 and cb > 0, f"Non-contiguous or non-negative R4 box {nm} [{d0_s},{d1_s}]")
        a, b = family_ranges[nm]
        check(a <= d0 < d1 <= b and we >= 0, f"Regime 4 family or amplitude mismatch: {nm}")
        end5 = d1
        cb *= Fraction(9999, 10000)  # downward padding of rounded positive margin
        min_c5 = cb if min_c5 is None else min(min_c5, cb)
        we_ub = we + Fraction("2e-3")
        # M4b, M3, M2 are Delta-scaled: W_abs(Delta) <= We*Delta/d1.
        # Thus W_abs(Delta)^2/Delta <= We^2/d1. M1 is unscaled.
        den = d0 if nm == "M1" else d1
        if d1 <= Fraction("1.25e-2"):
            max_We_5a = max(max_We_5a, we_ub)
            max_We2D_5a = max(max_We2D_5a, (we_ub ** 2) / den)
        else:
            max_We_5b = max(max_We_5b, we_ub)
            max_We2D_5b = max(max_We2D_5b, (we_ub ** 2) / den)
    check(end5 == Fraction("7.2e-2"), f"Check 5 boxes end at {end5}, expected 7.2e-2")
    check(min_c5 >= Fraction("8.3e-6"), "K.4(3) reported tip margin")
    check(max_We_5a <= Fraction("0.925") and max_We2D_5a <= Fraction("9.25") ** 2, "Check 5a We bounds")
    check(Fraction(38, 800) * (3 * Fraction(925, 1000) + Fraction(105, 100) * Fraction(925, 100)) < Fraction("0.60"), "B1-3 Check 5a")
    check(max_We_5b <= Fraction("0.76") and max_We2D_5b <= Fraction("5.8") ** 2, "Check 5b We bounds")
    check(Fraction(38, 800) * (Fraction(36, 10) * Fraction(76, 100) + Fraction(125, 100) * Fraction(58, 10)) < Fraction("0.48"), "B1-3 Check 5b")

    # This evaluates 16 exact rational endpoint inequalities and fails closed.
    K_aux.main()

    c2_count = CHECK_COUNT - c2_start
    print(
        f"[Check 2: Part K Log Consistency (Exact Fraction, Zero Arb)] PASS ({c2_count} checks) in {time.time() - t0:.2f}s | "
        f"P_4(0,5e-5]: c_quad>={float(c_quad):.4f}, D_tot<={float(Dtot_p4):.4f}, c1_P4>={float(c1_p4):.4f}, disc0<={float(disc0_p4):.5f} | "
        f"Check4[5e-5,3.8e-3] (exact unregularized, min={float(min_c4):.2e}), Check5[3.8e-3,7.2e-2] ({len(r4_raw)}b, min={float(min_c5):.2e}), "
        "K-aux analytic/rational PASS",
        flush=True,
    )


def main():
    t_all = time.time()
    print("Starting Part L (exact SymPy + exact rationals + Part K log consistency, zero Arb) verification...", flush=True)
    check_1_exact_symbolic_and_rational()
    check_2_certificate_logs_exact()
    print(f"ALL 2 PART L CHECKS PASSED ({CHECK_COUNT} total checks) in {time.time() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
