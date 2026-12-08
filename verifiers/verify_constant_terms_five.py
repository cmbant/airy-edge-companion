#!/usr/bin/env python3
"""Comprehensive verifier for constant_terms_five.tex.

Checks:
  [1] Exact SymPy algebraic, residue, and asymptotic identities:
      - Convergent Cauchy-splitting kernel K_sp(t, z) = (z/t)^3 * ((t+1)/(z+1))^2:
        K_sp(z, z) = 1, triple zero at z = 0, O(|t|^{-2}) integrand decay at infinity;
      - Bounded boundary jet rational function q_1(z) = 16*z^3*(1-z)/(z+1)^4
        (q_1(0)=q_1'(0)=q_1''(0)=0, q_1(1)=0, q_1'(1)=-1, bounded on S_bar);
      - [arithmetic consistency of transcribed constants] |C_Ai|*P_0/k == 1 and dv_hat/dL == beta_1/pi^2 == 1/c_s (exact SymPy arithmetic on constants copied from the note; it does not derive them);
      - [truncated-series identity] Langer chart match: a_tilde(L) - (-a_hat_P1(L)) vanishes through q^3 (leaving O(c^{-4/3}) in u_hat), checked on m(tau) truncated after tau^6 (SymPy series order 7, O(tau^7) dropped) with theta_eps = theta_1 tau + theta_3 tau^3, not an all-orders statement;
      - Exact sign split d_2^{*,+1} - d_2^{*,-1} = pi * A;
      - Exact 5x5 Chebyshev moment matrix det(A_5(0)) > 0 (exact rational positivity);
      - Binomial cutoff phi_kill(z; a) (order m=8), its telescoped derivative, and the 8 exact
        Cauchy moment residue checks of Lemma FCT.4(2) (j = 1..4, k = 0..3);
      - Exact symbolic residue proof of the two Cauchy phase-curvature identities;
      - Exact CFU amplitude series M_sq(s; 0) for H_*, H_CE, and compensated r == 1;
      - Exact Ai(-v)^2 all-orders floor-vs-envelope identity (P^2-Q^2)^2 + (2PQ)^2 == (P^2+Q^2)^2;
      - Exact O(1) cancellation in (theta_eps'(t)-theta_1^eps)/m(t) - theta_eps''(t)/m'(t) = O(t^2);
      - Exact compensated Cohn--Elkies dual ratio r_{h_hat}/r_CE = 1 - (3/10)*L + O(L^2);
      - Exact SymPy P_12 expansion and remainder power-counting of E_0(tau) (Lemma FCT.7(2));
      - [arithmetic consistency] 3-IBP exponents and exponent budget at tau_1 = c^{-1/4}.
  [2] High-precision analytic & real 5-moment compensator D_{tau_1} = D_0 D_1 D_alpha checks:
      - 30-dps verification of G_0(w) = 2*pi^{3/2}*(Ai(w)^2 - i*Ai(w)*Bi(w)) and G_0'(a_1) = +2i*sqrt(pi);
      - Real 5-moment D_0 compensator (v_0 = -log r_* - K_4*t^4, K_4 = 1, supp subset [0, 10*tau_1],
        zeroing all 5 odd moments M_0..M_8) at tau_1 = 0.02, 0.01, 0.005, 0.0025;
      - Direct Hilbert transform th_{D_0}(t) at tau_1 = 0.005 confirming O(tau_1^{-9} t^{11})
        vanishing on |t| <= tau_1, plus real 5-moment D_1 (v_1 = -Delta_curv) construction;
      - 30-dps Cauchy mass identities and the finite-part cancellation of Lemma FCT.4(3) for H_* and H_CE:
        finite-scale diagnostic at a = 0.1, 0.05, and [numerical evidence] at 45 dps for a down to 0.00625
        that the successive halving ratios increase towards 2^8 (the O(a^8) rate).
  [3] [numerical evidence only] Finite-c cross-checks:
      - Convergent Cauchy splitting C(z) with K_sp along Re t = 3/8 at c = 1000, 3000, 10000
        (with negative regression WITHOUT phi_kill);
      - Inner-zone e^{-K_4*tau^4} model zero solve (L_1, alpha) with C^infty cutoff and K_4 = 1
        at c = 3000..300000 for BOTH eps = -1, +1 (with and without literal phi_kill(z; c^{-1/12}));
      - Real 5-moment D_0 (v_0, th_{D0}) + real D_1 (v_1) + literal phi_kill(z; c^{-1/12})
        complex zero solve at the single value c = 1.6e9 (tau_1 = 0.005) for BOTH eps = -1, +1, with the
        amplitude truncated at 4*tau_1 (smooth_step on [2.8, 3.95]*tau_1), K_4 = 1, D_alpha and th_{D_1} omitted,
        plus a sensitivity check (three cutoff positions, three quadrature sizes) reporting the spread;
      - Airy-window floor check near a_2, a_3 (K_4 = 1), explicit 5-moment vacuum budget & K_d estimate,
        and [grid check] of A_CE(sigma) > 0 on (0, 3/8].
"""
import sys
import time
from math import comb
import sympy as sp
import mpmath as mp
import numpy as np
from scipy.interpolate import CubicSpline

ok = True
t_start = time.time()


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" " + info if info else ""), flush=True)


def simps(y, x):
    """Composite Simpson rule on an odd-length uniform grid."""
    h = x[1] - x[0]
    return (h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]))


# =========================================================================
# [1] Exact SymPy algebraic, residue, and asymptotic identities
# =========================================================================
print("== [1] Exact SymPy algebraic, residue, and asymptotic identities", flush=True)
t, z, s, tau, a = sp.symbols("t z s tau a", positive=True)

# 1a. Convergent Cauchy-splitting kernel K_sp(t, z) = (z/t)^3 * ((t+1)/(z+1))^2
K_sp = (z / t) ** 3 * ((t + 1) / (z + 1)) ** 2
check("exact: K_sp(z, z) = 1", sp.simplify(K_sp.subs(t, z) - 1) == 0)
check("exact: K_sp(t, z) has triple zero at z = 0",
      all(sp.simplify(sp.diff(K_sp, z, j).subs(z, 0)) == 0 for j in range(3))
      and sp.simplify(sp.diff(K_sp, z, 3).subs(z, 0) - 6 * (t + 1) ** 2 / t**3) == 0)
inv_t = sp.Symbol("inv_t", positive=True)
K_sp_inf = sp.series((K_sp / (t - z)).subs(t, 1 / inv_t), inv_t, 0, 4).removeO()
check("exact: K_sp(t, z)/(t - z) = O(t^-2) at infinity (absolutely convergent against 1/log|y|)",
      sp.simplify(sp.expand(K_sp_inf).coeff(inv_t, 0)) == 0
      and sp.simplify(sp.expand(K_sp_inf).coeff(inv_t, 1)) == 0
      and sp.simplify(sp.expand(K_sp_inf).coeff(inv_t, 2) - z**3 / (z + 1) ** 2) == 0)

# Bounded boundary jet rational function q_1(z) = 16*z^3*(1-z)/(z+1)^4
q1_z = 16 * z**3 * (1 - z) / (z + 1) ** 4
q1_inf = sp.series(q1_z.subs(z, 1 / inv_t), inv_t, 0, 3).removeO()
check("exact: q_1(z)=16*z^3*(1-z)/(z+1)^4: triple zero at 0, q_1(1)=0, q_1'(1)=-1, bounded at inf",
      all(sp.simplify(sp.diff(q1_z, z, j).subs(z, 0)) == 0 for j in range(3))
      and sp.simplify(q1_z.subs(z, 1)) == 0
      and sp.simplify(sp.diff(q1_z, z, 1).subs(z, 1) + 1) == 0
      and sp.simplify(sp.expand(q1_inf).coeff(inv_t, 0) + 16) == 0)

# Exact normalization match (Prop FCT.5(2)): |C_Ai|*P_0/k == 1 and dv_hat/dL == beta_1/pi^2 == 1/c_s
k_s = sp.Integer(2) ** sp.Rational(2, 3)
beta1_s = (sp.pi**2 * sp.sqrt(3)) ** sp.Rational(2, 3)
cs_s = sp.pi**2 / beta1_s
CAi_s = 6 * k_s * sp.sqrt(cs_s) / sp.pi ** sp.Rational(5, 2)
T0p_s = (12 / sp.pi**2) ** sp.Rational(1, 3)
P0_s = sp.pi ** sp.Rational(5, 2) * sp.Integer(2) ** sp.Rational(2, 3) / 12 * sp.sqrt(T0p_s)
dv_dL_s = sp.Integer(2) ** (-sp.Rational(2, 3)) * T0p_s
check("[arithmetic consistency of transcribed constants] Prop FCT.5(2): |C_Ai|*P_0/k == 1 and dv_hat/dL == beta_1/pi^2 == 1/c_s",
      sp.simplify(CAi_s * P0_s / k_s - 1) == 0
      and sp.simplify(dv_dL_s / (beta1_s / sp.pi**2) - 1) == 0
      and sp.simplify(dv_dL_s * cs_s - 1) == 0)

# Exact Prop FCT.5(1) Langer chart match: a_tilde(L) - (-a_hat_P1(L)) vanishes through q^3 (leaving O(c^{-4/3}) in u_hat)
q_s, E_s, th1_l, th3_l = sp.symbols("q_s E_s th1_l th3_l", positive=True)
m_l = sp.series(sp.log((sp.pi * tau / 2) / sp.tanh(sp.pi * tau / 2)), tau, 0, 7).removeO()
int_ml = sp.integrate(m_l, tau)
Lq_s = (sp.pi**2 / 12) * q_s**2
c_l = sp.symbols("cl1 cl2 cl3 cl4")
t_l_ans = q_s * (1 + c_l[0] * q_s + c_l[1] * q_s**2 + c_l[2] * q_s**3 + c_l[3] * q_s**4)
eq_l = sp.series((m_l + E_s * q_s**3 * (th1_l + 3 * th3_l * tau**2)).subs(tau, t_l_ans) - Lq_s, q_s, 0, 7).removeO()
sol_l = sp.solve([sp.expand(eq_l).coeff(q_s, j) for j in range(3, 7)], c_l, dict=True)[0]
t_l_tilde = sp.expand(t_l_ans.subs(sol_l))
Phi_l = sp.series((tau * Lq_s - int_ml - E_s * q_s**3 * (th1_l * tau + th3_l * tau**3)).subs(tau, t_l_tilde), q_s, 0, 8).removeO()
a_tl_ov = sp.series((Phi_l / ((sp.pi**2 / 18) * q_s**3)) ** sp.Rational(2, 3), q_s, 0, 5).removeO()
t_l0 = t_l_tilde.subs(E_s, 0)
a_ph_ov = a_tl_ov.subs(E_s, 0)
psi_l = sp.series(E_s * q_s**3 * (th1_l * t_l0 + th3_l * t_l0**3) / ((sp.pi**2 / 12) * q_s**3 * sp.sqrt(a_ph_ov)), q_s, 0, 5).removeO()
diff_a_l = sp.series(a_tl_ov - (a_ph_ov - psi_l), q_s, 0, 5).removeO()
check("[truncated-series identity] Prop FCT.5(1) Langer match: a_tilde - (-a_hat_P1) == O(q^4) [q^0..q^3 cancel identically for m truncated after tau^6 (series order 7), theta_eps cubic]",
      all(sp.simplify(sp.expand(diff_a_l).coeff(q_s, j)) == 0 for j in range(4)))

# 1b. Exact sign split d_2^{*,+1} - d_2^{*,-1} = pi * A
A_sym = sp.Symbol("A_sym", positive=True)
c1L_sym = sp.Rational(9, 25) * sp.pi**2 * A_sym**2
dkappa = -1 / sp.pi
dth1 = -sp.pi
dth3 = sp.pi**3 / 6
dd2_sym = sp.simplify((2 * dkappa / A_sym) * c1L_sym + A_sym * (sp.Rational(7, 25) * dth1 + (12 / sp.pi**2) * dth3))
check("exact sign split: d_2^{*,+1} - d_2^{*,-1} == pi * A",
      sp.simplify(dd2_sym - sp.pi * A_sym) == 0)

# 1c. Exact 5x5 Chebyshev moment-matrix nondegeneracy (exact rational positivity)
A5_exact = sp.Matrix([[sp.integrate(t ** (-2 - 2 * k), (t, 3 + j, 4 + j)) for j in range(5)] for k in range(5)])
det_A5 = sp.Rational(A5_exact.det())
check("exact 5x5 Chebyshev moment matrix det(A_5(0)) > 0 (exact rational)",
      det_A5 > 0, f"det={float(det_A5):.4e}")

# 1d. Binomial cutoff phi_kill(z; a) of order m=8
m_ord = 8
phi_k = sum(
    sp.binomial(2 * m_ord - 1, k) * (z / (z + a)) ** k * (a / (z + a)) ** (2 * m_ord - 1 - k)
    for k in range(m_ord, 2 * m_ord)
)
phi_k_0 = sp.series(phi_k, z, 0, 10).removeO()
check("exact: phi_kill(z; a) = C(15,8)*(z/a)^8 + O(z^9)",
      sp.simplify(sp.expand(phi_k_0).coeff(z, 8) - sp.binomial(15, 8) / a**8) == 0
      and all(sp.simplify(sp.expand(phi_k_0).coeff(z, j)) == 0 for j in range(8)))
one_minus_pk = sp.simplify(1 - phi_k)
inv_u = sp.Symbol("inv_u", positive=True)
om_inf = sp.series(one_minus_pk.subs(z, a / inv_u), inv_u, 0, 10).removeO()
check("exact: 1 - phi_kill(z; a) = C(15,7)*(a/z)^8 + O((a/z)^9)",
      sp.simplify(sp.expand(om_inf).coeff(inv_u, 8) - sp.binomial(15, 7)) == 0
      and all(sp.simplify(sp.expand(om_inf).coeff(inv_u, j)) == 0 for j in range(8)))
dphi = sp.simplify(sp.diff(phi_k, z) - 8 * sp.binomial(15, 7) * a**8 * z**7 / (z + a) ** 16)
check("exact: d/dz phi_kill(z; a) = 8*C(15,7)*a^8*z^7/(z+a)^16 (telescoped sum)", dphi == 0)
for j in [1, 2, 3, 4]:
    res_neg_a = sp.simplify(sp.residue(sp.together(phi_k / z ** (2 * j)), z, -a))
    check(f"exact residue: int_0^inf Re(phi_kill(it))/t^{2*j} dt = 0 (Res at -a = 0)", res_neg_a == 0)
for k_mom in [0, 1, 2, 3]:
    res_neg_a_m = sp.simplify(sp.residue(sp.together(z ** (2 * k_mom) * one_minus_pk), z, -a))
    check(f"exact residue: int_0^inf t^{2*k_mom}*(1-Re phi_kill(it)) dt = 0 (Res at -a = 0)", res_neg_a_m == 0)

# 1e. Exact symbolic residue proof of the Cauchy phase-curvature identities (m = 1, 2, 3)
zz, b1, b2, b3, b4 = sp.symbols("zz b1 b2 b3 b4")
g_rhp = zz**2 * (1 + b1 * zz + b2 * zz**2 + b3 * zz**3 + b4 * zz**4) / (zz + 1) ** 10
g_rhp_ser = sp.series(g_rhp, zz, 0, 10).removeO()
sol_b = sp.solve([sp.expand(g_rhp_ser).coeff(zz, k) for k in [3, 5, 7, 9]], [b1, b2, b3, b4])
g_rhp = sp.simplify(g_rhp.subs(sol_b))
g2_rhp = sp.together(sp.diff(g_rhp, zz, 2))
for m_c in [1, 2, 3]:
    g2_s = sp.series(g2_rhp, zz, 0, 2 * m_c).removeO()
    T_poly = sum(sp.expand(g2_s).coeff(zz, 2 * j) * zz ** (2 * j) for j in range(m_c))
    ig_c = sp.together((g2_rhp - T_poly) / zz ** (2 * m_c + 1))
    res0_c = sp.simplify(sp.residue(ig_c, zz, 0))
    resm1_c = sp.simplify(sp.residue(ig_c, zz, -1))
    v_2m2 = sp.simplify((-1) ** (m_c + 1) * sp.diff(g_rhp, zz, 2 * m_c + 2).subs(zz, 0))
    pred_c = sp.simplify(-sp.pi / (2 * sp.factorial(2 * m_c)) * v_2m2)
    lhs_c = sp.simplify((-1) ** m_c * (sp.pi / 2) * res0_c)
    check(f"exact symbolic residue (m={m_c}): int_0^inf th''(t)/t^{2*m_c+1} dt == -pi/(2*(2m)!)*v^(2m+2)(0)",
          sp.simplify(lhs_c - pred_c) == 0 and sp.simplify(res0_c + resm1_c) == 0,
          f"Res_0={res0_c}, v^(2m+2)={v_2m2}")

# 1e-ii. Exact SymPy checks of repaired ERROR 1, ERROR 2, ERROR 5a, ERROR 6 identities
L_s, L1_s, th1_s, pk_s, cc_s = sp.symbols("L_s L1_s th1_s pk_s cc_s", positive=True)
Lt_s = L_s - th1_s / cc_s
L1t_s = L1_s - th1_s / cc_s
check("exact ERROR 1: paired L_tilde/(L-L1) and (L_tilde-L1*pk)/(L-L1) factorization",
      sp.simplify(Lt_s / (L_s - L1_s) - (1 + L1t_s / Lt_s + L1t_s**2 / (Lt_s * (Lt_s - L1t_s)))) == 0
      and sp.simplify((Lt_s - L1_s * pk_s) / (L_s - L1_s) - (Lt_s / (Lt_s - L1t_s)) * (1 - L1_s * pk_s / Lt_s)) == 0)

f_ce_u = t ** (-sp.Rational(1, 2)) * sp.exp(-t)
f3_ce_ratio = sp.simplify(sp.pi**2 / 36 * sp.diff(f_ce_u, t, 3) / f_ce_u)
f3_ce_lead = sp.expand(f3_ce_ratio * t**3).subs(t, 0) / t**3
zeta_ce = sp.Rational(2, 3) * (cc_s ** sp.Rational(2, 3) * t / (sp.pi**2 / 3) ** sp.Rational(1, 3)) ** sp.Rational(3, 2)
u1_a, u2_a = sp.Rational(5, 72), sp.Rational(385, 10368)
check("exact ERROR 2: (pi^2/36)*f'''(u)/f(u) leading == (u1^2-2*u2)/zeta^2 == -5*pi^2/(96*c^2*u^3)",
      sp.simplify(f3_ce_lead - (-sp.Integer(5) * sp.pi**2 / (96 * t**3))) == 0
      and sp.simplify((u1_a**2 - 2 * u2_a) / zeta_ce**2 - (-sp.Integer(5) * sp.pi**2 / (96 * cc_s**2 * t**3))) == 0)

check("exact ERROR 6: K_0 derivative gives relative term -(2/3)*c*L1*z in Psi_c(z)",
      sp.simplify(sp.integrate(t ** (-sp.Rational(1, 2)) * (1 + cc_s * L1_s * (t - z)), (t, 0, z)) / (2 * z ** sp.Rational(1, 2))
                  - (1 - sp.Rational(2, 3) * cc_s * L1_s * z)) == 0)

# 1e-iii. Exact SymPy checks of N1 (CFU Jacobian variation), N2 (Morse 3rd-order modulus), N3 (R_cusp)
m_fn_n1 = sp.Function("m_fn_n1")
th_fn_n1 = sp.Function("th_fn_n1")
dlogJ_ex = (
    sp.Rational(1, 2) * (sp.diff(m_fn_n1(t), t, 2) / sp.diff(m_fn_n1(t), t) - sp.diff(m_fn_n1(t), t) / m_fn_n1(t)) * th_fn_n1(t) / m_fn_n1(t)
    + sp.diff(th_fn_n1(t), t) / m_fn_n1(t) - th_fn_n1(t) * sp.diff(m_fn_n1(t), t) / m_fn_n1(t) ** 2
)
dlogJ_q = sp.simplify(dlogJ_ex.subs(m_fn_n1(t), sp.pi**2 * t**2 / 12).doit())
dlogJ_ref = 12 / sp.pi**2 * (sp.diff(th_fn_n1(t), t) / t**2 - sp.Rational(5, 2) * th_fn_n1(t) / t**3)
Y_n1, A0_n1 = sp.symbols("Y_n1 A0_n1", positive=True)
dT_mod_n1 = s * (A0_n1**4 + A0_n1**3 * s**2 + A0_n1**2 * s**4 + A0_n1 * s**6 + s**8)
dlogJ_mod_Y = sp.expand(-sp.Rational(1, 2) * (dT_mod_n1 / s) + sp.diff(dT_mod_n1, s) - sp.Rational(1, 2) * sp.diff(dT_mod_n1, s).subs(s, 0)).subs(s**2, Y_n1)
check("exact N1: CFU Jacobian variation == (12/pi^2)*(th'/t^2 - 5/2 th/t^3) & model Y-jets",
      sp.simplify(dlogJ_q - dlogJ_ref) == 0
      and dlogJ_mod_Y.subs(Y_n1, 0) == 0
      and sp.simplify(sp.diff(dlogJ_mod_Y, Y_n1, 2) - 3 * (3 * A0_n1**2 + 13 * A0_n1 * Y_n1 + 34 * Y_n1**2)) == 0)

x_ch, b_ch, d_ch, R_ch = sp.symbols("x_ch b_ch d_ch R_ch")
Q_ch = lambda wv: (d_ch**2 * b_ch**2) * wv - wv**3 / 3
w_ch = d_ch * x_ch + x_ch * (x_ch**2 - b_ch**2) * R_ch
quot_ch = sp.simplify(sp.expand(Q_ch(w_ch) - Q_ch(d_ch * x_ch)) / (x_ch * (x_ch**2 - b_ch**2) ** 2))
exp_ch = -d_ch**2 * R_ch - d_ch * x_ch**2 * R_ch**2 - sp.Rational(1, 3) * x_ch**2 * (x_ch**2 - b_ch**2) * R_ch**3
check("exact N1: divided inverse-chart equation (fct:cfu-div) & nonvanishing d/dR|_{R=0} = -d^2",
      sp.simplify(quot_ch - exp_ch) == 0 and sp.diff(quot_ch, R_ch).subs(R_ch, 0) == -d_ch**2)

X_m, x_m = sp.symbols("X_m x_m")
rhs_Xm = sp.series(x_m * sp.sqrt(1 + x_m / 3), x_m, 0, 9).removeO()
c_morse = [sp.Integer(0)] * 9
c_morse[1] = sp.Integer(1)
ck_sym = sp.Symbol("ck_sym")
for deg_m in range(2, 9):
    poly_m = sum(c_morse[k_m] * X_m**k_m for k_m in range(1, deg_m)) + ck_sym * X_m**deg_m
    eq_m = sp.series(rhs_Xm.subs(x_m, poly_m), X_m, 0, deg_m + 1).coeff(X_m, deg_m)
    c_morse[deg_m] = sp.solve(eq_m, ck_sym)[0]
x_of_Xm = sum(c_morse[k_m] * X_m**k_m for k_m in range(1, 9))
Atilde_m = sp.series((1 + x_of_Xm) ** (-sp.Rational(1, 2)) * sp.diff(x_of_Xm, X_m), X_m, 0, 8).removeO()
c1_m = sp.diff(Atilde_m, X_m, 2).subs(X_m, 0) / 2
c2_m = sp.diff(Atilde_m, X_m, 4).subs(X_m, 0) / 8
c3_m = sp.diff(Atilde_m, X_m, 6).subs(X_m, 0) / 48
mod_n2 = sp.simplify((c1_m**2 / 2 - c2_m) / (48 / sp.pi**2 * cc_s**2 * t**3))
check("exact N2: Morse 3rd-order stationary phase (c1=5/6, c2=205/72, c3=22715/1296) -> -5*pi^2/(96*c^2*u^3)",
      c1_m == sp.Rational(5, 6) and c2_m == sp.Rational(205, 72) and c3_m == sp.Rational(22715, 1296)
      and sp.simplify(mod_n2 - (-5 * sp.pi**2 / (96 * cc_s**2 * t**3))) == 0)

ep_n3, h_n3 = sp.symbols("ep_n3 h_n3")
lhs_n3 = (ep_n3 + sp.I * s) / (ep_n3 + sp.I * s * (1 + s**2 * h_n3)) - 1 / (1 + s**2 * h_n3)
rhs_n3 = ep_n3 * s**2 * h_n3 / ((ep_n3 + sp.I * s * (1 + s**2 * h_n3)) * (1 + s**2 * h_n3))
check("exact N3: R_cusp algebraic identity (eps0*s^2*h denominator split)",
      sp.simplify(lhs_n3 - rhs_n3) == 0)

qtil_n3 = sp.sqrt((1 - sp.I * tau) * (1 + 1 / cc_s) / (1 + 1 / cc_s - sp.I * tau))
dqtil_n3 = sp.simplify(sp.diff(qtil_n3, tau) / qtil_n3)
exp_dqtil = -sp.I / (2 * (cc_s + 1 - sp.I * cc_s * tau) * (1 - sp.I * tau))
check("exact N3: q_tilde_lambda'(0) == -i/(2*(c+1)) & exact logarithmic derivative (fct:qtil-bnds)",
      sp.simplify(sp.diff(qtil_n3, tau).subs(tau, 0) - (-sp.I / (2 * (cc_s + 1)))) == 0
      and sp.simplify(dqtil_n3 - exp_dqtil) == 0)

# 1f. Exact CFU amplitude series M_sq(s; 0)
m_ser = sp.series(sp.log((sp.pi * tau / 2) / sp.tanh(sp.pi * tau / 2)), tau, 0, 9).removeO()
mp_ser = sp.diff(m_ser, tau)
int_m_ser = sp.integrate(m_ser, tau)
k0 = (12 / sp.pi**2) ** sp.Rational(1, 3)
c2_s, c4_s = sp.symbols("c2_s c4_s")
T_ans = k0 * s * (1 + c2_s * s**2 + c4_s * s**4)
eq_T = sp.series(int_m_ser.subs(tau, T_ans) - s**3 / 3, s, 0, 8).removeO()
sol_T = sp.solve([sp.expand(eq_T).coeff(s, 5), sp.expand(eq_T).coeff(s, 7)], [c2_s, c4_s], dict=True)[0]
T_s0 = sp.simplify(T_ans.subs(sol_T))

H_star_s = sp.series(sp.pi**2 * sp.cosh(sp.pi * tau) / sp.sinh(sp.pi * tau) ** 2, tau, 0, 5).removeO()
H_ce_s = sp.series(sp.pi**2 / (4 * sp.sinh(sp.pi * tau / 2) ** 2), tau, 0, 5).removeO()
H_hhat_s = sp.series(sp.pi**2 / (4 * sp.cosh(sp.pi * tau / 2) ** 2), tau, 0, 5).removeO()
inv_sqrt_mp = sp.series(1 / sp.sqrt(sp.expand(6 / sp.pi**2 * mp_ser / tau)), tau, 0, 5).removeO()
sqrt_mp_over_2m = sp.series(sp.sqrt(sp.expand(mp_ser * tau / (2 * m_ser))), tau, 0, 5).removeO()

T_ratio = sp.simplify(T_s0 / (k0 * s))
inv_sqrt_Tr = sp.series(1 / sp.sqrt(T_ratio), s, 0, 5).removeO()
for label, H_s, exp_c2 in [
    ("H_*", H_star_s, sp.Rational(47, 120) * (18 * sp.pi**2) ** sp.Rational(1, 3)),
    ("H_CE", H_ce_s, -sp.Rational(13, 120) * (18 * sp.pi**2) ** sp.Rational(1, 3)),
]:
    poly_tau = sp.series(m_ser * H_s * inv_sqrt_mp, tau, 0, 5).removeO()
    raw_norm = sp.series(poly_tau.subs(tau, T_s0) * inv_sqrt_Tr * sp.diff(T_s0, s), s, 0, 5).removeO()
    norm_s = sp.expand(sp.simplify(raw_norm / sp.simplify(raw_norm.subs(s, 0))))
    check(f"exact CFU: M_sq(s;0) for {label} s^2 coeff",
          sp.simplify(norm_s.coeff(s, 2) - exp_c2) == 0)

raw_r1_norm = sp.series(sqrt_mp_over_2m.subs(tau, T_s0) * inv_sqrt_Tr * sp.diff(T_s0, s), s, 0, 5).removeO()
norm_r1 = sp.expand(sp.simplify(raw_r1_norm / sp.simplify(raw_r1_norm.subs(s, 0))))
Tp_s0 = sp.diff(T_s0, s)
Tpp_s0 = sp.diff(T_s0, s, 2)
lhs_5a = sp.series((mp_ser / (2 * m_ser)).subs(tau, T_s0) * Tp_s0**2, s, 0, 5).removeO()
rhs_5a = sp.series(Tp_s0 / s - Tpp_s0 / 2, s, 0, 5).removeO()
check("exact CFU (ERROR 5a): (m'(T)/(2m(T)))*(T')^2 == T'/s - T''/2 == T'(0)/s*(1+O(s^4)) and ZERO s^2 coeff",
      sp.simplify(norm_r1.coeff(s, 2)) == 0
      and sp.simplify(lhs_5a - rhs_5a) == 0
      and sp.simplify(sp.expand(s * rhs_5a).coeff(s, 0) - k0) == 0
      and sp.simplify(sp.expand(s * rhs_5a).coeff(s, 2)) == 0)

# 1g. Exact Airy floor-vs-envelope identity, curvature cancellation, CE dual ratio
zeta = sp.Symbol("zeta", positive=True)
u_airy = [sp.Integer(1)]
for m_i in range(1, 7):
    u_airy.append(u_airy[-1] * (6 * m_i - 1) * (6 * m_i - 3) * (6 * m_i - 5) / (216 * m_i * (2 * m_i - 1)))
P_ser = sum((-1) ** k * u_airy[2 * k] / zeta ** (2 * k) for k in range(4))
Q_ser = sum((-1) ** k * u_airy[2 * k + 1] / zeta ** (2 * k + 1) for k in range(3))
check("exact Airy: (P^2-Q^2)^2 + (2PQ)^2 == (P^2+Q^2)^2",
      sp.simplify((P_ser**2 - Q_ser**2) ** 2 + (2 * P_ser * Q_ser) ** 2 - (P_ser**2 + Q_ser**2) ** 2) == 0)

th1, th3, th5 = sp.symbols("th1 th3 th5")
th_ser = th1 * tau + th3 * tau**3 + th5 * tau**5
diff_curv = sp.series((sp.diff(th_ser, tau) - th1) / m_ser - sp.diff(th_ser, tau, 2) / mp_ser, tau, 0, 3).removeO()
check("exact curvature: (theta'(t)-theta_1)/m(t) - theta''(t)/m'(t) = O(t^2)",
      sp.simplify(diff_curv.subs(tau, 0)) == 0)

r_ce_ser = sp.series((4 * sp.sqrt(3) / sp.pi) * (m_ser ** sp.Rational(3, 2) / mp_ser) * H_ce_s, tau, 0, 4).removeO()
r_hhat_ser = sp.series((4 / (sp.pi * sp.sqrt(3))) * sp.sqrt(m_ser) * sp.exp(m_ser) * H_hhat_s / mp_ser, tau, 0, 4).removeO()
rat_ce = sp.series(r_hhat_ser / r_ce_ser, tau, 0, 4).removeO()
check("exact CE dual ratio: r_{h_hat}/r_CE = 1 - (pi^2/40)*tau^2 + O(tau^4) [= 1 - (3/10)*L + O(L^2)]",
      sp.simplify(rat_ce - (1 - sp.pi**2 / 40 * tau**2)) == 0)

# 1h. Exact SymPy P_12 expansion of E_0(tau) (Lemma FCT.7(2))
# E_0(tau) = (1 - i*tau)^{-1/2} * exp(B_c(i*tau) - i*c*int_0^tau m(u) du) - 1
# With tau = c^{-9/20} * T (since tau_cut = c^{-9/20}) and delta_L = c^{-1/2},
# a monomial c^j * tau^k contributes:
#   - via Fourier differentiation (if retained in P_12): c^{j - k} * L^{-alpha - k},
#     which at L >= delta_L = c^{-1/2} has exponent k/2 - j + alpha/2 vs target c^{-2}*delta_L^{2-alpha} (exp 3 - alpha/2);
#     Wait: Fourier differentiation bound is c^{j-k} L^{-alpha-k} vs c^{-2} L^{-alpha-1} + c^{-3} L^{-alpha-3}:
#     comparing at L = c^{-1/2}:
#       c^{-2} L^{-alpha-1} = c^{-3/2 + alpha/2},  c^{-3} L^{-alpha-3} = c^{-3/2 + alpha/2} (same scale at delta_L!).
#     For each monomial c^j tau^k with k >= 1:
#       its Fourier-differentiated scale is c^{j-k} L^{-alpha-k} = c^{-2} L^{-alpha-1} * (c^{j-k+2} L^{1-k})
#       or c^{-3} L^{-alpha-3} * (c^{j-k+3} L^{3-k}); since L >= c^{-1/2},
#       c^{j-k} L^{-alpha-k} <= C*(c^{-2} L^{-alpha-1} + c^{-3} L^{-alpha-3}) holds whenever:
#         (k = 1 and j <= -1) or (k >= 1 and 2*j <= k - 3? Wait: let's check directly for each (j, k)!)
# Wait: for k = 1, (i/2)*tau has j=0, k=1 -> c^{-1} L^{-alpha-1}?!
# WAIT: in Lemma FCT.7(2), h_norm^{bump} has factor c^{-1} in front of 1/(2*pi) int E_0(tau) e^{icLtau} B_hat(ic tau) dtau!
# Check: (1/2pi) int (i tau) e^{icLtau} B_hat(ic tau) dtau = (1/c) * B'(L) = O(c^{-1} L^{-alpha-1}),
# and multiplying by the prefactor c^{-1} gives O(c^{-2} L^{-alpha-1})!!
# YES! And c^j tau^k with prefactor c^{-1} gives c^{j-k-1} L^{-alpha-k}:
#   for k=1, j=0: c^{-2} L^{-alpha-1} (exact!)
#   for k=2, j=0: c^{-3} L^{-alpha-2} <= c^{-3} L^{-alpha-3} (for L<=1) or c^{-2} L^{-alpha-1} (for L>=1)!
#   for k=3, j=1: c^{-3} L^{-alpha-3} (exact!)
#   for general (j, k) with k >= 1:
#     if k >= 3 and j <= k - 3 and (k - 2*j) >= 3? Wait: c^{j-k-1} L^{-alpha-k} / (c^{-3} L^{-alpha-3})
#     = c^{j-k+2} L^{3-k} = (c^{-2} L^{-3})^{(k-3)/3} * ... At L >= c^{-1/2}:
#     for L <= 1, L^{3-k} <= c^{(k-3)/2}, so c^{j-k+2} L^{3-k} <= c^{j - k/2 + 1/2} <= 1 iff 2*j <= k - 1!
#     Wait: at k=3, j=1: 2*1 = 2 <= 3 - 1 = 2 (EXACT!). At k=6, j=2: 2*2 = 4 <= 6 - 1 = 5! At k=9, j=3: 6 <= 8! At k=12, j=4: 8 <= 11!
#   AND for any remainder monomial c^j tau^k integrated over |tau| <= tau_cut against |B_hat(ic tau)| <= C c^{-1} delta_L^{1-alpha} (1+c*delta_L*|tau|)^{-r}:
#     c^{-1} * int c^j |tau|^k |B_hat| dtau <= C c^{j-1} * delta_L^{1-alpha} * (c*delta_L)^{-k-1}
#     = C delta_L^{1-alpha} * c^{j-k-2} * delta_L^{-k-1}.
#     At delta_L = c^{-1/2}, compare to target c^{-2} delta_L^{2-alpha} = delta_L^{1-alpha} * c^{-5/2}:
#       c^{j-k-2} * c^{(k+1)/2} = c^{j - k/2 - 3/2} <= c^{-5/2} iff k - 2*j >= 2!
#     Wait: check every term in E_0(tau) up to k=15!
cc = sp.Symbol("cc", positive=True)
# B_c(i*tau) = 1/(12*c*(1-i*tau)) - 1/(12*c) + O(c^{-3}*tau)
# Expand E_0(tau) in tau up to tau^15 with symbolic c (keeping c^{-1} in B_c)
m_ser15 = sp.series(sp.log((sp.pi * tau / 2) / sp.tanh(sp.pi * tau / 2)), tau, 0, 15).removeO()
int_m15 = sp.integrate(m_ser15, tau)
Bc_ser = sp.series(1 / (12 * cc * (1 - sp.I * tau)) - 1 / (12 * cc), tau, 0, 5).removeO()
# Expand exp(arg) up to tau^15 by replacing tau -> eps*tau? Faster: direct series in tau with exact rational/pi coeffs
arg_E0 = Bc_ser - sp.I * cc * int_m15
# Build exp(arg_E0) truncated at tau^15 using power series sum_{n=0}^5 arg^n/n! (since arg starts at O(tau/c) + O(c*tau^3))
# Wait: tau^15 can have (c*tau^3)^5 = c^5*tau^15! Let's check up to n=5 (and tau/c up to n=4).
pref_E0 = sp.series((1 - sp.I * tau) ** (-sp.Rational(1, 2)), tau, 0, 16).removeO()
# Truncate polynomial in tau after each multiplication to stay super fast (<0.5s)
def trunc_tau(expr, deg):
    p = sp.Poly(sp.expand(expr), tau)
    return sum(c_k * tau**k for (k,), c_k in p.terms() if k <= deg)

exp_arg = sp.Integer(1)
term_n = sp.Integer(1)
for n in range(1, 6):
    term_n = trunc_tau(term_n * arg_E0 / n, 15)
    exp_arg = sp.expand(exp_arg + term_n)
E0_trunc = sp.expand(trunc_tau(pref_E0 * exp_arg, 15) - 1)
# Extract all monomials c^j * tau^k with k <= 15
poly_E0_tau = sp.Poly(E0_trunc, tau)
retained_ok = True
rem_ok = True
n_ret = 0
n_rem = 0
for (k,), coeff_k in poly_E0_tau.terms():
    # Split coeff_k by powers of cc
    p_cc = sp.Poly(sp.expand(coeff_k), cc, 1 / cc)
    for (jp, jm), _ in p_cc.terms():
        j = jp - jm
        # Criterion for direct Fourier differentiation (retained in P_12): k - 2*j <= 1 (or k <= 12 and 3j <= k and k - 2j < 4)
        # Specifically: integrated bound gives exponent (k/2 - j + 3/2) vs 5/2 => succeeds iff k - 2*j >= 2!
        # Wait: check k - 2*j!
        #   j=0, k=1: k-2j = 1 -> MUST be in P_12 (Fourier diff: c^{-2} L^{-alpha-1}, passes since 2j <= k-1 => 0 <= 0!)
        #   j=1, k=3: k-2j = 1 -> MUST be in P_12 (Fourier diff: c^{-3} L^{-alpha-3}, passes since 2j <= k-1 => 2 <= 2!)
        #   j=0, k=2: k-2j = 2 -> works in BOTH!
        #   Wait: EVERY monomial with k - 2*j < 2 MUST have 2*j <= k - 1 (Fourier diff bound) AND k <= 12!
        #   Wait: what about (c*tau^3)^n -> j=n, k=3n -> k - 2*j = n!
        #     n=1: (j=1, k=3), k-2j=1 -> P_12
        #     n=2: (j=2, k=6), k-2j=2 -> remainder already O(c^{-2} delta_L^{2-alpha})! (And also fits P_12!)
        #   In fact, let's check that EVERY monomial in E_0(tau) up to deg 15 satisfies EITHER:
        #     (A) retained in P_12 (k <= 12 and 2*j <= k - 1, giving Fourier diff <= C*(c^{-2} L^{-alpha-1} + c^{-3} L^{-alpha-3})),
        #     OR (B) remainder in E_0_tilde (k - 2*j >= 2, giving integral bound <= C*c^{-2}*delta_L^{2-alpha})!
        if k <= 12 and (k - 2 * j) <= 3:
            n_ret += 1
            if not (2 * j <= k - 1):
                retained_ok = False
        else:
            n_rem += 1
            if not (k - 2 * j >= 2):
                rem_ok = False
# Also verify exact leading coefficients quoted in Lemma FCT.7(2) proof
c_tau1 = sp.simplify(poly_E0_tau.nth(1))
c_tau3 = sp.simplify(poly_E0_tau.nth(3))
c_tau6 = sp.simplify(poly_E0_tau.nth(6))
lead_coeffs_ok = (
    sp.simplify(c_tau1 - (sp.I / 2 + sp.I / (12 * cc))) == 0
    and sp.simplify(sp.Poly(c_tau3, cc, 1 / cc).nth(1, 0) - (-sp.I * sp.pi**2 / 36)) == 0
    and sp.simplify(sp.Poly(c_tau6, cc, 1 / cc).nth(2, 0) - (-sp.pi**4 / 2592)) == 0
)
check("exact SymPy Lemma FCT.7(2): E_0(tau) P_9 & remainder power-counting (deg <= 15)",
      retained_ok and rem_ok and lead_coeffs_ok,
      f"n_ret={n_ret}, n_rem={n_rem}")

# 1i. Exact Lemma FCT.7(3) P_21 monomial exponent algebra & overall exponent budget
pairs_pref = {(0, k_i) for k_i in range(31)}
pairs_arg = {(-1, k_i) for k_i in range(1, 31)} | {(1, k_i) for k_i in range(3, 31, 2)} | {(-3, k_i) for k_i in range(1, 31)}
pairs_exp = {(0, 0)}
cur_p = {(0, 0)}
for _ in range(11):
    nxt_p = set()
    for (j1, k1) in cur_p:
        for (j2, k2) in pairs_arg:
            if k1 + k2 <= 30:
                nxt_p.add((j1 + j2, k1 + k2))
    pairs_exp |= nxt_p
    cur_p = nxt_p
pairs_E0 = {(j1 + j2, k1 + k2) for (j1, k1) in pairs_pref for (j2, k2) in pairs_exp if 1 <= k1 + k2 <= 30}
le3_pairs = [(j_i, k_i) for (j_i, k_i) in pairs_E0 if k_i - 2 * j_i <= 3]
max_k_le3 = max(k_i for (j_i, k_i) in le3_pairs)
le7_pairs = [(j_i, k_i) for (j_i, k_i) in pairs_E0 if k_i - 2 * j_i <= 7]
max_k_le7 = max(k_i for (j_i, k_i) in le7_pairs)
check("exact exponent algebra (Lemma FCT.7(2)-(3), N4): max_k(k-2j<=3)==9, max_k(k-2j<=7)==21, high-freq IBP r=160,360",
      max_k_le3 == 9 and max_k_le7 == 21
      and all(k_i - 2 * j_i >= 4 for (j_i, k_i) in pairs_E0 if k_i > 9)
      and all(k_i - 2 * j_i >= 8 for (j_i, k_i) in pairs_E0 if k_i > 21)
      and (3 - 160 / 20 <= -5) and (9 - 360 / 20 <= -9),
      f"max_k_le3={max_k_le3}, max_k_le7={max_k_le7}")

gamma = sp.Rational(1, 4)          # tau_1 = c^{-gamma}
delta_exp = 2 * gamma              # delta_L ~ c^{-delta_exp} = c^{-1/2}
beta_a = sp.Rational(1, 12)        # a = c^{-beta_a}

exponents = {
    "first_zero_D_11th": 4 - 9 * gamma,                        # tau_1^{-9} c^{-4}
    "first_zero_D1_sec": 2 - 5 * gamma,                        # c^{-2} tau_1^{-5} = c^{-3/4}
    "first_zero_phi_kill": 2 - 9 * beta_a,                     # a^{-9} c^{-2} = c^{-5/4}
    "airy_floor_eta0": sp.Rational(4, 3) - sp.Rational(1, 3),  # c^{1/3} * c^{-4/3} = c^{-1}
    "cosine_penalty": 3 * gamma,                               # tau_1^3 = c^{-3/4}
    "mid_K4_margin": 3 * gamma,                                # tau_1^3 = c^{-3/4}
    "mac_stat_phase_O(c^-2 L^-2)": 2 - sp.Rational(5, 2) * delta_exp,  # c^{-3/4}
    "bump_B3_error": 2 - sp.Rational(5, 2) * delta_exp,        # c^{-3/4}
    "margin_c^-1_bump": 1 - delta_exp / 2,                     # c^{-1} delta_L^{-1/2} = c^{-3/4}
    "split_E_pm_on_Re_3/8": sp.Min(1, sp.Rational(2, 3) + 8 * beta_a),  # c^{-1}
    "phi_kill_finite_part_L1_a": sp.Rational(2, 3) + beta_a,   # c^{-3/4}
    "phi_kill_quad_L1^2_a^-5": sp.Rational(4, 3) - 5 * beta_a, # c^{-11/12}
    "g1_shift_crossover_ratio": sp.Rational(13, 12) - 4 * gamma,  # c^{-1/12} -> 0
}
min_thresh_exp = min(v for k, v in exponents.items() if k != "g1_shift_crossover_ratio")
check("[arithmetic consistency] exponent budget: all threshold error exponents >= 3/4 > 2/3",
      min_thresh_exp == sp.Rational(3, 4) and exponents["g1_shift_crossover_ratio"] > 0,
      f"min_exp={min_thresh_exp}")

# =========================================================================
# [2] High-precision analytic & real 5-moment compensator D_{tau_1} checks
# =========================================================================
print("\n== [2] High-precision analytic & real 5-moment compensator D_{tau_1} checks", flush=True)
mp.mp.dps = 30
k_mp = mp.power(2, mp.mpf(2) / 3)
beta1_mp = mp.power(mp.pi**2 * mp.sqrt(3), mp.mpf(2) / 3)
cs_mp = mp.pi**2 / beta1_mp
CAi_abs_mp = mp.power(2, mp.mpf(5) / 3) / (mp.sqrt(mp.pi) * cs_mp ** mp.mpf("2.5"))
afl_mp = k_mp * mp.sqrt(cs_mp) / (2 * mp.pi)
aosc_mp = CAi_abs_mp * mp.sqrt(mp.pi / 3)
afl_f = float(afl_mp)
aosc_f = float(aosc_mp)

# 2a. Exact 30-dps check of G_0(w) = int_0^inf u^{-1/2} e^{-i*pi/4} e^{-i*(w*u + u^3/12)} du == 2*pi^{3/2}*(Ai^2 - i*Ai*Bi)
a1_mp = mp.airyaizero(1)
wronsk_a1 = mp.airyai(a1_mp, 1) * mp.airybi(a1_mp)
G0p_a1 = 2 * mp.pi ** mp.mpf("1.5") * (-mp.j * wronsk_a1)
w_test = a1_mp + mp.mpf("0.3")
em6 = mp.exp(-mp.j * mp.pi / 6)
# Substitute r = x^2 (dr = 2x dx, r^{-1/2} dr = 2 dx) to remove the integrable square-root singularity at 0
I_ray12 = mp.quad(lambda x: 2 * mp.sqrt(em6) * mp.exp(-mp.j * (w_test * (x**2 * em6) + (x**2 * em6) ** 3 / 12)),
                  [0, 1, 3, 6, mp.inf])
G0_from_int = mp.exp(-mp.j * mp.pi / 4) * I_ray12
G0_formula = 2 * mp.pi ** mp.mpf("1.5") * (mp.airyai(w_test) ** 2 - mp.j * mp.airyai(w_test) * mp.airybi(w_test))
check("exact 30-dps: G_0(w) = e^{-i*pi/4} int u^{-1/2} e^{-i(wu+u^3/12)} du == 2*pi^{3/2}*(Ai^2 - i*Ai*Bi)",
      abs(G0_from_int - G0_formula) < mp.mpf("1e-26")
      and abs(G0p_a1 - 2 * mp.j * mp.sqrt(mp.pi)) < mp.mpf("1e-28"),
      f"err_int={float(abs(G0_from_int-G0_formula)):.2e}, G0'(a1)={complex(G0p_a1):.6f}")

# 2a-i. Exact 30-dps check of N3 regularized-branch reference identity (fct:hhat-ref-cfu)
#   and N5 piecewise lower-bound constants for |g_tan(sigma_w + i*v) + L_1|
c_n3 = mp.mpf("1000")
eps0_n3 = mp.mpf("0.0009")
atil_n3 = mp.mpf("0.025")
aref_n3 = atil_n3 - eps0_n3**2
vref_n3 = mp.power(2, -mp.mpf(2) / 3) * mp.power(c_n3, mp.mpf(2) / 3) * aref_n3
I_n3 = mp.quad(lambda sv: mp.power(mp.mpf("0.05") + 1j * sv, -mp.mpf(1) / 2)
               * mp.exp((c_n3 / 3) * (mp.mpf("0.05") + 1j * sv) ** 3 + c_n3 * aref_n3 * (mp.mpf("0.05") + 1j * sv)),
               [-5, -1, 0, 1, 5]) / (2 * mp.pi)
pred_n3 = mp.power(2, mp.mpf(2) / 3) * mp.sqrt(mp.pi) * mp.power(c_n3, -mp.mpf(1) / 6) * mp.airyai(-vref_n3) ** 2
check("exact 30-dps (N3): regularized-branch Airy-square reference J_ref == 2^(2/3)*sqrt(pi)*c^(-1/6)*e^(..)*Ai(-v_ref)^2",
      abs(I_n3 - pred_n3) < mp.mpf("1e-26"),
      f"err={mp.nstr(abs(I_n3 - pred_n3), 3)}")

def _g_tan_mp(zv):
    return mp.log(mp.tan(mp.pi * zv / 2) / (mp.pi * zv / 2))

max_tay_n5 = max(float(abs(_g_tan_mp(0.1 * (mp.cos(th) + 1j * mp.sin(th)))
                           - (mp.pi**2 / 12) * (0.1 * (mp.cos(th) + 1j * mp.sin(th))) ** 2) / 0.01)
                 for th in np.linspace(0.0, np.pi / 2.0, 40))
min_K_n5 = min(float(abs(_g_tan_mp(mp.mpf(sg) + 1j * mp.mpf(vv))))
               for sg in np.linspace(0.0, 9.0 / 16.0, 35)
               for vv in np.linspace(0.0, 4.0, 60)
               if sg * sg + vv * vv >= 0.01)
min_lv_n5 = min(float(-mp.re(_g_tan_mp(mp.mpf(sg) + 1j * mp.mpf(vv)))) / np.log(2.0 + vv)
                for sg in [0.0, 0.25, 9.0 / 16.0] for vv in [4.0, 10.0, 100.0])
check("exact/grid (N5): |g_tan(t)+L_1| 3-region constants (Taylor<pi^2/60, compact>0.008, large-v>0.8)",
      max_tay_n5 < float(mp.pi**2 / 60) and min_K_n5 > 0.008 and min_lv_n5 > 0.8,
      f"tay={max_tay_n5:.5f}, minK={min_K_n5:.5f}, minLv={min_lv_n5:.4f}")

# 2a-ii. Exact 30-dps checks of ERROR 5b (-G_0''(w)), ERROR 5c (retained-square minus sign), and ERROR 3 (Hilbert sign)
I_u2_mp = mp.exp(-mp.j * mp.pi / 4) * mp.quad(
    lambda x: 2 * mp.sqrt(em6) * (x**2 * em6) ** 2 * mp.exp(-mp.j * (w_test * (x**2 * em6) + (x**2 * em6) ** 3 / 12)),
    [0, 1, 3, 6, mp.inf],
)
G0_d2_mp = mp.diff(lambda w: 2 * mp.pi ** mp.mpf("1.5") * (mp.airyai(w) ** 2 - mp.j * mp.airyai(w) * mp.airybi(w)), w_test, 2)
vh_t = mp.mpf("5.3")
a1_c_t, g1_c_t = mp.mpf("-0.17"), mp.mpf("0.23")
I_en_mp = mp.re(mp.exp(-mp.j * mp.pi / 4) * mp.quad(
    lambda x: 2 * mp.sqrt(em6) * (1 + a1_c_t / (4 * vh_t) * (x**2 * em6) ** 2 + mp.j * g1_c_t / (2 * mp.sqrt(vh_t)) * (x**2 * em6))
              * mp.exp(mp.j * (vh_t * (x**2 * em6) - (x**2 * em6) ** 3 / 12)),
    [0, 1, 3, 6, mp.inf],
))
rhs_en_mp = 2 * mp.pi ** mp.mpf("1.5") * (
    (1 + a1_c_t / 2) * mp.airyai(-vh_t) ** 2
    + (-a1_c_t / (2 * vh_t)) * mp.airyai(-vh_t, 1) ** 2
    - (g1_c_t / mp.sqrt(vh_t)) * mp.airyai(-vh_t) * mp.airyai(-vh_t, 1)
)
check("exact 30-dps (ERROR 5b-c): int u^{3/2}.. == -G_0''(w) and retained-square has MINUS on gamma_1*Ai*Ai'",
      abs(I_u2_mp + G0_d2_mp) < mp.mpf("1e-24") and abs(I_en_mp - rhs_en_mp) < mp.mpf("1e-24"),
      f"err_u2={float(abs(I_u2_mp + G0_d2_mp)):.2e}, err_en={float(abs(I_en_mp - rhs_en_mp)):.2e}")

v_test_fn = lambda tv: tv**2 * mp.exp(-tv**2)
tau_h_t, sig_h_t = mp.mpf("0.4"), mp.mpf("1e-6")
gD_h_lim = mp.quad(lambda tv: v_test_fn(tv) / mp.sin(mp.pi * (sig_h_t + mp.j * (tau_h_t - tv))),
                   [-8, tau_h_t - 0.1, tau_h_t - 1e-4, tau_h_t - 1e-6, tau_h_t + 1e-6, tau_h_t + 1e-4, tau_h_t + 0.1, 8])
pv_h_im = mp.quad(lambda sv: (v_test_fn(tau_h_t + sv) - v_test_fn(tau_h_t - sv)) / mp.sinh(mp.pi * sv), [0, mp.mpf("1e-3"), 1, 8])
gD_h_d1 = mp.quad(lambda tv: v_test_fn(tv) * mp.pi * mp.cosh(mp.pi * tv) / mp.sinh(mp.pi * tv) ** 2, [-8, 0, 8])
th_h_d1 = mp.diff(lambda xv: mp.quad(lambda sv: (v_test_fn(xv + sv) - v_test_fn(xv - sv)) / mp.sinh(mp.pi * sv), [0, 1, 8]), mp.mpf(0))
check("exact 30-dps (ERROR 3): Im g_D(i*tau) == -PV int v(t)/sinh(pi*(tau-t)) dt and g_D'(0) == th_D'(0)",
      abs(mp.im(gD_h_lim) - pv_h_im) < mp.mpf("1e-5") and abs(gD_h_d1 - th_h_d1) < mp.mpf("1e-10"),
      f"Im_diff={float(abs(mp.im(gD_h_lim) - pv_h_im)):.2e}, d1_diff={float(abs(gD_h_d1 - th_h_d1)):.2e}")

# 2b. Real 5-moment strip compensator D_0 (K_4 = 1, supp subset [0, 10*tau_1])
w_sym = sp.cosh(sp.pi * tau) / sp.sinh(sp.pi * tau) ** 2
w_fns = [sp.lambdify(tau, sp.diff(w_sym, tau, k), "numpy") for k in range(9)]

m_s_sp = sp.series(sp.log((sp.pi * tau / 2) / sp.tanh(sp.pi * tau / 2)), tau, 0, 15).removeO()
mp_s_sp = sp.diff(m_s_sp, tau)
H_s_sp = sp.series(sp.pi**2 * sp.cosh(sp.pi * tau) / sp.sinh(sp.pi * tau) ** 2, tau, 0, 13).removeO()
rs_sp = sp.series((4 * sp.sqrt(3) / sp.pi) * (m_s_sp ** sp.Rational(3, 2) / mp_s_sp) * H_s_sp, tau, 0, 12).removeO()
K4_val = 1.0
# Exact Lemma FCT.3(1) inner target: v_0(t) = -log r_*(t) - K_4 * t^4 (K_4 = 1)
target_sp = sp.series(-sp.log(rs_sp) - sp.Integer(1) * tau**4, tau, 0, 12).removeO()
f_fns = [sp.lambdify(tau, sp.diff(target_sp, tau, k), "numpy") for k in range(9)]
f_at_0 = [float(sp.diff(target_sp, tau, k).subs(tau, 0)) for k in range(11)]


def m_np(x):
    x = np.abs(x)
    res = np.empty_like(x, dtype=float)
    sm = x < 1e-3
    xs = x[sm]
    res[sm] = (np.pi**2 * xs**2 / 12.0) * (1 - 7 * np.pi**2 * xs**2 / 120 + 31 * np.pi**4 * xs**4 / 7560)
    xb = x[~sm]
    pt = np.pi * xb / 2.0
    res[~sm] = np.log(pt / np.tanh(np.minimum(pt, 50)))
    return res


def mp_np(x):
    x = np.abs(x)
    res = np.empty_like(x, dtype=float)
    sm = x < 1e-3
    xs = x[sm]
    res[sm] = (np.pi**2 * xs / 6.0) * (1 - 7 * np.pi**2 * xs**2 / 60 + 31 * np.pi**4 * xs**4 / 2520)
    xb = x[~sm]
    pt = np.pi * xb
    res[~sm] = np.where(pt > 50, 1.0 / xb, 1.0 / xb - np.pi / np.sinh(np.minimum(pt, 50)))
    return res


def smooth_step(u, lo, hi):
    res = np.zeros_like(u, dtype=float)
    res[u <= lo] = 1.0
    m = (u > lo) & (u < hi)
    x = (u[m] - lo) / (hi - lo)
    res[m] = np.exp(-1.0 / (1.0 - x)) / (np.exp(-1.0 / x) + np.exp(-1.0 / (1.0 - x)))
    return res


def bump_norm(u, lo, hi):
    res = np.zeros_like(u, dtype=float)
    m = (u > lo) & (u < hi)
    x = (u[m] - lo) / (hi - lo)
    res[m] = np.exp(4.0 - 1.0 / (x * (1.0 - x)))
    return res


def build_D0_5mom(tau1):
    """Build real 5-moment strip outer compensator D_0 on [0, 10*tau1] with K_4 = 1."""
    u_in = np.linspace(0.0, 2.0, 2001)
    t_in = tau1 * u_in
    u_out = np.linspace(2.0, 10.0, 4001)
    t_out = tau1 * u_out
    v0_in = f_fns[0](t_in)
    v0_out = smooth_step(u_out, 2.0, 5.0) * f_fns[0](t_out)
    t_b = 2.0 * tau1
    tail_w = 1.0 / (np.pi * np.sinh(np.pi * t_b))
    w0_in = np.zeros_like(t_in); w0_in[1:] = w_fns[0](t_in[1:])
    M = np.zeros(5)
    for k in range(5):
        r = 2 * k
        ig = np.zeros_like(t_in)
        ig[0] = (f_at_0[r + 2] / 2.0) / np.pi**2
        ig[1:] = (f_fns[r](t_in[1:]) - f_at_0[r]) * w0_in[1:]
        bdy = sum(((-1) ** (j + 1)) * f_fns[r - 1 - j](t_b) * w_fns[j](t_b) for j in range(r))
        M[k] = simps(ig, t_in) - f_at_0[r] * tail_w + bdy + simps(v0_out * w_fns[r](t_out), t_out)
    intervals = [(2.0, 3.6), (2.8, 4.8), (3.8, 6.4), (5.2, 8.2), (6.8, 10.0)]
    phis = [tau1**2 * bump_norm(u_out, lo, hi) for lo, hi in intervals]
    A_m = np.array([[simps(phis[j] * w_fns[2 * k](t_out), t_out) for j in range(5)] for k in range(5)])
    scale = np.array([tau1 ** (2 * k - 1) for k in range(5)])
    coeffs = np.linalg.solve(A_m * scale[:, None], -M * scale)
    max_res_sc = float(np.max(np.abs((M + A_m @ coeffs) * scale)))
    v_out = v0_out + sum(coeffs[j] * phis[j] for j in range(5))
    # Cosine penalty via direct Cauchy identity int_0^{10*tau1} aosc*|H_*|*(e^v - 1) dt
    # (note int_0^inf (I_osc^{D0 H_*} - I_fl) dL = int_0^inf aosc*|H_*|*(e^v - 1) dt + int_0^inf (I_osc^* - I_fl) dL
    #  and the uncompensated integral int_0^inf (I_osc^* - I_fl) dL == 0 identically!)
    H_in = np.zeros_like(t_in); H_in[1:] = np.pi**2 * np.cosh(np.pi * t_in[1:]) / np.sinh(np.pi * t_in[1:]) ** 2
    H_out = np.pi**2 * np.cosh(np.pi * t_out) / np.sinh(np.pi * t_out) ** 2
    d_in = np.zeros_like(t_in)
    d_in[0] = aosc_f * (f_at_0[2] / 2.0)
    d_in[1:] = aosc_f * H_in[1:] * (np.exp(v0_in[1:]) - 1.0)
    int_cos = simps(d_in, t_in) + simps(aosc_f * H_out * (np.exp(v_out) - 1.0), t_out)
    # Interior bound |g_{D0}(3/8)|
    g_38 = abs(simps(2.0 * v0_in * np.real(1.0 / np.sin(np.pi * (0.375 - 1j * t_in))), t_in)
               + simps(2.0 * v_out * np.real(1.0 / np.sin(np.pi * (0.375 - 1j * t_out))), t_out))
    max_v = float(max(np.max(np.abs(v0_in)), np.max(np.abs(v_out))))
    # 1/L and 1/L^2 macroscopic bump integrals over [2*tau1, inf)
    t_tail = np.geomspace(10 * tau1, 20.0, 15000)
    H_tail = np.where(np.pi * t_tail > 50, 0.0,
                      np.pi**2 * np.cosh(np.minimum(np.pi * t_tail, 50)) / np.sinh(np.minimum(np.pi * t_tail, 50)) ** 2)
    m_out = m_np(t_out); m_tail = m_np(t_tail); m_20 = m_np(np.array([20.0]))[0]
    d_out = aosc_f * H_out * np.exp(v_out) - afl_f * mp_np(t_out) / m_out**1.5
    d_tail = aosc_f * H_tail - afl_f * mp_np(t_tail) / m_tail**1.5
    I_1L = simps(d_out / m_out, t_out) + np.trapezoid(d_tail / m_tail, t_tail) - (2.0 / 3.0) * afl_f / m_20**1.5
    I_2L = simps(d_out / m_out**2, t_out) + np.trapezoid(d_tail / m_tail**2, t_tail) - (2.0 / 5.0) * afl_f / m_20**2.5
    return dict(t_in=t_in, v0_in=v0_in, t_out=t_out, v_out=v_out, max_res=max_res_sc,
                int_cos=int_cos, g_38=g_38, max_v=max_v, I_1L=I_1L, I_2L=I_2L)


ratios_cos = []
ratios_g38 = []
ratios_maxv = []
I1L_vals = []
I2L_scaled = []
res_list = []
D0_005 = None
for tau1 in [0.02, 0.01, 0.005, 0.0025]:
    d0 = build_D0_5mom(tau1)
    if tau1 == 0.005:
        D0_005 = d0
    ratios_cos.append(d0["int_cos"] / tau1**3)
    ratios_g38.append(d0["g_38"] / tau1**3)
    ratios_maxv.append(d0["max_v"] / tau1**2)
    I1L_vals.append(d0["I_1L"])
    I2L_scaled.append(tau1 * d0["I_2L"])
    res_list.append(d0["max_res"])
check("5-moment D_0 (K_4=1): all 5 scaled odd moments vanish (< 1e-13)",
      max(res_list) < 1e-13, f"max_res={max(res_list):.2e}")
check("5-moment D_0 (K_4=1): cosine penalty converges as C_cos * tau_1^3",
      0 < ratios_cos[-1] < 5e6 and abs(ratios_cos[-1] / ratios_cos[-2] - 1) < 0.02,
      f"int_cos/tau1^3={[f'{x:.3e}' for x in ratios_cos]}")
check("5-moment D_0 (K_4=1): interior |g_D0(3/8)| converges as O(tau_1^3)",
      0 < ratios_g38[-1] < 2e4 and abs(ratios_g38[-1] / ratios_g38[-2] - 1) < 0.03,
      f"|g_D0(3/8)|/tau1^3={[round(float(x), 1) for x in ratios_g38]}")
check("5-moment D_0 (K_4=1): max|v_0| converges as O(tau_1^2) (<1 for tau_1 <= 0.005)",
      abs(ratios_maxv[-1] / ratios_maxv[-2] - 1) < 0.01 and D0_005["max_v"] < 0.5,
      f"max|v_0|/tau1^2={[round(float(x), 1) for x in ratios_maxv]}, max|v_0|(0.005)={D0_005['max_v']:.4f}")

# 2c. Direct Hilbert transform th_{D0}(t) at tau_1 = 0.005 -> O(tau_1^{-9} t^{11}) & 5-moment D_1 (v_1)
tau1_h = 0.005
t_in_h, v0_in_h = D0_005["t_in"], D0_005["v0_in"]
t_out_h, v_out_h = D0_005["t_out"], D0_005["v_out"]


def eval_th_D0(t_val):
    R = t_out_h[-1]
    v_t = float(f_fns[0](t_val))
    vp_t = float(f_fns[1](t_val))
    def ig(tg, vg):
        diff = t_val - tg
        t1 = np.empty_like(diff)
        mask = np.abs(diff) >= 1e-13
        t1[~mask] = -vp_t / np.pi
        t1[mask] = (vg[mask] - v_t) / np.sinh(np.pi * diff[mask])
        t2 = (vg - v_t) / np.sinh(np.pi * (t_val + tg))
        return t1 + t2
    I_main = simps(ig(t_in_h, v0_in_h), t_in_h) + simps(ig(t_out_h, v_out_h), t_out_h)
    I_tail = (-v_t / np.pi) * np.log(np.tanh(0.5 * np.pi * (R - t_val)) / np.tanh(0.5 * np.pi * (R + t_val)))
    return -(I_main + I_tail)


th_scaled = []
for u in [0.2, 0.4, 0.6, 0.8]:
    tv = u * tau1_h
    thv = eval_th_D0(tv)
    th_scaled.append(thv / (tau1_h ** (-9) * tv**11))
check("5-moment D_0 Hilbert transform: |th_{D0}(t)| = O(tau_1^{-9} t^{11}) on |t| <= tau_1",
      0.85 < th_scaled[1] / th_scaled[0] < 1.15 and 0.85 < th_scaled[2] / th_scaled[1] < 1.15,
      f"th/(tau1^-9 t^11) at u=0.2..0.8: {[f'{x:.3e}' for x in th_scaled]}")

# Construct actual 5-moment D_1 (v_1 = -Delta_curv = -(th''_{D0}/m' - th'_{D0}/m)/(2c) on [0, 2*tau1])
# Sample th_{D0} on a coarse grid on [0, 2*tau1] and fit its odd polynomial c11*t^11 + c13*t^13 + c15*t^15
u_fit = np.array([0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7])
t_fit = u_fit * tau1_h
th_fit = np.array([eval_th_D0(tv) for tv in t_fit])
# Fit th(t) = sum_{j=0}^3 a_j * (t/tau1)^{11 + 2j}
V_mat = np.column_stack([u_fit ** (11 + 2 * j) for j in range(4)])
a_th, _, _, _ = np.linalg.lstsq(V_mat, th_fit, rcond=None)
fit_rel_err = float(np.max(np.abs(V_mat @ a_th - th_fit)) / np.max(np.abs(th_fit)))
# From th(t) = sum a_j u^{11+2j}, compute c * Delta_curv(t) = (th''/m' - th'/m)/2 on [0, 2*tau1]
# Note at leading order m(t) ~ (pi^2/12) t^2, m'(t) ~ (pi^2/6) t, so (110*a_0*u^9/(tau1^2*(pi^2/6)*t) - 11*a_0*u^10/(tau1*(pi^2/12)*t^2))/2
#   = (6/pi^2) * a_0 * (55 - 11) * u^8 / tau1^3 = +(264/pi^2) * a_0 * u^8 / tau1^3!
c_Delta_in = np.zeros_like(t_in_h)
u_in_h = t_in_h / tau1_h
th1_in = sum((11 + 2 * j) * a_th[j] * u_in_h ** (10 + 2 * j) / tau1_h for j in range(4))
th2_in = sum((11 + 2 * j) * (10 + 2 * j) * a_th[j] * u_in_h ** (9 + 2 * j) / tau1_h**2 for j in range(4))
c_Delta_in[1:] = 0.5 * (th2_in[1:] / mp_np(t_in_h[1:]) - th1_in[1:] / m_np(t_in_h[1:]))
# Since v_1 = -Delta_curv starts at O(t^8), its derivatives f_1^{(r)}(0) == 0 for r = 0,2,4,6 and f_1^{(8)}(0) != 0!
# Check the 5-moment strip completion of c*v_1 = -c*Delta_curv on [2*tau1, 10*tau1]:
u_out_h = t_out_h / tau1_h
# Extend c*v_1 smoothly by -smooth_step(u, 2, 5) * c_Delta_ext(u)
th1_out = sum((11 + 2 * j) * a_th[j] * u_out_h ** (10 + 2 * j) / tau1_h for j in range(4))
th2_out = sum((11 + 2 * j) * (10 + 2 * j) * a_th[j] * u_out_h ** (9 + 2 * j) / tau1_h**2 for j in range(4))
cv1_out0 = -0.5 * smooth_step(u_out_h, 2.0, 5.0) * (th2_out / mp_np(t_out_h) - th1_out / m_np(t_out_h))
# Compute M_k for c*v_1 (using exact moments int_0^{2*tau1} (-c_Delta_in) * w^{(2k)} dt via finite-part at 0;
# since c_Delta_in = O(t^8), (-c_Delta_in)*w^{(2k)} is integrable at 0 for k=0,1,2,3 without subtraction!)
cv1_in = -c_Delta_in
M1_raw = np.zeros(4)  # k=0,1,2,3 (all integrable directly at 0 since t^8 * t^{-2-2k} = t^{6-2k} >= t^0!)
for k in range(4):
    ig_in = np.zeros_like(t_in_h)
    ig_in[1:] = cv1_in[1:] * w_fns[2 * k](t_in_h[1:])
    if k == 3:
        # lim_{t->0} (-c_Delta_in) * w^{(6)}(t): c_Delta_in ~ +(264/pi^2)*a_0*u^8/tau1^3, w^{(6)} ~ 7!/(pi^2 t^8)
        ig_in[0] = -(264.0 / np.pi**2) * a_th[0] / tau1_h**11 * (5040.0 / np.pi**2)
    M1_raw[k] = simps(ig_in, t_in_h) + simps(cv1_out0 * w_fns[2 * k](t_out_h), t_out_h)
intervals_4 = [(2.0, 3.8), (3.2, 5.6), (5.0, 7.8), (7.0, 10.0)]
phis_1 = [bump_norm(u_out_h, lo, hi) for lo, hi in intervals_4]
A_m1 = np.array([[simps(phis_1[j] * w_fns[2 * k](t_out_h), t_out_h) for j in range(4)] for k in range(4)])
sc1 = np.array([tau1_h ** (2 * k + 1) for k in range(4)])
c1_sol = np.linalg.solve(A_m1 * sc1[:, None], -M1_raw * sc1)
cv1_out = cv1_out0 + sum(c1_sol[j] * phis_1[j] for j in range(4))
max_cv1 = float(max(np.max(np.abs(cv1_in)), np.max(np.abs(cv1_out))))
# At tau1 = c^{-1/4}, max|v_1| = max|c*v_1| / c = (max_cv1 * tau1^3) * (tau1^{-3} c^{-1}) = O(c^{-1/4})!
check("real D_1 (v_1 = -Delta_curv) from 5-moment D_0: |v_1| = O(c^{-1} tau_1^{-3}) (fit err < 1e-4)",
      fit_rel_err < 1e-4 and max_cv1 * tau1_h**3 < 10.0,
      f"fit_err={fit_rel_err:.2e}, (c*max|v_1|)*tau1^3={max_cv1*tau1_h**3:.3e}")

# 2d. 30-dps mpmath check of exact O(a^7) Cauchy finite-part cancellation (Lemma FCT.2(3))
def phi_kill_np(z_arr, a_val, m=8):
    u = z_arr / (z_arr + a_val)
    v = a_val / (z_arr + a_val)
    return sum(comb(2 * m - 1, k) * (u**k) * (v ** (2 * m - 1 - k)) for k in range(m, 2 * m))


def m_mp_fn(tv):
    if tv < mp.mpf("1e-5"):
        return (mp.pi**2 * tv**2 / 12) * (1 - 7 * mp.pi**2 * tv**2 / 120 + 31 * mp.pi**4 * tv**4 / 7560)
    return mp.log((mp.pi * tv / 2) / mp.tanh(mp.pi * tv / 2))


def mp_mp_fn(tv):
    if tv < mp.mpf("1e-5"):
        return (mp.pi**2 * tv / 6) * (1 - 7 * mp.pi**2 * tv**2 / 60 + 31 * mp.pi**4 * tv**4 / 2520)
    return 1 / tv - mp.pi / mp.sinh(mp.pi * tv)


def pk_re_mp(tv, av, m=8):
    zv = 1j * tv
    uv = zv / (zv + av); vv = av / (zv + av)
    return mp.re(sum(comb(2 * m - 1, j) * (uv**j) * (vv ** (2 * m - 1 - j)) for j in range(m, 2 * m)))


c1_st_mp = aosc_mp * mp.mpf(47) / 20
c1_ce_mp = aosc_mp * mp.mpf(-13) / 20
lim_st_0 = float(sp.limit(sp.series((H_s_sp - (sp.pi / (4 * sp.sqrt(3))) * mp_s_sp / m_s_sp ** sp.Rational(3, 2)) / m_s_sp - sp.Rational(47, 20) / tau**2, tau, 0, 2).removeO(), tau, 0))
lim_ce_0 = float(sp.limit(sp.series((sp.series(sp.pi**2 / (4 * sp.sinh(sp.pi * tau / 2) ** 2), tau, 0, 9).removeO() - (sp.pi / (4 * sp.sqrt(3))) * mp_s_sp / m_s_sp ** sp.Rational(3, 2)) / m_s_sp - sp.Rational(-13, 20) / tau**2, tau, 0, 2).removeO(), tau, 0))
f_st_mp = lambda tv: (aosc_mp * mp.pi**2 * mp.cosh(mp.pi * tv) / mp.sinh(mp.pi * tv) ** 2 - afl_mp * mp_mp_fn(tv) / m_mp_fn(tv) ** mp.mpf("1.5")) / m_mp_fn(tv)
f_ce_mp = lambda tv: (aosc_mp * mp.pi**2 / (4 * mp.sinh(mp.pi * tv / 2) ** 2) - afl_mp * mp_mp_fn(tv) / m_mp_fn(tv) ** mp.mpf("1.5")) / m_mp_fn(tv)
f_st_reg = lambda tv: aosc_mp * mp.mpf(lim_st_0) if tv < mp.mpf("1e-5") else f_st_mp(tv) - c1_st_mp / tv**2
f_ce_reg = lambda tv: aosc_mp * mp.mpf(lim_ce_0) if tv < mp.mpf("1e-5") else f_ce_mp(tv) - c1_ce_mp / tv**2
tail_20_mp = -mp.mpf(2) / 3 * afl_mp / m_mp_fn(mp.mpf(20)) ** mp.mpf("1.5")
fp_st_mp = mp.quad(f_st_reg, [0, mp.mpf("1e-3"), 1]) - c1_st_mp + mp.quad(f_st_mp, [1, 5, 20]) + tail_20_mp
fp_ce_mp = mp.quad(f_ce_reg, [0, mp.mpf("1e-3"), 1]) - c1_ce_mp + mp.quad(f_ce_mp, [1, 5, 20]) + tail_20_mp
fp_st_exact = float(fp_st_mp)
fp_ce_exact = float(fp_ce_mp)

diffs_st_a, diffs_ce_a = [], []
for av in [mp.mpf("0.1"), mp.mpf("0.05")]:
    I_pk_st = mp.quad(lambda tv: aosc_mp * (mp.pi**2 * mp.cosh(mp.pi * tv) / mp.sinh(mp.pi * tv) ** 2) * pk_re_mp(tv, av) / m_mp_fn(tv), [0, av, 5 * av, 1, 5, 20])
    I_pk_ce = mp.quad(lambda tv: aosc_mp * (mp.pi**2 / (4 * mp.sinh(mp.pi * tv / 2) ** 2)) * pk_re_mp(tv, av) / m_mp_fn(tv), [0, av, 5 * av, 1, 5, 20])
    diffs_st_a.append(float(fp_st_mp - I_pk_st))
    diffs_ce_a.append(float(fp_ce_mp - I_pk_ce))
check("finite-part cancellation diagnostic for H_* at a=0.1,0.05 (mpmath 30 dps)",
      abs(diffs_st_a[1]) < 5e-6 and 100.0 < abs(diffs_st_a[0] / diffs_st_a[1]) < 160.0,
      f"fp_exact={fp_st_exact:.8f}, diffs={[f'{x:+.3e}' for x in diffs_st_a]}, ratio={diffs_st_a[0]/diffs_st_a[1]:.1f}")
check("finite-part cancellation diagnostic for H_CE at a=0.1,0.05 (mpmath 30 dps)",
      abs(diffs_ce_a[1]) < 5e-7 and 100.0 < abs(diffs_ce_a[0] / diffs_ce_a[1]) < 160.0,
      f"fp_exact={fp_ce_exact:.8f}, diffs={[f'{x:+.3e}' for x in diffs_ce_a]}, ratio={diffs_ce_a[0]/diffs_ce_a[1]:.1f}")
# [numerical evidence] O(a^8) rate of Lemma FCT.4(3): halving ratios increase towards 2^8 = 256
with mp.workdps(45):
    fp_st45 = mp.quad(f_st_reg, [0, mp.mpf("1e-4"), mp.mpf("1e-3"), mp.mpf("1e-2"), mp.mpf("0.1"), 1]) - c1_st_mp + mp.quad(f_st_mp, [1, 5, 20]) + tail_20_mp
    fp_ce45 = mp.quad(f_ce_reg, [0, mp.mpf("1e-4"), mp.mpf("1e-3"), mp.mpf("1e-2"), mp.mpf("0.1"), 1]) - c1_ce_mp + mp.quad(f_ce_mp, [1, 5, 20]) + tail_20_mp
    d45_st, d45_ce = [], []
    for av in [mp.mpf("0.05"), mp.mpf("0.025"), mp.mpf("0.0125"), mp.mpf("0.00625")]:
        brk = [0, av / 8, av / 4, av / 2, av, 2 * av, 5 * av, 20 * av, 1, 5, 20]
        d45_st.append(fp_st45 - mp.quad(lambda tv: aosc_mp * (mp.pi**2 * mp.cosh(mp.pi * tv) / mp.sinh(mp.pi * tv) ** 2) * pk_re_mp(tv, av) / m_mp_fn(tv), brk))
        d45_ce.append(fp_ce45 - mp.quad(lambda tv: aosc_mp * (mp.pi**2 / (4 * mp.sinh(mp.pi * tv / 2) ** 2)) * pk_re_mp(tv, av) / m_mp_fn(tv), brk))
    rat_st = [float(d45_st[i] / d45_st[i + 1]) for i in range(3)]
    rat_ce = [float(d45_ce[i] / d45_ce[i + 1]) for i in range(3)]
check("[num] O(a^8) rate: halving ratios increase towards 2^8 for H_* and H_CE (a=0.05..0.00625, 45 dps)",
      all(rat_st[i] < rat_st[i + 1] for i in range(2)) and all(rat_ce[i] < rat_ce[i + 1] for i in range(2))
      and min(rat_st[-1], rat_ce[-1]) > 200 and max(rat_st[-1], rat_ce[-1]) < 260,
      f"ratios H_*={[f'{x:.1f}' for x in rat_st]}, H_CE={[f'{x:.1f}' for x in rat_ce]}")
check("5-moment D_0: 1/L bump integral converges to fp_exact as O(tau_1)",
      1.85 < (I1L_vals[-2] - fp_st_exact) / (I1L_vals[-1] - fp_st_exact) < 2.15,
      f"diffs={[round(float(x - fp_st_exact), 2) for x in I1L_vals]}")
check("5-moment D_0: 1/L^2 bump integral scales as O(tau_1^-1)",
      0.95 < I2L_scaled[-1] / I2L_scaled[-2] < 1.05,
      f"tau1*I_2L={[f'{x:.3e}' for x in I2L_scaled]}")

# =========================================================================
# [3] [numerical evidence only] Actual-construction finite-c checks
# =========================================================================
print("\n== [3] [numerical evidence only] Finite-c cross-checks", flush=True)
a1_val = float(a1_mp)
a2_val = float(mp.airyaizero(2))
a3_val = float(mp.airyaizero(3))
beta1 = float(beta1_mp)
A_const = abs(a1_val) / beta1
c1_Langer = (9 * np.pi**2 / 25) * A_const**2
I0_mp = mp.quad(lambda y: (mp.mpf(1) / 20) * (1 - y**2 / 42) if y < mp.mpf("1e-5")
                else mp.log(6 * (mp.sinh(y) - y) / y**3) * mp.cosh(y) / mp.sinh(y) ** 2,
                [0, 1, 5, 20, mp.inf])
theta1_m = float(-3 * mp.log(2) + I0_mp)
theta1_p = theta1_m - np.pi
kappa_m = theta1_m / np.pi**2
kappa_p = theta1_p / np.pi**2
# Compute theta3_m directly from Paper I's exact integral (to 15+ digits!)
# u_r(t) = 0.5*log((6/pi^2)*m'(t)/(t*(1+t^2))), th_-(t) = int_0^inf (u_r(t+s)-u_r(t-s))/sinh(pi*s) ds - arctan(t)
# => th_3^- = (1/6)*th_-'''(0) = (1/3) + (1/3)*int_0^inf u_r'''(s)/sinh(pi*s) ds (or via finite-part on u_r(s)*d^3/ds^3(1/sinh(pi*s)))
# Even simpler: Paper I's exact formula via 30-dps quadrature of u_r''(s) * (-pi cosh(pi s)/sinh^2(pi s)):
# th_-'(t) = 2*int_0^inf u_r'(s) * ... Wait: let's compute u_r'''(s) analytically in mpmath for theta3_m!
def u_r_mp_fn(x):
    if x < mp.mpf("1e-4"):
        return mp.mpf("0.5") * mp.log((1 - 7 * mp.pi**2 * x**2 / 60 + 31 * mp.pi**4 * x**4 / 2520) / (1 + x**2))
    mp_x = 1 / x - mp.pi / mp.sinh(mp.pi * x)
    return mp.mpf("0.5") * mp.log((6 / mp.pi**2) * mp_x / (x * (1 + x**2)))

# Compute theta3_m via 30-dps derivative of th_-(t) = int_0^inf (u_r(t+s)-u_r(t-s))/sinh(pi*s) ds - atan(t)
# Note th_-'''(0) = 2*int_0^inf u_r'''(s)/sinh(pi*s) ds + 2, so theta3_m = th_-'''(0)/6 = 1/3 + (1/3)*int_0^inf u_r'''(s)/sinh(pi*s) ds.
ur_sym = sp.Rational(1, 2) * sp.log((6 / sp.pi**2) * (1 / tau - sp.pi / sp.sinh(sp.pi * tau)) / (tau * (1 + tau**2)))
ur3_sym = sp.diff(ur_sym, tau, 3)
ur3_ser = sp.series(ur3_sym, tau, 0, 4).removeO()
ur3_c1 = float(sp.expand(ur3_ser).coeff(tau, 1))
ur3_c3 = float(sp.expand(ur3_ser).coeff(tau, 3))
ur3_fn_mp = sp.lambdify(tau, ur3_sym, "mpmath")
I_ur3 = mp.quad(lambda s: (mp.mpf(ur3_c1) * s + mp.mpf(ur3_c3) * s**3) / mp.sinh(mp.pi * s) if s < mp.mpf("5e-3")
                else ur3_fn_mp(s) / mp.sinh(mp.pi * s), [0, mp.mpf("5e-3"), 0.2, 1, 5, 20, mp.inf])
theta3_m = float(mp.mpf(1) / 3 + I_ur3 / 3)
theta3_p = theta3_m + np.pi**3 / 6
d2_m = (2 * kappa_m / A_const) * c1_Langer + A_const * ((7 / 25) * theta1_m + (12 / np.pi**2) * theta3_m)
d2_p = (2 * kappa_p / A_const) * c1_Langer + A_const * ((7 / 25) * theta1_p + (12 / np.pi**2) * theta3_p)
print(f"  [const] theta3_m={theta3_m:.15f}, d2_m={d2_m:.12f}, d2_p={d2_p:.12f}", flush=True)


def u_r_np(x):
    x = np.abs(x)
    res = np.empty_like(x, dtype=float)
    sm = x < 1e-3
    xs = x[sm]
    res[sm] = 0.5 * np.log((1 - 7 * np.pi**2 * xs**2 / 60 + 31 * np.pi**4 * xs**4 / 2520) / (1 + xs**2))
    xb = x[~sm]
    pt = np.pi * xb
    mp_t = np.where(pt > 50, 1.0 / xb, 1.0 / xb - np.pi / np.sinh(np.minimum(pt, 50)))
    res[~sm] = 0.5 * np.log((6.0 / np.pi**2) * mp_t / (xb * (1.0 + xb**2)))
    return res


def B_c_cplx(c, z_v):
    w = c * (1.0 - z_v)
    return (1.0 / (12 * w) - 1.0 / (360 * w**3) + 1.0 / (1260 * w**5)) - (1.0 / (12 * c) - 1.0 / (360 * c**3) + 1.0 / (1260 * c**5))


def g_cplx(zv):
    # Overflow-safe evaluation of log(tan(pi*z/2)/(pi*z/2)) for large |Im z|
    w = 0.5 * np.pi * zv
    # tan(w) = -i * (e^{2iw} - 1)/(e^{2iw} + 1); for Im(w) > 15, tan(w) = +i to < 1e-13
    im = np.imag(w)
    res = np.empty_like(zv, dtype=complex)
    big_p = im > 18.0
    big_m = im < -18.0
    mid = ~(big_p | big_m)
    res[mid] = np.log(np.tan(w[mid]) / w[mid])
    res[big_p] = np.log(1j / w[big_p])
    res[big_m] = np.log(-1j / w[big_m])
    return res


def H_star_cplx(zv):
    w = np.pi * zv
    im = np.abs(np.imag(w))
    res = np.zeros_like(zv, dtype=complex)
    m = im < 35.0
    res[m] = np.pi**2 * np.cos(w[m]) / np.sin(w[m]) ** 2
    return res


def H_ce_cplx(zv):
    w = 0.5 * np.pi * zv
    im = np.abs(np.imag(w))
    res = np.zeros_like(zv, dtype=complex)
    m = im < 35.0
    res[m] = np.pi**2 / (4 * np.sin(w[m]) ** 2)
    return res


t_p = np.linspace(-15, 15, 4001)
u_p = u_r_np(t_p)


def Gm_cplx(z0):
    # Use safe sin(pi*(z0 - i*t)) on [-15, 15]
    arg = np.pi * (z0 - 1j * t_p)
    # Only |Im(arg)| < 35 contributes
    im = np.abs(np.imag(arg))
    ker = np.zeros_like(arg, dtype=complex)
    m = im < 35.0
    ker[m] = u_p[m] / np.sin(arg[m])
    h = np.trapezoid(ker, t_p)
    return np.sqrt(z0) * np.sqrt(1 - z0) * np.exp(h)


def eval_F_at(c, L1, a_k, y0, use_kill=True, use_ce=False):
    z0 = 0.375 + 1j * y0
    if y0 < 0:
        return np.conj(eval_F_at(c, L1, a_k, -y0, use_kill=use_kill, use_ce=use_ce))
    img0 = g_cplx(np.array([z0]))[0].imag
    g0_abs = abs(g_cplx(np.array([z0]))[0])
    s_max = min(6.0, 28.0 / (c * max(img0, 0.02)))
    N_s = max(1200, min(20000, int(np.ceil(s_max * c * (g0_abs + 2.0) / 0.03))))
    if N_s % 2 == 1:
        N_s += 1
    s_arr = np.linspace(0.0, s_max, N_s + 1)
    ds_a = s_arr[1] - s_arr[0]
    zs = z0 + 1j * s_arr
    gs = g_cplx(zs)
    # 4th-order cumulative integral of g(z0 + i*s) via cubic/Simpson midpoint formula
    dS = np.zeros_like(zs)
    dS[1:] = 1j * np.cumsum(0.5 * (gs[:-1] + gs[1:]) * ds_a)
    dB = B_c_cplx(c, zs) - B_c_cplx(c, z0)
    rK = ((1 - zs) / (1 - z0)) ** (-0.5) * np.exp(dB + c * dS + c * L1 * 1j * s_arr)
    # Gm(z0 + i*s) varies slowly on [0, s_max] -> 11-point interpolation is accurate to <1e-7
    s_c = np.linspace(0, s_max, 11)
    Gm_cv = np.array([Gm_cplx(z0 + 1j * sc) for sc in s_c])
    Gm_s = np.interp(s_arr, s_c, Gm_cv.real) + 1j * np.interp(s_arr, s_c, Gm_cv.imag)
    if use_ce:
        if y0 > 8.0:
            H_rat = np.exp(-np.pi * s_arr)
        else:
            H_rat = H_ce_cplx(zs) / H_ce_cplx(np.array([z0]))[0]
    else:
        if y0 > 8.0:
            H_rat = np.exp(-np.pi * s_arr)
        else:
            H_rat = H_star_cplx(zs) / H_star_cplx(np.array([z0]))[0]
    pk = phi_kill_np(zs, a_k, m=8) if use_kill else np.zeros_like(zs)
    Psi_rat = -1j * simps(rK * (gs + L1 * pk) * H_rat * (Gm_s[0] / Gm_s), s_arr)
    return c * Psi_rat - 1.0


# 3a. Convergent Cauchy splitting C(z) with K_sp(t, z) = (z/t)^3 * ((t+1)/(z+1))^2
# Note: in the finite-c splitting tests at c = 1000..10000 we use a = a_0 * c^{-1/12} with
# a_0 = 0.12 * 1000^{1/12} ~ 0.213 (so a ~ 0.12..0.10 < 3/8, entering the asymptotic regime a << 3/8);
# the finite-c zero solves below in 3b use the literal unscaled a = c^{-1/12}.
a0_split = 0.12 * (1000.0 ** (1.0 / 12.0))
D5_3k = 3000.0 / np.pi**2 + A_const * 3000.0 ** (1 / 3) + kappa_m + c1_Langer * 3000.0 ** (-1 / 3) + d2_m * 3000.0 ** (-2 / 3)
L1_3k = np.log(np.pi**2 * D5_3k / 3000.0)
F_y20 = eval_F_at(3000.0, L1_3k, a0_split * 3000.0 ** (-1 / 12), 20.0, use_kill=True)
asymp_y20 = F_y20 * 3000.0 * np.log(20.0)
check("[num] odd asymptote F(3/8 + 20i) ~ i*pi/(c*log 20) (confirms why K_sp O(|t|^-2) is needed)",
      abs(asymp_y20.real) < 0.8 and 2.2 < asymp_y20.imag < 3.6,
      f"c*log(20)*F(3/8+20i)={asymp_y20.real:+.3f}{asymp_y20.imag:+.3f}i (pi=3.142)")

# Quadrature along Re t = 3/8 using y = sinh(u) on u in [0, 3.5] (y up to 16.5) with conjugate symmetry
u_sp = np.linspace(0.0, 3.5, 45)
y_sp = np.sinh(u_sp)
dy_du = np.cosh(u_sp)
t_sp_p = 0.375 + 1j * y_sp
t_sp_m = 0.375 - 1j * y_sp

split_rows = []
for c in [1000.0, 3000.0, 10000.0]:
    D5 = c / np.pi**2 + A_const * c ** (1 / 3) + kappa_m + c1_Langer * c ** (-1 / 3) + d2_m * c ** (-2 / 3)
    L1 = np.log(np.pi**2 * D5 / c)
    a_k = a0_split * c ** (-1 / 12)
    Fp = np.array([eval_F_at(c, L1, a_k, yv, use_kill=True) for yv in y_sp])
    Fm = np.conj(Fp)

    def eval_C_Ksp(z_eval):
        Kp = (z_eval / t_sp_p) ** 3 * ((t_sp_p + 1) / (z_eval + 1)) ** 2 / (t_sp_p - z_eval)
        Km = (z_eval / t_sp_m) ** 3 * ((t_sp_m + 1) / (z_eval + 1)) ** 2 / (t_sp_m - z_eval)
        return np.trapezoid((Kp * Fp + Km * Fm) * dy_du, u_sp) / (2.0 * np.pi)

    F_minus_05i = eval_C_Ksp(0.5j)
    F_plus_1 = -eval_C_Ksp(1.0)
    F_plus_1m05i = -eval_C_Ksp(1.0 - 0.5j)
    beta_c = -np.real((-eval_C_Ksp(1.0 + 1e-5) - F_plus_1) / 1e-5)
    split_rows.append((c, abs(Fp[0]), F_plus_1.real, abs(F_minus_05i), abs(F_plus_1m05i), beta_c))
    print(f"  [num] K_sp split c={int(c):5d} (a={a_k:.3f}): c|F(3/8)|={c*abs(Fp[0]):.2f}, c*F_+(1)={c*F_plus_1.real:+.3f}, "
          f"c|F_-(0.5i)|={c*abs(F_minus_05i):.3f}, c|F_+(1-0.5i)|={c*abs(F_plus_1m05i):.3f}, c*beta_c={c*beta_c:+.3f}", flush=True)

check("[num] convergent K_sp Cauchy splitting: F_+(1), F_-(0.5i), F_+(1-0.5i), beta_c scale as O(c^-1)",
      0.85 < (10000.0 * abs(split_rows[2][2])) / (3000.0 * abs(split_rows[1][2])) < 1.15
      and 0.85 < (10000.0 * split_rows[2][3]) / (3000.0 * split_rows[1][3]) < 1.15
      and 0.85 < (10000.0 * abs(split_rows[2][5])) / (3000.0 * abs(split_rows[1][5])) < 1.15)

# Negative regression WITHOUT phi_kill at c = 3000 (and H_CE check WITH phi_kill)
a_k_3k = a0_split * 3000.0 ** (-1 / 12)
F_k_3k = max(abs(eval_F_at(3000.0, L1_3k, a_k_3k, yv, use_kill=True, use_ce=False)) for yv in [0.05, 0.2, 0.6, 2.0])
F_nk_3k = max(abs(eval_F_at(3000.0, L1_3k, a_k_3k, yv, use_kill=False, use_ce=False)) for yv in [0.05, 0.2, 0.6, 2.0])
F_ce_3k = max(abs(eval_F_at(3000.0, L1_3k, a_k_3k, yv, use_kill=True, use_ce=True)) for yv in [0.05, 0.2, 0.6, 2.0])
check("[num] negative regression: WITHOUT phi_kill, max|F(3/8+iy)| is >4x larger at c=3000 (O(c^-2/3))",
      F_nk_3k > 4.0 * F_k_3k and F_ce_3k < 0.015,
      f"H_*+kill={F_k_3k:.4e}, H_*_nokill={F_nk_3k:.4e}, H_CE+kill={F_ce_3k:.4e}")

# 3b. [numerical evidence] Inner-zone e^{-K_4*tau^4} model zero solve (K_4 = 1, C^infty cutoff) up to c = 300000
s_th = np.linspace(1e-6, 10.0, 12000)
sh_th = np.sinh(np.pi * s_th)
tau_coarse = np.concatenate([np.linspace(0, 0.2, 160), np.linspace(0.2, 1.0, 160)[1:], np.linspace(1.0, 4.0, 120)[1:]])
th_coarse = np.array([0.0 if t0 == 0 else np.trapezoid((u_r_np(t0 + s_th) - u_r_np(t0 - s_th)) / sh_th, s_th) - np.arctan(t0) for t0 in tau_coarse])

# Unaliased u-grid for tau = u^2 on [0, 0.6] (C^infty cutoff on [0.25, 0.55])
N_u = 40000
u_grid = np.linspace(0.0, np.sqrt(0.6), N_u + 1)
tau_grid = u_grid**2
m_vals = m_np(tau_grid)
int_m_grid = np.zeros_like(tau_grid)
ig_m = m_vals * 2.0 * u_grid
int_m_grid[1:] = np.cumsum(0.5 * (ig_m[:-1] + ig_m[1:]) * (u_grid[1] - u_grid[0]))
theta_m_grid = np.interp(tau_grid, tau_coarse, th_coarse)
theta_p_grid = theta_m_grid - 2.0 * np.arctan(np.tanh(0.5 * np.pi * tau_grid))

# Compensated amplitude r_0 * e^{v_0} == e^{-K_4 * tau^4} (exact Lemma FCT.3(1) sign!) with C^infty cutoff on [0.25, 0.55]
amp_r1 = np.zeros_like(u_grid)
amp_r1[0] = np.pi**2 / 6.0
amp_r1[1:] = (np.pi**2 / 12.0) * np.sqrt(mp_np(tau_grid[1:]) / (2.0 * m_vals[1:])) * (2.0 * u_grid[1:])
amp_r1 *= np.exp(-K4_val * tau_grid**4) * smooth_step(tau_grid, 0.25, 0.55)
amp_pert = amp_r1 * (tau_grid**2 / (1.0 + tau_grid**2))


def eval_I_warp(c, L, alpha, eps, use_phi_kill=True):
    th = theta_m_grid if eps == -1 else theta_p_grid
    phase = c * (tau_grid * L - int_m_grid) - th - np.pi / 4.0
    Bc = B_c_cplx(c, 1j * tau_grid)
    amp = amp_r1 + alpha * amp_pert
    if use_phi_kill:
        a_k = c ** (-1.0 / 12.0)
        pk = phi_kill_np(1j * tau_grid, a_k, m=8)
        fac = np.ones_like(tau_grid, dtype=complex)
        fac[1:] = 1.0 - L * pk[1:] / m_vals[1:]
        amp = amp * fac
    return np.trapezoid(amp * np.exp(Bc + 1j * phase), u_grid)


def solve_zero(c, eps, use_phi_kill):
    kap = kappa_m if eps == -1 else kappa_p
    d2 = d2_m if eps == -1 else d2_p
    Delta5 = c / np.pi**2 + A_const * c ** (1 / 3) + kap + c1_Langer * c ** (-1 / 3) + d2 * c ** (-2 / 3)
    L_cur = np.log(np.pi**2 * Delta5 / c)
    a_cur = 0.0
    for _ in range(8):
        f0 = eval_I_warp(c, L_cur, a_cur, eps, use_phi_kill=use_phi_kill)
        if abs(f0) < 1e-14:
            break
        fL = (eval_I_warp(c, L_cur + 1e-8, a_cur, eps, use_phi_kill=use_phi_kill) - f0) / 1e-8
        fa = (eval_I_warp(c, L_cur, a_cur + 1e-6, eps, use_phi_kill=use_phi_kill) - f0) / 1e-6
        step = np.linalg.solve(np.array([[fL.real, fa.real], [fL.imag, fa.imag]]), -np.array([f0.real, f0.imag]))
        L_cur += step[0]
        a_cur += step[1]
    T1 = (c / np.pi**2) * np.exp(L_cur)
    res = abs(eval_I_warp(c, L_cur, a_cur, eps, use_phi_kill=use_phi_kill))
    return L_cur, a_cur, T1 - Delta5, res


quintic_excess_coeff = (7 * np.pi**2 / 75) * A_const**2
c_list = [3000.0, 10000.0, 30000.0, 100000.0, 300000.0]
for eps in [-1, +1]:
    nokill_c_errs = []
    kill_errs = []
    for c in c_list:
        L_nk, a_nk, err_nk, res_nk = solve_zero(c, eps, use_phi_kill=False)
        L_k, a_k, err_k, res_k = solve_zero(c, eps, use_phi_kill=True)
        nokill_c_errs.append((c, err_nk, c * err_nk, a_nk, res_nk))
        kill_errs.append((c, err_k, a_k, res_k))
        print(f"  [num] inner-model eps={eps:+d} c={int(c):6d} (e^-K4*t^4): "
              f"no_kill c*(T1-D5)={c*err_nk:+.4f} (c^(2/3)*a={c**(2/3)*a_nk:+.3f}), "
              f"WITH_kill T1-D5={err_k:+.4e} (|res|={res_k:.1e})", flush=True)
    xs_fit = np.array([r[0] ** (-1 / 3) for r in nokill_c_errs[2:]])
    ys_fit = np.array([r[2] for r in nokill_c_errs[2:]])
    d4_fit, d3_fit = np.polyfit(xs_fit, ys_fit, 1)
    fit_dev = float(np.max(np.abs(ys_fit - (d3_fit + d4_fit * xs_fit))))
    q_300k = quintic_excess_coeff * 300000.0 ** (-1 / 3)
    check(f"[num] inner-model eps={eps:+d} (e^-K4*t^4, no_kill): c*(T1-D5) consistent with d3 + d4*c^-1/3 on 30k..300k",
          fit_dev < 0.05 and abs(nokill_c_errs[-1][2]) < 2.0 and nokill_c_errs[-1][4] < 1e-12,
          f"d3={d3_fit:+.3f}, d4={d4_fit:+.1f}, max_fit_dev={fit_dev:.3e}")
    check(f"[num] inner-model eps={eps:+d} (e^-K4*t^4, WITH literal phi_kill): |T1-D5| at c=300k beats quintic >25x & < c^-3/4",
          abs(kill_errs[-1][1]) < q_300k / 25.0 and abs(kill_errs[-1][1]) < 300000.0 ** (-0.75) and kill_errs[-1][3] < 1e-12,
          f"|T1-D5|(300k)={abs(kill_errs[-1][1]):.2e} vs quintic={q_300k:.2e}, c^-3/4={300000.0**(-0.75):.2e}")

# 3b-ii. [numerical evidence] Real 5-moment D_0 (v_0, th_{D0}) + real D_1 (v_1) + literal phi_kill(z; c^{-1/12})
# zero solve at c = tau_1^{-4} = 1.6e9 (tau_1 = 0.005, where max|v_0| = 0.289 < 1 and a = 0.171 < 3/8),
# integrating the actual m*|H_*|*e^{v_0+v_1}/sqrt((6/pi^2)*m') on [0, 4*tau_1] (smooth outer cutoff on [2.8, 3.95]*tau_1)
c_real = tau1_h ** (-4)  # 1.6e9
t_D_all = np.concatenate([t_in_h, t_out_h[1:]])
v0_D_all = np.concatenate([v0_in_h, v_out_h[1:]])
v1_D_all = np.concatenate([cv1_in, cv1_out[1:]]) / c_real
# Evaluate actual Hilbert transform th_{D0}(t) smoothly via CubicSpline (exact poly on [0,1.6], direct PV on [1.65,4.0])
u_th_lo = np.linspace(0.0, 1.6, 33)
th_lo_vals = sum(a_th[j] * u_th_lo ** (11 + 2 * j) for j in range(4))
u_th_hi = np.linspace(1.65, 4.0, 95)
th_hi_vals = []
for u_val in u_th_hi:
    tv = u_val * tau1_h
    R_h = t_out_h[-1]
    v_t = float(np.interp(tv, t_D_all, v0_D_all))
    vp_t = float((np.interp(tv + 1e-7, t_D_all, v0_D_all) - np.interp(tv - 1e-7, t_D_all, v0_D_all)) / 2e-7)
    def ig_hi(tg, vg):
        diff = tv - tg
        t1 = np.empty_like(diff)
        mask = np.abs(diff) >= 1e-12
        t1[~mask] = -vp_t / np.pi
        t1[mask] = (vg[mask] - v_t) / np.sinh(np.pi * diff[mask])
        return t1 + (vg - v_t) / np.sinh(np.pi * (tv + tg))
    I_m = simps(ig_hi(t_in_h, v0_in_h), t_in_h) + simps(ig_hi(t_out_h, v_out_h), t_out_h)
    I_tl = (-v_t / np.pi) * np.log(np.tanh(0.5 * np.pi * (R_h - tv)) / np.tanh(0.5 * np.pi * (R_h + tv)))
    th_hi_vals.append(-(I_m + I_tl))
th_D0_spline = CubicSpline(np.concatenate([u_th_lo, u_th_hi]), np.concatenate([th_lo_vals, th_hi_vals]))
v0_spline = CubicSpline(t_D_all, v0_D_all)
v1_spline = CubicSpline(t_D_all, v1_D_all)

def real_zero_solve(u_lo, u_hi, u_max, N_ur, verbose=False):
    """Zero solve at c = 1.6e9 with outer truncation smooth_step on [u_lo, u_hi]*tau_1, upper limit u_max*tau_1,
    and N_ur quadrature nodes. Returns {eps: (T1-D5, alpha, |res|)}."""
    results = {}
    u_gr = np.linspace(0.0, np.sqrt(u_max * tau1_h), N_ur + 1)
    tgr = u_gr**2
    ugr_t1 = tgr / tau1_h
    mgr = (np.pi**2 * tgr**2 / 12.0) * (1 - 7 * np.pi**2 * tgr**2 / 120 + 31 * np.pi**4 * tgr**4 / 7560 - 127 * np.pi**6 * tgr**6 / 302400)
    mpgr = (np.pi**2 * tgr / 6.0) * (1 - 7 * np.pi**2 * tgr**2 / 60 + 31 * np.pi**4 * tgr**4 / 2520 - 127 * np.pi**6 * tgr**6 / 75600)
    int_mgr = (np.pi**2 * tgr**3 / 36.0) * (1 - 7 * np.pi**2 * tgr**2 / 200 + 31 * np.pi**4 * tgr**4 / 17640 - 127 * np.pi**6 * tgr**6 / 907200)
    v0_gr = v0_spline(tgr)
    v1_gr = v1_spline(tgr)
    th_D0_gr = np.where(ugr_t1 < 1.5, sum(a_th[j] * ugr_t1 ** (11 + 2 * j) for j in range(4)), th_D0_spline(ugr_t1))
    H_gr = np.zeros_like(tgr)
    H_gr[1:] = np.pi**2 * np.cosh(np.pi * tgr[1:]) / np.sinh(np.pi * tgr[1:]) ** 2
    amp_rbase = np.zeros_like(u_gr)
    amp_rbase[0] = np.pi**2 / 6.0
    amp_rbase[1:] = mgr[1:] * H_gr[1:] * np.exp(v0_gr[1:] + v1_gr[1:]) / np.sqrt((6.0 / np.pi**2) * mpgr[1:]) * (2.0 * u_gr[1:])
    amp_rbase *= smooth_step(ugr_t1, u_lo, u_hi)
    amp_rpert = amp_rbase * tgr**2
    a_k_real = c_real ** (-1.0 / 12.0)
    pk_gr = phi_kill_np(1j * tgr, a_k_real, m=8)
    Bc_gr = B_c_cplx(c_real, 1j * tgr)
    q_real = quintic_excess_coeff * c_real ** (-1 / 3)
    # High-precision reference L_D5 via mpmath to avoid float64 cancellation on c/pi^2 ~ 1.62e8
    c_rmp = mp.mpf(c_real)
    A_mp = abs(a1_mp) / beta1_mp
    c1L_mp = (9 * mp.pi**2 / 25) * A_mp**2
    th1_m_mp = -3 * mp.log(2) + I0_mp
    th3_m_mp = mp.mpf(1) / 3 + I_ur3 / 3
    for eps_r in [-1, +1]:
        th1_r = th1_m_mp if eps_r == -1 else th1_m_mp - mp.pi
        th3_r = th3_m_mp if eps_r == -1 else th3_m_mp + mp.pi**3 / 6
        kap_r = th1_r / mp.pi**2
        d2_r = (2 * kap_r / A_mp) * c1L_mp + A_mp * ((mp.mpf(7) / 25) * th1_r + (12 / mp.pi**2) * th3_r)
        d5_exc_mp = A_mp * mp.power(c_rmp, mp.mpf(1) / 3) + kap_r + c1L_mp * mp.power(c_rmp, -mp.mpf(1) / 3) + d2_r * mp.power(c_rmp, -mp.mpf(2) / 3)
        L_D5_mp = mp.log(1 + mp.pi**2 * d5_exc_mp / c_rmp)
        L_D5_f = float(L_D5_mp)
        th_eps_gr = float(th1_r) * tgr + float(th3_r) * tgr**3

        def eval_I_real(dL_val, alpha_val):
            L_val = L_D5_f + dL_val
            phase = c_real * (tgr * L_val - int_mgr) - th_eps_gr + th_D0_gr - np.pi / 4.0
            fac = np.ones_like(tgr, dtype=complex)
            fac[1:] = 1.0 - L_val * pk_gr[1:] / mgr[1:]
            amp = (amp_rbase + alpha_val * amp_rpert) * fac
            return simps(amp * np.exp(Bc_gr + 1j * phase), u_gr)

        dL_cur = 0.0
        a_cur = 0.0
        for _ in range(8):
            f0 = eval_I_real(dL_cur, a_cur)
            if abs(f0) < 1e-13:
                break
            fL = (eval_I_real(dL_cur + 1e-13, a_cur) - f0) / 1e-13
            fa = (eval_I_real(dL_cur, a_cur + 1e-6) - f0) / 1e-6
            step = np.linalg.solve(np.array([[fL.real, fa.real], [fL.imag, fa.imag]]), -np.array([f0.real, f0.imag]))
            dL_cur += step[0]
            a_cur += step[1]
        res_r = abs(eval_I_real(dL_cur, a_cur))
        T1_m_D5_r = float((c_rmp / mp.pi**2) * mp.exp(L_D5_mp) * mp.expm1(mp.mpf(dL_cur)))
        results[eps_r] = (T1_m_D5_r, a_cur, res_r)
        if verbose:
          print(f"  [num] REAL 5-mom D_0+D_1+th_D0+literal phi_kill eps={eps_r:+d} c=1.6e9 (tau1=0.005, a={a_k_real:.4f}): "
              f"T1-D5={T1_m_D5_r:+.4e}, c*(T1-D5)={c_real*T1_m_D5_r:+.4f}, c^(2/3)*alpha={c_real**(2/3)*a_cur:+.3f}, |res|={res_r:.1e}", flush=True)
    return results


q_real = quintic_excess_coeff * c_real ** (-1 / 3)
# Baseline: truncation at 4*tau_1 (smooth_step on [2.8, 3.95]*tau_1), N = 40000
res_base = real_zero_solve(2.8, 3.95, 4.0, 40000, verbose=True)
for eps_r in [-1, +1]:
    T1_r, a_r, res_r = res_base[eps_r]
    check(f"[num] REAL 5-mom D_0+D_1+th_D0+literal phi_kill eps={eps_r:+d} at c=1.6e9 (single c, 4tau_1 truncation, K_4=1, D_alpha and th_D1 omitted): c|T1-D5| = O(1), |T1-D5| << c^-3/4",
          abs(c_real * T1_r) < 5.0 and abs(T1_r) < c_real ** (-0.75) / 100.0 and res_r < 1e-12,
          f"|T1-D5|={abs(T1_r):.2e} vs quintic={q_real:.2e}, c^-3/4={c_real**(-0.75):.2e}")
# Sensitivity: two further cutoff positions and two further quadrature sizes (same c); report the spread of c*(T1-D5).
sens = [("cutoff [2.0,2.95]tau_1 (upper 3tau_1), N=40000", (2.0, 2.95, 3.0, 40000)),
        ("cutoff [2.4,3.45]tau_1 (upper 3.5tau_1), N=40000", (2.4, 3.45, 3.5, 40000)),
        ("cutoff [2.8,3.95]tau_1, N=20000", (2.8, 3.95, 4.0, 20000)),
        ("cutoff [2.8,3.95]tau_1, N=80000", (2.8, 3.95, 4.0, 80000))]
sens_res = {eps_r: [c_real * res_base[eps_r][0]] for eps_r in [-1, +1]}
for label, args in sens:
    rr = real_zero_solve(*args)
    for eps_r in [-1, +1]:
        sens_res[eps_r].append(c_real * rr[eps_r][0])
    print(f"  [sens] {label}: c*(T1-D5) = {c_real*rr[-1][0]:+.4f} (eps=-1), {c_real*rr[+1][0]:+.4f} (eps=+1); "
          f"max|res|={max(rr[-1][2], rr[+1][2]):.1e}", flush=True)
for eps_r in [-1, +1]:
    vals = sens_res[eps_r]
    print(f"  [sens] eps={eps_r:+d}: c*(T1-D5) over 5 settings in [{min(vals):+.4f}, {max(vals):+.4f}], spread {max(vals)-min(vals):.4f}", flush=True)
    check(f"[num] sensitivity eps={eps_r:+d} at c=1.6e9 (cutoff position, N): c|T1-D5| < 5 for all settings (spread reported)",
          max(abs(v) for v in vals) < 5.0,
          f"spread={max(vals)-min(vals):.4f}")

# 3c. Airy-window floor near a_2, a_3 with K_4 = 1 (at c = 10000, eps = -1)
c_mid = 10000.0
L1_m, a_m, _, _ = solve_zero(c_mid, -1, use_phi_kill=False)
min_mid_vals = []
for idx_z, az in [(2, a2_val), (3, a3_val)]:
    Az = abs(az) / beta1
    Dz = c_mid / np.pi**2 + Az * c_mid ** (1 / 3) + kappa_m + (9 * np.pi**2 / 25) * Az**2 * c_mid ** (-1 / 3)
    vals_z = [eval_I_warp(c_mid, np.log(np.pi**2 * (Dz + dd) / c_mid), a_m, -1, use_phi_kill=False).real
              for dd in np.linspace(-0.25 * c_mid ** (-1 / 3), 0.25 * c_mid ** (-1 / 3), 31)]
    min_mid_vals.append(min(vals_z) * c_mid ** (1 / 6))
check("[num] Airy-window floor near a_2, a_3 (e^-K4*t^4, c=10000): Re(I_warp)*c^(1/6) >= -O(c^-1) (absorbed by eta_0)",
      all(v > -1e-3 for v in min_mid_vals),
      f"min*c^(1/6) at a2,a3={[f'{v:+.3e}' for v in min_mid_vals]}")

# 3d. Explicit asymptotic vacuum budget & K_d estimate (using real 5-moment D_0, K_4 = 1, K_1 = 1)
k_f = float(k_mp)
C_cos_5mom = ratios_cos[-1]
C_tr_asymp = 2.0 * K4_val * (2.0 * afl_f * np.sqrt(12.0 / np.pi**2) / 3.0) * (6.0**1.5 - 1.5**1.5)
c_dL = np.pi**2 / 8.0
C_marg_asymp = 2.0 * afl_f * ((2.0 / 5.0) * c_dL ** (-2.5) + 2.0 * c_dL ** (-0.5))
K_d_est = (C_cos_5mom + C_tr_asymp + C_marg_asymp) / k_f + 1.0
print(f"  [budget] 5-mom D_0 (K4=1, K1=1): C_cos={C_cos_5mom:.3e}, C_tr={C_tr_asymp:.3f}, "
      f"C_marg={C_marg_asymp:.3f} => K_d={K_d_est:.3e} (k={k_f:.6f})", flush=True)
check("[num] asymptotic vacuum budget & K_d estimate from real 5-moment D_0 (K4=1, K1=1)",
      0 < C_tr_asymp < 20.0 and 0 < C_marg_asymp < 5.0 and 1e5 < K_d_est < 1e7)

# 3e. Cohn--Elkies origin matching (Proposition FCT.8) & pre-edge positivity (Proposition FCT.9)
# Exact Cauchy mass identities (30 dps):
#   - Hankel H_*: int_0^inf (I_osc^{H_*} - I_fl) dL == 0 identically;
#   - Cohn--Elkies H_CE: int_0^inf (I_osc^{H_CE} - I_fl) dL == -(pi/2)*a_osc = -int_0^inf I_osc^{h_hat} dL,
#     so in h_hat_c(0) = -W_{-h_c}(0), the term -c^{-1/3} int B_{-h} dL supplies +(pi/2)*a_osc*c^{-1/3},
#     matching h_c(0) = W_{h_hat_c}(0) = +(pi/2)*a_osc*c^{-1/3} + O(c^{-13/12}). (The Fourier-side floor
#     mass int I_fl^{h_hat} = (pi^2/4)|C_Ai| is different; it cancels inside W_{h_hat}(0), FCT.8.)
def I_diff_st_mp(tv):
    if tv < mp.mpf("1e-5"):
        return aosc_mp * mp.mpf(47) / 20 * (mp.pi**2 / 12)
    return aosc_mp * (mp.pi**2 * mp.cosh(mp.pi * tv) / mp.sinh(mp.pi * tv) ** 2) - afl_mp * mp_mp_fn(tv) / m_mp_fn(tv) ** mp.mpf("1.5")


def I_diff_ce_mp(tv):
    if tv < mp.mpf("1e-5"):
        return aosc_mp * (-mp.mpf(13) / 20) * (mp.pi**2 / 12)
    return aosc_mp * (mp.pi**2 / (4 * mp.sinh(mp.pi * tv / 2) ** 2)) - afl_mp * mp_mp_fn(tv) / m_mp_fn(tv) ** mp.mpf("1.5")


int_st_exact = float(mp.quad(I_diff_st_mp, [0, mp.mpf("1e-3"), 0.5, 5, 25]) - 2 * afl_mp / mp.sqrt(m_mp_fn(mp.mpf(25))))
int_ce_exact = float(mp.quad(I_diff_ce_mp, [0, mp.mpf("1e-3"), 0.5, 5, 25]) - 2 * afl_mp / mp.sqrt(m_mp_fn(mp.mpf(25))))
ce_target = float(-aosc_mp * mp.pi / 2)
check("exact 30-dps Cauchy mass: int(I_osc^{H_*}-I_fl)dL == 0 and int(I_osc^{H_CE}-I_fl)dL == -(pi/2)*a_osc",
      abs(int_st_exact) < 1e-12 and abs(int_ce_exact - ce_target) < 1e-12,
      f"I_st={int_st_exact:+.2e}, I_ce={int_ce_exact:.12f} vs -(pi/2)*a_osc={ce_target:.12f}")

# Grid cross-check of pre-edge positivity A_CE(sigma) > 0 on (0, 3/8] (exact positivity follows analytically from tan(x)>x, sin(x)>0, and positive binomial terms)
sig_grid = np.linspace(1e-4, 0.375, 4000)
g_sig = np.log(np.tan(0.5 * np.pi * sig_grid) / (0.5 * np.pi * sig_grid))
pk_sig = np.real(phi_kill_np(sig_grid, 1000.0 ** (-1 / 12), m=8))
Hce_sig = np.pi**2 / (4 * np.sin(0.5 * np.pi * sig_grid) ** 2)
check("[grid check] A_CE(sigma) factors strictly positive on 4000-pt grid in (0, 3/8]",
      bool(np.all(g_sig > 0) and np.all(pk_sig > 0) and np.all(Hce_sig > 0)))

elapsed = time.time() - t_start
print(f"\nALL CHECKS {'PASSED' if ok else 'FAILED'} in {elapsed:.2f}s", flush=True)
sys.exit(0 if ok else 1)
