#!/usr/bin/env python3
"""Verifier for a research note (Item I.4).

Checks:
  [1] Exact SymPy algebraic identities: Langer inversion, c1^Langer = (9*pi^2/25)*A^2,
      CFU phase-shift coefficients psi_0^eps and gamma_0^eps = -(7/25)*theta_1^eps - (12/pi^2)*theta_3^eps,
      subleading amplitude constant Q_0 = -(7/200)*(18*pi^2)^(1/3), and residue integral for c_{3,1t2}.
  [2] Elementary integral identities J_1 = -log(2), a_{1t2} = 1 - 2*log(2),
      and c_{3,1t2} = zeta(3)/2 - 1/3 (high-precision 40-dps cross-check).
  [3] High-precision values (45 dps) of I_0, theta_1^pm, theta_3^pm, kappa_pm, c1^Langer, d_2^{*,pm},
      the exact sign split kappa_+ - kappa_- = -1/pi < -2/pi^2, large-tau phase limits,
      the Boas-kernel phase-alignment congruences (mod 1) at E_8 / Cohn--Goncalves / Leech, the simplified
      d_2^{*,eps} = A*(pi^2*kappa_eps + 12*theta_3^eps/pi^2), and the density prefactor e^{pi^2 kappa_-} = e^{I_0}/8
      with a Stirling check of the Cohn--Elkies volume expansion.
  [4] Exact strip Cauchy duality identity and exact Hankel--Gaussian modular identity
      F(x) = eps * (-i*x)^(-c) * F(-1/x) on explicit Laguerre eigenfunctions,
      each paired with wrong-parity negative regressions.
  [5] Exact complex Airy integral identities (ct:airy-id1)--(ct:airy-id2), outer-band -sin phase
      check (ct:K-outer), strengthened Boas contour-shift inequality (ct:S0-ineq) across tau >= 3*tau0/2,
      and single-seed ratio r(tau0) plus damping lower bound Delta kappa_damp.
  [6] [numerical evidence only] Laguerre LP upper estimates T_LP at c = 12, 24, 48 (positivity grid factors 4 and 8,
      with grid-refinement consistency checks) and high-c first-node check.
"""
import sys
import sympy as sp
import mpmath as mp
import numpy as np
from scipy.integrate import quad as sp_quad, cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, linprog

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" " + info if info else ""), flush=True)


# =========================================================================
# [1] Exact SymPy Langer, CFU, Q_0, and residue algebra
# =========================================================================
print("== [1] Exact SymPy Langer, CFU, Q_0, and residue algebra")
u, tau, s, t, q, c, th1, th3 = sp.symbols("u tau s t q c th1 th3", positive=True)
m_ser = sp.series(sp.log((sp.pi * u / 2) / sp.tanh(sp.pi * u / 2)), u, 0, 9).removeO()
m_prime_ser = sp.diff(m_ser, u)
int_m = sp.integrate(m_ser, (u, 0, tau))

c3_sym, c5_sym = sp.symbols("c3 c5")
L_t = sp.pi**2 * t**2 / 12
eq_tau = sp.series(m_ser.subs(u, t + c3_sym * t**3 + c5_sym * t**5) - L_t, t, 0, 7).removeO()
poly_tau = sp.Poly(eq_tau, t)
sol_tau = sp.solve([poly_tau.nth(4), poly_tau.nth(6)], [c3_sym, c5_sym], dict=True)[0]
tau0_t = (t + c3_sym * t**3 + c5_sym * t**5).subs(sol_tau)
check("exact: c3 = 7*pi^2/240", sp.simplify(sol_tau[c3_sym] - 7 * sp.pi**2 / 240) == 0)

Phi_sadd = sp.series(tau0_t * L_t - int_m.subs(tau, tau0_t), t, 0, 8).removeO()
neg_a = sp.series((sp.Rational(3, 2) * Phi_sadd) ** sp.Rational(2, 3), t, 0, 7).removeO()

d1_sym, d2_sym = sp.symbols("d1 d2")
neg_a_norm = sp.simplify(neg_a / (sp.pi**2 / 12) ** sp.Rational(2, 3))
t2_ans = q * (1 + d1_sym * q + d2_sym * q**2)
eq_q = sp.series(neg_a_norm.subs(t, sp.sqrt(t2_ans)) - q, q, 0, 4).removeO()
poly_q = sp.Poly(eq_q, q)
sol_q = sp.solve([poly_q.nth(2), poly_q.nth(3)], [d1_sym, d2_sym], dict=True)[0]
t2_q = t2_ans.subs(sol_q)
xi_q = sp.series(sp.exp(sp.pi**2 * t2_q / 12) / sp.pi**2, q, 0, 4).removeO()

v = sp.Symbol("v", positive=True)
beta1_sym = (sp.pi**2 * sp.sqrt(3)) ** sp.Rational(2, 3)
q_v = (24 / sp.pi**2) ** sp.Rational(2, 3) * c ** (-sp.Rational(2, 3)) * v
c_xi_v = sp.expand(c * xi_q.subs(q, q_v))
coeff_v1 = sp.simplify(c_xi_v.coeff(v, 1) * c ** (-sp.Rational(1, 3)) * beta1_sym)
coeff_v2 = sp.simplify(c_xi_v.coeff(v, 2) * c ** sp.Rational(1, 3) * beta1_sym**2)
check("exact: linear Langer slope = 1/beta_1", sp.simplify(coeff_v1 - 1) == 0)
check("exact: c1^Langer / A^2 = 9*pi^2/25", sp.simplify(coeff_v2 - 9 * sp.pi**2 / 25) == 0)

psi_t = sp.series((th1 * tau0_t + th3 * tau0_t**3) / sp.sqrt(neg_a), t, 0, 5).removeO()
psi_q = sp.series(sp.simplify(psi_t.subs(t**2, t2_q)), q, 0, 2).removeO()
psi0 = sp.simplify(psi_q.subs(q, 0))
gamma0 = sp.simplify(-sp.diff(psi_q, q).subs(q, 0) * (12 / sp.pi**2) ** sp.Rational(2, 3))
check("exact: constant term 2^(-2/3)*psi0/beta_1 = theta_1/pi^2",
      sp.simplify(2 ** (-sp.Rational(2, 3)) * psi0 / beta1_sym - th1 / sp.pi**2) == 0)
check("exact: gamma_0 = -(7/25)*theta_1 - (12/pi^2)*theta_3",
      sp.simplify(gamma0 + (sp.Rational(7, 25) * th1 + 12 / sp.pi**2 * th3)) == 0)

k2_sym = sp.Symbol("k2")
kappa0_sym = (12 / sp.pi**2) ** sp.Rational(1, 3)
eq_a0 = sp.series(int_m.subs(tau, kappa0_sym * s * (1 + k2_sym * s**2)) - s**3 / 3, s, 0, 6).removeO()
k2_val = sp.solve(sp.Poly(eq_a0, s).nth(5), k2_sym)[0]
tau_a0 = kappa0_sym * s * (1 + k2_val * s**2)
M_a0 = sp.series(sp.sqrt(m_prime_ser.subs(u, tau_a0) / (2 * s)) * sp.diff(tau_a0, s), s, 0, 4).removeO()
Q0_sym = sp.simplify(sp.Poly(M_a0, s).nth(2))
check("exact: Q_0 = -(7/200)*(18*pi^2)^(1/3)",
      sp.simplify(Q0_sym + sp.Rational(7, 200) * (18 * sp.pi**2) ** sp.Rational(1, 3)) == 0)

n_sym = sp.Symbol("n", integer=True, positive=True)
integrand_n = t**2 * (6 - 2 * t**2) / ((1 + t**2) ** 3 * (t**2 + n_sym**2))
int_res = sp.simplify(sp.pi * sp.I * (sp.residue(integrand_n, t, sp.I * n_sym) + sp.residue(integrand_n, t, sp.I)))
check("exact: residue integral int_0^infty t^2(6-2t^2)/((1+t^2)^3(t^2+n^2)) dt = pi/(n+1)^3",
      sp.simplify(int_res - sp.pi / (n_sym + 1) ** 3) == 0)

# =========================================================================
# [2] Elementary integral identities (45 dps)
# =========================================================================
mp.mp.dps = 50
print("\n== [2] Elementary integral identities (50 dps)")


def I_ysinh_integrand(y):
    if y < mp.mpf("1e-5"):
        return (-mp.mpf(1) / 6 + y**2 / 180 - y**4 / 2835) * (1 + y**2 / 6 - 7 * y**4 / 360)
    return mp.log(y / mp.sinh(y)) * mp.cosh(y) / mp.sinh(y) ** 2


I_ysinh = mp.quad(I_ysinh_integrand, [0, mp.mpf("0.5"), 2, 10, mp.inf])
check("J_1 = -log 2", abs(I_ysinh + mp.log(2)) < mp.mpf("1e-25"), f"err={mp.nstr(abs(I_ysinh + mp.log(2)), 4)}")


def a1t2_integrand(x):
    if x < mp.mpf("1e-5"):
        return (1 - x**2 / 2 + x**4 / 3) * (1 + (mp.pi * x) ** 2 / 6) / mp.pi**2
    return mp.log(1 + x**2) * mp.cosh(mp.pi * x) / mp.sinh(mp.pi * x) ** 2


a_1t2 = -mp.pi * mp.quad(a1t2_integrand, [0, mp.mpf("0.5"), 2, 10, mp.inf])
check("a_{1t2} = 1 - 2 log 2", abs(a_1t2 - (1 - 2 * mp.log(2))) < mp.mpf("1e-25"),
      f"err={mp.nstr(abs(a_1t2 - (1 - 2 * mp.log(2))), 4)}")


def c3_1t2_integrand(x):
    if x < mp.mpf("1e-5"):
        return (3 + x**2) / (1 + x**2) ** 2 * (1 + (mp.pi * x) ** 2 / 6) / mp.pi**2
    return (3 * x**2 + x**4) / (1 + x**2) ** 2 * mp.cosh(mp.pi * x) / mp.sinh(mp.pi * x) ** 2


c3_1t2 = (mp.pi / 3) * mp.quad(c3_1t2_integrand, [0, mp.mpf("0.5"), 2, 10, mp.inf])
check("c_{3,1t2} = zeta(3)/2 - 1/3", abs(c3_1t2 - (mp.zeta(3) / 2 - mp.mpf(1) / 3)) < mp.mpf("1e-25"),
      f"err={mp.nstr(abs(c3_1t2 - (mp.zeta(3) / 2 - mp.mpf(1) / 3)), 4)}")

# =========================================================================
# [3] High-precision five-term constants, sign split, and large-tau phases
# =========================================================================
print("\n== [3] Five-term constants (45 dps), sign split, and large-tau phase limits")


def m_func(x):
    if x < mp.mpf("1e-8"):
        return mp.pi**2 * x**2 / 12 * (1 - 7 * mp.pi**2 * x**2 / 120 + 31 * mp.pi**4 * x**4 / 7560)
    return mp.log((mp.pi * x / 2) / mp.tanh(mp.pi * x / 2))


def m_prime(x):
    if x < mp.mpf("1e-10"):
        return mp.pi**2 * x / 6 * (1 - 7 * mp.pi**2 * x**2 / 60 + 31 * mp.pi**4 * x**4 / 2520)
    return 1 / x - mp.pi / mp.sinh(mp.pi * x)


def u_r(x):
    x = abs(x)
    if x < mp.mpf("1e-10"):
        y2 = (mp.pi * x) ** 2
        return mp.mpf("0.5") * (-7 * y2 / 60 + mp.mpf(277) / 50400 * y2**2 - x**2 + x**4 / 2)
    return mp.mpf("0.5") * mp.log((6 / mp.pi**2) * m_prime(x) / (x * (1 + x**2)))


def u_r_over_sinh2(x):
    if x < mp.mpf("1e-10"):
        y2 = (mp.pi * x) ** 2
        u_div_x2 = mp.mpf("0.5") * (-7 * mp.pi**2 / 60 - 1 + (mp.mpf(277) / 50400 * mp.pi**4 + mp.mpf("0.5")) * x**2)
        return u_div_x2 * (1 + y2 / 6) / mp.pi**2
    return u_r(x) * mp.cosh(mp.pi * x) / mp.sinh(mp.pi * x) ** 2


def u_r_d2_diff_over_sinh2(x):
    u2 = -mp.mpf("0.5") - 7 * mp.pi**2 / 120
    if x < mp.mpf("1e-4"):
        u4 = mp.mpf(277) / 100800 * mp.pi**4 + mp.mpf(1) / 4
        u6 = -mp.mpf(6781) / 54432000 * mp.pi**6 - mp.mpf(1) / 6
        return (12 * u4 + 30 * u6 * x**2) * (x**2 * mp.cosh(mp.pi * x) / mp.sinh(mp.pi * x) ** 2)
    y = mp.pi * x
    sh, ch = mp.sinh(y), mp.cosh(y)
    mp1 = 1 / x - mp.pi / sh
    mp2 = -1 / x**2 + mp.pi**2 * ch / sh**2
    mp3 = 2 / x**3 - mp.pi**3 * (1 + ch**2) / sh**3
    d2 = mp.mpf("0.5") * ((mp3 * mp1 - mp2**2) / mp1**2 + 1 / x**2 - 2 * (1 - x**2) / (1 + x**2) ** 2)
    return (d2 - 2 * u2) * ch / sh**2


def I0_integrand(y):
    if y < mp.mpf("1e-10"):
        y2 = y * y
        val = y2 / 20 - y2**2 / 1680 + y2**3 / 90720
        return (val / y2) * (y2 * mp.cosh(y) / mp.sinh(y) ** 2)
    return mp.log(6 * (mp.sinh(y) - y) / y**3) * mp.cosh(y) / mp.sinh(y) ** 2


I0 = mp.quad(I0_integrand, [0, mp.mpf("0.2"), 1, 3, 10, 30, mp.inf])
alpha0_direct = 2 * mp.pi * mp.quad(u_r_over_sinh2, [0, mp.mpf("0.2"), 1, 3, 10, 30, mp.inf])
alpha0_closed = 1 - 3 * mp.log(2) + I0
check("h'(0) = 1 - 3 log 2 + I_0", abs(alpha0_direct - alpha0_closed) < mp.mpf("1e-22"),
      f"err={mp.nstr(abs(alpha0_direct - alpha0_closed), 4)}")

theta1_minus = -3 * mp.log(2) + I0
theta1_plus = theta1_minus - mp.pi
c3h = (mp.pi / 3) * mp.quad(u_r_d2_diff_over_sinh2, [0, mp.mpf("0.2"), 1, 3, 10, 30, mp.inf])
theta3_minus = c3h + mp.mpf(1) / 3
theta3_plus = theta3_minus + mp.pi**3 / 6

a1 = mp.airyaizero(1)
beta1 = mp.power(mp.pi**2 * mp.sqrt(3), mp.mpf(2) / 3)
A_opt = abs(a1) / beta1
c1_Langer = (9 * mp.pi**2 / 25) * A_opt**2
kappa_minus = theta1_minus / mp.pi**2
kappa_plus = theta1_plus / mp.pi**2
d2_minus = (2 * kappa_minus / A_opt) * c1_Langer + A_opt * (mp.mpf(7) / 25 * theta1_minus + 12 / mp.pi**2 * theta3_minus)
d2_plus = (2 * kappa_plus / A_opt) * c1_Langer + A_opt * (mp.mpf(7) / 25 * theta1_plus + 12 / mp.pi**2 * theta3_plus)

check("sign split kappa_+ - kappa_- = -1/pi < -2/pi^2",
      abs((kappa_plus - kappa_minus) + 1 / mp.pi) < mp.mpf("1e-35") and (kappa_plus - kappa_minus) < -2 / mp.pi**2,
      f"diff={mp.nstr(kappa_plus - kappa_minus, 12)}")

# simplified d_2 (thm:ct-lower statement): A*(pi^2*kappa + 12*theta_3/pi^2)
d2_minus_s = A_opt * (mp.pi**2 * kappa_minus + 12 / mp.pi**2 * theta3_minus)
d2_plus_s = A_opt * (mp.pi**2 * kappa_plus + 12 / mp.pi**2 * theta3_plus)
check("simplified d_2^{*,eps} = A*(pi^2*kappa_eps + 12*theta_3^eps/pi^2) (both signs)",
      abs(d2_minus_s - d2_minus) < mp.mpf("1e-35") and abs(d2_plus_s - d2_plus) < mp.mpf("1e-35"),
      f"diff=({mp.nstr(d2_minus_s - d2_minus, 3)}, {mp.nstr(d2_plus_s - d2_plus, 3)})")
check("d_2^{*,+} - d_2^{*,-} = pi*A", abs((d2_plus - d2_minus) - mp.pi * A_opt) < mp.mpf("1e-35"),
      f"diff={mp.nstr((d2_plus - d2_minus) - mp.pi * A_opt, 3)}")
# density prefactor: e^{pi^2 kappa_-} = e^{I_0}/8, and the Stirling form of vol B_{r_CE/2} for T = three-term value
check("exp(pi^2*kappa_-) = exp(I_0)/8", abs(mp.exp(mp.pi**2 * kappa_minus) - mp.exp(I0) / 8) < mp.mpf("1e-35"))
for c_big in [mp.mpf(10) ** 12, mp.mpf(10) ** 18]:
    T3 = c_big / mp.pi**2 + A_opt * c_big ** (mp.mpf(1) / 3) + kappa_minus
    logV = c_big * mp.log(mp.pi * T3 / 2) - mp.loggamma(c_big + 1)
    logV_formula = (I0 - mp.log(8)) - mp.log(2 * mp.pi * c_big) / 2 + c_big * mp.log(mp.e / (2 * mp.pi)) + mp.pi**2 * A_opt * c_big ** (mp.mpf(1) / 3)
    pred = -(mp.pi**4 * A_opt**2 / 2) * c_big ** (-mp.mpf(1) / 3)
    check(f"log vol B_(r/2) = log[e^I0/(8 sqrt(2 pi c)) (e/2pi)^c exp(pi^2 A c^(1/3))] + O(c^(-1/3)) at c={mp.nstr(c_big, 2)}",
          abs((logV - logV_formula) / pred - 1) < mp.mpf("1e-3"), f"diff={mp.nstr(logV - logV_formula, 6)} pred={mp.nstr(pred, 6)}")

# five-term form of the density expansion (cor:ce-density): c*log(1+x) with T the five-term value
# equals pi^2 A c^(1/3) + pi^2 kappa - (7 pi^4 A^2/50) c^(-1/3) + 12 A theta_3 c^(-2/3) + O(1/c)
check("pi^2*c1^Langer - pi^4*A^2/2 = -7*pi^4*A^2/50",
      abs(mp.pi**2 * c1_Langer - mp.pi**4 * A_opt**2 / 2 + 7 * mp.pi**4 * A_opt**2 / 50) < mp.mpf("1e-35"))
for lab, kap_e, d2_e, th3_e in [("-", kappa_minus, d2_minus, theta3_minus), ("+", kappa_plus, d2_plus, theta3_plus)]:
    check(f"pi^2*d2^(*,{lab}) - pi^4*A*kappa_{lab} = 12*A*theta_3^{lab}",
          abs(mp.pi**2 * d2_e - mp.pi**4 * A_opt * kap_e - 12 * A_opt * th3_e) < mp.mpf("1e-35"))
    for c_big in [mp.mpf(10) ** 12, mp.mpf(10) ** 18]:
        T5 = (c_big / mp.pi**2 + A_opt * c_big ** (mp.mpf(1) / 3) + kap_e + c1_Langer * c_big ** (-mp.mpf(1) / 3)
              + d2_e * c_big ** (-mp.mpf(2) / 3))
        lhs = c_big * mp.log(mp.pi**2 * T5 / c_big)
        rhs = (mp.pi**2 * A_opt * c_big ** (mp.mpf(1) / 3) + mp.pi**2 * kap_e
               - 7 * mp.pi**4 * A_opt**2 / 50 * c_big ** (-mp.mpf(1) / 3) + 12 * A_opt * th3_e * c_big ** (-mp.mpf(2) / 3))
        check(f"c*log(1+x) five-term expansion, sign {lab}, c={mp.nstr(c_big, 2)}: error*c bounded",
              abs((lhs - rhs) * c_big) < 100, f"error*c={mp.nstr((lhs - rhs) * c_big, 6)}")

# sharpened formulas of cor:ce-density / thm:intro-radii from the five-term T^(+-):
#   c*[log(1+x_+) - log(1+x_-)] = -pi + 2 pi^3 A c^(-2/3) + O(1/c)
#   (r_+ - r_-)*sqrt(d) = -1 + (3/2) pi^2 A c^(-2/3) + O(1/c),   d = 2c, r = sqrt(2 T)
for c_big in [mp.mpf(10) ** 12, mp.mpf(10) ** 18]:
    T5pm = {}
    for lab, kap_e, d2_e in [("-", kappa_minus, d2_minus), ("+", kappa_plus, d2_plus)]:
        T5pm[lab] = (c_big / mp.pi**2 + A_opt * c_big ** (mp.mpf(1) / 3) + kap_e + c1_Langer * c_big ** (-mp.mpf(1) / 3)
                     + d2_e * c_big ** (-mp.mpf(2) / 3))
    dlog = c_big * (mp.log(mp.pi**2 * T5pm["+"] / c_big) - mp.log(mp.pi**2 * T5pm["-"] / c_big))
    pred1 = -mp.pi + 2 * mp.pi**3 * A_opt * c_big ** (-mp.mpf(2) / 3)
    check(f"c*[log(1+x_+)-log(1+x_-)] = -pi + 2 pi^3 A c^(-2/3) + O(1/c), c={mp.nstr(c_big, 2)}: error*c bounded",
          abs((dlog - pred1) * c_big) < 100, f"error*c={mp.nstr((dlog - pred1) * c_big, 6)}")
    dr = (mp.sqrt(2 * T5pm["+"]) - mp.sqrt(2 * T5pm["-"])) * mp.sqrt(2 * c_big)
    pred2 = -1 + mp.mpf(3) / 2 * mp.pi**2 * A_opt * c_big ** (-mp.mpf(2) / 3)
    check(f"(r_+-r_-)*sqrt(d) = -1 + (3/2) pi^2 A c^(-2/3) + O(1/c), d=2c, c={mp.nstr(c_big, 2)}: error*c bounded",
          abs((dr - pred2) * c_big) < 100, f"error*c={mp.nstr((dr - pred2) * c_big, 6)}")

for label, val in [
    ("I_0", I0), ("theta_1^-", theta1_minus), ("theta_1^+", theta1_plus),
    ("theta_3^-", theta3_minus), ("theta_3^+", theta3_plus),
    ("kappa_-", kappa_minus), ("kappa_+", kappa_plus),
    ("c1^Langer", c1_Langer), ("d2^*,-", d2_minus), ("d2^*,+", d2_plus),
]:
    print(f"  {label:11s} = {mp.nstr(val, 20)}")


def Im_h_it(tau_val):
    return mp.quad(
        lambda sv: (u_r(tau_val + sv) - u_r(abs(tau_val - sv))) / mp.sinh(mp.pi * sv),
        [0, mp.mpf("0.5"), 2, 10, mp.inf],
    )


def theta_eps(tau_val, eps):
    th = Im_h_it(tau_val) - mp.atan(tau_val)
    if eps == 1:
        th -= 2 * mp.atan(mp.tanh(mp.pi * tau_val / 2))
    return th


tau_big = mp.mpf("10.0")
th_m_big = theta_eps(tau_big, -1)
th_p_big = theta_eps(tau_big, +1)
check("large-tau phase limit: theta_-(10) = -pi/2 + O((1+tau^2)*e^{-pi*tau})",
      abs(th_m_big + mp.pi / 2) < mp.mpf("1e-11"), f"rem={mp.nstr(th_m_big + mp.pi / 2, 4)}")
check("large-tau phase limit: theta_+(10) = -pi + O((1+tau^2)*e^{-pi*tau})",
      abs(th_p_big + mp.pi) < mp.mpf("1e-11"), f"rem={mp.nstr(th_p_big + mp.pi, 4)}")

for label, c_lat, eps_lat in [("E_8 (d=8)", 4, -1), ("CG (d=12)", 6, +1), ("Leech (d=24)", 12, -1)]:
    res_mod1 = (mp.mpf(c_lat) / 8 - mp.mpf(5 + eps_lat) / 8) % 1
    check(f"phase alignment {label}: residue mod 1 == 0",
          min(res_mod1, 1 - res_mod1) == 0, f"res={res_mod1}")

# =========================================================================
# [4] Strip Cauchy duality & Hankel--Gaussian modular identity + regressions
# =========================================================================
print("\n== [4] Strip Cauchy duality & Weber--modular identity + wrong-parity regressions")


def u_r_np(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = x < 1e-4
    xs = x[small]
    out[small] = 0.5 * np.log((1.0 - 7.0 * np.pi**2 * xs**2 / 60.0) / (1.0 + xs**2))
    xl = x[~small]
    mp_l = 1.0 / xl - np.pi / np.sinh(np.pi * xl)
    out[~small] = 0.5 * np.log((6.0 / np.pi**2) * mp_l / (xl * (1.0 + xl**2)))
    return out


_s_grid = (np.arange(1, 240) - 0.5) * 0.05
_w_sinh = 0.05 / np.sinh(np.pi * _s_grid)


def Im_h_fast(tau_f):
    return float(np.sum((u_r_np(np.abs(tau_f + _s_grid)) - u_r_np(np.abs(tau_f - _s_grid))) * _w_sinh))


def H_itau_fast(tau_f):
    re_part = tau_f * np.arctan(tau_f) - 0.5 * np.log(1.0 + tau_f**2)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    us = 0.5 * tau_f * (nodes + 1.0)
    f_u = np.where(us > 1e-6, np.log(np.tanh(0.5 * np.pi * us) / us), np.log(0.5 * np.pi)) + 0.5 * np.log(1.0 + us**2)
    im_part = 0.5 * tau_f * float(np.sum(weights * f_u))
    return complex(re_part, im_part)


def G_eps_fast(tau_f, eps):
    mp_t = (np.pi**2 * tau_f / 6.0) if tau_f < 1e-5 else (1.0 / tau_f - np.pi / np.sinh(np.pi * tau_f))
    mag = np.sqrt((6.0 / np.pi**2) * mp_t / np.sqrt(1.0 + tau_f**2))
    ang = 0.25 * np.pi - 0.5 * np.arctan(tau_f) + Im_h_fast(tau_f)
    if eps == 1:
        ang -= 2.0 * np.arctan(np.tanh(0.5 * np.pi * tau_f))
    return mag * np.exp(1j * ang)


c_test_f = 8.0
delta_reg_f = 0.2


def dual_strip_integral(k_mode, eps_G):
    def integrand(tau_f):
        z = 1j * tau_f
        q0, q1 = 1.0 + 0.0j, 2.0 * z - 1.0
        for j in range(2, k_mode + 1):
            q0, q1 = q1, (c_test_f * (2.0 * z - 1.0) * q1 + (j - 1) * q0) / (j + c_test_f - 1.0)
        qk = q1 if k_mode >= 1 else q0
        Wc = np.exp(-c_test_f * H_itau_fast(tau_f)) * qk
        Mreg = 1.0 / (1.0 + delta_reg_f * (tau_f**2 + 1j * tau_f))
        return float(np.real(G_eps_fast(tau_f, eps_G) * Mreg * Wc))

    val, _ = sp_quad(integrand, 0.0, 5.0, epsabs=1e-12, epsrel=1e-12, limit=200)
    return val


for k_mode, eps_f in [(1, -1), (3, -1), (2, +1), (4, +1)]:
    val_match = dual_strip_integral(k_mode, eps_f)
    val_wrong = dual_strip_integral(k_mode, -eps_f)
    check(f"duality identity k={k_mode} (eps_f={eps_f:+d}, matching G)", abs(val_match) < 1e-10, f"val={val_match:.3e}")
    check(f"negative regression k={k_mode} (wrong parity G_{{-eps}} != 0)", abs(val_wrong) > 1e-3, f"val={val_wrong:.4e}")

mp.mp.dps = 30
for c_mod in [mp.mpf("4.5"), mp.mpf("12.0")]:
    for k_mod in [1, 2]:
        eps_k = (-1) ** k_mod
        pref = (2 * mp.pi) ** c_mod / mp.gamma(c_mod)

        def F_lag(x_val):
            return pref * mp.quad(
                lambda D: mp.laguerre(k_mod, c_mod - 1, 4 * mp.pi * D)
                * mp.exp(-2 * mp.pi * D) * D ** (c_mod - 1) * mp.exp(2 * mp.pi * 1j * x_val * D),
                [0, 1, 5, 20, mp.inf],
            )

        xv = mp.mpf("2.3")
        lhs = F_lag(xv)
        rhs = eps_k * ((-1j * xv) ** (-c_mod)) * F_lag(-1 / xv)
        check(f"modular identity c={float(c_mod)} k={k_mod} (eps={eps_k:+d})",
              abs(lhs - rhs) < mp.mpf("1e-20"), f"err={mp.nstr(abs(lhs - rhs), 3)}")
        check(f"modular negative regression c={float(c_mod)} k={k_mod}",
              abs(lhs + rhs) > mp.mpf("1e-5"), f"wrong_diff={mp.nstr(abs(lhs + rhs), 3)}")

# =========================================================================
# [5] Airy identities, outer-band -sin phase, Boas inequality, single-seed ratio
# =========================================================================
print("\n== [5] Airy identities, outer-band -sin phase, Boas strip inequality, single-seed ratio")
mp.mp.dps = 25
rot = mp.exp(1j * mp.pi / 6)
for u_val in [mp.mpf("-3"), mp.mpf("-1"), mp.mpf("0"), mp.mpf("1")]:
    f1 = lambda r: mp.exp(1j * mp.pi / 4) * mp.sqrt(r * rot) * mp.exp(1j * (2 ** (mp.mpf(2) / 3) * u_val * r * rot + (r * rot) ** 3 / 3)) * rot
    f2 = lambda r: f1(r) * ((r * rot) ** 2 + 2 ** (mp.mpf(2) / 3) * u_val)
    lhs1 = -mp.re(mp.quad(f1, [0, 1, 3, 6, 12])) / mp.sqrt(mp.pi)
    rhs1 = -mp.pi * mp.diff(lambda x: mp.airyai(x) * mp.airybi(x), u_val)
    lhs2 = -mp.re(mp.quad(f2, [0, 1, 3, 6, 12])) / mp.sqrt(mp.pi)
    rhs2 = 2 ** (-mp.mpf(1) / 3) * mp.pi * mp.airyai(u_val) * mp.airybi(u_val)
    check(f"Airy id (ct:airy-id1) u={int(u_val)}", abs(lhs1 - rhs1) < mp.mpf("1e-15"), f"err={mp.nstr(abs(lhs1 - rhs1), 3)}")
    check(f"Airy id (ct:airy-id2) u={int(u_val)}", abs(lhs2 - rhs2) < mp.mpf("1e-15"), f"err={mp.nstr(abs(lhs2 - rhs2), 3)}")

# Outer-band -sin phase check at c = 40, L = 1.0 (both signs)
c_ob = 40.0
tau_ob = np.linspace(1e-9, 50.0, 120001)
cs_m = CubicSpline(tau_ob[::200], [Im_h_fast(t) - np.arctan(t) for t in tau_ob[::200]])
cs_p = CubicSpline(tau_ob[::200], [Im_h_fast(t) - np.arctan(t) - 2 * np.arctan(np.tanh(0.5 * np.pi * t)) for t in tau_ob[::200]])
mm_ob = np.where(tau_ob > 1e-6, np.log((0.5 * np.pi * tau_ob) / np.tanh(0.5 * np.pi * tau_ob)), np.pi**2 * tau_ob**2 / 12.0)
Phi_int_ob = cumulative_trapezoid(mm_ob, tau_ob, initial=0)
mpr_ob = np.where(tau_ob > 1e-6, 1.0 / tau_ob - np.pi / np.sinh(np.pi * tau_ob), np.pi**2 * tau_ob / 6.0)
Bc_ob = 1j * tau_ob / (12.0 * c_ob * (1.0 - 1j * tau_ob))
cut_ob = np.exp(-((tau_ob / 25.0) ** 4))
L_ob = 1.0
t0_ob = brentq(lambda t: np.log((0.5 * np.pi * t) / np.tanh(0.5 * np.pi * t)) - L_ob, 1e-3, 50.0)
P0_ob = t0_ob * L_ob - float(np.interp(t0_ob, tau_ob, Phi_int_ob))
for eps_ob, cs_ob in [(-1, cs_m), (+1, cs_p)]:
    th_ob = cs_ob(tau_ob)
    amp_ob = np.sqrt(6.0 / np.pi**2 * mpr_ob) * np.exp(1j * (0.25 * np.pi + th_ob)) * np.exp(-Bc_ob)
    K_ob = -np.sqrt(np.pi * c_ob / 12.0) * np.real(np.trapezoid(amp_ob * np.exp(-1j * c_ob * (tau_ob * L_ob - Phi_int_ob)) * cut_ob, tau_ob))
    phase_ob = c_ob * P0_ob - float(cs_ob(t0_ob))
    err_sin = abs(K_ob - (-np.sin(phase_ob)))
    err_cos = abs(K_ob - (-np.cos(phase_ob)))
    check(f"outer-band -sin phase eps={eps_ob:+d} (c=40, L=1.0)", err_sin < 0.02 and err_cos > 0.5,
          f"K={K_ob:+.4f}, -sin={-np.sin(phase_ob):+.4f}, -cos={-np.cos(phase_ob):+.4f}")


def Re_S0(sig, tau_val):
    def reg(sv):
        z = mp.mpc(sv, tau_val)
        if abs(z) < mp.mpf("1e-6"):
            return mp.re(mp.pi**2 * z**2 / 12)
        return mp.re(mp.log(mp.tan(mp.pi * z / 2) / (mp.pi * z / 2)))
    return mp.quad(reg, [0, sig])


min_boas_ratio = mp.mpf("999")
for tau0 in [mp.mpf("0.002"), mp.mpf("0.05"), mp.mpf("0.5"), mp.mpf("1.0"), mp.mpf("5.0")]:
    sig = min(tau0 / 4, mp.mpf("0.25"))
    for mult in [mp.mpf("1.5"), mp.mpf("3.0"), mp.mpf("10.0")]:
        tv = mult * tau0
        ratio = (Re_S0(sig, tv) + sig * m_func(tau0)) / (-sig * (m_func(tv) - m_func(tau0)))
        min_boas_ratio = min(min_boas_ratio, ratio)
check("strengthened Boas strip ratio >= 4/5 across tau >= 3*tau0/2",
      min_boas_ratio > mp.mpf("0.98"), f"min_ratio={mp.nstr(min_boas_ratio, 8)}")


def r_single_seed(tau0):
    if tau0 < mp.mpf("1e-5"):
        return 1 + (mp.pi**2 / 6 + 7 * mp.pi**2 / 240) * tau0**2
    L = m_func(tau0)
    H_abs = mp.pi**2 * mp.cosh(mp.pi * tau0) / mp.sinh(mp.pi * tau0) ** 2
    return (4 * mp.sqrt(3) / mp.pi) * (L ** mp.mpf("1.5") / m_prime(tau0)) * H_abs


tau1 = mp.findroot(lambda x: r_single_seed(x) - 1, mp.mpf("1.026"))
tau_pk = mp.findroot(lambda x: mp.diff(r_single_seed, x), mp.mpf("0.594"))
r_peak = r_single_seed(tau_pk)


def damp_integrand(x):
    if x < mp.mpf("1e-5"):
        return (mp.pi**2 / 6 + 7 * mp.pi**2 / 240) / mp.pi**2
    return mp.log(r_single_seed(x)) * mp.cosh(mp.pi * x) / mp.sinh(mp.pi * x) ** 2


dk_damp = (2 / mp.pi) * mp.quad(damp_integrand, [0, mp.mpf("0.05"), mp.mpf("0.3"), tau1])
check("single-seed ratio peak & damping cost",
      r_peak > mp.mpf("1.2586") and dk_damp > mp.mpf("0.065741"),
      f"tau1={mp.nstr(tau1, 10)}, tau_pk={mp.nstr(tau_pk, 10)}, r_pk={mp.nstr(r_peak, 10)}, dk={mp.nstr(dk_damp, 10)}")

# =========================================================================
# [6] [numerical evidence only] LP comparison at c = 12, 24, 48 & first-node check
# =========================================================================
print("\n== [6] [numerical evidence only] LP comparison at c = 12, 24, 48")
A_f, c1_f = float(A_opt), float(c1_Langer)
km_f, kp_f = float(kappa_minus), float(kappa_plus)
d2m_f, d2p_f = float(d2_minus), float(d2_plus)


def solve_lp_T(c_val, eps, P, gf=1):
    ks = [2 * j if eps == 1 else 2 * j + 1 for j in range(P)]
    k_pred = km_f if eps == -1 else kp_f
    d2_pred = d2m_f if eps == -1 else d2p_f
    T_pred = c_val / np.pi**2 + A_f * c_val ** (1 / 3) + k_pred + c1_f * c_val ** (-1 / 3) + d2_pred * c_val ** (-2 / 3)

    def eval_r(ds):
        xs = 4.0 * np.pi * ds
        alpha = c_val - 1.0
        r = np.zeros((max(ks) + 1, len(xs)))
        r[0] = 1.0
        r[1] = 1.0 - xs / (alpha + 1.0)
        for k in range(2, max(ks) + 1):
            r[k] = ((2 * k - 1 + alpha - xs) * r[k - 1] - (k - 1) * r[k - 2]) / (k + alpha)
        return r[ks, :].T

    row_norm = eval_r(np.array([c_val / np.pi**2]))[0]
    lo, hi = T_pred - 0.22, T_pred + 0.22
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        d1 = np.linspace(mid, mid + 8 * c_val ** (1 / 3), int(450 * gf))
        d2 = np.linspace(mid + 8 * c_val ** (1 / 3), max(mid + 35 * c_val ** (1 / 3), 2.5 * c_val), int(300 * gf))[1:]
        ds = np.concatenate([d1, d2])
        A_mat = eval_r(ds)
        row_scale = np.maximum(np.max(np.abs(A_mat), axis=1), 1e-30)
        A_ub = np.vstack([
            np.hstack([-A_mat / row_scale[:, None], np.ones((len(ds), 1))]),
            np.hstack([eps * np.ones((1, P)), np.zeros((1, 1))]),
        ])
        b_ub = np.zeros(len(ds) + 1)
        A_eq = np.zeros((1, P + 1))
        A_eq[0, :P] = row_norm
        res = linprog(
            np.array([0.0] * P + [-1.0]),
            A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.array([-1.0]),
            bounds=[(None, None)] * P + [(-1.0, 1.0)],
            method="highs",
        )
        if res.success and res.x[-1] > 0:
            hi = mid
        else:
            lo = mid
    return hi, T_pred


# Positivity is imposed on a grid that starts at the trial threshold T (the exact row at T is included), so a finite
# grid RELAXES the problem and lowers T_LP; the finite basis (P modes) and the normalisation f(c/pi^2) = -1 restrict
# it and raise T_LP.  T_LP is therefore an uncertified upper ESTIMATE of T_c, not a bound.  Grid factor gf multiplies
# the number of rows (gf = 1 is the coarse grid of the earlier log, which carries a grid error growing with c).
print("  c   eps  gf   T_LP         Delta_5      T_LP - D5    c*(T_LP - D5)")
GFS = (4, 8)
lp_vals = {}
for c_val, P_val in [(12.0, 45), (24.0, 65), (48.0, 95)]:
    for eps in [-1, +1]:
        for gf in GFS:
            T_lp, D5 = solve_lp_T(c_val, eps, P_val, gf)
            diff = T_lp - D5
            lp_vals[(c_val, eps, gf)] = (T_lp, c_val * diff)
            print(f"  {int(c_val):2d}  {eps:+2d}  {gf:2d}   {T_lp:10.6f}   {D5:10.6f}   {diff:+10.6f}   {c_val * diff:+8.3f}", flush=True)

for eps in [-1, +1]:
    for c_val in (12.0, 24.0, 48.0):
        v4, v8 = lp_vals[(c_val, eps, 4)][1], lp_vals[(c_val, eps, 8)][1]
        # refining the grid can only raise T_LP (up to bisection/HiGHS noise); the change must be small and shrinking in gf
        check(f"LP grid refinement gf 4 -> 8, c={int(c_val)} eps={eps:+d}: monotone and small",
              -2e-3 < v8 - v4 < 0.03, f"c*dT={v8 - v4:+.4f}")
for eps in [-1, +1]:
    seq = [lp_vals[(c_val, eps, 8)][1] for c_val in (12.0, 24.0, 48.0)]
    if eps == -1:
        check("LP eps=-1 (gf=8): c*(T_LP - D5) positive and increasing with c",
              seq[0] > 0 and seq[0] < seq[1] < seq[2], "seq=" + ", ".join(f"{x:+.3f}" for x in seq))
    else:
        check("LP eps=+1 (gf=8): T_LP below Delta_5 at every c tested",
              all(x < 0 for x in seq), "seq=" + ", ".join(f"{x:+.3f}" for x in seq))

# High-c exact first-node check
mp.mp.dps = 25
for eps, kap_v, d2_v, exp_lim in [(-1, kappa_minus, d2_minus, mp.mpf("0.156")), (+1, kappa_plus, d2_plus, mp.mpf("-2.0"))]:
    c_hi = mp.mpf("1e6")

    def F_node(Lv):
        t0 = mp.findroot(lambda x: m_func(x) - Lv, mp.sqrt(12 * Lv) / mp.pi)
        Ph = t0 * Lv - mp.quad(m_func, [0, t0])
        vv = (3 * c_hi * Ph / 4) ** (mp.mpf(2) / 3)
        return vv - theta_eps(t0, eps) / (2 * mp.sqrt(vv)) - abs(a1)

    L_sol = mp.findroot(F_node, mp.pi**2 * A_opt * c_hi ** (-mp.mpf(2) / 3), tol=1e-18)
    T_node = c_hi * mp.exp(L_sol) / mp.pi**2
    D5_hi = c_hi / mp.pi**2 + A_opt * c_hi ** (mp.mpf(1) / 3) + kap_v + c1_Langer * c_hi ** (-mp.mpf(1) / 3) + d2_v * c_hi ** (-mp.mpf(2) / 3)
    scaled = c_hi * (T_node - D5_hi)
    check(f"high-c first-node c*(T* - Delta_5) at c=1e6 eps={eps:+d}",
          abs(scaled - exp_lim) < mp.mpf("0.15"), f"val={mp.nstr(scaled, 6)}")

print("\nALL_CHECKS_PASSED" if ok else "\nSOME_CHECKS_FAILED")
sys.exit(0 if ok else 1)
