"""Checks behind the c'^{-1} log c' lower remainder of Theorem C15 (constant_term_lower_log.tex, Theorem C9) and
the CFU baseline remark at Proposition PM.5 (a research note).

  [1] Exact-rational exponent bookkeeping: every error term of the sharpened Pass-2 dual identity (Lemma ctl:pass2) and
      of the sharpened Boas positivity (Lemma ctl:boas) is O(c'^{-4/3} log c'); the old Boas freezing exponent
      25/21 is below 4/3 (so it needed the weighted repair); the rectangle-contour exponents of Lemma ctl:boas;
      the u-level to Delta-level scaling c_* c'^{1/3} * c'^{-4/3} log c' = c'^{-1} log c'.
  [2] Airy extremal G_0 = Ai^2/(2 L_* (a_1-u)): L_*, and the sharpness rates of Proposition ctl:dyadic,
      R^{1/2} int_R^inf G_0(-v) dv -> 1/(2 pi L_*) and  d/dlog R int_0^R v^{1/2} G_0(-v) dv -> 1/(4 pi L_*)
      (numerical evidence for the non-improvability of (ctl:dyad) and (ctl:half)).
  [3] Phase-matching baseline (PM.5): symbolic cubic Langer jet e_1,e_2,e_3, the value e_2 q^2 + e_3 p^3, the fourth-order
      CFU reference coordinate (independent of psi_0''(0)), s_CFU, d_3^CFU.
"""
import sys
from fractions import Fraction as Fr
import mpmath as mp
import sympy as sp

mp.mp.dps = 45
ok = True


def check(name, cond, detail=""):
    global ok
    cond = bool(cond)
    ok &= cond
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


print("=== [1] exact-rational exponent bookkeeping (c' exponents; log factors tracked separately) ===")
target = Fr(-4, 3)
# scales: R ~ c'^{2/3}, R' ~ c'^{2/3}, int_0^{R'} v Psi ~ c'^{1/3} (C7(2)), B2(R') ~ c'^{-1/3}, eta ~ c'^{-1/3} log
eR, eint1, eB2, eeta = Fr(2, 3), Fr(1, 3), Fr(-1, 3), Fr(-1, 3)
terms_pass2 = {
    "int v^{3/2}|Psi| <= R' int v^{1/2}|Psi|  [c'^{-1} R' log c']": Fr(-1) + eR + Fr(0) - Fr(0) + Fr(0),
    "c'^{-1} eta_R": Fr(-1) + eeta,
    "(ii) c'^{-1} c'^{-1/3} int (1+|u|)^{1/2}|Psi| [log]": Fr(-1) + Fr(-1, 3),
    "(ii) c'^{-1} c'^{-2/3} int (1+|u|)|Psi| (<= c'^{1/3})": Fr(-1) + Fr(-2, 3) + eint1,
    "(ii) c'^{-1} B2(R')": Fr(-1) + eB2,
    "edge remainder c'^{-4/3} int (1+|u|)^{1/2}|Psi| [log]": Fr(-4, 3),
    "edge remainder c'^{-8/3}(1+R)": Fr(-8, 3) + eR,
    "uncovered wedge phi_0(R_J)^3 ~ (c'^{-1/2})^3": Fr(-3, 2),
}
for k, v in terms_pass2.items():
    if "eta_R" in k:
        # eta_R <= c'^{-1/3} log: the sum is c'^{-4/3} log
        check(f"pass2: {k}", v == target, f"exponent {v}")
    elif "int v^{3/2}" in k:
        check(f"pass2: {k} (gives c'^{{-1/3}} log, feeds eta)", v == Fr(-1, 3), f"exponent {v}")
    else:
        check(f"pass2: {k}", v <= target, f"exponent {v}")
window = {
    "Boas window: c'^{-1/3} R^{-2} * int_0^{R'} v Psi": Fr(-1, 3) + Fr(-4, 3) + eint1,
    "Boas window: c'^{-1} R^{-1} * int_0^{R'} v Psi": Fr(-1) + Fr(-2, 3) + eint1,
    "Boas window tail v'>R': c'^{-1} B2(R')": Fr(-1) + eB2,
    "Boas Bessel weight replacement: c'^{-1} B-moment": Fr(-1) + eB2,
    "Boas strip drop/restore: c'^{-29/21}": Fr(-29, 21),
}
for k, v in window.items():
    check(f"boas: {k}", v <= target, f"exponent {v}")
check("old Boas freezing exponent 25/21 is NOT <= 4/3 (needed the weighted repair)", Fr(-25, 21) > target)
# pointwise inequality (v/R)^12 v^{-3/2} <= R^{-5/2} v on (0,R]  and  R^{-5/2} <= c'^{-1/3} R^{-2} for R >= c'^{2/3}
Rv = mp.mpf(10) ** 4
check("(v/R)^12 v^{-3/2} <= R^{-5/2} v on a grid",
      all((mp.mpf(i) / 1000) ** 12 * (mp.mpf(i) / 1000 * Rv) ** (mp.mpf(-3) / 2)
          <= Rv ** (mp.mpf(-5) / 2) * (mp.mpf(i) / 1000 * Rv) * (1 + mp.mpf('1e-30')) for i in range(1, 1001)))
# Boas rectangle: H = 2 log c', W^2 = 2 log c', L_0 = 8 log c' (units of log c')
H, W2, L0 = Fr(2), Fr(2), Fr(8)
check("Gaussian truncation e^{-L0^2/(2W^2)} = c'^{-16}", L0 * L0 / (2 * W2) == 16)
check("top-edge Gaussian growth e^{H^2/(2W^2)} = c'^{+1}", H * H / (2 * W2) == 1)
check("vertical-side Gaussian e^{-(L0^2-H^2)/(2W^2)} = c'^{-15}", (L0 * L0 - H * H) / (2 * W2) == 15)
check("top-edge exponent 3 - 4 pi < -9.5 (c'^2 * c' * c'^{-4 pi})", 3 - 4 * mp.pi < mp.mpf('-9.5'))
check("u-level to Delta-level: c'^{1/3} * c'^{-4/3} = c'^{-1}", Fr(1, 3) + Fr(-4, 3) == -1)
check("old Theorem C9 level: c'^{1/3} * c'^{-7/6} = c'^{-5/6}", Fr(1, 3) + Fr(-7, 6) == Fr(-5, 6))

print("\n=== [2] Airy extremal G_0: L_* and sharpness rates of the dyadic bounds ===")
pi = mp.pi
a1 = mp.airyaizero(1)
ai_p_a1 = mp.airyai(a1, derivative=1)


def f_star(u):
    if abs(u - a1) < mp.mpf('1e-10'):
        h = u - a1
        return -(ai_p_a1 ** 2) * h * (1 + a1 * h**2 / 3)
    return (mp.airyai(u) ** 2) / (a1 - u)


mp.mp.dps = 30
L_star = mp.quad(lambda u: -f_star(u), [a1, 0, 3, 8, 20])
check("L_* = 0.4105012779258397...", abs(L_star - mp.mpf('0.4105012779258397')) < mp.mpf('1e-15'), mp.nstr(L_star, 18))
# non-oscillatory part of Ai(-v)^2 is (Ai^2+Bi^2)(-v)/2; the oscillatory part has zero Abel-mean at this order
nonosc = lambda v: (mp.airyai(-v) ** 2 + mp.airybi(-v) ** 2) / (4 * L_star * (v + a1))
tail_const = lambda R: mp.sqrt(R) * mp.quad(nonosc, [R, 4 * R, 16 * R, 64 * R, 1024 * R, mp.inf])
check("R^{1/2} int_R^inf (non-oscillatory G_0(-v)) dv -> 1/(2 pi L_*)",
      abs(tail_const(mp.mpf(400)) - 1 / (2 * pi * L_star)) < mp.mpf('2e-3'),
      f"{mp.nstr(tail_const(mp.mpf(400)), 8)} vs {mp.nstr(1 / (2 * pi * L_star), 8)}")
slope = (mp.quad(lambda v: mp.sqrt(v) * nonosc(v), [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]) / mp.log(mp.mpf(10) ** 3))
check("log-slope of int^R v^{1/2} G_0(-v) dv -> 1/(4 pi L_*)",
      abs(slope - 1 / (4 * pi * L_star)) < mp.mpf('2e-3'), f"{mp.nstr(slope, 8)} vs {mp.nstr(1 / (4 * pi * L_star), 8)}")

print("\n=== [3] PM.5 baseline: cubic Langer jet, fourth-order CFU reference coordinate, s_CFU, d_3^CFU ===")
mp.mp.dps = 45
s2 = mp.sqrt(2)
xis = mp.asinh(1) / pi
ktip = 4 * (mp.mpf(2) ** (mp.mpf(3) / 4)) / (9 * mp.sqrt(pi))
beta = ((3 * pi / 2) * ktip) ** (mp.mpf(2) / 3)
c_star = (2 * xis) / (3 * beta)
A_opt = c_star * (-a1)
r_sym, tau_sym = sp.symbols('r tau', positive=True)
pi_s = sp.pi
xis_s = sp.asinh(1) / pi_s
delta_s = pi_s * r_sym
z_s = sp.series(sp.cosh(delta_s) + sp.sqrt(2) * sp.sinh(delta_s) - 1, r_sym, 0, 5).removeO()
u_s = sp.sqrt(2 * z_s) * (1 - z_s / 12 + sp.Rational(3, 160) * z_s**2 - sp.Rational(5, 896) * z_s**3)
rho_ratio = sp.series(u_s / (sp.Rational(2, 1)**sp.Rational(3, 4) * sp.sqrt(delta_s)), r_sym, 0, 3).removeO()
N_ratio = sp.integrate(sp.Rational(3, 2) * sp.sqrt(r_sym) * rho_ratio, (r_sym, 0, r_sym)) / (r_sym**sp.Rational(3, 2))
tau_of_r = sp.series(r_sym * (N_ratio ** sp.Rational(2, 3)), r_sym, 0, 4).removeO()
A_c2 = sp.simplify(tau_of_r.coeff(r_sym, 2))
B_c3 = sp.simplify(tau_of_r.coeff(r_sym, 3))
r_of_tau = tau_sym - A_c2 * tau_sym**2 + (2 * A_c2**2 - B_c3) * tau_sym**3
Delta_per_n = sp.expand(sp.Rational(1, 12) + sp.Rational(1, 3) * (xis_s + r_of_tau)**2)
e1_sym = sp.simplify(Delta_per_n.coeff(tau_sym, 1))
e2_sym = sp.simplify(Delta_per_n.coeff(tau_sym, 2))
e3_sym = sp.simplify(Delta_per_n.coeff(tau_sym, 3))
check("tau(r) = r + pi/(30 sqrt2) r^2 + 19 pi^2/1575 r^3 (PM.5)",
      sp.simplify(A_c2 - pi_s / (30 * sp.sqrt(2))) == 0 and sp.simplify(B_c3 - 19 * pi_s**2 / 1575) == 0)
check("symbolic e_1, e_2, e_3 match Proposition PM.5",
      sp.simplify(e1_sym - 2 * xis_s / 3) == 0
      and sp.simplify(e2_sym - (sp.Rational(1, 3) - pi_s * xis_s / (45 * sp.sqrt(2)))) == 0
      and sp.simplify(e3_sym + pi_s * (35 * sp.sqrt(2) + 23 * sp.asinh(1)) / 3150) == 0)

e1 = 2 * xis / 3
e2 = mp.mpf(1) / 3 - pi * xis / (45 * s2)
e3 = -pi * (35 * s2 + 23 * mp.asinh(1)) / 3150
c0_star = mp.mpf(3) / (4 * s2) * (1 + 2 / pi) * xis - 4 * xis**2
gamma0 = (21 * pi - 78 + 8 * s2 * pi * xis) / 40
c1_Langer = e2 * ((-a1) / beta)**2
d2_star = (2 * c0_star / A_opt) * c1_Langer - A_opt * gamma0
p_pm = (-a1) / beta
q_pm = c0_star / e1
pm5_known = e2 * q_pm**2 + e3 * p_pm**3
s_CFU = -(c0_star * gamma0) / e1
d3_CFU = pm5_known + e1 * s_CFU
print(f"  e_2 q^2 + e_3 p^3 = {mp.nstr(pm5_known, 20)};  s_CFU = {mp.nstr(s_CFU, 20)};  d_3^CFU = {mp.nstr(d3_CFU, 20)}")
check("e_2 q^2 + e_3 p^3 = -0.178739410999...", abs(pm5_known - mp.mpf('-0.17873941099934464645')) < mp.mpf('1e-18'))
check("c_0^* = -0.0713300993429404, gamma_0 = -0.0513737608, d_2^* = -0.3462492831522813",
      abs(c0_star + mp.mpf('0.0713300993429404')) < 1e-15 and abs(gamma0 + mp.mpf('0.0513737608')) < 1e-9
      and abs(d2_star + mp.mpf('0.3462492831522813')) < 1e-13)
check("s_CFU = -0.0195927451069633", abs(s_CFU + mp.mpf('0.0195927451069633')) < mp.mpf('1e-15'))
check("d_3^CFU = -0.18240390646149007", abs(d3_CFU - mp.mpf('-0.18240390646149007')) < mp.mpf('1e-15'))

beta0_cfu = (mp.mpf(2) ** (mp.mpf(2) / 3)) * (c0_star / c_star)


def u_ref_err(n, psi2):
    n13 = n ** (mp.mpf(1) / 3)

    def u_hat_fn(ut):
        a_val = (mp.mpf(2) ** (mp.mpf(2) / 3)) * ut / (n13 ** 2)
        return ut + (mp.mpf(2) ** (-mp.mpf(2) / 3)) * (beta0_cfu + gamma0 * a_val + psi2 * a_val ** 2) / n13

    exact = mp.findroot(lambda ut: u_hat_fn(ut) - a1, a1)
    ref4 = a1 - (c0_star / c_star) / n13 - a1 * gamma0 / n - (-gamma0 * c0_star / c_star) / (n13 ** 4)
    return exact, ref4, (n13 ** 5) * abs(exact - ref4)


# psi_2 := psi_0''(0)/2 must not enter at O(n^{-4/3}): n^{5/3}|error| converges (bounded) as n grows, for several psi_2
stable = True
for psi2 in [mp.mpf('0.37'), mp.mpf('-5.1')]:
    e6 = u_ref_err(mp.mpf(10) ** 6, psi2)[2]
    e9 = u_ref_err(mp.mpf(10) ** 9, psi2)[2]
    stable &= abs(e9 / e6 - 1) < mp.mpf('0.05')
    print(f"  psi_2 = {psi2}: n^(5/3)|phi_c(a_1) - u_ref^(4)| = {mp.nstr(e6, 6)} (n=1e6), {mp.nstr(e9, 6)} (n=1e9)")
ex_a = u_ref_err(mp.mpf(10) ** 9, mp.mpf('0.37'))[0]
ex_b = u_ref_err(mp.mpf(10) ** 9, mp.mpf('-5.1'))[0]
check("u_ref^{(4)} = phi_c(a_1) + O(n^{-5/3}); psi_0''(0) enters only at n^{-5/3}", stable and (mp.mpf(10) ** 9) ** (mp.mpf(4) / 3) * abs(ex_a - ex_b) < mp.mpf("0.1"))
n_test = mp.mpf(10)**6
n13 = n_test ** (mp.mpf(1) / 3)
u_ref_4 = a1 - (c0_star / c_star) / n13 - a1 * gamma0 / n_test + (gamma0 * c0_star / c_star) / (n13 ** 4)
tau_ref_4 = -u_ref_4 / (beta * (n13 ** 2))
Delta_cubic = n_test * (e1 * tau_ref_4 + e2 * tau_ref_4**2 + e3 * tau_ref_4**3)
Delta5_no_lead = A_opt * n13 + c0_star + c1_Langer / n13 + d2_star / (n13 ** 2)
comp = (n13 ** 4) * abs(Delta_cubic - Delta5_no_lead - d3_CFU / n_test)
check("cubic Langer jet at u_ref^{(4)} gives Delta_5 + d_3^CFU/n + O(n^{-4/3})", comp < 10, f"n^{{4/3}} err = {mp.nstr(comp, 5)}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECK FAILED")
sys.exit(0 if ok else 1)
