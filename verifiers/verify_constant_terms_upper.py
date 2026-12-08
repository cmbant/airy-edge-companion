#!/usr/bin/env python3
"""Comprehensive verifier for constant_terms_upper.tex (supplement part: static-seed estimates used by the five-term upper bound).

Checks:
  [1] Exact SymPy algebraic identities:
      - Strip-kernel splitting H_*(zeta) = H_CE(zeta) - H_CE(1 - zeta);
      - Small-tau expansions of r_*(tau), r_CE(tau), r_{h_hat}(tau; 1), and amplitude ratios;
      - First-principles derivation of the quintic-phase excess (7/75)*pi^2*A^2 directly
        from Ai''(u) = u*Ai(u) and the series of int_0^tau m(u) du.
  [2] High-precision (35 dps) analytic identities and global inequalities:
      - Exact cancellation integrals (uct:int-star)-(uct:int-hhat);
      - Global strict inequalities r_CE(tau) < 1 and r_{h_hat}(tau; 1) < 1 on (0, 20];
      - Variational outer-damping penalties 0.065741... and 0.058425...;
      - Global positivity and uniform left-tail floor of S_pos = g1 + g1' - (1/4)*f1
        (plus negative regression showing g1 + g1' fails the x^{-3/2} lower bound at Ai' zeros).
  [3] Closed-form twisted-transform identities (uct:airy-trans) and g1' transform:
      - S_+- ray contour vanishing;
      - Direct real-line vs closed-form 1D integral checks for F_*, g1, and g1' (plus S_+ ray check);
      - Entire-function origin expansion F_tilde_*(i*w) = -(k/sqrt(pi))*w^{1/2}*E(w) with alpha_1 = 0
        and E'(0) = (2/3)*a1.
  [4] [numerical evidence only] Seed first zeros vs prediction (quintic-phase remark) at c = 300, 1000, 3000
      for both eps = -1, +1 (distinguishing c1^Langer + (7*pi^2/75)*A^2 from c1^Langer).
  [5] [numerical evidence only] Band-error and amplitude verification (uct:seed-asymp, uct:ce-band):
      - Airy-window O(c^{-2/3}) convergence of seed density at c = 300, 1000, 3000;
      - Macroscopic-band asymptotic (uct:seed-mac) vs exact inversion on L in [0.15, 1.5] at c = 1000;
      - h_hat seed Airy-window amplitude O(c^{-2/3}) matching the exact Airy-square reference
        (uct:hhat-ref-id) and macroscopic envelope 1 +- r_{h_hat}(tau_0; 1) at c = 1000.
  [6] [numerical evidence only] Full feasible witnesses WITH the S_pos = g1 + g1' - (1/4)*f1
      B-spline (m = 4) Mellin lift at c = 300 and c = 1000:
      - Hankel eps = -1, +1 witnesses (origin sign < 0, strict positivity across Airy window,
        middle/transition band, and macroscopic band up to L = 3.0; threshold above lower bound;
        negative regression when bump is omitted);
      - Cohn--Elkies pair (h_c, h_hat_c) with lift (exact origin matching h(0) = h_hat(0) > 0,
        -h > 0 across all bands past T*, h_hat > 0 across Airy window and all bands up to L = 3.0,
        pre-edge W_{h_hat}(sigma) > 0 on (0, 1) and bounded vertical ratio).
"""
import sys
import time
import sympy as sp
import mpmath as mp
import numpy as np
from scipy.special import airy, wofz
from scipy.integrate import quad

ok = True
t_start = time.time()


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" " + info if info else ""), flush=True)


# =========================================================================
# [1] Exact SymPy algebraic identities
# =========================================================================
print("== [1] Exact SymPy algebraic identities", flush=True)
z, tau, x, a = sp.symbols("z tau x a", positive=True)

H_star = sp.pi**2 * sp.cos(sp.pi * z) / sp.sin(sp.pi * z) ** 2
H_CE = sp.pi**2 / (4 * sp.sin(sp.pi * z / 2) ** 2)
H_CE_refl = sp.pi**2 / (4 * sp.cos(sp.pi * z / 2) ** 2)
check("exact: H_*(z) = H_CE(z) - H_CE(1 - z)",
      sp.simplify(sp.trigsimp(H_star - (H_CE - H_CE_refl))) == 0)

m_ser = sp.series(sp.log((sp.pi * tau / 2) / sp.tanh(sp.pi * tau / 2)), tau, 0, 7).removeO()
mp_ser = sp.diff(m_ser, tau)
H_star_it = sp.series(sp.pi**2 * sp.cosh(sp.pi * tau) / sp.sinh(sp.pi * tau) ** 2, tau, 0, 4).removeO()
H_CE_it = sp.series(sp.pi**2 / (4 * sp.sinh(sp.pi * tau / 2) ** 2), tau, 0, 4).removeO()
H_hhat_it = sp.series(sp.pi**2 / (4 * sp.cosh(sp.pi * tau / 2) ** 2), tau, 0, 4).removeO()

r_star_ser = sp.series((4 * sp.sqrt(3) / sp.pi) * (m_ser ** sp.Rational(3, 2) / mp_ser) * H_star_it, tau, 0, 4).removeO()
r_ce_ser = sp.series((4 * sp.sqrt(3) / sp.pi) * (m_ser ** sp.Rational(3, 2) / mp_ser) * H_CE_it, tau, 0, 4).removeO()
r_hhat_ser = sp.series((4 / (sp.pi * sp.sqrt(3))) * sp.sqrt(m_ser) * sp.exp(m_ser) * H_hhat_it / mp_ser, tau, 0, 4).removeO()
check("exact: r_*(tau) = 1 + (47*pi^2/240)*tau^2 + O(tau^4)",
      sp.simplify(r_star_ser - (1 + sp.Rational(47, 240) * sp.pi**2 * tau**2)) == 0)
check("exact: r_CE(tau) = 1 - (13*pi^2/240)*tau^2 + O(tau^4)",
      sp.simplify(r_ce_ser - (1 - sp.Rational(13, 240) * sp.pi**2 * tau**2)) == 0)
check("exact: r_hhat(tau; 1) = 1 - (19*pi^2/240)*tau^2 + O(tau^4)",
      sp.simplify(r_hhat_ser - (1 - sp.Rational(19, 240) * sp.pi**2 * tau**2)) == 0)

amp_star = sp.series(tau ** sp.Rational(5, 2) * H_star_it / sp.sqrt(6 / sp.pi**2 * mp_ser), tau, 0, 4).removeO()
amp_ce = sp.series(tau ** sp.Rational(5, 2) * H_CE_it / sp.sqrt(6 / sp.pi**2 * mp_ser), tau, 0, 4).removeO()
check("exact: |H_*/G| amplitude = 1 + (9*pi^2/40)*tau^2 + O(tau^4)",
      sp.simplify(amp_star - (1 + sp.Rational(9, 40) * sp.pi**2 * tau**2)) == 0)
check("exact: |H_CE/G| amplitude = 1 - (pi^2/40)*tau^2 + O(tau^4)",
      sp.simplify(amp_ce - (1 - sp.Rational(1, 40) * sp.pi**2 * tau**2)) == 0)

# First-principles SymPy derivation of quintic-phase excess from Ai''(u) = u*Ai(u)
# Compute Taylor coefficients of Ai(a + x) from the ODE with Ai(a)=0, Ai'(a)=1:
c_ai = [sp.Integer(0), sp.Integer(1)]
for n in range(2, 8):
    # (n)(n-1) c_n = a*c_{n-2} + c_{n-3}
    c_n = (a * c_ai[n - 2] + (c_ai[n - 3] if n >= 3 else 0)) / (n * (n - 1))
    c_ai.append(sp.simplify(c_n))
Ai_ode_ser = sum(c_ai[n] * x**n for n in range(len(c_ai)))
F_ode_ser = sp.series(-Ai_ode_ser**2 / x, x, 0, 6).removeO()
F1_a = sp.diff(F_ode_ser, x, 1).subs(x, 0)
F2_a = sp.diff(F_ode_ser, x, 2).subs(x, 0)
F5_a = sp.diff(F_ode_ser, x, 5).subs(x, 0)
check("exact ODE: F_*''(a1) = 0", sp.simplify(F2_a) == 0)
check("exact ODE: F_*^{(5)}(a1) / F_*'(a1) = (16/3)*a1^2",
      sp.simplify(F5_a / F1_a - sp.Rational(16, 3) * a**2) == 0)

# Derive quintic coefficient of int_0^tau m(u) du symbolically:
int_m_ser = sp.integrate(m_ser, tau)
q5_coeff = sp.expand(int_m_ser).coeff(tau, 5)
# Phase is -i*c*int_0^tau m(u) du = -i*(pi^2/36)*q^3 + i*(-q5_coeff)*c^{-2/3}*q^5 + ...
# Replacing i*c_s*q -> -d/du gives (i*q)^5 = i*q^5 -> -c_s^{-5}*(d/du)^5, so +i*(-q5_coeff)*q^5
# corresponds to -(-q5_coeff)*c_s^{-5}*F_*^{(5)}(a1) = +q5_coeff*c_s^{-5}*F_*^{(5)}(a1).
# Wait: (-q5_coeff) > 0 since q5_coeff = -7*pi^4/7200.
# Equation: F_*'(a1)*Delta_u + q5_coeff * c_s^{-5} * F_*^{(5)}(a1) * c^{-2/3} = 0
# => Delta_u = -q5_coeff * c_s^{-5} * (F5_a / F1_a) * c^{-2/3}
# Since u = -c^{2/3}*L/c_s + ..., Delta_L = -c_s * c^{-2/3} * Delta_u = +q5_coeff * c_s^{-4} * (F5_a/F1_a) * c^{-4/3}
# With c_s^3 = pi^2/3, beta_1 = pi^2/c_s, A = (-a)/beta_1 => a^2 = A^2 * pi^4 / c_s^2,
# so c_s^{-4} * a^2 = A^2 * pi^4 / c_s^6 = 9 * A^2.
cs_sym = sp.Symbol("cs", positive=True)
A_sym = sp.Symbol("A", positive=True)
dL_coeff = sp.simplify((q5_coeff * cs_sym**(-4) * (F5_a / F1_a)).subs(a, -A_sym * sp.pi**2 / cs_sym).subs(cs_sym**6, (sp.pi**2 / 3) ** 2))
# T_0 = (c/pi^2)*exp(L) = (c/pi^2)*(1 + L + L^2/2 + ...) with L = pi^2*A*c^{-2/3} + dL_coeff*c^{-4/3} + ...
# The c^{-1/3} term in T_0 is (1/pi^2)*(dL_coeff + (pi^2*A)^2 / 2):
c1_static = sp.simplify(dL_coeff / sp.pi**2 + sp.pi**2 * A_sym**2 / 2)
c1_langer = sp.Rational(9, 25) * sp.pi**2 * A_sym**2
check("exact ODE: q5_coeff = -7*pi^4/7200", sp.simplify(q5_coeff + sp.Rational(7, 7200) * sp.pi**4) == 0)
check("exact ODE: static-seed c^{-1/3} excess = (7/75)*pi^2*A^2",
      sp.simplify(c1_static - c1_langer - sp.Rational(7, 75) * sp.pi**2 * A_sym**2) == 0)

# =========================================================================
# [2] High-precision (35 dps) analytic identities & global inequalities
# =========================================================================
mp.mp.dps = 35
print("\n== [2] High-precision identities, global bounds & S_pos positivity (35 dps)", flush=True)

k_mp = mp.power(2, mp.mpf(2) / 3)
beta1_mp = mp.power(mp.pi**2 * mp.sqrt(3), mp.mpf(2) / 3)
cs_mp = mp.pi**2 / beta1_mp
CAi_abs_mp = mp.power(2, mp.mpf(5) / 3) / (mp.sqrt(mp.pi) * cs_mp ** mp.mpf("2.5"))
cfl_mp = k_mp * mp.sqrt(cs_mp) / (2 * mp.pi)
cosc_mp = CAi_abs_mp * mp.sqrt(mp.pi / 3)
cfl_hat_mp = (mp.pi ** mp.mpf("1.5") / 4) * CAi_abs_mp


def m_mp(t):
    if t < mp.mpf("1e-6"):
        return mp.pi**2 * t**2 / 12 * (1 - 7 * mp.pi**2 * t**2 / 120 + 31 * mp.pi**4 * t**4 / 7560)
    return mp.log((mp.pi * t / 2) / mp.tanh(mp.pi * t / 2))


def mp_mp(t):
    if t < mp.mpf("1e-6"):
        return mp.pi**2 * t / 6 * (1 - 7 * mp.pi**2 * t**2 / 60 + 31 * mp.pi**4 * t**4 / 2520)
    return 1 / t - mp.pi / mp.sinh(mp.pi * t)


def diff_star_t(t):
    if t < mp.mpf("1e-7"):
        return cosc_mp * (mp.pi**2 / 6 + 7 * mp.pi**2 / 240)
    H = mp.pi**2 * mp.cosh(mp.pi * t) / mp.sinh(mp.pi * t) ** 2
    return cosc_mp * H - cfl_mp * mp_mp(t) / m_mp(t) ** mp.mpf("1.5")


def diff_ce_t(t):
    if t < mp.mpf("1e-7"):
        return cosc_mp * (-mp.pi**2 / 12 + 7 * mp.pi**2 / 240)
    H = mp.pi**2 / (4 * mp.sinh(mp.pi * t / 2) ** 2)
    return cosc_mp * H - cfl_mp * mp_mp(t) / m_mp(t) ** mp.mpf("1.5")


def osc_hhat_t(t):
    return cosc_mp * mp.pi**2 / (4 * mp.cosh(mp.pi * t / 2) ** 2)


t_cut = mp.mpf(25)
I_star_tot = mp.quad(diff_star_t, [0, mp.mpf("0.1"), mp.mpf("0.5"), 2, 6, t_cut]) - 2 * cfl_mp / mp.sqrt(m_mp(t_cut))
I_ce_tot = mp.quad(diff_ce_t, [0, mp.mpf("0.1"), mp.mpf("0.5"), 2, 6, t_cut]) - 2 * cfl_mp / mp.sqrt(m_mp(t_cut))
I_hhat_tot = mp.quad(osc_hhat_t, [0, mp.mpf("0.5"), 2, 6, 20, mp.inf])

check("int_0^infty (I_osc^* - I_fl) dL = 0", abs(I_star_tot) < mp.mpf("1e-18"), f"val={mp.nstr(I_star_tot, 4)}")
check("int_0^infty (I_osc^CE - I_fl) dL = -(pi/2)*alpha_osc",
      abs(I_ce_tot + (mp.pi / 2) * cosc_mp) < mp.mpf("1e-18"),
      f"err={mp.nstr(abs(I_ce_tot + (mp.pi / 2) * cosc_mp), 4)}")
check("int_0^infty I_osc^{h_hat} dL = +(pi/2)*alpha_osc",
      abs(I_hhat_tot - (mp.pi / 2) * cosc_mp) < mp.mpf("1e-18"),
      f"err={mp.nstr(abs(I_hhat_tot - (mp.pi / 2) * cosc_mp), 4)}")

grid_t = [mp.mpf(10) ** (-4 + mp.mpf(j) / 40) for j in range(215)]
max_r_ce = max(
    (4 * mp.sqrt(3) / mp.pi) * (m_mp(t) ** mp.mpf("1.5") / mp_mp(t)) * (mp.pi**2 / (4 * mp.sinh(mp.pi * t / 2) ** 2))
    for t in grid_t
)
max_r_hhat = max(
    (4 / (mp.pi * mp.sqrt(3))) * mp.sqrt(m_mp(t)) * mp.exp(m_mp(t)) * (mp.pi**2 / (4 * mp.cosh(mp.pi * t / 2) ** 2)) / mp_mp(t)
    for t in grid_t
)
check("global r_CE(tau) < 1 on (0, 20]", max_r_ce < 1, f"max={mp.nstr(max_r_ce, 10)}")
check("global r_hhat(tau; 1) < 1 on (0, 20]", max_r_hhat < 1, f"max={mp.nstr(max_r_hhat, 10)}")


# Variational outer-damping penalties: 0.065741... vs 0.058425...
def r_star_mp(t):
    if t < mp.mpf("1e-6"):
        return 1 + mp.mpf(47) * mp.pi**2 / 240 * t**2
    return (4 * mp.sqrt(3) / mp.pi) * (m_mp(t) ** mp.mpf("1.5") / mp_mp(t)) * (mp.pi**2 * mp.cosh(mp.pi * t) / mp.sinh(mp.pi * t) ** 2)


tau1_mp = mp.findroot(lambda t: r_star_mp(t) - 1, mp.mpf("1.026"))
dk_damp_clip = (2 / mp.pi) * mp.quad(lambda t: mp.log(r_star_mp(t)) * mp.cosh(mp.pi * t) / mp.sinh(mp.pi * t) ** 2, [0, mp.mpf("0.2"), tau1_mp])
dk_damp_full = (2 / mp.pi) * mp.quad(lambda t: mp.log(r_star_mp(t)) * mp.cosh(mp.pi * t) / mp.sinh(mp.pi * t) ** 2, [0, mp.mpf("0.2"), tau1_mp, 3, 10, mp.inf])
check("variational penalty clipped [0, tau1] = 0.065741...",
      abs(dk_damp_clip - mp.mpf("0.0657414318")) < mp.mpf("1e-7"),
      f"val={mp.nstr(dk_damp_clip, 10)}")
check("variational penalty unconstrained [0, infty) = 0.058425...",
      abs(dk_damp_full - mp.mpf("0.058425")) < mp.mpf("1e-5"),
      f"val={mp.nstr(dk_damp_full, 10)}")

# S_pos = g1 + g1' - (1/4)*f1 global positivity & left-tail floor (+ negative regression on g1 + g1')
a1_mp = mp.findroot(mp.airyai, mp.mpf("-2.33810741"))
a1p_mp = mp.findroot(lambda u: mp.airyai(u, derivative=1), mp.mpf("-1.01879297"))
a1_f, a1p_f = float(a1_mp), float(a1p_mp)


def S_pos_eval(u, b=0.25):
    ai, aip, _, _ = airy(u)
    g1 = np.where(np.abs(u - a1_f) < 1e-7, airy(a1_f)[1] ** 2, (ai / (u - a1_f)) ** 2)
    g1p = np.where(np.abs(u - a1p_f) < 1e-7, (a1p_f * airy(a1p_f)[0]) ** 2, (aip / (u - a1p_f)) ** 2)
    f1 = np.where(np.abs(u - a1_f) < 1e-7, 0.0, ai**2 / (u - a1_f))
    return g1 + g1p - b * f1


u_all = np.linspace(-20.0, 12.0, 5000)
spos_all = S_pos_eval(u_all, 0.25)
x_tail = np.linspace(3.0, 200.0, 20000)
spos_scaled = S_pos_eval(-x_tail, 0.25) * (1.0 + x_tail) ** 1.5
old_scaled = S_pos_eval(-x_tail, 0.0) * (1.0 + x_tail) ** 1.5
check("S_pos = g1 + g1' - (1/4)*f1 strictly positive on [-20, 12]",
      np.all(spos_all > 0), f"min={spos_all.min():.3e}")
check("S_pos(-x)*(1+x)^{3/2} uniformly bounded below on [3, 200]",
      spos_scaled.min() > 0.05, f"min={spos_scaled.min():.5f} (theory 1/(4*pi)={1/(4*np.pi):.5f})")
check("negative regression: (g1+g1')(-x)*(1+x)^{3/2} drops to O(1/x) at Ai' zeros",
      old_scaled.min() < 2e-3, f"min={old_scaled.min():.3e}")

# =========================================================================
# [3] Exact twisted-transform identities (F_*, g1, g1') and alpha_1 = 0
# =========================================================================
print("\n== [3] Exact twisted-transform identities for F_*, g1, g1' & alpha_1 = 0", flush=True)
k_f = float(k_mp)
beta1_f = float(beta1_mp)
cs_f = float(cs_mp)
CAi_f = -float(CAi_abs_mp)
cfl_f, cosc_f, cfl_hat_f = float(cfl_mp), float(cosc_mp), float(cfl_hat_mp)
A_f = abs(a1_f) / beta1_f
def _I0_integrand(y):
    if y < mp.mpf("1e-6"):
        return mp.mpf(1) / 20
    return mp.log(6 * (mp.sinh(y) - y) / y**3) * mp.cosh(y) / mp.sinh(y) ** 2


I0_mp = mp.quad(_I0_integrand, [0, mp.mpf("0.1"), 1, 5, 20, mp.inf])
kap_m = float((-3 * mp.log(2) + I0_mp) / mp.pi**2)
kap_p = kap_m - 1.0 / np.pi
c1L_f = 9.0 * np.pi**2 / 25.0 * A_f**2
c1_excess_f = 7.0 * np.pi**2 / 75.0 * A_f**2

_gl_x, _gl_w = np.polynomial.legendre.leggauss(64)
_gl_u, _gl_wu = 0.5 * (_gl_x + 1.0), 0.5 * _gl_w


def FG_tilde(tw):
    """Exact (F_tilde_*(i*tw), g1_tilde(i*tw)) for Re(tw) >= 0."""
    tw = complex(tw)
    if abs(tw) < 1e-13:
        return 0.0j, complex(k_f)
    if tw.imag < 0:
        fc, gc = FG_tilde(np.conj(tw))
        return np.conj(fc), np.conj(gc)
    r, ang = abs(tw), np.angle(tw)
    if r <= 4.0:
        s = tw * (_gl_u**2)
        we = _gl_wu * 2.0 * np.sqrt(tw) * np.exp(a1_f * (tw - s) - (tw**3 - s**3) / 12.0)
        return (-(k_f / (2 * np.sqrt(np.pi))) * np.sum(we),
                k_f * np.exp(a1_f * tw - tw**3 / 12.0) + (k_f / (2 * np.sqrt(np.pi))) * np.sum(we * (tw - s)))
    if ang <= np.pi / 6.0:
        uc = min(1.0, 40.0 / r**2)
        s1 = tw * (1.0 - uc * _gl_u)
        we1 = uc * _gl_wu * tw * (s1 ** (-0.5)) * np.exp(a1_f * (tw - s1) - (tw**3 - s1**3) / 12.0)
        IF, Ig = np.sum(we1), np.sum(we1 * (tw - s1))
        if uc < 1.0:
            s2 = tw * (1.0 - uc) * (_gl_u**2)
            we2 = _gl_wu * 2.0 * np.sqrt(tw * (1.0 - uc)) * np.exp(a1_f * (tw - s2) - (tw**3 - s2**3) / 12.0)
            IF += np.sum(we2)
            Ig += np.sum(we2 * (tw - s2))
        return -(k_f / (2 * np.sqrt(np.pi))) * IF, k_f * np.exp(a1_f * tw - tw**3 / 12.0) + (k_f / (2 * np.sqrt(np.pi))) * Ig
    ds = np.exp(1j * np.pi / 3.0)
    v1, v2 = 60.0 / r**2, max(60.0 / r**2 + 1.0, 12.0)
    sa = tw + (v1 * _gl_u) * ds
    wea = v1 * _gl_wu * ds * (sa ** (-0.5)) * np.exp(a1_f * (tw - sa) - (tw**3 - sa**3) / 12.0)
    sb = tw + (v1 + (v2 - v1) * _gl_u) * ds
    web = (v2 - v1) * _gl_wu * ds * (sb ** (-0.5)) * np.exp(a1_f * (tw - sb) - (tw**3 - sb**3) / 12.0)
    return (+(k_f / (2 * np.sqrt(np.pi))) * (np.sum(wea) + np.sum(web)),
            +(k_f / (2 * np.sqrt(np.pi))) * (np.sum(wea * (sa - tw)) + np.sum(web * (sb - tw))))


def g1p_tilde(tw):
    """Exact g1'_tilde(i*tw) for Re(tw) >= 0 via its closed-form 1D integral."""
    tw = complex(tw)
    if abs(tw) < 1e-13:
        return complex(k_f * (-a1p_f))
    if tw.imag < 0:
        return np.conj(g1p_tilde(np.conj(tw)))
    r, ang = abs(tw), np.angle(tw)
    if r <= 4.0:
        s = tw * (_gl_u**2)
        exp_fac = np.exp(a1p_f * (tw - s) - (tw**3 - s**3) / 12.0)
        # ds = 2*tw*u du, s^{-1/2} ds = 2*sqrt(tw) du, s^{3/2} ds = 2*tw^{5/2}*u^4 du
        w_s12 = _gl_wu * 2.0 * np.sqrt(tw) * exp_fac
        w_s32 = _gl_wu * 2.0 * (tw ** 2.5) * (_gl_u**4) * exp_fac
        val = (-a1p_f * np.exp(a1p_f * tw - tw**3 / 12.0)
               - (1.0 / (2.0 * np.sqrt(np.pi))) * np.sum(w_s12)
               + (1.0 / np.sqrt(np.pi)) * np.sum((tw - s) * (-0.5 * a1p_f * w_s12 + 0.25 * w_s32)))
        return k_f * val
    if ang <= np.pi / 6.0:
        uc = min(1.0, 40.0 / r**2)
        s1 = tw * (1.0 - uc * _gl_u)
        ef1 = np.exp(a1p_f * (tw - s1) - (tw**3 - s1**3) / 12.0)
        ds1 = uc * _gl_wu * tw
        integrand1 = (-0.5 * s1 ** (-0.5) + (tw - s1) * (-0.5 * a1p_f * s1 ** (-0.5) + 0.25 * s1**1.5)) * ef1 * ds1
        tot = np.sum(integrand1)
        if uc < 1.0:
            s2 = tw * (1.0 - uc) * (_gl_u**2)
            ef2 = np.exp(a1p_f * (tw - s2) - (tw**3 - s2**3) / 12.0)
            w_s12 = _gl_wu * 2.0 * np.sqrt(tw * (1.0 - uc)) * ef2
            w_s32 = _gl_wu * 2.0 * ((tw * (1.0 - uc)) ** 2.5) * (_gl_u**4) * ef2
            tot += np.sum(-0.5 * w_s12 + (tw - s2) * (-0.5 * a1p_f * w_s12 + 0.25 * w_s32))
        return k_f * (-a1p_f * np.exp(a1p_f * tw - tw**3 / 12.0) + tot / np.sqrt(np.pi))
    ds = np.exp(1j * np.pi / 3.0)
    v1, v2 = 60.0 / r**2, max(60.0 / r**2 + 1.0, 12.0)
    sa = tw + (v1 * _gl_u) * ds
    efa = np.exp(a1p_f * (tw - sa) - (tw**3 - sa**3) / 12.0) * (v1 * _gl_wu * ds)
    sb = tw + (v1 + (v2 - v1) * _gl_u) * ds
    efb = np.exp(a1p_f * (tw - sb) - (tw**3 - sb**3) / 12.0) * ((v2 - v1) * _gl_wu * ds)
    ia = (0.5 * sa ** (-0.5) + (sa - tw) * (-0.5 * a1p_f * sa ** (-0.5) + 0.25 * sa**1.5)) * efa
    ib = (0.5 * sb ** (-0.5) + (sb - tw) * (-0.5 * a1p_f * sb ** (-0.5) + 0.25 * sb**1.5)) * efb
    return (k_f / np.sqrt(np.pi)) * (np.sum(ia) + np.sum(ib))


def Spos_tilde(tw):
    """Exact S_pos_tilde(i*tw) for S_pos = g1 + g1' - (1/4)*f1 = g1 + g1' + (1/4)*F_*."""
    ft, gt = FG_tilde(tw)
    return gt + g1p_tilde(tw) + 0.25 * ft


for label, ang in [("S_+ (+pi/3)", np.exp(1j * np.pi / 3)), ("S_- (-pi/3)", np.exp(-1j * np.pi / 3))]:
    vr, _ = quad(lambda r: ((r * ang) ** (-0.5) * np.exp(-a1_f * r * ang + (r * ang) ** 3 / 12) * ang).real, 0, 15, limit=200)
    vi, _ = quad(lambda r: ((r * ang) ** (-0.5) * np.exp(-a1_f * r * ang + (r * ang) ** 3 / 12) * ang).imag, 0, 15, limit=200)
    check(f"contour integral along {label} vanishes", abs(complex(vr, vi)) < 1e-12, f"|val|={abs(complex(vr, vi)):.2e}")

def _quad_split(func, pts):
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        v, _ = quad(func, a, b, epsabs=1e-13, epsrel=1e-13, limit=400)
        tot += v
    return tot


for tw in [0.5, 1.5, 3.0]:
    pts_a1 = [-70.0, -35.0, -15.0, -6.0, a1_f, 0.0, 10.0, 20.0]
    pts_a1p = [-70.0, -35.0, -15.0, -6.0, a1p_f, 0.0, 10.0, 20.0]
    f_dir = k_f * np.exp(-tw**3 / 12) * _quad_split(lambda u: (-airy(u)[0] ** 2 / (u - a1_f) * np.exp(tw * u)) if abs(u - a1_f) > 1e-7 else 0.0, pts_a1)
    g_dir = k_f * np.exp(-tw**3 / 12) * _quad_split(lambda u: ((airy(u)[0] / (u - a1_f)) ** 2 * np.exp(tw * u)) if abs(u - a1_f) > 1e-7 else airy(a1_f)[1] ** 2 * np.exp(tw * a1_f), pts_a1)
    gp_dir = k_f * np.exp(-tw**3 / 12) * _quad_split(lambda u: ((airy(u)[1] / (u - a1p_f)) ** 2 * np.exp(tw * u)) if abs(u - a1p_f) > 1e-7 else (a1p_f * airy(a1p_f)[0]) ** 2 * np.exp(tw * a1p_f), pts_a1p)
    ff, gf = FG_tilde(tw)
    gpf = g1p_tilde(tw)
    check(f"exact F_tilde, g1_tilde, g1'_tilde at i*{tw}",
          max(abs(f_dir - ff), abs(g_dir - gf), abs(gp_dir - gpf)) < 1e-11,
          f"errs=({abs(f_dir-ff):.1e}, {abs(g_dir-gf):.1e}, {abs(gp_dir-gpf):.1e})")

# Cross-check g1p_tilde ray deformation vs real-axis integral at tw = 2.0 + 5.0j (|tw| > 4, arg > pi/6)
tw_test = 2.0 + 5.0j
gp_ray = g1p_tilde(tw_test)
pts_c = [-20.0, -10.0, -5.0, a1p_f, 0.0, 5.0, 15.0]
gp_re = _quad_split(lambda u: (((airy(u)[1] / (u - a1p_f)) ** 2 * np.exp(tw_test * u)).real) if abs(u - a1p_f) > 1e-7 else (a1p_f * airy(a1p_f)[0]) ** 2 * np.exp(tw_test * a1p_f).real, pts_c)
gp_im = _quad_split(lambda u: (((airy(u)[1] / (u - a1p_f)) ** 2 * np.exp(tw_test * u)).imag) if abs(u - a1p_f) > 1e-7 else (a1p_f * airy(a1p_f)[0]) ** 2 * np.exp(tw_test * a1p_f).imag, pts_c)
gp_dir_c = k_f * np.exp(-tw_test**3 / 12) * complex(gp_re, gp_im)
check("g1'_tilde ray deformation matches direct integral at 2+5i",
      abs(gp_ray - gp_dir_c) < 1e-10, f"err={abs(gp_ray - gp_dir_c):.2e}")

# Verify entire-function expansion F_tilde_*(i*w) = -(k/sqrt(pi))*w^{1/2}*E(w) with alpha_1 = 0, E'(0) = 2*a1/3
tw_sm = 1e-5
f_sm, _ = FG_tilde(tw_sm)
E_sm = f_sm / (-(k_f / np.sqrt(np.pi)) * np.sqrt(tw_sm))
Ep0_num = (E_sm.real - 1.0) / tw_sm
check("entire-function expansion: alpha_1 = 0 and E'(0) = (2/3)*a1",
      abs(Ep0_num - (2.0 / 3.0) * a1_f) < 1e-4,
      f"num={Ep0_num:.8f}, exact={(2/3)*a1_f:.8f}")

# =========================================================================
# Shared Mellin-strip numerical infrastructure
# =========================================================================
_sg = (np.arange(1, 240) - 0.5) * 0.05
_ws = 0.05 / np.sinh(np.pi * _sg)


def u_r_np(xv):
    xv = np.asarray(xv, dtype=float)
    out = np.empty_like(xv)
    sm = xv < 1e-4
    out[sm] = 0.5 * np.log((1.0 - 7.0 * np.pi**2 * xv[sm] ** 2 / 60.0) / (1.0 + xv[sm] ** 2))
    xl = xv[~sm]
    mpl = np.where(xl > 50.0, 1.0 / xl, 1.0 / xl - np.pi / np.sinh(np.minimum(np.pi * xl, 300.0)))
    out[~sm] = 0.5 * np.log((6.0 / np.pi**2) * mpl / (xl * (1.0 + xl**2)))
    return out


def chi_inf(xv):
    xv = np.asarray(xv, dtype=float)
    out = np.zeros_like(xv)
    mid = (xv > 0.0) & (xv < 1.0)
    a_v, b_v = np.exp(-1.0 / xv[mid]), np.exp(-1.0 / (1.0 - xv[mid]))
    out[mid] = a_v / (a_v + b_v)
    out[xv >= 1.0] = 1.0
    return out


def tau0_np(L):
    t = np.sqrt(12.0 * L) / np.pi if L < 1.0 else (2.0 / np.pi) * np.exp(L)
    for _ in range(25):
        mt = (np.pi**2 * t**2 / 12.0) if t < 1e-5 else np.log(0.5 * np.pi * t / np.tanh(min(0.5 * np.pi * t, 100.0)))
        mpt = (np.pi**2 * t / 6.0) if t < 1e-5 else (1.0 / t - (0.0 if t > 50.0 else np.pi / np.sinh(np.pi * t)))
        tn = t - (mt - L) / mpt
        if abs(tn - t) < 1e-13 * max(1.0, t):
            return tn
        t = max(1e-12, tn)
    return t


def bspline_M(w, delta0, m=4):
    z = cs_f * delta0 * w / m
    # (1 - exp(-z))/z with safe small-z handling
    small = np.abs(z) < 1e-5
    ratio = np.where(small, 1.0 - 0.5 * z + z**2 / 6.0 - z**3 / 24.0, (1.0 - np.exp(-np.where(small, 1.0, z))) / np.where(small, 1.0, z))
    return ratio**m


def build_grid(c, taumax=3.4, w=0.01, nodes=14):
    edges = [0.0]
    tc = 1e-4 / c
    while tc < 0.01:
        edges.append(tc)
        tc *= 1.5
    edges.extend(np.linspace(0.01, taumax, int((taumax - 0.01) / w) + 1)[1:])
    gx, gw = np.polynomial.legendre.leggauss(nodes)
    e = np.array(edges)
    taus = np.concatenate([0.5 * (e[i] + e[i + 1]) + 0.5 * (e[i + 1] - e[i]) * gx for i in range(len(e) - 1)])
    wts = np.concatenate([0.5 * (e[i + 1] - e[i]) * gw for i in range(len(e) - 1)])
    return taus, wts


def prep_grid(c, taumax=3.4, w=0.01, nodes=14, need_spos=False):
    taus, wts = build_grid(c, taumax=taumax, w=w, nodes=nodes)
    zeta = 1j * taus
    im_h = (u_r_np(np.abs(taus[:, None] + _sg[None, :])) - u_r_np(np.abs(taus[:, None] - _sg[None, :]))) @ _ws
    mp_t = np.where(taus < 1e-4, np.pi**2 * taus / 6.0, 1.0 / taus - np.pi / np.sinh(np.minimum(np.pi * taus, 300.0)))
    nx, nw = np.polynomial.legendre.leggauss(24)
    pts = taus[:, None] * (0.5 * (nx + 1.0))[None, :]
    mpts = np.where(pts < 1e-4, np.pi**2 * pts**2 / 12.0, np.log(0.5 * np.pi * pts / np.tanh(np.minimum(0.5 * np.pi * pts, 100.0))))
    int_m = taus * (mpts @ (0.5 * nw))
    wbc = c * (1.0 - 1j * taus)
    Bc = (1.0 / (12.0 * wbc) - 1.0 / (360.0 * wbc**3)) - (1.0 / (12.0 * c) - 1.0 / (360.0 * c**3))
    th_m = im_h - np.arctan(taus)
    th_p = th_m - 2.0 * np.arctan(np.tanh(0.5 * np.pi * taus))
    FGl = [FG_tilde(cs_f * c ** (1 / 3) * zv) for zv in zeta]
    Fl, gl = np.array([v[0] for v in FGl]), np.array([v[1] for v in FGl])
    FGr = [FG_tilde(cs_f * c ** (1 / 3) * (1.0 - zv)) for zv in zeta]
    Fr, gr = np.array([v[0] for v in FGr]), np.array([v[1] for v in FGr])
    F1, g1v = FG_tilde(cs_f * c ** (1 / 3))
    out = dict(c=c, taus=taus, wts=wts, zeta=zeta, int_m=int_m, mp_t=mp_t, Bc=Bc,
               th_m=th_m, th_p=th_p, Fl=Fl, gl=gl, Fr=Fr, gr=gr, F1=F1, g1v=g1v)
    if need_spos:
        out["Spos_l"] = np.array([gl[i] + 0.25 * Fl[i] + g1p_tilde(cs_f * c ** (1 / 3) * zeta[i]) for i in range(len(taus))])
        out["Spos_r"] = np.array([gr[i] + 0.25 * Fr[i] + g1p_tilde(cs_f * c ** (1 / 3) * (1.0 - zeta[i])) for i in range(len(taus))])
        out["Spos_1"] = g1v + 0.25 * F1 + g1p_tilde(cs_f * c ** (1 / 3))
    return out


def eval_density(P, KW, Ls):
    c, taus, wts, int_m = P["c"], P["taus"], P["wts"], P["int_m"]
    pref = c ** (1 / 3) / np.pi
    Ls = np.asarray(Ls, dtype=float)
    out = np.empty(len(Ls))
    # Batched matrix-vector multiply for speed
    for i0 in range(0, len(Ls), 200):
        Lb = Ls[i0 : i0 + 200]
        ph = np.exp(1j * c * (np.outer(Lb, taus) - int_m[None, :]))
        out[i0 : i0 + 200] = pref * np.real(ph @ (wts * KW))
    return out


def tail_fl(s, dl):
    return np.exp(-s * dl) * (2.0 / np.sqrt(dl) - 2.0 * np.sqrt(np.pi * s) * wofz(1j * np.sqrt(s * dl)))


def tail_fl_hat(s, dl):
    return np.sqrt(np.pi / (s + 1.0)) * np.exp(-(s + 1.0) * dl) * wofz(1j * np.sqrt((s + 1.0) * dl))


_gx2, _gw2 = np.polynomial.legendre.leggauss(12)


def bump_transforms(P, dl, coef_osc, coef_fl, kind="star", coef_fl_hat=0.0, Lmax=3.8, ngrid=8001):
    """Compute Bhat(i c tau), Bhat(c(1-i tau)), Bhat(0), Bhat(c) for B(L) = chi(L/dl)[...]."""
    c, taus = P["c"], P["taus"]
    s_m, s_r = 1j * c * taus, c * (1.0 - 1j * taus)
    Bm = coef_fl * cfl_f * tail_fl(s_m, dl) + coef_fl_hat * cfl_hat_f * tail_fl_hat(s_m, dl)
    Br = coef_fl * cfl_f * tail_fl(s_r, dl) + coef_fl_hat * cfl_hat_f * tail_fl_hat(s_r, dl)
    vac0 = coef_fl * cfl_f * 2.0 / np.sqrt(dl) + coef_fl_hat * cfl_hat_f * float(np.real(tail_fl_hat(0.0, dl)))
    vacc = coef_fl * cfl_f * float(np.real(tail_fl(c, dl))) + coef_fl_hat * cfl_hat_f * float(np.real(tail_fl_hat(c, dl)))
    # Smooth transition [dl/2, dl]
    ed2 = np.linspace(0.5 * dl, dl, 25)
    L2 = np.concatenate([0.5 * (ed2[i] + ed2[i + 1]) + 0.5 * (ed2[i + 1] - ed2[i]) * _gx2 for i in range(24)])
    w2 = np.concatenate([0.5 * (ed2[i + 1] - ed2[i]) * _gw2 for i in range(24)])
    c2 = chi_inf((L2 - 0.5 * dl) / (0.5 * dl))
    wf2 = w2 * c2 * (coef_fl * cfl_f * L2 ** (-1.5) + coef_fl_hat * cfl_hat_f * L2 ** (-0.5) * np.exp(-L2))
    vac0 += np.sum(wf2)
    vacc += np.sum(wf2 * np.exp(-c * L2))
    # Oscillatory piece (decays double-exponentially)
    L3 = np.linspace(0.5 * dl, Lmax, ngrid)[1:-1]
    dL3 = (Lmax - 0.5 * dl) / (ngrid - 1)
    c3 = chi_inf((L3 - 0.5 * dl) / (0.5 * dl))
    t03 = np.array([tau0_np(L) for L in L3])
    mp3 = np.where(t03 > 40.0, 1.0 / t03, 1.0 / t03 - np.pi / np.sinh(np.minimum(np.pi * t03, 300.0)))
    if kind == "star":
        Io = np.where(t03 > 40.0, 0.0, cosc_f * (np.pi**2 * np.cosh(np.pi * t03) / np.sinh(np.pi * t03) ** 2) / mp3)
    elif kind == "ce":
        Io = np.where(t03 > 40.0, 0.0, cosc_f * (np.pi**2 / (4.0 * np.sinh(0.5 * np.pi * t03) ** 2)) / mp3)
    else:
        Io = np.where(t03 > 40.0, 0.0, cosc_f * (np.pi**2 / (4.0 * np.cosh(0.5 * np.pi * t03) ** 2)) / mp3)
    wf3 = dL3 * coef_osc * c3 * Io
    vac0 += np.sum(wf3)
    vacc += np.sum(wf3 * np.exp(-c * L3))
    for i0 in range(0, len(taus), 300):
        ts = taus[i0 : i0 + 300]
        E2 = np.exp(-1j * c * np.outer(ts, L2))
        E3 = np.exp(-1j * c * np.outer(ts, L3))
        Bm[i0 : i0 + 300] += E2 @ wf2 + E3 @ wf3
        Br[i0 : i0 + 300] += np.conj(E2) @ (wf2 * np.exp(-c * L2)) + np.conj(E3) @ (wf3 * np.exp(-c * L3))
    return Bm, Br, vac0, vacc


def seed_KW_hankel(P, eps, d=0.0):
    c, taus, zeta, mp_t, Bc = P["c"], P["taus"], P["zeta"], P["mp_t"], P["Bc"]
    th = P["th_m"] if eps == -1 else P["th_p"]
    Fl_d = P["Fl"] - d * P["gl"]
    Fr_d = P["Fr"] - d * P["gr"]
    phi1d = float(np.real((c ** (5 / 6) / CAi_f) * (P["F1"] - d * P["g1v"])))
    Hst = np.where(taus < 1e-4, 1.0 / taus**2 + np.pi**2 / 6.0, np.pi**2 * np.cosh(np.pi * taus) / np.sinh(np.pi * taus) ** 2)
    ratio = (taus**2.5 * Hst) / np.sqrt((6.0 / np.pi**2) * mp_t) * np.exp(-1j * th)
    KW = (1.0 / phi1d) * np.exp(Bc) * (-(c ** (5 / 6)) / abs(CAi_f)) * ((1.0 - zeta) ** 2.5) * Fl_d * Fr_d * ratio
    return KW, phi1d


# =========================================================================
# [4] [numerical evidence] Seed first zeros vs UCT.12 prediction (c=300,1000,3000)
# =========================================================================
print("\n== [4] [numerical evidence] Seed first zeros vs prediction (c = 300, 1000, 3000)", flush=True)
P_cache = {}
for c_val in [300.0, 1000.0, 3000.0]:
    w_grid = 0.0035 if c_val >= 2000.0 else 0.01
    P_cache[c_val] = prep_grid(c_val, taumax=3.8, w=w_grid, nodes=16, need_spos=(c_val <= 1000.0))
    P = P_cache[c_val]
    for eps in [-1, 1]:
        KW, _ = seed_KW_hankel(P, eps, d=0.0)
        kap = kap_m if eps == -1 else kap_p
        T_base = c_val / np.pi**2 + A_f * c_val ** (1 / 3) + kap
        T_langer = T_base + c1L_f * c_val ** (-1 / 3)
        T_pred = T_langer + c1_excess_f * c_val ** (-1 / 3)
        Lc = np.log(np.pi**2 * T_pred / c_val)
        Ls = np.linspace(Lc - 0.4 * c_val ** (-2 / 3), Lc + 0.6 * c_val ** (-2 / 3), 241)
        hs = eval_density(P, KW, Ls)
        idx = np.where((hs[:-1] < 0) & (hs[1:] >= 0))[0]
        assert len(idx) >= 1, f"No zero found at c={c_val}, eps={eps}"
        i = idx[0]
        Lz = Ls[i] - hs[i] * (Ls[i + 1] - Ls[i]) / (hs[i + 1] - hs[i])
        Tz = (c_val / np.pi**2) * np.exp(Lz)
        err_pred = abs(Tz - T_pred)
        err_langer = abs(Tz - T_langer)
        tol = 0.008 if c_val == 300.0 else (0.004 if c_val == 1000.0 else 0.0025)
        check(f"seed zero c={c_val:.0f} eps={eps:+d} matches T_pred (not Langer)",
              (err_pred < tol) and (err_pred < 0.35 * err_langer),
              f"T0={Tz:.4f}, pred={T_pred:.4f}, err={err_pred:.2e}, c^(2/3)*err={err_pred*c_val**(2/3):.3f}, langer_diff={err_langer:.2e}")

# =========================================================================
# [5] [numerical evidence] Band-error & amplitude verification
# =========================================================================
print("\n== [5] [numerical evidence] Airy-window, middle-band, macroscopic-band & h_hat checks", flush=True)
win_errs = {}
for c_val in [300.0, 1000.0, 3000.0]:
    P = P_cache[c_val]
    KW, _ = seed_KW_hankel(P, -1, d=0.0)
    S_grid = np.linspace(0.0, 0.7, 80)
    L_grid = np.pi**2 * S_grid * c_val ** (-2 / 3)
    h_num = eval_density(P, KW, L_grid)
    u_arg = -beta1_f * S_grid + beta1_f * kap_m * c_val ** (-1 / 3)
    h_ref = (k_f / cs_f) * np.where(np.abs(u_arg - a1_f) < 1e-7, 0.0, -airy(u_arg)[0] ** 2 / (u_arg - a1_f))
    win_errs[c_val] = float(np.max(np.abs(h_num - h_ref)))
ratio_win = (win_errs[300.0] * 300.0 ** (2 / 3)) / (win_errs[3000.0] * 3000.0 ** (2 / 3))
check("Airy-window error of seed on S in [0, 0.7] scales as O(c^{-2/3}) (c=300..3000)",
      (win_errs[3000.0] < 0.007) and (0.85 < ratio_win < 1.15),
      f"c^(2/3)*err: c=300->{win_errs[300.0]*300**(2/3):.3f}, c=1000->{win_errs[1000.0]*1000**(2/3):.3f}, c=3000->{win_errs[3000.0]*3000**(2/3):.3f}")

# Middle-band kappa_0(L) verification (Prop UCT.8(2)) on S in [1.5, 4.0] at c = 1000 and 3000
nx_k, nw_k = np.polynomial.legendre.leggauss(24)
for c_val in [1000.0, 3000.0]:
    P = P_cache[c_val]
    KW, _ = seed_KW_hankel(P, -1, d=0.0)
    S_mid = np.linspace(1.5, 4.0, 60)
    L_mid = np.pi**2 * S_mid * c_val ** (-2 / 3)
    h_mid = eval_density(P, KW, L_mid)
    t0_mid = np.array([tau0_np(L) for L in L_mid])
    pts_mid = t0_mid[:, None] * (0.5 * (nx_k + 1.0))[None, :]
    m_pmid = np.log(0.5 * np.pi * pts_mid / np.tanh(np.minimum(0.5 * np.pi * pts_mid, 100.0)))
    Phi_mid = t0_mid * L_mid - t0_mid * (m_pmid @ (0.5 * nw_k))
    kap0_mid = ((3.0 * np.pi / (4.0 * np.sqrt(3.0))) * Phi_mid) ** (2 / 3) / L_mid
    u_k0 = -kap0_mid * beta1_f * S_mid + beta1_f * kap_m * c_val ** (-1 / 3)
    u_k1 = -beta1_f * S_mid + beta1_f * kap_m * c_val ** (-1 / 3)
    ref_k0 = (k_f / cs_f) * (-airy(u_k0)[0] ** 2 / (u_k0 - a1_f))
    ref_k1 = (k_f / cs_f) * (-airy(u_k1)[0] ** 2 / (u_k1 - a1_f))
    err_k0 = float(np.max(np.abs(h_mid - ref_k0) * (c_val * np.sqrt(L_mid))))
    err_k1 = float(np.max(np.abs(h_mid - ref_k1) * (c_val * np.sqrt(L_mid))))
    check(f"middle-band kappa_0(L) beats kappa_0=1 and obeys O(c^-1 L^-1/2) at c={c_val:.0f}",
          (err_k0 < 0.6 * err_k1) and (err_k0 < 1.5),
          f"max c*L^(1/2)*|err|: kap0={err_k0:.3f} vs kap0=1:{err_k1:.3f}")

# Macroscopic-band asymptotic (uct:seed-mac) check on L in [0.4, 1.3] at c = 1000 and c = 3000
P1000 = P_cache[1000.0]
KW_m1000, _ = seed_KW_hankel(P1000, -1, d=0.0)
mac_errs = {}
L_mac = np.linspace(0.4, 1.3, 140)
t0_mac = np.array([tau0_np(L) for L in L_mac])
mp_mac = 1.0 / t0_mac - np.pi / np.sinh(np.pi * t0_mac)
pts_mac = t0_mac[:, None] * (0.5 * (nx_k + 1.0))[None, :]
m_pmac = np.log(0.5 * np.pi * pts_mac / np.tanh(np.minimum(0.5 * np.pi * pts_mac, 100.0)))
Phi_mac = t0_mac * L_mac - t0_mac * (m_pmac @ (0.5 * nw_k))
im_h_mac = (u_r_np(np.abs(t0_mac[:, None] + _sg[None, :])) - u_r_np(np.abs(t0_mac[:, None] - _sg[None, :]))) @ _ws
th_mac = im_h_mac - np.arctan(t0_mac)
for c_val in [1000.0, 3000.0]:
    P = P_cache[c_val]
    KW, _ = seed_KW_hankel(P, -1, d=0.0)
    h_mac = eval_density(P, KW, L_mac)
    Ifl_mac = cfl_f / (c_val * L_mac**1.5)
    Iosc_mac = cosc_f * (np.pi**2 * np.cosh(np.pi * t0_mac) / np.sinh(np.pi * t0_mac) ** 2) / (c_val * mp_mac)
    h_mac_pred = Ifl_mac + Iosc_mac * np.sin(c_val * Phi_mac - th_mac)
    mac_errs[c_val] = float(np.max(np.abs(h_mac - h_mac_pred) / (Ifl_mac + Iosc_mac)))
check("macroscopic-band asymptotic (uct:seed-mac) on [0.4, 1.3] shrinks as O(c^{-2/3})",
      (mac_errs[1000.0] < 0.10) and (mac_errs[3000.0] < 0.06) and (mac_errs[3000.0] < 0.65 * mac_errs[1000.0]),
      f"max rel err: c=1000->{mac_errs[1000.0]:.4f}, c=3000->{mac_errs[3000.0]:.4f}, ratio={mac_errs[3000.0]/mac_errs[1000.0]:.3f}")

# h_hat seed Airy-window amplitude O(c^{-2/3}) vs exact reference (uct:hhat-ref-id) and macroscopic envelope
hh_peaks = {}
for c_val in [300.0, 1000.0]:
    P = P_cache[c_val]
    taus, zeta, mp_t, Bc, th_m = P["taus"], P["zeta"], P["mp_t"], P["Bc"], P["th_m"]
    lam = 1.0 / c_val
    H_ce_r = np.pi**2 / (4.0 * np.cosh(0.5 * np.pi * taus) ** 2)
    ratio_hh = ((1.0 - zeta) ** 2.5) * H_ce_r * np.sqrt(taus / ((6.0 / np.pi**2) * mp_t)) * np.exp(-1j * th_m) / np.sqrt(lam + zeta)
    KW_hh = np.exp(Bc) * (-P["Fr"] * ratio_hh)
    S_hh = np.linspace(-0.2, 0.55, 50)
    L_hh = np.pi**2 * S_hh * c_val ** (-2 / 3)
    h_hh = eval_density(P, KW_hh, L_hh)
    phi1_0 = float(np.real((c_val ** (5 / 6) / CAi_f) * P["F1"]))
    u_hh = -beta1_f * S_hh + beta1_f * kap_m * c_val ** (-1 / 3)
    ref_hh = (np.pi**2.5 / (2.0 * np.sqrt(cs_f))) * abs(CAi_f) * phi1_0 * (c_val ** (-2 / 3)) * np.exp(cs_f * c_val ** (-2 / 3) * u_hh) * (airy(u_hh)[0] ** 2)
    hh_peaks[c_val] = float(np.max(h_hh))
    rel_hh_win = float(np.max(np.abs(h_hh - ref_hh)) / np.max(ref_hh))
    tol_hh = 0.08 if c_val == 300.0 else 0.04
    check(f"h_hat seed Airy-window matches c^(-2/3) Airy^2 reference (uct:hhat-ref-id) at c={c_val:.0f}",
          rel_hh_win < tol_hh, f"peak={hh_peaks[c_val]:.5f}, c^(-2/3)={c_val**(-2/3):.5f}, rel_err={rel_hh_win:.4f}")
    if c_val == 1000.0:
        L_env = np.linspace(0.25, 0.45, 250)
        h_env = eval_density(P, KW_hh, L_env)
        t0_e = np.array([tau0_np(L) for L in L_env])
        mp_e = 1.0 / t0_e - np.pi / np.sinh(np.pi * t0_e)
        Ifl_e = phi1_0 * cfl_hat_f * L_env ** (-0.5) * np.exp(-L_env) / c_val
        Iosc_e = phi1_0 * cosc_f * (np.pi**2 / (4.0 * np.cosh(0.5 * np.pi * t0_e) ** 2)) / (c_val * mp_e)
        r_e = Iosc_e / Ifl_e
        min_ratio, max_ratio = float(np.min(h_env / Ifl_e)), float(np.max(h_env / Ifl_e))
        check("h_hat seed macroscopic envelope matches 1 +- r_hhat on [0.25, 0.45] at c=1000",
              abs(min_ratio - float(np.min(1 - r_e))) < 0.06 and abs(max_ratio - float(np.max(1 + r_e))) < 0.06,
              f"num=[{min_ratio:.3f},{max_ratio:.3f}], pred=[{float(np.min(1-r_e)):.3f},{float(np.max(1+r_e)):.3f}]")
ratio_hh_amp = (hh_peaks[300.0] * 300.0 ** (2 / 3)) / (hh_peaks[1000.0] * 1000.0 ** (2 / 3))
check("h_hat window peak scales as c^{-2/3} (not c^{-1/3})",
      0.85 < ratio_hh_amp < 1.15, f"ratio of c^(2/3)*peak (300 vs 1000)={ratio_hh_amp:.4f}")

# =========================================================================
# [6] [numerical evidence] Full feasible witnesses WITH S_pos Mellin lift
# =========================================================================
print("\n== [6] [numerical evidence] Full feasible witnesses WITH S_pos B-spline lift (c = 300, 1000)", flush=True)

# Negative regression: unmodulated H_* single-seed goes strictly negative on macroscopic band
KW_bare = KW_m1000
L_reg = np.linspace(0.12, 1.2, 120)
h_bare = eval_density(P1000, KW_bare, L_reg)
Ifl_reg = cfl_f / (1000.0 * L_reg**1.5)
check("negative regression: unmodulated H_* seed dips below -0.24*I_fl at c=1000",
      np.min(h_bare / Ifl_reg) < -0.24, f"min/Ifl={np.min(h_bare / Ifl_reg):+.4f}")

# (A) Full Hankel witnesses WITH S_pos = g1 + g1' - (1/4)*f1 B-spline (m=4) lift at c = 300 and c = 1000
hankel_configs = [
    (300.0, 0.14, 0.16, 0.12, 0.65),
    (1000.0, 0.09, 0.14, 0.08, 0.55),
]
for c_val, dl, eta, eta0, delta0 in hankel_configs:
    P = P_cache[c_val]
    taus, zeta, Bc = P["taus"], P["zeta"], P["Bc"]
    M_l = bspline_M(c_val ** (1 / 3) * zeta, delta0, m=4)
    M_r = bspline_M(c_val ** (1 / 3) * (1.0 - zeta), delta0, m=4)
    Wpos_l = M_l * P["Spos_l"]
    Wpos_r = M_r * P["Spos_r"]
    Wpos_0 = k_f * (1.0 + abs(a1p_f))
    Wpos_1 = float(np.real(bspline_M(c_val ** (1 / 3), delta0, m=4) * P["Spos_1"]))
    Bm, Br, vac0, vacc = bump_transforms(P, dl, 1.0 + eta, -(1.0 - eta), kind="star")
    for eps in [-1, 1]:
        # Choose delta_* so that eps*f(0) = W(0) < 0 strictly with small margin
        vac_rest = eta0 * (Wpos_0 + eps * Wpos_1) + c_val ** (-1 / 3) * (vac0 + eps * vacc)
        d_use = max(0.01, vac_rest / k_f + 0.005)
        KW_seed, phi1d = seed_KW_hankel(P, eps, d=d_use)
        # Note: in K_0(i*tau) W(i*tau), the extra terms have (1-i*tau)^{-1/2} e^{Bc(i*tau)}
        KW_extra = np.exp(Bc) * ((1.0 - zeta) ** (-0.5)) * (
            eta0 * (Wpos_l + eps * Wpos_r) + c_val ** (-1 / 3) * (Bm + eps * Br)
        )
        KW_tot = KW_seed + KW_extra
        W0 = -k_f * d_use + vac_rest
        kap = kap_m if eps == -1 else kap_p
        T_base = c_val / np.pi**2 + A_f * c_val ** (1 / 3) + kap
        # Dense scan across Airy window, middle/transition band, and macroscopic band up to L = 3.0
        Sa = (abs(a1_f) + d_use) / beta1_f + kap * c_val ** (-1 / 3)
        L_start = np.pi**2 * (Sa + 0.02) * c_val ** (-2 / 3)
        Ls = np.unique(np.concatenate([
            np.linspace(L_start, 0.25, 450),
            np.linspace(0.25, 1.2, 300),
            np.linspace(1.2, 3.0, 150),
        ]))
        hs = eval_density(P, KW_tot, Ls)
        T_star = (c_val / np.pi**2) * np.exp(L_start)
        T_5lower = T_base + c1L_f * c_val ** (-1 / 3)
        offset = T_star - T_base
        min_val = float(np.min(hs))
        check(f"Hankel witness WITH S_pos lift (c={c_val:.0f}, eps={eps:+d}): W(0)<0, h>0 on [T*, L=3.0]",
              (W0 < 0) and (min_val > 0) and (T_star > T_5lower - 0.02) and (offset < 0.75),
              f"delta_*={d_use:.4f}, W(0)={W0:+.2e}, T*-base={offset:+.4f}, min(h)={min_val:+.3e}")

# (B) Full Cohn--Elkies pair (h_c, h_hat_c) WITH S_pos B-spline (m=4) lift at c = 300 and c = 1000
ce_configs = [
    (300.0, 0.22, 0.10, 0.05, 0.03, 1.0, 0.65),
    (1000.0, 0.14, 0.08, 0.03, 0.02, 1.0, 0.55),
]
for c_val, dl, eta, eta0, eta_hh, K3, delta0 in ce_configs:
    P = P_cache[c_val]
    taus, zeta, mp_t, Bc, th_m = P["taus"], P["zeta"], P["mp_t"], P["Bc"], P["th_m"]
    lam = 1.0 / c_val
    M_l = bspline_M(c_val ** (1 / 3) * zeta, delta0, m=4)
    M_r = bspline_M(c_val ** (1 / 3) * (1.0 - zeta), delta0, m=4)
    Wpos_l = M_l * P["Spos_l"]
    Wpos_r = M_r * P["Spos_r"]
    Wpos_0 = k_f * (1.0 + abs(a1p_f))
    Wpos_1 = float(np.real(bspline_M(c_val ** (1 / 3), delta0, m=4) * P["Spos_1"]))

    Bm_m, Bm_r, vac_Bm0, vac_Bmc = bump_transforms(P, dl, 1.0 + eta, -(1.0 - eta), kind="ce")
    # First solve origin matching h_c(0) = h_hat_c(0) for delta_* via 3-step fixed point (phi_{c,delta_*}(1) depends linearly on d)
    phi1 = float(np.real((c_val ** (5 / 6) / CAi_f) * P["F1"]))
    d_ce = 0.0
    for _ in range(4):
        Bh_m, Bh_r, vac_Bh0, vac_Bhc = bump_transforms(
            P, dl, phi1 * (1.0 + eta), K3 * eta0, kind="hhat", coef_fl_hat=-phi1 * (1.0 - eta)
        )
        # h_hat(0) = -W_{-h}(0) = k*d/sqrt(1+lam) - eta0*Wpos_0 + eta_hh*Wpos_1 - c^{-1/3}*vac_Bm0 + c^{-1/3}*vac_Bhc
        # h(0)     =  W_{h_hat}(0) = (pi^2/4)*|C_Ai|*phi1*c^{-1/3} + eta_hh*Wpos_0 - eta0*Wpos_1 + c^{-1/3}*vac_Bh0 - c^{-1/3}*vac_Bmc
        hhat0_no_d = -eta0 * Wpos_0 + eta_hh * Wpos_1 - c_val ** (-1 / 3) * vac_Bm0 + c_val ** (-1 / 3) * vac_Bhc
        h0_cur = (np.pi**2 / 4.0) * abs(CAi_f) * phi1 * c_val ** (-1 / 3) + eta_hh * Wpos_0 - eta0 * Wpos_1 + c_val ** (-1 / 3) * vac_Bh0 - c_val ** (-1 / 3) * vac_Bmc
        d_ce = (h0_cur - hhat0_no_d) / (k_f / np.sqrt(1.0 + lam))
        phi1 = float(np.real((c_val ** (5 / 6) / CAi_f) * (P["F1"] - d_ce * P["g1v"])))

    Bh_m, Bh_r, vac_Bh0, vac_Bhc = bump_transforms(
        P, dl, phi1 * (1.0 + eta), K3 * eta0, kind="hhat", coef_fl_hat=-phi1 * (1.0 - eta)
    )
    hhat0 = k_f * d_ce / np.sqrt(1.0 + lam) - eta0 * Wpos_0 + eta_hh * Wpos_1 - c_val ** (-1 / 3) * vac_Bm0 + c_val ** (-1 / 3) * vac_Bhc
    h0 = (np.pi**2 / 4.0) * abs(CAi_f) * phi1 * c_val ** (-1 / 3) + eta_hh * Wpos_0 - eta0 * Wpos_1 + c_val ** (-1 / 3) * vac_Bh0 - c_val ** (-1 / 3) * vac_Bmc

    H_ce_t = np.where(taus < 1e-4, 1.0 / taus**2 - np.pi**2 / 12.0, np.pi**2 / (4.0 * np.sinh(0.5 * np.pi * taus) ** 2))
    ratio_ce = (taus**2.5 * H_ce_t) / np.sqrt((6.0 / np.pi**2) * mp_t) * np.exp(-1j * th_m)
    KW_negh = np.exp(Bc) * (
        (P["Fl"] - d_ce * P["gl"]) * ratio_ce * np.sqrt((1.0 - zeta) / (lam + 1.0 - zeta))
        + ((1.0 - zeta) ** (-0.5)) * (eta0 * Wpos_l - eta_hh * Wpos_r + c_val ** (-1 / 3) * (Bm_m - Bh_r))
    )
    H_ce_r = np.pi**2 / (4.0 * np.cosh(0.5 * np.pi * taus) ** 2)
    ratio_hh = ((1.0 - zeta) ** 2.5) * H_ce_r * np.sqrt(taus / ((6.0 / np.pi**2) * mp_t)) * np.exp(-1j * th_m) / np.sqrt(lam + zeta)
    KW_hhat = np.exp(Bc) * (
        -(P["Fr"] - d_ce * P["gr"]) * ratio_hh
        + ((1.0 - zeta) ** (-0.5)) * (eta_hh * Wpos_l - eta0 * Wpos_r + c_val ** (-1 / 3) * (Bh_m - Bm_r))
    )

    T_base = c_val / np.pi**2 + A_f * c_val ** (1 / 3) + kap_m
    Sa_ce = (abs(a1_f) + d_ce) / beta1_f + kap_m * c_val ** (-1 / 3)
    L_start_ce = np.pi**2 * (Sa_ce + 0.03) * c_val ** (-2 / 3)
    Ls_ce = np.unique(np.concatenate([np.linspace(L_start_ce, 0.3, 300), np.linspace(0.3, 3.0, 250)]))
    negh_vals = eval_density(P, KW_negh, Ls_ce)
    Ls_hh = np.unique(np.concatenate([np.linspace(-0.02, 0.3, 300), np.linspace(0.3, 3.0, 250)]))
    hhat_vals = eval_density(P, KW_hhat, Ls_hh)
    T_star_ce = (c_val / np.pi**2) * np.exp(L_start_ce)

    # Pre-edge check: evaluate real-axis W_{h_hat}(sigma) directly on sigma in (0, 1) and vertical ratio
    sigmas = np.array([c_val ** (-1 / 3), 0.15, 0.35, 0.5, 0.7, 0.9, 1.0 - 0.5 * c_val ** (-1 / 3), 1.0 - 2.0 / c_val])
    # Compute h(sigma) via strip Poisson integral
    t_p = np.linspace(0.0, 8.0, 4001)[1:]
    dt_p = 8.0 / 4000
    ur_p = u_r_np(t_p)
    # Precompute B_{-h} and B_{h_hat} quadrature on [dl/2, 3.8]
    ed_b = np.linspace(0.5 * dl, dl, 25)
    Lb2 = np.concatenate([0.5 * (ed_b[i] + ed_b[i + 1]) + 0.5 * (ed_b[i + 1] - ed_b[i]) * _gx2 for i in range(24)])
    wb2 = np.concatenate([0.5 * (ed_b[i + 1] - ed_b[i]) * _gw2 for i in range(24)])
    cb2 = chi_inf((Lb2 - 0.5 * dl) / (0.5 * dl))
    Lb3 = np.linspace(0.5 * dl, 3.8, 3001)[1:-1]
    dLb3 = (3.8 - 0.5 * dl) / 3000
    cb3 = chi_inf((Lb3 - 0.5 * dl) / (0.5 * dl))
    t0b3 = np.array([tau0_np(L) for L in Lb3])
    mpb3 = np.where(t0b3 > 40.0, 1.0 / t0b3, 1.0 / t0b3 - np.pi / np.sinh(np.minimum(np.pi * t0b3, 300.0)))
    Io_ce3 = np.where(t0b3 > 40.0, 0.0, cosc_f * (np.pi**2 / (4.0 * np.sinh(0.5 * np.pi * t0b3) ** 2)) / mpb3)
    Io_hh3 = np.where(t0b3 > 40.0, 0.0, cosc_f * (np.pi**2 / (4.0 * np.cosh(0.5 * np.pi * t0b3) ** 2)) / mpb3)

    def W_hhat_strip(zv):
        # h(z) = int_{-inf}^{inf} u_r(t)/sin(pi*(z - i*t)) dt
        # Use symmetry u_r(-t)=u_r(t): 1/sin(pi*(z-it)) + 1/sin(pi*(z+it))
        s_term = 1.0 / np.sin(np.pi * (zv - 1j * t_p)) + 1.0 / np.sin(np.pi * (zv + 1j * t_p))
        hz = dt_p * np.sum(ur_p * s_term)
        f_r, g_r = FG_tilde(cs_f * c_val ** (1 / 3) * (1.0 - zv))
        T1 = -(f_r - d_ce * g_r) * ((1.0 - zv) ** 2) * (np.pi**2 / (4.0 * np.cos(0.5 * np.pi * zv) ** 2)) * np.exp(-hz) / np.sqrt(lam + zv)
        s_m_z, s_r_z = c_val * zv, c_val * (1.0 - zv)
        Bm_z = -(1.0 - eta) * cfl_f * tail_fl(s_r_z, dl) + np.sum(wb2 * cb2 * (-(1.0 - eta) * cfl_f * Lb2 ** (-1.5)) * np.exp(-s_r_z * Lb2)) + dLb3 * np.sum((1.0 + eta) * cb3 * Io_ce3 * np.exp(-s_r_z * Lb3))
        Bh_z = (-phi1 * (1.0 - eta) * cfl_hat_f * tail_fl_hat(s_m_z, dl) + K3 * eta0 * cfl_f * tail_fl(s_m_z, dl)
                + np.sum(wb2 * cb2 * (-phi1 * (1.0 - eta) * cfl_hat_f * Lb2 ** (-0.5) * np.exp(-Lb2) + K3 * eta0 * cfl_f * Lb2 ** (-1.5)) * np.exp(-s_m_z * Lb2))
                + dLb3 * np.sum(phi1 * (1.0 + eta) * cb3 * Io_hh3 * np.exp(-s_m_z * Lb3)))
        T2 = c_val ** (-1 / 3) * Bh_z
        T3 = -c_val ** (-1 / 3) * Bm_z
        T4 = (eta_hh * bspline_M(c_val ** (1 / 3) * zv, delta0, m=4) * Spos_tilde(cs_f * c_val ** (1 / 3) * zv)
              - eta0 * bspline_M(c_val ** (1 / 3) * (1.0 - zv), delta0, m=4) * Spos_tilde(cs_f * c_val ** (1 / 3) * (1.0 - zv)))
        return T1 + T2 + T3 + T4

    W_real_vals = np.array([np.real(W_hhat_strip(s)) for s in sigmas])
    # Check vertical ratio |W(sigma + i*tau)| / W(sigma) at sigma = 0.35 and 0.7 across tau
    max_vert_ratio = max(
        max(abs(W_hhat_strip(s + 1j * tv)) / np.real(W_hhat_strip(s)) for tv in [0.05, 0.2, 0.5, 1.0, 2.0])
        for s in [0.35, 0.7]
    )
    check(f"CE pair WITH S_pos lift (c={c_val:.0f}): h(0)=h_hat(0)>0, -h>0, h_hat>0, pre-edge W>0",
          (h0 > 0) and (abs(h0 - hhat0) < 1e-6) and (np.min(negh_vals) > 0) and (np.min(hhat_vals) > 0)
          and np.all(W_real_vals > 0) and (max_vert_ratio < 5.0),
          f"delta_*={d_ce:.4f}, h(0)={h0:.4f}, |dh0|={abs(h0-hhat0):.1e}, T*-base={T_star_ce-T_base:+.4f}, "
          f"min(-h)={np.min(negh_vals):+.2e}, min(h_hat)={np.min(hhat_vals):+.2e}, "
          f"min(W_real)={np.min(W_real_vals):+.2e}, max_vert={max_vert_ratio:.2f}")

print(f"\nElapsed: {time.time() - t_start:.1f}s", flush=True)
print("ALL_CHECKS_PASSED" if ok else "SOME_CHECKS_FAILED", flush=True)
sys.exit(0 if ok else 1)
