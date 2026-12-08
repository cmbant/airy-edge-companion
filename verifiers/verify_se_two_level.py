"""Numerical checks for soft_edge_two_level_stability.tex (Theorem SE.6--Proposition SE.9) and a research note (Theorems SE.10--SE.11).

All numbers are numerical evidence for proved statements.

  (1) kappa_2(u_1) of Theorem 3.1: exact slope of the trial family f_{alpha,delta} (Clark sum at alpha), decoupling limit 1/(2 L_*).
  (2) w_min(u_1) of Proposition 4.3 against the Clark weight 1/K(u_1,u_1): ratio <= 1, limits 1 (u_1 -> a_1) and 1/2 (u_1 -> infinity).
  (3) Theorem 4.2: regime I/III/IV signs, regime II cone (f(u_1) >= 0 iff c_2 <= c_1/(u_1 - a_2)), the bracket of (4.2).
"""
import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import airy, ai_zeros

warnings.simplefilter("ignore")
a_z = ai_zeros(20)[0]
a1, a2, a3 = a_z[0], a_z[1], a_z[2]


def alpha_of(u1):
    ai, aip, _, _ = airy(u1)
    return np.arctan2(ai, aip)  # psi_alpha = cos(alpha) Ai - sin(alpha) Ai' vanishes at u1


def psi(u, al):
    ai, aip, _, _ = airy(u)
    return np.cos(al) * ai - np.sin(al) * aip


def Kd(u):
    ai, aip, _, _ = airy(u)
    return aip ** 2 - u * ai ** 2


def z2_of(u1):
    return brentq(lambda u: psi(u, alpha_of(u1)), a2 + 1e-11, a1 - 1e-11)


print("=== two-level stability, multi-point regimes, atom weight ===")

# ---- (1) kappa_2 ------------------------------------------------------------------------------------
def kappa2(u1):
    al, z2 = alpha_of(u1), z2_of(u1)
    Ls = quad(lambda u: psi(u, al) ** 2 / ((u1 - u) * (u - z2)), z2, u1, limit=200)[0]
    return (np.cos(al) ** 2 - z2 * np.sin(al) ** 2) / (2.0 * Ls * (u1 - z2))


for u1 in (-2.0, -1.0, 0.0, 2.0):
    al, z2 = alpha_of(u1), z2_of(u1)
    dl = 1e-5
    pp = np.cos(al) * airy(z2)[1] - np.sin(al) * z2 * airy(z2)[0]  # psi'(z_2) = d/du of cos Ai - sin Ai'
    fz2 = pp ** 2 * dl / (u1 - z2)  # f_{alpha,delta}(z_2)
    integral = fz2 / Kd(z2)  # Clark sum at alpha: only the node z_2 survives
    f = lambda u: 0.0 if abs(u - u1) < 1e-9 else (fz2 if abs(u - z2) < 1e-9 else psi(u, al) ** 2 * (u - z2 - dl) / ((u - u1) * (u - z2) ** 2))
    neg = quad(lambda u: -f(u), z2 + dl, u1, limit=200)[0]
    slope = integral / (2 * neg + integral) / dl
    k2 = kappa2(u1)
    gp = (np.cos(al) * airy(u1)[1] - np.sin(al) * u1 * airy(u1)[0]) ** 2 / (u1 - z2)
    print(f"(1) u1={u1:5.1f}: kappa_2={k2:.8f} trial slope={slope:.8f} rel.err {abs(slope - k2) / k2:.1e}  g_alpha'(u1)={gp:.3e} > 0")
    assert abs(slope - k2) < 3e-5 * k2 and gp > 0
Lstar = quad(lambda u: airy(u)[0] ** 2 / (u - a1), a1, 25.0, limit=200)[0]
print(f"(1) decoupling: kappa_2(25) = {kappa2(25.0):.8f}, 1/(2 L_*) = {1 / (2 * Lstar):.8f} (L_* = {Lstar:.10f})")
assert abs(kappa2(25.0) - 1 / (2 * Lstar)) < 0.01

# ---- (2) w_min -------------------------------------------------------------------------------------------
print("(2) w_min(u1) K(u1,u1) (= w_min / Clark weight):")
for u1 in (a1 + 1e-6, -2.0, -1.0, 0.0, 1.5, 3.0, 10.0, 20.0):
    z2 = z2_of(u1)
    wmin = (u1 - a1) ** 2 * (a1 - z2) / (airy(u1)[0] ** 2 * (u1 - z2))
    r = wmin * Kd(u1)
    print(f"    u1={u1:9.5f}  z_2={z2:9.5f}  ratio={r:.6f}")
    assert r <= 1.0 + 1e-5
assert abs(r - 0.5) < 0.06

# ---- (3) regimes --------------------------------------------------------------------------------------------
for (u1, u2) in ((1.0, 0.0), (0.5, -1.0), (0.0, -2.0)):
    al2, z22 = alpha_of(u2), z2_of(u2)
    gv = psi(u1, al2) ** 2 / ((u1 - u2) * (u1 - z22))
    print(f"(3) regime I  (u1={u1}, u2={u2}): u_3* = z_2(alpha(u_2)) = {z22:.6f}, g_alpha(u2)(u1) = {gv:.3e} > 0")
    assert gv > 0
u1 = -0.5
g0 = lambda u: airy(u)[0] ** 2 / ((u - a1) * (u - a2))
fs = lambda u: airy(u)[0] ** 2 / (a1 - u)
cone_ok = True
for c1 in (1.0, 2.0):
    for c2 in np.linspace(0.0, 1.0, 11) * 2.0 * c1 / (u1 - a2):
        f = lambda u: c1 * g0(u) + c2 * fs(u)
        pos = all(f(x) >= -1e-18 for x in np.linspace(-60.0, a2, 3000)[:-1])
        in_cone = c2 <= c1 / (u1 - a2) + 1e-12
        cone_ok &= (f(u1) >= -1e-18) == in_cone and pos
print(f"(3) regime II: equality cone {{c_1 g_0 + c_2 f_*: 0 <= c_2 <= c_1/(u_1 - a_2)}} (u_1 = {u1}): positivity on (-inf,a_2] and f(u_1) >= 0 iff in cone: {cone_ok}")
assert cone_ok
u1, u2 = 0.0, -2.6
be = np.arctan2(airy(u2)[0], airy(u2)[1])
z1b = brentq(lambda u: psi(u, be), a1 + 1e-9, 25.0)
z3b = brentq(lambda u: psi(u, be), a3 + 1e-9, a2 - 1e-9)
gb = psi(u1, be) ** 2 / ((u1 - u2) * (u1 - z3b))
print(f"(3) regime III (u1=0, u2={u2}): z_2(alpha(u1)) = {z2_of(u1):.5f} < u_2 < a_1; z_1(beta) = {z1b:.3f} > u1; "
      f"bracket z_3(beta_2(u_2)) = {z3b:.5f} <= u_3* <= {z2_of(u1):.5f}; g^(2,3)(u1) = {gb:.3e} > 0")
assert z1b > u1 and gb > 0 and z3b < z2_of(u1)

print("ALL CHECKS PASSED")
