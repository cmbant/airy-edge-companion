#!/usr/bin/env python3
"""Numerical constants of u1c_o1_upper.tex (the O(1) upper remainder for U(1)^c).

Every inequality the proof relies on is checked in 60-digit flint.arb ball arithmetic on the upper (or lower) end of a
ball; plain mpmath floats are used only for the sanity prints marked [sanity].  Exit status 1 if any check fails.

(1) Lemma O.4 (CFU map), Rouche on |tau| = 0.45 and |theta| = 0.22:
    rho_5 := log(tan r / r) - r^2/3 at r = 0.225 pi is <= log(4/pi) - pi^2/48 < 0.036;
    0.002 + 0.036 < pi^2 0.45^2 / 12;  m_F := pi^2 0.45^3/36 - 0.45 (0.002 + 0.036/5) > 0.0208;
    M_Psi := 1.0005 * 0.002 * 0.22 + pi^2 0.22^3/36 < 0.0034 < m_F;  (0.45 + 1.0005 * 0.22)/0.22^3 < 64.
(2) Lemma O.4(1), kappa_0 <= 1 + L/4 on (0, 0.002]: tau_0(L) < 0.065 and tau_0 <= 1.105 sqrt(L);
    (pi^4/600) 1.105^5 / (4 sqrt3/(3 pi)) <= 0.365 and (2/3) 0.365 <= 1/4.  [sanity] kappa_0 - 1 ~ 7L/50.
(3) Lemma O.4(3), real axis: 0.95 < tau(theta)/theta < 1.05 on [0.08, 0.2] (two polynomial margins at theta = 0.08),
    theta_0(0.002) < 0.076, 2 tau_0(0.002) < 0.0989 < 0.128, Phi'(0.128; 0.002) < -0.011.  [sanity] tau(0.18), tau(0.135).
(4) Lemma O.1 (cos^2 lemma): 1/12 - 1/240 >= 1/16 and sin 1 < 7/8.
(5) Phase-shape constants: 1 - 1/sinh 1 > 0.149, 4/(6 cosh 1) >= 1/3, (2/pi) tanh(sqrt 3) > 0.59; [sanity] grids for
    q(y) := 1/y - 1/sinh y >= y/(6 + y^2) and for the van der Corput ratio f(16a/3)/f(a) >= 3/16, f(t) = t/(6 + t^2).
(6) Band bookkeeping: middle band non-empty only for c >= (100 pi^2/0.002)^{3/2} = 3.47e8; u_0 = 2 sqrt(3 kappa_0 S) >= 34
    at S = 100 and 2 u_0 eps <= 0.1 < 0.135 at L <= 0.002; V-contour c_s (2/sqrt3)(1 + sin(pi/12)) < 3,
    pi^2/sqrt3 > 5.69, pi sqrt(500) > 70; Lemma O.5(2) (its proof is GT.2a of mellin_airy_toolkit.tex): pi^2(0.135)^2/12 - 0.0021 > 0.012, (3/4) c_s beta_1 = 3 pi^2/4 > 7,
    (pi^2/36)(8/(3 sqrt3)) < 0.43, eps (2/sqrt3) < 0.002 for c >= 3.4e8, 0.0005 + 64 (0.002)^2 < 1e-3.
(7) Named constants: beta_1, A_opt, |a_1|(6 pi)^{-1/3}; tau_0(1/2) in (0.9, 1.0) (Theorem O.11); [sanity] Fox
    kappa_{0,Fox} - 1 ~ L/10.
"""
import sys

import mpmath as mp
from flint import arb, ctx

ctx.dps = 60
mp.mp.dps = 30
PI = arb.pi()
ok = True


def check(cond, msg):
    global ok
    ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")


def A(x):
    return arb(x) if not isinstance(x, arb) else x


def lt(a, b):  # rigorous a < b for balls
    return bool(A(a) < A(b))


def hth_upper(x):  # log(tanh x / x) <= -x^2/3 + (2/15) x^4 on (0, 1]  (mellin_airy_toolkit.tex Lemma T.4(b))
    return -x * x / 3 + arb(2) / 15 * x ** 4


print("(1) Rouche margins for the CFU map")
r = arb("0.225") * PI
rho5 = (r.tan() / r).log() - r * r / 3
c45 = (4 / PI).log() - PI ** 2 / 48
print(f"  rho_5(0.225 pi) = {rho5.mid().str(6)},  log(4/pi) - pi^2/48 = {c45.mid().str(6)}")
check(lt(rho5, c45) and lt(c45, arb("0.036")), "rho_5 <= log(4/pi) - pi^2/48 < 0.036")
T = arb("0.45")
check(lt(arb("0.002") + arb("0.036"), PI ** 2 * T ** 2 / 12), "0.002 + 0.036 < pi^2 0.45^2/12 = 0.1665 (F' has two zeros)")
mF = PI ** 2 * T ** 3 / 36 - T * (arb("0.002") + arb("0.036") / 5)
MPsi = arb("1.0005") * arb("0.002") * arb("0.22") + PI ** 2 * arb("0.22") ** 3 / 36
print(f"  m_F = {mF.mid().str(6)},  M_Psi = {MPsi.mid().str(6)}")
check(lt(arb("0.0208"), mF) and lt(MPsi, arb("0.0034")) and lt(arb("0.0034"), mF), "M_Psi < 0.0034 < 0.0208 < m_F")
Hb = (T + arb("1.0005") * arb("0.22")) / arb("0.22") ** 3
check(lt(Hb, 64), f"crude |H| bound (0.45 + 1.0005*0.22)/0.22^3 = {Hb.mid().str(5)} < 64")

print("(2) kappa_0 <= 1 + L/4")
L0 = arb("0.002")
x065 = arb("0.065") * PI / 2
check(lt(L0 + hth_upper(x065), 0), "Phi'(0.065; 0.002) < 0, so tau_0(L) < 0.065 for L <= 0.002")
coef = (12 / (PI ** 2 * (1 - PI ** 2 * arb("0.065") ** 2 / 10))).sqrt()
check(lt(coef, arb("1.105")), f"tau_0 <= {coef.mid().str(6)} sqrt(L) <= 1.105 sqrt(L)")
ratio = PI ** 4 / 600 * arb("1.105") ** 5 / (4 * arb(3).sqrt() / (3 * PI))
check(lt(ratio, arb("0.365")) and lt(arb("0.365") * 2 / 3, arb("0.25")), f"(pi^4/600)1.105^5/(4sqrt3/3pi) = {ratio.mid().str(5)} <= 0.365; (2/3)0.365 <= 1/4")


def mp_phi(tau, L):
    return L * tau + mp.quad(lambda u: mp.log(mp.tanh(mp.pi * u / 2) / (mp.pi * u / 2)), [0, tau])


def mp_tau0(L):
    return mp.findroot(lambda t: L + mp.log(mp.tanh(mp.pi * t / 2) / (mp.pi * t / 2)), mp.sqrt(12 * L) / mp.pi)


def mp_kappa0(L):
    t0 = mp_tau0(L)
    return (mp_phi(t0, L) * 3 * mp.pi / (4 * mp.sqrt(3))) ** (mp.mpf(2) / 3) / L


for Lv in ["1e-4", "1e-3", "0.002"]:
    k0 = mp_kappa0(mp.mpf(Lv))
    print(f"  [sanity] L = {Lv}: kappa_0 = {mp.nstr(k0, 12)}, (kappa_0 - 1)/L = {mp.nstr((k0 - 1) / mp.mpf(Lv), 8)} (7/50 = 0.14)")
check(mp_kappa0(mp.mpf("0.002")) < 1 + mp.mpf("0.002") / 4, "[sanity] kappa_0(0.002) < 1 + 0.002/4")

print("(3) real-axis bounds of the CFU map on [0.08, 0.2]")
th = arb("0.08")
low = PI ** 2 / 36 * th ** 2 * (1 - arb("0.95") ** 3) - L0 * (arb("0.05") + L0 / 4)
up = th ** 2 * (PI ** 2 / 36 * (arb("1.05") ** 3 - 1) - PI ** 4 / 600 * arb("1.05") ** 5 * arb("0.2") ** 2) - arb("0.05") * L0
print(f"  lower margin {low.mid().str(5)}, upper margin {up.mid().str(5)} (both per unit theta, at theta = 0.08)")
check(lt(0, low) and lt(0, up), "F(0.95 theta) > Psi(theta) > F(1.05 theta) margins positive")
theta0 = 2 * arb(3).sqrt() / PI * (L0 * (1 + L0 / 4)).sqrt()
tau0b = arb("1.105") * L0.sqrt()
check(lt(theta0, arb("0.076")) and lt(tau0b, arb("0.076")), f"theta_0(0.002) = {theta0.mid().str(4)}, tau_0 bound {tau0b.mid().str(4)} < 0.076 = 0.95*0.08")
check(lt(2 * tau0b, arb("0.0989")) and lt(arb("0.0989"), arb("0.128")), "2 tau_0(0.002) < 0.0989 < 0.128 <= 0.95*0.135")
check(lt(L0 + hth_upper(arb("0.064") * PI), arb("-0.011")), "Phi'(0.128; 0.002) < -0.011")
check(lt(arb("1.05") * arb("0.18"), arb("0.20")), "tau(0.18) < 1.05*0.18 = 0.189 < 0.20")


def mp_tau_of_theta(theta, L):
    k0 = mp_kappa0(L)
    psi = k0 * L * theta - mp.pi ** 2 * theta ** 3 / 36
    t0 = mp_tau0(L)
    return mp.findroot(lambda t: mp_phi(t, L) - psi, (t0 * 1.0001, mp.mpf("0.44")), solver="bisect")


for thv in ["0.135", "0.18", "0.2"]:
    tv = mp_tau_of_theta(mp.mpf(thv), mp.mpf("0.002"))
    print(f"  [sanity] tau({thv}; 0.002) = {mp.nstr(tv, 8)}")
print("(4) cos^2 lemma")
check(lt(arb(1) / 16, arb(1) / 12 - arb(1) / 240) and lt(arb(1).sin(), arb(7) / 8), "1/12 - 1/240 >= 1/16 and sin 1 < 7/8")

print("(5) phase-shape constants")
check(lt(arb("0.149"), 1 - 1 / arb(1).sinh()), "g(1/2) = 1 - 1/sinh 1 > 0.149")
check(lt(arb(1) / 3, 4 / (6 * arb(1).cosh())), "4/(6 cosh 1) >= 1/3, so g(x) >= x^2/3 on (0, 1/2]")
check(lt(arb("0.59"), 2 / PI * arb(3).sqrt().tanh()), "(2/pi) tanh(sqrt3) > 0.59, so tau_0(L) > 0.59 e^L for L > 1")
ys = [mp.mpf(k) / 50 for k in range(1, 2001)]
check(all(1 / y - 1 / mp.sinh(y) >= y / (6 + y * y) for y in ys), "[sanity] 1/y - 1/sinh y >= y/(6 + y^2) on (0, 40]")
f = lambda t: t / (6 + t * t)
check(min(min(f(a), f(16 * a / 3)) / f(a) for a in ys) >= mp.mpf(3) / 16, "[sanity] min(f(a), f(16a/3))/f(a) >= 3/16")

print("(6) band bookkeeping")
cmid = (100 * PI ** 2 / L0) ** arb("1.5")
print(f"  middle band needs c >= (100 pi^2/0.002)^(3/2) = {cmid.mid().str(4)}")
check(lt(arb("3.4e8"), cmid) and lt(cmid, arb("3.5e8")), "3.4e8 < c_mid < 3.5e8")
check(lt(34, 2 * (3 * arb(100)).sqrt()), "u_0 >= 2 sqrt(300) > 34 at S = 100")
check(lt(4 * (3 * arb("1.0005") * L0 / PI ** 2).sqrt(), arb("0.1")), "2 u_0 eps <= 4 sqrt(3 kappa_0 L/pi^2) < 0.1 < 0.135")
cs = (PI ** 2 / 3) ** (arb(1) / 3)
s12 = (PI / 12).sin()
check(lt(cs * 2 / arb(3).sqrt() * (1 + s12), 3), f"c_s (2/sqrt3)(1 + sin(pi/12)) = {(cs * 2 / arb(3).sqrt() * (1 + s12)).mid().str(4)} < 3")
check(lt(arb("0.012"), PI ** 2 * arb("0.135") ** 2 / 12 - arb("0.0021")), "pi^2 (0.135)^2/12 - 0.0021 > 0.012")
check(lt(7, 3 * PI ** 2 / 4), "(3/4) c_s beta_1 = 3 pi^2/4 > 7, so (3/4) c_s v~ >= 7 S")
check(lt(PI ** 2 / 36 * 8 / (3 * arb(3).sqrt()), arb("0.43")), "(pi^2/36)(8/(3 sqrt3)) < 0.43")
check(lt(arb("3.4e8") ** (-arb(1) / 3) * 2 / arb(3).sqrt(), arb("0.002")), "eps (2/sqrt3) < 0.002 for c >= 3.4e8")
check(lt(arb("0.0005") + 64 * arb("0.002") ** 2, arb("0.001")), "(kappa_0 - 1) + 64 |eps w|^2 <= 0.0005 + 64 (0.002)^2 < 1e-3")
check(lt(arb("5.69"), PI ** 2 / arb(3).sqrt()) and lt(70, PI * arb(500).sqrt()), "pi^2/sqrt3 > 5.69 and pi sqrt(500) > 70")

print("(7) named constants")
a1 = arb.airy_ai_zero(1)
b1 = (PI ** 2 * arb(3).sqrt()) ** (arb(2) / 3)
aopt, a6 = -a1 / b1, -a1 * (6 * PI) ** (-arb(1) / 3)
print(f"  beta_1 = {b1.mid().str(11)}, A_opt = {aopt.mid().str(10)}, |a_1|(6 pi)^(-1/3) = {a6.mid().str(10)}")
check(lt(abs(aopt - arb("0.3523364248")), arb("1e-10")) and lt(abs(a6 - arb("0.8785451468")), arb("1e-10")),
      "A_opt = 0.3523364248, |a_1|(6pi)^(-1/3) = 0.8785451468")


def ell(x):  # log(x / tanh x)
    return (x / x.tanh()).log()


# tau_0(1/2) = 2 x_0/pi with ell(x_0) = 1/2; ell is increasing, so the bracket is certified by the signs at its ends
xa, xb = arb("0.9") * PI / 2, arb("1.0") * PI / 2
check(lt(ell(xa), arb("0.5")) and lt(arb("0.5"), ell(xb)), "tau_0(1/2) in (0.9, 1.0)")
kf = lambda L: ((L * mp.sqrt(mp.e ** L - 1) - mp.quad(lambda t: mp.log(1 + t * t), [0, mp.sqrt(mp.e ** L - 1)])) * 1.5) ** (mp.mpf(2) / 3) / L
print(f"  [sanity] Fox: (kappa_0 - 1)/L at L = 1e-4: {mp.nstr((kf(mp.mpf('1e-4')) - 1) / mp.mpf('1e-4'), 8)} (1/10)")
print("ALL PASS" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
