"""Dictionary of modular_bootstrap/paper/spectral_rigidity.tex: Cardy-normalised spectral measure and the exact spectral Poisson summation (Proposition 1).
# log: verify_spectral_dictionary.txt
(1) g_vac = g(-a) - 2g(-a+1) + g(-a+2) = -2 pi int_0^inf g V dt for the odd Laguerre functionals g = L_{2k-1}(4 pi t) e^{-2 pi t} (Hexagon eq. (2-gvac-cardy)),
    V = K_a - 2K_{a-1} + K_{a-2}, K_alpha = I_0(4 pi sqrt(alpha t)).  This is the whole content of Proposition 1 for the Cardy continuum, whose
    Cardy-normalised measure is Lebesgue measure du, and it fixes the factor 2 pi in  w_n = d_n/(2 pi V(t_n) J(t_n)).
(2) the window map u(t) = -beta (sqrt(3t/c') - xi_*) c'^{2/3}, J = |dt/du| = 2 b c'^{1/3}/(3 beta), b = sqrt(3t/c'): derivative check, and the constants
    beta = kappa k_tip^{2/3} (Airy length conversions of upper_transfer.tex), 2 xi_*/(3 beta) = 0.118326 (cluster degeneracy d_n/rho_C -> 0.118326 c'^{1/3}/Ai'(a_n)^2).
(3) Proposition 1 on the pair (vacuum, Cardy continuum) at finite c for a comb-like test function with a zero structure: the identity
    int psi_g dmu = int psi_g du holds with mu = Lebesgue (trivially), so the check is that the Poisson-summed discretisation of the Cardy
    continuum on the lattice t_j = j h (spacing h << 1) reproduces g_vac up to O(h^m): Sum_j h rho_C(t_j) g(t_j) -> 2 pi int g V.
Class: exact/numerical checks of the dictionary and constants; Proposition 1 itself is proved in the note from the paper's Theorem 2 argument."""
import mpmath as mp
import numpy as np
from scipy.special import ive, eval_laguerre
from scipy.integrate import quad
mp.mp.dps = 30
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

Kf = lambda al, t: ive(0, 4*np.pi*np.sqrt(al*t))*np.exp(4*np.pi*np.sqrt(al*t))
def Vf(a, t): return Kf(a, t) - 2*Kf(a-1, t) + Kf(a-2, t)
def gf(k, t): return eval_laguerre(2*k-1, 4*np.pi*t)*np.exp(-2*np.pi*t)
def cardy_integral(a, k):
    return sum(quad(lambda t: gf(k, t)*Vf(a, t), lo, hi, epsabs=0, epsrel=1e-13, limit=200)[0] for lo, hi in ((0, 2), (2, 6), (6, 15), (15, 40), (40, 90)))
for cp in (39, 127):
    a = cp/12
    for k in (1, 2, 3):
        gvac = gf(k, -a) - 2*gf(k, -a+1) + gf(k, -a+2)
        I = cardy_integral(a, k)
        check("(1) c'=%d, L_%d: g_vac = %.10e, -2 pi int g V dt = %.10e" % (cp, 2*k-1, gvac, -2*np.pi*I), abs(gvac + 2*np.pi*I) < 1e-8*abs(gvac))

# (2) window map
xis = mp.asinh(1)/mp.pi; Kc = mp.mpf(8)/9*mp.sqrt(2*mp.sqrt(2)*mp.pi); beta = (3*Kc/4)**(mp.mpf(2)/3)
ktip = 4*mp.mpf(2)**(mp.mpf(3)/4)/(9*mp.sqrt(mp.pi)); kappa = (3*mp.pi/2)**(mp.mpf(2)/3)
check("(2) beta = kappa k_tip^{2/3}: %s vs %s" % (mp.nstr(beta, 10), mp.nstr(kappa*ktip**(mp.mpf(2)/3), 10)), abs(beta - kappa*ktip**(mp.mpf(2)/3)) < mp.mpf(10)**-12)
cp = mp.mpf(10)**6
u = lambda t: -beta*(mp.sqrt(3*t/cp) - xis)*cp**(mp.mpf(2)/3)
for b0 in (xis, xis + 0.001, xis + 0.0003):
    t0 = cp*b0**2/3
    J_num = abs(1/mp.diff(u, t0)); J_th = 2*b0*cp**(mp.mpf(1)/3)/(3*beta)
    check("(2) J(t) = |dt/du| = 2 b c'^{1/3}/(3 beta) at b = %s: %s vs %s" % (mp.nstr(b0, 8), mp.nstr(J_num, 10), mp.nstr(J_th, 10)), abs(J_num/J_th - 1) < mp.mpf(10)**-12)
coef = 2*xis/(3*beta)
check("(2) 2 xi_*/(3 beta) = %s" % mp.nstr(coef, 8), abs(coef - 0.1183264) < 1e-6)
# t_n - xibar c' of the atoms
aa = [mp.airyaizero(n) for n in (1, 2, 3)]
print("     d_n/rho_C(t_n) -> %.6f c'^{1/3}/Ai'(a_n)^2 for the cluster n; Ai'(a_n)^2 = %s" % (coef, ", ".join(mp.nstr(mp.airyai(x, derivative=1)**2, 8) for x in aa)))

# (3) discretisation of the Cardy continuum: sum_j h rho_C(t_j) g(t_j) = 2 pi int g V
a = 39/12; k = 2
exact = 2*np.pi*cardy_integral(a, k); errs = []
for h in (1/4, 1/8, 1/16):
    tj = np.arange(0, 90, h)
    S = h*2*np.pi*np.sum(gf(k, tj)*Vf(a, tj)); errs.append(abs(S - exact)); print("     h = %s: lattice sum %.12e, error %.3e" % (h, S, errs[-1]))
check("(3) the lattice-discretised Cardy measure reproduces -g_vac (errors %s)" % ", ".join("%.2e" % e for e in errs), errs[2] < errs[1] < errs[0] and errs[2] < 1e-8*abs(exact))
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
