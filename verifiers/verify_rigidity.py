"""Constants and local picture of the rigidity theorem of modular_bootstrap/paper/rigidity.tex.
# log: verify_rigidity.txt
Rigidity: if a weakly feasible family has t_1 = xibar c' + A_opt c'^{1/3} + o(c'^{1/3}), every blow-up limit is
Phi_*(s) = (2 L_*)^{-1} Ai(-beta s)^2/(s - s_1), s_1 = |a_1|/beta, with L_* = int_{a_1}^inf Ai(u)^2/(u-a_1) du.
(1) beta = (3K/4)^{2/3}, K = (8/9) sqrt(2 sqrt2 pi), xi_* = arcsinh(1)/pi, A_opt = (2/3) xi_* |a_1|/beta = |a_1| arcsinh 1/(3 sqrt2 pi^4)^{1/3}.
(2) The normalisation forced by int|Phi| <= 1, int Phi_- >= 1/2, int Phi = 0:  int Phi_*^- = int Phi_*^+ = 1/2,
    i.e. (2 L_*)^{-1} int_{a_1}^inf Ai^2/(u-a_1) du = 1/2 and (equality of the two sides, int Phi_* = 0) int_{-inf}^{a_1} Ai^2/(a_1-u) du = int_{a_1}^inf Ai^2/(u-a_1) du.
(3) zeros: double at s_n = |a_n|/beta (n >= 2), simple at s_1; Phi_* >= 0 on [s_1,inf); lim (zeta_n - xibar c')/c'^{1/3} = (|a_n|/|a_1|) A_opt
    and lim (zeta_2 - t_1)/c^{1/3} = (|a_2|/|a_1| - 1) A_opt = 0.20705 (the second display of Conjecture 1(a)); the map s -> t.
(4) Hurwitz picture: Phi_eps = Phi_* + eps p, p > 0 entire: each double zero s_n splits into a conjugate pair at distance sqrt(eps p(s_n)/c_n); exactly two zeros in a small disc.
Class: (1)-(3) exact/numerical constants of an explicit function; the theorem itself (proved under the hypothesis, rigidity.tex) is not tested here."""
import numpy as np, mpmath as mp
from scipy.special import airy, ai_zeros
from numpy.polynomial.legendre import leggauss
mp.mp.dps = 30; ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
a = [float(mp.airyaizero(n)) for n in range(1, 7)]; a1 = a[0]
K = 8/9*np.sqrt(2*np.sqrt(2)*np.pi); beta = (3*K/4)**(2/3); xis = np.arcsinh(1)/np.pi; xibar = xis**2/3
Aopt = abs(a1)*np.arcsinh(1)/(3*np.sqrt(2)*np.pi**4)**(1/3)
check("(1) K = %.6f, beta = %.7f, xi_* = %.7f, (4/3)beta^{3/2} = K" % (K, beta, xis), abs(4/3*beta**1.5 - K) < 1e-12 and abs(beta - 1.5806563) < 1e-6)
check("(1) A_opt = (2/3)xi_*|a_1|/beta = %.10f = |a_1| arcsinh1/(3 sqrt2 pi^4)^{1/3}" % Aopt, abs(2/3*xis*abs(a1)/beta - Aopt) < 1e-13 and abs(Aopt - 0.2766597045) < 1e-9)
# (2)
I_right = mp.quad(lambda u: mp.airyai(u)**2/(u - mp.mpf(a1)), [a1, -1, 0, 1, 3, 8, 20])      # int_{a_1}^inf, rapidly convergent
Cstar = 1/(2*I_right)
check("(2) I = int_{a_1}^inf Ai^2/(u-a_1) du = %.10f, 1/(2 L_*) = 1/(2I) = %.10f (the external claim 1.21802298 is off by 2e-8; I = 0.41050127792584)" % (I_right, Cstar), abs(Cstar - 1.2180230048) < 1e-9)
def gl(lo, hi, panels, deg=10):
    x, w = leggauss(deg); e = np.linspace(lo, hi, panels+1)
    X = ((e[:-1, None]+e[1:, None])/2 + (e[1:, None]-e[:-1, None])/2*x[None, :]).ravel()
    W = ((e[1:, None]-e[:-1, None])/2*w[None, :]).ravel(); return X, W
X0 = np.sqrt(-a1); Xm = 60.0                                   # v = |u| = x^2, v from |a_1| to Xm^2
V = Xm**2
I_left_tail_corr = 1/(np.pi*np.sqrt(V))*(1 + abs(a1)/(3*V))                # exact integral of (1/(2 pi) v^{-1/2}) /(v - |a_1|) from V is 1/(pi sqrt V)(1 + |a_1|/(3V) + ...)
x2, w2 = gl(X0, Xm, int(Xm**3/2), 10); I_left = np.sum(w2*2*x2*airy(-x2**2)[0]**2/(x2**2 + a1)) + I_left_tail_corr
check("(2) int_{-inf}^{a_1} Ai^2/(a_1-u) du = %.7f vs I = %.7f: int Phi_* = 0 (tail 1/(pi sqrt V) added, V = 3600)" % (I_left, I_right), abs(I_left - float(I_right)) < 2e-6)
check("(2) int |Phi_*| = 2 I/(2 L_*) = 1 and int Phi_*^- = 1/2", abs(2*Cstar*float(I_right)*1 - 1) < 1e-12)
# (3)
s = [abs(x)/beta for x in a]; ratios = [abs(x)/abs(a1) for x in a]
print("     s_n = |a_n|/beta:", ", ".join("%.5f" % v for v in s))
check("(3) (|a_2|/|a_1| - 1) A_opt = %.7f (claimed 0.2070524; Conjecture 1(a): 0.20705)" % ((ratios[1]-1)*Aopt), abs((ratios[1]-1)*Aopt - 0.2070524) < 2e-7)
print("     (|a_n|/|a_1| - 1) A_opt, n = 2..6:", ", ".join("%.6f" % ((r-1)*Aopt) for r in ratios[1:]))
print("     NOTE: (|a_3|/|a_1| - 1) A_opt = %.6f is NOT the quantity in Conjecture 1(a)" % ((ratios[2]-1)*Aopt))
for cp in (1e6, 1e9, 1e12):
    eps = cp**(-2/3); t = lambda sv: cp*(xis + eps*sv)**2/3
    d = (t(s[1]) - t(s[0]))/cp**(1/3)
    print("     c'=%.0e: (t(s_2) - t(s_1))/c'^{1/3} = %.7f" % (cp, d))
check("(3) (t(s_2)-t(s_1))/c'^{1/3} -> (|a_2|/|a_1|-1)A_opt as c' -> infinity (c'=1e12: %.6f)" % d, abs(d - (ratios[1]-1)*Aopt) < 1e-4)
# sign of Phi_*
ss = np.concatenate([np.linspace(s[0], s[0] + 40, 20001)]); Phi = lambda sv: Cstar*airy(-beta*sv)[0]**2/(sv - s[0])
check("(3) Phi_* >= 0 on [s_1, s_1+40]; Phi_*(s) < 0 on [-5, s_1)", np.all(Phi(ss[1:]) >= 0) and np.all(Phi(np.linspace(-5, s[0]-1e-3, 500)) < 0))
# (4) Hurwitz picture
Phi_c = lambda sv, eps: Cstar*mp.airyai(-beta*sv)**2/(sv - s[0]) + eps*mp.exp(-sv**2)
for n in (1, 2, 3):                                                       # s_2, s_3, s_4
    sn = mp.mpf(s[n]); cn = Cstar*mp.airyai(-beta*sn, derivative=1)**2*beta**2/(sn - s[0])      # Phi_* ~ (c_n)(s-s_n)^2 with Ai(-b s) ~ -b Ai'(-b s_n)(s-s_n)
    for eps in (1e-8, 1e-10):
        pred = mp.sqrt(eps*mp.exp(-sn**2)/cn)
        z = mp.findroot(lambda sv: Phi_c(sv, eps), sn + 1j*pred)
        check("(4) n=%d eps=%.0e: zero at s_n + (%.3e)(+ i %.3e), predicted +- i %.3e" % (n+1, eps, float(z.real - sn), float(z.imag), float(pred)),
              abs(abs(z.imag) - pred)/pred < 1e-2 and abs(z.real - sn) < 1e-2*pred)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
