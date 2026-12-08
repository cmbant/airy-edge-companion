"""Checks for clark_airy.tex §3 (Theorem 3.1, the Airy Paley-Wiener-Schwartz theorem; closes research notes.
# log: verify_gen_airy_pws.txt
Notation: k = 2^{2/3}, Phi_tau(u) = Ai(k(u+tau)), f_hat(zeta) = int f(u) e^{-i zeta u} du, Ftilde(zeta) = k e^{-i zeta^3/12} f_hat(zeta), zeta in the closed upper half plane.
Facts used (exact): FT[Phi_tau](zeta) = k^{-1} e^{i zeta^3/12} e^{i zeta tau}; the cubic identity -(4/3)s^3 - i zeta s^2 - i zeta^3/12 = -(4/3)(s-s_0)^2(s+s_0/2), s_0 = -i zeta/2.
(1) the cubic identity; (2) the kernel m_n of Ai^2/(u-a_n): ODE, m(0) = m'(0) = 0, decay -c_0 tau^{-3/2}, zero mean, reconstruction at real and complex u;
(3) Ftilde(zeta) = int_0^inf e^{i zeta tau} m_1(tau) dtau at points of the upper half plane (two independent computations), and |Ftilde| <= k ||f||_1 on a grid;
(4) negative regressions: x != a_n (no decaying solution), and the left translate f(u - eps) (growth e(u - eps) > e(u)): |Ftilde| grows like e^{eps eta}.
Numerical evidence for the proved theorem (the proof is in the note)."""
import numpy as np
from scipy.special import airy, airye, ai_zeros
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
import math

ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

k = 2**(2/3); c0 = 2**(-1/3)/np.pi
a_all = ai_zeros(4)[0]; a1, a2, a3 = a_all[:3]

# (1) cubic identity
rng = np.random.default_rng(1)
s = rng.normal(size=200) + 1j*rng.normal(size=200); zt = rng.normal(size=200) + 1j*rng.normal(size=200); s0 = -1j*zt/2
lhs = -4/3*s**3 - 1j*zt*s**2 - 1j*zt**3/12; rhs = -4/3*(s - s0)**2*(s + s0/2)
check("(1) cubic saddle identity, 200 random complex (s, zeta): max err %.1e" % np.max(np.abs(lhs-rhs)), np.max(np.abs(lhs-rhs)) < 1e-12)
# exponent of the (2)=>(1) Gaussian: Re[i zeta^3/12 + i zeta u] at zeta = xi + i eta, eta = 2a, sqrt(u) = a+ib, optimal xi = -2 Im u/eta
a_, b_ = 0.7, 1.3; u = (a_+1j*b_)**2; eta = 2*a_; xi = -2*u.imag/eta
val = ((1j*(xi+1j*eta)**3/12) + 1j*(xi+1j*eta)*u).real
check("(1) saddle value of the exponent = -(4/3) Re u^{3/2}: %.12f vs %.12f" % (val, -4/3*(u**1.5).real), abs(val + 4/3*(u**1.5).real) < 1e-12)

# (2) kernel m_n(tau)
def m_exact(tau, an):
    if tau <= 0: return 0.0
    w_t = math.sqrt(tau)
    if tau <= 6.0:
        ai_t, _, bi_t, _ = airy(k*(tau+an))
        i1 = quad(lambda w: 2*airy(k*(w*w+an))[0], w_t, math.sqrt(tau+12.0), epsabs=1e-13, epsrel=1e-12, limit=200)[0]
        i2 = quad(lambda w: 2*airy(k*(w*w+an))[2], 0.0, w_t, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
        return -2*bi_t*i1 - 2*ai_t*i2
    # large tau: scaled functions (Ai e^{zeta}, Bi e^{-zeta})
    x_t = k*(tau+an); zt_ = 2/3*x_t**1.5; aie_t, _, bie_t, _ = airye(x_t)
    f1 = lambda w: 2*airye(k*(w*w+an))[0]*math.exp(zt_ - 2/3*(k*(w*w+an))**1.5)
    i1 = quad(f1, w_t, math.sqrt(tau+25.0/max(1.0, math.sqrt(x_t))), epsabs=1e-14, epsrel=1e-12, limit=200)[0]
    def f2(w):
        x = k*(w*w+an)
        return 2*airye(x)[2]*math.exp(2/3*x**1.5 - zt_) if x > 0 else 2*airy(x)[2]*math.exp(-zt_)
    i2 = quad(f2, 0.0, w_t, epsabs=1e-14, epsrel=1e-12, limit=400)[0]
    return -2*bie_t*i1 - 2*aie_t*i2

for n, an in ((1, a1), (2, a2)):
    h = 1e-3
    res = []
    for tau in (0.5, 1.0, 2.0, 5.0):
        mm = m_exact(tau-h, an); m0 = m_exact(tau, an); mp = m_exact(tau+h, an)
        res.append(abs((mp - 2*m0 + mm)/h**2/4 - (tau+an)*m0 - c0/math.sqrt(tau)))
    check("(2) n=%d: ODE (1/4)m'' - (tau+a_n) m = c_0 tau^{-1/2}, centred difference h=1e-3, residual max %.1e (scale of terms ~ 1)" % (n, max(res)), max(res) < 2e-3)
    m_small = [m_exact(t, an) for t in (1e-3, 1e-2)]
    check("(2) n=%d: m(tau) = O(tau^{3/2}) at 0: m(1e-3)/1e-3^{1.5} = %.4f, m(1e-2)/1e-2^{1.5} = %.4f" % (n, m_small[0]/1e-3**1.5, m_small[1]/1e-2**1.5), abs(m_small[0]/1e-3**1.5 - m_small[1]/1e-2**1.5) < 0.1*abs(m_small[1]/1e-2**1.5))
    tl = [m_exact(t, an)*t**1.5/(-c0) for t in (20.0, 60.0, 200.0)]
    check("(2) n=%d: decay m ~ -c_0 tau^{-3/2}: m tau^{3/2}/(-c_0) = %s (-> 1)" % (n, ", ".join("%.4f" % v for v in tl)), abs(tl[2]-1) < 0.5/200**0.5*abs(an)*3 + 0.03)

Tcut = 40.0
tot = quad(lambda t: m_exact(t, a1), 0.0, 25.0, epsabs=1e-10, limit=300)[0]
tail = -2*c0*25.0**-0.5 + 2/3*c0*a1*25.0**-1.5 - 2/5*c0*a1**2*25.0**-2.5
check("(2) int_0^inf m_1 = %.2e (exact 0; tail by the formal series -c_0 tau^{-3/2} + c_0 a_1 tau^{-5/2} - c_0 a_1^2 tau^{-7/2})" % (tot+tail), abs(tot+tail) < 5e-5)
for n, an in ((1, a1), (2, a2)):
    err = 0.0
    for u in (-3.1, -1.2, 0.4, 1.8, 0.5+1.5j, -2.0+2.0j):
        ex = airy(u)[0]**2/(u-an)
        rec = quad(lambda t: (m_exact(t, an)*airy(k*(u+t))[0]).real, 0.0, 14.0, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
        if np.iscomplexobj(u) or isinstance(u, complex):
            reci = quad(lambda t: (m_exact(t, an)*airy(k*(u+t))[0]).imag, 0.0, 14.0, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
            rec = rec + 1j*reci
        err = max(err, abs(rec - ex))
    check("(2) reconstruction Ai(u)^2/(u-a_%d) = int_0^inf m_%d(tau) Ai(k(u+tau)) dtau at 4 real and 2 complex u: max err %.1e" % (n, n, err), err < 1e-10)

# (3) Ftilde two ways
tg, wg = leggauss(24)
ms_nodes = []
def gl_nodes(lo, hi, npan):
    ed = np.linspace(lo, hi, npan+1)
    X = ((ed[:-1, None]+ed[1:, None])/2 + (ed[1:, None]-ed[:-1, None])/2*tg[None, :]).ravel()
    W = ((ed[1:, None]-ed[:-1, None])/2*wg[None, :]).ravel()
    return X, W
taus, wts = gl_nodes(0.0, 40.0, 160)
mvals = np.array([m_exact(t, a1) for t in taus])
fstar = lambda u: airy(u)[0]**2/(u - a1)
uu, uw = gl_nodes(-90.0, 40.0, 4500)       # upper limit 40 covers the saddle u = eta^2/4 of e^{eta u} f(u) for eta <= 8
fu = fstar(uu)
worst = 0.0; ratio = 0.0
zetas = [0.5j, -1.5+0.8j, 2.0+1.2j, -0.7+2.0j, 1.0+0.4j, 3.0+3.0j]
for zeta in zetas:
    Ft_a = k*np.exp(-1j*zeta**3/12)*np.sum(uw*fu*np.exp(-1j*zeta*uu))
    Ft_b = np.sum(wts*mvals*np.exp(1j*zeta*taus))
    worst = max(worst, abs(Ft_a - Ft_b))
check("(3) Ftilde(zeta) = k e^{-i zeta^3/12} f_hat(zeta) equals int_0^inf e^{i zeta tau} m_1(tau) dtau at 6 points of the upper half plane (eta >= 0.4): max diff %.1e" % worst, worst < 2e-5)
# ||f||_1 = 2 int_{a_1}^inf f (int f = 0, f >= 0 on (a_1, inf), <= 0 below)
xp, wp = gl_nodes(a1, 14.0, 400); L1 = 2*np.sum(wp*fstar(xp + 0*xp) * (xp > a1))
# sweep of the H^infty bound with the stable representation Ftilde = int_0^inf e^{i zeta tau} m_1 dtau (the direct f_hat integral loses all digits when 3 xi^2 eta/12 is large:
# |e^{-i zeta^3/12}| = e^{(3 xi^2 eta - eta^3)/12}); m_1 is exact on [0, 25] and the formal series beyond
tau1, w1 = gl_nodes(0.0, 25.0, 100); m1 = np.array([m_exact(t, a1) for t in tau1])
tau2, w2 = gl_nodes(25.0, 200.0, 700)
m2 = -c0*tau2**-1.5 + c0*a1*tau2**-2.5 - c0*a1**2*tau2**-3.5
taus_all = np.concatenate([tau1, tau2]); w_all = np.concatenate([w1, w2]); m_all = np.concatenate([m1, m2])
xs = np.linspace(-6, 6, 49); ys = np.array([0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0, 8.0, 12.0])
mx = 0.0; arg = None
for eta in ys:
    for xi in xs:
        v = abs(np.sum(w_all*m_all*np.exp(1j*(xi+1j*eta)*taus_all)))
        if v > mx: mx = v; arg = (xi, eta)
check("(3) ||f||_1 = %.6f; sup of |Ftilde| over 49 x 9 points of the upper half plane (eta >= 0.3, via m_1) = %.4f at zeta = %s <= k ||f||_1 = %.4f (H^infty bound, ratio %.3f)" % (L1, mx, arg, k*L1, mx/(k*L1)), mx <= k*L1 + 1e-9)
# decay or boundedness at large eta along the imaginary axis (no growth)
vals = [abs(k*np.exp(-1j*(1j*e)**3/12)*np.sum(uw*fu*np.exp(-1j*(1j*e)*uu))) for e in (1.0, 2.0, 4.0, 6.0)]
check("(3) |Ftilde(i eta)|, eta = 1, 2, 4, 6: %s (bounded, no exponential growth)" % ", ".join("%.4f" % v for v in vals), max(vals) <= k*L1)

# (4) negative regressions
# (4a) x != a_n: the solution with m(0) = m'(0) = 0 grows like (2 pi 2^{1/3}) Ai(x)^2 Bi(k(tau+x))
x_bad = -1.5; tau = 4.0; w_t = math.sqrt(tau)
iai = quad(lambda w: 2*airy(k*(w*w+x_bad))[0], 0, w_t)[0]; ibi = quad(lambda w: 2*airy(k*(w*w+x_bad))[2], 0, w_t)[0]
ai_b, _, bi_b, _ = airy(k*(tau+x_bad)); m_bad = 2*(bi_b*iai - ai_b*ibi)
coef = 2*np.pi*2**(1/3)*airy(x_bad)[0]**2
check("(4a) x = -1.5 not an Airy zero: m_x(4) = %.3e = %.4f Bi(k(tau+x)) = %.3e (no decaying solution)" % (m_bad, coef, coef*bi_b), abs(m_bad/(coef*bi_b) - 1) < 1e-3)
# (4b) left translate: f_eps(u) = f(u - eps), |Ftilde_eps(i eta)| = e^{eps eta}|Ftilde(i eta)|
eps_ = 1.0; ets = (1.0, 2.0, 4.0, 6.0)
vals0 = [abs(k*np.exp(-1j*(1j*e)**3/12)*np.sum(uw*fu*np.exp(-1j*(1j*e)*uu))) for e in ets]
fu_eps = fstar(uu - eps_)
valse = [abs(k*np.exp(-1j*(1j*e)**3/12)*np.sum(uw*fu_eps*np.exp(-1j*(1j*e)*uu))) for e in ets]
rat = [ve/v0/np.exp(eps_*e) for ve, v0, e in zip(valse, vals0, ets)]
check("(4b) f(u - 1) (entire, L^1, growth e(u-1) > e(u), not in G): |Ftilde(i eta)| = %s, ratio to e^{eta}|Ftilde_f| = %s: exponential growth, outside H^infty" % (", ".join("%.3f" % v for v in valse), ", ".join("%.4f" % v for v in rat)), max(abs(np.array(rat) - 1)) < 1e-3 and valse[-1] > 3*valse[0])
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
