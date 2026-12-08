"""Slit-plane unfolding of common/airy_poisson.tex (Theorem Q): numerical evidence for the identities and inequalities.
# log: verify_poisson_unfold.txt
f real entire, e(u) = |exp(-(4/3) u^{3/2})|, psi = |f|/e.  Unfolding u = -z^2, z in H (upper half plane):
G(z) := z f(-z^2) exp((4/3) i z^3), entire in z, |G(z)| = |z| psi(-z^2) on closed H, int_R |G| = int_{u<0} |f|.
Test functions: F1 = Ai^2/(u-a_1)  (G = z airye(-z^2)^2/(-z^2-a_1) exactly),
                f_m = int m(tau) Ai(2^{2/3}(u+tau)) dtau, m = normalised polynomial bump on [lo,hi] (tau >= 0, in class N = -5/4).
(1) branch identity (-z^2)^{3/2} = i z^3 on H, |G| = |z| psi against mpmath, and  oint_{|u|=r} psi |du| = 2 int_{S_{sqrt r}} |G||dz|.
(2) Fejer-Riesz bound  int_{S_a} |G||dz| <= (1/2) int_R |G|  for every a, and its decay in a  (so oint psi|du| <= int_{u<0}|f|).
(3) horizontal norms h(y) = int |G(x+iy)| dx  <= h(0) = ||f||_{L^1(u<0)}, decreasing to 0.
(4) pointwise Hardy bound |G(z)| <= ||f||_1/(pi Im z), i.e. psi(u) <= ||f||_1/(pi |u|^{1/2} Re sqrt u).
(5) int_R G e^{i lam x} dx = 0 for lam >= 0, i.e. int_0^inf f(-v) sin((4/3)v^{3/2} + lam sqrt v) dv = 0 (also for lam >= -2 tau_0 if supp m in [tau_0,inf)); it fails for supports in tau < 0 (outside the class) and for resonant lam < -2 tau_0.
Numerical evidence for proved statements; Theorem Q and its Lemmas are proved in airy_poisson.tex."""
import numpy as np, mpmath as mp
from scipy.special import airye, airy, ai_zeros
from numpy.polynomial.legendre import leggauss
k = 2**(2/3); a1 = float(ai_zeros(1)[0][0]); ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
def gl(lo, hi, panels, deg=20):
    x, w = leggauss(deg); e = np.linspace(lo, hi, panels+1)
    X = ((e[:-1, None]+e[1:, None])/2 + (e[1:, None]-e[:-1, None])/2*x[None, :]).ravel()
    W = ((e[1:, None]-e[:-1, None])/2*w[None, :]).ravel(); return X, W
def bump(lo, hi, p=10):
    return lambda t: np.where((t > lo) & (t < hi), (np.clip((t-lo)*(hi-t), 0, None)/(hi-lo)**2)**p, 0.0)
# psi = |f|/e(u) in a form free of overflow:  Ai(w) = airye(w) exp(-(2/3) w^{3/2}),  airye = scaled Airy of scipy
def psi_F1(u): return np.abs(airye(np.asarray(u, complex))[0])**2/np.abs(u-a1)
def make_fm(lo, hi):
    T, W = gl(lo, hi, 6, 30); mv = bump(lo, hi)(T)*W; mv = mv/mv.sum()
    def psi(u):
        u = np.atleast_1d(u).astype(complex); out = np.empty(len(u))
        for i, uu in enumerate(u):
            w = uu+T; out[i] = abs(np.sum(mv*airye(k*w)[0]*np.exp(-4/3*(w**1.5-uu**1.5))))
        return out
    def fband(v): return np.array([np.sum(mv*airy(k*(-vv+T))[0]) for vv in np.atleast_1d(v)])
    return psi, fband
fb_F1 = lambda v: airy(-v)[0]**2/(-v-a1)
Gabs = lambda psi, z: np.abs(z)*psi(-z**2)
def l1band(fb, X):
    x, w = gl(0, X, int(X**3/2)+50, 10); return np.sum(w*2*x*np.abs(fb(x**2)))
def arc(psi, a, panels=240):
    ph, w = gl(0, np.pi, panels, 20); return np.sum(w*a*Gabs(psi, a*np.exp(1j*ph)))
def hy(psi, y, X):
    x, w = gl(-X, X, int(X**3/2)+100, 10); return np.sum(w*Gabs(psi, x+1j*y))

# (1) identities
mp.mp.dps = 25; rng = np.random.default_rng(1); err_b = 0; err_G = 0
for _ in range(6):
    z = complex(rng.uniform(-2.5, 2.5), rng.uniform(0.05, 1.5)); u = -z*z
    err_b = max(err_b, abs(complex(mp.mpc(u)**mp.mpf(1.5)) - 1j*z**3))
    f = mp.airyai(u)**2/(u-a1); e = abs(mp.exp(-mp.mpf(4)/3*mp.mpc(u)**mp.mpf(1.5)))
    Gm = z*f*mp.exp(mp.mpf(4)/3*1j*z**3)       # complex G, built from the definition
    err_G = max(err_G, abs(abs(Gm) - abs(z)*float(abs(f)/e)), abs(abs(Gm) - float(Gabs(psi_F1, np.array([z]))[0])))
check("(1a) (-z^2)^{3/2} = i z^3 on H", err_b < 1e-12, "max err %.1e" % err_b)
check("(1b) |G(z)| = |z| psi(-z^2) = |z||f|/e at 6 points of H (mpmath)", err_G < 1e-10, "max err %.1e" % err_G)
for r in (9.0, 25.0):
    th, w = gl(-np.pi, np.pi, 400, 20); lhs = np.sum(w*r*psi_F1(r*np.exp(1j*th)))
    check("(1c) oint_{|u|=%g} psi|du| = 2 int_S |G||dz|" % r, abs(lhs - 2*arc(psi_F1, np.sqrt(r), 400)) < 1e-9, "%.9f" % lhs)

# (2), (3), (4), (5)
tests = [("F1=Ai^2/(u-a_1)", psi_F1, fb_F1, 14, 4)] + [("f_m, m on [%g,%g]" % (lo, hi),) + make_fm(lo, hi) + (8, 4) for lo, hi in [(1, 4), (3, 9)]]
for name, psi, fb, X, ya in tests:
    L = l1band(fb, X)
    A = [(a, arc(psi, a)) for a in (0.5, 1, 2, 4, 6, 8, 12)]
    mx = max(v for a, v in A)/(L/2)
    check("(2) %s: int_{S_a}|G||dz| <= ||f||_1/2 = %.5f for a in [0.5,12]; max ratio %.3f" % (name, L/2, mx), mx <= 1.0)
    print("     arcs:", ", ".join("a=%g: %.2e" % (a, v) for a, v in A))
    H = [hy(psi, y, X) for y in (1e-9, 0.25, 0.5, 1.0, 2.0, 4.0)]   # y = 1e-9: scipy airye is wrong at exactly real u = -x^2 - 0j
    check("(3) %s: h(y) = %s nonincreasing, h(0) = ||f||_1 = %.5f" % (name, ", ".join("%.3g" % h for h in H), L),
          all(H[i+1] <= H[i]*(1+1e-3) for i in range(5)) and abs(H[0]-L) < 2e-3*L)
    zs = np.array([x+1j*y for x in np.linspace(-6, 6, 25) for y in (0.02, 0.1, 0.5, 1.5, 4.0)])
    ratio = np.max(np.pi*zs.imag*Gabs(psi, zs))/L
    check("(4) %s: sup pi Im z |G(z)|/||f||_1 on 125 points of H = %.4f <= 1" % (name, ratio), ratio <= 1.0)
print("(5) int_R G e^{i lam x} dx / i = int_0^inf f(-v) sin((4/3)v^{3/2} + lam sqrt v) dv  (X = 16); = 0 for lam >= 0 (Lemma H applied to G e^{i lam z}):")
for lo, hi in [(1, 4), (0, 3), (3, 9), (-4, -1), (-1, 2), (-3, 0)]:
    psi, fb = make_fm(lo, hi); x, w = gl(0, 16, int(16**3/3), 10); fv = fb(x**2); n = np.sum(w*2*x*np.abs(fv))
    mom = lambda lam: np.sum(w*2*x*fv*np.sin(4/3*x**3 + lam*x))
    v = mom(0.0)
    check("(5) m on [%g,%g]: lam=0: int = %.2e (int|f| = %.3f)" % (lo, hi, v, n), (abs(v) < 1e-8*n) if lo >= 0 else (abs(v) > 1e-3*n))
    if lo >= 0:   # supp m in [lo,hi], tau >= lo: also vanishes for lam >= -2 lo (f = O(e(u) e^{-2 lo Re sqrt u}); resonance at lam = -2 tau)
        vs = [mom(l) for l in (1.0, 4.0, -2*lo + 0.5)]
        check("(5) m on [%g,%g]: moments at lam = 1, 4, %.1f: %s" % (lo, hi, -2*lo+0.5, ", ".join("%.1e" % q for q in vs)), max(abs(q) for q in vs) < 1e-8*n)
    if lo == 1:
        vs = [mom(l) for l in (-4.0, -8.0)]
        check("(5) m on [1,4]: moments at lam = -4, -8 (resonant, inside [-2 hi, -2 lo]): %s" % ", ".join("%.2e" % q for q in vs), max(abs(q) for q in vs) > 1e-2*n)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
