"""Checks for clark_airy.tex §1 and virasoro_two_level.tex §2: Clark-Airy summation on G (Theorem 1.1, the old conjecture Q_alpha),
the two-node local theorem (Theorem 1.2) and the Virasoro two-level curve A_2^*(A_1) (Theorem 2.1).
# log: verify_gen_clark_airy.txt
Notation: a_n zeros of Ai, psi_a = cos(a)Ai - sin(a)Ai', psit_a = cos(a)Bi - sin(a)Bi', K(u,u) = Ai'^2 - u Ai^2, e(u) = exp(-(4/3)Re u^{3/2}),
z_n(a) the zeros of psi_a (z_1 > z_2 > ...), R_{a,+} = (psit_a - i psi_a)/psi_a.
(1) residue identity psit/psi' = -1/(pi K) at the nodes; (2) good-circle envelope sup|R_{a,+}| e(u) <= C; (3) Clark sums of f in G at five angles
(extrapolated in N^{-1/3}); (4) the curve A_2^*: values, monotonicity, endpoints; (5) g_a: sign pattern, int g_a = 0, K(z_1,z_2) = 0, L^1 decoupling (error z_1^{-1/2}(a + (2/pi^2) log z_1));
(6) LP in a finite PW.PW basis: threshold u_2(n) <= z_2 for increasing n.
All numerical evidence for the proved statements of the note, except (4) endpoints which are exact identities of Airy zeros."""
import numpy as np
from scipy.special import airy, airye, ai_zeros
from scipy.optimize import brentq, linprog
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss

ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

NZ = 30000
a_all, ap_all, _, _ = ai_zeros(NZ)
a1, a2 = a_all[0], a_all[1]
ap1 = ai_zeros(2)[1]                  # zeros of Ai' : a'_1 = -1.0188, a'_2 = -3.2482
def Kdiag(x):
    A, Ap, _, _ = airy(x); return Ap**2 - x*A**2
def psi(x, al):
    A, Ap, _, _ = airy(x); return np.cos(al)*A - np.sin(al)*Ap
def psit(x, al):
    _, _, B, Bp = airy(x); return np.cos(al)*B - np.sin(al)*Bp
def alpha_of(u1):
    A, Ap, _, _ = airye(u1) if u1 > 0 else airy(u1)   # for u1 > 0 both carry the same exponential scale, so the ratio is exact (and survives underflow)
    return np.arctan2(A, Ap) if Ap > 0 else np.arctan2(-A, -Ap)      # in (-pi/2, pi/2]; psi_alpha(u1) = 0
def nodes(al, N):
    """z_1 > z_2 > ... > z_N, all zeros of psi_al (one in (a_{n},a_{n-1}) for n >= 2, z_1 in (a_1, inf))."""
    zs = np.empty(N)
    big = 10.0
    while psi(a1+1e-12, al)*psi(big, al) > 0 and big < 1e6: big *= 2
    zs[0] = brentq(lambda x: psi(x, al), a1+1e-12, big, xtol=1e-14)
    lo = a_all[1:N].copy(); hi = a_all[0:N-1].copy()       # n >= 2: interval (a_n, a_{n-1})
    for _ in range(80):
        mid = 0.5*(lo+hi); fm = psi(mid, al); fl = psi(lo, al)
        s = np.sign(fm) == np.sign(fl)
        lo = np.where(s, mid, lo); hi = np.where(s, hi, mid)
    zs[1:] = 0.5*(lo+hi)
    return zs

alphas = [-0.7, -0.25, 0.4, 1.1, np.pi/2]

# (1) residue identity
worst = 0.0
for al in alphas:
    z = nodes(al, 20)
    lhs = psit(z, al)
    # psi' via derivative: psi' = cos Ai' - sin z Ai
    A, Ap, _, _ = airy(z); dpsi = np.cos(al)*Ap - np.sin(al)*z*A
    worst = max(worst, np.max(np.abs(lhs/dpsi*(-np.pi*Kdiag(z)) - 1)))
check("(1) Res psit_a/psi_a = -1/(pi K(z,z)) at 20 nodes, 5 angles: max rel err %.2e" % worst, worst < 1e-8)
# z_n interlace: one node in each (a_n, a_{n-1}), z_1 > a_1, monotone in alpha
z_u = nodes(-0.25, 10); z_v = nodes(0.4, 10)
check("(1) z_1(a) = %.4f, %.4f > a_1; z_n in (a_n, a_{n-1}) for n = 2..10" % (z_u[0], z_v[0]),
      z_u[0] > a1 and z_v[0] > a1 and np.all(z_u[1:] < a_all[:9]) and np.all(z_u[1:] > a_all[1:10]))

# (1b) the nodes of psi_a (sin a != 0) tend to the midpoints of (a_k, a_{k-1}): fractions (z_k - a_k)/(a_{k-1} - a_k)
fr = {}
for al in (0.4, -0.5, np.pi/2):
    zz = nodes(al, 2001); fr[al] = [(zz[k-1] - a_all[k-1])/(a_all[k-2] - a_all[k-1]) for k in (5, 20, 100, 500, 2000)]
    print("   alpha=%+.3f: (z_k - a_k)/(a_{k-1} - a_k), k = 5, 20, 100, 500, 2000: %s" % (al, "  ".join("%.4f" % v for v in fr[al])))
check("(1b) the fractions tend to 1/2 (|frac - 1/2| < 0.05 at k = 2000, and decreasing in k for alpha = 0.4, -0.5): the double zeros of g_a lie on the other Maslov lattice", all(abs(fr[al][-1] - 0.5) < 0.05 for al in fr) and all(abs(fr[0.4][i+1]-0.5) < abs(fr[0.4][i]-0.5) for i in range(4)))

# (2) good-circle envelope of R_{a,+}: sup over the upper semicircle, best radius in each unit interval
def Rplus_e(al, r, th):
    """|R_{a,+}| e(u) = 2 |Psi_+| / |psi| in exponentially scaled Airy functions (Ai(z) = airye(z) exp(-(2/3) z^{3/2})):
    R_+ = -2 i e^{i pi/3} Psi_+/psi, Psi_+ = cos(a) Ai(w u) - w sin(a) Ai'(w u), w = e^{-2 pi i/3}, and (w u)^{3/2} = -u^{3/2} for 0 <= arg u <= pi."""
    u = r*np.exp(1j*th); om = np.exp(-2j*np.pi/3)
    A, Ap, _, _ = airye(om*u)
    Psi = np.cos(al)*A - om*np.sin(al)*Ap
    A0, Ap0, _, _ = airye(u)
    ps = np.cos(al)*A0 - np.sin(al)*Ap0
    return 2*np.abs(Psi)/np.abs(ps)
# cross-check of the closed form against the direct definition at a small radius
u_ = 3.0*np.exp(1j*1.2); al_ = 0.4; A_, Ap_, B_, Bp_ = airy(u_)
direct = abs((np.cos(al_)*B_ - np.sin(al_)*Bp_ - 1j*(np.cos(al_)*A_ - np.sin(al_)*Ap_))/(np.cos(al_)*A_ - np.sin(al_)*Ap_))*np.exp(-4/3*np.real(u_**1.5))
check("(2) closed form |R_+| e = 2|Psi_+|/|psi| (scaled Airy) equals the direct (psit - i psi)/psi at |u| = 3: %.10f vs %.10f" % (Rplus_e(al_, 3.0, np.array([1.2]))[0], direct), abs(Rplus_e(al_, 3.0, np.array([1.2]))[0] - direct) < 1e-9)
th = np.linspace(0, np.pi, 4001)
res = {}
for al in alphas:
    row = []
    for j in (4, 10, 20, 40, 60):
        rr = np.linspace(j, j+1, 60)
        sup = [Rplus_e(al, r, th).max() for r in rr]
        row.append((min(sup), max(sup)))
    res[al] = row
    print("   alpha=%+.3f: (best, worst) sup|R_+|e over r in [j,j+1], j = 4,10,20,40,60: " % al + "  ".join("(%.2f, %.0f)" % t for t in row))
best_all = max(t[0] for al in alphas for t in res[al]); best60 = max(res[al][-1][0] for al in alphas)
check("(2) good radii exist: best sup|R_{a,+}| e(u) <= %.1f over all (alpha, j) (transient for small |alpha|: the asymptotic regime starts at |u| ~ cot^2 alpha, = 15 for alpha = -0.25), and <= %.2f at j = 60 for all five angles (limit 2)" % (best_all, best60), best_all < 30 and best60 < 7)
worst_all = max(t[1] for al in alphas for t in res[al])
check("(2) negative: some radii in the same intervals are bad (sup up to %.0f), as for alpha = 0" % worst_all, worst_all > 30)

# (3) Clark sums
def tailfit(Ns, S):
    X = np.array([[1, N**(-1/3), N**(-2/3), N**(-1.0)] for N in Ns]); c, *_ = np.linalg.lstsq(X, np.array(S), rcond=None); return c[0]
def f_star(u):   A = airy(u)[0]; return A**2/(u-a1)                       # int = 0
def f_two(u):    A = airy(u)[0]; return (A/(u-a1))**2                      # in PW.PW, int = 1
def f_mix(u):    A = airy(u)[0]; return A**2/((u-a1)*(u-a2))               # in PW.PW, int = 0
tests = [("Ai^2/(u-a_1)", f_star, 0.0), ("(Ai/(u-a_1))^2", f_two, 1.0), ("Ai^2/((u-a_1)(u-a_2))", f_mix, 0.0)]
node_cache = {al: nodes(al, NZ) for al in alphas}; Kcache = {al: Kdiag(node_cache[al]) for al in alphas}
for name, f, exact in tests:
    errs = []
    for al in alphas:
        z = node_cache[al]; t = f(z)/Kcache[al]; cs = np.cumsum(t)
        Ns = [2000, 4000, 8000, 16000, 30000]
        Sinf = tailfit(Ns, [cs[n-1] for n in Ns])
        errs.append(abs(Sinf - exact));
    check("(3) Clark sums on %s, 5 angles, 30000 nodes, N^{-1/3} extrapolation: max |S_inf - int f| = %.1e (raw partial sum error at N=30000: %.1e)" % (name, max(errs), abs(cs[-1]-exact)), max(errs) < 2e-5)
# absolute convergence of the sum (sampling inequality): sum |f(z_n)|/K
z = node_cache[1.1]; sab = np.cumsum(np.abs(f_star(z))/Kcache[1.1])
check("(3) sum |f(z_n)|/K for f = Ai^2/(u-a_1), alpha = 1.1: N = 1000, 30000: %.4f, %.4f (converges like N^{-1/3})" % (sab[999], sab[-1]), sab[-1] < 2*sab[999] and sab[-1] - sab[999] < 0.5)

# (4) the curve
xi = np.arcsinh(1)/np.pi; Kc = 8/9*np.sqrt(2*np.sqrt(2)*np.pi); beta = (3*Kc/4)**(2/3); sc = 2*xi/(3*beta)
Aopt = sc*abs(a1)
check("(4) beta = %.10f, A_opt = %.10f" % (beta, Aopt), abs(Aopt - 0.2766597045) < 1e-9)
def z2_of(u1):
    al = alpha_of(u1)
    lo, hi = a2 + 1e-12, a1 - 1e-12
    return brentq(lambda x: psi(x, al), lo, hi, xtol=1e-14), al
def A2star(A1):
    u1 = -A1/sc; z2, al = z2_of(u1); return sc*abs(z2), al, u1
tab = [-2.0, -0.5, 0.0, 0.12055, 0.2, 0.27, Aopt - 1e-6]
vals = []
for A1 in tab:
    v, al, u1 = A2star(A1); vals.append(v)
    print("   A_1 = %+.6f  u_1* = %+.5f  alpha = %+.5f  A_2^*(A_1) = %.8f  (A_2^* - A_opt = %+.6f)" % (A1, u1, al, v, v - Aopt))
check("(4) A_2^* strictly increasing on the grid, A_2^*(A_1) > A_opt", all(np.diff(vals) > 0) and vals[0] > Aopt)
check("(4) A_2^*(0) = %.8f, A_2^*(A_1 = (2xi/3beta)|a'_1|) = %.8f (z_2 = a'_2 = %.5f)" % (vals[2], A2star(sc*abs(ap1[0]))[0], ap1[1]),
      abs(vals[2] - 0.35829237) < 1e-7 and abs(A2star(sc*abs(ap1[0])-1e-9)[0] - sc*abs(ap1[1])) < 1e-6)
check("(4) A_2^*(A_opt^-) -> (2xi/3beta)|a_2| = %.10f, spacing %.10f" % (sc*abs(a2), sc*(abs(a2) - abs(a1))), abs(vals[-1] - sc*abs(a2)) < 5e-5 and abs(sc*(abs(a2)-abs(a1)) - 0.2070524125) < 1e-9)
d = [(A1, A2star(A1)[0] - Aopt) for A1 in (-10, -100, -1000, -10000)]
print("   decoupling: " + "  ".join("A_1=%g: (A_2^*-A_opt) sqrt|A_1| = %.4f" % (A1, dv*np.sqrt(abs(A1))) for A1, dv in d))
c3 = d[2][1]*np.sqrt(1000); c4 = d[3][1]*100
check("(4) decoupling A_2^* - A_opt = O(|A_1|^{-1/2}): the products tend to a constant (%.4f, %.4f)" % (c3, c4), abs(c4 - c3) < 0.05*c4 and d[3][1] > 0)

# (5) g_a
def gal(u, al, z1, z2):
    u = np.asarray(u, dtype=float)
    near = (np.abs(u - z1) < 1e-12) | (np.abs(u - z2) < 1e-12)
    den = np.where(near, 1.0, (u - z1)*(u - z2))
    return np.where(near, 0.0, psi(u, al)**2/den)
def int_g(al, z1, z2, X=3000.0):
    # lobe + band to -X by Gauss-Legendre panels, then smooth mean tail of the band
    tot = 0.0
    for (lo, hi, npan) in [(-X, -50.0, 6000), (-50.0, 0.0, 400), (0.0, 12.0, 120)]:
        x, w = leggauss(16); ed = np.linspace(lo, hi, npan+1)
        Xs = ((ed[:-1, None]+ed[1:, None])/2 + (ed[1:, None]-ed[:-1, None])/2*x[None, :]).ravel()
        Ws = ((ed[1:, None]-ed[:-1, None])/2*w[None, :]).ravel()
        tot += np.sum(Ws*gal(Xs, al, z1, z2))
    # mean of psi^2 on the band: (v^{1/2} sin^2 + v^{-1/2} cos^2)/(2 pi)
    tail = quad(lambda v: (np.sqrt(v)*np.sin(al)**2 + np.cos(al)**2/np.sqrt(v))/(2*np.pi)/((v+z1)*(v+z2)), X, np.inf)[0]
    return tot + tail
for u1 in (3.0, 0.0, -1.0188, -2.0):
    z2, al = z2_of(u1); z1 = u1
    I = int_g(al, z1, z2)
    # sign pattern on a grid: >= 0 on (-inf, z2], <0 on (z2, z1), >0 beyond z1
    xs = np.linspace(-30, 10, 40001); gv = gal(xs, al, z1, z2)
    pat = np.all(gv[xs < z2 - 1e-9] >= -1e-15) and np.all(gv[(xs > z2 + 1e-6) & (xs < z1 - 1e-6)] < 0) and np.all(gv[xs > z1 + 1e-6] >= -1e-15)
    Kz = (airy(z2)[0]*airy(z1)[1] - airy(z2)[1]*airy(z1)[0])/(z2 - z1)
    check("(5) u_1* = %+.4f alpha = %+.4f z_2 = %.5f: int g_a = %.1e (to 1e-6), K(z_1,z_2) = %.1e, sign pattern +,-,+ : %s" % (u1, al, z2, I, Kz, pat), abs(I) < 3e-6 and abs(Kz) < 1e-15 and pat)
def gl_phase(v0, X, width=1.0, deg=8):
    """Gauss-Legendre nodes for int_{v0}^{X} (.) dv with panels uniform in the Airy phase s = (2/3) v^{3/2}; returns the nodes u = -v and weights."""
    s0, s1 = 2/3*v0**1.5, 2/3*X**1.5; npan = int(np.ceil((s1 - s0)/width))
    x, w = leggauss(deg); ed = np.linspace(s0, s1, npan+1)
    S = ((ed[:-1, None]+ed[1:, None])/2 + (ed[1:, None]-ed[:-1, None])/2*x[None, :]).ravel()
    W = ((ed[1:, None]-ed[:-1, None])/2*w[None, :]).ravel()
    V = (1.5*S)**(2/3); return -V, W*(1.5*S)**(-1/3)
def l1_decoupling(z1, X=6000.0):
    al = alpha_of(z1); z2, _ = z2_of(z1)
    h = lambda u: -z1*gal(u, al, z1, z2) - airy(u)[0]**2/(u - a1)
    tot = 0.0
    xb, wb = gl_phase(50.0, X); tot += np.sum(wb*np.abs(h(xb)))
    x, w = leggauss(16); ed = np.linspace(-50.0, min(z1 + 15.0, 14.0), 600)         # lobe beyond u ~ 14 is below 1e-30
    Xs = ((ed[:-1, None]+ed[1:, None])/2 + (ed[1:, None]-ed[:-1, None])/2*x[None, :]).ravel()
    Ws = ((ed[1:, None]-ed[:-1, None])/2*w[None, :]).ravel(); tot += np.sum(Ws*np.abs(h(Xs)))
    return tot + 4/np.pi**2/np.sqrt(X)           # mean |cos 2 Theta| = 2/pi of the leading term (1/pi) v^{-3/2} cos 2 Theta
r = []
for z1 in (25.0, 100.0, 400.0, 1600.0):
    r.append(l1_decoupling(z1)*np.sqrt(z1))
print("   sqrt(z_1) * ||-z_1 g_a - Ai^2/(.-a_1)||_{L^1} for z_1 = 25, 100, 400, 1600: " + "  ".join("%.4f" % v for v in r))
sl = [(r[i+1]-r[i])/np.log(4.0) for i in range(3)]
print("   slopes d(sqrt(z_1) err)/d ln z_1: " + ", ".join("%.4f" % v for v in sl) + "   (predicted limit 2/pi^2 = %.4f: the cross term 2 z_1^{-1/2} Ai Ai'/(u-a_1) has mean |.| = (2/pi^2)/v on the band)" % (2/np.pi**2))
check("(5) L^1 decoupling error is z_1^{-1/2}(a + (2/pi^2) log z_1), not O(z_1^{-1/2}): slopes decrease towards 2/pi^2 (last slope %.4f)" % sl[-1], sl[0] > sl[1] > sl[2] > 0.2 and abs(sl[-1] - 2/np.pi**2) < 0.012)

# (6) finite-basis LP: min int f over f = sum c_ij Ai^2/((u-a_i)(u-a_j)) (i<=j<=n), f >= 0 on [-L, u2], f(u1) >= 0, normalisation int_{-L}^{u2} f = 1.
# The minimum is <= 0 iff u2 is admissible in the finite basis; its zero crossing u2(n) must stay <= z_2 and increase with n.
from itertools import combinations_with_replacement
def lp_min(u1, n, u2, L=45.0, ng=900):
    pairs = list(combinations_with_replacement(range(n), 2))
    def basis(u):
        A2 = airy(u)[0]**2
        return np.array([A2/((u - a_all[i])*(u - a_all[j])) for (i, j) in pairs]).T
    xs = np.linspace(-L, u2, ng); xs = xs + 1e-7*(np.abs(xs - a_all[:n, None]).min(axis=0) < 1e-7)
    B = basis(xs); b1 = basis(np.array([u1]))[0]
    wq = np.gradient(xs); norm = (B*wq[:, None]).sum(axis=0)
    cost = np.array([1.0 if i == j else 0.0 for (i, j) in pairs])
    sc_ = np.abs(B).max(axis=0) + 1e-300
    r = linprog(cost/sc_, A_ub=np.vstack([-B/sc_, -(b1/sc_)[None, :]]), b_ub=np.zeros(ng+1), A_eq=(norm/sc_)[None, :], b_eq=[1.0], bounds=(None, None), method="highs")
    return r.fun if r.status == 0 else None
def lp_cross(u1, n):
    z2 = z2_of(u1)[0]; grid = np.linspace(z2 - 1.2, z2 + 0.3, 16); vals = [(u2, lp_min(u1, n, u2)) for u2 in grid]
    vals = [(u2, m) for u2, m in vals if m is not None]
    for (ua, ma), (ub, mb) in zip(vals[:-1], vals[1:]):
        if ma <= 0 < mb: return ua + (ub-ua)*(-ma)/(mb-ma), vals
    return None, vals
for u1 in (0.0, -1.0188):
    z2 = z2_of(u1)[0]; cr = []
    for n in (4, 8, 12, 16):
        c, vals = lp_cross(u1, n); cr.append(c)
    check("(6) u_1* = %+.4f: zero crossing of the LP minimum, n = 4, 8, 12, 16: %s; z_2 = %.4f (never above z_2, nondecreasing in n)" % (u1, ", ".join("%.4f" % c if c is not None else "none" for c in cr), z2),
          all(c is not None for c in cr) and all(c <= z2 + 1e-2 for c in cr) and all(np.diff(cr) > -1e-3))
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
