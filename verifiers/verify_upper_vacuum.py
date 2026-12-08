"""Window-limit vacuum balance of the comb with no omitted site (paper/upper_transfer.tex, Lemma V; formerly a research note U1-U2).
# log: verify_upper_vacuum.txt
Classes: the structural identities (1)-(3) are exact consequences of Lemma Q1 (airy_poisson.tex, Cor. D1) and are checked here
numerically; the values of d* in the table are NUMERICAL EVIDENCE (tail of the n-sum extrapolated, no rigorous tail bound).

Window limit of the paper's comb (Hexagon 2611.00174v1, lem:E-d1, lem:E-window, lem:F-window).  In the Airy variable u (u = -(3 pi/2)^{2/3} sigma,
sigma the scaled distance from the tip in units of the Airy length) the sites are u_k = -(3 pi (k - 1/4)/2)^{2/3}; the first kept site f is a simple
zero at u_f, every later site k > f is a conjugate pair u_k +- i eps_k, eps_k = eta_k (u_{k+1} - u_k) (eta_k = eta_0 = 1/4 in the paper).  The window function is
  W(u) = - Ai(u)^2 (u - u_f) prod_{k > f} ((u - u_k)^2 + eps_k^2) / prod_{k >= 1} (u - a_k)^2 ,    a_k the zeros of Ai
(entire, W < 0 on the lobe u > u_f, W > 0 on the band).  The vacuum quantity is V = int W du (lobe + band, same V-weight in the window).
Lemma Q1: V = sum_n Pi_n, Pi_n = W(a_n)/Ai'(a_n)^2, i.e.
  Pi_n = -(a_n - u_f) prod_{k > f} ((a_n - u_k)^2 + eps_k^2) / prod_{k != n} (a_n - a_k)^2 .
For the first site at u_f = a_1 - d (d > 0: later than the first Airy zero) and f = 1:
  Pi_1 = -d R_1,  R_1 = prod_{k >= 2} ((a_1 - u_k)^2 + eps_k^2)/(a_1 - a_k)^2 > 0;   Pi_n > 0 for n >= 2 and 0 <= d < a_1 - a_2, with
  Pi_n(d) = Pi_n(0) (1 - d/|a_n - a_1|) <= Pi_n(0).
Hence V(d) <= -d R_1 + E_0, E_0 := sum_{n >= 2} Pi_n(0), so V < 0 as soon as d > E_0/R_1: the vacuum inequality.
The first site then sits at counting n_f = (2/(3 pi)) |u_f|^{3/2} and the constant is A = A_opt (1 + d/|a_1|)."""
import numpy as np
np.seterr(divide='ignore')
from scipy.special import ai_zeros, airy
from scipy.optimize import brentq
KK = 12000
a, ap, _, _ = ai_zeros(KK)
c32 = 1.5*np.pi
A_OPT = 0.2766597044233893
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
def nom(k): return -(c32*(k - 0.25))**(2/3)
kk = np.arange(1, KK + 1)
un = nom(np.arange(1, KK + 2)); U = un[:KK]; Dsp = np.abs(un[1:] - un[:KK])

def build(eta_prof, f=1, d=0.0):
    e = eta_prof*Dsp
    uf = (a[f-1] - d) if f == 1 else U[f-1]
    return f, uf, e

def Pi(f, uf, e, nmax):
    out = np.zeros(nmax); K = KK
    for n in range(1, nmax + 1):
        an = a[n-1]
        num = np.zeros(K); num[f:] = np.log((an - U[f:])**2 + e[f:]**2)
        den = 2*np.log(np.abs(an - a + (kk == n))); den[n-1] = 0.0     # k != n
        L = np.log(abs(an - uf)) + (num - den).sum()
        out[n-1] = -np.sign(an - uf)*np.exp(L)
    return out

def total(f, uf, e, nmax=3000):
    P = Pi(f, uf, e, nmax); n = np.arange(1, nmax + 1); sel = n > 2*nmax//3
    X = np.vstack([np.ones(sel.sum()), n[sel]**(-1/3.)]).T
    c0, c1 = np.linalg.lstsq(X, P[sel]*n[sel]**(4/3.), rcond=None)[0]
    tail = c0*3*(nmax + .5)**(-1/3) + c1*1.5*(nmax + .5)**(-2/3)
    return P, P.sum() + tail, tail

def Wfun(x, f, uf, e):
    x = np.atleast_1d(x); out = np.empty_like(x)
    for i, xx in enumerate(x):
        v = np.log((xx - U[f:])**2 + e[f:]**2).sum() - 2*np.log(np.abs(xx - a)).sum()
        out[i] = -airy(xx)[0]**2*(xx - uf)*np.exp(v)
    return out

# (1) paper's own design (m = 1: site 1 omitted, simple zero at u_2, pairs k >= 3, eta = 1/4): Q-sum vs direct quadrature
eta = np.full(KK, 0.25)
f, uf, e = 2, U[1], eta*Dsp
P, V1, tail = total(f, uf, e, nmax=2000)
xs = np.linspace(-150, 8, 316001); W = Wfun(xs, f, uf, e)
lobe = np.trapezoid(np.where(xs > uf, W, 0), xs); band = np.trapezoid(np.where(xs < uf, W, 0), xs)
check("(1) paper's design m=1: Q-sum = direct lobe+band", abs(V1 - (lobe + band)) < 2e-4*abs(lobe),
      "(Q-sum %.6f, direct %.6f = %.6f %+.6f; band/|lobe| = %.4f; paper: scaled vacuum ratio 0.074-0.081 at finite c, <= 0.1021 for 100 cells)" % (V1, lobe + band, lobe, band, band/abs(lobe)))

# (2) exact Airy sites (eps = 0, u_k = a_k): V = -d exactly
u_save = U.copy()
U[:] = a[:KK]                                    # all sites at Airy zeros
f, uf, e = 1, a[0] - 0.05, 0.0*Dsp
P0 = Pi(f, uf, e, 50)
check("(2) exact Airy sites, eps = 0: Pi_1 = -d, Pi_n = 0 (n >= 2)", abs(P0[0] + 0.05) < 1e-12 and np.abs(P0[1:]).max() < 1e-12)
U[:] = u_save

# (3) sign and monotonicity in d
f, uf0, e = build(np.full(KK, 0.25))
P_d0 = Pi(1, a[0], e, 400)
P_d = Pi(1, a[0] - 0.3, e, 400)
check("(3) Pi_n(d) = Pi_n(0)(1 - d/|a_n - a_1|) > 0 for n >= 2", np.all(P_d[1:] > 0) and np.max(np.abs(P_d[1:]/P_d0[1:] - (1 - 0.3/np.abs(a[1:400] - a[0])))) < 1e-9)
R1 = -Pi(1, a[0] - 1.0, e, 1)[0]/1.0
print("    R_1 (eta = 1/4 all k>=2) = %.6f" % R1)

# (4) table
print("\n  design (k = 2..N: eta_*, k > N: eta_0 = 1/4; first site simple at a_1 - d)        E_0      R_1      d*      A = A_opt(1+d*/|a_1|)")
rows = []
designs = [("eta = 1/4 for all k >= 2 (paper's eta, no omitted site)", np.full(KK, 0.25)),
           ("N=30,   eta_*=0.02", np.where(kk <= 30, 0.02, 0.25)),
           ("N=100,  eta_*=0.02", np.where(kk <= 100, 0.02, 0.25)),
           ("N=300,  eta_*=0.02", np.where(kk <= 300, 0.02, 0.25)),
           ("N=1000, eta_*=0.02", np.where(kk <= 1000, 0.02, 0.25)),
           ("N=1000, eta_*=0.005", np.where(kk <= 1000, 0.005, 0.25)),
           ("N=3000, eta_*=0.005", np.where(kk <= 3000, 0.005, 0.25)),
           ("eta = 0 for all k (only the Airy-vs-WKB displacement of the sites)", np.zeros(KK))]
for name, prof in designs:
    f, uf, e = build(prof)
    nmax = 5000 if "3000" in name else 3000
    P, E0, _ = total(1, a[0], e, nmax)
    R1 = -Pi(1, a[0] - 1.0, e, 1)[0]
    dstar = E0/R1
    for _ in range(6):            # V(d) = -d R_1 + E(d), E(d) = sum_{n>=2} Pi_n(d) <= E_0 varies slowly: fixed-point iteration
        f, uf, e = build(prof, d=dstar); Pd, Vv, _ = total(1, a[0] - dstar, e, nmax)
        dstar = (Vv - Pd[0])/R1
    A = A_OPT*(1 + dstar/abs(a[0])); rows.append((name, E0, R1, dstar, A))
    print("  %-64s %.5f  %.5f  %.5f  %.5f" % (name, E0, R1, dstar, A))
check("(4a) E_0/R_1 is a valid upper bound for d* (V(d) <= -d R_1 + E_0)", all(r[3] <= (r[1] - 0.0)/r[2] + 2e-4 for r in rows))
check("(4b) eta = 1/4 throughout: A = %.4f < 0.483 (paper's A_1)" % rows[0][4], rows[0][4] < 0.483)
check("(4c) d* decreases along the family: A(N=3000, eta_*=0.005) = %.4f, within 0.003 of A_opt" % rows[-2][4], rows[-2][4] < A_OPT + 0.003 and rows[-2][3] < rows[1][3])
check("(4d) eta = 0: the vacuum threshold d* = %.2e is only the displacement of the WKB sites from the Airy zeros (A - A_opt = %.1e)" % (rows[-1][3], rows[-1][4] - A_OPT), 0 < rows[-1][3] < 1e-3)
# (5) decay of the tail terms Pi_n ~ C n^{-4/3}
f, uf, e = build(np.full(KK, 0.25)); Pn = Pi(1, a[0], e, 3000); n = np.arange(1, 3001)
print("    Pi_n n^{4/3} at n = 100, 1000, 3000: %.5f %.5f %.5f (eta = 1/4; ~ C_eta, so sum_{n>N} Pi_n ~ 3 C_eta N^{-1/3})" % tuple(Pn[[99, 999, 2999]]*n[[99, 999, 2999]]**(4/3)))
check("(5) Pi_n n^{4/3} is nearly constant (0.09-0.10) for n >= 100", np.all((Pn[99:]*n[99:]**(4/3) > 0.09) & (Pn[99:]*n[99:]**(4/3) < 0.10)))
# (6) growth hypothesis of Lemma Q1 (numerical evidence): h = W/Ai^2 = O(1/r) on circles passing between zeros, for the design eta = 1/4, d = 0.3
for eta_ in (0.25, 0.02):
    e = eta_*Dsp; uf = a[0] - 0.3; worst = 0.0
    for n in (20, 100, 400):
        r = 0.5*(abs(a[n-1]) + abs(a[n])); u = r*np.exp(1j*np.linspace(0, np.pi, 181))
        lh = np.log(u - uf) + np.log((u[:, None] - U[None, 1:])**2 + e[None, 1:]**2).sum(1) - 2*np.log(u[:, None] - a[None, :]).sum(1)
        worst = max(worst, (np.abs(np.exp(lh))*r).max())
    check("(6) eta=%.2f: sup |W/Ai^2| |u| on |u| = r_n (n = 20, 100, 400, between zeros) = %.3f < 2.5 (Q1 needs O(1/r))" % (eta_, worst), worst < 2.5)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
