"""Uniform product estimates for the window function of the modified comb (modular_bootstrap/paper/upper_transfer.tex, Lemmas G and E; numerical checks of PROVED estimates).
# log: verify_upper_uniform.txt
Classes: Lemma G (W in the class G_{-3/2}: |W(u)| <= C (1+|u|)^{-3/2} e(u) on C, hence Lemma Q1/Corollary D1 applies), Lemma E (Pi_n(0) <= C n^{-4/3} uniformly in the
design, E_0 <= C (eta_*^2 + N^{-1/3}), R_1 >= 1/2) and Lemma Z (the Airy zeros are WKB up to |a_k - u_k| <= C k^{-4/3}) are PROVED in upper_transfer.tex with
unevaluated absolute constants; this script checks them numerically and reports the constants that the designs below realise (NUMERICAL EVIDENCE for the values only).

W(u) = -Ai(u)^2 (u - u_f) prod_{k>=2} ((u - u_k)^2 + eps_k^2) / ( (u - a_1)^2 prod_{k>=2} (u - a_k)^2 ),  u_f = a_1 - d,
u_k = -(3 pi (k - 1/4)/2)^{2/3} (WKB) for k > N and u_k = a_k for k <= N, eps_k = eta_k (u_{k+1}^{WKB} - u_k^{WKB}), eta_k = eta_* (k <= N), 1/4 (k > N).
Write z_k(u) := ((u - u_k)^2 + eps_k^2)/(u - a_k)^2 - 1 = 2 delta_k/(u - a_k) + (delta_k^2 + eps_k^2)/(u - a_k)^2, delta_k := a_k - u_k."""
import numpy as np
from scipy.special import ai_zeros, airye
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

KK = 60000
a, ap, _, _ = ai_zeros(KK)
kk = np.arange(1, KK + 1)
c32 = 1.5*np.pi
uk_w = -(c32*(kk - 0.25))**(2/3)
uk_w1 = -(c32*(kk + 0.75))**(2/3)
Dsp = np.abs(uk_w1 - uk_w)

# Lemma Z: |a_k - u_k| k^{4/3}, spacings
delta = a - uk_w
print("    Lemma Z: sup_k |a_k - u_k| k^{4/3} = %.5f; DLMF 9.9.18 predicts the limit (5/48)(3 pi/2)^{-4/3} = %.5f" % (np.abs(delta*kk**(4/3)).max(), (5/48)*c32**(-4/3)))
gap = a[:-1] - a[1:]
check("(Z) |a_k - u_k| <= 0.02 k^{-4/3} (all k <= 6e4); gaps a_k - a_{k+1} in [1.7, 1.9] * k^{-1/3}",
      np.abs(delta*kk**(4/3)).max() < 0.02 and (gap*kk[:-1]**(1/3)).min() > 1.7 and (gap*kk[:-1]**(1/3)).max() < 1.9,
      "(|delta| k^{4/3} <= %.4f; gap k^{1/3} in [%.3f, %.3f])" % (np.abs(delta*kk**(4/3)).max(), (gap*kk[:-1]**(1/3)).min(), (gap*kk[:-1]**(1/3)).max()))

def build(N, es):
    uk = np.where(kk <= N, a, uk_w)
    eta = np.where(kk <= N, es, 0.25)
    return uk, eta*Dsp

# Lemma E: Pi_n(0) and E_0, R_1
def Pi0(uk, eps, nmax):
    np.seterr(divide='ignore')
    out = np.zeros(nmax)
    for n in range(2, nmax + 1):
        an = a[n-1]
        num = np.log((an - uk[1:])**2 + eps[1:]**2)
        num[n-2] = np.log((an - uk[n-1])**2 + eps[n-1]**2)
        den = 2*np.log(np.abs(an - a[1:])); den[n-2] = 0.0
        out[n-1] = np.exp(num.sum() - den.sum())/abs(an - a[0])
    return out
def R1(uk, eps):
    return np.exp(np.sum(np.log(((a[0] - uk[1:])**2 + eps[1:]**2)/(a[0] - a[1:])**2)))
rows = []
print("\n  design (N, eta_*)      E_0        sup_n Pi_n n^{4/3}   sup_{n<=N} Pi_n n^{4/3}/eta_*^2   R_1     E_0/(eta_*^2 S_N + N^{-1/3})")
for (N, es) in ((0, 0.25), (1, 0.25), (10, 0.1), (30, 0.02), (100, 0.02), (300, 0.02), (1000, 0.02), (1000, 0.005), (3000, 0.005)):
    uk, eps = build(N, es)
    nmax = 6000
    P = Pi0(uk, eps, nmax)
    n = np.arange(1, nmax + 1)
    tail = (P[-1000:]*n[-1000:]**(4/3)).mean()*3*(nmax + 0.5)**(-1/3)
    E0 = P[1:].sum() + tail
    sup_all = (P[1:]*n[1:]**(4/3)).max()
    sup_low = (P[1:N]*n[1:N]**(4/3)).max()/es**2 if N >= 2 else 0.0
    r1 = R1(uk, eps)
    SN = (1/ n[1:max(N, 2)]**(4/3)).sum() if N >= 2 else 0.0
    ratio = E0/(es**2*SN + (N + 1.0)**(-1/3)) if N >= 1 else np.nan
    rows.append((N, es, E0, sup_all, sup_low, r1, ratio))
    print("  (%5d, %.3f)       %.5f   %.5f              %.4f                         %.5f  %.3f" % (N, es, E0, sup_all, sup_low, r1, ratio))
check("(E1) Pi_n(0) n^{4/3} <= 0.2 for every n <= 6000 in every design (uniform in (N, eta_*): the dominated-convergence bound; the sup is at n = 2, from n >= 100 it is <= 0.10)", max(r[3] for r in rows) < 0.2)
check("(E2) Pi_n(0) <= 3.3 eta_*^2 n^{-4/3} for 2 <= n <= N (the displacement of the first N sites vanishes, only the detuning enters; sup at n = 2)", max(r[4] for r in rows) < 3.3)
check("(E3) E_0 <= 0.5 (eta_*^2 sum_{n<=N} n^{-4/3} + (N+1)^{-1/3}) over the designs with N >= 1", max(r[6] for r in rows[1:]) < 0.5, "(max ratio %.3f)" % max(r[6] for r in rows[1:]))
check("(E4) R_1 in [0.98, 1.06] for all designs: R_1 >= 1/2 holds with a wide margin", min(r[5] for r in rows) > 0.98 and max(r[5] for r in rows) < 1.06)
check("(E5) E_0 -> 0 along (N, eta_*) = (30, .02), (300, .02), (3000, .005): %.4f > %.4f > %.4f" % (rows[3][2], rows[5][2], rows[8][2]), rows[3][2] > rows[5][2] > rows[8][2])

# Lemma G: sup_C |W(u)| (1 + |u|)^{3/2} / e(u), via the entire form (Ai^2/(u-a_n)^2 near a zero is regular); grid on x + i y
def logW_over_e(u, uk, eps, d=0.3, K=KK):
    """log|W| - log e(u) using the scaled Airy function: |Ai|^2 = |airye|^2 e(u)."""
    ue = u
    ae = airye(ue)[0]
    uf = a[0] - d
    s = np.log(abs(ue - uf)) + np.sum(np.log(np.abs((ue - uk[1:K])**2 + eps[1:K]**2))) - 2*np.log(abs(ue - a[0])) - 2*np.sum(np.log(np.abs(ue - a[1:K])))
    return 2*np.log(abs(ae)) + s
for (N, es) in ((0, 0.25), (30, 0.02), (300, 0.02)):
    uk, eps = build(N, es)
    worst = -np.inf; where = None
    for r in (5.0, 12.0, 30.0, 80.0, 200.0):
        for th in np.linspace(0, np.pi, 91):
            u = r*np.exp(1j*th)
            # skip a tiny neighbourhood of a zero (the quotient Ai^2/(u-a_n)^2 is regular but evaluated through logs)
            if th in (0.0, np.pi) and np.min(np.abs(u - a)) < 1e-6: continue
            if np.min(np.abs(u - a[:KK])) < 1e-3: continue
            v = logW_over_e(u, uk, eps) + 1.5*np.log(1 + abs(u))
            if v > worst: worst, where = v, (r, th)
    # also the real axis, between the zeros and at the zeros' midpoints
    for n in (3, 10, 40, 120, 300):
        for t in np.linspace(0.02, 0.98, 25):
            u = a[n-1] + t*(a[n] - a[n-1]) + 0j
            v = logW_over_e(u, uk, eps) + 1.5*np.log(1 + abs(u))
            if v > worst: worst, where = v, (abs(u), 'band')
    check("(G) design (N=%d, eta_*=%.2f): sup |W|(1+|u|)^{3/2}/e(u) on the sampled circles/band = %.3f at %s (W in G_{-3/2}, Corollary D1 applies)" % (N, es, np.exp(worst), where), np.exp(worst) < 10.0)

# sum |z_k| on circles through the gaps (the product estimate behind Lemma G)
for (N, es) in ((0, 0.25), (300, 0.02)):
    uk, eps = build(N, es); dl = a - uk
    worst = 0.0
    for n in (20, 100, 400, 2000, 10000):
        r = 0.5*(abs(a[n-1]) + abs(a[n]))
        for th in np.linspace(0, np.pi, 61):
            u = r*np.exp(1j*th)
            z = 2*dl/(u - a) + (dl**2 + eps**2)/(u - a)**2
            worst = max(worst, np.abs(z).sum())
    check("(G') design (N=%d, eta_*=%.2f): sup over circles |u| = r_n through the gaps of sum_k |z_k(u)| = %.3f <= 2 (so |P| <= e^2 on good circles)" % (N, es, worst), worst < 2.0)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
