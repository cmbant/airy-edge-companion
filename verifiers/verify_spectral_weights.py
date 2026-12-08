"""Airy weights of the spectral measure and the sign mechanism of modular_bootstrap/paper/spectral_rigidity.tex.
# log: verify_spectral_weights.txt
Limit model only (u-variable, no finite c).  mu_Airy = sum_n delta_{a_n}/Ai'(a_n)^2 is the Airy quadrature measure (Theorem Q).
(1) quadrature of the model windows:  F = Ai^2/(u-a_1)^2 has int F = 1 and int F (a_1-u) = 0; the ideal omitted-site windows
    W_f = -Ai^2 (u-a_f)/prod_{k<=f}(u-a_k)^2 have int W_f = -sum_{n<f} |Pi_n|, Pi_n = (a_n-a_f)/prod_{k<=f,k!=n}(a_n-a_k)^2.
(2) the general design formula Pi_n = W(a_n)/Ai'(a_n)^2 against direct quadrature, for detuned designs (first site simple at u_f,
    later sites (u_k +- i eps_k)): sum_n Pi_n = int W du (finite design, K sites).
(3) the inequality  sum_n (x_n - 1) Pi_n <= 0  for the atom masses x_n = m_n Ai'(a_n)^2 of a limit measure, and the two ways it is used:
    lower bounds x_n >= 1 - E_0/|Pi_n| (n < f, omitted-site design) and upper bounds (x_1-1) kappa R_1 <= E_0 (first site at a_1 + kappa);
    negative regressions: a measure with x_2 = 0.8, with x_1 = 1.1, or with the atom at a_1 moved by 0.3 violates the inequality of
    some design by more than the design's E_0.
(4) R_n := (1/Ai'(a_n)^2)/(|a_{n+1}| - |a_{n-1}|)/2 = Airy limit of d_n/(rho_C(t_n)(t_{n+1}-t_{n-1})/2): R_2 = 0.974 (Hexagon quotes 0.98 at n = 2),
    R_n -> 1.
Class: exact/numerical evidence for explicit functions of the limit model; the theorem is proved in the note, not tested here."""
import numpy as np, mpmath as mp
from scipy.special import airy, ai_zeros
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad

NZ = 3000
_a, _, _, _aip = ai_zeros(NZ)
A = -np.asarray(_a)          # A[k-1] = |a_k| ; zeros are u = -A
a = -A                       # a[k-1] = a_k (negative)
AIP2 = np.asarray(_aip)**2   # Ai'(a_n)^2
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

# ---------- generic window  W(u) = -Ai(u)^2 (u-u_f) prod_{k>f}((u-u_k)^2+e_k^2) / prod_{k<=K}(u-a_k)^2 -------------------
class Design:
    def __init__(s, f, K, uf, uk, ek):
        s.f, s.K, s.uf = f, K, uf; s.uk = np.asarray(uk, float); s.ek = np.asarray(ek, float)   # uk, ek for k = f+1..K
    def R(s, u):                                                           # rational factor, u real array (ratio form: no overflow)
        out = -(u - s.uf)
        for k in range(1, s.f+1): out = out/(u - a[k-1])**2
        for k, (uu, ee) in zip(range(s.f+1, s.K+1), zip(s.uk, s.ek)):
            out = out*((u - uu)**2 + ee**2)/(u - a[k-1])**2
        return out
    def W(s, u): return airy(u)[0]**2*s.R(u)
    def Pi(s):                                                             # Pi_n = W(a_n)/Ai'(a_n)^2, n = 1..K (ratio form)
        out = []
        for n in range(1, s.K+1):
            an = a[n-1]; val = -(an - s.uf)
            for k in range(1, s.K+1):
                if k == n:
                    if k > s.f: val *= (an - s.uk[k-s.f-1])**2 + s.ek[k-s.f-1]**2
                else:
                    val /= (an - a[k-1])**2
                    if k > s.f: val *= (an - s.uk[k-s.f-1])**2 + s.ek[k-s.f-1]**2
            out.append(val)
        return np.array(out)

def integral(fun, V=600.0):
    """int_R fun(u) du for fun = Ai^2 * R with R rational; oscillatory part by Gauss-Legendre between zeros of Ai, tail by the averaged Ai^2."""
    xg, wg = leggauss(12)
    edges = np.concatenate([[8.0], [-x for x in A[A < V]][:0]])
    # pieces: [ -A_{n+1}, -A_n ] between consecutive zeros on the negative axis; plus [-A_1, 8]
    zs = np.concatenate([[8.0], a[A < V]])                               # 8, a_1, a_2, ... descending
    tot = 0.0
    for lo, hi in zip(zs[1:], zs[:-1]):
        x = (lo+hi)/2 + (hi-lo)/2*xg; tot += np.sum((hi-lo)/2*wg*fun(x))
    lastzero = zs[-1]; Vv = -lastzero
    # tail: Ai^2(-v) -> 1/(2 pi sqrt v) (average), integrand fun/Ai^2 = R
    Rfun = lambda v: fun(np.array([-v]))[0]/airy(-v)[0]**2 if False else None
    return tot, Vv

def tail_avg(Rrat, Vv):
    """int_{-inf}^{-Vv} Ai^2 R du ~ int_{Vv}^inf R(-v)/(2 pi sqrt v) dv."""
    val, err = quad(lambda v: float(Rrat(np.array([-v]))[0])/(2*np.pi*np.sqrt(v)), Vv, np.inf, limit=200)
    return val

def full_integral(Rrat, V=600.0):
    tot, Vv = integral(lambda u: airy(u)[0]**2*Rrat(u), V)
    return tot + tail_avg(Rrat, Vv)

# ---------------- (1) F and the ideal omitted-site windows --------------------------------------------------------------
Frat = lambda u: 1.0/(u - a[0])**2
I_F = full_integral(Frat)
I_Fx = full_integral(lambda u: (a[0]-u)*Frat(u))
check("(1) int F du = %.7f  (Theorem Q: F(a_n)/Ai'(a_n)^2 = delta_{n1}, so 1)" % I_F, abs(I_F - 1) < 3e-5)
check("(1) int F (a_1-u) du = %.2e  (only n = 1 contributes, with factor a_1 - a_1 = 0)" % I_Fx, abs(I_Fx) < 3e-5)
for f in (2, 3, 4):
    Rf = lambda u, f=f: -(u - a[f-1])/np.prod([(u - a[k])**2 for k in range(f)], axis=0)
    Vf = full_integral(Rf)
    Pn = [(a[n-1]-a[f-1])/np.prod([(a[n-1]-a[k-1])**2 for k in range(1, f+1) if k != n]) for n in range(1, f)]
    check("(1) f=%d: int W_f = %.6f = -sum_{n<f}|Pi_n| = %.6f   (|Pi_n| = %s)" % (f, Vf, -sum(Pn), ", ".join("%.5f" % p for p in Pn)), abs(Vf + sum(Pn)) < 3e-5)

# ---------------- (2) detuned designs: sum Pi_n vs direct quadrature ----------------------------------------------------------
def design(f, K, d, eta, disp=None):
    """first kept site f at u_f = a_f - d; sites k = f+1..K at a_k (+ disp[k]) with eps_k = eta*(a_k - a_{k+1}) (a_{K+1}: asymptotic gap)."""
    disp = disp or {}
    uk, ek = [], []
    for k in range(f+1, K+1):
        gap = A[k] - A[k-1] if k < NZ else A[k-1]-A[k-2]
        uk.append(a[k-1] + disp.get(k, 0.0)); ek.append(eta*gap)
    return Design(f, K, a[f-1] - d, uk, ek)

D1 = design(1, 40, 0.10, 0.10)
V_sum = D1.Pi().sum()
V_int = full_integral(D1.R)
check("(2) f=1, d=0.10, eta=0.10, K=40: sum_n Pi_n = %.6f vs int W du = %.6f" % (V_sum, V_int), abs(V_sum - V_int) < 3e-5)
D2 = design(2, 40, 0.0, 0.10, disp={3: 0.25})
V_sum = D2.Pi().sum(); V_int = full_integral(D2.R)
check("(2) f=2, d=0, eta=0.10, site 3 displaced by 0.25, K=40: sum Pi = %.6f vs int = %.6f" % (V_sum, V_int), abs(V_sum - V_int) < 3e-5)
# sign structure of W
uu = np.linspace(-14, 3, 40001)
for D, name in ((D1, "f=1,d=0.1"), (D2, "f=2,d=0")):
    Wv = D.W(uu); band = uu < D.uf; lobe = uu > D.uf
    check("(2) W > 0 on u < u_f and W < 0 on u > u_f, %s (min over band %.2e, max over lobe %.2e)" % (name, Wv[band].min(), Wv[lobe].max()),
          Wv[band].min() > 0 and Wv[lobe].max() < 0)

# ---------------- (3) the inequality sum (x_n - 1) Pi_n <= 0 and the two uses -------------------------------------------------
def E0(D, first_nonneg):  # sum of the Pi_n with n > f
    P = D.Pi(); return P[D.f:].sum()
print("     lower-bound mechanism: x_n >= 1 - E_0^{(f)}/|Pi_n|, omitted-site design f (n < f), first kept site at a_f, K = 40, 160")
for K in (40, 160):
    for eta in (0.1, 0.05, 0.02):
        for f in (2, 3):
            D = design(f, K, 0.0, eta); P = D.Pi(); E = P[f:].sum()
            print("       K=%3d eta=%.2f f=%d: E_0 = %.4f, |Pi_n| (n<f) = %s -> x_n >= %s" %
                  (K, eta, f, E, ", ".join("%.4f" % abs(p) for p in P[:f-1]), ", ".join("%.3f" % (1 - E/abs(p)) for p in P[:f-1])))
D = design(3, 160, 0.0, 0.02); P = D.Pi(); E = P[3:].sum()
check("(3) all Pi_n < 0 for n < f, = 0 at n = f (d = 0), > 0 for n > f", np.all(P[:2] < 0) and abs(P[2]) < 1e-12 and np.all(P[3:] > 0))
check("(3) E_0 -> 0 with eta (K = 160): E_0(eta=0.1)/E_0(eta=0.02) = %.1f (~ eta^2 ratio 25 up to the n^{-4/3} tail)" %
      (design(3, 160, 0, 0.1).Pi()[3:].sum()/E), design(3, 160, 0, 0.1).Pi()[3:].sum()/E > 10)
# upper bound: first site at a_1 + kappa
kappa = 0.3
DL = design(1, 160, -kappa, 0.02); P = DL.Pi()
R1 = P[0]/kappa; E_L = P[1:].sum()
print("       left-displaced design f=1, u_f = a_1 + 0.3, eta = 0.02, K = 160: Pi_1 = kappa R_1 with R_1 = %.4f; E_0 = %.4f" % (R1, E_L))
check("(3) Pi_1 = kappa R_1 > 0 and all Pi_n > 0: every atom is paired positively", np.all(P > 0))
# negative regressions
def viol(D, x):  # sum (x_n - 1) Pi_n : must be <= 0 for a limit measure (more precisely <= E_0 slack from x_n >= 0 at n > f)
    P = D.Pi(); n = np.arange(1, len(P)+1); xx = np.ones_like(P)
    for k, v in x.items(): xx[k-1] = v
    return np.sum((xx - 1)*P)
D3 = design(3, 160, 0.0, 0.02); P3 = D3.Pi(); E3 = P3[3:].sum()
v = viol(D3, {2: 0.8})
check("(3) regression: x_2 = 0.8 gives sum (x-1)Pi = %.4f > 0 (it equals 0.2|Pi_2| = %.4f), while the allowed slack from x_n >= 0, n > f, is E_0 = %.4f"
      % (v, 0.2*abs(P3[1]), E3), v > 0 and v > E3 + 1e-12 - 0.0 and 0.2*abs(P3[1]) > E3)
v = viol(DL, {1: 1.1})
check("(3) regression: x_1 = 1.1 gives %.4f = 0.1 kappa R_1 > E_0 = %.4f (slack of the upper bound)" % (v, E_L), v > E_L)
# an atom moved: mu' = mu_Airy with the atom at a_1 moved to a_1 - x0 ; design A with f=1, d>0 small
x0 = 0.3; DA = design(1, 160, 0.05, 0.02)
lhs = DA.W(np.array([a[0]-x0]))[0]/AIP2[0] + DA.Pi()[1:].sum()        # int W dmu' with the other atoms kept
rhs = DA.Pi().sum()
E_A = DA.Pi()[1:].sum()
check("(3) regression: moving the atom a_1 by %.1f to the left: int W dmu' - int W du = %.4f > 0 (violates (I)); design E_0 = %.4f" % (x0, lhs - rhs, E_A), lhs - rhs > 0)
# fine moves are invisible at fixed E_0 (the design must be sent to the ideal): shift 0.01 gives
x1 = 0.01; lhs = DA.W(np.array([a[0]-x1]))[0]/AIP2[0] + DA.Pi()[1:].sum()
print("       (shift 0.01 of the atom: violation %.5f against E_0 = %.4f: a shift is detected as soon as it exceeds E_0/R_1 of the design; the proof sends the design to the ideal)" % (lhs - rhs, E_A))
check("(3) shift 0.01 is detected by this design (violation > E_0), shift 0.001 is not", lhs - rhs > E_A and DA.W(np.array([a[0]-1e-3]))[0]/AIP2[0] + E_A - rhs < E_A)

# ---------------- (4) R_n and the mean density --------------------------------------------------------------------------------
Rn = [(1/AIP2[n-1])/((A[n] - A[n-2])/2) for n in range(2, 40)]
print("     R_n (n = 2..9):", ", ".join("%.4f" % r for r in Rn[:8]))
check("(4) R_2 = %.4f (the paper quotes 0.98 for d_n/(rho_C (t_{n+1}-t_{n-1})/2) at n = 2), R_n -> 1 (R_30 = %.4f)" % (Rn[0], Rn[28]),
      abs(Rn[0] - 0.9744) < 1e-3 and abs(Rn[28] - 1) < 5e-3 and all(abs(r - 1) < abs(Rn[0] - 1) + 1e-9 for r in Rn))
S = np.cumsum(1/AIP2)
check("(4) mean density 1: sum_{|a_n|<U} 1/Ai'(a_n)^2 - U = %.4f at U = %.1f, %.4f at U = %.1f (slowly varying)" % (S[999] - A[999], A[999], S[2999] - A[2999], A[2999]),
      abs((S[2999]-A[2999]) - (S[999]-A[999])) < 0.05)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
