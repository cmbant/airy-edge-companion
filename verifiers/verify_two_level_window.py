"""Window-limit facts behind the two-level sharpness question (virasoro_two_level.tex Theorem 2.5 (the former Proposition 2.3 was folded into the Hermite--Biehler theorem of the supplement); ledger-.
# log: verify_two_level_window.txt
Notation as clark_airy.tex §1 and virasoro_two_level.tex §2: a_n zeros of Ai, psi_al = cos(al)Ai - sin(al)Ai', z_n(al) its zeros, c_* = 2 xi_*/(3 beta), A = c_*|u|.
(1) Dirichlet-lattice two-simple-zero design W_D = Ai^2 (u-u_1)(u-u_2)/((u-a_1)^2 (u-a_2)^2) (double zeros at a_n, n >= 3): Airy quadrature (Theorem Q) has Pi_n = 0 for n >= 3, so
    V(u_1,u_2) = int W_D = [(a_1-u_1)(a_1-u_2) + (a_2-u_1)(a_2-u_2)]/(a_1-a_2)^2  (compared with direct quadrature),
    and V = 0 gives A_2^D(A_1) in closed form; tabulated against A_2^*(A_1) (Theorem 2.1).  A_2^D > A_2^* for A_1 < A_opt, equality at A_1 = A_opt; A_2^D(-oo) = c_*(|a_1|+|a_2|)/2 != A_opt.
(2) Dipole (Hadamard) identity: Lambda(al) := psi'(0)/psi(0) - Ai'(0)/Ai(0) + sum_k (1/z_k - 1/a_k) = lim_{u->+oo}(psi'/psi - Ai'/Ai) = 0 (the 'lobe condition beta = 0' of paper/upper_transfer.tex (formerly a research note Sect. 2) holds
    automatically for a Clark lattice, although z_k - a_k ~ half a gap), checked numerically at four angles.
(3) Truncated Clark window W_K(u) = Ai^2 (u-z_1)(u-z_2) prod_{k=3}^K (u-z_k)^2 / prod_{k<=K} (u-a_k)^2 equals r_K * g_al(u), g_al = psi_al^2/((u-z_1)(u-z_2)), with r_K independent of u up to o(1):
    the spread of log(W_K/g_al) over u in a test set decreases with K, and r_K ~ K^{-2/3}: each site displaced by half a gap, delta_k/|a_k| = pi/(2|a_k|^{3/2}) = 1/(3k), costs a factor
    (1 - 2/(3k)) in the unregularised product, so the product diverges (to 0) logarithmically and the cutoff (finite c) supplies the normalisation; the u-dependence has a limit (no exponential factor).
Class: exact identities (1) (given Theorem Q) and (2) (proved in the note, Hadamard factorisation + the u -> +oo asymptotics of Ai'/Ai, psi'/psi), numerical checks; (3) numerical evidence."""
import numpy as np
from scipy.special import airy, ai_zeros
from scipy.optimize import brentq
from scipy.integrate import quad

ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
XI = np.arcsinh(1.0)/np.pi; KK = 8/9*np.sqrt(2*np.sqrt(2)*np.pi); BETA = (3*KK/4)**(2/3); CS = 2*XI/(3*BETA)
NZ = 20000
AZ, _, _, _ = ai_zeros(NZ); a1, a2 = AZ[0], AZ[1]; AOPT = CS*abs(a1)
def psi(x, al): A, Ap, _, _ = airy(x); return np.cos(al)*A - np.sin(al)*Ap
def alpha_of(u1):
    A, Ap, _, _ = airy(u1); return np.arctan2(A, Ap) if Ap > 0 else np.arctan2(-A, -Ap)
def nodes(al, N):
    zs = np.empty(N); big = 10.0
    while psi(a1 + 1e-12, al)*psi(big, al) > 0 and big < 1e6: big *= 2
    zs[0] = brentq(lambda x: psi(x, al), a1 + 1e-12, big, xtol=1e-14)
    lo = AZ[1:N].copy(); hi = AZ[0:N-1].copy()
    for _ in range(80):
        mid = 0.5*(lo + hi); s = np.sign(psi(mid, al)) == np.sign(psi(lo, al)); lo = np.where(s, mid, lo); hi = np.where(s, hi, mid)
    zs[1:] = 0.5*(lo + hi); return zs
def A2_clark(A1): return CS*abs(nodes(alpha_of(-A1/CS), 2)[1])
def u2_dir(u1): return (a1*(a1 - u1) + a2*(a2 - u1))/((a1 - u1) + (a2 - u1))
def A2_dir(A1): return CS*abs(u2_dir(-A1/CS))

# (1) closed form of V and direct quadrature
def WD(u, u1, u2): return airy(u)[0]**2*(u - u1)*(u - u2)/((u - a1)**2*(u - a2)**2)
def Vdirect(u1, u2):
    edges = np.concatenate([[12.0], [0.0], -np.concatenate([[0], AZ[:4000]*-1])[1:]*1.0]) if False else None
    pts = np.concatenate([[12.0, 0.0], AZ[:3000]]); tot = 0.0
    for lo, hi in zip(pts[1:], pts[:-1]): tot += quad(WD, lo, hi, args=(u1, u2), epsabs=1e-13, epsrel=1e-12)[0]
    # tail beyond the 3000th zero: W ~ Ai^2/u^2 ~ cos^2/(pi sqrt|u| u^2) -> integral ~ (1/2) int du/(pi |u|^{5/2}) = 1/(3 pi |a_3000|^{3/2})
    return tot + 1/(3*np.pi*abs(AZ[2999])**1.5)
def Vclosed(u1, u2): return ((a1 - u1)*(a1 - u2) + (a2 - u1)*(a2 - u2))/(a1 - a2)**2
worst = 0
for (u1, u2) in ((0.0, -3.0), (1.5, -3.5), (-1.0, -4.0), (-2.0, -4.2), (3.0, -3.0)):
    d = abs(Vdirect(u1, u2) - Vclosed(u1, u2)); worst = max(worst, d)
    print(f"   u_1 = {u1:+.1f}, u_2 = {u2:+.1f}: V direct = {Vdirect(u1, u2):+.8f}, closed form = {Vclosed(u1, u2):+.8f}")
check("(1) closed form V = [(a_1-u_1)(a_1-u_2)+(a_2-u_1)(a_2-u_2)]/(a_1-a_2)^2 vs direct quadrature, 5 pairs: max error %.1e" % worst, worst < 2e-6)
print(f"   A_opt = {AOPT:.6f}, c_* = {CS:.6f}, c_*|a_2| = {CS*abs(a2):.6f}, c_*(|a_1|+|a_2|)/2 = {CS*(abs(a1)+abs(a2))/2:.6f}")
print("   A_1       A_2^*(Clark)   A_2^D(Dirichlet two-simple)   difference")
gaps = []
for A1 in (-5.0, -2.0, -0.5, 0.0, 0.1, 0.2, 0.25, 0.27, AOPT - 1e-4):
    x, y = A2_clark(A1), A2_dir(A1); gaps.append(y - x); print(f"   {A1:+.4f}   {x:.7f}     {y:.7f}               {y - x:+.7f}")
check("(1) A_2^D > A_2^* strictly for A_1 < A_opt (difference > 0 at all nine points), -> 0 at A_1 -> A_opt", all(g > 0 for g in gaps) and gaps[-1] < 2e-3)
check("(1) A_2^D(A_1) at A_1 = -50 is %.4f -> c_*(|a_1|+|a_2|)/2 = %.4f, while A_2^*(-50) = %.4f -> A_opt = %.4f" % (A2_dir(-50.0), CS*(abs(a1)+abs(a2))/2, A2_clark(-50.0), AOPT),
      abs(A2_dir(-50.0) - CS*(abs(a1)+abs(a2))/2) < 3e-3 and abs(A2_clark(-50.0) - AOPT) < 0.01)

# (2) dipole identity
Ai0, Aip0, _, _ = airy(0.0)
for u1 in (0.3, 1.0, -1.0, -2.0):
    al = alpha_of(u1); z = nodes(al, NZ); term = 1/z - 1/AZ
    lam0 = np.cos(al)*Aip0/(np.cos(al)*Ai0 - np.sin(al)*Aip0) - Aip0/Ai0
    cs = np.cumsum(term); Ns = np.array([2500, 5000, 10000, 20000])
    X = np.array([[1, N**(-2/3), N**(-1.0)] for N in Ns]); co, *_ = np.linalg.lstsq(X, cs[Ns - 1], rcond=None)
    Lam = lam0 + co[0]
    check(f"(2) u_1 = {u1:+.1f} (alpha = {al:+.4f}): Lambda = psi'(0)/psi(0) - Ai'(0)/Ai(0) + sum(1/z_k - 1/a_k) = {Lam:+.2e}  (raw N=20000 sum: {lam0 + cs[-1]:+.2e})", abs(Lam) < 1e-5)

# (3) truncated Clark window vs g_alpha
u1 = 0.3; al = alpha_of(u1); z = nodes(al, NZ)
us = np.array([-9.3, -5.1, -1.7, 0.6, 1.9])
def logW(u, K):
    A = airy(u)[0]; zz = z[:K]; aa = AZ[:K]
    return 2*np.log(abs(A)) + np.log(abs(u - zz[0])) + np.log(abs(u - zz[1])) + 2*np.sum(np.log(abs(u - zz[2:]))) - 2*np.sum(np.log(abs(u - aa)))
def logg(u): return 2*np.log(abs(psi(u, al))) - np.log(abs(u - z[0])) - np.log(abs(u - z[1]))
prev = None; row = []
for K in (100, 1000, 10000, 20000):
    lr = np.array([logW(u, K) - logg(u) for u in us]); row.append((K, lr.mean(), lr.max() - lr.min()))
    print(f"   K = {K:6d}: log r_K = {lr.mean():+.4f}, spread over u in test set = {lr.max() - lr.min():.2e}")
check("(3) spread of log(W_K/g_alpha) over u decreases with K (%.1e -> %.1e)" % (row[0][2], row[-1][2]), row[-1][2] < row[0][2]/3)
slope = (row[3][1] - row[1][1])/np.log(row[3][0]/row[1][0])
check("(3) log r_K ~ slope * log K with slope = %.3f (predicted -2/3 from delta_k/|a_k| = 1/(3k))" % slope, abs(slope + 2/3) < 0.05)
print("ALL PASS" if ok else "SOME FAIL")
raise SystemExit(0 if ok else 1)
