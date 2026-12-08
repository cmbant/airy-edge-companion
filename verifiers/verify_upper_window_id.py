"""Window limit of the comb = Airy product (modular_bootstrap/paper/upper_transfer.tex, Lemma ID; numerical checks of an analytically proved identification).
# log: verify_upper_window_id.txt
Classes: Lemma ID is PROVED in upper_transfer.tex (Hadamard product of Ai, an exact expansion of the continuum potential, and the
large-lobe asymptotics fixing the one free linear exponent); this script checks every ingredient numerically (NUMERICAL EVIDENCE, not part of the proof).

Window variable sigma = (x - xi*)/lambda_c, Airy variable u = -kappa sigma, kappa = (3 pi/2)^{2/3}; Airy-zero positions s_k = |a_k|/kappa,
WKB positions Phi_k = (k - 1/4)^{2/3}; A_K := (K + 1/4)^{2/3}.  The continuum potential of the Airy density 3 s^{1/2} ds on [0, A] is
  FQ_A(sigma) = -3 int_0^A s^{1/2} log|sigma - s| ds     (closed form for sigma >= 0, quadrature for sigma < 0).
The finite-c window limit of |B| e^{c'L} (normalised by the common power of lambda_c) is, for sigma in a compact set,
  Wt(sigma) = lim_K |sigma - sigma_f| prod_{k=2}^K ((sigma - sigma_k)^2 + eps_k^2) exp(FQ_{A_K}(sigma) - 2 pi sigma_-^{3/2}),   sigma_- = max(-sigma, 0),
where -2 pi sigma_-^{3/2} = lim c'(U + L)(xi* + lambda_c sigma) (blowup_limit.tex Lemma T2: K/k_tip = 2 pi).  Lemma ID: Wt = C_* kappa W_Ai with
  W_Ai(u) = -Ai(u)^2 (u - u_f) prod_{k>=2} ((u - u_k)^2 + eps_k^2) / prod_{k>=1} (u - a_k)^2,   u = -kappa sigma,
and C_* = lim_K e^{FQ_{A_K}(0)} prod_{k<=K} s_k^2 / Ai(0)^2 independent of the design.  Checked here:
 (1) the closed form of FQ_A against quadrature, and the expansion FQ_A(s) - 2 pi s_-^{3/2} - FQ_A(0) - 6 A^{1/2} s = O(s^2/A^{1/2});
 (2) the reference comb (all sites double zeros at the Airy zeros): log Wt - log Ai(-kappa sigma)^2 is independent of sigma and of K;
 (3) three designs of the family D(N, eta_*, d): log Wt - log(kappa W_Ai) equals the same constant (design-independent) on the lobe and on the band;
 (4) the large-lobe asymptotics log Wt_ref + 2 pi |sigma|^{3/2} + (1/2) log|sigma| -> const (the step that fixes the linear exponent to 0)."""
import numpy as np
from scipy.special import ai_zeros, airy
from scipy.integrate import quad

ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

KMAX = 200000
a, _, _, _ = ai_zeros(KMAX)
kap = (1.5*np.pi)**(2/3)
sA = np.abs(a)/kap                       # Airy-zero positions in sigma units
kk = np.arange(1, KMAX + 1)
Phi = (kk - 0.25)**(2/3)                 # WKB positions
PhiNext = (kk + 0.75)**(2/3)

def FQ(s, A):
    """-3 int_0^A x^{1/2} log|s - x| dx"""
    if s > 0:
        r = abs((np.sqrt(A) - np.sqrt(s))/(np.sqrt(A) + np.sqrt(s)))
        return -2*A**1.5*np.log(abs(A - s)) + 4/3*A**1.5 + 4*s*np.sqrt(A) + 2*s**1.5*np.log(r)
    if s == 0:
        return -2*A**1.5*np.log(A) + 4/3*A**1.5
    v, _ = quad(lambda x: x**0.5*np.log(x - s), 0, A, limit=400, epsabs=1e-13, epsrel=1e-13)
    return -3*v

# (1) closed form vs quadrature; expansion in A
worst = 0.0
for s in (0.3, 1.7, 5.0):
    for A in (9.0, 40.0):
        v, _ = quad(lambda x: x**0.5*np.log(abs(s - x)), 0, A, points=[s], limit=400, epsabs=1e-12, epsrel=1e-12)
        worst = max(worst, abs(FQ(s, A) + 3*v))
check("(1a) closed form FQ_A (sigma > 0) = quadrature", worst < 1e-8, "(max err %.1e)" % worst)
errs = []
for A in (100.0, 400.0, 1600.0, 6400.0):
    row = []
    for s in (-4.0, -1.0, 0.0, 1.0, 3.0):
        row.append(FQ(s, A) - 2*np.pi*max(-s, 0)**1.5 - FQ(0.0, A) - 6*np.sqrt(A)*s)
    errs.append(row)
errs = np.array(errs)
print("    FQ_A(s) - 2 pi s_-^{3/2} - FQ_A(0) - 6 sqrt(A) s at s = -4,-1,0,1,3 and A = 100, 400, 1600, 6400 (should be O(s^2/sqrt(A))):")
for A, row in zip((100, 400, 1600, 6400), errs): print("    A=%5d" % A, np.array2string(row, precision=5))
svals = np.array([-4.0, -1.0, 0.0, 1.0, 3.0])
res = [np.abs(errs[i] + 3*svals**2/np.sqrt(A)).max() for i, A in enumerate((100, 400, 1600, 6400))]
print("    after adding 3 s^2/sqrt(A) (the first correction, from d/ds FQ_A = 6 sqrt(A) - 6 s/sqrt(A) + ... for s > 0): max residual", np.array2string(np.array(res), precision=4))
check("(1b) FQ_A(s) - 2 pi s_-^{3/2} - FQ_A(0) - 6 sqrt(A) s = -3 s^2/sqrt(A) + o(1/sqrt(A)) on the whole line (residual*A^{1}: %s)" % np.array2string(np.array(res)*np.array([100, 400, 1600, 6400]), precision=2),
      res[-1] < 1e-2*abs(errs[-1]).max() + 2e-3 and res[-1] < res[0]/8)

# (2) reference comb: all sites double zeros at the Airy zeros
def logWt(sig, K, sites, eps, f_simple=None, sig_f=None):
    """log of the regularised window product; sites/eps arrays (pairs for k >= 2 if f_simple), A_K = (K + 1/4)^{2/3}"""
    A = (K + 0.25)**(2/3)
    if f_simple is None:
        lp = np.sum(np.log((sig - sites[:K])**2 + eps[:K]**2))
    else:
        lp = np.log(abs(sig - sig_f)) + np.sum(np.log((sig - sites[1:K])**2 + eps[1:K]**2))
    return lp + FQ(sig, A) - 2*np.pi*max(-sig, 0)**1.5

sigs = np.array([-6.0, -3.0, -1.0, -0.3, 0.2, 0.7, 1.5, 3.0, 8.0, 20.0, 50.0])
zero = np.zeros(KMAX)
consts = {}
for K in (2000, 20000, 200000):
    r = np.array([logWt(s, K, sA, zero) - 2*np.log(abs(airy(-kap*s)[0])) for s in sigs])
    consts[K] = r
    print("    K=%6d  log Wt_ref - log Ai(-kappa s)^2: min %.7f  max %.7f" % (K, r.min(), r.max()))
check("(2a) reference comb: log Wt - log Ai^2 independent of sigma (spread < 3e-4 at K = 2e5)", np.ptp(consts[200000]) < 3e-4)
check("(2b) ... and of K (|diff| < 3e-4 between K = 2e4 and 2e5)", abs(consts[20000].mean() - consts[200000].mean()) < 3e-4)
Cref = consts[200000].mean()

# (3) designs D(N, eta_*, d): simple zero at u_f = a_1 - d, pairs k >= 2
def design(N, eta_star, d):
    sites = np.where(kk <= N, sA, Phi)          # first N at the Airy zeros, then WKB positions
    eta = np.where(kk <= N, eta_star, 0.25)
    eps = eta*(PhiNext - Phi)                    # eps_k = eta_k * (nominal spacing)
    sig_f = (abs(a[0]) + d)/kap
    return sites, eps, sig_f
def logWAi(sig, sites, eps, sig_f, K):
    u = -kap*sig; uk = -kap*sites[1:K]; ek = kap*eps[1:K]; uf = -kap*sig_f
    v = np.log(abs(u - uf)) + np.sum(np.log((u - uk)**2 + ek**2)) - 2*np.sum(np.log(np.abs(u - a[:K])))
    return 2*np.log(abs(airy(u)[0])) + v
K = 100000
logk = np.log(kap)
for (N, es, d) in ((30, 0.02, 0.1), (200, 0.05, 0.25), (1, 0.25, 0.3)):
    sites, eps, sig_f = design(N, es, d)
    # Wt with the pair heights in sigma units; W_Ai with the same heights in u units (eps_u = kappa eps)
    r = np.array([logWt(s, K, sites, eps, f_simple=True, sig_f=sig_f) - logWAi(s, sites, eps, sig_f, K) for s in sigs])
    cs = r.mean()
    check("(3) design N=%d eta_*=%.2f d=%.2f: log Wt - log W_Ai = %.5f  (= log C_* + log kappa = %.5f from the reference) , spread %.1e" % (N, es, d, cs, Cref + logk, np.ptp(r)),
          np.ptp(r) < 5e-4 and abs(cs - (Cref + logk)) < 5e-4)

# (4) large lobe: log Wt_ref + 2 pi |s|^{3/2} + (1/2) log|s| tends to a constant (no linear term)
K = 200000
vals = []
for s in (-5.0, -10.0, -20.0, -40.0, -80.0):
    vals.append(logWt(s, K, sA, zero) + 2*np.pi*abs(s)**1.5 + 0.5*np.log(abs(s)))
airy_const = Cref - 0.5*np.log(kap) - np.log(4*np.pi)       # from Ai(u)^2 ~ e^{-4/3 u^{3/2}}/(4 pi sqrt(u)), u = kappa|s|
print("    log Wt_ref + 2 pi |s|^{3/2} + (1/2) log|s| at s = -5,-10,-20,-40,-80:", np.array2string(np.array(vals), precision=5), " Airy prediction %.5f" % airy_const)
check("(4) the lobe asymptotics has no linear term in s and matches the Airy asymptotics (spread of the last three < 2e-3, |last - prediction| < 2e-3)",
      abs(vals[-1] - vals[-2]) < 2e-3 and abs(vals[-1] - airy_const) < 2e-3)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
