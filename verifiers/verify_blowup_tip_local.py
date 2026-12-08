"""Local checks for Proposition T (modular_bootstrap/paper/blowup_limit.tex): the tip window of the slit strip, complex points.
# log: verify_blowup_tip_local.txt
Hexagon 2611.00174v1 notation: b = xi_* + eps*zeta, eps = c'^(-2/3), D = slit strip, z_b = preimage of b under
b(z) = (1/2pi) log((z-1)/(z(z+1))), sigma_* = 1 - sqrt2, d(zeta) = |zeta|^(1/2) Re sqrt(-zeta) (principal root).
Numerical evidence for the constants of the proof; the proofs are in the note.
 (1) constants: q = b''(sigma_*)/2, K, beta, kappa_0, avg of log(1/|y|) over the unit disc (= log 2 + 1/2).
 (2) tip map (Lemma T1): Im z_b and |z_b - sigma_*| against sqrt(eps/q) Re sqrt(-zeta), sqrt(eps/q)|zeta|^(1/2);
     edge mass (1-m_b)/Im z_b bounded.
 (3) blow-up of the potential (Lemma T2): c'(U+L)(b) = H(zeta) + O(eps|zeta|^(5/2)), complex zeta off the cut.
 (4) Cardy weight at complex b (Lemma B(c) of lower_o1_two_edge.tex, = Lemma 4(f) of n1_super_virasoro.tex at w=1): V(t(b)) = as(c'L(b)) [(1-e^(-4 pi b))^2 + O(1/c')].
 (5) entropy at complex points (Lemma T4): S(b) <= log(1/y) + log(1/|z_b - sigma_*|) + C0, with C0 = 0 observed;
     the bound 2 log(1/y) is lossy near the band.
 (6) elementary inequalities: d >= |Im zeta|/2, d >= |zeta|/sqrt2 for Re zeta <= 0, Lipschitz bound for H,
     disc average of log+(1/d) <= log(4/r) + 1/2 (= log(2/r) + avg of log(1/|y|) over the unit disc, log 2 + 1/2)."""
import warnings
import numpy as np
import mpmath as mp
from scipy.integrate import quad
warnings.filterwarnings("ignore")
xs = np.arcsinh(1)/np.pi; s_ = 1-np.sqrt(2); S_ = 1+np.sqrt(2)
ok = True
def check(name, cond, info=""):
    global ok
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {info}"); ok &= bool(cond)

def bfun(z): return (np.log(z-1)-np.log(z)-np.log(z+1))/(2*np.pi)
def zb(b):
    lam = np.exp(2*np.pi*b); r = [x for x in np.roots([lam, lam-1, 1]) if x.imag > 0]
    assert len(r) == 1; return r[0]
bp = lambda s: -(s-s_)*(s-S_)/(2*np.pi*s*(s*s-1))
Kc = 8/9*np.sqrt(2*np.sqrt(2)*np.pi)
Hf = lambda z: -Kc*(np.power(-z+0j, 1.5)).real
dfun = lambda z: np.sqrt(abs(z))*np.sqrt(-z+0j).real

print("(1) constants")
bpp = 2*np.sqrt(2)/(2*np.pi*s_*(s_**2-1)); q = bpp/2
beta = (3*Kc/4)**(2/3); Lt = 2*np.arcsinh(1)/3
kap0 = (2*xs/3)*(1-(np.sqrt(2)-1)**4)**2/np.sqrt(2*np.pi*Lt)
A0 = quad(lambda y: 2*np.sqrt(1-y*y)*np.log(1/abs(y))/np.pi, -1, 1, points=[0])[0]
print(f"  b''(sigma_*) = {bpp:.10f}, q = {q:.10f}, K = {Kc:.10f}, beta = {beta:.10f}")
print(f"  L(xi_*) = {Lt:.10f}, e^(-4 pi xi_*) = (sqrt2-1)^4 = {(np.sqrt(2)-1)**4:.10f}, kappa_0 = {kap0:.10f}")
check("avg of log(1/|y|) over unit disc = log 2 + 1/2", abs(A0-(np.log(2)+0.5)) < 1e-9, f"({A0:.10f})")
check("K = 2.6497", abs(Kc-2.6497) < 5e-5)

print("(2) tip map and edge mass at complex points")
rat_y = []; rat_a = []; em = []
for eps in (1e-3, 1e-5):
    for th in np.linspace(-np.pi+2e-3, np.pi-2e-3, 41):
        for rad in (0.1, 1.0, 10.0, 100.0):
            mz = rad*np.exp(1j*th); zeta = -mz
            if eps*rad > 0.005: continue
            z = zb(xs+eps*zeta)
            ry = z.imag/(np.sqrt(eps/q)*np.sqrt(mz).real); ra = abs(z-s_)/(np.sqrt(eps/q)*np.sqrt(rad))
            y = z.imag; x0 = z.real
            # harmonic measure of the edges (0,1) and (-inf,-1) seen from z
            mass = quad(lambda s: y/(np.pi*((s-x0)**2+y*y)), 0, 1)[0] + quad(lambda s: y/(np.pi*((s-x0)**2+y*y)), -np.inf, -1)[0]
            rat_y.append(ry); rat_a.append(ra); em.append(mass/y)
print(f"  Im z / (sqrt(eps/q) Re sqrt(-zeta)) in [{min(rat_y):.4f}, {max(rat_y):.4f}] ({len(rat_y)} points)")
print(f"  |z - sigma_*| / (sqrt(eps/q) |zeta|^(1/2)) in [{min(rat_a):.4f}, {max(rat_a):.4f}]; max (1-m)/Im z = {max(em):.4f}")
check("Im z_b = sqrt(eps/q) Re sqrt(-zeta) (1 + O(sqrt(eps|zeta|)))", 0.95 < min(rat_y) and max(rat_y) < 1.05)
check("|z_b - sigma_*| = sqrt(eps|zeta|/q) (1 + O(sqrt(eps|zeta|)))", 0.95 < min(rat_a) and max(rat_a) < 1.05)
check("1 - m_b <= 1.2 Im z_b on eps|zeta| <= 0.005", max(em) < 1.2)

print("(3) c'(U+L)(xi_* + eps zeta) - H(zeta)")
mp.mp.dps = 25; mxs = mp.asinh(1)/mp.pi
p = lambda b: mp.asinh(-1j*mp.sinh(mp.pi*b))/mp.pi
U0 = -(2*mp.pi/3)*mxs+mp.mpf(4)/3*mp.quad(lambda s: mp.asin(mp.sinh(mp.pi*s)), [0, mxs])
def UL(b):
    I = mp.quad(lambda s: p(s*b)*b, [0, 0.5, 0.9, 0.99, 1])
    return U0+4*mp.pi/3*mp.im(I)+2*mp.pi/3*mp.re(b)
worst = 0
for cp in (1e4, 1e6, 1e8):
    eps = cp**(-2/3)
    for zeta in (-1, -4, -9, 1+0.5j, 1-0.5j, 2+1j, 4-2j, -2+3j, -3-2j, 6+2j, 3+1j):
        b = mxs+eps*mp.mpc(zeta)
        e = abs(float(cp*UL(b))-Hf(zeta))/(eps*abs(zeta)**2.5)
        worst = max(worst, e)
print(f"  max |c'(U+L) - H| / (eps |zeta|^(5/2)) = {worst:.4f}")
check("c'(U+L) = H + O(eps |zeta|^(5/2)), constant <= 0.5", worst < 0.5)
check("H(-s) = -K s^(3/2) (lobe side), H = 0 on s > 0", abs(Hf(-2.0)+Kc*2**1.5) < 1e-12 and abs(Hf(2.0)) < 1e-12)

print("(4) Cardy weight at complex b")
mp.mp.dps = 50
def Vc(cp, b):
    a = cp/12; t = cp*b*b/3
    Kk = lambda al: mp.besseli(0, 4*mp.pi*mp.sqrt(al*t))
    return Kk(a)-2*Kk(a-1)+Kk(a-2)
worst = 0; worst_norm = 0
for cp in (1e3, 1e4, 1e5):
    cp = mp.mpf(cp); eps = cp**(-mp.mpf(2)/3)
    for zeta in (-3, mp.mpc(0, 5), mp.mpc(4, .3), mp.mpc(-2, -4), 8):
        b = mxs+eps*zeta; z0 = cp*2*mp.pi/3*b
        as_ = mp.exp(z0)/mp.sqrt(2*mp.pi*z0)
        worst = max(worst, float(abs(Vc(cp, b)/as_-(1-mp.exp(-4*mp.pi*b))**2)*cp))
        kc = eps*(2*cp*mxs/3)*(1-mp.exp(-4*mp.pi*mxs))**2/mp.sqrt(2*mp.pi*cp*2*mp.pi*mxs/3)
        W = eps*(2*cp*b/3)*Vc(cp, b)
        worst_norm = max(worst_norm, float(abs(W/(kc*mp.exp(cp*2*mp.pi/3*b))-1))/float(eps*(1+abs(zeta))))
print(f"  max c' |V/as(c'L(b)) - (1-e^(-4 pi b))^2| = {worst:.3f};  max |W/(kappa_c e^(c'L(b))) - 1| / (eps(1+|zeta|)) = {worst_norm:.3f}")
check("V(t(b)) = as(c'L(b)) [(1-e^(-4 pi b))^2 + O(1/c')], constant <= 3", worst < 3)
check("W = kappa_c e^(c'L(b)) (1 + O(eps(1+|zeta|)))", worst_norm < 10)

print("(5) entropy of slit harmonic measure at complex points")
def omega_density(sig, z):
    y = z.imag; m = z.real
    P = lambda t: y/(np.pi*((t-m)**2+y*y))
    lam = (sig-1)/(sig*(sig+1)); r = np.real(np.roots([lam, lam-1, 1]))
    other = r[np.argmax(abs(r-sig))] if abs(r[0]-r[1]) > 1e-14 else sig
    return P(sig)/abs(bp(sig))+(P(other)/abs(bp(other)) if other != sig else 0.0)
def entropy(b):
    z = zb(b); y = z.imag; m = z.real
    P = lambda t: y/(np.pi*((t-m)**2+y*y))
    f = lambda sig: P(sig)*max(np.log(max(omega_density(sig, z), 1e-300)), 0.0)
    pts = sorted(set([s_, m, m-3*y, m+3*y, m-30*y, m+30*y])); pts = [x for x in pts if -1 < x < 0]
    edges = [-1+1e-12]+pts+[-1e-12]; tot = 0.0
    for a, c in zip(edges[:-1], edges[1:]):
        if c > a: tot += quad(f, a, c, limit=200, epsabs=1e-10)[0]
    tot += quad(f, 1+1e-12, S_, limit=200)[0]+quad(f, S_, 50, limit=200)[0]+quad(lambda u: f(1/u)/u**2, 1e-12, 1/50, limit=200)[0]
    return tot, y, abs(z-s_)
diffs = []; lossy = []
for eps in (1e-2, 1e-4):
    for zeta in (-1, -4, -0.3, 1+0.5j, 1+0.1j, 5+0.05j, 5+1j, -2+3j, 0.2+0.2j, 3+0.01j, 2-0.02j):
        if eps*abs(zeta) > 0.05: continue
        S, y, r0 = entropy(xs+eps*zeta)
        diffs.append(S-np.log(1/y)-np.log(1/r0)); lossy.append(2*np.log(1/y)-S)
print(f"  S - [log(1/y) + log(1/|z-sigma_*|)] in [{min(diffs):.3f}, {max(diffs):.3f}] ({len(diffs)} points); "
      f"2 log(1/y) - S up to {max(lossy):.2f}")
check("S(b) <= log(1/y) + log(1/|z_b - sigma_*|) + 0", max(diffs) < 0)
check("the 2 log(1/y) bound loses more than 8 near the band", max(lossy) > 8)

print("(6) elementary inequalities")
rng = np.random.default_rng(1)
zz = rng.normal(size=20000)*rng.choice([0.1, 1, 10, 100], 20000)+1j*rng.normal(size=20000)*rng.choice([0.1, 1, 10, 100], 20000)
dd = np.array([dfun(z) for z in zz]); eta = abs(zz.imag)
check("d(zeta) >= |Im zeta|/2 (20000 random points)", np.all(dd >= eta/2*(1-1e-12)))
left = zz.real <= 0
check("d(zeta) >= |zeta|/sqrt2 for Re zeta <= 0", np.all(dd[left] >= abs(zz[left])/np.sqrt(2)*(1-1e-12)))
w1 = rng.normal(size=4000)+1j*rng.normal(size=4000); w1 *= rng.choice([0.1, 1, 10], 4000)
w2 = w1+(rng.normal(size=4000)+1j*rng.normal(size=4000))*0.3/np.sqrt(1+abs(w1))
lip = max((abs(Hf(a)-Hf(b)))/(1.5*Kc*np.sqrt(max(abs(a), abs(b)))*abs(a-b)) for a, b in zip(w1, w2))
check("|H(a)-H(b)| <= (3K/2) max(|a|,|b|)^(1/2) |a-b|", lip <= 1+1e-9, f"(max ratio {lip:.3f})")
# disc average of log+(1/d)
def disc_avg(z0, r, n=700):
    t = (np.arange(n)+0.5)/n*2-1; X, Y = np.meshgrid(t, t); m = X**2+Y**2 < 1
    Z = z0+r*(X[m]+1j*Y[m]); vals = np.log(1/np.sqrt(abs(Z))/np.sqrt(-Z+0j).real); vals = np.maximum(vals, 0)
    return vals.mean()
worst = max(disc_avg(z0, r)-np.log(4/r) for z0, r in [(3, .3), (50, 0.14), (200, 0.07), (-5, 0.4), (0.2+0.1j, 0.5), (0, 0.5), (1j, 0.5)])
check("avg_{D(zeta0,r)} log+(1/d) <= log(4/r) + 1/2", worst <= 0.52, f"(worst excess {worst:.3f})")
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
