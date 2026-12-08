"""Finite-c test of the comb with no omitted site (paper/upper_transfer.tex; formerly a research note U4; NUMERICAL EVIDENCE only, double precision).
# log: explore_upper_comb_c<c>.txt   (usage: python3 explore_upper_comb.py <c> [<c> ...]; env XBAND, PER)
Hexagon 2611.00174v1 sec 7.  g = (h0 - hhat0)/2, h0 = sech^2(pi b/2) B(b), B = T_{chi_f} prod_{k>f} T_{chi_k + i eps_k} T_{chi_k - i eps_k}, T_zeta(b) = (cosh pi b - cosh pi zeta)/(cosh pi b + cosh pi zeta),
sites c' N(chi_a) = a - 1/4 (c' = c-1, N(x) = (1/2) int_{xi*}^x rho_U, rho_U = 4/(3 pi) arccosh sinh(pi x)), eps_k = eta_k (chi_{k+1} - chi_k).
  * paper: f = 2 (site 1 omitted), eta_k = 1/4.   Reproduces the paper's t* = 10.084 and Band/|Lobe| = 0.077 at c = 256.
  * new: f = 1 (no omitted site), first site at counting n_f = (2/(3 pi))|a_1 - d|^{3/2}, i.e. u_f = a_1 - d in the Airy variable; eta_k = eta_* (k <= N), 1/4 beyond.
hhat0 is computed from the edge representation (lem:7.3(c)), stable in double precision after the scaling e^{c'L}:
  hhat0(c'x^2/3) e^{c'L(x)} = (2 pi c'/3) int h0(v + i/2) hankel1e(0, k_x b) e^{i k_x v} b dv,  b = v + i/2, k_x = (4 pi/3) c' x, |B| = 1 on the edge.
The vacuum value is g_vac = (1/2)[h_{0,vac} - 2 pi int h0 V dt], so g_vac > 0 iff (Lobe + Band) < h_{0,vac}/(2 pi) = O(1) while |Lobe| ~ c'^{5/6}; we report (Lobe + Band)/|Lobe|."""
import sys, os, time
import numpy as np
from scipy.special import hankel1e, ive
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_simpson
from scipy.optimize import brentq
XI = np.arcsinh(1.0)/np.pi; XB = XI**2/3; KTIP = 4*2**0.75/(9*np.sqrt(np.pi))
A1 = -2.338107410459767                      # a_1, first zero of Ai
NUM_OPT = {128: 15.359989, 256: 29.724792, 512: 58.212412, 1024: 114.871949}    # paper tab:2, Delta_1^{(infty)}(c) (numerical optimum)

def _rho_r(r):                                  # rho_U(xi* + r^2), accurate near the tip
    d = np.pi*r*r; zm1 = (np.cosh(d) - 1) + np.sqrt(2)*np.sinh(d); z = 1 + zm1
    return 4/(3*np.pi)*np.log(z + np.sqrt(zm1*(z + 1)))
_R = np.linspace(0, np.sqrt(20.0), 400001); _Ig = _rho_r(_R)*2*_R
_I = cumulative_simpson(_Ig, x=_R, initial=0); _spl = CubicSpline(_R, _I)
def chi_of_count(cnt, cp):
    Nv = np.atleast_1d(cnt)/cp; r = np.interp(Nv, 0.5*_I, _R)
    for _ in range(40): r = r - (0.5*_spl(r) - Nv)/(0.5*_rho_r(r)*2*r)
    return XI + r*r

class Comb:
    def __init__(self, c, f=2, eta0=0.25, N=0, etastar=0.0, d=None, xmax_sites=9.5):
        self.cp = cp = c - 1.0; self.a = cp/12
        nmax = int(cp*0.5*_spl(np.sqrt(xmax_sites - XI))) + 2
        ks = np.arange(f, nmax + 2); cnt = ks - 0.25
        if d is not None: cnt[0] = (2/(3*np.pi))*abs(A1 - d)**1.5
        chi = chi_of_count(cnt, cp)
        self.chi_f = chi[0]; self.chi = chi[1:-1]; ell = chi[2:] - chi[1:-1]; k = ks[1:-1]
        self.eps = np.where(k <= N, etastar, eta0)*ell
        self.tstar = cp*self.chi_f**2/3
        self.sin2 = np.sin(np.pi*self.eps/2)**2
    def h0e_real(self, x):                      # h0(x) e^{c'L(x)}
        x = np.atleast_1d(x).astype(float); tf = np.tanh(np.pi*(x - self.chi_f)/2)*np.tanh(np.pi*(x + self.chi_f)/2)
        out = np.log(np.abs(tf) + 1e-300); s2 = self.sin2
        for i0 in range(0, len(x), 1500):
            xx = x[i0:i0+1500, None]; tot = np.zeros(xx.shape[0])
            for sgn in (-1, 1):
                A = np.pi*(xx - sgn*self.chi[None, :])/2; sh2 = np.sinh(np.minimum(np.abs(A), 300))**2; den = 1 + sh2 - s2[None, :]
                tot += np.where(np.abs(A) > 6, np.log1p(-(1 - 2*s2[None, :])/den), np.log(sh2 + s2[None, :]) - np.log(den)).sum(1)
            out[i0:i0+1500] += tot
        return np.sign(tf)/np.cosh(np.pi*x/2)**2*np.exp(out + self.cp*2*np.pi/3*x)
    def edge_setup(self, vmax=4.0, dv=3e-4):
        self.v = (np.arange(int(vmax/dv)) + 0.5)*dv; self.dv = dv; v = self.v; s = np.sinh(np.pi*v)
        th = np.pi - 2*np.arctan(s/np.cosh(np.pi*self.chi_f))               # B(v + i/2) = exp(i theta): unimodular
        ReC = np.cosh(np.pi*self.chi)*np.cos(np.pi*self.eps); ImC = np.sinh(np.pi*self.chi)*np.sin(np.pi*self.eps); C2 = ReC**2 + ImC**2
        for i0 in range(0, len(v), 400):
            ss = s[i0:i0+400, None]; th[i0:i0+400] += 2*np.arctan2(-2*ss*ReC[None, :], C2[None, :] - ss*ss).sum(1)
        B = np.exp(1j*th)
        self.hpos = B/np.cosh(np.pi*(v + 0.5j)/2)**2; self.hneg = np.conj(B)/np.cosh(np.pi*(-v + 0.5j)/2)**2
    def hhat_e(self, x):                        # hhat0(c'x^2/3) e^{c'L(x)}
        kx = 4*np.pi/3*self.cp*x; tot = 0.0
        for sg, h in ((1, self.hpos), (-1, self.hneg)):
            v = sg*self.v; b = v + 0.5j; tot += np.sum(h*hankel1e(0, kx*b)*np.exp(1j*kx*v)*b)*self.dv
        return (2*np.pi*self.cp/3*tot).real
    def vacuum(self, xmax=1.5, per_cell=8, nlobe=60, ng=8):
        gl = lambda a_, b_, n: (0.5*(b_ - a_)*np.polynomial.legendre.leggauss(n)[0] + 0.5*(b_ + a_), 0.5*(b_ - a_)*np.polynomial.legendre.leggauss(n)[1])
        x_lo = max(0, XI - 1.5*(self.chi_f - XI) - 0.02); X = []; W = []
        for a_, b_ in zip(np.linspace(x_lo, self.chi_f, nlobe + 1)[:-1], np.linspace(x_lo, self.chi_f, nlobe + 1)[1:]):
            xx, ww = gl(a_, b_, ng); X.append(xx); W.append(ww)
        sites = np.concatenate([[self.chi_f], self.chi]); sites = sites[sites < xmax]
        for a_, b_ in zip(sites[:-1], sites[1:]):
            xx, ww = gl(a_, b_, per_cell); X.append(xx); W.append(ww)
        X = np.concatenate(X); W = np.concatenate(W); z = self.cp*2*np.pi/3*X
        Vs = lambda al: ive(0, z*np.sqrt(max(al, 0)/self.a))*np.exp(z*(np.sqrt(max(al, 0)/self.a) - 1))
        integ = self.h0e_real(X)*(Vs(self.a) - 2*Vs(self.a - 1) + Vs(self.a - 2))*2*self.cp/3*X*W
        return integ[X < self.chi_f].sum(), integ[X >= self.chi_f].sum()
    def positivity(self, xband=2.2, per=6):
        sites = np.concatenate([[self.chi_f], self.chi]); sites = sites[sites < xband]
        X = np.concatenate([np.linspace(sites[i], sites[i+1], per + 2)[1:-1] for i in range(len(sites) - 1)])
        cell = np.repeat(np.arange(len(sites) - 1), per); h0 = self.h0e_real(X); g = 0.5*(h0 - np.array([self.hhat_e(x) for x in X]))
        hm = self.h0e_real(0.5*(sites[:-1] + sites[1:])); rat = np.array([g[cell == i].min() for i in range(len(hm))])/hm
        return rat.min(), int(rat.argmin()), bool((g > 0).all())

def report(tag, c, C, lobe, band, pos=None):
    s = f"{tag:34s} c={c}: t*={C.tstar:.4f} a+t*={C.a + C.tstar:.3f} (t*-xibar c')/c'^(1/3)={(C.tstar - XB*C.cp)/C.cp**(1/3):.4f} (lobe+band)/|lobe|={(lobe + band)/abs(lobe):+.4f}"
    if pos: s += f" min g/h0mid={pos[0]:.4f}@cell{pos[1]} g>0 at all samples: {pos[2]}"
    print(s, flush=True)

if __name__ == "__main__":
    XBAND = float(os.environ.get('XBAND', '2.2')); PER = int(os.environ.get('PER', '6'))
    for c in [int(a) for a in sys.argv[1:]]:
        t0 = time.time(); dv = 3e-4*min(1, 256/c); print(f"=== c = {c} (c' = {c-1}); a_1 = {A1:.6f}; numerical optimum Delta_1 = {NUM_OPT.get(c, float('nan'))} (paper tab:2)")
        def build(**kw): C = Comb(c, **kw); C.edge_setup(dv=dv); return C
        C = build(f=2); lobe, band = C.vacuum(); report("paper (m=1, eta=1/4)", c, C, lobe, band, C.positivity(XBAND, PER))
        for tag, N, es in (("no omitted site, eta=1/4", 0, 0.25), ("no omitted site, N=300 eta_*=0.02", 300, 0.02)):
            Cb = lambda d: Comb(c, f=1, N=N, etastar=es, d=d)
            vac = lambda d: (lambda L, B: (L + B)/abs(L))(*Cb(d).vacuum())      # vacuum-only (cheap): sign of g_vac
            dvac = brentq(vac, -0.4, 0.6, xtol=2e-3)
            for d in (dvac + 0.02, 0.3 if N == 0 else 0.1):
                C = build(f=1, N=N, etastar=es, d=d); lobe, band = C.vacuum(); report(f"{tag}, d={d:+.3f}", c, C, lobe, band, C.positivity(XBAND, PER))
            print(f"    vacuum threshold d_vac(c={c}) = {dvac:+.4f}: Delta <= a + t*(d_vac) = {Cb(dvac).a + Cb(dvac).tstar:.3f}  (numerical optimum {NUM_OPT.get(c, float('nan'))}); window-limit d* (verify_upper_vacuum.py): 0.294 (eta=1/4), 0.045 (N=300, eta_*=0.02)", flush=True)
        print(f"    [{time.time() - t0:.0f} s]")
