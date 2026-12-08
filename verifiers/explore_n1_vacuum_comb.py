"""Numerical evidence for n1_super_virasoro.tex, step (5) of the transfer of Theorem U*.

The ramped comb D_*(c) of remainder.tex Theorem U* (class RampedComb of verify_rem_o1_upper.py, M0 = 1.2,
C_I = 0.20, C_mid = 0.30, r0 = 0.80) is evaluated with c' -> kappa. The band function g = (h_0 - hat h_0)/2 is the
same for Virasoro and N=1. Only the vacuum changes: Q = (1-q)^2 (Virasoro) is replaced by Q = (1-q^{1/2})^2 (N=1),
i.e. V = K_a - 2K_{a-1} + K_{a-2} by K_a - 2K_{a-1/2} + K_{a-1}, and h_{0,vac} by the matching second difference.
Printed: g_vac at M0 = 1.2, and the M0 at which g_vac would vanish (M0_vac). g_vac > 0 at M0 = 1.2 is the
vacuum condition, and an O(1) M0_vac is the content of step (5). Numerical evidence, not a proof.
"""
import sys, io, contextlib, os
import numpy as np
from scipy.special import ive
from scipy.optimize import brentq
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "verify_rem_o1_upper.py")).read()
# The head is everything before the design-run section (the line "r0 = 0.80"): imports, constants, class RampedComb.
MARK = "\nr0 = 0.80\n"
assert MARK in src, "verify_rem_o1_upper.py no longer has the design-run marker"
head = src.split(MARK)[0]
sys.path.insert(0, here)
# The exec'd head of verify_rem_o1_upper.py uses __file__ (its sys.path line), so give the exec namespace one.
ns = {"__file__": os.path.join(here, "verify_rem_o1_upper.py"), "__name__": "verify_rem_o1_upper_head"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(head, "verify_rem_o1_upper_head", "exec"), ns)
RC0 = ns['RampedComb']; euc = ns['euc']; A1 = ns['A1']; gl8_x = ns['gl8_x']; gl8_w = ns['gl8_w']; XI = ns['XI']
INV = ns['INV_LAMBDA_V']; A_OPT = ns['A_OPT']
def make(Q):
    class RC(RC0):
        def vacuum(self, xmax=2.5):
            cp = self.cp; a = self.a
            x_lo = max(0.0, XI - 0.14)
            edges = np.concatenate([np.linspace(x_lo, self.chi[0], 140), self.chi[self.chi < xmax][1:]])
            X = np.concatenate([0.5*(b_-a_)*gl8_x + 0.5*(a_+b_) for a_, b_ in zip(edges[:-1], edges[1:])])
            W = np.concatenate([0.5*(b_-a_)*gl8_w for a_, b_ in zip(edges[:-1], edges[1:])])
            tf0 = np.tanh(0.5*np.pi*(X-self.chi_f))*np.tanh(0.5*np.pi*(X+self.chi_f))
            base_h0 = self.h0e_real(X)/tf0
            z = cp*2.0*np.pi/3.0*X
            Vs = lambda al: ive(0, z*np.sqrt(max(al, 0)/a))*np.exp(z*(np.sqrt(max(al, 0)/a)-1.0))
            Vq = sum(c*Vs(a-r) for r, c in Q)
            base_wt = base_h0*Vq*(2.0*cp/3.0)*X*W
            def gv(m0):
                dc = m0*(cp**(-1.0/3.0))
                chif = euc.chi_of_count((2.0/(3.0*np.pi))*abs(A1-dc)**1.5, cp)[0]
                tf = np.tanh(0.5*np.pi*(X-chif))*np.tanh(0.5*np.pi*(X+chif))
                return float(np.sum(base_wt*tf))
            m0 = brentq(gv, -0.5, 2.5, xtol=1e-4)
            tot = float(np.sum(base_wt*tf0))
            hv = sum(c*self.h0_imag(0.5*np.sqrt(1.0 - r/self.a)) for r, c in Q)
            return 0.5*(hv - 2*np.pi*tot), m0, hv
    return RC
VIR = [(0.0, 1.0), (1.0, -2.0), (2.0, 1.0)]
SV = [(0.0, 1.0), (0.5, -2.0), (1.0, 1.0)]
for kap in [127, 255, 511, 1023, 2047]:
    out = []
    for nm, Q in [("Vir", VIR), ("N=1", SV)]:
        rc = make(Q)(kap + 1.0, M0=1.2, CI=0.20, Cmid=0.30, r0=0.80)
        g, m0, hv = rc.vacuum(); out.append((nm, g, m0, hv))
    print("kappa=%d  a+t*(M0=1.2)=%.4f  [kappa/Lambda_V + A_opt kappa^(1/3) = %.4f]  " % (kap, rc.a + rc.tstar, kap*INV + A_OPT*kap**(1/3))
          + " | ".join("%s: g_vac=%+.2f M0_vac=%+.3f h0_vac=%+.3f" % o for o in out), flush=True)
