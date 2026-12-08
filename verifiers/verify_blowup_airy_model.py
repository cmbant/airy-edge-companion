"""Numerical evidence for the growth class and the Airy-transform support of the local extremal (modular_bootstrap/paper/blowup_limit.tex, 6 and 7).
# log: verify_blowup_airy_model.txt
In the variable u = -beta*zeta, f(u) = Ai(u)^2/(u - a_1) is the extremal Phi* of the Airy sign problem (common/airy_poisson.tex, Theorem B), and
e(u) = exp(-(4/3) Re u^(3/2)) = e^(H(zeta)), H(zeta) = -K Re(-zeta)^(3/2), (4/3) beta^(3/2) = K.
 (1) e^H = |exp(-(2/3)(-beta zeta)^(3/2))|^2 at random complex zeta.
 (2) Phi* lies in the decay class G_{-3/2}: sup |f(u)|(1+|u|)^(3/2)/e(u) over a complex grid is finite and moderate.
 (3) product formula Ai(x)Ai(y) = (2^(-1/3)/pi) int Ai(2^(2/3) q^2 + 2^(-1/3)(x+y)) cos((x-y)q) dq, and the translate
     representation Ai(u)^2 = (2^(-1/3)/pi) int_0^inf Ai(2^(2/3)(u+tau)) tau^(-1/2) d tau.
 (4) Airy transform mu(tau) = 2^(2/3) int f(u) Ai(2^(2/3)(u+tau)) du of the extremal vanishes for tau < 0 (numerical
     evidence for f = int_{tau >= 0} Ai(2^(2/3)(u+tau)) d mu(tau)); it is O(1) for tau > 0. Quadrature truncated at |u| <= L."""
import numpy as np
from scipy.special import airy, ai_zeros
from scipy.integrate import quad
ok = True
def check(name, cond, info=""):
    global ok
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {info}"); ok &= bool(cond)
Ai = lambda x: airy(x)[0]
a1 = ai_zeros(1)[0][0]
K = 8/9*np.sqrt(2*np.sqrt(2)*np.pi); beta = (3*K/4)**(2/3); c = 2**(2/3)
rng = np.random.default_rng(7)
zz = (rng.normal(size=2000)+1j*rng.normal(size=2000))*rng.choice([0.3, 1, 3, 8], 2000)
Hz = -K*(np.power(-zz+0j, 1.5)).real
alt = np.abs(np.exp(-(2/3)*np.power(-beta*zz+0j, 1.5)))**2
check("(1) e^H = |exp(-(2/3)(-beta zeta)^(3/2))|^2", np.max(abs(np.log(alt)-Hz)) < 1e-9, f"(max log diff {np.max(abs(np.log(alt)-Hz)):.1e})")
u = np.array([x+1j*y for x in np.linspace(-60, 8, 241) for y in np.linspace(-6, 6, 49) if abs(x+1j*y) > 1e-9])
f = Ai(u)**2/(u-a1); eu = np.exp(-(4/3)*np.power(u+0j, 1.5).real)
r = np.abs(f)*(1+np.abs(u))**1.5/eu
check("(2) sup |f|(1+|u|)^(3/2)/e(u) on a complex grid is moderate", np.max(r) < 2.0, f"(max {np.max(r):.4f})")
x0, y0 = 0.3, -1.1
lhs = Ai(x0)*Ai(y0); rhs = 2**(-1/3)/np.pi*quad(lambda q: Ai(c*q*q+2**(-1/3)*(x0+y0))*np.cos((x0-y0)*q), -12, 12, limit=400)[0]
check("(3a) product formula", abs(lhs-rhs) < 1e-10, f"({lhs:.12f} vs {rhs:.12f})")
for uu in (0.4, -1.0, -3.0):
    rhs2 = 2**(-1/3)/np.pi*quad(lambda tau: Ai(c*(uu+tau))*tau**-0.5, 0, 1e-6, limit=50)[0] \
         + 2**(-1/3)/np.pi*quad(lambda tau: Ai(c*(uu+tau))*tau**-0.5, 1e-6, 60, limit=800)[0]
    check(f"(3b) Ai(u)^2 as a superposition of translates, u = {uu}", abs(Ai(uu)**2-rhs2) < 1e-5, f"({Ai(uu)**2:.9f} vs {rhs2:.9f})")
def F(tau, L, h=1e-3):
    n = int((L+12)/h); n += n % 2
    v = np.linspace(-L, 12, n+1); y = Ai(v)**2/(v-a1)*Ai(c*(v+tau))
    return c*(h/3)*(y[0]+y[-1]+4*y[1:-1:2].sum()+2*y[2:-1:2].sum())
vals = {}
for tau in (-1.5, -0.5, 0.5, 1.0):
    vals[tau] = (F(tau, 150.0), F(tau, 300.0))
    print(f"  mu({tau:+.1f}) = {vals[tau][0]:+.3e} (L=150), {vals[tau][1]:+.3e} (L=300)")
check("(4) mu(tau) = 0 for tau < 0 to 5e-4", max(abs(vals[-1.5][1]), abs(vals[-0.5][1])) < 5e-4)
check("(4) mu(tau) = O(1) for tau > 0", vals[0.5][1] > 0.2 and vals[1.0][1] > 0.3)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
