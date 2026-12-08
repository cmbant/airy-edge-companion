"""Exact defect of the Airy-atoms + Cardy-band glue (Proposition G of modular_bootstrap/paper/dual_spectrum.tex) at finite c.
# log: verify_dual_glue_defect.txt
Glue measure for a radius r (no zero of Ai on |u| = r):
   nu_r := sum_{|a_n| < r} d_n delta_{t_n} + rho_C 1_{t >= t(-r)} dt ,   t_n = t(a_n),  d_n = 2 pi V(t_n) J(t_n)/Ai'(a_n)^2,
with the exact window map  b = xi_* - eps u/beta,  t(u) = c' b^2/3,  J(u) = |dt/du| = 2 b c'^{1/3}/(3 beta)  (a polynomial of degree 2 resp. 1 in u).
For g entire in t (every finite-order functional, g = L_n(4 pi t) e^{-2 pi t}, n odd), put Psi(u) := g(t(u)) V(t(u)) J(u), entire in u, with  int_{-r}^{u_0} Psi du = int_0^{t(-r)} g V dt.  Then
   R_r(g) := g_vac + int g d nu_r = 2 pi [ P_r(Psi) - int_{-r}^{u_0} Psi du ] = 2 pi [ (i/2)(A_+ + A_-)  -  int_r^{u_0} Psi du ]        (Theorem D of airy_poisson.tex; r < u_0 = beta xi_*/eps),
i.e. the whole crossing defect of the glue is the Airy-Poisson arc term minus the lobe tail.  This script checks the three equalities (exact bookkeeping of d_n, t(u), J, V and of
the signs) in 30-digit arithmetic for g = L_n(4 pi t) e^{-2 pi t}, n = 1, 5, at c' = 127 and two radii, and prints the size of the defect relative to the Cardy scale 2 pi int|Psi|.
Class: exact identities (checked numerically); the identity itself is proved in the note from Theorem D."""
import mpmath as mp
mp.mp.dps = 30
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

pi = mp.pi
xis = mp.asinh(1)/pi
Kc = mp.mpf(8)/9*mp.sqrt(2*mp.sqrt(2)*pi); beta = (3*Kc/4)**(mp.mpf(2)/3)
cp = mp.mpf(127); a = cp/12; eps = cp**(-mp.mpf(2)/3); u0 = beta*xis/eps
print("c' = %s, a = %s, eps = %s, u_0 = beta xi_*/eps = %s" % (cp, mp.nstr(a, 8), mp.nstr(eps, 8), mp.nstr(u0, 8)))

def bmap(u): return xis - eps*u/beta
def tmap(u): return cp*bmap(u)**2/3
def Jmap(u): return 2*bmap(u)*cp**(mp.mpf(1)/3)/(3*beta)
def K(al, t): return mp.besseli(0, 4*pi*mp.sqrt(al*t))
def V(t): return K(a, t) - 2*K(a-1, t) + K(a-2, t)
def psi(k, t): return mp.laguerre(2*k-1, 0, 4*pi*t)*mp.exp(-2*pi*t)
def Psi(k, u):
    t = tmap(u); return psi(k, t)*V(t)*Jmap(u)
def gvac(k): return psi(k, -a) - 2*psi(k, 1-a) + psi(k, 2-a)

az = [mp.airyaizero(n) for n in range(1, 9)]
dAi = [mp.airyai(z, derivative=1) for z in az]
print("zeros a_1..a_8 = %s" % ", ".join(mp.nstr(z, 6) for z in az))

# check (0): g_vac = -2 pi int g V dt and the window map sanity
for k in (1, 3):
    I = mp.quad(lambda t: psi(k, t)*V(t), [0, 1, 3, 6, 12, 25, 50])
    check("(0) n=%d: g_vac = %s, -2 pi int g V dt = %s" % (2*k-1, mp.nstr(gvac(k), 12), mp.nstr(-2*pi*I, 12)), abs(gvac(k) + 2*pi*I) < mp.mpf(10)**-15*abs(gvac(k)))
u_test = mp.mpf(-3)
check("(0) J = |dt/du|: %s vs %s" % (mp.nstr(Jmap(u_test), 12), mp.nstr(abs(mp.diff(tmap, u_test)), 12)), abs(Jmap(u_test) - abs(mp.diff(tmap, u_test))) < mp.mpf(10)**-20)

def Rp(u): return (mp.airybi(u) - 1j*mp.airyai(u))/mp.airyai(u)
def Rm(u): return (mp.airybi(u) + 1j*mp.airyai(u))/mp.airyai(u)

for r in (mp.mpf('3.2'), mp.mpf('7.3')):       # between a_2,a_3 and a_4,a_5 resp.
    N = sum(1 for z in az if abs(z) < r)
    tr = tmap(-r)
    print("\n radius r = %s: N = %d atoms, t(-r) = %s, t(r) = %s" % (r, N, mp.nstr(tr, 8), mp.nstr(tmap(r), 8)))
    for k in (1, 3):
        # direct defect
        atoms = sum(2*pi*V(tmap(az[n]))*Jmap(az[n])/dAi[n]**2*psi(k, tmap(az[n])) for n in range(N))
        band = 2*pi*mp.quad(lambda t: psi(k, t)*V(t), [tr, tr+2, tr+6, tr+15, tr+40, tr+100])
        Rdirect = gvac(k) + atoms + band
        # via Psi: 2 pi [P_r - int_{-r}^{u_0} Psi du]
        Pr = sum(Psi(k, az[n])/dAi[n]**2 for n in range(N))
        Ifull = mp.quad(lambda t: psi(k, t)*V(t), [0, 0.5, 1, 2, 4, 8, tr])
        Rpsi = 2*pi*(Pr - Ifull)
        # arcs
        Ap = mp.quad(lambda th: Psi(k, r*mp.exp(1j*th))*Rp(r*mp.exp(1j*th))*1j*r*mp.exp(1j*th), [0, mp.pi/2, mp.pi])
        Am = mp.quad(lambda th: Psi(k, r*mp.exp(1j*th))*Rm(r*mp.exp(1j*th))*1j*r*mp.exp(1j*th), [-mp.pi, -mp.pi/2, 0])
        arc = 1j/2*(Ap + Am)
        tail = mp.quad(lambda t: psi(k, t)*V(t), [0, 0.5, 1, 2, tmap(r)])   # = int_r^{u_0} Psi du
        Rarc = 2*pi*(arc - tail)
        scale = 2*pi*mp.quad(lambda t: abs(psi(k, t)*V(t)), [0, 0.5, 1, 1.5, 2, 3, 6, 12, 25, 50, 100], maxdegree=5)
        check("(G) r=%s n=%d: R direct %s | via P_r - I %s | via arcs - tail %s" % (r, 2*k-1, mp.nstr(Rdirect, 10), mp.nstr(Rpsi, 10), mp.nstr(Rarc.real, 10)),
              abs(Rdirect - Rpsi) < mp.mpf(10)**-12*max(abs(gvac(k)), scale) and abs(Rpsi - Rarc) < mp.mpf(10)**-8*max(abs(Rpsi), mp.mpf(1)*scale*mp.mpf(10)**-6) and abs(Rarc.imag) < mp.mpf(10)**-10*max(abs(Rpsi), scale))
        print("      |R|/(2 pi int|g V|) = %s   (g_vac/(2 pi int|gV|) = %s)" % (mp.nstr(abs(Rdirect)/scale, 5), mp.nstr(gvac(k)/scale, 5)))
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
