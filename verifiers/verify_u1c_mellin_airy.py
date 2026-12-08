"""Checks for general_theorems.tex Section 7.3 (Lemma 7.4, Theorem 7.5): the Airy c^{1/3} lower bound for the
U(1)^c spinless bootstrap / Cohn-Elkies -1 eigenfunction LP by the Mellin strip 0 <= Re z <= c.

Test functions: the -1 eigenfunctions f = L_n^{(c-1)}(4 pi D) e^{-2 pi D} (n odd) of the radial Fourier transform in
d = 2c, written in D = |x|^2/2; Mt(z) := (2pi)^z/Gamma(z) int f D^{z-1} dD.
(1) Functional equation Mt(z) = -Mt(c - z) (integer and non-integer c), and Mellin inversion
    f rho0(c xi) = (1/(2 pi xi)) int Gamma(c(mu+i nu))/Gamma(c) (2 pi c xi)^{c(1-mu-i nu)} Mt(c(mu+i nu)) dnu.
(2) Lemma 7.4: Re H(-i nu) = Re H(1 - i nu) = h_B(nu); Re H(sigma - i nu) equals the Poisson solution on the strip with
    boundary values h_B; the majorant |Mt(c(1-zeta))| <= M[f] |1+zeta|^{1/2} exp(c Re H(zeta) + 1/(6c)).
(3) A stronger numerical form of Lemma 7.4(3) (whose analytic proof, Lemma T.3(4) of mellin_airy_toolkit.tex,
    gives -d_nu Psi(1-sigma,nu) >= (3/28) sigma min(nu,1/nu)): -d_nu Psi(1-sigma,nu) >= sin(pi sigma) G0(nu) >= 0.15 sin(pi sigma) min(nu,1/nu)
    (sigma <= 1/2), G0 the explicit kernel integral; numerical evidence only.
(4) Deep lobe: log(tan x/x) <= 1.18 x^2/3 on (0, pi/4]; psi(a) := S0(1-sigma) + sigma log(2 pi xi), xi = 1/pi^2 - a, <= -5 a^{3/2} on
    (0, 1/(2 pi^2)] with sigma = min(1/2, 2 sqrt(3a)), and psi(a)/a^{3/2} -> -4 pi^2/sqrt 3.
(5) Edge kernel: log K_c(w,s) -> pi^2 w^3/36 + pi^2 s w (c = 1e4..1e10).
(6) Saddle identity, beta_U1 = (pi^2 sqrt3)^{2/3}, A_opt^U1 = |a_1|/beta, A_2^{*,U1}(0) = |z_2(alpha)|/beta with z_1(alpha) = 0.
"""
import mpmath as mp
mp.mp.dps = 30
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
pi = mp.pi
def Hc(zeta):
    R = lambda z: mp.log((1 - z)*mp.tan(pi*z/2)/z) if z != 0 else mp.log(pi/2)
    return mp.quad(lambda t: R(t*zeta)*zeta, [0, 1])
hB = lambda nu: nu*mp.atan(nu) - mp.log(1 + nu**2)/2
def f_lag(n, c): return lambda D: mp.laguerre(n, c - 1, 4*pi*D)*mp.exp(-2*pi*D)
def Mt(f, z): return (2*pi)**z/mp.gamma(z)*mp.quad(lambda D: f(D)*D**(z - 1), [0, 1, 4, mp.inf])
rho0 = lambda D, c: (2*pi)**c*D**(c - 1)/mp.gamma(c)
# (1)
worst = 0
for (n, c) in [(1, 6), (3, 6), (5, 10), (3, mp.mpf('2.5'))]:
    f = f_lag(n, c)
    for z in [mp.mpc(c/3, 0.7), mp.mpc(c/2 - 0.4, -1.3), mp.mpc(0.6, 2.0)]:
        worst = max(worst, abs(Mt(f, z) + Mt(f, c - z))/abs(Mt(f, z)))
check("(1) Mt(z) + Mt(c-z) = 0 for (n,c) in {(1,6),(3,6),(5,10),(3,2.5)}", worst < 1e-15, f"max rel = {mp.nstr(worst, 3)}")
c, n = 6, 1; f = f_lag(n, c); xi = mp.mpf('0.15'); mu = mp.mpf('0.5')
inv = mp.quad(lambda nu: (mp.gamma(c*(mu + 1j*nu))/mp.gamma(c)*(2*pi*c*xi)**(c*(1 - mu - 1j*nu))*Mt(f, c*(mu + 1j*nu))).real, [-6, -2, 0, 2, 6])/(2*pi*xi)
ex = f(c*xi)*rho0(c*xi, c)
check("(1) Mellin inversion constant 1/(2 pi xi) (c=6, n=1, xi=0.15)", abs(inv - ex) < 1e-8, f"{mp.nstr(inv, 12)} vs {mp.nstr(ex, 12)}")
# (2)
e1 = max(abs(Hc(mp.mpc(0, -nu)).real - hB(nu)) + abs(Hc(mp.mpc(1, -nu)).real - hB(nu)) for nu in [0.3, 1, 2.5, 6])
check("(2) Re H = h_B on both edges, nu in {0.3,1,2.5,6}", e1 < 1e-15, f"max err = {mp.nstr(e1, 3)}")
def poisson(mu, nu):
    P = lambda m, t: mp.sin(pi*m)/(2*(mp.cosh(pi*(nu - t)) - mp.cos(pi*m)))
    return mp.quad(lambda t: (P(mu, t) + P(1 - mu, t))*hB(t), [-mp.inf, nu - 2, nu, nu + 2, mp.inf])
e2 = max(abs(poisson(1 - s, nu) - Hc(mp.mpc(s, -nu)).real) for (s, nu) in [(0.1, 0.5), (0.3, 2.0), (0.5, 4.0), (0.8, 1.0)])
check("(2) Re H(sigma - i nu) = strip Poisson solution with data h_B", e2 < 1e-12, f"max err = {mp.nstr(e2, 3)}")
rmax = 0
for (n, c) in [(1, 6), (3, 6), (3, mp.mpf('2.5')), (5, 10)]:
    f = f_lag(n, c); Mf = mp.quad(lambda D: abs(f(D))*rho0(D, c), [0, 0.2, 0.5, 1, 2, 4, mp.inf])
    for zeta in [mp.mpc(s, v) for s in (0.1, 0.4, 0.7, 0.95) for v in (-2, -0.5, 0.8)]:
        r = abs(Mt(f, c*(1 - zeta)))/(Mf*abs(1 + zeta)**0.5*mp.exp(c*Hc(zeta).real + 1/(6*c)))
        rmax = max(rmax, r)
check("(2) majorant |Mt(c(1-zeta))| <= M[f]|1+zeta|^{1/2} e^{c Re H + 1/6c} on 48 points, c in {6, 2.5, 10}", rmax < 1, f"max ratio = {mp.nstr(rmax, 4)}")
# (3)
phi = lambda t: pi/2 - mp.atan(t)
G0 = lambda nu: mp.quad(lambda t: (1/(mp.cosh(pi*(nu - t)) + 1) - 1/(mp.cosh(pi*(nu + t)) + 1))*phi(t), [0, nu, nu + 3, mp.inf])/2
gr = [mp.mpf(k)/20 for k in range(1, 21)] + [mp.mpf(1) + k for k in range(1, 60, 3)]
kmin = min(G0(nu)/min(nu, 1/nu) for nu in gr)
check("(3) G0(nu) >= 0.15 min(nu, 1/nu) on a grid nu in [0.05, 59] (G0 odd, G0'(0) > 0, nu G0(nu) -> 1/pi)", kmin > 0.15, f"min ratio = {mp.nstr(kmin, 4)}; nu*G0(nu) at nu=200: {mp.nstr(200*G0(mp.mpf(200)), 4)}")
Psi = lambda m, nu: Hc(mp.mpc(1 - m, -nu)).real + (1 - m + m/2*mp.log(m**2 + nu**2) - nu*mp.atan(nu/m))
bad = 0
for s in [0.02, 0.1, 0.3, 0.5]:
    for nu in [0.1, 0.7, 2.0, 8.0]:
        d = -mp.diff(lambda v: Psi(1 - mp.mpf(s), v), nu)
        bad += not (d >= mp.sin(pi*s)*G0(mp.mpf(nu))*(1 - 1e-12))
check("(3) -d_nu Psi(1-sigma,nu) >= sin(pi sigma) G0(nu) at 16 points", bad == 0)
# (4)
xs = [pi/4*k/400 for k in range(1, 401)]
check("(4) log(tan x/x) <= 1.18 x^2/3 on (0, pi/4]", all(mp.log(mp.tan(x)/x) <= 1.18*x**2/3 for x in xs))
S0 = lambda s: mp.quad(lambda t: mp.log(mp.tan(pi*t/2)/t), [0, s])
def psi(a):
    s = min(mp.mpf(1)/2, 2*mp.sqrt(3*a)); return S0(s) + s*mp.log(2*pi*(1/pi**2 - a))
grid = [mp.mpf(1)/(2*pi**2)*k/200 for k in range(1, 201)]
mx = max(psi(a)/a**1.5 for a in grid)
check("(4) psi(a) <= -5 a^{3/2} on (0, 1/(2pi^2)]", mx < -5, f"max psi/a^1.5 = {mp.nstr(mx, 5)}; psi(1e-8)/a^1.5 = {mp.nstr(psi(mp.mpf('1e-8'))/mp.mpf('1e-12'), 8)} vs -4pi^2/sqrt3 = {mp.nstr(-4*pi**2/mp.sqrt(3), 8)}")
# (5)
def logK(c, w, s):
    eps = mp.mpf(c)**(-mp.mpf(1)/3); xi = 1/pi**2 + eps**2*s
    return mp.loggamma(c*(1 - eps*w)) - mp.loggamma(c) + c*eps*w*mp.log(2*pi*c*xi) + c*Hc(eps*w)
errs = []
for c in [1e4, 1e6, 1e8, 1e10]:
    errs.append(max(abs(logK(mp.mpf(c), w, s) - (pi**2*w**3/36 + pi**2*s*w)) for w in [mp.mpc(1, 0), mp.mpc(1, 3), mp.mpc(2, -1)] for s in [-2, 0, 1.5]))
check("(5) log K_c(w,s) -> pi^2 w^3/36 + pi^2 s w", errs[-1] < 1e-3 and errs[-1] < errs[0]/50, "max err at c = 1e4..1e10: " + ", ".join(mp.nstr(e, 3) for e in errs))
# (6)
a_, b_ = mp.mpf('0.7'), mp.mpf('-0.4'); u = 2*a_
lhs = u**3/12 - (a_**2 - b_**2)*u + (2*a_*b_)**2/u; rhs = -mp.mpf(4)/3*mp.re(mp.mpc(a_, b_)**3)
check("(6) saddle identity u^3/12 - x u + y^2/u at u = 2 Re sqrt z equals -(4/3) Re z^{3/2}", abs(lhs - rhs) < 1e-25)
beta = (pi**2*mp.sqrt(3))**(mp.mpf(2)/3); a1 = mp.airyaizero(1)
check("(6) beta_U1 (pi^2/beta)(3/pi^2)^{1/3} = 1 and beta^{3/2} = sqrt3 pi^2", abs(pi**2/beta*(3/pi**2)**(mp.mpf(1)/3) - 1) < 1e-25 and abs(beta**1.5 - mp.sqrt(3)*pi**2) < 1e-20, f"beta = {mp.nstr(beta, 12)}")
# Clark nodes with z_1 = 0: zeros of Ai'(0)Ai(x) - Ai(0)Ai'(x)
z2 = mp.findroot(lambda x: mp.airyai(0, 1)*mp.airyai(x) - mp.airyai(0)*mp.airyai(x, 1), -3.0)
check("(6) A_opt^U1 = |a_1|/beta = 0.35233642 and A_2^{*,U1}(0) = |z_2|/beta = 0.45629866", abs(-a1/beta - mp.mpf('0.3523364248')) < 1e-9 and abs(-z2/beta - mp.mpf('0.456298662')) < 1e-8, f"{mp.nstr(-a1/beta, 11)}, z_2 = {mp.nstr(z2, 10)}, {mp.nstr(-z2/beta, 11)}")
print("ALL PASS" if ok else "SOME CHECK FAILED")
raise SystemExit(0 if ok else 1)
