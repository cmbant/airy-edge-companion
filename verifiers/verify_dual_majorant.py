"""Ingredients of Theorem E of modular_bootstrap/paper/dual_spectrum.tex (strong duality, uniform tightness by a primal majorant).
# log: verify_dual_majorant.txt
Exact / high-precision checks of the explicit objects used in the proof (the proof itself is in the note):
 (1) the Ξ_β functionals: g_vac(Ξ_β) = e^{2πβa}(1-e^{-2πβ})^2 - β^{-1}e^{2πa/β}(1-e^{-2π/β})^2 = -2π∫Ξ_β V dt  (Laplace transform of the Cardy weight,
     Hexagon (2-rhoC), (2-gvac-cardy)); it is < 0 for β < 1;
 (2) the majorant:  2Ξ_β(t) >= e^{-2πβt} for t >= t_0(β) := β ln(2/β)/(2π(1-β^2)), t_0 increasing on (0,1/2], t_0(1/2) = 0.1467 (so on [0.15,∞) for every β in (0,1/2]);
     negative regression: fails below t_0;
 (3) the constant C_0 = -h_vac, h := 2∫_0^{1/2} Ξ_β e^{-4πa(1/β-2)} dβ  (finite), and the mass M[h] bound (h in Ā: M[h] < ∞);
 (4) the weight w_*(t) := ∫_0^{1/2} e^{-2πβt-4πa(1/β-2)}dβ: h >= w_* on [0.15,∞), w_* >= β_1 e^{-4πβ_1 t - 4πa(1/β_1-2)} (so every Laplace transform ∫e^{-2πβt}dν, β>0, is controlled by ∫w_* dν),
     sup_{t>=0.15} e^{-2πt}/w_*(t) (the constant that controls the Cardy counting bound Z3 uniformly), g/w_* -> 0 for g = ψ_k.
Class: exact-symbolic identities checked in 30-digit arithmetic; numerical evidence for the inequalities on grids (the proofs are analytic, in the note)."""
import mpmath as mp
mp.mp.dps = 30
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)

pi = mp.pi
def K(al, t): return mp.besseli(0, 4*pi*mp.sqrt(al*t))
def V(a, t): return K(a, t) - 2*K(a-1, t) + K(a-2, t)
def Xi(be, t): return mp.exp(-2*pi*be*t) - mp.exp(-2*pi*t/be)/be
def gvac_Xi(a, be):
    return mp.exp(2*pi*be*a)*(1 - mp.exp(-2*pi*be))**2 - mp.exp(2*pi*a/be)*(1 - mp.exp(-2*pi/be))**2/be

for cp in (39, 127):
    a = mp.mpf(cp)/12
    # (1) Laplace transform of V and g_vac(Xi_beta) = -2 pi int Xi V dt
    for be in (mp.mpf('0.4'), mp.mpf('0.7')):
        def lap(b):
            f = lambda t: mp.exp(-2*pi*b*t)*V(a, t)
            tm = a/b**2
            pts = [0, 1, 4, tm/2, tm, 2*tm, 4*tm, 10*tm]
            return mp.quad(f, pts)
        L1 = lap(be); L2 = lap(1/be)
        lap_th = lambda b: mp.exp(2*pi*a/b)*(1 - mp.exp(-2*pi/b))**2/(2*pi*b)
        check("(1) c'=%d beta=%s: Laplace of V at beta: %s vs closed form %s" % (cp, be, mp.nstr(L1, 12), mp.nstr(lap_th(be), 12)), abs(L1/lap_th(be) - 1) < mp.mpf(10)**-12)
        intXiV = L1 - L2/be
        gv = gvac_Xi(a, be)
        check("(1) c'=%d beta=%s: g_vac(Xi_beta) = %s, -2 pi int Xi V = %s" % (cp, be, mp.nstr(gv, 12), mp.nstr(-2*pi*intXiV, 12)), abs(gv + 2*pi*intXiV) < mp.mpf(10)**-12*abs(gv))
        check("(1) c'=%d: sign g_vac(Xi_%s) %s 0" % (cp, be, "<" if be < 1 else ">"), (gv < 0) == (be < 1))

# (2) majorant
t0 = lambda be: be*mp.log(2/be)/(2*pi*(1 - be**2))
vals = [t0(mp.mpf(k)/1000) for k in (1, 10, 50, 100, 200, 300, 400, 500)]
check("(2) t_0(beta) increasing on (0,1/2]: %s" % ", ".join(mp.nstr(v, 5) for v in vals), all(vals[i] < vals[i+1] for i in range(len(vals)-1)))
check("(2) t_0(1/2) = %s < 0.15" % mp.nstr(t0(mp.mpf(1)/2), 8), t0(mp.mpf(1)/2) < mp.mpf('0.15'))
worst = mp.inf
for be in [mp.mpf(10)**(-k/mp.mpf(4)) for k in range(2, 13)] + [mp.mpf('0.5'), mp.mpf('0.45')]:
    for t in (mp.mpf('0.15'), mp.mpf('0.2'), 1, 3, 10, 40):
        worst = min(worst, (2*Xi(be, t) - mp.exp(-2*pi*be*t))/mp.exp(-2*pi*be*t))
check("(2) 2 Xi_beta(t) >= exp(-2 pi beta t) on the grid beta in (0,1/2], t >= 0.15 (min of the relative slack %s)" % mp.nstr(worst, 6), worst >= 0)
neg = (2*Xi(mp.mpf('0.5'), mp.mpf('0.05')) - mp.exp(-2*pi*mp.mpf('0.5')*mp.mpf('0.05')))
check("(2) negative regression: beta = 1/2, t = 0.05 < t_0 violates the majorant (slack %s)" % mp.nstr(neg, 5), neg < 0)

# (3), (4)
for cp in (39, 127, 1023):
    a = mp.mpf(cp)/12
    th = lambda be: mp.exp(-4*pi*a*(1/be - 2))
    h_vac = 2*mp.quad(lambda be: gvac_Xi(a, be)*th(be), [0, mp.mpf('0.05'), mp.mpf('0.15'), mp.mpf('0.5')])
    C0 = -h_vac
    Mh = 2*mp.quad(lambda be: (mp.exp(2*pi*a/be)/be + mp.exp(2*pi*a*be))/(2*pi)*th(be), [0, mp.mpf('0.05'), mp.mpf('0.15'), mp.mpf('0.5')])
    check("(3) c'=%d: C_0 = -h_vac = %s > 0 finite; M[h] <= %s finite" % (cp, mp.nstr(C0, 8), mp.nstr(Mh, 8)), C0 > 0 and mp.isfinite(C0) and mp.isfinite(Mh) and C0 <= 2*pi*Mh*(1 + mp.mpf(10)**-10))
    wst = lambda t: mp.quad(lambda be: mp.exp(-2*pi*be*t)*th(be), [0, mp.mpf('0.05'), mp.mpf('0.15'), mp.mpf('0.5')])
    hh = lambda t: 2*mp.quad(lambda be: Xi(be, t)*th(be), [0, mp.mpf('0.05'), mp.mpf('0.15'), mp.mpf('0.5')])
    worst = min((hh(t)/wst(t) - 1) for t in (mp.mpf('0.15'), mp.mpf('0.5'), 1, 2, 5, 15))
    check("(4) c'=%d: h >= w_* on [0.15,inf) (grid; min of h/w_* - 1 = %s)" % (cp, mp.nstr(worst, 6)), worst >= 0)
    b1 = mp.mpf('0.1')
    worst = min(wst(t)/(b1*mp.exp(-4*pi*b1*t - 4*pi*a*(1/b1 - 2))) for t in (mp.mpf('0.15'), 1, 3, 10, 30))
    check("(4) c'=%d: w_*(t) >= beta_1 exp(-4 pi beta_1 t - 4 pi a (1/beta_1 - 2)), beta_1 = 0.1 (min ratio %s >= 1)" % (cp, mp.nstr(worst, 6)), worst >= 1)
    # sup of e^{-2 pi t}/w_*(t): Z3-type constant
    ts = [mp.mpf('0.15') + mp.mpf(k)/4 for k in range(0, 160)]
    r = [mp.exp(-2*pi*t)/wst(t) for t in ts]
    imax = max(range(len(r)), key=lambda i: r[i])
    check("(4) c'=%d: sup_{t>=0.15} e^{-2 pi t}/w_*(t) = %s at t = %s (finite; tends to 0 as t grows: last/first = %s)" % (cp, mp.nstr(r[imax], 6), mp.nstr(ts[imax], 4), mp.nstr(r[-1]/r[0], 4)), r[-1] < r[0]*mp.mpf(10)**-3 or r[imax] == r[0])
    # psi_k / w_* -> 0
    ratio = [abs(mp.laguerre(5, 0, 4*pi*t))*mp.exp(-2*pi*t)/wst(t) for t in (5, 20, 40)]
    check("(4) c'=%d: |psi_5|/w_* at t = 5, 20, 40: %s (decreasing, -> 0)" % (cp, ", ".join(mp.nstr(x, 4) for x in ratio)), ratio[2] < ratio[1] < ratio[0] or ratio[2] < mp.mpf(10)**-3*ratio[0])
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
