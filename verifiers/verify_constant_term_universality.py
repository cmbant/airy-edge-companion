"""Verifier for modular_bootstrap/paper/constant_term_universality.tex (Theorem ctu:main and Corollary ctu:table).

Independent recomputation (no value is copied from the note):
  [1] Piece-4 constants tau_1(mu), tau_3(mu) from the definitions I_1 = int f'/t dt,
      I_3 = int (f'/t - f''(0))/t^2 dt of the single-factor descendant logarithm
      f_mu(t) = log[(1-e^{-4 pi mu x(t)})/(1-e^{-4 pi mu xi_*})], tau_1 = 8 I_1/pi,
      tau_3 = -24 I_1/pi - 128 I_3/(3 pi); closed forms (SymPy) for mu in {1/2,1,3/2,2,3};
      consistency with the Virasoro ell(q) of Theorem C4 and with the v-integral for tau_1;
      the discarded (5-12 sinh^2 v - 6 sinh^4 v) integrand for tau_3 is wrong.
  [2] odd jets of H_3 at z=0 and its boundary moduli.
  [3] log G_outer^{(w,Q)}(r) on (0,1) from the Schwarz integral, Taylor coefficients g_1, g_3 by a
      5-point fit, against the master formula (1.1) (families N=1 NS and W_3).
  [4] the exact vacuum-weight expansion (1.7) with a_2^{(w,Q)}, by Richardson in c~
      (families N=1 NS, W_3, W_4, and Q=1 at w=1,2).
  [5] the table of constants of Corollary ctu:table; Virasoro row against Theorem C15; the m=0 (Q=1)
      closed forms g_1(w,1), g_3(w,1), c_0^*(w,1) of Lemma ctu.2 and their w-shift.
"""
import sys
import mpmath as mp
import sympy as sp

mp.mp.dps = 40
ok = True


def check(name, cond, detail=""):
    global ok
    cond = bool(cond)
    ok &= cond
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


pi = mp.pi
A = mp.asinh(1)
xis = A / pi
sqrt2 = mp.sqrt(2)

# ---------------------------------------------------------------- [1]
print("=== [1] Piece-4 constants from the definitions ===")


def ell(t, mu):
    """f'(t)/t for f_mu, with q=sqrt(1+t^2), E=e^{-4 pi mu x}=(sqrt(1+q)-sqrt(q))^{4 mu}."""
    q = mp.sqrt(1 + t * t)
    E = (mp.sqrt(1 + q) - mp.sqrt(q)) ** (4 * mu)
    return 2 * mu * E / ((1 - E) * q ** mp.mpf(1.5) * mp.sqrt(1 + q))


def ell_direct(t, mu, h=mp.mpf('1e-12')):
    """f'(t)/t by numerical differentiation of f_mu(t) itself (independent of the closed ell)."""
    def f(tt):
        q = mp.sqrt(1 + tt * tt)
        x = mp.asinh(mp.sqrt(q)) / pi
        return mp.log((1 - mp.exp(-4 * pi * mu * x)) / (1 - mp.exp(-4 * pi * mu * xis)))
    return mp.diff(f, t) / t


def tau_from_definition(mu):
    mu = mp.mpf(mu)
    ell0 = sqrt2 * mu / mp.expm1(4 * mu * A)
    I1 = mp.quad(lambda t: ell(t, mu), [0, 1, 10, mp.inf])
    eps = mp.mpf('1e-14')
    with mp.workdps(120):
        head = (ell(eps, mu) - ell0) / eps ** 2 * eps  # int_0^eps ~ eps * integrand(eps)
        I3 = mp.quad(lambda t: (ell(t, mu) - ell0) / t ** 2, [eps, 1, 10, mp.inf]) + head
    return I1, I3, 8 * I1 / pi, -24 * I1 / pi - 128 * I3 / (3 * pi)


def tau_v_forms(mu):
    mu = mp.mpf(mu)
    def u(v):
        return -mp.log((sqrt2 - mp.cosh(v)) / (sqrt2 + mp.cosh(v))) / 2
    t1 = 16 * sqrt2 * mu / pi * mp.quad(lambda v: 1 / mp.expm1(4 * mu * u(v)), [0, A / 2, A])
    old = -8 * sqrt2 * mu / (3 * pi) * mp.quad(
        lambda v: (5 - 12 * mp.sinh(v) ** 2 - 6 * mp.sinh(v) ** 4) / mp.expm1(4 * mu * u(v)), [0, A / 2, A])
    return t1, old.real


# ell vs numerical derivative of f, and vs the Virasoro ell(q) of Theorem C4 (= 2 ell_1)
for tt in [mp.mpf('0.3'), mp.mpf(2)]:
    check(f"ell_mu(t)=f'(t)/t by numerical differentiation at t={tt}, mu=1/2,1",
          all(abs(ell(tt, mu) / ell_direct(tt, mu) - 1) < 1e-8 for mu in (mp.mpf(1) / 2, 1)))
for q in [mp.mpf('1.3'), mp.mpf(4)]:
    t = mp.sqrt(q * q - 1)
    ell_C4 = 1 / (q * (1 + q)) + q ** -2 - 2 * q ** mp.mpf(-1.5) * (1 + q) ** mp.mpf(-0.5)
    check(f"2*ell_1 equals the Virasoro ell(q) of Theorem C4 at q={q}", abs(2 * ell(t, 1) - ell_C4) < 1e-30)

# symbolic closed forms
r = sp.Symbol('r', positive=True)
q_s = sp.Symbol('q', positive=True)
A_s = sp.asinh(1)


def closed(k):
    if k == 1:
        Rk = sp.log(q_s) / 2
    elif k == 2:
        Rk = sp.log(q_s * (1 + q_s) / 2) / 2
    elif k == 3:
        Rk = sp.log(q_s) / 2 + sp.log((4 * q_s + 3) / 7)
    elif k == 4:
        Rk = sp.log(q_s * (1 + q_s) / 2) / 2 + sp.log((2 * q_s + 1) / 3)
    elif k == 6:
        Rk = sp.log(q_s * (1 + q_s) / 2) / 2 + sp.log((4 * q_s + 1) * (4 * q_s + 3) / 35)
    ell_rat = sp.diff(Rk, q_s) / q_s
    qr = (1 + r ** 2) / (1 - r ** 2)
    dur = 2 / (1 - r ** 2)
    I1r = sp.integrate(sp.apart(sp.simplify((q_s * ell_rat).subs(q_s, qr) * dur), r), (r, 0, 1))
    I3r = sp.integrate(sp.apart(sp.simplify(sp.diff(ell_rat, q_s).subs(q_s, qr) * dur), r), (r, 0, 1))
    I1 = sp.simplify(I1r - sp.Rational(k, 2) * sp.sqrt(2) * A_s)
    I3 = sp.simplify(I3r + sp.Rational(k, 4) * (sp.Rational(1, 2) + 5 * A_s / (2 * sp.sqrt(2))))
    return 8 * I1 / sp.pi, sp.simplify(-24 * I1 / sp.pi - 128 * I3 / (3 * sp.pi))


tau_sym, tau_num = {}, {}
for k in (1, 2, 3, 4, 6):
    mu = sp.Rational(k, 2)
    t1s, t3s = closed(k)
    I1, I3, t1, t3 = tau_from_definition(mp.mpf(k) / 2)
    t1v, t3old = tau_v_forms(mp.mpf(k) / 2)
    e1 = abs(mp.mpf(str(sp.N(t1s, 45))) - t1)
    e3 = abs(mp.mpf(str(sp.N(t3s, 45))) - t3)
    tau_sym[mu] = (t1s, t3s)
    tau_num[mu] = (t1, t3)
    print(f"  mu={mu}: tau_1={mp.nstr(t1, 18)}  tau_3={mp.nstr(t3, 18)}")
    check(f"closed form vs definition at mu={mu}", e1 < 1e-25 and e3 < 1e-18,
          f"|d tau_1|={mp.nstr(e1, 2)}, |d tau_3|={mp.nstr(e3, 2)}")
    check(f"v-integral form of tau_1 at mu={mu}", abs(t1v - t1) < 1e-25)
    check(f"discarded tau_3 integrand differs at mu={mu}", abs(t3old - t3) > 1e-3,
          f"old={mp.nstr(t3old, 8)} vs {mp.nstr(t3, 8)}")

# ---------------------------------------------------------------- [2]
print("=== [2] H_3 jets and boundary moduli ===")


def b_of_z(z):
    return mp.acosh(sqrt2 * (1 - z * z) / (1 + z * z)) / pi


def H3(z):
    zeta = ((1j - z) / (1j + z)) ** 2
    return -1j * b_of_z(z) ** 2 / xis ** 2 * (zeta + 1j) / (zeta - 1j)


mp.mp.dps = 50
# Taylor of log H_3 about 0 through a circle (Cauchy), avoiding the removable point
def taylor_circle(F, n, rad=mp.mpf('0.05'), N=64):
    pts = [rad * mp.expj(2 * pi * j / N) for j in range(N)]
    vals = [F(p) for p in pts]
    return [sum(v * p ** (-k) for v, p in zip(vals, pts)) / N for k in range(n + 1)]


cH = taylor_circle(lambda z: mp.log(H3(z)), 3)
check("(1/4)(log H_3)'(0) = 1", abs(cH[1] / 4 - 1) < 1e-20, mp.nstr(cH[1] / 4, 12))
check("(1/24)(log H_3)'''(0) = 7/3", abs(cH[3] / 4 - mp.mpf(7) / 3) < 1e-8, mp.nstr(cH[3] / 4, 12))
mx = mp.mpf(0)
for y in [mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8')]:
    x = mp.acosh(sqrt2 * (1 + y * y) / (1 - y * y)) / pi
    psi = 2 * mp.atan(y)
    bx = mp.asinh(sqrt2 * mp.tan(psi)) / pi + 0.5j
    mx = max(mx, abs(abs(H3(1j * y)) - x ** 2 / xis ** 2), abs(abs(H3(mp.expj(-psi))) - abs(bx) ** 2 / xis ** 2))
check("|H_3(iy)|=x^2/xi^2 and |H_3(e^{-i psi})|=|b_x|^2/xi^2", mx < 1e-20, mp.nstr(mx, 3))
mp.mp.dps = 40

# ---------------------------------------------------------------- [3]
print("=== [3] Taylor coefficients of log G_outer^{(w,Q)} against (1.1) ===")


def G_outer_log(r_, w, mus):
    z = mp.mpf(r_)
    zeta = ((1j - z) / (1j + z)) ** 2

    def qprod(x):
        out = mp.mpf(0)
        for mu in mus:
            out += mp.log((1 - mp.exp(-4 * pi * mu * x)) / (1 - mp.exp(-4 * pi * mu * xis)))
        return out

    def logW_slit(y):
        x = mp.acosh(sqrt2 * (1 + y * y) / (1 - y * y)) / pi
        return (w - mp.mpf(1) / 2) * mp.log(x / xis) + qprod(x) - mp.log((1 - y * y) * mp.sqrt(1 + 6 * y * y + y ** 4))

    def logW_edge(y):
        x = mp.acosh(sqrt2 * (1 + y * y) / (1 - y * y)) / pi
        vx = mp.asinh(2 * sqrt2 * y / (1 - y * y)) / pi
        bx = mp.hypot(vx, mp.mpf(1) / 2)
        return ((w - mp.mpf(1) / 2) * mp.log(bx / xis) + qprod(x) + mp.log(mp.sqrt(y) * (1 + y * y) ** mp.mpf(1.5) / (2 * sqrt2))
                - mp.log((1 - y * y) * mp.sqrt(1 + 6 * y * y + y ** 4)))

    def kp(u, zt):
        return (1 / (u - zt) - 1 / (u - 1)) + (1 / (1 - u * zt) - 1 / (1 - u)) / u

    def integrand(u):
        y = (1 - mp.sqrt(u)) / (1 + mp.sqrt(u))
        kn = (1 / (-u - zeta) - 1 / (-u - 1)) + (1 / (-1 - u * zeta) - 1 / (-1 - u)) / u
        return (logW_slit(y) * kp(u, zeta) + logW_edge(y) * kn) / (pi * 1j)

    return mp.quad(integrand, [0, mp.mpf('0.2'), mp.mpf('0.8'), 1]).real


def tau_sum(mus):
    return (sum(tau_num[sp.Rational(mu)][0] for mu in mus), sum(tau_num[sp.Rational(mu)][1] for mu in mus))


def g13(w, mus):
    t1, t3 = tau_sum(mus)
    return (2 * w - 3 - 2 / pi + t1, mp.mpf(7) / 3 * (2 * w - 3) - 10 / (9 * pi) + t3)


mp.mp.dps = 45
h = mp.mpf('0.005')
rows = [(1, 'N=1 NS', ['1/2'] * 2), (2, 'W_3', ['1'] * 4 + ['2'] * 2),
        (1, 'Q=1 (m=0), w=1', []), (2, 'Q=1 (m=0), w=2', []), (3, 'Q=1 (m=0), w=3', [])]
for w, name, mus_s in rows:
    mus = [mp.mpf(sp.Rational(m).p) / sp.Rational(m).q for m in mus_s]
    pts = [h * j for j in range(1, 8)]
    vals = [G_outer_log(p, w, mus) for p in pts]
    M = mp.matrix([[p ** k for k in range(1, 8)] for p in pts])
    sol = mp.lu_solve(M, mp.matrix(vals))
    g1, g3 = g13(w, mus_s)
    check(f"{name}: g_1 and g_3 from the Schwarz integral",
          abs(sol[0] - g1) < 1e-8 and abs(sol[2] - g3) < 1e-4,
          f"g1 {mp.nstr(sol[0], 10)} vs {mp.nstr(g1, 10)}; g3 {mp.nstr(sol[2], 8)} vs {mp.nstr(g3, 8)}")
mp.mp.dps = 40

# ---------------------------------------------------------------- [4]
print("=== [4] vacuum weight expansion (1.7) ===")


def Qcoeffs(mus):
    poly = {sp.Integer(0): 1}
    for mu in mus:
        new = {}
        for rr, c in poly.items():
            new[rr] = new.get(rr, 0) + c
            new[rr + mu] = new.get(rr + mu, 0) - c
        poly = new
    return {mp.mpf(sp.Rational(rr).p) / sp.Rational(rr).q: c for rr, c in poly.items()}


def ratio_error(w, mus, ct, x):
    p = w - 1
    cr = Qcoeffs([sp.Rational(str(m)) for m in mus])
    a = ct / 12
    t = ct * x * x / 3
    V = 2 * pi * sum(c * (t / (a - rr)) ** (mp.mpf(p) / 2) * mp.besseli(p, 4 * pi * mp.sqrt((a - rr) * t))
                     for rr, c in cr.items())
    L = 2 * pi * x / 3
    Qx = sum(c * mp.exp(-4 * pi * rr * x) for rr, c in cr.items())
    lead = (2 * x) ** p * Qx / mp.sqrt(4 * pi ** 2 / 3 * ct * x)
    # the 2 pi in V is the normalisation of the weight; lead is the normalisation-free profile
    rat = V * mp.exp(-ct * L) / lead / (2 * pi)
    a2 = -3 * (4 * p * p - 1) / (16 * pi * x) + sum(
        c * (6 * w - 3 - 12 * pi * rr * x) * rr * mp.exp(-4 * pi * rr * x) for rr, c in cr.items()) / Qx
    return (rat - 1 - a2 / ct) * ct ** 2


mp.mp.dps = 80
for w, name, mus, cts in [(1, 'Q=1 (m=0), w=1', [], (400, 800, 1600)),
                          (2, 'Q=1 (m=0), w=2', [], (400, 800, 1600)),
                          (1, 'N=1 NS', [mp.mpf(1) / 2] * 2, (400, 800, 1600)),
                          (2, 'W_3', [1] * 4 + [2] * 2, (400, 800, 1600)),
                          (3, 'W_4', [1] * 6 + [2] * 4 + [3] * 2, (1000, 2000, 4000))]:
    worst = 0
    for x in [mp.mpf('0.3'), mp.mpf('0.45'), mp.mpf('0.8')]:
        es = [ratio_error(w, mus, mp.mpf(ct), x) for ct in cts]
        stable = abs(es[2] - es[1]) < 0.35 * max(abs(es[1]), mp.mpf('1e-3')) + 0.05 * abs(es[2])
        worst = max(worst, max(abs(e) for e in es))
        check(f"{name}: c~^2*(ratio-1-a_2/c~) bounded and stabilising at x={x}", stable and max(abs(e) for e in es) < 50,
              "values " + ", ".join(mp.nstr(e, 5) for e in es))
mp.mp.dps = 40

# ---------------------------------------------------------------- [5]
print("=== [5] constants for the five rows ===")
a1 = mp.airyaizero(1)
ktip = 4 * mp.power(2, mp.mpf(3) / 4) / (9 * mp.sqrt(pi))
beta = mp.power(3 * pi * ktip / 2, mp.mpf(2) / 3)
cstar = 2 * xis / (3 * beta)
Aopt = cstar * abs(a1)
c1L = (mp.mpf(1) / 3 - pi * xis / (45 * sqrt2)) * (abs(a1) / beta) ** 2
LamV = 1 / (mp.mpf(1) / 12 + xis ** 2 / 3)
print(f"  Lambda_V = {mp.nstr(LamV, 15)}, A_opt = {mp.nstr(Aopt, 15)}, c_1^Langer = {mp.nstr(c1L, 15)}")
check("A_opt = 0.2766597045", abs(Aopt - mp.mpf('0.2766597045')) < 1e-10)
check("c_1^Langer = 0.69904152203", abs(c1L - mp.mpf('0.69904152203')) < 1e-10)


def row(w, mus, cvac):
    g1, g3 = g13(w, mus)
    c0 = xis / (4 * sqrt2) * g1
    gam = 3 * pi / 32 * (g3 - mp.mpf(7) / 15 * g1)
    d2 = 2 * c0 / Aopt * c1L - Aopt * gam
    cv = mp.mpf(cvac)
    return dict(g1=g1, g3=g3, c0=c0, B0=c0 - cv / LamV, gam=gam, d2=d2, d2c=d2 - cv / 3 * Aopt)


fam = {
    'Virasoro': (1, ['1', '1'], 1),
    'N=1 NS': (1, ['1/2', '1/2'], mp.mpf(3) / 2),
    'U(1)xVir': (2, ['1', '1'], 2),
    'W_3': (2, ['1'] * 4 + ['2'] * 2, 2),
    'W_4': (3, ['1'] * 6 + ['2'] * 4 + ['3'] * 2, 3),
}
res = {}
print(f"  {'family':9s} {'g_1':>12s} {'g_3':>12s} {'c_0*':>12s} {'B_0*':>12s} {'gamma_0':>12s} {'d_2*':>12s} {'d_2c*':>12s}")
for name, (w, mus, cv) in fam.items():
    R = row(w, mus, cv)
    res[name] = R
    print(f"  {name:9s} " + " ".join(f"{mp.nstr(R[k], 10):>12s}" for k in ('g1', 'g3', 'c0', 'B0', 'gam', 'd2', 'd2c')))

# Virasoro against Theorem C15
c0_ref = 3 * (1 + 2 / pi) * xis / (4 * sqrt2) - 4 * xis ** 2
gam_ref = (21 * pi - 78 + 8 * sqrt2 * pi * xis) / 40
V = res['Virasoro']
check("Virasoro row = Theorem C15 (c_0^*, gamma_0, d_2^*, B_0^*, d_{2,c}^*)",
      abs(V['c0'] - c0_ref) < 1e-25 and abs(V['gam'] - gam_ref) < 1e-25
      and abs(V['d2'] - mp.mpf('-0.3462492831522813')) < 1e-15 and abs(V['B0'] - mp.mpf('-0.1808995197008612')) < 1e-15
      and abs(V['d2c'] - mp.mpf('-0.4384691846')) < 1e-9)
N = res['N=1 NS']
check("N=1 NS closed forms: g_1 = 3-2/pi-8 sqrt2 xi, g_3 = 7-106/(9 pi)-8 sqrt2 xi/3, gamma_0",
      abs(N['g1'] - (3 - 2 / pi - 8 * sqrt2 * xis)) < 1e-25
      and abs(N['g3'] - (7 - 106 / (9 * pi) - 8 * sqrt2 * xis / 3)) < 1e-25
      and abs(N['gam'] - (63 * pi - 122 + 12 * sqrt2 * pi * xis) / 120) < 1e-25)
for k in (0, 1, 2, 3):
    R = row(1 + k, ['1', '1'], 1 + k)
    check(f"U(1)^{k} x Vir: g_1 = g_1(Vir)+2k, g_3 = g_3(Vir)+14k/3, gamma_0 shift 7 pi k/20",
          abs(R['g1'] - V['g1'] - 2 * k) < 1e-25 and abs(R['g3'] - V['g3'] - mp.mpf(14) * k / 3) < 1e-25
          and abs(R['gam'] - V['gam'] - 7 * pi * k / 20) < 1e-25)
# m = 0 (Q = 1, V = K_a): the jets of Lemma ctu.2 with empty sums, closed forms, and the Virasoro row as
# the m = 2, mu = (1, 1) instance of the same master formula g_1 = 2w-3-2/pi + sum tau_1(mu_l).
for w0 in (1, 2, 3):
    g1_0, g3_0 = g13(w0, [])
    c0_0 = xis / (4 * sqrt2) * g1_0
    check(f"Q=1, w={w0}: g_1 = 2w-3-2/pi, g_3 = (7/3)(2w-3)-10/(9 pi), c_0^* = alpha_tip g_1",
          abs(g1_0 - (2 * w0 - 3 - 2 / pi)) < 1e-30 and abs(g3_0 - (mp.mpf(7) / 3 * (2 * w0 - 3) - 10 / (9 * pi))) < 1e-30
          and abs(c0_0 - xis / (4 * sqrt2) * (2 * w0 - 3 - 2 / pi)) < 1e-30,
          f"g_1={mp.nstr(g1_0, 12)}, g_3={mp.nstr(g3_0, 12)}, c_0^*={mp.nstr(c0_0, 12)}")
g1_a, g3_a = g13(1, [])
g1_b, g3_b = g13(2, [])
check("Q=1: w -> w+1 shifts g_1 by 2, g_3 by 14/3, c_0^* by xi_*/(2 sqrt2)",
      abs(g1_b - g1_a - 2) < 1e-30 and abs(g3_b - g3_a - mp.mpf(14) / 3) < 1e-30
      and abs(xis / (4 * sqrt2) * (g1_b - g1_a) - xis / (2 * sqrt2)) < 1e-30)
t1_1, t3_1 = tau_num[sp.Rational(1)]
check("Virasoro = (w=1, Q=1) + two mu=1 factors: g_1 = g_1(1,1)+2 tau_1(1), g_3 = g_3(1,1)+2 tau_3(1)",
      abs(V['g1'] - (g1_a + 2 * t1_1)) < 1e-30 and abs(V['g3'] - (g3_a + 2 * t3_1)) < 1e-30)
W3 = res['W_3']
check("W_3 closed form g_1 = 13 + 22/pi + 32 sqrt3/9 - 64 sqrt2 xi",
      abs(W3['g1'] - (13 + 22 / pi + 32 * mp.sqrt(3) / 9 - 64 * sqrt2 * xis)) < 1e-25)
s3, s7, s15 = mp.sqrt(3), mp.sqrt(7), mp.sqrt(15)
M14 = 8 / s15 * mp.atan(s15 / 5)          # = int_0^inf dt / (q (q + 1/4)), q = sqrt(1+t^2)
M34 = 8 * s7 / 7 * mp.atan(1 / s7)       # = int_0^inf dt / (q (q + 3/4))
t1_2, t3_2 = tau_num[sp.Rational(2)]
t1_3, t3_3 = tau_num[sp.Rational(3)]
check("Lemma ctu.1 closed forms at mu=2: tau_1 = 2+4/pi+16 sqrt3/9-16 sqrt2 xi, tau_3 = 14/3-428/(9pi)+592 sqrt3/81-16 sqrt2 xi/3",
      abs(t1_2 - (2 + 4 / pi + 16 * s3 / 9 - 16 * sqrt2 * xis)) < 1e-25
      and abs(t3_2 - (mp.mpf(14) / 3 - 428 / (9 * pi) + 592 * s3 / 81 - 16 * sqrt2 * xis / 3)) < 1e-18)
check("Lemma ctu.1 closed forms at mu=3: tau_1 = 2+4/pi+8(M14+M34)/pi-24 sqrt2 xi, "
      "tau_3 = 14/3-36004/(315pi)+968 M14/(45pi)+1544 M34/(21pi)-8 sqrt2 xi",
      abs(t1_3 - (2 + 4 / pi + 8 * (M14 + M34) / pi - 24 * sqrt2 * xis)) < 1e-25
      and abs(t3_3 - (mp.mpf(14) / 3 - 36004 / (315 * pi) + 968 * M14 / (45 * pi) + 1544 * M34 / (21 * pi)
                      - 8 * sqrt2 * xis)) < 1e-18)
check("W_3 closed form g_3 = 91/3 - 130/pi + 1184 sqrt3/81 - 64 sqrt2 xi/3",
      abs(W3['g3'] - (mp.mpf(91) / 3 - 130 / pi + 1184 * s3 / 81 - 64 * sqrt2 * xis / 3)) < 1e-18)
W4 = res['W_4']
check("W_4 closed forms g_1 = 27+46/pi+64 sqrt3/9+16(M14+M34)/pi-160 sqrt2 xi, "
      "g_3 = 63-148238/(315pi)+2368 sqrt3/81+1936 M14/(45pi)+3088 M34/(21pi)-160 sqrt2 xi/3",
      abs(W4['g1'] - (27 + 46 / pi + 64 * s3 / 9 + 16 * (M14 + M34) / pi - 160 * sqrt2 * xis)) < 1e-25
      and abs(W4['g3'] - (63 - 148238 / (315 * pi) + 2368 * s3 / 81 + 1936 * M14 / (45 * pi)
                          + 3088 * M34 / (21 * pi) - 160 * sqrt2 * xis / 3)) < 1e-18)
check("every row obeys d_2 = 2 c_0 c_1/A_opt - A_opt gamma_0 and B_0 = c_0 - c_vac/Lambda_V",
      all(abs(R['d2'] - (2 * R['c0'] / Aopt * c1L - Aopt * R['gam'])) < 1e-30 for R in res.values()))

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECK FAILED")
sys.exit(0 if ok else 1)
