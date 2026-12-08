"""Checks for n1_super_virasoro.tex Section 4 (fixed-weight chiral algebras: W_N, U(1)^k x Vir).

Weight w, null factor Q(q) = prod_l (1 - q^{mu_l}) = sum_r c_r q^r, a = kappa/12;
K_alpha(t) := (t/alpha)^{(w-1)/2} I_{w-1}(4 pi sqrt(alpha t)) = (2 pi t)^{w-1} sum_k (4 pi^2 alpha t)^k/(k! Gamma(k+w)),
V := sum_r c_r K_{a-r}.
(1) Laplace: 2 pi int K_alpha e^{-2 pi beta t} dt = beta^{-w} e^{2 pi alpha/beta}; hence the S-image of the vacuum term
    e^{2 pi a beta}Q(e^{-2 pi beta}) of a weight-w equation is int 2 pi V e^{-2 pi beta t} dt.
(2) Strip: |K_alpha(t)| <= K_a(t) for complex alpha with |Re sqrt alpha| <= sqrt a.
(3) Positivity: V > 0 on t > 0 once a >= sum mu (kappa >= 12 sum mu), via the Peano form; checked on a grid.
(4) Lobe asymptote: V = (t/a)^{(w-1)/2} as(kappa L(x)) [Q(e^{-4 pi x}) + eps], kappa |eps| bounded for x >= xi_*/2.
(5) Comparison with K_a: V/K_a >= c_Q > 0 on t >= xibar kappa, kappa large (c_Q -> Q(e^{-4 pi xi_*})).
Cases: W_3 (w=2, Q=(1-q)^4(1-q^2)^2), W_4 (w=3, Q=(1-q)^6(1-q^2)^4(1-q^3)^2), U(1) x Vir (w=2, Q=(1-q)^2),
N=1 (w=1, Q=(1-q^{1/2})^2) and Virasoro (w=1, Q=(1-q)^2) as controls.
"""
import mpmath as mp
mp.mp.dps = 40
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
pi = mp.pi; xis = mp.asinh(1)/pi; xib = xis**2/3
def Kw(w, al, t):
    if al == 0: return (2*pi*t)**(w - 1)/mp.gamma(w)
    return (2*pi*t)**(w - 1)*mp.hyp0f1(w, 4*pi**2*al*t)/mp.gamma(w)
def Qcoef(mus):
    c = {mp.mpf(0): mp.mpf(1)}
    for m in mus:
        n = {}
        for r, v in c.items():
            n[r] = n.get(r, 0) + v; n[r + m] = n.get(r + m, 0) - v
        c = n
    return [(r, v) for r, v in c.items() if v != 0]
def V(w, Q, a, t): return sum(v*Kw(w, a - r, t) for r, v in Q)
H = mp.mpf(1)/2
cases = [("W_3", 2, [1, 1, 1, 1, 2, 2]), ("W_4", 3, [1]*6 + [2]*4 + [3]*2), ("U(1)xVir", 2, [1, 1]), ("N=1", 1, [H, H]), ("Vir", 1, [1, 1])]
# (1)
e1 = 0
for w in [1, 2, 3]:
    for al, be in [(mp.mpf(3), mp.mpf('0.9')), (mp.mpf('0.4'), mp.mpf('1.7'))]:
        lhs = 2*pi*mp.quad(lambda t: Kw(w, al, t)*mp.exp(-2*pi*be*t), [0, 1, 5, mp.inf]); rhs = be**(-w)*mp.exp(2*pi*al/be)
        e1 = max(e1, abs(lhs/rhs - 1))
check("(1) 2 pi int K_alpha e^{-2 pi beta t} = beta^{-w} e^{2 pi alpha/beta}, w = 1,2,3", e1 < 1e-25, f"max rel err {mp.nstr(e1, 3)}")
# (2)
worst = 0
for w in [1, 2, 3]:
    a = mp.mpf(5)
    for sr in [mp.mpf(k)/4 for k in range(-8, 9)]:
        for im in [0, 0.7, 2, 5]:
            sq = mp.mpc(sr, im)*mp.sqrt(a)/2; al = sq**2
            for t in [mp.mpf('0.01'), mp.mpf(1), mp.mpf(30)]:
                worst = max(worst, abs(Kw(w, al, t))/Kw(w, a, t))
check("(2) |K_alpha| <= K_a on |Re sqrt alpha| <= sqrt a (w = 1,2,3; grid)", worst <= 1 + 1e-30, f"max ratio {mp.nstr(worst, 6)}")
for nm, w, mus in cases:
    Q = Qcoef([mp.mpf(m) for m in mus]); S = sum(mus)
    # (3)
    a = mp.mpf(S); pos = all(V(w, Q, a, t) > 0 for t in [mp.mpf(10)**(e/4) for e in range(-12, 13)])
    # (4)
    eps = []
    for kap in [mp.mpf(400)*S, mp.mpf(4000)*S]:
        a = kap/12; m = 0
        for x in [xis/2 + k*mp.mpf('0.1') for k in range(15)]:
            t = kap*x**2/3; z0 = kap*2*pi/3*x
            asym = (t/a)**((w - 1)/mp.mpf(2))*mp.exp(z0)/mp.sqrt(2*pi*z0)
            Qx = sum(v*mp.exp(-4*pi*r*x) for r, v in Q)
            m = max(m, abs(V(w, Q, a, t)/asym - Qx)*kap)
        eps.append(m)
    # (5)
    kap = mp.mpf(4000)*S; a = kap/12
    rmin = min(V(w, Q, a, t)/Kw(w, a, t) for t in [xib*kap*(1 + k*mp.mpf('0.5')) for k in range(30)])
    Qs = sum(v*mp.exp(-4*pi*r*xis) for r, v in Q)
    check(f"(3)-(5) {nm} (w={w}, sum mu={S}): V > 0 at kappa = 12 sum mu; kappa|eps| bounded; V/K_a >= c_Q on t >= xibar kappa",
          pos and eps[1] < 1.5*eps[0] + 1 and rmin > 0.5*Qs,
          f"kappa|eps| = {mp.nstr(eps[0], 4)}, {mp.nstr(eps[1], 4)}; min V/K_a = {mp.nstr(rmin, 4)} vs Q(e^(-4 pi xi_*)) = {mp.nstr(Qs, 4)}")
print("ALL PASS" if ok else "SOME CHECK FAILED")
raise SystemExit(0 if ok else 1)
