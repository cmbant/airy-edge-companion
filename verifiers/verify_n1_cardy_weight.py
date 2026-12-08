"""Checks for n1_super_virasoro.tex (N=1 super-Virasoro NS spinless bootstrap at Airy order).

(1) Reduction: eta^3/theta_3 has weight 1 on tau = i beta; the chiral NS vacuum character over the generic one is
    1 - q^{1/2}; the S-image of the vacuum term beta^{-1} e^{2 pi a/beta}(1 - e^{-pi/beta})^2 equals
    int 2 pi V e^{-2 pi beta t} dt with V := K_a - 2 K_{a-1/2} + K_{a-1}, K_alpha = I_0(4 pi sqrt(alpha t)).
(2) Lemma 1(a): V = sum_{k>=2} v_k t^k, v_k >= 0, v_2 = 2 pi^4; sandwich
    (pi^2 t/(a-1)) I_2(w_{a-1}) <= V <= (pi^2 t/a) I_2(w_a).
(3) Lemma 1(b),(c): K_a <= 10 a max(1, 1/t) V for t >= 4/kappa; V >= 0.62 K_a for t >= xibar kappa (kappa >= 39).
(4) Lemma 1(e) (A.3 analogue) constants: V(1/4pi) >= pi^2/8.
(5) Lemma 1(d) (A.4(b) analogue): V = as(kappa L(x)) [(1 - e^{-2 pi x})^2 + eps_V], kappa |eps_V| bounded on
    x >= xi_*/2, and the factor (1 - e^{-2 pi xi_*})^2 = 0.686.
"""
import mpmath as mp
mp.mp.dps = 40
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
pi = mp.pi
xis = mp.asinh(1)/pi; xib = xis**2/3
K = lambda al, t: mp.besseli(0, 4*pi*mp.sqrt(al*t))
V = lambda a, t: K(a, t) - 2*K(a - mp.mpf(1)/2, t) + K(a - 1, t)
# (1)
q = lambda b: mp.exp(-2*pi*b)
eta = lambda b: q(b)**(mp.mpf(1)/24)*mp.nprod(lambda n: 1 - q(b)**n, [1, mp.inf])
th3 = lambda b: mp.jtheta(3, 0, mp.exp(-pi*b))
X = lambda b: eta(b)**3/th3(b)
b = mp.mpf('0.7')
check("(1) eta^3/theta_3(i/beta) = beta * eta^3/theta_3(i beta)", abs(X(1/b) - b*X(b)) < 1e-30)
Q = mp.mpf('0.13'); s = mp.sqrt(Q)
gen = mp.nprod(lambda n: (1 + s**(2*n - 1))/(1 - Q**n), [1, mp.inf])
vac = mp.nprod(lambda n: (1 + s**(2*n + 1))/(1 - Q**(n + 1)), [1, mp.inf])  # vacuum: no G_{-1/2}, no L_{-1}
check("(1) chiral NS vacuum / generic = 1 - q^{1/2}", abs(vac/gen - (1 - s)) < 1e-30)
a, be = mp.mpf(4), mp.mpf('0.8')
lhs = mp.exp(2*pi*a/be)*(1 - mp.exp(-pi/be))**2/be
rhs = 2*pi*mp.quad(lambda t: V(a, t)*mp.exp(-2*pi*be*t), [0, 1, 5, 20, mp.inf])
check("(1) S-image of the N=1 vacuum = int 2 pi V e^{-2 pi beta t}", abs(lhs/rhs - 1) < 1e-25, f"{mp.nstr(lhs, 15)}")
# (2)
okc = True
for a in [mp.mpf('3.25'), mp.mpf(10), mp.mpf(100)]:
    vk = [(4*pi**2)**k/mp.factorial(k)**2*(a**k - 2*(a - mp.mpf(1)/2)**k + (a - 1)**k) for k in range(31)]
    okc &= abs(vk[0]) < 1e-30 and abs(vk[1]) < 1e-30 and abs(vk[2] - 2*pi**4) < 1e-25 and min(vk[2:]) > 0
    for t in [mp.mpf(10)**e for e in range(-3, 3)]:
        w = lambda al: 4*pi*mp.sqrt(al*t)
        lo = pi**2*t/(a - 1)*mp.besseli(2, w(a - 1)); hi = pi**2*t/a*mp.besseli(2, w(a)); v = V(a, t)
        okc &= lo <= v <= hi
check("(2) series v_0 = v_1 = 0, v_2 = 2 pi^4, v_k > 0 (k <= 30), and sandwich, a in {3.25, 10, 100}, t in 1e-3..1e2", okc)
# (3)
worst_b, worst_c = 0, 10
for kap in [39, 100, 1000, 10000]:
    a = mp.mpf(kap)/12
    for j in range(400):
        t = mp.mpf(4)/kap*mp.mpf(10)**(j/400*mp.log10(kap**2))
        r = K(a, t)/(a*max(1, 1/t)*V(a, t)); worst_b = max(worst_b, r)
        if t >= xib*kap: worst_c = min(worst_c, V(a, t)/K(a, t))
check("(3) K_a <= 10 a max(1,1/t) V on t in [4/kappa, 4 kappa], kappa in {39,100,1000,1e4}", worst_b < 10, f"max ratio = {mp.nstr(worst_b, 4)}")
check("(3) V >= 0.62 K_a for t >= xibar kappa", worst_c >= 0.62, f"min V/K_a = {mp.nstr(worst_c, 4)}")
# (4)
check("(4) V(1/(4 pi)) >= v_2 t^2 = pi^2/8 (a = 3.25)", V(mp.mpf('3.25'), 1/(4*pi)) >= pi**2/8)
# (5)
as_ = lambda z: mp.exp(z)/mp.sqrt(2*pi*z)
mx = []
for kap in [39, 390, 3900, 39000]:
    a = mp.mpf(kap)/12; m = 0
    for x in [xis/2 + k*mp.mpf('0.05') for k in range(40)]:
        t = kap*x**2/3; z0 = kap*2*pi/3*x
        m = max(m, abs(V(a, t)/as_(z0) - (1 - mp.exp(-2*pi*x))**2)*kap)
    mx.append(m)
check("(5) kappa |eps_V| bounded on x in [xi_*/2, xi_*/2 + 2]", max(mx) < 40 and mx[-1] < 1.2*mx[-2] + 1, "kappa*max|eps_V| at kappa = 39..39000: " + ", ".join(mp.nstr(v, 4) for v in mx) + f"; (1-e^(-2 pi xi_*))^2 = {mp.nstr((1 - mp.exp(-2*pi*xis))**2, 6)}")
print("ALL PASS" if ok else "SOME CHECK FAILED")
raise SystemExit(0 if ok else 1)
