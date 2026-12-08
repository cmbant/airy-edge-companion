"""Verifier for the general-amplitude formulas of constant_term_universality.tex
and dual_spectrum_limit.tex (Paper II).

1. ctu:Bx / ctu:V-exp-A : the coefficient B(x) of V(tc x^2/3) for a finite
   exponential-sum amplitude A(x), by Richardson extrapolation in tc, for
   w=1,2,3, a shifted mixture and complex b.                [numerical evidence]
2. Tip secant identity A'/A = 4 pi sum mu/(e^{4 pi mu x}-1) (exact symbolic) and
   the constant conversion (4/pi)*(4 pi)=16 in ctu:Csub-wQ.  [exact-symbolic]
3. ctu:jets: odd-jet expansion of L_f(P(z)) for a 4-term amplitude:
   g_1 = 8 I_1/pi, g_3 = -24 I_1/pi - 128 I_3/(3 pi); the residual divided by
   P^4 stays O(1).  The P->z conversion is exact-symbolic.   [numerical evidence]
4. dsl:lag-add: d-coordinate Laguerre addition formula.        [exact-symbolic]
"""
import itertools
import mpmath as mp
import sympy as sp

mp.mp.dps = 40


# ---------------------------------------------------------------- 1. B(x)
def K_w(w, alpha, t):
    p = w - 1
    z = 4 * mp.pi * mp.sqrt(alpha * t)
    return (t / alpha) ** (mp.mpf(p) / 2) * mp.besseli(p, z)


def test_B_formula(w, terms, x_val):
    p = w - 1
    L = 2 * mp.pi * x_val / 3
    ex = lambda r: mp.exp(-4 * mp.pi * r * x_val)
    A = sum(c * ex(r) for c, r in terms)
    Ap = sum(c * (-4 * mp.pi * r) * ex(r) for c, r in terms)
    App = sum(c * (16 * mp.pi**2 * r**2) * ex(r) for c, r in terms)
    B_pred = -(6 * p + 3) / (4 * mp.pi) * Ap - (18 * L) / (16 * mp.pi**2) * App \
        - (4 * p**2 - 1) / (8 * L) * A

    def bracket(n):
        a = mp.mpf(n) / 12
        t = mp.mpf(n) * x_val**2 / 3
        V = sum(c * K_w(w, a - r, t) for c, r in terms)
        return V / ((2 * x_val)**p * mp.exp(n * L) / mp.sqrt(2 * mp.pi * n * L))

    n1, n2 = mp.mpf(100000), mp.mpf(200000)
    b1, b2 = n1 * (bracket(n1) - A), n2 * (bracket(n2) - A)
    err = abs(2 * b2 - b1 - B_pred)
    print(f"w={w}, b={mp.nstr(x_val, 5)}: B_pred={mp.nstr(B_pred, 12)}, err={mp.nstr(err, 4)}")
    assert err < mp.mpf('1e-9'), f"B mismatch: {err}"


print("=== 1. ctu:Bx / ctu:V-exp-A by Richardson ===")
test_B_formula(1, [(1, 0), (-2, 1), (1, 2)], mp.mpf('0.35'))
test_B_formula(1, [(1, 0), (-2, mp.mpf('0.5')), (1, 1)], mp.mpf('0.5'))
test_B_formula(2, [(1, 0), (-2, 1), (1, 2), (mp.mpf('0.7'), mp.mpf('1.5')),
                   (-mp.mpf('0.7'), mp.mpf('2.5'))], mp.mpf('0.4'))
test_B_formula(3, [(2, 0), (-2, mp.mpf('0.5')), (3, mp.mpf('1.2')),
                   (-3, mp.mpf('3.2'))], mp.mpf('0.8'))
test_B_formula(2, [(1, 0), (-2, 1), (1, 2), (mp.mpf('0.5'), mp.mpf('0.7'))],
               mp.mpc('0.35', '0.15'))

# ---------------------------------------------------------------- 2. tip secant
print("\n=== 2. tip secant identity and Csub constant ===")
x = sp.Symbol('x', positive=True)
mus = sp.symbols('mu1 mu2 mu3', positive=True)
A_sym = sp.Integer(1)
for m in mus:
    A_sym *= 1 - sp.exp(-4 * sp.pi * m * x)
lhs = 4 * sp.pi * sum(m / (sp.exp(4 * sp.pi * m * x) - 1) for m in mus)
d = sp.simplify(sp.diff(A_sym, x) / A_sym - lhs)
print("A'/A - 4 pi sum mu/(e^{4 pi mu x}-1) =", d)
assert d == 0
# ctu:Csub-wQ: (4*2^{5/6}(3pi)^{1/3}/pi) * A'/A = 16*2^{5/6}(3pi)^{1/3} * sum mu/(e^..-1)
conv = sp.simplify(sp.Rational(4) / sp.pi * 4 * sp.pi)
print("(4/pi)*(4 pi) =", conv)
assert conv == 16
S = sp.Symbol('S')  # S = sum mu/(e^{4 pi mu xi_*}-1), so A'/A = 4 pi S
new = 4 * 2**sp.Rational(5, 6) * (3 * sp.pi)**sp.Rational(1, 3) / sp.pi * (4 * sp.pi * S)
old = 16 * 2**sp.Rational(5, 6) * (3 * sp.pi)**sp.Rational(1, 3) * S
assert sp.simplify(new - old) == 0
print("new Csub(xi_*) term agrees with the old form 16*2^{5/6}(3pi)^{1/3} S.")

# ---------------------------------------------------------------- 3. odd jets
print("\n=== 3. ctu:jets odd-jet expansion, 4-term amplitude ===")
mp.mp.dps = 30
terms = [(mp.mpf(1), mp.mpf(0)), (mp.mpf('0.5'), mp.mpf('0.5')),
         (mp.mpf('0.3'), mp.mpf('1.3')), (mp.mpf('0.2'), mp.mpf(2))]
Af = lambda x: sum(c * mp.exp(-4 * mp.pi * r * x) for c, r in terms)
Apf = lambda x: sum(c * (-4 * mp.pi * r) * mp.exp(-4 * mp.pi * r * x) for c, r in terms)
xs = mp.asinh(1) / mp.pi
xt = lambda t: mp.asinh(mp.sqrt(mp.sqrt(1 + t * t))) / mp.pi
f = lambda t: mp.log(Af(xt(t)) / Af(xs))


def ell(t):
    q = mp.sqrt(1 + t * t)
    return Apf(xt(t)) / Af(xt(t)) / (2 * mp.pi * q**1.5 * mp.sqrt(1 + q))


# sanity: ell = f'/t
t0 = mp.mpf('0.7')
assert abs(mp.diff(f, t0) / t0 - ell(t0)) < mp.mpf('1e-20')
ell0 = ell(mp.mpf(0))
I1 = mp.quad(ell, [0, 1, 10, mp.inf])
ell2 = mp.diff(ell, 0, 2) / 2  # ell(t) - ell(0) = ell2 t^2 + ... (ell even)
I3 = mp.quad(lambda t: ell2 if t < mp.mpf('1e-6') else (ell(t) - ell0) / t**2,
             [0, mp.mpf('1e-6'), 1, 10, mp.inf])
print("I1 =", mp.nstr(I1, 15), " I3 =", mp.nstr(I3, 15), " ell(0) =", mp.nstr(ell0, 15))


def Lf(P):
    return 2 * P / mp.pi * mp.quad(lambda t: f(t) / (t * t + P * P), [0, P, 1, 10, mp.inf])


def series(P):
    return 2 * I1 * P / mp.pi - ell0 * P**2 / 2 - 2 * I3 * P**3 / (3 * mp.pi)


rs = []
for P in [mp.mpf('0.2'), mp.mpf('0.1'), mp.mpf('0.05'), mp.mpf('0.025')]:
    r = (Lf(P) - series(P)) / P**4
    print(f"P={mp.nstr(P, 4)}: residual/P^4 = {mp.nstr(r, 8)}")
    rs.append(r)
# O(1): bounded (and converging) as P -> 0, so the series is correct through P^3
assert max(abs(r) for r in rs) < 1 and abs(rs[-1] - rs[-2]) < abs(rs[1] - rs[0])
# conversion P(z)=4z-12z^3+O(z^5) -> z-coefficients g_1, g_2, g_3 (exact symbolic)
z, i1, i3, l0 = sp.symbols('z I1 I3 l0')
P = 4 * z - 12 * z**3
ser = sp.expand(2 * i1 * P / sp.pi - l0 * P**2 / 2 - 2 * i3 * P**3 / (3 * sp.pi))
c1, c2, c3 = (ser.coeff(z, k) for k in (1, 2, 3))
assert sp.simplify(c1 - 8 * i1 / sp.pi) == 0
assert sp.simplify(c2 + 8 * l0) == 0
assert sp.simplify(c3 - (-24 * i1 / sp.pi - 128 * i3 / (3 * sp.pi))) == 0
print("g_1 = 8 I_1/pi, g_2 = -8 ell(0), g_3 = -24 I_1/pi - 128 I_3/(3 pi): confirmed.")
g1n, g3n = 8 * I1 / mp.pi, -24 * I1 / mp.pi - 128 * I3 / (3 * mp.pi)
print("numerical g_1, g_3 =", mp.nstr(g1n, 12), mp.nstr(g3n, 12))

# ---------------------------------------------------------------- 4. Laguerre
print("\n=== 4. dsl:lag-add, d = 2 and 3 ===")
xx = sp.symbols('x1 x2 x3')
for ws in [(sp.Rational(1, 2), sp.Rational(1, 2)),
           (sp.Rational(1, 2), sp.Rational(3, 2), sp.Rational(1, 2)),
           (1, 2, sp.Rational(5, 2))]:
    dd = len(ws)
    w = sum(ws)
    for k in range(5):
        lhs = sp.assoc_laguerre(k, w - 1, sum(xx[:dd]))
        rhs = 0

        for ks in itertools.product(range(k + 1), repeat=dd):
            if sum(ks) == k:
                term = 1
                for i in range(dd):
                    term *= sp.assoc_laguerre(ks[i], ws[i] - 1, xx[i])
                rhs += term
        assert sp.expand(lhs - rhs) == 0, (ws, k)
    print(f"d={dd}, weights {ws}: exact for k=0..4")

print("\nALL CHECKS PASSED.")
