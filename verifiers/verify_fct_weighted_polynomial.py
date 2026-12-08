import sympy as sp
cc = sp.Symbol('cc', positive=True); tau=sp.Symbol('tau',real=True)
m_ser15 = sp.series(sp.log((sp.pi * tau / 2) / sp.tanh(sp.pi * tau / 2)), tau, 0, 15).removeO()
int_m15 = sp.integrate(m_ser15, tau)
Bc_ser = sp.series(1 / (12 * cc * (1 - sp.I * tau)) - 1 / (12 * cc), tau, 0, 5).removeO()
arg_E0 = Bc_ser - sp.I * cc * int_m15
pref_E0 = sp.series((1 - sp.I * tau) ** (-sp.Rational(1, 2)), tau, 0, 16).removeO()
def trunc_tau(expr, deg):
    p = sp.Poly(sp.expand(expr), tau)
    return sum(c_k * tau**k for (k,), c_k in p.terms() if k <= deg)
exp_arg = sp.Integer(1);term_n=sp.Integer(1)
for n in range(1,6):
    term_n = trunc_tau(term_n * arg_E0 / n, 15)
    exp_arg = sp.expand(exp_arg + term_n)
E0_trunc = sp.expand(trunc_tau(pref_E0 * exp_arg, 15) - 1)
hh, vv = sp.symbols('hh vv', real=True)
scaled_E0 = sp.expand(E0_trunc.subs({cc: hh**-2, tau: hh*vv}, simultaneous=True))
P9_scaled = sum(term for term in sp.Add.make_args(scaled_E0) if term.as_powers_dict().get(hh, 0) <= 3)
# Read the displayed weights p_1, p_2, p_3 directly from the TeX (Lemma uct:bump-weighted),
# so the check follows the printed formula rather than a transcription.
import re, pathlib
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor
tex = (pathlib.Path(__file__).resolve().parents[1] / 'paper' / 'constant_terms_upper.tex').read_text()
v_sym = sp.Symbol('v', real=True)
def tex_to_expr(t):
    t = t.replace('\\left', '').replace('\\right', '').replace('\\pi', 'pi').replace('\\\\', '')
    t = t.replace('&=', '').strip().rstrip(',.').strip()
    tr = standard_transformations + (implicit_multiplication_application, convert_xor)
    return parse_expr(t, local_dict={'i': sp.I, 'pi': sp.pi, 'v': v_sym}, transformations=tr)
p_tex = {}
for n in (1, 2, 3):
    m = re.search(r'p_%d\(v\)(&=.*?)(?=\\\\|\\end\{align)' % n, tex, re.S)
    assert m, f'p_{n} not found in constant_terms_upper.tex'
    p_tex[n] = tex_to_expr(m.group(1).replace('\n', ' '))
P9_displayed = sum(hh**n * p_tex[n].subs(v_sym, vv) for n in (1, 2, 3))
assert sp.expand(P9_scaled-P9_displayed)==0
print('PASS: weighted P9 derived from E_0 equals p_1, p_2, p_3 as printed in constant_terms_upper.tex')
print('      p_3(v) =', sp.factor_terms(p_tex[3]))

# Coefficient-residue formula for the cubic Morse normal form.
x = sp.Symbol('x')
for m, expected in enumerate([sp.Rational(5, 6), sp.Rational(205, 72),
                              sp.Rational(22715, 1296)], 1):
    profile = (1+x)**(-sp.Rational(1, 2)) * (1+x/3)**(-sp.Rational(2*m+1, 2))
    coefficient = sp.series(profile, x, 0, 2*m+1).removeO().coeff(x, 2*m)
    assert coefficient * sp.factorial2(2*m-1) == expected
print('PASS: cubic Morse coefficients 5/6, 205/72, 22715/1296')

# The scalar cubic equation after factoring the double divided difference.
d, b, R = sp.symbols('d b R')
Q = lambda w: d*d*b*b*w-w**3/3
rhs = x*(x*x-b*b)**2*(-d*d*R-d*x*x*R**2-sp.Rational(1, 3)*x*x*(x*x-b*b)*R**3)
assert sp.expand(Q(d*x+x*(x*x-b*b)*R)-Q(d*x)-rhs) == 0
print('PASS: scalar compensated-chart cubic identity')

# Exact power bookkeeping for the local inversion and both margin symbols.
from fractions import Fraction as F
for n in range(1, 4):
    for k in range(1, 3*n+1):
        if (k-n) % 2:
            continue
        j = (k-n)//2
        assert (k <= 2 and j <= 0) or (k >= 3 and j-F(k-1, 2) <= 0)
print('PASS: weighted local inversion exponents')
for alpha, mass_power in [(F(7, 2), F(2)), (F(3, 2), F(1))]:
    power = 2+mass_power+F(1, 2)-max(F(0), (alpha-1)/2)
    assert power == F(13, 4)
print('PASS: both margin global remainder exponents')
# Check representative symbol orders, including the logarithmic boundary
# alpha=3, at the two cutoff scales. The proof handles arbitrary alpha.
for alpha in [F(-1, 2), F(1, 2), F(3, 2), F(5, 2), F(7, 2), F(10), F(3)]:
    for delta_power in [F(2, 5), F(1, 2)]:
        got = F(9, 2)-max(0, delta_power*(alpha-3))
        needed = min(F(2), F(4)+delta_power*(3-alpha))
        assert got >= needed
print('PASS: compact/tail far-error exponent comparisons')

# Lower Taylor order suffices for the actual bump symbols, at both scales.
for alpha in [F(-1,2), F(1,2), F(3,2), F(3), F(7,2), F(4), F(9,2), F(10)]:
    for p in [F(2,5), F(1,2)]:
        N = 4 if alpha <= 4 else 7
        got = F(N+1,2)-max(0,p*(alpha-3))
        needed = min(F(2),F(4)+p*(3-alpha))
        assert got >= needed
print('PASS: degree-nine far compact estimate and order-seven general extension')

# Exact derivative and admissible additional contour moments of the cutoff.
z,a = sp.symbols('z a', real=True)
phi_num = sum(sp.binomial(15,k)*z**k*a**(15-k) for k in range(8,16))
assert sp.expand((z+a)*sp.diff(phi_num,z)-15*phi_num-8*sp.binomial(15,7)*a**8*z**7)==0
compl = sp.expand((z+a)**15-phi_num)
assert sp.degree(sp.cancel(phi_num/z**8),z)==7
assert sp.degree(z**6*compl,z)==13
print('PASS: binomial derivative and additional contour moments')
