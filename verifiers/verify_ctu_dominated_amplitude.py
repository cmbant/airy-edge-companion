"""ctu.3: coefficient identities and numerical uniform-shift regressions."""
import numpy as np
import sympy as sp
from scipy.special import ive

u, p = sp.symbols('u p', real=True)
assert sp.expand(sp.series(sp.sqrt(1-u), u, 0, 3).removeO() - (1-u/2-u**2/8)) == 0
assert sp.simplify(sp.diff((1-u)**(-(2*p+1)/4), u).subs(u, 0)*12 - (6*p+3)) == 0
print('Exact Taylor coefficients: PASS')

# Scale out the leading exponential and prefactor; use the cancellation-free
# identity for the quadratic exponent remainder, including shifts r=1/x.
for w in (1, 2, 3):
    order = w-1
    for n in (200, 800, 3200):
        for x in (.15, .28, 1., 4., 32., 256.):
            for r in (0., .01, .1, 1., 3., 1/x):
                u = 12*r/n
                if u > .5:
                    continue
                v = np.sqrt(1-u)
                L = 2*np.pi*x/3
                Z = n*L*v
                s = n*L*u*u/(2*(1+v)**2)
                exact = (1-u)**(-(2*order+1)/4)*ive(order,Z)*np.sqrt(2*np.pi*Z)*np.exp(-4*np.pi*r*x-s)
                approx = np.exp(-4*np.pi*r*x)*(1+((6*order+3)*r-18*r*r*L-(4*order*order-1)/(8*L))/n)
                assert abs(exact-approx)*n*n*x*x < 1
print('Scaled Cardy residual on the sampled shifts and rays: numerical regression PASS')
