#!/usr/bin/env python3
"""Exact algebra and scalar margins for the direct moving-tip comparison in L.4(b).

The inequalities are uniform in 0 < Delta <= 0.072. No interval optimisation
or floating-point arithmetic is used. The K.4 certificate inputs are unchanged.
"""
from fractions import Fraction as F
import sympy as sp


def main():
    u, d = sp.symbols("u d", positive=True)
    y = u**2 + sp.Rational(1, 4) + d
    R = sp.sqrt(y**2 - d)
    v2 = sp.Rational(1, 4) - d / (2 * (y + R))
    assert sp.expand(R**2 - (u**2 + sp.Rational(1, 4) - d)**2 - 4*d*u**2) == 0
    assert sp.simplify((1 - 4*v2)*(y+R) - 2*d) == 0
    assert sp.simplify(sp.diff(y+R, u)/(y+R) - 2*u/R) == 0
    assert sp.simplify(sp.diff(R, u)/R - 2*u/(y-d/y)) == 0
    assert sp.expand(R**2 - (y-2*d)**2 - 4*d*u**2) == 0
    # The angle derivative of arg sqrt((u+i/2)^2+d).
    logarithmic_derivative = (u+sp.I/2)/((u+sp.I/2)**2+d)
    assert sp.simplify(sp.im(logarithmic_derivative)+(y-2*d)/(2*R**2)) == 0
    # |d_theta q| = rho |q|: the complex angular derivative of cos(theta)e^{-i theta}.
    theta = sp.symbols("theta", real=True)
    h = sp.cos(theta)*sp.exp(-sp.I*theta)
    assert sp.simplify(sp.expand_complex(sp.diff(h, theta)*sp.conjugate(sp.diff(h, theta)))) == 1
    print("PASS: seven exact penalty and angular derivative identities")

    D = F("0.072")
    vlo = F("0.42")
    assert vlo**2 < F(1,4)-D
    assert 1/(F(1,4)-D) < 3**2
    assert (F(1,4)+D)/(F(1,4)-D)**2 < 4**2
    assert (1+1/(2*vlo))/(4*(F(1,2)-2*D)) < F(4,3)**2
    assert F("0.0038") < F("0.062")**2
    loss2 = F(70,8)*(4*F("0.0038")+F(4,3)*F("0.062"))
    loss3 = F("0.38")*(4*F("0.925")+F(4,3)*F("9.25"))/8
    assert loss2 < F("0.86") < F("0.9")
    assert loss3 < F("0.77") < F("0.9")
    # The small-spin lower derivative uses coth(pi*b_t) >= sqrt(2), b_t < 0.3.
    assert (F(3,2)/F("0.3"))**2 * 2 > 7**2
    print(f"PASS: direct comparison losses <= {loss2}, {loss3}, both below 9/10")
    print("ALL TIP COMPARISON CHECKS PASSED")


if __name__ == "__main__":
    main()
