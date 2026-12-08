#!/usr/bin/env python3
"""Exact K.4(1) infinite slit tail, via the finite-slit coercivity lemma.

Rescale by h=1/x, t=sqrt(h). Forty fixed coefficient cells, including
h=0 by continuous extension. No angular or radial search, no Arb.
See the rescaled slit-tail proof in spinning_integer_exact_slope.tex.
"""
from math import factorial
from verify_spinning_integer_finite_slit import I, Z, Q, PI, G1, check
from verify_spinning_integer_k4_exact_checks import PI_LO, PI_HI, exp_iv, _certify_pi

EPS = Q('1e-8')
D = Q('.00005')
ALPHA = Q('.1')
XLO, XHI = Q('.99999'), Q('1.000001')


def ef(q):
    """Enclose (1-exp(-q))/q, continuously extended at zero."""
    check(0 <= q <= 1, 'exponential quotient domain')
    lo = sum((-1)**k*q**k/factorial(k+1) for k in range(20))
    return lo, lo+q**20/factorial(21)


def ef_iv(i):
    # Integral of exp(-q*s) on [0,1] is decreasing in q.
    return I(ef(i.hi)[0], ef(i.lo)[1])


def L(h, P):
    return P*ef_iv(h*P)


def slit_tail_bounds():
    """Return upper integrated tail cost and lower Re(e_a)*x^2."""
    _certify_pi()
    e6 = 1/exp_iv(12*PI_LO)[0]
    # x^4 exp(-2*pi*x) decreases for x>=6. See the TeX for the
    # elementary estimates on v,tau,B,Fmod and coth(pi*x).
    check(12*PI_LO > 4 and 10*e6*6**4 < EPS and e6 < Q('.001'), 'chart errors')
    # x_A' in [-1,0], X/x in [XLO,XHI], |a_rate| <= 4*h^2.
    amin = Q(1)-12*D
    check((2*PI_LO)**2*(amin+(1-EPS)**2)*(1+amin)>144, 'x_A derivative')
    check(XLO < 1-D/6 and XHI**2 > 1+D/36, 'X/x bounds')
    check(PI_HI*(1+Q(1,12))/XLO**2 < 4, 'radial shift')

    n = 40
    for j in range(n):
        h = I(Q(j,6*n), Q(j+1,6*n))
        t = h.sqrt()
        err = I(-EPS,EPS)
        v, tau, B = I(1-EPS,1), Z(err,-1+err), Z(1+err,err)
        # Z0=z/h, including h=0. The true chart errors are <= EPS*h^4.
        Z0 = Z(L(h,PI)+err,err)
        sz = Z0.sqrt_right()
        check(Z0.re.lo>2 and Z0.re.hi<4 and sz.re.lo>Q('1.5') and sz.re.hi<2,
              'phase and imaginary quotient bounds')
        # E=Re(e_a)/h², J=Im(e_a+Fmod)/h^(3/2).
        # Use 1/(-iv+.03*t*sqrt(Z0)) = i/v + .03*t*sqrt(Z0)/(v²*den).
        # |Im(Z0*sqrt(Z0))|/t <= 5*EPS by the preceding bounds.
        den = 1+Z(0,Q('.03'))*sz*Z(t/v)
        E = ((Z0**2).re*Q('.01')+Q('.15')*(I(-5*EPS,5*EPS)/v
             +(Z0**2/den).re*Q('.03')/v.sq())+err*Q('.02'))
        J = (Z0*(Z0*Z(t)*Q('.01')+sz*Q('.15')/(Z(0,-v)+sz*Z(t)*Q('.03')))).im+err*Q('.02')+err
        check(E.lo > Q('.08'), 'tail pole positivity')
        P = PI+h*E
        r = (-h*P).exp()  # |omega|
        Ls = L(h,P)      # (1-|omega|)/h
        factor = 1+sz*tau*Z(t)*Q('.25')
        Ah = B**6*13*Z0*factor
        As = Ah.abs().hi  # |A4|/h
        # |arg A4|/t <= 20*EPS+.25*|sqrt(Z0)|/Re(factor), using |tau|=1.
        check(factor.re.lo>0, 'A phase')
        phaseA = 20*EPS+sz.abs().hi*Q('.25')/factor.re.lo
        Jabs = max(abs(J.lo),abs(J.hi))
        phase = phaseA+h.hi*Jabs+2*r.hi*Jabs/Ls.lo
        # h*|C4| and h times the pole loss, using 1-cos(theta)<=theta²/2.
        C4s = As*r.hi**2/Ls.lo**2
        loss = C4s*(1/(1+r.lo)+r.hi*phase**2/(2*(1+r.lo)*Ls.lo))
        q = (-PI*h).exp()
        omB = 1-B
        p2 = 7+41*tau+omB*(356-333*tau-106*tau**2)
        p3 = -13-7*tau+omB*(-1544+1498*tau-535*tau**2)
        qz = Z(q+err,err)
        C2 = B**3*Z0**2*p2*qz**2  # C2/h²
        C3 = B**3*Z0**2*p3*qz**3  # C3/h²
        poly = (C2+2*C3).abs().hi+C3.abs().hi
        Tlo = G1.lo-2*h.hi
        Thi = G1.hi*(1+EPS)-2*h.lo
        k = 2*(Tlo-2*(h.hi**3*poly+loss))  # lower bound on h*k_original
        check(k>Q('.31'), 'angular coercivity')

        # Global modulus bound W(1), multiplied by h. Use the pole
        # difference form with 1-|w|=h²*E*ef(h²*E).
        R0 = 1/q.lo
        d0 = E*ef_iv(h.sq()*E)
        c2,c3 = C2.abs().hi,C3.abs().hi
        W = (Thi*(R0+1)+h.hi**3*(R0+1)**2*(c2+c3*(R0+2))
             +As*(1/d0.lo+h.hi*r.hi/Ls.lo+r.hi*(R0+1)/Ls.lo**2))
        check(W<403 and W<2*PI_LO*ALPHA**2/(D*(XHI+ALPHA)), 'global radial cutoff')
        # Remaining displacement <= ALPHA*x. M is h² times a bound
        # on the logarithmic second derivative. J2 is h³ times the
        # quadratic coefficient after completing the angular square.
        rho = (-PI*h/(XHI+ALPHA)).exp()
        Lr = L(h,PI/(XHI+ALPHA))
        R = (PI*h*(1-1/(XHI+ALPHA))).exp().hi
        M = (h.hi*Thi*R+As*rho.hi*((1+rho.hi)/Lr.lo**3+h.hi/Ls.lo**2)
             +h.hi**4*(c2*(4*R*R+2*R)+c3*(9*R**3+3*R)))
        J2 = h.hi*M/2+PI_HI**2*M*M/(4*k)
        br = PI_HI/XLO**2
        ce = 2*PI_LO/(XHI+ALPHA)-D*J2*br**2
        check(J2<102 and ce>Q('5.66'), 'radial coercivity')
        # The cost after the radial square is <= cost*h.
        cost = 4*Thi+16*J2*D+br**2*(Thi+8*J2*D)**2/(4*ce)
        check(cost<32, 'slit tail cost density')

    # Integrate 32*h <= 32/6 with exact Poisson weight dv/v².
    # 1/v(6)-1 <= 4*csch(pi*6)^2 <= 20*e6.
    tail = 2/PI_LO*Q(32,6)*20*e6
    check(tail < Q('3e-15'), 'integrated slit tail')
    return Q('3e-15'), Q('.08')


def main():
    slit_tail_bounds()
    print('PASS K.4 infinite slit: 40 h=1/x cells; no angular/radial/Delta cells')
    print('  Re e_a > 0.08/x^2, k > 0.31*x, cost density < 32/x')
    print('  integrated D_s tail < 3e-15')
    print('ALL PASS (exact rational)')


if __name__ == '__main__':
    main()
