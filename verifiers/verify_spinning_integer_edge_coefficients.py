#!/usr/bin/env python3
"""Independent exact scalar bounds for K.4(1) edge coefficients.

Certifies pole separation, Wiener bounds and the c>=2 branch on the
finite edge; the edge saddle optimisation remains a separate obligation.
Uses 100 finite u cells and 40 rescaled h=1/u tail cells. The final
ultra-tail polynomial bound uses two rescaled intervals.
See a research note for the analytic derivation. No Arb.
"""
from verify_spinning_integer_finite_slit import I, Z, Q, PI, G1, check
from verify_spinning_integer_slit_tail import ef_iv, L
from verify_spinning_integer_k4_exact_checks import PI_LO, PI_HI, exp_iv, log_iv, _certify_pi

D = Q('.00005')
EPS = Q('1e-6')


def polynomials(tau,B):
    return (7+41*tau+(1-B)*(356-333*tau-106*tau**2),
            -13-7*tau+(1-B)*(-1544+1498*tau-535*tau**2))


def finite_cell(u):
    _,ch = (PI*u).sinh_cosh()
    sec = 1/ch.sq()
    sha,cha = (PI*I(u.lo)).sinh_cosh()
    shb,chb = (PI*I(u.hi)).sinh_cosh()
    th = I((sha/cha).lo,(shb/chb).hi)  # tanh monotone
    s = th/(1+sec).sqrt()
    tau = Z(sec,-th*(1+sec).sqrt())
    B = (1-tau**2)*Q(1,2)
    rs = 2*ch.asinh()/(u.sq()+Q('.25'))
    F = Z(rs/2,u*rs)
    qs = (-F).exp()
    z = 1-qs
    sz = z.sqrt_right()
    ea = z*(z*Q('.01')+sz*Q('.15')*Z(s)/(Z(0,-1)+sz*Z(s)*Q('.03')))+(1-B)*Q('.02')
    check(ea.re.lo>Q('.0019'),'finite edge pole')
    wabs = (-ea.re).exp()
    a = wabs*(-F.re).exp()
    check(wabs.hi<1 and a.hi<1,'pole denominators')
    A = B**6*13*z*(1+sz*tau*Q('.25'))
    g1 = (Z(u,Q('.5'))*Z(G1*th)-2)*F.exp()
    p2,p3 = polynomials(tau,B)
    g2,g3 = B**3*z**2*p2,B**3*z**2*p3
    W = (g1.abs().hi+A.abs().hi*(wabs.hi/(1-wabs.hi)+wabs.hi/(1-a.hi)**2)
         +3*g2.abs().hi+4*g3.abs().hi)
    check(W<8400 and D*(2*W+rs.hi)<Q('.84'),'finite edge Wiener/c>=2')


def tail_cell(h):
    t = h.sqrt()
    err = I(-EPS,EPS)
    s,tau,B = I(1-EPS,1),Z(err,-1+err),Z(1+err,err)
    # F_*-2*pi*i=h*P+i*h²*QF, with the chart errors in the note.
    P = (PI+err)/(1+h.sq()/4)
    QF = (-PI/2+err)/(1+h.sq()/4)
    r = (-h*P).exp()
    theta = h.sq()*QF
    zr = L(h,P)+I(0,(h*h*h*QF.sq()/2).hi)
    zi1 = r*QF*I(1-theta.sq().hi/6,1)  # Im(z/h)/h, by sinc
    Z0 = Z(zr,h*zi1)
    sz = Z0.sqrt_right()
    den = 1+Z(0,Q('.03'))*sz*Z(s*t)
    # Im(Z0*sqrt(Z0))/t = t*zi1*(Re sqrt(Z0)+Re Z0/(2 Re sqrt(Z0))).
    zszim_t = t*zi1*(sz.re+Z0.re/(2*sz.re))
    E = ((Z0**2).re*Q('.01')+Q('.15')*(-s*zszim_t
         +(Z0**2/den).re*Q('.03')*s.sq())+err*Q('.02'))
    check(E.lo>Q('.14'),'tail edge pole')
    Ls = L(h,P+h*E)
    A = B**6*13*Z0*(1+sz*tau*Z(t)*Q('.25'))
    As = A.abs().hi
    gt = Z(G1*I(1-EPS,1)-2*h,G1*h/2*I(1-EPS,1))
    G = gt.abs().hi/r.lo
    p2,p3 = polynomials(tau,B)
    d0 = E*ef_iv(h.sq()*E)
    pnorm = (B**3*Z0**2).abs().hi
    # h*W4: both pole denominators have a factor h² after scaling.
    W = G+As*(1/d0.lo+1/Ls.lo**2)+h.hi**3*pnorm*(3*p2.abs().hi+4*p3.abs().hi)
    check(W<310,'tail edge Wiener')
    return Z0,pnorm,p2,p3


def edge_coefficient_bounds():
    _certify_pi()
    check(log_iv(Q(1728))[0]/8>Q('.93'),'gamma')
    e4 = 1/exp_iv(8*PI_LO)[0]
    check(8*PI_LO>4 and 10*e4*4**4<EPS and e4<Q('.001'),'tail chart errors')
    for j in range(100):
        finite_cell(I(Q(4*j,100),Q(4*(j+1),100)))
    for j in range(40):
        tail_cell(I(Q(j,160),Q(j+1,160)))
    # Ultra-tail polynomial part: exact divided difference, with
    # |q*|<=1 and |q*-1|=|z|<=3.2*h. No 16x256 angular sweep.
    for j in range(2):
        h = I(Q(j,200),Q(j+1,200))
        Z0,pnorm,p2,p3 = tail_cell(h)
        check(Z0.abs().hi<Q('3.2'),'ultra-tail z')
        ps = (p2+2*p3).abs().hi+(1+Q('6.4')*h.hi)*p3.abs().hi
        pb_quad = h.hi**2*pnorm*ps
        check(pb_quad<Q('.051') and 4*pb_quad<Q('.204'),'ultra-tail polynomial bounds')
    return Q('.0019'),Q('.14'),Q(8400),Q(310),Q('.051'),Q('.204')


def main():
    edge_coefficient_bounds()
    print('PASS edge coefficients: 100 finite + 40 rescaled cells')
    print('  u<=4: Re e_a > .0019, W4 < 8400, Delta*(2*W4+r*) < .84')
    print('  u>=4: Re e_a > .14/u^2, W4 < 310*u')
    print('  u>=100: polynomial divided difference < .051, difference < .204')
    print('ALL PASS (exact rational; edge saddle optimisation not checked)')


if __name__ == '__main__':
    main()
