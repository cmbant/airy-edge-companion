#!/usr/bin/env python3
"""Unregularised M4_pf: weighted edge transfer and raw far tail.
Exact rational coefficient bounds, no optimisation. The finite saddle
excess is a separate obligation.
"""
from verify_spinning_integer_pf_slit_secants import PF,D,poly,full_coeff,ef
from verify_spinning_integer_finite_slit import I,Z,Q,PI,XI,G1,check
from verify_spinning_integer_k4_exact_checks import PI_LO,PI_HI,_certify_pi,round_iv,log_iv


def s_of_u(u):
    sh,ch=(PI*u).sinh_cosh()
    return sh/(1+ch.sq()).sqrt()


def r_of_u(u):
    _,ch=(PI*u).sinh_cosh()
    return 2*ch.asinh()/(u.sq()+Q('.25'))


def edge(a,b):
    u=I(a,b);sha,cha=(PI*I(a)).sinh_cosh();shb,chb=(PI*I(b)).sinh_cosh()
    th=I((sha/cha).lo,(shb/chb).hi);sec=1/I(cha.lo,chb.hi).sq()
    s=th/(1+sec).sqrt();_,ch=(PI*u).sinh_cosh();aa=ch.asinh()
    # r is decreasing (K.3); u*r is increasing on this interval.
    check(((Q('.25')-u.sq())*aa+u*(u.sq()+Q('.25'))*PI*s).lo>0,'u*r monotonicity')
    ra,rb=r_of_u(I(a)),r_of_u(I(b))
    F=Z(I(rb.lo,ra.hi)/2,I((a*ra).lo,(b*rb).hi));q=(-F).exp();z=1-q
    tau=Z(sec,-th*(1+sec).sqrt());B=(1-tau**2)*Q(1,2)
    T=Z(u,Q('.5'))*Z(G1*th)-2
    gs=[B**3*z**2*poly(tau,row) for row in PF]
    C=[g*q**j for j,g in enumerate(gs,2)]
    h=T-sum(((j-1)*g for j,g in enumerate(C,2)),Z(0))
    return full_coeff(q,T,gs),h,ra,th


def tail(h):
    eps=Q('.0006');err=I(-eps,eps);h2=h.sq();h3=h2*h;h4=h2.sq()
    # F-2*pi*i=h*P+i*h^2*QF; asinh(cosh(pi*u))=pi*u+a,
    # 0<=a<=2e, e=exp(-2*pi*u), 10e<=eps*h^4.
    P=(PI+err*h4*h)/(1+h2/4);QF=(-PI/2+2*err*h3)/(1+h2/4)
    r=(-h*P).exp();theta=h2*QF;t=h*P
    zr=P*I(ef(t.hi)[0],ef(t.lo)[1])+I(0,(h3*QF.sq()/2).hi)
    zi=h*r*QF*I(1-theta.sq().hi/6,1);z=Z(zr,zi)
    tau=Z(err*h4,-1+err*h4);B=Z(1+err*h4,err*h4)
    q=Z(r)*Z(0,-theta).exp();T=Z(G1*(1+I(-eps,0)*h4)-2*h,G1*h/2*(1+I(-eps,0)*h4))
    gs=[B**3*z**2*poly(tau,row)*Z(h3) for row in PF]
    W=sum(g.abs().hi for g in full_coeff(q,T,gs))
    check(W<70,'edge tail scaled Wiener')


def tail_moment(cut):
    # (2/pi)*s'(u) <=16*exp(-2*pi*u).
    return 16*((-2*PI*cut).exp()).hi*(cut/(2*PI_LO)+1/(4*PI_LO**2))


def weighted_bounds():
    _certify_pi()
    check(10*((-4*PI).exp()).hi*16<Q('.0006'),'edge chart errors')
    for j in range(100):tail(I(Q(j,200),Q(j+1,200)))
    cut=Q('2.5');total=Q(0);n=500
    for j in range(n):
        a,b=cut*j/n,cut*(j+1)/n
        gs,h,ra,th=edge(a,b);W=sum(g.abs().hi for g in gs)
        check(D*(W-h.re.lo+ra.hi)<Q('.90'),'finite c>=2 margin')
        w=(I(2)/PI*(s_of_u(I(b))-s_of_u(I(a)))).hi
        t=total+w*th.hi*W;total=round_iv(t,t)[1]
    total+=70*tail_moment(cut)
    check(total<70,'weighted Wiener integral')
    # Part L(4)(b)(iii), with integral of W replacing its supremum.
    coeff=Q(70)*(Q('2.9')*D+Q('1.02')*I(D).sqrt().hi)/8
    check(coeff<Q('.65'),'weighted kappa derivative coefficient')
    # r_*(u)<=2u on u>=2.5: asinh(cosh(pi*u))<=pi*u+2e.
    check(2*(PI_HI+2*((-2*PI*cut).exp()).hi/cut)<2*(cut**2+Q('.25')),'tail r bound')
    tail_cost=142*tail_moment(cut)
    check(tail_cost<Q('.00015'),'raw edge tail')
    check(log_iv(Q(1728))[0]/8>Q('.93'),'gamma')
    print('PASS M4_pf unregularised edge: W(u)<70*u for u>=2')
    print('  weighted Wiener integral <70, kappa derivative coefficient <.65')
    print('  finite c>=2 margin <.90 for u<=2.5; raw edge tail <.00015*Delta')
    return Q(70),Q('.00015')

if __name__=='__main__':weighted_bounds()
