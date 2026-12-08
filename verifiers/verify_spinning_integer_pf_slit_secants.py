#!/usr/bin/env python3
"""K.4(2): unregularised M4_pf whole slit by logarithmic secants.
Exact rational scalar comparisons; no Delta, angle or radial search.
The conclusion concerns the unregularised symbol only.
"""
from math import factorial
from verify_spinning_integer_finite_slit import I,Z,Q,PI,XI,G1,check
from verify_spinning_integer_k4_exact_checks import PI_LO,PI_HI,_certify_pi,round_iv

D=Q('.0038')
PF=(("-62.262","51.772","-83.156"),
    ("-163.271","33.238","-138.469"),
    ("-19.14","-12.988","12.754"))

def poly(tau,row):
    return Q(row[0])+tau*Q(row[1])+tau**2*Q(row[2])

def near(v):
    v2=v.sq();x=((1+v2)/(1-v2)).sqrt().asinh()/PI
    F=Z(PI/x,2*(I(2).sqrt()*v/(1-v2).sqrt()).asinh()/x)
    q=(-F).exp();z=1-q
    tau=Z(-1,-v)/Z(1,-v);Bv=Z(0,-2)/Z(1,-v)**2
    if v.lo<Q('.1'):
        y=I(0,v2.hi);xx=((1+y)/(1-y)).sqrt().asinh()/PI
        sh,ch=(PI*xx).sinh_cosh()
        T=G1*(ch/sh-PI*xx/sh.sq())/(PI*(1-y)*(2*(1+y)).sqrt())
    else:
        sh,ch=(PI*x).sinh_cosh();T=(G1*x*ch/sh-2)/v2
    gs=[Bv**3*Z(v)*z**2*poly(tau,row) for row in PF]
    return x,q,T,gs,v2

def middle(x):
    e=(-2*PI*x).exp();c=4*e/(1-e).sq();v=((1-c)/(1+c)).sqrt()
    tau=Z(-c,-(1-c.sq()).sqrt());B=(1-tau**2)*Q(1,2)
    F=Z(PI/x,2*((1-e+(1-6*e+e.sq()).sqrt())/2).log()/x)
    q=(-F).exp();z=1-q;T=G1*x*(1+e)/(1-e)-2
    gs=[B**3*z**2*poly(tau,row) for row in PF]
    return q,T,gs,v

def full_coeff(q,T,gs):
    g1=Z.coerce(T)/q
    for j,g in enumerate(gs,2):g1-=j*q**(j-1)*g
    return [g1]+gs

def angular(T,C):
    a,b,c=C
    return 2*(T.lo-2*((a+2*b+3*c).abs().hi+(b+2*c).abs().hi+c.abs().hi))

def finite_cell(x,q,T,gs,v2,mu):
    C=[g*q**j for j,g in enumerate(gs,2)]
    check(angular(T,C)>0,'calibrated angular circle')
    A=I(1-12*D,1);J=-I(Q('7.78'),12)/(2*PI*((A+v2)*(1+A)).sqrt())
    xa=x+I(0,D)*J;X=(xa.sq()+I(0,D)).sqrt()
    ap=max(Q(0),((1+2*xa*J)/(X+x)).hi);Xlo=xa.lo
    check(Xlo>0,'positive physical radius')
    W=[g.abs().hi for g in full_coeff(q,T,gs)]
    h=(Z(T)-sum(((j-1)*g for j,g in enumerate(C,2)),Z(0))).re.lo
    a,b,c=[g.abs().hi for g in C]
    def sec(y):
        # C_y = (x+y)/y times upper bound on M(r_y)-Re(h), normalized.
        if y is None:rho=I(1);R=(PI/x).exp();fac=I(1)
        else:rho=(-PI/(x+y)).exp();R=(PI*y/(x*(x+y))).exp();fac=(x+y)/y
        M=a+b*(R+2)+c*(R.sq()+2*R+3)
        Wdisk=sum((g*power(rho,j) for j,g in enumerate(W,1)),I(0)).hi-h
        if 2*M.hi<T.lo:
            Wdisk=min(Wdisk,(T*(R-1)+M*(R-1).sq()).hi)
        return fac.hi*max(Q(0),Wdisk)
    # A fixed finite list of secants; work backwards to exclude all
    # bands beyond the first usable knot. There is no adaptive covering.
    knots=[Q(t) for t in ('.005','.01','.02','.04','.08','.16','.32','.64','1.28','2.56','5.12','10.24','20.48')]
    Ctop=sec(None);idx=len(knots)
    for j in reversed(range(len(knots))):
        y=knots[j];a0=ap*D
        if y>a0 and D*mu*Ctop*y<2*PI_LO*(y-a0)**2:
            Ctop=sec(y);idx=j
        else:break
    check(idx<=1,'short local secant')
    return (Ctop*ap+mu*Ctop**2/(8*PI_LO))/Xlo

def power(x,n):
    a=I(1)
    for _ in range(n):a=a*x
    return a

def ef(q):
    check(0<=q<=2,'exponential quotient domain')
    a=sum((-1)**k*q**k/factorial(k+1) for k in range(24))
    return a,a+q**24/factorial(25)

def tail_cell(h):
    eps=Q('.0006');err=I(-eps,eps);h2=h.sq();h3=h2*h;h4=h2.sq()
    # F-2*pi*i = pi*h+i*h^2*QF. |QF|<=eps*h^3.
    QF=err*h3;theta=h2*QF;r=(-PI*h).exp()
    s=PI*h
    zr=PI*I(ef(s.hi)[0],ef(s.lo)[1])+I(0,(h3*QF.sq()/2).hi)
    zi=h*r*QF*I(1-theta.sq().hi/6,1);z=Z(zr,zi)
    tau=Z(err*h4,-1+err*h4);B=Z(1+err*h4,err*h4)
    q=Z(r)*Z(0,-theta).exp();T=G1*(1+I(0,eps)*h4)-2*h
    gs=[B**3*z**2*poly(tau,row)*Z(h3) for row in PF]
    C=[g*q**j for j,g in enumerate(gs,2)]
    check(angular(T,C)>0,'tail angular circle')
    W=sum(g.abs().hi for g in full_coeff(q,T,gs))
    check(W<65,'tail scaled Wiener')

def pf_slit_bounds():
    _certify_pi()
    bt=(XI.sq()-I(0,3*D/4)).sqrt()
    sh,ch=(PI*bt).sinh_cosh();rate=PI*sh*ch/(4*bt)
    # rate is increasing in b, so check endpoints separately.
    b=I(bt.lo);sh,ch=(PI*b).sinh_cosh();lo=(PI*sh*ch/(4*b)).lo
    b=I(bt.hi);sh,ch=(PI*b).sinh_cosh();hi=(PI*sh*ch/(4*b)).hi
    check(lo>Q('3.89') and hi<4,'A derivative')
    check(Q(12)/(2*PI*((I(1-12*D))*(2-12*D)).sqrt()).hi<2,'physical x shift')
    tot=Q(0)
    for j in range(100):
        a,b=Q('.86')*j/100,Q('.86')*(j+1)/100
        x,q,T,gs,v2=near(I(a,b));cost=finite_cell(x,q,T,gs,v2,b*b)
        t=tot+2/PI_LO*(b-a)*cost;tot=round_iv(t,t)[1]
    tip=tot
    x,q,T,gs,v2=near(I(Q('.86')));check(x.lo>Q('.53'),'chart overlap')
    for j in range(160):
        a,b=Q('.53')+Q('1.07')*j/160,Q('.53')+Q('1.07')*(j+1)/160
        x=I(a,b);q,T,gs,v=middle(x);cost=finite_cell(x,q,T,gs,v.sq(),Q(1))
        va=middle(I(a))[3];vb=middle(I(b))[3]
        w=(I(2)/PI*(1/va-1/vb)).hi
        t=tot+w*cost;tot=round_iv(t,t)[1]
    # x>=1.6: use the single secant all the way to |q|=1.
    for j in range(40):
        a,b=Q('1.6')+Q('.4')*j/40,Q('1.6')+Q('.4')*(j+1)/40
        q,T,gs,v=middle(I(a,b));C=[g*q**k for k,g in enumerate(gs,2)]
        check(angular(T,C)>0,'outer slit angular circle')
        check(sum(g.abs().hi for g in full_coeff(q,T,gs))<160,'outer slit Wiener')
    check(10*((-4*PI).exp()).hi*16<Q('.0006') and 4*PI_LO>4,'tail chart errors')
    for j in range(100):tail_cell(I(Q(j,200),Q(j+1,200)))
    # For x>=1.6, X>=.995*x and (X-x)_+/Delta<=1/(2*x).
    check(2*D<Q('.005')*Q('1.6'),'outer X lower')
    x=Q('1.6');e=(-2*PI*x).exp().hi
    # v'/v^2 = 2*pi*c*coth(pi*x)/(v*(1-c^2)) <=9*pi*exp(-2*pi*x).
    c=4*I(0,e)/(1-I(0,e)).sq();v=((1-c)/(1+c)).sqrt();ct=(1+I(0,e))/(1-I(0,e))
    check((8*ct/((1-I(0,e)).sq()*v*(1-c.sq()))).hi<9,'outer Poisson density')
    cost=(Q(320)/(2*x)+Q(320)**2/(8*PI_LO))/(Q('.995')*x)
    # Bound exp integral over finite band by exact difference.
    e2=(-4*PI).exp();outer=18*cost*(e-e2.lo)/(2*PI_LO)
    A=Q(65)/(Q('.995')*2);B=Q(130)**2/(8*PI_LO*Q('.995'))
    tail=18*e2.hi*(A/(2*PI_LO)+B*(2/(2*PI_LO)+1/(4*PI_LO**2)))
    check(outer+tail<Q('.32'),'outer slit integral')
    check(tot<Q('12.81'),'finite slit integral')
    check(tot+outer+tail<Q('13.2'),'whole unregularised slit')
    print('  finite slit (260 coefficient cells): cost < 12.81')
    print('  outer slit (40 finite + 100 scaled cells): cost < .32')
    print('PASS M4_pf unregularised whole slit: D_s < 13.2 for 0<Delta<=.0038, 0<=delta<=Delta')
    return Q('13.2')

if __name__=='__main__':pf_slit_bounds()
