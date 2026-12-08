#!/usr/bin/env python3
"""Exact noncompact P4 edge certificate, all u0>=4 and 0<Delta<=5e-5.

First prove the unperturbed radial gap nonpositive. Use a centred
finite overlap, a scaled finite chart, then an analytic infinite chart.
A single pointwise split in Delta*u^3 and the global angular residual
bound give an integrable polynomial density. No Delta tiers, angular
optimisation or noncompact saddle Hessian search. See a research note.
"""
from verify_spinning_integer_finite_slit import I,Z,Q,PI,XI,G1,check
from verify_spinning_integer_pf_slit_secants import ef
from verify_spinning_integer_k4_exact_checks import PI_LO,PI_HI,exp_iv,sqrt_iv,_certify_pi
from verify_spinning_integer_edge_coefficients import edge_coefficient_bounds,polynomials
from verify_spinning_integer_p4_edge_outer import chart,radial,factor,disk
from verify_spinning_integer_pf_raw_edge import phase_exp
from math import factorial

def ab(x):return max(abs(x.lo),abs(x.hi))
def efI(x):return I(ef(x.hi)[0],ef(x.lo)[1])
def sinc(x):return I(1-x.sq().hi/6,1)
class C:
    def __init__(self,t,r=0,i=0):self.t=t;self.h=t.sq();self.r=I.coerce(r);self.i=I.coerce(i)
    def co(self,x):return x if isinstance(x,C) else C(self.t,x)
    def __add__(self,x):x=self.co(x);return C(self.t,self.r+x.r,self.i+x.i)
    __radd__=__add__
    def __neg__(self):return C(self.t,-self.r,-self.i)
    def __sub__(self,x):return self+-self.co(x)
    def __rsub__(self,x):return self.co(x)+-self
    def __mul__(self,x):x=self.co(x);return C(self.t,self.r*x.r-self.h*self.i*x.i,self.r*x.i+self.i*x.r)
    __rmul__=__mul__
    def conj(self):return C(self.t,self.r,-self.i)
    def norm2(self):return self.r.sq()+self.h*self.i.sq()
    def abs(self):return self.norm2().sqrt()
    def __truediv__(self,x):x=self.co(x);v=self*x.conj();d=x.norm2();return C(self.t,v.r/d,v.i/d)
    def __rtruediv__(self,x):return self.co(x)/self
    def __pow__(self,n):
        v=self.co(1)
        for _ in range(n):v=v*self
        return v
    def z(self):return Z(self.r,self.t*self.i)
    def sqrt(self):a=((self.abs()+self.r)/2).sqrt();return C(self.t,a,self.i/(2*a))

def scaled_chart(t,eps=Q('1e-10')):
    h=t.sq();h2=h.sq();err=I(-eps,eps);pos=I(0,eps)
    P=(PI+pos*h2*h2*h)/(1+h2/4);QF=(-PI/2+2*pos*h2*h)/(1+h2/4)
    theta=h2*QF;r=(-h*P).exp()
    Zs=C(t,P*efI(h*P)+I(0,(h2*h*QF.sq()/2).hi),t*r*QF*sinc(theta))
    q=1-Zs*h;sz=Zs.sqrt();s=1-pos*h2*h2;th=s
    B=C(t,1+err*h2*h2,err*h2*h*t)
    tauT=C(t,err*h2*h2*t,-1+err*h2*h2)
    As=B**6*13*Zs*(1+sz*tauT*Q('.25'))
    U=Zs*sz;V=Zs**2/(1+C(t,0,Q('.03')*s)*sz)
    E=Q('.01')*(Zs**2).r+Q('.15')*(-s*U.i+Q('.03')*s.sq()*V.r)+Q('.02')*err*h2
    J=Q('.01')*h*(Zs**2).i+Q('.15')*(s*U.r+Q('.03')*h*s.sq()*V.i)+Q('.02')*err*h2*t
    W=P+h*E;V0=J+t*QF;ang=h*t*V0;er=(-h*W).exp()
    d=C(t,W*efI(h*W)+er*h2*V0.sq()/2*sinc(ang/2).sq(),er*V0*sinc(ang))
    a=1-d*h
    ew=(-h2*E).exp();wt=h*t*J
    w=C(t,ew*(1-wt.sq()/2*sinc(wt/2).sq()),-ew*h*J*sinc(wt))
    T=C(t,G1*th-2*h,t*G1*th/2)
    C4=As*a*a/(d*d)
    L=T/q-As*w/(d*d)
    H0=-(L*Zs).r+(As*a/d).r
    F=Z(h*P,2*PI+h2*QF)
    return h,P,QF,E,J,As,L,H0,T,C4,d,a,F

def check_small(t,j):
    h,P,QF,E,J,A,L,H,T,C4,d,a,F=j
    ss=Q('.89')
    check(A.r.lo>0 and A.i.hi<0 and L.r.lo>0 and L.i.lo>0 and E.lo>0 and J.lo>0, 'small-phase signs')
    check((Q('.12')*F.im+h*t*J).hi<Q('.8') and 1-Q('.8')**2/6>ss,'small-phase sinc')
    return (-(A.r*E + A.i*J*ss)).lo, (-(t*A.r*P + A.i*F.im*ss)).lo, (H-L.i.sq()/(L.abs()+L.r)-2*h*P-Q('.204')).lo

def saddle_form(t,j,x,Cs=None):
    h,P,QF,E,J,A,L,H0,T,C4,d,a,F=j
    z=-Z(x)*F
    R=z.abs().hi;n=14
    if R>=Q('1.4'):return None
    p=Z(1);b=Z(0)
    for k in range(n):b+=p*Q(1,factorial(k+2));p*=z
    err=R**n/(factorial(n+2)*(1-R/Q(n+3)))
    V=F*F*(b+Z(I(-err,err),I(-err,err)));HH=F-Z(x)*V
    if Cs is None:
        p=(T.z()*V).re+h*Q('.051')*HH.norm2()
    else:
        U=1-Z(x)*HH
        p=(T.z()*V+HH**2*(Cs[0]+Cs[1]*(U+2))*Z(h)).re
    ca=C4*a.conj();lin=t*ca.r*P-ca.i*F.im
    caZ=ca.z();dZ=d.z();aZ=a.z();c4Z=C4.z()
    Acoef=h*p*d.norm2()+(c4Z*HH*HH*dZ.conj()).re
    Bcoef=2*t*p*(dZ.conj()*aZ*HH).re+HH.norm2()*lin
    Ccoef=p*(aZ*HH).norm2()-HH.norm2()*(caZ*V).re
    return Acoef,Bcoef,Ccoef

def far(t,j):
    h,P,QF,E,J,A,L,H,T,C4,d,a,F=j
    f=Q('1.8');rho=(-f*h*P).exp();R=(-(f*P+h*E)*h).exp();D=(f*P+h*E)*efI((f*P+h*E)*h)
    C0=-L.r*f*P*efI(f*h*P)-H+Q('.204')
    # Split y=(1-cos theta)/h at 1. No angular subdivisions.
    U0=(C0+rho*L.i*I(2).sqrt()+A.abs()/D).hi
    se=(I(2).sqrt()-h*J).lo
    check(se>0 and L.r.lo>0 and L.i.lo>0,'far coefficient signs')
    U1=(C0+rho*L.i.sq()/(2*L.r)+t*A.abs()/(R.sqrt()*se)).hi
    return max(U0,U1)

def mid(t,j,fa,fb,k):
    h,P,QF,E,J,A,L,H,T,C4,d,a,F=j
    al=(fa*F.im-2*k*PI).lo;be=(fb*F.im-2*k*PI).hi
    check(0<al<be<2*PI.lo and al<PI.lo/2,'phase sector')
    sn,cs=I(al).sincos();s2,c2=I(be).sincos()
    check((L.r*sn-t*L.i*cs).lo>0,'exclude maximum linear phase')
    lin=max(-L.r.lo,(L.r*(cs-1)+t*L.i*sn).hi,(L.r*(c2-1)+t*L.i*s2).hi)
    dist=min(al,2*PI.lo-be-(h*t*J).hi)
    check(dist>0,'mid phase pole separation')
    sep=(2*(1-I(dist).sincos()[1])).lo
    R=(-(fb*P+h*E)*h).exp()
    pole=(h*A.abs()/(R*sep).sqrt()).hi
    return (lin+h*(pole-H+Q('.204')+2*h*P)).hi


def finite_coeff(t):
    h,P,QF,E,J,A,L,H0,T,C4,d,a,F=scaled_chart(t,eps=Q('1e-6'))
    # Chart errors as in exact edge_coefficients verifier.
    eps=Q('1e-6');err=I(-eps,eps);h2=h.sq();h4=h2.sq();tau=Z(err*h4,-1+err*h4);B=Z(1+err*h4,err*h4)
    q=phase_exp(-F.re,-h2*QF);z=1-q
    # Stable z/h in the scaled chart, use direct division since h>=.01.
    p2,p3=polynomials(tau,B)
    gs=[B**3*z**2*p2,B**3*z**2*p3]
    Cs=[g*q**k for k,g in enumerate(gs,2)]
    return h,P,QF,E,J,A,L,H0,T,C4,d,a,F,q,gs,Cs

def factor_sign(t,j,x):
    form=saddle_form(t,j[:13],x,j[-1])
    if form is None:return False
    A,B,Cc=form
    if A.hi<0 and Cc.hi<0 and ab(B)**2<4*A.hi*Cc.hi:return True
    return (t.sq()*A+t*x*B+x.sq()*Cc).hi<0

def sinc_tight(x):
    r=x.sq();p=I(1);v=I(1)
    for k in range(1,8):
        p=p*r;v=v+((-1)**k)*p/Q(factorial(2*k+1))
    err=r.hi**8/factorial(17)
    return v+I(0,err)

def stable_angle(x):
    n=((x.lo+x.hi)/(2*(PI.lo+PI.hi))+Q(1,2))//1
    z=x-2*n*PI;sn,cs=z.sincos()
    if ab(z)<1:
        om=z.sq()/2*sinc_tight(z/2).sq()
        sn=z*sinc_tight(z)
    else:om=1-cs
    return sn,om

def one_minus_exp(x):
    if x.hi<=2:return x*efI(x)
    return 1-(-x).exp()

def direct(t,j,f):
    h,P,QF,E,J,A,L,H0,T,C4,d,a,F,q,gs,Cs=j
    ph=f*F.im;al=f*h*P;sn,om=stable_angle(ph);rho=(-al).exp()
    qr=-one_minus_exp(al)-rho*om;qi=-rho*sn
    qb=Z(1+qr,qi);diff=qb-q
    b0=h*(f*P+h*E);R=(-b0).exp();dn=one_minus_exp(b0)
    sn2,om2=stable_angle(ph+h*t*J);den=dn.sq()+2*R*om2
    Pbd=(diff**2*(gs[0]+gs[1]*(qb+2*q))).re
    b=(1-f)*2*h*P-H0+Pbd
    # denominator-cleared, scaled by h. A and L are scaled by 1/h and h.
    return ((L.r*qr-t*L.i*qi+h*b)*den+h.sq()*R*(A.r*(dn-om2)+t*A.i*sn2)).hi

def farcell(j):
    h,P,QF,E,J,A,L,H0,T,C4,d,a,F,q,gs,Cs=j
    for f in (2,3,5,8,12,20):
        rho=(-f*h*P).exp();R=(-h*(f*P+h*E)).exp()
        Pbd=(rho+q.abs()).sq()*(gs[0].abs()+gs[1].abs()*(rho+2*q.abs()))
        val=(L.abs()*rho-L.r+h*((1-f)*2*h*P-H0+Pbd+h*A.abs()*R/(1-R))).hi
        if val<0:return Q(f)
    return None

def cell(ta,tb):
    t=I(ta,tb);j=finite_coeff(t);fc=farcell(j)
    if fc is None:return False,0,[]
    cuts=[Q(v) for v in ('0','.001','.005','.01','.02','.04','.08','.12','.18','.25','.4','.6','.8','.9','.95','.99','1.01','1.05','1.1','1.2','1.4','1.6','1.8','2','3','5','8','12','20') if Q(v)<fc]+[fc]
    stack=list(zip(cuts[:-1],cuts[1:]));ct=0
    while stack:
        a,b=stack.pop();f=I(a,b);ct+=1
        if abs(a-1)<=Q('.15') and abs(b-1)<=Q('.15') and factor_sign(t,j,f-1):continue
        if direct(t,j,f)<0:continue
        if b-a<Q('.00005'):return False,ct,[float(a),float(b),float(direct(t,j,f))]
        m=(a+b)/2;stack.extend([(a,m),(m,b)])
    return True,ct,[]

def finite_run(k,n):
    a=Q('.1')+Q('.31')*k/n;b=Q('.1')+Q('.31')*(k+1)/n;stack=[(a,b)];nb=ct=0;fails=[]
    while stack:
        a,b=stack.pop()
        try:ok,c,info=cell(a,b)
        except (AssertionError,ZeroDivisionError) as e:ok,c,info=False,0,[str(e)]
        ct+=c
        if ok:nb+=1
        elif b-a<Q('.000001'):fails.append((float(a),float(b),info));break
        else:m=(a+b)/2;stack.extend([(a,m),(m,b)])
    return k,nb,ct,fails


def overlap_cell(a,b):
    try:
        j=chart(a,b);um=(a+b)/2;jm=chart(um,um)
    except (AssertionError,ZeroDivisionError):return False,0,[]
    r,rp,F,Fp,qs,T,gs,gps,A,Ap,w,wp,ea,h,hp,C=j
    e=ea.re.lo;Ab=A.abs().hi
    if e<=0:return False,0,[]
    W=[g.abs().hi for g in gs]
    for fc in (2,3,5,8,12,20):
        if disk(W,Ab,e,fc*r.lo/2)-(fc-1)*r.lo-h.re.lo<0:break
    else:return False,0,['far']
    cuts=[Q(x) for x in ('0','.001','.003','.006','.01','.02','.04','.08','.16','.32','.5','.7','.85','.93','.985','1.015','1.07','1.15','1.3','1.5','2','3','5','8','12','20') if Q(x)<fc]+[Q(fc)]
    stack=list(zip(cuts[:-1],cuts[1:]));du=I(a-um,b-um);count=0
    while stack:
        fa,fb=stack.pop();f=I(fa,fb);al=f*r/2;count+=1
        if disk(W,Ab,e,al.lo)-2*al.lo-h.re.lo+r.hi<0:continue
        vals=radial(j,f);num,nu,nf,den,base,q,y,p1=vals
        if num.hi<0:continue
        try:
            fac=factor(j,f,y)
            if fac is not None and fac<=0:continue
        except AssertionError:pass
        fm=(fa+fb)/2;dx=I(fa-fm,fb-fm)
        n0=radial(jm,I(fm))[0];nu0=radial(j,I(fm))[1];nf0=radial(jm,f)[2]
        nb=min(num.hi,(n0+nu0*du+nf*dx).hi,(n0+nu*du+nf0*dx).hi)
        if nb<0:continue
        if fb-fa<=Q('.00005'):return False,count,[float(fa),float(fb),float(nb)]
        stack.extend([(fa,fm),(fm,fb)])
    return True,count,[]

def overlap_run(k,n):
    a=4+Q(2*k,n);b=4+Q(2*(k+1),n);stack=[(a,b)];nb=ct=0;fail=[]
    while stack:
        a,b=stack.pop()
        try:ok,c,info=overlap_cell(a,b)
        except (AssertionError,ZeroDivisionError) as e:ok,c,info=False,0,[str(e)]
        ct+=c
        if ok:nb+=1
        elif b-a<Q('.000005'):fail.append((float(a),float(b),info));break
        else:m=(a+b)/2;stack.extend([(a,m),(m,b)])
    return k,nb,ct,fail


def infinite_sign():
    # t=1/sqrt(u), 0<=t<=.1. All formulae are continuous at zero.
    for k in range(20):
        t=I(Q(k,200),Q(k+1,200));j=scaled_chart(t)
        check(min(check_small(t,j))>0,'small-radius sector')
        check(far(t,j)<0,'large-radius sector')
        check(mid(t,j,Q('.12'),Q('.90'),0)<0,'middle sector 1')
        check(mid(t,j,Q('1.10'),Q('1.8'),1)<0,'middle sector 2')
        for l in range(40):
            x=I(Q('-.10')+Q('.2')*l/40,Q('-.10')+Q('.2')*(l+1)/40)
            form=saddle_form(t,j,x)
            check(form is not None,'saddle series domain')
            A,B,Cc=form
            negdef=A.hi<0 and Cc.hi<0 and ab(B)**2<4*A.hi*Cc.hi
            check(negdef or (t.sq()*A+t*x*B+x.sq()*Cc).hi<0,'saddle sign')
    print('PASS u>=100: 20 scaled coefficient cells, 800 saddle form checks, no angle search',flush=True)


def finite_sign(workers):
    from functools import partial
    from concurrent.futures import ProcessPoolExecutor
    check(Q('.41')**2>Q(1,6),'overlapping charts')
    for fn,n,label in ((overlap_run,100,'[4,6]'),(finite_run,155,'[1/.41^2,100]')):
        nb=ct=0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k,b,c,f in ex.map(partial(fn,n=n),range(n)):
                check(not f,f'finite radial sign failed: {label} {k} {f}')
                nb+=b;ct+=c
        print(f'PASS {label}: {nb} coefficient intervals, {ct} processed radial rectangles',flush=True)


def tail_budget():
    # Uniform constants for the completed-square residual; all scalar.
    _certify_pi()
    e4=1/exp_iv(8*PI_LO)[0]
    check(8*PI_LO>4 and 10*e4*4**4<Q('1e-6') and 10*e4**25*100**4<Q('1e-10'),'scaled chart errors')
    for k in range(100):
        t=I(Q(k,200),Q(k+1,200));j=scaled_chart(t,eps=Q('1e-6'))
        check(j[5].abs().hi<50,'A4 norm <50/u')
    D=Q('.00005');eta=Q('.0001');e=exp_iv(Q(1))[0]
    v=sqrt_iv(Q('.25')-D)[0];z=1-2*v;c=(1-z*z)/2
    check(z<Q('.0002') and c>Q('.4999'),'angular penalty')
    bt=(XI.sq()-I(0,3*D/4)).sqrt();sh,ch=(PI*bt).sinh_cosh();rate=PI*sh*ch/(4*bt)
    check(rate.lo>Q('3.9') and rate.hi<4,'A derivative')
    check(Q(12)/(2*PI_LO*(2-12*D))<1,'physical u shift')
    j=1/(1-D/4)**2;N=2*(Q('.5')+z)*j;L=2+2*z*j/(4*(1-z*z))
    check(N<Q('1.002') and L<Q('2.01'),'scaled penalty perturbations')
    check(2-D*N/16>Q('1.99'),'radial penalty')
    check(2*(PI_HI+2*e4/4)<16+Q('.25'),'rStar <= u')
    # From W4<310u, polynomial weighted first norm <=620u.
    # A4<50/u and Re e_a>.14/u^2. Use Delta*u^3<=eta.
    K=eta*(Q(620)/(16*e)+8*Q(50)/(27*Q('.14')**2))/(2*c)
    check(K<Q('.1'),'global angular curvature ratio')
    check(eta*621/16<Q('.93'),'c>=2 inactive in small-product region')
    check(Q('1.99')*1000>621,'far radial cutoff alpha=1000u')
    check(1/(4*c*(1-K))<Q('.56'),'residual square coefficient')
    # alpha |P1|^2 <= 620^2*u^2/e + 2*50^2*27*u^4/(256*.14^3).
    G=1000*N/4**5+Q('1.12')*(1000*L*L/4**3+Q(620**2)/(16*e)+Q(2*50**2*27)/(256*Q('.14')**3))
    check(G<240000,'small-product quadratic density')
    # Large-product raw bound: 621u/Delta <= 621/eta*u^4.
    density=621/eta
    check(G<density,'common polynomial density')
    lam=2*PI_LO
    moment=e4*sum(Q(factorial(4),factorial(4-k))*4**(4-k)/lam**(k+1) for k in range(5))
    check(16*density*moment<Q('.059'),'integrated tail')
    return Q('.059')


def tail_bounds(workers=4):
    # Also recompute the finite-edge c>=2 and the global coefficient inputs.
    _,elo,_,W,pb,pbd= edge_coefficient_bounds()
    check(elo>=Q('.14') and W<=310 and pb<=Q('.051') and pbd<=Q('.204'),'coefficient inputs')
    cost=tail_budget()
    infinite_sign()
    finite_sign(workers)
    print('PASS P4 noncompact edge: D_e(u>=4) < .059 uniformly in Delta, no Delta tiers')
    return cost


if __name__=='__main__':
    import os
    tail_bounds(int(os.environ.get('CERT_PROCS','4')))
