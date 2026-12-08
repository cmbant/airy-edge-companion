#!/usr/bin/env python3
"""Exact P4 finite edge outside the calibrated local window |f-1|<=.015.

Complete the Bromwich penalty square at the reference phase. Clear the
positive pole denominator in the unperturbed radial gap, preserving
its double zero with a divided exponential near f=1. No Delta or
angular subdivisions. The existing local-window and u>=4 certificates
are separate inputs. All arithmetic in the covering is rational.
"""
from fractions import Fraction as Q
from verify_spinning_integer_finite_slit import I,Z,PI,XI,G1,check
from verify_spinning_integer_k4_exact_checks import _certify_pi,round_iv
from verify_spinning_integer_pf_weighted import s_of_u,r_of_u
from verify_spinning_integer_pf_raw_edge import phase_exp
from verify_spinning_integer_pf_core import e12,qb_at,ix

D=Q('.00005')

class J:
    """First real-u derivative of a complex expression."""
    def __init__(self,v=0,d=0): self.v,self.d=Z.coerce(v),Z.coerce(d)
    @staticmethod
    def co(x): return x if isinstance(x,J) else J(x)
    def __add__(self,x):
        x=J.co(x);return J(self.v+x.v,self.d+x.d)
    __radd__=__add__
    def __neg__(self):return J(-self.v,-self.d)
    def __sub__(self,x):return self+-J.co(x)
    def __rsub__(self,x):return J.co(x)+-self
    def __mul__(self,x):
        x=J.co(x);return J(self.v*x.v,self.d*x.v+self.v*x.d)
    __rmul__=__mul__
    def __truediv__(self,x):
        x=J.co(x);v=self.v/x.v;return J(v,(self.d-v*x.d)/x.v)
    def __rtruediv__(self,x):return J.co(x)/self
    def __pow__(self,n):
        if n==0:return J(1)
        return J(self.v**n,n*self.v**(n-1)*self.d)
    def exp(self):
        v=phase_exp(self.v.re,self.v.im);return J(v,v*self.d)
    def sqrt(self):
        v=self.v.sqrt_right();return J(v,self.d/(2*v))


def chart(a,b):
    u=I(a,b);sha,cha=(PI*I(a)).sinh_cosh();shb,chb=(PI*I(b)).sinh_cosh()
    ch=I(cha.lo,chb.hi);th=I((sha/cha).lo,(shb/chb).hi);sec=1/ch.sq()
    s=th/(1+sec).sqrt();aa=ch.asinh();r2=u.sq()+Q('.25')
    rp=2*(PI*s*r2-2*u*aa)/r2.sq()
    check(((Q('.25')-u.sq())*aa+u*r2*PI*s).lo>0,'u*r monotonicity')
    ra,rb=r_of_u(I(a)),r_of_u(I(b));r=I(rb.lo,ra.hi)
    F=J(Z(r/2,I((a*ra).lo,(b*rb).hi)),Z(rp/2,r+u*rp))
    q=(-F).exp();z=1-q;sz=z.sqrt()
    thp=PI*sec;secp=-2*PI*sec*th
    tau=J(Z(sec,-th*(1+sec).sqrt()),Z(secp,-thp*(1+sec).sqrt()-th*secp/(2*(1+sec).sqrt())))
    B=(1-tau**2)/2;sj=J(s,2*PI*ch/((1+ch.sq())*(1+ch.sq()).sqrt()))
    ea=z*(z*Q('.01')+sz*sj*Q('.15')/(J(Z(0,-1))+sz*sj*Q('.03')))+(1-B)*Q('.02')
    w=(-ea).exp();A=B**6*13*z*(1+sz*tau*Q('.25'))
    T=J(Z(u,Q('.5')),1)*J(G1*th,G1*thp)-2
    pref=B**3*z*z
    g2=pref*(7+41*tau+(1-B)*(356-333*tau-106*tau**2))
    g3=pref*(-13-7*tau+(1-B)*(-1544+1498*tau-535*tau**2))
    a0=w*q;C2=g2*q**2;C3=g3*q**3;C4=A*a0*a0/(1-a0)**2
    L=T/q-A*w/(1-a0)**2-2*g2*q-3*g3*q**2;h=T-C2-2*C3-C4
    return r,rp,F.v,F.d,q.v,T.v,[L.v,g2.v,g3.v],[L.d,g2.d,g3.d],A.v,A.d,w.v,w.d,ea.v,h.v,h.d,[C2.v,C3.v,C4.v]


def physical(a,b):
    u=I(a,b);A=I(1-12*D,1);ua0=I(max(0,a-D),b)
    sh0,ch0=(PI*I(ua0.lo)).sinh_cosh();sh1,ch1=(PI*I(ua0.hi)).sinh_cosh()
    th=I((sh0/ch0).lo,(sh1/ch1).hi)
    du=I(Q('7.8'),12)*th/(2*PI*(1+A));ua=I(max(0,(u-I(0,D)*du).lo),b)
    v=I(I(Q('.25')-D).sqrt().lo,Q('.5'));sd=4*v.sq()/((1+2*v)*(ua.sq()+v.sq()))
    sh=ix(sd*I(0,D),1-2*v);c=(1-sh.sq())/2
    N=2*(v*sd+sh*sd*v.sq()/(ua.sq()+v.sq()))/(1+v*sh)
    L=2*du-2*ua*sh*sd/(1-sh.sq())
    return c,N,L


def radial(j,f):
    r,rp,F,Fp,qs,T,gs,gps,A,Ap,w,wp,ea,h,hp,C=j
    q=qb_at(F,f);powers=[q**k for k in range(1,4)]
    p=sum((g*z for g,z in zip(gs,powers)),Z(0))
    p1=sum((k*g*z for k,(g,z) in enumerate(zip(gs,powers),1)),Z(0))
    y=w*q;sep=1-y;yy=y.norm2();den=sep.norm2()
    base=(1-f)*r+(p-h).re
    num=base*den+(A*y).re-A.re*yy
    # First derivatives of the denominator-cleared gap, at fixed f/u.
    bu=(1-f)*rp+(sum((g*z for g,z in zip(gps,powers)),Z(0))-Z(f)*Fp*p1-hp).re
    bf=-r-(F*p1).re;yu=wp*q-Z(f)*Fp*y;yf=-F*y
    nu=bu*den-2*base*(sep.conj()*yu).re+(Ap*y+A*yu).re-Ap.re*yy-2*A.re*(y.conj()*yu).re
    nf=bf*den-2*base*(sep.conj()*yf).re+(A*yf).re-2*A.re*(y.conj()*yf).re
    return num,nu,nf,den,base,q,y,p1


def factor(j,f,y):
    r,rp,F,Fp,qs,T,gs,gps,A,Ap,w,wp,ea,h,hp,C=j
    x=f-1;z=-Z(x)*F
    if z.abs().hi>=Q('.8'):return None
    U=z.exp();E1,E2=e12(z);C2,C3,C4=C
    H=C2+C3*(U+2)+C4/(1-y)
    return ((F**2*(T*E2+E1**2*H)).re*x.sq()).hi


def disk(W,A,e,alpha):
    R=I(-e-alpha).exp().hi
    return sum(g*I(-k*alpha).exp().hi for k,g in enumerate(W,1))+A*R/(1-R)


def residual(j,f,al,vals,c,N,L,W,pp,a,b):
    r,rp,F,Fp,qs,T,gs,gps,A,Ap,w,wp,ea,h,hp,C=j
    num,nu,nf,den,base,q,y,p1=vals;e=ea.re.lo;Ab=A.abs().hi
    aa,bb=al.lo,al.hi
    R=I(-e-aa).exp().hi
    pl=min(pp,bb*sum(k*k*g*I(-k*aa).exp().hi for k,g in enumerate(W,1)))
    po=min(2*bb/(e+aa)**3,Q(8,27)/e**2)
    if aa>=e/2:po=min(po,2*aa/(e+aa)**3)
    if bb<=e/2:po=min(po,2*bb/(e+bb)**3)
    K=D*(pl+Ab*po)/(2*c.lo)
    if K>=Q('.90'):
        cap=I(2*D*bb*disk(W,Ab,e,aa)/c.lo).sqrt().hi+D*bb*max(abs(L.lo),abs(L.hi))
        dmin=ea.im.lo+2*a*aa-cap;dmax=ea.im.hi+2*b*bb+cap
        if dmin>0 and dmax<PI.lo:
            R0=I(-ea.re.hi-bb).exp().lo
            sep=I((1-R)**2+4*R0*(dmin/PI.hi)**2).sqrt().lo
            if sep>0:K=min(K,D*(pl+bb*Ab*R*(1+R)/sep**3)/(2*c.lo))
    if K>=1:return None
    d=I(max(den.lo,(1-R)**2),den.hi)
    # P1 for the pole, with the real denominator squared rather than
    # an interval division by a potentially tiny complex rectangle.
    pole=A*y*(1-y).conj()**2
    im=p1.im+pole.im/d.sq()
    return (al*(N-c*L.sq()+(2*c*L-im).sq()/(4*c.lo*(1-K)))).hi


def check_cell(a,b):
    try:
        j=chart(a,b);um=(a+b)/2;jm=chart(um,um);c,N,L=physical(a,b)
    except (AssertionError,ZeroDivisionError):return None,0
    r,rp,F,Fp,qs,T,gs,gps,A,Ap,w,wp,ea,h,hp,C=j
    e=ea.re.lo;Ab=A.abs().hi
    if e<=0:return None,0
    W=[g.abs().hi for g in gs];pp=sum(k*g for k,g in enumerate(W,1))/I(1).exp().lo
    m=2-D*N.hi;alpha=10*r.lo
    if m<=0 or disk(W,Ab,e,alpha)-m*alpha-h.re.lo+r.hi>=0:return None,0
    cuts=[Q(x) for x in ('0','.001','.003','.006','.01','.02','.04','.08','.16','.32','.5','.7','.85','.93','.985','1.015','1.07','1.15','1.3','1.5','2','3','5','8','12','20')]
    stack=[(x,y) for x,y in zip(cuts[:-1],cuts[1:]) if (x,y)!=(Q('.985'),Q('1.015'))]
    du=I(a-um,b-um);tol=Q('.5') if a<1 else 100*(PI*(a-1)).exp().lo
    count=0;best=Q(0)
    while stack:
        fa,fb=stack.pop();f=I(fa,fb);al=f*r/2;count+=1
        if disk(W,Ab,e,al.lo)-m*al.lo-h.re.lo+r.hi<=0:continue
        vals=radial(j,f);num,nu,nf,den,base,q,y,p1=vals
        R=I(-e-al.lo).exp().hi
        dlo=max(den.lo,(1-R)**2);dhi=den.hi
        check(dlo>0 and dhi>=dlo,'positive pole denominator')
        ph=num.hi/(dhi if num.hi<=0 else dlo)
        pole=A*y*(1-y).conj()
        ph=min(ph,(base+pole.re/I(dlo,dhi)).hi)
        try:
            fac=factor(j,f,y)
            if fac is not None:ph=min(ph,fac)
        except AssertionError:pass
        G=residual(j,f,al,vals,c,N,L,W,pp,a,b)
        if ph<=0 and G is not None and ph/D+G<=tol:
            best=max(best,ph/D+G);continue
        fm=(fa+fb)/2;dx=I(fa-fm,fb-fm)
        n0=radial(jm,I(fm))[0];nu0=radial(j,I(fm))[1];nf0=radial(jm,f)[2]
        nb=min(num.hi,(n0+nu0*du+nf*dx).hi,(n0+nu*du+nf0*dx).hi)
        if nb<0:
            ph=min(ph,nb/dhi)
            if G is not None and ph/D+G<=tol:
                best=max(best,ph/D+G);continue
        if fb-fa<=Q('.00005'):return None,count
        stack.extend([(fa,fm),(fm,fb)])
    return best,count


def outer_cell(j,n):
    a,b=Q(4)*j/n,Q(4)*(j+1)/n;stack=[(a,b)];total=Q(0);count=nb=0
    while stack:
        a,b=stack.pop();v,k=check_cell(a,b);count+=k
        if v is None:
            check(b-a>Q('.000005'),f'outer edge floor at {float(a)}--{float(b)}')
            mid=(a+b)/2;stack.extend([(a,mid),(mid,b)])
        else:
            nb+=1;w=(I(2)/PI*(s_of_u(I(b))-s_of_u(I(a)))).hi
            t=total+w*v;total=round_iv(t,t)[1]
    return total,count,nb


def outer_edge_bounds(workers=4):
    _certify_pi();check(Q(12)/(2*PI*(2-12*D)).lo<1,'physical u shift at most Delta')
    bt=(XI.sq()-I(0,3*D/4)).sqrt();sh,ch=(PI*bt).sinh_cosh();rate=PI*sh*ch/(4*bt)
    check(rate.lo>Q('3.9') and rate.hi<4,'A derivative')
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    n=400;total=Q(0);count=nb=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,(v,k,m) in enumerate(pool.map(partial(outer_cell,n=n),range(n))):
            t=total+v;total=round_iv(t,t)[1];count+=k;nb+=m
            if j%25==0:print('outer progress',j,nb,count,float(total),flush=True)
    print('outer total',nb,count,float(total),flush=True)
    check(total<Q('.5'),'finite outer saddle cost <.5')
    print('PASS P4 finite outer edge: additional quadratic cost <.5, no angle/Delta subdivisions')
    return Q('.5')

if __name__=='__main__':
    import os
    outer_edge_bounds(int(os.environ.get('CERT_PROCS','4')))
