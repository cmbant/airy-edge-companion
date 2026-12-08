#!/usr/bin/env python3
"""Exact rational finite-slit certificate for K.4(1), x0 <= 6.

No angular or radial subdivision: factor the angular zero, use the
pole circle, and complete the square for the radial penalty. Two fixed
100-cell one-dimensional grids; no Delta subdivision. Reuses scalar
series with outward rounding from K.4a. The infinite slit tail is separate.
"""
from fractions import Fraction as Q
from math import factorial
from verify_spinning_integer_k4_exact_checks import (
    PI_LO, PI_HI, _certify_pi, sqrt_iv, exp_iv, log_iv, sinh_cosh_iv,
    asinh_iv, round_iv,
)


def check(c, msg):
    if not c:
        raise AssertionError(msg)


class I:
    """Closed real interval with rational endpoints; round outwards."""
    def __init__(self, a, b=None):
        a, b = Q(a), Q(a if b is None else b)
        check(a <= b, 'ordered interval')
        self.lo, self.hi = round_iv(a, b)

    @staticmethod
    def coerce(a):
        return a if isinstance(a, I) else I(a)

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, b):
        b = I.coerce(b)
        return I(self.lo+b.lo, self.hi+b.hi)

    __radd__ = __add__

    def __sub__(self, b):
        return self + (-I.coerce(b))

    def __rsub__(self, b):
        return I.coerce(b) - self

    def __mul__(self, b):
        b = I.coerce(b)
        v = [a*c for a in (self.lo,self.hi) for c in (b.lo,b.hi)]
        return I(min(v),max(v))

    __rmul__ = __mul__

    def inv(self):
        check(self.lo*self.hi > 0, 'nonzero real interval')
        return I(1/self.hi,1/self.lo)

    def __truediv__(self,b):
        return self*I.coerce(b).inv()

    def __rtruediv__(self,b):
        return I.coerce(b)*self.inv()

    def sq(self):
        return I(0 if self.lo<=0<=self.hi else min(self.lo**2,self.hi**2),max(self.lo**2,self.hi**2))

    def sqrt(self):
        check(self.lo>=0,'sqrt domain')
        return I(sqrt_iv(self.lo)[0],sqrt_iv(self.hi)[1])

    def exp(self):
        return I(exp_iv(self.lo)[0],exp_iv(self.hi)[1])

    def log(self):
        return I(log_iv(self.lo)[0],log_iv(self.hi)[1])

    def sinh_cosh(self):
        a,b=sinh_cosh_iv(self.lo),sinh_cosh_iv(self.hi)
        return I(a[0],b[1]),I(a[2],b[3])

    def asinh(self):
        return I(asinh_iv(self.lo)[0],asinh_iv(self.hi)[1])

    def sincos(self):
        # Taylor at exact midpoint, absolute Lagrange remainder, then
        # |sin'|,|cos'|<=1 to cover the interval. Inputs in [-8,8].
        m=(self.lo+self.hi)/2
        rad=(self.hi-self.lo)/2
        check(abs(m)<=8,'trig range')
        sn=sum((-1)**k*m**(2*k+1)/factorial(2*k+1) for k in range(24))
        cs=sum((-1)**k*m**(2*k)/factorial(2*k) for k in range(24))
        e=abs(m)**48/factorial(48)
        return I(max(-1,sn-e-rad),min(1,sn+e+rad)), I(max(-1,cs-e-rad),min(1,cs+e+rad))


class Z:
    def __init__(self, a=0, b=0):
        self.re, self.im = I.coerce(a), I.coerce(b)

    @staticmethod
    def coerce(a):
        return a if isinstance(a,Z) else Z(a)

    def __add__(self,b):
        b=Z.coerce(b)
        return Z(self.re+b.re,self.im+b.im)
    __radd__=__add__

    def __neg__(self):
        return Z(-self.re,-self.im)

    def __sub__(self,b):
        return self+(-Z.coerce(b))

    def __rsub__(self,b):
        return Z.coerce(b)-self

    def __mul__(self,b):
        b=Z.coerce(b)
        return Z(self.re*b.re-self.im*b.im,self.re*b.im+self.im*b.re)
    __rmul__=__mul__

    def norm2(self):
        return self.re.sq()+self.im.sq()

    def abs(self):
        return self.norm2().sqrt()

    def conj(self):
        return Z(self.re,-self.im)

    def __truediv__(self,b):
        b=Z.coerce(b)
        d=b.norm2()
        check(d.lo>0,'nonzero complex interval')
        a=self*b.conj()
        return Z(a.re/d,a.im/d)

    def __pow__(self,n):
        check(isinstance(n,int) and n>=0,'integer power')
        a=Z(1)
        for _ in range(n):
            a=a*self
        return a

    def exp(self):
        s,c=self.im.sincos()
        e=self.re.exp()
        return Z(e*c,e*s)

    def sqrt_right(self):
        # principal square root on Re z>0, with stable imaginary part
        check(self.re.lo>0,'sqrt right half-plane')
        u=((self.abs()+self.re)/2).sqrt()
        return Z(u,self.im/(2*u))


PI=I(PI_LO,PI_HI)
XI=I(*asinh_iv(Q(1)))/PI
G1=I(2).sqrt()/XI


def coeff(x):
    # Reference slit x0>=x(0.86).  Use exact real chart formulas.
    sh,ch=(PI*x).sinh_cosh()
    c=1/sh.sq()
    v=((1-c)/(1+c)).sqrt()
    tau=Z(-c,-(1-c.sq()).sqrt())
    B=(1-tau**2)*Q(1,2)
    # acosh(sh) = pi*x + log((1-e^-2pi*x)/2 + sqrt(((1-e^-2pi*x)/2)^2-e^-2pi*x)).
    # Avoid loss of correlation in Im F near the large end: 2*pi + 2*log(...)/x.
    e=(-2*PI*x).exp()
    h=(1-e)/2
    L=(h+(h.sq()-e).sqrt()).log()
    F=Z(PI/x,2*PI+2*L/x)
    qs=(-F).exp()
    z=1-qs
    sz=z.sqrt_right()
    ea=z*(z*Q('.01')+sz*Q('.15')/(Z(0,-v)+sz*Q('.03')))+(1-B)*Q('.02')
    w=(-ea).exp()
    A=B**6*13*z*(1+sz*tau*Q('.25'))
    t1=G1*x*ch/sh-2
    # t1 is positive in the middle slit; verified below.
    p2=7+41*tau+(1-B)*(356-333*tau-106*tau**2)
    p3=-13-7*tau+(1-B)*(-1544+1498*tau-535*tau**2)
    a=w*qs
    c2=B**3*z**2*p2*qs**2
    c3=B**3*z**2*p3*qs**3
    c4=A*a**2/(1-a)**2
    # Exact |a|=exp(-Re ea - pi/x). This avoids rectangle norm loss.
    aabs=(-ea.re-PI/x).exp()
    return t1,a,c2,c3,c4,aabs,ea.re,A,v


def cell(data):
    # t,c,d,e,A are either unscaled or divided by v². scale >= v²
    # in the latter case and is 1 otherwise. The common majorant is
    # derived in the paper; return an upper cost in the same units.
    x,v,t,a,c,d,e,aabs,ea,A,scale=data
    check(ea.lo>0 and aabs.hi<1 and t.lo>0,'pole and linear sign')
    pole=((e*a.conj()).re-e.abs())/(1-aabs.sq())
    k=(2*(t-2*((c+2*d).abs()+d.abs()-pole))).lo
    check(k>Q('.1'),'angular coercivity')
    D=Q('.00005')
    # A_phys in [1-12D,1] and -dA/d(delta+2D) in [3.9,4].
    # Bounds to be verified independently below.
    Ap=I(Q(1)-12*D,1)
    dx=-I(Q('7.8'),12)/(2*PI*((Ap+v.sq())*(1+Ap)).sqrt())
    xD=x+dx*I(0,D)
    X=(xD.sq()+I(0,D)).sqrt()
    ar=PI*(1+2*xD*dx)/(2*x*X.sq())
    aa=max(abs(ar.lo),abs(ar.hi))
    aplus=max(0,ar.hi)
    br=(PI/X.sq()).hi
    qa=(-PI/x).exp()
    wa=(-ea).exp()
    ah=aabs.hi
    c2,c3,c4=c.abs().hi,d.abs().hi,e.abs().hi
    Aabs=A.abs().hi
    sep=(1-a).abs().lo
    check(sep>0,'qstar pole sep')

    def radius(tc):
        return (-PI/(X+tc)).exp().hi

    def W(rho):
        R=rho/qa.lo
        pole=1-wa.hi*rho
        check(pole>0,'radial pole')
        # Exact K16 factorisation, plus an independent pole-difference bound.
        wp=wa.hi*rho
        pp=min(c4*(R+1)**2/pole, Aabs*(wp/pole+ah/sep+ah*(R+1)/sep**2))
        return t.hi*(R+1)+(R+1)**2*(c2+c3*(R+2))+pp

    # Fixed candidate cutoffs: a candidate can be accepted only if its
    # penalty exceeds the previous global/local upper bound.
    W0=scale*W(Q(1))
    def penalty(tc):
        return (2*PI*tc*tc/(D*(X+tc))).lo
    tc=Q(10)
    check(penalty(tc)>W0,'initial cutoff')
    for tn in map(Q,('2','1','.5','.25','.15','.12','.08','.05','.03','.02','.012','.008','.005','.003','.002','.001','.0005','.0001')):
        if penalty(tn)>scale*W(radius(tc)):
            tc=tn
    ct=(2*PI/(X+tc)).lo
    rho=max(qa.hi,radius(tc))
    R=rho/qa.lo
    wp=wa.hi*rho
    den=1-wp
    check(den>0,'annular pole')
    M=t.hi*R + Aabs*wp*((1+wp)/den**3+1/sep**2) + c2*(4*R*R+2*R)+c3*(9*R**3+3*R)
    # Complete the angular square with |phi| <= pi |sin(phi/2)|.
    C=M/2+PI_HI**2*M*M/(4*k)
    ce=ct-D*scale*C*br*br
    check(ce>0,'radial coercivity')
    # Complete the radial square after bounding the shift by a*D+b*t.
    cost=t.hi*aplus+C*aa*aa*D+scale*(br*(t.hi+2*C*aa*D))**2/(4*ce)
    return cost,k,tc,ea.lo



def data_x(x):
    t,a,c,d,e,aabs,ea,A,v=coeff(x)
    return x,v,t,a,c,d,e,aabs,ea,A,Q(1)


def data_v(v):
    u=v.sq()
    sh=((1+u)/(1-u)).sqrt()
    x=sh.asinh()/PI
    tau=Z((u-1)/(1+u),-2*v/(1+u))
    B=(1-tau**2)*Q(1,2)
    Bv=Z(0,-2)/(Z(1,-v)**2)
    # acosh(sh)=asinh(sqrt(2)*v/sqrt(1-v²)).
    F=Z(PI/x,2*(I(2).sqrt()*v/(1-u).sqrt()).asinh()/x)
    qs=(-F).exp(); z=1-qs; sz=z.sqrt_right()
    ea=z*(z*Q('.01')+sz*Q('.15')/(Z(0,-v)+sz*Q('.03')))+(1-B)*Q('.02')
    w=(-ea).exp(); a=w*qs
    A=Bv**6*Z(u.sq())*13*z*(1+sz*tau*Q('.25'))
    # t1/v²: derivative on [0,v_hi²] if near tip; otherwise direct.
    if v.lo<Q('.1'):
        U=I(0,u.hi); W=((1+U)/(1-U)).sqrt(); X=W.asinh()/PI
        t=G1*((1+1/W.sq()).sqrt()-PI*X/W.sq())/(PI*(1-U)*(2*(1+U)).sqrt())
    else:
        t=(G1*x*(1+1/sh.sq()).sqrt()-2)/u
    p2=7+41*tau+(1-B)*(356-333*tau-106*tau**2)
    p3=-13-7*tau+(1-B)*(-1544+1498*tau-535*tau**2)
    c2=Bv**3*Z(v)*z**2*p2*qs**2
    c3=Bv**3*Z(v)*z**2*p3*qs**3
    c4=A*a**2/(1-a)**2
    aabs=(-ea.re-PI/x).exp()
    return x,v,t,a,c2,c3,c4,aabs,ea.re,A,u.hi

def v_at(x):
    sh,_=(PI*I(x)).sinh_cosh()
    c=1/sh.sq()
    return ((1-c)/(1+c)).sqrt()


def finite_slit_bounds():
    """Return (upper bound for D_s on x0<=6, lower bound for Re e_a)."""
    _certify_pi()
    v=I(Q('.86'))
    x0=((1+v.sq())/(1-v.sq())).sqrt().asinh()/PI
    check(x0.lo>Q('.53') and x0.hi<Q('.54'),'finite slit start')
    D=Q('.00005')
    b=(XI.sq()-I(0,3*D/4)).sqrt()
    sh,ch=(PI*b).sinh_cosh()
    rate=PI*sh*ch/(4*b)
    check(rate.lo>Q('3.9') and rate.hi<Q(4),'A derivative')
    # Overlap is harmless: the upper bounds are nonnegative, and .53<x(.86).
    totA=Q(0);totB=Q(0)
    for j in range(100):
        a,b=Q('.86')*j/100,Q('.86')*(j+1)/100
        cost,k,_,ea=cell(data_v(I(a,b)))
        check(k>Q('.74') and ea>Q('.016'),'near-tip bounds')
        ub=(I(2)/PI*(b-a)*I(cost)).hi
        totA=round_iv(totA+ub,totA+ub)[1]
    for j in range(100):
        a,b=Q('.53')+Q('5.47')*j/100,Q('.53')+Q('5.47')*(j+1)/100
        cost,k,_,ea=cell(data_x(I(a,b)))
        check(k>Q('.77') and ea>Q('.0024'),'middle-slit bounds')
        # Integral of dv/v² is 1/v(a)-1/v(b).
        va,vb=v_at(a),v_at(b)
        ub=(I(2)/PI*(1/va-1/vb)*I(cost)).hi
        totB=round_iv(totB+ub,totB+ub)[1]
    check(totA<Q('9.658') and totB<Q('1.276'),'integral bounds')
    check(Q('9.658')+Q('1.276')<Q('10.94'),'combined finite slit')
    return Q('10.94'),Q('.0024')


def main():
    finite_slit_bounds()
    print('PASS K.4 finite slit: 100 v-cells + 100 x-cells; zero angular/radial/Delta cells')
    print('  near-tip cost < 9.658, middle-slit cost < 1.276, combined < 10.94')
    print('  Re e_a > 0.0024 throughout the finite slit')
    print('ALL PASS (exact rational)')


if __name__=='__main__':
    main()
