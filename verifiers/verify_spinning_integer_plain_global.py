#!/usr/bin/env python3
"""Global quadratic upper bound for the unmultiplied tip slope, K.4.

Only scalar rational interval arithmetic; reuse the elementary-function
series of K.4a. This is independent of all multiplier optimisations.
"""
from fractions import Fraction as Q
from verify_spinning_integer_k4_exact_checks import (
    PI_LO, PI_HI, _certify_pi, sqrt_iv, sinh_cosh_iv, asinh_iv,
    log_iv, round_iv, consts_iv, check,
)


def grid(n1=80, n2=80):
    return [Q(2*j,n1) for j in range(n1)]+[2+Q(7*j,n2) for j in range(n2+1)]


def d0_upper():
    """Bound (H26) by midpoint quadrature with a one-sided error."""
    _,xi_hi,*_=consts_iv()
    pts=grid();total=Q(0)
    for a,b in zip(pts[:-1],pts[1:]):
        cm=sinh_cosh_iv((a+b)/2)[2]
        xm=asinh_iv(cm)[0]/PI_HI
        xl=asinh_iv(sinh_cosh_iv(a)[2])[0]/PI_HI
        sh=sinh_cosh_iv(b)[1]
        xp=sh/(PI_LO*sqrt_iv(2+sh*sh)[0])
        h=b-a
        # (x^-2)''=6*x'^2/x^4-2*x''/x^3, with x''>=0.
        term=total+h/xm**2+h**3*xp**2/(4*xl**4)
        total=round_iv(term,term)[1]
    total+=PI_HI**2/9  # asinh(cosh s)>=s
    val=4/PI_LO*total-4*sqrt_iv(Q(2))[0]/xi_hi
    check(val<Q('4.356'),'d0 upper')
    return Q('4.356')


def curvature_upper(da,db,pts,cs):
    xi_lo,xi_hi,*_=consts_iv()
    bl=sqrt_iv(xi_lo**2-db/2)[0]
    bh=sqrt_iv(xi_hi**2-da/2)[1]
    sl=sinh_cosh_iv(PI_LO*bl)[0]
    # H upper at bl must use upper pi.
    hl=sinh_cosh_iv(PI_HI*bl)[3]
    sh=sinh_cosh_iv(PI_HI*bh)[1]
    # coth(pi*b) decreases in b, use upper pi for its lower bound.
    _,s_bhi_hi,h_bhi_lo,_=sinh_cosh_iv(PI_HI*bh)
    gpp=-PI_LO/(bh**2*sh**2)-h_bhi_lo/(s_bhi_hi*bh**3)
    # H*C/sqrt(1+S^2*C^2) decreases in b and increases in C.
    total=Q(0)
    for j in range(len(pts)-1):
        C0,C1=cs[j][0],cs[j+1][1]
        xl=asinh_iv(sl*C0)[0]/PI_HI
        xh=asinh_iv(sh*C1)[1]/PI_LO
        ph=hl*C1/(4*bl*sqrt_iv(1+(sl*C1)**2)[0])
        yh=xh*ph
        # y=x*p>=1/4; B=-3/4+2*y+t*(3*y^2-y) increases in y.
        P=3*yh*yh-yh
        t=db/xl**2 if P>=0 else da/xh**2
        B=-Q(3,4)+2*yh+t*P
        check(4*xl**2>db,'decreasing x/(x^2+D)^(5/2)')
        x,d=(xl,da) if B>=0 else (xh,db)
        z=x*x+d
        # Signed coefficient times monotone positive prefactor.
        root=sqrt_iv(z)[0 if B>=0 else 1]
        a=B*x/(z*z*root)
        xbbabs=min(PI_HI*sh*C1*(C1*C1-1)/sqrt_iv(1+(sl*C0)**2)[0]**3,
                   PI_HI/sl**2)
        qh=(xbbabs+4*ph)/(16*bl**2)
        z=xl*xl+da
        v=a+db*qh/(z*sqrt_iv(z)[0])
        term=total+(pts[j+1]-pts[j])*v
        total=round_iv(term,term)[1]
    # For s>=9, x>=(s+log S)/pi. Drop negative terms in phi''.
    ph=hl/(4*bl*sl);qh=(PI_HI/sl**2+4*ph)/(16*bl**2)
    m=(Q(9)+log_iv(sl)[0])/PI_HI
    check(m>0,'tail start')
    tail=PI_HI*((2*ph+db*qh)/(2*m*m)+db*ph*ph/m**3)
    val=total+tail
    return gpp+(8/PI_LO if val>=0 else 8/PI_HI)*val


def global_plain_bounds():
    _certify_pi()
    d0=d0_upper()
    pts=grid();cs=[sinh_cosh_iv(s)[2:] for s in pts]
    n=40
    for j in range(n):
        da,db=Q('.072')*j/n,Q('.072')*(j+1)/n
        ub=curvature_upper(da,db,pts,cs)
        check(ub<Q(-111),f'global plain curvature cell {j}: {float(ub)}')
    return d0,Q('55.5')


def main():
    global_plain_bounds()
    print('PASS global plain tip: d0 < 4.356 (160 scalar s-cells)')
    print("  f'' < -111 on [0,.072] (40 x 160 scalar cells, analytic tail)")
    print('  f(D) <= 4.356*D - 55.5*D^2 throughout [0,.072]')
    print('ALL PASS (exact rational)')


if __name__=='__main__': main()
