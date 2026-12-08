#!/usr/bin/env python3
"""Independent exact local edge and far-radial checks for K.4(1).

For u in [0,4] and Delta in [0,5e-5], use q=exp(-alpha+i*beta),
Fvar=2*alpha/rStar, d=beta+2*u*alpha. No angular/Delta subdivision.
200 fixed u-cells cover |Fvar-1|<=.015 and Fvar>=20. This does not
certify the remaining radial range or the full edge; see a research note.
"""
from verify_spinning_integer_finite_slit import I,Z,Q,PI,XI,G1,check
from verify_spinning_integer_k4_exact_checks import _certify_pi
from verify_spinning_integer_k4_exact_checks import PI_LO,PI_HI,sqrt_iv,round_iv
D=Q('.00005')

def absI(x): return max(abs(x.lo),abs(x.hi))
def coeff(u):
    _,ch=(PI*u).sinh_cosh(); sec=1/ch.sq()
    sa,ca=(PI*I(u.lo)).sinh_cosh(); sb,cb=(PI*I(u.hi)).sinh_cosh()
    th=I((sa/ca).lo,(sb/cb).hi); s=th/(1+sec).sqrt()
    tau=Z(sec,-th*(1+sec).sqrt()); B=(1-tau**2)*Q(1,2)
    r2=u.sq()+Q('.25'); aa=ch.asinh(); rs=2*aa/r2
    dr=2*(PI*s*r2-2*u*aa)/r2.sq()
    um=I((u.lo+u.hi)/2); _,cm=(PI*um).sinh_cosh(); rm=2*cm.asinh()/(um.sq()+Q('.25'))
    rr=rm+dr*(u-um)
    rs=I(max(rs.lo,rr.lo),min(rs.hi,rr.hi))
    ri=u*rs; ri2=um*rm+(rs+u*dr)*(u-um)
    F=Z(rs/2,I(max(ri.lo,ri2.lo),min(ri.hi,ri2.hi))); qs=(-F).exp();z=1-qs;sz=z.sqrt_right()
    ea=z*(z*Q('.01')+sz*Q('.15')*Z(s)/(Z(0,-1)+sz*Z(s)*Q('.03')))+(1-B)*Q('.02')
    w=(-ea).exp(); A=B**6*13*z*(1+sz*tau*Q('.25'))
    t1=Z(u,Q('.5'))*Z(G1*th)-2
    p2=7+41*tau+(1-B)*(356-333*tau-106*tau**2)
    p3=-13-7*tau+(1-B)*(-1544+1498*tau-535*tau**2)
    C2=B**3*z**2*p2*qs**2; C3=B**3*z**2*p3*qs**3; a=w*qs
    C4=A*a**2/(1-a)**2
    return rs,F,t1,C2,C3,C4,a,qs,w,A,s

def d12(U,t1,C2,C3,C4,a):
    # C4 normalized by (1-a)^2; derivative of pole (U-1)^2 C4/(1-aU)
    # use q-log derivative of P original, stable first derivative using difference of squares
    # P1_pole = C4/a*U*((1-a)^2/(1-aU)^2-1)
    # = C4*U*(U-1)*(2-a*(1+U))/(1-aU)^2
    p=1-a*U
    d1=t1*U+C4*U*(U-1)*(2-a*(1+U))/p**2+2*C2*U*(U-1)+3*C3*U*(U**2-1)
    d2=d1+2*C4*U**2*(1-a)**2/p**3+2*C2*U**2+6*C3*U**3
    return d1,d2

def params(u):
    Ap=I(1-12*D,1)
    ua0=I(max(0,u.lo-D),u.hi)
    sl,cl=(PI*I(ua0.lo)).sinh_cosh();sh,ch=(PI*I(ua0.hi)).sinh_cosh()
    th=I((sl/cl).lo,(sh/ch).hi)
    du=I(Q('7.8'),12)*th/(2*PI*(1+Ap))
    ua=I(max(0,(u-du*I(0,D)).lo),u.hi)
    vl=I((I(Q('.25')-D).sqrt()).lo,Q('.5'))
    dv=2*vl.sq()/((1+2*vl)*(ua.sq()+vl.sq()))
    dlin=(2*dv*(u.sq()*(1+4*vl+8*vl.sq())+vl.sq())-(1+2*vl)*(u+ua)*du)/((1+2*vl)*(ua.sq()+vl.sq()))
    ell=-du/(2*vl.sq())+2*u/(ua.sq()+vl.sq())
    return vl,dlin,ell

def cell(u,eps=Q('.015')):
    rs,F,t1,C2,C3,C4,a,qs,w,A,s=coeff(u)
    vl,dlin,ell=params(u); r2=u.sq()+Q('.25'); hat=1-dlin*I(0,D)
    check(hat.lo>0, "positive linear penalty")
    b=2*u/r2*hat; b0=b-t1.im
    f=I(1-eps,1+eps); alpha=f*rs/2
    U0=(-(Z(f-1)*F)).exp()
    d1,d2=d12(U0,t1,C2,C3,C4,a)
    k=(-(F*F*d2).re).lo
    check(k>0, "local radial curvature")
    Lfd=absI((Z(0,-1)*F*d2).re)
    # bounds on modulus Pdiff for all angles on fixed rho <= exp(-alpha.lo)
    rho=(-I(alpha.lo)).exp().hi
    qa=(-F.re).exp(); R=rho/qa.lo
    sep=(1-a).abs().lo; den=1-w.abs().hi*rho
    check(den>0 and sep>0, "local pole separation")
    W=t1.abs().hi*(R+1)+(R+1)**2*(C2.abs().hi+C3.abs().hi*(R+2)+C4.abs().hi/den)
    shift=absI(ell)*D*alpha.hi
    c=(2*vl.sq()/alpha).lo
    cap=shift+sqrt_iv(D*(rs.hi+W)/c)[1]
    for j in range(4):
        U=U0*Z(0,I(-cap,cap)).exp(); d1a,d2a=d12(U,t1,C2,C3,C4,a)
        L=absI(b-d1a.im); B=D*L; C=D*(max(0,dlin.hi)*2*alpha.hi*D+L*shift)
        cap=min(cap,shift+(B+sqrt_iv(B*B+4*c*C)[1])/(2*c))
    U=U0*Z(0,I(-cap,cap)).exp();d1a,d2a=d12(U,t1,C2,C3,C4,a)
    B=max(Q(0),(-d2a.re).hi)/2+Lfd**2/(2*k)
    ce=c-D*B
    check(ce>0, "local angular coercivity")
    cost=(2*alpha*dlin-alpha*b0*ell).hi+B*shift*shift/D+(absI(b0)+2*B*shift)**2/(4*ce)
    return max(Q(0),cost)

def far_cell(u):
    rs,F,t1,C2,C3,C4,a,qs,w,A,s=coeff(u)
    vl,dlin,ell=params(u); hat=1-dlin*I(0,D)
    check(hat.lo>0, 'positive linear penalty')
    b=2*u/(u.sq()+Q('.25'))*hat
    qa=(-F.re).exp(); sep=(1-a).abs().lo; wa=w.abs().hi
    check(sep>0, "far pole separation")
    for fc in (3,5,8,12,20):
        rho=(-fc*F.re).exp().hi; R=rho/qa.lo; den=1-wa*rho
        if den<=0:continue
        W=t1.abs().hi*(R+1)+(R+1)**2*(C2.abs().hi+C3.abs().hi*(R+2)+C4.abs().hi/den)
        M=t1.abs().hi*R+A.abs().hi*wa*rho*(1/den**2+1/sep**2)+2*C2.abs().hi*R*(R+1)+3*C3.abs().hi*R*(R*R+1)
        L=M+absI(b)
        A0=max(0,dlin.hi)+L*absI(ell)/2+L*L/(16*vl.lo**2)
        if D*A0<1 and (fc-1-D*fc*A0)*rs.lo>W: return fc
    return None



def symbolic_identities():
    import sympy as sp
    u,alpha,beta,v,p,a,C2,C3,C4,t1,U=sp.symbols(
        'u alpha beta v p a C2 C3 C4 t1 U', nonzero=True)
    d=beta+2*u*alpha; R=u*u+sp.Rational(1,4)
    check(sp.cancel((alpha**2+beta**2)/(2*R*alpha)
          -(2*alpha-2*u*d/R+d*d/(2*R*alpha)))==0, 'log radial identity')
    check(sp.cancel(2*(v*beta+p*alpha)**2/alpha
          -2*v*v*(d+(p/v-2*u)*alpha)**2/alpha)==0, 'log angular identity')
    P=t1*(U-1)+(U-1)**2*(C2+C3*(U+2)+C4/(1-a*U))
    D1=t1*U+C4*U*(U-1)*(2-a*(1+U))/(1-a*U)**2+2*C2*U*(U-1)+3*C3*U*(U**2-1)
    D2=D1+2*C4*U**2*(1-a)**2/(1-a*U)**3+2*C2*U**2+6*C3*U**3
    check(sp.cancel(U*sp.diff(P,U)-D1)==0, 'log first derivative')
    check(sp.cancel(U*sp.diff(D1,U)-D2)==0, 'log second derivative')


def local_edge_bounds():
    _certify_pi()
    symbolic_identities()
    # Uniform A shift: -(dA/dsigma) in (3.9,4), sigma=delta+2*Delta.
    bt=(XI.sq()-I(0,3*D/4)).sqrt()
    sh,ch=(PI*bt).sinh_cosh(); rate=PI*sh*ch/(4*bt)
    check(rate.lo>Q('3.9') and rate.hi<4, 'A derivative')
    check(Q(12)/(2*PI*(2-12*D)).lo<1, 'u shift at most Delta')
    tot=Q(0); maxcut=0
    for j in range(200):
        a,b=Q(j,50),Q(j+1,50); u=I(a,b)
        cost=cell(u,Q('.015'))
        sha,_=(PI*I(a)).sinh_cosh(); shb,_=(PI*I(b)).sinh_cosh()
        s0=sha/(2+sha.sq()).sqrt();s1=shb/(2+shb.sq()).sqrt()
        weight=(I(2)/PI*(s1-s0)).hi
        tot=round_iv(tot+weight*cost,tot+weight*cost)[1]
        fc=far_cell(u)
        check(fc is not None, 'far radial cutoff')
        maxcut=max(maxcut,fc)
    check(tot<Q('4.2') and maxcut<=20,'local edge bound and far cutoff')
    return Q('4.2'),maxcut


def main():
    local_edge_bounds()
    print('PASS exact logarithmic penalty and D1/D2 identities')
    print('PASS finite edge local and far-radial checks (200 exact u-cells)')
    print('  local |Fvar-1| <= .015: integrated quadratic cost < 4.2')
    print('  Fvar >= 20: no positive excess, uniformly in angle and Delta')
    print('ALL PASS (local/far only; remaining radial exclusion not certified)')


if __name__ == '__main__':
    main()
