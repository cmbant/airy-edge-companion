#!/usr/bin/env python3
"""Uniform unregularised M4_pf finite-edge bound, no Delta/angle subdivisions.

Use a calibrated radial remainder and a strong-concavity residual at the
reference phase. The cover is an exact rational (u,f) cover, not an
optimisation or a track of a perturbed maximiser. All cells have a
certified upper bound; a failed cell is subdivided or raises an error.
"""
from fractions import Fraction as Q
from math import factorial
from verify_spinning_integer_finite_slit import I,Z,PI,XI,G1,check
from verify_spinning_integer_k4_exact_checks import _certify_pi,round_iv
from verify_spinning_integer_pf_slit_secants import D,PF,poly
from verify_spinning_integer_pf_weighted import s_of_u,r_of_u
from verify_spinning_integer_pf_raw_edge import phase_exp


def ix(a,b):
    lo,hi=max(a.lo,b.lo),min(a.hi,b.hi)
    check(lo<=hi,'consistent interval intersection')
    return I(lo,hi)


def chart(a,b):
    u=I(a,b)
    sha,cha=(PI*I(a)).sinh_cosh();shb,chb=(PI*I(b)).sinh_cosh()
    th=I((sha/cha).lo,(shb/chb).hi);sec=1/I(cha.lo,chb.hi).sq()
    s=th/(1+sec).sqrt();aa=I(cha.lo,chb.hi).asinh()
    r2=u.sq()+Q('.25');rp=2*(PI*s*r2-2*u*aa)/r2.sq()
    check(((Q('.25')-u.sq())*aa+u*r2*PI*s).lo>0,'u*r monotonicity')
    ra,rb=r_of_u(I(a)),r_of_u(I(b));r=I(rb.lo,ra.hi)
    F=Z(r/2,I((a*ra).lo,(b*rb).hi));Fp=Z(rp/2,r+u*rp)
    q=(-F).exp();qp=-Fp*q;z=1-q;zp=-qp
    thp=PI*sec;secp=-2*PI*sec*th
    tau=Z(sec,-th*(1+sec).sqrt())
    taup=Z(secp,-thp*(1+sec).sqrt()-th*secp/(2*(1+sec).sqrt()))
    B=(1-tau**2)*Q(1,2);Bp=-tau*taup
    T=Z(u,Q('.5'))*Z(G1*th)-2
    Tp=Z(G1)*(Z(th)+Z(u,Q('.5'))*Z(thp))
    gs=[];gps=[];Cs=[];Cps=[]
    for j,row in enumerate(PF,2):
        p=poly(tau,row);pp=(Q(row[1])+2*Q(row[2])*tau)*taup
        g=B**3*z**2*p;gp=3*B**2*Bp*z**2*p+2*B**3*z*zp*p+B**3*z**2*pp
        gs.append(g);gps.append(gp)
        Cs.append(g*q**j);Cps.append(gp*q**j+j*g*q**(j-1)*qp)
    g1=T/q;g1p=(Tp+T*Fp)/q
    for j,(g,gp) in enumerate(zip(gs,gps),2):
        g1-=j*g*q**(j-1)
        g1p-=j*(gp-(j-1)*g*Fp)*q**(j-1)
    h=T-sum(((j-1)*g for j,g in enumerate(Cs,2)),Z(0))
    hp=Tp-sum(((j-1)*g for j,g in enumerate(Cps,2)),Z(0))
    return r,F,rp,Fp,q,T,Cs,[g1]+gs,[g1p]+gps,h,hp


def physical(a,b):
    u=I(a,b);A=I(1-12*D,1);ua0=I(max(0,a-D),b)
    # tanh is increasing: use endpoint evaluations.
    sh0,ch0=(PI*I(ua0.lo)).sinh_cosh();sh1,ch1=(PI*I(ua0.hi)).sinh_cosh()
    th=I((sh0/ch0).lo,(sh1/ch1).hi)
    du=I(Q('7.78'),12)*th/(2*PI*(1+A))
    ua=I(max(0,(u-I(0,D)*du).lo),b)
    # v_L increases in u_A, decreases in Delta (H.1). Evaluate its lower endpoint.
    ul=I(ua.lo);x=ul.sq()-Q('.25')+D
    M=(x.sq()+ul.sq()).sqrt();vl=((M-x)/2).sqrt()
    v=I(vl.lo,Q('.5'));sd=4*v.sq()/((1+2*v)*(ua.sq()+v.sq()))
    sh=ix(sd*I(0,D),1-2*v);c=(1-sh.sq())/2
    N=2*(v*sd+sh*sd*v.sq()/(ua.sq()+v.sq()))/(1+v*sh)
    L=2*du-2*ua*sh*sd/(1-sh.sq())
    return c,N,L


def qb_at(F,f):
    z=-Z(f)*F
    return phase_exp(z.re,z.im)


def radial(jet,f):
    r,F,rp,Fp,q,T,Cs,gs,gps,h,hp=jet
    qb=qb_at(F,f);powers=[qb**j for j in range(1,5)]
    P=sum((g*p for g,p in zip(gs,powers)),Z(0))
    P1=sum((j*g*p for j,(g,p) in enumerate(zip(gs,powers),1)),Z(0))
    pu=sum((g*p for g,p in zip(gps,powers)),Z(0))-Z(f)*Fp*P1-hp
    return (1-f)*r+(P-h).re,(1-f)*rp+pu.re,-r-(F*P1).re,P1


def e12(z):
    R=z.abs().hi;n=12
    check(R<Q('.81'),'Taylor range')
    p=Z(1);a,b=Z(0),Z(0)
    for k in range(n):
        a+=p*Q(1,factorial(k+1));b+=p*Q(1,factorial(k+2));p*=z
    rem=R**n/(factorial(n+1)*(1-R/Q(n+2)))
    err=Z(I(-rem,rem),I(-rem,rem))
    return a+err,b+err


def factor_bound(jet,f):
    r,F,rp,Fp,q,T,Cs,gs,gps,h,hp=jet
    x=f-1;z=-Z(x)*F
    if z.abs().hi>=Q('.8'): return None
    U=z.exp();E1,E2=e12(z);C2,C3,C4=Cs
    H=C2+C3*(U+2)+C4*(U**2+2*U+3)
    return ((F**2*(T*E2+E1**2*H)).re*x.sq()).hi


def check_cell(a,b):
    jet=chart(a,b);r,F,rp,Fp,q,T,Cs,gs,gps,h,hp=jet
    mid=(a+b)/2;jm=chart(mid,mid);c,N,L=physical(a,b)
    W=[g.abs().hi for g in gs];W1=sum(j*w for j,w in enumerate(W,1))
    K0=D*W1/(2*c.lo*I(1).exp().lo)
    if K0>=1:return None,0
    m=2-D*N.hi
    if m<=0:return None,0
    alpha=10*r.lo
    if sum(W)*I(-alpha).exp().hi-m*alpha-h.re.lo+r.hi>=0:return None,0
    tol=Q(15) if a<Q('.5') else Q(100) if Q('.55')<a<Q('.76') else Q(40) if a<1 else Q(60)
    cuts=[Q(t) for t in ('0','.005','.02','.05','.1','.2','.4','.6','.8','.9','.96','.985','1.015','1.04','1.1','1.2','1.4','1.8','2.5','4','8','20')]
    stack=list(zip(cuts[:-1],cuts[1:]));best=Q(0);count=0
    du=I(a-mid,b-mid)
    while stack:
        fa,fb=stack.pop();f=I(fa,fb);count+=1;al=f*r/2
        # Exclude distant radii directly, without a calibrated difference.
        w=[v*I(-j*al.lo).exp().hi for j,v in enumerate(W,1)]
        if sum(w)-m*al.lo-h.re.lo+r.hi<=0:continue
        P,Pu,Pf,P1=radial(jet,f)
        ph=P.hi;fac=factor_bound(jet,f)
        if fac is not None:ph=min(ph,fac)
        if ph>0 or ph/D>tol-Q(1):
            fm=(fa+fb)/2;dx=I(fa-fm,fb-fm)
            Pm,_,_,_=radial(jm,I(fm));_,Pum,_,_=radial(jet,I(fm))
            _,_,Pfm,_=radial(jm,f)
            ph=min(ph,(Pm+Pum*du+Pf*dx).hi,(Pm+Pu*du+Pfm*dx).hi)
        if ph<=0:
            K=min(K0,D*al.hi*sum(j*j*v for j,v in enumerate(w,1))/(2*c.lo))
            # A calibrated expression for the first log derivative avoids
            # dependency in g1 near f=1.
            U=qb_at(F,f-1);d1=T*U+sum((j*g*(U**j-U) for j,g in enumerate(Cs,2)),Z(0))
            im=ix(P1.im,d1.im)
            G=(al*(N-c*L.sq()+(2*c*L-im).sq()/(4*c.lo*(1-K)))).hi
            val=ph/D+G
            if val<=tol:
                best=max(best,val);continue
            # Try the centred radial remainder if the crude enclosure was too loose.
            fm=(fa+fb)/2;dx=I(fa-fm,fb-fm)
            Pm,_,_,_=radial(jm,I(fm));_,Pum,_,_=radial(jet,I(fm));_,_,Pfm,_=radial(jm,f)
            ph=min(ph,(Pm+Pum*du+Pf*dx).hi,(Pm+Pu*du+Pfm*dx).hi)
            val=ph/D+G
            if val<=tol:
                best=max(best,val);continue
        if fb-fa<=Q('.00025'):return None,count
        fm=(fa+fb)/2;stack.extend([(fa,fm),(fm,fb)])
    return best,count


def core_cell(j,n):
    a,b=Q('1.45')*j/n,Q('1.45')*(j+1)/n;stack=[(a,b)]
    total=Q(0);count=0;nb=0
    while stack:
        a,b=stack.pop();v,k=check_cell(a,b);count+=k
        if v is None:
            check(b-a>Q('.000025'),f'finite core floor at {float(a)}--{float(b)}')
            mid=(a+b)/2;stack.extend([(a,mid),(mid,b)])
        else:
            nb+=1;w=(I(2)/PI*(s_of_u(I(b))-s_of_u(I(a)))).hi
            t=total+w*v;total=round_iv(t,t)[1]
    return total,count,nb


def core_bounds(workers=1):
    _certify_pi();check(Q(12)/(2*PI*(2-12*D)).lo<1,'physical u shift at most Delta')
    b=(XI.sq()-I(0,3*D/4)).sqrt()
    sh,ch=(PI*I(b.lo)).sinh_cosh();check((PI*sh*ch/(4*I(b.lo))).lo>Q('3.89'),'A derivative lower')
    sh,ch=(PI*I(b.hi)).sinh_cosh();check((PI*sh*ch/(4*I(b.hi))).hi<4,'A derivative upper')
    n=300;total=Q(0);count=nb=0
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,(v,k,m) in enumerate(pool.map(partial(core_cell,n=n),range(n))):
            t=total+v;total=round_iv(t,t)[1];count+=k;nb+=m
            if j%25==0:print('core progress',j,nb,count,float(total),flush=True)
    print('core total',nb,count,float(total),flush=True)
    check(total<Q('8.4'),'finite core cost <8.4')
    print('PASS M4_pf unregularised finite edge: D_e <8.4, 0<Delta<=.0038, 0<=delta<=Delta')
    return Q('8.4')

if __name__=='__main__':
    import os
    core_bounds(int(os.environ.get('CERT_PROCS','4')))
