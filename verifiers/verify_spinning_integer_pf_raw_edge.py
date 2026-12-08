#!/usr/bin/env python3
"""Fixed-chord raw edge bound for unregularised M4_pf, u0>=1.45.
No angular optimisation, adaptive radial search or Delta subdivisions.
"""
from verify_spinning_integer_pf_weighted import edge,s_of_u,weighted_bounds
from verify_spinning_integer_pf_slit_secants import D
from verify_spinning_integer_finite_slit import I,Z,Q,PI,check
from verify_spinning_integer_k4_exact_checks import PI_LO,round_iv


def phase_exp(a,b):
    # Periodic reduction keeps the Taylor argument in the certified range.
    n=((b.lo+b.hi)/(2*(PI.lo+PI.hi))+Q(1,2))//1
    return Z(a,b-2*n*PI).exp()


def v_at(u,d):
    X=u.sq()-Q('.25')+d
    M=(X.sq()+u.sq()).sqrt()
    return u/(2*((M+X)/2).sqrt())


def raw_cell(aa,bb):
    gs,h,r,_=edge(aa,bb)
    sha,_=(PI*I(aa)).sinh_cosh()
    ul=((I(1-6*D)).sqrt()*sha).asinh()/PI
    u=I(ul.lo,bb);v=I(v_at(I(ul.lo),D).lo,Q('.5'))
    sh=1-2*v;c=(1-sh.sq())/2;ratio=v.sq()/(u.sq()+v.sq())
    m=2*(1-sh.sq()*ratio)/(1+v*sh);b=u/c
    W=[g.abs().hi for g in gs];W1=sum(j*g for j,g in enumerate(W,1));ee=I(1).exp().lo
    ce=c.lo-D*W1/(2*ee)
    check(ce>0 and m.lo>0,'angular and radial coercivity')
    def point(alpha):
        q=phase_exp(I(-alpha),-alpha*b)
        vals=[g*q**j for j,g in enumerate(gs,1)]
        P=sum(vals,Z(0));P1=sum((j*g for j,g in enumerate(vals,1)),Z(0))
        return (P.re-alpha*m+D*alpha*P1.im.sq()/(4*ce)).hi
    cuts=[Q(j,40) for j in range(41)]+[1+Q(j,10) for j in range(1,31)]+[Q(5),Q(6),Q(8),Q(12)]
    vals=[point(a) for a in cuts];best=max(vals)
    babs=max(abs(b.lo),abs(b.hi))
    for a,z,e0,e1 in zip(cuts[:-1],cuts[1:],vals[:-1],vals[1:]):
        ws=[g*I(-j*a).exp().hi for j,g in enumerate(W,1)]
        T=D*sum(j*w for j,w in enumerate(ws,1))/(2*c.lo)
        M=(1+(babs+T)**2)*sum(j*j*w for j,w in enumerate(ws,1));B=M*(z-a)**2/2
        if abs(e1-e0)>=B:ub=max(e0,e1)
        else:ub=min(max(e0,e1)+B/4,e0+(e1-e0+B)**2/(4*B))
        best=max(best,ub)
    # alpha>=12: penalty m*alpha increases, disk norm decreases.
    tail=sum(g*I(-12*j).exp().hi for j,g in enumerate(W,1))-12*m.lo
    return max(Q(0),max(best,tail)-h.re.lo+r.hi)


def raw_edge_bounds():
    _,tail=weighted_bounds()
    n=100;total=Q(0)
    for j in range(n):
        a,b=Q('1.45')+Q('1.05')*j/n,Q('1.45')+Q('1.05')*(j+1)/n
        cost=raw_cell(a,b);w=(I(2)/PI*(s_of_u(I(b))-s_of_u(I(a)))).hi
        t=total+w*cost;total=round_iv(t,t)[1]
    check(total+tail<Q('.00165'),'raw outer edge')
    print('PASS M4_pf raw outer edge: 100 u-cells, 74 fixed radial chords each')
    print('  integrated cost < .00165*Delta on u0>=1.45; no angle/Delta subdivisions')
    return Q('.00165')

if __name__=='__main__':raw_edge_bounds()
