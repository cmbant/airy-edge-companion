"""One-dimensional certificates for degree <=2 spin multiplier envelopes.

All upper bounds use interval arithmetic. Floating point is used only to
select trial points; their adequacy is verified by the inequalities below.
"""
import math
import cmath
from flint import arb, acb


def square(x):
    if x.contains(0):
        return arb(0).union((abs(x).upper() ** 2).upper())
    return x*x


def trig_max(lams, rho):
    """No angle cells: complete the square on the unit circle."""
    c1 = lams[0]*rho
    if len(lams)==1:
        return abs(c1).upper()
    if len(lams)!=2:
        raise ValueError('degree must be <=2')
    c2 = lams[1]*rho*rho
    a=complex(float(c1.real.mid()),float(c1.imag.mid()))
    b=complex(float(c2.real.mid()),float(c2.imag.mid()))
    a0=acb(a.real,a.imag); b0=acb(b.real,b.imag)
    A,B=abs(a),abs(b)
    err=(abs(c1-a0)+abs(c2-b0)).upper()
    # Candidate multiplier via scalar bisection. The proof does not
    # require this to be the optimal multiplier.
    lo=B+1e-8*(1+A+B); hi=max(lo,B+A/2)
    C=(a*a*b.conjugate()).real
    for _ in range(18):
        t=(lo+hi)/2
        den=t*t-B*B
        if den<=0: break
        n=((t*t+B*B)*A*A+2*t*C)/(4*den*den)
        if n>1: lo=t
        else: hi=t
    mu=arb(hi)
    den=mu*mu-square(abs(b0))
    crude=(abs(c1)+abs(c2)).upper()
    if not den>0 or not mu>abs(b0):
        return crude
    cross=(a0*a0*b0.conjugate()).real
    val=(mu+(mu*square(abs(a0))+cross)/(4*den)+err).upper()
    return val.min(crude).upper()


def slit_envelope(lams,x_hi,D_hi):
    """Exact one-harmonic Cauchy optimum or finite affine envelope.

    Use s>=x^2+D, so f(k)=4*pi*(sqrt(s+k/2)-sqrt(s))
    is a lower bound on the physical penalty.
    """
    pi=arb.pi()
    s=(x_hi*x_hi+D_hi).upper(); X=s.sqrt()
    if len(lams)==1:
        A=abs(lams[0]).upper()
        K=A
        for _ in range(16):
            nxt=(A*(-pi/(s+K/2).sqrt()).exp()).upper()
            K=K.min(nxt).upper()
        # At any global maximizer k>0, k<=K by the stationary
        # equation. On [0,K] the chord radius makes the two endpoints
        # of the convex Cauchy bound equal.
        return (A*(-2*pi/((s+K/2).sqrt()+X)).exp()).upper()
    th0=(pi/X).mid()
    ths=[th0]+[(th0*arb(t)).mid() for t in ('0.9','0.7','0.4')]+[arb(1),arb(0),arb('-0.12').mid(),arb('-0.30').mid(),(-arb(2).log()).mid()]
    lines=[(t,trig_max(lams,(-t).exp()).upper()) for t in ths]
    def val(k):
        pen=2*pi*k/((s+k/2).sqrt()+X)
        return min_upper([(t*k+M-pen).upper() for t,M in lines])
    best=val(arb(0))
    for i,(t,M) in enumerate(lines):
        for u,N in lines[:i]:
            if t==u: continue
            k=(N-M)/(t-u)
            if k.upper()<0: continue
            k=k.max(arb(0))
            best=best.max(val(k))
    # Last affine line has negative slope, so the lower envelope
    # minus the penalty tends to -infinity and decreases on its last segment.
    return best.max(arb(0)).upper()


def min_upper(xs):
    b=xs[0]
    for x in xs[1:]: b=b.min(x)
    return b.upper()


def edge_envelope(lams,u,p,v,D,scaled,tol):
    """Global angular strong concavity, one radial interval variable.

    p+i*v = sqrt((u+i/2)^2+D). For scaled symbols lams are
    coefficients before multiplication by D, and the objective is divided by D.
    Return upper bound and number of radial boxes.
    """
    pi=arb.pi()
    shift=1-2*v
    c=(1-square(shift))/2
    ratio=(square(v)/(square(u)+square(v))).min(arb(1))
    m0=2*(1-square(shift)*ratio)/(1+v*shift)
    m=m0 if scaled else D*m0
    scale=D if scaled else arb(1)
    b=u/c
    W=sum(abs(a).upper() for a in lams).upper()
    W1=sum((i+1)*abs(a).upper() for i,a in enumerate(lams)).upper()
    ce=(c.lower()-scale.upper()*W1/(2*arb(1).exp())).lower()
    if not (ce>0 and m>0):
        raise AssertionError('angular/radial coercivity')
    # For alpha>=top, -m*alpha+W is <= the chosen tail floor.
    floor=arb(-10 if scaled else -1)
    top=((W-floor)/m.lower()).upper()
    # Representative coefficients for trial t, used only to pick a point.
    g=[complex(float(a.real.mid()),float(a.imag.mid())) for a in lams]
    bm,cm,sm=float(b.mid()),float(c.mid()),float(scale.mid())
    def trial(alpha):
        a=float(alpha)
        t=0.0
        for _ in range(12):
            q=cmath.exp(complex(-a,a*(sm*t-bm)))
            t=-sum((j+1)*x*q**(j+1) for j,x in enumerate(g)).imag/(2*cm)
        return arb(t)
    def point(alpha):
        t=trial(alpha)
        q=acb(-alpha,(scale*t-b)*alpha).exp()
        vals=[g*q**(j+1) for j,g in enumerate(lams)]
        P=sum(vals,acb(0)); P1=sum(((j+1)*g for j,g in enumerate(vals)),acb(0))
        value=P.real-alpha*(m+c*scale*square(t))
        residual=P1.imag+2*c*t
        return (value+scale*alpha*square(residual)/(4*ce)).upper()
    def chord(a,z,e0,e1):
        # At the angular maximum, |scale*t| <= scale*W1(a)/(2*c).
        # Hold this t fixed over the whole radial segment. A lower bound
        # on its second derivative gives an upper bound by a quadratic chord.
        Wj=[abs(g).upper()*(-(j+1)*a).exp() for j,g in enumerate(lams)]
        T=(scale.upper()*sum((j+1)*w for j,w in enumerate(Wj))/(2*c.lower())).upper()
        M=((1+square(abs(b).upper()+T))*sum((j+1)**2*w for j,w in enumerate(Wj))).upper()
        B=(M*square(z-a)/2).upper()
        dd=e1-e0
        if abs(dd).lower()>=B:
            return e0.max(e1).upper()
        if not B>0:
            return e0.max(e1).upper()
        # max of e0+(e1-e0+B)*x-B*x^2 over x in [0,1]
        return (e0+square(dd+B)/(4*B)).upper().min((e0.max(e1)+B/4).upper()).upper()
    # Only upper bounds are used for pruning, so a loose trial point
    # cannot invalidate the result. The tolerance is a cost/accuracy choice.
    best=floor.max(sum(a.real for a in lams).upper())
    cuts=[arb(0)]
    for val in ('0.05','0.15','0.3','0.5','0.75','1','1.5','2','3','4','6','9','15','25','50'):
        cut=arb(val).mid()
        if cut<top: cuts.append(cut)
    cuts.append(top)
    vals=[point(a) for a in cuts]
    for val in vals: best=best.max(val)
    stack=[(a,z,va,vz) for a,z,va,vz in zip(cuts[:-1],cuts[1:],vals[:-1],vals[1:])]
    accepted=floor; n=0
    while stack:
        a,z,va,vz=stack.pop(); n+=1
        coarse=(sum(abs(g).upper()*(-(j+1)*a).exp() for j,g in enumerate(lams))-m.lower()*a).upper()
        ub=coarse.min(chord(a,z,va,vz)).upper()
        if ub<=best+tol:
            accepted=accepted.max(ub); continue
        mid=((a+z)/2).mid()
        if not a<mid<z or z-a<arb('0.00001'):
            accepted=accepted.max(ub);best=best.max(ub);continue
        vm=point(mid);best=best.max(vm)
        stack.append((mid,z,vm,vz)); stack.append((a,mid,va,vm))
    return accepted.max(best).upper(),n
