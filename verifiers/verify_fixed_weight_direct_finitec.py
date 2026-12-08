"""Finite-c spot-grid diagnostic for direct order-w comb (not a certificate).

Uses the Blaschke geometry and outgoing Hankel edge integral of
explore_upper_comb.py, with exact order change:
  H_w h0 = (-D_t)^(w-1) H_1 h0
and outgoing kernel multiplier (b/x)^p H_p^(1).
Not a substitute for the source's interval-arithmetic certificates.
"""
import sys
import numpy as np
from scipy.special import hankel1e
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline

XI=np.arcsinh(1.)/np.pi
A1=-2.338107410459767

def rho_r(r):
    d=np.pi*r*r
    zm1=(np.cosh(d)-1)+np.sqrt(2)*np.sinh(d)
    z=1+zm1
    return 4/(3*np.pi)*np.log(z+np.sqrt(zm1*(z+1)))

_R=np.linspace(0,np.sqrt(10),200001)
_I=cumulative_simpson(rho_r(_R)*2*_R,x=_R,initial=0)
_spl=CubicSpline(_R,_I)

def chi_of_count(cnt,c):
    Nv=np.atleast_1d(cnt)/c
    r=np.interp(Nv,.5*_I,_R)
    for _ in range(12):
        mask=r>0
        r[mask]-=(.5*_spl(r[mask])-Nv[mask])/(rho_r(r[mask])*r[mask])
    return XI+r*r

class Comb:
    def __init__(self,c,d=.45,etaup=.25,xmax=4.4,dv=.0006,
                 bump_eta=None,bump_range=(.32,1.5)):
        self.c=c
        nmax=int(c*.5*_spl(np.sqrt(xmax-XI)))+2
        k=np.arange(1,nmax+2)
        cnt=k.astype(float)-.25
        cnt[0]=(2/(3*np.pi))*abs(A1-d)**1.5
        chi=chi_of_count(cnt,c)
        self.first=chi[0]
        self.chi=chi[1:-1]
        gap=chi[2:]-chi[1:-1]
        self.eps=etaup*gap
        if bump_eta is not None:
            m=(self.chi>=bump_range[0])&(self.chi<=bump_range[1])
            self.eps[m]=bump_eta*gap[m]
        self.s2=np.sin(np.pi*self.eps/2)**2
        v=(np.arange(int(4/dv))+.5)*dv
        self.v=v
        self.dv=dv
        th=np.pi-2*np.arctan(np.sinh(np.pi*v)/np.cosh(np.pi*self.first))
        ReC=np.cosh(np.pi*self.chi)*np.cos(np.pi*self.eps)
        ImC=np.sinh(np.pi*self.chi)*np.sin(np.pi*self.eps)
        C2=ReC**2+ImC**2
        for i in range(0,len(v),200):
            ss=np.sinh(np.pi*v[i:i+200,None])
            th[i:i+200]+=2*np.arctan2(
                -2*ss*ReC[None,:],C2[None,:]-ss*ss).sum(1)
        B=np.exp(1j*th)
        self.hp=B/np.cosh(np.pi*(v+.5j)/2)**2
        self.hm=np.conj(B)/np.cosh(np.pi*(-v+.5j)/2)**2

    def h0_edge_scaled(self,x):
        x=np.atleast_1d(x).astype(float)
        tf=np.tanh(np.pi*(x-self.first)/2)*np.tanh(np.pi*(x+self.first)/2)
        out=np.log(np.abs(tf)+1e-300)
        for i in range(0,len(x),150):
            xx=x[i:i+150,None]
            tot=np.zeros(len(xx))
            for sg in (-1,1):
                A=np.pi*(xx-sg*self.chi[None,:])/2
                sh=np.sinh(np.minimum(abs(A),300))**2
                den=1+sh-self.s2[None,:]
                tot+=np.where(abs(A)>6,
                    np.log1p(-(1-2*self.s2[None,:])/den),
                    np.log(sh+self.s2[None,:])-np.log(den)).sum(1)
            out[i:i+150]+=tot
        return np.sign(tf)/np.cosh(np.pi*x/2)**2*np.exp(
            out+self.c*2*np.pi/3*x)

    def hhat_edge_scaled(self,x,p):
        kx=4*np.pi/3*self.c*x
        tot=0j
        for sg,h in ((1,self.hp),(-1,self.hm)):
            v=sg*self.v
            b=v+.5j
            tot+=np.sum(h*(b/x)**p*hankel1e(p,kx*b)
                        *np.exp(1j*kx*v)*b)*self.dv
        return (2*np.pi*self.c/3*tot).real

def report(c=127,bump_eta=None):
    m=Comb(c,bump_eta=bump_eta)
    x=np.concatenate([np.linspace(m.first+.005,.5,30),
                      np.linspace(.5,2.5,45)])
    h=m.h0_edge_scaled(x)
    for p in (0,1,2,3,4,8):
        ht=np.array([m.hhat_edge_scaled(xx,p) for xx in x])
        g=(h-ht)/2
        im=int(np.argmin(g))
        ratios=ht/h
        print(f'c={c} bump={bump_eta} p={p}: '
              f'min g*exp(cL)={g[im]:.6g} x={x[im]:.3f}; '
              f'max hat/h0={np.max(ratios):.5f}; '
              f'g positive at sampled points={np.all(g>0)}',
              flush=True)

if __name__=='__main__':
    c=int(sys.argv[1]) if len(sys.argv)>1 else 127
    report(c,bump_eta=None)
    report(c,bump_eta=.5)
