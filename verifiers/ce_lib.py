"""Helpers for the vanishing-at-origin constructions of general_theorems.tex §7.8 (A_- and Cohn-Elkies).

Seeds are combinations alpha(-f_1) + beta g_1 + gamma g_1' of the rational-Airy basis, handled through the three basis
seeds -f_1, -f_1 - g_1, -f_1 + g_1' of u1c_attainment_lib (everything is linear in the seed).  W_combo evaluates the
smoothed multiplier W_X(x + iy) = M_psi(x + iy) F~_X(i c_s (x + iy)); L_main_dual splits the sigma = 0 evaluator into
main-term and dual-term lifts; lobe_density evaluates (f rho_0)(c xi) for xi < 1/pi^2 exactly on the vertical line
through the real saddle sigma_+(xi) (normalised by exp(c Phi(sigma_+))), where the sigma = 0 rule cannot resolve
exponentially small values.  Not a verifier."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u1c_attainment_lib import *  # noqa: F401,F403
from scipy import optimize
Abasis = [make_one_level_seed(0.0,0.0), make_one_level_seed(1.0,0.0), make_one_level_seed(0.0,1.0)]  # -f1, -f1-g1, -f1+g1'
def coeffs(alpha,beta,gamma):   # alpha(-f1)+beta g1+gamma g1'  ->  coefficients on A,B,C
    return np.array([alpha+beta-gamma, -beta, gamma])
def Ft_basis(x, y):
    """F~_seed(i c_s (x+iy)) for the three basis seeds; x>0 scalar, y array."""
    y=np.atleast_1d(np.asarray(y,float)); out=np.zeros((3,len(y)),complex)
    neg=y<=0
    for i,sd in enumerate(Abasis):
        if np.any(neg): out[i,neg]=sd.eval_Ftilde_right_line(C_SCALE*x, -C_SCALE*y[neg], n_gl=96)
        if np.any(~neg): out[i,~neg]=np.conj(sd.eval_Ftilde_right_line(C_SCALE*x, C_SCALE*y[~neg], n_gl=96))
    return out
def W_combo(co, d0, x, y, m=6):
    F=Ft_basis(x,y); return eval_M_psi(x+1j*np.atleast_1d(y), d0, m)*(co@F)
def gfun(z):
    z=np.asarray(z,complex); w=np.pi*z/2
    return np.where(np.abs(w)<1e-4, w**2/3+7*w**4/90, np.log(np.tan(w)/np.where(np.abs(w)<1e-4,1,w)))
GL,GW=np.polynomial.legendre.leggauss(60); GX=0.5*(GL+1); GW=0.5*GW
def S0(z):
    """S~_0(z) = int_0^z g.  The log singularity of g at t = 1 is removed analytically: g(t) + log(1 - t) is
    smooth there, and int_0^z log(1 - t) dt = -(1 - z) log(1 - z) - z.  (Plain Gauss-Legendre on g loses ~1e-6 at
    z = 0.999, which c amplifies.)"""
    z=np.atleast_1d(np.asarray(z,complex)); out=np.empty(len(z),complex)
    for i,zz in enumerate(z):
        t=GX*zz
        out[i]=np.sum(GW*(gfun(t)+np.log(1-t)))*zz-(-(1-zz)*np.log(1-zz)-zz)
    return out
def gprime(s): return (np.pi/2)*(1/(np.sin(np.pi*s/2)*np.cos(np.pi*s/2))-2/(np.pi*s))
def lobe_density(c, xi, coS, coD, d0, nt=600, span=14.0):
    """(f rho_0)(c xi) for multiplier W_S(zeta/e)+W_D((1-zeta)/e) on Re zeta = sigma_+ (real saddle), normalised by exp(c Phi(sigma_+))."""
    L=np.log(np.pi**2*xi); s=-L
    sig=optimize.brentq(lambda x: np.real(gfun(x))-s, 1e-9, 0.999999)
    wid=(c*gprime(sig))**-0.5
    tau=np.linspace(-span*wid, span*wid, nt); dtau=tau[1]-tau[0]
    zeta=sig+1j*tau; c13=c**(1/3)
    Phi0=np.real(S0(sig)[0])+sig*L
    ex=c*(S0(zeta)+zeta*L-Phi0)
    pref=(1-zeta)**-0.5*np.exp(eval_B_binet(c*(1-zeta))-eval_B_binet(c))
    WS=W_combo(coS,d0,c13*sig, c13*tau)
    WD=W_combo(coD,d0,c13*(1-sig), -c13*tau)
    val=np.sum(pref*np.exp(ex)*(WS+WD))*dtau/(2*np.pi*xi)
    lead=(1-sig)**-0.5*np.exp(eval_B_binet(c*(1-sig))-eval_B_binet(c))*np.real(WS[nt//2]+WD[nt//2])*np.sqrt(2*np.pi/(c*gprime(sig)))/(2*np.pi*xi)
    return np.real(val), np.imag(val), lead, sig, np.real(WS[nt//2]), np.real(WD[nt//2])

BETAS=np.array([1.0,1.0,2.0])
def combo_seed(co):
    co=np.asarray(co,float)
    def eval_R(u):
        rs=[s.eval_R(u) for s in Abasis]
        return tuple(sum(co[i]*rs[i][j] for i in range(3)) for j in range(3))
    def eval_F(u):
        return sum(co[i]*Abasis[i].eval_F(u) for i in range(3))
    return RationalAirySeed(eval_R, eval_F, beta_inf=float(co@BETAS), R0=5.0)
def L_main_dual(c, xis, co, d0, vmax=100.0):
    sd=combo_seed(co); pr=build_Ftilde_t_spline(sd, vmax)
    ep=eval_fc_rho0_accurate(c, xis, sd, d0, m=6, precomp=pr, eig=+1)
    em=eval_fc_rho0_accurate(c, xis, sd, d0, m=6, precomp=pr, eig=-1)
    return 0.5*(ep+em), 0.5*(ep-em)
