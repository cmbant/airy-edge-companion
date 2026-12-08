"""Independent diagnostics for paper/upper_transfer.tex (FW-M, FW-SD; merged from the former a research note).

These checks verify exact transform identities, the source's *correct*
saddle ratio formula, and elementary macroscopic pair monotonicity.
They are not a certification of the paper's finite-c Region-II estimates.
"""
import mpmath as mp
mp.mp.dps=45
xi=mp.asinh(1)/mp.pi

def rho_b(x):
    v=mp.acosh(mp.sinh(mp.pi*x))/mp.pi
    Fp=mp.sqrt(mp.sinh(mp.pi*x)**2-1)/mp.cosh(mp.pi*x)
    b=mp.sqrt(v*v+mp.mpf('0.25'))
    T=mp.tanh(mp.pi*(x-xi)/2)*mp.tanh(mp.pi*(x+xi)/2)
    rho=mp.mpf('0.5')*mp.sqrt(b/(x*Fp))*mp.coth(mp.pi*x/2)*T**mp.mpf('1.5')
    return float(rho),float(b/x)

def check_gaussian():
    beta=mp.mpf('1.37'); t=mp.mpf('0.73')
    for w in range(1,9):
        target=beta**(-w)*mp.exp(-2*mp.pi*t/beta)
        raised=(-1)**(w-1)*mp.diff(
            lambda v:beta**-1*mp.exp(-2*mp.pi*v/beta),t,w-1)/(2*mp.pi)**(w-1)
        assert abs((raised-target)/target)<mp.mpf('1e-32')
    print('PASS: H_w=(-D)^(w-1)H_1 on Gaussian core, w=1...8')

def check_bessel_kernel():
    x=mp.mpf('0.8'); b=mp.mpc('0.63','0.5'); c=mp.mpf('7.4'); t=c*x*x/3
    z=lambda y:4*mp.pi*b*mp.sqrt(c*y/3)
    for p in range(6):
        lhs=(-1)**p*mp.diff(lambda y:mp.hankel1(0,z(y)),t,p)/(2*mp.pi)**p
        rhs=(b/x)**p*mp.hankel1(p,z(t))
        assert abs(lhs-rhs)/max(1,abs(rhs))<mp.mpf('1e-32')
    print('PASS: (-D)^p H_0=(b/x)^p H_p through p=5')

def check_amp():
    xs=[float(xi)+1e-6]+[float(xi)+j*.001 for j in range(1,250)]
    xs +=[j/100 for j in range(54,2001)]+[50,100]
    for p in (0,1,2,3,4,8,16):
        vals=[(rho_b(mp.mpf(x))[0]*rho_b(mp.mpf(x))[1]**p,x)
              for x in xs if x>float(xi)]
        M,xM=max(vals)
        print(f'amp p={p:2d}: grid max={M:.8f} at x={xM:.4f}; x=100 -> '
              f'{rho_b(mp.mpf(100))[0]*rho_b(mp.mpf(100))[1]**p:.8f}')
        if p==0:assert abs(M-0.503658)<1e-4
    print('PASS: corrected source amplitude (tanh PRODUCT)')

def check_macroscopic_boost():
    """Test the FULL reflected T_zeta, not a single tanh factor."""
    def F(y,e):
        return (mp.cosh(mp.pi*y)-mp.cos(mp.pi*e))/(mp.cosh(mp.pi*y)+mp.cos(mp.pi*e))
    def T(x,chi,e):
        z=chi+1j*e
        return (mp.cosh(mp.pi*x)-mp.cosh(mp.pi*z))/(mp.cosh(mp.pi*x)+mp.cosh(mp.pi*z))
    # Test exact identity including the often-forgotten reflected x+chi factor.
    for x,chi,e in (('0.1','0.7','0.03'),('0.7','0.7','0.04'),
                    ('2','0.7','0.12'),('1.6','1.2','0.01')):
        x,chi,e=map(mp.mpf,(x,chi,e))
        actual=abs(T(x,chi,e))**2
        corrected=F(x-chi,e)*F(x+chi,e)
        assert abs(actual-corrected)<mp.mpf('1e-40'),(x,chi,e,actual,corrected)
    # The old single-factor identity is demonstrably false.
    assert abs(abs(T(mp.mpf('.1'),mp.mpf('.7'),mp.mpf('.03')))**2
               -F(mp.mpf('.1')-mp.mpf('.7'),mp.mpf('.03')))>mp.mpf('.1')
    print('PASS: exact reflected Blaschke modulus and failure of one-factor shortcut')

    # Test the sharp leading nearest-hole factor for detuning H*ell versus ell/4.
    chi=mp.mpf('.8'); ell=mp.mpf('1e-5')
    for H in (mp.mpf('.25'),mp.mpf('.5'),mp.mpf(1),mp.mpf(2),mp.mpf(4)):
        vals=[]
        for y in (-mp.mpf('.5'),-mp.mpf('.25'),mp.mpf(0),
                   mp.mpf('.25'),mp.mpf('.5')):
            x=chi+y*ell
            observed=abs(T(x,chi,H*ell))**2/abs(T(x,chi,ell/4))**2
            model=(y*y+H*H)/(y*y+mp.mpf(1)/16)
            assert abs(observed/model-1)<mp.mpf('1e-7'),(H,y,observed,model)
            vals.append(observed)
        expected=mp.mpf(16)/5*(H*H+mp.mpf(1)/4)
        assert abs(min(vals)/expected-1)<mp.mpf('1e-7')
        print('H=',mp.nstr(H,3),'observed min=',mp.nstr(min(vals),9),
              'asymptotic min=',mp.nstr(expected,9))
    print('PASS: full T_zeta nearest-hole gain and asymptotic constant 16/5')

if __name__=='__main__':
    check_gaussian();check_bessel_kernel();check_amp();check_macroscopic_boost()
