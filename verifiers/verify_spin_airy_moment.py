"""SD-AG second-moment regression: exact symbolic source algebra and numerical SD7 control.

This verifies the weight-five anti-intertwining, the Volterra inverse, and
the two Bessel source coefficients, followed by independent angular
integration of the exact Cardy product. It does not verify the analytic
comb estimates, the tail argument, or the Airy rigidity theorem.
"""
import sympy as s
import mpmath as mp
b,a,z,r,t=s.symbols('b a z r t', positive=True)
f=s.Function('f')
A=lambda F:-F/(2*b*b)-s.diff(F,b)/b
S=lambda w,F:b**(-w)*F.subs(b,1/b,simultaneous=True)
assert s.simplify(A(S(1,f(b)))+S(5,A(f(b))))==0
# Exact Volterra Laplace transform, by writing t=r+z.
K=s.integrate((r-z/2)*s.exp(-2*s.pi*b*z),(z,0,s.oo))*s.exp(-2*s.pi*b*r)
assert s.simplify(K-A(s.exp(-2*s.pi*b*r))/(2*s.pi)**2)==0
# Vacuum row and source sign/coefficients.
v=sum(c*s.exp(2*s.pi*(a-i)*b) for i,c in enumerate([1,-2,1]))
B=A(S(1,v))/(2*s.pi)**2
Bexp=sum(c*(b**-3/(8*s.pi**2)+(a-i)*b**-4/(2*s.pi))*s.exp(2*s.pi*(a-i)/b) for i,c in enumerate([1,-2,1]))
assert s.simplify(B-Bexp)==0
Mv=-2*s.exp(2*s.pi*(a-1)*b)
assert s.simplify(S(5,Mv-A(v)/(2*s.pi)**2)-(S(5,Mv)+B))==0
print('PASS: weight-five anti-intertwining, Volterra inverse, reference source coefficients')
# Independent exact Cardy product angular integration on the compact interval.
mp.mp.dps=45
xi=mp.asinh(1)/mp.pi
for n in [48, 480, 4800]:
    aa=mp.mpf(n)/12; tt=n*xi**2/3
    def D(w,i):
        al=aa-i
        return 2*mp.pi*(tt/al)**(mp.mpf(w-1)/2)*mp.besseli(w-1,4*mp.pi*mp.sqrt(al*tt))
    cs=[1,-2,1]
    rho=sum(c*D(1,i) for i,c in enumerate(cs))
    BC=sum(c*D(3,i) for i,c in enumerate(cs))/(8*mp.pi**2)+sum(c*(aa-i)*D(4,i) for i,c in enumerate(cs))/(2*mp.pi)
    MC=2*BC-2*D(5,1)
    def ch(y):
        if y<=0:return mp.mpf('0')
        # cancellation-safe difference
        p=2*mp.pi*mp.sqrt(2*aa*y);q=2*mp.pi*mp.sqrt(2*(aa-2)*y)
        return mp.sqrt(2/y)*2*mp.sinh((p+q)/2)*mp.sinh((p-q)/2)
    # j=tt sin theta, symmetry and stable quadrature near the center.
    def integrand(theta,power):
        jj=tt*mp.sin(theta)
        return (jj**power)*ch((tt+jj)/2)*ch((tt-jj)/2)*tt*mp.cos(theta)/rho
    ref=[mp.quad(lambda theta:integrand(theta,p),[0,mp.mpf('.01'),mp.mpf('.05'),mp.mpf('.2'),mp.pi/2]) for p in [0,2]]
    assert abs(ref[0]-1)<mp.mpf('1e-32')
    assert abs(ref[1]-MC/rho)<mp.mpf('1e-32')*max(1,abs(ref[1]))
    print('PASS: SD7 angular integral n=%s; second moment/n=%s'%(n,mp.nstr(MC/rho/n,15)))
print('Limit:',mp.nstr(2*xi**3/(3*mp.pi),20))
