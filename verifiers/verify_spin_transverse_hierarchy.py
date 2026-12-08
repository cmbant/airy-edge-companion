"""SD-AG: exact transverse row, Bessel primitive and moment-recursion checks.

These are algebraic regressions, not a check of the comb estimates, signed
pairing convergence or the analytic spectral rigidity argument.
"""
from fractions import Fraction as F
from math import comb, factorial
import sympy as s

r, q, t, j = s.symbols('r q t j')
smax = 10
cosh = sum(r**i / s.factorial(i) for i in range(2, smax + 1, 2))
sinh = sum(r**i / s.factorial(i) for i in range(1, smax + 1, 2))
# Independent derivative recurrence: differentiate exp[-q(t cosh r+j sinh r)].
P = [s.Integer(1)]
for k in range(1, smax + 1):
    P.append(s.expand(-q * sum(comb(k-1, h) * (j if h % 2 == 0 else t)
                              * P[k-1-h] for h in range(k))))
    reconstructed = 0
    for e in range(k//2 + 1):
        for l in range(k-2*e + 1):
            c = (-1)**e * s.factorial(k) / (s.factorial(e)*s.factorial(l))
            c *= s.expand(cosh**e * sinh**l).coeff(r, k)
            if c == 0:
                continue
            p = k-e-l
            assert l % 2 == k % 2 and p >= 0
            assert p == 0 if (e, l) == (0, k) else p > 0 and l < k
            if 2*e+l == k:
                assert c == (-1)**e * s.factorial(k)/(2**e*s.factorial(e)*s.factorial(l))
            reconstructed += c * q**(-p) * t**e * j**l
    assert s.expand(P[k]/(-q)**k-reconstructed) == 0
# Under b -> 1/b, r -> -r the normalised derivative has weight w+2k.
b = s.symbols('b', positive=True)
for k in range(smax+1):
    for w in (1, 3):
        p_inv = P[k].subs(q, 1/b)
        lhs = b**(-w)*p_inv.subs(j, -j)/(-b)**k
        rhs = (-1)**k*b**(-w-2*k)*p_inv/(-1/b)**k
        assert s.expand(lhs-rhs) == 0
print('PASS: independent transverse derivative recurrence, crossing parity and boundary coefficients (k=1..10)')

# Integrated Bessel kernel: coefficient of s^(h+w-1) t^h on both sides,
# with the common (2 pi)^(2h+w-p-1) removed. Beta integral is exact.
for w in range(1, 14):
    for p in range(w):
        for h in range(12):
            d = h+w-p-1
            lower = F((-1)**h, factorial(h)*factorial(d))
            beta = F(factorial(d), factorial(d+p))
            upper = F((-1)**h, factorial(h)*factorial(h+w-1))
            assert lower*beta == upper
print('PASS: integrated Bessel identity, coefficients (w=1..13, 0<=p<w, h=0..11)')

# Universal factor from (a-r)^m, inverse-Laplace powers and Bessel ratio:
# factor pi^(-m) x^(3m) out of the leading source and endpoint term.
for m in range(9):
    assert F(8**m, 24**m) == F(1, 3**m)
# Set s_*=1 by homogeneity. Solve the triangular recurrence, not the
# Gaussian generating function, then compare to independently known moments.
mom = [F(1)]
for k in range(1, 19):
    rhs = F(1, 2**(k//2)*factorial(k//2)) if k % 2 == 0 else F(0)
    rhs -= sum(F((-1)**e, 2**e*factorial(e)*factorial(k-2*e))*mom[k-2*e]
               for e in range(1, k//2+1))
    mom.append(rhs*factorial(k))
    expected = F(factorial(k), factorial(k//2)) if k % 2 == 0 else 0
    assert mom[k] == expected
print('PASS: leading source multiplier and Gaussian moment recursion (k=0..18)')
