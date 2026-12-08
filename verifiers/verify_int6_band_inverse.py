"""Finite exact and numerical regressions for INT-5A and INT-5C.

These tests are not a proof of the Poincare identity or the asymptotic theorem.
"""
from fractions import Fraction as F
from math import factorial, comb


def mul_linear(p, a, b):
    out = [F(0)] * (len(p) + 1)
    for j, v in enumerate(p):
        out[j] += a * v
        out[j + 1] += b * v
    return out


def buffer_poly(m, i, y):
    # Lagrange coefficient at y for nodes (j+theta)/m, as a polynomial in theta.
    p = [F(1)]
    for j in range(m):
        if j != i:
            p = mul_linear(p, (m*y-j)/F(i-j), -F(1, i-j))
    return p


def moment(m, i, y, r):
    p = buffer_poly(m, i, y)
    for _ in range(r):
        p = mul_linear(p, F(i, m), F(1, m))
    return sum(v/F(j+1) for j, v in enumerate(p))


for m in range(1, 9):
    for y in (F(-1), F(-2, 3), F(0)):
        for r in range(m):
            assert sum(moment(m, i, y, r) for i in range(m)) == y**r
        for theta in (F(0), F(1, 3), F(1)):
            weights = [sum(v*theta**j for j, v in enumerate(buffer_poly(m, i, y)))
                       for i in range(m)]
            assert sum(map(abs, weights)) <= F((4*m)**(m-1), factorial(m-1))
# Negative control: the first uncancelled moment need not match.
assert sum(moment(3, i, F(-1), 3) for i in range(3)) != -1
print("PASS averaged interpolation: exact moments through m-1, m=1..8; extrapolation bound; negative control")
# Even-binomial coefficient bound used for the cosine-product tail.
for n in range(21):
    for a, b in ((1, 2), (3, 0), (2, 7)):
        assert sum(comb(2*n, 2*r)*a**(2*r)*b**(2*n-2*r)
                   for r in range(n+1)) <= (a+b)**(2*n)
print("PASS cosine-product coefficient majorant: exact integer regressions")
# Numerical cross-check of actual coset periodisation against the unfolded
# Fourier--Laplace density. Compute phases independently on the two sides.
import numpy as np
from scipy.integrate import quad
from math import sqrt, pi, exp, cos, gcd

y = 0.7
x = (np.arange(512) + 0.5) / 512
ns = np.arange(-1000, 1001)
for j0 in (-1, 0, 1):
    e0, e1 = abs(j0), abs(j0) + 0.75
    for c in (1, 2, 3):
        # Direct sum over bottom rows (c, d+cn), evaluated at x+iy.
        F = np.zeros_like(x, dtype=complex)
        for d in range(c):
            if gcd(c, d) != 1:
                continue
            inv = pow(d, -1, c) if c > 1 else 0
            u = x[:, None] + ns[None, :] + d/c
            Y = y/(c*c*(u*u + y*y))
            X = inv/c - u/(c*c*(u*u + y*y))
            seed = np.sqrt(Y)*np.exp(2j*pi*j0*X)*np.exp(-2*pi*Y*e0)
            F += np.sum(seed*(-np.expm1(-2*pi*Y*(e1-e0))), axis=1)
        for j in (-2, -1, 0, 1, 2):
            lhs = np.mean(F*np.exp(-2j*pi*j*x))
            S = sum(np.exp(2j*pi*(j0*(pow(d, -1, c) if c > 1 else 0)+j*d)/c)
                    for d in range(c) if gcd(c, d) == 1)

            def integrand(s):
                E = abs(j) + s*s

                def kernel(Ep):
                    return (cos(2*pi/c*sqrt((E+j)*(Ep+j0))) *
                            cos(2*pi/c*sqrt((E-j)*(Ep-j0))))

                if s == 0 and j == 0:
                    return 0
                return exp(-2*pi*y*E)*4*(kernel(e0)-kernel(e1))/sqrt(2*abs(j)+s*s)

            rhs = S*sqrt(y)/c*quad(integrand, 0, 7, epsabs=1e-11)[0]
            assert abs(lhs-rhs) < 5e-6, (j0, c, j, lhs, rhs)
print("PASS independent numerical periodisation/unfolding: 45 cases, c=1,2,3, J0=-1,0,1, J=-2..2, chiral source endpoints and scalar origin")
print("ALL_CHECKS_PASSED")
