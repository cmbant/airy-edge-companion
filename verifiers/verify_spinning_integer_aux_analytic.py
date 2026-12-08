#!/usr/bin/env python3
"""Arb-free analytic/exact-rational verification of (K-aux) in Part K.

All comparisons use Fraction arithmetic with rigorous outward elementary
series enclosures; float conversions are used ONLY for printing.
"""
from fractions import Fraction as F
from math import factorial, isqrt

SCALE = 10**11


def floor_rat(x):
    return F(x.numerator * SCALE // x.denominator, SCALE)


def ceil_rat(x):
    return F(-((-x.numerator * SCALE) // x.denominator), SCALE)


def sqrt_bounds(x, scale=SCALE):
    assert x >= 0
    m = isqrt((x.numerator * scale * scale) // x.denominator)
    lo, hi = F(m, scale), F(m + 1, scale)
    assert lo * lo <= x <= hi * hi
    return lo, hi


def atan_small_bounds(t, terms=14):
    assert 0 <= t <= F(1, 2)
    s = sum((-1)**j * t**(2*j+1) / F(2*j+1) for j in range(terms))
    tail = t**(2*terms+1) / F(2*terms+1)
    return floor_rat(min(s, s + tail)), ceil_rat(max(s, s + tail))


def atan_bounds(t):
    # tan(angle/2) = t/(1+sqrt(1+t^2)), so the alternating series
    # is evaluated only at arguments <= sqrt(2)-1 < 1/2.
    assert 0 <= t <= 1
    sl, sh = sqrt_bounds(1 + t*t)
    zl, zh = t / (1 + sh), t / (1 + sl)
    assert zh <= F(1, 2)
    al, _ = atan_small_bounds(zl)
    _, ah = atan_small_bounds(zh)
    return floor_rat(2*al), ceil_rat(2*ah)


def pi_bounds():
    # Machin identity: pi/4 = 4 atan(1/5) - atan(1/239).
    a, b = atan_small_bounds(F(1, 5))
    c, d = atan_small_bounds(F(1, 239))
    return 4*(4*a-d), 4*(4*b-c)


def log_bounds(x, terms=26):
    # log x = 2 atanh ((x-1)/(x+1)), with a positive geometric tail.
    assert 1 <= x <= 3
    t = (x-1)/(x+1)
    assert 0 <= t <= F(1, 2)
    s = 2*sum(t**(2*j+1)/F(2*j+1) for j in range(terms))
    tail = 2*t**(2*terms+1)/((2*terms+1)*(1-t*t))
    return floor_rat(s), ceil_rat(s+tail)


def sinh_bounds(x, terms=7):
    assert 0 <= x <= 1
    s = sum(x**(2*j+1)/factorial(2*j+1) for j in range(terms))
    # The ratio of consecutive omitted terms is < 1/2.
    tail = 2*x**(2*terms+1)/factorial(2*terms+1)
    return s, s+tail


def sin_bounds(x, terms=7):
    assert 0 <= x <= F(1, 2)
    s = sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(terms))
    tail = x**(2*terms+1)/factorial(2*terms+1)
    return (floor_rat(min(s, s+(-1)**terms*tail)),
            ceil_rat(max(s, s+(-1)**terms*tail)))


def cos_bounds(x, terms=7):
    assert 0 <= x <= F(1, 2)
    s = sum((-1)**j*x**(2*j)/factorial(2*j) for j in range(terms))
    tail = x**(2*terms)/factorial(2*terms)
    return (floor_rat(min(s, s+(-1)**terms*tail)),
            ceil_rat(max(s, s+(-1)**terms*tail)))


def asinh_one_bounds():
    sqlo, sqhi = sqrt_bounds(F(2))
    lo, _ = log_bounds(1 + sqlo)
    _, hi = log_bounds(1 + sqhi)
    return lo, hi


def atan_inverse_bounds(x):
    assert x > 0
    if x <= 1:
        al, ah = atan_bounds(x)
        return PI_LO/2-ah, PI_HI/2-al
    return atan_bounds(1/x)


PI_LO, PI_HI = pi_bounds()
AS_LO, AS_HI = asinh_one_bounds()
SQ60_LO, SQ60_HI = sqrt_bounds(F(60))
TH_LO, TH_HI = PI_LO/SQ60_HI, PI_HI/SQ60_LO
SIN_LO, _ = sin_bounds(TH_LO)
_, SIN_HI = sin_bounds(TH_HI)
_, COS_HI = cos_bounds(TH_LO)
COS_LO, _ = cos_bounds(TH_HI)
assert SIN_LO > 0 and COS_LO > 0

_, LOG2_HI = log_bounds(F(2))
_, LOG3_HI = log_bounds(F(3))
GAMMA2_HI = (6*LOG2_HI + 3*LOG3_HI)/4   # 2 gamma = (log 1728)/4
BSTAR_LO, BSTAR_HI = AS_LO/PI_HI, AS_HI/PI_LO
KAPPA_HI = 4*BSTAR_HI**2


def xi_bounds(p, sector):
    shlo, _ = sinh_bounds(p*AS_LO)
    _, shhi = sinh_bounds(p*AS_HI)
    if sector == 'liouville':
        return shlo, shhi
    # Chiral corner: xi <= sqrt(sinh(pi b)^2+sin(theta)^2)/cos(theta).
    return (sqrt_bounds(shlo*shlo + SIN_LO*SIN_LO)[0]/COS_HI,
            sqrt_bounds(shhi*shhi + SIN_HI*SIN_HI)[1]/COS_LO)


def box_margin(i, sector):
    # b in [i b_*/8, (i+1)b_*/8]. The lower coefficient
    # c0=4 pi (b+sqrt(kappa_lo/2-b^2)) is concave in b.
    # The lower coefficient c1=2(1+b/sqrt(kappa_hi/2-b^2))
    # increases in b.
    p, q = F(i, 8), F(i+1, 8)
    # For kappa in [kappa_*-1e-4,kappa_*], c0(b) is bounded
    # below using kappa_lo, whereas c1(b) uses kappa_hi.
    # b+sqrt(kappa_lo/2-b^2) is concave: its minimum is at an endpoint.
    def c0_endpoint(u):
        ell2 = BSTAR_LO**2*(2-u*u)-F(1, 20000)
        assert ell2 > 0
        return 4*PI_LO*(u*BSTAR_LO+sqrt_bounds(ell2)[0])

    c0lo = min(c0_endpoint(p), c0_endpoint(q))
    _, root_hi = sqrt_bounds(2-p*p)
    c1lo = 2*(1+p/root_hi)
    xlo, _ = xi_bounds(p, sector)
    _, xhi = xi_bounds(q, sector)
    angle_lo, angle_hi = atan_inverse_bounds(xhi)
    p0lo = 2*angle_lo/PI_HI
    # J_2(x) >= (2/pi) xlo [1-xhi atan(1/xhi)] when xlo<=x<=xhi.
    # The bracket must be positive for the lower 2/pi enclosure.
    assert 0 < 1-xhi*angle_hi
    j2lo = F(0) if xlo == 0 else (2*xlo/PI_HI)*(1-xhi*angle_hi)
    ehi = KAPPA_HI if sector == 'liouville' else KAPPA_HI-4*(p*BSTAR_LO)**2
    return c0lo*p0lo+c1lo*j2lo-2*PI_HI*ehi-GAMMA2_HI


def main():
    assert F(314159, 100000) < PI_LO < PI_HI < F(314160, 100000)
    assert F(88, 100) < AS_LO < AS_HI < F(89, 100)
    assert F(28, 100) < BSTAR_LO < BSTAR_HI < F(29, 100)
    assert F(3148, 10000) < KAPPA_HI < F(315, 1000)
    zero_margin = (4*PI_LO*sqrt_bounds(2*BSTAR_LO**2-F(1, 20000))[0]
                   -2*PI_HI*KAPPA_HI-GAMMA2_HI)
    assert zero_margin > 1
    # aux_d0 (Lean SpinZAuxEnclosure) on all of [0, xi_*]: d_0(b) = 4 pi (b + sqrt(kappa_lo/2 - b^2))
    # is concave in b (a sum of b and a concave square root of a concave quadratic; paper step
    # "concavity of d_0(b)", Part K auxiliary measure; not re-derived here), so its minimum on
    # [0, xi_*] is at an endpoint. b = 0 is zero_margin above; b = xi_* is checked here with
    # lower bounds for pi and xi_* (xi_* >= BSTAR_LO; kappa_lo/2 - xi_*^2 = 2 xi_*^2 - 1/20000
    # - xi_*^2 >= BSTAR_LO^2 - 1/20000 > 0).
    end_ell2 = BSTAR_LO**2 - F(1, 20000)
    assert end_ell2 > 0
    end_margin = (4*PI_LO*(BSTAR_LO + sqrt_bounds(end_ell2)[0])
                  - 2*PI_HI*KAPPA_HI - GAMMA2_HI)
    assert end_margin > 1
    for sector in ('liouville', 'corner'):
        margins = [box_margin(i, sector) for i in range(8)]
        assert all(v > F(1, 20) for v in margins), sector
        print(sector, 'eight boxes PASS; lower margins:',
              ', '.join(f'{float(v):.5f}' for v in margins))
    print('xi=0 bound >1:', round(float(zero_margin), 5))
    print('b=xi_* endpoint of d_0 bound >1:', round(float(end_margin), 5))
    print('K-aux: all inequalities certified >1/20 using exact rationals, no Arb')


if __name__ == '__main__':
    main()
