#!/usr/bin/env python3
"""Exact-rational certificate for Lemma K8 of comb_estimates.tex (cmb:K8).

Checks, in exact rational arithmetic (fractions.Fraction; no floating point, sampling,
sympy or interval library), every displayed constant of the four-interval proof of
sup_{x>xi*} v*rho_inf(x; 3/4) < 0.55: the pi and xi* enclosures, the F'(v_0), coth and T
bounds at the interval ends, and the interval bounds < 0.40, < 0.501, < 0.5495, < 0.541.
Also rechecks mu_4 > 0.700 (Lemma A_II) and the Region-II margin
0.99 * 0.700 - 0.55 * 1.02 >= 0.13.
"""
from fractions import Fraction as Q
from math import factorial


def require(cond, msg):
    if not cond:
        raise SystemExit('FAIL: ' + msg)


# Certify pi via Machin's identity: pi = 16 atan(1/5) - 4 atan(1/239)
def atan_interval(q, terms=18):
    totals = []
    s = Q(0)
    for k in range(terms + 1):
        s += (-1) ** k * q ** (2 * k + 1) / Q(2 * k + 1)
        totals.append(s)
    return min(totals[-2:]), max(totals[-2:])

a5, b5 = atan_interval(Q(1, 5))
a239, b239 = atan_interval(Q(1, 239))
machin_lo, machin_hi = 16 * a5 - 4 * b239, 16 * b5 - 4 * a239
pl = Q(3141592653589793, 10 ** 15)
pu = Q(3141592653589794, 10 ** 15)
require(machin_lo > pl and machin_hi < pu, 'machin_lo > pl and machin_hi < pu')
print("PASS: rational pi enclosure")

def exp_bounds(x):
    require(0 <= x < 10, '0 <= x < 10')
    N = 70
    terms = [x ** k / factorial(k) for k in range(N + 2)]
    lo = sum(terms[:N + 1], Q(0))
    return lo, lo + terms[N + 1] / (1 - x / Q(N + 2))

def sinh_bounds(x):
    a, b = exp_bounds(x)
    return (a - 1 / a) / 2, (b - 1 / b) / 2

def cosh_lo(x):
    a, _ = exp_bounds(x)
    return (a + 1 / a) / 2

def tanh_hi(x):
    _, b = exp_bounds(2 * x)
    return (b - 1) / (b + 1)

def coth_hi(x):
    a, _ = exp_bounds(2 * x)
    return (a + 1) / (a - 1)

# 1. Enclosure of xi* = arcsinh(1)/pi
xiL, xiU = Q(28, 100), Q(281, 1000)
require(sinh_bounds(pu * xiL)[1] < 1 < sinh_bounds(pl * xiU)[0], 'sinh_bounds(pu * xiL)[1] < 1 < sinh_bounds(pl * xiU)[0]')
print("PASS: 0.28 < xi* < 0.281")

# 2. Check the 4 intervals for v*rho_inf(x; 3/4):
#    Recall v*rho_inf(x; 3/4) <= (1/2) * (1 + 1/(4 a^2))^(1/4) * F'(a)^(-1/2) * coth(pi a/2) * T(b)^(3/2)
#    Taking 4th power:
#    (v*rho_inf)^4 <= (1/16) * (1 + 1/(4 a^2)) * (F'(a)^2)^(-1) * coth(pi a/2)^4 * T(b)^6

# Interval 1: (xi*, 1/2] (exact same as Lemma A_II)
F2_half_lo = 1 - Q(2) / cosh_lo(pl / 2) ** 2
require(F2_half_lo > Q(68, 100) > 3 * (Q(1, 2) - xiL), 'F2_half_lo > Q(68, 100) > 3 * (Q(1, 2) - xiL)')
require(Q(1415, 1000) ** 2 > 2, 'Q(1415, 1000) ** 2 > 2')
Csmall4 = Q(1, 48) * (1 + 1 / (4 * xiL ** 2)) * (1 + Q(1415, 1000)) ** 4 * (pu / 2) ** 6
require(Csmall4 < Q(26, 10) ** 4, 'Csmall4 < Q(26, 10) ** 4')
require(Q(26, 10) ** 4 * Q(22, 100) ** 5 < Q(4, 10) ** 4, 'Q(26, 10) ** 4 * Q(22, 100) ** 5 < Q(4, 10) ** 4')
print("PASS: Interval 1 (xi*, 1/2]: v*rho_inf < 0.40")

# Helper for [a, b] with a >= 1/2
def check_interval(name, a, b, target, F_lo_val, coth_hi_val, T_hi_val=None):
    F2_lo = 1 - Q(2) / cosh_lo(pl * a) ** 2
    require(F2_lo > F_lo_val ** 2, f"{name}: F' lower bound failed")
    require(coth_hi(pl * a / 2) < coth_hi_val, f"{name}: coth upper bound failed")
    if b is not None:
        T_hi = tanh_hi(pu * (b - xiL) / 2) * tanh_hi(pu * (b + xiU) / 2)
        require(T_hi < T_hi_val, f"{name}: T upper bound failed")
        T6 = T_hi_val ** 6
    else:
        T6 = Q(1)
    ub4 = Q(1, 16) * (1 + 1 / (4 * a ** 2)) * (F_lo_val ** (-2)) * (coth_hi_val ** 4) * T6
    require(ub4 < target ** 4, f"{name}: target bound failed (ub4={float(ub4)**0.25})")
    print(f"PASS: {name}: v*rho_inf < {float(target):.4f} (certified ub <= {float(ub4)**0.25:.6f})")

# Interval 2: [1/2, 4/5]
check_interval("Interval 2 [1/2, 4/5]", Q(1, 2), Q(4, 5), Q(501, 1000),
               F_lo_val=Q(824, 1000), coth_hi_val=Q(1525, 1000), T_hi_val=Q(631, 1000))

# Interval 3: [4/5, 5/4]
check_interval("Interval 3 [4/5, 5/4]", Q(4, 5), Q(5, 4), Q(5495, 10000),
               F_lo_val=Q(973, 1000), coth_hi_val=Q(1177, 1000), T_hi_val=Q(896, 1000))

# Interval 4: [5/4, inf)
check_interval("Interval 4 [5/4, inf)", Q(5, 4), None, Q(541, 1000),
               F_lo_val=Q(998, 1000), coth_hi_val=Q(1041, 1000), T_hi_val=None)

# 3. Verify mu_4 > 0.700 (exact same as certify_upper_analytic_substitutes.py)
product = Q(1, 4)
for i in range(-3, 5):
    product *= i * i + Q(1, 16)
product *= Q(2, 9) ** 9 * Q(2, 7) ** 7
mu4_lo = product * sum((Q(16) ** k / factorial(k) for k in range(30)), Q(0))
require(mu4_lo > Q(7, 10), 'mu4_lo > Q(7, 10)')
print(f"PASS: mu_4 > 0.700 (lower bound {float(mu4_lo):.6f})")

# 4. Region-II margin >= 0.13 for c large:
#    With (1-o(1)) >= 0.995^3 and (1+o(1)) <= 1.01 (both tend to 1 as c -> inf):
margin = Q(995, 1000) ** 3 * Q(7, 10) - Q(55, 100) * Q(101, 100)
require(margin >= Q(13, 100), 'margin >= Q(13, 100)')
print(f"PASS: Region-II margin 0.995^3 * 0.700 - 0.550 * 1.01 = {float(margin):.6f} >= 0.13")

# Also check with 0.99 * 0.700 - 0.55 * 1.02 >= 0.132 >= 0.13
margin2 = Q(99, 100) * Q(7, 10) - Q(55, 100) * Q(102, 100)
require(margin2 >= Q(13, 100), 'margin2 >= Q(13, 100)')
print(f"PASS: Region-II margin 0.99 * 0.700 - 0.550 * 1.02 = {float(margin2):.6f} >= 0.13")

print("ALL EXACT CHECKS PASS")
