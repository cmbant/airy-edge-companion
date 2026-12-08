"""Constants of the replay of Hexagon 2611.00174v1 app:E / sec:7 at the comb indices (m, n_1) = (f-1, f-1/4), f >= 1
(modular_bootstrap/paper/upper_transfer.tex section 9; modular_bootstrap/paper/spectral_rigidity.tex section 2).  EXACT-RATIONAL / INTERVAL CERTIFICATE (every PASS line).
# log: certify_upper_appE_constants.txt

The paper writes app:E for (m, k_inf, n_1, eta_0) = (1, 1/4, 7/4, 1/4): first kept site (simple zero) at index f = 2, pairs from k = 3,
integrals from a = 5/2, cells n >= 6.  Our upper construction has f = 1 (Theorem U, U*) and the comparison combs of Theorem Sigma have f >= 1.
This script certifies every explicit constant or range that the replay changes (labels (1)-(11) below), for all f >= 1:

 (1) lem:E-Jend      C_J(f) = (1/2) ((f+3/4)/(f-1/4))^{1/2} <= C_J(1) = sqrt(21)/6 <= 0.77             (paper: 0.65)
 (2) lem:E-detune    C_det(f) = 4[2 zeta(2) + (zeta(2)/(f+1/4))^{1/2}] <= C_det(1) <= 17.8               (paper: 16.6)
 (3) lem:E-farleft(b) k_0 <= max{f+1, ceil(3/4 + (n+3/4)/2.3)} <= n - j  for n >= max{2j+4, f+j+1}     (exact rational check + monotonicity)
 (4) lem:E-farleft(c) (k_0-3/4)/(k_0-7/4) <= 9/5 for k_0 >= f+2, so x - chi_a >= (5/23)(x - xi*)        (paper: 0.37)
 (5) lem:E-farleft(c) explicit bound: 24 e_L <= A1 s^{-3/2} + A2 s^{-1} + A3 s^{-2} + C lambda^{3/2}, (A1, A2, A3) <= (18.7, 4.1, 8.3),
     and 24 e_L <= 6 on every cell n >= 6 (so e_L <= 0.25 there; used only for finiteness, no row 5)
 (6) exponents       2 n_1 theta > 1/2 at theta = 2/5; 1/(4 n_1) < theta < 2/3; tail exponent 2 n_1 - 1 > 0; FK exponent 4 n_1/3 - 1/6 > 1/2
 (7) Region II margins with e_L -> 0:  0.995^3 * 0.699 - 0.504 * 1.1 >= 0.13 (and with the paper's 0.988)
 (8) lem:F-tails far band: 2 n_1 |log|T_{xi*+0.05}(xi*+0.3)|| <= 2.2 n_1
 (9) design geometry of property (P), from rigorous python-flint enclosures of the Airy zeros a_1, a_2 (and a_10, a_11): d_0 = min(|a_1|, |a_1-a_2|)/2 = |a_1-a_2|/2,
     |a_1| - d_0 >= 1.46 (with |a_f| >= |a_1| for every f, the first site stays on the band for |d| < d_0), sigma_1 = (|a_1| + d)/kappa in (0.52, 1.15),
     |a_2|/kappa < 1.4545 < Phi_3 (so (|a_1|+d)/kappa < Phi_3 for d < |a_1-a_2|), and |a_11 - a_10| < d_0 (neighbouring gaps can be below d_0 once f >= 10).
     No uniform-in-f Airy-zero bound is needed: R(D) of spectral_rigidity.tex 2(B) is a maximum over the finitely many sites of the design.
 (10) lem:E-hole-limits index-free: the explicit constant 94 = 16 + 56 log 4 (j = 1) and (E-kappa) n/2 <= n-j-1/4 for n >= 2j+1.
 (11) lem:F-tails: C_up/e^{94/N_1} = 5.0 (1+4 eta_0^2)^2 exp(C_det eta_0^2 + C_J + 2 C_L) <= 85 with (C_det, C_J, C_L) = (17.8, 0.77, 0.25), eta_0 = 1/4
      (finiteness only; the sign of g never depends on it).

Interval arithmetic: mpmath.iv, 50 digits, for (1), (2), (5), (8), (10a), (11); python-flint arb (200 bits, ball arithmetic) for (9).  Items (3), (4), (6), (7)
are exact rational arithmetic (fractions.Fraction); the finite scans over f, n, j in (1'), (2'), (3), (4), (6), (10b) check exact rational statements that are
monotone in f, n or j (the monotonicity is argued in the notes).  Lines marked "context" only print values and decide nothing.
Not certified here: tab:4 rows 3, 7, 8, 9, 10 of the paper (index-free, inherited)."""
import math
from fractions import Fraction as Fr
from mpmath import mp, iv, mpf
from flint import arb, ctx as flint_ctx

mp.dps = 50
iv.dps = 50
flint_ctx.prec = 200
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" " + info if info else ""))


def ipow(x, p):
    """x**p for an interval x > 0 and a rational p, by exp(p log x)."""
    return iv.exp(iv.log(x) * p)


I = iv.mpf


def num(x, k):
    """decimal rendering of an (almost degenerate) interval endpoint"""
    return "%.*g" % (k, float(x.mid))


lam_max = I('0.08')   # lambda_c <= 0.08 (needs lambda * Phi_10 <= 0.3)

# ---------------------------------------------------------------- (1) C_J
cj1 = iv.sqrt(I(21)) / 6
check("(1) C_J(1) = sqrt(21)/6 <= 0.77", cj1.b <= I('0.77').a, "(= %s)" % num(cj1.b, 8))
check("(1') ((f+3/4)/(f-1/4)) <= 7/3 for f = 1..5000 (decreasing in f)",
      all((Fr(4 * f + 3, 4) / Fr(4 * f - 1, 4)) <= Fr(7, 3) for f in range(1, 5001)))

# ---------------------------------------------------------------- (2) C_det
z2 = iv.pi ** 2 / 6
cdet1 = 4 * (2 * z2 + iv.sqrt(I('0.8') * z2))
check("(2) C_det(1) = 4[2 zeta(2) + (0.8 zeta(2))^{1/2}] <= 17.8", cdet1.b <= I('17.8').a, "(= %s)" % num(cdet1.b, 8))
# sum_{k>=f+1} (k-1/4)^{-2} <= 1/(f+1/4): termwise 1/s^2 <= 1/(s-1/2) - 1/(s+1/2) = 1/(s^2-1/4) (s = k-1/4 >= 3/4), then telescoping
check("(2') 1/s^2 <= 1/(s^2 - 1/4) for s = k-1/4, k = 1..20000 and 1/(f+1/4) <= 4/5 for f >= 1",
      all(Fr(1) / (Fr(4 * k - 1, 4) ** 2) <= Fr(1) / (Fr(4 * k - 1, 4) ** 2 - Fr(1, 4)) for k in range(1, 20001))
      and Fr(4, 4 * 1 + 1) <= Fr(4, 5))
print("     (context: sum_{k>=2}(k-1/4)^{-2} = psi'(7/4) = %s <= 1/(5/4) = 0.8)" % mp.nstr(mp.psi(1, mpf(7) / 4), 8))

# ---------------------------------------------------------------- (3) k_0
def k0_bound(n):
    return math.ceil(Fr(3, 4) + (Fr(n) + Fr(3, 4)) * Fr(10, 23))


bad = [(j, n) for j in range(1, 61) for n in range(2 * j + 4, 3000) if k0_bound(n) > n - j]
check("(3) ceil(3/4 + (n+3/4)/2.3) <= n - j for 1 <= j <= 60, 2j+4 <= n < 3000", not bad, "(violations: %s)" % bad[:3])
# monotonicity: n - j - 3/4 - (n+3/4)/2.3 is increasing in n and equals (13/100... ) j(1 - 2/2.3) + 4 - 3/4 - (19/4)/2.3 at n = 2j+4
gap_at_start = lambda j: Fr(j + 4) - Fr(3, 4) - (Fr(2 * j + 4) + Fr(3, 4)) * Fr(10, 23)
check("(3') margin n - j - 3/4 - (n+3/4)/2.3 at n = 2j+4 equals margin(0) + (3/23) j, and it increases with n: positive for all j >= 0",
      gap_at_start(0) > 0 and gap_at_start(1) - gap_at_start(0) == Fr(3, 23), "(margin(0) = %s)" % float(gap_at_start(0)))

# ---------------------------------------------------------------- (4) far-left geometry
ratio_ok = all((Fr(4 * f + 5, 4) / Fr(4 * f + 1, 4)) <= Fr(9, 5) for f in range(1, 5001))
check("(4) (f+5/4)/(f+1/4) <= 9/5 for f >= 1 (decreasing)", ratio_ok)
check("(4') (9/5)/2.3 = 18/23 and 1 - 18/23 = 5/23", Fr(9, 5) / Fr(23, 10) == Fr(18, 23) and 1 - Fr(18, 23) == Fr(5, 23))

# ---------------------------------------------------------------- (5) explicit e_L bound
def Phi(a):  # (a - 1/4)^{2/3}
    return ipow(I(a) - I('0.25'), I(2) / 3)


def varsigma_lower(a):
    P = Phi(a)
    return P * (1 - I('0.14') * lam_max * P)   # (E-sites) with lambda <= 0.08


s32 = varsigma_lower(I('1.5'))
check("(5a) varsigma_{3/2} >= 1.145 (lambda <= 0.08)", s32.a >= I('1.145').b, "(= %s)" % num(s32.b, 8))
s6 = varsigma_lower(6)
check("(5b) varsigma_6 >= 3.09", s6.a >= I('3.09').b, "(= %s)" % num(s6.b, 8))
# monotone in the site index (the derivative of s(1 - 0.14 lambda s) is positive for 0.28 lambda s < 1): so f = 1 is the worst case
check("(5c) varsigma_a increasing in a on lambda * Phi_a <= 0.63: 2*0.14*0.63 < 1", 2 * Fr(14, 100) * Fr(63, 100) < 1)
d_over = I(23) / 5          # 1/(5/23)
sg = I('1.145')
A1 = I(4) / 3 * ipow(I('2.3'), -I(1) / 2) * d_over ** 2                                   # d^{-2}-term of the integral
A2 = I(2) / 3 * d_over / iv.sqrt(sg) + I(4) / 9 * (I('0.95') / I('1.3')) * d_over / sg ** 2   # (log rho)'-terms of integral and of G(f+1/2)
A3 = I(4) / 9 * d_over ** 2 / sg                                                          # d^{-2}-term of G(f+1/2)
check("(5d) A1 = (4/3)(2.3)^{-1/2}(23/5)^2 <= 18.7", A1.b <= I('18.7').a, "(= %s)" % num(A1.b, 8))
check("(5e) A2 <= 4.1", A2.b <= I('4.1').a, "(= %s)" % num(A2.b, 8))
check("(5f) A3 <= 8.3", A3.b <= I('8.3').a, "(= %s)" % num(A3.b, 8))
tot = (I('18.7') * ipow(s6.a, -I(3) / 2) + I('4.1') / s6.a + I('8.3') / s6.a ** 2)
check("(5g) (18.7 s^{-3/2} + 4.1 s^{-1} + 8.3 s^{-2}) <= 6 at s = varsigma_6 (decreasing in s), so e_L <= 0.25 on cells n >= 6 (+ C lambda^{3/2})",
      tot.b <= 6, "(= %s)" % num(tot.b, 8))

# ---------------------------------------------------------------- (6) exponents
theta = Fr(2, 5)
check("(6a) 2 n_1 theta = (2f - 1/2)(2/5) >= 3/5 > 1/2 (f >= 1)", all(2 * (f - Fr(1, 4)) * theta > Fr(1, 2) for f in range(1, 2001)) and 2 * Fr(3, 4) * theta == Fr(3, 5))
check("(6b) 1/(4 n_1) = 1/(4f-1) <= 1/3 < theta = 2/5 < 2/3", all(Fr(1, 4 * f - 1) <= Fr(1, 3) for f in range(1, 2001)) and Fr(1, 3) < theta < Fr(2, 3))
check("(6c) tail exponent 2 n_1 - 1 = 2f - 3/2 >= 1/2; FK exponent 4 n_1/3 - 1/6 = (4f-1)/3 - 1/6 >= 5/6 > 1/2",
      all(2 * (f - Fr(1, 4)) - 1 >= Fr(1, 2) for f in range(1, 2001)) and all(Fr(4 * f - 1, 3) - Fr(1, 6) >= Fr(5, 6) for f in range(1, 2001)))
check("(6d) transition exponent (1 - 3 theta/2)/3 = 2/15 > 0", (1 - Fr(3, 2) * theta) / 3 == Fr(2, 15))

# ---------------------------------------------------------------- (7) Region II margins
m1 = Fr(995, 1000) * Fr(699, 1000) * Fr(988, 1000) - Fr(504, 1000) * Fr(11, 10)
m2 = Fr(995, 1000) ** 3 * Fr(699, 1000) - Fr(504, 1000) * Fr(11, 10)
check("(7) 0.995*0.699*0.988 - 0.504*1.1 = %.4f >= 0.13 and 0.995^3*0.699 - 0.504*1.1 = %.4f >= 0.13" % (float(m1), float(m2)), m1 >= Fr(13, 100) and m2 >= Fr(13, 100))

# ---------------------------------------------------------------- (8) far band
xs = iv.log(1 + iv.sqrt(I(2))) / iv.pi   # xi* = arcsinh(1)/pi


def itanh(y):
    e = iv.exp(2 * y)
    return (e - 1) / (e + 1)


T = itanh(iv.pi * (I('0.3') - I('0.05')) / 2) * itanh(iv.pi * (2 * xs + I('0.35')) / 2)   # |T_{xi*+0.05}(xi*+0.3)|
lg = -iv.log(T)
check("(8) 2 |log|T_{xi*+0.05}(xi*+0.3)|| = %s <= 2.2" % num((2 * lg).b, 8), (2 * lg).b <= I('2.2').a)

# ---------------------------------------------------------------- (9) design geometry of (P): enclosures of a_1, a_2 (rigorous arb Airy zeros)
def certain(c):
    """arb comparison results are True only when they hold for every point of the balls"""
    return bool(c)


kap = (3 * arb.pi() / 2) ** (arb(2) / 3)
A1, A2, A10, A11 = (-arb.airy_ai_zero(k) for k in (1, 2, 10, 11))   # |a_k| (arb.airy_ai_zero(k) = a_k < 0, enclosed rigorously)
g12 = A2 - A1                                   # |a_1 - a_2|
d0 = g12 / 2
print("     (context) |a_1| = %s, |a_2| = %s, |a_1 - a_2| = %s, d_0 = %s, kappa = %s" % tuple(
    v.str(10, radius=False) for v in (A1, A2, g12, d0, kap)))
check("(9a) |a_1 - a_2| < |a_1| (so d_0 = |a_1 - a_2|/2) and 0.8749 <= d_0 <= 0.8750", certain(g12 < A1) and certain(d0 > arb('0.8749')) and certain(d0 < arb('0.8750')))
check("(9b) |a_1| - d_0 >= 1.46: the first site stays on the band for |d| < d_0 (|a_f| >= |a_1|, zeros decreasing); d_0/kappa in (0.311, 0.312)",
      certain(A1 - d0 > arb('1.46')) and certain(d0 / kap > arb('0.311')) and certain(d0 / kap < arb('0.312')))
check("(9c) f = 1: sigma_1 = (|a_1| + d)/kappa lies in ((|a_1| - d_0)/kappa, (|a_1| + d_0)/kappa) inside (0.52, 1.15)",
      certain((A1 - d0) / kap > arb('0.52')) and certain((A1 + d0) / kap < arb('1.15')))
phi3 = (arb(11) / 4) ** (arb(2) / 3)
check("(9d) (|a_1| + d)/kappa < |a_2|/kappa in (1.4543, 1.4545) < 1.9628 <= Phi_3 = (11/4)^{2/3} for 0 <= d < |a_1 - a_2| (upper_transfer.tex section 0)",
      certain(A2 / kap < arb('1.4545')) and certain(A2 / kap > arb('1.4543')) and certain(phi3 > arb('1.9628')))
check("(9e) |a_11 - a_10| < d_0 (so Pi_n(d) > 0 for n > f is not guaranteed for |d| near d_0 once f >= 10; only d = 0 is used there)",
      certain(A11 - A10 < d0) and certain(A11 - A10 > arb('0.86')))

# ---------------------------------------------------------------- (10) lem:E-hole-limits constants (index-free)
c94 = 16 + 56 * iv.log(I(4))
check("(10a) (16 + 56 log 4) = %s <= 94 (E-displacement-explicit, j = 1)" % num(c94.b, 8), c94.b <= 94)
check("(10b) n - j - 1/4 >= n/2 for n >= 2j + 1 (used with n >= 2j+4 in (E-kappa)); here for 1 <= j <= 60, 2j+4 <= n < 400",
      all(Fr(n - j) - Fr(1, 4) >= Fr(n, 2) for j in range(1, 61) for n in range(2 * j + 4, 400)))

# ---------------------------------------------------------------- (11) C_up
cup = I(5) * (1 + 4 * I('0.0625')) ** 2 * iv.exp(I('17.8') * I('0.0625') + I('0.77') + 2 * I('0.25'))
check("(11) C_up e^{-94/N_1} = 5.0 (1+4 eta_0^2)^2 exp(17.8 eta_0^2 + 0.77 + 0.5) = %s <= 85" % num(cup.b, 6), cup.b <= 85)

print("ALL CHECKS PASS" if ok else "CHECK FAILED")
raise SystemExit(0 if ok else 1)
