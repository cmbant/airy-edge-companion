#!/usr/bin/env python3
"""Exact / interval certificate of the numerical constants and algebraic identities used in the proved statements
of ce_o1_pre_edge.tex (PE.1, PE.2, PE.3) and ce_physical_log_far.tex (PF.2, PF.2L):

  Part A  PE.1 (ce_o1_pre_edge.tex, label cepe:PE1): the explicit constants of the bound -v_q(t) >= beta_0 min(t/sqrt h, 1)
          and of the right-tail comparison, from enclosures of the first zeros a_1 of Ai and a = a_1' of Ai'.
  Part B  PF.2 and PF.2L (ce_physical_log_far.tex, labels cepf:PF2, cepf:PF2L): the exact vector-field identities
          (PF.2.7) in sympy, the phase constants, R' >= 0, the area and shell constants of (PF.2L.5), the geometric ratios
          of the D-sums for m = 16 (and every m >= 4), and the van der Corput constant.
  Part C  PE.2 / PE.3: small closed-form numbers (spline ratio, b_T exponent, the integral constants of (PE.3a)).

Interval claims are decided in 300-bit python-flint ball arithmetic: a line passes only if the comparison is definitely
true.  The analytic steps (Riccati comparison, integrations by parts, van der Corput) are in the cited homes.  Nothing here
is numerical evidence.
"""
import sys
from fractions import Fraction
import sympy as sp
from flint import arb, ctx

ctx.prec = 300
ok_all = True


def check(cond, msg):
    global ok_all
    cond = bool(cond)
    ok_all &= cond
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)


def show(x):
    return x.str(8, radius=False)


A = arb
pi = arb.pi()
half = arb(1) / 2

# ---------------------------------------------------------------------------------------------
print("=== Part A: PE.1 constants ===")
a1 = arb.airy_ai_zero(1)                     # first zero of Ai (negative)
a = arb.airy_ai_zero(1, derivative=1)        # first zero of Ai'
absa = -a
ell = a - a1
check(a1 < arb("-2.33") and a1 > arb("-2.34"), f"a_1 = {show(a1)} in (-2.34, -2.33)")
check(a < arb("-1.01") and a > arb("-1.02"), f"a = a_1' = {show(a)} in (-1.02, -1.01)")
check(ell > arb("1.31") and ell < arb("1.32"), f"ell = a - a_1 = {show(ell)} in (1.31, 1.32)")
h0 = arb(1) / 10
check(2 * h0 * ell < arb("0.27"), "q ell <= 2 h_0 ell < 0.27 < 1 (s in [1,2], h <= 1/10): denominator 1 - q ell in (0.73, 1)")
check(arb(1) / (4 * h0) > -a1, "1/(4 h_0) = 2.5 > |a_1|: z = a_1 + 1/(sh) >= 1/(2h) - |a_1| >= 1/(4h) for h <= 1/10")
e12 = (-half).exp()
beta0 = (1 - e12) / 2
check(beta0 > arb("0.196"), f"beta_0 = (1 - e^(-1/2))/2 = {show(beta0)} > 0.196")
check(absa / 8 < beta0, "case t >= sqrt h: (|a|/2) t^2 <= |a|/8 < beta_0 for t <= 1/2")
check(absa * h0 < 1 - e12, "case t < sqrt h: |a| t sqrt h <= |a| h <= 1/10 |a| < 1 - e^(-1/2)")
check(half < pi / (2 * absa.sqrt()), "Riccati comparison w = sqrt|a| tan(sqrt|a| (x-a)) lives on t <= 1/2 < pi/(2 sqrt|a|)")
# the concavity step 1 - e^{-x} >= (1 - e^{-1/2}) min(2x, 1): value of (1-e^{-x})/x at x = 1/2
check(2 * (1 - e12) > arb("0.78") and 2 * (1 - e12) < 1, "(1-e^{-x})/x decreasing, value 2(1-e^{-1/2}) = 0.787 at x = 1/2")
check((-arb(1)).exp() > arb("0.367"), "e^{-1} > 0.367 (ratio Ai(u+t)/Ai(u) >= e^{-t sqrt(u+1)} >= e^{-1})")
# right-tail amplitude:  B/Ai^2 = [(2a - a_1) u - a^2 + delta (u - a_1)] / ((u-a)^2 (u - a_1)),  0 < delta <= 1/(2 sqrt u)
check(2 * a - a1 > arb("0.30") and 2 * a - a1 < arb("0.31"), f"2a - a_1 = {show(2*a-a1)} in (0.30, 0.31)")
check(a * a < arb("1.04"), "a^2 < 1.04")
c1 = arb("0.31") + arb("0.5") / arb(3).sqrt() + arb("1.17") / (3 * arb(3).sqrt())
check(c1 < arb("0.83"), f"u >= 3: 0.31 u + (u + 2.34)/(2 sqrt u) <= {show(c1)} u < 0.83 u (and |N_min| <= 1.04 <= 0.83 u at u=3.. covered)")
check(arb("1.04") - arb("0.30") * 3 < arb("0.83") * 3, "lower numerator -a^2 + 0.30 u: |N| <= 0.83 u on u >= 3")
CB = (arb("0.83") + 1) * (arb(16) / 9)
check(CB < arb("3.3"), f"C_B: (|B| + g_1) <= 1.83 Ai^2/u^2 <= {show(CB)} Ai^2/(1+u)^2 < 3.3 Ai^2/(1+u)^2 (u >= 3)")

# ---------------------------------------------------------------------------------------------
print("=== Part B: PF.2 / PF.2L ===")
cs = (pi ** 2 / 3) ** (arb(1) / 3)
check(abs(cs ** 3 - pi ** 2 / 3) < arb("1e-50"), f"c_s = (pi^2/3)^(1/3) = {show(cs)}, c_s^3 = pi^2/3")

# exact identities (PF.2.7) in sympy
X, tau, L, c_s = sp.symbols("X tau L c_s", positive=True)
sig = sp.symbols("sigma")
R = sp.Function("R")
ellf = sp.Function("ell")
P = sig * 4 * X ** sp.Rational(3, 2) / 3 + (L - c_s * X) * tau + R(tau)
d = sp.sqrt(X) - sig * c_s * tau / 2
Vop = lambda f: sp.diff(f, tau) + c_s ** 2 / 2 * tau * sp.diff(f, X)
subsR = {sp.Derivative(R(tau), tau): -ellf(tau) + 3 * c_s ** 3 * tau ** 2 / 12}   # R' = -ell + pi^2 tau^2/12, pi^2 = 3 c_s^3


def red(e):
    e = sp.expand(e.subs(subsR))
    return sp.simplify(sp.expand(e.subs(sig ** 2, 1)).subs(sig ** 3, sig).subs(sig ** 4, 1))


e1 = red(sp.diff(P, X) - 2 * sig * d)
e2 = red(Vop(P) - (L - ellf(tau) - c_s * d ** 2))
e3 = red(Vop(d) + sig * c_s / (2 * sp.sqrt(X)) * d)
divV = sp.diff(1, tau) + sp.diff(c_s ** 2 / 2 * tau, X)
check(e1 == 0, "(PF.2.7a)  d_X P = 2 sigma d_sigma   [sympy, sigma^2 = 1]")
check(e2 == 0, "(PF.2.7b)  V P = L - ell(pi|tau|/2) - c_s d_sigma^2   [sympy, R' = -ell + pi^2 tau^2/12, pi^2 = 3 c_s^3]")
check(e3 == 0, "(PF.2.7c)  V d_sigma = -(sigma c_s / (2 sqrt X)) d_sigma   [sympy]")
check(divV == 0, "div V = 0 (coefficients of V do not depend on the variable they differentiate)")

# ell(x) = log(x/tanh x):  ell' = 1/x - 2/sinh 2x;  x ell'(x) = 1 - 2x/sinh 2x increasing from 0; value at x = 1
xl1 = 1 - 2 / (2 * arb(1)).sinh()
check(xl1 > arb("0.4485"), f"x ell'(x) >= 1 - 2/sinh 2 = {show(xl1)} > 0.4485 for x >= 1 (increasing: tanh 2x < 2x)")
cstar = (pi / 2) * arb("0.4485") / pi
check(cstar > arb("0.224"), f"|Phi''(tau)| = (pi/2) ell'(pi|tau|/2) >= {show(cstar)}/|tau|-ish >= 0.224/D on a shell |tau| in [D, 2D], D >= 1")
ellmax = pi.log() - (arb(1)).tanh().log()
check(ellmax < arb("1.42"), f"ell(x) <= log x + log(1/tanh 1); for x <= pi e^(L/2): ell <= L/2 + log(pi) + log(1/tanh 1) = L/2 + {show(ellmax)} < L/2 + 1.42")
check(arb("1.42") * 8 < 12, "V P >= L - (L/2 + 1.42) - L/8 = 3L/8 - 1.42 >= L/4 for L >= 11.36, so L_sharp = 12 works")
# region constants of the near-resonant piece: X >= L/(4 c_s), |d| <= w = sqrt(L/(8 c_s))  =>  w <= sqrt(X)/sqrt(2)
tmin = (2 / cs) * (1 - 1 / arb(2).sqrt())
check(tmin > arb("0.39"), f"|tau| >= (2/c_s)(1 - 1/sqrt2) sqrt X = {show(tmin)} sqrt X > 0.39 sqrt X on the near-resonant piece")
tmax = (2 / cs) * (1 + 1 / arb(2).sqrt())
check(tmax < arb("2.3"), f"|tau| <= (2/c_s)(1 + 1/sqrt2) sqrt X = {show(tmax)} sqrt X < 2.3 sqrt X, so |tau|/X < 2.3/sqrt X")
area = 2 * (1 / (8 * cs)).sqrt() * 2 * arb(2).sqrt() * (2 / cs) * (arb(2).sqrt() - 1)
check(area < 1, f"area of {{X in [D,2D), |d| <= w}} <= {show(area)} D sqrt L < D sqrt L")
# geometric ratios of the D-sums, m = 16 and every m >= 4
for mm in (16, 4):
    r0 = arb(2) ** (-(arb(mm) / 2 + arb(3) / 4))      # shell weights D^{-m/2-3/4}
    r2 = arb(2) ** (-(arb(mm) / 2 - arb(1) / 4))      # with the (1 + sqrt D/L)^2 factor (j = 2): D^{-m/2+1/4}
    rh = arb(2) ** (-(arb(mm) + arb(3) / 2))          # van der Corput shells D^{-m-3/2}
    s0, s2, sh = 1 / (1 - r0), 1 / (1 - r2), 1 / (1 - rh)
    print(f"  m = {mm}: ratios 2^-{float(arb(mm)/2+arb(3)/4):.2f} = {show(r0)}, 2^-{float(arb(mm)/2-arb(1)/4):.2f} = {show(r2)}, "
          f"2^-{mm+1.5} = {show(rh)}; sums {show(s0)}, {show(s2)}, {show(sh)}")
    check(r0 < 1 and r2 < 1 and rh < 1, f"m = {mm}: all three shell ratios < 1 (geometric convergence)")
check(arb(2) ** (-(arb(16) / 2 - arb(1) / 4)) < arb("0.0048") and arb(2) ** (-(arb(16) / 2 + arb(3) / 4)) < arb("0.0024"),
      "m = 16: ratios <= 0.0048 (j=2 weight) and <= 0.0024 (j=0 weight)")
check(arb(2) ** (-(arb(4) / 2 - arb(1) / 4)) < arb("0.30"), "m = 4: worst ratio 2^{-7/4} < 0.30")
fac = (4 * cs / 12) ** (arb(16) / 2 + arb(3) / 4)
check(fac < arb("0.003"), f"m = 16, L = 12: first-shell factor (4 c_s / L)^(m/2+3/4) = {show(fac)} < 0.003 (near-resonant piece is ~ c^-1 L^-3/2 times this)")
fac4 = (4 * cs / 12) ** (arb(4) / 2 + arb(3) / 4)
check(fac4 < arb("0.15"), f"m = 4, L = 12: (4 c_s / L)^(11/4) = {show(fac4)} < 0.15")
hf = arb(12) ** (arb(3) / 2) * (-(arb(16) + arb(3) / 2) * 12 / 2).exp()
check(hf < arb("1e-40"), f"m = 16, L = 12: L^(3/2) e^(-(m+3/2) L/2) = {show(hf)} < 1e-40 (high-frequency ratio to the floor L^(-3/2))")
c0 = tmin / (4 * cs).sqrt()
check(c0 > arb("0.15") and c0 < arb("0.17"), f"0.39 sqrt(D_0) = {show(c0)} sqrt L with D_0 = L/(4 c_s): |tau| >= 0.16 sqrt L on the first shell")
# R' >= 0:  R'(tau) = log(tanh x / x) + x^2/3, x = pi tau/2.  d/dx = 2/sinh 2x - 1/x + 2x/3 >= 0  <=>  s/sinh s >= 1 - s^2/6 (s = 2x),
# and sinh s / s = sum s^{2k}/(2k+1)! <= sum (s^2/6)^k = 1/(1 - s^2/6) because (2k+1)! >= 6^k.
check(all(sp.factorial(2 * k + 1) >= 6 ** k for k in range(0, 200)), "(2k+1)! >= 6^k for 0 <= k < 200 (induction step: (2k+3)(2k+2) >= 6)")

# ---------------------------------------------------------------------------------------------
print("=== Part C: PE.2 / PE.3 numbers ===")
u = sp.symbols("u", positive=True)
check(sp.simplify((1 - sp.exp(-u / 2)) / (u / 2) / ((1 - sp.exp(-u)) / u) - 2 / (1 + sp.exp(-u / 2))) == 0,
      "[sympy] ((1-e^{-u/2})/(u/2)) / ((1-e^{-u})/u) = 2/(1+e^{-u/2}) <= 2, so M_psi(x/2)/M_psi(x) <= 2^m")
check(e12 - (-arb(1)).exp() > arb("0.238"), "e^{-1/2} - e^{-1} > 0.238 (PE.2 near-zero dual: e^{y u_*} - e^{-y t} on t in [1/y, 2/y], y|u_*| <= 1/2)")
bT = 8 / pi
check(abs(pi * bT / 4 - 2) < arb("1e-50"), "b_T = 8/pi: e^{-pi T/4} = eps^{pi b_T/4} = eps^2 (so the tail beyond T is O(eps^2) = o(eps); any b_T > 4/pi gives o(eps))")
xi = sp.symbols("xi", positive=True)
I1 = sp.integrate(xi / sp.sqrt(sp.Symbol("Xv", positive=True)), (sp.Symbol("Xv", positive=True), 0, 1 / xi))
I2 = sp.integrate(2 * sp.Symbol("Xv", positive=True) ** sp.Rational(-3, 2), (sp.Symbol("Xv", positive=True), 1 / xi, sp.oo))
check(sp.simplify(I1 + I2 - 6 * sp.sqrt(xi)) == 0, "(PE.3a) int min(xi X, 2) X^{-3/2} dX = 6 sqrt(xi)  [sympy]; int min(X,1) X^{-3/2} dX = 4")
check(sp.integrate(sp.Symbol("Xv", positive=True) ** sp.Rational(-1, 2), (sp.Symbol("Xv", positive=True), 0, 1)) + sp.integrate(sp.Symbol("Xv", positive=True) ** sp.Rational(-3, 2), (sp.Symbol("Xv", positive=True), 1, sp.oo)) == 4, "int_0^1 X^{-1/2} + int_1^inf X^{-3/2} = 4")

print("\nALL PASS" if ok_all else "\nSOME CHECK FAILED")
sys.exit(0 if ok_all else 1)
