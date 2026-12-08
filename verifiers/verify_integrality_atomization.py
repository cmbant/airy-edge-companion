"""Verifier for integrality.tex (item II.4).
# log: verify_integrality_atomization.txt
Checks:
(1) Edge-weight asymptotic constants (Proposition INT-0): L(xi*), 2*pi/(3*beta), L(xi*)/sqrt(2),
    C_n^edge (n=1,2,3), the c_0* shift factor e^(pi*c_0*/xi*), sigma_J coefficient (high precision);
    (1b) evaluation of the asymptotic formula (int:Dn-sharp) at c = 40, 80, 128, 1000
    (Remark INT-0.1; an asymptotic formula, so numerical evidence only).
(2) Exact symbolic verification of (a^2-y^2)(a^2+x^2)=a^2 R^2 (Lemma INT-A) and the Bessel
    derivative identity (d/du)^m J_0(2 sqrt(u)) = (-1)^m u^{-m/2} J_m(2 sqrt(u)), m=1..6 (Lemma INT-R).
(3) (Lemma INT-M moved: see verify_integrality_moment_matching.py.)
(4) Theorem INT-1 arithmetic: constants of (int:rho-lower), the two global weighted Taylor repair
    inequalities at M_k = ceil(200(a+B+L+1)/log(a(B-2))) over a grid of (a,B,L), and monotonicity
    of the reserve-floor comparison. Also test the weighted maximum used in the wide initial HB cell.
(5) Lemma INT-A numerically: real-weight radial Hankel compression (Gauss-Jacobi Nystrom,
    N=40 and 80), concentration inequality and inverse bounds including the improved small-band bound.
(6) Lemma INT-R at 100 digits (mpmath, B_0 = 0.5, B = 2.5, M = 40): moment-annihilating
    eta, Nystrom solution f of A_B f = P_B H eta, residual of the integral equation on [0,B] against an
    independent quadrature, the Taylor estimate for H eta, the exterior density r_B bound
    (int:rB-bound) with the computed ||A_B^{-1}||, and Weber's identity.
Class: exact symbolic + high-precision arithmetic/numerical checks of the identities and explicit
constants in integrality.tex; (5), (6) and (1b) are numerical evidence for the lemmas they test
(the lemmas are proved analytically in the note)."""
import math
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.special import j0 as _j0, jv, roots_jacobi

mp.mp.dps = 50
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + info if info else ""))


# (1) Edge-weight asymptotic constants
xi = mp.asinh(1) / mp.pi
xi_bar = xi**2 / 3
K_tip = mp.mpf(8) / 9 * mp.sqrt(2 * mp.sqrt(2) * mp.pi)
beta = (3 * K_tip / 4) ** (mp.mpf(2) / 3)
ell_V = 2 * xi / (3 * beta)
L_tip = mp.mpf(2) / 3 * mp.asinh(1)
Q_tip = (1 - mp.exp(-4 * mp.pi * xi)) ** 2
c0_star = mp.mpf(3) / (4 * mp.sqrt(2)) * (1 + 2 / mp.pi) * xi - 4 * xi**2
a_zeros = [mp.airyai_zero(k) if hasattr(mp, "airyai_zero") else mp.findroot(mp.airyai, x0)
           for k, x0 in [(1, -2.338), (2, -4.088), (3, -5.521)]]
aip2 = [mp.airyai(a, derivative=1) ** 2 for a in a_zeros]
C_edge = [mp.sqrt(2 * mp.pi / L_tip) * Q_tip * ell_V / p for p in aip2]
shift_c0 = mp.exp(mp.pi * c0_star / xi)
sigma_J_coeff = mp.sqrt(xi_bar ** mp.mpf("1.5") * mp.sqrt(12) / mp.pi)

check(
    "(1) Edge constants",
    abs(L_tip - mp.mpf("0.5875823913")) < 1e-9
    and abs(2 * mp.pi / (3 * beta) - mp.mpf("1.3250161273")) < 1e-9
    and abs(L_tip / mp.sqrt(2) - mp.mpf("0.4154834934")) < 1e-9
    and abs(C_edge[0] - mp.mpf("0.7412880759")) < 1e-9
    and abs(shift_c0 - mp.mpf("0.44988959")) < 1e-7
    and abs(sigma_J_coeff - mp.mpf("0.0684533")) < 1e-6,
    f"L={mp.nstr(L_tip,10)}, 2pi/(3beta)={mp.nstr(2*mp.pi/(3*beta),10)}, "
    f"L/sqrt2={mp.nstr(L_tip/mp.sqrt(2),10)}, C1={mp.nstr(C_edge[0],10)}, "
    f"C2={mp.nstr(C_edge[1],10)}, C3={mp.nstr(C_edge[2],10)}, "
    f"exp(pi c0*/xi*)={mp.nstr(shift_c0,8)}, sigma_J/sqrt(c')={mp.nstr(sigma_J_coeff,7)}",
)

# (1b) Remark INT-0.1: the asymptotic formula (int:Dn-sharp) evaluated at moderate c (indicative only)
a1_zero = a_zeros[0]
D1 = {}
for c_val in (40, 80, 128, 1000):
    cp = mp.mpf(c_val - 1)
    D1[c_val] = (C_edge[0] * shift_c0 * cp ** (-mp.mpf(1) / 6)
                 * mp.exp(L_tip * cp + 2 * mp.pi / (3 * beta) * abs(a1_zero) * mp.cbrt(cp)))
check(
    "(1b) D_1(c) from (int:Dn-sharp) at c=40,80,128,1000",
    abs(D1[40] / mp.mpf("5.927e13") - 1) < 1e-3 and abs(D1[80] / mp.mpf("1.379e25") - 1) < 1e-3
    and abs(D1[128] / mp.mpf("2.207e38") - 1) < 1e-3 and abs(D1[1000] / mp.mpf("2.523e267") - 1) < 1e-3,
    ", ".join(f"c={k}: {mp.nstr(v, 4)}" for k, v in D1.items()),
)

# (2) Symbolic identity for Lemma INT-A and Bessel derivatives for Lemma INT-R
a_s, b_s, x_s, y_s, R_s = sp.symbols("a b x y R", real=True)
# From w^2 = R^2 - z^2 => a^2 - b^2 = R^2 - x^2 + y^2, a*b = -x*y:
expr = sp.expand((a_s**2 - y_s**2) * (a_s**2 + x_s**2) - a_s**2 * R_s**2)
expr_sub = sp.expand(expr.subs({R_s**2: a_s**2 - b_s**2 + x_s**2 - y_s**2, x_s**2 * y_s**2: a_s**2 * b_s**2}))
check("(2a) Symbolic identity (a^2-y^2)(a^2+x^2)=a^2 R^2", expr_sub == 0, f"residual={expr_sub}")

u_s = sp.Symbol("u", positive=True)
bessel_ok = True
for m in range(1, 7):
    lhs = sp.diff(sp.besselj(0, 2 * sp.sqrt(u_s)), u_s, m)
    rhs = (-1) ** m * u_s ** (-sp.Rational(m, 2)) * sp.besselj(m, 2 * sp.sqrt(u_s))
    diff_val = abs(complex((lhs - rhs).subs(u_s, sp.Rational(37, 10)).evalf(40)))
    bessel_ok &= diff_val < 1e-35
check("(2b) Bessel derivative identity (d/du)^m J_0(2 sqrt(u)) (m=1..6)", bessel_ok)

# (3) Lemma INT-M (1D midpoint-cosine moment matching): checked in verify_integrality_moment_matching.py.


# (4) Current global exterior inequalities for the w=1 reference source.
# After division by rho_C, the direct term costs P^(-m/2), and the inverse
# term costs exp(2 pi sqrt(a B)) P^(-m/2), with P=a(B-2).
c1 = 1.0/4.0
worst = {"interior": -math.inf, "direct": -math.inf}
for a_val in (2, 3, 10, 100, 1000):
    for B_val in (3, 4, 10, 50, 500, 10**6):
        for L_val in (0, 1, 10, 100):
            P = a_val*(B_val-2)
            m = math.ceil(200*(a_val+B_val+L_val+1)/math.log(P))+1
            log_eta = math.log(5*math.sqrt(B_val))+6*math.pi*a_val+4*math.pi*math.sqrt(a_val*B_val)
            common = math.log(2*math.pi/c1)+log_eta+L_val+(B_val+2)*math.log(2)
            ld = common - m*math.log(P)/2
            li = ld + math.log(2*math.pi*B_val) + math.log(1024*math.pi**2*B_val**2) + 16*math.pi*B_val + 2*math.pi*math.sqrt(a_val*B_val)
            worst["interior"] = max(worst["interior"], li)
            worst["direct"] = max(worst["direct"], ld)
check("(4a) INT-1 global exterior inequalities with logarithmic moment orders",
      max(worst.values()) < 0,
      "worst logs " + ", ".join(f"{k}={v:.1f}" for k,v in worst.items()))

# Test the general weighted-power maximum (including q<m, used for the HB cell).
power_ok = True
for m in (10, 100, 1000):
    for q in (1, m//2, m):
        for c in (.1, 1, 10):
            for lam in (.1, 1, 10):
                bound = q*math.log(c*q/(lam*m))
                for factor in (.01,.1,.5,1,2,10):
                    x = factor*q/lam
                    val = -lam*x+q*math.log(c*math.e*x/m)
                    power_ok &= val <= bound+1e-10
                    power_ok &= min(0,m*math.log(c*math.e*x/m)) <= q*math.log(c*math.e*x/m)+1e-10
check("(4b) Weighted Taylor maximum and truncated-power bound", power_ok)

# constants behind (int:rho-lower): rho_C >= (1/4)(at)^{-1/4} e^{4 pi sqrt(at)} for t >= a/8, and T >= a/8 in Theorem INT-3
x0_low = 1 / mp.sqrt(32)
const_rho = mp.mpf(1) / 2 * (1 - mp.exp(-4 * mp.pi * x0_low)) ** 2 / mp.sqrt(2)
check("(4d) constant of (int:rho-lower) at x_0 = 32^{-1/2} is >= 1/4; (1/2) xi_bar c' = 6 xi_bar a >= a/8",
      const_rho >= mp.mpf(1) / 4 and 6 * xi_bar >= mp.mpf(1) / 8,
      f"const={mp.nstr(const_rho, 6)}, 6*xi_bar={mp.nstr(6 * xi_bar, 6)}")

# INT-3: logarithmic derivative of the reserve envelope divided by the quadratic
# moment floor is bounded below by 2 pi sqrt(a/t) - 1/(4t) - 2/(a+t).
gp_ok = True
min_ratio = math.inf
for a_val in [2 + 0.25 * i for i in range(0, 200)] + [100, 1e3, 1e4, 1e6]:
    for t_val in [1 + 0.05 * j for j in range(0, 400)] + [10 ** (1 + 0.1 * j) for j in range(0, 80)]:
        gp = 2 * math.pi * math.sqrt(a_val) / math.sqrt(t_val) - 1 / (4 * t_val) - 2 / (a_val + t_val)
        bound = 3.6 if t_val <= a_val else 1.6 / math.sqrt(t_val)
        gp_ok &= gp >= bound - 1e-12
        min_ratio = min(min_ratio, gp / bound)
check("(4c) g'(t) >= 3.6 (t <= a) and >= 1.6/sqrt(t) (t > a), a >= 2, t >= 1 (grid)", gp_ok, f"min ratio {min_ratio:.3f}")

# (5) Lemma INT-A: real-weight Hankel compression in the radial variable.
# Gauss-Jacobi integrates the radial weight r^(2w-1) directly.
inta_ok = True
msgs = []
for w in (.5, .75, 1., 1.25, 2.):
    for B_val in (.005, .05, .2, .5):
        R = math.sqrt(4*math.pi*B_val)
        C = R**2*math.exp(2*R**2)/w
        E = math.pi**2*B_val**2*math.exp(16*math.pi*B_val)/w**2
        lo_bound = max(1/max(4, 128*E), 1/max(2, 512*E))
        mins = []
        for Nq in (40, 80):
            xg, wg = roots_jacobi(Nq, 0, 2*w-1)
            rr = (xg+1)*R/2
            ww = wg*(R/2)**(2*w)
            rs = np.outer(rr, rr)
            Hs = np.sqrt(np.outer(ww, ww))*rs**(1-w)*jv(w-1, rs)
            eig = np.linalg.eigvalsh(Hs)
            mins.append(1+eig[0])
            s = max(abs(eig))
            inta_ok &= s < 1 and s*s <= C*math.sqrt(max(0,1-s*s))*(1+1e-9)
        inta_ok &= min(mins) > lo_bound and abs(mins[0]-mins[1]) < 1e-9
        msgs.append(f"w={w}, B={B_val}: min eig {mins[1]:.3e} > {lo_bound:.3e}")
check("(5) INT-A: real-weight concentration and inverse bounds", inta_ok, "; ".join(msgs))

# (6) Lemma INT-R at 100 digits
mp.mp.dps = 100


def gauss_legendre(n):
    x0, _ = np.polynomial.legendre.leggauss(n)
    xs, ws_ = [], []
    for x in x0:
        x = mp.mpf(float(x))
        for _ in range(8):
            pn = mp.legendre(n, x)
            dpn = n * (x * pn - mp.legendre(n - 1, x)) / (x * x - 1)
            x -= pn / dpn
        dpn = n * (x * mp.legendre(n, x) - mp.legendre(n - 1, x)) / (x * x - 1)
        xs.append(x)
        ws_.append(2 / ((1 - x * x) * dpn * dpn))
    return xs, ws_


B0 = mp.mpf("0.5")
Bb = B0 + 2
Mq = 40
mq = Mq + 1
s0 = B0 + 1
nat = Mq + 2
snodes = [s0 + mp.cos(mp.pi * (2 * j + 1) / (2 * nat)) for j in range(nat)]
etaw = [1 / mp.fprod([snodes[j] - snodes[i] for i in range(nat) if i != j]) for j in range(nat)]
nrm = sum(abs(x) for x in etaw)
etaw = [x / nrm for x in etaw]
TV = sum(abs(x) for x in etaw)
mom_err = max(abs(sum(etaw[j] * (snodes[j] - s0) ** p for j in range(nat))) for p in range(Mq + 1))


def kern(t_, s_):
    return 2 * mp.pi * mp.besselj(0, 4 * mp.pi * mp.sqrt(t_ * s_))


def Heta(t_):
    return sum(etaw[j] * kern(t_, snodes[j]) for j in range(nat))


Nn = 44
xq, wq = gauss_legendre(Nn)
tq = [(x + 1) * Bb / 2 for x in xq]
wq = [x * Bb / 2 for x in wq]
Amat = mp.matrix(Nn, Nn)
Ssym = mp.matrix(Nn, Nn)
for i in range(Nn):
    for j in range(Nn):
        Amat[i, j] = (1 if i == j else 0) + wq[j] * kern(tq[i], tq[j])
        Ssym[i, j] = (1 if i == j else 0) + mp.sqrt(wq[i]) * kern(tq[i], tq[j]) * mp.sqrt(wq[j])
fvals = mp.lu_solve(Amat, mp.matrix([Heta(x) for x in tq]))
lam_min = min(mp.eigsy(Ssym, eigvals_only=True))
claimed = min(mp.mpf(1) / 2, mp.exp(-16 * mp.pi * Bb) / (1024 * mp.pi**2 * Bb**2))


def f_interp(s_):
    return Heta(s_) - sum(wq[j] * kern(s_, tq[j]) * fvals[j] for j in range(Nn))


N2 = 64
x2, w2 = gauss_legendre(N2)
t2 = [(x + 1) * Bb / 2 for x in x2]
w2 = [x * Bb / 2 for x in w2]
f2 = [f_interp(x) for x in t2]
resid = max(abs(f_interp(tt_) + sum(w2[j] * kern(tt_, t2[j]) * f2[j] for j in range(N2)) - Heta(tt_))
            for tt_ in (mp.mpf("0.03"), mp.mpf("0.4"), mp.mpf("1.1"), mp.mpf("2.2"), mp.mpf("2.5")))
taylor_ok = all(abs(Heta(tt_)) <= 2 * mp.pi * TV * (2 * mp.pi * mp.e * mp.sqrt(tt_) / (mq * mp.sqrt(B0))) ** mq
                for tt_ in (mp.mpf("0.02"), mp.mpf("0.05"), mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf(1), mp.mpf("2.5")))
normA = 1 / lam_min
rb_ok = True
rb_msgs = []
for tt_ in (mp.mpf(3), mp.mpf(4), mp.mpf(6), mp.mpf(10)):
    rb = Heta(tt_) - sum(wq[j] * kern(tt_, tq[j]) * fvals[j] for j in range(Nn))
    bound = (2 * mp.pi * TV * min(1, (2 * mp.pi * mp.e * mp.sqrt(tt_) / (mq * mp.sqrt(B0))) ** mq)
             + 4 * mp.pi**2 * Bb * normA * TV * (2 * mp.pi * mp.e * mp.sqrt(Bb) / (mq * mp.sqrt(B0))) ** mq)
    rb_ok &= abs(rb) <= bound
    rb_msgs.append(f"t={mp.nstr(tt_, 2)}: |r_B|={mp.nstr(abs(rb), 3)}")
check("(6a) INT-R: moment annihilation, integral-equation residual on [0,B], A_B bound, Taylor estimate",
      mom_err < mp.mpf("1e-90") and resid < mp.mpf("1e-60") and lam_min >= claimed and taylor_ok,
      f"moment err={mp.nstr(mom_err, 3)}, residual={mp.nstr(resid, 3)}, min eig A_B={mp.nstr(lam_min, 4)} "
      f"(claimed >= {mp.nstr(claimed, 3)}), M={Mq}")
check("(6b) INT-R: exterior density r_B(t) satisfies (int:rB-bound) with the computed ||A_B^{-1}||", rb_ok,
      "; ".join(rb_msgs) + f"; ||A^-1||={mp.nstr(normA, 3)}")
mp.mp.dps = 30
weber_ok = True
for beta_w, s_w in ((mp.mpf("0.8"), mp.mpf("1.3")), (mp.mpf("1.7"), mp.mpf("0.6"))):
    val = mp.quad(lambda t_: mp.exp(-2 * mp.pi * beta_w * t_) * kern(t_, s_w), [0, 1, 3, 8, 20, 40, 80])
    weber_ok &= abs(val - mp.exp(-2 * mp.pi * s_w / beta_w) / beta_w) < mp.mpf("1e-15")
check("(6c) Weber identity int_0^inf e^{-2 pi beta t} 2 pi J_0(4 pi sqrt(ts)) dt = e^{-2 pi s/beta}/beta", weber_ok)

print("ALL CHECKS PASS" if ok else "CHECK FAILED")
raise SystemExit(0 if ok else 1)
