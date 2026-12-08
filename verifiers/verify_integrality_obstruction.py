"""Verifier for the constants and identities behind integrality.tex (Theorems INT-2, INT-3, Lemmas
INT-R, INT-5A, INT-5B), integrality_spin.tex (Lemma INT-7B) and
a research note (P=2 obstruction).
# log: verify_integrality_obstruction.txt
Checks:
(1a) kappa_*^res = 1/(2 l_V L_*), L_*, l_V, Gamma_* = pi A_opt/xi_* = 2 pi |a_1|/(3 beta) to 80 digits (arithmetic of the constants).
(1b) Airy-model integral of f_x (numerical evidence, 1e-2 relative accuracy).
(2a) weighted Bessel derivative identity d^m/ds^m[s^{-(w-1)/2} J_{w-1}(4 pi sqrt(ts))] for w=1..4, m=1..5: numerical test at three
     rational points to 35 digits (numerical evidence for an identity proved from the power series).
(2b) g'(t) > 0 for g(t)=4 pi sqrt(at)-(1/4)log(at)+((w-1)/2)log(t/a)-7 log(a+t+2+L+w), on a grid (a>=2, t>=1, w=1..4, L>=0).
(3)  P=2 spinless Virasoro (notes, IO-3(2)): exact symbolic derivative of L_3/L_1; for c=28,40,48,80 the 2-atom integer spectrum
     (floor(d_1) at t_1-eta, one atom at t_2) solved to residual < 1e-90, the pairing ratio, and lower-bound constants of the note
     computed from window suprema/infima sampled on a fine grid (numerical evidence); ln d_1^*/c' is printed (it does NOT equal
     L(xi_*): the P=2 shift is not on the D_1^{-1} scale of Theorem INT-3).
(4) (Lemma INT-7B moved: see verify_integrality_moment_matching.py.)
(5b') numerical check of the c=1 coset unfolding (Fourier coefficient of a zero-mass seed against the density K of
     eq. (int:K-def), Lemma INT-5A).
(5c) AM-GM constants of Lemma INT-5B (int:amgm-floor), used in Theorem INT-6.
The band inversion of Lemma INT-5C is checked in verify_int6_band_inverse.py.

Class: exact symbolic (3: derivative), high-precision arithmetic of constants (1a, 5c), numerical evidence (1b, 2a, 3, 5b')."""
import math
import mpmath as mp
import sympy as sp

mp.mp.dps = 80
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + info if info else ""))


# ---------------------------------------------------------------------------
# (1) Theorem IO-1: sharp reserve slope kappa_*^res = 1/(2 c_* L_*)
# ---------------------------------------------------------------------------
xi = mp.asinh(1) / mp.pi
xi_bar = xi**2 / 3
K_tip = mp.mpf(8) / 9 * mp.sqrt(2 * mp.sqrt(2) * mp.pi)
beta = (3 * K_tip / 4) ** (mp.mpf(2) / 3)
c_star = 2 * xi / (3 * beta)
L_tip = mp.mpf(2) / 3 * mp.asinh(1)
a1 = mp.airyaizero(1)
aip1_sq = mp.airyai(a1, derivative=1) ** 2
L_star = mp.quad(lambda u: mp.airyai(u) ** 2 / (u - a1), [a1, mp.inf])
kappa_res = 1 / (2 * c_star * L_star)
A_opt = c_star * abs(a1)
exp_c13 = 2 * mp.pi * abs(a1) / (3 * beta)

check(
    "(1a) Airy reserve slope constants kappa_*^res = 1/(2 l_V L_*) and Gamma_* = pi A_opt/xi_*",
    abs(L_star - mp.mpf("0.41050127792584")) < 1e-12
    and abs(c_star - mp.mpf("0.118326345162812")) < 1e-12
    and abs(kappa_res - mp.mpf("10.2937600505723")) < 1e-11
    and abs(exp_c13 - mp.pi * A_opt / xi) < 1e-50,
    f"L_*={mp.nstr(L_star, 12)}, c_*={mp.nstr(c_star, 12)}, "
    f"kappa_*^res={mp.nstr(kappa_res, 12)}, 2pi|a1|/(3beta)={mp.nstr(exp_c13, 12)}",
)

# (1b) Airy-model sharpness check: f_x(u) = Ai(u)^2 * (a1 + x - u) / (2 L_* (a1 - u)^2)
# Exact Airy quadrature gives int f_x = f_x(a1)/Ai'(a1)^2 = x / (2 L_*).
# Check via direct numerical quadrature at x = 0.01 (at 30 dps for speed).
with mp.workdps(30):
    x_val = mp.mpf("0.01")
    a1_30 = mp.airyaizero(1)
    L_30 = mp.mpf(str(L_star))

    def f_test(u):
        d = u - a1_30
        if abs(d) < mp.mpf("1e-7"):
            # Taylor expansion of Ai(u)/(u - a1) around a1: Ai'(a1) + (1/6) a1 Ai'(a1) d^2 + ...
            q = mp.airyai(a1_30, derivative=1) * (1 + a1_30 * d**2 / 6)
            return q**2 * (x_val - d) / (2 * L_30)
        return (mp.airyai(u) ** 2) * (x_val - d) / (2 * L_30 * d**2)

    I_pos = mp.quad(f_test, [a1_30 - 30, a1_30, a1_30 + x_val, a1_30 + 15])
    # Add asymptotic tail for u < a1 - 30: f_test(-v) ~ 1/(4*pi*L_* v^{3/2}) * (1 + (a1+x)/v + ...)
    # Better: use sum over Airy zeros for exact verification and check L1 norm ~ 1 + O(x).
    I_exact = x_val / (2 * L_30)
    # Check signed integral on [-200, 15] minus asymptotic tail 1/(2*pi*L_* sqrt(200))
    I_trunc = mp.quad(f_test, [-200, -40, a1_30, a1_30 + x_val, 15]) + 1 / (2 * mp.pi * L_30 * mp.sqrt(200))
    rel_err_airy = abs(I_trunc - I_exact) / I_exact
check(
    "(1b) Airy-model sharpness f_test integral = x/(2 L_*)",
    rel_err_airy < mp.mpf("1e-2"),
    f"x={x_val}, exact={mp.nstr(I_exact, 8)}, quad+tail={mp.nstr(I_trunc, 8)}, rel_err={mp.nstr(rel_err_airy, 3)}",
)

# ---------------------------------------------------------------------------
# (2) Lemma INT-R / Theorem INT-3: weighted Bessel identity and monotonicity
# ---------------------------------------------------------------------------
s_s, t_s = sp.symbols("s t", positive=True)
bessel_w_ok = True
for w in (1, 2, 3, 4):
    for m in range(1, 6):
        lhs = sp.diff(s_s ** (-sp.Rational(w - 1, 2)) * sp.besselj(w - 1, 4 * sp.pi * sp.sqrt(t_s * s_s)), s_s, m)
        rhs = (
            (-1) ** m
            * (2 * sp.pi * sp.sqrt(t_s / s_s)) ** m
            * s_s ** (-sp.Rational(w - 1, 2))
            * sp.besselj(w - 1 + m, 4 * sp.pi * sp.sqrt(t_s * s_s))
        )
        for pt in ({s_s: sp.Rational(7, 3), t_s: sp.Rational(11, 5)}, {s_s: sp.Rational(1, 2), t_s: sp.Rational(9, 4)},
                   {s_s: sp.Rational(13, 5), t_s: sp.Rational(1, 3)}):
            diff_v = abs(complex((lhs - rhs).subs(pt).evalf(35)))
            bessel_w_ok &= diff_v < 1e-28
check("(2a) Weighted Bessel derivative identity (w=1..4, m=1..5; three rational points, 35 digits)", bessel_w_ok)

# g_w'(t) = 2 pi sqrt(a/t) - 1/(4t) + (w-1)/(2t) - 7/(a+t+2+L+w) > 0 (a >= 2, t >= 1, L >= 0)
min_gp = min(
    2 * math.pi * math.sqrt(a_v / t_v) - 1 / (4 * t_v) + (w_v - 1) / (2 * t_v) - 7 / (a_v + t_v + 2 + L_v + w_v)
    for a_v in [2, 3, 5, 10, 100]
    for t_v in [1.0, 1.5, 2.0, 5.0, 10.0, 100.0, 1000.0]
    for w_v in [1, 2, 3, 4]
    for L_v in [0.0, 5.0, 100.0]
)
check("(2b) Monotonicity g_w'(t) > 0 on grid (a>=2, t>=1, w=1..4, L>=0)", min_gp > 0, f"min g'={min_gp:.4f}")

# ---------------------------------------------------------------------------
# (3) P=2 spinless Virasoro (notes, IO-3(2)): exact 2-atom integer spectra and lower-bound constants
# ---------------------------------------------------------------------------
x_sym = sp.symbols("x")
ratio_sym = sp.assoc_laguerre(3, 0, x_sym) / sp.assoc_laguerre(1, 0, x_sym)
check(
    "(3a) d/dx [L_3/L_1] = (x^3-6x^2+9x-6)/(3(x-1)^2) (exact symbolic)",
    sp.simplify(sp.diff(ratio_sym, x_sym) - (x_sym**3 - 6 * x_sym**2 + 9 * x_sym - 6) / (3 * (x_sym - 1) ** 2)) == 0,
)


def psi_odd(k, t):
    return mp.laguerre(k, 0, 4 * mp.pi * t) * mp.exp(-2 * mp.pi * t)


def dpsi_odd(k, t):
    x = 4 * mp.pi * t
    dL = {1: -1, 3: -3 + 3 * x - x**2 / 2}[k]
    return (4 * mp.pi * dL - 2 * mp.pi * mp.laguerre(k, 0, x)) * mp.exp(-2 * mp.pi * t)


def vac_mom(c_val, k):
    a = mp.mpf(c_val - 1) / 12
    val = mp.mpf(0)
    for b, coeff in [(a, 1), (a - 1, -2), (a - 2, 1)]:
        val += coeff * ((-1) ** k) * mp.exp(2 * mp.pi * b) * mp.laguerre(k, 0, -4 * mp.pi * b)
    return val


p2_ok = True
p2_summary = []
with mp.workdps(120):
    for c_val in (28, 40, 48, 80):
        m1 = vac_mom(c_val, 1)
        m3 = vac_mom(c_val, 3)
        ratio = m3 / m1
        x_star = mp.findroot(lambda x: mp.laguerre(3, 0, x) / mp.laguerre(1, 0, x) - ratio, mp.pi * c_val / 3)
        t_star = x_star / (4 * mp.pi)
        d_star = m1 / psi_odd(1, t_star)
        frac = d_star - mp.floor(d_star)
        theta_star = min(frac, 1 - frac)
        p1s = psi_odd(1, t_star)
        p3s = psi_odd(3, t_star)
        sgn = 1 if (p1s * psi_odd(3, t_star + mp.mpf("0.1")) - p3s * psi_odd(1, t_star + mp.mpf("0.1"))) > 0 else -1

        def g_opt(t):
            return sgn * (p1s * psi_odd(3, t) - p3s * psi_odd(1, t))

        def dg_opt(t):
            return sgn * (p1s * dpsi_odd(3, t) - p3s * dpsi_odd(1, t))

        gp = dg_opt(t_star)
        d1_fl = mp.floor(d_star)
        t2_0 = t_star + mp.log(1 / frac) / (2 * mp.pi)
        eta_0 = g_opt(t2_0) / (d1_fl * gp)
        eta_fl, t2_fl = mp.findroot(
            lambda eta, t2: (
                d1_fl * psi_odd(1, t_star - eta) + psi_odd(1, t2) - m1,
                d1_fl * psi_odd(3, t_star - eta) + psi_odd(3, t2) - m3,
            ),
            (eta_0, t2_0),
        )
        res1 = abs(d1_fl * psi_odd(1, t_star - eta_fl) + psi_odd(1, t2_fl) - m1) / abs(m1)
        res3 = abs(d1_fl * psi_odd(3, t_star - eta_fl) + psi_odd(3, t2_fl) - m3) / abs(m3)
        pred_fl = g_opt(t2_fl) / (d1_fl * gp)

        # window quantities of the note's proof (delta = 0.05), sampled on a fine grid (numerical evidence)
        delt = mp.mpf("0.05")
        n_g = 400
        left = [t_star - delt * k / n_g for k in range(n_g + 1)]
        right = [t_star + delt * k / n_g for k in range(1, n_g + 1)]
        M_g = max(abs(dg_opt(t)) for t in left)
        M1 = max(dpsi_odd(1, t) for t in left + right)
        m_g = min([gp] + [g_opt(t) / (t - t_star) for t in right])
        psi1_min = min(abs(psi_odd(1, t)) for t in left + right)
        c4 = g_opt(t_star + delt) / abs(psi_odd(1, t_star + delt))
        lb_A = (m_g * abs(p1s) / (2 * M_g * M1)) * theta_star / d_star
        lb_B = (c4 * abs(p1s) / (2 * (M_g + c4 * M1))) * theta_star / d_star
        lb_exact = min(lb_A, lb_B)
        shape_ok = (
            t_star > 1 and p1s < 0 and gp > 0 and m_g > 0 and M_g > 0 and M1 > 0 and abs(p1s) / psi1_min < 2
            and all(g_opt(t) > 0 for t in right) and all(dpsi_odd(1, t) > 0 for t in left + right)
        )
        p2_ok &= (
            res1 < mp.mpf("1e-90")
            and res3 < mp.mpf("1e-90")
            and abs(eta_fl / pred_fl - 1) < mp.mpf("1e-10")
            and shape_ok
            and 0 < lb_exact < eta_fl
        )
        p2_summary.append(
            f"c={c_val}: d*={mp.nstr(d_star, 5)}, ln(d*)/c'={mp.nstr(mp.log(d_star) / (c_val - 1), 4)}, "
            f"||d*||={mp.nstr(theta_star, 4)}, lb={mp.nstr(lb_exact, 4)} < eta_fl={mp.nstr(eta_fl, 4)}"
        )

check("(3b) P=2 exact 2-atom integer spectra (residual < 1e-90) and window lower-bound constants (numerical)", p2_ok, "; ".join(p2_summary))

# (5) Lattice lemmas: c = 1 unfolding of Lemma INT-5A and the AM-GM constants of Lemma INT-5B.
# (5b') c = 1 coset unfolding: J-th Fourier coefficient of the zero-mass seed (delta_{E1'} - delta_{E2'}), J_0 = 1, at tau' = u + i y,
# against sqrt(y) int e^{-2 pi y E} (2/sqrt(E^2-J^2)) [K(E1') - K(E2')] dE (eq. int:K-def at c = 1; numerical evidence, double precision)
import numpy as np
from scipy import integrate

y_c, J0_c, E1_c, E2_c = 0.7, 1, 1.5, 2.0


def lhs_coeff(J, U=4000.0, step=0.002):
    u = np.arange(-U, U, step) + step / 2
    X = -u / (u * u + y_c * y_c)
    Y = y_c / (u * u + y_c * y_c)
    F = np.sqrt(Y) * np.exp(2j * np.pi * J0_c * X) * (np.exp(-2 * np.pi * Y * E1_c) - np.exp(-2 * np.pi * Y * E2_c))
    return complex(np.sum(F * np.exp(-2j * np.pi * J * u)) * step)


def rhs_coeff(J):
    def Kc(E, Ep):
        upsq = Ep - J0_c
        return np.cos(2 * np.pi * np.sqrt((E + J) * (2 * J0_c + upsq))) * np.cos(2 * np.pi * np.sqrt(max(E - J, 0.0) * upsq))

    def integrand(s):  # E = |J| + s^2, dE / sqrt(E^2 - J^2) = 2 ds / sqrt(2|J| + s^2)
        E = abs(J) + s * s
        return np.exp(-2 * np.pi * y_c * E) * 2 * (Kc(E, E1_c) - Kc(E, E2_c)) * 2 / np.sqrt(2 * abs(J) + s * s)

    return np.sqrt(y_c) * integrate.quad(integrand, 0, 6, limit=400)[0]


unf = [(J, lhs_coeff(J), rhs_coeff(J)) for J in (0, 1, 2, -1)]
unf_ok = all(abs(l - r) < 1e-5 for _, l, r in unf)
check(
    "(5b') c=1 coset unfolding: Fourier coefficient of zero-mass seed vs eq. (int:K-def) (J=0,1,2,-1)",
    unf_ok,
    "; ".join(f"J={J}: {l.real:.9f} vs {r:.9f}" for J, l, r in unf),
)

# (5c) AM-GM constants of Lemma INT-5B (int:amgm-floor): 4 pi sqrt2 / 7 and 10 gamma / 7, gamma = log(1728)/8.
gamma_L2 = mp.log(1728) / 8
c_amgm = 4 * mp.pi * mp.sqrt(2) / 7
c_gam = 10 * gamma_L2 / 7
check(
    "(5c) Lemma INT-5B: AM-GM exponents",
    abs(c_amgm - mp.mpf("2.5387902505")) < 1e-8 and abs(c_gam - mp.mpf("1.3311999911")) < 1e-8,
    f"4pi*sqrt2/7={mp.nstr(c_amgm,10)}, 10gamma/7={mp.nstr(c_gam,10)}",
)

print("ALL_CHECKS_PASSED" if ok else "SOME_CHECKS_FAILED")
raise SystemExit(0 if ok else 1)
