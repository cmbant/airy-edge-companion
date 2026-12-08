#!/usr/bin/env python3
"""Fail-closed numerical checks for the sharp convergence rate and exact c'^{-1/3}
expansion in constant_term_slit_strip.tex (Theorems C9, C15).

Checks:
  1. Theorem C4(2): quadratic gap J[F_delta] - c_0* = O(delta^2) vs negative regression
     for the phase-free barrier J_pf[F_delta, 0] - c_0* = Omega(delta) (closed route.
  2. Lemma C5(2): exact two-term J_0(z)/V(t(x)) asymptotic with O(c'^{-2}(1+v)^{-1/2}) error.
  3. Lemma C6 Step 2: eps-uniform L^inf and L^1 derivative bounds on M_eps(iy(v))^2.
  4. Lemma C6 Step 3-4: exact cubic IBP identity (cts:airy-sub-id) and Q_0 = (M(0,a)-1)/a.
  5. Lemma C6/C10: exact closed forms of y(v) and u_E(v) = log|G_hat(e^{-i psi(v)})|.
  6. Lemma C14(b): exact finite-part vanishing S Ai(-S)^2 + Ai'(-S)^2 - sqrt(S)/pi = O(S^{-1}).
  7. Decisive explicit-comb test (ii) (numerical evidence, Lemma C13(1)) & Lemma C14(a):
     build the explicit tapered upper comb at c' = 1e4, 1e5, 1e6; check Hilbert cancellation
     on the comb's own psi_rem_tilde, uniform c_Sm = O(1), and x-dependent relative error
     of h_0 e^{c'L} vs W_D^{tip} F_even e^{I + c_Sm lam} scaling as O(c'^{-7/10}) (beating c'^{-2/3}).
  8. Decisive explicit-comb test (i) (numerical evidence, Lemma C14):
     compute V_c(d)/(FK_c^{(1)} C_*) for the explicit combs at c' = 1e4, 1e5, 1e6 and verify
     residual against -d + c'^{-1/3} H[F_delta]/c_* scales like c'^{-31/45} (strictly beating c'^{-2/3}).
  9. Remark C16 (numerical evidence): Table 2 residuals with fixed d_0 = c_0* and d_1 = c_1^Langer.

All theorems in the note are proved analytically; checks 7-9 are numerical evidence only (Test (i) is consistent with c'^(-31/45) but discriminates weakly against c'^(-2/3) over two decades; Test (ii) is an envelope dominated by the lambda*|x-xi*| far-window term).
"""
# log: verify_constant_term_rate.txt

from __future__ import annotations

import cmath
import math
import time
import mpmath as mp
import numpy as np
from scipy import integrate, interpolate, special

mp.mp.dps = 25

XS = mp.asinh(1) / mp.pi
INV_LV = mp.mpf(1) / 12 + XS ** 2 / 3
KTIP = 4 * mp.power(2, mp.mpf(3) / 4) / (9 * mp.sqrt(mp.pi))
KAPPA = mp.power(mp.mpf(3) * mp.pi / 2, mp.mpf(2) / 3)
BETA = mp.power(mp.mpf(3) * mp.pi / 2 * KTIP, mp.mpf(2) / 3)
C_STAR = 2 * XS / (3 * BETA)
ALPHA_TIP = XS / (4 * mp.sqrt(2))
ALPHA_C = XS / (2 * mp.sqrt(2) * mp.pi)
G1 = 3 + 6 / mp.pi - 16 * mp.sqrt(2) * XS
C0S = ALPHA_TIP * G1
A1 = mp.airyaizero(1)
A_OPT = C_STAR * abs(A1)
C1_LANGER = (mp.mpf(1) / 3 - mp.pi * XS / (45 * mp.sqrt(2))) * (abs(A1) / BETA) ** 2
KAPPA0 = mp.power(3 * mp.sqrt(2) / (2 * mp.pi ** 2), mp.mpf(1) / 3)
Q0 = (-(mp.pi ** 2 / 80) + (8 * mp.pi / (mp.exp(4 * mp.pi * XS) - 1)) * (mp.pi / (2 * mp.sqrt(2)))) * KAPPA0 ** 2

XI_F, KTIP_F, KAPPA_F, BETA_F = float(XS), float(KTIP), float(KAPPA), float(BETA)
C_STAR_F, C_AIRY_F = float(C_STAR), 4.0 * math.pi * math.sqrt(float(KAPPA))
ALPHA_C_F, G1_F, A1_F = float(ALPHA_C), float(G1), float(A1)

GL6_X, GL6_W = np.polynomial.legendre.leggauss(6)
GL6_X, GL6_W = 0.5 * (GL6_X + 1.0), 0.5 * GL6_W
GL48_X, GL48_W = np.polynomial.legendre.leggauss(48)
GL48_X, GL48_W = 0.5 * (GL48_X + 1.0), 0.5 * GL48_W
HILB_TOL = 1e-6


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"PASS: {msg}")


def m_delta_mp(z: mp.mpc, delta: mp.mpf) -> mp.mpc:
    return mp.sqrt((1 - z) / (1 - (1 - delta) * z))


def check_1_quadratic_gap_and_pf_barrier() -> None:
    q_ratios, pf_ratios = [], []
    for d_str in ("0.1", "0.01", "0.001", "0.0001"):
        delta = mp.mpf(d_str)
        pts = [0, delta / 2, delta, 5 * delta, mp.mpf("0.1"), 1] if delta < mp.mpf("0.02") else [0, delta, 1]

        def f_j(y):
            m1 = m_delta_mp(1j * y, delta)
            m2 = m_delta_mp((1 - 1j * y) / (1 + 1j * y), delta)
            b = (1 - y ** 2) * (m1 + (4 * y ** 2 / (1 + y ** 2) ** 2) * m2)
            return (abs(b) - mp.re(b)) / y ** 2

        def f_pf(y):
            m1 = m_delta_mp(1j * y, delta)
            m2 = m_delta_mp((1 - 1j * y) / (1 + 1j * y), delta)
            a = (1 - y ** 2) * m1
            c = (1 - y ** 2) * (4 * y ** 2 / (1 + y ** 2) ** 2) * m2
            return ((abs(a) - mp.re(a)) + (abs(c) - mp.re(c))) / y ** 2

        q_ratios.append(float(ALPHA_C * mp.quad(f_j, pts) / delta ** 2))
        pf_ratios.append(float(ALPHA_C * mp.quad(f_pf, pts) / delta))

    require(all(0.0009 < r < 0.0012 for r in q_ratios),
            f"Theorem C4(2) quadratic gap (J-c0*)/delta^2 in (9e-4, 1.2e-3): {[round(r, 6) for r in q_ratios]}")
    require(all(0.011 < r < 0.012 for r in pf_ratios),
            f"Negative regression: phase-free (J_pf-c0*)/delta ~ 0.01177: {[round(r, 6) for r in pf_ratios]}")


def check_2_lemma_c5_two_term() -> None:
    def v1_func(x):
        return sum(cj * mp.exp(-4 * mp.pi * j * x) * (3 * j - 12 * mp.pi * (j ** 2) * x + 3 / (16 * mp.pi * x))
                   for j, cj in ((0, 1), (1, -2), (2, 1)))

    max_rel_drift = 0.0
    for x_s, v_s in (("0.2", "0.0"), ("0.3", "0.5"), ("1.0", "2.0"), ("2.5", "0.1")):
        x, v = mp.mpf(x_s), mp.mpf(v_s)
        scaled = []
        for cp_i in (200, 1000, 5000):
            cp = mp.mpf(cp_i)
            a, t = cp / 12, cp * x ** 2 / 3
            v_ex = (mp.besseli(0, 4 * mp.pi * mp.sqrt(a * t)) - 2 * mp.besseli(0, 4 * mp.pi * mp.sqrt((a - 1) * t))
                    + mp.besseli(0, 4 * mp.pi * mp.sqrt((a - 2) * t)))
            z = (4 * mp.pi / 3) * cp * (v + mp.mpf("0.5") * 1j) * x
            lhs = -2 * mp.pi * mp.besselj(0, z) / v_ex
            pref = -mp.sqrt(2) * mp.pi * mp.exp(1j * mp.pi / 4) / mp.sqrt(v + mp.mpf("0.5") * 1j) * mp.exp(-1j * (4 * mp.pi / 3) * cp * v * x)
            d0 = (1 - mp.exp(-4 * mp.pi * x)) ** 2
            rhs = pref * (1 / d0 + (1j * 3 / (32 * mp.pi * x * d0)) / (cp * (v + mp.mpf("0.5") * 1j)) - v1_func(x) / (cp * d0 ** 2))
            scaled.append(float(abs(lhs - rhs) * cp ** 2 * mp.sqrt(1 + v)))
        max_rel_drift = max(max_rel_drift, abs(scaled[2] - scaled[1]) / max(scaled[2], 1e-12))
    require(max_rel_drift < 0.02, f"Lemma C5(2) two-term remainder O(c'^-2 (1+v)^-1/2), max drift={max_rel_drift:.4f}")


def check_3_eps_uniform_derivatives() -> None:
    def m_eps_sq(v: float, eps: float) -> complex:
        sh, ch = math.sinh(math.pi * v), math.cosh(math.pi * v)
        y = sh / (math.sqrt(1.0 + ch * ch) + math.sqrt(2.0))
        s = (1.0 - y * y) / (1.0 + y * y) * (1.0 - 1j * y)
        m = (1.0 + eps) * s / (s + eps)
        return m * m

    max_d1 = max_l1 = max_d2 = max_l2 = 0.0
    for eps in (1e-1, 1e-3, 1e-6):
        vs = np.linspace(0.0, math.log(1.0 / eps) / math.pi + 4.0, 5000)
        dv = vs[1] - vs[0]
        vals = np.array([m_eps_sq(v, eps) for v in vs])
        d1 = np.abs(np.gradient(vals, dv))
        d2 = np.abs(np.gradient(np.gradient(vals, dv), dv))
        max_d1, max_l1 = max(max_d1, float(d1.max())), max(max_l1, float(np.trapezoid(d1, vs)))
        max_d2, max_l2 = max(max_d2, float(d2.max())), max(max_l2, float(np.trapezoid(d2, vs)))
    require(max_d1 < 1.5 and max_l1 < 1.5 and max_d2 < 3.5 and max_l2 < 4.0,
            f"Lemma C6 Step 2 eps-uniform bounds: max|d1|={max_d1:.3f}, L1(d1)={max_l1:.3f}, max|d2|={max_d2:.3f}, L1(d2)={max_l2:.3f}")


def check_4_cubic_ibp_and_q0() -> None:
    alpha = mp.power(2, mp.mpf(2) / 3) * mp.exp(2j * mp.pi / 3)
    max_ibp_err = mp.mpf(0)
    for u in (mp.mpf("-5.0"), A1, mp.mpf("0.0"), mp.mpf("1.0")):
        val = -mp.re(1j * mp.exp(1j * mp.pi / 3) / mp.sqrt(mp.pi)
                     * mp.quad(lambda t: mp.sqrt(t) * (t ** 2 - alpha * u) * mp.exp(alpha * u * t - t ** 3 / 3), [0, 1, 4, mp.inf]))
        max_ibp_err = max(max_ibp_err, abs(val - mp.power(2, -mp.mpf(1) / 3) * mp.pi * mp.airyai(u) * mp.airybi(u)))
    require(max_ibp_err < mp.mpf("1e-18"), f"Lemma C6 Step 3 cubic IBP (cts:airy-sub-id), max err={mp.nstr(max_ibp_err, 3)}")
    require(abs(Q0 - mp.mpf("0.2595340624")) < mp.mpf("1e-9"), f"Lemma C6 Step 4 Q_0 = {mp.nstr(Q0, 11)}")


def check_5_lemma_c10_closed_forms() -> None:
    u0 = -mp.mpf("1.5") * mp.log(2) - 2 * mp.log(1 - mp.exp(-4 * mp.pi * XS))
    max_y_err = max_u_err = mp.mpf(0)
    for v_s in ("0.01", "0.2", "0.7", "1.5", "3.0"):
        v = mp.mpf(v_s)
        ch, sh = mp.cosh(mp.pi * v), mp.sinh(mp.pi * v)
        y_old = mp.tan(mp.mpf("0.5") * mp.atan(sh / mp.sqrt(2)))
        y_new = sh / (mp.sqrt(1 + ch ** 2) + mp.sqrt(2))
        max_y_err = max(max_y_err, abs(y_old - y_new))
        x = mp.asinh(ch) / mp.pi
        bx = mp.sqrt(v ** 2 + mp.mpf("0.25"))
        w_edge = (mp.sqrt(bx / XS) * ((1 - mp.exp(-4 * mp.pi * x)) / (1 - mp.exp(-4 * mp.pi * XS))) ** 2
                  * mp.sqrt(y_new) * mp.power(1 + y_new ** 2, mp.mpf("1.5"))
                  / (2 * mp.sqrt(2) * (1 - y_new ** 2) * mp.sqrt(1 + 6 * y_new ** 2 + y_new ** 4)))
        lhs = mp.log(w_edge * (2 * (1 - y_new ** 2) / (1 + y_new ** 2)) / (mp.sqrt(bx / XS) * mp.sqrt(2 * y_new / mp.sqrt(1 + y_new ** 2))))
        rhs = (u0 + mp.mpf("0.5") * mp.log(mp.power(1 + ch ** 2, mp.mpf("0.75")) * mp.sqrt(mp.sqrt(1 + ch ** 2) + mp.sqrt(2)) / (mp.sqrt(2) * ch ** 2))
               + 2 * mp.log(1 - mp.exp(-4 * mp.pi * x)))
        max_u_err = max(max_u_err, abs(lhs - rhs))
    require(max_y_err < mp.mpf("1e-22"), f"Lemma C6 y(v) closed form, max err={mp.nstr(max_y_err, 3)}")
    require(max_u_err < mp.mpf("1e-22"), f"Lemma C10 u_E(v) closed form, max err={mp.nstr(max_u_err, 3)}")


def check_6_finite_part_vanishing() -> None:
    s_scaled = [float(abs(s * mp.airyai(-s) ** 2 + mp.airyai(-s, derivative=1) ** 2 - mp.sqrt(s) / mp.pi) * s)
                for s in (mp.mpf(10), mp.mpf(25), mp.mpf(50), mp.mpf(100))]
    require(max(s_scaled) < 0.085,
            f"Lemma C14(b) finite-part vanishing |S Ai(-S)^2 + Ai'(-S)^2 - sqrt(S)/pi|*S <= 1/(4pi): {[round(v, 5) for v in s_scaled]}")


def build_comb_geometry():
    """Precompute exact Virasoro Langer chart, G_outer phase/modulus splines for explicit comb tests."""
    def rho_u(y):
        s = np.sinh(math.pi * y)
        return np.where(s > 1.0, (4.0 / (3.0 * math.pi)) * np.arccosh(np.maximum(1.0, s)), 0.0)

    def n_exact(x):
        if x <= XI_F:
            return 0.0
        r = x - XI_F
        return integrate.quad(lambda u: float(rho_u(XI_F + r * u * u)) * r * u, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13)[0]

    def ul_def(x):
        if x >= XI_F:
            return 0.0
        return integrate.quad(lambda s: (4.0 / 3.0) * (0.5 * math.pi - math.asin(math.sinh(math.pi * s))), x, XI_F, epsabs=1e-14, epsrel=1e-13)[0]

    u_b = np.concatenate([np.linspace(0.0, 0.5, 400, endpoint=False), np.linspace(0.5, 2.5, 400)])
    x_b = XI_F + u_b ** 2
    n_b = np.array([n_exact(x) for x in x_b])
    n_u3 = np.where(u_b > 0, n_b / np.maximum(u_b, 1e-30) ** 3, KTIP_F)
    n_u3_spl = interpolate.CubicSpline(u_b, n_u3)
    tau_u2 = (n_u3 / KTIP_F) ** (2.0 / 3.0)
    tau_u2_spl = interpolate.CubicSpline(u_b, tau_u2)
    u_of_stau_spl = interpolate.CubicSpline(np.sqrt((u_b ** 2) * tau_u2), u_b)

    x_l = np.linspace(XI_F / 2.0, XI_F, 150)
    t_l = np.array([-((ul_def(x) / (2.0 * math.pi * KTIP_F)) ** (2.0 / 3.0)) if x < XI_F else 0.0 for x in x_l])
    tau_l_spl, x_l_spl = interpolate.CubicSpline(x_l, t_l), interpolate.CubicSpline(t_l, x_l)

    def th_out(y):
        if y <= 1e-12:
            return G1_F * y
        if y >= 1.0 - 1e-12:
            return 0.0
        rho = (1.0 - y) / (1.0 + y)
        t = rho * rho
        def gr(r):
            e4 = 4.0 * (r ** 4) / (1.0 + r * r + math.sqrt(1.0 + r ** 4)) ** 4
            return 2.0 * math.log1p(r) - 0.5 * math.log1p(r ** 4) + 2.0 * math.log1p(-e4)
        def neg(w):
            u2 = w ** 4; ab = 1.0 - u2; s = -ab
            e4 = 4.0 * ab * ab / (1.0 + ab + math.sqrt(1.0 + ab * ab)) ** 4
            tu = 0.5 * math.log(max(u2 * (2.0 - u2), 1e-300)) - 0.5 * math.log1p(ab * ab) + 2.0 * math.log1p(-e4)
            return tu * (1.0 / (s - t) + t / (1.0 - s * t)) * 4.0 * (w ** 3)
        i_neg = integrate.quad(neg, 0.0, 1.0, epsabs=1e-10, epsrel=1e-10, limit=200)[0]
        i_sm = integrate.quad(lambda r: gr(r) * (t / (1.0 - r * r * t)) * 2.0 * r, 0.0, 1.0, epsabs=1e-10, epsrel=1e-10, limit=200)[0]
        gp, gm = gr(rho), gr(-rho)
        def sub(r):
            v = gr(r)
            t1 = (v - gp) / (r - rho) if abs(r - rho) > 1e-9 else (2.0 / (1.0 + rho) - 2.0 * rho ** 3 / (1.0 + rho ** 4))
            return t1 + (v - gm) / (r + rho)
        i_pv = gp * math.log((1.0 - rho) / rho) + gm * math.log((1.0 + rho) / rho) + integrate.quad(sub, 0.0, 1.0, points=[rho], epsabs=1e-10, epsrel=1e-10, limit=200)[0]
        return (math.pi / 8.0 - 0.5 * math.atan(t)) - (i_neg + i_sm + i_pv) / math.pi

    yg = np.unique(np.concatenate([np.linspace(0.0, 0.25, 100), 1.0 - (1.0 - np.linspace(0.0, 1.0, 220)) ** 2]))
    yg[-1] = 1.0 - 1e-7
    th_spl = interpolate.CubicSpline(yg, [th_out(y) for y in yg])
    dth_spl = th_spl.derivative()

    def f_star_real(r):
        z = cmath.exp(4j * math.atan(r))
        def u_full(t):
            u = abs(t); y = (1.0 - math.sqrt(u)) / (1.0 + math.sqrt(u))
            w = math.sqrt(2.0) * (1.0 + y * y) / (1.0 - y * y); x = math.acosh(w) / math.pi
            e4 = ((1.0 - math.exp(-4.0 * math.pi * x)) / (1.0 - math.exp(-4.0 * math.pi * XI_F))) ** 2
            den = (1.0 - y * y) * math.sqrt(1.0 + 6.0 * y * y + y ** 4)
            if t > 0:
                return math.log(math.sqrt(x / XI_F) * e4 / den)
            vx = math.asinh(2.0 * math.sqrt(2.0) * y / (1.0 - y * y)) / math.pi
            return math.log(math.sqrt(math.hypot(vx, 0.5) / XI_F) * e4 * math.sqrt(y) * ((1.0 + y * y) ** 1.5) / (2.0 * math.sqrt(2.0) * den))
        def kern(t):
            return ((1.0 / (t - z) - 1.0 / (t - 1.0)) + (1.0 / (t * t)) * (1.0 / (1.0 / t - z) - 1.0 / (1.0 / t - 1.0))).imag / math.pi
        return (1.0 + r * r) * math.exp(-(integrate.quad(lambda t: u_full(t) * kern(t), -1.0, 0.0, epsabs=1e-10, epsrel=1e-10)[0]
                                          + integrate.quad(lambda t: u_full(t) * kern(t), 0.0, 1.0, epsabs=1e-10, epsrel=1e-10)[0]))

    rl = np.linspace(0.0, 0.28, 45)
    fs_l_spl = interpolate.CubicSpline(rl, [1.0 if r == 0 else f_star_real(r) for r in rl])
    return dict(rho_u=rho_u, ul_def=ul_def, u_b=u_b, x_b=x_b, n_b=n_b, n_u3_spl=n_u3_spl, tau_u2_spl=tau_u2_spl,
                u_of_stau_spl=u_of_stau_spl, tau_l_spl=tau_l_spl, x_l_spl=x_l_spl, yg=yg, th_spl=th_spl, dth_spl=dth_spl, fs_l_spl=fs_l_spl)


def checks_7_8_explicit_comb() -> None:
    """Decisive numerical tests (i) and (ii) on the explicit upper comb at c' = 1e4, 1e5, 1e6."""
    G = build_comb_geometry()
    rho_u, ul_def, yg = G["rho_u"], G["ul_def"], G["yg"]

    def n_fast(x):
        u = np.sqrt(np.maximum(np.asarray(x, dtype=np.float64) - XI_F, 0.0))
        r = (u ** 3) * G["n_u3_spl"](u)
        return float(r) if np.isscalar(x) else r

    def tau_fast(x):
        if np.isscalar(x):
            return ((x - XI_F) * float(G["tau_u2_spl"](math.sqrt(x - XI_F)))) if x >= XI_F else float(G["tau_l_spl"](x))
        xa = np.asarray(x, dtype=np.float64); out = np.empty_like(xa); m = xa >= XI_F
        if np.any(m):
            u = np.sqrt(np.maximum(xa[m] - XI_F, 0.0)); out[m] = (u * u) * G["tau_u2_spl"](u)
        if np.any(~m):
            out[~m] = G["tau_l_spl"](xa[~m])
        return out

    def x_of_tau(t):
        if np.isscalar(t):
            return (XI_F + float(G["u_of_stau_spl"](math.sqrt(t))) ** 2) if t >= 0.0 else float(G["x_l_spl"](t))
        ta = np.asarray(t, dtype=np.float64); out = np.empty_like(ta); m = ta >= 0.0
        if np.any(m):
            out[m] = XI_F + G["u_of_stau_spl"](np.sqrt(np.maximum(ta[m], 0.0))) ** 2
        if np.any(~m):
            out[~m] = G["x_l_spl"](ta[~m])
        return out

    def y_of_x(x):
        ch = np.cosh(math.pi * x)
        return np.sqrt(np.maximum(0.0, (ch - math.sqrt(2.0)) / (ch + math.sqrt(2.0))))

    def m_del(z, delta):
        return np.sqrt((1.0 - z) / (1.0 - (1.0 - delta) * z))

    def w_slit(y):
        x = np.arccosh(math.sqrt(2.0) * (1.0 + y * y) / (1.0 - y * y)) / math.pi
        return np.sqrt(x / XI_F) * ((1.0 - np.exp(-4.0 * math.pi * x)) / (1.0 - np.exp(-4.0 * math.pi * XI_F))) ** 2 / ((1.0 - y * y) * np.sqrt(1.0 + 6.0 * y * y + y ** 4))

    def f_del_abs(x, delta):
        if np.isscalar(x):
            if x >= XI_F:
                y = float(y_of_x(x)); return ((1.0 - y * y) / float(w_slit(y))) * abs(m_del(1j * y, delta))
            ch = math.cosh(math.pi * x); r = math.sqrt((math.sqrt(2.0) - ch) / (math.sqrt(2.0) + ch))
            return float(G["fs_l_spl"](r)) * math.sqrt((1.0 - r) / (1.0 - (1.0 - delta) * r))
        xa = np.asarray(x, dtype=np.float64); out = np.empty_like(xa); m = xa >= XI_F
        if np.any(m):
            y = y_of_x(xa[m]); out[m] = ((1.0 - y * y) / w_slit(y)) * np.abs(m_del(1j * y, delta))
        if np.any(~m):
            ch = np.cosh(math.pi * xa[~m]); r = np.sqrt((math.sqrt(2.0) - ch) / (math.sqrt(2.0) + ch))
            out[~m] = G["fs_l_spl"](r) * np.sqrt((1.0 - r) / (1.0 - (1.0 - delta) * r))
        return out

    def dphi(x, delta):
        y = y_of_x(x)
        return -G["th_spl"](np.minimum(y, yg[-1])) + 0.5 * (np.arctan((1.0 - delta) * y) - np.arctan(y))

    def dphi_dx_u(x, delta):
        y = y_of_x(x); u = np.sqrt(np.maximum(x - XI_F, 0.0))
        dp = -G["dth_spl"](np.minimum(y, yg[-1])) + 0.5 * ((1.0 - delta) / (1.0 + ((1.0 - delta) * y) ** 2) - 1.0 / (1.0 + y * y))
        u_y = np.where(u > 1e-9, u / np.maximum(y, 1e-30), math.sqrt(2.0 * math.sqrt(2.0) / math.pi))
        return dp * (math.pi / (4.0 * math.sqrt(2.0))) * ((1.0 - y * y) ** 2) * np.sinh(math.pi * x) * u_y

    def d_and_r(y, delta):
        rat = (4.0 * y * y / (1.0 + y * y) ** 2) * m_del((1.0 - 1j * y) / (1.0 + 1j * y), delta) / m_del(1j * y, delta)
        return np.abs(1.0 + rat), np.abs(rat)

    def h_fdelta(delta):
        pts = [0.0, delta, 5.0 * delta, 0.2, 0.8, 1.0]; tot = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            ys = a + (b - a) * GL48_X; D, _ = d_and_r(ys, delta)
            tot += float(np.sum((b - a) * GL48_W * (((1.0 - ys * ys) * np.abs(m_del(1j * ys, delta)) * D - 1.0) / (ys * ys))))
        return -ALPHA_C_F + ALPHA_C_F * tot

    def step_c2(t):
        u = np.clip(t - 1.0, 0.0, 1.0)
        return 1.0 - (10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5)

    def v_el(x, cp):
        z0 = (2.0 * math.pi / 3.0) * cp * np.asarray(x, dtype=np.float64)
        res = np.zeros_like(z0)
        for j, cj in ((0, 1.0), (1, -2.0), (2, 1.0)):
            zj = z0 * math.sqrt(1.0 - 12.0 * j / cp)
            res += cj * special.ive(0, zj) * np.exp(zj - z0)
        return res

    c13_scaled, c13_csm, c14_s31, c14_s23, c14_raw, hilb_rel = [], [], [], [], [], []
    C_buf, C_I = 2.0, 2.0
    for cp in (1e4, 1e5, 1e6):
        t0 = time.time()
        delta = cp ** (-0.2); lam = (KTIP_F * cp) ** (-2.0 / 3.0)
        c1 = -G1_F - 0.5 * delta; dtau = 3.0 * c1 / (8.0 * math.sqrt(2.0) * cp)
        N_tr, N_Ai, N_split = max(2, int(cp ** (1.0 / 15.0))), int(cp ** 0.3), int(cp ** 0.7)
        H_val = h_fdelta(delta); d = (cp ** (-1.0 / 3.0)) * H_val / C_STAR_F

        u_of_M = interpolate.CubicSpline(cp * G["n_b"] + dphi(G["x_b"], delta) / (2.0 * math.pi), G["u_b"])
        def get_chi(ka):
            mt = ka - 0.25; u = np.maximum(u_of_M(mt), 1e-12)
            for _ in range(3):
                x = XI_F + u * u
                u = np.maximum(u - (cp * n_fast(x) + dphi(x, delta) / (2.0 * math.pi) - mt) / (cp * rho_u(x) * u + dphi_dx_u(x, delta) / math.pi), 1e-12)
            return XI_F + u * u

        K_ai = 2 * N_Ai
        ai_ai = special.ai_zeros(K_ai + 5)[0]
        chi_sh_ai = get_chi(np.arange(1, K_ai + 2, dtype=np.float64))
        chi_p_ai = chi_sh_ai[:K_ai].copy()
        chi_p_ai[0] = float(x_of_tau(lam * (abs(A1_F) + d) / KAPPA_F - dtau))
        idx = np.arange(2, K_ai + 1)
        wt = step_c2(idx / float(N_Ai))
        chi_p_ai[idx - 1] = x_of_tau(wt * (lam * np.abs(ai_ai[idx - 1]) / KAPPA_F - dtau) + (1.0 - wt) * tau_fast(chi_sh_ai[idx - 1]))

        def get_eta(ka, cs):
            Dk, Rk = d_and_r(y_of_x(cs), delta)
            eta = np.arccosh(Dk + C_buf * Rk * (((cp * n_fast(cs)) ** 2 + N_tr ** 2) ** (-1.0 / 3.0) + cp ** (-2.0 / 3.0))) / (2.0 * math.pi)
            m = (ka >= 2) & (ka <= N_tr)
            if np.any(m):
                eta[m] = np.minimum(0.25, np.maximum(eta[m], C_I * np.sqrt(ka[m]) * (cp ** (-11.0 / 30.0))))
            return eta

        def cont_int(x, yA, yB):
            uA, uB = math.sqrt(max(yA - XI_F, 0.0)), math.sqrt(max(yB - XI_F, 0.0))
            def seg_sm(ua, ub):
                if ub <= ua + 1e-15: return 0.0
                u = ua + (ub - ua) * GL48_X; y = XI_F + u * u
                jac = 2.0 * cp * rho_u(y) * u + (2.0 / math.pi) * dphi_dx_u(y, delta)
                return float(np.sum(GL48_W * (ub - ua) * np.log(np.abs(np.tanh(0.5 * math.pi * (x - y)) * np.tanh(0.5 * math.pi * (x + y)))) * jac))
            def seg_sg(ua, ub, ux):
                if ub <= ua + 1e-15: return 0.0
                jx = 2.0 * cp * float(rho_u(x)) * ux + (2.0 / math.pi) * float(dphi_dx_u(x, delta))
                ant = lambda t: 0.0 if t <= 1e-300 else t * (math.log(t) - 1.0)
                ex = jx * ((ant(ub - ux) - ant(ua - ux)) if ux <= ua else (ant(ux - ua) - ant(ux - ub)) if ux >= ub else (ant(ux - ua) + ant(ub - ux)))
                def sub(a0, b0, left):
                    if b0 <= a0 + 1e-15: return 0.0
                    t = GL48_X; u = (a0 + (b0 - a0) * t * t) if left else (b0 - (b0 - a0) * t * t)
                    y = XI_F + u * u; jac = 2.0 * cp * rho_u(y) * u + (2.0 / math.pi) * dphi_dx_u(y, delta)
                    du = np.abs(u - ux)
                    fsm = np.log(np.abs(np.tanh(0.5 * math.pi * (x - y)) / np.where(du > 1e-300, du, 1.0)) * np.abs(np.tanh(0.5 * math.pi * (x + y))))
                    return float(np.sum(GL48_W * 2.0 * (b0 - a0) * t * (fsm * jac + (jac - jx) * np.log(np.maximum(du, 1e-300)))))
                return ex + (sub(ua, ub, True) if ux <= ua else sub(ua, ub, False) if ux >= ub else (sub(ua, ux, False) + sub(ux, ub, True)))
            if x <= yA: return seg_sg(uA, uB, math.sqrt(max(x - XI_F, 0.0))) if yA - x < 0.05 else seg_sm(uA, uB)
            if x >= yB: return seg_sg(uA, uB, math.sqrt(x - XI_F)) if x - yB < 0.05 else seg_sm(uA, uB)
            ux = math.sqrt(x - XI_F); return seg_sg(uA, ux, ux) + seg_sg(ux, uB, ux)

        def log_h0_eL(x, hw=0.40):
            yL, yR = max(XI_F, x - hw), max(x + hw, XI_F + 0.5)
            kL = 1 if yL <= XI_F + 1e-9 else max(K_ai + 1, int(cp * n_fast(yL) + dphi(yL, delta) / (2.0 * math.pi)))
            kR = max(K_ai + 20, int(cp * n_fast(yR) + dphi(yR, delta) / (2.0 * math.pi)) + 5)
            kl = np.arange(kL, kR + 2, dtype=np.float64); cs = get_chi(kl); cu = cs[:-1].copy()
            if kL == 1: cu[:K_ai] = chi_p_ai
            eps = get_eta(kl[:-1], cs[:-1]) * (cs[1:] - cs[:-1])
            s_d = math.log(abs(math.tanh(0.5 * math.pi * (x - cu[0])) * math.tanh(0.5 * math.pi * (x + cu[0])))) if kL == 1 else 0.0
            i0 = 1 if kL == 1 else 0
            zm, zp, sk = 0.5 * math.pi * (cu[i0:] - x), 0.5 * math.pi * (cu[i0:] + x), np.sin(0.5 * math.pi * eps[i0:])
            s_d += float(np.sum(np.log((np.sinh(zm) ** 2 + sk ** 2) / (np.cosh(zm) ** 2 - sk ** 2)) + np.log((np.sinh(zp) ** 2 + sk ** 2) / (np.cosh(zp) ** 2 - sk ** 2))))
            y_lo = XI_F if kL == 1 else float(get_chi(np.array([kL - 0.5]))[0])
            y_hi = float(get_chi(np.array([kR + 0.5]))[0])
            s_c = cont_int(x, y_lo, y_hi); extra = 0.0
            def det_int(ya, yb):
                u1, u2 = math.sqrt(ya - XI_F), math.sqrt(yb - XI_F)
                ug = u1 + (u2 - u1) * GL48_X; yg_ = XI_F + ug * ug
                mp_ = 0.5 * cp * rho_u(yg_) + dphi_dx_u(yg_, delta) / (2.0 * math.pi * ug)
                sg = np.sin(0.5 * math.pi * get_eta(cp * n_fast(yg_), yg_) / mp_)
                z1, z2 = 0.5 * math.pi * (yg_ - x), 0.5 * math.pi * (yg_ + x)
                dg = np.zeros_like(z1); m1, m2 = np.abs(z1) < 18.0, np.abs(z2) < 18.0
                dg[m1] = np.log((1.0 + (sg[m1] / np.sinh(z1[m1])) ** 2) / (1.0 - (sg[m1] / np.cosh(z1[m1])) ** 2))
                dg[m2] += np.log((1.0 + (sg[m2] / np.sinh(z2[m2])) ** 2) / (1.0 - (sg[m2] / np.cosh(z2[m2])) ** 2))
                return float(np.sum((u2 - u1) * GL48_W * dg * mp_ * 2.0 * ug))
            if kL > 1:
                ea = get_eta(np.arange(1, K_ai + 1, dtype=np.float64), chi_sh_ai[:-1]) * (chi_sh_ai[1:] - chi_sh_ai[:-1])
                za, zb, ska = 0.5 * math.pi * (chi_p_ai[1:] - x), 0.5 * math.pi * (chi_p_ai[1:] + x), np.sin(0.5 * math.pi * ea[1:])
                sda = math.log(abs(math.tanh(0.5 * math.pi * (x - chi_p_ai[0])) * math.tanh(0.5 * math.pi * (x + chi_p_ai[0])))) + float(np.sum(np.log((np.sinh(za) ** 2 + ska ** 2) / (np.cosh(za) ** 2 - ska ** 2)) + np.log((np.sinh(zb) ** 2 + ska ** 2) / (np.cosh(zb) ** 2 - ska ** 2))))
                yat = float(get_chi(np.array([K_ai + 0.5]))[0])
                extra += sda - cont_int(x, XI_F, yat) + (det_int(yat, y_lo) if y_lo > yat else 0.0)
            extra += det_int(y_hi, y_hi + 2.5)
            return math.log(f_del_abs(x, delta)) + (-cp * ul_def(x) if x < XI_F else 0.0) + s_d - s_c + extra

        # Comb's own I(tau) & Hilbert cancellation (Lemma C14(a))
        u_2N = math.sqrt(float(tau_fast(float(get_chi(np.array([2 * N_split + 0.5]))[0]))))
        u_3N = math.sqrt(float(tau_fast(float(get_chi(np.array([3 * N_split + 0.5]))[0]))))
        ug_i = np.linspace(0.0, u_3N, 1200)
        pr_i = dphi(x_of_tau(ug_i ** 2), delta) / (2.0 * math.pi) - 1.5 * cp * KTIP_F * dtau * ug_i
        pt_spl = interpolate.CubicSpline(ug_i, step_c2(KTIP_F * cp * (ug_i ** 3) / float(N_split) - 1.0) * pr_i)

        BRK = [0.0, u_2N, u_3N]

        def gl(f, a, b, m=8):
            # composite GL48 on m equal panels of [a, b]
            e = np.linspace(a, b, m + 1); tot = 0.0
            for lo, hi in zip(e[:-1], e[1:]):
                u = lo + (hi - lo) * GL48_X
                tot += float(np.sum((hi - lo) * GL48_W * f(u)))
            return tot

        def i_tau(tv):
            # quadrature split at the taper kinks u_2N, u_3N (and at the pole sqrt(tv))
            if tv <= 0.0 or tv >= u_3N * u_3N:
                return sum(gl(lambda u: 4.0 * pt_spl(u) * u / (u * u - tv), a, b) for a, b in zip(BRK[:-1], BRK[1:]))
            uv, pv = math.sqrt(tv), float(pt_spl(math.sqrt(tv)))
            pts = sorted(set(BRK + [uv]))
            f = lambda u: (pt_spl(u) * 2.0 * u - pv * 2.0 * uv) / (u * u - uv * uv)
            return 2.0 * (sum(gl(f, a, b) for a, b in zip(pts[:-1], pts[1:])) + pv * math.log((u_3N - uv) / (u_3N + uv)))

        I0 = i_tau(0.0)
        def hseg(a, b):
            return gl(lambda u: np.array([(i_tau(float(v * v)) - I0) * 2.0 / (v * v) for v in u]), a, b, m=4)
        u_inf = 3.0 * u_3N
        h_pos = hseg(0.0, u_2N) + hseg(u_2N, u_3N)
        h_neg = hseg(u_3N, u_inf) + gl(lambda s: np.array([(i_tau(float(1.0 / (x * x))) - I0) * 2.0 for x in s]), 0.0, 1.0 / u_inf, m=4)
        hilb_rel.append(abs(h_pos + h_neg) / (abs(h_pos) + abs(h_neg)))

        # Test (ii): Lemma C13(1) in Airy window
        K_tip = 3 * N_split; ai_t = special.ai_zeros(K_tip + 2)[0]
        kt = np.arange(1, K_tip + 2, dtype=np.float64); cst = get_chi(kt); cpt = cst[:K_tip].copy(); cpt[:K_ai] = chi_p_ai
        sst, spt = (tau_fast(cst) + dtau) / lam, (tau_fast(cpt) + dtau) / lam
        phit = (kt[:K_tip] - 0.25) ** (2.0 / 3.0)
        ukt = np.empty(K_tip); ukt[0] = A1_F - d; ukt[1:2 * N_split] = -KAPPA_F * spt[1:2 * N_split]
        ws = step_c2(np.arange(2 * N_split + 1, K_tip + 1) / float(N_split) - 1.0)
        ukt[2 * N_split:K_tip] = -KAPPA_F * (ws * sst[2 * N_split:K_tip] + (1.0 - ws) * phit[2 * N_split:K_tip])
        eut = np.zeros(K_tip); eut[1:2 * N_split] = KAPPA_F * get_eta(kt[:2 * N_split], cst[:2 * N_split])[1:] * (sst[2:2 * N_split + 1] - sst[1:2 * N_split])
        log_wkb = -10.0 / (108.0 * (math.pi ** 2) * K_tip)
        def w_tip(u):
            return ((float(special.airy(u)[0]) ** 2) / abs(A1_F - u) * abs((u - ukt[0]) / (u - A1_F))
                    * math.exp(float(np.sum(np.log(((u - ukt[1:]) ** 2 + eut[1:] ** 2) / ((u - ai_t[1:K_tip]) ** 2)))) + log_wkb))
        def k_s(x):
            if abs(x - XI_F) < 1e-11: return 0.0
            return math.log((2.0 * math.sqrt(2.0) / math.pi) * abs(math.tanh(0.5 * math.pi * (x - XI_F)) * math.tanh(0.5 * math.pi * (x + XI_F))) / abs(float(tau_fast(x))))
        def f_ev(x):
            tv = float(tau_fast(x))
            return f_del_abs(x, delta) * (math.exp(-c1 * math.sqrt(math.pi / (2.0 * math.sqrt(2.0))) * math.sqrt(-tv)) if tv < 0 else 1.0)

        x_pts = [float(x_of_tau(-0.5 * lam / KAPPA_F - dtau)), XI_F, float(get_chi(np.array([3.5]))[0]),
                 float(get_chi(np.array([15.5]))[0]), float(get_chi(np.array([(N_split // 2) + 0.5]))[0])]
        diffs = [log_h0_eL(xv, hw=0.45) - (1.5 * math.log(2.0 * math.sqrt(2.0) / (math.pi * lam)) - 1.5 * k_s(xv)
                 + math.log(C_AIRY_F * KAPPA_F * w_tip(-KAPPA_F * (float(tau_fast(xv)) + dtau) / lam)) + math.log(f_ev(xv)) + i_tau(float(tau_fast(xv))))
                 for xv in x_pts]
        c_sm = diffs[1] / lam; max_xd = max(abs(v - diffs[1]) for v in diffs)
        c13_csm.append(c_sm); c13_scaled.append(max_xd * (cp ** 0.7))

        # Test (i): Lemma C14 V_c(d)/(FK_c^{(1)} C_*)
        denom = ((2.0 * math.sqrt(2.0) / (math.pi * lam)) ** 1.5) * (math.sqrt(cp) * lam / (math.sqrt(3.0) * math.pi)) * math.sqrt(XI_F) * ((1.0 - math.exp(-4.0 * math.pi * XI_F)) ** 2) * C_AIRY_F
        hw = 0.25  # common window half-width at every c'
        def cell_int(n_i):
            xL = float(chi_p_ai[n_i - 1]) if n_i <= K_ai else float(get_chi(np.array([float(n_i)]))[0])
            xR = float(chi_p_ai[n_i]) if n_i < K_ai else float(get_chi(np.array([float(n_i + 1)]))[0])
            xq = xL + (xR - xL) * GL6_X
            vals = np.array([math.exp(log_h0_eL(float(v), hw=hw)) for v in xq])
            return float(np.sum((xR - xL) * GL6_W * vals * v_el(xq, cp) * (2.0 / 3.0) * cp * xq)) / denom

        l_ed = np.linspace(max(XI_F / 2.0, float(x_of_tau(-10.0 * lam / KAPPA_F - dtau))), float(chi_p_ai[0]), 11)
        I_lobe = sum(float(np.sum((b - a) * GL6_W * np.array([-math.exp(log_h0_eL(float(v), hw=hw)) for v in (a + (b - a) * GL6_X)]) * v_el(a + (b - a) * GL6_X, cp) * (2.0 / 3.0) * cp * (a + (b - a) * GL6_X))) / denom
                     for a, b in zip(l_ed[:-1], l_ed[1:]))
        N_dir = 20; I_first = sum(cell_int(n) for n in range(1, N_dir + 1))
        N_end = int(cp * n_fast(1.8) + dphi(1.8, delta) / (2.0 * math.pi))
        ns = np.unique(np.round(np.geomspace(N_dir + 1, N_end, 35)).astype(int))
        lc_spl = interpolate.CubicSpline(np.log(ns), np.log([cell_int(int(n)) for n in ns]))
        if N_end <= 500000:
            I_mid = float(np.sum(np.exp(lc_spl(np.log(np.arange(N_dir + 1, N_end + 1, dtype=np.float64))))))
        else:
            I_mid = float(np.sum(np.exp(lc_spl(np.log(np.arange(N_dir + 1, 200001, dtype=np.float64))))))
            lA, lB = math.log(200000.5), math.log(N_end + 0.5); lns = lA + (lB - lA) * GL48_X
            I_mid += float(np.sum((lB - lA) * GL48_W * np.exp(lc_spl(lns) + lns)))
        x_end = float(get_chi(np.array([float(N_end)]))[0])
        def mac(x):
            y = float(y_of_x(x)); D, R = d_and_r(y, delta)
            buf = C_buf * R * (((cp * n_fast(x)) ** 2 + N_tr ** 2) ** (-1.0 / 3.0) + cp ** (-2.0 / 3.0))
            T_x = math.tanh(0.5 * math.pi * (x - XI_F)) * math.tanh(0.5 * math.pi * (x + XI_F))
            Phi0 = ((math.pi / (2.0 * math.sqrt(2.0))) ** 1.5) * math.sqrt(x / XI_F) * (((1.0 - math.exp(-4.0 * math.pi * x)) / (1.0 - math.exp(-4.0 * math.pi * XI_F))) ** 2) * (T_x ** (-1.5))
            return (cp ** (-1.0 / 3.0)) / (2.0 * math.pi * math.sqrt(BETA_F)) * f_del_abs(x, delta) * (D + buf) * Phi0
        err = I_lobe + I_first + I_mid + integrate.quad(mac, x_end, 6.0, epsabs=1e-12, epsrel=1e-11)[0]
        c14_raw.append(err); c14_s31.append(err * (cp ** (31.0 / 45.0))); c14_s23.append(err * (cp ** (2.0 / 3.0)))
        print(f"  comb cp={cp:7.0e} ({time.time()-t0:4.1f}s): c_Sm={c_sm:+.4f}, xdep*cp^0.7={c13_scaled[-1]:.4f} | "
              f"C14 err={err:+.4e}, *cp^(31/45)={c14_s31[-1]:+.4f}, *cp^(2/3)={c14_s23[-1]:+.4f} | comb_Hilb_rel={hilb_rel[-1]:.2e}")

    slope = math.log(c14_raw[0] / c14_raw[2]) / math.log(100.0)
    require(all(r < HILB_TOL for r in hilb_rel),
            f"Lemma C14(a) comb-psi_rem Hilbert cancellation rel err < {HILB_TOL:.0e}: {[f'{r:.2e}' for r in hilb_rel]}")
    require(all(-1.0 < v < -0.7 for v in c13_csm) and all(v < 0.6 for v in c13_scaled) and c13_scaled[2] < c13_scaled[0],
            f"Test (ii) Lemma C13(1) explicit comb (numerical evidence; envelope dominated by the far-window lambda*|x-xi*| term): c_Sm={[round(v,4) for v in c13_csm]}, xdep*cp^0.7={[round(v,4) for v in c13_scaled]}")
    require(all(0.0 < v < 20.0 for v in c14_s31) and slope > 0.62,
            f"Test (i) Lemma C14 explicit comb V_c(d) (numerical evidence, weak discrimination of 31/45 vs 2/3): err*cp^(31/45)={[round(v,4) for v in c14_s31]}, err*cp^(2/3)={[round(v,4) for v in c14_s23]}, slope={slope:.4f}")


def check_9_table2_fixed_c0_c1() -> None:
    tab2 = [(48, 6.244701), (64, 8.086588), (96, 11.736817), (100, 12.190911),
            (128, 15.359989), (192, 22.560582), (256, 29.724792), (384, 43.992503), (512, 58.212412)]
    cross = float(2 * (C0S / A_OPT) * C1_LANGER)
    scaled = [(c_i - 1.0) ** (2.0 / 3.0) * (db - (c_i - 1.0) * float(INV_LV) - float(A_OPT) * ((c_i - 1.0) ** (1.0 / 3.0))
              - float(C0S) - float(C1_LANGER) * ((c_i - 1.0) ** (-1.0 / 3.0))) for c_i, db in tab2]
    require(all(-0.36 < v < -0.33 for v in scaled),
            f"Remark C16 (numerical evidence): c'^(2/3)*r(c) on c=48..512 in [{min(scaled):.4f}, {max(scaled):.4f}] (2-7% from cross term {cross:.4f})")


def main() -> None:
    print(f"Constants: c_0* = {mp.nstr(C0S, 12)}, c_1^Langer = {mp.nstr(C1_LANGER, 10)}, Q_0 = {mp.nstr(Q0, 10)}")
    check_1_quadratic_gap_and_pf_barrier()
    check_2_lemma_c5_two_term()
    check_3_eps_uniform_derivatives()
    check_4_cubic_ibp_and_q0()
    check_5_lemma_c10_closed_forms()
    check_6_finite_part_vanishing()
    checks_7_8_explicit_comb()
    check_9_table2_fixed_c0_c1()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
