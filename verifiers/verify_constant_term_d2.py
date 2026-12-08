#!/usr/bin/env python3
"""Verification script supporting the sharp five-term spinless Virasoro expansion through c'^{-2/3}.

Supports Theorem C4(3), Lemmas C6-C8, Theorem C9, Lemmas C11-C14, Theorem C15,
and Remarks C16-C17 in constant_term_slit_strip.tex:
  1. Exact symbolic closed forms of g_1, g_3 (all 4 pieces), gamma_0, d_2*, d_{2,c}*,
     cross-checked to < 1e-12 via a Chebyshev fit of the folded Schwarz integral for log G_outer(r).
  2. Lower-bound checks: toy model of the Lemma C6 Weierstrass-division step,
     exact r_0 expansion and 8/15 - 1 + 7/15 = 0, and tightened indented u^{-3/2}
     Cauchy orthogonality on f_*.
  3. Upper-bound identities: involution identity, Region-I CFU prefactor match,
     Q_0^up(0) < 0 => C_pos > 0, measured Laplace-Airy I_half / Delta_I / J_{3/2} constants,
     exact (-tau)^{3/2} cancellation in F_even^exact, and four-term O(c'^{-1}) tip-factor
     cancellation across x_split with O(r) convergence of c'*(A+B+C+D)/y.
  4a. Hand-entered exponent table checking the rational arithmetic of all lower (5/6)
      and upper (7/10) error terms (including the corrected Region-I buffer).
  4b. Scaling check of the corrected Region-I buffer sum (O(c'^{-31/30}) in d, decaying vs c'^{-2/3})
      and negative regression on the unguarded old buffer sum (flat Omega(c'^{-2/3}) in d).
  5. Negative regression: m_delta^{(3/2)} modulus defect on t in (0, 1/(2 sqrt(3))).
  6. Numerical evidence (Remark C16; NOT a proof input): 3-parameter and 4-parameter
     weighted least-squares free fits of d_2 on Hexagon [tab:2] compared with d_2*
     and with the no-gamma_0 value (2 c_0* / A_opt) c_1^Langer.
"""

from fractions import Fraction
import math
import mpmath as mp
import sympy as sp

mp.mp.dps = 35


def check_closed_forms():
    """Verify Theorem C4(3): exact g_3, gamma_0, d_2*, d_{2,c}* and Chebyshev Schwarz cross-check."""
    print("[1] Exact closed forms of g_3, gamma_0, d_2* (Theorem C4(3))")
    y, w, v = sp.symbols("y w v", positive=True)
    K_slit = -2 * (1 - y**6) / y**4
    K_edge = 8 * (1 - y**2) * (1 - 14 * y**2 + y**4) / (1 + y**2)**4
    B_comb = sp.simplify(sp.integrate(K_slit + K_edge, y) - sp.integrate(K_slit + K_edge, y).subs(y, 1))
    B_comb_ref = 2 * (1 - y**2)**2 * (1 + 5*y**2 + 24*y**4 + 5*y**6 + y**8) / (3 * y**3 * (1 + y**2)**3)
    assert sp.simplify(B_comb - B_comb_ref) == 0
    B_w = sp.simplify(B_comb.subs(y, sp.sqrt((w - sp.sqrt(2)) / (w + sp.sqrt(2)))))
    B_w_ref = 8 * (9*w**4 - 18*w**2 + 16) / (3 * w**3 * (w**2 - 2)**sp.Rational(3, 2))
    assert sp.simplify(B_w - B_w_ref) == 0

    # Piece 1 and Piece 2 exact integrals
    cos2psi = (1 - 6*y**2 + y**4) / (1 + y**2)**2
    f1 = -sp.log(1 - y**2) - sp.Rational(1, 2) * sp.log(1 + 6*y**2 + y**4)
    s1_raw = sp.simplify((sp.integrate((f1 + 2*y**2) * K_slit, (y, 0, 1))
                          + sp.integrate((f1 - 2*cos2psi) * K_edge, (y, 0, 1))) / sp.pi)
    assert sp.tan(sp.atan(3) - sp.atan(sp.Rational(1, 2))).expand(trig=True) == 1
    s1 = sp.simplify(s1_raw.subs(sp.atan(3), sp.atan(sp.Rational(1, 2)) + sp.pi / 4))
    assert sp.simplify(s1 - (-sp.Rational(10, 3) - sp.Rational(40, 9) / sp.pi)) == 0

    f2_e = sp.Rational(1, 2)*sp.log(y) + sp.Rational(3, 2)*sp.log(1 + y**2) - sp.Rational(3, 2)*sp.log(2)
    s2 = sp.simplify(sp.integrate(f2_e * K_edge, (y, 0, 1)) / sp.pi)
    assert sp.simplify(s2 - (-sp.Rational(4, 3) + sp.Rational(10, 3) / sp.pi)) == 0

    # Piece 3 exact from (1/4) * 4 sec(4 atan r) / (1 + r^2) = 1 + 7 r^2 + O(r^4)
    r = sp.Symbol("r", real=True)
    ser3 = sp.series(sp.sec(4 * sp.atan(r)) / (1 + r**2), r, 0, 4).removeO()
    assert sp.simplify(ser3 - (1 + 7*r**2)) == 0
    s3 = sp.Rational(7, 3)

    # Piece 4: exact elementary antiderivatives and finite-part cancellation
    part4B_unit = sp.simplify(sp.integrate((y**2 + cos2psi) * K_edge, (y, 0, 1)))
    assert sp.simplify(part4B_unit - (12*sp.pi - sp.Rational(544, 15))) == 0

    Rw = sp.sqrt(w**2 - 2)
    Aw, Av = sp.symbols("Aw Av")
    tab_w = {0: -w/(2*Rw), 1: -1/Rw, 2: sp.acosh(w/sp.sqrt(2)) - w/Rw}
    for m in range(3, 7):
        tab_w[m] = sp.simplify((w**(m-1)/Rw + 2*(m-1)*tab_w[m-2]) / (m - 2))
    for m, ant in tab_w.items():
        e = ant.subs(sp.acosh(w/sp.sqrt(2)), Aw)
        assert sp.simplify(sp.diff(e, w) + sp.diff(e, Aw) / Rw - w**m / Rw**3) == 0

    Rv = sp.sqrt(2 - v**2)
    tab_v = {0: v/(2*Rv), 1: 1/Rv, 2: v/Rv - sp.asin(v/sp.sqrt(2))}
    for m in range(3, 7):
        tab_v[m] = sp.simplify((-v**(m-1)/Rv + 2*(m-1)*tab_v[m-2]) / (m - 2))
    for m, ant in tab_v.items():
        e = ant.subs(sp.asin(v/sp.sqrt(2)), Av)
        assert sp.simplify(sp.diff(e, v) + sp.diff(e, Av) / Rv - v**m / Rv**3) == 0

    def ant_w(poly):
        return sum(c * tab_w[m] for (m,), c in sp.Poly(sp.expand(poly), w).terms())

    def ant_v(poly):
        return sum(c * tab_v[m] for (m,), c in sp.Poly(sp.expand(poly), v).terms())

    F_poly = ant_w(-384 - 192*w)
    F_p = ant_v(-sp.Rational(112, 3) * (v**2 + 2*v + 1))
    poly_q = sum(ck * sp.sqrt(2)/2 * ((w + 2)/4)**(k + 1)
                 for k, ck in [(1, 14080), (2, -sp.Rational(74240, 3)),
                               (3, sp.Rational(57344, 3)), (4, -sp.Rational(16384, 3))])
    F_q = ant_w(poly_q)

    xi_sym = sp.asinh(1) / sp.pi
    pi_s4 = sp.simplify(
        F_poly.subs(w, sp.Rational(3, 2))
        + (sp.Rational(112, 3) * sp.pi / 2 - F_p.subs(v, 1))
        + F_q.subs(w, 2)
    )
    s4_ref = sp.Rational(28, 3) - sp.Rational(152, 9)/sp.pi - sp.Rational(16, 3)*sp.sqrt(2)*xi_sym
    assert sp.simplify(pi_s4 / sp.pi - s4_ref.subs(sp.asinh(1), sp.acosh(sp.sqrt(2)))) == 0

    g1_sym = 3 + 6/sp.pi - 16*sp.sqrt(2)*xi_sym
    g3_sym = sp.simplify(s1 + s2 + s3 + s4_ref)
    assert sp.simplify(g3_sym - (7 - 18/sp.pi - sp.Rational(16, 3)*sp.sqrt(2)*xi_sym)) == 0
    gamma0_sym = sp.simplify(sp.Rational(3, 32) * sp.pi * (g3_sym - sp.Rational(7, 15) * g1_sym))
    gamma0_ref = (21*sp.pi - 78 + 8*sp.sqrt(2)*sp.pi*xi_sym) / 40
    assert sp.simplify(gamma0_sym - gamma0_ref) == 0

    # High-precision numerical values
    xi = mp.asinh(1) / mp.pi
    g1 = 3 + 6/mp.pi - 16*mp.sqrt(2)*xi
    g3 = 7 - 18/mp.pi - 16*mp.sqrt(2)*xi / 3
    gamma0 = (21*mp.pi - 78 + 8*mp.sqrt(2)*mp.pi*xi) / 40
    ktip = 4 * mp.power(2, mp.mpf(3)/4) / (9 * mp.sqrt(mp.pi))
    beta = (3 * mp.pi * ktip / 2)**(mp.mpf(2)/3)
    cstar = 2 * xi / (3 * beta)
    a1 = abs(mp.airyaizero(1))
    Aopt = cstar * a1
    c0_star = (xi / (4 * mp.sqrt(2))) * g1
    c1_L = (mp.mpf(1)/3 - mp.pi * xi / (45 * mp.sqrt(2))) * (a1 / beta)**2
    d2_star = (2 * c0_star / Aopt) * c1_L - Aopt * gamma0
    d2_c = d2_star - Aopt / 3

    # Independent high-precision Schwarz integral check of log G_outer(r) via Chebyshev fit on [0, 0.1]
    def log_G_outer_real(r_val):
        if r_val == 0:
            return mp.mpf(0)
        phi = 4 * mp.atan(r_val)
        def ker(t):
            return (2 / mp.pi) * mp.sin(phi) / ((1 - t)**2 + 4 * t * mp.sin(phi/2)**2)
        def int_pos(y_v):
            t = ((1 - y_v)/(1 + y_v))**2
            dt = 4*(1 - y_v)/(1 + y_v)**3
            w_v = mp.sqrt(2)*(1 + y_v**2)/(1 - y_v**2)
            x_v = mp.acosh(w_v)/mp.pi
            U_v = (mp.mpf('0.5')*mp.log(x_v/xi) + 2*mp.log((1-mp.exp(-4*mp.pi*x_v))/(1-mp.exp(-4*mp.pi*xi)))
                   - mp.log(1 - y_v**2) - mp.mpf('0.5')*mp.log(1 + 6*y_v**2 + y_v**4))
            return U_v * ker(t) * dt
        def int_neg(y_v):
            t = -((1 - y_v)/(1 + y_v))**2
            dt = 4*(1 - y_v)/(1 + y_v)**3
            w_v = mp.sqrt(2)*(1 + y_v**2)/(1 - y_v**2)
            x_v = mp.acosh(w_v)/mp.pi
            vx = mp.acosh(mp.sinh(mp.pi*x_v))/mp.pi
            U_v = (mp.mpf('0.5')*mp.log(mp.sqrt(vx**2 + mp.mpf('0.25'))/xi)
                   + 2*mp.log((1-mp.exp(-4*mp.pi*x_v))/(1-mp.exp(-4*mp.pi*xi)))
                   - mp.log(1 - y_v**2) - mp.mpf('0.5')*mp.log(1 + 6*y_v**2 + y_v**4)
                   + mp.mpf('0.5')*mp.log(y_v) + mp.mpf('1.5')*mp.log(1 + y_v**2) - mp.mpf('1.5')*mp.log(2))
            return U_v * ker(t) * dt
        pts = sorted(set([mp.mpf(0), r_val/2, 2*r_val, min(10*r_val, mp.mpf('0.4')), mp.mpf('0.5'), mp.mpf(1)]))
        return mp.quad(int_pos, pts) + mp.quad(int_neg, [0, mp.mpf('0.05'), mp.mpf('0.5'), 1])

    # Chebyshev interpolation of log G_outer(r) on r in [0, R_fit], R_fit = 0.1 (degree 17)
    R_fit = mp.mpf('0.1')
    N_cheb = 18
    x_nodes = [mp.cos(mp.pi * (2*k + 1) / (2 * N_cheb)) for k in range(N_cheb)]
    r_nodes = [R_fit * (1 + xk) / 2 for xk in x_nodes]
    f_vals = [log_G_outer_real(rk) for rk in r_nodes]
    # Chebyshev coefficients c_j: f(r) = sum_{j=0}^{N-1} c_j T_j(2r/R_fit - 1)
    c_cheb = []
    for j in range(N_cheb):
        s = sum(f_vals[k] * mp.cos(j * mp.pi * (2*k + 1) / (2 * N_cheb)) for k in range(N_cheb))
        c_cheb.append((2 / mp.mpf(N_cheb)) * s * (mp.mpf('0.5') if j == 0 else mp.mpf(1)))
    # Derivative at x = -1 (r = 0): T_j^{(m)}(-1) = (-1)^{j+m} * prod_{l=0}^{m-1} (j^2 - l^2) / (2l + 1)
    def t_deriv_m1(j, m):
        num = mp.mpf(1)
        den = mp.mpf(1)
        for l in range(m):
            num *= (j*j - l*l)
            den *= (2*l + 1)
        return ((-1)**(j + m)) * num / den

    scale = 2 / R_fit
    g1_num = sum(c_cheb[j] * t_deriv_m1(j, 1) for j in range(N_cheb)) * scale
    g3_num = sum(c_cheb[j] * t_deriv_m1(j, 3) for j in range(N_cheb)) * (scale**3) / 6
    err_g1 = abs(g1_num - g1)
    err_g3 = abs(g3_num - g3)
    print(f"  g_1      = {mp.nstr(g1, 18)}  (Chebyshev Schwarz err = {mp.nstr(err_g1, 4)})")
    print(f"  g_3      = {mp.nstr(g3, 18)}  (Chebyshev Schwarz err = {mp.nstr(err_g3, 4)})")
    print(f"  gamma_0  = {mp.nstr(gamma0, 18)}")
    print(f"  d_2*     = {mp.nstr(d2_star, 18)}")
    print(f"  d_{{2,c}}* = {mp.nstr(d2_c, 18)}")
    assert err_g1 < mp.mpf('1e-13')
    assert err_g3 < mp.mpf('1e-12')
    return xi, ktip, beta, cstar, a1, Aopt, g1, g3, c0_star, c1_L, gamma0, d2_star


def check_lower_identities():
    """Verify toy model of Lemma C6 Weierstrass division, exact r_0 expansion, and C7 u^{-3/2} orthogonality."""
    print("\n[2] Lower-bound checks (Lemmas C6-C7)")
    # (a) Toy model of the Weierstrass-division step in Lemma C6 at u_hat = 0
    #     (checks that Q0*(s^2+a) and i*h0*s*(s^2+a) cancel at O(c'^{-1}) leaving an O(c'^{-4/3}) residual)
    Q0_m, h0_m, beta0_m = mp.mpf('0.7'), mp.mpf('1.3'), mp.mpf('-1.1')
    c43_exact = -mp.re(1j * (-beta0_m) * (1j * h0_m) * mp.exp(1j * mp.pi / 6) / mp.sqrt(mp.pi)
                       * mp.quad(lambda t: t**mp.mpf('1.5') * mp.exp(-t**3 / 3), [0, 1, 5, 15]))
    vals = []
    for cp in [10**5, 10**8]:
        a_val = -beta0_m / cp
        def integ(t):
            s = t * mp.exp(1j * mp.pi / 6) * mp.power(cp, -mp.mpf(1)/3)
            E_val = (1 + Q0_m * (s**2 + a_val)) * mp.exp(1j * h0_m * s * (s**2 + a_val))
            return 1j * mp.sqrt(t) * E_val * mp.exp(-t**3 / 3) / mp.sqrt(mp.pi)
        val = -mp.re(mp.quad(integ, [0, 1, 5, 15]))
        sub = mp.power(2, -mp.mpf(1)/3) * mp.pi * Q0_m * mp.power(cp, -mp.mpf(2)/3) * mp.airyai(0) * mp.airybi(0)
        vals.append((cp, (val - sub) * mp.power(cp, mp.mpf(4)/3)))
    print(f"  [2a] Toy model of Weierstrass-division step: residual*c'^(4/3) at cp=1e5, 1e8: "
          f"{float(vals[0][1]):.6f}, {float(vals[1][1]):.6f} (exact {float(c43_exact):.6f})")
    assert abs(vals[1][1] - c43_exact) < mp.mpf('1e-2')

    # (b) Exact r_0 expansion and 8/15 - 1 + 7/15 = 0
    u = sp.Symbol("u", positive=True)
    r0_ser = sp.series(sp.Rational(4, 3) - sp.Rational(4, 3)*(1 - u)**sp.Rational(3, 2)
                       - 2*u*(1 - u)**sp.Rational(1, 2) - sp.Rational(1, 2)*u**2, u, 0, 5).removeO()
    assert sp.simplify(r0_ser - (sp.Rational(1, 6)*u**3 + sp.Rational(3, 32)*u**4)) == 0
    assert sp.Rational(8, 15) - 1 + sp.Rational(7, 15) == 0

    # (c) Indented u^{-3/2} e^{(4/3)u^{3/2}} Cauchy orthogonality on f_*
    a1_neg = mp.airyaizero(1)
    f0 = mp.airyai(0)**2 / a1_neg
    def fstar(x):
        return mp.airyai(x)**2 / (a1_neg - x)
    rho, R = mp.mpf('0.01'), mp.mpf('25.0')
    osc_int = mp.quad(lambda v: (fstar(-v) * mp.cos(mp.mpf(4)/3 * v**mp.mpf('1.5')) - f0) / v**mp.mpf('1.5'),
                      [rho, mp.mpf('0.5'), mp.mpf('2.0'), mp.mpf('8.0'), R])
    print(f"  [2c] Indented u^(-3/2) integral on f_* (rho=0.01, R=25): {float(osc_int):+.6f} (< 1e-2)")
    assert abs(osc_int) < mp.mpf('1e-2')


def check_upper_identities(xi, ktip, beta, cstar, a1, g1, g3, gamma0):
    """Verify Lemmas C11-C14 exact upper identities."""
    print("\n[3] Upper-bound identities (Lemmas C11-C14)")
    kappa = (3 * mp.pi / 2)**(mp.mpf(2)/3)
    kappa0 = (3 * mp.sqrt(2) / (2 * mp.pi**2))**(mp.mpf(1)/3)
    alpha_C = xi / (2 * mp.sqrt(2) * mp.pi)

    def F(v): return mp.asinh(mp.cosh(mp.pi * v)) / mp.pi
    def Fp(v): return mp.sinh(mp.pi * v) / mp.sqrt(1 + mp.cosh(mp.pi * v)**2)
    def y_v(v): return mp.sinh(mp.pi * v) / (mp.sqrt(1 + mp.cosh(mp.pi * v)**2) + mp.sqrt(2))

    # (a) Exact involution identity for F_*(e^{-i psi}) e^{3i psi} b_x^{1/2} G_outer(iy)
    max_inv = mp.mpf(0)
    for vf in [0.02, 0.2, 1.0, 2.0]:
        v = mp.mpf(str(vf))
        x, fp, y = F(v), Fp(v), y_v(v)
        psi = 2 * mp.atan(y)
        bx = v + mp.mpc(0, '0.5')
        K_edge = mp.sqrt(bx / (x * fp)) * y**3 * mp.exp(3j * psi)
        R_iy = K_edge * mp.exp(-1j * psi) * (1 + y**2) / (2 * y**2)
        lhs = ((1 + mp.exp(-2j * psi)) / R_iy) * mp.exp(3j * psi) * mp.sqrt(bx)
        rhs = 4 * (1 - y**2) / (1 + y**2)**2 * mp.sqrt(x * fp) / y
        max_inv = max(max_inv, abs(lhs - rhs))
    print(f"  Involution identity max err = {mp.nstr(max_inv, 4)}")
    assert max_inv < mp.mpf('1e-28')

    # (b) Region-I CFU vs stationary-phase prefactor match
    C_cfu = mp.sqrt(mp.mpf(2)/(3*xi)) * 4 * (mp.sqrt(xi*mp.pi/mp.sqrt(2)) / (mp.pi/(2*mp.sqrt(2)))) * mp.sqrt(kappa0) * 2
    C_stat = 8 * mp.sqrt(2*mp.sqrt(2)/mp.pi) * mp.sqrt(beta) * (2*mp.pi) / (mp.power(2, mp.mpf(2)/3) * mp.pi**mp.mpf('1.5'))
    assert abs(C_cfu / C_stat - 1) < mp.mpf('1e-28')

    # (c) Q_0^up(0) < 0 => C_pos(x) > 0 uniformly on |a(x)| <= C r_0
    def W_slit(y):
        x = mp.acosh(mp.sqrt(2)*(1 + y**2)/(1 - y**2)) / mp.pi
        return mp.sqrt(x/xi) * ((1 - mp.exp(-4*mp.pi*x))/(1 - mp.exp(-4*mp.pi*xi)))**2 / ((1 - y**2)*mp.sqrt(1 + 6*y**2 + y**4))

    s_val = mp.mpf('1e-4')
    v_s = kappa0 * s_val * (1 + (mp.pi**2 / 120) * (kappa0 * s_val)**2)
    for _ in range(4):
        ph = (4*mp.pi/3) * mp.quad(lambda u: F(u) - xi, [0, v_s])
        v_s -= (ph - s_val**3/3) / ((4*mp.pi/3) * (F(v_s) - xi))
    Vs = s_val**2 / ((4*mp.pi/3) * (F(v_s) - xi))
    ys = y_v(v_s)
    B0 = 4 * (mp.sqrt(xi*mp.pi/mp.sqrt(2)) / (mp.pi/(2*mp.sqrt(2)))) * mp.sqrt(kappa0)
    Bs = (4*(1 - ys**2)/(1 + ys**2)**2) * (mp.sqrt(F(v_s)*Fp(v_s))/(ys*W_slit(ys))) * mp.sqrt(s_val) * Vs
    Q0_up = (Bs / B0 - 1) / s_val**2
    print(f"  Q_0^up(0) = {mp.nstr(Q0_up, 10)} (< 0 => C_pos(x) > 0 on |a(x)| <= C r_0)")
    assert Q0_up < mp.mpf('-0.9')

    # (d) Measured Laplace-Airy constants for Delta_I - M and J_{3/2} - s0^(1/2) e^{-tau s0}
    tau = mp.mpf('0.05')
    c_dI_list, c_J32_list = [], []
    for vf in [2.0, 5.0, 10.0, 20.0]:
        v = mp.mpf(str(vf))
        s0 = mp.power(2, mp.mpf(2)/3) * v
        I_h = mp.sqrt(mp.pi) * (mp.quad(lambda u: 2*mp.exp(-tau*u**2)*mp.airyai(u**2 - s0), [0, mp.sqrt(s0)])
                                + mp.quad(lambda x: (s0+x)**(-mp.mpf('0.5'))*mp.exp(-tau*(s0+x))*mp.airyai(x), [0, 3, 12]))
        dI = mp.power(2, mp.mpf(2)/3) * mp.pi**mp.mpf('1.5') * mp.airyai(-v)**2 - I_h
        M_val = mp.power(2, -mp.mpf(1)/3) * mp.sqrt(mp.pi) / mp.sqrt(v) * (1 - mp.exp(-tau * s0))
        J32 = (mp.quad(lambda u: 2*u**2*mp.exp(-tau*u**2)*mp.airyai(u**2 - s0), [0, mp.sqrt(s0)])
               + mp.quad(lambda x: mp.sqrt(s0+x)*mp.exp(-tau*(s0+x))*mp.airyai(x), [0, 3, 12]))
        c_dI_list.append(float(abs(dI - M_val) * v / tau))
        c_J32_list.append(float(abs(J32 - mp.sqrt(s0) * mp.exp(-tau * s0)) * s0))
    print(f"  Measured Laplace-Airy constants (tau=0.05, v in [2,5,10,20]):")
    print(f"    |Delta_I - M| * v / tau           = {[round(x, 4) for x in c_dI_list]} (max {max(c_dI_list):.4f})")
    print(f"    |J_{{3/2}} - s0^(1/2) e^(-tau s0)|*s0 = {[round(x, 4) for x in c_J32_list]} (max {max(c_J32_list):.4f})")

    # (e) Exact (-tau)^{3/2} lobe cancellation in F_even^exact
    coeff_logF = -(mp.pi / (2*mp.sqrt(2)))**mp.mpf('1.5') * (g3 - mp.mpf(7)/15 * g1)
    coeff_lobe = 3 * mp.pi * ktip * gamma0
    assert abs(coeff_logF + coeff_lobe) < mp.mpf('1e-28')
    print(f"  Exact (-tau)^(3/2) lobe cancellation sum = {mp.nstr(coeff_logF + coeff_lobe, 4)}")

    # (f) Exact four-term O(c'^{-1}) tip-factor cancellation across x_split with O(r) convergence
    assert Fraction(7, 15) + Fraction(4, 15) - Fraction(11, 15) == 0
    assert Fraction(-1, 3) + 1 - 1 + Fraction(1, 3) == 0
    K = 80
    s_ai = 2 * sum(abs(mp.airyaizero(k)) / kappa for k in range(1, K + 1)) - mp.mpf(6)/5 * (K + mp.mpf('0.25'))**(mp.mpf(5)/3)
    assert abs(s_ai) < mp.mpf('0.03')

    cp = mp.mpf('1e9')
    lam = (ktip * cp)**(-mp.mpf(2)/3)
    c_Sm = -(a1 / kappa) * (7 * mp.pi / (15 * mp.sqrt(2)))
    g1_geo = -4 * mp.pi / (15 * mp.sqrt(2))
    split_ratios = []
    for r_str in ["1e-2", "1e-3", "1e-4", "1e-5"]:
        r = mp.mpf(r_str)
        x = xi + r
        y2 = (mp.cosh(mp.pi * x) - mp.sqrt(2)) / (mp.cosh(mp.pi * x) + mp.sqrt(2))
        y = mp.sqrt(y2)
        Nx = (mp.mpf(2)/(3*mp.pi)) * mp.quad(lambda u: mp.acosh(mp.sinh(mp.pi*(xi + u**2))) * 2*u, [0, mp.sqrt(r)])
        tau_x = (Nx / ktip)**(mp.mpf(2)/3)
        tA = -(a1 / (3*mp.pi*kappa**mp.mpf('1.5'))) * lam**mp.mpf('1.5') * tau_x**(-mp.mpf('1.5'))
        tB = -(c_Sm * lam / (mp.pi*mp.sqrt(kappa))) * mp.sqrt(lam) * tau_x**(-mp.mpf('0.5'))
        tC = (cp**(-mp.mpf(1)/3)/cstar) * alpha_C * (a1/(beta*cp**(mp.mpf(2)/3))) * (mp.pi/(2*mp.sqrt(2))) * (1/(3*y**3) - 1/y + y - y**3/3)
        tD = -(g1_geo * a1 * lam**mp.mpf('1.5') / (mp.pi*kappa**mp.mpf('1.5'))) * tau_x**(-mp.mpf('0.5'))
        ratio = cp * (tA + tB + tC + tD) / y
        split_ratios.append((r_str, ratio))
    d12 = abs(split_ratios[1][1] - split_ratios[2][1])
    d23 = abs(split_ratios[2][1] - split_ratios[3][1])
    conv_ratio = d12 / d23
    lim_extrap = split_ratios[3][1] + (split_ratios[3][1] - split_ratios[2][1]) / 9
    print("  Four-term O(c'^-1) split cancellation c'*(A+B+C+D)/y as r -> 0:")
    for r_str, ratio in split_ratios:
        print(f"    r = {r_str:>4s}: {mp.nstr(ratio, 8)}")
    print(f"    O(r) step ratio |val(1e-3)-val(1e-4)| / |val(1e-4)-val(1e-5)| = {float(conv_ratio):.3f} "
          f"(extrapolated limit ~ {mp.nstr(lim_extrap, 6)})")
    assert d23 < mp.mpf('5e-4')
    assert mp.mpf('9.5') < conv_ratio < mp.mpf('10.5')


def check_exponent_table():
    """Hand-entered exponent table checking the rational arithmetic of lower (5/6) and upper (7/10) errors."""
    print("\n[4a] Hand-entered exponent table (rational arithmetic check only)")
    # Lower side (in P_R(H), target >= 7/6 -> Delta >= 5/6)
    alpha_v0 = Fraction(4, 7)
    assert Fraction(5, 9) <= alpha_v0 <= Fraction(13, 22)
    lower_terms = [
        ("R-osc / D-orth / H2-orth*c'^-2/3", Fraction(7, 6), False),
        ("dual-id log(2/eps) at eps=c'^-2", Fraction(3, 2), True),
        ("explicit O(c'^-1) terms & K_edge,1", Fraction(7, 6), False),
        ("E_0 |delta|^3 indented Cauchy & |delta|^7/2", Fraction(7, 6), False),
        ("W_6 truncation [0, 2 v_0] via B_1", 11*(Fraction(2, 3) - alpha_v0) + Fraction(1, 3), False),
        ("Boas freezing L_0 zeta_min^-1 (B_1+B_2)", Fraction(3, 2)*alpha_v0 + Fraction(1, 3), True),
        ("Boas Lemma B(c)", Fraction(4, 3), False),
    ]
    for name, exp, hlog in lower_terms:
        assert exp > Fraction(7, 6) or (exp == Fraction(7, 6) and not hlog), f"Lower fail: {name}"

    # Upper side (in Delta_best = d*c'^(1/3), target >= 7/10 log-free; 1/70 gap absorbs logs in 5/7)
    delta, r0 = Fraction(5, 7), Fraction(1, 15)
    Nsp = 1 - Fraction(3, 2)*r0           # 9/10
    sigsp, ysp = Fraction(2, 3)*Nsp, r0/2  # 3/5, 1/30
    jhole = Fraction(4, 5)
    assert 1 - delta - r0 > 0 and delta > Fraction(1, 3) and jhole < Nsp
    # Check C14(b) macroscopic-band phase-error exponent in d: 1/3 + 2*delta - ysp = 121/70
    assert Fraction(1, 3) + 2*delta - ysp == Fraction(121, 70)
    upper_terms = [
        ("U1 reg excess delta^2", 2*delta, False),
        ("U2 cell-1 shift delta", delta, False),
        ("U3 Reg-II 1/j", -Fraction(1, 3) + jhole + Nsp/3, False),
        ("U4 Reg-II j/n^2", -Fraction(1, 3) - jhole + Fraction(7, 3)*Nsp, False),
        ("U5 Reg-II j*ell^2", -Fraction(1, 3) - jhole + Fraction(4, 3) + Nsp, False),
        ("U6 Reg-II taper/eta", -Fraction(1, 3) + Fraction(4, 3)*Nsp, True),
        ("U7 Reg-II buffer", jhole, False),
        ("U8 Reg-II phase triangle (121/70 in d)", 2*delta - ysp, False),
        ("U9 Reg-II SDV osc", 1 - 2*r0, False),
        ("U10 Airy tail midpoint", Nsp + sigsp/2 - Fraction(1, 3), False),
        ("U11 Airy F_exact tail", Fraction(2, 3) + sigsp - Fraction(1, 3), True),
        ("U12 Airy Sm_K x-var", Fraction(4, 3) - sigsp/2 - Fraction(1, 3), False),
        ("U13 Airy Xi_k", Fraction(4, 3) - Nsp/3 - Fraction(1, 3), False),
        ("U14 Airy G_geo shift", Fraction(4, 3) - sigsp/2 - Fraction(1, 3), False),
        ("U15 Airy O(c'^-1) match", 1 + ysp - Fraction(1, 3), False),
        ("U16 Airy Delta_I - M (22/21 in d)", delta, True),
        ("U17 Airy J_{3/2} err", Fraction(1, 1), True),
        ("U18 Airy k=2 branch cut", Fraction(5, 2) - Fraction(5, 2)*delta, False),
        ("U19 Airy B_odd / c'^-5/3 k buf", Fraction(5, 3) - Fraction(2, 3)*Nsp - Fraction(1, 3), False),
        ("U20 Airy I_half bdry", Fraction(2, 3) + sigsp - Fraction(1, 3), False),
        ("U21a Airy R(1-e) k^-1 log c' buf (22/21 in d)", delta, True),
        ("U21b Airy R(1-e) delta buf (227/210 in d)", Fraction(2, 3) + delta - Nsp/3 - Fraction(1, 3), False),
        ("U21c Airy R(1-e) c'^-2/3 buf (31/30 in d)", Fraction(4, 3) - Nsp/3 - Fraction(1, 3), False),
        ("U22 Inverse chart", Fraction(1, 1), False),
        ("U23 Tip trunc k>2Nsp", Fraction(2, 3) + Nsp/3 + sigsp/2 - Fraction(1, 3), False),
        ("U24 Reg-II O(c'^-1 y^-2)", 1 - 3*ysp, False),
        ("U25 Reg-II eta_k - eta_II near Nsp", Fraction(29, 15) - Fraction(1, 3), True),
    ]
    for name, exp, hlog in upper_terms:
        assert exp > Fraction(7, 10) or (exp == Fraction(7, 10) and not hlog), f"Upper fail: {name}"
    print(f"  Hand-entered arithmetic check: {len(lower_terms)} lower terms >= 7/6 (Delta >= 5/6) "
          f"and {len(upper_terms)} upper terms >= 7/10 (log-free; gap 5/7 - 7/10 = 1/70): PASS")


def check_buffer_scaling(ktip):
    """Verify corrected Region-I buffer sum scaling O(c'^{-31/30}) in d + negative regression on old buffer."""
    print("\n[4b] Corrected Region-I buffer scaling check & negative regression (old buffer)")
    kappa = float((3 * mp.pi / 2)**(mp.mpf(2)/3))
    kappa0 = float((3 * mp.sqrt(2) / (2 * mp.pi**2))**(mp.mpf(1)/3))
    ktip_f = float(ktip)
    n0 = 3

    def sum_over_k(N, f, k_exact=20000):
        """Exact sum for k <= min(N, k_exact), plus 32-point Gauss-Legendre in log(k) on [k_exact+0.5, N+0.5]."""
        k_lim = min(N, k_exact)
        total = sum(f(k) for k in range(n0 + 1, k_lim + 1))
        if N <= k_exact:
            return total
        # Split [k_exact+0.5, N+0.5] into dyadic panels and apply 8-point Simpson/midpoint on log-grid
        a_log = math.log(k_exact + 0.5)
        b_log = math.log(N + 0.5)
        M = 400
        h = (b_log - a_log) / M
        # Composite Simpson on log-variable u (dk = e^u du)
        s_int = 0.0
        for j in range(M + 1):
            u = a_log + j * h
            kv = math.exp(u)
            w = 1.0 if (j == 0 or j == M) else (4.0 if j % 2 == 1 else 2.0)
            s_int += w * f(kv) * kv
        return total + s_int * h / 3.0

    # Cross-check sum_over_k against exact direct sum at c' = 1e6 (N_split = 251188)
    cp_chk = 1e6
    N_chk = int(cp_chk**0.9)
    delta_chk = cp_chk**(-5.0 / 7.0)
    lam_chk = (ktip_f * cp_chk)**(-2.0 / 3.0)
    tau_reg_chk = (cp_chk**(1.0 / 3.0)) * (math.sqrt(2.0) / math.pi) * delta_chk / kappa0

    def make_terms(cp):
        delta = cp**(-5.0 / 7.0)
        lam = (ktip_f * cp)**(-2.0 / 3.0)
        tau_reg = (cp**(1.0 / 3.0)) * (math.sqrt(2.0) / math.pi) * delta / kappa0
        logc = math.log(cp)
        c23 = cp**(-2.0 / 3.0)
        # Prefactor of Pi_k(0) = (cosh(2*pi*eta_k)-1) / (2*pi*sqrt(kappa)) * Delta_sigma_k / sigma_k^(3/2)
        pref = 1.0 / (2.0 * math.pi * math.sqrt(kappa))
        def w_k(k):
            # sigma_k = (k - 1/4)^(2/3), Delta_sigma_k = (2/3)*(k - 1/4)^(-1/3)
            km = k - 0.25
            return pref * (2.0 / 3.0) * (km**(-4.0 / 3.0))
        def R_k(k):
            # R_delta(chi'_k) ~ 4 y^2 / (1+y^2)^2 with y^2 ~ (pi / (2 sqrt(2))) * lam * (k - 1/4)^(2/3)
            y2 = (math.pi / (2.0 * math.sqrt(2.0))) * lam * ((k - 0.25)**(2.0 / 3.0))
            return 4.0 * y2 / ((1.0 + y2)**2)
        def one_minus_e(k):
            ak = kappa * ((k - 0.25)**(2.0 / 3.0))
            arg = (2.0**(2.0 / 3.0)) * tau_reg * ak
            return -math.expm1(-arg)
        def old_term(k):
            return R_k(k) * (1.0 / k) * w_k(k)
        def new_rel_k(k):
            return R_k(k) * one_minus_e(k) * (logc / k) * w_k(k)
        def new_rel_d(k):
            return R_k(k) * one_minus_e(k) * delta * w_k(k)
        def new_rel_c23(k):
            return R_k(k) * one_minus_e(k) * c23 * w_k(k)
        def new_add(k):
            return (c23 * tau_reg * (k**(1.0 / 3.0)) + (cp**(-4.0 / 3.0)) * (k**(1.0 / 3.0)) + (cp**(-5.0 / 3.0)) * k) * w_k(k)
        return old_term, new_rel_k, new_rel_d, new_rel_c23, new_add

    old_f, rk_f, rd_f, rc_f, add_f = make_terms(cp_chk)
    exact_old = sum(old_f(k) for k in range(n0 + 1, N_chk + 1))
    approx_old = sum_over_k(N_chk, old_f)
    assert abs(exact_old - approx_old) / exact_old < 1e-8

    old_ratios, rk_norm, rd_norm, rc_norm, add_norm, new_23_ratios = [], [], [], [], [], []
    print("    c'      | old/c'^(-2/3) | new/c'^(-2/3) | S_rk/(c'^-22/21 log^2) | S_rd/c'^-227/210 | S_rc/c'^-31/30 | S_add/(c'^-22/21 log)")
    for cp in [1e6, 1e9, 1e12, 1e15]:
        Nsp = int(cp**0.9)
        old_f, rk_f, rd_f, rc_f, add_f = make_terms(cp)
        S_old = sum_over_k(Nsp, old_f)
        S_rk = sum_over_k(Nsp, rk_f)
        S_rd = sum_over_k(Nsp, rd_f)
        S_rc = sum_over_k(Nsp, rc_f)
        S_add = sum_over_k(Nsp, add_f)
        S_new = S_rk + S_rd + S_rc + S_add
        logc = math.log(cp)
        sc_23 = cp**(-2.0 / 3.0)
        sc_2221 = cp**(-22.0 / 21.0)
        sc_227 = cp**(-227.0 / 210.0)
        sc_3130 = cp**(-31.0 / 30.0)
        old_ratios.append(S_old / sc_23)
        new_23_ratios.append(S_new / sc_23)
        rk_norm.append(S_rk / (sc_2221 * logc * logc))
        rd_norm.append(S_rd / sc_227)
        rc_norm.append(S_rc / sc_3130)
        add_norm.append(S_add / (sc_2221 * logc))
        print(f"    {cp:7.0e} | {old_ratios[-1]:13.6f} | {new_23_ratios[-1]:13.6e} | "
              f"{rk_norm[-1]:22.6f} | {rd_norm[-1]:16.6f} | {rc_norm[-1]:14.6f} | {add_norm[-1]:21.6f}")

    # Negative regression: old buffer stays flat at Omega(c'^{-2/3}) in d (hence Omega(c'^{-1/3}) in Delta_best!)
    assert old_ratios[-1] / old_ratios[0] > 0.99
    # Positive scaling checks: each corrected piece converges (shrinking step sizes) to a bounded positive constant
    # at its claimed asymptotic scale, and the total corrected buffer decays rapidly relative to c'^{-2/3}
    # (all pieces are O(c'^{-31/30}) asymptotically because 22/21 - 31/30 = 1/70 > 0 absorbs (log c')^2)
    assert 0.5 < rk_norm[-1] < 1.0 and abs(rk_norm[-1] - rk_norm[-2]) < abs(rk_norm[-2] - rk_norm[-3])
    assert 1.0 < rd_norm[-1] < 1.6 and abs(rd_norm[-1] - rd_norm[-2]) < abs(rd_norm[-2] - rd_norm[-3])
    assert 1.0 < rc_norm[-1] < 1.6 and abs(rc_norm[-1] - rc_norm[-2]) < abs(rc_norm[-2] - rc_norm[-3])
    assert 0.03 < add_norm[-1] < 0.06 and abs(add_norm[-1] - add_norm[-2]) < abs(add_norm[-2] - add_norm[-3])
    assert new_23_ratios[-1] < 1e-2 * new_23_ratios[0]
    print("  Negative regression (old buffer flat ~ c'^{-2/3}) and corrected buffer scaling (exact asymptotic scales): PASS")


def check_negative_regression():
    """Negative regression: m_delta^{(3/2)} violates Re(w^{3/2}) >= 0 on t < 1/(2 sqrt(3))."""
    print("\n[5] Negative regression: m_delta^{(3/2)} modulus defect")
    t_test = mp.mpf('0.1')  # 0 < 0.1 < 1/(2 sqrt(3)) = 0.2887
    w_val = (1j * t_test) / (1 + 1j * t_test)
    re_w32 = mp.re(w_val**mp.mpf('1.5'))
    print(f"  At t=0.1: Re((it/(1+it))^(3/2)) = {float(re_w32):+.6f} < 0 (forces Omega(delta) modulus defect)")
    assert re_w32 < mp.mpf('-0.01')


def check_table2_evidence(xi, Aopt, c0_star, c1_L, gamma0, d2_star):
    """NUMERICAL EVIDENCE ONLY (Remark C16): 3- and 4-parameter weighted least-squares free fits on Hexagon [tab:2]."""
    print("\n[6] Numerical evidence (Remark C16; NOT a proof input)")
    Lambda_V_inv = mp.mpf(1)/12 + xi**2 / 3
    # Full Table 2 spinless bootstrap optima from Hexagon 2611.00174v1 (same dataset as verify_constant_term_c0.py)
    tab2 = [
        (24,   "3.440977",   "4.3e-5"),
        (48,   "6.244701",   "2.6e-5"),
        (64,   "8.086588",   "2.5e-8"),
        (96,   "11.736817",  "6.5e-5"),
        (100,  "12.190911",  "7.7e-5"),
        (128,  "15.359989",  "4.0e-8"),
        (192,  "22.560582",  "2.3e-4"),
        (256,  "29.724792",  "1.4e-5"),
        (288,  "33.297942",  "4.3e-4"),
        (300,  "34.636636",  "4.6e-4"),
        (384,  "43.992503",  "1.9e-5"),
        (400,  "45.772111",  "5.2e-4"),
        (500,  "56.880799",  "1.4e-3"),
        (512,  "58.212412",  "4.0e-5"),
        (600,  "67.970939",  "1.1e-3"),
        (700,  "79.047416",  "2.0e-3"),
        (768,  "86.573118",  "1.2e-3"),
        (1000, "112.220831", "3.0e-3"),
        (1024, "114.871949", "2.8e-3"),
        (1200, "134.304424", "2.5e-3"),
        (1400, "156.370479", "5.2e-3"),
        (1536, "171.367432", "4.5e-3"),
        (1800, "200.464339", "8.0e-3"),
        (2048, "227.783400", "1.0e-2"),
    ]
    d2_no_gamma = (2 * c0_star / Aopt) * c1_L

    def wls_fit(subset, powers):
        """Weighted least squares of residual (Delta - 4-term pred) onto sum_j a_j c'^{-powers[j]/3}."""
        m = len(powers)
        A = mp.matrix(m, m)
        b = mp.matrix(m, 1)
        for c_int, d_str, e_str in subset:
            cp = mp.mpf(c_int - 1)
            val = mp.mpf(d_str)
            sig = mp.hypot(mp.mpf(e_str), mp.mpf('3e-7'))
            w = 1 / (sig * sig)
            pred4 = cp*Lambda_V_inv + Aopt*cp**(mp.mpf(1)/3) + c0_star + c1_L*cp**(-mp.mpf(1)/3)
            y = val - pred4
            phi = [cp**(-mp.mpf(p)/3) for p in powers]
            for i in range(m):
                b[i] += w * phi[i] * y
                for j in range(m):
                    A[i, j] += w * phi[i] * phi[j]
        sol = mp.lu_solve(A, b)
        cov = A**(-1)
        chi2 = mp.mpf(0)
        for c_int, d_str, e_str in subset:
            cp = mp.mpf(c_int - 1)
            val = mp.mpf(d_str)
            sig = mp.hypot(mp.mpf(e_str), mp.mpf('3e-7'))
            pred4 = cp*Lambda_V_inv + Aopt*cp**(mp.mpf(1)/3) + c0_star + c1_L*cp**(-mp.mpf(1)/3)
            fit_y = sum(sol[i] * cp**(-mp.mpf(powers[i])/3) for i in range(m))
            chi2 += ((val - pred4 - fit_y) / sig)**2
        dof = len(subset) - m
        scale = mp.sqrt(max(mp.mpf(1), chi2 / dof)) if dof > 0 else mp.mpf(1)
        return float(sol[0]), float(mp.sqrt(cov[0, 0]) * scale), float(chi2 / dof) if dof > 0 else 0.0

    print(f"  Proved d_2*               = {float(d2_star):+.6f}")
    print(f"  Without -A_opt*gamma_0    = {float(d2_no_gamma):+.6f}  (shift = {float(Aopt*gamma0):+.6f})")
    fit3_vals, fit4_vals = [], []
    for cmin in [24, 48, 64]:
        sub = [row for row in tab2 if row[0] >= cmin]
        d2_3, se3, c2_3 = wls_fit(sub, [2, 3, 4])
        d2_4, se4, c2_4 = wls_fit(sub, [2, 3, 4, 5])
        fit3_vals.append(d2_3)
        fit4_vals.append(d2_4)
        print(f"  c >= {cmin:2d} (n={len(sub):2d}): 3-param d_2 = {d2_3:+.6f} +/- {se3:.6f} (chi2/dof={c2_3:.3f}); "
              f"4-param d_2 = {d2_4:+.6f} +/- {se4:.6f} (chi2/dof={c2_4:.3f})")
    print(f"  3-param range: [{min(fit3_vals):+.4f}, {max(fit3_vals):+.4f}]; "
          f"4-param range: [{min(fit4_vals):+.4f}, {max(fit4_vals):+.4f}]")
    # 4-parameter free fit brackets / is consistent with d_2*, while 3-parameter fit shifts toward d_2_no_gamma
    assert abs(fit4_vals[0] - float(d2_star)) < 0.005
    assert abs(fit4_vals[1] - float(d2_star)) < 0.005


def main():
    xi, ktip, beta, cstar, a1, Aopt, g1, g3, c0_star, c1_L, gamma0, d2_star = check_closed_forms()
    check_lower_identities()
    check_upper_identities(xi, ktip, beta, cstar, a1, g1, g3, gamma0)
    check_exponent_table()
    check_buffer_scaling(ktip)
    check_negative_regression()
    check_table2_evidence(xi, Aopt, c0_star, c1_L, gamma0, d2_star)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
