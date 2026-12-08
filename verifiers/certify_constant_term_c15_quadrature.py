#!/usr/bin/env python3
"""Slow quadrature certificates for the upper half of Theorem C15 (Lemmas C13, C14).

  [3d] Variable-shift Cauchy identity (C13(1)): Rouche inverse chart, upper-half-plane preservation,
       indented upper-half-disc Cauchy identity in all three regimes, O(c'^{-1}) scaling.
  [3e] Laplace-Airy kernels (Delta_I - M, J_{3/2}, T, d_tau T), (-tau)^{3/2} lobe cancellation,
       four-term O(c'^{-1}) split cancellation across x_split.
Claim class: high-precision numerical quadrature of finite instances; not proofs.
"""

from fractions import Fraction
import math
import warnings
import mpmath as mp
import scipy.integrate as si
import scipy.special as sc_spec
import sympy as sp

warnings.filterwarnings("ignore", category=si.IntegrationWarning)
mp.mp.dps = 35


def check_quadrature():
    print("[3] Quadrature certificates (Lemmas C13-C14)")
    xi = mp.asinh(1) / mp.pi
    g1 = 3 + 6 / mp.pi - 16 * mp.sqrt(2) * xi
    g3 = 7 - 18 / mp.pi - 16 * mp.sqrt(2) * xi / 3
    gamma0 = (21 * mp.pi - 78 + 8 * mp.sqrt(2) * mp.pi * xi) / 40
    ktip = 4 * mp.power(2, mp.mpf(3) / 4) / (9 * mp.sqrt(mp.pi))
    beta = (3 * mp.pi * ktip / 2) ** (mp.mpf(2) / 3)
    cstar = 2 * xi / (3 * beta)
    a1 = abs(mp.airyaizero(1))
    kappa = (3 * mp.pi / 2)**(mp.mpf(2)/3)
    kappa0 = (3 * mp.sqrt(2) / (2 * mp.pi**2))**(mp.mpf(1)/3)
    alpha_C = xi / (2 * mp.sqrt(2) * mp.pi)

    def F(v): return mp.asinh(mp.cosh(mp.pi * v)) / mp.pi
    def Fp(v): return mp.sinh(mp.pi * v) / mp.sqrt(1 + mp.cosh(mp.pi * v)**2)
    def y_v(v): return mp.sinh(mp.pi * v) / (mp.sqrt(1 + mp.cosh(mp.pi * v)**2) + mp.sqrt(2))

    # (3a) Involution identity + Lemma C10(2) large-|v| regression + Lemma C10(3) exact |d/dy log m_delta|

    def N_band(x):
        r = x - xi
        return (mp.mpf(2)/(3*mp.pi)) * mp.quad(lambda u: mp.acosh(mp.sinh(mp.pi*(xi + u**2))) * 2*u, [0, mp.sqrt(r)])

    def Np_band(x):
        return (mp.mpf(2)/(3*mp.pi)) * mp.acosh(mp.sinh(mp.pi * x))


    # (3d) Variable-shift Cauchy identity (Lemma C13(1)) across all 3 real regimes (s < 0, 0 < s < s_0, s > s_0)
    psi0_val = 3 * (-g1) / (8 * mp.sqrt(2))
    rhs_scaled = []
    for cp_v in [1000, 10000]:
        cp = mp.mpf(cp_v)
        lam = (ktip * cp)**(-mp.mpf(2)/3)
        tau0 = mp.mpf('0.4')
        T = tau0 / (2 * lam)

        def h_fn(sig):
            tau = lam * sig
            psi_tau = psi0_val + gamma0 * tau / (1 + mp.mpf('0.5') * tau)
            return psi_tau / (lam * cp)

        def hp_fn(sig):
            tau = lam * sig
            dpsi = gamma0 / (1 + mp.mpf('0.5') * tau)**2
            return dpsi / cp

        def sig_inv(z):
            w = z - h_fn(z)
            for _ in range(8):
                w -= (w + h_fn(w) - z) / (1 + hp_fn(w))
            return w

        s0_tip = h_fn(mp.mpf(0))
        assert s0_tip > 0

        # Check Im sigma(z) >= (1/2) Im z > 0 on D_T^+
        for r_fac in ['0.3', '1.0']:
            for th_fac in ['0.1', '0.5', '0.9']:
                z_chk = mp.mpf(r_fac) * T * mp.exp(1j * mp.pi * mp.mpf(th_fac))
                sc = sig_inv(z_chk)
                assert mp.im(sc) >= mp.mpf('0.5') * mp.im(z_chk)

        def uhp_sqrt(w):
            if mp.im(w) == 0 and mp.re(w) < 0:
                return mp.mpc(0, mp.sqrt(-mp.re(w)))
            return mp.sqrt(w)

        def P_uhp(z):
            sc = sig_inv(z)
            a_rt = uhp_sqrt(sc)
            b_rt = uhp_sqrt(z)
            dh = h_fn(sc)
            return -dh**2 * (2 * b_rt + a_rt) / ((a_rt + b_rt)**2)

        def Re_P_real(t):
            return mp.re(P_uhp(t)) if t > 0 else mp.mpf(0)

        # Test all 3 regimes: s < 0 (lobe), 0 < s < s_0 (between tips), s > s_0 (band)
        max_pv_err = mp.mpf(0)
        max_ibp_err = mp.mpf(0)
        sig_T = mp.re(sig_inv(T))
        for s_pt in [-mp.mpf('0.7'), mp.mpf('0.5') * s0_tip, mp.mpf('2.5') * s0_tip]:
            # 1) Direct indented upper-half-disc Cauchy identity on D_T^+
            if s_pt < 0:
                pv_T = mp.quad(lambda t: Re_P_real(t) / (t - s_pt), [0, s0_tip, T])
            else:
                d_loc = min(s_pt / 2, abs(s_pt - s0_tip) / 2)
                pv_sym = mp.quad(lambda u: (Re_P_real(s_pt + u) - Re_P_real(s_pt - u)) / u, [0, d_loc])
                pts_L = sorted([x for x in [mp.mpf(0), s0_tip] if x < s_pt - d_loc]) + [s_pt - d_loc]
                pts_R = [s_pt + d_loc] + sorted([x for x in [s0_tip, T] if x > s_pt + d_loc])
                pv_T = mp.quad(lambda t: Re_P_real(t) / (t - s_pt), pts_L) + pv_sym + mp.quad(lambda t: Re_P_real(t) / (t - s_pt), pts_R)

            im_s = mp.im(P_uhp(s_pt))
            rhs_arc = -mp.re(mp.quad(lambda th: P_uhp(T * mp.exp(1j * th)) / (T * mp.exp(1j * th) - s_pt) * 1j * T * mp.exp(1j * th),
                                     [0, mp.pi/2, mp.pi]))
            max_pv_err = max(max_pv_err, abs(pv_T + mp.pi * im_s - rhs_arc))

            # 2) Integration by parts on [0, T]: -int_0^T d_t Re P(t) log|s - t| dt == pv_T - Re P(T) log|T - s|
            #    On [0, s_0]: d_t Re P = -3 sqrt(t). On [s_0, T]: use exact sigma = u^2 substitution (t(u) = u^2 + h(u^2)).
            def ibp_sub(a_t, b_t, fn_d):
                if s_pt <= a_t or s_pt >= b_t:
                    return -mp.quad(lambda t: fn_d(t) * mp.log(abs(s_pt - t)), [a_t, b_t])
                dl = min(s_pt - a_t, b_t - s_pt) / 2
                c0 = fn_d(s_pt)
                mid_i = -2 * c0 * dl * (mp.log(dl) - 1) - mp.quad(
                    lambda u: (fn_d(s_pt + u) + fn_d(s_pt - u) - 2 * c0) * mp.log(u), [0, dl])
                return (-mp.quad(lambda t: fn_d(t) * mp.log(abs(s_pt - t)), [a_t, s_pt - dl])
                        + mid_i - mp.quad(lambda t: fn_d(t) * mp.log(abs(s_pt - t)), [s_pt + dl, b_t]))

            ibp_1 = ibp_sub(mp.mpf(0), s0_tip, lambda t: -3 * mp.sqrt(t))
            # On sigma = u^2 in [0, sig_T]: d/du Re P(t(u^2)) = 2 u * [3(u - sqrt(t))*(1 + h'(u^2))] + 3 h(u^2)
            def dReP_du(u):
                sig = u * u
                h_v = mp.re(h_fn(sig))
                hp_v = mp.re(hp_fn(sig))
                t_v = sig + h_v
                return 6 * u * (u - mp.sqrt(t_v)) * (1 + hp_v) + 3 * h_v

            if s_pt <= s0_tip:
                ibp_2 = -mp.quad(lambda u: dReP_du(u) * mp.log(abs(s_pt - (u*u + mp.re(h_fn(u*u))))), [0, mp.sqrt(sig_T)])
            else:
                u_s = mp.sqrt(mp.re(sig_inv(s_pt)))
                dl_u = min(u_s, mp.sqrt(sig_T) - u_s) / 2
                tp_s = 2 * u_s * (1 + mp.re(hp_fn(u_s**2)))
                c_u = dReP_du(u_s)
                # Subtract c_u * log(tp_s * |u - u_s|) on [u_s - dl_u, u_s + dl_u]
                mid_u = -2 * c_u * dl_u * (mp.log(tp_s * dl_u) - 1) - mp.quad(
                    lambda v: (dReP_du(u_s + v) * mp.log((u_s+v)**2 + mp.re(h_fn((u_s+v)**2)) - s_pt)
                               + dReP_du(u_s - v) * mp.log(s_pt - ((u_s-v)**2 + mp.re(h_fn((u_s-v)**2))))
                               - 2 * c_u * mp.log(tp_s * v)), [0, dl_u])
                ibp_2 = (-mp.quad(lambda u: dReP_du(u) * mp.log(s_pt - (u*u + mp.re(h_fn(u*u)))), [0, u_s - dl_u])
                         + mid_u
                         - mp.quad(lambda u: dReP_du(u) * mp.log(u*u + mp.re(h_fn(u*u)) - s_pt), [u_s + dl_u, mp.sqrt(sig_T)]))

            max_ibp_err = max(max_ibp_err, abs((ibp_1 + ibp_2) - (pv_T - Re_P_real(T) * mp.log(T - s_pt))))
            if s_pt == mp.mpf('2.5') * s0_tip:
                rhs_tail = mp.quad(lambda u: Re_P_real(T + u**2) / (T + u**2 - s_pt) * 2 * u, [0, mp.sqrt(T), mp.inf])
                rhs_scaled.append((cp_v, float(abs(rhs_tail + rhs_arc) * cp)))
        assert max_pv_err < mp.mpf('1e-28') and max_ibp_err < mp.mpf('1e-25')
    print(f"  [3d] C13(1) variable-shift Cauchy & IBP err < 1e-25 across all 3 regimes; "
          f"|RHS|*c' at c'=1e3, 1e4: {rhs_scaled[0][1]:.5f}, {rhs_scaled[1][1]:.5f} (O(c'^{-1})): PASS")

    # (3e) Laplace-Airy kernels (Delta_I - M, J_{3/2}, T(v,tau), d_tau T), lobe cancellation, 4-term split match
    tau = mp.mpf('0.05')
    tau_f = 0.05
    c_dI_list, c_J32_list, c_T_list, c_dT_list = [], [], [], []

    def B_fast(t_f: float) -> float:
        if t_f > 14.0:
            return 0.0
        if t_f >= 0.0:
            return float(sc_spec.itairy(t_f)[0]) - 1.0 / 3.0
        return 2.0 / 3.0 - float(sc_spec.itairy(-t_f)[2])

    for vf in [2.0, 5.0, 10.0, 20.0]:
        v = mp.mpf(str(vf))
        s0 = mp.power(2, mp.mpf(2)/3) * v
        s0_f = float(s0)
        I_h = mp.sqrt(mp.pi) * (mp.quad(lambda u: 2*mp.exp(-tau*u**2)*mp.airyai(u**2 - s0), [0, mp.sqrt(s0)])
                                + mp.quad(lambda x: (s0+x)**(-mp.mpf('0.5'))*mp.exp(-tau*(s0+x))*mp.airyai(x), [0, 3, 12]))
        dI = mp.power(2, mp.mpf(2)/3) * mp.pi**mp.mpf('1.5') * mp.airyai(-v)**2 - I_h
        M_val = mp.power(2, -mp.mpf(1)/3) * mp.sqrt(mp.pi) / mp.sqrt(v) * (1 - mp.exp(-tau * s0))
        J32 = (mp.quad(lambda u: 2*u**2*mp.exp(-tau*u**2)*mp.airyai(u**2 - s0), [0, mp.sqrt(s0)])
               + mp.quad(lambda x: mp.sqrt(s0+x)*mp.exp(-tau*(s0+x))*mp.airyai(x), [0, 3, 12]))
        pref_T = -(2.0**(-2.0 / 3.0)) * math.sqrt(math.pi)
        T_v = pref_T * (
            si.quad(lambda u: 2.0 * math.exp(-tau_f * u * u) * B_fast(u * u - s0_f), 0.0, math.sqrt(s0_f), limit=200, epsabs=1e-6, epsrel=1e-6)[0]
            + si.quad(lambda x: ((s0_f + x)**(-0.5)) * math.exp(-tau_f * (s0_f + x)) * B_fast(x), 0.0, 8.0, limit=200, epsabs=1e-6, epsrel=1e-6)[0]
        )
        dT_v = (-pref_T) * (
            si.quad(lambda u: 2.0 * u * u * math.exp(-tau_f * u * u) * B_fast(u * u - s0_f), 0.0, math.sqrt(s0_f), limit=200, epsabs=1e-6, epsrel=1e-6)[0]
            + si.quad(lambda x: math.sqrt(s0_f + x) * math.exp(-tau_f * (s0_f + x)) * B_fast(x), 0.0, 8.0, limit=200, epsabs=1e-6, epsrel=1e-6)[0]
        )
        c_dI_list.append(float(abs(dI - M_val) * v / tau))
        c_J32_list.append(float(abs(J32 - mp.sqrt(s0) * mp.exp(-tau * s0)) * s0))
        c_T_list.append(abs(T_v) * (1.0 + vf))
        c_dT_list.append(abs(dT_v) * math.sqrt(1.0 + vf))
    assert max(c_dI_list) < 2.0 and max(c_J32_list) < 2.0 and max(c_T_list) < 2.0 and max(c_dT_list) < 2.0

    coeff_logF = -(mp.pi / (2*mp.sqrt(2)))**mp.mpf('1.5') * (g3 - mp.mpf(7)/15 * g1)
    coeff_lobe = 3 * mp.pi * ktip * gamma0
    assert abs(coeff_logF + coeff_lobe) < mp.mpf('1e-28')

    assert Fraction(7, 15) + Fraction(4, 15) - Fraction(11, 15) == 0
    assert Fraction(-1, 3) + 1 - 1 + Fraction(1, 3) == 0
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
        Nx = N_band(x)
        tau_x = (Nx / ktip)**(mp.mpf(2)/3)
        tA = -(a1 / (3*mp.pi*kappa**mp.mpf('1.5'))) * lam**mp.mpf('1.5') * tau_x**(-mp.mpf('1.5'))
        tB = -(c_Sm * lam / (mp.pi*mp.sqrt(kappa))) * mp.sqrt(lam) * tau_x**(-mp.mpf('0.5'))
        tC = (cp**(-mp.mpf(1)/3)/cstar) * alpha_C * (a1/(beta*cp**(mp.mpf(2)/3))) * (mp.pi/(2*mp.sqrt(2))) * (1/(3*y**3) - 1/y + y - y**3/3)
        tD = -(g1_geo * a1 * lam**mp.mpf('1.5') / (mp.pi*kappa**mp.mpf('1.5'))) * tau_x**(-mp.mpf('0.5'))
        split_ratios.append((r_str, cp * (tA + tB + tC + tD) / y))
    d12 = abs(split_ratios[1][1] - split_ratios[2][1])
    d23 = abs(split_ratios[2][1] - split_ratios[3][1])
    conv_ratio = d12 / d23
    assert d23 < mp.mpf('5e-4') and mp.mpf('9.5') < conv_ratio < mp.mpf('10.5')
    print(f"  [3e] Laplace-Airy max(dI,J32,T,dT)=({max(c_dI_list):.3f},{max(c_J32_list):.3f},{max(c_T_list):.3f},{max(c_dT_list):.3f}); "
          f"lobe (-tau)^(3/2) err < 1e-28; 4-term split O(r) ratio = {float(conv_ratio):.3f}: PASS")


def main():
    check_quadrature()
    print("\nPASS: certify_constant_term_c15_quadrature ([3d], [3e])")


if __name__ == "__main__":
    main()
