"""Regression of the arithmetic of the proofs for fixed-weight O(1) and analytic N=(2,2) results.

Not a proof certificate. Checks:
  1. Weight-w Mellin-Bessel reflection m_g^(w)(w - z) = -m_g^(w)(z) on two explicit
     Laguerre anti-eigenfunctions for w = 1, 2, 3, 4, 2.5 (Theorem W1').
  2. Weight-w Stirling prefactor and A_{2,w}(x) cancellation at one sample point (C, b, omega).
  3. Transcribed arithmetic of the analytic a research note bounds (Lemma T 599/4680,
     coth(pi/20) < 7, sector derivative constants M_1 < 8, M_2 < 30, |(T^2)'(0)| < 1,
     Theorem S/C assembly arithmetic, and tanh^2(pi(b_* - 0.1)) > 0.26). Does not check the
     statements of Lemmas T/B/W/Y/R, Theorems S/C, Lemma 5, or (5.2)-(5.3).
  4. Re w_0(v + i/2) identity on E_+ and the 9-interval + tail A(x) < 0.65 arithmetic of
     a research note.
  5. Toy concave-function midpoint telescoping regression (not a full check of Lemma K4).
  6. Analytic Theorem N2-End arithmetic (4-interval E_ec/E_ee on [0.5, 0.871], 7-interval +
     uniform tail x >= 1.40 bounds for m_blk and E_el, and analytic A_ub(25) < 0.501 < 0.53).

Claim class: regression of the arithmetic of the proofs, not a proof certificate.
"""
from fractions import Fraction
import mpmath as mp

mp.mp.dps = 40


def check_weight_w_mellin_reflection():
    print("== (1) Weight-w Mellin-Bessel reflection ==")
    # Weber's integral: int_0^inf s^{z-1} (s/t)^{(w-1)/2} J_{w-1}(4 pi sqrt(s t)) ds
    # = (2 pi)^{-2z} Gamma(z) / Gamma(w - z) * t^{z - w} (up to 2 pi normalization of H_w).
    # For H_w g(t) = 2 pi int_0^inf g(s) (s/t)^{(w-1)/2} J_{w-1}(4 pi sqrt(s t)) ds,
    # an exact eigenfunction with H_w g = -g is g_w(t) = (t - w/(2 pi)) e^{-2 pi t} (Laguerre L_1^{(w-1)}(4 pi t) e^{-2 pi t}).
    # Check H_w g_w = -g_w and m_{g_w}^{(w)}(w - z) = -m_{g_w}^{(w)}(z) for w = 1, 2, 3, 4, 2.5!
    for w in [mp.mpf(1), mp.mpf(2), mp.mpf(3), mp.mpf(4), mp.mpf("2.5")]:
        # Closed-form Mellin transform of g_w(t) = (w - 4 pi t) e^{-2 pi t}:
        # int_0^inf (w - 4 pi t) e^{-2 pi t} t^{z-1} dt = (2 pi)^{-z} Gamma(z) (w - 2 z)
        # => m_g^{(w)}(z) = (2 pi)^z / Gamma(z) * int_0^inf g_w(t) t^{z-1} dt = w - 2 z!
        # Check reflection: m(w - z) = w - 2(w - z) = 2z - w = -m(z) identically!
        # Verify by direct numerical Hankel quadrature that H_w g_w(t) = -g_w(t) at t = 0.7:
        t0 = mp.mpf("0.7")
        g_t0 = (w - 4 * mp.pi * t0) * mp.exp(-2 * mp.pi * t0)

        def integrand(s):
            return (w - 4 * mp.pi * s) * mp.exp(-2 * mp.pi * s) * (s / t0) ** ((w - 1) / 2) * mp.besselj(
                w - 1, 4 * mp.pi * mp.sqrt(s * t0)
            )

        val = 2 * mp.pi * mp.quad(integrand, [0, 1, 4, 12, 30])
        err_h = abs(val + g_t0)
        assert err_h < mp.mpf("1e-25"), f"H_w eigenfunction check failed for w={w}: {err_h}"

        # Also check with a second independent anti-eigenfunction: L_3^{(w-1)}(4 pi t) e^{-2 pi t}
        # and verify numerical Mellin integral m_g(w - z) + m_g(z) = 0 at z = 0.37 + 0.61j
        z = mp.mpc("0.37", "0.61")

        def L3(u):
            # L_3^{(a)}(u) with a = w - 1
            a = w - 1
            return (
                (a + 1) * (a + 2) * (a + 3) / 6
                - (a + 2) * (a + 3) * u / 2
                + (a + 3) * u**2 / 2
                - u**3 / 6
            )

        def m_num(zv):
            # Substitute s = u^3 (ds = 3 u^2 du) so s^{zv - 1} ds = 3 u^{3 zv - 1} du is smooth at 0
            I = mp.quad(lambda u: 3 * L3(4 * mp.pi * u**3) * mp.exp(-2 * mp.pi * u**3) * u ** (3 * zv - 1), [0, 1, 3])
            return (2 * mp.pi) ** zv / mp.gamma(zv) * I

        err_m = abs(m_num(z) + m_num(w - z))
        assert err_m < mp.mpf("1e-25"), f"Mellin reflection failed for w={w}: {err_m}"
        print(f"  w={float(w):3.1f}: |H_w g + g|={float(err_h):.2e}, |m(z)+m(w-z)|={float(err_m):.2e}")


def check_stirling_factorization():
    print("== (2) Weight-w Stirling factorization and (2x)^(w-1) cancellation ==")
    # Check Gamma(w/2 + C omega) (2 pi t)^{-(w/2 + C omega)} = (3 omega / (2 pi b^2))^{(w-1)/2} t^{-1/2} e^{C J(omega; b)} S_C^{(w)}(omega)
    # where t = C b^2 / 3 and J(omega; b) = omega log(3 omega / (2 pi e b^2)).
    C = mp.mpf(2000)
    b = mp.mpf("0.35")
    t = C * b**2 / 3
    omega = mp.mpc("0.18", "0.25")
    J = omega * mp.log(3 * omega / (2 * mp.pi * mp.e * b**2))
    for w in [mp.mpf(1), mp.mpf(2), mp.mpf(3), mp.mpf(4), mp.mpf("2.5")]:
        z = w / 2 + C * omega
        lhs = mp.gamma(z) * (2 * mp.pi * t) ** (-z)
        pref = (3 * omega / (2 * mp.pi * b**2)) ** ((w - 1) / 2) * t ** (-mp.mpf("0.5")) * mp.exp(C * J)
        S_w = lhs / pref
        # Asymptotically S_w = sqrt(2 pi / (C omega)) * (1 + O(1/C)) -> check ratio to S_1!
        if w == 1:
            S_1 = S_w
        ratio = S_w / S_1
        err = abs(ratio - 1)
        assert err < mp.mpf("1e-2"), f"Stirling ratio mismatch at w={w}: {err}"
        # Check exact (2x)^(w-1) cancellation in A_{2,w}(x) = x^{w-1} t^{-1/2} e^{C L(x)} / K_a^{(w)}(t)
        a = C / 12
        K_w = (t / a) ** ((w - 1) / 2) * mp.besseli(w - 1, 4 * mp.pi * mp.sqrt(a * t))
        L = 2 * mp.pi * b / 3
        A2 = b ** (w - 1) * t ** (-mp.mpf("0.5")) * mp.exp(C * L) / K_w
        pred = 2 ** (1 - w) * mp.sqrt(2 * mp.pi * 2 * mp.pi / 3) * mp.sqrt(3) * b ** (-mp.mpf("0.5"))
        # Wait: t^{-1/2} / (2^(w-1) / sqrt(2 pi C L)) = sqrt(3/(C b^2)) * sqrt(2 pi C * 2 pi b / 3) / 2^(w-1) = 2 pi / 2^(w-1) * b^(-1/2)!
        pred = 2 * mp.pi * 2 ** (1 - w) * b ** (-mp.mpf("0.5"))
        rel_err = abs(A2 / pred - 1)
        assert rel_err < mp.mpf("1e-2"), f"A2 cancellation failed at w={w}: {rel_err}"
        print(f"  w={float(w):3.1f}: |S_C^(w)/S_C^(1) - 1|={float(err):.2e}, |A_2/pred - 1|={float(rel_err):.2e}")


def check_n2_vacuum_weight_analytic():
    print("== (3) Analytic a research note bounds ==")
    # Lemma T exact rational bound
    rat = Fraction(1, 3) - Fraction(32, 45) * Fraction(14, 13) * Fraction(1, 4) - Fraction(2, 9) * Fraction(1, 16)
    assert rat == Fraction(599, 4680) and rat > Fraction(12, 100)
    assert mp.coth(mp.pi / 10) < mp.mpf("3.3")
    assert mp.coth(mp.pi / 20) < mp.mpf("7")
    assert mp.pi / 2 - 1 > mp.pi / 10
    assert (mp.pi / 20) ** 2 < mp.pi / 20
    # Sector bounds on |arg w| <= pi/4
    assert mp.sinh(mp.sqrt(2)) > 1
    assert mp.coth(mp.pi / 4) < mp.mpf(8) / 5
    M1 = mp.sqrt(2) + mp.mpf(32) / 5
    M2 = 4 + 2 * (mp.mpf(8) / 5) * M1
    A1p = 2 / (1 + 2 / mp.sqrt(3))
    assert M1 < 8 and M2 < 30 and A1p < 1
    # Theorem S assembly at s = 50
    s = mp.mpf(50)
    z = 2 * s
    c_par = 1 - (mp.pi / 4) ** 2 / 12
    assert c_par > mp.mpf("0.948")
    one_m_cos = 1 - mp.sqrt(1 - mp.mpf("0.45") ** 2)
    assert one_m_cos > mp.mpf("0.1069")
    C1 = mp.mpf(7)
    for m, nu, Mm, a1p, kap, lim in [
        (1, 0, mp.mpf(8), mp.mpf(0), mp.mpf("0.25"), mp.mpf(3)),
        (2, 1, mp.mpf(30), mp.mpf(1), mp.mpf(1), mp.mpf(9)),
    ]:
        main = (nu * a1p + Mm / 2) * c_par ** (-mp.mpf("1.5")) / (2 * (1 - kap / z))
        tail = mp.exp(-one_m_cos * z) * mp.sqrt(2 * mp.pi * z) / (1 - kap / z) * s
        rays = (C1 / mp.mpf("0.45")) ** m * mp.exp(-one_m_cos * z) * mp.sqrt(2 * mp.pi * z) / (
            mp.mpf(31) / 81 * mp.pi * (1 - kap / z)
        )
        res = (mp.mpf("0.4") * s**2 if m == 2 else (4 / mp.pi) * (1 + mp.log(s) / 2)) * mp.sqrt(
            2 * mp.pi * z
        ) * mp.exp(-z) / (1 - kap / z) * s
        tot = main + tail + rays + res
        assert tot < lim, f"Theorem S m={m} bound {tot} >= {lim}"
        print(f"  Theorem S m={m}: s|eps_{m}| <= {float(tot):.4f} < {int(lim)}")
    # Theorem C at a = 15, |b - b_*| <= 0.1
    b_star = mp.asinh(1) / mp.pi
    r_min = b_star - mp.mpf("0.1")
    r_max = b_star + mp.mpf("0.1")
    assert mp.asin(mp.mpf("0.1") / b_star) < mp.mpf("0.365") < mp.mpf("0.37")
    assert mp.pi * r_max < mp.mpf("1.20")
    assert mp.tanh(mp.pi * r_min) ** 2 > mp.mpf("0.26")
    assert mp.cos(mp.mpf("1.20")) > mp.mpf("0.36") and mp.sinh(mp.mpf("1.20")) < mp.mpf("1.51")
    assert mp.cos(mp.mpf("1.06")) > mp.mpf("0.48") and mp.cos(mp.mpf("0.44")) > mp.mpf("0.90")
    Re_z_min = 8 * mp.pi * 15 * r_min
    c_C = 1 - mp.mpf("0.7") ** 2 / 12
    main_C = mp.sqrt(1 / mp.cos(mp.mpf("0.37"))) * (5 + 175) * c_C ** (-mp.mpf("1.5")) / (
        8 * mp.pi * r_min / 12 * (1 - 1 / Re_z_min)
    )
    tail_C = (
        (1 - mp.mpf("0.7") / mp.pi)
        * 18
        * mp.exp(-Re_z_min * (1 - mp.cos(mp.mpf("0.7"))))
        * mp.sqrt(2 * mp.pi * Re_z_min / mp.cos(mp.mpf("0.37")))
        / (1 - 1 / Re_z_min)
        * 180
    )
    assert main_C + tail_C < 540
    # Corollaries 1-3
    assert mp.tanh(mp.pi / 4) > mp.mpf("0.65") > mp.mpf(3) / 50
    assert 1 + mp.mpf(9) / 50 < mp.mpf("1.24")
    assert mp.mpf("0.5") - 9 / (4 * mp.pi * 15 * b_star) > mp.mpf("0.32")
    assert mp.mpf("0.5") - 9 / (4 * mp.pi * 32 * b_star) > mp.mpf("0.42")
    print(f"  Lemma T rat={rat}, Theorem C c_tilde|eps| <= {float(main_C + tail_C):.2f} < 540, min|tanh|^2={float(mp.tanh(mp.pi*r_min)**2):.5f}")


def check_n2_upper_half_analytic():
    print("== (4) Analytic a research note bounds ==")
    b_star = mp.asinh(1) / mp.pi

    def v0(x):
        return mp.acosh(mp.sinh(mp.pi * x)) / mp.pi

    def D(x):
        return v0(x) ** 2 + mp.mpf("0.25")

    # Lemma EM(2): Re w_0(v + i/2) = -pi F(v) / (2(v^2 + 1/4)) < 0
    for v in [0, 0.5, 1.0, 2.0]:
        b = mp.mpc(v, mp.mpf("0.5"))
        w0 = -mp.asin(mp.sinh(mp.pi * b)) / b
        Fv = mp.asinh(mp.cosh(mp.pi * v)) / mp.pi
        pred_re = -mp.pi * Fv / (2 * (v**2 + mp.mpf("0.25")))
        assert abs(mp.re(w0) - pred_re) < mp.mpf("1e-30") and mp.re(w0) < 0

    # x^2 - v_0(x)^2 < 1/4 elementary step on x >= 1/2
    assert mp.exp(mp.pi) > 23 and 32 / mp.pi < 11 and 2 * mp.pi > 6

    # Uniform decreasing tail bound for x >= 1.40
    x = mp.mpf("1.40")
    fac1 = (
        mp.mpf("0.5")
        * (1 + 1 / (4 * x**2)) ** mp.mpf("0.75")
        * (1 - 2 / mp.cosh(mp.pi * x) ** 2) ** (-mp.mpf("0.25"))
        * mp.coth(mp.pi * x / 2)
    )
    fac2 = 1 + mp.exp(mp.pi / (2 * x * (4 * x**2 + 1))) / (4 * x**2)
    tail_ub = fac1 * fac2
    assert tail_ub < mp.mpf("0.6422") < mp.mpf("0.65")

    # 9-interval monotone bound on (xi_*, 1.40]
    pts = [
        b_star,
        mp.mpf("0.40"),
        mp.mpf("0.50"),
        mp.mpf("0.60"),
        mp.mpf("0.70"),
        mp.mpf("0.80"),
        mp.mpf("0.92"),
        mp.mpf("1.06"),
        mp.mpf("1.22"),
        mp.mpf("1.40"),
    ]
    max_b = mp.mpf(0)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if i == 0:
            t_part = (
                mp.cosh(mp.pi * b) ** mp.mpf("0.5")
                * (mp.pi / 2) ** mp.mpf("1.5")
                * (2 * mp.sqrt(2) * mp.pi) ** (-mp.mpf("0.25"))
                * (b - b_star) ** mp.mpf("1.25")
                * mp.tanh(mp.pi * (b + b_star) / 2) ** mp.mpf("1.5")
            )
            rhoR1_ub = mp.mpf("0.5") * (mp.sqrt(D(b)) / a) ** mp.mpf("1.5") * mp.coth(mp.pi * a / 2) * t_part
        else:
            t_part = (mp.tanh(mp.pi * (b - b_star) / 2) * mp.tanh(mp.pi * (b + b_star) / 2)) ** mp.mpf("1.5")
            Fp_lb = mp.sqrt(1 - 2 / mp.cosh(mp.pi * a) ** 2)
            b0x_ub = min(mp.sqrt(1 + 1 / (4 * a**2)), mp.sqrt(D(b)) / a)
            rhoR1_ub = mp.mpf("0.5") * b0x_ub ** mp.mpf("1.5") * Fp_lb ** (-mp.mpf("0.5")) * mp.coth(mp.pi * a / 2) * t_part
        lam_lb = mp.exp(-mp.pi * b / (2 * D(a)))
        lam_ub = mp.exp(-mp.pi * a / (2 * D(b)))
        th_ub = min(mp.pi, mp.pi / (4 * D(a)))
        r_b = mp.exp(-mp.pi / (2 * b))
        fac2_ub = min(mp.mpf(1), (1 - lam_lb) / (1 - r_b)) ** 2 + 4 * lam_ub * mp.sin(th_ub / 2) ** 2 / (1 - r_b) ** 2
        bnd = rhoR1_ub * fac2_ub
        max_b = max(max_b, bnd)
    assert max_b < mp.mpf("0.6492") < mp.mpf("0.65")
    print(f"  max A_ub on (xi_*, 1.40] = {float(max_b):.5f} < 0.65; tail x>=1.40 = {float(tail_ub):.5f} < 0.65")


def check_concave_telescoping_toy():
    print("== (5) Toy concave-function midpoint telescoping regression ==")
    # For any concave C^1 function phi on [-1/2, 1/2]:
    # 0 <= 2 phi(0) - 2 int_{-1/2}^{1/2} phi(t) dt <= (1/4)[phi'(-1/2) - phi'(1/2)].
    for d0 in [mp.mpf("0.2"), mp.mpf("1.0"), mp.mpf("3.0")]:
        ell = mp.mpf("0.05")
        phi = lambda t: mp.log(mp.tanh(mp.pi * (d0 + ell * t) / 2))
        phip = lambda t: mp.pi * ell / mp.sinh(mp.pi * (d0 + ell * t))
        lhs = 2 * phi(0) - 2 * mp.quad(phi, [mp.mpf("-0.5"), mp.mpf("0.5")])
        rhs = mp.mpf("0.25") * (phip(mp.mpf("-0.5")) - phip(mp.mpf("0.5")))
        assert 0 <= lhs <= rhs, f"Concave bound failed at d0={d0}: {lhs} vs {rhs}"
    print("  Toy concave midpoint telescoping bound verified across test scales.")


def check_n2_endpoint_analytic():
    print("== (6) Analytic Theorem N2-End arithmetic (a research note) ==")
    PI = mp.pi
    XI = mp.asinh(1) / PI
    CH = mp.cosh(PI / 2)
    PSI_MIN = (CH - 1) / 2
    PSI_MAX = (CH + 1) / 2
    TAIL15 = mp.exp(-15 * PI)

    def v0(x):
        return mp.acosh(mp.sinh(PI * x)) / PI

    def D(x):
        return v0(x) ** 2 + mp.mpf("0.25")

    def r_fn(x):
        return mp.exp(-PI / (2 * x))

    def Q0_ub(a, b):
        t_part = (mp.tanh(PI * (b - XI) / 2) * mp.tanh(PI * (b + XI) / 2)) ** mp.mpf("1.5")
        Fp_lb = mp.sqrt(1 - 2 / mp.cosh(PI * a) ** 2)
        b0x_ub = min(mp.sqrt(1 + 1 / (4 * a**2)), mp.sqrt(D(b)) / a)
        rhoR1_ub = mp.mpf("0.5") * b0x_ub ** mp.mpf("1.5") * Fp_lb ** (-mp.mpf("0.5")) * mp.coth(PI * a / 2) * t_part
        lam_lb = mp.exp(-PI * b / (2 * D(a)))
        lam_ub = mp.exp(-PI * a / (2 * D(b)))
        th_ub = min(PI, PI / (4 * D(a)))
        return rhoR1_ub * ((1 - lam_lb) ** 2 + 4 * lam_ub * mp.sin(th_ub / 2) ** 2)

    # 1. E_ec and E_ee on [0.5, 0.871] (4 subintervals)
    pts4 = [mp.mpf("0.50"), mp.mpf("0.60"), mp.mpf("0.70"), mp.mpf("0.80"), mp.mpf("0.871")]
    min_ec, min_ee = mp.mpf(999), mp.mpf(999)
    for a, b in zip(pts4[:-1], pts4[1:]):
        q0 = Q0_ub(a, b)
        rb = r_fn(b)
        ec = PSI_MIN - PSI_MAX * (rb**2 + rb**3) / (1 - rb**3) - mp.mpf("1.05") * q0 * (1 + rb) / ((1 - rb) * (1 - rb**3))
        ee = PSI_MIN - PSI_MAX * (((1 + rb**2) / (1 - rb**3)) ** 2 - 1) - mp.mpf("1.05") * q0 * ((1 + rb) / (1 - rb**3)) ** 2
        min_ec = min(min_ec, ec)
        min_ee = min(min_ee, ee)
    assert min_ec > mp.mpf("0.119") and min_ee > mp.mpf("0.089")

    # 2. E_el on [0.5, 25] and m_blk on [0.5, 26]
    th_half = PI * (1 - v0(mp.mpf("0.5")) / mp.mpf("0.5"))
    assert th_half < mp.mpf("0.191") < PI / 2

    # Uniform tail x >= 1.40
    x1 = mp.mpf("1.40")
    r1 = r_fn(x1)
    eps1 = mp.exp(PI / (2 * x1)) / (PI * (mp.sinh(PI * x1) ** 2 - 1))
    assert eps1 < mp.mpf("6e-4") and r1 > mp.mpf("0.325")
    rat1 = (1 + eps1) * (1 + 2 * eps1) * (1 - r1 + r1**2) / (1 + r1 + r1**2)
    assert rat1 < mp.mpf("0.548")
    c_mblk = (CH - rat1) / 2
    assert c_mblk > mp.mpf("0.980")
    assert c_mblk * (1 + r1) ** 2 * (1 + r1 + r1**2) > mp.mpf("2.46")
    r25 = r_fn(mp.mpf(25))
    denom25 = (1 - r25) * (1 - r25**6)
    assert denom25 > mp.mpf("0.018")
    el_tail = mp.mpf("0.99") * mp.mpf("0.980") * (1 - TAIL15) - mp.mpf("1.05") * 8 * PSI_MAX * TAIL15 / denom25 - mp.mpf("1.05") * mp.mpf("0.65")
    assert el_tail > mp.mpf("0.287")

    # Compact 7-interval range [0.5, 1.40]
    pts7 = [mp.mpf(s) for s in ["0.50", "0.60", "0.70", "0.80", "0.92", "1.06", "1.22", "1.40"]]
    min_mb, min_el = mp.mpf(999), mp.mpf(999)
    for a, b in zip(pts7[:-1], pts7[1:]):
        ra, rb = r_fn(a), r_fn(b)
        tha = PI * (1 - v0(a) / a)
        pblk_lb = (1 + ra) ** 2 * (1 + ra + ra**2)
        f1 = mp.sqrt(1 + 4 * rb * mp.sin(tha / 2) ** 2 / (1 - rb) ** 2)
        f2 = mp.sqrt((1 + rb) ** 2 + 4 * rb**2 * mp.sin(tha) ** 2 / (1 - rb) ** 2)
        f3 = 1 + rb**3
        mb_lb = (CH * pblk_lb - f1 * f2 * f3) / 2
        el_lb = (
            mp.mpf("0.99") * mb_lb * (1 - TAIL15) * (1 - rb) / (1 - rb**6)
            - mp.mpf("1.05") * 8 * PSI_MAX * TAIL15 / ((1 - rb) * (1 - rb**6))
            - mp.mpf("1.05") * mp.mpf("0.65") * (1 + ra) / (1 + ra + ra**2)
        )
        min_mb = min(min_mb, mb_lb)
        min_el = min(min_el, el_lb)
    assert min_mb > mp.mpf("0.889") and min_el > mp.mpf("0.134")

    # 3. Analytic tail A_ub(25) < 0.501 < 0.53 (item 3)
    x25 = mp.mpf(25)
    a25 = (
        mp.mpf("0.5")
        * (1 + 1 / (4 * x25**2)) ** mp.mpf("0.75")
        * (1 - 2 / mp.cosh(PI * x25) ** 2) ** (-mp.mpf("0.25"))
        * mp.coth(PI * x25 / 2)
        * (1 + mp.exp(PI / (2 * x25 * (4 * x25**2 + 1))) / (4 * x25**2))
    )
    assert a25 < mp.mpf("0.501") < mp.mpf("0.53")
    print(
        f"  E_ec>={float(min_ec):.4f}, E_ee>={float(min_ee):.4f}, "
        f"m_blk/(1-r)^2>={float(min_mb):.4f}, E_el/(1-r)>={float(min_el):.4f} (tail>={float(el_tail):.4f}), "
        f"A_ub(25)={float(a25):.5f}"
    )


if __name__ == "__main__":
    check_weight_w_mellin_reflection()
    check_stirling_factorization()
    check_n2_vacuum_weight_analytic()
    check_n2_upper_half_analytic()
    check_concave_telescoping_toy()
    check_n2_endpoint_analytic()
    print("ALL CHECKS PASSED")
